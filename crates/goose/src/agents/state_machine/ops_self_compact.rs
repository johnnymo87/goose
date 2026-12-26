// Added by Jonathan Mohrbacher, 2026: self-compaction operation on the state machine (in-band warm prefix with standalone fallback); offered to delegates and repeatable within a turn after 50K of growth.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::compaction::CompactionMode;
use oi_kit_agent::final_output::FINAL_OUTPUT_TOOL_NAME;
use oi_kit_agent::inference::record_chat_usage;
use oi_kit_agent::max_turns::MAX_TURNS_MESSAGE;
use oi_kit_context_management::{summary_message, Templates};
use oi_kit_providers::model::ModelConfig;
use rmcp::model::{CallToolResult, ContentBlock, JsonObject, Role, Tool, ToolAnnotations};
use tracing_futures::Instrument;

use crate::agents::platform_extensions::summon::DEFAULT_RESUME_INSTRUCTIONS;
use crate::agents::state_machine::ops_llm::chat_span;
use crate::agents::state_machine::{
    applied, assistant_turn_count, ends_turn, messages_since_kickoff, not_applicable,
    trailing_error, yielded, yielded_with, ConversationEffect, Emitter, GooseEffect, Operation,
    OperationResult,
};
use crate::config::Config;
use crate::context_mgmt::{
    compact_messages_with_kind, CompactionKind, SELF_COMPACT_CONTINUATION_TEXT,
};
use crate::conversation::message::{
    Message, MessageContent, MessageErrorKind, MessageMetadata, SystemNotificationType, ToolRequest,
};
use crate::conversation::{merge_consecutive_messages, Conversation};
use crate::providers::base::Provider;
use crate::session::session_manager::SessionType;
use crate::session::Session;
use oi_kit_providers::conversation::unanswered_tool_requests;

pub const SELF_COMPACT_TOOL_NAME: &str = "self_compact_and_resume";
pub const SELF_COMPACT_PROMPT_MAX_CHARS: usize = 16_000;
pub const SELF_COMPACT_TOOL_DESCRIPTION: &str =
    "Compact your own context and continue with a resumption prompt you write. Use it only when your context has grown long enough that earlier detail is being crowded out, or when the user or a context notice asks you to; it is not a routine step between tasks. Within one turn it works again only after your context has grown by another 50K tokens. Before calling it, persist anything durable (beads, plan files, commits) that a summary may lose. After this step the conversation so far is replaced by a summary and `prompt` is delivered to you as the next user message; you keep working in the same turn. Call it alone, as the last tool call of the step. The prompt must stand on its own: restate the goal, the current state, and the first concrete action.";
pub const SELF_COMPACT_SUCCESS_MESSAGE: &str =
    "Compaction runs right after this step; your prompt will be the next user message. Do not call other tools in this step.";
pub const SELF_COMPACT_ALREADY_COMPACTED_MESSAGE: &str =
    "Self-compaction already ran or was tried in this turn, and your context has grown by less than 50K tokens since; continue your task. Context overflow is still handled automatically.";
pub const SELF_COMPACT_FAILED_CONTINUE_MESSAGE: &str =
    "Self-compaction failed and your context is unchanged. Continue your task from where you left off.";
/// How far the context must grow past the last compaction before another one in the
/// same turn. This is what keeps repeated self-compaction from looping.
pub const SELF_COMPACT_REARM_TOKENS: i64 = 50_000;
pub const SELF_COMPACTED_NOTE_TEXT: &str = "Context self-compacted.";

pub const SELF_COMPACT_OP_NAME: &str = "self_compact";
pub const NOTE_ARMED: &str = "armed";
pub const NOTE_REQUEST: &str = "request";
pub const NOTE_OUTCOME: &str = "outcome";
pub const NOTE_TURNS_BEFORE: &str = "turns_before";
pub const NOTE_FAILED_AT_TOKENS: &str = "failed_at_tokens";

pub const OUTCOME_FAILED: &str = "failed";
pub const OUTCOME_SKIPPED: &str = "skipped";

pub fn is_self_compact_request(message: &Message) -> bool {
    message
        .metadata
        .operation_note(SELF_COMPACT_OP_NAME, NOTE_REQUEST)
        .is_some()
}

pub fn awaits_self_compact_reply(conversation: &Conversation) -> bool {
    conversation
        .messages()
        .iter()
        .rev()
        .find(|message| message.is_agent_visible())
        .is_some_and(is_self_compact_request)
}

fn has_active_compaction_request(messages: &[Message]) -> bool {
    messages.iter().any(|message| {
        message.is_agent_visible()
            && message
                .metadata
                .operation_note("compaction", "request")
                .is_some()
    })
}

fn abandon_messages(messages: &[Message]) -> Result<Vec<GooseEffect>> {
    messages
        .iter()
        .filter(|message| message.is_agent_visible() || message.is_user_visible())
        .map(|message| {
            let message_id = message
                .id
                .clone()
                .ok_or_else(|| anyhow::anyhow!("persisted self-compact message has no id"))?;
            Ok(ConversationEffect::SetMessageVisibility {
                message_id,
                user_visible: false,
                agent_visible: false,
            }
            .into())
        })
        .collect()
}

fn trailing_error_reason(conversation: &Conversation) -> String {
    let Some(last) = conversation.last() else {
        return "compaction failed".to_string();
    };
    if let Some(error) = last.error() {
        return error.message.clone();
    }
    let text = last.as_concat_text();
    if text.trim().is_empty() {
        "compaction failed".to_string()
    } else {
        text
    }
}

fn build_compacted_conversation(
    messages: &[Message],
    request_index: Option<usize>,
    mut summary: Message,
    prompt: &str,
    turns_before: u32,
    emit: &Emitter,
) -> Conversation {
    let mut new_messages = Vec::with_capacity(messages.len() + 4);
    for (idx, msg) in messages.iter().enumerate() {
        let mut metadata = msg.metadata.clone().with_agent_invisible();
        if request_index.is_some_and(|req_idx| idx >= req_idx) {
            metadata.user_visible = false;
        }
        new_messages.push(msg.clone().with_metadata(metadata));
    }

    let max_created = new_messages
        .iter()
        .map(|m| m.created)
        .max()
        .unwrap_or_else(|| chrono::Utc::now().timestamp());

    summary.metadata = MessageMetadata::agent_only().with_compaction_summary();
    if summary.created < max_created {
        summary.created = max_created;
    }

    let mut continuation = Message::assistant()
        .with_text(SELF_COMPACT_CONTINUATION_TEXT)
        .with_metadata(MessageMetadata::agent_only());
    if continuation.created < summary.created {
        continuation.created = summary.created;
    }
    let continuation_created = continuation.created;

    let (merged, _issues) = merge_consecutive_messages(vec![summary, continuation]);
    new_messages.extend(merged);

    let note = emit.message(self_compacted_note_message(continuation_created));
    let resume = emit.message(self_compact_resume_message(
        prompt,
        note.created,
        turns_before,
    ));
    new_messages.push(note);
    new_messages.push(resume);

    Conversation::new_unvalidated(new_messages)
}

pub fn self_compact_tool() -> Tool {
    let schema: JsonObject = serde_json::from_value(serde_json::json!({
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The resumption prompt: it becomes your next user message after compaction. Make it self-contained."
            }
        },
        "required": ["prompt"]
    }))
    .expect("valid self_compact schema");

    Tool::new(
        SELF_COMPACT_TOOL_NAME.to_string(),
        SELF_COMPACT_TOOL_DESCRIPTION.to_string(),
        schema,
    )
    .annotate(
        ToolAnnotations::with_title("Self Compact and Resume".to_string())
            .read_only(true)
            .destructive(false)
            .idempotent(false)
            .open_world(false),
    )
}

pub fn validate_self_compact_args(args: Option<&JsonObject>) -> Result<String, String> {
    let args = args.ok_or_else(|| "Missing required argument: 'prompt'".to_string())?;
    let prompt_val = args
        .get("prompt")
        .ok_or_else(|| "Missing required argument: 'prompt'".to_string())?;
    let prompt_str = prompt_val
        .as_str()
        .ok_or_else(|| "Argument 'prompt' must be a string".to_string())?;
    if prompt_str.trim().is_empty() {
        return Err("Argument 'prompt' cannot be empty".to_string());
    }
    if prompt_str.chars().count() > SELF_COMPACT_PROMPT_MAX_CHARS {
        return Err(format!(
            "Argument 'prompt' exceeds maximum length of {} characters",
            SELF_COMPACT_PROMPT_MAX_CHARS
        ));
    }
    Ok(prompt_str.to_string())
}

pub fn self_compact_skipped_notice(prompt: &str) -> Message {
    let mut msg = Message::assistant()
        .with_text(format!(
            "Self-compaction skipped: the turn limit was reached. Resume prompt (not delivered):\n\n{prompt}"
        ))
        .with_generated_id();
    msg.metadata.set_operation_note(
        SELF_COMPACT_OP_NAME,
        NOTE_OUTCOME,
        serde_json::json!(OUTCOME_SKIPPED),
    );
    msg
}

pub fn self_compact_progress_notice() -> Message {
    Message::assistant().with_system_notification(
        SystemNotificationType::InlineMessage,
        "Compacting context (self-requested)...",
    )
}

pub fn self_compacted_note_message(created: i64) -> Message {
    let mut msg = Message::assistant()
        .with_text(SELF_COMPACTED_NOTE_TEXT)
        .user_only()
        .with_generated_id();
    if msg.created < created {
        msg.created = created;
    }
    msg
}

pub fn self_compact_resume_message(prompt: &str, created: i64, turns_before: u32) -> Message {
    let mut msg = Message::user()
        .with_text(prompt)
        .with_steer()
        .with_generated_id();
    if msg.created < created {
        msg.created = created;
    }
    msg.metadata.set_operation_note(
        SELF_COMPACT_OP_NAME,
        NOTE_TURNS_BEFORE,
        serde_json::json!(turns_before),
    );
    msg
}

pub fn self_compact_failed_notice(error: &str, prompt: &str) -> Message {
    let mut msg = Message::assistant()
        .with_text(format!(
            "Self-compaction failed: {error}. Context unchanged; the resume prompt was not delivered:\n\n{prompt}"
        ))
        .with_generated_id();
    msg.metadata.set_operation_note(
        SELF_COMPACT_OP_NAME,
        NOTE_OUTCOME,
        serde_json::json!(OUTCOME_FAILED),
    );
    msg
}

/// Tells a delegate to carry on. One hidden user message, so the failure costs no
/// extra turn, and it records the outcome that disarms the attempt.
fn self_compact_failed_continue_message(session: &Session) -> Message {
    let mut msg = Message::user()
        .with_text(SELF_COMPACT_FAILED_CONTINUE_MESSAGE)
        .with_metadata(MessageMetadata::agent_only());
    if let Some(latest) = session
        .conversation
        .as_ref()
        .and_then(|conversation| conversation.messages().iter().map(|m| m.created).max())
    {
        msg.created = msg.created.max(latest);
    }
    msg.metadata.set_operation_note(
        SELF_COMPACT_OP_NAME,
        NOTE_OUTCOME,
        serde_json::json!(OUTCOME_FAILED),
    );
    msg.metadata.set_operation_note(
        SELF_COMPACT_OP_NAME,
        NOTE_FAILED_AT_TOKENS,
        serde_json::json!(session.usage.total_tokens.unwrap_or(0)),
    );
    msg
}

pub fn armed_prompt(messages: &[Message]) -> Option<String> {
    for msg in messages.iter().rev() {
        if msg
            .metadata
            .operation_note(SELF_COMPACT_OP_NAME, NOTE_OUTCOME)
            .is_some()
        {
            return None;
        }
        if let Some(val) = msg
            .metadata
            .operation_note(SELF_COMPACT_OP_NAME, NOTE_ARMED)
        {
            return val.as_str().map(|s| s.to_string());
        }
    }
    None
}

/// A message someone sent to start a turn: not a tool result, a steer, a resume
/// prompt or one of goose's own hidden messages.
fn starts_user_turn(message: &Message) -> bool {
    message.role == Role::User
        && !message.is_tool_response()
        && message.is_user_visible()
        && !message.metadata.steer
}

pub fn compacted_turns_before(messages: &[Message]) -> Option<u32> {
    for msg in messages.iter().rev() {
        if let Some(val) = msg
            .metadata
            .operation_note(SELF_COMPACT_OP_NAME, NOTE_TURNS_BEFORE)
        {
            return val.as_u64().map(|v| v as u32);
        }
        if starts_user_turn(msg) {
            return None;
        }
    }
    None
}

pub fn self_compact_available(session: &Session, provider: &dyn Provider) -> bool {
    // A recipe retry resets the conversation to its start, which compaction rewrites.
    // Every delegate has a response schema; other sessions with one are unattended
    // recipe runs whose tool list is pinned by their owners.
    let delegate = session.session_type == SessionType::SubAgent;
    if session
        .recipe
        .as_ref()
        .is_some_and(|r| r.retry.is_some() || (r.response.is_some() && !delegate))
    {
        return false;
    }
    let enabled = Config::global()
        .get_param::<bool>("GOOSE_SELF_COMPACT")
        .unwrap_or(true);
    if !enabled {
        return false;
    }
    if provider.manages_own_context() {
        return false;
    }
    true
}

/// Context added since the last compaction, measured from the first model call after
/// it. `None` until that call reports its usage.
fn growth_since_compaction(session: &Session, messages: &[Message]) -> Option<i64> {
    let summary = messages.iter().rposition(Message::is_compaction_summary)?;
    let landed = messages[summary + 1..]
        .iter()
        .filter_map(|message| message.metadata.usage.as_ref()?.total_tokens)
        .find(|tokens| *tokens > 0)?;
    Some(session.usage.total_tokens? - landed)
}

/// Growth since a failed attempt in this turn that nothing has superseded.
fn growth_since_failure(session: &Session, messages: &[Message]) -> Option<i64> {
    let failed_at = messages
        .iter()
        .rev()
        .take_while(|message| !message.is_compaction_summary() && !starts_user_turn(message))
        .filter(|message| message.is_agent_visible())
        .find_map(|message| {
            message
                .metadata
                .operation_note(SELF_COMPACT_OP_NAME, NOTE_FAILED_AT_TOKENS)?
                .as_i64()
        })?;
    Some(session.usage.total_tokens.unwrap_or(0) - failed_at)
}

/// Whether a self-compaction would be accepted now: the first in a turn always is,
/// a later one only once the context has grown enough since the last attempt.
pub fn self_compact_ready(session: &Session, messages: &[Message]) -> bool {
    if let Some(growth) = growth_since_failure(session, messages) {
        return growth >= SELF_COMPACT_REARM_TOKENS;
    }
    compacted_turns_before(messages).is_none()
        || growth_since_compaction(session, messages)
            .is_some_and(|growth| growth >= SELF_COMPACT_REARM_TOKENS)
}

/// Turns taken since the user's message, across any self-compactions in between.
pub(super) fn turns_taken(messages: &[Message], turn_start: usize) -> u32 {
    compacted_turns_before(messages).unwrap_or(0) + assistant_turn_count(&messages[turn_start..])
}

/// The model writes its own resume prompt. A delegate has nobody to ask when that
/// prompt leaves something out, so its task and output contract are restated. A
/// resumed delegate also has the follow-up that started this turn.
fn resume_text(session: &Session, messages: &[Message], prompt: &str) -> String {
    let mut text = prompt.to_string();
    let Some(recipe) = session
        .recipe
        .as_ref()
        .filter(|_| session.session_type == SessionType::SubAgent)
    else {
        return text;
    };
    let task = recipe.prompt.as_deref().unwrap_or_default().trim();
    if !task.is_empty() {
        text.push_str(&format!(
            "\n\nFor reference, the task you were originally given:\n\n\
             <original-task>\n{task}\n</original-task>"
        ));
    }
    let request = messages
        .iter()
        .rev()
        .filter(|message| starts_user_turn(message))
        .map(Message::as_concat_text)
        .find(|text| text != DEFAULT_RESUME_INSTRUCTIONS)
        .unwrap_or_default();
    let request = request.trim();
    // A new delegate's first message is the task behind a "Subagent ID" line.
    if !request.is_empty() && (task.is_empty() || !request.ends_with(task)) {
        text.push_str(&format!(
            "\n\nThe latest request, which is the one you are working on:\n\n\
             <current-request>\n{request}\n</current-request>"
        ));
    }
    if recipe.response.is_some() {
        text.push_str(&format!(
            "\n\nWhen the work is done, you must still call the `{FINAL_OUTPUT_TOOL_NAME}` tool \
             with your final answer, in the format it describes."
        ));
    }
    text
}

fn has_unanswered_tool_requests(messages: &[Message]) -> bool {
    unanswered_tool_requests(messages).next().is_some()
}

pub struct SelfCompactOperation {
    provider: Arc<dyn Provider>,
    model_config: ModelConfig,
    max_turns: u32,
    templates: Templates,
    mode: CompactionMode,
    outcome_yielded: AtomicBool,
}

impl SelfCompactOperation {
    pub fn new(provider: Arc<dyn Provider>, model_config: ModelConfig, max_turns: u32) -> Self {
        Self {
            provider,
            model_config,
            max_turns,
            templates: Templates::default(),
            mode: CompactionMode::InBand,
            outcome_yielded: AtomicBool::new(false),
        }
    }

    pub fn with_templates(mut self, templates: Templates) -> Self {
        self.templates = templates;
        self
    }

    pub fn with_mode(mut self, mode: CompactionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Ends the turn so the user can decide what to do. A delegate has no user, and
    /// ending its turn would lose its work, so it carries on with its context intact.
    fn fail(
        &self,
        session: &Session,
        mut effects: Vec<GooseEffect>,
        reason: &str,
        prompt: &str,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        if session.session_type == SessionType::SubAgent && !emit.cancel_token().is_cancelled() {
            tracing::warn!(session.id = %session.id, reason, "delegate self-compaction failed");
            effects.push(self_compact_failed_continue_message(session).into());
            return applied(effects);
        }
        let notice = emit.message(self_compact_failed_notice(reason, prompt));
        effects.push(notice.into());
        self.outcome_yielded.store(true, Ordering::SeqCst);
        yielded_with(effects)
    }

    fn request_message(&self, prompt: &str) -> Message {
        let mut request = Message::user()
            .with_text(&self.templates.request)
            .with_metadata(MessageMetadata::agent_only());
        request.metadata.hide_response = true;
        request.metadata.set_operation_note(
            SELF_COMPACT_OP_NAME,
            NOTE_REQUEST,
            serde_json::json!(prompt),
        );
        request
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_standalone(
        &self,
        session: &Session,
        conversation: &Conversation,
        summarize_end: usize,
        request_index: Option<usize>,
        prompt: &str,
        turns_before: u32,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let span = chat_span(
            self.provider.as_ref(),
            &self.model_config,
            &session.id,
            "compaction",
        );

        let to_summarize =
            Conversation::new_unvalidated(conversation.messages()[..summarize_end].to_vec());

        let compact_result = tokio::select! {
            biased;
            _ = emit.cancelled() => {
                Err(anyhow::anyhow!("cancelled"))
            }
            res = compact_messages_with_kind(
                self.provider.as_ref(),
                &self.model_config,
                &session.id,
                &to_summarize,
                CompactionKind::SelfRequested,
            ).instrument(span.clone()) => res,
        };

        match compact_result {
            Ok(compaction) => {
                record_chat_usage(&span, &compaction.usage);

                let summary = compaction
                    .conversation
                    .messages()
                    .iter()
                    .rev()
                    .find(|m| m.is_compaction_summary())
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("standalone compaction produced no summary"))?;

                let new_conversation = build_compacted_conversation(
                    conversation.messages(),
                    request_index,
                    summary,
                    &resume_text(session, conversation.messages(), prompt),
                    turns_before,
                    emit,
                );

                applied([
                    GooseEffect::RecordUsage(Box::new(compaction.usage)),
                    GooseEffect::CompactConversation(new_conversation),
                ])
            }
            Err(err) => {
                span.record("error.type", "compaction_error");
                let is_cancelled = emit.cancel_token().is_cancelled();
                let reason = if is_cancelled {
                    "cancelled"
                } else {
                    &err.to_string()
                };
                let effects = match request_index {
                    Some(idx) => abandon_messages(&conversation.messages()[idx..])?,
                    None => Vec::new(),
                };
                self.fail(session, effects, reason, prompt, emit)
            }
        }
    }

    async fn harvest(
        &self,
        session: &Session,
        conversation: &Conversation,
        request_index: usize,
        prompt: &str,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = conversation.messages();
        let turn = messages_since_kickoff(conversation)?;
        let turn_start = messages.len() - turn.len();

        let replies: Vec<&Message> = messages[request_index + 1..]
            .iter()
            .filter(|message| message.role == Role::Assistant && message.error_kind().is_none())
            .collect();

        if let Some(kind) = trailing_error(conversation) {
            if kind != MessageErrorKind::ContextLengthExceeded {
                let reason = trailing_error_reason(conversation);
                let effects = abandon_messages(&messages[request_index..])?;
                return self.fail(session, effects, &reason, prompt, emit);
            }
        } else if replies.is_empty() {
            return not_applicable();
        }

        let turns_before = turns_taken(&messages[..request_index], turn_start);
        let text = replies
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(MessageContent::as_text)
            .collect::<Vec<_>>()
            .join("\n");
        let unusable = trailing_error(conversation).is_some()
            || text.trim().is_empty()
            || replies.iter().any(|message| {
                message.is_tool_call() || message.metadata.output_token_limit_reached
            });

        if unusable {
            return self
                .run_standalone(
                    session,
                    conversation,
                    request_index,
                    Some(request_index),
                    prompt,
                    turns_before,
                    emit,
                )
                .await;
        }

        let summary = summary_message(&text, &self.templates.summary);
        let new_conversation = build_compacted_conversation(
            messages,
            Some(request_index),
            summary,
            &resume_text(session, conversation.messages(), prompt),
            turns_before,
            emit,
        );
        applied([GooseEffect::CompactConversation(new_conversation)])
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for SelfCompactOperation {
    fn name(&self) -> &'static str {
        SELF_COMPACT_OP_NAME
    }

    async fn inference_tools(&self, session: &Session) -> Result<Vec<Tool>> {
        if self_compact_available(session, self.provider.as_ref()) {
            Ok(vec![self_compact_tool()])
        } else {
            Ok(Vec::new())
        }
    }

    async fn finalize_cancellation(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Vec<GooseEffect> {
        if self.outcome_yielded.load(Ordering::SeqCst) {
            return Vec::new();
        }
        let Ok(messages) = messages_since_kickoff(conversation) else {
            return Vec::new();
        };
        if let Some(prompt) = armed_prompt(messages) {
            self.outcome_yielded.store(true, Ordering::SeqCst);
            let all = conversation.messages();
            let turn_start = all.len() - messages.len();
            let mut effects = all
                .iter()
                .rposition(|message| message.is_agent_visible() && is_self_compact_request(message))
                .filter(|&idx| idx >= turn_start)
                .and_then(|idx| abandon_messages(&all[idx..]).ok())
                .unwrap_or_default();
            let notice = emit.message(self_compact_failed_notice("cancelled", &prompt));
            effects.push(notice.into());
            effects
        } else {
            Vec::new()
        }
    }

    async fn run(
        &self,
        session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let all_messages = conversation.messages();
        let messages = messages_since_kickoff(conversation)?;
        let turn_start = all_messages.len() - messages.len();

        if let Some(request_index) = all_messages
            .iter()
            .rposition(|message| message.is_agent_visible() && is_self_compact_request(message))
        {
            if request_index < turn_start {
                return applied(abandon_messages(&all_messages[request_index..turn_start])?);
            }
            let prompt = all_messages[request_index]
                .metadata
                .operation_note(SELF_COMPACT_OP_NAME, NOTE_REQUEST)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| armed_prompt(messages))
                .unwrap_or_default();
            return self
                .harvest(session, conversation, request_index, &prompt, emit)
                .await;
        }

        if has_active_compaction_request(messages)
            || super::ops_rolling_memory::awaits_rolling_memory_reply(conversation)
        {
            return not_applicable();
        }

        if let Some(prompt) = armed_prompt(messages) {
            if !has_unanswered_tool_requests(messages) {
                if !self_compact_available(session, self.provider.as_ref()) {
                    return self.fail(
                        session,
                        Vec::new(),
                        "self-compaction is no longer available in this session",
                        &prompt,
                        emit,
                    );
                }

                let turns = turns_taken(all_messages, turn_start);
                if turns >= self.max_turns {
                    self.outcome_yielded.store(true, Ordering::SeqCst);
                    let notice = emit.message(self_compact_skipped_notice(&prompt));
                    let max_turns = emit.message(
                        Message::assistant()
                            .with_error(MessageErrorKind::ResourceExhausted, MAX_TURNS_MESSAGE),
                    );
                    return yielded_with([notice.into(), max_turns.into()]);
                }

                emit.message(self_compact_progress_notice());

                return match self.mode {
                    CompactionMode::InBand => applied([self.request_message(&prompt).into()]),
                    CompactionMode::Standalone => {
                        self.run_standalone(
                            session,
                            conversation,
                            conversation.len(),
                            None,
                            &prompt,
                            turns,
                            emit,
                        )
                        .await
                    }
                };
            }
        }

        let self_compact_requests: Vec<ToolRequest> = unanswered_tool_requests(messages)
            .filter(|request| {
                request
                    .tool_call
                    .as_ref()
                    .is_ok_and(|call| call.name == SELF_COMPACT_TOOL_NAME)
            })
            .cloned()
            .collect();

        if !self_compact_requests.is_empty() {
            let mut response = Message::user();
            let ready = self_compact_ready(session, all_messages);
            let mut last_valid_prompt = None;

            for request in self_compact_requests {
                let result = if !self_compact_available(session, self.provider.as_ref()) {
                    Ok(CallToolResult::error(vec![ContentBlock::text(
                        "self_compact_and_resume is not available in this session",
                    )]))
                } else if !ready {
                    Ok(CallToolResult::error(vec![ContentBlock::text(
                        SELF_COMPACT_ALREADY_COMPACTED_MESSAGE,
                    )]))
                } else {
                    let tool_call = request.tool_call.as_ref().unwrap();
                    match validate_self_compact_args(tool_call.arguments.as_ref()) {
                        Ok(prompt) => {
                            last_valid_prompt = Some(prompt);
                            Ok(CallToolResult::success(vec![ContentBlock::text(
                                SELF_COMPACT_SUCCESS_MESSAGE,
                            )]))
                        }
                        Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(err)])),
                    }
                };
                response.add_tool_response_with_metadata(
                    request.id,
                    result,
                    request.metadata.as_ref(),
                );
            }

            if let Some(prompt) = last_valid_prompt {
                response.metadata.set_operation_note(
                    SELF_COMPACT_OP_NAME,
                    NOTE_ARMED,
                    serde_json::json!(prompt),
                );
            }

            let response = emit.message(response);
            return applied([response.into()]);
        }

        not_applicable()
    }
}

pub struct SelfCompactTurnLimitOperation {
    max_turns: u32,
}

impl SelfCompactTurnLimitOperation {
    pub fn new(max_turns: u32) -> Self {
        Self { max_turns }
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for SelfCompactTurnLimitOperation {
    fn name(&self) -> &'static str {
        "self_compact_turn_limit"
    }

    async fn run(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = messages_since_kickoff(conversation)?;
        if messages.last().and_then(Message::error_kind)
            == Some(MessageErrorKind::ResourceExhausted)
        {
            return yielded();
        }

        let Some(turns_before) = compacted_turns_before(conversation.messages()) else {
            return not_applicable();
        };

        let turns = turns_before + assistant_turn_count(messages);
        if ends_turn(messages) || turns < self.max_turns {
            return not_applicable();
        }

        let message =
            Message::assistant().with_error(MessageErrorKind::ResourceExhausted, MAX_TURNS_MESSAGE);
        let message = emit.message(message);
        yielded_with([message.into()])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_self_compact_tool_schema_and_annotations() {
        let tool = self_compact_tool();
        assert_eq!(tool.name, SELF_COMPACT_TOOL_NAME);
        assert_eq!(
            tool.description.as_deref(),
            Some(SELF_COMPACT_TOOL_DESCRIPTION)
        );
        let schema = &tool.input_schema;
        assert_eq!(schema.get("type").and_then(|v| v.as_str()), Some("object"));
        let properties = schema
            .get("properties")
            .and_then(|v| v.as_object())
            .expect("properties object");
        let prompt_prop = properties
            .get("prompt")
            .and_then(|v| v.as_object())
            .expect("prompt property");
        assert_eq!(
            prompt_prop.get("type").and_then(|v| v.as_str()),
            Some("string")
        );
        assert!(prompt_prop.get("description").is_some());
        let required = schema
            .get("required")
            .and_then(|v| v.as_array())
            .expect("required array");
        assert!(required.iter().any(|v| v.as_str() == Some("prompt")));

        let annotations = tool.annotations.expect("annotations present");
        assert_eq!(annotations.read_only_hint, Some(true));
        assert_eq!(annotations.destructive_hint, Some(false));
        assert_eq!(annotations.idempotent_hint, Some(false));
        assert_eq!(annotations.open_world_hint, Some(false));
        assert_eq!(
            annotations.title.as_deref(),
            Some("Self Compact and Resume")
        );
    }

    #[test]
    fn test_validate_self_compact_args_valid() {
        let args: JsonObject = serde_json::from_value(json!({
            "prompt": "Continue with implementing feature X"
        }))
        .unwrap();
        let res = validate_self_compact_args(Some(&args));
        assert_eq!(res.unwrap(), "Continue with implementing feature X");
    }

    #[test]
    fn test_validate_self_compact_args_missing() {
        assert!(validate_self_compact_args(None).is_err());
        let empty: JsonObject = serde_json::from_value(json!({})).unwrap();
        assert!(validate_self_compact_args(Some(&empty)).is_err());
    }

    #[test]
    fn test_validate_self_compact_args_not_a_string() {
        let args: JsonObject = serde_json::from_value(json!({
            "prompt": 12345
        }))
        .unwrap();
        assert!(validate_self_compact_args(Some(&args)).is_err());
    }

    #[test]
    fn test_validate_self_compact_args_empty_after_trim() {
        let args: JsonObject = serde_json::from_value(json!({
            "prompt": "   \n\t  "
        }))
        .unwrap();
        assert!(validate_self_compact_args(Some(&args)).is_err());
    }

    #[test]
    fn test_validate_self_compact_args_oversized() {
        let long_str = "a".repeat(SELF_COMPACT_PROMPT_MAX_CHARS + 1);
        let args: JsonObject = serde_json::from_value(json!({
            "prompt": long_str
        }))
        .unwrap();
        assert!(validate_self_compact_args(Some(&args)).is_err());
    }

    #[test]
    fn test_self_compact_messages_properties_self_compact() {
        let skipped = self_compact_skipped_notice("Resume after turns");
        assert_eq!(skipped.role, Role::Assistant);
        assert!(skipped.is_user_visible());
        assert!(skipped.is_agent_visible());
        assert!(skipped.id.is_some());
        assert_eq!(
            skipped
                .metadata
                .operation_note(SELF_COMPACT_OP_NAME, NOTE_OUTCOME)
                .and_then(|v| v.as_str()),
            Some(OUTCOME_SKIPPED)
        );
        assert!(skipped.as_concat_text().contains(
            "Self-compaction skipped: the turn limit was reached. Resume prompt (not delivered):\n\nResume after turns"
        ));

        let progress = self_compact_progress_notice();
        assert_eq!(progress.role, Role::Assistant);
        assert!(progress.is_user_visible());
        assert!(!progress.is_agent_visible());
        assert!(progress.content.iter().any(|c| match c {
            MessageContent::SystemNotification(n) => {
                n.notification_type == SystemNotificationType::InlineMessage
                    && n.msg.contains("Compacting context (self-requested)...")
            }
            _ => false,
        }));

        let note = self_compacted_note_message(1_700_000_000);
        assert_eq!(note.role, Role::Assistant);
        assert!(note.is_user_visible());
        assert!(!note.is_agent_visible());
        assert_eq!(note.as_concat_text(), SELF_COMPACTED_NOTE_TEXT);
        assert!(note.created >= 1_700_000_000);
        assert!(note.id.is_some());

        let resume = self_compact_resume_message("Resume now", 1_700_000_000, 3);
        assert_eq!(resume.role, Role::User);
        assert!(resume.is_user_visible());
        assert!(resume.is_agent_visible());
        assert!(resume.metadata.steer);
        assert_eq!(
            resume
                .metadata
                .operation_note(SELF_COMPACT_OP_NAME, NOTE_TURNS_BEFORE)
                .and_then(|v| v.as_u64()),
            Some(3)
        );
        assert_eq!(resume.as_concat_text(), "Resume now");
        assert!(resume.created >= 1_700_000_000);
        assert!(resume.id.is_some());

        let failed = self_compact_failed_notice("network error", "Resume prompt");
        assert_eq!(failed.role, Role::Assistant);
        assert!(failed.is_user_visible());
        assert!(failed.is_agent_visible());
        assert!(failed.id.is_some());
        assert_eq!(
            failed
                .metadata
                .operation_note(SELF_COMPACT_OP_NAME, NOTE_OUTCOME)
                .and_then(|v| v.as_str()),
            Some(OUTCOME_FAILED)
        );
        assert!(failed.as_concat_text().contains(
            "Self-compaction failed: network error. Context unchanged; the resume prompt was not delivered:\n\nResume prompt"
        ));
    }

    #[test]
    fn test_armed_prompt_derivation() {
        assert_eq!(armed_prompt(&[]), None);

        let mut msg1 = Message::user().with_text("kickoff");
        msg1.metadata
            .set_operation_note(SELF_COMPACT_OP_NAME, NOTE_ARMED, json!("prompt 1"));
        assert_eq!(armed_prompt(&[msg1.clone()]), Some("prompt 1".to_string()));

        let mut msg2 = Message::assistant().with_text("outcome");
        msg2.metadata
            .set_operation_note(SELF_COMPACT_OP_NAME, NOTE_OUTCOME, json!(OUTCOME_FAILED));
        assert_eq!(armed_prompt(&[msg1.clone(), msg2.clone()]), None);

        let mut msg3 = Message::user().with_text("tool resp");
        msg3.metadata
            .set_operation_note(SELF_COMPACT_OP_NAME, NOTE_ARMED, json!("prompt 2"));
        assert_eq!(
            armed_prompt(&[msg1.clone(), msg3.clone()]),
            Some("prompt 2".to_string())
        );

        assert_eq!(
            armed_prompt(&[msg1, msg2, msg3]),
            Some("prompt 2".to_string())
        );
    }

    #[test]
    fn test_compacted_turns_before_derivation() {
        assert_eq!(compacted_turns_before(&[]), None);

        let resume = self_compact_resume_message("Resume", 1_700_000_000, 4);
        assert_eq!(
            compacted_turns_before(std::slice::from_ref(&resume)),
            Some(4)
        );

        let mut steer = Message::user().with_text("steer message");
        steer.metadata.steer = true;
        assert_eq!(compacted_turns_before(&[resume.clone(), steer]), Some(4));

        let assistant = Message::assistant().with_text("working");
        assert_eq!(
            compacted_turns_before(&[resume.clone(), assistant]),
            Some(4)
        );

        let genuine_user = Message::user().with_text("genuine user message");
        assert_eq!(compacted_turns_before(&[resume, genuine_user]), None);
    }

    fn delegate_with_task(task: &str) -> Session {
        let mut recipe = crate::recipe::Recipe::from_content(
            "title: t\ndescription: d\nprompt: p\nresponse:\n  json_schema:\n    type: object\n",
        )
        .unwrap();
        recipe.prompt = Some(task.to_string());
        Session {
            session_type: SessionType::SubAgent,
            recipe: Some(recipe),
            ..Default::default()
        }
    }

    #[test]
    fn test_resume_text_skips_the_default_resume_instructions() {
        let session = delegate_with_task("Task A");
        let first = Message::user().with_text("Subagent ID: x\n\nTask A");
        let follow_up = Message::user().with_text("Also cover the tests");
        let default = Message::user().with_text(DEFAULT_RESUME_INSTRUCTIONS);

        let text = resume_text(
            &session,
            &[first.clone(), follow_up, default.clone()],
            "Go on",
        );
        assert!(text.contains("<current-request>\nAlso cover the tests"));
        assert!(!text.contains(DEFAULT_RESUME_INSTRUCTIONS));

        let text = resume_text(&session, &[first, default], "Go on");
        assert!(text.contains("<original-task>\nTask A") && !text.contains("<current-request>"));
    }

    #[test]
    fn test_failed_attempt_only_blocks_its_own_turn() {
        let mut session = delegate_with_task("Task A");
        session.usage.total_tokens = Some(262_000);
        let mut messages = vec![
            Message::user().with_text("Task A"),
            self_compact_failed_continue_message(&session),
        ];
        session.usage.total_tokens = Some(270_000);
        assert!(!self_compact_ready(&session, &messages));
        messages.push(Message::user().with_text("Also cover the tests"));
        assert!(self_compact_ready(&session, &messages));
    }

    struct DummyTestProvider;
    #[async_trait]
    impl Provider for DummyTestProvider {
        fn get_name(&self) -> &str {
            "dummy"
        }
        async fn stream(
            &self,
            _model_config: &ModelConfig,
            _system_prompt: &str,
            _messages: &[Message],
            _tools: &[Tool],
        ) -> Result<crate::providers::base::MessageStream, oi_kit_providers::errors::ProviderError>
        {
            unimplemented!()
        }
    }

    fn test_emitter() -> Emitter {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        Emitter::new(tx, tokio_util::sync::CancellationToken::new())
    }

    #[tokio::test]
    async fn test_self_compact_turn_limit_operation() {
        let op = SelfCompactTurnLimitOperation::new(3);
        let session = Session::default();
        let emit = test_emitter();

        let conv1 = Conversation::new_unvalidated(vec![
            Message::user().with_text("start"),
            Message::assistant().with_text("done"),
        ]);
        let res1 = op.run(&session, &conv1, &emit).await.unwrap();
        assert!(matches!(res1, OperationResult::NotApplicable));

        let resume = self_compact_resume_message("Resume", 1_700_000_000, 2);
        let asst = Message::assistant();
        let mut tool_resp = Message::user();
        tool_resp.add_tool_response_with_metadata(
            "call_id",
            Ok(rmcp::model::CallToolResult::success(vec![
                ContentBlock::text("ok"),
            ])),
            None,
        );
        let conv2 = Conversation::new_unvalidated(vec![resume, asst, tool_resp]);
        let res2 = op.run(&session, &conv2, &emit).await.unwrap();
        assert!(matches!(res2, OperationResult::Applied(_)));

        let err_msg =
            Message::assistant().with_error(MessageErrorKind::ResourceExhausted, MAX_TURNS_MESSAGE);
        let conv3 = Conversation::new_unvalidated(vec![
            self_compact_resume_message("Resume", 1_700_000_000, 2),
            err_msg,
        ]);
        let res3 = op.run(&session, &conv3, &emit).await.unwrap();
        assert!(
            matches!(res3, OperationResult::Applied(ref a) if a.status == crate::agents::state_machine::RunStatus::Yielded && a.effects.is_empty())
        );
    }

    #[tokio::test]
    async fn test_finalize_cancellation_guards() {
        let provider = Arc::new(DummyTestProvider);
        let op = SelfCompactOperation::new(provider, ModelConfig::new("mock"), 5);
        let session = Session::default();
        let emit = test_emitter();

        let mut tool_resp = Message::user();
        tool_resp.metadata.set_operation_note(
            SELF_COMPACT_OP_NAME,
            NOTE_ARMED,
            json!("cancel test prompt"),
        );
        let conv =
            Conversation::new_unvalidated(vec![Message::user().with_text("kickoff"), tool_resp]);

        let effects = op.finalize_cancellation(&session, &conv, &emit).await;
        assert_eq!(effects.len(), 1);

        let effects2 = op.finalize_cancellation(&session, &conv, &emit).await;
        assert!(effects2.is_empty());
    }

    #[tokio::test]
    async fn test_finalize_cancellation_skips_prompt_with_persisted_outcome() {
        let provider = Arc::new(DummyTestProvider);
        let op = SelfCompactOperation::new(provider, ModelConfig::new("mock"), 5);
        let session = Session::default();
        let emit = test_emitter();

        let mut tool_resp = Message::user();
        tool_resp.metadata.set_operation_note(
            SELF_COMPACT_OP_NAME,
            NOTE_ARMED,
            json!("cancel test prompt"),
        );
        let conv = Conversation::new_unvalidated(vec![
            Message::user().with_text("kickoff"),
            tool_resp,
            self_compact_failed_notice("cancelled", "cancel test prompt"),
        ]);

        let effects = op.finalize_cancellation(&session, &conv, &emit).await;
        assert!(effects.is_empty());
    }

    #[test]
    fn test_awaits_self_compact_reply_tracks_latest_agent_visible_message() {
        let mut req = Message::user()
            .with_text("compact request")
            .with_metadata(MessageMetadata::agent_only());
        req.metadata.hide_response = true;
        req.metadata
            .set_operation_note(SELF_COMPACT_OP_NAME, NOTE_REQUEST, json!("resume prompt"));

        let conv_awaiting = Conversation::new_unvalidated(vec![
            Message::user().with_text("kickoff"),
            req.clone(),
            Message::assistant()
                .with_text("user-only notice")
                .user_only(),
        ]);
        assert!(awaits_self_compact_reply(&conv_awaiting));

        let conv_replied = Conversation::new_unvalidated(vec![
            Message::user().with_text("kickoff"),
            req.clone(),
            Message::assistant().with_text("summary").agent_only(),
        ]);
        assert!(!awaits_self_compact_reply(&conv_replied));

        let hidden_req = req.with_metadata(MessageMetadata::invisible());
        let conv_hidden =
            Conversation::new_unvalidated(vec![Message::user().with_text("kickoff"), hidden_req]);
        assert!(!awaits_self_compact_reply(&conv_hidden));
    }
}

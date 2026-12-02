// Modified by Jonathan Mohrbacher, 2026: self-compaction kind; rolling memory module.
pub mod rolling;
pub use oi_kit_context_management::structured;

use std::sync::Arc;

use crate::conversation::message::{Message, MessageContent, MessageMetadata};
use crate::conversation::Conversation;
use crate::providers::base::Provider;
#[cfg(test)]
use crate::providers::base::{stream_from_single_message, MessageStream};
use crate::{config::Config, token_counter::create_token_counter};
use anyhow::Result;
use indoc::indoc;
use oi_kit_agent::compaction::{
    CONVERSATION_CONTINUATION_TEXT, MANUAL_COMPACT_CONTINUATION_TEXT, TOOL_LOOP_CONTINUATION_TEXT,
};
use oi_kit_providers::conversation::token_usage::ProviderUsage;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::Role;
#[cfg(test)]
use rmcp::model::{Annotations, ContentBlock, TextContent};
use tracing::log::warn;
use tracing::Instrument;

pub use oi_kit_context_management::DEFAULT_COMPACTION_THRESHOLD;

/// Starts compaction with headroom below OpenAI's long-context price tier
/// (above 272k input tokens). This is not a maximum request size.
pub const DEFAULT_AUTO_COMPACT_TOKEN_LIMIT: usize = 225_000;

pub(crate) const TOOLCALL_SUMMARIZATION_BATCH_SIZE: usize = 10;

/// The configured threshold, lowered so compaction starts by the token limit.
pub fn auto_compact_threshold(context_limit: usize) -> f64 {
    let config = Config::global();
    capped_compaction_threshold(
        config
            .get_param::<f64>("GOOSE_AUTO_COMPACT_THRESHOLD")
            .unwrap_or(DEFAULT_COMPACTION_THRESHOLD),
        config
            .get_param::<usize>("GOOSE_AUTO_COMPACT_TOKEN_LIMIT")
            .unwrap_or(DEFAULT_AUTO_COMPACT_TOKEN_LIMIT),
        context_limit,
    )
}

/// `threshold` of the context, but never more than `token_limit` tokens.
pub fn capped_compaction_threshold(
    threshold: f64,
    token_limit: usize,
    context_limit: usize,
) -> f64 {
    if threshold <= 0.0 || threshold >= 1.0 || context_limit == 0 {
        return threshold;
    }
    threshold.min(token_limit as f64 / context_limit as f64)
}

pub(crate) fn tool_pair_summarization_enabled() -> bool {
    Config::global()
        .get_param::<bool>("GOOSE_TOOL_PAIR_SUMMARIZATION")
        .unwrap_or(false)
}

const CONVERSATION_CONTINUATION_TEXT: &str =
    "Your context was compacted. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Just continue the conversation naturally based on the summarized context.";

const TOOL_LOOP_CONTINUATION_TEXT: &str =
    "Your context was compacted. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Continue calling tools as necessary to complete the task.";

const MANUAL_COMPACT_CONTINUATION_TEXT: &str =
    "Your context was compacted at the user's request. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Just continue the conversation naturally based on the summarized context.";

pub const SELF_COMPACT_CONTINUATION_TEXT: &str =
    "You compacted your own context. The previous message contains a summary of the conversation so far.\nThe next user message is the resumption prompt you wrote before compacting. Act on it.\nDo not mention that you read a summary or that conversation summarization occurred.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionKind {
    Auto,
    Manual,
    SelfRequested,
}
/// Summaries persisted before the `compaction_summary` flag existed are known
/// by the continuation text compaction merges into them. Conversation repair
/// may have concatenated it onto the summary text, so match the tail.
pub fn is_compaction_summary(message: &Message) -> bool {
    message.is_compaction_summary()
        || (message.is_agent_visible()
            && !message.metadata.user_visible
            && message.content.iter().any(|content| match content {
                MessageContent::Text(text) => [
                    CONVERSATION_CONTINUATION_TEXT,
                    TOOL_LOOP_CONTINUATION_TEXT,
                    MANUAL_COMPACT_CONTINUATION_TEXT,
                    SELF_COMPACT_CONTINUATION_TEXT,
                ]
                .iter()
                .any(|continuation| text.text.ends_with(continuation)),
                _ => false,
            }))
}

pub struct CompactionResult {
    pub conversation: Conversation,
    /// Billable usage of the summarization call, counting the raw model
    /// output even when it is rewritten to the rendered structured summary.
    pub usage: ProviderUsage,
    /// Estimated tokens of the agent-visible context retained after
    /// compaction. Smaller than the billable output when the raw response was
    /// rewritten to the rendered structured summary.
    pub retained_context_tokens: i64,
}

struct RefCompactionModel<'a> {
    provider: &'a dyn Provider,
    model_config: &'a ModelConfig,
    session_id: &'a str,
}

#[async_trait::async_trait]
impl oi_kit_context_management::CompactionModel for RefCompactionModel<'_> {
    async fn complete(
        &self,
        system: &str,
        messages: &[Message],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let span = oi_kit_agent::inference::chat_span(
            self.provider,
            self.model_config,
            self.session_id,
            "compaction",
        );
        let result = crate::model_config::complete_one_shot(
            self.provider,
            self.model_config,
            self.session_id,
            system,
            messages,
            &[],
        )
        .instrument(span.clone())
        .await;
        match &result {
            Ok((_, usage)) => oi_kit_agent::inference::record_chat_usage(&span, usage),
            Err(error) => {
                span.record("error.type", error.telemetry_type());
            }
        }
        result
    }
}

/// Compact messages by summarizing them
///
/// This function performs the actual compaction by summarizing messages and updating
/// their visibility metadata. It does not check thresholds - use `check_if_compaction_needed`
/// first to determine if compaction is necessary.
///
/// # Arguments
/// * `provider` - The provider to use for summarization
/// * `session_id` - The session to use for summarization
/// * `conversation` - The current conversation history
/// * `kind` - The kind of compaction (Auto, Manual, SelfRequested)
pub async fn compact_messages_with_kind(
    provider: &dyn Provider,
    model_config: &ModelConfig,
    session_id: &str,
    conversation: &Conversation,
    kind: CompactionKind,
) -> Result<CompactionResult> {
    info!("Performing message compaction");

    let messages = conversation.messages();

    let has_text_only = |msg: &Message| {
        let has_text = msg
            .content
            .iter()
            .any(|c| matches!(c, MessageContent::Text(_)));
        let has_tool_content = msg.content.iter().any(|c| {
            matches!(
                c,
                MessageContent::ToolRequest(_) | MessageContent::ToolResponse(_)
            )
        });
        has_text && !has_tool_content
    };

    // Turn-context events are agent-appended, never the message to preserve.
    let (preserved_user_message, preserved_idx, is_most_recent) = if kind == CompactionKind::Auto {
        let found_msg = messages.iter().enumerate().rev().find_map(|(idx, msg)| {
            if !msg.is_agent_visible()
                || msg.is_turn_context()
                || !matches!(msg.role, rmcp::model::Role::User)
            {
                return None;
            }

            let projected = msg.agent_visible_content();
            if !has_text_only(&projected) {
                return None;
            }

            let preserved = projected
                .content
                .into_iter()
                .filter(|content| matches!(content, MessageContent::Text(_)))
                .fold(
                    Message::user().with_metadata(MessageMetadata::agent_only()),
                    Message::with_content,
                );
            Some((idx, preserved))
        });

        if let Some((idx, msg)) = found_msg {
            let is_last = messages[idx + 1..].iter().all(Message::is_turn_context);
            (Some(msg), Some(idx), is_last)
        } else {
            (None, None, false)
        }
    } else {
        (None, None, false)
    };

    let messages_to_compact = messages.as_slice();
    let summarizable = Conversation::new_unvalidated(
        messages_to_compact
            .iter()
            .filter(|msg| !msg.is_turn_context())
            .cloned(),
    )
    .agent_visible_messages();

    let model = RefCompactionModel {
        provider,
        model_config,
        session_id,
    };
    let templates = compaction_templates()?;
    let oi_kit_context_management::Summary {
        message: summary_message,
        usage: summarization_usage,
    } = oi_kit_context_management::summarize(
        &model,
        Some(&GooseTokenEstimator),
        &templates,
        &summarizable,
    )
    .await?;

    // Create the final message list with updated visibility metadata:
    // 1. Original messages become user_visible but not agent_visible
    // 2. Summary message becomes agent_visible but not user_visible
    // 3. Assistant messages to continue the conversation are also agent_visible but not user_visible
    let mut final_messages = Vec::new();

    for msg in messages_to_compact {
        let updated_metadata = msg.metadata.clone().with_agent_invisible();
        let updated_msg = msg.clone().with_metadata(updated_metadata);
        final_messages.push(updated_msg);
    }

    let summary_msg =
        summary_message.with_metadata(MessageMetadata::agent_only().with_compaction_summary());

    let mut continuation_messages = vec![summary_msg];

    let continuation_text = match kind {
        CompactionKind::SelfRequested => SELF_COMPACT_CONTINUATION_TEXT,
        CompactionKind::Manual => MANUAL_COMPACT_CONTINUATION_TEXT,
        CompactionKind::Auto => {
            if is_most_recent {
                CONVERSATION_CONTINUATION_TEXT
            } else {
                TOOL_LOOP_CONTINUATION_TEXT
            }
        }
    };

    let continuation_msg = Message::assistant()
        .with_text(continuation_text)
        .with_metadata(MessageMetadata::agent_only());
    let continuation_created = continuation_msg.created;
    continuation_messages.push(continuation_msg);

    let (merged_continuation, _issues) =
        crate::conversation::merge_consecutive_messages(continuation_messages);
    final_messages.extend(merged_continuation);

    if let Some(mut user_msg) = preserved_user_message {
        user_msg.created = continuation_created;
        final_messages.push(user_msg);
    }

    // Carry the turn's own context event (it follows the preserved prompt) so
    // a mid-turn retry keeps it; anything earlier belongs to a previous turn.
    if let Some(carry_from) = preserved_idx.map(|idx| idx + 1) {
        if let Some(turn_context) = messages_to_compact[carry_from..]
            .iter()
            .rev()
            .find(|msg| msg.is_turn_context() && msg.is_agent_visible())
        {
            let mut carried = turn_context.clone();
            carried.id = None;
            // Storage reloads order by created_timestamp; the copy must keep
            // its appended position, not resurface at the original event's time.
            if let Some(latest) = final_messages.iter().map(|msg| msg.created).max() {
                carried.created = carried.created.max(latest);
            }
            final_messages.push(carried);
        }
    }

    let conversation = Conversation::new_unvalidated(final_messages);
    let retained_context_tokens = match count_context_tokens(conversation.messages()).await {
        Ok(tokens) => tokens,
        Err(error) => {
            warn!("Failed to count retained context tokens, using billable output tokens: {error}");
            summarization_usage.usage.output_tokens.unwrap_or(0)
        }
    };

    Ok(CompactionResult {
        conversation,
        usage: summarization_usage,
        retained_context_tokens,
    })
}

pub async fn compact_messages(
    provider: &dyn Provider,
    model_config: &ModelConfig,
    session_id: &str,
    conversation: &Conversation,
    manual_compact: bool,
) -> Result<CompactionResult> {
    compact_messages_with_kind(
        provider,
        model_config,
        session_id,
        conversation,
        if manual_compact {
            CompactionKind::Manual
        } else {
            CompactionKind::Auto
        },
    )
    .await
}
/// Estimate the tokens of the agent-visible messages, counted the same way
/// as the fallback estimation in `check_if_compaction_needed`.
pub(crate) async fn count_context_tokens(messages: &[Message]) -> Result<i64> {
    let counter = create_token_counter()
        .await
        .map_err(|error| anyhow::anyhow!("Failed to create token counter: {error}"))?;
    let total: usize = messages
        .iter()
        .filter(|message| message.is_agent_visible())
        .map(|message| counter.count_message_tokens(message))
        .sum();
    Ok(total.try_into()?)
}

/// Check if messages exceed the auto-compaction threshold
pub async fn check_if_compaction_needed(
    provider: &dyn Provider,
    conversation: &Conversation,
    threshold_override: Option<f64>,
    session: &crate::session::Session,
) -> Result<bool> {
    if provider.manages_own_context() {
        return Ok(false);
    }

    let messages = conversation.messages();

    let model_config = session
        .model_config
        .clone()
        .unwrap_or_else(|| ModelConfig::new("unknown"));
    let context_limit =
        crate::context_limit::get_context_limit(provider, &model_config.model_name).await?;
    let threshold = threshold_override.unwrap_or_else(|| auto_compact_threshold(context_limit));

    let (current_tokens, _token_source) = match session.usage.total_tokens {
        Some(tokens) => (tokens as usize, "session metadata"),
        None => {
            let token_counter = create_token_counter()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create token counter: {}", e))?;

            let estimated: usize = messages
                .iter()
                .filter(|message| message.is_agent_visible())
                .map(|message| token_counter.count_message_tokens(message))
                .sum();

            (estimated, "estimated")
        }
    };

    let usage_ratio = current_tokens as f64 / context_limit as f64;

    let needs_compaction = if threshold <= 0.0 || threshold >= 1.0 {
        false // Auto-compact is disabled.
    } else {
        usage_ratio > threshold
    };
    Ok(needs_compaction)
}

pub(crate) struct GooseCompactionModel {
    provider: Arc<dyn Provider>,
    model_config: ModelConfig,
}

impl GooseCompactionModel {
    pub(crate) fn new(provider: Arc<dyn Provider>, model_config: ModelConfig) -> Self {
        Self {
            provider,
            model_config,
        }
    }
}

#[async_trait::async_trait]
impl oi_kit_context_management::CompactionModel for GooseCompactionModel {
    async fn complete(
        &self,
        system: &str,
        messages: &[Message],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let session_id = crate::session_context::current_session_id().unwrap_or_default();
        let span = oi_kit_agent::inference::chat_span(
            self.provider.as_ref(),
            &self.model_config,
            &session_id,
            "compaction",
        );
        let result = crate::model_config::complete_one_shot(
            self.provider.as_ref(),
            &self.model_config,
            &session_id,
            system,
            messages,
            &[],
        )
        .instrument(span.clone())
        .await;
        match &result {
            Ok((_, usage)) => oi_kit_agent::inference::record_chat_usage(&span, usage),
            Err(error) => {
                span.record("error.type", error.telemetry_type());
            }
        }
        result
    }
}

pub(crate) struct GooseTokenEstimator;

#[async_trait::async_trait]
impl oi_kit_context_management::TokenEstimator for GooseTokenEstimator {
    async fn count_chat_tokens(&self, system: &str, messages: &[Message]) -> usize {
        match create_token_counter().await {
            Ok(counter) => counter.count_chat_tokens(system, messages, &[]),
            Err(error) => {
                warn!("Failed to create token counter: {error}");
                0
            }
        }
    }

    async fn count_text_tokens(&self, text: &str) -> usize {
        match create_token_counter().await {
            Ok(counter) => counter.count_tokens(text),
            Err(error) => {
                warn!("Failed to create token counter: {error}");
                0
            }
        }
    }
}

pub(crate) fn compaction_templates() -> Result<oi_kit_context_management::Templates> {
    Ok(oi_kit_context_management::Templates {
        compaction: crate::prompt_template::template_source("compaction.md")?,
        summary: crate::prompt_template::template_source("compaction_summary.md")?,
        request: crate::prompt_template::template_source("compaction_request.md")?,
    })
}

pub use oi_kit_context_management::format_message_for_compacting;

pub fn compute_tool_call_cutoff(context_limit: usize, compaction_threshold: f64) -> usize {
    let threshold = if compaction_threshold > 0.0 && compaction_threshold <= 1.0 {
        compaction_threshold
    } else {
        DEFAULT_COMPACTION_THRESHOLD
    };
    let effective_limit = (context_limit as f64 * threshold) as usize;
    (3 * effective_limit / 20_000).clamp(10, 500)
}

pub fn tool_ids_to_summarize(
    conversation: &Conversation,
    cutoff: usize,
    protect_last_n: usize,
) -> Vec<String> {
    let messages = conversation.messages();

    let mut tool_call_ids: Vec<String> = Vec::new();

    for msg in messages.iter() {
        if !msg.is_agent_visible() {
            continue;
        }

        for content in &msg.content {
            if let MessageContent::ToolRequest(req) = content {
                tool_call_ids.push(req.id.clone());
            }
        }
    }

    // Never summarize the last N tool calls (current turn)
    let eligible = tool_call_ids.len().saturating_sub(protect_last_n);
    if eligible <= cutoff + TOOLCALL_SUMMARIZATION_BATCH_SIZE {
        return Vec::new();
    }

    tool_call_ids
        .into_iter()
        .take(TOOLCALL_SUMMARIZATION_BATCH_SIZE)
        .collect()
}

fn agent_visible_tool_pair(conversation: &Conversation, tool_id: &str) -> Result<Vec<Message>> {
    let matching_messages = conversation
        .messages()
        .iter()
        .filter(|m| {
            m.content.iter().any(|c| match c {
                MessageContent::ToolRequest(req) => req.id == tool_id,
                MessageContent::ToolResponse(resp) => resp.id == tool_id,
                _ => false,
            })
        })
        .cloned()
        .collect::<Vec<_>>();
    let matching_messages =
        Conversation::new_unvalidated(matching_messages).agent_visible_messages();

    let has_request = matching_messages.iter().any(|message| {
        message.content.iter().any(
            |content| matches!(content, MessageContent::ToolRequest(request) if request.id == tool_id),
        )
    });
    let has_response = matching_messages.iter().any(|message| {
        message.content.iter().any(
            |content| matches!(content, MessageContent::ToolResponse(response) if response.id == tool_id),
        )
    });
    if !has_request || !has_response {
        return Err(anyhow::anyhow!(
            "No agent-visible tool pair found for tool id: {}",
            tool_id
        ));
    }
    Ok(matching_messages)
}

pub async fn summarize_tool_call(
    provider: &dyn Provider,
    model_config: &ModelConfig,
    session_id: &str,
    conversation: &Conversation,
    tool_id: &str,
) -> Result<Message> {
    let matching_messages = agent_visible_tool_pair(conversation, tool_id)?;

    let formatted = matching_messages
        .iter()
        .map(format_message_for_compacting)
        .collect::<Vec<_>>()
        .join("\n");

    let user_message = Message::user().with_text(formatted);
    let summarization_request = vec![user_message];

    let system_prompt = indoc! {r#"
                Your task is to summarize a tool call & response pair to save tokens.

                Reply with a single message that describes what happened. Typically a tool call
                asks for something using a bunch of parameters and then the result is also some
                structured output. So the tool might ask to look up something on github and the
                reply might be a json document. So you could reply with something like:

                "A call to github was made to get the project status"

                if that is what it was.
            "#};

    let (mut response, _) = crate::model_config::complete_one_shot(
        provider,
        model_config,
        session_id,
        system_prompt,
        &summarization_request,
        &[],
    )
    .await?;

    response.role = Role::User;
    response.created = matching_messages.last().unwrap().created;
    response.metadata = MessageMetadata::agent_only();

    Ok(response.with_generated_id())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use oi_kit_providers::conversation::token_usage::Usage;
    use rmcp::model::{CallToolRequestParams, Tool};

    #[test]
    fn summaries_written_before_the_flag_are_still_recognized() {
        let legacy = Message::assistant()
            .with_text("# Conversation Summary\nWe were adding a test.")
            .with_text(CONVERSATION_CONTINUATION_TEXT)
            .with_metadata(MessageMetadata::agent_only());
        let ordinary = Message::assistant()
            .with_text("Continuing.")
            .with_metadata(MessageMetadata::agent_only());
        let quoted = Message::assistant().with_text(CONVERSATION_CONTINUATION_TEXT);

        assert!(is_compaction_summary(&legacy));
        assert!(!is_compaction_summary(&ordinary));
        assert!(!is_compaction_summary(&quoted));

        // The report repairs the conversation first, which concatenates the
        // summary's text blocks.
        let (repaired, _) =
            crate::conversation::fix_conversation(Conversation::new_unvalidated(vec![
                Message::user().with_text("hi"),
                legacy,
                Message::user().with_text("next"),
            ]));
        assert_eq!(repaired.messages()[1].content.len(), 1);
        assert!(is_compaction_summary(&repaired.messages()[1]));
    }

    fn create_tool_pair(
        call_id: &str,
        response_id: &str,
        tool_name: &str,
        response_text: &str,
    ) -> Vec<Message> {
        vec![
            Message::assistant()
                .with_tool_request(
                    call_id,
                    Ok(CallToolRequestParams::new(tool_name.to_string())),
                )
                .with_id(call_id),
            Message::user()
                .with_tool_response(
                    call_id,
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text(response_text),
                    ])),
                )
                .with_id(response_id),
        ]
    }

    struct MockProvider {
        message: Message,
        config: ModelConfig,
        captured_systems: std::sync::Mutex<Vec<String>>,
    }

    impl MockProvider {
        fn new(message: Message, context_limit: usize) -> Self {
            Self {
                message,
                config: ModelConfig {
                    model_name: "test".to_string(),
                    context_limit: Some(context_limit),
                    temperature: None,
                    max_tokens: None,
                    toolshim: false,
                    toolshim_model: None,
                    request_params: None,
                    reasoning: None,
                    supports_vision: None,
                    request_headers: None,
                },
                captured_systems: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn captured_systems(&self) -> Vec<String> {
            self.captured_systems.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl Provider for MockProvider {
        fn get_name(&self) -> &str {
            "mock"
        }

        async fn stream(
            &self,
            _model_config: &ModelConfig,
            system: &str,
            _messages: &[Message],
            _tools: &[Tool],
        ) -> Result<MessageStream, ProviderError> {
            self.captured_systems
                .lock()
                .unwrap()
                .push(system.to_string());
            let message = self.message.clone();
            let usage = ProviderUsage::new("mock-model".to_string(), Usage::default());
            Ok(stream_from_single_message(message, usage))
        }

        async fn get_context_limit(&self, _model: &str, override_limit: Option<usize>) -> usize {
            override_limit.unwrap_or_else(|| self.config.context_limit())
        }
    }

    #[tokio::test]
    async fn tool_pair_summary_projects_nested_audiences_before_provider_input() {
        let provider = MockProvider::new(Message::assistant().with_text("summary"), 1000);
        let conversation =
            Conversation::new_unvalidated([
                Message::assistant()
                    .with_tool_request("tool_0", Ok(CallToolRequestParams::new("read_file"))),
                Message::user().with_tool_response(
                    "tool_0",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text("visible result"),
                        ContentBlock::Text(TextContent::new("user-only secret").with_annotations(
                            Annotations::default().with_audience(vec![Role::User]),
                        )),
                    ])),
                ),
            ]);

        let projected = agent_visible_tool_pair(&conversation, "tool_0").unwrap();
        let formatted = projected
            .iter()
            .map(format_message_for_compacting)
            .collect::<Vec<_>>()
            .join("\n");

        assert!(formatted.contains("visible result"));
        assert!(!formatted.contains("user-only secret"));

        let user_only_conversation =
            Conversation::new_unvalidated([
                Message::assistant()
                    .with_tool_request("tool_1", Ok(CallToolRequestParams::new("read_file"))),
                Message::user().with_tool_response(
                    "tool_1",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::Text(TextContent::new("user-only secret").with_annotations(
                            Annotations::default().with_audience(vec![Role::User]),
                        )),
                    ])),
                ),
            ]);
        let user_only_formatted = agent_visible_tool_pair(&user_only_conversation, "tool_1")
            .unwrap()
            .iter()
            .map(format_message_for_compacting)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!user_only_formatted.contains("user-only secret"));

        summarize_tool_call(
            &provider,
            &provider.config,
            "test-session-id",
            &conversation,
            "tool_0",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn tool_pair_summary_rejects_agent_hidden_response() {
        let provider = MockProvider::new(Message::assistant().with_text("summary"), 1000);
        let conversation = Conversation::new_unvalidated([
            Message::assistant()
                .with_tool_request("tool_0", Ok(CallToolRequestParams::new("read_file"))),
            Message::user()
                .with_tool_response(
                    "tool_0",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text("user-only secret"),
                    ])),
                )
                .with_metadata(MessageMetadata::user_only()),
        ]);

        let error = summarize_tool_call(
            &provider,
            &provider.config,
            "test-session-id",
            &conversation,
            "tool_0",
        )
        .await
        .unwrap_err();

        assert!(error.to_string().contains("No agent-visible tool pair"));
    }

    #[test]
    fn test_compute_tool_call_cutoff_scales_with_context() {
        // Default threshold (0.8)
        assert_eq!(compute_tool_call_cutoff(128_000, 0.8), 15); // 102K effective
        assert_eq!(compute_tool_call_cutoff(200_000, 0.8), 24); // 160K effective
        assert_eq!(compute_tool_call_cutoff(1_000_000, 0.8), 120); // 800K effective
                                                                   // Clamp at minimum
        assert_eq!(compute_tool_call_cutoff(50_000, 0.8), 10);
        assert_eq!(compute_tool_call_cutoff(10_000, 0.8), 10);
        // Clamp at maximum (500)
        assert_eq!(compute_tool_call_cutoff(10_000_000, 0.8), 500);
        // Lower compaction threshold means earlier summarization
        assert_eq!(compute_tool_call_cutoff(200_000, 0.3), 10); // 60K effective
        assert_eq!(compute_tool_call_cutoff(1_000_000, 0.5), 75); // 500K effective
                                                                  // Invalid threshold falls back to default 0.8
        assert_eq!(compute_tool_call_cutoff(200_000, 0.0), 24); // falls back to 0.8
        assert_eq!(compute_tool_call_cutoff(200_000, -1.0), 24); // falls back to 0.8
    }

    #[test]
    fn test_tool_ids_to_summarize_triggers_at_cutoff_plus_batch() {
        // cutoff=5, so we need >5+10=15 to trigger. 15 exactly should NOT trigger.
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..15 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);
        let result = tool_ids_to_summarize(&conversation, 5, 0);
        assert!(result.is_empty(), "Exactly cutoff+batch should not trigger");

        // 16 tool calls: now exceeds cutoff+10, should return a batch of 10
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..16 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);
        let result = tool_ids_to_summarize(&conversation, 5, 0);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);
        assert_eq!(result[0], "call0");
        assert_eq!(result[9], "call9");
    }

    #[test]
    fn test_tool_ids_to_summarize_protects_current_turn() {
        // 20 tool pairs, cutoff=2 → 20 > 12, would normally trigger
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..20 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);

        // No protection: 20 eligible, 20 > 12 → batch of 10
        let result = tool_ids_to_summarize(&conversation, 2, 0);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);

        // Protect last 8: 12 eligible, 12 <= 12 → nothing
        let result = tool_ids_to_summarize(&conversation, 2, 8);
        assert!(
            result.is_empty(),
            "Should not summarize when protected count leaves eligible <= cutoff + batch"
        );

        // Protect last 7: 13 eligible, 13 > 12 → batch of 10
        let result = tool_ids_to_summarize(&conversation, 2, 7);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);
        assert_eq!(result[0], "call0");
    }

    #[tokio::test]
    async fn self_compact_kind_selects_continuation_and_drops_preserved_prompt() {
        let provider = MockProvider::new(Message::assistant().with_text("mock summary"), 100_000);
        let conversation = Conversation::new_unvalidated(vec![
            Message::user().with_text("initial prompt"),
            Message::assistant().with_text("response"),
            Message::user().with_text("last prompt that would be preserved in auto"),
        ]);
        let model_config = provider.config.clone();
        let compaction = compact_messages_with_kind(
            &provider,
            &model_config,
            "test-session-id",
            &conversation,
            CompactionKind::SelfRequested,
        )
        .await
        .unwrap();

        let agent_visible = compaction.conversation.agent_visible_messages();
        let continuation = agent_visible
            .iter()
            .find(|m| {
                m.role == Role::Assistant
                    && m.as_concat_text().contains("compacted your own context")
            })
            .expect("should have self-compact continuation text");
        assert_eq!(
            continuation.as_concat_text(),
            SELF_COMPACT_CONTINUATION_TEXT
        );

        let preserved_user = agent_visible.iter().any(|m| {
            m.role == Role::User
                && m.as_concat_text()
                    .contains("last prompt that would be preserved in auto")
        });
        assert!(
            !preserved_user,
            "SelfRequested compaction must not preserve user prompt"
        );
    }

    #[tokio::test]
    async fn manual_compact_kind_selects_continuation_and_drops_preserved_prompt() {
        let provider = MockProvider::new(Message::assistant().with_text("mock summary"), 100_000);
        let conversation = Conversation::new_unvalidated(vec![
            Message::user().with_text("initial prompt"),
            Message::assistant().with_text("response"),
            Message::user().with_text("last prompt"),
        ]);
        let model_config = provider.config.clone();
        let compaction = compact_messages_with_kind(
            &provider,
            &model_config,
            "test-session-id",
            &conversation,
            CompactionKind::Manual,
        )
        .await
        .unwrap();

        let agent_visible = compaction.conversation.agent_visible_messages();
        let continuation = agent_visible
            .iter()
            .find(|m| m.role == Role::Assistant && m.as_concat_text().contains("user's request"))
            .expect("should have manual compact continuation text");
        assert_eq!(
            continuation.as_concat_text(),
            MANUAL_COMPACT_CONTINUATION_TEXT
        );

        let preserved_user = agent_visible
            .iter()
            .any(|m| m.role == Role::User && m.as_concat_text().contains("last prompt"));
        assert!(
            !preserved_user,
            "Manual compaction must not preserve user prompt"
        );
    }

    #[tokio::test]
    async fn self_compact_summarizes_only_agent_visible_non_turn_context_messages() {
        let provider = MockProvider::new(Message::assistant().with_text("new summary"), 100_000);
        let archived_user = Message::user()
            .with_text("ARCHIVED_HISTORY_SENTINEL")
            .with_metadata(MessageMetadata::user_only());
        let prior_summary = Message::user()
            .with_text("PRIOR_SUMMARY_SENTINEL")
            .with_metadata(MessageMetadata::agent_only().with_compaction_summary());
        let turn_context = Message::user()
            .with_text("TURN_CONTEXT_SENTINEL")
            .with_metadata(MessageMetadata::agent_only().with_turn_context());
        let active_user = Message::user().with_text("ACTIVE_USER_SENTINEL");
        let active_assistant = Message::assistant().with_text("ACTIVE_ASSISTANT_SENTINEL");

        let conversation = Conversation::new_unvalidated(vec![
            archived_user,
            prior_summary,
            turn_context,
            active_user,
            active_assistant,
        ]);
        let model_config = provider.config.clone();

        let compaction = compact_messages_with_kind(
            &provider,
            &model_config,
            "test-session-id",
            &conversation,
            CompactionKind::SelfRequested,
        )
        .await
        .unwrap();

        let systems = provider.captured_systems();
        assert_eq!(systems.len(), 1);
        let prompt = &systems[0];
        assert!(
            !prompt.contains("ARCHIVED_HISTORY_SENTINEL"),
            "agent-invisible archived history must not be sent to the summarizer"
        );
        assert!(
            !prompt.contains("TURN_CONTEXT_SENTINEL"),
            "turn-context messages must not be sent to the summarizer"
        );
        assert!(prompt.contains("PRIOR_SUMMARY_SENTINEL"));
        assert!(prompt.contains("ACTIVE_USER_SENTINEL"));
        assert!(prompt.contains("ACTIVE_ASSISTANT_SENTINEL"));

        // Archived history remains in the stored conversation, still agent-invisible.
        assert!(compaction.conversation.messages().iter().any(|m| {
            !m.is_agent_visible() && m.as_concat_text().contains("ARCHIVED_HISTORY_SENTINEL")
        }));
    }
}

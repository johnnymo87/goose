// Modified by Jonathan Mohrbacher, 2026: RollingMemoryOperation folds older history into memory at turn start (in-band warm prefix with standalone fallback) and emits compacting start/end notification markers.
//! Folds older conversation history into a first-person memory at turn start when over token budget.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::compaction::CompactionMode;
use oi_kit_agent::empty_response::{ABNORMAL_FINISH_REASON_NOTE, RESPONSE_RECOVERY_OPERATION};
use oi_kit_providers::model::ModelConfig;
use rmcp::model::Role;
use serde::{Deserialize, Serialize};

use crate::agents::state_machine::{
    applied, messages_since_kickoff, not_applicable, trailing_error, ConversationEffect, Emitter,
    GooseEffect, Operation, OperationResult,
};
use crate::agents::PromptManager;
use crate::agents::StateMachineServices;
use crate::context_mgmt::rolling::{
    self, CutPlan, FoldOutcome, FoldPlan, MemoryError, PlanOutcome, RollingState,
    MEMORY_MAX_TOKENS, MEMORY_SIZE_WARN, OPERATION_KEY, REISSUED_PROMPT_NOTE,
};
use crate::conversation::message::{
    Message, MessageContent, MessageErrorKind, MessageMetadata, MessageUsage,
    SystemNotificationType,
};
use crate::conversation::Conversation;
use crate::providers::base::Provider;
use crate::session::{Session, SessionManager};

const REQUEST_NOTE: &str = "request";
const FOLDED_NOTE: &str = "folded";

fn compacting_notification(
    notification_type: SystemNotificationType,
    msg: impl Into<String>,
    compacting: bool,
) -> Message {
    Message::assistant().with_system_notification_with_data(
        notification_type,
        msg,
        serde_json::json!({ "compacting": compacting }),
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InBandFoldRequest {
    kickoff_id: String,
    cut_message_id: String,
    est: u64,
    state: RollingState,
    hidden_ids: Vec<String>,
    hidden_genuine_ids: Vec<String>,
}

pub fn is_rolling_memory_request(message: &Message) -> bool {
    message
        .metadata
        .operation_note(OPERATION_KEY, REQUEST_NOTE)
        .is_some()
}

pub fn awaits_rolling_memory_reply(conversation: &Conversation) -> bool {
    conversation
        .messages()
        .iter()
        .rev()
        .find(|message| message.is_agent_visible())
        .is_some_and(is_rolling_memory_request)
}

fn parse_request_meta(message: &Message) -> Option<InBandFoldRequest> {
    let val = message
        .metadata
        .operation_note(OPERATION_KEY, REQUEST_NOTE)?;
    serde_json::from_value(val.clone()).ok()
}

fn trailing_error_reason(conversation: &Conversation) -> String {
    let Some(last) = conversation.last() else {
        return "rolling memory call failed".to_string();
    };
    if let Some(error) = last.error() {
        return error.message.clone();
    }
    let text = last.as_concat_text();
    if text.trim().is_empty() {
        "rolling memory call failed".to_string()
    } else {
        text
    }
}

fn abandon_slice(messages: &[Message]) -> Result<Vec<GooseEffect>> {
    messages
        .iter()
        .filter(|message| message.is_agent_visible() || message.is_user_visible())
        .map(|message| {
            let message_id = message
                .id
                .clone()
                .ok_or_else(|| anyhow::anyhow!("persisted rolling-memory message has no id"))?;
            Ok(ConversationEffect::SetMessageVisibility {
                message_id,
                user_visible: false,
                agent_visible: false,
            }
            .into())
        })
        .collect()
}

fn hide_user_visible_slice(messages: &[Message]) -> Result<Vec<GooseEffect>> {
    messages
        .iter()
        .filter(|message| message.is_user_visible())
        .map(|message| {
            let message_id = message
                .id
                .clone()
                .ok_or_else(|| anyhow::anyhow!("persisted rolling-memory message has no id"))?;
            Ok(ConversationEffect::SetMessageVisibility {
                message_id,
                user_visible: false,
                agent_visible: false,
            }
            .into())
        })
        .collect()
}

fn restore_hidden_effects(messages: &[Message], hidden_ids: &[String]) -> Vec<GooseEffect> {
    let hidden_set: HashSet<&str> = hidden_ids.iter().map(String::as_str).collect();
    messages
        .iter()
        .filter_map(|msg| {
            let id = msg.id.as_deref()?;
            if hidden_set.contains(id) && !msg.is_agent_visible() {
                Some(
                    ConversationEffect::SetMessageVisibility {
                        message_id: id.to_string(),
                        user_visible: msg.is_user_visible(),
                        agent_visible: true,
                    }
                    .into(),
                )
            } else {
                None
            }
        })
        .collect()
}

fn reissue_hidden_messages(
    messages: &[Message],
    request_index: usize,
    req_meta: &InBandFoldRequest,
    created: i64,
) -> Vec<Message> {
    let genuine_set: HashSet<&str> = req_meta
        .hidden_genuine_ids
        .iter()
        .map(String::as_str)
        .collect();
    let mut out = Vec::new();
    for id in &req_meta.hidden_ids {
        let Some(orig) = messages[..request_index]
            .iter()
            .find(|m| m.id.as_deref() == Some(id.as_str()))
        else {
            continue;
        };
        if orig.is_turn_context() {
            continue;
        }
        let mut metadata = MessageMetadata::agent_only();
        metadata.steer = orig.metadata.steer;
        if genuine_set.contains(id.as_str()) {
            metadata.set_operation_note(
                OPERATION_KEY,
                REISSUED_PROMPT_NOTE,
                serde_json::json!(true),
            );
        }
        let mut reissued = Message::new(
            orig.role.clone(),
            created,
            orig.agent_visible_content().content,
        )
        .with_metadata(metadata)
        .with_generated_id();
        reissued.created = created;
        out.push(reissued);
    }
    out
}

fn carry_turn_context(messages: &[Message], turn_start: usize, created: i64) -> Option<Message> {
    let tc = messages[turn_start..]
        .iter()
        .rev()
        .find(|m| m.is_turn_context())?;
    let mut carried = tc.clone().with_generated_id();
    carried.metadata = MessageMetadata::agent_only().with_turn_context();
    carried.created = created;
    Some(carried)
}

fn build_in_band_compacted_conversation(
    messages: &[Message],
    request_index: usize,
    turn_start: usize,
    plan: &CutPlan,
    memory_text: &str,
    req_meta: &InBandFoldRequest,
) -> Result<Conversation> {
    let compacted = rolling::fold_rows(&messages[..request_index], plan, memory_text)?;
    let mut full_messages = compacted.messages().to_vec();
    if plan.cut < request_index {
        full_messages.extend_from_slice(&messages[plan.cut..request_index]);
    }
    for msg in &messages[request_index..] {
        let mut hidden = msg.clone();
        hidden.metadata.agent_visible = false;
        hidden.metadata.user_visible = false;
        full_messages.push(hidden);
    }

    let max_created = full_messages
        .iter()
        .map(|m| m.created)
        .max()
        .unwrap_or_else(|| chrono::Utc::now().timestamp());

    full_messages.extend(reissue_hidden_messages(
        messages,
        request_index,
        req_meta,
        max_created,
    ));
    if let Some(tc) = carry_turn_context(messages, turn_start, max_created) {
        full_messages.push(tc);
    }

    Ok(Conversation::new_unvalidated(full_messages))
}

pub struct RollingMemoryOperation {
    session_manager: Arc<SessionManager>,
    provider: Arc<dyn Provider>,
    model_config: ModelConfig,
    services: Arc<StateMachineServices>,
    mode: CompactionMode,
    folded_turns: Mutex<HashSet<String>>,
}

impl RollingMemoryOperation {
    pub fn new(
        session_manager: Arc<SessionManager>,
        provider: Arc<dyn Provider>,
        model_config: ModelConfig,
        services: Arc<StateMachineServices>,
    ) -> Self {
        Self {
            session_manager,
            provider,
            model_config,
            services,
            mode: CompactionMode::InBand,
            folded_turns: Mutex::new(HashSet::new()),
        }
    }

    pub fn with_mode(mut self, mode: CompactionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Prepare system prompt and tools for plan_fold's base_o200k token estimation.
    ///
    /// Approximates the inference system prompt using PromptManager with session recipe instructions
    /// and project instructions, and tools resolved via services.current_session_snapshot.
    async fn prepare_system_and_tools(
        &self,
        session: &Session,
    ) -> (String, Vec<rmcp::model::Tool>) {
        let (snapshot_session, tools) = match self.services.current_session_snapshot(session).await
        {
            Ok((s, lease)) => {
                let tools = lease.tools().await;
                (s, tools)
            }
            Err(_) => (session.clone(), Vec::new()),
        };

        let mut prompt_parts = Vec::new();
        if let Some(project_id) = snapshot_session.project_id.as_deref() {
            if let Ok(entry) = crate::sources::read_project(project_id) {
                let mut parts = vec![format!("# Project: {}", entry.name)];
                if !entry.description.is_empty() {
                    parts.push(entry.description);
                }
                if !entry.content.is_empty() {
                    parts.push(entry.content);
                }
                prompt_parts.push(("project".to_string(), parts.join("\n\n")));
            }
        }
        if let Some(instructions) = snapshot_session
            .recipe
            .as_ref()
            .and_then(|r| r.instructions.clone())
        {
            prompt_parts.push(("recipe".to_string(), instructions));
        }

        let system_prompt = PromptManager::new()
            .build_system_prompt(&snapshot_session, prompt_parts, snapshot_session.goose_mode)
            .unwrap_or_default();

        (system_prompt, tools)
    }

    async fn run_standalone_turn_start(
        &self,
        session: &Session,
        conversation: &Conversation,
        fold_plan: FoldPlan,
        kickoff_id: String,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let cancel = emit.cancel_token();
        let fold_outcome = rolling::execute_fold(
            &self.session_manager,
            self.provider.as_ref(),
            &self.model_config,
            &session.id,
            fold_plan,
            conversation,
            Some(cancel),
        )
        .await;

        self.folded_turns.lock().unwrap().insert(kickoff_id.clone());

        match fold_outcome {
            FoldOutcome::Folded {
                conversation: folded_conv,
                usage,
                ..
            } => {
                emit.message(compacting_notification(
                    SystemNotificationType::InlineMessage,
                    "Memory updated",
                    false,
                ));

                let effects = vec![
                    GooseEffect::RecordUsage(usage),
                    GooseEffect::CompactConversation(folded_conv),
                    ConversationEffect::SetMessageOperationNote {
                        message_id: kickoff_id,
                        operation: OPERATION_KEY.to_string(),
                        key: FOLDED_NOTE.to_string(),
                        value: serde_json::json!(true),
                    }
                    .into(),
                ];
                applied(effects)
            }
            FoldOutcome::Failed { reason, usage } => {
                tracing::warn!(
                    session_id = %session.id,
                    %reason,
                    "rolling memory fold skipped due to failure"
                );
                emit.message(compacting_notification(
                    SystemNotificationType::InlineMessage,
                    format!("Rolling memory fold skipped: {reason}"),
                    false,
                ));

                // Ledger only: the failed memory call must not replace the
                // session's current usage, which anchors the next estimate.
                for usage in &usage {
                    let ledger = MessageUsage::from_provider_usage(usage, true);
                    if let Err(e) = self
                        .session_manager
                        .record_usage_metrics(
                            &session.id,
                            session.schedule_id.clone(),
                            session.usage,
                            &usage.model,
                            &ledger,
                        )
                        .await
                    {
                        tracing::warn!(session_id = %session.id, %e, "failed to record rolling memory usage");
                    }
                }
                applied([ConversationEffect::SetMessageOperationNote {
                    message_id: kickoff_id,
                    operation: OPERATION_KEY.to_string(),
                    key: FOLDED_NOTE.to_string(),
                    value: serde_json::json!(true),
                }
                .into()])
            }
            FoldOutcome::NotNeeded | FoldOutcome::BackedOff => {
                emit.message(compacting_notification(
                    SystemNotificationType::ProgressMessage,
                    "Rolling memory fold skipped",
                    false,
                ));
                not_applicable()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn skip_after_in_band_failure(
        &self,
        session: &Session,
        messages: &[Message],
        request_index: usize,
        turn_start: usize,
        req_meta: &InBandFoldRequest,
        reason: &str,
        extra_failed_usage: Vec<oi_kit_providers::conversation::token_usage::ProviderUsage>,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        tracing::warn!(
            session_id = %session.id,
            %reason,
            "rolling memory fold skipped due to failure"
        );
        emit.message(compacting_notification(
            SystemNotificationType::InlineMessage,
            format!("Rolling memory fold skipped: {reason}"),
            false,
        ));

        let mut state = req_meta.state.clone();
        state.consecutive_failures += 1;
        state.failed_at_estimate = Some(req_meta.est);
        if let Err(e) = rolling::persist_state(&self.session_manager, &session.id, &state).await {
            tracing::warn!(session_id = %session.id, %e, "failed to persist rolling memory state");
        }

        for usage in &extra_failed_usage {
            let ledger = MessageUsage::from_provider_usage(usage, true);
            if let Err(e) = self
                .session_manager
                .record_usage_metrics(
                    &session.id,
                    session.schedule_id.clone(),
                    session.usage,
                    &usage.model,
                    &ledger,
                )
                .await
            {
                tracing::warn!(session_id = %session.id, %e, "failed to record rolling memory usage");
            }
        }

        self.folded_turns
            .lock()
            .unwrap()
            .insert(req_meta.kickoff_id.clone());

        let max_created = messages
            .iter()
            .map(|m| m.created)
            .max()
            .unwrap_or_else(|| chrono::Utc::now().timestamp());

        let mut effects = abandon_slice(&messages[request_index..])?;
        for msg in reissue_hidden_messages(messages, request_index, req_meta, max_created) {
            effects.push(msg.into());
        }
        if let Some(tc) = carry_turn_context(messages, turn_start, max_created) {
            effects.push(tc.into());
        }
        effects.push(
            ConversationEffect::SetMessageOperationNote {
                message_id: req_meta.kickoff_id.clone(),
                operation: OPERATION_KEY.to_string(),
                key: FOLDED_NOTE.to_string(),
                value: serde_json::json!(true),
            }
            .into(),
        );
        applied(effects)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_standalone_fallback(
        &self,
        session: &Session,
        messages: &[Message],
        request_index: usize,
        turn_start: usize,
        req_meta: &InBandFoldRequest,
        refusal_only_retry: bool,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let hidden_set: HashSet<&str> = req_meta.hidden_ids.iter().map(String::as_str).collect();
        let mut restored_prefix = messages[..request_index].to_vec();
        for msg in &mut restored_prefix {
            if msg.id.as_deref().is_some_and(|id| hidden_set.contains(id)) {
                msg.metadata.agent_visible = true;
            }
        }

        let plan = match rolling::rebuild_cut_plan(&restored_prefix, &req_meta.cut_message_id) {
            Ok(Some(p)) => p,
            Ok(None) => {
                return self
                    .skip_after_in_band_failure(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        "could not rebuild cut plan for standalone fallback",
                        vec![],
                        emit,
                    )
                    .await;
            }
            Err(err) => {
                return self
                    .skip_after_in_band_failure(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        &err.to_string(),
                        vec![],
                        emit,
                    )
                    .await;
            }
        };

        let previous_memory_text = plan
            .previous_memory
            .and_then(|idx| restored_prefix.get(idx))
            .map(Message::as_concat_text);

        let cancel = emit.cancel_token();
        let memory_res = if refusal_only_retry {
            let retry_history = rolling::history_text(&restored_prefix, &plan, true);
            let fut = rolling::write_memory(
                self.provider.as_ref(),
                &self.model_config,
                &session.id,
                previous_memory_text.as_deref(),
                &retry_history,
                req_meta.state.ratio,
            );
            tokio::select! {
                res = fut => res,
                _ = cancel.cancelled() => {
                    return Ok(OperationResult::NotApplicable);
                }
            }
        } else {
            let fut = rolling::write_memory_with_retry(
                self.provider.as_ref(),
                &self.model_config,
                &session.id,
                previous_memory_text.as_deref(),
                &restored_prefix,
                &plan,
                req_meta.state.ratio,
            );
            tokio::select! {
                res = fut => res,
                _ = cancel.cancelled() => {
                    return Ok(OperationResult::NotApplicable);
                }
            }
        };

        let memory = match memory_res {
            Ok(m) => m,
            Err(err) => {
                let reason = err.to_string();
                let usage = match err {
                    MemoryError::OutputLimit(u)
                    | MemoryError::StopReason(_, u)
                    | MemoryError::Empty(u) => vec![*u],
                    _ => vec![],
                };
                return self
                    .skip_after_in_band_failure(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        &reason,
                        usage,
                        emit,
                    )
                    .await;
            }
        };

        let full_conversation = match build_in_band_compacted_conversation(
            messages,
            request_index,
            turn_start,
            &plan,
            &memory.text,
            req_meta,
        ) {
            Ok(c) => c,
            Err(err) => {
                return self
                    .skip_after_in_band_failure(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        &format!("fold_rows error: {err}"),
                        vec![memory.usage],
                        emit,
                    )
                    .await;
            }
        };

        let mut state = req_meta.state.clone();
        state.consecutive_failures = 0;
        state.failed_at_estimate = None;
        if let Err(e) = rolling::persist_state(&self.session_manager, &session.id, &state).await {
            tracing::warn!(session_id = %session.id, %e, "failed to persist rolling memory state");
        }
        self.folded_turns
            .lock()
            .unwrap()
            .insert(req_meta.kickoff_id.clone());

        emit.message(compacting_notification(
            SystemNotificationType::InlineMessage,
            "Memory updated",
            false,
        ));

        let mut effects = hide_user_visible_slice(&messages[request_index..])?;
        effects.push(GooseEffect::RecordUsage(Box::new(memory.usage)));
        effects.push(GooseEffect::CompactConversation(full_conversation));
        effects.push(
            ConversationEffect::SetMessageOperationNote {
                message_id: req_meta.kickoff_id.clone(),
                operation: OPERATION_KEY.to_string(),
                key: FOLDED_NOTE.to_string(),
                value: serde_json::json!(true),
            }
            .into(),
        );
        applied(effects)
    }

    async fn harvest(
        &self,
        session: &Session,
        conversation: &Conversation,
        request_index: usize,
        turn_start: usize,
        req_meta: &InBandFoldRequest,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = conversation.messages();
        let replies: Vec<&Message> = messages[request_index + 1..]
            .iter()
            .filter(|m| m.role == Role::Assistant && m.error_kind().is_none())
            .collect();

        let err_kind = trailing_error(conversation);
        if err_kind.is_none() && replies.is_empty() {
            return not_applicable();
        }

        if let Some(kind) = err_kind {
            let reason = trailing_error_reason(conversation);
            if kind == MessageErrorKind::ContextLengthExceeded {
                tracing::warn!(
                    session_id = %session.id,
                    "in-band rolling memory hit context length limit; falling back to standalone"
                );
                return self
                    .run_standalone_fallback(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        false,
                        emit,
                    )
                    .await;
            }
            if kind == MessageErrorKind::Other
                && reason.starts_with("The provider refused this request.")
            {
                tracing::warn!(
                    session_id = %session.id,
                    "in-band rolling memory refused; retrying standalone without tool responses"
                );
                return self
                    .run_standalone_fallback(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        true,
                        emit,
                    )
                    .await;
            }
            return self
                .skip_after_in_band_failure(
                    session,
                    messages,
                    request_index,
                    turn_start,
                    req_meta,
                    &reason,
                    vec![],
                    emit,
                )
                .await;
        }

        let text = replies
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(MessageContent::as_text)
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string();

        let has_tool_call = replies.iter().any(|m| m.is_tool_call());
        let hit_output_limit = replies
            .iter()
            .any(|m| m.metadata.output_token_limit_reached);
        let has_abnormal_finish = replies.iter().any(|m| {
            m.metadata
                .operation_note(RESPONSE_RECOVERY_OPERATION, ABNORMAL_FINISH_REASON_NOTE)
                .is_some()
        });

        let estimated_tokens = if text.is_empty() {
            0.0
        } else {
            let o200k = match crate::token_counter::create_token_counter().await {
                Ok(counter) => counter.count_tokens(&text),
                Err(_) => text.len() / 4,
            };
            req_meta.state.ratio * (o200k as f64)
        };
        let oversized = estimated_tokens > MEMORY_MAX_TOKENS as f64;

        if text.is_empty() || has_tool_call || hit_output_limit || has_abnormal_finish || oversized
        {
            tracing::warn!(
                session_id = %session.id,
                empty = text.is_empty(),
                has_tool_call,
                hit_output_limit,
                has_abnormal_finish,
                oversized,
                estimated_tokens,
                "in-band rolling memory reply unusable; falling back to standalone"
            );
            return self
                .run_standalone_fallback(
                    session,
                    messages,
                    request_index,
                    turn_start,
                    req_meta,
                    false,
                    emit,
                )
                .await;
        }

        if estimated_tokens > MEMORY_SIZE_WARN {
            tracing::warn!(
                session_id = %session.id,
                estimated_tokens,
                MEMORY_SIZE_WARN,
                "in-band rolling memory size above warning threshold"
            );
        }

        let plan =
            match rolling::rebuild_cut_plan(&messages[..request_index], &req_meta.cut_message_id) {
                Ok(Some(p)) => p,
                Ok(None) => {
                    return self
                        .skip_after_in_band_failure(
                            session,
                            messages,
                            request_index,
                            turn_start,
                            req_meta,
                            "could not rebuild cut plan from persisted cut message id",
                            vec![],
                            emit,
                        )
                        .await;
                }
                Err(err) => {
                    return self
                        .skip_after_in_band_failure(
                            session,
                            messages,
                            request_index,
                            turn_start,
                            req_meta,
                            &err.to_string(),
                            vec![],
                            emit,
                        )
                        .await;
                }
            };

        let full_conversation = match build_in_band_compacted_conversation(
            messages,
            request_index,
            turn_start,
            &plan,
            &text,
            req_meta,
        ) {
            Ok(c) => c,
            Err(err) => {
                return self
                    .skip_after_in_band_failure(
                        session,
                        messages,
                        request_index,
                        turn_start,
                        req_meta,
                        &format!("fold_rows error: {err}"),
                        vec![],
                        emit,
                    )
                    .await;
            }
        };

        let mut state = req_meta.state.clone();
        state.consecutive_failures = 0;
        state.failed_at_estimate = None;
        if let Err(e) = rolling::persist_state(&self.session_manager, &session.id, &state).await {
            tracing::warn!(session_id = %session.id, %e, "failed to persist rolling memory state");
        }

        self.folded_turns
            .lock()
            .unwrap()
            .insert(req_meta.kickoff_id.clone());

        tracing::info!(
            session_id = %session.id,
            estimated_tokens,
            "rolling memory folded in-band"
        );

        emit.message(compacting_notification(
            SystemNotificationType::InlineMessage,
            "Memory updated",
            false,
        ));

        let mut effects = hide_user_visible_slice(&messages[request_index..])?;
        effects.push(GooseEffect::CompactConversation(full_conversation));
        effects.push(
            ConversationEffect::SetMessageOperationNote {
                message_id: req_meta.kickoff_id.clone(),
                operation: OPERATION_KEY.to_string(),
                key: FOLDED_NOTE.to_string(),
                value: serde_json::json!(true),
            }
            .into(),
        );
        applied(effects)
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for RollingMemoryOperation {
    fn name(&self) -> &'static str {
        OPERATION_KEY
    }

    async fn finalize_cancellation(
        &self,
        _session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Vec<GooseEffect> {
        let Ok(turn) = messages_since_kickoff(conversation) else {
            return Vec::new();
        };
        let all = conversation.messages();
        let turn_start = all.len() - turn.len();
        let Some(request_index) = all
            .iter()
            .rposition(|m| m.is_agent_visible() && is_rolling_memory_request(m))
            .filter(|&idx| idx >= turn_start)
        else {
            return Vec::new();
        };
        emit.message(compacting_notification(
            SystemNotificationType::ProgressMessage,
            "Rolling memory fold cancelled",
            false,
        ));
        let mut effects = Vec::new();
        // Restore hidden turn messages before abandoning the request so a crash
        // mid-batch never leaves the user's prompt permanently hidden.
        if let Some(req_meta) = parse_request_meta(&all[request_index]) {
            effects.extend(restore_hidden_effects(
                &all[..request_index],
                &req_meta.hidden_ids,
            ));
        }
        effects.extend(abandon_slice(&all[request_index..]).unwrap_or_default());
        effects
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

        // Harvest active in-band fold request, or clean up a stale one from a prior turn.
        if let Some(request_index) = all_messages
            .iter()
            .rposition(|m| m.is_agent_visible() && is_rolling_memory_request(m))
        {
            if request_index < turn_start {
                let mut effects = Vec::new();
                if let Some(req_meta) = parse_request_meta(&all_messages[request_index]) {
                    effects.extend(restore_hidden_effects(
                        &all_messages[..request_index],
                        &req_meta.hidden_ids,
                    ));
                }
                effects.extend(abandon_slice(&all_messages[request_index..turn_start])?);
                return applied(effects);
            }
            let Some(req_meta) = parse_request_meta(&all_messages[request_index]) else {
                emit.message(compacting_notification(
                    SystemNotificationType::ProgressMessage,
                    "Rolling memory fold skipped",
                    false,
                ));
                return applied(abandon_slice(&all_messages[request_index..])?);
            };
            return self
                .harvest(
                    session,
                    conversation,
                    request_index,
                    turn_start,
                    &req_meta,
                    emit,
                )
                .await;
        }

        let Some(settings) =
            rolling::resolve_settings(&session.extension_data, |k| std::env::var(k).ok())
        else {
            return not_applicable();
        };

        // Turn start: nothing but user messages since the kickoff. Slash commands
        // append an agent-only prompt before the first inference, so a length
        // check alone would never fold on those turns.
        if messages.is_empty() || messages[1..].iter().any(|m| m.role != Role::User) {
            return not_applicable();
        }

        let kickoff = &messages[0];
        let kickoff_id = kickoff
            .id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        if kickoff
            .metadata
            .operation_note(OPERATION_KEY, FOLDED_NOTE)
            .is_some()
        {
            return not_applicable();
        }

        {
            let folded = self.folded_turns.lock().unwrap();
            if folded.contains(&kickoff_id) {
                return not_applicable();
            }
        }

        let pending = match rolling::check(session, &settings, conversation).await {
            Ok(Some(p)) => p,
            Ok(None) => {
                self.folded_turns.lock().unwrap().insert(kickoff_id);
                return not_applicable();
            }
            Err(e) => {
                tracing::warn!(session_id = %session.id, %e, "rolling memory check failed");
                self.folded_turns.lock().unwrap().insert(kickoff_id);
                return not_applicable();
            }
        };

        let (system_prompt, tools) = self.prepare_system_and_tools(session).await;

        let plan_outcome = rolling::plan_fold(
            &self.session_manager,
            &session.id,
            pending,
            conversation,
            &system_prompt,
            &tools,
        )
        .await;

        let fold_plan = match plan_outcome {
            PlanOutcome::NotNeeded => {
                self.folded_turns.lock().unwrap().insert(kickoff_id);
                return not_applicable();
            }
            PlanOutcome::Failed { reason } => {
                self.folded_turns.lock().unwrap().insert(kickoff_id);
                emit.message(Message::assistant().with_system_notification(
                    SystemNotificationType::InlineMessage,
                    format!("Rolling memory fold skipped: {reason}"),
                ));
                return not_applicable();
            }
            PlanOutcome::Ready(plan) => plan,
        };

        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::InlineMessage,
            "Context is over the rolling memory budget. Folding older history into memory...",
        ));
        emit.message(compacting_notification(
            SystemNotificationType::ProgressMessage,
            "goose is compacting the conversation...",
            true,
        ));

        // Attempt in-band fold when configured and the session's prefix is likely warm.
        if self.mode == CompactionMode::InBand && kickoff.is_user_visible() {
            let now_secs = chrono::Utc::now().timestamp();
            let turn_messages = &all_messages[turn_start..];
            let all_turn_have_ids = turn_messages
                .iter()
                .filter(|m| m.is_agent_visible())
                .all(|m| m.id.is_some());

            let provider_name = session
                .provider_name
                .as_deref()
                .unwrap_or_else(|| self.provider.get_name());
            if all_turn_have_ids
                && rolling::prefix_is_likely_warm(
                    all_messages,
                    turn_start,
                    now_secs,
                    &fold_plan.state,
                    provider_name,
                    &self.model_config,
                )
            {
                if let Some(boundary) = rolling::find_in_band_boundary(
                    all_messages,
                    &fold_plan.plan,
                    turn_start,
                    &system_prompt,
                ) {
                    match rolling::render_in_band_request(
                        &boundary,
                        fold_plan.plan.previous_memory.is_some(),
                    ) {
                        Ok(request_text) => {
                            let mut hidden_ids = Vec::new();
                            let mut hidden_genuine_ids = Vec::new();
                            let mut effects: Vec<GooseEffect> = Vec::new();

                            for msg in turn_messages {
                                if !msg.is_agent_visible() {
                                    continue;
                                }
                                let id = msg.id.clone().expect("checked above");
                                if rolling::is_genuine_prompt(msg) {
                                    hidden_genuine_ids.push(id.clone());
                                }
                                hidden_ids.push(id.clone());
                                effects.push(
                                    ConversationEffect::SetMessageVisibility {
                                        message_id: id,
                                        user_visible: msg.is_user_visible(),
                                        agent_visible: false,
                                    }
                                    .into(),
                                );
                            }

                            let req_meta = InBandFoldRequest {
                                kickoff_id,
                                cut_message_id: boundary.cut_message_id,
                                est: fold_plan.est,
                                state: fold_plan.state,
                                hidden_ids,
                                hidden_genuine_ids,
                            };

                            let mut request_msg = Message::user()
                                .with_text(request_text)
                                .with_metadata(MessageMetadata::agent_only())
                                .with_generated_id();
                            request_msg.metadata.hide_response = true;
                            request_msg.metadata.set_operation_note(
                                OPERATION_KEY,
                                REQUEST_NOTE,
                                serde_json::to_value(&req_meta)?,
                            );
                            effects.push(request_msg.into());
                            return applied(effects);
                        }
                        Err(e) => {
                            tracing::warn!(
                                session_id = %session.id,
                                %e,
                                "failed to render in-band rolling memory request; falling back to standalone"
                            );
                        }
                    }
                } else {
                    tracing::info!(
                        session_id = %session.id,
                        "rolling memory cut boundary not unique in-band; using standalone fold"
                    );
                }
            } else {
                tracing::info!(
                    session_id = %session.id,
                    "rolling memory prefix likely cold; using standalone fold"
                );
            }
        }

        self.run_standalone_turn_start(session, conversation, fold_plan, kickoff_id, emit)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_awaits_rolling_memory_reply_tracks_latest_agent_visible_message() {
        let mut req = Message::user()
            .with_text("fold now")
            .with_metadata(MessageMetadata::agent_only());
        req.metadata.hide_response = true;
        req.metadata.set_operation_note(
            OPERATION_KEY,
            REQUEST_NOTE,
            serde_json::json!({"kickoffId": "k1"}),
        );

        let conv_awaiting =
            Conversation::new_unvalidated(vec![Message::user().with_text("hi"), req.clone()]);
        assert!(awaits_rolling_memory_reply(&conv_awaiting));

        let conv_replied = Conversation::new_unvalidated(vec![
            Message::user().with_text("hi"),
            req.clone(),
            Message::assistant().with_text("memory"),
        ]);
        assert!(!awaits_rolling_memory_reply(&conv_replied));

        let mut hidden = req;
        hidden.metadata.agent_visible = false;
        let conv_hidden = Conversation::new_unvalidated(vec![hidden]);
        assert!(!awaits_rolling_memory_reply(&conv_hidden));
    }
}

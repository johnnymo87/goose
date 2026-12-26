// Added by Jonathan Mohrbacher, 2026: context pressure notice, a repeated and increasingly firm request to self-compact while a turn is running.
//! Asks the model to compact itself once its context is large.
//!
//! The notice is a request and nothing is forced: the model may finish first or
//! decline. It is appended after tool results, so the cached prefix of the next
//! request is unchanged, and it is persisted, so later requests repeat the same
//! bytes. Compaction hides earlier notices from the agent, which resets the count.

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_agent::compaction::proactive_compaction_tokens;
use oi_kit_providers::conversation::{unanswered_tool_requests, EffectiveRole};

use super::ops_self_compact::{
    self_compact_available, self_compact_ready, turns_taken, SELF_COMPACT_TOOL_NAME,
};
use crate::agents::state_machine::{
    applied, last_effective_role, messages_since_kickoff, not_applicable, Emitter, GooseEffect,
    MachineSession, Operation, OperationResult,
};
use crate::context_mgmt::GooseTokenEstimator;
use crate::conversation::message::{Message, MessageMetadata};
use crate::conversation::Conversation;
use crate::providers::base::Provider;
use crate::session::session_manager::SessionType;
use crate::session::Session;

/// Read from config.yaml on every turn. Zero or unset turns the notice off.
pub const CONTEXT_NOTICE_TOKENS_KEY: &str = "GOOSE_CONTEXT_NOTICE_TOKENS";
pub const CONTEXT_NOTICE_OP_NAME: &str = "context_notice";
pub const NOTE_STEP: &str = "step";
pub const NOTE_TOKENS: &str = "tokens";
/// The notice repeats, more firmly, each time the context grows by this much.
pub const CONTEXT_NOTICE_STEP_TOKENS: i64 = 50_000;
/// With fewer turns than this left, compacting would use up turns the final answer needs.
const MIN_TURNS_LEFT: u32 = 5;

fn notice_step(tokens: i64, threshold: i64) -> i64 {
    (tokens - threshold) / CONTEXT_NOTICE_STEP_TOKENS
}

fn last_notice_step(messages: &[Message]) -> Option<i64> {
    messages
        .iter()
        .rev()
        .filter(|message| message.is_agent_visible())
        .find_map(|message| {
            message
                .metadata
                .operation_note(CONTEXT_NOTICE_OP_NAME, NOTE_STEP)?
                .as_i64()
        })
}

fn notice_text(step: i64, tokens: i64, delegate: bool) -> String {
    let size = tokens / 1000;
    let ask = match step {
        0 => format!(
            "At your next clean point, save anything durable (beads, plan files, commits), then \
             call `{SELF_COMPACT_TOOL_NAME}`. If you are within a few calls of finishing, finish \
             instead."
        ),
        1 => format!(
            "Please compact now: save anything durable, then call `{SELF_COMPACT_TOOL_NAME}`, \
             unless you are within a few calls of finishing."
        ),
        _ => format!(
            "You have been asked to compact before and the context has kept growing. Make \
             `{SELF_COMPACT_TOOL_NAME}` your next call. If there is a good reason not to, say why \
             in one line, in the same message as your next tool call, and carry on."
        ),
    };
    let kept = if delegate {
        " Your task and output format are repeated to you afterwards, and the turn continues after \
         compacting, so you can still give your final answer."
    } else {
        " The turn continues after compacting."
    };
    format!(
        "<context-notice>\nAutomatic notice from goose, not a message from the user. Your context \
         is about {size}K tokens, and every further call re-reads all of it. {ask}{kept}\n\
         </context-notice>"
    )
}

pub struct ContextNoticeOperation {
    provider: Arc<dyn Provider>,
    threshold: usize,
    max_turns: u32,
}

impl ContextNoticeOperation {
    pub fn new(provider: Arc<dyn Provider>, threshold: usize, max_turns: u32) -> Self {
        Self {
            provider,
            threshold,
            max_turns,
        }
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for ContextNoticeOperation {
    fn name(&self) -> &'static str {
        CONTEXT_NOTICE_OP_NAME
    }

    async fn run(
        &self,
        session: &Session,
        conversation: &Conversation,
        _emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        if self.threshold == 0 || session.skip_proactive_compaction() {
            return not_applicable();
        }
        let messages = messages_since_kickoff(conversation)?;
        // An agent-only message would become the kickoff of a turn that has no
        // user-visible one, and restart its turn count.
        if !messages.first().is_some_and(Message::is_user_visible)
            || last_effective_role(messages)? != EffectiveRole::Tool
            || unanswered_tool_requests(messages).next().is_some()
        {
            return not_applicable();
        }
        let all_messages = conversation.messages();
        let taken = turns_taken(all_messages, all_messages.len() - messages.len());
        if self.max_turns.saturating_sub(taken) < MIN_TURNS_LEFT {
            return not_applicable();
        }
        // Half of twice the threshold: the shared estimate takes a ratio of a window.
        let Some(tokens) = proactive_compaction_tokens(
            session,
            conversation,
            &GooseTokenEstimator,
            self.threshold.saturating_mul(2),
            0.5,
        )
        .await?
        else {
            return not_applicable();
        };
        let step = notice_step(tokens, self.threshold as i64);
        if last_notice_step(all_messages).is_some_and(|last| step <= last)
            || !self_compact_available(session, self.provider.as_ref())
            || !self_compact_ready(session, all_messages)
        {
            return not_applicable();
        }

        let delegate = session.session_type == SessionType::SubAgent;
        let mut notice = Message::user()
            .with_text(notice_text(step, tokens, delegate))
            .with_metadata(MessageMetadata::agent_only());
        self.set_message_meta(&mut notice, NOTE_STEP, step.into());
        self.set_message_meta(&mut notice, NOTE_TOKENS, tokens.into());
        tracing::info!(session.id = %session.id, tokens, step, "context pressure notice");
        // Storage orders by timestamp, so the notice must not sort before the results.
        if let Some(last) = messages.last() {
            notice.created = notice.created.max(last.created);
        }
        // Not emitted: clients would show it as something the user typed.
        applied([notice.into()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_steps_every_fifty_thousand_tokens() {
        for (tokens, step) in [
            (250_001, 0),
            (299_999, 0),
            (300_000, 1),
            (350_000, 2),
            (640_000, 7),
        ] {
            assert_eq!(notice_step(tokens, 250_000), step, "{tokens}");
        }
    }

    #[test]
    fn notice_gets_firmer_and_always_names_the_tool() {
        let texts: Vec<String> = (0..3)
            .map(|step| notice_text(step, 250_000 + step * 50_000, false))
            .collect();
        assert!(texts
            .iter()
            .all(|text| text.contains(SELF_COMPACT_TOOL_NAME)));
        assert!(texts[0].contains("250K") && texts[0].contains("next clean point"));
        assert!(texts[1].contains("300K") && texts[1].contains("compact now"));
        assert!(texts[2].contains("350K") && texts[2].contains("say why"));
        assert!(notice_text(0, 250_000, true).contains("task and output format"));
    }

    #[test]
    fn last_notice_step_ignores_notices_hidden_by_compaction() {
        let mut notice = Message::user()
            .with_text("notice")
            .with_metadata(MessageMetadata::agent_only());
        notice
            .metadata
            .set_operation_note(CONTEXT_NOTICE_OP_NAME, NOTE_STEP, 1.into());
        assert_eq!(last_notice_step(std::slice::from_ref(&notice)), Some(1));
        let hidden = notice
            .clone()
            .with_metadata(notice.metadata.with_agent_invisible());
        assert_eq!(last_notice_step(&[hidden]), None);
    }
}

#[cfg(test)]
#[path = "ops_context_notice_tests.rs"]
mod turn_tests;

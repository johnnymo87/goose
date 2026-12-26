// Modified by Jonathan Mohrbacher, 2026: the reported turn budget includes turns taken before a self-compaction.
//! Ends the turn when the agent has used its autonomous turn budget.

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_provider_types::conversation::message::{Message, MessageErrorKind};
use oi_kit_provider_types::conversation::Conversation;
use oi_kit_provider_types::maybe_send::{MaybeSend, MaybeSync};

use crate::operation::{
    assistant_turn_count, ends_turn, messages_since_kickoff, not_applicable, yielded, yielded_with,
    Emitter, Operation, OperationResult,
};

const OPERATION_NAME: &str = "max_turns";

pub const MAX_TURNS_MESSAGE: &str = "I've reached the maximum number of actions I can do without user input. Would you like me to continue?";

pub struct MaxTurnsOperation {
    max_turns: u32,
}

fn turn_budget_part(turns_taken: u32, max_turns: u32) -> Option<String> {
    if max_turns == 0 || turns_taken.saturating_mul(2) < max_turns {
        return None;
    }

    Some(format!(
        "<turn-budget>{turns_taken}/{max_turns} used</turn-budget>"
    ))
}

/// A self-compaction starts a new kickoff mid-turn and notes on it the turns already
/// taken; goose enforces the limit across it, so the reported budget must match.
fn turns_before_self_compaction(messages: &[Message]) -> u32 {
    for message in messages.iter().rev() {
        if let Some(turns) = message
            .metadata
            .operation_note("self_compact", "turns_before")
        {
            return turns.as_u64().unwrap_or(0) as u32;
        }
        if message.role == rmcp::model::Role::User
            && !message.is_tool_response()
            && message.is_user_visible()
            && !message.metadata.steer
        {
            return 0;
        }
    }
    0
}

impl MaxTurnsOperation {
    pub fn new(max_turns: u32) -> Self {
        Self { max_turns }
    }
}

#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
impl<S, E> Operation<S, E> for MaxTurnsOperation
where
    S: MaybeSend + MaybeSync + 'static,
    E: From<Message> + MaybeSend + 'static,
{
    fn name(&self) -> &'static str {
        OPERATION_NAME
    }

    async fn moim_parts(&self, _session: &S, conversation: &Conversation) -> Result<Vec<String>> {
        let turns_taken = turns_before_self_compaction(conversation.messages())
            + assistant_turn_count(messages_since_kickoff(conversation)?);
        Ok(turn_budget_part(turns_taken, self.max_turns)
            .into_iter()
            .collect())
    }

    async fn run(
        &self,
        _session: &S,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let messages = messages_since_kickoff(conversation)?;
        if messages.last().and_then(Message::error_kind)
            == Some(MessageErrorKind::ResourceExhausted)
        {
            return yielded();
        }
        if ends_turn(messages) || assistant_turn_count(messages) < self.max_turns {
            return not_applicable();
        }

        let message =
            Message::assistant().with_error(MessageErrorKind::ResourceExhausted, MAX_TURNS_MESSAGE);
        let message = emit.message(message);
        yielded_with([message.into()])
    }
}

// Modified by Jonathan Mohrbacher, 2026: subdirectory hints are delivered in tool responses instead of the system prompt.
//! Adds hint files from directories the model's tool calls have touched.

use anyhow::Result;
use async_trait::async_trait;

use crate::agents::state_machine::{GooseEffect, Operation};
use crate::conversation::Conversation;
use crate::session::Session;

pub struct SubdirectoryHintOperation;

#[async_trait]
impl Operation<Session, GooseEffect> for SubdirectoryHintOperation {
    fn name(&self) -> &'static str {
        "subdirectory_hints"
    }

    async fn prompt_parts(
        &self,
        _session: &Session,
        _conversation: &Conversation,
    ) -> Result<Vec<(String, String)>> {
        Ok(Vec::new())
    }
}

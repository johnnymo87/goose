// Modified by Jonathan Mohrbacher, 2026: conversation trash requests (trash_turn, restore_trash, list_trash, get_trash) for honk /undo.
//! Refusals are JSON-RPC errors whose `data` is `{kind, message}`; `kind` is one of
//! `active_run`, `not_found`, `not_turn_start`, `compaction`, `tool_pair`,
//! `already_restored`, `conflict`, `invalid_params`, `internal`.
use agent_client_protocol::{JsonRpcRequest, JsonRpcResponse};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Move one turn into the session's conversation trash: the user message
/// `messageId` (which must start a turn) and everything after it up to, not
/// including, the next turn start. Refused while the session has an active run.
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcRequest)]
#[request(
    method = "_goose/unstable/session/conversation/trash_turn",
    response = TrashTurnResponse
)]
#[serde(rename_all = "camelCase")]
pub struct TrashTurnRequest {
    pub session_id: String,
    pub message_id: String,
    /// Run every check and report the slice without changing anything.
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcResponse)]
#[serde(rename_all = "camelCase")]
pub struct TrashTurnResponse {
    /// Null on a dry run.
    pub batch_id: Option<String>,
    pub row_count: u64,
    pub first_message_id: String,
    pub last_message_id: Option<String>,
    /// Full text of the turn's first message.
    pub kickoff_text: String,
    pub steer_count: u64,
    /// Text of every steer in the turn, in order.
    pub steer_texts: Vec<String>,
    /// Turn starts after the trashed turn.
    pub later_turn_count: u64,
}

/// Put a trash batch back under its original row ids. All or nothing: refused
/// (batch left in the trash) while the session has an active run, when one of
/// its message ids is already in the conversation as a different row
/// (`conflict`), or when the conversation was compacted after the batch was
/// taken (`compaction`).
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcRequest)]
#[request(
    method = "_goose/unstable/session/conversation/restore_trash",
    response = RestoreTrashResponse
)]
#[serde(rename_all = "camelCase")]
pub struct RestoreTrashRequest {
    pub session_id: String,
    pub batch_id: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcResponse)]
#[serde(rename_all = "camelCase")]
pub struct RestoreTrashResponse {
    pub restored: u64,
    /// Rows already back at their own original id.
    pub skipped: u64,
    /// Reserved; always false in conversationTrash v1 (a row that cannot take its
    /// original id is a `conflict`).
    pub reordered: bool,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TrashBatchDto {
    pub batch_id: String,
    /// undo | truncate | truncate_from_message | replace | clear
    pub reason: String,
    pub first_message_id: Option<String>,
    pub label: String,
    pub row_count: u64,
    pub deleted_at_ms: i64,
    pub restored_at_ms: Option<i64>,
    pub expires_at_ms: i64,
}

/// List a session's trash batches, newest first.
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcRequest)]
#[request(
    method = "_goose/unstable/session/conversation/list_trash",
    response = ListTrashResponse
)]
#[serde(rename_all = "camelCase")]
pub struct ListTrashRequest {
    pub session_id: String,
    #[serde(default)]
    pub include_restored: bool,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcResponse)]
#[serde(rename_all = "camelCase")]
pub struct ListTrashResponse {
    pub batches: Vec<TrashBatchDto>,
}

/// One trash batch with its messages (empty once restored).
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcRequest)]
#[request(
    method = "_goose/unstable/session/conversation/get_trash",
    response = GetTrashResponse
)]
#[serde(rename_all = "camelCase")]
pub struct GetTrashRequest {
    pub session_id: String,
    pub batch_id: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema, JsonRpcResponse)]
#[serde(rename_all = "camelCase")]
pub struct GetTrashResponse {
    pub batch: TrashBatchDto,
    /// goose messages, as in a session export.
    pub messages: Vec<serde_json::Value>,
}

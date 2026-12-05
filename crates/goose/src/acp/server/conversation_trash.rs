// Modified by Jonathan Mohrbacher, 2026: conversation trash endpoints for honk /undo.
//! `_goose/unstable/session/conversation/{trash_turn,restore_trash,list_trash,get_trash}`.
//! Undo moves one turn into the trash instead of deleting history, and redo puts it
//! back in place. Refusals carry `data: {kind, message}`.

use super::*;
use crate::session::conversation_trash::{TrashBatch, TrashError};

pub(super) const CONVERSATION_TRASH_CAPABILITY: &str = "conversationTrash";
pub(super) const CONVERSATION_TRASH_VERSION: u64 = 1;

fn refusal(
    error: agent_client_protocol::Error,
    kind: &str,
    message: impl Into<String>,
) -> agent_client_protocol::Error {
    error.data(serde_json::json!({ "kind": kind, "message": message.into() }))
}

fn required<'a>(value: &'a str, field: &str) -> Result<&'a str, agent_client_protocol::Error> {
    let value = value.trim();
    if value.is_empty() {
        return Err(refusal(
            agent_client_protocol::Error::invalid_params(),
            "invalid_params",
            format!("{field} cannot be empty"),
        ));
    }
    Ok(value)
}

fn trash_error(error: anyhow::Error) -> agent_client_protocol::Error {
    match error.downcast::<TrashError>() {
        Ok(error) => {
            let base = match error {
                TrashError::NotFound(_) => agent_client_protocol::Error::resource_not_found(None),
                _ => agent_client_protocol::Error::invalid_request(),
            };
            refusal(base, error.kind(), error.to_string())
        }
        Err(error) => refusal(
            agent_client_protocol::Error::internal_error(),
            "internal",
            error.to_string(),
        ),
    }
}

fn batch_dto(batch: TrashBatch) -> TrashBatchDto {
    TrashBatchDto {
        batch_id: batch.batch_id,
        reason: batch.reason,
        first_message_id: batch.first_message_id,
        label: batch.label,
        row_count: batch.row_count.max(0) as u64,
        deleted_at_ms: batch.deleted_at_ms,
        restored_at_ms: batch.restored_at_ms,
        expires_at_ms: batch.expires_at_ms,
    }
}

impl AcpConnection {
    /// A running turn (or live voice interaction) would keep writing into the turn being
    /// moved. The check is not atomic with a prompt arriving next; honkd serializes
    /// prompts against undo and redo itself.
    async fn require_idle_session(
        &self,
        session_id: &str,
    ) -> Result<(), agent_client_protocol::Error> {
        if self.services.runtime.is_busy(session_id) {
            return Err(refusal(
                agent_client_protocol::Error::invalid_request(),
                "active_run",
                format!("session {session_id} has an active run or live voice interaction; cancel it first"),
            ));
        }
        self.require_session(session_id).await
    }

    async fn require_session(&self, session_id: &str) -> Result<(), agent_client_protocol::Error> {
        self.services
            .session_manager
            .get_session(session_id, false)
            .await
            .map(|_| ())
            .map_err(|_| {
                refusal(
                    agent_client_protocol::Error::resource_not_found(Some(session_id.to_string())),
                    "not_found",
                    format!("Session not found: {session_id}"),
                )
            })
    }

    pub(super) async fn on_trash_turn(
        &self,
        req: TrashTurnRequest,
    ) -> Result<TrashTurnResponse, agent_client_protocol::Error> {
        let session_id = required(&req.session_id, "sessionId")?;
        let message_id = required(&req.message_id, "messageId")?;
        self.require_idle_session(session_id).await?;
        let summary = self
            .services
            .session_manager
            .trash_turn(session_id, message_id, req.dry_run)
            .await
            .map_err(trash_error)?;
        Ok(TrashTurnResponse {
            batch_id: summary.batch_id,
            row_count: summary.row_count as u64,
            first_message_id: summary.first_message_id,
            last_message_id: summary.last_message_id,
            kickoff_text: summary.kickoff_text,
            steer_count: summary.steer_count as u64,
            steer_texts: summary.steer_texts,
            later_turn_count: summary.later_turn_count as u64,
        })
    }

    pub(super) async fn on_restore_trash(
        &self,
        req: RestoreTrashRequest,
    ) -> Result<RestoreTrashResponse, agent_client_protocol::Error> {
        let session_id = required(&req.session_id, "sessionId")?;
        let batch_id = required(&req.batch_id, "batchId")?;
        self.require_idle_session(session_id).await?;
        let summary = self
            .services
            .session_manager
            .restore_trash(session_id, batch_id)
            .await
            .map_err(trash_error)?;
        Ok(RestoreTrashResponse {
            restored: summary.restored as u64,
            skipped: summary.skipped as u64,
            reordered: summary.reordered,
        })
    }

    pub(super) async fn on_list_trash(
        &self,
        req: ListTrashRequest,
    ) -> Result<ListTrashResponse, agent_client_protocol::Error> {
        let session_id = required(&req.session_id, "sessionId")?;
        let batches = self
            .services
            .session_manager
            .list_trash(session_id, req.include_restored)
            .await
            .map_err(trash_error)?;
        Ok(ListTrashResponse {
            batches: batches.into_iter().map(batch_dto).collect(),
        })
    }

    pub(super) async fn on_get_trash(
        &self,
        req: GetTrashRequest,
    ) -> Result<GetTrashResponse, agent_client_protocol::Error> {
        let session_id = required(&req.session_id, "sessionId")?;
        let batch_id = required(&req.batch_id, "batchId")?;
        let (batch, messages) = self
            .services
            .session_manager
            .get_trash(session_id, batch_id)
            .await
            .map_err(trash_error)?;
        let messages = messages
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()
            .internal_err()?;
        Ok(GetTrashResponse {
            batch: batch_dto(batch),
            messages,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_capabilities_advertise_conversation_trash() {
        assert_eq!(
            agent_capabilities_meta()
                .and_then(|meta| meta.get("goose").cloned())
                .and_then(|goose| goose.get(CONVERSATION_TRASH_CAPABILITY).cloned()),
            Some(serde_json::json!(1))
        );
    }

    #[test]
    fn trash_errors_carry_kind_and_message() {
        for (error, kind, code) in [
            (
                TrashError::NotFound("gone".into()),
                "not_found",
                agent_client_protocol::schema::v1::ErrorCode::ResourceNotFound,
            ),
            (
                TrashError::NotTurnStart("mid".into()),
                "not_turn_start",
                agent_client_protocol::schema::v1::ErrorCode::InvalidRequest,
            ),
            (
                TrashError::Compaction("summary".into()),
                "compaction",
                agent_client_protocol::schema::v1::ErrorCode::InvalidRequest,
            ),
            (
                TrashError::ToolPair("split".into()),
                "tool_pair",
                agent_client_protocol::schema::v1::ErrorCode::InvalidRequest,
            ),
            (
                TrashError::AlreadyRestored("twice".into()),
                "already_restored",
                agent_client_protocol::schema::v1::ErrorCode::InvalidRequest,
            ),
            (
                TrashError::Conflict("taken".into()),
                "conflict",
                agent_client_protocol::schema::v1::ErrorCode::InvalidRequest,
            ),
        ] {
            let message = error.to_string();
            let acp = trash_error(error.into());
            assert_eq!(acp.code, code);
            let data = acp.data.unwrap();
            assert_eq!(data["kind"], kind);
            assert_eq!(data["message"], message);
        }
        let internal = trash_error(anyhow::anyhow!("database is locked"));
        assert_eq!(
            internal.code,
            agent_client_protocol::schema::v1::ErrorCode::InternalError
        );
        assert_eq!(internal.data.unwrap()["kind"], "internal");
        let empty = required("  ", "sessionId").unwrap_err();
        assert_eq!(empty.data.unwrap()["kind"], "invalid_params");
    }

    #[cfg(feature = "scheduler")]
    #[tokio::test]
    async fn trash_and_restore_refuse_during_active_run() {
        use crate::acp::server_factory::{AcpServer, AcpServerFactoryConfig};
        use crate::conversation::message::Message;

        let root = tempfile::tempdir().unwrap();
        let data_dir = root.path().to_path_buf();
        let server = AcpServer::new_for_test(
            AcpServerFactoryConfig {
                builtins: AcpBuiltinSelection::default(),
                config_dir: data_dir.clone(),
                goose_platform: GoosePlatform::GooseCli,
                additional_source_roots: Vec::new(),
                session_cwd: None,
                enable_scheduler: false,
            },
            data_dir.clone(),
        );
        let conn = server.create_connection().await.unwrap();
        let manager = &conn.services().session_manager;
        let session = manager
            .create_session(
                data_dir,
                "trash".to_string(),
                crate::session::SessionType::User,
                crate::config::GooseMode::default(),
            )
            .await
            .unwrap();
        for message in [
            Message::user().with_text("oops").with_id("msg_honk_1"),
            Message::assistant().with_text("on it").with_id("reply_1"),
        ] {
            manager.add_message(&session.id, &message).await.unwrap();
        }
        let trash = |dry_run| TrashTurnRequest {
            session_id: session.id.clone(),
            message_id: "msg_honk_1".to_string(),
            dry_run,
        };

        conn.test_start_active_run(&session.id, "run-1".to_string())
            .await
            .unwrap();
        let busy = conn.on_trash_turn(trash(false)).await.unwrap_err();
        assert_eq!(busy.data.unwrap()["kind"], "active_run");
        let busy = conn
            .on_restore_trash(RestoreTrashRequest {
                session_id: session.id.clone(),
                batch_id: "trash_x".to_string(),
            })
            .await
            .unwrap_err();
        assert_eq!(busy.data.unwrap()["kind"], "active_run");

        conn.test_drop_active_run_guard(&session.id, "run-1");
        tokio::task::yield_now().await;

        let done = conn.on_trash_turn(trash(false)).await.unwrap();
        assert_eq!(done.row_count, 2);
        assert_eq!(done.first_message_id, "msg_honk_1");
        let batch_id = done.batch_id.unwrap();
        let listed = conn
            .on_list_trash(ListTrashRequest {
                session_id: session.id.clone(),
                include_restored: false,
            })
            .await
            .unwrap();
        assert_eq!(listed.batches.len(), 1);
        assert_eq!(listed.batches[0].reason, "undo");
        assert_eq!(listed.batches[0].label, "oops");
        let shown = conn
            .on_get_trash(GetTrashRequest {
                session_id: session.id.clone(),
                batch_id: batch_id.clone(),
            })
            .await
            .unwrap();
        assert_eq!(shown.messages.len(), 2);
        assert_eq!(shown.messages[0]["id"], "msg_honk_1");
        let restored = conn
            .on_restore_trash(RestoreTrashRequest {
                session_id: session.id.clone(),
                batch_id,
            })
            .await
            .unwrap();
        assert_eq!(restored.restored, 2);

        let missing = conn
            .on_trash_turn(TrashTurnRequest {
                session_id: "no-such-session".to_string(),
                message_id: "msg_honk_1".to_string(),
                dry_run: true,
            })
            .await
            .unwrap_err();
        assert_eq!(missing.data.unwrap()["kind"], "not_found");
    }
}

// Modified by Jonathan Mohrbacher, 2026: paged session export ACP handler and capability advertisement (honk-9qf.67).
use super::*;
use crate::session::paged_export::PagedExportError;

pub(super) const PAGED_EXPORT_CAPABILITY: &str = "pagedExport";
pub(super) const PAGED_EXPORT_VERSION: u64 = 1;

fn paged_export_error(session_id: &str, error: anyhow::Error) -> agent_client_protocol::Error {
    match error.downcast::<PagedExportError>() {
        Ok(PagedExportError::InvalidLimit(msg) | PagedExportError::InvalidCursor(msg)) => {
            agent_client_protocol::Error::invalid_params().data(msg)
        }
        Ok(PagedExportError::NotFound(msg)) => {
            agent_client_protocol::Error::resource_not_found(Some(session_id.to_string())).data(msg)
        }
        Err(error) => agent_client_protocol::Error::internal_error().data(error.to_string()),
    }
}

fn validate_paged_request(req: &ExportSessionRequest) -> Result<u64, agent_client_protocol::Error> {
    if req.format != SessionExportFormat::Json {
        return Err(agent_client_protocol::Error::invalid_params()
            .data("limit and before are only supported when format is json"));
    }
    let Some(limit) = req.limit else {
        return Err(agent_client_protocol::Error::invalid_params().data("before requires limit"));
    };
    Ok(limit)
}

impl AcpConnection {
    pub(super) async fn on_export_session_paged(
        &self,
        req: ExportSessionRequest,
    ) -> Result<ExportSessionResponse, agent_client_protocol::Error> {
        let limit = validate_paged_request(&req)?;
        let page = self
            .services
            .session_manager
            .export_session_paged(&req.session_id, limit, req.before.as_deref())
            .await
            .map_err(|e| paged_export_error(&req.session_id, e))?;
        Ok(ExportSessionResponse {
            data: page.data,
            has_more: Some(page.has_more),
            next_before: page.next_before,
            total_messages: Some(page.total_messages),
            client_prompt_count: page.client_prompt_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent_client_protocol::schema::v1::ErrorCode;

    #[test]
    fn agent_capabilities_advertise_paged_export() {
        assert_eq!(
            agent_capabilities_meta()
                .and_then(|meta| meta.get("goose").cloned())
                .and_then(|goose| goose.get(PAGED_EXPORT_CAPABILITY).cloned()),
            Some(serde_json::json!(PAGED_EXPORT_VERSION))
        );
    }

    #[test]
    fn paged_export_error_maps_variants() {
        let err = paged_export_error(
            "s1",
            PagedExportError::InvalidLimit("limit must be at least 1".to_string()).into(),
        );
        assert_eq!(err.code, ErrorCode::InvalidParams);
        assert_eq!(
            err.data,
            Some(serde_json::json!("limit must be at least 1"))
        );

        let err = paged_export_error(
            "s1",
            PagedExportError::InvalidCursor("bad cursor".to_string()).into(),
        );
        assert_eq!(err.code, ErrorCode::InvalidParams);
        assert_eq!(err.data, Some(serde_json::json!("bad cursor")));

        let err = paged_export_error(
            "s1",
            PagedExportError::NotFound("Session not found: s1".to_string()).into(),
        );
        assert_eq!(err.code, ErrorCode::ResourceNotFound);
        assert_eq!(err.data, Some(serde_json::json!("Session not found: s1")));

        let err = paged_export_error("s1", anyhow::anyhow!("database boom"));
        assert_eq!(err.code, ErrorCode::InternalError);
        assert_eq!(err.data, Some(serde_json::json!("database boom")));
    }

    #[test]
    fn validate_paged_export_request_rejects_markdown_and_missing_limit() {
        let markdown_with_limit = ExportSessionRequest {
            session_id: "s1".to_string(),
            format: SessionExportFormat::Markdown,
            limit: Some(10),
            before: None,
        };
        assert_eq!(
            validate_paged_request(&markdown_with_limit)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParams
        );

        let markdown_with_before = ExportSessionRequest {
            session_id: "s1".to_string(),
            format: SessionExportFormat::Markdown,
            limit: None,
            before: Some("v1:100:1".to_string()),
        };
        assert_eq!(
            validate_paged_request(&markdown_with_before)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParams
        );

        let before_without_limit = ExportSessionRequest {
            session_id: "s1".to_string(),
            format: SessionExportFormat::Json,
            limit: None,
            before: Some("v1:100:1".to_string()),
        };
        assert_eq!(
            validate_paged_request(&before_without_limit)
                .unwrap_err()
                .code,
            ErrorCode::InvalidParams
        );

        let valid = ExportSessionRequest {
            session_id: "s1".to_string(),
            format: SessionExportFormat::Json,
            limit: Some(10),
            before: None,
        };
        assert_eq!(validate_paged_request(&valid).unwrap(), 10);
    }
}

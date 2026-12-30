// Added by Jonathan Mohrbacher, 2026: search_session_history built-in tool for searching folded/compacted session history.

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use oi_kit_providers::conversation::unanswered_tool_requests;
use rmcp::model::{CallToolResult, ContentBlock, JsonObject, Tool, ToolAnnotations};

use crate::agents::state_machine::{
    applied, messages_since_kickoff, not_applicable, Emitter, GooseEffect, Operation,
    OperationResult,
};
use crate::conversation::message::{Message, ToolRequest};
use crate::conversation::Conversation;
use crate::providers::base::Provider;
use crate::session::extension_data::session_has_zero_extensions;
use crate::session::{Session, SessionManager};

pub const SESSION_HISTORY_SEARCH_TOOL_NAME: &str = "search_session_history";
pub const SESSION_HISTORY_SEARCH_TOOL_DESCRIPTION: &str =
    "Search earlier messages in this session that were folded or compacted away. Returns matching snippets ranked by relevance with timestamps and roles. Use this when you need exact details, code snippets, or user instructions from earlier in the session that are no longer in your active context window.";

pub fn session_history_search_tool() -> Tool {
    let schema: JsonObject = serde_json::from_value(serde_json::json!({
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query keywords to find in folded session history."
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of matching snippets to return (1-20, default 8).",
                "minimum": 1,
                "maximum": 20
            },
            "role": {
                "type": "string",
                "description": "Filter by author role ('user' or 'assistant').",
                "enum": ["user", "assistant"]
            }
        },
        "required": ["query"]
    }))
    .expect("valid session_history_search schema");

    Tool::new(
        SESSION_HISTORY_SEARCH_TOOL_NAME.to_string(),
        SESSION_HISTORY_SEARCH_TOOL_DESCRIPTION.to_string(),
        schema,
    )
    .annotate(
        ToolAnnotations::with_title("Search Session History".to_string())
            .read_only(true)
            .destructive(false)
            .idempotent(true)
            .open_world(false),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionHistorySearchArgs {
    pub query: String,
    pub limit: Option<usize>,
    pub role: Option<String>,
}

pub fn validate_session_history_search_args(
    args: Option<&JsonObject>,
) -> Result<SessionHistorySearchArgs, String> {
    let args = args.ok_or_else(|| "Missing required argument: 'query'".to_string())?;
    let query_val = args
        .get("query")
        .ok_or_else(|| "Missing required argument: 'query'".to_string())?;
    let query_str = query_val
        .as_str()
        .ok_or_else(|| "Argument 'query' must be a string".to_string())?;
    let trimmed = query_str.trim();
    if trimmed.is_empty() {
        return Err("Argument 'query' cannot be empty".to_string());
    }
    if trimmed.chars().count() > 500 {
        return Err("Argument 'query' exceeds maximum length of 500 characters".to_string());
    }

    let limit = match args.get("limit") {
        Some(val) => {
            let num = val
                .as_i64()
                .ok_or_else(|| "Argument 'limit' must be an integer".to_string())?;
            if !(1..=20).contains(&num) {
                return Err("Argument 'limit' must be between 1 and 20".to_string());
            }
            Some(num as usize)
        }
        None => None,
    };

    let role = match args.get("role") {
        Some(val) => {
            let r = val
                .as_str()
                .ok_or_else(|| "Argument 'role' must be a string".to_string())?;
            let r_lower = r.to_lowercase();
            if r_lower != "user" && r_lower != "assistant" {
                return Err("Argument 'role' must be either 'user' or 'assistant'".to_string());
            }
            Some(r_lower)
        }
        None => None,
    };

    Ok(SessionHistorySearchArgs {
        query: trimmed.to_string(),
        limit,
        role,
    })
}

pub async fn session_history_search_available(
    session: &Session,
    provider: &dyn Provider,
    session_manager: &SessionManager,
) -> bool {
    if provider.manages_own_context() {
        return false;
    }
    if session_has_zero_extensions(session) {
        return false;
    }
    session_manager
        .has_folded_history(&session.id)
        .await
        .unwrap_or(false)
}

pub struct SessionHistorySearchOperation {
    session_manager: Arc<SessionManager>,
    provider: Arc<dyn Provider>,
}

impl SessionHistorySearchOperation {
    pub fn new(session_manager: Arc<SessionManager>, provider: Arc<dyn Provider>) -> Self {
        Self {
            session_manager,
            provider,
        }
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for SessionHistorySearchOperation {
    fn name(&self) -> &'static str {
        "session_history_search"
    }

    async fn inference_tools(&self, session: &Session) -> Result<Vec<Tool>> {
        if session_history_search_available(
            session,
            self.provider.as_ref(),
            self.session_manager.as_ref(),
        )
        .await
        {
            Ok(vec![session_history_search_tool()])
        } else {
            Ok(Vec::new())
        }
    }

    async fn run(
        &self,
        session: &Session,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let messages = messages_since_kickoff(conversation)?;

        let search_requests: Vec<ToolRequest> = unanswered_tool_requests(messages)
            .filter(|request| {
                request
                    .tool_call
                    .as_ref()
                    .is_ok_and(|call| call.name == SESSION_HISTORY_SEARCH_TOOL_NAME)
            })
            .cloned()
            .collect();

        if search_requests.is_empty() {
            return not_applicable();
        }

        if emit.cancel_token().is_cancelled() {
            return not_applicable();
        }

        let mut response = Message::user();
        for request in search_requests {
            let result = if !session_history_search_available(
                session,
                self.provider.as_ref(),
                self.session_manager.as_ref(),
            )
            .await
            {
                Ok(CallToolResult::error(vec![ContentBlock::text(
                    "search_session_history is not available in this session",
                )]))
            } else {
                let tool_call = request.tool_call.as_ref().unwrap();
                match validate_session_history_search_args(tool_call.arguments.as_ref()) {
                    Ok(args) => {
                        let search_fut = self.session_manager.search_session_history(
                            &session.id,
                            &args.query,
                            args.limit,
                            args.role.as_deref(),
                        );
                        let search_res =
                            match emit.cancel_token().run_until_cancelled(search_fut).await {
                                Some(res) => res,
                                None => {
                                    return not_applicable();
                                }
                            };
                        match search_res {
                            Ok(search_result) => {
                                Ok(CallToolResult::success(vec![ContentBlock::text(
                                    search_result.formatted_output,
                                )]))
                            }
                            Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(
                                format!("Search failed: {err}"),
                            )])),
                        }
                    }
                    Err(err) => Ok(CallToolResult::error(vec![ContentBlock::text(err)])),
                }
            };
            let result = crate::agents::secret_mask::mask_tool_result(result);
            response.add_tool_response_with_metadata(request.id, result, request.metadata.as_ref());
        }

        if emit.cancel_token().is_cancelled() {
            return not_applicable();
        }

        let response = emit.message(response);
        applied([response.into()])
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::session::extension_data::EnabledExtensionsState;
    use oi_kit_providers::model::ModelConfig;
    use serde_json::json;

    #[test]
    fn test_session_history_search_tool_schema_and_annotations() {
        let tool = session_history_search_tool();
        assert_eq!(tool.name, SESSION_HISTORY_SEARCH_TOOL_NAME);
        assert_eq!(
            tool.description.as_deref(),
            Some(SESSION_HISTORY_SEARCH_TOOL_DESCRIPTION)
        );

        let schema = &tool.input_schema;
        assert_eq!(schema.get("type").and_then(|v| v.as_str()), Some("object"));
        let properties = schema
            .get("properties")
            .and_then(|v| v.as_object())
            .expect("properties object");

        let query_prop = properties
            .get("query")
            .and_then(|v| v.as_object())
            .expect("query property");
        assert_eq!(
            query_prop.get("type").and_then(|v| v.as_str()),
            Some("string")
        );

        let limit_prop = properties
            .get("limit")
            .and_then(|v| v.as_object())
            .expect("limit property");
        assert_eq!(
            limit_prop.get("type").and_then(|v| v.as_str()),
            Some("integer")
        );

        let role_prop = properties
            .get("role")
            .and_then(|v| v.as_object())
            .expect("role property");
        assert_eq!(
            role_prop.get("type").and_then(|v| v.as_str()),
            Some("string")
        );

        let required = schema
            .get("required")
            .and_then(|v| v.as_array())
            .expect("required array");
        assert!(required.iter().any(|v| v.as_str() == Some("query")));

        let annotations = tool.annotations.expect("annotations present");
        assert_eq!(annotations.read_only_hint, Some(true));
        assert_eq!(annotations.destructive_hint, Some(false));
        assert_eq!(annotations.idempotent_hint, Some(true));
        assert_eq!(annotations.open_world_hint, Some(false));
        assert_eq!(annotations.title.as_deref(), Some("Search Session History"));
    }

    #[test]
    fn test_validate_args_valid() {
        let args: JsonObject = serde_json::from_value(json!({
            "query": "find earlier code"
        }))
        .unwrap();
        let res = validate_session_history_search_args(Some(&args)).unwrap();
        assert_eq!(res.query, "find earlier code");
        assert_eq!(res.limit, None);
        assert_eq!(res.role, None);

        let args_full: JsonObject = serde_json::from_value(json!({
            "query": "deploy script",
            "limit": 5,
            "role": "Assistant"
        }))
        .unwrap();
        let res_full = validate_session_history_search_args(Some(&args_full)).unwrap();
        assert_eq!(res_full.query, "deploy script");
        assert_eq!(res_full.limit, Some(5));
        assert_eq!(res_full.role.as_deref(), Some("assistant"));
    }

    #[test]
    fn test_validate_args_invalid() {
        // Missing args
        assert!(validate_session_history_search_args(None).is_err());

        // Missing query
        let no_query: JsonObject = serde_json::from_value(json!({})).unwrap();
        assert!(validate_session_history_search_args(Some(&no_query)).is_err());

        // Empty query
        let empty_query: JsonObject = serde_json::from_value(json!({
            "query": "   \n\t  "
        }))
        .unwrap();
        assert!(validate_session_history_search_args(Some(&empty_query)).is_err());

        // Oversized query (> 500 chars)
        let long_query: JsonObject = serde_json::from_value(json!({
            "query": "a".repeat(501)
        }))
        .unwrap();
        assert!(validate_session_history_search_args(Some(&long_query)).is_err());

        // Invalid limit (< 1)
        let limit_zero: JsonObject = serde_json::from_value(json!({
            "query": "test",
            "limit": 0
        }))
        .unwrap();
        assert!(validate_session_history_search_args(Some(&limit_zero)).is_err());

        // Invalid limit (> 20)
        let limit_high: JsonObject = serde_json::from_value(json!({
            "query": "test",
            "limit": 21
        }))
        .unwrap();
        assert!(validate_session_history_search_args(Some(&limit_high)).is_err());

        // Invalid role
        let bad_role: JsonObject = serde_json::from_value(json!({
            "query": "test",
            "role": "system"
        }))
        .unwrap();
        assert!(validate_session_history_search_args(Some(&bad_role)).is_err());
    }

    struct DummyProvider {
        manages_context: bool,
    }

    #[async_trait]
    impl Provider for DummyProvider {
        fn get_name(&self) -> &str {
            "dummy"
        }
        fn manages_own_context(&self) -> bool {
            self.manages_context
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

    #[tokio::test]
    async fn test_availability_gating() {
        let temp_dir = tempfile::tempdir().unwrap();
        let session_mgr = SessionManager::new(temp_dir.path().to_path_buf());

        let mut session = session_mgr
            .create_session(
                temp_dir.path().to_path_buf(),
                "Test session".to_string(),
                crate::session::session_manager::SessionType::User,
                crate::config::GooseMode::Auto,
            )
            .await
            .unwrap();

        // 1. Initial fresh session with no folded history -> unavailable
        let provider_normal = DummyProvider {
            manages_context: false,
        };
        assert!(
            !session_history_search_available(&session, &provider_normal, &session_mgr).await,
            "fresh session with no folded history must not advertise search_session_history"
        );

        // 2. Add an active message -> still unavailable
        let active = Message::user().with_text("Active message");
        session_mgr.add_message(&session.id, &active).await.unwrap();
        assert!(
            !session_history_search_available(&session, &provider_normal, &session_mgr).await,
            "session with only active messages must not advertise search_session_history"
        );

        // 3. Add a folded message without compaction/recall marker -> still unavailable
        let folded = Message::user().with_text("Folded message").with_metadata(
            crate::conversation::message::MessageMetadata::default().with_agent_invisible(),
        );
        session_mgr.add_message(&session.id, &folded).await.unwrap();
        assert!(
            !session_history_search_available(&session, &provider_normal, &session_mgr).await,
            "folded message without compaction/recall marker must not advertise search_session_history"
        );

        // 3b. Add a compaction marker -> now available
        let summary = Message::user()
            .with_text("Compaction summary")
            .with_metadata(crate::conversation::message::MessageMetadata {
                compaction_summary: true,
                ..Default::default()
            });
        session_mgr
            .add_message(&session.id, &summary)
            .await
            .unwrap();
        assert!(
            session_history_search_available(&session, &provider_normal, &session_mgr).await,
            "session with folded history and compaction marker must advertise search_session_history"
        );

        // 4. Provider manages own context -> unavailable
        let provider_manages = DummyProvider {
            manages_context: true,
        };
        assert!(
            !session_history_search_available(&session, &provider_manages, &session_mgr).await,
            "provider managing own context must not advertise search_session_history"
        );

        // 5. Session has zero extensions -> unavailable
        use crate::session::extension_data::ExtensionState;
        let zero_ext = EnabledExtensionsState::new(Vec::new());
        zero_ext
            .to_extension_data(&mut session.extension_data)
            .unwrap();
        assert!(
            !session_history_search_available(&session, &provider_normal, &session_mgr).await,
            "session with zero extensions must not advertise search_session_history"
        );
    }

    #[tokio::test]
    async fn test_cancellation_returns_not_applicable() {
        let temp_dir = tempfile::tempdir().unwrap();
        let session_mgr = Arc::new(SessionManager::new(temp_dir.path().to_path_buf()));

        let session = session_mgr
            .create_session(
                temp_dir.path().to_path_buf(),
                "Cancel test session".to_string(),
                crate::session::session_manager::SessionType::User,
                crate::config::GooseMode::Auto,
            )
            .await
            .unwrap();

        let provider: Arc<dyn Provider> = Arc::new(DummyProvider {
            manages_context: false,
        });

        let op = SessionHistorySearchOperation::new(session_mgr.clone(), provider);

        let cancel_token = tokio_util::sync::CancellationToken::new();
        cancel_token.cancel(); // Pre-cancel

        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let emit = Emitter::new(tx, cancel_token);

        let args_map = match json!({"query": "test query"}) {
            serde_json::Value::Object(map) => map,
            _ => unreachable!(),
        };
        let assistant_msg = Message::assistant().with_tool_request(
            "call_cancel_1",
            Ok(
                rmcp::model::CallToolRequestParams::new(SESSION_HISTORY_SEARCH_TOOL_NAME)
                    .with_arguments(args_map),
            ),
        );

        let conv = Conversation::new_unvalidated(vec![
            Message::user().with_text("kickoff"),
            assistant_msg,
        ]);

        let res = op.run(&session, &conv, &emit).await.unwrap();
        assert!(
            matches!(res, OperationResult::NotApplicable),
            "cancelled operation must return NotApplicable"
        );
    }
}

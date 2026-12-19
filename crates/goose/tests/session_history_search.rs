// Added by Jonathan Mohrbacher, 2026: integration test verifying end-to-end session history search after fold/compaction.

use anyhow::Result;
use async_trait::async_trait;
use futures::StreamExt;
use goose::agents::{
    GoosePlatform, SessionConfig, StateMachineServices, StateMachineServicesConfig,
};
use goose::config::permission::PermissionManager;
use goose::config::GooseMode;
use goose::context_mgmt::rolling::{self, RollingMemorySettings};
use goose::conversation::message::{Message, MessageContent, MessageUsage};
use goose::conversation::Conversation;
use goose::providers::base::{
    stream_from_single_message, MessageStream, Provider, ProviderMetadata,
};
use goose::session::session_manager::SessionType;
use goose::session::{Session, SessionManager};
use oi_kit_providers::conversation::token_usage::{ProviderUsage, Usage};
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::{CallToolRequestParams, Role, Tool};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tempfile::TempDir;

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct CapturedRequest {
    is_memory: bool,
    system: String,
    messages: Vec<Message>,
    tools: Vec<Tool>,
}

type ResponseQueue = Arc<Mutex<VecDeque<Result<(Message, ProviderUsage), ProviderError>>>>;

struct MockSearchProvider {
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    responses: ResponseQueue,
}

impl MockSearchProvider {
    fn new() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            responses: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    fn queue_response(&self, res: Result<(Message, ProviderUsage), ProviderError>) {
        self.responses.lock().unwrap().push_back(res);
    }

    fn captured_requests(&self) -> Vec<CapturedRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn classify_request(system: &str, messages: &[Message]) -> bool {
        system.contains("## Your memory")
            || messages.iter().any(|m| {
                m.as_concat_text()
                    .contains("Write your memory of the history in the system prompt.")
            })
            || messages
                .iter()
                .any(|m| m.as_concat_text().contains(rolling::IN_BAND_REQUEST_MARKER))
    }
}

#[async_trait]
impl Provider for MockSearchProvider {
    fn get_name(&self) -> &str {
        "mock-search"
    }

    async fn stream(
        &self,
        _model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let is_memory = Self::classify_request(system, messages);

        self.requests.lock().unwrap().push(CapturedRequest {
            is_memory,
            system: system.to_string(),
            messages: messages.to_vec(),
            tools: tools.to_vec(),
        });

        let mut queue = self.responses.lock().unwrap();
        let (msg, usage) = if is_memory {
            (
                Message::assistant().with_text("Summary of folded conversation history."),
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(100), Some(50), Some(150)),
                ),
            )
        } else if let Some(res) = queue.pop_front() {
            res?
        } else {
            (
                Message::assistant().with_text("Default mock reply"),
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(100), Some(50), Some(150)),
                ),
            )
        };

        Ok(stream_from_single_message(msg, usage))
    }
}

impl goose::providers::base::ProviderDescriptor for MockSearchProvider {
    fn metadata() -> ProviderMetadata {
        ProviderMetadata {
            name: "mock-search".to_string(),
            display_name: "Mock Search Provider".to_string(),
            description: "Mock provider for search integration tests".to_string(),
            default_model: "mock-model".to_string(),
            known_models: vec![],
            model_doc_link: "".to_string(),
            config_keys: vec![],
            setup_steps: vec![],
            setup: None,
            deprecated: None,
            catalog_provider_id: None,
            featured: false,
        }
    }
}

static PROCESS_ROOT: std::sync::LazyLock<TempDir> =
    std::sync::LazyLock::new(|| TempDir::new().unwrap());

fn isolate_process() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::set_var("GOOSE_PATH_ROOT", PROCESS_ROOT.path());
        std::env::set_var("GOOSE_TELEMETRY_OFF", "1");
        std::env::set_var("GOOSE_DISABLE_KEYRING", "1");
        std::env::remove_var(rolling::ENV_BUDGET);
        std::env::remove_var(rolling::ENV_TAIL);
    });
}

fn isolated_services(temp_dir: &TempDir) -> Arc<StateMachineServices> {
    isolate_process();
    StateMachineServices::with_config(StateMachineServicesConfig::new(
        Arc::new(SessionManager::new(temp_dir.path().join("data"))),
        Arc::new(PermissionManager::new(temp_dir.path().join("config"))),
        None,
        true,
        GoosePlatform::GooseCli,
    ))
}

fn build_long_message(role: Role, label: &str, count: usize) -> Message {
    let text = format!("{label} {}", "detailed context ".repeat(count));
    match role {
        Role::User => Message::user().with_text(text),
        Role::Assistant => Message::assistant().with_text(text),
    }
}

async fn setup_test_session(
    services: &StateMachineServices,
    temp_dir: &TempDir,
    session_name: &str,
    messages: Vec<Message>,
    initial_usage: Option<Usage>,
) -> Result<Session> {
    let session = services
        .session_manager
        .create_session(
            temp_dir.path().join("data"),
            session_name.to_string(),
            SessionType::Hidden,
            GooseMode::default(),
        )
        .await?;

    let conversation = Conversation::new_unvalidated(messages);
    services
        .session_manager
        .replace_conversation(&session.id, &conversation)
        .await?;

    let usage = initial_usage.unwrap_or_else(|| Usage::new(Some(3500), Some(200), Some(3700)));
    services
        .session_manager
        .update(&session.id)
        .usage(usage)
        .accumulated_usage(usage)
        .apply()
        .await?;

    let reloaded = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    Ok(reloaded)
}

#[tokio::test]
async fn test_session_history_search_end_to_end_after_fold() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    // Initial messages with unique searchable keywords
    let mut messages = vec![
        build_long_message(Role::User, "DEPLOY_MAGIC_KEYWORD setup instructions", 1500),
        build_long_message(
            Role::Assistant,
            "DEPLOY_MAGIC_KEYWORD confirmed executed successfully",
            1500,
        ),
        build_long_message(Role::User, "turn 2 normal prompt", 1500),
        build_long_message(Role::Assistant, "turn 2 normal reply", 1500),
        build_long_message(Role::User, "turn 3 prompt", 1500),
        build_long_message(Role::Assistant, "turn 3 reply", 1500),
    ];
    messages[5].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-search-fold",
        messages,
        Some(Usage::new(Some(24_000), Some(1000), Some(25_000))),
    )
    .await?;

    // Enable rolling memory: budget 12000, tail 3000
    let mut s = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    rolling::write_settings(
        &mut s.extension_data,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(s.extension_data)
        .apply()
        .await?;

    let provider = Arc::new(MockSearchProvider::new());
    // Provider Turn 3 reply triggers search_session_history tool call
    let search_tool_call = CallToolRequestParams::new(
        goose::agents::state_machine::ops_session_history_search::SESSION_HISTORY_SEARCH_TOOL_NAME,
    )
    .with_arguments(
        serde_json::json!({
            "query": "DEPLOY_MAGIC_KEYWORD",
            "limit": 5
        })
        .as_object()
        .unwrap()
        .clone(),
    );

    let turn3_tool_req =
        Message::assistant().with_tool_request("search_call_1", Ok(search_tool_call));
    let turn3_usage = ProviderUsage::new(
        "mock-model".to_string(),
        Usage::new(Some(2_000), Some(200), Some(2_200)),
    );
    provider.queue_response(Ok((turn3_tool_req, turn3_usage)));

    // Provider Turn 3 second step: final answer after tool response
    let turn3_final =
        Message::assistant().with_text("Found the deploy instructions in folded history!");
    let turn3_final_usage = ProviderUsage::new(
        "mock-model".to_string(),
        Usage::new(Some(500), Some(100), Some(600)),
    );
    provider.queue_response(Ok((turn3_final, turn3_final_usage)));

    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let new_user_prompt = Message::user().with_text("What were the deploy instructions earlier?");
    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services
        .reply(new_user_prompt, session_config, None)
        .await?;
    tokio::pin!(reply_stream);

    while let Some(event_res) = reply_stream.next().await {
        event_res?;
    }

    // 1. Verify DB has recall message with receipt
    let reloaded = services
        .session_manager
        .get_session(&session.id, true)
        .await?;
    let conv = reloaded.conversation.unwrap();
    let raw_messages = conv.messages();

    let recall_msg = raw_messages
        .iter()
        .find(|m| rolling::fold_part(m) == Some("recall"))
        .expect("recall message must exist after fold");

    let recall_text = recall_msg.as_concat_text();
    assert!(
        recall_text.contains("exact text remains searchable via search_session_history"),
        "recall prompt must contain compaction receipt: {recall_text}"
    );

    // 2. Verify search_session_history was advertised in tools for the main call
    let captured = provider.captured_requests();
    let main_call = captured
        .iter()
        .find(|r| !r.is_memory)
        .expect("main provider call must exist");

    assert!(
        main_call
            .tools
            .iter()
            .any(|t| t.name == "search_session_history"),
        "search_session_history must be advertised in tools"
    );

    // 3. Verify tool response in the conversation contains matching snippets with timestamp and role
    let resp_text = raw_messages
        .iter()
        .find_map(|m| {
            m.content.iter().find_map(|c| match c {
                MessageContent::ToolResponse(tr) => tr.tool_result.as_ref().ok().map(|res| {
                    res.content
                        .iter()
                        .filter_map(|b| match b {
                            rmcp::model::ContentBlock::Text(t) => Some(t.text.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                }),
                _ => None,
            })
        })
        .expect("tool response text must exist in conversation");

    assert!(
        resp_text.contains("[DEPLOY_MAGIC_KEYWORD]"),
        "tool response should contain highlighted search query term: {resp_text}"
    );
    assert!(
        resp_text.contains("UTC"),
        "tool response should contain UTC timestamp: {resp_text}"
    );
    assert!(
        resp_text.contains("user") || resp_text.contains("assistant"),
        "tool response should contain role: {resp_text}"
    );

    // 4. Verify list_tools also advertises search_session_history
    let listed_tools = services.list_tools(&session.id, None).await?;
    assert!(
        listed_tools
            .iter()
            .any(|t| t.name == "search_session_history"),
        "list_tools must advertise search_session_history"
    );

    Ok(())
}

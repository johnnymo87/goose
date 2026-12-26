// Added by Jonathan Mohrbacher, 2026: context notices and self-compaction on real turns, including delegates.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use oi_kit_agent::final_output::FINAL_OUTPUT_TOOL_NAME;
use oi_kit_agent::max_turns::MAX_TURNS_MESSAGE;
use oi_kit_agent::subagent::{SubagentOutcome, SubagentUpdate};
use oi_kit_providers::base::{stream_from_single_message, MessageStream, Provider};
use oi_kit_providers::conversation::token_usage::{ProviderUsage, Usage};
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::{CallToolRequestParams, Tool};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

use super::*;
use crate::agents::state_machine::ops_self_compact::{
    SELF_COMPACT_ALREADY_COMPACTED_MESSAGE, SELF_COMPACT_FAILED_CONTINUE_MESSAGE,
};
use crate::agents::subagent_handler::ForegroundSubagentRunner;
use crate::agents::{
    AgentEvent, GoosePlatform, SessionConfig, StateMachineServices, StateMachineServicesConfig,
    TurnSettings,
};
use crate::config::permission::PermissionManager;
use crate::context_mgmt::rolling::{self, RollingMemorySettings};
use crate::recipe::{Recipe, Settings};
use crate::session::extension_data::{EnabledExtensionsState, ExtensionData, ExtensionState};
use crate::session::SessionManager;

const PROVIDER: &str = "gcp_vertex_ai";
const MODEL: &str = "claude-test-replay";
const TASK: &str = "Review the parser change and report every defect.";
const SUMMARY: &str = "<summary of the work so far>";
const NOTICE: usize = 250_000;
const NOTICE_TAG: &str = "<context-notice>";

/// One scripted model reply: a tool call, and the context size it reports.
/// An empty reply stands for a context-length error.
fn call(name: &str, arguments: Value, tokens: i64) -> (Message, i64) {
    let request = CallToolRequestParams::new(name.to_string())
        .with_arguments(arguments.as_object().unwrap().clone());
    let id = format!("call-{}", uuid::Uuid::new_v4());
    (
        Message::assistant().with_tool_request(id, Ok(request)),
        tokens,
    )
}

fn work(tokens: i64) -> (Message, i64) {
    call("nosuch__tool", json!({}), tokens)
}

fn compact(tokens: i64) -> (Message, i64) {
    call(
        SELF_COMPACT_TOOL_NAME,
        json!({"prompt": "Carry on with the review."}),
        tokens,
    )
}

fn final_output(arguments: Value, tokens: i64) -> (Message, i64) {
    call(FINAL_OUTPUT_TOOL_NAME, arguments, tokens)
}

struct ScriptedProvider {
    replies: Mutex<VecDeque<(Message, i64)>>,
    summary_error: Option<ProviderError>,
    requests: Mutex<Vec<Vec<Message>>>,
    summaries: Mutex<usize>,
}

impl ScriptedProvider {
    fn new(replies: Vec<(Message, i64)>) -> Arc<Self> {
        Self::with_summary_error(replies, None)
    }

    fn with_summary_error(
        replies: Vec<(Message, i64)>,
        summary_error: Option<ProviderError>,
    ) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into()),
            summary_error,
            requests: Mutex::default(),
            summaries: Mutex::default(),
        })
    }

    fn requests(&self) -> Vec<Vec<Message>> {
        self.requests.lock().unwrap().clone()
    }

    fn summaries(&self) -> usize {
        *self.summaries.lock().unwrap()
    }
}

#[async_trait]
impl Provider for ScriptedProvider {
    fn get_name(&self) -> &str {
        PROVIDER
    }

    async fn get_context_limit(&self, _model: &str, _override_limit: Option<usize>) -> usize {
        1_000_000
    }

    async fn stream(
        &self,
        _model_config: &ModelConfig,
        _system: &str,
        messages: &[Message],
        _tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let last = messages
            .last()
            .map(Message::as_concat_text)
            .unwrap_or_default();
        let standalone = last.contains("Please summarize the conversation history");
        let summarizing =
            standalone || last.contains("write a structured summary of the conversation so far");
        let (reply, tokens) = if summarizing {
            *self.summaries.lock().unwrap() += 1;
            if let Some(error) = self.summary_error.as_ref().filter(|_| !standalone) {
                return Err(error.clone());
            }
            (Message::assistant().with_text(SUMMARY), 260_000)
        } else {
            self.requests.lock().unwrap().push(messages.to_vec());
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| (Message::assistant().with_text("done"), 1_000))
        };
        if reply.content.is_empty() {
            return Err(ProviderError::ContextLengthExceeded("too long".to_string()));
        }
        let usage = Usage::new(Some(tokens - 10), Some(10), Some(tokens));
        Ok(stream_from_single_message(
            reply,
            ProviderUsage::new(MODEL.to_string(), usage),
        ))
    }
}

/// Services with the production compaction limits and the given notice threshold.
/// Settings are passed in rather than set in the environment, which would leak into
/// tests running in parallel.
fn services(dir: &TempDir, provider: &dyn Provider, notice: usize) -> Arc<StateMachineServices> {
    let data = dir.path().to_path_buf();
    let mut config = StateMachineServicesConfig::new(
        Arc::new(SessionManager::new(data.clone())),
        Arc::new(PermissionManager::new(data)),
        None,
        true,
        GoosePlatform::GooseCli,
    );
    config.turn_settings = Some(TurnSettings {
        compaction_threshold: 0.8,
        compaction_token_limit: 800_000,
        standalone_compaction: false,
        context_notice_tokens: notice,
        ..TurnSettings::from_config(provider, &ModelConfig::new(MODEL))
    });
    StateMachineServices::with_config(config)
}

fn recipe(max_turns: usize) -> Recipe {
    Recipe {
        version: "1.0.0".to_string(),
        title: "T".to_string(),
        description: "T".to_string(),
        instructions: Some("You are a reviewer.".to_string()),
        prompt: Some(TASK.to_string()),
        extensions: Some(vec![]),
        settings: Some(Settings {
            goose_provider: None,
            goose_model: None,
            temperature: None,
            max_turns: Some(max_turns),
            thinking_effort: None,
        }),
        activities: None,
        author: None,
        parameters: None,
        response: Some(crate::recipe::Response {
            json_schema: json!({
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"]
            }),
        }),
        sub_recipes: None,
        retry: None,
    }
}

async fn run_delegate(provider: Arc<ScriptedProvider>, max_turns: usize) -> SubagentOutcome {
    let request = format!("Subagent ID: child\n\n{TASK}");
    run_delegate_on(provider, max_turns, &request).await
}

/// `request` is the message that starts the turn; a resumed delegate's differs from
/// the task in its recipe.
async fn run_delegate_on(
    provider: Arc<ScriptedProvider>,
    max_turns: usize,
    request: &str,
) -> SubagentOutcome {
    let dir = TempDir::new().unwrap();
    let services = services(&dir, provider.as_ref(), NOTICE);
    let manager = &services.session_manager;
    let mode = crate::config::GooseMode::Auto;
    let parent = manager
        .create_session(
            dir.path().to_path_buf(),
            "parent".to_string(),
            SessionType::User,
            mode,
        )
        .await
        .unwrap();
    let child = manager
        .create_session(
            dir.path().to_path_buf(),
            "child".to_string(),
            SessionType::SubAgent,
            mode,
        )
        .await
        .unwrap();
    let mut extension_data = ExtensionData::default();
    EnabledExtensionsState::new(vec![])
        .to_extension_data(&mut extension_data)
        .unwrap();
    manager
        .update(&child.id)
        .recipe(Some(recipe(max_turns)))
        .provider_name(PROVIDER)
        .model_config(ModelConfig::new(MODEL))
        .extension_data(extension_data)
        .parent_session_id(Some(parent.id.clone()))
        .apply()
        .await
        .unwrap();
    manager
        .add_message(&child.id, &Message::user().with_text(request))
        .await
        .unwrap();
    services
        .update_provider(provider, ModelConfig::new(MODEL), &child.id)
        .await
        .unwrap();

    let runner = ForegroundSubagentRunner::new(Arc::clone(&services));
    let subagent = runner.load(&child.id).await.unwrap();
    let mut updates = runner.spawn(subagent, CancellationToken::new());
    let mut outcome = None;
    while let Some(update) = updates.next().await {
        if let SubagentUpdate::Finished(finished) = update {
            outcome = Some(finished);
        }
    }
    outcome.expect("delegate finished without an outcome")
}

async fn run_session(
    provider: Arc<ScriptedProvider>,
    notice: usize,
    rolling_memory: bool,
    retry: bool,
) {
    let dir = TempDir::new().unwrap();
    let services = services(&dir, provider.as_ref(), notice);
    let session = services
        .session_manager
        .create_session(
            dir.path().to_path_buf(),
            "session".to_string(),
            SessionType::User,
            crate::config::GooseMode::Auto,
        )
        .await
        .unwrap();
    if rolling_memory {
        let mut extension_data = session.extension_data.clone();
        rolling::write_settings(
            &mut extension_data,
            Some(RollingMemorySettings {
                budget_tokens: 900_000,
                tail_tokens: 100_000,
            }),
        );
        services
            .session_manager
            .update(&session.id)
            .extension_data(extension_data)
            .apply()
            .await
            .unwrap();
    }
    if retry {
        let mut recipe = recipe(20);
        recipe.response = None;
        recipe.retry = Some(crate::agents::types::RetryConfig {
            max_retries: 1,
            timeout_seconds: None,
            on_failure: None,
            on_failure_timeout_seconds: None,
            checks: vec![],
        });
        services
            .session_manager
            .update(&session.id)
            .recipe(Some(recipe))
            .apply()
            .await
            .unwrap();
    }
    services
        .update_provider(provider, ModelConfig::new(MODEL), &session.id)
        .await
        .unwrap();
    let config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: Some(20),
    };
    let mut events = services
        .reply(Message::user().with_text(TASK), config, None)
        .await
        .unwrap();
    while let Some(event) = events.next().await {
        if let AgentEvent::Message(message) = event.unwrap() {
            assert!(
                !message.as_concat_text().contains(NOTICE_TAG),
                "a notice must not reach clients as a message"
            );
        }
    }
}

fn notices(request: &[Message]) -> usize {
    request
        .iter()
        .map(|message| message.as_concat_text().matches(NOTICE_TAG).count())
        .sum()
}

fn all_text(request: &[Message]) -> String {
    request
        .iter()
        .map(Message::as_concat_text)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Everything already sent is sent again unchanged, so the provider cache still hits.
/// Content is compared flat: request preparation merges neighbouring user messages.
fn assert_extends(previous: &[Message], next: &[Message]) {
    let flat = |request: &[Message]| -> Vec<Value> {
        request
            .iter()
            .flat_map(|message| &message.content)
            .map(|content| serde_json::to_value(content).unwrap())
            .collect()
    };
    let (previous, next) = (flat(previous), flat(next));
    assert!(next.len() > previous.len());
    assert_eq!(previous[..], next[..previous.len()]);
}

#[tokio::test]
async fn delegate_compacts_after_a_notice_and_returns_a_valid_answer() {
    let provider = ScriptedProvider::new(vec![
        work(200_000),
        work(260_000),
        compact(262_000),
        work(40_000),
        final_output(json!({"wrong": 1}), 41_000),
        final_output(json!({"summary": "two defects"}), 42_000),
    ]);
    let outcome = run_delegate(provider.clone(), 20).await;

    let SubagentOutcome::Completed(output) = outcome else {
        panic!("expected a final answer, got {outcome:?}");
    };
    assert_eq!(
        serde_json::from_str::<Value>(&output).unwrap(),
        json!({"summary": "two defects"})
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 6);
    assert_eq!(provider.summaries(), 1);
    assert_eq!(notices(&requests[1]), 0, "200K is under the threshold");
    assert_eq!(notices(&requests[2]), 1);
    assert_extends(&requests[1], &requests[2]);

    let resumed = all_text(&requests[3]);
    assert!(resumed.contains(SUMMARY) && resumed.contains("Carry on with the review."));
    assert!(resumed.contains(&format!("<original-task>\n{TASK}")));
    assert!(resumed.contains("you must still call the `final_output` tool"));
    assert_eq!(resumed.matches(TASK).count(), 1, "the task is not repeated");
    assert_eq!(notices(&requests[3]), 0, "compaction clears the notices");
}

#[tokio::test]
async fn turn_limit_and_budget_count_across_repeated_compactions() {
    let provider = ScriptedProvider::new(vec![
        work(260_000),
        compact(262_000),
        work(40_000),
        compact(262_000),
        work(40_000),
        work(41_000),
        work(42_000),
    ]);
    let outcome = run_delegate(provider.clone(), 6).await;

    assert!(
        matches!(&outcome, SubagentOutcome::Failed(reason) if reason == MAX_TURNS_MESSAGE),
        "{outcome:?}"
    );
    assert_eq!(
        provider.summaries(),
        2,
        "grew past 50K, so it may compact again"
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 6, "six turns, not six per compaction");
    assert!(all_text(&requests[4]).contains("<turn-budget>4/6 used</turn-budget>"));
    assert!(all_text(&requests[5]).contains("<turn-budget>5/6 used</turn-budget>"));
}

#[tokio::test]
async fn compacting_again_without_growth_is_refused() {
    let provider = ScriptedProvider::new(vec![
        work(260_000),
        compact(262_000),
        compact(40_000),
        compact(41_000),
        compact(89_999),
        compact(90_000),
        final_output(json!({"summary": "ok"}), 40_000),
    ]);
    let outcome = run_delegate(provider.clone(), 20).await;

    assert!(
        matches!(outcome, SubagentOutcome::Completed(_)),
        "{outcome:?}"
    );
    assert_eq!(
        provider.summaries(),
        2,
        "only the last call had grown by 50K"
    );
    let refused = provider.requests()[5]
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|content| content.as_tool_response_text())
        .filter(|text| text.contains(SELF_COMPACT_ALREADY_COMPACTED_MESSAGE))
        .count();
    assert_eq!(refused, 3);
}

fn failing(replies: Vec<(Message, i64)>) -> Arc<ScriptedProvider> {
    ScriptedProvider::with_summary_error(
        replies,
        Some(ProviderError::ExecutionError("summary failed".to_string())),
    )
}

/// The turn limit is exactly the number of model calls: a failure costs one turn, the
/// call itself. The second attempt is refused, because nothing has grown since.
#[tokio::test]
async fn delegate_survives_a_failed_compaction() {
    let provider = failing(vec![
        work(260_000),
        compact(262_000),
        compact(263_000),
        work(264_000),
        final_output(json!({"summary": "still here"}), 265_000),
    ]);
    let outcome = run_delegate(provider.clone(), 5).await;

    assert!(
        matches!(&outcome, SubagentOutcome::Completed(output) if output.contains("still here")),
        "{outcome:?}"
    );
    assert_eq!(provider.summaries(), 1);
    let requests = provider.requests();
    assert!(all_text(&requests[2]).contains(SELF_COMPACT_FAILED_CONTINUE_MESSAGE));
    assert_extends(&requests[1], &requests[2]);
}

#[tokio::test]
async fn overflow_after_a_failed_compaction_carries_the_task() {
    let provider = failing(vec![
        work(260_000),
        compact(262_000),
        (Message::assistant(), 0),
        final_output(json!({"summary": "recovered"}), 40_000),
    ]);
    let outcome = run_delegate(provider.clone(), 20).await;

    assert!(
        matches!(&outcome, SubagentOutcome::Completed(output) if output.contains("recovered")),
        "{outcome:?}"
    );
    let requests = provider.requests();
    let recovered = all_text(requests.last().unwrap());
    assert!(recovered.contains(TASK), "{recovered}");
    assert!(!recovered.contains(SELF_COMPACT_FAILED_CONTINUE_MESSAGE));
    assert_eq!(notices(requests.last().unwrap()), 0);
}

#[tokio::test]
async fn a_resumed_delegate_keeps_its_follow_up() {
    let provider = ScriptedProvider::new(vec![
        work(260_000),
        compact(262_000),
        work(40_000),
        compact(262_000),
        final_output(json!({"summary": "tests covered"}), 40_000),
    ]);
    let outcome = run_delegate_on(provider.clone(), 20, "Also cover the tests.").await;

    assert!(
        matches!(outcome, SubagentOutcome::Completed(_)),
        "{outcome:?}"
    );
    assert_eq!(provider.summaries(), 2);
    for request in [2, 4] {
        let resumed = all_text(&provider.requests()[request]);
        assert!(resumed.contains(&format!("<original-task>\n{TASK}")));
        assert!(resumed.contains("<current-request>\nAlso cover the tests."));
    }
}

#[tokio::test]
async fn no_notice_when_few_turns_are_left() {
    for (max_turns, expected) in [(6, 1), (5, 0)] {
        let provider = ScriptedProvider::new(vec![
            work(260_000),
            final_output(json!({"summary": "ok"}), 261_000),
        ]);
        let outcome = run_delegate(provider.clone(), max_turns).await;
        assert!(
            matches!(outcome, SubagentOutcome::Completed(_)),
            "{outcome:?}"
        );
        assert_eq!(notices(&provider.requests()[1]), expected, "{max_turns}");
    }
}

#[tokio::test]
async fn notices_repeat_every_fifty_thousand_tokens_and_keep_the_prefix() {
    let sizes = [200, 255, 270, 299, 305, 340, 360, 420];
    let expected = [0, 0, 1, 1, 1, 2, 2, 3, 4];
    let provider = ScriptedProvider::new(sizes.iter().map(|k| work(k * 1000)).collect());
    run_session(provider.clone(), NOTICE, false, false).await;

    let requests = provider.requests();
    let seen: Vec<usize> = requests.iter().map(|request| notices(request)).collect();
    assert_eq!(seen, expected);
    for pair in requests.windows(2) {
        assert_extends(&pair[0], &pair[1]);
    }
}

#[tokio::test]
async fn no_notice_when_off_or_when_the_session_cannot_self_compact() {
    for (threshold, rolling_memory, retry) in [
        (0, false, false),
        (NOTICE, true, false),
        (NOTICE, false, true),
    ] {
        let provider = ScriptedProvider::new(vec![work(260_000), work(360_000)]);
        run_session(provider.clone(), threshold, rolling_memory, retry).await;
        let requests = provider.requests();
        assert!(requests.len() >= 3, "{threshold} {rolling_memory} {retry}");
        assert!(
            requests.iter().all(|request| notices(request) == 0),
            "{threshold} {rolling_memory} {retry}"
        );
    }
}

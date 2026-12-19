// Modified by Jonathan Mohrbacher, 2026: rolling memory integration tests ported to 1.60 state machine.
use anyhow::Result;
use async_trait::async_trait;
use futures::StreamExt;
use goose::agents::{
    AgentEvent, GoosePlatform, SessionConfig, StateMachineServices, StateMachineServicesConfig,
};
use goose::config::permission::PermissionManager;
use goose::config::GooseMode;
use goose::context_mgmt::rolling::{self, RollingMemorySettings};
use goose::conversation::message::{Message, MessageContent, MessageUsage};
use goose::conversation::Conversation;
use goose::providers::base::{
    stream_from_single_message, MessageStream, Provider, ProviderDef, ProviderMetadata,
};
use goose::session::session_manager::SessionType;
use goose::session::{Session, SessionManager};
use oi_kit_providers::conversation::token_usage::{ProviderUsage, Usage};
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use rmcp::model::Tool;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tempfile::TempDir;

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct CapturedRequest {
    is_memory: bool,
    is_in_band_memory: bool,
    system: String,
    messages: Vec<Message>,
    tools: Vec<Tool>,
}

type ResponseQueue = Arc<Mutex<VecDeque<Result<(Message, ProviderUsage), ProviderError>>>>;

struct MockRollingProvider {
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    memory_responses: ResponseQueue,
    main_responses: ResponseQueue,
    manages_own_context: bool,
    session_manager: Option<Arc<goose::session::SessionManager>>,
    session_id: Option<String>,
    pub main_call_saw_retained: Arc<std::sync::atomic::AtomicBool>,
    default_main_tokens: Arc<Mutex<Option<i64>>>,
    pub block_memory_call: Arc<std::sync::atomic::AtomicBool>,
    pub memory_call_entered: Arc<tokio::sync::Notify>,
    pub memory_call_gate: Arc<tokio::sync::Notify>,
}

impl MockRollingProvider {
    fn new() -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            memory_responses: Arc::new(Mutex::new(VecDeque::new())),
            main_responses: Arc::new(Mutex::new(VecDeque::new())),
            manages_own_context: false,
            session_manager: None,
            session_id: None,
            main_call_saw_retained: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            default_main_tokens: Arc::new(Mutex::new(None)),
            block_memory_call: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            memory_call_entered: Arc::new(tokio::sync::Notify::new()),
            memory_call_gate: Arc::new(tokio::sync::Notify::new()),
        }
    }

    fn with_session_tracker(
        session_manager: Arc<goose::session::SessionManager>,
        session_id: String,
    ) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            memory_responses: Arc::new(Mutex::new(VecDeque::new())),
            main_responses: Arc::new(Mutex::new(VecDeque::new())),
            manages_own_context: false,
            session_manager: Some(session_manager),
            session_id: Some(session_id),
            main_call_saw_retained: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            default_main_tokens: Arc::new(Mutex::new(None)),
            block_memory_call: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            memory_call_entered: Arc::new(tokio::sync::Notify::new()),
            memory_call_gate: Arc::new(tokio::sync::Notify::new()),
        }
    }

    fn set_default_main_tokens(&self, tokens: i64) {
        *self.default_main_tokens.lock().unwrap() = Some(tokens);
    }

    fn queue_memory_response(&self, res: Result<(Message, ProviderUsage), ProviderError>) {
        self.memory_responses.lock().unwrap().push_back(res);
    }

    fn queue_main_response(&self, res: Result<(Message, ProviderUsage), ProviderError>) {
        self.main_responses.lock().unwrap().push_back(res);
    }

    fn captured_requests(&self) -> Vec<CapturedRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn memory_call_count(&self) -> usize {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.is_memory)
            .count()
    }

    fn classify_request(system: &str, messages: &[Message]) -> (bool, bool) {
        let is_standalone = system.contains("## Your memory")
            || messages.iter().any(|m| {
                m.as_concat_text()
                    .contains("Write your memory of the history in the system prompt.")
            });
        let is_in_band = !is_standalone
            && messages
                .iter()
                .any(|m| m.as_concat_text().contains(rolling::IN_BAND_REQUEST_MARKER));
        (is_standalone || is_in_band, is_in_band)
    }

    fn handle_request(
        &self,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let (is_memory, is_in_band_memory) = Self::classify_request(system, messages);

        self.requests.lock().unwrap().push(CapturedRequest {
            is_memory,
            is_in_band_memory,
            system: system.to_string(),
            messages: messages.to_vec(),
            tools: tools.to_vec(),
        });

        if is_memory {
            let mut queue = self.memory_responses.lock().unwrap();
            if let Some(res) = queue.pop_front() {
                return res;
            }
            let msg = Message::assistant().with_text("This is the folded memory.");
            let usage = ProviderUsage::new(
                "mock-model".to_string(),
                Usage::new(Some(1000), Some(200), Some(1200)),
            )
            .with_finish_reasons(vec!["end_turn".to_string()]);
            Ok((msg, usage))
        } else {
            let mut queue = self.main_responses.lock().unwrap();
            if let Some(res) = queue.pop_front() {
                return res;
            }
            let main_tokens = self.default_main_tokens.lock().unwrap().unwrap_or(1500);
            let msg = Message::assistant().with_text("Assistant answer.");
            let usage = ProviderUsage::new(
                "mock-model".to_string(),
                Usage::new(Some(main_tokens), Some(100), Some(main_tokens + 100)),
            )
            .with_finish_reasons(vec!["end_turn".to_string()]);
            Ok((msg, usage))
        }
    }
}

#[async_trait]
impl Provider for MockRollingProvider {
    fn get_name(&self) -> &str {
        "mock-rolling"
    }

    fn manages_own_context(&self) -> bool {
        self.manages_own_context
    }

    async fn complete(
        &self,
        _model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let (is_memory, _) = Self::classify_request(system, messages);
        if is_memory
            && self
                .block_memory_call
                .load(std::sync::atomic::Ordering::SeqCst)
        {
            self.memory_call_entered.notify_waiters();
            self.memory_call_gate.notified().await;
        }
        if !is_memory {
            if let (Some(sm), Some(sid)) = (&self.session_manager, &self.session_id) {
                if let Ok(s) = sm.get_session(sid, false).await {
                    if rolling::is_retained(&s.usage) {
                        self.main_call_saw_retained
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            }
        }
        self.handle_request(system, messages, tools)
    }

    async fn stream(
        &self,
        _model_config: &ModelConfig,
        system: &str,
        messages: &[Message],
        tools: &[Tool],
    ) -> Result<MessageStream, ProviderError> {
        let (is_memory, _) = Self::classify_request(system, messages);
        if is_memory
            && self
                .block_memory_call
                .load(std::sync::atomic::Ordering::SeqCst)
        {
            self.memory_call_entered.notify_waiters();
            self.memory_call_gate.notified().await;
        }
        if !is_memory {
            if let (Some(sm), Some(sid)) = (&self.session_manager, &self.session_id) {
                if let Ok(s) = sm.get_session(sid, false).await {
                    if rolling::is_retained(&s.usage) {
                        self.main_call_saw_retained
                            .store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            }
        }
        let (msg, usage) = self.handle_request(system, messages, tools)?;
        Ok(stream_from_single_message(msg, usage))
    }
}

impl goose::providers::base::ProviderDescriptor for MockRollingProvider {
    fn metadata() -> ProviderMetadata {
        ProviderMetadata {
            name: "mock-rolling".to_string(),
            display_name: "Mock Rolling Provider".to_string(),
            description: "Mock provider for rolling memory tests".to_string(),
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

impl ProviderDef for MockRollingProvider {
    type Provider = Self;

    fn from_env(
        _extensions: Vec<goose::config::ExtensionConfig>,
        _tls_config: Option<goose::providers::api_client::TlsConfig>,
    ) -> futures::future::BoxFuture<'static, anyhow::Result<Self>> {
        Box::pin(async { Ok(Self::new()) })
    }
}

static PROCESS_ROOT: std::sync::LazyLock<TempDir> =
    std::sync::LazyLock::new(|| TempDir::new().unwrap());

/// Process-wide lazies (Config::global, the global SessionManager that
/// telemetry uses, the telemetry switch) keep whatever they see first, so the
/// isolation has to be in place before the first goose call of the binary.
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

/// Sessions live under the test's own temp dir, never the default data dir:
/// a test that opened the default dir once migrated a production sessions DB.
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

async fn open_test_db(temp_dir: &TempDir) -> Result<sqlx::Pool<sqlx::Sqlite>> {
    let db_path = temp_dir
        .path()
        .join("data")
        .join(goose::session::session_manager::SESSIONS_FOLDER)
        .join(goose::session::session_manager::DB_NAME);
    let pool = sqlx::sqlite::SqlitePoolOptions::new()
        .connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(db_path))
        .await?;
    Ok(pool)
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
            temp_dir.path().to_path_buf(),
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

fn build_long_message(role: rmcp::model::Role, text_prefix: &str, repeat_words: usize) -> Message {
    let text = format!("{} {}", text_prefix, "content ".repeat(repeat_words));
    if role == rmcp::model::Role::User {
        Message::user().with_text(text)
    } else {
        Message::assistant().with_text(text)
    }
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_fold_happens_and_next_call_sees_memory_plus_tail() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    // Build 6 messages that exceed a 12000-token budget with a 3000-token tail
    // Messages 0, 1: Turn 1 (will be folded)
    // Messages 2, 3: Turn 2 (will be folded)
    // Messages 4, 5: Turn 3 (tail)
    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "turn 1 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "turn 1 reply", 1500),
        build_long_message(rmcp::model::Role::User, "turn 2 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "turn 2 reply", 1500),
        build_long_message(rmcp::model::Role::User, "turn 3 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "turn 3 reply", 1500),
    ];
    // Attach usage to turn 3 assistant so it serves as an anchor
    messages[5].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-fold-happens",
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

    let provider = Arc::new(MockRollingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let new_user_prompt = Message::user().with_text("Turn 4 new user prompt");
    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services
        .reply(new_user_prompt, session_config, None)
        .await?;
    tokio::pin!(reply_stream);

    let mut inline_notifications = Vec::new();
    while let Some(event_res) = reply_stream.next().await {
        if let Ok(AgentEvent::Message(msg)) = event_res {
            for content in &msg.content {
                if let MessageContent::SystemNotification(note) = content {
                    inline_notifications.push(note.msg.clone());
                }
            }
        }
    }

    assert!(
        inline_notifications
            .iter()
            .any(|n| n.contains("Folding older history into memory")),
        "should emit folding progress notification"
    );
    assert!(
        inline_notifications
            .iter()
            .any(|n| n.contains("Memory updated")),
        "should emit memory updated notification"
    );

    // Verify DB has the memory pair
    let reloaded_session = services
        .session_manager
        .get_session(&session.id, true)
        .await?;
    let conv = reloaded_session.conversation.unwrap();
    let raw_messages = conv.messages();

    let recall_count = raw_messages
        .iter()
        .filter(|m| rolling::fold_part(m) == Some("recall"))
        .count();
    let memory_count = raw_messages
        .iter()
        .filter(|m| rolling::fold_part(m) == Some("memory"))
        .count();
    assert_eq!(recall_count, 1, "DB must have exactly one recall message");
    assert_eq!(memory_count, 1, "DB must have exactly one memory message");

    // Verify the main provider call saw memory + tail
    let captured = provider.captured_requests();
    assert_eq!(provider.memory_call_count(), 1, "memory call was made once");

    let main_call = captured
        .iter()
        .find(|r| !r.is_memory)
        .expect("main provider call must exist");

    let main_msgs = &main_call.messages;
    assert!(
        main_msgs.len() >= 3,
        "main call must see memory pair + tail"
    );
    assert_eq!(
        rolling::fold_part(&main_msgs[0]),
        Some("recall"),
        "first message seen by main call must be recall"
    );
    assert_eq!(
        rolling::fold_part(&main_msgs[1]),
        Some("memory"),
        "second message seen by main call must be memory"
    );
    assert!(
        main_msgs
            .last()
            .unwrap()
            .as_concat_text()
            .starts_with("Turn 4 new user prompt"),
        "last message seen by main call must be the new prompt"
    );

    let pool = open_test_db(&temp_dir).await?;
    let compaction_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM usage_ledger WHERE session_id = ? AND is_compaction = 1",
    )
    .bind(&session.id)
    .fetch_one(&pool)
    .await?;
    assert_eq!(
        compaction_rows, 1,
        "ledger must have exactly one is_compaction row"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_off_by_default_no_memory_call() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 300),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 300),
    ];

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-rolling-off",
        messages,
        Some(Usage::new(Some(3500), Some(200), Some(3700))),
    )
    .await?;

    let provider = Arc::new(MockRollingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let user_msg = Message::user().with_text("Hello off by default");
    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services.reply(user_msg, session_config, None).await?;
    tokio::pin!(reply_stream);
    while reply_stream.next().await.is_some() {}

    assert_eq!(
        provider.memory_call_count(),
        0,
        "rolling off by default must not make memory calls"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::serial(rolling_env)]
async fn rolling_skips_threshold_auto_compaction() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let _guard = env_lock::lock_env([("GOOSE_AUTO_COMPACT_THRESHOLD", Some("0.001"))]);
    let services = isolated_services(&temp_dir);

    let messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 100),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 100),
    ];

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-skip-auto-compact",
        messages,
        Some(Usage::new(Some(500), Some(100), Some(600))),
    )
    .await?;

    // Rolling memory budget is high (100k), so rolling won't fold, but threshold is 0.1%
    let mut s = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    rolling::write_settings(
        &mut s.extension_data,
        Some(RollingMemorySettings {
            budget_tokens: 100_000,
            tail_tokens: 30_000,
        }),
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(s.extension_data)
        .apply()
        .await?;

    let provider = Arc::new(MockRollingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let user_msg = Message::user().with_text("Testing threshold skipped");
    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services.reply(user_msg, session_config, None).await?;
    tokio::pin!(reply_stream);

    let mut had_history_replaced = false;
    let mut had_exceeded_notification = false;
    while let Some(event_res) = reply_stream.next().await {
        match event_res {
            Ok(AgentEvent::HistoryReplaced(_)) => had_history_replaced = true,
            Ok(AgentEvent::Message(m)) => {
                for content in &m.content {
                    if let MessageContent::SystemNotification(note) = content {
                        if note.msg.contains("Exceeded auto-compact") {
                            had_exceeded_notification = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    assert!(
        !had_history_replaced,
        "rolling on must not yield HistoryReplaced"
    );
    assert!(
        !had_exceeded_notification,
        "rolling on must skip threshold auto-compaction"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_failure_proceeds_and_counts() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 12_000),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 12_000),
        build_long_message(rmcp::model::Role::User, "prompt 2", 5_000),
        build_long_message(rmcp::model::Role::Assistant, "reply 2", 5_000),
    ];
    messages[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(52_000),
        output_tokens: Some(500),
        total_tokens: Some(52_500),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-failure-counts",
        messages,
        Some(Usage::new(Some(52_000), Some(500), Some(52_500))),
    )
    .await?;

    // Enable rolling memory: budget 50000, tail 10000
    let mut s = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    rolling::write_settings(
        &mut s.extension_data,
        Some(RollingMemorySettings {
            budget_tokens: 50_000,
            tail_tokens: 10_000,
        }),
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(s.extension_data)
        .apply()
        .await?;

    let provider = Arc::new(MockRollingProvider::new());
    provider.set_default_main_tokens(52_000);
    // Queue two refusals: initial call and retry will both refuse
    provider.queue_memory_response(Err(ProviderError::Refusal {
        details: "refusal attempt 1".to_string(),
        category: None,
    }));
    provider.queue_memory_response(Err(ProviderError::Refusal {
        details: "refusal attempt 2".to_string(),
        category: None,
    }));

    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    // Turn 1: failure 1
    let stream1 = services
        .reply(
            Message::user().with_text("Turn 1 user prompt"),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream1);
    while stream1.next().await.is_some() {}

    let s1 = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    let state1 = rolling::read_state(&s1.extension_data);
    assert_eq!(
        state1.consecutive_failures, 1,
        "consecutive_failures must be 1 after first failure"
    );

    // Turn 2: failure 2
    provider.queue_memory_response(Err(ProviderError::Refusal {
        details: "refusal turn 2 call 1".to_string(),
        category: None,
    }));
    provider.queue_memory_response(Err(ProviderError::Refusal {
        details: "refusal turn 2 call 2".to_string(),
        category: None,
    }));

    let stream2 = services
        .reply(
            Message::user().with_text("Turn 2 user prompt"),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream2);
    while stream2.next().await.is_some() {}

    let s2 = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    let state2 = rolling::read_state(&s2.extension_data);
    assert_eq!(
        state2.consecutive_failures, 2,
        "consecutive_failures must be 2 after second failure"
    );

    // Turn 3: small growth -> back-off kicks in!
    let mem_calls_before = provider.memory_call_count();
    let stream3 = services
        .reply(
            Message::user().with_text("Turn 3 small prompt"),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream3);
    while stream3.next().await.is_some() {}

    let mem_calls_after = provider.memory_call_count();
    assert_eq!(
        mem_calls_after, mem_calls_before,
        "backed off turn must make no memory calls"
    );

    // Turn 4: Large prompt that passes backoff threshold (or hard cap), memory call succeeds
    // Queue success for memory call
    let large_prompt = "large turn 4 ".repeat(5000);
    let stream4 = services
        .reply(
            Message::user().with_text(large_prompt),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream4);
    while stream4.next().await.is_some() {}

    let s4 = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    let state4 = rolling::read_state(&s4.extension_data);
    assert_eq!(
        state4.consecutive_failures, 0,
        "successful fold must reset consecutive_failures to 0"
    );
    assert_eq!(state4.failed_at_estimate, None);

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_metrics_use_retained_form() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 1500),
        build_long_message(rmcp::model::Role::User, "prompt 2", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 2", 1500),
    ];
    messages[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-metrics-retained",
        messages,
        Some(Usage::new(Some(24_000), Some(1000), Some(25_000))),
    )
    .await?;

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

    let initial_accumulated = session.accumulated_usage.total_tokens.unwrap_or(0);

    let provider = Arc::new(MockRollingProvider::with_session_tracker(
        services.session_manager.clone(),
        session.id.clone(),
    ));
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services
        .reply(
            Message::user().with_text("New prompt"),
            session_config,
            None,
        )
        .await?;
    tokio::pin!(reply_stream);
    while reply_stream.next().await.is_some() {}

    let updated_session = services
        .session_manager
        .get_session(&session.id, false)
        .await?;

    assert_eq!(
        provider.memory_call_count(),
        1,
        "a rolling memory fold must have been performed"
    );

    let updated_accumulated = updated_session.accumulated_usage.total_tokens.unwrap_or(0);
    // Memory call total: 1200. Main call total: 1600.
    // Total increase should be at least memory call (1200) + main call (1600) = 2800.
    assert!(
        updated_accumulated >= initial_accumulated + 2800,
        "accumulated tokens must include both memory call and main call: initial={}, updated={}",
        initial_accumulated,
        updated_accumulated
    );

    assert!(
        provider
            .main_call_saw_retained
            .load(std::sync::atomic::Ordering::SeqCst),
        "main call must see retained session usage with NULL cache fields before main call overwrites it"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_cancel_during_memory_call_drops_cleanly() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 1500),
        build_long_message(rmcp::model::Role::User, "prompt 2", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 2", 1500),
    ];
    messages[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-cancel-cleanly",
        messages,
        Some(Usage::new(Some(24_000), Some(1000), Some(25_000))),
    )
    .await?;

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
    // Set initial consecutive_failures to 1
    rolling::write_state(
        &mut s.extension_data,
        &rolling::RollingState {
            ratio: 1.45,
            consecutive_failures: 1,
            failed_at_estimate: Some(25_000),
            ..Default::default()
        },
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(s.extension_data)
        .apply()
        .await?;

    let initial_accumulated = session.accumulated_usage.total_tokens.unwrap_or(0);

    let provider = Arc::new(MockRollingProvider::new());
    provider
        .block_memory_call
        .store(true, std::sync::atomic::Ordering::SeqCst);

    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let cancel_token = tokio_util::sync::CancellationToken::new();

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let entered = provider.memory_call_entered.clone();
    let cancel = cancel_token.clone();
    tokio::spawn(async move {
        entered.notified().await;
        cancel.cancel();
    });

    let reply_stream = services
        .reply(
            Message::user().with_text("Prompt while memory call is cancelled"),
            session_config,
            Some(cancel_token),
        )
        .await?;
    tokio::pin!(reply_stream);

    let mut turn_events = Vec::new();
    while let Some(event_res) = reply_stream.next().await {
        turn_events.push(event_res?);
    }
    assert!(
        !turn_events.is_empty(),
        "turn must complete and yield events"
    );

    let reloaded = services
        .session_manager
        .get_session(&session.id, true)
        .await?;
    let conv = reloaded.conversation.unwrap();

    // 1. Assert no pair rows saved
    let pair_count = conv
        .messages()
        .iter()
        .filter(|m| rolling::fold_part(m).is_some())
        .count();
    assert_eq!(pair_count, 0, "no pair rows saved after cancellation");

    // 2. Assert consecutive_failures unchanged (still 1)
    let state = rolling::read_state(&reloaded.extension_data);
    assert_eq!(
        state.consecutive_failures, 1,
        "consecutive_failures must remain unchanged after cancellation"
    );

    // 3. Assert no usage recorded for memory call (accumulated usage unchanged)
    let accumulated_after = reloaded.accumulated_usage.total_tokens.unwrap_or(0);
    assert_eq!(
        accumulated_after, initial_accumulated,
        "no memory call usage recorded"
    );

    // 4. Assert the cancelled turn's prompt was restored to agent_visible = true
    // and any in-band rolling request was abandoned (hidden from both audiences).
    let cancelled_prompt = conv
        .messages()
        .iter()
        .find(|m| {
            m.as_concat_text()
                .contains("Prompt while memory call is cancelled")
        })
        .expect("cancelled prompt must remain in conversation");
    assert!(
        cancelled_prompt.is_agent_visible() && cancelled_prompt.is_user_visible(),
        "cancelled prompt must be restored to agent_visible and user_visible"
    );
    assert!(
        conv.messages()
            .iter()
            .filter(|m| m.as_concat_text().contains(rolling::IN_BAND_REQUEST_MARKER))
            .all(|m| !m.is_agent_visible() && !m.is_user_visible()),
        "cancelled in-band rolling request must be abandoned"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_decide_skip_yields_no_folding_notice_and_no_memory_call() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    // Budget: 50_000, Tail: 10_000.
    // Pre-cut: 100 words (~150 tokens) -> ratio * new_material < 30_000 MIN_PROGRESS_TOKENS.
    // Tail: 10_000 words (~13_000 tokens).
    // Total tokens: ~55_000 > 50_000 budget, but <= 100_000 (hard cap 2B).
    // Decide will skip with "too little progress".
    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 100),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 100),
        build_long_message(rmcp::model::Role::User, "prompt 2", 5000),
        build_long_message(rmcp::model::Role::Assistant, "reply 2", 5000),
    ];
    messages[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(54_000),
        output_tokens: Some(1000),
        total_tokens: Some(55_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-decide-skip",
        messages,
        Some(Usage::new(Some(54_000), Some(1000), Some(55_000))),
    )
    .await?;

    let mut s = services
        .session_manager
        .get_session(&session.id, false)
        .await?;
    rolling::write_settings(
        &mut s.extension_data,
        Some(RollingMemorySettings {
            budget_tokens: 50_000,
            tail_tokens: 10_000,
        }),
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(s.extension_data)
        .apply()
        .await?;

    let provider = Arc::new(MockRollingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    let reply_stream = services
        .reply(
            Message::user().with_text("New user prompt"),
            session_config,
            None,
        )
        .await?;
    tokio::pin!(reply_stream);

    let mut inline_notifications = Vec::new();
    while let Some(event_res) = reply_stream.next().await {
        if let Ok(AgentEvent::Message(msg)) = event_res {
            for content in &msg.content {
                if let MessageContent::SystemNotification(note) = content {
                    inline_notifications.push(note.msg.clone());
                }
            }
        }
    }

    assert_eq!(
        provider.memory_call_count(),
        0,
        "no memory call when decide skips"
    );
    assert!(
        !inline_notifications
            .iter()
            .any(|n| n.contains("Folding older history into memory")),
        "must not emit folding notice when decide skips"
    );
    assert!(
        !inline_notifications
            .iter()
            .any(|n| n.contains("compacting the conversation")),
        "must not emit progress notice when decide skips"
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_fires_only_once_across_turns() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    // Budget: 12_000, Tail: 3_000.
    // Turn 1 setup: over 24_000 tokens (hard cap triggers fold).
    let mut messages = vec![
        build_long_message(rmcp::model::Role::User, "prompt 1", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 1", 1500),
        build_long_message(rmcp::model::Role::User, "prompt 2", 1500),
        build_long_message(rmcp::model::Role::Assistant, "reply 2", 1500),
    ];
    messages[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-fires-only-once",
        messages,
        Some(Usage::new(Some(24_000), Some(1000), Some(25_000))),
    )
    .await?;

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

    let provider = Arc::new(MockRollingProvider::new());
    // On Turn 1 main call, report realistic post-fold usage (input ~ 4000, with cache fields set so is_retained is false)
    let post_fold_usage = ProviderUsage::new(
        "mock-model".to_string(),
        Usage {
            input_tokens: Some(4000),
            output_tokens: Some(100),
            total_tokens: Some(4100),
            cache_read_input_tokens: Some(3500),
            cache_write_input_tokens: Some(500),
        },
    )
    .with_finish_reasons(vec!["end_turn".to_string()]);
    provider.queue_main_response(Ok((
        Message::assistant().with_text("Turn 1 assistant answer."),
        post_fold_usage,
    )));

    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: None,
    };

    // Turn 1: fold happens!
    let stream1 = services
        .reply(
            Message::user().with_text("Turn 1 user prompt"),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream1);
    while stream1.next().await.is_some() {}

    assert_eq!(
        provider.memory_call_count(),
        1,
        "turn 1 must trigger exactly one memory call"
    );

    // Turn 2: small user prompt. Context is well under budget (total ~ 4100 < 12_000).
    let stream2 = services
        .reply(
            Message::user().with_text("Turn 2 small prompt"),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(stream2);
    while stream2.next().await.is_some() {}

    // Assert exactly one memory call in total (turn 2 did not fold!)
    assert_eq!(
        provider.memory_call_count(),
        1,
        "turn 2 must not trigger a second memory call"
    );

    // Assert exactly one is_compaction row in usage_ledger
    let pool = open_test_db(&temp_dir).await?;
    let compaction_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM usage_ledger WHERE session_id = ? AND is_compaction = 1",
    )
    .bind(&session.id)
    .fetch_one(&pool)
    .await?;
    assert_eq!(
        compaction_rows, 1,
        "must have exactly one is_compaction row in ledger across both turns"
    );

    Ok(())
}

fn strip_cache_control(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(m) => serde_json::Value::Object(
            m.iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, val)| (k.clone(), strip_cache_control(val)))
                .collect(),
        ),
        serde_json::Value::Array(a) => {
            serde_json::Value::Array(a.iter().map(strip_cache_control).collect())
        }
        other => other.clone(),
    }
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_in_band_preserves_anthropic_cache_prefix_turn_context_and_max_turns() -> Result<()>
{
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let messages = vec![
        build_long_message(rmcp::model::Role::User, "turn 1 prompt alpha", 1500),
        build_long_message(rmcp::model::Role::Assistant, "turn 1 reply alpha", 1500),
        build_long_message(rmcp::model::Role::User, "turn 2 prompt beta", 1500),
        build_long_message(rmcp::model::Role::Assistant, "turn 2 reply beta", 1500),
    ];

    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-inband-prefix",
        messages,
        Some(Usage::new(Some(8_000), Some(500), Some(8_500))),
    )
    .await?;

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

    let provider = Arc::new(MockRollingProvider::new());
    // Turn 3 stays under budget on entry, then pushes usage over budget with signed thinking.
    let turn3_reply = Message::assistant()
        .with_thinking("reasoning before answering turn 3", "sig_turn3")
        .with_text(format!("turn 3 reply gamma {}", "content ".repeat(1500)));
    let turn3_usage = ProviderUsage::new(
        "claude-opus-5-5".to_string(),
        Usage::new(Some(24_000), Some(1_000), Some(25_000))
            .with_cache_tokens(Some(20_000), Some(4_000)),
    )
    .with_finish_reasons(vec!["end_turn".to_string()]);
    provider.queue_main_response(Ok((turn3_reply, turn3_usage)));

    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("claude-opus-5-5"),
            &session.id,
        )
        .await?;

    let session_config = SessionConfig {
        id: session.id.clone(),
        schedule_id: None,
        max_turns: Some(1),
    };

    // Turn 3: normal call (Call 0) that warms the prefix and pushes usage past budget.
    let s3 = services
        .reply(
            build_long_message(rmcp::model::Role::User, "turn 3 prompt gamma", 1500),
            session_config.clone(),
            None,
        )
        .await?;
    tokio::pin!(s3);
    while let Some(ev) = s3.next().await {
        ev?;
    }

    // Turn 4: triggers in-band rolling fold (Call 1) and main reply (Call 2) within max_turns=1.
    let s4 = services
        .reply(
            Message::user().with_text("Turn 4 prompt delta"),
            session_config,
            None,
        )
        .await?;
    tokio::pin!(s4);
    while let Some(ev) = s4.next().await {
        ev?;
    }

    let calls = provider.captured_requests();
    assert_eq!(calls.len(), 3, "expected Turn 3 + in-band fold + Turn 4");
    assert!(!calls[0].is_memory);
    assert!(calls[1].is_in_band_memory, "fold must run in-band");
    assert!(!calls[2].is_memory);

    // Wire-format Anthropic prefix invariance between Call 0 and Call 1.
    let mc = ModelConfig::new("claude-opus-5-5");
    let req0 = oi_kit_providers::formats::anthropic::create_request(
        "anthropic",
        &mc,
        &calls[0].system,
        &calls[0].messages,
        &calls[0].tools,
        oi_kit_providers::formats::anthropic::AnthropicFormatOptions::default(),
    )?;
    let req1 = oi_kit_providers::formats::anthropic::create_request(
        "anthropic",
        &mc,
        &calls[1].system,
        &calls[1].messages,
        &calls[1].tools,
        oi_kit_providers::formats::anthropic::AnthropicFormatOptions::default(),
    )?;
    let c0 = strip_cache_control(&req0);
    let c1 = strip_cache_control(&req1);
    assert_eq!(c0["tools"], c1["tools"], "Anthropic tools must match");
    assert_eq!(c0["system"], c1["system"], "Anthropic system must match");
    let m0 = c0["messages"].as_array().unwrap();
    let m1 = c1["messages"].as_array().unwrap();
    assert!(m1.len() > m0.len(), "fold request appends after Turn 3");
    for (idx, msg) in m0.iter().enumerate() {
        assert_eq!(
            msg, &m1[idx],
            "Anthropic prefix message {idx} must match verbatim"
        );
    }

    // Post-fold Call 2 must keep its <turn-context> alongside the reissued prompt.
    let last_call2_text = calls[2].messages.last().unwrap().as_concat_text();
    assert!(
        last_call2_text.contains("Turn 4 prompt delta"),
        "post-fold main call must carry Turn 4 prompt"
    );
    assert!(
        last_call2_text.contains("<turn-context>"),
        "post-fold main call must preserve <turn-context>"
    );

    // Verify usage_ledger: 1 compaction row, 2 non-compaction rows.
    let pool = open_test_db(&temp_dir).await?;
    let compaction_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM usage_ledger WHERE session_id = ? AND is_compaction = 1",
    )
    .bind(&session.id)
    .fetch_one(&pool)
    .await?;
    let normal_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM usage_ledger WHERE session_id = ? AND is_compaction = 0 AND COALESCE(cost_source, '') != 'carried_forward'",
    )
    .bind(&session.id)
    .fetch_one(&pool)
    .await?;
    assert_eq!(compaction_rows, 1);
    assert_eq!(normal_rows, 2);

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_in_band_cold_prefix_guard_and_observed_1h_ttl() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);
    let now = chrono::Utc::now().timestamp();

    // Case 1: 10 minutes idle with default 5m TTL -> standalone (cold guard trips).
    let mut cold_msgs = vec![
        build_long_message(rmcp::model::Role::User, "cold turn 1 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "cold turn 1 reply", 1500),
        build_long_message(rmcp::model::Role::User, "cold turn 2 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "cold turn 2 reply", 1500),
    ];
    for m in &mut cold_msgs {
        m.created = now - 600;
    }
    cold_msgs[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1_000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));
    let s_cold = setup_test_session(
        &services,
        &temp_dir,
        "test-cold-guard",
        cold_msgs,
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext = s_cold.extension_data.clone();
    rolling::write_settings(
        &mut ext,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&s_cold.id)
        .extension_data(ext)
        .apply()
        .await?;
    let p_cold = Arc::new(MockRollingProvider::new());
    services
        .update_provider(p_cold.clone(), ModelConfig::new("mock-model"), &s_cold.id)
        .await?;
    let stream = services
        .reply(
            Message::user().with_text("Cold wake"),
            SessionConfig {
                id: s_cold.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(stream);
    while stream.next().await.is_some() {}
    let mem_call = p_cold
        .captured_requests()
        .into_iter()
        .find(|r| r.is_memory)
        .expect("fold call");
    assert!(
        !mem_call.is_in_band_memory,
        "10m idle on 5m TTL must fall back to standalone"
    );

    // Case 2: 10 minutes idle with observed 1h TTL -> in-band!
    let mut warm_1h_msgs = vec![
        build_long_message(rmcp::model::Role::User, "warm1h turn 1 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "warm1h turn 1 reply", 1500),
        build_long_message(rmcp::model::Role::User, "warm1h turn 2 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "warm1h turn 2 reply", 1500),
    ];
    for m in &mut warm_1h_msgs {
        m.created = now - 600;
    }
    warm_1h_msgs[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1_000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));
    let s_1h = setup_test_session(
        &services,
        &temp_dir,
        "test-1h-guard",
        warm_1h_msgs,
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext = s_1h.extension_data.clone();
    rolling::write_settings(
        &mut ext,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    rolling::write_state(
        &mut ext,
        &rolling::RollingState {
            last_cache_ttl_secs: Some(3600),
            last_cache_ttl_key: Some(rolling::cache_ttl_observation_key(
                "mock-rolling",
                &ModelConfig::new("mock-model"),
            )),
            ..Default::default()
        },
    );
    services
        .session_manager
        .update(&s_1h.id)
        .extension_data(ext)
        .apply()
        .await?;
    let p_1h = Arc::new(MockRollingProvider::new());
    services
        .update_provider(p_1h.clone(), ModelConfig::new("mock-model"), &s_1h.id)
        .await?;
    let stream = services
        .reply(
            Message::user().with_text("Warm 1h wake"),
            SessionConfig {
                id: s_1h.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(stream);
    while stream.next().await.is_some() {}
    let mem_call = p_1h
        .captured_requests()
        .into_iter()
        .find(|r| r.is_memory)
        .expect("fold call");
    assert!(
        mem_call.is_in_band_memory,
        "10m idle on observed 1h TTL must run in-band"
    );

    // Case 3: normal call reporting cache_creation.ephemeral_1h_input_tokens updates state.
    let mut usage_1h = ProviderUsage::new(
        "mock-model".to_string(),
        Usage::new(Some(4_000), Some(100), Some(4_100)).with_cache_tokens(Some(3_000), Some(1_000)),
    )
    .with_finish_reasons(vec!["end_turn".to_string()]);
    let mut additional = serde_json::Map::new();
    additional.insert(
        "cache_creation".to_string(),
        serde_json::json!({"ephemeral_1h_input_tokens": 1000}),
    );
    usage_1h.additional_data = Some(additional);
    p_cold.queue_main_response(Ok((
        Message::assistant().with_text("observed 1h reply"),
        usage_1h,
    )));
    let stream = services
        .reply(
            Message::user().with_text("Trigger 1h observation"),
            SessionConfig {
                id: s_cold.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(stream);
    while stream.next().await.is_some() {}
    let reloaded = services
        .session_manager
        .get_session(&s_cold.id, false)
        .await?;
    assert_eq!(
        rolling::read_state(&reloaded.extension_data).last_cache_ttl_secs,
        Some(3600)
    );

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_in_band_fallbacks_on_overflow_empty_tool_call_and_output_limit() -> Result<()> {
    type FallbackCase = (
        &'static str,
        Result<(Message, ProviderUsage), ProviderError>,
    );
    let cases: Vec<FallbackCase> = vec![
        (
            "overflow",
            Err(ProviderError::ContextLengthExceeded("too long".to_string())),
        ),
        (
            "empty",
            Ok((
                Message::assistant().with_text("   "),
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(1000), Some(10), Some(1010)),
                ),
            )),
        ),
        (
            "tool-call",
            Ok((
                Message::assistant().with_tool_request(
                    "rogue_1",
                    Ok(rmcp::model::CallToolRequestParams::new("shell")),
                ),
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(1000), Some(50), Some(1050)),
                ),
            )),
        ),
        (
            "output-limit",
            Ok((
                {
                    let mut m = Message::assistant().with_text("truncated memory...");
                    m.metadata.output_token_limit_reached = true;
                    m
                },
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(1000), Some(16_000), Some(17_000)),
                ),
            )),
        ),
        (
            "oversized",
            Ok((
                Message::assistant().with_text("word ".repeat(20_000)),
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(1000), Some(20_000), Some(21_000)),
                ),
            )),
        ),
        (
            "abnormal-finish",
            Ok((
                {
                    let mut m = Message::assistant().with_text("partial abnormal");
                    m.metadata.set_operation_note(
                        oi_kit_agent::empty_response::RESPONSE_RECOVERY_OPERATION,
                        oi_kit_agent::empty_response::ABNORMAL_FINISH_REASON_NOTE,
                        serde_json::json!("MALFORMED_FUNCTION_CALL"),
                    );
                    m
                },
                ProviderUsage::new(
                    "mock-model".to_string(),
                    Usage::new(Some(1000), Some(20), Some(1020)),
                ),
            )),
        ),
    ];

    for (label, first_mem_response) in cases {
        let temp_dir = TempDir::new()?;
        let services = isolated_services(&temp_dir);
        let mut messages = vec![
            build_long_message(rmcp::model::Role::User, "fallback turn 1 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "fallback turn 1 reply", 1500),
            build_long_message(rmcp::model::Role::User, "fallback turn 2 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "fallback turn 2 reply", 1500),
        ];
        messages[3].metadata.usage = Some(Box::new(MessageUsage {
            input_tokens: Some(24_000),
            output_tokens: Some(1_000),
            total_tokens: Some(25_000),
            ..Default::default()
        }));
        let session = setup_test_session(
            &services,
            &temp_dir,
            &format!("test-fallback-{label}"),
            messages,
            Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
        )
        .await?;
        let mut ext = session.extension_data.clone();
        rolling::write_settings(
            &mut ext,
            Some(RollingMemorySettings {
                budget_tokens: 12_000,
                tail_tokens: 3_000,
            }),
        );
        services
            .session_manager
            .update(&session.id)
            .extension_data(ext)
            .apply()
            .await?;

        let provider = Arc::new(MockRollingProvider::new());
        provider.queue_memory_response(first_mem_response);
        services
            .update_provider(
                provider.clone(),
                ModelConfig::new("mock-model"),
                &session.id,
            )
            .await?;

        let stream = services
            .reply(
                Message::user().with_text("Turn 3 after fallback"),
                SessionConfig {
                    id: session.id.clone(),
                    schedule_id: None,
                    max_turns: None,
                },
                None,
            )
            .await?;
        tokio::pin!(stream);
        while let Some(ev) = stream.next().await {
            ev?;
        }

        let calls = provider.captured_requests();
        assert_eq!(
            calls.len(),
            3,
            "case {label}: expected in-band + standalone fallback + main call"
        );
        assert!(
            calls[0].is_in_band_memory,
            "case {label}: first call in-band"
        );
        assert!(
            calls[1].is_memory && !calls[1].is_in_band_memory,
            "case {label}: second call standalone fallback"
        );
        assert!(!calls[2].is_memory, "case {label}: third call main turn");
        assert_eq!(
            rolling::fold_part(&calls[2].messages[0]),
            Some("recall"),
            "case {label}: main call sees folded recall"
        );
        assert!(
            calls[2]
                .messages
                .last()
                .unwrap()
                .as_concat_text()
                .contains("<turn-context>"),
            "case {label}: main call preserves <turn-context>"
        );
    }

    Ok(())
}

#[tokio::test]
#[serial_test::serial(rolling_env)]
async fn rolling_in_band_env_opt_out_and_fatal_error_skip_runs_main_turn() -> Result<()> {
    // Part 1: GOOSE_STANDALONE_COMPACTION=true forces standalone directly.
    {
        let temp_dir = TempDir::new()?;
        let _guard = env_lock::lock_env([("GOOSE_STANDALONE_COMPACTION", Some("true"))]);
        let services = isolated_services(&temp_dir);
        let mut messages = vec![
            build_long_message(rmcp::model::Role::User, "optout turn 1 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "optout turn 1 reply", 1500),
            build_long_message(rmcp::model::Role::User, "optout turn 2 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "optout turn 2 reply", 1500),
        ];
        messages[3].metadata.usage = Some(Box::new(MessageUsage {
            input_tokens: Some(24_000),
            output_tokens: Some(1_000),
            total_tokens: Some(25_000),
            ..Default::default()
        }));
        let session = setup_test_session(
            &services,
            &temp_dir,
            "test-env-optout",
            messages,
            Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
        )
        .await?;
        let mut ext = session.extension_data.clone();
        rolling::write_settings(
            &mut ext,
            Some(RollingMemorySettings {
                budget_tokens: 12_000,
                tail_tokens: 3_000,
            }),
        );
        services
            .session_manager
            .update(&session.id)
            .extension_data(ext)
            .apply()
            .await?;
        let provider = Arc::new(MockRollingProvider::new());
        services
            .update_provider(
                provider.clone(),
                ModelConfig::new("mock-model"),
                &session.id,
            )
            .await?;
        let stream = services
            .reply(
                Message::user().with_text("Opt-out turn"),
                SessionConfig {
                    id: session.id.clone(),
                    schedule_id: None,
                    max_turns: None,
                },
                None,
            )
            .await?;
        tokio::pin!(stream);
        while stream.next().await.is_some() {}
        let mem = provider
            .captured_requests()
            .into_iter()
            .find(|r| r.is_memory)
            .expect("memory call");
        assert!(
            !mem.is_in_band_memory,
            "GOOSE_STANDALONE_COMPACTION=true must bypass in-band"
        );
    }

    // Part 2: Non-overflow, non-refusal error skips fold cleanly without double-calling standalone.
    {
        let temp_dir = TempDir::new()?;
        let services = isolated_services(&temp_dir);
        let mut messages = vec![
            build_long_message(rmcp::model::Role::User, "fatal turn 1 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "fatal turn 1 reply", 1500),
            build_long_message(rmcp::model::Role::User, "fatal turn 2 prompt", 1500),
            build_long_message(rmcp::model::Role::Assistant, "fatal turn 2 reply", 1500),
        ];
        messages[3].metadata.usage = Some(Box::new(MessageUsage {
            input_tokens: Some(24_000),
            output_tokens: Some(1_000),
            total_tokens: Some(25_000),
            ..Default::default()
        }));
        let session = setup_test_session(
            &services,
            &temp_dir,
            "test-fatal-skip",
            messages,
            Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
        )
        .await?;
        let mut ext = session.extension_data.clone();
        rolling::write_settings(
            &mut ext,
            Some(RollingMemorySettings {
                budget_tokens: 12_000,
                tail_tokens: 3_000,
            }),
        );
        services
            .session_manager
            .update(&session.id)
            .extension_data(ext)
            .apply()
            .await?;
        let provider = Arc::new(MockRollingProvider::new());
        provider.queue_memory_response(Err(ProviderError::ExecutionError(
            "transient upstream 500".to_string(),
        )));
        services
            .update_provider(
                provider.clone(),
                ModelConfig::new("mock-model"),
                &session.id,
            )
            .await?;

        let stream = services
            .reply(
                Message::user().with_text("Main turn after skipped fold"),
                SessionConfig {
                    id: session.id.clone(),
                    schedule_id: None,
                    max_turns: None,
                },
                None,
            )
            .await?;
        tokio::pin!(stream);
        while let Some(ev) = stream.next().await {
            ev?;
        }

        let calls = provider.captured_requests();
        assert_eq!(
            calls.len(),
            2,
            "only in-band attempt + main turn (no standalone retry)"
        );
        assert!(calls[0].is_in_band_memory);
        assert!(!calls[1].is_memory);
        let main_last = calls[1].messages.last().unwrap().as_concat_text();
        assert!(main_last.contains("Main turn after skipped fold"));
        assert!(main_last.contains("<turn-context>"));

        let reloaded = services
            .session_manager
            .get_session(&session.id, false)
            .await?;
        assert_eq!(
            rolling::read_state(&reloaded.extension_data).consecutive_failures,
            1
        );
    }

    Ok(())
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_in_band_stale_request_cleanup_and_second_fold_cuts_at_reissued_prompt(
) -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let mut hidden_orig = Message::user()
        .with_id("orig_k1")
        .with_text("earlier interrupted prompt");
    hidden_orig.metadata.agent_visible = false;
    let mut stale_req = Message::user()
        .with_id("stale_req_1")
        .with_text(rolling::IN_BAND_REQUEST_MARKER)
        .with_metadata(goose::conversation::message::MessageMetadata::agent_only());
    stale_req.metadata.hide_response = true;
    stale_req.metadata.set_operation_note(
        rolling::OPERATION_KEY,
        "request",
        serde_json::json!({
            "kickoffId": "orig_k1",
            "cutMessageId": "u1",
            "est": 25000,
            "state": { "ratio": 1.45, "consecutiveFailures": 0, "failedAtEstimate": null },
            "hiddenIds": ["orig_k1"],
            "hiddenGenuineIds": ["orig_k1"]
        }),
    );

    let messages = vec![
        Message::user().with_id("u1").with_text("turn 0 prompt"),
        Message::assistant().with_id("a1").with_text("turn 0 reply"),
        hidden_orig,
        stale_req,
    ];
    let session = setup_test_session(
        &services,
        &temp_dir,
        "test-stale-cleanup",
        messages,
        Some(Usage::new(Some(500), Some(100), Some(600))),
    )
    .await?;
    let mut ext = session.extension_data.clone();
    rolling::write_settings(
        &mut ext,
        Some(RollingMemorySettings {
            budget_tokens: 100_000,
            tail_tokens: 30_000,
        }),
    );
    services
        .session_manager
        .update(&session.id)
        .extension_data(ext)
        .apply()
        .await?;

    let provider = Arc::new(MockRollingProvider::new());
    services
        .update_provider(
            provider.clone(),
            ModelConfig::new("mock-model"),
            &session.id,
        )
        .await?;

    let stream = services
        .reply(
            Message::user().with_text("Fresh turn after crash"),
            SessionConfig {
                id: session.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(stream);
    while let Some(ev) = stream.next().await {
        ev?;
    }

    let calls = provider.captured_requests();
    assert_eq!(calls.len(), 1);
    assert!(!calls[0].is_memory);
    let visible_texts: Vec<String> = calls[0]
        .messages
        .iter()
        .map(Message::as_concat_text)
        .collect();
    assert!(
        visible_texts
            .iter()
            .any(|t| t.contains("earlier interrupted prompt")),
        "stale cleanup must restore hidden prompt"
    );
    assert!(
        !visible_texts
            .iter()
            .any(|t| t.contains(rolling::IN_BAND_REQUEST_MARKER)),
        "stale cleanup must abandon stale request"
    );

    // Part 2: two consecutive in-band folds where the 2nd fold cuts right at the 1st fold's reissued prompt.
    let mut s2_msgs = vec![
        build_long_message(rmcp::model::Role::User, "cycle1 turn 1 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "cycle1 turn 1 reply", 1500),
        build_long_message(rmcp::model::Role::User, "cycle1 turn 2 prompt", 1500),
        build_long_message(rmcp::model::Role::Assistant, "cycle1 turn 2 reply", 1500),
    ];
    s2_msgs[3].metadata.usage = Some(Box::new(MessageUsage {
        input_tokens: Some(24_000),
        output_tokens: Some(1_000),
        total_tokens: Some(25_000),
        ..Default::default()
    }));
    let s2 = setup_test_session(
        &services,
        &temp_dir,
        "test-second-fold-reissued",
        s2_msgs,
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext2 = s2.extension_data.clone();
    rolling::write_settings(
        &mut ext2,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&s2.id)
        .extension_data(ext2)
        .apply()
        .await?;
    let p2 = Arc::new(MockRollingProvider::new());
    // Fold 1 main reply pushes usage over budget again so the next turn triggers Fold 2.
    let big_reply = build_long_message(rmcp::model::Role::Assistant, "cycle1 fold1 reply", 2500);
    let big_usage = ProviderUsage::new(
        "mock-model".to_string(),
        Usage::new(Some(24_000), Some(1_000), Some(25_000))
            .with_cache_tokens(Some(20_000), Some(4_000)),
    )
    .with_finish_reasons(vec!["end_turn".to_string()]);
    p2.queue_main_response(Ok((big_reply, big_usage)));
    services
        .update_provider(p2.clone(), ModelConfig::new("mock-model"), &s2.id)
        .await?;

    let cfg2 = SessionConfig {
        id: s2.id.clone(),
        schedule_id: None,
        max_turns: None,
    };
    // Turn A: triggers Fold 1 (keeps [u2, a2, reissued_TurnA]; reissues Turn A with reissued_prompt=true).
    let st_a = services
        .reply(
            build_long_message(rmcp::model::Role::User, "cycle1 fold1 anchor prompt", 800),
            cfg2.clone(),
            None,
        )
        .await?;
    tokio::pin!(st_a);
    while let Some(ev) = st_a.next().await {
        ev?;
    }

    // Turn B: triggers Fold 2; must run in-band, fold [u2, a2], and cut at Turn A's reissued prompt!
    let st_b = services
        .reply(Message::user().with_text("cycle2 new prompt"), cfg2, None)
        .await?;
    tokio::pin!(st_b);
    while let Some(ev) = st_b.next().await {
        ev?;
    }

    let calls2 = p2.captured_requests();
    assert_eq!(calls2.len(), 4, "Fold1 + TurnA + Fold2 + TurnB");
    assert!(calls2[0].is_in_band_memory, "Fold 1 must be in-band");
    assert!(calls2[2].is_in_band_memory, "Fold 2 must be in-band");
    assert!(
        calls2[3]
            .messages
            .iter()
            .any(|m| m.as_concat_text().starts_with("cycle1 fold1 anchor prompt")),
        "Fold 2 must retain Fold 1's reissued prompt in the verbatim tail"
    );
    assert!(
        !calls2[3]
            .messages
            .iter()
            .any(|m| m.as_concat_text().starts_with("cycle1 turn 2 prompt")),
        "Fold 2 must fold turn 2 that preceded the reissued prompt"
    );

    Ok(())
}

fn compacting_markers(events: &[AgentEvent]) -> Vec<bool> {
    let mut markers = Vec::new();
    for event in events {
        if let AgentEvent::Message(msg) = event {
            for content in &msg.content {
                if let MessageContent::SystemNotification(note) = content {
                    if let Some(val) = note
                        .data
                        .as_ref()
                        .and_then(|d| d.get("compacting"))
                        .and_then(serde_json::Value::as_bool)
                    {
                        markers.push(val);
                    }
                }
            }
        }
    }
    markers
}

#[tokio::test]
#[serial_test::parallel(rolling_env)]
async fn rolling_compacting_notifications_paired_on_success_error_cancel_and_skip() -> Result<()> {
    let temp_dir = TempDir::new()?;
    let services = isolated_services(&temp_dir);

    let make_over_budget_messages = || {
        let mut msgs = vec![
            build_long_message(rmcp::model::Role::User, "p1", 1500),
            build_long_message(rmcp::model::Role::Assistant, "r1", 1500),
            build_long_message(rmcp::model::Role::User, "p2", 1500),
            build_long_message(rmcp::model::Role::Assistant, "r2", 1500),
        ];
        msgs[3].metadata.usage = Some(Box::new(MessageUsage {
            input_tokens: Some(24_000),
            output_tokens: Some(1_000),
            total_tokens: Some(25_000),
            ..Default::default()
        }));
        msgs
    };

    // 1. In-band fold success emits [true, false].
    let s1 = setup_test_session(
        &services,
        &temp_dir,
        "compacting-inband-ok",
        make_over_budget_messages(),
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext1 = s1.extension_data.clone();
    rolling::write_settings(
        &mut ext1,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&s1.id)
        .extension_data(ext1)
        .apply()
        .await?;
    let p1 = Arc::new(MockRollingProvider::new());
    services
        .update_provider(p1.clone(), ModelConfig::new("mock-model"), &s1.id)
        .await?;
    let mut ev1 = Vec::new();
    let st1 = services
        .reply(
            Message::user().with_text("trigger inband ok"),
            SessionConfig {
                id: s1.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(st1);
    while let Some(ev) = st1.next().await {
        ev1.push(ev?);
    }
    assert!(p1.captured_requests()[0].is_in_band_memory);
    assert_eq!(compacting_markers(&ev1), vec![true, false]);

    // 2. Follow-up turn under budget emits no compacting markers.
    let mut ev1_next = Vec::new();
    let st1_next = services
        .reply(
            Message::user().with_text("under budget now"),
            SessionConfig {
                id: s1.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(st1_next);
    while let Some(ev) = st1_next.next().await {
        ev1_next.push(ev?);
    }
    assert!(compacting_markers(&ev1_next).is_empty());

    // 3. Fold failure/skip emits [true, false].
    let s2 = setup_test_session(
        &services,
        &temp_dir,
        "compacting-error",
        make_over_budget_messages(),
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext2 = s2.extension_data.clone();
    rolling::write_settings(
        &mut ext2,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&s2.id)
        .extension_data(ext2)
        .apply()
        .await?;
    let p2 = Arc::new(MockRollingProvider::new());
    p2.queue_memory_response(Err(ProviderError::RequestFailed(
        "synthetic fold failure".to_string(),
    )));
    services
        .update_provider(p2.clone(), ModelConfig::new("mock-model"), &s2.id)
        .await?;
    let mut ev2 = Vec::new();
    let st2 = services
        .reply(
            Message::user().with_text("trigger fold error"),
            SessionConfig {
                id: s2.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            None,
        )
        .await?;
    tokio::pin!(st2);
    while let Some(ev) = st2.next().await {
        ev2.push(ev?);
    }
    assert_eq!(compacting_markers(&ev2), vec![true, false]);

    // 4. Cancel during in-band fold emits [true, false].
    let s3 = setup_test_session(
        &services,
        &temp_dir,
        "compacting-cancel",
        make_over_budget_messages(),
        Some(Usage::new(Some(24_000), Some(1_000), Some(25_000))),
    )
    .await?;
    let mut ext3 = s3.extension_data.clone();
    rolling::write_settings(
        &mut ext3,
        Some(RollingMemorySettings {
            budget_tokens: 12_000,
            tail_tokens: 3_000,
        }),
    );
    services
        .session_manager
        .update(&s3.id)
        .extension_data(ext3)
        .apply()
        .await?;
    let p3 = Arc::new(MockRollingProvider::new());
    p3.block_memory_call
        .store(true, std::sync::atomic::Ordering::SeqCst);
    services
        .update_provider(p3.clone(), ModelConfig::new("mock-model"), &s3.id)
        .await?;
    let cancel = tokio_util::sync::CancellationToken::new();
    let st3 = services
        .reply(
            Message::user().with_text("trigger cancel"),
            SessionConfig {
                id: s3.id.clone(),
                schedule_id: None,
                max_turns: None,
            },
            Some(cancel.clone()),
        )
        .await?;
    tokio::pin!(st3);
    let mut ev3 = Vec::new();
    let cancel_clone = cancel.clone();
    let notifier = p3.memory_call_entered.clone();
    let cancel_task = tokio::spawn(async move {
        notifier.notified().await;
        cancel_clone.cancel();
    });
    while let Some(ev) = st3.next().await {
        ev3.push(ev?);
    }
    cancel_task.await?;
    assert_eq!(compacting_markers(&ev3), vec![true, false]);

    Ok(())
}

// Added by Jonathan Mohrbacher, 2026: clamp oversized single message parts before inference or compaction.

use std::borrow::Cow;
use std::collections::HashSet;

use anyhow::Result;
use async_trait::async_trait;
use rmcp::model::{ContentBlock, Role};

use crate::agents::state_machine::{
    applied, not_applicable, Emitter, GooseEffect, Operation, OperationResult,
};
use crate::context_mgmt::rolling;
use crate::conversation::message::{Message, MessageContent};
use crate::conversation::Conversation;
use crate::session::Session;

use super::{ops_rolling_memory, ops_self_compact};

pub const CHARS_PER_TOKEN: usize = 4;
pub const MIN_MAX_TOKENS: usize = 4_000;
pub const MAX_MAX_TOKENS: usize = 100_000;
pub const OVERSIZED_MAX_TOKENS_ENV: &str = "GOOSE_OVERSIZED_MESSAGE_MAX_TOKENS";

/// Calculate the maximum characters allowed for a single message part.
pub fn compute_max_chars(context_limit: usize) -> Option<usize> {
    compute_max_chars_from_env(
        context_limit,
        std::env::var(OVERSIZED_MAX_TOKENS_ENV).ok().as_deref(),
    )
}

/// Calculate the maximum characters allowed using an explicit environment value or fallback.
pub fn compute_max_chars_from_env(context_limit: usize, env_val: Option<&str>) -> Option<usize> {
    const MIN_ENV_TOKENS: usize = 256;

    let tokens = match env_val {
        Some("0") => return None,
        Some(val) => match val.trim().parse::<usize>() {
            Ok(0) => return None,
            Ok(n) => n.max(MIN_ENV_TOKENS),
            Err(err) => {
                tracing::warn!(
                    "Invalid {} value {:?}: {}; falling back to default",
                    OVERSIZED_MAX_TOKENS_ENV,
                    val,
                    err
                );
                (context_limit / 4).clamp(MIN_MAX_TOKENS, MAX_MAX_TOKENS)
            }
        },
        None => (context_limit / 4).clamp(MIN_MAX_TOKENS, MAX_MAX_TOKENS),
    };
    Some(tokens * CHARS_PER_TOKEN)
}

/// Clamp an oversized text string preserving head and tail around an informational marker.
/// Guarantees that the returned string has `.chars().count() <= max_chars`.
/// Strictly idempotent: calling `clamp_text` on an already-clamped string returns `None`.
pub fn clamp_text(text: &str, max_chars: usize) -> Option<String> {
    if text.len() <= max_chars {
        return None;
    }

    let orig_chars = text.chars().count();
    if orig_chars <= max_chars {
        return None;
    }

    let mut omitted = orig_chars.saturating_sub(max_chars);
    let mut marker = String::new();

    for _ in 0..3 {
        let omitted_tokens = omitted / CHARS_PER_TOKEN;
        marker = format!(
            "\n\n[... clamped {omitted} chars (~{omitted_tokens} tokens) from oversized message part (original: {orig_chars} chars, limit: {max_chars} chars) ...]\n\n"
        );
        let marker_len = marker.chars().count();
        if marker_len >= max_chars {
            let clamped: String = marker.chars().take(max_chars).collect();
            return Some(clamped);
        }
        let budget = max_chars - marker_len;
        let head_chars = budget / 2;
        let tail_chars = budget - head_chars;
        let new_omitted = orig_chars - (head_chars + tail_chars);
        if new_omitted == omitted {
            break;
        }
        omitted = new_omitted;
    }

    let marker_len = marker.chars().count();
    let (head_chars, tail_chars) = if marker_len >= max_chars {
        (0, 0)
    } else {
        let budget = max_chars - marker_len;
        (budget / 2, budget - budget / 2)
    };

    let final_omitted = orig_chars - (head_chars + tail_chars);
    let omitted_tokens = final_omitted / CHARS_PER_TOKEN;
    marker = format!(
        "\n\n[... clamped {final_omitted} chars (~{omitted_tokens} tokens) from oversized message part (original: {orig_chars} chars, limit: {max_chars} chars) ...]\n\n"
    );
    let marker_len = marker.chars().count();
    let (head_chars, tail_chars) = if marker_len >= max_chars {
        (0, 0)
    } else {
        let budget = max_chars - marker_len;
        (budget / 2, budget - budget / 2)
    };

    let head: String = text.chars().take(head_chars).collect();
    let tail: String = text.chars().skip(orig_chars - tail_chars).collect();

    let mut result = format!("{head}{marker}{tail}");
    if result.chars().count() > max_chars {
        result = result.chars().take(max_chars).collect();
    }
    Some(result)
}

/// Recursively clamp any JSON string values exceeding `max_chars`.
fn clamp_json_strings(val: &mut serde_json::Value, max_chars: usize) -> usize {
    let mut modified = 0;
    match val {
        serde_json::Value::String(s) => {
            if let Some(clamped) = clamp_text(s, max_chars) {
                *s = clamped;
                modified += 1;
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                modified += clamp_json_strings(item, max_chars);
            }
        }
        serde_json::Value::Object(map) => {
            for v in map.values_mut() {
                modified += clamp_json_strings(v, max_chars);
            }
        }
        _ => {}
    }
    modified
}

fn is_oversized_str(s: &str, max_chars: usize) -> bool {
    s.len() > max_chars && s.chars().count() > max_chars
}

fn json_has_oversized_strings(val: &serde_json::Value, max_chars: usize) -> bool {
    match val {
        serde_json::Value::String(s) => is_oversized_str(s, max_chars),
        serde_json::Value::Array(arr) => arr
            .iter()
            .any(|item| json_has_oversized_strings(item, max_chars)),
        serde_json::Value::Object(map) => map
            .values()
            .any(|v| json_has_oversized_strings(v, max_chars)),
        _ => false,
    }
}

fn message_has_oversized_parts(
    message: &Message,
    max_chars: usize,
    unanswered_ids: &HashSet<&str>,
) -> bool {
    for block in &message.content {
        match block {
            MessageContent::Text(tc) => {
                if is_oversized_str(&tc.text, max_chars) {
                    return true;
                }
            }
            MessageContent::ToolResponse(tr) => match &tr.tool_result {
                Ok(call_result) => {
                    for cb in &call_result.content {
                        if let ContentBlock::Text(t) = cb {
                            if is_oversized_str(&t.text, max_chars) {
                                return true;
                            }
                        }
                    }
                    if let Some(ref val) = call_result.structured_content {
                        if json_has_oversized_strings(val, max_chars) {
                            return true;
                        }
                        if let Ok(serialized) = serde_json::to_string(val) {
                            if is_oversized_str(&serialized, max_chars) {
                                return true;
                            }
                        }
                    }
                }
                Err(err_data) => {
                    if is_oversized_str(&err_data.message, max_chars) {
                        return true;
                    }
                }
            },
            MessageContent::ToolRequest(req) if !unanswered_ids.contains(req.id.as_str()) => {
                if let Ok(call) = &req.tool_call {
                    if let Some(map) = &call.arguments {
                        for v in map.values() {
                            if json_has_oversized_strings(v, max_chars) {
                                return true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Clamp oversized content blocks in a message.
/// Returns the updated content and count of clamped parts if any were modified.
fn clamp_message(
    message: &Message,
    max_chars: usize,
    unanswered_ids: &HashSet<&str>,
) -> Option<(Vec<MessageContent>, usize)> {
    if !message_has_oversized_parts(message, max_chars, unanswered_ids) {
        return None;
    }

    let mut content = message.content.clone();
    let mut clamped_parts = 0;

    for block in &mut content {
        match block {
            MessageContent::Text(tc) => {
                if let Some(clamped) = clamp_text(&tc.text, max_chars) {
                    tc.text = clamped;
                    clamped_parts += 1;
                }
            }
            MessageContent::ToolResponse(tr) => match &mut tr.tool_result {
                Ok(call_result) => {
                    for cb in &mut call_result.content {
                        if let ContentBlock::Text(t) = cb {
                            if let Some(clamped) = clamp_text(&t.text, max_chars) {
                                t.text = clamped;
                                clamped_parts += 1;
                            }
                        }
                    }
                    if let Some(ref mut val) = call_result.structured_content {
                        let json_clamped = clamp_json_strings(val, max_chars);
                        clamped_parts += json_clamped;
                        let serialized = serde_json::to_string(&val).unwrap_or_default();
                        let orig_chars = serialized.chars().count();
                        if orig_chars > max_chars {
                            call_result.structured_content = Some(serde_json::json!({
                                "clamped": true,
                                "original_chars": orig_chars,
                                "limit_chars": max_chars,
                                "reason": "structured_content exceeded oversized-message guard limit",
                            }));
                            clamped_parts += 1;
                        }
                    }
                }
                Err(err_data) => {
                    if let Some(clamped) = clamp_text(&err_data.message, max_chars) {
                        err_data.message = Cow::Owned(clamped);
                        clamped_parts += 1;
                    }
                }
            },
            MessageContent::ToolRequest(req) if !unanswered_ids.contains(req.id.as_str()) => {
                if let Ok(call) = &mut req.tool_call {
                    if let Some(map) = &mut call.arguments {
                        for v in map.values_mut() {
                            clamped_parts += clamp_json_strings(v, max_chars);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if clamped_parts > 0 {
        Some((content, clamped_parts))
    } else {
        None
    }
}

fn is_compaction_request(msg: &Message) -> bool {
    ops_rolling_memory::is_rolling_memory_request(msg)
        || ops_self_compact::is_self_compact_request(msg)
        || msg
            .metadata
            .operation_note("compaction", "request")
            .is_some()
}

fn is_in_band_summary_reply(messages: &[Message], index: usize) -> bool {
    let msg = &messages[index];
    if msg.role != Role::Assistant {
        return false;
    }
    for prev in messages[..index].iter().rev() {
        if prev.is_agent_visible() {
            return is_compaction_request(prev);
        }
    }
    false
}

/// Determine whether a message is eligible for oversized clamping.
fn is_eligible_message(messages: &[Message], index: usize) -> bool {
    let msg = &messages[index];
    msg.is_agent_visible()
        && !msg.is_turn_context()
        && !is_compaction_request(msg)
        && rolling::fold_part(msg) != Some("memory")
        && !is_in_band_summary_reply(messages, index)
        && msg.id.is_some()
}

pub struct OversizedMessageGuardOperation {
    context_limit: usize,
    #[cfg(test)]
    max_chars_override: Option<Option<usize>>,
}

impl OversizedMessageGuardOperation {
    pub fn new(context_limit: usize) -> Self {
        Self {
            context_limit,
            #[cfg(test)]
            max_chars_override: None,
        }
    }

    #[cfg(test)]
    pub fn with_max_chars_override(mut self, max_chars: Option<usize>) -> Self {
        self.max_chars_override = Some(max_chars);
        self
    }

    pub fn max_chars(&self) -> Option<usize> {
        #[cfg(test)]
        if let Some(ref override_val) = self.max_chars_override {
            return *override_val;
        }
        compute_max_chars(self.context_limit)
    }
}

#[async_trait]
impl Operation<Session, GooseEffect> for OversizedMessageGuardOperation {
    fn name(&self) -> &'static str {
        "oversized_message_guard"
    }

    async fn run(
        &self,
        session: &Session,
        conversation: &Conversation,
        _emit: &Emitter,
    ) -> Result<OperationResult<GooseEffect>> {
        let Some(max_chars) = self.max_chars() else {
            return not_applicable();
        };

        let unanswered_ids: HashSet<&str> =
            oi_kit_providers::conversation::unanswered_tool_requests(conversation.messages())
                .map(|req| req.id.as_str())
                .collect();

        let mut effects = Vec::new();

        let messages = conversation.messages();
        for (idx, msg) in messages.iter().enumerate() {
            if !is_eligible_message(messages, idx) {
                continue;
            }
            let message_id = msg.id.as_ref().unwrap();

            if let Some((content, clamped_parts)) = clamp_message(msg, max_chars, &unanswered_ids) {
                tracing::info!(
                    session_id = %session.id,
                    message_id = %message_id,
                    clamped_parts,
                    "Clamped oversized message parts"
                );
                effects.push(GooseEffect::UpdateMessageContent {
                    message_id: message_id.clone(),
                    content,
                });
            }
        }

        if effects.is_empty() {
            not_applicable()
        } else {
            applied(effects)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GooseMode;
    use crate::conversation::message::Message;
    use crate::session::session_manager::SessionType;
    use crate::session::SessionManager;
    use oi_kit_agent::machine::EffectHandler;
    use rmcp::model::{CallToolRequestParams, CallToolResult, ErrorCode, ErrorData};

    fn test_emitter() -> Emitter {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        Emitter::new(tx, tokio_util::sync::CancellationToken::new())
    }

    #[test]
    fn test_threshold_scaling_and_env_override() {
        // 200K context window -> 50K tokens -> 200,000 chars
        assert_eq!(
            compute_max_chars_from_env(200_000, None),
            Some(50_000 * CHARS_PER_TOKEN)
        );
        // 1M context window -> 100K tokens cap -> 400,000 chars
        assert_eq!(
            compute_max_chars_from_env(1_000_000, None),
            Some(100_000 * CHARS_PER_TOKEN)
        );
        // 32K context window -> 8K tokens -> 32,000 chars
        assert_eq!(
            compute_max_chars_from_env(32_000, None),
            Some(8_000 * CHARS_PER_TOKEN)
        );
        // 10K context window -> 4K tokens floor -> 16,000 chars
        assert_eq!(
            compute_max_chars_from_env(10_000, None),
            Some(4_000 * CHARS_PER_TOKEN)
        );

        // Env override = "0" disables clamping
        assert_eq!(compute_max_chars_from_env(200_000, Some("0")), None);

        // Env override = positive integer
        assert_eq!(
            compute_max_chars_from_env(200_000, Some("1000")),
            Some(1000 * CHARS_PER_TOKEN)
        );
        // Env override = below floor (256 tokens floor)
        assert_eq!(
            compute_max_chars_from_env(200_000, Some("50")),
            Some(256 * CHARS_PER_TOKEN)
        );

        // Invalid env string falls back to default
        assert_eq!(
            compute_max_chars_from_env(200_000, Some("invalid_tokens")),
            Some(50_000 * CHARS_PER_TOKEN)
        );
    }

    #[test]
    fn test_clamp_text_head_tail_marker_and_idempotency() {
        let max_chars = 500;
        let text = format!("START_{}_END", "x".repeat(1000));
        let clamped = clamp_text(&text, max_chars).expect("should clamp");

        assert!(clamped.starts_with("START_"));
        assert!(clamped.ends_with("_END"));
        assert!(clamped.contains("[... clamped "));
        assert!(clamped.contains(" chars (~"));
        assert!(clamped.contains(
            "from oversized message part (original: 1010 chars, limit: 500 chars) ...]\n\n"
        ));
        assert!(clamped.chars().count() <= max_chars);

        // Strict idempotency: re-clamping returns None
        assert_eq!(clamp_text(&clamped, max_chars), None);

        // Edge case: very small max_chars
        let small_clamped = clamp_text(&text, 50).expect("should clamp small");
        assert!(small_clamped.chars().count() <= 50);
        assert_eq!(clamp_text(&small_clamped, 50), None);
    }

    #[test]
    fn test_clamp_text_utf8_multibyte() {
        let max_chars = 300;
        let text = format!("🦀🚀_{}_你好世界🌟", "CJK测试测试CJK".repeat(50));
        let clamped = clamp_text(&text, max_chars).expect("should clamp multibyte");
        assert!(clamped.starts_with("🦀🚀_"));
        assert!(clamped.ends_with("你好世界🌟"));
        assert!(clamped.chars().count() <= max_chars);

        // Strict idempotency
        assert_eq!(clamp_text(&clamped, max_chars), None);
    }

    #[tokio::test]
    async fn test_clamping_text_content() {
        let max_chars = 500;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let oversized_text = "T".repeat(1000);
        let message = Message::user()
            .with_id("msg_user_1")
            .with_text(&oversized_text);

        let conversation = Conversation::new_unvalidated(vec![message]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        match result {
            OperationResult::Applied(step_result) => {
                assert_eq!(step_result.effects.len(), 1);
                match &step_result.effects[0] {
                    GooseEffect::UpdateMessageContent {
                        message_id,
                        content,
                    } => {
                        assert_eq!(message_id, "msg_user_1");
                        assert_eq!(content.len(), 1);
                        if let MessageContent::Text(tc) = &content[0] {
                            assert!(tc.text.chars().count() <= max_chars);
                            assert!(tc.text.contains("[... clamped "));
                        } else {
                            panic!("expected text content block");
                        }
                    }
                    _ => panic!("expected UpdateMessageContent effect"),
                }
            }
            _ => panic!("expected applied result"),
        }
    }

    #[tokio::test]
    async fn test_clamping_tool_response_text_and_error() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let oversized_out = "O".repeat(1000);
        let oversized_err = "E".repeat(1000);

        let resp_ok = Message::user().with_id("msg_resp_ok").with_tool_response(
            "call_1",
            Ok(CallToolResult::success(vec![ContentBlock::text(
                &oversized_out,
            )])),
        );

        let resp_err = Message::user().with_id("msg_resp_err").with_tool_response(
            "call_2",
            Err(ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                oversized_err,
                None,
            )),
        );

        let conversation = Conversation::new_unvalidated(vec![resp_ok, resp_err]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        match result {
            OperationResult::Applied(step_result) => {
                assert_eq!(step_result.effects.len(), 2);

                // Check OK response
                if let GooseEffect::UpdateMessageContent {
                    message_id,
                    content,
                } = &step_result.effects[0]
                {
                    assert_eq!(message_id, "msg_resp_ok");
                    if let MessageContent::ToolResponse(tr) = &content[0] {
                        let call_result = tr.tool_result.as_ref().unwrap();
                        if let ContentBlock::Text(t) = &call_result.content[0] {
                            assert!(t.text.chars().count() <= max_chars);
                            assert!(t.text.contains("[... clamped "));
                        } else {
                            panic!("expected text content block");
                        }
                    } else {
                        panic!("expected tool response");
                    }
                } else {
                    panic!("expected UpdateMessageContent");
                }

                // Check Err response
                if let GooseEffect::UpdateMessageContent {
                    message_id,
                    content,
                } = &step_result.effects[1]
                {
                    assert_eq!(message_id, "msg_resp_err");
                    if let MessageContent::ToolResponse(tr) = &content[0] {
                        let err = tr.tool_result.as_ref().unwrap_err();
                        assert!(err.message.chars().count() <= max_chars);
                        assert!(err.message.contains("[... clamped "));
                    } else {
                        panic!("expected tool response");
                    }
                } else {
                    panic!("expected UpdateMessageContent");
                }
            }
            _ => panic!("expected applied result"),
        }
    }

    #[tokio::test]
    async fn test_clamping_tool_response_structured_content() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        // Case 1: structured JSON that fits within max_chars is preserved when another part is clamped
        let mut call_result_1 = CallToolResult::success(vec![ContentBlock::text("T".repeat(1000))]);
        call_result_1.structured_content = Some(serde_json::json!({
            "status": "success",
            "code": 200,
        }));

        let msg_1 = Message::user()
            .with_id("msg_struct_1")
            .with_tool_response("call_1", Ok(call_result_1));

        // Case 2: structured JSON where the serialized JSON exceeds max_chars
        let mut huge_map = serde_json::Map::new();
        for i in 0..50 {
            huge_map.insert(
                format!("field_{i}"),
                serde_json::Value::String("B".repeat(50)),
            );
        }
        let mut call_result_2 = CallToolResult::success(vec![ContentBlock::text("preserve_text")]);
        call_result_2.structured_content = Some(serde_json::Value::Object(huge_map));

        let msg_2 = Message::user()
            .with_id("msg_struct_2")
            .with_tool_response("call_2", Ok(call_result_2));

        let conversation = Conversation::new_unvalidated(vec![msg_1, msg_2]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        match result {
            OperationResult::Applied(step_result) => {
                assert_eq!(step_result.effects.len(), 2);

                // msg_struct_1: structured_content retained, text block clamped
                if let GooseEffect::UpdateMessageContent {
                    message_id,
                    content,
                } = &step_result.effects[0]
                {
                    assert_eq!(message_id, "msg_struct_1");
                    if let MessageContent::ToolResponse(tr) = &content[0] {
                        let res = tr.tool_result.as_ref().unwrap();
                        let struct_val = res.structured_content.as_ref().unwrap();
                        assert_eq!(
                            struct_val.get("status").unwrap().as_str().unwrap(),
                            "success"
                        );
                        if let ContentBlock::Text(t) = &res.content[0] {
                            assert!(t.text.contains("[... clamped "));
                            assert!(t.text.chars().count() <= max_chars);
                        } else {
                            panic!("expected text block");
                        }
                    }
                }

                // msg_struct_2: structured_content replaced with bounded marker object, and content NOT leaked into
                if let GooseEffect::UpdateMessageContent {
                    message_id,
                    content,
                } = &step_result.effects[1]
                {
                    assert_eq!(message_id, "msg_struct_2");
                    if let MessageContent::ToolResponse(tr) = &content[0] {
                        let res = tr.tool_result.as_ref().unwrap();
                        assert_eq!(
                            res.content.len(),
                            1,
                            "call_result.content should not have structured content pushed/leaked into it"
                        );
                        if let ContentBlock::Text(t) = &res.content[0] {
                            assert_eq!(t.text, "preserve_text");
                        } else {
                            panic!("expected text block");
                        }
                        let marker = res
                            .structured_content
                            .as_ref()
                            .expect("structured_content should be Some");
                        assert_eq!(marker.get("clamped").and_then(|v| v.as_bool()), Some(true));
                        assert_eq!(
                            marker.get("limit_chars").and_then(|v| v.as_u64()),
                            Some(max_chars as u64)
                        );
                        assert!(
                            marker
                                .get("original_chars")
                                .and_then(|v| v.as_u64())
                                .unwrap()
                                > max_chars as u64
                        );
                        assert_eq!(
                            marker.get("reason").and_then(|v| v.as_str()),
                            Some("structured_content exceeded oversized-message guard limit")
                        );
                    } else {
                        panic!("expected tool response");
                    }
                }

                // Verify idempotency on second pass
                let mut updated_msg_1 = Message::user().with_id("msg_struct_1");
                if let GooseEffect::UpdateMessageContent { content, .. } = &step_result.effects[0] {
                    updated_msg_1.content = content.clone();
                } else {
                    unreachable!();
                }
                let mut updated_msg_2 = Message::user().with_id("msg_struct_2");
                if let GooseEffect::UpdateMessageContent { content, .. } = &step_result.effects[1] {
                    updated_msg_2.content = content.clone();
                } else {
                    unreachable!();
                }
                let updated_conv =
                    Conversation::new_unvalidated(vec![updated_msg_1, updated_msg_2]);
                let second_result = op.run(&session, &updated_conv, &emit).await.unwrap();
                assert!(matches!(second_result, OperationResult::NotApplicable));
            }
            _ => panic!("expected applied result"),
        }
    }

    #[tokio::test]
    async fn test_clamping_answered_tool_request_arguments() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let mut args = serde_json::Map::new();
        args.insert(
            "content".to_string(),
            serde_json::Value::String("P".repeat(1000)),
        );

        let mut req_params = CallToolRequestParams::new("write_file");
        req_params.arguments = Some(args);

        let req_msg = Message::assistant()
            .with_id("msg_req_1")
            .with_tool_request("call_1", Ok(req_params));

        let resp_msg = Message::user().with_id("msg_resp_1").with_tool_response(
            "call_1",
            Ok(CallToolResult::success(vec![ContentBlock::text("ok")])),
        );

        let conversation = Conversation::new_unvalidated(vec![req_msg, resp_msg]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        match result {
            OperationResult::Applied(step_result) => {
                assert_eq!(step_result.effects.len(), 1);
                if let GooseEffect::UpdateMessageContent {
                    message_id,
                    content,
                } = &step_result.effects[0]
                {
                    assert_eq!(message_id, "msg_req_1");
                    if let MessageContent::ToolRequest(tr) = &content[0] {
                        let call = tr.tool_call.as_ref().unwrap();
                        let map = call.arguments.as_ref().unwrap();
                        let s = map.get("content").unwrap().as_str().unwrap();
                        assert!(s.contains("[... clamped "));
                        assert!(s.chars().count() <= max_chars);
                    } else {
                        panic!("expected tool request");
                    }
                }
            }
            _ => panic!("expected applied result"),
        }
    }

    #[tokio::test]
    async fn test_skipping_unanswered_tool_request_arguments() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let mut args = serde_json::Map::new();
        args.insert(
            "content".to_string(),
            serde_json::Value::String("P".repeat(1000)),
        );

        let mut req_params = CallToolRequestParams::new("write_file");
        req_params.arguments = Some(args);

        // Unanswered tool call (no tool response message follows)
        let req_msg = Message::assistant()
            .with_id("msg_req_unanswered")
            .with_tool_request("call_unanswered", Ok(req_params));

        let conversation = Conversation::new_unvalidated(vec![req_msg]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        assert!(matches!(result, OperationResult::NotApplicable));
    }

    #[tokio::test]
    async fn test_skipping_ineligible_messages() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let oversized = "X".repeat(1000);

        // 1. agent_visible = false
        let mut msg_hidden = Message::user().with_id("msg_hidden").with_text(&oversized);
        msg_hidden.metadata.agent_visible = false;

        // 2. turn_context = true
        let mut msg_turn_ctx = Message::user()
            .with_id("msg_turn_ctx")
            .with_text(&oversized);
        msg_turn_ctx.metadata.turn_context = true;

        // 3. active rolling memory request
        let mut msg_rolling = Message::user().with_id("msg_rolling").with_text(&oversized);
        msg_rolling.metadata.set_operation_note(
            "rolling_memory",
            "request",
            serde_json::json!(true),
        );

        // 4. active self compact request
        let mut msg_self_compact = Message::user()
            .with_id("msg_self_compact")
            .with_text(&oversized);
        msg_self_compact.metadata.set_operation_note(
            "self_compact",
            "request",
            serde_json::json!(true),
        );

        // 5. compaction request note
        let mut msg_compaction = Message::user()
            .with_id("msg_compaction")
            .with_text(&oversized);
        msg_compaction.metadata.set_operation_note(
            "compaction",
            "request",
            serde_json::json!(true),
        );

        // 6. no id
        let mut msg_no_id = Message::user().with_text(&oversized);
        msg_no_id.id = None;

        // 7. saved rolling-memory message: rolling::fold_part(msg) == Some("memory")
        let mut msg_saved_memory = Message::assistant()
            .with_id("msg_saved_memory")
            .with_text(&oversized);
        msg_saved_memory.metadata.set_operation_note(
            "rolling_memory",
            "part",
            serde_json::json!("memory"),
        );

        // 8. assistant message immediately following active rolling-memory request
        let mut msg_rolling_req = Message::user()
            .with_id("msg_rolling_req")
            .with_text("fold prompt");
        msg_rolling_req.metadata.set_operation_note(
            "rolling_memory",
            "request",
            serde_json::json!(true),
        );
        let msg_rolling_reply = Message::assistant()
            .with_id("msg_rolling_reply")
            .with_text(&oversized);

        // 9. assistant message immediately following active self-compact request
        let mut msg_self_compact_req = Message::user()
            .with_id("msg_self_compact_req")
            .with_text("compact prompt");
        msg_self_compact_req.metadata.set_operation_note(
            "self_compact",
            "request",
            serde_json::json!(true),
        );
        let msg_self_compact_reply = Message::assistant()
            .with_id("msg_self_compact_reply")
            .with_text(&oversized);

        // 10. assistant message immediately following compaction request note
        let mut msg_compaction_req = Message::user()
            .with_id("msg_compaction_req")
            .with_text("compaction prompt");
        msg_compaction_req.metadata.set_operation_note(
            "compaction",
            "request",
            serde_json::json!(true),
        );
        let msg_compaction_reply = Message::assistant()
            .with_id("msg_compaction_reply")
            .with_text(&oversized);

        // 11. assistant reply separated from compaction request by an invisible message
        let mut msg_rolling_req_2 = Message::user()
            .with_id("msg_rolling_req_2")
            .with_text("fold prompt 2");
        msg_rolling_req_2.metadata.set_operation_note(
            "rolling_memory",
            "request",
            serde_json::json!(true),
        );
        let mut msg_invis = Message::user().with_id("msg_invis").with_text("internal");
        msg_invis.metadata.agent_visible = false;
        let msg_rolling_reply_2 = Message::assistant()
            .with_id("msg_rolling_reply_2")
            .with_text(&oversized);

        let conversation = Conversation::new_unvalidated(vec![
            msg_hidden,
            msg_turn_ctx,
            msg_rolling,
            msg_self_compact,
            msg_compaction,
            msg_no_id,
            msg_saved_memory,
            msg_rolling_req,
            msg_rolling_reply,
            msg_self_compact_req,
            msg_self_compact_reply,
            msg_compaction_req,
            msg_compaction_reply,
            msg_rolling_req_2,
            msg_invis,
            msg_rolling_reply_2,
        ]);

        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        assert!(matches!(result, OperationResult::NotApplicable));

        // Confirm that a normal assistant message (preceded by a normal user message) IS eligible and clamped
        let normal_user = Message::user()
            .with_id("msg_user_normal")
            .with_text("hello");
        let normal_assistant = Message::assistant()
            .with_id("msg_asst_oversized")
            .with_text(&oversized);
        let conv_with_normal = Conversation::new_unvalidated(vec![normal_user, normal_assistant]);
        let res_normal = op.run(&session, &conv_with_normal, &emit).await.unwrap();
        assert!(matches!(res_normal, OperationResult::Applied(_)));
    }

    #[tokio::test]
    async fn test_normal_sized_messages_not_applicable() {
        // On 200K model, threshold is 50K tokens = 200,000 chars.
        // A 50KB shell output is ~50,000 chars, well below the 200,000 limit.
        let op = OversizedMessageGuardOperation::new(200_000);

        let shell_output = "stdout line\n".repeat(4_000); // ~48KB
        assert!(shell_output.len() < 200_000);

        let msg = Message::user().with_id("msg_shell").with_tool_response(
            "call_shell",
            Ok(CallToolResult::success(vec![ContentBlock::text(
                &shell_output,
            )])),
        );

        let conversation = Conversation::new_unvalidated(vec![msg]);
        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "test".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let emit = test_emitter();
        let result = op.run(&session, &conversation, &emit).await.unwrap();

        assert!(matches!(result, OperationResult::NotApplicable));
    }

    #[tokio::test]
    async fn test_session_persistence_and_idempotency_integration() {
        let max_chars = 400;
        let op =
            OversizedMessageGuardOperation::new(200_000).with_max_chars_override(Some(max_chars));

        let temp_dir = tempfile::tempdir().unwrap();
        let manager = SessionManager::new(temp_dir.path().to_path_buf());
        let session = manager
            .create_session(
                temp_dir.path().to_path_buf(),
                "oversized-guard-integration".to_string(),
                SessionType::User,
                GooseMode::Auto,
            )
            .await
            .unwrap();

        let oversized_output = format!("HEAD_DATA_{}_TAIL_DATA", "Z".repeat(2_000));
        let tool_response_msg = Message::user()
            .with_id("msg_tool_resp_oversized")
            .with_tool_response(
                "call_large",
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    &oversized_output,
                )])),
            );

        manager
            .add_message(&session.id, &tool_response_msg)
            .await
            .unwrap();

        let loaded_session = manager.get_session(&session.id, true).await.unwrap();
        let conversation = loaded_session.conversation.as_ref().unwrap();

        let emit = test_emitter();
        let result = op.run(&loaded_session, conversation, &emit).await.unwrap();

        let mut step_result = match result {
            OperationResult::Applied(effs) => effs,
            _ => panic!("expected operation to be applied on oversized tool response"),
        };

        // Apply effects through SessionManager
        manager
            .apply_effects(&loaded_session, &mut step_result.effects, &emit)
            .await
            .unwrap();

        // Verify SQLite content_json is clamped with head, tail, and marker
        let reloaded_session = manager.get_session(&session.id, true).await.unwrap();
        let reloaded_conv = reloaded_session.conversation.as_ref().unwrap();
        let clamped_msg = reloaded_conv
            .messages()
            .iter()
            .find(|m| m.id.as_deref() == Some("msg_tool_resp_oversized"))
            .expect("message should exist");

        if let MessageContent::ToolResponse(tr) = &clamped_msg.content[0] {
            let res = tr.tool_result.as_ref().unwrap();
            if let ContentBlock::Text(t) = &res.content[0] {
                assert!(t.text.starts_with("HEAD_DATA_"));
                assert!(t.text.ends_with("_TAIL_DATA"));
                assert!(t.text.contains("[... clamped "));
                assert!(t.text.chars().count() <= max_chars);
            } else {
                panic!("expected text content block");
            }
        } else {
            panic!("expected tool response block");
        }

        // Verify a second run returns not_applicable() (strict idempotency on reloaded session)
        let second_result = op
            .run(&reloaded_session, reloaded_conv, &emit)
            .await
            .unwrap();
        assert!(matches!(second_result, OperationResult::NotApplicable));
    }
}

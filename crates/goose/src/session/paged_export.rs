// Modified by Jonathan Mohrbacher, 2026: paged session export for honk (honk-9qf.67).
use crate::conversation::message::Message;
use crate::conversation::Conversation;
use crate::session::conversation_trash;
use crate::session::session_manager::{
    get_session_row_on, message_timestamp_to_datetime, normalized_message_timestamp_sql,
    SessionStorage,
};
use anyhow::Result;
use rmcp::model::Role;
use sqlx::{AssertSqlSafe, SqliteConnection};
use thiserror::Error;

const CURSOR_PREFIX: &str = "v1:";
const WALKBACK_CHUNK: i64 = 64;

type RawMessageRow = (i64, String, String, i64, Option<String>, Option<String>);
type DecodedMessageRow = (i64, i64, Option<Message>);

#[derive(Debug, Error)]
pub enum PagedExportError {
    #[error("{0}")]
    InvalidLimit(String),
    #[error("{0}")]
    InvalidCursor(String),
    #[error("{0}")]
    NotFound(String),
}

#[derive(Debug, Clone)]
pub struct PagedSessionExport {
    pub data: String,
    pub has_more: bool,
    pub next_before: Option<String>,
    pub total_messages: u64,
    pub client_prompt_count: Option<u64>,
}

pub fn encode_cursor(created_timestamp: i64, id: i64) -> String {
    format!("{CURSOR_PREFIX}{created_timestamp}:{id}")
}

fn parse_strict_i64(part: &str, raw: &str) -> Result<i64, PagedExportError> {
    let digits = part.strip_prefix('-').unwrap_or(part);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PagedExportError::InvalidCursor(format!(
            "Invalid cursor: {raw}"
        )));
    }
    part.parse::<i64>()
        .map_err(|_| PagedExportError::InvalidCursor(format!("Invalid cursor: {raw}")))
}

pub fn parse_cursor(raw: &str) -> Result<(i64, i64), PagedExportError> {
    if raw.trim() != raw {
        return Err(PagedExportError::InvalidCursor(format!(
            "Invalid cursor: {raw}"
        )));
    }
    let rest = raw
        .strip_prefix(CURSOR_PREFIX)
        .ok_or_else(|| PagedExportError::InvalidCursor(format!("Invalid cursor: {raw}")))?;
    let (ts_str, id_str) = rest
        .split_once(':')
        .ok_or_else(|| PagedExportError::InvalidCursor(format!("Invalid cursor: {raw}")))?;
    if id_str.contains(':') {
        return Err(PagedExportError::InvalidCursor(format!(
            "Invalid cursor: {raw}"
        )));
    }
    let created_timestamp = parse_strict_i64(ts_str, raw)?;
    let id = parse_strict_i64(id_str, raw)?;
    Ok((created_timestamp, id))
}

fn decode_message_row(row: RawMessageRow) -> Result<DecodedMessageRow> {
    let (row_id, role_str, content_json, created_timestamp, metadata_json, message_id) = row;
    let role = match role_str.as_str() {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        _ => return Ok((created_timestamp, row_id, None)),
    };

    let content = serde_json::from_str(&content_json)?;
    let metadata = metadata_json
        .and_then(|json| serde_json::from_str(&json).ok())
        .unwrap_or_default();

    let mut message = Message::new(role, created_timestamp, content);
    message.metadata = metadata;
    if let Some(id) = message_id {
        message = message.with_id(id);
    }
    Ok((created_timestamp, row_id, Some(message)))
}

fn row_is_turn_kickoff(row: &DecodedMessageRow) -> bool {
    row.2
        .as_ref()
        .is_some_and(conversation_trash::is_turn_kickoff)
}

async fn fetch_older_rows(
    conn: &mut SqliteConnection,
    session_id: &str,
    before_ts: i64,
    before_id: i64,
    limit: i64,
) -> Result<Vec<RawMessageRow>> {
    let rows = sqlx::query_as::<_, RawMessageRow>(
        "SELECT id, role, content_json, created_timestamp, metadata_json, message_id \
         FROM messages \
         WHERE session_id = ? AND (created_timestamp, id) < (?, ?) \
         ORDER BY created_timestamp DESC, id DESC \
         LIMIT ?",
    )
    .bind(session_id)
    .bind(before_ts)
    .bind(before_id)
    .bind(limit)
    .fetch_all(conn)
    .await?;
    Ok(rows)
}

pub async fn export_session_paged(
    storage: &SessionStorage,
    id: &str,
    limit: u64,
    before: Option<&str>,
) -> Result<PagedSessionExport> {
    if limit == 0 {
        return Err(PagedExportError::InvalidLimit("limit must be at least 1".to_string()).into());
    }
    let sql_limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let cursor = before.map(parse_cursor).transpose()?;

    let pool = storage.pool().await?;
    let mut tx = pool.begin().await?;

    let mut session = get_session_row_on(&mut *tx, id)
        .await?
        .ok_or_else(|| PagedExportError::NotFound(format!("Session not found: {id}")))?;

    let raw_rows: Vec<RawMessageRow> = match cursor {
        None => {
            sqlx::query_as::<_, RawMessageRow>(
                "SELECT id, role, content_json, created_timestamp, metadata_json, message_id \
                 FROM messages \
                 WHERE session_id = ? \
                 ORDER BY created_timestamp DESC, id DESC \
                 LIMIT ?",
            )
            .bind(id)
            .bind(sql_limit)
            .fetch_all(&mut *tx)
            .await?
        }
        Some((before_ts, before_id)) => {
            fetch_older_rows(&mut tx, id, before_ts, before_id, sql_limit).await?
        }
    };

    let mut rows = Vec::with_capacity(raw_rows.len());
    for raw_row in raw_rows {
        rows.push(decode_message_row(raw_row)?);
    }

    let (has_more, next_before) = if rows.is_empty() {
        (false, None)
    } else {
        let mut reached_start = (rows.len() as i64) < sql_limit;
        let mut known_has_more = false;

        while !reached_start && !rows.last().is_some_and(row_is_turn_kickoff) {
            let (oldest_ts, oldest_id, _) = rows.last().expect("rows is non-empty");
            let raw_chunk =
                fetch_older_rows(&mut tx, id, *oldest_ts, *oldest_id, WALKBACK_CHUNK).await?;

            if raw_chunk.is_empty() {
                reached_start = true;
                break;
            }

            let chunk_len = raw_chunk.len();
            let chunk_hit_start = (chunk_len as i64) < WALKBACK_CHUNK;
            let mut found_kickoff = false;

            for (idx, raw_row) in raw_chunk.into_iter().enumerate() {
                let decoded = decode_message_row(raw_row)?;
                let is_kickoff = row_is_turn_kickoff(&decoded);
                rows.push(decoded);
                if is_kickoff {
                    found_kickoff = true;
                    if idx + 1 < chunk_len {
                        known_has_more = true;
                    } else if chunk_hit_start {
                        reached_start = true;
                    }
                    break;
                }
            }

            if found_kickoff {
                break;
            }
            if chunk_hit_start {
                reached_start = true;
                break;
            }
        }

        if reached_start {
            (false, None)
        } else {
            let (oldest_ts, oldest_id, _) = rows.last().expect("rows is non-empty");
            let has_older = if known_has_more {
                true
            } else {
                let exists: Option<i64> = sqlx::query_scalar(
                    "SELECT 1 FROM messages \
                     WHERE session_id = ? AND (created_timestamp, id) < (?, ?) \
                     ORDER BY created_timestamp DESC, id DESC \
                     LIMIT 1",
                )
                .bind(id)
                .bind(*oldest_ts)
                .bind(*oldest_id)
                .fetch_optional(&mut *tx)
                .await?;
                exists.is_some()
            };
            let next = has_older.then(|| encode_cursor(*oldest_ts, *oldest_id));
            (has_older, next)
        }
    };

    rows.reverse();
    let messages: Vec<Message> = rows.into_iter().filter_map(|(_, _, msg)| msg).collect();

    let (total_messages, client_prompt_count) = if cursor.is_none() {
        let user_visible_sql = "CASE WHEN metadata_json IS NOT NULL AND json_valid(metadata_json) \
            THEN COALESCE(json_extract(metadata_json, '$.userVisible'), 1) != 0 ELSE 1 END";
        let not_steer_sql = "CASE WHEN metadata_json IS NOT NULL AND json_valid(metadata_json) \
            THEN COALESCE(json_extract(metadata_json, '$.steer'), 0) = 0 ELSE 1 END";
        let normalized_ts_sql = normalized_message_timestamp_sql("created_timestamp");
        let sql = format!(
            "SELECT \
                COUNT(*), \
                COUNT(*) FILTER (WHERE {user_visible_sql}), \
                COUNT(*) FILTER (WHERE \
                    role = 'user' \
                    AND {user_visible_sql} \
                    AND {not_steer_sql} \
                    AND CASE WHEN json_valid(content_json) THEN \
                        json_type(content_json) = 'array' \
                        AND ( \
                            (instr(content_json, 'toolResponse') = 0 AND instr(content_json, 'toolResult') = 0) \
                            OR NOT EXISTS ( \
                                SELECT 1 FROM json_each(content_json) \
                                WHERE json_extract(value, '$.type') IN ('toolResponse', 'toolResult') \
                                   OR json_extract(value, '$.toolResult') IS NOT NULL \
                                   OR json_extract(value, '$.toolResponse') IS NOT NULL \
                            ) \
                        ) \
                    ELSE 0 END \
                ), \
                MAX({normalized_ts_sql}) \
             FROM messages WHERE session_id = ?"
        );
        let (total, user_visible, client_prompts, last_ts): (i64, i64, i64, Option<i64>) =
            sqlx::query_as(AssertSqlSafe(sql))
                .bind(id)
                .fetch_one(&mut *tx)
                .await?;
        session.message_count = user_visible as usize;
        session.last_message_at = last_ts.and_then(message_timestamp_to_datetime);
        (total as u64, Some(client_prompts as u64))
    } else {
        let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM messages WHERE session_id = ?")
            .bind(id)
            .fetch_one(&mut *tx)
            .await?;
        let last_ts: Option<i64> = sqlx::query_scalar(
            "SELECT created_timestamp FROM messages \
             WHERE session_id = ? \
             ORDER BY created_timestamp DESC, id DESC \
             LIMIT 1",
        )
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;
        session.message_count = total as usize;
        session.last_message_at = last_ts.and_then(message_timestamp_to_datetime);
        (total as u64, None)
    };

    tx.commit().await?;

    session.conversation = Some(Conversation::new_unvalidated(messages));
    let data = serde_json::to_string_pretty(&session)?;

    Ok(PagedSessionExport {
        data,
        has_more,
        next_before,
        total_messages,
        client_prompt_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::message::MessageContent;
    use crate::session::session_manager::SessionManager;
    use crate::session::Session;
    use crate::session::SessionType;
    use rmcp::model::CallToolResult;
    use serde_json::json;
    use sqlx::{Pool, Sqlite};
    use tempfile::TempDir;

    async fn setup_session() -> (TempDir, SessionManager, String) {
        let temp_dir = TempDir::new().unwrap();
        let sm = SessionManager::new(temp_dir.path().to_path_buf());
        let session = sm
            .create_session(
                temp_dir.path().to_path_buf(),
                "Paged export test".to_string(),
                SessionType::User,
                Default::default(),
            )
            .await
            .unwrap();
        (temp_dir, sm, session.id)
    }

    fn user_msg(id: &str, text: &str, created: i64) -> Message {
        let mut msg = Message::user().with_id(id).with_text(text);
        msg.created = created;
        msg
    }

    fn assistant_msg(id: &str, text: &str, created: i64) -> Message {
        let mut msg = Message::assistant().with_id(id).with_text(text);
        msg.created = created;
        msg
    }

    fn tool_request_msg(id: &str, call_id: &str, created: i64) -> Message {
        let mut msg = Message::assistant().with_id(id).with_tool_request(
            call_id,
            Ok(rmcp::model::CallToolRequestParams::new("shell")),
        );
        msg.created = created;
        msg
    }

    fn tool_response_msg(id: &str, call_id: &str, created: i64) -> Message {
        let mut msg = Message::user()
            .with_id(id)
            .with_tool_response(call_id, Ok(CallToolResult::success(vec![])));
        msg.created = created;
        msg
    }

    fn parse_exported_session(data: &str) -> Session {
        serde_json::from_str(data).unwrap()
    }

    fn message_ids(data: &str) -> Vec<String> {
        parse_exported_session(data)
            .conversation
            .unwrap()
            .messages()
            .iter()
            .map(|m| m.id.clone().unwrap())
            .collect()
    }

    async fn collect_all_pages(
        sm: &SessionManager,
        session_id: &str,
        limit: u64,
    ) -> (Vec<String>, Vec<PagedSessionExport>) {
        let mut pages = Vec::new();
        let mut before: Option<String> = None;
        loop {
            let page = sm
                .export_session_paged(session_id, limit, before.as_deref())
                .await
                .unwrap();
            let next = page.next_before.clone();
            let has_more = page.has_more;
            pages.push(page);
            if !has_more {
                assert!(next.is_none());
                break;
            }
            assert!(next.is_some());
            before = next;
        }

        let mut ids = Vec::new();
        for page in pages.iter().rev() {
            ids.extend(message_ids(&page.data));
        }
        (ids, pages)
    }

    #[test]
    fn test_cursor_round_trip_and_validation() {
        let encoded = encode_cursor(1_700_000_000, 42);
        assert_eq!(encoded, "v1:1700000000:42");
        assert_eq!(parse_cursor(&encoded).unwrap(), (1_700_000_000, 42));
        assert_eq!(parse_cursor("v1:0:0").unwrap(), (0, 0));
        assert_eq!(parse_cursor("v1:-10:99").unwrap(), (-10, 99));

        for bad in [
            "",
            "1700000000:42",
            "v2:1700000000:42",
            "v1:1700000000",
            "v1:1700000000:42:1",
            "v1:abc:42",
            "v1:1700000000:def",
            "v1::42",
            "v1:1700000000:",
            " v1:1700000000:42",
            "v1:1700000000:42 ",
            "v1: 1700000000:42",
            "v1:1700000000: 42",
            "v1:+1700000000:42",
            "v1:1700000000:+42",
            "v1:99999999999999999999999:1",
            "v1:1:99999999999999999999999",
        ] {
            let err = parse_cursor(bad).expect_err(&format!("expected error for {bad:?}"));
            assert!(matches!(err, PagedExportError::InvalidCursor(_)));
        }
    }

    #[tokio::test]
    async fn test_invalid_limit_and_not_found() {
        let (_tmp, sm, session_id) = setup_session().await;

        let err = sm
            .export_session_paged(&session_id, 0, None)
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<PagedExportError>(),
            Some(PagedExportError::InvalidLimit(_))
        ));

        let err = sm
            .export_session_paged("missing-session-id", 10, None)
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<PagedExportError>(),
            Some(PagedExportError::NotFound(_))
        ));

        let err = sm
            .export_session_paged(&session_id, 10, Some("bad-cursor"))
            .await
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<PagedExportError>(),
            Some(PagedExportError::InvalidCursor(_))
        ));
    }

    #[tokio::test]
    async fn test_empty_session_matches_full_export() {
        let (_tmp, sm, session_id) = setup_session().await;

        let full = sm.export_session(&session_id).await.unwrap();
        let paged = sm
            .export_session_paged(&session_id, 10, None)
            .await
            .unwrap();

        assert_eq!(paged.data, full);
        assert!(!paged.has_more);
        assert!(paged.next_before.is_none());
        assert_eq!(paged.total_messages, 0);
        assert_eq!(paged.client_prompt_count, Some(0));
    }

    #[tokio::test]
    async fn test_byte_for_byte_parity_with_export_session() {
        let (_tmp, sm, session_id) = setup_session().await;

        sm.add_message(&session_id, &user_msg("u1", "hello", 100))
            .await
            .unwrap();
        sm.add_message(&session_id, &assistant_msg("a1", "hi there", 100))
            .await
            .unwrap();
        sm.add_message(
            &session_id,
            &user_msg("u2", "hidden", 101).with_visibility(false, true),
        )
        .await
        .unwrap();
        sm.add_message(&session_id, &assistant_msg("a2", "done", 102))
            .await
            .unwrap();

        let full = sm.export_session(&session_id).await.unwrap();
        let paged = sm
            .export_session_paged(&session_id, u64::MAX, None)
            .await
            .unwrap();

        assert_eq!(paged.data, full);
        assert!(!paged.has_more);
        assert!(paged.next_before.is_none());
        assert_eq!(paged.total_messages, 4);
        assert_eq!(paged.client_prompt_count, Some(1));
    }

    #[tokio::test]
    async fn test_cursor_round_trip_with_same_second_ties() {
        let (_tmp, sm, session_id) = setup_session().await;

        let expected = vec![
            user_msg("u1", "turn 1", 100),
            assistant_msg("a1", "reply 1", 100),
            user_msg("u2", "turn 2", 100),
            assistant_msg("a2", "reply 2", 100),
            user_msg("u3", "turn 3", 101),
            assistant_msg("a3", "reply 3", 101),
        ];
        for msg in &expected {
            sm.add_message(&session_id, msg).await.unwrap();
        }

        let (collected_ids, pages) = collect_all_pages(&sm, &session_id, 2).await;
        let expected_ids: Vec<String> = expected.iter().map(|m| m.id.clone().unwrap()).collect();

        assert_eq!(collected_ids, expected_ids);
        assert_eq!(pages.len(), 3);
        assert_eq!(pages[0].total_messages, 6);
        assert_eq!(pages[0].client_prompt_count, Some(3));
        assert_eq!(parse_exported_session(&pages[0].data).message_count, 6);

        for older_page in &pages[1..] {
            assert_eq!(older_page.total_messages, 6);
            assert_eq!(older_page.client_prompt_count, None);
            assert_eq!(parse_exported_session(&older_page.data).message_count, 6);
        }
    }

    #[tokio::test]
    async fn test_exact_boundary_at_start_reports_no_more() {
        let (_tmp, sm, session_id) = setup_session().await;

        sm.add_message(&session_id, &user_msg("u1", "only prompt", 100))
            .await
            .unwrap();
        sm.add_message(&session_id, &assistant_msg("a1", "only reply", 101))
            .await
            .unwrap();

        let page = sm.export_session_paged(&session_id, 2, None).await.unwrap();
        assert_eq!(message_ids(&page.data), vec!["u1", "a1"]);
        assert!(!page.has_more);
        assert!(page.next_before.is_none());
    }

    #[tokio::test]
    async fn test_turn_boundary_alignment_and_long_walkback() {
        let (_tmp, sm, session_id) = setup_session().await;

        let mut steer = user_msg("steer1", "wait do it differently", 103);
        steer.metadata.steer = true;

        let mut turn_context = user_msg("tc1", "context note", 104);
        turn_context.metadata.turn_context = true;

        let agent_only = user_msg("agent1", "internal nudge", 105).with_visibility(false, true);

        let mut compaction = user_msg("cmp1", "summary", 106);
        compaction.metadata.compaction_summary = true;

        let turn1 = vec![
            user_msg("u1", "first turn", 100),
            assistant_msg("a1", "done 1", 100),
        ];
        let mut turn2 = vec![
            user_msg("u2", "second turn", 101),
            tool_request_msg("tr1", "call-1", 102),
            tool_response_msg("tres1", "call-1", 102),
            steer,
            turn_context,
            agent_only,
            compaction,
        ];
        // Exceed WALKBACK_CHUNK (64) to exercise multi-chunk walkback.
        for i in 0..70 {
            turn2.push(assistant_msg(
                &format!("a2_{i}"),
                &format!("step {i}"),
                107 + i,
            ));
        }

        let mut all_msgs = turn1.clone();
        all_msgs.extend(turn2.clone());
        for msg in &all_msgs {
            sm.add_message(&session_id, msg).await.unwrap();
        }

        let tail = sm.export_session_paged(&session_id, 5, None).await.unwrap();
        let expected_turn2_ids: Vec<String> = turn2.iter().map(|m| m.id.clone().unwrap()).collect();
        assert_eq!(message_ids(&tail.data), expected_turn2_ids);
        assert!(tail.has_more);
        assert_eq!(tail.total_messages, all_msgs.len() as u64);
        // u1 and u2 plus user-visible tc1/cmp1 (left visible here to verify is_turn_kickoff independently).
        assert_eq!(tail.client_prompt_count, Some(4));

        let older = sm
            .export_session_paged(&session_id, 5, tail.next_before.as_deref())
            .await
            .unwrap();
        let expected_turn1_ids: Vec<String> = turn1.iter().map(|m| m.id.clone().unwrap()).collect();
        assert_eq!(message_ids(&older.data), expected_turn1_ids);
        assert!(!older.has_more);
        assert!(older.next_before.is_none());
        assert_eq!(older.client_prompt_count, None);
    }

    #[tokio::test]
    async fn test_conversation_trash_rows_excluded() {
        let (_tmp, sm, session_id) = setup_session().await;

        sm.add_message(&session_id, &user_msg("u1", "keep me", 100))
            .await
            .unwrap();
        sm.add_message(&session_id, &assistant_msg("a1", "kept reply", 101))
            .await
            .unwrap();
        sm.add_message(&session_id, &user_msg("u2", "trash me", 102))
            .await
            .unwrap();
        sm.add_message(&session_id, &assistant_msg("a2", "trashed reply", 103))
            .await
            .unwrap();

        sm.truncate_conversation(&session_id, 102).await.unwrap();

        let page = sm
            .export_session_paged(&session_id, 10, None)
            .await
            .unwrap();
        assert_eq!(message_ids(&page.data), vec!["u1", "a1"]);
        assert_eq!(page.total_messages, 2);
        assert_eq!(page.client_prompt_count, Some(1));
        assert!(!page.has_more);
    }

    fn honk_client_prompts_count(full_export_json: &str) -> u64 {
        let val: serde_json::Value = serde_json::from_str(full_export_json).unwrap();
        val["conversation"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|msg| {
                if msg.get("role").and_then(|r| r.as_str()) != Some("user") {
                    return false;
                }
                if let Some(meta) = msg.get("metadata") {
                    if meta.get("userVisible").and_then(|v| v.as_bool()) == Some(false) {
                        return false;
                    }
                    if meta.get("steer").and_then(|v| v.as_bool()) == Some(true) {
                        return false;
                    }
                }
                let Some(content) = msg.get("content").and_then(|c| c.as_array()) else {
                    return false;
                };
                !content.iter().any(|block| {
                    matches!(
                        block.get("type").and_then(|t| t.as_str()),
                        Some("toolResponse" | "toolResult")
                    ) || block.get("toolResponse").is_some_and(|v| !v.is_null())
                        || block.get("toolResult").is_some_and(|v| !v.is_null())
                })
            })
            .count() as u64
    }

    #[tokio::test]
    async fn test_client_prompt_count_exactness() {
        let (_tmp, sm, session_id) = setup_session().await;

        // 1: ordinary user prompt
        sm.add_message(&session_id, &user_msg("u1", "hello", 100))
            .await
            .unwrap();
        // 2: user prompt whose text mentions "toolResponse" and "toolResult"
        sm.add_message(
            &session_id,
            &user_msg(
                "u2",
                "Explain how toolResponse and toolResult blocks are serialized.",
                101,
            ),
        )
        .await
        .unwrap();
        // Not counted: tool response
        sm.add_message(&session_id, &tool_request_msg("tr1", "call-1", 102))
            .await
            .unwrap();
        sm.add_message(&session_id, &tool_response_msg("tres1", "call-1", 102))
            .await
            .unwrap();
        // Not counted: steer
        let mut steer = user_msg("steer1", "redirect", 103);
        steer.metadata.steer = true;
        sm.add_message(&session_id, &steer).await.unwrap();
        // Not counted: agent-only (userVisible: false)
        sm.add_message(
            &session_id,
            &user_msg("agent1", "internal", 104).with_visibility(false, true),
        )
        .await
        .unwrap();
        // Not counted: assistant message
        sm.add_message(&session_id, &assistant_msg("a1", "reply", 105))
            .await
            .unwrap();

        // 3: legacy snake_case user_visible: false falls back to MessageMetadata::default() (visible) in full export
        let pool = sm.storage().pool().await.unwrap();
        let legacy_content = serde_json::to_string(&vec![MessageContent::text("legacy")]).unwrap();
        let legacy_meta = json!({ "user_visible": false, "agent_visible": true }).to_string();
        sqlx::query(
            "INSERT INTO messages (session_id, role, content_json, created_timestamp, metadata_json, message_id) \
             VALUES (?, 'user', ?, 106, ?, 'legacy1')",
        )
        .bind(&session_id)
        .bind(legacy_content)
        .bind(legacy_meta)
        .execute(pool)
        .await
        .unwrap();

        // 4: malformed metadata_json falls back to MessageMetadata::default() (visible, non-steer) in full export
        let bad_meta_content =
            serde_json::to_string(&vec![MessageContent::text("bad meta")]).unwrap();
        sqlx::query(
            "INSERT INTO messages (session_id, role, content_json, created_timestamp, metadata_json, message_id) \
             VALUES (?, 'user', ?, 107, '{not-json', 'badmeta1')",
        )
        .bind(&session_id)
        .bind(bad_meta_content)
        .execute(pool)
        .await
        .unwrap();

        let full_json = sm.export_session(&session_id).await.unwrap();
        let full_session = parse_exported_session(&full_json);
        let page = sm.export_session_paged(&session_id, 2, None).await.unwrap();
        assert_eq!(page.total_messages, 9);
        assert_eq!(page.client_prompt_count, Some(4));
        assert_eq!(
            page.client_prompt_count,
            Some(honk_client_prompts_count(&full_json))
        );
        // Visible count (userVisible != 0): all except agent1 = 8
        assert_eq!(parse_exported_session(&page.data).message_count, 8);
        assert_eq!(
            parse_exported_session(&page.data).message_count,
            full_session.message_count
        );

        let older = sm
            .export_session_paged(&session_id, 2, page.next_before.as_deref())
            .await
            .unwrap();
        assert_eq!(older.total_messages, 9);
        assert_eq!(older.client_prompt_count, None);
        assert_eq!(parse_exported_session(&older.data).message_count, 9);
    }

    #[tokio::test]
    async fn test_keyset_query_uses_index() {
        use sqlx::Row;

        let (_tmp, sm, _session_id) = setup_session().await;
        let pool = sm.storage().pool().await.unwrap();

        let plan_rows = sqlx::query(
            "EXPLAIN QUERY PLAN \
             SELECT id, role, content_json, created_timestamp, metadata_json, message_id \
             FROM messages \
             WHERE session_id = ? AND (created_timestamp, id) < (?, ?) \
             ORDER BY created_timestamp DESC, id DESC \
             LIMIT ?",
        )
        .bind("s")
        .bind(100i64)
        .bind(10i64)
        .bind(50i64)
        .fetch_all(pool)
        .await
        .unwrap();

        let plan_text: String = plan_rows
            .iter()
            .map(|row| row.get::<String, _>("detail"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            plan_text.contains("idx_messages_session_created"),
            "keyset slice should use idx_messages_session_created, got: {plan_text}"
        );
    }

    async fn bulk_insert_turns(
        pool: &Pool<Sqlite>,
        session_id: &str,
        turns: usize,
        payload: &str,
    ) -> Vec<String> {
        let user_template =
            serde_json::to_string(&user_msg("id", &format!("prompt {payload}"), 0).content)
                .unwrap();
        let tr_template = serde_json::to_string(
            &Message::assistant()
                .with_tool_request(
                    "__CALL_ID__",
                    Ok(
                        rmcp::model::CallToolRequestParams::new("shell").with_arguments(
                            serde_json::json!({ "cmd": payload })
                                .as_object()
                                .unwrap()
                                .clone(),
                        ),
                    ),
                )
                .content,
        )
        .unwrap();
        let tres_template = serde_json::to_string(
            &Message::user()
                .with_tool_response(
                    "__CALL_ID__",
                    Ok(CallToolResult::success(vec![
                        rmcp::model::ContentBlock::text(payload),
                    ])),
                )
                .content,
        )
        .unwrap();
        let assistant_template =
            serde_json::to_string(&assistant_msg("id", &format!("reply {payload}"), 0).content)
                .unwrap();
        let metadata_json =
            serde_json::to_string(&crate::conversation::message::MessageMetadata::default())
                .unwrap();

        let mut expected_ids = Vec::with_capacity(turns * 4);
        let mut tx = pool.begin().await.unwrap();
        for t in 0..turns {
            let base_ts = 1_000 + (t as i64) * 4;
            let call_id = format!("call-{t}");
            let u_id = format!("t{t}_u");
            let tr_id = format!("t{t}_tr");
            let tres_id = format!("t{t}_tres");
            let a_id = format!("t{t}_a");

            let tr_content = tr_template.replace("__CALL_ID__", &call_id);
            let tres_content = tres_template.replace("__CALL_ID__", &call_id);

            let rows = [
                (u_id.as_str(), "user", user_template.as_str(), base_ts),
                (
                    tr_id.as_str(),
                    "assistant",
                    tr_content.as_str(),
                    base_ts + 1,
                ),
                (tres_id.as_str(), "user", tres_content.as_str(), base_ts + 2),
                (
                    a_id.as_str(),
                    "assistant",
                    assistant_template.as_str(),
                    base_ts + 3,
                ),
            ];
            for (msg_id, role, content_json, ts) in rows {
                sqlx::query(
                    "INSERT INTO messages (session_id, role, content_json, created_timestamp, metadata_json, message_id) \
                     VALUES (?, ?, ?, ?, ?, ?)",
                )
                .bind(session_id)
                .bind(role)
                .bind(content_json)
                .bind(ts)
                .bind(&metadata_json)
                .bind(msg_id)
                .execute(&mut *tx)
                .await
                .unwrap();
                expected_ids.push(msg_id.to_string());
            }
        }
        tx.commit().await.unwrap();
        expected_ids
    }

    #[tokio::test]
    async fn test_large_synthetic_session_scaling_and_round_trip() {
        let temp_dir = TempDir::new().unwrap();
        let sm = SessionManager::new(temp_dir.path().to_path_buf());
        let large = sm
            .create_session(
                temp_dir.path().to_path_buf(),
                "Large session".to_string(),
                SessionType::User,
                Default::default(),
            )
            .await
            .unwrap();
        let round_trip = sm
            .create_session(
                temp_dir.path().to_path_buf(),
                "Round-trip session".to_string(),
                SessionType::User,
                Default::default(),
            )
            .await
            .unwrap();

        let pool = sm.storage().pool().await.unwrap();
        let payload = "x".repeat(2048);

        let large_ids = bulk_insert_turns(pool, &large.id, 2000, &payload).await;
        let round_trip_ids = bulk_insert_turns(pool, &round_trip.id, 150, &payload).await;

        let large_tail = sm.export_session_paged(&large.id, 40, None).await.unwrap();
        assert_eq!(large_tail.total_messages, 8000);
        assert_eq!(large_tail.client_prompt_count, Some(2000));
        assert!(large_tail.has_more);
        assert!(large_tail.next_before.is_some());
        assert_eq!(message_ids(&large_tail.data), large_ids[7960..]);

        let large_before = sm
            .export_session_paged(&large.id, 40, large_tail.next_before.as_deref())
            .await
            .unwrap();
        assert!(large_before.has_more);
        assert_eq!(large_before.total_messages, 8000);
        assert_eq!(large_before.client_prompt_count, None);
        assert_eq!(message_ids(&large_before.data), large_ids[7920..7960]);

        let full = sm.export_session(&round_trip.id).await.unwrap();
        let (collected_ids, pages) = collect_all_pages(&sm, &round_trip.id, 200).await;
        assert_eq!(collected_ids, round_trip_ids);
        assert_eq!(pages.len(), 3);
        assert_eq!(pages[0].total_messages, 600);
        assert_eq!(pages[0].client_prompt_count, Some(150));

        let mut reconstructed = parse_exported_session(&pages[0].data);
        let mut all_messages = Vec::with_capacity(600);
        for page in pages.iter().rev() {
            all_messages.extend(
                parse_exported_session(&page.data)
                    .conversation
                    .unwrap()
                    .messages()
                    .iter()
                    .cloned(),
            );
        }
        reconstructed.conversation = Some(Conversation::new_unvalidated(all_messages));
        let reconstructed_json = serde_json::to_string_pretty(&reconstructed).unwrap();
        assert_eq!(reconstructed_json, full);
    }
}

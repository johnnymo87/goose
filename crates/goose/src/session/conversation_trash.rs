// Modified by Jonathan Mohrbacher, 2026: soft-delete conversation trash and single-turn trash_turn (honk /undo).
//! Rows removed from `messages` move to `message_trash` instead of being deleted, grouped
//! in a `message_trash_batches` row per removal, and can be put back with their original
//! row ids. The tables live outside the schema-version ladder (`CREATE TABLE IF NOT
//! EXISTS` at startup) so a fork-numbered migration can never shadow a future upstream
//! one.

use crate::config::Config;
use crate::conversation::message::{Message, MessageContent, MessageMetadata};
use anyhow::Result;
use oi_kit_agent::final_output::FINAL_OUTPUT_CONTINUATION_MESSAGE;
use rmcp::model::Role;
use serde::Serialize;
use sqlx::{AssertSqlSafe, Pool, Sqlite, Transaction};
use std::collections::HashSet;

pub const TRASH_RETENTION_DAYS_KEY: &str = "GOOSE_TRASH_RETENTION_DAYS";
const DEFAULT_RETENTION_DAYS: i64 = 30;
const DAY_MS: i64 = 86_400_000;
const LABEL_CHARS: usize = 200;
const ID_CHUNK: usize = 500;
const PURGE_BATCHES_PER_TX: i64 = 20;
const PURGE_BATCHES_ON_INSERT: i64 = 5;

pub const REASON_UNDO: &str = "undo";
pub const REASON_TRUNCATE: &str = "truncate";
pub const REASON_TRUNCATE_FROM_MESSAGE: &str = "truncate_from_message";
pub const REASON_REPLACE: &str = "replace";
pub const REASON_CLEAR: &str = "clear";

/// A refusal whose `kind` clients branch on.
#[derive(Debug, thiserror::Error)]
pub enum TrashError {
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    NotTurnStart(String),
    #[error("{0}")]
    Compaction(String),
    #[error("{0}")]
    ToolPair(String),
    #[error("{0}")]
    AlreadyRestored(String),
    #[error("{0}")]
    Conflict(String),
}

impl TrashError {
    pub fn kind(&self) -> &'static str {
        match self {
            TrashError::NotFound(_) => "not_found",
            TrashError::NotTurnStart(_) => "not_turn_start",
            TrashError::Compaction(_) => "compaction",
            TrashError::ToolPair(_) => "tool_pair",
            TrashError::AlreadyRestored(_) => "already_restored",
            TrashError::Conflict(_) => "conflict",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TrashTurnSummary {
    pub batch_id: Option<String>,
    pub row_count: usize,
    pub first_message_id: String,
    pub last_message_id: Option<String>,
    pub kickoff_text: String,
    pub steer_count: usize,
    pub steer_texts: Vec<String>,
    pub later_turn_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RestoreSummary {
    pub restored: usize,
    pub skipped: usize,
    pub reordered: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, sqlx::FromRow)]
pub struct TrashBatch {
    pub batch_id: String,
    pub reason: String,
    pub first_message_id: Option<String>,
    pub label: String,
    pub row_count: i64,
    pub deleted_at_ms: i64,
    pub restored_at_ms: Option<i64>,
    pub expires_at_ms: i64,
}

const BATCH_COLUMNS: &str = "batch_id, reason, first_message_id, label, row_count, deleted_at_ms, restored_at_ms, expires_at_ms";

/// One `messages` row, columns copied verbatim so a restore is byte-identical.
#[derive(Debug, Clone, sqlx::FromRow)]
struct StoredRow {
    id: i64,
    message_id: Option<String>,
    role: String,
    content_json: String,
    created_timestamp: i64,
    timestamp: Option<String>,
    tokens: Option<i64>,
    metadata_json: Option<String>,
}

const ROW_COLUMNS: &str =
    "id, message_id, role, content_json, created_timestamp, timestamp, tokens, metadata_json";

impl StoredRow {
    fn message(&self) -> Option<Message> {
        let role = match self.role.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            _ => return None,
        };
        let content = serde_json::from_str(&self.content_json).ok()?;
        let metadata: MessageMetadata = self
            .metadata_json
            .as_deref()
            .and_then(|json| serde_json::from_str(json).ok())
            .unwrap_or_default();
        let mut message = Message::new(role, self.created_timestamp, content);
        message.metadata = metadata;
        if let Some(id) = &self.message_id {
            message = message.with_id(id.clone());
        }
        Some(message)
    }

    fn has_compaction_marker(&self) -> bool {
        let Some(metadata) = self
            .metadata_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
        else {
            return false;
        };
        metadata.get("compactionSummary").and_then(|v| v.as_bool()) == Some(true)
            || metadata
                .get("operations")
                .and_then(|ops| ops.get("rolling_memory"))
                .and_then(|rm| rm.as_object())
                .is_some_and(|rm| rm.contains_key("folded") || rm.contains_key("part"))
    }
}

/// Where a single turn starts: a prompt from outside the run. Tool results, steers,
/// turn-context rows, compaction summaries, agent-only rows and the final-output nudge
/// (stored user-visible before 2026-11-19) belong to the run they arrive in. Unlike
/// `rolling::is_genuine_prompt` this does not require agent visibility: a prompt that
/// compaction archived still bounds its turn.
pub fn is_turn_kickoff(message: &Message) -> bool {
    message.role == Role::User
        && !message.is_tool_response()
        && message.is_user_visible()
        && !message.metadata.steer
        && !message.is_turn_context()
        && !message.is_compaction_summary()
        && message.as_concat_text() != FINAL_OUTPUT_CONTINUATION_MESSAGE
}

fn row_is_kickoff(row: &StoredRow) -> bool {
    row.message()
        .is_some_and(|message| is_turn_kickoff(&message))
}

fn label_of(text: &str) -> String {
    text.chars().take(LABEL_CHARS).collect()
}

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

fn retention_days() -> i64 {
    Config::global()
        .get_param::<i64>(TRASH_RETENTION_DAYS_KEY)
        .ok()
        .filter(|days| *days >= 0)
        .unwrap_or(DEFAULT_RETENTION_DAYS)
}

pub(crate) async fn create_tables(pool: &Pool<Sqlite>) -> Result<()> {
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
    for statement in [
        r#"CREATE TABLE IF NOT EXISTS message_trash_batches (
            batch_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            reason TEXT NOT NULL,
            first_message_id TEXT,
            label TEXT NOT NULL DEFAULT '',
            row_count INTEGER NOT NULL,
            deleted_at_ms INTEGER NOT NULL,
            restored_at_ms INTEGER,
            expires_at_ms INTEGER NOT NULL
        )"#,
        "CREATE INDEX IF NOT EXISTS idx_trash_batches_session ON message_trash_batches(session_id, deleted_at_ms DESC)",
        "CREATE INDEX IF NOT EXISTS idx_trash_batches_expires ON message_trash_batches(expires_at_ms)",
        r#"CREATE TABLE IF NOT EXISTS message_trash (
            trash_row_id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            original_id INTEGER NOT NULL,
            message_id TEXT,
            role TEXT NOT NULL,
            content_json TEXT NOT NULL,
            created_timestamp INTEGER NOT NULL,
            timestamp TEXT,
            tokens INTEGER,
            metadata_json TEXT
        )"#,
        "CREATE INDEX IF NOT EXISTS idx_trash_rows_batch ON message_trash(session_id, batch_id, original_id)",
        "CREATE INDEX IF NOT EXISTS idx_trash_rows_batch_id ON message_trash(batch_id)",
    ] {
        sqlx::query(statement).execute(&mut *tx).await?;
    }
    tx.commit().await?;
    Ok(())
}

/// Moves the given `messages` rows of a session into one new trash batch. Returns the
/// batch id, or None when there was nothing to move.
pub(crate) async fn move_rows(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    row_ids: &[i64],
    reason: &str,
    first_message_id: Option<&str>,
    label: &str,
) -> Result<Option<String>> {
    if row_ids.is_empty() {
        return Ok(None);
    }
    purge_expired_in(tx, now_ms(), PURGE_BATCHES_ON_INSERT).await?;

    let label = if label.is_empty() {
        first_visible_text(tx, session_id, row_ids).await?
    } else {
        label.to_string()
    };
    let deleted_at_ms = now_ms();
    let batch_id = format!("trash_{}", uuid::Uuid::new_v4());
    sqlx::query(
        "INSERT INTO message_trash_batches (batch_id, session_id, reason, first_message_id, label, row_count, deleted_at_ms, expires_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(&batch_id)
    .bind(session_id)
    .bind(reason)
    .bind(first_message_id)
    .bind(label_of(&label))
    .bind(row_ids.len() as i64)
    .bind(deleted_at_ms)
    .bind(deleted_at_ms.saturating_add(retention_days().saturating_mul(DAY_MS)))
    .execute(&mut **tx)
    .await?;

    for chunk in row_ids.chunks(ID_CHUNK) {
        let placeholders = vec!["?"; chunk.len()].join(", ");
        let insert = format!(
            "INSERT INTO message_trash (batch_id, session_id, original_id, message_id, role, content_json, created_timestamp, timestamp, tokens, metadata_json) \
             SELECT ?, session_id, id, message_id, role, content_json, created_timestamp, timestamp, tokens, metadata_json \
             FROM messages WHERE session_id = ? AND id IN ({placeholders}) ORDER BY id"
        );
        let mut query = sqlx::query(AssertSqlSafe(insert))
            .bind(&batch_id)
            .bind(session_id);
        for id in chunk {
            query = query.bind(id);
        }
        query.execute(&mut **tx).await?;

        let delete =
            format!("DELETE FROM messages WHERE session_id = ? AND id IN ({placeholders})");
        let mut query = sqlx::query(AssertSqlSafe(delete)).bind(session_id);
        for id in chunk {
            query = query.bind(id);
        }
        query.execute(&mut **tx).await?;
    }
    Ok(Some(batch_id))
}

async fn first_visible_text(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    row_ids: &[i64],
) -> Result<String> {
    for chunk in row_ids.chunks(ID_CHUNK) {
        let placeholders = vec!["?"; chunk.len()].join(", ");
        let select = format!(
            "SELECT {ROW_COLUMNS} FROM messages WHERE session_id = ? AND id IN ({placeholders}) ORDER BY created_timestamp, id"
        );
        let mut query = sqlx::query_as::<_, StoredRow>(AssertSqlSafe(select)).bind(session_id);
        for id in chunk {
            query = query.bind(id);
        }
        let text = query
            .fetch_all(&mut **tx)
            .await?
            .iter()
            .filter_map(StoredRow::message)
            .find(|message| message.is_user_visible() && !message.as_concat_text().is_empty())
            .map(|message| message.as_concat_text());
        if let Some(text) = text {
            return Ok(text);
        }
    }
    Ok(String::new())
}

pub(crate) async fn delete_session_trash(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
) -> Result<()> {
    sqlx::query("DELETE FROM message_trash WHERE session_id = ?")
        .bind(session_id)
        .execute(&mut **tx)
        .await?;
    sqlx::query("DELETE FROM message_trash_batches WHERE session_id = ?")
        .bind(session_id)
        .execute(&mut **tx)
        .await?;
    Ok(())
}

/// The session's current usage described the last provider call, whose context no
/// longer matches the stored conversation; auto-compaction would act on it. Accumulated
/// totals are spend and stay.
pub(crate) async fn clear_current_usage(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
) -> Result<()> {
    sqlx::query(
        "UPDATE sessions SET input_tokens = NULL, output_tokens = NULL, total_tokens = NULL, cache_read_tokens = NULL, cache_write_tokens = NULL, updated_at = datetime('now') WHERE id = ?",
    )
    .bind(session_id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

async fn rows_from(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    created_timestamp: i64,
    id: i64,
) -> Result<Vec<StoredRow>> {
    let query = format!(
        "SELECT {ROW_COLUMNS} FROM messages WHERE session_id = ? AND (created_timestamp > ? OR (created_timestamp = ? AND id >= ?)) ORDER BY created_timestamp, id"
    );
    Ok(sqlx::query_as::<_, StoredRow>(AssertSqlSafe(query))
        .bind(session_id)
        .bind(created_timestamp)
        .bind(created_timestamp)
        .bind(id)
        .fetch_all(&mut **tx)
        .await?)
}

fn tool_ids(rows: &[StoredRow]) -> (HashSet<String>, HashSet<String>) {
    let mut requests = HashSet::new();
    let mut responses = HashSet::new();
    for message in rows.iter().filter_map(StoredRow::message) {
        for content in &message.content {
            match content {
                MessageContent::ToolRequest(request) => {
                    requests.insert(request.id.clone());
                }
                MessageContent::ToolResponse(response) => {
                    responses.insert(response.id.clone());
                }
                _ => {}
            }
        }
    }
    (requests, responses)
}

struct TurnPlan {
    summary: TrashTurnSummary,
    row_ids: Vec<i64>,
    tail: (Option<i64>, i64),
}

/// Rows at or after the target: the newest id and the count. Unchanged between planning
/// and moving means no write touched the turn or anything after it.
async fn tail_fingerprint(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    created_timestamp: i64,
    id: i64,
) -> Result<(Option<i64>, i64)> {
    Ok(sqlx::query_as::<_, (Option<i64>, i64)>(
        "SELECT MAX(id), COUNT(*) FROM messages WHERE session_id = ? AND (created_timestamp > ? OR (created_timestamp = ? AND id >= ?))",
    )
    .bind(session_id)
    .bind(created_timestamp)
    .bind(created_timestamp)
    .bind(id)
    .fetch_one(&mut **tx)
    .await?)
}

async fn find_message(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    message_id: &str,
) -> Result<(i64, i64)> {
    Ok(sqlx::query_as::<_, (i64, i64)>(
        "SELECT id, created_timestamp FROM messages WHERE session_id = ? AND message_id = ? ORDER BY created_timestamp, id LIMIT 1",
    )
    .bind(session_id)
    .bind(message_id)
    .fetch_optional(&mut **tx)
    .await?
    .ok_or_else(|| {
        TrashError::NotFound(format!("no message {message_id} in session {session_id}"))
    })?)
}

async fn plan_turn(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    message_id: &str,
) -> Result<((i64, i64), TurnPlan)> {
    let target = find_message(tx, session_id, message_id).await?;
    let rows = rows_from(tx, session_id, target.1, target.0).await?;
    let kickoff = rows.first().and_then(StoredRow::message).ok_or_else(|| {
        TrashError::NotFound(format!("no message {message_id} in session {session_id}"))
    })?;
    if !is_turn_kickoff(&kickoff) {
        return Err(TrashError::NotTurnStart(format!(
            "message {message_id} does not start a turn (tool result, steer, turn context, compaction summary or agent-only message)"
        ))
        .into());
    }
    if rows.iter().any(StoredRow::has_compaction_marker) {
        return Err(TrashError::Compaction(format!(
            "the conversation was compacted at or after message {message_id}; its summary may describe this turn"
        ))
        .into());
    }

    let end = rows
        .iter()
        .skip(1)
        .position(row_is_kickoff)
        .map_or(rows.len(), |offset| offset + 1);
    let (slice, later) = rows.split_at(end);

    let (slice_requests, slice_responses) = tool_ids(slice);
    let (_, later_responses) = tool_ids(later);
    if slice_responses
        .iter()
        .any(|id| !slice_requests.contains(id))
        || slice_requests.iter().any(|id| later_responses.contains(id))
    {
        return Err(TrashError::ToolPair(format!(
            "a tool call and its result straddle the end of the turn started by {message_id}"
        ))
        .into());
    }

    let steer_texts: Vec<String> = slice
        .iter()
        .filter_map(StoredRow::message)
        .filter(|message| message.metadata.steer)
        .map(|message| message.as_concat_text())
        .collect();
    let summary = TrashTurnSummary {
        batch_id: None,
        row_count: slice.len(),
        first_message_id: message_id.to_string(),
        last_message_id: slice.last().and_then(|row| row.message_id.clone()),
        steer_count: steer_texts.len(),
        steer_texts,
        later_turn_count: later.iter().filter(|row| row_is_kickoff(row)).count(),
        kickoff_text: kickoff.as_concat_text(),
    };
    let tail = (rows.iter().map(|row| row.id).max(), rows.len() as i64);
    let row_ids = slice.iter().map(|row| row.id).collect();
    Ok((
        target,
        TurnPlan {
            summary,
            row_ids,
            tail,
        },
    ))
}

const TRASH_TURN_ATTEMPTS: usize = 3;

/// Moves the turn that `message_id` started — that row up to, not including, the next
/// turn kickoff — into the trash. With `dry_run` the checks run and nothing changes.
/// The turn is planned in a read transaction so parsing never holds the write lock; the
/// write transaction re-checks that nothing at or after the turn changed meanwhile.
pub(crate) async fn trash_turn(
    pool: &Pool<Sqlite>,
    session_id: &str,
    message_id: &str,
    dry_run: bool,
) -> Result<TrashTurnSummary> {
    for _ in 0..TRASH_TURN_ATTEMPTS {
        let mut read = pool.begin().await?;
        let (target, plan) = plan_turn(&mut read, session_id, message_id).await?;
        read.commit().await?;
        if dry_run {
            return Ok(plan.summary);
        }

        let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
        if find_message(&mut tx, session_id, message_id).await? != target
            || tail_fingerprint(&mut tx, session_id, target.1, target.0).await? != plan.tail
        {
            tx.rollback().await?;
            continue;
        }
        let mut summary = plan.summary;
        summary.batch_id = move_rows(
            &mut tx,
            session_id,
            &plan.row_ids,
            REASON_UNDO,
            Some(message_id),
            &summary.kickoff_text,
        )
        .await?;
        clear_current_usage(&mut tx, session_id).await?;
        tx.commit().await?;
        return Ok(summary);
    }
    anyhow::bail!("session {session_id} kept changing while trashing message {message_id}")
}

async fn batch_in(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    batch_id: &str,
) -> Result<TrashBatch> {
    let query = format!(
        "SELECT {BATCH_COLUMNS} FROM message_trash_batches WHERE session_id = ? AND batch_id = ?"
    );
    Ok(sqlx::query_as::<_, TrashBatch>(AssertSqlSafe(query))
        .bind(session_id)
        .bind(batch_id)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or_else(|| {
            TrashError::NotFound(format!("no trash batch {batch_id} in session {session_id}"))
        })?)
}

async fn trashed_rows(
    tx: &mut Transaction<'_, Sqlite>,
    session_id: &str,
    batch_id: &str,
) -> Result<Vec<StoredRow>> {
    Ok(sqlx::query_as::<_, StoredRow>(
        "SELECT original_id AS id, message_id, role, content_json, created_timestamp, timestamp, tokens, metadata_json FROM message_trash WHERE session_id = ? AND batch_id = ? ORDER BY original_id",
    )
    .bind(session_id)
    .bind(batch_id)
    .fetch_all(&mut **tx)
    .await?)
}

/// Puts a batch back under its original row ids, so it sorts where it was even if later
/// turns arrived. AUTOINCREMENT never reissues an id, so a row already at its own id with
/// its own message id is already back and skipped. Anything else in the way (the message
/// id present as a different row, a compaction after the batch) refuses the whole restore
/// and leaves the batch in the trash.
pub(crate) async fn restore(
    pool: &Pool<Sqlite>,
    session_id: &str,
    batch_id: &str,
) -> Result<RestoreSummary> {
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
    let batch = batch_in(&mut tx, session_id, batch_id).await?;
    if batch.restored_at_ms.is_some() {
        return Err(TrashError::AlreadyRestored(format!(
            "trash batch {batch_id} was already restored"
        ))
        .into());
    }
    let session_exists =
        sqlx::query_scalar::<_, bool>("SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?)")
            .bind(session_id)
            .fetch_one(&mut *tx)
            .await?;
    if !session_exists {
        return Err(TrashError::NotFound(format!("session {session_id} not found")).into());
    }

    let rows = trashed_rows(&mut tx, session_id, batch_id).await?;
    if let Some(first) = rows
        .iter()
        .min_by_key(|row| (row.created_timestamp, row.id))
    {
        let after = rows_from(&mut tx, session_id, first.created_timestamp, first.id).await?;
        if after.iter().any(StoredRow::has_compaction_marker) {
            return Err(TrashError::Compaction(format!(
                "the conversation was compacted after trash batch {batch_id} was taken; its summary never saw it"
            ))
            .into());
        }
    }

    let mut summary = RestoreSummary {
        restored: 0,
        skipped: 0,
        reordered: false,
    };
    let mut to_insert = Vec::new();
    for row in rows {
        let at_id = sqlx::query_as::<_, (String, Option<String>)>(
            "SELECT session_id, message_id FROM messages WHERE id = ?",
        )
        .bind(row.id)
        .fetch_optional(&mut *tx)
        .await?;
        match at_id {
            Some((owner, existing)) if owner == session_id && existing == row.message_id => {
                summary.skipped += 1;
                continue;
            }
            Some(_) => {
                return Err(TrashError::Conflict(format!(
                    "row {} of trash batch {batch_id} is occupied by another message",
                    row.id
                ))
                .into());
            }
            None => {}
        }
        if let Some(message_id) = &row.message_id {
            let present = sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT 1 FROM messages WHERE session_id = ? AND message_id = ?)",
            )
            .bind(session_id)
            .bind(message_id)
            .fetch_one(&mut *tx)
            .await?;
            if present {
                return Err(TrashError::Conflict(format!(
                    "message {message_id} from trash batch {batch_id} is already in the conversation as a different row"
                ))
                .into());
            }
        }
        to_insert.push(row);
    }
    for row in to_insert {
        sqlx::query(
            "INSERT INTO messages (id, message_id, session_id, role, content_json, created_timestamp, timestamp, tokens, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(row.id)
        .bind(&row.message_id)
        .bind(session_id)
        .bind(&row.role)
        .bind(&row.content_json)
        .bind(row.created_timestamp)
        .bind(&row.timestamp)
        .bind(row.tokens)
        .bind(&row.metadata_json)
        .execute(&mut *tx)
        .await?;
        summary.restored += 1;
    }

    sqlx::query("DELETE FROM message_trash WHERE session_id = ? AND batch_id = ?")
        .bind(session_id)
        .bind(batch_id)
        .execute(&mut *tx)
        .await?;
    sqlx::query("UPDATE message_trash_batches SET restored_at_ms = ? WHERE batch_id = ?")
        .bind(now_ms())
        .bind(batch_id)
        .execute(&mut *tx)
        .await?;
    clear_current_usage(&mut tx, session_id).await?;
    tx.commit().await?;
    Ok(summary)
}

pub(crate) async fn list(
    pool: &Pool<Sqlite>,
    session_id: &str,
    include_restored: bool,
) -> Result<Vec<TrashBatch>> {
    let restored_filter = if include_restored {
        ""
    } else {
        " AND restored_at_ms IS NULL"
    };
    let query = format!(
        "SELECT {BATCH_COLUMNS} FROM message_trash_batches WHERE session_id = ?{restored_filter} ORDER BY deleted_at_ms DESC, rowid DESC"
    );
    Ok(sqlx::query_as::<_, TrashBatch>(AssertSqlSafe(query))
        .bind(session_id)
        .fetch_all(pool)
        .await?)
}

pub(crate) async fn get(
    pool: &Pool<Sqlite>,
    session_id: &str,
    batch_id: &str,
) -> Result<(TrashBatch, Vec<Message>)> {
    let mut tx = pool.begin().await?;
    let batch = batch_in(&mut tx, session_id, batch_id).await?;
    let messages = trashed_rows(&mut tx, session_id, batch_id)
        .await?
        .iter()
        .filter_map(StoredRow::message)
        .collect();
    tx.commit().await?;
    Ok((batch, messages))
}

async fn purge_expired_in(
    tx: &mut Transaction<'_, Sqlite>,
    now_ms: i64,
    max_batches: i64,
) -> Result<usize> {
    let expired = sqlx::query_scalar::<_, String>(
        "SELECT batch_id FROM message_trash_batches WHERE expires_at_ms <= ? ORDER BY expires_at_ms LIMIT ?",
    )
    .bind(now_ms)
    .bind(max_batches)
    .fetch_all(&mut **tx)
    .await?;
    for batch_id in &expired {
        sqlx::query("DELETE FROM message_trash WHERE batch_id = ?")
            .bind(batch_id)
            .execute(&mut **tx)
            .await?;
        sqlx::query("DELETE FROM message_trash_batches WHERE batch_id = ?")
            .bind(batch_id)
            .execute(&mut **tx)
            .await?;
    }
    Ok(expired.len())
}

/// Deletes expired batches a few at a time, one short transaction each, so a large
/// backlog never holds the write lock for long.
pub(crate) async fn purge_expired(pool: &Pool<Sqlite>, now_ms: i64) -> Result<usize> {
    let mut total = 0;
    loop {
        let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
        let purged = purge_expired_in(&mut tx, now_ms, PURGE_BATCHES_PER_TX).await?;
        tx.commit().await?;
        total += purged;
        if purged < PURGE_BATCHES_PER_TX as usize {
            return Ok(total);
        }
        tokio::task::yield_now().await;
    }
}

pub(crate) fn spawn_startup_purge(pool: Pool<Sqlite>) {
    tokio::spawn(async move {
        if let Err(error) = purge_expired(&pool, now_ms()).await {
            tracing::warn!("conversation trash purge failed: {error}");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GooseMode;
    use crate::conversation::Conversation;
    use crate::session::session_manager::SessionType;
    use crate::session::SessionManager;
    use oi_kit_providers::conversation::token_usage::Usage;
    use tempfile::TempDir;

    type Row = (
        i64,
        Option<String>,
        String,
        String,
        i64,
        Option<String>,
        Option<i64>,
        Option<String>,
    );

    struct Fixture {
        _dir: TempDir,
        sm: SessionManager,
        session_id: String,
    }

    impl Fixture {
        async fn new() -> Self {
            let dir = TempDir::new().unwrap();
            let sm = SessionManager::new(dir.path().to_path_buf());
            let session = sm
                .create_session(
                    dir.path().to_path_buf(),
                    "trash".to_string(),
                    SessionType::User,
                    GooseMode::default(),
                )
                .await
                .unwrap();
            Self {
                _dir: dir,
                sm,
                session_id: session.id,
            }
        }

        async fn pool(&self) -> &Pool<Sqlite> {
            self.sm.storage().pool().await.unwrap()
        }

        async fn add(&self, message: Message) {
            self.sm
                .add_message(&self.session_id, &message)
                .await
                .unwrap();
        }

        async fn rows(&self) -> Vec<Row> {
            let query = format!(
                "SELECT {ROW_COLUMNS} FROM messages WHERE session_id = ? ORDER BY created_timestamp, id"
            );
            sqlx::query_as::<_, Row>(AssertSqlSafe(query))
                .bind(&self.session_id)
                .fetch_all(self.pool().await)
                .await
                .unwrap()
        }

        async fn ids(&self) -> Vec<String> {
            self.rows()
                .await
                .into_iter()
                .map(|row| row.1.unwrap())
                .collect()
        }

        async fn trash_count(&self) -> (i64, i64) {
            let pool = self.pool().await;
            let batches = sqlx::query_scalar("SELECT COUNT(*) FROM message_trash_batches")
                .fetch_one(pool)
                .await
                .unwrap();
            let rows = sqlx::query_scalar("SELECT COUNT(*) FROM message_trash")
                .fetch_one(pool)
                .await
                .unwrap();
            (batches, rows)
        }

        async fn same_second(&self, created: i64) {
            sqlx::query("UPDATE messages SET created_timestamp = ? WHERE session_id = ?")
                .bind(created)
                .bind(&self.session_id)
                .execute(self.pool().await)
                .await
                .unwrap();
        }

        async fn trash_kind(&self, message_id: &str) -> &'static str {
            self.sm
                .trash_turn(&self.session_id, message_id, false)
                .await
                .unwrap_err()
                .downcast::<TrashError>()
                .unwrap()
                .kind()
        }
    }

    fn prompt(id: &str) -> Message {
        Message::user()
            .with_text(format!("prompt {id}"))
            .with_id(id)
    }

    fn reply(id: &str) -> Message {
        Message::assistant()
            .with_text(format!("reply {id}"))
            .with_id(id)
    }

    fn tool_call(id: &str, call: &str) -> Message {
        Message::assistant()
            .with_tool_request(call, Ok(rmcp::model::CallToolRequestParams::new("tool")))
            .with_id(id)
    }

    fn tool_result(id: &str, call: &str) -> Message {
        Message::user()
            .with_tool_response(
                call,
                Ok(rmcp::model::CallToolResult::success(vec![
                    rmcp::model::ContentBlock::text("ok"),
                ])),
            )
            .with_id(id)
    }

    /// p1 turn, then the p2 turn (steer, turn context, tool pair, agent-only nudge),
    /// then a swarm message turn p3.
    async fn three_turns(fx: &Fixture) {
        fx.add(prompt("p1")).await;
        fx.add(reply("r1")).await;
        fx.add(prompt("p2")).await;
        let mut turn_context = Message::user()
            .with_text("<turn-context/>")
            .with_id("tc2")
            .agent_only();
        turn_context.metadata.turn_context = true;
        fx.add(turn_context).await;
        fx.add(tool_call("call2", "c2")).await;
        fx.add(tool_result("result2", "c2")).await;
        fx.add(
            Message::user()
                .with_text("steer it")
                .with_id("steer2")
                .with_steer(),
        )
        .await;
        fx.add(
            Message::user()
                .with_text("continue")
                .with_id("nudge2")
                .agent_only(),
        )
        .await;
        fx.add(reply("r2")).await;
        fx.add(
            Message::user()
                .with_text("<swarm_message>hi</swarm_message>")
                .with_id("p3"),
        )
        .await;
        fx.add(reply("r3")).await;
    }

    #[tokio::test]
    async fn trash_turn_takes_one_turn_and_restore_is_byte_identical() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let before = fx.rows().await;

        let summary = fx.sm.trash_turn(&fx.session_id, "p2", false).await.unwrap();
        assert!(summary.batch_id.is_some());
        assert_eq!(summary.row_count, 7);
        assert_eq!(summary.first_message_id, "p2");
        assert_eq!(summary.last_message_id.as_deref(), Some("r2"));
        assert_eq!(summary.kickoff_text, "prompt p2");
        assert_eq!(summary.steer_count, 1);
        assert_eq!(summary.steer_texts, vec!["steer it".to_string()]);
        assert_eq!(summary.later_turn_count, 1);
        assert_eq!(fx.ids().await, vec!["p1", "r1", "p3", "r3"]);
        assert_eq!(fx.trash_count().await, (1, 7));

        let restored = fx
            .sm
            .restore_trash(&fx.session_id, summary.batch_id.as_deref().unwrap())
            .await
            .unwrap();
        assert_eq!(
            restored,
            RestoreSummary {
                restored: 7,
                skipped: 0,
                reordered: false
            }
        );
        assert_eq!(fx.rows().await, before);
        assert_eq!(fx.trash_count().await, (1, 0));
    }

    #[tokio::test]
    async fn trash_turn_last_turn_runs_to_end() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let summary = fx.sm.trash_turn(&fx.session_id, "p3", false).await.unwrap();
        assert_eq!(summary.row_count, 2);
        assert_eq!(summary.later_turn_count, 0);
        assert_eq!(fx.ids().await.len(), 9);
    }

    #[tokio::test]
    async fn restore_after_later_turns_lands_in_original_place() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let batch_id = fx
            .sm
            .trash_turn(&fx.session_id, "p3", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        fx.add(prompt("p4")).await;
        fx.add(reply("r4")).await;
        let later: Vec<Row> = fx.rows().await.into_iter().rev().take(2).collect();

        fx.sm
            .restore_trash(&fx.session_id, &batch_id)
            .await
            .unwrap();
        let ids = fx.ids().await;
        assert_eq!(&ids[ids.len() - 4..], ["p3", "r3", "p4", "r4"]);
        let now_later: Vec<Row> = fx.rows().await.into_iter().rev().take(2).collect();
        assert_eq!(later, now_later);
    }

    #[tokio::test]
    async fn same_second_order_survives_trash_and_restore() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        fx.same_second(1_700_000_000).await;
        let before = fx.rows().await;
        let batch_id = fx
            .sm
            .trash_turn(&fx.session_id, "p2", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        assert_eq!(fx.ids().await, vec!["p1", "r1", "p3", "r3"]);
        fx.sm
            .restore_trash(&fx.session_id, &batch_id)
            .await
            .unwrap();
        assert_eq!(fx.rows().await, before);
    }

    #[tokio::test]
    async fn restore_conflict_leaves_batch_untouched_and_refuses_twice() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let batch_id = fx
            .sm
            .trash_turn(&fx.session_id, "p3", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        fx.add(prompt("p3")).await;
        let before = fx.rows().await;
        assert_eq!(
            fx.sm
                .restore_trash(&fx.session_id, &batch_id)
                .await
                .unwrap_err()
                .downcast::<TrashError>()
                .unwrap()
                .kind(),
            "conflict"
        );
        assert_eq!(fx.rows().await, before);
        assert_eq!(fx.trash_count().await, (1, 2));

        sqlx::query("DELETE FROM messages WHERE message_id = 'p3'")
            .execute(fx.pool().await)
            .await
            .unwrap();
        let summary = fx
            .sm
            .restore_trash(&fx.session_id, &batch_id)
            .await
            .unwrap();
        assert_eq!((summary.restored, summary.skipped), (2, 0));
        let again = fx
            .sm
            .restore_trash(&fx.session_id, &batch_id)
            .await
            .unwrap_err()
            .downcast::<TrashError>()
            .unwrap();
        assert_eq!(again.kind(), "already_restored");
        let missing = fx
            .sm
            .restore_trash(&fx.session_id, "trash_nope")
            .await
            .unwrap_err()
            .downcast::<TrashError>()
            .unwrap();
        assert_eq!(missing.kind(), "not_found");
    }

    #[tokio::test]
    async fn restore_refuses_after_a_later_compaction() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let batch_id = fx
            .sm
            .trash_turn(&fx.session_id, "p2", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        let mut summary = Message::user()
            .with_text("summary")
            .with_id("summary")
            .agent_only();
        summary.metadata.compaction_summary = true;
        fx.add(summary).await;
        let error = fx
            .sm
            .restore_trash(&fx.session_id, &batch_id)
            .await
            .unwrap_err()
            .downcast::<TrashError>()
            .unwrap();
        assert_eq!(error.kind(), "compaction");
        assert_eq!(fx.trash_count().await, (1, 7));
    }

    #[tokio::test]
    async fn delete_session_removes_its_trash() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        fx.sm.trash_turn(&fx.session_id, "p3", false).await.unwrap();
        fx.sm.delete_session(&fx.session_id).await.unwrap();
        assert_eq!(fx.trash_count().await, (0, 0));
    }

    #[tokio::test]
    async fn final_output_nudge_does_not_start_a_turn() {
        let fx = Fixture::new().await;
        fx.add(prompt("p1")).await;
        fx.add(reply("r1")).await;
        fx.add(
            Message::user()
                .with_text(FINAL_OUTPUT_CONTINUATION_MESSAGE)
                .with_id("nudge"),
        )
        .await;
        fx.add(reply("r1b")).await;
        fx.add(prompt("p2")).await;
        assert_eq!(fx.trash_kind("nudge").await, "not_turn_start");
        let summary = fx.sm.trash_turn(&fx.session_id, "p1", true).await.unwrap();
        assert_eq!(summary.row_count, 4);
    }

    #[tokio::test]
    async fn dry_run_changes_nothing() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let before = fx.rows().await;
        let summary = fx.sm.trash_turn(&fx.session_id, "p2", true).await.unwrap();
        assert_eq!(summary.batch_id, None);
        assert_eq!(summary.row_count, 7);
        assert_eq!(fx.rows().await, before);
        assert_eq!(fx.trash_count().await, (0, 0));
    }

    #[tokio::test]
    async fn trash_turn_refusals() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        assert_eq!(fx.trash_kind("nope").await, "not_found");
        for mid_turn in ["r1", "tc2", "result2", "steer2", "nudge2"] {
            assert_eq!(
                fx.trash_kind(mid_turn).await,
                "not_turn_start",
                "{mid_turn}"
            );
        }
        assert_eq!(fx.trash_count().await, (0, 0));
    }

    #[tokio::test]
    async fn trash_turn_refuses_across_compaction() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let mut summary = Message::user()
            .with_text("summary")
            .with_id("summary")
            .agent_only();
        summary.metadata.compaction_summary = true;
        fx.add(summary).await;
        assert_eq!(fx.trash_kind("p3").await, "compaction");

        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let pool = fx.pool().await;
        sqlx::query(
            "UPDATE messages SET metadata_json = json_set(metadata_json, '$.operations', json('{\"rolling_memory\":{\"folded\":true}}')) WHERE message_id = 'r3'",
        )
        .execute(pool)
        .await
        .unwrap();
        assert_eq!(fx.trash_kind("p2").await, "compaction");

        // An abandoned rolling_memory request (no folded/part marker) must NOT block undo.
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let pool = fx.pool().await;
        sqlx::query(
            "UPDATE messages SET metadata_json = json_set(metadata_json, '$.operations', json('{\"rolling_memory\":{\"request\":{\"kickoffId\":\"p3\"}}}')) WHERE message_id = 'r3'",
        )
        .execute(pool)
        .await
        .unwrap();
        assert!(
            fx.sm
                .trash_turn(&fx.session_id, "p2", false)
                .await
                .is_ok(),
            "abandoned rolling_memory request must not block undo"
        );
    }

    #[tokio::test]
    async fn trash_turn_refuses_split_tool_pair() {
        let fx = Fixture::new().await;
        fx.add(prompt("p1")).await;
        fx.add(tool_call("call1", "c1")).await;
        fx.add(prompt("p2")).await;
        fx.add(tool_result("result1", "c1")).await;
        assert_eq!(fx.trash_kind("p1").await, "tool_pair");
        assert_eq!(fx.trash_kind("p2").await, "tool_pair");
    }

    #[tokio::test]
    async fn cancelled_tool_call_without_result_is_fine() {
        let fx = Fixture::new().await;
        fx.add(prompt("p1")).await;
        fx.add(tool_call("call1", "c1")).await;
        fx.add(prompt("p2")).await;
        assert_eq!(
            fx.sm
                .trash_turn(&fx.session_id, "p1", false)
                .await
                .unwrap()
                .row_count,
            2
        );
    }

    #[tokio::test]
    async fn trash_and_restore_clear_current_usage() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        fx.sm
            .update(&fx.session_id)
            .usage(Usage::new(Some(900), Some(100), Some(1000)))
            .accumulated_usage(Usage::new(Some(9000), Some(1000), Some(10000)))
            .apply()
            .await
            .unwrap();
        fx.sm.trash_turn(&fx.session_id, "p3", false).await.unwrap();
        let session = fx.sm.get_session(&fx.session_id, false).await.unwrap();
        assert_eq!(session.usage.total_tokens, None);
        assert_eq!(session.accumulated_usage.total_tokens, Some(10000));
    }

    #[tokio::test]
    async fn truncate_paths_move_rows_to_trash() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        assert!(fx
            .sm
            .truncate_conversation_from_message(&fx.session_id, "p3")
            .await
            .unwrap());
        let batches = fx.sm.list_trash(&fx.session_id, false).await.unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].reason, REASON_TRUNCATE_FROM_MESSAGE);
        assert_eq!(batches[0].first_message_id.as_deref(), Some("p3"));
        assert_eq!(batches[0].row_count, 2);
        assert_eq!(batches[0].label, "<swarm_message>hi</swarm_message>");

        let created = fx.rows().await[2].4;
        fx.sm
            .truncate_conversation(&fx.session_id, created)
            .await
            .unwrap();
        let batches = fx.sm.list_trash(&fx.session_id, false).await.unwrap();
        assert_eq!(batches.len(), 2);
        assert!(batches.iter().any(|b| b.reason == REASON_TRUNCATE));
        let (_, rows) = fx.trash_count().await;
        assert_eq!(rows as usize, 11 - fx.rows().await.len());
    }

    #[tokio::test]
    async fn replace_conversation_trashes_only_dropped_rows() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let conversation = fx
            .sm
            .get_session(&fx.session_id, true)
            .await
            .unwrap()
            .conversation
            .unwrap();
        let kept: Vec<Message> = conversation
            .messages()
            .iter()
            .filter(|m| m.id.as_deref() != Some("r1"))
            .cloned()
            .collect();
        fx.sm
            .replace_conversation(&fx.session_id, &Conversation::new_unvalidated(kept))
            .await
            .unwrap();
        let batches = fx.sm.list_trash(&fx.session_id, false).await.unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].reason, REASON_REPLACE);
        assert_eq!(batches[0].row_count, 1);
        let (_, messages) = fx
            .sm
            .get_trash(&fx.session_id, &batches[0].batch_id)
            .await
            .unwrap();
        assert_eq!(messages[0].id.as_deref(), Some("r1"));

        fx.sm
            .replace_conversation(&fx.session_id, &Conversation::default())
            .await
            .unwrap();
        let batches = fx.sm.list_trash(&fx.session_id, false).await.unwrap();
        assert_eq!(batches[0].reason, REASON_CLEAR);
        assert_eq!(batches[0].row_count, 10);
        assert!(fx.rows().await.is_empty());
    }

    #[tokio::test]
    async fn list_trash_is_newest_first_and_hides_restored() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let first = fx
            .sm
            .trash_turn(&fx.session_id, "p3", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        let second = fx
            .sm
            .trash_turn(&fx.session_id, "p2", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        let listed: Vec<String> = fx
            .sm
            .list_trash(&fx.session_id, false)
            .await
            .unwrap()
            .into_iter()
            .map(|b| b.batch_id)
            .collect();
        assert_eq!(listed, vec![second.clone(), first.clone()]);
        fx.sm.restore_trash(&fx.session_id, &second).await.unwrap();
        assert_eq!(
            fx.sm.list_trash(&fx.session_id, false).await.unwrap().len(),
            1
        );
        let all = fx.sm.list_trash(&fx.session_id, true).await.unwrap();
        assert_eq!(all.len(), 2);
        assert!(all[0].restored_at_ms.is_some());
    }

    #[tokio::test]
    async fn purge_removes_expired_batches_only() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        let old = fx
            .sm
            .trash_turn(&fx.session_id, "p3", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        let fresh = fx
            .sm
            .trash_turn(&fx.session_id, "p2", false)
            .await
            .unwrap()
            .batch_id
            .unwrap();
        let pool = fx.pool().await;
        sqlx::query("UPDATE message_trash_batches SET expires_at_ms = 1 WHERE batch_id = ?")
            .bind(&old)
            .execute(pool)
            .await
            .unwrap();
        assert_eq!(purge_expired(pool, now_ms()).await.unwrap(), 1);
        let listed = fx.sm.list_trash(&fx.session_id, true).await.unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].batch_id, fresh);
        assert_eq!(fx.trash_count().await, (1, 7));
    }

    #[tokio::test]
    async fn new_batches_expire_after_retention() {
        let fx = Fixture::new().await;
        three_turns(&fx).await;
        fx.sm.trash_turn(&fx.session_id, "p3", false).await.unwrap();
        let batch = &fx.sm.list_trash(&fx.session_id, false).await.unwrap()[0];
        assert_eq!(
            batch.expires_at_ms - batch.deleted_at_ms,
            DEFAULT_RETENTION_DAYS * DAY_MS
        );
    }

    #[tokio::test]
    async fn trash_columns_cover_messages_columns() {
        let fx = Fixture::new().await;
        let pool = fx.pool().await;
        let columns = |table: &'static str| async move {
            sqlx::query_scalar::<_, String>(AssertSqlSafe(format!(
                "SELECT name FROM pragma_table_info('{table}')"
            )))
            .fetch_all(pool)
            .await
            .unwrap()
        };
        let trash: HashSet<String> = columns("message_trash").await.into_iter().collect();
        for column in columns("messages").await {
            let mirrored = if column == "id" {
                "original_id".to_string()
            } else {
                column.clone()
            };
            assert!(
                trash.contains(&mirrored),
                "message_trash has no column for messages.{column}; add it to the trash and to move_rows/restore"
            );
        }
    }

    #[tokio::test]
    async fn trash_tables_are_created_without_a_schema_bump() {
        let fx = Fixture::new().await;
        let pool = fx.pool().await;
        create_tables(pool).await.unwrap();
        let version: i32 = sqlx::query_scalar("SELECT MAX(version) FROM schema_version")
            .fetch_one(pool)
            .await
            .unwrap();
        assert_eq!(
            version,
            crate::session::session_manager::CURRENT_SCHEMA_VERSION
        );
    }

    async fn dump_session(pool: &Pool<Sqlite>, session_id: &str) -> Vec<Row> {
        sqlx::query_as::<_, Row>(AssertSqlSafe(format!(
            "SELECT {ROW_COLUMNS} FROM messages WHERE session_id = ? ORDER BY created_timestamp, id"
        )))
        .bind(session_id)
        .fetch_all(pool)
        .await
        .unwrap()
    }

    /// Run against a COPY of a real sessions.db:
    /// `GOOSE_TRASH_TEST_DATA_DIR=<dir containing sessions/sessions.db> cargo test -p goose --lib real_db_copy -- --ignored`
    #[tokio::test]
    #[ignore]
    async fn real_db_copy_trash_and_restore_roundtrip() {
        let data_dir =
            std::env::var("GOOSE_TRASH_TEST_DATA_DIR").expect("set GOOSE_TRASH_TEST_DATA_DIR");
        let sm = SessionManager::new(data_dir.into());
        let pool = sm.storage().pool().await.unwrap();
        let version: i32 = sqlx::query_scalar("SELECT MAX(version) FROM schema_version")
            .fetch_one(pool)
            .await
            .unwrap();
        assert_eq!(
            version,
            crate::session::session_manager::CURRENT_SCHEMA_VERSION
        );

        let candidates = sqlx::query_as::<_, (String, String)>(
            "SELECT session_id, message_id FROM messages WHERE role = 'user' AND message_id IS NOT NULL AND COALESCE(json_extract(metadata_json, '$.userVisible'), 1) = 1 ORDER BY id DESC LIMIT 3000",
        )
        .fetch_all(pool)
        .await
        .unwrap();
        let mut kinds: std::collections::BTreeMap<String, usize> = Default::default();
        let mut roundtrips = 0;
        for (session_id, message_id) in candidates {
            match sm.trash_turn(&session_id, &message_id, true).await {
                Ok(summary) => {
                    *kinds.entry("ok".into()).or_default() += 1;
                    if roundtrips < 300 {
                        let before = dump_session(pool, &session_id).await;
                        let done = sm
                            .trash_turn(&session_id, &message_id, false)
                            .await
                            .unwrap();
                        assert_eq!(done.row_count, summary.row_count);
                        assert_eq!(
                            dump_session(pool, &session_id).await.len(),
                            before.len() - summary.row_count
                        );
                        let restored = sm
                            .restore_trash(&session_id, done.batch_id.as_deref().unwrap())
                            .await
                            .unwrap();
                        assert_eq!(restored.restored, summary.row_count);
                        assert!(!restored.reordered);
                        assert_eq!(dump_session(pool, &session_id).await, before);
                        roundtrips += 1;
                    }
                }
                Err(error) => {
                    let kind = error
                        .downcast::<TrashError>()
                        .map(|e| e.kind().to_string())
                        .unwrap_or_else(|e| format!("internal: {e}"));
                    *kinds.entry(kind).or_default() += 1;
                }
            }
        }
        println!("real db dry-run outcomes: {kinds:?}; roundtrips: {roundtrips}");
        assert!(roundtrips > 0);
        assert!(!kinds.keys().any(|k| k.starts_with("internal")));
    }
}

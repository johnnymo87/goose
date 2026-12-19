// Added by Jonathan Mohrbacher, 2026: FTS5/BM25 search over folded/compacted session history (agent_visible = false).

use std::collections::HashMap;

use anyhow::Result;
use chrono::{DateTime, TimeZone, Utc};
use rmcp::model::{ContentBlock, Role};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::SqlitePoolOptions;
use sqlx::{AssertSqlSafe, Pool, Sqlite};

use crate::conversation::message::MessageContent;

const MILLISECOND_TIMESTAMP_THRESHOLD: i64 = 100_000_000_000;

fn message_timestamp_to_datetime(timestamp: i64) -> Option<DateTime<Utc>> {
    let timestamp = if timestamp > MILLISECOND_TIMESTAMP_THRESHOLD {
        timestamp / 1000
    } else {
        timestamp
    };
    Utc.timestamp_opt(timestamp, 0).single()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionHistoryMatch {
    pub message_id: Option<String>,
    pub role: String,
    pub timestamp: DateTime<Utc>,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionHistorySearchResult {
    pub query: String,
    pub matches: Vec<SessionHistoryMatch>,
    pub formatted_output: String,
}

#[derive(Debug, Clone)]
pub struct ExtractedRow {
    pub message_id: Option<String>,
    pub role: String,
    pub created_timestamp: i64,
    pub body: String,
}

pub async fn has_folded_history(pool: &Pool<Sqlite>, session_id: &str) -> Result<bool> {
    let has_folded: bool = sqlx::query_scalar(
        r#"
        WITH active_hidden AS (
            SELECT h.value AS mid
            FROM messages req,
                 json_each(json_extract(req.metadata_json, '$.operations.rolling_memory.request.hiddenIds')) AS h
            WHERE req.session_id = ?1
              AND COALESCE(CASE WHEN json_valid(req.metadata_json) THEN json_extract(req.metadata_json, '$.agentVisible') END, 1) = 1
              AND json_type(req.metadata_json, '$.operations.rolling_memory.request.hiddenIds') = 'array'
        )
        SELECT EXISTS (
            SELECT 1 FROM messages c
            WHERE c.session_id = ?1
              AND json_valid(c.metadata_json)
              AND (
                  json_extract(c.metadata_json, '$.compactionSummary') = 1
                  OR json_extract(c.metadata_json, '$.operations.rolling_memory.part') = 'recall'
              )
        ) AND EXISTS (
            SELECT 1 FROM messages m
            WHERE m.session_id = ?1
              AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.agentVisible') END, 1) = 0
              AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.userVisible') END, 1) = 1
              AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.turnContext') END, 0) = 0
              AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.compactionSummary') END, 0) = 0
              AND (m.message_id IS NULL OR m.message_id NOT IN (SELECT mid FROM active_hidden WHERE mid IS NOT NULL))
        )
        "#,
    )
    .bind(session_id)
    .fetch_one(pool)
    .await
    .unwrap_or(false);

    Ok(has_folded)
}

fn extract_searchable_text(content_vec: Vec<MessageContent>) -> String {
    let agent_visible_content: Vec<MessageContent> = content_vec
        .into_iter()
        .filter_map(|c| c.filter_for_audience(Role::Assistant))
        .collect();

    let mut parts = Vec::new();
    for content in agent_visible_content {
        match content {
            MessageContent::Text(tc) => {
                if !tc.text.trim().is_empty() {
                    parts.push(tc.text);
                }
            }
            MessageContent::ToolRequest(tr) => {
                parts.push(format!("[Tool call: {}]", tr.to_readable_string()));
            }
            MessageContent::ToolResponse(tr) => {
                let mut resp_parts = Vec::new();
                match &tr.tool_result {
                    Ok(result) => {
                        for block in &result.content {
                            match block {
                                ContentBlock::Text(tc) => {
                                    if !tc.text.trim().is_empty() {
                                        resp_parts.push(tc.text.clone());
                                    }
                                }
                                ContentBlock::Resource(rc) => {
                                    if let rmcp::model::ResourceContents::TextResourceContents {
                                        text,
                                        ..
                                    } = &rc.resource
                                    {
                                        if !text.trim().is_empty() {
                                            resp_parts.push(text.clone());
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(ref sc) = result.structured_content {
                            if let Ok(json_str) = serde_json::to_string(sc) {
                                resp_parts.push(json_str);
                            }
                        }
                    }
                    Err(err) => {
                        resp_parts.push(err.to_string());
                    }
                }
                if !resp_parts.is_empty() {
                    parts.push(resp_parts.join("\n"));
                }
            }
            // Skip Thinking, RedactedThinking, SystemNotification, etc.
            _ => {}
        }
    }

    let mut combined = parts.join("\n");
    if combined.chars().count() > 64_000 {
        combined = combined.chars().take(64_000).collect();
    }
    combined
}

async fn fetch_folded_rows(
    pool: &Pool<Sqlite>,
    session_id: &str,
    role: Option<&str>,
) -> Result<Vec<ExtractedRow>> {
    let mut sql = String::from(
        r#"
        WITH active_hidden AS (
            SELECT h.value AS mid
            FROM messages req,
                 json_each(json_extract(req.metadata_json, '$.operations.rolling_memory.request.hiddenIds')) AS h
            WHERE req.session_id = ?1
              AND COALESCE(CASE WHEN json_valid(req.metadata_json) THEN json_extract(req.metadata_json, '$.agentVisible') END, 1) = 1
              AND json_type(req.metadata_json, '$.operations.rolling_memory.request.hiddenIds') = 'array'
        )
        SELECT m.message_id, m.role, m.content_json, m.created_timestamp
        FROM messages m
        WHERE m.session_id = ?1
          AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.agentVisible') END, 1) = 0
          AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.userVisible') END, 1) = 1
          AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.turnContext') END, 0) = 0
          AND COALESCE(CASE WHEN json_valid(m.metadata_json) THEN json_extract(m.metadata_json, '$.compactionSummary') END, 0) = 0
          AND (m.message_id IS NULL OR m.message_id NOT IN (SELECT mid FROM active_hidden WHERE mid IS NOT NULL))
        "#,
    );

    if role.is_some() {
        sql.push_str(" AND LOWER(m.role) = ?2");
    }
    sql.push_str(" ORDER BY m.created_timestamp, m.id");

    let mut query = sqlx::query_as::<_, (Option<String>, String, String, i64)>(AssertSqlSafe(sql))
        .bind(session_id);

    if let Some(r) = role {
        query = query.bind(r.to_lowercase());
    }

    let raw_rows = query.fetch_all(pool).await?;

    let mut extracted = Vec::new();
    for (message_id, role_str, content_json, created_timestamp) in raw_rows {
        if let Ok(content_vec) = serde_json::from_str::<Vec<MessageContent>>(&content_json) {
            let body = extract_searchable_text(content_vec);
            if !body.trim().is_empty() {
                extracted.push(ExtractedRow {
                    message_id,
                    role: role_str,
                    created_timestamp,
                    body,
                });
            }
        }
    }

    Ok(extracted)
}

pub fn sanitize_fts5_terms(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .filter_map(|w| {
            let cleaned = w.replace('"', "\"\"");
            let trimmed = cleaned.trim_matches('"').trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(format!("\"{}\"", cleaned))
            }
        })
        .collect()
}

fn truncate_snippet(raw_snippet: &str) -> String {
    if raw_snippet.chars().count() > 500 {
        let truncated: String = raw_snippet.chars().take(497).collect();
        format!("{}...", truncated.trim_end())
    } else {
        raw_snippet.to_string()
    }
}

fn format_results(query: &str, matches: &[SessionHistoryMatch]) -> String {
    if matches.is_empty() {
        return format!("No folded session history matches found for query: \"{query}\"");
    }

    let mut output = format!(
        "Found {} match(es) in folded session history for query: \"{}\"\n\n",
        matches.len(),
        query
    );

    let mut truncated = false;
    for (idx, m) in matches.iter().enumerate() {
        let entry = format!(
            "[{}] {} (match {}):\n{}\n\n",
            m.timestamp.format("%Y-%m-%d %H:%M UTC"),
            m.role,
            idx + 1,
            m.snippet
        );

        if output.chars().count() + entry.chars().count() > 8_000 {
            output.push_str("... [Remaining results truncated to fit 8,000 character limit]\n");
            truncated = true;
            break;
        }
        output.push_str(&entry);
    }

    if !truncated {
        output = output.trim_end().to_string();
        output.push('\n');
    }

    output
}

async fn search_fts5(
    rows: &[ExtractedRow],
    terms: &[String],
    limit: usize,
) -> Result<Vec<(usize, f64, String)>> {
    let fts_pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await?;

    sqlx::query("CREATE VIRTUAL TABLE hist_fts USING fts5(body, tokenize='unicode61')")
        .execute(&fts_pool)
        .await?;

    let mut tx = fts_pool.begin().await?;
    for (idx, row) in rows.iter().enumerate() {
        sqlx::query("INSERT INTO hist_fts(rowid, body) VALUES (?, ?)")
            .bind(idx as i64)
            .bind(&row.body)
            .execute(&mut *tx)
            .await?;
    }
    tx.commit().await?;

    let and_query = terms.join(" ");
    let query_sql = "SELECT rowid, bm25(hist_fts), snippet(hist_fts, 0, '[', ']', '...', 32) FROM hist_fts WHERE hist_fts MATCH ? ORDER BY bm25(hist_fts) LIMIT ?";
    let mut hits = sqlx::query_as::<_, (i64, f64, String)>(query_sql)
        .bind(&and_query)
        .bind(limit as i64)
        .fetch_all(&fts_pool)
        .await?;

    if hits.is_empty() && terms.len() > 1 {
        let or_query = terms.join(" OR ");
        hits = sqlx::query_as::<_, (i64, f64, String)>(query_sql)
            .bind(&or_query)
            .bind(limit as i64)
            .fetch_all(&fts_pool)
            .await?;
    }

    Ok(hits
        .into_iter()
        .map(|(rowid, score, snippet)| (rowid as usize, score, snippet))
        .collect())
}

fn highlight_terms_in_slice(slice: &str, query_terms: &[String]) -> String {
    let terms: Vec<String> = query_terms
        .iter()
        .map(|t| t.to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    let mut out = String::new();
    let mut chars = slice.chars().peekable();

    while chars.peek().is_some() {
        if chars.peek().is_some_and(|c| c.is_alphanumeric()) {
            let mut word = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_alphanumeric() {
                    word.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
            if terms.iter().any(|t| t == &word.to_lowercase()) {
                out.push('[');
                out.push_str(&word);
                out.push(']');
            } else {
                out.push_str(&word);
            }
        } else if let Some(c) = chars.next() {
            out.push(c);
        }
    }
    out
}

fn extract_pure_rust_snippet(body: &str, query_terms: &[String]) -> String {
    let body_lower = body.to_lowercase();
    let mut best_pos = None;

    for term in query_terms {
        if let Some(pos) = body_lower.find(term.as_str()) {
            best_pos = match best_pos {
                Some(p) => Some(std::cmp::min(p, pos)),
                None => Some(pos),
            };
        }
    }

    let pos = best_pos.unwrap_or(0);
    let window_start = pos.saturating_sub(120);
    let window_end = (pos + 250).min(body.len());

    let start_idx = body
        .char_indices()
        .map(|(i, _)| i)
        .rfind(|&i| i <= window_start)
        .unwrap_or(0);

    let end_idx = body
        .char_indices()
        .map(|(i, _)| i)
        .find(|&i| i >= window_end)
        .unwrap_or(body.len());

    #[allow(clippy::string_slice)] // Indices come from char_indices(); slicing is safe.
    let raw_slice = &body[start_idx..end_idx];
    let highlighted = highlight_terms_in_slice(raw_slice, query_terms);

    let mut snippet = String::new();
    if start_idx > 0 {
        snippet.push_str("... ");
    }
    snippet.push_str(&highlighted);
    if end_idx < body.len() {
        snippet.push_str(" ...");
    }

    truncate_snippet(&snippet)
}

pub fn pure_rust_bm25_search(
    rows: &[ExtractedRow],
    query: &str,
    limit: usize,
) -> Vec<(usize, f64, String)> {
    let query_terms: Vec<String> = query
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();

    if query_terms.is_empty() || rows.is_empty() {
        return Vec::new();
    }

    let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    let mut doc_tfs: Vec<HashMap<String, usize>> = Vec::with_capacity(rows.len());
    let mut total_doc_len = 0usize;

    for row in rows {
        let tokens: Vec<String> = row
            .body
            .split(|c: char| !c.is_alphanumeric())
            .map(|w| w.to_lowercase())
            .filter(|w| !w.is_empty())
            .collect();
        total_doc_len += tokens.len();

        let mut tf = HashMap::new();
        for t in &tokens {
            *tf.entry(t.clone()).or_insert(0) += 1;
        }

        doc_tokens.push(tokens);
        doc_tfs.push(tf);
    }

    let n_docs = rows.len() as f64;
    let avg_dl = (total_doc_len as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;

    let mut idfs = HashMap::new();
    for q in &query_terms {
        let doc_count = doc_tfs.iter().filter(|tf| tf.contains_key(q)).count() as f64;
        let idf = ((n_docs - doc_count + 0.5) / (doc_count + 0.5) + 1.0).ln();
        idfs.insert(q.clone(), idf);
    }

    let score_doc = |idx: usize| -> f64 {
        let dl = doc_tokens[idx].len() as f64;
        let tf = &doc_tfs[idx];
        let mut score = 0.0;
        for q in &query_terms {
            if let Some(&f) = tf.get(q) {
                let f = f as f64;
                let idf = idfs.get(q).copied().unwrap_or(0.0);
                let num = f * (k1 + 1.0);
                let denom = f + k1 * (1.0 - b + b * (dl / avg_dl));
                score += idf * (num / denom);
            }
        }
        score
    };

    let mut matching_indices: Vec<usize> = (0..rows.len())
        .filter(|&idx| {
            let tf = &doc_tfs[idx];
            query_terms.iter().all(|q| tf.contains_key(q))
        })
        .collect();

    if matching_indices.is_empty() && query_terms.len() > 1 {
        matching_indices = (0..rows.len())
            .filter(|&idx| {
                let tf = &doc_tfs[idx];
                query_terms.iter().any(|q| tf.contains_key(q))
            })
            .collect();
    }

    let mut scored: Vec<(usize, f64)> = matching_indices
        .into_iter()
        .map(|idx| (idx, score_doc(idx)))
        .collect();

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit);

    scored
        .into_iter()
        .map(|(idx, score)| {
            let snippet = extract_pure_rust_snippet(&rows[idx].body, &query_terms);
            (idx, score, snippet)
        })
        .collect()
}

pub async fn search_session_history(
    pool: &Pool<Sqlite>,
    session_id: &str,
    query: &str,
    limit: Option<usize>,
    role: Option<&str>,
) -> Result<SessionHistorySearchResult> {
    let limit = limit.unwrap_or(8).clamp(1, 20);
    let rows = fetch_folded_rows(pool, session_id, role).await?;

    if rows.is_empty() {
        return Ok(SessionHistorySearchResult {
            query: query.to_string(),
            matches: Vec::new(),
            formatted_output: format!("No folded session history found for query: \"{query}\""),
        });
    }

    let terms = sanitize_fts5_terms(query);
    if terms.is_empty() {
        return Ok(SessionHistorySearchResult {
            query: query.to_string(),
            matches: Vec::new(),
            formatted_output: format!("No search terms provided in query: \"{query}\""),
        });
    }

    let hits = match search_fts5(&rows, &terms, limit).await {
        Ok(hits) => hits,
        Err(err) => {
            tracing::warn!(
                "FTS5 in-memory search failed ({}), falling back to pure-Rust BM25",
                err
            );
            pure_rust_bm25_search(&rows, query, limit)
        }
    };

    let mut matches = Vec::with_capacity(hits.len());
    for (row_idx, score, raw_snippet) in hits {
        let row = &rows[row_idx];
        let snippet = truncate_snippet(&raw_snippet);
        let dt = message_timestamp_to_datetime(row.created_timestamp).unwrap_or_else(Utc::now);

        matches.push(SessionHistoryMatch {
            message_id: row.message_id.clone(),
            role: row.role.clone(),
            timestamp: dt,
            snippet,
            score,
        });
    }

    let formatted_output = format_results(query, &matches);

    Ok(SessionHistorySearchResult {
        query: query.to_string(),
        matches,
        formatted_output,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::conversation::message::{Message, MessageContent, MessageMetadata};
    use rmcp::model::{Annotations, TextContent};
    use sqlx::sqlite::SqlitePoolOptions;

    fn user_only_text(text: &str) -> MessageContent {
        MessageContent::Text(
            TextContent::new(text)
                .with_annotations(Annotations::default().with_audience(vec![Role::User])),
        )
    }

    async fn create_test_pool() -> Pool<Sqlite> {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();

        sqlx::query(
            r#"
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id TEXT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content_json TEXT NOT NULL,
                created_timestamp INTEGER NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                tokens INTEGER,
                metadata_json TEXT
            );
            "#,
        )
        .execute(&pool)
        .await
        .unwrap();

        pool
    }

    async fn insert_test_message(
        pool: &Pool<Sqlite>,
        session_id: &str,
        message: &Message,
        metadata: MessageMetadata,
    ) {
        sqlx::query(
            r#"
            INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(message.id.clone())
        .bind(session_id)
        .bind(match message.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        })
        .bind(serde_json::to_string(&message.content).unwrap())
        .bind(message.created)
        .bind(serde_json::to_string(&metadata).unwrap())
        .execute(pool)
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_has_folded_history() {
        let pool = create_test_pool().await;
        assert!(!has_folded_history(&pool, "session-1").await.unwrap());

        // Active message (agentVisible=true, userVisible=true)
        let active = Message::user().with_text("Active message").with_id("m1");
        insert_test_message(&pool, "session-1", &active, MessageMetadata::default()).await;
        assert!(!has_folded_history(&pool, "session-1").await.unwrap());

        // Plain folded/user_only message (agentVisible=false, userVisible=true) WITHOUT compaction marker
        let folded = Message::user().with_text("Folded message").with_id("m2");
        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "session-1", &folded, folded_meta.clone()).await;
        assert!(
            !has_folded_history(&pool, "session-1").await.unwrap(),
            "plain folded/user_only row without compaction or recall marker must not activate has_folded_history"
        );

        // Compaction summary marker row (compactionSummary = 1) -> now active
        let summary = Message::user()
            .with_text("Compaction summary")
            .with_id("m3");
        let summary_meta = MessageMetadata {
            compaction_summary: true,
            ..Default::default()
        };
        insert_test_message(&pool, "session-1", &summary, summary_meta).await;
        assert!(has_folded_history(&pool, "session-1").await.unwrap());

        // Other session has no folded history
        assert!(!has_folded_history(&pool, "session-2").await.unwrap());

        // Session-3: rolling_memory recall marker also activates has_folded_history
        let folded3 = Message::user()
            .with_text("Folded in session 3")
            .with_id("m30");
        insert_test_message(&pool, "session-3", &folded3, folded_meta).await;
        assert!(!has_folded_history(&pool, "session-3").await.unwrap());

        let recall3 = Message::user()
            .with_text("Recall in session 3")
            .with_id("m31");
        let mut recall_meta = MessageMetadata::agent_only();
        recall_meta.set_operation_note(
            "rolling_memory",
            "part",
            serde_json::Value::String("recall".to_string()),
        );
        insert_test_message(&pool, "session-3", &recall3, recall_meta).await;
        assert!(has_folded_history(&pool, "session-3").await.unwrap());

        // Session-4: compaction marker alone WITHOUT any folded messages -> false
        let summary4 = Message::user().with_text("Summary 4").with_id("m40");
        let summary_meta4 = MessageMetadata {
            compaction_summary: true,
            ..Default::default()
        };
        insert_test_message(&pool, "session-4", &summary4, summary_meta4).await;
        assert!(!has_folded_history(&pool, "session-4").await.unwrap());
    }

    #[tokio::test]
    async fn test_fts5_ranking_and_snippet_extraction() {
        let pool = create_test_pool().await;

        let mut m1 = Message::user()
            .with_text("The quick brown fox jumps over the lazy dog in the meadow.")
            .with_id("msg-1");
        m1.created = 1_700_000_100;
        let mut m2 = Message::assistant()
            .with_text("Foxes are clever animals. This fox is a very fast fox.")
            .with_id("msg-2");
        m2.created = 1_700_000_200;

        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "sess-a", &m1, folded_meta.clone()).await;
        insert_test_message(&pool, "sess-a", &m2, folded_meta).await;

        let res = search_session_history(&pool, "sess-a", "fox", Some(5), None)
            .await
            .unwrap();

        assert_eq!(res.matches.len(), 2);
        // Both hits have snippets with brackets around the match
        assert!(res.matches[0].snippet.contains("[fox]"));
        assert!(res.matches[1].snippet.contains("[fox]"));
        // Check timestamps and roles
        assert_eq!(
            res.matches[0]
                .timestamp
                .format("%Y-%m-%d %H:%M UTC")
                .to_string(),
            "2023-11-14 22:16 UTC"
        );
        assert_eq!(
            res.matches[1]
                .timestamp
                .format("%Y-%m-%d %H:%M UTC")
                .to_string(),
            "2023-11-14 22:15 UTC"
        );
        assert!(res.formatted_output.contains("Found 2 match(es)"));
        assert!(res.formatted_output.contains("UTC"));
    }

    #[tokio::test]
    async fn test_session_scoping() {
        let pool = create_test_pool().await;

        let m1 = Message::user()
            .with_text("Secret token in session 1")
            .with_id("m1");
        let m2 = Message::user()
            .with_text("Secret token in session 2")
            .with_id("m2");

        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "sess-1", &m1, folded_meta.clone()).await;
        insert_test_message(&pool, "sess-2", &m2, folded_meta).await;

        let res1 = search_session_history(&pool, "sess-1", "secret", None, None)
            .await
            .unwrap();
        assert_eq!(res1.matches.len(), 1);
        assert_eq!(res1.matches[0].message_id.as_deref(), Some("m1"));

        let res2 = search_session_history(&pool, "sess-2", "secret", None, None)
            .await
            .unwrap();
        assert_eq!(res2.matches.len(), 1);
        assert_eq!(res2.matches[0].message_id.as_deref(), Some("m2"));

        let res3 = search_session_history(&pool, "sess-3", "secret", None, None)
            .await
            .unwrap();
        assert_eq!(res3.matches.len(), 0);
    }

    #[tokio::test]
    async fn test_visibility_and_audience_filtering() {
        let pool = create_test_pool().await;

        // 1. agent_visible = true (active message): must be ignored
        let m_active = Message::user()
            .with_text("Needle in active")
            .with_id("m_active");
        insert_test_message(&pool, "s", &m_active, MessageMetadata::default()).await;

        // 2. user_visible = false: must be excluded
        let m_hidden = Message::user()
            .with_text("Needle in user hidden")
            .with_id("m_hidden");
        let mut hidden_meta = MessageMetadata::default().with_agent_invisible();
        hidden_meta.user_visible = false;
        insert_test_message(&pool, "s", &m_hidden, hidden_meta).await;

        // 3. turn_context = true: must be excluded
        let m_tc = Message::user()
            .with_text("Needle in turn context")
            .with_id("m_tc");
        let tc_meta = MessageMetadata::default()
            .with_agent_invisible()
            .with_turn_context();
        insert_test_message(&pool, "s", &m_tc, tc_meta).await;

        // 4. compaction_summary = true: must be excluded
        let m_cs = Message::user()
            .with_text("Needle in compaction summary")
            .with_id("m_cs");
        let cs_meta = MessageMetadata::default()
            .with_agent_invisible()
            .with_compaction_summary();
        insert_test_message(&pool, "s", &m_cs, cs_meta).await;

        // 5. Folded message with mixed audience: user-only block must be stripped
        let m_mixed = Message::user()
            .with_text("Public needle")
            .with_content(user_only_text("Secret needle"))
            .with_id("m_mixed");
        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "s", &m_mixed, folded_meta).await;

        let res_public = search_session_history(&pool, "s", "public", None, None)
            .await
            .unwrap();
        assert_eq!(res_public.matches.len(), 1);
        assert_eq!(res_public.matches[0].message_id.as_deref(), Some("m_mixed"));

        let res_secret = search_session_history(&pool, "s", "secret", None, None)
            .await
            .unwrap();
        assert_eq!(res_secret.matches.len(), 0);

        let res_active = search_session_history(&pool, "s", "active", None, None)
            .await
            .unwrap();
        assert_eq!(res_active.matches.len(), 0);
    }

    #[tokio::test]
    async fn test_role_filtering() {
        let pool = create_test_pool().await;

        let m_user = Message::user()
            .with_text("Deploy instructions from user")
            .with_id("u1");
        let m_asst = Message::assistant()
            .with_text("Deploy status from assistant")
            .with_id("a1");

        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "s", &m_user, folded_meta.clone()).await;
        insert_test_message(&pool, "s", &m_asst, folded_meta).await;

        let res_all = search_session_history(&pool, "s", "deploy", None, None)
            .await
            .unwrap();
        assert_eq!(res_all.matches.len(), 2);

        let res_user = search_session_history(&pool, "s", "deploy", None, Some("user"))
            .await
            .unwrap();
        assert_eq!(res_user.matches.len(), 1);
        assert_eq!(res_user.matches[0].role, "user");

        let res_user_caps = search_session_history(&pool, "s", "deploy", None, Some("USER"))
            .await
            .unwrap();
        assert_eq!(res_user_caps.matches.len(), 1);

        let res_asst = search_session_history(&pool, "s", "deploy", None, Some("assistant"))
            .await
            .unwrap();
        assert_eq!(res_asst.matches.len(), 1);
        assert_eq!(res_asst.matches[0].role, "assistant");
    }

    #[tokio::test]
    async fn test_query_sanitization_and_and_or_fallback() {
        let pool = create_test_pool().await;

        let m1 = Message::user()
            .with_text("Alpha item is here foo-bar")
            .with_id("m1");
        let m2 = Message::assistant()
            .with_text("Beta item is here a:b")
            .with_id("m2");

        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "s", &m1, folded_meta.clone()).await;
        insert_test_message(&pool, "s", &m2, folded_meta).await;

        // Query with special FTS5 characters
        let res_special = search_session_history(&pool, "s", "foo-bar a:b", None, None)
            .await
            .unwrap();
        // AND finds 0 hits because no message has both, but OR fallback finds both!
        assert_eq!(res_special.matches.len(), 2);

        // Query with quotes and operators
        let res_quotes = search_session_history(&pool, "s", "\"alpha\" OR NEAR/3", None, None)
            .await
            .unwrap();
        assert_eq!(res_quotes.matches.len(), 1);
        assert_eq!(res_quotes.matches[0].message_id.as_deref(), Some("m1"));

        // Empty query
        let res_empty = search_session_history(&pool, "s", "   \"\"   ", None, None)
            .await
            .unwrap();
        assert_eq!(res_empty.matches.len(), 0);
    }

    #[tokio::test]
    async fn test_output_bounds() {
        let pool = create_test_pool().await;

        // Create a message with a very long body > 600 chars
        let long_body = format!(
            "Start of long text. {} End of long text with needle.",
            "word ".repeat(150)
        );
        let m_long = Message::user().with_text(&long_body).with_id("m_long");
        let folded_meta = MessageMetadata::default().with_agent_invisible();
        insert_test_message(&pool, "s", &m_long, folded_meta.clone()).await;

        let res = search_session_history(&pool, "s", "needle", None, None)
            .await
            .unwrap();
        assert_eq!(res.matches.len(), 1);
        assert!(res.matches[0].snippet.chars().count() <= 500);

        // Limit clamping
        let res_clamped = search_session_history(&pool, "s", "needle", Some(100), None)
            .await
            .unwrap();
        assert_eq!(res_clamped.matches.len(), 1);

        // Total output cap test: insert 25 matches with medium bodies
        for i in 0..25 {
            let body = format!("Match number {} with targetkeyword and repetitive filler text to consume formatted output space. {}", i, "filler ".repeat(40));
            let msg = Message::user().with_text(&body).with_id(format!("msg-{i}"));
            insert_test_message(&pool, "s_large", &msg, folded_meta.clone()).await;
        }

        let res_large = search_session_history(&pool, "s_large", "targetkeyword", Some(20), None)
            .await
            .unwrap();
        assert!(res_large.formatted_output.chars().count() <= 8_000);
    }

    #[test]
    fn test_pure_rust_bm25_fallback_path() {
        let rows = vec![
            ExtractedRow {
                message_id: Some("r1".to_string()),
                role: "user".to_string(),
                created_timestamp: 1_700_000_100,
                body: "First document talking about apple banana cherry fruit salad.".to_string(),
            },
            ExtractedRow {
                message_id: Some("r2".to_string()),
                role: "assistant".to_string(),
                created_timestamp: 1_700_000_200,
                body: "Second document focusing on apple apple apple pies and desserts."
                    .to_string(),
            },
            ExtractedRow {
                message_id: Some("r3".to_string()),
                role: "user".to_string(),
                created_timestamp: 1_700_000_300,
                body: "Third document completely unrelated about cars and airplanes.".to_string(),
            },
        ];

        // Search for apple: r2 should score higher than r1 due to higher TF
        let hits = pure_rust_bm25_search(&rows, "apple", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 1); // r2
        assert_eq!(hits[1].0, 0); // r1
        assert!(hits[0].2.contains("[apple]"));

        // AND -> OR fallback test
        let hits_fallback = pure_rust_bm25_search(&rows, "banana airplanes", 5);
        assert_eq!(hits_fallback.len(), 2);
        assert!(hits_fallback.iter().any(|h| h.0 == 0));
        assert!(hits_fallback.iter().any(|h| h.0 == 2));
    }

    #[tokio::test]
    async fn test_folded_rows_query_scales_with_many_messages() {
        let pool = create_test_pool().await;
        let session_id = "scale-session";

        let mut tx = pool.begin().await.unwrap();

        // 1. Compaction summary marker
        let summary_meta = MessageMetadata {
            compaction_summary: true,
            ..Default::default()
        };
        sqlx::query(
            r#"
            INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(Some("marker-1".to_string()))
        .bind(session_id)
        .bind("user")
        .bind(serde_json::to_string(&vec![MessageContent::text("Compaction summary")]).unwrap())
        .bind(1_700_000_000i64)
        .bind(serde_json::to_string(&summary_meta).unwrap())
        .execute(&mut *tx)
        .await
        .unwrap();

        // 2. Active rolling_memory request with hiddenIds
        let mut req_meta = MessageMetadata::default();
        let hidden_ids: Vec<String> = (1..=200).map(|i| format!("hidden-msg-{i}")).collect();
        req_meta.set_operation_note(
            "rolling_memory",
            "request",
            serde_json::json!({
                "hiddenIds": hidden_ids,
            }),
        );
        sqlx::query(
            r#"
            INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            "#,
        )
        .bind(Some("req-1".to_string()))
        .bind(session_id)
        .bind("user")
        .bind(serde_json::to_string(&vec![MessageContent::text("Request with hiddenIds")]).unwrap())
        .bind(1_700_000_001i64)
        .bind(serde_json::to_string(&req_meta).unwrap())
        .execute(&mut *tx)
        .await
        .unwrap();

        // 3. Insert ~2,000 rows
        let folded_meta = MessageMetadata::default().with_agent_invisible();
        let active_meta = MessageMetadata::default();

        let folded_json = serde_json::to_string(&folded_meta).unwrap();
        let active_json = serde_json::to_string(&active_meta).unwrap();
        let needle_content = serde_json::to_string(&vec![MessageContent::text(
            "needle_secret_passphrase in folded history",
        )])
        .unwrap();
        let regular_content = serde_json::to_string(&vec![MessageContent::text(
            "regular conversation turn with some padding text",
        )])
        .unwrap();

        for i in 1..=2000 {
            let msg_id = format!("msg-{i}");
            let is_folded = i % 2 == 0;
            let meta_json = if is_folded {
                &folded_json
            } else {
                &active_json
            };
            let content = if i == 500 {
                &needle_content
            } else {
                &regular_content
            };

            sqlx::query(
                r#"
                INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                "#,
            )
            .bind(Some(msg_id))
            .bind(session_id)
            .bind(if i % 2 == 0 { "assistant" } else { "user" })
            .bind(content)
            .bind(1_700_000_002i64 + i as i64)
            .bind(meta_json)
            .execute(&mut *tx)
            .await
            .unwrap();
        }

        tx.commit().await.unwrap();

        // Verify has_folded_history completes well under 2 seconds
        let t0 = std::time::Instant::now();
        let has = has_folded_history(&pool, session_id).await.unwrap();
        let has_duration = t0.elapsed();
        assert!(has, "session must have folded history");
        assert!(
            has_duration < std::time::Duration::from_secs(2),
            "has_folded_history took {:?}, expected < 2s",
            has_duration
        );

        // Verify search_session_history completes well under 2 seconds
        let t1 = std::time::Instant::now();
        let res =
            search_session_history(&pool, session_id, "needle_secret_passphrase", Some(5), None)
                .await
                .unwrap();
        let search_duration = t1.elapsed();
        assert_eq!(res.matches.len(), 1);
        assert!(
            search_duration < std::time::Duration::from_secs(2),
            "search_session_history took {:?}, expected < 2s",
            search_duration
        );
    }
}

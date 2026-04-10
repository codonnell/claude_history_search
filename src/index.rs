use crate::jsonl::{self, ParsedMessage};
use crate::db::{self, SessionRow};
use crate::ollama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// A chunk of conversation text ready for embedding.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub text: String,
    pub start_line: usize,
    pub end_line: usize,
}

/// Split parsed messages into chunks of approximately `target_tokens` tokens.
/// Chunk boundaries align to message boundaries.
/// Rough token estimate: 1 token ~ 4 chars.
pub fn chunk_messages(messages: &[ParsedMessage], target_tokens: usize) -> Vec<Chunk> {
    let target_chars = target_tokens * 4;
    let mut chunks = Vec::new();
    let mut current_text = String::new();
    let mut current_start = 0;
    let mut current_end = 0;

    for msg in messages {
        let label = format!("{}: {}\n", msg.role, msg.text);

        if !current_text.is_empty() && current_text.len() + label.len() > target_chars {
            chunks.push(Chunk {
                text: current_text.clone(),
                start_line: current_start,
                end_line: current_end,
            });
            current_text.clear();
        }

        if current_text.is_empty() {
            current_start = msg.line_number;
        }
        current_text.push_str(&label);
        current_end = msg.line_number;
    }

    if !current_text.is_empty() {
        chunks.push(Chunk {
            text: current_text,
            start_line: current_start,
            end_line: current_end,
        });
    }

    chunks
}

/// Discover all JSONL session files under the projects directory.
pub fn discover_session_files(projects_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if !projects_dir.exists() {
        return Ok(files);
    }
    for entry in std::fs::read_dir(projects_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        for file_entry in std::fs::read_dir(entry.path())? {
            let file_entry = file_entry?;
            let path = file_entry.path();
            if path.extension().map_or(false, |e| e == "jsonl") {
                files.push(path);
            }
        }
    }
    Ok(files)
}

/// Extract session ID from a file path like `/path/to/<uuid>.jsonl`.
pub fn session_id_from_path(path: &Path) -> Option<String> {
    path.file_stem()?.to_str().map(|s| s.to_string())
}

/// Extract project name from a path like `/path/projects/-Users-chris-github-foo/<uuid>.jsonl`.
pub fn project_from_path(path: &Path) -> String {
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// Run the index command.
pub async fn run_index(claude_dir: &Path, force: bool) -> Result<()> {
    let db_path = claude_dir.join("history-search.db");
    let projects_dir = claude_dir.join("projects");

    let client = EmbeddingClient::new("nomic-embed-text");

    // Detect embedding dimension by embedding a test string
    let test_emb = client
        .embed_single("test")
        .await
        .context("Cannot connect to Ollama. Is it running?")?;
    let dim = test_emb.len();
    eprintln!("Embedding dimension: {dim}");

    let conn = db::open(&db_path)?;
    db::migrate(&conn, dim)?;

    let files = discover_session_files(&projects_dir)?;
    eprintln!("Found {} session files", files.len());

    let existing = db::list_sessions(&conn)?;
    let existing_map: std::collections::HashMap<String, &SessionRow> =
        existing.iter().map(|s| (s.id.clone(), s)).collect();

    let mut seen_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut indexed = 0;
    let mut skipped = 0;

    for file_path in &files {
        let session_id = match session_id_from_path(file_path) {
            Some(id) => id,
            None => continue,
        };
        seen_ids.insert(session_id.clone());

        let metadata = std::fs::metadata(file_path)?;
        let mtime = metadata
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let size = metadata.len() as i64;

        if !force {
            if let Some(existing) = existing_map.get(&session_id) {
                if existing.file_mtime == mtime && existing.file_size == size {
                    skipped += 1;
                    continue;
                }
            }
        }

        eprintln!("Indexing: {session_id}");

        let content = std::fs::read_to_string(file_path)
            .with_context(|| format!("Failed to read {}", file_path.display()))?;
        let messages = jsonl::parse_session(&content);

        if messages.is_empty() {
            skipped += 1;
            continue;
        }

        // Chunk at ~400 tokens. Ollama's nomic-embed-text effectively caps at 2048 tokens
        // due to known bugs, and the model was trained on 2048-token chunks.
        // 400 tokens ≈ 1600 chars for English, but code is ~1:1 char:token.
        let chunks = chunk_messages(&messages, 400);

        // Embed chunks one at a time, skipping any that fail (e.g., too long).
        // nomic-embed-text expects "search_document: " prefix for indexing.
        let max_chars = 1600;
        let mut successful_chunks: Vec<(usize, Vec<f32>)> = Vec::new();
        for (ci, chunk) in chunks.iter().enumerate() {
            let truncated: String = chunk.text.chars().take(max_chars).collect();
            let prefixed = format!("search_document: {truncated}");
            match client.embed_single(&prefixed).await {
                Ok(emb) => successful_chunks.push((ci, emb)),
                Err(e) => {
                    eprintln!("Warning: skipping chunk {ci} of {session_id} ({} chars): {e}", chunk.text.len());
                }
            }
        }

        if successful_chunks.is_empty() {
            eprintln!("Warning: no chunks could be embedded for {session_id}");
            skipped += 1;
            continue;
        }

        let first_ts = messages.first().and_then(|m| parse_timestamp(&m.timestamp));
        let last_ts = messages.last().and_then(|m| parse_timestamp(&m.timestamp));

        if existing_map.contains_key(&session_id) {
            db::delete_session_chunks(&conn, &session_id)?;
        }

        let project = project_from_path(file_path);
        db::upsert_session(&conn, &SessionRow {
            id: session_id.clone(),
            project,
            file_path: file_path.to_string_lossy().to_string(),
            file_mtime: mtime,
            file_size: size,
            message_count: messages.len() as i64,
            first_timestamp: first_ts,
            last_timestamp: last_ts,
        })?;

        for (ci, emb) in &successful_chunks {
            let chunk = &chunks[*ci];
            let normalized = ollama::normalize(emb);
            db::insert_chunk(
                &conn,
                &session_id,
                *ci as i32,
                &chunk.text,
                chunk.start_line as i64,
                chunk.end_line as i64,
                &normalized,
            )?;
        }

        indexed += 1;
    }

    let mut deleted = 0;
    for existing_session in &existing {
        if !seen_ids.contains(&existing_session.id) {
            db::delete_session(&conn, &existing_session.id)?;
            deleted += 1;
        }
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs() as i64;
    db::set_last_index_time(&conn, now)?;

    eprintln!("Done: {indexed} indexed, {skipped} skipped, {deleted} deleted");
    Ok(())
}

fn parse_timestamp(ts: &str) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(ts)
        .ok()
        .map(|dt| dt.timestamp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_messages_single() {
        let msgs = vec![ParsedMessage {
            role: "user".to_string(),
            text: "Hello".to_string(),
            timestamp: "2026-01-01T00:00:00Z".to_string(),
            line_number: 1,
        }];
        let chunks = chunk_messages(&msgs, 1000);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].text.contains("Hello"));
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 1);
    }

    #[test]
    fn test_chunk_messages_splits_at_boundary() {
        let msgs: Vec<ParsedMessage> = (0..10)
            .map(|i| ParsedMessage {
                role: "user".to_string(),
                text: format!("Message number {i} with some padding text to make it longer."),
                timestamp: format!("2026-01-01T00:{i:02}:00Z"),
                line_number: i + 1,
            })
            .collect();
        let chunks = chunk_messages(&msgs, 30);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.start_line <= chunk.end_line);
        }
    }

    #[test]
    fn test_session_id_from_path() {
        let path = PathBuf::from("/Users/chris/.claude/projects/foo/abc-123.jsonl");
        assert_eq!(session_id_from_path(&path), Some("abc-123".to_string()));
    }

    #[test]
    fn test_project_from_path() {
        let path = PathBuf::from("/Users/chris/.claude/projects/-Users-chris-github-foo/abc.jsonl");
        assert_eq!(project_from_path(&path), "-Users-chris-github-foo");
    }

    #[test]
    fn test_parse_timestamp() {
        let ts = parse_timestamp("2026-03-11T22:27:28.324Z");
        assert!(ts.is_some());
        assert!(ts.unwrap() > 0);
    }
}

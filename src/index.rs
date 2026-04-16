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

/// Split text into segments of at most `max_tokens` tokens, preferring natural boundaries.
/// Tries paragraph boundaries (\n\n) first, then line boundaries (\n).
/// A single line exceeding max_tokens becomes its own segment unsplit.
fn split_text_at_boundaries(
    text: &str,
    max_tokens: usize,
    token_count: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    if token_count(text) <= max_tokens {
        return vec![text.to_string()];
    }

    // Try splitting on paragraph boundaries
    let paragraphs: Vec<&str> = text.split("\n\n").collect();
    if paragraphs.len() > 1 {
        return accumulate_segments(&paragraphs, "\n\n", max_tokens, token_count);
    }

    // Fall back to line boundaries
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() > 1 {
        return accumulate_segments(&lines, "\n", max_tokens, token_count);
    }

    // Single block with no boundaries — return as-is
    vec![text.to_string()]
}

/// Accumulate text pieces into segments, joining with `separator`,
/// flushing when the next piece would exceed `max_tokens`.
fn accumulate_segments(
    pieces: &[&str],
    separator: &str,
    max_tokens: usize,
    token_count: &dyn Fn(&str) -> usize,
) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();

    for piece in pieces {
        if piece.is_empty() {
            continue;
        }

        let candidate = if current.is_empty() {
            piece.to_string()
        } else {
            format!("{current}{separator}{piece}")
        };

        if token_count(&candidate) > max_tokens {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
            // If this single piece exceeds max_tokens and we're at paragraph level,
            // try splitting it further at line boundaries
            if token_count(piece) > max_tokens && separator == "\n\n" {
                let sub = split_text_at_boundaries(piece, max_tokens, token_count);
                segments.extend(sub);
            } else {
                current = piece.to_string();
            }
        } else {
            current = candidate;
        }
    }

    if !current.is_empty() {
        segments.push(current);
    }

    segments
}

/// Split parsed messages into chunks of approximately `target_tokens` tokens.
/// Chunk boundaries align to message boundaries where possible.
/// Messages exceeding `target_tokens` are split at natural text boundaries.
pub fn chunk_messages(
    messages: &[ParsedMessage],
    target_tokens: usize,
    token_count: &dyn Fn(&str) -> usize,
) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut current_text = String::new();
    let mut current_tokens = 0;
    let mut current_start = 0;
    let mut current_end = 0;

    for msg in messages {
        let label = format!("{}: {}\n", msg.role, msg.text);
        let label_tokens = token_count(&label);

        if label_tokens > target_tokens {
            // Oversized message: flush current chunk, then split the message
            if !current_text.is_empty() {
                chunks.push(Chunk {
                    text: std::mem::take(&mut current_text),
                    start_line: current_start,
                    end_line: current_end,
                });
                current_tokens = 0;
            }

            let segments = split_text_at_boundaries(&label, target_tokens, token_count);
            for segment in segments {
                chunks.push(Chunk {
                    text: segment,
                    start_line: msg.line_number,
                    end_line: msg.line_number,
                });
            }
            continue;
        }

        if !current_text.is_empty() && current_tokens + label_tokens > target_tokens {
            chunks.push(Chunk {
                text: std::mem::take(&mut current_text),
                start_line: current_start,
                end_line: current_end,
            });
            current_tokens = 0;
        }

        if current_text.is_empty() {
            current_start = msg.line_number;
        }
        current_text.push_str(&label);
        current_tokens += label_tokens;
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
        let chunks = chunk_messages(&messages, 400, &|s: &str| s.len() / 4 + 1);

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

    /// Simple token counter for tests: 1 token per word (split on whitespace).
    fn test_token_count(text: &str) -> usize {
        text.split_whitespace().count()
    }

    #[test]
    fn test_chunk_messages_single() {
        let msgs = vec![ParsedMessage {
            role: "user".to_string(),
            text: "Hello".to_string(),
            timestamp: "2026-01-01T00:00:00Z".to_string(),
            line_number: 1,
        }];
        let chunks = chunk_messages(&msgs, 100, &test_token_count);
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
                text: format!("Message number {i} with some padding text to make it longer"),
                timestamp: format!("2026-01-01T00:{i:02}:00Z"),
                line_number: i + 1,
            })
            .collect();
        // Each message is "user: Message number N with some padding text to make it longer\n"
        // which is ~12 words. With target=20 words, we should get ~1-2 messages per chunk.
        let chunks = chunk_messages(&msgs, 20, &test_token_count);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.start_line <= chunk.end_line);
        }
    }

    #[test]
    fn test_chunk_messages_oversized_message_splits() {
        // One message with multiple paragraphs that exceeds the target
        let long_text = "First paragraph with some words.\n\nSecond paragraph with more words.\n\nThird paragraph with even more words.";
        let msgs = vec![ParsedMessage {
            role: "assistant".to_string(),
            text: long_text.to_string(),
            timestamp: "2026-01-01T00:00:00Z".to_string(),
            line_number: 1,
        }];
        // Target 10 words — the full message (~17 words) exceeds this,
        // so it should be split at paragraph boundaries.
        let chunks = chunk_messages(&msgs, 10, &test_token_count);
        assert!(chunks.len() > 1, "Expected oversized message to be split, got {} chunks", chunks.len());
        // All chunks should reference the same line number
        for chunk in &chunks {
            assert_eq!(chunk.start_line, 1);
            assert_eq!(chunk.end_line, 1);
        }
    }

    #[test]
    fn test_chunk_messages_preserves_all_content() {
        let msgs: Vec<ParsedMessage> = (0..5)
            .map(|i| ParsedMessage {
                role: "user".to_string(),
                text: format!("Message {i}"),
                timestamp: format!("2026-01-01T00:{i:02}:00Z"),
                line_number: i + 1,
            })
            .collect();
        let chunks = chunk_messages(&msgs, 5, &test_token_count);
        let all_text: String = chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join("");
        for i in 0..5 {
            assert!(all_text.contains(&format!("Message {i}")), "Missing Message {i}");
        }
    }

    #[test]
    fn test_split_text_at_boundaries_paragraphs() {
        let text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.";
        // Each paragraph is ~2 words. Target 3 words — should split into individual paragraphs.
        let segments = split_text_at_boundaries(text, 3, &test_token_count);
        assert!(segments.len() > 1);
        // Recombined text should contain all paragraphs
        let combined = segments.join(" ");
        assert!(combined.contains("First paragraph."));
        assert!(combined.contains("Third paragraph."));
    }

    #[test]
    fn test_split_text_at_boundaries_lines() {
        let text = "Line one words here.\nLine two words here.\nLine three words here.";
        // Each line is ~4 words. Target 5 words — should split on line boundaries.
        let segments = split_text_at_boundaries(text, 5, &test_token_count);
        assert!(segments.len() > 1);
    }

    #[test]
    fn test_split_text_small_enough() {
        let text = "Short text.";
        let segments = split_text_at_boundaries(text, 100, &test_token_count);
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0], "Short text.");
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

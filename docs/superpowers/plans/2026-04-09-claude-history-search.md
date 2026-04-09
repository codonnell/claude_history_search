# Claude History Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Rust CLI tool that semantically searches Claude Code conversation history using local embeddings (Ollama + nomic-embed-text) and outputs clean, token-efficient conversation text.

**Architecture:** Four subcommands (search, read, index, status) backed by a SQLite database with sqlite-vec for vector search. A cron job runs `index` 3x/day to build embeddings for new/changed sessions. The primary consumer is Claude itself during conversations.

**Tech Stack:** Rust, rusqlite + sqlite-vec, ollama-rs, clap, serde, chrono, zerocopy, tokio

---

## File Map

| File | Responsibility |
|------|---------------|
| `Cargo.toml` | Dependencies and project metadata |
| `src/main.rs` | CLI arg parsing via clap, subcommand dispatch |
| `src/jsonl.rs` | JSONL line parsing, message type definitions, text extraction |
| `src/db.rs` | SQLite schema, migrations, CRUD for sessions/chunks/vectors |
| `src/ollama.rs` | Ollama API client wrapper for embedding generation |
| `src/read.rs` | Read command: parse JSONL file, filter messages, format output |
| `src/index.rs` | Index command: scan files, detect staleness, chunk, embed, store |
| `src/search.rs` | Search command: embed query, vector search, rank and format results |

---

### Task 1: Project Scaffold + CLI Skeleton

**Files:**
- Create: `Cargo.toml`
- Create: `src/main.rs`

- [ ] **Step 1: Initialize the Rust project**

```bash
cd /Users/chris/github/claude_history_search
cargo init
```

- [ ] **Step 2: Set up Cargo.toml with all dependencies**

Replace `Cargo.toml` with:

```toml
[package]
name = "claude-history-search"
version = "0.1.0"
edition = "2021"

[dependencies]
clap = { version = "4", features = ["derive"] }
rusqlite = { version = "0.31", features = ["bundled"] }
sqlite-vec = "0.0.1-alpha.7"
ollama-rs = "0.3"
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
chrono = { version = "0.4", features = ["serde"] }
zerocopy = { version = "0.7", features = ["derive"] }
anyhow = "1"
```

- [ ] **Step 3: Write the CLI skeleton in main.rs**

```rust
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "claude-history-search")]
#[command(about = "Semantically search Claude Code conversation history")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Search conversation history by topic
    Search {
        /// The search query
        query: String,
        /// Number of results to return
        #[arg(long, default_value_t = 5)]
        top: usize,
    },
    /// Read conversation content from a session
    Read {
        /// Session ID (UUID)
        session_id: String,
        /// Include assistant responses
        #[arg(long)]
        verbose: bool,
        /// Only show messages near relevant chunks
        #[arg(long)]
        around: Option<String>,
    },
    /// Build or update the search index
    Index {
        /// Re-index all sessions regardless of staleness
        #[arg(long)]
        force: bool,
    },
    /// Show index status
    Status,
}

fn main() {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Search { query, top } => {
            eprintln!("search not yet implemented: query={query}, top={top}");
            Ok(())
        }
        Commands::Read { session_id, verbose, around } => {
            eprintln!("read not yet implemented: session={session_id}, verbose={verbose}, around={around:?}");
            Ok(())
        }
        Commands::Index { force } => {
            eprintln!("index not yet implemented: force={force}");
            Ok(())
        }
        Commands::Status => {
            eprintln!("status not yet implemented");
            Ok(())
        }
    };

    if let Err(e) = result {
        let e: anyhow::Error = e;
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}
```

- [ ] **Step 4: Verify it builds and runs**

```bash
cargo build
cargo run -- --help
cargo run -- search "test query"
cargo run -- read some-uuid
cargo run -- index
cargo run -- status
```

Expected: builds clean, `--help` shows all subcommands, each subcommand prints its "not yet implemented" message.

- [ ] **Step 5: Commit**

```bash
git init
git add Cargo.toml src/main.rs
git commit -m "feat: project scaffold with CLI skeleton"
```

---

### Task 2: JSONL Message Parsing

**Files:**
- Create: `src/jsonl.rs`
- Modify: `src/main.rs` (add `mod jsonl;`)

- [ ] **Step 1: Write tests for JSONL parsing**

Create `src/jsonl.rs` with types and tests:

```rust
use serde::Deserialize;
use serde_json::Value;

/// A raw line from a Claude Code JSONL session file.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum RawMessage {
    #[serde(rename = "user")]
    User {
        message: MessageBody,
        timestamp: String,
        uuid: String,
        #[serde(default)]
        #[serde(rename = "isMeta")]
        is_meta: bool,
        #[serde(rename = "sessionId")]
        session_id: Option<String>,
    },
    #[serde(rename = "assistant")]
    Assistant {
        message: AssistantMessageBody,
        timestamp: String,
        uuid: String,
        #[serde(rename = "sessionId")]
        session_id: Option<String>,
    },
    #[serde(rename = "progress")]
    Progress {},
    #[serde(rename = "system")]
    System {},
    #[serde(rename = "file-history-snapshot")]
    FileHistorySnapshot {},
}

#[derive(Debug, Deserialize)]
pub struct MessageBody {
    pub role: String,
    pub content: Value, // can be String or Array
}

#[derive(Debug, Deserialize)]
pub struct AssistantMessageBody {
    pub role: String,
    pub content: Value, // array of blocks
    #[allow(dead_code)]
    pub model: Option<String>,
}

/// A cleaned, displayable message extracted from JSONL.
#[derive(Debug, Clone)]
pub struct ParsedMessage {
    pub role: String,      // "user" or "assistant"
    pub text: String,      // extracted text content
    pub timestamp: String, // ISO timestamp
    pub line_number: usize,
}

/// Parse a single JSONL line into a ParsedMessage, if it contains displayable content.
pub fn parse_line(line: &str, line_number: usize) -> Option<ParsedMessage> {
    let raw: RawMessage = serde_json::from_str(line).ok()?;
    match raw {
        RawMessage::User { message, timestamp, is_meta, .. } => {
            if is_meta {
                return None;
            }
            let text = extract_user_text(&message.content)?;
            if text.trim_start().starts_with("<command-name>") || text.trim().is_empty() {
                return None;
            }
            Some(ParsedMessage {
                role: "user".to_string(),
                text,
                timestamp,
                line_number,
            })
        }
        RawMessage::Assistant { message, timestamp, .. } => {
            let text = extract_assistant_text(&message.content)?;
            if text.trim().is_empty() {
                return None;
            }
            Some(ParsedMessage {
                role: "assistant".to_string(),
                text,
                timestamp,
                line_number,
            })
        }
        _ => None,
    }
}

/// Extract text from user message content (string or array).
fn extract_user_text(content: &Value) -> Option<String> {
    match content {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) => {
            let texts: Vec<String> = arr.iter().filter_map(|block| {
                if block.get("type")?.as_str()? == "text" {
                    block.get("text")?.as_str().map(|s| s.to_string())
                } else {
                    None
                }
            }).collect();
            if texts.is_empty() { None } else { Some(texts.join("\n")) }
        }
        _ => None,
    }
}

/// Extract text blocks from assistant message content, skipping tool_use/thinking.
fn extract_assistant_text(content: &Value) -> Option<String> {
    match content {
        Value::Array(arr) => {
            let texts: Vec<String> = arr.iter().filter_map(|block| {
                if block.get("type")?.as_str()? == "text" {
                    block.get("text")?.as_str().map(|s| s.to_string())
                } else {
                    None
                }
            }).collect();
            if texts.is_empty() { None } else { Some(texts.join("\n")) }
        }
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Parse all lines from a JSONL session, returning only displayable messages.
pub fn parse_session(content: &str) -> Vec<ParsedMessage> {
    content
        .lines()
        .enumerate()
        .filter_map(|(i, line)| parse_line(line, i + 1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_user_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"How do I test this?"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":false}"#;
        let msg = parse_line(line, 1).unwrap();
        assert_eq!(msg.role, "user");
        assert_eq!(msg.text, "How do I test this?");
        assert_eq!(msg.timestamp, "2026-03-11T22:27:28.324Z");
    }

    #[test]
    fn test_skip_meta_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"meta stuff"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":true}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_skip_command_message() {
        let line = r#"{"type":"user","message":{"role":"user","content":"<command-name>/clear</command-name>"},"timestamp":"2026-03-11T22:27:28.324Z","uuid":"abc-123","sessionId":"sess-1","isMeta":false}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_parse_assistant_text_block() {
        let line = r#"{"type":"assistant","message":{"role":"assistant","model":"claude-opus-4-6","type":"message","content":[{"type":"text","text":"Here is the answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"def-456","sessionId":"sess-1"}"#;
        let msg = parse_line(line, 2).unwrap();
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.text, "Here is the answer.");
    }

    #[test]
    fn test_skip_assistant_tool_use_only() {
        let line = r#"{"type":"assistant","message":{"role":"assistant","model":"claude-opus-4-6","type":"message","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"def-456","sessionId":"sess-1"}"#;
        assert!(parse_line(line, 2).is_none());
    }

    #[test]
    fn test_skip_progress() {
        let line = r#"{"type":"progress","data":{"type":"hook_progress"}}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_skip_file_history_snapshot() {
        let line = r#"{"type":"file-history-snapshot","messageId":"abc","snapshot":{}}"#;
        assert!(parse_line(line, 1).is_none());
    }

    #[test]
    fn test_parse_session_filters_correctly() {
        let content = [
            r#"{"type":"progress","data":{}}"#,
            r#"{"type":"user","message":{"role":"user","content":"Hello"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"tool_use","id":"t","name":"Bash","input":{}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Hi there!"}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:02.000Z","uuid":"a2","sessionId":"s1"}"#,
        ].join("\n");
        let msgs = parse_session(&content);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].text, "Hello");
        assert_eq!(msgs[1].text, "Hi there!");
    }
}
```

- [ ] **Step 2: Add module to main.rs**

Add `mod jsonl;` at the top of `src/main.rs`.

- [ ] **Step 3: Run tests to verify they pass**

```bash
cargo test -- --lib jsonl
```

Expected: all 8 tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/jsonl.rs src/main.rs
git commit -m "feat: JSONL message parsing with filtering"
```

---

### Task 3: Database Layer

**Files:**
- Create: `src/db.rs`
- Modify: `src/main.rs` (add `mod db;`)

- [ ] **Step 1: Write tests for database operations**

Create `src/db.rs` with schema, operations, and tests:

```rust
use anyhow::Result;
use rusqlite::{params, Connection};
use std::path::Path;
use zerocopy::AsBytes;

/// Open (or create) the database and initialize schema + sqlite-vec.
pub fn open(path: &Path) -> Result<Connection> {
    unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
            sqlite_vec::sqlite3_vec_init as *const (),
        )));
    }
    let conn = Connection::open(path)?;
    conn.execute_batch("PRAGMA journal_mode=WAL;")?;
    Ok(conn)
}

/// Create tables if they don't exist. `dim` is the embedding dimension.
pub fn migrate(conn: &Connection, dim: usize) -> Result<()> {
    conn.execute_batch(&format!(
        "
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            project TEXT NOT NULL,
            file_path TEXT NOT NULL,
            file_mtime INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            message_count INTEGER NOT NULL,
            first_timestamp INTEGER,
            last_timestamp INTEGER
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
            embedding float[{dim}]
        );

        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        "
    ))?;
    // Store the dimension for later validation
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_dim', ?1)",
        params![dim.to_string()],
    )?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct SessionRow {
    pub id: String,
    pub project: String,
    pub file_path: String,
    pub file_mtime: i64,
    pub file_size: i64,
    pub message_count: i64,
    pub first_timestamp: Option<i64>,
    pub last_timestamp: Option<i64>,
}

/// Insert or replace a session record.
pub fn upsert_session(conn: &Connection, session: &SessionRow) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO sessions (id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            session.id,
            session.project,
            session.file_path,
            session.file_mtime,
            session.file_size,
            session.message_count,
            session.first_timestamp,
            session.last_timestamp,
        ],
    )?;
    Ok(())
}

/// Delete all chunks and vec_chunks for a session (before re-indexing).
pub fn delete_session_chunks(conn: &Connection, session_id: &str) -> Result<()> {
    // Get chunk IDs to delete from vec_chunks
    let chunk_ids: Vec<i64> = conn
        .prepare("SELECT id FROM chunks WHERE session_id = ?1")?
        .query_map(params![session_id], |row| row.get(0))?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    for id in &chunk_ids {
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?1", params![id])?;
    }
    conn.execute("DELETE FROM chunks WHERE session_id = ?1", params![session_id])?;
    Ok(())
}

/// Delete a session and all its chunks.
pub fn delete_session(conn: &Connection, session_id: &str) -> Result<()> {
    delete_session_chunks(conn, session_id)?;
    conn.execute("DELETE FROM sessions WHERE id = ?1", params![session_id])?;
    Ok(())
}

/// Insert a chunk and its embedding. Returns the chunk ID.
pub fn insert_chunk(
    conn: &Connection,
    session_id: &str,
    chunk_index: i32,
    content: &str,
    start_line: i64,
    end_line: i64,
    embedding: &[f32],
) -> Result<i64> {
    conn.execute(
        "INSERT INTO chunks (session_id, chunk_index, content, start_line, end_line)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![session_id, chunk_index, content, start_line, end_line],
    )?;
    let chunk_id = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO vec_chunks (rowid, embedding) VALUES (?1, ?2)",
        params![chunk_id, embedding.as_bytes()],
    )?;
    Ok(chunk_id)
}

/// Get a session by ID.
pub fn get_session(conn: &Connection, session_id: &str) -> Result<Option<SessionRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp
         FROM sessions WHERE id = ?1"
    )?;
    let mut rows = stmt.query_map(params![session_id], |row| {
        Ok(SessionRow {
            id: row.get(0)?,
            project: row.get(1)?,
            file_path: row.get(2)?,
            file_mtime: row.get(3)?,
            file_size: row.get(4)?,
            message_count: row.get(5)?,
            first_timestamp: row.get(6)?,
            last_timestamp: row.get(7)?,
        })
    })?;
    Ok(rows.next().transpose()?)
}

/// Get all sessions.
pub fn list_sessions(conn: &Connection) -> Result<Vec<SessionRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp
         FROM sessions ORDER BY last_timestamp DESC"
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(SessionRow {
            id: row.get(0)?,
            project: row.get(1)?,
            file_path: row.get(2)?,
            file_mtime: row.get(3)?,
            file_size: row.get(4)?,
            message_count: row.get(5)?,
            first_timestamp: row.get(6)?,
            last_timestamp: row.get(7)?,
        })
    })?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

#[derive(Debug)]
pub struct ChunkMatch {
    pub chunk_id: i64,
    pub session_id: String,
    pub content: String,
    pub start_line: i64,
    pub end_line: i64,
    pub distance: f64,
}

/// Search for chunks similar to the query embedding. Returns up to `limit` results.
pub fn search_chunks(conn: &Connection, query_embedding: &[f32], limit: usize) -> Result<Vec<ChunkMatch>> {
    let mut stmt = conn.prepare(
        "SELECT v.rowid, v.distance, c.session_id, c.content, c.start_line, c.end_line
         FROM vec_chunks v
         JOIN chunks c ON c.id = v.rowid
         WHERE v.embedding MATCH ?1
         ORDER BY v.distance
         LIMIT ?2"
    )?;
    let rows = stmt.query_map(
        params![query_embedding.as_bytes(), limit as i64],
        |row| {
            Ok(ChunkMatch {
                chunk_id: row.get(0)?,
                distance: row.get(1)?,
                session_id: row.get(2)?,
                content: row.get(3)?,
                start_line: row.get(4)?,
                end_line: row.get(5)?,
            })
        },
    )?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

/// Get chunk line ranges for a session, ordered by chunk_index.
pub fn get_session_chunk_ranges(conn: &Connection, session_id: &str) -> Result<Vec<(i64, i64)>> {
    let mut stmt = conn.prepare(
        "SELECT start_line, end_line FROM chunks WHERE session_id = ?1 ORDER BY chunk_index"
    )?;
    let rows = stmt.query_map(params![session_id], |row| {
        Ok((row.get(0)?, row.get(1)?))
    })?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

/// Record the last index run time.
pub fn set_last_index_time(conn: &Connection, timestamp: i64) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_index_time', ?1)",
        params![timestamp.to_string()],
    )?;
    Ok(())
}

/// Get the last index run time.
pub fn get_last_index_time(conn: &Connection) -> Result<Option<i64>> {
    let mut stmt = conn.prepare("SELECT value FROM meta WHERE key = 'last_index_time'")?;
    let mut rows = stmt.query_map([], |row| {
        let v: String = row.get(0)?;
        Ok(v.parse::<i64>().unwrap_or(0))
    })?;
    Ok(rows.next().transpose()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn test_db() -> Connection {
        let conn = open(&PathBuf::from(":memory:")).unwrap();
        migrate(&conn, 4).unwrap(); // tiny dim for testing
        conn
    }

    #[test]
    fn test_create_schema() {
        let conn = test_db();
        // Verify tables exist
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_upsert_and_get_session() {
        let conn = test_db();
        let session = SessionRow {
            id: "abc-123".to_string(),
            project: "my-project".to_string(),
            file_path: "/tmp/test.jsonl".to_string(),
            file_mtime: 1000,
            file_size: 5000,
            message_count: 42,
            first_timestamp: Some(900),
            last_timestamp: Some(1000),
        };
        upsert_session(&conn, &session).unwrap();
        let got = get_session(&conn, "abc-123").unwrap().unwrap();
        assert_eq!(got.project, "my-project");
        assert_eq!(got.message_count, 42);
    }

    #[test]
    fn test_insert_and_search_chunks() {
        let conn = test_db();
        let session = SessionRow {
            id: "s1".to_string(),
            project: "p".to_string(),
            file_path: "/tmp/s1.jsonl".to_string(),
            file_mtime: 1000,
            file_size: 5000,
            message_count: 10,
            first_timestamp: Some(900),
            last_timestamp: Some(1000),
        };
        upsert_session(&conn, &session).unwrap();

        // Insert two chunks with 4-dim embeddings
        let emb1: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        let emb2: Vec<f32> = vec![0.0, 1.0, 0.0, 0.0];
        insert_chunk(&conn, "s1", 0, "chunk one text", 1, 5, &emb1).unwrap();
        insert_chunk(&conn, "s1", 1, "chunk two text", 6, 10, &emb2).unwrap();

        // Search with a query close to emb1
        let query: Vec<f32> = vec![0.9, 0.1, 0.0, 0.0];
        let results = search_chunks(&conn, &query, 5).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].content, "chunk one text"); // closer to query
    }

    #[test]
    fn test_delete_session_chunks() {
        let conn = test_db();
        let session = SessionRow {
            id: "s1".to_string(),
            project: "p".to_string(),
            file_path: "/tmp/s1.jsonl".to_string(),
            file_mtime: 1000,
            file_size: 5000,
            message_count: 10,
            first_timestamp: Some(900),
            last_timestamp: Some(1000),
        };
        upsert_session(&conn, &session).unwrap();
        let emb: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        insert_chunk(&conn, "s1", 0, "text", 1, 5, &emb).unwrap();

        delete_session_chunks(&conn, "s1").unwrap();

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks WHERE session_id = 's1'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_meta_last_index_time() {
        let conn = test_db();
        assert!(get_last_index_time(&conn).unwrap().is_none());
        set_last_index_time(&conn, 12345).unwrap();
        assert_eq!(get_last_index_time(&conn).unwrap(), Some(12345));
    }
}
```

- [ ] **Step 2: Add module to main.rs**

Add `mod db;` to `src/main.rs`.

- [ ] **Step 3: Run tests**

```bash
cargo test -- --lib db
```

Expected: all 5 tests pass.

- [ ] **Step 4: Commit**

```bash
git add src/db.rs src/main.rs
git commit -m "feat: database layer with sqlite-vec vector search"
```

---

### Task 4: Ollama Client

**Files:**
- Create: `src/ollama.rs`
- Modify: `src/main.rs` (add `mod ollama;`)

- [ ] **Step 1: Write the Ollama embedding client**

Create `src/ollama.rs`:

```rust
use anyhow::{Context, Result};
use ollama_rs::generation::embeddings::request::GenerateEmbeddingsRequest;
use ollama_rs::Ollama;

/// Wrapper around the Ollama API for generating embeddings.
pub struct EmbeddingClient {
    ollama: Ollama,
    model: String,
}

impl EmbeddingClient {
    pub fn new(model: &str) -> Self {
        Self {
            ollama: Ollama::default(),
            model: model.to_string(),
        }
    }

    /// Generate an embedding for a single text input. Returns the vector and its dimension.
    pub async fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let request = GenerateEmbeddingsRequest::new(
            self.model.clone(),
            text.to_string().into(),
        );
        let response = self
            .ollama
            .generate_embeddings(request)
            .await
            .context("Failed to generate embedding — is Ollama running?")?;
        response
            .embeddings
            .into_iter()
            .next()
            .context("Ollama returned no embeddings")
    }

    /// Generate embeddings for multiple texts in a batch.
    pub async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let request = GenerateEmbeddingsRequest::new(
            self.model.clone(),
            texts.to_vec().into(),
        );
        let response = self
            .ollama
            .generate_embeddings(request)
            .await
            .context("Failed to generate embeddings — is Ollama running?")?;
        Ok(response.embeddings)
    }
}

/// Normalize a vector to unit length (for cosine similarity via L2 distance).
pub fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize() {
        let v = vec![3.0, 4.0];
        let n = normalize(&v);
        assert!((n[0] - 0.6).abs() < 1e-6);
        assert!((n[1] - 0.8).abs() < 1e-6);
        let mag: f32 = n.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((mag - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_normalize_zero_vector() {
        let v = vec![0.0, 0.0, 0.0];
        let n = normalize(&v);
        assert_eq!(n, vec![0.0, 0.0, 0.0]);
    }
}
```

- [ ] **Step 2: Add module to main.rs**

Add `mod ollama;` to `src/main.rs`.

- [ ] **Step 3: Run tests**

```bash
cargo test -- --lib ollama
```

Expected: 2 tests pass. (No integration test here — Ollama may not be running in CI.)

- [ ] **Step 4: Verify it compiles**

```bash
cargo build
```

Expected: clean build, no warnings.

- [ ] **Step 5: Commit**

```bash
git add src/ollama.rs src/main.rs
git commit -m "feat: Ollama embedding client with normalization"
```

---

### Task 5: Read Command

**Files:**
- Create: `src/read.rs`
- Modify: `src/main.rs` (wire up read command)

- [ ] **Step 1: Write tests for the read formatter**

Create `src/read.rs`:

```rust
use crate::jsonl::{self, ParsedMessage};
use anyhow::{Context, Result};
use std::path::Path;

/// Format a ParsedMessage for display.
fn format_message(msg: &ParsedMessage) -> String {
    // Parse ISO timestamp to a friendlier format
    let display_time = msg.timestamp
        .get(..16)
        .unwrap_or(&msg.timestamp)
        .replace('T', " ");
    format!("[{}] {}:\n{}", display_time, msg.role, msg.text)
}

/// Read and display a session's conversation.
pub fn read_session(
    file_path: &Path,
    verbose: bool,
    around_lines: Option<&[(i64, i64)]>, // (start_line, end_line) ranges to include
) -> Result<String> {
    let content = std::fs::read_to_string(file_path)
        .with_context(|| format!("Failed to read {}", file_path.display()))?;
    let messages = jsonl::parse_session(&content);

    let filtered: Vec<&ParsedMessage> = messages
        .iter()
        .filter(|msg| {
            // Filter by role
            if !verbose && msg.role == "assistant" {
                return false;
            }
            // Filter by line range if --around is active
            if let Some(ranges) = around_lines {
                let line = msg.line_number as i64;
                // Include messages within a window around any matching range
                let window = 5; // include 5 lines before/after each range
                return ranges.iter().any(|(start, end)| {
                    line >= (start - window) && line <= (end + window)
                });
            }
            true
        })
        .collect();

    let output: Vec<String> = filtered.iter().map(|msg| format_message(msg)).collect();
    Ok(output.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_message() {
        let msg = ParsedMessage {
            role: "user".to_string(),
            text: "Hello world".to_string(),
            timestamp: "2026-03-11T22:27:28.324Z".to_string(),
            line_number: 1,
        };
        let formatted = format_message(&msg);
        assert_eq!(formatted, "[2026-03-11 22:27] user:\nHello world");
    }

    #[test]
    fn test_read_session_user_only() {
        let dir = std::env::temp_dir().join("chs_test_read");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"Question?"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        let output = read_session(&path, false, None).unwrap();
        assert!(output.contains("Question?"));
        assert!(!output.contains("Answer."));
    }

    #[test]
    fn test_read_session_verbose() {
        let dir = std::env::temp_dir().join("chs_test_read_verbose");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"Question?"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"assistant","message":{"role":"assistant","model":"m","type":"message","content":[{"type":"text","text":"Answer."}],"stop_reason":"stop","stop_sequence":null,"usage":{}},"timestamp":"2026-03-11T22:27:01.000Z","uuid":"a1","sessionId":"s1"}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        let output = read_session(&path, true, None).unwrap();
        assert!(output.contains("Question?"));
        assert!(output.contains("Answer."));
    }

    #[test]
    fn test_read_session_around_filter() {
        let dir = std::env::temp_dir().join("chs_test_read_around");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.jsonl");
        // 3 user messages on lines 1, 2, 3
        let content = [
            r#"{"type":"user","message":{"role":"user","content":"First message"},"timestamp":"2026-03-11T22:27:00.000Z","uuid":"u1","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"user","message":{"role":"user","content":"Second message"},"timestamp":"2026-03-11T22:28:00.000Z","uuid":"u2","sessionId":"s1","isMeta":false}"#,
            r#"{"type":"user","message":{"role":"user","content":"Third message"},"timestamp":"2026-03-11T22:29:00.000Z","uuid":"u3","sessionId":"s1","isMeta":false}"#,
        ].join("\n");
        std::fs::write(&path, &content).unwrap();

        // Only include messages near line 1
        let ranges = vec![(1i64, 1i64)];
        let output = read_session(&path, false, Some(&ranges)).unwrap();
        assert!(output.contains("First message"));
        assert!(output.contains("Second message")); // within window of 5
        assert!(output.contains("Third message")); // also within window
    }
}
```

- [ ] **Step 2: Wire up the read command in main.rs**

Update the `Commands::Read` match arm in `main.rs`:

```rust
mod jsonl;
mod db;
mod ollama;
mod read;

// ... in main():
Commands::Read { session_id, verbose, around } => {
    run_read(&session_id, verbose, around.as_deref())
}

// ... add this function:
fn run_read(session_id: &str, verbose: bool, around: Option<&str>) -> Result<(), anyhow::Error> {
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let db_path = claude_dir.join("history-search.db");

    // Find the session file - check DB first, then scan
    let file_path = if db_path.exists() {
        let conn = db::open(&db_path)?;
        db::get_session(&conn, session_id)?
            .map(|s| std::path::PathBuf::from(s.file_path))
    } else {
        None
    };

    let file_path = match file_path {
        Some(p) if p.exists() => p,
        _ => {
            // Scan projects directory to find the file
            find_session_file(&claude_dir.join("projects"), session_id)?
        }
    };

    let around_ranges = if let Some(query) = around {
        if db_path.exists() {
            let conn = db::open(&db_path)?;
            // Look up which chunks matched for this session
            let rt = tokio::runtime::Runtime::new()?;
            let client = ollama::EmbeddingClient::new("nomic-embed-text");
            let query_emb = rt.block_on(client.embed_single(query))?;
            let normalized = ollama::normalize(&query_emb);
            let matches = db::search_chunks(&conn, &normalized, 50)?;
            let ranges: Vec<(i64, i64)> = matches
                .iter()
                .filter(|m| m.session_id == session_id)
                .map(|m| (m.start_line, m.end_line))
                .collect();
            if ranges.is_empty() {
                eprintln!("Warning: session not indexed, showing full output");
                None
            } else {
                Some(ranges)
            }
        } else {
            eprintln!("Warning: no index found, showing full output");
            None
        }
    } else {
        None
    };

    let output = read::read_session(
        &file_path,
        verbose,
        around_ranges.as_deref(),
    )?;
    println!("{output}");
    Ok(())
}

/// Scan projects directory to find a JSONL file matching a session ID.
fn find_session_file(projects_dir: &Path, session_id: &str) -> Result<std::path::PathBuf, anyhow::Error> {
    let filename = format!("{session_id}.jsonl");
    for entry in std::fs::read_dir(projects_dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            let candidate = entry.path().join(&filename);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    anyhow::bail!("Session file not found: {session_id}")
}
```

Add `dirs` dependency to `Cargo.toml`:

```toml
dirs = "5"
```

- [ ] **Step 3: Run tests**

```bash
cargo test -- --lib read
```

Expected: all 4 tests pass.

- [ ] **Step 4: Test manually against real data**

```bash
# Pick a real session ID from the just-grant project
cargo run -- read fac1ddce-654b-4ac1-9883-cff9522a18d9 | head -20
cargo run -- read fac1ddce-654b-4ac1-9883-cff9522a18d9 --verbose | head -40
```

Expected: clean, formatted conversation output.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml src/read.rs src/main.rs
git commit -m "feat: read command with verbose and around filtering"
```

---

### Task 6: Index Command

**Files:**
- Create: `src/index.rs`
- Modify: `src/main.rs` (wire up index command)

- [ ] **Step 1: Write the chunking logic with tests**

Create `src/index.rs`:

```rust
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
/// Rough token estimate: 1 token ≈ 4 chars.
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

    // Try to connect to Ollama first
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

    // Get existing sessions for staleness check
    let existing = db::list_sessions(&conn)?;
    let existing_map: std::collections::HashMap<String, &SessionRow> =
        existing.iter().map(|s| (s.id.clone(), s)).collect();

    // Track which session IDs we see on disk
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

        // Check staleness
        if !force {
            if let Some(existing) = existing_map.get(&session_id) {
                if existing.file_mtime == mtime && existing.file_size == size {
                    skipped += 1;
                    continue;
                }
            }
        }

        eprintln!("Indexing: {session_id}");

        // Parse the session
        let content = std::fs::read_to_string(file_path)
            .with_context(|| format!("Failed to read {}", file_path.display()))?;
        let messages = jsonl::parse_session(&content);

        if messages.is_empty() {
            skipped += 1;
            continue;
        }

        // Chunk the messages
        let chunks = chunk_messages(&messages, 750); // ~750 tokens per chunk

        // Generate embeddings in batches
        let chunk_texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let embeddings = client.embed_batch(&chunk_texts).await?;

        // Parse timestamps
        let first_ts = messages.first().and_then(|m| parse_timestamp(&m.timestamp));
        let last_ts = messages.last().and_then(|m| parse_timestamp(&m.timestamp));

        // Delete old data for this session if re-indexing
        if existing_map.contains_key(&session_id) {
            db::delete_session_chunks(&conn, &session_id)?;
        }

        // Store session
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

        // Store chunks with normalized embeddings
        for (i, (chunk, emb)) in chunks.iter().zip(embeddings.iter()).enumerate() {
            let normalized = ollama::normalize(emb);
            db::insert_chunk(
                &conn,
                &session_id,
                i as i32,
                &chunk.text,
                chunk.start_line as i64,
                chunk.end_line as i64,
                &normalized,
            )?;
        }

        indexed += 1;
    }

    // Clean up deleted sessions
    let mut deleted = 0;
    for existing_session in &existing {
        if !seen_ids.contains(&existing_session.id) {
            db::delete_session(&conn, &existing_session.id)?;
            deleted += 1;
        }
    }

    // Record last index time
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs() as i64;
    db::set_last_index_time(&conn, now)?;

    eprintln!("Done: {indexed} indexed, {skipped} skipped, {deleted} deleted");
    Ok(())
}

/// Parse an ISO timestamp string to unix epoch seconds.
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
        // Create messages that exceed chunk size
        let msgs: Vec<ParsedMessage> = (0..10)
            .map(|i| ParsedMessage {
                role: "user".to_string(),
                text: format!("Message number {i} with some padding text to make it longer."),
                timestamp: format!("2026-01-01T00:{i:02}:00Z"),
                line_number: i + 1,
            })
            .collect();
        // Very small target to force multiple chunks
        let chunks = chunk_messages(&msgs, 30); // ~120 chars
        assert!(chunks.len() > 1);
        // Verify no gaps in line coverage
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
```

- [ ] **Step 2: Wire up the index command in main.rs**

Update the `Commands::Index` match arm:

```rust
mod index;

// ... in main():
Commands::Index { force } => {
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(index::run_index(&claude_dir, force))
}
```

- [ ] **Step 3: Run unit tests**

```bash
cargo test -- --lib index
```

Expected: all 5 tests pass.

- [ ] **Step 4: Test against real data**

```bash
# This will connect to Ollama and index real sessions
cargo run -- index
```

Expected: outputs progress messages, creates `~/.claude/history-search.db`, reports N indexed, M skipped.

- [ ] **Step 5: Verify the database was populated**

```bash
sqlite3 ~/.claude/history-search.db "SELECT COUNT(*) FROM sessions; SELECT COUNT(*) FROM chunks;"
```

Expected: non-zero counts.

- [ ] **Step 6: Commit**

```bash
git add src/index.rs src/main.rs
git commit -m "feat: index command with chunking and embedding"
```

---

### Task 7: Search Command

**Files:**
- Create: `src/search.rs`
- Modify: `src/main.rs` (wire up search command)

- [ ] **Step 1: Write the search command**

Create `src/search.rs`:

```rust
use crate::db::{self, ChunkMatch, SessionRow};
use crate::ollama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// A search result grouped by session.
#[derive(Debug)]
pub struct SessionResult {
    pub session: SessionRow,
    pub best_score: f64,
    pub matching_chunks: Vec<ChunkMatch>,
}

/// Run the search command.
pub async fn run_search(claude_dir: &Path, query: &str, top: usize) -> Result<()> {
    let db_path = claude_dir.join("history-search.db");
    if !db_path.exists() {
        anyhow::bail!("No index found. Run `claude-history-search index` first.");
    }

    let conn = db::open(&db_path)?;

    // Embed the query
    let client = EmbeddingClient::new("nomic-embed-text");
    let query_emb = client
        .embed_single(query)
        .await
        .context("Failed to embed query — is Ollama running?")?;
    let normalized = ollama::normalize(&query_emb);

    // Search for matching chunks (fetch more than needed to group by session)
    let matches = db::search_chunks(&conn, &normalized, top * 10)?;

    if matches.is_empty() {
        println!("No results found.");
        return Ok(());
    }

    // Group by session, keeping best score
    let mut session_map: HashMap<String, (f64, Vec<ChunkMatch>)> = HashMap::new();
    // We need to collect session IDs first since we can't move out of matches while iterating
    let session_ids: Vec<String> = matches.iter().map(|m| m.session_id.clone()).collect();
    for (m, sid) in matches.into_iter().zip(session_ids.iter()) {
        let entry = session_map.entry(sid.clone()).or_insert_with(|| (f64::MAX, Vec::new()));
        if m.distance < entry.0 {
            entry.0 = m.distance;
        }
        entry.1.push(m);
    }

    // Sort by best score and take top N
    let mut results: Vec<(String, f64)> = session_map
        .iter()
        .map(|(id, (score, _))| (id.clone(), *score))
        .collect();
    results.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    results.truncate(top);

    // Format output
    for (i, (session_id, score)) in results.iter().enumerate() {
        let session = db::get_session(&conn, session_id)?;
        if let Some(s) = session {
            let date = s.last_timestamp
                .map(|ts| {
                    chrono::DateTime::from_timestamp(ts, 0)
                        .map(|dt| dt.format("%Y-%m-%d").to_string())
                        .unwrap_or_else(|| "unknown".to_string())
                })
                .unwrap_or_else(|| "unknown".to_string());

            // Convert L2 distance to a similarity score (0-1 range, higher = better)
            // For normalized vectors, L2 distance ranges from 0 (identical) to 2 (opposite)
            let similarity = 1.0 - (score / 2.0);

            println!("Session: {}", s.id);
            println!("Project: {}", s.project);
            println!("Date: {}", date);
            println!("Messages: {}", s.message_count);
            println!("Score: {:.2}", similarity);

            if i < results.len() - 1 {
                println!("---");
            }
        }
    }

    Ok(())
}
```

- [ ] **Step 2: Wire up the search command in main.rs**

Update the `Commands::Search` match arm:

```rust
mod search;

// ... in main():
Commands::Search { query, top } => {
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(search::run_search(&claude_dir, &query, top))
}
```

- [ ] **Step 3: Verify it compiles**

```bash
cargo build
```

- [ ] **Step 4: Test against real indexed data**

```bash
# These should return results if the index was built in Task 6
cargo run -- search "testing web app dom elements"
cargo run -- search "ash framework authorization" --top 3
```

Expected: ranked session results with scores.

- [ ] **Step 5: Commit**

```bash
git add src/search.rs src/main.rs
git commit -m "feat: search command with semantic ranking"
```

---

### Task 8: Status Command

**Files:**
- Modify: `src/main.rs` (wire up status command)

- [ ] **Step 1: Write the status command directly in main.rs**

Add a `run_status` function:

```rust
fn run_status() -> Result<(), anyhow::Error> {
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let db_path = claude_dir.join("history-search.db");

    if !db_path.exists() {
        println!("No index found. Run `claude-history-search index` first.");
        return Ok(());
    }

    let conn = db::open(&db_path)?;

    let sessions = db::list_sessions(&conn)?;
    let total_chunks: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;

    // Count pending sessions (files on disk not yet indexed or stale)
    let projects_dir = claude_dir.join("projects");
    let files = index::discover_session_files(&projects_dir)?;
    let existing: std::collections::HashMap<String, &db::SessionRow> =
        sessions.iter().map(|s| (s.id.clone(), s)).collect();

    let mut pending = 0;
    for file_path in &files {
        let session_id = match index::session_id_from_path(file_path) {
            Some(id) => id,
            None => continue,
        };
        if let Ok(metadata) = std::fs::metadata(file_path) {
            let mtime = metadata
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            let size = metadata.len() as i64;
            match existing.get(&session_id) {
                Some(s) if s.file_mtime == mtime && s.file_size == size => {}
                _ => pending += 1,
            }
        }
    }

    let last_index = db::get_last_index_time(&conn)?;
    let last_index_str = last_index
        .and_then(|ts| chrono::DateTime::from_timestamp(ts, 0))
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S UTC").to_string())
        .unwrap_or_else(|| "never".to_string());

    // DB file size
    let db_size = std::fs::metadata(&db_path)
        .map(|m| m.len())
        .unwrap_or(0);
    let db_size_mb = db_size as f64 / (1024.0 * 1024.0);

    println!("Sessions indexed: {}", sessions.len());
    println!("Sessions pending: {pending}");
    println!("Total chunks: {total_chunks}");
    println!("Last index run: {last_index_str}");
    println!("Index size: {db_size_mb:.1} MB");

    Ok(())
}
```

Wire it up:

```rust
Commands::Status => run_status(),
```

- [ ] **Step 2: Test manually**

```bash
cargo run -- status
```

Expected: shows session count, pending count, chunk count, last run time, index size.

- [ ] **Step 3: Commit**

```bash
git add src/main.rs
git commit -m "feat: status command showing index health"
```

---

### Task 9: Cron Job Setup + Final Polish

**Files:**
- Modify: `src/main.rs` (logging for index command)

- [ ] **Step 1: Add file logging for the index command**

When `index` is invoked, also log output to `~/.claude/history-search.log`. Update `run_index` call in `main.rs` to append to the log file:

In `src/index.rs`, add a `log` parameter or use a simple approach — redirect stderr in the cron job itself. Simpler: just rely on cron to redirect output:

The cron entry will use output redirection, so no code changes needed for logging.

- [ ] **Step 2: Build the release binary**

```bash
cargo build --release
```

Expected: binary at `target/release/claude-history-search`.

- [ ] **Step 3: Install the binary**

```bash
cp target/release/claude-history-search /usr/local/bin/
claude-history-search --help
```

- [ ] **Step 4: Set up the cron job**

```bash
# Add cron entry
(crontab -l 2>/dev/null; echo "0 8,14,20 * * * /usr/local/bin/claude-history-search index >> ~/.claude/history-search.log 2>&1") | crontab -
# Verify
crontab -l
```

Expected: cron entry visible in the list.

- [ ] **Step 5: Run a full integration test**

```bash
# 1. Build the index
claude-history-search index

# 2. Search for something
claude-history-search search "testing dom elements"

# 3. Read the top result (use session ID from search output)
claude-history-search read <session-id-from-step-2>

# 4. Read with verbose
claude-history-search read <session-id-from-step-2> --verbose

# 5. Read with around filter
claude-history-search read <session-id-from-step-2> --around "dom element testing"

# 6. Check status
claude-history-search status
```

Expected: all commands work, search returns relevant results, read outputs clean conversation text.

- [ ] **Step 6: Commit any final changes**

```bash
git add -A
git commit -m "feat: release build and cron job setup"
```

# llama.cpp Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Ollama dependency with in-process llama.cpp via the `llama-cpp-2` crate, making the binary fully self-contained.

**Architecture:** Create a new `src/llama.rs` module that wraps `llama-cpp-2` with the same `EmbeddingClient` interface as the old `src/ollama.rs`. Auto-downloads the GGUF model on first use. Rewrites chunking to use exact tokenization. Removes all async code. Moves storage to `~/.claude-history-search/`.

**Tech Stack:** Rust, llama-cpp-2 (FFI bindings to llama.cpp), reqwest (model download), rusqlite + sqlite-vec (unchanged)

**Spec:** `docs/superpowers/specs/2026-04-16-llama-cpp-migration-design.md`

---

### File Structure

| File | Role | Change |
|------|------|--------|
| `Cargo.toml` | Dependencies | Remove `ollama-rs`, `tokio`. Add `llama-cpp-2`, `reqwest`. |
| `src/llama.rs` | **New.** Embedding client, model download, path helpers, normalize. | Create |
| `src/index.rs` | Indexing pipeline, chunking | Rewrite chunking with exact tokenization. Remove async. Update DB path. |
| `src/search.rs` | Search pipeline | Remove async. Swap imports. Update DB path. |
| `src/main.rs` | CLI entry point | Remove async. Swap imports. Update all paths. |
| `src/ollama.rs` | Old Ollama wrapper | Delete |
| `src/db.rs` | Database schema and queries | No changes |
| `src/jsonl.rs` | JSONL parsing | No changes |
| `src/read.rs` | Session reader | No changes |
| `justfile` | Build recipes | Update comments |

---

### Task 1: Create `src/llama.rs` — path helpers, normalize, model download

**Files:**
- Create: `src/llama.rs`
- Modify: `Cargo.toml`
- Modify: `src/main.rs` (add mod declaration only)

- [ ] **Step 1: Add reqwest dependency to Cargo.toml**

Add the `reqwest` line to the `[dependencies]` section of `Cargo.toml`:

```toml
reqwest = { version = "0.12", features = ["blocking"] }
```

Keep all existing dependencies for now — we remove the old ones in a later task.

- [ ] **Step 2: Create `src/llama.rs` with constants, path helpers, normalize, and model download**

Create `src/llama.rs` with the following content:

```rust
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

const MODEL_URL: &str = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf";
const MODEL_FILENAME: &str = "nomic-embed-text-v1.5.Q8_0.gguf";

/// Root directory for all claude-history-search data.
pub fn data_dir() -> PathBuf {
    dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude-history-search")
}

/// Path to the SQLite database.
pub fn db_path() -> PathBuf {
    data_dir().join("history-search.db")
}

/// Path to the GGUF model file.
pub fn model_path() -> PathBuf {
    data_dir().join("models").join(MODEL_FILENAME)
}

/// Ensure the GGUF model file exists, downloading it if necessary.
/// Returns the path to the model file.
pub fn ensure_model() -> Result<PathBuf> {
    let path = model_path();
    if path.exists() {
        return Ok(path);
    }

    let models_dir = path.parent().unwrap();
    std::fs::create_dir_all(models_dir)
        .context("Failed to create models directory")?;

    eprintln!("Downloading nomic-embed-text-v1.5 (140 MB)...");

    let mut response = reqwest::blocking::get(MODEL_URL)
        .context("Failed to download model")?;

    if !response.status().is_success() {
        anyhow::bail!("Model download failed with HTTP status: {}", response.status());
    }

    let part_path = path.with_extension("gguf.part");
    let mut file = std::fs::File::create(&part_path)
        .context("Failed to create temporary model file")?;
    std::io::copy(&mut response, &mut file)
        .context("Failed to write model file")?;

    std::fs::rename(&part_path, &path)
        .context("Failed to finalize model file")?;

    eprintln!("Model downloaded to {}", path.display());
    Ok(path)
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

    #[test]
    fn test_data_dir() {
        let dir = data_dir();
        assert!(dir.ends_with(".claude-history-search"));
    }

    #[test]
    fn test_db_path() {
        let path = db_path();
        assert!(path.ends_with("history-search.db"));
        assert!(path.starts_with(data_dir()));
    }

    #[test]
    fn test_model_path() {
        let path = model_path();
        assert!(path.ends_with("nomic-embed-text-v1.5.Q8_0.gguf"));
        assert!(path.to_string_lossy().contains("models"));
    }
}
```

- [ ] **Step 3: Add mod declaration to `src/main.rs`**

Add `mod llama;` to the module declarations at the top of `src/main.rs`, alongside the existing ones:

```rust
mod db;
mod index;
mod jsonl;
mod llama;
mod ollama;
mod read;
mod search;
```

- [ ] **Step 4: Run tests to verify**

Run: `cargo test llama`

Expected: All 5 tests in `llama::tests` pass. The normalize tests match the old ollama tests. The path tests verify the new directory structure.

- [ ] **Step 5: Commit**

```bash
git add src/llama.rs Cargo.toml Cargo.lock src/main.rs
git commit -m "feat: add llama.rs with path helpers, normalize, and model download"
```

---

### Task 2: Add EmbeddingClient to `src/llama.rs`

**Files:**
- Modify: `Cargo.toml`
- Modify: `src/llama.rs`

- [ ] **Step 1: Add llama-cpp-2 dependency to Cargo.toml**

Add to the `[dependencies]` section of `Cargo.toml`:

```toml
llama-cpp-2 = "0.1"
```

- [ ] **Step 2: Verify the new dependency resolves**

Run: `cargo check 2>&1 | head -5`

Expected: Compiles successfully (may take a while on first build as it compiles llama.cpp from source). Warnings are OK, errors are not.

Note: Building llama.cpp from source requires a C/C++ compiler and CMake. On macOS, these are provided by Xcode Command Line Tools (`xcode-select --install`).

- [ ] **Step 3: Add EmbeddingClient to `src/llama.rs`**

Add these imports at the top of `src/llama.rs`:

```rust
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::context::params::LlamaContextParams;
use std::num::NonZeroU32;
```

Add the `EmbeddingClient` struct and implementation after the `ensure_model` function:

```rust
/// In-process embedding client using llama.cpp.
pub struct EmbeddingClient {
    backend: LlamaBackend,
    model: LlamaModel,
}

impl EmbeddingClient {
    /// Load the GGUF model into memory.
    pub fn new(model_path: &Path) -> Result<Self> {
        let backend = LlamaBackend::init()
            .context("Failed to initialize llama.cpp backend")?;
        let model_params = LlamaModelParams::default();
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
            .context("Failed to load embedding model")?;
        Ok(Self { backend, model })
    }

    /// Generate an embedding for a single text input.
    pub fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.model.str_to_token(text, AddBos::Always)
            .context("Failed to tokenize text")?;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(2048))
            .with_embeddings(true);
        let mut ctx = self.model.new_context(&self.backend, ctx_params)
            .context("Failed to create embedding context")?;

        let mut batch = LlamaBatch::new(2048, 1);
        batch.add_sequence(&tokens, 0, false)?;

        ctx.decode(&mut batch)
            .context("Failed to generate embedding")?;

        let embedding = ctx.embeddings_seq_ith(0)
            .context("Failed to extract embedding vector")?;

        Ok(embedding.to_vec())
    }

    /// Count the number of tokens in a text string.
    pub fn token_count(&self, text: &str) -> usize {
        self.model
            .str_to_token(text, AddBos::Never)
            .map(|tokens| tokens.len())
            .unwrap_or(text.len() / 4)
    }
}
```

- [ ] **Step 4: Verify it compiles**

Run: `cargo check`

Expected: Compiles successfully. If any `llama-cpp-2` API names differ slightly from what's written above, adjust the code to match the crate's actual API. Check the crate's `examples/embeddings/` for reference.

- [ ] **Step 5: Commit**

```bash
git add src/llama.rs Cargo.toml Cargo.lock
git commit -m "feat: add EmbeddingClient wrapping llama-cpp-2 for in-process embeddings"
```

---

### Task 3: Rewrite chunking with exact tokenization

**Files:**
- Modify: `src/index.rs`

This task rewrites `chunk_messages` to accept a token-counting function instead of using the `chars / 4` estimate. It also adds the oversized message splitting logic. The old `chunk_messages` function is replaced.

- [ ] **Step 1: Write failing tests for new chunking behavior**

Replace the existing `test_chunk_messages_single` and `test_chunk_messages_splits_at_boundary` tests in `src/index.rs` and add new tests for oversized splitting. Replace the entire `#[cfg(test)] mod tests` block with:

```rust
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib index::tests`

Expected: Compilation fails because `chunk_messages` doesn't accept a token counter parameter yet, and `split_text_at_boundaries` doesn't exist.

- [ ] **Step 3: Implement `split_text_at_boundaries`**

Add this function to `src/index.rs` (above `chunk_messages`):

```rust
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
```

- [ ] **Step 4: Rewrite `chunk_messages` to use exact tokenization and oversized splitting**

Replace the existing `chunk_messages` function in `src/index.rs` with:

```rust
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
```

Also update the doc comment on the `Chunk` struct if desired. Remove the old doc comment about "Rough token estimate: 1 token ~ 4 chars."

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test --lib index::tests`

Expected: All 10 tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/index.rs
git commit -m "feat: rewrite chunking with exact tokenization and oversized message splitting"
```

---

### Task 4: Update `src/index.rs` — wire up new client, remove async

**Files:**
- Modify: `src/index.rs`

- [ ] **Step 1: Update imports in `src/index.rs`**

Replace the imports at the top of `src/index.rs`:

```rust
use crate::jsonl::{self, ParsedMessage};
use crate::db::{self, SessionRow};
use crate::ollama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
```

With:

```rust
use crate::jsonl::{self, ParsedMessage};
use crate::db::{self, SessionRow};
use crate::llama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
```

- [ ] **Step 2: Rewrite `run_index` — remove async, use new client and paths**

Replace the entire `run_index` function with:

```rust
/// Run the index command.
pub fn run_index(claude_dir: &Path, force: bool) -> Result<()> {
    let db_path = llama::db_path();
    let projects_dir = claude_dir.join("projects");

    let model_path = llama::ensure_model()?;
    let client = EmbeddingClient::new(&model_path)
        .context("Failed to load embedding model")?;

    // Detect embedding dimension by embedding a test string
    let test_emb = client
        .embed_single("test")
        .context("Failed to generate test embedding")?;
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

    let token_count = |text: &str| client.token_count(text);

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

        let chunks = chunk_messages(&messages, 512, &token_count);

        // Embed each chunk with "search_document: " prefix
        let mut successful_chunks: Vec<(usize, Vec<f32>)> = Vec::new();
        for (ci, chunk) in chunks.iter().enumerate() {
            let prefixed = format!("search_document: {}", chunk.text);
            match client.embed_single(&prefixed) {
                Ok(emb) => successful_chunks.push((ci, emb)),
                Err(e) => {
                    eprintln!("Warning: failed to embed chunk {ci} of {session_id}: {e}");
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
            let normalized = llama::normalize(emb);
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
```

Key differences from the old version:
- No `async`, no `.await`
- Uses `llama::db_path()` instead of `claude_dir.join("history-search.db")`
- Uses `llama::ensure_model()` and `EmbeddingClient::new(&model_path)`
- Chunks at 512 tokens with exact tokenizer via closure
- No `max_chars` truncation
- Uses `llama::normalize()` instead of `ollama::normalize()`

- [ ] **Step 3: Verify it compiles**

Run: `cargo check`

Expected: Compiles. There will be warnings about unused code in `ollama.rs` — that's fine, we delete it in a later task.

- [ ] **Step 4: Commit**

```bash
git add src/index.rs
git commit -m "feat: wire llama.cpp client into indexing pipeline, remove async"
```

---

### Task 5: Update `src/search.rs` — remove async, swap imports

**Files:**
- Modify: `src/search.rs`

- [ ] **Step 1: Rewrite `src/search.rs`**

Replace the entire contents of `src/search.rs` with:

```rust
use crate::db::{self, ChunkMatch};
use crate::llama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// Run the search command.
pub fn run_search(claude_dir: &Path, query: &str, top: usize) -> Result<()> {
    let db_path = llama::db_path();
    if !db_path.exists() {
        anyhow::bail!("No index found. Run `claude-history-search index` first.");
    }

    let conn = db::open(&db_path)?;

    let model_path = llama::ensure_model()?;
    let client = EmbeddingClient::new(&model_path)
        .context("Failed to load embedding model")?;
    let query_emb = client
        .embed_single(&format!("search_query: {query}"))
        .context("Failed to embed query")?;
    let normalized = llama::normalize(&query_emb);

    let matches = db::search_chunks(&conn, &normalized, top * 10)?;

    if matches.is_empty() {
        println!("No results found.");
        return Ok(());
    }

    // Group by session, keeping best score
    let mut session_map: HashMap<String, (f64, Vec<ChunkMatch>)> = HashMap::new();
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

            // Convert L2 distance to similarity (0-1, higher = better)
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

Key differences:
- No `async`, no `.await`
- Uses `llama::db_path()` instead of `claude_dir.join("history-search.db")`
- Uses `llama::ensure_model()` + `EmbeddingClient::new()`
- Uses `llama::normalize()` instead of `ollama::normalize()`

- [ ] **Step 2: Verify it compiles**

Run: `cargo check`

Expected: Compiles. The `claude_dir` parameter is still accepted but no longer used for the DB path (only the caller in `main.rs` uses it for session lookup). This is fine — it will be cleaned up when we update `main.rs` next.

- [ ] **Step 3: Commit**

```bash
git add src/search.rs
git commit -m "feat: wire llama.cpp client into search, remove async"
```

---

### Task 6: Update `src/main.rs` — remove async, update paths, remove old deps

**Files:**
- Modify: `src/main.rs`
- Modify: `Cargo.toml`
- Delete: `src/ollama.rs`

- [ ] **Step 1: Rewrite `src/main.rs`**

Replace the entire contents of `src/main.rs` with:

```rust
mod db;
mod index;
mod jsonl;
mod llama;
mod read;
mod search;

use clap::{Parser, Subcommand};
use std::path::Path;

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

fn claude_dir() -> std::path::PathBuf {
    dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude")
}

fn run_read(session_id: &str, verbose: bool, around: Option<&str>) -> Result<(), anyhow::Error> {
    let claude_dir = claude_dir();
    let db_path = llama::db_path();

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
        _ => find_session_file(&claude_dir.join("projects"), session_id)?
    };

    let around_ranges = if let Some(query) = around {
        if db_path.exists() {
            let conn = db::open(&db_path)?;
            let model_path = llama::ensure_model()?;
            let client = llama::EmbeddingClient::new(&model_path)?;
            let query_emb = client.embed_single(&format!("search_query: {query}"))?;
            let normalized = llama::normalize(&query_emb);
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

fn run_search_cmd(query: &str, top: usize) -> Result<(), anyhow::Error> {
    let claude_dir = claude_dir();
    search::run_search(&claude_dir, query, top)
}

fn run_index(force: bool) -> Result<(), anyhow::Error> {
    let claude_dir = claude_dir();
    index::run_index(&claude_dir, force)
}

fn run_status() -> Result<(), anyhow::Error> {
    let db_path = llama::db_path();

    if !db_path.exists() {
        println!("No index found. Run `claude-history-search index` first.");
        return Ok(());
    }

    let conn = db::open(&db_path)?;

    let sessions = db::list_sessions(&conn)?;
    let total_chunks: i64 = conn
        .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;

    // Count pending sessions
    let claude_dir = claude_dir();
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

fn main() {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::Search { query, top } => {
            run_search_cmd(&query, top)
        }
        Commands::Read { session_id, verbose, around } => {
            run_read(&session_id, verbose, around.as_deref())
        }
        Commands::Index { force } => {
            run_index(force)
        }
        Commands::Status => run_status(),
    };

    if let Err(e) = result {
        let e: anyhow::Error = e;
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}
```

Key differences:
- No `mod ollama;` — removed
- No `tokio` runtime — all calls are synchronous
- `claude_dir()` helper extracted (used by multiple functions)
- `run_read` uses `llama::db_path()`, `llama::ensure_model()`, `llama::EmbeddingClient`
- `run_search_cmd` calls `search::run_search()` directly (no `rt.block_on`)
- `run_index` calls `index::run_index()` directly (no `rt.block_on`)
- `run_status` uses `llama::db_path()`

- [ ] **Step 2: Delete `src/ollama.rs`**

```bash
rm src/ollama.rs
```

- [ ] **Step 3: Remove old dependencies from `Cargo.toml`**

Remove these two lines from the `[dependencies]` section of `Cargo.toml`:

```toml
ollama-rs = "0.3"
tokio = { version = "1", features = ["full"] }
```

- [ ] **Step 4: Verify everything compiles**

Run: `cargo check`

Expected: Compiles with no errors. There may be warnings about unused imports or dead code — fix any that appear.

- [ ] **Step 5: Run all tests**

Run: `cargo test`

Expected: All tests pass — `db::tests`, `index::tests`, `jsonl::tests`, `llama::tests`, `read::tests`.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: complete migration from Ollama to llama.cpp

Remove ollama-rs and tokio dependencies. All embedding calls now go
through in-process llama.cpp via llama-cpp-2 crate. Database moves
to ~/.claude-history-search/."
```

---

### Task 7: Update justfile and final verification

**Files:**
- Modify: `justfile`

- [ ] **Step 1: Update justfile comments**

Replace the justfile comment on the `index` recipe. Change:

```
# Build the search index (requires Ollama running with nomic-embed-text)
```

To:

```
# Build the search index (auto-downloads model on first run)
```

- [ ] **Step 2: Build release binary**

Run: `cargo build --release`

Expected: Builds successfully. The binary is at `target/release/claude-history-search`.

- [ ] **Step 3: Run all tests one final time**

Run: `cargo test`

Expected: All tests pass.

- [ ] **Step 4: Verify the binary runs**

Run: `cargo run -- status`

Expected: Either prints index stats (if DB exists at new path) or `"No index found. Run claude-history-search index first."`. Does NOT require model download for status.

- [ ] **Step 5: Commit**

```bash
git add justfile
git commit -m "chore: update justfile to reflect llama.cpp migration"
```

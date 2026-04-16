# Design: Migrate from Ollama to llama.cpp

**Date:** 2026-04-16
**Status:** Approved

## Motivation

Eliminate the Ollama dependency entirely. Ollama's VC funding and poor history of open source attribution make it an unreliable long-term dependency. Replace with llama.cpp, which is MIT-licensed and community-maintained.

## Approach

Drop-in replacement: swap `ollama-rs` with `llama-cpp-2` (Rust FFI bindings that bundle llama.cpp from source). The embedding model (nomic-embed-text-v1.5) runs in-process — no external server or daemon required. The binary becomes fully self-contained.

## Dependency Changes

**Remove:**
- `ollama-rs` — Ollama client
- `tokio` — async runtime, only needed because `ollama-rs` was async

**Add:**
- `llama-cpp-2` — Rust FFI bindings to llama.cpp. Bundles and builds llama.cpp from source. Actively maintained (537 GitHub stars, 155K recent crates.io downloads).
- `reqwest = { version = "0.12", features = ["blocking"] }` — one-time model download from HuggingFace

**Keep:** `rusqlite`, `sqlite-vec`, `clap`, `serde`, `serde_json`, `chrono`, `zerocopy`, `anyhow`, `dirs`

## Embedding Module (`src/llama.rs`)

Replaces `src/ollama.rs` with the same public interface, minus async.

**Struct:**
```rust
pub struct EmbeddingClient {
    model: LlamaModel,
    backend: LlamaBackend,
}
```

**Methods:**
- `new(model_path: &Path) -> Result<Self>` — loads the GGUF file into memory
- `embed_single(&self, text: &str) -> Result<Vec<f32>>` — tokenizes, batches, decodes, returns pooled embedding
- `normalize(v: &[f32]) -> Vec<f32>` — L2 normalization, unchanged from current implementation

**Context parameters:** `with_embeddings(true)`, mean pooling, 2048-token context size.

**Caller changes:**
- `EmbeddingClient::new("nomic-embed-text")` becomes `EmbeddingClient::new(&model_path)?`
- All `.await` removed
- Error messages change from "Is Ollama running?" to "Failed to load model" / "Failed to generate embedding"

## Model Download and Management

**Storage:** `~/.claude-history-search/models/nomic-embed-text-v1.5.Q8_0.gguf`

**Source URL:** `https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf` (~140 MB)

**Download flow** (runs on any command that needs embeddings: `index`, `search`, `read --around`):

1. Check if the GGUF file exists at the expected path
2. If missing, print `"Downloading nomic-embed-text-v1.5 (140 MB)..."` and fetch via `reqwest::blocking::get()`
3. Write to a temp file (`*.part`) first, rename on completion — interrupted downloads don't leave corrupt files
4. Load the model from the path

**No CLI flag or config for model path.** The model name and URL are constants in `llama.rs`.

The `status` command does not need embeddings and skips the download/load entirely.

## Improved Chunking and Embedding Pipeline

### Changes from current approach

1. **Exact tokenization** — `chunk_messages` uses `model.str_to_token()` to count tokens per message, replacing the `chars / 4` estimate
2. **Target chunk size: 512 tokens** — increased from 400, now precisely measured. Supported by benchmark evidence (Chroma research: 400 tokens achieved 89.5% recall; 256-512 range consistently validated across studies).
3. **Oversized message splitting** — messages exceeding 512 tokens are split at natural boundaries rather than truncated:
   - First: paragraph boundaries (`\n\n`)
   - Then: line boundaries (`\n`)
   - Last resort: token boundary at 512 tokens
   - Each sub-segment becomes its own chunk. No content is ever lost.
4. **Remove skip-on-failure loop** — chunks are guaranteed to fit the 2048-token context. Embedding failures become exceptional (OOM, corrupted model), handled via normal error propagation.
5. **Context size: 2048 tokens** — nomic-embed-text's native training length
6. **Remove char-based truncation** — no more `max_chars = 1600`

### Chunking algorithm

1. For each message, compute exact token count via `model.str_to_token()`
2. If adding the message to the current chunk stays within 512 tokens, add it
3. If the message doesn't fit but is ≤512 tokens on its own, flush the current chunk, start a new one with this message
4. If the message exceeds 512 tokens, flush the current chunk, then split the message at paragraph → line → token boundaries, emitting each sub-segment as its own chunk

### What stays the same

- Message-aligned boundaries where possible (splitting only for oversized messages)
- `"search_document: "` / `"search_query: "` task prefixes in callers
- L2 normalization before storage
- sqlite-vec for vector search

## Storage and Database

**New directory structure:**
```
~/.claude-history-search/
├── models/
│   └── nomic-embed-text-v1.5.Q8_0.gguf
└── history-search.db
```

- Brand new database at a new path — no migration logic needed
- Same schema as today (sessions, chunks, vec_chunks, meta)
- The old `~/.claude/history-search.db` is ignored entirely
- The `status` command reports the new path

## Async Removal

All async/await is removed. With llama.cpp in-process, all embedding calls are synchronous.

- `main.rs`: `#[tokio::main] async fn main()` becomes `fn main()`
- `index.rs`: `pub async fn run_index(...)` becomes `pub fn run_index(...)`
- `search.rs`: `pub async fn run_search(...)` becomes `pub fn run_search(...)`
- All `.await` calls removed
- `tokio` dependency removed from `Cargo.toml`
- Model download uses `reqwest::blocking`

## File-Level Change Summary

| File | Change |
|------|--------|
| `Cargo.toml` | Remove `ollama-rs`, `tokio`. Add `llama-cpp-2`, `reqwest` (blocking). |
| `src/ollama.rs` | Delete entirely. |
| `src/llama.rs` | New file. `EmbeddingClient` wrapping `LlamaModel`/`LlamaBackend`. Auto-downloads GGUF on first use. `embed_single()`, `normalize()`. |
| `src/main.rs` | Remove async. Update imports from `ollama` to `llama`. Change DB path to `~/.claude-history-search/`. Pass model reference to chunker. |
| `src/index.rs` | Remove async. Use exact tokenization for chunking. Implement oversized message splitting. Remove char truncation and skip-on-failure. |
| `src/search.rs` | Remove async. Update imports. |
| `src/read.rs` | No changes. |
| `src/db.rs` | No changes. |
| `src/jsonl.rs` | No changes. |

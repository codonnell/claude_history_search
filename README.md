# claude-history-search

Semantically search your Claude Code conversation history from the command line.

Claude Code stores every conversation as JSONL under `~/.claude/projects/`. This tool builds a local vector index of those conversations using [llama.cpp](https://github.com/ggml-org/llama.cpp) + [nomic-embed-text](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF), then lets you search them by topic rather than by exact keyword. The embedding model runs in-process — no external server or daemon required. Everything stays on your machine.

## Prerequisites

- [Rust](https://rustup.rs) (stable toolchain)
- [just](https://github.com/casey/just) — `brew install just`
- A C/C++ compiler and CMake (for building llama.cpp from source):
  ```sh
  # macOS
  xcode-select --install
  brew install cmake
  ```

## Installation

```sh
git clone https://github.com/codonnell/claude_history_search.git
cd claude_history_search
just install
```

This builds a release binary and copies it to `~/.local/bin/claude-history-search`. Make sure `~/.local/bin` is on your `PATH`.

Build the initial index. On first run, the embedding model (~140 MB) is automatically downloaded from HuggingFace:

```sh
claude-history-search index
```

### Optional: keep the index fresh via cron

Add an entry to `crontab -e` to re-index three times a day:

```
0 8,14,20 * * * /Users/YOU/.local/bin/claude-history-search index >> /Users/YOU/.claude/history-search.log 2>&1
```

## Usage

```sh
# Search conversations by topic
claude-history-search search "bulk role selection in the policy editor"

# Read a session by ID (user + assistant messages)
claude-history-search read <session-id>

# Show only user messages
claude-history-search read <session-id> --user-only

# Only show messages near chunks relevant to a query
claude-history-search read <session-id> --around "database migration"

# Rebuild or refresh the index
claude-history-search index
claude-history-search index --force   # re-index everything

# Show index health
claude-history-search status
```

## Local development

```sh
# Run tests
just test

# Build without installing
just build

# Run from source against your real history
cargo run -- search "your query"
cargo run -- status
```

The project is a single Cargo workspace. Key modules:

- `src/main.rs` — CLI entry point and subcommand dispatch
- `src/jsonl.rs` — parses Claude Code session JSONL files
- `src/index.rs` — chunking, embedding, and index building
- `src/search.rs` — query embedding and ranked session output
- `src/read.rs` — session playback (full, or `--user-only`)
- `src/db.rs` — SQLite schema with the [`sqlite-vec`](https://github.com/asg017/sqlite-vec) virtual table
- `src/llama.rs` — in-process embedding client using `llama-cpp-2`, model download

Data lives under `~/.claude-history-search/`:
- `models/nomic-embed-text-v1.5.Q8_0.gguf` — the embedding model (auto-downloaded)
- `history-search.db` — the vector index (delete to start fresh)

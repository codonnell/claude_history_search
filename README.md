# claude-history-search

Semantically search your Claude Code conversation history from the command line.

Claude Code stores every conversation as JSONL under `~/.claude/projects/`. This tool builds a local vector index of those conversations using [Ollama](https://ollama.com) + [nomic-embed-text](https://ollama.com/library/nomic-embed-text), then lets you search them by topic rather than by exact keyword. Everything stays on your machine — no data leaves your computer.

## Prerequisites

- [Rust](https://rustup.rs) (stable toolchain)
- [just](https://github.com/casey/just) — `brew install just`
- [Ollama](https://ollama.com) running locally with the `nomic-embed-text` model pulled:
  ```sh
  ollama pull nomic-embed-text
  ```

## Installation

```sh
git clone https://github.com/chrisodonnell/claude_history_search.git
cd claude_history_search
just install
```

This builds a release binary and copies it to `~/.local/bin/claude-history-search`. Make sure `~/.local/bin` is on your `PATH`.

Build the initial index (this takes a few minutes on a large history):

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

# Read a session by ID (user messages only)
claude-history-search read <session-id>

# Include assistant responses
claude-history-search read <session-id> --verbose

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
- `src/read.rs` — session playback (user-only or verbose)
- `src/db.rs` — SQLite schema with the [`sqlite-vec`](https://github.com/asg017/sqlite-vec) virtual table
- `src/ollama.rs` — thin wrapper around `ollama-rs` for embeddings

The index lives at `~/.claude/history-search.db`. Delete it to start fresh.

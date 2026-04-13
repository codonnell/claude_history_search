# Claude History Search — Design Spec

## Overview

A Rust CLI tool for semantically searching Claude Code conversation history. The primary consumer is Claude itself during conversations — the user asks Claude to find a past conversation about a topic, Claude runs this tool to locate and read it.

## Problem

Claude Code stores conversation history as JSONL files in `~/.claude/projects/<project>/`. Searching these files today requires ad-hoc Python scripts that are slow, hard to whitelist, and dump raw JSON that wastes tokens. The user needs a fast, safe, single-binary tool that supports semantic (not just keyword) search and can output clean, token-efficient conversation text.

## Architecture

The tool has four subcommands:

- **`search <query>`** — semantic search across all indexed sessions
- **`read <session-id>`** — extract clean conversation text from a session
- **`index`** — build/update embeddings for new or changed sessions
- **`status`** — show index health and stats

### Data Flow

1. **Indexer** (cron, 3x/day): scans `~/.claude/projects/*/` for JSONL files, extracts user/assistant text messages, chunks them (~500-1000 tokens), generates embeddings via Ollama (`nomic-embed-text`), stores in SQLite.
2. **Searcher**: embeds the query via Ollama, performs cosine similarity search against stored embeddings via sqlite-vec, returns ranked session list.
3. **Reader**: parses a specific JSONL file, filters out noise (progress, system, file-history-snapshot, isMeta messages), outputs clean conversation text.

### Storage

Single SQLite file at `~/.claude/history-search.db`.

```sql
-- Session metadata
sessions (
  id TEXT PRIMARY KEY,          -- UUID from filename
  project TEXT,                 -- extracted from parent dir name
  file_path TEXT,               -- full path to JSONL
  file_mtime INTEGER,           -- for staleness detection
  file_size INTEGER,            -- for staleness detection
  message_count INTEGER,
  first_timestamp INTEGER,
  last_timestamp INTEGER
)

-- Text chunks with embeddings
chunks (
  id INTEGER PRIMARY KEY,
  session_id TEXT REFERENCES sessions(id),
  chunk_index INTEGER,          -- ordering within session
  content TEXT,                 -- the actual conversation text
  start_line INTEGER,           -- line range in JSONL file
  end_line INTEGER
)

-- Vector index (sqlite-vec virtual table)
vec_chunks (
  id INTEGER PRIMARY KEY,
  embedding FLOAT[768]          -- nomic-embed-text dimensions (768 for v1, 1024 for v1.5; sized at build time)
)
```

## Commands

### `claude-history-search search <query> [--top N]`

Embeds the query via Ollama, searches the vector index, groups results by session, and outputs a ranked list.

**Default:** top 5 results.

**Output format:**
```
Session: 3553fcb9-...
Project: my-project
Date: 2026-03-08
Messages: 142
Score: 0.87
---
Session: d81a32f7-...
Project: my-project
Date: 2026-03-09
Messages: 89
Score: 0.82
```

### `claude-history-search read <session-id> [--verbose] [--around <query>]`

Parses the JSONL file for the given session and outputs clean conversation text.

**Modes:**
- **Default:** user (human) messages only, cleaned of XML command tags and metadata noise
- **`--verbose`:** includes assistant text responses, still strips tool calls, progress events, and system messages
- **`--around <query>`:** instead of the full conversation, embeds the query and only outputs message windows near the most relevant chunks — the token-efficiency lever. Requires the session to be indexed; falls back to full output with a warning if not.

**Output format:**
```
[2026-03-08 23:01] user:
I'd like to identify dom elements in a unified way across our tests.

[2026-03-08 23:02] assistant:
Here are three approaches for test element identification...
```

### `claude-history-search index [--force]`

Scans all `~/.claude/projects/*/` directories for JSONL files.

**Normal mode (cron):**
1. Compares each file's mtime and size against the `sessions` table
2. Skips files that haven't changed
3. Indexes only new or modified sessions (for modified sessions, deletes old chunks/embeddings before re-indexing)
4. Removes entries for sessions whose files have been deleted

**`--force`:** re-indexes all sessions regardless of staleness. Manual use only (e.g., if the DB is corrupted).

**Ollama dependency:** if Ollama isn't running, logs a warning and exits cleanly. No crash, no partial state. Catches up next run.

### `claude-history-search status`

Outputs: total sessions indexed, sessions pending indexing, last index run time, index size on disk.

## Cron Job

**Schedule:** `0 8,14,20 * * *` (8am, 2pm, 8pm daily)

**Command:** `claude-history-search index`

**Logging:** writes to `~/.claude/history-search.log`

## JSONL Parsing

Each line in a session JSONL file is a JSON object with a `type` field. Relevant types:

- **`user`** — contains `message.content` (string or array). Skip if `isMeta: true` or content starts with `<command-name>`.
- **`assistant`** — contains `message.content` (array of blocks). Extract blocks where `type == "text"`. Skip tool_use blocks.
- **`progress`** — skip entirely
- **`system`** — skip entirely
- **`file-history-snapshot`** — skip entirely

Each message also has: `timestamp`, `sessionId`, `cwd`, `uuid`, `parentUuid`.

## Chunking Strategy

Messages are concatenated in order and split into chunks of ~500-1000 tokens. Chunk boundaries align to message boundaries (don't split mid-message). Each chunk stores the line range it covers in the JSONL file so the reader can efficiently extract just the relevant window.

## Embedding Model

**Model:** `nomic-embed-text` via Ollama
- 768 dimensions (v1) or 1024 dimensions (v1.5) — detect at index time from Ollama's response
- 8,192 token context window
- ~274MB, runs on CPU

## Project Structure

```
claude-history-search/
├── Cargo.toml
├── src/
│   ├── main.rs          -- CLI arg parsing, subcommand dispatch
│   ├── index.rs         -- JSONL scanning, chunking, embedding, DB writes
│   ├── search.rs        -- query embedding, vector search, result ranking
│   ├── read.rs          -- JSONL parsing, message filtering, output formatting
│   ├── db.rs            -- SQLite/sqlite-vec schema, migrations, queries
│   ├── ollama.rs        -- Ollama API client (embed endpoint)
│   └── jsonl.rs         -- JSONL message parsing, type definitions
```

## Dependencies

- `rusqlite` + `sqlite-vec` — storage and vector search
- `ollama-rs` — embedding generation
- `clap` — CLI argument parsing
- `serde` / `serde_json` — JSON handling
- `chrono` — timestamp formatting

## Non-Goals

- No keyword/full-text search (semantic only)
- No web UI or TUI
- No real-time indexing or file watching
- No multi-user support
- No remote/cloud storage

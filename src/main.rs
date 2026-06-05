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
        /// Show only user messages (assistant responses are shown by default)
        #[arg(long)]
        user_only: bool,
        /// Deprecated: assistant responses are shown by default; accepted as a no-op
        #[arg(long, hide = true)]
        verbose: bool,
        /// Only show messages near chunks semantically matching this query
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

fn run_read(session_id: &str, include_assistant: bool, around: Option<&str>) -> Result<(), anyhow::Error> {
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
            let ranges = db::search_chunks_in_session(&conn, &normalized, session_id, 8)?;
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
        include_assistant,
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
        Commands::Read { session_id, user_only, verbose: _, around } => {
            run_read(&session_id, !user_only, around.as_deref())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_shows_assistant_by_default() {
        let cli = Cli::try_parse_from(["chs", "read", "abc-123"]).unwrap();
        match cli.command {
            Commands::Read { user_only, .. } => {
                assert!(!user_only, "assistant responses should be shown by default");
            }
            _ => panic!("expected Read command"),
        }
    }

    #[test]
    fn read_user_only_flag_hides_assistant() {
        let cli = Cli::try_parse_from(["chs", "read", "abc-123", "--user-only"]).unwrap();
        match cli.command {
            Commands::Read { user_only, .. } => assert!(user_only),
            _ => panic!("expected Read command"),
        }
    }

    #[test]
    fn read_still_accepts_deprecated_verbose_flag() {
        // Back-compat: existing `--verbose` habits must keep parsing (no-op).
        let parsed = Cli::try_parse_from(["chs", "read", "abc-123", "--verbose"]);
        assert!(parsed.is_ok());
    }
}

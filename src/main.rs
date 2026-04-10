mod db;
mod index;
mod jsonl;
mod ollama;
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
        _ => find_session_file(&claude_dir.join("projects"), session_id)?
    };

    let around_ranges = if let Some(query) = around {
        if db_path.exists() {
            let conn = db::open(&db_path)?;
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
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(search::run_search(&claude_dir, query, top))
}

fn run_index(force: bool) -> Result<(), anyhow::Error> {
    let claude_dir = dirs::home_dir()
        .expect("Could not determine home directory")
        .join(".claude");
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(index::run_index(&claude_dir, force))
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

mod db;
mod jsonl;
mod ollama;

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

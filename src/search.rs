use crate::db::{self, ChunkMatch};
use crate::llama::{self, EmbeddingClient};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// Run the search command.
pub fn run_search(_claude_dir: &Path, query: &str, top: usize) -> Result<()> {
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

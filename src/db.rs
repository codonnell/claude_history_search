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

pub fn upsert_session(conn: &Connection, session: &SessionRow) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO sessions (id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            session.id, session.project, session.file_path, session.file_mtime,
            session.file_size, session.message_count, session.first_timestamp, session.last_timestamp,
        ],
    )?;
    Ok(())
}

pub fn delete_session_chunks(conn: &Connection, session_id: &str) -> Result<()> {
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

pub fn delete_session(conn: &Connection, session_id: &str) -> Result<()> {
    delete_session_chunks(conn, session_id)?;
    conn.execute("DELETE FROM sessions WHERE id = ?1", params![session_id])?;
    Ok(())
}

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

pub fn get_session(conn: &Connection, session_id: &str) -> Result<Option<SessionRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp
         FROM sessions WHERE id = ?1"
    )?;
    let mut rows = stmt.query_map(params![session_id], |row| {
        Ok(SessionRow {
            id: row.get(0)?, project: row.get(1)?, file_path: row.get(2)?,
            file_mtime: row.get(3)?, file_size: row.get(4)?, message_count: row.get(5)?,
            first_timestamp: row.get(6)?, last_timestamp: row.get(7)?,
        })
    })?;
    Ok(rows.next().transpose()?)
}

pub fn list_sessions(conn: &Connection) -> Result<Vec<SessionRow>> {
    let mut stmt = conn.prepare(
        "SELECT id, project, file_path, file_mtime, file_size, message_count, first_timestamp, last_timestamp
         FROM sessions ORDER BY last_timestamp DESC"
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(SessionRow {
            id: row.get(0)?, project: row.get(1)?, file_path: row.get(2)?,
            file_mtime: row.get(3)?, file_size: row.get(4)?, message_count: row.get(5)?,
            first_timestamp: row.get(6)?, last_timestamp: row.get(7)?,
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

pub fn search_chunks(conn: &Connection, query_embedding: &[f32], limit: usize) -> Result<Vec<ChunkMatch>> {
    let mut stmt = conn.prepare(
        "SELECT v.rowid, v.distance, c.session_id, c.content, c.start_line, c.end_line
         FROM vec_chunks v
         JOIN chunks c ON c.id = v.rowid
         WHERE v.embedding MATCH ?1
           AND k = ?2
         ORDER BY v.distance
         LIMIT ?2"
    )?;
    let rows = stmt.query_map(
        params![query_embedding.as_bytes(), limit as i64],
        |row| {
            Ok(ChunkMatch {
                chunk_id: row.get(0)?, distance: row.get(1)?,
                session_id: row.get(2)?, content: row.get(3)?,
                start_line: row.get(4)?, end_line: row.get(5)?,
            })
        },
    )?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

/// Squared L2 distance between a query vector and a stored embedding blob.
///
/// vec0 stores embeddings as little-endian `f32` bytes. Both query and chunk
/// embeddings are unit-normalized at index time, so squared-L2 ordering matches
/// vec0's own ranking (and cosine ordering) exactly.
fn l2_sq_distance(query: &[f32], embedding_bytes: &[u8]) -> f32 {
    embedding_bytes
        .chunks_exact(4)
        .zip(query.iter())
        .map(|(b, q)| {
            let e = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let diff = e - q;
            diff * diff
        })
        .sum()
}

/// Search for the most relevant chunk ranges *within a single session*.
///
/// Unlike [`search_chunks`], which ranks chunks globally across every session,
/// this scopes the candidates to `session_id` in SQL and ranks only that
/// session's chunks, so its own best matches are returned even when other
/// sessions contain globally-closer chunks. Cost is O(session), not O(corpus).
pub fn search_chunks_in_session(
    conn: &Connection,
    query_embedding: &[f32],
    session_id: &str,
    top_k: usize,
) -> Result<Vec<(i64, i64)>> {
    let mut stmt = conn.prepare(
        "SELECT c.start_line, c.end_line, v.embedding
         FROM chunks c JOIN vec_chunks v ON v.rowid = c.id
         WHERE c.session_id = ?1
         ORDER BY c.chunk_index",
    )?;
    let mut scored: Vec<(f32, i64, i64)> = stmt
        .query_map(params![session_id], |row| {
            let start: i64 = row.get(0)?;
            let end: i64 = row.get(1)?;
            let bytes: Vec<u8> = row.get(2)?;
            Ok((l2_sq_distance(query_embedding, &bytes), start, end))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    // Stable sort by distance keeps chunk_index order among equally-close chunks.
    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(scored.into_iter().take(top_k).map(|(_, s, e)| (s, e)).collect())
}

pub fn get_session_chunk_ranges(conn: &Connection, session_id: &str) -> Result<Vec<(i64, i64)>> {
    let mut stmt = conn.prepare(
        "SELECT start_line, end_line FROM chunks WHERE session_id = ?1 ORDER BY chunk_index"
    )?;
    let rows = stmt.query_map(params![session_id], |row| Ok((row.get(0)?, row.get(1)?)))?;
    Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
}

pub fn set_last_index_time(conn: &Connection, timestamp: i64) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_index_time', ?1)",
        params![timestamp.to_string()],
    )?;
    Ok(())
}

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
        migrate(&conn, 4).unwrap();
        conn
    }

    #[test]
    fn test_create_schema() {
        let conn = test_db();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM sessions", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_upsert_and_get_session() {
        let conn = test_db();
        let session = SessionRow {
            id: "abc-123".to_string(), project: "my-project".to_string(),
            file_path: "/tmp/test.jsonl".to_string(), file_mtime: 1000,
            file_size: 5000, message_count: 42,
            first_timestamp: Some(900), last_timestamp: Some(1000),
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
            id: "s1".to_string(), project: "p".to_string(),
            file_path: "/tmp/s1.jsonl".to_string(), file_mtime: 1000,
            file_size: 5000, message_count: 10,
            first_timestamp: Some(900), last_timestamp: Some(1000),
        };
        upsert_session(&conn, &session).unwrap();
        let emb1: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        let emb2: Vec<f32> = vec![0.0, 1.0, 0.0, 0.0];
        insert_chunk(&conn, "s1", 0, "chunk one text", 1, 5, &emb1).unwrap();
        insert_chunk(&conn, "s1", 1, "chunk two text", 6, 10, &emb2).unwrap();
        let query: Vec<f32> = vec![0.9, 0.1, 0.0, 0.0];
        let results = search_chunks(&conn, &query, 5).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].content, "chunk one text");
    }

    #[test]
    fn test_delete_session_chunks() {
        let conn = test_db();
        let session = SessionRow {
            id: "s1".to_string(), project: "p".to_string(),
            file_path: "/tmp/s1.jsonl".to_string(), file_mtime: 1000,
            file_size: 5000, message_count: 10,
            first_timestamp: Some(900), last_timestamp: Some(1000),
        };
        upsert_session(&conn, &session).unwrap();
        let emb: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        insert_chunk(&conn, "s1", 0, "text", 1, 5, &emb).unwrap();
        delete_session_chunks(&conn, "s1").unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM chunks WHERE session_id = 's1'", [], |r| r.get(0)).unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_search_chunks_in_session_ignores_global_rank() {
        let conn = test_db();
        for sid in ["s1", "s2"] {
            let session = SessionRow {
                id: sid.to_string(), project: "p".to_string(),
                file_path: format!("/tmp/{sid}.jsonl"), file_mtime: 1000,
                file_size: 5000, message_count: 10,
                first_timestamp: Some(900), last_timestamp: Some(1000),
            };
            upsert_session(&conn, &session).unwrap();
        }
        // s2 has many chunks that exactly match the query, so they occupy the
        // entire global top-50 by similarity.
        let exact: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        for i in 0..60 {
            insert_chunk(&conn, "s2", i, "s2 chunk", i as i64, i as i64, &exact).unwrap();
        }
        // s1's single, less-similar chunk would never make the global top-50.
        let s1_emb: Vec<f32> = vec![0.0, 1.0, 0.0, 0.0];
        insert_chunk(&conn, "s1", 0, "s1 chunk", 100, 105, &s1_emb).unwrap();

        let query: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        let ranges = search_chunks_in_session(&conn, &query, "s1", 5).unwrap();

        // Scoped search must surface s1's own chunk, not be crowded out by s2.
        assert_eq!(ranges, vec![(100, 105)]);
    }

    #[test]
    fn test_search_chunks_in_session_ranks_and_truncates() {
        let conn = test_db();
        for sid in ["s1", "s2"] {
            let session = SessionRow {
                id: sid.to_string(), project: "p".to_string(),
                file_path: format!("/tmp/{sid}.jsonl"), file_mtime: 1000,
                file_size: 5000, message_count: 10,
                first_timestamp: Some(900), last_timestamp: Some(1000),
            };
            upsert_session(&conn, &session).unwrap();
        }
        let query: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
        // s1 chunks at decreasing similarity to the query (all unit-normalized).
        insert_chunk(&conn, "s1", 0, "best", 10, 11, &vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        insert_chunk(&conn, "s1", 1, "mid", 20, 21, &vec![0.6, 0.8, 0.0, 0.0]).unwrap();
        insert_chunk(&conn, "s1", 2, "worst", 30, 31, &vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        // Distractor session whose chunk is identical to the query.
        insert_chunk(&conn, "s2", 0, "other", 1, 2, &vec![1.0, 0.0, 0.0, 0.0]).unwrap();

        let all = search_chunks_in_session(&conn, &query, "s1", 5).unwrap();
        assert_eq!(all, vec![(10, 11), (20, 21), (30, 31)], "best-first, s2 excluded");

        let top2 = search_chunks_in_session(&conn, &query, "s1", 2).unwrap();
        assert_eq!(top2, vec![(10, 11), (20, 21)], "top_k keeps the 2 best");
    }

    #[test]
    fn test_meta_last_index_time() {
        let conn = test_db();
        assert!(get_last_index_time(&conn).unwrap().is_none());
        set_last_index_time(&conn, 12345).unwrap();
        assert_eq!(get_last_index_time(&conn).unwrap(), Some(12345));
    }
}

use anyhow::{Context, Result};
use std::path::PathBuf;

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

use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::AddBos;
use llama_cpp_2::model::LlamaModel;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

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

/// A synchronous embedding client backed by llama.cpp (in-process).
pub struct EmbeddingClient {
    backend: LlamaBackend,
    model: LlamaModel,
}

impl EmbeddingClient {
    /// Load the GGUF model at `model_path` and initialize the llama.cpp backend.
    pub fn new(model_path: &Path) -> Result<Self> {
        let mut backend = LlamaBackend::init()
            .context("Failed to initialize llama.cpp backend")?;
        backend.void_logs();
        let model_params = LlamaModelParams::default();
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
            .context("Failed to load embedding model")?;
        Ok(Self { backend, model })
    }

    /// Tokenize `text`, run a forward pass with embeddings enabled, and return
    /// the sequence embedding vector.
    pub fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.model
            .str_to_token(text, AddBos::Always)
            .context("Failed to tokenize text")?;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(2048))
            .with_n_ubatch(2048)
            .with_embeddings(true);
        let mut ctx = self.model
            .new_context(&self.backend, ctx_params)
            .context("Failed to create embedding context")?;

        let mut batch = LlamaBatch::new(ctx.n_ctx() as usize, 1);
        batch
            .add_sequence(&tokens, 0, false)
            .context("Failed to add tokens to batch")?;

        ctx.clear_kv_cache();
        ctx.decode(&mut batch)
            .context("Failed to generate embedding")?;

        let embedding = ctx
            .embeddings_seq_ith(0)
            .context("Failed to extract embedding vector")?;

        Ok(embedding.to_vec())
    }

    /// Return the number of tokens `text` would produce.
    /// Falls back to `text.len() / 4` on tokenization failure.
    pub fn token_count(&self, text: &str) -> usize {
        self.model
            .str_to_token(text, AddBos::Never)
            .map(|tokens| tokens.len())
            .unwrap_or(text.len() / 4)
    }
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

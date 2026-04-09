use anyhow::{Context, Result};
use ollama_rs::generation::embeddings::request::{EmbeddingsInput, GenerateEmbeddingsRequest};
use ollama_rs::Ollama;

/// Wrapper around the Ollama API for generating embeddings.
pub struct EmbeddingClient {
    ollama: Ollama,
    model: String,
}

impl EmbeddingClient {
    pub fn new(model: &str) -> Self {
        Self {
            ollama: Ollama::default(),
            model: model.to_string(),
        }
    }

    /// Generate an embedding for a single text input.
    pub async fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let request = GenerateEmbeddingsRequest::new(
            self.model.clone(),
            EmbeddingsInput::Single(text.to_string()),
        );
        let response = self
            .ollama
            .generate_embeddings(request)
            .await
            .context("Failed to generate embedding — is Ollama running?")?;
        response
            .embeddings
            .into_iter()
            .next()
            .context("Ollama returned no embeddings")
    }

    /// Generate embeddings for multiple texts in a batch.
    pub async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let request = GenerateEmbeddingsRequest::new(
            self.model.clone(),
            EmbeddingsInput::Multiple(texts.to_vec()),
        );
        let response = self
            .ollama
            .generate_embeddings(request)
            .await
            .context("Failed to generate embeddings — is Ollama running?")?;
        Ok(response.embeddings)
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
}

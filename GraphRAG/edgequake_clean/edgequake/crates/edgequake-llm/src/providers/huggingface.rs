//! Hugging Face Inference API provider implementation.
//!
//! This module provides integration with Hugging Face's Inference API for embeddings.
//!
//! # Environment Variables
//!
//! - `HUGGINGFACE_API_KEY`: Your Hugging Face API token (required)
//! - `HUGGINGFACE_EMBEDDING_MODEL`: The model to use (default: sentence-transformers/all-MiniLM-L6-v2)
//!
//! # Example
//!
//! ```rust,ignore
//! use edgequake_llm::HuggingFaceProvider;
//!
//! let provider = HuggingFaceProvider::from_env()?;
//! let embeddings = provider.embed(vec!["Hello, world!".to_string()]).await?;
//! ```

use async_trait::async_trait;
use reqwest::Client;
use serde::Serialize;
use tracing::{debug, warn};

use crate::error::LlmError;
use crate::traits::EmbeddingProvider;

/// Default Hugging Face embedding model
const DEFAULT_HF_EMBEDDING_MODEL: &str = "BAAI/bge-small-en-v1.5";

/// Default Hugging Face API base URL for Inference Providers
const DEFAULT_HF_BASE_URL: &str = "https://router.huggingface.co/hf-inference/models";

/// Hugging Face Inference API provider.
///
/// Supports Hugging Face feature extraction models.
#[derive(Debug, Clone)]
pub struct HuggingFaceProvider {
    client: Client,
    api_key: String,
    model: String,
    dimension: usize,
}

/// Builder for HuggingFaceProvider
#[derive(Debug, Clone)]
pub struct HuggingFaceProviderBuilder {
    api_key: Option<String>,
    model: String,
    dimension: usize,
}

impl Default for HuggingFaceProviderBuilder {
    fn default() -> Self {
        Self {
            api_key: None,
            model: DEFAULT_HF_EMBEDDING_MODEL.to_string(),
            dimension: 384, // all-MiniLM-L6-v2 default
        }
    }
}

impl HuggingFaceProviderBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the API key
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Set the model
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set the dimension
    pub fn dimension(mut self, dimension: usize) -> Self {
        self.dimension = dimension;
        self
    }


    /// Build the HuggingFaceProvider
    pub fn build(self) -> Result<HuggingFaceProvider, LlmError> {
        let api_key = self
            .api_key
            .ok_or_else(|| LlmError::ConfigError("HUGGINGFACE_API_KEY is required".to_string()))?;

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .map_err(|e| LlmError::NetworkError(e.to_string()))?;

        Ok(HuggingFaceProvider {
            client,
            api_key,
            model: self.model,
            dimension: self.dimension,
        })
    }
}

impl HuggingFaceProvider {
    /// Create a new HuggingFaceProvider from environment variables.
    pub fn from_env() -> Result<Self, LlmError> {
        let api_key = std::env::var("HUGGINGFACE_API_KEY").map_err(|_| {
            LlmError::ConfigError("HUGGINGFACE_API_KEY environment variable is required".to_string())
        })?;

        let model = std::env::var("HUGGINGFACE_EMBEDDING_MODEL")
            .unwrap_or_else(|_| DEFAULT_HF_EMBEDDING_MODEL.to_string());

        // auto-detect dimension for common models
        let dimension = if model.contains("all-MiniLM-L6-v2") {
            384
        } else if model.contains("all-mpnet-base-v2") {
            768
        } else {
            // Default to 1536 as fallback or what's in env
            std::env::var("HUGGINGFACE_EMBEDDING_DIM")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(384) // Default to MiniLM dimension as it's the requested one
        };

        HuggingFaceProviderBuilder::new()
            .api_key(api_key)
            .model(model)
            .dimension(dimension)
            .build()
    }

    pub fn builder() -> HuggingFaceProviderBuilder {
        HuggingFaceProviderBuilder::new()
    }
}

#[derive(Debug, Serialize)]
struct HFRequest {
    inputs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<HFOptions>,
}

#[derive(Debug, Serialize)]
struct HFOptions {
    wait_for_model: bool,
    use_cache: bool,
}

#[async_trait]
impl EmbeddingProvider for HuggingFaceProvider {
    fn name(&self) -> &str {
        "huggingface"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn max_tokens(&self) -> usize {
        // all-MiniLM-L6-v2 has a context window of 512 tokens
        512
    }

    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, LlmError> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        // Filter out empty/whitespace-only strings
        let valid_texts: Vec<(usize, &String)> = texts
            .iter()
            .enumerate()
            .filter(|(_, text)| !text.trim().is_empty())
            .collect();

        if valid_texts.is_empty() {
            return Ok(vec![vec![0.0; self.dimension]; texts.len()]);
        }

        let api_texts: Vec<String> = valid_texts
            .iter()
            .map(|(_, text)| (*text).clone())
            .collect();

        // Hugging Face Inference API often takes a single string or an array
        // We use the array approach. Note that batch size might be limited.
        const MAX_BATCH_SIZE: usize = 32; // Conservative for Inference API
        
        let mut all_embeddings: Vec<Vec<f32>> = Vec::with_capacity(api_texts.len());

        for chunk in api_texts.chunks(MAX_BATCH_SIZE) {
            let request = HFRequest {
                inputs: chunk.to_vec(),
                options: Some(HFOptions {
                    wait_for_model: true,
                    use_cache: true,
                }),
            };

            let url = format!("{}/{}", DEFAULT_HF_BASE_URL, self.model);
            
            debug!(url = %url, count = chunk.len(), "Requesting embeddings from Hugging Face");

            let response = self.client
                .post(&url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("X-Inference-Task", "feature-extraction")
                .json(&request)
                .send()
                .await
                .map_err(|e| LlmError::NetworkError(e.to_string()))?;

            let status = response.status();
            if !status.is_success() {
                let error_text = response.text().await.unwrap_or_default();
                warn!(status = %status, error = %error_text, "Hugging Face API error");
                return Err(LlmError::ApiError(format!("Hugging Face API error ({}): {}", status, error_text)));
            }

            // The result is usually a Vec<Vec<f32>> for array input
            let embeddings: Vec<Vec<f32>> = response.json().await
                .map_err(|e| LlmError::ApiError(format!("Failed to parse response: {}", e)))?;

            all_embeddings.extend(embeddings);
        }

        // Map back to original indices
        let mut result = vec![vec![0.0; self.dimension]; texts.len()];
        for ((orig_idx, _), embedding) in valid_texts.iter().zip(all_embeddings) {
            result[*orig_idx] = embedding;
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_builder() {
        let provider = HuggingFaceProviderBuilder::new()
            .api_key("test")
            .model("some-model")
            .dimension(128)
            .build()
            .unwrap();

        assert_eq!(provider.name(), "huggingface");
        assert_eq!(provider.model(), "some-model");
        assert_eq!(provider.dimension(), 128);
    }
}

// ===========================================================================
// Embedder trait + implementations (v1)
// ===========================================================================
//
// The embedding seam: every impl turns a batch of text strings into a batch
// of float vectors. This module owns the dual always-on embedding strategy:
//
//   - PRIMARY space  : Gemini `gemini-embedding-2` via Google AI Studio.
//                      Best quality; computed when reachable. When Gemini is
//                      unreachable a node is marked gemini-pending; the vector
//                      is backfilled on a later pass.
//   - SECONDARY space: A local model (production: fastembed/BGE; tests: Fake).
//                      ALWAYS computed — free, offline, never fails. The heavy
//                      `fastembed` crate is behind a Cargo feature
//                      (`fastembed`) that is OFF by default so the sandbox
//                      build and default `cargo test` stay green.
//
// HARD INVARIANT (enforced by types and documented here):
//   Vectors from different model_ids MUST NEVER be compared. Each space is
//   exactly one (model_id, embedding_dim) pair. Switching models requires a
//   full rebuild of that space.
//
// DualEmbedder is the composite used in production:
//   - Always produces a secondary (local) vector.
//   - Attempts the primary (Gemini) and, on error, yields primary=None and
//     marks the node gemini-pending for backfill.
//
// Space selection: queries and linking default to the PRIMARY space and fall
// back to the SECONDARY space at runtime when:
//   (a) the primary embedder is currently unreachable, OR
//   (b) the node has no primary vector yet (gemini-pending).
// The selection is a pure testable function: `select_embedding_space`.
//
// Three concrete Embedder implementations:
//   FakeEmbedder       -- deterministic hash→fixed-dim; no I/O; two distinct
//                         instances with different model_ids for dual-space
//                         tests; supports an "error mode" to test fallback.
//   GeminiEmbedder     -- reqwest POST to Google AI Studio; key read lazily
//                         at embed time from $THOUGHTS_DIR/.gemini-key (set
//                         via `t auth-all`); pure fns unit-tested.
//   FastembedEmbedder  -- fastembed/BGE (CARGO FEATURE "fastembed", OFF by
//                         default); stub type always present in the type system
//                         so dual-space logic compiles without the feature.

use std::pin::Pin;
use std::future::Future;

// ---------------------------------------------------------------------------
// EmbeddingSpace -- which vector space is in use
// ---------------------------------------------------------------------------

/// Which of the two vector spaces is being used for a query or link operation.
///
/// The two spaces must never be mixed: a vector from `Primary` cannot be
/// cosine-compared with a vector from `Secondary`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbeddingSpace {
    /// Gemini `gemini-embedding-2` — the high-quality default. Used when
    /// Gemini is reachable and the node has a primary vector.
    Primary,
    /// Local model (fastembed/BGE) — always available, used as fallback.
    Secondary,
}

// ---------------------------------------------------------------------------
// Pure space-selection helper
// ---------------------------------------------------------------------------

/// Choose which embedding space to use for a query or link operation.
///
/// **Rules (in priority order):**
/// 1. If Gemini is currently reachable AND the node already has a primary
///    vector → use `Primary`.
/// 2. Otherwise (Gemini down OR node is gemini-pending) → use `Secondary`.
///
/// This function is pure (no I/O) so it is directly unit-testable.
///
/// # Arguments
/// - `primary_reachable`: whether the Gemini API responded successfully on
///   the most recent attempt.
/// - `node_has_primary`: whether this node already has a stored primary vector
///   (i.e. it is NOT gemini-pending).
///
/// # Examples
/// ```rust
/// use thoughts::embedding::{select_embedding_space, EmbeddingSpace};
///
/// // Both conditions met → prefer Primary.
/// assert_eq!(
///     select_embedding_space(true, true),
///     EmbeddingSpace::Primary
/// );
///
/// // Gemini is down → fall back.
/// assert_eq!(
///     select_embedding_space(false, true),
///     EmbeddingSpace::Secondary
/// );
///
/// // Node is gemini-pending → fall back.
/// assert_eq!(
///     select_embedding_space(true, false),
///     EmbeddingSpace::Secondary
/// );
/// ```
pub fn select_embedding_space(primary_reachable: bool, node_has_primary: bool) -> EmbeddingSpace {
    if primary_reachable && node_has_primary {
        EmbeddingSpace::Primary
    } else {
        EmbeddingSpace::Secondary
    }
}

// ---------------------------------------------------------------------------
// Embedder trait
// ---------------------------------------------------------------------------

/// Trait every embedder implementation must satisfy.
///
/// # Contract
/// - `embed` takes a batch of texts and returns one float vector per text, in
///   the same order. An error means the entire batch failed (caller may retry).
/// - All vectors from one call share the same dimensionality and model.
/// - HARD INVARIANT: never compare vectors produced by different `model_id()`
///   values. The caller is responsible for tracking which model produced each
///   stored vector.
/// - Implementations must be `Send + Sync` so they can be held in an `Arc`
///   inside the async daemon.
pub trait Embedder: Send + Sync {
    /// Embed a batch of texts, returning one `Vec<f32>` per input text.
    ///
    /// Returned as a boxed future for dyn-compatibility (same pattern as
    /// `AtomExtractor::extract`).
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Vec<f32>>>> + Send + 'a>>;

    /// Stable model identifier string, e.g. `"gemini-embedding-2"` or
    /// `"bge-small-en-v1.5"`. Stored alongside every vector so the invariant
    /// (same model within a space) can be verified at read time.
    fn model_id(&self) -> String;
}

// ---------------------------------------------------------------------------
// FakeEmbedder -- deterministic, no I/O
// ---------------------------------------------------------------------------

/// Deterministic embedder for tests.
///
/// Algorithm: for each text, mix the bytes of the text with a per-instance
/// seed using a simple but stable hash (FNV-1a style), then use that to fill
/// a fixed-dimension vector. The result is:
/// - **Deterministic**: same text + same seed → same vector across runs.
/// - **Distinct per instance**: two `FakeEmbedder`s with different seeds and
///   model_ids produce different (non-comparable) vector spaces.
/// - **Supports error mode**: if `always_error` is `true`, every `embed` call
///   returns an `Err`, simulating an unreachable primary embedder so the
///   fallback/backfill path can be tested.
pub struct FakeEmbedder {
    /// Per-instance seed mixed into the hash so two fakes produce distinct
    /// vector spaces (meaningful for dual-space tests).
    pub seed: u64,
    /// Reported model identifier (e.g. `"fake-primary"`, `"fake-secondary"`).
    pub model: String,
    /// Number of dimensions in the output vector. Kept small (e.g. 8) in
    /// tests for fast comparison.
    pub dim: usize,
    /// When `true`, every `embed` call returns an error instead of a vector.
    /// Used to simulate Gemini unreachability in the dual-space fallback tests.
    pub always_error: bool,
}

impl FakeEmbedder {
    /// Construct a `FakeEmbedder` that always succeeds.
    pub fn new(seed: u64, model: impl Into<String>, dim: usize) -> Self {
        Self {
            seed,
            model: model.into(),
            dim,
            always_error: false,
        }
    }

    /// Construct a `FakeEmbedder` that always returns an error (simulates
    /// an unreachable primary embedder).
    pub fn always_failing(model: impl Into<String>) -> Self {
        Self {
            seed: 0,
            model: model.into(),
            dim: 8,
            always_error: true,
        }
    }
}

impl Embedder for FakeEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        if self.always_error {
            let model = self.model.clone();
            return Box::pin(async move {
                Err(eyre::eyre!("FakeEmbedder[{model}]: simulated unreachable"))
            });
        }
        let vecs: Vec<Vec<f32>> = texts
            .iter()
            .map(|t| fake_embed_text(t, self.seed, self.dim))
            .collect();
        Box::pin(async move { Ok(vecs) })
    }

    fn model_id(&self) -> String {
        self.model.clone()
    }
}

/// Pure inner function: hash `text` mixed with `seed` → fixed-dim vector.
///
/// Uses a simple FNV-1a–inspired mixing loop so the output is:
/// - Stable across Rust versions (no reliance on `std::hash` randomisation).
/// - Distinct enough for two different texts to produce different vectors.
/// - Cheap (no allocation beyond the output `Vec`).
pub fn fake_embed_text(text: &str, seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0xcbf29ce484222325);
    let mut result = Vec::with_capacity(dim);
    // Mix the text bytes into the hash state.
    for &byte in text.as_bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x100000001b3);
    }
    // Derive `dim` floats by stepping the state.
    for i in 0..dim {
        state ^= u64::from(i as u8).wrapping_add(0x9e3779b97f4a7c15);
        state = state.wrapping_mul(0x6c62272e07bb0142);
        state ^= state >> 31;
        // Map to [-1, 1] for a plausible cosine-similarity domain.
        let raw = (state as i64 as f64) / (i64::MAX as f64);
        result.push(raw as f32);
    }
    result
}

// ---------------------------------------------------------------------------
// GeminiEmbedder -- Google AI Studio `gemini-embedding-2`
// ---------------------------------------------------------------------------

/// The primary embedder: calls the Google AI Studio Embeddings API.
///
/// Model: `gemini-embedding-2` (free-tier accessible, state-of-the-art as of
/// May 2026). Reads the API key lazily at embed time from
/// `$THOUGHTS_DIR/.gemini-key` via [`thoughts::read_gemini_key`]. The key is
/// NOT read at construction time so the daemon can start without one — a
/// missing key yields an error on first embed, marking nodes gemini-pending
/// for later backfill once the key is written by `t auth-all`.
///
/// Only the pure request/response functions are unit-tested; the live
/// `embed()` implementation requires network access.
pub struct GeminiEmbedder {
    /// Model name to send in the API request. Defaults to `"gemini-embedding-2"`.
    pub model: String,
}

impl Default for GeminiEmbedder {
    fn default() -> Self {
        Self {
            model: "gemini-embedding-2".into(),
        }
    }
}

impl GeminiEmbedder {
    /// The API endpoint base for Google AI Studio.
    const BASE_URL: &'static str =
        "https://generativelanguage.googleapis.com/v1beta/models";

    /// Build the full endpoint URL for the current model.
    fn endpoint_url(&self) -> String {
        format!("{}/{}:batchEmbedContents", Self::BASE_URL, self.model)
    }
}

impl Embedder for GeminiEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        Box::pin(async move {
            use eyre::Context as _;
            if texts.is_empty() {
                return Ok(vec![]);
            }
            // Read the key lazily at embed time (not at construction). A missing
            // key propagates as an error here; DualEmbedder catches it and marks
            // the node gemini-pending for later backfill.
            let api_key = crate::read_gemini_key()?;
            let body = build_gemini_request(&self.model, texts);
            let url = self.endpoint_url();
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .context("building reqwest client for Gemini")?;
            let resp = client
                .post(&url)
                .query(&[("key", &api_key)])
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body).context("serializing Gemini request")?)
                .send()
                .await
                .context("POST to Gemini embeddings API")?;
            let status = resp.status();
            let bytes = resp.bytes().await.context("reading Gemini response body")?;
            if !status.is_success() {
                let body_str = String::from_utf8_lossy(&bytes);
                eyre::bail!("Gemini API {status}: {body_str}");
            }
            parse_gemini_response(&bytes)
        })
    }

    fn model_id(&self) -> String {
        self.model.clone()
    }
}

/// Build the JSON request body for the Gemini `batchEmbedContents` endpoint.
///
/// Pure — no I/O — so the request shape is unit-testable.
///
/// Reference:
/// <https://ai.google.dev/api/embeddings#method:-models.batchembedcontents>
pub fn build_gemini_request(model: &str, texts: &[String]) -> serde_json::Value {
    let requests: Vec<serde_json::Value> = texts
        .iter()
        .map(|t| {
            serde_json::json!({
                "model": format!("models/{model}"),
                "content": {
                    "parts": [{"text": t}]
                }
            })
        })
        .collect();
    serde_json::json!({ "requests": requests })
}

/// Parse a successful `batchEmbedContents` response body into float vectors.
///
/// Expected shape:
/// ```json
/// {
///   "embeddings": [
///     { "values": [0.1, 0.2, ...] },
///     ...
///   ]
/// }
/// ```
///
/// Pure — no network — so it is unit-testable on sample bytes.
pub fn parse_gemini_response(body: &[u8]) -> eyre::Result<Vec<Vec<f32>>> {
    let v: serde_json::Value = serde_json::from_slice(body)
        .map_err(|e| eyre::eyre!("Gemini response JSON parse: {e}"))?;
    let embeddings = v
        .get("embeddings")
        .and_then(|e| e.as_array())
        .ok_or_else(|| eyre::eyre!("Gemini response missing 'embeddings' array:\n{v}"))?;
    let mut result = Vec::with_capacity(embeddings.len());
    for (i, emb) in embeddings.iter().enumerate() {
        let values = emb
            .get("values")
            .and_then(|vals| vals.as_array())
            .ok_or_else(|| eyre::eyre!("embeddings[{i}] missing 'values' array"))?;
        let vec: Vec<f32> = values
            .iter()
            .enumerate()
            .map(|(j, v)| {
                v.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| eyre::eyre!("embeddings[{i}].values[{j}] is not a float"))
            })
            .collect::<eyre::Result<Vec<f32>>>()?;
        result.push(vec);
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// FastembedEmbedder -- local BGE model (secondary/always-on role)
// ---------------------------------------------------------------------------
//
// In production the secondary/local role is filled by `fastembed` (BGE-based).
// The heavy `fastembed` crate is behind the `"fastembed"` Cargo feature (OFF
// by default) so the sandbox build and `cargo test` stay green with just the
// two Fakes.
//
// The TYPE `FastembedEmbedder` is always defined (feature-unconditional) so
// that code which references it compiles everywhere. The feature gate only
// covers the actual fastembed dependency and its `impl Embedder`.
//
// When the feature is disabled, `FastembedEmbedder::new()` returns an error
// at runtime. This makes it safe to construct and embed behind the feature
// gate in a binary without conditional compilation sprinkled throughout.

/// Local embedder backed by `fastembed`/BGE.
///
/// This is the **secondary (always-on)** role in the dual-space design. Its
/// role is *first-class*: it fills in for Gemini whenever Gemini is
/// unreachable or a node is gemini-pending. In production, always construct
/// a `FastembedEmbedder` alongside `GeminiEmbedder` and wrap both in a
/// `DualEmbedder`.
///
/// The underlying `fastembed` crate is a heavy native dependency. Enable the
/// `"fastembed"` Cargo feature to activate it; the default build uses
/// `FakeEmbedder` in the secondary slot instead.
pub struct FastembedEmbedder {
    /// BGE model variant identifier, e.g. `"bge-small-en-v1.5"`.
    pub model: String,
    /// The underlying fastembed model, wrapped in a Mutex because
    /// `TextEmbedding::embed` takes `&mut self` but our trait requires `&self`.
    /// The Mutex provides interior mutability while keeping the type `Send + Sync`.
    #[cfg(feature = "fastembed")]
    inner: std::sync::Mutex<fastembed::TextEmbedding>,
}

impl FastembedEmbedder {
    /// The default BGE model used for local embeddings.
    ///
    /// BGE-small-en-v1.5 produces 384-dimensional vectors.
    pub const DEFAULT_MODEL: &'static str = "bge-small-en-v1.5";

    /// Construct a `FastembedEmbedder`.
    ///
    /// On first use, `fastembed` downloads the ONNX model weights from Hugging
    /// Face Hub and caches them locally. Subsequent constructions are offline.
    ///
    /// When the `"fastembed"` feature is disabled this always returns an
    /// error so callers can decide whether to fall back to a fake at startup.
    #[allow(unused_variables)]
    pub fn new(model: impl Into<String>) -> eyre::Result<Self> {
        let model_str = model.into();
        #[cfg(feature = "fastembed")]
        {
            let init_options = fastembed::InitOptions::new(fastembed::EmbeddingModel::BGESmallENV15)
                .with_show_download_progress(false);
            let inner = fastembed::TextEmbedding::try_new(init_options)
                .map_err(|e| eyre::eyre!("initialising fastembed TextEmbedding: {e}"))?;
            return Ok(Self { model: model_str, inner: std::sync::Mutex::new(inner) });
        }
        #[cfg(not(feature = "fastembed"))]
        Err(eyre::eyre!(
            "FastembedEmbedder requires the 'fastembed' Cargo feature; \
             use FakeEmbedder in secondary slot during tests"
        ))
    }
}

impl Embedder for FastembedEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        #[cfg(feature = "fastembed")]
        {
            // fastembed::TextEmbedding::embed is synchronous (ONNX runtime).
            // We lock the Mutex to get `&mut TextEmbedding` from `&self`, then
            // run the embedding inline. The lock is held only for the duration
            // of the synchronous embed call, not across an await point.
            let result = self.inner.lock()
                .map_err(|_| eyre::eyre!("fastembed inner mutex poisoned"))
                .and_then(|mut guard| {
                    guard.embed(texts.iter().map(String::as_str).collect::<Vec<_>>(), None)
                        .map_err(|e| eyre::eyre!("fastembed embed: {e}"))
                });
            return Box::pin(async move { result });
        }
        #[cfg(not(feature = "fastembed"))]
        {
            let _ = texts; // parameter used only with the fastembed feature
            Box::pin(async move {
                Err(eyre::eyre!(
                    "FastembedEmbedder requires the 'fastembed' Cargo feature"
                ))
            })
        }
    }

    fn model_id(&self) -> String {
        self.model.clone()
    }
}

// ---------------------------------------------------------------------------
// DualEmbeddingResult -- per-text output of DualEmbedder
// ---------------------------------------------------------------------------

/// The per-text output of [`DualEmbedder::embed_dual`].
///
/// Every text gets a `secondary` vector (always present). The `primary` vector
/// is `None` when the primary embedder was unreachable; those nodes are
/// gemini-pending and should be backfilled on a later pass.
#[derive(Debug, Clone)]
pub struct DualEmbeddingResult {
    /// Primary (Gemini) vector. `None` when Gemini was unreachable.
    pub primary: Option<Vec<f32>>,
    /// Secondary (local/BGE) vector. Always present.
    pub secondary: Vec<f32>,
    /// Model id of the primary embedder (for provenance tracking).
    pub primary_model_id: String,
    /// Model id of the secondary embedder (for provenance tracking).
    pub secondary_model_id: String,
}

impl DualEmbeddingResult {
    /// Returns `true` when this node is gemini-pending (no primary vector yet).
    pub fn is_gemini_pending(&self) -> bool {
        self.primary.is_none()
    }
}

// ---------------------------------------------------------------------------
// DualEmbedder -- composite always-on embedder
// ---------------------------------------------------------------------------

/// Composite embedder that always computes BOTH a primary (Gemini) AND a
/// secondary (local) vector per text.
///
/// # Behaviour
/// - The secondary embedder is called unconditionally (it must never fail).
/// - The primary embedder is attempted; if it errors, `primary = None` is
///   returned for every text in the batch and the caller should mark those
///   nodes gemini-pending for later backfill.
/// - The two vector spaces are **never mixed**: `primary_model_id` and
///   `secondary_model_id` are always tracked and stored alongside vectors.
///
/// # Production setup
/// ```ignore
/// let dual = DualEmbedder {
///     primary:   Box::new(GeminiEmbedder::default()),
///     secondary: Box::new(FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL)?),
/// };
/// ```
///
/// # Test setup (default features, no heavy deps)
/// ```rust
/// use thoughts::embedding::{DualEmbedder, FakeEmbedder};
///
/// let dual = DualEmbedder {
///     primary:   Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
///     secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
/// };
/// ```
pub struct DualEmbedder {
    /// The primary embedder (Gemini in production).
    pub primary: Box<dyn Embedder>,
    /// The secondary/local embedder (fastembed/BGE in production). Must never
    /// fail — callers rely on the secondary vector always being present.
    pub secondary: Box<dyn Embedder>,
}

impl DualEmbedder {
    /// Embed a batch of texts using both spaces.
    ///
    /// Returns one [`DualEmbeddingResult`] per input text, in the same order.
    /// - `secondary` is always populated.
    /// - `primary` is `None` for the entire batch if the primary embedder
    ///   failed (the error is logged/returned via the `primary_err` field in
    ///   the return value).
    pub async fn embed_dual(
        &self,
        texts: &[String],
    ) -> eyre::Result<Vec<DualEmbeddingResult>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let primary_model = self.primary.model_id();
        let secondary_model = self.secondary.model_id();

        // Always embed with the secondary (must never fail).
        let secondary_vecs = self.secondary.embed(texts).await?;

        // Attempt the primary; on error, yield None for all texts.
        let primary_result = self.primary.embed(texts).await;
        let primary_vecs: Option<Vec<Vec<f32>>> = primary_result.ok();

        let results = secondary_vecs
            .into_iter()
            .enumerate()
            .map(|(i, secondary)| DualEmbeddingResult {
                primary: primary_vecs.as_ref().map(|vecs| vecs[i].clone()),
                secondary,
                primary_model_id: primary_model.clone(),
                secondary_model_id: secondary_model.clone(),
            })
            .collect();

        Ok(results)
    }

    /// Model id of the primary embedder.
    pub fn primary_model_id(&self) -> String {
        self.primary.model_id()
    }

    /// Model id of the secondary embedder.
    pub fn secondary_model_id(&self) -> String {
        self.secondary.model_id()
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod embedding_tests {
    use super::*;

    // ---- FakeEmbedder: determinism -----------------------------------------

    #[test]
    fn fake_embedder_is_deterministic() {
        let text = "Rust is fast and memory safe.".to_string();
        let v1 = fake_embed_text(&text, 42, 8);
        let v2 = fake_embed_text(&text, 42, 8);
        assert_eq!(v1, v2, "FakeEmbedder must produce identical vectors for the same input");
    }

    #[test]
    fn fake_embedder_produces_correct_dim() {
        for dim in [4, 8, 16, 32] {
            let v = fake_embed_text("hello", 0, dim);
            assert_eq!(v.len(), dim, "expected dim={dim}");
        }
    }

    #[test]
    fn fake_embedder_different_texts_produce_different_vectors() {
        let v1 = fake_embed_text("apple", 0, 8);
        let v2 = fake_embed_text("orange", 0, 8);
        assert_ne!(v1, v2, "different texts must produce different vectors");
    }

    #[test]
    fn fake_embedder_different_seeds_produce_different_vectors() {
        let v1 = fake_embed_text("same text", 1, 8);
        let v2 = fake_embed_text("same text", 2, 8);
        assert_ne!(v1, v2, "different seeds must produce different vectors");
    }

    #[test]
    fn fake_embedder_values_in_range() {
        let v = fake_embed_text("test", 0, 16);
        for &f in &v {
            assert!((-1.0..=1.0).contains(&f), "value {f} out of [-1, 1]");
        }
    }

    #[tokio::test]
    async fn fake_embedder_embed_trait() {
        let embedder = FakeEmbedder::new(42, "fake-primary", 8);
        let texts = vec!["hello".to_string(), "world".to_string()];
        let vecs = embedder.embed(&texts).await.unwrap();
        assert_eq!(vecs.len(), 2);
        assert_eq!(vecs[0].len(), 8);
        assert_eq!(vecs[1].len(), 8);
        // Deterministic: same embed call must match direct fake_embed_text.
        assert_eq!(vecs[0], fake_embed_text("hello", 42, 8));
        assert_eq!(vecs[1], fake_embed_text("world", 42, 8));
    }

    #[tokio::test]
    async fn fake_embedder_empty_batch() {
        let embedder = FakeEmbedder::new(0, "fake", 8);
        let vecs = embedder.embed(&[]).await.unwrap();
        assert!(vecs.is_empty());
    }

    #[test]
    fn fake_embedder_model_id() {
        let e = FakeEmbedder::new(0, "my-model", 8);
        assert_eq!(e.model_id(), "my-model");
    }

    // ---- FakeEmbedder: two distinct instances for dual-space tests ---------

    #[test]
    fn two_fake_embedders_have_distinct_model_ids_and_vectors() {
        let primary = FakeEmbedder::new(1, "fake-primary", 8);
        let secondary = FakeEmbedder::new(2, "fake-secondary", 8);
        assert_ne!(primary.model_id(), secondary.model_id());
        let v1 = fake_embed_text("same text", primary.seed, primary.dim);
        let v2 = fake_embed_text("same text", secondary.seed, secondary.dim);
        assert_ne!(v1, v2, "distinct seeds must yield different spaces");
    }

    // ---- FakeEmbedder: error mode ------------------------------------------

    #[tokio::test]
    async fn fake_embedder_error_mode_always_errors() {
        let embedder = FakeEmbedder::always_failing("bad-primary");
        let result = embedder.embed(&["text".to_string()]).await;
        assert!(result.is_err(), "expected Err from always_failing FakeEmbedder");
    }

    // ---- select_embedding_space (pure helper) ------------------------------

    #[test]
    fn select_space_primary_when_both_conditions_met() {
        assert_eq!(
            select_embedding_space(true, true),
            EmbeddingSpace::Primary
        );
    }

    #[test]
    fn select_space_secondary_when_gemini_down() {
        assert_eq!(
            select_embedding_space(false, true),
            EmbeddingSpace::Secondary
        );
    }

    #[test]
    fn select_space_secondary_when_node_missing_primary() {
        assert_eq!(
            select_embedding_space(true, false),
            EmbeddingSpace::Secondary
        );
    }

    #[test]
    fn select_space_secondary_when_both_conditions_false() {
        assert_eq!(
            select_embedding_space(false, false),
            EmbeddingSpace::Secondary
        );
    }

    // ---- DualEmbedder: both spaces up -------------------------------------

    #[tokio::test]
    async fn dual_embedder_yields_both_vectors_when_primary_up() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let texts = vec!["Rust is fast.".to_string()];
        let results = dual.embed_dual(&texts).await.unwrap();
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert!(r.primary.is_some(), "primary must be Some when primary up");
        assert_eq!(r.secondary.len(), 8);
        assert_eq!(r.primary_model_id, "fake-primary");
        assert_eq!(r.secondary_model_id, "fake-secondary");
        assert!(!r.is_gemini_pending());
    }

    #[tokio::test]
    async fn dual_embedder_primary_and_secondary_vectors_differ() {
        // Meaningful test: the two spaces produce different vectors because the
        // seeds differ, ensuring they are never accidentally mixed.
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let texts = vec!["test text".to_string()];
        let results = dual.embed_dual(&texts).await.unwrap();
        let r = &results[0];
        assert_ne!(
            r.primary.as_ref().unwrap(),
            &r.secondary,
            "primary and secondary must be distinct (different spaces)"
        );
    }

    // ---- DualEmbedder: primary errors, secondary still present ------------

    #[tokio::test]
    async fn dual_embedder_primary_none_when_primary_errors() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::always_failing("bad-primary")),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let texts = vec!["some text".to_string()];
        let results = dual.embed_dual(&texts).await.unwrap();
        assert_eq!(results.len(), 1);
        let r = &results[0];
        assert!(r.primary.is_none(), "primary must be None when primary errors");
        assert_eq!(r.secondary.len(), 8, "secondary must still be present");
        assert!(r.is_gemini_pending(), "node must be gemini-pending");
    }

    #[tokio::test]
    async fn dual_embedder_secondary_correct_even_when_primary_fails() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::always_failing("bad")),
            secondary: Box::new(FakeEmbedder::new(99, "fake-secondary", 8)),
        };
        let texts = vec!["deterministic".to_string()];
        let results = dual.embed_dual(&texts).await.unwrap();
        let expected_secondary = fake_embed_text("deterministic", 99, 8);
        assert_eq!(results[0].secondary, expected_secondary);
    }

    // ---- DualEmbedder: empty batch -----------------------------------------

    #[tokio::test]
    async fn dual_embedder_empty_batch() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let results = dual.embed_dual(&[]).await.unwrap();
        assert!(results.is_empty());
    }

    // ---- DualEmbedder: multi-text batch ------------------------------------

    #[tokio::test]
    async fn dual_embedder_multi_text_all_results_present() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let texts = vec![
            "first claim".to_string(),
            "second claim".to_string(),
            "third claim".to_string(),
        ];
        let results = dual.embed_dual(&texts).await.unwrap();
        assert_eq!(results.len(), 3);
        for r in &results {
            assert!(r.primary.is_some());
            assert_eq!(r.primary.as_ref().unwrap().len(), 8);
            assert_eq!(r.secondary.len(), 8);
        }
    }

    // ---- Gemini request/response pure fns ---------------------------------

    #[test]
    fn build_gemini_request_shape() {
        let texts = vec!["hello".to_string(), "world".to_string()];
        let body = build_gemini_request("gemini-embedding-2", &texts);
        let requests = body["requests"].as_array().unwrap();
        assert_eq!(requests.len(), 2, "one request element per text");
        // Each request must carry the model prefixed with "models/".
        for req in requests {
            let model = req["model"].as_str().unwrap();
            assert!(
                model.starts_with("models/"),
                "model field must be 'models/<name>', got: {model}"
            );
            assert!(model.contains("gemini-embedding-2"));
            // Must have content.parts[0].text.
            let part = &req["content"]["parts"][0];
            assert!(part["text"].as_str().is_some(), "parts[0].text must be present");
        }
    }

    #[test]
    fn build_gemini_request_texts_in_order() {
        let texts = vec!["alpha".to_string(), "beta".to_string()];
        let body = build_gemini_request("gemini-embedding-2", &texts);
        let requests = body["requests"].as_array().unwrap();
        assert_eq!(requests[0]["content"]["parts"][0]["text"], "alpha");
        assert_eq!(requests[1]["content"]["parts"][0]["text"], "beta");
    }

    #[test]
    fn parse_gemini_response_extracts_vectors() {
        let response = serde_json::json!({
            "embeddings": [
                { "values": [0.1_f64, 0.2_f64, 0.3_f64] },
                { "values": [0.4_f64, 0.5_f64, 0.6_f64] }
            ]
        });
        let bytes = serde_json::to_vec(&response).unwrap();
        let vecs = parse_gemini_response(&bytes).unwrap();
        assert_eq!(vecs.len(), 2);
        assert_eq!(vecs[0].len(), 3);
        assert!((vecs[0][0] - 0.1).abs() < 1e-5);
        assert!((vecs[1][2] - 0.6).abs() < 1e-5);
    }

    #[test]
    fn parse_gemini_response_errors_on_missing_embeddings() {
        let bad = br#"{"error": "unauthorized"}"#;
        assert!(parse_gemini_response(bad).is_err());
    }

    #[test]
    fn parse_gemini_response_errors_on_non_float_value() {
        let bad = serde_json::json!({
            "embeddings": [{ "values": ["not-a-float"] }]
        });
        let bytes = serde_json::to_vec(&bad).unwrap();
        assert!(parse_gemini_response(&bytes).is_err());
    }

    // ---- DualEmbeddingResult helpers --------------------------------------

    #[test]
    fn dual_result_is_gemini_pending_when_primary_none() {
        let r = DualEmbeddingResult {
            primary: None,
            secondary: vec![0.1],
            primary_model_id: "p".into(),
            secondary_model_id: "s".into(),
        };
        assert!(r.is_gemini_pending());
    }

    #[test]
    fn dual_result_not_pending_when_primary_some() {
        let r = DualEmbeddingResult {
            primary: Some(vec![0.1]),
            secondary: vec![0.2],
            primary_model_id: "p".into(),
            secondary_model_id: "s".into(),
        };
        assert!(!r.is_gemini_pending());
    }

    // ---- FastembedEmbedder (feature-gated) --------------------------------
    //
    // These tests require the 'fastembed' feature AND a network connection
    // on first run (to download the BGE-small-en-v1.5 model from Hugging Face
    // Hub into the local cache). After the first download the model is cached
    // on disk and subsequent runs are offline.
    //
    // Run with:
    //   cargo test --features fastembed -- --include-ignored fastembed
    //
    // The tests are `#[ignore]` so they don't block CI (which has no network
    // access or model cache). They remain fully compilable at all times when
    // the 'fastembed' feature is enabled.

    /// BGE-small-en-v1.5 produces 384-dimensional vectors.
    const BGE_SMALL_DIM: usize = 384;

    /// Verify that `FastembedEmbedder::new` constructs successfully, that
    /// `model_id()` reflects the expected BGE model name, and that embedding
    /// a pair of strings returns the correct shape.
    ///
    /// # Why ignored
    /// Requires downloading ~130 MB ONNX model from Hugging Face on first run.
    #[cfg(feature = "fastembed")]
    #[tokio::test]
    #[ignore = "requires fastembed model download (~130 MB) on first run"]
    async fn fastembed_embedder_constructs_and_embeds() {
        let embedder = FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL)
            .expect("FastembedEmbedder::new should succeed with fastembed feature");

        assert_eq!(
            embedder.model_id(),
            FastembedEmbedder::DEFAULT_MODEL,
            "model_id() must reflect the BGE model name"
        );

        let texts = vec![
            "Rust is a systems programming language.".to_string(),
            "Embeddings capture semantic meaning.".to_string(),
        ];
        let vecs = embedder.embed(&texts).await
            .expect("embed should succeed with fastembed feature");

        assert_eq!(vecs.len(), 2, "one vector per input text");
        assert_eq!(vecs[0].len(), BGE_SMALL_DIM, "BGE-small produces 384-dim vectors");
        assert_eq!(vecs[1].len(), BGE_SMALL_DIM, "BGE-small produces 384-dim vectors");
    }

    /// Verify that embedding the same text twice yields identical vectors
    /// (determinism is a hard requirement for the derived-and-rebuildable design).
    ///
    /// # Why ignored
    /// Requires downloading ~130 MB ONNX model from Hugging Face on first run.
    #[cfg(feature = "fastembed")]
    #[tokio::test]
    #[ignore = "requires fastembed model download (~130 MB) on first run"]
    async fn fastembed_embedder_is_deterministic() {
        let embedder = FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL)
            .expect("FastembedEmbedder::new should succeed with fastembed feature");

        let text = vec!["The quick brown fox jumps over the lazy dog.".to_string()];
        let v1 = embedder.embed(&text).await.expect("first embed");
        let v2 = embedder.embed(&text).await.expect("second embed");

        assert_eq!(v1, v2, "fastembed must produce identical vectors for the same input");
    }

    /// Verify that `FastembedEmbedder::new` returns an error when the feature
    /// is DISABLED (the stub path). This test runs in the default (no-feature)
    /// build and confirms the runtime guard is in place.
    #[cfg(not(feature = "fastembed"))]
    #[test]
    fn fastembed_embedder_new_errors_without_feature() {
        let result = FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL);
        assert!(
            result.is_err(),
            "FastembedEmbedder::new must return Err when the 'fastembed' feature is off"
        );
        let msg = result.err().unwrap().to_string();
        assert!(
            msg.contains("fastembed"),
            "error message should mention the 'fastembed' feature, got: {msg}"
        );
    }

    /// DualEmbedder with a `FastembedEmbedder` in the secondary slot works
    /// correctly: both primary and secondary vectors are produced, the model_ids
    /// are correctly reported, and the vectors are distinct (different spaces).
    ///
    /// # Why ignored
    /// Requires downloading ~130 MB ONNX model from Hugging Face on first run.
    #[cfg(feature = "fastembed")]
    #[tokio::test]
    #[ignore = "requires fastembed model download (~130 MB) on first run"]
    async fn dual_embedder_with_fastembed_secondary() {
        let dual = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(
                FastembedEmbedder::new(FastembedEmbedder::DEFAULT_MODEL)
                    .expect("FastembedEmbedder in secondary slot"),
            ),
        };

        let texts = vec!["knowledge graphs connect ideas".to_string()];
        let results = dual.embed_dual(&texts).await.expect("embed_dual");

        assert_eq!(results.len(), 1);
        let r = &results[0];

        // Primary (fake, dim=8) is always present when the primary is up.
        assert!(r.primary.is_some(), "primary must be Some");
        assert_eq!(r.primary.as_ref().unwrap().len(), 8, "fake primary is 8-dim");

        // Secondary (fastembed, dim=384) is always present.
        assert_eq!(r.secondary.len(), BGE_SMALL_DIM, "fastembed secondary is 384-dim");

        assert_eq!(r.secondary_model_id, FastembedEmbedder::DEFAULT_MODEL);
        assert!(!r.is_gemini_pending());
    }
}

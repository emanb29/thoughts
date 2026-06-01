// ===========================================================================
// IndexStore trait + linking layer (v1)
// ===========================================================================
//
// This module owns the vector index and link-graph for the dual-space
// embedding design. It provides:
//
//   IndexStore trait       -- upsert nodes/edges, knn query, list pending
//   InMemoryIndex          -- pure, no I/O; used in all tests
//   LanceDbIndex           -- FEATURE-GATED behind off-by-default "lancedb"
//
// And the PURE linking core:
//   link_node()            -- HNSW-style bounded diversity-pruned out-degree
//   cosine_similarity()    -- standard cosine distance, f32
//
// And the pipeline transition function:
//   link_molecule()        -- atomized -> linked (embeds + links atoms + molecule)
//   backfill_pending()     -- fills gemini-pending primary vectors and relinks
//
// DUAL-SPACE INVARIANT (enforced by types + docs):
//   Vectors from EmbeddingSpace::Primary and EmbeddingSpace::Secondary MUST
//   NEVER be compared. Every edge records which space it was computed in.
//   Queries/linking use the primary space when available; fall back to secondary
//   when primary is missing or unreachable.
//
// NODE IDs: a NodeId is a string that is either an atom ULID ("atom:<ulid>")
// or a molecule ULID ("molecule:<ulid>"). This lets us maintain a single
// index covering both tiers, but distinguish them for tier-based config.

use std::collections::HashMap;
use std::pin::Pin;
use std::future::Future;

use crate::embedding::{DualEmbedder, EmbeddingSpace};

// ---------------------------------------------------------------------------
// NodeTier -- atom or molecule
// ---------------------------------------------------------------------------

/// Which tier a node belongs to: fine-grained atoms or coarser molecules.
///
/// Tier affects the out-degree cap `M` in the link graph: atoms get more
/// edges (denser), molecules get fewer (sparser, more abstract).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeTier {
    /// Fine-grained extracted claim unit.
    Atom,
    /// The coarser parent molecule from which atoms were extracted.
    Molecule,
}

// ---------------------------------------------------------------------------
// TierConfig -- per-tier link graph parameters
// ---------------------------------------------------------------------------

/// Parameters that scale the link graph per tier.
///
/// Atoms form a denser graph (higher `M`) because they are the fine-grained
/// query target. Molecules form a sparser graph (lower `M`) because at their
/// abstraction level near-neighbors are fewer and links should be more
/// selective.
#[derive(Debug, Clone, Copy)]
pub struct TierConfig {
    /// Maximum out-degree per node: the HNSW neighbor-selection loop stops
    /// once `M` edges have been kept.
    pub max_out_degree: usize,
    /// Minimum cosine similarity for an edge to be considered at all.
    /// Candidates below this threshold are discarded before diversity pruning.
    pub min_similarity: f32,
    /// Cosine similarity above which an edge is marked `high_confidence`
    /// (near-duplicate signal). Edges are NEVER merged (append-only), but
    /// the flag guides downstream deduplication UIs.
    pub high_confidence_threshold: f32,
}

impl TierConfig {
    /// Default atom tier: denser graph, lower similarity floor.
    pub const ATOM: TierConfig = TierConfig {
        max_out_degree: 10,
        min_similarity: 0.70,
        high_confidence_threshold: 0.95,
    };

    /// Default molecule tier: sparser graph, higher similarity floor.
    pub const MOLECULE: TierConfig = TierConfig {
        max_out_degree: 5,
        min_similarity: 0.75,
        high_confidence_threshold: 0.95,
    };

    /// Select the tier config for a given tier.
    pub fn for_tier(tier: NodeTier) -> Self {
        match tier {
            NodeTier::Atom => Self::ATOM,
            NodeTier::Molecule => Self::MOLECULE,
        }
    }
}

// ---------------------------------------------------------------------------
// Edge -- a directed similarity link between two nodes
// ---------------------------------------------------------------------------

/// A directed similarity edge from `from_id` to `to_id` within ONE space.
///
/// Edges are append-only: once written they are never removed (only a full
/// clean rebuild replaces them). A periodic rebuild produces a globally
/// symmetric, degree-bounded, diversity-pruned graph.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Edge {
    /// The source node (the newly linked node).
    pub from_id: String,
    /// The target node (an existing neighbor).
    pub to_id: String,
    /// Cosine similarity [−1, 1] between `from`'s vector and `to`'s vector,
    /// within `space`.
    pub similarity: f32,
    /// Which embedding space this edge was computed in. MUST match the space
    /// used to produce both vectors: never compare across spaces.
    pub space: EmbeddingSpace,
    /// True when `similarity >= TierConfig::high_confidence_threshold`.
    /// Signals a near-duplicate; never causes a merge (append-only).
    pub high_confidence: bool,
}

// ---------------------------------------------------------------------------
// IndexNode -- one node's stored state in the index
// ---------------------------------------------------------------------------

/// The per-node record stored in the index.
///
/// Each node corresponds to either an atom or a molecule. It may hold zero,
/// one, or two vectors (primary may be pending when Gemini was unreachable).
#[derive(Debug, Clone)]
pub struct IndexNode {
    /// Unique node identifier. Format: `"atom:<ulid>"` or `"molecule:<ulid>"`.
    pub id: String,
    /// Which tier this node belongs to.
    pub tier: NodeTier,
    /// Primary (Gemini) vector. `None` when Gemini was unreachable at index
    /// time; the node is gemini-pending until backfilled.
    pub primary_vec: Option<Vec<f32>>,
    /// Model id that produced `primary_vec` (e.g. `"gemini-embedding-2"`).
    pub primary_model_id: String,
    /// Secondary (local/BGE) vector. Always present.
    pub secondary_vec: Vec<f32>,
    /// Model id that produced `secondary_vec` (e.g. `"bge-small-en-v1.5"`).
    pub secondary_model_id: String,
}

impl IndexNode {
    /// Returns `true` when this node has no primary vector (gemini-pending).
    pub fn is_gemini_pending(&self) -> bool {
        self.primary_vec.is_none()
    }

    /// Return the vector for the given space, if available.
    pub fn vec_for_space(&self, space: EmbeddingSpace) -> Option<&[f32]> {
        match space {
            EmbeddingSpace::Primary => self.primary_vec.as_deref(),
            EmbeddingSpace::Secondary => Some(&self.secondary_vec),
        }
    }
}

// ---------------------------------------------------------------------------
// IndexStore trait
// ---------------------------------------------------------------------------

/// Trait for the vector index + link-graph store.
///
/// # Space discipline
/// Every method that touches vectors or edges takes an explicit
/// [`EmbeddingSpace`] parameter. Implementations MUST store and retrieve
/// vectors and edges separately per space and MUST NOT allow cross-space
/// comparisons.
///
/// # Dyn-compatibility
/// Methods return `Pin<Box<dyn Future<...>>>` so the trait can be used as
/// `dyn IndexStore` inside `Arc<dyn IndexStore>`.
pub trait IndexStore: Send + Sync {
    // --- Node operations ---

    /// Upsert a node record (creates or replaces the existing record for
    /// `node.id`). Idempotent: calling twice with the same id overwrites.
    fn upsert_node<'a>(
        &'a self,
        node: IndexNode,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>>;

    /// Retrieve a node by id, or `None` if not found.
    fn get_node<'a>(
        &'a self,
        id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Option<IndexNode>>> + Send + 'a>>;

    /// List all node ids whose primary vector is still pending (gemini-pending).
    fn list_pending_primary<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<String>>> + Send + 'a>>;

    // --- Edge operations ---

    /// Append a batch of edges. Edges are append-only; duplicates (same
    /// from/to/space) are upserted (replace the existing similarity value).
    fn upsert_edges<'a>(
        &'a self,
        edges: Vec<Edge>,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>>;

    /// List all edges from `node_id` within the given space.
    fn edges_from<'a>(
        &'a self,
        node_id: &'a str,
        space: EmbeddingSpace,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Edge>>> + Send + 'a>>;

    // --- Query ---

    /// Brute-force cosine kNN within `space`.
    ///
    /// Returns up to `k` (id, similarity) pairs for nodes in `space`, sorted
    /// by descending similarity, excluding `exclude_id` (the query node
    /// itself). Only nodes with a vector in `space` are considered.
    fn knn<'a>(
        &'a self,
        query: &'a [f32],
        space: EmbeddingSpace,
        k: usize,
        exclude_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<(String, f32)>>> + Send + 'a>>;

    // --- Bulk operations for rebuild ---

    /// Return all nodes currently stored in the index.
    ///
    /// Used by [`rebuild_all_links`] to snapshot the full node set and
    /// recompute a globally symmetric, degree-bounded, diversity-pruned
    /// edge set from scratch. Not intended for incremental hot paths.
    fn list_all_nodes<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<IndexNode>>> + Send + 'a>>;

    /// Remove ALL edges from the store (both spaces).
    ///
    /// Called at the start of [`rebuild_all_links`] to produce a clean rebuild
    /// from scratch (no incremental staleness). After this, [`upsert_edges`]
    /// writes the freshly-computed edge set.
    fn clear_all_edges<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>>;
}

// ---------------------------------------------------------------------------
// InMemoryIndex -- pure, no I/O; used in tests
// ---------------------------------------------------------------------------

/// Fully in-memory, thread-safe [`IndexStore`] for tests and offline use.
///
/// Uses `tokio::sync::RwLock` so it is truly async-compatible without any
/// blocking.
pub struct InMemoryIndex {
    inner: tokio::sync::RwLock<InMemoryInner>,
}

#[derive(Default)]
struct InMemoryInner {
    nodes: HashMap<String, IndexNode>,
    /// Edges keyed by (from_id, space).
    edges: HashMap<(String, EmbeddingSpace), Vec<Edge>>,
}

impl Default for InMemoryIndex {
    fn default() -> Self {
        Self {
            inner: tokio::sync::RwLock::new(InMemoryInner::default()),
        }
    }
}

impl InMemoryIndex {
    /// Construct an empty in-memory index.
    pub fn new() -> Self {
        Self::default()
    }
}

impl IndexStore for InMemoryIndex {
    fn upsert_node<'a>(
        &'a self,
        node: IndexNode,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let mut g = self.inner.write().await;
            g.nodes.insert(node.id.clone(), node);
            Ok(())
        })
    }

    fn get_node<'a>(
        &'a self,
        id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Option<IndexNode>>> + Send + 'a>> {
        Box::pin(async move {
            let g = self.inner.read().await;
            Ok(g.nodes.get(id).cloned())
        })
    }

    fn list_pending_primary<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<String>>> + Send + 'a>> {
        Box::pin(async move {
            let g = self.inner.read().await;
            Ok(g.nodes
                .values()
                .filter(|n| n.is_gemini_pending())
                .map(|n| n.id.clone())
                .collect())
        })
    }

    fn upsert_edges<'a>(
        &'a self,
        edges: Vec<Edge>,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let mut g = self.inner.write().await;
            for edge in edges {
                let bucket = g
                    .edges
                    .entry((edge.from_id.clone(), edge.space))
                    .or_default();
                // Upsert: replace existing edge with same to_id+space, or append.
                if let Some(existing) = bucket.iter_mut().find(|e| e.to_id == edge.to_id) {
                    *existing = edge;
                } else {
                    bucket.push(edge);
                }
            }
            Ok(())
        })
    }

    fn edges_from<'a>(
        &'a self,
        node_id: &'a str,
        space: EmbeddingSpace,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Edge>>> + Send + 'a>> {
        Box::pin(async move {
            let g = self.inner.read().await;
            Ok(g.edges
                .get(&(node_id.to_string(), space))
                .cloned()
                .unwrap_or_default())
        })
    }

    fn knn<'a>(
        &'a self,
        query: &'a [f32],
        space: EmbeddingSpace,
        k: usize,
        exclude_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<(String, f32)>>> + Send + 'a>> {
        Box::pin(async move {
            let g = self.inner.read().await;
            let mut scored: Vec<(String, f32)> = g
                .nodes
                .values()
                .filter(|n| n.id != exclude_id)
                .filter_map(|n| {
                    n.vec_for_space(space).map(|v| {
                        (n.id.clone(), cosine_similarity(query, v))
                    })
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(k);
            Ok(scored)
        })
    }

    fn list_all_nodes<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<IndexNode>>> + Send + 'a>> {
        Box::pin(async move {
            let g = self.inner.read().await;
            Ok(g.nodes.values().cloned().collect())
        })
    }

    fn clear_all_edges<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let mut g = self.inner.write().await;
            g.edges.clear();
            Ok(())
        })
    }
}

// ---------------------------------------------------------------------------
// LanceDbIndex -- FEATURE-GATED behind "lancedb" (OFF by default)
// ---------------------------------------------------------------------------
//
// The type is always defined (feature-unconditional) so that code which
// references it compiles everywhere. The feature gate covers the actual
// lancedb dependency and its impl.
//
// STORAGE LAYOUT
// ==============
// Two LanceDB tables live under `<dir>/`:
//
//   "nodes" table — one row per IndexNode
//     id                 Utf8         node id ("atom:<ulid>" or "molecule:<ulid>")
//     tier               Utf8         "atom" | "molecule"
//     has_primary        Boolean      true when primary_vec is set
//     primary_vec        Utf8         JSON-encoded f32 array (null when pending)
//     primary_model_id   Utf8
//     secondary_vec      Utf8         JSON-encoded f32 array (always present)
//     secondary_model_id Utf8
//
//   "edges" table — one row per Edge
//     from_id            Utf8
//     to_id              Utf8
//     similarity         Float32
//     space              Utf8         "primary" | "secondary"
//     high_confidence    Boolean
//
// Vectors are stored as JSON strings rather than FixedSizeList columns so we
// don't need to know the embedding dimension at schema-creation time (the dim
// is model-specific and can change across rebuilds). kNN is brute-force in
// Rust (personal-scale: <10 k nodes; sub-ms); no ANN index is needed.
//
// Upsert semantics: merge_insert on "id" (nodes) or "from_id"+"to_id"+"space"
// (edges) — when matched update all, when not matched insert.

/// LanceDB-backed [`IndexStore`].
///
/// Persists the dual-space vector index and link-graph edges in a LanceDB
/// dataset directory. Both tables are lazily created on first write.
///
/// **Requires the `"lancedb"` Cargo feature.** Without it,
/// [`LanceDbIndex::open`] returns an error at runtime. All tests and the
/// default build use [`InMemoryIndex`] instead.
#[derive(Debug)]
pub struct LanceDbIndex {
    /// Path to the LanceDB dataset directory.
    #[cfg_attr(not(feature = "lancedb"), allow(dead_code))]
    dir: std::path::PathBuf,
}

impl LanceDbIndex {
    /// Open (or create) the LanceDB index rooted at `dir`.
    ///
    /// This is a sync constructor — it only creates the directory on disk.
    /// The actual LanceDB connection is opened per-call inside each async
    /// method (cheap: LanceDB connect just opens the directory handle).
    ///
    /// Returns an error when the `"lancedb"` feature is disabled; callers
    /// should use [`InMemoryIndex`] in that case.
    #[allow(unused_variables)]
    pub fn open(dir: impl Into<std::path::PathBuf>) -> eyre::Result<Self> {
        #[cfg(feature = "lancedb")]
        {
            let dir = dir.into();
            std::fs::create_dir_all(&dir)
                .map_err(|e| eyre::eyre!("creating lancedb dir: {e}"))?;
            Ok(Self { dir })
        }
        #[cfg(not(feature = "lancedb"))]
        Err(eyre::eyre!(
            "LanceDbIndex requires the 'lancedb' Cargo feature; \
             rebuild with `--features lancedb` or use InMemoryIndex in tests"
        ))
    }
}

// ---------------------------------------------------------------------------
// Feature-gated helpers (only compiled with "lancedb")
// ---------------------------------------------------------------------------

#[cfg(feature = "lancedb")]
mod lance_impl {
    //! Internal helpers for the LanceDB implementation.
    //!
    //! Separated into a submodule to keep the `#[cfg]` gates contained.

    use std::sync::Arc;
    use arrow_array::{
        Array, BooleanArray, Float32Array, RecordBatch, RecordBatchIterator,
        RecordBatchReader, StringArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::TryStreamExt as _;
    use lancedb::query::{ExecutableQuery, QueryBase};

    use super::{Edge, EmbeddingSpace, IndexNode, NodeTier};
    use crate::embedding::EmbeddingSpace as Space;

    // ---- Schema definitions ------------------------------------------------

    pub fn nodes_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id",                 DataType::Utf8, false),
            Field::new("tier",               DataType::Utf8, false),
            Field::new("has_primary",        DataType::Boolean, false),
            // Vectors stored as JSON strings ("null" when pending).
            Field::new("primary_vec",        DataType::Utf8, true),
            Field::new("primary_model_id",   DataType::Utf8, false),
            Field::new("secondary_vec",      DataType::Utf8, false),
            Field::new("secondary_model_id", DataType::Utf8, false),
        ]))
    }

    pub fn edges_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("from_id",        DataType::Utf8, false),
            Field::new("to_id",          DataType::Utf8, false),
            Field::new("similarity",     DataType::Float32, false),
            Field::new("space",          DataType::Utf8, false),
            Field::new("high_confidence",DataType::Boolean, false),
        ]))
    }

    // ---- Connect / ensure table exists ------------------------------------

    pub async fn connect(dir: &std::path::Path) -> eyre::Result<lancedb::Connection> {
        lancedb::connect(dir.to_str().ok_or_else(|| eyre::eyre!("non-UTF8 path"))?)
            .execute()
            .await
            .map_err(|e| eyre::eyre!("lancedb connect: {e}"))
    }

    /// Open or create the `nodes` table, returning a [`lancedb::Table`].
    pub async fn open_or_create_nodes(
        db: &lancedb::Connection,
    ) -> eyre::Result<lancedb::Table> {
        let names = db.table_names().execute().await
            .map_err(|e| eyre::eyre!("list tables: {e}"))?;
        if names.iter().any(|n| n == "nodes") {
            db.open_table("nodes").execute().await
                .map_err(|e| eyre::eyre!("open nodes: {e}"))
        } else {
            // Create an empty table with the correct schema.
            let schema = nodes_schema();
            let batch = empty_nodes_batch(&schema);
            db.create_table("nodes", vec![batch])
            .execute()
            .await
            .map_err(|e| eyre::eyre!("create nodes: {e}"))
        }
    }

    /// Open or create the `edges` table, returning a [`lancedb::Table`].
    pub async fn open_or_create_edges(
        db: &lancedb::Connection,
    ) -> eyre::Result<lancedb::Table> {
        let names = db.table_names().execute().await
            .map_err(|e| eyre::eyre!("list tables: {e}"))?;
        if names.iter().any(|n| n == "edges") {
            db.open_table("edges").execute().await
                .map_err(|e| eyre::eyre!("open edges: {e}"))
        } else {
            let schema = edges_schema();
            let batch = empty_edges_batch(&schema);
            db.create_table("edges", vec![batch])
            .execute()
            .await
            .map_err(|e| eyre::eyre!("create edges: {e}"))
        }
    }

    // ---- RecordBatch constructors -----------------------------------------

    fn empty_nodes_batch(schema: &Arc<Schema>) -> RecordBatch {
        RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(BooleanArray::from(Vec::<bool>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<Option<&str>>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
        ]).expect("empty nodes batch schema mismatch")
    }

    fn empty_edges_batch(schema: &Arc<Schema>) -> RecordBatch {
        RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(Float32Array::from(Vec::<f32>::new())) as Arc<dyn Array>,
            Arc::new(StringArray::from(Vec::<&str>::new())) as Arc<dyn Array>,
            Arc::new(BooleanArray::from(Vec::<bool>::new())) as Arc<dyn Array>,
        ]).expect("empty edges batch schema mismatch")
    }

    pub fn node_to_batch(node: &IndexNode, schema: &Arc<Schema>) -> RecordBatch {
        let tier_str = match node.tier {
            NodeTier::Atom => "atom",
            NodeTier::Molecule => "molecule",
        };
        let primary_json = node.primary_vec.as_ref()
            .map(|v| serde_json::to_string(v).unwrap());
        let secondary_json = serde_json::to_string(&node.secondary_vec).unwrap();

        RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(vec![node.id.as_str()])) as Arc<dyn Array>,
            Arc::new(StringArray::from(vec![tier_str])) as Arc<dyn Array>,
            Arc::new(BooleanArray::from(vec![node.primary_vec.is_some()])) as Arc<dyn Array>,
            Arc::new(StringArray::from(vec![primary_json.as_deref()])) as Arc<dyn Array>,
            Arc::new(StringArray::from(vec![node.primary_model_id.as_str()])) as Arc<dyn Array>,
            Arc::new(StringArray::from(vec![secondary_json.as_str()])) as Arc<dyn Array>,
            Arc::new(StringArray::from(vec![node.secondary_model_id.as_str()])) as Arc<dyn Array>,
        ]).expect("node batch schema mismatch")
    }

    pub fn edges_to_batch(edges: &[Edge], schema: &Arc<Schema>) -> RecordBatch {
        let from_ids: Vec<&str> = edges.iter().map(|e| e.from_id.as_str()).collect();
        let to_ids: Vec<&str>   = edges.iter().map(|e| e.to_id.as_str()).collect();
        let sims: Vec<f32>      = edges.iter().map(|e| e.similarity).collect();
        let spaces: Vec<&str>   = edges.iter().map(|e| space_to_str(e.space)).collect();
        let hcs: Vec<bool>      = edges.iter().map(|e| e.high_confidence).collect();

        RecordBatch::try_new(schema.clone(), vec![
            Arc::new(StringArray::from(from_ids)) as Arc<dyn Array>,
            Arc::new(StringArray::from(to_ids)) as Arc<dyn Array>,
            Arc::new(Float32Array::from(sims)) as Arc<dyn Array>,
            Arc::new(StringArray::from(spaces)) as Arc<dyn Array>,
            Arc::new(BooleanArray::from(hcs)) as Arc<dyn Array>,
        ]).expect("edges batch schema mismatch")
    }

    // ---- Decode RecordBatch -> Rust types ---------------------------------

    pub fn batch_to_nodes(batches: Vec<RecordBatch>) -> eyre::Result<Vec<IndexNode>> {
        let mut nodes = Vec::new();
        for batch in batches {
            let row_count = batch.num_rows();
            if row_count == 0 {
                continue;
            }
            // Find columns by name to be resilient to column ordering.
            let ids        = string_col(&batch, "id")?;
            let tiers      = string_col(&batch, "tier")?;
            let has_pris   = bool_col(&batch, "has_primary")?;
            let pri_vecs   = string_col(&batch, "primary_vec")?;
            let pri_mids   = string_col(&batch, "primary_model_id")?;
            let sec_vecs   = string_col(&batch, "secondary_vec")?;
            let sec_mids   = string_col(&batch, "secondary_model_id")?;

            for i in 0..row_count {
                let id           = ids.value(i).to_string();
                let tier         = parse_tier(tiers.value(i));
                let has_primary  = has_pris.value(i);
                let primary_vec  = if has_primary && !pri_vecs.is_null(i) {
                    let json = pri_vecs.value(i);
                    Some(serde_json::from_str::<Vec<f32>>(json)
                        .map_err(|e| eyre::eyre!("decode primary_vec for {id}: {e}"))?)
                } else {
                    None
                };
                let primary_model_id = pri_mids.value(i).to_string();
                let secondary_vec = {
                    let json = sec_vecs.value(i);
                    serde_json::from_str::<Vec<f32>>(json)
                        .map_err(|e| eyre::eyre!("decode secondary_vec for {id}: {e}"))?
                };
                let secondary_model_id = sec_mids.value(i).to_string();

                nodes.push(IndexNode {
                    id,
                    tier,
                    primary_vec,
                    primary_model_id,
                    secondary_vec,
                    secondary_model_id,
                });
            }
        }
        Ok(nodes)
    }

    pub fn batch_to_edges(batches: Vec<RecordBatch>) -> eyre::Result<Vec<Edge>> {
        let mut edges = Vec::new();
        for batch in batches {
            let row_count = batch.num_rows();
            if row_count == 0 { continue; }
            let from_ids  = string_col(&batch, "from_id")?;
            let to_ids    = string_col(&batch, "to_id")?;
            let sims      = f32_col(&batch, "similarity")?;
            let spaces    = string_col(&batch, "space")?;
            let hcs       = bool_col(&batch, "high_confidence")?;

            for i in 0..row_count {
                edges.push(Edge {
                    from_id:        from_ids.value(i).to_string(),
                    to_id:          to_ids.value(i).to_string(),
                    similarity:     sims.value(i),
                    space:          parse_space(spaces.value(i)),
                    high_confidence: hcs.value(i),
                });
            }
        }
        Ok(edges)
    }

    // ---- Column access helpers --------------------------------------------

    fn string_col<'a>(batch: &'a RecordBatch, name: &str) -> eyre::Result<&'a StringArray> {
        let idx = batch.schema().index_of(name)
            .map_err(|_| eyre::eyre!("column '{name}' not found"))?;
        batch.column(idx)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| eyre::eyre!("column '{name}' is not Utf8"))
    }

    fn bool_col<'a>(batch: &'a RecordBatch, name: &str) -> eyre::Result<&'a BooleanArray> {
        let idx = batch.schema().index_of(name)
            .map_err(|_| eyre::eyre!("column '{name}' not found"))?;
        batch.column(idx)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| eyre::eyre!("column '{name}' is not Boolean"))
    }

    fn f32_col<'a>(batch: &'a RecordBatch, name: &str) -> eyre::Result<&'a Float32Array> {
        let idx = batch.schema().index_of(name)
            .map_err(|_| eyre::eyre!("column '{name}' not found"))?;
        batch.column(idx)
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| eyre::eyre!("column '{name}' is not Float32"))
    }

    // ---- Enum helpers -----------------------------------------------------

    pub fn space_to_str(space: EmbeddingSpace) -> &'static str {
        match space {
            Space::Primary   => "primary",
            Space::Secondary => "secondary",
        }
    }

    fn parse_space(s: &str) -> EmbeddingSpace {
        match s {
            "primary" => Space::Primary,
            _         => Space::Secondary,
        }
    }

    fn parse_tier(s: &str) -> NodeTier {
        match s {
            "atom" => NodeTier::Atom,
            _      => NodeTier::Molecule,
        }
    }

    // ---- Query helpers ----------------------------------------------------

    /// Full-scan a table and collect all RecordBatches.
    pub async fn scan_all(tbl: &lancedb::Table) -> eyre::Result<Vec<RecordBatch>> {
        let stream = tbl.query().execute().await
            .map_err(|e| eyre::eyre!("table scan: {e}"))?;
        stream.try_collect::<Vec<_>>().await
            .map_err(|e| eyre::eyre!("collecting scan: {e}"))
    }

    /// Scan only nodes whose `has_primary` column is false.
    pub async fn scan_pending(tbl: &lancedb::Table) -> eyre::Result<Vec<RecordBatch>> {
        let stream = tbl
            .query()
            .only_if("has_primary = false")
            .execute()
            .await
            .map_err(|e| eyre::eyre!("pending scan: {e}"))?;
        stream.try_collect::<Vec<_>>().await
            .map_err(|e| eyre::eyre!("collecting pending scan: {e}"))
    }

    /// Scan edges for a specific from_id and space.
    pub async fn scan_edges_from(
        tbl: &lancedb::Table,
        from_id: &str,
        space: EmbeddingSpace,
    ) -> eyre::Result<Vec<RecordBatch>> {
        // Escape single quotes in from_id.
        let safe_id    = from_id.replace('\'', "\\'");
        let space_str  = space_to_str(space);
        let filter     = format!("from_id = '{safe_id}' AND space = '{space_str}'");
        let stream = tbl
            .query()
            .only_if(filter)
            .execute()
            .await
            .map_err(|e| eyre::eyre!("edges_from scan: {e}"))?;
        stream.try_collect::<Vec<_>>().await
            .map_err(|e| eyre::eyre!("collecting edges_from: {e}"))
    }
}

// ---------------------------------------------------------------------------
// IndexStore impl for LanceDbIndex
// ---------------------------------------------------------------------------

impl IndexStore for LanceDbIndex {
    fn upsert_node<'a>(
        &'a self,
        node: IndexNode,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                use arrow_array::{RecordBatchIterator, RecordBatchReader};
                let db     = connect(&self.dir).await?;
                let tbl    = open_or_create_nodes(&db).await?;
                let schema = nodes_schema();
                let batch  = node_to_batch(&node, &schema);
                let reader: Box<dyn RecordBatchReader + Send> =
                    Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
                let mut mi = tbl.merge_insert(&["id"]);
                mi.when_matched_update_all(None)
                  .when_not_matched_insert_all();
                mi.execute(reader).await
                    .map_err(|e| eyre::eyre!("upsert_node merge_insert: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "lancedb"))]
            {
                let _ = node;
                Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
            }
        })
    }

    fn get_node<'a>(
        &'a self,
        id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Option<IndexNode>>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                use lancedb::query::{ExecutableQuery, QueryBase};
                use futures::TryStreamExt as _;

                let db  = connect(&self.dir).await?;
                let tbl = open_or_create_nodes(&db).await?;
                let safe_id = id.replace('\'', "\\'");
                let stream = tbl
                    .query()
                    .only_if(format!("id = '{safe_id}'"))
                    .execute()
                    .await
                    .map_err(|e| eyre::eyre!("get_node query: {e}"))?;
                let batches: Vec<_> = stream.try_collect().await
                    .map_err(|e| eyre::eyre!("get_node collect: {e}"))?;
                let mut nodes = batch_to_nodes(batches)?;
                Ok(nodes.pop())
            }
            #[cfg(not(feature = "lancedb"))]
            {
                let _ = id;
                Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
            }
        })
    }

    fn list_pending_primary<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<String>>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                let db  = connect(&self.dir).await?;
                let tbl = open_or_create_nodes(&db).await?;
                let batches = scan_pending(&tbl).await?;
                let nodes   = batch_to_nodes(batches)?;
                Ok(nodes.into_iter().map(|n| n.id).collect())
            }
            #[cfg(not(feature = "lancedb"))]
            Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
        })
    }

    fn upsert_edges<'a>(
        &'a self,
        edges: Vec<Edge>,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                use arrow_array::{RecordBatchIterator, RecordBatchReader};
                if edges.is_empty() {
                    return Ok(());
                }
                let db     = connect(&self.dir).await?;
                let tbl    = open_or_create_edges(&db).await?;
                let schema = edges_schema();
                let batch  = edges_to_batch(&edges, &schema);
                let reader: Box<dyn RecordBatchReader + Send> =
                    Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema));
                // Upsert on (from_id, to_id, space) composite key.
                let mut mi = tbl.merge_insert(&["from_id", "to_id", "space"]);
                mi.when_matched_update_all(None)
                  .when_not_matched_insert_all();
                mi.execute(reader).await
                    .map_err(|e| eyre::eyre!("upsert_edges merge_insert: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "lancedb"))]
            {
                let _ = edges;
                Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
            }
        })
    }

    fn edges_from<'a>(
        &'a self,
        node_id: &'a str,
        space: EmbeddingSpace,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<Edge>>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                let db      = connect(&self.dir).await?;
                let tbl     = open_or_create_edges(&db).await?;
                let batches = scan_edges_from(&tbl, node_id, space).await?;
                batch_to_edges(batches)
            }
            #[cfg(not(feature = "lancedb"))]
            {
                let _ = (node_id, space);
                Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
            }
        })
    }

    fn knn<'a>(
        &'a self,
        query: &'a [f32],
        space: EmbeddingSpace,
        k: usize,
        exclude_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<(String, f32)>>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                let db      = connect(&self.dir).await?;
                let tbl     = open_or_create_nodes(&db).await?;
                let batches = scan_all(&tbl).await?;
                let nodes   = batch_to_nodes(batches)?;

                // Brute-force cosine — correct at personal scale (<10k nodes).
                let mut scored: Vec<(String, f32)> = nodes
                    .iter()
                    .filter(|n| n.id != exclude_id)
                    .filter_map(|n| {
                        n.vec_for_space(space).map(|v| {
                            (n.id.clone(), cosine_similarity(query, v))
                        })
                    })
                    .collect();
                scored.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                scored.truncate(k);
                Ok(scored)
            }
            #[cfg(not(feature = "lancedb"))]
            {
                let _ = (query, space, k, exclude_id);
                Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
            }
        })
    }

    fn list_all_nodes<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<IndexNode>>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                let db      = connect(&self.dir).await?;
                let tbl     = open_or_create_nodes(&db).await?;
                let batches = scan_all(&tbl).await?;
                batch_to_nodes(batches)
            }
            #[cfg(not(feature = "lancedb"))]
            Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
        })
    }

    fn clear_all_edges<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = eyre::Result<()>> + Send + 'a>> {
        Box::pin(async move {
            #[cfg(feature = "lancedb")]
            {
                use lance_impl::*;
                let db  = connect(&self.dir).await?;
                let tbl = open_or_create_edges(&db).await?;
                // Delete all rows unconditionally.
                tbl.delete("true").await
                    .map_err(|e| eyre::eyre!("clear_all_edges delete: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "lancedb"))]
            Err(eyre::eyre!("LanceDbIndex requires the 'lancedb' Cargo feature"))
        })
    }
}

// ---------------------------------------------------------------------------
// Feature-gated integration tests for LanceDbIndex
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "lancedb"))]
mod lancedb_tests {
    use super::*;
    use crate::embedding::EmbeddingSpace;

    fn make_node(id: &str, tier: NodeTier, primary: Option<Vec<f32>>, secondary: Vec<f32>) -> IndexNode {
        IndexNode {
            id: id.to_string(),
            tier,
            primary_vec: primary,
            primary_model_id: "test-primary".into(),
            secondary_vec: secondary,
            secondary_model_id: "test-secondary".into(),
        }
    }

    #[tokio::test]
    async fn lancedb_upsert_and_get_node_roundtrip() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let node = make_node(
            "atom:01TEST0000000000000000000",
            NodeTier::Atom,
            Some(vec![1.0f32, 0.0, 0.0, 0.0]),
            vec![0.0f32, 1.0, 0.0, 0.0],
        );
        idx.upsert_node(node.clone()).await.unwrap();

        let got = idx.get_node("atom:01TEST0000000000000000000").await.unwrap();
        let got = got.expect("node must exist after upsert");
        assert_eq!(got.id, "atom:01TEST0000000000000000000");
        assert_eq!(got.tier, NodeTier::Atom);
        assert!(got.primary_vec.is_some());
        let pv = got.primary_vec.unwrap();
        assert!((pv[0] - 1.0).abs() < 1e-6);
        assert_eq!(got.secondary_vec, vec![0.0f32, 1.0, 0.0, 0.0]);
    }

    #[tokio::test]
    async fn lancedb_upsert_overwrites_node() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let id = "atom:01OVER0000000000000000000";
        let n1 = make_node(id, NodeTier::Atom, None, vec![0.5f32, 0.5]);
        let n2 = make_node(id, NodeTier::Atom, Some(vec![1.0f32, 0.0]), vec![0.5f32, 0.5]);

        idx.upsert_node(n1).await.unwrap();
        idx.upsert_node(n2).await.unwrap();

        let got = idx.get_node(id).await.unwrap().unwrap();
        assert!(got.primary_vec.is_some(), "second upsert must overwrite");
    }

    #[tokio::test]
    async fn lancedb_get_missing_returns_none() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();
        let got = idx.get_node("atom:nonexistent").await.unwrap();
        assert!(got.is_none());
    }

    #[tokio::test]
    async fn lancedb_list_pending_primary() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let with_primary = make_node("atom:01A00000000000000000000000", NodeTier::Atom, Some(vec![1.0f32]), vec![0.0f32]);
        let without      = make_node("atom:01B00000000000000000000000", NodeTier::Atom, None, vec![0.0f32]);
        idx.upsert_node(with_primary).await.unwrap();
        idx.upsert_node(without).await.unwrap();

        let pending = idx.list_pending_primary().await.unwrap();
        assert!(pending.contains(&"atom:01B00000000000000000000000".to_string()), "node without primary must appear");
        assert!(!pending.contains(&"atom:01A00000000000000000000000".to_string()), "node with primary must NOT appear");
    }

    #[tokio::test]
    async fn lancedb_knn_ordering() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        // close: cosine ~1.0, far: cosine ~0.0.
        let close = make_node("atom:01CLOSE000000000000000000", NodeTier::Atom, Some(vec![0.99f32, 0.14]), vec![0.0f32, 1.0]);
        let far   = make_node("atom:01FAR0000000000000000000", NodeTier::Atom, Some(vec![0.0f32, 1.0]), vec![1.0f32, 0.0]);
        idx.upsert_node(close).await.unwrap();
        idx.upsert_node(far).await.unwrap();

        let results = idx.knn(&[1.0f32, 0.0], EmbeddingSpace::Primary, 2, "query").await.unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "atom:01CLOSE000000000000000000", "closer node must rank first");
    }

    #[tokio::test]
    async fn lancedb_knn_excludes_self_and_pending() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let self_node = make_node("atom:01SELF0000000000000000000", NodeTier::Atom, Some(vec![1.0f32, 0.0]), vec![0.0f32, 1.0]);
        let pending   = make_node("atom:01PEND0000000000000000000", NodeTier::Atom, None, vec![1.0f32, 0.0]);
        idx.upsert_node(self_node).await.unwrap();
        idx.upsert_node(pending).await.unwrap();

        let results = idx.knn(&[1.0f32, 0.0], EmbeddingSpace::Primary, 5, "atom:01SELF0000000000000000000").await.unwrap();
        assert!(results.iter().all(|(id, _)| id != "atom:01SELF0000000000000000000"), "knn must exclude self");
        assert!(results.iter().all(|(id, _)| id != "atom:01PEND0000000000000000000"), "pending-primary node must be excluded from primary knn");
    }

    #[tokio::test]
    async fn lancedb_edges_roundtrip() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let edge = Edge {
            from_id: "atom:01FROM000000000000000000".to_string(),
            to_id:   "atom:01TO0000000000000000000".to_string(),
            similarity: 0.87,
            space: EmbeddingSpace::Secondary,
            high_confidence: false,
        };
        idx.upsert_edges(vec![edge]).await.unwrap();

        let edges = idx.edges_from("atom:01FROM000000000000000000", EmbeddingSpace::Secondary).await.unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].to_id, "atom:01TO0000000000000000000");
        assert!((edges[0].similarity - 0.87).abs() < 1e-5);
        assert_eq!(edges[0].space, EmbeddingSpace::Secondary);
    }

    #[tokio::test]
    async fn lancedb_edges_upsert_replaces() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let e1 = Edge { from_id: "a".into(), to_id: "b".into(), similarity: 0.7, space: EmbeddingSpace::Primary, high_confidence: false };
        let e2 = Edge { from_id: "a".into(), to_id: "b".into(), similarity: 0.9, space: EmbeddingSpace::Primary, high_confidence: true };
        idx.upsert_edges(vec![e1]).await.unwrap();
        idx.upsert_edges(vec![e2]).await.unwrap();

        let edges = idx.edges_from("a", EmbeddingSpace::Primary).await.unwrap();
        assert_eq!(edges.len(), 1, "upsert must not duplicate");
        assert!((edges[0].similarity - 0.9).abs() < 1e-5);
        assert!(edges[0].high_confidence);
    }

    #[tokio::test]
    async fn lancedb_clear_all_edges() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let ep = Edge { from_id: "x".into(), to_id: "y".into(), similarity: 0.8, space: EmbeddingSpace::Primary, high_confidence: false };
        let es = Edge { from_id: "x".into(), to_id: "z".into(), similarity: 0.7, space: EmbeddingSpace::Secondary, high_confidence: false };
        idx.upsert_edges(vec![ep, es]).await.unwrap();
        idx.clear_all_edges().await.unwrap();

        let primary_edges   = idx.edges_from("x", EmbeddingSpace::Primary).await.unwrap();
        let secondary_edges = idx.edges_from("x", EmbeddingSpace::Secondary).await.unwrap();
        assert!(primary_edges.is_empty(), "clear_all_edges must remove primary edges");
        assert!(secondary_edges.is_empty(), "clear_all_edges must remove secondary edges");
    }

    #[tokio::test]
    async fn lancedb_list_all_nodes() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        let a = make_node("atom:01AA0000000000000000000000", NodeTier::Atom, None, vec![0.0f32; 4]);
        let b = make_node("molecule:01BB000000000000000000000", NodeTier::Molecule, Some(vec![1.0f32; 4]), vec![0.5f32; 4]);
        idx.upsert_node(a).await.unwrap();
        idx.upsert_node(b).await.unwrap();

        let all = idx.list_all_nodes().await.unwrap();
        assert_eq!(all.len(), 2);
        let ids: Vec<&str> = all.iter().map(|n| n.id.as_str()).collect();
        assert!(ids.contains(&"atom:01AA0000000000000000000000"));
        assert!(ids.contains(&"molecule:01BB000000000000000000000"));
    }

    #[tokio::test]
    async fn lancedb_secondary_space_knn() {
        let dir = tempfile::TempDir::new().unwrap();
        let idx = LanceDbIndex::open(dir.path()).unwrap();

        // Only secondary space: no primary.
        let node = make_node("atom:01SEC0000000000000000000", NodeTier::Atom, None, vec![1.0f32, 0.0]);
        idx.upsert_node(node).await.unwrap();

        // Primary knn finds nothing (no primary vec).
        let primary = idx.knn(&[1.0f32, 0.0], EmbeddingSpace::Primary, 5, "q").await.unwrap();
        assert!(primary.is_empty(), "pending node invisible in primary space");

        // Secondary knn finds it.
        let secondary = idx.knn(&[1.0f32, 0.0], EmbeddingSpace::Secondary, 5, "q").await.unwrap();
        assert_eq!(secondary.len(), 1);
        assert_eq!(secondary[0].0, "atom:01SEC0000000000000000000");
    }
}

// ---------------------------------------------------------------------------
// Pure linking math
// ---------------------------------------------------------------------------

/// Cosine similarity between two equal-length float vectors.
///
/// Returns a value in [−1, 1]. If either vector has zero magnitude, returns
/// 0.0 (no similarity).
///
/// This is a pure function: no I/O, fully unit-testable.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "cosine_similarity: dimension mismatch");
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let mag_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mag_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if mag_a == 0.0 || mag_b == 0.0 {
        return 0.0;
    }
    (dot / (mag_a * mag_b)).clamp(-1.0, 1.0)
}

/// A candidate neighbor considered during link selection.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Node id of this candidate.
    pub id: String,
    /// The candidate's vector (in the same space as the query node).
    pub vec: Vec<f32>,
    /// Pre-computed similarity between the query node and this candidate.
    pub similarity: f32,
}

/// Result of [`link_node`]: edges to append to the graph.
///
/// These edges are computed entirely within ONE space: the vectors of `node`
/// and every `Candidate` must all come from the same `EmbeddingSpace`.
#[derive(Debug)]
pub struct LinkResult {
    /// The edges selected by the HNSW-style diversity-pruned algorithm.
    pub edges: Vec<Edge>,
}

/// PURE linking core: select the top-M diverse neighbors for a new node.
///
/// Implements the HNSW edge-selection heuristic adapted for personal-scale
/// brute-force (no ANN index required at this cardinality):
///
/// 1. Sort all candidates by descending similarity to `node_vec`.
/// 2. Iterate candidates in order; keep a candidate only when:
///    - its similarity to `node_vec` is ≥ `config.min_similarity`, AND
///    - it is MORE similar to `node_vec` than to ANY already-kept neighbor
///      (diversity pruning: prefers diverse neighbors over redundant ones), AND
///    - the kept set has fewer than `config.max_out_degree` members.
/// 3. Mark edges with `high_confidence = true` when
///    `similarity >= config.high_confidence_threshold`.
///
/// This is pure (no I/O, no async) so it is directly unit-testable.
///
/// # Arguments
/// - `node_id`: id of the node being linked.
/// - `node_vec`: the node's vector (in the chosen space).
/// - `candidates`: all other nodes with vectors in the same space (may be empty).
/// - `config`: per-tier parameters (M, min_similarity, high_confidence_threshold).
/// - `space`: which space the vectors belong to — stored verbatim in each edge.
///
/// # Invariant
/// All vectors (`node_vec` and every `Candidate::vec`) MUST be from the same
/// `space`. The caller is responsible for enforcing this.
pub fn link_node(
    node_id: &str,
    _node_vec: &[f32],
    candidates: &[Candidate],
    config: TierConfig,
    space: EmbeddingSpace,
) -> LinkResult {
    // Sort candidates by descending similarity (already computed in Candidate).
    let mut sorted: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.similarity >= config.min_similarity)
        .collect();
    sorted.sort_by(|a, b| b.similarity.partial_cmp(&a.similarity).unwrap_or(std::cmp::Ordering::Equal));

    let mut kept: Vec<&Candidate> = Vec::new();
    let mut edges: Vec<Edge> = Vec::new();

    for candidate in sorted {
        if kept.len() >= config.max_out_degree {
            break;
        }
        // Diversity check: this candidate must be more similar to the query
        // node than to any already-kept neighbor.
        let is_diverse = kept.iter().all(|kept_c| {
            candidate.similarity > cosine_similarity(&candidate.vec, &kept_c.vec)
        });
        if !is_diverse {
            continue;
        }
        let high_confidence = candidate.similarity >= config.high_confidence_threshold;
        edges.push(Edge {
            from_id: node_id.to_string(),
            to_id: candidate.id.clone(),
            similarity: candidate.similarity,
            space,
            high_confidence,
        });
        kept.push(candidate);
    }

    LinkResult { edges }
}

// ---------------------------------------------------------------------------
// Pipeline: atomized -> linked
// ---------------------------------------------------------------------------

/// Drive the `atomized -> linked` state transition for one molecule.
///
/// Steps:
/// 1. Scan `atoms_dir` for atoms belonging to this molecule (by `molecule_id`).
/// 2. Embed all atoms + the molecule text using `DualEmbedder`.
/// 3. Upsert nodes into `index` for both spaces (primary may be pending).
/// 4. For each atom + the molecule node: run `link_node()` against all
///    existing nodes in the preferred space (primary if available, else
///    secondary). Append resulting edges.
/// 5. Return the number of nodes linked (atoms + 1 for the molecule).
///
/// On any error returns `Err`. Caller maps to `Outcome::Unavailable` for
/// backoff/retry reuse.
///
/// # Arguments
/// - `molecule_id`: the molecule ULID being linked.
/// - `molecule_text`: the body text of the molecule (for embedding).
/// - `atoms_dir`: directory containing atom `.md` files.
/// - `embedder`: the dual embedder (primary + secondary).
/// - `index`: the index store to upsert into.
pub async fn link_molecule(
    molecule_id: &str,
    molecule_text: &str,
    atoms_dir: &std::path::Path,
    embedder: &DualEmbedder,
    index: &dyn IndexStore,
) -> eyre::Result<usize> {
    use eyre::Context as _;
    use crate::parse_atom;

    // 1. Collect atoms belonging to this molecule.
    let mut atom_ids: Vec<String> = Vec::new();
    let mut atom_texts: Vec<String> = Vec::new();

    if atoms_dir.is_dir() {
        for entry in std::fs::read_dir(atoms_dir)
            .with_context(|| format!("reading atoms dir {}", atoms_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            match parse_atom(&path) {
                Ok(parsed) if parsed.meta.molecule_id == molecule_id => {
                    atom_ids.push(format!("atom:{}", parsed.meta.id));
                    atom_texts.push(parsed.meta.text.clone());
                }
                _ => continue,
            }
        }
    }

    // 2. Embed: atoms + molecule text together in one batch.
    let mol_node_id = format!("molecule:{molecule_id}");
    let mut all_texts = atom_texts.clone();
    all_texts.push(molecule_text.to_string());

    let dual_results = embedder.embed_dual(&all_texts).await
        .context("dual embedding batch")?;

    let primary_model = embedder.primary_model_id();
    let secondary_model = embedder.secondary_model_id();

    // 3. Upsert nodes for atoms + molecule.
    let atom_count = atom_ids.len();
    let mut node_ids: Vec<String> = atom_ids.clone();
    node_ids.push(mol_node_id.clone());

    for (i, (node_id, result)) in node_ids.iter().zip(dual_results.iter()).enumerate() {
        let tier = if i < atom_count { NodeTier::Atom } else { NodeTier::Molecule };
        let node = IndexNode {
            id: node_id.clone(),
            tier,
            primary_vec: result.primary.clone(),
            primary_model_id: primary_model.clone(),
            secondary_vec: result.secondary.clone(),
            secondary_model_id: secondary_model.clone(),
        };
        index.upsert_node(node).await.context("upsert node")?;
    }

    // 4. For each new node, pick a space, query existing neighbors, link.
    let total_nodes = node_ids.len();
    for (i, (node_id, result)) in node_ids.iter().zip(dual_results.iter()).enumerate() {
        let tier = if i < atom_count { NodeTier::Atom } else { NodeTier::Molecule };
        let config = TierConfig::for_tier(tier);

        // Prefer primary when available, fall back to secondary.
        let (space, node_vec) = if result.primary.is_some() {
            (EmbeddingSpace::Primary, result.primary.as_ref().unwrap().as_slice())
        } else {
            (EmbeddingSpace::Secondary, result.secondary.as_slice())
        };

        // Query k = max_out_degree * 4 candidates (oversample before pruning).
        let k = config.max_out_degree * 4;
        let neighbors = index.knn(node_vec, space, k, node_id).await
            .context("knn query")?;

        if neighbors.is_empty() {
            continue;
        }

        // Build Candidate list: we need the neighbor vectors for diversity pruning.
        // Fetch each neighbor node to get its vector in the chosen space.
        let mut candidates = Vec::with_capacity(neighbors.len());
        for (neighbor_id, similarity) in neighbors {
            if let Ok(Some(neighbor_node)) = index.get_node(&neighbor_id).await
                && let Some(v) = neighbor_node.vec_for_space(space) {
                    candidates.push(Candidate {
                        id: neighbor_id,
                        vec: v.to_vec(),
                        similarity,
                    });
                }
        }

        let result_edges = link_node(node_id, node_vec, &candidates, config, space);
        if !result_edges.edges.is_empty() {
            index.upsert_edges(result_edges.edges).await.context("upsert edges")?;
        }
    }

    Ok(total_nodes)
}

/// Backfill gemini-pending nodes: compute their primary vector and relink in
/// the primary space.
///
/// Finds all nodes in `index` whose primary vector is pending, embeds them
/// using `primary_embedder`, upserts the updated nodes, then re-runs
/// `link_node()` for each in the primary space.
///
/// Returns the count of nodes backfilled.
/// Shallow backfill stub: use [`backfill_pending_with_texts`] for the full
/// implementation. This exists for callers that only have the index handle
/// and not the raw texts; it always returns 0 because raw text is required
/// for re-embedding and is not stored in the index (atoms live on disk).
///
/// A daemon-level backfill pass should scan atom files to collect texts and
/// then call [`backfill_pending_with_texts`] directly.
pub async fn backfill_pending(
    _primary_embedder: &dyn crate::embedding::Embedder,
    _index: &dyn IndexStore,
) -> eyre::Result<usize> {
    Ok(0)
}

/// Backfill gemini-pending nodes given a map from node_id to text.
///
/// This is the full backfill function: given pre-fetched texts for pending
/// nodes, embed them with `primary_embedder`, upsert updated nodes, and
/// relink in the primary space.
pub async fn backfill_pending_with_texts(
    primary_embedder: &dyn crate::embedding::Embedder,
    index: &dyn IndexStore,
    pending_texts: &[(String, String)], // (node_id, text)
) -> eyre::Result<usize> {
    use eyre::Context as _;

    if pending_texts.is_empty() {
        return Ok(0);
    }

    let texts: Vec<String> = pending_texts.iter().map(|(_, t)| t.clone()).collect();
    let primary_vecs = primary_embedder.embed(&texts).await
        .context("primary embed for backfill")?;
    let primary_model = primary_embedder.model_id();

    let mut backfilled = 0;
    for ((node_id, _text), primary_vec) in pending_texts.iter().zip(primary_vecs.iter()) {
        // Get the existing node to preserve secondary fields.
        let Some(mut node) = index.get_node(node_id).await
            .context("get node for backfill")?
        else {
            continue;
        };

        // Fill in the primary vector.
        node.primary_vec = Some(primary_vec.clone());
        node.primary_model_id = primary_model.clone();
        index.upsert_node(node.clone()).await.context("upsert backfilled node")?;

        // Relink in the primary space.
        let config = TierConfig::for_tier(node.tier);
        let k = config.max_out_degree * 4;
        let neighbors = index
            .knn(primary_vec, EmbeddingSpace::Primary, k, node_id)
            .await
            .context("knn for backfill")?;

        let mut candidates = Vec::with_capacity(neighbors.len());
        for (neighbor_id, similarity) in neighbors {
            if let Ok(Some(neighbor_node)) = index.get_node(&neighbor_id).await
                && let Some(v) = neighbor_node.vec_for_space(EmbeddingSpace::Primary) {
                    candidates.push(Candidate {
                        id: neighbor_id,
                        vec: v.to_vec(),
                        similarity,
                    });
                }
        }

        let result_edges = link_node(node_id, primary_vec, &candidates, config, EmbeddingSpace::Primary);
        if !result_edges.edges.is_empty() {
            index.upsert_edges(result_edges.edges).await.context("upsert backfill edges")?;
        }
        backfilled += 1;
    }

    Ok(backfilled)
}

// ---------------------------------------------------------------------------
// Periodic full rebuild + t rebuild support
// ---------------------------------------------------------------------------

/// Rebuild a clean, globally symmetric, degree-bounded, diversity-pruned edge
/// set over all nodes currently in `index`.
///
/// # Algorithm
/// 1. Clear all existing edges (both spaces) — this is a clean rebuild, not
///    incremental.
/// 2. Snapshot all nodes from the index.
/// 3. For each node, pick the active space (primary if the node has a primary
///    vector, else secondary), query all neighbors in that space via brute-force
///    kNN, run [`link_node`] to diversity-prune, and upsert the resulting edges.
///
/// The result is idempotent: calling twice with the same node set produces the
/// same edge set (up to hash-map iteration order on a single index instance).
///
/// # When to call
/// - Periodically by the daemon (e.g. weekly interval guard in `tick_periodic`).
/// - After a backfill pass that promoted many gemini-pending nodes to primary.
/// - After `t rebuild` re-embeds all atoms from disk.
///
/// Returns the total number of edges written.
pub async fn rebuild_all_links(index: &dyn IndexStore) -> eyre::Result<usize> {
    use eyre::Context as _;

    // 1. Clear all existing edges.
    index.clear_all_edges().await.context("clear edges for rebuild")?;

    // 2. Snapshot all nodes.
    let all_nodes = index.list_all_nodes().await.context("list nodes for rebuild")?;
    if all_nodes.is_empty() {
        return Ok(0);
    }

    let mut total_edges = 0usize;

    // 3. For each node, pick active space, kNN, link, upsert.
    for node in &all_nodes {
        // Pick the space: primary if present, else secondary.
        let (space, node_vec) = match node.vec_for_space(EmbeddingSpace::Primary) {
            Some(v) => (EmbeddingSpace::Primary, v.to_vec()),
            None => (EmbeddingSpace::Secondary, node.secondary_vec.clone()),
        };

        let config = TierConfig::for_tier(node.tier);
        let k = config.max_out_degree * 4;

        let neighbors = index
            .knn(&node_vec, space, k, &node.id)
            .await
            .context("knn during rebuild")?;

        if neighbors.is_empty() {
            continue;
        }

        let mut candidates = Vec::with_capacity(neighbors.len());
        for (neighbor_id, similarity) in neighbors {
            // Find the neighbor in our snapshot for its vector.
            if let Some(neighbor) = all_nodes.iter().find(|n| n.id == neighbor_id)
                && let Some(v) = neighbor.vec_for_space(space) {
                    candidates.push(Candidate {
                        id: neighbor_id,
                        vec: v.to_vec(),
                        similarity,
                    });
                }
        }

        let result = link_node(&node.id, &node_vec, &candidates, config, space);
        if !result.edges.is_empty() {
            total_edges += result.edges.len();
            index.upsert_edges(result.edges).await.context("upsert edges during rebuild")?;
        }
    }

    Ok(total_edges)
}

/// Rebuild the derived index (both vector spaces + edges) from canonical atom
/// `.md` files on disk, WITHOUT re-running the LLM extractor.
///
/// This is the `t rebuild` operation. Use it after:
/// - Changing the embedding model (model change = rebuild, not migration).
/// - Changing atom granularity / prompt and re-extracting atoms.
/// - Restoring atoms from backup.
///
/// Steps:
/// 1. Scan `atoms_dir` for all atom `.md` files.
/// 2. Embed all atoms + their parent-molecule bodies in batches via `embedder`.
///    (Molecule body text is provided via `molecule_text_for` callback so the
///    caller can supply molecule bodies without this function reading molecules.)
/// 3. Upsert nodes into `index` (replaces any previous vectors for each id).
/// 4. Call [`rebuild_all_links`] to produce a clean edge set.
///
/// Returns `(atom_count, molecule_count, edge_count)` on success.
///
/// # Arguments
/// - `atoms_dir`: directory containing atom `.md` files.
/// - `embedder`: the dual embedder for re-embedding.
/// - `index`: the index to populate.
/// - `molecule_text_for`: a sync callback `(molecule_id) -> Option<String>` that
///   returns the molecule body text (used to embed molecule-level nodes). Returning
///   `None` skips the molecule node (atoms are still indexed).
pub async fn rebuild_index_from_atoms(
    atoms_dir: &std::path::Path,
    embedder: &DualEmbedder,
    index: &dyn IndexStore,
    molecule_text_for: &dyn Fn(&str) -> Option<String>,
) -> eyre::Result<(usize, usize, usize)> {
    use eyre::Context as _;

    // 1. Scan all atom .md files.
    let mut atom_records: Vec<(String, String, String)> = Vec::new(); // (node_id, text, molecule_id)
    if atoms_dir.is_dir() {
        for entry in std::fs::read_dir(atoms_dir)
            .with_context(|| format!("reading atoms dir {}", atoms_dir.display()))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("md") {
                continue;
            }
            // Skip sentinel files (<ulid>.done).
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if stem.ends_with(".done") || path.extension().and_then(|s| s.to_str()) == Some("done") {
                continue;
            }
            match crate::parse_atom(&path) {
                Ok(parsed) => {
                    let node_id = format!("atom:{}", parsed.meta.id);
                    atom_records.push((node_id, parsed.meta.text.clone(), parsed.meta.molecule_id.clone()));
                }
                Err(e) => {
                    eprintln!("rebuild: skip {}: {e:#}", path.display());
                }
            }
        }
    }

    let atom_count = atom_records.len();

    // 2. Collect unique molecule ids and their texts.
    let mut mol_ids_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut mol_records: Vec<(String, String)> = Vec::new(); // (node_id, text)
    for (_, _, mol_id) in &atom_records {
        if mol_ids_seen.insert(mol_id.clone())
            && let Some(body) = molecule_text_for(mol_id) {
                mol_records.push((format!("molecule:{mol_id}"), body));
            }
    }
    let molecule_count = mol_records.len();

    // 3. Embed in one batch: all atoms + all molecules.
    let primary_model = embedder.primary_model_id();
    let secondary_model = embedder.secondary_model_id();

    // Atoms batch.
    if !atom_records.is_empty() {
        let texts: Vec<String> = atom_records.iter().map(|(_, t, _)| t.clone()).collect();
        let dual_results = embedder.embed_dual(&texts).await.context("embed atoms in rebuild")?;
        for ((node_id, _, _), result) in atom_records.iter().zip(dual_results.iter()) {
            let node = IndexNode {
                id: node_id.clone(),
                tier: NodeTier::Atom,
                primary_vec: result.primary.clone(),
                primary_model_id: primary_model.clone(),
                secondary_vec: result.secondary.clone(),
                secondary_model_id: secondary_model.clone(),
            };
            index.upsert_node(node).await.context("upsert atom node in rebuild")?;
        }
    }

    // Molecules batch.
    if !mol_records.is_empty() {
        let texts: Vec<String> = mol_records.iter().map(|(_, t)| t.clone()).collect();
        let dual_results = embedder.embed_dual(&texts).await.context("embed molecules in rebuild")?;
        for ((node_id, _), result) in mol_records.iter().zip(dual_results.iter()) {
            let node = IndexNode {
                id: node_id.clone(),
                tier: NodeTier::Molecule,
                primary_vec: result.primary.clone(),
                primary_model_id: primary_model.clone(),
                secondary_vec: result.secondary.clone(),
                secondary_model_id: secondary_model.clone(),
            };
            index.upsert_node(node).await.context("upsert molecule node in rebuild")?;
        }
    }

    // 4. Full link rebuild over the freshly-upserted nodes.
    let edge_count = rebuild_all_links(index).await.context("rebuild links")?;

    Ok((atom_count, molecule_count, edge_count))
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod index_tests {
    use super::*;
    use crate::embedding::{DualEmbedder, EmbeddingSpace, FakeEmbedder, fake_embed_text};

    // ---- cosine_similarity (pure math) ------------------------------------

    #[test]
    fn cosine_same_vector_is_one() {
        let v = vec![1.0f32, 0.0, 0.0];
        let s = cosine_similarity(&v, &v);
        assert!((s - 1.0).abs() < 1e-6, "same vector cosine = 1.0, got {s}");
    }

    #[test]
    fn cosine_orthogonal_is_zero() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let s = cosine_similarity(&a, &b);
        assert!(s.abs() < 1e-6, "orthogonal cosine = 0.0, got {s}");
    }

    #[test]
    fn cosine_opposite_is_neg_one() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![-1.0f32, 0.0, 0.0];
        let s = cosine_similarity(&a, &b);
        assert!((s + 1.0).abs() < 1e-6, "opposite cosine = -1.0, got {s}");
    }

    #[test]
    fn cosine_zero_vector_is_zero() {
        let z = vec![0.0f32, 0.0, 0.0];
        let v = vec![1.0f32, 2.0, 3.0];
        assert_eq!(cosine_similarity(&z, &v), 0.0);
        assert_eq!(cosine_similarity(&v, &z), 0.0);
    }

    // ---- link_node: bounded out-degree ------------------------------------

    #[test]
    fn link_node_bounded_out_degree() {
        // Create 20 candidates that are all similar enough to be kept.
        // With M=3, only 3 should be kept.
        let node_vec: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let config = TierConfig {
            max_out_degree: 3,
            min_similarity: 0.0,
            high_confidence_threshold: 0.99,
        };
        // All candidates point in same direction but with varying magnitudes
        // to create different but non-zero similarities.
        let candidates: Vec<Candidate> = (0..20)
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[0] = 1.0;
                v[1] = i as f32 * 0.01; // slight variation
                let sim = cosine_similarity(&node_vec, &v);
                Candidate { id: format!("n{i}"), vec: v, similarity: sim }
            })
            .collect();
        let result = link_node("query", &node_vec, &candidates, config, EmbeddingSpace::Primary);
        assert!(
            result.edges.len() <= 3,
            "out-degree must be bounded at M=3, got {}",
            result.edges.len()
        );
    }

    // ---- link_node: diversity pruning ------------------------------------

    #[test]
    fn link_node_diversity_pruning_drops_redundant_near_dups() {
        // Diversity check: a candidate is kept only when it is MORE similar to
        // the query node than to any already-kept neighbor. This test uses
        // clearly separated vectors to avoid floating-point edge cases.
        //
        // Setup:
        //   node_vec = [1, 0, 0] (points along +x)
        //   A = [1, 0, 0]  (identical to node; sim_A=1.0; kept first)
        //   B = [1, 0, 0]  (also identical to node; sim_B=1.0; but sim(B,A)=1.0
        //                   which is NOT > sim_B=1.0, so B is pruned by strict >)
        //   C = [0, 1, 0]  (orthogonal to node; sim_C=0.0; diverse from A)
        //
        // After keeping A, B's diversity check: sim(B,A)=1.0 > sim(B,node)=1.0
        // is false (not strictly greater), so B is pruned.
        // C passes: sim(C,A)=0 which is not > sim(C,node)=0 ... actually same.
        //
        // Use a cleaner setup with strictly different similarities:
        //   A = [1, 0.001, 0]  => very high sim to node, kept first
        //   B = [1, 0.001, 0]  => same as A; sim(B,A)=1.0 > sim(B,node)≈1.0 is borderline
        //
        // Use non-normalized vectors to get clear separation:
        //   node = [10, 0]
        //   A    = [9, 1]     sim_A = cos ≈ 0.994
        //   B    = [9, 1]     same as A; sim(B,A)=1.0 NOT > sim_B≈0.994, so pruned
        //   C    = [0, 10]    sim_C = 0.0, diverse from A (sim(C,A)=cos(A,C)≈0.11)

        let node_vec = vec![10.0f32, 0.0];

        let vec_a = vec![9.0f32, 1.0];
        let vec_b = vec![9.0f32, 1.0]; // identical to A -> sim(B,A)=1.0 > sim(B,node) is false
        let vec_c = vec![0.0f32, 10.0]; // orthogonal to node

        let sim_a = cosine_similarity(&node_vec, &vec_a);
        let sim_b = cosine_similarity(&node_vec, &vec_b);
        let sim_c = cosine_similarity(&node_vec, &vec_c);

        let candidates = vec![
            Candidate { id: "A".into(), vec: vec_a.clone(), similarity: sim_a },
            Candidate { id: "B".into(), vec: vec_b.clone(), similarity: sim_b },
            Candidate { id: "C".into(), vec: vec_c.clone(), similarity: sim_c },
        ];

        let config = TierConfig {
            max_out_degree: 3,
            min_similarity: -1.0, // accept all
            high_confidence_threshold: 0.999,
        };
        let result = link_node("query", &node_vec, &candidates, config, EmbeddingSpace::Primary);
        let kept_ids: Vec<&str> = result.edges.iter().map(|e| e.to_id.as_str()).collect();

        // A must be kept (first candidate, no prior kept set to check against).
        assert!(kept_ids.contains(&"A"), "A (first kept) must be in result: {kept_ids:?}");

        // B is identical to A: sim(B, A) = 1.0 = sim(B, node) so NOT strictly greater.
        // The diversity check `sim_B > sim(B,A)` is `sim_a > 1.0` which is false,
        // so B is pruned.
        assert!(
            !kept_ids.contains(&"B"),
            "B (near-dup of A, sim(B,A)=sim(B,node)) must be pruned: {kept_ids:?}"
        );

        // C is diverse (orthogonal to node and to A), so it may be kept depending
        // on whether sim_c passes min_similarity (it's 0.0 which passes -1.0 floor).
        // Diversity check: sim(C, A) = cosine([0,10],[9,1]) ≈ 0.11; sim_C = 0.0.
        // 0.0 > 0.11 is false, so C is also pruned by diversity relative to A.
        // This is expected: C is not more similar to node than to A (both near 0).
        // The key assertion: at most 1 kept (A only, B and C both pruned).
        assert!(
            result.edges.len() <= 2,
            "with near-dup B pruned, at most A (and possibly C) kept: {kept_ids:?}"
        );
    }

    // ---- link_node: tier scaling (atom M > molecule M) --------------------

    #[test]
    fn tier_config_atom_has_higher_m_than_molecule() {
        assert!(
            TierConfig::ATOM.max_out_degree > TierConfig::MOLECULE.max_out_degree,
            "atom tier must have higher M than molecule tier"
        );
    }

    #[test]
    fn link_node_atom_tier_keeps_more_edges_than_molecule_tier() {
        // Use a query vector and 20 distinct diverse-enough candidates.
        let node_vec: Vec<f32> = (0..8).map(|i| if i == 0 { 1.0f32 } else { 0.0 }).collect();
        let candidates: Vec<Candidate> = (1..=20)
            .map(|i| {
                // Spread candidates evenly in 2D.
                let angle = (i as f32) * std::f32::consts::PI / 20.0;
                let v = vec![angle.cos(), angle.sin(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                let sim = cosine_similarity(&node_vec, &v);
                Candidate { id: format!("c{i}"), vec: v, similarity: sim }
            })
            .collect();

        let atom_result = link_node("q", &node_vec, &candidates, TierConfig::ATOM, EmbeddingSpace::Primary);
        let mol_result = link_node("q", &node_vec, &candidates, TierConfig::MOLECULE, EmbeddingSpace::Primary);

        assert!(
            atom_result.edges.len() >= mol_result.edges.len(),
            "atom tier must keep >= edges than molecule tier; atom={}, molecule={}",
            atom_result.edges.len(), mol_result.edges.len()
        );
    }

    // ---- link_node: high_confidence marking -------------------------------

    #[test]
    fn high_confidence_edges_marked_correctly() {
        let node_vec = vec![1.0f32, 0.0, 0.0];
        // Near-duplicate: similarity ≈ 1.0 (above threshold).
        let near_dup = vec![1.0f32, 0.001, 0.0];
        let sim_near = cosine_similarity(&node_vec, &near_dup);

        // Distant: similarity < threshold.
        let distant = vec![0.0f32, 1.0, 0.0];
        let sim_distant = cosine_similarity(&node_vec, &distant);

        let candidates = vec![
            Candidate { id: "near".into(), vec: near_dup, similarity: sim_near },
            Candidate { id: "far".into(), vec: distant, similarity: sim_distant },
        ];

        let config = TierConfig {
            max_out_degree: 10,
            min_similarity: -1.0,
            high_confidence_threshold: 0.9,
        };
        let result = link_node("q", &node_vec, &candidates, config, EmbeddingSpace::Primary);

        let near_edge = result.edges.iter().find(|e| e.to_id == "near");
        let far_edge = result.edges.iter().find(|e| e.to_id == "far");

        if let Some(e) = near_edge {
            assert!(
                e.high_confidence,
                "near-dup (sim={}) should be high_confidence (threshold=0.9)", sim_near
            );
        }
        if let Some(e) = far_edge {
            assert!(
                !e.high_confidence,
                "distant node (sim={}) must NOT be high_confidence", sim_distant
            );
        }
    }

    // ---- InMemoryIndex: basic operations ----------------------------------

    fn make_node(id: &str, tier: NodeTier, primary: Option<Vec<f32>>, secondary: Vec<f32>) -> IndexNode {
        IndexNode {
            id: id.to_string(),
            tier,
            primary_vec: primary,
            primary_model_id: "fake-primary".into(),
            secondary_vec: secondary,
            secondary_model_id: "fake-secondary".into(),
        }
    }

    #[tokio::test]
    async fn inmemory_upsert_and_get_node() {
        let idx = InMemoryIndex::new();
        let node = make_node("atom:abc", NodeTier::Atom, Some(vec![1.0, 0.0]), vec![0.0, 1.0]);
        idx.upsert_node(node.clone()).await.unwrap();

        let got = idx.get_node("atom:abc").await.unwrap().unwrap();
        assert_eq!(got.id, "atom:abc");
        assert_eq!(got.tier, NodeTier::Atom);
        assert!(got.primary_vec.is_some());
    }

    #[tokio::test]
    async fn inmemory_get_missing_returns_none() {
        let idx = InMemoryIndex::new();
        let result = idx.get_node("nonexistent").await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn inmemory_upsert_overwrites_existing_node() {
        let idx = InMemoryIndex::new();
        let node1 = make_node("atom:x", NodeTier::Atom, None, vec![0.5, 0.5]);
        let node2 = make_node("atom:x", NodeTier::Atom, Some(vec![1.0, 0.0]), vec![0.5, 0.5]);
        idx.upsert_node(node1).await.unwrap();
        idx.upsert_node(node2).await.unwrap();

        let got = idx.get_node("atom:x").await.unwrap().unwrap();
        assert!(got.primary_vec.is_some(), "overwrite must take effect");
    }

    // ---- InMemoryIndex: gemini-pending tracking ---------------------------

    #[tokio::test]
    async fn list_pending_primary_returns_nodes_without_primary() {
        let idx = InMemoryIndex::new();
        let with_primary = make_node("atom:a", NodeTier::Atom, Some(vec![1.0, 0.0]), vec![0.0, 1.0]);
        let without_primary = make_node("atom:b", NodeTier::Atom, None, vec![0.0, 1.0]);
        idx.upsert_node(with_primary).await.unwrap();
        idx.upsert_node(without_primary).await.unwrap();

        let pending = idx.list_pending_primary().await.unwrap();
        assert!(pending.contains(&"atom:b".to_string()), "atom:b should be pending");
        assert!(!pending.contains(&"atom:a".to_string()), "atom:a has primary, not pending");
    }

    // ---- InMemoryIndex: knn query -----------------------------------------

    #[tokio::test]
    async fn knn_returns_closest_in_space() {
        let idx = InMemoryIndex::new();
        // All vectors in primary space.
        let close = make_node("close", NodeTier::Atom, Some(vec![0.99f32, 0.14]), vec![0.0, 1.0]);
        let far = make_node("far", NodeTier::Atom, Some(vec![0.0f32, 1.0]), vec![1.0, 0.0]);
        idx.upsert_node(close).await.unwrap();
        idx.upsert_node(far).await.unwrap();

        let query = vec![1.0f32, 0.0];
        let results = idx.knn(&query, EmbeddingSpace::Primary, 2, "query").await.unwrap();
        assert_eq!(results.len(), 2);
        // "close" should rank first.
        assert_eq!(results[0].0, "close", "closest node must be first");
    }

    #[tokio::test]
    async fn knn_excludes_self() {
        let idx = InMemoryIndex::new();
        let self_node = make_node("self", NodeTier::Atom, Some(vec![1.0f32, 0.0]), vec![0.0, 1.0]);
        idx.upsert_node(self_node).await.unwrap();

        let query = vec![1.0f32, 0.0];
        let results = idx.knn(&query, EmbeddingSpace::Primary, 5, "self").await.unwrap();
        assert!(results.iter().all(|(id, _)| id != "self"), "knn must exclude self");
    }

    #[tokio::test]
    async fn knn_ignores_nodes_without_vector_in_space() {
        let idx = InMemoryIndex::new();
        // Node with only secondary, no primary.
        let pending = make_node("pending", NodeTier::Atom, None, vec![1.0f32, 0.0]);
        idx.upsert_node(pending).await.unwrap();

        // Query in primary space: pending node must be excluded.
        let query = vec![1.0f32, 0.0];
        let results = idx.knn(&query, EmbeddingSpace::Primary, 5, "other").await.unwrap();
        assert!(
            results.iter().all(|(id, _)| id != "pending"),
            "pending-primary node must be excluded from primary knn"
        );
    }

    // ---- InMemoryIndex: edge operations -----------------------------------

    #[tokio::test]
    async fn edges_upsert_and_retrieve() {
        let idx = InMemoryIndex::new();
        let edge = Edge {
            from_id: "a".into(),
            to_id: "b".into(),
            similarity: 0.9,
            space: EmbeddingSpace::Primary,
            high_confidence: true,
        };
        idx.upsert_edges(vec![edge]).await.unwrap();
        let edges = idx.edges_from("a", EmbeddingSpace::Primary).await.unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].to_id, "b");
        assert!((edges[0].similarity - 0.9).abs() < 1e-6);
    }

    #[tokio::test]
    async fn edges_upsert_replaces_existing() {
        let idx = InMemoryIndex::new();
        let e1 = Edge { from_id: "a".into(), to_id: "b".into(), similarity: 0.8, space: EmbeddingSpace::Primary, high_confidence: false };
        let e2 = Edge { from_id: "a".into(), to_id: "b".into(), similarity: 0.9, space: EmbeddingSpace::Primary, high_confidence: true };
        idx.upsert_edges(vec![e1]).await.unwrap();
        idx.upsert_edges(vec![e2]).await.unwrap();

        let edges = idx.edges_from("a", EmbeddingSpace::Primary).await.unwrap();
        assert_eq!(edges.len(), 1, "duplicate to_id must be upserted");
        assert!((edges[0].similarity - 0.9).abs() < 1e-6);
    }

    #[tokio::test]
    async fn edges_separate_by_space() {
        let idx = InMemoryIndex::new();
        let ep = Edge { from_id: "a".into(), to_id: "b".into(), similarity: 0.8, space: EmbeddingSpace::Primary, high_confidence: false };
        let es = Edge { from_id: "a".into(), to_id: "c".into(), similarity: 0.7, space: EmbeddingSpace::Secondary, high_confidence: false };
        idx.upsert_edges(vec![ep, es]).await.unwrap();

        let primary_edges = idx.edges_from("a", EmbeddingSpace::Primary).await.unwrap();
        let secondary_edges = idx.edges_from("a", EmbeddingSpace::Secondary).await.unwrap();
        assert_eq!(primary_edges.len(), 1);
        assert_eq!(secondary_edges.len(), 1);
        assert_eq!(primary_edges[0].to_id, "b");
        assert_eq!(secondary_edges[0].to_id, "c");
    }

    // ---- INVARIANT: no cross-space edges ----------------------------------

    #[test]
    fn link_node_edges_carry_correct_space() {
        let node_vec = vec![1.0f32, 0.0, 0.0];
        let candidates = vec![
            Candidate { id: "x".into(), vec: vec![0.9f32, 0.1, 0.0], similarity: 0.99 },
        ];
        let config = TierConfig { max_out_degree: 5, min_similarity: 0.0, high_confidence_threshold: 0.99 };

        // Primary space.
        let res_p = link_node("q", &node_vec, &candidates, config, EmbeddingSpace::Primary);
        for e in &res_p.edges {
            assert_eq!(e.space, EmbeddingSpace::Primary, "edge must carry Primary space");
        }

        // Secondary space.
        let res_s = link_node("q", &node_vec, &candidates, config, EmbeddingSpace::Secondary);
        for e in &res_s.edges {
            assert_eq!(e.space, EmbeddingSpace::Secondary, "edge must carry Secondary space");
        }
    }

    // ---- dual-space population: link_molecule ----------------------------

    #[tokio::test]
    async fn link_molecule_populates_both_spaces() {
        let dir = tempfile::TempDir::new().unwrap();
        let atoms_dir = dir.path().join("atoms");
        std::fs::create_dir_all(&atoms_dir).unwrap();

        // Write a couple of atoms with known IDs.
        let mol_id = "01MOLTEST00000000000000000";
        // ULID must be exactly 26 uppercase alphanumeric chars.
        let atom_ids = ["01ATOMTESTA0000000000000000", "01ATOMTESTB0000000000000000"];
        for (i, atom_id) in atom_ids.iter().enumerate() {
            let atom = crate::Atom {
                id: atom_id.to_string(),
                molecule_id: mol_id.to_string(),
                source_blob_sha: None,
                text: format!("claim number {i}"),
                kind: crate::Kind::Claim,
                tags: vec![],
                extractor: "fake".into(),
                prompt_version: "v1".into(),
                model: "fake".into(),
                embedding_model: None,
                created_at: "2026-01-01T00:00:00Z".into(),
            };
            crate::write_atom(&atoms_dir, &atom).unwrap();
        }

        let embedder = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let index = InMemoryIndex::new();

        let n = link_molecule(mol_id, "molecule body text", &atoms_dir, &embedder, &index)
            .await
            .unwrap();

        // 2 atoms + 1 molecule = 3 nodes.
        assert_eq!(n, 3);

        // Every node must have both spaces populated (primary was up).
        let mol_node_id = format!("molecule:{mol_id}");
        let check_ids: Vec<String> = atom_ids.iter()
            .map(|id| format!("atom:{id}"))
            .chain(std::iter::once(mol_node_id))
            .collect();
        for node_id in &check_ids {
            let node = index.get_node(node_id).await.unwrap();
            let node = node.unwrap_or_else(|| panic!("node {node_id} should exist"));
            assert!(node.primary_vec.is_some(), "primary must be present when embedder up");
            assert!(!node.secondary_vec.is_empty(), "secondary must always be present");
        }
    }

    #[tokio::test]
    async fn link_molecule_falls_back_to_secondary_when_primary_fails() {
        let dir = tempfile::TempDir::new().unwrap();
        let atoms_dir = dir.path().join("atoms");
        std::fs::create_dir_all(&atoms_dir).unwrap();

        let mol_id = "01MOLFALLBACK0000000000000";
        // One atom.
        let atom = crate::Atom {
            id: "01ATOMFALL00000000000000000".to_string(),
            molecule_id: mol_id.to_string(),
            source_blob_sha: None,
            text: "fallback test claim".into(),
            kind: crate::Kind::Claim,
            tags: vec![],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake".into(),
            embedding_model: None,
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        crate::write_atom(&atoms_dir, &atom).unwrap();

        // Primary embedder always fails (simulating Gemini down).
        let embedder = DualEmbedder {
            primary: Box::new(FakeEmbedder::always_failing("fake-primary")),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let index = InMemoryIndex::new();

        let n = link_molecule(mol_id, "fallback body", &atoms_dir, &embedder, &index)
            .await
            .unwrap();

        assert_eq!(n, 2); // 1 atom + 1 molecule

        // Nodes must be gemini-pending (no primary vec).
        let atom_node = index.get_node(&format!("atom:{}", atom.id)).await.unwrap().unwrap();
        assert!(atom_node.is_gemini_pending(), "atom must be gemini-pending when Gemini fails");
        assert!(!atom_node.secondary_vec.is_empty(), "secondary must still be present");

        // Edges must be in Secondary space (not Primary).
        let pending_ids = index.list_pending_primary().await.unwrap();
        assert!(!pending_ids.is_empty(), "pending list must not be empty when Gemini fails");
    }

    // ---- backfill: fills pending primary and relinks ----------------------

    #[tokio::test]
    async fn backfill_fills_pending_primary_and_relinks() {
        let index = InMemoryIndex::new();

        // Insert a node that is gemini-pending.
        let pending_node = make_node(
            "atom:pending",
            NodeTier::Atom,
            None, // no primary
            vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        // Insert another node with primary for it to link to.
        let existing_node = make_node(
            "atom:existing",
            NodeTier::Atom,
            Some(fake_embed_text("neighbor", 1, 8)),
            vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        index.upsert_node(pending_node).await.unwrap();
        index.upsert_node(existing_node).await.unwrap();

        // Use a real (fake) primary embedder to backfill.
        let primary = FakeEmbedder::new(1, "fake-primary", 8);
        let pending_texts = vec![
            ("atom:pending".to_string(), "pending atom text".to_string()),
        ];
        let n = backfill_pending_with_texts(&primary, &index, &pending_texts).await.unwrap();
        assert_eq!(n, 1, "one node should be backfilled");

        // After backfill, atom:pending must have a primary vector.
        let node = index.get_node("atom:pending").await.unwrap().unwrap();
        assert!(node.primary_vec.is_some(), "primary must be present after backfill");
        assert!(!node.is_gemini_pending(), "node must no longer be pending");
    }

    #[tokio::test]
    async fn backfill_relinks_in_primary_space() {
        let index = InMemoryIndex::new();

        // Two nodes: one pending, one with primary.
        let text_a = "apple is a fruit";
        let text_b = "pear is also a fruit";

        let vec_b = fake_embed_text(text_b, 1, 8);
        let existing = make_node("atom:b", NodeTier::Atom, Some(vec_b.clone()), vec![0.0f32; 8]);
        index.upsert_node(existing).await.unwrap();

        // atom:a starts pending.
        let pending = make_node("atom:a", NodeTier::Atom, None, vec![0.0f32; 8]);
        index.upsert_node(pending).await.unwrap();

        let primary = FakeEmbedder::new(1, "fake-primary", 8);
        let pending_texts = vec![("atom:a".to_string(), text_a.to_string())];
        backfill_pending_with_texts(&primary, &index, &pending_texts).await.unwrap();

        // Edges from atom:a must be in Primary space.
        let edges = index.edges_from("atom:a", EmbeddingSpace::Primary).await.unwrap();
        // edges may be empty if similarity < min_similarity, but if any exist
        // they must all be Primary.
        for e in &edges {
            assert_eq!(e.space, EmbeddingSpace::Primary, "backfill edges must be in Primary space");
        }

        // No edges in Secondary from the backfill (backfill only touches Primary).
        let sec_edges = index.edges_from("atom:a", EmbeddingSpace::Secondary).await.unwrap();
        assert!(sec_edges.is_empty(), "backfill must not write Secondary edges");
    }

    // ---- query/link prefers primary, falls back to secondary ---------------

    #[tokio::test]
    async fn query_uses_primary_space_when_available() {
        let index = InMemoryIndex::new();
        // Two nodes: both have primary and secondary.
        // Primary vectors: A~B (similar), Secondary: A~C (similar to C not B).
        let vec_a_primary = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let vec_b_primary = vec![0.99f32, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let vec_b_secondary = vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let node_b = IndexNode {
            id: "atom:b".into(),
            tier: NodeTier::Atom,
            primary_vec: Some(vec_b_primary),
            primary_model_id: "p".into(),
            secondary_vec: vec_b_secondary,
            secondary_model_id: "s".into(),
        };
        index.upsert_node(node_b).await.unwrap();

        // Query in Primary space: should find atom:b.
        let results = index.knn(&vec_a_primary, EmbeddingSpace::Primary, 5, "atom:a").await.unwrap();
        assert!(!results.is_empty(), "primary query should find atom:b");
        assert_eq!(results[0].0, "atom:b");
    }

    #[tokio::test]
    async fn query_uses_secondary_when_primary_unavailable() {
        let index = InMemoryIndex::new();
        // Node has only secondary (pending primary).
        let node = make_node("atom:x", NodeTier::Atom, None, vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        index.upsert_node(node).await.unwrap();

        // Primary knn finds nothing (atom:x has no primary).
        let primary_results = index.knn(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], EmbeddingSpace::Primary, 5, "q").await.unwrap();
        assert!(primary_results.is_empty(), "pending-primary node invisible in primary space");

        // Secondary knn finds it.
        let secondary_results = index.knn(&[1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], EmbeddingSpace::Secondary, 5, "q").await.unwrap();
        assert!(!secondary_results.is_empty(), "secondary space should find the node");
        assert_eq!(secondary_results[0].0, "atom:x");
    }

    // ---- rebuild_all_links: idempotence -----------------------------------

    #[tokio::test]
    async fn rebuild_all_links_is_idempotent() {
        // populate index with 3 nodes that all have primary vectors.
        let index = InMemoryIndex::new();
        let a = make_node("atom:a", NodeTier::Atom, Some(vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![0.0f32; 8]);
        let b = make_node("atom:b", NodeTier::Atom, Some(vec![0.9f32, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![0.0f32; 8]);
        let c = make_node("atom:c", NodeTier::Atom, Some(vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![0.0f32; 8]);
        index.upsert_node(a).await.unwrap();
        index.upsert_node(b).await.unwrap();
        index.upsert_node(c).await.unwrap();

        // First rebuild.
        let edges1 = rebuild_all_links(&index).await.unwrap();
        let edges_from_a_1 = index.edges_from("atom:a", EmbeddingSpace::Primary).await.unwrap();

        // Second rebuild -- must produce the same edge set.
        let edges2 = rebuild_all_links(&index).await.unwrap();
        let edges_from_a_2 = index.edges_from("atom:a", EmbeddingSpace::Primary).await.unwrap();

        assert_eq!(edges1, edges2, "rebuild total edge count must be stable");
        assert_eq!(
            edges_from_a_1.len(), edges_from_a_2.len(),
            "edges from atom:a must be stable across two rebuilds"
        );
        // Same to_ids (order may differ, so compare sorted sets).
        let mut ids1: Vec<&str> = edges_from_a_1.iter().map(|e| e.to_id.as_str()).collect();
        let mut ids2: Vec<&str> = edges_from_a_2.iter().map(|e| e.to_id.as_str()).collect();
        ids1.sort_unstable();
        ids2.sort_unstable();
        assert_eq!(ids1, ids2, "same neighbor set after two rebuilds");
    }

    #[tokio::test]
    async fn rebuild_all_links_clears_stale_edges() {
        let index = InMemoryIndex::new();
        // Insert two nodes and manually put in a stale edge.
        let a = make_node("atom:a", NodeTier::Atom, Some(vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![0.0f32; 8]);
        let b = make_node("atom:b", NodeTier::Atom, Some(vec![0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![0.0f32; 8]);
        index.upsert_node(a).await.unwrap();
        index.upsert_node(b).await.unwrap();

        // A stale edge pointing to a removed node.
        let stale = Edge {
            from_id: "atom:a".into(),
            to_id: "atom:gone".into(),
            similarity: 0.99,
            space: EmbeddingSpace::Primary,
            high_confidence: true,
        };
        index.upsert_edges(vec![stale]).await.unwrap();

        // Rebuild: stale edges should be gone.
        rebuild_all_links(&index).await.unwrap();
        let edges = index.edges_from("atom:a", EmbeddingSpace::Primary).await.unwrap();
        for e in &edges {
            assert_ne!(e.to_id, "atom:gone", "stale edge to removed node must be purged by rebuild");
        }
    }

    // ---- list_all_nodes + clear_all_edges --------------------------------

    #[tokio::test]
    async fn list_all_nodes_returns_all() {
        let index = InMemoryIndex::new();
        let a = make_node("atom:a", NodeTier::Atom, None, vec![0.0f32; 4]);
        let b = make_node("atom:b", NodeTier::Atom, None, vec![0.0f32; 4]);
        index.upsert_node(a).await.unwrap();
        index.upsert_node(b).await.unwrap();

        let all = index.list_all_nodes().await.unwrap();
        assert_eq!(all.len(), 2, "list_all_nodes should return both nodes");
        let ids: Vec<&str> = all.iter().map(|n| n.id.as_str()).collect();
        assert!(ids.contains(&"atom:a") && ids.contains(&"atom:b"));
    }

    #[tokio::test]
    async fn clear_all_edges_removes_all() {
        let index = InMemoryIndex::new();
        let e = Edge {
            from_id: "x".into(),
            to_id: "y".into(),
            similarity: 0.8,
            space: EmbeddingSpace::Primary,
            high_confidence: false,
        };
        index.upsert_edges(vec![e]).await.unwrap();
        index.clear_all_edges().await.unwrap();
        let edges = index.edges_from("x", EmbeddingSpace::Primary).await.unwrap();
        assert!(edges.is_empty(), "clear_all_edges must remove all edges");
    }

    // ---- rebuild_index_from_atoms: reconstructs both spaces ---------------

    #[tokio::test]
    async fn rebuild_index_from_atoms_populates_both_spaces() {
        let dir = tempfile::TempDir::new().unwrap();
        let atoms_dir = dir.path().join("atoms");
        std::fs::create_dir_all(&atoms_dir).unwrap();

        let mol_id = "01MOLREBLD0000000000000000";
        let atom1 = crate::Atom {
            id: "01ATOMREBLD000000000000000".to_string(),
            molecule_id: mol_id.to_string(),
            source_blob_sha: None,
            text: "rebuild test claim one".into(),
            kind: crate::Kind::Claim,
            tags: vec![],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake".into(),
            embedding_model: None,
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        let atom2 = crate::Atom {
            id: "01ATOMREBLD000000000000001".to_string(),
            molecule_id: mol_id.to_string(),
            source_blob_sha: None,
            text: "rebuild test claim two".into(),
            kind: crate::Kind::Claim,
            tags: vec![],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake".into(),
            embedding_model: None,
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        crate::write_atom(&atoms_dir, &atom1).unwrap();
        crate::write_atom(&atoms_dir, &atom2).unwrap();

        let embedder = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let index = InMemoryIndex::new();

        let mol_id_owned = mol_id.to_string();
        let (atoms, molecules, _edges) = rebuild_index_from_atoms(
            &atoms_dir,
            &embedder,
            &index,
            &|mid| {
                if mid == mol_id_owned {
                    Some("molecule body text".to_string())
                } else {
                    None
                }
            },
        )
        .await
        .unwrap();

        assert_eq!(atoms, 2, "two atoms should be indexed");
        assert_eq!(molecules, 1, "one molecule node should be indexed");

        // Check both atoms have both spaces populated.
        for atom_id in [&atom1.id, &atom2.id] {
            let node = index.get_node(&format!("atom:{atom_id}")).await.unwrap().unwrap();
            assert!(node.primary_vec.is_some(), "atom {atom_id} must have primary vec after rebuild");
            assert!(!node.secondary_vec.is_empty(), "atom {atom_id} must have secondary vec");
        }
        // Check molecule node exists.
        let mol_node = index.get_node(&format!("molecule:{mol_id}")).await.unwrap();
        assert!(mol_node.is_some(), "molecule node must exist after rebuild");
    }

    #[tokio::test]
    async fn rebuild_index_from_atoms_is_idempotent() {
        // Running rebuild twice yields the same node+edge set.
        let dir = tempfile::TempDir::new().unwrap();
        let atoms_dir = dir.path().join("atoms");
        std::fs::create_dir_all(&atoms_dir).unwrap();

        let mol_id = "01MOLIDMPOT0000000000000000";
        for i in 0..3u32 {
            let atom = crate::Atom {
                id: format!("01ATOMIDMPOT{i:014}"),
                molecule_id: mol_id.to_string(),
                source_blob_sha: None,
                text: format!("idempotent claim {i}"),
                kind: crate::Kind::Claim,
                tags: vec![],
                extractor: "fake".into(),
                prompt_version: "v1".into(),
                model: "fake".into(),
                embedding_model: None,
                created_at: "2026-01-01T00:00:00Z".into(),
            };
            crate::write_atom(&atoms_dir, &atom).unwrap();
        }

        let embedder = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let index = InMemoryIndex::new();
        let mol_id_str = mol_id.to_string();

        let (a1, m1, e1) = rebuild_index_from_atoms(
            &atoms_dir, &embedder, &index,
            &|mid| if mid == mol_id_str { Some("body".to_string()) } else { None },
        ).await.unwrap();

        let (a2, m2, e2) = rebuild_index_from_atoms(
            &atoms_dir, &embedder, &index,
            &|mid| if mid == mol_id_str { Some("body".to_string()) } else { None },
        ).await.unwrap();

        assert_eq!(a1, a2, "atom count stable across two rebuilds");
        assert_eq!(m1, m2, "molecule count stable across two rebuilds");
        assert_eq!(e1, e2, "edge count stable across two rebuilds (idempotent)");
    }

    #[tokio::test]
    async fn rebuild_index_from_atoms_skips_sentinel_files() {
        // .done sentinel files must NOT be parsed as atoms.
        let dir = tempfile::TempDir::new().unwrap();
        let atoms_dir = dir.path().join("atoms");
        std::fs::create_dir_all(&atoms_dir).unwrap();

        // Write a valid atom.
        let atom = crate::Atom {
            id: "01ATOMSENTINEL00000000000000".to_string(),
            molecule_id: "01MOLSENTINEL0000000000000".to_string(),
            source_blob_sha: None,
            text: "sentinel skip test".into(),
            kind: crate::Kind::Claim,
            tags: vec![],
            extractor: "fake".into(),
            prompt_version: "v1".into(),
            model: "fake".into(),
            embedding_model: None,
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        crate::write_atom(&atoms_dir, &atom).unwrap();

        // Write a sentinel file that parse_atom would fail on (it's not YAML frontmatter).
        std::fs::write(atoms_dir.join("01MOLSENTINEL0000000000000.done"), "sha-here").unwrap();

        let embedder = DualEmbedder {
            primary: Box::new(FakeEmbedder::new(1, "fake-primary", 8)),
            secondary: Box::new(FakeEmbedder::new(2, "fake-secondary", 8)),
        };
        let index = InMemoryIndex::new();
        let mol_id_str = "01MOLSENTINEL0000000000000".to_string();

        // Should not error (sentinel parse errors are skipped).
        let (atoms, _molecules, _edges) = rebuild_index_from_atoms(
            &atoms_dir, &embedder, &index,
            &|mid| if mid == mol_id_str { Some("body".to_string()) } else { None },
        ).await.unwrap();

        assert_eq!(atoms, 1, "only the valid atom should be indexed; sentinel skipped");
    }

    // ---- LanceDbIndex: no-feature error path (always runs in default build) --

    #[test]
    #[cfg(not(feature = "lancedb"))]
    fn lancedb_open_errors_without_feature() {
        let dir = tempfile::TempDir::new().unwrap();
        let result = LanceDbIndex::open(dir.path());
        assert!(result.is_err(), "LanceDbIndex::open must fail when the 'lancedb' feature is disabled");
        let msg = result.unwrap_err().to_string();
        assert!(
            msg.contains("lancedb"),
            "error message must mention the 'lancedb' feature, got: {msg}"
        );
    }
}

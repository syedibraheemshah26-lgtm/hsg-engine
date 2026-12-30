//! HTTP + WebSocket server for HSG-Engine (Milestone 4).
//!
//! A single axum router serves:
//!   * an embedded dark-mode dashboard (`assets/index.html`) at `/`,
//!   * REST endpoints under `/api/*` for status, training, reasoning,
//!     consolidation, dreaming, analogies, pruning and persistence,
//!   * a `/ws` WebSocket that streams graph statistics as JSON frames.
//!
//! The server is generic over the hypervector word count so the CLI's
//! `--bits` flag selects the same engine width the rest of the code uses.

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::analogy::{solve_analogy, AnalogyIndex};
use crate::discourse::{extract_discourse, generate as generate_discourse};
use crate::dream::DreamConfig;
use crate::graph::EdgeType;
use crate::ingest::{ingest_text, IngestConfig};
use crate::memory::MemoryMonitor;
use crate::persist::{load_hsg, save_hsg};
use crate::reason::{Engine, ThinkConfig};
use std::path::PathBuf;

#[derive(RustEmbed)]
#[folder = "assets/"]
struct Assets;

/// A background job (training or crawling) that can be paused / resumed / stopped.
pub struct Job {
    pub id: u64,
    pub kind: &'static str,
    pub label: parking_lot::Mutex<String>,
    pub ctl: Arc<crate::job::Control>,
    pub started: std::time::Instant,
    /// "running" | "paused" | "stopping" | "done" | "error"
    pub phase: parking_lot::Mutex<String>,
    pub message: parking_lot::Mutex<String>,
    pub result: parking_lot::Mutex<Option<serde_json::Value>>,
}

impl Job {
    pub fn new(kind: &'static str, label: impl Into<String>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            kind,
            label: parking_lot::Mutex::new(label.into()),
            ctl: Arc::new(crate::job::Control::new(0)),
            started: std::time::Instant::now(),
            phase: parking_lot::Mutex::new("running".into()),
            message: parking_lot::Mutex::new(String::new()),
            result: parking_lot::Mutex::new(None),
        }
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let (done, total) = self.ctl.progress();
        let phase = self.phase.lock().clone();
        serde_json::json!({
            "id": self.id,
            "kind": self.kind,
            "label": self.label.lock().clone(),
            "phase": phase,
            "progress": { "done": done, "total": total },
            "elapsed_ms": self.started.elapsed().as_millis(),
            "message": self.message.lock().clone(),
            "result": *self.result.lock(),
        })
    }
}

/// Shared server state. `Engine` is internally synchronized (DashMap + atomics),
/// so a single `Arc` can be shared across axum tasks. The `RwLock` around the
/// `Arc` lets `/api/load` swap in a freshly loaded graph atomically.
pub struct AppState<const WORDS: usize> {
    engine: parking_lot::RwLock<Arc<Engine<WORDS>>>,
    pub monitor: MemoryMonitor,
    pub label: parking_lot::Mutex<String>,
    pub requests: AtomicU64,
    pub started_at: std::time::Instant,
    /// Directory holding named `.hsg` models.
    pub models_dir: PathBuf,
    /// Name of the currently open model (file stem).
    pub model: parking_lot::Mutex<String>,
    /// The single active background job, if any.
    pub job: parking_lot::Mutex<Option<Arc<Job>>>,
    /// Autosave the open model to `models_dir` when a job finishes.
    pub autosave: std::sync::atomic::AtomicBool,
    /// Cached cognitive counters (`verified_triples`, `syntax_frames`,
    /// `analogy_patterns`) keyed by graph size and refreshed asynchronously at
    /// most once per `COGNITIVE_CACHE_TTL`. Polls (WS every 750 ms,
    /// `/api/status` every 3 s) read this atomically in O(1) and never scan the
    /// graph; a refresh runs on a blocking thread guarded by `cognitive_in_flight`.
    cognitive_cache: parking_lot::Mutex<Option<(CognitiveSignature, std::time::Instant, CognitiveCounters)>>,
    /// Latest counter values as packed atomics, so the hot poll paths
    /// (`/api/status`, `/ws`) read them without taking any lock.
    cog_verified: AtomicU64,
    cog_frames: AtomicU64,
    cog_patterns: AtomicU64,
    /// Single-flight guard: true while one background refresh is computing, so
    /// concurrent polls never spawn more than one telemetry scan.
    cognitive_in_flight: std::sync::atomic::AtomicBool,
}

/// Cooldown between asynchronous telemetry refreshes. A poll that arrives
/// while the last snapshot is younger than this returns the cached value, so
/// telemetry scans at most once per cooldown (and never blocks a poll).
const COGNITIVE_REFRESH_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(15);

/// Cheap signature of graph size used to invalidate the cognitive cache when
/// the graph grows or is swapped for another model.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CognitiveSignature {
    nodes: usize,
    edges: usize,
}

#[derive(Clone, Copy, Default)]
struct CognitiveCounters {
    verified_triples: usize,
    syntax_frames: usize,
    analogy_patterns: usize,
}

/// Compute the three cognitive counters from the graph. Raw integer scans only.
/// A single triple scan is shared by the verified-triple count and the analogy
/// index (which is built from the same triples) so the graph is walked once.
fn compute_cognitive_counters<const WORDS: usize>(
    g: &crate::graph::SparseGraph<WORDS>,
) -> CognitiveCounters {
    // One bridge discovery and one triple scan feed all three counters.
    let bridges = crate::analogy::discover_relational_bridges(g);
    let triples = crate::analogy::extract_triples_with_bridges(g, &bridges, usize::MAX);
    let verified_triples = triples
        .iter()
        .filter(|t| {
            match (
                g.token_map.get(t.subject.as_str()).map(|v| *v.value()),
                g.token_map.get(t.object.as_str()).map(|v| *v.value()),
            ) {
                (Some(s_id), Some(o_id)) => g.state_fact_is_current(s_id, o_id, &t.relation),
                _ => true,
            }
        })
        .count();
    let syntax_frames = crate::discourse::extract_discourse_with_bridges(g, &bridges, &triples)
        .frames
        .len();
    let analogy_patterns = AnalogyIndex::<WORDS>::from_triples(&triples, usize::MAX).len();
    CognitiveCounters {
        verified_triples,
        syntax_frames,
        analogy_patterns,
    }
}

impl<const WORDS: usize> AppState<WORDS> {
    pub fn new(engine: Engine<WORDS>, ceiling_bytes: u64, label: impl Into<String>) -> Self {
        Self {
            engine: parking_lot::RwLock::new(Arc::new(engine)),
            monitor: MemoryMonitor::new(ceiling_bytes),
            label: parking_lot::Mutex::new(label.into()),
            requests: AtomicU64::new(0),
            started_at: std::time::Instant::now(),
            models_dir: PathBuf::from("models"),
            model: parking_lot::Mutex::new("default".into()),
            job: parking_lot::Mutex::new(None),
            autosave: std::sync::atomic::AtomicBool::new(true),
            cognitive_cache: parking_lot::Mutex::new(None),
            cog_verified: AtomicU64::new(0),
            cog_frames: AtomicU64::new(0),
            cog_patterns: AtomicU64::new(0),
            cognitive_in_flight: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Latest cached cognitive counters (`verified_triples`, `syntax_frames`,
    /// `analogy_patterns`), read in O(1) from atomics. Never scans the graph.
    ///
    /// If the cache is stale (graph changed and the last compute is older than
    /// the cooldown), a single background refresh is scheduled via
    /// `spawn_blocking`, guarded by an `AtomicBool` single-flight flag so at
    /// most one thread ever recomputes telemetry. This method must be called
    /// from within a Tokio runtime (the poll handlers and WS loop are).
    fn cognitive_counters(self: &Arc<Self>) -> CognitiveCounters {
        self.maybe_spawn_cognitive_refresh();
        CognitiveCounters {
            verified_triples: self.cog_verified.load(Ordering::Relaxed) as usize,
            syntax_frames: self.cog_frames.load(Ordering::Relaxed) as usize,
            analogy_patterns: self.cog_patterns.load(Ordering::Relaxed) as usize,
        }
    }

    /// Schedule a background telemetry refresh if the cached snapshot is stale
    /// and no refresh is already running. Cheap and non-blocking: returns
    /// immediately in all cases.
    fn maybe_spawn_cognitive_refresh(self: &Arc<Self>) {
        // While a train/crawl job is writing to the graph, skip telemetry
        // refreshes: a full-graph scan would contend for shard locks with
        // ingest and only slow the job down. The job invalidates the cache on
        // completion so the next poll recomputes.
        if job_active(self) {
            return;
        }
        // While a train/crawl job is writing to the graph, skip telemetry
        // refreshes: a full-graph scan would contend for shard locks with
        // ingest and, being far more expensive than the incremental ingest
        // work, only slows the job down. The job invalidates the cache on
        // completion so the next poll recomputes.
        if job_active(self) {
            return;
        }
        let engine = self.engine();
        let sig = CognitiveSignature {
            nodes: engine.graph.node_count(),
            edges: engine.graph.edge_count(),
        };
        let due = {
            let guard = self.cognitive_cache.lock();
            match guard.as_ref() {
                // Unchanged graph: counters cannot change, serve cached forever.
                Some((cached_sig, _, _)) if *cached_sig == sig => false,
                // Still inside the cooldown: serve stale, do not recompute.
                Some((_, computed_at, _)) if computed_at.elapsed() < COGNITIVE_REFRESH_COOLDOWN => {
                    false
                }
                _ => true,
            }
        };
        if !due {
            return;
        }
        // Single-flight: only one background compute may run at a time.
        if self
            .cognitive_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        // `cognitive_counters` is only called from Tokio handlers/loops, so a
        // runtime is current here. If not (e.g. a plain unit test), skip the
        // spawn and release the flag so the next poll retries.
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.cognitive_in_flight.store(false, Ordering::Release);
            return;
        };
        let state = Arc::clone(self);
        handle.spawn_blocking(move || {
            let engine = state.engine();
            let sig = CognitiveSignature {
                nodes: engine.graph.node_count(),
                edges: engine.graph.edge_count(),
            };
            let counters = compute_cognitive_counters(&engine.graph);
            // Build the synthesis index on the same blocking thread so the
            // first `/api/think` synthesises without paying the graph walk.
            // Single-flight + signature-keyed, so this runs once per graph
            // state, never on the async runtime and never on a poll.
            engine.prewarm_cognitive();
            state.cog_verified.store(counters.verified_triples as u64, Ordering::Relaxed);
            state.cog_frames.store(counters.syntax_frames as u64, Ordering::Relaxed);
            state.cog_patterns.store(counters.analogy_patterns as u64, Ordering::Relaxed);
            *state.cognitive_cache.lock() =
                Some((sig, std::time::Instant::now(), counters));
            state.cognitive_in_flight.store(false, Ordering::Release);
        });
    }

    pub fn with_models_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.models_dir = dir.into();
        self
    }

    pub fn with_model(mut self, name: impl Into<String>) -> Self {
        *self.model.get_mut() = name.into();
        self
    }

    /// Cheap clone of the current engine handle.
    pub fn engine(&self) -> Arc<Engine<WORDS>> {
        self.engine.read().clone()
    }

    /// Swap in a newly loaded graph (used by `/api/load`).
    pub fn replace_engine(&self, graph: crate::graph::SparseGraph<WORDS>) {
        *self.engine.write() = Arc::new(Engine::with_graph(graph));
        *self.cognitive_cache.lock() = None;
        // A different model has different counters; clear the cached atomics so
        // polls show zeros until the next background refresh fills them in.
        self.cog_verified.store(0, Ordering::Relaxed);
        self.cog_frames.store(0, Ordering::Relaxed);
        self.cog_patterns.store(0, Ordering::Relaxed);
    }

    /// Mark the telemetry snapshot stale so the next poll schedules a single
    /// background refresh (used on job completion). Non-blocking.
    pub fn invalidate_cognitive_cache(&self) {
        *self.cognitive_cache.lock() = None;
    }

    /// Save the current graph to `models_dir/<model>.hsg` (best effort).
    pub fn autosave_current(&self) {
        if !self.autosave.load(Ordering::Relaxed) {
            return;
        }
        let name = self.model.lock().clone();
        if name.is_empty() {
            return;
        }
        let path = self.model_path(&name);
        let _ = save_hsg(&self.engine().graph, &path, &name);
    }

    pub fn model_path(&self, name: &str) -> PathBuf {
        self.models_dir.join(format!("{}.hsg", sanitize_model_name(name)))
    }
}

/// Keep model names to a safe filename charset.
///
/// Dots are allowed *inside* a name (e.g. `default.backup`) so that a model
/// listed from disk can always be opened again by the name it is listed as.
/// Leading/trailing dots and separators are trimmed, which also rules out
/// `.`/`..` and path traversal; `sanitize_model_name` is not injective (it
/// maps some different inputs to the same file), so callers that accept an
/// arbitrary user name should still treat it as a best-effort lookup.
pub fn sanitize_model_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned
        .trim()
        .trim_matches(|c| c == '.' || c == ' ')
        .to_string();
    if trimmed.is_empty() {
        "default".into()
    } else {
        trimmed
    }
}

// ---------------------------------------------------------------------------
// REST payloads
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct StatusResponse {
    status: &'static str,
    bits: usize,
    words: usize,
    nodes: usize,
    edges: usize,
    depth_counts: [usize; 5],
    /// Super-node hierarchy counts at depths 2, 3, 4 (Category, Domain, Archetype).
    hierarchy_levels: [usize; 3],
    observed_edges: usize,
    synthetic_edges: usize,
    estimated_bytes: u64,
    ram_ceiling_bytes: u64,
    rss_bytes: u64,
    label: String,
    uptime_ms: u128,
    requests: u64,
    tokens: usize,
    /// Active (non-superseded) Observed triples.
    verified_triples: usize,
    /// Unique grammatical templates in the discourse model.
    syntax_frames: usize,
    /// Transformation vectors in the analogy index.
    analogy_patterns: usize,
}

#[derive(Deserialize)]
struct TrainRequest {
    #[serde(default)]
    text: String,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    threads: usize,
    #[serde(default)]
    chunk: usize,
    /// Unset = endpoint default (off for `/api/train`, on for `/api/train/start`).
    #[serde(default)]
    consolidate: Option<bool>,
    #[serde(default)]
    dream: Option<bool>,
    #[serde(default = "default_max_bridges")]
    dream_bridges: usize,
}

fn default_max_bridges() -> usize {
    64
}

#[derive(Serialize)]
struct TrainResponse {
    tokens: usize,
    chunks: usize,
    threads_used: usize,
    elapsed_ms: u128,
    nodes: usize,
    edges: usize,
    consolidated: usize,
    dream_bridges: usize,
}

#[derive(Deserialize)]
struct ThinkRequest {
    prompt: String,
    #[serde(default)]
    thinking_steps: u32,
    #[serde(default)]
    creativity: u32,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct AnalogyRequest {
    a: String,
    b: String,
    c: String,
}

#[derive(Deserialize)]
struct PruneRequest {
    #[serde(default)]
    target_bytes: Option<u64>,
    #[serde(default)]
    percent_of_ceiling: Option<u64>,
}

#[derive(Deserialize)]
struct AnalogyIndexRequest {
    #[serde(default)]
    max_triples: Option<usize>,
    #[serde(default)]
    source: Option<String>,
    /// Optional super-node label to query at the abstract category/domain level
    /// (e.g. `rel-subj[owns]`). When set, a meta-transformation is transferred.
    #[serde(default)]
    meta_source: Option<String>,
}

#[derive(Deserialize)]
struct GenerateRequest {
    #[serde(default)]
    seed: Option<usize>,
    #[serde(default)]
    max_triples: Option<usize>,
}

#[derive(Deserialize)]
struct AbductRequest {
    #[serde(default)]
    max_proposals: Option<usize>,
}

#[derive(Deserialize)]
struct DreamRequest {
    #[serde(default = "default_max_bridges")]
    max_bridges: usize,
    #[serde(default)]
    twin_overlap_permille: Option<u32>,
}

#[derive(Deserialize)]
struct SaveRequest {
    path: String,
    #[serde(default)]
    label: Option<String>,
}

#[derive(Deserialize)]
struct CrawlRequest {
    #[serde(default)]
    seeds: Option<Vec<String>>,
    #[serde(default)]
    allowed_hosts: Option<Vec<String>>,
    #[serde(default)]
    max_pages: Option<usize>,
    #[serde(default)]
    max_depth: Option<u32>,
    #[serde(default)]
    delay_ms: Option<u64>,
    #[serde(default)]
    frontier_path: Option<String>,
    #[serde(default)]
    corpus_dir: Option<String>,
}

#[derive(serde::Serialize)]
struct CrawlResponse {
    pages_fetched: usize,
    pages_skipped: usize,
    pages_failed: usize,
    robots_blocked: usize,
    links_queued: usize,
    bytes_downloaded: u64,
    tokens_ingested: usize,
    visited_total: usize,
    frontier_remaining: usize,
    stopped_reason: String,
    elapsed_ms: u128,
    nodes: usize,
    edges: usize,
    checkpoints_written: usize,
    auto_prunes: usize,
    auto_pruned_edges: usize,
    auto_pruned_nodes: usize,
}

#[derive(Deserialize)]
struct GraphQuery {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    depth: Option<u8>,
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    allow_synthetic: Option<bool>,
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

pub fn router<const WORDS: usize>(state: Arc<AppState<WORDS>>) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/status", get(status))
        .route("/api/standing", get(standing))
        .route("/api/train", post(train))
        .route("/api/think", post(think))
        .route("/api/analogy", post(analogy))
        .route("/api/analogy/index", post(analogy_index))
        .route("/api/generate", post(generate))
        .route("/api/abduct", post(abduct))
        .route("/api/consolidate", post(consolidate))
        .route("/api/dream", post(dream))
        .route("/api/prune", post(prune))
        .route("/api/save", post(save))
        .route("/api/load", post(load))
        .route("/api/crawl", post(crawl_endpoint))
        .route("/api/models", get(list_models))
        .route("/api/models/new", post(new_model))
        .route("/api/models/open", post(open_model))
        .route("/api/models/delete", post(delete_model))
        .route("/api/models/rename", post(rename_model))
        .route("/api/job", get(job_status))
        .route("/api/job/pause", post(job_pause))
        .route("/api/job/resume", post(job_resume))
        .route("/api/job/stop", post(job_stop))
        .route("/api/train/start", post(train_start))
        .route("/api/crawl/start", post(crawl_start))
        .route("/api/graph", get(graph))
        .route("/api/node", get(node))
        .route("/ws", get(ws_handler))
        .fallback(static_handler)
        .with_state(state)
}

/// GET / - embedded dashboard.
async fn index() -> Response {
    match Assets::get("index.html") {
        Some(file) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            file.data,
        )
            .into_response(),
        None => (StatusCode::NOT_FOUND, "dashboard asset missing").into_response(),
    }
}

async fn static_handler<const WORDS: usize>(
    State(_state): State<Arc<AppState<WORDS>>>,
    uri: Uri,
) -> Response {
    let path = uri.path().trim_start_matches('/');
    match Assets::get(path) {
        Some(file) => {
            let mime = mime_for(path);
            (StatusCode::OK, [(header::CONTENT_TYPE, mime)], file.data).into_response()
        }
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

fn mime_for(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        _ => "application/octet-stream",
    }
}

fn bump<const WORDS: usize>(state: &AppState<WORDS>) {
    state.requests.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

async fn status<const WORDS: usize>(State(state): State<Arc<AppState<WORDS>>>) -> Json<StatusResponse> {
    bump(&state);
    let engine = state.engine();
    let g = &engine.graph;
    let (observed, synthetic) = g.edge_type_counts();
    let rss = state.monitor.sample_rss();
    let cog = state.cognitive_counters();
    Json(StatusResponse {
        status: "ok",
        bits: WORDS * 64,
        words: WORDS,
        nodes: g.node_count(),
        edges: g.edge_count(),
        depth_counts: g.node_depth_counts(),
        hierarchy_levels: g.supernode_levels(),
        observed_edges: observed,
        synthetic_edges: synthetic,
        estimated_bytes: g.estimated_bytes(),
        ram_ceiling_bytes: state.monitor.ceiling(),
        rss_bytes: rss,
        label: state.label.lock().clone(),
        uptime_ms: state.started_at.elapsed().as_millis(),
        requests: state.requests.load(Ordering::Relaxed),
        tokens: g.token_map.len(),
        verified_triples: cog.verified_triples,
        syntax_frames: cog.syntax_frames,
        analogy_patterns: cog.analogy_patterns,
    })
}

async fn train<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<TrainRequest>,
) -> Result<Json<TrainResponse>, (StatusCode, String)> {
    bump(&state);
    let text = match &req.file {
        Some(path) => std::fs::read_to_string(path)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("cannot read {path}: {e}")))?,
        None => req.text.clone(),
    };
    if text.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty training text".into()));
    }
    let cfg = IngestConfig {
        threads: req.threads,
        chunk_tokens: req.chunk.max(256),
    };
    let report = ingest_text(&state.engine().graph, &text, &cfg);

    let mut consolidated = 0;
    if req.consolidate.unwrap_or(false) {
        consolidated = state.engine().graph.consolidate_concepts(4).total_created;
    }
    let mut dream_bridges = 0;
    if req.dream.unwrap_or(false) {
        dream_bridges = state
            .engine()
            .dream(&DreamConfig {
                max_bridges: req.dream_bridges,
                ..Default::default()
            })
            .bridges_created;
    }
    Ok(Json(TrainResponse {
        tokens: report.tokens,
        chunks: report.chunks,
        threads_used: report.threads_used,
        elapsed_ms: report.elapsed_ms,
        nodes: state.engine().graph.node_count(),
        edges: state.engine().graph.edge_count(),
        consolidated,
        dream_bridges,
    }))
}

async fn think<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<ThinkRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let cfg = ThinkConfig {
        thinking_steps: req.thinking_steps.min(5),
        creativity_permille: req.creativity.min(1000),
        max_tokens: req.max_tokens.unwrap_or(32).min(512),
        ..Default::default()
    };
    let engine = state.engine();
    // Inference is synchronous CPU work over the graph; run it off the async
    // worker threads so a long prompt cannot stall other requests or the WS loop.
    let think_engine = engine.clone();
    let prompt = req.prompt.clone();
    let (answer, trace) = tokio::task::spawn_blocking(move || think_engine.think(&prompt, &cfg))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("think join error: {e}")))?;
    let mut body = serde_json::json!({ "answer": answer, "trace": trace });
    // An empty model answers nothing; say so instead of letting the UI show a
    // blank reply.
    let nodes = engine.graph.node_count();
    if nodes == 0 {
        body["hint"] = serde_json::json!(
            "This model is empty - it has no learned text yet. Press \"Train now\" in the header to learn the built-in starter corpus, or paste your own text in the Training panel."
        );
        body["empty"] = serde_json::json!(true);
    } else if trace.complete_sentence {
        body["hint"] = serde_json::json!(
            "That prompt is already a complete sentence, so there is nothing to continue. Leave off the final period/question mark to ask for the next token."
        );
    } else if answer.is_empty() && trace.symbolic.is_none() {
        body["hint"] = serde_json::json!(
            "No learned continuation for that prompt. Try wording that appears in the training text, or add text to this model."
        );
    }
    Ok(Json(body))
}

/// GET /api/standing - measure the open model against its own learned
/// associations and report its stage plus a simulated dense equivalent.
async fn standing<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Result<Json<crate::standing::StandingReport>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    // `measure` walks the whole graph and runs recall probes; keep it off the
    // Tokio worker threads.
    let report = tokio::task::spawn_blocking(move || crate::standing::measure(&engine))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("standing join error: {e}")))?;
    Ok(Json(report))
}

async fn analogy<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<AnalogyRequest>,
) -> Json<serde_json::Value> {
    bump(&state);
    let r = solve_analogy(&state.engine().graph, &req.a, &req.b, &req.c);
    Json(serde_json::json!({
        "answer": r.answer,
        "distance": r.distance,
        "confidence_permille": r.confidence_permille,
    }))
}

async fn analogy_index<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<AnalogyIndexRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    // Building the index + predicting walks the whole graph; run it off the
    // Tokio worker threads.
    let body = tokio::task::spawn_blocking(move || {
        let idx = AnalogyIndex::<WORDS>::from_graph(&engine.graph, req.max_triples.unwrap_or(64));
        let meta_transforms = idx.meta_len();
        if let Some(meta_source) = req.meta_source {
            return match idx.predict_meta(&engine.graph, &meta_source) {
                Some(p) => serde_json::json!({
                    "answer": p.answer,
                    "distance": p.distance,
                    "confidence_permille": p.confidence_permille,
                    "provenance": "INFERRED_META_ANALOGY",
                    "basis": { "a": p.basis.0, "b": p.basis.1 },
                    "transforms": idx.len(),
                    "meta_transforms": meta_transforms,
                }),
                None => serde_json::json!({
                    "answer": serde_json::Value::Null,
                    "provenance": "NONE",
                    "transforms": idx.len(),
                    "meta_transforms": meta_transforms,
                }),
            };
        }
        let source = req.source.unwrap_or_default();
        match idx.predict(&engine.graph, &source) {
            Some(p) => serde_json::json!({
                "answer": p.answer,
                "distance": p.distance,
                "confidence_permille": p.confidence_permille,
                "provenance": "INFERRED_ANALOGY",
                "basis": { "a": p.basis.0, "b": p.basis.1 },
                "transforms": idx.len(),
                "meta_transforms": meta_transforms,
            }),
            None => serde_json::json!({
                "answer": serde_json::Value::Null,
                "provenance": "NONE",
                "transforms": idx.len(),
                "meta_transforms": meta_transforms,
            }),
        }
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("analogy/index join error: {e}")))?;
    Ok(Json(body))
}

async fn generate<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<GenerateRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let seed = req.seed.unwrap_or(0);
    let max_triples = req.max_triples.unwrap_or(64);
    // Discourse extraction is a full-graph scan; keep it off the async workers.
    let body = tokio::task::spawn_blocking(move || {
        let model = extract_discourse(&engine.graph, max_triples);
        let sentence = generate_discourse(&model, seed);
        serde_json::json!({
            "sentence": sentence,
            "frames": model.frames.len(),
            "triples": model.triples.len(),
            "seed": seed,
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("generate join error: {e}")))?;
    Ok(Json(body))
}

async fn abduct<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<AbductRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let max_proposals = req.max_proposals.unwrap_or(64);
    let body = tokio::task::spawn_blocking(move || {
        let report = engine.graph.abduct_gaps(max_proposals);
        serde_json::json!({
            "proposed": report.proposed,
            "gaps_found": report.gaps_found,
            "hypothesis_edges": engine.graph.hypothesis_edge_count(),
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("abduct join error: {e}")))?;
    Ok(Json(body))
}

async fn consolidate<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let body = tokio::task::spawn_blocking(move || {
        let report = engine.graph.consolidate_concepts(4);
        serde_json::json!({
            "created": report.total_created,
            "levels": engine.graph.supernode_levels(),
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("consolidate join error: {e}")))?;
    Ok(Json(body))
}

async fn dream<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<DreamRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let mut cfg = DreamConfig {
        max_bridges: req.max_bridges,
        ..Default::default()
    };
    if let Some(o) = req.twin_overlap_permille {
        cfg.twin_overlap_permille = o;
    }
    let body = tokio::task::spawn_blocking(move || {
        let report = engine.dream(&cfg);
        serde_json::json!({
            "bridges_created": report.bridges_created,
            "twin_pairs": report.twin_pairs,
            "synthetic_edges_total": engine.graph.synthetic_edge_count(),
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("dream join error: {e}")))?;
    Ok(Json(body))
}

async fn prune<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<PruneRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let target = req.target_bytes.unwrap_or_else(|| {
        let pct = req.percent_of_ceiling.unwrap_or(50).min(100);
        state.monitor.ceiling() * pct / 100
    });
    let engine = state.engine();
    let body = tokio::task::spawn_blocking(move || {
        let before = engine.graph.estimated_bytes();
        // Reclaim redundant cross-sentence context duplicates first: they cost
        // no recall, so pruning has less to do.
        let (ctx_nodes, ctx_edges) = engine.graph.compact_context_nodes();
        let (edges, nodes) = engine.graph.prune(target);
        serde_json::json!({
            "target_bytes": target,
            "bytes_before": before,
            "bytes_after": engine.graph.estimated_bytes(),
            "edges_removed": edges + ctx_edges,
            "nodes_removed": nodes + ctx_nodes,
            "context_nodes_compacted": ctx_nodes,
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("prune join error: {e}")))?;
    Ok(Json(body))
}

async fn save<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<SaveRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let path = PathBuf::from(&req.path);
    let label = req.label.clone().unwrap_or_else(|| state.label.lock().clone());
    save_hsg(&state.engine().graph, &path, &label)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")))?;
    Ok(Json(serde_json::json!({ "saved": path, "label": label })))
}

async fn load<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<SaveRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let path = PathBuf::from(&req.path);
    let (graph, header) =
        load_hsg::<WORDS>(&path).map_err(|e| (StatusCode::BAD_REQUEST, format!("{e}")))?;
    let nodes = graph.node_count();
    let edges = graph.edge_count();
    *state.label.lock() = header.label.clone();
    // The engine holds a graph by value; swap it under the shared Arc by
    // replacing the engine is not possible through &self, so we expose a
    // mutable accessor on the state. We use interior mutability below.
    state.replace_engine(graph);
    Ok(Json(serde_json::json!({
        "loaded": path,
        "label": header.label,
        "nodes": nodes,
        "edges": edges,
    })))
}

/// Host part of a URL (no scheme, no path), lowercased.
fn host_of_url(url: &str) -> Option<String> {
    let rest = url.split_once("://").map(|(_, r)| r)?;
    let host = rest.split('/').next()?.split(':').next()?;
    if host.is_empty() { None } else { Some(host.to_ascii_lowercase()) }
}

/// Build a crawl config from a request. Custom seeds widen the default
/// allowlist to their own hosts so a user-supplied URL is never silently blocked.
fn crawl_config_from(req: CrawlRequest) -> crate::web::CrawlConfig {
    let seeds: Vec<String> = req
        .seeds
        .unwrap_or_else(|| crate::web::DEFAULT_SEEDS.iter().map(|s| s.to_string()).collect());
    let allowed_hosts: Vec<String> = match req.allowed_hosts {
        Some(h) => h,
        None => {
            let mut hosts: Vec<String> =
                crate::web::DEFAULT_HOSTS.iter().map(|s| s.to_string()).collect();
            for s in &seeds {
                if let Some(h) = host_of_url(s) {
                    if !hosts.iter().any(|x| x.eq_ignore_ascii_case(&h)) {
                        hosts.push(h);
                    }
                }
            }
            hosts
        }
    };
    crate::web::CrawlConfig {
        seeds,
        allowed_hosts,
        max_pages: req.max_pages.unwrap_or(25).min(500),
        max_depth: req.max_depth.unwrap_or(2).min(4),
        delay_ms: req.delay_ms.unwrap_or(1000).max(250),
        frontier_path: req.frontier_path.map(std::path::PathBuf::from),
        corpus_dir: req.corpus_dir.map(std::path::PathBuf::from),
        ..Default::default()
    }
}

async fn crawl_endpoint<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<CrawlRequest>,
) -> Result<Json<CrawlResponse>, (StatusCode, String)> {
    bump(&state);
    let mut cfg = crawl_config_from(req);
    cfg.memory_ceiling_bytes = state.monitor.ceiling();
    let engine = state.engine();
    let st = state.clone();
    let report = tokio::task::spawn_blocking(move || {
        let checkpoint = || st.autosave_current();
        let checkpoint: &dyn Fn() = &checkpoint;
        crate::web::crawl_with(&engine.graph, &cfg, None, Some(checkpoint))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("crawl join error: {e}")))?;
    Ok(Json(CrawlResponse {
        pages_fetched: report.pages_fetched,
        pages_skipped: report.pages_skipped,
        pages_failed: report.pages_failed,
        robots_blocked: report.robots_blocked,
        links_queued: report.links_queued,
        bytes_downloaded: report.bytes_downloaded,
        tokens_ingested: report.tokens_ingested,
        visited_total: report.visited_total,
        frontier_remaining: report.frontier_remaining,
        stopped_reason: report.stopped_reason,
        elapsed_ms: report.elapsed_ms,
        nodes: state.engine().graph.node_count(),
        edges: state.engine().graph.edge_count(),
        checkpoints_written: report.checkpoints_written,
        auto_prunes: report.auto_prunes,
        auto_pruned_edges: report.auto_pruned_edges,
        auto_pruned_nodes: report.auto_pruned_nodes,
    }))
}
// ---------------------------------------------------------------------------
// Models: a small library of named .hsg files under models_dir
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ModelRequest {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    new_name: Option<String>,
    #[serde(default)]
    bits: Option<usize>,
}

fn model_info<const WORDS: usize>(state_path: &PathBuf) -> serde_json::Value {
    let name = state_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let bytes = std::fs::metadata(state_path).map(|m| m.len()).unwrap_or(0);
    let modified = std::fs::metadata(state_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Counts come from the header (v2) so listing stays cheap. Legacy v1
    // headers have no counts, so fall back to loading the file to count; if
    // it cannot be decoded at this bit width, report `null` (unknown).
    let (mut nodes, mut edges) = match crate::persist::read_header(state_path) {
        Ok(h) => (h.nodes, h.edges),
        Err(_) => (None, None),
    };
    if (nodes.is_none() || edges.is_none()) && bytes <= 64 * 1024 * 1024 {
        if let Ok((g, _)) = crate::persist::load_hsg::<WORDS>(state_path) {
            nodes = Some(g.node_count() as u64);
            edges = Some(g.edge_count() as u64);
        }
    }
    serde_json::json!({
        "name": name,
        "bytes": bytes,
        "modified": modified,
        "nodes": nodes,
        "edges": edges,
    })
}

async fn list_models<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    let mut models: Vec<serde_json::Value> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&state.models_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("hsg") {
                models.push(model_info::<WORDS>(&p));
            }
        }
    }
    models.sort_by(|a, b| {
        b["modified"]
            .as_u64()
            .cmp(&a["modified"].as_u64())
    });
    Json(serde_json::json!({
        "current": state.model.lock().clone(),
        "models_dir": state.models_dir.display().to_string(),
        "models": models,
    }))
}

async fn new_model<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<ModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    if job_active(&state) {
        return Err((StatusCode::CONFLICT, "a job is running; stop it first".into()));
    }
    let name = sanitize_model_name(req.name.as_deref().unwrap_or("untitled"));
    let _ = std::fs::create_dir_all(&state.models_dir);
    let seed = req.bits.unwrap_or(2048) as u64 ^ 0x4853_472D_454E_4749;
    let engine = Engine::<WORDS>::new(seed);
    *state.label.lock() = name.clone();
    *state.model.lock() = name.clone();
    state.replace_engine(engine.graph);
    // Persist an empty model so it shows up in the list immediately.
    let _ = save_hsg(&state.engine().graph, &state.model_path(&name), &name);
    Ok(Json(serde_json::json!({ "model": name, "nodes": 0, "edges": 0 })))
}

async fn open_model<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<ModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    if job_active(&state) {
        return Err((StatusCode::CONFLICT, "a job is running; stop it first".into()));
    }
    let name = sanitize_model_name(req.name.as_deref().unwrap_or("default"));
    let path = state.model_path(&name);
    let (graph, header) = load_hsg::<WORDS>(&path)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("cannot open {name}: {e}")))?;
    let nodes = graph.node_count();
    let edges = graph.edge_count();
    *state.label.lock() = header.label.clone();
    *state.model.lock() = name.clone();
    state.replace_engine(graph);
    Ok(Json(serde_json::json!({
        "model": name,
        "label": header.label,
        "nodes": nodes,
        "edges": edges,
    })))
}

async fn rename_model<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<ModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    if job_active(&state) {
        return Err((StatusCode::CONFLICT, "a job is running; stop it first".into()));
    }
    let old = sanitize_model_name(req.name.as_deref().unwrap_or(""));
    let new = sanitize_model_name(req.new_name.as_deref().unwrap_or(""));
    let old_path = state.model_path(&old);
    let new_path = state.model_path(&new);
    if old_path == new_path {
        return Ok(Json(serde_json::json!({ "model": new })));
    }
    std::fs::rename(&old_path, &new_path)
        .map_err(|e| (StatusCode::NOT_FOUND, format!("cannot rename {old}: {e}")))?;
    let _ = save_hsg(&state.engine().graph, &new_path, &new);
    if *state.model.lock() == old {
        *state.model.lock() = new.clone();
        *state.label.lock() = new.clone();
    }
    Ok(Json(serde_json::json!({ "model": new })))
}

async fn delete_model<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<ModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let name = sanitize_model_name(req.name.as_deref().unwrap_or(""));
    if name == "default" {
        return Err((StatusCode::BAD_REQUEST, "the default model cannot be deleted".into()));
    }
    let path = state.model_path(&name);
    std::fs::remove_file(&path)
        .map_err(|e| (StatusCode::NOT_FOUND, format!("cannot delete {name}: {e}")))?;
    let deleted_current = *state.model.lock() == name;
    Ok(Json(serde_json::json!({ "deleted": name, "was_current": deleted_current })))
}

// ---------------------------------------------------------------------------
// Background jobs (train / crawl) with pause, resume and stop
// ---------------------------------------------------------------------------

fn job_active<const WORDS: usize>(state: &AppState<WORDS>) -> bool {
    match state.job.lock().as_ref() {
        Some(j) => {
            let ph = j.phase.lock().clone();
            ph == "running" || ph == "paused" || ph == "stopping"
        }
        None => false,
    }
}

fn job_guard<const WORDS: usize>(state: &AppState<WORDS>) -> Result<(), (StatusCode, String)> {
    let mut slot = state.job.lock();
    match slot.as_ref() {
        Some(j) => {
            let phase = j.phase.lock().clone();
            if phase == "running" || phase == "paused" || phase == "stopping" {
                Err((StatusCode::CONFLICT, "a job is already running".into()))
            } else {
                *slot = None;
                Ok(())
            }
        }
        None => Ok(()),
    }
}

async fn job_status<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    let snap = match state.job.lock().as_ref() {
        Some(j) => j.snapshot(),
        None => serde_json::json!({ "phase": "idle" }),
    };
    Json(snap)
}

async fn job_pause<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    if let Some(j) = state.job.lock().as_ref() {
        j.ctl.pause();
        if *j.phase.lock() == "running" {
            *j.phase.lock() = "paused".into();
        }
        return Json(j.snapshot());
    }
    Json(serde_json::json!({ "phase": "idle" }))
}

async fn job_resume<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    if let Some(j) = state.job.lock().as_ref() {
        j.ctl.resume();
        if *j.phase.lock() == "paused" {
            *j.phase.lock() = "running".into();
        }
        return Json(j.snapshot());
    }
    Json(serde_json::json!({ "phase": "idle" }))
}

async fn job_stop<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    if let Some(j) = state.job.lock().as_ref() {
        j.ctl.stop();
        let mut ph = j.phase.lock();
        if *ph == "running" || *ph == "paused" {
            *ph = "stopping".into();
        }
        drop(ph);
        return Json(j.snapshot());
    }
    Json(serde_json::json!({ "phase": "idle" }))
}

/// Background training. With no `text` / `file` it trains on the built-in
/// starter corpus, so one click on an empty model does something useful.
/// Consolidate and dream both default to on here: they are the recommended
/// defaults and the drawer no longer asks the user to opt in.
async fn train_start<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<TrainRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    job_guard(&state)?;
    let (text, source) = match &req.file {
        Some(path) if !path.trim().is_empty() => (
            std::fs::read_to_string(path)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("cannot read {path}: {e}")))?,
            path.clone(),
        ),
        _ if !req.text.trim().is_empty() => (req.text.clone(), "pasted text".to_string()),
        _ => (
            crate::starter::STARTER_CORPUS.to_string(),
            "the built-in starter corpus".to_string(),
        ),
    };
    let job = Arc::new(Job::new("train", format!("training on {source}")));
    *state.job.lock() = Some(job.clone());
    let engine = state.engine();
    let st = state.clone();
    let job2 = job.clone();
    let cfg = IngestConfig {
        threads: req.threads,
        chunk_tokens: req.chunk.max(256),
    };
    let consolidate = req.consolidate.unwrap_or(true);
    let dream = req.dream.unwrap_or(true);
    let dream_bridges = req.dream_bridges;
    tokio::task::spawn_blocking(move || {
        let (report, stopped) =
            crate::ingest::ingest_text_controlled(&engine.graph, &text, &cfg, &job2.ctl);
        let mut consolidated = 0;
        let mut bridges = 0;
        if !stopped {
            if consolidate {
                *job2.label.lock() = "consolidating concepts".into();
                consolidated = engine.graph.consolidate_concepts(4).total_created;
            }
            if dream {
                *job2.label.lock() = "dreaming".into();
                bridges = engine
                    .dream(&DreamConfig {
                        max_bridges: dream_bridges,
                        ..Default::default()
                    })
                    .bridges_created;
            }
        }
        if stopped {
            *job2.message.lock() = "stopped early (partial progress kept)".into();
        }
        *job2.result.lock() = Some(serde_json::json!({
            "tokens": report.tokens,
            "chunks": report.chunks,
            "nodes": engine.graph.node_count(),
            "edges": engine.graph.edge_count(),
            "consolidated": consolidated,
            "dream_bridges": bridges,
            "elapsed_ms": report.elapsed_ms,
        }));
        st.autosave_current();
        // Graph changed a lot: refresh telemetry on the next poll (single-flight,
        // off the async runtime) instead of computing it inline.
        st.invalidate_cognitive_cache();
        *job2.phase.lock() = "done".into();
    });
    Ok(Json(job.snapshot()))
}

async fn crawl_start<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<CrawlRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    job_guard(&state)?;
    let mut cfg = crawl_config_from(req);
    // Bound crawl growth by the configured RAM ceiling: prune autonomously
    // between pages once the graph reaches 90% of it.
    cfg.memory_ceiling_bytes = state.monitor.ceiling();
    let job = Arc::new(Job::new("crawl", format!("crawling up to {} pages", cfg.max_pages)));
    job.ctl.set_total(cfg.max_pages as u64);
    *state.job.lock() = Some(job.clone());
    let engine = state.engine();
    let st = state.clone();
    let job2 = job.clone();
    tokio::task::spawn_blocking(move || {
        let checkpoint = || st.autosave_current();
        let checkpoint: &dyn Fn() = &checkpoint;
        let report = crate::web::crawl_with(&engine.graph, &cfg, Some(&job2.ctl), Some(checkpoint));
        *job2.result.lock() = Some(serde_json::json!({
            "pages_fetched": report.pages_fetched,
            "pages_failed": report.pages_failed,
            "robots_blocked": report.robots_blocked,
            "links_queued": report.links_queued,
            "tokens_ingested": report.tokens_ingested,
            "visited_total": report.visited_total,
            "frontier_remaining": report.frontier_remaining,
            "stopped_reason": report.stopped_reason,
            "checkpoints_written": report.checkpoints_written,
            "auto_prunes": report.auto_prunes,
            "auto_pruned_edges": report.auto_pruned_edges,
            "auto_pruned_nodes": report.auto_pruned_nodes,
            "nodes": engine.graph.node_count(),
            "edges": engine.graph.edge_count(),
        }));
        st.autosave_current();
        st.invalidate_cognitive_cache();
        *job2.phase.lock() = "done".into();
    });
    Ok(Json(job.snapshot()))
}

async fn graph<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Query(q): Query<GraphQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let limit = q.limit.unwrap_or(200).min(2000);
    let depth_filter = q.depth;
    let token_filter = q.token.clone();
    let allow_synthetic = q.allow_synthetic.unwrap_or(true);
    // Visualisation only needs labels + edges; walk the maps directly (no
    // full-vector `to_snapshot` clone) and keep the scan off the async workers.
    let body = tokio::task::spawn_blocking(move || {
        let g = &engine.graph;
        let mut nodes: Vec<serde_json::Value> = Vec::new();
        for n in g.nodes.iter() {
            if let Some(d) = depth_filter {
                if n.depth != d {
                    continue;
                }
            }
            if let Some(t) = &token_filter {
                if n.token.as_deref() != Some(t.as_str()) && n.label.as_deref() != Some(t.as_str()) {
                    continue;
                }
            }
            nodes.push(serde_json::json!({
                "id": n.id,
                "token": n.token,
                "label": n.label,
                "depth": n.depth,
                "activation": n.activation.load(Ordering::Relaxed),
            }));
            if nodes.len() >= limit {
                break;
            }
        }
        nodes.sort_by_key(|v| v["id"].as_u64().unwrap_or(0));

        let mut edges: Vec<serde_json::Value> = Vec::new();
        let edge_cap = limit * 4;
        g.for_each_edge(|from, to, edge_type, horizon, weight| {
            if edge_type == EdgeType::Synthetic && !allow_synthetic {
                return true;
            }
            edges.push(serde_json::json!({
                "from": from,
                "to": to,
                "type": format!("{:?}", edge_type),
                "horizon": format!("{:?}", horizon),
                "weight": weight,
            }));
            edges.len() < edge_cap
        });
        serde_json::json!({
            "nodes": nodes,
            "edges": edges,
            "node_count": g.node_count(),
            "edge_count": g.edge_count(),
        })
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("graph join error: {e}")))?;
    Ok(Json(body))
}

async fn node<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Query(q): Query<GraphQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    bump(&state);
    let engine = state.engine();
    let g = &engine.graph;
    let id: u32 = q
        .token
        .as_deref()
        .and_then(|t| t.parse::<u32>().ok())
        .ok_or((StatusCode::BAD_REQUEST, "query ?token=<node id>".to_string()))?;
    let Some(n) = g.nodes.get(&id) else {
        return Err((StatusCode::NOT_FOUND, format!("no node {id}")));
    };
    let allow_synthetic = q.allow_synthetic.unwrap_or(true);
    let outgoing: Vec<serde_json::Value> = g
        .outgoing(id, allow_synthetic)
        .into_iter()
        .map(|nb| {
            serde_json::json!({
                "node": nb.node,
                "type": format!("{:?}", nb.edge_type),
                "horizon": format!("{:?}", nb.horizon),
                "weight": nb.weight,
            })
        })
        .collect();
    let incoming: Vec<serde_json::Value> = g
        .incoming(id, allow_synthetic)
        .into_iter()
        .map(|nb| {
            serde_json::json!({
                "node": nb.node,
                "type": format!("{:?}", nb.edge_type),
                "horizon": format!("{:?}", nb.horizon),
                "weight": nb.weight,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({
        "id": n.id,
        "token": n.token,
        "label": n.label,
        "depth": n.depth,
        "outgoing": outgoing,
        "incoming": incoming,
    })))
}

// ---------------------------------------------------------------------------
// WebSocket: stream live graph statistics
// ---------------------------------------------------------------------------

async fn ws_handler<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| ws_loop(socket, state))
}

async fn ws_loop<const WORDS: usize>(mut socket: WebSocket, state: Arc<AppState<WORDS>>) {
    let mut ticker = tokio::time::interval(std::time::Duration::from_millis(750));
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                let engine = state.engine();
    let g = &engine.graph;
                let (observed, synthetic) = g.edge_type_counts();
                let cog = state.cognitive_counters();
                let payload = serde_json::json!({
                    "type": "stats",
                    "nodes": g.node_count(),
                    "edges": g.edge_count(),
                    "depth_counts": g.node_depth_counts(),
                    "observed_edges": observed,
                    "synthetic_edges": synthetic,
                    "estimated_bytes": g.estimated_bytes(),
                    "rss_bytes": state.monitor.last_rss(),
                    "requests": state.requests.load(Ordering::Relaxed),
                    "uptime_ms": state.started_at.elapsed().as_millis(),
                    "verified_triples": cog.verified_triples,
                    "syntax_frames": cog.syntax_frames,
                    "analogy_patterns": cog.analogy_patterns,
                });
                if socket
                    .send(Message::Text(payload.to_string()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Text(text))) => {
                        // Minimal client protocol: "ping" -> "pong", "status" -> snapshot.
                        let reply = match text.trim() {
                            "ping" => serde_json::json!({ "type": "pong" }),
                            "status" => {
                                let engine = state.engine();
    let g = &engine.graph;
                                serde_json::json!({
                                    "type": "status",
                                    "nodes": g.node_count(),
                                    "edges": g.edge_count(),
                                    "bits": WORDS * 64,
                                })
                            }
                            _ => serde_json::json!({ "type": "error", "message": "unknown command" }),
                        };
                        if socket.send(Message::Text(reply.to_string())).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) => break,
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Server entry point
// ---------------------------------------------------------------------------

/// Bind and serve the dashboard + API. Blocks until the process is stopped.
pub async fn serve<const WORDS: usize>(
    state: Arc<AppState<WORDS>>,
    port: u16,
) -> std::io::Result<()> {
    let app = router(state);
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("hsg-engine dashboard: http://{addr}  (REST /api/*, WS /ws)");
    axum::serve(listener, app).await
}

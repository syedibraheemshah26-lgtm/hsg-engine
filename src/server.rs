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

use crate::analogy::solve_analogy;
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

/// Shared server state. `Engine` is internally synchronized (DashMap + atomics),
/// so a single `Arc` can be shared across axum tasks. The `RwLock` around the
/// `Arc` lets `/api/load` swap in a freshly loaded graph atomically.
pub struct AppState<const WORDS: usize> {
    engine: parking_lot::RwLock<Arc<Engine<WORDS>>>,
    pub monitor: MemoryMonitor,
    pub label: parking_lot::Mutex<String>,
    pub requests: AtomicU64,
    pub started_at: std::time::Instant,
}

impl<const WORDS: usize> AppState<WORDS> {
    pub fn new(engine: Engine<WORDS>, ceiling_bytes: u64, label: impl Into<String>) -> Self {
        Self {
            engine: parking_lot::RwLock::new(Arc::new(engine)),
            monitor: MemoryMonitor::new(ceiling_bytes),
            label: parking_lot::Mutex::new(label.into()),
            requests: AtomicU64::new(0),
            started_at: std::time::Instant::now(),
        }
    }

    /// Cheap clone of the current engine handle.
    pub fn engine(&self) -> Arc<Engine<WORDS>> {
        self.engine.read().clone()
    }

    /// Swap in a newly loaded graph (used by `/api/load`).
    pub fn replace_engine(&self, graph: crate::graph::SparseGraph<WORDS>) {
        *self.engine.write() = Arc::new(Engine { graph });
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
    observed_edges: usize,
    synthetic_edges: usize,
    estimated_bytes: u64,
    ram_ceiling_bytes: u64,
    rss_bytes: u64,
    label: String,
    uptime_ms: u128,
    requests: u64,
    tokens: usize,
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
    #[serde(default)]
    consolidate: bool,
    #[serde(default)]
    dream: bool,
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
        .route("/api/train", post(train))
        .route("/api/think", post(think))
        .route("/api/analogy", post(analogy))
        .route("/api/consolidate", post(consolidate))
        .route("/api/dream", post(dream))
        .route("/api/prune", post(prune))
        .route("/api/save", post(save))
        .route("/api/load", post(load))
        .route("/api/crawl", post(crawl_endpoint))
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
    Json(StatusResponse {
        status: "ok",
        bits: WORDS * 64,
        words: WORDS,
        nodes: g.node_count(),
        edges: g.edge_count(),
        depth_counts: g.node_depth_counts(),
        observed_edges: observed,
        synthetic_edges: synthetic,
        estimated_bytes: g.estimated_bytes(),
        ram_ceiling_bytes: state.monitor.ceiling(),
        rss_bytes: rss,
        label: state.label.lock().clone(),
        uptime_ms: state.started_at.elapsed().as_millis(),
        requests: state.requests.load(Ordering::Relaxed),
        tokens: g.token_map.len(),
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
    if req.consolidate {
        consolidated = state.engine().graph.consolidate_concepts(4).total_created;
    }
    let mut dream_bridges = 0;
    if req.dream {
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
) -> Json<serde_json::Value> {
    bump(&state);
    let cfg = ThinkConfig {
        thinking_steps: req.thinking_steps.min(5),
        creativity_permille: req.creativity.min(1000),
        max_tokens: req.max_tokens.unwrap_or(32).min(512),
        ..Default::default()
    };
    let (answer, trace) = state.engine().think(&req.prompt, &cfg);
    Json(serde_json::json!({ "answer": answer, "trace": trace }))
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

async fn consolidate<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
) -> Json<serde_json::Value> {
    bump(&state);
    let report = state.engine().graph.consolidate_concepts(4);
    Json(serde_json::json!({
        "created": report.total_created,
        "levels": state.engine().graph.supernode_levels(),
    }))
}

async fn dream<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<DreamRequest>,
) -> Json<serde_json::Value> {
    bump(&state);
    let mut cfg = DreamConfig {
        max_bridges: req.max_bridges,
        ..Default::default()
    };
    if let Some(o) = req.twin_overlap_permille {
        cfg.twin_overlap_permille = o;
    }
    let report = state.engine().dream(&cfg);
    Json(serde_json::json!({
        "bridges_created": report.bridges_created,
        "twin_pairs": report.twin_pairs,
        "synthetic_edges_total": state.engine().graph.synthetic_edge_count(),
    }))
}

async fn prune<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<PruneRequest>,
) -> Json<serde_json::Value> {
    bump(&state);
    let target = req.target_bytes.unwrap_or_else(|| {
        let pct = req.percent_of_ceiling.unwrap_or(50).min(100);
        state.monitor.ceiling() * pct / 100
    });
    let before = state.engine().graph.estimated_bytes();
    let (edges, nodes) = state.engine().graph.prune(target);
    Json(serde_json::json!({
        "target_bytes": target,
        "bytes_before": before,
        "bytes_after": state.engine().graph.estimated_bytes(),
        "edges_removed": edges,
        "nodes_removed": nodes,
    }))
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

async fn crawl_endpoint<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Json(req): Json<CrawlRequest>,
) -> Result<Json<CrawlResponse>, (StatusCode, String)> {
    bump(&state);
    let cfg = crate::web::CrawlConfig {
        seeds: req
            .seeds
            .unwrap_or_else(|| crate::web::DEFAULT_SEEDS.iter().map(|s| s.to_string()).collect()),
        allowed_hosts: req
            .allowed_hosts
            .unwrap_or_else(|| crate::web::DEFAULT_HOSTS.iter().map(|s| s.to_string()).collect()),
        max_pages: req.max_pages.unwrap_or(25).min(500),
        max_depth: req.max_depth.unwrap_or(2).min(4),
        delay_ms: req.delay_ms.unwrap_or(1000).max(250),
        frontier_path: req.frontier_path.map(std::path::PathBuf::from),
        corpus_dir: req.corpus_dir.map(std::path::PathBuf::from),
        ..Default::default()
    };
    let engine = state.engine();
    let report = tokio::task::spawn_blocking(move || crate::web::crawl(&engine.graph, &cfg))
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
    }))
}
async fn graph<const WORDS: usize>(
    State(state): State<Arc<AppState<WORDS>>>,
    Query(q): Query<GraphQuery>,
) -> Json<serde_json::Value> {
    bump(&state);
    let engine = state.engine();
    let g = &engine.graph;
    let limit = q.limit.unwrap_or(200).min(2000);
    let depth_filter = q.depth;
    let token_filter = q.token.clone();
    let allow_synthetic = q.allow_synthetic.unwrap_or(true);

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
    for e in g.to_snapshot().edges.into_iter() {
        if e.edge_type == EdgeType::Synthetic && !allow_synthetic {
            continue;
        }
        edges.push(serde_json::json!({
            "from": e.from,
            "to": e.to,
            "type": format!("{:?}", e.edge_type),
            "horizon": format!("{:?}", e.horizon),
            "weight": e.weight,
        }));
        if edges.len() >= limit * 4 {
            break;
        }
    }
    Json(serde_json::json!({
        "nodes": nodes,
        "edges": edges,
        "node_count": g.node_count(),
        "edge_count": g.edge_count(),
    }))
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

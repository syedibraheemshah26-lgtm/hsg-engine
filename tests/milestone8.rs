//! Milestone 8 acceptance tests: model names with dots open again, empty
//! models explain themselves, the model list reports counts, legacy v1
//! snapshots still load, and the standing measurement reports stage + a
//! simulated dense equivalent.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::persist::{load_hsg, read_header, save_hsg, HSG_MAGIC};
use hsg_engine::server::{router, sanitize_model_name, AppState};
use hsg_engine::standing;
use hsg_engine::starter::STARTER_CORPUS;
use hsg_engine::Engine;
use http_body_util::BodyExt;
use std::sync::Arc;
use tower::ServiceExt;

fn state_with_dir(dir: &std::path::Path) -> Arc<AppState<32>> {
    Arc::new(
        AppState::new(Engine::<32>::new(0x4D38_0001), 256 * 1024 * 1024, "default")
            .with_models_dir(dir)
            .with_model("default"),
    )
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "hsg-m8-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

async fn body_json(resp: axum::response::Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null)
}

fn post(uri: &str, json: serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(json.to_string()))
        .unwrap()
}

fn get(uri: &str) -> Request<Body> {
    Request::builder().uri(uri).body(Body::empty()).unwrap()
}

#[test]
fn m8_t1_sanitize_model_name_keeps_inner_dots_and_blocks_traversal() {
    assert_eq!(sanitize_model_name("default.pre-m7-context"), "default.pre-m7-context");
    assert_eq!(sanitize_model_name("my notes"), "my notes");
    // Leading/trailing dots are trimmed, so "." / ".." cannot escape the dir.
    assert_eq!(sanitize_model_name(".hidden."), "hidden");
    assert_eq!(sanitize_model_name(".."), "default");
    assert_eq!(sanitize_model_name(""), "default");
    assert_eq!(sanitize_model_name("a/b\\c"), "a_b_c");
}

#[tokio::test]
async fn m8_t2_dotted_model_name_is_listed_and_opens() {
    let dir = tmp_dir("dots");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post("/api/models/new", serde_json::json!({ "name": "default.pre-m7-context" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["model"], "default.pre-m7-context");
    assert!(
        dir.join("default.pre-m7-context.hsg").exists(),
        "the dotted name must map to the same file name it is listed as"
    );

    // Switch away, then open it again by the name the list shows.
    router(st.clone())
        .oneshot(post("/api/models/new", serde_json::json!({ "name": "other" })))
        .await
        .unwrap();
    let resp = router(st.clone()).oneshot(get("/api/models")).await.unwrap();
    let v = body_json(resp).await;
    let names: Vec<&str> = v["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(names.contains(&"default.pre-m7-context"), "listed names: {names:?}");

    let resp = router(st.clone())
        .oneshot(post("/api/models/open", serde_json::json!({ "name": "default.pre-m7-context" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "a listed dotted model must open");
    let v = body_json(resp).await;
    assert_eq!(v["model"], "default.pre-m7-context");
}

#[tokio::test]
async fn m8_t3_empty_model_think_explains_what_to_do() {
    let dir = tmp_dir("empty");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post("/api/think", serde_json::json!({ "prompt": "hi" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["answer"], "");
    assert_eq!(v["empty"], true);
    let hint = v["hint"].as_str().unwrap_or("");
    assert!(hint.contains("empty"), "hint should say the model is empty: {hint:?}");
    assert!(hint.contains("Train"), "hint should point at training: {hint:?}");

    // Once the model has learned something, the empty hint goes away.
    router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    let resp = router(st.clone())
        .oneshot(post("/api/think", serde_json::json!({ "prompt": "Alice owns a red" })))
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert!(v["answer"].as_str().unwrap_or("").starts_with("car"));
    assert!(v["hint"].is_null(), "a trained model should not send the empty hint");
}

#[tokio::test]
async fn m8_t4_model_list_reports_counts_and_marks_empty_models() {
    let dir = tmp_dir("counts");
    let st = state_with_dir(&dir);
    // An empty model: saved immediately with 0 / 0.
    router(st.clone())
        .oneshot(post("/api/models/new", serde_json::json!({ "name": "blank" })))
        .await
        .unwrap();
    // A trained model saved into the models dir.
    router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    let resp = router(st.clone()).oneshot(get("/api/status")).await.unwrap();
    let status = body_json(resp).await;
    let path = dir.join("trained.hsg");
    let resp = router(st.clone())
        .oneshot(post(
            "/api/save",
            serde_json::json!({ "path": path.to_string_lossy(), "label": "trained" }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = router(st.clone()).oneshot(get("/api/models")).await.unwrap();
    let v = body_json(resp).await;
    let models = v["models"].as_array().unwrap();
    let blank = models.iter().find(|m| m["name"] == "blank").expect("blank listed");
    assert_eq!(blank["nodes"], 0);
    assert_eq!(blank["edges"], 0);
    let trained = models.iter().find(|m| m["name"] == "trained").expect("trained listed");
    assert_eq!(trained["nodes"], status["nodes"]);
    assert_eq!(trained["edges"], status["edges"]);
}

/// Build a pre-v3 (legacy, untyped-edge) snapshot payload for `g`, matching
/// the shape a v1/v2 `.hsg` file actually carried on disk.
fn legacy_snapshot(
    g: &hsg_engine::graph::SparseGraph<32>,
) -> hsg_engine::graph::GraphSnapshotLegacy<32> {
    let cur = g.to_snapshot();
    hsg_engine::graph::GraphSnapshotLegacy {
        seed: cur.seed,
        clock: cur.clock,
        next_id: cur.next_id,
        nodes: cur.nodes,
        edges: cur
            .edges
            .into_iter()
            .map(|e| hsg_engine::graph::EdgeSnapshotLegacy {
                from: e.from,
                to: e.to,
                edge_type: e.edge_type,
                horizon: e.horizon,
                weight: e.weight,
            })
            .collect(),
    }
}

#[test]
fn m8_t5_legacy_v1_snapshot_still_loads() {
    use serde::Serialize;

    #[derive(Serialize)]
    struct V1Header {
        words: u32,
        seed: u64,
        label: String,
    }

    let g = hsg_engine::graph::SparseGraph::<32>::new(0x4D38_0005);
    ingest_text(&g, "Alice owns a red car.", &IngestConfig::default());
    let snapshot = legacy_snapshot(&g);
    let header = V1Header { words: 32, seed: snapshot.seed, label: "legacy".into() };
    let header_bytes = bincode::serialize(&header).unwrap();
    let payload = bincode::serialize(&snapshot).unwrap();
    let mut buf = Vec::new();
    buf.extend_from_slice(HSG_MAGIC);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    buf.extend_from_slice(&payload);

    let path = std::env::temp_dir().join(format!("hsg_v1_{}.hsg", std::process::id()));
    std::fs::write(&path, &buf).unwrap();

    let h = read_header(&path).expect("v1 header");
    assert_eq!(h.label, "legacy");
    assert_eq!(h.nodes, None, "v1 has no counts: report unknown, not 0");
    assert_eq!(h.edges, None);

    let (loaded, hdr) = load_hsg::<32>(&path).expect("v1 payload loads");
    assert_eq!(hdr.label, "legacy");
    assert_eq!(loaded.node_count(), g.node_count());
    assert_eq!(loaded.edge_count(), g.edge_count());
    let _ = std::fs::remove_file(&path);

    // And a fresh v2 save reports the counts.
    let path2 = std::env::temp_dir().join(format!("hsg_v2_{}.hsg", std::process::id()));
    save_hsg(&g, &path2, "fresh").unwrap();
    let h2 = read_header(&path2).unwrap();
    assert_eq!(h2.nodes, Some(g.node_count() as u64));
    assert_eq!(h2.edges, Some(g.edge_count() as u64));
    let _ = std::fs::remove_file(&path2);
}

#[test]
fn m8_t6_standing_measures_recall_stage_and_simulated_dense_equivalent() {
    let engine = Engine::<32>::new(0x4D38_0006);
    ingest_text(&engine.graph, STARTER_CORPUS, &IngestConfig::default());
    let r = standing::measure(&engine);

    assert!(r.learned_associations > 0);
    assert!(r.nodes > 0);
    assert!(r.probe_total > 0, "labeled context nodes should be probed");
    assert!(
        r.recall_permille >= 900,
        "a trained model should recall its own learned successors: {}/{}",
        r.probe_exact,
        r.probe_total
    );
    assert_eq!(r.stage.level, 1);
    assert_eq!(r.stage.name, "starter");
    assert_eq!(r.simulated_dense_params, r.learned_associations * standing::PARAMS_PER_ASSOCIATION);
    assert_eq!(r.same_footprint_params, r.memory_bytes / standing::DENSE_BYTES_PER_PARAM);
    assert!(r.simulated_dense_class.contains("tiny"));
    assert!(r.disclaimer.contains("Simulated"), "the equivalent must be labelled simulated");
    assert!(r.assumption.contains("learned associations"));
    assert!(!r.lines().is_empty());
}

#[test]
fn m8_t7_standing_on_an_empty_model_is_level_zero() {
    let engine = Engine::<32>::new(0x4D38_0007);
    let r = standing::measure(&engine);
    assert_eq!(r.nodes, 0);
    assert_eq!(r.learned_associations, 0);
    assert_eq!(r.probe_total, 0);
    assert_eq!(r.stage.level, 0);
    assert_eq!(r.stage.name, "empty");
    assert_eq!(r.simulated_dense_params, 0);
}

#[tokio::test]
async fn m8_t8_standing_endpoint_serves_the_open_model() {
    let dir = tmp_dir("standing");
    let engine = Engine::<32>::new(0x4D38_0008);
    ingest_text(&engine.graph, STARTER_CORPUS, &IngestConfig::default());
    let st = Arc::new(
        AppState::new(engine, 256 * 1024 * 1024, "default")
            .with_models_dir(&dir)
            .with_model("default"),
    );
    let resp = router(st).oneshot(get("/api/standing")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["stage"]["name"], "starter");
    assert!(v["learned_associations"].as_u64().unwrap() > 0);
    assert!(v["probe_total"].as_u64().unwrap() > 0);
    assert!(v["disclaimer"].as_str().unwrap().contains("Simulated"));
    assert!(v["assumption"].as_str().unwrap().contains("simulated dense"));
}

#[tokio::test]
async fn m8_t11_model_list_counts_legacy_v1_files_too() {
    use serde::Serialize;

    #[derive(Serialize)]
    struct V1Header {
        words: u32,
        seed: u64,
        label: String,
    }

    let dir = tmp_dir("legacy");
    let g = hsg_engine::graph::SparseGraph::<32>::new(0x4D38_0011);
    ingest_text(&g, "Alice owns a red car. Bob owns a blue bike.", &IngestConfig::default());
    let snapshot = legacy_snapshot(&g);
    let header = V1Header { words: 32, seed: snapshot.seed, label: "legacy".into() };
    let header_bytes = bincode::serialize(&header).unwrap();
    let payload = bincode::serialize(&snapshot).unwrap();
    let mut buf = Vec::new();
    buf.extend_from_slice(HSG_MAGIC);
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    buf.extend_from_slice(&payload);
    std::fs::write(dir.join("legacy.hsg"), &buf).unwrap();

    let st = state_with_dir(&dir);
    let resp = router(st).oneshot(get("/api/models")).await.unwrap();
    let v = body_json(resp).await;
    let legacy = v["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "legacy")
        .expect("legacy model listed");
    assert_eq!(legacy["nodes"], g.node_count());
    assert_eq!(legacy["edges"], g.edge_count());
}

#[test]
fn m8_t9_complete_sentence_prompt_is_not_continued_with_an_unrelated_sentence() {
    let engine = Engine::<32>::new(0x4D38_0009);
    ingest_text(&engine.graph, STARTER_CORPUS, &IngestConfig::default());
    let cfg = hsg_engine::ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 8,
        ..Default::default()
    };
    // A prompt that already ends a sentence is complete: it must not guess the
    // next sentence ("a city in Rust" / "Bob owns a blue bike").
    for prompt in [
        "Alice owns a red car.",
        "Bob owns a blue bike.",
        "The Earth orbits the Sun once a year.",
    ] {
        let (answer, trace) = engine.think(prompt, &cfg);
        assert_eq!(answer, "", "complete prompt {prompt:?} should have no continuation");
        assert!(trace.complete_sentence, "{prompt:?} should be flagged complete");
    }
    // Dropping the terminator asks for the next token again.
    let (answer, trace) = engine.think("Alice owns a red car", &cfg);
    assert!(answer.starts_with('.'), "without the period it should predict '.', got {answer:?}");
    assert!(!trace.complete_sentence);
    let (answer, _) = engine.think("Alice owns a red", &cfg);
    assert!(answer.starts_with("car"), "mid-sentence recall still works: {answer:?}");
    // Symbolic triggers still win even when the prompt ends in '?'.
    let (answer, _) = engine.think("what is 12 * 7?", &cfg);
    assert_eq!(answer, "84");
}

#[tokio::test]
async fn m8_t10_complete_sentence_prompt_returns_a_hint() {
    let dir = tmp_dir("complete");
    let st = state_with_dir(&dir);
    router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    let resp = router(st.clone())
        .oneshot(post("/api/think", serde_json::json!({ "prompt": "Alice owns a red car." })))
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert_eq!(v["answer"], "");
    assert_eq!(v["trace"]["complete_sentence"], true);
    let hint = v["hint"].as_str().unwrap_or("");
    assert!(hint.contains("complete sentence"), "hint should explain: {hint:?}");
    assert!(v["empty"].is_null(), "a trained model is not empty");
}

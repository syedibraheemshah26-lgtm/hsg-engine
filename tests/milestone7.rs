//! Milestone 7 acceptance tests: one-button training on the dashboard.
//!
//! Pressing "Train now" with no input must train on the built-in starter
//! corpus with the recommended defaults (consolidate + dream on), run as a
//! background job, persist the model, and leave a model that can answer a
//! prompt.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::server::{router, AppState};
use hsg_engine::{Engine, ThinkConfig};
use hsg_engine::starter::STARTER_CORPUS;
use http_body_util::BodyExt;
use std::sync::Arc;
use tower::ServiceExt;

fn state_with_dir(dir: &std::path::Path) -> Arc<AppState<32>> {
    Arc::new(
        AppState::new(Engine::<32>::new(0x4D37_0001), 256 * 1024 * 1024, "default")
            .with_models_dir(dir)
            .with_model("default"),
    )
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "hsg-m7-{}-{}-{}",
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

/// Poll /api/job until the job leaves the running state; returns the final
/// snapshot.
async fn wait_for_job(st: &Arc<AppState<32>>) -> serde_json::Value {
    for _ in 0..1200 {
        let resp = router(st.clone()).oneshot(get("/api/job")).await.unwrap();
        let v = body_json(resp).await;
        if v["phase"] == "done" || v["phase"] == "error" {
            return v;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!("job did not finish");
}

#[tokio::test]
async fn m7_t1_empty_train_start_uses_the_starter_corpus_with_best_defaults() {
    let dir = tmp_dir("oneclick");
    let st = state_with_dir(&dir);
    // Exactly what the "Train now" button sends: no fields at all.
    let resp = router(st.clone())
        .oneshot(post("/api/train/start", serde_json::json!({})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["kind"], "train");
    assert!(
        v["label"].as_str().unwrap_or("").contains("starter corpus"),
        "label should say what it trains on: {v:?}"
    );

    let done = wait_for_job(&st).await;
    assert_eq!(done["phase"], "done", "got {done:?}");
    let r = &done["result"];
    assert!(r["tokens"].as_u64().unwrap() > 0, "got {done:?}");
    assert!(r["nodes"].as_u64().unwrap() > 0, "got {done:?}");
    assert!(r["edges"].as_u64().unwrap() > 0, "got {done:?}");
    // Recommended defaults: consolidate + dream both ran.
    assert!(
        r["consolidated"].as_u64().unwrap() > 0,
        "consolidate should be on by default: {done:?}"
    );
    assert!(
        r["dream_bridges"].as_u64().unwrap() > 0,
        "dream should be on by default: {done:?}"
    );
    // Autosave persisted the trained model.
    assert!(dir.join("default.hsg").exists());
}

#[tokio::test]
async fn m7_t2_one_click_training_leaves_a_model_that_answers() {
    let dir = tmp_dir("answers");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post("/api/train/start", serde_json::json!({})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(wait_for_job(&st).await["phase"], "done");

    let resp = router(st.clone())
        .oneshot(post(
            "/api/think",
            serde_json::json!({ "prompt": "Alice owns a red", "thinking_steps": 0 }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(
        v["answer"].as_str().unwrap_or("").starts_with("car"),
        "starter corpus should teach 'Alice owns a red car': {v:?}"
    );
}

#[tokio::test]
async fn m7_t3_own_text_still_wins_over_the_starter_corpus() {
    let dir = tmp_dir("own");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post(
            "/api/train/start",
            serde_json::json!({ "text": "Zebras have black and white stripes." }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(
        v["label"].as_str().unwrap_or("").contains("pasted text"),
        "explicit text must not be replaced by the starter corpus: {v:?}"
    );
    let done = wait_for_job(&st).await;
    assert_eq!(done["phase"], "done", "got {done:?}");
    assert!(done["result"]["tokens"].as_u64().unwrap() > 0);

    // The starter corpus was not trained, so its facts are absent.
    let resp = router(st.clone())
        .oneshot(post(
            "/api/think",
            serde_json::json!({ "prompt": "Alice owns a red", "thinking_steps": 0 }),
        ))
        .await
        .unwrap();
    let v = body_json(resp).await;
    assert!(
        !v["answer"].as_str().unwrap_or("").contains("car"),
        "starter facts should not leak into own-text training: {v:?}"
    );
}

#[tokio::test]
async fn m7_t4_train_start_can_opt_out_of_consolidate_and_dream() {
    let dir = tmp_dir("optout");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post(
            "/api/train/start",
            serde_json::json!({ "consolidate": false, "dream": false }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let done = wait_for_job(&st).await;
    assert_eq!(done["phase"], "done", "got {done:?}");
    assert_eq!(done["result"]["consolidated"], 0, "got {done:?}");
    assert_eq!(done["result"]["dream_bridges"], 0, "got {done:?}");
    assert!(done["result"]["nodes"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn m7_t5_sync_train_endpoint_keeps_its_explicit_flags() {
    // /api/train stays opt-in for consolidate/dream so existing callers and
    // tests see exactly the behaviour they asked for.
    let dir = tmp_dir("sync");
    let st = state_with_dir(&dir);
    let resp = router(st.clone())
        .oneshot(post(
            "/api/train",
            serde_json::json!({ "text": "Alice owns a red car. Bob owns a blue bike." }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["consolidated"], 0, "got {v:?}");
    assert_eq!(v["dream_bridges"], 0, "got {v:?}");
}

#[test]
fn m7_t6_starter_corpus_is_small_and_self_consistent() {
    // Guardrails on the shipped corpus: enough to be useful, small enough to
    // keep recall sharp, and no duplicate lines.
    let lines: Vec<&str> = STARTER_CORPUS.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert!(lines.len() >= 15, "starter corpus too small: {}", lines.len());
    assert!(lines.len() <= 30, "starter corpus too large, recall will degrade: {}", lines.len());
    let mut seen = std::collections::HashSet::new();
    for l in &lines {
        assert!(seen.insert(*l), "duplicate starter line: {l}");
        assert!(l.ends_with('.'), "starter line should be a sentence: {l}");
    }
}

#[test]
fn m7_t7_short_prompts_hit_their_sentence_context_node() {
    // Context keys are sentence-local, so a prompt shorter than the 8-token
    // window still matches the node built from that sentence (previously it
    // missed and fell back to last-token chaining).
    let engine = Engine::<32>::new(0x4853_472D_454E_4749);
    let cfg = IngestConfig { threads: 0, chunk_tokens: 2048 };
    ingest_text(&engine.graph, STARTER_CORPUS, &cfg);
    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 8,
        ..Default::default()
    };
    for (prompt, expected) in [
        ("Alice owns a", "red"),
        ("Alice owns a red", "car"),
        ("Bob owns a blue", "bike"),
        ("Paris is a city in", "France"),
        ("A triangle has exactly", "three"),
        ("Seven is a prime", "number"),
    ] {
        let (answer, trace) = engine.think(prompt, &think);
        assert!(
            answer.starts_with(expected),
            "{prompt:?} -> expected {expected:?}, got {answer:?}"
        );
        let hit_ctx = trace.hops.first().map(|h| {
            h.activated
                .iter()
                .any(|(_, label, _)| label.starts_with("ctx#"))
        });
        assert_eq!(hit_ctx, Some(true), "{prompt:?} should match a context node");
    }
}

#[test]
fn m7_t8_context_resets_at_sentence_breaks() {
    // A context node is keyed on the current sentence only: the same prompt
    // must resolve to the same node regardless of what sentence preceded it,
    // and a number token that absorbed its period ("8080.") ends the sentence.
    let engine = Engine::<32>::new(7);
    engine.train_text(
        "The dashboard listens on port 8080. Alice owns a red car. Bob owns a blue bike.",
    );
    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 6,
        ..Default::default()
    };
    assert!(engine.think("Alice owns a red", &think).0.starts_with("car"));
    assert!(engine.think("Bob owns a blue", &think).0.starts_with("bike"));
    // The absorbed-period token still ends the sentence, so "Alice" starts a
    // fresh context rather than inheriting "port 8080.".
    assert!(hsg_engine::graph::ends_sentence("8080."));
    assert!(hsg_engine::graph::ends_sentence("."));
    assert!(!hsg_engine::graph::ends_sentence("car"));
}
#[test]
fn m7_t9_cross_sentence_prompt_uses_the_preceding_sentence() {
    // Training indexes both fingerprints: a prompt that spans a sentence break
    // keys on the full window, so the preceding sentence disambiguates two
    // sentences that share the same wording.
    let engine = Engine::<32>::new(0x4853_472D_454E_4749);
    let cfg = IngestConfig { threads: 0, chunk_tokens: 2048 };
    ingest_text(
        &engine.graph,
        "Alice owns a red car. The door is locked.\nBob owns a blue bike. The door is open.\n",
        &cfg,
    );
    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 6,
        ..Default::default()
    };
    assert_eq!(engine.think("The door is", &think).0, "locked.");
    assert_eq!(engine.think("Alice owns a red car. The door is", &think).0, "locked.");
    assert_eq!(engine.think("Bob owns a blue bike. The door is", &think).0, "open.");
    // Short prompts inside a sentence keep using the sentence-local key.
    assert!(engine.think("Alice owns a", &think).0.starts_with("red"));
    assert!(engine.think("Bob owns a blue", &think).0.starts_with("bike"));
}
#[test]
fn m7_t10_cooccurrence_stops_at_absorbed_period_tokens() {
    let engine = Engine::<32>::new(7);
    engine.train_text(
        "The dashboard listens on port 8080. Alice owns a red car.",
    );
    let port = *engine.graph.token_map.get("port").unwrap();
    let num = *engine.graph.token_map.get("8080.").unwrap();
    let alice = *engine.graph.token_map.get("Alice").unwrap();
    let observed = hsg_engine::graph::EdgeType::Observed;
    // "port" still co-occurs with the number token that carries the period ...
    assert!(engine.graph.edge_weight(port, num, observed) > 0);
    // ... but the next sentence does not co-occur across that break.
    assert_eq!(engine.graph.edge_weight(num, alice, observed), 0);
}
#[test]
fn m7_t11_punctuation_only_prompt_does_not_match_a_context_node() {
    let engine = Engine::<32>::new(7);
    engine.train_text("Alice owns a red car.");
    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 6,
        ..Default::default()
    };
    let (_, trace) = engine.think(".", &think);
    assert!(trace.hops.is_empty(), "punctuation prompt should not hit a context node");
}

#[test]
fn m7_t12_context_compaction_drops_only_redundant_duplicates() {
    // Cross-sentence context keys that merely duplicate a sentence-local node
    // (same single successor) are dropped; the disambiguating keys a
    // cross-sentence prompt relies on are kept.
    let engine = Engine::<32>::new(0x4853_472D_454E_4749);
    let cfg = IngestConfig { threads: 0, chunk_tokens: 2048 };
    ingest_text(
        &engine.graph,
        "Alice owns a red car. The door is locked.\nBob owns a blue bike. The door is open.\n",
        &cfg,
    );
    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 6,
        ..Default::default()
    };
    let ctx_before = engine.graph.node_depth_counts()[1];
    let (removed, _edges) = engine.graph.compact_context_nodes();
    let ctx_after = engine.graph.node_depth_counts()[1];
    assert!(removed > 0, "expected redundant context nodes to be dropped");
    assert_eq!(ctx_after, ctx_before - removed);
    // Recall is unchanged: short prompts hit the sentence node and
    // cross-sentence prompts still use the preceding sentence.
    assert_eq!(engine.think("The door is", &think).0, "locked.");
    assert_eq!(engine.think("Alice owns a red car. The door is", &think).0, "locked.");
    assert_eq!(engine.think("Bob owns a blue bike. The door is", &think).0, "open.");
    assert!(engine.think("Alice owns a", &think).0.starts_with("red"));
    assert!(engine.think("Bob owns a blue", &think).0.starts_with("bike"));
}

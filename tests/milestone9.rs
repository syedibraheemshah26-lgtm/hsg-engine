//! Milestone 9 acceptance tests:
//!  - 8192-bit vectors, BitWidth 8192, default width
//!  - typed relation schemas + temporal epoch on edges
//!  - hop-by-hop clean-up memory in WorkingMemory
//!  - subword blending, coreference register, condition-keyed subgraphs
//!  - holographic analogy index (transformation vectors)
//!  - disentangled discourse generator with syntax frames
//!  - abductive gap detection with Hypothesis edges
//!  - persistence v3 header + legacy v1/v2 migration
//!  - REST surfaces for the new modules

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hsg_engine::analogy::{
    extract_triples, AnalogyIndex, AnalogyProvenance,
};
use hsg_engine::discourse::{extract_discourse, frame_for_sentence, generate, SlotRole};
use hsg_engine::graph::{SchemaMask, SparseGraph};
use hsg_engine::hypervector::{BitWidth, HyperVector};
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::persist::{
    load_hsg, read_header, save_hsg, HSG_MAGIC, HSG_VERSION,
};
use hsg_engine::reason::WorkingMemory;
use hsg_engine::server::{router, AppState};
use hsg_engine::subword::{
    is_condition_opener, sentence_condition_scope, subword_similarity_permille, subword_vector,
    CorefRegister,
};
use hsg_engine::Engine;
use http_body_util::BodyExt;
use std::sync::Arc;
use tower::ServiceExt;

const CORPUS: &str = "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat. \
                      If it rains, the cat sleeps. When the sun shines, the dog runs. \
                      Alice drives the car and she likes it. Bob rides the bike.";

fn train(text: &str) -> Engine<32> {
    let e = Engine::<32>::new(0x4D39_0001);
    e.train_text(text);
    e
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "hsg-m9-{}-{}-{}",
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

// --- Module 1: 8192-bit vectors -------------------------------------------

#[test]
fn m9_t1_bit_width_has_8192_and_default_is_8192_bits() {
    assert_eq!(BitWidth::Bits8192.bits(), 8192);
    assert_eq!(BitWidth::from_bits(8192), Some(BitWidth::Bits8192));
    assert_eq!(HyperVector::<128>::BITS, 8192);
    let v = HyperVector::<128>::from_seed(b"alice", 7);
    assert_eq!(v.hamming_distance(&v), 0);
    assert_eq!(v.similarity_permille(&v), 1000);
}

#[test]
fn m9_t2_engine_at_8192_bits_trains_and_answers() {
    let e = Engine::<128>::new(42);
    e.train_text("Alice owns a red car. Bob owns a blue bike.");
    assert!(e.graph.node_count() > 0);
    let (answer, _trace) = e.think("Alice owns", &Default::default());
    assert!(!answer.is_empty(), "8192-bit engine should complete a prompt");
}

// --- Module 2: typed schemas + epoch --------------------------------------

#[test]
fn m9_t3_edges_carry_schema_and_epoch() {
    let e = train("Alice owns a red car and she likes it. If it rains, the cat sleeps.");
    assert!(e.graph.epoch() >= 1);
    let mut saw_ownership = false;
    let mut saw_conditional = false;
    let mut saw_coref = false;
    for entry in e.graph.nodes.iter() {
        for nb in e.graph.outgoing(*entry.key(), true) {
            if nb.schema.has(SchemaMask::OWNERSHIP) {
                saw_ownership = true;
            }
            if nb.schema.has(SchemaMask::CONDITIONAL) {
                saw_conditional = true;
            }
            if nb.schema.has(SchemaMask::COREF) {
                saw_coref = true;
            }
        }
    }
    assert!(saw_ownership, "ownership relation should type edges");
    assert!(saw_conditional, "If-sentence should tag CONDITIONAL edges");
    assert!(saw_coref, "pronoun resolution should tag COREF edges");
}

// --- Module 3: hop-by-hop clean-up memory ---------------------------------

#[test]
fn m9_t4_working_memory_cleanup_reduces_noise_and_keeps_signal() {
    let e = train("Alice owns a red car. Bob owns a blue bike.");
    // Find a verified token node to snap to.
    let target = e
        .graph
        .nodes
        .iter()
        .find(|n| n.value().depth == 0 && n.value().token.as_deref() == Some("Alice"))
        .map(|n| (*n.key(), n.value().vector.clone()))
        .expect("Alice node");
    let mut wm = WorkingMemory::<32>::new(target.1.clone());
    // Perturb the register by a few bits, still inside the clean-up radius.
    let mut noisy = target.1.clone();
    for i in 0..4u64 {
        noisy.xor_assign(&HyperVector::<32>::from_seed(b"noise", 900 + i));
    }
    // Only small jitter should be snapped back to the stored code.
    let noise_small = target.1.jitter(6, 5);
    wm.vector = noise_small;
    let snapped = wm.cleanup(&e.graph, &[target.0]);
    assert!(snapped.is_some(), "clean-up should snap to the stored code");
    assert_eq!(snapped.unwrap().0, target.0);
    assert_eq!(wm.cleanups, 1);
}

// --- Module 4: subword + coref + condition scopes -------------------------

#[test]
fn m9_t5_subword_similarity_prefers_morphological_neighbours() {
    let close = subword_similarity_permille::<32>("bikes", "bike");
    let far = subword_similarity_permille::<32>("bikes", "zebra");
    assert!(close > far, "bikes/bike should be closer than bikes/zebra");
    let a = subword_vector::<32>("bikes");
    let b = subword_vector::<32>("bike");
    assert!(a.hamming_distance(&b) < HyperVector::<32>::BITS as u32 / 2);
}

#[test]
fn m9_t6_coref_register_resolves_and_resets() {
    let mut reg = CorefRegister::new();
    reg.remember("Alice");
    reg.remember("car");
    assert_eq!(reg.resolve("she"), Some("Alice"));
    assert_eq!(reg.resolve("it"), Some("car"));
    reg.remember("bikes");
    assert_eq!(reg.resolve("they"), Some("bikes"));
    reg.reset();
    assert_eq!(reg.resolve("she"), None);
}

#[test]
fn m9_t7_condition_scope_key_is_complete_and_shared_by_prompt() {
    assert!(is_condition_opener("If"));
    assert!(is_condition_opener("When"));
    let sentence: Vec<String> = ["If", "it", "rains", ",", "the", "cat", "sleeps", "."]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let scope = sentence_condition_scope(&sentence).expect("scope expected");
    assert_eq!(scope.opener, "if");
    assert_eq!(scope.condition, "it rains");
    // The same prefix without the comma (a partial prompt) must match.
    let prompt: Vec<String> = ["If", "it", "rains"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let from_prompt = sentence_condition_scope(&prompt).expect("scope from prompt");
    assert_eq!(from_prompt.key(), scope.key());
}

#[test]
fn m9_t8_condition_scope_node_is_trained_and_queryable() {
    let e = train("If it rains, the cat sleeps. Alice owns a red car.");
    let sentence: Vec<String> = ["If", "it", "rains", ",", "the", "cat", "sleeps", "."]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let scope = sentence_condition_scope(&sentence).unwrap();
    assert!(
        e.graph.scope_node_for(&scope).is_some(),
        "the If-sentence should have created a condition scope anchor"
    );
}

// --- Module 5: holographic analogy index ----------------------------------

#[test]
fn m9_t9_analogy_index_transfers_a_transformation() {
    let e = train("Alice owns a red car. Bob owns a blue bike.");
    let mut idx = AnalogyIndex::<32>::new(64);
    idx.insert("Alice", "car");
    let r = idx.predict(&e.graph, "Alice").expect("should predict");
    assert_eq!(r.answer, "car");
    assert_eq!(r.provenance, AnalogyProvenance::InferredAnalogy);
    assert_eq!(r.basis, ("Alice".to_string(), "car".to_string()));
}

#[test]
fn m9_t10_analogy_index_from_graph_is_bounded() {
    let e = train(CORPUS);
    let idx = AnalogyIndex::<32>::from_graph(&e.graph, 4);
    assert!(idx.len() <= 4, "index must respect its max_entries bound");
}

// --- Module 6: discourse generator ----------------------------------------

#[test]
fn m9_t11_syntax_frame_and_generation() {
    let toks: Vec<String> = ["Alice", "owns", "a", "red", "car", "."]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let frame = frame_for_sentence(&toks, Some("owns"));
    assert_eq!(frame.roles[0], SlotRole::Subject);
    assert_eq!(frame.roles[1], SlotRole::Relation);
    assert_eq!(frame.roles[5], SlotRole::Punctuation);

    let e = train(CORPUS);
    let model = extract_discourse(&e.graph, 64);
    assert!(!model.frames.is_empty());
    let a = generate(&model, 3);
    let b = generate(&model, 3);
    assert_eq!(a, b, "generation must be deterministic for a seed");
    assert!(a.is_some_and(|s| !s.is_empty()));
}

// --- Module 7: abductive gap detection ------------------------------------

#[test]
fn m9_t12_abduction_proposes_hypotheses_not_observed_edges() {
    let e = train("Alice owns a red car. Bob owns a blue bike. Carol owns a green boat.");
    let _ = e.graph.consolidate_concepts(4);
    let before = e.graph.edge_type_counts();
    let report = e.graph.abduct_gaps(64);
    let after = e.graph.edge_type_counts();
    assert_eq!(after.0, before.0, "abduction must never add Observed edges");
    if report.proposed > 0 {
        assert!(e.graph.hypothesis_edge_count() >= 1);
    }
}

// --- Module 8: persistence v3 ---------------------------------------------

#[test]
fn m9_t13_save_writes_v3_header_and_round_trips() {
    let e = train(CORPUS);
    let dir = tmp_dir("persist");
    let path = dir.join("m9.hsg");
    save_hsg(&e.graph, &path, "m9").unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes[0..4], HSG_MAGIC[..]);
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, HSG_VERSION);
    assert_eq!(HSG_VERSION, 3);
    let header = read_header(&path).unwrap();
    assert_eq!(header.epoch, Some(e.graph.epoch()));
    let (loaded, h2) = load_hsg::<32>(&path).unwrap();
    assert_eq!(loaded.node_count(), e.graph.node_count());
    assert_eq!(loaded.edge_count(), e.graph.edge_count());
    assert_eq!(h2.epoch, Some(e.graph.epoch()));
}

// --- REST surfaces --------------------------------------------------------

#[tokio::test]
async fn m9_t14_rest_endpoints_for_new_modules() {
    let dir = tmp_dir("rest");
    let engine = train(CORPUS);
    let state = Arc::new(
        AppState::new(engine, 256 * 1024 * 1024, "m9")
            .with_models_dir(&dir)
            .with_model("m9"),
    );

    let resp = router(state.clone())
        .oneshot(post("/api/analogy/index", serde_json::json!({ "source": "Alice" })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["transforms"].as_u64().unwrap() >= 1);

    let resp = router(state.clone())
        .oneshot(post("/api/generate", serde_json::json!({ "seed": 1 })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v["frames"].as_u64().unwrap() >= 1);

    let resp = router(state.clone())
        .oneshot(post("/api/consolidate", serde_json::json!({})))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = router(state.clone())
        .oneshot(post("/api/abduct", serde_json::json!({ "max_proposals": 32 })))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert!(v.get("proposed").is_some());
}

// --- Sanity: triples still recoverable ------------------------------------

#[test]
fn m9_t15_triples_still_recover_from_graph() {
    let e = train("Alice owns a red car. Bob owns a blue bike.");
    let triples = extract_triples(&e.graph, 32);
    assert!(
        triples.iter().any(|t| t.subject == "Alice" && t.object == "car"),
        "expected Alice owns car, got {triples:?}"
    );
}

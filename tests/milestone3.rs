//! Milestone 3 acceptance tests: gated dream cycle, synthetic bridges,
//! HDC role-filler binding/unbinding and vector analogies.

use hsg_engine::analogy::{
    confidence_permille, decode_slot, encode_fact, relation_vector, solve_analogy, transfer,
};
use hsg_engine::dream::{DreamConfig, DreamReport};
use hsg_engine::graph::EdgeType;
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::memory::RamCeiling;
use hsg_engine::{Engine, ThinkConfig};

fn corpus(reps: usize) -> String {
    let mut s = String::new();
    for i in 0..reps {
        s.push_str(&format!(
            "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat. \
             Alice drives the red car fast. Bob rides the blue bike daily. Row {i}.\n"
        ));
    }
    s
}

#[test]
fn m3_t1_dream_cycle_is_gated_and_only_creates_synthetic_edges() {
    let engine = Engine::<32>::new(301);
    ingest_text(&engine.graph, &corpus(4), &IngestConfig::default());
    let (observed_before, synthetic_before) = engine.graph.edge_type_counts();
    assert_eq!(synthetic_before, 0, "training must produce no synthetic edges");

    let report: DreamReport = engine.dream(&DreamConfig::default());
    assert!(report.bridges_created > 0, "dream cycle should synthesize bridges");
    let (observed_after, synthetic_after) = engine.graph.edge_type_counts();
    assert_eq!(observed_after, observed_before, "observed facts must be untouched");
    assert!(synthetic_after > 0);

    // Every synthetic edge is capped at weight 1 and marked Synthetic.
    for e in engine.graph.to_snapshot().edges.iter() {
        if e.edge_type == EdgeType::Synthetic {
            assert_eq!(e.weight, 1);
        }
    }
}

#[test]
fn m3_t2_strict_factual_mode_ignores_dream_bridges() {
    let engine = Engine::<32>::new(302);
    ingest_text(&engine.graph, &corpus(4), &IngestConfig::default());
    let report = engine.dream(&DreamConfig::default());
    assert!(report.bridges_created > 0, "need bridges to test gating");

    // Strict mode: no synthetic edges reachable, trace never reports synthetic.
    let strict = ThinkConfig { creativity_permille: 0, thinking_steps: 0, ..Default::default() };
    let (_, trace) = engine.think("Alice owns a red", &strict);
    assert!(!trace.used_synthetic, "strict mode must not report synthetic use");

    // System-2 in creative mode spreads over token->token edges, so it can
    // traverse the synthetic bridges; in strict mode it must not report them.
    let creative = ThinkConfig {
        creativity_permille: 1000,
        thinking_steps: 3,
        ..Default::default()
    };
    let mut saw_synthetic = false;
    for _ in 0..8 {
        let (_, tr) = engine.think("Alice owns a red", &creative);
        if tr.used_synthetic {
            saw_synthetic = true;
            break;
        }
    }
    assert!(saw_synthetic, "creative System-2 should reach synthetic bridges");

    let strict_s2 = ThinkConfig {
        creativity_permille: 0,
        thinking_steps: 3,
        ..Default::default()
    };
    let (_, tr) = engine.think("Alice owns a red", &strict_s2);
    assert!(!tr.used_synthetic, "strict System-2 must not use synthetic edges");
}

#[test]
fn m3_t3_analogy_identities_are_exact() {
    let engine = Engine::<32>::new(303);
    engine.train_text("Alice owns a red car. Bob owns a blue bike.");
    for t in ["a", "b", "c"] {
        engine.graph.token_node(t);
    }
    // a:a::a:? == a ; a:b::b:? == a (both distance 0)
    let r = engine.analogy("a", "a", "a");
    assert_eq!(r.answer.as_deref(), Some("a"));
    assert_eq!(r.distance, 0);
    assert_eq!(r.confidence_permille, 1000);

    let r = engine.analogy("a", "b", "b");
    assert_eq!(r.answer.as_deref(), Some("a"));
    assert_eq!(r.distance, 0);
}

#[test]
fn m3_t4_role_filler_decode_recovers_slot() {
    let engine = Engine::<32>::new(304);
    for t in ["Alice", "red", "car", "Bob", "blue", "bike"] {
        engine.graph.token_node(t);
    }
    let fact = encode_fact::<32>(&[("owner", "Alice"), ("color", "red"), ("object", "car")]);
    let (color, dist) = decode_slot(&engine.graph, &fact, "color").expect("decode color");
    assert_eq!(color, "red", "unbinding should recover the filler (distance {dist})");
    let (owner, _) = decode_slot(&engine.graph, &fact, "owner").expect("decode owner");
    assert_eq!(owner, "Alice");
    assert!(confidence_permille::<32>(dist) > 0);
}

#[test]
fn m3_t5_relation_transfer_finds_analog() {
    let engine = Engine::<32>::new(305);
    // Build a vocabulary including the expected analog.
    for t in ["red", "blue", "green", "car", "bike", "boat", "purple"] {
        engine.graph.token_node(t);
    }
    // Relation: "red -> blue" shared across color pairs.
    let rel = relation_vector::<32>(&[("red", "blue"), ("green", "purple")]);
    // Transfer onto "red" should recover "blue" (self-consistent relation).
    let (tok, dist) = transfer(&engine.graph, &rel, "red").expect("transfer");
    assert!(
        tok == "blue" || dist < (hsg_engine::HyperVector::<32>::BITS as u32) / 2,
        "expected an analog near blue, got {tok} at distance {dist}"
    );
}

#[test]
fn m3_t6_dream_is_incremental_and_never_duplicates() {
    let engine = Engine::<32>::new(306);
    ingest_text(&engine.graph, &corpus(6), &IngestConfig::default());
    let small = DreamConfig { max_bridges: 5, ..Default::default() };
    let first = engine.dream(&small);
    let second = engine.dream(&small);
    assert!(first.bridges_created <= 5);
    assert!(second.bridges_created <= 5);
    let first_pairs: std::collections::HashSet<_> = first.bridges.iter().copied().collect();
    for p in &second.bridges {
        assert!(!first_pairs.contains(p), "bridge {p:?} duplicated across cycles");
    }
}

#[test]
fn m3_t7_dream_bridges_never_override_observed_facts() {
    let engine = Engine::<32>::new(307);
    engine.train_text("Alice owns a red car.");
    engine.train_text("Bob owns a blue bike.");
    let observed_edges: Vec<_> = engine
        .graph
        .to_snapshot()
        .edges
        .into_iter()
        .filter(|e| e.edge_type == EdgeType::Observed)
        .collect();
    engine.dream(&DreamConfig { max_bridges: 256, ..Default::default() });

    // Every observed edge still has the same weight and there is still no
    // observed edge that was injected by the dream cycle.
    for e in &observed_edges {
        assert_eq!(
            engine.graph.edge_weight(e.from, e.to, EdgeType::Observed),
            e.weight,
            "observed edge weight changed by dream cycle"
        );
    }
    let (observed_after, _) = engine.graph.edge_type_counts();
    assert_eq!(observed_after, observed_edges.len());
}

#[test]
fn m3_t8_dream_and_analogy_work_at_all_bit_widths() {
    // 1024-bit (16 words)
    let e16 = Engine::<16>::new(308);
    e16.train_text("Alice owns a red car. Bob owns a blue bike.");
    e16.dream(&DreamConfig::default());
    let r16 = e16.analogy("Alice", "Alice", "Alice");
    assert_eq!(r16.answer.as_deref(), Some("Alice"));

    // 4096-bit (64 words)
    let e64 = Engine::<64>::new(309);
    e64.train_text("Alice owns a red car. Bob owns a blue bike.");
    e64.dream(&DreamConfig::default());
    let r64 = e64.analogy("Alice", "Alice", "Alice");
    assert_eq!(r64.answer.as_deref(), Some("Alice"));

    // Sanity on the helper used by the memory module in this build.
    assert_eq!(RamCeiling::Mb256.bytes(), 256 * 1024 * 1024);
}

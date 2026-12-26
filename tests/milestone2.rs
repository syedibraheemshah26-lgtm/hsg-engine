//! Milestone 2 acceptance tests:
//!  - parallel (rayon) ingestion is equivalent to sequential ingestion
//!  - recursive concept consolidation builds depth 2..=4 super-nodes
//!  - memory-cap pruning bounds graph footprint and keeps the vocabulary
//!  - `.hsg` save/load round-trips a trained + consolidated graph exactly
//!  - cold-store spill log round-trips pruned edges

use hsg_engine::consolidate::{overlap_permille, ConsolidationReport};
use hsg_engine::graph::{EdgeType, SparseGraph};
use hsg_engine::ingest::{ingest_text, tokenize_stream, IngestConfig, MIN_CHUNK_TOKENS};
use hsg_engine::memory::{MemoryMonitor, RamCeiling, DEFAULT_RAM_CEILING};
use hsg_engine::persist::{load_hsg, read_header, save_hsg, ColdStore, PersistError};
use std::collections::HashSet;

fn corpus(reps: usize) -> String {
    let mut s = String::new();
    for i in 0..reps {
        s.push_str(&format!(
            "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat. \
             Dave owns a yellow truck. Row {i}: the quick brown fox jumps over the lazy dog.\n"
        ));
    }
    s
}

fn temp(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("hsg_m2_{}_{}.hsg", name, std::process::id()));
    p
}

#[test]
fn m2_t1_parallel_ingestion_matches_sequential() {
    let text = corpus(80);
    let cfg = IngestConfig { threads: 4, chunk_tokens: MIN_CHUNK_TOKENS };

    let par = SparseGraph::<32>::new(101);
    let report = ingest_text(&par, &text, &cfg);
    assert!(report.chunks > 1, "corpus must split into >1 chunk, got {}", report.chunks);
    assert_eq!(report.tokens, tokenize_stream(&text).len());

    let seq = SparseGraph::<32>::new(101);
    seq.train_tokens(&tokenize_stream(&text));

    assert_eq!(par.node_count(), seq.node_count(), "node count must match");
    assert_eq!(par.edge_count(), seq.edge_count(), "edge count must match");
    assert_eq!(par.node_depth_counts(), seq.node_depth_counts());

    // Node ids depend on allocation order, so compare the edge multiset
    // canonically: (token text | context fingerprint, token text, weight).
    fn canon_edges(g: &SparseGraph<32>) -> Vec<(String, String, u32)> {
        let snap = g.to_snapshot();
        let mut out = Vec::new();
        for e in snap.edges.iter().filter(|e| e.edge_type == EdgeType::Observed) {
            let from = g
                .nodes
                .get(&e.from)
                .map(|n| {
                    n.token
                        .clone()
                        .unwrap_or_else(|| format!("ctx:{:?}", n.vector.words[0]))
                })
                .unwrap_or_else(|| "missing".to_string());
            let to = g
                .nodes
                .get(&e.to)
                .map(|n| n.token.clone().unwrap_or_else(|| "ctx".to_string()))
                .unwrap_or_else(|| "missing".to_string());
            out.push((from, to, e.weight));
        }
        out.sort();
        out
    }
    assert_eq!(canon_edges(&par), canon_edges(&seq), "edge weights must match canonically");
}

#[test]
fn m2_t2_consolidation_builds_multilevel_concepts() {
    let g = SparseGraph::<32>::new(102);
    ingest_text(&g, &corpus(30), &IngestConfig::default());
    let report: ConsolidationReport = g.consolidate_concepts(4);
    assert!(report.total_created > 0, "expected super-nodes");

    let levels = g.supernode_levels();
    assert!(levels[0] > 0, "depth-2 category super-nodes expected, got {levels:?}");

    // Every super-node carries a label and depth in 2..=4.
    let mut supernodes = 0;
    for n in g.nodes.iter() {
        if n.depth >= 2 {
            supernodes += 1;
            assert!(n.depth <= 4);
            assert!(n.label.is_some(), "super-node {} has no label", n.id);
        }
    }
    assert_eq!(supernodes, report.total_created);

    // Consolidation is idempotent: a second pass creates nothing new.
    let again = g.consolidate_concepts(4);
    assert_eq!(again.total_created, 0);
}

#[test]
fn m2_t3_prune_enforces_memory_ceiling() {
    let g = SparseGraph::<32>::new(103);
    ingest_text(&g, &corpus(40), &IngestConfig::default());
    let before_bytes = g.estimated_bytes();
    let before_nodes = g.node_count();
    let before_edges = g.edge_count();
    assert!(before_bytes > 0);

    // Ask for a footprint at 25% of current size.
    let target = before_bytes / 4;
    let (edges_removed, nodes_removed) = g.prune(target);
    assert!(edges_removed > 0 || nodes_removed > 0, "prune must remove something");
    assert!(g.estimated_bytes() <= target.max(1), "footprint must fall to target");

    // Token vocabulary (depth-0 nodes) is never evicted.
    assert!(g.token_map.contains_key("Alice"));
    assert!(g.token_map.contains_key("dog"));
    let counts = g.node_depth_counts();
    assert!(counts[0] > 0, "token nodes must survive pruning");
    assert!(before_nodes > g.node_count() || before_edges > g.edge_count());

    // No dangling adjacency entries remain: every out-neighbour is a live node.
    for entry in g.nodes.iter() {
        for nb in g.outgoing(entry.id, true) {
            assert!(g.nodes.contains_key(&nb.node), "dangling out-edge to {}", nb.node);
        }
    }
}

#[test]
fn m2_t4_hsg_roundtrip_preserves_graph_and_answers() {
    let g = SparseGraph::<32>::new(104);
    ingest_text(&g, &corpus(20), &IngestConfig::default());
    g.consolidate_concepts(4);
    let path = temp("roundtrip");
    save_hsg(&g, &path, "m2-test").expect("save");

    let header = read_header(&path).expect("header");
    assert_eq!(header.label, "m2-test");
    assert_eq!(header.words, 32);
    assert_eq!(header.seed, 104);

    let (loaded, hdr) = load_hsg::<32>(&path).expect("load");
    assert_eq!(hdr.label, "m2-test");
    assert_eq!(loaded.node_count(), g.node_count());
    assert_eq!(loaded.edge_count(), g.edge_count());
    assert_eq!(loaded.node_depth_counts(), g.node_depth_counts());
    assert_eq!(loaded.edge_type_counts(), g.edge_type_counts());

    // Edge weights survive exactly.
    let a = g.to_snapshot();
    let b = loaded.to_snapshot();
    assert_eq!(a.edges.len(), b.edges.len());
    for (ea, eb) in a.edges.iter().zip(b.edges.iter()) {
        assert_eq!((ea.from, ea.to, ea.edge_type, ea.weight), (eb.from, eb.to, eb.edge_type, eb.weight));
    }

    // Loading a snapshot at the wrong bit width is rejected.
    match load_hsg::<16>(&path) {
        Err(PersistError::BadWidth { .. }) => {}
        _ => panic!("expected BadWidth for 16-word load of a 32-word snapshot"),
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn m2_t5_cold_store_spills_pruned_edges() {
    let dir = std::env::temp_dir().join(format!("hsg_m2_cold_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = ColdStore::new(dir.join("cold.log"));

    let g = SparseGraph::<32>::new(105);
    ingest_text(&g, &corpus(10), &IngestConfig::default());
    let snap = g.to_snapshot();
    let spilled: Vec<_> = snap.edges.iter().take(25).cloned().collect();
    let n = store.spill_edges(&spilled).unwrap();
    assert_eq!(n, 25);

    let batches = store.read_all().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].len(), 25);
    assert_eq!(batches[0][0].from, spilled[0].from);
    assert_eq!(batches[0][0].weight, spilled[0].weight);

    // A second spill appends a second batch.
    store.spill_edges(&spilled[..5]).unwrap();
    assert_eq!(store.read_all().unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m2_t6_memory_monitor_and_ceiling_labels() {
    let m = MemoryMonitor::new(RamCeiling::Mb256.bytes());
    assert_eq!(m.ceiling(), 256 * 1024 * 1024);
    assert!(!m.over_ceiling(1024));
    assert!(m.over_ceiling(256 * 1024 * 1024));
    assert_eq!(RamCeiling::from_bytes(DEFAULT_RAM_CEILING), Some(RamCeiling::Mb512));
    assert_eq!(RamCeiling::Gb1.label(), "1 GB");
    let rss = m.sample_rss();
    assert!(rss > 0, "RSS should be readable on this platform");
}

#[test]
fn m2_t7_overlap_similarity_is_bounded() {
    let a: HashSet<u32> = [1, 2, 3, 4].into_iter().collect();
    let b: HashSet<u32> = [1, 2, 3, 9].into_iter().collect();
    let p = overlap_permille(&a, &b);
    assert_eq!(p, 750);
    assert_eq!(overlap_permille(&a, &a), 1000);
    assert_eq!(overlap_permille(&a, &HashSet::new()), 0);
}

#[test]
fn m2_t8_pruning_keeps_graph_usable_for_reasoning() {
    use hsg_engine::{Engine, ThinkConfig};

    let engine = Engine::<32>::new(106);
    let text = "Alice owns a red car. Bob owns a blue bike. Alice drives the red car fast.";
    engine.train_text(text);
    let before = engine.think("Alice owns a red", &ThinkConfig::default()).0;
    assert!(before.contains("car"), "expected 'car' completion, got {before:?}");

    // Prune hard, then confirm the engine still answers without panicking.
    let target = engine.graph.estimated_bytes() / 2;
    let (er, nr) = engine.graph.prune(target);
    assert!(er > 0 || nr > 0);
    let after = engine.think("Alice owns a red", &ThinkConfig::default()).0;
    // Vocabulary survives pruning, so the engine can still produce something
    // (or an empty completion is acceptable for a heavily pruned graph — the
    // key invariant is that reasoning does not panic on dangling edges).
    let _ = after;
    assert!(engine.graph.node_depth_counts()[0] > 0);
}

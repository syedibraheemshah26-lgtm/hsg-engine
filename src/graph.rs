//! Self-growing Hebbian sparse graph ("neurogenesis").
//!
//! Nodes start at zero and are allocated on demand: token nodes (depth 0),
//! rolling-context nodes (depth 1) and — after consolidation — abstract
//! super-nodes (depth 2..=4). Edges are directed, integer-weighted, and tagged
//! with a horizon and provenance (Observed facts vs. Synthetic dream bridges).

use crate::hypervector::HyperVector;
use crate::lsh::LshIndex;
use crate::tokenizer::Tokenizer;
use dashmap::DashMap;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

pub type NodeId = u32;

/// Number of preceding tokens folded into a rolling context vector.
pub const CONTEXT_WINDOW: usize = 8;
/// Forward token co-occurrence span (in tokens) for short-range Hebbian edges.
pub const COOCCURRENCE_WINDOW: usize = 8;
/// A context query must land within this Hamming radius to count as a match.
pub fn context_match_radius<const WORDS: usize>() -> u32 {
    (HyperVector::<WORDS>::BITS as u32) / 16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EdgeType {
    /// Edge witnessed directly in training data.
    Observed,
    /// Edge synthesized by the idle dream cycle. Never facts.
    Synthetic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Horizon {
    Immediate,
    ShortRange,
    LongRange,
}

pub struct Node<const WORDS: usize> {
    pub id: NodeId,
    pub vector: HyperVector<WORDS>,
    /// `Some` for token nodes (depth 0).
    pub token: Option<String>,
    /// 0 = token, 1 = context state, 2..=4 = abstract super-node.
    pub depth: u8,
    pub label: Option<String>,
    pub activation: AtomicU32,
    pub last_touch: AtomicU64,
}

pub struct Edge {
    pub weight: AtomicU32,
    pub edge_type: EdgeType,
    pub horizon: Horizon,
}

#[derive(Clone, Debug)]
pub struct Neighbor {
    pub node: NodeId,
    pub weight: u32,
    pub edge_type: EdgeType,
    pub horizon: Horizon,
}

pub struct SparseGraph<const WORDS: usize> {
    pub nodes: DashMap<NodeId, Arc<Node<WORDS>>>,
    /// Exact token string -> token node id.
    pub token_map: DashMap<String, NodeId>,
    /// (from, to, type) -> edge. Same pair can carry both Observed and Synthetic.
    edges: DashMap<(NodeId, NodeId, EdgeType), Edge>,
    out_edges: DashMap<NodeId, Vec<(NodeId, EdgeType, Horizon)>>,
    in_edges: DashMap<NodeId, Vec<(NodeId, EdgeType, Horizon)>>,
    lsh: RwLock<LshIndex<WORDS>>,
    next_id: AtomicU32,
    pub clock: AtomicU64,
    pub seed: u64,
}

impl<const WORDS: usize> SparseGraph<WORDS> {
    pub fn new(seed: u64) -> Self {
        Self {
            nodes: DashMap::new(),
            token_map: DashMap::new(),
            edges: DashMap::new(),
            out_edges: DashMap::new(),
            in_edges: DashMap::new(),
            lsh: RwLock::new(LshIndex::new(seed)),
            next_id: AtomicU32::new(1),
            clock: AtomicU64::new(1),
            seed,
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    fn alloc_node(&self, vector: HyperVector<WORDS>, token: Option<String>, depth: u8) -> NodeId {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let node = Arc::new(Node {
            id,
            vector: vector.clone(),
            token,
            depth,
            label: None,
            activation: AtomicU32::new(1),
            last_touch: AtomicU64::new(self.tick()),
        });
        self.nodes.insert(id, node);
        self.lsh.write().insert(id, &vector);
        id
    }

    /// Get or create the depth-0 node for a token string.
    pub fn token_node(&self, token: &str) -> NodeId {
        if let Some(id) = self.token_map.get(token) {
            return *id;
        }
        let vector = Tokenizer::encode::<WORDS>(token);
        let id = self.alloc_node(vector, Some(token.to_string()), 0);
        self.token_map.insert(token.to_string(), id);
        id
    }

    /// Build the rolled holographic context vector for `context` tokens
    /// (oldest first). Each token is position-bound with permute then bundled.
    pub fn context_vector(&self, context: &[String]) -> HyperVector<WORDS> {
        let start = context.len().saturating_sub(CONTEXT_WINDOW);
        let window = &context[start..];
        let mut parts: Vec<HyperVector<WORDS>> = Vec::with_capacity(window.len());
        for (k, tok) in window.iter().rev().enumerate() {
            let enc = Tokenizer::encode::<WORDS>(tok);
            parts.push(enc.permute(64 * (k + 1)));
        }
        if parts.is_empty() {
            return HyperVector::zero();
        }
        HyperVector::bundle(&parts)
    }

    /// Find the closest existing context node within the match radius, else
    /// allocate a new depth-1 node for this context vector.
    pub fn find_or_create_context(&self, vector: &HyperVector<WORDS>) -> NodeId {
        let radius = context_match_radius::<WORDS>();
        let cands = self.lsh.read().candidates(vector);
        let mut best: Option<(NodeId, u32)> = None;
        for id in cands {
            if let Some(n) = self.nodes.get(&id) {
                if n.depth != 1 {
                    continue;
                }
                let d = vector.hamming_distance(&n.vector);
                if d <= radius && best.map_or(true, |(_, bd)| d < bd) {
                    best = Some((id, d));
                }
            }
        }
        if let Some((id, _)) = best {
            id
        } else {
            self.alloc_node(vector.clone(), None, 1)
        }
    }

    /// Add/increment an edge by `delta`. Returns the new weight.
    pub fn add_edge(&self, from: NodeId, to: NodeId, edge_type: EdgeType, horizon: Horizon) -> u32 {
        self.add_edge_delta(from, to, edge_type, horizon, 1)
    }

    /// Add/increment an edge by an explicit integer `delta` (used for
    /// distance-decayed Hebbian co-occurrence weights).
    pub fn add_edge_delta(
        &self,
        from: NodeId,
        to: NodeId,
        edge_type: EdgeType,
        horizon: Horizon,
        delta: u32,
    ) -> u32 {
        let key = (from, to, edge_type);
        let delta = delta.max(1);
        if let Some(edge) = self.edges.get(&key) {
            edge.weight.fetch_add(delta, Ordering::Relaxed) + delta
        } else {
            self.edges.insert(
                key,
                Edge {
                    weight: AtomicU32::new(delta),
                    edge_type,
                    horizon,
                },
            );
            self.out_edges
                .entry(from)
                .or_default()
                .push((to, edge_type, horizon));
            self.in_edges
                .entry(to)
                .or_default()
                .push((from, edge_type, horizon));
            delta
        }
    }

    pub fn edge_weight(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> u32 {
        self.edges
            .get(&(from, to, edge_type))
            .map(|e| e.weight.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// Outgoing neighbours of `from`, optionally including synthetic edges.
    pub fn outgoing(&self, from: NodeId, allow_synthetic: bool) -> Vec<Neighbor> {
        let Some(keys) = self.out_edges.get(&from) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(keys.len());
        for &(to, edge_type, horizon) in keys.iter() {
            if edge_type == EdgeType::Synthetic && !allow_synthetic {
                continue;
            }
            if let Some(e) = self.edges.get(&(from, to, edge_type)) {
                out.push(Neighbor {
                    node: to,
                    weight: e.weight.load(Ordering::Relaxed),
                    edge_type,
                    horizon,
                });
            }
        }
        out
    }

    pub fn incoming(&self, to: NodeId, allow_synthetic: bool) -> Vec<Neighbor> {
        let Some(keys) = self.in_edges.get(&to) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(keys.len());
        for &(from, edge_type, horizon) in keys.iter() {
            if edge_type == EdgeType::Synthetic && !allow_synthetic {
                continue;
            }
            if let Some(e) = self.edges.get(&(from, to, edge_type)) {
                out.push(Neighbor {
                    node: from,
                    weight: e.weight.load(Ordering::Relaxed),
                    edge_type,
                    horizon,
                });
            }
        }
        out
    }

    /// Top-K closest nodes to `query` by exact POPCNT Hamming distance.
    /// Restricts results to nodes in the LSH candidate pool.
    pub fn top_k(&self, query: &HyperVector<WORDS>, k: usize) -> Vec<(NodeId, u32)> {
        let cands = self.lsh.read().candidates(query);
        let mut scored: Vec<(NodeId, u32)> = cands
            .into_iter()
            .filter_map(|id| {
                self.nodes.get(&id).map(|n| (id, query.hamming_distance(&n.vector)))
            })
            .collect();
        scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        scored.dedup_by(|a, b| a.0 == b.0);
        scored.truncate(k);
        scored
    }

    /// Exact nearest-token scan over the token vocabulary, bounded by
    /// `max_dist`. Used for HDC unbinding where the probe vector is noisy and
    /// may not share an LSH bucket with the true token.
    pub fn nearest_tokens(
        &self,
        query: &HyperVector<WORDS>,
        k: usize,
        max_dist: u32,
    ) -> Vec<(NodeId, u32)> {
        let mut scored: Vec<(NodeId, u32)> = self
            .token_map
            .iter()
            .filter_map(|e| {
                let id = *e.value();
                let n = self.nodes.get(&id)?;
                let d = query.hamming_distance(&n.vector);
                (d <= max_dist).then_some((id, d))
            })
            .collect();
        scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    pub fn touch(&self, node: NodeId) {
        if let Some(n) = self.nodes.get(&node) {
            n.activation.fetch_add(1, Ordering::Relaxed);
            n.last_touch.store(self.tick(), Ordering::Relaxed);
        }
    }

    /// Single-pass Hebbian training over a token stream (whitespace excluded).
    ///
    /// For every position:
    ///  1. roll the holographic context vector over the preceding window,
    ///  2. resolve it to a context node via LSH (allocate if novel),
    ///  3. strengthen the context->next-token Observed edge,
    ///  4. strengthen forward token co-occurrence edges in the sentence window.
    pub fn train_tokens(&self, tokens: &[String]) {
        let mut context: Vec<String> = Vec::with_capacity(CONTEXT_WINDOW);
        for (i, token) in tokens.iter().enumerate() {
            let tok_node = self.token_node(token);
            if !context.is_empty() {
                let ctx_vec = self.context_vector(&context);
                let ctx_node = self.find_or_create_context(&ctx_vec);
                self.add_edge(ctx_node, tok_node, EdgeType::Observed, Horizon::Immediate);
                self.touch(ctx_node);
            }
            // Forward co-occurrence edges within the sentence window, weighted
            // by token distance (adjacent pairs bind strongest).
            let end = (i + COOCCURRENCE_WINDOW).min(tokens.len());
            for (offset, next) in tokens[i + 1..end].iter().enumerate() {
                if is_sentence_break(next) {
                    break;
                }
                let to = self.token_node(next);
                let dist = offset + 1;
                let delta = (COOCCURRENCE_WINDOW + 1 - dist) as u32;
                self.add_edge_delta(tok_node, to, EdgeType::Observed, Horizon::ShortRange, delta);
            }
            self.touch(tok_node);
            context.push(token.clone());
            if context.len() > CONTEXT_WINDOW {
                context.remove(0);
            }
        }
    }

    /// Walk neighbours of a set of nodes, returning a fresh activation frontier.
    /// Pure integer arithmetic: contribution = score * decay/1000 * min(w, 64).
    pub fn propagate(
        &self,
        frontier: &HashMap<NodeId, u64>,
        decay_permille: u64,
        allow_synthetic: bool,
        max_weight: u32,
    ) -> HashMap<NodeId, u64> {
        let mut next: HashMap<NodeId, u64> = HashMap::new();
        for (&node, &score) in frontier {
            let base = score.saturating_mul(decay_permille) / 1000;
            if base == 0 {
                continue;
            }
            for nb in self.outgoing(node, allow_synthetic) {
                if nb.edge_type == EdgeType::Synthetic && !allow_synthetic {
                    continue;
                }
                let w = nb.weight.min(max_weight) as u64;
                let add = base.saturating_mul(w).min(1_000_000);
                let e = next.entry(nb.node).or_insert(0);
                *e = e.saturating_add(add).min(1_000_000);
            }
        }
        next
    }
}

/// Tokens that terminate a sentence (co-occurrence does not cross these).
pub fn is_sentence_break(token: &str) -> bool {
    matches!(token, "." | "!" | "?" | ";" | "\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn train_text(graph: &SparseGraph<32>, text: &str) {
        let toks: Vec<String> = Tokenizer::tokenize(text)
            .into_iter()
            .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
            .map(|t| t.text)
            .collect();
        graph.train_tokens(&toks);
    }

    #[test]
    fn graph_starts_empty_and_grows_on_demand() {
        let g = SparseGraph::<32>::new(1);
        assert_eq!(g.node_count(), 0);
        assert_eq!(g.edge_count(), 0);
        let id = g.token_node("hello");
        assert_eq!(g.node_count(), 1);
        assert_eq!(g.token_node("hello"), id);
        assert_eq!(g.node_count(), 1);
    }

    #[test]
    fn training_creates_context_and_cooccurrence_edges() {
        let g = SparseGraph::<32>::new(1);
        train_text(&g, "the quick brown fox jumps over the lazy dog");
        assert!(g.node_count() > 9);
        assert!(g.edge_count() > 0);
        let fox = *g.token_map.get("fox").unwrap();
        let quick = *g.token_map.get("quick").unwrap();
        assert!(g.observed_out_contains(quick, fox));
    }

    impl<const WORDS: usize> SparseGraph<WORDS> {
        fn observed_out_contains(&self, from: NodeId, to: NodeId) -> bool {
            self.outgoing(from, false)
                .iter()
                .any(|n| n.node == to && n.edge_type == EdgeType::Observed)
        }
    }

    #[test]
    fn repeated_training_strengthens_edge_weight() {
        let g = SparseGraph::<32>::new(1);
        train_text(&g, "alpha beta gamma");
        let a = g.token_node("alpha");
        let c = g.token_node("gamma");
        let w1 = g.edge_weight(a, c, EdgeType::Observed);
        train_text(&g, "alpha beta gamma");
        let w2 = g.edge_weight(a, c, EdgeType::Observed);
        assert!(w2 > w1, "{w1} -> {w2}");
    }

    #[test]
    fn synthetic_edges_are_gated_by_flag() {
        let g = SparseGraph::<32>::new(1);
        let a = g.token_node("a");
        let b = g.token_node("b");
        g.add_edge(a, b, EdgeType::Synthetic, Horizon::LongRange);
        assert!(g.outgoing(a, false).is_empty());
        assert_eq!(g.outgoing(a, true).len(), 1);
    }
}

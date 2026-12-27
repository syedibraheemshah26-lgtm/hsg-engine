//! Self-growing Hebbian sparse graph ("neurogenesis").
//!
//! Nodes start at zero and are allocated on demand: token nodes (depth 0),
//! rolling-context nodes (depth 1) and — after consolidation — abstract
//! super-nodes (depth 2..=4). Edges are directed, integer-weighted, and tagged
//! with a horizon and provenance (Observed facts vs. Synthetic dream bridges).

use crate::hypervector::HyperVector;
use crate::lsh::LshIndex;
use crate::memory::{bytes_per_edge, bytes_per_node};
use crate::tokenizer::Tokenizer;
use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeType {
    /// Edge witnessed directly in training data.
    Observed,
    /// Edge synthesized by the idle dream cycle. Never facts.
    Synthetic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
    /// Serializes context-node resolution so concurrent rayon workers cannot
    /// both miss on the same context vector and allocate duplicate nodes.
    context_lock: parking_lot::Mutex<()>,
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
            context_lock: parking_lot::Mutex::new(()),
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

    /// Observed context -> token edge weight learned so far (the engine's
    /// associative memory size, in units of single-token predictions).
    pub fn learned_transitions(&self) -> u64 {
        let mut total = 0u64;
        for node in self.nodes.iter() {
            if node.depth != 1 {
                continue;
            }
            for nb in self.outgoing(node.id, false) {
                if nb.edge_type == EdgeType::Observed && nb.horizon == Horizon::Immediate {
                    if self
                        .nodes
                        .get(&nb.node)
                        .map(|n| n.depth == 0 && n.token.is_some())
                        .unwrap_or(false)
                    {
                        total = total.saturating_add(nb.weight as u64);
                    }
                }
            }
        }
        total
    }

    /// Join a context window into a readable label for a depth-1 node.
    pub fn context_label(tokens: &[String]) -> Option<String> {
        if tokens.is_empty() {
            return None;
        }
        Some(format!("ctx[{}]", crate::reason::join_tokens(tokens)))
    }

    /// Node counts broken down by hierarchy depth: [token, context, super-2, super-3, super-4].
    pub fn node_depth_counts(&self) -> [usize; 5] {
        let mut counts = [0usize; 5];
        for n in self.nodes.iter() {
            counts[n.depth.min(4) as usize] += 1;
        }
        counts
    }

    /// Edge counts broken down by provenance: (observed, synthetic).
    pub fn edge_type_counts(&self) -> (usize, usize) {
        let mut observed = 0usize;
        let mut synthetic = 0usize;
        for e in self.edges.iter() {
            match e.edge_type {
                EdgeType::Observed => observed += 1,
                EdgeType::Synthetic => synthetic += 1,
            }
        }
        (observed, synthetic)
    }

    /// Rough active-graph memory estimate in bytes.
    pub fn estimated_bytes(&self) -> u64 {
        (self.nodes.len() as u64) * bytes_per_node::<WORDS>()
            + (self.edges.len() as u64) * bytes_per_edge()
    }

    pub fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    pub fn alloc_node(
        &self,
        vector: HyperVector<WORDS>,
        token: Option<String>,
        depth: u8,
    ) -> NodeId {
        self.alloc_node_labeled(vector, token, None, depth)
    }

    pub fn alloc_node_labeled(
        &self,
        vector: HyperVector<WORDS>,
        token: Option<String>,
        label: Option<String>,
        depth: u8,
    ) -> NodeId {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let node = Arc::new(Node {
            id,
            vector: vector.clone(),
            token,
            depth,
            label,
            activation: AtomicU32::new(1),
            last_touch: AtomicU64::new(self.tick()),
        });
        self.nodes.insert(id, node);
        self.lsh.write().insert(id, &vector);
        id
    }

    /// Get or create the depth-0 node for a token string.
    ///
    /// Concurrency-safe: two rayon workers racing on the same token contend on
    /// a single DashMap entry, so only one node is ever created per token.
    pub fn token_node(&self, token: &str) -> NodeId {
        if let Some(id) = self.token_map.get(token) {
            return *id;
        }
        match self.token_map.entry(token.to_string()) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let vector = Tokenizer::encode::<WORDS>(token);
                let id = self.alloc_node(vector, Some(token.to_string()), 0);
                e.insert(id);
                id
            }
        }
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
    ///
    /// Serialized via `context_lock` so parallel ingestion (rayon) is
    /// deterministic: two workers resolving the same context vector see the
    /// same node instead of racing to allocate duplicates.
    pub fn find_or_create_context(&self, vector: &HyperVector<WORDS>) -> NodeId {
        self.find_or_create_context_labeled(vector, None)
    }

    /// Like `find_or_create_context`, but records a human-readable label
    /// (`ctx[...]`) when a new node is allocated. Used by training so the
    /// engine can later be measured against its own learned associations.
    pub fn find_or_create_context_labeled(
        &self,
        vector: &HyperVector<WORDS>,
        label: Option<String>,
    ) -> NodeId {
        let _guard = self.context_lock.lock();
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
            self.alloc_node_labeled(vector.clone(), None, label, 1)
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
        // Scope the `edges` shard lock: it must be released before taking the
        // adjacency locks, since `outgoing()`/`incoming()` acquire them in the
        // opposite order (edges guard held -> adjacency lock would deadlock).
        let inserted = match self.edges.entry(key) {
            Entry::Occupied(edge) => {
                edge.get().weight.fetch_add(delta, Ordering::Relaxed);
                false
            }
            Entry::Vacant(slot) => {
                slot.insert(Edge {
                    weight: AtomicU32::new(delta),
                    edge_type,
                    horizon,
                });
                true
            }
        };
        if inserted {
            self.out_edges
                .entry(from)
                .or_default()
                .push((to, edge_type, horizon));
            self.in_edges
                .entry(to)
                .or_default()
                .push((from, edge_type, horizon));
        }
        self.edges
            .get(&key)
            .map(|e| e.weight.load(Ordering::Relaxed))
            .unwrap_or(delta)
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

    /// Remove a single edge (all bookkeeping). Used by pruning.
    pub fn remove_edge(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> bool {
        let removed = self.edges.remove(&(from, to, edge_type)).is_some();
        if removed {
            if let Some(mut list) = self.out_edges.get_mut(&from) {
                list.retain(|&(n, t, _)| !(n == to && t == edge_type));
            }
            if let Some(mut list) = self.in_edges.get_mut(&to) {
                list.retain(|&(n, t, _)| !(n == from && t == edge_type));
            }
        }
        removed
    }

    /// Remove a node and every incident edge. Used by pruning.
    pub fn remove_node(&self, node: NodeId) -> bool {
        let Some((_, n)) = self.nodes.remove(&node) else {
            return false;
        };
        if let Some(tok) = &n.token {
            self.token_map.remove(tok);
        }
        let neighbors: Vec<(NodeId, EdgeType)> = self
            .outgoing(node, true)
            .into_iter()
            .map(|nb| (nb.node, nb.edge_type))
            .chain(
                self.incoming(node, true)
                    .into_iter()
                    .map(|nb| (nb.node, nb.edge_type)),
            )
            .collect();
        for (other, et) in neighbors {
            self.edges.remove(&(node, other, et));
            self.edges.remove(&(other, node, et));
            if let Some(mut list) = self.out_edges.get_mut(&other) {
                list.retain(|&(n, t, _)| !(n == node && t == et));
            }
            if let Some(mut list) = self.in_edges.get_mut(&other) {
                list.retain(|&(n, t, _)| !(n == node && t == et));
            }
        }
        self.out_edges.remove(&node);
        self.in_edges.remove(&node);
        true
    }

    /// Memory-cap pruning. Drops the weakest/stalest edges first, then cold
    /// nodes, until the estimated footprint is below `target_bytes`.
    ///
    /// Returns `(edges_removed, nodes_removed)`.
    pub fn prune(&self, target_bytes: u64) -> (usize, usize) {
        if self.estimated_bytes() <= target_bytes {
            return (0, 0);
        }
        // Deterministic ordering: weakest weight first, then oldest edge.
        let mut all_edges: Vec<(NodeId, NodeId, EdgeType, u32)> = self
            .edges
            .iter()
            .map(|e| {
                let (from, to, et) = *e.key();
                (from, to, et, e.weight.load(Ordering::Relaxed))
            })
            .collect();
        all_edges.sort_by_key(|&(f, t, et, w)| (w, f, t, et as u8));

        let mut edges_removed = 0usize;
        for (from, to, et, _) in all_edges {
            if self.estimated_bytes() <= target_bytes {
                break;
            }
            if self.remove_edge(from, to, et) {
                edges_removed += 1;
            }
        }

        // Still over budget: drop the lowest-activation context nodes.
        let mut nodes_removed = 0usize;
        if self.estimated_bytes() > target_bytes {
            let mut candidates: Vec<(u32, u64, NodeId, u8)> = self
                .nodes
                .iter()
                .map(|n| {
                    (
                        n.activation.load(Ordering::Relaxed),
                        n.last_touch.load(Ordering::Relaxed),
                        *n.key(),
                        n.depth,
                    )
                })
                .collect();
            // Never evict depth-0 token nodes (they carry the vocabulary).
            candidates.retain(|&(_, _, _, depth)| depth > 0);
            candidates.sort_by_key(|&(act, touch, id, _)| (act, touch, id));
            for (_, _, id, _) in candidates {
                if self.estimated_bytes() <= target_bytes {
                    break;
                }
                if self.remove_node(id) {
                    nodes_removed += 1;
                }
            }
        }
        (edges_removed, nodes_removed)
    }

    /// Single-pass Hebbian training over a token stream (whitespace excluded).
    pub fn train_tokens(&self, tokens: &[String]) {
        self.train_chunk(tokens, &[], &[]);
    }

    /// Train a contiguous token chunk. `prior_context` carries the preceding
    /// token window across chunk boundaries so parallel chunks (rayon) keep
    /// consistent context edges; `lookahead` carries the following
    /// `COOCCURRENCE_WINDOW - 1` tokens so cross-chunk co-occurrence edges are
    /// still produced. Both may be empty for whole-stream training.
    pub fn train_chunk(&self, tokens: &[String], prior_context: &[String], lookahead: &[String]) {
        // Context is sentence-local: carry only the tokens after the last
        // sentence break from the previous chunk, never the prior sentence's
        // tail. Matches the reset inside the loop below.
        let mut context: Vec<String> = Vec::new();
        for t in prior_context.iter().rev() {
            if context.len() == CONTEXT_WINDOW || ends_sentence(t.as_str()) {
                break;
            }
            context.push(t.clone());
        }
        context.reverse();
        // Full-window context: the trailing CONTEXT_WINDOW tokens regardless
        // of sentence breaks. Indexed alongside the sentence-local key so a
        // prompt that spans a sentence boundary can still use the preceding
        // sentence to disambiguate. Identical to `context` when the window
        // does not cross a break, so no duplicate node is created then.
        let mut legacy: Vec<String> = prior_context
            .iter()
            .rev()
            .take(CONTEXT_WINDOW)
            .rev()
            .cloned()
            .collect();
        let tail = lookahead.len().min(COOCCURRENCE_WINDOW - 1);
        let lookahead = &lookahead[..tail];
        for (i, token) in tokens.iter().enumerate() {
            let tok_node = self.token_node(token);
            let mut ctx_node = None;
            if !context.is_empty() {
                let ctx_vec = self.context_vector(&context);
                let node = self.find_or_create_context_labeled(
                    &ctx_vec,
                    Self::context_label(&context),
                );
                self.add_edge(node, tok_node, EdgeType::Observed, Horizon::Immediate);
                self.touch(node);
                ctx_node = Some(node);
            }
            if legacy.len() > context.len() {
                let legacy_vec = self.context_vector(&legacy);
                let legacy_node = self.find_or_create_context_labeled(
                    &legacy_vec,
                    Self::context_label(&legacy),
                );
                if Some(legacy_node) != ctx_node {
                    self.add_edge(legacy_node, tok_node, EdgeType::Observed, Horizon::Immediate);
                    self.touch(legacy_node);
                }
            }
            // Forward co-occurrence edges within the sentence window, weighted
            // by token distance (adjacent pairs bind strongest). The window
            // reads through the chunk boundary into `lookahead`.
            let combined_len = tokens.len() + lookahead.len();
            let end = (i + COOCCURRENCE_WINDOW).min(combined_len);
            // A number token that absorbed its period ("8080.") is a content
            // token (it still receives the edge from its predecessors above),
            // but the sentence ends there: it must not co-occur with the next
            // sentence's tokens. Standalone punctuation keeps its previous
            // behaviour.
            let absorbed_period = ends_sentence(token) && !is_sentence_break(token);
            if !absorbed_period {
                for idx in (i + 1)..end {
                    let next = if idx < tokens.len() {
                        &tokens[idx]
                    } else {
                        &lookahead[idx - tokens.len()]
                    };
                    if is_sentence_break(next) {
                        break;
                    }
                    let to = self.token_node(next);
                    let dist = idx - i;
                    let delta = (COOCCURRENCE_WINDOW + 1 - dist) as u32;
                    self.add_edge_delta(tok_node, to, EdgeType::Observed, Horizon::ShortRange, delta);
                    if ends_sentence(next) {
                        break;
                    }
                }
            }
            self.touch(tok_node);
            if ends_sentence(token) {
                context.clear();
            } else {
                context.push(token.clone());
            }
            if context.len() > CONTEXT_WINDOW {
                context.remove(0);
            }
            legacy.push(token.clone());
            if legacy.len() > CONTEXT_WINDOW {
                legacy.remove(0);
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

    /// Serialize the full graph to a plain snapshot (used by `.hsg` persistence).
    pub fn to_snapshot(&self) -> GraphSnapshot<WORDS> {
        let mut nodes: Vec<NodeSnapshot<WORDS>> = self
            .nodes
            .iter()
            .map(|n| NodeSnapshot {
                id: n.id,
                vector: n.vector.clone(),
                token: n.token.clone(),
                label: n.label.clone(),
                depth: n.depth,
                activation: n.activation.load(Ordering::Relaxed),
                last_touch: n.last_touch.load(Ordering::Relaxed),
            })
            .collect();
        nodes.sort_by_key(|n| n.id);
        let mut edges: Vec<EdgeSnapshot> = self
            .edges
            .iter()
            .map(|e| {
                let (from, to, edge_type) = *e.key();
                EdgeSnapshot {
                    from,
                    to,
                    edge_type,
                    horizon: e.horizon,
                    weight: e.weight.load(Ordering::Relaxed),
                }
            })
            .collect();
        edges.sort_by_key(|e| (e.from, e.to, e.edge_type as u8));
        GraphSnapshot {
            seed: self.seed,
            clock: self.clock.load(Ordering::Relaxed),
            next_id: self.next_id.load(Ordering::Relaxed),
            nodes,
            edges,
        }
    }

    /// Rebuild a graph from a snapshot. Rebuilds the LSH index too.
    pub fn from_snapshot(snapshot: GraphSnapshot<WORDS>) -> Self {
        let graph = Self::new(snapshot.seed);
        for node in snapshot.nodes {
            let arc = Arc::new(Node {
                id: node.id,
                vector: node.vector.clone(),
                token: node.token.clone(),
                depth: node.depth,
                label: node.label,
                activation: AtomicU32::new(node.activation),
                last_touch: AtomicU64::new(node.last_touch),
            });
            graph.nodes.insert(node.id, arc);
            if let Some(tok) = node.token {
                graph.token_map.insert(tok, node.id);
            }
            graph.lsh.write().insert(node.id, &node.vector);
        }
        for edge in snapshot.edges {
            graph.edges.insert(
                (edge.from, edge.to, edge.edge_type),
                Edge {
                    weight: AtomicU32::new(edge.weight),
                    edge_type: edge.edge_type,
                    horizon: edge.horizon,
                },
            );
            graph
                .out_edges
                .entry(edge.from)
                .or_default()
                .push((edge.to, edge.edge_type, edge.horizon));
            graph
                .in_edges
                .entry(edge.to)
                .or_default()
                .push((edge.from, edge.edge_type, edge.horizon));
        }
        graph.next_id.store(snapshot.next_id, Ordering::Relaxed);
        graph.clock.store(snapshot.clock, Ordering::Relaxed);
        graph
    }
}

/// Tokens that terminate a sentence (co-occurrence does not cross these).
pub fn is_sentence_break(token: &str) -> bool {
    matches!(token, "." | "!" | "?" | ";" | "\n")
}

/// Sentence terminator, including number tokens that absorb their trailing
/// period (e.g. "8080."). Context resets and generation stop use this;
/// co-occurrence keeps using `is_sentence_break` so an edge into "8080."
/// is still produced.
pub fn ends_sentence(token: &str) -> bool {
    is_sentence_break(token)
        || token
            .chars()
            .last()
            .map(|c| matches!(c, '.' | '!' | '?' | ';'))
            .unwrap_or(false)
}

/// Persisted node record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeSnapshot<const WORDS: usize> {
    pub id: NodeId,
    pub vector: HyperVector<WORDS>,
    pub token: Option<String>,
    pub label: Option<String>,
    pub depth: u8,
    pub activation: u32,
    pub last_touch: u64,
}

/// Persisted edge record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeSnapshot {
    pub from: NodeId,
    pub to: NodeId,
    pub edge_type: EdgeType,
    pub horizon: Horizon,
    pub weight: u32,
}

/// Full graph snapshot for binary `.hsg` persistence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphSnapshot<const WORDS: usize> {
    pub seed: u64,
    pub clock: u64,
    pub next_id: NodeId,
    pub nodes: Vec<NodeSnapshot<WORDS>>,
    pub edges: Vec<EdgeSnapshot>,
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

//! Self-growing Hebbian sparse graph ("neurogenesis").
//!
//! Nodes start at zero and are allocated on demand: token nodes (depth 0),
//! rolling-context nodes (depth 1) and — after consolidation — abstract
//! super-nodes (depth 2..=4). Edges are directed, integer-weighted, and tagged
//! with a horizon and provenance (Observed facts vs. Synthetic dream bridges).

use crate::hypervector::HyperVector;
use crate::lsh::LshIndex;
use crate::memory::{
    bytes_per_adj_entry, bytes_per_edge, bytes_per_node, bytes_per_string_overhead,
};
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

/// Graph size above which the emergent-role cache is only refreshed once the
/// graph has moved by [`ROLE_CACHE_DELTA_NODES`]. Below this, roles rebuild on
/// any change so short sessions and tests always see exact role assignments.
pub const ROLE_CACHE_SMALL_GRAPH_NODES: usize = 2_000;
/// Minimum node-count delta (and 4x edge delta) required to rebuild the
/// emergent-role cache on a large graph. Prevents a crawling ingest pass from
/// re-running the full-graph entropy scan on every single page.
pub const ROLE_CACHE_DELTA_NODES: usize = 2_000;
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
    /// Abductive hypothesis: a scored guess about a missing relation,
    /// produced by gap detection over high-density super-nodes. Never a fact
    /// and never traversed in strict factual mode.
    Hypothesis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Horizon {
    Immediate,
    ShortRange,
    LongRange,
}

/// 4-bit logical schema carried by every directed edge.
///
/// The mask is a property of the *relation* the edge expresses, so multi-hop
/// traversal can honour the logical rules that govern that relation:
///
///  - `TRANSITIVE`: `a R b` and `b R c` imply `a R c`.
///  - `SYMMETRIC`: `a R b` implies `b R a`; the edge is traversable backwards.
///  - `OWNERSHIP`: forward-only relation (`a owns b` does not imply `b owns a`).
///  - `CAUSAL`: forward-only relation (`a causes b` does not imply `b causes a`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SchemaMask(pub u8);

impl SchemaMask {
    pub const NONE: SchemaMask = SchemaMask(0);
    pub const TRANSITIVE: SchemaMask = SchemaMask(1 << 0);
    pub const SYMMETRIC: SchemaMask = SchemaMask(1 << 1);
    pub const OWNERSHIP: SchemaMask = SchemaMask(1 << 2);
    pub const CAUSAL: SchemaMask = SchemaMask(1 << 3);
    /// Provenance bit-lane: set on abductive hypothesis edges so the flag is
    /// queryable from the same property mask as the logical rules.
    pub const HYPOTHESIS: SchemaMask = SchemaMask(1 << 4);
    /// Edge records a coreference link (pronoun -> antecedent entity).
    pub const COREF: SchemaMask = SchemaMask(1 << 5);
    /// Edge lives inside an If/When/Unless condition scope.
    pub const CONDITIONAL: SchemaMask = SchemaMask(1 << 6);

    #[inline]
    pub const fn has(self, other: SchemaMask) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub fn insert(&mut self, other: SchemaMask) {
        self.0 |= other.0;
    }

    #[inline]
    pub const fn union(self, other: SchemaMask) -> SchemaMask {
        SchemaMask(self.0 | other.0)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Direction rule: causal and ownership relations only flow forward.
    #[inline]
    pub const fn forward_only(self) -> bool {
        self.has(SchemaMask::CAUSAL) || self.has(SchemaMask::OWNERSHIP)
    }
}

/// The relation vocabulary the training pipeline uses to tag edges.
/// Exposed so callers/tests can check the mapping without re-deriving it.
pub fn infer_schema(token: &str) -> SchemaMask {
    match token.to_ascii_lowercase().as_str() {
        "owns" | "own" | "owned" | "has" | "have" | "had" | "possess" | "possesses" => {
            SchemaMask::OWNERSHIP
        }
        "causes" | "cause" | "caused" | "makes" | "made" | "creates" | "created"
        | "produces" | "produced" | "leads" | "led" | "because" | "therefore" => {
            SchemaMask::CAUSAL
        }
        "is" | "are" | "was" | "were" | "be" | "been" | "kind" | "type" | "part"
        | "member" | "before" | "after" | "older" | "bigger" | "smaller" | "contains"
        | "becomes" | "became" | "become" | "seems" | "looks" | "feels" => {
            SchemaMask::TRANSITIVE
        }
        "near" | "next" | "similar" | "equal" | "same" | "married" | "sibling" | "siblings" => {
            SchemaMask::SYMMETRIC
        }
        _ => SchemaMask::NONE,
    }
}

/// How an exclusive-state verb changes the current value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateEffect {
    /// Assert a new value (supersedes the previous one).
    Set,
    /// Remove the value (sold / lost / gave / left / negated).
    Clear,
}

/// Classify a state verb into `(kind, effect)`: kind 1 = ownership, 2 = location,
/// 3 = status; `None` when the word is not a state verb.
///
/// Copulas (`is`, `was`, ...) are deliberately excluded: a sentence like
/// "Alice is tall" is not an exclusive state update, and treating it as one
/// would supersede unrelated facts. Status superseding is driven only by
/// explicit change verbs.
pub fn state_effect(token: &str) -> Option<(u8, StateEffect)> {
    match token.to_ascii_lowercase().as_str() {
        // Ownership: assertion.
        "owns" | "own" | "owned" | "has" | "have" | "had" | "possess" | "possesses"
        | "bought" | "buy" | "buys" | "took" | "take" | "takes" | "stole" | "stolen" => {
            Some((1, StateEffect::Set))
        }
        // Ownership: removal.
        "sold" | "sell" | "sells" | "lost" | "lose" | "loses" | "gave" | "give" | "gives" => {
            Some((1, StateEffect::Clear))
        }
        // Location: assertion.
        "located" | "resides" | "reside" | "inside" | "outside" | "moved" | "move" | "moves"
        | "lives" | "live" | "lived" | "stays" | "stay" | "stayed" | "arrived" | "arrive"
        | "arrives" | "relocated" | "relocate" | "relocates" | "went" | "goes" | "go" => {
            Some((2, StateEffect::Set))
        }
        // Location: removal.
        "left" | "leave" | "leaves" => Some((2, StateEffect::Clear)),
        // Status: explicit change verbs.
        "becomes" | "became" | "become" => Some((3, StateEffect::Set)),
        _ => None,
    }
}

/// Canonical relation family for question answering and comparison:
/// `"owns"`, `"sold"`, `"located"`, `"left"`, `"is"`, or `None`.
pub fn relation_family(rel: &str) -> Option<&'static str> {
    match rel.to_ascii_lowercase().as_str() {
        "owns" | "own" | "owned" | "has" | "have" | "had" | "possess" | "possesses" | "bought"
        | "buy" | "buys" | "took" | "take" | "takes" | "stole" | "stolen" => Some("owns"),
        "sold" | "sell" | "sells" | "lost" | "lose" | "loses" | "gave" | "give" | "gives" => {
            Some("sold")
        }
        "located" | "resides" | "reside" | "inside" | "outside" | "moved" | "move" | "moves"
        | "lives" | "live" | "lived" | "stays" | "stay" | "stayed" | "arrived" | "arrive"
        | "arrives" | "relocated" | "relocate" | "relocates" | "went" | "goes" | "go" => {
            Some("located")
        }
        "left" | "leave" | "leaves" => Some("left"),
        "is" | "are" | "was" | "were" => Some("is"),
        _ => None,
    }
}

/// Human-readable label for a relation family, used when rendering a verified
/// fact in an answer.
pub fn family_label(family: &str) -> &'static str {
    match family {
        "owns" => "owns",
        "sold" => "sold",
        "located" => "is located at",
        "left" => "left",
        "is" => "is",
        _ => "",
    }
}

/// True for a negation marker; a negated relation supersedes the positive one.
pub fn is_negation(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "not" | "no" | "never" | "none" | "nothing" | "cannot" | "can't" | "didn't" | "doesn't"
            | "don't" | "isn't" | "aren't" | "wasn't" | "weren't" | "won't" | "wouldn't"
    )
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
    pub schema: SchemaMask,
    pub epoch: AtomicU32,
}

#[derive(Clone, Debug)]
pub struct Neighbor {
    pub node: NodeId,
    pub weight: u32,
    pub edge_type: EdgeType,
    pub horizon: Horizon,
    pub schema: SchemaMask,
    pub epoch: u32,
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
    /// Token-only LSH index for sub-millisecond vocabulary nearest-neighbour
    /// search (used by `nearest_tokens`). Holds only depth-0 token node ids.
    token_lsh: RwLock<crate::lsh::TokenLshIndex<WORDS>>,
    /// Serializes context-node resolution so concurrent rayon workers cannot
    /// both miss on the same context vector and allocate duplicate nodes.
    context_lock: parking_lot::Mutex<()>,
    next_id: AtomicU32,
    pub clock: AtomicU64,
    /// Temporal epoch: incremented by `tick_epoch()`. Edges written while an
    /// epoch is current carry it; a later write to the same `(from, to)` that
    /// expresses a newer state supersedes the lower-epoch edge.
    epoch: AtomicU32,
    /// In-memory registry of abductive/analogical hypotheses: `(from, to)` ->
    /// the named relations proposed for that pair, with confidence permille.
    /// Hypotheses are derived beliefs (recomputable from Observed triples), so
    /// they are not written to `.hsg` snapshots.
    hypotheses: DashMap<(NodeId, NodeId), Vec<HypothesisRecord>>,
    /// Condition scope key (`cond[if:...]`) -> its anchor node id. Kept out of
    /// the context-node LSH so a scope never collides with a sentence context.
    scope_nodes: DashMap<String, NodeId>,
    /// Current exclusive-state value: `(subject, state kind)` -> `(object,
    /// relation word)`. State kind is 1 = ownership, 2 = location, 3 = status.
    /// Updated by `record_state` when an exclusive relation is asserted.
    state_current: DashMap<(NodeId, u8), (NodeId, String)>,
    /// Superseded exclusive-state facts: `(subject, object, kind)` -> epoch at
    /// which the fact stopped being current. Historical facts stay in the graph
    /// but are excluded from current-state reads.
    superseded_states: DashMap<(NodeId, NodeId, u8), u32>,
    /// Cached emergent-role table `(node_count, edge_count) -> roles`. Rebuilt
    /// lazily when the graph's size changes; consulted by the analogy and
    /// discourse layers so role emergence is computed once per graph state
    /// instead of on every query.
    roles_cache: RwLock<Option<(usize, usize, Arc<crate::roles::TokenRoles>)>>,
    pub seed: u64,
}

/// A named hypothesis: `from <relation> to` with a confidence in permille.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HypothesisRecord {
    pub relation: String,
    pub confidence_permille: u32,
}

/// A hypothesis exported for inspection (dashboard / API).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HypothesisView {
    pub from: NodeId,
    pub to: NodeId,
    pub relation: String,
    pub confidence_permille: u32,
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
            token_lsh: RwLock::new(crate::lsh::TokenLshIndex::new(seed.wrapping_add(0x7F4A7C15))),
            context_lock: parking_lot::Mutex::new(()),
            next_id: AtomicU32::new(1),
            clock: AtomicU64::new(1),
            epoch: AtomicU32::new(1),
            hypotheses: DashMap::new(),
            scope_nodes: DashMap::new(),
            state_current: DashMap::new(),
            superseded_states: DashMap::new(),
            roles_cache: RwLock::new(None),
            seed,
        }
    }

    /// Find or create the anchor node for a condition scope. Scopes get a
    /// dedicated depth-1 node whose label is the scope key; the map keeps the
    /// key -> node id binding so it never collides with context-node LSH hits.
    pub fn scope_node(&self, scope: &crate::subword::ConditionScope) -> NodeId {
        let key = scope.key();
        if let Some(id) = self.scope_nodes.get(&key) {
            return *id;
        }
        match self.scope_nodes.entry(key.clone()) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                let vector = scope.vector();
                let id = self.alloc_node_labeled(vector, None, Some(key), 1);
                e.insert(id);
                id
            }
        }
    }

    /// Anchor node id for a condition scope, if that scope was ever trained.
    pub fn scope_node_for(&self, scope: &crate::subword::ConditionScope) -> Option<NodeId> {
        self.scope_nodes.get(&scope.key()).map(|v| *v.value())
    }

    /// Current temporal epoch.
    pub fn epoch(&self) -> u32 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Advance the temporal epoch; edges written from now on are stamped with
    /// the new epoch. Returns the previous epoch.
    pub fn tick_epoch(&self) -> u32 {
        self.epoch.fetch_add(1, Ordering::Relaxed)
    }

    /// Supersede `from -> to` with a newer temporal state: advance the epoch
    /// and stamp every edge at that pair with the new epoch. Traversal then
    /// skips any edge whose epoch is older than the newest at the same pair,
    /// so the outdated state is automatically dropped from multi-hop walks.
    pub fn supersede(&self, from: NodeId, to: NodeId) -> u32 {
        let epoch = self.epoch.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        for et in [EdgeType::Observed, EdgeType::Synthetic, EdgeType::Hypothesis] {
            if let Some(e) = self.edges.get(&(from, to, et)) {
                e.epoch.store(epoch, Ordering::Relaxed);
            }
        }
        epoch
    }

    /// State kind of an exclusive relation word: 1 = ownership, 2 = location,
    /// 3 = status, 0 = not a state relation.
    pub fn state_kind_of(rel: &str) -> u8 {
        state_effect(rel).map(|(k, _)| k).unwrap_or(0)
    }

    /// Record that `subject` now has the exclusive-state value `object` of kind
    /// `kind` (1 ownership, 2 location, 3 status) under `relation` (e.g. `owns`).
    ///
    /// If the previous current value was a *different* object, it is marked
    /// superseded (`superseded_states`) at the current epoch, so the stale fact
    /// drops out of current-state reads and multi-hop traversal. If the value
    /// is re-asserted (e.g. "Alice bought back the car"), the superseded mark
    /// is cleared. Returns the superseded object, if any.
    pub fn record_state(
        &self,
        subject: NodeId,
        kind: u8,
        relation: &str,
        object: NodeId,
    ) -> Option<NodeId> {
        if kind == 0 {
            return None;
        }
        let key = (subject, kind);
        let mut prev: Option<NodeId> = None;
        match self.state_current.entry(key) {
            Entry::Occupied(mut e) => {
                let (prev_obj, _) = *e.get();
                if prev_obj != object {
                    prev = Some(prev_obj);
                    e.insert((object, relation.to_string()));
                } else {
                    // Re-asserted: the value is current again.
                    self.superseded_states.remove(&(subject, object, kind));
                }
            }
            Entry::Vacant(e) => {
                e.insert((object, relation.to_string()));
            }
        }
        if let Some(prev_obj) = prev {
            self.superseded_states
                .insert((subject, prev_obj, kind), self.epoch());
            // Advance the epoch so the new state is strictly newer than the
            // superseded one.
            self.tick_epoch();
        }
        prev
    }

    /// Clear the current exclusive state of `kind` for `subject` (removal verb
    /// or negation). The current value is marked superseded at the current
    /// epoch and removed from `state_current`. Returns the cleared object.
    pub fn clear_state(&self, subject: NodeId, kind: u8, relation: &str) -> Option<NodeId> {
        if kind == 0 {
            return None;
        }
        let key = (subject, kind);
        if let Some((obj, _)) = self.state_current.get(&key).map(|e| e.value().clone()) {
            let _ = relation;
            self.state_current.remove(&key);
            self.superseded_states.insert((subject, obj, kind), self.epoch());
            self.tick_epoch();
            return Some(obj);
        }
        None
    }

    /// True when the exclusive-state fact `(subject, object)` of `kind` has
    /// been superseded by a newer state.
    pub fn state_is_superseded(&self, subject: NodeId, object: NodeId, kind: u8) -> bool {
        self.superseded_states
            .contains_key(&(subject, object, kind))
    }

    /// Current exclusive-state value `(object, relation)` for `(subject, kind)`.
    pub fn current_state(&self, subject: NodeId, kind: u8) -> Option<(NodeId, String)> {
        self.state_current
            .get(&(subject, kind))
            .map(|e| e.value().clone())
    }

    /// True when `(subject, object, relation)` is still the current value of its
    /// exclusive-state kind (never superseded). Non-state relations are always
    /// current.
    pub fn state_fact_is_current(&self, subject: NodeId, object: NodeId, relation: &str) -> bool {
        let kind = Self::state_kind_of(relation);
        if kind == 0 {
            return true;
        }
        !self.state_is_superseded(subject, object, kind)
    }

    /// Every superseded state fact as `(subject, object, kind, epoch)`, for
    /// inspection and tests.
    pub fn superseded_state_list(&self) -> Vec<(NodeId, NodeId, u8, u32)> {
        self.superseded_states
            .iter()
            .map(|e| {
                let (s, o, k) = *e.key();
                (s, o, k, *e.value())
            })
            .collect()
    }

    /// Every current exclusive-state entry: `(((subject, kind), object, relation))`.
    pub fn state_current_entries(&self) -> Vec<((NodeId, u8), (NodeId, String))> {
        self.state_current
            .iter()
            .map(|e| (*e.key(), e.value().clone()))
            .collect()
    }

    /// Snapshot of the temporal state registry for persistence (sorted, so the
    /// encoded bytes are deterministic).
    pub fn temporal_state_snapshot(&self) -> TemporalStateSnapshot {
        let mut current: Vec<StateEntry> = self
            .state_current
            .iter()
            .map(|e| StateEntry {
                subject: e.key().0,
                kind: e.key().1,
                object: e.value().0,
                relation: e.value().1.clone(),
            })
            .collect();
        current.sort_by_key(|e| (e.subject, e.kind));
        let mut superseded: Vec<SupersededEntry> = self
            .superseded_states
            .iter()
            .map(|e| SupersededEntry {
                subject: e.key().0,
                object: e.key().1,
                kind: e.key().2,
                epoch: *e.value(),
            })
            .collect();
        superseded.sort_by_key(|e| (e.subject, e.object, e.kind));
        TemporalStateSnapshot { current, superseded }
    }

    /// Restore the temporal state registry from a persisted snapshot. Replaces
    /// any in-memory state (a freshly loaded graph starts empty).
    pub fn restore_temporal_state(&self, state: TemporalStateSnapshot) {
        self.state_current.clear();
        self.superseded_states.clear();
        for e in state.current {
            self.state_current.insert((e.subject, e.kind), (e.object, e.relation));
        }
        for e in state.superseded {
            self.superseded_states
                .insert((e.subject, e.object, e.kind), e.epoch);
        }
    }

    /// Write an edge with an explicit epoch (used when replaying/superseding
    /// a known newer state without bumping the graph clock). Existing edges
    /// at the same pair keep their weight; the epoch moves to `epoch`.
    pub fn set_edge_epoch(&self, from: NodeId, to: NodeId, edge_type: EdgeType, epoch: u32) {
        if let Some(e) = self.edges.get(&(from, to, edge_type)) {
            e.epoch.store(epoch, Ordering::Relaxed);
        }
    }

    /// Whether a relation with `schema` may be traversed in the backward
    /// direction (from object to subject). Symmetric relations may; causal and
    /// ownership relations may not; untyped edges keep the legacy behaviour.
    #[inline]
    pub fn schema_allows_backward(schema: SchemaMask) -> bool {
        !schema.forward_only()
    }

    /// Whether a relation with `schema` propagates transitively through an
    /// intermediate node (`a R b`, `b R c` => `a R c`).
    #[inline]
    pub fn schema_is_transitive(schema: SchemaMask) -> bool {
        schema.has(SchemaMask::TRANSITIVE)
    }

    /// True when the edge at `(from, to, edge_type)` is the newest epoch seen
    /// for that pair (i.e. it has not been superseded by a later state).
    pub fn edge_is_current(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> bool {
        match self.edge_fields(from, to, edge_type) {
            Some((_, _, ep)) => ep >= self.newest_epoch_at(from, to),
            None => false,
        }
    }

    /// `(weight, schema, epoch)` of an edge, or None when it does not exist.
    fn edge_fields(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> Option<(u32, SchemaMask, u32)> {
        self.edges.get(&(from, to, edge_type)).map(|e| {
            (
                e.weight.load(Ordering::Relaxed),
                e.schema,
                e.epoch.load(Ordering::Relaxed),
            )
        })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Next node id the graph will allocate (part of the persisted snapshot).
    pub fn next_node_id(&self) -> NodeId {
        self.next_id.load(Ordering::Relaxed)
    }

    /// All edges as sorted `EdgeSnapshot`s, matching `to_snapshot().edges`.
    /// Exposed so persistence can stream edges without building a full
    /// `GraphSnapshot` (which would hold every node vector at once).
    pub fn edges_snapshot(&self) -> Vec<EdgeSnapshot> {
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
                    schema: e.schema,
                    epoch: e.epoch.load(Ordering::Relaxed),
                }
            })
            .collect();
        edges.sort_by_key(|e| (e.from, e.to, e.edge_type as u8));
        edges
    }

    /// Visit every edge without cloning node vectors. `f(from, to, edge_type,
    /// horizon, weight)` is called once per edge; if it returns `false`,
    /// iteration stops early. Used by `/api/graph` for lightweight visualisation
    /// without building a full `GraphSnapshot`.
    pub fn for_each_edge(&self, mut f: impl FnMut(NodeId, NodeId, EdgeType, Horizon, u32) -> bool) {
        for e in self.edges.iter() {
            let (from, to, edge_type) = *e.key();
            if !f(
                from,
                to,
                edge_type,
                e.horizon,
                e.weight.load(Ordering::Relaxed),
            ) {
                break;
            }
        }
    }

    /// Observed context -> token edge weight learned so far (the engine's
    /// associative memory size, in units of single-token predictions).
    pub fn learned_transitions(&self) -> u64 {
        // Snapshot ids before calling back into `nodes`/`outgoing`: holding a
        // DashMap iterator guard while a writer parks on the same shard would
        // deadlock.
        let ctx_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|n| n.depth == 1)
            .map(|n| n.id)
            .collect();
        let mut total = 0u64;
        for id in ctx_ids {
            for nb in self.outgoing(id, false) {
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
    /// Hypothesis edges are counted separately by `hypothesis_edge_count`.
    pub fn edge_type_counts(&self) -> (usize, usize) {
        let mut observed = 0usize;
        let mut synthetic = 0usize;
        for e in self.edges.iter() {
            match e.edge_type {
                EdgeType::Observed => observed += 1,
                EdgeType::Synthetic => synthetic += 1,
                EdgeType::Hypothesis => {}
            }
        }
        (observed, synthetic)
    }

    /// Number of abductive hypothesis edges currently in the graph.
    pub fn hypothesis_edge_count(&self) -> usize {
        self.edges
            .iter()
            .filter(|e| e.edge_type == EdgeType::Hypothesis)
            .count()
    }

    /// Record a named hypothesis `from <relation> to` and add the backing
    /// `Hypothesis` edge. The edge is untraversable in strict factual mode
    /// (see `outgoing_with`); the registry keeps the relation name and
    /// confidence so the dashboard can explain the proposal.
    pub fn add_hypothesis(
        &self,
        from: NodeId,
        to: NodeId,
        relation: &str,
        schema: SchemaMask,
        weight: u32,
        confidence_permille: u32,
    ) {
        let mut entry = self.hypotheses.entry((from, to)).or_default();
        if let Some(rec) = entry.iter_mut().find(|r| r.relation == relation) {
            rec.confidence_permille = rec.confidence_permille.max(confidence_permille);
        } else {
            entry.push(HypothesisRecord {
                relation: relation.to_string(),
                confidence_permille,
            });
        }
        drop(entry);
        self.add_edge_typed(
            from,
            to,
            EdgeType::Hypothesis,
            Horizon::LongRange,
            schema.union(SchemaMask::HYPOTHESIS),
            weight,
        );
    }

    /// All named hypotheses as `(from, to, relation, confidence)`.
    pub fn hypothesis_relations(&self) -> Vec<HypothesisView> {
        let mut out = Vec::new();
        for entry in self.hypotheses.iter() {
            let (from, to) = *entry.key();
            for rec in entry.value() {
                out.push(HypothesisView {
                    from,
                    to,
                    relation: rec.relation.clone(),
                    confidence_permille: rec.confidence_permille,
                });
            }
        }
        out.sort_by(|a, b| {
            (a.from, a.to, &a.relation).cmp(&(b.from, b.to, &b.relation))
        });
        out
    }

    /// A node is *verified* when at least one of its incident edges is an
    /// Observed edge. Hypothesis and dream bridges never make a node verified,
    /// so clean-up memory only snaps onto knowledge the graph actually saw.
    pub fn node_is_verified(&self, node: NodeId) -> bool {
        let out_has_observed = self
            .out_edges
            .get(&node)
            .map(|out| out.iter().any(|&(_, et, _)| et == EdgeType::Observed))
            .unwrap_or(false);
        if out_has_observed {
            return true;
        }
        self.in_edges
            .get(&node)
            .map(|inc| inc.iter().any(|&(_, et, _)| et == EdgeType::Observed))
            .unwrap_or(false)
    }

    /// Rough active-graph memory estimate in bytes. Covers everything the
    /// graph owns and pruning can reclaim: node vectors, edges, both adjacency
    /// lists, the LSH bucket index, and the token/label strings. The shared
    /// subword memo cache is process-wide, not graph-owned, so it is reported
    /// separately by `crate::subword::cache_bytes()` and folded into the
    /// process footprint used by the autonomous crawl memory guard.
    pub fn estimated_bytes(&self) -> u64 {
        let nodes = (self.nodes.len() as u64) * bytes_per_node::<WORDS>();
        let edges = (self.edges.len() as u64) * bytes_per_edge();
        // Every edge appears in both the out- and in-adjacency lists.
        let adjacency = (self.edges.len() as u64) * 2 * bytes_per_adj_entry();
        // LSH buckets hold node-id vectors that grow with the node count.
        let lsh = self.lsh.read().estimated_bytes() + self.token_lsh.read().estimated_bytes();
        // Token and label strings live on the heap alongside the nodes.
        let mut strings = 0u64;
        for n in self.nodes.iter() {
            if let Some(t) = &n.token {
                strings += t.len() as u64 + bytes_per_string_overhead();
            }
            if let Some(l) = &n.label {
                strings += l.len() as u64 + bytes_per_string_overhead();
            }
        }
        nodes + edges + adjacency + lsh + strings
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
        if depth == 0 {
            self.token_lsh.write().insert(id, &vector);
        }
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
                // Subword-blended vector: full-token hash (weight 3) bundled
                // with char 3-gram hashes so morphological relatives share
                // bits. Punctuation/numbers keep the plain hash exactly.
                let vector = crate::subword::subword_vector::<WORDS>(token);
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
            let enc = crate::subword::subword_vector::<WORDS>(tok);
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

    /// Add/increment a typed edge: carries a 4-bit schema mask (logical rules
    /// of the relation) and stamps the current temporal epoch. Schema bits
    /// accumulate on an existing edge (union), so a relation that is learned
    /// as both e.g. `is` (transitive) and `owns` (ownership) keeps both rules.
    pub fn add_edge_typed(
        &self,
        from: NodeId,
        to: NodeId,
        edge_type: EdgeType,
        horizon: Horizon,
        schema: SchemaMask,
        delta: u32,
    ) -> u32 {
        let key = (from, to, edge_type);
        let delta = delta.max(1);
        let epoch = self.epoch();
        // Scope the `edges` shard lock: it must be released before taking the
        // adjacency locks, since `outgoing()`/`incoming()` acquire them in the
        // opposite order (edges guard held -> adjacency lock would deadlock).
        let inserted = match self.edges.entry(key) {
            Entry::Occupied(mut slot) => {
                let e = slot.get_mut();
                e.weight.fetch_add(delta, Ordering::Relaxed);
                e.schema.insert(schema);
                false
            }
            Entry::Vacant(slot) => {
                slot.insert(Edge {
                    weight: AtomicU32::new(delta),
                    edge_type,
                    horizon,
                    schema,
                    epoch: AtomicU32::new(epoch),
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

    /// Add/increment an edge by an explicit integer `delta` (used for
    /// distance-decayed Hebbian co-occurrence weights). Default schema is
    /// `SchemaMask::NONE` unless the caller supplies one through
    /// `add_edge_typed`.
    pub fn add_edge_delta(
        &self,
        from: NodeId,
        to: NodeId,
        edge_type: EdgeType,
        horizon: Horizon,
        delta: u32,
    ) -> u32 {
        self.add_edge_typed(from, to, edge_type, horizon, SchemaMask::NONE, delta)
    }

    /// Schema mask of an edge (NONE if the edge does not exist).
    pub fn edge_schema(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> SchemaMask {
        self.edges
            .get(&(from, to, edge_type))
            .map(|e| e.schema)
            .unwrap_or(SchemaMask::NONE)
    }

    /// Temporal epoch of an edge (0 if the edge does not exist).
    pub fn edge_epoch(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> u32 {
        self.edges
            .get(&(from, to, edge_type))
            .map(|e| e.epoch.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    pub fn edge_weight(&self, from: NodeId, to: NodeId, edge_type: EdgeType) -> u32 {
        self.edges
            .get(&(from, to, edge_type))
            .map(|e| e.weight.load(Ordering::Relaxed))
            .unwrap_or(0)
    }

    /// Outgoing neighbours of `from`, optionally including synthetic edges.
    ///
    /// Hypothesis (abductive) edges are only returned when `allow_hypothesis`
    /// is true; strict factual traversal passes false.
    pub fn outgoing(&self, from: NodeId, allow_synthetic: bool) -> Vec<Neighbor> {
        self.outgoing_with(from, allow_synthetic, false)
    }

    pub fn outgoing_with(
        &self,
        from: NodeId,
        allow_synthetic: bool,
        allow_hypothesis: bool,
    ) -> Vec<Neighbor> {
        let keys: Vec<(NodeId, EdgeType, Horizon)> = match self.out_edges.get(&from) {
            Some(list) => list.iter().copied().collect(),
            None => return Vec::new(),
        };
        let mut out = Vec::with_capacity(keys.len());
        for (to, edge_type, horizon) in keys {
            if edge_type == EdgeType::Synthetic && !allow_synthetic {
                continue;
            }
            if edge_type == EdgeType::Hypothesis && !allow_hypothesis {
                continue;
            }
            let Some((weight, schema, epoch)) = self.edge_fields(from, to, edge_type) else {
                continue;
            };
            // Superseded temporal state: a newer epoch at the same pair wins.
            if epoch < self.newest_epoch_at(from, to) {
                continue;
            }
            out.push(Neighbor {
                node: to,
                weight,
                edge_type,
                horizon,
                schema,
                epoch,
            });
        }
        out
    }

    pub fn incoming(&self, to: NodeId, allow_synthetic: bool) -> Vec<Neighbor> {
        self.incoming_with(to, allow_synthetic, false)
    }

    pub fn incoming_with(
        &self,
        to: NodeId,
        allow_synthetic: bool,
        allow_hypothesis: bool,
    ) -> Vec<Neighbor> {
        let keys: Vec<(NodeId, EdgeType, Horizon)> = match self.in_edges.get(&to) {
            Some(list) => list.iter().copied().collect(),
            None => return Vec::new(),
        };
        let mut out = Vec::with_capacity(keys.len());
        for (from, edge_type, horizon) in keys {
            if edge_type == EdgeType::Synthetic && !allow_synthetic {
                continue;
            }
            if edge_type == EdgeType::Hypothesis && !allow_hypothesis {
                continue;
            }
            let Some((weight, schema, epoch)) = self.edge_fields(from, to, edge_type) else {
                continue;
            };
            if epoch < self.newest_epoch_at(from, to) {
                continue;
            }
            out.push(Neighbor {
                node: from,
                weight,
                edge_type,
                horizon,
                schema,
                epoch,
            });
        }
        out
    }

    /// Newest temporal epoch among the edges currently stored at `(from, to)`.
    fn newest_epoch_at(&self, from: NodeId, to: NodeId) -> u32 {
        let mut best = 0u32;
        for et in [EdgeType::Observed, EdgeType::Synthetic, EdgeType::Hypothesis] {
            if let Some(e) = self.edges.get(&(from, to, et)) {
                best = best.max(e.epoch.load(Ordering::Relaxed));
            }
        }
        best
    }

    /// Top-K closest nodes to `query` by exact POPCNT Hamming distance.
    /// Restricts results to nodes in the LSH candidate pool.
    pub fn top_k(&self, query: &HyperVector<WORDS>, k: usize) -> Vec<(NodeId, u32)> {
        let cands = self.lsh.read().candidates(query);
        let mut scored: Vec<(NodeId, u32)> = Vec::with_capacity(cands.len());
        for id in cands {
            if let Some(n) = self.nodes.get(&id) {
                scored.push((id, query.hamming_distance(&n.vector)));
            }
        }
        scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    /// Nearest-token search over the token vocabulary, bounded by `max_dist`.
    ///
    /// Uses the dedicated **token-only LSH index** so analogical decoding and
    /// slot unbinding stay sub-millisecond as the vocabulary grows past
    /// 250,000+ tokens. Candidates from the LSH (near + coarse families) are
    /// always re-ranked by **exact** POPCNT Hamming distance, so the ranking
    /// matches a linear scan whenever the true nearest token is in the pool.
    ///
    /// For small vocabularies (<= `TokenLshIndex::LINEAR_FALLBACK_MAX`) a full
    /// exact scan is used, which is both cheap and guarantees identical results
    /// to the historical implementation. On large vocabularies the LSH pool is
    /// trusted directly to keep latency flat.
    pub fn nearest_tokens(
        &self,
        query: &HyperVector<WORDS>,
        k: usize,
        max_dist: u32,
    ) -> Vec<(NodeId, u32)> {
        let vocab_len = self.token_map.len();
        let use_lsh = vocab_len > crate::lsh::TokenLshIndex::<WORDS>::LINEAR_FALLBACK_MAX;
        let mut scored: Vec<(NodeId, u32)> = if use_lsh {
            let cands = self.token_lsh.read().candidates(query);
            cands
                .into_iter()
                .filter_map(|id| {
                    let n = self.nodes.get(&id)?;
                    let d = query.hamming_distance(&n.vector);
                    (d <= max_dist).then_some((id, d))
                })
                .collect()
        } else {
            self.token_map
                .iter()
                .filter_map(|e| {
                    let id = *e.value();
                    let n = self.nodes.get(&id)?;
                    let d = query.hamming_distance(&n.vector);
                    (d <= max_dist).then_some((id, d))
                })
                .collect()
        };
        // On a large vocabulary an LSH miss (empty candidate pool) still needs
        // a bounded exact fallback, otherwise an unbind against a sparse probe
        // would wrongly report "no token". Only trigger when the pool is empty.
        if use_lsh && scored.is_empty() {
            scored = self
                .token_map
                .iter()
                .filter_map(|e| {
                    let id = *e.value();
                    let n = self.nodes.get(&id)?;
                    let d = query.hamming_distance(&n.vector);
                    (d <= max_dist).then_some((id, d))
                })
                .collect();
        }
        scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    /// Graph-aware content-token test: a token is a plausible entity mention
    /// when it is not an emergent Glue/Operator node, not a sentence terminator,
    /// not a negation marker and long enough to be a noun. Uses the graph's
    /// emergent role table instead of a hardcoded function-word list.
    pub fn is_content_role(&self, tok: &str, roles: &crate::roles::TokenRoles) -> bool {
        tok.len() >= 3
            && !tok.starts_with('#')
            && !roles.is_glue(tok)
            && !ends_sentence(tok)
            && !is_negation(tok)
    }

    /// Emergent structural role table (Glue / Operator vs Content Anchor),
    /// computed from the graph's own topology and cached. This is the
    /// zero-lexicon replacement for hardcoded function-word / stop-word lists.
    ///
    /// A small graph rebuilds on any size change so short sessions and tests
    /// always see exact roles. Once the graph is large (at or above
    /// `ROLE_CACHE_SMALL_GRAPH_NODES`), the cache is only rebuilt when the
    /// graph has grown or shrunk by at least `ROLE_CACHE_DELTA_NODES`, so a
    /// crawling ingest pass does not re-run the full-graph entropy scan on
    /// every page. Callers that need exact roles immediately (consolidation,
    /// explicit queries) use [`Self::refresh_structural_roles`].
    pub fn structural_roles(&self) -> Arc<crate::roles::TokenRoles> {
        let sig = (self.nodes.len(), self.edges.len());
        if let Some((nc, ec, roles)) = self.roles_cache.read().as_ref() {
            if (*nc, *ec) == sig {
                return Arc::clone(roles);
            }
            let large = sig.0 >= ROLE_CACHE_SMALL_GRAPH_NODES;
            let moved = sig.0.abs_diff(*nc) >= ROLE_CACHE_DELTA_NODES
                || sig.1.abs_diff(*ec) >= ROLE_CACHE_DELTA_NODES * 4;
            if large && !moved {
                return Arc::clone(roles);
            }
        }
        self.rebuild_structural_roles()
    }

    /// Rebuild the emergent role table unconditionally and cache it. Used on
    /// explicit consolidation/query so the role table reflects a graph change
    /// regardless of the delta threshold.
    pub fn refresh_structural_roles(&self) -> Arc<crate::roles::TokenRoles> {
        self.rebuild_structural_roles()
    }

    fn rebuild_structural_roles(&self) -> Arc<crate::roles::TokenRoles> {
        let sig = (self.nodes.len(), self.edges.len());
        let roles = Arc::new(crate::roles::TokenRoles::build(self));
        *self.roles_cache.write() = Some((sig.0, sig.1, Arc::clone(&roles)));
        roles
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
        let mut estimate = self.estimated_bytes();
        if estimate <= target_bytes {
            return (0, 0);
        }
        let edge_bytes = bytes_per_edge() + 2 * bytes_per_adj_entry();
        let node_bytes = bytes_per_node::<WORDS>();
        let str_overhead = bytes_per_string_overhead();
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
            if estimate <= target_bytes {
                break;
            }
            if self.remove_edge(from, to, et) {
                edges_removed += 1;
                estimate = estimate.saturating_sub(edge_bytes);
            }
        }

        // Still over budget: drop the lowest-activation context nodes.
        let mut nodes_removed = 0usize;
        if estimate > target_bytes {
            let mut candidates: Vec<(u32, u64, NodeId, u8, u64)> = self
                .nodes
                .iter()
                .map(|n| {
                    let mut bytes = node_bytes;
                    if let Some(t) = &n.token {
                        bytes += t.len() as u64 + str_overhead;
                    }
                    if let Some(l) = &n.label {
                        bytes += l.len() as u64 + str_overhead;
                    }
                    (
                        n.activation.load(Ordering::Relaxed),
                        n.last_touch.load(Ordering::Relaxed),
                        *n.key(),
                        n.depth,
                        bytes,
                    )
                })
                .collect();
            // Never evict depth-0 token nodes (they carry the vocabulary).
            candidates.retain(|&(_, _, _, depth, _)| depth > 0);
            candidates.sort_by_key(|&(act, touch, id, _, _)| (act, touch, id));
            for (_, _, id, _, bytes) in candidates {
                if estimate <= target_bytes {
                    break;
                }
                if self.remove_node(id) {
                    nodes_removed += 1;
                    estimate = estimate.saturating_sub(bytes);
                }
            }
        }
        // Drop pruned node ids from the LSH buckets so the index shrinks with
        // the graph and no longer yields candidates for dead nodes.
        if nodes_removed > 0 {
            let live: std::collections::HashSet<u32> = self.nodes.iter().map(|n| n.id).collect();
            self.lsh.write().compact(&live);
        }
        (edges_removed, nodes_removed)
    }

    /// Single-pass Hebbian training over a token stream (whitespace excluded).
    /// Train on a whole token stream (single pass) and then run the temporal
    /// state pass: every document advances the epoch, and exclusive state
    /// relations (ownership / location / status) update or supersede the
    /// previous value so outdated facts are excluded from current-state reads.
    pub fn train_tokens(&self, tokens: &[String]) {
        self.tick_epoch();
        self.train_chunk(tokens, &[], &[]);
        self.record_states_from_tokens(tokens);
        self.record_coref_from_tokens(tokens);
    }

    /// Emergent coreference post-pass (Module A).
    ///
    /// After the graph is trained, detect Anaphora Nodes from their topology
    /// ([`crate::subword::detect_anaphora`]) - short, slot-filling tokens that
    /// follow an active content entity - then walk the stream again with a
    /// sentence-local [`crate::subword::CorefRegister`] and tag a `COREF` edge
    /// from each anaphor to its antecedent. No pronoun word list: both the
    /// anaphor class and the antecedent compatibility are derived from the
    /// graph's own statistics.
    pub fn record_coref_from_tokens(&self, tokens: &[String]) {
        let anaphora = crate::subword::detect_anaphora(self, tokens);
        if anaphora.is_empty() {
            return;
        }
        let mut coref = crate::subword::CorefRegister::with_anaphora(anaphora);
        for token in tokens {
            let resolved = coref
                .resolve(token)
                .map(|e| self.token_node(e));
            if let Some(ante) = resolved {
                let tok_node = self.token_node(token);
                if ante != tok_node {
                    self.add_edge_typed(
                        tok_node,
                        ante,
                        EdgeType::Observed,
                        Horizon::LongRange,
                        SchemaMask::COREF,
                        1,
                    );
                }
            }
            if ends_sentence(token) {
                coref.reset();
            } else if crate::subword::is_content_token(token) {
                coref.remember(token);
            }
        }
    }

    /// Scan sentences for exclusive state relations (`subject <state-verb>
    /// [determiner] object`) and record the current value, superseding any
    /// previous different value. State-change verbs (`sold`, `bought`, `lost`,
    /// `moved`, ...) and negated relations (`does not own`) supersede the
    /// subject's previous state of the same kind (ownership / location).
    ///
    /// Deterministic; only touches node ids already created by training.
    pub fn record_states_from_tokens(&self, tokens: &[String]) {
        // Split into sentences.
        let mut sentences: Vec<Vec<String>> = Vec::new();
        let mut cur: Vec<String> = Vec::new();
        for tok in tokens {
            cur.push(tok.clone());
            if ends_sentence(tok) {
                sentences.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            sentences.push(cur);
        }
        for sentence in sentences {
            self.record_states_in_sentence(&sentence);
        }
    }

    fn record_states_in_sentence(&self, sentence: &[String]) {
        let n = sentence.len();
        let roles = self.structural_roles();
        // The sentence's leading content word is its subject; inherited across
        // conjunctions ("Alice sold her car and bought a boat"). Content words
        // exclude emergent Glue/Operator nodes (no lexical list).
        let Some(subject_tok) = sentence
            .iter()
            .find(|t| crate::subword::is_content_token_roles(t, &roles) && !is_negation(t) && !ends_sentence(t))
        else {
            return;
        };
        let Some(subject_id) = self.token_map.get(subject_tok.as_str()).map(|v| *v.value()) else {
            return;
        };
        for i in 0..n {
            let negated_clause = is_negation(&sentence[i]);
            let Some((kind, effect)) = state_effect(&sentence[i]) else {
                continue;
            };
            // Object: last content word in the clause after the relation, up to
            // the sentence end or a clause conjunction ("and"/"but") or the next
            // state verb. This picks the noun head (`car`, not `red`).
            let mut obj_tok: Option<&String> = None;
            for t in &sentence[i + 1..] {
                if ends_sentence(t)
                    || t.eq_ignore_ascii_case("and")
                    || t.eq_ignore_ascii_case("but")
                {
                    break;
                }
                if state_effect(t).is_some() {
                    break;
                }
                if crate::subword::is_content_token_roles(t, &roles) && !is_negation(t) {
                    obj_tok = Some(t);
                }
            }
            let relation = &sentence[i];
            match effect {
                StateEffect::Set if !negated_clause => {
                    let Some(obj_tok) = obj_tok else { continue };
                    let Some(obj_id) = self.token_map.get(obj_tok.as_str()).map(|v| *v.value())
                    else {
                        continue;
                    };
                    self.record_state(subject_id, kind, relation, obj_id);
                }
                StateEffect::Clear => {
                    // A removal verb clears the current value (or, when the
                    // sentence names an object, only that object).
                    if let Some(obj_tok) = obj_tok {
                        if let Some(obj_id) =
                            self.token_map.get(obj_tok.as_str()).map(|v| *v.value())
                        {
                            if let Some((cur, _)) = self.current_state(subject_id, kind) {
                                if cur == obj_id {
                                    self.clear_state(subject_id, kind, relation);
                                }
                            }
                        }
                    } else {
                        self.clear_state(subject_id, kind, relation);
                    }
                }
                StateEffect::Set => {
                    // Negated assertion (`does not own ...`): the stated value
                    // is not held; clear the current value when it matches.
                    if let Some(obj_tok) = obj_tok {
                        if let Some(obj_id) =
                            self.token_map.get(obj_tok.as_str()).map(|v| *v.value())
                        {
                            if let Some((cur, _)) = self.current_state(subject_id, kind) {
                                if cur == obj_id {
                                    self.clear_state(subject_id, kind, relation);
                                }
                            }
                        }
                    } else {
                        self.clear_state(subject_id, kind, relation);
                    }
                }
            }
        }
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
        // Sentence-local condition scope the current sentence is under
        // (None = unconditional). Coreference is a post-pass
        // (`record_coref_from_tokens`) so the emergent anaphora table is
        // derived from the fully-trained graph.
        let mut sentence_tokens: Vec<String> = Vec::new();
        let mut scope: Option<crate::subword::ConditionScope> = None;
        for (i, token) in tokens.iter().enumerate() {
            let tok_node = self.token_node(token);
            // Condition scope: a sentence that opens with If/When/Unless defines
            // a scope for its remainder. The condition text is read from the
            // tokens up to the comma (or sentence end), including lookahead, so
            // the key is complete from the sentence's first token. Edges created
            // inside the scope are tagged CONDITIONAL, and a scope anchor node
            // (`cond[if:...]`) links every token of the sentence.
            if sentence_tokens.is_empty() && crate::subword::is_condition_opener(token) {
                let mut cond: Vec<String> = Vec::new();
                let scan_len = tokens.len() + lookahead.len();
                let mut idx = i + 1;
                while idx < scan_len {
                    let t = if idx < tokens.len() {
                        &tokens[idx]
                    } else {
                        &lookahead[idx - tokens.len()]
                    };
                    if t == "," || ends_sentence(t) {
                        break;
                    }
                    cond.push(t.clone());
                    idx += 1;
                }
                if !cond.is_empty() {
                    scope = Some(crate::subword::ConditionScope {
                        opener: token.to_ascii_lowercase(),
                        condition: cond.join(" ").to_ascii_lowercase(),
                    });
                }
            }
            let scope_schema = if scope.is_some() {
                SchemaMask::CONDITIONAL
            } else {
                SchemaMask::NONE
            };
            if let Some(sc) = &scope {
                let sc_node = self.scope_node(sc);
                self.add_edge_typed(
                    sc_node,
                    tok_node,
                    EdgeType::Observed,
                    Horizon::Immediate,
                    SchemaMask::CONDITIONAL,
                    1,
                );
                self.touch(sc_node);
            }
            sentence_tokens.push(token.clone());
            // Relation schema carried by edges into this token: a relational
            // word ("owns", "causes", "is", "next") types both the edge that
            // reaches it (subject -> relation) and the edge it reaches
            // (relation -> object), so multi-hop traversal can apply its rules.
            let incoming_schema = infer_schema(token).union(scope_schema);
            let mut ctx_node = None;
            if !context.is_empty() {
                let ctx_vec = self.context_vector(&context);
                let node = self.find_or_create_context_labeled(
                    &ctx_vec,
                    Self::context_label(&context),
                );
                self.add_edge_typed(
                    node,
                    tok_node,
                    EdgeType::Observed,
                    Horizon::Immediate,
                    incoming_schema,
                    1,
                );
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
                    self.add_edge_typed(
                        legacy_node,
                        tok_node,
                        EdgeType::Observed,
                        Horizon::Immediate,
                        incoming_schema,
                        1,
                    );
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
                    // A relation word types the edges on both sides of it.
                    let schema = incoming_schema.union(infer_schema(next));
                    self.add_edge_typed(
                        tok_node,
                        to,
                        EdgeType::Observed,
                        Horizon::ShortRange,
                        schema,
                        delta,
                    );
                    if ends_sentence(next) {
                        break;
                    }
                }
            }
            self.touch(tok_node);
            if ends_sentence(token) {
                context.clear();
                sentence_tokens.clear();
                scope = None;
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

    /// Drop **redundant cross-sentence context nodes**.
    ///
    /// Training indexes two depth-1 context keys per token: the sentence-local
    /// key (the tokens since the last sentence break) and a full-window key
    /// that may span a sentence break. The full-window key is only needed when
    /// it *disambiguates* a prompt that spans sentences (e.g. "Alice owns a red
    /// car. The door is" vs "Bob owns a blue bike. The door is"). When the
    /// full-window node's outgoing Observed token set is identical to the
    /// sentence-local node for its suffix (after the last sentence break), and
    /// that local node has a single successor, the full-window node adds no
    /// information: it is a duplicate that costs a node, its vector and its
    /// edges. Dropping it trims context-node bloat without changing any recall
    /// path (the sentence-local node answers the same prompt).
    ///
    /// Returns `(nodes_removed, edges_removed)`. Deterministic: nodes are
    /// visited in ascending id order and the decision is a pure set comparison.
    pub fn compact_context_nodes(&self) -> (usize, usize) {
        use std::collections::{BTreeSet, HashMap};
        let edges_before = self.edge_count();
        // Snapshot depth-1 nodes first: never hold a DashMap iterator while
        // re-entering the same maps (writer-preferring shard locks).
        let mut ctx: Vec<(NodeId, String, BTreeSet<String>)> = Vec::new();
        for entry in self.nodes.iter() {
            let n = entry.value();
            if n.depth != 1 {
                continue;
            }
            let Some(lbl) = n.label.clone() else { continue };
            let succ: BTreeSet<String> = self
                .outgoing(n.id, false)
                .into_iter()
                .filter(|nb| nb.edge_type == EdgeType::Observed)
                .filter_map(|nb| self.nodes.get(&nb.node).and_then(|x| x.token.clone()))
                .collect();
            ctx.push((n.id, lbl, succ));
        }
        // Index sentence-local nodes by label text (nodes whose window has no
        // sentence terminator). Map value: (node id, successors).
        let mut local: HashMap<String, (NodeId, BTreeSet<String>)> = HashMap::new();
        for (id, lbl, succ) in &ctx {
            if !label_has_sentence_break(lbl) {
                local.insert(lbl.clone(), (*id, succ.clone()));
            }
        }
        let mut to_drop: Vec<NodeId> = Vec::new();
        for (id, lbl, succ) in &ctx {
            if !label_has_sentence_break(lbl) {
                continue;
            }
            let Some(suffix_key) = sentence_local_suffix_label(lbl) else { continue };
            let Some((_lid, lsucc)) = local.get(&suffix_key) else { continue };
            // Redundant only when the local node alone already yields the same
            // (single) successor. If the local node fans out, the full-window
            // node may be the disambiguating key - keep it.
            if lsucc.len() == 1 && lsucc == succ {
                to_drop.push(*id);
            }
        }
        to_drop.sort_unstable();
        let mut removed = 0usize;
        for id in to_drop {
            if self.remove_node(id) {
                removed += 1;
            }
        }
        if removed > 0 {
            // Drop the removed ids from the LSH so it does not keep yielding
            // dead candidates, mirroring `prune`.
            let live: std::collections::HashSet<u32> = self.nodes.iter().map(|n| n.id).collect();
            self.lsh.write().compact(&live);
        }
        let edges_removed = edges_before.saturating_sub(self.edge_count());
        (removed, edges_removed)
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
                    schema: e.schema,
                    epoch: e.epoch.load(Ordering::Relaxed),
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
            epoch: self.epoch(),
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
            let is_token = node.token.is_some();
            if let Some(tok) = node.token {
                graph.token_map.insert(tok, node.id);
            }
            graph.lsh.write().insert(node.id, &node.vector);
            if is_token {
                graph.token_lsh.write().insert(node.id, &node.vector);
            }
        }
        for edge in snapshot.edges {
            graph.edges.insert(
                (edge.from, edge.to, edge.edge_type),
                Edge {
                    weight: AtomicU32::new(edge.weight),
                    edge_type: edge.edge_type,
                    horizon: edge.horizon,
                    schema: edge.schema,
                    epoch: AtomicU32::new(edge.epoch),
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
        graph.epoch.store(snapshot.epoch.max(1), Ordering::Relaxed);
        graph
    }
}

/// True when a `ctx[...]` label's token window contains a sentence terminator
/// anywhere (i.e. it is a cross-sentence / full-window context key).
fn label_has_sentence_break(label: &str) -> bool {
    let Some(inner) = label.strip_prefix("ctx[").and_then(|s| s.strip_suffix(']')) else {
        return false;
    };
    crate::tokenizer::Tokenizer::tokenize(inner)
        .into_iter()
        .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
        .any(|t| ends_sentence(&t.text))
}

/// The sentence-local key for a cross-sentence `ctx[...]` label: the tokens
/// after its last sentence terminator, rebuilt as a `ctx[...]` label.
fn sentence_local_suffix_label(label: &str) -> Option<String> {
    let inner = label.strip_prefix("ctx[")?.strip_suffix(']')?;
    let toks: Vec<String> = crate::tokenizer::Tokenizer::tokenize(inner)
        .into_iter()
        .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
        .map(|t| t.text)
        .collect();
    let last_break = toks.iter().rposition(|t| ends_sentence(t))?;
    let suffix = &toks[last_break + 1..];
    if suffix.is_empty() {
        return None;
    }
    SparseGraph::<1>::context_label(suffix)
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
    /// 4-bit relation schema (v3 snapshots; `NONE` when migrated from v1/v2).
    #[serde(default)]
    pub schema: SchemaMask,
    /// Temporal epoch the edge was written in (v3 snapshots; 1 when migrated).
    #[serde(default = "default_epoch")]
    pub epoch: u32,
}

fn default_epoch() -> u32 {
    1
}

/// Persisted temporal state registry (current exclusive states + superseded
/// history). Encoded as a trailer after the v3 graph payload; readers that
/// predate it ignore the trailing bytes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TemporalStateSnapshot {
    pub current: Vec<StateEntry>,
    pub superseded: Vec<SupersededEntry>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateEntry {
    pub subject: NodeId,
    pub kind: u8,
    pub object: NodeId,
    pub relation: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SupersededEntry {
    pub subject: NodeId,
    pub object: NodeId,
    pub kind: u8,
    pub epoch: u32,
}

/// Full graph snapshot for binary `.hsg` persistence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphSnapshot<const WORDS: usize> {
    pub seed: u64,
    pub clock: u64,
    pub next_id: NodeId,
    pub nodes: Vec<NodeSnapshot<WORDS>>,
    pub edges: Vec<EdgeSnapshot>,
    /// Current temporal epoch of the graph (v3; 1 when migrated from v1/v2).
    #[serde(default = "default_epoch")]
    pub epoch: u32,
}

/// Legacy v1/v2 edge record (no schema, no epoch). Used only to migrate old
/// snapshots: bincode ignores serde defaults, so a different struct layout is
/// required to decode payloads written before the typed-edge format existed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeSnapshotLegacy {
    pub from: NodeId,
    pub to: NodeId,
    pub edge_type: EdgeType,
    pub horizon: Horizon,
    pub weight: u32,
}

/// Legacy v1/v2 graph snapshot payload.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphSnapshotLegacy<const WORDS: usize> {
    pub seed: u64,
    pub clock: u64,
    pub next_id: NodeId,
    pub nodes: Vec<NodeSnapshot<WORDS>>,
    pub edges: Vec<EdgeSnapshotLegacy>,
}

impl<const WORDS: usize> GraphSnapshotLegacy<WORDS> {
    /// Upgrade a legacy snapshot to the current format. Edges get the schema
    /// inferred from their target token when available, otherwise `NONE`;
    /// all edges start at epoch 1.
    pub fn upgrade(self) -> GraphSnapshot<WORDS> {
        let edges = self
            .edges
            .into_iter()
            .map(|e| EdgeSnapshot {
                from: e.from,
                to: e.to,
                edge_type: e.edge_type,
                horizon: e.horizon,
                weight: e.weight,
                schema: SchemaMask::NONE,
                epoch: 1,
            })
            .collect();
        GraphSnapshot {
            seed: self.seed,
            clock: self.clock,
            next_id: self.next_id,
            nodes: self.nodes,
            edges,
            epoch: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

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

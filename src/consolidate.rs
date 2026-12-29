//! Recursive hierarchical abstraction ("concept super-nodes").
//!
//! Idle graph consolidation detects groups of nodes whose incoming/outgoing
//! neighbours largely overlap — i.e. tokens/entities used in the same
//! structural roles — and synthesizes parent AbstractSuperNodes up to three
//! levels deep:
//!
//!   depth 2: Token    -> Category
//!   depth 3: Category -> Theme
//!   depth 4: Theme    -> Archetype
//!
//! The parent fingerprint is the majority bundle of the group's vectors, so
//! unseen combinations of members resolve to a shared structural concept.

use crate::graph::{EdgeType, Horizon, NodeId, SparseGraph};
use crate::hypervector::HyperVector;
use std::collections::{HashMap, HashSet};

/// Historical overlap-similarity threshold (permille); retained for callers
/// that still reference it. Consolidation now clusters with the integer
/// Jaccard threshold below.
pub const CLUSTER_SIMILARITY_PERMILLE: u32 = 500;
/// Jaccard similarity threshold (permille) for two structural signatures to
/// eke out the same cluster. `jaccard = inter / union`, purely integer.
pub const CLUSTER_JACCARD_PERMILLE: u32 = 400;
/// Minimum bundle-centroid similarity (permille) for two *super-nodes* to
/// merge. Used for the Category -> Domain (and deeper) steps, where the node
/// vectors are bundle centroids over 8192-bit hypervectors.
pub const CLUSTER_CENTROID_PERMILLE: u32 = 600;
/// Minimum shared-neighbour set size to attempt a merge.
pub const MIN_SIGNATURE_SIZE: usize = 2;
/// Maximum number of clusters created in one consolidation pass.
pub const MAX_CLUSTERS_PER_LEVEL: usize = 64;

/// Human-readable name of a hierarchy depth: 2 = Category (from instances),
/// 3 = Domain (from categories), 4 = Archetype (from domains).
pub fn level_name(depth: u8) -> &'static str {
    match depth {
        2 => "category",
        3 => "domain",
        4 => "archetype",
        _ => "instance",
    }
}

#[derive(Clone, Debug, Default)]
pub struct ConsolidationReport {
    pub created: Vec<(u8, usize, String)>, // (depth, member count, label)
    pub total_created: usize,
}

/// Jaccard similarity of two neighbour sets in permille (integer only).
pub fn jaccard_permille(a: &HashSet<NodeId>, b: &HashSet<NodeId>) -> u32 {
    if a.is_empty() && b.is_empty() {
        return 0;
    }
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    ((inter * 1000) / union.max(1)) as u32
}

/// Overlap coefficient (inter / min(|a|, |b|)) in permille.
pub fn overlap_permille(a: &HashSet<NodeId>, b: &HashSet<NodeId>) -> u32 {
    let min_len = a.len().min(b.len());
    if min_len == 0 {
        return 0;
    }
    let inter = a.intersection(b).count();
    ((inter * 1000) / min_len) as u32
}

impl<const WORDS: usize> SparseGraph<WORDS> {
    /// Build a structural signature for `node` from its observed
    /// incoming + outgoing neighbours, excluding self loops, depth-1 context
    /// nodes (those are position-specific and would defeat overlap) and
    /// *ancestor* super-nodes (depth strictly greater than the node's own).
    ///
    /// Excluding ancestors is what makes consolidation idempotent: creating a
    /// deeper parent adds an edge from that parent to the node, which must not
    /// perturb the node's own signature on a later pass.
    pub fn signature(&self, node: NodeId) -> HashSet<NodeId> {
        let mut sig = HashSet::new();
        let own_depth = self.nodes.get(&node).map(|n| n.depth).unwrap_or(0);
        let mut consider = |other: NodeId| {
            if other == node {
                return;
            }
            if let Some(n) = self.nodes.get(&other) {
                if n.depth != 1 && n.depth <= own_depth {
                    sig.insert(other);
                }
            }
        };
        for nb in self.outgoing(node, false) {
            consider(nb.node);
        }
        for nb in self.incoming(node, false) {
            consider(nb.node);
        }
        sig
    }

    /// Run recursive hierarchical consolidation:
    ///
    ///   * depth-0 tokens   -> depth-2 **Category** super-nodes
    ///     (plus topology-discovered relation-role categories
    ///      `rel-subj[...]` / `rel-obj[...]`);
    ///   * depth-2 Category -> depth-3 **Domain** super-nodes;
    ///   * depth-3 Domain   -> depth-4 **Archetype** super-nodes.
    ///
    /// Instance -> Category grouping uses Jaccard neighbour overlap; Category
    /// -> Domain (and deeper) additionally requires **bundle-centroid
    /// similarity** (the parent vectors are 8192-bit majority bundles, so two
    /// categories merge only when both their structural neighbourhoods and
    /// their semantic centroids agree). All similarity is integer permille.
    /// Stops at `max_depth` (capped at 4).
    pub fn consolidate_concepts(&self, max_depth: u8) -> ConsolidationReport {
        let mut report = ConsolidationReport::default();
        let max_depth = max_depth.clamp(2, 4);
        // Consolidation is an explicit graph operation: refresh the emergent
        // role table so it reflects the current topology regardless of the
        // page-crawl delta cache in `structural_roles()`.
        self.refresh_structural_roles();
        // Relation-role concepts first: entities that share a topology-discovered
        // relation become a depth-2 super-node (`rel-subj[...]` / `rel-obj[...]`).
        let rel_created = self.consolidate_relations();
        for _ in 0..rel_created {
            report.total_created += 1;
        }
        // (source_depth, target_depth, require_centroid):
        //   tokens     -> categories : Jaccard neighbour overlap;
        //   categories -> domains    : Jaccard + bundle-centroid similarity;
        //   domains    -> archetypes : Jaccard + bundle-centroid similarity.
        let levels = [(0u8, 2u8, false), (2, 3, true), (3, 4, true)];
        for (source_depth, target_depth, require_centroid) in levels {
            if target_depth > max_depth {
                break;
            }
            self.consolidate_level(
                source_depth,
                target_depth,
                require_centroid,
                &mut report,
            );
        }
        report
    }

    /// Group nodes at `source_depth` by structural-signature Jaccard overlap
    /// (and, for super-nodes, bundle-centroid similarity) and synthesize
    /// `target_depth` parent nodes. Returns the number created.
    fn consolidate_level(
        &self,
        source_depth: u8,
        target_depth: u8,
        require_centroid: bool,
        report: &mut ConsolidationReport,
    ) -> usize {
        // 1. Collect candidate nodes at this depth and their signatures.
        let mut candidates: Vec<(NodeId, HashSet<NodeId>)> = Vec::new();
        // Snapshot ids first: `signature` re-enters `nodes`/`out_edges`/
        // `in_edges`, which deadlocks if a writer parks on the shard whose
        // iterator guard we would still hold.
        let source_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|n| n.depth == source_depth)
            .map(|n| n.id)
            .collect();
        for id in source_ids {
            let sig = self.signature(id);
            if sig.len() >= MIN_SIGNATURE_SIZE {
                candidates.push((id, sig));
            }
        }
        if candidates.len() < 2 {
            return 0;
        }
        // Deterministic order for reproducible cluster formation.
        candidates.sort_by_key(|(id, _)| *id);

        // 2. Greedy clustering: assign each node to the first existing cluster
        //    whose representative signature has Jaccard overlap >= threshold
        //    (and, for super-nodes, whose bundle centroid is similar enough).
        //    The representative is the first member (stable, so idempotent).
        let mut clusters: Vec<(NodeId, Vec<NodeId>, HashSet<NodeId>)> = Vec::new();
        for (id, sig) in &candidates {
            let mut placed = false;
            for (rep_id, members, rep_sig) in clusters.iter_mut() {
                if jaccard_permille(sig, rep_sig) < CLUSTER_JACCARD_PERMILLE {
                    continue;
                }
                if require_centroid
                    && self.centroid_similarity(*id, *rep_id) < CLUSTER_CENTROID_PERMILLE
                {
                    continue;
                }
                members.push(*id);
                placed = true;
                break;
            }
            if !placed {
                clusters.push((*id, vec![*id], sig.clone()));
            }
        }

        // 3. Keep only clusters with at least 2 members; cap the count.
        clusters.retain(|(_, members, _)| members.len() >= 2);
        clusters.truncate(MAX_CLUSTERS_PER_LEVEL);

        let mut created = 0usize;
        for (_, members, _) in &clusters {
            // Don't create duplicate parents for the exact same member set.
            let label = self.cluster_label(members);
            if self.has_supernode_for(target_depth, &label) {
                continue;
            }
            let parent_vec = self.bundle_children(members);
            let parent_id = self.alloc_node_labeled(
                parent_vec,
                None,
                Some(label.clone()),
                target_depth,
            );
            // Observed membership edges: parent -> member (IS_A / abstraction)
            // and member -> parent (instance_of), tagged LongRange.
            for &m in members {
                if self.node_exists(m) {
                    self.add_edge(parent_id, m, EdgeType::Observed, Horizon::LongRange);
                    self.add_edge(m, parent_id, EdgeType::Observed, Horizon::LongRange);
                }
            }
            report
                .created
                .push((target_depth, members.len(), label));
            report.total_created += 1;
            created += 1;
        }
        created
    }

    /// Similarity in permille between two nodes' **bundle-centroid** vectors
    /// (the 8192-bit majority bundles that give super-nodes their meaning).
    /// Returns 0 when either node is missing.
    pub fn centroid_similarity(&self, a: NodeId, b: NodeId) -> u32 {
        match (self.nodes.get(&a), self.nodes.get(&b)) {
            (Some(na), Some(nb)) => na.vector.similarity_permille(&nb.vector),
            _ => 0,
        }
    }

    fn node_exists(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    /// Majority-bundle of the children's vectors -> the parent's fingerprint.
    fn bundle_children(&self, members: &[NodeId]) -> HyperVector<WORDS> {
        let mut parts: Vec<HyperVector<WORDS>> = Vec::with_capacity(members.len());
        for &m in members {
            if let Some(n) = self.nodes.get(&m) {
                parts.push(n.vector.clone());
            }
        }
        if parts.is_empty() {
            return HyperVector::zero();
        }
        HyperVector::bundle(&parts)
    }

    /// Deterministic label from the first few member tokens/ids.
    fn cluster_label(&self, members: &[NodeId]) -> String {
        let mut names: Vec<String> = members
            .iter()
            .take(3)
            .map(|&id| {
                self.nodes
                    .get(&id)
                    .map(|n| {
                        n.token
                            .clone()
                            .or_else(|| n.label.clone())
                            .unwrap_or_else(|| format!("n{id}"))
                    })
                    .unwrap_or_else(|| format!("n{id}"))
            })
            .collect();
        names.sort();
        format!("concept[{}]", names.join("+"))
    }

    fn has_supernode_for(&self, depth: u8, label: &str) -> bool {
        self.nodes
            .iter()
            .any(|n| n.depth == depth && n.label.as_deref() == Some(label))
    }

    /// Read-only summary of super-node levels: returns the number of nodes at
    /// depth 2, 3 and 4.
    pub fn supernode_levels(&self) -> [usize; 3] {
        let counts = self.node_depth_counts();
        [counts[2], counts[3], counts[4]]
    }

    /// Topology-driven relation consolidation: group tokens that play the same
    /// *relational role* into depth-2 concept super-nodes.
    ///
    /// Relations are discovered from graph topology alone (no hardcoded verb
    /// list): a token is a relation if it bridges multiple `(subject, object)`
    /// pairs. For each discovered relation we then cluster:
    ///   * its subjects  -> a `rel-subj[relation]` super-node, and
    ///   * its objects   -> a `rel-obj[relation]` super-node,
    /// so entities that share a relation become a structural concept (e.g. all
    /// things owned, all things driven). Super-nodes are created with Observed
    /// membership edges and are idempotent across passes.
    ///
    /// Returns the number of super-nodes created.
    pub fn consolidate_relations(&self) -> usize {
        let bridges = crate::analogy::discover_relational_bridges(self);
        if bridges.is_empty() {
            return 0;
        }
        let triples = crate::analogy::extract_triples_with_bridges(self, &bridges, 4096);
        if triples.is_empty() {
            return 0;
        }
        let mut subjects: HashMap<String, Vec<String>> = HashMap::new();
        let mut objects: HashMap<String, Vec<String>> = HashMap::new();
        for t in &triples {
            subjects
                .entry(t.relation.clone())
                .or_default()
                .push(t.subject.clone());
            objects
                .entry(t.relation.clone())
                .or_default()
                .push(t.object.clone());
        }
        let mut created = 0usize;
        for (role, groups) in [("rel-subj", &subjects), ("rel-obj", &objects)] {
            // Deterministic relation order so super-node ids are reproducible
            // across runs (HashMap iteration order is otherwise arbitrary).
            let mut rels: Vec<&String> = groups.keys().collect();
            rels.sort();
            for rel in rels {
                let members = &groups[rel];
                let mut member_ids: Vec<NodeId> = Vec::new();
                for tok in members {
                    if let Some(id) = self.token_map.get(tok.as_str()).map(|v| *v.value()) {
                        if !member_ids.contains(&id) {
                            member_ids.push(id);
                        }
                    }
                }
                member_ids.sort();
                if member_ids.len() < 2 {
                    continue;
                }
                let label = format!("{role}[{rel}]");
                if self.has_supernode_for(2, &label) {
                    continue;
                }
                let parent_vec = self.bundle_children(&member_ids);
                let parent_id = self.alloc_node_labeled(parent_vec, None, Some(label), 2);
                for &m in &member_ids {
                    if self.node_exists(m) {
                        self.add_edge(parent_id, m, EdgeType::Observed, Horizon::LongRange);
                        self.add_edge(m, parent_id, EdgeType::Observed, Horizon::LongRange);
                    }
                }
                created += 1;
            }
        }
        created
    }
}

/// Group members of a node by common neighbour id (utility for reports).
pub fn shared_neighbours(
    a: &HashSet<NodeId>,
    b: &HashSet<NodeId>,
) -> HashMap<NodeId, usize> {
    let mut out = HashMap::new();
    for id in a.intersection(b) {
        *out.entry(*id).or_insert(0) += 1;
    }
    out
}

/// Report from one abductive gap-detection pass.
#[derive(Clone, Debug, Default)]
pub struct AbductionReport {
    /// Hypothesis edges created.
    pub proposed: usize,
    /// Super-nodes that had at least one gap.
    pub gaps_found: usize,
}

impl<const WORDS: usize> SparseGraph<WORDS> {
    /// Abductive gap detection over high-density super-nodes.
    ///
    /// A super-node (depth 2..=4) that is well connected (degree >=
    /// `MIN_GAP_DEGREE`) implicitly asserts that its members share a structural
    /// role. If two members of the same super-node share an Observed neighbour
    /// `C` but one of them lacks the direct edge to `C`, that edge is a *gap*:
    /// the super-node predicts it, the graph has not seen it. We propose it as
    /// a scored `Hypothesis` edge (never Observed), with weight = the number of
    /// other members supporting the prediction.
    ///
    /// Returns the number of hypotheses proposed. Deterministic: super-nodes
    /// are scanned in id order, members and neighbours in id order.
    pub fn abduct_gaps(&self, max_proposals: usize) -> AbductionReport {
        let mut report = AbductionReport::default();
        if max_proposals == 0 {
            return report;
        }
        // Super-nodes (depth 2..=4) in deterministic id order.
        let mut supers: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|e| {
                let d = e.value().depth;
                d >= 2 && d <= 4
            })
            .map(|e| *e.key())
            .collect();
        supers.sort();
        for sup in supers {
            if report.proposed >= max_proposals {
                break;
            }
            // Members: the super-node's depth-0/2 children (Observed outgoing).
            let mut members: Vec<NodeId> = self
                .outgoing(sup, false)
                .into_iter()
                .map(|n| n.node)
                .filter(|id| {
                    self.nodes
                        .get(id)
                        .map(|n| n.depth < self.nodes.get(&sup).map(|s| s.depth).unwrap_or(4))
                        .unwrap_or(false)
                })
                .collect();
            members.sort();
            members.dedup();
            if members.len() < 2 {
                continue;
            }
            // Observed neighbours of each member (depth-0 tokens only).
            let mut member_nbs: Vec<(NodeId, Vec<NodeId>)> = Vec::with_capacity(members.len());
            for &m in &members {
                let mut nbs: Vec<NodeId> = self
                    .outgoing(m, false)
                    .into_iter()
                    .chain(self.incoming(m, false).into_iter())
                    .map(|n| n.node)
                    .filter(|id| {
                        id != &m
                            && self
                                .nodes
                                .get(id)
                                .map(|n| n.depth == 0)
                                .unwrap_or(false)
                    })
                    .collect();
                nbs.sort();
                nbs.dedup();
                member_nbs.push((m, nbs));
            }
            let mut gaps_here = 0usize;
            for &(m, ref nbs) in &member_nbs {
                // Candidate targets: neighbours of the *other* members that `m`
                // does not itself have an Observed link to.
                let mut candidates: Vec<NodeId> = Vec::new();
                for (om, onbs) in &member_nbs {
                    if *om == m {
                        continue;
                    }
                    for &c in onbs {
                        if !nbs.contains(&c) && !candidates.contains(&c) {
                            candidates.push(c);
                        }
                    }
                }
                candidates.sort();
                for c in candidates {
                    if report.proposed >= max_proposals {
                        break;
                    }
                    // Support: how many other members also neighbour c.
                    let support = member_nbs
                        .iter()
                        .filter(|(om, onbs)| *om != m && onbs.contains(&c))
                        .count();
                    if support == 0 {
                        continue;
                    }
                    // Propose the hypothesis edge m -> c with support weight.
                    self.add_edge_typed(
                        m,
                        c,
                        EdgeType::Hypothesis,
                        Horizon::LongRange,
                        crate::graph::SchemaMask::HYPOTHESIS,
                        support as u32,
                    );
                    report.proposed += 1;
                    gaps_here += 1;
                }
            }
            if gaps_here > 0 {
                report.gaps_found += 1;
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{TokenKind, Tokenizer};

    fn train(g: &SparseGraph<32>, text: &str) {
        let toks: Vec<String> = Tokenizer::tokenize(text)
            .into_iter()
            .filter(|t| t.kind != TokenKind::Whitespace)
            .map(|t| t.text)
            .collect();
        g.train_tokens(&toks);
    }

    #[test]
    fn jaccard_is_integer_and_monotone() {
        let a: HashSet<NodeId> = [1, 2, 3].into_iter().collect();
        let b: HashSet<NodeId> = [1, 2, 3].into_iter().collect();
        let c: HashSet<NodeId> = [1, 2, 4].into_iter().collect();
        assert_eq!(jaccard_permille(&a, &b), 1000);
        assert!(jaccard_permille(&a, &c) > 0);
        assert!(jaccard_permille(&a, &c) < 1000);
        assert_eq!(jaccard_permille(&a, &HashSet::new()), 0);
    }

    #[test]
    fn consolidation_creates_category_supernodes() {
        let g = SparseGraph::<32>::new(7);
        // Tokens used in identical structural frames: X owns a Y.
        train(&g, "Alice owns a red car.");
        train(&g, "Bob owns a blue bike.");
        train(&g, "Carol owns a green boat.");
        let report = g.consolidate_concepts(4);
        assert!(report.total_created > 0, "expected at least one super-node");
        let levels = g.supernode_levels();
        assert!(levels[0] > 0, "depth-2 category super-nodes expected: {levels:?}");
    }

    #[test]
    fn consolidation_is_idempotent() {
        let g = SparseGraph::<32>::new(8);
        train(&g, "the cat sat on the mat.");
        train(&g, "the dog sat on the rug.");
        let first = g.consolidate_concepts(4);
        let second = g.consolidate_concepts(4);
        assert!(first.total_created > 0);
        assert_eq!(second.total_created, 0, "second pass must not duplicate super-nodes");
    }

    #[test]
    fn abduction_proposes_hypothesis_edges_never_observed() {
        let g = SparseGraph::<32>::new(9);
        train(&g, "Alice owns a red car.");
        train(&g, "Bob owns a blue bike.");
        train(&g, "Carol owns a green boat.");
        let report = g.consolidate_concepts(4);
        assert!(report.total_created > 0);
        let before = g.edge_type_counts();
        let abort = g.abduct_gaps(64);
        let after = g.edge_type_counts();
        assert_eq!(after.0, before.0, "abduction must not create Observed edges");
        if abort.proposed > 0 {
            assert!(g.hypothesis_edge_count() >= 1);
            assert!(after.1 >= before.1);
        }
    }
}

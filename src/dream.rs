//! Gated Holographic Dream Cycle.
//!
//! The dream cycle runs only when explicitly invoked and never mutates
//! observed knowledge. It finds structurally equivalent ("twin") nodes whose
//! neighbour sets overlap, then synthesizes `EdgeType::Synthetic` bridges
//! between their respective continuations. Those bridges are:
//!
//!   * capped at `SYNTHETIC_WEIGHT_CAP` (weight 1),
//!   * never created over an existing Observed edge,
//!   * invisible to strict factual reasoning (`creativity_permille == 0`),
//!   * reachable only when creativity is unlocked.
//!
//! This gives controlled creativity: novel associations that are structurally
//! motivated yet clearly distinguishable from facts.

use crate::consolidate::overlap_permille;
use crate::graph::{EdgeType, Horizon, NodeId, SparseGraph};
use crate::reason::SYNTHETIC_WEIGHT_CAP;
use std::collections::HashSet;

#[derive(Clone, Debug)]
pub struct DreamConfig {
    /// Maximum synthetic bridges created per cycle.
    pub max_bridges: usize,
    /// Minimum structural overlap (permille) for two nodes to count as twins.
    pub twin_overlap_permille: u32,
    /// Seed for deterministic tie-breaking (unused if ordering is total).
    pub seed: u64,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            max_bridges: 64,
            twin_overlap_permille: 600,
            seed: 0xD4EA_0001,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DreamReport {
    /// Synthetic bridges newly created.
    pub bridges_created: usize,
    /// Twin pairs considered.
    pub twin_pairs: usize,
    /// (from, to) pairs created, for inspection/tests.
    pub bridges: Vec<(NodeId, NodeId)>,
}

impl<const WORDS: usize> SparseGraph<WORDS> {
    /// Run one gated dream cycle. Returns a report of synthetic bridges made.
    ///
    /// Deterministic: nodes and edges are processed in sorted id order.
    pub fn dream_cycle(&self, cfg: &DreamConfig) -> DreamReport {
        let mut report = DreamReport::default();

        // Depth-0 token nodes with their structural signatures (sorted by id).
        let mut tokens: Vec<(NodeId, HashSet<NodeId>)> = Vec::new();
        let mut token_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|n| n.depth == 0 && n.token.is_some())
            .map(|n| n.id)
            .collect();
        token_ids.sort_unstable();
        for id in token_ids {
            let sig = self.signature(id);
            if sig.len() >= 2 {
                tokens.push((id, sig));
            }
        }
        if tokens.len() < 2 {
            return report;
        }

        // Find twin pairs: structurally equivalent tokens.
        let mut twins: Vec<(NodeId, NodeId)> = Vec::new();
        for i in 0..tokens.len() {
            for j in (i + 1)..tokens.len() {
                let (a, sig_a) = &tokens[i];
                let (c, sig_c) = &tokens[j];
                if overlap_permille(sig_a, sig_c) >= cfg.twin_overlap_permille {
                    twins.push((*a, *c));
                }
            }
        }
        report.twin_pairs = twins.len();

        // For each twin pair, bridge the observed continuations of one twin to
        // the observed continuations of the other.
        for (a, c) in twins {
            if report.bridges_created >= cfg.max_bridges {
                break;
            }
            let a_next: Vec<NodeId> = self
                .observed_token_outgoing(a)
                .into_iter()
                .map(|n| n.node)
                .collect();
            let c_next: Vec<NodeId> = self
                .observed_token_outgoing(c)
                .into_iter()
                .map(|n| n.node)
                .collect();
            if a_next.is_empty() || c_next.is_empty() {
                continue;
            }
            for &b in &a_next {
                for &d in &c_next {
                    if report.bridges_created >= cfg.max_bridges {
                        break;
                    }
                    if b == d {
                        continue;
                    }
                    if self.should_bridge(b, d) {
                        self.add_edge_delta(
                            b,
                            d,
                            EdgeType::Synthetic,
                            Horizon::LongRange,
                            SYNTHETIC_WEIGHT_CAP,
                        );
                        self.add_edge_delta(
                            d,
                            b,
                            EdgeType::Synthetic,
                            Horizon::LongRange,
                            SYNTHETIC_WEIGHT_CAP,
                        );
                        report.bridges_created += 1;
                        report.bridges.push((b, d));
                    }
                }
            }
        }
        report
    }

    /// Observed outgoing neighbours of `node` that are token nodes (depth 0).
    fn observed_token_outgoing(&self, node: NodeId) -> Vec<crate::graph::Neighbor> {
        self.outgoing(node, false)
            .into_iter()
            .filter(|nb| {
                nb.edge_type == EdgeType::Observed
                    && self
                        .nodes
                        .get(&nb.node)
                        .map(|n| n.depth == 0 && n.token.is_some())
                        .unwrap_or(false)
            })
            .collect()
    }

    /// A synthetic bridge b->d is allowed only if no observed edge exists
    /// between them and the synthetic cap has not already been reached.
    fn should_bridge(&self, b: NodeId, d: NodeId) -> bool {
        self.edge_weight(b, d, EdgeType::Observed) == 0
            && self.edge_weight(b, d, EdgeType::Synthetic) < SYNTHETIC_WEIGHT_CAP
    }

    /// Number of synthetic edges currently in the graph.
    pub fn synthetic_edge_count(&self) -> usize {
        self.edge_type_counts().1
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
    fn dream_cycle_creates_synthetic_bridges_only() {
        let g = SparseGraph::<32>::new(31);
        train(&g, "Alice owns a red car.");
        train(&g, "Bob owns a blue bike.");
        let before_observed = g.edge_type_counts().0;
        let report = g.dream_cycle(&DreamConfig::default());
        assert!(report.bridges_created > 0, "expected synthetic bridges");
        let (observed, synthetic) = g.edge_type_counts();
        assert_eq!(observed, before_observed, "dream must not touch observed edges");
        assert!(synthetic > 0);
        assert!(synthetic <= report.bridges_created * 2, "two directed edges per bridge");
    }

    #[test]
    fn dream_cycle_respects_cap_and_never_duplicates() {
        let g = SparseGraph::<32>::new(32);
        train(&g, "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat.");
        let cfg = DreamConfig { max_bridges: 10, ..Default::default() };
        let first = g.dream_cycle(&cfg);
        assert!(first.bridges_created <= 10);

        // A capped cycle is incremental: later cycles may add more bridges,
        // but the same pair is never bridged twice (should_bridge checks the
        // synthetic cap), and the cap is still honoured per cycle.
        let second = g.dream_cycle(&cfg);
        assert!(second.bridges_created <= 10);
        let first_set: std::collections::HashSet<(NodeId, NodeId)> =
            first.bridges.iter().copied().collect();
        for pair in &second.bridges {
            assert!(
                !first_set.contains(pair),
                "pair {pair:?} was bridged in both cycles"
            );
        }

        // With an effectively unbounded cap, a second pass creates nothing new.
        let g2 = SparseGraph::<32>::new(34);
        train(&g2, "Alice owns a red car. Bob owns a blue bike.");
        let big = DreamConfig { max_bridges: 100_000, ..Default::default() };
        assert!(g2.dream_cycle(&big).bridges_created > 0);
        assert_eq!(
            g2.dream_cycle(&big).bridges_created,
            0,
            "an exhausted dream cycle must be idempotent"
        );
    }

    #[test]
    fn synthetic_bridges_are_never_observed() {
        let g = SparseGraph::<32>::new(33);
        train(&g, "the sky is blue. the sky is clear.");
        g.dream_cycle(&DreamConfig::default());
        for e in g.to_snapshot().edges.iter() {
            if e.edge_type == EdgeType::Synthetic {
                assert!(e.weight <= SYNTHETIC_WEIGHT_CAP);
            }
        }
    }
}

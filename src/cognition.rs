//! Cached cognitive index: verified triples, discourse templates and analogical
//! transformations, built once per graph state so `/api/think` can synthesise a
//! grounded reply without re-scanning a 160k-node graph on every prompt.
//!
//! The index is a deterministic projection of the graph (it holds no state of
//! its own that the graph does not imply): it stores the triple list produced
//! by `analogy::extract_triples_with_bridges`, the sentence templates produced
//! by `discourse::extract_discourse_with_bridges`, and the transformation index
//! produced by `AnalogyIndex::from_triples`. All integer/bitwise.

use crate::analogy::{
    discover_relational_bridges, extract_triples_with_bridges, AnalogyIndex, Triple,
};
use crate::discourse::{extract_discourse_with_bridges, DiscourseModel, TripleTemplate};
use crate::graph::SparseGraph;
use crate::roles::TokenRoles;
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum verified triples a single cognitive index retains. Large enough to
/// cover a small/medium corpus fully, bounded so the index stays a few MB on a
/// web-crawl-sized graph.
pub const MAX_COGNITIVE_TRIPLES: usize = 512;

/// How many verified triples the index holds. Fast path: the index is rebuilt
/// only when the graph size changes, so this is a `len()` on a Vec.
pub struct CognitiveIndex<const WORDS: usize> {
    /// Graph size the index was built from; any change invalidates it.
    pub nodes: usize,
    pub edges: usize,
    /// Verified (subject, relation, object) triples, deterministic order.
    pub triples: Vec<Triple>,
    /// Triple current-state flags, aligned with `triples`.
    pub triple_current: Vec<bool>,
    /// Sentence templates observed for each frame, each bound to its source
    /// triple (triple-coupled generation).
    pub templates: Vec<TripleTemplate>,
    /// Frame key -> template indices, so a synthesis request resolves a frame
    /// to its sentence without a linear scan of the template list.
    frame_templates: HashMap<String, Vec<usize>>,
    /// Subject (lowercased) -> triple indices, so a prompt activates only the
    /// triples its own vocabulary mentions.
    subject_index: HashMap<String, Vec<usize>>,
    /// Every distinct slot token appearing in templates, keyed by (role label,
    /// lowercased) -> template index, used to locate the triple a prompt
    /// describes even when the subject is a modifier.
    token_template_index: HashMap<String, Vec<usize>>,
    /// Analogy transformation index (subject -> object over verified triples).
    pub analogy: AnalogyIndex<WORDS>,
    /// The discourse model the templates were drawn from (frames + counts).
    pub discourse: DiscourseModel,
    /// Emergent structural role table used during index construction.
    pub roles: Arc<TokenRoles>,
}

impl<const WORDS: usize> CognitiveIndex<WORDS> {
    /// Build the cognitive index from the graph. Walks the graph once for
    /// bridges, once for triples, once for the discourse model and once for the
    /// analogy transformations.
    pub fn build(graph: &SparseGraph<WORDS>, max_triples: usize) -> Self {
        let cap = max_triples.max(1);
        let roles = graph.structural_roles();
        let bridges = discover_relational_bridges(graph);
        let triples = extract_triples_with_bridges(graph, &bridges, cap);
        let discourse = extract_discourse_with_bridges(graph, &bridges, &triples);
        let analogy = AnalogyIndex::from_triples(&triples, cap);

        let triple_current: Vec<bool> = triples
            .iter()
            .map(|t| {
                match (
                    graph.token_map.get(t.subject.as_str()).map(|v| *v.value()),
                    graph.token_map.get(t.object.as_str()).map(|v| *v.value()),
                ) {
                    (Some(s_id), Some(o_id)) => graph.state_fact_is_current(s_id, o_id, &t.relation),
                    _ => true,
                }
            })
            .collect();

        let mut templates: Vec<TripleTemplate> = discourse.templates.clone();
        templates.sort_by(|a, b| a.key().cmp(&b.key()));
        let mut frame_templates: HashMap<String, Vec<usize>> = HashMap::new();
        let mut subject_index: HashMap<String, Vec<usize>> = HashMap::new();
        let mut token_template_index: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, tpl) in templates.iter().enumerate() {
            frame_templates
                .entry(tpl.frame.key())
                .or_default()
                .push(i);
            subject_index
                .entry(tpl.triple.subject.to_ascii_lowercase())
                .or_default()
                .push(i);
            for tok in &tpl.slots {
                token_template_index
                    .entry(tok.to_ascii_lowercase())
                    .or_default()
                    .push(i);
            }
        }
        let mut triple_subject_index: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, t) in triples.iter().enumerate() {
            triple_subject_index
                .entry(t.subject.to_ascii_lowercase())
                .or_default()
                .push(i);
        }

        Self {
            nodes: graph.node_count(),
            edges: graph.edge_count(),
            triples,
            triple_current,
            templates,
            frame_templates,
            subject_index: triple_subject_index,
            token_template_index,
            analogy,
            discourse,
            roles,
        }
    }

    /// Stale when the graph size no longer matches the build snapshot.
    pub fn is_stale(&self, nodes: usize, edges: usize) -> bool {
        self.nodes != nodes || self.edges != edges
    }

    /// Template indices whose sentence mentions `token` (case-insensitive).
    pub fn templates_mentioning(&self, token: &str) -> &[usize] {
        self.token_template_index
            .get(&token.to_ascii_lowercase())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Triple indices whose subject is `token` (case-insensitive).
    pub fn triples_with_subject(&self, token: &str) -> &[usize] {
        self.subject_index
            .get(&token.to_ascii_lowercase())
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Template indices that realise the given frame skeleton.
    pub fn templates_for_frame(&self, frame_key: &str) -> &[usize] {
        self.frame_templates
            .get(frame_key)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

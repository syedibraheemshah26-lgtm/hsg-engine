//! Reasoning engine: System-1 recall, System-2 iterative working memory,
//! deterministic symbolic triggers and a gated creativity/resonance slider.
//!
//! All scoring is integer arithmetic. `creativity_permille` is 0..=1000:
//!   0    -> strict factual mode: zero bit-jitter, no synthetic edges, top-1.
//!   > 0  -> controlled bit-jitter (1..=4% of bits), synthetic dream bridges
//!           unlocked, top-K sampling weighted by integer edge counts.

use crate::graph::{EdgeType, Horizon, NodeId, SparseGraph};
use crate::hypervector::HyperVector;
use crate::symbolic::{self, SymbolicTrigger};
use crate::tokenizer::{TokenKind, Tokenizer};
use std::collections::HashMap;

/// Maximum synthetic edge weight, kept small and isolated from observed edges.
pub const SYNTHETIC_WEIGHT_CAP: u32 = 1;
/// Default integer weight cap used during propagation.
pub const PROPAGATION_WEIGHT_CAP: u32 = 64;

#[derive(Clone, Debug)]
pub struct ThinkConfig {
    /// 0 = instant System-1 recall; 3..=5 = multi-hop System-2 reasoning.
    pub thinking_steps: u32,
    /// 0..=1000 creativity / resonance (0 = strict factual).
    pub creativity_permille: u32,
    /// Beam width for hypothesis propagation.
    pub beam_width: usize,
    /// Number of tokens to emit.
    pub max_tokens: usize,
    /// Per-hop decay for spreading activation (permille).
    pub decay_permille: u64,
}

impl Default for ThinkConfig {
    fn default() -> Self {
        Self {
            thinking_steps: 0,
            creativity_permille: 0,
            beam_width: 8,
            max_tokens: 32,
            decay_permille: 700,
        }
    }
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct HopTrace {
    pub step: u32,
    pub activated: Vec<(NodeId, String, u32)>,
    pub used_synthetic: bool,
    /// Node the hop's working-memory vector was snapped to by clean-up memory
    /// (None when no verified vector was close enough).
    pub cleaned_up_to: Option<NodeId>,
    /// Hamming distance between the noisy vector and the snapped vector.
    pub clean_radius_used: u32,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct ThoughtTrace {
    pub prompt: String,
    pub symbolic: Option<SymbolicTrigger>,
    pub hops: Vec<HopTrace>,
    pub predicted: Vec<(String, u32)>,
    pub used_synthetic: bool,
    pub creativity_permille: u32,
    pub thinking_steps: u32,
    /// The prompt already ended a sentence, so there was nothing to continue.
    pub complete_sentence: bool,
    /// The prompt had no grounded continuation at all (no exact context, no
    /// verified triple/analogy, no discourse template, no grounded successor),
    /// so the answer is the empty refusal rather than a leaked fallback token.
    pub no_grounded_match: bool,
    /// Total clean-up snaps performed across all hops of this reasoning run.
    pub cleanups: u32,
}

/// Clean-up radius for the working-memory register: a noisy intermediate
/// vector is snapped to the nearest verified graph vector when it lands within
/// `1/8` of the bit width (the same radius class the context match uses for
/// 8-token keys, relaxed for a multi-hop bundle).
pub fn cleanup_radius<const WORDS: usize>() -> u32 {
    (HyperVector::<WORDS>::BITS as u32) / 8
}

/// Working-memory register: a single hypervector that is rewritten every hop.
///
/// After each hop the raw bundle is **cleaned up** by snapping it to the
/// nearest verified graph node vector, then the next hop XOR-binds the cleaned
/// vector instead of the drifting bundle. Snapping keeps repeated XOR binds
/// from compounding quantization noise (in an integer codebook the bundle is
/// almost never a stored code word, so unsnapped binds drift away from every
/// real node).
pub struct WorkingMemory<const WORDS: usize> {
    pub vector: HyperVector<WORDS>,
    /// Number of times this register has been snapped.
    pub cleanups: u32,
}

impl<const WORDS: usize> WorkingMemory<WORDS> {
    pub fn new(seed: HyperVector<WORDS>) -> Self {
        Self {
            vector: seed,
            cleanups: 0,
        }
    }

    /// Snap `self.vector` to the nearest verified node vector, preferring the
    /// nodes currently activated. A node counts as verified when it is incident
    /// to at least one Observed edge (hypotheses and dream bridges are not
    /// verified knowledge).
    ///
    /// Returns `(snapped_node, distance)`; leaves the register untouched when
    /// nothing lands inside the clean-up radius.
    pub fn cleanup(
        &mut self,
        graph: &SparseGraph<WORDS>,
        activated: &[NodeId],
    ) -> Option<(NodeId, u32)> {
        let radius = cleanup_radius::<WORDS>();
        let scan = |ids: &[NodeId], best: &mut Option<(NodeId, u32)>| {
            for &id in ids {
                let Some(n) = graph.nodes.get(&id) else {
                    continue;
                };
                if !graph.node_is_verified(id) {
                    continue;
                }
                let d = self.vector.hamming_distance(&n.vector);
                if d <= radius
                    && best.map_or(true, |(bid, bd)| d < bd || (d == bd && id < bid))
                {
                    *best = Some((id, d));
                }
            }
        };
        let mut best: Option<(NodeId, u32)> = None;
        scan(activated, &mut best);
        if best.is_none() {
            let top: Vec<NodeId> = graph.top_k(&self.vector, 16).into_iter().map(|(id, _)| id).collect();
            scan(&top, &mut best);
        }
        if let Some((id, d)) = best {
            if let Some(n) = graph.nodes.get(&id) {
                self.vector = n.vector.clone();
                self.cleanups += 1;
            }
            return Some((id, d));
        }
        None
    }
}

/// Integer weight of an edge horizon: nearer context = stronger activation.
fn horizon_weight(h: Horizon) -> u64 {
    match h {
        Horizon::Immediate => 3,
        Horizon::ShortRange => 2,
        Horizon::LongRange => 1,
    }
}

/// A parsed question: the subject/relation/object slots it mentions.
struct QuestionSlots {
    subject: Option<String>,
    relation: Option<String>,
    object: Option<String>,
}

pub struct Engine<const WORDS: usize> {
    pub graph: SparseGraph<WORDS>,
    /// Lazily built cognitive index (verified triples, discourse templates,
    /// analogy transformations) keyed by graph size. `None` until the first
    /// synthesis request, and rebuilt transparently when the graph grows.
    cognitive: parking_lot::RwLock<Option<crate::cognition::CognitiveIndex<WORDS>>>,
}

impl<const WORDS: usize> Engine<WORDS> {
    pub fn new(seed: u64) -> Self {
        Self::with_graph(SparseGraph::new(seed))
    }

    /// Build an engine around an already-loaded graph.
    pub fn with_graph(graph: SparseGraph<WORDS>) -> Self {
        Self {
            graph,
            cognitive: parking_lot::RwLock::new(None),
        }
    }

    /// Train on arbitrary text (tokenizes then runs single-pass Hebbian).
    pub fn train_text(&self, text: &str) -> usize {
        let tokens: Vec<String> = Tokenizer::tokenize(text)
            .into_iter()
            .filter(|t| t.kind != TokenKind::Whitespace)
            .map(|t| t.text)
            .collect();
        self.graph.train_tokens(&tokens);
        tokens.len()
    }

    /// Run `f` against the cached cognitive index, building it on first use or
    /// when the graph has changed size since the last build. The build walks
    /// the graph once, so it is cached rather than repeated per request.
    fn with_cognitive<R>(&self, f: impl FnOnce(&crate::cognition::CognitiveIndex<WORDS>) -> R) -> R {
        {
            let guard = self.cognitive.read();
            if let Some(idx) = guard.as_ref() {
                if !idx.is_stale(self.graph.node_count(), self.graph.edge_count()) {
                    return f(idx);
                }
            }
        }
        let built = crate::cognition::CognitiveIndex::build(
            &self.graph,
            crate::cognition::MAX_COGNITIVE_TRIPLES,
        );
        let result = f(&built);
        *self.cognitive.write() = Some(built);
        result
    }

    /// Build and cache the cognitive index now. Used by the server's background
    /// refresh so the first synthesis request does not pay the one-time walk.
    pub fn prewarm_cognitive(&self) {
        self.with_cognitive(|_| ());
    }

    /// Cached verified triples, for diagnostics and tests.
    pub fn verified_triples(&self) -> Vec<crate::analogy::Triple> {
        self.with_cognitive(|idx| idx.triples.clone())
    }

    /// Cached discourse templates (triple-coupled sentences), for diagnostics.
    pub fn discourse_templates(&self) -> Vec<crate::discourse::TripleTemplate> {
        self.with_cognitive(|idx| idx.templates.clone())
    }

    /// True when `token` is an emergent Structural Glue / Operator node
    /// (wide branching, high next-token entropy) in this graph.
    fn is_glue_token(&self, token: &str) -> bool {
        self.graph.structural_roles().is_glue(token)
    }

    /// Drop Glue tokens from a candidate ranking. Glue nodes fan out to every
    /// sentence in the corpus, so a raw token-continuation seed from a Glue
    /// token produces preposition/article word salad instead of a grounded
    /// continuation. Content anchors and mid-distribution tokens survive.
    fn without_glue_candidates(
        &self,
        ranked: Vec<(NodeId, u64)>,
        roles: &crate::roles::TokenRoles,
    ) -> Vec<(NodeId, u64)> {
        ranked
            .into_iter()
            .filter(|(id, _)| {
                let tok = self.graph.nodes.get(id).and_then(|n| n.token.clone());
                match tok {
                    Some(tok) => !roles.is_glue(&tok),
                    None => false,
                }
            })
            .collect()
    }

    /// Glue -> Glue penalty: when the current focus (the last token of the
    /// working context) is itself a Glue node, block Glue candidates. A Glue
    /// token followed by another Glue token is an operator chain with no
    /// content anchor - the signature of word salad ("what ... are", "of the
    /// and"). When the focus is content, Glue candidates are allowed to survive
    /// (grammar needs them, e.g. "car" -> "." or "in"). Applied uniformly to
    /// every candidate route so System-1 and System-2 share one rule.
    fn without_glue_chain(
        &self,
        ranked: Vec<(NodeId, u64)>,
        working_tokens: &[String],
        roles: &crate::roles::TokenRoles,
    ) -> Vec<(NodeId, u64)> {
        let focus_is_glue = working_tokens
            .last()
            .map(|t| roles.is_glue(t))
            .unwrap_or(false);
        if !focus_is_glue {
            return ranked;
        }
        self.without_glue_candidates(ranked, roles)
    }

    /// Content (non-Glue, alphanumeric, non-terminator) tokens of a prompt
    /// that are actually in the graph vocabulary, after case-variant
    /// canonicalisation only. Deliberately does NOT apply subword resolution:
    /// a typo or unrelated OOV word (`eat` -> `boils`) must not be allowed to
    /// invent a grounded token and pass the grounding predicate. Empty means
    /// the prompt is Glue/punctuation or entirely unknown.
    fn prompt_content_tokens(&self, tokens: &[String]) -> Vec<String> {
        let roles = self.graph.structural_roles();
        tokens
            .iter()
            .filter_map(|t| {
                if !t.chars().any(|c| c.is_alphanumeric())
                    || crate::graph::ends_sentence(t)
                    || roles.is_glue(t)
                {
                    return None;
                }
                if self.graph.token_map.contains_key(t.as_str()) {
                    return Some(t.clone());
                }
                crate::subword::case_variants(t)
                    .into_iter()
                    .find(|v| self.graph.token_map.contains_key(v.as_str()))
            })
            .collect()
    }

    /// True when at least two of a verified triple's slots (subject, relation,
    /// object) appear among the prompt's content tokens. A prompt that names
    /// two ends of a learned fact can be reasoned over; a prompt that merely
    /// shares one word with some triple cannot.
    fn prompt_matches_triple(&self, content: &[String]) -> bool {
        if content.len() < 2 {
            return false;
        }
        let has = |slot: &str| content.iter().any(|c| c.eq_ignore_ascii_case(slot));
        self.with_cognitive(|idx| {
            idx.triples.iter().any(|t| {
                let mut n = 0;
                if !t.subject.is_empty() && has(&t.subject) {
                    n += 1;
                }
                if !t.relation.is_empty() && has(&t.relation) {
                    n += 1;
                }
                if !t.object.is_empty() && has(&t.object) {
                    n += 1;
                }
                n >= 2
            })
        })
    }

    /// True when some content token has a significant analogy transform in the
    /// cached index (a grounded derived belief, not a surface match).
    fn prompt_matches_analogy(&self, content: &[String]) -> bool {
        self.with_cognitive(|idx| content.iter().any(|c| idx.analogy.has_source_match(c)))
    }

    /// True when a prompt with no exact context node is still anchored by the
    /// cognitive index: it names two slots of a verified triple or one of its
    /// content tokens has a significant analogy transform. Otherwise there is
    /// nothing grounded to reason over and the candidate loop must refuse.
    fn prompt_grounded_by_index(&self, tokens: &[String]) -> bool {
        let content = self.prompt_content_tokens(tokens);
        if content.len() < 2 {
            return false;
        }
        self.prompt_matches_triple(&content) || self.prompt_matches_analogy(&content)
    }

    /// Minimum confidence (permille) for a subword neighbour to activate. The
    /// random baseline is ~0‰; a case variant scores ~220-240‰ and a one-letter
    /// slip ~90-150‰, so 80‰ admits genuine relatives while rejecting the far
    /// tail of the vocabulary (an accidental near-tie such as `hey`/`Alice`
    /// scores ~75‰).
    const SUBWORD_NEIGHBOUR_MIN_CONFIDENCE_PERMILLE: u32 = 80;

    /// Minimum permille lead the top neighbour must have over the runner-up
    /// before an out-of-vocabulary token is *resolved* to it. A real relative
    /// stands clearly ahead of the rest of the vocabulary; a random word's
    /// neighbours are a tie, so it stays unresolved and the prompt yields
    /// nothing rather than an arbitrary token.
    const SUBWORD_RESOLVE_MARGIN_PERMILLE: u32 = 10;

    /// Distributional neighbours of `token` that exist in the vocabulary, by
    /// subword-signature Hamming distance. This is how an out-of-vocabulary or
    /// rare prompt word still activates a learned token: the subword bundle
    /// (full-token hash weighted over character n-grams) places morphological
    /// relatives near each other, so `bikes` lands on `bike` and `Frnce` on
    /// `France`.
    fn distributional_neighbours(&self, token: &str, k: usize) -> Vec<(NodeId, u32)> {
        let baseline = HyperVector::<WORDS>::BITS as u32 / 2;
        let max_dist = baseline
            * (1000 - Self::SUBWORD_NEIGHBOUR_MIN_CONFIDENCE_PERMILLE)
            / 1000;
        let probe = crate::subword::subword_vector::<WORDS>(token);
        self.graph
            .nearest_tokens(&probe, k, max_dist)
            .into_iter()
            .filter(|(id, dist)| {
                if crate::analogy::confidence_permille::<WORDS>(*dist)
                    < Self::SUBWORD_NEIGHBOUR_MIN_CONFIDENCE_PERMILLE
                {
                    return false;
                }
                match self.graph.nodes.get(id).and_then(|n| n.token.clone()) {
                    Some(t) => {
                        t.chars().any(|c| c.is_alphanumeric()) && !self.is_glue_token(&t)
                    }
                    None => false,
                }
            })
            .collect()
    }

    /// Seed a token frontier from the prompt's focus: the last content (non-
    /// Glue) token, resolved to its exact node when known or to its subword
    /// neighbours when it is out of vocabulary. Only the focus token seeds the
    /// frontier (not the whole prompt) because aggregating several prompt
    /// tokens sums their outgoing edges and produces a diffuse bag of words
    /// rather than a continuation of what the prompt is about. Returns an empty
    /// frontier when there is no content token or it has no learned neighbour,
    /// so the caller emits nothing rather than chaining off a Glue word.
    fn continuation_frontier(&self, tokens: &[String]) -> HashMap<NodeId, u64> {
        let mut frontier: HashMap<NodeId, u64> = HashMap::new();
        let Some(focus) = tokens.iter().rev().find(|t| !self.is_glue_token(t)) else {
            return frontier;
        };
        if let Some(id) = self.graph.token_map.get(focus.as_str()) {
            frontier.insert(*id, 500);
            return frontier;
        }
        for (id, dist) in self.distributional_neighbours(focus, 8) {
            let conf = crate::analogy::confidence_permille::<WORDS>(dist) as u64;
            let e = frontier.entry(id).or_insert(0);
            *e = (*e).max(conf);
        }
        frontier
    }

    /// Resolve out-of-vocabulary prompt tokens to their nearest subword
    /// neighbour before context matching, so a one-letter slip (`Frnce`) still
    /// lands on the learned sentence (`France`). In-vocabulary tokens are kept
    /// exactly; tokens with no confident neighbour (or punctuation) are left
    /// unchanged.
    ///
    /// Capitalisation is normalised first: an exact-vocabulary case variant
    /// (`adam` -> `Adam`) is preferred over a subword neighbour, so the same
    /// token under different casing maps to the same node and the same
    /// distributional neighbourhood without duplicating vocabulary.
    fn resolve_oov_tokens(&self, tokens: &[String]) -> Vec<String> {
        tokens
            .iter()
            .map(|tok| {
                if tok.chars().any(|c| c.is_alphanumeric())
                    && !self.graph.token_map.contains_key(tok.as_str())
                {
                    if let Some(canon) = crate::subword::case_variants(tok)
                        .into_iter()
                        .find(|v| self.graph.token_map.contains_key(v.as_str()))
                    {
                        return canon;
                    }
                    let nbrs = self.distributional_neighbours(tok, 2);
                    let confident = nbrs.len() == 1
                        || (nbrs.len() >= 2
                            && crate::analogy::confidence_permille::<WORDS>(nbrs[0].1)
                                >= crate::analogy::confidence_permille::<WORDS>(nbrs[1].1)
                                    + Self::SUBWORD_RESOLVE_MARGIN_PERMILLE);
                    if confident && !nbrs.is_empty() {
                        if let Some(best) =
                            self.graph.nodes.get(&nbrs[0].0).and_then(|n| n.token.clone())
                        {
                            return best;
                        }
                    }
                }
                tok.clone()
            })
            .collect()
    }

    fn prompt_tokens(prompt: &str) -> Vec<String> {
        Tokenizer::tokenize(prompt)
            .into_iter()
            .filter(|t| t.kind != TokenKind::Whitespace)
            .map(|t| t.text)
            .collect()
    }

    /// Positional context fingerprint over the trailing window of `tokens`.
    fn context_vector(&self, tokens: &[String]) -> HyperVector<WORDS> {
        let w = crate::graph::CONTEXT_WINDOW.min(tokens.len());
        if w == 0 {
            return HyperVector::zero();
        }
        let start = tokens.len() - w;
        let mut parts: Vec<HyperVector<WORDS>> = Vec::with_capacity(w);
        for (k, tok) in tokens[start..].iter().rev().enumerate() {
            parts.push(crate::subword::subword_vector::<WORDS>(tok).permute(64 * (k + 1)));
        }
        HyperVector::bundle(&parts)
    }

    /// Fingerprint of the current sentence only: the trailing tokens after
    /// the last sentence break. Training keys context nodes on this, so a
    /// short prompt like "Alice owns a red" hits its own node without having
    /// to reproduce the previous sentence's tail.
    fn sentence_context_vector(&self, tokens: &[String]) -> HyperVector<WORDS> {
        let start = tokens
            .iter()
            .rposition(|t| crate::graph::ends_sentence(t))
            .map(|i| i + 1)
            .unwrap_or(0);
        let tail = &tokens[start..];
        let from = tail.len().saturating_sub(crate::graph::CONTEXT_WINDOW);
        self.context_vector(&tail[from..])
    }

    /// Find the depth-1 context node whose vector best matches `q` within the
    /// context match radius.
    fn best_context_node(&self, q: &HyperVector<WORDS>) -> Option<(NodeId, u32)> {
        // An empty fingerprint (e.g. a prompt that is only punctuation) must
        // never match a context node by falling inside the radius.
        if q.popcount() == 0 {
            return None;
        }
        let radius = crate::graph::context_match_radius::<WORDS>();
        for (id, dist) in self.graph.top_k(q, 64) {
            if dist > radius {
                break;
            }
            if self
                .graph
                .nodes
                .get(&id)
                .map(|n| n.depth == 1)
                .unwrap_or(false)
            {
                return Some((id, dist));
            }
        }
        None
    }

    /// Candidate tokens reachable from a frontier of *token* nodes, ordered by
    /// integer activation score. Synthetic edges only when creativity > 0.
    /// Returns `(ranked, used_synthetic)` so the trace reports synthetic use
    /// honestly in System-1 as well as System-2.
    fn token_candidates(
        &self,
        frontier: &HashMap<NodeId, u64>,
        cfg: &ThinkConfig,
    ) -> (Vec<(NodeId, u64)>, bool) {
        let allow_synthetic = cfg.creativity_permille > 0;
        let mut used_synthetic = false;
        let mut scores: HashMap<NodeId, u64> = HashMap::new();
        for (&node, &score) in frontier {
            for nb in self.graph.outgoing(node, allow_synthetic) {
                if nb.edge_type == EdgeType::Synthetic {
                    if nb.weight > SYNTHETIC_WEIGHT_CAP {
                        continue;
                    }
                    used_synthetic = true;
                }
                let is_token = self
                    .graph
                    .nodes
                    .get(&nb.node)
                    .map(|n| n.depth == 0 && n.token.is_some())
                    .unwrap_or(false);
                if !is_token {
                    continue;
                }
                let w = (nb.weight.min(PROPAGATION_WEIGHT_CAP) as u64)
                    .max(1)
                    .saturating_mul(horizon_weight(nb.horizon));
                let add = score.saturating_mul(w).min(1_000_000);
                let e = scores.entry(nb.node).or_insert(0);
                *e = e.saturating_add(add).min(1_000_000);
            }
        }
        let mut ranked: Vec<(NodeId, u64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        (ranked, used_synthetic)
    }

    /// Score token candidates from an exact context match: the outgoing
    /// (Observed) edges of the matched context node.
    fn system1_candidates(
        &self,
        tokens: &[String],
        cfg: &ThinkConfig,
        trace: Option<&mut ThoughtTrace>,
    ) -> Vec<(NodeId, u64)> {
        let mut trace = trace;
        // Resolve any unknown prompt token to its nearest vocabulary relative
        // (subword neighbour) so a typo still matches the learned sentence.
        let resolved = self.resolve_oov_tokens(tokens);
        let tokens: &[String] = &resolved;
        // Training indexes both fingerprints; a prompt that spans a sentence
        // break uses the full window (it carries the preceding sentence, which
        // disambiguates); a prompt inside one sentence uses the sentence-local
        // key. Each falls back to the other so legacy and sentence-only
        // models both resolve.
        let found = self.find_context_node(tokens).map(|id| (id, 0u32));
        if let Some((ctx_node, _)) = found {
            self.graph.touch(ctx_node);
            if let Some(tr) = trace.as_deref_mut() {
                tr.hops.push(HopTrace {
                    step: 0,
                    activated: vec![(
                        ctx_node,
                        format!("ctx#{}", ctx_node),
                        self.graph
                            .nodes
                            .get(&ctx_node)
                            .map(|n| n.activation.load(std::sync::atomic::Ordering::Relaxed))
                            .unwrap_or(0),
                    )],
                    used_synthetic: false,
                    cleaned_up_to: None,
                    clean_radius_used: 0,
                });
            }
            let mut frontier = HashMap::new();
            frontier.insert(ctx_node, 1000u64);
            let (ranked, used_synthetic) = self.token_candidates(&frontier, cfg);
            if let Some(tr) = trace.as_deref_mut() {
                tr.used_synthetic |= used_synthetic;
            }
            return ranked;
        }
        // Fallback: distributional continuation of the prompt's content
        // tokens. Exact token nodes first; if none are known, the subword
        // neighbours of the trailing content token. Glue prompt tokens are
        // excluded so a preposition-only prompt yields nothing rather than
        // chaining into unrelated sentences.
        //
        // The fallback is only taken when the prompt is grounded by the
        // cognitive index (names two slots of a verified triple, or a content
        // token has a significant analogy transform). A prompt that shares
        // just a word with the corpus has no learned relation to continue, so
        // focusing on its last content token would chain into an unrelated
        // sentence - refuse instead.
        let frontier = if self.prompt_grounded_by_index(tokens) {
            self.continuation_frontier(tokens)
        } else {
            HashMap::new()
        };
        if !frontier.is_empty() {
            let (ranked, used_synthetic) = self.token_candidates(&frontier, cfg);
            if let Some(tr) = trace.as_deref_mut() {
                tr.used_synthetic |= used_synthetic;
            }
            let roles = self.graph.structural_roles();
            let kept: Vec<(NodeId, u64)> = self
                .without_glue_candidates(ranked, &roles)
                .into_iter()
                .filter(|(id, _)| self.node_label(*id).chars().any(|c| c.is_alphanumeric()))
                .collect();
            // A content prompt whose only successors are Glue or punctuation
            // has no grounded continuation: emitting the punctuation or the
            // preposition is noise, so prefer an empty answer.
            if !kept.is_empty() {
                return kept;
            }
        }
        Vec::new()
    }

    /// System-2: spreading-activation multi-hop reasoning over the graph.
    ///
    /// Seeds are the prompt's token nodes, weighted by recency. Each hop
    /// spreads activation along forward and backward edges (Observed only
    /// unless creativity > 0), decaying by `decay_permille` and horizon
    /// weight. The working memory register is permuted/bundled each hop with
    /// the step role (`Step_i ^ Node_j`) and re-queried through LSH so bridge
    /// context nodes are surfaced in the trace.
    fn system2_candidates(
        &self,
        tokens: &[String],
        cfg: &ThinkConfig,
        trace: &mut ThoughtTrace,
    ) -> Vec<(NodeId, u64)> {
        let allow_synthetic = cfg.creativity_permille > 0;
        // Resolve OOV/case-variant prompt tokens exactly as System-1 does so
        // both routes seed from the same canonical nodes (e.g. `adam` ->
        // `Adam`), instead of System-2 silently skipping the unknown token.
        let resolved = self.resolve_oov_tokens(tokens);
        let tokens: &[String] = &resolved;

        // --- Seeds: known prompt token nodes, weighted by distance from the
        // last *known* token (the query's focus). Unknown prompt words are
        // skipped rather than diluting the recency signal.
        let known: Vec<NodeId> = tokens
            .iter()
            .filter_map(|tok| self.graph.token_map.get(tok.as_str()).map(|v| *v))
            .collect();
        let mut activation: HashMap<NodeId, u64> = HashMap::new();
        let ctx_node = self.find_context_node(tokens);
        if let Some(ctx_node) = ctx_node {
            // System-1 would recall from this exact context node directly, so
            // System-2 anchors on the same node: spreading from the learned
            // prompt state, not from individual word co-occurrence (which
            // leaks across sentences that merely share a token).
            activation.insert(ctx_node, 4000);
        } else {
            for (idx, id) in known.iter().enumerate() {
                let pos_from_end = known.len() - 1 - idx;
                let recency: u64 = match pos_from_end {
                    0 => 3000,
                    1 => 1000,
                    2 => 700,
                    _ => 500,
                };
                let e = activation.entry(*id).or_insert(0);
                *e = e.saturating_add(recency).min(1_000_000);
            }
        }
        if activation.is_empty() {
            return Vec::new();
        }
        let prompt_set: std::collections::HashSet<NodeId> = known.iter().copied().collect();

        // --- Spreading activation: accumulate token evidence over N hops ---
        let mut token_evidence: HashMap<NodeId, u64> = HashMap::new();
        // Legacy full-window fingerprint: System-2's working memory is a
        // spreading-activation register, not a context-node key, so it keeps
        // the shape the t2 multi-hop tests were tuned against.
        let mut working_memory = WorkingMemory::new(self.context_vector(tokens));
        let mut layer = activation.clone();

        for step in 1..=cfg.thinking_steps {
            // Later hops contribute exponentially less evidence: the first
            // relational hop from the focused prompt token is the strongest.
            let hop_discount: u64 = match step {
                1 => 1000,
                2 => 250,
                3 => 111,
                _ => 50,
            };
            let role = Tokenizer::encode::<WORDS>(&format!("step-{step}"));
            let mut parts: Vec<HyperVector<WORDS>> = Vec::new();
            let mut hop_activated: Vec<(NodeId, String, u32)> = Vec::new();
            for &node in layer.keys() {
                if let Some(n) = self.graph.nodes.get(&node) {
                    parts.push(n.vector.xor(&role));
                    hop_activated.push((
                        node,
                        self.node_label(node),
                        n.activation.load(std::sync::atomic::Ordering::Relaxed),
                    ));
                }
            }
            parts.push(working_memory.vector.clone());
            let next_wm = HyperVector::bundle(&parts).permute(64 * ((step as usize % 16) + 1));

            let mut next_layer: HashMap<NodeId, u64> = HashMap::new();
            let mut used_synthetic = false;
            for (&node, &score) in &layer {
                let base = score.saturating_mul(cfg.decay_permille) / 1000;
                if base == 0 {
                    continue;
                }
                // Schema rules: symmetric relations traverse both ways;
                // ownership/causal relations only flow forward.
                let out_nbrs = self.graph.outgoing_with(node, allow_synthetic, false);
                let in_nbrs = self
                    .graph
                    .incoming_with(node, allow_synthetic, false)
                    .into_iter()
                    .filter(|nb| {
                        SparseGraph::<WORDS>::schema_allows_backward(nb.schema)
                    });
                let neighbours = out_nbrs.into_iter().chain(in_nbrs);
                for nb in neighbours {
                    if nb.edge_type == EdgeType::Synthetic {
                        if nb.weight > SYNTHETIC_WEIGHT_CAP {
                            continue;
                        }
                        used_synthetic = true;
                    }
                    let w = (nb.weight.min(PROPAGATION_WEIGHT_CAP) as u64)
                        .max(1)
                        .saturating_mul(horizon_weight(nb.horizon));
                    let add = base.saturating_mul(w).min(1_000_000);
                    let e = next_layer.entry(nb.node).or_insert(0);
                    *e = e.saturating_add(add).min(1_000_000);

                    if self
                        .graph
                        .nodes
                        .get(&nb.node)
                        .map(|n| n.depth == 0 && n.token.is_some())
                        .unwrap_or(false)
                    {
                        // Prompt tokens are context, not answers: downweight.
                        let prompt_penalty = if prompt_set.contains(&nb.node) { 4 } else { 1 };
                        let contrib = (add.saturating_mul(hop_discount) / 1000) / prompt_penalty;
                        let te = token_evidence.entry(nb.node).or_insert(0);
                        *te = te.saturating_add(contrib).min(1_000_000);
                    }
                }
            }

            // Hop-by-hop clean-up memory: snap the noisy intermediate vector
            // to the nearest verified graph node before the next XOR bind, so
            // bit-drift cannot accumulate across hops.
            let activated_ids: Vec<NodeId> = next_layer.keys().copied().collect();
            let cleanup = working_memory.cleanup(&self.graph, &activated_ids);
            if let Some((_id, _d)) = cleanup {
                trace.cleanups += 1;
            }

            // Bridge query: re-query with the (cleaned-up) working memory for
            // context nodes.
            for (id, dist) in self.graph.top_k(&working_memory.vector, cfg.beam_width) {
                if let Some(n) = self.graph.nodes.get(&id) {
                    if n.depth == 1 && dist <= crate::graph::context_match_radius::<WORDS>() {
                        let e = next_layer.entry(id).or_insert(0);
                        *e = e.saturating_add(300).min(1_000_000);
                        hop_activated.push((
                            id,
                            format!("ctx#{}", n.id),
                            n.activation.load(std::sync::atomic::Ordering::Relaxed),
                        ));
                    }
                }
            }

            // The cleaned vector is the register for the next hop; when no
            // snap was possible, keep the raw bundle (still better than
            // dropping the working memory entirely).
            if cleanup.is_none() {
                working_memory.vector = next_wm;
            }
            trace.hops.push(HopTrace {
                step,
                activated: hop_activated,
                used_synthetic,
                cleaned_up_to: cleanup.map(|(id, _)| id),
                clean_radius_used: cleanup.map(|(_, d)| d).unwrap_or(0),
            });
            trace.used_synthetic |= used_synthetic;
            layer = next_layer;
        }

        let mut ranked: Vec<(NodeId, u64)> = token_evidence.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.truncate(cfg.beam_width.max(8));
        // Glue nodes accumulate evidence from every sentence they touch, so a
        // raw evidence ranking is dominated by prepositions/articles. Drop them
        // so the hop continues on content anchors; if nothing else was
        // activated the hop simply has nothing to say.
        let roles = self.graph.structural_roles();
        let spread: Vec<(NodeId, u64)> = self
            .without_glue_candidates(ranked, &roles)
            .into_iter()
            .filter(|(id, _)| self.node_label(*id).chars().any(|c| c.is_alphanumeric()))
            .collect();
        // When the prompt has an exact context node, the observed continuation
        // from that node is the grounded answer (the same recall System-1
        // returns). Spreading activation ran above so its synthetic-edge
        // coverage is still reported in the trace, but it must not outrank the
        // learned continuation: in creative mode the spread scores are far
        // larger, so appending them would let weighted sampling drift off the
        // observed sentence. Fall back to the spread ranking only when the
        // context itself has no continuation.
        let Some(ctx_node) = ctx_node else {
            return spread;
        };
        let mut frontier = HashMap::new();
        frontier.insert(ctx_node, 1000u64);
        let (recall, used_synthetic) = self.token_candidates(&frontier, cfg);
        trace.used_synthetic |= used_synthetic;
        if recall.is_empty() {
            spread
        } else {
            recall
        }
    }

    fn node_label(&self, id: NodeId) -> String {
        self.graph
            .nodes
            .get(&id)
            .map(|n| {
                n.token
                    .clone()
                    .or_else(|| n.label.clone())
                    .unwrap_or_else(|| format!("#{}", n.id))
            })
            .unwrap_or_default()
    }

    /// Pick the next token from ranked candidates.
    fn pick_token(&self, ranked: &[(NodeId, u64)], cfg: &ThinkConfig) -> Option<NodeId> {
        let valid: Vec<(NodeId, u64)> = ranked
            .iter()
            .copied()
            .filter(|(id, _)| {
                self.graph
                    .nodes
                    .get(id)
                    .map(|n| n.depth == 0 && n.token.is_some())
                    .unwrap_or(false)
            })
            .collect();
        if valid.is_empty() {
            return None;
        }
        if cfg.creativity_permille == 0 {
            return Some(valid[0].0);
        }
        // Weighted sampling across top-K by integer score (deterministic seed).
        let k = valid.len().min(cfg.beam_width).max(1);
        let pool = &valid[..k];
        let total: u64 = pool.iter().map(|(_, s)| *s).sum();
        if total == 0 {
            return Some(pool[0].0);
        }
        let seed = self
            .graph
            .clock
            .load(std::sync::atomic::Ordering::Relaxed)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut pick = seed % total;
        for (id, score) in pool {
            if pick < *score {
                return Some(*id);
            }
            pick -= *score;
        }
        Some(pool[0].0)
    }

    /// Run the gated dream cycle: synthesize synthetic bridges between
    /// structurally equivalent ("twin") tokens. Returns the dream report.
    pub fn dream(&self, cfg: &crate::dream::DreamConfig) -> crate::dream::DreamReport {
        self.graph.dream_cycle(cfg)
    }

    /// Solve a canonical XOR analogy `a : b :: c : ?` against the graph
    /// vocabulary. Returns the nearest token plus an honest confidence.
    pub fn analogy(
        &self,
        a: &str,
        b: &str,
        c: &str,
    ) -> crate::analogy::AnalogyResult<WORDS> {
        crate::analogy::solve_analogy(&self.graph, a, b, c)
    }

    /// True when `prompt` looks like a question (ends with `?` or opens with a
    /// wh-word / auxiliary), so it should be answered by fact verification
    /// rather than next-token continuation.
    fn is_question(prompt: &str, tokens: &[String]) -> bool {
        if prompt.trim_end().ends_with('?') {
            return true;
        }
        tokens
            .first()
            .map(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "what" | "who" | "where" | "does" | "do" | "did" | "can" | "has" | "have"
                )
            })
            .unwrap_or(false)
    }

    /// A parsed question: the subject/relation/object slots it mentions.
    fn parse_question(words: &[String]) -> QuestionSlots {
        let is_wh = words
            .first()
            .map(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "what" | "who" | "where" | "when"
                )
            })
            .unwrap_or(false);
        // The relation word: the first token with a known relation family that
        // is not a wh-word/auxiliary.
        let rel_idx = words.iter().position(|t| {
            !matches!(
                t.to_ascii_lowercase().as_str(),
                "what" | "who" | "where" | "when" | "does" | "do" | "did" | "is" | "are" | "was"
                    | "were" | "can" | "has" | "have"
            ) && crate::graph::relation_family(t).is_some()
        });
        let relation = rel_idx.map(|i| words[i].clone());
        // Content words that are not function words/auxiliaries.
        let content: Vec<&String> = words
            .iter()
            .filter(|t| {
                !matches!(
                    t.to_ascii_lowercase().as_str(),
                    "what" | "who" | "where" | "when" | "does" | "do" | "did" | "is" | "are"
                        | "was" | "were" | "can" | "has" | "have" | "a" | "an" | "the" | "of"
                        | "to" | "in" | "on" | "at" | "and" | "or" | "but" | "with" | "for" | "by"
                        | "from" | "as" | "that" | "this" | "these" | "those" | "it" | "its"
                        | "his" | "her" | "their" | "my" | "our" | "your" | "not" | "no"
                )
            })
            .collect();
        let (subject, object) = match rel_idx {
            Some(ri) => {
                let before: Vec<&String> = words[..ri]
                    .iter()
                    .filter(|t| content.iter().any(|c| *c == *t))
                    .collect();
                let after: Vec<&String> = words[ri + 1..]
                    .iter()
                    .filter(|t| content.iter().any(|c| *c == *t))
                    .collect();
                let subject = if is_wh && before.is_empty() {
                    None
                } else {
                    before.first().map(|s| (*s).clone())
                };
                let object = after.last().map(|s| (*s).clone());
                (subject, object)
            }
            None => {
                let subject = content.first().map(|s| (*s).clone());
                (subject, None)
            }
        };
        QuestionSlots {
            subject,
            relation,
            object,
        }
    }

    /// Tokens that must not be emitted as the object of the prompt's state
    /// subject: object tokens of facts that have been superseded by a newer
    /// state. Looks for the most recent state verb in `working_tokens` and the
    /// nearest content subject before it.
    fn superseded_object_tokens(&self, working_tokens: &[String]) -> Vec<String> {
        // Find the last state verb in the working context.
        let mut state_idx: Option<(usize, u8)> = None;
        for (i, t) in working_tokens.iter().enumerate().rev() {
            if let Some((kind, _)) = crate::graph::state_effect(t) {
                state_idx = Some((i, kind));
                break;
            }
        }
        let Some((i, kind)) = state_idx else {
            return Vec::new();
        };
        // Nearest content word before the verb is the subject (emergent roles:
        // exclude high-entropy Glue/Operator nodes, no lexical list).
        let roles = self.graph.structural_roles();
        let Some(subj_tok) = working_tokens[..i].iter().rev().find(|t| {
            crate::subword::is_content_token_roles(t, &roles) && !crate::graph::is_negation(t)
        }) else {
            return Vec::new();
        };
        let Some(subj_id) = self.graph.token_map.get(subj_tok.as_str()).map(|v| *v.value())
        else {
            return Vec::new();
        };
        // The current object is allowed; everything marked superseded for this
        // (subject, kind) is not.
        let current = self.graph.current_state(subj_id, kind).map(|(o, _)| o);
        let mut out: Vec<String> = Vec::new();
        for (s, o, k, _epoch) in self.graph.superseded_state_list() {
            if s != subj_id || k != kind || Some(o) == current {
                continue;
            }
            if let Some(tok) = self.graph.nodes.get(&o).and_then(|n| n.token.clone()) {
                out.push(tok);
            }
        }
        out
    }

    /// Answer a question by verifying against current graph facts. Returns
    /// `None` when the question is not a fact question or nothing is known, so
    /// the caller falls through to generation.
    fn answer_question(&self, _prompt: &str, tokens: &[String]) -> Option<String> {
        let words: Vec<String> = tokens
            .iter()
            .filter(|t| !crate::graph::ends_sentence(t))
            .cloned()
            .collect();
        if words.is_empty() {
            return None;
        }
        let q = Self::parse_question(&words);
        let relation = match q.relation.clone() {
            Some(r) => r,
            None => {
                // No lexical relation word: fall back to a relation discovered
                // from graph topology (a token bridging distinct entity pairs).
                let tmp = Self::parse_question_topology(&words)?;
                return self.answer_topological(&tmp);
            }
        };
        if let Some(family) = crate::graph::relation_family(&relation) {
            return self.answer_with_family(&q, &relation, family);
        }
        // The relation is not a known lexical family: ask topology whether it is
        // a real relation in this graph, then verify against the cached triples.
        self.with_cognitive(|idx| {
            let bridges = crate::analogy::BridgeTable::from_triples(&idx.triples);
            if bridges.is_bridge(&relation) {
                return self.answer_topological_with_triples(&q, &relation, &idx.triples);
            }
            None
        })
    }

    /// Answer a topology-discovered relation question using the cached triples.
    fn answer_topological(&self, q: &QuestionSlots) -> Option<String> {
        let relation = q.relation.clone()?;
        self.with_cognitive(|idx| {
            let bridges = crate::analogy::BridgeTable::from_triples(&idx.triples);
            if !bridges.is_bridge(&relation) {
                return None;
            }
            self.answer_topological_with_triples(q, &relation, &idx.triples)
        })
    }

    /// Verify a question whose relation was discovered from topology: the
    /// subject/object slots must match a triple with that relation.
    fn answer_topological_with_triples(
        &self,
        q: &QuestionSlots,
        relation: &str,
        triples: &[crate::analogy::Triple],
    ) -> Option<String> {
        let match_rel = |t: &crate::analogy::Triple| t.relation.eq_ignore_ascii_case(relation);
        // Open question with subject but no object: return a known filler.
        if let (Some(subject), None) = (&q.subject, &q.object) {
            return triples
                .iter()
                .find(|t| {
                    match_rel(t)
                        && t.subject.eq_ignore_ascii_case(subject)
                })
                .map(|t| t.object.clone());
        }
        let subject = q.subject.clone()?;
        let object = q.object.clone()?;
        let match_subject = |t: &crate::analogy::Triple| {
            match_rel(t) && t.subject.eq_ignore_ascii_case(&subject)
        };
        let match_object = |t: &crate::analogy::Triple| {
            match_rel(t) && t.object.eq_ignore_ascii_case(&object)
        };
        // Subject given: is the object a known filler for it?
        if triples.iter().any(match_subject) {
            return Some(
                if triples
                    .iter()
                    .any(|t| match_subject(t) && t.object.eq_ignore_ascii_case(&object))
                {
                    "yes".to_string()
                } else {
                    "no".to_string()
                },
            );
        }
        // Open question with object but no subject: return a known subject.
        if q.subject.is_none() {
            if let Some(t) = triples.iter().find(|t| match_object(t)) {
                return Some(t.subject.clone());
            }
        }
        None
    }

    /// Parse a question where the relation is not a known lexical word, using
    /// the first non-auxiliary content word as a candidate and letting the
    /// caller confirm it against topology.
    fn parse_question_topology(words: &[String]) -> Option<QuestionSlots> {
        let is_aux = |t: &String| {
            matches!(
                t.to_ascii_lowercase().as_str(),
                "what" | "who" | "where" | "when" | "does" | "do" | "did" | "is" | "are"
                    | "was" | "were" | "can" | "has" | "have" | "a" | "an" | "the" | "of"
                    | "to" | "in" | "on" | "at" | "and" | "or" | "but" | "with" | "for"
                    | "by" | "from" | "as" | "that" | "this" | "these" | "those" | "it"
                    | "its" | "his" | "her" | "their" | "my" | "our" | "your" | "not" | "no"
            )
        };
        let wh = words
            .first()
            .map(|t| t.to_ascii_lowercase())
            .filter(|t| matches!(t.as_str(), "what" | "who" | "where" | "when"));
        let positions: Vec<usize> = words
            .iter()
            .enumerate()
            .filter(|(_, t)| !is_aux(t))
            .map(|(i, _)| i)
            .collect();
        if positions.len() < 2 {
            return None;
        }
        if let Some(wh) = wh {
            // Wh-question without an auxiliary: "<wh> <rel> <entity>".
            // "who" asks for the subject (entity is the object); "what/where/
            // when" ask for the object (entity is the subject).
            let relation = words[positions[0]].clone();
            let entity = words[positions[1]].clone();
            return Some(if wh == "who" {
                QuestionSlots { subject: None, relation: Some(relation), object: Some(entity) }
            } else {
                QuestionSlots { subject: Some(entity), relation: Some(relation), object: None }
            });
        }
        // Yes/no form: subject, relation, object in content order.
        let rel_i = positions[1];
        let relation = words[rel_i].clone();
        let subject = Some(words[positions[0]].clone());
        let object = positions.last().copied().filter(|&i| i != rel_i).map(|i| words[i].clone());
        Some(QuestionSlots {
            subject,
            relation: Some(relation),
            object,
        })
    }

    /// Answer a fact question whose relation belongs to a known lexical family.
    fn answer_with_family(
        &self,
        q: &QuestionSlots,
        relation: &str,
        family: &'static str,
    ) -> Option<String> {
        // Ownership / location state questions go through the temporal state
        // map so superseded values are never answered as current.
        if matches!(family, "owns" | "located" | "sold" | "left") {
            let kind = crate::graph::state_effect(&relation).map(|(k, _)| k).unwrap_or(0);
            // "Who owns a car?" -> find the subject whose current state is car.
            if family == "owns" && q.subject.is_none() {
                if let Some(obj) = &q.object {
                    let obj_id = self.graph.token_map.get(obj.as_str()).map(|v| *v.value())?;
                    for entry in self.graph.state_current_entries() {
                        let ((subj_id, k), (cur_obj, _)) = entry;
                        if k == kind && cur_obj == obj_id {
                            if let Some(tok) = self
                                .graph
                                .nodes
                                .get(&subj_id)
                                .and_then(|n| n.token.clone())
                            {
                                return Some(tok);
                            }
                        }
                    }
                }
                return None;
            }
            let subject = q.subject.clone()?;
            let subj_id = self.graph.token_map.get(subject.as_str()).map(|v| *v.value())?;
            let current = self.graph.current_state(subj_id, kind);
            if let Some(obj) = &q.object {
                let obj_id = self.graph.token_map.get(obj.as_str()).map(|v| *v.value());
                let matches_current = current
                    .as_ref()
                    .map(|(cur, _)| Some(*cur) == obj_id)
                    .unwrap_or(false);
                if matches_current {
                    return Some("yes".to_string());
                }
                // The premise is false: refuse it and state the stored fact.
                if let Some((cur, rel)) = &current {
                    if let Some(cur_tok) = self
                        .graph
                        .nodes
                        .get(cur)
                        .and_then(|n| n.token.clone())
                    {
                        let label = crate::graph::family_label(
                            crate::graph::relation_family(rel).unwrap_or("owns"),
                        );
                        return Some(format!("no , {subject} {label} {cur_tok}"));
                    }
                }
                return Some("no".to_string());
            }
            // Open question: "What does Alice own?"
            if let Some((cur, rel)) = current {
                if let Some(cur_tok) = self.graph.nodes.get(&cur).and_then(|n| n.token.clone()) {
                    let _ = rel;
                    return Some(cur_tok);
                }
            }
            return None;
        }
        // General yes/no verification: check the triple exists as an observed
        // fact in the cached triple list, or an edge between the two token nodes.
        let subject = q.subject.clone()?;
        let object = q.object.clone()?;
        let found = self.with_cognitive(|idx| {
            idx.triples.iter().any(|t| {
                t.subject.eq_ignore_ascii_case(&subject)
                    && t.object.eq_ignore_ascii_case(&object)
                    && crate::graph::relation_family(&t.relation) == Some(family)
            })
        });
        if found {
            return Some("yes".to_string());
        }
        // State fact that was superseded: premise is false.
        if let (Some(s), Some(o)) = (
            self.graph.token_map.get(subject.as_str()).map(|v| *v.value()),
            self.graph.token_map.get(object.as_str()).map(|v| *v.value()),
        ) {
            if !self.graph.state_fact_is_current(s, o, &relation) {
                return Some("no".to_string());
            }
        }
        None
    }

    /// Grounded discourse synthesis: find a verified sentence template whose
    /// leading tokens match the prompt and continue from it. This is the
    /// "cognitive" path - it draws on the learned `DiscourseModel` (triple-bound
    /// sentence templates), verified triples, the analogy index and the
    /// emergent role table, so the reply is a real sentence the graph has
    /// observed rather than raw next-token chaining.
    ///
    /// A template only qualifies when it *extends* the prompt: the prompt's
    /// content tokens appear in the template in order, and the template is
    /// longer than the prompt (there is something to say). Among qualifying
    /// templates the highest observation count wins, then the shortest (most
    /// specific), then the deterministic key. Glue-only prompts never qualify
    /// because they have no content token to anchor on.
    ///
    /// Returns the continuation string (the part after the prompt) and the
    /// source triple, or `None` when no template extends the prompt.
    fn synthesize_from_discourse(
        &self,
        tokens: &[String],
        cfg: &ThinkConfig,
    ) -> Option<(String, crate::analogy::Triple)> {
        if tokens.is_empty() {
            return None;
        }
        let roles = self.graph.structural_roles();
        let content: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                !roles.is_glue(t)
                    && !crate::graph::ends_sentence(t)
                    && t.chars().any(|c| c.is_alphanumeric())
            })
            .map(|(i, _)| i)
            .collect();
        // A Glue-only (or punctuation-only) prompt has no content anchor, so
        // there is nothing grounded to continue.
        if content.is_empty() {
            return None;
        }
        // WorkingMemory: bundle the prompt into the register and snap it to the
        // nearest verified node. The snapped node's token is the query's focus
        // and is consulted first when locating the sentence template.
        let mut wm = WorkingMemory::new(self.context_vector(tokens));
        let focus = wm
            .cleanup(&self.graph, &[])
            .and_then(|(id, _)| self.graph.nodes.get(&id).and_then(|n| n.token.clone()))
            .filter(|t| !roles.is_glue(t));
        // Anchor on the rarest prompt/focus token that actually appears in a
        // template; a token with an empty posting list cannot locate a sentence.
        let candidates: Vec<&String> = focus
            .iter()
            .chain(content.iter().map(|&i| &tokens[i]))
            .collect();
        let probe = candidates
            .into_iter()
            .filter(|t| self.template_posting_len(t) > 0)
            .min_by_key(|t| self.template_posting_len(t))?;

        self.with_cognitive(|idx| {
            let mut best: Option<(&crate::discourse::TripleTemplate, usize)> = None;
            for &ti in idx.templates_mentioning(probe) {
                let tpl = &idx.templates[ti];
                let Some(consumed) = template_extends_prompt(&tpl.slots, tokens) else {
                    continue;
                };
                if consumed >= tpl.slots.len() {
                    continue;
                }
                if best.map_or(true, |(b, _)| tpl_prefers(tpl, b)) {
                    best = Some((tpl, consumed));
                }
            }
            if let Some((tpl, consumed)) = best {
                return Some((
                    join_tokens(&tpl.slots[consumed..]),
                    tpl.triple.clone(),
                ));
            }
            // Creative mode only: when no observed sentence continues the
            // prompt, transfer the analogy index's transformation onto the
            // subject and fill the subject's own template with the inferred
            // object (provenance is inferred, never presented as observed).
            if cfg.creativity_permille == 0 {
                return None;
            }
            let subject = tokens
                .iter()
                .rev()
                .find(|t| !roles.is_glue(t) && t.chars().any(|c| c.is_alphanumeric()))?;
            let inferred = idx.analogy.predict(&self.graph, subject)?;
            let swap = idx.templates_mentioning(subject).iter().copied().find(|&ti| {
                idx.templates[ti]
                    .triple
                    .subject
                    .eq_ignore_ascii_case(subject)
                    && idx.templates[ti]
                        .slots
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case(&idx.templates[ti].triple.object))
            })?;
            let tpl = &idx.templates[swap];
            let object_pos = tpl
                .slots
                .iter()
                .rposition(|s| s.eq_ignore_ascii_case(&tpl.triple.object))?;
            let mut slots = tpl.slots.clone();
            slots[object_pos] = inferred.answer.clone();
            Some((join_tokens(&slots), tpl.triple.clone()))
        })
    }

    /// Length of the posting list of templates mentioning `token` (used to pick
    /// the most selective anchor). Zero when the token is unknown to the index.
    fn template_posting_len(&self, token: &str) -> usize {
        self.with_cognitive(|idx| idx.templates_mentioning(token).len())
    }

    /// The depth-1 context node that exactly matches the prompt's fingerprint
    /// (sentence-local key preferred, full-window key as the fallback; the
    /// order swaps when the prompt spans a sentence break). Both System-1 and
    /// System-2 anchor on this node so they agree on the prompt's learned
    /// state.
    fn find_context_node(&self, tokens: &[String]) -> Option<NodeId> {
        let resolved = self.resolve_oov_tokens(tokens);
        let tokens: &[String] = &resolved;
        let q_sentence = self.sentence_context_vector(tokens);
        let q_legacy = self.context_vector(tokens);
        let w = crate::graph::CONTEXT_WINDOW.min(tokens.len());
        let window = &tokens[tokens.len() - w..];
        let crosses_break = window[..window.len().saturating_sub(1)]
            .iter()
            .any(|t| crate::graph::ends_sentence(t));
        let (first, second) = if crosses_break {
            (&q_legacy, &q_sentence)
        } else {
            (&q_sentence, &q_legacy)
        };
        match self.best_context_node(first) {
            Some(hit) => Some(hit.0),
            None if second != first => self.best_context_node(second).map(|h| h.0),
            None => None,
        }
    }

    /// True when the prompt has an exact context-node continuation, which is
    /// more specific than discourse synthesis and must win.
    fn has_exact_context(&self, tokens: &[String]) -> bool {
        self.find_context_node(tokens).is_some()
    }

    /// Answer a prompt: symbolic trigger first, then graph recall/reasoning.
    pub fn think(&self, prompt: &str, cfg: &ThinkConfig) -> (String, ThoughtTrace) {
        let prompt_tokens = Self::prompt_tokens(prompt);
        let mut trace = ThoughtTrace {
            prompt: prompt.to_string(),
            symbolic: symbolic::detect(prompt),
            hops: Vec::new(),
            predicted: Vec::new(),
            used_synthetic: false,
            creativity_permille: cfg.creativity_permille,
            thinking_steps: cfg.thinking_steps,
            complete_sentence: false,
            no_grounded_match: false,
            cleanups: 0,
        };

        // 1. Deterministic symbolic trigger: exact answer at max confidence.
        if let Some(trigger) = &trace.symbolic {
            let result = trigger.result_string();
            trace.predicted.push((result.clone(), u32::MAX));
            return (result, trace);
        }

        // 1b. Question / fact verification: answer from current facts and
        // refuse a false premise instead of freely continuing the question.
        if Self::is_question(prompt, &prompt_tokens) {
            if let Some(answer) = self.answer_question(prompt, &prompt_tokens) {
                trace.predicted.push((answer.clone(), u32::MAX));
                return (answer, trace);
            }
        }

        // A prompt that already ends a sentence is a complete thought. There
        // is nothing to continue: the next token would be punctuation (which
        // fans out to every sentence in the corpus) or a sentence-start word.
        // Stop here instead of guessing an unrelated sentence.
        if prompt_tokens
            .last()
            .map(|t| crate::graph::ends_sentence(t))
            .unwrap_or(false)
        {
            trace.complete_sentence = true;
            return (String::new(), trace);
        }

        // 1c. Grounded cognitive synthesis. When the prompt has no exact
        // context-node continuation, try to continue it from the learned
        // discourse templates (verified triples bound to the sentence that
        // realises them). This is preferred over raw token chaining because
        // it produces a real observed sentence rather than a Glue fan-out.
        if !self.has_exact_context(&prompt_tokens) {
            if let Some((continuation, triple)) =
                self.synthesize_from_discourse(&prompt_tokens, cfg)
            {
                if !continuation.is_empty() {
                    trace.predicted.push((continuation.clone(), u32::MAX));
                    trace.hops.push(HopTrace {
                        step: 0,
                        activated: vec![(
                            0,
                            format!(
                                "discourse:{}|{}|{}",
                                triple.subject, triple.relation, triple.object
                            ),
                            0,
                        )],
                        used_synthetic: false,
                        cleaned_up_to: None,
                        clean_radius_used: 0,
                    });
                    return (continuation, trace);
                }
            }
        }

        // 2. Graph recall / reasoning.
        //
        // Grounding precondition, uniform across System-1 and System-2 and
        // across thinking_steps/creativity: a prompt may enter the candidate
        // loop only when it is anchored by an exact context node or by the
        // cognitive index (two slots of a verified triple, or a significant
        // analogy transform). An unanchored prompt (e.g. `what`, or a sentence
        // sharing one word with the corpus) has nothing learned to continue
        // from; entering the loop would let spreading activation emit an
        // arbitrary sentence-start token. Refuse instead of guessing.
        if !self.has_exact_context(&prompt_tokens)
            && !self.prompt_grounded_by_index(&prompt_tokens)
        {
            trace.no_grounded_match = true;
            return (String::new(), trace);
        }
        let mut emitted: Vec<String> = Vec::new();
        let mut working_tokens = prompt_tokens.clone();
        for step_idx in 0..cfg.max_tokens {
            // Context-drift gate, applied uniformly to System-1 and System-2:
            // once a token has been emitted, keep going only while the extended
            // prefix still matches an exact context node. If the walk leaves
            // the observed sentences the focus token would chain into an
            // unrelated continuation (word salad), so stop the sentence rather
            // than drift. Both routes share this gate so a multi-hop System-2
            // run cannot keep emitting tokens after it has lost context.
            if step_idx > 0 && !self.has_exact_context(&working_tokens) {
                break;
            }
            let mut scratch = ThoughtTrace {
                prompt: String::new(),
                symbolic: None,
                hops: Vec::new(),
                predicted: Vec::new(),
                used_synthetic: false,
                creativity_permille: cfg.creativity_permille,
                thinking_steps: cfg.thinking_steps,
                complete_sentence: false,
                no_grounded_match: false,
                cleanups: 0,
            };
            let ranked = if cfg.thinking_steps > 0 {
                self.system2_candidates(
                    &working_tokens,
                    cfg,
                    if step_idx == 0 { &mut trace } else { &mut scratch },
                )
            } else {
                self.system1_candidates(
                    &working_tokens,
                    cfg,
                    if step_idx == 0 { Some(&mut trace) } else { None },
                )
            };

            if step_idx == 0 {
                trace.predicted = ranked
                    .iter()
                    .take(cfg.beam_width)
                    .map(|(id, s)| (self.node_label(*id), *s as u32))
                    .collect();
            }
            // Glue -> Glue penalty, applied uniformly to both routes: if the
            // current focus token is Glue, another Glue token would be an
            // operator chain with no content anchor, so drop Glue candidates.
            let roles = self.graph.structural_roles();
            let ranked = self.without_glue_chain(ranked, &working_tokens, &roles);
            // Repetition guard: drop tokens already emitted; stop the sentence
            // when the ranking offers nothing new (dense graphs otherwise loop).
            // Also drop superseded state objects when the context sets an
            // exclusive state (e.g. "Alice owns" must not continue with a
            // car she sold).
            let superseded_objs = self.superseded_object_tokens(&working_tokens);
            let mut filtered: Vec<(NodeId, u64)> = if emitted.is_empty() {
                ranked.clone()
            } else {
                let kept: Vec<(NodeId, u64)> = ranked
                    .iter()
                    .copied()
                    .filter(|(id, _)| !emitted.contains(&self.node_label(*id)))
                    .collect();
                if kept.is_empty() {
                    break;
                }
                kept
            };
            if !superseded_objs.is_empty() {
                // Prune even when it empties the list: continuing with a
                // superseded fact would be a wrong answer, so stop instead.
                filtered.retain(|(id, _)| {
                    let lbl = self.node_label(*id);
                    !superseded_objs.iter().any(|s| s.eq_ignore_ascii_case(&lbl))
                });
                if filtered.is_empty() {
                    break;
                }
            }
            let Some(next_id) = self.pick_token(&filtered, cfg) else {
                break;
            };
            self.graph.touch(next_id);
            let Some(token) = self.graph.nodes.get(&next_id).and_then(|n| n.token.clone()) else {
                break;
            };
            emitted.push(token.clone());
            working_tokens.push(token);
            if working_tokens.len() > 64 {
                let drain = working_tokens.len() - 64;
                working_tokens.drain(0..drain);
            }
            if emitted
                .last()
                .map(|t| crate::graph::ends_sentence(t))
                .unwrap_or(false)
            {
                break;
            }
        }

        (join_tokens(&emitted), trace)
    }
}

/// If `prompt` is a prefix of the sentence template `slots`, return the number
/// of slots consumed (so `slots[consumed..]` is the continuation). Matching is
/// case-insensitive; a trailing sentence terminator on the prompt is ignored.
/// Returns `None` when the prompt is not a prefix.
fn template_extends_prompt(slots: &[String], prompt: &[String]) -> Option<usize> {
    let mut p: &[String] = prompt;
    while p.last().map(|t| crate::graph::ends_sentence(t)).unwrap_or(false) {
        p = &p[..p.len() - 1];
    }
    if p.is_empty() || p.len() >= slots.len() {
        return None;
    }
    for (i, pt) in p.iter().enumerate() {
        if !slots[i].eq_ignore_ascii_case(pt) {
            return None;
        }
    }
    Some(p.len())
}

/// Ranking between two candidate templates that both extend the prompt: the
/// most-observed wins, then the shortest (most specific), then the smaller
/// deterministic key.
fn tpl_prefers(a: &crate::discourse::TripleTemplate, b: &crate::discourse::TripleTemplate) -> bool {
    if a.count != b.count {
        return a.count > b.count;
    }
    if a.slots.len() != b.slots.len() {
        return a.slots.len() < b.slots.len();
    }
    a.key() < b.key()
}

/// Join tokens with simple detokenization rules: no space before punctuation,
/// no space after opening brackets.
pub fn join_tokens(tokens: &[String]) -> String {
    let mut out = String::new();
    for (i, t) in tokens.iter().enumerate() {
        let no_space_before = matches!(
            t.as_str(),
            "." | "," | "!" | "?" | ";" | ":" | ")" | "]" | "}" | "'" | "’"
        );
        let prev_is_open = i > 0 && matches!(tokens[i - 1].as_str(), "(" | "[" | "{" | "\"" | "'");
        if i > 0 && !no_space_before && !prev_is_open && !t.is_empty() {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_tokens_is_readable() {
        let toks: Vec<String> = ["The", "car", ".", "(", "red", ")"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(join_tokens(&toks), "The car. (red)");
    }

    #[test]
    fn question_answered_from_topology_without_a_lexical_relation() {
        // "sahiplenir" is not in any vocabulary list: it is discovered because
        // it bridges two distinct (subject, object) pairs in the graph.
        let e = Engine::<32>::new(31);
        e.train_text("Ali sahiplenir kirmizi araba. Veli sahiplenir mavi bisiklet.");
        let (a, _) = e.think("Does Ali sahiplenir araba?", &ThinkConfig::default());
        assert!(a.starts_with("yes"), "topology should verify the fact: {a:?}");
        let (a, _) = e.think("Does Ali sahiplenir bisiklet?", &ThinkConfig::default());
        assert!(a.starts_with("no"), "topology should reject a false premise: {a:?}");
        let (a, _) = e.think("What sahiplenir Ali?", &ThinkConfig::default());
        assert_eq!(a, "araba", "topology should retrieve the object: {a:?}");
    }

    #[test]
    fn glue_chain_filter_only_fires_when_the_focus_is_glue() {
        let e = Engine::<32>::new(41);
        e.train_text("the cat sat on the mat. the dog sat on the rug. the bird sat on the log.");
        let roles = e.graph.structural_roles();
        let glue_tok = e
            .graph
            .token_map
            .iter()
            .map(|x| x.key().clone())
            .find(|t| roles.is_glue(t))
            .expect("some token should emerge as Glue");
        let content_tok = e
            .graph
            .token_map
            .iter()
            .map(|x| x.key().clone())
            .find(|t| roles.is_content_anchor(t))
            .expect("some token should emerge as a Content anchor");
        let glue_id = *e.graph.token_map.get(&glue_tok).unwrap();
        let content_id = *e.graph.token_map.get(&content_tok).unwrap();
        let ranked = vec![(glue_id, 100u64), (content_id, 50u64)];

        // Focus is Glue: the Glue candidate is dropped, the content one stays.
        let kept = e.without_glue_chain(ranked.clone(), &[glue_tok.clone()], &roles);
        assert!(
            kept.iter().all(|(id, _)| !roles.is_glue(&e.node_label(*id))),
            "Glue -> Glue continuation must be blocked, got {kept:?}"
        );
        assert!(kept.iter().any(|(id, _)| *id == content_id));

        // Focus is Content: nothing is dropped (grammar still needs Glue).
        let kept = e.without_glue_chain(ranked.clone(), &[content_tok.clone()], &roles);
        assert_eq!(kept.len(), ranked.len());
    }

    #[test]
    fn ungrounded_prompt_is_refused_in_every_thinking_mode() {
        let e = Engine::<32>::new(42);
        e.train_text("Alice owns a red car. Bob owns a blue bike.");
        for (steps, creativity) in [(0u32, 0u32), (0, 1000), (3, 0), (3, 1000)] {
            let cfg = ThinkConfig {
                thinking_steps: steps,
                creativity_permille: creativity,
                max_tokens: 8,
                ..Default::default()
            };
            for prompt in ["what", "who are you", "what fruit did Adam eat"] {
                let (answer, trace) = e.think(prompt, &cfg);
                assert_eq!(
                    answer, "",
                    "prompt {prompt:?} steps={steps} creativity={creativity} leaked {answer:?}"
                );
                assert!(
                    trace.no_grounded_match,
                    "prompt {prompt:?} steps={steps} should report no grounded match"
                );
            }
        }
    }

    #[test]
    fn system2_stays_anchored_on_the_exact_context_node() {
        let e = Engine::<32>::new(43);
        e.train_text("Alice owns a red car. Bob owns a blue bike.");
        let cfg = ThinkConfig {
            thinking_steps: 3,
            creativity_permille: 0,
            max_tokens: 4,
            ..Default::default()
        };
        let (answer, trace) = e.think("Alice owns a red", &cfg);
        assert!(
            answer.starts_with("car"),
            "System-2 on an exact context should recall 'car', got {answer:?}"
        );
        assert!(!trace.no_grounded_match);
    }
}

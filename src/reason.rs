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

pub struct Engine<const WORDS: usize> {
    pub graph: SparseGraph<WORDS>,
}

impl<const WORDS: usize> Engine<WORDS> {
    pub fn new(seed: u64) -> Self {
        Self {
            graph: SparseGraph::new(seed),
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
        // Training indexes both fingerprints. A prompt that spans a sentence
        // break uses the full window (it carries the preceding sentence, which
        // disambiguates); a prompt inside one sentence uses the sentence-local
        // key. Each falls back to the other so legacy and sentence-only
        // models both resolve.
        let q_sentence = self.sentence_context_vector(tokens);
        let q_legacy = self.context_vector(tokens);
        let w = crate::graph::CONTEXT_WINDOW.min(tokens.len());
        let window = &tokens[tokens.len() - w..];
        // A break strictly inside the trailing window means the prompt spans
        // sentences: the preceding sentence is then part of the key.
        let crosses_break = window[..window.len().saturating_sub(1)]
            .iter()
            .any(|t| crate::graph::ends_sentence(t));
        let (first, second) = if crosses_break {
            (&q_legacy, &q_sentence)
        } else {
            (&q_sentence, &q_legacy)
        };
        let found = match self.best_context_node(first) {
            Some(hit) => Some(hit),
            None if second != first => self.best_context_node(second),
            None => None,
        };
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
        // Fallback: direct continuation of the last prompt token.
        if let Some(last) = tokens.last() {
            if let Some(id) = self.graph.token_map.get(last.as_str()) {
                let mut frontier = HashMap::new();
                frontier.insert(*id, 500u64);
                let (ranked, used_synthetic) = self.token_candidates(&frontier, cfg);
                if let Some(tr) = trace.as_deref_mut() {
                    tr.used_synthetic |= used_synthetic;
                }
                return ranked;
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

        // --- Seeds: known prompt token nodes, weighted by distance from the
        // last *known* token (the query's focus). Unknown prompt words are
        // skipped rather than diluting the recency signal.
        let known: Vec<NodeId> = tokens
            .iter()
            .filter_map(|tok| self.graph.token_map.get(tok.as_str()).map(|v| *v))
            .collect();
        let mut activation: HashMap<NodeId, u64> = HashMap::new();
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
        ranked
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
            cleanups: 0,
        };

        // 1. Deterministic symbolic trigger: exact answer at max confidence.
        if let Some(trigger) = &trace.symbolic {
            let result = trigger.result_string();
            trace.predicted.push((result.clone(), u32::MAX));
            return (result, trace);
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

        // 2. Graph recall / reasoning.
        let mut emitted: Vec<String> = Vec::new();
        let mut working_tokens = prompt_tokens.clone();
        for step_idx in 0..cfg.max_tokens {
            let mut scratch = ThoughtTrace {
                prompt: String::new(),
                symbolic: None,
                hops: Vec::new(),
                predicted: Vec::new(),
                used_synthetic: false,
                creativity_permille: cfg.creativity_permille,
                thinking_steps: cfg.thinking_steps,
                complete_sentence: false,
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
            // Repetition guard: drop tokens already emitted; stop the sentence
            // when the ranking offers nothing new (dense graphs otherwise loop).
            let filtered: Vec<(NodeId, u64)> = if emitted.is_empty() {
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
}

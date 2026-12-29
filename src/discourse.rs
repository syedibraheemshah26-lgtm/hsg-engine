//! Disentangled discourse generation with syntax frames (Milestone 9).
//!
//! The naive token-by-token loop in `reason.rs` can drift: it emits the most
//! likely next token given the surface context, which is a local decision.
//! This module separates *what* to say from *how* to say it:
//!
//!   * `extract_discourse` recovers `(subject, relation, object)` triples and
//!     the token-length skeleton of each sentence in the graph (`SyntaxFrame`:
//!     a role per position, e.g. `SUBJ REL DET ADJ OBJ PUNCT`).
//!   * `generate` picks a frame, fills its slots with concept payloads drawn
//!     from the graph (by role), and linearises the result. Because the frame
//!     and the payloads are bound separately (`frame XOR payload` in HDC terms),
//!     a wrong word never corrupts the sentence shape and vice versa.
//!
//! Generation is **triple-coupled**: a `DiscoursePlan` is always bound to the
//! verified triple whose sentence it came from (`source_triple`), and every
//! slot (determiner, modifier, object, punctuation) is taken from that same
//! sentence. Role slots are never filled independently from global pooled
//! lists, so a determiner or an adjective from one fact cannot leak into
//! another fact's sentence.
//!
//! All integer/bitwise; no floats.

use crate::analogy::{
    discover_relational_bridges, extract_triples_with_bridges, is_content_word, is_relation_word,
    BridgeTable, Triple,
};
use crate::graph::SparseGraph;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

/// Syntactic role of one token position in a sentence skeleton.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotRole {
    Subject,
    Relation,
    Determiner,
    Adjective,
    Object,
    Punctuation,
    Other,
}

impl SlotRole {
    pub fn label(self) -> &'static str {
        match self {
            SlotRole::Subject => "SUBJ",
            SlotRole::Relation => "REL",
            SlotRole::Determiner => "DET",
            SlotRole::Adjective => "ADJ",
            SlotRole::Object => "OBJ",
            SlotRole::Punctuation => "PUNCT",
            SlotRole::Other => "OTHER",
        }
    }
}

/// The skeleton of a sentence: a role per token position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxFrame {
    pub roles: Vec<SlotRole>,
    /// Number of times this frame was observed in the corpus.
    pub count: u32,
}

impl SyntaxFrame {
    pub fn len(&self) -> usize {
        self.roles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roles.is_empty()
    }

    /// Deterministic skeleton string, e.g. `SUBJ REL DET ADJ OBJ PUNCT`.
    pub fn key(&self) -> String {
        self.roles
            .iter()
            .map(|r| r.label())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// A filled frame ready to be linearised.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoursePlan {
    pub frame: SyntaxFrame,
    /// One token per frame position (same length as `frame.roles`).
    pub tokens: Vec<String>,
    /// The verified triple this sentence realises. Always `Some` for plans
    /// produced by `fill_frame`/`generate` (triple-coupled generation).
    pub source_triple: Option<Triple>,
}

impl DiscoursePlan {
    /// Join the filled tokens with the tokenizer's detokenization rules.
    pub fn render(&self) -> String {
        crate::reason::join_tokens(&self.tokens)
    }
}

/// A sentence observed in the graph that realises a verified triple, together
/// with the exact tokens that filled each slot. This is the unit generation
/// draws from: subject, relation, modifiers, object and punctuation are kept
/// together so a plan is always internally consistent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripleTemplate {
    pub triple: Triple,
    pub frame: SyntaxFrame,
    /// Tokens of the sentence, aligned position-for-position with `frame.roles`.
    pub slots: Vec<String>,
    pub count: u32,
}

impl TripleTemplate {
    /// Deterministic key for deduplication and stable ordering.
    pub fn key(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.triple.subject,
            self.triple.relation,
            self.triple.object,
            self.frame.key()
        )
    }
}

/// Effective content-word test: uses the emergent role table when a graph is
/// available (a token is content when it is *not* an emergent Glue/Operator
/// node), and falls back to the graph-free structural check otherwise.
fn is_content_eff(roles: Option<&crate::roles::TokenRoles>, tok: &str) -> bool {
    match roles {
        Some(r) => !r.is_glue(tok) && !crate::graph::ends_sentence(tok),
        None => is_content_word(tok),
    }
}

/// Effective glue/operator test: a token is an emergent Glue node (high
/// branching entropy, wide degree). Without a graph there is no topology to
/// consult, so no token is classified as glue.
fn is_glue_eff(roles: Option<&crate::roles::TokenRoles>, tok: &str) -> bool {
    roles.map(|r| r.is_glue(tok)).unwrap_or(false)
}

/// Classify the tokens of one sentence into a `SyntaxFrame`.
///
/// Role rules (deterministic, no POS tagger):
///   * sentence terminators -> `Punctuation`;
///   * the relation word -> `Relation`;
///   * determiners (`a`, `the`, ...) -> `Determiner` **wherever they appear**,
///     so a determiner can never be mistaken for a `Subject`;
///   * before the relation: the first content word is the `Subject`; any other
///     content word is a modifier (`Adjective`);
///   * after the relation: the last content word is the `Object`; content
///     words before it are modifiers (`Adjective`) — so a noun can never be
///     classified as an `Adjective`;
///   * function words and pronouns -> `Other`.
///
/// If no relation is present the sentence has no subject/object structure and
/// every content word is left as `Other`. When `relation` is `None`, the
/// relation position is discovered from the graph topology through `bridges`
/// (never from a lexical verb list).
pub fn frame_for_sentence(
    tokens: &[String],
    relation: Option<&str>,
    bridges: Option<&BridgeTable>,
) -> SyntaxFrame {
    frame_for_sentence_with_roles(tokens, relation, bridges, None)
}

/// As [`frame_for_sentence`], but consults the graph's emergent role table to
/// decide which tokens are Glue/Operator (determiners / function words) and
/// which are Content Anchors - no lexical list.
pub fn frame_for_sentence_with_roles(
    tokens: &[String],
    relation: Option<&str>,
    bridges: Option<&BridgeTable>,
    emergent: Option<&crate::roles::TokenRoles>,
) -> SyntaxFrame {
    let n = tokens.len();
    let mut roles = vec![SlotRole::Other; n];
    for (i, tok) in tokens.iter().enumerate() {
        if crate::graph::ends_sentence(tok) {
            roles[i] = SlotRole::Punctuation;
        }
    }
    // Locate the relation: the explicit one if supplied, otherwise the first
    // token the graph topology recognises as a relational bridge.
    let rel_idx = relation
        .and_then(|r| tokens.iter().position(|t| t.eq_ignore_ascii_case(r)))
        .or_else(|| {
            let b = bridges?;
            tokens
                .iter()
                .position(|t| !crate::graph::ends_sentence(t) && is_relation_word(t, b))
        });
    let Some(rel_idx) = rel_idx else {
        // No relation -> no subject/object structure.
        return SyntaxFrame { roles, count: 1 };
    };
    // A determiner is an emergent glue/operator token that leads into a content
    // word (the noun-phrase head) - emergent, no lexical list. Precomputed
    // because the loop below mutates `roles`.
    let is_det: Vec<bool> = (0..n)
        .map(|i| {
            is_glue_eff(emergent, &tokens[i])
                && i + 1 < n
                && roles[i + 1] != SlotRole::Punctuation
                && is_content_eff(emergent, &tokens[i + 1])
        })
        .collect();
    // Last content word after the relation (the object head).
    let last_content = tokens
        .iter()
        .enumerate()
        .rev()
        .find(|(i, t)| {
            *i != rel_idx
                && roles[*i] != SlotRole::Punctuation
                && !is_det[*i]
                && is_content_eff(emergent, t)
        })
        .map(|(i, _)| i);

    let mut seen_relation = false;
    let mut subject_assigned = false;
    for (i, tok) in tokens.iter().enumerate() {
        if roles[i] == SlotRole::Punctuation {
            continue;
        }
        if i == rel_idx {
            roles[i] = SlotRole::Relation;
            seen_relation = true;
            continue;
        }
        if is_det[i] {
            roles[i] = SlotRole::Determiner;
            continue;
        }
        if !is_content_eff(emergent, tok) {
            roles[i] = SlotRole::Other;
            continue;
        }
        if !seen_relation {
            if !subject_assigned {
                roles[i] = SlotRole::Subject;
                subject_assigned = true;
            } else {
                roles[i] = SlotRole::Adjective;
            }
        } else if Some(i) == last_content {
            roles[i] = SlotRole::Object;
        } else {
            roles[i] = SlotRole::Adjective;
        }
    }
    SyntaxFrame { roles, count: 1 }
}

/// A sentence split from a flat token stream (tokens include the terminator).
fn split_sentences(tokens: &[String]) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for tok in tokens {
        cur.push(tok.clone());
        if crate::graph::ends_sentence(tok) {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// True when `sentence` contains the triple's subject, relation and object in
/// that order (case-insensitive). This is the gate that ties a sentence to a
/// verified triple: fragments that do not realise a triple are discarded.
fn sentence_realises(sentence: &[String], t: &Triple) -> bool {
    let pos = |needle: &str| {
        sentence
            .iter()
            .position(|tok| tok.eq_ignore_ascii_case(needle))
    };
    let (Some(s), Some(r), Some(o)) = (pos(&t.subject), pos(&t.relation), pos(&t.object)) else {
        return false;
    };
    s < r && r < o
}

/// The discourse model: observed syntax frames, per-triple sentence templates
/// and the verified triples themselves.
#[derive(Clone, Debug, Default)]
pub struct DiscourseModel {
    pub frames: Vec<SyntaxFrame>,
    /// role -> tokens observed in that role, for inspection only (generation
    /// uses `templates`, never these global pools).
    pub role_tokens: Vec<(SlotRole, Vec<String>)>,
    pub triples: Vec<Triple>,
    /// Sentences that realise a verified triple, slot-aligned.
    pub templates: Vec<TripleTemplate>,
    /// `frame.key() -> index in frames`, so accumulation is O(1) instead of a
    /// per-comparison `key()` allocation scan.
    frame_index: HashMap<String, usize>,
    /// `template.key() -> index in templates`, for O(1) template accumulation.
    template_index: HashMap<String, usize>,
    /// `role -> index in role_tokens`, so role lookup is O(1).
    role_index: HashMap<SlotRole, usize>,
    /// `(role, token)` already recorded, replacing the linear dedupe scan.
    role_seen: HashSet<(SlotRole, String)>,
}

impl DiscourseModel {
    pub fn new() -> Self {
        Self::default()
    }

    fn remember_role_token(&mut self, role: SlotRole, tok: &str) {
        if !self.role_seen.insert((role, tok.to_string())) {
            return;
        }
        let idx = match self.role_index.get(&role).copied() {
            Some(i) => i,
            None => {
                self.role_tokens.push((role, Vec::new()));
                let i = self.role_tokens.len() - 1;
                self.role_index.insert(role, i);
                i
            }
        };
        self.role_tokens[idx].1.push(tok.to_string());
    }

    /// Record a frame observation, reusing the `frame.key()` computed by the
    /// caller so no string is rebuilt during accumulation.
    fn observe_frame(&mut self, frame: &SyntaxFrame, key: String) {
        match self.frame_index.get(&key).copied() {
            Some(i) => self.frames[i].count += 1,
            None => {
                let i = self.frames.len();
                self.frames.push(frame.clone());
                self.frame_index.insert(key, i);
            }
        }
    }

    /// Record a template observation, reusing the `template.key()` computed by
    /// the caller so no string is rebuilt during accumulation.
    fn observe_template(&mut self, template: TripleTemplate, key: String) {
        match self.template_index.get(&key).copied() {
            Some(i) => self.templates[i].count += 1,
            None => {
                let i = self.templates.len();
                self.templates.push(template);
                self.template_index.insert(key, i);
            }
        }
    }

    pub fn role_candidates(&self, role: SlotRole) -> &[String] {
        self.role_tokens
            .iter()
            .find(|(r, _)| *r == role)
            .map(|(_, list)| list.as_slice())
            .unwrap_or(&[])
    }

    /// Most-observed frame (deterministic tie-break by key).
    pub fn best_frame(&self) -> Option<&SyntaxFrame> {
        self.frames
            .iter()
            .max_by(|a, b| a.count.cmp(&b.count).then(b.key().cmp(&a.key())))
    }

    /// Templates matching a frame skeleton, in deterministic order.
    pub fn templates_for_frame(&self, frame: &SyntaxFrame) -> Vec<&TripleTemplate> {
        let key = frame.key();
        let mut out: Vec<&TripleTemplate> = self
            .templates
            .iter()
            .filter(|t| t.frame.key() == key)
            .collect();
        out.sort_by(|a, b| a.key().cmp(&b.key()));
        out
    }
}

/// Build a discourse model from the graph's triples and sentence skeletons.
pub fn extract_discourse<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    max_triples: usize,
) -> DiscourseModel {
    let bridges = discover_relational_bridges(graph);
    let triples = extract_triples_with_bridges(graph, &bridges, max_triples);
    extract_discourse_with_bridges(graph, &bridges, &triples)
}

/// As [`extract_discourse`], but reuses a precomputed bridge table and triple
/// scan so callers that already scanned the graph (telemetry, analogy index)
/// do not walk it again.
pub fn extract_discourse_with_bridges<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    bridges: &BridgeTable,
    triples: &[Triple],
) -> DiscourseModel {
    let mut model = DiscourseModel::new();
    let emergent = graph.structural_roles();
    // Sentence skeletons: rebuild sentences from the context-node labels, which
    // carry the token sequence of each sentence fragment.
    let mut sentences: Vec<Vec<String>> = Vec::new();
    let mut labels: Vec<String> = graph
        .nodes
        .iter()
        .filter_map(|e| {
            let n = e.value();
            if n.depth == 1 {
                n.label.clone()
            } else {
                None
            }
        })
        .filter(|l| l.starts_with("ctx["))
        .collect();
    labels.sort();
    for label in labels {
        if let Some(inner) = label.strip_prefix("ctx[").and_then(|s| s.strip_suffix(']')) {
            let toks: Vec<String> = Tokenizer::tokenize(inner)
                .into_iter()
                .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
                .map(|t| t.text)
                .collect();
            if toks.is_empty() {
                continue;
            }
            sentences.push(toks);
        }
    }
    // Also split any long fragment that already contains a sentence terminator.
    let mut all_sentences: Vec<Vec<String>> = Vec::new();
    for s in sentences {
        all_sentences.extend(split_sentences(&s));
    }
    // Index verified triples by their ASCII-lowercased subject (matching the
    // case-folding used by `sentence_realises`), so a sentence only inspects
    // the triples whose subject it actually contains instead of scanning the
    // whole triple list on every sentence.
    let mut by_subject: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, t) in triples.iter().enumerate() {
        by_subject
            .entry(t.subject.to_ascii_lowercase())
            .or_default()
            .push(i);
    }
    for sentence in all_sentences {
        // Only sentences that realise a verified triple are kept: this is what
        // prevents fragments, prefixes and cross-sentence windows from
        // polluting the frame/role model.
        let sent_set: HashSet<String> =
            sentence.iter().map(|t| t.to_ascii_lowercase()).collect();
        let mut cand: Vec<usize> = Vec::new();
        for tok in &sent_set {
            if let Some(list) = by_subject.get(tok.as_str()) {
                cand.extend(list.iter().copied());
            }
        }
        cand.sort_unstable();
        cand.dedup();
        let mut chosen: Option<usize> = None;
        for &i in &cand {
            let t = &triples[i];
            // Necessary condition first (cheap set lookups), then the ordered
            // `s < r < o` check. Ascending index order preserves the original
            // first-match semantics.
            if sent_set.contains(&t.relation.to_ascii_lowercase())
                && sent_set.contains(&t.object.to_ascii_lowercase())
                && sentence_realises(&sentence, t)
            {
                chosen = Some(i);
                break;
            }
        }
        let Some(triple) = chosen.map(|i| triples[i].clone()) else {
            continue;
        };
        let frame =
            frame_for_sentence_with_roles(&sentence, Some(&triple.relation), Some(bridges), Some(&emergent));
        if frame.len() < 3 || frame.roles.len() != sentence.len() {
            continue;
        }
        for (tok, role) in sentence.iter().zip(frame.roles.iter()) {
            model.remember_role_token(*role, tok);
        }
        // Compute each key once and reuse it for O(1) accumulation instead of
        // rebuilding the key string on every comparison in a linear scan.
        let frame_key = frame.key();
        model.observe_frame(&frame, frame_key);
        let template = TripleTemplate {
            triple,
            frame,
            slots: sentence,
            count: 1,
        };
        let template_key = template.key();
        model.observe_template(template, template_key);
    }
    model.triples = triples.to_vec();
    model
}

/// Fill `frame` with a triple-coupled payload. The plan's tokens are taken
/// from one sentence that realised a verified triple with this exact frame, so
/// subject, relation, modifiers, object and punctuation are always consistent.
/// `seed` selects deterministically among the matching templates.
pub fn fill_frame(model: &DiscourseModel, frame: &SyntaxFrame, seed: usize) -> Option<DiscoursePlan> {
    if frame.is_empty() {
        return None;
    }
    let matching = model.templates_for_frame(frame);
    if matching.is_empty() {
        return None;
    }
    let t = matching[seed % matching.len()];
    Some(DiscoursePlan {
        frame: t.frame.clone(),
        tokens: t.slots.clone(),
        source_triple: Some(t.triple.clone()),
    })
}

/// Generate a sentence by filling the most-observed frame from a verified
/// triple's own sentence template.
pub fn generate(model: &DiscourseModel, seed: usize) -> Option<String> {
    if model.templates.is_empty() {
        return None;
    }
    let frame = model.best_frame()?;
    fill_frame(model, frame, seed)
        .or_else(|| {
            // The best frame may have no triple-bound template; fall back to the
            // first template's frame rather than emitting an uncoupled sentence.
            let mut ordered: Vec<&TripleTemplate> = model.templates.iter().collect();
            ordered.sort_by(|a, b| a.key().cmp(&b.key()));
            let t = ordered[seed % ordered.len()];
            Some(DiscoursePlan {
                frame: t.frame.clone(),
                tokens: t.slots.clone(),
                source_triple: Some(t.triple.clone()),
            })
        })
        .map(|p| p.render())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Emergent roles for a small graph where the article `a` branches widely
    /// enough to emerge as a Glue/Operator node (no lexical list).
    fn emergent_roles() -> crate::roles::TokenRoles {
        let g = SparseGraph::<32>::new(31);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat.",
            &crate::ingest::IngestConfig::default(),
        );
        crate::roles::TokenRoles::build(&g)
    }

    #[test]
    fn frame_classifies_roles() {
        let toks: Vec<String> = ["Alice", "owns", "a", "red", "car", "."]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let roles = emergent_roles();
        let frame = frame_for_sentence_with_roles(&toks, Some("owns"), None, Some(&roles));
        assert_eq!(frame.roles[0], SlotRole::Subject);
        assert_eq!(frame.roles[1], SlotRole::Relation);
        assert_eq!(frame.roles[2], SlotRole::Determiner);
        assert_eq!(frame.roles[4], SlotRole::Object);
        assert_eq!(frame.roles[5], SlotRole::Punctuation);
        assert_eq!(frame.key(), "SUBJ REL DET ADJ OBJ PUNCT");
    }

    #[test]
    fn determiner_is_never_subject_and_noun_is_never_adjective() {
        let roles = emergent_roles();
        // A fragment that opens with a determiner must not classify it as SUBJ.
        let toks: Vec<String> = ["a", "red", "car", "."]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let frame = frame_for_sentence_with_roles(&toks, None, None, Some(&roles));
        assert!(frame.roles.iter().all(|r| *r != SlotRole::Subject));
        // A real sentence: the noun (car) is the object, never an adjective.
        let toks: Vec<String> = ["Alice", "owns", "a", "red", "car", "."]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let frame = frame_for_sentence_with_roles(&toks, Some("owns"), None, Some(&roles));
        assert_eq!(frame.roles[4], SlotRole::Object);
        assert_ne!(frame.roles[4], SlotRole::Adjective);
    }

    #[test]
    fn discourse_extracts_frames_and_generates() {
        let g = SparseGraph::<32>::new(21);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let model = extract_discourse(&g, 64);
        assert!(!model.frames.is_empty(), "expected at least one frame");
        assert!(!model.triples.is_empty());
        let out = generate(&model, 0).expect("should generate a sentence");
        assert!(!out.is_empty());
    }

    #[test]
    fn generation_is_deterministic_for_a_seed() {
        let g = SparseGraph::<32>::new(22);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let model = extract_discourse(&g, 64);
        let a = generate(&model, 7);
        let b = generate(&model, 7);
        assert_eq!(a, b);
    }

    #[test]
    fn generation_is_coupled_to_a_verified_triple() {
        let g = SparseGraph::<32>::new(23);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat.",
            &crate::ingest::IngestConfig::default(),
        );
        let model = extract_discourse(&g, 64);
        assert!(!model.templates.is_empty());
        let frame = model.best_frame().cloned().unwrap();
        for seed in 0..6 {
            let plan = fill_frame(&model, &frame, seed).expect("plan");
            let triple = plan.source_triple.as_ref().expect("source triple must be set");
            // Every plan must contain its own triple's subject, relation and object.
            assert!(plan.tokens.iter().any(|t| t.eq_ignore_ascii_case(&triple.subject)));
            assert!(plan.tokens.iter().any(|t| t.eq_ignore_ascii_case(&triple.relation)));
            assert!(plan.tokens.iter().any(|t| t.eq_ignore_ascii_case(&triple.object)));
        }
    }
}

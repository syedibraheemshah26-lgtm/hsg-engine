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
//! All integer/bitwise; no floats.

use crate::analogy::{extract_triples, Triple};
use crate::graph::SparseGraph;
use crate::tokenizer::Tokenizer;

/// Syntactic role of one token position in a sentence skeleton.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub source_triple: Option<Triple>,
}

impl DiscoursePlan {
    /// Join the filled tokens with the tokenizer's detokenization rules.
    pub fn render(&self) -> String {
        crate::reason::join_tokens(&self.tokens)
    }
}

fn is_determiner(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "a" | "an" | "the" | "this" | "that" | "these" | "those" | "my" | "his" | "her" | "its"
    )
}

fn is_adjective_hint(tok: &str) -> bool {
    // Without a POS tagger, an adjective is a content word that follows a
    // determiner and precedes a noun. The caller checks the position; this is
    // only a stopword filter.
    !is_determiner(tok) && !crate::subword::is_pronoun(tok)
}

/// Classify the tokens of one sentence into a `SyntaxFrame`.
pub fn frame_for_sentence(tokens: &[String], relation: Option<&str>) -> SyntaxFrame {
    let mut roles = Vec::with_capacity(tokens.len());
    let mut seen_relation = false;
    let last_content = tokens
        .iter()
        .rposition(|t| !crate::graph::ends_sentence(t))
        .unwrap_or(0);
    for (i, tok) in tokens.iter().enumerate() {
        let role = if crate::graph::ends_sentence(tok) {
            SlotRole::Punctuation
        } else if relation.map_or(false, |r| r.eq_ignore_ascii_case(tok)) {
            seen_relation = true;
            SlotRole::Relation
        } else if i == 0 {
            SlotRole::Subject
        } else if is_determiner(tok) {
            SlotRole::Determiner
        } else if seen_relation && i < last_content {
            // After the relation, a content word that is not the final content
            // word is a modifier (adjective) of the object.
            SlotRole::Adjective
        } else if seen_relation {
            SlotRole::Object
        } else if is_adjective_hint(tok) {
            SlotRole::Adjective
        } else {
            SlotRole::Other
        };
        roles.push(role);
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

/// The discourse model: observed syntax frames and the tokens that filled each
/// role, so a frame can be re-filled with new concepts.
#[derive(Clone, Debug, Default)]
pub struct DiscourseModel {
    pub frames: Vec<SyntaxFrame>,
    /// role -> tokens observed in that role (deterministic insertion order).
    pub role_tokens: Vec<(SlotRole, Vec<String>)>,
    pub triples: Vec<Triple>,
}

impl DiscourseModel {
    pub fn new() -> Self {
        Self::default()
    }

    fn remember_role_token(&mut self, role: SlotRole, tok: &str) {
        let entry = match self.role_tokens.iter_mut().find(|(r, _)| *r == role) {
            Some((_, list)) => list,
            None => {
                self.role_tokens.push((role, Vec::new()));
                &mut self.role_tokens.last_mut().unwrap().1
            }
        };
        if !entry.iter().any(|t| t == tok) {
            entry.push(tok.to_string());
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
}

/// Build a discourse model from the graph's triples and sentence skeletons.
pub fn extract_discourse<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    max_triples: usize,
) -> DiscourseModel {
    let mut model = DiscourseModel::new();
    let triples = extract_triples(graph, max_triples);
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
    for sentence in all_sentences {
        let rel = triples
            .iter()
            .find(|t| {
                sentence
                    .iter()
                    .any(|tok| tok.eq_ignore_ascii_case(&t.relation))
            })
            .map(|t| t.relation.as_str());
        let frame = frame_for_sentence(&sentence, rel);
        if frame.len() < 3 {
            continue;
        }
        for (tok, role) in sentence.iter().zip(frame.roles.iter()) {
            model.remember_role_token(*role, tok);
        }
        if let Some(existing) = model.frames.iter_mut().find(|f| f.key() == frame.key()) {
            existing.count += 1;
        } else {
            model.frames.push(frame);
        }
    }
    model.triples = triples;
    model
}

/// Fill `frame` with concept payloads. `seed` indexes the deterministic choice
/// among the candidates for each role (so repeated calls with the same seed
/// produce the same sentence).
pub fn fill_frame(model: &DiscourseModel, frame: &SyntaxFrame, seed: usize) -> Option<DiscoursePlan> {
    if frame.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(frame.roles.len());
    for (pos, role) in frame.roles.iter().enumerate() {
        let cands = model.role_candidates(*role);
        if cands.is_empty() {
            return None;
        }
        let pick = cands[(seed.wrapping_add(pos)) % cands.len()].clone();
        tokens.push(pick);
    }
    Some(DiscoursePlan {
        frame: frame.clone(),
        tokens,
        source_triple: None,
    })
}

/// Generate a sentence by filling the most-observed frame with fresh payloads.
pub fn generate(model: &DiscourseModel, seed: usize) -> Option<String> {
    let frame = model.best_frame()?;
    fill_frame(model, frame, seed).map(|p| p.render())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_classifies_roles() {
        let toks: Vec<String> = ["Alice", "owns", "a", "red", "car", "."]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let frame = frame_for_sentence(&toks, Some("owns"));
        assert_eq!(frame.roles[0], SlotRole::Subject);
        assert_eq!(frame.roles[1], SlotRole::Relation);
        assert_eq!(frame.roles[2], SlotRole::Determiner);
        assert_eq!(frame.roles[4], SlotRole::Object);
        assert_eq!(frame.roles[5], SlotRole::Punctuation);
        assert_eq!(frame.key(), "SUBJ REL DET ADJ OBJ PUNCT");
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
}

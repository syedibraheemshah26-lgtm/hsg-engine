//! Holographic analogy layer: role-filler binding and vector analogies.
//!
//! All operations are pure bitwise XOR over hypervectors, so they are exact,
//! deterministic and float-free:
//!
//!   bind(role, filler)   = role XOR filler
//!   unbind(bound, role)  = bound XOR role        (recovers filler)
//!   analogy(a, b, c)     = a XOR b XOR c         (a:b :: c:?)
//!
//! A *fact* is the majority bundle of its bound role-filler pairs. Decoding a
//! slot unbinds the role and returns the nearest token in the vocabulary by
//! exact POPCNT Hamming distance — never a threshold guess.

use crate::graph::{infer_schema, EdgeType, NodeId, SchemaMask, SparseGraph};
use crate::hypervector::HyperVector;
use crate::tokenizer::Tokenizer;

/// Bind a role vector to a filler vector (XOR).
#[inline]
pub fn bind<const WORDS: usize>(
    role: &HyperVector<WORDS>,
    filler: &HyperVector<WORDS>,
) -> HyperVector<WORDS> {
    role.xor(filler)
}

/// Unbind a role from a bound vector (XOR is its own inverse).
#[inline]
pub fn unbind<const WORDS: usize>(
    bound: &HyperVector<WORDS>,
    role: &HyperVector<WORDS>,
) -> HyperVector<WORDS> {
    bound.xor(role)
}

/// Deterministic role hypervector from a role name.
pub fn role_vector<const WORDS: usize>(role: &str) -> HyperVector<WORDS> {
    Tokenizer::encode::<WORDS>(&format!("role:{role}"))
}

/// Encode a fact as the majority bundle of its bound role-filler pairs.
pub fn encode_fact<const WORDS: usize>(slots: &[(&str, &str)]) -> HyperVector<WORDS> {
    let parts: Vec<HyperVector<WORDS>> = slots
        .iter()
        .map(|(role, filler)| {
            bind::<WORDS>(
                &role_vector::<WORDS>(role),
                &crate::subword::subword_vector::<WORDS>(filler),
            )
        })
        .collect();
    if parts.is_empty() {
        return HyperVector::zero();
    }
    HyperVector::bundle(&parts)
}

/// Unbind `role` from a fact vector and return the raw probe (no lookup).
pub fn slot_probe<const WORDS: usize>(
    fact: &HyperVector<WORDS>,
    role: &str,
) -> HyperVector<WORDS> {
    unbind(fact, &role_vector::<WORDS>(role))
}

/// Confidence in permille that a Hamming distance is a genuine match rather
/// than the random baseline (0 = indistinguishable from random, 1000 = exact).
pub fn confidence_permille<const WORDS: usize>(distance: u32) -> u32 {
    let bits = HyperVector::<WORDS>::BITS as u32;
    let baseline = bits / 2;
    if distance >= baseline {
        return 0;
    }
    ((baseline - distance) * 1000) / baseline
}

/// Minimum confidence (permille) for an analogical match to be reported.
///
/// A bare `distance < BITS/2` cutoff accepts anything better than random, which
/// lets a random probe pass with confidence near zero (e.g. 47‰). Requiring
/// 150‰ means the probe must be at least ~15% closer than the random baseline
/// (`distance <= 0.4 * BITS`) before the transfer is believed.
pub const MIN_ANALOGY_CONFIDENCE_PERMILLE: u32 = 150;

/// True when a Hamming `distance` is significant enough for an analogy answer
/// (confidence at or above [`MIN_ANALOGY_CONFIDENCE_PERMILLE`]).
pub fn analogy_is_significant<const WORDS: usize>(distance: u32) -> bool {
    confidence_permille::<WORDS>(distance) >= MIN_ANALOGY_CONFIDENCE_PERMILLE
}

#[derive(Clone, Debug)]
pub struct AnalogyResult<const WORDS: usize> {
    pub answer: Option<String>,
    pub distance: u32,
    pub confidence_permille: u32,
    pub probe: HyperVector<WORDS>,
}

/// Decode the filler bound to `role` inside `fact` by unbinding and taking the
/// nearest token in the graph vocabulary (exact Hamming scan).
pub fn decode_slot<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    fact: &HyperVector<WORDS>,
    role: &str,
) -> Option<(String, u32)> {
    let probe = slot_probe(fact, role);
    let cands = graph.nearest_tokens(&probe, 1, u32::MAX);
    cands.first().and_then(|(id, dist)| {
        graph
            .nodes
            .get(id)
            .and_then(|n| n.token.clone())
            .map(|tok| (tok, *dist))
    })
}

/// Canonical XOR analogy: solve `a : b :: c : ?` as `d = a XOR b XOR c`.
///
/// Exact identity cases hold with distance 0 (e.g. `analogy(a, a, a) == a`,
/// `analogy(a, b, b) == a`). For unrelated random tokens the probe is far from
/// every vocabulary vector, and `confidence_permille` reports that honestly.
pub fn solve_analogy<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    a: &str,
    b: &str,
    c: &str,
) -> AnalogyResult<WORDS> {
    let va = crate::subword::subword_vector::<WORDS>(a);
    let vb = crate::subword::subword_vector::<WORDS>(b);
    let vc = crate::subword::subword_vector::<WORDS>(c);
    let probe = va.xor(&vb).xor(&vc);
    let best = graph.nearest_tokens(&probe, 1, u32::MAX).into_iter().next();
    match best {
        Some((id, dist)) if analogy_is_significant::<WORDS>(dist) => {
            let answer = graph
                .nodes
                .get(&id)
                .and_then(|n| n.token.clone());
            AnalogyResult {
                answer,
                distance: dist,
                confidence_permille: confidence_permille::<WORDS>(dist),
                probe,
            }
        }
        // Below the calibrated cutoff: decline the analogy rather than offer a
        // nearest token that is indistinguishable from random noise.
        Some((_, dist)) => AnalogyResult {
            answer: None,
            distance: dist,
            confidence_permille: confidence_permille::<WORDS>(dist),
            probe,
        },
        None => AnalogyResult {
            answer: None,
            distance: u32::MAX,
            confidence_permille: 0,
            probe,
        },
    }
}

/// Build a *relational difference* vector from observed pairs: the majority
/// bundle of `bind(a_i, b_i)`. Transferring it onto a new `c` via
/// `probe = c XOR relation` yields the analog `d` when the relation is shared.
pub fn relation_vector<const WORDS: usize>(pairs: &[(&str, &str)]) -> HyperVector<WORDS> {
    let parts: Vec<HyperVector<WORDS>> = pairs
        .iter()
        .map(|(a, b)| {
            crate::subword::subword_vector::<WORDS>(a)
                .xor(&crate::subword::subword_vector::<WORDS>(b))
        })
        .collect();
    if parts.is_empty() {
        return HyperVector::zero();
    }
    HyperVector::bundle(&parts)
}

/// Apply a relational difference to `c` and return the nearest vocabulary
/// token (exact Hamming scan).
pub fn transfer<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    relation: &HyperVector<WORDS>,
    c: &str,
) -> Option<(String, u32)> {
    let probe = crate::subword::subword_vector::<WORDS>(c).xor(relation);
    let (id, dist) = graph.nearest_tokens(&probe, 1, u32::MAX).into_iter().next()?;
    graph
        .nodes
        .get(&id)
        .and_then(|n| n.token.clone())
        .map(|tok| (tok, dist))
}

// ---------------------------------------------------------------------------
// Analogical invention: structure mapping over observed relations
// ---------------------------------------------------------------------------
//
// `solve_analogy` answers "a : b :: c : ?" for a single token triple. The
// invention layer below works over the *graph's own* relation triples:
//
//   1. `extract_triples` recovers subject-relation-object triples from the
//      observed co-occurrence graph (pattern: `S R O` within a sentence).
//   2. `map_structures` aligns two relation systems A and B by their shared
//      relation words and shared structure (a subject with two relations maps
//      consistently to the subject with the same two relations).
//   3. `invent` transfers a relation missing from B across the alignment and
//      proposes it as a HYPOTHESIS edge - never an Observed fact, never
//      traversed in strict factual mode.

/// A subject-relation-object triple recovered from the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Triple {
    pub subject: String,
    pub relation: String,
    pub object: String,
    /// Logical schema of the relation word (from `infer_schema`).
    pub schema: SchemaMask,
}

/// Function words that are never a subject or an object of a relation.
fn is_function_word(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "a" | "an" | "the" | "of" | "to" | "in" | "on" | "at" | "and" | "or" | "but" | "with"
            | "for" | "by" | "from" | "as" | "that" | "this" | "these" | "those" | "it" | "its"
            | "his" | "her" | "their" | "my" | "our" | "your" | "is" | "are" | "was" | "were"
            | "be" | "been" | "being" | "has" | "have" | "had" | "do" | "does" | "did" | "will"
            | "would" | "can" | "could" | "may" | "might" | "shall" | "should" | "not" | "no"
            | "then" | "than" | "so" | "very" | "also" | "just" | "only" | "all" | "some" | "any"
            | "each" | "every" | "both" | "more" | "most" | "other" | "such" | "own" | "same"
    )
}

/// True for a content word: not a function word and not a sentence terminator.
/// Used to pick the subject/object head of a triple and to reject determiners
/// and auxiliaries from role slots.
pub fn is_content_word(tok: &str) -> bool {
    !is_function_word(tok) && !crate::graph::ends_sentence(tok)
}

/// True for any relation word: a word with a typed schema, or a generic
/// transitive verb. Generic verbs participate in triples with `SchemaMask::NONE`
/// so untyped relations are still recoverable for analogical transfer.
pub fn is_relation_word(tok: &str) -> bool {
    if !infer_schema(tok).is_empty() {
        return true;
    }
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "likes" | "like" | "loves" | "love" | "hates" | "hate" | "eats" | "eat" | "drinks"
            | "drink" | "uses" | "use" | "knows" | "know" | "sees" | "see" | "wants" | "want"
            | "needs" | "need" | "finds" | "find" | "keeps" | "keep" | "holds" | "hold"
            | "drives" | "drive" | "rides" | "ride" | "reads" | "read" | "writes" | "write"
            | "builds" | "build" | "makes" | "make" | "feeds" | "feed" | "visits" | "visit"
            | "fears" | "fear" | "trusts" | "trust" | "helps" | "help" | "guards" | "guard"
            | "wears" | "wear" | "carries" | "carry" | "teaches" | "teach" | "learns" | "learn"
    )
}

/// Split a context-node label (`ctx[Alice owns a red car]`) into its tokens.
fn label_tokens(label: &str) -> Option<Vec<String>> {
    let inner = label.strip_prefix("ctx[")?.strip_suffix(']')?;
    let toks: Vec<String> = Tokenizer::tokenize(inner)
        .into_iter()
        .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
        .map(|t| t.text)
        .collect();
    if toks.is_empty() {
        None
    } else {
        Some(toks)
    }
}

/// Recover `subject relation object` triples from the observed graph.
///
/// The graph stores sentences as a chain of depth-1 context nodes: a context
/// node's label is the tokens seen so far (`ctx[Alice owns a red car]`) and its
/// Immediate Observed edge points at the next token. Concatenating the label
/// with that next token therefore reconstructs a sentence fragment. A fragment
/// ending at a sentence terminator is a complete sentence (when it fits the
/// context window); for each relation word in it we take the nearest preceding
/// content word as subject and the last content word before the terminator as
/// object.
///
/// This is a deterministic, integer-only, allocation-light scan. The
/// `max_triples` cap bounds the result.
pub fn extract_triples<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    max_triples: usize,
) -> Vec<Triple> {
    let mut out: Vec<Triple> = Vec::new();
    if max_triples == 0 {
        return out;
    }
    // Context nodes in deterministic order by label.
    let mut contexts: Vec<(NodeId, String)> = Vec::new();
    for entry in graph.nodes.iter() {
        let n = entry.value();
        if n.depth == 1 {
            if let Some(lbl) = n.label.as_deref() {
                if lbl.starts_with("ctx[") {
                    contexts.push((n.id, lbl.to_string()));
                }
            }
        }
    }
    contexts.sort_by(|a, b| a.1.cmp(&b.1));
    for (ctx_id, label) in contexts {
        if out.len() >= max_triples {
            break;
        }
        let Some(mut seq) = label_tokens(&label) else {
            continue;
        };
        // The token this context predicts completes the fragment.
        let mut next_toks: Vec<String> = Vec::new();
        for nb in graph.outgoing(ctx_id, false) {
            if nb.edge_type != EdgeType::Observed {
                continue;
            }
            if let Some(n) = graph.nodes.get(&nb.node) {
                if n.depth == 0 {
                    if let Some(tok) = n.token.clone() {
                        next_toks.push(tok);
                    }
                }
            }
        }
        next_toks.sort();
        for nt in next_toks {
            if !crate::graph::ends_sentence(&nt) {
                continue;
            }
            seq.push(nt.clone());
            // Scan the fragment for relation words.
            for (i, tok) in seq.iter().enumerate() {
                if out.len() >= max_triples {
                    break;
                }
                let schema = infer_schema(tok);
                if !is_relation_word(tok) {
                    continue;
                }
                // Subject: nearest preceding content word.
                let subject = seq[..i]
                    .iter()
                    .rev()
                    .find(|t| !is_function_word(t) && !crate::graph::ends_sentence(t))
                    .cloned();
                let Some(subject) = subject else { continue };
                // Object: last content word after the relation before the terminator.
                let object = seq[i + 1..]
                    .iter()
                    .filter(|t| !is_function_word(t) && !crate::graph::ends_sentence(t))
                    .last()
                    .cloned();
                let Some(object) = object else { continue };
                if subject == object {
                    continue;
                }
                let t = Triple {
                    subject,
                    relation: tok.clone(),
                    object,
                    schema,
                };
                if !out.contains(&t) {
                    out.push(t);
                }
            }
            seq.pop();
        }
    }
    out
}

/// Alignment between two relation systems (A and B) by shared relation words
/// and shared structure. `pairs` maps an A-entity to a B-entity.
#[derive(Clone, Debug, Default)]
pub struct StructureMap {
    pub pairs: Vec<(String, String)>,
    /// Number of aligned relation/entity correspondences supporting the map.
    pub support: usize,
}

impl StructureMap {
    pub fn partner_of(&self, a_entity: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(a, _)| a == a_entity)
            .map(|(_, b)| b.as_str())
    }

    pub fn a_of(&self, b_entity: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(_, b)| b == b_entity)
            .map(|(a, _)| a.as_str())
    }
}

/// Map two relation systems by aligning entities that share the same relation
/// signature: an entity in A and an entity in B are paired when they are the
/// subject (or object) of the same relation word. The alignment is scored by
/// the number of shared relation roles; the highest-scoring consistent pairing
/// wins (deterministic greedy matching, integer scores only).
pub fn map_structures(a: &[Triple], b: &[Triple]) -> StructureMap {
    // Distinct entities on each side.
    let mut a_entities: Vec<String> = Vec::new();
    for t in a {
        for e in [&t.subject, &t.object] {
            if !a_entities.contains(e) {
                a_entities.push(e.clone());
            }
        }
    }
    a_entities.sort();
    let mut b_entities: Vec<String> = Vec::new();
    for t in b {
        for e in [&t.subject, &t.object] {
            if !b_entities.contains(e) {
                b_entities.push(e.clone());
            }
        }
    }
    b_entities.sort();

    // Score every (a_entity, b_entity) candidate by shared relation roles.
    let mut scored: Vec<(usize, String, String)> = Vec::new();
    for ae in &a_entities {
        for be in &b_entities {
            let mut score = 0usize;
            for ta in a.iter().filter(|t| &t.subject == ae || &t.object == ae) {
                for tb in b.iter().filter(|t| &t.subject == be || &t.object == be) {
                    if ta.relation == tb.relation {
                        score += 1;
                        if (ta.subject == *ae) == (tb.subject == *be) {
                            score += 1;
                        }
                    }
                }
            }
            if score > 0 {
                scored.push((score, ae.clone(), be.clone()));
            }
        }
    }
    scored.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));

    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut support = 0usize;
    let mut used_a: Vec<String> = Vec::new();
    let mut used_b: Vec<String> = Vec::new();
    for (score, ae, be) in scored {
        if used_a.contains(&ae) || used_b.contains(&be) {
            continue;
        }
        support += score;
        used_a.push(ae.clone());
        used_b.push(be.clone());
        pairs.push((ae, be));
    }
    pairs.sort();
    StructureMap { pairs, support }
}

/// An invented relation proposed by analogical transfer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invention {
    pub subject: String,
    pub relation: String,
    pub object: String,
    /// Confidence in permille derived from structure-map support.
    pub confidence_permille: u32,
    /// The A-side triple that licensed the transfer.
    pub source: Triple,
}

/// Invent relations in B by transferring relations from A across a structure
/// map. Only relations that A has and B lacks are proposed; a relation that B
/// already has (same subject/relation/object) is skipped.
/// Confidence is integer-only: `min(1000, support * 100 + 200)`.
pub fn invent(a: &[Triple], b: &[Triple], map: &StructureMap) -> Vec<Invention> {
    let mut out: Vec<Invention> = Vec::new();
    for ta in a {
        let Some(b_subject) = map.partner_of(&ta.subject) else {
            continue;
        };
        let Some(b_object) = map.partner_of(&ta.object) else {
            continue;
        };
        if b_subject == b_object {
            continue;
        }
        let known = b.iter().any(|tb| {
            tb.subject == b_subject && tb.object == b_object && tb.relation == ta.relation
        });
        if known {
            continue;
        }
        let confidence = (map.support as u32 * 100 + 200).min(1000);
        let inv = Invention {
            subject: b_subject.to_string(),
            relation: ta.relation.clone(),
            object: b_object.to_string(),
            confidence_permille: confidence,
            source: ta.clone(),
        };
        if !out.contains(&inv) {
            out.push(inv);
        }
    }
    out
}

/// Full analogical-invention pass: extract triples from the graph, split them
/// into two relation systems by subject, map the structures and propose the
/// missing relations as `Hypothesis` edges.
///
/// A hypothesis is keyed by `(subject, relation, object)` and stored in the
/// graph's hypothesis registry; the co-occurrence graph already links every
/// token pair in a sentence (untyped), so an Observed co-occurrence edge does
/// not mean the *relation* is known. An existing hypothesis with the same
/// relation is refreshed, not duplicated.
///
/// Returns the number of hypothesis edges added/refreshed.
pub fn invent_from_graph<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    max_triples: usize,
) -> usize {
    let triples = extract_triples(graph, max_triples);
    if triples.len() < 2 {
        return 0;
    }
    // Two parallel relation systems: the first subject alphabetically is A,
    // the rest is B.
    let mut subjects: Vec<String> = triples.iter().map(|t| t.subject.clone()).collect();
    subjects.sort();
    subjects.dedup();
    if subjects.len() < 2 {
        return 0;
    }
    let split = subjects[0].clone();
    let a: Vec<Triple> = triples.iter().filter(|t| t.subject == split).cloned().collect();
    let b: Vec<Triple> = triples.iter().filter(|t| t.subject != split).cloned().collect();
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let map = map_structures(&a, &b);
    let inventions = invent(&a, &b, &map);
    let mut added = 0usize;
    for inv in inventions {
        let Some(s_id) = graph.token_map.get(inv.subject.as_str()).map(|v| *v.value()) else {
            continue;
        };
        let Some(o_id) = graph.token_map.get(inv.object.as_str()).map(|v| *v.value()) else {
            continue;
        };
        // Already proposed with the same relation?
        if graph
            .hypothesis_relations()
            .iter()
            .any(|h| h.from == s_id && h.to == o_id && h.relation == inv.relation)
        {
            continue;
        }
        let schema = inv.source.schema.union(SchemaMask::HYPOTHESIS);
        let delta = (inv.confidence_permille / 100).max(1);
        graph.add_hypothesis(
            s_id,
            o_id,
            &inv.relation,
            schema,
            delta,
            inv.confidence_permille,
        );
        added += 1;
    }
    added
}

// ---------------------------------------------------------------------------
// Holographic analogy index (transformation vectors)
// ---------------------------------------------------------------------------
//
// A *transformation* T = A XOR B captures "A : B" as a reusable mapping. When
// a query "a : ?" arrives and no direct triple matches, the index finds the
// closest stored transformation T' and answers `T' XOR a`. The answer is a
// derived guess, never an observed fact: it is tagged INFERRED_ANALOGY.

/// Provenance tag of an answer produced by the analogy index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalogyProvenance {
    /// A direct relation triple existed in the graph.
    Observed,
    /// Derived by transferring a transformation vector across the index.
    InferredAnalogy,
}

/// An analogy answer from the index.
#[derive(Clone, Debug)]
pub struct IndexedAnalogy<const WORDS: usize> {
    pub answer: String,
    pub distance: u32,
    pub confidence_permille: u32,
    pub provenance: AnalogyProvenance,
    /// The stored transformation `(a, b)` that licensed the transfer.
    pub basis: (String, String),
    pub probe: HyperVector<WORDS>,
}

/// The holographic analogy index: transformation vectors built from verified
/// relation pairs, queried by exact POPCNT Hamming distance.
pub struct AnalogyIndex<const WORDS: usize> {
    /// (source A, target B, T = vec(A) XOR vec(B))
    transforms: Vec<(String, String, HyperVector<WORDS>)>,
    max_entries: usize,
}

impl<const WORDS: usize> AnalogyIndex<WORDS> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            transforms: Vec::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Add a transformation for the pair `(a, b)`: `T = vec(a) XOR vec(b)`.
    /// Identical pairs are not duplicated; past `max_entries` the oldest is
    /// evicted so the index stays bounded in RAM.
    pub fn insert(&mut self, a: &str, b: &str) {
        if a == b {
            return;
        }
        if self.transforms.iter().any(|(x, y, _)| x == a && y == b) {
            return;
        }
        let vector = crate::subword::subword_vector::<WORDS>(a)
            .xor(&crate::subword::subword_vector::<WORDS>(b));
        if self.transforms.len() >= self.max_entries {
            self.transforms.remove(0);
        }
        self.transforms.push((a.to_string(), b.to_string(), vector));
    }

    /// Build an index from the graph's verified relation pairs: for every
    /// Observed relation triple `(S, R, O)` we add the transformation
    /// `S -> O` (the subject and object are related by R).
    pub fn from_graph(graph: &SparseGraph<WORDS>, max_triples: usize) -> Self {
        let mut idx = Self::new(max_triples);
        for t in extract_triples(graph, max_triples) {
            idx.insert(&t.subject, &t.object);
        }
        idx
    }

    /// The stored transformation whose `T` is closest to `vec(a) XOR vec(b)`.
    /// Returns `(index, hamming distance)`.
    pub fn closest_transform(&self, a: &str, b: &str) -> Option<(usize, u32)> {
        if self.transforms.is_empty() {
            return None;
        }
        let q = crate::subword::subword_vector::<WORDS>(a)
            .xor(&crate::subword::subword_vector::<WORDS>(b));
        let mut best: Option<(usize, u32)> = None;
        for (i, (_, _, v)) in self.transforms.iter().enumerate() {
            let d = q.hamming_distance(v);
            if best.map_or(true, |(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best
    }

    /// Answer `a : ?`: find the transformation whose source A best matches `a`,
    /// apply it (`probe = T XOR vec(a)`), and snap to the nearest vocabulary
    /// token. Tagged `InferredAnalogy`. Returns None when the index is empty,
    /// no source matches, or the probe has no vocabulary candidate.
    pub fn predict(
        &self,
        graph: &SparseGraph<WORDS>,
        a: &str,
    ) -> Option<IndexedAnalogy<WORDS>> {
        if self.transforms.is_empty() {
            return None;
        }
        let va = crate::subword::subword_vector::<WORDS>(a);
        let mut best: Option<(usize, u32)> = None;
        for (i, (src, _, _)) in self.transforms.iter().enumerate() {
            let d = va.hamming_distance(&crate::subword::subword_vector::<WORDS>(src));
            if best.map_or(true, |(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        let (idx, src_dist) = best?;
        // Reject a basis that is not recognisably similar to the query: a bare
        // `src_dist < BITS/2` cutoff admits random matches (confidence near
        // zero). Require the calibrated significance threshold instead.
        if !analogy_is_significant::<WORDS>(src_dist) {
            return None;
        }
        let (src, tgt, t) = &self.transforms[idx];
        // The stored transformation must be backed by a verified Observed
        // triple in the graph: an unobserved (Synthetic/Hypothesis) or
        // superseded-state source is not a reliable basis for transfer.
        let basis_triple = extract_triples(graph, 512)
            .into_iter()
            .find(|tr| tr.subject == *src && tr.object == *tgt);
        let Some(basis_triple) = basis_triple else {
            return None;
        };
        if let (Some(s_id), Some(o_id)) = (
            graph.token_map.get(src.as_str()).map(|v| *v.value()),
            graph.token_map.get(tgt.as_str()).map(|v| *v.value()),
        ) {
            if !graph.state_fact_is_current(s_id, o_id, &basis_triple.relation) {
                return None;
            }
        }
        let probe = va.xor(t);
        let (id, dist) = graph.nearest_tokens(&probe, 1, u32::MAX).into_iter().next()?;
        // The transferred answer must itself be above the calibrated cutoff:
        // a nearest-token scan always returns *some* token, so gate on
        // significance rather than accepting the argmin unconditionally.
        if !analogy_is_significant::<WORDS>(dist) {
            return None;
        }
        let answer = graph.nodes.get(&id).and_then(|n| n.token.clone())?;
        // Do not echo the query or the basis source back as the answer.
        if answer == a || answer == *src {
            return None;
        }
        Some(IndexedAnalogy {
            answer,
            distance: dist,
            confidence_permille: confidence_permille::<WORDS>(dist),
            provenance: AnalogyProvenance::InferredAnalogy,
            basis: (src.clone(), tgt.clone()),
            probe,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_unbind_is_exact() {
        let role = role_vector::<32>("color");
        let filler = Tokenizer::encode::<32>("red");
        let bound = bind(&role, &filler);
        assert_eq!(unbind(&bound, &role).hamming_distance(&filler), 0);
    }

    #[test]
    fn encode_fact_decodes_slot_by_nearest_token() {
        let g = SparseGraph::<32>::new(1);
        for t in ["Alice", "red", "car", "Bob", "blue", "bike"] {
            g.token_node(t);
        }
        let fact = encode_fact::<32>(&[("owner", "Alice"), ("color", "red"), ("object", "car")]);
        let (tok, dist) = decode_slot(&g, &fact, "color").expect("decode");
        assert_eq!(tok, "red", "distance {dist}");
        assert!(confidence_permille::<32>(dist) > 0);
    }

    #[test]
    fn xor_analogy_identities_are_exact() {
        let g = SparseGraph::<32>::new(2);
        for t in ["a", "b", "c"] {
            g.token_node(t);
        }
        let r1 = solve_analogy(&g, "a", "a", "a");
        assert_eq!(r1.answer.as_deref(), Some("a"));
        assert_eq!(r1.distance, 0);
        let r2 = solve_analogy(&g, "a", "b", "b");
        assert_eq!(r2.answer.as_deref(), Some("a"));
        assert_eq!(r2.distance, 0);
    }

    #[test]
    fn confidence_is_zero_at_random_baseline() {
        let bits = HyperVector::<32>::BITS as u32;
        assert_eq!(confidence_permille::<32>(0), 1000);
        assert_eq!(confidence_permille::<32>(bits / 2), 0);
        assert_eq!(confidence_permille::<32>(bits), 0);
    }

    #[test]
    fn extract_triples_recovers_subject_relation_object() {
        let g = SparseGraph::<32>::new(11);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let triples = extract_triples(&g, 64);
        assert!(
            triples.iter().any(|t| t.subject == "Alice" && t.relation == "owns" && t.object == "car"),
            "expected (Alice, owns, car), got {triples:?}"
        );
        assert!(
            triples.iter().any(|t| t.subject == "Bob" && t.relation == "owns" && t.object == "bike"),
            "expected (Bob, owns, bike), got {triples:?}"
        );
    }

    #[test]
    fn invention_transfers_a_relation_missing_from_the_target_system() {
        let g = SparseGraph::<32>::new(12);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Alice drives the car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let added = invent_from_graph(&g, 128);
        assert!(added > 0, "expected at least one invented relation");
        // The invention is a named hypothesis Bob drives bike, never Observed.
        let hyp = g.hypothesis_relations();
        assert!(
            hyp.iter().any(|h| h.relation == "drives"),
            "expected a drives hypothesis, got {hyp:?}"
        );
        let bob = *g.token_map.get("Bob").unwrap().value();
        let bike = *g.token_map.get("bike").unwrap().value();
        assert!(
            g.outgoing_with(bob, true, true)
                .iter()
                .any(|n| n.node == bike && n.edge_type == EdgeType::Hypothesis),
            "expected Hypothesis edge Bob -> bike"
        );
        // Strict factual traversal does not expose the hypothesis.
        assert!(g.outgoing(bob, false).iter().all(|n| n.edge_type != EdgeType::Hypothesis));
        assert!(g.outgoing_with(bob, true, false).iter().all(|n| n.edge_type != EdgeType::Hypothesis));
    }

    #[test]
    fn analogy_index_transfers_a_stored_transformation() {
        let g = SparseGraph::<32>::new(13);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let mut idx = AnalogyIndex::<32>::new(64);
        idx.insert("Alice", "car");
        assert_eq!(idx.len(), 1);
        let r = idx.predict(&g, "Alice").expect("index should predict");
        assert_eq!(r.answer, "car");
        assert_eq!(r.provenance, AnalogyProvenance::InferredAnalogy);
        assert_eq!(r.basis, ("Alice".to_string(), "car".to_string()));
    }

    #[test]
    fn analogy_index_rejects_unrelated_query() {
        let g = SparseGraph::<32>::new(14);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car.",
            &crate::ingest::IngestConfig::default(),
        );
        let mut idx = AnalogyIndex::<32>::new(64);
        idx.insert("Alice", "car");
        assert!(idx.predict(&g, "zebra").is_none());
    }

    #[test]
    fn analogy_index_from_graph_builds_transformations() {
        let g = SparseGraph::<32>::new(15);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let idx = AnalogyIndex::<32>::from_graph(&g, 64);
        assert!(idx.len() >= 2, "expected at least two transformations");
    }

    #[test]
    fn map_structures_aligns_shared_relations() {
        let a = vec![Triple {
            subject: "Alice".into(),
            relation: "owns".into(),
            object: "car".into(),
            schema: SchemaMask::OWNERSHIP,
        }];
        let b = vec![Triple {
            subject: "Bob".into(),
            relation: "owns".into(),
            object: "bike".into(),
            schema: SchemaMask::OWNERSHIP,
        }];
        let map = map_structures(&a, &b);
        assert_eq!(map.partner_of("Alice"), Some("Bob"));
        assert_eq!(map.partner_of("car"), Some("bike"));
        assert!(map.support >= 2);
    }
}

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

/// True for a content word: not an emergent Structural Glue / Operator node and
/// not a sentence terminator. Used to pick the subject/object head of a triple
/// and to reject determiners and auxiliaries from role slots.
///
/// This is kept as a standalone structural check for callers with **no** graph
/// context: with no topology to consult, every non-terminator is a candidate
/// content word (no lexical list is consulted). Graph-aware callers use
/// [`crate::roles::TokenRoles::is_content`] which additionally rejects
/// tokens that emerged as high-entropy glue/operators.
pub fn is_content_word(tok: &str) -> bool {
    !crate::graph::ends_sentence(tok)
}

/// Role-aware content-word test: a token is content when it is *not* an
/// emergent Glue/Operator node and not a sentence terminator.
fn is_content_in(roles: &crate::roles::TokenRoles, tok: &str) -> bool {
    !roles.is_glue(tok) && !crate::graph::ends_sentence(tok)
}

/// Minimum number of distinct `(subject, object)` pairs a token must bridge,
/// in at least this many distinct context windows, to be recognised as a
/// Relational Bridge. Two distinct entity pairs is the smallest corpus that
/// exhibits a reusable relation pattern, and this is a pure integer threshold
/// - no dictionary of verbs, in any language.
pub const RELATIONAL_BRIDGE_MIN_PAIRS: usize = 2;
/// Minimum number of distinct context windows in which those pairs appear.
pub const RELATIONAL_BRIDGE_MIN_WINDOWS: usize = 2;

/// Structural relation discovery over the graph's context-node topology.
pub struct BridgeTable {
    /// Tokens that structurally bridge multiple `(subject, object)` pairs, with
    /// their distinct-pair support (descending for deterministic reporting).
    pub bridges: Vec<(String, usize)>,
    /// Token -> whether it is a relational bridge (case-sensitive as stored).
    bridge_set: std::collections::HashSet<String>,
}

impl BridgeTable {
    /// Build a bridge table from already-extracted triples: a relation token
    /// that occurs with at least two distinct `(subject, object)` pairs is a
    /// bridge. Lets Q&A reuse a triple scan instead of re-discovering.
    pub fn from_triples(triples: &[Triple]) -> Self {
        use std::collections::{HashMap, HashSet};
        let mut pairs: HashMap<String, HashSet<(String, String)>> = HashMap::new();
        for t in triples {
            pairs
                .entry(t.relation.clone())
                .or_default()
                .insert((t.subject.clone(), t.object.clone()));
        }
        let mut bridges: Vec<(String, usize)> = pairs
            .into_iter()
            .filter(|(_, p)| p.len() >= RELATIONAL_BRIDGE_MIN_PAIRS)
            .map(|(r, p)| (r, p.len()))
            .collect();
        bridges.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let bridge_set = bridges.iter().map(|(r, _)| r.clone()).collect();
        Self { bridges, bridge_set }
    }

    pub fn is_bridge(&self, tok: &str) -> bool {
        self.bridge_set.contains(tok)
    }

    pub fn is_empty(&self) -> bool {
        self.bridge_set.is_empty()
    }
}

/// Discover relational bridges from graph topology alone.
///
/// A *Relational Bridge* is a token `r` that, in multiple distinct context
/// windows, sits between a content subject before it and a content object
/// after it, and that connects at least `RELATIONAL_BRIDGE_MIN_PAIRS` distinct
/// `(subject, object)` pairs. This is a degree/symmetry criterion on the graph
/// (how many distinct entity pairs the token relates), not a lexical one, so it
/// works identically across natural prose, code and any language.
///
/// Sentential contexts are still used to localise subject/object; the topology
/// only decides *which* tokens count as relations. Fragments that do not end in
/// a sentence terminator are included (clause-level extraction).
pub fn discover_relational_bridges<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
) -> BridgeTable {
    use std::collections::{HashMap, HashSet};
    // For each candidate relation token: distinct (subject, object) pairs and
    // the distinct windows they were found in.
    let mut pairs: HashMap<String, HashSet<(String, String)>> = HashMap::new();
    let mut windows: HashMap<String, HashSet<String>> = HashMap::new();
    // Structural heads: content words that head a phrase (immediately followed
    // by a function word that in turn leads to a content word). This recognises
    // a relation from a single well-formed occurrence, e.g. "X drives the Y",
    // without any lexical list.
    let mut heads: HashSet<String> = HashSet::new();
    let mut candidates: Vec<(NodeId, String)> = Vec::new();
    for entry in graph.nodes.iter() {
        let n = entry.value();
        if n.depth == 1 {
            if let Some(lbl) = n.label.as_deref() {
                if lbl.starts_with("ctx[") {
                    candidates.push((n.id, lbl.to_string()));
                }
            }
        }
    }
    candidates.sort_by(|a, b| a.1.cmp(&b.1));
    // Emergent role table (glue/operator vs content anchor) from the graph's
    // own topology - replaces the former hardcoded function-word list.
    let roles = graph.structural_roles();
    for (ctx_id, label) in candidates {
        let _ = ctx_id;
        let Some(seq) = label_tokens(&label) else {
            continue;
        };
        // Only sentence-local windows count: a window that carries a sentence
        // terminator before its last token is a legacy cross-sentence window
        // (its first content word is a fragment of the previous sentence).
        if seq[..seq.len().saturating_sub(1)]
            .iter()
            .any(|t| crate::graph::ends_sentence(t))
        {
            continue;
        }
        let window = normalize_window(&seq);
        // A window's structure is: first content token = subject, the next
        // content token = head relation, last content token = object. Only
        // the head relation is a candidate, so modifiers between subject and
        // object cannot masquerade as relations.
        let content_positions: Vec<usize> = seq
            .iter()
            .enumerate()
            .filter(|(_, t)| is_content_in(&roles, t))
            .map(|(i, _)| i)
            .collect();
        if content_positions.len() < 3 {
            continue;
        }
        let subject = &seq[content_positions[0]];
        let rel = &seq[content_positions[1]];
        let object = &seq[*content_positions.last().unwrap()];
        if crate::graph::ends_sentence(rel) || subject.eq_ignore_ascii_case(object) {
            continue;
        }
        // Head structure: rel immediately follows the subject AND is followed
        // by a glue/operator token that in turn leads to a content word. That
        // is the shape of a relation heading a determiner phrase ("X drives
        // the Y"), so a modifier inside a noun phrase ("I think that the car
        // is red") cannot be mistaken for a relation.
        let rel_pos = content_positions[1];
        if rel_pos == content_positions[0] + 1
            && rel_pos + 1 < seq.len()
            && roles.is_glue(&seq[rel_pos + 1])
            && !crate::graph::ends_sentence(&seq[rel_pos + 1])
            && seq[rel_pos + 2..]
                .iter()
                .any(|t| is_content_in(&roles, t))
        {
            heads.insert(rel.clone());
        }
        pairs
            .entry(rel.clone())
            .or_default()
            .insert((subject.clone(), object.clone()));
        windows
            .entry(rel.clone())
            .or_default()
            .insert(window);
    }
    let mut bridges: Vec<(String, usize)> = Vec::new();
    let mut bridge_set = HashSet::new();
    for (rel, distinct_pairs) in pairs {
        let window_count = windows.get(&rel).map(|w| w.len()).unwrap_or(0);
        if distinct_pairs.len() >= RELATIONAL_BRIDGE_MIN_PAIRS
            && window_count >= RELATIONAL_BRIDGE_MIN_WINDOWS
        {
            bridges.push((rel.clone(), distinct_pairs.len()));
            bridge_set.insert(rel);
        }
    }
    // Structural heads are relations with a single well-formed occurrence.
    for rel in heads {
        if bridge_set.insert(rel.clone()) {
            bridges.push((rel, 1));
        }
    }
    bridges.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    BridgeTable {
        bridges,
        bridge_set,
    }
}

/// A context window identity: the token sequence joined into a comparable key.
fn normalize_window(seq: &[String]) -> String {
    seq.join("\u{1}")
}

/// True when `tok` is recognised as a relation by graph structure.
pub fn is_relation_word(tok: &str, bridges: &BridgeTable) -> bool {
    bridges.is_bridge(tok)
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
/// Relations are discovered from **topology** (see [`discover_relational_bridges`]):
/// a token that structurally bridges multiple `(subject, object)` pairs is a
/// Relational Bridge, with no lexical verb dictionary. The graph stores
/// sentences as a chain of depth-1 context nodes: a context node's label is the
/// tokens seen so far (`ctx[Alice owns a red car]`) and its Observed edge points
/// at the next token. Each label (and label + predicted token) is a fragment;
/// for every bridge in it we take the nearest preceding content word as subject
/// and the last following content word as object. Fragments are extracted
/// **without requiring a trailing sentence terminator**, so clauses inside a
/// longer sentence also yield triples.
///
/// This is a deterministic, integer-only scan. The `max_triples` cap bounds the
/// result; deduplication uses a hash set so it stays linear in the number of
/// extracted triples.
pub fn extract_triples<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    max_triples: usize,
) -> Vec<Triple> {
    let bridges = discover_relational_bridges(graph);
    extract_triples_with_bridges(graph, &bridges, max_triples)
}

/// Same as [`extract_triples`] but reuses an already-discovered bridge table so
/// a caller that needs both (e.g. the discourse model) scans the graph once.
pub fn extract_triples_with_bridges<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    bridges: &BridgeTable,
    max_triples: usize,
) -> Vec<Triple> {
    let mut out: Vec<Triple> = Vec::new();
    if max_triples == 0 {
        return out;
    }
    if bridges.is_empty() {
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
    let mut seen: std::collections::HashSet<(String, String, String)> =
        std::collections::HashSet::new();
    let roles = graph.structural_roles();
    for (ctx_id, label) in contexts {
        if out.len() >= max_triples {
            break;
        }
        let Some(seq) = label_tokens(&label) else {
            continue;
        };
        // Tokens this context predicts (Observed outgoing edges to depth-0).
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
        next_toks.dedup();
        // A window contributes on its own when it already contains a bridge and
        // has no content-word continuation (a complete clause). Terminator
        // continuations are appended and extracted as complete sentences.
        // Prefixes whose continuation is still a content word are skipped, so
        // mid-phrase objects are not extracted as triples.
        let has_bridge = seq.iter().any(|t| bridges.is_bridge(t));
        let content_next = next_toks
            .iter()
            .any(|nt| is_content_in(&roles, nt));
        if has_bridge && !content_next {
            extract_triples_from_window(&seq, bridges, &roles, &mut out, &mut seen, max_triples);
            if out.len() >= max_triples {
                break;
            }
        }
        for nt in next_toks {
            if out.len() >= max_triples {
                break;
            }
            if !crate::graph::ends_sentence(&nt) {
                continue;
            }
            let mut full = seq.clone();
            full.push(nt);
            extract_triples_from_window(&full, bridges, &roles, &mut out, &mut seen, max_triples);
        }
    }
    out
}

/// Extract `subject <bridge> object` triples from one token window.
fn extract_triples_from_window(
    seq: &[String],
    bridges: &BridgeTable,
    roles: &crate::roles::TokenRoles,
    out: &mut Vec<Triple>,
    seen: &mut std::collections::HashSet<(String, String, String)>,
    max_triples: usize,
) {
    for i in 0..seq.len() {
        if out.len() >= max_triples {
            return;
        }
        let tok = &seq[i];
        if !bridges.is_bridge(tok) {
            continue;
        }
        // Subject: nearest preceding content word (not glue/operator).
        let Some(subject) = seq[..i]
            .iter()
            .rev()
            .find(|t| is_content_in(roles, t))
            .cloned()
        else {
            continue;
        };
        // Object: last following content word (before any terminator or end).
        let Some(object) = seq[i + 1..]
            .iter()
            .filter(|t| is_content_in(roles, t))
            .last()
            .cloned()
        else {
            continue;
        };
        if subject.eq_ignore_ascii_case(&object) {
            continue;
        }
        let key = (subject.clone(), tok.clone(), object.clone());
        if !seen.insert(key) {
            continue;
        }
        out.push(Triple {
            subject,
            relation: tok.clone(),
            object,
            schema: infer_schema(tok),
        });
    }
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
    /// Derived by transferring a **meta-transformation** vector across the
    /// super-node hierarchy (category / domain level).
    InferredMetaAnalogy,
}

/// A generalized **meta-transformation vector** extracted across super-node
/// levels: `T = vec(source super-node) XOR vec(target super-node)`.
///
/// Unlike a token-level transformation (`Alice -> car`), a meta-transformation
/// captures a relation between *abstract categories or domains* (e.g. a
/// relation-role subject category -> its object category, or a category -> its
/// parent domain). Because the operands are 8192-bit bundle centroids, the
/// vector is a coarse, reusable mapping that transfers across sibling
/// categories. Pure XOR, no floats.
#[derive(Clone, Debug)]
pub struct MetaTransformation<const WORDS: usize> {
    /// Label of the source super-node (e.g. `rel-subj[owns]`, a domain label).
    pub source: String,
    /// Label of the target super-node.
    pub target: String,
    /// Depth of the source super-node (2 = category, 3 = domain, ...).
    pub source_depth: u8,
    /// Depth of the target super-node.
    pub target_depth: u8,
    /// `vec(source) XOR vec(target)`.
    pub vector: HyperVector<WORDS>,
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
/// relation pairs, plus generalized meta-transformations extracted across
/// super-node categories/domains. Queried by exact POPCNT Hamming distance.
pub struct AnalogyIndex<const WORDS: usize> {
    /// (source A, target B, T = vec(A) XOR vec(B))
    transforms: Vec<(String, String, HyperVector<WORDS>)>,
    /// Generalized meta-transformations across category/domain super-nodes.
    meta: Vec<MetaTransformation<WORDS>>,
    max_entries: usize,
}

impl<const WORDS: usize> AnalogyIndex<WORDS> {
    pub fn new(max_entries: usize) -> Self {
        Self {
            transforms: Vec::new(),
            meta: Vec::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Number of generalized meta-transformation vectors.
    pub fn meta_len(&self) -> usize {
        self.meta.len()
    }

    /// The generalized meta-transformations extracted across super-nodes.
    pub fn meta_transformations(&self) -> &[MetaTransformation<WORDS>] {
        &self.meta
    }

    /// Extract generalized **meta-transformation vectors** across the graph's
    /// super-node hierarchy (categories at depth 2, domains at depth 3, ...).
    ///
    /// Two families of topology-derived meta-transformations are recorded:
    ///
    ///  * **ascension** `child -> parent`: for every super-node with depth >= 3,
    ///    each depth-2 child it clusters yields `vec(child) XOR vec(parent)`.
    ///    This is the reusable "instance category -> its domain" lift.
    ///  * **relation-role transfer** `rel-subj[R] -> rel-obj[R]`: for every
    ///    topology-discovered relation `R` that produced both a subject and an
    ///    object super-node, `vec(rel-subj[R]) XOR vec(rel-obj[R])` captures
    ///    "subject category -> object category" for that relation.
    ///
    /// Super-node membership edges are `LongRange` `parent -> child` (and the
    /// reverse), so children are read from outgoing `LongRange` edges. Purely
    /// integer/bitwise; capped at `max_entries`. Returns the number added.
    pub fn extract_meta_transformations(
        &mut self,
        graph: &SparseGraph<WORDS>,
        max_entries: usize,
    ) -> usize {
        let max = max_entries.max(1);
        // Index super-nodes by label for O(1) relation-role lookups.
        let mut by_label: std::collections::HashMap<String, NodeId> =
            std::collections::HashMap::new();
        let mut supernodes: Vec<(NodeId, u8, String)> = Vec::new();
        for n in graph.nodes.iter() {
            if n.depth >= 2 {
                if let Some(l) = n.label.as_deref() {
                    by_label.insert(l.to_string(), n.id);
                    supernodes.push((n.id, n.depth, l.to_string()));
                }
            }
        }
        supernodes.sort_by_key(|(id, _, _)| *id);
        let mut added = 0usize;
        let mut push = |source: &str, target: &str, sd: u8, td: u8, v: HyperVector<WORDS>| -> bool {
            if source == target || self.meta.len() >= max {
                return false;
            }
            if self
                .meta
                .iter()
                .any(|m| m.source == source && m.target == target)
            {
                return false;
            }
            self.meta.push(MetaTransformation {
                source: source.to_string(),
                target: target.to_string(),
                source_depth: sd,
                target_depth: td,
                vector: v,
            });
            true
        };
        // 1. Ascension: child (depth 2) -> parent (depth >= 3).
        for (pid, pdepth, plabel) in &supernodes {
            if *pdepth < 3 {
                continue;
            }
            let Some(parent) = graph.nodes.get(pid) else { continue };
            for nb in graph.outgoing(*pid, false) {
                let Some(child) = graph.nodes.get(&nb.node) else { continue };
                if child.depth != 2 {
                    continue;
                }
                let Some(clabel) = child.label.as_deref() else { continue };
                let v = child.vector.xor(&parent.vector);
                if push(clabel, plabel, child.depth, *pdepth, v) {
                    added += 1;
                }
            }
        }
        // 2. Relation-role transfer: rel-subj[R] -> rel-obj[R].
        for (_, _, label) in &supernodes {
            let Some(rel) = label
                .strip_prefix("rel-subj[")
                .and_then(|r| r.strip_suffix(']'))
            else {
                continue;
            };
            let obj_label = format!("rel-obj[{rel}]");
            let (Some(&sid), Some(&oid)) = (
                by_label.get(label.as_str()),
                by_label.get(obj_label.as_str()),
            ) else {
                continue;
            };
            let (Some(sn), Some(on)) = (graph.nodes.get(&sid), graph.nodes.get(&oid)) else {
                continue;
            };
            let v = sn.vector.xor(&on.vector);
            if push(label, &obj_label, sn.depth, on.depth, v) {
                added += 1;
            }
        }
        added
    }

    /// Predict the *abstract* target super-node for a query super-node by
    /// transferring a stored meta-transformation (meta-analogy).
    ///
    /// `source_label` must name an existing super-node in `graph`. Every stored
    /// meta-transformation whose source super-node is significantly similar to
    /// the query is applied (`probe = vec(query) XOR T`) and snapped to the
    /// nearest **super-node** (depth >= 2) by exact Hamming distance. The
    /// transfer with the sharpest (lowest-distance) significant answer wins,
    /// with ties broken by source proximity then label so the choice is
    /// reproducible. Echoes of the query or the basis source are rejected.
    ///
    /// The result is a generalized category/domain-level guess, never a
    /// token-level fact, and is tagged [`AnalogyProvenance::InferredMetaAnalogy`].
    /// Returns `None` when no super-nodes, no meta-transformations, or no
    /// significant transfer exist.
    pub fn predict_meta(
        &self,
        graph: &SparseGraph<WORDS>,
        source_label: &str,
    ) -> Option<IndexedAnalogy<WORDS>> {
        if self.meta.is_empty() {
            return None;
        }
        // Locate the query super-node's vector.
        let query_vec = graph
            .nodes
            .iter()
            .find(|n| n.depth >= 2 && n.label.as_deref() == Some(source_label))
            .map(|n| n.vector.clone())?;
        // Evaluate every stored meta-transformation and keep the sharpest
        // significant transfer (lowest answer distance, then closest source,
        // then label order for determinism).
        let mut best: Option<(u32, u32, String, usize, HyperVector<WORDS>)> = None;
        for (i, m) in self.meta.iter().enumerate() {
            let Some(src_vec) = graph
                .nodes
                .iter()
                .find(|n| n.depth >= 2 && n.label.as_deref() == Some(m.source.as_str()))
                .map(|n| n.vector.clone())
            else {
                continue;
            };
            let src_dist = query_vec.hamming_distance(&src_vec);
            if !analogy_is_significant::<WORDS>(src_dist) {
                continue;
            }
            let probe = query_vec.xor(&m.vector);
            // Snap to the nearest super-node (depth >= 2), tie-broken by label.
            let mut snap: Option<(u32, String)> = None;
            for n in graph.nodes.iter() {
                if n.depth < 2 {
                    continue;
                }
                let Some(label) = n.label.as_deref() else { continue };
                let d = probe.hamming_distance(&n.vector);
                let better = match &snap {
                    None => true,
                    Some((bd, blabel)) => d < *bd || (d == *bd && label < blabel.as_str()),
                };
                if better {
                    snap = Some((d, label.to_string()));
                }
            }
            let Some((ans_dist, ans_label)) = snap else { continue };
            if !analogy_is_significant::<WORDS>(ans_dist) {
                continue;
            }
            // Reject echoing the query or the basis source back as the answer.
            if ans_label == source_label || ans_label == m.source {
                continue;
            }
            let better = match &best {
                None => true,
                Some((bd, bs, bl, _, _)) => {
                    ans_dist < *bd
                        || (ans_dist == *bd && src_dist < *bs)
                        || (ans_dist == *bd && src_dist == *bs && ans_label < *bl)
                }
            };
            if better {
                best = Some((ans_dist, src_dist, ans_label, i, probe));
            }
        }
        let (ans_dist, _, ans_label, idx, probe) = best?;
        let basis = &self.meta[idx];
        Some(IndexedAnalogy {
            answer: ans_label,
            distance: ans_dist,
            confidence_permille: confidence_permille::<WORDS>(ans_dist),
            provenance: AnalogyProvenance::InferredMetaAnalogy,
            basis: (basis.source.clone(), basis.target.clone()),
            probe,
        })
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
    /// `S -> O` (the subject and object are related by R). Generalized
    /// meta-transformations across any super-node hierarchy are also extracted.
    pub fn from_graph(graph: &SparseGraph<WORDS>, max_triples: usize) -> Self {
        let triples = extract_triples(graph, max_triples);
        let mut idx = Self::from_triples(&triples, max_triples);
        idx.extract_meta_transformations(graph, max_triples);
        idx
    }

    /// Build the index from already-extracted triples, so a caller that has
    /// scanned the graph once (telemetry counters) does not scan it again.
    pub fn from_triples(triples: &[Triple], max_triples: usize) -> Self {
        let mut idx = Self::new(max_triples);
        for t in triples.iter().take(max_triples) {
            idx.insert(&t.subject, &t.object);
        }
        idx
    }

    /// True when some stored transformation's source is a significant subword
    /// match for `a` (the same basis test `predict` applies before it will
    /// transfer). Cheap: scans the in-memory transform list and never walks
    /// the graph, so callers can use it as a grounding predicate.
    pub fn has_source_match(&self, a: &str) -> bool {
        if self.transforms.is_empty() {
            return false;
        }
        let va = crate::subword::subword_vector::<WORDS>(a);
        self.transforms.iter().any(|(src, _, _)| {
            analogy_is_significant::<WORDS>(
                va.hamming_distance(&crate::subword::subword_vector::<WORDS>(src)),
            )
        })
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
    fn topology_discovers_relations_without_a_verb_list() {
        // "owns" is never named in a dictionary: the relation is discovered
        // because the same token bridges two distinct (subject, object) pairs.
        let g = SparseGraph::<32>::new(16);
        crate::ingest::ingest_text(
            &g,
            "Alice owns a red car. Bob owns a blue bike.",
            &crate::ingest::IngestConfig::default(),
        );
        let bridges = discover_relational_bridges(&g);
        assert!(bridges.is_bridge("owns"), "owns should be a relational bridge: {:?}", bridges.bridges);
        assert!(!bridges.is_bridge("car"), "car must not be a relation");
        assert!(!bridges.is_bridge("red"), "red must not be a relation");
    }

    #[test]
    fn topology_discovers_relations_in_a_non_english_corpus() {
        // Same structural pattern, tokens that are not English verbs. No
        // lexical list can cover this, but topology can.
        let g = SparseGraph::<32>::new(17);
        crate::ingest::ingest_text(
            &g,
            "Ali sahiplenir kirmizi araba. Veli sahiplenir mavi bisiklet.",
            &crate::ingest::IngestConfig::default(),
        );
        let bridges = discover_relational_bridges(&g);
        assert!(
            bridges.is_bridge("sahiplenir"),
            "structural relation should be discovered: {:?}",
            bridges.bridges
        );
        let triples = extract_triples(&g, 64);
        assert!(
            triples.iter().any(|t| t.subject == "Ali" && t.object == "araba"),
            "expected (Ali, sahiplenir, araba), got {triples:?}"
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

//! Subword composition, coreference and condition scope (Milestone 9).
//!
//! Everything here is bitwise/integer only:
//!
//!  * **Subword blending**: an alphabetic token's hypervector is the weighted
//!    bundle of its full-token hash and the hashes of its character 3-grams
//!    (padded with `^`/`$` boundaries). Morphologically related tokens ("walk",
//!    "walks", "walking") therefore land closer in Hamming space than unrelated
//!    tokens, while the full-token hash keeps exact identity exact.
//!  * **Distributional blending**: `blend_with_neighbours` folds a token's
//!    strongest co-occurring neighbours into its vector (used to make rare
//!    tokens inherit the context of the words they keep company with).
//!  * **Emergent anaphora nodes**: no pronoun word list. A token becomes an
//!    Anaphora Node from its occurrence profile (short operator-like token that
//!    fills subject/object argument slots and follows an active content entity
//!    across adjacent clauses), and its antecedent class (proper / common /
//!    plural) is learned distributionally from the entities it follows.
//!  * **Coreference register**: a 3-slot sentence-local register that maps an
//!    emergent anaphor to the most recent compatible entity token.
//!  * **Condition scopes**: `If` / `When` / `Unless` sentences get a scope
//!    vector keyed by the condition text, so conditional knowledge lives in
//!    its own subgraph and never leaks into unconditional recall.

use crate::hypervector::HyperVector;
use crate::tokenizer::{TokenKind, Tokenizer};
use dashmap::DashMap;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Character n-gram size for subword blending.
pub const NGRAM_SIZE: usize = 3;
/// Weight of the full-token hash inside the blend (n-grams get weight 1).
pub const FULL_TOKEN_WEIGHT: u32 = 3;

/// Cap on cached token vectors per bit width. Bounded so a web crawl cannot
/// grow the cache without limit; once full, new tokens are simply recomputed.
const SUBWORD_CACHE_MAX: usize = 65_536;

/// Per-width memo table: `words -> (token -> vector words)`. Storing the raw
/// `[u64; WORDS]` as a shared `Arc<Vec<u64>>` lets any `WORDS` instantiation
/// reuse one global cache without a per-monomorphization static. The cache is
/// keyed by `(words, token)`; `subword_vector` is pure, so memoizing is safe.
static SUBWORD_CACHE: OnceLock<DashMap<usize, DashMap<String, Arc<Vec<u64>>>>> = OnceLock::new();

fn subword_cache() -> &'static DashMap<usize, DashMap<String, Arc<Vec<u64>>>> {
    SUBWORD_CACHE.get_or_init(DashMap::new)
}

fn cache_lookup<const WORDS: usize>(token: &str) -> Option<HyperVector<WORDS>> {
    let outer = subword_cache();
    let inner = outer.get(&WORDS)?;
    let entry = inner.get(token)?;
    if entry.len() != WORDS {
        return None;
    }
    let mut words = [0u64; WORDS];
    words.copy_from_slice(entry.as_slice());
    Some(HyperVector { words })
}

fn cache_insert<const WORDS: usize>(token: &str, v: &HyperVector<WORDS>) {
    let outer = subword_cache();
    let inner = outer.entry(WORDS).or_default();
    if inner.len() >= SUBWORD_CACHE_MAX && !inner.contains_key(token) {
        return;
    }
    inner.insert(token.to_string(), Arc::new(v.words.to_vec()));
}

/// Approximate bytes held by the memoized subword vectors (all widths): token
/// string + `Arc<Vec<u64>>` + hash-entry overhead. Part of the process's real
/// memory footprint, so the memory estimate includes it.
pub fn cache_bytes() -> u64 {
    let outer = subword_cache();
    let mut bytes = 0u64;
    for entry in outer.iter() {
        let inner = entry.value();
        bytes += inner.capacity() as u64 * 48;
        for e in inner.iter() {
            bytes += e.key().len() as u64 + 16 + e.value().len() as u64 * 8 + 32;
        }
    }
    bytes
}

/// Approximate bytes per token node: the token string heap plus fixed overhead.
pub fn token_string_bytes(token: &str) -> u64 {
    token.len() as u64 + 24
}

/// Approximate bytes per node label string.
pub fn label_string_bytes(label: &str) -> u64 {
    label.len() as u64 + 24
}

/// Character n-grams of `token`, padded with `^`/`$` boundaries.
/// Non-alphabetic tokens and tokens shorter than `NGRAM_SIZE` yield no n-grams.
pub fn char_ngrams(token: &str) -> Vec<String> {
    if !token.chars().all(|c| c.is_ascii_alphabetic()) || token.len() < NGRAM_SIZE {
        return Vec::new();
    }
    let lower = token.to_ascii_lowercase();
    let padded = format!("^{lower}$");
    let bytes = padded.as_bytes();
    let mut out = Vec::new();
    if bytes.len() < NGRAM_SIZE {
        return out;
    }
    for w in bytes.windows(NGRAM_SIZE) {
        out.push(format!("ng:{}", String::from_utf8_lossy(w)));
    }
    out
}

/// Case-variant lookup candidates for a token, most specific first: as written,
/// ASCII-lowercased, Capitalised, ASCII-uppercased. Used by the OOV resolver to
/// find an existing vocabulary node of a different capitalisation.
pub fn case_variants(token: &str) -> Vec<String> {
    let mut out = vec![token.to_string()];
    if !token.chars().any(|c| c.is_alphabetic()) {
        return out;
    }
    let lower = token.to_ascii_lowercase();
    let cap = {
        let mut chars = lower.chars();
        match chars.next() {
            Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
            None => lower.clone(),
        }
    };
    let upper = token.to_ascii_uppercase();
    for v in [lower, cap, upper] {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Subword-blended token vector: the weighted bundle of the full-token hash
/// (weight `FULL_TOKEN_WEIGHT`) and each character n-gram hash (weight 1).
///
/// Tokens with no n-grams (punctuation, numbers, very short words) keep the
/// plain `Tokenizer::encode` hash, so their exact vectors are unchanged.
pub fn subword_vector<const WORDS: usize>(token: &str) -> HyperVector<WORDS> {
    if let Some(hit) = cache_lookup::<WORDS>(token) {
        return hit;
    }
    let ngrams = char_ngrams(token);
    let v = if ngrams.is_empty() {
        Tokenizer::encode::<WORDS>(token)
    } else {
        let mut parts: Vec<(HyperVector<WORDS>, u32)> =
            vec![(Tokenizer::encode::<WORDS>(token), FULL_TOKEN_WEIGHT)];
        for ng in ngrams {
            parts.push((Tokenizer::encode::<WORDS>(&ng), 1));
        }
        HyperVector::bundle_weighted(&parts)
    };
    cache_insert::<WORDS>(token, &v);
    v
}

/// Fold a token's strongest distributional neighbours into its vector.
///
/// `neighbours` are `(vector, weight)` pairs of the tokens that co-occur with
/// this token most strongly. The base vector keeps weight 2; each neighbour is
/// weighted by its integer co-occurrence weight (clamped to 1..=4 so one very
/// frequent neighbour cannot swamp the base). Deterministic and integer-only.
pub fn blend_with_neighbours<const WORDS: usize>(
    base: &HyperVector<WORDS>,
    neighbours: &[(&HyperVector<WORDS>, u32)],
) -> HyperVector<WORDS> {
    if neighbours.is_empty() {
        return base.clone();
    }
    let mut parts: Vec<(HyperVector<WORDS>, u32)> = vec![(base.clone(), 2)];
    for (vec, weight) in neighbours {
        parts.push(((*vec).clone(), (*weight).clamp(1, 4)));
    }
    HyperVector::bundle_weighted(&parts)
}

/// Similarity in permille between the subword signatures of two tokens
/// (1000 = identical). Used to score a misspelled or unseen query token
/// against the vocabulary without any float math.
pub fn subword_similarity_permille<const WORDS: usize>(a: &str, b: &str) -> u32 {
    let va = subword_vector::<WORDS>(a);
    let vb = subword_vector::<WORDS>(b);
    va.similarity_permille(&vb)
}

/// Neighbouring tokens of a query token by subword signature: the `k` closest
/// vocabulary tokens (by exact POPCNT distance on the blended vectors) that
/// are not the query itself.
pub fn nearest_by_subword<const WORDS: usize>(
    graph: &crate::graph::SparseGraph<WORDS>,
    query: &str,
    k: usize,
) -> Vec<(String, u32)> {
    let probe = subword_vector::<WORDS>(query);
    let mut scored: Vec<(String, u32)> = graph
        .token_map
        .iter()
        .filter_map(|e| {
            let tok = e.key().clone();
            if tok == query {
                return None;
            }
            let n = graph.nodes.get(e.value())?;
            Some((tok, probe.hamming_distance(&n.vector)))
        })
        .collect();
    scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
    scored.truncate(k);
    scored
}

// ---------------------------------------------------------------------------
// Emergent anaphora nodes and the coreference register
// ---------------------------------------------------------------------------

/// Maximum character length of an emergent Anaphora Node. Anaphors are short
/// operator-like tokens, never long content words.
pub const ANAPHORA_MAX_LEN: usize = 4;
/// Minimum occurrences before a token can be judged anaphoric.
pub const ANAPHORA_MIN_OCCURRENCES: u32 = 2;
/// Minimum permille of occurrences that must fill a subject/object slot.
pub const ANAPHORA_MIN_SLOT_PERMILLE: u32 = 400;
/// Minimum permille of occurrences that must directly follow an active content
/// entity (across adjacent clauses).
pub const ANAPHORA_MIN_FOLLOW_PERMILLE: u32 = 400;
/// Maximum permille of occurrences that may immediately follow a determiner
/// (a determiner-led token is the noun head, not an anaphor).
pub const ANAPHORA_MAX_DET_HEAD_PERMILLE: u32 = 500;

// ---------------------------------------------------------------------------
// Anaphor vs. declaration-keyword separation (successor role consistency)
// ---------------------------------------------------------------------------

/// Minimum permille of occurrences that must introduce a *new binding* before a
/// token is rejected as a structural keyword (a declaration operator like
/// `let`). A binding-introduction occurrence is one where the token is followed
/// by a newly-introduced identifier (first time it appears in the stream) AND a
/// non-alphabetic Glue/Operator that binds it (an assignment or type operator).
/// A true anaphor/variable is referenced inside operand/subject/object slots and
/// never consistently introduces a binding.
pub const ANAPHORA_MAX_BINDING_INTRO_PERMILLE: u32 = 400;
/// Minimum permille of occurrences that must open a sentence/clause (occur at
/// stream start or directly after a sentence terminator) before a token is
/// rejected as a structural clause operator (e.g. `if`). Clause openers head
/// conditional/declarative structure rather than slot-filling references.
pub const ANAPHORA_MAX_CLAUSE_OPENER_PERMILLE: u32 = 800;

// ---------------------------------------------------------------------------
// Relaxed length for proven operator-like anaphors
// ---------------------------------------------------------------------------

/// Relaxed maximum character length for tokens that already pass **strict
/// high-frequency / low-specificity operator statistics**: a token that is
/// emergent Glue/Operator (topology-derived, no word list) and whose branching
/// specificity is very low (many distinct successors) may be longer than
/// [`ANAPHORA_MAX_LEN`], so multi-character anaphors in other languages or
/// longer variable names can still emerge.
pub const ANAPHORA_RELAXED_MAX_LEN: usize = 16;
/// Maximum specificity permille for the relaxed length to apply. Specificity is
/// `1000 / distinct_successors`, so <= 333 means at least 3 distinct
/// continuations - an operator-like branching width.
pub const ANAPHORA_RELAXED_MAX_SPECIFICITY_PERMILLE: u32 = 333;
/// Minimum occurrences for the relaxed length to apply (high frequency).
pub const ANAPHORA_RELAXED_MIN_OCCURRENCES: u32 = 3;

/// Structural shape class of an entity mention, inferred without a lexicon:
/// capitalisation (proper noun) and plural morphology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntecedentKind {
    /// Capitalised singular ("Alice").
    Proper,
    /// Lower-case singular ("car").
    Common,
    /// Plural ("bikes", "dogs").
    Plural,
}

/// Classify a mention by its surface shape (no word list).
pub fn mention_kind(token: &str) -> AntecedentKind {
    let capitalised = token
        .chars()
        .next()
        .map(|c| c.is_uppercase())
        .unwrap_or(false);
    let plural = token.ends_with('s') && !token.ends_with("ss");
    if plural {
        AntecedentKind::Plural
    } else if capitalised {
        AntecedentKind::Proper
    } else {
        AntecedentKind::Common
    }
}

/// Distributional profile of one token's occurrences, accumulated by the graph
/// coref pass. Purely integer counts; the `is_anaphora` test derives permille
/// rates on demand. This is the emergent replacement for a pronoun word list:
/// a token becomes an Anaphora Node from its **occupancy profile** - it fills
/// subject/object argument slots and follows an active content entity across
/// adjacent clauses - never from its spelling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnaphoraProfile {
    /// Total occurrences.
    pub occurrences: u32,
    /// Occurrences filling a subject/object argument slot.
    pub slot_occupancies: u32,
    /// Occurrences directly following an active content entity.
    pub entity_follows: u32,
    /// Occurrences immediately preceded by a determiner (noun-head cue).
    pub determiner_heads: u32,
    /// Occurrences capitalised in a non-sentence-initial position. A token used
    /// this way is a proper-noun name, not an anaphor (sentence-initial capitals
    /// do not count, so a pronoun that opens sentences is not mistaken for one).
    pub proper_mentions: u32,
    /// Occurrences whose preceding entity was a proper noun.
    pub follows_proper: u32,
    /// Occurrences whose preceding entity was a common singular noun.
    pub follows_common: u32,
    /// Occurrences whose preceding entity was a plural noun.
    pub follows_plural: u32,
    /// Occurrences that introduce a *new binding*: the next token is a
    /// newly-introduced identifier (first appearance in the stream) and the one
    /// after that is a non-alphabetic Glue/Operator binding it (assignment or
    /// type operator). This is the signature of a declaration keyword (`let`),
    /// not of an anaphor/variable reference.
    pub binding_intros: u32,
    /// Occurrences that open a sentence/clause: at stream start or directly
    /// after a sentence terminator. A high rate marks a clause operator (`if`).
    pub clause_openers: u32,
    /// Occurrences whose immediate successor is a topology-discovered relation
    /// bridge (a predicate). A subject anaphor is followed by its predicate; a
    /// clause operator is not.
    pub bridge_successors: u32,
    /// Set by [`detect_anaphora`] when the token passes the strict
    /// high-frequency / low-specificity operator statistics that permit a
    /// relaxed character-length cutoff (see [`ANAPHORA_RELAXED_MAX_LEN`]).
    pub operator_like: bool,
}

fn permille_of(n: u32, d: u32) -> u32 {
    if d == 0 {
        0
    } else {
        ((n as u64 * 1000) / d as u64) as u32
    }
}

impl AnaphoraProfile {
    /// Permille of occurrences filling a subject/object slot.
    pub fn slot_permille(&self) -> u32 {
        permille_of(self.slot_occupancies, self.occurrences)
    }
    /// Permille of occurrences following an active content entity.
    pub fn follow_permille(&self) -> u32 {
        permille_of(self.entity_follows, self.occurrences)
    }
    /// Permille of occurrences immediately preceded by a determiner.
    pub fn determiner_head_permille(&self) -> u32 {
        permille_of(self.determiner_heads, self.occurrences)
    }
    /// Permille of occurrences that introduce a new binding (declaration cue).
    pub fn binding_intro_permille(&self) -> u32 {
        permille_of(self.binding_intros, self.occurrences)
    }
    /// Permille of occurrences that open a sentence/clause (operator cue).
    pub fn clause_opener_permille(&self) -> u32 {
        permille_of(self.clause_openers, self.occurrences)
    }
    /// Permille of occurrences immediately followed by a relation bridge.
    pub fn bridge_successor_permille(&self) -> u32 {
        permille_of(self.bridge_successors, self.occurrences)
    }

    /// Whether this occurrence profile is an emergent Anaphora Node.
    ///
    /// Criteria (all topology-derived, no lexical list):
    ///  * repeated (>= 2 occurrences),
    ///  * high subject/object slot occupancy (>= 400 permille),
    ///  * follows an active content entity across adjacent clauses (>= 400),
    ///  * not a determiner-led noun head (< 500),
    ///  * never a proper-noun name (no non-sentence-initial capitalised use),
    ///  * **not a declaration keyword**: does not consistently introduce a new
    ///    binding (`binding_intro_permille < 400` - separates `let` from `z`),
    ///  * **not a clause operator**: does not predominantly open clauses while
    ///    never taking a predicate successor (`clause_opener_permille < 800`, or
    ///    it leads a relation bridge at least half the time - separates `if`).
    pub fn is_anaphora(&self) -> bool {
        self.occurrences >= ANAPHORA_MIN_OCCURRENCES
            && self.slot_permille() >= ANAPHORA_MIN_SLOT_PERMILLE
            && self.follow_permille() >= ANAPHORA_MIN_FOLLOW_PERMILLE
            && self.determiner_head_permille() < ANAPHORA_MAX_DET_HEAD_PERMILLE
            && self.proper_mentions == 0
            && self.binding_intro_permille() < ANAPHORA_MAX_BINDING_INTRO_PERMILLE
            && !(self.clause_opener_permille() >= ANAPHORA_MAX_CLAUSE_OPENER_PERMILLE
                && self.bridge_successor_permille() < 500)
    }

    /// The antecedent class this anaphor distributionally prefers, learned from
    /// the entities it follows. `None` when no entity-follow information exists.
    pub fn preferred_antecedent(&self) -> Option<AntecedentKind> {
        if self.follows_proper >= self.follows_common
            && self.follows_proper >= self.follows_plural
            && self.follows_proper > 0
        {
            Some(AntecedentKind::Proper)
        } else if self.follows_plural >= self.follows_common && self.follows_plural > 0 {
            Some(AntecedentKind::Plural)
        } else if self.follows_common > 0 {
            Some(AntecedentKind::Common)
        } else {
            None
        }
    }
}

/// Table of emergent anaphora profiles keyed by token string.
#[derive(Clone, Debug, Default)]
pub struct AnaphoraTable {
    profiles: HashMap<String, AnaphoraProfile>,
}

impl AnaphoraTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, token: String, profile: AnaphoraProfile) {
        self.profiles.insert(token, profile);
    }

    pub fn profile(&self, token: &str) -> Option<&AnaphoraProfile> {
        self.profiles.get(token)
    }

    pub fn profiles(&self) -> &HashMap<String, AnaphoraProfile> {
        &self.profiles
    }

    /// True when `token` is an emergent Anaphora Node: alphabetic shape plus a
    /// qualifying occurrence profile. The default length cutoff is
    /// [`ANAPHORA_MAX_LEN`]; tokens flagged `operator_like` (strict
    /// high-frequency / low-specificity operator statistics) get the relaxed
    /// [`ANAPHORA_RELAXED_MAX_LEN`].
    pub fn is_anaphora(&self, token: &str) -> bool {
        let Some(profile) = self.profiles.get(token) else {
            return false;
        };
        let len = token.chars().count();
        let max_len = if profile.operator_like {
            ANAPHORA_RELAXED_MAX_LEN
        } else {
            ANAPHORA_MAX_LEN
        };
        if len == 0 || len > max_len || !token.chars().all(|c| c.is_alphabetic()) {
            return false;
        }
        profile.is_anaphora()
    }

    /// Distributional antecedent class preferred by `token`, if learned.
    pub fn preferred_antecedent(&self, token: &str) -> Option<AntecedentKind> {
        self.profiles.get(token).and_then(|p| p.preferred_antecedent())
    }

    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}

/// Detect emergent Anaphora Nodes from the trained graph's topology.
///
/// Scans `tokens` sentence by sentence. For each token it accumulates an
/// [`AnaphoraProfile`] from structural signals only (no lexical list):
///
///  * **slot occupancy** - the token fills a `Subject` or `Object` slot of the
///    sentence's emergent [`crate::discourse::SyntaxFrame`];
///  * **entity follow** - an active content entity was seen earlier in the
///    clause/sentence (tracked across adjacent clauses);
///  * **determiner head** - the token was immediately preceded by an emergent
///    determiner (a determiner-led token is the noun head, not an anaphor).
///
/// Tokens that emerged as Glue/Operators are skipped: the anaphor class is a
/// distinct short, slot-filling, entity-following token. The result is a table
/// the coref post-pass binds into a [`CorefRegister`].
pub fn detect_anaphora<const WORDS: usize>(
    graph: &crate::graph::SparseGraph<WORDS>,
    tokens: &[String],
) -> AnaphoraTable {
    use crate::discourse::{frame_for_sentence_with_roles, SlotRole};
    let roles = graph.structural_roles();
    let bridges = crate::analogy::discover_relational_bridges(graph);
    let is_punct = |t: &str| t == "," || t == ";" || t == ":";
    let is_entity = |t: &str| {
        !roles.is_glue(t)
            && !bridges.is_bridge(t)
            && !crate::graph::ends_sentence(t)
            && !is_punct(t)
            && t.chars().any(|c| c.is_alphanumeric())
    };

    // Split the stream into sentences (terminators included).
    let mut sentences: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for tok in tokens {
        cur.push(tok.clone());
        if crate::graph::ends_sentence(tok) {
            sentences.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        sentences.push(cur);
    }

    // First-appearance index for every token: a token following `tok` is a
    // *newly introduced binding* only when this occurrence is its first in the
    // whole stream (declaration cue, e.g. `let x = ...`).
    let mut first_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, tok) in tokens.iter().enumerate() {
        first_pos.entry(tok.as_str()).or_insert(idx);
    }
    let is_alpha = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_alphabetic());
    let is_binding_op = |t: &str| {
        !is_alpha(t)
            && roles.is_glue(t)
            && !crate::graph::ends_sentence(t)
            && !is_punct(t)
    };

    let mut profiles: HashMap<String, AnaphoraProfile> = HashMap::new();
    // The most recent active content entity, carried across adjacent clauses.
    let mut active: Option<String> = None;
    // Global stream index of the current token, used for first-appearance tests.
    let mut global_idx = 0usize;
    for sentence in &sentences {
        let frame = frame_for_sentence_with_roles(sentence, None, Some(&bridges), Some(&roles));
        for (i, tok) in sentence.iter().enumerate() {
            let entry = profiles.entry(tok.clone()).or_default();
            entry.occurrences += 1;
            // A capitalised token away from sentence start is a proper noun.
            if i > 0 && tok.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                entry.proper_mentions += 1;
            }
            // Argument-slot occupancy: the token fills a Subject/Object slot, or
            // is an emergent Determiner occupying the head of an argument slot
            // (a short operator standing where a noun phrase would - the
            // anaphor signature), or directly follows an emergent Glue/Operator
            // token (e.g. a code operand after `=` / `+` / `(`). A plain
            // modifier/Adjective does not count.
            let slot_role = matches!(
                frame.roles[i],
                SlotRole::Subject | SlotRole::Object | SlotRole::Determiner
            );
            let after_glue = i > 0
                && roles.is_glue(&sentence[i - 1])
                && !is_punct(tok)
                && !crate::graph::ends_sentence(tok);
            if slot_role || after_glue {
                entry.slot_occupancies += 1;
            }
            if i > 0 && frame.roles[i - 1] == SlotRole::Determiner {
                entry.determiner_heads += 1;
            }
            // Clause-opener cue: the token starts the stream or follows a
            // sentence terminator (e.g. a conditional `if`).
            let prev_global = if global_idx > 0 {
                tokens.get(global_idx - 1).map(|s| s.as_str())
            } else {
                None
            };
            if prev_global.is_none()
                || prev_global.map(crate::graph::ends_sentence).unwrap_or(false)
            {
                entry.clause_openers += 1;
            }
            // Binding-introduction cue: next token is a newly-introduced
            // identifier bound by a following non-alphabetic operator (`let x =`).
            let next_global = global_idx + 1;
            if let (Some(s1), Some(s2)) = (tokens.get(next_global), tokens.get(next_global + 1)) {
                if is_alpha(s1)
                    && first_pos.get(s1.as_str()) == Some(&next_global)
                    && is_binding_op(s2)
                {
                    entry.binding_intros += 1;
                }
            }
            // Bridge-successor cue: the immediate successor is a relation bridge
            // (a predicate): the signature of a subject anaphor.
            if let Some(s1) = tokens.get(global_idx + 1) {
                if bridges.is_bridge(s1) {
                    entry.bridge_successors += 1;
                }
            }
            if let Some(ante) = &active {
                if ante != tok {
                    entry.entity_follows += 1;
                    match mention_kind(ante) {
                        AntecedentKind::Proper => entry.follows_proper += 1,
                        AntecedentKind::Common => entry.follows_common += 1,
                        AntecedentKind::Plural => entry.follows_plural += 1,
                    }
                }
            }
            if is_entity(tok) {
                active = Some(tok.clone());
            }
            global_idx += 1;
        }
    }

    // Strict high-frequency / low-specificity operator statistics: a token that
    // is emergent Glue/Operator, branches widely (very low specificity) and
    // recurs is permitted the relaxed length cutoff. Computed from the graph's
    // own token statistics, never from spelling.
    let stats = crate::roles::token_stats(graph);
    let operator_like: HashMap<String, bool> = profiles
        .iter()
        .filter(|(tok, p)| {
            let Some(id) = graph.token_map.get(tok.as_str()).map(|v| *v.value()) else {
                return false;
            };
            let Some(s) = stats.get(&id) else {
                return false;
            };
            roles.is_glue(tok)
                && p.occurrences >= ANAPHORA_RELAXED_MIN_OCCURRENCES
                && s.specificity_permille() <= ANAPHORA_RELAXED_MAX_SPECIFICITY_PERMILLE
        })
        .map(|(tok, _)| (tok.clone(), true))
        .collect();

    // Keep only alphabetic tokens that are not Content Anchors: an anaphor is
    // short and operator-like (often high-entropy, so it may be Glue), but a
    // tight-neighbourhood Content Anchor (e.g. a determiner that happens to open
    // sentences) is not anaphoric. Operator-like tokens get the relaxed length.
    let mut table = AnaphoraTable::new();
    for (tok, mut profile) in profiles {
        let len = tok.chars().count();
        profile.operator_like = operator_like.get(&tok).copied().unwrap_or(false);
        let max_len = if profile.operator_like {
            ANAPHORA_RELAXED_MAX_LEN
        } else {
            ANAPHORA_MAX_LEN
        };
        if len == 0 || len > max_len || !tok.chars().all(|c| c.is_alphabetic()) {
            continue;
        }
        if roles.is_content_anchor(&tok) {
            continue;
        }
        table.insert(tok, profile);
    }
    table
}

/// A 3-slot sentence-local register of the most recent entity mentions.
///
/// `remember` is called for every content token during the coref pass; `resolve`
/// returns the antecedent for an emergent anaphor. Compatibility is emergent:
/// the anaphor's learned antecedent class (proper / common / plural) must match
/// the candidate slot's mention shape. Sentence breaks call `reset`.
#[derive(Clone, Debug, Default)]
pub struct CorefRegister {
    slots: Vec<String>,
    capacity: usize,
    anaphora: AnaphoraTable,
}

impl CorefRegister {
    pub const CAPACITY: usize = 3;

    pub fn new() -> Self {
        Self {
            slots: Vec::with_capacity(Self::CAPACITY),
            capacity: Self::CAPACITY,
            anaphora: AnaphoraTable::default(),
        }
    }

    /// A register bound to an emergent anaphora table.
    pub fn with_anaphora(anaphora: AnaphoraTable) -> Self {
        Self {
            slots: Vec::with_capacity(Self::CAPACITY),
            capacity: Self::CAPACITY,
            anaphora,
        }
    }

    /// Bind an anaphora table (replaces any previous one).
    pub fn set_anaphora(&mut self, anaphora: AnaphoraTable) {
        self.anaphora = anaphora;
    }

    pub fn anaphora(&self) -> &AnaphoraTable {
        &self.anaphora
    }

    pub fn slots(&self) -> &[String] {
        &self.slots
    }

    /// Remember an entity mention (most recent last; oldest evicted past 3).
    pub fn remember(&mut self, entity: &str) {
        if entity.is_empty() || self.anaphora.is_anaphora(entity) {
            return;
        }
        if let Some(pos) = self.slots.iter().position(|e| e == entity) {
            self.slots.remove(pos);
        }
        self.slots.push(entity.to_string());
        while self.slots.len() > self.capacity {
            self.slots.remove(0);
        }
    }

    /// Resolve an emergent anaphor to the most recent compatible slot.
    ///
    /// Compatibility is distributional: if the anaphor learned an antecedent
    /// class (`preferred_antecedent`), the most recent slot of that mention
    /// shape is chosen; otherwise the most recent slot is used as a fallback.
    pub fn resolve(&self, anaphor: &str) -> Option<&str> {
        if !self.anaphora.is_anaphora(anaphor) {
            return None;
        }
        if let Some(kind) = self.anaphora.preferred_antecedent(anaphor) {
            if let Some(hit) = self.slots.iter().rev().find(|e| mention_kind(e) == kind) {
                return Some(hit.as_str());
            }
        }
        self.slots.last().map(|s| s.as_str())
    }

    /// Sentence break: clear all slots.
    pub fn reset(&mut self) {
        self.slots.clear();
    }
}

// ---------------------------------------------------------------------------
// Condition scopes (If / When / Unless)
// ---------------------------------------------------------------------------

/// The conditional connectives that open a scoped subgraph.
pub fn is_condition_opener(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "if" | "when" | "unless" | "whenever" | "provided"
    )
}

/// A condition scope: the opener word and the normalised condition text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConditionScope {
    pub opener: String,
    pub condition: String,
}

impl ConditionScope {
    /// Deterministic scope key used for the label (`cond[if:it rains]`).
    pub fn key(&self) -> String {
        format!("cond[{}:{}]", self.opener.to_ascii_lowercase(), self.condition)
    }

    /// Scope vector: a hash of the key, used to bind tokens into this scope.
    pub fn vector<const WORDS: usize>(&self) -> HyperVector<WORDS> {
        Tokenizer::encode::<WORDS>(&self.key())
    }
}

/// Whether `tok` is a plausible entity mention from its shape alone: long
/// enough to be a noun (>= 3 characters, so short anaphors are excluded), not
/// a marker, and not a sentence terminator. This is the **graph-free**
/// structural check - it consults no lexical list. Graph-aware callers use
/// [`is_content_token_roles`], which additionally rejects tokens that emerged
/// as high-entropy Glue/Operator nodes.
pub fn is_content_token(tok: &str) -> bool {
    if tok.len() < 3 || tok.starts_with('#') || crate::graph::ends_sentence(tok) {
        return false;
    }
    Tokenizer::tokenize(tok)
        .into_iter()
        .any(|t| matches!(t.kind, TokenKind::Word | TokenKind::Number))
}

/// Role-aware content-token test: structural shape **and** the token is not an
/// emergent Glue/Operator node. This replaces the former hardcoded function-word
/// stop list with the graph's own topology (zero surface heuristics).
pub fn is_content_token_roles(tok: &str, roles: &crate::roles::TokenRoles) -> bool {
    is_content_token(tok) && !roles.is_glue(tok)
}

/// If `segment` (a sentence's tokens) opens with a condition connective,
/// return its scope: the opener plus the condition text up to the first comma
/// or the sentence end. Partial prompts that include the comma already yield
/// the same key, so a query can look the scoped subgraph up.
pub fn sentence_condition_scope(segment: &[String]) -> Option<ConditionScope> {
    let opener = segment.first()?;
    if !is_condition_opener(opener) {
        return None;
    }
    let mut cond_tokens: Vec<String> = Vec::new();
    for tok in &segment[1..] {
        if tok == "," || crate::graph::ends_sentence(tok) {
            break;
        }
        cond_tokens.push(tok.clone());
    }
    if cond_tokens.is_empty() {
        return None;
    }
    let condition = cond_tokens.join(" ").to_ascii_lowercase();
    Some(ConditionScope {
        opener: opener.to_ascii_lowercase(),
        condition,
    })
}

/// The trailing sentence of `tokens` (after the last sentence break), used by
/// the reasoner to decide whether a prompt is inside a condition scope.
pub fn trailing_sentence(tokens: &[String]) -> &[String] {
    let start = tokens
        .iter()
        .rposition(|t| crate::graph::ends_sentence(t))
        .map(|i| i + 1)
        .unwrap_or(0);
    &tokens[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_ngrams_pad_and_lowercase() {
        let g = char_ngrams("Walk");
        assert_eq!(g, vec!["ng:^wa", "ng:wal", "ng:alk", "ng:lk$"]);
        assert!(char_ngrams("a").is_empty());
        assert!(char_ngrams("42").is_empty());
        assert!(char_ngrams("x-y").is_empty());
    }

    #[test]
    fn morphological_relatives_are_closer_than_unrelated_words() {
        let walk = subword_vector::<128>("walk");
        let walks = subword_vector::<128>("walks");
        let walking = subword_vector::<128>("walking");
        let purple = subword_vector::<128>("purple");
        let d_related = walk.hamming_distance(&walks).min(walk.hamming_distance(&walking));
        let d_unrelated = walk.hamming_distance(&purple);
        assert!(
            d_related < d_unrelated,
            "related {d_related} should be closer than unrelated {d_unrelated}"
        );
    }

    #[test]
    fn exact_token_hash_still_wins_inside_the_blend() {
        // The full-token hash has weight 3, so identical tokens stay exact and
        // different tokens remain far apart.
        let a = subword_vector::<128>("Alice");
        let b = subword_vector::<128>("Alice");
        let c = subword_vector::<128>("Bob");
        assert_eq!(a.hamming_distance(&b), 0);
        assert!(a.hamming_distance(&c) > 1000);
    }

    /// Build an anaphora table entry that qualifies as an Anaphora Node and
    /// prefers the given antecedent class.
    fn anaphora_entry(prefers: AntecedentKind) -> AnaphoraProfile {
        let mut p = AnaphoraProfile {
            occurrences: 4,
            slot_occupancies: 4,
            entity_follows: 4,
            ..Default::default()
        };
        match prefers {
            AntecedentKind::Proper => p.follows_proper = 3,
            AntecedentKind::Common => p.follows_common = 3,
            AntecedentKind::Plural => p.follows_plural = 3,
        }
        p
    }

    #[test]
    fn emergent_anaphora_profile_qualifies_and_prefers_antecedent() {
        let proper = anaphora_entry(AntecedentKind::Proper);
        assert!(proper.is_anaphora());
        assert_eq!(proper.preferred_antecedent(), Some(AntecedentKind::Proper));

        // A determiner-led noun head is not an anaphor.
        let mut det = anaphora_entry(AntecedentKind::Common);
        det.determiner_heads = 4;
        assert!(!det.is_anaphora());

        // A proper name (non-initial capital) is not an anaphor.
        let mut name = anaphora_entry(AntecedentKind::Proper);
        name.proper_mentions = 1;
        assert!(!name.is_anaphora());

        // A single occurrence cannot be judged anaphoric.
        let mut once = anaphora_entry(AntecedentKind::Proper);
        once.occurrences = 1;
        assert!(!once.is_anaphora());
    }

    #[test]
    fn coref_register_resolves_emergent_anaphors_and_resets() {
        let mut table = AnaphoraTable::new();
        table.insert("she".into(), anaphora_entry(AntecedentKind::Proper));
        table.insert("it".into(), anaphora_entry(AntecedentKind::Common));
        table.insert("they".into(), anaphora_entry(AntecedentKind::Plural));
        let mut reg = CorefRegister::with_anaphora(table);
        reg.remember("Alice");
        reg.remember("car");
        assert_eq!(reg.resolve("she"), Some("Alice"));
        assert_eq!(reg.resolve("it"), Some("car"));
        reg.remember("bikes");
        assert_eq!(reg.resolve("they"), Some("bikes"));
        // A token that is not an emergent anaphor never resolves.
        assert_eq!(reg.resolve("car"), None);
        reg.reset();
        assert_eq!(reg.resolve("she"), None);
    }

    #[test]
    fn condition_scopes_key_on_opener_and_text() {
        let s = ConditionScope { opener: "If".into(), condition: "it rains".into() };
        assert_eq!(s.key(), "cond[if:it rains]");
        assert!(is_condition_opener("When"));
        assert!(!is_condition_opener("the"));
    }
}


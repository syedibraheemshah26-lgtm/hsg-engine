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
//!  * **Coreference register**: a 3-slot sentence-local register that maps a
//!    pronoun (`he`, `she`, `it`, `they`, `him`, `her`, `them`, `its`, ...) to
//!    the most recent compatible entity token.
//!  * **Condition scopes**: `If` / `When` / `Unless` sentences get a scope
//!    vector keyed by the condition text, so conditional knowledge lives in
//!    its own subgraph and never leaks into unconditional recall.

use crate::hypervector::HyperVector;
use crate::tokenizer::{TokenKind, Tokenizer};
use dashmap::DashMap;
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
// Coreference register (3 slots)
// ---------------------------------------------------------------------------

/// Pronouns that refer back to a previously mentioned entity.
pub fn is_pronoun(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "he" | "she" | "it" | "they" | "him" | "her" | "them" | "his" | "its" | "their"
    )
}

/// Whether a pronoun can refer to an entity token.
fn pronoun_matches(pronoun: &str, entity: &str) -> bool {
    // Without a gender/animacy lexicon, the register uses two cheap surface
    // cues: capitalisation (a proper noun is a person) and plurality (an
    // entity ending in 's' is a plural). The categories are disjoint enough
    // that a sentence's person and object pronouns pick different slots.
    let lower = pronoun.to_ascii_lowercase();
    let capitalized = entity
        .chars()
        .next()
        .map(|c| c.is_ascii_uppercase())
        .unwrap_or(false);
    let plural_entity = entity.ends_with('s') && !entity.ends_with("ss");
    if matches!(lower.as_str(), "it" | "its") {
        return !capitalized && !plural_entity;
    }
    if matches!(lower.as_str(), "they" | "them" | "their") {
        return plural_entity;
    }
    // Personal singular pronouns (he/she/him/her/his) -> proper nouns.
    capitalized && !plural_entity
}

/// A 3-slot sentence-local register of the most recent entity mentions.
///
/// `remember` is called for every content token during training; `resolve`
/// returns the antecedent for a pronoun. Sentence breaks call `reset`, so a
/// pronoun never resolves across a sentence boundary.
#[derive(Clone, Debug, Default)]
pub struct CorefRegister {
    slots: Vec<String>,
    capacity: usize,
}

impl CorefRegister {
    pub const CAPACITY: usize = 3;

    pub fn new() -> Self {
        Self {
            slots: Vec::with_capacity(Self::CAPACITY),
            capacity: Self::CAPACITY,
        }
    }

    pub fn slots(&self) -> &[String] {
        &self.slots
    }

    /// Remember an entity mention (most recent last; oldest evicted past 3).
    pub fn remember(&mut self, entity: &str) {
        if entity.is_empty() || is_pronoun(entity) {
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

    /// Resolve a pronoun to the most recent compatible slot (None if none).
    pub fn resolve(&self, pronoun: &str) -> Option<&str> {
        if !is_pronoun(pronoun) {
            return None;
        }
        self.slots
            .iter()
            .rev()
            .find(|e| pronoun_matches(pronoun, e))
            .map(|s| s.as_str())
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

/// Whether `tok` is a plausible entity mention (a content word long enough to
/// be a noun, not a pronoun, not a common function word).
pub fn is_content_token(tok: &str) -> bool {
    if tok.len() < 3 || is_pronoun(tok) || tok.starts_with('#') {
        return false;
    }
    let is_word = Tokenizer::tokenize(tok)
        .into_iter()
        .any(|t| matches!(t.kind, TokenKind::Word | TokenKind::Number));
    if !is_word {
        return false;
    }
    !matches!(
        tok.to_ascii_lowercase().as_str(),
        "the" | "and" | "for" | "are" | "was" | "were" | "has" | "have" | "had" | "but" | "not"
            | "with" | "from" | "this" | "that" | "these" | "those" | "they" | "them" | "their"
            | "she" | "her" | "him" | "his" | "its" | "you" | "your" | "our" | "can" | "will"
            | "would" | "could" | "should" | "may" | "might" | "must" | "into" | "over" | "under"
            | "about" | "then" | "than" | "when" | "where" | "what" | "which" | "who" | "whom"
            | "why" | "how" | "all" | "any" | "some" | "each" | "every" | "both" | "more"
            | "most" | "other" | "such" | "only" | "also" | "just" | "very" | "own" | "same"
    )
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

    #[test]
    fn coref_register_resolves_pronouns_and_resets() {
        let mut reg = CorefRegister::new();
        reg.remember("Alice");
        reg.remember("car");
        assert_eq!(reg.resolve("she"), Some("Alice"));
        assert_eq!(reg.resolve("it"), Some("car"));
        reg.remember("bikes");
        assert_eq!(reg.resolve("they"), Some("bikes"));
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

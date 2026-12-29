//! Language-agnostic emergent structural roles (Milestone 11).
//!
//! Instead of hardcoded English function-word / stop-word / pronoun lists, a
//! token's syntactic role is *derived from the graph's own topology*:
//!
//!   * **Structural Glue / Operators** have a wide, diffuse continuation set:
//!     they follow many distinct predecessors and lead to many distinct
//!     successors, so their next-token distribution has high branching entropy
//!     and their degree is skewed relative to the average token.
//!   * **Content Anchors** have narrow, predictable continuation sets (low
//!     branching entropy) and high semantic specificity (they sit in the same
//!     neighbourhood as few other tokens).
//!
//! Everything is integer/permille arithmetic - no floating point - so the same
//! mechanism classifies Turkish prose, English prose and code punctuation with
//! no lexical knowledge of any of them.

use crate::graph::{EdgeType, NodeId, SparseGraph};
use std::collections::{HashMap, HashSet};

/// A token's emergent structural role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralRole {
    /// Ultra-high branching: article, preposition, auxiliary, code delimiter.
    Glue,
    /// Low branching, high specificity: the semantic anchor of a phrase.
    Content,
    /// Mid-distribution token - neither strongly glue nor strongly content.
    Other,
}

impl StructuralRole {
    pub fn label(self) -> &'static str {
        match self {
            StructuralRole::Glue => "glue",
            StructuralRole::Content => "content",
            StructuralRole::Other => "other",
        }
    }
}

/// Minimum distinct successors for a token to be considered for the Glue role.
/// A wide branching factor is the structural signature of an operator/function
/// word: it can head many different continuations. This floor prevents a
/// degenerate corpus (where every token happens to have one successor) from
/// labelling everything glue.
pub const GLUE_MIN_DISTINCT_SUCCESSORS: usize = 3;
/// Minimum distinct predecessors for a token to be considered for Glue: an
/// operator is invoked from many different contexts.
pub const GLUE_MIN_DISTINCT_PREDECESSORS: usize = 2;
/// A token's distinct-successor count must be at least this fraction (permille)
/// of the corpus maximum to count as "ultra-high out-degree". Relative to the
/// corpus maximum so the criterion is scale-free across corpus sizes.
pub const GLUE_REL_DEGREE_PERMILLE: u32 = 500;
/// A token's distinct-predecessor count must be at least this fraction
/// (permille) of the corpus maximum *predecessor* count to count as Glue.
/// This separates a subject that leads several different relations (wide
/// out-degree, but only ever preceded by sentence starts / a few tokens) from
/// a genuine operator invoked from many different contexts.
pub const GLUE_REL_IN_DEGREE_PERMILLE: u32 = 500;
/// A token's branching entropy must be at least this fraction (permille) of the
/// corpus maximum to count as "high next-token entropy".
pub const GLUE_REL_ENTROPY_PERMILLE: u32 = 600;
/// Maximum distinct successors for a Content Anchor (specific, tight
/// neighbourhood).
pub const CONTENT_MAX_DISTINCT_SUCCESSORS: usize = 2;
/// A Content Anchor's branching entropy must be at most this fraction (permille)
/// of the corpus maximum: a narrow, predictable continuation set.
pub const CONTENT_REL_ENTROPY_PERMILLE: u32 = 350;

/// Branching statistics for one token node, computed from observed edges.
#[derive(Clone, Debug, Default)]
pub struct TokenStats {
    pub node: NodeId,
    pub distinct_successors: usize,
    pub distinct_predecessors: usize,
    /// Out-degree weight mass (sum of observed outgoing weights).
    pub out_mass: u64,
    /// Integer Shannon entropy of the successor distribution in **millibits**
    /// (absolute, not normalised): 0 = a single deterministic continuation,
    /// higher = more equally-likely continuations.
    pub entropy_millibits: u32,
}

impl TokenStats {
    /// Semantic specificity in permille: a token is *specific* when its
    /// observed neighbourhood is small (few distinct successors). 1000 = a
    /// single continuation (maximally specific), 0 = unbounded branching.
    pub fn specificity_permille(&self) -> u32 {
        if self.distinct_successors == 0 {
            return 1000;
        }
        // 1 successor -> 1000; 2 -> 500; 4 -> 250; ...
        (1000 / self.distinct_successors as u32).min(1000)
    }
}

/// Integer Shannon entropy of a weight multiset, in **millibits** (bits * 1000):
/// `H = sum_i p_i * log2(total / w_i)`.
///
/// Uses base-2 log via integer bit-length plus a fixed-point fractional part (no
/// floating point). `weights` sum to the total mass; returns 0 when `k <= 1`.
/// Unlike a permille-of-max normalisation, this is *absolute*: a token with
/// more equally-likely continuations scores higher, which is what separates a
/// wide-branching operator from a narrow content anchor.
pub fn branching_entropy_millibits(weights: &[u64]) -> u32 {
    let k = weights.len();
    if k <= 1 {
        return 0;
    }
    let total: u64 = weights.iter().sum();
    if total == 0 {
        return 0;
    }
    // H = sum_i (w_i/total) * log2(total / w_i), computed with log2 scaled by
    // 2^16 so we never touch a float.
    let total_log = log2_scaled16(total);
    let mut h_scaled: u64 = 0; // in units of 1/2^16 bits, weighted by count
    for &w in weights {
        if w == 0 {
            continue;
        }
        let lw = log2_scaled16(w);
        let term = total_log.saturating_sub(lw); // log2(total/w) * 2^16
        h_scaled = h_scaled.saturating_add(w.saturating_mul(term));
    }
    // H (in bits *2^16) = h_scaled / total. Convert to millibits.
    let h_bits_scaled = h_scaled / total.max(1);
    ((h_bits_scaled.saturating_mul(1000)) / (1 << 16)) as u32
}

/// `log2(x)` scaled by 2^16 using integer bit tricks (x >= 1).
fn log2_scaled16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let msb = 63 - x.leading_zeros() as u64; // integer part of log2
    // Normalise x to a 16-bit fraction in [0,1): frac = x/2^msb - 1 scaled.
    let denom = 1u64 << msb;
    let frac_unit = (x - denom).saturating_mul(1 << 16) / denom; // 0..65536
    (msb << 16) + frac_unit
}

/// Per-token structural statistics over a whole graph, keyed by token node id.
///
/// The **next-token distribution** of a token `X` is aggregated from the
/// depth-1 context nodes whose `ctx[...]` label ends in `X`: each such node's
/// observed outgoing edges are the tokens that followed `X` in that context.
/// Summing their weights gives the token's branching distribution, from which
/// the absolute Shannon entropy (millibits) and distinct-successor count are
/// computed. `distinct_predecessors` comes from the token→token observed
/// incoming edges (how many distinct tokens ever preceded `X`).
///
/// No token strings are interpreted as words, so this is fully
/// language-agnostic: punctuation, keywords and function words are classified
/// by the same topology.
pub fn token_stats<const WORDS: usize>(graph: &SparseGraph<WORDS>) -> HashMap<NodeId, TokenStats> {
    // Snapshot node ids/labels first: a DashMap iterator holds a shard read
    // guard, and re-entering the same map (or token_map, which ingest locks
    // before inserting into `nodes`) while a writer is parked deadlocks.
    let mut token_ids: Vec<NodeId> = Vec::new();
    let mut token_set: HashSet<NodeId> = HashSet::new();
    let mut ctx_nodes: Vec<(NodeId, String)> = Vec::new();
    for entry in graph.nodes.iter() {
        let n = entry.value();
        match n.depth {
            0 => {
                token_ids.push(n.id);
                token_set.insert(n.id);
            }
            1 => {
                if let Some(l) = n.label.as_deref() {
                    ctx_nodes.push((n.id, l.to_string()));
                }
            }
            _ => {}
        }
    }
    // next_counts[token_id][successor_id] = accumulated weight
    let mut next_counts: HashMap<NodeId, HashMap<NodeId, u64>> = HashMap::new();
    let mut pred_sets: HashMap<NodeId, HashSet<NodeId>> = HashMap::new();
    for &id in &token_ids {
        // Predecessors from observed token→token incoming edges.
        // Only depth-0 tokens count as genuine predecessors: a super-node
        // membership edge (parent -> member) is not a next-token transition and
        // must not perturb the token's emergent role.
        let mut preds: HashSet<NodeId> = HashSet::new();
        for nb in graph.incoming(id, false) {
            if nb.edge_type != EdgeType::Observed {
                continue;
            }
            if token_set.contains(&nb.node) {
                preds.insert(nb.node);
            }
        }
        pred_sets.insert(id, preds);
        // Ensure a row exists even for tokens with no context observations.
        next_counts.entry(id).or_default();
    }
    // Next-token distribution from context nodes: label's last token -> next.
    for (id, label) in &ctx_nodes {
        let Some(last_tok) = last_label_token(label) else {
            continue;
        };
        let Some(last_id) = graph.token_map.get(last_tok.as_str()).map(|v| *v.value()) else {
            continue;
        };
        for nb in graph.outgoing(*id, false) {
            if nb.edge_type != EdgeType::Observed {
                continue;
            }
            // Only depth-0 tokens are next-token successors.
            if !token_set.contains(&nb.node) {
                continue;
            }
            *next_counts
                .entry(last_id)
                .or_default()
                .entry(nb.node)
                .or_insert(0) += nb.weight as u64;
        }
    }
    let mut stats: HashMap<NodeId, TokenStats> = HashMap::with_capacity(next_counts.len());
    for (id, succ) in next_counts {
        let weights: Vec<u64> = succ.values().copied().collect();
        let entropy = branching_entropy_millibits(&weights);
        let out_mass: u64 = weights.iter().sum();
        let preds = pred_sets.get(&id).map(|s| s.len()).unwrap_or(0);
        stats.insert(
            id,
            TokenStats {
                node: id,
                distinct_successors: succ.len(),
                distinct_predecessors: preds,
                out_mass,
                entropy_millibits: entropy,
            },
        );
    }
    stats
}

/// The last token of a `ctx[...]` label, re-tokenized from the joined text.
fn last_label_token(label: &str) -> Option<String> {
    let inner = label.strip_prefix("ctx[")?.strip_suffix(']')?;
    crate::tokenizer::Tokenizer::tokenize(inner)
        .into_iter()
        .filter(|t| t.kind != crate::tokenizer::TokenKind::Whitespace)
        .last()
        .map(|t| t.text)
}

/// A classification snapshot: token node id -> emergent role. Built once per
/// analysis call from [`token_stats`], so callers that classify many tokens
/// (triple extraction, discourse frames, coref) do not pay per-token scans.
#[derive(Clone, Debug, Default)]
pub struct RoleTable {
    roles: HashMap<NodeId, StructuralRole>,
}

impl RoleTable {
    /// Classify all depth-0 tokens in `graph` into emergent roles.
    ///
    /// Thresholds are relative to the corpus maximum (distinct successors and
    /// branching entropy) so the same criteria hold for a 20-token snippet and
    /// a 250,000-token vocabulary alike.
    pub fn build<const WORDS: usize>(graph: &SparseGraph<WORDS>) -> Self {
        let stats = token_stats(graph);
        let max_succ = stats.values().map(|s| s.distinct_successors).max().unwrap_or(0);
        let max_pred = stats.values().map(|s| s.distinct_predecessors).max().unwrap_or(0);
        let max_entropy = stats
            .values()
            .map(|s| s.entropy_millibits)
            .max()
            .unwrap_or(0);
        let mut roles = HashMap::with_capacity(stats.len());
        for (&id, s) in &stats {
            let role = classify(s, max_succ, max_pred, max_entropy);
            roles.insert(id, role);
        }
        Self { roles }
    }

    pub fn role(&self, node: NodeId) -> StructuralRole {
        self.roles.get(&node).copied().unwrap_or(StructuralRole::Other)
    }

    pub fn is_glue(&self, node: NodeId) -> bool {
        self.role(node) == StructuralRole::Glue
    }

    pub fn is_content_anchor(&self, node: NodeId) -> bool {
        self.role(node) == StructuralRole::Content
    }

    pub fn len(&self) -> usize {
        self.roles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roles.is_empty()
    }
}

fn classify(s: &TokenStats, max_succ: usize, max_pred: usize, max_entropy: u32) -> StructuralRole {
    if s.distinct_successors == 0 {
        return StructuralRole::Other;
    }
    // Relative degree: token's distinct successors as permille of the corpus
    // maximum out-degree (the ultra-high out-degree operator signature).
    let rel_degree = if max_succ > 0 {
        ((s.distinct_successors as u64 * 1000) / max_succ as u64) as u32
    } else {
        0
    };
    // Relative in-degree: a genuine operator is invoked from many different
    // contexts, so its predecessor count is also near the corpus maximum.
    let rel_in_degree = if max_pred > 0 {
        ((s.distinct_predecessors as u64 * 1000) / max_pred as u64) as u32
    } else {
        0
    };
    // Relative branching entropy: token's entropy as permille of the corpus
    // maximum (high next-token entropy = glue/operator).
    let rel_entropy = if max_entropy > 0 {
        (s.entropy_millibits.saturating_mul(1000)) / max_entropy
    } else {
        0
    };
    let wide = s.distinct_successors >= GLUE_MIN_DISTINCT_SUCCESSORS
        && s.distinct_predecessors >= GLUE_MIN_DISTINCT_PREDECESSORS;
    if wide
        && rel_degree >= GLUE_REL_DEGREE_PERMILLE
        && rel_in_degree >= GLUE_REL_IN_DEGREE_PERMILLE
        && rel_entropy >= GLUE_REL_ENTROPY_PERMILLE
    {
        return StructuralRole::Glue;
    }
    // Content Anchor: narrow, predictable continuation set with high
    // specificity (few distinct successors, low relative entropy).
    if s.distinct_successors <= CONTENT_MAX_DISTINCT_SUCCESSORS
        && rel_entropy <= CONTENT_REL_ENTROPY_PERMILLE
    {
        return StructuralRole::Content;
    }
    StructuralRole::Other
}

/// Classify a single token string against an already-built table, returning
/// its emergent role, or `Other` when the token is not in the graph/vocabulary.
pub fn role_of_token<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    roles: &RoleTable,
    token: &str,
) -> StructuralRole {
    match graph.token_map.get(token).map(|v| *v.value()) {
        Some(id) => roles.role(id),
        None => StructuralRole::Other,
    }
}

/// A vocabulary-level role map keyed by token **string**, built in one pass
/// over the graph. This is the ergonomic surface the analogy / discourse
/// layers reach for: instead of threading a `NodeId -> role` table plus a
/// `token_map` lookup through every helper, they consult `roles.is_glue(tok)`.
#[derive(Clone, Debug, Default)]
pub struct TokenRoles {
    roles: HashMap<String, StructuralRole>,
}

impl TokenRoles {
    /// Build a string-keyed role map from the graph.
    pub fn build<const WORDS: usize>(graph: &SparseGraph<WORDS>) -> Self {
        let table = RoleTable::build(graph);
        let mut roles = HashMap::with_capacity(table.len());
        for entry in graph.token_map.iter() {
            let id = *entry.value();
            roles.insert(entry.key().clone(), table.role(id));
        }
        Self { roles }
    }

    /// Role of `token`, or `Other` when the token is not in the vocabulary.
    pub fn role(&self, token: &str) -> StructuralRole {
        self.roles
            .get(token)
            .copied()
            .unwrap_or(StructuralRole::Other)
    }

    /// True when `token` emerged as a Structural Glue / Operator node.
    pub fn is_glue(&self, token: &str) -> bool {
        self.role(token) == StructuralRole::Glue
    }

    /// True when `token` emerged as a Content Anchor.
    pub fn is_content_anchor(&self, token: &str) -> bool {
        self.role(token) == StructuralRole::Content
    }

    /// True when `token` is *not* a Glue node: it is eligible to fill a role
    /// slot (subject / object / relation head). Sentence terminators are
    /// rejected separately by the caller.
    pub fn is_content(&self, token: &str) -> bool {
        self.role(token) != StructuralRole::Glue
    }

    /// True when `token` is a Glue node or absent from the vocabulary - used to
    /// detect determiners / articles / operators for the discourse frame.
    pub fn is_glue_or_unknown(&self, token: &str) -> bool {
        self.role(token) != StructuralRole::Content
    }

    pub fn len(&self) -> usize {
        self.roles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roles.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_is_zero_for_single_outcome_and_high_for_uniform() {
        assert_eq!(branching_entropy_millibits(&[10]), 0);
        // Uniform over 4 outcomes -> H = log2(4) = 2 bits = 2000 millibits.
        let e = branching_entropy_millibits(&[5, 5, 5, 5]);
        assert!(e >= 1980 && e <= 2000, "uniform entropy should be ~2000, got {e}");
        // Skewed -> much lower than uniform.
        let skew = branching_entropy_millibits(&[1000, 1, 1, 1]);
        assert!(skew < 100, "skewed entropy should be low, got {skew}");
    }

    fn roles_for(text: &str) -> TokenRoles {
        use crate::ingest::{ingest_text, IngestConfig};
        let g = SparseGraph::<32>::new(7);
        ingest_text(&g, text, &IngestConfig::default());
        TokenRoles::build(&g)
    }

    const ENGLISH: &str = "The cat sat on the mat. The dog barked at the cat and the cat ran away. \
        A man walked into the house with a dog. The woman read a book and the man read a paper. \
        In the morning the sun rose over the hill and in the evening the moon rose over the lake. \
        The children played in the park with a ball and a kite. \
        A bird flew over the tree and the bird sang a song for the children. \
        The boy gave the book to the girl and the girl gave the ball to the boy.";

    const TURKISH: &str = "Kedi halinin uzerinde oturdu. Kopek kediye havladi ve kedi kacti. \
        Bir adam eve bir kopek ile girdi. Kadin bir kitap okudu ve adam bir gazete okudu. \
        Sabah gunes tepenin uzerinde dogdu ve aksam ay golun uzerinde dogdu. \
        Cocuklar parkta bir top ve bir ucurtma ile oynadi. \
        Bir kus agacin uzerinde uctu ve kus cocuklar icin bir sarki soyledi.";

    const CODE: &str = "fn main() { let x = 1; let y = 2; if x < y { println!(\"hi\"); } } \
        fn add(a: i32, b: i32) -> i32 { a + b } \
        fn sub(a: i32, b: i32) -> i32 { a - b } \
        struct Point { x: i32, y: i32 } \
        impl Point { fn new(x: i32, y: i32) -> Point { Point { x, y } } } \
        let p = Point { x: 1, y: 2 }; if p.x > 0 { return p; }";

    #[test]
    fn english_article_emerges_as_glue_without_a_lexicon() {
        let roles = roles_for(ENGLISH);
        assert!(roles.is_glue("the"), "the English article should emerge as Glue");
        // A concrete noun is not Glue; it is an anchor.
        assert!(!roles.is_glue("bird") && !roles.is_glue("cat"));
    }

    #[test]
    fn turkish_function_words_emerge_as_glue_without_a_lexicon() {
        // `bir` (a/an) and `ve` (and): the same topology as English glue words,
        // discovered with no Turkish lexicon.
        let roles = roles_for(TURKISH);
        assert!(roles.is_glue("bir"), "Turkish article `bir` should emerge as Glue");
        assert!(roles.is_glue("ve"), "Turkish conjunction `ve` should emerge as Glue");
    }

    #[test]
    fn code_delimiters_emerge_as_glue_without_a_lexicon() {
        let roles = roles_for(CODE);
        assert!(roles.is_glue("{"), "`{{` delimiter should emerge as Glue");
        assert!(roles.is_glue("}"), "`}}` delimiter should emerge as Glue");
    }

    #[test]
    fn subject_with_several_relations_is_not_misclassified_as_glue() {
        // Alice leads three different relations (owns/sold/bought) so has wide
        // out-degree, but is only ever preceded by sentence starts - the
        // in-degree criterion must keep her out of the Glue class.
        let roles = roles_for("Alice owns a red car. Alice sold her car. Alice bought a boat.");
        assert!(!roles.is_glue("Alice"), "a multi-relation subject must not become Glue");
        assert!(roles.is_content("Alice"), "Alice remains eligible to fill a role slot");
    }

    #[test]
    fn emergent_content_anchor_has_specific_role() {
        let roles = roles_for(ENGLISH);
        assert!(roles.is_content_anchor("bird") || roles.is_content("bird"));
        assert!(!roles.is_glue_or_unknown("bird"));
    }

    #[test]
    fn role_of_token_returns_other_for_unknown_vocabulary() {
        let g = SparseGraph::<32>::new(9);
        use crate::ingest::{ingest_text, IngestConfig};
        ingest_text(&g, ENGLISH, &IngestConfig::default());
        let table = RoleTable::build(&g);
        assert_eq!(
            role_of_token(&g, &table, "not-in-vocabulary-xyz"),
            StructuralRole::Other
        );
    }

    #[test]
    fn token_stats_reports_wide_branching_for_an_operator() {
        use crate::ingest::{ingest_text, IngestConfig};
        let g = SparseGraph::<32>::new(11);
        ingest_text(&g, ENGLISH, &IngestConfig::default());
        let id = g.token_map.get("the").map(|v| *v.value()).expect("`the` in vocab");
        let stats = token_stats(&g);
        let s = stats.get(&id).expect("stats for `the`");
        assert!(s.distinct_successors >= GLUE_MIN_DISTINCT_SUCCESSORS);
        assert!(s.distinct_predecessors >= GLUE_MIN_DISTINCT_PREDECESSORS);
        assert!(s.entropy_millibits > 0, "an operator has a diffuse continuation set");
    }

    #[test]
    fn log2_scaled16_is_integer_exact_for_powers_of_two() {
        assert_eq!(log2_scaled16(1), 0);
        assert_eq!(log2_scaled16(2), 1 << 16);
        assert_eq!(log2_scaled16(4), 2 << 16);
        assert_eq!(log2_scaled16(8), 3 << 16);
    }
}


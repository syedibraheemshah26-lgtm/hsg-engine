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

use crate::graph::SparseGraph;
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
                &Tokenizer::encode::<WORDS>(filler),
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
    let va = Tokenizer::encode::<WORDS>(a);
    let vb = Tokenizer::encode::<WORDS>(b);
    let vc = Tokenizer::encode::<WORDS>(c);
    let probe = va.xor(&vb).xor(&vc);
    let best = graph.nearest_tokens(&probe, 1, u32::MAX).into_iter().next();
    match best {
        Some((id, dist)) => {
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
            Tokenizer::encode::<WORDS>(a).xor(&Tokenizer::encode::<WORDS>(b))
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
    let probe = Tokenizer::encode::<WORDS>(c).xor(relation);
    let (id, dist) = graph.nearest_tokens(&probe, 1, u32::MAX).into_iter().next()?;
    graph
        .nodes
        .get(&id)
        .and_then(|n| n.token.clone())
        .map(|tok| (tok, dist))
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
}

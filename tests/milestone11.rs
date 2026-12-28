//! Milestone 11 - Module A: emergent anaphora detection.
//!
//! Proves that anaphora are derived from graph topology (occurrence profiles)
//! rather than a lexical pronoun table: the same detector works on English
//! prose, a non-English language, and code variable references.

use hsg_engine::graph::SchemaMask;
use hsg_engine::subword::{detect_anaphora, AntecedentKind};
use hsg_engine::tokenizer::{TokenKind, Tokenizer};
use hsg_engine::Engine;

fn tokens(text: &str) -> Vec<String> {
    Tokenizer::tokenize(text)
        .into_iter()
        .filter(|t| t.kind != TokenKind::Whitespace)
        .map(|t| t.text)
        .collect()
}

fn train(text: &str) -> Engine<32> {
    let e = Engine::<32>::new(0x4D11_0001);
    e.train_text(text);
    e
}

/// English prose: the short subjects that follow an active entity become
/// Anaphora Nodes; determiners and proper names do not.
const ENGLISH: &str = "Alice owns a red car. She drives it every day. She washes it on Sunday. \
Bob owns a blue bike. He rides it to work. He parks it outside. \
Carol owns a green boat. She sails it on the lake. She paints it in spring. \
The kids own two dogs. They feed them every morning. They walk them at night. \
Alice likes Bob. She trusts him. Bob trusts her too. \
The cat sleeps and it dreams. The cat wakes and it stretches.";

#[test]
fn m11_a1_emergent_anaphora_english_without_pronoun_table() {
    let e = train(ENGLISH);
    let toks = tokens(ENGLISH);
    let table = detect_anaphora(&e.graph, &toks);

    for anaphor in ["She", "He", "They", "it"] {
        assert!(
            table.is_anaphora(anaphor),
            "{anaphor} should emerge as an Anaphora Node from its slot/follow profile"
        );
    }
    // Determiners and proper names must not be classified as anaphora.
    assert!(!table.is_anaphora("The"), "determiner should not be anaphoric");
    assert!(!table.is_anaphora("the"), "determiner should not be anaphoric");
    assert!(!table.is_anaphora("a"), "article should not be anaphoric");
    assert!(!table.is_anaphora("Bob"), "proper name should not be anaphoric");
    assert!(!table.is_anaphora("Alice"), "proper name should not be anaphoric");

    // The antecedent class is learned distributionally, not lexically.
    assert_eq!(
        table.preferred_antecedent("They"),
        Some(AntecedentKind::Plural),
        "They follows plural entities (kids/dogs)"
    );
    assert_eq!(
        table.preferred_antecedent("She"),
        Some(AntecedentKind::Common),
        "She follows the singular entities it keeps company with"
    );
}

#[test]
fn m11_a2_coref_edges_link_emergent_anaphor_to_antecedent() {
    let e = train(ENGLISH);
    // Every COREF edge starts at an emergent anaphor and ends at an entity.
    let mut linked_anaphors = 0;
    for entry in e.graph.nodes.iter() {
        let node = entry.value();
        let Some(tok) = node.token.as_deref() else { continue };
        let is_anaphor = matches!(tok, "She" | "He" | "They" | "it");
        for nb in e.graph.outgoing(*entry.key(), true) {
            if nb.schema.has(SchemaMask::COREF) {
                assert!(is_anaphor, "COREF edge must originate at an anaphor, got {tok}");
                let target = e
                    .graph
                    .nodes
                    .get(&nb.node)
                    .and_then(|n| n.token.clone())
                    .expect("COREF target is a token node");
                assert!(
                    target.chars().count() >= 3,
                    "antecedent should be a content entity, got {target}"
                );
                linked_anaphors += 1;
            }
        }
    }
    assert!(linked_anaphors > 0, "emergent coref should tag COREF edges");
}

#[test]
fn m11_a3_anaphora_is_language_independent() {
    // Turkish: "O" is the discourse anaphor ("she/he/it/that"); the same
    // topology-derived detector must find it with no Turkish word list.
    let turkish = "Ayse bir kedi aldi. O kediyle oynadi. O kediye yemek verdi. \
Mehmet bir kopek aldi. O kopekle oynadi. O kopegi gezdirdi. \
Zeynep bir kitap aldi. O kitabi okudu. O kitabi sevdi. \
Ali bir bisiklet aldi. O bisikleti surdu. O bisikleti temizledi.";
    let e = train(turkish);
    let table = detect_anaphora(&e.graph, &tokens(turkish));
    assert!(
        table.is_anaphora("O"),
        "Turkish anaphor 'O' should emerge from topology alone"
    );
    // The Turkish indefinite article / determiner is not anaphoric.
    assert!(!table.is_anaphora("bir"), "'bir' should not be anaphoric");
}

#[test]
fn m11_a4_code_variable_references_emerge() {
    // Code: short variable names fill the assignment/argument slots and follow
    // an active binding, so the detector treats them like anaphors - no
    // language-specific list.
    let code = "let x = 1; let y = 2; let z = x + y; print(z); \
let s = x + 1; print(s); let w = s + y; print(w); let q = w + z; print(q);";
    let e = train(code);
    let table = detect_anaphora(&e.graph, &tokens(code));
    assert!(
        table.is_anaphora("z") || table.is_anaphora("s") || table.is_anaphora("w"),
        "a referenced code variable should emerge as an anaphor"
    );
}

// ---------------------------------------------------------------------------
// Milestone 11 - Module B: multi-level super-node hierarchy + meta-analogy.
// ---------------------------------------------------------------------------

use hsg_engine::analogy::{AnalogyIndex, AnalogyProvenance};

/// A corpus with several overlapping relations so that categories (depth 2)
/// cluster into domains (depth 3): multiple subjects share `owns`/`sold`/
/// `drives`/`paints` across three entities and their attributes.
const HIERARCHY_CORPUS: &str = "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat. \
Dave owns a yellow truck. \
Alice sold a red car. Bob sold a blue bike. Carol sold a green boat. Dave sold a yellow truck. \
Alice drives a red car. Bob drives a blue bike. Carol drives a green boat. Dave drives a yellow truck. \
Alice paints a red car. Bob paints a blue bike. Carol paints a green boat. Dave paints a yellow truck.";

fn hierarchy_engine() -> Engine<32> {
    let e = Engine::<32>::new(0x4D11_0002);
    e.train_text(HIERARCHY_CORPUS);
    e.graph.consolidate_concepts(4);
    e
}

#[test]
fn m11_b1_multilevel_hierarchy_emerges_and_is_idempotent() {
    let e = hierarchy_engine();
    let levels = e.graph.supernode_levels();
    // Category level (depth 2) must emerge, and with overlapping relations the
    // Domain level (depth 3) must also emerge.
    assert!(
        levels[0] > 0,
        "category super-nodes (depth 2) expected, got {levels:?}"
    );
    assert!(
        levels[1] > 0,
        "domain super-nodes (depth 3) expected from overlapping categories, got {levels:?}"
    );

    // Every super-node carries a label and depth in 2..=4.
    for n in e.graph.nodes.iter() {
        if n.depth >= 2 {
            assert!(n.depth <= 4, "depth out of range: {}", n.depth);
            assert!(n.label.is_some(), "super-node {} has no label", n.id);
        }
    }

    // Idempotent: a second consolidation pass creates nothing new.
    let again = e.graph.consolidate_concepts(4);
    assert_eq!(again.total_created, 0, "consolidation must be idempotent");

    // A depth-3 domain must have at least two depth-2 children (its members).
    let mut domains_with_children = 0;
    for n in e.graph.nodes.iter() {
        if n.depth == 3 {
            let children = e
                .graph
                .outgoing(n.id, false)
                .iter()
                .filter(|nb| e.graph.nodes.get(&nb.node).map_or(false, |c| c.depth == 2))
                .count();
            if children >= 2 {
                domains_with_children += 1;
            }
        }
    }
    assert!(
        domains_with_children > 0,
        "a depth-3 domain should cluster at least two depth-2 categories"
    );
}

#[test]
fn m11_b2_meta_transformations_extract_across_supernodes() {
    let e = hierarchy_engine();
    let idx = AnalogyIndex::<32>::from_graph(&e.graph, 512);
    let meta = idx.meta_transformations();
    assert!(
        !meta.is_empty(),
        "meta-transformations should be extracted across super-nodes"
    );

    // Ascension meta-transformations: category (d2) -> domain (d3).
    assert!(
        meta.iter()
            .any(|m| m.source_depth == 2 && m.target_depth == 3),
        "expected at least one ascension meta-transformation (d2 -> d3)"
    );
    // Relation-role transfer: rel-subj[R] -> rel-obj[R].
    assert!(
        meta.iter().any(|m| {
            m.source.starts_with("rel-subj[") && m.target.starts_with("rel-obj[")
        }),
        "expected at least one relation-role meta-transformation"
    );

    // Every meta-transformation is the XOR of its endpoints' vectors.
    for m in meta {
        let src = e
            .graph
            .nodes
            .iter()
            .find(|n| n.depth >= 2 && n.label.as_deref() == Some(m.source.as_str()))
            .expect("meta source super-node exists");
        let tgt = e
            .graph
            .nodes
            .iter()
            .find(|n| n.depth >= 2 && n.label.as_deref() == Some(m.target.as_str()))
            .expect("meta target super-node exists");
        let expected = src.vector.xor(&tgt.vector);
        assert_eq!(
            m.vector.hamming_distance(&expected),
            0,
            "meta-transformation {} -> {} must equal vec(src) XOR vec(tgt)",
            m.source,
            m.target
        );
    }
}

#[test]
fn m11_b3_meta_analogy_transfers_to_a_distinct_category() {
    let e = hierarchy_engine();
    let idx = AnalogyIndex::<32>::from_graph(&e.graph, 512);

    // Query the domain that groups the object categories; a meta-transformation
    // should transfer it to a *different*, significant super-node category.
    let domain_label = e
        .graph
        .nodes
        .iter()
        .filter(|n| n.depth == 3)
        .filter_map(|n| n.label.clone())
        .find(|l| l.contains("rel-obj"))
        .expect("a rel-obj domain should exist");
    let pred = idx
        .predict_meta(&e.graph, &domain_label)
        .expect("meta-analogy should produce a transfer for a domain query");
    assert_eq!(
        pred.provenance,
        AnalogyProvenance::InferredMetaAnalogy,
        "meta answer must be tagged InferredMetaAnalogy"
    );
    assert!(
        pred.answer != domain_label,
        "meta answer should not echo the query"
    );
    assert!(
        pred.confidence_permille >= hsg_engine::analogy::MIN_ANALOGY_CONFIDENCE_PERMILLE,
        "meta transfer must clear the significance threshold, got {}",
        pred.confidence_permille
    );

    // A query for a non-existent super-node yields no meta-analogy.
    assert!(idx.predict_meta(&e.graph, "no-such-supernode").is_none());
}

#[test]
fn m11_b4_anaphora_edges_keywords_vs_variables_and_long_names() {
    // `let` and `if` are keywords (binding-intro / clause-opener roles), not
    // anaphoric variables, while the short variables they introduce are.
    let code = "let x = 1; let y = 2; let z = x + y; print(z); \
let s = x + 1; print(s); let w = s + y; print(w); let q = w + z; print(q); \
if x then z; if y then w; if s then q;";
    let e = train(code);
    let table = detect_anaphora(&e.graph, &tokens(code));
    assert!(!table.is_anaphora("let"), "'let' is a binding keyword, not an anaphor");
    assert!(!table.is_anaphora("if"), "'if' is a clause opener, not an anaphor");
    assert!(
        table.is_anaphora("z") || table.is_anaphora("s") || table.is_anaphora("w"),
        "referenced code variables should still emerge as anaphora"
    );

    // Long, high-frequency, operator-like variable names (branching successors)
    // are relaxed past the short-token length cap and still emerge.
    let long_code = "let result = alpha; let total = beta; let gamma = result + total; \
print(gamma); print(result); print(total); \
let delta = gamma + result; print(delta); \
let epsilon = delta + total; print(epsilon);";
    let e2 = train(long_code);
    let table2 = detect_anaphora(&e2.graph, &tokens(long_code));
    assert!(
        table2.is_anaphora("result") || table2.is_anaphora("gamma"),
        "long operator-like variable names (len > ANAPHORA_MAX_LEN) should emerge via relaxed length"
    );
}

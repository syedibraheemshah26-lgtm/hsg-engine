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

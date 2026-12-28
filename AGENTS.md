# HSG-Engine — repository memory

## Constraints
- Zero-GPU; pure bitwise/integer arithmetic; low RAM; **no floats in hot paths**.
- Integer / permille scoring everywhere; deterministic/reproducible.
- Rust workspace, lib crate `hsg_engine`. Main binary at `src/main.rs`.

## Build / test
- `cargo test --lib` (unit tests) and `cargo test` (full suite incl. `tests/milestone*.rs`).
- `cargo build --release` for the optimized binary.

## Milestone 11 (recovered from conversation history)
Title: **Information-Theoretic Self-Organization (Zero Surface Heuristics)**.
Goal: eliminate remaining surface word lists in `src/` and replace them with
emergent statistical/topological properties derived from the graph.

1. **Entropy-Based Role Emergence** (`src/graph.rs`, `src/analogy.rs`):
   - Structural Glue/Operators = ultra-high out-degree + high next-token entropy.
   - Content Anchors = low branching entropy + high semantic specificity.
   - Implemented in `src/roles.rs` (`TokenRoles`, `RoleTable`, `token_stats`,
     `branching_entropy_millibits`), wired via `SparseGraph::structural_roles()`.
2. **Distributional Co-Reference & Slot Binding** (`src/subword.rs`, `src/ingest.rs`):
   - Replace hardcoded English pronoun lists with **High-Entropy Anaphora Nodes**
     (low-character-length, high-frequency operator nodes appearing in
     subject/object slots immediately following an active entity), bound
     dynamically to the sliding `CorefRegister` via bitwise vector compatibility.
   - Remove hardcoded pronoun list in `subword.rs`; identify anaphora purely by
     emergent graph statistics; tests must prove it works without a pronoun table
     (incl. non-English / code variable-reference equivalents).
3. **Self-Organizing Super-Node Hierarchy** (`src/consolidate.rs`, `src/analogy.rs`):
   - Upgrade `consolidate_concepts()` so AbstractSuperNodes recursively cluster
     into multi-level hierarchies (Instance -> Category -> Domain) via Jaccard
     neighbor overlap + 8192-bit bundle centroid similarity (integer only).
   - Extract generalized **Meta-Transformation Vectors** across Category/Domain
     super-nodes into `AnalogyIndex`; tests for hierarchy emergence + meta-analogy.
4. **Sub-Millisecond Vocabulary Index** (`src/graph.rs`, `src/analogy.rs`):
   - Replace O(V) linear scan in `nearest_tokens` with a dedicated **Token-Only
     LSH Index** (`src/lsh.rs` `TokenLshIndex`) so decoding/slot unbinding stays
     sub-ms past 250k+ tokens. (Already implemented and wired.)

## Notes / calibration
- `CONTEXT_WINDOW = 8`, `COOCCURRENCE_WINDOW = 8`; depth-0 = token nodes,
  depth-1 = context nodes labeled `ctx[...]`, depth-2+ = super-nodes.
- Existing coref wiring lives in `graph.rs::train_chunk` (around the
  `CorefRegister::new()` / `SchemaMask::COREF` block) and `CorefRegister` in
  `subword.rs`. `tests/milestone9.rs::m9_t3` expects `COREF` edges; `m9_t6`
  exercises `CorefRegister` directly (remember/resolve/reset with "Alice"/"car"/"bikes").
- **Milestone 11 Module A is DONE** (emergent anaphora): `is_pronoun` removed.
  - `subword.rs`: `AnaphoraProfile` + `is_anaphora()` predicate, `detect_anaphora(graph, tokens)`
    returns `AnaphoraTable`; `CorefRegister::with_anaphora(table)` resolves only
    emergent anaphors via learned `preferred_antecedent` (`AntecedentKind`:
    Proper/Common/Plural). `ANAPHORA_MAX_LEN=4`, `MIN_OCCURRENCES=2`,
    `MIN_SLOT_PERMILLE=400`, `MIN_FOLLOW_PERMILLE=400`, `MAX_DET_HEAD_PERMILLE=500`.
  - `detect_anaphora` excludes emergent Glue/Content-anchor tokens and classifies
    slot occupancy from frame `Subject|Object|Determiner` OR after-glue position.
    Active entity tracking skips relation bridges; proper mentions are
    non-sentence-initial capitals only.
  - `graph.rs`: `record_coref_from_tokens()` post-pass called from `train_tokens()`;
    inline pronoun coref removed from `train_chunk`. `ingest.rs` wires the post-pass
    on both normal and controlled paths.
  - `tests/milestone11.rs` (m11_a1..a4) proves English (`She/He/They/it`), Turkish
    (`O`), and code variables emerge with no pronoun list; `m9_t6` updated to the
    emergent `AnaphoraTable` API. Baseline 91 lib + 22 m9 + 4 m11 all pass.
- **Milestone 11 Module B is DONE** (super-node hierarchy + meta-analogy):
  - `consolidate.rs`: `consolidate_concepts()` builds Instance(d0) -> Category(d2)
    -> Domain(d3) -> Archetype(d4) via integer Jaccard neighbour overlap
    (`CLUSTER_JACCARD_PERMILLE=400`) + 8192-bit bundle-centroid similarity
    (`CLUSTER_CENTROID_PERMILLE=600`); idempotent. `consolidate_relations()` now
    sorts relation keys so super-node ids are reproducible across runs.
  - `analogy.rs`: `MetaTransformation<WORDS>` + `AnalogyIndex::extract_meta_transformations()`
    (ascension child->parent d2->d3 and relation-role rel-subj[R]->rel-obj[R]) and
    `AnalogyIndex::predict_meta()` (tagged `AnalogyProvenance::InferredMetaAnalogy`,
    deterministic label tie-breaks, significance-gated). `from_graph` now also
    extracts meta-transformations.
  - Anaphora edge cases: `let`/`if` rejected via binding-intro / clause-opener cues;
    operator-like long names (len > 4) admitted via relaxed length
    (`ANAPHORA_RELAXED_MAX_SPECIFICITY_PERMILLE=333`).
  - Telemetry: `StandingReport.hierarchy_levels`, `StatusResponse.hierarchy_levels`,
    `/api/analogy/index` accepts `meta_source` and reports `meta_transforms`.
  - `tests/milestone11.rs` (m11_b1..b4) covers hierarchy emergence/idempotency,
    meta-transformation extraction, meta-analogy transfer, keyword vs variable and
    long-name anaphora. Full suite: 91 lib + 8 m11 + 92 milestone = 191 pass.
- Note: `base_state.json` under
  `C:\Users\ABDULLAH\.openhands\agent-canvas\dev_conversations\<id>\` plus the
  agent-server `/api/conversations/<id>/events/search?body=...` endpoint (auth
  header `X-Session-API-Key: $OPENHANDS_AUTOMATION_API_KEY`) can recover prior
  user messages when context is truncated.

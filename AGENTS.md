# HSG-Engine - repository memory
## STRICT RULE (read first)
**Do NOT run broad repo searches, `find`, or `rg` across `src/`ΓÇöread only the exact target file lines listed below, and use `cargo test --lib` for fast checks instead of full integration test runs until the final verification.**
## Build target dir
- **`CARGO_TARGET_DIR=E:\cargo-target`** (set inline per shell: `$env:CARGO_TARGET_DIR='E:\cargo-target'`). Never touch `C:\` target paths (`C:` is small). Release binary: `E:\cargo-target\release\hsg-engine.exe`.
## Codebase map (src/, exact line anchors)
Line numbers are function/struct *declaration* lines. Read `start..next_start` for the full body.
- **src/graph.rs (2152)** - `NodeId` 21, `CONTEXT_WINDOW=8` 24, `ROLE_CACHE_SMALL_GRAPH_NODES=2_000` 29, `ROLE_CACHE_DELTA_NODES=2_000` 33, `COOCCURRENCE_WINDOW=8` 35, `context_match_radius()` 37, `EdgeType` 42, `Horizon` 54, `SchemaMask` 70, `StateEffect` 138, `state_effect` 152, `is_negation` 211, `Node` 219, `Edge` 231, `Neighbor` 240, `SparseGraph` 249 (fields: nodes/token_map/edges/out_edges/in_edges/lsh/token_lsh/context_lock/roles_cache), `HypothesisRecord` 296, `new` 311, `scope_node` 336, `epoch`/`tick_epoch` 358/364, `supersede` 372, `state_kind_of` 384, `record_state` 396, `clear_state` 436, `state_is_superseded` 453, `current_state` 459, `state_fact_is_current` 468, `superseded_state_list` 478, `temporal_state_snapshot` 498, `restore_temporal_state` 526, `set_edge_epoch` 541, `edge_is_current` 564, `edge_fields` 572, `node_count` 582, `edge_count` 586, `next_node_id` 591, `edges_snapshot` 598, `for_each_edge` 623, `learned_transitions` 640, `context_label` 669, `node_depth_counts` 677, `edge_type_counts` 687, `hypothesis_edge_count` 701, `add_hypothesis` 712, `hypothesis_relations` 742, `node_is_verified` 764, `estimated_bytes` 785, `tick` 805, `alloc_node` 809, `alloc_node_labeled` 818, `token_node` 847, `context_vector` 867, `find_or_create_context` 887, **`find_or_create_context_labeled` 894** (merge threshold lives here), `add_edge` 922, `add_edge_typed` 930, `add_edge_delta` 983, `edge_schema` 995, `edge_epoch` 1003, `edge_weight` 1010, `outgoing` 1021, `outgoing_with` 1025, `incoming` 1062, `incoming_with` 1066, `newest_epoch_at` 1103, `top_k` 1115, `nearest_tokens` 1140, `is_content_role` 1193, `structural_roles` 1212, `refresh_structural_roles` 1231, `rebuild_structural_roles` 1235, `touch` 1242, `remove_edge` 1250, `remove_node` 1264, `prune` 1300, `train_tokens` 1380, `record_coref_from_tokens` 1396, `record_states_from_tokens` 1434, `record_states_in_sentence` 1452, **`train_chunk` 1543** (context-node creation loop), **`compact_context_nodes` 1738** (drop redundant cross-sentence ctx duplicates; wired into crawl guard/end + /api/prune), `propagate` 1798, `to_snapshot` 1825, `from_snapshot` 1868, `label_has_sentence_break` 1921, `sentence_local_suffix_label` 1933, `is_sentence_break` 1949, `ends_sentence` 1957, snapshot structs 1968-2058, tests 2088+.
- **src/web.rs (1275)** - `DEFAULT_USER_AGENT` 20, `DEFAULT_HOSTS` 22, `DEFAULT_SEEDS` 23, `CrawlConfig` 28, `CrawlReport` 75, `Frontier` 96, `RobotsRules` 115 (`parse` 119, `is_allowed` 192), `host_allowed` 254, `is_article_link` 271, `SKIP` 283, `find_tag_end` 296, **`extract_text` 321** (HTML strip; now strips navbox/sidebar/references/catlinks boilerplate + truncates at See also/Notes/References/External links), `truncate_trailing_sections` 405, `skip_boilerplate_block` 446, `skip_block_tag` 522, `is_block_tag` 544, `collapse_whitespace` 552, `decode_entities` 586, `href_of_tag` 633, `extract_links` 684, `fnv1a64` ~742, `write_corpus_page` ~766, `crawl` 778, `crawl_controlled` 784, `over_high_water` 800, `prune_if_over_high_water` 811, `crawl_with` 837, `fetch_robots` 1039, **`fetch_page` 1050**, tests 1093+.
- **src/server.rs (1613)** - `Assets` 35, `Job` 38 (`snapshot` 65), `AppState` 84, `COGNITIVE_REFRESH_COOLDOWN` 117, `CognitiveSignature` 122, `CognitiveCounters` 128, `compute_cognitive_counters` 137, `AppState::new` 167, `cognitive_counters` 194, `maybe_spawn_cognitive_refresh` 206, `replace_engine` 290, `invalidate_cognitive_cache` 302, `autosave_current` 307, `model_path` 319, `sanitize_model_name` 332, request/response structs 359-527, `router` 542, handlers: `index` 578, `static_handler` 590, `status` 624, `train` 654, `think` 699, `standing` 741, `analogy` 754, `analogy_index` 767, `generate` 821, `abduct` 845, `consolidate` 865, `dream` 882, `prune` 908 (compacts ctx nodes first), `save` 938, `load` 950, `crawl_endpoint` 1013, `list_models` 1094, `new_model` 1119, `open_model` 1139, `rename_model` 1164, `delete_model` 1189, `job_status` 1235, `job_pause` 1246, `job_resume` 1260, `job_stop` 1274, `train_start` 1294, `crawl_start` 1365, `graph` 1408, `node` 1474, `ws_handler` 1528, `ws_loop` 1535, `serve` 1603. Helpers: `host_of_url` 970, `crawl_config_from` 978, `model_info` 1059, `job_active` 1209, `job_guard` 1219.
- **src/roles.rs (540)** - `StructuralRole` 23, glue/content threshold consts 47-69, `TokenStats` 73, `branching_entropy_millibits` 106, `log2_scaled16` 133, `token_stats` 157, `last_label_token` 244, `RoleTable` 257 (`build` 267, `classify` 305), `role_of_token` 351, `TokenRoles` 367 (`build` 373, `role` 384, `is_glue` 392, `is_content_anchor` 397, `is_content` 404), tests 500+.
- **src/subword.rs (919)** - `NGRAM_SIZE=3` 31, `FULL_TOKEN_WEIGHT=3` 33, `subword_cache` 45, `cache_lookup` 49, `cache_insert` 61, `cache_bytes` 73, `char_ngrams` 98, `subword_vector` 120, `blend_with_neighbours` 145, `subword_similarity_permille` 162, `nearest_by_subword` 171, anaphora consts 200-246, `AntecedentKind` 251, `mention_kind` 261, `AnaphoraProfile` 284, `is_anaphora` 369, `preferred_antecedent` 382, `AnaphoraTable` 400, `detect_anaphora` 471, `CorefRegister` 648, `is_condition_opener` 729, `ConditionScope` 738, `is_content_token` 761, `is_content_token_roles` 773, `sentence_condition_scope` 781, `trailing_sentence` 805, tests 819+.
- **src/consolidate.rs (585)** - `CLUSTER_SIMILARITY_PERMILLE=500` 22, `CLUSTER_JACCARD_PERMILLE=400` 25, `CLUSTER_CENTROID_PERMILLE=600` 29, `MIN_SIGNATURE_SIZE=2` 31, `MAX_CLUSTERS_PER_LEVEL=64` 33, `level_name` 37, `ConsolidationReport` 47, `jaccard_permille` 53, `overlap_permille` 63, `signature` 81, `consolidate_concepts` 117, `consolidate_level` 152, `centroid_similarity` 245, `bundle_children` 257, `cluster_label` 271, `has_supernode_for` 291, `supernode_levels` 299, `consolidate_relations` 317, `shared_neighbours` 378, `AbductionReport` 391, `abduct_gaps` 411, tests 523+.
- **src/analogy.rs (1412)** - `bind` 20, `unbind` 29, `role_vector` 37, `encode_fact` 42, `slot_probe` 59, `confidence_permille` 68, `MIN_ANALOGY_CONFIDENCE_PERMILLE=150` 83, `analogy_is_significant` 87, `AnalogyResult` 92, `decode_slot` 101, `solve_analogy` 122, `relation_vector` 166, `transfer` 182, `Triple` 214, `is_content_word` 231, `is_content_in` 237, `RELATIONAL_BRIDGE_MIN_PAIRS=2` 246, `BridgeTable` 251, `discover_relational_bridges` 303, `label_tokens` 425, `extract_triples` 455, `extract_triples_with_bridges` 465, `extract_triples_from_window` 547, `StructureMap` 600, `map_structures` 627, `Invention` 689, `invent` 703, `invent_from_graph` 747, `AnalogyProvenance` 813, `MetaTransformation` 833, `IndexedAnalogy` 848, `AnalogyIndex` 861 (`new` 870, `extract_meta_transformations` 912, `predict_meta` 1011, `insert` 1094, `from_graph` 1113, `from_triples` 1122, `closest_transform` 1132, `predict` 1152), tests 1222+.
- **src/discourse.rs (656)** - `SlotRole` 34, `SyntaxFrame` 60, `DiscoursePlan` 87, `TripleTemplate` 108, `is_content_eff` 132, `is_glue_eff` 142, `frame_for_sentence` 164, `frame_for_sentence_with_roles` 175, `split_sentences` 262, `sentence_realises` 280, `DiscourseModel` 295, `remember_role_token` 319, `observe_frame` 337, `observe_template` 350, `extract_discourse` 390, `extract_discourse_with_bridges` 402, `fill_frame` 515, `generate` 533, tests 560+.
- **src/reason.rs (~1480)** - `SYNTHETIC_WEIGHT_CAP=1` 16, `PROPAGATION_WEIGHT_CAP=64` 18, `ThinkConfig` 21, `HopTrace` 47, `ThoughtTrace` 59, `cleanup_radius` 77, `WorkingMemory` 89, `cleanup` 110, `Engine` 165 (`new` 170, `train_text` 187, `with_graph` 179, `with_cognitive` 200, `prewarm_cognitive` 220, `verified_triples` 225, `discourse_templates` 230, `is_glue_token` 232, `without_glue_candidates` ~250, `distributional_neighbours` 281, `continuation_frontier` 306, `resolve_oov_tokens` 336, `prompt_tokens` 363), `context_vector`, `sentence_context_vector`, `best_context_node`, `token_candidates`, `system1_candidates`, `system2_candidates`, `synthesize_from_discourse`, `node_label`, `pick_token`, `dream`, `analogy`, `is_question`, `parse_question`, `answer_question`, `answer_topological`, `answer_with_family` (yes/no verification reads cached triples via `with_cognitive`), `has_exact_context`, `think`, `join_tokens`, `template_extends_prompt`, `tpl_prefers`, tests. Cognitive cache field on `Engine` at ~170; `answer_question` topology branches use `with_cognitive` instead of per-question `extract_triples`.
- **src/persist.rs (675)** - `HSG_MAGIC` 26, `STATE_MAGIC` 30, `HSG_VERSION=3` 31, `PersistError` 39, `SnapshotHeader` 73, `supported_version` 129, **`save_hsg` 140**, `load_hsg` 223, `load_hsg_raw` 267, `load_raw_words` 299, `encode_state_trailer` 348, `split_state_trailer` 360, `GraphSnapshotRaw` 385, `into_snapshot` 423, `decode_header` 472, `read_header` 486, `ColdStore` 509, tests 579+.
- **src/lsh.rs (368)** - `DEFAULT_TABLES=16` 12, `DEFAULT_SAMPLES=12` 13, `DEFAULT_BUCKETS` 14, `MAX_BUCKET_PROBE=32` 25, `IdentityHasher` 29, `LshIndex` 47 (`insert` 77, `candidates` 91, `estimated_bytes` 119, `compact` 138, `rebuild` 155), `TokenLshIndex` 188 (`LINEAR_FALLBACK_MAX=4096` 200, `MAX_CANDIDATES=512` 202, `insert` 218, `candidates` 234, `needs_linear_fallback` 251), tests 265+.
- **src/memory.rs (164)** - `RAM_CEILING_*` 11-15, `bytes_per_*` 19-34, `PRUNE_HIGH_WATER_PERMILLE=900` 39, `over_high_water` 42, `RamCeiling` 47, `MemoryMonitor` 81 (`new` 87, `ceiling` 94, `sample_rss` 103, `over_ceiling` 118), tests 128+.
- Other files: `dream.rs`, `hypervector.rs`, `ingest.rs`, `job.rs`, `lib.rs`, `main.rs`, `standing.rs`, `starter.rs`, `symbolic.rs`, `tokenizer.rs` (not mapped above; read directly when needed).
- Tests: `tests/milestone1..11.rs` (no milestone10). Full suite baseline: 183 tests (91 lib + 92 integration).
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
- **Grounded discourse synthesis + emergent glue blocking is DONE** (module C
  of milestone11, plus `src/cognition.rs`):
  - `src/cognition.rs` (new): `CognitiveIndex<WORDS>` caches verified triples,
    triple-coupled discourse templates, and analogy transforms, keyed by
    `(node_count, edge_count)` (`is_stale`). `MAX_COGNITIVE_TRIPLES` caps the
    triple scan.
  - `src/reason.rs`: `Engine` now owns `cognitive: parking_lot::RwLock<Option<CognitiveIndex>>`
    with `with_cognitive` (lazy build, transparent rebuild on graph growth),
    `prewarm_cognitive`, `verified_triples`, `discourse_templates`.
  - `think()` order: symbolic -> exact context (`has_exact_context`, which
    resolves OOV tokens first) -> `synthesize_from_discourse` -> candidate loop.
  - `synthesize_from_discourse`: picks a discourse template that extends the
    prompt (`template_extends_prompt`, case-insensitive prefix match ignoring a
    trailing terminator) and returns the continuation plus its source triple;
    the trace hop label is `discourse:subj|rel|obj`.
  - Glue blocking: `is_glue_token`, `without_glue_candidates`,
    `continuation_frontier` (focus = last non-Glue prompt token),
    `resolve_oov_tokens` (OOV -> subword neighbour, needs
    `SUBWORD_NEIGHBOUR_MIN_CONFIDENCE_PERMILLE=80` and a
    `SUBWORD_RESOLVE_MARGIN_PERMILLE=10` lead over the runner-up),
    `distributional_neighbours`. System-1 continuation stops once the extended
    prefix loses its exact context (no word-salad drift); a prompt with no
    grounded successor returns an empty answer.
  - `src/server.rs`: the background cognitive refresh now also calls
    `engine.prewarm_cognitive()` on the same single-flight blocking thread, so
    the first `/api/think` does not pay the index walk.
  - `tests/milestone11.rs` module C (m11_c1..c4): glue/unknown prompt yields no
    word salad, distributional neighbour recovers a typo, discourse synthesis
    is triple-grounded, exact-context continuation never drifts.
  - Full suite: 91 lib + 104 integration = 195 pass (m11 12 tests, incl. C).
- Note: `base_state.json` under
  `C:\Users\ABDULLAH\.openhands\agent-canvas\dev_conversations\<id>\` plus the
  agent-server `/api/conversations/<id>/events/search?body=...` endpoint (auth
  header `X-Session-API-Key: $OPENHANDS_AUTOMATION_API_KEY`) can recover prior
  user messages when context is truncated.

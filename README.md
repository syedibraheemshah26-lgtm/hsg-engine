# HSG-Engine (Holographic Sparse Graph Engine)

Local-first, zero-GPU, non-Transformer AI engine in Rust. Replaces floating-point
matrix multiplication and backpropagation with:

- **Bitwise Hyperdimensional Computing** (`HyperVector<N>`): XOR binding,
  bit-lane `permute`, integer-accumulator majority-vote `bundle`, POPCNT
  Hamming distance. Zero floats in the core loop.
- **Self-growing Hebbian sparse graph**: starts empty, allocates nodes on
  demand, atomic integer edge weights with horizon + provenance tags
  (`Observed` vs `Synthetic`).
- **Bit-Sampling LSH index**: 16 tables x 12 deterministic sampled bits
  (4096 buckets/table), exact Hamming re-rank over candidates.
- **System-2 working memory**: spreading-activation multi-hop reasoning with
  step-role-bound working memory (`thinking_steps` 0..=5).
- **Deterministic symbolic trigger**: exact arithmetic / comparison / sort /
  count via a recursive-descent integer evaluator.
- **Creativity / resonance slider**: `creativity = 0.0` is strict factual
  (no synthetic edges, no bit-jitter, top-1); `> 0.0` unlocks controlled
  bit-jitter and synthetic dream bridges.

## Status

**Milestone 1 complete** — core engine, LSH graph, System-2 reasoning,
symbolic triggers, and acceptance tests.

- Milestone 2: rayon multi-threaded ingestion, recursive AbstractSuperNode
  consolidation, memory-cap pruning + disk spill, `.hsg` persistence.
- Milestone 3: gated Holographic Analogy & Creative Abstraction Layer
  (`dream_cycle()`, synthetic bridges, vector analogies).
- Milestone 4: axum REST/WS server + embedded dark-mode dashboard on :8080.

## Usage

```bash
cargo test                         # 26 tests (21 unit + 5 milestone acceptance)
cargo run --release -- --port 8080
```

One-shot CLI demos:

```bash
cargo run -- --train "Alice owns a red car. Bob owns a blue bike." \
              --prompt "Alice owns a red"
cargo run -- --train "Alice owns a red car. Bob owns a blue bike." \
              --prompt "Alice's car color" --thinking-steps 3
cargo run -- --prompt "12 * 7"
```

## Layout

| File | Purpose |
|---|---|
| `src/hypervector.rs` | `HyperVector<const WORDS: usize>`, HDC algebra, `BitWidth` |
| `src/tokenizer.rs` | Hybrid tokenizer + byte-ngram fallback + deterministic token vectors |
| `src/lsh.rs` | Multi-probe Bit-Sampling Hamming LSH index |
| `src/graph.rs` | `SparseGraph<WORDS>`: neurogenesis, atomic edges, propagation |
| `src/symbolic.rs` | Deterministic arithmetic/comparison/sort/count evaluator |
| `src/reason.rs` | `Engine<WORDS>`: System-1 recall, System-2 hops, creativity gate |
| `tests/milestone1.rs` | Acceptance tests (recall, multi-hop, symbolic, gating) |

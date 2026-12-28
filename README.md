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
- **Embedded dashboard + REST/WS server** (axum): dark-mode UI compiled into
  the binary, live graph stats over WebSocket, REST API for every engine op.
## Status
**Milestones 1-10 complete.**
- Milestone 1: core engine, LSH graph, System-2 reasoning, symbolic triggers,
  acceptance tests.
- Milestone 2: rayon multi-threaded ingestion (deterministic, chunk-boundary
  context + lookahead carried), recursive concept consolidation
  (depth 2..=4 AbstractSuperNodes), memory-cap pruning + cold spill log,
  `.hsg` binary persistence.
- Milestone 3: gated Holographic Analogy & Creative Abstraction Layer —
  role-filler bind/unbind, exact XOR vector analogies, relation transfer,
  and a gated dream cycle that synthesizes capped `Synthetic` bridges between
  structurally equivalent "twin" tokens (never touching observed facts).
- Milestone 4: axum REST/WS server + embedded dark-mode dashboard on :8080.
- Milestone 5: safe, polite, resumable web crawler (`--crawl`) that grows the
  training corpus — allowlisted hosts only, robots.txt-compliant (Disallow /
  Allow / Crawl-delay), per-hop validated redirects, SSRF guard, circuit
  breaker, resumable frontier file, and on-disk corpus + `index.tsv`.
- Milestone 6: chat dashboard with a model library (new / open / rename /
  delete) and background train/crawl jobs with pause, resume and stop.
- Milestone 7: one-button training. **Train now** with no input trains on the
  built-in starter corpus (`src/starter.rs`) and runs consolidate + dream with
  the recommended defaults; advanced options are collapsed behind a toggle.
- Milestone 7 follow-up: context keys are sentence-local, and training also
  indexes the full 8-token window. Short prompts match the node built from
  their own sentence; prompts that span a sentence break use the full window
  so the preceding sentence disambiguates. Co-occurrence no longer crosses a
  number token that absorbed its period (e.g. 8080.). Models trained before
  this change still recall via the legacy fallback.
- Milestone 8 follow-up (model library + measurement):
  - A prompt that already ends a sentence is complete and is not continued
    (previously "Alice owns a red car." matched the `"."` node and answered
    "a city in Rust"); `/api/think` sends a hint explaining why.
  - Model names may contain dots (`default.pre-m7-context`), so every model
    listed from disk opens again by the name it is listed as.
  - Empty models explain themselves: the chat reply and the model list say
    the model needs training instead of showing a blank answer.
  - `.hsg` header v2 records node/edge counts (v1 files still load); the
    model list shows counts and flags empty models.
  - **Model standing** (`--standing`, `/api/standing`, drawer card): measures
    learned associations, recall on the model's own learned prompts, a coarse
    stage (empty / starter / small / medium / large / very large), and a
    clearly-labelled *simulated* dense-model equivalent (assumption printed).
- Milestone 9 (representation, meaning, generation, abduction):
  - **8192-bit vectors**: `BitWidth::Bits8192`, `WORDS = 128` is the default
    width (`--bits 8192`); 1024/2048/4096 legacy widths still load.
  - **Typed relation schemas + temporal epoch**: edges carry a `SchemaMask`
    (`TRANSITIVE`, `SYMMETRIC`, `OWNERSHIP`, `CAUSAL`, `HYPOTHESIS`, `COREF`,
    `CONDITIONAL`) and an epoch; `forward_only()` constrains traversal of
    causal/ownership edges.
  - **Hop-by-hop clean-up memory**: `WorkingMemory::cleanup` snaps the register
    to the nearest *verified* node vector each hop so repeated XOR binds do not
    drift.
  - **Subword n-gram blending** (`src/subword.rs`): token vectors bundle the
    full-token hash with char 3-grams so morphological relatives share bits.
  - **Coreference register + condition-keyed subgraphs**: pronouns resolve to
    the same sentence's recent entities (`COREF` edges); an `If`/`When`/`Unless`
    sentence creates a `cond[if:...]` anchor and tags its edges `CONDITIONAL`.
  - **Analogical invention** (`src/analogy.rs`): `extract_triples`,
    `map_structures`, `invent` propose missing relations as scored
    `Hypothesis` edges; the **holographic analogy index** stores transformation
    vectors `T = A XOR B` and answers `a : ?` by transfer (tagged
    `INFERRED_ANALOGY`).
  - **Disentangled discourse generator** (`src/discourse.rs`): extracts
    `(subject, relation, object)` triples and sentence syntax frames
    (`SUBJ REL DET ADJ OBJ PUNCT`), then fills a frame with fresh payloads;
    deterministic per seed (`--generate <seed>`, `/api/generate`).
  - **Abductive gap detection**: `abduct_gaps` finds missing edges implied by
    a super-node's members and proposes scored `Hypothesis` edges (never
    `Observed`) (`--abduct`, `/api/abduct`).
  - **Persistence v3**: `.hsg` header v3 records the epoch; v1/v2 snapshots
    still load and migrate (edges get `SchemaMask::NONE`, epoch 1).
  - New REST surfaces: `POST /api/analogy/index`, `/api/generate`, `/api/abduct`.
- Milestone 10 (pure systems scaling & unsupervised structural learning):
  - **Topology-driven relation discovery**: relations are discovered from the
    graph's context-node topology (`discover_relational_bridges`, `BridgeTable`)
    instead of a hardcoded verb list. A token is a relation when it bridges at
    least two distinct `(subject, object)` pairs - or heads a phrase (a content
    word followed by a function word and another content word) - so the same
    mechanism works for any language or domain.
  - **Triples from bridges**: `extract_triples` / `extract_triples_with_bridges`
    / `extract_triples_from_window` take maximal windows only (complete clauses
    or terminator-ended sentences), so mid-phrase objects are not extracted.
  - **Topology Q&A fallback**: questions whose relation is not a known lexical
    family fall back to a discovered relation and are verified against the
    discovered triples (`yes` / `no` / retrieved filler).
  - **Relation-role concepts**: `consolidate_relations` clusters entities that
    share a discovered relation into `rel-subj[...]` / `rel-obj[...]` depth-2
    super-nodes, run as part of `consolidate_concepts`.
  - **Scaling**: streaming `.hsg` save (one node/edge encoded at a time,
    byte-identical to the snapshot layout), sort+dedupe LSH candidate pooling,
    and `/api/status` cognitive counters cached with a TTL on a node/edge
    signature (one triple scan feeds both verified triples and the analogy
    index) so polling never re-scans the graph.
  - **Crawl checkpoints & RSS-aware pruning**: long crawls autosave the graph
    every 25 pages via the streaming writer (no snapshot-in-memory spike), and
    the memory estimate now covers LSH buckets, both adjacency lists and
    token/label strings. Between pages, once the footprint (graph + shared
    subword cache) reaches 90% of `--ram-mb`, the crawl autonomously prunes
    low-weight edges and cold context nodes (and compacts the LSH index) down
    to the target before the next fetch. Report counts `checkpoints_written`,
    `auto_prunes`, `auto_pruned_edges`, `auto_pruned_nodes`.
  - 162 tests passing (78 unit + 5 m1 + 8 m2 + 8 m3 + 7 m4 + 6 m5 + 6 m6 +
    11 m7 + 11 m8 + 22 m9).
## Usage
```bash
cargo test                         # 162 tests
cargo run --release -- --serve --port 8080
```
One-shot CLI demos:
```bash
cargo run -- --train "Alice owns a red car. Bob owns a blue bike." \
              --prompt "Alice owns a red"
cargo run -- --train "Alice owns a red car. Bob owns a blue bike." \
              --prompt "Alice's car color" --thinking-steps 3
cargo run -- --prompt "12 * 7"
```
Milestone 2 flags:
```bash
cargo run --release -- --train corpus.txt --threads 8 --chunk 4096 \
    --consolidate --save model.hsg
cargo run --release -- --load model.hsg --ram-mb 256 --prune-percent 50 \
    --prompt "Alice owns a red"
```
Milestone 3 flags:
```bash
cargo run -- --train corpus.txt --dream --dream-bridges 64
cargo run -- --train corpus.txt --analogy "Alice,Alice,Alice"
cargo run -- --train corpus.txt --prompt "Alice owns a red" \
    --thinking-steps 3 --creativity 800
```
Milestone 4 — dashboard + API:
```bash
# start the server (dashboard at http://127.0.0.1:8080)
cargo run --release -- --serve --port 8080
# preload a corpus and serve
cargo run --release -- --train corpus.txt --serve --port 8080
```
| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | embedded dark-mode dashboard |
| `/api/status` | GET | nodes/edges/depth/bytes/RSS/label/uptime |
| `/api/standing` | GET | model standing: learned associations, recall probe, stage, simulated dense equivalent (with its assumption) |
| `/api/train` | POST | `{text|file, threads, chunk, consolidate, dream}` |
| `/api/think` | POST | `{prompt, thinking_steps, creativity, max_tokens}` -> answer + trace |
| `/api/analogy` | POST | `{a,b,c}` -> `a : b :: c : ?` |
| `/api/consolidate` | POST | recursive super-node consolidation |
| `/api/dream` | POST | `{max_bridges, twin_overlap_permille}` |
| `/api/prune` | POST | `{percent_of_ceiling | target_bytes}` |
| `/api/save` | POST | `{path, label}` -> `.hsg` snapshot |
| `/api/load` | POST | `{path}` -> swap in a loaded graph |
| `/api/crawl` | POST | `{seeds, allowed_hosts, max_pages, max_depth, delay_ms, frontier_path, corpus_dir}` -> crawl + train |
| `/api/models` | GET | list `.hsg` models in `--models-dir` + the currently open one |
| `/api/models/new` | POST | `{name}` -> create an empty model and open it |
| `/api/models/open` | POST | `{name}` -> load a model and swap the live graph |
| `/api/models/rename` | POST | `{name, new_name}` -> rename the model file |
| `/api/models/delete` | POST | `{name}` -> delete a model file (not `default`) |
| `/api/train/start` | POST | `{text|file, threads, chunk, consolidate, dream}` -> start a background training job. An empty body trains on the built-in starter corpus with `consolidate` + `dream` on |
| `/api/crawl/start` | POST | same body as `/api/crawl` -> start a background crawl job |
| `/api/job` | GET | active/last job: `{id, kind, phase, progress:{done,total}, message, result}` |
| `/api/job/pause` | POST | pause the running job (it blocks between chunks/pages) |
| `/api/job/resume` | POST | resume a paused job |
| `/api/job/stop` | POST | stop the job early (partial progress kept and autosaved) |
| `/api/graph` | GET | `?limit=&depth=&token=&allow_synthetic=` node/edge sample |
| `/api/node` | GET | `?token=<node id>` node + incoming/outgoing edges |
| `/ws` | WS | streams `{type:"stats",...}` frames; accepts `ping`/`status` |
Milestone 5 — grow the corpus from the web:

```bash
# polite crawl of Wikipedia contents pages, training as it goes
cargo run --release -- --crawl --crawl-pages 25 --crawl-depth 2 \
    --crawl-delay-ms 1000 --crawl-state frontier.json --corpus-dir corpus/ \
    --save model.hsg

# resume where the last run stopped (visited set + queue persist in frontier.json)
cargo run --release -- --load model.hsg --crawl --crawl-state frontier.json \
    --corpus-dir corpus/ --save model.hsg

# narrow to one article's neighbourhood
cargo run --release -- --crawl \
    --crawl-seeds https://en.wikipedia.org/wiki/Photosynthesis \
    --crawl-pages 3 --crawl-depth 1
```

Crawl flags: `--crawl`, `--crawl-seeds`, `--crawl-hosts`, `--crawl-pages`,
`--crawl-depth`, `--crawl-delay-ms`, `--crawl-state`, `--corpus-dir`.

Safety properties (defaults, all enforced in `src/web.rs`):

- **Allowlist only** — default `en.wikipedia.org`; off-list hosts, IP
  literals, `localhost`, `.local`, `.internal`, and non-http(s) schemes are
  refused before any request.
- **robots.txt** — fetched and cached per host; `Disallow`/`Allow` use
  longest-match, `Crawl-delay` raises the politeness floor.
- **Manual redirects** — each hop is re-validated against the allowlist
  (max 5 hops); no off-list redirect following.
- **Politeness** — per-host delay `max(--crawl-delay-ms, robots Crawl-delay)`.
- **Bounded** — `--crawl-pages`, `--crawl-depth`, links per page, page byte
  cap, unsupported content types skipped, circuit breaker after N failures.
- **Resumable** — frontier JSON (`visited` + `queue`) plus optional corpus
  dir (`<hash>.txt` + `index.tsv`) so the dataset grows across runs.
- **Read-only** — GET only, no cookies, no script execution, no POST bodies.
- **Checkpointed & memory-guarded** — autosaves the model every 25 crawled
  pages and prunes low-weight edges / cold nodes between pages when the
  footprint reaches 90% of `--ram-mb`.

## The `hsg` shortcut

One-time setup on Windows, from the repo root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-hsg.ps1
```

Run it from the repo root. It writes `hsg.cmd` into `%USERPROFILE%\.cargo\bin`
(already on your PATH, so it works in shells you already have open) pointing at
`scripts\hsg.ps1`, and removes any older `hsg.cmd` it finds elsewhere. After that:

```powershell
hsg                # pull latest, rebuild, serve http://127.0.0.1:8080
hsg -Port 8099     # different port
hsg -Model physics # open a named model
hsg -NoPull        # skip the git pull
hsg -NoOpen        # don't open a browser
```

What `hsg` does each run: `git pull --ff-only` on the repo, `cargo build
--release` (a no-op takes ~1s when nothing changed), then
`hsg-engine --serve --port <port> --models-dir models`. If a server is already
answering on that port it just prints the URL and opens it; if the pull brought
new commits it restarts that server so the update is picked up. Ctrl+C stops it.

## Dashboard (friendly UI)

```bash
# open the dashboard; it resumes models/<model>.hsg if it exists
cargo run --release -- --serve --port 8080 --models-dir models --model default
```

- **Chat-style page** — one prompt box, one answer box. `think` (0-5) and
  `creativity` (0-1000) are small inputs beside it; no tabs to hunt through.
- **Live stats bar** — nodes, edges, words, observed/dreamt edges, model size
  and RAM, refreshed from `/api/status` and the `/ws` stream.
- **One-click training** — press **Train now** in the header (or the drawer
  button). With no input it trains on the built-in starter corpus and runs
  consolidate + dream; paste text or give a file only if you want your own
  data. The *Train / Crawl* drawer starts background jobs;
  a progress bar at the top has **Pause / Resume / Stop**. Partial progress is
  kept and the model autosaves when a job ends.
- **Model library (sidebar)** — `+ New model` creates a fresh `.hsg`; click a
  model to open it, `rename` to rename, `×` to delete. Models live in
  `--models-dir` (default `models/`), so you choose where they are stored.
- **Explore card** — analogy solver, consolidate, dream, prune.
- **Model standing card** — measures the open model: learned associations,
  recall on its own learned prompts, a coarse stage, and a clearly-labelled
  *simulated* dense equivalent. Same data from the CLI:
  `cargo run --release -- --load models/default.hsg --standing`.
- **Empty models are labelled** — the sidebar marks them "empty — needs
  training", and opening one (or asking it something) explains what to do
  instead of returning a blank answer.

## Layout
| File | Purpose |
|---|---|
| `src/hypervector.rs` | `HyperVector<const WORDS: usize>`, HDC algebra, `BitWidth` |
| `src/tokenizer.rs` | Hybrid tokenizer + byte-ngram fallback + deterministic token vectors |
| `src/lsh.rs` | Multi-probe Bit-Sampling Hamming LSH index |
| `src/graph.rs` | `SparseGraph<WORDS>`: neurogenesis, atomic edges, propagation, prune, snapshots |
| `src/symbolic.rs` | Deterministic arithmetic/comparison/sort/count evaluator |
| `src/reason.rs` | `Engine<WORDS>`: System-1 recall, System-2 hops, creativity gate |
| `src/ingest.rs` | Rayon parallel ingestion pipeline + throughput meter |
| `src/consolidate.rs` | Recursive concept super-node consolidation (depth 2..=4) |
| `src/memory.rs` | RAM ceiling monitor (sysinfo RSS) + node/edge byte estimates |
| `src/persist.rs` | `.hsg` binary save/load + cold-edge spill log |
| `src/analogy.rs` | HDC role-filler bind/unbind, XOR vector analogies, relation transfer, analogical invention + holographic analogy index |
| `src/dream.rs` | Gated dream cycle: synthetic bridges between structural twins |
| `src/server.rs` | axum router: REST `/api/*`, WebSocket `/ws`, embedded assets, model library, job control |
| `src/job.rs` | shared pause/resume/stop + progress primitives for background jobs |
| `src/starter.rs` | built-in starter corpus used when training with no input |
| `src/standing.rs` | model standing: learned-association count, recall probe, stage, simulated dense equivalent |
| `src/web.rs` | safe polite crawler: robots.txt, allowlist, SSRF guard, HTML extraction, frontier |
| `src/subword.rs` | char n-gram vector blending, coreference register, condition-scope keys |
| `src/discourse.rs` | disentangled discourse generator: syntax frames + concept payloads |
| `tests/milestone9.rs` | M9 acceptance tests (8192-bit, schemas/epoch, clean-up, subword/coref/scopes, analogy index, discourse, abduction, v3) |
| `tests/milestone5.rs` | M5 acceptance tests (safety defaults, robots, extraction, links, resume) |
| `tests/milestone6.rs` | M6 acceptance tests (model library, background jobs, pause/stop) |
| `tests/milestone7.rs` | M7 acceptance tests (one-click training on the starter corpus, default consolidate/dream) |
| `tests/milestone8.rs` | M8 acceptance tests (dotted model names, empty-model hints, counts, v1 compat, standing) |
| `assets/index.html` | dark-mode dashboard (embedded via rust-embed) |
| `scripts/hsg.ps1` | `hsg` launcher: pull, build, serve |
| `scripts/install-hsg.ps1` | one-time installer that puts `hsg` on PATH |
| `tests/milestone1.rs` | M1 acceptance tests (recall, multi-hop, symbolic, gating) |
| `tests/milestone2.rs` | M2 acceptance tests (parallel, consolidate, prune, persistence) |
| `tests/milestone3.rs` | M3 acceptance tests (dream gating, bind/unbind, analogies) |
| `tests/milestone4.rs` | M4 acceptance tests (dashboard, REST surface, WS, save/load) |
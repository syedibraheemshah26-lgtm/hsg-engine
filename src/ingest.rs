//! Multi-threaded (rayon) ingestion pipeline.
//!
//! Large corpora are tokenized, split into contiguous chunks with a carried
//! context window, and trained in parallel across rayon worker threads. The
//! graph is lock-free at the hot path (DashMap shards + atomic edge counters),
//! so concurrent chunk training is safe and deterministic:
//!
//!   - chunks are *contiguous* in the corpus, carrying the preceding
//!     `CONTEXT_WINDOW` tokens so context nodes at chunk boundaries match the
//!     sequential single-threaded result,
//!   - all edge weights are integer atomics, so order of addition is irrelevant.

use crate::graph::{CONTEXT_WINDOW, COOCCURRENCE_WINDOW, SparseGraph};
use crate::tokenizer::{TokenKind, Tokenizer};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Minimum tokens per rayon chunk; below this, parallelism is not worthwhile.
pub const MIN_CHUNK_TOKENS: usize = 256;

#[derive(Clone, Debug)]
pub struct IngestConfig {
    /// Parallelism degree; 0 = rayon default (num_cpus).
    pub threads: usize,
    /// Tokens per chunk (>= MIN_CHUNK_TOKENS).
    pub chunk_tokens: usize,
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self {
            threads: 0,
            chunk_tokens: 2048,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct IngestReport {
    pub tokens: usize,
    pub chunks: usize,
    pub threads_used: usize,
    pub nodes_after: usize,
    pub edges_after: usize,
    pub elapsed_ms: u128,
}

/// Tokenize to the engine's token stream (whitespace removed).
pub fn tokenize_stream(text: &str) -> Vec<String> {
    Tokenizer::tokenize(text)
        .into_iter()
        .filter(|t| t.kind != TokenKind::Whitespace)
        .map(|t| t.text)
        .collect()
}

/// Train a token stream across rayon workers.
///
/// Each chunk's `prior_context` is a slice of the previous `CONTEXT_WINDOW`
/// tokens (borrowed from the shared corpus), so the chunk's first tokens see
/// the same rolling context as a sequential pass.
pub fn ingest_tokens<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    tokens: &[String],
    cfg: &IngestConfig,
) -> IngestReport {
    let start = std::time::Instant::now();
    let chunk_len = cfg.chunk_tokens.max(MIN_CHUNK_TOKENS);
    // Each ingested document advances the temporal epoch. The state pass below
    // runs after training so it sees the same token nodes the graph created.
    graph.tick_epoch();

    let build_pool = || {
        if cfg.threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(cfg.threads)
                .build()
                .expect("build rayon pool")
        } else {
            rayon::ThreadPoolBuilder::new().build().expect("build rayon pool")
        }
    };

    let ranges: Vec<(usize, usize)> = (0..tokens.len())
        .step_by(chunk_len)
        .map(|s| (s, (s + chunk_len).min(tokens.len())))
        .collect();

    let threads_used = if cfg.threads > 0 {
        cfg.threads
    } else {
        rayon::current_num_threads()
    };

    if ranges.len() <= 1 {
        // Small input: single-threaded is faster and avoids pool overhead.
        for &(s, e) in &ranges {
            let prior_start = s.saturating_sub(CONTEXT_WINDOW);
            let lookahead_end = (e + COOCCURRENCE_WINDOW - 1).min(tokens.len());
            graph.train_chunk(&tokens[s..e], &tokens[prior_start..s], &tokens[e..lookahead_end]);
        }
    } else {
        let pool = build_pool();
        pool.install(|| {
            ranges.par_iter().for_each(|&(s, e)| {
                let prior_start = s.saturating_sub(CONTEXT_WINDOW);
                let lookahead_end = (e + COOCCURRENCE_WINDOW - 1).min(tokens.len());
                graph.train_chunk(&tokens[s..e], &tokens[prior_start..s], &tokens[e..lookahead_end]);
            });
        });
    }

    // Exclusive-state pass over the full stream (deterministic, after training).
    graph.record_states_from_tokens(tokens);
    // Emergent coreference post-pass over the full stream.
    graph.record_coref_from_tokens(tokens);

    IngestReport {
        tokens: tokens.len(),
        chunks: ranges.len(),
        threads_used,
        nodes_after: graph.node_count(),
        edges_after: graph.edge_count(),
        elapsed_ms: start.elapsed().as_millis(),
    }
}

/// Tokenize + ingest plain text in one call.
pub fn ingest_text<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    text: &str,
    cfg: &IngestConfig,
) -> IngestReport {
    let tokens = tokenize_stream(text);
    ingest_tokens(graph, &tokens, cfg)
}

/// Like [`ingest_tokens`] but polls a [`Control`] between chunks so a long
/// training run can be paused or stopped without losing progress.
/// Returns `true` when the run was stopped early (paused runs finish).
pub fn ingest_tokens_controlled<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    tokens: &[String],
    cfg: &IngestConfig,
    ctl: &crate::job::Control,
) -> (IngestReport, bool) {
    let start = std::time::Instant::now();
    let chunk_len = cfg.chunk_tokens.max(MIN_CHUNK_TOKENS);
    let ranges: Vec<(usize, usize)> = (0..tokens.len())
        .step_by(chunk_len)
        .map(|s| (s, (s + chunk_len).min(tokens.len())))
        .collect();
    ctl.set_total(tokens.len() as u64);
    graph.tick_epoch();
    let threads_used = if cfg.threads > 0 {
        cfg.threads
    } else {
        rayon::current_num_threads()
    };
    let mut stopped = false;
    for &(s, e) in &ranges {
        if ctl.wait_if_paused() {
            stopped = true;
            break;
        }
        let prior_start = s.saturating_sub(CONTEXT_WINDOW);
        let lookahead_end = (e + COOCCURRENCE_WINDOW - 1).min(tokens.len());
        graph.train_chunk(&tokens[s..e], &tokens[prior_start..s], &tokens[e..lookahead_end]);
        ctl.add((e - s) as u64);
    }
    let done = ctl.progress().0 as usize;
    // The consumed portion of the stream is the first `done` tokens; run the
    // exclusive-state pass over exactly that prefix.
    graph.record_states_from_tokens(&tokens[..done.min(tokens.len())]);
    // Emergent coreference post-pass over the consumed prefix.
    graph.record_coref_from_tokens(&tokens[..done.min(tokens.len())]);
    (
        IngestReport {
            tokens: done,
            chunks: ranges.len(),
            threads_used,
            nodes_after: graph.node_count(),
            edges_after: graph.edge_count(),
            elapsed_ms: start.elapsed().as_millis(),
        },
        stopped,
    )
}

/// Tokenize + ingest plain text with pause/stop support.
pub fn ingest_text_controlled<const WORDS: usize>(
    graph: &SparseGraph<WORDS>,
    text: &str,
    cfg: &IngestConfig,
    ctl: &crate::job::Control,
) -> (IngestReport, bool) {
    let tokens = tokenize_stream(text);
    ingest_tokens_controlled(graph, &tokens, cfg, ctl)
}

/// Streaming ingestion helper: feeds text line-by-line, counting tokens/sec
/// for the UI telemetry header. Uses a shared atomic counter so multiple
/// producers can report into one throughput metric.
pub struct ThroughputMeter {
    tokens: AtomicU64,
    start: std::time::Instant,
}

impl ThroughputMeter {
    pub fn new() -> Self {
        Self {
            tokens: AtomicU64::new(0),
            start: std::time::Instant::now(),
        }
    }

    pub fn add(&self, n: u64) {
        self.tokens.fetch_add(n, Ordering::Relaxed);
    }

    pub fn tokens(&self) -> u64 {
        self.tokens.load(Ordering::Relaxed)
    }

    pub fn tokens_per_sec(&self) -> u64 {
        let ms = self.start.elapsed().as_millis() as u64;
        if ms == 0 {
            return 0;
        }
        (self.tokens() * 1000) / ms
    }
}

impl Default for ThroughputMeter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_corpus(reps: usize) -> String {
        let mut s = String::new();
        for i in 0..reps {
            s.push_str(&format!(
                "Alice owns a red car. Bob owns a blue bike. Carol owns a green boat. \
                 Row {i}: the quick brown fox jumps over the lazy dog.\n"
            ));
        }
        s
    }

    #[test]
    fn parallel_ingest_matches_sequential_token_coverage() {
        let corpus = build_corpus(60);
        let cfg = IngestConfig { threads: 4, chunk_tokens: MIN_CHUNK_TOKENS };

        let parallel = SparseGraph::<32>::new(21);
        let pr = ingest_text(&parallel, &corpus, &cfg);
        assert!(pr.chunks > 1, "corpus should split into chunks");

        let sequential = SparseGraph::<32>::new(21);
        let toks = tokenize_stream(&corpus);
        sequential.train_tokens(&toks);

        // Same token vocabulary regardless of chunking.
        assert_eq!(parallel.token_map.len(), sequential.token_map.len());
        // All tokens observed in the corpus exist in both.
        assert!(parallel.token_map.contains_key("Alice"));
        assert!(parallel.token_map.contains_key("dog"));
        // Edge counts should match closely; chunk boundaries don't drop the
        // in-chunk context edges because prior_context is carried.
        assert_eq!(parallel.edge_count(), sequential.edge_count(), "edge sets must match");
    }

    #[test]
    fn small_input_runs_single_threaded() {
        let g = SparseGraph::<32>::new(22);
        let report = ingest_text(&g, "tiny input here", &IngestConfig::default());
        assert_eq!(report.chunks, 1);
        assert!(report.nodes_after > 0);
    }

    #[test]
    fn throughput_meter_counts() {
        let m = ThroughputMeter::new();
        m.add(1000);
        m.add(500);
        assert_eq!(m.tokens(), 1500);

    }
}


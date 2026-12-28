//! Model standing: measure a model against its own learned associations and
//! place it on a scale, including a clearly-labelled *simulated* dense-model
//! equivalent.
//!
//! Nothing here is a capability benchmark. HSG-Engine is not a Transformer:
//! it stores explicit context -> token associations and recalls them exactly.
//! The simulated dense equivalent is an order-of-magnitude illustration built
//! from the measured number of learned associations and a documented
//! assumption (`PARAMS_PER_ASSOCIATION`); it is NOT a claim that the model
//! performs like a dense model of that parameter count.

use crate::graph::{EdgeType, Horizon};
use crate::reason::{join_tokens, Engine, ThinkConfig};
use crate::tokenizer::{TokenKind, Tokenizer};
use serde::Serialize;

/// Maximum number of learned associations probed for recall.
pub const PROBE_LIMIT: usize = 200;
/// A probe needs at least this many prompt tokens to also test a short prompt.
pub const PROBE_MIN_TOKENS: usize = 3;
/// Illustrative only: dense parameters assumed to encode one stored
/// association. Chosen so the estimate is a round, readable order of magnitude.
pub const PARAMS_PER_ASSOCIATION: u64 = 1_000;
/// Bytes per dense parameter used for the "same memory footprint" estimate
/// (FP16).
pub const DENSE_BYTES_PER_PARAM: u64 = 2;

#[derive(Clone, Debug, Serialize)]
pub struct Stage {
    pub level: u8,
    pub name: &'static str,
    pub note: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct StandingReport {
    pub bits: usize,
    pub nodes: usize,
    pub edges: usize,
    pub tokens: usize,
    /// Sum of observed context -> token edge weights: the measured size of
    /// the model's associative memory, in single-token predictions.
    pub learned_associations: u64,
    pub memory_bytes: u64,
    pub context_nodes: usize,
    /// Super-node hierarchy counts at depths 2, 3, 4 (Category, Domain, Archetype).
    pub hierarchy_levels: [usize; 3],
    /// Number of labeled context nodes probed (0 for models saved before
    /// context labels existed - retrain to enable the recall probe).
    pub probe_total: usize,
    /// Probes whose greedy first token equals the node's strongest learned
    /// successor.
    pub probe_exact: usize,
    /// Probes with a short (2-token) prompt that still resolves to the same
    /// learned successor.
    pub probe_short_total: usize,
    pub probe_short_hit: usize,
    /// `probe_exact / probe_total` in permille (0 when nothing was probed).
    pub recall_permille: u32,
    pub short_recall_permille: u32,
    /// Simulated dense equivalent: `learned_associations * PARAMS_PER_ASSOCIATION`.
    pub simulated_dense_params: u64,
    /// Simulated dense equivalent using the same memory footprint at FP16.
    pub same_footprint_params: u64,
    /// Order-of-magnitude class of `simulated_dense_params`.
    pub simulated_dense_class: &'static str,
    pub stage: Stage,
    pub assumption: String,
    pub disclaimer: &'static str,
}

/// Placement on a coarse learning scale, from measured graph size only.
pub fn stage_for(nodes: usize, associations: u64) -> Stage {
    if nodes == 0 {
        return Stage {
            level: 0,
            name: "empty",
            note: "no text learned yet - press Train now or paste text",
        };
    }
    match associations {
        0..=999 => Stage {
            level: 1,
            name: "starter",
            note: "a handful of sentences (the built-in corpus and a bit more)",
        },
        1_000..=9_999 => Stage {
            level: 2,
            name: "small",
            note: "a short article's worth of associations",
        },
        10_000..=99_999 => Stage {
            level: 3,
            name: "medium",
            note: "a book's worth of associations",
        },
        100_000..=999_999 => Stage {
            level: 4,
            name: "large",
            note: "a library's worth of associations",
        },
        _ => Stage {
            level: 5,
            name: "very large",
            note: "a corpus-scale associative memory",
        },
    }
}

fn class_for_params(params: u64) -> &'static str {
    match params {
        0..=999_999 => "tiny (far below any modern LLM)",
        1_000_000..=99_999_999 => "small research-scale",
        100_000_000..=999_999_999 => "sub-1B class",
        1_000_000_000..=9_999_999_999 => "1-10B class",
        10_000_000_000..=99_999_999_999 => "10-100B class",
        _ => "100B+ class",
    }
}

fn tokens_of(text: &str) -> Vec<String> {
    Tokenizer::tokenize(text)
        .into_iter()
        .filter(|t| t.kind != TokenKind::Whitespace)
        .map(|t| t.text)
        .collect()
}

fn permille(hit: usize, total: usize) -> u32 {
    if total == 0 {
        0
    } else {
        ((hit * 1000) / total) as u32
    }
}

/// A labeled context node (`ctx[...]`) paired with its strongest observed
/// token successor.
struct Probe {
    prompt: String,
    short_prompt: Option<String>,
    expected: String,
}

fn collect_probes<const WORDS: usize>(engine: &Engine<WORDS>) -> Vec<Probe> {
    let g = &engine.graph;
    // Deterministic: sort candidate context nodes by id, then cap.
    let mut ids: Vec<u32> = g
        .nodes
        .iter()
        .filter(|n| n.depth == 1 && n.label.is_some())
        .map(|n| n.id)
        .collect();
    ids.sort_unstable();

    let mut probes = Vec::new();
    for id in ids {
        if probes.len() >= PROBE_LIMIT {
            break;
        }
        let Some(node) = g.nodes.get(&id) else {
            continue;
        };
        let Some(label) = node.label.clone() else {
            continue;
        };
        let Some(inner) = label.strip_prefix("ctx[").and_then(|s| s.strip_suffix(']')) else {
            continue;
        };
        let prompt_toks = tokens_of(inner);
        if prompt_toks.is_empty() {
            continue;
        }
        // Strongest observed token successor (tie-break: lower node id).
        let mut best: Option<(u32, u32)> = None; // (weight, token node id)
        for nb in g.outgoing(id, false) {
            if nb.edge_type != EdgeType::Observed || nb.horizon != Horizon::Immediate {
                continue;
            }
            let is_token = g
                .nodes
                .get(&nb.node)
                .map(|n| n.depth == 0 && n.token.is_some())
                .unwrap_or(false);
            if !is_token {
                continue;
            }
            let better = match best {
                None => true,
                Some((w, nid)) => nb.weight > w || (nb.weight == w && nb.node < nid),
            };
            if better {
                best = Some((nb.weight, nb.node));
            }
        }
        let Some((_, expected_id)) = best else {
            continue;
        };
        let Some(expected) = g.nodes.get(&expected_id).and_then(|n| n.token.clone()) else {
            continue;
        };
        let short_prompt = if prompt_toks.len() >= PROBE_MIN_TOKENS {
            Some(join_tokens(&prompt_toks[prompt_toks.len() - 2..]))
        } else {
            None
        };
        probes.push(Probe {
            prompt: join_tokens(&prompt_toks),
            short_prompt,
            expected,
        });
    }
    probes
}

fn first_token(answer: &str) -> Option<String> {
    tokens_of(answer).into_iter().next()
}

/// Measure `engine` against its own learned associations.
pub fn measure<const WORDS: usize>(engine: &Engine<WORDS>) -> StandingReport {
    let g = &engine.graph;
    let nodes = g.node_count();
    let edges = g.edge_count();
    let tokens = g.token_map.len();
    let learned_associations = g.learned_transitions();
    let memory_bytes = g.estimated_bytes();
    let depth_counts = g.node_depth_counts();

    let think = ThinkConfig {
        thinking_steps: 0,
        creativity_permille: 0,
        max_tokens: 2,
        ..Default::default()
    };
    let probes = collect_probes(engine);
    let mut probe_exact = 0usize;
    let mut probe_short_total = 0usize;
    let mut probe_short_hit = 0usize;
    for p in &probes {
        let (answer, _) = engine.think(&p.prompt, &think);
        if first_token(&answer).as_deref() == Some(p.expected.as_str()) {
            probe_exact += 1;
        }
        if let Some(short) = &p.short_prompt {
            probe_short_total += 1;
            let (a, _) = engine.think(short, &think);
            if first_token(&a).as_deref() == Some(p.expected.as_str()) {
                probe_short_hit += 1;
            }
        }
    }

    let simulated_dense_params = learned_associations.saturating_mul(PARAMS_PER_ASSOCIATION);
    let same_footprint_params = memory_bytes / DENSE_BYTES_PER_PARAM;

    StandingReport {
        bits: WORDS * 64,
        nodes,
        edges,
        tokens,
        learned_associations,
        memory_bytes,
        context_nodes: depth_counts[1],
        hierarchy_levels: g.supernode_levels(),
        probe_total: probes.len(),
        probe_exact,
        probe_short_total,
        probe_short_hit,
        recall_permille: permille(probe_exact, probes.len()),
        short_recall_permille: permille(probe_short_hit, probe_short_total),
        simulated_dense_params,
        same_footprint_params,
        simulated_dense_class: class_for_params(simulated_dense_params),
        stage: stage_for(nodes, learned_associations),
        assumption: format!(
            "simulated dense parameters = learned associations ({learned_associations}) x {PARAMS_PER_ASSOCIATION} params per association; same-footprint parameters = graph memory ({memory_bytes} bytes) / {DENSE_BYTES_PER_PARAM} bytes per FP16 parameter"
        ),
        disclaimer: "Simulated, not a capability benchmark. HSG-Engine is not a Transformer: it stores explicit associations and recalls them exactly. Compare accuracy on the same tasks, not parameter counts.",
    }
}

impl StandingReport {
    /// Human-readable lines for the CLI `--standing` flag.
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.push(format!("bits: {} ({} words)", self.bits, self.bits / 64));
        out.push(format!(
            "nodes: {} ({} tokens, {} context), edges: {}, memory: {} bytes",
            self.nodes, self.tokens, self.context_nodes, self.edges, self.memory_bytes
        ));
        out.push(format!(
            "learned associations: {} (observed context->token edge weight)",
            self.learned_associations
        ));
        out.push(format!(
            "super-node hierarchy: categories={} domains={} archetypes={}",
            self.hierarchy_levels[0], self.hierarchy_levels[1], self.hierarchy_levels[2]
        ));
        out.push(format!(
            "stage: {} (level {}) - {}",
            self.stage.name, self.stage.level, self.stage.note
        ));
        if self.probe_total > 0 {
            out.push(format!(
                "recall (full prompt): {}/{} = {:.1}%",
                self.probe_exact,
                self.probe_total,
                self.recall_permille as f64 / 10.0
            ));
        } else {
            out.push("recall: no labeled context nodes yet (training with this build labels them)".into());
        }
        if self.probe_short_total > 0 {
            out.push(format!(
                "recall (short 2-token prompt): {}/{} = {:.1}%",
                self.probe_short_hit,
                self.probe_short_total,
                self.short_recall_permille as f64 / 10.0
            ));
        }
        out.push(format!(
            "simulated dense equivalent: ~{} params ({})",
            self.simulated_dense_params, self.simulated_dense_class
        ));
        out.push(format!(
            "same memory footprint: ~{} dense params at FP16",
            self.same_footprint_params
        ));
        out.push(format!("assumption: {}", self.assumption));
        out.push(format!("note: {}", self.disclaimer));
        out
    }
}

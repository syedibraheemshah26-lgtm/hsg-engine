use clap::Parser;
use hsg_engine::dream::DreamConfig;
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::memory::{MemoryMonitor, RamCeiling};
use hsg_engine::persist::save_hsg;
use hsg_engine::{Engine, ThinkConfig};
use std::path::PathBuf;
#[derive(Parser, Debug)]
#[command(name = "hsg-engine", about = "Holographic Sparse Graph Engine")]
struct Args {
    /// Port for the web UI (Milestone 4).
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Start the dashboard + REST/WS server on --port.
    #[arg(long, default_value_t = false)]
    serve: bool,
    /// Directory holding named `.hsg` models for the dashboard (default: models).
    #[arg(long, default_value = "models")]
    models_dir: PathBuf,
    /// Name of the model to open/save from the dashboard (default: default).
    #[arg(long, default_value = "default")]
    model: String,
    /// Bit width: 1024, 2048, 4096, 8192 (default 8192).
    #[arg(long, default_value_t = 8192)]
    bits: usize,
    /// Demo training file or inline text.
    #[arg(long)]
    train: Option<String>,
    /// Prompt for a one-shot completion.
    #[arg(long, default_value = "")]
    prompt: String,
    /// System-2 thinking steps (0..=5).
    #[arg(long, default_value_t = 0)]
    thinking_steps: u32,
    /// Creativity 0..=1000.
    #[arg(long, default_value_t = 0)]
    creativity: u32,
    /// Rayon worker threads (0 = auto).
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Tokens per parallel ingestion chunk.
    #[arg(long, default_value_t = 2048)]
    chunk: usize,
    /// Run recursive concept consolidation after training (depth 2..=4).
    #[arg(long, default_value_t = false)]
    consolidate: bool,
    /// Run a gated dream cycle: synthesize synthetic bridges between twins.
    #[arg(long, default_value_t = false)]
    dream: bool,
    /// Max synthetic bridges created by the dream cycle.
    #[arg(long, default_value_t = 64)]
    dream_bridges: usize,
    /// Solve an analogy "a,b,c" (a : b :: c : ?) and print the nearest token.
    #[arg(long)]
    analogy: Option<String>,
    /// Save the trained graph to a binary `.hsg` file.
    #[arg(long)]
    save: Option<PathBuf>,
    /// Load a binary `.hsg` graph instead of training from scratch.
    #[arg(long)]
    load: Option<PathBuf>,
    /// RAM ceiling in MB: 256, 512, 1024.
    #[arg(long, default_value_t = 512)]
    ram_mb: u64,
    /// Prune the graph to this percentage of the RAM ceiling (0 = no prune).
    #[arg(long, default_value_t = 0)]
    prune_percent: u64,
    /// Crawl the web (allowlisted hosts, robots.txt-respecting) to grow the corpus.
    #[arg(long, default_value_t = false)]
    crawl: bool,
    /// Comma-separated seed URLs for --crawl (defaults to Wikipedia contents pages).
    #[arg(long)]
    crawl_seeds: Option<String>,
    /// Comma-separated allowlisted hosts for --crawl (default en.wikipedia.org).
    #[arg(long)]
    crawl_hosts: Option<String>,
    /// Max pages fetched per --crawl run.
    #[arg(long, default_value_t = 25)]
    crawl_pages: usize,
    /// Max link depth from seeds for --crawl.
    #[arg(long, default_value_t = 2)]
    crawl_depth: u32,
    /// Politeness delay between requests in ms (>= robots Crawl-delay).
    #[arg(long, default_value_t = 1000)]
    crawl_delay_ms: u64,
    /// Persistent frontier file for --crawl (resume across runs).
    #[arg(long)]
    crawl_state: Option<PathBuf>,
    /// Directory to save fetched page text + index.tsv for a growing dataset.
    #[arg(long)]
    corpus_dir: Option<PathBuf>,
    /// Measure the model: learned associations, recall on its own associations,
    /// stage, and a simulated dense equivalent (with its assumption).
    #[arg(long, default_value_t = false)]
    standing: bool,
    /// Generate a sentence from the discourse model (syntax frames + payloads)
    /// using this deterministic seed.
    #[arg(long)]
    generate: Option<usize>,
    /// Run abductive gap detection over super-nodes and propose Hypothesis edges.
    #[arg(long, default_value_t = false)]
    abduct: bool,
    /// Max abductive hypotheses proposed by --abduct.
    #[arg(long, default_value_t = 64)]
    abduct_max: usize,
}
fn main() {
    let args = Args::parse();
    let cfg = ThinkConfig {
        thinking_steps: args.thinking_steps,
        creativity_permille: args.creativity,
        ..Default::default()
    };
    match args.bits {
        1024 => run::<16>(&args, &cfg),
        2048 => run::<32>(&args, &cfg),
        4096 => run::<64>(&args, &cfg),
        _ => run::<128>(&args, &cfg),
    }
}
fn run<const WORDS: usize>(args: &Args, cfg: &ThinkConfig) {
    let monitor = MemoryMonitor::new(args.ram_mb * 1024 * 1024);
    let ceiling = RamCeiling::from_bytes(monitor.ceiling())
        .map(|c| c.label())
        .unwrap_or("custom");
    let engine = match &args.load {
        Some(path) => match hsg_engine::persist::load_hsg_raw(path) {
            Ok((raw, header)) => {
                let native = raw.words;
                let state = raw.temporal_state.clone();
                let graph = hsg_engine::graph::SparseGraph::<WORDS>::from_snapshot(
                    raw.into_snapshot::<WORDS>(),
                );
                graph.restore_temporal_state(state);
                if native == WORDS {
                    eprintln!(
                        "loaded {} (label={:?}) -> {} nodes / {} edges",
                        path.display(),
                        header.label,
                        graph.node_count(),
                        graph.edge_count()
                    );
                } else {
                    eprintln!(
                        "loaded {} (label={:?}, native {} bits) -> {} nodes / {} edges (expanded to {} bits)",
                        path.display(),
                        header.label,
                        native * 64,
                        graph.node_count(),
                        graph.edge_count(),
                        WORDS * 64
                    );
                }
                Engine::with_graph(graph)
            }
            Err(e) => {
                eprintln!("failed to load {}: {e}", path.display());
                std::process::exit(1);
            }
        },
        None => {
            // `--serve` resumes the selected model from --models-dir when it exists.
            let auto = if args.serve {
                let p = args
                    .models_dir
                    .join(format!("{}.hsg", hsg_engine::server::sanitize_model_name(&args.model)));
                if p.exists() { Some(p) } else { None }
            } else {
                None
            };
            match auto {
                Some(path) => match hsg_engine::persist::load_hsg_raw(&path) {
                    Ok((raw, _header)) => {
                        let native = raw.words;
                        let state = raw.temporal_state.clone();
                        let graph = hsg_engine::graph::SparseGraph::<WORDS>::from_snapshot(
                            raw.into_snapshot::<WORDS>(),
                        );
                        graph.restore_temporal_state(state);
                        if native == WORDS {
                            eprintln!(
                                "resumed model {} -> {} nodes / {} edges",
                                path.display(),
                                graph.node_count(),
                                graph.edge_count()
                            );
                        } else {
                            eprintln!(
                                "resumed model {} (native {} bits) -> {} nodes / {} edges (expanded to {} bits)",
                                path.display(),
                                native * 64,
                                graph.node_count(),
                                graph.edge_count(),
                                WORDS * 64
                            );
                        }
                        Engine::with_graph(graph)
                    }
                    Err(e) => {
                        eprintln!("could not resume {}: {e} (starting empty)", path.display());
                        Engine::<WORDS>::new(0x4853_472D_454E_4749)
                    }
                },
                None => Engine::<WORDS>::new(0x4853_472D_454E_4749),
            }
        }
    };
    if let Some(train) = &args.train {
        let text = std::fs::read_to_string(train).unwrap_or_else(|_| train.clone());
        let ingest_cfg = IngestConfig {
            threads: args.threads,
            chunk_tokens: args.chunk.max(256),
        };
        let report = ingest_text(&engine.graph, &text, &ingest_cfg);
        eprintln!(
            "ingested {} tokens in {} chunks across {} thread(s) in {} ms -> {} nodes / {} edges",
            report.tokens,
            report.chunks,
            report.threads_used,
            report.elapsed_ms,
            engine.graph.node_count(),
            engine.graph.edge_count()
        );
    }
    if args.crawl {
        use hsg_engine::web::{CrawlConfig, DEFAULT_HOSTS, DEFAULT_SEEDS};
        let cfg = CrawlConfig {
            seeds: args
                .crawl_seeds
                .as_ref()
                .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_else(|| DEFAULT_SEEDS.iter().map(|s| s.to_string()).collect()),
            allowed_hosts: args
                .crawl_hosts
                .as_ref()
                .map(|s| s.split(',').map(|x| x.trim().to_ascii_lowercase()).filter(|x| !x.is_empty()).collect())
                .unwrap_or_else(|| DEFAULT_HOSTS.iter().map(|s| s.to_string()).collect()),
            max_pages: args.crawl_pages,
            max_depth: args.crawl_depth,
            delay_ms: args.crawl_delay_ms,
            frontier_path: args.crawl_state.clone(),
            corpus_dir: args.corpus_dir.clone(),
            memory_ceiling_bytes: monitor.ceiling(),
            ..Default::default()
        };
        let checkpoint = || {
            if let Some(save) = &args.save {
                let _ = save_hsg(&engine.graph, save, "crawl-checkpoint");
            }
        };
        let checkpoint: &dyn Fn() = &checkpoint;
        let report = hsg_engine::web::crawl_with(&engine.graph, &cfg, None, Some(checkpoint));
        eprintln!(
            "crawl: {} pages fetched, {} skipped, {} failed, {} robots-blocked; {} links queued; {} bytes; {} tokens ingested; frontier {} visited / {} remaining; stopped: {} ({} ms); checkpoints {}; auto-prunes {} (-{} edges / -{} nodes)",
            report.pages_fetched,
            report.pages_skipped,
            report.pages_failed,
            report.robots_blocked,
            report.links_queued,
            report.bytes_downloaded,
            report.tokens_ingested,
            report.visited_total,
            report.frontier_remaining,
            report.stopped_reason,
            report.elapsed_ms,
            report.checkpoints_written,
            report.auto_prunes,
            report.auto_pruned_edges,
            report.auto_pruned_nodes
        );
    }
    if args.consolidate {
        let report = engine.graph.consolidate_concepts(4);
        eprintln!(
            "consolidated {} super-nodes; levels={:?}",
            report.total_created,
            engine.graph.supernode_levels()
        );
    }
    if args.dream {
        let dream_cfg = DreamConfig {
            max_bridges: args.dream_bridges,
            ..Default::default()
        };
        let report = engine.dream(&dream_cfg);
        eprintln!(
            "dream cycle: {} twin pairs -> {} synthetic bridges ({} synthetic edges total)",
            report.twin_pairs,
            report.bridges_created,
            engine.graph.synthetic_edge_count()
        );
    }
    if args.prune_percent > 0 {
        let target = monitor.ceiling() * args.prune_percent.min(100) / 100;
        let (edges, nodes) = engine.graph.prune(target);
        eprintln!(
            "pruned {edges} edges / {nodes} nodes (target {} MB, ceiling {ceiling})",
            target / (1024 * 1024)
        );
    }
    if let Some(save) = &args.save {
        match save_hsg(&engine.graph, save, "cli") {
            Ok(()) => eprintln!(
                "saved {} -> {} nodes / {} edges ({} bytes estimated)",
                save.display(),
                engine.graph.node_count(),
                engine.graph.edge_count(),
                engine.graph.estimated_bytes()
            ),
            Err(e) => eprintln!("failed to save {}: {e}", save.display()),
        }
    }
    if let Some(spec) = &args.analogy {
        let parts: Vec<&str> = spec.split(',').map(|s| s.trim()).collect();
        if parts.len() != 3 {
            eprintln!("--analogy expects three comma-separated tokens: a,b,c");
        } else {
            let r = engine.analogy(parts[0], parts[1], parts[2]);
            match &r.answer {
                Some(ans) => eprintln!(
                    "analogy {}:{} :: {}:{} (distance {}, confidence {}‰)",
                    parts[0], parts[1], parts[2], ans, r.distance, r.confidence_permille
                ),
                None => eprintln!("analogy: no vocabulary candidate"),
            }
            println!("{}", r.answer.unwrap_or_default());
        }
    }
    if args.standing {
        let report = hsg_engine::standing::measure(&engine);
        for line in report.lines() {
            println!("{line}");
        }
    }
    if let Some(seed) = args.generate {
        let model = hsg_engine::discourse::extract_discourse(&engine.graph, 64);
        match hsg_engine::discourse::generate(&model, seed) {
            Some(s) => {
                eprintln!(
                    "discourse: {} frame(s), {} triple(s), seed {seed}",
                    model.frames.len(),
                    model.triples.len()
                );
                println!("{s}");
            }
            None => eprintln!("discourse: no frames to generate from (train more text)"),
        }
    }
    if args.abduct {
        let report = engine.graph.abduct_gaps(args.abduct_max);
        eprintln!(
            "abduction: {} gap(s) on {} super-node(s), {} hypothesis edge(s) now",
            report.proposed,
            report.gaps_found,
            engine.graph.hypothesis_edge_count()
        );
    }
    if !args.prompt.is_empty() {
        let (answer, trace) = engine.think(&args.prompt, cfg);
        println!("{answer}");
        if let Some(trigger) = &trace.symbolic {
            eprintln!("[symbolic trigger] {:?}", trigger.kind());
        }
        if trace.used_synthetic {
            eprintln!("[creative] answer used synthetic dream bridges");
        }
    }
    if args.serve {
        let state = std::sync::Arc::new(
            hsg_engine::server::AppState::new(engine, args.ram_mb * 1024 * 1024, &args.model)
                .with_models_dir(args.models_dir.clone())
                .with_model(args.model.clone()),
        );
        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        if let Err(e) = rt.block_on(hsg_engine::server::serve::<WORDS>(state, args.port)) {
            eprintln!("server error: {e}");
        }
    }
}
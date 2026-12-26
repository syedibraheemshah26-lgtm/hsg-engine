use clap::Parser;
use hsg_engine::ingest::{ingest_text, IngestConfig};
use hsg_engine::memory::{MemoryMonitor, RamCeiling};
use hsg_engine::persist::{load_hsg, save_hsg};
use hsg_engine::{Engine, ThinkConfig};
use std::path::PathBuf;
#[derive(Parser, Debug)]
#[command(name = "hsg-engine", about = "Holographic Sparse Graph Engine")]
struct Args {
    /// Port for the web UI (server arrives in Milestone 4).
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Bit width: 1024, 2048, 4096.
    #[arg(long, default_value_t = 2048)]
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
        4096 => run::<64>(&args, &cfg),
        _ => run::<32>(&args, &cfg),
    }
}
fn run<const WORDS: usize>(args: &Args, cfg: &ThinkConfig) {
    let monitor = MemoryMonitor::new(args.ram_mb * 1024 * 1024);
    let ceiling = RamCeiling::from_bytes(monitor.ceiling())
        .map(|c| c.label())
        .unwrap_or("custom");
    let engine = match &args.load {
        Some(path) => match load_hsg::<WORDS>(path) {
            Ok((graph, header)) => {
                eprintln!(
                    "loaded {} (label={:?}) -> {} nodes / {} edges",
                    path.display(),
                    header.label,
                    graph.node_count(),
                    graph.edge_count()
                );
                Engine { graph }
            }
            Err(e) => {
                eprintln!("failed to load {}: {e}", path.display());
                std::process::exit(1);
            }
        },
        None => Engine::<WORDS>::new(0x4853_472D_454E_4749),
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
    if args.consolidate {
        let report = engine.graph.consolidate_concepts(4);
        eprintln!(
            "consolidated {} super-nodes; levels={:?}",
            report.total_created,
            engine.graph.supernode_levels()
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
    if !args.prompt.is_empty() {
        let (answer, trace) = engine.think(&args.prompt, cfg);
        println!("{answer}");
        if let Some(trigger) = &trace.symbolic {
            eprintln!("[symbolic trigger] {:?}", trigger.kind());
        }
    }
    eprintln!("hsg-engine listening port {} (UI arrives in Milestone 4)", args.port);
}
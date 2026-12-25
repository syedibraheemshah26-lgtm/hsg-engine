use clap::Parser;
use hsg_engine::{Engine, ThinkConfig};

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
    let engine = Engine::<WORDS>::new(0x4853_472D_454E_4749);
    if let Some(train) = &args.train {
        let text = std::fs::read_to_string(train).unwrap_or_else(|_| train.clone());
        let n = engine.train_text(&text);
        eprintln!(
            "trained {n} tokens -> {} nodes / {} edges",
            engine.graph.node_count(),
            engine.graph.edge_count()
        );
    }
    if !args.prompt.is_empty() {
        let (answer, trace) = engine.think(&args.prompt, cfg);
        println!("{answer}");
        if trace.symbolic.is_some() {
            eprintln!("[symbolic trigger] {:?}", trace.symbolic.as_ref().unwrap().kind());
        }
    }
    eprintln!("hsg-engine listening port {} (UI arrives in Milestone 4)", args.port);
}

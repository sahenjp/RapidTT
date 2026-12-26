//! The `rapidtt` command: level fits, serving and kernel checks.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use rapidtt_core::{levels_for_machine, parse_model_spec, MachineInfo, MockEngine};
use rapidtt_server::{ReasoningField, ServerConfig, ThinkingMode};

mod bench;

type CliResult = Result<(), String>;

#[derive(Parser)]
#[command(name = "RapidTT", bin_name = "rapidtt", about)]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " (rust)"))]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI and Anthropic APIs with the CPU mock engine
    Serve(Box<ServeArgs>),
    /// Show which levels of precision fit on the machine
    Levels {
        model: String,
        #[arg(long)]
        cards: Option<usize>,
        /// Description of the machine [default: probe this one]
        #[arg(long, value_name = "FILE")]
        machine: Option<PathBuf>,
    },
    /// Check and time the native host kernels
    Bench {
        #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u64).range(1..))]
        iters: u64,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum ReasoningArg {
    #[value(name = "reasoning_content")]
    ReasoningContent,
    Reasoning,
    Both,
}

#[derive(Clone, Copy, ValueEnum)]
enum ThinkingArg {
    Thinking,
    Chat,
}

#[derive(Args)]
struct ServeArgs {
    #[arg(value_name = "MODEL[:LEVEL]")]
    model: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8001)]
    port: u16,
    /// Require this key as Bearer token or x-api-key
    #[arg(long, env = "RAPIDTT_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    #[arg(long)]
    served_model_name: Option<String>,
    /// Answer 404 for unknown model names
    #[arg(long)]
    strict_model_name: bool,
    #[arg(long, default_value_t = 64)]
    max_queue_size: usize,
    #[arg(long, default_value_t = 256 << 20)]
    max_body_bytes: usize,
    /// CORS origins; an empty value disables CORS headers
    #[arg(long, default_value = "*", value_delimiter = ',')]
    allowed_origins: Vec<String>,
    /// Temperature of requests that set none [default: the model's]
    #[arg(long)]
    default_temperature: Option<f64>,
    #[arg(long, value_enum, default_value_t = ThinkingArg::Thinking)]
    default_thinking_mode: ThinkingArg,
    #[arg(long, default_value_t = 4096)]
    default_max_tokens: usize,
    #[arg(long, value_enum, default_value_t = ReasoningArg::ReasoningContent)]
    reasoning_field: ReasoningArg,
    /// SSE keep-alive interval in seconds (0 = off)
    #[arg(long, default_value_t = 15)]
    heartbeat: u64,
    #[arg(long)]
    force_include_usage: bool,
}

fn levels(name: &str, cards: Option<usize>, file: Option<&Path>) -> CliResult {
    let (spec, _) = parse_model_spec(name).map_err(|e| e.to_string())?;
    let mut machine = match file {
        Some(path) => {
            MachineInfo::load_json(path).map_err(|e| format!("{}: {e}", path.display()))?
        }
        None => MachineInfo::probe().map_err(|e| e.to_string())?,
    };
    if machine.cards == 0 {
        let hosts = machine.hosts.len().max(1);
        let assumed = cards.unwrap_or(hosts);
        machine.cards = assumed.div_ceil(hosts);
        println!(
            "no Tenstorrent cards found: estimating for {assumed} card(s) of {} GiB",
            machine.gddr_gib
        );
    }
    let fits = levels_for_machine(spec, &machine, cards).map_err(|e| e.to_string())?;
    println!(
        "{:<20}{:<10}{:>12}{:>12}{:>7}  Status",
        "Model", "Level", "Experts GB", "On-card GB", "Cards"
    );
    for fit in fits {
        let experts = spec.level(fit.level).map_or(0.0, |p| p.experts_gb);
        let status = match (fit.fits, fit.recommended) {
            (true, true) => "fits (recommended)".to_string(),
            (true, false) => "fits".to_string(),
            (false, _) => format!("needs {:.1} GB more", fit.missing_gb),
        };
        println!(
            "{:<20}{:<10}{experts:>12.1}{:>12.1}{:>7}  {status}",
            spec.id,
            fit.level.as_str(),
            fit.cards_gb,
            fit.cards
        );
    }
    Ok(())
}

fn serve(args: ServeArgs) -> CliResult {
    let (spec, profile) = parse_model_spec(&args.model).map_err(|e| e.to_string())?;
    eprintln!(
        "rapidtt: serving {}:{} with the CPU mock engine: replies are placeholder tokens. \
         Inference on cards uses bin/rapidtt serve (Python/TT-Metal).",
        spec.id, profile.level
    );
    let loopback = ["127.0.0.1", "::1", "localhost"].contains(&args.host.as_str());
    if !loopback && args.api_key.is_none() {
        eprintln!("rapidtt: anybody who reaches this port can use the server: set RAPIDTT_API_KEY");
    }

    let config = ServerConfig {
        host: args.host,
        port: args.port,
        api_key: args.api_key.filter(|k| !k.is_empty()),
        served_model_name: args.served_model_name,
        strict_model_name: args.strict_model_name,
        max_queue_size: args.max_queue_size,
        max_body_bytes: args.max_body_bytes,
        allowed_origins: args.allowed_origins,
        default_temperature: args.default_temperature,
        default_thinking_mode: match args.default_thinking_mode {
            ThinkingArg::Thinking => ThinkingMode::Thinking,
            ThinkingArg::Chat => ThinkingMode::Chat,
        },
        default_max_tokens: args.default_max_tokens,
        reasoning_field: match args.reasoning_field {
            ReasoningArg::ReasoningContent => ReasoningField::ReasoningContent,
            ReasoningArg::Reasoning => ReasoningField::Reasoning,
            ReasoningArg::Both => ReasoningField::Both,
        },
        heartbeat_secs: args.heartbeat,
        force_include_usage: args.force_include_usage,
    };
    let engine = Arc::new(MockEngine::new(spec.id).map_err(|e| e.to_string())?);

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    tokio::runtime::Runtime::new()
        .map_err(|e| e.to_string())?
        .block_on(rapidtt_server::serve(config, engine))
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let done = match Cli::parse().command {
        Cmd::Serve(args) => serve(*args),
        Cmd::Levels {
            model,
            cards,
            machine,
        } => levels(&model, cards, machine.as_deref()),
        Cmd::Bench { iters } => bench::run(iters as usize),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("rapidtt: {why}");
            ExitCode::FAILURE
        }
    }
}

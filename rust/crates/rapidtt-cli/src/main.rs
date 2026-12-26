//! The `rapidtt` command: level fits, serving and kernel checks.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use rapidtt_core::{levels_for_machine, parse_model_spec, MachineInfo, MockEngine};
use rapidtt_hw::{
    build_graph, GraphOptions, LayoutPlan, MachineSpec, MeshTopology, ModelArchSpec, ModelFamily,
    ModelGraphPlan, PrecisionSpec, RoomBudget,
};
use rapidtt_server::{LoopGuardMode, ReasoningField, ServerConfig, ThinkingMode};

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
    /// Build and validate a Blackhole P150A dispatch graph and memory plan
    Plan {
        #[arg(value_name = "MODEL[:LEVEL]")]
        model: String,
        /// Number of Blackhole P150A cards (1, 2, or 4)
        #[arg(long)]
        cards: Option<usize>,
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

#[derive(Clone, Copy, ValueEnum)]
enum LoopGuardArg {
    Off,
    Think,
    All,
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
    /// Cap reasoning tokens (`N` or `low=N,high=N,max=N,default=N`)
    #[arg(long)]
    thinking_budget: Option<String>,
    /// Halt repetitive generation (`off`, `think`, or `all`)
    #[arg(long, value_enum, default_value_t = LoopGuardArg::Off)]
    loop_guard: LoopGuardArg,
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

const PLAN_HOST_RAM_GIB: usize = 128;

fn build_model_plan(
    name: &str,
    cards: Option<usize>,
) -> Result<(ModelArchSpec, PrecisionSpec, ModelGraphPlan), String> {
    let (core_spec, profile) = parse_model_spec(name).map_err(|e| e.to_string())?;
    let arch = ModelArchSpec::by_id(core_spec.id).map_err(|e| e.to_string())?;
    let precision = PrecisionSpec::for_model(arch.id, profile.level).map_err(|e| e.to_string())?;
    let opts = GraphOptions::default();

    let total_cards = match cards {
        Some(n) => n,
        None => [1usize, 2, 4]
            .into_iter()
            .find(|&n| {
                let Ok(layout) = LayoutPlan::preset(&arch, n) else {
                    return false;
                };
                let pcie = vec![[5, 16]; layout.cards_per_rank];
                let Ok(machine) = MachineSpec::cluster_p150a(
                    layout.ranks,
                    layout.cards_per_rank,
                    PLAN_HOST_RAM_GIB,
                    pcie,
                ) else {
                    return false;
                };
                RoomBudget::solve(
                    &arch,
                    &precision,
                    &machine,
                    &layout,
                    opts.include_vision,
                    opts.slots,
                )
                .is_ok_and(|room| room.fits)
            })
            .unwrap_or(4),
    };

    let layout = LayoutPlan::preset(&arch, total_cards).map_err(|e| e.to_string())?;
    let pcie = vec![[5, 16]; layout.cards_per_rank];
    let machine =
        MachineSpec::cluster_p150a(layout.ranks, layout.cards_per_rank, PLAN_HOST_RAM_GIB, pcie)
            .map_err(|e| e.to_string())?;
    let plan =
        build_graph(&arch, &machine, &precision, &layout, &opts).map_err(|e| e.to_string())?;
    Ok((arch, precision, plan))
}

fn format_gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn format_kib(bytes: u32) -> f64 {
    bytes as f64 / 1024.0
}

fn plan(name: &str, cards: Option<usize>) -> CliResult {
    let (arch, precision, plan) = build_model_plan(name, cards)?;
    let room = &plan.room_report;
    let family = match plan.family {
        ModelFamily::V41 => "v41",
        ModelFamily::Nn => "nn",
    };
    let topology = match plan.topology {
        MeshTopology::Single => "single",
        MeshTopology::Pair1x2 => "pair-1x2",
        MeshTopology::Hosts2x1 => "hosts-2x1",
        MeshTopology::Mesh2x2 => "mesh-2x2",
        MeshTopology::OneHost2x2 => "one-host-2x2",
    };
    let unique_kernels = plan
        .programs
        .iter()
        .map(|p| p.kernel_id)
        .collect::<BTreeSet<_>>()
        .len();
    let min_avail_gddr = room
        .gddr_available_for_experts_bytes
        .iter()
        .copied()
        .min()
        .unwrap_or(0);
    let fit_status = if room.fits {
        "fits".to_string()
    } else {
        format!("short by {:.2} GiB", format_gib(room.missing_gddr_bytes))
    };

    println!(
        "Model:      {}:{} (family={family}, layers={}, hidden={}, vocab={})",
        arch.id.as_str(),
        precision.level,
        arch.depth,
        arch.hidden,
        arch.vocab
    );
    println!(
        "Cluster:    {} P150A card(s), layout={}, topology={topology}, host_ram={} GiB/host",
        room.total_cards, plan.layout_name, PLAN_HOST_RAM_GIB
    );
    println!(
        "Programs:   {} total ({unique_kernels} unique kernels, {} mesh routes, batch_rows={})",
        plan.programs.len(),
        plan.mesh_routes.len(),
        plan.batch_rows
    );
    println!(
        "L1 & Ring:  peak {:.1} KiB / usable {:.1} KiB per core | ring {:.1} KiB ({} placements, stall {} ns)",
        format_kib(plan.peak_l1_per_core),
        format_kib(room.usable_l1_per_core_bytes),
        format_kib(plan.kernel_ring_size),
        plan.kernel_placements.len(),
        plan.kernel_ring_stall_ns
    );
    println!(
        "GDDR:       {fit_status} | {:.2} GiB/card total, {:.2} GiB reserved, {:.2} GiB free/card, {:.2} GiB DRAM traffic",
        format_gib(room.gddr_per_card_bytes),
        format_gib(room.gddr_reserved_per_card_bytes),
        format_gib(min_avail_gddr),
        format_gib(plan.total_dram_bytes)
    );
    println!(
        "Host & KV:  experts {:.2} GiB / host budget {:.2} GiB (spill {:.2} GiB) | est_kv_pages={}",
        format_gib(room.host_experts_bytes),
        format_gib(room.host_ram_budget_bytes),
        format_gib(room.experts_spill_to_gddr_bytes),
        room.estimated_kv_pages
    );
    if let Some(tree) = &plan.spec_tree_plan {
        println!(
            "Subsystems: spec_tree(width={}, chain={}), engram={}, weight_ring={}",
            tree.width,
            tree.chain_len,
            plan.engram_plan.is_some(),
            plan.weight_ring_plan.is_some()
        );
    }
    Ok(())
}

fn serve(args: ServeArgs) -> CliResult {
    let (spec, profile) = parse_model_spec(&args.model).map_err(|e| e.to_string())?;
    eprintln!(
        "rapidtt: serving {}:{} with the CPU mock engine (replies are placeholder tokens; no card backend is wired yet).",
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
        thinking_budget: args.thinking_budget.filter(|s| !s.is_empty()),
        loop_guard: match args.loop_guard {
            LoopGuardArg::Off => LoopGuardMode::Off,
            LoopGuardArg::Think => LoopGuardMode::Think,
            LoopGuardArg::All => LoopGuardMode::All,
        },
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
        Cmd::Plan { model, cards } => plan(&model, cards),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_all_five_models() {
        for model in [
            "deepseek-v4.1-flash",
            "muse-glimmer-1.5",
            "qwen4-35b-a3b",
            "mistral-5-nano",
            "mistral-5-flash",
        ] {
            let (arch, _, plan) = build_model_plan(model, None).unwrap();
            assert_eq!(arch.id.as_str(), model);
            assert!(plan.room_report.fits, "{model} should fit default plan");
            assert_eq!(plan.kernel_placements.len(), plan.programs.len());
            assert!(plan.kernel_ring_stall_ns >= 0);
        }

        let (_, _, two_card) = build_model_plan("qwen4-35b-a3b", Some(2)).unwrap();
        assert_eq!(two_card.layout_name, "1x2");
        assert!(build_model_plan("qwen4-35b-a3b", Some(3)).is_err());
    }
}

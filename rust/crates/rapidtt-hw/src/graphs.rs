//! Blackhole P150A program/layer graph and dispatch descriptor builders for `nn` and `v41`
//! model families, validated against `RoomBudget` and `rapidtt_core::ops::kernel_places_try`.

use rapidtt_core::ops::kernel_places_try;
use serde::{Deserialize, Serialize};

use crate::error::{HwError, Result};
use crate::spec::{
    choose_kernel, FfnKind, LayoutPlan, MachineSpec, MixerKind, ModelArchSpec, ModelFamily,
    ModelId, PrecisionSpec, RoomBudget, RoomFeasibility, P150A_GRID_X, P150A_GRID_Y,
    P150A_HEADS_KERNEL_RING_BYTES, P150A_KERNEL_RING_BYTES,
};

/// Base kernel configuration ring size reserved by TT-Metal in worker L1 (bytes).
pub const TT_METAL_BASE_RING_BYTES: u32 = 70_688;
/// Maximum speculative tree width (`draft_tree.py`: root + up to 5 proposals).
pub const SPEC_TREE_MAX_WIDTH: usize = 6;
/// Maximum chain steps in a speculative tree.
pub const SPEC_TREE_MAX_STEPS: usize = 5;

/// Inclusive rectangle on the Blackhole P150A compute grid (`0..11`, `0..10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreRange {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl CoreRange {
    /// Constructs a validated inclusive core rectangle on the P150A grid.
    pub fn new(x0: u32, y0: u32, x1: u32, y1: u32) -> Result<Self> {
        if x0 > x1 || y0 > y1 || x1 >= P150A_GRID_X || y1 >= P150A_GRID_Y {
            return Err(HwError::InvalidArgument(format!(
                "core range ({x0},{y0})..=({x1},{y1}) outside {P150A_GRID_X}x{P150A_GRID_Y} grid"
            )));
        }
        Ok(Self { x0, y0, x1, y1 })
    }

    /// Assigns a compact rectangle covering at least `needed_cores` up to the full 11x10 grid.
    pub fn assign(needed_cores: u32) -> Self {
        let clamped = needed_cores.clamp(1, P150A_GRID_X * P150A_GRID_Y);
        if clamped <= P150A_GRID_X {
            Self {
                x0: 0,
                y0: 0,
                x1: clamped - 1,
                y1: 0,
            }
        } else {
            let rows = clamped.div_ceil(P150A_GRID_X).min(P150A_GRID_Y);
            Self {
                x0: 0,
                y0: 0,
                x1: P150A_GRID_X - 1,
                y1: rows - 1,
            }
        }
    }

    /// Full 11x10 Blackhole P150A compute grid.
    pub fn full_grid() -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: P150A_GRID_X - 1,
            y1: P150A_GRID_Y - 1,
        }
    }

    /// Number of Tensix cores inside this rectangle.
    pub fn count(self) -> u32 {
        (self.x1 - self.x0 + 1) * (self.y1 - self.y0 + 1)
    }

    /// Returns true if this range lies strictly within the given grid bounds.
    pub fn within(self, grid_x: u32, grid_y: u32) -> bool {
        self.x0 <= self.x1 && self.y0 <= self.y1 && self.x1 < grid_x && self.y1 < grid_y
    }
}

/// Fabric mesh topology matching `nn/cards.py::MESHES` and `v41/card_mesh.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshTopology {
    Single,
    Pair1x2,
    Hosts2x1,
    Mesh2x2,
    OneHost2x2,
}

impl MeshTopology {
    /// Selects the fabric topology for `(hosts, cards_per_host)`.
    pub fn from_cluster(hosts: usize, cards_per_host: usize) -> Result<Self> {
        match (hosts, cards_per_host) {
            (1, 1) => Ok(Self::Single),
            (1, 2) => Ok(Self::Pair1x2),
            (2, 1) => Ok(Self::Hosts2x1),
            (2, 2) => Ok(Self::Mesh2x2),
            (1, 4) => Ok(Self::OneHost2x2),
            other => Err(HwError::InvalidArgument(format!(
                "unsupported mesh shape {other:?}"
            ))),
        }
    }
}

/// One fabric routing hop descriptor across the card mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshRoute {
    pub topology: MeshTopology,
    pub src_shard: usize,
    pub dst_shards: Vec<usize>,
    pub fabric_hops: u8,
    pub bytes: u64,
}

/// Program/kernel operation kinds for both `nn` and `v41` families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    // Shared / nn family
    Embed,
    Dense,
    Attention,
    DeltaNet,
    GatedStreams,
    ScaledStreams,
    Conv,
    MoERouter,
    MoEExperts,
    VocabHead,
    DFlash2Draft,
    VisionPatches,
    WeightRingPrefetch,
    NGramLookup,
    AllReduceSum,
    Residual,
    // v41 family
    MlaAttention,
    DsaIndexer,
    HyperConnectionGates,
    HyperConnectionSinkhorn,
    RoutedExpertsTb1920,
    SharedExpert,
    EngramLookup,
    SpecTreeVerify,
    FabricMeshRoute,
    DSparkDraft,
}

/// Dispatch descriptor for a single Blackhole program in a layer graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramDesc {
    pub id: usize,
    pub name: String,
    pub layer: Option<usize>,
    pub op: OpKind,
    pub grid: CoreRange,
    pub noc_port: u8,
    pub kernel_id: i32,
    pub kernel_bytes: u32,
    pub args_bytes: u32,
    pub l1_scratch_bytes: u32,
    pub dram_bytes: u64,
    pub weight_ring_bytes: u32,
    pub kernel_variant: String,
    pub mesh_route: Option<MeshRoute>,
}

/// Speculative verification tree plan matching `v41/draft_tree.py::Comb`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecTreePlan {
    pub chain_len: usize,
    pub width: usize,
    pub leaf_count: usize,
    pub nodes: Vec<(usize, usize)>, // (row, depth)
}

impl SpecTreePlan {
    /// Builds a linear speculative chain with optional fork leaves capped at `SPEC_TREE_MAX_WIDTH`.
    pub fn new(chain_len: usize, leaves: &[(usize, usize)]) -> Result<Self> {
        if chain_len > SPEC_TREE_MAX_STEPS {
            return Err(HwError::InvalidArgument(format!(
                "spec tree chain_len {chain_len} exceeds {SPEC_TREE_MAX_STEPS}"
            )));
        }
        let width = 1 + chain_len + leaves.len();
        if width > SPEC_TREE_MAX_WIDTH {
            return Err(HwError::InvalidArgument(format!(
                "spec tree width {width} exceeds {SPEC_TREE_MAX_WIDTH}"
            )));
        }
        let mut nodes = Vec::with_capacity(width);
        for r in 0..=chain_len {
            nodes.push((r, r));
        }
        for &(row, depth) in leaves {
            if row <= chain_len || row >= SPEC_TREE_MAX_WIDTH || depth == 0 || depth > chain_len + 1
            {
                return Err(HwError::InvalidArgument(format!(
                    "invalid spec tree leaf ({row}, {depth}) for chain_len {chain_len}"
                )));
            }
            nodes.push((row, depth));
        }
        Ok(Self {
            chain_len,
            width,
            leaf_count: leaves.len(),
            nodes,
        })
    }
}

/// Two-level Engram cache & gather dispatch plan matching `v41/engram.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramPlan {
    pub layers: Vec<usize>,
    pub heads_per_layer: usize,
    pub dim: usize,
    pub card_cache_bytes: u64,
    pub host_cache_bytes: u64,
    pub upload_scratch_bytes: u32,
}

/// Vision patch projection plan matching `nn/patches.py` and `spec/vision.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionPlan {
    pub layers: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub max_tokens: usize,
    pub max_patches: usize,
    pub encoder_weight_bytes: u64,
}

/// Weight ring prefetch plan matching `nn/ahead.py` and `v41/weight_prefetch.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightRingPlan {
    pub ring_bytes: u32,
    pub prefetch_ops: usize,
    pub lead_us: Vec<u32>,
}

/// Build options controlling batch geometry, prefill mode, and optional subsystems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphOptions {
    pub batch_rows: usize,
    pub seq_len: usize,
    pub prefill: bool,
    pub include_vision: bool,
    pub include_draft: bool,
    pub slots: usize,
}

impl Default for GraphOptions {
    fn default() -> Self {
        Self {
            batch_rows: 6,
            seq_len: 1_024,
            prefill: false,
            include_vision: false,
            include_draft: true,
            slots: 4,
        }
    }
}

/// Complete, validated Blackhole P150A execution graph plan for one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGraphPlan {
    pub model_id: ModelId,
    pub family: ModelFamily,
    pub topology: MeshTopology,
    pub layout_name: String,
    pub batch_rows: usize,
    pub seq_len: usize,
    pub programs: Vec<ProgramDesc>,
    pub total_dram_bytes: u64,
    pub peak_l1_per_core: u32,
    pub kernel_ring_size: u32,
    pub kernel_ring_stall_ns: i64,
    pub kernel_placements: Vec<(i64, i64)>,
    pub mesh_routes: Vec<MeshRoute>,
    pub room_report: RoomFeasibility,
    pub spec_tree_plan: Option<SpecTreePlan>,
    pub engram_plan: Option<EngramPlan>,
    pub vision_plan: Option<VisionPlan>,
    pub weight_ring_plan: Option<WeightRingPlan>,
}

impl ModelGraphPlan {
    /// Counts programs matching a specific `OpKind`.
    pub fn count_op(&self, op: OpKind) -> usize {
        self.programs.iter().filter(|p| p.op == op).count()
    }
}

struct KernelRegistry {
    sizes: Vec<(OpKind, u32)>,
}

impl KernelRegistry {
    fn new() -> Self {
        Self { sizes: Vec::new() }
    }

    fn id_for(&mut self, op: OpKind, bytes: u32) -> i32 {
        if let Some(pos) = self.sizes.iter().position(|&(k, _)| k == op) {
            pos as i32
        } else {
            let id = self.sizes.len() as i32;
            self.sizes.push((op, bytes));
            id
        }
    }
}

fn kernel_size_for(op: OpKind) -> u32 {
    match op {
        OpKind::MlaAttention | OpKind::Attention => 4_096,
        OpKind::DsaIndexer | OpKind::DeltaNet => 3_584,
        OpKind::RoutedExpertsTb1920 | OpKind::MoEExperts => 4_096,
        OpKind::HyperConnectionGates | OpKind::HyperConnectionSinkhorn => 2_048,
        OpKind::VocabHead | OpKind::DFlash2Draft | OpKind::DSparkDraft => 3_072,
        OpKind::VisionPatches | OpKind::EngramLookup | OpKind::NGramLookup => 2_560,
        _ => 1_536,
    }
}

fn all_reduce_route(topology: MeshTopology, shards: usize, bytes: u64) -> Option<MeshRoute> {
    if shards <= 1 {
        return None;
    }
    let hops = match topology {
        MeshTopology::Single => 0,
        MeshTopology::Pair1x2 | MeshTopology::Hosts2x1 => 1,
        MeshTopology::Mesh2x2 | MeshTopology::OneHost2x2 => 2,
    };
    Some(MeshRoute {
        topology,
        src_shard: 0,
        dst_shards: (1..shards).collect(),
        fabric_hops: hops,
        bytes,
    })
}

/// Builds and validates a Blackhole P150A execution graph for any of the 5 models.
pub fn build_graph(
    model: &ModelArchSpec,
    machine: &MachineSpec,
    precision: &PrecisionSpec,
    layout: &LayoutPlan,
    opts: &GraphOptions,
) -> Result<ModelGraphPlan> {
    if opts.batch_rows == 0 || opts.batch_rows > 2_048 {
        return Err(HwError::InvalidArgument(format!(
            "batch_rows {} must be in 1..=2048",
            opts.batch_rows
        )));
    }
    let topology = MeshTopology::from_cluster(layout.ranks, layout.cards_per_rank)?;
    let room_report = RoomBudget::solve(
        model,
        precision,
        machine,
        layout,
        opts.include_vision,
        opts.slots,
    )?;

    let mut plan = match model.family {
        ModelFamily::V41 => build_v41_graph(model, layout, topology, room_report, opts)?,
        ModelFamily::Nn => build_nn_graph(model, layout, topology, room_report, opts)?,
    };
    validate_graph(&mut plan, machine, precision)?;
    Ok(plan)
}

fn build_nn_graph(
    model: &ModelArchSpec,
    layout: &LayoutPlan,
    topology: MeshTopology,
    room_report: RoomFeasibility,
    opts: &GraphOptions,
) -> Result<ModelGraphPlan> {
    let mut reg = KernelRegistry::new();
    let mut programs = Vec::new();
    let mut mesh_routes = Vec::new();
    let shards = layout.shards();
    let alone = shards == 1;
    let ring_bytes = if opts.prefill {
        P150A_HEADS_KERNEL_RING_BYTES
    } else {
        P150A_KERNEL_RING_BYTES
    };
    let kernel_ring_size = TT_METAL_BASE_RING_BYTES + ring_bytes;
    let hidden = model.hidden as u64;
    let row_bytes = (opts.batch_rows as u64) * hidden * 2;
    let mut prefetch_leads = Vec::new();

    let push_prog = |progs: &mut Vec<ProgramDesc>,
                     reg: &mut KernelRegistry,
                     name: String,
                     layer: Option<usize>,
                     op: OpKind,
                     grid: CoreRange,
                     noc_port: u8,
                     l1_scratch_bytes: u32,
                     dram_bytes: u64,
                     weight_ring_bytes: u32,
                     kernel_variant: &str,
                     mesh_route: Option<MeshRoute>| {
        let kb = kernel_size_for(op);
        let kid = reg.id_for(op, kb);
        let id = progs.len();
        progs.push(ProgramDesc {
            id,
            name,
            layer,
            op,
            grid,
            noc_port,
            kernel_id: kid,
            kernel_bytes: kb,
            args_bytes: 256,
            l1_scratch_bytes,
            dram_bytes,
            weight_ring_bytes,
            kernel_variant: kernel_variant.to_string(),
            mesh_route,
        });
    };

    push_prog(
        &mut programs,
        &mut reg,
        "embed".into(),
        None,
        OpKind::Embed,
        CoreRange::assign(64),
        0,
        64 << 10,
        (model.vocab as u64) * hidden * 2 / (shards as u64),
        0,
        "embed.rows",
        None,
    );

    let vision_plan = if opts.include_vision {
        model.vision.as_ref().map(|v| {
            push_prog(
                &mut programs,
                &mut reg,
                "vision.encoder".into(),
                None,
                OpKind::VisionPatches,
                CoreRange::full_grid(),
                1,
                256 << 10,
                v.encoder_weight_bytes_bf16(),
                0,
                "vision.patches",
                None,
            );
            VisionPlan {
                layers: v.layers,
                patch_size: v.patch,
                merge_size: v.merge,
                max_tokens: v.max_tokens,
                max_patches: v.max_patches(),
                encoder_weight_bytes: v.encoder_weight_bytes_bf16(),
            }
        })
    } else {
        None
    };

    for l in 0..model.depth {
        // Optional per-layer n-gram/PLE lookup (Qwen4).
        if let Some(ng) = &model.ngram {
            if ng.layers.contains(&l) {
                let variant = choose_kernel("ngram.gate", opts.batch_rows, false, alone, true, 1);
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.ngram"),
                    Some(l),
                    OpKind::NGramLookup,
                    CoreRange::assign(110),
                    0,
                    128 << 10,
                    ng.card_cache_bytes(),
                    0,
                    variant,
                    None,
                );
            }
        }

        // Residual stream gating/scaling prelude.
        match model.residual {
            crate::spec::ResidualKind::GatedStreams => {
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.gated_streams"),
                    Some(l),
                    OpKind::GatedStreams,
                    CoreRange::assign(64),
                    0,
                    64 << 10,
                    hidden * (model.residual_streams as u64) * 2,
                    0,
                    "gated.streams",
                    None,
                );
            }
            crate::spec::ResidualKind::ScaledStreams => {
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.scaled_streams"),
                    Some(l),
                    OpKind::ScaledStreams,
                    CoreRange::assign(64),
                    0,
                    48 << 10,
                    hidden * (model.residual_streams as u64) * 2,
                    0,
                    "scaled.streams",
                    None,
                );
            }
            _ => {
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.residual"),
                    Some(l),
                    OpKind::Residual,
                    CoreRange::assign(64),
                    0,
                    48 << 10,
                    row_bytes,
                    0,
                    "residual.rms",
                    None,
                );
            }
        }

        // Mixer op.
        match model.layer_mixers[l] {
            MixerKind::LinearDelta => {
                let kdim = model.linear_k_dim.unwrap_or(128) as u64;
                let vdim = model.linear_v_dim.unwrap_or(64) as u64;
                let vheads = model.linear_v_heads.unwrap_or(24) as u64;
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.conv"),
                    Some(l),
                    OpKind::Conv,
                    CoreRange::assign(64),
                    1,
                    32 << 10,
                    vheads * (kdim + vdim) * 4,
                    0,
                    "conv.silu",
                    None,
                );
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.delta_net"),
                    Some(l),
                    OpKind::DeltaNet,
                    CoreRange::full_grid(),
                    0,
                    192 << 10,
                    vheads * kdim * vdim * 4 / (shards as u64),
                    64 << 10,
                    "delta.recurrence",
                    None,
                );
                prefetch_leads.push(15);
            }
            MixerKind::GroupedSliding | MixerKind::GroupedFull | MixerKind::GroupedSparse => {
                let variant = choose_kernel(
                    "attention.heads",
                    opts.batch_rows,
                    matches!(model.layer_mixers[l], MixerKind::GroupedSparse),
                    alone,
                    true,
                    layout.parts / shards,
                );
                let route = all_reduce_route(topology, shards, row_bytes);
                if let Some(ref r) = route {
                    mesh_routes.push(r.clone());
                }
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.attention"),
                    Some(l),
                    OpKind::Attention,
                    CoreRange::full_grid(),
                    0,
                    224 << 10,
                    hidden * (model.heads as u64) * (model.head_dim as u64) / (shards as u64),
                    64 << 10,
                    variant,
                    route,
                );
                prefetch_leads.push(10);
            }
            MixerKind::MlaAttention => unreachable!(),
        }

        // FFN / MoE op.
        match model.layer_ffns[l] {
            FfnKind::Dense => {
                let inner = model.dense_inner.unwrap_or(model.hidden * 3) as u64;
                let variant =
                    choose_kernel("projection.linear", opts.batch_rows, false, alone, true, 1);
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.dense"),
                    Some(l),
                    OpKind::Dense,
                    CoreRange::full_grid(),
                    0,
                    192 << 10,
                    3 * hidden * inner / (shards as u64),
                    96 << 10,
                    variant,
                    None,
                );
                prefetch_leads.push(20);
            }
            FfnKind::Mixture | FfnKind::MoE => {
                let experts = model.moe_experts.unwrap_or(256) as u64;
                let top_k = model.moe_top_k.unwrap_or(8) as u64;
                let inner = model.moe_inner.unwrap_or(512) as u64;
                let r_variant = choose_kernel("router", opts.batch_rows, false, alone, true, 1);
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.router"),
                    Some(l),
                    OpKind::MoERouter,
                    CoreRange::assign(64),
                    1,
                    64 << 10,
                    hidden * experts * 2,
                    0,
                    r_variant,
                    None,
                );
                let route = all_reduce_route(topology, shards, row_bytes);
                if let Some(ref r) = route {
                    mesh_routes.push(r.clone());
                }
                push_prog(
                    &mut programs,
                    &mut reg,
                    format!("layer.{l}.experts"),
                    Some(l),
                    OpKind::MoEExperts,
                    CoreRange::full_grid(),
                    0,
                    256 << 10,
                    2 * hidden * inner * top_k / (shards as u64),
                    128 << 10,
                    "moe.topk",
                    route,
                );
                prefetch_leads.push(8);
            }
            FfnKind::None => {}
        }

        if shards > 1 {
            let route = all_reduce_route(topology, shards, row_bytes);
            if let Some(ref r) = route {
                mesh_routes.push(r.clone());
            }
            push_prog(
                &mut programs,
                &mut reg,
                format!("layer.{l}.all_reduce"),
                Some(l),
                OpKind::AllReduceSum,
                CoreRange::assign(32),
                1,
                32 << 10,
                row_bytes,
                0,
                "sum.cards",
                route,
            );
        }
    }

    if shards > 1 {
        push_prog(
            &mut programs,
            &mut reg,
            "weight_ring.prefetch".into(),
            None,
            OpKind::WeightRingPrefetch,
            CoreRange::assign(16),
            1,
            32 << 10,
            0,
            256 << 10,
            "ahead.ring",
            None,
        );
    }

    let head_variant = choose_kernel("projection.linear", opts.batch_rows, false, alone, true, 1);
    push_prog(
        &mut programs,
        &mut reg,
        "vocab.head".into(),
        None,
        OpKind::VocabHead,
        CoreRange::full_grid(),
        0,
        192 << 10,
        (model.vocab as u64) * hidden / (shards as u64),
        0,
        head_variant,
        None,
    );

    if opts.include_draft {
        if let Some(crate::spec::DraftKind::DFlash2 {
            layers,
            block,
            candidates,
            ..
        }) = &model.draft
        {
            push_prog(
                &mut programs,
                &mut reg,
                format!("draft.dflash2.{layers}l.b{block}"),
                None,
                OpKind::DFlash2Draft,
                CoreRange::full_grid(),
                0,
                160 << 10,
                (*layers as u64) * hidden * (*candidates as u64) * 2,
                0,
                "dflash2.block",
                None,
            );
        }
    }

    let total_dram_bytes = programs
        .iter()
        .fold(0u64, |acc, p| acc.saturating_add(p.dram_bytes));
    let peak_l1_per_core = programs
        .iter()
        .map(|p| p.l1_scratch_bytes)
        .max()
        .unwrap_or(0);
    let weight_ring_plan = if shards > 1 {
        Some(WeightRingPlan {
            ring_bytes: 256 << 10,
            prefetch_ops: prefetch_leads.len(),
            lead_us: prefetch_leads,
        })
    } else {
        None
    };

    Ok(ModelGraphPlan {
        model_id: model.id,
        family: ModelFamily::Nn,
        topology,
        layout_name: layout.name(),
        batch_rows: opts.batch_rows,
        seq_len: opts.seq_len,
        programs,
        total_dram_bytes,
        peak_l1_per_core,
        kernel_ring_size,
        kernel_ring_stall_ns: 0,
        kernel_placements: Vec::new(),
        mesh_routes,
        room_report,
        spec_tree_plan: None,
        engram_plan: None,
        vision_plan,
        weight_ring_plan,
    })
}

fn build_v41_graph(
    model: &ModelArchSpec,
    layout: &LayoutPlan,
    topology: MeshTopology,
    room_report: RoomFeasibility,
    opts: &GraphOptions,
) -> Result<ModelGraphPlan> {
    let mut reg = KernelRegistry::new();
    let mut programs = Vec::new();
    let mut mesh_routes = Vec::new();
    let shards = layout.shards();
    let alone = shards == 1;
    let ring_bytes = if opts.prefill {
        P150A_HEADS_KERNEL_RING_BYTES
    } else {
        P150A_KERNEL_RING_BYTES
    };
    let kernel_ring_size = TT_METAL_BASE_RING_BYTES + ring_bytes;
    let hidden = model.hidden as u64;
    let row_bytes = (opts.batch_rows as u64) * hidden * 2;
    let mut prefetch_leads = Vec::new();

    let mut push_prog = |name: String,
                         layer: Option<usize>,
                         op: OpKind,
                         grid: CoreRange,
                         noc_port: u8,
                         l1_scratch_bytes: u32,
                         dram_bytes: u64,
                         weight_ring_bytes: u32,
                         kernel_variant: &str,
                         mesh_route: Option<MeshRoute>| {
        let kb = kernel_size_for(op);
        let kid = reg.id_for(op, kb);
        let id = programs.len();
        programs.push(ProgramDesc {
            id,
            name,
            layer,
            op,
            grid,
            noc_port,
            kernel_id: kid,
            kernel_bytes: kb,
            args_bytes: 256,
            l1_scratch_bytes,
            dram_bytes,
            weight_ring_bytes,
            kernel_variant: kernel_variant.to_string(),
            mesh_route,
        });
    };

    push_prog(
        "embed".into(),
        None,
        OpKind::Embed,
        CoreRange::assign(64),
        0,
        64 << 10,
        (model.vocab as u64) * hidden * 2 / (shards as u64),
        0,
        "embed.v41",
        None,
    );

    let vision_plan = if opts.include_vision {
        model.vision.as_ref().map(|v| {
            push_prog(
                "vision.encoder".into(),
                None,
                OpKind::VisionPatches,
                CoreRange::full_grid(),
                1,
                256 << 10,
                v.encoder_weight_bytes_bf16(),
                0,
                "vision.patches",
                None,
            );
            VisionPlan {
                layers: v.layers,
                patch_size: v.patch,
                merge_size: v.merge,
                max_tokens: v.max_tokens,
                max_patches: v.max_patches(),
                encoder_weight_bytes: v.encoder_weight_bytes_bf16(),
            }
        })
    } else {
        None
    };

    let engram_plan = model.ngram.as_ref().map(|ng| EngramPlan {
        layers: ng.layers.clone(),
        heads_per_layer: ng.rows_per_token(),
        dim: ng.dim,
        card_cache_bytes: ng.card_cache_bytes(),
        host_cache_bytes: ng.host_cache_bytes(),
        upload_scratch_bytes: (opts.batch_rows * ng.rows_per_token() * ng.dim) as u32,
    });

    for l in 0..model.depth {
        // Engram lookup layers (1 and 14).
        if let Some(ep) = &engram_plan {
            if ep.layers.contains(&l) {
                push_prog(
                    format!("layer.{l}.engram"),
                    Some(l),
                    OpKind::EngramLookup,
                    CoreRange::assign(64),
                    0,
                    ep.upload_scratch_bytes.min(256 << 10),
                    ep.card_cache_bytes,
                    0,
                    "v41_engram_gather",
                    None,
                );
            }
        }

        // Hyper-connection 4-stream gate projection + 20-iter Sinkhorn normalization.
        let gate_card = choose_kernel("gates.card", opts.batch_rows, false, alone, true, 1);
        let gate_variant = choose_kernel("gates", opts.batch_rows, false, alone, true, 1);
        push_prog(
            format!("layer.{l}.hc_gates"),
            Some(l),
            OpKind::HyperConnectionGates,
            CoreRange::assign(64),
            0,
            64 << 10,
            hidden * 24 * 4,
            0,
            gate_variant,
            None,
        );
        push_prog(
            format!("layer.{l}.hc_sinkhorn"),
            Some(l),
            OpKind::HyperConnectionSinkhorn,
            CoreRange::assign(32),
            1,
            32 << 10,
            hidden * 4 * 2,
            0,
            gate_card,
            None,
        );

        // DSA indexer on source/selector layers.
        if model.index_sources.contains(&l) {
            push_prog(
                format!("layer.{l}.dsa_indexer"),
                Some(l),
                OpKind::DsaIndexer,
                CoreRange::assign(96),
                1,
                160 << 10,
                (model.index_heads.unwrap_or(32) as u64)
                    * (model.index_dim.unwrap_or(128) as u64)
                    * hidden
                    / (shards as u64),
                0,
                if opts.seq_len <= 2_048 {
                    "index.short"
                } else if shards >= 4 {
                    "index.cards"
                } else {
                    "index.hub"
                },
                None,
            );
        }

        // MLA attention with compressed KV + sliding window.
        let has_lookup = l >= 2;
        let q_variant = choose_kernel(
            "attention.query",
            opts.batch_rows,
            has_lookup,
            alone,
            true,
            1,
        );
        let route = all_reduce_route(topology, shards, row_bytes);
        if let Some(ref r) = route {
            mesh_routes.push(r.clone());
        }
        push_prog(
            format!("layer.{l}.mla_attention"),
            Some(l),
            OpKind::MlaAttention,
            CoreRange::full_grid(),
            0,
            256 << 10,
            hidden * (model.q_rank.unwrap_or(1_280) as u64) * 2 / (shards as u64),
            128 << 10,
            q_variant,
            route,
        );
        prefetch_leads.push(12);

        // 384-expert router + TB1920/BFP2 streaming experts + shared expert.
        let r_variant = choose_kernel("router", opts.batch_rows, false, alone, true, 1);
        push_prog(
            format!("layer.{l}.router"),
            Some(l),
            OpKind::MoERouter,
            CoreRange::assign(64),
            1,
            64 << 10,
            hidden * (model.moe_experts.unwrap_or(384) as u64) * 2,
            0,
            r_variant,
            None,
        );
        let moe_route = all_reduce_route(topology, shards, row_bytes);
        if let Some(ref r) = moe_route {
            mesh_routes.push(r.clone());
        }
        // TB1920 packet = 1920 B (transpose of T1792-I 1792 B) for 384-expert top-6 streaming.
        push_prog(
            format!("layer.{l}.experts_tb1920"),
            Some(l),
            OpKind::RoutedExpertsTb1920,
            CoreRange::full_grid(),
            0,
            256 << 10,
            (model.moe_top_k.unwrap_or(6) as u64) * 1_920 * 1_024 / (shards as u64),
            192 << 10,
            "experts.tb1920",
            moe_route,
        );
        push_prog(
            format!("layer.{l}.shared_expert"),
            Some(l),
            OpKind::SharedExpert,
            CoreRange::assign(64),
            1,
            96 << 10,
            3 * hidden * (model.moe_shared_inner.unwrap_or(2_304) as u64) / 2,
            0,
            "shared.bfp4",
            None,
        );
        prefetch_leads.push(8);

        if shards > 1 {
            let fabric_route = all_reduce_route(topology, shards, row_bytes);
            if let Some(ref r) = fabric_route {
                mesh_routes.push(r.clone());
            }
            push_prog(
                format!("layer.{l}.fabric_route"),
                Some(l),
                OpKind::FabricMeshRoute,
                CoreRange::assign(22),
                1,
                32 << 10,
                row_bytes,
                0,
                "direct_wire.2x2",
                fabric_route,
            );
        }
    }

    push_prog(
        "vocab.head".into(),
        None,
        OpKind::VocabHead,
        CoreRange::full_grid(),
        0,
        192 << 10,
        (model.vocab as u64) * hidden / (shards as u64),
        0,
        choose_kernel("projection.linear", opts.batch_rows, false, alone, true, 1),
        None,
    );

    let spec_tree_plan = if opts.include_draft {
        let tree = SpecTreePlan::new(4, &[(5, 2)])?;
        push_prog(
            "draft.dspark".into(),
            None,
            OpKind::DSparkDraft,
            CoreRange::full_grid(),
            0,
            192 << 10,
            3 * hidden * 2_304,
            0,
            "dspark.3l",
            None,
        );
        push_prog(
            "draft.spec_tree_verify".into(),
            None,
            OpKind::SpecTreeVerify,
            CoreRange::assign(64),
            1,
            64 << 10,
            (tree.width as u64) * row_bytes,
            0,
            "draft_tree.reloc",
            None,
        );
        Some(tree)
    } else {
        None
    };

    let total_dram_bytes = programs
        .iter()
        .fold(0u64, |acc, p| acc.saturating_add(p.dram_bytes));
    let peak_l1_per_core = programs
        .iter()
        .map(|p| p.l1_scratch_bytes)
        .max()
        .unwrap_or(0);
    let weight_ring_plan = Some(WeightRingPlan {
        ring_bytes: 192 << 10,
        prefetch_ops: prefetch_leads.len(),
        lead_us: prefetch_leads,
    });

    Ok(ModelGraphPlan {
        model_id: model.id,
        family: ModelFamily::V41,
        topology,
        layout_name: layout.name(),
        batch_rows: opts.batch_rows,
        seq_len: opts.seq_len,
        programs,
        total_dram_bytes,
        peak_l1_per_core,
        kernel_ring_size,
        kernel_ring_stall_ns: 0,
        kernel_placements: Vec::new(),
        mesh_routes,
        room_report,
        spec_tree_plan,
        engram_plan,
        vision_plan,
        weight_ring_plan,
    })
}

/// Validates a `ModelGraphPlan` against the P150A core grid, `RoomBudget`, and
/// `rapidtt_core::ops::kernel_places_try`.
pub fn validate_graph(
    plan: &mut ModelGraphPlan,
    machine: &MachineSpec,
    _precision: &PrecisionSpec,
) -> Result<()> {
    let card = machine.card_spec(0)?;
    for prog in &plan.programs {
        if !prog.grid.within(card.grid_x, card.grid_y) {
            return Err(HwError::PlacementFailed(format!(
                "program '{}' grid {:?} exceeds card {}x{}",
                prog.name, prog.grid, card.grid_x, card.grid_y
            )));
        }
        if prog.l1_scratch_bytes > card.usable_l1_bytes() {
            return Err(HwError::BudgetExceeded(format!(
                "program '{}' L1 scratch {} exceeds usable {} bytes",
                prog.name,
                prog.l1_scratch_bytes,
                card.usable_l1_bytes()
            )));
        }
    }

    if plan.peak_l1_per_core > plan.room_report.usable_l1_per_core_bytes {
        return Err(HwError::BudgetExceeded(format!(
            "peak L1 {} exceeds room budget {}",
            plan.peak_l1_per_core, plan.room_report.usable_l1_per_core_bytes
        )));
    }

    let kernels: Vec<i32> = plan.programs.iter().map(|p| p.kernel_id).collect();
    let rest: Vec<u32> = plan.programs.iter().map(|p| p.args_bytes).collect();
    let big: Vec<u32> = plan.programs.iter().map(|p| p.kernel_bytes).collect();
    let mut out = vec![0i64; plan.programs.len() * 2];

    let stall_ns = kernel_places_try(&kernels, &rest, &big, plan.kernel_ring_size, &mut out)?;
    if stall_ns < 0 {
        return Err(HwError::PlacementFailed(format!(
            "kernel_places_try returned -1 for {} with ring_size={}",
            plan.model_id.as_str(),
            plan.kernel_ring_size
        )));
    }

    plan.kernel_ring_stall_ns = stall_ns;
    plan.kernel_placements = out
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| (a, b))
        .collect();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rapidtt_core::PrecisionLevel;

    #[test]
    fn builds_and_validates_all_five_model_graphs() {
        let cases = [
            (
                ModelId::DeepSeekV41Flash,
                PrecisionLevel::Standard,
                2,
                2,
                128,
            ),
            (ModelId::MuseGlimmer15, PrecisionLevel::Standard, 1, 2, 128),
            (ModelId::Qwen435BA3B, PrecisionLevel::Standard, 1, 2, 128),
            (ModelId::Mistral5Nano, PrecisionLevel::Standard, 1, 2, 128),
            (ModelId::Mistral5Flash, PrecisionLevel::Standard, 2, 2, 256),
        ];

        for (id, level, hosts, cards_per_host, ram_gib) in cases {
            let model = ModelArchSpec::from_id(id);
            let precision = PrecisionSpec::for_model(id, level).unwrap();
            let pcie = vec![[5, 16]; cards_per_host];
            let machine = MachineSpec::cluster_p150a(hosts, cards_per_host, ram_gib, pcie).unwrap();
            let layout = LayoutPlan::preset(&model, hosts * cards_per_host).unwrap();
            let opts = GraphOptions {
                include_vision: true,
                include_draft: true,
                ..GraphOptions::default()
            };

            let plan = build_graph(&model, &machine, &precision, &layout, &opts).unwrap();
            assert_eq!(plan.model_id, id);
            assert!(plan.room_report.fits, "{} should fit", id.as_str());
            assert!(plan.kernel_ring_stall_ns >= 0);
            assert_eq!(plan.kernel_placements.len(), plan.programs.len());
            assert!(plan.vision_plan.is_some());
            assert!(plan.count_op(OpKind::Embed) == 1);
            assert!(plan.count_op(OpKind::VocabHead) == 1);

            if id == ModelId::DeepSeekV41Flash {
                assert_eq!(plan.family, ModelFamily::V41);
                assert_eq!(plan.topology, MeshTopology::Mesh2x2);
                assert_eq!(plan.count_op(OpKind::MlaAttention), 40);
                assert_eq!(plan.count_op(OpKind::DsaIndexer), 8);
                assert_eq!(plan.count_op(OpKind::HyperConnectionGates), 40);
                assert_eq!(plan.count_op(OpKind::HyperConnectionSinkhorn), 40);
                assert_eq!(plan.count_op(OpKind::RoutedExpertsTb1920), 40);
                assert_eq!(plan.count_op(OpKind::EngramLookup), 2);
                assert_eq!(plan.count_op(OpKind::FabricMeshRoute), 40);
                assert_eq!(plan.count_op(OpKind::SpecTreeVerify), 1);
                assert!(plan.engram_plan.is_some());
                assert!(plan.spec_tree_plan.is_some());
            } else {
                assert_eq!(plan.family, ModelFamily::Nn);
                assert!(plan.weight_ring_plan.is_some());
            }
            if id == ModelId::MuseGlimmer15 {
                assert_eq!(plan.count_op(OpKind::DFlash2Draft), 1);
                assert_eq!(plan.count_op(OpKind::Dense), 52);
            }
            if id == ModelId::Qwen435BA3B {
                assert_eq!(plan.count_op(OpKind::DeltaNet), 30);
                assert_eq!(plan.count_op(OpKind::Attention), 10);
                assert_eq!(plan.count_op(OpKind::NGramLookup), 1);
                assert_eq!(plan.count_op(OpKind::GatedStreams), 40);
            }
            if matches!(id, ModelId::Mistral5Nano | ModelId::Mistral5Flash) {
                assert!(plan.count_op(OpKind::DeltaNet) > 0);
                assert!(plan.count_op(OpKind::ScaledStreams) == model.depth);
                assert!(plan.count_op(OpKind::MoEExperts) > 0);
            }
        }
    }

    #[test]
    fn rejects_undersized_ring_in_validate_graph() {
        let model = ModelArchSpec::from_id(ModelId::Mistral5Nano);
        let precision =
            PrecisionSpec::for_model(ModelId::Mistral5Nano, PrecisionLevel::Standard).unwrap();
        let machine = MachineSpec::local_p150a(1, 128, vec![[5, 16]]).unwrap();
        let layout = LayoutPlan::preset(&model, 1).unwrap();
        let mut plan = build_graph(
            &model,
            &machine,
            &precision,
            &layout,
            &GraphOptions::default(),
        )
        .unwrap();
        plan.kernel_ring_size = 512; // too small for any kernel binary
        assert!(matches!(
            validate_graph(&mut plan, &machine, &precision),
            Err(HwError::PlacementFailed(_))
        ));
    }

    #[test]
    fn core_range_and_spec_tree_bounds() {
        assert_eq!(CoreRange::full_grid().count(), 110);
        assert!(CoreRange::new(0, 0, 11, 0).is_err());
        let tree = SpecTreePlan::new(4, &[(5, 2)]).unwrap();
        assert_eq!(tree.width, 6);
        assert!(SpecTreePlan::new(5, &[(5, 2)]).is_err());
    }
}

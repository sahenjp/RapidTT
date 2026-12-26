//! Hardware, spec, DMA, multi-host transport, Blackhole ELF loader, and graph planner crate.

pub mod dma;
pub mod elf;
pub mod error;
pub mod graphs;
pub mod launch;
pub mod spec;
pub mod transport;

pub use dma::{
    device_file_for_bdf, discover_devices, discover_devices_at, fadvise_dontneed, HostMailbox,
    MemoryPortState, PcieTlbWindow, PinnedBuffer, ServiceCorePlan, TenstorrentDevice,
    DMA_ALIGN_BYTES, HUGE_PAGE_BYTES, MAILBOX_SIZE_BYTES,
};
pub use elf::{
    Elf32Header, ElfSection, ElfSegment, RiscvElf, ELF_CLASS_32, ELF_DATA_LSB, EM_RISCV,
};
pub use error::{HwError, Result};
pub use graphs::{
    build_graph, validate_graph, CoreRange, EngramPlan, GraphOptions, MeshRoute, MeshTopology,
    ModelGraphPlan, OpKind, ProgramDesc, SpecTreePlan, VisionPlan, WeightRingPlan,
};
pub use launch::{
    load_device_elf, prepare_launch, BhCbConfig, BhLaunch, BH_L1_MAILBOX_BASE, BH_LAUNCH_BYTES,
};
pub use spec::{
    choose_kernel, first_primes, CardSpec, DraftKind, ExpertPacking, FfnKind, FormatKind,
    LayoutPlan, MachineSpec, MixerKind, ModelArchSpec, ModelFamily, ModelId, NgramBudget,
    NnRoomEntry, PrecisionSpec, ResidualKind, RoomBudget, RoomFeasibility, StateKind, StatePlane,
    V41RoomTable, VisionBudget,
};
pub use transport::{
    decode_request, encode_request, format_event_line, format_request_record, format_stop_line,
    parse_control_line, sha256_hex, validate_request_id, ControlLine, DecisionFrame, Frame,
    FrameStream, Opcode, RequestHeader,
};

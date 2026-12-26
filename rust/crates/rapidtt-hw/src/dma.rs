//! Linux Tenstorrent device discovery, RAII pinned host DMA buffers, PCIe/TLB descriptors,
//! memory-port equalization metadata, service-core planning, and host mailbox polling.

use std::fs::{self, File};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};

use rapidtt_core::ops::await_words;
use serde::{Deserialize, Serialize};

use crate::error::{HwError, Result};
use crate::spec::{BLACKHOLE_DRAM_BANKS, P150A_GRID_X};

/// 2 MiB transparent huge page alignment for IOMMU efficiency.
pub const HUGE_PAGE_BYTES: usize = 2 << 20;
/// Required alignment of PCIe DMA addresses for Blackhole readers.
pub const DMA_ALIGN_BYTES: u64 = 64;
/// Default mailbox ring bytes per card (`nn/mail.py`: `4 * HUGE`).
pub const MAILBOX_SIZE_BYTES: usize = 4 * HUGE_PAGE_BYTES;
/// Base address of NoC memory-controller registers.
pub const NOC_REG_BASE: u64 = 1_u64 << 40;
/// Offset of the 3 per-bank port arbitration weight words.
pub const NOC_PORT_WEIGHTS_OFFSET: u64 = 0xfc10_5830;
/// Bitmask for a single port arbitration weight (0..=7).
pub const NOC_PORT_WEIGHT_MASK: u32 = 7;
/// Read-only IOMMU pin flag (`TT_DMA_FLAG_READ_ONLY`, KMD >= 2.9).
pub const TT_DMA_FLAG_READ_ONLY: u32 = 1 << 3;
/// Patience window for borrowed dispatcher-column kernels to acknowledge stop.
pub const ASIDE_PATIENCE_SECS: f64 = 5.0;
/// Maximum number of borrowed service cores in the Blackhole dispatcher column.
pub const ASIDE_MAX_CORES: usize = 7;
/// Sysfs root for Tenstorrent devices.
pub const TENSTORRENT_SYSFS_ROOT: &str = "/sys/class/tenstorrent";
/// Device node directory for Tenstorrent devices.
pub const TENSTORRENT_DEV_ROOT: &str = "/dev/tenstorrent";

/// Discovered Tenstorrent device metadata from `/dev/tenstorrent/*` and `/sys/class/tenstorrent/*`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TenstorrentDevice {
    pub index: usize,
    pub dev_path: PathBuf,
    pub sysfs_path: PathBuf,
    pub pci_bdf: Option<String>,
    pub card_type: String,
    pub pcie_gen: u32,
    pub pcie_lanes: u32,
    pub gddr_gib: usize,
}

impl TenstorrentDevice {
    /// Returns true if the card reports a recognized PCIe BDF (MMIO-attached).
    pub fn is_mmio(&self) -> bool {
        self.pci_bdf.is_some()
    }
}

fn pcie_gen_from_speed(speed_str: &str) -> u32 {
    let token = speed_str.split_whitespace().next().unwrap_or("");
    let gts: f64 = token.parse().unwrap_or(0.0);
    match gts.round() as u32 {
        2 | 3 => 1,
        5 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        64 => 6,
        _ => 4,
    }
}

/// Discovers Tenstorrent cards on the live Linux host.
pub fn discover_devices() -> Result<Vec<TenstorrentDevice>> {
    discover_devices_at(Path::new("/"))
}

/// Discovers Tenstorrent cards under a custom root directory (for mock sysfs/devfs tests).
pub fn discover_devices_at(root: &Path) -> Result<Vec<TenstorrentDevice>> {
    let dev_dir = root.join("dev/tenstorrent");
    let mut indices = Vec::new();
    if let Ok(entries) = fs::read_dir(&dev_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(s) = name.to_str() {
                if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(idx) = s.parse::<usize>() {
                        indices.push(idx);
                    }
                }
            }
        }
    }
    indices.sort_unstable();

    let mut devices = Vec::with_capacity(indices.len());
    for index in indices {
        let dev_path = dev_dir.join(index.to_string());
        let sysfs_path = root.join(format!("sys/class/tenstorrent/tenstorrent!{index}"));
        let speed =
            fs::read_to_string(sysfs_path.join("device/current_link_speed")).unwrap_or_default();
        let width =
            fs::read_to_string(sysfs_path.join("device/current_link_width")).unwrap_or_default();
        let card_type = fs::read_to_string(sysfs_path.join("tt_card_type"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let pci_bdf = fs::read_link(sysfs_path.join("device"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .or_else(|| {
                fs::read_to_string(sysfs_path.join("device/pci_bdf"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        let gddr_gib = if card_type.starts_with("p100") {
            28
        } else {
            32
        };
        devices.push(TenstorrentDevice {
            index,
            dev_path,
            sysfs_path,
            pci_bdf,
            card_type,
            pcie_gen: pcie_gen_from_speed(speed.trim()),
            pcie_lanes: width.trim().parse().unwrap_or(16),
            gddr_gib,
        });
    }
    Ok(devices)
}

/// Resolves the `/dev/tenstorrent/N` path for a chip matching `pci_bdf`.
pub fn device_file_for_bdf(root: &Path, pci_bdf: &str) -> Result<PathBuf> {
    discover_devices_at(root)?
        .into_iter()
        .find(|d| d.pci_bdf.as_deref() == Some(pci_bdf))
        .map(|d| d.dev_path)
        .ok_or_else(|| HwError::DeviceNotFound(format!("no MMIO card matches PCI BDF '{pci_bdf}'")))
}

/// Drops a weight file from the Linux page cache (`POSIX_FADV_DONTNEED`) to free 2 MiB pages.
pub fn fadvise_dontneed(path: &Path) -> Result<()> {
    let file = File::open(path)?;
    let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    if rc != 0 {
        return Err(HwError::Io(std::io::Error::from_raw_os_error(rc)));
    }
    Ok(())
}

/// RAII pinned host DMA buffer backed by anonymous `mmap` with THP and `mlock` best-effort.
pub struct PinnedBuffer {
    raw_ptr: NonNull<u8>,
    raw_len: usize,
    aligned_offset: usize,
    usable_len: usize,
    mapped_len: usize,
    huge_requested: bool,
    locked: bool,
}

// The mapping is process-private anonymous memory with exclusive `&mut` access for writes.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    /// Allocates an anonymous buffer suitable for PCIe DMA, aligned to 2 MiB when `len >= 2 MiB`.
    pub fn allocate(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(HwError::InvalidArgument(
                "DMA buffer length must be > 0".into(),
            ));
        }
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if page_size > 0 {
            page_size as usize
        } else {
            4096
        };

        let huge_requested = len >= HUGE_PAGE_BYTES;
        let (mapped_len, raw_len) = if huge_requested {
            let aligned = len
                .checked_add(HUGE_PAGE_BYTES - 1)
                .ok_or_else(|| HwError::DmaError("buffer size overflow".into()))?
                / HUGE_PAGE_BYTES
                * HUGE_PAGE_BYTES;
            let raw = aligned
                .checked_add(HUGE_PAGE_BYTES)
                .ok_or_else(|| HwError::DmaError("buffer allocation overflow".into()))?;
            (aligned, raw)
        } else {
            let aligned = len
                .checked_add(page_size - 1)
                .ok_or_else(|| HwError::DmaError("buffer size overflow".into()))?
                / page_size
                * page_size;
            (aligned, aligned)
        };

        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(HwError::Io(std::io::Error::last_os_error()));
        }
        let raw_ptr = NonNull::new(raw as *mut u8)
            .ok_or_else(|| HwError::DmaError("mmap returned null".into()))?;

        let raw_addr = raw_ptr.as_ptr() as usize;
        let aligned_offset = if huge_requested {
            let rem = raw_addr % HUGE_PAGE_BYTES;
            if rem == 0 {
                0
            } else {
                HUGE_PAGE_BYTES - rem
            }
        } else {
            0
        };
        let aligned_ptr = unsafe { raw_ptr.as_ptr().add(aligned_offset) };

        if huge_requested {
            unsafe {
                let _ = libc::madvise(
                    aligned_ptr as *mut libc::c_void,
                    mapped_len,
                    libc::MADV_HUGEPAGE,
                );
            }
        }

        // Fault in pages before mlock so no COW zero page remains under the DMA pin.
        let mut off = 0usize;
        while off < mapped_len {
            unsafe {
                aligned_ptr.add(off).write_volatile(0);
            }
            off += page_size;
        }

        let locked = unsafe { libc::mlock(aligned_ptr as *const libc::c_void, mapped_len) == 0 };

        Ok(Self {
            raw_ptr,
            raw_len,
            aligned_offset,
            usable_len: len,
            mapped_len,
            huge_requested,
            locked,
        })
    }

    /// Logical requested length in bytes.
    pub fn len(&self) -> usize {
        self.usable_len
    }

    /// Returns true if the buffer has zero length (always false for valid buffers).
    pub fn is_empty(&self) -> bool {
        self.usable_len == 0
    }

    /// Page- or huge-page-rounded length covered by the pin.
    pub fn mapped_len(&self) -> usize {
        self.mapped_len
    }

    /// Pointer to the aligned DMA payload region.
    pub fn as_ptr(&self) -> *const u8 {
        unsafe { self.raw_ptr.as_ptr().add(self.aligned_offset) }
    }

    /// Mutable pointer to the aligned DMA payload region.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        unsafe { self.raw_ptr.as_ptr().add(self.aligned_offset) }
    }

    /// Virtual address of the aligned DMA region.
    pub fn aligned_addr(&self) -> usize {
        self.as_ptr() as usize
    }

    /// Returns true if the aligned address and mapped size are 2 MiB aligned.
    pub fn is_huge_aligned(&self) -> bool {
        self.aligned_addr().is_multiple_of(HUGE_PAGE_BYTES)
            && self.mapped_len.is_multiple_of(HUGE_PAGE_BYTES)
    }

    /// Returns true if `MADV_HUGEPAGE` was requested for this buffer.
    pub fn huge_requested(&self) -> bool {
        self.huge_requested
    }

    /// Returns true if `mlock` succeeded for this buffer.
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// Immutable byte view of the usable payload span.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.usable_len) }
    }

    /// Mutable byte view of the usable payload span.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.usable_len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let aligned_ptr = unsafe { self.raw_ptr.as_ptr().add(self.aligned_offset) };
        unsafe {
            if self.locked {
                let _ = libc::munlock(aligned_ptr as *const libc::c_void, self.mapped_len);
            }
            let _ = libc::munmap(self.raw_ptr.as_ptr() as *mut libc::c_void, self.raw_len);
        }
    }
}

/// PCIe/TLB window descriptor for one pinned host segment mapped to a Blackhole card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PcieTlbWindow {
    pub dma_addr: u64,
    pub len: u32,
    pub xy: u32,
    pub read_only: bool,
    pub tlb_index: Option<u32>,
}

impl PcieTlbWindow {
    /// Constructs and validates a 64-byte aligned, non-overflowing DMA window descriptor.
    pub fn new(
        dma_addr: u64,
        len: u32,
        xy: u32,
        read_only: bool,
        tlb_index: Option<u32>,
    ) -> Result<Self> {
        if dma_addr == 0 || !dma_addr.is_multiple_of(DMA_ALIGN_BYTES) {
            return Err(HwError::DmaError(format!(
                "DMA address {dma_addr:#x} must be non-zero and {DMA_ALIGN_BYTES}-byte aligned"
            )));
        }
        if len == 0 {
            return Err(HwError::DmaError("DMA window length must be > 0".into()));
        }
        if dma_addr.checked_add(len as u64).is_none() {
            return Err(HwError::DmaError(
                "DMA window overflows 64-bit address space".into(),
            ));
        }
        Ok(Self {
            dma_addr,
            len,
            xy,
            read_only,
            tlb_index,
        })
    }

    /// Encodes the 16-word descriptor row matching `DMASegments.table` in `weight_dma.py`.
    pub fn to_segment_row(&self) -> [u32; 16] {
        let mut row = [0u32; 16];
        row[0] = (self.dma_addr & 0xffff_ffff) as u32;
        row[1] = (self.dma_addr >> 32) as u32;
        row[2] = self.xy;
        row[3] = self.len;
        if self.read_only {
            row[4] = TT_DMA_FLAG_READ_ONLY;
        }
        if let Some(idx) = self.tlb_index {
            row[5] = idx;
        }
        row
    }
}

/// Arbitration weights for the 3 NoC ports on each of the 8 Blackhole DRAM banks (`ports.py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPortState {
    pub weights: [[u32; 3]; BLACKHOLE_DRAM_BANKS],
}

impl MemoryPortState {
    /// Equalized port state (all weights set to 0).
    pub fn equalized() -> Self {
        Self {
            weights: [[0; 3]; BLACKHOLE_DRAM_BANKS],
        }
    }

    /// Returns true if any port has a non-zero arbitration weight left behind by another process.
    pub fn needs_equalize(&self) -> bool {
        self.weights
            .iter()
            .flatten()
            .any(|&w| (w & NOC_PORT_WEIGHT_MASK) != 0)
    }

    /// Returns the equalized port weights and whether any change was required.
    pub fn equalize(&mut self) -> bool {
        let changed = self.needs_equalize();
        for bank in &mut self.weights {
            for w in bank {
                *w &= !NOC_PORT_WEIGHT_MASK;
            }
        }
        changed
    }

    /// Register address on the NoC for `port` (`0..3`).
    pub fn port_register_addr(port: usize) -> Result<u64> {
        if port >= 3 {
            return Err(HwError::InvalidArgument(format!(
                "DRAM bank port {port} out of range 0..3"
            )));
        }
        Ok(NOC_REG_BASE + NOC_PORT_WEIGHTS_OFFSET + 4 * (port as u64))
    }
}

/// Layout plan for borrowed service cores in the Blackhole dispatcher column (`aside.py`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceCorePlan {
    pub cores: Vec<(u32, u32)>,
    pub stop_addr: u64,
    pub kernels_per_core: u32,
}

impl ServiceCorePlan {
    /// Assigns `count` cores from the dispatcher column (logical `x = P150A_GRID_X`).
    pub fn new(count: usize, stop_addr: u64, kernels_per_core: u32) -> Result<Self> {
        if count == 0 || count > ASIDE_MAX_CORES {
            return Err(HwError::InvalidArgument(format!(
                "service core count {count} must be in 1..={ASIDE_MAX_CORES}"
            )));
        }
        if !stop_addr.is_multiple_of(DMA_ALIGN_BYTES) {
            return Err(HwError::InvalidArgument(format!(
                "stop address {stop_addr:#x} must be {DMA_ALIGN_BYTES}-byte aligned"
            )));
        }
        if !(1..=2).contains(&kernels_per_core) {
            return Err(HwError::InvalidArgument(format!(
                "kernels_per_core {kernels_per_core} must be 1 or 2"
            )));
        }
        let cores = (0..count).map(|y| (P150A_GRID_X, y as u32)).collect();
        Ok(Self {
            cores,
            stop_addr,
            kernels_per_core,
        })
    }

    /// Checks whether the `[stop, ack0, ack1]` status words signal shutdown completion.
    pub fn all_stopped(&self, words: &[u32; 3]) -> bool {
        let acks = usize::from(words[1] == 1) + usize::from(words[2] == 1);
        words[0] == 1 && acks >= (self.kernels_per_core as usize)
    }
}

/// Host mailbox backed by atomic completion words, polling through `rapidtt_core::ops::await_words`.
pub struct HostMailbox {
    acks: Box<[AtomicU32]>,
    seq: u32,
    backing: PinnedBuffer,
    slot_stride_bytes: usize,
}

impl HostMailbox {
    /// Allocates a mailbox with `slots` completion slots and `slot_stride_bytes` payload stride.
    pub fn new(slots: usize, slot_stride_bytes: usize) -> Result<Self> {
        if slots == 0 {
            return Err(HwError::InvalidArgument(
                "mailbox slots must be >= 1".into(),
            ));
        }
        let stride = slot_stride_bytes
            .max(DMA_ALIGN_BYTES as usize)
            .div_ceil(DMA_ALIGN_BYTES as usize)
            * (DMA_ALIGN_BYTES as usize);
        let total = slots
            .checked_mul(stride)
            .ok_or_else(|| HwError::DmaError("mailbox backing size overflow".into()))?;
        let backing = PinnedBuffer::allocate(total)?;
        let acks: Vec<AtomicU32> = (0..slots).map(|_| AtomicU32::new(0)).collect();
        Ok(Self {
            acks: acks.into_boxed_slice(),
            seq: 0,
            backing,
            slot_stride_bytes: stride,
        })
    }

    /// Number of mailbox slots.
    pub fn slots(&self) -> usize {
        self.acks.len()
    }

    /// Writes `payload` into `slot` and returns the monotonic letter sequence number.
    pub fn publish_letter(&mut self, slot: usize, payload: &[u8]) -> Result<u32> {
        if slot >= self.acks.len() {
            return Err(HwError::InvalidArgument(format!(
                "mailbox slot {slot} out of range 0..{}",
                self.acks.len()
            )));
        }
        if payload.len() > self.slot_stride_bytes {
            return Err(HwError::DmaError(format!(
                "mailbox payload {} exceeds slot stride {}",
                payload.len(),
                self.slot_stride_bytes
            )));
        }
        let start = slot * self.slot_stride_bytes;
        let slice = self.backing.as_mut_slice();
        slice[start..start + payload.len()].copy_from_slice(payload);
        self.seq = self.seq.wrapping_add(1);
        Ok(self.seq)
    }

    /// Reads the payload bytes previously written to `slot`.
    pub fn read_slot(&self, slot: usize, len: usize) -> Result<&[u8]> {
        if slot >= self.acks.len() {
            return Err(HwError::InvalidArgument(format!(
                "mailbox slot {slot} out of range 0..{}",
                self.acks.len()
            )));
        }
        if len > self.slot_stride_bytes {
            return Err(HwError::DmaError(format!(
                "mailbox read length {len} exceeds slot stride {}",
                self.slot_stride_bytes
            )));
        }
        let start = slot * self.slot_stride_bytes;
        Ok(&self.backing.as_slice()[start..start + len])
    }

    /// Signals completion for `slot` with sequence `number` (release ordering).
    pub fn signal_ack(&self, slot: usize, number: u32) -> Result<()> {
        let word = self
            .acks
            .get(slot)
            .ok_or_else(|| HwError::InvalidArgument(format!("mailbox slot {slot} out of range")))?;
        word.store(number, Ordering::Release);
        Ok(())
    }

    /// Returns a reference to the atomic completion word for `slot`.
    pub fn ack_word(&self, slot: usize) -> Result<&AtomicU32> {
        self.acks
            .get(slot)
            .ok_or_else(|| HwError::InvalidArgument(format!("mailbox slot {slot} out of range")))
    }

    /// Busy-waits for `slot` to reach `number` via `rapidtt_core::ops::await_words`.
    pub fn await_ack(&self, slot: usize, number: u32, timeout_secs: f64) -> Result<()> {
        let word = self.ack_word(slot)?;
        let arrived = await_words(&[word], number, timeout_secs)?;
        if arrived {
            Ok(())
        } else {
            Err(HwError::MailboxTimeout {
                expected: number,
                timeout_secs,
            })
        }
    }

    /// Busy-waits for every mailbox slot to reach `number` via `rapidtt_core::ops::await_words`.
    pub fn await_all(&self, number: u32, timeout_secs: f64) -> Result<()> {
        let refs: Vec<&AtomicU32> = self.acks.iter().collect();
        let arrived = await_words(&refs, number, timeout_secs)?;
        if arrived {
            Ok(())
        } else {
            Err(HwError::MailboxTimeout {
                expected: number,
                timeout_secs,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    #[test]
    fn pinned_buffer_alloc_rw_and_drop() {
        let mut small = PinnedBuffer::allocate(4096).unwrap();
        assert_eq!(small.len(), 4096);
        assert!(small.mapped_len() >= 4096);
        small.as_mut_slice()[0..4].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(&small.as_slice()[0..4], &[0xde, 0xad, 0xbe, 0xef]);
        drop(small);

        let mut huge = PinnedBuffer::allocate(HUGE_PAGE_BYTES + 128).unwrap();
        assert!(huge.huge_requested());
        assert!(huge.is_huge_aligned());
        assert_eq!(huge.mapped_len(), 2 * HUGE_PAGE_BYTES);
        huge.as_mut_slice()[HUGE_PAGE_BYTES] = 42;
        assert_eq!(huge.as_slice()[HUGE_PAGE_BYTES], 42);
    }

    #[test]
    fn mailbox_polls_via_rapidtt_core_await_words() {
        let mailbox = Arc::new(HostMailbox::new(2, 128).unwrap());
        let mb_worker = Arc::clone(&mailbox);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            mb_worker.signal_ack(0, 7).unwrap();
            mb_worker.signal_ack(1, 7).unwrap();
        });
        mailbox.await_all(7, 1.0).unwrap();
        handle.join().unwrap();

        let err = mailbox.await_ack(0, 99, 0.005).unwrap_err();
        assert!(matches!(err, HwError::MailboxTimeout { expected: 99, .. }));
    }

    #[test]
    fn mailbox_publish_and_read_slot() {
        let mut mb = HostMailbox::new(2, 64).unwrap();
        let seq1 = mb.publish_letter(0, b"hello-bh").unwrap();
        let seq2 = mb.publish_letter(1, b"world-bh").unwrap();
        assert_eq!(seq1, 1);
        assert_eq!(seq2, 2);
        assert_eq!(mb.read_slot(0, 8).unwrap(), b"hello-bh");
        assert_eq!(mb.read_slot(1, 8).unwrap(), b"world-bh");
    }

    #[test]
    fn discovers_mock_tenstorrent_devices() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("rapidtt-hw-dev-{nanos}"));
        fs::create_dir_all(root.join("dev/tenstorrent")).unwrap();
        let sys0 = root.join("sys/class/tenstorrent/tenstorrent!0");
        fs::create_dir_all(sys0.join("device")).unwrap();
        fs::write(root.join("dev/tenstorrent/0"), b"").unwrap();
        fs::write(sys0.join("device/current_link_speed"), "32.0 GT/s PCIe\n").unwrap();
        fs::write(sys0.join("device/current_link_width"), "16\n").unwrap();
        fs::write(sys0.join("device/pci_bdf"), "0000:01:00.0\n").unwrap();
        fs::write(sys0.join("tt_card_type"), "p150a\n").unwrap();

        let devs = discover_devices_at(&root).unwrap();
        assert_eq!(devs.len(), 1);
        assert_eq!(devs[0].pcie_gen, 5);
        assert_eq!(devs[0].pcie_lanes, 16);
        assert_eq!(devs[0].gddr_gib, 32);
        assert!(devs[0].is_mmio());
        assert_eq!(
            device_file_for_bdf(&root, "0000:01:00.0").unwrap(),
            root.join("dev/tenstorrent/0")
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tlb_window_ports_and_service_cores() {
        let win = PcieTlbWindow::new(4096, 2048, 0x0102, true, Some(3)).unwrap();
        let row = win.to_segment_row();
        assert_eq!(row[0], 4096);
        assert_eq!(row[1], 0);
        assert_eq!(row[2], 0x0102);
        assert_eq!(row[3], 2048);
        assert_eq!(row[4], TT_DMA_FLAG_READ_ONLY);
        assert_eq!(row[5], 3);
        assert!(PcieTlbWindow::new(63, 128, 0, true, None).is_err());

        let mut ports = MemoryPortState::equalized();
        assert!(!ports.needs_equalize());
        ports.weights[2] = [5, 1, 0];
        assert!(ports.needs_equalize());
        assert!(ports.equalize());
        assert!(!ports.needs_equalize());

        let aside = ServiceCorePlan::new(3, 4096, 2).unwrap();
        assert_eq!(aside.cores.len(), 3);
        assert!(!aside.all_stopped(&[1, 1, 0]));
        assert!(aside.all_stopped(&[1, 1, 1]));
    }
}

//! Blackhole L1 mailbox ABI shared with device/hal/bh_regs.h.

use std::mem::{offset_of, size_of};

use crate::spec::{BLACKHOLE_DRAM_BANKS, P150A_GRID_X, P150A_GRID_Y};
use crate::{HwError, Result, RiscvElf};

pub const BH_L1_MAILBOX_BASE: u32 = 0x60;
pub const BH_LAUNCH_BYTES: usize = 0x498;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BhCbConfig {
    pub address: u32,
    pub bytes: u32,
    pub num_pages: u32,
    pub page_bytes: u32,
    pub format: u32,
    pub face_rows: u32,
    pub num_faces: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BhLaunch {
    pub logical_x: u32,
    pub logical_y: u32,
    pub sem_base: u32,
    pub cb_mask: u32,
    pub arg_ptr: [u32; 5],
    pub common_arg_ptr: [u32; 5],
    pub worker_x: [u8; 16],
    pub worker_y: [u8; 16],
    pub dram_xy: [[u16; BLACKHOLE_DRAM_BANKS]; 2],
    pub dram_offset: [u32; BLACKHOLE_DRAM_BANKS],
    pub cb: [BhCbConfig; 32],
}

const _: () = {
    assert!(offset_of!(BhCbConfig, address) == 0);
    assert!(offset_of!(BhCbConfig, bytes) == 4);
    assert!(offset_of!(BhCbConfig, num_pages) == 8);
    assert!(offset_of!(BhCbConfig, page_bytes) == 12);
    assert!(offset_of!(BhCbConfig, format) == 16);
    assert!(offset_of!(BhCbConfig, face_rows) == 20);
    assert!(offset_of!(BhCbConfig, num_faces) == 24);
    assert!(offset_of!(BhCbConfig, reserved) == 28);
    assert!(size_of::<BhCbConfig>() == 32);
    assert!(offset_of!(BhLaunch, logical_x) == 0x00);
    assert!(offset_of!(BhLaunch, logical_y) == 0x04);
    assert!(offset_of!(BhLaunch, sem_base) == 0x08);
    assert!(offset_of!(BhLaunch, cb_mask) == 0x0c);
    assert!(offset_of!(BhLaunch, arg_ptr) == 0x10);
    assert!(offset_of!(BhLaunch, common_arg_ptr) == 0x24);
    assert!(offset_of!(BhLaunch, worker_x) == 0x38);
    assert!(offset_of!(BhLaunch, worker_y) == 0x48);
    assert!(offset_of!(BhLaunch, dram_xy) == 0x58);
    assert!(offset_of!(BhLaunch, dram_offset) == 0x78);
    assert!(offset_of!(BhLaunch, cb) == 0x98);
    assert!(size_of::<BhLaunch>() == BH_LAUNCH_BYTES);
};

fn write_words(dst: &mut [u8], words: &[u32]) {
    for (out, word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *out = word.to_le_bytes();
    }
}

impl BhCbConfig {
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut out = [0; 32];
        write_words(
            &mut out,
            &[
                self.address,
                self.bytes,
                self.num_pages,
                self.page_bytes,
                self.format,
                self.face_rows,
                self.num_faces,
                self.reserved,
            ],
        );
        out
    }
}

impl BhLaunch {
    pub fn to_le_bytes(&self) -> [u8; BH_LAUNCH_BYTES] {
        let mut out = [0; BH_LAUNCH_BYTES];
        write_words(
            &mut out[..0x10],
            &[self.logical_x, self.logical_y, self.sem_base, self.cb_mask],
        );
        write_words(&mut out[0x10..0x24], &self.arg_ptr);
        write_words(&mut out[0x24..0x38], &self.common_arg_ptr);
        out[0x38..0x48].copy_from_slice(&self.worker_x);
        out[0x48..0x58].copy_from_slice(&self.worker_y);
        for (dst, xy) in out[0x58..0x78]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(self.dram_xy.as_flattened())
        {
            *dst = xy.to_le_bytes();
        }
        write_words(&mut out[0x78..0x98], &self.dram_offset);
        for (dst, cb) in out[0x98..].as_chunks_mut::<32>().0.iter_mut().zip(&self.cb) {
            *dst = cb.to_le_bytes();
        }
        out
    }
}

/// Sets worker coordinates and derives the active buffer mask from page counts.
pub fn prepare_launch(logical_x: u32, logical_y: u32, mut launch: BhLaunch) -> Result<BhLaunch> {
    if logical_x >= P150A_GRID_X || logical_y >= P150A_GRID_Y {
        return Err(HwError::InvalidArgument(format!(
            "worker ({logical_x},{logical_y}) outside P150A grid"
        )));
    }
    launch.logical_x = logical_x;
    launch.logical_y = logical_y;
    launch.cb_mask = 0;
    for (i, cb) in launch.cb.iter().enumerate() {
        if *cb == BhCbConfig::default() {
            continue;
        }
        if cb.num_pages == 0
            || cb.page_bytes == 0
            || !cb.address.is_multiple_of(16)
            || !cb.page_bytes.is_multiple_of(16)
            || cb.num_pages.checked_mul(cb.page_bytes) != Some(cb.bytes)
            || cb.address < BH_L1_MAILBOX_BASE + BH_LAUNCH_BYTES as u32
            || cb
                .address
                .checked_add(cb.bytes)
                .is_none_or(|end| end > 1536 * 1024 - 5 * 4096)
            || !matches!(cb.face_rows, 1 | 2 | 4 | 8 | 16)
            || !matches!(cb.num_faces, 1 | 2 | 4)
        {
            return Err(HwError::InvalidArgument(format!(
                "invalid circular buffer {i}"
            )));
        }
        launch.cb_mask |= 1 << i;
    }
    Ok(launch)
}

/// Parses an RV32 object or linked image without applying relocations.
pub fn load_device_elf(elf_bytes: &[u8]) -> Result<RiscvElf> {
    RiscvElf::parse(elf_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_layout_offsets() {
        assert_eq!(offset_of!(BhCbConfig, address), 0x00);
        assert_eq!(offset_of!(BhCbConfig, bytes), 0x04);
        assert_eq!(offset_of!(BhCbConfig, num_pages), 0x08);
        assert_eq!(offset_of!(BhCbConfig, page_bytes), 0x0c);
        assert_eq!(offset_of!(BhCbConfig, format), 0x10);
        assert_eq!(offset_of!(BhCbConfig, face_rows), 0x14);
        assert_eq!(offset_of!(BhCbConfig, num_faces), 0x18);
        assert_eq!(offset_of!(BhCbConfig, reserved), 0x1c);
        assert_eq!(size_of::<BhCbConfig>(), 32);

        assert_eq!(offset_of!(BhLaunch, logical_x), 0x00);
        assert_eq!(offset_of!(BhLaunch, logical_y), 0x04);
        assert_eq!(offset_of!(BhLaunch, sem_base), 0x08);
        assert_eq!(offset_of!(BhLaunch, cb_mask), 0x0c);
        assert_eq!(offset_of!(BhLaunch, arg_ptr), 0x10);
        assert_eq!(offset_of!(BhLaunch, common_arg_ptr), 0x24);
        assert_eq!(offset_of!(BhLaunch, worker_x), 0x38);
        assert_eq!(offset_of!(BhLaunch, worker_y), 0x48);
        assert_eq!(offset_of!(BhLaunch, dram_xy), 0x58);
        assert_eq!(offset_of!(BhLaunch, dram_offset), 0x78);
        assert_eq!(offset_of!(BhLaunch, cb), 0x98);
        assert_eq!(size_of::<BhLaunch>(), 0x498);
        assert_eq!(size_of::<BhLaunch>(), BH_LAUNCH_BYTES);
    }

    #[test]
    fn mailbox_wire_layout() {
        let mut config = BhLaunch {
            sem_base: 0x1234,
            ..Default::default()
        };
        config.arg_ptr[4] = 0x11223344;
        config.common_arg_ptr[0] = 0x55667788;
        config.worker_x[15] = 33;
        config.worker_y[0] = 55;
        config.dram_xy[1][7] = 0x123;
        config.dram_offset[0] = 0xabcdef01;
        config.cb[31] = BhCbConfig {
            address: 0x10000,
            bytes: 4096,
            num_pages: 2,
            page_bytes: 2048,
            format: 5,
            face_rows: 16,
            num_faces: 4,
            reserved: 0,
        };
        let bytes = prepare_launch(10, 9, config.clone()).unwrap().to_le_bytes();
        assert_eq!(
            &bytes[..16],
            &[10, 0, 0, 0, 9, 0, 0, 0, 0x34, 0x12, 0, 0, 0, 0, 0, 128]
        );
        assert_eq!(
            &bytes[0x20..0x28],
            &[0x44, 0x33, 0x22, 0x11, 0x88, 0x77, 0x66, 0x55]
        );
        assert_eq!(&bytes[0x47..0x49], &[33, 55]);
        assert_eq!(&bytes[0x76..0x7c], &[0x23, 1, 1, 0xef, 0xcd, 0xab]);
        assert_eq!(
            &bytes[0x478..],
            &[
                0, 0, 1, 0, 0, 16, 0, 0, 2, 0, 0, 0, 0, 8, 0, 0, 5, 0, 0, 0, 16, 0, 0, 0, 4, 0, 0,
                0, 0, 0, 0, 0
            ]
        );
        assert!(prepare_launch(11, 0, config.clone()).is_err());
        config.cb[31].num_pages = u32::MAX;
        assert!(prepare_launch(0, 0, config).is_err());
    }

    #[test]
    #[ignore = "requires make -C device link-check"]
    fn parses_device_build() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../build/device");
        for (file, section) in [
            ("bh_crt0.o", ".text.entry"),
            ("bh_boot.o", ".text"),
            ("bh_tensix_asm.o", ".text.bh_asm"),
        ] {
            let elf = load_device_elf(&std::fs::read(dir.join(file)).unwrap()).unwrap();
            assert_eq!(elf.header.e_type, crate::elf::ET_REL);
            assert!(elf.section(section).unwrap().is_exec());
        }
        let elf = load_device_elf(&std::fs::read(dir.join("link-check.elf")).unwrap()).unwrap();
        assert_eq!(elf.header.e_type, crate::elf::ET_EXEC);
        assert_eq!(elf.entry_point(), 0x1000);
        assert!(elf.bss().unwrap().size >= 4);
    }
}

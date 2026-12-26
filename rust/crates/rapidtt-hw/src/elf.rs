//! Pure-Rust bare-metal `elf32-littleriscv` parser for compiled Blackhole device binaries.

use serde::{Deserialize, Serialize};

use crate::error::{HwError, Result};

/// ELF magic bytes (`\x7fELF`).
pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
/// 32-bit ELF class (`ELFCLASS32`).
pub const ELF_CLASS_32: u8 = 1;
/// Little-endian data encoding (`ELFDATA2LSB`).
pub const ELF_DATA_LSB: u8 = 1;
/// RISC-V machine architecture (`EM_RISCV`).
pub const EM_RISCV: u16 = 243;
/// Relocatable object (`ET_REL`).
pub const ET_REL: u16 = 1;
/// Executable file (`ET_EXEC`).
pub const ET_EXEC: u16 = 2;
/// Shared object (`ET_DYN`).
pub const ET_DYN: u16 = 3;
/// Loadable program segment (`PT_LOAD`).
pub const PT_LOAD: u32 = 1;
/// Section types.
pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_NOBITS: u32 = 8;
/// Section flags.
pub const SHF_WRITE: u32 = 0x1;
pub const SHF_ALLOC: u32 = 0x2;
pub const SHF_EXECINSTR: u32 = 0x4;
/// Standard ELF32 header size in bytes.
pub const ELF32_EHDR_SIZE: usize = 52;
/// Standard ELF32 program header entry size in bytes.
pub const ELF32_PHDR_SIZE: usize = 32;
/// Standard ELF32 section header entry size in bytes.
pub const ELF32_SHDR_SIZE: usize = 40;

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| HwError::Elf(format!("truncated u16 at offset {off}")))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| HwError::Elf(format!("truncated u32 at offset {off}")))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn cstr_from_table(table: &[u8], offset: usize) -> Result<String> {
    let tail = table
        .get(offset..)
        .ok_or_else(|| HwError::Elf(format!("string table offset {offset} out of bounds")))?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| HwError::Elf("unterminated string table entry".into()))?;
    std::str::from_utf8(&tail[..end])
        .map(str::to_string)
        .map_err(|e| HwError::Elf(format!("non-UTF-8 section name: {e}")))
}

/// Parsed 32-bit little-endian RISC-V ELF header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Elf32Header {
    pub e_type: u16,
    pub e_machine: u16,
    pub e_version: u32,
    pub e_entry: u32,
    pub e_phoff: u32,
    pub e_shoff: u32,
    pub e_flags: u32,
    pub e_ehsize: u16,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub e_shentsize: u16,
    pub e_shnum: u16,
    pub e_shstrndx: u16,
}

/// Parsed ELF32 program header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfSegment {
    pub p_type: u32,
    pub offset: u32,
    pub vaddr: u32,
    pub paddr: u32,
    pub filesz: u32,
    pub memsz: u32,
    pub flags: u32,
    pub align: u32,
}

/// Parsed ELF32 section header and optional raw payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfSection {
    pub name: String,
    pub sh_type: u32,
    pub flags: u32,
    pub addr: u32,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub data: Vec<u8>,
}

impl ElfSection {
    /// Returns true if the section occupies runtime memory (`SHF_ALLOC`).
    pub fn is_alloc(&self) -> bool {
        self.flags & SHF_ALLOC != 0
    }

    /// Returns true if the section contains executable instructions (`SHF_EXECINSTR`).
    pub fn is_exec(&self) -> bool {
        self.flags & SHF_EXECINSTR != 0
    }

    /// Returns true if the section is writable (`SHF_WRITE`).
    pub fn is_write(&self) -> bool {
        self.flags & SHF_WRITE != 0
    }
}

/// Parsed bare-metal RISC-V ELF32 binary ready for Blackhole L1/IRAM loading.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvElf {
    pub header: Elf32Header,
    pub segments: Vec<ElfSegment>,
    pub sections: Vec<ElfSection>,
}

impl RiscvElf {
    /// Parses an `elf32-littleriscv` `.elf` or `.o` image from raw bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < ELF32_EHDR_SIZE {
            return Err(HwError::Elf(format!(
                "ELF buffer too short: {} < {ELF32_EHDR_SIZE}",
                bytes.len()
            )));
        }
        if bytes[0..4] != ELF_MAGIC {
            return Err(HwError::Elf("invalid ELF magic bytes".into()));
        }
        if bytes[4] != ELF_CLASS_32 {
            return Err(HwError::Elf(format!(
                "expected ELFCLASS32 ({ELF_CLASS_32}), got {}",
                bytes[4]
            )));
        }
        if bytes[5] != ELF_DATA_LSB {
            return Err(HwError::Elf(format!(
                "expected little-endian ELFDATA2LSB ({ELF_DATA_LSB}), got {}",
                bytes[5]
            )));
        }
        if bytes[6] != 1 {
            return Err(HwError::Elf(format!("unsupported EI_VERSION {}", bytes[6])));
        }

        let header = Elf32Header {
            e_type: read_u16_le(bytes, 16)?,
            e_machine: read_u16_le(bytes, 18)?,
            e_version: read_u32_le(bytes, 20)?,
            e_entry: read_u32_le(bytes, 24)?,
            e_phoff: read_u32_le(bytes, 28)?,
            e_shoff: read_u32_le(bytes, 32)?,
            e_flags: read_u32_le(bytes, 36)?,
            e_ehsize: read_u16_le(bytes, 40)?,
            e_phentsize: read_u16_le(bytes, 42)?,
            e_phnum: read_u16_le(bytes, 44)?,
            e_shentsize: read_u16_le(bytes, 46)?,
            e_shnum: read_u16_le(bytes, 48)?,
            e_shstrndx: read_u16_le(bytes, 50)?,
        };

        if header.e_machine != EM_RISCV {
            return Err(HwError::Elf(format!(
                "expected EM_RISCV ({EM_RISCV}), got {}",
                header.e_machine
            )));
        }
        if !matches!(header.e_type, ET_REL | ET_EXEC | ET_DYN) {
            return Err(HwError::Elf(format!(
                "unsupported ELF object type {}",
                header.e_type
            )));
        }
        if header.e_ehsize as usize != ELF32_EHDR_SIZE {
            return Err(HwError::Elf(format!(
                "unexpected ELF32 header size {}",
                header.e_ehsize
            )));
        }

        let mut segments = Vec::with_capacity(header.e_phnum as usize);
        if header.e_phnum > 0 {
            if (header.e_phentsize as usize) < ELF32_PHDR_SIZE {
                return Err(HwError::Elf(format!(
                    "program header entry too small: {}",
                    header.e_phentsize
                )));
            }
            for i in 0..(header.e_phnum as usize) {
                let off = (header.e_phoff as usize)
                    .checked_add(i * (header.e_phentsize as usize))
                    .ok_or_else(|| HwError::Elf("program header offset overflow".into()))?;
                let ph_end = off
                    .checked_add(header.e_phentsize as usize)
                    .ok_or_else(|| HwError::Elf("program header entry overflow".into()))?;
                if ph_end > bytes.len() {
                    return Err(HwError::Elf(format!(
                        "program header {i} extends past EOF ({ph_end} > {})",
                        bytes.len()
                    )));
                }
                let seg = ElfSegment {
                    p_type: read_u32_le(bytes, off)?,
                    offset: read_u32_le(bytes, off + 4)?,
                    vaddr: read_u32_le(bytes, off + 8)?,
                    paddr: read_u32_le(bytes, off + 12)?,
                    filesz: read_u32_le(bytes, off + 16)?,
                    memsz: read_u32_le(bytes, off + 20)?,
                    flags: read_u32_le(bytes, off + 24)?,
                    align: read_u32_le(bytes, off + 28)?,
                };
                if seg.memsz < seg.filesz {
                    return Err(HwError::Elf(format!(
                        "segment {i} memsz {} < filesz {}",
                        seg.memsz, seg.filesz
                    )));
                }
                let end = (seg.offset as usize)
                    .checked_add(seg.filesz as usize)
                    .ok_or_else(|| HwError::Elf("segment range overflow".into()))?;
                if end > bytes.len() {
                    return Err(HwError::Elf(format!(
                        "segment {i} extends past EOF ({end} > {})",
                        bytes.len()
                    )));
                }
                segments.push(seg);
            }
        }

        let mut sections = Vec::with_capacity(header.e_shnum as usize);
        if header.e_shnum > 0 {
            if (header.e_shentsize as usize) < ELF32_SHDR_SIZE {
                return Err(HwError::Elf(format!(
                    "section header entry too small: {}",
                    header.e_shentsize
                )));
            }
            let shstrndx = header.e_shstrndx as usize;
            if shstrndx >= header.e_shnum as usize {
                return Err(HwError::Elf(format!(
                    "e_shstrndx {shstrndx} >= e_shnum {}",
                    header.e_shnum
                )));
            }

            let str_hdr_off = (header.e_shoff as usize)
                .checked_add(shstrndx * (header.e_shentsize as usize))
                .ok_or_else(|| HwError::Elf("shstrtab header offset overflow".into()))?;
            let str_off = read_u32_le(bytes, str_hdr_off + 16)? as usize;
            let str_size = read_u32_le(bytes, str_hdr_off + 20)? as usize;
            let str_end = str_off
                .checked_add(str_size)
                .ok_or_else(|| HwError::Elf("shstrtab range overflow".into()))?;
            let shstrtab = bytes
                .get(str_off..str_end)
                .ok_or_else(|| HwError::Elf("shstrtab extends past EOF".into()))?;

            for i in 0..(header.e_shnum as usize) {
                let off = (header.e_shoff as usize)
                    .checked_add(i * (header.e_shentsize as usize))
                    .ok_or_else(|| HwError::Elf("section header offset overflow".into()))?;
                let sh_end = off
                    .checked_add(header.e_shentsize as usize)
                    .ok_or_else(|| HwError::Elf("section header entry overflow".into()))?;
                if sh_end > bytes.len() {
                    return Err(HwError::Elf(format!(
                        "section header {i} extends past EOF ({sh_end} > {})",
                        bytes.len()
                    )));
                }
                let name_off = read_u32_le(bytes, off)? as usize;
                let sh_type = read_u32_le(bytes, off + 4)?;
                let flags = read_u32_le(bytes, off + 8)?;
                let addr = read_u32_le(bytes, off + 12)?;
                let sh_offset = read_u32_le(bytes, off + 16)?;
                let sh_size = read_u32_le(bytes, off + 20)?;
                let align = read_u32_le(bytes, off + 32)?;
                let name = if sh_type == SHT_NULL && name_off == 0 {
                    String::new()
                } else {
                    cstr_from_table(shstrtab, name_off)?
                };
                let data = if sh_type == SHT_NOBITS || sh_type == SHT_NULL || sh_size == 0 {
                    Vec::new()
                } else {
                    let start = sh_offset as usize;
                    let end = start
                        .checked_add(sh_size as usize)
                        .ok_or_else(|| HwError::Elf("section range overflow".into()))?;
                    bytes
                        .get(start..end)
                        .ok_or_else(|| {
                            HwError::Elf(format!(
                                "section '{name}' extends past EOF ({end} > {})",
                                bytes.len()
                            ))
                        })?
                        .to_vec()
                };
                sections.push(ElfSection {
                    name,
                    sh_type,
                    flags,
                    addr,
                    offset: sh_offset,
                    size: sh_size,
                    align,
                    data,
                });
            }
        }

        Ok(Self {
            header,
            segments,
            sections,
        })
    }

    /// Entry virtual address from `e_entry`.
    pub fn entry_point(&self) -> u32 {
        self.header.e_entry
    }

    /// Looks up the first section matching `name`.
    pub fn section(&self, name: &str) -> Option<&ElfSection> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// Returns `.text` section if present.
    pub fn text(&self) -> Option<&ElfSection> {
        self.section(".text")
    }

    /// Returns `.rodata` section if present.
    pub fn rodata(&self) -> Option<&ElfSection> {
        self.section(".rodata")
    }

    /// Returns `.data` section if present.
    pub fn data(&self) -> Option<&ElfSection> {
        self.section(".data")
    }

    /// Returns `.bss` section if present.
    pub fn bss(&self) -> Option<&ElfSection> {
        self.section(".bss")
    }

    /// Total runtime footprint of `SHF_ALLOC` sections (including `.bss`).
    pub fn total_alloc_bytes(&self) -> u32 {
        self.sections
            .iter()
            .filter(|s| s.is_alloc())
            .fold(0_u32, |acc, s| acc.saturating_add(s.size))
    }

    /// Total memory footprint of `PT_LOAD` segments.
    pub fn total_load_bytes(&self) -> u32 {
        self.segments
            .iter()
            .filter(|s| s.p_type == PT_LOAD)
            .fold(0_u32, |acc, s| acc.saturating_add(s.memsz))
    }

    /// Returns true if the loaded kernel footprint fits within `l1_limit_bytes`.
    pub fn fits_l1(&self, l1_limit_bytes: u32) -> bool {
        let required = self.total_load_bytes().max(self.total_alloc_bytes());
        required <= l1_limit_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_elf32(
        e_type: u16,
        entry: u32,
        text: &[u8],
        rodata: &[u8],
        data: &[u8],
        bss_size: u32,
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut add_name = |name: &str| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
            off
        };
        let n_text = add_name(".text");
        let n_rodata = add_name(".rodata");
        let n_data = add_name(".data");
        let n_bss = add_name(".bss");
        let n_shstrtab = add_name(".shstrtab");

        let phoff = ELF32_EHDR_SIZE as u32;
        let payload_start = phoff + ELF32_PHDR_SIZE as u32;
        let mut buf = vec![0u8; payload_start as usize];

        let text_off = buf.len() as u32;
        buf.extend_from_slice(text);
        let rodata_off = buf.len() as u32;
        buf.extend_from_slice(rodata);
        let data_off = buf.len() as u32;
        buf.extend_from_slice(data);
        let shstr_off = buf.len() as u32;
        buf.extend_from_slice(&shstrtab);

        let shoff = buf.len() as u32;
        let shnum = 6u16;
        let shstrndx = 5u16;

        // ELF header
        buf[0..4].copy_from_slice(&ELF_MAGIC);
        buf[4] = ELF_CLASS_32;
        buf[5] = ELF_DATA_LSB;
        buf[6] = 1;
        buf[16..18].copy_from_slice(&e_type.to_le_bytes());
        buf[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes());
        buf[24..28].copy_from_slice(&entry.to_le_bytes());
        buf[28..32].copy_from_slice(&phoff.to_le_bytes());
        buf[32..36].copy_from_slice(&shoff.to_le_bytes());
        buf[40..42].copy_from_slice(&(ELF32_EHDR_SIZE as u16).to_le_bytes());
        buf[42..44].copy_from_slice(&(ELF32_PHDR_SIZE as u16).to_le_bytes());
        buf[44..46].copy_from_slice(&1u16.to_le_bytes());
        buf[46..48].copy_from_slice(&(ELF32_SHDR_SIZE as u16).to_le_bytes());
        buf[48..50].copy_from_slice(&shnum.to_le_bytes());
        buf[50..52].copy_from_slice(&shstrndx.to_le_bytes());

        // Single PT_LOAD segment covering .text + .rodata + .data + .bss
        let filesz = (text.len() + rodata.len() + data.len()) as u32;
        let memsz = filesz + bss_size;
        let p = phoff as usize;
        buf[p..p + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[p + 4..p + 8].copy_from_slice(&text_off.to_le_bytes());
        buf[p + 8..p + 12].copy_from_slice(&entry.to_le_bytes());
        buf[p + 12..p + 16].copy_from_slice(&entry.to_le_bytes());
        buf[p + 16..p + 20].copy_from_slice(&filesz.to_le_bytes());
        buf[p + 20..p + 24].copy_from_slice(&memsz.to_le_bytes());
        buf[p + 24..p + 28].copy_from_slice(&7u32.to_le_bytes());
        buf[p + 28..p + 32].copy_from_slice(&16u32.to_le_bytes());

        let push_sh = |out: &mut Vec<u8>,
                       name: u32,
                       sh_type: u32,
                       flags: u32,
                       addr: u32,
                       offset: u32,
                       size: u32,
                       align: u32| {
            let mut sh = [0u8; ELF32_SHDR_SIZE];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&sh_type.to_le_bytes());
            sh[8..12].copy_from_slice(&flags.to_le_bytes());
            sh[12..16].copy_from_slice(&addr.to_le_bytes());
            sh[16..20].copy_from_slice(&offset.to_le_bytes());
            sh[20..24].copy_from_slice(&size.to_le_bytes());
            sh[32..36].copy_from_slice(&align.to_le_bytes());
            out.extend_from_slice(&sh);
        };

        // NULL, .text, .rodata, .data, .bss, .shstrtab
        push_sh(&mut buf, 0, SHT_NULL, 0, 0, 0, 0, 0);
        push_sh(
            &mut buf,
            n_text,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            entry,
            text_off,
            text.len() as u32,
            4,
        );
        let ro_addr = entry + text.len() as u32;
        push_sh(
            &mut buf,
            n_rodata,
            SHT_PROGBITS,
            SHF_ALLOC,
            ro_addr,
            rodata_off,
            rodata.len() as u32,
            4,
        );
        let data_addr = ro_addr + rodata.len() as u32;
        push_sh(
            &mut buf,
            n_data,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            data_addr,
            data_off,
            data.len() as u32,
            4,
        );
        let bss_addr = data_addr + data.len() as u32;
        push_sh(
            &mut buf,
            n_bss,
            SHT_NOBITS,
            SHF_ALLOC | SHF_WRITE,
            bss_addr,
            data_off + data.len() as u32,
            bss_size,
            16,
        );
        push_sh(
            &mut buf,
            n_shstrtab,
            3, // SHT_STRTAB
            0,
            0,
            shstr_off,
            shstrtab.len() as u32,
            1,
        );
        buf
    }

    #[test]
    fn parses_valid_blackhole_riscv_elf32() {
        let text = [0x13, 0x00, 0x00, 0x00, 0x67, 0x80, 0x00, 0x00]; // nop; ret
        let rodata = b"BH\0\0";
        let data = [1, 2, 3, 4];
        let bytes = build_synthetic_elf32(ET_EXEC, 0x0001_0000, &text, rodata, &data, 64);

        let elf = RiscvElf::parse(&bytes).unwrap();
        assert_eq!(elf.entry_point(), 0x0001_0000);
        assert_eq!(elf.header.e_machine, EM_RISCV);
        assert_eq!(elf.text().unwrap().data, text);
        assert!(elf.text().unwrap().is_exec());
        assert_eq!(elf.rodata().unwrap().data, rodata);
        assert_eq!(elf.data().unwrap().data, data);
        assert!(elf.data().unwrap().is_write());
        assert_eq!(elf.bss().unwrap().size, 64);
        assert!(elf.bss().unwrap().data.is_empty());
        assert_eq!(elf.total_alloc_bytes(), 8 + 4 + 4 + 64);
        assert_eq!(elf.total_load_bytes(), 8 + 4 + 4 + 64);
        assert!(elf.fits_l1(128));
        assert!(!elf.fits_l1(32));
    }

    #[test]
    fn rejects_invalid_elf_headers_and_bounds() {
        let valid = build_synthetic_elf32(ET_REL, 0, &[0x13, 0, 0, 0], &[], &[], 0);

        assert!(RiscvElf::parse(&valid[..16]).is_err());

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(RiscvElf::parse(&bad_magic).is_err());

        let mut bad_class = valid.clone();
        bad_class[4] = 2; // ELF64
        assert!(RiscvElf::parse(&bad_class).is_err());

        let mut bad_endian = valid.clone();
        bad_endian[5] = 2; // MSB
        assert!(RiscvElf::parse(&bad_endian).is_err());

        let mut bad_machine = valid.clone();
        bad_machine[18..20].copy_from_slice(&62u16.to_le_bytes()); // x86_64
        assert!(RiscvElf::parse(&bad_machine).is_err());

        let mut bad_shstrndx = valid.clone();
        bad_shstrndx[50..52].copy_from_slice(&99u16.to_le_bytes());
        assert!(RiscvElf::parse(&bad_shstrndx).is_err());

        let mut truncated = valid.clone();
        truncated.truncate(valid.len() - 4);
        assert!(RiscvElf::parse(&truncated).is_err());
    }
}

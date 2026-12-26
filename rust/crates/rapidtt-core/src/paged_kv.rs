//! Rank-local ownership of physical KV pages.
//!
//! Each slot mapping and each cache pin owns one reference.

use std::collections::{HashSet, VecDeque};

use crate::error::{CoreError, Result};
use crate::scheduler::MAX_SLOTS;

pub use crate::scheduler::PAGE_TOKENS;

pub const INVALID_PAGE: u32 = 0xffff_ffff;

/// Width of a slot's page table: one 1M-position context.
pub const MAX_SLOT_PAGES: usize = (1 << 20) / PAGE_TOKENS;

fn invalid(message: impl Into<String>) -> CoreError {
    CoreError::InvalidArgument(message.into())
}

/// Parses a token count with optional binary `k`/`m` units.
pub fn positions(spec: &str) -> Result<u64> {
    let bad = || invalid(format!("invalid token count {spec:?}"));
    let text = spec.trim().to_ascii_lowercase();
    let (number, unit) = match text.as_bytes().last() {
        Some(b'k') => (&text[..text.len() - 1], 1u128 << 10),
        Some(b'm') => (&text[..text.len() - 1], 1u128 << 20),
        _ => (text.as_str(), 1),
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (whole, fraction) = match number.split_once('.') {
        Some((w, f)) if digits(f) => (w, f.trim_end_matches('0')),
        Some(_) => return Err(bad()),
        None => (number, ""),
    };
    if !digits(whole) {
        return Err(bad());
    }
    let fractional = || invalid(format!("fractional token count {spec:?}"));
    // A unit is at most 2^20, so a longer fraction can never come out whole.
    if fraction.len() > 20 {
        return Err(fractional());
    }
    let scale = 10u128.pow(fraction.len() as u32);
    let value = format!("{whole}{fraction}")
        .parse::<u128>()
        .ok()
        .and_then(|v| v.checked_mul(unit))
        .ok_or_else(bad)?;
    if value % scale != 0 {
        return Err(fractional());
    }
    let tokens = u64::try_from(value / scale).map_err(|_| bad())?;
    if tokens == 0 {
        return Err(invalid("the token count must be positive"));
    }
    Ok(tokens)
}

fn whole_pages(tokens: u64) -> Result<u64> {
    if tokens == 0 {
        return Err(invalid("the token count must be positive"));
    }
    tokens
        .checked_next_multiple_of(PAGE_TOKENS as u64)
        .ok_or_else(|| invalid("token count overflows the KV pool"))
}

/// Parses a pool size; a partial last page still needs a whole page.
pub fn parse_kv_pool(spec: &str) -> Result<u64> {
    whole_pages(positions(spec)?)
}

/// Returns the positions to reserve before placing experts.
///
/// An explicit `pool` is reserved in full; otherwise `maximum` caps one context.
pub fn pool_target(pool: Option<u64>, context: u64, maximum: Option<u64>) -> Result<u64> {
    let tokens = whole_pages(pool.unwrap_or(context))?;
    Ok(match maximum {
        Some(limit) if pool.is_none() => tokens.min(limit),
        _ => tokens,
    })
}

fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Describes a pool that does not fit; `page_bytes` is for the limiting card.
pub fn short_pool(tokens: u64, maximum: u64, page_bytes: u64) -> String {
    let gb = page_bytes as f64 / PAGE_TOKENS as f64 / 1e9;
    format!(
        "KV for {} positions takes {:.3} GB per card; {:.3} GB more per card needed. \
         With these weights and cards the maximum is {} positions (--kv-pool={maximum})",
        grouped(tokens),
        tokens as f64 * gb,
        (tokens as f64 - maximum as f64) * gb,
        grouped(maximum),
    )
}

/// Refcounted physical pages with per-slot page tables.
pub struct PagedKVAllocator {
    total_pages: u32,
    slots: usize,
    lowest: bool,
    taken: Option<Box<dyn FnMut() + Send>>,
    free_pages: VecDeque<u32>,
    refcount: Vec<u32>,
    pins: Vec<u32>,
    slot_pages: Vec<Vec<u32>>,
    page_table: Vec<u32>,
    dirty: bool,
}

impl PagedKVAllocator {
    /// `lowest` hands out the lowest page numbers instead of the longest free.
    pub fn new(total_pages: u32, slots: usize, lowest: bool) -> Result<Self> {
        if total_pages == 0 || !(1..=MAX_SLOTS).contains(&slots) {
            return Err(invalid("invalid KV allocator geometry"));
        }
        let n = total_pages as usize;
        Ok(Self {
            total_pages,
            slots,
            lowest,
            taken: None,
            free_pages: (0..total_pages).collect(),
            refcount: vec![0; n],
            pins: vec![0; n],
            slot_pages: vec![Vec::new(); slots],
            page_table: vec![INVALID_PAGE; slots * MAX_SLOT_PAGES],
            // The first upload must also invalidate unmapped entries.
            dirty: true,
        })
    }

    /// Runs `taken` after free pages are claimed, before anyone writes them.
    pub fn on_taken(&mut self, taken: impl FnMut() + Send + 'static) {
        self.taken = Some(Box::new(taken));
    }

    pub fn needed_pages(n_tokens: usize) -> usize {
        n_tokens.div_ceil(PAGE_TOKENS)
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn used_count(&self) -> usize {
        self.refcount.iter().filter(|&&r| r > 0).count()
    }

    /// Returns the first page number past all used pages.
    pub fn end(&self) -> u32 {
        self.refcount
            .iter()
            .rposition(|&r| r > 0)
            .map_or(0, |p| p as u32 + 1)
    }

    pub fn can_allocate(&self, extra_pages: usize) -> bool {
        self.free_count() >= extra_pages
    }

    /// Returns 0 for pages that do not exist.
    pub fn refcount(&self, page: u32) -> u32 {
        self.refcount.get(page as usize).copied().unwrap_or(0)
    }

    /// Returns the row-major `slots x MAX_SLOT_PAGES` table.
    pub fn page_table(&self) -> &[u32] {
        &self.page_table
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns whether the table needs uploading and clears the flag.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    fn check_slot(&self, slot: usize) -> Result<()> {
        if slot >= self.slots {
            return Err(invalid(format!("invalid KV slot {slot}")));
        }
        Ok(())
    }

    fn check_page(&self, page: u32) -> Result<usize> {
        if page >= self.total_pages {
            return Err(invalid(format!("invalid physical KV page {page}")));
        }
        Ok(page as usize)
    }

    pub fn pages_of(&self, slot: usize) -> Result<&[u32]> {
        self.check_slot(slot)?;
        Ok(&self.slot_pages[slot])
    }

    /// Keeps an allocated page alive independently of its slot.
    pub fn pin_page(&mut self, page: u32) -> Result<()> {
        let p = self.check_page(page)?;
        if self.refcount[p] == 0 {
            return Err(invalid("cannot pin a free KV page"));
        }
        self.pins[p] += 1;
        self.refcount[p] += 1;
        Ok(())
    }

    fn release(&mut self, page: u32) {
        let p = page as usize;
        debug_assert!(self.refcount[p] > 0);
        self.refcount[p] -= 1;
        if self.refcount[p] == 0 {
            self.free_pages.push_back(page);
        }
    }

    pub fn unpin_page(&mut self, page: u32) -> Result<()> {
        let p = self.check_page(page)?;
        if self.pins[p] == 0 {
            return Err(invalid("KV page has no pin to release"));
        }
        self.pins[p] -= 1;
        self.release(page);
        Ok(())
    }

    pub fn is_shared(&self, page: u32) -> Result<bool> {
        let p = self.check_page(page)?;
        Ok(self.refcount[p] > 1)
    }

    pub fn has_shared_page(&self, slot: usize, logical_page: usize) -> Result<bool> {
        match self.pages_of(slot)?.get(logical_page) {
            Some(&page) => self.is_shared(page),
            None => Ok(false),
        }
    }

    fn map(&mut self, slot: usize, first: usize, pages: &[u32]) {
        let row = slot * MAX_SLOT_PAGES;
        self.page_table[row + first..row + first + pages.len()].copy_from_slice(pages);
        self.slot_pages[slot].extend_from_slice(pages);
        self.dirty = true;
        if let Some(taken) = self.taken.as_mut() {
            taken();
        }
    }

    /// Grows a slot to cover `n_tokens`; never shrinks on speculative rollback.
    ///
    /// Fails with [`CoreError::OutOfPages`] before consuming any page.
    pub fn allocate_for_slot(&mut self, slot: usize, n_tokens: usize) -> Result<&[u32]> {
        self.check_slot(slot)?;
        let need = Self::needed_pages(n_tokens);
        let first = self.slot_pages[slot].len();
        if need <= first {
            return Ok(&self.slot_pages[slot]);
        }
        if need > MAX_SLOT_PAGES || !self.can_allocate(need - first) {
            return Err(CoreError::OutOfPages(format!(
                "KV slot {slot} requires {need} pages, has {first}, {} free",
                self.free_count()
            )));
        }
        if self.lowest {
            self.free_pages.make_contiguous().sort_unstable();
        }
        let new: Vec<u32> = self.free_pages.drain(..need - first).collect();
        for &p in &new {
            debug_assert_eq!(self.refcount[p as usize], 0);
            self.refcount[p as usize] = 1;
        }
        self.map(slot, first, &new);
        Ok(&self.slot_pages[slot])
    }

    /// Unmaps a slot and returns the pages it referenced.
    pub fn free_slot(&mut self, slot: usize) -> Result<Vec<u32>> {
        self.check_slot(slot)?;
        let pages = std::mem::take(&mut self.slot_pages[slot]);
        let row = slot * MAX_SLOT_PAGES;
        self.page_table[row..row + MAX_SLOT_PAGES].fill(INVALID_PAGE);
        for &p in &pages {
            self.release(p);
        }
        self.dirty = true;
        Ok(pages)
    }

    /// Claims exactly these free pages in logical order.
    pub fn adopt_slot(&mut self, slot: usize, pages: &[u32]) -> Result<()> {
        self.adopt(slot, pages, false)
    }

    /// Maps an immutable, already allocated prefix into an empty slot.
    pub fn adopt_shared(&mut self, slot: usize, pages: &[u32]) -> Result<()> {
        self.adopt(slot, pages, true)
    }

    fn adopt(&mut self, slot: usize, pages: &[u32], shared: bool) -> Result<()> {
        self.check_slot(slot)?;
        if !self.slot_pages[slot].is_empty() || pages.len() > MAX_SLOT_PAGES {
            return Err(invalid(
                "KV adoption requires an empty slot and at most 256 pages",
            ));
        }
        for &page in pages {
            let p = self.check_page(page)?;
            if (self.refcount[p] > 0) != shared {
                return Err(invalid("KV page ownership disagrees with adoption mode"));
            }
        }
        let claimed: HashSet<u32> = pages.iter().copied().collect();
        if claimed.len() != pages.len() {
            return Err(invalid("duplicate physical KV page"));
        }
        if !shared {
            self.free_pages.retain(|p| !claimed.contains(p));
        }
        for &p in pages {
            self.refcount[p as usize] += 1;
        }
        self.map(slot, 0, pages);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn parses_binary_units_exactly() {
        assert_eq!(positions("4096").unwrap(), 4096);
        assert_eq!(positions(" 4K ").unwrap(), 4096);
        assert_eq!(positions("1m").unwrap(), 1 << 20);
        assert_eq!(positions("1.5k").unwrap(), 1536);
        assert_eq!(positions("0.5M").unwrap(), 1 << 19);
        assert_eq!(positions("2.000000000000000000000000k").unwrap(), 2048);
        for bad in [
            "",
            "k",
            "1g",
            "-1",
            "+1",
            "1.",
            ".5",
            "1.2.3",
            "1 k",
            "0",
            "0k",
            "0.5",
            "1.0001k",
            "99999999999999999999999999m",
        ] {
            assert!(positions(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn pool_rounds_up_to_pages() {
        assert_eq!(parse_kv_pool("1").unwrap(), 4096);
        assert_eq!(parse_kv_pool("4097").unwrap(), 8192);
        assert_eq!(pool_target(None, 10_000, Some(8192)).unwrap(), 8192);
        assert_eq!(pool_target(None, 10_000, None).unwrap(), 12_288);
        assert_eq!(pool_target(Some(10_000), 1, Some(4096)).unwrap(), 12_288);
        let text = short_pool(8192, 4096, 4_096_000_000);
        assert!(text.starts_with("KV for 8,192 positions takes 8.192 GB per card; 4.096 GB more"));
        assert!(text.ends_with("maximum is 4,096 positions (--kv-pool=4096)"));
    }

    #[test]
    fn allocates_fifo_or_lowest() {
        for (lowest, expected) in [(false, [2, 3]), (true, [0, 1])] {
            let mut kv = PagedKVAllocator::new(4, 2, lowest).unwrap();
            kv.allocate_for_slot(0, 2 * PAGE_TOKENS).unwrap();
            kv.free_slot(0).unwrap();
            assert_eq!(kv.allocate_for_slot(1, PAGE_TOKENS + 1).unwrap(), &expected);
            assert_eq!(&kv.page_table()[MAX_SLOT_PAGES..][..2], &expected);
        }
    }

    #[test]
    fn oom_consumes_nothing_and_rollback_keeps_pages() {
        let mut kv = PagedKVAllocator::new(3, 2, false).unwrap();
        kv.allocate_for_slot(0, 2 * PAGE_TOKENS).unwrap();
        assert!(kv.take_dirty());
        let err = kv.allocate_for_slot(1, 2 * PAGE_TOKENS).unwrap_err();
        assert!(matches!(err, CoreError::OutOfPages(_)));
        assert_eq!((kv.free_count(), kv.is_dirty()), (1, false));
        assert_eq!(kv.allocate_for_slot(0, 1).unwrap(), &[0, 1]);
        assert!(kv.allocate_for_slot(2, 1).is_err());
        assert!(kv
            .allocate_for_slot(1, (MAX_SLOT_PAGES + 1) * PAGE_TOKENS)
            .is_err());
    }

    #[test]
    fn pins_outlive_slots() {
        let mut kv = PagedKVAllocator::new(2, 2, false).unwrap();
        assert!(kv.pin_page(0).is_err());
        kv.allocate_for_slot(0, 1).unwrap();
        kv.pin_page(0).unwrap();
        assert!(kv.has_shared_page(0, 0).unwrap());
        assert!(!kv.has_shared_page(0, 1).unwrap());
        kv.free_slot(0).unwrap();
        assert_eq!((kv.refcount(0), kv.used_count(), kv.end()), (1, 1, 1));
        assert_eq!(kv.page_table()[0], INVALID_PAGE);
        kv.unpin_page(0).unwrap();
        assert!(kv.unpin_page(0).is_err());
        assert_eq!((kv.free_count(), kv.end()), (2, 0));
    }

    #[test]
    fn adoption_validates_before_claiming() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let mut kv = PagedKVAllocator::new(4, 3, false).unwrap();
        kv.on_taken(move || {
            seen.fetch_add(1, Ordering::Relaxed);
        });
        assert!(kv.adopt_slot(0, &[1, 1]).is_err());
        assert!(kv.adopt_slot(0, &[9]).is_err());
        assert!(kv.adopt_shared(0, &[1]).is_err());
        assert_eq!(kv.free_count(), 4);
        kv.adopt_slot(0, &[2, 1]).unwrap();
        assert!(kv.adopt_slot(0, &[0]).is_err());
        assert!(kv.adopt_slot(1, &[1]).is_err());
        kv.adopt_shared(1, &[2]).unwrap();
        assert_eq!((kv.refcount(2), kv.free_count()), (2, 2));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(kv.allocate_for_slot(2, 1).unwrap(), &[0]);
    }
}

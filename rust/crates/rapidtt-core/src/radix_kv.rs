//! Rank-local, immutable KV prefixes.
//!
//! A node is one full page. Behind it there can be tails: copies of a sequence
//! that goes on for part of the next page.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use sha2::{Digest, Sha256};

use crate::error::{CoreError, Result};
use crate::paged_kv::{PagedKVAllocator, PAGE_TOKENS};

pub const BLOCK_TOKENS: usize = PAGE_TOKENS;
pub const DEFAULT_MAX_SNAPSHOTS: usize = 256;

pub type BlockHash = [u8; 32];
pub const ROOT_HASH: BlockHash = [0; 32];

/// Stable node identifier; children are always larger than their parent.
pub type NodeId = u64;
const ROOT: NodeId = 0;

/// Chains SHA-256 over the parent hash and little-endian token IDs.
pub fn hash_block(prev_hash: &BlockHash, tokens: &[i32]) -> BlockHash {
    let mut sha = Sha256::new();
    sha.update(prev_hash);
    #[cfg(target_endian = "little")]
    {
        // On little-endian hosts, `i32` memory layout matches little-endian bytes directly.
        let bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        sha.update(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    for token in tokens {
        sha.update(token.to_le_bytes());
    }
    sha.finalize().into()
}

/// A backend copy of slot state and its size.
#[derive(Debug, Clone)]
pub struct Snapshot<S> {
    pub data: S,
    pub bytes: usize,
}

/// Snapshot source for blocks still inside the rings.
pub struct Capture<'a, S> {
    /// One past the highest position written in the slot.
    pub hw: usize,
    pub rewind_limit: usize,
    /// Copies the slot state at the given position, if it can.
    pub capture: &'a mut dyn FnMut(usize) -> Option<Snapshot<S>>,
}

struct Node<S> {
    hash: BlockHash,
    parent: NodeId,
    depth: usize,
    page: u32,
    children: HashMap<BlockHash, NodeId>,
    snapshot: Option<Snapshot<S>>,
    last_used: u64,
    tails: HashMap<BlockHash, Tail<S>>,
}

struct Tail<S> {
    tokens: Vec<i32>,
    snapshot: Snapshot<S>,
}

impl<S> Node<S> {
    fn new(hash: BlockHash, parent: NodeId, depth: usize, page: u32) -> Self {
        Self {
            hash,
            parent,
            depth,
            page,
            children: HashMap::new(),
            snapshot: None,
            last_used: 0,
            tails: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Owner {
    Node(NodeId),
    Tail(NodeId),
}

/// The deepest restorable prefix of a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixMatch {
    pub node: NodeId,
    pub pages: Vec<u32>,
    pub tokens: usize,
    /// Slot that still holds this state on the cards.
    pub slot: Option<usize>,
    /// Tail behind the node that supplies the partial page.
    pub tail: Option<BlockHash>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadixStats {
    pub nodes: usize,
    pub snapshots: usize,
    pub snapshot_bytes: usize,
    pub hits: u64,
    pub dedups: u64,
    pub evictions: u64,
    pub shared_pages: usize,
}

/// One pin per canonical page, with a separate snapshot-count LRU.
pub struct RadixKVTree<S> {
    max_snapshots: usize,
    // Id order is topological, including after eviction and re-insertion.
    nodes: BTreeMap<NodeId, Node<S>>,
    by_page: HashMap<u32, NodeId>,
    next_id: NodeId,
    // Least recently used first; keyed by the hash of all tokens up to there.
    lru: VecDeque<BlockHash>,
    owners: HashMap<BlockHash, Owner>,
    pub hits: u64,
    /// Maintained by the caller when it replaces duplicate pages.
    pub dedups: u64,
    pub evictions: u64,
}

impl<S> Default for RadixKVTree<S> {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_SNAPSHOTS)
    }
}

impl<S> RadixKVTree<S> {
    pub fn new(max_snapshots: usize) -> Self {
        Self {
            max_snapshots,
            nodes: BTreeMap::from([(ROOT, Node::new(ROOT_HASH, ROOT, 0, 0))]),
            by_page: HashMap::new(),
            next_id: ROOT + 1,
            lru: VecDeque::new(),
            owners: HashMap::new(),
            hits: 0,
            dedups: 0,
            evictions: 0,
        }
    }

    /// Returns the number of full-page nodes.
    pub fn len(&self) -> usize {
        self.nodes.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the canonical page of a node; `None` for the root or evicted ids.
    pub fn page_of(&self, node: NodeId) -> Option<u32> {
        self.nodes
            .get(&node)
            .filter(|_| node != ROOT)
            .map(|n| n.page)
    }

    fn node(&self, id: NodeId) -> &Node<S> {
        &self.nodes[&id]
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node<S> {
        self.nodes.get_mut(&id).expect("live radix node")
    }

    fn drop_snapshot(&mut self, key: &BlockHash) {
        let Some(owner) = self.owners.remove(key) else {
            return;
        };
        self.lru.retain(|k| k != key);
        match owner {
            Owner::Node(id) => self.node_mut(id).snapshot = None,
            Owner::Tail(id) => {
                self.node_mut(id).tails.remove(key);
            }
        }
    }

    fn drop_snapshots(&mut self, id: NodeId) {
        let node = self.node(id);
        let mut keys: Vec<BlockHash> = node.tails.keys().copied().collect();
        keys.push(node.hash);
        for key in keys {
            self.drop_snapshot(&key);
        }
    }

    fn keep(&mut self, key: BlockHash, owner: Owner) {
        if self.owners.insert(key, owner).is_none() {
            self.lru.push_back(key);
        }
        if self.lru.len() > self.max_snapshots {
            if let Some(oldest) = self.lru.front().copied() {
                self.drop_snapshot(&oldest);
            }
        }
    }

    fn touch(&mut self, key: &BlockHash) {
        if let Some(at) = self.lru.iter().position(|k| k == key) {
            self.lru.remove(at);
            self.lru.push_back(*key);
        }
    }

    /// Pins newly completed blocks, keeping the original page of duplicates.
    ///
    /// `pages` covers at least the full blocks of `tokens`. Returns nodes added.
    pub fn register_chain(
        &mut self,
        tokens: &[i32],
        pages: &[u32],
        paged: &mut PagedKVAllocator,
        tick: u64,
        mut capture: Option<Capture<'_, S>>,
    ) -> Result<usize> {
        let invalid = |m: &str| CoreError::InvalidArgument(m.into());
        let count = tokens.len() / BLOCK_TOKENS;
        let distinct: HashSet<u32> = pages.iter().take(count).copied().collect();
        if distinct.len() != count {
            return Err(invalid(
                "missing or duplicate physical pages for radix chain",
            ));
        }
        if distinct.iter().any(|&p| paged.refcount(p) == 0) {
            return Err(invalid("radix registration requires allocated pages"));
        }
        let (mut parent, mut added) = (ROOT, 0);
        for (i, (&page, block)) in pages
            .iter()
            .zip(tokens.as_chunks::<BLOCK_TOKENS>().0)
            .enumerate()
        {
            let end = (i + 1) * BLOCK_TOKENS;
            let key = hash_block(&self.node(parent).hash, block);
            let child = self.node(parent).children.get(&key).copied();
            if self.by_page.get(&page).is_some_and(|&n| Some(n) != child) {
                return Err(invalid("a pinned page cannot hold a different KV prefix"));
            }
            let id = match child {
                Some(id) => id,
                None => {
                    paged.pin_page(page)?;
                    let id = self.next_id;
                    self.next_id += 1;
                    self.nodes.insert(id, Node::new(key, parent, i + 1, page));
                    self.node_mut(parent).children.insert(key, id);
                    self.by_page.insert(page, id);
                    added += 1;
                    id
                }
            };
            let wanted = self.max_snapshots > 0;
            let node = self.node_mut(id);
            node.last_used = tick;
            if wanted && node.snapshot.is_none() {
                if let Some(c) = capture.as_mut() {
                    if end <= c.hw && c.hw <= end.saturating_add(c.rewind_limit) {
                        if let Some(snapshot) = (c.capture)(end) {
                            self.node_mut(id).snapshot = Some(snapshot);
                            self.keep(key, Owner::Node(id));
                        }
                    }
                }
            }
            parent = id;
        }
        Ok(added)
    }

    /// Returns the node ids of `tokens` from the root; the last token ends no block.
    fn path(&self, tokens: &[i32]) -> Vec<NodeId> {
        let mut path = vec![ROOT];
        let mut node = self.node(ROOT);
        let fed = &tokens[..tokens.len().saturating_sub(1)];
        for block in fed.as_chunks::<BLOCK_TOKENS>().0 {
            let Some(&id) = node.children.get(&hash_block(&node.hash, block)) else {
                break;
            };
            path.push(id);
            node = self.node(id);
        }
        path
    }

    /// Returns the node holding all full blocks of `tokens`.
    fn full_node(&self, tokens: &[i32]) -> Option<NodeId> {
        let mut probe = tokens.to_vec();
        probe.push(0);
        self.path(&probe).get(tokens.len() / BLOCK_TOKENS).copied()
    }

    /// Returns how many prompt tokens have pages here, restorable or not.
    pub fn known(&self, prompt: &[i32]) -> usize {
        (self.path(prompt).len() - 1) * BLOCK_TOKENS
    }

    /// Returns whether a tail copy ends exactly at `tokens`.
    pub fn copied(&self, tokens: &[i32]) -> bool {
        self.full_node(tokens).is_some_and(|id| {
            let node = self.node(id);
            let rest = &tokens[node.depth * BLOCK_TOKENS..];
            node.tails.contains_key(&hash_block(&node.hash, rest))
        })
    }

    /// Stores a copy behind `tokens`, whose full pages are already registered.
    pub fn add_tail(&mut self, tokens: &[i32], snapshot: Snapshot<S>) {
        if self.max_snapshots == 0 {
            return;
        }
        let Some(id) = self.full_node(tokens) else {
            return;
        };
        let node = self.node(id);
        let rest = &tokens[node.depth * BLOCK_TOKENS..];
        let key = hash_block(&node.hash, rest);
        if !self.owners.contains_key(&key) {
            let tokens = rest.to_vec();
            self.node_mut(id)
                .tails
                .insert(key, Tail { tokens, snapshot });
            self.keep(key, Owner::Tail(id));
        }
    }

    /// Finds the deepest restorable prefix, leaving at least one token unfed.
    pub fn match_prompt(
        &mut self,
        prompt: &[i32],
        live_match: Option<&dyn Fn(NodeId) -> Option<usize>>,
        tick: u64,
    ) -> Option<RadixMatch> {
        let mut pages = Vec::new();
        let mut best: Option<(NodeId, usize, Option<usize>, Option<BlockHash>)> = None;
        let mut n = 0;
        for id in self.path(prompt) {
            let end = self.node(id).depth * BLOCK_TOKENS;
            if id != ROOT {
                let node = self.node_mut(id);
                node.last_used = tick;
                pages.push(node.page);
                let slot = live_match.and_then(|f| f(id));
                if slot.is_some() || node.snapshot.is_some() {
                    best = Some((id, end, slot, None));
                    n = end;
                }
            }
            for (&key, tail) in &self.node(id).tails {
                let m = end + tail.tokens.len();
                if n < m && m < prompt.len() && tail.tokens == prompt[end..m] {
                    best = Some((id, m, None, Some(key)));
                    n = m;
                }
            }
        }
        let (node, tokens, slot, tail) = best?;
        self.hits += 1;
        match (tail, slot) {
            (Some(key), _) => self.touch(&key),
            (None, None) => {
                let key = self.node(node).hash;
                self.touch(&key);
            }
            _ => {}
        }
        pages.truncate(self.node(node).depth);
        Some(RadixMatch {
            node,
            pages,
            tokens,
            slot,
            tail,
        })
    }

    /// Returns the copy to restore for a match, if it is still cached.
    pub fn snapshot(&self, m: &RadixMatch) -> Option<&Snapshot<S>> {
        let node = self.nodes.get(&m.node)?;
        match m.tail {
            Some(key) => node.tails.get(&key).map(|t| &t.snapshot),
            None => node.snapshot.as_ref(),
        }
    }

    /// Revalidates an admission after reclaiming a destination slot.
    pub fn contains_path(&self, node: NodeId, pages: &[u32]) -> bool {
        let Some(found) = self.nodes.get(&node) else {
            return false;
        };
        if pages.len() != found.depth {
            return false;
        }
        let mut id = node;
        for page in pages.iter().rev() {
            if self.by_page.get(page) != Some(&id) {
                return false;
            }
            id = self.node(id).parent;
        }
        id == ROOT
    }

    fn remove(&mut self, id: NodeId, paged: &mut PagedKVAllocator) -> Result<()> {
        self.drop_snapshots(id);
        let Some(node) = self.nodes.remove(&id) else {
            return Ok(());
        };
        self.node_mut(node.parent).children.remove(&node.hash);
        self.by_page.remove(&node.page);
        paged.unpin_page(node.page)
    }

    /// Drops all that begins with the first page of `tokens`, plus short tails.
    pub fn forget(&mut self, tokens: &[i32], paged: &mut PagedKVAllocator) -> Result<()> {
        let stale: Vec<BlockHash> = self
            .node(ROOT)
            .tails
            .iter()
            .filter(|(_, t)| tokens.starts_with(&t.tokens))
            .map(|(&k, _)| k)
            .collect();
        for key in stale {
            self.drop_snapshot(&key);
        }
        let head = &tokens[..tokens.len().min(BLOCK_TOKENS)];
        let Some(&first) = self.node(ROOT).children.get(&hash_block(&ROOT_HASH, head)) else {
            return Ok(());
        };
        let mut gone = vec![first];
        let mut seen = HashSet::from([first]);
        for (&id, node) in &self.nodes {
            if id != ROOT && seen.contains(&node.parent) {
                seen.insert(id);
                gone.push(id);
            }
        }
        for id in gone.into_iter().rev() {
            self.remove(id, paged)?;
        }
        Ok(())
    }

    /// Evicts the least recently used unreferenced leaf and returns its page.
    pub fn evict_one_leaf(&mut self, paged: &mut PagedKVAllocator) -> Result<Option<u32>> {
        let leaf = self
            .nodes
            .iter()
            .filter(|(&id, n)| id != ROOT && n.children.is_empty() && paged.refcount(n.page) == 1)
            .min_by_key(|(_, n)| n.last_used)
            .map(|(&id, n)| (id, n.page));
        let Some((id, page)) = leaf else {
            return Ok(None);
        };
        self.remove(id, paged)?;
        self.evictions += 1;
        Ok(Some(page))
    }

    /// Counts nodes that repeated leaf eviction could free.
    pub fn evictable_count(&self, paged: &PagedKVAllocator) -> usize {
        // A referenced descendant keeps every ancestor from becoming a leaf.
        let mut blocked = HashSet::new();
        let mut count = 0;
        for (&id, node) in self.nodes.iter().rev() {
            if id == ROOT {
                continue;
            }
            if blocked.contains(&id) || paged.refcount(node.page) != 1 {
                blocked.insert(node.parent);
            } else {
                count += 1;
            }
        }
        count
    }

    pub fn clear(&mut self, paged: &mut PagedKVAllocator) -> Result<()> {
        let ids: Vec<NodeId> = self.nodes.keys().copied().skip(1).collect();
        for id in ids.into_iter().rev() {
            self.remove(id, paged)?;
        }
        self.drop_snapshots(ROOT);
        Ok(())
    }

    pub fn stats(&self, paged: Option<&PagedKVAllocator>) -> RadixStats {
        let snapshot_bytes = self
            .nodes
            .values()
            .map(|n| {
                n.snapshot.as_ref().map_or(0, |s| s.bytes)
                    + n.tails.values().map(|t| t.snapshot.bytes).sum::<usize>()
            })
            .sum();
        RadixStats {
            nodes: self.len(),
            snapshots: self.lru.len(),
            snapshot_bytes,
            hits: self.hits,
            dedups: self.dedups,
            evictions: self.evictions,
            shared_pages: paged.map_or(0, |kv| {
                self.by_page.keys().filter(|&&p| kv.refcount(p) > 1).count()
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: usize = BLOCK_TOKENS;

    fn tokens(n: usize, seed: i32) -> Vec<i32> {
        (0..n as i32).map(|i| i + seed).collect()
    }

    fn snap(bytes: usize) -> Snapshot<usize> {
        Snapshot { data: bytes, bytes }
    }

    fn setup(pages: u32) -> (RadixKVTree<usize>, PagedKVAllocator) {
        let kv = PagedKVAllocator::new(pages, 4, false).unwrap();
        (RadixKVTree::new(8), kv)
    }

    fn register(
        tree: &mut RadixKVTree<usize>,
        kv: &mut PagedKVAllocator,
        slot: usize,
        t: &[i32],
        tick: u64,
    ) -> usize {
        let pages = kv.allocate_for_slot(slot, t.len()).unwrap().to_vec();
        let mut capture = |at| Some(snap(at));
        let capture = Capture {
            hw: t.len() / B * B,
            rewind_limit: 32,
            capture: &mut capture,
        };
        tree.register_chain(t, &pages, kv, tick, Some(capture))
            .unwrap()
    }

    #[test]
    fn hash_is_sha256_of_parent_and_le_tokens() {
        let mut bytes = ROOT_HASH.to_vec();
        bytes.extend_from_slice(&[1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
        assert_eq!(
            hash_block(&ROOT_HASH, &[1, -1]),
            BlockHash::from(Sha256::digest(&bytes))
        );
    }

    #[test]
    fn dedups_blocks_and_matches_leaving_one_token() {
        let (mut tree, mut kv) = setup(8);
        let t = tokens(2 * B, 0);
        assert_eq!(register(&mut tree, &mut kv, 0, &t, 1), 2);
        // The duplicate keeps the first pages and pins nothing.
        assert_eq!(register(&mut tree, &mut kv, 1, &t, 2), 0);
        assert_eq!((kv.refcount(0), kv.refcount(2)), (2, 1));
        assert_eq!(tree.known(&t), B);
        assert_eq!(tree.known(&tokens(2 * B + 1, 0)), 2 * B);

        // Only the last block was inside the rewind limit when captured.
        let m = tree.match_prompt(&tokens(2 * B + 1, 0), None, 3).unwrap();
        assert_eq!(
            (m.tokens, m.pages.clone(), m.tail),
            (2 * B, vec![0, 1], None)
        );
        assert_eq!(tree.snapshot(&m).unwrap().bytes, 2 * B);
        assert!(tree.contains_path(m.node, &m.pages));
        assert!(!tree.contains_path(m.node, &[0, 2]));
        assert!(tree.match_prompt(&t, None, 4).is_none());

        let live = |_| Some(3);
        let m = tree
            .match_prompt(&tokens(B + 5, 0), Some(&live), 5)
            .unwrap();
        assert_eq!((m.tokens, m.slot, m.pages.len()), (B, Some(3), 1));
        assert_eq!(tree.stats(Some(&kv)).hits, 2);
    }

    #[test]
    fn rejects_bad_pages() {
        let (mut tree, mut kv) = setup(4);
        let t = tokens(2 * B, 0);
        kv.allocate_for_slot(0, 2 * B).unwrap();
        for pages in [&[0][..], &[0, 0], &[0, 3]] {
            assert!(tree.register_chain(&t, pages, &mut kv, 0, None).is_err());
        }
        tree.register_chain(&t, &[0, 1], &mut kv, 0, None).unwrap();
        let other = tokens(B, 9);
        assert!(tree.register_chain(&other, &[0], &mut kv, 0, None).is_err());
    }

    #[test]
    fn tail_snapshots_extend_past_the_page() {
        let (mut tree, mut kv) = setup(4);
        let t = tokens(B + 100, 0);
        let pages = kv.allocate_for_slot(0, t.len()).unwrap().to_vec();
        tree.register_chain(&t, &pages, &mut kv, 0, None).unwrap();
        tree.add_tail(&t, snap(7));
        tree.add_tail(&t, snap(9));
        assert!(tree.copied(&t));
        assert!(!tree.copied(&t[..B + 99]));
        assert_eq!(tree.stats(None).snapshot_bytes, 7);

        let prompt = tokens(B + 101, 0);
        let m = tree.match_prompt(&prompt, None, 1).unwrap();
        assert_eq!((m.tokens, m.pages.len()), (B + 100, 1));
        assert_eq!(tree.snapshot(&m).unwrap().data, 7);
        // A tail must leave a token to feed.
        assert!(tree.match_prompt(&t, None, 2).is_none());

        tree.add_tail(&t[..10], snap(1));
        let short = tree.match_prompt(&t[..11], None, 3).unwrap();
        assert_eq!((short.tokens, short.pages.len()), (10, 0));
        tree.forget(&t[..20], &mut kv).unwrap();
        assert!(!tree.copied(&t[..10]));
    }

    #[test]
    fn snapshot_count_is_lru_bounded() {
        let kv = &mut PagedKVAllocator::new(1, 1, false).unwrap();
        let mut tree = RadixKVTree::<usize>::new(2);
        tree.add_tail(&[1], snap(1));
        tree.add_tail(&[2], snap(2));
        assert!(tree.match_prompt(&[1, 0], None, 0).is_some());
        tree.add_tail(&[3], snap(3));
        assert!(tree.copied(&[1]) && !tree.copied(&[2]) && tree.copied(&[3]));
        tree.clear(kv).unwrap();
        assert_eq!(tree.stats(None).snapshots, 0);

        let mut off = RadixKVTree::<usize>::new(0);
        off.add_tail(&[1], snap(1));
        assert!(!off.copied(&[1]));
    }

    #[test]
    fn evicts_unreferenced_leaves_oldest_first() {
        let (mut tree, mut kv) = setup(8);
        let a = tokens(2 * B, 0);
        let b = tokens(B, 50_000);
        register(&mut tree, &mut kv, 0, &a, 5);
        register(&mut tree, &mut kv, 1, &b, 1);
        assert_eq!(tree.evictable_count(&kv), 0);
        assert_eq!(tree.evict_one_leaf(&mut kv).unwrap(), None);
        kv.free_slot(0).unwrap();
        kv.free_slot(1).unwrap();
        assert_eq!(tree.evictable_count(&kv), 3);
        assert_eq!(tree.evict_one_leaf(&mut kv).unwrap(), Some(2));
        assert_eq!(tree.evict_one_leaf(&mut kv).unwrap(), Some(1));
        assert_eq!(tree.stats(None).evictions, 2);
        assert_eq!((tree.len(), kv.free_count()), (1, 7));
    }

    #[test]
    fn forget_removes_every_branch_of_a_first_page() {
        let (mut tree, mut kv) = setup(8);
        let a = tokens(2 * B, 0);
        let mut fork = a.clone();
        fork[B] = -1;
        register(&mut tree, &mut kv, 0, &a, 0);
        register(&mut tree, &mut kv, 1, &fork, 0);
        register(&mut tree, &mut kv, 2, &tokens(B, 50_000), 0);
        assert_eq!(tree.len(), 4);
        tree.forget(&a[..B], &mut kv).unwrap();
        assert_eq!((tree.len(), tree.known(&fork)), (1, 0));
        tree.clear(&mut kv).unwrap();
        assert!(tree.is_empty());
    }
}

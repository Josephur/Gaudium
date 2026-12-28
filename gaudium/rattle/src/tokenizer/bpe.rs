//! Safe Rust border for BPE merge loops (`gr_tiktoken_merge`, `gr_bpe_merge_all`) and flat
//! open-addressing rank/merge tables in `gaudium/rattle/rt/src/tokenizer/bpe.rt`.
use std::collections::HashMap;
use std::mem::MaybeUninit;

const BPE_OK: u8 = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RankSlot {
    pub hash: u64,
    pub offset: u32,
    pub len: u32,
    pub rank: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MergeSlot {
    pub key: u64,
    pub rank: i32,
    pub merged: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeapCand {
    rank: i32,
    pos: usize,
    a: usize,
    b: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BpeResult {
    status: u8,
    n_out: usize,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_tiktoken_merge(
        slots: *const RankSlot,
        slots_len: usize,
        arena: *const u8,
        arena_len: usize,
        raw: *const u8,
        raw_len: usize,
        end: *mut usize,
        end_len: usize,
        prev: *mut usize,
        prev_len: usize,
        alive: *mut u8,
        alive_len: usize,
        heap: *mut HeapCand,
        heap_len: usize,
        out: *mut i32,
        out_len: usize,
        res: *mut BpeResult,
    );

    #[allow(clippy::too_many_arguments)]
    fn gr_bpe_merge_all(
        merges: *const MergeSlot,
        merges_len: usize,
        ids: *mut i32,
        ids_len: usize,
        prev: *mut usize,
        prev_len: usize,
        next: *mut usize,
        next_len: usize,
        alive: *mut u8,
        alive_len: usize,
        heap: *mut HeapCand,
        heap_len: usize,
        out: *mut i32,
        out_len: usize,
        res: *mut BpeResult,
    );
}

#[inline(always)]
fn hash_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &byte in b {
        h ^= byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 33)
}

#[inline(always)]
fn hash_pair(key: u64) -> u64 {
    let x = key.wrapping_mul(0x9e3779b97f4a7c15);
    x ^ (x >> 32)
}

/// Immutable flat open-addressing table for zero-copy tiktoken / Tekken rank lookups in Rattle.
pub struct RankTable {
    slots: Vec<RankSlot>,
    arena: Vec<u8>,
}

impl RankTable {
    /// Builds a flat power-of-two open-addressing table (`load <= 0.5`) from a rank map.
    // TODO(rusty-bends-overhaul): every non-negative rank entry in `ranks` is stored in an
    // addressable slot with `offset + len <= arena.len()` and table capacity > `ranks.len()`.
    pub fn from_map(ranks: &HashMap<Vec<u8>, i32>) -> Self {
        let cap = ranks.len().saturating_mul(2).max(16).next_power_of_two();
        let total_bytes: usize = ranks.keys().map(Vec::len).sum();
        let mut arena = Vec::with_capacity(total_bytes);
        let mut slots = vec![RankSlot { hash: 0, offset: 0, len: 0, rank: -1 }; cap];
        let mask = cap - 1;
        for (bytes, &rank) in ranks {
            if rank < 0 {
                continue;
            }
            let offset = u32::try_from(arena.len()).expect("rank arena fits in u32");
            let len = u32::try_from(bytes.len()).expect("token length fits in u32");
            arena.extend_from_slice(bytes);
            let h = hash_bytes(bytes);
            let mut idx = (h as usize) & mask;
            while slots[idx].rank >= 0 {
                idx = (idx + 1) & mask;
            }
            slots[idx] = RankSlot { hash: h, offset, len, rank };
        }
        Self { slots, arena }
    }
}

/// Immutable flat open-addressing table for zero-copy HF BPE pair lookups in Rattle.
pub struct MergeTable {
    slots: Vec<MergeSlot>,
}

impl MergeTable {
    /// Builds a flat power-of-two open-addressing table (`load <= 0.5`) from a merge map.
    // TODO(rusty-bends-overhaul): every non-negative merge rank entry in `merges` is stored at
    // a unique slot with table capacity > `merges.len()`.
    pub fn from_map(merges: &HashMap<u64, (i32, i32)>) -> Self {
        let cap = merges.len().saturating_mul(2).max(16).next_power_of_two();
        let mut slots = vec![MergeSlot { key: 0, rank: -1, merged: 0 }; cap];
        let mask = cap - 1;
        for (&key, &(rank, merged)) in merges {
            if rank < 0 {
                continue;
            }
            let h = hash_pair(key);
            let mut idx = (h as usize) & mask;
            while slots[idx].rank >= 0 {
                idx = (idx + 1) & mask;
            }
            slots[idx] = MergeSlot { key, rank, merged };
        }
        Self { slots }
    }
}

/// Rank-table BPE merge of `raw` bytes using `table`, returning merged token IDs.
// TODO(rusty-bends-overhaul): a piece of `n` bytes merges into at most `n` tokens and performs
// at most `3 * n` min-heap pushes.
pub fn tiktoken_merge(table: &RankTable, raw: &[u8]) -> Vec<i32> {
    let n = raw.len();
    if n == 0 {
        return Vec::new();
    }
    const SMALL: usize = 64;
    let mut out: Vec<i32> = Vec::with_capacity(n);
    let mut res = MaybeUninit::<BpeResult>::uninit();

    let r = if n <= SMALL {
        let mut end = [const { MaybeUninit::<usize>::uninit() }; SMALL];
        let mut prev = [const { MaybeUninit::<usize>::uninit() }; SMALL];
        let mut alive = [const { MaybeUninit::<u8>::uninit() }; SMALL];
        let mut heap = [const { MaybeUninit::<HeapCand>::uninit() }; SMALL * 3];
        // SAFETY: `n <= SMALL`, so all scratch arrays and `out` satisfy the required capacities.
        unsafe {
            gr_tiktoken_merge(
                table.slots.as_ptr(),
                table.slots.len(),
                table.arena.as_ptr(),
                table.arena.len(),
                raw.as_ptr(),
                n,
                end.as_mut_ptr().cast(),
                n,
                prev.as_mut_ptr().cast(),
                n,
                alive.as_mut_ptr().cast(),
                n,
                heap.as_mut_ptr().cast(),
                n * 3,
                out.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    } else {
        let heap_cap = n.saturating_mul(3);
        let mut end: Vec<usize> = Vec::with_capacity(n);
        let mut prev: Vec<usize> = Vec::with_capacity(n);
        let mut alive: Vec<u8> = Vec::with_capacity(n);
        let mut heap: Vec<HeapCand> = Vec::with_capacity(heap_cap);
        // SAFETY: every scratch buffer has exact required capacity (`3 * n` for `heap`, `n` others).
        unsafe {
            gr_tiktoken_merge(
                table.slots.as_ptr(),
                table.slots.len(),
                table.arena.as_ptr(),
                table.arena.len(),
                raw.as_ptr(),
                n,
                end.as_mut_ptr(),
                n,
                prev.as_mut_ptr(),
                n,
                alive.as_mut_ptr(),
                n,
                heap.as_mut_ptr(),
                heap_cap,
                out.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    };
    assert_eq!(r.status, BPE_OK, "gr_tiktoken_merge failed with status {}", r.status);
    assert!(r.n_out <= n, "gr_tiktoken_merge n_out exceeded input length");
    // SAFETY: `gr_tiktoken_merge` wrote `r.n_out` token IDs into `out[..r.n_out]`.
    unsafe { out.set_len(r.n_out) };
    out
}

/// Pair-table BPE merge of `ids` using `table`, returning merged token IDs.
// TODO(rusty-bends-overhaul): a sequence of `n` IDs merges into at most `n` tokens and performs
// at most `3 * n` min-heap pushes.
pub fn bpe_merge_all(table: &MergeTable, ids: &[i32]) -> Vec<i32> {
    let n = ids.len();
    if n < 2 {
        return ids.to_vec();
    }
    const SMALL: usize = 64;
    let mut out: Vec<i32> = Vec::with_capacity(n);
    let mut res = MaybeUninit::<BpeResult>::uninit();

    let r = if n <= SMALL {
        let mut work = [0i32; SMALL];
        work[..n].copy_from_slice(ids);
        let mut prev = [const { MaybeUninit::<usize>::uninit() }; SMALL];
        let mut next = [const { MaybeUninit::<usize>::uninit() }; SMALL];
        let mut alive = [const { MaybeUninit::<u8>::uninit() }; SMALL];
        let mut heap = [const { MaybeUninit::<HeapCand>::uninit() }; SMALL * 3];
        // SAFETY: `n <= SMALL`, so all scratch arrays and `out` satisfy the required capacities.
        unsafe {
            gr_bpe_merge_all(
                table.slots.as_ptr(),
                table.slots.len(),
                work.as_mut_ptr(),
                n,
                prev.as_mut_ptr().cast(),
                n,
                next.as_mut_ptr().cast(),
                n,
                alive.as_mut_ptr().cast(),
                n,
                heap.as_mut_ptr().cast(),
                n * 3,
                out.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    } else {
        let heap_cap = n.saturating_mul(3);
        let mut work = ids.to_vec();
        let mut prev: Vec<usize> = Vec::with_capacity(n);
        let mut next: Vec<usize> = Vec::with_capacity(n);
        let mut alive: Vec<u8> = Vec::with_capacity(n);
        let mut heap: Vec<HeapCand> = Vec::with_capacity(heap_cap);
        // SAFETY: every scratch buffer has exact required capacity (`3 * n` for `heap`, `n` others).
        unsafe {
            gr_bpe_merge_all(
                table.slots.as_ptr(),
                table.slots.len(),
                work.as_mut_ptr(),
                n,
                prev.as_mut_ptr(),
                n,
                next.as_mut_ptr(),
                n,
                alive.as_mut_ptr(),
                n,
                heap.as_mut_ptr(),
                heap_cap,
                out.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    };
    assert_eq!(r.status, BPE_OK, "gr_bpe_merge_all failed with status {}", r.status);
    assert!(r.n_out <= n, "gr_bpe_merge_all n_out exceeded input length");
    // SAFETY: `gr_bpe_merge_all` wrote `r.n_out` token IDs into `out[..r.n_out]`.
    unsafe { out.set_len(r.n_out) };
    out
}

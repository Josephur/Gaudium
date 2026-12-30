//! Parts of one piece of memory, as `rt/src/safety/slabs.rt` lays them out.
use super::Num;

/// Where the nine parts of a slab begin, how long they are, and the bytes that they take together. The first part
/// begins at 0. There are five of `row` bytes, two of `rope`, and one each of `strip` and `merged`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slab {
    pub norm: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub cos: u64,
    pub sin: u64,
    pub strip: u64,
    pub merged: u64,
    pub row_bytes: u64,
    pub rope_bytes: u64,
    pub strip_bytes: u64,
    pub merged_bytes: u64,
    pub raw: u64,
    pub mapped: u64,
}

extern "C" {
    fn gr_slabs_slab(row: u64, rope: u64, strip: u64, merged: u64, align: u64, page: u64, out: &mut Slab) -> bool;
    fn gr_slabs_work_bytes(patches: u64, each: u64, fixed: u64, answer: u64, page: u64) -> Num;
    fn gr_slabs_strip_values(patches: u64, tokens: u64, hidden: u64, inner: u64, patch: u64, merger: u64, most_patches: u64, most_tokens: u64) -> Num;
    fn gr_slabs_budget(named: u64, available: u64, reserve: u64) -> u64;
    fn gr_slabs_admits(need: u64, named: u64, available: u64, reserve: u64) -> bool;
    fn gr_slabs_buffer_bytes(n: u64) -> Num;
    fn gr_slabs_plan_with(plan: u64, n: u64) -> Num;
}

// SAFETY, for every call of this file: the library takes plain numbers and structs of them, keeps nothing and never
// panics. What it writes to is a place on the stack.

/// As `vis_host_slab_layout`.
#[inline]
pub fn slab(row: u64, rope: u64, strip: u64, merged: u64, align: u64, page: u64) -> Option<Slab> {
    let mut out = Slab::default();
    unsafe { gr_slabs_slab(row, rope, strip, merged, align, page, &mut out) }.then_some(out)
}

/// As `vis_host_work_bytes`.
#[inline]
pub fn work_bytes(patches: u64, each: u64, fixed: u64, answer: u64, page: u64) -> Option<u64> {
    unsafe { gr_slabs_work_bytes(patches, each, fixed, answer, page) }.get()
}

/// As `vis_host_strip_elems`.
#[inline]
pub fn strip_values(patches: u64, tokens: u64, hidden: u64, inner: u64, patch: u64, merger: u64, most_patches: u64, most_tokens: u64) -> Option<u64> {
    unsafe { gr_slabs_strip_values(patches, tokens, hidden, inner, patch, merger, most_patches, most_tokens) }.get()
}

/// As `vis_host_budget`.
#[inline]
pub fn budget(named: u64, available: u64, reserve: u64) -> u64 {
    unsafe { gr_slabs_budget(named, available, reserve) }
}

/// As `vis_host_admit`.
#[inline]
pub fn admits(need: u64, named: u64, available: u64, reserve: u64) -> bool {
    unsafe { gr_slabs_admits(need, named, available, reserve) }
}

/// As `ikh_buf_bytes`.
#[inline]
pub fn buffer_bytes(n: u64) -> Option<u64> {
    unsafe { gr_slabs_buffer_bytes(n) }.get()
}

/// As `ikh_plan_add`.
#[inline]
pub fn plan_with(plan: u64, n: u64) -> Option<u64> {
    unsafe { gr_slabs_plan_with(plan, n) }.get()
}

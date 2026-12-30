//! How the prefill groups its query copies by cache chunk.

use crate::attn_group_per;

/// Query producers count copies in cache chunks. Each copy holds the same complete
/// set of KV heads. Chunk-major groups read disjoint slices. With a shared window
/// each group starts at the first copy and reads just its own width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillQueryLayout {
    ChunkQueries(u64),
    WindowQueries(u64),
}

#[inline]
pub fn prefill_query_layout(chunks: u64, capable: bool, groups: u64) -> PrefillQueryLayout {
    match chunks {
        0_u64 => PrefillQueryLayout::ChunkQueries(0_u64),
        __rb_n0 @ 1_u64..=u64::MAX => { let prev = __rb_n0 - 1_u64; match capable {
        false => PrefillQueryLayout::ChunkQueries((1_u64).checked_add(prev).expect("a number past 64 bits")),
        true => PrefillQueryLayout::WindowQueries(((1_u64).checked_add(prev).expect("a number past 64 bits")).min(attn_group_per((1_u64).checked_add(prev).expect("a number past 64 bits"), groups))),
    } },
    }
}

#[inline]
pub fn prefill_query_copies(layout: PrefillQueryLayout) -> u64 {
    match layout {
        PrefillQueryLayout::ChunkQueries(copies) => copies,
        PrefillQueryLayout::WindowQueries(copies) => copies,
    }
}

/// The batch axis flattens complete sets of KV heads in the Q tensor used by prep and GEMM.
#[inline]
pub fn prefill_query_batches(layout: PrefillQueryLayout, heads: u64) -> u64 {
    (prefill_query_copies(layout)).checked_mul(heads).expect("a number past 64 bits")
}

/// The prep kernel writes every head in each physical copy in the layout.
/// Reading the field directly also checks how the planner extracts it.
#[inline]
pub fn prefill_query_written_batches(layout: PrefillQueryLayout, heads: u64) -> u64 {
    match layout {
        PrefillQueryLayout::ChunkQueries(copies) => (heads).checked_mul(copies).expect("a number past 64 bits"),
        PrefillQueryLayout::WindowQueries(copies) => (heads).checked_mul(copies).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn prefill_query_route_ok(layout: PrefillQueryLayout, capable: bool, chunks: u64) -> bool {
    match layout {
        PrefillQueryLayout::ChunkQueries(copies) => ((copies) == (chunks)),
        PrefillQueryLayout::WindowQueries(_) => ((capable) && (((chunks) > (0_u64)))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillQueryView {
    NoQueryView,
    QueryPrefix(u64),
}

#[inline]
pub fn prefill_query_view(copies: u64, group: u64) -> PrefillQueryView {
    if ((group) <= (copies)) { PrefillQueryView::QueryPrefix((copies).saturating_sub(group)) } else { PrefillQueryView::NoQueryView }
}

#[inline]
pub fn prefill_query_view_fits(view: PrefillQueryView, copies: u64, group: u64) -> bool {
    match view {
        PrefillQueryView::NoQueryView => (!(((group) <= (copies)))),
        PrefillQueryView::QueryPrefix(suffix) => (((suffix).checked_add(group).expect("a number past 64 bits")) == (copies)),
    }
}

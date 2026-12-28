//! The contexts a Direct layout of K/V pages can be planned for.

use crate::engine::shared::kv::KV_CHUNK;

/// The two Direct program sets: one page of K/V at 4,096 positions, and the paged attention of
/// every longer context, built for at least this many positions (the checkpoint's native RoPE
/// limit) and for the served context above it.
pub(crate) const DIRECT_LONG_CTX: u64 = 262_144;

/// The K/V pages the compact-statistics fold of a paged prompt tile takes: it keeps one
/// 256-byte weight vector per page in the 16 KiB of VLM its reciprocal tables leave. A layout of
/// more pages folds with the plain statistics, whose fold keeps none.
pub(crate) const DIRECT_COMPACT_PAGES: u64 = 64;

/// The positions Qwen3.8 Direct can address: every whole page a signed 32-bit position (the
/// kernels' cursors and row indices) holds. The memory plan decides what fits below it.
pub(crate) const DIRECT_REACH: u64 = (i32::MAX as u64 / KV_CHUNK) * KV_CHUNK;

/// Whether `n` positions are a whole number of K/V pages, at least one: a context the Direct
/// layout can be planned for (its memory decides whether it fits).
pub(crate) fn direct_context_pages(n: u64) -> bool {
    n >= KV_CHUNK && n.is_multiple_of(KV_CHUNK)
}

/// The contexts Qwen3.8 Direct serves: every multiple of 4,096 positions its 32-bit positions
/// address. A context above 4,096 runs the long programs, limited to the context asked; whether
/// it fits is the memory plan's answer. Keep this admission check available to server preflight
/// on every platform.
// TODO(rusty-bends-overhaul): a served context is a whole number of K/V pages, at least one,
// and every position in it fits a signed 32-bit index.
pub(crate) fn direct_context_supported(n: u64) -> bool {
    direct_context_pages(n) && n <= DIRECT_REACH
}

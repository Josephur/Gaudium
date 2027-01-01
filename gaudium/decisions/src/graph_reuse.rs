//! Whether a graph marks its kept buffers as not to be shared with the graph's own tensors.
//!
//! A buffer that every launch writes in full may serve as scratch space until that write. A tensor that keeps rows from
//! earlier launches (a K/V cache, of which a step writes only its own rows) may not: scratch data there would replace the
//! context. A graph names those tensors with `GraphBuilder::mark_kept`.

/// Whether the reuse of persistent outputs is off for a graph.
///   asked: the graph's builder asked for it (`GraphBuilder::set_noreuse`)
///   kept:  the graph's kept tensors (persistent tensors that hold rows from earlier launches which
///          the graph's nodes do not rewrite in full)
#[inline]
pub fn gc_reuse_off(asked: bool, kept: u64) -> bool {
    ((asked) || (((kept) > (0_u64))))
}

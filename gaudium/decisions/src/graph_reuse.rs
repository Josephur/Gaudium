//! Which buffers a graph's own tensors may share.
//!
//! Where the graph compiler may put its own tensors (`synapse/graph.rs::GraphBuilder`).
//!
//! A recipe's workspace tensors are the graph's declared intermediates and the tensors the compiler
//! adds itself (slices, the unscaled sums of an FP8 GEMM, copies). By default the compiler treats
//! the buffer of every persistent tensor that a node of the graph writes as free until that node
//! runs, and places workspace tensors there instead of in the workspace (its "persistent output
//! reuse"). That holds for a tensor its node writes in full. It is wrong for a tensor that keeps
//! rows from earlier launches and whose node writes only some of them: a K/V cache, whose prep
//! kernel writes the rows of the step and whose earlier rows are the context. A workspace tensor
//! placed there overwrites the context, and every later token is computed from it.
//!
//! So a graph names its kept tensors (`GraphBuilder::mark_kept`), and the rule below decides
//! whether the graph compiles with that reuse off. With it off every workspace tensor is in the
//! recipe's workspace, whose size the recipe reports and the plan allocates.

/// Whether a graph compiles with the compiler's persistent-output reuse off.
///   asked: the graph's builder asked for it (`GraphBuilder::set_noreuse`)
///   kept:  the graph's kept tensors (persistent tensors that hold rows from earlier launches which
///          the graph's nodes do not rewrite in full)
#[inline]
pub fn gc_reuse_off(asked: bool, kept: u64) -> bool {
    ((asked) || (((kept) > (0_u64))))
}

/// Whether the bytes `[t, t + tn)` and `[h, h + hn)` share at least one byte.
#[inline]
pub(crate) fn gc_ranges_meet(t: u64, tn: u64, h: u64, hn: u64) -> bool {
    ((((((tn) > (0_u64))) && (((hn) > (0_u64))))) && (((((t) < ((h).checked_add(hn).expect("a number past 64 bits")))) && (((h) < ((t).checked_add(tn).expect("a number past 64 bits")))))))
}

/// Whether a recipe is refused for a workspace tensor at `[t, t + tn)` and a tensor at
/// `[h, h + hn)` that the graph marked as kept (`kept`).
#[inline]
pub fn gc_place_refused(t: u64, tn: u64, h: u64, hn: u64, kept: bool) -> bool {
    ((kept) && (gc_ranges_meet(t, tn, h, hn)))
}

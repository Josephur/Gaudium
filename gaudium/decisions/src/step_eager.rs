//! Which decode steps are prepared at load.

#[inline]
pub(crate) fn se_all_flag(compile_all: bool, small_all: bool, top_chunks: u64) -> bool {
    ((compile_all) || (((small_all) && (((top_chunks) <= (8_u64))))))
}

#[inline]
pub(crate) fn se_chunk_body(nch: u64, top_chunks: u64, compile_all: bool, small_all: bool) -> bool {
    ((se_all_flag(compile_all, small_all, top_chunks)) || (((((nch) == (1_u64))) || (((nch) == (top_chunks))))))
}

#[inline]
pub fn step_chunk_eager(nch: u64, top_chunks: u64, compile_all: bool, small_all: bool) -> bool {
    ((((((1_u64) <= (nch))) && (((nch) <= (top_chunks))))) && (se_chunk_body(nch, top_chunks, compile_all, small_all)))
}

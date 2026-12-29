//! The host memory admission decisions of `gaudium_base::hostmem::admission`,
//! as `rt/src/hostmem/admission.rt` implements and proves them.
use std::mem::MaybeUninit;

/// Numeric byte counts of one load stage (`keeps`, `scratch`), matching `StageBytes` in
/// `rt/src/hostmem/admission.rt`. Carries no host string pointers across the border.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageBytes {
    pub keeps: u64,
    pub scratch: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Share {
    fits: bool,
    prompts: u64,
}

/// Peak host memory result from `gr_hostmem_peak`, matching `Peak` in
/// `rt/src/hostmem/admission.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peak {
    pub bytes: u64,
    pub stage: usize,
    pub found: bool,
}

extern "C" {
    fn gr_hostmem_share(free: u64, table: u64, prompts: u64, named: bool) -> Share;
    fn gr_hostmem_peak(stages: *const StageBytes, len: usize, out: *mut Peak);
}

/// As `gaudium_base::hostmem::share`: whether `table` fits beside `ROOM` and `prompts`,
/// and the resulting prompt budget.
#[inline]
pub fn share(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
    // SAFETY: plain integer and bool values; the library keeps nothing and never panics.
    let ans = unsafe { gr_hostmem_share(free, table, prompts, named) };
    (ans.fits, ans.prompts)
}

/// As `gaudium_base::hostmem::peak` over the numeric stage slice in one FFI crossing.
#[inline]
pub fn peak(stages: &[StageBytes]) -> Peak {
    let mut out = MaybeUninit::uninit();
    // SAFETY: `stages` is valid for `stages.len()` reads during the call and `out` is
    // writable for one `Peak`. The library retains no pointers and never panics.
    unsafe {
        gr_hostmem_peak(stages.as_ptr(), stages.len(), out.as_mut_ptr());
        out.assume_init()
    }
}

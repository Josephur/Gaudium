//! Checked two-sided pitched transfer planning of `rt/src/direct_prefix/plan.rt`:
//! one FFI crossing per move sequence, reusing the same checked extent, offset, limit,
//! coalescing and split decisions across counting and preparation.

/// Enclosing allocation `[base, base + bytes)` of one side, matching `Region` in
/// `rt/src/direct_prefix/plan.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub bytes: u64,
}

/// One requested move `(side 0, side 1)`, matching `MovePair` in `rt/src/direct_prefix/plan.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MovePair {
    pub addr0: u64,
    pub bytes0: u64,
    pub addr1: u64,
    pub bytes1: u64,
}

/// One accepted linear or pitched transfer, matching `PlannedTransfer` in
/// `rt/src/direct_prefix/plan.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedTransfer {
    pub off0: u64,
    pub len0: u64,
    pub off1: u64,
    pub len1: u64,
    pub rows: u64,
    pub width: u64,
    pub pitch0: u64,
    pub pitch1: u64,
}

impl PlannedTransfer {
    pub const ZERO: Self = Self {
        off0: 0,
        len0: 0,
        off1: 0,
        len1: 0,
        rows: 0,
        width: 0,
        pitch0: 0,
        pitch1: 0,
    };
}

/// Raw summary returned by `gr_direct_prefix_plan`, matching `PlanSummary` in
/// `rt/src/direct_prefix/plan.rt`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawPlanSummary {
    count: u64,
    status: u8,
}

/// Hard-failure reasons from the shared numeric transfer planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// A move changed size or was empty.
    SizeMismatchOrEmpty,
    /// A move lay outside its enclosing allocation.
    OutOfRange,
    /// An allocation, offset, extent, or transfer count overflowed `u64`.
    Overflow,
}

/// Result of writing planned transfers into a caller-provided buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanInto {
    /// All moves accepted; `out[0..count]` holds every planned transfer.
    Ok(usize),
    /// All moves accepted, but `count > out.len()`; allocate `count` slots and re-call.
    BufferTooSmall(u64),
}

extern "C" {
    fn gr_direct_prefix_plan(
        within0_base: u64,
        within0_bytes: u64,
        within1_base: u64,
        within1_bytes: u64,
        moves: *const MovePair,
        moves_len: usize,
        out: *mut PlannedTransfer,
        out_len: usize,
        summary: *mut RawPlanSummary,
    );
}

/// Plans `moves` inside `[within[0], within[1]]` into `out` in one FFI crossing.
pub fn plan_into(
    within: [Region; 2],
    moves: &[MovePair],
    out: &mut [PlannedTransfer],
) -> Result<PlanInto, PlanError> {
    // OpenRattle takes a typed `&mut PlanSummary`, so initialize `summary` before crossing.
    let mut summary = RawPlanSummary {
        count: 0,
        status: u8::MAX,
    };
    // SAFETY: `moves` is valid for `moves.len()` reads, `out` is valid and initialized for
    // `out.len()` writes, and `summary` is initialized for one `RawPlanSummary`. The library
    // retains no pointers and never panics.
    unsafe {
        gr_direct_prefix_plan(
            within[0].base,
            within[0].bytes,
            within[1].base,
            within[1].bytes,
            moves.as_ptr(),
            moves.len(),
            out.as_mut_ptr(),
            out.len(),
            &mut summary,
        );
    }
    match summary.status {
        0 => Ok(PlanInto::Ok(
            usize::try_from(summary.count).map_err(|_| PlanError::Overflow)?,
        )),
        1 => Ok(PlanInto::BufferTooSmall(summary.count)),
        3 => Err(PlanError::SizeMismatchOrEmpty),
        4 => Err(PlanError::OutOfRange),
        _ => Err(PlanError::Overflow),
    }
}

/// Plans `moves` inside `[within[0], within[1]]`, allocating exact output storage when large moves
/// split into more transfers than `moves.len()`.
pub fn plan(within: [Region; 2], moves: &[MovePair]) -> Result<Vec<PlannedTransfer>, PlanError> {
    if moves.is_empty() {
        let mut empty = [];
        let _ = plan_into(within, moves, &mut empty)?;
        return Ok(Vec::new());
    }
    const STACK_CAP: usize = 64;
    if moves.len() <= STACK_CAP {
        let mut buf = [PlannedTransfer::ZERO; STACK_CAP];
        match plan_into(within, moves, &mut buf)? {
            PlanInto::Ok(n) => return Ok(buf[..n].to_vec()),
            PlanInto::BufferTooSmall(need) => {
                let need = usize::try_from(need).map_err(|_| PlanError::Overflow)?;
                let mut out = vec![PlannedTransfer::ZERO; need];
                match plan_into(within, moves, &mut out)? {
                    PlanInto::Ok(n) => {
                        out.truncate(n);
                        return Ok(out);
                    }
                    PlanInto::BufferTooSmall(_) => return Err(PlanError::Overflow),
                }
            }
        }
    }
    let mut out = vec![PlannedTransfer::ZERO; moves.len()];
    match plan_into(within, moves, &mut out)? {
        PlanInto::Ok(n) => {
            out.truncate(n);
            Ok(out)
        }
        PlanInto::BufferTooSmall(need) => {
            let need = usize::try_from(need).map_err(|_| PlanError::Overflow)?;
            out.resize(need, PlannedTransfer::ZERO);
            match plan_into(within, moves, &mut out)? {
                PlanInto::Ok(n) => {
                    out.truncate(n);
                    Ok(out)
                }
                PlanInto::BufferTooSmall(_) => Err(PlanError::Overflow),
            }
        }
    }
}

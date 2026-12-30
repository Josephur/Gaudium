//! Safe Rust wrappers for the proved Gaudi 2 bounds helpers in `rt/src/bounds.rt`.

extern "C" {
    fn gr_checked_hbm(addr: u64, offset: u64, bytes: u64) -> bool;
    fn gr_tile_tx_bytes(
        base: u64,
        arena: u64,
        offset: u64,
        capacity: u64,
        row_bytes: u64,
        rows: u32,
        out: *mut u64,
    ) -> bool;
    fn gr_checked_aligned_window(
        offset: u64,
        bytes: u64,
        align: u64,
        limit: u64,
        out: *mut u64,
    ) -> bool;
    fn gr_checked_step_bounds(cur_pos: u64, rows: u64, ctx_bucket: u64, max_ctx: u64) -> bool;
    fn gr_checked_packed_rows(
        total_rows: u64,
        max_step_rows: u64,
        border_offset: u64,
        border_rows: u64,
        check_border: bool,
    ) -> bool;
    fn gr_checked_wave_partition(live: u64, max_width: u64, stages: u64, out: *mut u64) -> bool;
}

pub fn checked_hbm(addr: u64, offset: u64, bytes: u64) -> bool {
    // SAFETY: plain integer arguments passed by value.
    unsafe { gr_checked_hbm(addr, offset, bytes) }
}

pub fn tile_tx_bytes(
    base: u64,
    arena: u64,
    offset: u64,
    capacity: u64,
    row_bytes: u64,
    rows: u32,
) -> Option<u64> {
    let mut out = 0u64;
    // SAFETY: plain integer arguments and valid writable `&mut u64` stack slot.
    let ok = unsafe { gr_tile_tx_bytes(base, arena, offset, capacity, row_bytes, rows, &mut out) };
    ok.then_some(out)
}

pub fn checked_aligned_window(offset: u64, bytes: u64, align: u64, limit: u64) -> Option<u64> {
    let mut out = 0u64;
    // SAFETY: plain integer arguments and valid writable `&mut u64` stack slot.
    let ok = unsafe { gr_checked_aligned_window(offset, bytes, align, limit, &mut out) };
    ok.then_some(out)
}

pub fn checked_step_bounds(cur_pos: u64, rows: u64, ctx_bucket: u64, max_ctx: u64) -> bool {
    // SAFETY: plain integer arguments passed by value.
    unsafe { gr_checked_step_bounds(cur_pos, rows, ctx_bucket, max_ctx) }
}

pub fn checked_packed_rows(
    total_rows: u64,
    max_step_rows: u64,
    border_offset: u64,
    border_rows: u64,
    check_border: bool,
) -> bool {
    // SAFETY: plain integer and bool arguments passed by value.
    unsafe {
        gr_checked_packed_rows(total_rows, max_step_rows, border_offset, border_rows, check_border)
    }
}

pub fn checked_wave_partition(live: u64, max_width: u64, stages: u64) -> Option<u64> {
    let mut out = 0u64;
    // SAFETY: plain integer arguments and valid writable `&mut u64` stack slot.
    let ok = unsafe { gr_checked_wave_partition(live, max_width, stages, &mut out) };
    ok.then_some(out)
}

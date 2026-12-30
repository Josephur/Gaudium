//! Which recurrent state is cleared before a request, and in which pieces.
//!
//! Per-request device state reset (`engine/request_reset.rs`):
//!   - Resets DeltaNet start state (`slot 0` of `ring 0` normally; full allocated rings on `Full`)
//!     using separate `alloc_slots` for recurrent state (`s`) and conv state (`cs`) so a 1-slot
//!     recurrent replay ring is never zeroed past its allocation.
//!   - Computes overflow-free dirty byte / row spans for ChunkMajor and HeadMajor caches.
//!   - Tracks per-request written high-water rows and transitions `ResetState` across request begin
//!     and successful completion (so a failed request automatically zeroes written rows next turn).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RrMode {
    RrModeAuto,
    RrModeDirty,
    RrModeFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RrScope {
    RrScopeState,
    RrScopeDirty,
    RrScopeFull,
}

#[inline]
pub fn rr_scope(mode: RrMode, unclean: bool) -> RrScope {
    match mode {
        RrMode::RrModeFull => RrScope::RrScopeFull,
        RrMode::RrModeDirty => RrScope::RrScopeDirty,
        RrMode::RrModeAuto => match unclean {
        true => RrScope::RrScopeDirty,
        false => RrScope::RrScopeState,
    },
    }
}

#[inline]
pub fn rr_scope_is_state(scope: RrScope) -> bool {
    match scope {
        RrScope::RrScopeState => true,
        _ => false,
    }
}

#[inline]
pub fn rr_is_state_only(mode: RrMode, unclean: bool) -> bool {
    rr_scope_is_state(rr_scope(mode, unclean))
}

#[inline]
pub fn rr_kept_hw(scope: RrScope, dirty_rows: u64) -> u64 {
    match scope {
        RrScope::RrScopeState => dirty_rows,
        _ => 0_u64,
    }
}

#[inline]
pub fn rr_zero_both_rings(scope: RrScope) -> bool {
    match scope {
        RrScope::RrScopeFull => true,
        _ => false,
    }
}

/// Bytes of one DeltaNet tensor ring (`s[p]` or `cs[p]`) to zero for a request.
/// `alloc_slots` is that tensor's own ring slot count (`gdn_state_slots()` for `s`,
/// `gdn_slots()` for `cs`). In State/Dirty modes only slot 0 (`one_bytes`) is zeroed.
#[inline]
pub fn rr_gdn_zero_bytes(scope: RrScope, one_bytes: u64, alloc_slots: u64) -> u64 {
    match scope {
        RrScope::RrScopeFull => (one_bytes).checked_mul((1_u64).max(alloc_slots)).expect("a number past 64 bits"),
        RrScope::RrScopeDirty => one_bytes,
        RrScope::RrScopeState => one_bytes,
    }
}

#[inline]
pub fn rr_div_ceil_pick(q: u64, rem_gt_zero: bool) -> u64 {
    match rem_gt_zero {
        true => (q).checked_add(1_u64).expect("a number past 64 bits"),
        false => q,
    }
}

#[inline]
pub fn rr_div_ceil(rows: u64, block: u64) -> u64 {
    match rows {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let rp = __rb_n0 - 1_u64; match block {
        0_u64 => (1_u64).checked_add(rp).expect("a number past 64 bits"),
        __rb_n0 @ 1_u64..=u64::MAX => { let bm1 = __rb_n0 - 1_u64; rr_div_ceil_pick({ let __a = (1_u64).checked_add(rp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(bm1).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }, (({ let __a = (1_u64).checked_add(rp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(bm1).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) > (0_u64))) },
    } },
    }
}

#[inline]
pub fn rr_chunk_dirty_nonzero(cache_bytes: u64, c: u64, dirty_rows: u64, chunk_rows: u64) -> u64 {
    match cache_bytes {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let cp = __rb_n0 - 1_u64; ({ let __a = (1_u64).checked_add(cp).expect("a number past 64 bits"); let __b = c; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul((rr_div_ceil(dirty_rows, chunk_rows)).min(c)).expect("a number past 64 bits") },
    }
}

/// Prefix bytes to zero in a ChunkMajor KV cache (`0` when `dirty_rows == 0` or `cache_bytes == 0`).
#[inline]
pub fn rr_chunk_dirty_bytes(cache_bytes: u64, chunks: u64, dirty_rows: u64, chunk_rows: u64) -> u64 {
    match dirty_rows {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let rp = __rb_n0 - 1_u64; rr_chunk_dirty_nonzero(cache_bytes, (1_u64).max(chunks), (1_u64).checked_add(rp).expect("a number past 64 bits"), chunk_rows) },
    }
}

#[inline]
pub fn rr_head_dirty_pick(r: u64, cand: u64, fits: bool) -> u64 {
    match fits {
        true => cand,
        false => r,
    }
}

#[inline]
pub fn rr_head_dirty_align_nz(r: u64, dirty: u64, block: u64, rem_zero: bool, floor: u64) -> u64 {
    match rem_zero {
        true => dirty,
        false => rr_head_dirty_pick(r, (floor).checked_add(block).expect("a number past 64 bits"), ((block) <= ((r).saturating_sub(floor)))),
    }
}

#[inline]
pub fn rr_head_dirty_block(r: u64, dirty: u64, block: u64) -> u64 {
    match block {
        0_u64 => dirty,
        __rb_n0 @ 1_u64..=u64::MAX => { let bm1 = __rb_n0 - 1_u64; rr_head_dirty_align_nz(r, dirty, (1_u64).checked_add(bm1).expect("a number past 64 bits"), (({ let __a = dirty; let __b = (1_u64).checked_add(bm1).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)), ({ let __a = dirty; let __b = (1_u64).checked_add(bm1).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul((1_u64).checked_add(bm1).expect("a number past 64 bits")).expect("a number past 64 bits")) },
    }
}

#[inline]
pub fn rr_head_dirty_lt(r: u64, dirty: u64, block: u64, within: bool) -> u64 {
    match within {
        true => rr_head_dirty_block(r, dirty, block),
        false => r,
    }
}

/// Rows per head to zero in a HeadMajor cache, rounded up to `row_block` and clamped at `max(1, rows)`.
#[inline]
pub fn rr_head_dirty_rows(rows: u64, dirty_rows: u64, row_block: u64) -> u64 {
    match dirty_rows {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let rp = __rb_n0 - 1_u64; rr_head_dirty_lt((1_u64).max(rows), (1_u64).checked_add(rp).expect("a number past 64 bits"), row_block, (((1_u64).checked_add(rp).expect("a number past 64 bits")) < ((1_u64).max(rows)))) },
    }
}

#[inline]
pub fn rr_head_full_span(rows: u64, n: u64) -> bool {
    ((n) == ((1_u64).max(rows)))
}

#[inline]
pub fn rr_head_span_bytes(cache_bytes: u64, heads: u64, rows: u64, n: u64) -> u64 {
    ((n).min((1_u64).max(rows))).checked_mul({ let __a = { let __a = cache_bytes; let __b = (1_u64).max(heads); if __b == 0_u64 { 0_u64 } else { __a / __b } }; let __b = (1_u64).max(rows); if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
}

#[inline]
pub fn rr_hw_step_pick(cap: u64, base: u64, add: u64, fits: bool) -> u64 {
    match fits {
        true => (base).checked_add(add).expect("a number past 64 bits"),
        false => cap,
    }
}

#[inline]
pub fn rr_hw_add_capped(cap: u64, base: u64, add: u64) -> u64 {
    rr_hw_step_pick(cap, base, add, ((add) <= ((cap).saturating_sub(base))))
}

#[inline]
pub fn rr_hw_from_prompt(max_ctx: u64, prompt: u64, new_tokens: u64, slack: u64, p_fits: bool) -> u64 {
    match p_fits {
        true => rr_hw_add_capped(max_ctx, rr_hw_add_capped(max_ctx, prompt, new_tokens), slack),
        false => max_ctx,
    }
}

/// Row high-water mark (`min(prompt + new_tokens + slack, max_ctx)` without overflow).
#[inline]
pub fn rr_high_water(prompt: u64, new_tokens: u64, slack: u64, max_ctx: u64) -> u64 {
    rr_hw_from_prompt(max_ctx, prompt, new_tokens, slack, ((prompt) <= (max_ctx)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RrState {
    RrState(RrMode, u64, u64, bool),
}

#[inline]
pub fn rr_state_hw(st: RrState) -> u64 {
    match st {
        RrState::RrState(_, hw, _, _) => hw,
    }
}

#[inline]
pub fn rr_state_held(st: RrState) -> u64 {
    match st {
        RrState::RrState(_, _, held, _) => held,
    }
}

#[inline]
pub fn rr_state_unclean(st: RrState) -> bool {
    match st {
        RrState::RrState(_, _, _, u) => u,
    }
}

#[inline]
pub fn rr_state_mode(st: RrState) -> RrMode {
    match st {
        RrState::RrState(m, _, _, _) => m,
    }
}

#[inline]
pub fn rr_begin_kept(m: RrMode, kept: u64, prompt: u64, max_new: u64, slack: u64, max_ctx: u64) -> RrState {
    RrState::RrState(m, (kept).max(rr_high_water(prompt, max_new, slack, max_ctx)), kept, true)
}

#[inline]
pub fn rr_begin_fields(m: RrMode, hw: u64, u: bool, prompt: u64, max_new: u64, slack: u64, max_ctx: u64) -> RrState {
    rr_begin_kept(m, rr_kept_hw(rr_scope(m, u), hw), prompt, max_new, slack, max_ctx)
}

#[inline]
pub fn rr_begin(st: RrState, prompt: u64, max_new: u64, slack: u64, max_ctx: u64) -> RrState {
    match st {
        RrState::RrState(m, hw, _, u) => rr_begin_fields(m, hw, u, prompt, max_new, slack, max_ctx),
    }
}

#[inline]
pub fn rr_end_ok_fields(m: RrMode, held: u64, prompt: u64, generated: u64, slack: u64, max_ctx: u64) -> RrState {
    RrState::RrState(m, (held).max(rr_high_water(prompt, generated, slack, max_ctx)), held, false)
}

#[inline]
pub fn rr_end_ok(st: RrState, prompt: u64, generated: u64, slack: u64, max_ctx: u64) -> RrState {
    match st {
        RrState::RrState(m, _, held, _) => rr_end_ok_fields(m, held, prompt, generated, slack, max_ctx),
    }
}

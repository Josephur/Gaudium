//! The pool of host blocks for K/V rows, and when a prefix may be reused.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolAcct {
    PoolAcct(u64, u64),
}

#[inline]
pub fn pool_init(cap: u64) -> PoolAcct {
    PoolAcct::PoolAcct(0_u64, cap)
}

#[inline]
pub fn pool_total(p: PoolAcct) -> u64 {
    match p {
        PoolAcct::PoolAcct(a, f) => (a).checked_add(f).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn pool_can_alloc(p: PoolAcct, req: u64) -> bool {
    match p {
        PoolAcct::PoolAcct(_, f) => ((req) <= (f)),
    }
}

#[inline]
pub fn pool_alloc_if(a: u64, f: u64, req: u64, ok: bool) -> PoolAcct {
    match ok {
        true => PoolAcct::PoolAcct((a).checked_add(req).expect("a number past 64 bits"), (f).saturating_sub(req)),
        false => PoolAcct::PoolAcct(a, f),
    }
}

#[inline]
pub fn pool_alloc(p: PoolAcct, req: u64) -> PoolAcct {
    match p {
        PoolAcct::PoolAcct(a, f) => pool_alloc_if(a, f, req, ((req) <= (f))),
    }
}

#[inline]
pub fn pool_free_if(a: u64, f: u64, rel: u64, ok: bool) -> PoolAcct {
    match ok {
        true => PoolAcct::PoolAcct((a).saturating_sub(rel), (f).checked_add(rel).expect("a number past 64 bits")),
        false => PoolAcct::PoolAcct(a, f),
    }
}

#[inline]
pub fn pool_free(p: PoolAcct, rel: u64) -> PoolAcct {
    match p {
        PoolAcct::PoolAcct(a, f) => pool_free_if(a, f, rel, ((rel) <= (a))),
    }
}

/// Pinned (in active DMA) or busy (being written) entries may NEVER be evicted.
#[inline]
pub fn pool_can_evict(pins: u64, busy: bool) -> bool {
    ((((pins) == (0_u64))) && ((!(busy))))
}

/// Strict < on lcp and prompt_len expresses `snap_pos <= lcp - 1` and `snap_pos <= P - 1`
/// with ZERO unsigned underflow when lcp == 0 or prompt_len == 0.
#[inline]
pub fn pfx_reuse_valid(snap_pos: u64, lcp: u64, prompt_len: u64, tile: u64, need_mtp: bool, mtp_upto: u64, need_df: bool, df_upto: u64) -> bool {
    ((((((snap_pos) > (0_u64))) && (((((tile) > (0_u64))) && ((({ let __a = snap_pos; let __b = tile; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))) && (((((((snap_pos) < (lcp))) && (((snap_pos) < (prompt_len))))) && ((((((!(need_mtp))) || (((snap_pos) <= (mtp_upto))))) && ((((!(need_df))) || (((snap_pos) <= (df_upto))))))))))
}

/// Is `pos` a valid place to resume from an entry kept in host memory? The same rule as for a
/// position kept on the device (`pfx_reuse_valid`, with `cap` the rows the new prompt shares
/// with the entry's prompt, cut at the first image that differs), and the entry must hold the
/// rows before it: `saved_rows` rows are complete in host memory.
#[inline]
pub fn hc_resume_valid(pos: u64, cap: u64, prompt_len: u64, tile: u64, saved_rows: u64) -> bool {
    ((pfx_reuse_valid(pos, cap, prompt_len, tile, false, 0_u64, false, 0_u64)) && (((pos) <= (saved_rows))))
}

/// May an entry leave to make room? Never one a copy reads or writes (`pool_can_evict`), and
/// never the entry the room is for.
#[inline]
pub fn hc_can_evict(pins: u64, busy: bool, is_target: bool) -> bool {
    ((pool_can_evict(pins, busy)) && ((!(is_target))))
}

/// Bytes (or blocks) a ledger has given out.
#[inline]
pub fn pool_allocated(p: PoolAcct) -> u64 {
    match p {
        PoolAcct::PoolAcct(a, f) => a,
    }
}

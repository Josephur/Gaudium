//! Drafting with a part of the model's own layers.
//!
//! Layer-skip self-drafting invariants (issue #293)

/// Per-layer draft execution mode: skip whole layer, run attention/GDN only,
/// run MLP/MoE only, or run the full layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSkipMode {
    LsSkip,
    LsAttnOnly,
    LsMlpOnly,
    LsFull,
}

/// Constructs a `LayerSkipMode` from whether attention/GDN and MLP/MoE run.
#[inline]
pub fn ls_mode_of(runs_attn: bool, runs_mlp: bool) -> LayerSkipMode {
    match (runs_attn, runs_mlp) {
        (false, false) => LayerSkipMode::LsSkip,
        (true, false) => LayerSkipMode::LsAttnOnly,
        (false, true) => LayerSkipMode::LsMlpOnly,
        (true, true) => LayerSkipMode::LsFull,
    }
}

/// Whether a layer mode executes the attention / GDN sub-block.
#[inline]
pub fn ls_mode_runs_attn(m: LayerSkipMode) -> bool {
    match m {
        LayerSkipMode::LsSkip => false,
        LayerSkipMode::LsAttnOnly => true,
        LayerSkipMode::LsMlpOnly => false,
        LayerSkipMode::LsFull => true,
    }
}

/// Whether a layer mode executes the MLP / MoE sub-block.
#[inline]
pub fn ls_mode_runs_mlp(m: LayerSkipMode) -> bool {
    match m {
        LayerSkipMode::LsSkip => false,
        LayerSkipMode::LsAttnOnly => false,
        LayerSkipMode::LsMlpOnly => true,
        LayerSkipMode::LsFull => true,
    }
}

/// Whether a layer mode performs any work during drafting.
#[inline]
pub fn ls_mode_active(m: LayerSkipMode) -> bool {
    match m {
        LayerSkipMode::LsSkip => false,
        LayerSkipMode::LsAttnOnly => true,
        LayerSkipMode::LsMlpOnly => true,
        LayerSkipMode::LsFull => true,
    }
}

/// Whether a layer in mode `m` touches the full-attention KV cache.
#[inline]
pub fn ls_layer_touches_kv(m: LayerSkipMode, is_full_attn: bool) -> bool {
    ((ls_mode_runs_attn(m)) && (is_full_attn))
}

/// Whether a layer in mode `m` touches the GDN recurrent/conv state.
#[inline]
pub fn ls_layer_touches_gdn(m: LayerSkipMode, is_full_attn: bool) -> bool {
    ((ls_mode_runs_attn(m)) && ((!(is_full_attn))))
}

/// Whether a layer-skip plan over `n_layers` layers is valid:
///   - model has at least 1 layer
///   - at least 1 and at most `n_layers` active layers
///   - active attention and MLP counts each fit within `active_layers`
///   - every active layer runs at least one sub-block (`active_layers - active_attn <= active_mlp`)
///   - at least one attention/GDN or MLP/MoE sub-block is skipped
#[inline]
pub fn ls_plan_ok(n_layers: u64, active_layers: u64, active_attn: u64, active_mlp: u64) -> bool {
    {
        let c_n = ((n_layers) > (0_u64));
        {
        let c_a_pos = ((active_layers) > (0_u64));
        {
        let c_a_le = ((active_layers) <= (n_layers));
        {
        let c_attn_le = ((active_attn) <= (active_layers));
        {
        let c_mlp_le = ((active_mlp) <= (active_layers));
        {
        let c_cover = (((active_layers).saturating_sub(active_attn)) <= (active_mlp));
        {
        let c_reduced = ((((active_attn) < (n_layers))) || (((active_mlp) < (n_layers))));
        ((c_n) && (((c_a_pos) && (((c_a_le) && (((c_attn_le) && (((c_mlp_le) && (((c_cover) && (c_reduced))))))))))))
    }
    }
    }
    }
    }
    }
    }
}

/// Maximum draft tokens `kd <= min(want_k, kmax)` that may be drafted after a
/// verify step of `verify_rows` rows when `room` positions remain before
/// `max_ctx`, so that both the `kd` draft positions and the next verify step's
/// `kd + 1` rows fit in `room`.
#[inline]
pub fn ls_next_draft_k(room: u64, verify_rows: u64, want_k: u64, kmax: u64) -> u64 {
    {
        let avail = ((room).saturating_sub(verify_rows)).saturating_sub(1_u64);
        ((want_k).min(kmax)).min(avail)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnBuf {
    GbRing0,
    GbRing1,
    GbScratch,
}

#[inline]
pub fn ls_gdn_buf_eq(a: GdnBuf, b: GdnBuf) -> bool {
    match (a, b) {
        (GdnBuf::GbRing0, GdnBuf::GbRing0) => true,
        (GdnBuf::GbRing1, GdnBuf::GbRing1) => true,
        (GdnBuf::GbScratch, GdnBuf::GbScratch) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn ls_gdn_verified_buf(vp: bool) -> GdnBuf {
    match vp {
        false => GdnBuf::GbRing0,
        true => GdnBuf::GbRing1,
    }
}

/// The other (dead) ring that draft passes may reuse as scratch slot 0.
#[inline]
pub fn ls_gdn_dead_buf(vp: bool) -> GdnBuf {
    match vp {
        false => GdnBuf::GbRing1,
        true => GdnBuf::GbRing0,
    }
}

/// Whether a step index is odd (for ping-ponging between dead ring and scratch).
#[inline]
pub fn ls_step_odd(n: u64) -> bool {
    match n {
        0_u64 => false,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; (!(ls_step_odd(p))) },
    }
}

#[inline]
pub fn ls_gdn_in_odd(vp: bool, odd: bool) -> GdnBuf {
    match odd {
        false => ls_gdn_dead_buf(vp),
        true => GdnBuf::GbScratch,
    }
}

#[inline]
pub fn ls_gdn_out_odd(vp: bool, odd: bool) -> GdnBuf {
    match odd {
        false => GdnBuf::GbScratch,
        true => ls_gdn_dead_buf(vp),
    }
}

#[inline]
pub fn ls_gdn_in_buf(vp: bool, d: u64) -> GdnBuf {
    match d {
        0_u64 => ls_gdn_verified_buf(vp),
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; ls_gdn_in_odd(vp, ls_step_odd(p)) },
    }
}

#[inline]
pub fn ls_gdn_out_buf(vp: bool, d: u64) -> GdnBuf {
    match d {
        0_u64 => ls_gdn_dead_buf(vp),
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; ls_gdn_out_odd(vp, ls_step_odd(p)) },
    }
}

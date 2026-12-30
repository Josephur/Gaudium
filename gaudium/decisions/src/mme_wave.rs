//! Routed experts in waves on the MME engines: slots, table size and which shapes are eligible.

/// Per-slot row capacity `C`: `min(t, max_c)`.
#[inline]
pub fn mw_slot_cap(t: u64, max_c: u64) -> u64 {
    (t).min(max_c)
}

/// Worst-case slot count needed to pack `k * t` expert assignments across `ne` experts when each
/// slot holds at most `c` rows of one expert:
///   `u = min(ne, k * t)` active experts can each open 1 partial slot, plus `(k * t - u) / c`
///   additional overflow slots. Total = `u + (k * t - u) / c` (for `c >= 1`; `0` if `c == 0`).
#[inline]
pub fn mw_min_slots(k: u64, t: u64, ne: u64, c: u64) -> u64 {
    match c {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let cp = __rb_n0 - 1_u64; {
        let kt = (k).checked_mul(t).expect("a number past 64 bits");
        {
        let u = (ne).min(kt);
        (u).checked_add({ let __a = (kt).saturating_sub(u); let __b = (1_u64).checked_add(cp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
    }
    } },
    }
}

/// Slots per wave `B`: `min(max_b, req)` (at most `max_b`, the Synapse split(axis=2) limit = 64).
#[inline]
pub fn mw_wave_width(req: u64, max_b: u64) -> u64 {
    (max_b).min(req)
}

/// Number of waves `W`: `ceil(req / max_b)` when `max_b >= 1` (`0` if `max_b == 0`).
#[inline]
pub fn mw_waves(req: u64, max_b: u64) -> u64 {
    match max_b {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let bp = __rb_n0 - 1_u64; { let __a = (req).checked_add(bp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(bp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } } },
    }
}

/// Total provisioned slots `S = W * B` (`mw_waves * mw_wave_width`).
#[inline]
pub fn mw_total_slots(req: u64, max_b: u64) -> u64 {
    (mw_waves(req, max_b)).checked_mul(mw_wave_width(req, max_b)).expect("a number past 64 bits")
}

/// Whether the planned slot count is non-empty and fits inside the on-card planner's slot table.
#[inline]
pub fn mw_slots_fit(req: u64, max_b: u64, max_s: u64) -> bool {
    {
        let w = mw_waves(req, max_b);
        {
        let b = mw_wave_width(req, max_b);
        {
        let s = (w).checked_mul(b).expect("a number past 64 bits");
        ((((0_u64) < (req))) && (((((0_u64) < (max_b))) && (((((req) <= (s))) && (((s) <= (max_s))))))))
    }
    }
    }
}

/// Total entries in the multi-layer indirection table:
///   entry `0`                     = ENTRY_PASSTHROUGH (dense GEMMs)
///   entries `1 + (2*l)*ne + e`    = layer `l` expert `e` W12
///   entries `1 + (2*l+1)*ne + e`  = layer `l` expert `e` W3
#[inline]
pub fn mw_table_len(n_layers: u64, ne: u64) -> u64 {
    (1_u64).checked_add(((2_u64).checked_mul(n_layers).expect("a number past 64 bits")).checked_mul(ne).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn mw_w12_entry(layer: u64, ne: u64, expert: u64) -> u64 {
    (1_u64).checked_add((((2_u64).checked_mul(layer).expect("a number past 64 bits")).checked_mul(ne).expect("a number past 64 bits")).checked_add(expert).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn mw_w3_entry(layer: u64, ne: u64, expert: u64) -> u64 {
    (1_u64).checked_add(((((2_u64).checked_mul(layer).expect("a number past 64 bits")).checked_add(1_u64).expect("a number past 64 bits")).checked_mul(ne).expect("a number past 64 bits")).checked_add(expert).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Whether the multi-layer indirection table is non-empty, fits the firmware ABI cap, and stays
/// strictly below the router skip sentinel (`0xFFFF`) so no valid expert index can alias NULL_DESC.
#[inline]
pub fn mw_table_fits(n_layers: u64, ne: u64, max_entries: u64, skip_sentinel: u64) -> bool {
    {
        let len = mw_table_len(n_layers, ne);
        ((((0_u64) < (n_layers))) && (((((0_u64) < (ne))) && (((((len.clone()) <= (max_entries))) && (((len.clone()) <= (skip_sentinel))))))))
    }
}

/// i32 length of the HBM router buffer holding `total_acts` u16 entries (`ceil(total_acts / 2)`).
#[inline]
pub fn mw_rtr_i32_len(total_acts: u64) -> u64 {
    { let __a = (total_acts).checked_add(1_u64).expect("a number past 64 bits"); let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Contiguous control-window offsets: `[0, table_b) | [table_b, table_b+rtr_b) | [meta_off, span)`.
#[inline]
pub fn mw_ctrl_meta_off(table_bytes: u64, rtr_bytes: u64) -> u64 {
    (table_bytes).checked_add(rtr_bytes).expect("a number past 64 bits")
}

#[inline]
pub fn mw_ctrl_span(table_bytes: u64, rtr_bytes: u64, meta_bytes: u64) -> u64 {
    ((table_bytes).checked_add(rtr_bytes).expect("a number past 64 bits")).checked_add(meta_bytes).expect("a number past 64 bits")
}

#[inline]
pub fn mw_bf16_t_eligible(t: u64, max_t: u64) -> bool {
    ((((0_u64) < (t))) && (((t) <= (max_t))))
}

#[inline]
pub fn mw_bf16_eligible(has_mme_fw: bool, is_routed: bool, is_fp8: bool, is_cal: bool, is_spilled: bool, is_packed: bool, is_ar: bool, slots_ok: bool, table_ok: bool) -> bool {
    ((has_mme_fw) && (((is_routed) && ((((!(is_fp8))) && ((((!(is_cal))) && ((((!(is_spilled))) && ((((!(is_packed))) && ((((!(is_ar))) && (((slots_ok) && (table_ok))))))))))))))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MwArmState {
    MwDisarmed,
    MwArmed,
    MwUncertain,
}

/// Entering an arming mutation invalidates any cached armed state before the first H2D/FW write.
#[inline]
pub fn mw_arm_begin(s: MwArmState) -> MwArmState {
    match s {
        MwArmState::MwDisarmed => MwArmState::MwUncertain,
        MwArmState::MwArmed => MwArmState::MwUncertain,
        MwArmState::MwUncertain => MwArmState::MwUncertain,
    }
}

/// Completing an arming sequence admits cached fast-paths only on confirmed firmware success.
#[inline]
pub fn mw_arm_finish(s: MwArmState, ok: bool) -> MwArmState {
    match (s, ok) {
        (MwArmState::MwUncertain, true) => MwArmState::MwArmed,
        (_, _) => MwArmState::MwUncertain,
    }
}

/// Completing a disarm sequence clears hardware passthrough requirements only on confirmed success.
#[inline]
pub fn mw_disarm_finish(s: MwArmState, ok: bool) -> MwArmState {
    match (s, ok) {
        (_, true) => MwArmState::MwDisarmed,
        (_, false) => MwArmState::MwUncertain,
    }
}

/// Cached arm fast-path is permitted iff the runtime is confirmed `MwArmed` and the recipe key matches.
#[inline]
pub fn mw_fast_path_ok(s: MwArmState, key_matches: bool) -> bool {
    match s {
        MwArmState::MwArmed => key_matches,
        MwArmState::MwDisarmed => false,
        MwArmState::MwUncertain => false,
    }
}

/// Hardware passthrough restore (`set_passthrough`) is required whenever state is not confirmed `MwDisarmed`.
#[inline]
pub fn mw_disarm_needs_hw(s: MwArmState) -> bool {
    match s {
        MwArmState::MwDisarmed => false,
        MwArmState::MwArmed => true,
        MwArmState::MwUncertain => true,
    }
}

/// Element width in bytes for Wave MME expert weights & inputs (`1` for FP8, `2` for BF16).
#[inline]
pub fn mw_elem_bytes(is_fp8: bool) -> u64 {
    match is_fp8 {
        true => 1_u64,
        false => 2_u64,
    }
}

/// Byte stride of one expert matrix or per-slot activation slab `{d0, d1}` in HBM for the chosen precision.
#[inline]
pub fn mw_expert_bytes(d0: u64, d1: u64, is_fp8: bool) -> u64 {
    (mw_elem_bytes(is_fp8)).checked_mul((d0).checked_mul(d1).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Byte stride of one wave of FP8 F32 activation scales `{1, c, wave_slots}` (4 bytes per F32 scale).
#[inline]
pub fn mw_scale_wave_bytes(wave_slots: u64, c: u64) -> u64 {
    (4_u64).checked_mul((wave_slots).checked_mul(c).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Total per-layer F32 scale bytes for FP8 routed experts:
///   EW12_scale (2*ef*ne) + EW3_scale (h*ne) + optional EW_int_sa (ne when include_int_sa is True), x 4 bytes.
#[inline]
pub fn mw_fp8_expert_scale_bytes(h: u64, ef: u64, ne: u64, include_int_sa: bool) -> Option<u64> {
    Some(match include_int_sa {
        true => (4_u64).checked_mul(((((2_u64).checked_mul(ef)?).checked_add(h)?).checked_add(1_u64)?).checked_mul(ne)?)?,
        false => (4_u64).checked_mul((((2_u64).checked_mul(ef)?).checked_add(h)?).checked_mul(ne)?)?,
    })
}

/// Whether `(h, ef, k)` satisfies the FP8 Wave MME TPC kernel VLM/SLM capacity and vector alignment
/// bounds: `align > 0`, `0 < h <= h_cap`, `h % align == 0`, `0 < ef <= ef_cap`, `ef % align == 0`,
/// and `0 < k <= k_cap`.
#[inline]
pub fn mw_fp8_shape_ok(h: u64, ef: u64, k: u64, h_cap: u64, ef_cap: u64, align: u64, k_cap: u64) -> bool {
    match align {
        0_u64 => false,
        __rb_n0 @ 1_u64..=u64::MAX => { let ap = __rb_n0 - 1_u64; ((((0_u64) < (h))) && (((((h) <= (h_cap))) && ((((({ let __a = h; let __b = (1_u64).checked_add(ap).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((0_u64) < (ef))) && (((((ef) <= (ef_cap))) && ((((({ let __a = ef; let __b = (1_u64).checked_add(ap).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((0_u64) < (k))) && (((k) <= (k_cap)))))))))))))))) },
    }
}

/// Safety eligibility predicate for FP8 Wave MME routed-MoE lowering.
/// `cal_pass` is True only during `--fp8-calibrate` BF16 activation-scale collection (never during FP8 inference).
#[inline]
pub fn mw_fp8_eligible(has_mme_fw: bool, is_routed: bool, is_fp8: bool, cal_pass: bool, is_spilled: bool, is_packed: bool, is_ar: bool, shape_ok: bool, slots_ok: bool, table_ok: bool) -> bool {
    ((has_mme_fw) && (((is_routed) && (((is_fp8) && ((((!(cal_pass))) && ((((!(is_spilled))) && ((((!(is_packed))) && ((((!(is_ar))) && (((shape_ok) && (((slots_ok) && (table_ok))))))))))))))))))
}

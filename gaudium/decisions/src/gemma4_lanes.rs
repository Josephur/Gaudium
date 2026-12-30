//! Gemma 4 with several lanes: what is allowed, the K/V source of a layer, and the size of the sliding ring.
//!
//! - RMS normalization mode (`g4l_norm_allowed`): multi-lane execution (`lanes > 1`) requires a
//!   batch-invariant norm (e.g. `G4NormMode::Row`) because vendor `rms_norm_fwd_bf16` shifts
//!   `1 / rms` by 1-2 ULPs when the batch column count changes; FP8 weight execution requires an
//!   FP8-safe norm; single-lane BF16 permits any supported norm mode (`Row`, `Tile`, or `Vendor`).
//! - KV-sharing resolution & binding (`g4l_kv_source`, `g4l_kv_source_valid`): unshared layers
//!   (`layer < first_shared`) resolve to and bind only themselves; shared layers bind a same-kind
//!   unshared donor below `first_shared` (when `first_shared > 0`).
//!   every one of the `lanes` lanes gets its own copy of `target_bytes + dflash_bytes`.
//! - Sliding-window ring bounds (`g4l_ring_ok`): two-sided bounds ensuring `ring` holds at least
//!   `window + max(max_rows, 1) - 1` (plain/DFlash) or `window + max_rows + 1` (Assistant) and
//!   at most the kernel's `max_ring`.
//! - Per-lane & total HBM accounting (`g4l_layer_kv_bytes`, `g4l_lane_bytes`,
//!   `g4l_total_plan_bytes`, `g4l_arena_cache_bytes`, `g4l_lane_act_bytes`, `g4l_per_lane_act_bytes`,
//!   `g4l_shared_plan_bytes`, `g4l_total_act_arena_bytes`): KV-shared layers allocate 0 KV/ring bytes
//!   per lane, per-lane bytes equal unshared KV + unshared rings + DFlash per-lane state + per-lane
//!   I/O & spec state, total activation and cache arenas conserve the exact multi-lane plan total.
//! - Exclusive job admission (`g4l_job_exclusive`): requests carrying images or audio run
//!   exclusively on engines sharing media buffers across lanes.
//! - Lane admission rule (`g4l_lanes_allowed`): calibration loads with shared state and unsupported
//!   drafters refuse multi-lane serving; K=0, Assistant, and DFlash admit lanes.
//! - Batched speculative context & RoPE bounds (`g4l_spec_step_fits`): verifies `verify_rows > 0`,
//!   `cursor + verify_rows <= max_ctx`, and `cursor + verify_rows < draft_rope_len`.

/// Whether a candidate RMS normalization mode is permitted for `lanes` served lanes and `fp8`
/// weights: multi-lane execution (`lanes > 1`) requires `batch_invariant == True` and FP8 weight
/// execution requires `fp8_safe == True`, while single-lane BF16 allows any mode.
#[inline]
pub fn g4l_norm_allowed(lanes: u64, fp8: bool, batch_invariant: bool, fp8_safe: bool) -> bool {
    ((((((lanes) <= (1_u64))) || (batch_invariant))) && ((((!(fp8))) || (fp8_safe))))
}

/// Which layer holds the KV buffers read by `layer`: unshared layers (`layer < first_shared`)
/// use their own index `layer`; shared layers delegate to `shared_src`.
#[inline]
pub fn g4l_kv_source(layer: u64, first_shared: u64, shared_src: u64) -> u64 {
    if ((layer) < (first_shared)) { layer } else { shared_src }
}

/// Whether layer `layer` may bind KV buffer source `src` given `first_shared` and `same_kind`:
/// both layers must have matching attention kind (`same_kind`), unshared layers (`layer < first_shared`)
/// bind only themselves, and shared layers (`layer >= first_shared`) bind an unshared source (`src < first_shared`).
#[inline]
pub fn g4l_kv_source_valid(layer: u64, first_shared: u64, src: u64, same_kind: bool) -> bool {
    ((same_kind) && (if ((layer) < (first_shared)) { ((src) == (layer)) } else { ((src) < (first_shared)) }))
}

#[inline]
pub fn g4l_ring_ok(ring: u64, window: u64, max_rows: u64, is_assist: bool, max_ring: u64) -> bool {
    match is_assist {
        true => ((((((window) <= (ring))) && (((max_rows) < ((ring).saturating_sub(window)))))) && (((ring) <= (max_ring)))),
        false => ((((((window) <= (ring))) && ((((max_rows).saturating_sub(1_u64)) <= ((ring).saturating_sub(window)))))) && (((ring) <= (max_ring)))),
    }
}

/// Per-layer KV or sliding-ring byte contribution for a single lane:
/// unshared layers (`layer < first_shared`) allocate `kv_bytes`, shared layers add 0 bytes.
#[inline]
pub fn g4l_layer_kv_bytes(layer: u64, first_shared: u64, kv_bytes: u64) -> u64 {
    if ((layer) < (first_shared)) { kv_bytes } else { 0_u64 }
}

/// Per-lane byte footprint across unshared global KV, unshared sliding rings, DFlash per-lane
/// context state, and per-lane step I/O + sampler buffers.
#[inline]
pub fn g4l_lane_bytes(unshared_kv: u64, unshared_rings: u64, dflash_state: u64, io_bytes: u64) -> Option<u64> {
    Some(((unshared_kv).checked_add(unshared_rings)?).checked_add((dflash_state).checked_add(io_bytes)?)?)
}

/// Total HBM bytes planned across `lanes` lanes and `shared_bytes` shared device allocations.
#[inline]
pub fn g4l_total_plan_bytes(lanes: u64, lane_bytes: u64, shared_bytes: u64) -> Option<u64> {
    Some((shared_bytes).checked_add((lanes).checked_mul(lane_bytes)?)?)
}

/// Replicated multi-lane cache arena bytes (global KV or sliding-window rings):
/// every one of the `lanes` lanes gets its own copy of `target_bytes + dflash_bytes`.
#[inline]
pub fn g4l_arena_cache_bytes(target_bytes: u64, dflash_bytes: u64, lanes: u64) -> Option<u64> {
    Some((lanes).checked_mul((target_bytes).checked_add(dflash_bytes)?)?)
}

#[inline]
pub fn g4l_per_lane_act_bytes(sp_one: u64, per_lane_io: u64) -> Option<u64> {
    Some((sp_one).checked_add(per_lane_io)?)
}

#[inline]
pub fn g4l_shared_plan_bytes(weights: u64, single_act_base: u64, shared_io: u64, step_act: u64, ws: u64) -> Option<u64> {
    Some((weights).checked_add(((single_act_base).checked_add((shared_io).checked_add(step_act)?)?).checked_add(ws)?)?)
}

#[inline]
pub fn g4l_total_act_arena_bytes(single_act_base: u64, shared_io: u64, step_act: u64, per_lane_io: u64, sp_one: u64, lanes: u64) -> Option<u64> {
    Some(match lanes {
        0_u64 => (single_act_base).checked_add((shared_io).checked_add(step_act)?)?,
        __rb_n0 @ 1_u64..=u64::MAX => { let lp = __rb_n0 - 1_u64; ((single_act_base).checked_add(sp_one)?).checked_add((((shared_io).checked_add(((1_u64).checked_add(lp)?).checked_mul(per_lane_io)?)?).checked_add(step_act)?).checked_add((sp_one).checked_mul(lp)?)?)? },
    })
}

/// Whether a queued request must run exclusively (take the card alone in lane mode).
/// The first argument (`has_images`) means the request's images require exclusive admission
/// (today: images present); the second (`has_audio`) means its audio requires exclusive admission
/// (today: audio present).
#[inline]
pub fn g4l_job_exclusive(has_images: bool, has_audio: bool) -> bool {
    ((has_images) || (has_audio))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G4LaneDrafter {
    G4LdNone,
    G4LdAssist,
    G4LdDFlash,
    G4LdOther,
}

/// Whether a Gemma 4 load may serve more than one lane concurrently (`--parallel > 1`).
/// Calibration loads with shared engine-wide accumulators and unsupported drafters run single-stream;
/// plain K=0, Assistant, and DFlash admit concurrent lanes.
#[inline]
pub fn g4l_lanes_allowed(shared_calib_state: bool, drafter: G4LaneDrafter) -> bool {
    match (shared_calib_state, drafter) {
        (true, _) => false,
        (false, G4LaneDrafter::G4LdOther) => false,
        (false, G4LaneDrafter::G4LdNone) => true,
        (false, G4LaneDrafter::G4LdAssist) => true,
        (false, G4LaneDrafter::G4LdDFlash) => true,
    }
}

/// Whether a batched speculative verify-and-draft step starting at `cursor` (`verify_rows` target
/// rows, followed by positive-width drafter passes at `cursor_out <= cursor + verify_rows`) fits
/// inside `max_ctx` and `draft_rope_len`:
/// - `verify_rows > 0`,
/// - target verification stays within `max_ctx` (`cursor <= max_ctx` and `verify_rows <= max_ctx - cursor`),
/// - draft passes stay strictly below `draft_rope_len` (`cursor <= draft_rope_len` and `verify_rows < draft_rope_len - cursor`).
#[inline]
pub fn g4l_spec_step_fits(cursor: u64, verify_rows: u64, max_ctx: u64, draft_rope_len: u64) -> bool {
    {
        let ctx_ok = ((((cursor) <= (max_ctx))) && (((verify_rows) <= ((max_ctx).saturating_sub(cursor)))));
        {
        let draft_ok = ((((cursor) <= (draft_rope_len))) && (((verify_rows) < ((draft_rope_len).saturating_sub(cursor)))));
        ((((verify_rows) > (0_u64))) && (((ctx_ok) && (draft_ok))))
    }
    }
}

/// Total lane activation arena bytes: shared batched step I/O and activation scratch
/// plus `sp_copies` copies of per-lane speculative state buffers.
#[inline]
pub fn g4l_lane_act_bytes(io_bytes: u64, step_act_bytes: u64, sp_per_lane_bytes: u64, sp_copies: u64) -> Option<u64> {
    Some(((io_bytes).checked_add(step_act_bytes)?).checked_add((sp_per_lane_bytes).checked_mul(sp_copies)?)?)
}

/// Drafter RoPE table length: DFlash allocates `max_ctx + rope_pad` positions (`rope128_c`/`rope128_s`),
/// whereas Assistant (`G4LdAssist`) and other configurations allocate `max_ctx` rows.
/// Refused (`None` in Rust) on u64 overflow.
#[inline]
pub fn g4l_draft_rope_table_len(drafter: G4LaneDrafter, max_ctx: u64, rope_pad: u64) -> Option<u64> {
    Some(match drafter {
        G4LaneDrafter::G4LdDFlash => (max_ctx).checked_add(rope_pad)?,
        G4LaneDrafter::G4LdAssist => max_ctx,
        G4LaneDrafter::G4LdNone => max_ctx,
        G4LaneDrafter::G4LdOther => max_ctx,
    })
}

/// Drafter RoPE admission bound supplied to `g4l_spec_step_fits`: Assistant caps directly at
/// its unpadded `max_ctx`-row table, whereas DFlash reserves `draft_k` positions inside its padded
/// table (`(max_ctx + rope_pad) - draft_k`) so target verify (`cursor_out < limit`) plus block
/// draft never overrun `rope128_c`/`rope128_s`.
/// Refused (`None` in Rust) on u64 overflow of `g4l_draft_rope_table_len`.
#[inline]
pub fn g4l_draft_rope_limit(drafter: G4LaneDrafter, max_ctx: u64, rope_pad: u64, draft_k: u64) -> Option<u64> {
    Some(match drafter {
        G4LaneDrafter::G4LdDFlash => (g4l_draft_rope_table_len(G4LaneDrafter::G4LdDFlash, max_ctx, rope_pad)?).saturating_sub(draft_k),
        G4LaneDrafter::G4LdAssist => g4l_draft_rope_table_len(G4LaneDrafter::G4LdAssist, max_ctx, rope_pad)?,
        G4LaneDrafter::G4LdNone => g4l_draft_rope_table_len(G4LaneDrafter::G4LdNone, max_ctx, rope_pad)?,
        G4LaneDrafter::G4LdOther => g4l_draft_rope_table_len(G4LaneDrafter::G4LdOther, max_ctx, rope_pad)?,
    })
}

//! Safe Rust Shell wrappers around the verified Qwen4-MoE, general MoE shared-expert,
//! host-backed N-gram PLE, Qwen Sparse Attention (QSA), and DFlash2 bounds (`verified/qwen4.bend`).

use crate::verified::{
    q4_active_ctx_rows, q4_attn_group, q4_df_nofix_extra_bytes, q4_dflash2_heads_valid,
    q4_dflash2_proj_dim,
    q4_dflash2_tap_in_bounds, q4_drain_poison_next, q4_gate_slot_rows, q4_hc_dims_valid,
    q4_hc_fold_exact, q4_hc_stream_dim, q4_lane_fixed_io_bytes, q4_lane_kv_arena,
    q4_lane_parity_step, q4_lane_per_lane_bytes, q4_lane_plan_fits, q4_lane_plan_shortfall,
    q4_launch_plan_fits,
    q4_lane_plan_total, q4_lane_shared_bytes, q4_lane_spec_io_bytes, q4_lane_state_arena,
    q4_lanes_policy_ok, q4_moe_device_inter, q4_moe_shared_valid, q4_moe_wide_inter,
    q4_mtp_draft_vocab_ok, q4_mtp_drafts_fit, q4_mtp_gate_width, q4_mtp_layers_ok,
    q4_mtp_slack_rows, q4_pin_k_admitted, q4_ple_advance, q4_ple_batch_bytes, q4_ple_bounds_ok,
    q4_ple_conv_state_len, q4_ple_dims_valid, q4_ple_in_shard, q4_ple_layer_id_valid,
    q4_ple_layer_idx, q4_ple_prefix_add, q4_ple_shard_of, q4_ple_slot_off,
    q4_ple_stage_fits, q4_ple_stage_next_off, q4_qsa_complete_groups, q4_qsa_dense_limit,
    q4_qsa_dims_valid, q4_qsa_gather_plan_row_bytes, q4_qsa_gather_row_bytes, q4_qsa_gather_slots,
    q4_qsa_gather_span, q4_qsa_qb_row, q4_qsa_qb_rows,
    q4_qsa_qb_view_inner, q4_qsa_qb_view_outer, q4_qsa_span_cols, q4_qsa_coff_fits,
    q4_qsa_proj_dim, q4_qsa_sub_coff, q4_qsa_tail_len, q4_qsa_use_sparse, q4_queue_ahead_ok,
    q4_tile_take, q4_vision_rope_hi,
    LaneDrafter, List as VerifiedList,
};

/// Validated hyper-connection stream width (`hc_count * hidden`).
pub fn validate_q4_hc(hc_count: u64, hc_lowrank: u64, hidden: u64) -> Result<u64, String> {
    if !q4_hc_dims_valid(hc_count, hc_lowrank, hidden) {
        return Err(format!(
            "invalid Qwen4 hyper-connection dims: hc_count={hc_count}, hc_lowrank={hc_lowrank}, hidden={hidden}"
        ));
    }
    if !q4_hc_fold_exact(hc_count) {
        return Err(format!(
            "unsupported Qwen4 hc_count={hc_count}: the packer folds 1/hc_count into BF16 weights, which is exact only for a power of two (at most 64)"
        ));
    }
    q4_hc_stream_dim(hc_count, hidden)
        .ok_or_else(|| format!("Qwen4 hyper-connection stream width overflow: {hc_count} * {hidden}"))
}

/// Validates Qwen4 PLE n-gram & dilated-conv geometry and returns the rolling conv state length.
pub fn validate_q4_ple(
    ple_embed_dim: u64,
    ngram_size: u64,
    heads_per_ngram: u64,
    conv_k: u64,
) -> Result<u64, String> {
    let ok = q4_ple_dims_valid(ple_embed_dim, ngram_size, heads_per_ngram, conv_k).unwrap_or(false);
    if !ok {
        return Err(format!(
            "invalid Qwen4 PLE dims: ple_embed_dim={ple_embed_dim}, ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, conv_k={conv_k}"
        ));
    }
    q4_ple_conv_state_len(conv_k, ngram_size).ok_or_else(|| {
        format!("Qwen4 PLE conv state length overflow: ({conv_k}-1) * {ngram_size}")
    })
}

/// Verified shard index and within-shard row offset for a flat n-gram row index.
pub fn resolve_q4_ple_shard(row: u64, split_parts: u64, shard_rows: u64) -> Result<(u64, u64), String> {
    if !q4_ple_bounds_ok(row, split_parts, shard_rows) {
        return Err(format!(
            "PLE n-gram row {row} out of shard bounds (split_parts={split_parts}, shard_rows={shard_rows})"
        ));
    }
    Ok((q4_ple_shard_of(row, shard_rows), q4_ple_in_shard(row, shard_rows)))
}

/// Validated 1-based PLE layer ID converted to a 0-based decoder layer index (`< n_layers`).
pub fn validate_q4_ple_layer_id(ple_id: u64, n_layers: u64) -> Result<usize, String> {
    if !q4_ple_layer_id_valid(ple_id, n_layers) {
        return Err(format!(
            "invalid Qwen4 ple_layer_id={ple_id} for model with {n_layers} layers (must be in 1..={n_layers})"
        ));
    }
    Ok(q4_ple_layer_idx(ple_id) as usize)
}

/// Verified QSA gather buffer slot count (`align_up(4 * nblk + 4, 128)`).
pub fn qsa_gather_slots_checked(nblk: u64) -> Option<u64> {
    q4_qsa_gather_slots(nblk)
}

/// Verified conservative per-row byte footprint of one gathered-QSA sub-tile: the twelve kernel
/// intermediates reused per sub-tile (`None` on `u64` overflow).
#[allow(clippy::too_many_arguments)]
pub fn qsa_gather_row_bytes_checked(
    dh: u64,
    g_slots: u64,
    gq: u64,
    nkv: u64,
    nb: u64,
    inh: u64,
    nw: u64,
    nbw: u64,
) -> Option<u64> {
    q4_qsa_gather_row_bytes(dh, g_slots, gq, nkv, nb, inh, nw, nbw)
}

/// Row count per serialized gathered-QSA sub-tile for an outer tile of `t` rows whose
/// intermediates take `row_bytes` bytes per row inside a `ws_budget`-byte workspace budget:
/// `min(t, cap)`, where `cap` is the largest tile-ladder width (`verified::q4_tile_take`) that
/// fits the budget (at least one row). It equals `verified::q4_qsa_gather_subtile` for every
/// ladder width `t` and never exceeds it, and unlike that function it is monotone in `t` (and
/// antitone in `row_bytes`): with `fit = 300` rows, `t = 300` takes 256-row sub-tiles like
/// `t = 2048`, not one 300-row sub-tile that the planned graph's workspace never held. So a
/// graph of at most the planned width and at least the planned row bytes never takes wider
/// sub-tiles than the planned graph, whatever its width.
// TODO(rusty-bends-overhaul): qsa_gather_subtile(t, rb, b) <= qsa_gather_subtile(t', rb', b)
// whenever t <= t' and rb >= rb'; qsa_gather_subtile(t, rb, b) * rb <= b when it is above 1 row.
pub fn qsa_gather_subtile(t: u64, row_bytes: u64, ws_budget: u64) -> u64 {
    if t == 0 || row_bytes == 0 {
        return t;
    }
    let fit = ws_budget / row_bytes;
    if fit == 0 {
        return 1;
    }
    t.min(q4_tile_take(fit, fit))
}

/// Verified per-row bytes a gathered-QSA graph sizes its sub-tiles from: its own `row_bytes`,
/// raised to `plan_row_bytes` of the graph the sealed shared workspace was planned with, so a
/// narrower active-context bucket never takes wider sub-tiles than the planned graph.
pub fn qsa_gather_plan_row_bytes(row_bytes: u64, plan_row_bytes: u64) -> u64 {
    q4_qsa_gather_plan_row_bytes(row_bytes, plan_row_bytes)
}

/// Verified rows of the gathered-QSA sub-tile starting at row `off` of a `t`-row tile cut into
/// sub-tiles of at most `sub` rows (spans start at 0 and partition `[0, t)`).
pub fn qsa_gather_span(t: u64, sub: u64, off: u64) -> u64 {
    q4_qsa_gather_span(t, sub, off)
}

/// Verified dim-1 row of query head `h`, tile row `off + r`, in a head-outer QSA query block
/// (`qb {dh, gq*t, nkv}`, row `h*t + r`) of `t` rows per head. A gathered-QSA sub-tile span of
/// `w` rows at `off` holds parent row `qsa_qb_row(t, off, h, r)` at its own row
/// `qsa_qb_row(w, 0, h, r)`.
pub fn qsa_qb_row(t: u64, off: u64, h: u64, r: u64) -> u64 {
    q4_qsa_qb_row(t, off, h, r)
}

/// Verified dim-1 rows of a head-outer QSA query block of `gq` heads by `t` rows per head.
pub fn qsa_qb_rows(gq: u64, t: u64) -> u64 {
    q4_qsa_qb_rows(gq, t)
}

/// Verified extents `(inner, outer)` of the 4-D view `{dh, inner, outer, nkv}` of a head-outer
/// QSA query block of `gq` heads by `t` rows per head: `inner` holds the tile rows (the axis a
/// sub-tile split cuts, axis 1) and `outer` the query heads.
pub fn qsa_qb_view(gq: u64, t: u64) -> (u64, u64) {
    (q4_qsa_qb_view_inner(gq, t), q4_qsa_qb_view_outer(gq, t))
}

/// Verified dim-1 columns of `w` rows of a row-outer tensor with `n` columns per row (`qi`:
/// `n` = indexer heads; `qg`: `n` = 1). The span starting at row `off` starts at column
/// `qsa_span_cols(n, off)`, so consecutive spans tile the tensor without gap or overlap.
pub fn qsa_span_cols(n: u64, w: u64) -> u64 {
    q4_qsa_span_cols(n, w)
}

/// Verified encoded cursor offset of the gathered-QSA sub-tile span starting `off` rows into a
/// pass whose encoded offset is `enc` (`verified::q4_qsa_sub_coff`: every sub-tile row keeps its
/// pass position), or `None` when it would pass `lim`, the encoded top of the kernel's range
/// (`verified::q4_qsa_coff_fits`). The caller owns the encoding (an `i32` biased by `2^31`).
pub fn qsa_sub_coff(enc: u64, off: u64, lim: u64) -> Option<u64> {
    q4_qsa_coff_fits(enc, off, lim).then(|| q4_qsa_sub_coff(enc, off))
}

/// Validates Qwen Sparse Attention (QSA) indexer dimensions.
pub fn validate_q4_qsa(
    n_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary_dim: u64,
    budget: u64,
    compress_ratio: u64,
) -> Result<(), String> {
    if !q4_qsa_dims_valid(n_heads, kv_heads, head_dim, rotary_dim, budget, compress_ratio) {
        return Err(format!(
            "invalid Qwen4 QSA dims: n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}, budget={budget}, compress_ratio={compress_ratio}"
        ));
    }
    // The kernels take the budget's block count and its dense limit (below budget +
    // compress_ratio) as 32-bit parameters: a larger budget would wrap there.
    if budget.checked_add(compress_ratio).is_none_or(|v| v > u64::from(u32::MAX)) {
        return Err(format!(
            "invalid Qwen4 QSA dims: budget={budget} with compress_ratio={compress_ratio} does not fit the kernels' 32-bit parameters"
        ));
    }
    Ok(())
}

/// Verified QSA compression partition: `(complete_groups, tail_len)`.
pub fn qsa_partition(valid_tokens: u64, compress_ratio: u64) -> (u64, u64) {
    (
        q4_qsa_complete_groups(valid_tokens, compress_ratio),
        q4_qsa_tail_len(valid_tokens, compress_ratio),
    )
}

/// The most positions a query row may see and still run dense in the masked prefill softmax
/// (its `qfull`): the rows for which the block selection writes no mask, those whose complete
/// blocks all fit the budget's.
pub fn qsa_dense_limit(budget: u64, compress_ratio: u64) -> u64 {
    q4_qsa_dense_limit(budget, compress_ratio)
}

/// Returns `true` iff the visible causal prefix exceeds the QSA token budget and requires sparse pruning.
pub fn qsa_use_sparse(valid_tokens: u64, budget: u64) -> bool {
    q4_qsa_use_sparse(valid_tokens, budget)
}

/// Validates independent MoE shared-expert intermediate width (`0` = no shared expert, else multiple of 128).
pub fn validate_moe_shared(shared_inter: u64) -> Result<(), String> {
    if !q4_moe_shared_valid(shared_inter) {
        return Err(format!(
            "invalid MoE shared_expert_intermediate_size={shared_inter} (must be 0 or a multiple of 128)"
        ));
    }
    Ok(())
}

/// Verified wide MoE MLP channel count (`n_experts * moe_inter + shared_inter`).
pub fn moe_wide_inter_checked(n_experts: u64, moe_inter: u64, shared_inter: u64) -> Option<u64> {
    q4_moe_wide_inter(n_experts, moe_inter, shared_inter)
}

/// Verified device dense-GEMM MLP channel count (`shared_inter` when routed, else wide).
pub fn moe_device_inter_checked(
    routed: bool,
    n_experts: u64,
    moe_inter: u64,
    shared_inter: u64,
) -> Option<u64> {
    q4_moe_device_inter(routed, n_experts, moe_inter, shared_inter)
}

/// Validates DFlash2 drafter attention head geometry (`16Q/2KV/128D`, `32Q/8KV/128D`, etc.).
pub fn validate_dflash2_heads(n_heads: u64, n_kv_heads: u64, head_dim: u64) -> Result<(), String> {
    if !q4_dflash2_heads_valid(n_heads, n_kv_heads, head_dim) {
        return Err(format!(
            "unsupported DFlash2 head geometry: n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
        ));
    }
    Ok(())
}

/// Verified width of a DFlash2 drafter projection over `heads` heads of `head_dim` channels
/// (`None` on overflow).
pub fn dflash2_proj_dim(heads: u64, head_dim: u64) -> Option<u64> {
    q4_dflash2_proj_dim(heads, head_dim)
}

/// Verified count of query heads sharing one KV head (the trunk, the MTP head and the DFlash2
/// drafter).
pub fn attn_group(n_heads: u64, n_kv_heads: u64) -> u64 {
    q4_attn_group(n_heads, n_kv_heads)
}

/// Verified width of the QSA indexer's joint query/key projection (`None` on overflow).
pub fn qsa_proj_dim(n_heads: u64, kv_heads: u64, head_dim: u64) -> Option<u64> {
    q4_qsa_proj_dim(n_heads, kv_heads, head_dim)
}

/// Validates every DFlash2 target layer tap index is strictly below `n_layers`.
pub fn validate_dflash2_taps(taps: &[u64], n_layers: u64) -> Result<(), String> {
    if taps.is_empty() {
        return Err("DFlash2 target_layer_ids must not be empty".to_owned());
    }
    for &id in taps {
        if !q4_dflash2_tap_in_bounds(id, n_layers) {
            return Err(format!(
                "DFlash2 target_layer_id {id} out of range for target with {n_layers} layers"
            ));
        }
    }
    Ok(())
}

/// Validates a Qwen4 checkpoint's MTP layer count against the engine's supported cap.
pub fn validate_q4_mtp_layers(mtp_layers: u64, max_layers: u64) -> Result<(), String> {
    if !q4_mtp_layers_ok(mtp_layers, max_layers) {
        return Err(format!(
            "Qwen4Engine --spec mtp: checkpoint has {mtp_layers} MTP layer(s); supported range is 1..={max_layers}"
        ));
    }
    Ok(())
}

/// Validates an MTP draft chain length `kd` against the engine cap and fresh-window capacity.
pub fn validate_q4_mtp_drafts(kd: u64, max_drafts: u64, fresh_slots: u64) -> Result<(), String> {
    if !q4_mtp_drafts_fit(kd, max_drafts, fresh_slots) {
        return Err(format!(
            "Qwen4Engine --spec mtp: draft count {kd} does not fit engine cap {max_drafts} and fresh window {fresh_slots}"
        ));
    }
    Ok(())
}

/// Verified position slack rows past `max_ctx` needed by an MTP step of at most `k_max` drafts.
pub fn q4_mtp_slack_rows_checked(k_max: u64) -> Option<u64> {
    q4_mtp_slack_rows(k_max)
}

/// Validates an MTP draft-vocabulary size (`0` = full `lm_head`, or a 128-aligned subset <= `vocab`).
pub fn validate_q4_mtp_draft_vocab(nvd: u64, vocab: u64) -> Result<(), String> {
    if !q4_mtp_draft_vocab_ok(nvd, vocab) {
        return Err(format!(
            "--draft-vocab {nvd}: must be 0 or a multiple of 128 at most the vocabulary ({vocab})"
        ));
    }
    Ok(())
}

/// Verified verify-width selection for the opt-in MTP gate on Qwen4-MoE DFlash2.
pub fn q4_mtp_gate_width_checked(agree: bool, narrow_k: u64, wide_k: u64) -> u64 {
    q4_mtp_gate_width(agree, narrow_k, wide_k)
}

/// Exclusive upper row of the slot-indexed RoPE tables (`rope_c` / `rope_s`) rewritten for a Qwen4
/// vision request (`verified::q4_vision_rope_hi`: covers `prompt_len + max_new + margin`, capped
/// at `lmax`, refusing `u64` overflow).
pub fn q4_vision_rope_hi_checked(
    prompt_len: u64,
    max_new: u64,
    margin: u64,
    lmax: u64,
) -> Option<u64> {
    q4_vision_rope_hi(prompt_len, max_new, margin, lmax)
}

/// Verified Qwen4-MoE lane admission from the classified drafter (`verified/qwen4_lanes.bend`:
/// `q4_lanes_policy_ok`): `q4_lanes_ok` over the drafter's capabilities, where only drafters
/// with batched Qwen4 steps (`LdBatched`) may run lanes.
pub fn lanes_policy_ok(
    lanes_asked: bool,
    cached: bool,
    cache_batches: bool,
    drafter: LaneDrafter,
    shared_calib_state: bool,
) -> bool {
    q4_lanes_policy_ok(lanes_asked, cached, cache_batches, drafter, shared_calib_state)
}

/// Verified check for whether queue-ahead pipelining without reading `a_out`, `next_ids`, or
/// live MTP gate decisions is permitted (`verified/qwen4_lanes.bend`: `q4_queue_ahead_ok`).
pub fn queue_ahead_ok(has_ple: bool, has_live_gate: bool) -> bool {
    q4_queue_ahead_ok(has_ple, has_live_gate)
}

/// Byte size of a concatenated BF16 `ple_emb` batch tensor (`verified/qwen4_lanes.bend`:
/// `q4_ple_batch_bytes`), returning `None` on `u64` overflow.
pub fn ple_batch_bytes(rows: u64, ple_dim: u64) -> Option<u64> {
    q4_ple_batch_bytes(rows, ple_dim)
}

/// Byte offset of a slot slice after `prefix_rows` in a packed BF16 `ple_emb` buffer
/// (`verified/qwen4_lanes.bend`: `q4_ple_slot_off`), returning `None` on `u64` overflow.
pub fn ple_slot_off(prefix_rows: u64, ple_dim: u64) -> Option<u64> {
    q4_ple_slot_off(prefix_rows, ple_dim)
}

/// Clamped token count to advance host `PleContext` after observing `a_out` across `slot_rows`
/// (`verified/qwen4_lanes.bend`: `q4_ple_advance`), returning `None` on `u64` overflow.
pub fn ple_advance(a_out: u64, slot_rows: u64) -> Option<u64> {
    q4_ple_advance(a_out, slot_rows)
}

fn to_verified_nat_list(vals: &[u64]) -> VerifiedList<u64> {
    let mut out = VerifiedList::Nil;
    for &v in vals.iter().rev() {
        out = VerifiedList::Con(v, Box::new(out));
    }
    out
}

/// Verify row count `T` for a Qwen4 slot under MTP-gate width control, bounded by
/// `planned` compiled widths, `max_slots`, and remaining context `lmax - cursor`
/// (`verified/qwen4_lanes.bend`: `q4_gate_slot_rows`).
pub fn gate_slot_rows(
    agree: bool,
    narrow_k: u64,
    wide_k: u64,
    planned: &[u64],
    max_slots: u64,
    cursor: u64,
    lmax: u64,
) -> u64 {
    q4_gate_slot_rows(
        agree,
        narrow_k,
        wide_k,
        to_verified_nat_list(planned),
        max_slots,
        cursor,
        lmax,
    )
}

/// Whether `pin_k` matches at least one compiled speculative width `w = 1 + pin_k` in
/// `batch_widths` (`verified/qwen4_lanes.bend`: `q4_pin_k_admitted`).
pub fn pin_k_admitted(pin_k: u64, batch_widths: &[u64]) -> bool {
    q4_pin_k_admitted(pin_k, to_verified_nat_list(batch_widths))
}

/// Recurrent-state buffer parity (`0` or `1`) after a step: flips iff `participated`
/// (`verified/qwen4_lanes.bend`: `q4_lane_parity_step`).
pub fn lane_parity_step(participated: bool, parity: u64) -> u64 {
    q4_lane_parity_step(participated, parity)
}

/// Per-lane HBM bytes (`kv + state + drafter_kv`), returning `None` on `u64` overflow
/// (`verified/qwen4_lanes.bend`: `q4_lane_per_lane_bytes`).
pub fn lane_per_lane_bytes(
    kv_bytes: u64,
    state_bytes: u64,
    drafter_kv_bytes: u64,
) -> Option<u64> {
    q4_lane_per_lane_bytes(kv_bytes, state_bytes, drafter_kv_bytes)
}

/// Verified Qwen4 KV arena bytes (`n_lanes * (target_kv + drafter_kv) + df_nofix_extra`),
/// returning `None` on `u64` overflow (`verified/qwen4_lanes.bend`: `q4_lane_kv_arena`).
pub fn lane_kv_arena(
    n_lanes: u64,
    target_kv: u64,
    drafter_kv: u64,
    df_nofix_extra: u64,
) -> Option<u64> {
    q4_lane_kv_arena(n_lanes, target_kv, drafter_kv, df_nofix_extra)
}

/// Verified Qwen4 recurrent-state checkpoint arena bytes (`n_lanes * per_lane_state`), returning
/// `None` on `u64` overflow (`verified/qwen4_lanes.bend`: `q4_lane_state_arena`).
pub fn lane_state_arena(n_lanes: u64, per_lane_state: u64) -> Option<u64> {
    q4_lane_state_arena(n_lanes, per_lane_state)
}

/// Verified Qwen4 shared HBM bytes (`weights + scratch + df_nofix_extra + other`), returning
/// `None` on `u64` overflow (`verified/qwen4_lanes.bend`: `q4_lane_shared_bytes`).
pub fn lane_shared_bytes(
    weights: u64,
    scratch: u64,
    df_nofix_extra: u64,
    other: u64,
) -> Option<u64> {
    q4_lane_shared_bytes(weights, scratch, df_nofix_extra, other)
}

/// Total HBM bytes across `n_lanes` lanes and `shared_bytes`, returning `None` on `u64` overflow
/// (`verified/qwen4_lanes.bend`: `q4_lane_plan_total`).
pub fn lane_plan_total(n_lanes: u64, per_lane_bytes: u64, shared_bytes: u64) -> Option<u64> {
    q4_lane_plan_total(n_lanes, per_lane_bytes, shared_bytes)
}

/// Whether the planned `n_lanes` HBM footprint fits within `usable`
/// (`verified/qwen4_lanes.bend`: `q4_lane_plan_fits`).
pub fn lane_plan_fits(n_lanes: u64, per_lane_bytes: u64, shared_bytes: u64, usable: u64) -> bool {
    q4_lane_plan_fits(n_lanes, per_lane_bytes, shared_bytes, usable)
}

/// Whether a server may start with this model: the smallest plan a load can come to fits
/// `card_usable`, the most a load can ever be given (`verified/qwen4_lanes.bend`:
/// `q4_launch_plan_fits`).
pub fn launch_plan_fits(
    n_lanes: u64,
    per_lane_bytes: u64,
    shared_min_bytes: u64,
    card_usable: u64,
) -> bool {
    q4_launch_plan_fits(n_lanes, per_lane_bytes, shared_min_bytes, card_usable)
}

/// HBM deficit in bytes (`0` when fitting), returning `None` on `u64` overflow
/// (`verified/qwen4_lanes.bend`: `q4_lane_plan_shortfall`).
pub fn lane_plan_shortfall(
    n_lanes: u64,
    per_lane_bytes: u64,
    shared_bytes: u64,
    usable: u64,
) -> Option<u64> {
    q4_lane_plan_shortfall(n_lanes, per_lane_bytes, shared_bytes, usable)
}

/// Verified extra `df_nofix` KV-arena bytes across extra lanes `1..n_lanes`, returning `None` on
/// `u64` overflow (`verified/qwen4_lanes.bend`: `q4_df_nofix_extra_bytes`).
pub fn df_nofix_extra_bytes(has_df2: bool, n_lanes: u64, unit: u64) -> Option<u64> {
    q4_df_nofix_extra_bytes(has_df2, n_lanes, unit)
}

/// Sticky stream drain poison transition (`verified/qwen4_lanes.bend`: `q4_drain_poison_next`).
pub fn drain_poison_next(poisoned: bool, drain_ok: bool) -> bool {
    q4_drain_poison_next(poisoned, drain_ok)
}

/// Verified shared fixed batched IO bytes across `n_lanes` (`verified/qwen4_lanes.bend`:
/// `q4_lane_fixed_io_bytes`), returning `None` on `u64` overflow.
pub fn lane_fixed_io_bytes(
    n_lanes: u64,
    shared_bytes: u64,
    per_lane_bytes: u64,
) -> Option<u64> {
    q4_lane_fixed_io_bytes(n_lanes, shared_bytes, per_lane_bytes)
}

/// Verified total speculative step IO bytes across `n_lanes` (`verified/qwen4_lanes.bend`:
/// `q4_lane_spec_io_bytes`), returning `None` on `u64` overflow.
pub fn lane_spec_io_bytes(
    n_lanes: u64,
    has_draft: bool,
    per_lane_bytes: u64,
) -> Option<u64> {
    q4_lane_spec_io_bytes(n_lanes, has_draft, per_lane_bytes)
}

/// Verified PLE prefix row accumulation (`prefix + rows`), returning `None` on `u64` overflow
/// (`verified/qwen4_lanes.bend`: `q4_ple_prefix_add`).
pub fn ple_prefix_add(prefix: u64, rows: u64) -> Option<u64> {
    q4_ple_prefix_add(prefix, rows)
}

/// Verified aligned staging offset after a `total_bytes` transfer at `off`, returning `None` on
/// `u64` overflow (`verified/qwen4_lanes.bend`: `q4_ple_stage_next_off`).
pub fn ple_stage_next_off(off: u64, total_bytes: u64, align: u64) -> Option<u64> {
    q4_ple_stage_next_off(off, total_bytes, align)
}

/// Whether advancing the pinned PLE staging cursor past `[off, off + total_bytes)` with
/// alignment `align` fits inside buffer capacity `cap` (`verified/qwen4_lanes.bend`:
/// `q4_ple_stage_fits`). Returns `false` on `u64` overflow.
pub fn ple_stage_fits(off: u64, total_bytes: u64, align: u64, cap: u64) -> bool {
    q4_ple_stage_fits(off, total_bytes, align, cap).unwrap_or(false)
}

/// Verified active context row extent exposed to QSA step/prefill recipes
/// (`verified/qwen4_lanes.bend`: `q4_active_ctx_rows`): `max(1, min(nch * chunk, lmax))`
/// computed without `nch * chunk` overflow.
pub fn active_ctx_rows(nch: u64, chunk: u64, lmax: u64) -> u64 {
    q4_active_ctx_rows(nch, chunk, lmax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_gather_subtile_is_monotone_and_matches_the_verified_cap_at_ladder_widths() {
        const LADDER: [u64; 11] = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
        let budget = 3 << 29;
        // The case from the review: a 300-row fit. The verified function gives a 300-row
        // tile one 300-row sub-tile but the planned 2048-row tile 256-row sub-tiles.
        let rb300 = budget / 300;
        assert_eq!(crate::verified::q4_qsa_gather_subtile(300, rb300, budget), 300);
        assert_eq!(crate::verified::q4_qsa_gather_subtile(2048, rb300, budget), 256);
        assert_eq!(qsa_gather_subtile(300, rb300, budget), 256);
        assert_eq!(qsa_gather_subtile(2048, rb300, budget), 256);
        for fit in (0..=2100u64).chain([4095, 4096, 1 << 20]) {
            let rb = if fit == 0 { budget + 1 } else { budget / fit };
            let mut prev = 0;
            for t in 0..=2048u64 {
                let sub = qsa_gather_subtile(t, rb, budget);
                assert!(sub >= prev, "fit {fit}: sub({t}) = {sub} < {prev}");
                assert!(sub <= t);
                assert!(sub <= 1 || sub * rb <= budget, "fit {fit}, t {t}: {sub} rows overflow");
                assert!(sub <= crate::verified::q4_qsa_gather_subtile(t, rb, budget));
                prev = sub;
            }
            for t in LADDER {
                assert_eq!(
                    qsa_gather_subtile(t, rb, budget),
                    crate::verified::q4_qsa_gather_subtile(t, rb, budget),
                    "fit {fit}, ladder t {t}"
                );
            }
        }
        // Wider row bytes never take wider sub-tiles.
        for t in [3u64, 300, 2048] {
            let mut prev = u64::MAX;
            for rb in (1..=40).map(|k| k * (budget / 2048)) {
                let sub = qsa_gather_subtile(t, rb, budget);
                assert!(sub <= prev);
                prev = sub;
            }
        }
        assert_eq!(qsa_gather_subtile(0, 7, budget), 0);
        assert_eq!(qsa_gather_subtile(5, 0, budget), 5);
    }

    #[test]
    fn q4_active_ctx_rows_bounds_and_overflow_safety() {
        assert_eq!(active_ctx_rows(0, 0, 0), 1);
        assert_eq!(active_ctx_rows(4, 0, 4096), 1);
        assert_eq!(active_ctx_rows(0, 4096, 32_768), 1);
        assert_eq!(active_ctx_rows(0, 4096, 0), 1);
        assert_eq!(active_ctx_rows(2, 4096, 32_768), 8192);
        assert_eq!(active_ctx_rows(8, 4096, 32_768), 32_768);
        assert_eq!(active_ctx_rows(12, 4096, 32_768), 32_768);
        assert_eq!(active_ctx_rows(u64::MAX, 4096, 32_768), 32_768);
        assert_eq!(active_ctx_rows(u64::MAX, 4096, 0), 1);
    }

    #[test]
    fn qsa_budget_past_the_kernels_32_bit_parameters_is_refused() {
        assert!(validate_q4_qsa(4, 1, 128, 64, 2048, 4).is_ok());
        let top = u64::from(u32::MAX);
        // the largest budget in blocks of 4 whose dense limit still fits
        assert!(validate_q4_qsa(4, 1, 128, 64, top - 7, 4).is_ok());
        assert!(qsa_dense_limit(top - 7, 4) <= top);
        for budget in [top - 3, top + 1, 1 << 40, u64::MAX - 3] {
            let e = validate_q4_qsa(4, 1, 128, 64, budget, 4).unwrap_err();
            assert!(e.contains("32-bit"), "{e}");
        }
    }

    #[test]
    fn qsa_dense_limit_is_the_selection_kernels_rule() {
        // today's model: a budget of 2048 positions in blocks of 4
        assert_eq!(qsa_dense_limit(2048, 4), 2051);
        // `gaudium_qsa_select` writes no mask for a row that sees `n` positions iff its complete
        // blocks fit the budget's (`nb <= nblk`); the softmax reads a mask iff `n > qfull`
        for (budget, ratio) in [(2048u64, 4u64), (2048, 1), (8, 4), (4, 4), (12, 3), (4096, 8)] {
            let nblk = qsa_partition(budget, ratio).0;
            let limit = qsa_dense_limit(budget, ratio);
            assert!(limit >= budget);
            for n in 0..=budget + 4 * ratio {
                let no_mask_written = qsa_partition(n, ratio).0 <= nblk;
                assert_eq!(n <= limit, no_mask_written, "budget {budget} ratio {ratio} n {n}");
            }
        }
    }

    #[test]
    fn q4_drain_poison_and_io_layout_basics() {
        assert!(!drain_poison_next(false, true));
        assert!(drain_poison_next(false, false));
        assert!(drain_poison_next(true, true));
        assert!(drain_poison_next(true, false));

        assert_eq!(lane_fixed_io_bytes(4, 1280, 768), Some(4352));
        assert_eq!(lane_fixed_io_bytes(4, u64::MAX, 1), None);
        assert_eq!(lane_spec_io_bytes(4, false, 999), Some(0));
        assert_eq!(lane_spec_io_bytes(4, true, 2048), Some(8192));
        assert_eq!(lane_spec_io_bytes(u64::MAX, true, 2), None);
    }

    #[test]
    fn q4_pin_k_admitted_and_ple_stage_fits_boundaries() {
        assert!(!pin_k_admitted(1, &[]));
        assert!(!pin_k_admitted(0, &[2, 8]));
        assert!(pin_k_admitted(1, &[2, 8]));
        assert!(pin_k_admitted(7, &[2, 8]));
        assert!(!pin_k_admitted(3, &[2, 8]));
        assert!(pin_k_admitted(3, &[2, 4, 8]));
        assert!(pin_k_admitted(3, &[4]));
        assert!(!pin_k_admitted(u64::MAX, &[0, 2, 8]));
        assert!(!pin_k_admitted(0, &[0, 2]));
        assert!(pin_k_admitted(0, &[1]));

        // Exact aligned fit is admitted; headroom above aligned boundary is admitted; exceeding by
        // even 1 byte past aligned boundary is refused.
        assert_eq!(ple_stage_next_off(0, 65, 64), Some(128));
        assert!(ple_stage_fits(0, 65, 64, 128));
        assert!(ple_stage_fits(0, 65, 64, 192));
        assert!(!ple_stage_fits(0, 65, 64, 127));
        assert!(!ple_stage_fits(0, 65, 64, 65));
        assert!(ple_stage_fits(128, 64, 64, 192));
        assert!(!ple_stage_fits(u64::MAX - 10, 20, 64, u64::MAX));
    }
}

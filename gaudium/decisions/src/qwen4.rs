//! Qwen4: dimension checks, expert groups, the lookup table, sparse attention and drafter geometry.

use crate::mw_fp8_expert_scale_bytes;

#[inline]
pub fn q4_hc_dims_valid(hc_count: u64, hc_lowrank: u64, hidden: u64) -> bool {
    ((((hc_count) >= (2_u64))) && (((((hc_lowrank) > (0_u64))) && ((((({ let __a = hc_lowrank; let __b = 64_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((hidden) > (0_u64))) && ((({ let __a = hidden; let __b = 256_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))))
}

/// Width of the widened hyper-connection residual stream (hc_count * hidden).
#[inline]
pub fn q4_hc_stream_dim(hc_count: u64, hidden: u64) -> Option<u64> {
    Some((hc_count).checked_mul(hidden)?)
}

/// Bytes of a block of `rows` rows of `width` elements of `elem` bytes each (a prefill tile's
/// residual or PLE staging buffer).
#[inline]
pub fn q4_rows_bytes(width: u64, rows: u64, elem: u64) -> Option<u64> {
    Some(((width).checked_mul(rows)?).checked_mul(elem)?)
}

/// True when the stream average 1 / hc_count can be folded into BF16 weights without rounding:
/// hc_count is a power of two (here: a divisor of 64), so the scale only moves the exponent. A
/// larger count would not be folded: the graph would divide after the projection instead.
#[inline]
pub fn q4_hc_fold_exact(hc_count: u64) -> bool {
    ((((hc_count) > (0_u64))) && ((({ let __a = 64_u64; let __b = hc_count; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// Validates PLE n-gram and dilated-convolution dimensions (overflow-safe total def).
#[inline]
pub fn q4_ple_dims_valid(ple_embed_dim: u64, ngram_size: u64, heads_per_ngram: u64, conv_k: u64) -> Option<bool> {
    Some(((((ngram_size) >= (2_u64))) && (((((heads_per_ngram) >= (1_u64))) && (((((conv_k) >= (1_u64))) && (((((ple_embed_dim) > (0_u64))) && ((({ let __a = ple_embed_dim; let __b = ((ngram_size).saturating_sub(1_u64)).checked_mul(heads_per_ngram)?; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))))))))))
}

/// Overflow-free check that flat n-gram row index falls inside split_parts shards of shard_rows each.
#[inline]
pub fn q4_ple_bounds_ok(row: u64, split_parts: u64, shard_rows: u64) -> bool {
    ((((shard_rows) > (0_u64))) && ((({ let __a = row; let __b = shard_rows; if __b == 0_u64 { 0_u64 } else { __a / __b } }) < (split_parts))))
}

#[inline]
pub fn q4_ple_shard_of(row: u64, shard_rows: u64) -> u64 {
    { let __a = row; let __b = shard_rows; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn q4_ple_in_shard(row: u64, shard_rows: u64) -> u64 {
    { let __a = row; let __b = shard_rows; if __b == 0_u64 { __a } else { __a % __b } }
}

/// Dilated causal conv1d rolling state length: (conv_k - 1) * dilation.
#[inline]
pub fn q4_ple_conv_state_len(conv_k: u64, dilation: u64) -> Option<u64> {
    Some(((conv_k).saturating_sub(1_u64)).checked_mul(dilation)?)
}

/// Valid 1-based PLE layer id (`1 <= ple_id <= n_layers`).
#[inline]
pub fn q4_ple_layer_id_valid(ple_id: u64, n_layers: u64) -> bool {
    ((((0_u64) < (ple_id))) && (((ple_id) <= (n_layers))))
}

/// Converts a valid 1-based PLE layer id to a 0-based decoder layer index.
#[inline]
pub fn q4_ple_layer_idx(ple_id: u64) -> u64 {
    (ple_id).saturating_sub(1_u64)
}

/// Gather buffer slot count for QSA (`align_up(4 * nblk + 4, 128)`), covering nblk 4-token blocks plus up to 3 tail tokens + 1 pad.
#[inline]
pub fn q4_qsa_gather_slots(nblk: u64) -> Option<u64> {
    Some(({ let __a = (((4_u64).checked_mul(nblk)?).checked_add(4_u64)?).checked_add(127_u64)?; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64)?)
}

#[inline]
pub fn q4_qsa_dims_valid(n_heads: u64, kv_heads: u64, head_dim: u64, rotary_dim: u64, budget: u64, compress_ratio: u64) -> bool {
    ((((n_heads) > (0_u64))) && (((((kv_heads) == (1_u64))) && (((((head_dim) > (0_u64))) && (((((rotary_dim) <= (head_dim))) && (((((compress_ratio) > (0_u64))) && (((((budget) > (0_u64))) && ((({ let __a = budget; let __b = compress_ratio; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))))))))
}

#[inline]
pub fn q4_qsa_complete_groups(valid_tokens: u64, compress_ratio: u64) -> u64 {
    { let __a = valid_tokens; let __b = compress_ratio; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
pub fn q4_qsa_tail_len(valid_tokens: u64, compress_ratio: u64) -> u64 {
    { let __a = valid_tokens; let __b = compress_ratio; if __b == 0_u64 { __a } else { __a % __b } }
}

/// Width of the QSA indexer's joint query/key projection (`index_qk_proj`): n_heads query heads
/// and kv_heads key heads of head_dim channels each.
#[inline]
pub fn q4_qsa_proj_dim(n_heads: u64, kv_heads: u64, head_dim: u64) -> Option<u64> {
    Some(((n_heads).checked_add(kv_heads)?).checked_mul(head_dim)?)
}

/// Sparse selection is only active once the visible causal prefix exceeds the token budget.
#[inline]
pub fn q4_qsa_use_sparse(valid_tokens: u64, budget: u64) -> bool {
    ((valid_tokens) > (budget))
}

/// The most positions a query row may see and still be dense for the masked prefill softmax
/// (its `qfull`): the block selection (`gaudium_qsa_select`) writes no mask for a row whose
/// complete blocks all fit the budget's (`q4_qsa_complete_groups` of both), and the softmax
/// must not read a mask for exactly those rows. With a budget of 2048 and blocks of 4 that is
/// 2051 positions, not 2048: the rows that see 2049..2051 positions hold 512 complete blocks.
#[inline]
pub fn q4_qsa_dense_limit(budget: u64, compress_ratio: u64) -> u64 {
    match compress_ratio {
        0_u64 => budget,
        __rb_n0 @ 1_u64..=u64::MAX => { let rp = __rb_n0 - 1_u64; (({ let __a = budget; let __b = (1_u64).checked_add(rp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul((1_u64).checked_add(rp).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add(rp).expect("a number past 64 bits") },
    }
}

/// Shared expert width: 0 (no shared expert, e.g. Qwen3-30B-A3B) or a positive multiple of 128.
#[inline]
pub fn q4_moe_shared_valid(sf: u64) -> bool {
    (({ let __a = sf; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))
}

/// Wide MLP intermediate channels covering all routed experts plus the optional shared expert.
#[inline]
pub fn q4_moe_wide_inter(ne: u64, ef: u64, sf: u64) -> Option<u64> {
    Some(((ne).checked_mul(ef)?).checked_add(sf)?)
}

/// Dense-GEMM MLP width on the device: shared expert only when routed, or full wide MLP when dense-masked.
#[inline]
pub fn q4_moe_device_inter(routed: bool, ne: u64, ef: u64, sf: u64) -> Option<u64> {
    Some(match routed {
        true => sf,
        false => q4_moe_wide_inter(ne, ef, sf)?,
    })
}

#[inline]
pub fn q4_dflash2_heads_valid(nh: u64, nkv: u64, dh: u64) -> bool {
    ((((nh) > (0_u64))) && (((((nkv) > (0_u64))) && ((((({ let __a = nh; let __b = nkv; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((dh) == (128_u64))) && ((({ let __a = nh; let __b = nkv; if __b == 0_u64 { 0_u64 } else { __a / __b } }) <= (16_u64))))))))))
}

#[inline]
pub fn q4_dflash2_tap_in_bounds(tap_id: u64, n_layers: u64) -> bool {
    ((tap_id) < (n_layers))
}

/// Width of a DFlash2 drafter projection over `heads` attention heads of `dh` channels.
#[inline]
pub fn q4_dflash2_proj_dim(heads: u64, dh: u64) -> Option<u64> {
    Some((heads).checked_mul(dh)?)
}

/// Query heads sharing one KV head (nh / nkv): the trunk's and the MTP head's grouped attention,
/// and the DFlash2 drafter's.
#[inline]
pub fn q4_attn_group(nh: u64, nkv: u64) -> u64 {
    { let __a = nh; let __b = nkv; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// One less than the ladder tile for `n` rows: the widest of 64, 32, 16, 8 and 4 rows that is not
/// above `n`, else 1 row. The ladder keeps the set of compiled tile widths small; any width runs.
#[inline]
pub fn q4_ladder_pred(n: u64) -> u64 {
    if ((n) >= (2048_u64)) { 2047_u64 } else { if ((n) >= (1024_u64)) { 1023_u64 } else { if ((n) >= (512_u64)) { 511_u64 } else { if ((n) >= (256_u64)) { 255_u64 } else { if ((n) >= (128_u64)) { 127_u64 } else { if ((n) >= (64_u64)) { 63_u64 } else { if ((n) >= (32_u64)) { 31_u64 } else { if ((n) >= (16_u64)) { 15_u64 } else { if ((n) >= (8_u64)) { 7_u64 } else { if ((n) >= (4_u64)) { 3_u64 } else { 0_u64 } } } } } } } } } }
}

/// Prompt rows the next prefill tile carries: the ladder tile for the rows `left`, at most `cap`
/// (the planned tile). Exact rows, never padded: the recurrent state would take the padding in.
#[inline]
pub fn q4_tile_take(left: u64, cap: u64) -> u64 {
    ((left).min(cap)).min((1_u64).checked_add(q4_ladder_pred((left).min(cap))).expect("a number past 64 bits"))
}

/// Byte offset of the last row of a tile of `rows` rows of `row_bytes` bytes each (the activation
/// buffers are row-major `{width, rows}`).
#[inline]
pub fn q4_last_row_off(rows: u64, row_bytes: u64) -> u64 {
    ((rows).saturating_sub(1_u64)).checked_mul(row_bytes).expect("a number past 64 bits")
}

/// The buffer of a recurrent-state pair a pass binds: side `out` (False: the pass's input, True:
/// its output) at state parity `p` (False: buffer 0 is the input).
#[inline]
pub fn q4_pair_slot(out: bool, p: bool) -> bool {
    ((out) ^ (p))
}

/// The state parity of the pass after a pass at parity `p`.
#[inline]
pub fn q4_next_parity(p: bool) -> bool {
    (!(p))
}

/// Context positions the caches, the RoPE tables and the graphs are planned for: the served
/// context `max_ctx`, plus the rows a speculative step may write past the last admitted position
/// (`step_rows`; 0 without a drafter). Admission stays on `max_ctx`: a step starts at a cursor
/// below it and writes `step_rows` rows from there.
#[inline]
pub fn q4_spec_rows(max_ctx: u64, step_rows: u64) -> u64 {
    (max_ctx).checked_add(step_rows).expect("a number past 64 bits")
}

/// Whether the next speculative step may read state checkpoint `a` (the row the card's verify
/// accepted) of the `slots` checkpoints the step wrote.
#[inline]
pub fn q4_slot_ok(a: u64, slots: u64) -> bool {
    ((a) < (slots))
}

/// Whether a request decodes with the speculative step: the drafter is on for it (`on`), and the
/// request is greedy (the verify keeps the card's argmax), asks for no log-probabilities (the step
/// has no readout of them) and forces no tokens (teacher forcing reads every row of the K = 0 run).
#[inline]
pub fn q4_spec_path(on: bool, greedy: bool, logprobs: bool, forced: bool) -> bool {
    ((((on) && (greedy))) && ((!(((logprobs) || (forced))))))
}

/// Whether the QSA block selection can rank every index block of `positions` planned positions in
/// groups of `ratio` tokens (a partial last block is a block): it ranks at most `max_blocks` blocks,
/// the blocks its tie bitmap has a bit for (a property of the kernel build, passed in by the caller). The
/// product is of the two kernel constants, never of a value a client sets.
#[inline]
pub fn q4_qsa_blocks_fit(positions: u64, ratio: u64, max_blocks: u64) -> bool {
    ((positions) <= ((max_blocks).checked_mul(ratio).expect("a number past 64 bits")))
}

/// Whether a speculative step may verify `k` drafts after its anchor when the drafter drafts blocks
/// of `block` rows: at least one draft, and the anchor and its drafts fit in one block. The step's
/// buffers, its checkpoint slots and the drafter's next block are planned at `block` rows, and the
/// plan's positions leave `block` rows past the context, so a wider step would run past all four.
#[inline]
pub fn q4_spec_width_ok(k: u64, block: u64) -> bool {
    ((((0_u64) < (k))) && (((k) < (block))))
}

/// Whether `gaudium_hc_comb_norm` can fuse a hyper-connection write-back with the next
/// per-stream RMSNorm: `hid` is a positive multiple of 256 (two 128-lane BF16 vector loads per
/// block) with `hid / 256 <= vlm_blocks` (fitting the kernel's static VLM staging), and
/// `1 <= hc <= max_streams` (fitting the injection weight broadcast).
#[inline]
pub fn q4_hc_comb_norm_fits(hid: u64, hc: u64, vlm_blocks: u64, max_streams: u64) -> bool {
    ((((((0_u64) < (hid))) && ((({ let __a = hid; let __b = 256_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && ((((({ let __a = hid; let __b = 256_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }) <= (vlm_blocks))) && (((((1_u64) <= (hc))) && (((hc) <= (max_streams))))))))
}

/// Whether a checkpoint's MTP head layer count is supported by the engine (`1 <= mtp_layers <= max_layers`).
#[inline]
pub fn q4_mtp_layers_ok(mtp_layers: u64, max_layers: u64) -> bool {
    ((((0_u64) < (mtp_layers))) && (((mtp_layers) <= (max_layers))))
}

/// Whether a Qwen4 MTP step may chain `kd` drafts given the engine's cap `max_drafts` and
/// fresh-window capacity `fresh_slots` (`1 <= kd <= max_drafts` and the `kd - 1` recursive drafts fit).
#[inline]
pub fn q4_mtp_drafts_fit(kd: u64, max_drafts: u64, fresh_slots: u64) -> bool {
    ((((((0_u64) < (kd))) && (((kd) <= (max_drafts))))) && ((((kd).saturating_sub(1_u64)) <= (fresh_slots))))
}

/// Context position slack rows past `max_ctx` needed by an MTP step of at most `k_max` drafts:
/// `k_max + 1` verify/catch-up rows plus `k_max - 1` recursive-draft RoPE rows (`2 * k_max`).
#[inline]
pub fn q4_mtp_slack_rows(k_max: u64) -> Option<u64> {
    Some((2_u64).checked_mul(k_max)?)
}

/// Whether `nvd` is a valid MTP draft-vocabulary size (0 = full `lm_head`, or a 128-aligned subset <= `vocab`).
#[inline]
pub fn q4_mtp_draft_vocab_ok(nvd: u64, vocab: u64) -> bool {
    ((((nvd) <= (vocab))) && ((({ let __a = nvd; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// Opt-in MTP verify-width gate for Qwen4-MoE DFlash2: verify wide when MTP's first draft agrees
/// with DFlash2's first draft, narrow when it disagrees.
#[inline]
pub fn q4_mtp_gate_width(agree: bool, narrow_k: u64, wide_k: u64) -> u64 {
    match agree {
        true => wide_k,
        false => narrow_k,
    }
}

/// Exclusive upper row of the slot-indexed RoPE tables (`rope_c` / `rope_s`) rewritten for a Qwen4
/// vision request: covers the prompt, the decode budget, and the speculative lookahead margin,
/// capped at the planned table height `lmax` (which includes speculative slack past `max_ctx`).
#[inline]
pub fn q4_vision_rope_hi(prompt_len: u64, max_new: u64, margin: u64, lmax: u64) -> Option<u64> {
    Some((((prompt_len).checked_add(max_new)?).checked_add(margin)?).min(lmax))
}

/// Requested precision mode for Qwen4-MoE trunk weights (`--precision auto|bf16|fp8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4PrecReq {
    Q4PrecAuto,
    Q4PrecBf16,
    Q4PrecFp8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4Fp8Decision {
    Q4RunBf16,
    Q4RunFp8,
    Q4RefuseCalFp8,
    Q4RefuseNoTable,
}

#[inline]
pub fn q4_is_fp8_run(d: Q4Fp8Decision) -> bool {
    match d {
        Q4Fp8Decision::Q4RunBf16 => false,
        Q4Fp8Decision::Q4RunFp8 => true,
        Q4Fp8Decision::Q4RefuseCalFp8 => false,
        Q4Fp8Decision::Q4RefuseNoTable => false,
    }
}

#[inline]
pub fn q4_is_fp8_refuse(d: Q4Fp8Decision) -> bool {
    match d {
        Q4Fp8Decision::Q4RunBf16 => false,
        Q4Fp8Decision::Q4RunFp8 => false,
        Q4Fp8Decision::Q4RefuseCalFp8 => true,
        Q4Fp8Decision::Q4RefuseNoTable => true,
    }
}

/// Decides Qwen4-MoE trunk weight precision from the user's request (`req`), whether this load is
/// an FP8 calibration pass (`cal`), whether the checkpoint is already FP8 (`ckpt_fp8`), and whether
/// a validated activation-scale table for this model was loaded (`has_table`).
#[inline]
pub fn q4_decide_fp8(req: Q4PrecReq, cal: bool, ckpt_fp8: bool, has_table: bool) -> Q4Fp8Decision {
    match req {
        Q4PrecReq::Q4PrecBf16 => Q4Fp8Decision::Q4RunBf16,
        Q4PrecReq::Q4PrecFp8 => match cal {
        true => Q4Fp8Decision::Q4RefuseCalFp8,
        false => if has_table { Q4Fp8Decision::Q4RunFp8 } else { Q4Fp8Decision::Q4RefuseNoTable },
    },
        Q4PrecReq::Q4PrecAuto => match cal {
        true => Q4Fp8Decision::Q4RunBf16,
        false => match ckpt_fp8 {
        true => if has_table { Q4Fp8Decision::Q4RunFp8 } else { Q4Fp8Decision::Q4RefuseNoTable },
        false => Q4Fp8Decision::Q4RunBf16,
    },
    },
    }
}

/// Routed MoE kernel mode for one Qwen4 MoE sublayer: plain BF16 `moe_bf16`, BF16 `moe_bf16` with
/// `MOE_FLAGS_CALC_AMAX` per-expert intermediate amax measurement (calibration prefill), or native
/// FP8 `moe_hf8` with per-channel FP8 weights and static per-expert intermediate scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4MoeMode {
    Q4MoeBf16,
    Q4MoeBf16Amax,
    Q4MoeHf8Static,
}

#[inline]
pub fn q4_moe_is_hf8(m: Q4MoeMode) -> bool {
    match m {
        Q4MoeMode::Q4MoeBf16 => false,
        Q4MoeMode::Q4MoeBf16Amax => false,
        Q4MoeMode::Q4MoeHf8Static => true,
    }
}

#[inline]
pub fn q4_moe_is_amax(m: Q4MoeMode) -> bool {
    match m {
        Q4MoeMode::Q4MoeBf16 => false,
        Q4MoeMode::Q4MoeBf16Amax => true,
        Q4MoeMode::Q4MoeHf8Static => false,
    }
}

/// Selects the routed MoE kernel mode for a Qwen4 sublayer. Only routed trunk layers (`L<l>_` / `L_`)
/// run `moe_hf8` (under FP8 weights, outside calibration) or `MOE_FLAGS_CALC_AMAX` (under calibration,
/// on BF16 weights); non-trunk layers such as the native MTP head (`M_`) and non-routed sublayers
/// stay on plain `moe_bf16`.
#[inline]
pub fn q4_routed_moe_mode(routed: bool, fp8_weights: bool, cal_amax: bool, is_trunk: bool) -> Q4MoeMode {
    match (routed, fp8_weights, cal_amax, is_trunk) {
        (true, true, false, true) => Q4MoeMode::Q4MoeHf8Static,
        (true, false, true, true) => Q4MoeMode::Q4MoeBf16Amax,
        (true, true, true, true) => Q4MoeMode::Q4MoeBf16,
        (true, false, false, true) => Q4MoeMode::Q4MoeBf16,
        (true, true, false, false) => Q4MoeMode::Q4MoeBf16,
        (true, false, true, false) => Q4MoeMode::Q4MoeBf16,
        (true, true, true, false) => Q4MoeMode::Q4MoeBf16,
        (true, false, false, false) => Q4MoeMode::Q4MoeBf16,
        (false, true, false, true) => Q4MoeMode::Q4MoeBf16,
        (false, false, true, true) => Q4MoeMode::Q4MoeBf16,
        (false, true, true, true) => Q4MoeMode::Q4MoeBf16,
        (false, false, false, true) => Q4MoeMode::Q4MoeBf16,
        (false, true, false, false) => Q4MoeMode::Q4MoeBf16,
        (false, false, true, false) => Q4MoeMode::Q4MoeBf16,
        (false, true, true, false) => Q4MoeMode::Q4MoeBf16,
        (false, false, false, false) => Q4MoeMode::Q4MoeBf16,
    }
}

/// Total FP8 (`fp8_143`, 1 byte/element) weight bytes of one layer's stacked routed experts:
/// `EW12 {H, 2*EF, NE}` + `EW3 {EF, H, NE}` = `3 * H * EF * NE` bytes.
#[inline]
pub fn q4_fp8_expert_bytes(h: u64, ef: u64, ne: u64) -> Option<u64> {
    Some((3_u64).checked_mul(((h).checked_mul(ef)?).checked_mul(ne)?)?)
}

#[inline]
pub fn q4_fp8_expert_scale_bytes(h: u64, ef: u64, ne: u64) -> Option<u64> {
    Some(mw_fp8_expert_scale_bytes(h, ef, ne, true)?)
}

/// Effective row-group cap for an FP8 routed-expert pass of `t` rows: `group_rows == 0` disables
/// splitting (one group of `t` rows); a positive cap clamps at `t`.
#[inline]
pub fn q4_moe_group_cap(t: u64, group_rows: u64) -> u64 {
    if ((group_rows) == (0_u64)) { t } else { (t).min(group_rows) }
}

#[inline]
fn q4_moe_group_cap_or_none(t: u64, group_rows: u64) -> Option<u64> {
    Some(if ((group_rows) == (0_u64)) { t } else { (t).min(group_rows) })
}

/// Number of contiguous row groups covering `t` rows under cap `group_rows` (`0` iff `t == 0`).
#[inline]
pub fn q4_moe_group_count(t: u64, group_rows: u64) -> Option<u64> {
    Some(match t {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let tp = __rb_n0 - 1_u64; {
        let g = q4_moe_group_cap_or_none((1_u64).checked_add(tp)?, group_rows)?;
        (1_u64).checked_add({ let __a = tp; let __b = g; if __b == 0_u64 { 0_u64 } else { __a / __b } })?
    } },
    })
}

/// Start row offset of group `i` in `[0, t]`.
#[inline]
pub fn q4_moe_group_start(i: u64, t: u64, group_rows: u64) -> Option<u64> {
    Some(((i).checked_mul(q4_moe_group_cap_or_none(t, group_rows)?)?).min(t))
}

/// Row count of group `i` (positive for every `i < q4_moe_group_count(t, group_rows)`).
#[inline]
pub fn q4_moe_group_len(i: u64, t: u64, group_rows: u64) -> Option<u64> {
    Some({
        let g = q4_moe_group_cap_or_none(t, group_rows)?;
        (g.clone()).min((t).saturating_sub((i).checked_mul(g.clone())?))
    })
}

/// Source selection for a routed expert's static intermediate dequantization scale (`EW_int_sa`):
/// use the expert's own calibrated entry when present with a positive finite maximum, else fall
/// back to the layer-wide routed-expert maximum (`L<l>_me`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4ScaleSource {
    Q4UseExpertScale,
    Q4UseLayerFallback,
}

#[inline]
pub fn q4_expert_scale_source(has_expert: bool, expert_pos: bool) -> Q4ScaleSource {
    match (has_expert, expert_pos) {
        (true, true) => Q4ScaleSource::Q4UseExpertScale,
        (true, false) => Q4ScaleSource::Q4UseLayerFallback,
        (false, true) => Q4ScaleSource::Q4UseLayerFallback,
        (false, false) => Q4ScaleSource::Q4UseLayerFallback,
    }
}

#[inline]
pub fn q4_uses_expert_scale(s: Q4ScaleSource) -> bool {
    match s {
        Q4ScaleSource::Q4UseExpertScale => true,
        Q4ScaleSource::Q4UseLayerFallback => false,
    }
}

/// Chunked MME GDN prefill eligibility: requires no per-row checkpoints, a positive tile width,
/// a positive chunk width, and exact divisibility so every row is covered without padding.
#[inline]
pub fn q4_gdn_chunked_ok(t: u64, chunk: u64, write_ckpt: bool) -> bool {
    match write_ckpt {
        true => false,
        false => ((((t) > (0_u64))) && (((((chunk) > (0_u64))) && ((({ let __a = t; let __b = chunk; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))))),
    }
}

/// Number of GDN MME chunks covering `t` rows at chunk size `chunk`.
#[inline]
pub fn q4_gdn_chunk_count(t: u64, chunk: u64) -> u64 {
    { let __a = t; let __b = chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Active QSA cache chunk bucket covering `need` chunks inside an engine of `nch_max` chunks.
#[inline]
pub fn q4_qsa_bucket(need: u64, nch_max: u64) -> u64 {
    if ((need) <= (1_u64)) { 1_u64 } else { if ((need) <= (2_u64)) { 2_u64 } else { if ((need) <= (4_u64)) { 4_u64 } else { if ((need) <= (8_u64)) { 8_u64 } else { nch_max } } } }
}

/// Number of leading KV chunks bound for a QSA prefill tile ending at `end_pos` (exclusive)
/// inside an engine with `nch_max` chunks of `chunk_len` tokens each.
#[inline]
pub fn q4_qsa_active_chunks(end_pos: u64, chunk_len: u64, nch_max: u64) -> u64 {
    match chunk_len {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let cp = __rb_n0 - 1_u64; {
        let need = (1_u64).max({ let __a = (end_pos).checked_add(cp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(cp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } });
        (nch_max).min((need).max(q4_qsa_bucket(need, nch_max)))
    } },
    }
}

/// Whether a QSA prefill tile over `nch_run` active chunks uses chunked masked attention
/// (`gaudium_attn_softmax_chunk -DQSA`) instead of the gathered sparse core.
#[inline]
pub fn q4_qsa_use_chunked(nch_run: u64, chunked_cap: u64) -> bool {
    ((((nch_run) > (0_u64))) && (((nch_run) <= (chunked_cap))))
}

#[inline]
pub fn q4_prefill_step_pick(below: bool, pos: u64, left: u64, planned_tile: u64, chunked_limit: u64, gather_tile: u64) -> u64 {
    match below {
        true => q4_tile_take(left, (planned_tile).min((chunked_limit).saturating_sub(pos))),
        false => q4_tile_take(left, (planned_tile).min(gather_tile)),
    }
}

/// Next prefill tile width at cursor `pos` with `left` prompt rows remaining:
/// below `chunked_limit`, stays inside `chunked_limit` at up to `planned_tile` rows;
/// at or past `chunked_limit`, caps to `gather_tile` so gathered-QSA workspace stays bounded.
#[inline]
pub fn q4_prefill_step(pos: u64, left: u64, planned_tile: u64, chunked_limit: u64, gather_tile: u64) -> u64 {
    q4_prefill_step_pick(((pos) < (chunked_limit)), pos, left, planned_tile, chunked_limit, gather_tile)
}

/// Whether a routed MoE pass of `t` rows uses the direct TPC indexed matvec kernels
/// (`gaudium_moe_idx_gu[_fp8]` / `_dn[_fp8]` / `_sum`) instead of the vendor `moe` node:
/// requires routed experts, all experts resident in stacked EW12/EW3 (not spilled or packed),
/// calibration off (calibration needs `eamax` from `moe_bf16`), `1 <= t <= max_t`, positive
/// alignment `align` dividing both `hidden` and `ef`, both fitting inside the kernel's `vlm_cap`
/// VLM staging array, `1 <= ek <= ek_cap`, and `ne > 0`.
#[inline]
pub fn q4_use_tpc_indexed_moe(routed: bool, all_resident: bool, keep_cal: bool, t: u64, max_t: u64, hidden: u64, ef: u64, ek: u64, ek_cap: u64, ne: u64, align: u64, vlm_cap: u64) -> bool {
    ((routed) && (((all_resident) && ((((!(keep_cal))) && (((((t) > (0_u64))) && (((((t) <= (max_t))) && (((((align) > (0_u64))) && (((((hidden) > (0_u64))) && (((((hidden) <= (vlm_cap))) && ((((({ let __a = hidden; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((ef) > (0_u64))) && (((((ef) <= (vlm_cap))) && ((((({ let __a = ef; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((ek) > (0_u64))) && (((((ek) <= (ek_cap))) && (((ne) > (0_u64))))))))))))))))))))))))))))))
}

#[inline]
pub fn q4_moe_chunk_size(t: u64, ne: u64, chunk: u64, max_ratio: u64) -> u64 {
    if ((((ne) > (0_u64))) && (((((chunk) > (0_u64))) && (((((chunk) <= (t))) && ((((({ let __a = chunk; let __b = 64_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = (t).saturating_sub(1_u64); let __b = chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } }) < (max_ratio)))))))))) { chunk } else { 0_u64 }
}

/// Bytes of the pinned host buffer that stages one step's inputs for a single batched H2D copy:
/// `small_pieces` pieces of up to `rows` 4-byte IDs and `ple_layers` PLE pieces of `rows` rows of
/// `ple_row_bytes` each. Every piece starts on an `align` boundary, so each may take its payload
/// plus `align` bytes. `floor` covers the buffer's other uses (logits and ID read-backs).
#[inline]
pub fn q4_stage_io_bytes(rows: u64, ple_layers: u64, ple_row_bytes: u64, small_pieces: u64, align: u64, floor: u64) -> u64 {
    (floor).checked_add(((small_pieces).checked_mul(((rows).checked_mul(4_u64).expect("a number past 64 bits")).checked_add(align).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add((ple_layers).checked_mul(((rows).checked_mul(ple_row_bytes).expect("a number past 64 bits")).checked_add(align).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Conservative per-row byte footprint of one gathered-QSA sub-tile: the twelve kernel
/// intermediates reused per sub-tile (shapes and dtypes fixed by the TPC kernel ABI in
/// `gdn_glue.cpp`). It does not count the per-span split / reshape parts of `qb`, `qi`, `qg` or the
/// per-span `gs{s}_core` outputs, which live beside the sub-tiles for the whole layer:
/// - indexer scores/masks: `isc` f32 {nb, inh*m} + `iss` f32 {nb, m} + `qsel` i32 {64, nw, m} + `qbm` i32 {64, nbw, m}
/// - gathered KV: `kg` + `vg` bf16 {dh, g_slots, nkv*m}
/// - attention scores/P/query/output/stats: `scores` f32 + `P` bf16 {g_slots, gq, nkv*m},
///   `q2` bf16 + `ao_part`/`ao` f32 {dh, gq, nkv*m}, `stats` f32 {64, 2, gq, nkv*m}.
#[inline]
pub fn q4_qsa_gather_row_bytes(dh: u64, g_slots: u64, gq: u64, nkv: u64, nb: u64, inh: u64, nw: u64, nbw: u64) -> Option<u64> {
    Some((((4_u64).checked_mul((nb).checked_mul((inh).checked_add(1_u64)?)?)?).checked_add((256_u64).checked_mul((nw).checked_add(nbw)?)?)?).checked_add(((4_u64).checked_mul((dh).checked_mul((g_slots).checked_mul(nkv)?)?)?).checked_add((((6_u64).checked_mul(g_slots)?).checked_add(((10_u64).checked_mul(dh)?).checked_add(512_u64)?)?).checked_mul((gq).checked_mul(nkv)?)?)?)?)
}

#[inline]
pub fn q4_qsa_gather_subtile_fit(t: u64, fit: u64) -> u64 {
    if ((t) <= (fit)) { t } else { if ((fit) == (0_u64)) { 1_u64 } else { q4_tile_take(fit, t) } }
}

/// Planned row count per serialized gathered-QSA sub-tile for an outer tile of `t` rows whose
/// gathered-QSA intermediates take `row_bytes` bytes per row inside a `ws_budget`-byte budget:
/// keeps `t` intact when all rows fit (zero split overhead on decode/verify/narrow tiles), else
/// chooses the widest ladder rung fitting `ws_budget / row_bytes` (at least `1` for progress).
#[inline]
pub fn q4_qsa_gather_subtile(t: u64, row_bytes: u64, ws_budget: u64) -> u64 {
    match t {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let tp = __rb_n0 - 1_u64; match row_bytes {
        0_u64 => (1_u64).checked_add(tp).expect("a number past 64 bits"),
        __rb_n0 @ 1_u64..=u64::MAX => { let rb = __rb_n0 - 1_u64; q4_qsa_gather_subtile_fit((1_u64).checked_add(tp).expect("a number past 64 bits"), { let __a = ws_budget; let __b = (1_u64).checked_add(rb).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }) },
    } },
    }
}

#[inline]
pub fn q4_qsa_gather_plan_row_bytes(rb: u64, plan_rb: u64) -> u64 {
    (rb).max(plan_rb)
}

/// Rows of the serialized gathered-QSA sub-tile that starts at row `off` of a tile of `t` rows cut
/// into sub-tiles of at most `sub` rows: `sub`, or the rows left when fewer remain. The sub-tiles
/// start at row 0 and each next one starts where the last ended, until row `t`.
#[inline]
pub fn q4_qsa_gather_span(t: u64, sub: u64, off: u64) -> u64 {
    (sub).min((t).saturating_sub(off))
}

/// Dim-1 row of query head `h`, tile row `off + r`, in a head-outer query block of `t` rows per head.
#[inline]
pub fn q4_qsa_qb_row(t: u64, off: u64, h: u64, r: u64) -> u64 {
    ((h).checked_mul(t).expect("a number past 64 bits")).checked_add((off).checked_add(r).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Dim-1 rows of a head-outer query block of `gq` heads by `t` rows per head.
#[inline]
pub fn q4_qsa_qb_rows(gq: u64, t: u64) -> u64 {
    (gq).checked_mul(t).expect("a number past 64 bits")
}

/// Rows of the 4-D view `{dh, inner, outer, nkv}` the caller gives a head-outer query block of `gq`
/// heads by `t` rows per head, so a sub-tile span is a split of the `inner` axis (axis 1): the
/// `inner` extent (tile rows) and the `outer` extent (query heads).
#[inline]
pub fn q4_qsa_qb_view_inner(gq: u64, t: u64) -> u64 {
    t
}

#[inline]
pub fn q4_qsa_qb_view_outer(gq: u64, t: u64) -> u64 {
    gq
}

/// Reference: Synapse's dense layout (dim 0 fastest) puts index `a` of an axis of extent
/// `d_inner` and index `b` of the next axis at merged index `a + d_inner*b`, which is the row a
/// reshape of `{.., d_inner, d_outer, ..}` to `{.., d_inner*d_outer, ..}` reads.
#[inline]
pub fn q4_dense_row(d_inner: u64, a: u64, b: u64) -> u64 {
    (a).checked_add((d_inner).checked_mul(b).expect("a number past 64 bits")).expect("a number past 64 bits")
}

/// Dim-1 columns of `w` rows of a row-outer tensor holding `n` columns per row; the span starting
/// at row `off` starts at column `q4_qsa_span_cols(n, off)`.
#[inline]
pub fn q4_qsa_span_cols(n: u64, w: u64) -> u64 {
    (w).checked_mul(n).expect("a number past 64 bits")
}

/// Encoded cursor offset of the sub-tile span starting `off` rows into its pass.
#[inline]
pub fn q4_qsa_sub_coff(enc: u64, off: u64) -> u64 {
    (enc).checked_add(off).expect("a number past 64 bits")
}

/// Whether the span's encoded cursor offset stays at or below `lim` (the encoded `i32::MAX`),
/// written so that it cannot overflow.
#[inline]
pub fn q4_qsa_coff_fits(enc: u64, off: u64, lim: u64) -> bool {
    ((((enc) <= (lim))) && (((off) <= ((lim).saturating_sub(enc)))))
}

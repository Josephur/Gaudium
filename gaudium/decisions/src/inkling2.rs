//! Inkling 2: the schedule of its looped layers, residual states, rings, dimension checks and row sizes.

/// Layers of the looped span.
#[inline]
pub fn ik_span(loop_start: u64, loop_end: u64) -> u64 {
    (loop_end).saturating_sub(loop_start)
}

/// Layer applications of one token: every layer once, the looped span `passes` times.
#[inline]
pub fn ik_apps(n_layers: u64, loop_start: u64, loop_end: u64, passes: u64) -> u64 {
    (n_layers).checked_add(((passes).saturating_sub(1_u64)).checked_mul(ik_span(loop_start, loop_end)).expect("a number past 64 bits")).expect("a number past 64 bits")
}

#[inline]
pub fn ik_app_layer_in_loop(a: u64, loop_start: u64, span: u64, passes: u64, in_loop: bool) -> u64 {
    match in_loop {
        true => (loop_start).checked_add({ let __a = (a).saturating_sub(loop_start); let __b = span; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits"),
        false => (a).saturating_sub(((passes).saturating_sub(1_u64)).checked_mul(span).expect("a number past 64 bits")),
    }
}

#[inline]
pub fn ik_app_layer_if(a: u64, loop_start: u64, span: u64, passes: u64, before: bool) -> u64 {
    match before {
        true => a,
        false => ik_app_layer_in_loop(a, loop_start, span, passes, ((a) < ((loop_start).checked_add((passes).checked_mul(span).expect("a number past 64 bits")).expect("a number past 64 bits")))),
    }
}

/// The layer whose weights application `a` runs: the layers before the span, the span `passes` times,
/// the layers after it.
#[inline]
pub fn ik_app_layer(a: u64, loop_start: u64, loop_end: u64, passes: u64) -> u64 {
    ik_app_layer_if(a, loop_start, ik_span(loop_start, loop_end), passes, ((a) < (loop_start)))
}

#[inline]
pub fn ik_app_pass_if(a: u64, loop_start: u64, span: u64, passes: u64, in_loop: bool) -> u64 {
    match in_loop {
        true => { let __a = (a).saturating_sub(loop_start); let __b = span; if __b == 0_u64 { 0_u64 } else { __a / __b } },
        false => 0_u64,
    }
}

/// The pass over the looped span application `a` belongs to (0: the first pass or a layer outside the span).
#[inline]
pub fn ik_app_pass(a: u64, loop_start: u64, loop_end: u64, passes: u64) -> u64 {
    ik_app_pass_if(a, loop_start, ik_span(loop_start, loop_end), passes, ((((a) >= (loop_start))) && (((a) < ((loop_start).checked_add((passes).checked_mul(ik_span(loop_start, loop_end)).expect("a number past 64 bits")).expect("a number past 64 bits"))))))
}

#[inline]
pub fn ik_eff_loop_if(bound: u64, block: u64, looped: bool) -> u64 {
    match looped {
        true => bound,
        false => block,
    }
}

/// The looped span the schedule runs: the configured span for a model of several passes; for a
/// model of one pass, an empty span behind the first block (the guard and the counts stay defined).
#[inline]
pub fn ik_eff_loop_start(passes: u64, loop_start: u64, block: u64) -> u64 {
    ik_eff_loop_if(loop_start, block, ((passes) > (1_u64)))
}

#[inline]
pub fn ik_eff_loop_end(passes: u64, loop_end: u64, block: u64) -> u64 {
    ik_eff_loop_if(loop_end, block, ((passes) > (1_u64)))
}

/// The layer is part of the looped span (its weights run once per pass, it has message gates).
#[inline]
pub fn ik_layer_looped(layer: u64, loop_start: u64, loop_end: u64) -> bool {
    ((((layer) >= (loop_start))) && (((layer) < (loop_end))))
}

/// Position of a looped layer inside the span (the index of its message-gate tables).
#[inline]
pub fn ik_loop_index(layer: u64, loop_start: u64) -> u64 {
    (layer).saturating_sub(loop_start)
}

/// Application `a` receives messages of the previous pass: it belongs to a later pass.
#[inline]
pub fn ik_app_msgs(a: u64, loop_start: u64, loop_end: u64, passes: u64) -> bool {
    ((ik_app_pass(a, loop_start, loop_end, passes)) > (0_u64))
}

/// A layer opens a block when its index is a multiple of the block length: its input becomes a block state.
#[inline]
pub fn ik_opens_block(layer: u64, block: u64) -> bool {
    ((((block) > (0_u64))) && ((({ let __a = layer; let __b = block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

#[inline]
pub fn ik_states_attn_if(layer: u64, block: u64, first: bool) -> u64 {
    match first {
        true => 0_u64,
        false => ({ let __a = (layer).saturating_sub(1_u64); let __b = block; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_add(1_u64).expect("a number past 64 bits"),
    }
}

/// Block states the attention-input mix of a layer reads (the first layer has no mix).
#[inline]
pub fn ik_states_attn(layer: u64, block: u64) -> u64 {
    ik_states_attn_if(layer, block, ((layer) == (0_u64)))
}

#[inline]
pub fn ik_states_mlp_if(n: u64, opens: bool) -> u64 {
    match opens {
        true => (n).checked_add(1_u64).expect("a number past 64 bits"),
        false => n,
    }
}

/// Block states the MLP-input mix of a layer reads: a layer that opens a block has added its input.
#[inline]
pub fn ik_states_mlp(layer: u64, block: u64) -> u64 {
    ik_states_mlp_if(ik_states_attn(layer, block), ik_opens_block(layer, block))
}

/// Block states the final mix (behind the last layer) reads.
#[inline]
pub fn ik_states_final(n_layers: u64, block: u64) -> u64 {
    ik_states_mlp((n_layers).saturating_sub(1_u64), block)
}

/// Block states a message of the previous pass is mixed from: the blocks the span opened, less its first.
#[inline]
pub fn ik_msg_states(loop_start: u64, loop_end: u64, block: u64) -> u64 {
    ({ let __a = ik_span(loop_start, loop_end); let __b = block; if __b == 0_u64 { 0_u64 } else { __a / __b } }).saturating_sub(1_u64)
}

/// The geometry the kernels cover: at most `max_states` block states in any mix, a span that starts and
/// ends on block boundaries behind the first layer, and at least one pass.
#[inline]
pub fn ik_schedule_valid(n_layers: u64, loop_start: u64, loop_end: u64, passes: u64, block: u64, max_states: u64) -> bool {
    ((((((n_layers) > (0_u64))) && (((block) > (0_u64))))) && (((((((passes) >= (1_u64))) && (((ik_states_mlp((n_layers).saturating_sub(1_u64), block)) <= (max_states))))) && (((((((loop_start) > (0_u64))) && (((loop_start) <= (loop_end))))) && (((((loop_end) <= (n_layers))) && ((((((({ let __a = loop_start; let __b = block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = loop_end; let __b = block; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && ((((ik_msg_states(loop_start, loop_end, block)).checked_add(1_u64).expect("a number past 64 bits")) <= (max_states))))))))))))
}

#[inline]
pub fn ik_pow2_stop(done: bool, p: u64) -> u64 {
    match done {
        true => p,
        false => 0_u64,
    }
}

#[inline]
fn ik_pow2_stop_or_none(done: bool, p: u64) -> Option<u64> {
    Some(match done {
        true => p,
        false => 0_u64,
    })
}

#[inline]
pub fn ik_pow2_from(fuel: u64, done: bool, p: u64, need: u64) -> u64 {
    match fuel {
        0_u64 => ik_pow2_stop(done, p),
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; match done {
        true => p,
        false => ik_pow2_from(f, (((p).checked_mul(2_u64).expect("a number past 64 bits")) >= (need)), (p).checked_mul(2_u64).expect("a number past 64 bits"), need),
    } },
    }
}

#[inline]
fn ik_pow2_from_or_none(fuel: u64, done: bool, p: u64, need: u64) -> Option<u64> {
    Some(match fuel {
        0_u64 => ik_pow2_stop_or_none(done, p)?,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; match done {
        true => p,
        false => ik_pow2_from_or_none(f, (((p).checked_mul(2_u64)?) >= (need)), (p).checked_mul(2_u64)?, need)?,
    } },
    })
}

/// The smallest power of two of at least 128 that holds `need` rows; 0 when `need` is beyond 2^47 rows.
#[inline]
pub fn ik_pow2_rows(need: u64) -> u64 {
    ik_pow2_from(40_u64, ((128_u64) >= (need)), 128_u64, need)
}

#[inline]
pub(crate) fn ik_pow2_rows_or_none(need: u64) -> Option<u64> {
    Some(ik_pow2_from_or_none(40_u64, ((128_u64) >= (need)), 128_u64, need)?)
}

/// Slots of a sliding layer's K / V ring: the window beside the widest pass (a row must not see the rows
/// the pass wrote ahead of it) and beside one vector of wrapped slots.
#[inline]
pub fn ik_ring_need(window: u64, rows: u64) -> u64 {
    (window).checked_add(((rows).saturating_sub(1_u64)).max(64_u64)).expect("a number past 64 bits")
}

#[inline]
pub fn ik_ring_slots(window: u64, rows: u64) -> u64 {
    ik_pow2_rows(ik_ring_need(window, rows))
}

/// Rows of a short convolution's history ring: the rows of the widest pass and the taps before its first row.
#[inline]
pub fn ik_hist_rows(rows: u64, taps: u64) -> u64 {
    ik_pow2_rows(((rows).checked_add(taps).expect("a number past 64 bits")).saturating_sub(1_u64))
}

/// A K / V ring the softmax kernel can stage as one chunk of at most `max_slots` keys: the ring
/// itself, or 0 when it needs more slots (or none holds the pass).
#[inline]
pub fn ik_ring_within_if(slots: u64, fits: bool) -> u64 {
    match fits {
        true => slots,
        false => 0_u64,
    }
}

#[inline]
pub fn ik_ring_within(slots: u64, max_slots: u64) -> u64 {
    ik_ring_within_if(slots, ((slots) <= (max_slots)))
}

#[inline]
pub fn ik_ring_slots_within(window: u64, rows: u64, max_slots: u64) -> u64 {
    ik_ring_within(ik_ring_slots(window, rows), max_slots)
}

/// A power of two: `x` halves down to 1 within `fuel` steps.
#[inline]
pub fn ik_is_pow2_go(fuel: u64, one: bool, x: u64) -> bool {
    match fuel {
        0_u64 => one,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; match one {
        true => true,
        false => (((({ let __a = x; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (ik_is_pow2_go(f, (({ let __a = x; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }) == (1_u64)), { let __a = x; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }))),
    } },
    }
}

#[inline]
pub fn ik_is_pow2(x: u64) -> bool {
    ik_is_pow2_go(64_u64, ((x) == (1_u64)), x)
}

/// Channel of the reversed table that holds distance 0: a block of 64 keys whose first key is at distance
/// `dd <= off` loads the 64 channels from `off - dd`; with `off = extent + 63` every key of a block that is
/// further away is beyond the extent.
#[inline]
pub fn ik_bias_off(extent: u64) -> u64 {
    (extent).checked_add(63_u64).expect("a number past 64 bits")
}

/// Channels of one head's reversed, padded table.
#[inline]
pub fn ik_bias_width(extent: u64) -> u64 {
    (ik_bias_off(extent)).checked_add(65_u64).expect("a number past 64 bits")
}

#[inline]
pub fn ik_bias_src_if(off: u64, extent: u64, x: u64, in_table: bool) -> u64 {
    match in_table {
        true => (off).saturating_sub(x),
        false => extent,
    }
}

/// The distance whose bias channel `x` of the reversed table holds; `extent` (no bias: zero) for the padding.
#[inline]
pub fn ik_bias_src(extent: u64, x: u64) -> u64 {
    ik_bias_src_if(ik_bias_off(extent), extent, x, ((((x) <= (ik_bias_off(extent)))) && ((((ik_bias_off(extent)).saturating_sub(x)) < (extent)))))
}

/// Whole blocks of 128 channels that hold `x` channels.
#[inline]
pub fn ik_align128(x: u64) -> u64 {
    ({ let __a = (x).checked_add(127_u64).expect("a number past 64 bits"); let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits")
}

/// Channels of the query heads (128 per head): the head part of the query-side projection and the
/// width of the attention output the output projection reads.
#[inline]
pub fn ik_heads_width(n_heads: u64) -> u64 {
    (128_u64).checked_mul(n_heads).expect("a number past 64 bits")
}

/// Channels of the query-side projection: the query heads, the output gate, the relative states (16 per
/// head), padded to whole blocks of 128.
#[inline]
pub fn ik_gate_off(n_heads: u64) -> u64 {
    (128_u64).checked_mul(n_heads).expect("a number past 64 bits")
}

#[inline]
pub fn ik_rel_off(n_heads: u64) -> u64 {
    (256_u64).checked_mul(n_heads).expect("a number past 64 bits")
}

#[inline]
pub fn ik_qx_width(n_heads: u64, d_rel: u64) -> u64 {
    ik_align128((ik_rel_off(n_heads)).checked_add((d_rel).checked_mul(n_heads).expect("a number past 64 bits")).expect("a number past 64 bits"))
}

/// Channels of the key / value projection: the heads, then (global layers) the per-row convolution taps.
#[inline]
pub fn ik_kx_width(n_kv: u64, taps: u64) -> u64 {
    ik_align128(((128_u64).checked_mul(n_kv).expect("a number past 64 bits")).checked_add((taps).checked_mul(n_kv).expect("a number past 64 bits")).expect("a number past 64 bits"))
}

/// A row of `cols` 4-bit codes with one scale per 16: the row's byte length, 0 when `cols` is not a
/// whole number of scale blocks.
#[inline]
pub fn ik_nib_row_bytes_if(cols: u64, whole: bool) -> u64 {
    match whole {
        true => { let __a = cols; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } },
        false => 0_u64,
    }
}

#[inline]
pub fn ik_nib_row_bytes(cols: u64) -> u64 {
    ik_nib_row_bytes_if(cols, ((((cols) > (0_u64))) && ((({ let __a = cols; let __b = 16_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))))
}

/// Scales of such a row.
#[inline]
pub fn ik_nib_row_scales(cols: u64) -> u64 {
    { let __a = cols; let __b = 16_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// A row of `cols` 8-bit floats with one scale per 32 values (the second stored expert form): usable when
/// `cols` is a non-zero whole number of 32-value scale blocks; the row's bytes are its values.
#[inline]
pub fn ik_f8_row_ok(cols: u64) -> bool {
    ((((cols) > (0_u64))) && ((({ let __a = cols; let __b = 32_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

#[inline]
pub fn ik_f8_row_scales(cols: u64) -> u64 {
    { let __a = cols; let __b = 32_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Byte offset of row `r` of expert `e` in a stacked expert tensor of `rows` rows of `rb` bytes per
/// expert, stored expert after expert and row after row. Refused on overflow: the sizes come from a
/// checkpoint's header.
#[inline]
pub fn ik_row_at(e: u64, rows: u64, r: u64, rb: u64) -> Option<u64> {
    Some(((r).checked_add((e).checked_mul(rows)?)?).checked_mul(rb)?)
}

/// Whether row `r` is one of an expert's `rows` rows, the only rows the safetensors expert reader
/// decodes: past an expert's last row, `ik_row_at` points into the next expert's bytes
/// (`ik_row_admit_in_expert`, `ik_row_admit_every_row`).
#[inline]
pub fn ik_row_admit(rows: u64, r: u64) -> bool {
    ((r) < (rows))
}

/// Bytes a stacked expert tensor of shape [ne, rows, rb] names (a byte per element). The packer
/// refuses a tensor whose header gives it fewer. Refused on overflow: the shape comes from a
/// checkpoint's header.
#[inline]
pub fn ik_stacked_bytes(ne: u64, rows: u64, rb: u64) -> Option<u64> {
    Some(((ne).checked_mul(rows)?).checked_mul(rb)?)
}

/// Bytes of a BF16 tensor of `rows` rows of `cols` values, two bytes a value. Refused on overflow: the
/// sizes come from a checkpoint's config and the operator's flags.
#[inline]
pub fn ik_bf16_bytes(rows: u64, cols: u64) -> Option<u64> {
    Some((2_u64).checked_mul((rows).checked_mul(cols)?)?)
}

/// A width of whole blocks of 128 channels (the hidden size, an expert's width).
#[inline]
pub fn ik_width_whole(x: u64) -> bool {
    ((((x) > (0_u64))) && ((({ let __a = x; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// Query heads in whole groups per key / value head, and in groups of eight (one block of 128
/// relative-state channels).
#[inline]
pub fn ik_head_groups_valid(n_heads: u64, n_kv: u64) -> bool {
    ((((((n_kv) > (0_u64))) && (((n_heads) > (0_u64))))) && ((((({ let __a = n_heads; let __b = n_kv; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = n_heads; let __b = 8_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))
}

/// The router's selection: 1 to 12 experts per row, never more than the model has.
#[inline]
pub fn ik_top_k_valid(top_k: u64, n_experts: u64) -> bool {
    ((((top_k) >= (1_u64))) && (((((top_k) <= (12_u64))) && (((top_k) <= (n_experts))))))
}

/// The short convolutions' taps: 1 to 16.
#[inline]
pub fn ik_taps_valid(taps: u64) -> bool {
    ((((taps) >= (1_u64))) && (((taps) <= (16_u64))))
}

/// The shapes the family's kernels cover: whole blocks of 128 hidden channels, heads of 128 channels in
/// groups of query heads per key / value head, eight heads' relative states of 16 per block, experts in
/// blocks of 128 with at most 12 per row and a width of whole blocks, 1 to 16 convolution taps.
#[inline]
pub fn ik_dims_valid(hidden: u64, n_heads: u64, n_kv: u64, head_dim: u64, d_rel: u64, n_experts: u64, top_k: u64, expert_ff: u64, taps: u64) -> bool {
    ((ik_width_whole(hidden)) && (((((((head_dim) == (128_u64))) && (((d_rel) == (16_u64))))) && (((ik_head_groups_valid(n_heads, n_kv)) && (((((((n_experts) > (0_u64))) && ((((({ let __a = n_experts; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((n_experts) <= (512_u64))))))) && (((ik_top_k_valid(top_k, n_experts)) && (((ik_width_whole(expert_ff)) && (ik_taps_valid(taps)))))))))))))
}

/// The sliding window and the bias extent the kernels cover: both non-zero, the extent within the
/// window (a biased distance is then a real distance inside the ring).
#[inline]
pub fn ik_attn_geom_valid(window: u64, extent: u64) -> bool {
    ((((window) > (0_u64))) && (((((extent) > (0_u64))) && (((extent) <= (window))))))
}

/// The emitted vocabulary: at least one token, and every emitted token a row of the embedding.
#[inline]
pub fn ik_vocab_valid(unpadded: u64, vocab: u64) -> bool {
    ((((unpadded) > (0_u64))) && (((unpadded) <= (vocab))))
}

/// Layer applications of one token fit `max_apps` (the plans hold one entry per application). The
/// check divides instead of forming passes x span, so a pass count from a file cannot overflow it.
#[inline]
pub fn ik_apps_fit_if(span: u64, passes: u64, room: u64) -> bool {
    match span {
        0_u64 => true,
        __rb_n0 @ 1_u64..=u64::MAX => { let sp = __rb_n0 - 1_u64; (((passes).saturating_sub(1_u64)) <= ({ let __a = room; let __b = (1_u64).checked_add(sp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } })) },
    }
}

#[inline]
pub fn ik_apps_fit(n_layers: u64, loop_start: u64, loop_end: u64, passes: u64, max_apps: u64) -> bool {
    ((((n_layers) <= (max_apps))) && (ik_apps_fit_if(ik_span(loop_start, loop_end), passes, (max_apps).saturating_sub(n_layers))))
}

/// The counts a model file sets that the sizing arithmetic multiplies or adds to: the layer
/// applications of one token, the sliding window and the query heads, each within a limit the caller
/// passes. Checked before any schedule, ring or projection width is computed from them.
#[inline]
pub fn ik_counts_valid(n_layers: u64, loop_start: u64, loop_end: u64, passes: u64, window: u64, n_heads: u64, max_apps: u64, max_window: u64, max_heads: u64) -> bool {
    ((ik_apps_fit(n_layers, loop_start, loop_end, passes, max_apps)) && (((((window) <= (max_window))) && (((n_heads) <= (max_heads))))))
}

#[inline]
pub fn ik_tile_rows_fit(rows: u64, padded: u64, fits: bool) -> u64 {
    match fits {
        true => padded,
        false => rows,
    }
}

/// Rows a prefill tile of `rows` prompt rows runs with: a power of two of at least 8, capped at the
/// planned tile, so that a new prompt length compiles no new recipe (the rows past the prompt are
/// computed and never read); the rows themselves when the padded tile would not fit the `room`
/// of positions left in the context or when no such count holds them.
#[inline]
pub fn ik_tile_rows(rows: u64, tile: u64, room: u64) -> u64 {
    ik_tile_rows_fit(rows, (ik_pow2_from(40_u64, ((8_u64) >= (rows)), 8_u64, rows)).min(tile), (((((ik_pow2_from(40_u64, ((8_u64) >= (rows)), 8_u64, rows)).min(tile)) >= (rows))) && ((((ik_pow2_from(40_u64, ((8_u64) >= (rows)), 8_u64, rows)).min(tile)) <= (room)))))
}

/// Prompt rows the next prefill tile carries: the rows left, at most the planned tile.
#[inline]
pub fn ik_tile_take(left: u64, tile: u64) -> u64 {
    (left).min(tile)
}

/// The row of a tile whose final-norm output the readout reads: the tile's last prompt row.
#[inline]
pub fn ik_tile_last_row(rows: u64) -> u64 {
    (rows).saturating_sub(1_u64)
}

/// A row buffer may take application `a`'s output when the source it holds is last read before `a`.
#[inline]
pub fn ik_buf_reusable(last_use: u64, a: u64) -> bool {
    ((last_use) < (a))
}

/// Application `a` would overwrite a source that is still read: source `s`, already written
/// (`s <= a`), lives in the buffer `a` writes and is read by `a` or later (its last read is not before `a`).
#[inline]
pub fn ik_buf_clobbers(buf_s: u64, buf_out: u64, s: u64, a: u64, last_use: u64) -> bool {
    ((((buf_s) == (buf_out))) && (((((s) <= (a))) && (((last_use) >= (a))))))
}

/// The decode of a request runs the loaded drafter unless the request asks for the plain loop (the
/// K = 0 reference); the decode dispatch and the live record's label both ask this.
#[inline]
pub fn ik_decode_runs_drafter(has_drafter: bool, plain_asked: bool) -> bool {
    ((has_drafter) && ((!(plain_asked))))
}

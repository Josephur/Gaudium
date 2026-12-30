//! Experts with 2, 3 or 4 bits: which shapes are valid, their bytes, and how many keep full precision.
//!
//! Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed MoE expert packing and HBM planning
//! (`engine::moe_autoround`): validates bitwidth, group size, matrix alignment, GPTQ checkpoint
//! shapes, per-layer mixed-bit HBM sizes, and hot BF16 slot allocation within a cap.

/// Admitted sub-4-bit / 4-bit expert bitwidths: 2, 3, or 4 bits per weight.
#[inline]
pub fn ar_bits_ok(bits: u64) -> bool {
    ((((bits) == (2_u64))) || (((((bits) == (3_u64))) || (((bits) == (4_u64))))))
}

/// Admitted quantization group sizes along the reduction axis: 32, 64, or 128 weights per group
/// (every admitted group size divides the Gaudi 2 128-lane BF16 vector width evenly).
#[inline]
pub fn ar_group_ok(g: u64) -> bool {
    ((((g) == (32_u64))) || (((((g) == (64_u64))) || (((g) == (128_u64))))))
}

/// When two tensors (e.g. gate_proj and up_proj fused into EW12) or experts in one stacked tensor
/// have different bitwidths, promote to the wider bitwidth so no weight loses precision.
#[inline]
pub fn ar_promote_bits(b1: u64, b2: u64) -> u64 {
    (b1).max(b2)
}

/// When two tensors or experts fused into one stacked tensor have different group sizes, promote
/// to the finer (smaller) group size so every coarser group subdivides cleanly into exact repeats.
#[inline]
pub fn ar_promote_group(g1: u64, g2: u64) -> u64 {
    (g1).min(g2)
}

/// Whether a source tensor `(src_b, src_g)` can be losslessly promoted into a stacked destination
/// tensor `(dst_b, dst_g)`: both endpoints are admitted, bitwidth never narrows, and the finer
/// destination group size divides the source group size evenly.
#[inline]
pub fn ar_promote_ok(src_b: u64, src_g: u64, dst_b: u64, dst_g: u64) -> bool {
    ((((ar_bits_ok(src_b)) && (ar_bits_ok(dst_b)))) && (((((ar_group_ok(src_g)) && (ar_group_ok(dst_g)))) && (((((src_b) <= (dst_b))) && ((({ let __a = src_g; let __b = dst_g; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))
}

/// Per-layer storage form for routed experts: packed mixed-bit AutoRound, unquantized BF16,
/// or an invalid/unsupported mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArLayerKind {
    ArLayerBf16,
    ArLayerPacked,
    ArLayerInvalid,
}

#[inline]
pub fn ar_layer_kind_pick(is_packed: bool, is_bf16: bool) -> ArLayerKind {
    match (is_packed, is_bf16) {
        (true, _) => ArLayerKind::ArLayerPacked,
        (false, true) => ArLayerKind::ArLayerBf16,
        (false, false) => ArLayerKind::ArLayerInvalid,
    }
}

#[inline]
pub fn ar_layer_kind(b12: u64, b3: u64) -> ArLayerKind {
    {
        let is_packed = ((ar_bits_ok(b12)) && (ar_bits_ok(b3)));
        {
        let is_bf16 = ((((8_u64) <= (b12))) && (((8_u64) <= (b3))));
        ar_layer_kind_pick(is_packed, is_bf16)
    }
    }
}

#[inline]
pub fn ar_layer_kind_is_packed(k: ArLayerKind) -> bool {
    match k {
        ArLayerKind::ArLayerPacked => true,
        ArLayerKind::ArLayerBf16 => false,
        ArLayerKind::ArLayerInvalid => false,
    }
}

#[inline]
pub fn ar_layer_kind_is_bf16(k: ArLayerKind) -> bool {
    match k {
        ArLayerKind::ArLayerBf16 => true,
        ArLayerKind::ArLayerPacked => false,
        ArLayerKind::ArLayerInvalid => false,
    }
}

/// Matrix column count (reduction axis D0) admitted by the TPC mixed-bit expand kernel:
/// nonzero, within the kernel's row-scale vector cap, a multiple of 512 (the 2/3/4-bit packed
/// vector superblock), and an exact multiple of the admitted group size `g`.
#[inline]
pub fn ar_cols_ok(d0: u64, g: u64, cap: u64) -> bool {
    ((((((d0) > (0_u64))) && (((d0) <= (cap))))) && ((((({ let __a = d0; let __b = 512_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((ar_group_ok(g)) && ((({ let __a = d0; let __b = g; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))
}

/// Matrix row count (output axis D1) admitted by the TPC expand kernel (index space {D1 / 8}).
#[inline]
pub fn ar_rows_ok(d1: u64) -> bool {
    ((((d1) > (0_u64))) && ((({ let __a = d1; let __b = 8_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))
}

/// GPTQ/AutoRound checkpoint matrix dimensions `(in_f, out_f)` that pack cleanly into int32
/// `qweight` (32-aligned `in_f`) and `qzeros` (32-aligned `out_f`) without trailing partial words.
#[inline]
pub fn ar_gptq_shape_ok(in_f: u64, out_f: u64) -> bool {
    ((((((in_f) > (0_u64))) && ((({ let __a = in_f; let __b = 32_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((out_f) > (0_u64))) && ((({ let __a = out_f; let __b = 32_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))
}

/// Packed byte width of one row of `d0` weights at `bits` bits per weight.
#[inline]
pub fn ar_packed_row_bytes(d0: u64, bits: u64) -> Option<u64> {
    Some({ let __a = (d0).checked_mul(bits)?; let __b = 8_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Number of quantization groups along one row of `d0` weights at group size `g`.
#[inline]
pub fn ar_groups_per_row(d0: u64, g: u64) -> u64 {
    { let __a = d0; let __b = g; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
fn ar_groups_per_row_or_none(d0: u64, g: u64) -> Option<u64> {
    Some({ let __a = d0; let __b = g; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Number of int32 rows in a GPTQ/AutoRound `qweight` tensor for `in_f` input features at `bits`.
#[inline]
pub fn ar_gptq_qweight_rows(in_f: u64, bits: u64) -> Option<u64> {
    Some({ let __a = (in_f).checked_mul(bits)?; let __b = 32_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Number of int32 columns in a GPTQ/AutoRound `qzeros` tensor for `out_f` output features at `bits`.
#[inline]
pub fn ar_gptq_qzeros_cols(out_f: u64, bits: u64) -> Option<u64> {
    Some({ let __a = (out_f).checked_mul(bits)?; let __b = 32_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Packed code bytes of one expert matrix `{d0, d1}` at `bits` bits per weight.
#[inline]
pub fn ar_mat_codes_bytes(d0: u64, d1: u64, bits: u64) -> Option<u64> {
    Some((ar_packed_row_bytes(d0, bits)?).checked_mul(d1)?)
}

/// BF16 scale bytes of one expert matrix `{d0, d1}` at group size `g` (2 bytes per group per row).
#[inline]
pub fn ar_mat_scales_bytes(d0: u64, d1: u64, g: u64) -> Option<u64> {
    Some((2_u64).checked_mul((ar_groups_per_row_or_none(d0, g)?).checked_mul(d1)?)?)
}

/// U8 zero-point bytes of one expert matrix `{d0, d1}` at group size `g` (1 byte per group per row).
#[inline]
pub fn ar_mat_zeros_bytes(d0: u64, d1: u64, g: u64) -> Option<u64> {
    Some((ar_groups_per_row_or_none(d0, g)?).checked_mul(d1)?)
}

/// Total device bytes of one expert matrix `{d0, d1}` (codes + BF16 scales + U8 zeros).
#[inline]
pub fn ar_mat_bytes(d0: u64, d1: u64, bits: u64, g: u64) -> Option<u64> {
    Some((ar_mat_codes_bytes(d0, d1, bits)?).checked_add((ar_mat_scales_bytes(d0, d1, g)?).checked_add(ar_mat_zeros_bytes(d0, d1, g)?)?)?)
}

/// Total device bytes of one mixed-bit AutoRound MoE layer with `ne` experts, model width `h`,
/// expert width `f`, gate+up `(b12, g12)` and down `(b3, g3)`.
#[inline]
pub fn ar_layer_bytes(ne: u64, h: u64, f: u64, b12: u64, g12: u64, b3: u64, g3: u64) -> Option<u64> {
    Some((ne).checked_mul((ar_mat_bytes(h, (2_u64).checked_mul(f)?, b12, g12)?).checked_add(ar_mat_bytes(f, h, b3, g3)?)?)?)
}

/// Total HBM bytes of one BF16 expert layer (or one-layer BF16 prefill staging tensor) of `ne`
/// experts at `eb` BF16 bytes per expert.
#[inline]
pub fn ar_bf16_layer_bytes(ne: u64, eb: u64) -> Option<u64> {
    Some((ne).checked_mul(eb)?)
}

/// Accumulates one layer's expert bytes into the running model-wide expert byte total.
#[inline]
pub fn ar_acc_layer(acc: u64, layer_bytes: u64) -> Option<u64> {
    Some((acc).checked_add(layer_bytes)?)
}

/// Total HBM bytes of a mixed-precision AutoRound MoE expert plan: packed/resident layers,
/// one-layer BF16 prefill staging, and hot BF16 expert slots.
#[inline]
pub fn ar_plan_total(packed_bytes: u64, stage_bytes: u64, hot_bytes: u64) -> Option<u64> {
    Some((packed_bytes).checked_add((stage_bytes).checked_add(hot_bytes)?)?)
}

/// Whether a mixed-precision AutoRound MoE plan fits within `budget` bytes.
#[inline]
pub fn ar_plan_fits(packed_bytes: u64, stage_bytes: u64, hot_bytes: u64, budget: u64) -> Option<bool> {
    Some(((ar_plan_total(packed_bytes, stage_bytes, hot_bytes)?) <= (budget)))
}

/// Hot BF16 expert slots per AutoRound layer that fit inside `budget` beyond `base_bytes`
/// (packed weights + staging + non-AR layers), given `ar_layers` AutoRound layers, `ne` experts
/// per layer of `eb` BF16 bytes each, at least `need` slots for one pass, and at most `cap` slots.
#[inline]
pub fn ar_hot_pick(ok: bool, s: u64) -> u64 {
    match ok {
        true => s,
        false => 0_u64,
    }
}

#[inline]
fn ar_hot_pick_or_none(ok: bool, s: u64) -> Option<u64> {
    Some(match ok {
        true => s,
        false => 0_u64,
    })
}

#[inline]
pub fn ar_hot_room(ar_layers: u64, ne: u64, eb: u64, base_bytes: u64, budget: u64, cap: u64) -> Option<u64> {
    Some(({ let __a = (budget).saturating_sub(base_bytes); let __b = (ar_layers).checked_mul(eb)?; if __b == 0_u64 { 0_u64 } else { __a / __b } }).min((ne).min(cap)))
}

#[inline]
pub fn ar_hot_ok(ar_layers: u64, ne: u64, eb: u64, base_bytes: u64, budget: u64, need: u64, cap: u64, s: u64) -> Option<bool> {
    Some(((((((ar_layers) > (0_u64))) && (((eb) > (0_u64))))) && (((((((ne) <= (cap))) && (((need) <= (s))))) && (((((s) > (0_u64))) && ((((base_bytes).checked_add(((ar_layers).checked_mul(s)?).checked_mul(eb)?)?) <= (budget)))))))))
}

#[inline]
pub fn ar_hot_slots(ar_layers: u64, ne: u64, eb: u64, base_bytes: u64, budget: u64, need: u64, cap: u64) -> Option<u64> {
    Some({
        let s = ar_hot_room(ar_layers, ne, eb, base_bytes, budget, cap)?;
        ar_hot_pick_or_none(ar_hot_ok(ar_layers, ne, eb, base_bytes, budget, need, cap, s.clone())?, s.clone())?
    })
}

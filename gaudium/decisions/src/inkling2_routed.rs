//! Inkling 2 with routed experts: when to use it, and where codes and scales of packed experts lie.

/// Operator setting for mixture-of-experts execution (`--moe-form`):
///   Auto   - family default (routed for Inkling 2 when geometry fits; dense otherwise)
///   Dense  - force dense-masked wide BF16 experts
///   Routed - request routed experts (refused unless geometry is supported)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkMoeForm {
    IkMoeAuto,
    IkMoeDense,
    IkMoeRouted,
}

/// Decision of the Inkling 2 MoE selector: run dense BF16, run routed W4/W8, or refuse an invalid request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkMoeDecision {
    IkDecDense,
    IkDecRouted,
    IkDecRefused,
}

/// Full three-way MoE selection rule used by the loader: auto falls back to dense, while explicit routed refuses invalid geometry.
#[inline]
pub fn ikr_decide_moe(is_inkling2: bool, form: IkMoeForm, dims_ok: bool) -> IkMoeDecision {
    match form {
        IkMoeForm::IkMoeAuto => if ((is_inkling2) && (dims_ok)) { IkMoeDecision::IkDecRouted } else { IkMoeDecision::IkDecDense },
        IkMoeForm::IkMoeDense => IkMoeDecision::IkDecDense,
        IkMoeForm::IkMoeRouted => if dims_ok { IkMoeDecision::IkDecRouted } else { IkMoeDecision::IkDecRefused },
    }
}

#[inline]
pub fn ikr_dec_is_routed(dec: IkMoeDecision) -> bool {
    match dec {
        IkMoeDecision::IkDecRouted => true,
        IkMoeDecision::IkDecDense => false,
        IkMoeDecision::IkDecRefused => false,
    }
}

/// Whether the Inkling 2 engine executes its routed expert path (projection of `ikr_decide_moe`).
#[inline]
pub fn ikr_use_routed(is_inkling2: bool, form: IkMoeForm, dims_ok: bool) -> bool {
    ikr_dec_is_routed(ikr_decide_moe(is_inkling2, form, dims_ok))
}

/// Shapes covered by the Inkling 2 routed-expert kernels (`gaudium_ik_w4_*` / `gaudium_ik_w8_*`):
/// hidden width in whole 256-channel down tiles, expert intermediate in whole 128-channel tiles,
/// experts in non-zero multiples of 128 up to `max_ne`, and top-k selection in `1..min(max_k, n_experts)`.
#[inline]
pub fn ikr_dims_valid(hid: u64, ef: u64, ne: u64, top_k: u64, max_ne: u64, max_k: u64) -> bool {
    ((((((hid) > (0_u64))) && ((({ let __a = hid; let __b = 256_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((ef) > (0_u64))) && ((({ let __a = ef; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((((ne) > (0_u64))) && ((((({ let __a = ne; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((ne) <= (max_ne))))))) && (((((top_k) >= (1_u64))) && (((((top_k) <= (max_k))) && (((top_k) <= (ne))))))))))))
}

/// Gate+up tiles per expert (128 gate + 128 up channels = 256 lanes per tile).
#[inline]
pub fn ikr_gu_tiles(ef: u64) -> u64 {
    { let __a = ef; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Down projection tiles per expert (256 output channels per tile).
#[inline]
pub fn ikr_dn_tiles(hid: u64) -> u64 {
    { let __a = hid; let __b = 256_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Total bytes of a packed 4-bit expert code pool `{256, in_cols / 2, tiles, ne}` (two nibbles/byte,
/// 256 byte lanes per column pair). Refused on u64 overflow.
#[inline]
pub fn ikr_w4_code_bytes(in_cols: u64, tiles: u64, ne: u64) -> Option<u64> {
    Some((((ne).checked_mul(tiles)?).checked_mul({ let __a = in_cols; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })?).checked_mul(256_u64)?)
}

/// Total bytes of a packed 8-bit expert code pool `{256, in_cols, tiles, ne}`. Refused on u64 overflow.
#[inline]
pub fn ikr_w8_code_bytes(in_cols: u64, tiles: u64, ne: u64) -> Option<u64> {
    Some((((ne).checked_mul(tiles)?).checked_mul(in_cols)?).checked_mul(256_u64)?)
}

/// Total bytes of a packed fp16 expert scale pool `{256, in_cols / blk, tiles, ne}`. Refused on u64 overflow.
#[inline]
pub fn ikr_scale_bytes(in_cols: u64, blk: u64, tiles: u64, ne: u64) -> Option<u64> {
    Some(((((ne).checked_mul(tiles)?).checked_mul({ let __a = in_cols; let __b = blk; if __b == 0_u64 { 0_u64 } else { __a / __b } })?).checked_mul(256_u64)?).checked_mul(2_u64)?)
}

/// Byte offset of the 128-lane vector for `(expert e, tile tt, input column col)` inside a W4 code pool,
/// matching `SW_UNPACK | SW_UNPCK_4_TO_8`: `cp = col / 2`, `half = col % 2` selects `[0..128)` vs `[128..256)`.
#[inline]
pub fn ikr_w4_col_off(e: u64, tiles: u64, cp_cnt: u64, tt: u64, col: u64) -> Option<u64> {
    Some({
        let cp = { let __a = col; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let half = { let __a = col; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } };
        ((((((e).checked_mul(tiles)?).checked_add(tt)?).checked_mul(cp_cnt)?).checked_add(cp)?).checked_mul(256_u64)?).checked_add((128_u64).checked_mul(half)?)?
    }
    })
}

/// Byte offset of the 256-lane vector for `(expert e, tile tt, input column col)` inside a W8 code pool.
#[inline]
pub fn ikr_w8_col_off(e: u64, tiles: u64, in_cols: u64, tt: u64, col: u64) -> Option<u64> {
    Some((((((e).checked_mul(tiles)?).checked_add(tt)?).checked_mul(in_cols)?).checked_add(col)?).checked_mul(256_u64)?)
}

/// Half-index offset (in u16 elements) of the 256-half scale vector `(e, tt, blk_idx)` in `{256, nblk, tiles, ne}`.
#[inline]
pub fn ikr_scale_vec_off(e: u64, tiles: u64, nblk: u64, tt: u64, b: u64) -> Option<u64> {
    Some((((((e).checked_mul(tiles)?).checked_add(tt)?).checked_mul(nblk)?).checked_add(b)?).checked_mul(256_u64)?)
}

/// Position `p in 0..256` inside a scale vector for byte lane `i = 4*l + j` so `v_convert_f16_to_f32_all`
/// unpacks accumulator vector pairs (0, 1) in `0..128` and (2, 3) in `128..256`.
#[inline]
pub fn ikr_scale_lane_pos(i: u64) -> u64 {
    {
        let j = { let __a = i; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let l = { let __a = i; let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let hi = if ((j) < (2_u64)) { 0_u64 } else { 128_u64 };
        (hi).checked_add(((2_u64).checked_mul(l).expect("a number past 64 bits")).checked_add({ let __a = j; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")).expect("a number past 64 bits")
    }
    }
    }
}

/// Source weight matrix row read for `(tt, lane)` during expert packing: GU interleaves 128-channel
/// gate+up pairs with `(j & 1) * 64 + l`; down projection unpacks 256-row tiles directly.
#[inline]
pub fn ikr_src_row(is_gu: bool, tt: u64, lane: u64) -> u64 {
    match is_gu {
        true => {
        let l = { let __a = lane; let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let j = { let __a = lane; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let ch = ((128_u64).checked_mul(tt).expect("a number past 64 bits")).checked_add((({ let __a = j; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }).checked_mul(64_u64).expect("a number past 64 bits")).checked_add(l).expect("a number past 64 bits")).expect("a number past 64 bits");
        ((2_u64).checked_mul(ch).expect("a number past 64 bits")).checked_add({ let __a = j; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
    }
    }
    },
        false => {
        let l = { let __a = lane; let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let j = { let __a = lane; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } };
        ((256_u64).checked_mul(tt).expect("a number past 64 bits")).checked_add((({ let __a = j; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits")).checked_add(((2_u64).checked_mul(l).expect("a number past 64 bits")).checked_add({ let __a = j; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")
    }
    },
    }
}

/// Elements in `plan i32 {1 + 5 * K * T}` produced by `gaudium_ik_w4_plan`.
#[inline]
pub fn ikr_plan_len(k: u64, t: u64) -> Option<u64> {
    Some((1_u64).checked_add((5_u64).checked_mul((k).checked_mul(t)?)?)?)
}

/// Whether `(vocab_out, vocab_pad)` satisfies the on-card softcap + Gumbel-max sampler contract:
/// at least one emitted token, all emitted ids inside `vocab_pad`, and `vocab_pad` aligned to 128 lanes.
#[inline]
pub fn ikr_sampler_vocab_ok(vocab_out: u64, vocab_pad: u64) -> bool {
    ((((vocab_out) > (0_u64))) && (((((vocab_out) <= (vocab_pad))) && ((({ let __a = vocab_pad; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))
}

/// Default speculative draft width K per verify step for a model's own MTP block drafter.
/// (Dense execution runs at full block - 1; routed verify scales with active expert union.)
#[inline]
pub fn ikr_mtp_width(routed: bool, block: u64) -> u64 {
    match routed {
        false => (block).saturating_sub(1_u64),
        true => match block {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let bp = __rb_n0 - 1_u64; match bp {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let bpp = __rb_n0 - 1_u64; (1_u64).min((1_u64).checked_add(bpp).expect("a number past 64 bits")) },
    } },
    },
    }
}

/// Widest prefill tile a form may use: the engine's own limit `max_tile`, and for the routed form
/// also `routed_max` (its expert plan is laid out for tiles up to that many rows).
#[inline]
pub fn ikr_prefill_tile_cap(routed: bool, routed_max: u64, max_tile: u64) -> u64 {
    match routed {
        true => (routed_max).min(max_tile),
        false => max_tile,
    }
}

/// Prefill tile the device-memory plan search starts from: the requested rows, at least one, at
/// most what the form may use. Rings and activations are sized from it.
#[inline]
pub fn ikr_prefill_tile(req: u64, routed: bool, routed_max: u64, max_tile: u64) -> u64 {
    (1_u64).max((req).min(ikr_prefill_tile_cap(routed, routed_max, max_tile)))
}

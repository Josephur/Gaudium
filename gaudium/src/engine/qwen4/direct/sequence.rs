//! Qwen4-35B-A3B, one BF16 decode row per lane. Slots
//! follow graphs.rs in order, including unused K=0 checkpoint outputs.
//! The owner must keep zero_slot at 0, cursor in 0..context and the four
//! attention caches live across steps. Tensor descriptors cannot check data.
use super::{
    abi::{grid, program},
    experts::ONE,
    Program,
};
use g2cf_exec::tpc::{
    Element::{Bf16, Fp8_143, F32, I32},
    Operand::{Input, Output},
};

pub(super) fn contract(guid: &str) -> Option<Program> {
    // GC scalar order and grids come from gdn_glue.cpp and st_glue.cpp (f32v).
    Some(match guid {
        // Four interleaved 128-channel blocks per box, K16R2 slotted decode.
        "gaudium_gdn_prep" => program!(
            "gdn_prepsd_k16r2_gaudi2.o",
            "07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4",
            grid([64, 1], 4), [1, 0],
            Input(Bf16) => [12288, 1],
            Input(F32) => [8192, 4],
            Input(F32) => [8192, 3, 1],
            Input(F32) => [8192],
            Input(I32) => [1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [8192, 3],
            Output(F32) => [8192, 3, 1],
        ),
        "gaudium_gdn_gate" => program!(
            "gdn_gate_gaudi2.o",
            "6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03",
            ONE, [1],
            Input(Bf16) => [128, 1],
            Input(F32) => [64],
            Input(F32) => [64],
            Output(F32) => [64, 1],
            Output(F32) => [64, 1],
        ),
        // BC0 broadcasts lane zero of each gate load at h < 32. Excess
        // LD_TNSR lanes receive padding (Tier B, Intel TPC Programming
        // Model v1.24, TPC Program Inputs/Outputs). Keep all 64 elements.
        "gaudium_gdn_f32v" => program!(
            "gdn_f32v_gaudi2.o",
            "962fb6d8ddf1122c8217d73aa7b32667763477a6fc63c0bfd2d6a01f05cb930b398d1f0d80c956377159ac3b3a9d024c",
            grid([32, 1], 2), [1, 0],
            Input(F32) => [64, 256, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [64, 1],
            Input(F32) => [64, 1],
            Input(I32) => [1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [64, 256, 32],
            Output(F32) => [64, 256, 32, 1],
        ),
        "gaudium_gdn_post" => program!(
            "gdn_postd_k16r2s_gaudi2.o",
            "69f218cdde89803062c96b190494495d834f1bf3d51359956d730e72117da8acb4891d32fcf505c6788812d4fc166bcb",
            grid([32, 1], 2), [1, 1 << 10], // sigmoid gate
            Input(F32) => [128, 32, 1],
            Input(Bf16) => [12288, 1],
            Input(F32) => [128],
            Output(Bf16) => [4096, 1],
        ),
        "gaudium_ple_gate" => program!(
            "ple_gate_gaudi2.o",
            "eff13bcb965110e7ebd0db86b5760dff9e6f047466e8baac1a5a26f2f952043011c1bf4cef5854624a1d68520b0130f6",
            grid([4, 1], 1), [2048, 0x3cb5_04f3], // HID, 1/sqrtf(HID)
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [2048, 1],
            Output(Bf16) => [8192, 1],
        ),
        "gaudium_ple_conv" => program!(
            "ple_conv_gaudi2.o",
            "420a65b3b8616e2a0bccba0620cbe3acb52dbcdb8587186986cd098a96945a19767acd0cef22cbc6295c521f73e323fd",
            grid([64, 1], 4), [1, 0],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(F32) => [8192, 9, 1],
            Input(F32) => [8192, 4],
            Input(I32) => [1],
            Output(Bf16) => [8192, 1],
            Output(F32) => [8192, 9, 1],
            Output(F32) => [8192, 9],
        ),
        // 16 Q heads and two KV heads. The two cache outputs update one
        // position per head, preserving the other 4095 positions.
        "gaudium_attn_prep" => program!(
            "attn_prep_g2q8_gaudi2.o",
            "b0aee66178ded6d4ce0f48772a9747e5ecc51ee9afb01a4c52a562fa771d1259d706b27eceef6c7fa65e94a7723ee6ee",
            grid([18, 1], 1), [1, 0, 1, 4096],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [512, 1],
            Input(Bf16) => [512, 1],
            Input(F32) => [256],
            Input(F32) => [256],
            Input(F32) => [128, 4096],
            Input(F32) => [128, 4096],
            Input(I32) => [1],
            Output(Bf16) => [256, 8, 2],
            Output(Bf16) => [256, 4096, 2],
            Output(Bf16) => [256, 4096, 2],
        ),
        // Every fourth position reads the three older ikcache rows
        // and updates exactly one of 1024 block keys.
        "gaudium_qsa_prep" => program!(
            "qsa_prep_gaudi2.o",
            "75bcff449f9a8487c5eb6823abefc3ba359e476ec76d7bbb3bcdcd2575148eca3619fb46f2515dfff7a143ff6b0e9e7a",
            ONE, [0],
            Input(Bf16) => [640, 1],
            Input(F32) => [128],
            Input(F32) => [128],
            Input(F32) => [128, 4096],
            Input(F32) => [128, 4096],
            Input(I32) => [1],
            Output(Bf16) => [128, 4],
            Output(Bf16) => [128, 4096],
            Output(Bf16) => [128, 1024],
        ),
        "gaudium_qsa_score" => program!(
            "qsa_score_gaudi2.o",
            "1696a72d95a419567cabd8a74a42dacde2a4e58bb70769f753f32ee83c077f51ebc223a3221c52974df4ce6abc81b165",
            ONE, [0, 0, 512],
            Input(F32) => [1024, 4],
            Input(I32) => [1],
            Input(I32) => [1],
            Output(F32) => [1024, 1],
        ),
        // Mode 0 skips dense rows. In sparse rows 1024 blocks fit in two
        // selection vectors and one 2048-bit bitmap, read only by gather.
        "gaudium_qsa_select" => program!(
            "qsa_selectb_gaudi2.o",
            "10f92e20150c98c988c8752c6e6197846af6f52683fda81cd1442825e4f09af3c38ac7aacc83936aa735bfc6c6ed6b4d",
            ONE, [0, 0, 512],
            Input(F32) => [1024, 1],
            Input(I32) => [1],
            Input(I32) => [1],
            Output(I32) => [64, 2, 1],
            Output(I32) => [64, 1, 1],
        ),
        // NS=24 rank slices of 512 four-token blocks plus the tail.
        // A full extra 128-slot vector keeps VPERM inside the allocation.
        "gaudium_qsa_gather" => program!(
            "qsa_gather_gaudi2.o",
            "a623d324db52d974fd99809fca86ea24a5b3a727005d6c84a5692d52a00b72ff40cd585b851d7b6047a359dde3e991b4",
            grid([1, 24], 1), [1, 0, 512, 24, 12],
            Input(Bf16) => [256, 8, 2],
            Input(Bf16) => [256, 4096, 2],
            Input(Bf16) => [256, 4096, 2],
            Input(I32) => [64, 1, 1],
            Input(I32) => [1],
            Output(Bf16) => [256, 8, 2],
            Output(Bf16) => [256, 2176, 2],
            Output(Bf16) => [256, 2176, 2],
        ),
        "gaudium_qsa_sp_softmax" => program!(
            "qsa_sp_softmax_gaudi2.o",
            "3e0f641edc9e3b7618d6474eed70afe5b2ea58ea8add36687aefc22fc8c5f7277f1be290a726361ba370e52475bc30f0",
            grid([16, 1], 1), [1, 0, 512],
            Input(F32) => [2176, 8, 2],
            Input(I32) => [1],
            Output(Bf16) => [2176, 8, 2],
            Output(F32) => [64, 2, 8, 2],
        ),
        "gaudium_qsa_sp_out" => program!(
            "qsa_sp_out_gaudi2.o",
            "961747b6eb6d55ff62f9098bb49c8e50a119f0ba31251bed086c6005da892ae1244724d7a41694f49ad6b397404cfb5d",
            grid([8, 2], 1), [1, 0, 0],
            Input(F32) => [256, 8, 2],
            Input(F32) => [64, 2, 8, 2],
            Input(I32) => [1],
            Output(F32) => [256, 8, 2],
        ),
        "gaudium_attn_post_f32" => program!(
            "attn_post_f32_g2q8_gaudi2.o",
            "cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1",
            grid([16, 1], 1), [1],
            Input(F32) => [256, 8, 2],
            Input(Bf16) => [8192, 1],
            Output(Bf16) => [4096, 1],
        ),
        // The same gate with the FP8 cast of the W_o input.
        "gaudium_attn_post_f32_fp8" => program!(
            "attn_post_f32_fp8_g2q8_gaudi2.o",
            "7c22b739c0d5bbe52d206467f2f8931bd85ccc4834862a6b083433cbe1c2ceb6a0486f0c1cf1b093d1cf1bdcc3829dbd",
            grid([16, 1], 1), [1],
            Input(F32) => [256, 8, 2],
            Input(Bf16) => [8192, 1],
            Input(F32) => [1],
            Output(Fp8_143) => [4096, 1],
        ),
        _ => return None,
    })
}

use g2cf_exec::{
    packets::PacketError,
    tpc::{IndexSpace, Tensor},
};

const CHUNK: u32 = 4096;
const BLOCKS: u32 = CHUNK / 4;
const MAX_CHUNKS: u32 = 256;

// TODO(rusty-bends-overhaul): Each point covers 1024 disjoint block scores.
// A final partial box is trimmed to the grid. At most 24 boxes are dispatched.
fn score_space(chunks: u32, rows: u32) -> IndexSpace {
    let height = super::replay::row_box(rows);
    let columns = 24 / rows.div_ceil(height);
    IndexSpace {
        grid: [chunks, rows, 1, 1, 1],
        box_size: [chunks.div_ceil(columns), height, 1, 1, 1],
        ..ONE
    }
}

#[derive(Clone, Copy)]
enum Attention {
    Prep,
    Index,
    Score,
    Select,
    Gather,
}

// TODO(rusty-bends-overhaul): Only the caches, position tables, masks and
// indexer grow. The query is compact even when many KV chunks are visible.
fn validate_attention<const R: u32>(
    op: Attention,
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    use Attention::*;
    let (guid, index, axis, units) = match op {
        Prep => ("gaudium_attn_prep", 9, 2, 2),
        Index => ("gaudium_qsa_prep", 7, 1, CHUNK),
        Score => ("gaudium_qsa_score", 0, 0, BLOCKS),
        Select => ("gaudium_qsa_select", 0, 0, BLOCKS),
        Gather => ("gaudium_qsa_gather", 1, 2, 2),
    };
    let chunks = args.get(index).ok_or(PacketError::Job)?.size[axis] / units;
    if !(1..=MAX_CHUNKS).contains(&chunks) {
        return Err(PacketError::Job);
    }
    let pinned = if super::wide_prompt::is_wide_rows(u64::from(R)) {
        super::replay::wide_prompt_kernel(guid, u64::from(R))
    } else {
        super::replay::contract(guid, R.into())
    }
    .ok_or(PacketError::Job)?;
    let grid = if matches!(op, Score) {
        score_space(chunks, R)
    } else {
        pinned.space
    };
    if scalars != pinned.scalars || *space != grid {
        return Err(PacketError::Job);
    }
    let ctx = chunks * CHUNK;
    let blocks = chunks * BLOCKS;
    let rope = &[128, ctx][..];
    let cache = &[256, CHUNK, 2 * chunks][..];
    let query = &[256, 8 * R, 2][..];
    let expanded = &[256, 8, 2 * R][..];
    let bitmap = &[64, blocks.div_ceil(2048), R][..];
    let gathered = &[256, 2176, 2 * R][..];
    let check = |dims: &[&[u32]]| super::abi::check_views(args, pinned.spec.operands, dims);
    match op {
        Prep => check(&[
            &[8192, R],
            &[512, R],
            &[512, R],
            &[256],
            &[256],
            rope,
            rope,
            &[1],
            query,
            cache,
            cache,
        ]),
        Index => check(&[
            &[640, R],
            &[128],
            &[128],
            rope,
            rope,
            &[1],
            &[128, 4 * R],
            &[128, ctx],
            &[128, blocks],
        ]),
        // TODO(rusty-bends-overhaul): the sums of a short scan start each row of the context's
        // own tensor, which is never narrower than the products it reads.
        Score => {
            let whole = args.get(3).ok_or(PacketError::Job)?.size[0];
            if whole < blocks || !whole.is_multiple_of(BLOCKS) || whole / BLOCKS > MAX_CHUNKS {
                return Err(PacketError::Job);
            }
            check(&[&[blocks, 4 * R], &[1], &[1], &[whole, R]])
        }
        Select => check(&[
            &[blocks, R],
            &[1],
            &[1],
            &[64, ctx.div_ceil(2048), R],
            bitmap,
        ]),
        Gather => check(&[
            query,
            cache,
            cache,
            bitmap,
            &[1],
            expanded,
            gathered,
            gathered,
        ]),
    }
}

/// Bind the pinned single-row kernels to all 4K KV chunks in a lane.
pub(super) fn contract_ctx(guid: &str, lmax: u64) -> Option<Program> {
    extend::<1>(guid, lmax, contract(guid)?)
}

/// Use the existing pinned replay kernels on a longer KV allocation.
pub(super) fn replay_ctx(guid: &str, rows: u64, lmax: u64) -> Option<Program> {
    let p = super::replay::contract(guid, rows)?;
    match rows {
        1 => extend::<1>(guid, lmax, p),
        2 => extend::<2>(guid, lmax, p),
        4 => extend::<4>(guid, lmax, p),
        8 => extend::<8>(guid, lmax, p),
        16 => extend::<16>(guid, lmax, p),
        32 => extend::<32>(guid, lmax, p),
        64 => extend::<64>(guid, lmax, p),
        _ => None,
    }
}

/// Pinned per-slot replay sequence contract for a multi-slot Direct step.
/// Currently guards the single-chunk 4096-token context and ring-4 two-slot
/// widths (`rows` in `{1, 4}`), failing closed on every other geometry or
/// non-slot-bound sequence operation (`gdn_post` and `ple_gate` run shared
/// across all packed rows).
// TODO(rusty-bends-overhaul): Only per-slot replay GUIDs at the planned
// `(slot_rows, ring, lmax)` geometry pass; shared sequence ops and wider
// contexts fail closed until their slot-indexed attention validators exist.
pub(super) fn slot_replay(guid: &str, slot_rows: u64, ring: u64, lmax: u64) -> Option<Program> {
    if lmax != u64::from(CHUNK) || ring != 4 || !matches!(slot_rows, 1 | 4) {
        return None;
    }
    if matches!(guid, "gaudium_gdn_post" | "gaudium_ple_gate") {
        return None;
    }
    super::replay::contract_ring(guid, slot_rows, ring)
}

pub(super) fn extend<const R: u32>(guid: &str, lmax: u64, mut p: Program) -> Option<Program> {
    let chunks = u32::try_from(lmax / u64::from(CHUNK)).ok()?;
    if !(1..=MAX_CHUNKS).contains(&chunks) || !lmax.is_multiple_of(u64::from(CHUNK)) {
        return None;
    }
    if chunks > 1 {
        use Attention::*;
        p.spec.validate = match guid {
            "gaudium_attn_prep" => |a, s, g| validate_attention::<R>(Prep, a, s, g),
            "gaudium_qsa_prep" => |a, s, g| validate_attention::<R>(Index, a, s, g),
            "gaudium_qsa_score" => {
                p.space = score_space(chunks, R);
                |a, s, g| validate_attention::<R>(Score, a, s, g)
            }
            "gaudium_qsa_select" => |a, s, g| validate_attention::<R>(Select, a, s, g),
            "gaudium_qsa_gather" => |a, s, g| validate_attention::<R>(Gather, a, s, g),
            _ => return Some(p),
        };
    }
    Some(p)
}

#[cfg(test)]
mod tests;

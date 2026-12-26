//! Qwen4-35B-A3B, 1, 2, 4, 8, 32 or 64 BF16 rows in the replay form, over
//! 1 through 256 KV chunks of 4096 tokens. The sequence kernels are the
//! objects of the one-row path with the row count as scalar word 0, except
//! the recurrence (`gaudium_gdn_grid`), chain accept and the 64-row post
//! kernel. Slots follow graphs.rs.
//!
//! The owner keeps `cursor + rows <= context`, `a_in` below the previous
//! step's row count and `sp_rp_first` at the prompt rows of the step
//! ([`encode_rp_control`]). It alternates the state parity once per step and keeps the four
//! attention caches live. Tensor descriptors cannot check data.
use super::{abi::program, experts::ONE, Program};
use crate::engine::direct_gdn::graph::{GDN_ONE, GDN_ONE_FP8, GDN_ONE_SIGMOID};
pub(super) use crate::engine::direct_abi::{boxes, row_box, row_boxes, split, CORES};
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

/// Environment variable of the committed prompt tiles, which are the default (`0`: off): one program a width, the padding of
/// a 64-row tile left out of the experts, and tiles above 64 rows.
pub(crate) const PREFILL_COMMIT_ENV: &str = "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT";
/// The recurrence in steps of up to 16 rows, which may cross into the next chunk.
pub(super) const GDN_STEP_FILE: &str = "gdn_grid_k16r2_gaudi2.o";
const GDN_STEP_PIN: &str = "a13fa9aac542d18a5e6e0989cf6054104176b252a00fe7661927fd097e35124c43d81d4e2ca2d4dd8c8f6a45612a9aa3";

// A recurrent layer of one row from its projections to its gated output, on a conv state of `$ring` rows and a chunk
// state in `$slots` slots (`direct_gdn::graph::one`).
macro_rules! one_row {
    ($build:literal, $ring:expr, $slots:expr, $out:expr $(, $scale:expr)?) => {
        program!(
            GDN_ONE_SIGMOID[$build].0,
            GDN_ONE_SIGMOID[$build].1,
            boxes([16, 1], [1, 1]), [],
            Input(Bf16) => [12288, 1],
            Input(F32) => [8192, 4],
            Input(F32) => [8192, 3, $ring],
            Input(I32) => [1],
            Input(Bf16) => [128, 1],
            Input(F32) => [64],
            Input(F32) => [64],
            Input(Bf16) => [12288, 1],
            Input(F32) => [128],
            Input(I32) => [1],
            $($scale => [1],)?
            Output(F32) => [8192, 3],
            Output(F32) => [128, 128, 32, $slots],
            Output(F32) => [64, 256, 16, $slots],
            Output(F32) => [64, 192, 32, $slots],
            $out => [4096, 1],
        )
    };
}

/// The same of a lane in a step of one row a lane, which takes no row back: its state has one slot, and
/// the row that ends a chunk writes the next state over the last.
// TODO(rusty-bends-overhaul): one row a launch, and all three parts of the state have one slot.
pub(super) fn lane_one(guid: &str) -> Option<Program> {
    match guid {
        GDN_ONE => Some(one_row!(0, 1, 1, Output(Bf16))),
        GDN_ONE_FP8 => Some(one_row!(1, 1, 1, Output(Fp8_143), Input(F32))),
        _ => None,
    }
}

/// The same of a step without drafts of the only lane.
pub(super) fn plain_one(guid: &str) -> Option<Program> {
    match guid {
        GDN_ONE => Some(one_row!(0, 1, 2, Output(Bf16))),
        GDN_ONE_FP8 => Some(one_row!(1, 1, 2, Output(Fp8_143), Input(F32))),
        _ => None,
    }
}

/// The recurrence in prompt tiles inside a chunk.
pub(super) const GDN_TILE_FILE: &str = "gdn_grid_tile_k16r2_gaudi2.o";
/// Positions of a chunk of the recurrence: its state moves once per chunk.
pub(super) const GDN_CHUNK: usize = 64;

/// Bit shift of the 7-bit `commit_rows` field (`0..=127`) in `sp_rp_first` (`cur0`).
pub(super) const RP_COMMIT_SHIFT: u32 = 24;
/// Maximum packed `commit_rows` matching the 64-row Direct replay ring.
pub(super) const RP_COMMIT_MAX: usize = 64;

/// Parse `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT` (`None` or `"1"` = on, `"0"` = off, else error).
// TODO(rusty-bends-overhaul): Reject unknown flag values instead of silently falling back.
pub(super) fn parse_prefill_commit(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        Some("0") => Ok(false),
        None | Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{PREFILL_COMMIT_ENV} expects 0 or 1, got {other:?}"
        )),
    }
}

fn prefill_commit_value() -> Result<Option<String>, String> {
    match std::env::var(PREFILL_COMMIT_ENV) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{PREFILL_COMMIT_ENV} must be valid UTF-8 (0 or 1)"))
        }
    }
}

/// Whether the prompt tiles of one-lane Qwen4 Direct commit their state.
pub fn prefill_commit_env() -> Result<bool, String> {
    parse_prefill_commit(prefill_commit_value()?.as_deref())
}

/// Whether somebody set the variable to 1. Only then may a start that cannot use it refuse it.
// TODO(rusty-bends-overhaul): an unset variable never refuses a start, a wrong value always does.
pub fn prefill_commit_asked() -> Result<bool, String> {
    let value = prefill_commit_value()?;
    Ok(value.is_some() && parse_prefill_commit(value.as_deref())?)
}

/// The widths whose tiles settle the lane under [`PREFILL_COMMIT_ENV`].
pub(super) const fn prefill_commit_width(rows: u64) -> bool {
    matches!(rows, 32 | 64)
}

pub(super) fn prompt_width(left: usize) -> usize {
    // Two 8-row passes cost less than one 32-row pass on a short tail.
    // A 32-row tile and one remaining pass also beat a padded 64-row
    // tile. Beyond 40 rows that tail would take at least two passes.
    // The smallest plan with a drafter context pass covers two rows.
    match left {
        1..=2 => 2,
        3..=4 => 4,
        5..=16 => 8,
        17..=40 => 32,
        _ => super::planner::RING as usize,
    }
}

/// The `sp_rp_first` word of a step: the rows of a prompt step that are the prompt's, 0 in a
/// verify step, whose accepted rows are known only behind it.
// TODO(rusty-bends-overhaul): `commit_rows <= step_rows <= 64`, and every bit but 24 to 30 is 0.
pub(super) fn encode_rp_control(commit_rows: usize, step_rows: usize) -> Result<i32, String> {
    if commit_rows > step_rows || commit_rows > RP_COMMIT_MAX {
        return Err(format!("prompt rows {commit_rows} of a step of {step_rows} rows"));
    }
    Ok(((commit_rows as u32) << RP_COMMIT_SHIFT) as i32)
}

/// Whether a step of `rows` rows at `cursor`, `valid` of them the prompt's (0: a verify step), is one
/// that the recurrence takes. The kernel goes through the chunks that a step touches by itself; a
/// tile wider than a chunk starts on an even one, whose state lies in slot 0, and holds whole ones.
// TODO(rusty-bends-overhaul): a tile above 64 rows starts on an even chunk, holds an even number of
// whole ones and no padding.
pub(super) fn chunk_step(cursor: usize, rows: usize, valid: usize) -> Result<(), String> {
    let fits = match rows {
        1..=16 => valid <= rows,
        32 | 64 => (1..=rows).contains(&valid),
        _ => rows > 64 && cursor.is_multiple_of(2 * GDN_CHUNK) && valid == rows && rows.is_multiple_of(2 * GDN_CHUNK),
    };
    fits.then_some(()).ok_or_else(|| format!("a step of {rows} rows ({valid} valid) at {cursor} does not fit the recurrence"))
}

/// Mirror of the fail-safe decode of `cur0` in the kernels that trim a padded tile.
/// A negative word or more rows than the step has mean that all rows count: 0.
#[cfg(test)]
pub(super) fn decode_rp_control(raw: i32, step_rows: usize) -> usize {
    let commit = (raw.max(0) as u32 >> RP_COMMIT_SHIFT) as usize;
    if commit <= step_rows { commit } else { 0 }
}

/// The boxes of the K/V copy. A power of two would leave a third of the cores idle in a wide tile.
pub(super) const fn gather_space(rows: u32) -> IndexSpace {
    let n = slices(rows);
    if rows > 64 { split([rows, n], [row_box(rows), n]) } else { boxes([rows, n], [(rows * n).div_ceil(24).next_power_of_two(), 1]) }
}

// Rank slices of the gather: 48 index points per pass, at most 24 per row.
pub(super) const fn slices(rows: u32) -> u32 {
    if rows < 2 {
        24
    } else {
        if rows > 48 {
            1
        } else {
            48 / rows
        }
    }
}

// GC scalar order and index spaces come from gdn_glue.cpp and st_glue.cpp
// (f32r). The rings hold `$ring` rows across every width sharing that layout.
// Outputs cover the rows of this step only.
macro_rules! width {
    ($rows:literal, $ring:literal) => {
        |guid: &str| -> Option<Program> {
            Some(match guid {
                // Flags: write each row's convolution checkpoint, skip the final state.
                "gaudium_gdn_prep" => program!(
                    "gdn_prepg_k16r2_gaudi2.o",
                    "a8cfdcaafcb5eeaa7152eb3389a6419b36934aec77b0f5e001ac3496c3453b2b8145777b4ed482e1ceebcdbb469bbcf5",
                    boxes([64, 1], [4, 1]), [$rows, 2 | 16],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [8192, 4],
                    Input(F32) => [8192, 3, $ring],
                    Input(F32) => [8192],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [8192, 3],
                    Output(F32) => [8192, 3, $rows],
                ),
                "gaudium_gdn_gate" => program!(
                    "gdn_gate_gaudi2.o",
                    "6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03",
                    ONE, [$rows],
                    Input(Bf16) => [128, $rows],
                    Input(F32) => [64],
                    Input(F32) => [64],
                    Output(F32) => [64, $rows],
                    Output(F32) => [64, $rows],
                ),
                // The recurrence on a chunk state. The word of `encode_rp_control` says how many rows of
                // a padded prompt step are the prompt's.
                "gaudium_gdn_grid" if $rows > 16 => program!(
                    GDN_TILE_FILE,
                    "2e6c9f0b9c7965338b6f7796eaa5a49a7e76151c9d72c564e8e7d839ded2452f55f87c06451225759cbd94c0098907ca",
                    boxes([16, 1], [1, 1]), [$rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [64, $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [128, 128, 32, 2],
                    Output(F32) => [64, 256, 16, 2],
                    Output(F32) => [64, 192, 32, 2],
                    Output(F32) => [128, 32, $rows],
                ),
                "gaudium_gdn_grid" => program!(
                    GDN_STEP_FILE,
                    GDN_STEP_PIN,
                    boxes([16, 1], [1, 1]), [$rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [64, $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [128, 128, 32, 2],
                    Output(F32) => [64, 256, 16, 2],
                    Output(F32) => [64, 192, 32, 2],
                    Output(F32) => [128, 32, $rows],
                ),
                GDN_ONE if $rows == 1 => one_row!(0, $ring, 2, Output(Bf16)),
                GDN_ONE_FP8 if $rows == 1 => one_row!(1, $ring, 2, Output(Fp8_143), Input(F32)),
                // TODO(rusty-bends-overhaul): the inverse RMS scratch has 32 entries.
                // Only the prompt build splits a full head into two such panels.
                "gaudium_gdn_post" if $rows >= 64 => program!(
                    "gdn_postdp_k16r2s_gaudi2.o",
                    "566784880c70c90f28ad5903c7d6aec886548da7e8adb46ad8da4ad6c7f689a91ae4b33db677f3e1f564c5941a3d3385",
                    boxes([32, 1], [2, 1]), [$rows, 1 << 10], // sigmoid gate
                    Input(F32) => [128, 32, $rows],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [128],
                    Output(Bf16) => [4096, $rows],
                ),
                // FP8 cast of the gated output for the W_o product. One point
                // owns a pair of value heads, one 256-lane FP8 store.
                "gaudium_gdn_post_fp8" => program!(
                    "gdn_postd_fp8_k16r2s_gaudi2.o",
                    "2fe01932c9249a8f578cc662f2445ca33b3a105594376d07fe2090f985e3b6eb671d09581572d264a0371b2db4aa4a8f",
                    boxes([16, 1], [1, 1]), [$rows, 1 << 10], // sigmoid gate
                    Input(F32) => [128, 32, $rows],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [128],
                    Input(F32) => [1],
                    Output(Fp8_143) => [4096, $rows],
                ),
                // One stream of one row per point.
                "gaudium_gdn_post" => program!(
                    "gdn_postd_k16r2s_gaudi2.o",
                    "69f218cdde89803062c96b190494495d834f1bf3d51359956d730e72117da8acb4891d32fcf505c6788812d4fc166bcb",
                    boxes([32, 1], [2, 1]), [$rows, 1 << 10], // sigmoid gate
                    Input(F32) => [128, 32, $rows],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [128],
                    Output(Bf16) => [4096, $rows],
                ),
                // One stream of one row per point.
                // TODO(rusty-bends-overhaul): box width keeps (4 / w) * (rows / h) <= 24 cores across all admitted widths.
                "gaudium_ple_gate" => program!(
                    "ple_gate_gaudi2.o",
                    "eff13bcb965110e7ebd0db86b5760dff9e6f047466e8baac1a5a26f2f952043011c1bf4cef5854624a1d68520b0130f6",
                    boxes([4, $rows], [if $rows >= 16 { 4 } else if $rows == 8 { 2 } else { 1 }, ($rows as u32).div_ceil(16)]), [2048, 0x3cb5_04f3], // HID, 1/sqrtf(HID)
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [2048, $rows],
                    Output(Bf16) => [8192, $rows],
                ),
                // Flag 1 writes the history after every row.
                "gaudium_ple_conv" => program!(
                    "ple_conv_gaudi2.o",
                    "420a65b3b8616e2a0bccba0620cbe3acb52dbcdb8587186986cd098a96945a19767acd0cef22cbc6295c521f73e323fd",
                    boxes([64, 1], [4, 1]), [$rows, 1],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [8192, $rows],
                    Input(F32) => [8192, 9, $ring],
                    Input(F32) => [8192, 4], // The four convolution taps have no replay dimension.
                    Input(I32) => [1],
                    Output(Bf16) => [8192, $rows],
                    Output(F32) => [8192, 9, $rows],
                    Output(F32) => [8192, 9],
                ),
                // Row t updates position cursor + t of each cache. Its rotary row lies the second
                // word of the cursor further on in the tables.
                "gaudium_attn_prep" => program!(
                    "attn_prepo_g2q8_gaudi2.o",
                    "af2d5568da5b30f60cde1d4876fc3f2767b898974e542a36a6a0048f2e35aec72fd774b2cee55ff897f7bd6a42e5439f",
                    boxes([18, 1], [1, 1]), [$rows, 0, 1, 4096],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [512, $rows],
                    Input(Bf16) => [512, $rows],
                    Input(F32) => [256],
                    Input(F32) => [256],
                    Input(F32) => [128, 4096 + PLACED],
                    Input(F32) => [128, 4096 + PLACED],
                    Input(I32) => [2],
                    Output(Bf16) => [256, 8 * $rows, 2],
                    Output(Bf16) => [256, 4096, 2],
                    Output(Bf16) => [256, 4096, 2],
                ),
                // One row per point. A block key reads the rows of this pass
                // from its input and older ones from the cache of earlier steps.
                "gaudium_qsa_prep" => program!(
                    "qsa_prepo_gaudi2.o",
                    "6ba074f4bcf70cbfa3301709b6ff607fb6da184e99320933560d88d1496adde7f4eb67f12fe02574d98c237b7c157a70",
                    boxes([$rows, 1], [($rows as u32).div_ceil(16), 1]), [0],
                    Input(Bf16) => [640, $rows],
                    Input(F32) => [128],
                    Input(F32) => [128],
                    Input(F32) => [128, 4096 + PLACED],
                    Input(F32) => [128, 4096 + PLACED],
                    Input(I32) => [2],
                    Output(Bf16) => [128, 4 * $rows],
                    Output(Bf16) => [128, 4096],
                    Output(Bf16) => [128, 1024],
                ),
                "gaudium_qsa_score" => program!(
                    "qsa_score_gaudi2.o",
                    "5168b19b96bb4a4c4c813c1a402b17f8ef99d5bd90e3fb1968a69d32ba0c8cbc35fce8746d06d06952a44f9f07f565eb",
                    split([1, $rows], [1, row_box($rows)]), [0, 0, 512],
                    Input(F32) => [1024, 4 * $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [1024, $rows],
                ),
                "gaudium_qsa_select" => program!(
                    "qsa_selectb_gaudi2.o",
                    "fd137745826482b5039e29cfc39c5d3b6a928762524f6ed01f86ca6dda639f28aae50c8759fcc0a60df59e44388653f7",
                    split([$rows, 1], [row_box($rows), 1]), [0, 0, 512],
                    Input(F32) => [1024, $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(I32) => [64, 2, $rows],
                    Output(I32) => [64, 1, $rows],
                ),
                // Each box holds a whole rank slice for one, two or four rows, or whole rows of a wide prompt tile.
                "gaudium_qsa_gather" => program!(
                    "qsa_gather_gaudi2.o",
                    "a623d324db52d974fd99809fca86ea24a5b3a727005d6c84a5692d52a00b72ff40cd585b851d7b6047a359dde3e991b4",
                    gather_space($rows),
                    [$rows, 0, 512, slices($rows), 12],
                    Input(Bf16) => [256, 8 * $rows, 2],
                    Input(Bf16) => [256, 4096, 2],
                    Input(Bf16) => [256, 4096, 2],
                    Input(I32) => [64, 1, $rows],
                    Input(I32) => [1],
                    Output(Bf16) => [256, 8, 2 * $rows],
                    Output(Bf16) => [256, 2176, 2 * $rows],
                    Output(Bf16) => (const { [256 * beside($rows), 2176, 2 * $rows / beside($rows)] }),
                ),
                "gaudium_qsa_sp_softmax" => program!(
                    "qsa_sp_softmax_gaudi2.o",
                    "3e0f641edc9e3b7618d6474eed70afe5b2ea58ea8add36687aefc22fc8c5f7277f1be290a726361ba370e52475bc30f0",
                    split([16 * $rows, 1], [(16 * $rows as u32).div_ceil(row_boxes($rows)), 1]), [$rows, 0, 512],
                    Input(F32) => [2176, 8, 2 * $rows],
                    Input(I32) => [1],
                    Output(Bf16) => [2176, 8, 2 * $rows],
                    Output(F32) => [64, 2, 8, 2 * $rows],
                ),
                "gaudium_qsa_sp_out" => program!(
                    "qsa_sp_out_gaudi2.o",
                    "961747b6eb6d55ff62f9098bb49c8e50a119f0ba31251bed086c6005da892ae1244724d7a41694f49ad6b397404cfb5d",
                    split([8 * $rows, 2], [(8 * $rows as u32).div_ceil(row_boxes($rows) / 2), 1]), [$rows, 0, 0],
                    Input(F32) => (const { [256 * beside($rows), 8 * beside($rows), 2 * $rows / beside($rows)] }),
                    Input(F32) => [64, 2, 8, 2 * $rows],
                    Input(I32) => [1],
                    Output(F32) => [256, 8 * $rows, 2],
                ),
                "gaudium_attn_post_f32" => program!(
                    "attn_post_f32_g2q8_gaudi2.o",
                    "cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1",
                    boxes([16, 1], [1, 1]), [$rows],
                    Input(F32) => [256, 8 * $rows, 2],
                    Input(Bf16) => [8192, $rows],
                    Output(Bf16) => [4096, $rows],
                ),
                // The same gate with the FP8 cast of the W_o input.
                "gaudium_attn_post_f32_fp8" => program!(
                    "attn_post_f32_fp8_g2q8_gaudi2.o",
                    "7c22b739c0d5bbe52d206467f2f8931bd85ccc4834862a6b083433cbe1c2ceb6a0486f0c1cf1b093d1cf1bdcc3829dbd",
                    boxes([16, 1], [1, 1]), [$rows],
                    Input(F32) => [256, 8 * $rows, 2],
                    Input(Bf16) => [8192, $rows],
                    Input(F32) => [1],
                    Output(Fp8_143) => [4096, $rows],
                ),
                // Chain acceptance: the row of the last accepted token, the
                // next cursor, the emitted ids and the unused leaf fix-up.
                "gaudium_accept_t" => program!(
                    "accept_t_gaudi2.o",
                    "4687379d1cd6af4690daef8586c17d6ff0b80c1361271578cd08f372f8a611dd455ca9ef7d205924a193a68c2db89d45",
                    ONE, [],
                    Input(I32) => [$rows],
                    Input(I32) => [1, $rows],
                    Input(I32) => [1],
                    Input(I32) => [$rows],
                    Input(I32) => [$rows],
                    Output(I32) => [1],
                    Output(I32) => [1],
                    Output(I32) => [$rows],
                    Output(I32) => [2],
                ),
                _ => return None,
            })
        }
    };
}

/// K/V heads whose gathered values lie side by side, so that one product takes them: both of a row in
/// a wide prompt tile, whose one-row products of 256 columns would each leave half of the matrix
/// engine idle, and one in every other step. The builds of [`super::wide_prompt`] write and read this order.
// TODO(rusty-bends-overhaul): both orders hold every value of the two heads once, in as many bytes.
pub(super) const fn beside(rows: u32) -> u32 {
    if rows > 64 { 2 } else { 1 }
}

macro_rules! wide_kernels {
    ($($rows:literal),+) => {
        /// These programs have no dependency on the 64-entry replay ring.
        /// TODO(rusty-bends-overhaul): never admit acceptance or per-row state writes here.
        pub(super) fn wide_prompt_kernel(guid: &str, rows: u64) -> Option<Program> {
            match guid {
                "gaudium_gdn_gate"
                | "gaudium_gdn_post"
                | "gaudium_gdn_post_fp8"
                | "gaudium_ple_gate"
                | "gaudium_attn_prep"
                | "gaudium_qsa_prep"
                | "gaudium_qsa_score"
                | "gaudium_qsa_select"
                | "gaudium_qsa_gather"
                | "gaudium_qsa_sp_softmax"
                | "gaudium_qsa_sp_out"
                | "gaudium_attn_post_f32"
                | "gaudium_attn_post_f32_fp8" => match rows {
                    $($rows => width!($rows, 64)(guid),)+
                    _ => None,
                },
                _ => None,
            }
        }
    };
}
super::wide_prompt::wide_widths!(wide_kernels);

/// The pinned program of a sequence node in a step of `rows` packed rows
/// (64-row single-lane replay ring).
// TODO(rusty-bends-overhaul): Only the planned widths have a contract, and each
// one names the row count in its scalars and in every row-shaped view.
pub(super) fn contract(guid: &str, rows: u64) -> Option<Program> {
    contract_ring(guid, rows, 64)
}

/// The pinned program of a replay-form sequence node with `rows` step rows and
/// a `ring`-row checkpoint/replay ring (`ring = 64` for single-lane replay,
/// `ring = 4` for two-slot B=2 K=3 / 1-row verification).
// TODO(rusty-bends-overhaul): Ring extent is checked on `cs_in` and `ps_in`; every unsupported
// `(ring, rows)` pair fails closed.
pub(super) fn contract_ring(guid: &str, rows: u64, ring: u64) -> Option<Program> {
    match (ring, rows) {
        (64, 1) => width!(1, 64)(guid),
        (64, 2) => width!(2, 64)(guid),
        (64, 4) => width!(4, 64)(guid),
        (64, 8) => width!(8, 64)(guid),
        (64, 16) => width!(16, 64)(guid),
        (64, 32) => width!(32, 64)(guid),
        (64, 64) => width!(64, 64)(guid),
        (4, 1) => width!(1, 4)(guid),
        (4, 4) => width!(4, 4)(guid),
        _ => None,
    }
}

const CHUNK: u32 = 4096;
/// Rows of the rotary tables behind the context's own.
pub(super) const PLACED: u32 = super::planner::PLACED_SLOTS as u32;
// Four tokens per indexer block.
const BLOCKS: u32 = CHUNK / 4;
const MAX_CHUNKS: u32 = 256;

/// The score grid of `rows` packed rows over `chunks` KV chunks. A point
/// scores the 1024 blocks of one chunk for one row.
// TODO(rusty-bends-overhaul): The boxes cover every (chunk, row) point once
// in a single round of at most 24. Only the last box of the chunk axis is short.
pub(super) fn score_space(chunks: u32, rows: u32) -> IndexSpace {
    let height = row_box(rows);
    let columns = 24 / rows.div_ceil(height);
    IndexSpace {
        grid: [chunks, rows, 1, 1, 1],
        box_size: [chunks.div_ceil(columns), height, 1, 1, 1],
        ..ONE
    }
}

/// The score sums on products that lie in planes ([`super::planner::RowsPlan::score_planes`]).
pub(super) const SCORE_PLANES: &str = "qsa_scorep_gaudi2.o";
const SCORE_PLANES_TEXT: [u8; 48] = super::abi::pin("3f811edbaeb3c6369c2b5314c54ee8c28503cb6972b87c259de3bf43e2a40fff2d96aa59afa6747f53e50c012d21eb50");

/// The score program `p` of a step, reading planes.
pub(super) fn score_planes(p: Program) -> Program {
    Program { file: SCORE_PLANES, spec: KernelSpec { text_sha384: SCORE_PLANES_TEXT, validate: planes_fit, ..p.spec }, ..p }
}

// TODO(rusty-bends-overhaul): the planes hold four head rows for every row of the sums, each plane
// whole, and the sums start each row of a tensor that is never narrower than the planes together.
fn planes_fit(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [products, _, _, sums] = args else { return Err(PacketError::Job) };
    let ([columns, _, planes, ..], [whole, rows, ..]) = (products.size, sums.size);
    let chunks = (planes.checked_mul(columns / BLOCKS)).filter(|n| (1..=MAX_CHUNKS).contains(n)).ok_or(PacketError::Job)?;
    let fits = columns == super::planner::INDEX_COLUMNS
        && whole.is_multiple_of(BLOCKS)
        && (chunks..=MAX_CHUNKS).contains(&(whole / BLOCKS))
        && rows > 0;
    if !fits || scalars != [0, 0, 512] || *space != score_space(chunks, rows) {
        return Err(PacketError::Job);
    }
    views(args, &[Input(F32), Input(I32), Input(I32), Output(F32)], &[&[columns, 4 * rows, planes], &[1], &[1], &[whole, rows]])
}

/// The attention kernels whose views follow the context.
#[derive(Clone, Copy)]
enum Chunked {
    Prep,
    Index,
    Score,
    Select,
    Gather,
}

impl Chunked {
    fn of(guid: &str) -> Option<Self> {
        Some(match guid {
            "gaudium_attn_prep" => Self::Prep,
            "gaudium_qsa_prep" => Self::Index,
            "gaudium_qsa_score" => Self::Score,
            "gaudium_qsa_select" => Self::Select,
            "gaudium_qsa_gather" => Self::Gather,
            _ => return None,
        })
    }

    fn guid(self) -> &'static str {
        match self {
            Self::Prep => "gaudium_attn_prep",
            Self::Index => "gaudium_qsa_prep",
            Self::Score => "gaudium_qsa_score",
            Self::Select => "gaudium_qsa_select",
            Self::Gather => "gaudium_qsa_gather",
        }
    }

    // The K cache, the indexer key cache or the block scores name the chunks.
    fn chunks(self, args: &[Tensor]) -> Option<u32> {
        let (index, axis, units) = match self {
            Self::Prep => (9, 2, 2),
            Self::Index => (7, 1, CHUNK),
            Self::Score | Self::Select => (0, 0, BLOCKS),
            Self::Gather => (1, 2, 2),
        };
        let extent = args.get(index)?.size[axis];
        let chunks = extent / units;
        (extent.is_multiple_of(units) && (1..=MAX_CHUNKS).contains(&chunks)).then_some(chunks)
    }
}

/// The operand `name` of a kernel that takes its rotary rows from where the cursor says: a table with
/// the rows of pictures behind it, or both words of a cursor. `None`: as the graph has it.
// TODO(rusty-bends-overhaul): no other kernel sees the second word or the rows behind a table.
pub(super) fn placed(guid: &str, name: &str, b: &super::planner::RowsBindings<'_>, parity: bool) -> super::resident::Result<Option<Tensor>> {
    use super::planner::{is_cursor, CURSOR_WORDS, ROPE_ROW};
    if !matches!(guid, "gaudium_attn_prep" | "gaudium_qsa_prep") {
        return Ok(None);
    }
    Ok(match name {
        "rope_c" | "rope_s" => {
            let table = b.table(name)?;
            Some(Tensor::dense(table, &[128, u32::try_from(table.bytes() / ROPE_ROW)?])?)
        }
        _ if is_cursor(name) => Some(Tensor::dense(b.cursor(name, parity)?, &[CURSOR_WORDS as u32])?),
        _ => None,
    })
}

/// Whether the arguments of a replay kernel span exactly `max_ctx` positions.
/// A kernel without cache-shaped views spans any context.
// TODO(rusty-bends-overhaul): a validator can only see its arguments. The
// lowering also holds them to the context of its plan.
pub(super) fn spans(guid: &str, args: &[Tensor], max_ctx: u64) -> bool {
    Chunked::of(guid).is_none_or(|op| {
        op.chunks(args)
            .is_some_and(|chunks| u64::from(chunks) * u64::from(CHUNK) == max_ctx)
    })
}

// TODO(rusty-bends-overhaul): Each view is exactly dense, aligned and of its
// operand's element size. Score and select bind one cursor to both words.
fn views(args: &[Tensor], operands: &[Operand], dims: &[&[u32]]) -> Result<(), PacketError> {
    if args.len() != operands.len() || args.len() != dims.len() {
        return Err(PacketError::Job);
    }
    for ((arg, op), dims) in args.iter().zip(operands).zip(dims) {
        let bytes = match op {
            Input(Fp8_143) | Output(Fp8_143) => 1,
            Input(Bf16) | Output(Bf16) => 2,
            Input(I32 | F32) | Output(I32 | F32) => 4,
            _ => return Err(PacketError::Job),
        };
        if !arg.buffer.address().is_multiple_of(CACHE_LINE)
            || *arg != Tensor::dense(arg.buffer, dims)?
            || arg.buffer.bytes() != bytes * dims.iter().copied().map(u64::from).product::<u64>()
        {
            return Err(PacketError::Job);
        }
    }
    if matches!(operands, [Input(F32), Input(I32), Input(I32), ..]) && args[1] != args[2] {
        return Err(PacketError::Job);
    }
    Ok(())
}

// The SDK takes a plain function pointer, so the chunk count comes from one
// cache-shaped argument and every other view must agree with it. The query
// block stays compact (attn_prep scalar word 2 is one chunk): the kernels
// find the cache chunk from the cursor. Only the caches, the rotary tables,
// the block scores and the selection masks grow.
// TODO(rusty-bends-overhaul): The pinned scalars and grids are those of the
// one-chunk contract, except the score grid, which covers every chunk once.
fn chunked<const R: u32>(
    op: Chunked,
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    use Chunked::*;
    let chunks = op.chunks(args).ok_or(PacketError::Job)?;
    let pinned = contract(op.guid(), R.into()).ok_or(PacketError::Job)?;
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
    let rope = &[128, ctx + PLACED][..];
    let cache = &[256, CHUNK, 2 * chunks][..];
    let query = &[256, 8 * R, 2][..];
    let bitmap = &[64, blocks.div_ceil(2048), R][..];
    let gathered = &[256, 2176, 2 * R][..];
    let check = |dims: &[&[u32]]| views(args, pinned.spec.operands, dims);
    match op {
        Prep => check(&[
            &[8192, R],
            &[512, R],
            &[512, R],
            &[256],
            &[256],
            rope,
            rope,
            &[2],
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
            &[2],
            &[128, 4 * R],
            &[128, ctx],
            &[128, blocks],
        ]),
        // (a front of the context has its sums where the selection reads those of the whole)
        // TODO(rusty-bends-overhaul): the sums start each row of a tensor that is never narrower
        // than the products.
        Score => {
            let whole = args.get(3).map_or(0, |sums| sums.size[0]);
            if !whole.is_multiple_of(BLOCKS) || !(chunks..=MAX_CHUNKS).contains(&(whole / BLOCKS)) {
                return Err(PacketError::Job);
            }
            check(&[&[blocks, 4 * R], &[1], &[1], &[whole, R]])
        }
        Select => check(&[
            &[blocks, R],
            &[1],
            &[1],
            &[64, ctx / 2048, R],
            bitmap,
        ]),
        Gather => check(&[
            query,
            cache,
            cache,
            bitmap,
            &[1],
            &[256, 8, 2 * R],
            gathered,
            &[256 * beside(R), 2176, 2 * R / beside(R)],
        ]),
    }
}

fn extend<const R: u32>(guid: &str, chunks: u32, mut p: Program) -> Program {
    use Chunked::*;
    let Some(op) = Chunked::of(guid) else {
        return p;
    };
    p.spec.validate = match op {
        Prep => |a, s, g| chunked::<R>(Prep, a, s, g),
        Index => |a, s, g| chunked::<R>(Index, a, s, g),
        Score => {
            p.space = score_space(chunks, R);
            |a, s, g| chunked::<R>(Score, a, s, g)
        }
        Select => |a, s, g| chunked::<R>(Select, a, s, g),
        Gather => |a, s, g| chunked::<R>(Gather, a, s, g),
    };
    p
}

/// The pinned program of a sequence node in a step of `rows` packed rows
/// over `max_ctx` positions. One chunk is exactly [`contract`]. More chunks
/// keep every object, pin and scalar word and widen the cache-shaped views.
// TODO(rusty-bends-overhaul): Only whole chunks within the selection
// kernel's block range have a contract.
pub(super) fn contract_ctx(guid: &str, rows: u64, max_ctx: u64) -> Option<Program> {
    let chunks = u32::try_from(max_ctx / u64::from(CHUNK)).ok()?;
    if !max_ctx.is_multiple_of(u64::from(CHUNK)) || !(1..=MAX_CHUNKS).contains(&chunks) {
        return None;
    }
    let p = contract(guid, rows)?;
    if chunks == 1 {
        return Some(p);
    }
    Some(match rows {
        1 => extend::<1>(guid, chunks, p),
        2 => extend::<2>(guid, chunks, p),
        4 => extend::<4>(guid, chunks, p),
        8 => extend::<8>(guid, chunks, p),
        16 => extend::<16>(guid, chunks, p),
        32 => extend::<32>(guid, chunks, p),
        64 => extend::<64>(guid, chunks, p),
        _ => return None,
    })
}

#[cfg(test)]
pub(super) mod tests;

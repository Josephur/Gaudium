//! Qwen4-35B-A3B, 1, 2, 4, 8, 32 or 64 BF16 rows in the replay form, one
//! 4096-token KV chunk. The sequence kernels are the objects of the one-row
//! path with the row count as scalar word 0, except the recurrence
//! (`gaudium_gdn_f32r`), chain accept and the 64-row post kernel.
//! Slots follow graphs.rs.
//!
//! The owner keeps `cursor + rows <= 4096`, `a_in` below the previous
//! step's row count and `sp_rp_first` at the cursor of the first replay
//! step. It alternates the state parity once per step and keeps the four
//! attention caches live. Tensor descriptors cannot check data.
use super::{abi::program, experts::ONE, Program};
use g2cf_exec::tpc::{
    Element::{Bf16, F32, I32},
    IndexSpace,
    Operand::{Input, Output},
};

// TODO(rusty-bends-overhaul): Whole boxes cover every point once in a single SDK round.
pub(super) const fn boxes([x, y]: [u32; 2], [w, h]: [u32; 2]) -> IndexSpace {
    assert!(w > 0 && h > 0 && x.is_multiple_of(w) && y.is_multiple_of(h));
    assert!((x / w) * (y / h) <= 24);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [w, h, 1, 1, 1],
        ..ONE
    }
}

// Rank slices of the gather: 48 index points per pass, at most 24 per row.
const fn slices(rows: u32) -> u32 {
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
// (f32r). The rings hold 64 rows at every width. Outputs cover the rows
// of this step only.
macro_rules! width {
    ($rows:literal) => {
        |guid: &str| -> Option<Program> {
            Some(match guid {
                // Flags: write each row's convolution checkpoint, skip the final state.
                "gaudium_gdn_prep" => program!(
                    "gdn_prepsd_k16r2_gaudi2.o",
                    "07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4",
                    boxes([64, 1], [4, 1]), [$rows, 2 | 16],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [8192, 4],
                    Input(F32) => [8192, 3, 64],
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
                // Slot, cursor and first cursor select the replayed ring rows:
                // none at the first cursor, otherwise rows 0..=slot. The base
                // state is stored once, before this step's rows.
                "gaudium_gdn_f32r" => program!(
                    "gdn_f32r_gaudi2.o",
                    "8a82c40d7f92b99648dff28d657efe46e450a4b1091159017d6cb8c57ba182087481f647eec859729fbc28343befd19b",
                    boxes([32, 1], [2, 1]), [$rows, 0],
                    Input(F32) => [64, 256, 32],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [128, 32, 64],
                    Input(F32) => [64, 8, 32, 64],
                    Input(F32) => [64, 64],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [64, 256, 32],
                    Output(F32) => [64, 8, 32, $rows],
                ),
                // TODO(rusty-bends-overhaul): the inverse RMS scratch has 32 entries.
                // Only the prompt build splits a full head into two such panels.
                "gaudium_gdn_post" if $rows == 64 => program!(
                    "gdn_postdp_k16r2s_gaudi2.o",
                    "d97bb140807e126f0216296389550e8299ec1b4e4a15046e50a042dd97f38f94236c5415f73086c28b4e44ec2b35f6a3",
                    boxes([32, 1], [2, 1]), [$rows, 1 << 10], // sigmoid gate
                    Input(F32) => [128, 32, $rows],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [128],
                    Output(Bf16) => [4096, $rows],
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
                "gaudium_ple_gate" => program!(
                    "ple_gate_gaudi2.o",
                    "eff13bcb965110e7ebd0db86b5760dff9e6f047466e8baac1a5a26f2f952043011c1bf4cef5854624a1d68520b0130f6",
                    boxes([4, $rows], [if $rows>=32 {4} else if $rows==8 {2} else {1}, ($rows as u32).div_ceil(16)]), [2048, 0x3cb5_04f3], // HID, 1/sqrtf(HID)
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
                    Input(F32) => [8192, 9, 64],
                    Input(F32) => [8192, 4], // The four convolution taps have no replay dimension.
                    Input(I32) => [1],
                    Output(Bf16) => [8192, $rows],
                    Output(F32) => [8192, 9, $rows],
                    Output(F32) => [8192, 9],
                ),
                // Row t updates position cursor + t of each cache.
                "gaudium_attn_prep" => program!(
                    "attn_prep_g2q8_gaudi2.o",
                    "b0aee66178ded6d4ce0f48772a9747e5ecc51ee9afb01a4c52a562fa771d1259d706b27eceef6c7fa65e94a7723ee6ee",
                    boxes([18, 1], [1, 1]), [$rows, 0, 1, 4096],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [512, $rows],
                    Input(Bf16) => [512, $rows],
                    Input(F32) => [256],
                    Input(F32) => [256],
                    Input(F32) => [128, 4096],
                    Input(F32) => [128, 4096],
                    Input(I32) => [1],
                    Output(Bf16) => [256, 8 * $rows, 2],
                    Output(Bf16) => [256, 4096, 2],
                    Output(Bf16) => [256, 4096, 2],
                ),
                // One row per point. A block key reads the rows of this pass
                // from its input and older ones from the cache of earlier steps.
                "gaudium_qsa_prep" => program!(
                    "qsa_prep_gaudi2.o",
                    "75bcff449f9a8487c5eb6823abefc3ba359e476ec76d7bbb3bcdcd2575148eca3619fb46f2515dfff7a143ff6b0e9e7a",
                    boxes([$rows, 1], [($rows as u32).div_ceil(16), 1]), [0],
                    Input(Bf16) => [640, $rows],
                    Input(F32) => [128],
                    Input(F32) => [128],
                    Input(F32) => [128, 4096],
                    Input(F32) => [128, 4096],
                    Input(I32) => [1],
                    Output(Bf16) => [128, 4 * $rows],
                    Output(Bf16) => [128, 4096],
                    Output(Bf16) => [128, 1024],
                ),
                "gaudium_qsa_score" => program!(
                    "qsa_score_gaudi2.o",
                    "1696a72d95a419567cabd8a74a42dacde2a4e58bb70769f753f32ee83c077f51ebc223a3221c52974df4ce6abc81b165",
                    boxes([1, $rows], [1, ($rows as u32).div_ceil(16)]), [0, 0, 512],
                    Input(F32) => [1024, 4 * $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [1024, $rows],
                ),
                "gaudium_qsa_select" => program!(
                    "qsa_selectb_gaudi2.o",
                    "10f92e20150c98c988c8752c6e6197846af6f52683fda81cd1442825e4f09af3c38ac7aacc83936aa735bfc6c6ed6b4d",
                    boxes([$rows, 1], [($rows as u32).div_ceil(16), 1]), [0, 0, 512],
                    Input(F32) => [1024, $rows],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(I32) => [64, 2, $rows],
                    Output(I32) => [64, 1, $rows],
                ),
                // Each box holds a whole rank slice for one, two or four rows.
                "gaudium_qsa_gather" => program!(
                    "qsa_gather_gaudi2.o",
                    "a623d324db52d974fd99809fca86ea24a5b3a727005d6c84a5692d52a00b72ff40cd585b851d7b6047a359dde3e991b4",
                    boxes([$rows, slices($rows)], [($rows * slices($rows)).div_ceil(24).next_power_of_two(), 1]),
                    [$rows, 0, 512, slices($rows), 12],
                    Input(Bf16) => [256, 8 * $rows, 2],
                    Input(Bf16) => [256, 4096, 2],
                    Input(Bf16) => [256, 4096, 2],
                    Input(I32) => [64, 1, $rows],
                    Input(I32) => [1],
                    Output(Bf16) => [256, 8, 2 * $rows],
                    Output(Bf16) => [256, 2176, 2 * $rows],
                    Output(Bf16) => [256, 2176, 2 * $rows],
                ),
                "gaudium_qsa_sp_softmax" => program!(
                    "qsa_sp_softmax_gaudi2.o",
                    "3e0f641edc9e3b7618d6474eed70afe5b2ea58ea8add36687aefc22fc8c5f7277f1be290a726361ba370e52475bc30f0",
                    boxes([16 * $rows, 1], [$rows, 1]), [$rows, 0, 512],
                    Input(F32) => [2176, 8, 2 * $rows],
                    Input(I32) => [1],
                    Output(Bf16) => [2176, 8, 2 * $rows],
                    Output(F32) => [64, 2, 8, 2 * $rows],
                ),
                "gaudium_qsa_sp_out" => program!(
                    "qsa_sp_out_gaudi2.o",
                    "961747b6eb6d55ff62f9098bb49c8e50a119f0ba31251bed086c6005da892ae1244724d7a41694f49ad6b397404cfb5d",
                    boxes([8 * $rows, 2], [$rows, 1]), [$rows, 0, 0],
                    Input(F32) => [256, 8, 2 * $rows],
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

/// The pinned program of a sequence node in a step of `rows` packed rows.
// TODO(rusty-bends-overhaul): Only the planned widths have a contract, and each
// one names the row count in its scalars and in every row-shaped view.
pub(super) fn contract(guid: &str, rows: u64) -> Option<Program> {
    match rows {
        1 => width!(1)(guid),
        2 => width!(2)(guid),
        4 => width!(4)(guid),
        8 => width!(8)(guid),
        32 => width!(32)(guid),
        64 => width!(64)(guid),
        _ => None,
    }
}

#[cfg(test)]
mod tests;

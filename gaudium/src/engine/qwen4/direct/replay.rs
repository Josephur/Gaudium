//! Qwen4-35B-A3B, 1, 2, 4, 8, 32 or 64 BF16 rows in the replay form, over
//! 1 through 256 KV chunks of 4096 tokens. The sequence kernels are the
//! objects of the one-row path with the row count as scalar word 0, except
//! the recurrence (`gaudium_gdn_f32r`), chain accept and the 64-row post
//! kernel. Slots follow graphs.rs.
//!
//! The owner keeps `cursor + rows <= context`, `a_in` below the previous
//! step's row count and `sp_rp_first` at the cursor of the first replay
//! step. It alternates the state parity once per step and keeps the four
//! attention caches live. Tensor descriptors cannot check data.
use super::{abi::program, experts::ONE, Program};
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

/// Opt-in environment variable enabling exact Direct T32/T64 prefill GDN state commit
/// (`direct_gdn_f32rc_gaudi2.o`). The default keeps the original replay contract.
pub(crate) const PREFILL_COMMIT_ENV: &str = "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT";
/// The ordinary recurrence: stores the state before the step, the next step replays its rows.
pub(super) const GDN_F32R_FILE: &str = "gdn_f32r_gaudi2.o";
/// Dedicated T32/T64 prefill-commit kernel object (preserves `gdn_f32r_gaudi2.o` and its pin).
pub(super) const GDN_F32RC_FILE: &str = "direct_gdn_f32rc_gaudi2.o";
pub(super) const GDN_F32RC_PIN: &str = "a67a658dfbf2f42a4bf41935f84b9dff740e0ab295a099c9b973c712610c6e7970a14ed1a7b65010ba1b2bca7c55aa9e";

/// The commit build of the block recurrence (`wide_prompt::block_gdn`), for the same tiles.
pub(super) const GDN_F32BC_FILE: &str = "direct_gdn_f32bc_gaudi2.o";
/// Its contract. No graph names it: [`contract_as`] binds it to a `gaudium_gdn_f32r` node.
const GDN_F32BC: &str = "gaudium_gdn_f32bc";

/// Bit mask of the 24-bit `first_cursor` field in `sp_rp_first` (`cur0`).
pub(super) const RP_FIRST_MASK: u32 = 0x00FF_FFFF;
/// Bit shift of the 7-bit `commit_rows` field (`0..=127`) in `sp_rp_first` (`cur0`).
pub(super) const RP_COMMIT_SHIFT: u32 = 24;
/// Maximum packed `commit_rows` matching the 64-row Direct replay ring.
pub(super) const RP_COMMIT_MAX: usize = 64;

/// Parse `GAUDIUM_Q4_DIRECT_PREFILL_COMMIT` (`None` or `"0"` = off, `"1"` = on, else error).
// TODO(rusty-bends-overhaul): Reject unknown flag values instead of silently falling back.
pub(super) fn parse_prefill_commit(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{PREFILL_COMMIT_ENV} expects 0 or 1, got {other:?}"
        )),
    }
}

pub fn prefill_commit_env() -> Result<bool, String> {
    match std::env::var(PREFILL_COMMIT_ENV) {
        Ok(v) => parse_prefill_commit(Some(&v)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{PREFILL_COMMIT_ENV} must be valid UTF-8 (0 or 1)"))
        }
    }
}

/// Only the wide prompt panels (`T=32` and `T=64`) use a commit build of the recurrence.
/// `T=1, 2, 4, 8` stay on unmodified `gdn_f32r_gaudi2.o` to preserve decode/speculative pins.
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

/// Encode `(first_cursor, commit_rows)` into the `sp_rp_first` (`i32`) control word.
///
/// - `commit_rows == 0` produces plain `first_cursor as i32` (100% compatible with unmodified
///   `gdn_f32r_gaudi2.o` and zero-reset state).
/// - `1 <= commit_rows <= step_rows` is permitted only on commit-capable `T=32`/`T=64` widths
///   and packs `(commit_rows << 24) | first_cursor` with bit 31 strictly zero.
// TODO(rusty-bends-overhaul): `first_cursor <= 0x00FF_FFFF`, `commit_rows <= step_rows <= 64`,
// bit 31 is always 0, and non-commit widths only ever receive plain `commit_rows == 0`.
pub(super) fn encode_rp_control(
    first_cursor: usize,
    commit_rows: usize,
    step_rows: usize,
    commit_capable: bool,
) -> Result<i32, String> {
    if first_cursor > RP_FIRST_MASK as usize {
        return Err(format!(
            "sp_rp_first cursor {first_cursor} exceeds 24-bit limit"
        ));
    }
    if commit_rows == 0 {
        return Ok(first_cursor as i32);
    }
    if !commit_capable || !prefill_commit_width(step_rows as u64) {
        return Err(format!(
            "prefill GDN commit requested on non-commit width T={step_rows} (capable={commit_capable})"
        ));
    }
    if commit_rows > step_rows || commit_rows > RP_COMMIT_MAX {
        return Err(format!(
            "prefill GDN commit_rows {commit_rows} out of range 1..={step_rows}"
        ));
    }
    let word = ((commit_rows as u32) << RP_COMMIT_SHIFT) | (first_cursor as u32);
    debug_assert_eq!(word & 0x8000_0000, 0);
    Ok(word as i32)
}

/// Mirror of the `DIRECT_PREFILL_COMMIT` variant's fail-safe `cur0` scalar decode.
/// Returns `(first_cursor, commit_rows)`. Any negative word or `commit_rows > step_rows`
/// falls back to `commit_rows = 0` without masking a negative cursor into a false match.
#[cfg(test)]
pub(super) fn decode_rp_control(raw: i32, step_rows: usize) -> (i32, usize) {
    if raw < 0 {
        return (raw, 0);
    }
    let u = raw as u32;
    let first = (u & RP_FIRST_MASK) as i32;
    let commit = ((u >> RP_COMMIT_SHIFT) & 0x7F) as usize;
    let commit_n = if commit > 0 && commit <= step_rows {
        commit
    } else {
        0
    };
    (first, commit_n)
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
// (f32r). The rings hold `$ring` rows across every width sharing that layout.
// Outputs cover the rows of this step only.
macro_rules! width {
    ($rows:literal, $ring:literal) => {
        |guid: &str| -> Option<Program> {
            Some(match guid {
                // Flags: write each row's convolution checkpoint, skip the final state.
                "gaudium_gdn_prep" => program!(
                    "gdn_prepsd_k16r2_gaudi2.o",
                    "07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4",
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
                    Input(F32) => [128, 32, $ring],
                    Input(F32) => [64, 8, 32, $ring],
                    Input(F32) => [64, $ring],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [64, 256, 32],
                    Output(F32) => [64, 8, 32, $rows],
                ),
                // The commit build of the block recurrence: the operands of gaudium_gdn_f32r.
                GDN_F32BC => program!(
                    "direct_gdn_f32bc_gaudi2.o",
                    "2941101913cfedc5eef84e04b6c6f20cbd266245883ff5309d52611fcf9d533fb380bb4021701268d020f1871defb627",
                    super::wide_prompt::GDN_F32B_SPACE, [$rows, 0],
                    Input(F32) => [64, 256, 32],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [128, 32, $ring],
                    Input(F32) => [64, 8, 32, $ring],
                    Input(F32) => [64, $ring],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [64, 256, 32],
                    Output(F32) => [64, 8, 32, $rows],
                ),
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
// TODO(rusty-bends-overhaul): Ring extent is checked on `cs_in`, `ps_in`, and
// the three GDN replay ring inputs (`rpk_in`, `rpd_in`, `rpg_in`); every
// unsupported `(ring, rows)` pair fails closed.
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
const SCORE_PLANES_TEXT: [u8; 48] = super::abi::pin("d146905dc63e81d61f70152da90e3030ddd57e5a63be413b924c801b8e44b4f91c3ffecbdb9589f7f0201b5fb5ccb41c");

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
    let rope = &[128, ctx][..];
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
            gathered,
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
/// `prefill_commit` selects the commit build of the recurrence as in [`contract_with_mode`].
// TODO(rusty-bends-overhaul): Only whole chunks within the selection
// kernel's block range have a contract.
pub(super) fn contract_ctx(guid: &str, rows: u64, max_ctx: u64, prefill_commit: bool) -> Option<Program> {
    let chunks = u32::try_from(max_ctx / u64::from(CHUNK)).ok()?;
    if !max_ctx.is_multiple_of(u64::from(CHUNK)) || !(1..=MAX_CHUNKS).contains(&chunks) {
        return None;
    }
    let p = contract_with_mode(guid, rows, prefill_commit)?;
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

// All builds have the same operands and scalar arguments. The pins of the
// commit builds authorize interpretation of the packed cursor on wide tiles.
// TODO(rusty-bends-overhaul): no other program receives a packed cursor.
pub(super) fn contract_with_mode(guid: &str, rows: u64, prefill_commit: bool) -> Option<Program> {
    let commit = prefill_commit && prefill_commit_width(rows) && guid == "gaudium_gdn_f32r";
    let block = commit && super::wide_prompt::block_gdn()?;
    contract_as(guid, rows, commit, block)
}

// TODO(rusty-bends-overhaul): the block form is bound only to a tile that commits its state.
fn contract_as(guid: &str, rows: u64, commit: bool, block: bool) -> Option<Program> {
    if block {
        return commit.then(|| contract(GDN_F32BC, rows))?;
    }
    let mut p = contract(guid, rows)?;
    if commit {
        p.file = GDN_F32RC_FILE;
        p.spec.text_sha384 = const { super::abi::pin(GDN_F32RC_PIN) };
    }
    Some(p)
}

/// The commit build that this process binds to its 32- and 64-row prompt tiles.
pub(super) fn commit_file() -> &'static str {
    if super::wide_prompt::block_gdn() == Some(true) { GDN_F32BC_FILE } else { GDN_F32RC_FILE }
}

/// Whether `file` is a build of the recurrence that stores the state after the last real row.
pub(super) fn is_commit_build(file: &str) -> bool {
    matches!(file, GDN_F32RC_FILE | GDN_F32BC_FILE)
}

#[cfg(test)]
mod tests;

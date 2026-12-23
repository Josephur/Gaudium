//! Committed prompt-only kernel contracts for opt-in wide Direct-SCAL Qwen4
//! prefill (the widths of [`WIDE_ROWS`]).
//!
//! The shared row contracts pin attention, point and gate programs.
//! Only the stateful kernels require the committed-state layouts below.
//!
//! State updates are committed (`flags = 0`):
//! - `gaudium_gdn_f32v` runs the FP32 GDN recurrence with zero replay overhead
//!   and stores final `S_out` directly to the opposite parity. [`BLOCK_GDN_ENV`]
//!   picks between its block form (`gdn_f32b_gaudi2.o`, the default), which reads and
//!   writes the state once per four rows, and the row form. Their FP32 roundings differ;
//! - `gaudium_gdn_prep` (`flags = 0`) and `gaudium_ple_conv` (`flags = 0`) store
//!   final `cs_out` / `ps_out` directly to slot 0 of the opposite parity;
//! - `gaudium_gdn_post` uses the pinned prompt object `gdn_postdp_k16r2s_gaudi2.o`
//!   (`RV[32]`, 32-row chunks);
//! - QSA preserves exact causal Top-512 block selection across `1..=256` 4K chunks.
use super::{
    abi::{pin, program, Signature},
    hc, point,
    replay::{boxes, row_box, split},
    Program,
};
use g2cf_exec::{
    arena::Span,
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};

/// Whether prompts of `spec` can be read in committed prompt-only tiles: every checkpoint with
/// routed experts, in each weight format a Direct load runs.
// TODO(rusty-bends-overhaul): a load asks for a wide tile only where its plan builder has one.
pub(super) fn reads_wide(spec: &crate::engine::ModelSpec) -> bool {
    spec.moe_routed
}

/// Whether `rows` is a committed prompt-only width: one of [`WIDE_ROWS`].
// TODO(rusty-bends-overhaul): every geometry of a wide tile (expert slots, lists, scratch, grids)
// is computed from its rows, and no width outside WIDE_ROWS binds a kernel.
pub(super) const fn is_wide_rows(rows: u64) -> bool {
    let mut i = 0;
    while i < WIDE_ROWS.len() {
        if WIDE_ROWS[i] == rows {
            return true;
        }
        i += 1;
    }
    false
}

/// The FP8 activation of [`WIDE_BUILDS`]. Its slot word coordinate is bound per launch.
pub(super) const SWIGLU_FP8: &str = "direct_swiglup_fp8_gaudi2.o";

/// Ordinary objects, and the build that prompt tiles above 64 rows launch in their place, with
/// its text digest. A row of these kernels is a chain of dependent vector operations, so the
/// ordinary loop of one row mostly waits for results. The wide builds hold two or four rows in
/// flight: the same operations on the same values, and the same bits.
const WIDE_BUILDS: &[(&str, &str, [u8; 48])] = &[
    (
        "direct_swiglu_fp8_gaudi2.o",
        SWIGLU_FP8,
        pin("314907ec022695b243cd30726747d1dcda5fa6743c88f9f67418b0b3eedf11eb804da051426d942f8ad25318c603c91a"),
    ),
    (
        "gdn_gate_gaudi2.o",
        "gdn_gatep_gaudi2.o",
        pin("70e83371dd79ae406381031d866d2224e390e3376f661a999c12d8dc8a60635eeadb8281eb73eb2a8b5a25f86ae311e9"),
    ),
    (
        "gdn_postd_fp8_k16r2s_gaudi2.o",
        "gdn_postdp_fp8_k16r2s_gaudi2.o",
        pin("2f4f25cc2087c75b8de65e5bd68011724350ec27e5bb215788d3a98e64437a064fc1b06eab19dd8048415c117a056aef"),
    ),
    (
        "gdn_prepsd_k16r2_gaudi2.o",
        "gdn_prepsdp_k16r2_gaudi2.o",
        pin("5490ace77db1bb54d0ba2cce6be052da3008d2b78537cc5139ddde350599241e420a4e0afa47bee290d7e6d6c4b180c7"),
    ),
    (
        "hc_comb_norm_fp8_gaudi2.o",
        "hc_comb_normp_fp8_gaudi2.o",
        pin("df3ddd4288b7deae08e592a5c8404a2ff3cddb9479244a384b9267462e69402e3975068f00d4c37e68ca1545f42e8c43"),
    ),
    (
        "hc_comb_norm_gaudi2.o",
        "hc_comb_normp_gaudi2.o",
        pin("75b77da4de54dd7275113a7f8a7c1af0d0f5b7d17acc87d180ef3859e006b84920694295592c9a65a0c14375b469bb62"),
    ),
    (
        "moe_wave_comb_fp8_gaudi2.o",
        "moe_wave_combp_fp8_gaudi2.o",
        pin("ffb0819abfb7de19aeb86647c7546ec7ba948b28fb2b8ea195b0b99a0e45c40ddb615043dc85e4c8c0783d12d322c56e"),
    ),
    (
        "moe_wave_swiglu_gaudi2.o",
        "moe_wave_swiglup_gaudi2.o",
        pin("3adf6eda1059154d670dd1b7d7c13bb1b154a3cb746bdd747a6b828ca90899af964ca720f554dc51f62634f8b59227fa"),
    ),
];

/// `p` as a tile of `rows` rows launches it.
// TODO(rusty-bends-overhaul): a wide build replaces the file and its digest together, never the
// operands, scalars, index space or validation, and only at a width of WIDE_ROWS.
pub(super) fn wide_build(mut p: Program, rows: u64) -> Program {
    let build = WIDE_BUILDS.iter().find(|b| b.0 == p.file);
    if let Some(&(_, file, text)) = build.filter(|_| is_wide_rows(rows)) {
        p.file = file;
        p.spec.text_sha384 = text;
    }
    p
}

/// The object a tile of `rows` rows launches for `file`.
#[cfg(test)]
pub(super) fn wide_file(file: &'static str, rows: u64) -> &'static str {
    let build = WIDE_BUILDS.iter().find(|b| b.0 == file && is_wide_rows(rows));
    build.map_or(file, |b| b.1)
}

/// Whether `file` is one of the builds only [`wide_build`] launches.
pub(super) fn is_wide_build(file: &str) -> bool {
    WIDE_BUILDS.iter().any(|b| b.1 == file)
}

/// The block recurrence takes four rows a pass over the state, one point per
/// half head. 22 boxes: no core takes more than a head and a half, where the
/// row form gives some of them two heads.
// TODO(rusty-bends-overhaul): the 64 points write disjoint columns of the state and
// of the rows, and every admitted width is a multiple of the four rows of a block.
pub(super) const GDN_F32B_SPACE: IndexSpace = IndexSpace {
    grid: [64, 1, 1, 1, 1],
    box_size: [3, 1, 1, 1, 1],
    ..super::experts::ONE
};

/// Picks between the block form of the recurrence and its row form. The block form rounds
/// differently, so every prompt tile of 32 rows and more runs it or none does: where a prompt is
/// cut into tiles depends on the positions kept from earlier requests, and must not show in the
/// reply. The 32- and 64-row tiles can run it only when they commit their state, which is
/// therefore what the default asks for.
pub(crate) const BLOCK_GDN_ENV: &str = "GAUDIUM_Q4_DIRECT_BLOCK_GDN";

// TODO(rusty-bends-overhaul): one process binds one form of the recurrence in every prompt tile
// of 32 rows and more. The block form needs tiles that commit (`commit`), and a value other than
// 0 or 1 stops the load.
fn parse_block_gdn(raw: Option<&str>, commit: bool) -> Option<bool> {
    match raw.map(str::trim) {
        None => Some(commit),
        Some("1") if commit => Some(true),
        Some("0") => Some(false),
        Some(_) => None,
    }
}

pub(super) fn block_gdn() -> Option<bool> {
    static FORM: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| {
        let raw = std::env::var_os(BLOCK_GDN_ENV);
        let commit = super::replay::prefill_commit_env().unwrap_or(false);
        let form = parse_block_gdn(raw.as_ref().map(|v| v.to_str().unwrap_or("?")), commit);
        match form {
            None => eprintln!("[gaudium] {BLOCK_GDN_ENV} expects 0, or 1 with {}=1, got {raw:?}", super::replay::PREFILL_COMMIT_ENV),
            Some(block) => eprintln!(
                "[gaudium] Qwen4 Direct prompt tiles of 32 rows and more: {} DeltaNet recurrence",
                if block { "block" } else { "row" }
            ),
        }
        form
    })
}

macro_rules! row_recurrence {
    ($rows:literal) => {
        program!(
            "gdn_f32v_gaudi2.o",
            "962fb6d8ddf1122c8217d73aa7b32667763477a6fc63c0bfd2d6a01f05cb930b398d1f0d80c956377159ac3b3a9d024c",
            boxes([32, 1], [2, 1]), [$rows, 0],
            Input(F32) => [64, 256, 32, 1],
            Input(F32) => [128, 32, $rows],
            Input(F32) => [128, 32, $rows],
            Input(F32) => [128, 32, $rows],
            Input(F32) => [64, $rows],
            Input(F32) => [64, $rows],
            Input(I32) => [1],
            Output(F32) => [128, 32, $rows],
            Output(F32) => [64, 256, 32],
            Output(F32) => [64, 256, 32, 1],
        )
    };
}

macro_rules! base_contracts {
    ($rows:literal) => {
        |guid: &str| -> Option<Program> {
            Some(match guid {
                // Committed conv prep: flags = 0 writes final cs_out to slot 0 of opposite parity.
                "gaudium_gdn_prep" => program!(
                    "gdn_prepsd_k16r2_gaudi2.o",
                    "07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4",
                    split([64, 1], [3, 1]), [$rows, 0],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [8192, 4],
                    Input(F32) => [8192, 3, 1],
                    Input(F32) => [8192],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [8192, 3],
                    Output(F32) => [8192, 3, 1],
                ),
                // Committed FP32 GDN recurrence: loads S_in[0], runs $rows rows with zero
                // replay work, and stores committed S_out to opposite parity.
                "gaudium_gdn_f32v" => program!(
                    "gdn_f32b_gaudi2.o",
                    "765f2a44d9baedf2d1911f8e94b3a884dab3d837fee3685d46e03d7571da5c0f4bbdcedc279aa649473638fd6d29d601",
                    GDN_F32B_SPACE, [$rows, 0],
                    Input(F32) => [64, 256, 32, 1],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [128, 32, $rows],
                    Input(F32) => [64, $rows],
                    Input(F32) => [64, $rows],
                    Input(I32) => [1],
                    Output(F32) => [128, 32, $rows],
                    Output(F32) => [64, 256, 32],
                    Output(F32) => [64, 256, 32, 1],
                ),
                // Committed PLE conv: flags = 0 writes final ps_out to slot 0 of opposite parity.
                "gaudium_ple_conv" => program!(
                    "ple_conv_gaudi2.o",
                    "420a65b3b8616e2a0bccba0620cbe3acb52dbcdb8587186986cd098a96945a19767acd0cef22cbc6295c521f73e323fd",
                    boxes([64, 1], [4, 1]), [$rows, 0],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [8192, $rows],
                    Input(Bf16) => [8192, $rows],
                    Input(F32) => [8192, 9, 1],
                    Input(F32) => [8192, 4],
                    Input(I32) => [1],
                    Output(Bf16) => [8192, $rows],
                    Output(F32) => [8192, 9, 1],
                    Output(F32) => [8192, 9],
                ),
                // Eight rows share a cache line of the BF16 weights, so a box holds whole eights.
                "gaudium_moe_route" => {
                    let one = point::contract("gaudium_moe_route")?;
                    const ABI: Signature = Signature::new(
                        &[
                            Input(Bf16),
                            Input(Bf16),
                            Output(I32),
                            Output(F32),
                            Output(Bf16),
                            Output(F32),
                            Output(Bf16),
                        ],
                        &[
                            &[256, $rows],
                            &[1, $rows],
                            &[8, $rows],
                            &[8, $rows],
                            &[256, $rows],
                            &[192, 2, $rows],
                            &[8, $rows],
                        ],
                        &[8, 1],
                        split([$rows, 1], [row_box($rows).next_multiple_of(8), 1]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "silu_fwd_bf16" => {
                    let one = point::contract("silu_fwd_bf16")?;
                    const ABI: Signature = Signature::new(
                        &[Input(Bf16), Output(Bf16)],
                        &[&[256 * $rows, 1], &[256 * $rows, 1]],
                        &[],
                        boxes([2 * $rows, 1], [$rows / 8, 1]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_moe_act" => {
                    let one = point::contract("gaudium_moe_act")?;
                    const ABI: Signature = Signature::new(
                        &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)],
                        &[&[512, $rows], &[512, $rows], &[192, 2, $rows], &[512, $rows]],
                        &[512, 256],
                        split([1, $rows], [1, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                // The FP8 form folds the weight scales in and casts for the W_down product.
                "gaudium_moe_act_fp8" => {
                    let one = point::contract("gaudium_moe_act_fp8")?;
                    const ABI: Signature = Signature::new(
                        &[
                            Input(Bf16),
                            Input(Bf16),
                            Input(F32),
                            Input(F32),
                            Input(F32),
                            Input(F32),
                            Output(Fp8_143),
                        ],
                        &[
                            &[512, $rows],
                            &[512, $rows],
                            &[192, 2, $rows],
                            &[512],
                            &[512],
                            &[1],
                            &[512, $rows],
                        ],
                        &[512, 256],
                        split([1, $rows], [1, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_hc_norm" => {
                    let one = hc::contract("gaudium_hc_norm")?;
                    const ABI: Signature = Signature::new(
                        &[Input(Bf16), Input(Bf16), Output(Bf16)],
                        &[&[8192, $rows], &[2048, 4], &[8192, $rows]],
                        &[2048],
                        split([4, $rows], [4, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_hc_comb_norm" => {
                    let one = hc::contract("gaudium_hc_comb_norm")?;
                    const ABI: Signature = Signature::new(
                        &[
                            Input(Bf16),
                            Input(Bf16),
                            Input(Bf16),
                            Input(Bf16),
                            Output(Bf16),
                            Output(Bf16),
                        ],
                        &[
                            &[8192, $rows],
                            &[2048, $rows],
                            &[4, $rows],
                            &[2048, 4],
                            &[8192, $rows],
                            &[8192, $rows],
                        ],
                        &[2048, 4],
                        split([4, $rows], [4, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                // The FP8 form scales the raw W_o product by its channel table.
                "gaudium_hc_comb_norm_fp8" => {
                    let one = point::contract("gaudium_hc_comb_norm_fp8")?;
                    const ABI: Signature = Signature::new(
                        &[
                            Input(Bf16),
                            Input(Bf16),
                            Input(Bf16),
                            Input(Bf16),
                            Input(F32),
                            Output(Bf16),
                            Output(Bf16),
                        ],
                        &[
                            &[8192, $rows],
                            &[2048, $rows],
                            &[4, $rows],
                            &[2048, 4],
                            &[2048],
                            &[8192, $rows],
                            &[8192, $rows],
                        ],
                        &[2048, 4],
                        split([4, $rows], [4, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_hc_mix" => {
                    let one = hc::contract("gaudium_hc_mix")?;
                    const ABI: Signature = Signature::new(
                        &[Input(Bf16), Input(Bf16), Output(Bf16)],
                        &[&[8192, $rows], &[8192, $rows], &[2048, $rows]],
                        &[2048, 4],
                        split([8, $rows], [8, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                _ => return super::replay::wide_prompt_kernel(guid, $rows),
            })
        }
    };
}

/// Hands the committed prompt-only widths to macro `$go`. This list is the one place that names
/// them: a new width needs its number here and a plan that asks for it.
macro_rules! wide_widths {
    ($go:ident) => {
        $go!(128, 256, 512);
    };
}
pub(super) use wide_widths;

macro_rules! wide_contracts {
    ($($rows:literal),+) => {
        /// The committed prompt-only widths.
        pub(super) const WIDE_ROWS: &[u64] = &[$($rows),+];
        /// Bind only the committed wide prompt widths. Decode and replay widths stay unchanged.
        pub(super) fn contract(guid: &str, rows: u64, lmax: u64) -> Option<Program> {
            let block = guid != "gaudium_gdn_f32v" || block_gdn()?;
            contract_as(guid, rows, lmax, block).map(|p| wide_build(p, rows))
        }

        fn contract_as(guid: &str, rows: u64, lmax: u64, block: bool) -> Option<Program> {
            match rows {
                $($rows if !block => Some(row_recurrence!($rows)),)+
                $($rows => super::sequence::extend::<$rows>(guid, lmax, base_contracts!($rows)(guid)?),)+
                _ => None,
            }
        }
    };
}
wide_widths!(wide_contracts);

/// Launch the pinned one-token embedding kernel once per row across `rows` (a wide prompt width)
/// pairwise disjoint cache-line ID slots and residual rows.
// TODO(rusty-bends-overhaul): Row launches write pairwise disjoint residual rows
// and read pairwise disjoint token lines.
pub(super) fn embed(
    rows: u64,
    table: Span,
    ids: Span,
    residual: Span,
) -> Result<(Program, Vec<[Tensor; 3]>), PacketError> {
    if !is_wide_rows(rows) {
        return Err(PacketError::Job);
    }
    point::rows::embed_prompt(rows, table, ids, residual)
}

#[cfg(test)]
mod tests {
    use super::point::rows::RESIDUAL_ROW;
    use super::*;
    use g2cf_exec::arena::{Arena, CACHE_LINE};

    const HBM: u64 = 0x1001_6000_0000_0000;

    #[test]
    fn row_kernels_of_a_wide_prompt_use_every_core_and_share_no_cache_line() {
        let cut = |s: &IndexSpace| s.grid.iter().zip(s.box_size).map(|(n, b)| n.div_ceil(b)).product::<u32>();
        for (guid, cores, per_box) in [
            ("gaudium_hc_comb_norm", 24, [4, 22]),
            ("gaudium_hc_comb_norm_fp8", 24, [4, 22]),
            ("gaudium_hc_norm", 24, [4, 22]),
            ("gaudium_hc_mix", 24, [8, 22]),
            ("gaudium_moe_act", 24, [1, 22]),
            ("gaudium_moe_act_fp8", 24, [1, 22]),
            ("gaudium_moe_route", 22, [24, 1]),
            ("gaudium_gdn_prep", 22, [3, 1]),
            ("gaudium_qsa_score", 24, [9, 22]),
            ("gaudium_qsa_select", 24, [22, 1]),
            ("gaudium_qsa_sp_softmax", 24, [342, 1]),
            ("gaudium_qsa_sp_out", 24, [342, 1]),
        ] {
            let p = contract(guid, 512, 36_864).expect(guid);
            assert_eq!(cut(&p.space), cores, "{guid}");
            assert_eq!(p.space.box_size[..2], per_box, "{guid}");
        }
        for &rows in WIDE_ROWS {
            let route = contract("gaudium_moe_route", rows, 4096).unwrap();
            // The narrowest output holds eight BF16 values a row.
            assert_eq!(route.space.box_size[0] * 8 * 2 % 128, 0);
        }
        // Steps of up to 64 rows keep their 16 boxes.
        for rows in [16, 32, 64] {
            assert_eq!(super::super::replay::row_box(rows), rows / 16);
            let p = super::super::replay::contract("gaudium_qsa_sp_softmax", rows.into()).unwrap();
            assert_eq!((cut(&p.space), p.space.box_size[0]), (16, rows));
        }
    }

    #[test]
    fn wide_prompt_contracts_reject_wrong_widths_contexts_and_views() {
        for bad_rows in [0u64, 1, 2, 4, 8, 32, 64, 127, 129, 255, 257, 1024] {
            assert!(contract("gaudium_gdn_f32v", bad_rows, 4096).is_none());
        }
        for &rows in WIDE_ROWS {
            for bad_ctx in [0u64, 2048, 4097, 257 * 4096] {
                assert!(contract("gaudium_qsa_score", rows, bad_ctx).is_none());
            }
            assert!(contract("gaudium_gdn_f32r", rows, 4096).is_none());
            assert!(contract("gaudium_accept_t", rows, 4096).is_none());

            // Verify every committed wide-prompt kernel contract has 1..=24 TPC boxes.
            for guid in [
                "gaudium_gdn_prep",
                "gaudium_gdn_gate",
                "gaudium_gdn_f32v",
                "gaudium_gdn_post",
                "gaudium_ple_gate",
                "gaudium_ple_conv",
                "gaudium_attn_prep",
                "gaudium_qsa_prep",
                "gaudium_qsa_score",
                "gaudium_qsa_select",
                "gaudium_qsa_gather",
                "gaudium_qsa_sp_softmax",
                "gaudium_qsa_sp_out",
                "gaudium_attn_post_f32",
                "gaudium_hc_norm",
                "gaudium_hc_comb_norm",
                "gaudium_hc_mix",
                "gaudium_moe_route",
                "silu_fwd_bf16",
                "gaudium_moe_act",
                "gaudium_gdn_post_fp8",
                "gaudium_attn_post_f32_fp8",
                "gaudium_hc_comb_norm_fp8",
                "gaudium_moe_act_fp8",
            ] {
                let prog = contract(guid, rows, 36_864).expect(guid);
                let boxes: u32 = prog
                    .space
                    .grid
                    .into_iter()
                    .zip(prog.space.box_size)
                    .map(|(g, b)| g.div_ceil(b))
                    .product();
                assert!(
                    (1..=24).contains(&boxes),
                    "rows={rows} {guid} ({}) boxes={boxes}",
                    prog.file
                );
            }
            let rec = contract_as("gaudium_gdn_f32v", rows, 4096, true).unwrap();
            assert_eq!((rec.file, rec.scalars), ("gdn_f32b_gaudi2.o", &[rows as u32, 0][..]));
            // Two half-head points a head, and whole blocks of four rows.
            assert_eq!(rec.space.grid, [2 * 32, 1, 1, 1, 1]);
            assert!(rows.is_multiple_of(4));
            // The row form stays selectable, with the same operands.
            let row = contract_as("gaudium_gdn_f32v", rows, 4096, false).unwrap();
            assert_eq!((row.file, row.scalars), ("gdn_f32v_gaudi2.o", rec.scalars));
            assert_eq!(row.space.grid, [32, 1, 1, 1, 1]);
            assert_eq!(row.spec.operands, rec.spec.operands);
            assert_eq!(
                contract("gaudium_gdn_prep", rows, 4096).unwrap().scalars,
                &[rows as u32, 0]
            );
            assert_eq!(
                contract("gaudium_ple_conv", rows, 4096).unwrap().scalars,
                &[rows as u32, 0]
            );
            assert_eq!(
                contract("gaudium_gdn_post", rows, 4096).unwrap().scalars,
                &[rows as u32, 1 << 10]
            );

            // Verify qsa_score grid & cursor==cursor_big enforcement across 1..=256 chunks.
            for chunks in [1u32, 2, 8, 9, 12, 32, 64, 256] {
                let ctx = u64::from(chunks) * 4096;
                let score = contract("gaudium_qsa_score", rows, ctx).unwrap();
                let boxes: u32 = score
                    .space
                    .grid
                    .into_iter()
                    .zip(score.space.box_size)
                    .map(|(g, b)| g.div_ceil(b))
                    .product();
                assert!(
                    (1..=24).contains(&boxes),
                    "rows={rows} chunks={chunks} boxes={boxes}"
                );
                let nb = chunks * 1024;
                let r = rows as u32;
                let mk = |off, dims: &[u32]| {
                    let bytes = 4 * dims.iter().copied().map(u64::from).product::<u64>();
                    let span = Arena::hbm(HBM + off, bytes).unwrap().backing();
                    Tensor::dense(span, dims).unwrap()
                };
                let cur = mk(0, &[1]);
                let args = [
                    mk(4096, &[nb, 4 * r]),
                    cur,
                    cur,
                    mk(1u64 << 30, &[nb, r]),
                ];
                (score.spec.validate)(&args, score.scalars, &score.space).unwrap();
                // cursor != cursor_big must fail closed in mode 0.
                let mut bad_cur = args;
                bad_cur[2] = mk(128, &[1]);
                assert!((score.spec.validate)(&bad_cur, score.scalars, &score.space).is_err());
                // Scalar mutation must fail closed.
                assert!((score.spec.validate)(&args, &[0, 0, 513], &score.space).is_err());
            }
        }
    }

    #[test]
    fn only_wide_tiles_launch_the_wide_builds_and_nothing_else_of_a_program_changes() {
        for (guid, file) in [
            ("gaudium_gdn_prep", "gdn_prepsdp_k16r2_gaudi2.o"),
            ("gaudium_gdn_gate", "gdn_gatep_gaudi2.o"),
            ("gaudium_gdn_post_fp8", "gdn_postdp_fp8_k16r2s_gaudi2.o"),
            ("gaudium_hc_comb_norm", "hc_comb_normp_gaudi2.o"),
            ("gaudium_hc_comb_norm_fp8", "hc_comb_normp_fp8_gaudi2.o"),
            // No faster build.
            ("gaudium_hc_mix", "hc_mix_gaudi2.o"),
        ] {
            for &rows in WIDE_ROWS {
                let p = contract(guid, rows, 4096).unwrap();
                assert_eq!(p.file, file);
                let plain = contract_as(guid, rows, 4096, true).unwrap();
                assert_eq!((p.space, p.scalars, p.spec.operands), (plain.space, plain.scalars, plain.spec.operands));
                assert_eq!(p.spec.text_sha384 == plain.spec.text_sha384, p.file == plain.file);
            }
            for rows in [8, 32, 64] {
                if let Some(p) = super::super::replay::contract(guid, rows) {
                    assert!(!is_wide_build(p.file), "{guid}");
                    assert_eq!(wide_build(p, rows).file, p.file);
                }
            }
        }
        for (i, b) in WIDE_BUILDS.iter().enumerate() {
            assert!(!is_wide_build(b.0) && WIDE_BUILDS[..i].iter().all(|a| a.0 != b.0 && a.1 != b.1));
        }
    }

    #[test]
    fn the_recurrence_switch_takes_zero_or_one() {
        for (raw, commit, form) in [
            (None, true, Some(true)),
            (None, false, Some(false)),
            (Some("1"), true, Some(true)),
            (Some("1"), false, None),
            (Some(" 0 "), true, Some(false)),
            (Some("0"), false, Some(false)),
            (Some(""), true, None),
            (Some("row"), true, None),
        ] {
            assert_eq!(parse_block_gdn(raw, commit), form, "{raw:?} {commit}");
        }
    }

    #[test]
    fn wide_prompt_embed_enforces_exact_disjoint_rows() {
        let arena = Arena::hbm(HBM, 2 << 30).unwrap().backing();
        let table = arena.subspan(0, 2 * 2048 * 248_320).unwrap();
        for &rows in WIDE_ROWS {
            let ids = arena.subspan(1 << 30, rows * CACHE_LINE).unwrap();
            let residual = arena
                .subspan((1 << 30) + (1 << 20), rows * RESIDUAL_ROW)
                .unwrap();
            let (prog, launches) = embed(rows, table, ids, residual).unwrap();
            assert_eq!(prog.file, "direct_embed_gaudi2.o");
            assert_eq!(launches.len(), rows as usize);
            for i in 0..rows as usize {
                assert_eq!(
                    launches[i][1].buffer.address(),
                    ids.address() + i as u64 * CACHE_LINE
                );
                assert_eq!(
                    launches[i][2].buffer.address(),
                    residual.address() + i as u64 * RESIDUAL_ROW
                );
            }
            assert!(embed(
                rows,
                table,
                ids.subspan(0, (rows / 2) * CACHE_LINE).unwrap(),
                residual
            )
            .is_err());
            assert!(embed(
                rows,
                table,
                ids,
                residual.subspan(0, (rows / 2) * RESIDUAL_ROW).unwrap()
            )
            .is_err());
        }
        let ids128 = arena.subspan(1 << 30, 128 * CACHE_LINE).unwrap();
        let res128 = arena
            .subspan((1 << 30) + (1 << 20), 128 * RESIDUAL_ROW)
            .unwrap();
        assert!(embed(64, table, ids128, res128).is_err());
        assert!(embed(1024, table, ids128, res128).is_err());
    }
}

//! Committed prompt-only kernel contracts for opt-in wide Direct-SCAL Qwen4
//! prefill (the widths of [`WIDE_ROWS`]).
//!
//! The shared row contracts pin attention, point and gate programs.
//! Only the stateful kernels require the committed-state layouts below.
//!
//! State updates are committed (`flags = 0`):
//! - `gaudium_gdn_chunks` runs the FP32 GDN recurrence over the tile's chunks of 64 rows on the
//!   matrix engines and hands its state on ([`crate::engine::direct_gdn`]);
//! - `gaudium_gdn_prep` and `gaudium_ple_conv` (`flags = 0`) store final `cs_out` / `ps_out`
//!   directly to slot 0 of the opposite parity;
//! - `gaudium_gdn_post` uses the pinned prompt object `gdn_postdp_k16r2s_gaudi2.o`
//!   (`RV[32]`, 32-row chunks);
//! - QSA preserves exact causal Top-512 block selection across `1..=256` 4K chunks.
use super::{
    abi::{pin, program, signature, Signature},
    hc, point,
    replay::{boxes, row_box, split},
    Program,
};
use crate::engine::direct_abi::Build;
#[cfg(test)]
use crate::engine::direct_experts;
use g2cf_exec::{
    arena::Span,
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        Operand::{Input, Output},
        Tensor,
    },
};

/// Whether prompts of `spec` can be read in committed prompt-only tiles: every checkpoint with
/// routed experts, in each weight format a Direct load runs.
// TODO(proof #1217): a load asks for a wide tile only where its plan builder has one.
pub(super) fn reads_wide(spec: &crate::engine::ModelSpec) -> bool {
    spec.moe_routed
}

/// Whether `rows` is a committed prompt-only width: one of [`WIDE_ROWS`].
// TODO(proof #1217): every geometry of a wide tile (expert slots, lists, scratch, grids)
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

/// Ordinary objects, and the build that prompt tiles above 64 rows launch in their place, with
/// its text digest. A row of these kernels is a chain of dependent vector operations, so the
/// ordinary loop of one row mostly waits for results. The wide builds hold two or four rows in
/// flight: the same operations on the same values, and the same bits. The experts' own builds are
/// [`direct_experts::WIDE_BUILDS`].
const WIDE_BUILDS: &[Build] = &[
    (
        "direct_silu_gaudi2.o",
        "direct_silup_gaudi2.o",
        pin("b52d34547b6691cf04a71008faf2da8f84ce29f173fa4520498b313ab233ef5e664336e21abd43adac433af512fa5d29"),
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
        "hc_comb_norm_fp8_gaudi2.o",
        "hc_comb_normp_fp8_gaudi2.o",
        pin("18500f3b64aa45218e8620987deccb6c39d210eead6e3e5d1f05e843edafb6045168f3815b758d57bb93f1d98aac7cfc"),
    ),
    (
        "hc_comb_norm_gaudi2.o",
        "hc_comb_normp_gaudi2.o",
        pin("c08aa6e2522d8d9e4f0e556aa92790d2f5179fc80eecf3f9d53d05856ef8c27b3758c9642c399ed2e10a5bb4905bf19b"),
    ),
    (
        "qsa_gather_gaudi2.o",
        "qsa_gatherp_gaudi2.o",
        pin("79d33196f8693cbb0f89bfdf14ecef6104df8debd8734d21405c5269f5f169772bbe7f99a0c4cb99aa6b27df21688ba2"),
    ),
    (
        "qsa_sp_out_gaudi2.o",
        "qsa_sp_outp_gaudi2.o",
        pin("6b1e196d52fb7efff38e64621c2b60beff23bf23f49de6e143d943c54bdadb86ef257f1de957857eff543cb122f2a6c1"),
    ),
    (
        "qsa_sp_softmax_gaudi2.o",
        "qsa_sp_softmaxp_gaudi2.o",
        pin("6daa0bfa8ab44c05b046e6c353e07c589666a9c7584e770688d79f09d03545554c81c7eb5fad1a5e5e249f49f37f6c08"),
    ),
];

/// Pure tile-range decision for `qsa_sp_softmaxp_gaudi2.o`: either a full `r`-row HBM-gather
/// launch (`coff = 0`) or an SRAM-tiled `tile`-row launch (`coff` a multiple of `tile`,
/// `[coff, coff + t) ⊆ [0, r)`), with `nblk = 512`.
// TODO(proof #1217): when true, either (t == r && coff == 0) or (t == tile && coff % tile == 0 && coff + t <= r) and nblk == 512.
pub(super) const fn wide_softmax_slice_valid(t: u32, coff: u32, nblk: u32, r: u32, tile: u32) -> bool {
    if nblk != 512 || tile == 0 {
        return false;
    }
    if t == r && coff == 0 {
        return true;
    }
    if t != tile || !coff.is_multiple_of(tile) {
        return false;
    }
    match coff.checked_add(t) {
        Some(end) => end <= r,
        None => false,
    }
}

/// Validates `qsa_sp_softmaxp_gaudi2.o` for either a full `R`-row HBM-gather launch (`coff = 0`)
/// or an SRAM-tiled `B = 8`-row launch (`coff` a multiple of 8 with `coff + 8 <= R`).
fn validate_wide_softmax<const R: u32>(
    a: &[Tensor],
    s: &[u32],
    g: &g2cf_exec::tpc::IndexSpace,
) -> Result<(), PacketError> {
    let &[t, coff, nblk] = s else {
        return Err(PacketError::Job);
    };
    let tile = super::multi::sram_gather::TILE_ROWS as u32;
    if !wide_softmax_slice_valid(t, coff, nblk, R, tile) {
        return Err(PacketError::Job);
    }
    let rows = 16 * t;
    let expected_space = split([rows, 1], [rows.div_ceil(super::replay::CORES), 1]);
    if *g != expected_space {
        return Err(PacketError::Job);
    }
    const OPS: &[g2cf_exec::tpc::Operand] = &[Input(F32), Input(I32), Output(Bf16), Output(F32)];
    super::abi::check_views(a, OPS, &[&[2176, 8, 2 * t], &[1], &[2176, 8, 2 * t], &[64, 2, 8, 2 * t]])
}

/// `p` as a tile of `rows` rows launches it.
// TODO(proof #1217): a wide build is launched only at a width of WIDE_ROWS.
fn wide_build(p: Program, rows: u64) -> Program {
    if !is_wide_rows(rows) {
        return p;
    }
    let mut p = p.rebuilt(WIDE_BUILDS);
    if p.file == "qsa_sp_softmaxp_gaudi2.o" {
        p.spec.validate = match rows {
            128 => validate_wide_softmax::<128>,
            256 => validate_wide_softmax::<256>,
            512 => validate_wide_softmax::<512>,
            _ => p.spec.validate,
        };
    }
    p
}

#[cfg(test)]
fn builds() -> impl Iterator<Item = &'static Build> {
    WIDE_BUILDS.iter().chain(direct_experts::WIDE_BUILDS)
}

/// The object a tile of `rows` rows launches for `file`.
#[cfg(test)]
pub(super) fn wide_file(file: &'static str, rows: u64) -> &'static str {
    builds().find(|b| b.0 == file && is_wide_rows(rows)).map_or(file, |b| b.1)
}

/// The conv prep that writes the operands of the recurrence's products.
const PREP_FILE: &str = "gdn_prepj_k16r2_gaudi2.o";

/// Whether `file` is a build that only wide prompt tiles launch.
#[cfg(test)]
pub(super) fn is_wide_build(file: &str) -> bool {
    file == PREP_FILE || builds().any(|b| b.1 == file)
}

macro_rules! base_contracts {
    ($rows:literal) => {
        |guid: &str| -> Option<Program> {
            Some(match guid {
                // Committed conv prep: the final cs_out goes to slot 0 of the opposite parity, and the
                // rows of a chunk and head lie side by side: k then q by value head and by key head,
                // k alone, v.
                "gaudium_gdn_prep" => program!(
                    PREP_FILE,
                    "b733338762aad83c9b0c799d54c4ca233a12c82f341972af4852c5443c6bd48cc36f2325ee9cf21e2d032f8206e56366",
                    split([64, 1], [3, 1]), [$rows, 0],
                    Input(Bf16) => [12288, $rows],
                    Input(F32) => [8192, 4],
                    Input(F32) => [8192, 3, 1],
                    Input(F32) => [8192],
                    Input(I32) => [1],
                    Output(F32) => [128, 128, 32, $rows / 64],
                    Output(F32) => [128, 128, 16, $rows / 64],
                    Output(F32) => [128, 64, 16, $rows / 64],
                    Output(F32) => [128, 64, 32, $rows / 64],
                    Output(F32) => [8192, 3],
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
                    const ABI: Signature = signature!(
                        &[
                            Input(F32),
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
                // (reads the unrounded sums of its product: `wide_sums` in the planner)
                "silu_fwd_bf16" => {
                    let one = point::contract("silu_fwd_bf16")?;
                    const ABI: Signature = signature!(
                        &[Input(F32), Output(Bf16)],
                        &[&[256 * $rows, 1], &[256 * $rows, 1]],
                        &[],
                        split([2 * $rows, 1], [2 * row_box($rows), 1]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_moe_act" => {
                    let one = point::contract("gaudium_moe_act")?;
                    const ABI: Signature = signature!(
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
                    const ABI: Signature = signature!(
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
                    const ABI: Signature = signature!(
                        &[Input(Bf16), Input(Bf16), Output(Bf16)],
                        &[&[8192, $rows], &[2048, 4], &[8192, $rows]],
                        &[2048],
                        split([4, $rows], [4, row_box($rows)]),
                    );
                    ABI.program(one.file, one.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
                }
                "gaudium_hc_comb_norm" => {
                    let one = hc::contract("gaudium_hc_comb_norm")?;
                    const ABI: Signature = signature!(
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
                            &[$rows, 4],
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
                    const ABI: Signature = signature!(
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
                            &[$rows, 4],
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
                    const ABI: Signature = signature!(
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
            let p = pinned(guid, rows)?;
            let p = match rows {
                $($rows => super::sequence::extend::<$rows>(guid, lmax, p),)+
                _ => None,
            };
            p.map(|p| wide_build(p, rows))
        }

        /// The program of a tile of `rows` rows over one chunk of the context, in its plain build.
        pub(super) fn pinned(guid: &str, rows: u64) -> Option<Program> {
            match rows {
                $($rows => base_contracts!($rows)(guid),)+
                _ => None,
            }
        }
    };
}
wide_widths!(wide_contracts);

/// Launch the pinned one-token embedding kernel once per row across `rows` (a wide prompt width)
/// pairwise disjoint cache-line ID slots and residual rows.
// TODO(proof #1217): Row launches write pairwise disjoint residual rows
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
    use g2cf_exec::{
        arena::{Arena, CACHE_LINE},
        tpc::IndexSpace,
    };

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
            ("gaudium_qsa_gather", 24, [22, 1]),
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
            assert!(contract("gaudium_gdn_prep", bad_rows, 4096).is_none());
        }
        for &rows in WIDE_ROWS {
            for bad_ctx in [0u64, 2048, 4097, 257 * 4096] {
                assert!(contract("gaudium_qsa_score", rows, bad_ctx).is_none());
            }
            assert!(contract("gaudium_accept_t", rows, 4096).is_none());

            // Verify every committed wide-prompt kernel contract has 1..=24 TPC boxes.
            for guid in [
                "gaudium_gdn_prep",
                "gaudium_gdn_gate",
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
            ("gaudium_gdn_gate", "gdn_gatep_gaudi2.o"),
            ("gaudium_gdn_post_fp8", "gdn_postdp_fp8_k16r2s_gaudi2.o"),
            ("gaudium_hc_comb_norm", "hc_comb_normp_gaudi2.o"),
            ("gaudium_hc_comb_norm_fp8", "hc_comb_normp_fp8_gaudi2.o"),
            ("gaudium_qsa_gather", "qsa_gatherp_gaudi2.o"),
            // No faster build.
            ("gaudium_hc_mix", "hc_mix_gaudi2.o"),
        ] {
            for &rows in WIDE_ROWS {
                let p = contract(guid, rows, 4096).unwrap();
                assert_eq!(p.file, file);
                let plain = pinned(guid, rows).unwrap();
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
        for (i, b) in builds().enumerate() {
            assert!(!is_wide_build(b.0) && builds().take(i).all(|a| a.0 != b.0 && a.1 != b.1));
        }
    }

    #[test]
    fn wide_prompt_embed_enforces_exact_disjoint_rows() {
        let arena = Arena::hbm(HBM, 2 << 30).unwrap().backing();
        let table = arena.subspan(0, 2 * 2048 * u64::from(point::TABLE_ROWS)).unwrap();
        for &rows in WIDE_ROWS {
            let ids = arena.subspan(1 << 30, rows * CACHE_LINE).unwrap();
            let residual = arena
                .subspan((1 << 30) + (1 << 20), rows * RESIDUAL_ROW)
                .unwrap();
            let (prog, launches) = embed(rows, table, ids, residual).unwrap();
            assert_eq!(prog.file, "direct_embedp_gaudi2.o");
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

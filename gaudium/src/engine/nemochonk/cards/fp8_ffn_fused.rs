//! Clean-room zero-SFU single-pass Large-VLM fused FP8 FFN activation kernel
//! (`nc_fp8_descale_relu2_fp8_gaudi2.o`) and FP8 Dense FFN emission helper.
//!
//! Replaces `K::NcRelu2Fp8` (12 SFU LUTs -> 16 KiB Small VLM -> 2-pass HBM re-read + recompute
//! for every NemoChonk FFN wider than 6,144) with a zero-SFU (`LOOKUP = 0`) 80 KiB Large-VLM
//! single-pass kernel covering `N <= 32,768` (Nano Shared `4,096`, Flash Shared `7,168`, Nano
//! Dense `12,288`, Flash Dense `22,528`), and exposes `emit_dense_ffn_fused_fp8_raw` so callers
//! can fuse `w2`'s scaled write directly into the next block's read+norm via `emit_wres_wrs_rn*`.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::decode_cache::PinnedLauncher;
use crate::engine::{
    direct_abi::{pin, Pinned},
    direct_graph::{exact, rows_space},
    nemochonk::experts::{
        dense::{emit_fp8_nk_rows, DenseFfnConfig, DenseFfnScratchLayout, PrecomputedDenseInput},
        direct_kernels::{space_1d, K},
        weights::{DenseFfnWeightSpans, DensePrecision},
    },
};
use g2cf_exec::{
    arena::Span,
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    tpc::{
        Element::{Bf16, Fp8_143, F32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

const OPERANDS: &[Operand] = &[
    Input(Bf16),
    Input(Bf16),
    Input(F32),
    Output(Fp8_143),
    Output(F32),
];

const SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: pin("5252f30d97f47361941163f25e4e8ed1a3f3c295865858b5664b2db9d319136d4fc51b0200816faf698ddf6cfa74257c"),
    operands: OPERANDS,
    scalar_words: 1,
    validate: validate_descale_relu2_fp8,
};

pub(crate) const FILE: &str = "nc_fp8_descale_relu2_fp8_gaudi2.o";

// TODO(rusty-bends-overhaul): prove `n > 0 && n % 256 == 0`, `rows > 0`, 1 scalar `clamp_bits`,
// and `space == rows_space(rows)` covers `0..rows` disjointly for `nc_fp8_descale_relu2_fp8`.
fn validate_descale_relu2_fp8(
    t: &[Tensor],
    s_words: &[u32],
    sp: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    if s_words.len() != 1 {
        return Err(PacketError::Job);
    }
    let x = t.first().ok_or(PacketError::Job)?;
    let (n, rows) = (x.size[0], x.size[1]);
    if n == 0 || !n.is_multiple_of(256) || rows == 0 {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[n, rows]),
            (Bf16, &[n]),
            (F32, &[64, rows]),
            (Fp8_143, &[n, rows]),
            (F32, &[64, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

/// Emits `nc_fp8_descale_relu2_fp8_gaudi2.o` (zero-SFU Large-VLM fused descale + clamped ReLU^2 +
/// dynamic per-row FP8-143 quantization).
// TODO(rusty-bends-overhaul): `out_fp8` and `act_scale` are pairwise disjoint from each other and
// from all inputs, 128B-aligned, with `n > 0 && n % 256 == 0` and `rows > 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_descale_relu2_fp8(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    n: u32,
    rows: u32,
    clamp_scale: f32,
    x_raw: Span,
    s_w1: Span,
    s_x: Span,
    out_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if out_fp8.overlaps(act_scale)
        || out_fp8.overlaps(x_raw)
        || out_fp8.overlaps(s_w1)
        || out_fp8.overlaps(s_x)
        || act_scale.overlaps(x_raw)
        || act_scale.overlaps(s_w1)
        || act_scale.overlaps(s_x)
    {
        return Err(
            "emit_fp8_descale_relu2_fp8 requires outputs disjoint from each other and inputs"
                .into(),
        );
    }
    let space = rows_space(rows);
    let tensors = [
        Tensor::dense(x_raw, &[n, rows]),
        Tensor::dense(s_w1, &[n]),
        Tensor::dense(s_x, &[64, rows]),
        Tensor::dense(out_fp8, &[n, rows]),
        Tensor::dense(act_scale, &[64, rows]),
    ]
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .map_err(|e| format!("{FILE}: {e:?}"))?;
    let scalars = [clamp_scale.to_bits()];
    validate_descale_relu2_fp8(&tensors, &scalars, &space)
        .map_err(|e| format!("{FILE} invalid shape n={n} rows={rows}: {e:?}"))?;
    let pinned = Pinned { file: FILE, spec: SPEC, scalars: &[], space };
    on_pinned(&pinned)?;
    let launch = launcher.launch_pinned(&pinned, &tensors, &scalars)?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(launch), after: after.to_vec() });
    Ok(idx)
}

/// Output of [`emit_dense_ffn_fused_fp8_raw`]: raw unscaled `w2` BF16 output plus `(w2_scale, s_a)`
/// scales and producer deps, ready for fused `emit_wres_wrs_rn*` or `K::NcWresWriteS`.
pub(crate) struct FusedFp8DenseOutput {
    pub(crate) u_raw: Span,
    pub(crate) w2_scale: Span,
    pub(crate) act_scale: Span,
    pub(crate) deps: Vec<usize>,
}

/// Emits an FP8 Dense FFN (`[optional NcWresReadNormFp8] -> w1 -> nc_fp8_descale_relu2_fp8 -> w2`)
/// without emitting the trailing wide-residual write, returning `(u_raw, w2_scale, s_a, deps)` so
/// callers can fuse the scaled write directly into the next block's read+norm via `emit_wres_wrs_rn*`.
/// `activation` is SRAM for what the second matrix reads, or `None` for `scratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_dense_ffn_fused_fp8_raw(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    cfg: &DenseFfnConfig,
    w: &DenseFfnWeightSpans,
    streams_in: Span,
    scratch: Span,
    activation: Option<Span>,
    rows: u32,
    after: &[usize],
    precomputed: Option<PrecomputedDenseInput>,
    nodes: &mut Vec<Node>,
) -> Result<FusedFp8DenseOutput, String> {
    if cfg.dense_precision != DensePrecision::Fp8 {
        return Err("emit_dense_ffn_fused_fp8_raw requires DensePrecision::Fp8".into());
    }
    if rows == 0 {
        return Err("emit_dense_ffn_fused_fp8_raw requires rows > 0".into());
    }
    let sc = DenseFfnScratchLayout::plan(cfg, rows)?;
    if scratch.bytes() < sc.total_bytes {
        return Err(format!(
            "Dense FFN block {} scratch {} < required {} for {rows} rows",
            cfg.block_idx,
            scratch.bytes(),
            sc.total_bytes
        ));
    }
    let ff_h = sc.ff_h.bind(scratch)?;
    let ff_a = crate::engine::nemochonk::experts::activation::panel(activation, rows, scratch, sc.ff_a)?;
    let u_raw = sc.u_out.bind(scratch)?;
    let s_a = sc.s_a.ok_or("FP8 DenseFfnScratchLayout missing s_a")?.bind(scratch)?;
    let w1_sc = w.w1_scale.ok_or("FP8 Dense FFN missing w1_scale weight span")?;
    let w2_sc = w.w2_scale.ok_or("FP8 Dense FFN missing w2_scale weight span")?;

    let (h_in, s_x, h_deps) = match precomputed {
        Some(PrecomputedDenseInput::Fp8 { h_in_fp8, s_x, deps }) => (h_in_fp8, s_x, deps),
        Some(PrecomputedDenseInput::Bf16 { .. }) => {
            return Err("FP8 Dense FFN cannot consume BF16 precomputed input".into());
        }
        None => {
            let h_in = sc.h_in.bind(scratch)?;
            let s_x = sc.s_x.ok_or("FP8 DenseFfnScratchLayout missing s_x")?.bind(scratch)?;
            let l_rn = launcher.launch(
                K::NcWresReadNormFp8,
                &[
                    (streams_in, &[cfg.dim, cfg.num_streams, rows]),
                    (w.ffn_read_logit, &[cfg.num_streams]),
                    (w.ffn_norm_w, &[cfg.dim]),
                    (h_in, &[cfg.dim, rows]),
                    (s_x, &[64, rows]),
                ],
                &[cfg.norm_eps.to_bits()],
                space_1d(rows)?,
            )?;
            let n_rn = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rn), after: after.to_vec() });
            (h_in, s_x, vec![n_rn])
        }
    };

    let n_w1 = emit_fp8_nk_rows(rows, cfg.dim, cfg.hidden_dim, [h_in, w.w1, ff_h], &h_deps, nodes)?;
    let n_act = emit_fp8_descale_relu2_fp8(
        launcher,
        on_pinned,
        cfg.hidden_dim,
        rows,
        cfg.clamp_scale,
        ff_h,
        w1_sc,
        s_x,
        ff_a,
        s_a,
        &n_w1,
        nodes,
    )?;
    let n_w2 = emit_fp8_nk_rows(rows, cfg.hidden_dim, cfg.dim, [ff_a, w.w2, u_raw], &[n_act], nodes)?;
    Ok(FusedFp8DenseOutput { u_raw, w2_scale: w2_sc, act_scale: s_a, deps: n_w2 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_graph::Take;
    use g2cf_exec::arena::Arena;

    #[test]
    fn fp8_descale_relu2_fp8_validates_all_nano_and_flash_widths_and_rejects_bad_shapes() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
        let mut t = Take { from: arena.backing(), used: 0 };
        let x_raw = t.take(22528, 1024, 2).unwrap();
        let s_w1 = t.take(22528, 1, 2).unwrap();
        let s_x = t.take(64, 1024, 4).unwrap();
        let out_fp8 = t.take(22528, 1024, 1).unwrap();
        let act_sc = t.take(64, 1024, 4).unwrap();
        let cl = [16.0f32.to_bits()];

        for n in [4096u32, 7168, 12288, 22528] {
            for rows in [1u32, 4, 16, 64, 992, 1024] {
                let ts = [
                    Tensor::dense(x_raw.subspan(0, u64::from(n * rows) * 2).unwrap(), &[n, rows]).unwrap(),
                    Tensor::dense(s_w1.subspan(0, u64::from(n) * 2).unwrap(), &[n]).unwrap(),
                    Tensor::dense(s_x.subspan(0, u64::from(64 * rows) * 4).unwrap(), &[64, rows]).unwrap(),
                    Tensor::dense(out_fp8.subspan(0, u64::from(n * rows)).unwrap(), &[n, rows]).unwrap(),
                    Tensor::dense(act_sc.subspan(0, u64::from(64 * rows) * 4).unwrap(), &[64, rows]).unwrap(),
                ];
                let sp = rows_space(rows);
                validate_descale_relu2_fp8(&ts, &cl, &sp).unwrap();
            }
        }

        // Negative: non-256-multiple N, wrong scalar count, mismatched space.
        let bad_n = 128u32;
        let ts_bad = [
            Tensor::dense(x_raw.subspan(0, u64::from(bad_n) * 2).unwrap(), &[bad_n, 1]).unwrap(),
            Tensor::dense(s_w1.subspan(0, u64::from(bad_n) * 2).unwrap(), &[bad_n]).unwrap(),
            Tensor::dense(s_x.subspan(0, 64 * 4).unwrap(), &[64, 1]).unwrap(),
            Tensor::dense(out_fp8.subspan(0, u64::from(bad_n)).unwrap(), &[bad_n, 1]).unwrap(),
            Tensor::dense(act_sc.subspan(0, 64 * 4).unwrap(), &[64, 1]).unwrap(),
        ];
        assert!(validate_descale_relu2_fp8(&ts_bad, &cl, &rows_space(1)).is_err());

        let ts_ok = [
            Tensor::dense(x_raw.subspan(0, 4096 * 2).unwrap(), &[4096, 1]).unwrap(),
            Tensor::dense(s_w1.subspan(0, 4096 * 2).unwrap(), &[4096]).unwrap(),
            Tensor::dense(s_x.subspan(0, 64 * 4).unwrap(), &[64, 1]).unwrap(),
            Tensor::dense(out_fp8.subspan(0, 4096).unwrap(), &[4096, 1]).unwrap(),
            Tensor::dense(act_sc.subspan(0, 64 * 4).unwrap(), &[64, 1]).unwrap(),
        ];
        assert!(validate_descale_relu2_fp8(&ts_ok, &[], &rows_space(1)).is_err());
        assert!(validate_descale_relu2_fp8(&ts_ok, &cl, &rows_space(4)).is_err());
    }
}

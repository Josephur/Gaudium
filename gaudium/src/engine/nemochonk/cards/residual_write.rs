//! One write to the residual streams, for every step of a stage: with one update or two, in BF16 or
//! as the raw product of FP8 weights with its scales, alone or in one launch with the read and norm
//! of the part that follows.

use super::decode_cache::PinnedLauncher;
use super::direct_stage::ScratchBump;
use super::fp8_ffn_fused::emit_dense_ffn_fused_fp8_raw;
use super::fp8_linear::emit_fp8_linear_raw_bump;
use super::wres_fused::{
    emit_wres_wr2_rn, emit_wres_wr2_rn2, emit_wres_wr2_scaled_rn, emit_wres_wr2_scaled_rn2,
    emit_wres_wr2_scaled_rn2_dual, emit_wres_wr2_scaled_rn_dual, emit_wres_wr2_scaled_rn_fp8,
    emit_wres_wr_rn, emit_wres_wr_rn2, emit_wres_wr_rn2_dual, emit_wres_wr_rn_dual,
    emit_wres_wr_rn_fp8, emit_wres_wrs_rn, emit_wres_wrs_rn2, emit_wres_wrs_rn2_dual,
    emit_wres_wrs_rn_dual, emit_wres_wrs_rn_fp8,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::experts::dense::{
    emit_dense_ffn_precomputed, emit_wres_write, DenseFfnConfig, PrecomputedDenseInput,
};
use crate::engine::nemochonk::experts::direct_kernels::{space_2d, K};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::{DenseFfnWeightSpans, DensePrecision};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
};

/// The sizes every residual step of one program shares.
#[derive(Clone, Copy)]
pub(in crate::engine::nemochonk::cards) struct ResidualShape {
    pub(in crate::engine::nemochonk::cards) d: u32,
    pub(in crate::engine::nemochonk::cards) s: u32,
    pub(in crate::engine::nemochonk::cards) rows: u32,
    pub(in crate::engine::nemochonk::cards) max_forget: f32,
    pub(in crate::engine::nemochonk::cards) norm_eps: f32,
}

/// A write to the residual streams that waits for the read after it, or for the end of its program.
// TODO(rusty-bends-overhaul): every span in `ResidualWrite` (including `u0`, `u1` and both scales) is
// allocated monotonically inside the current program and remains live and disjoint until the write
// is emitted, before any reset of its scratch.
pub(in crate::engine::nemochonk::cards) struct ResidualWrite {
    pub(in crate::engine::nemochonk::cards) r_in: Span,
    pub(in crate::engine::nemochonk::cards) u0: Span,
    /// The weight and row scales of `u0`, when it is the raw product of FP8 weights. Never with `u1`.
    pub(in crate::engine::nemochonk::cards) u0_scale: Option<(Span, Span)>,
    pub(in crate::engine::nemochonk::cards) u1: Option<Span>,
    /// The same for `u1`.
    pub(in crate::engine::nemochonk::cards) u1_scale: Option<(Span, Span)>,
    pub(in crate::engine::nemochonk::cards) write_logit: Span,
    pub(in crate::engine::nemochonk::cards) retention_logit: Span,
    pub(in crate::engine::nemochonk::cards) r_out: Span,
    pub(in crate::engine::nemochonk::cards) deps: Vec<usize>,
}

/// What the launch of a write also reads and norms: the rows of the next part, in the formats that
/// have a buffer, and a second BF16 read `[read logit, norm weight, rows]`.
#[derive(Clone, Copy)]
pub(in crate::engine::nemochonk::cards) struct NextRead {
    pub(in crate::engine::nemochonk::cards) logit: Span,
    pub(in crate::engine::nemochonk::cards) norm_w: Span,
    pub(in crate::engine::nemochonk::cards) bf16: Option<Span>,
    pub(in crate::engine::nemochonk::cards) fp8: Option<[Span; 2]>,
    pub(in crate::engine::nemochonk::cards) second: Option<[Span; 3]>,
}

impl NextRead {
    /// The read of a part that takes its rows in one format.
    pub(in crate::engine::nemochonk::cards) fn of_part(
        precision: DensePrecision,
        [logit, norm_w]: [Span; 2],
        ResidualShape { d, rows, .. }: ResidualShape,
        sc: &mut ScratchBump,
    ) -> Result<Self, String> {
        let (bf16, fp8) = match precision {
            DensePrecision::Bf16 => (Some(sc.take(d, rows, 2)?), None),
            DensePrecision::Fp8 => (None, Some([sc.take(d, rows, 1)?, sc.take(64, rows, 4)?])),
        };
        Ok(Self { logit, norm_w, bf16, fp8, second: None })
    }

    /// The rows the launch `node` leaves for a dense block.
    pub(in crate::engine::nemochonk::cards) fn dense_input(&self, node: usize) -> Option<PrecomputedDenseInput> {
        let deps = vec![node];
        match (self.fp8, self.bf16) {
            (Some([h_in_fp8, s_x]), _) => Some(PrecomputedDenseInput::Fp8 { h_in_fp8, s_x, deps }),
            (None, Some(h_in)) => Some(PrecomputedDenseInput::Bf16 { h_in, deps }),
            (None, None) => None,
        }
    }
}

impl ResidualWrite {
    /// The write of one update `(rows, scales of a raw FP8 product)`.
    pub(in crate::engine::nemochonk::cards) fn one(
        [r_in, r_out]: [Span; 2],
        (u0, u0_scale): (Span, Option<(Span, Span)>),
        [write_logit, retention_logit]: [Span; 2],
        deps: Vec<usize>,
    ) -> Self {
        Self { r_in, u0, u0_scale, u1: None, u1_scale: None, write_logit, retention_logit, r_out, deps }
    }

    /// Whether a launch with this write can also leave FP8 rows for the next part.
    pub(in crate::engine::nemochonk::cards) fn can_read_fp8(&self) -> bool {
        self.u1.is_none() || self.u1_scale.is_some()
    }

    /// Emits the write, in one launch with `next` where there is one. Gives its node.
    // TODO(rusty-bends-overhaul): a scale of an update is never dropped: each arm passes the scales it matched.
    pub(in crate::engine::nemochonk::cards) fn emit(
        &self,
        launcher: &dyn PinnedLauncher,
        on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
        ResidualShape { d, s, rows, max_forget, norm_eps }: ResidualShape,
        next: Option<NextRead>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let Some(read) = next else {
            return self.emit_alone(launcher, [d, s, rows], max_forget, nodes);
        };
        let no_kernel = |update: &str| Err(format!("no residual launch writes {update} and reads the next part in its formats"));
        let parts = (read.second, read.bf16, read.fp8);
        match (self.u1, self.u1_scale, self.u0_scale) {
            (None, _, None) => match parts {
                (None, Some(h), None) => emit_wres_wr_rn(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, &self.deps, nodes,
                ),
                (None, None, Some([x, scale])) => emit_wres_wr_rn_fp8(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, x, scale, &self.deps, nodes,
                ),
                (None, Some(h), Some([x, scale])) => emit_wres_wr_rn_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, x, scale, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), None) => emit_wres_wr_rn2(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), Some([x, scale])) => emit_wres_wr_rn2_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, x, scale, &self.deps, nodes,
                ),
                _ => no_kernel("one update"),
            },
            (None, _, Some((s_w, s_a))) => match parts {
                (None, Some(h), None) => emit_wres_wrs_rn(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, &self.deps, nodes,
                ),
                (None, None, Some([x, scale])) => emit_wres_wrs_rn_fp8(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, x, scale, &self.deps, nodes,
                ),
                (None, Some(h), Some([x, scale])) => emit_wres_wrs_rn_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, x, scale, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), None) => emit_wres_wrs_rn2(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), Some([x, scale])) => emit_wres_wrs_rn2_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, x, scale, &self.deps, nodes,
                ),
                _ => no_kernel("one scaled update"),
            },
            (Some(u1), None, None) => match parts {
                (None, Some(h), None) => emit_wres_wr2_rn(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), None) => emit_wres_wr2_rn2(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, &self.deps, nodes,
                ),
                _ => no_kernel("two BF16 updates"),
            },
            (Some(u1), Some((s_w, s_a)), None) => match parts {
                (None, Some(h), None) => emit_wres_wr2_scaled_rn(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, &self.deps, nodes,
                ),
                (None, None, Some([x, scale])) => emit_wres_wr2_scaled_rn_fp8(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, x, scale, &self.deps, nodes,
                ),
                (None, Some(h), Some([x, scale])) => emit_wres_wr2_scaled_rn_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, self.r_out, h, x, scale, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), None) => emit_wres_wr2_scaled_rn2(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, &self.deps, nodes,
                ),
                (Some([logit2, norm2, h2]), Some(h), Some([x, scale])) => emit_wres_wr2_scaled_rn2_dual(
                    launcher, on_pinned, d, s, rows, max_forget, norm_eps, self.r_in, self.u0, u1, s_w, s_a, self.write_logit,
                    self.retention_logit, read.logit, read.norm_w, logit2, norm2, self.r_out, h, h2, x, scale, &self.deps, nodes,
                ),
                _ => no_kernel("two updates"),
            },
            (Some(_), _, Some(_)) => no_kernel("a scaled first update beside a second one"),
        }
    }

    fn emit_alone(
        &self,
        launcher: &dyn PinnedLauncher,
        [d, s, rows]: [u32; 3],
        max_forget: f32,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let (streams, row, column, scale) = ([d, s, rows], [d, rows], [d], [64, rows]);
        let logits = [s];
        let mut operands: Vec<(Span, &[u32])> = vec![(self.r_in, &streams), (self.u0, &row)];
        let kernel = match (self.u1, self.u1_scale, self.u0_scale) {
            (None, _, None) => {
                return emit_wres_write(
                    launcher, d, s, rows, max_forget, self.r_in, self.u0, self.write_logit, self.retention_logit,
                    self.r_out, &self.deps, nodes,
                );
            }
            (None, _, Some((s_w, s_a))) => {
                operands.extend([(s_w, &column[..]), (s_a, &scale[..])]);
                K::NcWresWriteS
            }
            (Some(u1), None, None) => {
                operands.push((u1, &row));
                K::NcWresWrite2
            }
            (Some(u1), Some((s_w, s_a)), None) => {
                operands.extend([(u1, &row[..]), (s_w, &column[..]), (s_a, &scale[..])]);
                K::NcWresWrite2S
            }
            (Some(_), _, Some(_)) => return Err("no residual launch writes a scaled first update beside a second one".into()),
        };
        operands.extend([(self.write_logit, &logits[..]), (self.retention_logit, &logits[..]), (self.r_out, &streams[..])]);
        let launch = launcher.launch(kernel, &operands, &[max_forget.to_bits()], space_2d(d / 128, rows)?)?;
        nodes.push(Node { op: Operation::Tpc(launch), after: self.deps.clone() });
        Ok(nodes.len() - 1)
    }
}

/// The last product of a mixer, `x` of width `k` into the update `u`, for a [`ResidualWrite`]: gives
/// the scales the write applies to a raw FP8 product, and the last nodes.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_update_product(
    launcher: &dyn PinnedLauncher,
    precision: DensePrecision,
    [rows, k, d]: [u32; 3],
    [x, w, u]: [Span; 3],
    w_scale: Option<Span>,
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<(Option<(Span, Span)>, Vec<usize>), String> {
    match precision {
        DensePrecision::Bf16 => Ok((None, emit_bf16_nk_rows(rows, k, d, [x, w, u], after, nodes)?)),
        DensePrecision::Fp8 => {
            let w_scale = w_scale.ok_or("an FP8 mixer without the scale of its last product")?;
            let (row_scale, tails) = emit_fp8_linear_raw_bump(launcher, rows, k, d, x, w, u, after, sc, nodes)?;
            Ok((Some((w_scale, row_scale)), tails))
        }
    }
}

/// The dense part of a block from `post_mixer` to `out`. In FP8 its write may stay open for the next
/// block (`open`), which then has no last nodes yet; BF16 writes at once.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_dense_part(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    shape: ResidualShape,
    cfg: &DenseFfnConfig,
    w: &DenseFfnWeightSpans,
    [post_mixer, out]: [Span; 2],
    scratch: Span,
    after: &[usize],
    input: Option<PrecomputedDenseInput>,
    open: Option<&mut Option<ResidualWrite>>,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if cfg.dense_precision == DensePrecision::Bf16 {
        return Ok(vec![emit_dense_ffn_precomputed(
            launcher, cfg, w, post_mixer, out, scratch, shape.rows, after, input, nodes,
        )?]);
    }
    let ffn = emit_dense_ffn_fused_fp8_raw(
        launcher, on_pinned, cfg, w, post_mixer, scratch, None, shape.rows, after, input, nodes,
    )?;
    let write = ResidualWrite::one(
        [post_mixer, out],
        (ffn.u_raw, Some((ffn.w2_scale, ffn.act_scale))),
        [w.ffn_write_logit, w.ffn_retention_logit],
        ffn.deps,
    );
    match open {
        Some(open) => {
            *open = Some(write);
            Ok(Vec::new())
        }
        None => Ok(vec![write.emit(launcher, on_pinned, shape, None, nodes)?]),
    }
}

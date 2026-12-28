//! A dense layer of a prompt tile.
use super::compile::emit_mixer_write_boundary;
use super::layout::{NextReadSpec, PlannedPrefillDag};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::PinnedLauncher;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_ffn_fused::emit_dense_ffn_fused_fp8_raw;
use crate::engine::nemochonk::cards::residual_write::ResidualShape;
use crate::engine::nemochonk::experts::activation;
use crate::engine::nemochonk::experts::dense::{
    emit_wres_read_norm, DenseFfnConfig, DenseFfnScratchLayout, PrecomputedDenseInput,
};
use crate::engine::nemochonk::experts::weights::DenseFfnWeightSpans;
use crate::engine::nemochonk::experts::direct_kernels::{space_2d, K};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
};

/// What the write before a dense layer read and normed for all rows of the tile.
#[derive(Clone, Copy, Default)]
pub(super) struct DenseInput {
    pub bf16: Option<Span>,
    /// The rows and their scales.
    pub fp8: Option<(Span, Span)>,
}

impl DenseInput {
    // TODO(rusty-bends-overhaul): both formats hold the same rows of their buffers.
    pub(super) fn slice(self, d: u32, first: u32, rows: u32) -> Result<Self, String> {
        let cut = |s: Span, row_bytes: u32| {
            s.subspan(u64::from(first) * u64::from(row_bytes), u64::from(rows) * u64::from(row_bytes)).map_err(|e| e.to_string())
        };
        Ok(Self {
            bf16: self.bf16.map(|h| cut(h, d * 2)).transpose()?,
            fp8: self.fp8.map(|(x, scale)| Ok::<_, String>((cut(x, d)?, cut(scale, 64 * 4)?))).transpose()?,
        })
    }
}

/// The program of the `shape.rows` rows that a dense layer reads from the streams `from` and writes
/// to `to`. `on_chip` holds its activations when the settings and the width allow it.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_dense_rows(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    cfg: &DenseFfnConfig,
    w: &DenseFfnWeightSpans,
    on_chip: Option<Span>,
    shape: ResidualShape,
    [from, to]: [Span; 2],
    input: DenseInput,
    next: NextReadSpec,
    work: Span,
) -> Result<PlannedPrefillDag, String> {
    let ResidualShape { d, s, rows, max_forget, norm_eps } = shape;
    let layout = DenseFfnScratchLayout::plan(cfg, rows)?;
    let scratch = ScratchBump::new(work).alloc(layout.total_bytes)?;
    let mut nodes = Vec::new();
    let (update, update_scale, deps) = if cfg.dense_precision == DensePrecision::Bf16 {
        let (h, after) = match input.bf16 {
            Some(h) => (h, Vec::new()),
            None => {
                let h = layout.h_in.bind(scratch)?;
                let read = emit_wres_read_norm(
                    launcher, d, s, rows, norm_eps, from, w.ffn_read_logit, w.ffn_norm_w, h, &[], &mut nodes,
                )?;
                (h, vec![read])
            }
        };
        let hidden = layout.ff_h.bind(scratch)?;
        let active = activation::panel(on_chip, rows, scratch, layout.ff_a)?;
        let update = layout.u_out.bind(scratch)?;
        let up = emit_bf16_nk_rows(rows, d, cfg.hidden_dim, [h, w.w1, hidden], &after, &mut nodes)?;
        let relu = launcher.launch(
            K::NcRelu2,
            &[(hidden, &[cfg.hidden_dim, rows]), (active, &[cfg.hidden_dim, rows])],
            &[cfg.clamp_scale.to_bits()],
            space_2d(cfg.hidden_dim / 128, rows)?,
        )?;
        nodes.push(Node { op: Operation::Tpc(relu), after: up });
        let relu = [nodes.len() - 1];
        let down = emit_bf16_nk_rows(rows, cfg.hidden_dim, d, [active, w.w2, update], &relu, &mut nodes)?;
        (update, None, down)
    } else {
        let ready = input.fp8.map(|(h_in_fp8, s_x)| PrecomputedDenseInput::Fp8 { h_in_fp8, s_x, deps: Vec::new() });
        let ffn = emit_dense_ffn_fused_fp8_raw(launcher, on_pinned, cfg, w, from, scratch, on_chip, rows, &[], ready, &mut nodes)?;
        (ffn.u_raw, Some((ffn.w2_scale, ffn.act_scale)), ffn.deps)
    };
    emit_mixer_write_boundary(
        launcher, on_pinned, d, s, rows, max_forget, norm_eps, from, update, update_scale, w.ffn_write_logit,
        w.ffn_retention_logit, to, next, &deps, &mut nodes,
    )?;
    Ok(PlannedPrefillDag::compute(nodes, Vec::new()))
}

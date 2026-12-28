//! The normed input of a mixer in the formats its products read, for every step of a stage.

use super::stage_plan::PinnedLauncher;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::{
    emit_fp8_fanout_fused_from_quant_bump, emit_quant_bf16_row,
};
use crate::engine::nemochonk::cards::wres_fused::emit_wres_read_norm_dual;
use crate::engine::nemochonk::experts::dense::emit_wres_read_norm;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, K};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

/// What a launch before a mixer read and normed for it.
#[derive(Clone)]
pub(in crate::engine::nemochonk::cards) struct MixerInput {
    /// The BF16 rows. A mixer whose products are all FP8 and that scans no index has none.
    pub(in crate::engine::nemochonk::cards) bf16: Option<Span>,
    /// The FP8 rows and their row scales.
    pub(in crate::engine::nemochonk::cards) fp8: Option<[Span; 2]>,
    /// The nodes that write them.
    pub(in crate::engine::nemochonk::cards) deps: Vec<usize>,
}

/// The formats a mixer reads its input in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::engine::nemochonk::cards) enum MixerFormats {
    Bf16,
    /// FP8 products beside BF16 readers (the gates of a GDP block, or an index scan).
    Both,
    Fp8,
}

impl MixerFormats {
    // TODO(rusty-bends-overhaul): a mixer with a BF16 reader never gets its input in FP8 alone.
    pub(in crate::engine::nemochonk::cards) fn of(fp8_products: bool, bf16_reader: bool) -> Self {
        match (fp8_products, bf16_reader) {
            (false, _) => Self::Bf16,
            (true, true) => Self::Both,
            (true, false) => Self::Fp8,
        }
    }
}

impl MixerInput {
    /// Reads and norms the input of a mixer in one launch of its own.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards) fn read(
        launcher: &dyn PinnedLauncher,
        on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
        formats: MixerFormats,
        shape: [u32; 3],
        norm_eps: f32,
        from: [Span; 3],
        after: &[usize],
        sc: &mut ScratchBump,
        nodes: &mut Vec<Node>,
    ) -> Result<Self, String> {
        let [d, _, rows] = shape;
        let bf16 = if formats == MixerFormats::Fp8 { None } else { Some(sc.take(d, rows, 2)?) };
        let fp8 = if formats == MixerFormats::Bf16 { None } else { Some([sc.take(d, rows, 1)?, sc.take(64, rows, 4)?]) };
        Self { bf16, fp8, deps: Vec::new() }.fill(launcher, on_pinned, shape, norm_eps, from, after, nodes)
    }

    /// Fills these buffers from the streams `[dim, streams, rows]`: one launch that reads and norms
    /// them in the formats that have a buffer.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards) fn fill(
        self,
        launcher: &dyn PinnedLauncher,
        on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
        [d, s, rows]: [u32; 3],
        norm_eps: f32,
        [streams, read_logit, norm_w]: [Span; 3],
        after: &[usize],
        nodes: &mut Vec<Node>,
    ) -> Result<Self, String> {
        let node = match (self.bf16, self.fp8) {
            (Some(h), None) => {
                emit_wres_read_norm(launcher, d, s, rows, norm_eps, streams, read_logit, norm_w, h, after, nodes)?
            }
            (Some(h), Some([x, scale])) => emit_wres_read_norm_dual(
                launcher, on_pinned, d, s, rows, norm_eps, streams, read_logit, norm_w, h, x, scale, after, nodes,
            )?,
            (None, Some([x, scale])) => {
                let launch = launcher.launch(
                    K::NcWresReadNormFp8,
                    &[
                        (streams, &[d, s, rows]),
                        (read_logit, &[s]),
                        (norm_w, &[d]),
                        (x, &[d, rows]),
                        (scale, &[64, rows]),
                    ],
                    &[norm_eps.to_bits()],
                    space_1d(rows)?,
                )?;
                nodes.push(Node { op: Operation::Tpc(launch), after: after.to_vec() });
                nodes.len() - 1
            }
            (None, None) => return Err("internal: a mixer input in no format".into()),
        };
        Ok(Self { deps: vec![node], ..self })
    }

    /// The `rows` rows from `first` on, of width `d`.
    // TODO(rusty-bends-overhaul): both formats of a slice hold the same rows of their buffers.
    pub(in crate::engine::nemochonk::cards) fn slice(&self, d: u32, first: u32, rows: u32) -> Result<Self, String> {
        let cut = |span: Span, row_bytes: u64| {
            span.subspan(u64::from(first) * row_bytes, u64::from(rows) * row_bytes).map_err(|e| e.to_string())
        };
        Ok(Self {
            bf16: self.bf16.map(|h| cut(h, u64::from(d) * 2)).transpose()?,
            fp8: match self.fp8 {
                Some([x, scale]) => Some([cut(x, u64::from(d))?, cut(scale, 64 * 4)?]),
                None => None,
            },
            deps: self.deps.clone(),
        })
    }

    /// The BF16 rows, for a reader that takes nothing else.
    pub(in crate::engine::nemochonk::cards) fn rows(&self) -> Result<Span, String> {
        self.bf16.ok_or_else(|| "a mixer that reads BF16 got its input in FP8 alone".to_string())
    }

    /// The FP8 products `(output size, weights, weight scale, output)` of the input. They read the
    /// rows a launch before them already converted, or else one conversion for all of them. One launch
    /// scales the products of a group back, so a group of several waits for all its products. Gives the
    /// last node of each group.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards) fn emit_fp8_products(
        &self,
        launcher: &dyn PinnedLauncher,
        on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
        rows: u32,
        d: u32,
        groups: &[&[(u32, Span, Span, Span)]],
        after: &[usize],
        sc: &mut ScratchBump,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let quant;
        let ([x, scale], after) = match self.fp8 {
            Some(rows) => (rows, after),
            None => {
                let (x, scale) = (sc.take(d, rows, 1)?, sc.take(64, rows, 4)?);
                quant = [emit_quant_bf16_row(launcher, rows, d, self.rows()?, x, scale, after, nodes)?];
                ([x, scale], &quant[..])
            }
        };
        let mut last = Vec::with_capacity(groups.len());
        for products in groups {
            last.extend(emit_fp8_fanout_fused_from_quant_bump(
                launcher, on_pinned, rows, d, x, scale, products, after, sc, nodes,
            )?);
        }
        Ok(last)
    }
}

//! The programs of the FP8 path that run a chunk phase after phase, and the one that combines chunks.

use super::schedule::{DeferredV2Write2, V2JoinedInput, V2JoinedOutput, WideMoeSchedule};
use super::steps_v2::{BankTurns, V2Steps};
use crate::engine::nemochonk::experts::direct_kernels::KernelLauncher;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Node;

/// The slots and waves of one chunk, and which ends of the block it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct V2ChunkPart {
    pub(super) s0: u32,
    pub(super) s_cnt: u32,
    pub(super) w0: u32,
    pub(super) w_cnt: u32,
    pub(super) with_pre: bool,
    pub(super) with_post: bool,
}

impl WideMoeSchedule {
    /// Emits one V2 Pass 4b FP8-143 living-row chunk with compact 4-word `slot_meta` and explicit
    /// bank-reuse WAR edges (ready for `with_tiled_reuse` / `prepare_tiled_windows_reusing`).
    /// `prev_bank_readers` holds what read the banks last and is left with what reads them now.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_v2_chunk(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        residuals: [Span; 3],
        chunk: V2ChunkPart,
        joined: Option<&V2JoinedInput>,
        prev_bank_readers: &mut [Vec<usize>; 2],
        nodes: &mut Vec<Node>,
    ) -> Result<V2JoinedOutput, String> {
        self.emit_v2_chunk_with_prev_as(
            launcher,
            cfg,
            w,
            residuals,
            chunk,
            joined,
            prev_bank_readers,
            &mut None,
            false,
            nodes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_v2_chunk_with_prev(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        residuals: [Span; 3],
        chunk: V2ChunkPart,
        joined: Option<&V2JoinedInput>,
        prev_bank_readers: &mut [Vec<usize>; 2],
        prev_compact_mme: &mut Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<V2JoinedOutput, String> {
        self.emit_v2_chunk_with_prev_as(
            launcher,
            cfg,
            w,
            residuals,
            chunk,
            joined,
            prev_bank_readers,
            prev_compact_mme,
            false,
            nodes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_v2_chunk_with_prev_as(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        [r_block_in, r_post_mixer, r_out]: [Span; 3],
        chunk: V2ChunkPart,
        joined: Option<&V2JoinedInput>,
        prev_bank_readers: &mut [Vec<usize>; 2],
        prev_compact_mme: &mut Option<usize>,
        forced_routes: bool,
        nodes: &mut Vec<Node>,
    ) -> Result<V2JoinedOutput, String> {
        let steps = V2Steps::of(self, launcher, cfg, w)?;
        let (mut planned, mut split) = (None, None);
        if chunk.with_pre {
            let (h_shortcut, read) = match joined.and_then(|j| j.precomputed_h_shortcut.clone()) {
                Some(ready) => ready,
                None => {
                    let after = joined.map(|j| j.block_in_tails.clone()).unwrap_or_default();
                    steps.read_shortcut(r_block_in, after, nodes)?
                }
            };
            let (plan, mut down) = if forced_routes {
                let down = steps.down_only(h_shortcut, &read, nodes)?;
                (steps.plan_slots(Vec::new(), nodes)?, down)
            } else {
                let [router, down] = steps.router_and_down(h_shortcut, &read, nodes)?;
                (steps.route(router, nodes)?, down)
            };
            let plan = steps.place(plan, nodes)?;
            down.push(plan);
            planned = Some(plan);
            split = Some(steps.split(down, nodes)?);
        }

        let banks = joined.map_or([self.banks[0], self.banks[1]], |j| j.stage_banks);
        let mut banks = BankTurns::new(banks, prev_bank_readers, planned);
        let last = steps.waves_with_prev(
            [chunk.s0, chunk.s_cnt, chunk.w0, chunk.w_cnt],
            &mut banks,
            split,
            prev_compact_mme,
            nodes,
        )?;
        if chunk.with_post {
            self.emit_v2_post(&steps, r_post_mixer, r_out, &last, joined, nodes)
        } else {
            Ok(V2JoinedOutput { out_tails: Vec::new(), deferred_write2: None })
        }
    }

    pub(super) fn emit_v2_post(
        &self,
        steps: &V2Steps<'_>,
        r_post_mixer: Span,
        r_out: Span,
        after: &[usize],
        joined: Option<&V2JoinedInput>,
        nodes: &mut Vec<Node>,
    ) -> Result<V2JoinedOutput, String> {
        let mut written = steps.routed_sum(after, nodes)?;
        let fp8 = steps.cfg.shared_precision == DensePrecision::Fp8;
        let normed = joined.and_then(|j| {
            if fp8 {
                j.precomputed_h_shared_fp8.clone().map(|(h, scale, made)| (h, Some(scale), made))
            } else {
                j.precomputed_h_shared.clone().map(|(h, made)| (h, None, made))
            }
        });
        let after = joined.map(|j| j.mixer_tails.clone()).unwrap_or_default();
        let shared = steps.shared_first(r_post_mixer, normed, after, nodes)?;
        written.extend(steps.shared_second(shared, nodes)?);
        if joined.is_some_and(|j| j.defer_write2) {
            let shared_scale = if fp8 {
                let row_scale = steps.sc.sh_sa.ok_or("FP8 v2 scratch missing sh_sa")?;
                Some((steps.w.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?, steps.bind(row_scale)?))
            } else {
                None
            };
            let write = DeferredV2Write2 {
                u_routed: steps.bind(steps.sc.u_routed)?,
                u_shared: steps.bind(steps.sc.u_shared)?,
                shared_scale,
                deps: written,
            };
            return Ok(V2JoinedOutput { out_tails: Vec::new(), deferred_write2: Some(write) });
        }
        let out = steps.write(r_post_mixer, r_out, written, nodes)?;
        Ok(V2JoinedOutput { out_tails: vec![out], deferred_write2: None })
    }

    /// Emits the standalone plain pre-routing + `V2Split2Row` sub-program ahead of staged V2 chunks.
    pub(super) fn emit_v2_pre_only(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        forced_routes: bool,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let steps = V2Steps::of(self, launcher, cfg, w)?;
        let (h_shortcut, read) = steps.read_shortcut(r_block_in, Vec::new(), nodes)?;
        let (plan, mut down) = if forced_routes {
            let down = steps.down_only(h_shortcut, &read, nodes)?;
            (steps.plan_slots(Vec::new(), nodes)?, down)
        } else {
            let [router, down] = steps.router_and_down(h_shortcut, &read, nodes)?;
            (steps.route(router, nodes)?, down)
        };
        let plan = steps.place(plan, nodes)?;
        down.push(plan);
        let _ = steps.split(down, nodes)?;
        Ok(())
    }

    /// Emits one 128-byte-aligned compute eDMA copy staging chunk route words from `staged_routes`
    /// into `routed_span` before the chunk's `CompactTrain` DAG runs.
    pub(super) fn emit_v2_route_copy(
        &self,
        word_off: u32,
        copy_bytes: u32,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let vc = self.v2_compact.ok_or("V2RouteCopy without V2CompactPlan")?;
        let staging = vc.staged_routes.ok_or("V2RouteCopy without staged_routes span")?;
        let src = staging
            .subspan(4 * u64::from(word_off), u64::from(copy_bytes))
            .map_err(|e| format!("V2RouteCopy src: {e}"))?;
        let dst = self
            .routed_span
            .subspan(0, u64::from(copy_bytes))
            .map_err(|e| format!("V2RouteCopy dst: {e}"))?;
        let edma = g2cf_exec::packets::dag::EdmaTransfer::linear(
            src,
            dst,
            copy_bytes,
            g2cf_exec::tpc::Element::U32,
        )
        .map_err(|e| format!("V2RouteCopy EdmaTransfer::linear: {e:?}"))?;
        nodes.push(Node {
            op: g2cf_exec::packets::dag::Operation::Edma(edma),
            after: Vec::new(),
        });
        Ok(())
    }
}

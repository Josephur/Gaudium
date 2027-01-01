//! Reading-only program grouping. The stage fixes this option before opening
//! the card, so prewarm and cache misses use identical group boundaries.
use super::*;
use crate::engine::direct_schedule::in_time_order;
use crate::engine::nemochonk::experts::{weights::MoeWeightSpans, wide::WideMoeSchedule};
use std::ops::Range;

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare(
    order: crate::engine::nemochonk::cards::prefill_cache::PrefillDagOrder,
    session: &mut DagSession,
    bank: &KernelBank,
    sched: &WideMoeSchedule,
    group: Range<usize>,
    stage_order: StageOrder,
    cfg: &MoeBlockConfig,
    weights: &MoeWeightSpans,
    streams: [Span; 3],
) -> Result<PreparedDag, String> {
    let priority = order.expert_priority();
    if (group.len() == 1 && priority.is_none()) || sched.is_v2_edma_program(group.start) {
        let [input, mixer, out] = streams;
        return prepare_wide_moe_program(
            session,
            bank,
            sched,
            group.start,
            stage_order,
            cfg,
            weights,
            input,
            mixer,
            out,
        );
    }
    let reuse = sched.reuse_spans(group.start);
    if sched.is_v2_compact_program(group.start) {
        return session
            .prepare_tiled_mixed_pipeline_reusing(reuse, |b| {
                let launcher = BankLauncher { binder: b, bank };
                let nodes = if group.len() > 1 {
                    sched.emit_prefill_chain(group, &launcher, cfg, weights, streams)?
                } else {
                    sched.emit_program(
                        group.start,
                        &launcher,
                        cfg,
                        weights,
                        streams[0],
                        streams[1],
                        streams[2],
                    )?
                };
                let wired = b.with_tiled_reuse(nodes, reuse)?;
                #[cfg(feature = "rapid-stage")]
                return Ok(super::rapid::issue(wired)?);
                #[cfg(not(feature = "rapid-stage"))]
                Ok(wired)
            })
            .map_err(|e| format!("prepare routed V2 prefill chain: {e}"));
    }
    session
        .prepare_tiled_windows_reusing(reuse, |b| {
            let launcher = BankLauncher { binder: b, bank };
            let chained = group.len() > 1;
            let nodes = if chained {
                sched.emit_prefill_chain(group, &launcher, cfg, weights, streams)?
            } else {
                sched.emit_program(
                    group.start,
                    &launcher,
                    cfg,
                    weights,
                    streams[0],
                    streams[1],
                    streams[2],
                )?
            };
            let wired = b.with_tiled_reuse(nodes, reuse)?;
            let nodes = if chained {
                in_time_order(wired)?
            } else {
                wired
            };
            // (a site schedule orders the chain first: Rapid then works on the program serving would issue)
            #[cfg(feature = "rapid-stage")]
            return Ok(super::rapid::issue(match priority {
                Some(policy) => policy.issue(nodes)?,
                None => nodes,
            })?);
            #[cfg(not(feature = "rapid-stage"))]
            match priority {
                Some(policy) => Ok(policy.issue(nodes)?),
                None => Ok(nodes),
            }
        })
        .map_err(|e| format!("prepare wide prefill chain: {e}"))
}

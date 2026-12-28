//! The exact BF16 experts inside the writing program of a stage (`GAUDIUM_NEMO_BF16_JOIN`).

use super::layout::MAX_JOINED_STAGE_NODES;
use crate::engine::nemochonk::cards::decode_cache::PinnedLauncher;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::{FP8_MODE_ENV, MOE_V2_ENV};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::MoeWeightSpans;
use crate::engine::nemochonk::experts::wide::{
    joined_bf16_plan, JoinedWords, WideMoeSchedule, WideMoeScratchLayout, WidePlan, JOINED_BF16_MAX_ROWS,
};
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::collections::BTreeMap;

pub(in crate::engine::nemochonk::cards) const BF16_JOIN_ENV: &str = "GAUDIUM_NEMO_BF16_JOIN";

/// Whether the exact experts of short written steps join the program of their stage.
pub(in crate::engine::nemochonk::cards) fn parse_bf16_join(value: Option<&str>, v2_experts: bool) -> Result<bool, String> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") if v2_experts => Err(format!(
            "{BF16_JOIN_ENV}=1 joins exact BF16 experts, and {FP8_MODE_ENV}=1 or {MOE_V2_ENV}=1 asks for FP8 ones; {MOE_V2_ENV}=0 keeps the exact ones"
        )),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{BF16_JOIN_ENV} is 0 or 1, not {other:?}")),
    }
}

/// Refuses, before the card is opened, experts that cannot join in every step the setting covers.
pub(in crate::engine::nemochonk::cards) fn require_bf16_join<'a>(
    rank: usize,
    cfgs: impl Iterator<Item = &'a MoeBlockConfig> + Clone,
) -> Result<(), String> {
    for rows in 1..=JOINED_BF16_MAX_ROWS {
        stage_plan(cfgs.clone(), rows).map_err(|e| format!("{BF16_JOIN_ENV}=1: stage {rank}: {e}"))?;
    }
    Ok(())
}

/// The waves all expert blocks of a stage share, `None` without such blocks. A bank is written again
/// only by a write as large as the one before, so blocks of different sizes cannot share one.
// TODO(rusty-bends-overhaul): every block of a joined stage writes the same bytes of the same two banks.
fn stage_plan<'a>(
    cfgs: impl Iterator<Item = &'a MoeBlockConfig>,
    rows: u32,
) -> Result<Option<WidePlan>, String> {
    let mut all = None;
    for cfg in cfgs {
        let plan = joined_bf16_plan(cfg, rows)?;
        if *all.get_or_insert(plan) != plan {
            return Err("expert blocks of different sizes".into());
        }
    }
    Ok(all)
}

/// What the plan of a stage needs to know about its joined experts.
pub(super) struct ExactJoin<'a> {
    scales_normal: &'a BTreeMap<usize, [bool; 2]>,
    sram: Span,
    words: JoinedWords,
    rows: u32,
    /// How many expert blocks are already in the plan.
    done: u32,
    expansion: usize,
}

impl<'a> ExactJoin<'a> {
    /// `None` when the step keeps its routed programs: the setting is off, the step is too long, or
    /// the stage has no expert blocks.
    pub(super) fn open(
        scales_normal: Option<&'a BTreeMap<usize, [bool; 2]>>,
        cfgs: &BTreeMap<usize, MoeBlockConfig>,
        sram: Option<Span>,
        rows: u32,
        fixed: &mut ScratchBump,
    ) -> Result<Option<Self>, String> {
        let Some(scales_normal) = scales_normal.filter(|_| rows <= JOINED_BF16_MAX_ROWS) else {
            return Ok(None);
        };
        let Some(plan) = stage_plan(cfgs.values(), rows)? else { return Ok(None) };
        let sram = sram.ok_or_else(|| format!("{BF16_JOIN_ENV}=1 needs the stage's SRAM"))?;
        let blocks = cfgs.len() as u32;
        let words = JoinedWords { plan, blocks, span: fixed.alloc(JoinedWords::bytes(&plan, blocks))? };
        Ok(Some(Self { scales_normal, sram, words, rows, done: 0, expansion: 0 }))
    }

    /// Nodes and scratch bytes of one block.
    pub(super) fn cost(&self, cfg: &MoeBlockConfig) -> Result<(usize, u64), String> {
        let plan = &self.words.plan;
        let pairs = plan.pair_bytes();
        let nodes = if pairs != 0 { 26 + 2 * plan.total_trains() as usize }
            else { 24 + (plan.total_trains() * (1 + plan.w_exp)) as usize };
        debug_assert!(nodes < MAX_JOINED_STAGE_NODES);
        Ok((nodes + self.expansion, WideMoeScratchLayout::from_plan(cfg, *plan)?.total_bytes + pairs + (256 << 10)))
    }

    /// Appends the experts of `block` and gives the node that writes `r_out` and the banks it reuses.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit(
        &mut self,
        launcher: &dyn PinnedLauncher,
        block: usize,
        cfg: &MoeBlockConfig,
        weights: &MoeWeightSpans,
        [r_block_in, r_post_mixer, r_out]: [Span; 3],
        sc: &mut ScratchBump,
        nodes: &mut Vec<Node>,
    ) -> Result<(usize, [Span; 2]), String> {
        let mut sched = WideMoeSchedule::for_joined_writing(
            cfg,
            |bytes| sc.alloc(bytes),
            self.words.table(self.done)?,
            self.sram,
            self.rows,
            self.scales_normal.get(&block).copied().unwrap_or([false, false]),
        )?;
        if let Some(banks) = launcher.unpack_banks() {
            sched.share_unpack_banks(self.sram, banks)?;
        }
        self.done += 1;
        let bytes = self.words.plan.pair_bytes();
        let paired = (bytes > 0).then(|| sc.alloc(bytes)).transpose()?;
        let tail = sched
            .emit_bf16_into_stage(launcher, cfg, weights, r_block_in, r_post_mixer, r_out, paired, nodes)
            .map_err(|e| format!("joined experts of block {block}: {e}"))?;
        // TODO(rusty-bends-overhaul): count expanded products before the next block reuses scratch.
        // The final lowering still checks every expanded length.
        self.expansion = launcher.unpack_nodes(nodes);
        let &[a, b] = sched.joined_banks() else { return Err("joined experts without two banks".into()) };
        Ok((tail, [a, b]))
    }

    /// The words the host checks after the step, once every block is planned.
    // TODO(rusty-bends-overhaul): the host reads one table per expert block, each written in this step.
    pub(super) fn into_words(self) -> Result<JoinedWords, String> {
        if self.done != self.words.blocks {
            return Err(format!("{} of {} expert blocks joined", self.done, self.words.blocks));
        }
        Ok(self.words)
    }
}

//! Wide prompt programs that lay work of one part of a chunk over the other (`GAUDIUM_NEMO_V2_OVERLAP`).
//!
//! A plain chunk runs its phases one after the other: first products, activation, second products.
//! The matrix engines have nothing to do while the vector cores activate. A paired chunk takes two
//! runs of waves, `front` from the start of the slot list and `back` from its end, and activates the
//! front while the second products of the back run. The first chunk also runs the shared expert next
//! to the router and the plan. The products, the kernels and their numbers are those of plain chunks.

use super::plan_v2::V2WidePlan;
use super::schedule::WideMoeSchedule;
use super::steps_v2::{BankTurns, V2Steps};
use crate::engine::nemochonk::experts::direct_kernels::KernelLauncher;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::MoeWeightSpans;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Node;
use std::sync::OnceLock;

pub(super) const V2_OVERLAP_ENV: &str = "GAUDIUM_NEMO_V2_OVERLAP";

/// Whether wide prompt programs are paired. Without the setting they are not.
pub(super) fn parse_v2_overlap(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("{V2_OVERLAP_ENV} is 0 or 1, not {other:?}")),
    }
}

/// The setting of this process. The memory plan and the programs both ask here, so they agree.
// TODO(rusty-bends-overhaul): the value never changes while a process runs.
pub(super) fn v2_overlap() -> Result<bool, String> {
    static SET: OnceLock<Result<bool, String>> = OnceLock::new();
    SET.get_or_init(|| {
        let value = std::env::var_os(V2_OVERLAP_ENV);
        parse_v2_overlap(value.as_ref().map(|v| v.to_string_lossy()).as_deref())
    })
    .clone()
}

/// Refuses, before a card is opened, a value that is not known and an overlap of experts that are not there.
pub fn check_v2_overlap(v2_experts: bool) -> Result<(), String> {
    needs_v2(v2_overlap()?, v2_experts)
}

pub(super) fn needs_v2(overlap: bool, v2_experts: bool) -> Result<(), String> {
    if overlap && !v2_experts {
        return Err(format!("{V2_OVERLAP_ENV}=1 needs the V2 experts of GAUDIUM_NEMO_FP8=1 or GAUDIUM_NEMO_MOE_V2=1"));
    }
    Ok(())
}

/// The waves of one paired chunk, as first wave and count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PairedPart {
    pub(super) front: (u32, u32),
    pub(super) back: (u32, u32),
    pub(super) with_pre: bool,
}

/// Deals the waves of `plan` to its chunks. The plan fills slots from the start, so the last third
/// is often empty: its products then cover the activation of full slots.
// TODO(rusty-bends-overhaul): fronts and backs together hold every wave once, every front has one,
// and no chunk holds more than c_slots slots.
pub(super) fn paired_parts(plan: &V2WidePlan) -> Vec<PairedPart> {
    let (chunks, waves) = (plan.n_chunks(), plan.n_waves);
    let fronts = (2 * waves).div_ceil(3).max(chunks.min(waves));
    let backs = waves - fronts;
    let (mut front, mut back) = (0, fronts);
    (0..chunks)
        .map(|at| {
            // What is left over goes to the first fronts and the last backs.
            let f = fronts / chunks + u32::from(at < fronts % chunks);
            let b = backs / chunks + u32::from(at >= chunks - backs % chunks);
            let part = PairedPart { front: (front, f), back: (back, b), with_pre: at == 0 };
            (front, back) = (front + f, back + b);
            part
        })
        .collect()
}

impl WideMoeSchedule {
    /// Emits one paired chunk. The sum of the experts is a program of its own ([`Self::emit_v2_routed_post`]),
    /// because it reads the slots of all chunks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_v2_paired(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_block_in: Span,
        r_post_mixer: Span,
        chunk: PairedPart,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let steps = V2Steps::of(self, launcher, cfg, w)?;
        let ((front, fronts), (back, backs)) = (chunk.front, chunk.back);
        if fronts == 0 {
            return Err("internal: a paired chunk without a front".into());
        }
        let (mut planned, mut split) = (None, None);
        if chunk.with_pre {
            let (h_shortcut, read) = steps.read_shortcut(r_block_in, Vec::new(), nodes)?;
            let [router, mut down] = steps.router_and_down(h_shortcut, &read, nodes)?;
            let shared = steps.shared_first(r_post_mixer, None, Vec::new(), nodes)?;
            let plan = steps.route(router, nodes)?;
            steps.shared_second(shared, nodes)?;
            let plan = steps.place(plan, nodes)?;
            down.push(plan);
            planned = Some(plan);
            split = Some(steps.split(down, nodes)?);
        }

        let w_exp = steps.vp.w_exp;
        let mut readers = Default::default();
        let mut banks = BankTurns::new([self.banks[0], self.banks[1]], &mut readers, planned);
        let hidden_front = steps.hidden(0, fronts * w_exp)?;
        let mut front_products = Vec::with_capacity(fronts as usize);
        for dw in 0..fronts {
            front_products.push(steps.w1_wave(front + dw, hidden_front, dw, &mut banks, split, nodes)?);
        }
        let mut activated = None;
        if backs == 0 {
            activated = Some(steps.activate(hidden_front, front * w_exp, fronts * w_exp, banks.last_readers(), nodes)?);
        } else {
            let hidden_back = steps.hidden(fronts * w_exp, backs * w_exp)?;
            // The first two unpacks of the back wait for the products that had their banks, which are
            // the last ones of the front. Whoever waits for the unpacks waits for no matrix engine.
            let mut unpacks = Vec::with_capacity(2);
            for dw in 0..backs {
                if dw < 2 {
                    unpacks.push(nodes.len());
                }
                steps.w1_wave(back + dw, hidden_back, dw, &mut banks, split, nodes)?;
            }
            // TODO(rusty-bends-overhaul): the first activation of the front waits for every product of the front.
            let mut front_done = Vec::new();
            for at in fronts.saturating_sub(2)..fronts {
                match unpacks.get((at + 2 - fronts) as usize) {
                    Some(&unpack) => front_done.push(unpack),
                    None => front_done.extend_from_slice(&front_products[at as usize]),
                }
            }
            let back_activated =
                steps.activate(hidden_back, back * w_exp, backs * w_exp, banks.last_readers(), nodes)?;

            // One slice of the front behind every two waves of the back, each waiting for the slice before.
            let pairs = backs.div_ceil(2);
            let slices = pairs.min(fronts);
            let mut from = 0;
            for pair in 0..pairs {
                for dw in 2 * pair..backs.min(2 * pair + 2) {
                    steps.w2_wave(back + dw, &mut banks, back_activated, nodes)?;
                }
                if pair < slices {
                    let count = (fronts - from).div_ceil(slices - pair);
                    let hidden = steps.hidden(from * w_exp, count * w_exp)?;
                    let after = activated.map_or_else(|| std::mem::take(&mut front_done), |last| vec![last]);
                    activated = Some(steps.activate(hidden, (front + from) * w_exp, count * w_exp, after, nodes)?);
                    from += count;
                }
            }
        }
        let activated = activated.ok_or("internal: a paired chunk without its activation")?;
        for dw in 0..fronts {
            steps.w2_wave(front + dw, &mut banks, activated, nodes)?;
        }
        Ok(())
    }

    /// The program behind the paired chunks. The shared expert ran in the first of them.
    pub(super) fn emit_v2_routed_post(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_post_mixer: Span,
        r_out: Span,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let steps = V2Steps::of(self, launcher, cfg, w)?;
        let summed = steps.routed_sum(&[], nodes)?;
        steps.write(r_post_mixer, r_out, summed, nodes)?;
        Ok(())
    }
}

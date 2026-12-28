//! Per-stage estimates for writing steps, draft passes and prompt projections.
use super::{DraftReads, FfnWeightsPlan, MtpWeightsPlan, StageBlockPlan, StageFormats, StepReads};
use crate::engine::nemochonk::{
    cards::placement::CardStagePlan, experts::weights::HeadWeightsPlan, spec::NemoChonkSpec,
};

/// Prefix sums make every candidate stage a pair of subtractions in the shared solver.
pub(crate) struct Work {
    decode: Vec<u128>,
    prefill: Vec<u128>,
    verify: Vec<u128>,
    drafting: bool,
}

impl Work {
    pub(crate) fn new(
        spec: &NemoChonkSpec,
        formats: &StageFormats,
        draft: bool,
    ) -> Result<Self, String> {
        Self::build(spec, formats, usize::from(draft))
    }

    pub(crate) fn for_decode(
        spec: &NemoChonkSpec,
        formats: &StageFormats,
        draft: bool,
    ) -> Result<Self, String> {
        use crate::engine::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH;
        Self::build(spec, formats, if draft { DEFAULT_MTP_DEPTH } else { 0 })
    }

    fn build(
        spec: &NemoChonkSpec,
        formats: &StageFormats,
        draft_steps: usize,
    ) -> Result<Self, String> {
        let scan = spec
            .v2_census
            .as_ref()
            .ok_or("speed placement requires V2 census")?;
        let mut decode = vec![0u128];
        let mut verify = vec![0u128];
        let mut prefill = vec![0u128];
        for blk in &spec.blocks {
            let (mixer, ffn) = StageBlockPlan::weights(spec, blk, formats)?;
            let mut reads = StepReads::default();
            reads.add_block(&mixer, &ffn);
            // Two FLOPs per weight for the projections. Count the actual matrix
            // dimensions of dense and shared products regardless of their storage dtype.
            // (an FP8 matrix is counted at the bytes it would have in BF16)
            let mut saved = StepReads::default();
            saved.add_saved(&mixer, &ffn);
            let two_a_weight = |r: &StepReads| u128::from(r.recurrent + r.attention + r.expert_frame);
            let mut ops = two_a_weight(&reads) + two_a_weight(&saved);
            let mut bytes = u128::from(reads.fixed());
            let mut extra = 0;
            match &ffn {
                FfnWeightsPlan::None => {}
                FfnWeightsPlan::Dense(d) => ops += 4 * u128::from(d.dim) * u128::from(d.hidden_dim),
                FfnWeightsPlan::ShortcutMoe(m) => {
                    let v = &scan.plans[&blk.block_idx];
                    // Uniform selection estimate. The packed region begins after shared
                    // projections and includes scales, routing metadata and overflow.
                    let pool = v
                        .total_bytes
                        .checked_sub(m.w1_codes.offset)
                        .ok_or("invalid expert pool")?;
                    if m.num_experts == 0 || m.top_k > m.num_experts {
                        return Err("invalid V2 expert count".into());
                    }
                    let (one, four) = routed_reads(pool, m.top_k, m.num_experts);
                    bytes += one;
                    extra = four - one;
                    ops += 4
                        * (u128::from(m.dim) * u128::from(m.shared_hidden_dim)
                            + u128::from(m.top_k)
                                * u128::from(m.latent_dim)
                                * u128::from(v.d_exp_live));
                }
            }
            decode.push(decode.last().unwrap() + bytes);
            verify.push(verify.last().unwrap() + bytes + extra);
            prefill.push(prefill.last().unwrap() + ops);
        }
        let head = HeadWeightsPlan::from_spec_with_precision(spec, formats.target_head)?;
        let head = head.output_w.bytes + head.output_w_scale.map_or(0, |s| s.bytes);
        let mut readout = u128::from(head);
        if draft_steps != 0 {
            let mtp = MtpWeightsPlan::with_formats(spec, formats.draft_head, formats.drafter_layers)?;
            let d = DraftReads::from_plan(&mtp, Some(head));
            // The grouped shortlist depends on the prompt. Budget a full head for it.
            let pass =
                u128::from(d.layers()) + u128::from(d.routed) + u128::from(d.head.unwrap_or(head));
            readout += pass * draft_steps as u128;
        }
        // TODO(rusty-bends-overhaul): both widths read the target matrix once, and only
        // the stage containing the last block reads the drafter once per draft step.
        *decode.last_mut().unwrap() += readout;
        *verify.last_mut().unwrap() += readout;
        Ok(Self {
            decode,
            prefill,
            verify,
            drafting: draft_steps != 0,
        })
    }

    // K=3 verifies the anchor and all three proposals together. Without a
    // drafter the normal target step writes one row. Prefer the other width
    // only on a tie in the primary deviation.
    // TODO(rusty-bends-overhaul): both deviations are at most 1e9, so the
    // secondary key cannot outweigh one primary unit or overflow u64.
    pub(crate) fn decode_score(&self, st: &CardStagePlan, ranks: usize) -> u64 {
        let deviation = |v: &[u128]| {
            let total = *v.last().unwrap();
            let part = v[st.block_end] - v[st.block_start];
            (part * 1_000_000_000)
                .div_ceil(total.max(1))
                .abs_diff(1_000_000_000u128.div_ceil(ranks as u128)) as u64
        };
        let one = deviation(&self.decode);
        let four = deviation(&self.verify);
        let (primary, secondary) = if self.drafting {
            (four, one)
        } else {
            (one, four)
        };
        primary * 1_000_000_001 + secondary
    }

    pub(crate) fn stage(&self, st: &CardStagePlan) -> (u128, u128) {
        let diff = |v: &[u128]| v[st.block_end] - v[st.block_start];
        (diff(&self.decode), diff(&self.prefill))
    }

    // TODO(rusty-bends-overhaul): minimizing the largest share bounds all three loads on every nonempty stage.
    pub(crate) fn score(&self, st: &CardStagePlan) -> u64 {
        let share = |part: u128, total: u128| (part * 1_000_000_000).div_ceil(total.max(1)) as u64;
        let (decode, prefill) = self.stage(st);
        share(decode, *self.decode.last().unwrap())
            .max(share(prefill, *self.prefill.last().unwrap()))
            .max(share(
                st.block_count() as u128,
                (self.decode.len() - 1) as u128,
            ))
    }
}

// TODO(rusty-bends-overhaul): uniform top-k draws without replacement within a row
// touch at most the pool. Each independent row adds only previously unseen experts.
fn routed_reads(pool: u64, k: u32, experts: u32) -> (u128, u128) {
    let pool = u128::from(pool);
    let next = |seen: u128| seen + ((pool - seen) * u128::from(k)).div_ceil(u128::from(experts));
    let one = next(0);
    (one, next(next(next(one))))
}

#[cfg(test)]
#[test]
fn decode_speed_counts_shared_experts_once_across_verify_rows() {
    assert_eq!(routed_reads(16, 1, 2), (8, 15));
    assert_eq!(routed_reads(512, 10, 512), (10, 40));
    assert_eq!(
        routed_reads(u64::MAX, 512, 512),
        (u64::MAX.into(), u64::MAX.into())
    );
}

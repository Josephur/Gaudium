//! Which lanes step together, and the turns between prompt tiles and steps.
//!
//! Physical decode commands and logical per-lane completions have different
//! lifetimes. A score read can keep a lane busy after its wave has left.
use super::*;

#[derive(Default)]
pub(super) struct Waves {
    // A lane belongs to at most one pending step. Bits are cleared only
    // after that lane's reply from every stage, independent of reply order.
    pending: Vec<u16>,
    timed: u16,
}

const _: () = assert!(super::super::engine::NEMOCHONK_MAX_LANES <= u16::BITS as usize);

// TODO(proof #1217): free slots divide only eligible lanes, with each nonempty group bounded by the packed ABI.
pub(super) fn wave_cap(ready: usize, slots: usize) -> usize {
    debug_assert!(slots > 0);
    ready.div_ceil(slots).clamp(1, PACKED_MAX_LANES)
}

// TODO(proof #1217): every nonempty ready set yields a step or a finite wait from the same clock sample.
pub(super) fn next_step(
    ready: impl Iterator<Item = (usize, bool)>,
    pace: Option<&EntryPace>,
    now_us: u64,
) -> (Option<usize>, Option<u64>) {
    use crate::engine::multi_card::lane_spread::NextStep;
    let wait = |&(lane, drafted): &(usize, bool)| pace.filter(|_| drafted)?.wait_us(lane, now_us);
    match crate::engine::multi_card::lane_spread::next_step(ready, wait) {
        NextStep::Enters((lane, _)) => (Some(lane), None),
        NextStep::Held(us) => (None, Some(us)),
        NextStep::Nothing => (None, None),
    }
}

/// Count physical broadcasts, not logical lanes. While a prompt and a
/// decoder compete, a tile gets a turn after a bounded burst and the
/// decoder gets a turn before the next tile. Pure prefill stays pipelined.
#[derive(Default)]
pub(super) struct Interleave {
    since_tile: Option<u32>,
}

impl Interleave {
    pub fn tile(&mut self) {
        self.since_tile = Some(0);
    }

    pub fn step(&mut self) {
        if let Some(n) = &mut self.since_tile {
            *n = n.saturating_add(1);
        }
    }

    // TODO(proof #1217): only restrict the existing ring limits, and never hold both classes without an outstanding reply.
    pub fn tile_allowed(&self) -> bool {
        self.since_tile != Some(0)
    }

    pub fn step_allowed(&self, tiles_in_flight: usize) -> bool {
        tiles_in_flight == 0
            || self.since_tile.unwrap_or(0)
                < crate::engine::multi_card::lane_spread::STEPS_PER_TILE_PIECE
    }
}

/// Take one snapshot per scheduler turn. Keep a steady set of lane IDs in
/// each packed program, even when score reads or draft replies arrive apart.
/// A slow member holds only its own group. Prompts never join this barrier.
pub(super) struct Cohorts {
    groups: [u16; u16::BITS as usize],
    cohort_of: [u16; u16::BITS as usize],
    eligible: u16,
    paced: u16,
    current: u16,
}

impl Cohorts {
    pub fn decoding(lanes: &[Option<ActiveLane>], cfg: &SchedulerConfig, stages: usize) -> Option<Self> {
        let mut draft = 0;
        let mut verified = 0;
        let mut draining = false;
        let mut live = 0u16;
        let mut ready = 0;
        for (i, a) in lanes.iter().enumerate() {
            let Some(a) = a else { continue };
            if a.finished
                || a.cancelling
                || a.last_token.is_none()
                || a.prompt_committed != a.prompt_len()
                || a.emitted_tokens.len() >= a.max_tokens()
            {
                continue;
            }
            draining |= a.grouped != 0;
            live |= 1 << i;
            if a.ready_for_decode_inject() {
                ready |= 1 << i;
                if a.pending_drafts.as_ref().is_some_and(|d| !d.is_empty()) {
                    verified |= 1 << i;
                }
                // If a neural request is certain, issue it first. A peer with
                // only its final anchor left can then verify in the same step.
                if cfg.batched_draft
                    && cfg.builtin_mtp_depth > 0
                    && cfg.prompt_lookup_max == 0
                    && (!cfg.adaptive_depth
                        || a.fixed_drafts())
                    && a.spec_enabled()
                    && a.pending_drafts.is_none()
                    && a.draft_capacity(cfg.max_ctx) > 0
                {
                    draft |= 1 << i;
                }
            }
        }
        let stages = stages.max(1);
        if cfg.prefill_interleave {
            return Self::by_slot(live, ready, draft, verified, stages);
        }
        let threshold = if stages > 1 { stages } else { PACKED_MAX_LANES };
        if !draining && live.count_ones() as usize <= threshold {
            return None;
        }
        if stages > 1 {
            Self::partition_sticky(lanes, live, ready, draft, verified, stages)
        } else {
            Self::partition(live, ready, draft, verified, 1)
        }
    }

    // TODO(proof #1217): each full slot range survives churn elsewhere unless it would
    // strand one lane on a single stage or starve pipeline stages.
    fn by_slot(mut live: u16, ready: u16, draft: u16, verified: u16, stages: usize) -> Option<Self> {
        let n = live.count_ones() as usize;
        if n < 2 {
            return None;
        }
        let stages = stages.max(1);
        let chunk = if stages > 1 {
            n.div_ceil(stages).clamp(1, PACKED_MAX_LANES)
        } else {
            PACKED_MAX_LANES
        };
        let mut out = Self::empty();
        let mut used = 0usize;
        if chunk >= 2 {
            for start in (0..u16::BITS as usize).step_by(chunk) {
                if start + chunk > u16::BITS as usize {
                    break;
                }
                let slots = ((1u16 << chunk) - 1) << start;
                let rem = (live ^ slots).count_ones() as usize;
                let fits = if stages > 1 {
                    rem >= stages.saturating_sub(used + 1)
                } else {
                    rem != 1
                };
                if live & slots == slots && fits {
                    out.admit(slots, ready, draft, verified);
                    live ^= slots;
                    used += 1;
                }
            }
        }
        out.balance(live, ready, draft, verified, stages.saturating_sub(used).max(1));
        Some(out)
    }

    fn empty() -> Self {
        Self {
            groups: [0; u16::BITS as usize],
            cohort_of: [0; u16::BITS as usize],
            eligible: 0,
            paced: 0,
            current: 0,
        }
    }

    fn admit(&mut self, mask: u16, ready: u16, draft: u16, verified: u16) {
        let mut bits = mask;
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            self.cohort_of[lane] = mask;
            bits &= bits - 1;
        }
        if mask & ready == mask {
            let issuing = if mask & draft != 0 {
                mask & draft
            } else {
                mask
            };
            let first = issuing.trailing_zeros();
            self.eligible |= 1 << first;
            self.groups[first as usize] = issuing;
            if mask & draft == 0 && mask & verified != 0 {
                self.paced |= 1 << first;
            }
        }
    }

    // TODO(proof #1217): intact multi-lane cohorts take precedence over filling
    // vacated pipeline stages on peer-wave retirement (e.g., 8->6 keeps 3 intact pairs;
    // 16->12 keeps 3 intact groups of 4), without overlapping lanes; remaining live lanes
    // balance across any remaining stages. Under `prefill_interleave`, `by_slot` runs instead.
    fn partition_sticky(
        lanes: &[Option<ActiveLane>],
        live: u16,
        ready: u16,
        draft: u16,
        verified: u16,
        stages: usize,
    ) -> Option<Self> {
        let mut prior = [0u16; u16::BITS as usize];
        // Include in-flight and pending-draft lanes. The ready draft mask alone
        // can be empty during verification. Wider verifies cost more preparation.
        let mut ordinary = true;
        for (i, a) in lanes.iter().enumerate() {
            if let Some(a) = a {
                ordinary &= !a.spec_enabled();
                prior[i] = a.grouped;
            }
        }
        Self::partition_sticky_masks(&prior, live, ready, draft, verified, stages, ordinary)
    }

    fn partition_sticky_masks(
        prior: &[u16; u16::BITS as usize],
        mut live: u16,
        ready: u16,
        draft: u16,
        verified: u16,
        stages: usize,
        ordinary: bool,
    ) -> Option<Self> {
        if live.count_ones() < 2 {
            return None;
        }
        let mut out = Self::empty();
        let mut used = 0usize;
        let mut leaders = 0u16;
        let mut seen = 0u16;
        for (i, &mask) in prior.iter().enumerate() {
            let bit = 1u16 << i;
            if live & bit == 0 || seen & bit != 0 {
                continue;
            }
            if mask.count_ones() < 2 || (mask & live) != mask || (mask & seen) != 0 {
                continue;
            }
            let mut agreed = true;
            let mut m = mask;
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                if prior[j] != mask {
                    agreed = false;
                    break;
                }
                m &= m - 1;
            }
            if agreed {
                if ordinary {
                    leaders |= bit;
                } else {
                    out.admit(mask, ready, draft, verified);
                }
                live &= !mask;
                seen |= mask;
                used += 1;
            }
        }
        // Staggered prompt completions can leave a pipeline permanently full
        // of pairs. Join whole cohorts only when we can spare a wave. Reapply
        // readiness to the union so a busy member cannot be issued twice.
        // TODO(proof #1217): unions preserve disjoint coverage and the width
        // bound, and never reduce the number of intact waves below stages.
        while leaders != 0 {
            let first = leaders.trailing_zeros() as usize;
            leaders &= leaders - 1;
            let mut mask = prior[first];
            if used > stages && mask.count_ones() as usize <= PACKED_MAX_LANES / 2 {
                let mut peers = leaders;
                while peers != 0 {
                    let peer = peers.trailing_zeros() as usize;
                    if (mask | prior[peer]).count_ones() as usize <= PACKED_MAX_LANES {
                        mask |= prior[peer];
                        leaders &= !(1 << peer);
                        used -= 1;
                        break;
                    }
                    peers &= peers - 1;
                }
            }
            out.admit(mask, ready, draft, verified);
        }
        out.balance(live, ready, draft, verified, stages.saturating_sub(used).max(1));
        Some(out)
    }

    // TODO(proof #1217): balanced disjoint groups cover all live lanes, with each group
    // width in `1..=PACKED_MAX_LANES` and wave count `>= min(live, stages)` (and no singleton
    // remainder when `stages == 1`).
    fn partition(live: u16, ready: u16, draft: u16, verified: u16, stages: usize) -> Option<Self> {
        if live.count_ones() < 2 {
            return None;
        }
        let mut out = Self::empty();
        out.balance(live, ready, draft, verified, stages);
        Some(out)
    }

    fn balance(&mut self, mut live: u16, ready: u16, draft: u16, verified: u16, stages: usize) {
        let n = live.count_ones() as usize;
        if n == 0 {
            return;
        }
        let count = n.div_ceil(PACKED_MAX_LANES).max(n.min(stages.max(1)));
        for left in (1..=count).rev() {
            let mut mask = 0u16;
            for _ in 0..(live.count_ones() as usize).div_ceil(left) {
                mask |= 1 << live.trailing_zeros();
                live &= live - 1;
            }
            self.admit(mask, ready, draft, verified);
        }
    }

    /// Selects the next lane to emit, applying [`EntryPace`] at cohort boundaries for cohorts
    /// entering with verified drafts while never stalling mid-cohort or holding draft-issuing
    /// / undrafted cohorts.
    // TODO(proof #1217): mid-cohort emission never stalls; new cohorts follow `waves::next_step`
    // and return either an eligible cohort head or a finite wakeup delay.
    pub fn next_paced(
        &self,
        rr: usize,
        pace: Option<&EntryPace>,
        now_us: u64,
    ) -> (Option<usize>, Option<u64>) {
        if self.current != 0 {
            return (Some(self.current.trailing_zeros() as usize), None);
        }
        if self.eligible == 0 {
            return (None, None);
        }
        let n = self.groups.len();
        let ready = (0..n).filter_map(|off| {
            let rep = (rr + off) % n;
            let bit = 1u16 << rep;
            (self.eligible & bit != 0).then_some((rep, self.paced & bit != 0))
        });
        next_step(ready, pace, now_us)
    }

    #[cfg(test)]
    pub fn next(&self, rr: usize) -> Option<usize> {
        self.next_paced(rr, None, 0).0
    }

    pub fn take(&mut self, lane: usize) -> u16 {
        if self.current == 0 {
            self.current = self.groups[lane];
            self.eligible &= !self.current;
        }
        self.current &= !(1 << lane);
        self.cohort_of[lane]
    }

    pub fn between_groups(&self) -> bool {
        self.current == 0
    }
}

impl Waves {
    pub fn depth(&self) -> usize {
        self.pending.len()
    }

    pub fn lanes(&self) -> usize {
        self.pending.iter().map(|m| m.count_ones() as usize).sum()
    }

    // TODO(proof #1217): each physical broadcast owns one disjoint nonempty set of admitted lanes.
    pub fn enter(&mut self, step: &Microbatch, stats: &mut ScheduleStats) {
        let steps = match step {
            Microbatch::Packed(steps) => steps.as_slice(),
            _ => std::slice::from_ref(step),
        };
        let mut mask = 0;
        let mut timed = 0;
        for item in steps {
            let Microbatch::Decode { lane, drafts, .. } = item else {
                unreachable!()
            };
            let bit = 1u16 << lane;
            debug_assert_eq!(mask & bit, 0);
            mask |= bit;
            if !drafts.is_empty() {
                timed = bit;
            }
        }
        debug_assert!(mask != 0 && self.pending.iter().all(|m| m & mask == 0));
        self.pending.push(mask);
        // split_step attributes the same compute time to every lane. Sample it once.
        self.timed |= timed;
        stats.peak_wave_depth = stats.peak_wave_depth.max(self.depth());
        stats.peak_decode_lanes = stats.peak_decode_lanes.max(self.lanes());
    }

    pub fn timed(&self, lane: usize) -> bool {
        self.timed & (1 << lane) != 0
    }

    // TODO(proof #1217): the last lane to finish all stages releases exactly one wave, even on cancellation.
    pub fn complete(&mut self, lane: usize) {
        let bit = 1u16 << lane;
        let i = self
            .pending
            .iter()
            .position(|m| m & bit != 0)
            .expect("step belongs to a wave");
        self.timed &= !bit;
        self.pending[i] &= !bit;
        if self.pending[i] == 0 {
            self.pending.swap_remove(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_and_decode_turns_do_not_starve_each_other() {
        let mut turns = Interleave::default();
        assert!(turns.tile_allowed());
        for _ in 0..32 {
            turns.tile();
            assert!(!turns.tile_allowed());
            for _ in 0..crate::engine::multi_card::lane_spread::STEPS_PER_TILE_PIECE {
                assert!(turns.step_allowed(1));
                turns.step();
                assert!(turns.tile_allowed());
            }
            assert!(!turns.step_allowed(1));
            assert!(turns.step_allowed(0));
        }
    }

    #[test]
    fn replenishing_a_slot_preserves_unaffected_program_keys() {
        for live in 0..=u16::MAX {
            let Some(groups) = Cohorts::by_slot(live, live, 0, 0, 1) else {
                assert!(live.count_ones() < 2);
                continue;
            };
            let mut covered = 0;
            for &g in groups.groups.iter().filter(|&&g| g != 0) {
                assert_eq!(covered & g, 0);
                assert!((2..=4).contains(&g.count_ones()));
                covered |= g;
            }
            assert_eq!(live, covered);
            assert_eq!(groups.eligible.count_ones(), live.count_ones().div_ceil(4));
        }
        for slot in 0..16 {
            let live = u16::MAX ^ (1 << slot);
            let reduced = Cohorts::by_slot(live, live, 0, 0, 1).unwrap();
            let restored = Cohorts::by_slot(u16::MAX, u16::MAX, 0, 0, 1).unwrap();
            for (i, mask) in restored.groups.iter().copied().enumerate() {
                if mask & (1 << slot) == 0 && mask != 0 {
                    assert_eq!(reduced.groups[i], mask);
                }
            }
        }
        // Multi-stage pipelines always fill every stage when enough lanes are active.
        for stages in [2usize, 4] {
            for n in 2..=16usize {
                let live = ((1u32 << n) - 1) as u16;
                let groups = Cohorts::by_slot(live, live, 0, 0, stages).unwrap();
                let mut covered = 0;
                let mut count = 0;
                for &g in groups.groups.iter().filter(|&&g| g != 0) {
                    assert_eq!(covered & g, 0);
                    assert!((1..=PACKED_MAX_LANES as u32).contains(&g.count_ones()));
                    covered |= g;
                    count += 1;
                }
                assert_eq!(covered, live);
                assert_eq!(count, n.div_ceil(PACKED_MAX_LANES).max(n.min(stages)));
            }
        }
    }

    #[test]
    fn last_held_step_keeps_a_wakeup_when_the_clock_crosses_its_deadline() {
        let mut pace = EntryPace::default();
        pace.note_step(10.0);
        pace.note_draft(4.0);
        pace.entered(0, 100);
        let drafted = [(1, true), (2, true)];
        let pick = |now| next_step(drafted.into_iter(), Some(&pace), now);
        let (lane, wake) = pick(111);
        assert_eq!(lane, None);
        // The caller reaches its receive after the deadline. A fresh wait_us
        // would now return None, leaving no card to wake the scheduler.
        assert_eq!(pace.wait_us(1, 112), None);
        assert_eq!(wake, Some(1));
        assert_eq!(pick(112), (Some(1), None));
        assert_eq!(
            next_step([(1, true), (2, false)].into_iter(), Some(&pace), 111),
            (Some(2), None)
        );
        assert_eq!(next_step(drafted.into_iter(), None, 111), (Some(1), None));
        assert_eq!(
            next_step(std::iter::empty(), Some(&pace), 111),
            (None, None)
        );
    }

    #[test]
    fn final_anchors_wait_for_their_own_drafts_only() {
        let mut pending = Cohorts::partition(0xff, 0xff, 0x06, 0, 1).unwrap();
        for lane in [1, 2, 4, 5, 6, 7] {
            assert_eq!(pending.next(0), Some(lane));
            pending.take(lane);
        }
        assert_eq!(pending.next(0), None);
        let done = Cohorts::partition(0xff, 0x0f, 0, 0, 1).unwrap();
        assert_eq!(done.groups[0], 0x0f);
        // Four-stage pipeline splits 8 live lanes into 4 balanced pairs (one wave per card).
        let four = Cohorts::partition(0xff, 0xff, 0, 0, 4).unwrap();
        assert_eq!(
            [four.groups[0], four.groups[2], four.groups[4], four.groups[6]],
            [0x03, 0x0c, 0x30, 0xc0]
        );
    }

    #[test]
    fn cohorts_pace_drafted_verify_waves_without_stalling_mid_cohort_or_draft_issue() {
        let mut pace = EntryPace::default();
        pace.note_step(12_000.0);
        pace.note_draft(6_000.0);
        assert_eq!(pace.gap_us(), 15_000);
        pace.entered(0, 100_000);

        // Four pairs of 8 lanes: all 4 pairs carry verified drafts.
        let mut all_verified = Cohorts::partition(0xff, 0xff, 0, 0xff, 4).unwrap();
        // Cohort 0 (same rep as last entered) enters immediately; cohorts 2/4/6 wait.
        assert_eq!(all_verified.next_paced(2, Some(&pace), 105_000), (Some(0), None));
        all_verified.take(0);
        // Mid-cohort member 1 emits immediately with zero wait.
        assert_eq!(all_verified.next_paced(2, Some(&pace), 105_000), (Some(1), None));
        all_verified.take(1);
        // Remaining cohorts (2, 4, 6) are held for the remaining 10_000 us until deadline.
        assert_eq!(all_verified.next_paced(2, Some(&pace), 105_000), (None, Some(10_000)));
        assert_eq!(all_verified.next_paced(2, Some(&pace), 115_000), (Some(2), None));

        // Undrafted (K=0) and draft-issuing cohorts are never held by EntryPace.
        let k0 = Cohorts::partition(0xff, 0xff, 0, 0, 4).unwrap();
        assert_eq!(k0.next_paced(2, Some(&pace), 105_000), (Some(2), None));
        let issuing = Cohorts::partition(0xff, 0xff, 0x0c, 0xf3, 4).unwrap();
        assert_eq!(issuing.next_paced(2, Some(&pace), 105_000), (Some(2), None));

        // Anchor-only cohort whose pending_drafts was Some(empty) (e.g., EOS-first MTP batch)
        // must never enter `verified` or be delayed by EntryPace.
        let anchor_only = Cohorts::partition(0xff, 0xff, 0, 0xf3, 4).unwrap();
        assert_eq!(anchor_only.paced & 0x0c, 0);
        assert_eq!(anchor_only.next_paced(2, Some(&pace), 105_000), (Some(2), None));
    }

    #[test]
    fn groups_survive_out_of_order_replies_and_holes() {
        for live in 1..=u16::MAX {
            let n = live.count_ones() as usize;
            if n < 2 {
                assert!(Cohorts::partition(live, live, 0, 0, 1).is_none());
                continue;
            }
            let mut all = Cohorts::partition(live, live, 0, 0, 1).unwrap();
            let mut covered = 0;
            let mut count = 0;
            let mut rr = 13;
            while let Some(start) = all.next(rr) {
                let mask = all.groups[start];
                assert!((2..=4).contains(&mask.count_ones()));
                assert_eq!(covered & mask, 0);
                covered |= mask;
                count += 1;
                let delayed = Cohorts::partition(live, live ^ (1 << start), 0, 0, 1).unwrap();
                assert_eq!(delayed.eligible & (1 << start), 0);
                assert_eq!(delayed.eligible != 0, n > PACKED_MAX_LANES);
                for i in 0..16 {
                    if mask & (1 << i) != 0 {
                        assert_eq!(all.next(rr), Some(i));
                        all.take(i);
                        rr = (i + 1) % 16;
                    }
                }
                assert!(all.between_groups());
            }
            assert_eq!(covered, live);
            assert_eq!(count, n.div_ceil(PACKED_MAX_LANES));
        }
        // Multi-stage partitioning covers every odd and even lane count across stages.
        for stages in [2usize, 4] {
            for n in 2..=16usize {
                let live = ((1u32 << n) - 1) as u16;
                let mut all = Cohorts::partition(live, live, 0, 0, stages).unwrap();
                let mut covered = 0;
                let mut count = 0;
                while let Some(start) = all.next(0) {
                    let mask = all.groups[start];
                    assert!((1..=PACKED_MAX_LANES as u32).contains(&mask.count_ones()));
                    assert_eq!(covered & mask, 0);
                    covered |= mask;
                    count += 1;
                    for i in 0..16 {
                        if mask & (1 << i) != 0 {
                            all.take(i);
                        }
                    }
                }
                assert_eq!(covered, live);
                assert_eq!(count, n.div_ceil(PACKED_MAX_LANES).max(n.min(stages)));
            }
        }
        // Intact multi-lane cohorts survive peer retirement without splitting on multi-stage pipelines.
        let collect = |mut c: Cohorts| -> (Vec<u16>, [u16; 16]) {
            let mut out = Vec::new();
            let mut next_prior = [0u16; 16];
            while let Some(start) = c.next(0) {
                let mask = c.groups[start];
                out.push(mask);
                for i in 0..16 {
                    if mask & (1 << i) != 0 {
                        next_prior[i] = c.take(i);
                    }
                }
            }
            (out, next_prior)
        };
        for (n, width) in [(8usize, 2usize), (16, 4)] {
            let mut live = ((1u32 << n) - 1) as u16;
            let (init, prior) = collect(Cohorts::partition_sticky_masks(&[0; 16], live, live, 0, 0, 4, true).unwrap());
            assert_eq!(init.len(), 4);
            assert!(init.iter().all(|m| m.count_ones() as usize == width));
            // Retire waves one by one: remaining intact waves never split.
            for retired in 0..3 {
                live &= !init[retired];
                let (kept, _) = collect(Cohorts::partition_sticky_masks(&prior, live, live, 0, 0, 4, true).unwrap());
                assert_eq!(kept, init[(retired + 1)..]);
            }
            // Retiring one member of wave 0 preserves waves 1..3 intact.
            let partial = (((1u32 << n) - 1) as u16) ^ 1;
            let (kept, _) = collect(Cohorts::partition_sticky_masks(&prior, partial, partial, 0, 0, 4, true).unwrap());
            assert_eq!(kept[0], init[0] ^ 1);
            assert_eq!(&kept[1..], &init[1..]);
        }
    }

    #[test]
    fn staggered_pairs_join_without_reissuing_busy_lanes() {
        let mut prior = [0; 16];
        for n in 5..=16 {
            let live = ((1u32 << n) - 1) as u16;
            let plan = Cohorts::partition_sticky_masks(&prior, live, live, 0, 0, 4, true).unwrap();
            prior = plan.cohort_of;
        }
        let plan = Cohorts::partition_sticky_masks(&prior, u16::MAX, u16::MAX, 0, 0, 4, true).unwrap();
        assert_eq!(plan.eligible.count_ones(), 4);
        assert!(plan.cohort_of.iter().all(|m| m.count_ones() == 4));

        let pairs = std::array::from_fn(|i| 3u16 << (i & !1));
        let pending = Cohorts::partition_sticky_masks(&pairs, 0xffff, 0xfffe, 0, 0, 4, true).unwrap();
        assert_eq!(pending.cohort_of[0], 0xf);
        assert_eq!(pending.eligible & 0xf, 0);
        assert_eq!(pending.groups[4], 0xf0);
        for draft in [0, 0x30] {
            let verify = Cohorts::partition_sticky_masks(&pairs, 0xffff, 0xffff, draft, 0, 4, false).unwrap();
            assert_eq!(verify.cohort_of, pairs);
        }
        assert_eq!(pending.cohort_of[4], 0xf0);
        let drain = Cohorts::partition_sticky_masks(&pairs, 0xff, 0xff, 0, 0, 4, true).unwrap();
        assert_eq!(&drain.cohort_of[..8], &pairs[..8]);
    }

    #[test]
    fn wave_pack_uneven_widths_and_out_of_order_completion_conserve_slots() {
        for count in 1..=16 {
            for free in 1..=4 {
                let width = wave_cap(count, free);
                assert!((1..=PACKED_MAX_LANES).contains(&width));
                assert!((width - 1) * free < count);
                assert!(width == PACKED_MAX_LANES || width * free >= count);
            }
        }
        let step = |lane| Microbatch::Decode {
            step_seq: lane as u64 + 1,
            lane,
            start_pos: 64,
            anchor_token: 1,
            drafts: vec![2, 3, 4],
            scores: Scores::None,
        };
        let mut waves = Waves::default();
        let mut stats = ScheduleStats::default();
        waves.enter(&Microbatch::Packed(vec![step(0), step(15)]), &mut stats);
        waves.enter(&Microbatch::Packed(vec![step(7), step(8)]), &mut stats);
        assert!(!waves.timed(0) && waves.timed(15));
        waves.complete(15);
        waves.complete(7);
        assert_eq!((waves.depth(), waves.lanes()), (2, 2));
        assert!(!waves.timed(15));
        waves.complete(8);
        assert_eq!((waves.depth(), waves.lanes()), (1, 1));
        waves.complete(0);
        assert_eq!((waves.depth(), waves.lanes(), waves.timed), (0, 0, 0));
        assert_eq!((stats.peak_wave_depth, stats.peak_decode_lanes), (2, 4));
    }
}

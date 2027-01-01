//! Which lanes step together, and the turns between prompt tiles and steps.
//!
//! Physical decode commands and logical per-lane completions have different
//! lifetimes. A score read can keep a lane busy after its wave has left.
use super::*;

/// Arbitrary-width set of lane indices (`0..N`), stack-only for `lane < 64`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct LaneSet {
    low: u64,
    high: Vec<u64>,
}

impl LaneSet {
    fn trim(&mut self) {
        while self.high.last() == Some(&0) {
            self.high.pop();
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.low == 0 && self.high.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.low.count_ones() as usize
            + self.high.iter().map(|w| w.count_ones() as usize).sum::<usize>()
    }

    pub(super) fn contains(&self, lane: usize) -> bool {
        if lane < 64 {
            (self.low >> lane) & 1 != 0
        } else {
            let word = lane / 64 - 1;
            self.high
                .get(word)
                .is_some_and(|&bits| (bits >> (lane % 64)) & 1 != 0)
        }
    }

    pub(super) fn insert(&mut self, lane: usize) {
        if lane < 64 {
            self.low |= 1u64 << lane;
        } else {
            let word = lane / 64 - 1;
            if self.high.len() <= word {
                self.high.resize(word + 1, 0);
            }
            self.high[word] |= 1u64 << (lane % 64);
        }
    }

    pub(super) fn remove(&mut self, lane: usize) {
        if lane < 64 {
            self.low &= !(1u64 << lane);
        } else {
            let word = lane / 64 - 1;
            if let Some(bits) = self.high.get_mut(word) {
                *bits &= !(1u64 << (lane % 64));
                self.trim();
            }
        }
    }

    pub(super) fn union_assign(&mut self, other: &Self) {
        self.low |= other.low;
        if self.high.len() < other.high.len() {
            self.high.resize(other.high.len(), 0);
        }
        for (dst, &src) in self.high.iter_mut().zip(&other.high) {
            *dst |= src;
        }
        self.trim();
    }

    pub(super) fn difference_assign(&mut self, other: &Self) {
        self.low &= !other.low;
        for (dst, &src) in self.high.iter_mut().zip(&other.high) {
            *dst &= !src;
        }
        self.trim();
    }

    pub(super) fn intersection(&self, other: &Self) -> Self {
        let low = self.low & other.low;
        let mut high = Vec::new();
        let words = self.high.len().min(other.high.len());
        if words > 0 {
            high.reserve(words);
            for i in 0..words {
                high.push(self.high[i] & other.high[i]);
            }
        }
        let mut out = Self { low, high };
        out.trim();
        out
    }

    pub(super) fn is_subset_of(&self, other: &Self) -> bool {
        if (self.low & !other.low) != 0 {
            return false;
        }
        for (i, &w) in self.high.iter().enumerate() {
            let rhs = other.high.get(i).copied().unwrap_or(0);
            if (w & !rhs) != 0 {
                return false;
            }
        }
        true
    }

    pub(super) fn is_disjoint(&self, other: &Self) -> bool {
        if (self.low & other.low) != 0 {
            return false;
        }
        self.high.iter().zip(&other.high).all(|(&a, &b)| (a & b) == 0)
    }

    pub(super) fn first(&self) -> Option<usize> {
        if self.low != 0 {
            return Some(self.low.trailing_zeros() as usize);
        }
        for (i, &w) in self.high.iter().enumerate() {
            if w != 0 {
                return Some((i + 1) * 64 + w.trailing_zeros() as usize);
            }
        }
        None
    }

    pub(super) fn pop_first(&mut self) -> Option<usize> {
        let lane = self.first()?;
        self.remove(lane);
        Some(lane)
    }

    pub(super) fn first_at_or_after(&self, start: usize) -> Option<usize> {
        if start < 64 {
            let masked = self.low & (!0u64 << start);
            if masked != 0 {
                return Some(masked.trailing_zeros() as usize);
            }
            for (i, &w) in self.high.iter().enumerate() {
                if w != 0 {
                    return Some((i + 1) * 64 + w.trailing_zeros() as usize);
                }
            }
            None
        } else {
            let word = start / 64 - 1;
            let bit = start % 64;
            if let Some(&w) = self.high.get(word) {
                let masked = w & (!0u64 << bit);
                if masked != 0 {
                    return Some((word + 1) * 64 + masked.trailing_zeros() as usize);
                }
            }
            for (i, &w) in self.high.iter().enumerate().skip(word + 1) {
                if w != 0 {
                    return Some((i + 1) * 64 + w.trailing_zeros() as usize);
                }
            }
            None
        }
    }

    pub(super) fn for_each(&self, mut f: impl FnMut(usize)) {
        let mut bits = self.low;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            f(tz);
            bits &= bits - 1;
        }
        for (i, &word) in self.high.iter().enumerate() {
            let mut bits = word;
            let base = (i + 1) * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                f(base + tz);
                bits &= bits - 1;
            }
        }
    }

    #[cfg(test)]
    fn from_mask(mask: u64) -> Self {
        Self { low: mask, high: Vec::new() }
    }

    #[cfg(test)]
    fn from_range(n: usize) -> Self {
        let mut set = Self::default();
        for lane in 0..n {
            set.insert(lane);
        }
        set
    }
}

#[derive(Default)]
pub(super) struct Waves {
    // A lane belongs to at most one pending step. Bits are cleared only
    // after that lane's reply from every stage, independent of reply order.
    pending: Vec<LaneSet>,
    timed: LaneSet,
}

// TODO(proof #1217): free slots divide only eligible lanes, with each nonempty group bounded by `packed_cap`.
pub(super) fn wave_cap(ready: usize, slots: usize, packed_cap: usize) -> usize {
    debug_assert!(slots > 0);
    let max_width = packed_cap.max(1);
    ready.div_ceil(slots).clamp(1, max_width)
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
    groups: Vec<LaneSet>,
    cohort_of: Vec<LaneSet>,
    eligible: LaneSet,
    verified: LaneSet,
    current: LaneSet,
}

impl Cohorts {
    pub fn decoding(
        lanes: &[Option<ActiveLane>],
        cfg: &SchedulerConfig,
        stages: usize,
        packed_cap: usize,
    ) -> Option<Self> {
        let mut draft = LaneSet::default();
        let mut verified = LaneSet::default();
        let mut draining = false;
        let mut live = LaneSet::default();
        let mut ready = LaneSet::default();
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
            draining |= !a.grouped.is_empty();
            live.insert(i);
            if a.ready_for_decode_inject() {
                ready.insert(i);
                if a.pending_drafts.as_ref().is_some_and(|d| !d.is_empty()) {
                    verified.insert(i);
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
                    draft.insert(i);
                }
            }
        }
        let stages = stages.max(1);
        let max_width = packed_cap.max(1);
        let mut out = if cfg.prefill_interleave {
            Self::by_slot(live, &ready, &draft, lanes.len(), stages, max_width)
        } else {
            let threshold = if stages > 1 { stages } else { max_width };
            if !draining && live.len() <= threshold {
                return None;
            }
            if stages > 1 {
                Self::partition_sticky(lanes, live, &ready, &draft, stages, max_width)
            } else {
                Self::partition(live, &ready, &draft, lanes.len(), 1, max_width)
            }
        }?;
        out.verified = verified;
        Some(out)
    }

    // TODO(proof #1217): each full slot range survives churn elsewhere unless it would
    // strand one lane on a single stage or starve pipeline stages.
    fn by_slot(
        mut live: LaneSet,
        ready: &LaneSet,
        draft: &LaneSet,
        num_lanes: usize,
        stages: usize,
        packed_cap: usize,
    ) -> Option<Self> {
        let n = live.len();
        if n < 2 {
            return None;
        }
        let stages = stages.max(1);
        let max_width = packed_cap.max(1);
        let chunk = if stages > 1 {
            n.div_ceil(stages).clamp(1, max_width)
        } else {
            max_width
        };
        let mut out = Self::empty(num_lanes);
        let mut used = 0usize;
        if chunk >= 2 {
            for start in (0..num_lanes).step_by(chunk) {
                if start + chunk > num_lanes {
                    break;
                }
                let mut slots = LaneSet::default();
                for lane in start..start + chunk {
                    slots.insert(lane);
                }
                if slots.is_subset_of(&live) {
                    let rem = live.len() - chunk;
                    let fits = if stages > 1 {
                        rem >= stages.saturating_sub(used + 1)
                    } else {
                        rem != 1
                    };
                    if fits {
                        out.admit(&slots, ready, draft);
                        live.difference_assign(&slots);
                        used += 1;
                    }
                }
            }
        }
        out.balance(live, ready, draft, stages.saturating_sub(used).max(1), max_width);
        Some(out)
    }

    fn empty(num_lanes: usize) -> Self {
        Self {
            groups: vec![LaneSet::default(); num_lanes],
            cohort_of: vec![LaneSet::default(); num_lanes],
            eligible: LaneSet::default(),
            verified: LaneSet::default(),
            current: LaneSet::default(),
        }
    }

    fn admit(&mut self, mask: &LaneSet, ready: &LaneSet, draft: &LaneSet) {
        mask.for_each(|lane| {
            self.cohort_of[lane] = mask.clone();
        });
        if mask.is_subset_of(ready) {
            let drafted = mask.intersection(draft);
            let issuing = if drafted.is_empty() { mask.clone() } else { drafted };
            if let Some(first) = issuing.first() {
                self.eligible.insert(first);
                self.groups[first] = issuing;
            }
        }
    }

    // TODO(proof #1217): intact multi-lane cohorts take precedence over filling
    // vacated pipeline stages on peer-wave retirement (e.g., 8->6 keeps 3 intact pairs;
    // 16->12 keeps 3 intact groups of 4), without overlapping lanes; remaining live lanes
    // balance across any remaining stages. Under `prefill_interleave`, `by_slot` runs instead.
    fn partition_sticky(
        lanes: &[Option<ActiveLane>],
        live: LaneSet,
        ready: &LaneSet,
        draft: &LaneSet,
        stages: usize,
        packed_cap: usize,
    ) -> Option<Self> {
        // Draft masks can be empty during verification. Count in-flight lanes too.
        let ordinary = lanes.iter().flatten().all(|lane| !lane.spec_enabled());
        let prior: Vec<LaneSet> = lanes
            .iter()
            .map(|a| a.as_ref().map_or_else(LaneSet::default, |lane| lane.grouped.clone()))
            .collect();
        Self::partition_sticky_masks(&prior, live, ready, draft, stages, packed_cap, ordinary)
    }

    fn partition_sticky_masks(
        prior: &[LaneSet],
        mut live: LaneSet,
        ready: &LaneSet,
        draft: &LaneSet,
        stages: usize,
        packed_cap: usize,
        ordinary: bool,
    ) -> Option<Self> {
        if live.len() < 2 {
            return None;
        }
        let max_width = packed_cap.max(1);
        let mut out = Self::empty(prior.len());
        let mut used = 0usize;
        let mut leaders = LaneSet::default();
        let mut seen = LaneSet::default();
        for (i, mask) in prior.iter().enumerate() {
            if !live.contains(i) || seen.contains(i) {
                continue;
            }
            if mask.len() < 2
                || mask.len() > max_width
                || !mask.is_subset_of(&live)
                || !mask.is_disjoint(&seen)
            {
                continue;
            }
            let mut agreed = true;
            mask.for_each(|j| {
                if prior.get(j) != Some(mask) {
                    agreed = false;
                }
            });
            if agreed {
                if ordinary {
                    leaders.insert(i);
                } else {
                    out.admit(mask, ready, draft);
                }
                live.difference_assign(mask);
                seen.union_assign(mask);
                used += 1;
            }
        }
        // TODO(proof #1217): combine only disjoint intact cohorts within the
        // row budget and keep at least one wave per stage. Recheck readiness
        // on the union so a busy lane never enters the pipeline twice.
        while let Some(first) = leaders.pop_first() {
            let mut mask = prior[first].clone();
            let width = mask.len();
            if used > stages && width <= max_width / 2 {
                let mut next = leaders.first();
                while let Some(peer) = next {
                    if prior[peer].len() <= max_width - width {
                        mask.union_assign(&prior[peer]);
                        leaders.remove(peer);
                        used -= 1;
                        break;
                    }
                    next = leaders.first_at_or_after(peer + 1);
                }
            }
            out.admit(&mask, ready, draft);
        }
        out.balance(live, ready, draft, stages.saturating_sub(used).max(1), max_width);
        Some(out)
    }

    // Balanced disjoint groups cover all live lanes, with each group width in `1..=max_width`
    // and wave count proved by `gaudium_base::rattle_bounds::checked_wave_partition`.
    fn partition(
        live: LaneSet,
        ready: &LaneSet,
        draft: &LaneSet,
        num_lanes: usize,
        stages: usize,
        packed_cap: usize,
    ) -> Option<Self> {
        if live.len() < 2 {
            return None;
        }
        let mut out = Self::empty(num_lanes);
        out.balance(live, ready, draft, stages, packed_cap);
        Some(out)
    }

    fn balance(
        &mut self,
        mut live: LaneSet,
        ready: &LaneSet,
        draft: &LaneSet,
        stages: usize,
        packed_cap: usize,
    ) {
        let n = live.len();
        if n == 0 {
            return;
        }
        let max_width = packed_cap.max(1);
        let stages = stages.max(1);
        let count = gaudium_base::rattle_bounds::checked_wave_partition(
            n as u64,
            max_width as u64,
            stages as u64,
        )
        .expect("non-empty balanced wave partition") as usize;
        for left in (1..=count).rev() {
            let take = live.len().div_ceil(left);
            let mut mask = LaneSet::default();
            for _ in 0..take {
                if let Some(lane) = live.pop_first() {
                    mask.insert(lane);
                }
            }
            self.admit(&mask, ready, draft);
        }
    }

    // TODO(proof #1217): only delay a new group with actual drafts to verify.
    // A group issuing drafts contains only lanes with no pending reply.
    pub fn next_paced(
        &self,
        rr: usize,
        pace: Option<&EntryPace>,
        now_us: u64,
    ) -> (Option<usize>, Option<u64>) {
        if !self.current.is_empty() || pace.is_none() || self.verified.is_empty() {
            return (self.next(rr), None);
        }
        let from = |start| std::iter::successors(self.eligible.first_at_or_after(start), |&i| {
            self.eligible.first_at_or_after(i + 1)
        });
        let ready = from(rr).chain(from(0).take_while(|&i| i < rr))
            .map(|rep| (rep, !self.groups[rep].is_disjoint(&self.verified)));
        next_step(ready, pace, now_us)
    }

    pub fn next(&self, rr: usize) -> Option<usize> {
        if !self.current.is_empty() {
            return self.current.first();
        }
        if self.eligible.is_empty() {
            return None;
        }
        self.eligible
            .first_at_or_after(rr)
            .or_else(|| self.eligible.first())
    }

    pub fn take(&mut self, lane: usize) -> LaneSet {
        if self.current.is_empty() {
            self.current = self.groups[lane].clone();
            self.eligible.difference_assign(&self.current);
        }
        self.current.remove(lane);
        self.cohort_of[lane].clone()
    }

    pub fn between_groups(&self) -> bool {
        self.current.is_empty()
    }
}

impl Waves {
    pub fn depth(&self) -> usize {
        self.pending.len()
    }

    pub fn lanes(&self) -> usize {
        self.pending.iter().map(LaneSet::len).sum()
    }

    // TODO(proof #1217): each physical broadcast owns one disjoint nonempty set of admitted lanes.
    pub fn enter(&mut self, step: &Microbatch, stats: &mut ScheduleStats) {
        let steps = match step {
            Microbatch::Packed(steps) => steps.as_slice(),
            _ => std::slice::from_ref(step),
        };
        let mut mask = LaneSet::default();
        let mut timed = None;
        for item in steps {
            let Microbatch::Decode { lane, drafts, .. } = item else {
                unreachable!()
            };
            debug_assert!(!mask.contains(*lane));
            mask.insert(*lane);
            if !drafts.is_empty() {
                timed = Some(*lane);
            }
        }
        debug_assert!(!mask.is_empty() && self.pending.iter().all(|m| m.is_disjoint(&mask)));
        self.pending.push(mask);
        // split_step attributes the same compute time to every lane. Sample it once.
        if let Some(lane) = timed {
            self.timed.insert(lane);
        }
        stats.peak_wave_depth = stats.peak_wave_depth.max(self.depth());
        stats.peak_decode_lanes = stats.peak_decode_lanes.max(self.lanes());
    }

    pub fn timed(&self, lane: usize) -> bool {
        self.timed.contains(lane)
    }

    // TODO(proof #1217): the last lane to finish all stages releases exactly one wave, even on cancellation.
    pub fn complete(&mut self, lane: usize) {
        let i = self
            .pending
            .iter()
            .position(|m| m.contains(lane))
            .expect("step belongs to a wave");
        self.timed.remove(lane);
        self.pending[i].remove(lane);
        if self.pending[i].is_empty() {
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
        let empty = LaneSet::default();
        for live_bits in 0..=u16::MAX {
            let live = LaneSet::from_mask(u64::from(live_bits));
            let Some(groups) = Cohorts::by_slot(live.clone(), &live, &empty, 16, 1, 4) else {
                assert!(live.len() < 2);
                continue;
            };
            let mut covered = LaneSet::default();
            for g in groups.groups.iter().filter(|g| !g.is_empty()) {
                assert!(covered.is_disjoint(g));
                assert!((2..=4).contains(&g.len()));
                covered.union_assign(g);
            }
            assert_eq!(live, covered);
            assert_eq!(groups.eligible.len(), live.len().div_ceil(4));
        }
        let all16 = LaneSet::from_range(16);
        let restored = Cohorts::by_slot(all16.clone(), &all16, &empty, 16, 1, 4).unwrap();
        for slot in 0..16 {
            let mut live = all16.clone();
            live.remove(slot);
            let reduced = Cohorts::by_slot(live.clone(), &live, &empty, 16, 1, 4).unwrap();
            for (i, mask) in restored.groups.iter().enumerate() {
                if !mask.contains(slot) && !mask.is_empty() {
                    assert_eq!(&reduced.groups[i], mask);
                }
            }
        }
        // Multi-stage pipelines always fill every stage when enough lanes are active, including N > 16.
        for stages in [2usize, 4] {
            for cap in [4usize, 8, 16] {
                for n in [2usize, 3, 5, 8, 12, 16, 20, 24, 32, 65] {
                    let live = LaneSet::from_range(n);
                    let groups = Cohorts::by_slot(live.clone(), &live, &empty, n, stages, cap).unwrap();
                    let mut covered = LaneSet::default();
                    let mut count = 0;
                    for g in groups.groups.iter().filter(|g| !g.is_empty()) {
                        assert!(covered.is_disjoint(g));
                        assert!((1..=cap).contains(&g.len()));
                        covered.union_assign(g);
                        count += 1;
                    }
                    assert_eq!(covered, live);
                    assert_eq!(count, n.div_ceil(cap).max(n.min(stages)));
                }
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
        let eight = LaneSet::from_mask(0xff);
        let draft = LaneSet::from_mask(0x06);
        let empty = LaneSet::default();
        let mut pending = Cohorts::partition(eight.clone(), &eight, &draft, 16, 1, 4).unwrap();
        for lane in [1, 2, 4, 5, 6, 7] {
            assert_eq!(pending.next(0), Some(lane));
            pending.take(lane);
        }
        assert_eq!(pending.next(0), None);
        let ready = LaneSet::from_mask(0x0f);
        let done = Cohorts::partition(eight.clone(), &ready, &empty, 16, 1, 4).unwrap();
        assert_eq!(done.groups[0], LaneSet::from_mask(0x0f));
        // Four-stage pipeline splits 8 live lanes into 4 balanced pairs (one wave per card).
        let four = Cohorts::partition(eight.clone(), &eight, &empty, 16, 4, 4).unwrap();
        assert_eq!(
            [&four.groups[0], &four.groups[2], &four.groups[4], &four.groups[6]],
            [
                &LaneSet::from_mask(0x03),
                &LaneSet::from_mask(0x0c),
                &LaneSet::from_mask(0x30),
                &LaneSet::from_mask(0xc0),
            ]
        );
    }

    #[test]
    fn cohorts_pace_drafted_verify_waves_without_stalling_mid_cohort_or_draft_issue() {
        let partition = |draft, verified| {
            let live = LaneSet::from_range(8);
            let mut groups = Cohorts::partition(live.clone(), &live, &LaneSet::from_mask(draft), 8, 4, 4).unwrap();
            groups.verified = LaneSet::from_mask(verified);
            groups
        };
        let mut pace = EntryPace::default();
        pace.note_step(12_000.0);
        pace.note_draft(6_000.0);
        assert_eq!(pace.gap_us(), 15_000);
        pace.entered(0, 100_000);

        let all = LaneSet::from_range(72);
        let mut wide = Cohorts::partition(all.clone(), &all, &LaneSet::default(), 72, 4, 4).unwrap();
        wide.verified = all;
        // Starting above bit 63 must wrap to the only eligible unheld group.
        assert_eq!(wide.next_paced(68, Some(&pace), 105_000), (Some(0), None));
        for lane in 0..4 {
            wide.take(lane);
        }
        assert_eq!(wide.next_paced(68, Some(&pace), 105_000), (None, Some(10_000)));
        assert_eq!(wide.next_paced(68, Some(&pace), 115_000), (Some(68), None));

        // Four pairs of 8 lanes: all 4 pairs carry verified drafts.
        let mut all_verified = partition(0, 0xff);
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
        let k0 = partition(0, 0);
        assert_eq!(k0.next_paced(2, Some(&pace), 105_000), (Some(2), None));
        let issuing = partition(0x0c, 0xf3);
        assert_eq!(issuing.next_paced(2, Some(&pace), 105_000), (Some(2), None));

        // Anchor-only cohort whose pending_drafts was Some(empty) (e.g., EOS-first MTP batch)
        // must never enter `verified` or be delayed by EntryPace.
        let anchor_only = partition(0, 0xf3);
        assert_eq!(anchor_only.next_paced(2, Some(&pace), 105_000), (Some(2), None));
    }

    #[test]
    fn groups_survive_out_of_order_replies_and_holes() {
        let empty = LaneSet::default();
        for live_bits in 1..=u16::MAX {
            let live = LaneSet::from_mask(u64::from(live_bits));
            let n = live.len();
            if n < 2 {
                assert!(Cohorts::partition(live.clone(), &live, &empty, 16, 1, 4).is_none());
                continue;
            }
            let mut all = Cohorts::partition(live.clone(), &live, &empty, 16, 1, 4).unwrap();
            let mut covered = LaneSet::default();
            let mut count = 0;
            let mut rr = 13;
            while let Some(start) = all.next(rr) {
                let mask = all.groups[start].clone();
                assert!((2..=4).contains(&mask.len()));
                assert!(covered.is_disjoint(&mask));
                covered.union_assign(&mask);
                count += 1;
                let mut delayed_ready = live.clone();
                delayed_ready.remove(start);
                let delayed = Cohorts::partition(live.clone(), &delayed_ready, &empty, 16, 1, 4).unwrap();
                assert!(!delayed.eligible.contains(start));
                assert_eq!(!delayed.eligible.is_empty(), n > 4);
                mask.for_each(|i| {
                    assert_eq!(all.next(rr), Some(i));
                    all.take(i);
                    rr = (i + 1) % 16;
                });
                assert!(all.between_groups());
            }
            assert_eq!(covered, live);
            assert_eq!(count, n.div_ceil(4));
        }
        // Multi-stage partitioning covers odd, even, and > 16 / > 64 lane counts across stages.
        for stages in [2usize, 4] {
            for cap in [4usize, 8, 16] {
                for n in [2usize, 3, 5, 8, 12, 16, 20, 24, 32, 65, 130] {
                    let live = LaneSet::from_range(n);
                    let mut all = Cohorts::partition(live.clone(), &live, &empty, n, stages, cap).unwrap();
                    let mut covered = LaneSet::default();
                    let mut count = 0;
                    while let Some(start) = all.next(0) {
                        let mask = all.groups[start].clone();
                        assert!((1..=cap).contains(&mask.len()));
                        assert!(covered.is_disjoint(&mask));
                        covered.union_assign(&mask);
                        count += 1;
                        mask.for_each(|i| {
                            all.take(i);
                        });
                    }
                    assert_eq!(covered, live);
                    assert_eq!(count, n.div_ceil(cap).max(n.min(stages)));
                }
            }
        }
        // Intact multi-lane cohorts survive peer retirement without splitting on multi-stage pipelines.
        let collect = |mut c: Cohorts, num_lanes: usize| -> (Vec<LaneSet>, Vec<LaneSet>) {
            let mut out = Vec::new();
            let mut next_prior = vec![LaneSet::default(); num_lanes];
            while let Some(start) = c.next(0) {
                let mask = c.groups[start].clone();
                mask.for_each(|i| {
                    next_prior[i] = c.take(i);
                });
                out.push(mask);
            }
            (out, next_prior)
        };
        for (n, cap, expected_waves, width) in [(8usize, 4usize, 4usize, 2usize), (16, 4, 4, 4), (24, 4, 6, 4), (24, 16, 4, 6), (72, 4, 18, 4)] {
            let mut live = LaneSet::from_range(n);
            let blank = vec![LaneSet::default(); n];
            let (init, prior) = collect(
                Cohorts::partition_sticky_masks(&blank, live.clone(), &live, &empty, 4, cap, true).unwrap(),
                n,
            );
            assert_eq!(init.len(), expected_waves);
            assert!(init.iter().all(|m| m.len() == width));
            // Retire waves one by one: remaining intact waves never split.
            for retired in 0..(expected_waves - 1) {
                live.difference_assign(&init[retired]);
                let (kept, _) = collect(
                    Cohorts::partition_sticky_masks(&prior, live.clone(), &live, &empty, 4, cap, true).unwrap(),
                    n,
                );
                assert_eq!(kept, init[(retired + 1)..]);
            }
            // Retiring one member of wave 0 preserves remaining waves intact.
            let mut partial = LaneSet::from_range(n);
            partial.remove(0);
            let (kept, _) = collect(
                Cohorts::partition_sticky_masks(&prior, partial.clone(), &partial, &empty, 4, cap, true).unwrap(),
                n,
            );
            let mut first = init[0].clone();
            first.remove(0);
            assert_eq!(kept[0], first);
            assert_eq!(&kept[1..], &init[1..]);
        }
    }

    #[test]
    fn staggered_pairs_join_without_reissuing_busy_lanes() {
        let empty = LaneSet::default();
        let mut prior = vec![empty.clone(); 16];
        for n in 5..=16 {
            let live = LaneSet::from_range(n);
            let plan = Cohorts::partition_sticky_masks(&prior, live.clone(), &live, &empty, 4, 4, true).unwrap();
            prior = plan.cohort_of;
        }
        let live = LaneSet::from_range(16);
        let plan = Cohorts::partition_sticky_masks(&prior, live.clone(), &live, &empty, 4, 4, true).unwrap();
        assert_eq!(plan.eligible.len(), 4);
        assert!(plan.cohort_of.iter().all(|m| m.len() == 4));

        // Include pairs in the extension words as well as the inline mask.
        for n in [16, 72] {
            let pairs: Vec<_> = (0..n).map(|i| {
                let mut pair = LaneSet::default();
                pair.insert(i);
                pair.insert(i ^ 1);
                pair
            }).collect();
            let live = LaneSet::from_range(n);
            let mut ready = live.clone();
            ready.remove(n - 4);
            let pending = Cohorts::partition_sticky_masks(&pairs, live.clone(), &ready, &empty, 4, 4, true).unwrap();
            assert_eq!(pending.cohort_of[n - 4].len(), 4);
            assert!(pending.eligible.is_disjoint(&pending.cohort_of[n - 4]));
            assert_eq!(pending.groups[4], LaneSet::from_mask(0xf0));
            for draft in [LaneSet::default(), LaneSet::from_mask(0x30)] {
                let verify = Cohorts::partition_sticky_masks(&pairs, live.clone(), &live, &draft, 4, 4, false).unwrap();
                assert_eq!(verify.cohort_of, pairs);
            }
            let rest = LaneSet::from_range(8);
            let drain = Cohorts::partition_sticky_masks(&pairs, rest.clone(), &rest, &empty, 4, 4, true).unwrap();
            assert_eq!(&drain.cohort_of[..8], &pairs[..8]);
        }
    }

    #[test]
    fn wave_pack_uneven_widths_and_out_of_order_completion_conserve_slots() {
        for cap in [4usize, 8, 16] {
            for count in 1..=70 {
                for free in 1..=4 {
                    let width = wave_cap(count, free, cap);
                    assert!((1..=cap).contains(&width));
                    assert!((width - 1) * free < count);
                    assert!(width == cap || width * free >= count);
                }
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
        waves.enter(&Microbatch::Packed(vec![step(0), step(15), step(64), step(129)]), &mut stats);
        waves.enter(&Microbatch::Packed(vec![step(7), step(65)]), &mut stats);
        assert!(!waves.timed(0) && !waves.timed(15) && !waves.timed(64) && waves.timed(129));
        waves.complete(129);
        waves.complete(7);
        assert_eq!((waves.depth(), waves.lanes()), (2, 4));
        assert!(!waves.timed(129));
        waves.complete(65);
        assert_eq!((waves.depth(), waves.lanes()), (1, 3));
        waves.complete(64);
        waves.complete(15);
        waves.complete(0);
        assert_eq!((waves.depth(), waves.lanes(), waves.timed.is_empty()), (0, 0, true));
        assert_eq!((stats.peak_wave_depth, stats.peak_decode_lanes), (2, 6));
    }
}

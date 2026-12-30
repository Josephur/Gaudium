//! Slot book of the routed-expert slot cache (`engine/moe_slots.rs`): which expert each device
//! slot of a spilled MoE layer holds, which slot each expert is in, and how recently each expert
//! was routed to. Pure host bookkeeping: no device, no threads.
//!
//! Every slot carries an [`ExpertSlotGuard`] and changes state only through it, so the verified
//! slot lifecycle (`gaudium/decisions/src/lifecycle.rs`) decides every transition: a slot is
//! taken for a fill only by `slot_take` (a free slot, or a ready one whose expert the waiting
//! gate does not need, while no launch can read the layer's slots), written only while
//! `SlotFilling`, and readable by the card only once published (`SlotReady`).
//!
//! The book mirrors the device table of its layer (`slot_of`): the engine writes a table entry
//! after the book changes it ([`LayerBook::claim`] unbinds the evicted expert,
//! [`LayerBook::publish`] binds the new one), and the card reads nothing else to find a slot.
//!
//! [`plan_build`] is the work-list layout of the W4L / W8 slot-pool expert kernels
//! (`kernels/tpc/moe_w4_plan_gaudi2.c`), kept for the slot-pool form.

use crate::core::lifecycle::ExpertSlotGuard;
use crate::decisions::{slot_take, SlotState};

/// One device slot: its lifecycle and the expert it holds (`-1`: none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEntry {
    pub guard: ExpertSlotGuard,
    pub expert: i32,
}

impl Default for SlotEntry {
    fn default() -> Self {
        Self {
            guard: ExpertSlotGuard::new(),
            expert: -1,
        }
    }
}

/// A fill the engine must carry out: copy `expert` into `slot` (whose table entry for
/// `evicted`, if any, it unbinds first), then [`LayerBook::publish`] it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FillJob {
    pub slot: usize,
    pub expert: usize,
    pub evicted: Option<usize>,
}

/// The slots of one spilled layer.
#[derive(Debug, Clone)]
pub struct LayerBook {
    pub n_experts: usize,
    pub slots: Vec<SlotEntry>,
    /// Slot of each expert, `-1` for none: what the device table says once the engine has
    /// written the changes of the last claim and publish.
    pub slot_of: Vec<i32>,
    /// Tick at which each expert was last routed to (0: never).
    pub last_used: Vec<u64>,
}

impl LayerBook {
    /// A layer of `n_experts` experts whose first `n_slots` experts are loaded into slots
    /// `0..n_slots` and ready.
    pub fn new(n_experts: usize, n_slots: usize) -> Self {
        assert!(n_slots <= n_experts, "{n_slots} slots for {n_experts} experts");
        let mut slots = vec![SlotEntry::default(); n_slots];
        let mut slot_of = vec![-1i32; n_experts];
        for (s, e) in slots.iter_mut().enumerate() {
            e.guard.begin_fill().expect("Free -> Filling");
            e.guard.mark_loaded().expect("Filling -> Loaded");
            e.guard.publish().expect("Loaded -> Ready");
            e.expert = s as i32;
            slot_of[s] = s as i32;
        }
        Self {
            n_experts,
            slots,
            slot_of,
            last_used: vec![0; n_experts],
        }
    }

    /// The device table of this layer: the slot of every expert, `-1` for none.
    pub fn table(&self) -> &[i32] {
        &self.slot_of
    }

    /// The slot that holds `expert`, if one does and it is ready.
    pub fn resident(&self, expert: usize) -> Option<usize> {
        let s = *self.slot_of.get(expert)?;
        (s >= 0 && self.slots[s as usize].guard.state() == SlotState::SlotReady)
            .then_some(s as usize)
    }

    /// Records that `ids` were routed to at `tick` (ids outside the layer are ignored).
    pub fn touch(&mut self, ids: &[i32], tick: u64) {
        for &id in ids {
            if id >= 0 && (id as usize) < self.n_experts {
                self.last_used[id as usize] = tick;
            }
        }
    }

    /// Takes a slot for every expert of `needed` that has none, for the gate that needs them:
    /// a free slot first, else the least recently used ready slot whose expert `needed` does not
    /// name. `quiet`: no launch can read this layer's slots now (the device is parked at this
    /// layer's gate, or idle); without it only free slots are taken. The evicted experts leave
    /// `slot_of` at once; the new ones enter it at [`Self::publish`].
    pub fn claim(&mut self, needed: &[usize], quiet: bool) -> Result<Vec<FillJob>, String> {
        let mut jobs = Vec::new();
        for &e in needed {
            if e >= self.n_experts {
                return Err(format!("expert {e} of a layer of {}", self.n_experts));
            }
            if self.slot_of[e] >= 0 || jobs.iter().any(|j: &FillJob| j.expert == e) {
                continue;
            }
            // the slots the verified `slot_take` would give this gate; a free one first, else the
            // least recently routed one
            let takeable = |q: &SlotEntry| {
                let old_needed = q.expert >= 0 && needed.contains(&(q.expert as usize));
                slot_take(q.guard.state(), old_needed, quiet) != q.guard.state()
            };
            let pick = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, q)| takeable(q))
                .min_by_key(|(_, q)| {
                    (
                        q.guard.state() != SlotState::SlotFree,
                        if q.expert >= 0 { self.last_used[q.expert as usize] } else { 0 },
                    )
                })
                .map(|(s, _)| s);
            let Some(s) = pick else {
                return Err(format!(
                    "no slot for expert {e}: {} slots, {} experts needed at once",
                    self.slots.len(),
                    needed.len()
                ));
            };
            let old = self.slots[s].expert;
            let old_needed = old >= 0 && needed.contains(&(old as usize));
            self.slots[s]
                .guard
                .take(old_needed, quiet)
                .map_err(|err| format!("take slot {s} for expert {e}: {err:?}"))?;
            let evicted = (old >= 0).then_some(old as usize);
            if let Some(o) = evicted {
                self.slot_of[o] = -1;
            }
            self.slots[s].expert = e as i32;
            jobs.push(FillJob {
                slot: s,
                expert: e,
                evicted,
            });
        }
        Ok(jobs)
    }

    /// A fill's copies have completed: the slot is ready and the expert is in the table.
    pub fn publish(&mut self, job: FillJob) -> Result<(), String> {
        let q = &mut self.slots[job.slot];
        if q.expert != job.expert as i32 {
            return Err(format!(
                "publish slot {}: it holds expert {}, not {}",
                job.slot, q.expert, job.expert
            ));
        }
        q.guard
            .mark_loaded()
            .and_then(|_| q.guard.publish())
            .map_err(|err| format!("publish slot {}: {err:?}", job.slot))?;
        self.slot_of[job.expert] = job.slot as i32;
        Ok(())
    }
}

/// Builds the exact device work plan written by `gaudium_moe_plan` (`mc::plan_build`).
/// Returns `(plan, dev_flags)` where `plan.len() == 1 + 5 * k * t` and `dev_flags.len() == k * t`.
pub fn plan_build(ids: &[i32], slots: &[i32], k: usize, t: usize) -> (Vec<i32>, Vec<i32>) {
    let kt = k * t;
    assert_eq!(ids.len(), kt);
    assert_eq!(slots.len(), kt);
    let mut dev = vec![0i32; kt];
    let mut on_card: Vec<(i32, usize)> = Vec::new();
    for i in 0..kt {
        if slots[i] >= 0 {
            dev[i] = 1;
            on_card.push((ids[i], i));
        }
    }
    on_card.sort_unstable();
    let mut plan = vec![0i32; 1 + 5 * kt];
    let rbase = 1 + 4 * kt;
    let mut u = 0usize;
    let mut rs = 0usize;
    let mut i = 0usize;
    while i < on_card.len() {
        let exp = on_card[i].0;
        let mut j = i;
        while j < on_card.len() && on_card[j].0 == exp {
            j += 1;
        }
        let b = 1 + 4 * u;
        plan[b] = slots[on_card[i].1];
        plan[b + 1] = (j - i) as i32;
        plan[b + 2] = rs as i32;
        plan[b + 3] = exp;
        assert!(
            k > 0 && k <= 16,
            "moe assign slot stride assumes k in 1..=16, got {k}"
        );
        for &(_, assign) in &on_card[i..j] {
            plan[rbase + rs] = ((assign / k) * 16 + (assign % k)) as i32;
            rs += 1;
        }
        u += 1;
        i = j;
    }
    plan[0] = u as i32;
    (plan, dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SimpleRng(u64);
    impl SimpleRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    #[test]
    fn claim_takes_lru_and_spares_the_gate() {
        let mut b = LayerBook::new(16, 4);
        assert_eq!(&b.table()[..5], &[0, 1, 2, 3, -1]);
        b.touch(&[0, 1, 3], 5);
        b.touch(&[2], 1);
        // expert 9 is missing; slot 2 (expert 2) is the least recently used
        let jobs = b.claim(&[9, 0], true).unwrap();
        assert_eq!(
            jobs,
            vec![FillJob {
                slot: 2,
                expert: 9,
                evicted: Some(2)
            }]
        );
        assert_eq!(b.slot_of[2], -1);
        assert_eq!(b.resident(9), None); // filling, not yet in the table
        b.publish(jobs[0]).unwrap();
        assert_eq!(b.resident(9), Some(2));
        // the gate needs 0, 1, 3 and 10: 9 is the only one it does not need, whatever its age
        b.touch(&[9], 9);
        let jobs = b.claim(&[0, 1, 3, 10], true).unwrap();
        assert_eq!(jobs[0].evicted, Some(9));
        // nothing is taken while launches may read the slots
        let mut c = LayerBook::new(8, 2);
        assert!(c.claim(&[5], false).is_err());
        assert_eq!(c.table(), &[0, 1, -1, -1, -1, -1, -1, -1]);
    }

    #[test]
    fn claim_refuses_more_than_the_slots() {
        let mut b = LayerBook::new(8, 2);
        assert!(b.claim(&[4, 5, 6], true).is_err());
        // a claim that fits takes every missing expert once
        let mut c = LayerBook::new(8, 3);
        let jobs = c.claim(&[4, 4, 5], true).unwrap();
        assert_eq!(jobs.len(), 2);
    }

    #[test]
    fn random_gates_keep_the_table_consistent() {
        // Gates of random needs: after each serve every needed expert is resident in exactly
        // the slot the table names, and no slot holds two experts.
        let (ne, ns, k) = (64usize, 24usize, 8usize);
        let mut b = LayerBook::new(ne, ns);
        let mut rng = SimpleRng(0x9E37_79B9_7F4A_7C15);
        for tick in 1..3000u64 {
            let mut needed: Vec<usize> = (0..k)
                .map(|_| {
                    if rng.usize(10) < 8 {
                        rng.usize(20)
                    } else {
                        rng.usize(ne)
                    }
                })
                .collect();
            needed.sort_unstable();
            needed.dedup();
            let ids: Vec<i32> = needed.iter().map(|&e| e as i32).collect();
            b.touch(&ids, tick);
            for job in b.claim(&needed, true).unwrap() {
                b.publish(job).unwrap();
            }
            for &e in &needed {
                let s = b.resident(e).expect("needed expert resident after the serve");
                assert_eq!(b.slots[s].expert, e as i32);
            }
            let mut seen = vec![false; ns];
            for (e, &s) in b.slot_of.iter().enumerate() {
                if s >= 0 {
                    assert!(!seen[s as usize], "two experts in slot {s}");
                    seen[s as usize] = true;
                    assert_eq!(b.slots[s as usize].expert, e as i32);
                }
            }
        }
    }

    #[test]
    fn plan_build_matches_the_kernel_layout() {
        let ids = [1, 5, 7, 9, 1, 2, 7, 30, 5, 7, 8, 9];
        let slots = [11, -1, 3, 6, 11, -1, 3, -1, -1, 3, 0, 6];
        let (plan, dev) = plan_build(&ids, &slots, 4, 3);
        assert_eq!(plan[0], 4);
        assert_eq!(
            &plan[1..17],
            &[11, 2, 0, 1, 3, 3, 2, 7, 0, 1, 5, 8, 6, 2, 6, 9]
        );
        assert_eq!(&plan[1 + 48..1 + 48 + 8], &[0, 16, 2, 18, 33, 34, 3, 35]);
        for i in 0..12 {
            assert_eq!(dev[i], i32::from(slots[i] >= 0));
        }
    }
}

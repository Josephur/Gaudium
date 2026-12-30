//! The launch waterfall of the flight recorder: which launch is active, and which engine an entry is counted for.
//!
//! The launch waterfall of the flight recorder (`docs/flight-recorder.md`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwSm3State {
    FwSm3Idle,
    FwSm3Active(u64, u64, u64),
    FwSm3Resetting(u64, u64, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FwSm3Out {
    FwSm3Out(FwSm3State, bool, u64, u64, u64, bool),
}

#[inline]
pub fn fw_sm3_is_idle(st: FwSm3State) -> bool {
    match st {
        FwSm3State::FwSm3Idle => true,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => false,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => false,
    }
}

#[inline]
pub fn fw_sm3_is_resetting(st: FwSm3State) -> bool {
    match st {
        FwSm3State::FwSm3Idle => false,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => false,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => true,
    }
}

#[inline]
pub fn fw_sm3_is_active(st: FwSm3State) -> bool {
    match st {
        FwSm3State::FwSm3Idle => false,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => true,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => false,
    }
}

#[inline]
pub fn fw_state_mme(st: FwSm3State) -> u64 {
    match st {
        FwSm3State::FwSm3Idle => 0_u64,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => max_mme,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => peak_mme,
    }
}

#[inline]
pub fn fw_state_tpc(st: FwSm3State) -> u64 {
    match st {
        FwSm3State::FwSm3Idle => 0_u64,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => max_tpc,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => peak_tpc,
    }
}

#[inline]
pub fn fw_state_edma(st: FwSm3State) -> u64 {
    match st {
        FwSm3State::FwSm3Idle => 0_u64,
        FwSm3State::FwSm3Active(max_mme, max_tpc, max_edma) => max_edma,
        FwSm3State::FwSm3Resetting(peak_mme, peak_tpc, peak_edma) => peak_edma,
    }
}

#[inline]
pub fn fw_out_next(out: FwSm3Out) -> FwSm3State {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => next,
    }
}

#[inline]
pub fn fw_out_commit(out: FwSm3Out) -> bool {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => commit,
    }
}

#[inline]
pub fn fw_out_mme(out: FwSm3Out) -> u64 {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => peak_mme,
    }
}

#[inline]
pub fn fw_out_tpc(out: FwSm3Out) -> u64 {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => peak_tpc,
    }
}

#[inline]
pub fn fw_out_edma(out: FwSm3Out) -> u64 {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => peak_edma,
    }
}

#[inline]
pub fn fw_out_race(out: FwSm3Out) -> bool {
    match out {
        FwSm3Out::FwSm3Out(next, commit, peak_mme, peak_tpc, peak_edma, race) => race,
    }
}

#[inline]
pub fn fw_all_zero(mme: u64, tpc: u64, edma: u64) -> bool {
    ((((mme) == (0_u64))) && (((((tpc) == (0_u64))) && (((edma) == (0_u64))))))
}

#[inline]
pub fn fw_sm3_idle_pick(zero: bool, mme: u64, tpc: u64, edma: u64) -> FwSm3Out {
    match zero {
        true => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Idle, false, 0_u64, 0_u64, 0_u64, false),
        false => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Active(mme, tpc, edma), false, mme, tpc, edma, false),
    }
}

#[inline]
pub fn fw_sm3_active_drop(all_z: bool, pm: u64, pt: u64, pe: u64) -> FwSm3Out {
    match all_z {
        true => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Idle, true, pm, pt, pe, false),
        false => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Resetting(pm, pt, pe), false, pm, pt, pe, true),
    }
}

#[inline]
pub fn fw_sm3_active_step(dropped: bool, pm: u64, pt: u64, pe: u64, mme: u64, tpc: u64, edma: u64) -> FwSm3Out {
    match dropped {
        true => fw_sm3_active_drop(fw_all_zero(mme, tpc, edma), pm, pt, pe),
        false => {
        let nm = (pm).max(mme);
        {
        let nt = (pt).max(tpc);
        {
        let ne = (pe).max(edma);
        FwSm3Out::FwSm3Out(FwSm3State::FwSm3Active(nm, nt, ne), false, nm, nt, ne, false)
    }
    }
    },
    }
}

#[inline]
pub fn fw_sm3_reset_step(all_z: bool, pm: u64, pt: u64, pe: u64) -> FwSm3Out {
    match all_z {
        true => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Idle, true, pm, pt, pe, true),
        false => FwSm3Out::FwSm3Out(FwSm3State::FwSm3Resetting(pm, pt, pe), false, pm, pt, pe, true),
    }
}

#[inline]
pub fn fw_sm3_step_active(pm: u64, pt: u64, pe: u64, mme: u64, tpc: u64, edma: u64) -> FwSm3Out {
    {
        let dropped = ((((mme) < (pm))) || (((((tpc) < (pt))) || (((edma) < (pe))))));
        fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma)
    }
}

#[inline]
pub fn fw_sm3_step_reset(pm: u64, pt: u64, pe: u64, mme: u64, tpc: u64, edma: u64) -> FwSm3Out {
    fw_sm3_reset_step(fw_all_zero(mme, tpc, edma), pm, pt, pe)
}

/// Steps the SM3 per-signal-set tracker on one sample `(mme, tpc, edma)`.
#[inline]
pub fn fw_sm3_step(st: FwSm3State, mme: u64, tpc: u64, edma: u64) -> FwSm3Out {
    match st {
        FwSm3State::FwSm3Idle => fw_sm3_idle_pick(fw_all_zero(mme, tpc, edma), mme, tpc, edma),
        FwSm3State::FwSm3Active(pm, pt, pe) => fw_sm3_step_active(pm, pt, pe, mme, tpc, edma),
        FwSm3State::FwSm3Resetting(pm, pt, pe) => fw_sm3_step_reset(pm, pt, pe, mme, tpc, edma),
    }
}

/// Pending readable frames bounded by the ring capacity.
#[inline]
pub fn fw_wf_pending(write_seq: u64, read_seq: u64, cap: u64) -> u64 {
    ((write_seq).saturating_sub(read_seq)).min(cap)
}

/// First sequence number still retained when `write_seq >= read_seq` (exclusive start of unread window).
#[inline]
pub fn fw_wf_oldest(write_seq: u64, read_seq: u64, cap: u64) -> u64 {
    (write_seq).saturating_sub(fw_wf_pending(write_seq, read_seq, cap))
}

#[inline]
pub fn fw_wf_drain_pick(behind: bool, write_seq: u64, read_seq: u64, cap: u64, taken: u64) -> u64 {
    match behind {
        true => read_seq,
        false => {
        let oldest = fw_wf_oldest(write_seq, read_seq, cap);
        ((oldest).checked_add(taken).expect("a number past 64 bits")).min(write_seq)
    },
    }
}

/// Advances the waterfall reader cursor after draining up to `taken` pending frames.
#[inline]
pub fn fw_wf_drain_next(write_seq: u64, read_seq: u64, cap: u64, taken: u64) -> u64 {
    fw_wf_drain_pick(((write_seq) <= (read_seq)), write_seq, read_seq, cap, taken)
}

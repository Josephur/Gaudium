//! The slot cache of routed experts: which layers give up slots and where a pass finds an expert.
//!
//! The routed-expert slot cache of a mixture-of-experts model (`engine::moe_slots`): how many of a layer's
//! experts the card holds when the operator caps the HBM of the routed expert tensors, which layers give up
//! slots, and where the prefill finds an expert that is in no slot.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsPlan {
    MsAll,
    MsSpill(u64, u64),
    MsRefused,
}

/// Spilled layers, slots of a spilled layer, and experts the prefill's staging tensors hold (what a spilled
/// layer keeps in no slot), of a plan with `ne` experts per layer.
#[inline]
pub fn ms_spill_layers(p: MsPlan) -> u64 {
    match p {
        MsPlan::MsAll => 0_u64,
        MsPlan::MsSpill(ls, s) => ls,
        MsPlan::MsRefused => 0_u64,
    }
}

#[inline]
pub fn ms_spill_slots(p: MsPlan, ne: u64) -> u64 {
    match p {
        MsPlan::MsAll => ne,
        MsPlan::MsSpill(ls, s) => s,
        MsPlan::MsRefused => ne,
    }
}

#[inline]
pub fn ms_stage_count(p: MsPlan, ne: u64) -> u64 {
    match p {
        MsPlan::MsAll => 0_u64,
        MsPlan::MsSpill(ls, s) => (ne).saturating_sub(s),
        MsPlan::MsRefused => 0_u64,
    }
}

/// Bytes of a layout of the routed experts on the card: `n - ls` layers of all `ne` experts, `ls` layers of
/// `s` slots, and the staging tensors of `x` experts, every expert `eb` bytes.
#[inline]
pub fn ms_layout_bytes(n: u64, ne: u64, eb: u64, ls: u64, s: u64, x: u64) -> Option<u64> {
    Some((((((n).saturating_sub(ls)).checked_mul(ne)?).checked_mul(eb)?).checked_add(((ls).checked_mul(s)?).checked_mul(eb)?)?).checked_add((x).checked_mul(eb)?)?)
}

/// Bytes of the routed expert tensors a plan puts on the card, staging included. A refused plan places
/// nothing.
#[inline]
pub fn ms_device_bytes(n: u64, ne: u64, eb: u64, p: MsPlan) -> Option<u64> {
    Some(match p {
        MsPlan::MsAll => ((n).checked_mul(ne)?).checked_mul(eb)?,
        MsPlan::MsSpill(ls, s) => ms_layout_bytes(n, ne, eb, ls, s, (ne).saturating_sub(s))?,
        MsPlan::MsRefused => 0_u64,
    })
}

/// Bytes of host memory the plan keeps experts in: every expert of every spilled layer.
#[inline]
pub fn ms_host_bytes(ne: u64, eb: u64, p: MsPlan) -> Option<u64> {
    Some(match p {
        MsPlan::MsAll => 0_u64,
        MsPlan::MsSpill(ls, s) => (ls).checked_mul((ne).checked_mul(eb)?)?,
        MsPlan::MsRefused => 0_u64,
    })
}

/// Slots of trunk layer `l` of `n`: the spilled layers are the last ones.
#[inline]
pub fn ms_pick_slots(spilled: bool, s: u64, ne: u64) -> u64 {
    match spilled {
        true => s,
        false => ne,
    }
}

#[inline]
pub fn ms_layer_slots(p: MsPlan, l: u64, n: u64, ne: u64) -> u64 {
    match p {
        MsPlan::MsAll => ne,
        MsPlan::MsSpill(ls, s) => ms_pick_slots((((n).saturating_sub(ls)) <= (l)), s, ne),
        MsPlan::MsRefused => ne,
    }
}

/// Most distinct experts one gate of a step can need: `k` experts per row, `rows` rows.
#[inline]
pub fn ms_need(k: u64, rows: u64) -> Option<u64> {
    Some((k).checked_mul(rows)?)
}

/// Expert ids a gate block holds after its flag vector: the need in whole 64-lane vectors.
#[inline]
pub fn ms_gate_ids(need: u64) -> Option<u64> {
    Some(({ let __a = (need).checked_add(63_u64)?; let __b = 64_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(64_u64)?)
}

/// A gated pass of `t` rows is admitted when the plan was made for passes of at least that many rows.
#[inline]
pub fn ms_pass_ok(t: u64, rows: u64) -> bool {
    ((t) <= (rows))
}

/// Byte offset of part `j` of `each` bytes in a buffer of parts laid end to end (a slot or a staged expert of a
/// stacked tensor, a layer's experts in the host store, an expert in its layer), and whether part `j` is one of
/// the buffer's `x` parts.
#[inline]
pub fn ms_part_off(j: u64, each: u64) -> Option<u64> {
    Some((j).checked_mul(each)?)
}

#[inline]
pub fn ms_part_room(j: u64, x: u64) -> bool {
    ((j) < (x))
}

/// The checks a plan must pass: it fits the HBM cap, a spilled layer holds what one gate can need (else a step
/// could wait for a slot that never comes) and no more slots than experts, and no more spilled layers than
/// layers. The host memory needs no check: the candidate spills only as many layers as it holds whole.
#[inline]
pub fn ms_shape_ok(n: u64, ne: u64, need: u64, p: MsPlan) -> bool {
    match p {
        MsPlan::MsAll => true,
        MsPlan::MsSpill(ls, s) => (((((((need).min(ne)) <= (s))) && (((s) <= (ne))))) && (((ls) <= (n)))),
        MsPlan::MsRefused => true,
    }
}

#[inline]
fn ms_shape_ok_or_none(n: u64, ne: u64, need: u64, p: MsPlan) -> Option<bool> {
    Some(match p {
        MsPlan::MsAll => true,
        MsPlan::MsSpill(ls, s) => (((((((need).min(ne)) <= (s))) && (((s) <= (ne))))) && (((ls) <= (n)))),
        MsPlan::MsRefused => true,
    })
}

#[inline]
pub fn ms_ok(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64, p: MsPlan) -> Option<bool> {
    Some(((((ms_device_bytes(n, ne, eb, p)?) <= (budget))) && (ms_shape_ok_or_none(n, ne, need, p)?)))
}

#[inline]
pub fn ms_keep(p: MsPlan, ok: bool) -> MsPlan {
    match ok {
        true => p,
        false => MsPlan::MsRefused,
    }
}

#[inline]
fn ms_keep_or_none(p: MsPlan, ok: bool) -> Option<MsPlan> {
    Some(match ok {
        true => p,
        false => MsPlan::MsRefused,
    })
}

/// The even spill over the `ls` layers the host can hold whole: every spilled layer gives up the same number
/// of slots, the deficit rounded up. A slot given up saves its expert in every spilled layer but one: the
/// staging tensors hold one layer's missing experts (so one spilled layer saves nothing).
#[inline]
pub fn ms_spread(n: u64, ne: u64, eb: u64, budget: u64, ls: u64) -> Option<MsPlan> {
    Some({
        let per = ((ls).saturating_sub(1_u64)).checked_mul(eb)?;
        {
        let deficit = (((n).checked_mul(ne)?).checked_mul(eb)?).saturating_sub(budget);
        MsPlan::MsSpill(ls, (ne).saturating_sub({ let __a = (deficit).checked_add((per).saturating_sub(1_u64))?; let __b = per; if __b == 0_u64 { 0_u64 } else { __a / __b } }))
    }
    })
}

#[inline]
pub fn ms_cand_go(n: u64, ne: u64, eb: u64, budget: u64, host: u64, fits: bool) -> Option<MsPlan> {
    Some(match fits {
        true => MsPlan::MsAll,
        false => ms_spread(n, ne, eb, budget, (n).min({ let __a = host; let __b = (ne).checked_mul(eb)?; if __b == 0_u64 { 0_u64 } else { __a / __b } }))?,
    })
}

#[inline]
pub fn ms_candidate(n: u64, ne: u64, eb: u64, budget: u64, host: u64) -> Option<MsPlan> {
    Some(ms_cand_go(n, ne, eb, budget, host, ((((n).checked_mul(ne)?).checked_mul(eb)?) <= (budget)))?)
}

/// The plan for `n` trunk layers of `ne` experts of `eb` bytes under an HBM cap of `budget` bytes, with
/// `host` bytes of host memory for the spilled experts and `need` experts that one gate may need at once.
#[inline]
pub fn ms_plan(n: u64, ne: u64, eb: u64, budget: u64, host: u64, need: u64) -> Option<MsPlan> {
    Some(ms_keep_or_none(ms_candidate(n, ne, eb, budget, host)?, ms_ok(n, ne, eb, budget, host, need, ms_candidate(n, ne, eb, budget, host)?)?)?)
}

/// Index the prefill's expert-select node reads the `j`-th staged expert of a spilled layer at: the staged
/// experts follow the layer's `s` slots.
#[inline]
pub fn ms_stage_sid(s: u64, j: u64) -> Option<u64> {
    Some((s).checked_add(j)?)
}

/// An expert's entry of a spilled layer's prefill table: the slot it is in, the index past the `s` slots it is
/// staged at, or nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsEntry {
    MsInSlot(u64),
    MsStaged(u64),
    MsAbsent,
}

#[inline]
pub fn ms_out(sid: u64, needed: bool) -> MsEntry {
    match needed {
        true => MsEntry::MsStaged(sid),
        false => MsEntry::MsAbsent,
    }
}

#[inline]
fn ms_out_or_none(sid: u64, needed: bool) -> Option<MsEntry> {
    Some(match needed {
        true => MsEntry::MsStaged(sid),
        false => MsEntry::MsAbsent,
    })
}

/// The entry of an expert that is in slot `slot` (`held`) or in none, for a prefill whose rows route to it
/// (`needed`) or not; `j` experts are staged before it.
#[inline]
pub fn ms_place(held: bool, slot: u64, needed: bool, s: u64, j: u64) -> Option<MsEntry> {
    Some(match held {
        true => MsEntry::MsInSlot(slot),
        false => ms_out_or_none(ms_stage_sid(s, j)?, needed)?,
    })
}

/// Index the expert-select node reads the entry's expert at, and whether there is one.
#[inline]
pub fn ms_entry_index(e: MsEntry) -> u64 {
    match e {
        MsEntry::MsInSlot(slot) => slot,
        MsEntry::MsStaged(sid) => sid,
        MsEntry::MsAbsent => 0_u64,
    }
}

#[inline]
pub fn ms_entry_absent(e: MsEntry) -> bool {
    match e {
        MsEntry::MsInSlot(_) => false,
        MsEntry::MsStaged(_) => false,
        MsEntry::MsAbsent => true,
    }
}

/// Whether the entry is one `SlotRt::stage_table` copies from the host store before the prefill's pass.
#[inline]
pub fn ms_entry_staged(e: MsEntry) -> bool {
    match e {
        MsEntry::MsInSlot(_) => false,
        MsEntry::MsStaged(_) => true,
        MsEntry::MsAbsent => false,
    }
}

#[inline]
pub fn ms_is_all(p: MsPlan) -> bool {
    match p {
        MsPlan::MsAll => true,
        MsPlan::MsSpill(ls, s) => false,
        MsPlan::MsRefused => false,
    }
}

#[inline]
pub fn ms_is_refused(p: MsPlan) -> bool {
    match p {
        MsPlan::MsAll => false,
        MsPlan::MsSpill(ls, s) => false,
        MsPlan::MsRefused => true,
    }
}

/// The load's own totals of a plan's layout (`SlotPlan::new`): `sum` slots over every layer and `short` layers
/// with fewer slots than experts. The load goes on only when they are within what the plan counts, whichever
/// layers spill.
#[inline]
pub fn ms_alloc_ok(sum: u64, short: u64, p: MsPlan, n: u64, ne: u64) -> bool {
    match p {
        MsPlan::MsAll => ((((sum) <= ((((n).saturating_sub(0_u64)).checked_mul(ne).expect("a number past 64 bits")).checked_add((0_u64).checked_mul(ne).expect("a number past 64 bits")).expect("a number past 64 bits")))) && (((short) <= (0_u64)))),
        MsPlan::MsSpill(ls, s) => ((((sum) <= ((((n).saturating_sub(ls)).checked_mul(ne).expect("a number past 64 bits")).checked_add((ls).checked_mul(s).expect("a number past 64 bits")).expect("a number past 64 bits")))) && (((short) <= (ls)))),
        MsPlan::MsRefused => false,
    }
}

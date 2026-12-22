//! Grouped multi-row routed experts for Qwen4 BF16 verification on
//! Direct-SCAL. Offline contract only: the T-row route publisher has no
//! built or pinned object yet, so no device path can reach this module.
//!
//! One layer with T rows and eight routes per row:
//!   publisher  rid {8, T} -> pos {8, T}, count {8T}, 2 x 8T route words
//!   gather     x {H, T}, pos -> xg {H, 8T * T}
//!   W12 train  rows = T, slots = 8T, one firmware word per slot
//!   SwiGLU     one point per slot, rows below count[slot]
//!   W3 train   the same words again
//!   combine    yb {H, 8T * T}, pos, w {8, T}, add {H, T} -> out {H, T}
//! Slot s holds one expert and owns positions s * T .. s * T + count[s].
//! Nothing returns to the host between the publisher and the combine.
use super::{abi::grid, combine, experts, point, Program, EXPERTS};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{dag::CompactTrain, PacketError},
    tpc::{IndexSpace, KernelSpec, Tensor, U32Slice},
};
use g2cf_mme_desc::Input;
#[cfg(test)]
use g2cf_proto::mme_indirect::{G2cfMmeCompactRun, G2cfMmeCompactSlot};

const TOP: u32 = EXPERTS as u32;
const BANK: u32 = 256;
const H: u32 = 2048;
const EF: u32 = 512;
/// Each publisher writes at most 64 words. Eight rows use a separate
/// point per projection.
pub(super) const MAX_ROWS: u32 = 8;
/// One row of an expert outside every bank. The firmware latches its table
/// fault and completes the slot as a null descriptor.
#[cfg(test)]
pub(super) const REFUSED: u32 = 0x0001_ffff;
pub(super) const PLAN8: &str = "direct_rows_plan8_gaudi2.o";
pub(super) const PLAN: &str = "direct_rows_plan_gaudi2.o";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rows(u32);

impl Rows {
    // TODO(rusty-bends-overhaul): At most two disjoint 64-word slices cover each layer.
    pub(super) fn new(rows: u32) -> Result<Self, String> {
        if !matches!(rows, 1..=4 | MAX_ROWS) {
            return Err(format!(
                "grouped Direct-SCAL experts take 1..=4 or {MAX_ROWS} rows, not {rows}: \
                 one publisher point writes at most 64 route words"
            ));
        }
        Ok(Self(rows))
    }

    pub(super) const fn get(self) -> u32 {
        self.0
    }

    pub(super) const fn slots(self) -> u32 {
        TOP * self.0
    }

    pub(super) const fn positions(self) -> u32 {
        self.slots() * self.0
    }

    /// W12 words, then the same W3 words.
    pub(super) const fn words(self) -> u32 {
        2 * self.slots()
    }

    pub(super) const fn route_bytes(self) -> u64 {
        4 * self.words() as u64
    }

    pub(super) const fn slice(self) -> U32Slice {
        U32Slice {
            output: 2,
            offset_scalar: 0,
            words: if self.0 == 8 { 64 } else { self.words() },
        }
    }

    /// The xg, GU, ACT and yb rows of every position of one layer.
    #[cfg(test)]
    pub(super) const fn scratch_bytes(self) -> u64 {
        self.positions() as u64 * 2 * (H + 2 * EF + EF + H) as u64
    }

    /// Route words of one body. Every stock WD keeps its zero word.
    pub(super) const fn body_words(self, stock: u32, layers: u32) -> u32 {
        stock + layers * self.words()
    }

    fn row_space(self) -> IndexSpace {
        grid([self.0, 1], 1)
    }

    // One point per slot. A box of two keeps 32 slots within 24 workers.
    fn slot_space(self) -> IndexSpace {
        grid([self.slots(), 1], self.slots().div_ceil(16))
    }
}

/// Reference for the publisher point. Assignments are taken row by row and
/// route by route. An assignment joins the open slot of its expert, or
/// opens the next slot when that expert has none or its slot is full.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) struct Plan {
    rows: Rows,
    /// {8, T}: the position of route k of row t is `pos[k + 8 * t]`.
    pub pos: Vec<i32>,
    /// {8T}: live rows of each slot.
    pub count: Vec<i32>,
    /// `rows << 16 | expert` per used slot and zero per unused slot.
    pub words: Vec<u32>,
}

/// Measured per layer from the published words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) struct Traffic {
    pub descriptors: u32,
    pub active: u32,
    pub null: u32,
    pub weight_bytes: u64,
    pub activation_bytes: u64,
}

#[cfg(test)]
impl Plan {
    // TODO(rusty-bends-overhaul): A row with an ID outside 0..256 publishes
    // no position, no count and one refused word in each projection.
    pub(super) fn new(rows: Rows, ids: &[i32]) -> Result<Self, String> {
        let (t, slots) = (rows.get() as usize, rows.slots() as usize);
        if ids.len() != slots {
            return Err(format!("{} route IDs for {t} rows", ids.len()));
        }
        let mut plan = Self {
            rows,
            pos: vec![-1; slots],
            count: vec![0; slots],
            words: vec![0; 2 * slots],
        };
        if ids.iter().any(|id| !(0..BANK as i32).contains(id)) {
            plan.words[0] = REFUSED;
            plan.words[slots] = REFUSED;
            return Ok(plan);
        }
        let mut open = [usize::MAX; BANK as usize];
        let mut used = 0;
        for (i, &id) in ids.iter().enumerate() {
            let mut slot = open[id as usize];
            if slot == usize::MAX || plan.count[slot] as usize == t {
                slot = used;
                used += 1;
                open[id as usize] = slot;
            }
            plan.pos[i] = (slot * t) as i32 + plan.count[slot];
            plan.count[slot] += 1;
            plan.words[slot] = (plan.count[slot] as u32) << 16 | id as u32;
        }
        let (first, second) = plan.words.split_at_mut(slots);
        second.copy_from_slice(first);
        Ok(plan)
    }

    // TODO(rusty-bends-overhaul): Each assignment owns exactly one position
    // and each position has at most one owner. Slots fill from row zero in
    // assignment order, hold one expert and form a prefix. Both projections
    // see the same words and every unused word is zero.
    pub(super) fn check(&self, ids: &[i32]) -> Result<(), String> {
        let (t, slots) = (self.rows.get() as usize, self.rows.slots() as usize);
        if [ids.len(), self.pos.len(), self.count.len()] != [slots; 3]
            || self.words.len() != 2 * slots
        {
            return Err("invalid plan extents".into());
        }
        if self.words[..slots] != self.words[slots..] {
            return Err("the two projections disagree".into());
        }
        let mut owned = vec![false; slots * t];
        let mut filled = vec![0; slots];
        for (i, (&id, &pos)) in ids.iter().zip(&self.pos).enumerate() {
            let p = usize::try_from(pos)
                .ok()
                .filter(|&p| p < owned.len())
                .ok_or_else(|| format!("assignment {i} has no position"))?;
            let (slot, row) = (p / t, (p % t) as i32);
            if owned[p]
                || row != filled[slot]
                || row >= self.count[slot]
                || self.words[slot] != (self.count[slot] as u32) << 16 | id as u32
            {
                return Err(format!("assignment {i} does not own position {p}"));
            }
            owned[p] = true;
            filled[slot] += 1;
        }
        let used = filled.iter().take_while(|&&n| n > 0).count();
        if filled != self.count
            || filled[used..].iter().any(|&n| n != 0)
            || self.words[used..slots].iter().any(|&w| w != 0)
        {
            return Err("unused slots are not a null suffix".into());
        }
        Ok(())
    }

    pub(super) fn traffic(&self) -> Traffic {
        let slots = self.rows.slots();
        let used = self.words[..slots as usize]
            .iter()
            .filter(|&&w| w != 0 && w != REFUSED)
            .count() as u32;
        Traffic {
            descriptors: 2 * slots,
            active: 2 * used,
            null: 2 * (slots - used),
            weight_bytes: u64::from(used) * 2 * u64::from(H * 2 * EF + EF * H),
            activation_bytes: u64::from(slots) * 2 * u64::from(H + 2 * EF + EF + H),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) enum Dispatch {
    Patch { expert: u16, rows: u16 },
    Null,
    Fault(u32),
}

/// The dynamic word rule of the Compact image, as the SDK states it.
#[cfg(test)]
pub(super) fn dispatch(run: &G2cfMmeCompactRun, word: u32) -> Dispatch {
    let slot = G2cfMmeCompactSlot {
        expert_id: word as u16,
        m_rows: (word >> 16) as u16,
    };
    match slot.validate(run) {
        Err(code) => Dispatch::Fault(code),
        Ok(()) if word == 0 => Dispatch::Null,
        Ok(()) => Dispatch::Patch {
            expert: slot.expert_id,
            rows: slot.m_rows,
        },
    }
}

// TODO(rusty-bends-overhaul): Patched and skipped words cover every routed
// WD once. A row has eight distinct experts, so each projection of a layer
// patches at least eight slots, and both projections patch the same count.
pub(super) fn counters(rows: Rows, layers: u32, patched: u64, skipped: u64) -> bool {
    let routed = u64::from(layers) * u64::from(rows.words());
    patched + skipped == routed
        && patched >= u64::from(layers) * u64::from(2 * TOP)
        && patched.is_multiple_of(2)
}

/// Exact counter bounds for a trimmed single-user T=64 section (`5` 64-slot lists/layer)
/// when only `1 <= active_rows <= 64` valid prompt rows are routed.
// TODO(rusty-bends-overhaul): Every routed WD is either patched or skipped, both W12 and W3
// patch identically, and per-layer active slots lie in `[max(8, active_rows), d + (8*active_rows - d)/8]`
// with `d = min(256, 8*active_rows)`.
#[cfg_attr(not(any(feature = "q4-direct-t64-trim", test)), allow(dead_code))]
pub(super) fn trimmed_t64_counters(
    section_layers: u32,
    active_rows: usize,
    patched: u64,
    skipped: u64,
) -> bool {
    if section_layers == 0 || !(1..=64).contains(&active_rows) {
        return false;
    }
    let layers = u64::from(section_layers);
    let routed = layers * 5 * 128;
    let assigns = u64::from(TOP) * active_rows as u64;
    let min_slots = (active_rows as u64).max(u64::from(TOP));
    let max_distinct = assigns.min(u64::from(BANK));
    let max_slots = max_distinct + (assigns - max_distinct) / 8;
    patched + skipped == routed
        && patched.is_multiple_of(2)
        && patched >= layers * 2 * min_slots
        && patched <= layers * 2 * max_slots
}

pub(super) fn dense(tensor: &Tensor, dims: &[u32], bytes: u64) -> Result<(), PacketError> {
    if !tensor.buffer.address().is_multiple_of(CACHE_LINE)
        || *tensor != Tensor::dense(tensor.buffer, dims)?
        || tensor.buffer.bytes() != bytes * dims.iter().copied().map(u64::from).product::<u64>()
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn row_space(space: &IndexSpace) -> Result<Rows, PacketError> {
    let rows = Rows::new(space.grid[0]).map_err(|_| PacketError::Job)?;
    if *space != rows.row_space() {
        return Err(PacketError::Job);
    }
    Ok(rows)
}

// TODO(rusty-bends-overhaul): One point stores exactly its slice behind the
// read-only prefix of its aligned view, and complete pos and count tensors.
pub(super) fn validate_plan(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let ([rid, pos, words, count], [offset]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let rows = Rows::new(rid.size[1]).map_err(|_| PacketError::Job)?;
    if *offset >= 32 || *space != experts::ONE {
        return Err(PacketError::Job);
    }
    dense(rid, &[TOP, rows.get()], 4)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(words, &[offset + rows.slice().words], 4)?;
    dense(count, &[rows.slots()], 4)
}

fn validate_gather(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let rows = row_space(space)?;
    let ([x, pos, xg], [TOP]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    dense(x, &[H, rows.get()], 2)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(xg, &[H, rows.positions()], 2)
}

fn validate_swiglu(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let ([gu, count, act], []) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let rows = Rows::new(gu.size[1]).map_err(|_| PacketError::Job)?;
    if *space != rows.slot_space() {
        return Err(PacketError::Job);
    }
    dense(gu, &[2 * EF, rows.get(), rows.slots()], 2)?;
    dense(count, &[rows.slots()], 4)?;
    dense(act, &[EF, rows.get(), rows.slots()], 2)
}

fn validate_combine(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let rows = row_space(space)?;
    let ([yb, pos, w, add, out], [TOP]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    dense(yb, &[H, rows.positions()], 2)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(w, &[TOP, rows.get()], 4)?;
    dense(add, &[H, rows.get()], 2)?;
    dense(out, &[H, rows.get()], 2)
}

/// Gather, SwiGLU and combine keep their pinned one-row objects. Their
/// loops take every extent from the tensors and the index space.
pub(super) fn programs(rows: Rows) -> Result<[Program; 3], String> {
    type Validate = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>;
    fn with(spec: KernelSpec<'static>, validate: Validate) -> KernelSpec<'static> {
        KernelSpec { validate, ..spec }
    }
    let gather = point::contract("gaudium_moe_mgather").ok_or("missing gather contract")?;
    Ok([
        Program {
            spec: with(gather.spec, validate_gather),
            space: rows.row_space(),
            ..gather
        },
        Program {
            file: "moe_wave_swiglu_gaudi2.o",
            spec: with(experts::SWIGLU, validate_swiglu),
            scalars: &[],
            space: rows.slot_space(),
        },
        Program {
            file: combine::NAME,
            spec: with(combine::KERNEL, validate_combine),
            scalars: &[TOP],
            space: rows.row_space(),
        },
    ])
}

/// Caller-owned storage of one layer. No two layers of a program share
/// a scratch byte.
#[derive(Clone, Copy)]
pub(super) struct Layer {
    /// Router IDs and FP32 weights, {8, T}.
    pub rid: Span,
    pub rw: Span,
    /// Normalized input, shared-expert sum and output, {H, T}.
    pub x: Span,
    pub add: Span,
    pub out: Span,
    pub pos: Span,
    pub count: Span,
    pub xg: Span,
    pub gu: Span,
    pub act: Span,
    pub yb: Span,
    /// The 256-matrix BF16 banks.
    pub w12: Span,
    pub w3: Span,
}

pub(super) enum Step {
    /// The publisher's views and its word coordinate.
    Publish(Vec<Tensor>, u32),
    Tpc(Program, Vec<Tensor>),
    Compact(CompactTrain),
}

// TODO(rusty-bends-overhaul): Both trains read adjacent halves of the one
// published interval in slot order, and that interval starts at the
// firmware cursor of the first W12 descriptor.
#[cfg(test)]
pub(super) fn lower(
    rows: Rows,
    l: &Layer,
    storage: Span,
    cursor: u64,
) -> Result<Vec<Step>, PacketError> {
    lower_with_mirror(rows, l, storage, cursor, None)
}

// TODO(rusty-bends-overhaul): the two publishers have identical inputs, disjoint
// writes and the exact physical starts of the two Compact trains.
pub(super) fn lower_with_mirror(
    rows: Rows,
    l: &Layer,
    storage: Span,
    cursor: u64,
    mirror: Option<Span>,
) -> Result<Vec<Step>, PacketError> {
    if (rows.get() == 8) != mirror.is_some() {
        return Err(PacketError::Job);
    }
    let (t, slots, half) = (rows.get(), rows.slots(), rows.route_bytes() / 2);
    let address = |_| PacketError::Address;
    let routes = storage
        .subspan(cursor, rows.route_bytes())
        .map_err(address)?;
    let first = if t == 8 {
        routes.subspan(0, half).map_err(address)?
    } else {
        routes
    };
    let (words, offset) = rows.slice().descriptor(storage, first)?;
    let view = |span, dims: &[u32]| Tensor::dense(span, dims);
    let (routed, hidden, all) = ([TOP, t], [H, t], [H, rows.positions()]);
    let plan = vec![
        view(l.rid, &routed)?,
        view(l.pos, &routed)?,
        words,
        view(l.count, &[slots])?,
    ];
    validate_plan(&plan, &[offset], &experts::ONE)?;
    let train = |k: u32, n: u32, a, b, c, at| {
        CompactTrain::new(
            k,
            n,
            t,
            slots,
            &[(slots, Input::Bf16)],
            a,
            b,
            BANK,
            2 * k * n,
            c,
            routes.subspan(at, half).map_err(address)?,
        )
    };
    let [gather, swiglu, reduce] = programs(rows).map_err(|_| PacketError::Job)?;
    let tpc = |p: Program, args: Vec<Tensor>| {
        (p.spec.validate)(&args, p.scalars, &p.space)?;
        Ok::<_, PacketError>(Step::Tpc(p, args))
    };
    let mut steps = vec![Step::Publish(plan, offset)];
    if let Some(m) = mirror {
        if m.bytes() != 2 * half
            || !m.address().is_multiple_of(CACHE_LINE)
            || [
                l.rid, l.rw, l.x, l.add, l.out, l.pos, l.count, l.xg, l.gu, l.act, l.yb, l.w12,
                l.w3, storage,
            ]
            .iter()
            .any(|x| x.overlaps(m))
        {
            return Err(PacketError::Address);
        }
        let (w2, off2) = rows
            .slice()
            .descriptor(storage, routes.subspan(half, half).map_err(address)?)?;
        let p2 = vec![
            view(l.rid, &routed)?,
            view(m.subspan(0, half).map_err(address)?, &routed)?,
            w2,
            view(m.subspan(half, half).map_err(address)?, &[slots])?,
        ];
        validate_plan(&p2, &[off2], &experts::ONE)?;
        steps.push(Step::Publish(p2, off2));
    }
    steps.extend([
        tpc(
            gather,
            vec![
                view(l.x, &hidden)?,
                view(l.pos, &routed)?,
                view(l.xg, &all)?,
            ],
        )?,
        Step::Compact(train(H, 2 * EF, l.xg, l.w12, l.gu, 0)?),
        tpc(
            swiglu,
            vec![
                view(l.gu, &[2 * EF, t, slots])?,
                view(l.count, &[slots])?,
                view(l.act, &[EF, t, slots])?,
            ],
        )?,
        Step::Compact(train(EF, H, l.act, l.w3, l.yb, half)?),
        tpc(
            reduce,
            vec![
                view(l.yb, &all)?,
                view(l.pos, &routed)?,
                view(l.rw, &routed)?,
                view(l.add, &hidden)?,
                view(l.out, &hidden)?,
            ],
        )?,
    ]);
    Ok(steps)
}

#[cfg(test)]
mod tests;

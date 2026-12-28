//! The expert pass of a step of up to eight rows: one list, whose slots are
//! as high as the step has rows.
//!
//! One layer with T rows and eight routes per row:
//!   publisher  rid {8, T} -> pos {8, T}, count {8T}, 2 x 8T route words (above four rows
//!              those of one train, and a copy of them for the other)
//!   gather     x {H, T}, pos -> xg {H, 8T * T}      (one row: in the publisher)
//!   W12 train  rows = T, slots = 8T, one firmware word per slot
//!   SwiGLU     one point per slot, rows below count[slot]
//!   W3 train   the same words again
//!   combine    yb {H, 8T * T}, pos, w {8, T}, add {H, T} -> out {H, T}
//! Slot s holds one expert and owns positions s * T .. s * T + count[s].
//! Nothing returns to the host between the publisher and the combine.
use crate::engine::direct_abi::{dense, grid, pin, split, Build, Pinned as Program, CORES, ONE};
use super::{Part, Pass};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{dag::CompactTrain, PacketError},
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32, U32},
        IndexSpace, KernelSpec,
        Operand::{Input as In, Output as Out},
        Tensor, U32Slice,
    },
};
use g2cf_mme_desc::Input;
#[cfg(test)]
use g2cf_proto::mme_indirect::{G2cfMmeCompactRun, G2cfMmeCompactSlot};

const TOP: u32 = 8;
const BANK: u32 = 256;
const H: u32 = 2048;
const EF: u32 = 512;
/// Each publisher writes at most 64 words. More than four rows use a separate
/// launch per projection, of which the second copies the words of the first ([`COPY`]).
pub(super) const MAX_ROWS: u32 = 8;
/// One row of an expert outside every bank. The firmware latches its table
/// fault and completes the slot as a null descriptor.
#[cfg(test)]
pub(super) const REFUSED: u32 = 0x0001_ffff;
pub(crate) const PLAN8: &str = "direct_rows_plan8_gaudi2.o";
pub(crate) const PLAN: &str = "direct_rows_plan_gaudi2.o";
/// [`PLAN`] for steps in which a row may take the routes of another ([`super::routes_from`]).
pub(crate) const PLAN_FROM: &str = "direct_rows_plan_from_gaudi2.o";
const PLAN_FROM_TEXT: &str = "915fb0dd61ca5585e839d83bad13d18a87110c1dd30c0040aa42863397b5cc1c4eace21530c95f38a749a8137bf18d03";
const PLAN8_TEXT: &str = "fbe68155421b77b82f00a3dc90b61373f27e10799197ec90ca7ee28e48be4de5500038970325c3b5069987385bd1364b";
const PLAN_TEXT: &str = "9ce231c463ee8232487a6d124accad94d0e96ade719bd40c1dc2e0b119f017c7d26a37ebf26b0fefd866788cdc12601d";
/// [`PLAN`] and [`PLAN_FROM`] that give the words once more, for the FP8 activation, and the same of eight rows (five to eight
/// where a row may take the routes of another).
pub(crate) const PLAN_LISTED: &str = "direct_rows_plan_listed_gaudi2.o";
pub(crate) const PLAN_LISTED_FROM: &str = "direct_rows_plan_listed_from_gaudi2.o";
pub(crate) const PLAN8_LISTED: &str = "direct_rows_plan8_listed_gaudi2.o";
pub(crate) const PLAN8_LISTED_FROM: &str = "direct_rows_plan8_listed_from_gaudi2.o";
const PLAN_LISTED_TEXT: &str = "18d5337f0d622a211b09193381fc8a4e72fd083d9ee9e7be36b673f439f06af5b45cab3f494387315f61dacd1c87d8a1";
const PLAN_LISTED_FROM_TEXT: &str = "7935b428b2c63490833c02dd6d601066b2b1a5e0b5e9b38102e0e9ddb05c8192aa41054f4f216b81100b71c62299cef1";
const PLAN8_LISTED_TEXT: &str = "45362a5e76d45a084eb97621b33ef1d69ecf47667a10a9cf64daf00bcb7c48da6812eae498e23ef92733d8dc78e8f0c7";
const PLAN8_LISTED_FROM_TEXT: &str = "9f942eddeb01bde5ac749cd7be47d29b9c961dd37a51b017b30db329431a2525efe3e0b16fad4af8d0edc814d5b581a7";
/// Publishes a list of 40 to 64 words.
pub(crate) const COPY: &str = "direct_rows_copy_list_gaudi2.o";
/// The publisher of one row, whose routes each have a slot to themselves, with the gather of its slots, for BF16 and FP8 banks.
pub(crate) const ONE_ROW: &str = "direct_rows_one_gaudi2.o";
pub(crate) const ONE_ROW_FP8: &str = "direct_rows_one_fp8_gaudi2.o";
const ONE_ROW_TEXT: &str = "92055be27ff2ccf677850938c343bf572e2d648650800d1a5bbbd3a71962fbc1600196cde0d1899a5d1af11f34252a1d";
const ONE_ROW_FP8_TEXT: &str = "3a7ece66832c7e45a91b91383ea8fefd6796393d405e3132c8b78ea8a023d5513899bef32b57b9b1e6d25614ed00dc9b";
/// [`COMBINE`] whose cores share the channels of a row.
pub(crate) const COMBINE_COLUMNS: &str = "direct_mcomb_columns_gaudi2.o";
const COMBINE_COLUMNS_TEXT: &str = "c2b844ec592335d6e149c351a2cca1355e301eef1a48a476c29b148ecf90f00e966deb9ffb9f87546aa63183f9609ef6";
// The objects of a one-row step, whose loops take every extent from their tensors and index space.
pub(crate) const GATHER: &str = "moe_mgather_gaudi2.o";
pub(crate) const GATHER_TEXT: &str = "a0c91a1998161fbc465e471ce3240810d99c0d8323c8d8cfcb5b336070c2b51f301bf49947bfe072c5cfccf04e76c6de";
pub(crate) const SWIGLU: &str = "moe_wave_swiglu_gaudi2.o";
pub(crate) const SWIGLU_TEXT: &str = "f490163041f267ea3cd9bb6826a28a72ca685c5a0f9c2d1a2a2cfff47f06a1a12ca0bbb0857efbd8c36b23b710ee0486";
pub(crate) const COMBINE: &str = "moe_mcomb_gaudi2.o";
pub(crate) const COMBINE_TEXT: &str = "82720268f6f68894b58c7081af2c11ebfbf282be413f8ab9408ed7e20bd8d9b593ee2b08b0f8c4612844058f306fd465";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rows(u32);

impl Rows {
    // TODO(rusty-bends-overhaul): At most two disjoint 64-word slices cover each layer.
    pub(crate) fn new(rows: u32) -> Result<Self, String> {
        if !matches!(rows, 1..=MAX_ROWS) {
            return Err(format!(
                "a small expert pass takes 1 to {MAX_ROWS} rows, not {rows}: \
                 one publisher point writes at most 64 route words"
            ));
        }
        Ok(Self(rows))
    }

    pub(crate) const fn get(self) -> u32 {
        self.0
    }

    pub(crate) const fn slots(self) -> u32 {
        TOP * self.0
    }

    pub(super) const fn positions(self) -> u32 {
        self.slots() * self.0
    }

    /// W12 words, then the same W3 words.
    pub(crate) const fn words(self) -> u32 {
        2 * self.slots()
    }

    pub(super) const fn route_bytes(self) -> u64 {
        4 * self.words() as u64
    }

    pub(super) const fn slice(self) -> U32Slice {
        U32Slice {
            output: 2,
            offset_scalar: 0,
            words: if self.twice() { self.slots() } else { self.words() },
        }
    }

    /// Whether the words of each projection have a launch of their own, as those of both are more
    /// than one point writes.
    pub(super) const fn twice(self) -> bool {
        self.words() > 64
    }

    /// The xg, GU, ACT and yb rows of every position of one layer.
    #[cfg(test)]
    pub(super) const fn scratch_bytes(self) -> u64 {
        self.positions() as u64 * 2 * (H + 2 * EF + EF + H) as u64
    }

    fn row_space(self) -> IndexSpace {
        grid([self.0, 1], 1)
    }

    // One point per slot. (Sixteen boxes do not divide the slots of five to seven rows, so those take
    // as many as there are cores for.)
    // TODO(rusty-bends-overhaul): every slot of every number of rows is in one of at most 24 boxes.
    fn slot_space(self) -> IndexSpace {
        let boxes = if matches!(self.0, 5..=7) { CORES } else { 16 };
        split([self.slots(), 1], [self.slots().div_ceil(boxes), 1])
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

fn row_space(space: &IndexSpace) -> Result<Rows, PacketError> {
    let rows = Rows::new(space.grid[0]).map_err(|_| PacketError::Job)?;
    if *space != rows.row_space() {
        return Err(PacketError::Job);
    }
    Ok(rows)
}

/// The rows of a publisher's route ids, which it takes as one dimension.
fn planned(rid: &Tensor) -> Result<Rows, PacketError> {
    if !rid.size[0].is_multiple_of(TOP) {
        return Err(PacketError::Job);
    }
    Rows::new(rid.size[0] / TOP).map_err(|_| PacketError::Job)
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
    let rows = planned(rid)?;
    if *offset >= 32 || *space != ONE {
        return Err(PacketError::Job);
    }
    dense(rid, &[rows.slots()], 4)?;
    dense(pos, &[rows.slots()], 4)?;
    dense(words, &[offset + rows.slice().words], 4)?;
    dense(count, &[rows.slots()], 4)
}

/// [`validate_plan`] with the list of the words behind its operands.
// TODO(rusty-bends-overhaul): the list has as many words as the publication and starts at its first one.
fn validate_plan_listed(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let Some((list, args)) = args.split_last() else {
        return Err(PacketError::Job);
    };
    validate_plan(args, scalars, space)?;
    dense(list, &[planned(&args[0])?.slice().words], 4)
}

/// `plan` with the step's token lines behind its operands.
fn with_lines(args: &[Tensor], scalars: &[u32], space: &IndexSpace, plan: Validate) -> Result<(), PacketError> {
    let Some((from, args)) = args.split_last() else {
        return Err(PacketError::Job);
    };
    plan(args, scalars, space)?;
    dense(from, &[super::ROW_LINE, planned(&args[0])?.get()], 4)
}
type Validate = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>;

/// The operands of the publisher of one row: those of [`validate_plan`], the row, a copy of it for every route and, for FP8
/// banks, the scale of each.
// TODO(rusty-bends-overhaul): the one row has exactly eight slots of its own, all written by the point that publishes them.
fn validate_one_row(args: &[Tensor], scalars: &[u32], space: &IndexSpace, fp8: bool) -> Result<(), PacketError> {
    let [plan @ .., x, xg, xs] = args else {
        return Err(PacketError::Job);
    };
    // (BF16 has no scales: its operands end with the copies)
    let (plan, x, xg, xs) = if fp8 { (plan, x, xg, Some(xs)) } else { (&args[..args.len() - 2], xg, xs, None) };
    validate_plan(plan, scalars, space)?;
    if planned(&plan[0])?.get() != 1 {
        return Err(PacketError::Job);
    }
    dense(x, &[H, 1], 2)?;
    dense(xg, &[H, TOP], if fp8 { 1 } else { 2 })?;
    xs.map_or(Ok(()), |xs| dense(xs, &[1, TOP], 4))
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
    combine_views(args, scalars, row_space(space)?)
}

fn combine_views(args: &[Tensor], scalars: &[u32], rows: Rows) -> Result<(), PacketError> {
    let ([yb, pos, w, add, out], [TOP]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    dense(yb, &[H, rows.positions()], 2)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(w, &[TOP, rows.get()], 4)?;
    dense(add, &[H, rows.get()], 2)?;
    dense(out, &[H, rows.get()], 2)
}

/// [`COMBINE`] over the channels and rows of a step of `rows`.
fn combine_columns(rows: Rows) -> Program {
    let [_, _, combine] = programs(rows);
    let validate = |args: &[Tensor], scalars: &[u32], space: &IndexSpace| {
        let rows = args.get(1).and_then(|pos| Rows::new(pos.size[1]).ok()).ok_or(PacketError::Job)?;
        if *space != rows.hidden_space() {
            return Err(PacketError::Job);
        }
        combine_views(args, scalars, rows)
    };
    let spec = KernelSpec { text_sha384: const { pin(COMBINE_COLUMNS_TEXT) }, validate, ..combine.spec };
    Program { file: COMBINE_COLUMNS, spec, space: rows.hidden_space(), ..combine }
}

/// The builds that steps of up to eight rows launch in place of the ordinary objects: all vectors of a row, and the words of all
/// its routes, asked for together.
pub(crate) const FEW_BUILDS: &[Build] = &[
    (SWIGLU, "moe_wave_swiglup_gaudi2.o", pin("3adf6eda1059154d670dd1b7d7c13bb1b154a3cb746bdd747a6b828ca90899af964ca720f554dc51f62634f8b59227fa")),
    (SWIGLU_FP8, SWIGLU_ROWS_FP8, pin("2bc29ed2bf57ac75c690a77da2b2d251ce17b54f326ea6ed4826ddf7817063a6deefebddf303c1cabcd4b0860f7be1a4")),
    (COMB_FP8, "moe_wave_combp_fp8_gaudi2.o", pin("59d674fe9f7f6a3a5d46bf00544d91b00e364c2ebc093bc90a11bd3d5af8f05d24836cd68d4869d37c45f43e076a1af1")),
];
/// [`SWIGLU_FP8`] for slots of few rows, a row at a time.
pub(crate) const SWIGLU_ROWS_FP8: &str = "direct_swiglu_rows_fp8_gaudi2.o";

/// Whether `file` is a program that writes the slot words of a pass of up to eight rows.
pub(crate) fn publishes(file: &str) -> bool {
    (1..=MAX_ROWS).any(|rows| publishes_for(file, Rows(rows)))
}

/// Whether the publisher `file` is one for `rows`.
// TODO(rusty-bends-overhaul): every number of rows has one publisher for each form of its operands, or none.
pub(super) fn publishes_for(file: &str, rows: Rows) -> bool {
    match rows.0 {
        1 => matches!(file, ONE_ROW | ONE_ROW_FP8),
        2..=4 => matches!(file, PLAN | PLAN_FROM | PLAN_LISTED | PLAN_LISTED_FROM),
        5..=7 => file == PLAN8_LISTED_FROM,
        _ => matches!(file, PLAN8 | PLAN8_LISTED | PLAN8_LISTED_FROM),
    }
}

/// The publisher of the slot words of two or more rows, with or without a list of them (`listed`) and the routes a row may take
/// of another (`from`). Its word coordinate is bound per launch.
/// Five to seven rows are always lanes of a batch, which may take the routes of one another.
fn publisher(rows: Rows, listed: bool, from: bool) -> Result<Program, PacketError> {
    let (file, text) = match (rows.get(), listed, from) {
        (1, ..) | (5..=7, _, false) | (5..=MAX_ROWS, false, true) => return Err(PacketError::Job),
        (MAX_ROWS, false, false) => (PLAN8, PLAN8_TEXT),
        (MAX_ROWS, true, false) => (PLAN8_LISTED, PLAN8_LISTED_TEXT),
        (5..=MAX_ROWS, true, true) => (PLAN8_LISTED_FROM, PLAN8_LISTED_FROM_TEXT),
        (_, false, false) => (PLAN, PLAN_TEXT),
        (_, false, true) => (PLAN_FROM, PLAN_FROM_TEXT),
        (_, true, false) => (PLAN_LISTED, PLAN_LISTED_TEXT),
        (_, true, true) => (PLAN_LISTED_FROM, PLAN_LISTED_FROM_TEXT),
    };
    let (operands, validate): (&'static [_], Validate) = match (listed, from) {
        (false, false) => (&[In(I32), Out(I32), Out(U32), Out(I32)], validate_plan),
        (false, true) => (&[In(I32), Out(I32), Out(U32), Out(I32), In(I32)], |a, s, g| with_lines(a, s, g, validate_plan)),
        (true, false) => (&[In(I32), Out(I32), Out(U32), Out(I32), Out(U32)], validate_plan_listed),
        (true, true) => (&[In(I32), Out(I32), Out(U32), Out(I32), Out(U32), In(I32)], |a, s, g| with_lines(a, s, g, validate_plan_listed)),
    };
    Ok(Program {
        file,
        spec: KernelSpec { text_sha384: pin(text), operands, scalar_words: 1, validate },
        scalars: &[0],
        space: ONE,
    })
}

/// The publisher of one row.
fn one_row(fp8: bool) -> Program {
    let (file, text): (_, &str) = if fp8 { (ONE_ROW_FP8, ONE_ROW_FP8_TEXT) } else { (ONE_ROW, ONE_ROW_TEXT) };
    let (operands, validate): (&'static [_], Validate) = if fp8 {
        (&[In(I32), Out(I32), Out(U32), Out(I32), In(Bf16), Out(Fp8_143), Out(F32)], |a, s, g| validate_one_row(a, s, g, true))
    } else {
        (&[In(I32), Out(I32), Out(U32), Out(I32), In(Bf16), Out(Bf16)], |a, s, g| validate_one_row(a, s, g, false))
    };
    Program { file, spec: KernelSpec { text_sha384: pin(text), operands, scalar_words: 1, validate }, scalars: &[0], space: ONE }
}

/// The copy of the words of `rows` for the second train.
fn copier() -> Program {
    let spec = KernelSpec { text_sha384: pin("f5d4de462390230653d8c6dcc810a0161675088e9eb39b09c973c9666b2e51414d72a506e2985ffa0a285c9b0afa44cb"), operands: &[In(U32), Out(U32)], scalar_words: 1, validate: validate_copy };
    Program { file: COPY, spec, scalars: &[0], space: ONE }
}

/// The words that [`COPY`] writes in a step of `rows`.
pub(super) fn copied(rows: Rows) -> Option<U32Slice> {
    rows.twice().then_some(U32Slice { output: 1, ..rows.slice() })
}

// TODO(rusty-bends-overhaul): the copy writes as many words as the list has, from its word coordinate on.
fn validate_copy(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let ([list, words], [offset]) = (args, scalars) else { return Err(PacketError::Job) };
    let n = list.size[0];
    if *offset >= 32 || *space != ONE || !matches!(n, 40 | 48 | 56 | 64) {
        return Err(PacketError::Job);
    }
    dense(list, &[n], 4)?;
    dense(words, &[offset + n], 4)
}

/// The planner of eight rows and the words it writes, without the list of them.
pub(super) fn plan8() -> Program {
    publisher(Rows(MAX_ROWS), false, false).expect("eight rows have one")
}
pub(super) const PLAN8_SLICE: U32Slice = Rows(MAX_ROWS).slice();

/// Gather, SwiGLU and combine keep their pinned one-row objects.
pub(super) fn programs(rows: Rows) -> [Program; 3] {
    [
        Program {
            file: GATHER,
            spec: KernelSpec {
                text_sha384: const { pin(GATHER_TEXT) },
                operands: &[In(Bf16), In(I32), Out(Bf16)],
                scalar_words: 1,
                validate: validate_gather,
            },
            scalars: &[TOP],
            space: rows.row_space(),
        },
        Program {
            file: SWIGLU,
            spec: KernelSpec {
                text_sha384: const { pin(SWIGLU_TEXT) },
                operands: &[In(Bf16), In(I32), Out(Bf16)],
                scalar_words: 0,
                validate: validate_swiglu,
            },
            scalars: &[],
            space: rows.slot_space(),
        },
        Program {
            file: COMBINE,
            spec: KernelSpec {
                text_sha384: const { pin(COMBINE_TEXT) },
                operands: &[In(Bf16), In(I32), In(F32), In(Bf16), Out(Bf16)],
                scalar_words: 1,
                validate: validate_combine,
            },
            scalars: &[TOP],
            space: rows.row_space(),
        },
    ]
}

pub(crate) const GATHER_FP8: &str = "moe_wave_gather_fp8_gaudi2.o";
pub(super) const GATHER_FP8_TEXT: &str = "5cfef12de06168c810546f66aa12030e8906a64b505cbb8c76eb8d097065a069f053c5dbac4df6dead95cc84a8f38915";
pub(crate) const SWIGLU_FP8: &str = "direct_swiglu_fp8_gaudi2.o";
pub(crate) const COMB_FP8: &str = "moe_wave_comb_fp8_gaudi2.o";

impl Rows {
    // One point per 128 hidden values and row: sixteen boxes in all where the rows divide them, else
    // boxes of one row, as many as there are cores for. A box writes whole cache lines of its own. (One row
    // has eight: the FP8 combine takes two points at a time.)
    // TODO(rusty-bends-overhaul): every value of every number of rows is in one point of at most 24 boxes.
    fn hidden_space(self) -> IndexSpace {
        const WIDE: u32 = H / 128;
        let wide = if self.0 == 1 { 2 } else if WIDE.is_multiple_of(self.0) { self.0 } else { WIDE.div_ceil(CORES / self.0) };
        split([WIDE, self.0], [wide, 1])
    }
}

// TODO(rusty-bends-overhaul): every position of the FP8 gather owns one code
// row of H bytes and one FP32 row scale, at the slot-major index of the BF16 path.
fn validate_gather_fp8(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let rows = row_space(space)?;
    let ([x, pos, xg, xs], [TOP]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    dense(x, &[H, rows.get()], 2)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(xg, &[H, rows.positions()], 1)?;
    dense(xs, &[1, rows.positions()], 4)
}

// TODO(rusty-bends-overhaul): slot b reads its expert from published word
// `word0 + b` of the W12 interval and never past the published view.
fn validate_swiglu_fp8(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let ([gu, ..], [word0]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let rows = Rows::new(gu.size[1]).map_err(|_| PacketError::Job)?;
    if *space != rows.slot_space() || *word0 >= 32 {
        return Err(PacketError::Job);
    }
    // (one row's experts are its route ids)
    let words = if rows.0 == 1 { TOP } else { rows.slice().words };
    swiglu_fp8_views(args, rows.get(), rows.slots(), words, *word0)
}

/// The operands of the FP8 SwiGLU over `slots` slots of `height` rows, whose experts are `words`
/// published words from coordinate `word0` on.
// TODO(rusty-bends-overhaul): every slot has a complete gate, up and activation plane of the same
// height, one input and one output scale a row, one count and one expert word.
pub(super) fn swiglu_fp8_views(
    args: &[Tensor],
    height: u32,
    slots: u32,
    words: u32,
    word0: u32,
) -> Result<(), PacketError> {
    let [gu, s12, xs, count, ids, act, scale] = args else {
        return Err(PacketError::Job);
    };
    if words < slots {
        return Err(PacketError::Job);
    }
    dense(gu, &[2 * EF, height, slots], 2)?;
    dense(s12, &[2 * EF, BANK], 4)?;
    dense(xs, &[1, height, slots], 4)?;
    dense(count, &[slots], 4)?;
    dense(ids, &[word0 + words], 4)?;
    dense(act, &[EF, height, slots], 1)?;
    dense(scale, &[1, height, slots], 4)
}

fn validate_comb_fp8(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let ([yb, s3, scale, pos, rid, w, add, out], [TOP]) = (args, scalars) else {
        return Err(PacketError::Job);
    };
    let rows = Rows::new(pos.size[1]).map_err(|_| PacketError::Job)?;
    if *space != rows.hidden_space() {
        return Err(PacketError::Job);
    }
    dense(yb, &[H, rows.positions()], 2)?;
    dense(s3, &[H, BANK], 4)?;
    dense(scale, &[1, rows.positions()], 4)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(rid, &[TOP, rows.get()], 4)?;
    dense(w, &[TOP, rows.get()], 4)?;
    dense(add, &[H, rows.get()], 2)?;
    dense(out, &[H, rows.get()], 2)
}

/// The FP8 gather, SwiGLU and combine. The gather quantizes each row with
/// its own amax. The SwiGLU dequantizes with the row and expert channel
/// scales and requantizes per row. The combine applies both W3 scales.
pub(super) fn fp8_programs(rows: Rows) -> [Program; 3] {
    const GATHER: &[g2cf_exec::tpc::Operand] = &[In(Bf16), In(I32), Out(Fp8_143), Out(F32)];
    // (the experts of its slots: words of the publisher, or the route ids of one row)
    const fn swiglu(experts: g2cf_exec::tpc::Element) -> [g2cf_exec::tpc::Operand; 7] {
        [In(Bf16), In(F32), In(F32), In(I32), In(experts), Out(Fp8_143), Out(F32)]
    }
    let swiglu: &'static [_] = if rows.0 == 1 { const { &swiglu(I32) } } else { const { &swiglu(U32) } };
    const COMB: &[g2cf_exec::tpc::Operand] = &[
        In(Bf16),
        In(F32),
        In(F32),
        In(I32),
        In(I32),
        In(F32),
        In(Bf16),
        Out(Bf16),
    ];
    let spec = |pin, operands, scalar_words, validate| KernelSpec {
        text_sha384: pin,
        operands,
        scalar_words,
        validate,
    };
    [
        Program {
            file: GATHER_FP8,
            spec: spec(
                const { pin(GATHER_FP8_TEXT) },
                GATHER,
                1,
                validate_gather_fp8,
            ),
            scalars: &[TOP],
            space: rows.row_space(),
        },
        Program {
            file: SWIGLU_FP8,
            spec: spec(
                const { pin("dd25607c0ac673e627f9937c557e85648e1a7858a79224c2289e6175d7c5988d31a157d1fe658cd221a1e1abcaa3ac0e") },
                swiglu,
                1,
                validate_swiglu_fp8,
            ),
            // The word coordinate is bound per layer.
            scalars: &[0],
            space: rows.slot_space(),
        },
        Program {
            file: COMB_FP8,
            spec: spec(
                const { pin("bcdf808447996e667a2bc8812c33f990a34b22890a857b1277c9d0593c826add35860bf1ee3e04ddb245bc1e2fa56db3") },
                COMB,
                1,
                validate_comb_fp8,
            ),
            scalars: &[TOP],
            space: rows.hidden_space(),
        },
    ]
}

/// The FP8 part of one layer: the row scales of the gathered input and of the
/// activation, and the stacked per-channel FP32 scales of both expert banks.
#[derive(Clone, Copy)]
struct Fp8 {
    pub xs: Span,
    pub scale: Span,
    pub s12: Span,
    pub s3: Span,
    /// The list of the slot words, [`WORDS_BYTES`] long, for two to four rows.
    pub words: Option<Span>,
}

/// The list of the words that a publisher gives once more, for the FP8 activation and, above four rows
/// ([`Pass::line_bytes`]), for the copy that the second train reads.
pub(super) const WORDS_BYTES: u64 = 256;

/// Caller-owned storage of one layer. No two layers of a program share
/// a scratch byte.
#[derive(Clone, Copy)]
struct Layer {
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
    /// The 256-matrix Kn banks: BF16, or FP8 codes with [`Fp8`] scales.
    pub w12: Span,
    pub w3: Span,
    pub fp8: Option<Fp8>,
    /// The step's token lines, for a pass in which a row may take the routes of another.
    pub from: Option<Span>,
}

enum Step {
    /// The publisher, its views and its word coordinate.
    Publish(Program, Vec<Tensor>, u32),
    Tpc(Program, Vec<Tensor>),
    /// The FP8 SwiGLU and the coordinate of its first W12 route word.
    Words(Program, Vec<Tensor>, u32),
    Compact(CompactTrain),
}

// TODO(rusty-bends-overhaul): Both trains read adjacent halves of the one
// published interval in slot order, and that interval starts at the
// firmware cursor of the first W12 descriptor.
#[cfg(test)]
fn lower(
    rows: Rows,
    l: &Layer,
    storage: Span,
    cursor: u64,
) -> Result<Vec<Step>, PacketError> {
    lower_with_lines(rows, l, storage, cursor, None)
}

// TODO(rusty-bends-overhaul): the publisher and the copy of its words write to the exact physical starts of the
// two Compact trains and nowhere else in the storage.
fn lower_with_lines(
    rows: Rows,
    l: &Layer,
    storage: Span,
    cursor: u64,
    lines: Option<Span>,
) -> Result<Vec<Step>, PacketError> {
    if rows.twice() != lines.is_some() {
        return Err(PacketError::Job);
    }
    let (t, slots, half) = (rows.get(), rows.slots(), rows.route_bytes() / 2);
    let address = |_| PacketError::Address;
    let routes = storage
        .subspan(cursor, rows.route_bytes())
        .map_err(address)?;
    let first = if rows.twice() {
        routes.subspan(0, half).map_err(address)?
    } else {
        routes
    };
    let (words, offset) = rows.slice().descriptor(storage, first)?;
    let view = |span, dims: &[u32]| Tensor::dense(span, dims);
    let (routed, hidden, all) = ([TOP, t], [H, t], [H, rows.positions()]);
    let publish = |mut args: Vec<Tensor>, list: Option<Tensor>, offset: u32| {
        let p = publisher(rows, list.is_some(), l.from.is_some())?;
        args.extend(list);
        if let Some(from) = l.from {
            args.push(view(from, &[super::ROW_LINE, t])?);
        }
        (p.spec.validate)(&args, &[offset], &ONE)?;
        Ok::<_, PacketError>(Step::Publish(p, args, offset))
    };
    let mut plan = vec![
        view(l.rid, &[slots])?,
        view(l.pos, &[slots])?,
        words,
        view(l.count, &[slots])?,
    ];
    let train = |k: u32, n: u32, a, b, c, at| {
        let routes = routes.subspan(at, half).map_err(address)?;
        // Both formats keep each expert as K rows of N, the only order the
        // base Compact firmware capabilities route.
        let (input, code) = if l.fp8.is_some() {
            let (bias_a, bias_b) = (crate::engine::direct_fp8::FP8_BIAS, crate::engine::direct_fp8::FP8_BIAS);
            (Input::Fp8_143 { bias_a, bias_b }, 1)
        } else {
            (Input::Bf16, 2)
        };
        CompactTrain::new(k, n, t, slots, &[(slots, input)], a, b, BANK, code * k * n, c, routes)
    };
    let tpc = |p: Program, args: Vec<Tensor>| {
        (p.spec.validate)(&args, p.scalars, &p.space)?;
        Ok::<_, PacketError>(Step::Tpc(p, args))
    };
    let [gather, swiglu, reduce] = if l.fp8.is_some() { fp8_programs(rows) } else { programs(rows) };
    let (swiglu, reduce) = (swiglu.rebuilt(FEW_BUILDS), if l.fp8.is_some() { reduce.rebuilt(FEW_BUILDS) } else { combine_columns(rows) });
    // What the publisher and the gather write beside the operands of both.
    let others = [
        l.rid, l.rw, l.x, l.add, l.out, l.pos, l.count, l.xg, l.gu, l.act, l.yb, l.w12, l.w3, storage,
    ];
    let scales = l.fp8.iter().flat_map(|f| [f.xs, f.scale, f.s12, f.s3]);
    let apart = |s: Span| others.iter().copied().chain(scales.clone()).chain(l.from).all(|x| !x.overlaps(s));

    // The slots of the rows and their inputs.
    let copies = view(l.xg, &all)?;
    let input_scales = |f: Fp8| view(f.xs, &[1, rows.positions()]);
    // The published interval starts anywhere in a cache line, and a read may not mix words of this
    // section with older ones. The FP8 SwiGLU reads the experts from a second, aligned copy of the
    // words that the publisher gives, and those of one row from the route ids. The copy for the second
    // train reads the same list.
    // TODO(rusty-bends-overhaul): the expert that the SwiGLU reads for a slot is the one of its word in the W12 train.
    let mut experts = view(l.rid, &[TOP * t])?;
    let mut steps = if t == 1 {
        // (one row has no other whose routes it could take)
        let p = one_row(l.fp8.is_some());
        plan.extend([view(l.x, &hidden)?, copies]);
        plan.extend(l.fp8.map(input_scales).transpose()?);
        (p.spec.validate)(&plan, &[offset], &ONE)?;
        if l.fp8.is_some_and(|f| f.words.is_some()) {
            return Err(PacketError::Job);
        }
        vec![Step::Publish(p, plan, offset)]
    } else {
        let span = match (lines, l.fp8.and_then(|f| f.words)) {
            (Some(span), None) | (None, Some(span)) => Some(span),
            (None, None) if l.fp8.is_none() => None,
            _ => return Err(PacketError::Job),
        };
        let list = match span {
            Some(s) if s.bytes() != WORDS_BYTES || !s.address().is_multiple_of(CACHE_LINE) || !apart(s) => return Err(PacketError::Address),
            Some(s) => {
                let words = rows.slice().words;
                experts = view(s.subspan(0, 4 * u64::from(words)).map_err(address)?, &[words])?;
                Some(experts)
            }
            None => None,
        };
        let mut steps = vec![publish(plan, list, offset)?];
        let mut args = vec![view(l.x, &hidden)?, view(l.pos, &routed)?, copies];
        args.extend(l.fp8.map(input_scales).transpose()?);
        steps.push(tpc(gather, args)?);
        if let (Some(slice), Some(list)) = (copied(rows), list) {
            let (words, offset) = slice.descriptor(storage, routes.subspan(half, half).map_err(address)?)?;
            let (p, args) = (copier(), vec![list, words]);
            (p.spec.validate)(&args, &[offset], &p.space)?;
            steps.push(Step::Publish(p, args, offset));
        }
        steps
    };

    // The products and what follows each of them.
    let first = Step::Compact(train(H, 2 * EF, l.xg, l.w12, l.gu, 0)?);
    let second = Step::Compact(train(EF, H, l.act, l.w3, l.yb, half)?);
    let (gu, act) = (view(l.gu, &[2 * EF, t, slots])?, view(l.act, &[EF, t, slots])?);
    let count = view(l.count, &[slots])?;
    let [sums, pos, rw, add, out] = [view(l.yb, &all)?, view(l.pos, &routed)?, view(l.rw, &routed)?, view(l.add, &hidden)?, view(l.out, &hidden)?];
    let (swiglu, reduce) = if let Some(f) = l.fp8 {
        let args = vec![gu, view(f.s12, &[2 * EF, BANK])?, view(f.xs, &[1, t, slots])?, count, experts, act, view(f.scale, &[1, t, slots])?];
        (swiglu.spec.validate)(&args, &[0], &swiglu.space)?;
        let scale = view(f.scale, &[1, rows.positions()])?;
        (Step::Words(swiglu, args, 0), tpc(reduce, vec![sums, view(f.s3, &[H, BANK])?, scale, pos, view(l.rid, &routed)?, rw, add, out])?)
    } else {
        (tpc(swiglu, vec![gu, count, act])?, tpc(reduce, vec![sums, pos, rw, add, out])?)
    };
    steps.extend([first, swiglu, second, reduce]);
    Ok(steps)
}

/// The steps of a pass of up to eight rows.
pub(super) fn steps(pass: Pass, l: &super::Layer, storage: Span, offset: u64) -> super::Result<Vec<super::Step>> {
    let rows = Rows::new(pass.rows.try_into()?)?;
    if l.real_rows.is_some() {
        return Err("a small expert pass leaves out no rows".into());
    }
    let own = |part| l.own.get(part);
    let layer = Layer {
        rid: l.rid,
        rw: l.rw,
        x: l.x,
        add: l.add,
        out: l.out,
        pos: own(Part::Places)?,
        count: own(Part::Counts)?,
        xg: own(Part::Input)?,
        gu: own(Part::GateUp(0))?,
        act: own(Part::Activation(0))?,
        yb: own(Part::Output)?,
        w12: l.w12,
        w3: l.w3,
        fp8: match l.scales {
            Some([s12, s3]) => Some(Fp8 {
                xs: own(Part::InputScales)?,
                scale: own(Part::ActivationScales)?,
                s12,
                s3,
                words: if matches!(rows.0, 2..=4) { Some(own(Part::Words)?) } else { None },
            }),
            None => None,
        },
        from: l.rows_from,
    };
    let steps = lower_with_lines(rows, &layer, storage, offset, l.lines)?;
    let step = |step| match step {
        Step::Publish(p, args, word) | Step::Words(p, args, word) => super::Step::kernel(p, args, Some(word)),
        Step::Tpc(p, args) => super::Step::kernel(p, args, None),
        Step::Compact(train) => Ok(super::Step::Routed(train, rows.slots())),
    };
    steps.into_iter().map(step).collect()
}

#[cfg(test)]
mod tests;

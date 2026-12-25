//! The expert pass of a step of up to eight rows: one list, whose slots are
//! as high as the step has rows.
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
use crate::engine::direct_abi::{dense, grid, pin, split, Pinned as Program, CORES, ONE};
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
/// point per projection.
pub(super) const MAX_ROWS: u32 = 8;
/// One row of an expert outside every bank. The firmware latches its table
/// fault and completes the slot as a null descriptor.
#[cfg(test)]
pub(super) const REFUSED: u32 = 0x0001_ffff;
pub(crate) const PLAN8: &str = "direct_rows_plan8_gaudi2.o";
pub(crate) const PLAN: &str = "direct_rows_plan_gaudi2.o";
/// [`PLAN8`] and [`PLAN`] for steps in which a row may take the routes of another
/// ([`super::routes_from`]).
pub(crate) const PLAN8_FROM: &str = "direct_rows_plan8_from_gaudi2.o";
pub(crate) const PLAN_FROM: &str = "direct_rows_plan_from_gaudi2.o";
/// [`PLAN8_FROM`] for steps of five to seven rows.
pub(crate) const PLAN7_FROM: &str = "direct_rows_plan7_from_gaudi2.o";
const PLAN7_FROM_TEXT: &str = "ba7230abeacf1966187438d49ca06ad3db3e560a0c685ab98e311c28825e8fddae349abbc1b706c83745f5808903e733";
const PLAN8_FROM_TEXT: &str = "b7ca9812988acd9a43b770d4ca45302394b7a742a5c9777455a6604ab0e41788f601d29ff883ba69c50872eca5262706";
const PLAN_FROM_TEXT: &str = "d18ae486d0d038bbc8c1da8d73d42b68452fbb6e67b3f22164a65c2abf456f9610d9f0eae06c98a74ce81be0ae9cc105";
const PLAN8_TEXT: &str = "f9b28c31f41a5d339889c05352f9e6e6c4039baee34aeeefb330a4c77647d67f5d4698f16700f1f4d8e2027c0a3b3eae";
const PLAN_TEXT: &str = "a0aca04e085280b1fbba07d82d218c608961645225ae08a70ed8216615e9ccda80856493b0b70ddcb0fdf766a945069c";
// The objects of a one-row step, whose loops take every extent from their tensors and index space.
pub(crate) const GATHER: &str = "moe_mgather_gaudi2.o";
pub(crate) const GATHER_TEXT: &str = "f895ad1cad77fb941a6c286c30519f5096d8e808caa7a57f134403d49b4a393ac10c44e1be6d7b23144b941920684d45";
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
    if *offset >= 32 || *space != ONE {
        return Err(PacketError::Job);
    }
    dense(rid, &[TOP, rows.get()], 4)?;
    dense(pos, &[TOP, rows.get()], 4)?;
    dense(words, &[offset + rows.slice().words], 4)?;
    dense(count, &[rows.slots()], 4)
}

/// [`validate_plan`] with the step's token lines behind its operands.
fn validate_plan_from(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let Some((from, args)) = args.split_last() else {
        return Err(PacketError::Job);
    };
    validate_plan(args, scalars, space)?;
    dense(from, &[super::ROW_LINE, args[0].size[1]], 4)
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

/// Whether `file` is a program that writes the slot words of a pass of up to eight rows.
pub(crate) fn publishes(file: &str) -> bool {
    matches!(file, PLAN | PLAN8 | PLAN_FROM | PLAN7_FROM | PLAN8_FROM)
}

/// Whether the publisher `file` is one for `rows`.
// TODO(rusty-bends-overhaul): every number of rows has one publisher for each form of its operands, or none.
pub(super) fn publishes_for(file: &str, rows: Rows) -> bool {
    match rows.0 {
        8 => matches!(file, PLAN8 | PLAN8_FROM),
        5..=7 => file == PLAN7_FROM,
        _ => matches!(file, PLAN | PLAN_FROM),
    }
}

/// The publisher of the slot words. Its word coordinate is bound per launch.
/// Five to seven rows are always lanes of a batch, which may take the routes of one another.
fn publisher(rows: Rows, from: bool) -> Result<Program, PacketError> {
    let (file, text) = match (rows.get(), from) {
        (MAX_ROWS, false) => (PLAN8, PLAN8_TEXT),
        (MAX_ROWS, true) => (PLAN8_FROM, PLAN8_FROM_TEXT),
        (5..=7, true) => (PLAN7_FROM, PLAN7_FROM_TEXT),
        (5..=7, false) => return Err(PacketError::Job),
        (_, false) => (PLAN, PLAN_TEXT),
        (_, true) => (PLAN_FROM, PLAN_FROM_TEXT),
    };
    let (operands, validate): (&'static [_], _) = if from {
        (&[In(I32), Out(I32), Out(U32), Out(I32), In(I32)], validate_plan_from as _)
    } else {
        (&[In(I32), Out(I32), Out(U32), Out(I32)], validate_plan as _)
    };
    Ok(Program {
        file,
        spec: KernelSpec { text_sha384: pin(text), operands, scalar_words: 1, validate },
        scalars: &[0],
        space: ONE,
    })
}

/// The planner of eight rows and the words it writes.
pub(super) fn plan8() -> Program {
    publisher(Rows(MAX_ROWS), false).expect("eight rows have one")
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
    // boxes of one row, as many as there are cores for. A box writes whole cache lines of its own.
    // TODO(rusty-bends-overhaul): every value of every number of rows is in one point of at most 24 boxes.
    fn hidden_space(self) -> IndexSpace {
        const WIDE: u32 = H / 128;
        let wide = if WIDE.is_multiple_of(self.0) { self.0 } else { WIDE.div_ceil(CORES / self.0) };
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
    swiglu_fp8_views(args, rows.get(), rows.slots(), rows.slice().words, *word0)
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
    const SWIGLU: &[g2cf_exec::tpc::Operand] = &[
        In(Bf16),
        In(F32),
        In(F32),
        In(I32),
        In(U32),
        Out(Fp8_143),
        Out(F32),
    ];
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
                SWIGLU,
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
    /// Private copy of the slot words, [`WORDS_BYTES`] long.
    pub words: Span,
}

/// Positions and slot counts of the second publisher, 256 B each: [`Pass::line_bytes`].
pub(super) const MIRROR_BYTES: u64 = 2 * 256;

/// Positions, slot words and slot counts of the private publisher, 256 B each.
pub(super) const WORDS_BYTES: u64 = 3 * 256;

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
    lower_with_mirror(rows, l, storage, cursor, None)
}

// TODO(rusty-bends-overhaul): the two publishers have identical inputs, disjoint
// writes and the exact physical starts of the two Compact trains.
fn lower_with_mirror(
    rows: Rows,
    l: &Layer,
    storage: Span,
    cursor: u64,
    mirror: Option<Span>,
) -> Result<Vec<Step>, PacketError> {
    if rows.twice() != mirror.is_some() {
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
    let publish = |mut args: Vec<Tensor>, offset: u32| {
        if let Some(from) = l.from {
            args.push(view(from, &[super::ROW_LINE, t])?);
        }
        let p = publisher(rows, l.from.is_some())?;
        (p.spec.validate)(&args, &[offset], &ONE)?;
        Ok::<_, PacketError>(Step::Publish(p, args, offset))
    };
    let plan = vec![
        view(l.rid, &routed)?,
        view(l.pos, &routed)?,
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
    let [gather, swiglu, reduce] = programs(rows);
    let tpc = |p: Program, args: Vec<Tensor>| {
        (p.spec.validate)(&args, p.scalars, &p.space)?;
        Ok::<_, PacketError>(Step::Tpc(p, args))
    };
    let mut steps = vec![publish(plan, offset)?];
    if let Some(m) = mirror {
        if m.bytes() != MIRROR_BYTES
            || !m.address().is_multiple_of(CACHE_LINE)
            || [
                l.rid, l.rw, l.x, l.add, l.out, l.pos, l.count, l.xg, l.gu, l.act, l.yb, l.w12,
                l.w3, storage,
            ]
            .iter()
            .chain(&l.from)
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
            view(m.subspan(MIRROR_BYTES / 2, half).map_err(address)?, &[slots])?,
        ];
        steps.push(publish(p2, off2)?);
    }
    if let Some(f) = l.fp8 {
        let [gather, swiglu, reduce] = fp8_programs(rows);
        if mirror.is_some_and(|m| [f.xs, f.scale, f.s12, f.s3].iter().any(|x| x.overlaps(m))) {
            return Err(PacketError::Address);
        }
        // The published interval starts anywhere in a cache line, and a read
        // may not mix words of this section with older ones. The SwiGLU
        // reads a second, aligned copy that one publisher writes in full.
        // TODO(rusty-bends-overhaul): both publishers have identical inputs
        // and disjoint writes, so the copy equals the words of the W12 train.
        let part = |i: u64, bytes: u32| f.words.subspan(i * 256, u64::from(bytes)).map_err(address);
        if f.words.bytes() != WORDS_BYTES
            || !f.words.address().is_multiple_of(CACHE_LINE)
            || [
                l.rid, l.rw, l.x, l.add, l.out, l.pos, l.count, l.xg, l.gu, l.act, l.yb, l.w12,
                l.w3, f.xs, f.scale, f.s12, f.s3, storage,
            ]
            .iter()
            .chain(&mirror)
            .chain(&l.from)
            .any(|x| x.overlaps(f.words))
        {
            return Err(PacketError::Address);
        }
        let (words, offset) = rows
            .slice()
            .descriptor(f.words, part(1, 4 * rows.slice().words)?)?;
        if offset != 0 {
            return Err(PacketError::Address);
        }
        let own = vec![
            view(l.rid, &routed)?,
            view(part(0, 32 * t)?, &routed)?,
            words,
            view(part(2, 4 * slots)?, &[slots])?,
        ];
        steps.push(publish(own, offset)?);
        let gu = vec![
            view(l.gu, &[2 * EF, t, slots])?,
            view(f.s12, &[2 * EF, BANK])?,
            view(f.xs, &[1, t, slots])?,
            view(l.count, &[slots])?,
            words,
            view(l.act, &[EF, t, slots])?,
            view(f.scale, &[1, t, slots])?,
        ];
        (swiglu.spec.validate)(&gu, &[offset], &swiglu.space)?;
        steps.extend([
            tpc(
                gather,
                vec![
                    view(l.x, &hidden)?,
                    view(l.pos, &routed)?,
                    view(l.xg, &all)?,
                    view(f.xs, &[1, rows.positions()])?,
                ],
            )?,
            Step::Compact(train(H, 2 * EF, l.xg, l.w12, l.gu, 0)?),
            Step::Words(swiglu, gu, offset),
            Step::Compact(train(EF, H, l.act, l.w3, l.yb, half)?),
            tpc(
                reduce,
                vec![
                    view(l.yb, &all)?,
                    view(f.s3, &[H, BANK])?,
                    view(f.scale, &[1, rows.positions()])?,
                    view(l.pos, &routed)?,
                    view(l.rid, &routed)?,
                    view(l.rw, &routed)?,
                    view(l.add, &hidden)?,
                    view(l.out, &hidden)?,
                ],
            )?,
        ]);
        return Ok(steps);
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
                words: own(Part::Words)?,
            }),
            None => None,
        },
        from: l.rows_from,
    };
    let steps = lower_with_mirror(rows, &layer, storage, offset, l.lines)?;
    let step = |step| match step {
        Step::Publish(p, args, word) | Step::Words(p, args, word) => super::Step::kernel(p, args, Some(word)),
        Step::Tpc(p, args) => super::Step::kernel(p, args, None),
        Step::Compact(train) => Ok(super::Step::Routed(train, rows.slots())),
    };
    steps.into_iter().map(step).collect()
}

#[cfg(test)]
mod tests;

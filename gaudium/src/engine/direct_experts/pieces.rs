//! The routed experts of a model whose expert matrices are wider than one matrix-engine tile: every
//! product is stored and run in equal pieces of its columns, and the pass has no shared expert.
//!
//! One pass over T rows with eight routes each:
//!   plan     rid {8, T} -> pos {8, T}, count {S}, the slot words
//!            (above 64 rows on every core, in three launches: `group::share`)
//!   gather   x {H, T}, pos -> xg {H, R}
//!   W12 q    piece q of gate and up of every slot, xg -> gu {2 F / P, h, 64, P}
//!   act      gu, count -> act {F, h, 64}
//!   W3 q     piece q of the down product -> yb {H / P, R, P}
//!   combine  yb, pos, rw {8, T} -> out {H, T}, the routes of a row summed in ascending expert order
//! S slots of h rows in lists of 64 (of eight for one row), R = S h.
//!
//! With FP8 banks ([`Experts::fp8`]) the products run on codes: the gather and the activation write
//! FP8 with one scale a row, taken from the row itself, and the banks come with one scale a column
//! of each expert, which the activation and the combine apply. Nothing is calibrated, and a row's
//! codes do not depend on its neighbours either.
//!
//! A reply step and a prompt tile of any width run the same products of the same rows and the same
//! sums in the same order, so a row's result does not depend on which rows are beside it.
use super::{group::{self, share}, rows, Pass, Result, SlotShape, Step};
use crate::engine::direct_abi::{dense, pin, row_box, split, Bound, Pinned, Texts, CORES, ONE};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{CompactTrain, Operation},
        PacketError,
    },
    runtime::dag::{DagBinder, DagSession},
    tpc::{
        Element::{self, Bf16, Fp8_143, F32, I32, U32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
        Tensor, U32Slice,
    },
};

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

type Checked = std::result::Result<(), PacketError>;

/// Routes of a row (the planners' own number).
pub(crate) const ROUTES: u32 = 8;
/// Pieces of a product, which the one-row planner's object publishes its words for.
pub(crate) const PIECES: u32 = 3;
/// Expert ids the grouping programs know.
const IDS: u64 = 256;
/// The widths a pass runs at.
pub(crate) const WIDTHS: [u64; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

/// The size of the experts: channels of a row and inside an expert, and matrices of a bank; and
/// whether the banks hold FP8 codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Experts {
    pub hidden: u32,
    pub inter: u32,
    pub count: u32,
    pub fp8: bool,
}

/// Columns one matrix-engine tile of 64 rows takes in a product over `k` channels.
const fn columns(k: u32) -> u32 {
    if k <= 1024 { 4096 } else { 1024 }
}

impl Experts {
    /// The experts, if [`PIECES`] pieces of both products are whole vectors and single tiles.
    // TODO(rusty-bends-overhaul): Some => each piece of either product has a multiple of 128
    // columns, fits one tile of 64 rows, and the pieces cover the columns exactly.
    pub(crate) fn new(hidden: u32, inter: u32, count: u32) -> Option<Self> {
        let whole = |n: u32, k: u32| n > 0 && n.is_multiple_of(128 * PIECES) && n / PIECES <= columns(k);
        let ok = whole(hidden, inter) && inter.is_multiple_of(128 * PIECES) && whole(2 * inter, hidden);
        (ok && (1..=IDS as u32).contains(&count)).then_some(Self { hidden, inter, count, fp8: false })
    }

    /// The same experts over banks of FP8 codes, or of BF16.
    pub(crate) fn coded(self, fp8: bool) -> Self {
        Self { fp8, ..self }
    }

    /// Bytes of one value of a bank and of what the products read.
    pub(crate) fn code(self) -> u32 {
        if self.fp8 { 1 } else { 2 }
    }

    /// Bytes of the gate-up and of the down bank.
    pub(crate) fn banks(self) -> [u64; 2] {
        let of = |k: u32, n: u32| u64::from(self.code()) * u64::from(k) * u64::from(n) * u64::from(self.count);
        [of(self.hidden, 2 * self.inter), of(self.inter, self.hidden)]
    }

    /// Bytes of the column scales (BF16 powers of two) of the gate-up and of the down bank, if they have any.
    pub(crate) fn bank_scales(self) -> Option<[u64; 2]> {
        let of = |n: u32| 2 * u64::from(n) * u64::from(self.count);
        self.fp8.then(|| [of(2 * self.inter), of(self.hidden)])
    }

    /// The pass over `rows` rows.
    pub(crate) fn pass(self, rows: u64) -> Result<Pieced> {
        if !WIDTHS.contains(&rows) {
            return Err(format!("no expert pass of {rows} rows, only of {WIDTHS:?}").into());
        }
        Ok(Pieced { experts: self, rows })
    }
}

/// One pass over `rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pieced {
    experts: Experts,
    rows: u64,
}

/// A part of the pass's scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Places,
    Counts,
    Words,
    Counted,
    Before,
    Input,
    InputScale,
    GateUp(u64),
    Activation(u64),
    ActivationScale,
    Output,
}

impl Pieced {
    /// Slots of a list, rows of a slot, and lists.
    // TODO(rusty-bends-overhaul): lists * slots slots hold every route table of `rows` rows over
    // the bank's experts.
    fn shape(self) -> [u64; 3] {
        match self.rows {
            // One list with a slot for every route, all of which may hold every row.
            rows @ 1..=8 => [u64::from(ROUTES) * rows, rows, 1],
            rows => {
                // (the program of up to 64 rows fills lists for all of its ids)
                let experts = if rows > 64 { self.experts.count.into() } else { IDS };
                let p = Pass { rows, routes: ROUTES.into(), experts, slots: SlotShape::of_rows(rows) };
                [p.slots.per_list(), p.slots.rows(), p.lists()]
            }
        }
    }

    /// Pieces a launch publishes the words of at once: the planners of few rows write those of the
    /// first ones themselves, and one launch does the next ones. `None` where every piece has a
    /// copy of its own, or the planner writes them all.
    // TODO(rusty-bends-overhaul): a publisher writes at most 64 words, and the publishers of a pass
    // write the words of its products once.
    fn together(self) -> Option<u64> {
        match self.rows {
            2 => Some(3),
            4 => Some(2),
            _ => None,
        }
    }

    /// Routed descriptors of the pass, one route word each.
    pub(crate) fn descriptors(self) -> u32 {
        let [slots, _, lists] = self.shape();
        2 * PIECES * (slots * lists) as u32
    }

    /// Routed products of the pass, a record of a program's run table each.
    pub(crate) fn trains(self) -> u32 {
        2 * PIECES * self.shape()[2] as u32
    }

    /// Whether `patched` descriptors that took a word and `skipped` ones that an empty slot left
    /// out are those of `passes` passes.
    // TODO(rusty-bends-overhaul): the six products of a pass use the same slots, at least one a
    // route of a row and at most one a route of the pass.
    pub(crate) fn ran(self, passes: u64, patched: u64, skipped: u64) -> bool {
        let products = passes * 2 * u64::from(PIECES);
        let [slots, height, lists] = self.shape();
        let routes = u64::from(ROUTES) * self.rows;
        let least = u64::from(ROUTES).max(routes.div_ceil(height));
        patched + skipped == passes * u64::from(self.descriptors())
            && (products == 0 || patched.is_multiple_of(2 * u64::from(PIECES)))
            && (products * least..=products * routes.min(slots * lists)).contains(&patched)
    }

    /// Steps of the pass ([`Pieced::lower`]).
    pub(crate) fn steps(self) -> usize {
        let products = 2 * PIECES as usize;
        let plan = if self.rows > 64 { 3 } else { 1 };
        if let Some(c) = self.together() {
            return products + 4 + products / c as usize - 1;
        }
        if self.rows == 1 { products + 4 } else { plan + 2 + self.shape()[2] as usize * (2 * products + 1) }
    }

    fn parts(self) -> Vec<(Part, u64)> {
        let [slots, height, lists] = self.shape();
        let (list, e) = (slots * height, self.experts);
        let (h, f, code) = (u64::from(e.hidden), u64::from(e.inter), u64::from(e.code()));
        let mut out = vec![
            (Part::Places, 4 * u64::from(ROUTES) * self.rows),
            (Part::Counts, 4 * slots * lists),
            (Part::Input, code * h * list * lists),
            (Part::Output, 2 * h * list * lists),
        ];
        if e.fp8 {
            out.extend([(Part::InputScale, 4 * list * lists), (Part::ActivationScale, 4 * list * lists)]);
        }
        if self.rows > 1 {
            out.push((Part::Words, 4 * slots * lists * self.together().unwrap_or(1)));
        }
        if self.rows > 64 {
            let ids = 4 * u64::from(share::ids(e.count));
            out.extend([(Part::Counted, ids * u64::from(share::BLOCKS)), (Part::Before, ids * u64::from(share::BLOCKS + 1))]);
        }
        for n in 0..lists {
            out.extend([(Part::GateUp(n), 4 * f * list), (Part::Activation(n), code * f * list)]);
        }
        out
    }

    /// Bytes of the scratch the pass keeps for itself.
    pub(crate) fn scratch(self) -> u64 {
        self.parts().iter().map(|p| p.1.next_multiple_of(CACHE_LINE)).sum()
    }

    /// The steps of the pass, each with the earlier ones it waits for. The routed products take the
    /// words from byte `offset` of `storage` on, in the order of the steps.
    // TODO(rusty-bends-overhaul): the steps issue `descriptors` routed descriptors, and descriptor
    // n reads word n from `offset` on, which a step it waits for has written.
    pub(crate) fn lower(self, l: &Layer, storage: Span, offset: u64) -> Result<Vec<(Step, Vec<usize>)>> {
        let e = self.experts;
        let [slots, height, lists] = self.shape();
        let (t, s, h) = (u32::try_from(self.rows)?, slots as u32, height as u32);
        let (list, pooled) = (slots * height, u32::try_from(slots * height * lists)?);
        let p = u64::from(PIECES);
        let banks = e.banks();
        if [l.w12.bytes(), l.w3.bytes()] != banks || l.scales.map(|s| s.map(Span::bytes)) != e.bank_scales() || l.scratch.bytes() != self.scratch() || !l.scratch.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("banks or scratch of another size than {self:?} has").into());
        }
        let mut at = 0;
        let mut own = vec![];
        for (part, bytes) in self.parts() {
            own.push((part, l.scratch.subspan(at, bytes)?));
            at += bytes.next_multiple_of(CACHE_LINE);
        }
        let own = |part| own.iter().find(|x| x.0 == part).map(|x| x.1).ok_or("no such expert tensor");
        let v = |s, d: &[u32]| Tensor::dense(s, d);
        let ids = [ROUTES, t];
        let (pos, count) = (own(Part::Places)?, own(Part::Counts)?);
        let (xg, yb) = (own(Part::Input)?, own(Part::Output)?);
        let all = [s * lists as u32];
        let routes = storage.subspan(offset, 4 * u64::from(self.descriptors()))?;

        let mut steps: Vec<(Step, Vec<usize>)> = vec![];
        if t == 1 {
            let (out, word) = PLAN_SLICE.descriptor(storage, routes)?;
            steps.push((Step::kernel(PLAN, vec![v(l.rid, &all)?, v(pos, &all)?, out, v(count, &all)?], Some(word))?, vec![]));
        } else if t > 64 {
            let (counted, before) = (own(Part::Counted)?, own(Part::Before)?);
            let ids_of = share::ids(e.count);
            let (counted, before) = (v(counted, &[ids_of, share::BLOCKS])?, v(before, &[ids_of, share::BLOCKS + 1])?);
            let rid = v(l.rid, &ids)?;
            let [count_up, sum, place] = share::programs(h);
            steps.push((Step::kernel(count_up, vec![rid, counted], None)?, vec![]));
            steps.push((Step::kernel(sum, vec![counted, before], None)?, vec![0]));
            let args = vec![rid, before, v(pos, &ids)?, v(own(Part::Words)?, &all)?, v(count, &all)?];
            steps.push((Step::kernel(place, args, None)?, vec![1]));
        } else {
            let words = own(Part::Words)?;
            // (the planners of up to eight rows take the ids and the positions as one dimension)
            let ids: &[u32] = if t <= 8 { &[ROUTES * t] } else { &ids };
            let mut args = vec![v(l.rid, ids)?, v(pos, ids)?];
            let (plan, word) = if let Some((plan, slice, _)) = few(t) {
                let (out, word) = slice.descriptor(storage, routes.subspan(0, words.bytes())?)?;
                args.extend([out, v(count, &all)?, v(words, &[slice.words])?]);
                (plan, Some(word))
            } else {
                args.extend([v(words, &all)?, v(count, &all)?]);
                if t == 8 { (rows::plan8(), Some(0)) } else { (group::planner(t)?, None) }
            };
            steps.push((Step::kernel(plan, args, word)?, vec![]));
        }
        let (planned, gathered) = (steps.len() - 1, steps.len());
        let mut args = vec![v(l.x, &[e.hidden, t])?, v(pos, &ids)?, v(xg, &[e.hidden, pooled])?];
        // The scales of the rows and of the banks' columns, where the products read codes.
        let scales = match l.scales {
            Some(columns) => Some((own(Part::InputScale)?, own(Part::ActivationScale)?, columns)),
            None => None,
        };
        if let Some((rows, ..)) = scales {
            args.push(v(rows, &[1, pooled])?);
        }
        steps.push((Step::kernel(gather(t, e.fp8), args, None)?, vec![planned]));
        // Piece `q` of a product over `k` channels with `n` columns a piece.
        let piece = |k: u32, n: u32, a: Span, bank: Span, c: Span, route: Span, q: u64| -> Result<Step> {
            let bank = bank.subspan(q * (bank.bytes() / p), bank.bytes() / p)?;
            let bias = crate::engine::direct_fp8::FP8_BIAS;
            let input = if e.fp8 { g2cf_mme_desc::Input::Fp8_143 { bias_a: bias, bias_b: bias } } else { g2cf_mme_desc::Input::Bf16 };
            Ok(Step::Routed(CompactTrain::new(k, n, h, s, &[(s, input)], a, bank, e.count, e.code() * k * n, c, route)?, s))
        };
        // The products as they are issued: the first of a list goes before the second of the list
        // before it, so the matrix engines work while the vector cores run that list's activation.
        let (first, second) = (|n: u64| (2 * n).saturating_sub(1), |n: u64| if n + 1 < lists { 2 * n + 2 } else { 2 * n + 1 });
        let route = |product: u64, q: u64| routes.subspan(4 * slots * (product * p + q), 4 * slots);
        // The step that writes the words of piece `q` of a product of list `n`: the plan, or a copy for
        // the pieces it does not write. The session issues a copy together with the first product that
        // reads it, so it stands right before that one.
        let mut publishers = vec![planned];
        let mut publisher = |steps: &mut Vec<(Step, Vec<usize>)>, n: u64, product: u64, q: u64| -> Result<usize> {
            let (list, out, copy, slice) = match (self.together(), few(t)) {
                _ if t == 1 => return Ok(planned),
                (Some(c), Some((_, slice, copy))) => {
                    let by = (product * p + q) / c;
                    if let Some(&step) = publishers.get(by as usize) {
                        return Ok(step);
                    }
                    let list = own(Part::Words)?;
                    (list, routes.subspan(by * list.bytes(), list.bytes())?, copy, slice)
                }
                _ => (own(Part::Words)?.subspan(4 * slots * n, 4 * slots)?, route(product, q)?, group::copier(), group::SLICE),
            };
            let (out, word) = published(copy.file).ok_or("a copy that publishes nothing")?.descriptor(storage, out)?;
            steps.push((Step::kernel(copy, vec![v(list, &[slice.words])?, out], Some(word))?, vec![planned]));
            publishers.push(steps.len() - 1);
            Ok(steps.len() - 1)
        };
        let of_list = |s: Span, n: u64, row: u64| s.subspan(n * list * row, list * row);
        let (mut last, mut ups): (Vec<usize>, Vec<Vec<usize>>) = (vec![], vec![]);
        for turn in 0..=lists {
            if turn < lists {
                let n = turn;
                let gu = own(Part::GateUp(n))?;
                let a = of_list(xg, n, u64::from(e.code() * e.hidden))?;
                ups.push(vec![]);
                for q in 0..p {
                    let c = gu.subspan(q * (gu.bytes() / p), gu.bytes() / p)?;
                    let train = piece(e.hidden, 2 * e.inter / PIECES, a, l.w12, c, route(first(n), q)?, q)?;
                    let words = publisher(&mut steps, n, first(n), q)?;
                    ups[n as usize].push(steps.len());
                    steps.push((train, vec![gathered, words]));
                }
            }
            if let Some(n) = turn.checked_sub(1) {
                let (gu, act) = (own(Part::GateUp(n))?, own(Part::Activation(n))?);
                let live = v(count.subspan(4 * slots * n, 4 * slots)?, &[s])?;
                let mut args = vec![v(gu, &[2 * e.inter / PIECES, h, s, PIECES])?, live];
                if let Some((rows, results, [columns, _])) = scales {
                    // The experts of the slots: at one row, slot k holds route k.
                    let experts = if t > 1 { own(Part::Words)?.subspan(4 * slots * n, 4 * slots)? } else { l.rid };
                    args.extend([v(experts, &[s])?, v(of_list(rows, n, 4)?, &[1, h, s])?, v(columns, &[2 * e.inter / PIECES, e.count, PIECES])?]);
                    args.extend([v(act, &[e.inter, h, s])?, v(of_list(results, n, 4)?, &[1, h, s])?]);
                } else {
                    args.push(v(act, &[e.inter, h, s])?);
                }
                let (after, active) = (ups[n as usize].clone(), steps.len());
                let kind = e.fp8.then_some(if t > 1 { U32 } else { I32 });
                steps.push((Step::scaled(activation(kind), args, l.caps.map(f32::to_bits).to_vec())?, after));
                // The lists lie one behind the other inside each piece of the result.
                for q in 0..p {
                    let whole = yb.bytes() / p;
                    let c = yb.subspan(q * whole + n * (whole / lists), whole / lists)?;
                    let train = piece(e.inter, e.hidden / PIECES, act, l.w3, c, route(second(n), q)?, q)?;
                    let words = publisher(&mut steps, n, second(n), q)?;
                    last.push(steps.len());
                    steps.push((train, vec![active, words]));
                }
            }
        }
        let mut args = vec![v(yb, &[e.hidden / PIECES, pooled, PIECES])?];
        if let Some((_, results, [_, columns])) = scales {
            args.extend([v(results, &[1, pooled])?, v(columns, &[e.hidden / PIECES, e.count, PIECES])?, v(pos, &ids)?, v(l.rid, &ids)?]);
        } else {
            args.push(v(pos, &ids)?);
        }
        args.extend([v(l.rw, &ids)?, v(l.out, &[e.hidden, t])?]);
        steps.push((Step::kernel(combine(t, e.fp8), args, None)?, last));
        Ok(steps)
    }
}

/// What a pass reads and writes: ids and FP32 weights of the routes (ascending ids in a row), the
/// rows, the result, the banks in pieces with the column scales of FP8 ones, the caps of the gate
/// and up values, and the pass's scratch.
pub(crate) struct Layer {
    pub rid: Span,
    pub rw: Span,
    pub x: Span,
    pub out: Span,
    pub w12: Span,
    pub w3: Span,
    pub scales: Option<[Span; 2]>,
    pub caps: [f32; 2],
    pub scratch: Span,
}

/// The words the one-row planner writes: those of eight slots for every product.
const PLAN_SLICE: U32Slice = U32Slice { output: 2, offset_scalar: 0, words: ROUTES * 2 * PIECES };
pub(super) const PLAN_FILE: &str = "direct_rows_plan_pieces_gaudi2.o";

/// The slot words `file` writes, if it publishes any.
pub(crate) fn published(file: &str) -> Option<U32Slice> {
    match file {
        PLAN_FILE => Some(PLAN_SLICE),
        group::COPY => Some(group::SLICE),
        rows::PLAN8 => Some(rows::PLAN8_SLICE),
        PLAN_TWO_FILE => Some(SLICE_TWO),
        PLAN_FOUR_FILE => Some(SLICE_FOUR),
        COPY48_FILE => Some(COPY48_SLICE),
        _ => None,
    }
}

const PLAN: Pinned = Pinned {
    file: PLAN_FILE,
    spec: KernelSpec {
        text_sha384: pin("bc1aeeba09eac57522d20af25d5cfa8d95c61c2637757497fc227580e5d1faa5b57c84eee77fe3c0250309954c4b9d5a"),
        operands: &[Input(I32), Output(I32), Output(U32), Output(I32)],
        scalar_words: 1,
        validate: validate_plan,
    },
    scalars: &[0],
    space: ONE,
};

pub(super) const PLAN_TWO_FILE: &str = "direct_rows_plan_two_gaudi2.o";
pub(super) const PLAN_FOUR_FILE: &str = "direct_rows_plan_four_gaudi2.o";
pub(super) const COPY48_FILE: &str = "direct_rows_copy48_gaudi2.o";
/// The words of three pieces at two rows, and where a copy of them goes.
const SLICE_TWO: U32Slice = U32Slice { output: 2, offset_scalar: 0, words: 48 };
const COPY48_SLICE: U32Slice = U32Slice { output: 1, ..SLICE_TWO };
/// Those of two pieces at four rows.
const SLICE_FOUR: U32Slice = U32Slice { output: 2, offset_scalar: 0, words: 64 };

const LISTED: &[Operand] = &[Input(I32), Output(I32), Output(U32), Output(I32), Output(U32)];

/// The planner of two rows. It writes the words of the first pieces to their places and, once more,
/// to a list the launches behind it copy.
const PLAN_TWO: Pinned = Pinned {
    file: PLAN_TWO_FILE,
    spec: KernelSpec {
        text_sha384: pin("678260e690eed4de138f1db01f214fc21c4fc5f751c33d7dcb970651f4cdefe65c9c9d9fbb2513c5730560941e27d7ad"),
        operands: LISTED,
        scalar_words: 1,
        validate: |a, s, g| validate_listed(a, s, g, 2, SLICE_TWO.words),
    },
    scalars: &[0],
    space: ONE,
};

/// The planner of four rows.
const PLAN_FOUR: Pinned = Pinned {
    file: PLAN_FOUR_FILE,
    spec: KernelSpec {
        text_sha384: pin("34a2907f0929b54b102c305c1a69c52fd7c6fcc0412074dc17b644a50acdf1b771c26a47b8827e660af970be41e1d59b"),
        operands: LISTED,
        scalar_words: 1,
        validate: |a, s, g| validate_listed(a, s, g, 4, SLICE_FOUR.words),
    },
    scalars: &[0],
    space: ONE,
};

const COPY48: Pinned = Pinned {
    file: COPY48_FILE,
    spec: KernelSpec {
        text_sha384: pin("1236d7ab4247c67754cbf2f582c01ddf54f065a7baa6f730acd836b08a5b727cd5b060762419c0563d8ed4eeb1494fe1"),
        operands: &[Input(U32), Output(U32)],
        scalar_words: 1,
        validate: |a, s, g| {
            let ([words, out], [offset]) = (a, s) else { return Err(PacketError::Job) };
            if *offset >= 32 || *g != ONE {
                return Err(PacketError::Job);
            }
            dense(words, &[COPY48_SLICE.words], 4)?;
            dense(out, &[offset + COPY48_SLICE.words], 4)
        },
    },
    scalars: &[0],
    space: ONE,
};

/// The planner of two or four rows, the words it and every launch behind it publish, and that launch.
fn few(rows: u32) -> Option<(Pinned, U32Slice, Pinned)> {
    match rows {
        2 => Some((PLAN_TWO, SLICE_TWO, COPY48)),
        4 => Some((PLAN_FOUR, SLICE_FOUR, group::copier())),
        _ => None,
    }
}

fn validate_listed(a: &[Tensor], s: &[u32], g: &IndexSpace, t: u32, n: u32) -> Checked {
    let ([rid, pos, words, count, list], [offset]) = (a, s) else { return Err(PacketError::Job) };
    if *offset >= 32 || *g != ONE {
        return Err(PacketError::Job);
    }
    dense(rid, &[ROUTES * t], 4)?;
    dense(pos, &[ROUTES * t], 4)?;
    dense(words, &[offset + n], 4)?;
    dense(count, &[ROUTES * t], 4)?;
    dense(list, &[n], 4)
}

fn validate_plan(a: &[Tensor], s: &[u32], g: &IndexSpace) -> Checked {
    let ([rid, pos, words, count], [offset]) = (a, s) else { return Err(PacketError::Job) };
    if *offset >= 32 || *g != ONE {
        return Err(PacketError::Job);
    }
    dense(rid, &[ROUTES], 4)?;
    dense(pos, &[ROUTES], 4)?;
    dense(words, &[offset + PLAN_SLICE.words], 4)?;
    dense(count, &[ROUTES], 4)
}

fn row_grid(t: u32) -> IndexSpace {
    split([t, 1], [row_box(t), 1])
}

fn gather(t: u32, fp8: bool) -> Pinned {
    if fp8 {
        return Pinned {
            file: rows::GATHER_FP8,
            spec: KernelSpec {
                text_sha384: const { pin(rows::GATHER_FP8_TEXT) },
                operands: &[Input(Bf16), Input(I32), Output(Fp8_143), Output(F32)],
                scalar_words: 1,
                validate: |a, s, g| {
                    let ([x, pos, xg, xs], [ROUTES]) = (a, s) else { return Err(PacketError::Job) };
                    let ([h, t], pooled) = ([x.size[0], x.size[1]], xg.size[1]);
                    // (the text holds a row in 32 vectors of 128)
                    if !h.is_multiple_of(256) || h > 4096 || *g != row_grid(t) || pooled < ROUTES * t {
                        return Err(PacketError::Job);
                    }
                    dense(x, &[h, t], 2)?;
                    dense(pos, &[ROUTES, t], 4)?;
                    dense(xg, &[h, pooled], 1)?;
                    dense(xs, &[1, pooled], 4)
                },
            },
            scalars: &[ROUTES],
            space: row_grid(t),
        };
    }
    Pinned {
        file: rows::GATHER,
        spec: KernelSpec {
            text_sha384: const { pin(rows::GATHER_TEXT) },
            operands: &[Input(Bf16), Input(I32), Output(Bf16)],
            scalar_words: 1,
            validate: |a, s, g| {
                let ([x, pos, xg], [ROUTES]) = (a, s) else { return Err(PacketError::Job) };
                let [h, t] = [x.size[0], x.size[1]];
                if !h.is_multiple_of(128) || *g != row_grid(t) || xg.size[1] < ROUTES * t {
                    return Err(PacketError::Job);
                }
                dense(x, &[h, t], 2)?;
                dense(pos, &[ROUTES, t], 4)?;
                dense(xg, &[h, xg.size[1]], 2)
            },
        },
        scalars: &[ROUTES],
        space: row_grid(t),
    }
}

/// One point a core: the program itself shares out the live rows.
const SHARES: IndexSpace = split([CORES, 1], [1, 1]);

/// The activation, of codes if the banks hold any: `Some(kind)` names the element kind of the slots'
/// experts, the planner's words, or the route ids themselves at one row.
fn activation(experts: Option<Element>) -> Pinned {
    const fn operands(experts: Element) -> [Operand; 7] {
        [Input(Bf16), Input(I32), Input(experts), Input(F32), Input(Bf16), Output(Fp8_143), Output(F32)]
    }
    const WORDS: &[Operand] = &operands(U32);
    const IDS_OF_A_ROW: &[Operand] = &operands(I32);
    if let Some(kind) = experts {
        return Pinned {
            file: "direct_ik_act_fp8_gaudi2.o",
            spec: KernelSpec {
                text_sha384: pin("88dbfc97062c78971fa3e84baabf91c308ecb92bba96988e259211670ec6eceda7abd522b93c00340974c0c4476b8c4e"),
                operands: if kind == U32 { WORDS } else { IDS_OF_A_ROW },
                scalar_words: 2,
                validate: |a, s, g| {
                    let ([gu, count, words, xs, ws, act, scale], [_, _]) = (a, s) else { return Err(PacketError::Job) };
                    let [f, h, slots] = [act.size[0], act.size[1], act.size[2]];
                    // (the text holds a row in fewer than 16 pairs of 128)
                    if !f.is_multiple_of(128 * PIECES) || f >= 2048 || slots > 64 || *g != SHARES {
                        return Err(PacketError::Job);
                    }
                    dense(gu, &[2 * f / PIECES, h, slots, PIECES], 2)?;
                    dense(count, &[slots], 4)?;
                    dense(words, &[slots], 4)?;
                    dense(xs, &[1, h, slots], 4)?;
                    dense(ws, &[2 * f / PIECES, ws.size[1], PIECES], 2)?;
                    dense(act, &[f, h, slots], 1)?;
                    dense(scale, &[1, h, slots], 4)
                },
            },
            scalars: &[],
            space: SHARES,
        };
    }
    Pinned {
        file: "direct_ik_act_gaudi2.o",
        spec: KernelSpec {
            text_sha384: pin("af2a3a34b5770926327ca301a83a19baf42d08fa3dd88a6a9728d533643c9877eebdb105a42a7f4e6e105662b076a76b"),
            operands: &[Input(Bf16), Input(I32), Output(Bf16)],
            scalar_words: 2,
            validate: |a, s, g| {
                let ([gu, count, act], [_, _]) = (a, s) else { return Err(PacketError::Job) };
                let [f, h, slots] = [act.size[0], act.size[1], act.size[2]];
                if !f.is_multiple_of(128 * PIECES) || slots > 64 || *g != SHARES {
                    return Err(PacketError::Job);
                }
                dense(gu, &[2 * f / PIECES, h, slots, PIECES], 2)?;
                dense(count, &[slots], 4)?;
                dense(act, &[f, h, slots], 2)
            },
        },
        scalars: &[],
        space: SHARES,
    }
}

fn combine(t: u32, fp8: bool) -> Pinned {
    if fp8 {
        return Pinned {
            file: "direct_mcomb_pieces_fp8_gaudi2.o",
            spec: KernelSpec {
                text_sha384: pin("7ee5a70bf5ef1cb25b7a46d8932861ea6049763552622a4967a9a25a36ccecad7917f86a7ac77f8ec94122d64c127f64"),
                operands: &[Input(Bf16), Input(F32), Input(Bf16), Input(I32), Input(I32), Input(F32), Output(Bf16)],
                scalar_words: 1,
                validate: |a, s, g| {
                    let ([yb, ys, ws, pos, rid, rw, out], [ROUTES]) = (a, s) else { return Err(PacketError::Job) };
                    let ([h, t], pooled) = ([out.size[0], out.size[1]], yb.size[1]);
                    if !h.is_multiple_of(128 * PIECES) || *g != row_grid(t) || pooled < ROUTES * t {
                        return Err(PacketError::Job);
                    }
                    dense(yb, &[h / PIECES, pooled, PIECES], 2)?;
                    dense(ys, &[1, pooled], 4)?;
                    dense(ws, &[h / PIECES, ws.size[1], PIECES], 2)?;
                    for ids in [pos, rid, rw] {
                        dense(ids, &[ROUTES, t], 4)?;
                    }
                    dense(out, &[h, t], 2)
                },
            },
            scalars: &[ROUTES],
            space: row_grid(t),
        };
    }
    Pinned {
        file: "direct_mcomb_pieces_gaudi2.o",
        spec: KernelSpec {
            text_sha384: pin("52c6c939d31403450dd1b24af91f06d730868e1101a57e1c2fd82475ef3d6f76f83c6ed3d1d1686e9ccca899d4fac926"),
            operands: &[Input(Bf16), Input(I32), Input(F32), Output(Bf16)],
            scalar_words: 1,
            validate: |a, s, g| {
                let ([yb, pos, rw, out], [ROUTES]) = (a, s) else { return Err(PacketError::Job) };
                let [h, t] = [out.size[0], out.size[1]];
                if !h.is_multiple_of(128 * PIECES) || *g != row_grid(t) || yb.size[1] < ROUTES * t {
                    return Err(PacketError::Job);
                }
                dense(yb, &[h / PIECES, yb.size[1], PIECES], 2)?;
                dense(pos, &[ROUTES, t], 4)?;
                dense(rw, &[ROUTES, t], 4)?;
                dense(out, &[h, t], 2)
            },
        },
        scalars: &[ROUTES],
        space: row_grid(t),
    }
}

/// Every program a pass of any width launches, with the words it publishes: what a session stages.
pub(crate) fn programs() -> Result<Vec<(Pinned, Option<U32Slice>)>> {
    let mut out = vec![PLAN, PLAN_TWO, PLAN_FOUR, COPY48, rows::plan8(), group::copier()];
    for t in WIDTHS {
        let t = t as u32;
        for fp8 in [false, true] {
            out.extend([gather(t, fp8), combine(t, fp8)]);
        }
        if t > 8 && t <= 64 {
            out.push(group::planner(t)?);
        }
    }
    out.extend(share::programs(64));
    out.extend([None, Some(I32), Some(U32)].map(activation));
    Ok(out.into_iter().map(|p| (p, published(p.file))).collect())
}

/// The programs of every pass, staged in a session.
pub(crate) struct Staged<'k> {
    texts: &'k Texts,
    bound: Bound<'k>,
}

/// The programs of every pass, read from `dir` and authenticated.
pub(crate) fn texts(dir: &Path) -> Result<Texts> {
    let mut texts = Texts::new();
    for (p, words) in programs()? {
        texts.load_pinned(p, words, dir)?;
    }
    Ok(texts)
}

/// Instruction windows [`Staged::stage`] takes.
pub(crate) fn windows() -> Result<u64> {
    let texts: BTreeSet<_> = programs()?.iter().map(|(p, _)| p.spec.text_sha384).collect();
    Ok(texts.len() as u64)
}

impl<'k> Staged<'k> {
    pub(crate) fn stage(texts: &'k Texts, s: &mut DagSession) -> Result<Self> {
        let mut staged = BTreeMap::new();
        let bound = texts.stage(|text, k| {
            let handle = match staged.get(&text) {
                Some(&h) => h,
                None => {
                    let h = s.stage_kernel(&k)?;
                    staged.insert(text, h);
                    h
                }
            };
            Ok((handle, k))
        })?;
        Ok(Self { texts, bound })
    }

    /// The device operation of a step of a pass.
    pub(crate) fn operation(&self, b: &DagBinder<'_>, step: Step) -> Result<Operation> {
        match step {
            Step::Routed(train, _) => Ok(Operation::CompactMme(train)),
            Step::Kernel(p, args, scalars) => {
                let slot = self.texts.slot(p, published(p.file)).ok_or_else(|| format!("{} is not staged", p.file))?;
                Ok(Operation::Tpc(self.bound.launch_pinned(b, slot, &args, &scalars)?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    const MINI: (u32, u32, u32) = (2304, 1152, 128);

    #[test]
    fn only_products_of_single_tile_pieces_have_a_pass() {
        assert!(Experts::new(MINI.0, MINI.1, MINI.2).is_some());
        for (h, f, n) in [(2304, 1152, 0), (2304, 1152, 257), (2048, 512, 256), (3840, 1152, 128), (2304, 1728, 128), (2304, 1100, 8)] {
            assert_eq!(Experts::new(h, f, n), None, "{h} {f} {n}");
        }
        assert!(Experts::new(MINI.0, MINI.1, MINI.2).unwrap().pass(3).is_err());
    }

    /// At every width: one route word a routed descriptor in issue order, each written by a step
    /// the product waits for; every write inside the scratch, the words or the result; the pieces
    /// of every product cover its bank and its result once.
    #[test]
    fn a_pass_lowers_at_every_width() {
        let e = Experts::new(MINI.0, MINI.1, MINI.2).unwrap();
        for (t, fp8) in WIDTHS.into_iter().flat_map(|t| [(t, false), (t, true)]) {
            let e = e.coded(fp8);
            let p = e.pass(t).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 8 << 30).unwrap();
            let mut take = |bytes: u64| arena.persistent(bytes, CACHE_LINE).unwrap();
            let storage = take(1 << 16);
            let row = 2 * u64::from(e.hidden) * t;
            let layer = Layer {
                rid: take(32 * t),
                rw: take(32 * t),
                x: take(row),
                out: take(row),
                w12: take(e.banks()[0]),
                w3: take(e.banks()[1]),
                scales: e.bank_scales().map(|s| s.map(&mut take)),
                caps: [4.0, 25.0],
                scratch: take(p.scratch()),
            };
            let steps = p.lower(&layer, storage, 76).unwrap_or_else(|e| panic!("T{t}: {e}"));
            let mut next = storage.address() + 76;
            let mut covered = 0;
            let written = |s: Span| [layer.scratch, storage, layer.out].iter().any(|o| o.contains(s));
            let writes = |i: usize, want: Span| match &steps[i].0 {
                Step::Kernel(k, args, _) => {
                    k.spec.operands.iter().zip(args).any(|(op, a)| matches!(op, Operand::Output(_)) && a.buffer.overlaps(want))
                }
                Step::Routed(..) => false,
            };
            // every tensor a kernel reads from the scratch was written by a step it waits for
            for (i, (step, after)) in steps.iter().enumerate() {
                let Step::Kernel(k, args, _) = step else { continue };
                for (op, a) in k.spec.operands.iter().zip(args) {
                    if matches!(op, Operand::Input(_)) && layer.scratch.contains(a.buffer) {
                        let mut seen: Vec<usize> = after.clone();
                        let mut at = 0;
                        while at < seen.len() {
                            seen.extend(steps[seen[at]].1.iter().copied());
                            at += 1;
                        }
                        let made = |s: &Step| match s {
                            Step::Routed(train, _) => train.c().overlaps(a.buffer),
                            Step::Kernel(k, args, _) => {
                                k.spec.operands.iter().zip(args).any(|(op, o)| matches!(op, Operand::Output(_)) && o.buffer.overlaps(a.buffer))
                            }
                        };
                        assert!(seen.iter().any(|&j| made(&steps[j].0)), "T{t} step {i}");
                    }
                }
            }
            for (i, (step, after)) in steps.iter().enumerate() {
                assert!(after.iter().all(|&a| a < i), "T{t} step {i}");
                match step {
                    Step::Routed(train, n) => {
                        assert_eq!((train.routes().address(), train.routes().bytes()), (next, 4 * u64::from(*n)), "T{t}");
                        next += train.routes().bytes();
                        covered += train.c().bytes();
                        assert!(written(train.c()) && after.iter().any(|&a| writes(a, train.routes())), "T{t} step {i}");
                    }
                    Step::Kernel(k, args, _) => {
                        for (op, a) in k.spec.operands.iter().zip(args) {
                            assert!(matches!(op, Operand::Input(_)) || written(a.buffer), "T{t} step {i}");
                        }
                    }
                }
            }
            assert_eq!(next, storage.address() + 76 + 4 * u64::from(p.descriptors()), "T{t}");
            assert_eq!(steps.len(), p.steps(), "T{t}");
            let [slots, height, lists] = p.shape();
            assert_eq!(covered, slots * height * lists * 2 * u64::from(2 * e.inter + e.hidden), "T{t}");
            assert!(slots * lists * height >= 8 * t);
            assert!(p.lower(&layer, storage, 77).is_err());
            // a layer of the other format has no pass here
            assert!(e.coded(!fp8).pass(t).unwrap().lower(&layer, storage, 76).is_err());
        }
    }

    #[test]
    fn a_run_accounts_for_every_descriptor() {
        let e = Experts::new(MINI.0, MINI.1, MINI.2).unwrap();
        let one = e.pass(1).unwrap();
        assert_eq!(one.descriptors(), 48);
        assert!(one.ran(48, 48 * 48, 0) && !one.ran(48, 48 * 48 - 6, 6) && !one.ran(48, 48 * 48 - 1, 1) && one.ran(0, 0, 0));
        let eight = e.pass(8).unwrap();
        assert!(eight.ran(1, 6 * 8, 6 * 56) && eight.ran(1, 6 * 64, 0) && !eight.ran(1, 6 * 7, 6 * 57));
        let wide = e.pass(1024).unwrap();
        let n = u64::from(wide.descriptors());
        assert!(wide.ran(1, 6 * 200, n - 6 * 200) && !wide.ran(1, 6 * 127, n - 6 * 127) && !wide.ran(1, 6 * 200, n - 6 * 200 - 1));
    }
}

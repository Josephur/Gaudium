//! The routed experts of a Direct program, shared by the Direct model families: the size of a
//! pass, the node of the step graph that stands for it, and the programs it lowers to.
//!
//! A caller gives a pass its rows, routes, expert banks and result, one scratch span and its place
//! in the step's route table, and gets the steps back in issue order. What the pass keeps in its
//! scratch and how its kernels are bound is this module's own ([`rows`] up to eight rows,
//! [`group`] above).
use crate::engine::direct_abi::{pin, Build, Pinned};
use crate::model_spec::ModelSpec;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::CompactTrain,
    tpc::{Tensor, U32Slice},
};

pub(crate) mod group;
pub(crate) mod pieces;
pub(crate) mod reports;
pub(crate) mod routes;
pub(crate) mod rows;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The node. Inputs: the rows, the route ids and weights, the shared expert's output, the banks
/// `EW12` and `EW3` and, for FP8 banks, the scales of each. Outputs: the sum, and the scratch.
pub(crate) const NODE: &str = "direct_moe_experts";

/// How a pass packs its routed rows: how many one expert slot holds and how many slots one list
/// has. Its own choice, not a property of the pass's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotShape {
    rows: u64,
    per_list: u64,
}

impl SlotShape {
    /// Slots of eight rows, as every step of up to 64 rows takes them.
    pub(crate) const SMALL: Self = Self { rows: 8, per_list: 64 };
    /// Slots of 64 rows, for prompt steps above 64 rows.
    pub(crate) const TALL: Self = Self { rows: 64, per_list: 64 };

    /// A shape the grouping programs and the list descriptors serve.
    // TODO(rusty-bends-overhaul): rows is a power of two of at most 64 (the SDK takes up to 128), so firmware
    // never clips a slot below what the grouping program put in it, and a list has the 64 words
    // that one descriptor list of both expert products reads.
    pub(crate) const fn new(rows: u64, per_list: u64) -> Option<Self> {
        if matches!(rows, 8 | 32 | 64) && per_list == 64 { Some(Self { rows, per_list }) } else { None }
    }

    /// The shape a pass of `t` rows takes unless its caller picks one.
    ///
    /// Every slot reads its expert's whole matrix pair, so a pass costs by the slot and not by the
    /// row. A wide prompt tile gives a popular expert far more than eight rows. A product of 64
    /// rows is still one MME tile, and firmware clips it to the slot's own count.
    pub(crate) const fn of_rows(t: u64) -> Self {
        if t > 64 { Self::TALL } else { Self::SMALL }
    }

    /// Rows of one slot.
    pub(crate) const fn rows(self) -> u64 {
        self.rows
    }

    /// Slots of one list.
    pub(crate) const fn per_list(self) -> u64 {
        self.per_list
    }

    /// Slot rows of one list.
    pub(crate) const fn list_rows(self) -> u64 {
        self.rows * self.per_list
    }
}

/// The size of one pass over a step's rows: `rows` rows with `routes` routes each to `experts`
/// experts, collected into lists of `slots`.
///
/// The rows are the pass's own: a step may run its experts over more rows at once than its
/// attention or recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pass {
    pub rows: u64,
    pub routes: u64,
    pub experts: u64,
    pub slots: SlotShape,
}

impl Pass {
    /// The fewest and the most slots the first `rows` rows of the pass open. The first slot of each expert
    /// in use costs one route, each further one a full slot of them.
    // TODO(rusty-bends-overhaul): N routes to at least `routes` experts, in slots of c rows, fill between
    // max(routes, ceil(N / c)) and D + floor((N - D) / c) slots. That never falls as D grows, so over all
    // route tables its maximum is at D = min(experts, N).
    const fn bounds(self, rows: u64) -> [u64; 2] {
        let n = self.routes * rows;
        let d = if n < self.experts { n } else { self.experts };
        let full = n.div_ceil(self.slots.rows);
        [if self.routes > full { self.routes } else { full }, d + (n - d) / self.slots.rows]
    }

    /// Most slots the pass can open.
    pub(crate) const fn slots(self) -> u64 {
        self.bounds(self.rows)[1]
    }

    /// Whole lists that hold them.
    pub(crate) const fn lists(self) -> u64 {
        self.slots().div_ceil(self.slots.per_list)
    }

    /// Slot rows of all lists.
    pub(crate) const fn pooled_rows(self) -> u64 {
        self.lists() * self.slots.list_rows()
    }

    /// Route words of both expert products: one for each of their descriptors.
    pub(crate) const fn route_words(self) -> u64 {
        if self.rows <= 8 { 16 * self.rows } else { 2 * self.slots.per_list * self.lists() }
    }

    /// Whether the descriptors the firmware took from their route words and those it skipped fit
    /// `passes` passes like this one: every descriptor is one or the other, both products use the
    /// same slots, and no route table fills fewer slots than its routes need or more than
    /// [`Self::slots`].
    pub(crate) fn ran(self, passes: u64, patched: u64, skipped: u64) -> bool {
        self.ran_padded(passes, (0, 0), patched, skipped)
    }

    /// [`Self::ran`] where the first number of `trimmed` is how many of the passes route only as many
    /// rows as the second says ([`group::t64_route_trim`]); the others route their padding too.
    // TODO(rusty-bends-overhaul): the bounds of a step are the sums of those of its passes, and a pass
    // counts as trimmed exactly when its grouping program leaves the padding out.
    pub(crate) fn ran_padded(self, passes: u64, trimmed: (u64, usize), patched: u64, skipped: u64) -> bool {
        let (trimmed, [few, many]) = match trimmed {
            (0, _) => (0, [0, 0]),
            // (only a tile of 64 rows leaves padding out)
            (n, rows) if self.rows == 64 && (1..=64).contains(&rows) => (n, self.bounds(rows as u64)),
            _ => return false,
        };
        let [least, most] = self.bounds(self.rows);
        let Some(whole) = passes.checked_sub(trimmed) else { return false };
        patched + skipped == passes * self.route_words()
            && patched.is_multiple_of(2)
            && (2 * (whole * least + trimmed * few)..=2 * (whole * most + trimmed * many)).contains(&patched)
    }

    /// Bytes of the lines a pass publishes its slot words to before they reach the route table
    /// (none up to four rows), and above 64 rows of the tables its grouping counts in.
    pub(crate) const fn line_bytes(self) -> u64 {
        match self.rows {
            0..=4 => 0,
            5..=8 => rows::WORDS_BYTES,
            9..=64 => 512 * self.lists(),
            _ => 512 * self.lists() + group::share::tables(self.experts),
        }
    }

    /// The tensors the pass keeps for itself and the bytes of each, for BF16 or FP8 banks.
    // TODO(rusty-bends-overhaul): these are all the tensors the programs of the pass bind beside
    // those of [`Layer`], each with exactly the bytes they bind.
    pub(crate) fn parts(self, fp8: bool) -> Vec<(Part, u64)> {
        // (one list up to eight rows, of slots as high as the step has rows)
        let small = self.rows <= 8;
        let (lists, slots) = if small { (1, 8 * self.rows) } else { (self.lists(), self.slots.per_list) };
        let list = slots * if small { self.rows } else { self.slots.rows };
        let pooled = lists * list;
        let code = if fp8 { 1 } else { 2 };
        let mut out = vec![(Part::Input, code * HIDDEN * pooled), (Part::Output, 2 * HIDDEN * pooled)];
        for n in 0..lists {
            out.extend([(Part::GateUp(n), 4 * INTER * list), (Part::Activation(n), code * INTER * list)]);
        }
        out.extend([(Part::Places, 4 * self.routes * self.rows), (Part::Counts, 4 * slots * lists)]);
        if fp8 {
            out.extend([(Part::InputScales, 4 * pooled), (Part::ActivationScales, 4 * pooled)]);
            if matches!(self.rows, 2..=4) {
                out.push((Part::Words, rows::WORDS_BYTES));
            }
        }
        out
    }

    /// Bytes of a scratch that [`Buffers::cut`] parts.
    pub(crate) fn scratch(self, fp8: bool) -> u64 {
        self.parts(fp8).iter().map(|p| p.1.next_multiple_of(CACHE_LINE)).sum()
    }

    /// The names of the steps [`lower`] gives, in their order.
    pub(crate) fn labels(self, fp8: bool) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        if self.rows > 8 {
            if self.rows > 64 {
                out.extend(["count", "sum"].map(Into::into));
            }
            out.extend(["group", "gather"].map(Into::into));
            for turn in 0..=self.lists() {
                if turn < self.lists() {
                    out.extend(["pa", "W12"].map(|s| format!("{turn}_{s}")));
                }
                if let Some(n) = turn.checked_sub(1) {
                    out.extend(["swiglu", "pb", "W3"].map(|s| format!("{n}_{s}")));
                }
            }
            out.push("combine".into());
        } else {
            // (the publisher of one row gathers it too, and above four rows a copy publishes the words of the second product)
            let gather = if self.rows > 1 { Some("gather") } else { None };
            let copy = if self.line_bytes() > 0 { Some("copy") } else { None };
            out.extend(["plan"].into_iter().chain(gather).chain(copy).chain(["W12", "swiglu", "W3", "combine"]).map(|s| format!("0_{s}")));
        }
        out
    }

    /// The places of the two products of list `n` among all products of the pass as it issues them:
    /// the first of a list goes before the second of the list before it, so that the matrix engines
    /// work while the vector cores run that list's activation.
    // TODO(rusty-bends-overhaul): over all lists these are 0..2 * lists, each once.
    pub(crate) const fn products(self, n: u64) -> [u64; 2] {
        [(2 * n).saturating_sub(1), if n + 1 < self.lists() { 2 * n + 2 } else { 2 * n + 1 }]
    }
}

/// The steps of a pass that each of them follows, by their places in its `labels`
/// ([`Pass::labels`]); the first follows what is before the pass. `None` for a pass of up to four
/// rows, whose steps run one after another.
// TODO(rusty-bends-overhaul): a step follows every step whose result it reads, and a product the
// publication of its words; the last step follows all others.
pub(crate) fn waits(labels: &[&str]) -> Option<Vec<Vec<usize>>> {
    if *labels.get(2)? == "0_copy" {
        // The first product does not wait for the words of the second one.
        return Some([&[][..], &[0], &[0], &[1], &[3], &[2, 4], &[5]].map(<[usize]>::to_vec).into());
    }
    if !matches!(labels.first(), Some(&"group" | &"count")) {
        return None;
    }
    let at = |name: &str| labels.iter().position(|l| *l == name);
    let copy = |l: &&str| l.ends_with("_pa") || l.ends_with("_pb");
    let of = |(i, label): (usize, &&str)| {
        let names = match label.split_once('_') {
            // Two copies may share a cache line, so each follows the one whose words lie before its own.
            Some(_) if copy(label) => vec![labels[..i].iter().rev().find(|l| copy(l)).unwrap_or(&"group").to_string()],
            Some((n, "W12")) => vec!["gather".into(), format!("{n}_pa")],
            Some((n, "swiglu")) => vec![format!("{n}_W12")],
            Some((n, "W3")) => vec![format!("{n}_swiglu"), format!("{n}_pb")],
            _ if *label == "combine" => labels.iter().filter(|l| l.ends_with("_W3")).map(|l| l.to_string()).collect(),
            _ if i == 0 => vec![],
            _ if matches!(*label, "sum" | "group") => vec![labels[i - 1].to_string()],
            _ => vec!["group".to_string()],
        };
        names.iter().map(|n| at(n)).collect()
    };
    labels.iter().enumerate().map(of).collect()
}

/// Channels of a row, and inside an expert, that the programs are written for.
const HIDDEN: u64 = 2048;
const INTER: u64 = 512;

/// A tensor that a pass keeps for itself. A slot row is one row of one expert slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    /// The slot row of every route.
    Places,
    /// The rows in use of every slot.
    Counts,
    /// The input of every slot row, and with FP8 banks its scale.
    Input,
    InputScales,
    /// Of one list: both halves of the first product, and their activation.
    GateUp(u64),
    Activation(u64),
    /// With FP8 banks, the scale of every slot row of the activation.
    ActivationScales,
    /// The result of every slot row.
    Output,
    /// With FP8 banks and two to eight rows, the activation's own copy of the slot words.
    Words,
}

/// The memory of [`Pass::parts`].
#[derive(Clone, Debug)]
pub(crate) struct Buffers(Vec<(Part, Span)>);

impl Buffers {
    /// Takes each part from the first bytes of the span `find` has for it.
    pub(crate) fn find(pass: Pass, fp8: bool, mut find: impl FnMut(Part) -> Result<Span>) -> Result<Self> {
        let part = |(part, bytes)| Ok((part, find(part)?.subspan(0, bytes)?));
        pass.parts(fp8).into_iter().map(part).collect::<Result<_>>().map(Self)
    }

    /// Cuts the parts from one span of [`Pass::scratch`] bytes, which a step may use again once the
    /// pass is over.
    // TODO(rusty-bends-overhaul): the parts are disjoint, inside `scratch` and start at cache lines.
    // (for the models whose graphs hold the pass as one node; Qwen4's name every tensor of it)
    pub(crate) fn cut(pass: Pass, fp8: bool, scratch: Span) -> Result<Self> {
        if !scratch.address().is_multiple_of(CACHE_LINE) {
            return Err("unaligned expert scratch".into());
        }
        let mut at = 0;
        let mut out = vec![];
        for (part, bytes) in pass.parts(fp8) {
            out.push((part, scratch.subspan(at, bytes)?));
            at += bytes.next_multiple_of(CACHE_LINE);
        }
        Ok(Self(out))
    }

    fn get(&self, part: Part) -> Result<Span> {
        let found = self.0.iter().find(|p| p.0 == part);
        Ok(found.ok_or_else(|| format!("no expert tensor {part:?}"))?.1)
    }
}

/// What the pass of one layer reads and writes.
pub(crate) struct Layer {
    /// Ids and FP32 weights of the routes.
    pub rid: Span,
    pub rw: Span,
    /// The rows, the shared expert's output that the result adds, and the result.
    pub x: Span,
    pub add: Span,
    pub out: Span,
    /// The banks of both expert products and, for FP8 codes, the scales of their channels.
    pub w12: Span,
    pub w3: Span,
    pub scales: Option<[Span; 2]>,
    /// The step's row control, whose top byte counts its real rows, for a pass that leaves out the
    /// padded ones ([`group::t64_route_trim`]): BF16 banks and 64 rows only.
    pub real_rows: Option<Span>,
    /// The step's token lines ([`ROW_LINE`] words a row), for a pass of up to 64 rows in which a row
    /// may take the routes of another ([`routes_from`]).
    pub rows_from: Option<Span>,
    pub own: Buffers,
    /// [`Pass::line_bytes`] bytes of the pass alone.
    pub lines: Option<Span>,
}

/// Words of a row's token line: its id, and the word of [`routes_from`].
pub(crate) const ROW_LINE: u32 = 32;

/// For every row of a step, the second word of its token line, from `live`: which rows have a result
/// that is read.
///
/// A slot of the pass reads its expert's matrices however few rows it holds, so a row that nobody
/// reads costs as much as any other while it goes to experts of its own. It takes the routes of a
/// live row instead, and those fill up the slots that the live rows opened. The rows are dealt out in
/// turn, so no live row's experts get a second slot before all have more rows.
///
/// Zero keeps the row's own routes, as in the lines of a step that knows nothing of this.
// TODO(rusty-bends-overhaul): a live row keeps its own routes, and a dead one takes those of a live
// row while there is one.
pub(crate) fn routes_from(live: &[bool]) -> Vec<u32> {
    let rows: Vec<u32> = (1..).zip(live).filter(|(_, live)| **live).map(|(row, _)| row).collect();
    let mut turn = rows.iter().copied().cycle();
    live.iter().map(|&live| if live { 0 } else { turn.next().unwrap_or(0) }).collect()
}

/// One operation of a pass.
pub(crate) enum Step {
    /// A program, its operands and scalars.
    Kernel(Pinned, Vec<Tensor>, Vec<u32>),
    /// An expert product and its descriptors.
    Routed(CompactTrain, u32),
}

impl Step {
    /// A checked launch of `p`. The programs that address single slot words take the coordinate
    /// `word` of their first one, all others their own scalars.
    pub(crate) fn kernel(p: Pinned, args: Vec<Tensor>, word: Option<u32>) -> Result<Self> {
        let scalars = match (addresses_words(p.file), word) {
            (true, Some(word)) => vec![word],
            (false, None) => p.scalars.to_vec(),
            _ => return Err("invalid route publication".into()),
        };
        (p.spec.validate)(&args, &scalars, &p.space).map_err(|e| {
            let views: Vec<_> = args.iter().map(|a| (&a.size, a.buffer.bytes())).collect();
            format!("{}: {e}, tensors={views:?}", p.file)
        })?;
        Ok(Self::Kernel(p, args, scalars))
    }

    /// A checked launch of `p` with scalars of its caller.
    fn scaled(p: Pinned, args: Vec<Tensor>, scalars: Vec<u32>) -> Result<Self> {
        (p.spec.validate)(&args, &scalars, &p.space).map_err(|e| format!("{}: {e}", p.file))?;
        Ok(Self::Kernel(p, args, scalars))
    }
}

/// The builds that a pass of more than 64 rows launches in place of the ordinary objects.
pub(crate) const WIDE_BUILDS: &[Build] = &[
    (
        rows::SWIGLU_FP8,
        WIDE_SWIGLU_FP8,
        pin("314907ec022695b243cd30726747d1dcda5fa6743c88f9f67418b0b3eedf11eb804da051426d942f8ad25318c603c91a"),
    ),
    (
        rows::COMB_FP8,
        "moe_wave_combp_fp8_gaudi2.o",
        pin("59d674fe9f7f6a3a5d46bf00544d91b00e364c2ebc093bc90a11bd3d5af8f05d24836cd68d4869d37c45f43e076a1af1"),
    ),
    (
        rows::SWIGLU,
        "moe_wave_swiglup_gaudi2.o",
        pin("3adf6eda1059154d670dd1b7d7c13bb1b154a3cb746bdd747a6b828ca90899af964ca720f554dc51f62634f8b59227fa"),
    ),
];
const WIDE_SWIGLU_FP8: &str = "direct_swiglup_fp8_gaudi2.o";

/// Whether the scalar of a program is the coordinate of a slot word.
fn addresses_words(file: &str) -> bool {
    rows::publishes(file) || file == rows::COPY || pieces::published(file).is_some() || matches!(file, rows::SWIGLU_FP8 | rows::SWIGLU_ROWS_FP8 | WIDE_SWIGLU_FP8)
}

/// The slot words that a publishing program writes in a step whose rows, or the first eight of
/// them, are `width`: its object is authenticated by them. `None` for any other program.
pub(crate) fn published(file: &str, width: rows::Rows) -> Result<Option<U32Slice>> {
    Ok(match file {
        group::COPY => Some(group::SLICE),
        rows::COPY => Some(rows::copied(width).ok_or("a copy for a step whose words one launch writes")?),
        _ if !rows::publishes(file) => None,
        _ if !rows::publishes_for(file, width) => return Err("wrong publisher width".into()),
        _ => Some(width.slice()),
    })
}

/// The steps of a pass whose first descriptor takes the route word at byte `offset` of `storage`.
// TODO(rusty-bends-overhaul): the steps issue exactly `route_words` descriptors, whose words are
// the ones the pass publishes from `offset` on.
pub(crate) fn lower(pass: Pass, layer: &Layer, storage: Span, offset: u64) -> Result<Vec<Step>> {
    let line_bytes = layer.lines.map_or(0, |l| l.bytes());
    if line_bytes != pass.line_bytes() || (pass.routes, pass.experts) != (8, 256) {
        return Err(format!("expert lines of {line_bytes} bytes for {pass:?}").into());
    }
    if pass.rows > 8 { group::lower(pass, layer, storage, offset) } else { rows::steps(pass, layer, storage, offset) }
}

/// The pass over all `t` rows of a step.
pub(crate) fn pass(spec: &ModelSpec, t: u64) -> Pass {
    Pass { rows: t, routes: spec.experts_per_tok, experts: spec.n_experts, slots: SlotShape::of_rows(t) }
}

/// Appends the experts' node over `h2` with the routes `rid`, `rw`, adding the shared expert `mo`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append(gb: &mut GraphBuilder, spec: &ModelSpec, h2: TensorId, rid: TensorId, rw: TensorId, mo: TensorId, wpfx: &str, lpfx: &str, t: u64) -> TensorId {
    let (hidden, inter, experts) = (spec.hidden, spec.moe_intermediate, spec.n_experts);
    let fp8 = spec.has_fp8_moe();
    let element = if fp8 { SynDataType::Fp8_143 } else { SynDataType::Bf16 };
    let mut inputs = vec![h2, rid, rw, mo];
    inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}EW12"), element, &[hidden, 2 * inter, experts]));
    inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}EW3"), element, &[inter, hidden, experts]));
    if fp8 {
        for (name, n) in [("EW12_scale", 2 * inter), ("EW3_scale", hidden)] {
            inputs.push(gb.get_or_add_persistent_tensor(format!("{wpfx}{name}"), SynDataType::Float, &[n, experts]));
        }
    }
    let sum = gb.add_persistent_tensor(format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hidden, t]);
    let pass = pass(spec, t);
    let words = (pass.scratch(fp8) + pass.line_bytes()) / 4;
    let scratch = gb.add_persistent_tensor(format!("{lpfx}experts"), SynDataType::Int32, &[words]);
    gb.add_node(NODE, format!("{lpfx}experts"), &inputs, &[sum, scratch], &[]);
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::{arena::Arena, tpc::Operand};

    fn of(rows: u64, slot_rows: u64) -> Pass {
        Pass { rows, routes: 8, experts: 256, slots: SlotShape::new(slot_rows, 64).unwrap() }
    }

    /// No route table needs more slots than the pass has.
    #[test]
    fn a_pass_holds_every_route_table() {
        // the most uneven table of each number of experts in use: one route each, the rest in one
        for (rows, slot_rows) in [(1, 8), (16, 8), (64, 8), (512, 32), (2048, 32), (128, 64), (512, 64), (2048, 64)] {
            let p = of(rows, slot_rows);
            let n = 8 * rows;
            let worst = (1..=n.min(256)).map(|d| d - 1 + (n - d + 1).div_ceil(slot_rows)).max().unwrap();
            assert!(worst <= p.slots() && p.slots() <= 64 * p.lists(), "{p:?}: {worst}");
        }
    }

    #[test]
    fn a_row_that_nobody_reads_takes_the_routes_of_one_that_is_read() {
        assert_eq!(routes_from(&[true; 4]), [0; 4]);
        assert_eq!(routes_from(&[false; 4]), [0; 4]);
        assert_eq!(routes_from(&[true, false, false, true, false, false, true, false]), [0, 1, 4, 0, 7, 1, 0, 4]);
        for mask in 1u32..1 << 8 {
            let live: Vec<bool> = (0..8).map(|i| mask >> i & 1 == 1).collect();
            for (row, from) in routes_from(&live).into_iter().enumerate() {
                assert_eq!(live[row], from == 0, "{mask:b}");
                assert!(from == 0 || live[from as usize - 1], "{mask:b}");
            }
        }
    }

    #[test]
    fn a_run_accounts_for_every_descriptor() {
        // four passes of a 256-row prompt tile, as the card reported them
        let p = Pass { rows: 256, routes: 8, experts: 256, slots: SlotShape::of_rows(256) };
        assert_eq!((4 * p.route_words(), p.slots()), (2560, 284));
        assert!(p.ran(4, 1428, 1132));
        assert!(!p.ran(4, 1428, 1131) && !p.ran(4, 1427, 1133) && !p.ran(3, 1428, 1132));
        assert!(p.ran(4, 8 * 32, 2560 - 8 * 32) && !p.ran(4, 8 * 32 - 2, 2562 - 8 * 32));
        assert!(p.ran(4, 8 * 284, 2560 - 8 * 284) && !p.ran(4, 8 * 284 + 2, 2558 - 8 * 284));
        // one row opens eight slots, no fewer and no more
        let one = Pass { rows: 1, slots: SlotShape::of_rows(1), ..p };
        assert!(one.ran(10, 160, 0) && !one.ran(10, 158, 2) && !one.ran(10, 0, 160));
        assert!(p.ran(0, 0, 0) && !p.ran(0, 2, 0));
    }

    #[test]
    fn only_shapes_with_programs_exist() {
        for (rows, per_list) in [(0, 64), (16, 64), (33, 64), (128, 64), (64, 32), (64, 128)] {
            assert_eq!(SlotShape::new(rows, per_list), None, "{rows} x {per_list}");
        }
        assert_eq!([1, 64, 128, 2048].map(|t| SlotShape::of_rows(t).rows()), [8, 8, 64, 64]);
    }

    /// The parts of a scratch are disjoint and fill it, at every width and in either precision.
    #[test]
    fn a_pass_parts_its_whole_scratch() {
        let arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap().backing();
        for t in [1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256, 512, 1024, 2048] {
            for fp8 in [false, true] {
                let p = Pass { rows: t, routes: 8, experts: 256, slots: SlotShape::of_rows(t) };
                let bytes = p.scratch(fp8);
                let own = Buffers::cut(p, fp8, arena.subspan(128, bytes).unwrap()).unwrap();
                let mut at = arena.address() + 128;
                for ((part, span), (want, len)) in own.0.iter().zip(p.parts(fp8)) {
                    assert_eq!((*part, span.address(), span.bytes()), (want, at, len), "T{t} fp8={fp8}");
                    at += len.next_multiple_of(CACHE_LINE);
                }
                assert_eq!(at, arena.address() + 128 + bytes);
                assert!(Buffers::cut(p, fp8, arena.subspan(128, bytes - 128).unwrap()).is_err());
                assert!(Buffers::cut(p, fp8, arena.subspan(4, bytes).unwrap()).is_err());
            }
        }
        // an input and an output row, both halves of the first product and their activation
        let rows = 64 * 5 * 64;
        assert_eq!(of(512, 64).scratch(false), rows * (4096 + 4096 + 2048 + 1024) + 4 * 8 * 512 + 4 * 64 * 5);
        assert_eq!(of(512, 64).scratch(true), rows * (2048 + 4 + 4096 + 2048 + 512 + 4) + 4 * 8 * 512 + 4 * 64 * 5);
    }

    /// Every step reaches, through the steps it follows, each earlier one that wrote what it reads
    /// or writes or read what it writes, a copy of words each earlier copy, and the last step all.
    fn follows_what_it_reads(steps: &[Step], after: &[Vec<usize>]) {
        let views = |s: &Step| -> Vec<(Span, bool)> {
            match s {
                Step::Routed(t, _) => vec![(t.a(), false), (t.b(), false), (t.routes(), false), (t.c(), true)],
                // (a copy's view starts at the cache line of its first word)
                Step::Kernel(k, args, at) if matches!(k.file, group::COPY | rows::COPY) => {
                    vec![(args[0].buffer, false), (args[1].buffer.subspan(4 * u64::from(at[0]), args[0].buffer.bytes()).unwrap(), true)]
                }
                Step::Kernel(k, args, _) => args.iter().zip(k.spec.operands).map(|(a, o)| (a.buffer, matches!(o, Operand::Output(_)))).collect(),
            }
        };
        let mut reach: Vec<std::collections::BTreeSet<usize>> = vec![];
        for (i, before) in after.iter().enumerate() {
            assert!(before.iter().all(|&j| j < i));
            let mine = before.iter().flat_map(|&j| reach[j].iter().copied().chain([j])).collect::<std::collections::BTreeSet<_>>();
            for j in 0..i {
                let meet = views(&steps[i]).iter().any(|(a, w)| views(&steps[j]).iter().any(|(b, v)| (*w || *v) && a.overlaps(*b)));
                let copies = [i, j].iter().all(|&s| matches!(&steps[s], Step::Kernel(k, ..) if k.file == group::COPY));
                assert!(!(meet || copies) || mine.contains(&j), "step {i} does not follow {j}");
            }
            reach.push(mine);
        }
        assert_eq!(reach.last().unwrap().len(), steps.len() - 1);
    }

    /// The matrix engines have the next list's first product while a list's activation runs.
    #[test]
    fn a_list_starts_before_the_one_before_it_ends() {
        for t in [16, 64, 128, 512, 2048] {
            let p = Pass { rows: t, routes: 8, experts: 256, slots: SlotShape::of_rows(t) };
            let products: Vec<_> = p.labels(true).into_iter().filter(|l| l.ends_with("W12") || l.ends_with("W3")).collect();
            for n in 0..p.lists() {
                let [first, second] = p.products(n).map(|at| products[at as usize].clone());
                assert_eq!([first, second], [format!("{n}_W12"), format!("{n}_W3")]);
                assert_eq!(p.products(n)[1] - p.products(n)[0], if p.lists() == 1 { 1 } else if n == 0 || n + 1 == p.lists() { 2 } else { 3 });
            }
        }
    }

    /// A pass lowers from one scratch at every width it serves, in either precision: its steps are
    /// the named ones, issue one descriptor a route word, write nothing but the scratch, the lines,
    /// the words and the result, and no two operands of the layer may be the same memory.
    #[test]
    fn a_pass_lowers_from_one_scratch_at_every_width() {
        for t in [1u64, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32, 40, 48, 56, 64, 128, 256, 512, 1024, 2048] {
            // (these are the rows of lanes, whose programs all read whose routes a row takes)
            let lanes = matches!(t, 5..=7 | 24 | 40 | 48 | 56);
            for fp8 in [false, true] {
                let p = Pass { rows: t, routes: 8, experts: 256, slots: SlotShape::of_rows(t) };
                let mut arena = Arena::hbm(0x1001_6000_0000_0000, 4 << 30).unwrap();
                let mut take = |bytes: u64| arena.persistent(bytes, CACHE_LINE).unwrap();
                let code = if fp8 { 1 } else { 2 };
                let (scratch, storage) = (take(p.scratch(fp8)), take(16384));
                let mut layer = Layer {
                    rid: take(32 * t),
                    rw: take(32 * t),
                    x: take(4096 * t),
                    add: take(4096 * t),
                    out: take(4096 * t),
                    w12: take(code * (256 << 21)),
                    w3: take(code * (256 << 20)),
                    scales: fp8.then(|| [take(4 << 18), take(8 << 18)]),
                    real_rows: None,
                    rows_from: None,
                    own: Buffers::cut(p, fp8, scratch).unwrap(),
                    lines: (p.line_bytes() > 0).then(|| take(p.line_bytes())),
                };
                let from = lanes.then(|| take(CACHE_LINE * t));
                assert_eq!(lower(p, &layer, storage, 76).is_err(), lanes, "T{t} fp8={fp8}");
                layer.rows_from = from;
                let steps = lower(p, &layer, storage, 76).unwrap_or_else(|e| panic!("T{t} fp8={fp8}: {e}"));
                let labels = p.labels(fp8);
                assert_eq!(steps.len(), labels.len(), "T{t} fp8={fp8}");
                let after = waits(&labels.iter().map(String::as_str).collect::<Vec<_>>());
                assert_eq!(after.is_some(), t > 4);
                if let Some(after) = after {
                    follows_what_it_reads(&steps, &after);
                }
                let mut routed = storage.address() + 76;
                let written = |s: Span| [Some(scratch), Some(storage), Some(layer.out), layer.lines].iter().flatten().any(|o| o.contains(s));
                for (step, label) in steps.iter().zip(p.labels(fp8)) {
                    match step {
                        Step::Routed(train, n) => {
                            assert!(label.ends_with("W12") || label.ends_with("W3"), "{label}");
                            assert!(written(train.c()) && train.routes().bytes() == 4 * u64::from(*n));
                            // (the lists alternate between the products, each with the next words)
                            assert_eq!(train.routes().address(), routed, "{label}");
                            routed += train.routes().bytes();
                        }
                        Step::Kernel(k, args, _) => {
                            for (op, a) in k.spec.operands.iter().zip(args) {
                                assert!(matches!(op, Operand::Input(_)) || written(a.buffer), "{label} of T{t}");
                            }
                        }
                    }
                }
                assert_eq!(routed, storage.address() + 76 + 4 * p.route_words(), "T{t} fp8={fp8}");
                // where a row may take the routes of another, every publisher reads the token lines last
                layer.rows_from = Some(take(CACHE_LINE * t));
                match lower(p, &layer, storage, 76) {
                    Ok(from) => {
                        assert!(t <= 64 && from.len() == steps.len(), "T{t} fp8={fp8}");
                        let reads = |s: &Step| matches!(s, Step::Kernel(k, args, _) if (rows::publishes(k.file) || matches!(k.file, group::GROUP_FROM | group::GROUP56_FROM)) && args.last().unwrap().buffer == layer.rows_from.unwrap());
                        assert_eq!(from.iter().filter(|s| reads(s)).count(), u64::from(t > 1) as usize);
                    }
                    Err(e) => assert!(t > 64, "T{t} fp8={fp8}: {e}"),
                }
                layer.rows_from = from;
                // the other precision's tensors, lines of another width and other routes are refused
                let mut other = p;
                other.routes = 4;
                assert!(lower(other, &layer, storage, 76).is_err());
                let own = std::mem::replace(&mut layer.own, Buffers::cut(p, !fp8, take(p.scratch(!fp8))).unwrap());
                assert!(lower(p, &layer, storage, 76).is_err(), "T{t} fp8={fp8}");
                layer.own = own;
                layer.lines = if layer.lines.is_some() { None } else { Some(take(rows::WORDS_BYTES)) };
                assert!(lower(p, &layer, storage, 76).is_err(), "T{t} fp8={fp8}");
            }
        }
    }
}

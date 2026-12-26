//! The attention of the narrow steps in groups of eight positions.
//!
//! A prompt step near the start of the context reads the K/V cache where it lies ([`in_place`]). The
//! matrix engine adds eight products a step in the order of the positions, so a narrow step that
//! copies the values its rows picked gives the same bits only if every step of eight holds what a step
//! over the cache holds. For a row below the position the prompt tiles read in place
//! ([`super::super::planner::RowsPlan::group`]) the copy therefore takes whole groups of eight values
//! in their order, with the probability 0 at the places the row did not pick, and the softmax adds its
//! terms so that their order does not matter. No order changes a score, so the keys lie packed. Rows from that position on are copied and added as in every
//! gathering step. The choice hangs on the position of the row alone, so the lanes of one step may lie
//! on both sides of it: each has its own attention, with its own cursor.
//!
//! The copy lays the values of a row's two heads side by side, so one product of sixteen query heads
//! by 512 columns takes both. Two products of 256 columns took twice as long: each used half the
//! width of a matrix engine and read as many rows. Every head's half of the wide sums is the sum its
//! own product gave, since a column adds its own numbers alone.
use super::*;
use super::super::{planner::{BUDGET, RATIO}, values};
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
    },
};
use g2cf_mme_desc::BLayout;

type Check = fn(&[Tensor], &[u32], &IndexSpace) -> std::result::Result<(), PacketError>;
/// The block selection that also counts, beside every word of picked blocks, the blocks and groups of
/// the words before it: for any context, and for rows of up to [`SHORT`] positions, whose text is half
/// as long. A text above 32 KiB takes twice as long to fetch, at every launch.
const SELECT: (&str, [u8; 48]) = ("qsa_selectr_gaudi2.o", abi::pin("bb34a4dc38052b3b21b64e74cd75c610b24ff0da1ea73c527022d8c80323367ccaffe88babdfbdfaee3144b5a89c8180"));
const SELECT_SHORT: (&str, [u8; 48]) = ("qsa_selectrs_gaudi2.o", abi::pin("f647cc3fb9d2efa52d29c869fec8b36ada928c70c5b5d38f222cbdf460c0dc14f8ab25cea730316b060d715488747057"));
const SHORT: u64 = 65_536 * RATIO;
/// The copy of both, with the map from the packed keys to the groups of the values.
const COPY: (&str, [u8; 48]) = ("qsa_near_gaudi2.o", abi::pin("ec65fcd2caece84aeb17c056959a5858390b0b9d5256d1930614918e429e3ec7dbf545155539ff518bbb87c7fcee4e34"));
/// The softmax over the packed scores, whose probabilities lie as the values do.
const SOFTMAX: (&str, [u8; 48]) = ("qsa_sp_softmaxn_gaudi2.o", abi::pin("4e7176d6f6978484ae4a23c0b7b5eba0f1cf49e8ba306eaacaa60a42f09193d43291d54e63b10b3071e6a35819c2aa7f"));
/// The output kernel that reads the wide sums.
const OUT: (&str, [u8; 48]) = ("qsa_sp_outp_gaudi2.o", abi::pin("6b1e196d52fb7efff38e64621c2b60beff23bf23f49de6e143d943c54bdadb86ef257f1de957857eff543cb122f2a6c1"));

/// Slots of a row's keys: every block it can pick and its own open one, in whole pages of 128.
// TODO(rusty-bends-overhaul): PACKED holds a block more than a row can pick.
const PACKED: u64 = ((BUDGET / RATIO + 1) * RATIO).next_multiple_of(128);
/// Slots of a row's values: a group of eight for every block it can pick and one for its own open
/// block, in whole pages of 128 and whole steps of 384 of the softmax (`qsa_sum.h`).
// TODO(rusty-bends-overhaul): SLOTS / 8 > BUDGET / RATIO, and SLOTS is a multiple of 384.
const SLOTS: u64 = ((BUDGET / RATIO + 1) * 8).next_multiple_of(384);
const WIDTH: u64 = 256;
const QUERIES: u64 = 8;
const HEADS: u64 = 2;
/// Vectors of the map of a row (`qsa_near`).
const MAP: u64 = 10;

/// Whether `file` is a kernel only this path launches.
pub(super) fn is_kernel(file: &str) -> bool {
    [SELECT, SELECT_SHORT, COPY, SOFTMAX, OUT].iter().any(|k| k.0 == file)
}

/// The rows of a step's attention and the positions of its cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Shape {
    pub(in super::super) rows: u64,
    pub(in super::super) ctx: u64,
    /// Whether the step also reads the start of the context in place, on the same workspace.
    pub(in super::super) front: bool,
}

impl Shape {
    /// Vectors a row's picked blocks take.
    const fn words(self) -> u64 {
        self.ctx.div_ceil(2048 * RATIO)
    }

    /// Bytes of an attention's keys, scores, probabilities, sums of values, map and counts.
    const fn parts(self) -> [u64; 6] {
        let planes = self.rows * HEADS;
        [
            planes * PACKED * WIDTH * 2,
            planes * QUERIES * PACKED * 4,
            planes * QUERIES * SLOTS * 2,
            planes * QUERIES * HEADS * WIDTH * 4,
            self.rows * MAP * 256,
            self.rows * self.words() * 256,
        ]
    }

    /// The workspace an attention needs for its groups, without the values.
    pub(in super::super) const fn bytes(self) -> u64 {
        let [keys, scores, probs, sums, map, counts] = self.parts();
        let own = keys + scores + probs + sums + map + counts;
        let front = if self.front { in_place::front_bytes(self.rows) } else { 0 };
        if own > front { own } else { front }
    }

    /// Bytes of an attention's values.
    pub(in super::super) const fn values(self) -> u64 {
        self.rows * HEADS * SLOTS * WIDTH * 2
    }
}

/// The selection of `gaudium_qsa_select` with the counts behind its words.
// TODO(rusty-bends-overhaul): the short text only for rows it can search.
fn select_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([scores, _, _, mask, bits, _], &[0, 0, blocks]) = (a, s) else { return Err(PacketError::Job) };
    let ([all, rows, ..], [_, groups, ..], [_, words, ..]) = (scores.size, mask.size, bits.size);
    let whole = u64::from(blocks) == BUDGET / RATIO && all > 0 && all.is_multiple_of(1024) && groups == all.div_ceil(512) && words == all.div_ceil(2048);
    if !whole || [g.grid[0], g.grid[1]] != [rows, 1] {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SELECT_OPS, &[&[all, rows], &[1], &[1], &[64, groups, rows], &[64, words, rows], &[64, words, rows]])
}
fn short_select_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    if a.first().is_none_or(|scores| u64::from(scores.size[0]) * RATIO > SHORT) {
        return Err(PacketError::Job);
    }
    select_fits(a, s, g)
}
const SELECT_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Output(I32), Output(I32), Output(I32)];

/// The copy: the words of `gaudium_qsa_gather` and the position up to which rows take groups.
// TODO(rusty-bends-overhaul): the values have a group for every block a row can pick and its open one,
// and a row at or behind that position has more blocks than it picks. A half of a group nobody picked
// is not written: it holds what an earlier narrow step left there, finite BF16, times 0 ([`Values`]).
fn copy_fits<const CODES: bool>(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([_, cache, _, bits, _, _, _, keys, values, _], &[rows, 0, blocks, slices, shift, until]) = (a, s) else { return Err(PacketError::Job) };
    let ([width, chunk, planes, ..], [_, words, ..]) = (cache.size, bits.size);
    let whole = 1u32.checked_shl(shift) == Some(chunk)
        && until.is_multiple_of(chunk)
        && u64::from(until) > BUDGET + RATIO
        && u64::from(blocks) == BUDGET / RATIO
        && [keys.size[1], values.size[1]].map(u64::from) == [PACKED, SLOTS]
        && u64::from(words) * 2048 * RATIO >= u64::from(until)
        && slices > 0
        && [g.grid[0], g.grid[1]] == [rows, slices];
    if !whole || width as u64 != WIDTH || !planes.is_multiple_of(HEADS as u32) {
        return Err(PacketError::Job);
    }
    let (h, q, bits) = (HEADS as u32, QUERIES as u32, &[64, words, rows][..]);
    abi::check_views(a, if CODES { COPY_CODES_OPS } else { COPY_OPS }, &[
        &[width, q * rows, h], &[width, chunk, planes], &[width, chunk, planes], bits, bits, &[1],
        &[width, q, h * rows], &[width, PACKED as u32, h * rows], &[h * width, SLOTS as u32, rows], &[64, MAP as u32, rows],
    ])
}
/// The same from a cache of FP8 codes ([`values`]).
const COPY_CODES_OPS: &[Operand] = &[Input(Bf16), Input(Bf16), Input(Fp8_143), Input(I32), Input(I32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16), Output(I32)];
const COPY_OPS: &[Operand] = &[Input(Bf16), Input(Bf16), Input(Bf16), Input(I32), Input(I32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16), Output(I32)];

/// The softmax over the packed scores, with the same last word.
// TODO(rusty-bends-overhaul): no probability depends on a word of the map that the copy did not write.
// TODO(rusty-bends-overhaul): every head of every row is one point, and a probability is written for
// every slot of the values.
fn softmax_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let &[rows, 0, blocks, until] = s else { return Err(PacketError::Job) };
    let (h, q) = (HEADS as u32, QUERIES as u32);
    let whole = u64::from(blocks) == BUDGET / RATIO && u64::from(until).is_multiple_of(KV_CHUNK) && u64::from(until) > BUDGET + RATIO;
    if !whole || [g.grid[0], g.grid[1]] != [h * q * rows, 1] {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SOFTMAX_OPS, &[&[PACKED as u32, q, h * rows], &[1], &[64, MAP as u32, rows], &[SLOTS as u32, q, h * rows], &[64, 2, q, h * rows]])
}
const SOFTMAX_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Output(Bf16), Output(F32)];

/// The output of the attention from the sums of both heads.
// TODO(rusty-bends-overhaul): every head of every row reads its own eighth of rows and half of columns
// of the sums, and no two heads the same.
fn out_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let &[rows, 0, 0] = s else { return Err(PacketError::Job) };
    let (h, q, width) = (HEADS as u32, QUERIES as u32, WIDTH as u32);
    if rows == 0 || [g.grid[0], g.grid[1]] != [q * rows, h] {
        return Err(PacketError::Job);
    }
    abi::check_views(a, OUT_OPS, &[&[h * width, h * q, rows], &[64, 2, q, h * rows], &[1], &[width, q * rows, h]])
}
const OUT_OPS: &[Operand] = &[Input(F32), Input(F32), Input(I32), Output(F32)];

/// The parts of an attention that work in its workspace. The last one only reads there.
const PARTS: [&str; 6] = ["_qsa_select", "_qsa_gather", "_qk", "_qsa_soft", "_pv", "_qsa_out"];

/// The attention whose part the operation `label` is. A node of several operations has their number
/// behind its name.
fn part_of(label: &str) -> Option<&str> {
    PARTS.iter().find_map(|part| {
        let (layer, rest) = label.split_once(part)?;
        rest.strip_prefix('_').map_or(rest.is_empty(), |n| n.parse::<u32>().is_ok()).then_some(layer)
    })
}

/// The lane whose attention `layer` of a shared step is (`s1_L3`).
fn lane_of(layer: &str) -> Result<&str> {
    let lane = layer.split_once("_L").map(|(lane, _)| lane);
    Ok(lane.filter(|l| l.strip_prefix('s').is_some_and(|n| n.parse::<u32>().is_ok())).ok_or_else(|| format!("{layer} belongs to no lane"))?)
}

/// Has the narrow `steps` of a load take groups up to position `until`. Their values lie in one place
/// for all of them, behind the rest of every one: nothing else that such a step writes lies there
/// ([`Values`]). Returns the bytes of scratch the widest needs then.
// TODO(rusty-bends-overhaul): no step of `steps` writes anything but the values of its groups there.
pub(in super::super) fn take(steps: &mut [&mut RowsPlan], until: u64) -> Result<u64> {
    for p in &mut *steps {
        p.group(until)?;
    }
    let at = steps.iter().map(|p| p.values_at()).max().unwrap_or(0);
    steps.iter_mut().for_each(|p| p.place_values(at));
    Ok(steps.iter().map(|p| p.scratch_bytes).max().unwrap_or(0))
}

/// The scratch the narrow `steps` of a load would need with groups. They stay as they are.
pub(super) fn room(steps: &mut [&mut RowsPlan]) -> Result<u64> {
    let plain: Vec<u64> = steps.iter().map(|p| p.scratch_bytes).collect();
    let ctx = steps.iter().map(|p| p.max_ctx).max().ok_or("no steps")?;
    let bytes = take(steps, ctx);
    steps.iter_mut().zip(plain).for_each(|(p, plain)| p.ungroup(plain));
    bytes
}

/// The place of the values of a load's narrow steps ([`take`]). The copy leaves the halves of groups
/// that no row picked as they are, and the softmax gives them 0. So the place must hold finite numbers:
/// it is cleared before the first narrow step behind anything else that worked in the scratch, and behind
/// a narrow step that may have copied a value that is not finite ([`Self::read`]).
pub(super) struct Values {
    /// The programs that clear it, each the next [`PIECE`] bytes.
    programs: Vec<PreparedDag>,
    clean: Clean,
    /// A step has written there whose scores nobody has looked at.
    unread: bool,
    spent: Spent,
}

/// What the clears of a load cost. It prints that when the load ends.
#[derive(Default)]
struct Spent {
    /// Narrow steps with groups, those that cleared first, and the pieces they cleared.
    steps: u64,
    clears: u64,
    pieces: u64,
    time: std::time::Duration,
}

impl Spent {
    fn add(&mut self, pieces: usize, time: std::time::Duration) {
        self.steps += 1;
        if pieces > 0 {
            (self.clears, self.pieces, self.time) = (self.clears + 1, self.pieces + pieces as u64, self.time + time);
        }
    }

    /// `None`: no step had anything to clear.
    fn line(&self) -> Option<String> {
        let ms = self.time.as_secs_f64() * 1e3;
        (self.clears > 0).then(|| {
            format!(
                "{} of {} reply steps cleared the place of their values first: {:.1} MiB and {:.3} ms each, {ms:.1} ms in all",
                self.clears,
                self.steps,
                (self.pieces * PIECE) as f64 / f64::from(1 << 20) / self.clears as f64,
                ms / self.clears as f64
            )
        })
    }
}

impl Drop for Spent {
    fn drop(&mut self) {
        if let Some(line) = self.line() {
            eprintln!("[gaudium] Qwen4 Direct {line}");
        }
    }
}

/// Bytes one program clears.
pub(super) const PIECE: u64 = live::reset::BYTES;

/// How much of the place at `at` holds only zeros and what narrow steps wrote there since.
pub(super) struct Clean {
    at: u64,
    /// Whole pieces from its start, of `of`.
    pieces: usize,
    of: usize,
    /// The loans of the scratch until the last step ([`Room::loans`](crate::engine::direct_vit::room::Room::loans)).
    loans: u64,
}

impl Clean {
    #[cfg(test)]
    pub(super) fn new(at: u64, of: usize) -> Self {
        Self { at, pieces: 0, of, loans: 0 }
    }

    pub(super) fn soil(&mut self) {
        self.pieces = 0;
    }

    /// The pieces to clear before a step whose values end at `end`, if it has groups at `at`.
    /// `loans`: how often the scratch was lent until now.
    // TODO(rusty-bends-overhaul): a step finds in the place of its values only zeros and what the
    // copies of narrow steps wrote there since. Every other step and every loan soils it.
    pub(super) fn before(&mut self, at: Option<u64>, end: u64, loans: u64) -> Result<std::ops::Range<usize>> {
        if std::mem::replace(&mut self.loans, loans) != loans {
            self.pieces = 0;
        }
        if at != Some(self.at) {
            self.pieces = 0;
            return Ok(0..0);
        }
        let need = usize::try_from(end.saturating_sub(self.at).div_ceil(PIECE))?;
        if need > self.of {
            return Err("a step with more values than the load has room for".into());
        }
        let todo = self.pieces.min(need)..need;
        self.pieces = self.pieces.max(need);
        Ok(todo)
    }
}

impl Values {
    /// For the narrow steps `steps` of a load, all with groups (none: `None`). `zero`: [`PIECE`] zeros.
    pub(super) fn prepare<'p>(s: &mut DagSession, mut steps: impl Iterator<Item = &'p RowsPlan>, scratch: Span, zero: Span) -> Result<Option<Self>> {
        use crate::engine::direct_prefix::{copy_programs, each, release};
        let Some(first) = steps.next() else { return Ok(None) };
        let at = first.values_at();
        let end = steps.try_fold(first.scratch_bytes, |end, p| (p.values_at() == at).then_some(end.max(p.scratch_bytes)));
        let end = end.ok_or("narrow steps with their values in different places")?;
        let pieces = pieces(scratch.subspan(at, end - at)?, zero)?;
        let programs: Vec<_> = each(s, pieces, |s, piece| copy_programs(s, &[piece]), |s, p| release(s, p))?.into_iter().flatten().collect();
        Ok(Some(Self { clean: Clean { at, pieces: 0, of: programs.len(), loans: 0 }, unread: false, spent: Spent::default(), programs }))
    }

    /// Something else than a narrow step works in the scratch.
    pub(super) fn soil(&mut self) {
        self.clean.pieces = 0;
    }

    /// Right before a step of `p` is launched. `loans`: how often the scratch was lent until now.
    pub(super) fn before(&mut self, s: &mut DagSession, p: &RowsPlan, loans: u64) -> Result<()> {
        if self.unread {
            self.soil();
        }
        let grouped = p.groups_until() > 0;
        self.unread = grouped;
        let todo = self.clean.before(grouped.then(|| p.values_at()), p.scratch_bytes, loans)?;
        let (pieces, start) = (todo.len(), std::time::Instant::now());
        if let Err(e) = live::settle::run(s, &self.programs[todo]) {
            self.soil();
            return Err(e);
        }
        if grouped {
            self.spent.add(pieces, start.elapsed());
        }
        Ok(())
    }

    /// The last step is over. `finite`: whether the scores of all its rows are. A value the copy takes is
    /// one its row picked, and a sum with one that is not finite is not finite, whatever its weight, nor is
    /// any score of that row then.
    // TODO(rusty-bends-overhaul): no step finds a value here that is not finite: behind a step that copied
    // one, and behind one whose scores nobody looked at, the place is cleared first.
    pub(super) fn read(&mut self, finite: bool) {
        self.unread = false;
        if !finite {
            self.soil();
        }
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        self.programs.iter().try_for_each(|p| Ok(s.verify_program(p)?))
    }
}

/// The copies that clear `area` from the zeros at `zero`.
// TODO(rusty-bends-overhaul): they write every byte of `area` once and nothing else.
fn pieces(area: Span, zero: Span) -> Result<Vec<g2cf_exec::packets::dag::EdmaTransfer>> {
    if zero.bytes() < PIECE || area.overlaps(zero) {
        return Err("no zeros to clear the place of the values with".into());
    }
    (0..area.bytes().div_ceil(PIECE))
        .map(|i| {
            let at = i * PIECE;
            let bytes = (area.bytes() - at).min(PIECE);
            Ok(g2cf_exec::packets::dag::EdmaTransfer::linear(zero.subspan(0, bytes)?, area.subspan(at, bytes)?, u32::try_from(bytes)?, g2cf_exec::tpc::Element::U32)?)
        })
        .collect()
}

/// A workspace number for each attention of a step that lanes share, whose groups each have their own
/// still. The sections of a step run one behind the other and are a program each, so attentions of a
/// lane that meet in none of them may take the same. Those of two lanes never do: the copy leaves
/// what it does not write, and a number that is not finite spoils a sum even times 0. So the rows of
/// one lane stay out of the sums of another in a step, and between two steps [`Values::read`] sees to it.
// TODO(rusty-bends-overhaul): two attentions with one number are of one lane, and have no section in
// common, nor one between the sections of the other.
pub(in super::super) fn turns(p: &RowsPlan) -> Result<Vec<usize>> {
    let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false)?;
    let step = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false }.lower_reach(storage, Reach::whole(p))?;
    let names = p.gathering();
    let mut lives: Vec<Option<(usize, usize)>> = vec![None; names.len()];
    for (at, section) in step.sections(p)?.iter().enumerate() {
        for label in section.labels {
            let Some(layer) = part_of(label) else { continue };
            let i = names.iter().position(|n| n == layer).ok_or_else(|| format!("{label} belongs to no attention"))?;
            lives[i] = Some(lives[i].map_or((at, at), |(first, last)| (first.min(at), last.max(at))));
        }
    }
    let mut taken: Vec<(&str, Vec<(usize, usize)>)> = Vec::new();
    lives
        .into_iter()
        .zip(&names)
        .map(|(life, name)| {
            let (first, last) = life.ok_or("an attention without its parts")?;
            let lane = lane_of(name)?;
            let turn = taken.iter().position(|(of, t)| *of == lane && t.iter().all(|&(a, b)| last < a || b < first)).unwrap_or_else(|| {
                taken.push((lane, vec![]));
                taken.len() - 1
            });
            taken[turn].1.push((first, last));
            Ok(turn)
        })
        .collect()
}

impl Bound<'_> {
    /// What the node `n` of the gathered path becomes in a plan that takes groups; `None`: itself.
    // TODO(rusty-bends-overhaul): the activations it replaces are the only ones that change, and
    // the ones in their place lie behind every other activation of the step.
    pub(super) fn grouped(&self, n: &NodeIoView<'_>) -> Result<Option<Vec<Work>>> {
        let picks = n.name.strip_suffix("_qsa_select");
        let Some(layer) = picks.or_else(|| Some(in_place::node(n)?.0)) else { return Ok(None) };
        let Some((space, values, until)) = self.b.group_space(layer)? else { return Ok(None) };
        let shape = self.p.group_shape();
        let mut at = 0;
        let mut next = |bytes: u64| {
            let s = space.subspan(at, bytes);
            at += bytes;
            s
        };
        let [keys, scores, probs, sums, map, counts] = shape.parts();
        let [keys, scores, probs, sums, map, counts] = [next(keys)?, next(scores)?, next(probs)?, next(sums)?, next(map)?, next(counts)?];
        let [packed, slots, width, queries, both, rows] = [PACKED, SLOTS, WIDTH, QUERIES, HEADS, shape.rows].map(|v| v as u32);
        let planes = rows * both;
        let (map, counts) = (Tensor::dense(map, &[64, MAP as u32, rows])?, Tensor::dense(counts, &[64, shape.words() as u32, rows])?);
        // the pinned kernel of the node with the operands `args` makes of its own, and the words `more`
        // behind its own
        let instead = |(file, text_sha384): (&'static str, [u8; 48]), operands: &'static [Operand], validate: Check, args: &dyn Fn(&[Tensor]) -> Option<Vec<Tensor>>, more: &[u32]| -> Result<Vec<Work>> {
            let Work::Kernel(p, own, mut scalars) = self.kernel(n)? else { return Err("a gather that is no kernel".into()) };
            let args = args(&own).ok_or("a gather with other arguments")?;
            scalars.extend(more);
            let spec = KernelSpec { text_sha384, operands, scalar_words: scalars.len(), validate };
            Ok(vec![in_place::launch(Program { file, spec, scalars: &[], space: p.space }, args, scalars)?])
        };
        // `count` products of `m` rows, each on its own part of the three
        let products = |a: Span, b: Span, c: Span, count: u32, [m, k, columns]: [u32; 3], layout: BLayout| -> Result<Vec<Work>> {
            let plane = |s: Span, i: u32| s.subspan(u64::from(i) * (s.bytes() / u64::from(count)), s.bytes() / u64::from(count));
            (0..count).map(|i| {
                let [a, b, c] = [plane(a, i)?, plane(b, i)?, plane(c, i)?];
                let stride = if matches!(layout, BLayout::Nk) { k } else { columns };
                let g = Fp32Gemm::new(m, k, columns, layout,
                    Bf16Matrix::new(a.address(), a.bytes(), k), Bf16Matrix::new(b.address(), b.bytes(), stride),
                    Fp32Matrix::new(c.address(), c.bytes(), columns)).map_err(|e| format!("{}: {e}", n.name))?;
                Ok(Work::Matrix(Operation::Fp32(g)))
            }).collect()
        };
        let own = |name: &str| self.t(&format!("{layer}_{name}"));
        Ok(match n.name.strip_prefix(layer) {
            Some("_qsa_select") => {
                let (kernel, fits): (_, Check) = if shape.ctx <= SHORT { (SELECT_SHORT, short_select_fits) } else { (SELECT, select_fits) };
                Some(instead(kernel, SELECT_OPS, fits, &|own| Some([own, &[counts]].concat()), &[])?)
            }
            Some("_qsa_gather") => {
                let (keys, values) = (Tensor::dense(keys, &[width, packed, planes])?, Tensor::dense(values, &[both * width, slots, rows])?);
                let args = |own: &[Tensor]| {
                    let &[queries, k, v, bits, cursor, expanded, ..] = own else { return None };
                    Some(vec![queries, k, v, bits, counts, cursor, expanded, keys, values, map])
                };
                Some(if codes(n) {
                    instead(values::NEAR, COPY_CODES_OPS, copy_fits::<true>, &args, &[until])?
                } else {
                    instead(COPY, COPY_OPS, copy_fits::<false>, &args, &[until])?
                })
            }
            Some("_qk") => Some(products(own("q2")?, keys, scores, planes, [queries, width, packed], BLayout::Nk)?),
            Some("_qsa_soft") => {
                let (scores, probs) = (Tensor::dense(scores, &[packed, queries, planes])?, Tensor::dense(probs, &[slots, queries, planes])?);
                let args = |own: &[Tensor]| {
                    let &[_, cursor, _, stats] = own else { return None };
                    Some(vec![scores, cursor, map, probs, stats])
                };
                Some(instead(SOFTMAX, SOFTMAX_OPS, softmax_fits, &args, &[until])?)
            }
            Some("_pv") => Some(products(probs, values, sums, rows, [both * queries, slots, both * width], BLayout::Kn)?),
            Some("_qsa_out") => {
                let sums = Tensor::dense(sums, &[both * width, both * queries, rows])?;
                let args = |own: &[Tensor]| Some([&[sums], own.get(1..)?].concat());
                Some(instead(OUT, OUT_OPS, out_fits, &args, &[])?)
            }
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CTX: u64 = 262_144;

    fn plan(rows: u64, until: u64) -> RowsPlan {
        let mut p = RowsPlan::build_replay_ctx(&crate::engine::qwen4::tests::spec_35b(), rows, CTX).unwrap();
        if until > 0 {
            p.group(until).unwrap();
        }
        p
    }

    fn step(p: &RowsPlan) -> Sequence {
        let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false).unwrap();
        Bound { p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false }.lower_reach(storage, Reach::whole(p)).unwrap()
    }

    /// A step that takes groups differs from one that does not in the selection, the copy, its products, its
    /// softmax and its output alone, and what these write lies where nothing else of the step works: in the
    /// place of the copies they replace, and behind the step.
    #[test]
    fn only_the_copied_attention_changes() {
        for rows in [1, 2, 4, 8] {
            let (plain, grouped) = (plan(rows, 0), plan(rows, 8 * KV_CHUNK));
            let (a, b) = (step(&plain), step(&grouped));
            let ours = |l: &str| ["_qsa_select", "_qsa_gather", "_qk", "_qsa_soft", "_pv", "_qsa_out"].iter().any(|s| l.contains(s));
            let others = |s: &Sequence| s.labels.iter().filter(|l| !ours(l)).cloned().collect::<Vec<_>>();
            let (mut x, mut y) = (others(&a), others(&b));
            x.sort_unstable();
            y.sort_unstable();
            assert_eq!(x, y);
            assert_eq!(b.labels.iter().filter(|l| l.contains("_pv")).count(), 10 * rows as usize, "one product for the values of a row");
            let files = b.ops.iter().filter(|op| matches!(op, Work::Kernel(p, ..) if is_kernel(p.file))).count();
            assert_eq!(files, 40, "a selection, a copy, a softmax and an output a layer");
            let ([model, scratch, ..], _) = step_spans(&grouped, ROUTE_ARENA, false).unwrap();
            let bound = grouped.bind(model, scratch).unwrap();
            let own: Vec<_> = grouped.gathering().iter().flat_map(|l| {
                let (space, values, _) = bound.group_space(l).unwrap().unwrap();
                [space, values].map(|s| s.address()..s.address() + s.bytes())
            }).collect();
            assert!(own.iter().enumerate().all(|(i, a)| own[..i].iter().all(|b| a.end <= b.start || b.end <= a.start)));
            // the values behind all the step has, where they stay clean, and next to nothing else
            let shape = grouped.group_shape();
            assert!(grouped.values_at() >= plain.scratch_bytes);
            // (the widest step, which a load makes room for, needs nothing else: its groups fit the copies)
            let more = if rows == 8 { shape.values() } else { shape.values() + shape.bytes().next_multiple_of(CACHE_LINE) };
            assert!(grouped.scratch_bytes <= plain.scratch_bytes.next_multiple_of(CACHE_LINE) + 10 * more, "T{rows}");
            for (op, label) in b.ops.iter().zip(&b.labels).filter(|(op, l)| !ours(l) && !matches!(op, Work::Routed(..))) {
                for s in op.operands().concat() {
                    assert!(own.iter().all(|o| s.end <= o.start || o.end <= s.start), "{label} meets the groups");
                }
            }
        }
        // (a program writes no byte twice)
        let p = plan(8, 8 * KV_CHUNK);
        let seq = step(&p);
        let writes: Vec<_> = seq.ops.iter().zip(&seq.labels).filter(|(_, l)| ["_qsa_select", "_qsa_gather", "_qk", "_qsa_soft", "_pv", "_qsa_out"].iter().any(|s| l.contains(s))).flat_map(|(op, _)| op.operands()[1].clone()).collect();
        assert!(writes.iter().enumerate().all(|(i, a)| writes[..i].iter().all(|b| a.end <= b.start || b.end <= a.start)));
        // one position for all, a prompt tile takes none, and none past the context
        assert!(plan(8, KV_CHUNK).group(KV_CHUNK).is_err());
        assert!(plan(8, 0).group(CTX + KV_CHUNK).is_err());
    }

    /// With FP8 values a step has the operations of a step with BF16 ones. The V caches take half the
    /// bytes, every kernel that touches them is the one for codes, and nothing else reads them.
    #[test]
    fn fp8_values_change_the_kernels_of_the_cache_alone() {
        const UNTIL: u64 = 8 * KV_CHUNK;
        const CTX: u64 = 16 * KV_CHUNK;
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8 = crate::model_spec::ModelSpec { fp8_values: true, ..bf16.clone() };
        std::thread::scope(|scope| {
            for (rows, lanes, in_place) in [(1, 0, 0), (8, 0, 0), (8, 0, 1), (64, 0, 1), (64, 0, 8), (512, 0, 0), (512, 0, 8), (4, 0, 9), (4, 2, 9), (16, 16, 9)] {
                let specs = [&bf16, &fp8];
                scope.spawn(move || {
                    let [a, b] = specs.map(|spec| {
                        let mut p = match (rows, lanes) {
                            (512, _) => RowsPlan::build_wide_prompt_ctx(spec, rows, CTX),
                            (_, 0) => RowsPlan::build_replay_ctx(spec, rows, CTX),
                            (_, 16) => RowsPlan::build_batched_ctx(spec, lanes, CTX),
                            _ => {
                                let one = RowsPlan::build_replay_ctx(spec, 64, CTX).unwrap().layout;
                                RowsPlan::build_shared_ctx(spec, [lanes; 2], rows, CTX, &one)
                            }
                        }.unwrap();
                        if in_place == 9 {
                            p.group(UNTIL).unwrap();
                        }
                        p
                    });
                    let lower = |p: &RowsPlan| {
                        let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false).unwrap();
                        let bound = p.bind(model, scratch).unwrap();
                        // (a wide tile ends before the last of them reads: only its writer runs)
                        let lane = |j: u64| if lanes == 0 { String::new() } else { format!("s{j}_") };
                        let v: Vec<Span> = (0..lanes.max(1)).flat_map(|j| (3..40).step_by(4).map(move |l| format!("{}L{l}_vcache", lane(j))))
                            .map(|name| bound.tensor(&name, false).unwrap()).collect();
                        let reach = if (1..9).contains(&in_place) { Reach { until: in_place * KV_CHUNK, in_place: true, behind: false } } else { Reach::whole(p) };
                        (Bound { p, b: bound, odd: false, id_lines, prefill_commit: false }.lower_reach(storage, reach).unwrap(), v)
                    };
                    let ((x, wide), (y, v)) = (lower(&a), lower(&b));
                    let bytes = |v: &[Span]| v.iter().map(|s| s.bytes()).sum::<u64>();
                    assert_eq!((bytes(&wide), bytes(&v)), (10 * lanes.max(1) * CTX * 1024, 10 * lanes.max(1) * CTX * 512));
                    // (a first chunk that BF16 reads where it lies is copied)
                    let added: Vec<_> = y.labels.iter().filter(|l| !x.labels.contains(l)).collect();
                    assert!(added.iter().all(|l| in_place == 1 && l.ends_with("_values")), "T{rows}: {added:?}");
                    assert_eq!(x.labels.len() + added.len(), y.labels.len());
                    let mut touched = 0;
                    for (op, label) in y.ops.iter().zip(&y.labels).filter(|(op, _)| !matches!(op, Work::Routed(..))) {
                        let meets = op.operands().concat().iter().any(|s| v.iter().any(|v| s.start < v.address() + v.bytes() && v.address() < s.end));
                        let ours = matches!(op, Work::Kernel(p, ..) if values::is_kernel(p.file));
                        assert_eq!(meets, ours, "{label}");
                        touched += usize::from(ours);
                    }
                    assert_eq!(touched as u64, 2 * 10 * lanes.max(1) - u64::from(rows == 512), "a writer and a reader a layer and lane");
                });
            }
        });
    }

    /// Lanes that share a step each take groups by their own cursor: an attention for each lane and
    /// layer, on a workspace that no other one of its program has and no other operation touches, and
    /// nothing else of the step changes.
    #[test]
    fn every_lane_of_a_step_takes_groups_of_its_own() {
        const CTX: u64 = 16_384;
        const UNTIL: u64 = 2 * KV_CHUNK;
        let spec = crate::engine::qwen4::tests::spec_35b();
        let one = RowsPlan::build_replay_ctx(&spec, 64, CTX).unwrap().layout;
        let build = |lanes: u64, rows: Option<u64>| match rows {
            Some(rows) => RowsPlan::build_shared_ctx(&spec, [lanes; 2], rows, CTX, &one).unwrap(),
            None => RowsPlan::build_batched_ctx(&spec, lanes, CTX).unwrap(),
        };
        std::thread::scope(|scope| {
            for (lanes, of_lane) in [(2, Some(4)), (4, Some(1)), (8, Some(4)), (4, None), (16, None)] {
                let build = &build;
                scope.spawn(move || {
                    let (plain, mut grouped) = (build(lanes, of_lane), build(lanes, of_lane));
                    grouped.group(UNTIL).unwrap();
                    grouped.whole();
                    let (rows, n) = (of_lane.unwrap_or(1), 10 * lanes);
                    assert_eq!((grouped.attention_rows(), super::super::live::behind(&grouped)), (rows, None));
                    let (a, b) = (step(&plain), step(&grouped));
                    let ours = |l: &str| part_of(l).is_some();
                    let others = |seq: &Sequence| seq.labels.iter().filter(|l| !ours(l)).cloned().collect::<Vec<_>>();
                    assert_eq!(others(&a), others(&b));
                    // (what the copy leaves in a place is of the same lane until the step ends)
                    let ([model, scratch, ..], _) = step_spans(&grouped, ROUTE_ARENA, false).unwrap();
                    let bound = grouped.bind(model, scratch).unwrap();
                    let mut places = BTreeMap::new();
                    for name in grouped.gathering() {
                        let values = bound.group_space(&name).unwrap().unwrap().1;
                        assert_eq!(places.entry(values.address()).or_insert_with(|| lane_of(&name).unwrap().to_owned()), lane_of(&name).unwrap());
                    }
                    assert_eq!(places.values().collect::<std::collections::BTreeSet<_>>().len() as u64, lanes);
                    // the tokens of all lanes are one read, those of each lane in a line of their own
                    if of_lane.is_some() {
                        let tokens = bound.lane_tokens().unwrap();
                        let logits = bound.tensor("logits", false).unwrap();
                        for j in 0..lanes {
                            let own = bound.tensor(&format!("s{j}_tokens"), true).unwrap();
                            assert_eq!((own.address(), own.bytes()), (tokens.address() + j * CACHE_LINE, 4 * rows));
                            let of_lane = rows * 2 * 248_320;
                            assert_eq!(bound.tensor(&format!("s{j}_logit_col"), false).unwrap(), logits.subspan(j * of_lane, of_lane).unwrap());
                        }
                        assert_eq!(tokens.bytes(), lanes * CACHE_LINE);
                    }
                    let words = |seq: &Sequence, file: &str| -> Vec<Vec<u32>> {
                        seq.ops.iter().filter_map(|op| if let Work::Kernel(p, _, w) = op { (p.file == file).then(|| w.clone()) } else { None }).collect()
                    };
                    for file in [COPY.0, SOFTMAX.0] {
                        assert!(words(&a, file).is_empty());
                        let words = words(&b, file);
                        assert_eq!(words.len() as u64, n);
                        // (the rows of one lane, from its own cursor, up to the same position in all)
                        assert!(words.iter().all(|w| w[..2] == [rows as u32, 0] && w.last() == Some(&(UNTIL as u32))));
                    }
                    for section in b.sections(&grouped).unwrap() {
                        let mut written: Vec<_> = section.ops.iter().zip(section.labels).filter(|(_, l)| ours(l)).flat_map(|(op, _)| op.operands()[1].clone()).collect();
                        written.sort_by_key(|s| s.start);
                        assert!(written.windows(2).all(|w| w[0].end <= w[1].start), "{lanes} x {rows}: a program writes a byte twice");
                    }
                    let ao = |l: &str| l.contains("_pv") || l.contains("_qsa_out");
                    let space: Vec<_> = b.ops.iter().zip(&b.labels).filter(|(_, l)| ours(l) && !ao(l)).flat_map(|(op, l)| {
                        let writes = op.operands()[1].clone();
                        // (the copy also writes the queries and the selection its masks, no part of the groups)
                        writes.into_iter().skip(if l.contains("_qsa_select") { 2 } else { usize::from(l.contains("_qsa_gather")) })
                    }).collect();
                    for (op, label) in b.ops.iter().zip(&b.labels).filter(|(op, l)| !ours(l) && !matches!(op, Work::Routed(..))) {
                        for s in op.operands().concat() {
                            assert!(space.iter().all(|g| s.end <= g.start || g.end <= s.start), "{label} meets the groups");
                        }
                    }
                });
            }
        });
    }

    /// The steps behind every row that takes groups are those of a load without groups, and only a
    /// context with a front past those rows has them.
    #[test]
    fn the_steps_behind_the_groups_take_none() {
        let behind = super::super::live::behind;
        for rows in [1, 2, 4, 8] {
            let (plain, grouped) = (plan(rows, 0), plan(rows, 8 * KV_CHUNK));
            assert_eq!(behind(&plain), None);
            let reach = behind(&grouped).unwrap();
            assert_eq!(reach, Reach { until: CTX, in_place: false, behind: true });
            let ([model, scratch, id_lines, storage], _) = step_spans(&grouped, ROUTE_ARENA, false).unwrap();
            let ops = |p: &RowsPlan, reach| {
                let bound = Bound { p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
                let seq = bound.lower_paired(storage, reach).unwrap();
                let file = |op: &Work| if let Work::Kernel(p, _, words) = op { Some((p.file, words.clone())) } else { None };
                (seq.labels, seq.ops.iter().map(|op| (file(op), op.wds(), if matches!(op, Work::Routed(..)) { Default::default() } else { op.operands() })).collect::<Vec<_>>())
            };
            assert!(ops(&plain, Reach::whole(&plain)) == ops(&grouped, reach), "T{rows}");
            assert!(ops(&plain, Reach::whole(&plain)) != ops(&grouped, Reach::whole(&grouped)), "T{rows}");
            // (the same of a front with a shorter one before it)
            for until in fronts(CTX).filter(|&until| until > 8 * KV_CHUNK) {
                let front = |behind| Reach { until, in_place: false, behind };
                assert!(ops(&plain, front(false)) == ops(&grouped, front(true)), "T{rows} to {until}");
                assert!(ops(&plain, front(false)) != ops(&grouped, front(false)), "T{rows} to {until}");
            }
        }
        for (ctx, some) in [(65_536, false), (131_072, false), (196_608, false), (1 << 20, true)] {
            let mut p = RowsPlan::build_replay_ctx(&crate::engine::qwen4::tests::spec_35b(), 8, ctx).unwrap();
            p.group(8 * KV_CHUNK).unwrap();
            assert_eq!(behind(&p).is_some(), some, "{ctx}");
        }
    }

    /// Everything a grouped step reads and writes lies in one buffer of the load, the on-chip one
    /// included.
    #[test]
    fn a_grouped_step_stays_inside_the_buffers_of_a_load() {
        for rows in [1, 2, 4, 8] {
            let p = plan(rows, 8 * KV_CHUNK);
            let ([model, scratch, id_lines, storage], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
            let chip = p.chip_bytes();
            let sram = (chip > 0).then(|| g2cf_exec::arena::Arena::sram(48 << 20).unwrap().persistent(chip, CACHE_LINE).unwrap());
            let bound = Bound { p: &p, b: p.bind_on_chip(model, scratch, sram).unwrap(), odd: false, id_lines, prefill_commit: true };
            let seq = bound.lower_paired(storage, Reach::whole(&p)).unwrap();
            let all: Vec<_> = [model, scratch, id_lines, storage].into_iter().chain(sram).map(|s| s.address()..s.address() + s.bytes()).collect();
            for (op, label) in seq.ops.iter().zip(&seq.labels).filter(|(op, _)| !matches!(op, Work::Routed(..))) {
                for s in op.operands().concat() {
                    assert!(all.iter().any(|b| b.start <= s.start && s.end <= b.end), "T{rows} {label}: {s:x?} of {all:x?}");
                }
            }
        }
    }

    #[test]
    fn the_parts_of_an_attention_are_told_by_their_names() {
        assert_eq!(["L3_qk", "s1_L3_pv_12", "s0_L39_qsa_gather", "L7_qsa_out"].map(part_of), [Some("L3"), Some("s1_L3"), Some("s0_L39"), Some("L7")]);
        assert_eq!(["L0_qkvz_gemm_0", "L3_pv_x", "L3_qsa_dot_1"].map(part_of), [None; 3]);
    }

    #[test]
    fn a_row_has_a_group_for_every_block_it_can_pick() {
        const { assert!(SLOTS / 8 > BUDGET / RATIO && SLOTS.is_multiple_of(384)) };
        assert_eq!(SLOTS, 4_224);
        assert_eq!(PACKED, 2_176);
        for rows in [1, 2, 4, 8] {
            for front in [false, true] {
                let shape = Shape { rows, ctx: 1 << 20, front };
                assert!(shape.parts().iter().chain([&shape.bytes(), &shape.values()]).all(|b| b.is_multiple_of(CACHE_LINE)));
                assert!(shape.bytes() >= shape.parts().iter().sum::<u64>());
            }
        }
    }

    /// The values of all narrow steps of a load lie in one place, where nothing but the copy of the
    /// groups writes, whichever form of a step runs, and no copy writes over another's.
    #[test]
    fn only_the_copies_write_where_the_values_lie() {
        let mut plans: Vec<_> = [1, 2, 4, 8].map(|rows| plan(rows, 0)).into();
        let bytes = take(&mut plans.iter_mut().collect::<Vec<_>>(), 8 * KV_CHUNK).unwrap();
        assert_eq!(bytes, plans[3].scratch_bytes);
        assert!(plans.iter().all(|p| p.values_at() == plans[0].values_at()));
        for p in &plans {
            // (one table of route words holds every form of the step)
            let ([model, scratch, id_lines, storage], _) = step_spans(p, route_bytes(p).unwrap(), false).unwrap();
            let bound = Bound { p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
            let place = scratch.address() + p.values_at()..scratch.address() + p.scratch_bytes;
            let forms = [Reach::whole(p), in_place::front_of(p, 8 * KV_CHUNK).unwrap(), super::super::live::behind(p).unwrap()];
            for (reach, copies) in forms.into_iter().zip([10, 0, 0]) {
                let seq = if copies > 0 { bound.lower_reach(storage, reach) } else { bound.lower_paired(storage, reach) }.unwrap();
                let mut copied = Vec::new();
                for (op, label) in seq.ops.iter().zip(&seq.labels).filter(|(op, _)| !matches!(op, Work::Routed(..))) {
                    for w in op.operands()[1].iter().filter(|w| w.start < place.end && place.start < w.end) {
                        assert!(matches!(op, Work::Kernel(k, ..) if k.file == COPY.0), "{label} writes among the values");
                        assert!(place.start <= w.start && w.end <= place.end);
                        copied.push(w.clone());
                    }
                }
                copied.sort_by_key(|w| w.start);
                assert_eq!(copied.len(), copies);
                assert!(copied.windows(2).all(|w| w[0].end <= w[1].start));
            }
        }
    }

    /// A narrow step finds its place clean: it clears what no narrow step has cleared since anything
    /// else ran, and no more.
    #[test]
    fn the_place_of_the_values_is_cleared_before_the_first_narrow_step() {
        let mut clean = Clean { at: 128, pieces: 0, of: 6, loans: 0 };
        let end = |pieces: u64| 128 + pieces * PIECE;
        assert_eq!(clean.before(Some(128), end(1) - 1, 0).unwrap(), 0..1);
        assert_eq!(clean.before(Some(128), end(1), 0).unwrap(), 1..1);
        assert_eq!(clean.before(Some(128), end(5) + 1, 0).unwrap(), 1..6);
        assert_eq!(clean.before(Some(128), end(2), 0).unwrap(), 2..2);
        assert!(clean.before(Some(128), end(6), 0).unwrap().is_empty());
        // a prompt tile, or a step with its values elsewhere
        assert!(clean.before(None, end(1), 0).unwrap().is_empty());
        assert_eq!(clean.before(Some(128), end(3), 0).unwrap(), 0..3);
        assert!(clean.before(Some(0), end(1), 0).unwrap().is_empty());
        assert_eq!(clean.before(Some(128), end(1), 0).unwrap(), 0..1);
        // after a loan nothing is clean, once for each, also when several were given
        assert_eq!(clean.before(Some(128), end(1), 1).unwrap(), 0..1);
        assert!(clean.before(Some(128), end(1), 1).unwrap().is_empty());
        assert_eq!(clean.before(Some(128), end(2), 3).unwrap(), 0..2);
        // (also when the step behind the loan takes no groups)
        assert!(clean.before(None, end(1), 4).unwrap().is_empty());
        assert_eq!(clean.before(Some(128), end(1), 4).unwrap(), 0..1);
        assert!(clean.before(Some(128), end(6) + 1, 4).is_err());

        let all = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap().backing();
        let (zero, area) = (all.subspan(0, PIECE).unwrap(), all.subspan(PIECE, 2 * PIECE + 4096).unwrap());
        assert_eq!(pieces(area, zero).unwrap().len(), 3);
        assert!(pieces(area, zero.subspan(0, PIECE - 128).unwrap()).is_err());
        assert!(pieces(all, zero).is_err());
    }

    /// A row of 0, whose value a step picks or not: what the copies leave is times 0, and behind a step whose
    /// scores are not finite, or that nobody looked at, the next one finds zeros.
    #[test]
    fn a_value_that_is_not_finite_never_meets_another_step() {
        for looked in [true, false] {
            for bad in [f32::NAN, f32::INFINITY] {
                let mut place = [0f32; 4];
                let mut clean = Clean { at: 0, pieces: 0, of: 1, loans: 0 };
                let mut unread = false;
                let mut step = |picked: &[(usize, f32)], look: bool| {
                    if unread {
                        clean.pieces = 0;
                    }
                    if !clean.before(Some(0), PIECE, 0).unwrap().is_empty() {
                        place = [0.; 4];
                    }
                    picked.iter().for_each(|&(slot, value)| place[slot] = value);
                    let sum: f32 = place.iter().enumerate().map(|(i, v)| v * f32::from(picked.iter().any(|p| p.0 == i))).sum();
                    unread = !look;
                    if look && !sum.is_finite() {
                        clean.pieces = 0;
                    }
                    sum
                };
                assert_eq!(step(&[(0, 1.), (1, 2.)], true), 3.);
                assert!(!step(&[(2, bad)], looked).is_finite());
                assert_eq!(step(&[(0, 5.)], true), 5., "{looked} {bad}");
            }
        }
    }

    #[test]
    fn a_load_says_what_its_clears_cost() {
        let ms = std::time::Duration::from_millis;
        let mut spent = Spent::default();
        spent.add(0, ms(9));
        assert_eq!(spent.line(), None);
        spent.add(3, ms(2));
        spent.add(1, ms(1));
        assert_eq!(spent.line().unwrap(), "2 of 3 reply steps cleared the place of their values first: 128.0 MiB and 1.500 ms each, 3.0 ms in all");
    }

    /// Only a context whose rows the short selection can search takes it.
    #[test]
    fn a_long_context_takes_the_long_selection() {
        for (ctx, file) in [(65_536, SELECT_SHORT.0), (SHORT, SELECT_SHORT.0), (SHORT + KV_CHUNK, SELECT.0), (1 << 20, SELECT.0)] {
            let mut p = RowsPlan::build_replay_ctx(&crate::engine::qwen4::tests::spec_35b(), 1, ctx).unwrap();
            p.group(8 * KV_CHUNK).unwrap();
            let files: Vec<_> = step(&p).ops.iter().filter_map(|op| if let Work::Kernel(k, ..) = op { k.file.contains("select").then_some(k.file) } else { None }).collect();
            assert_eq!(files, vec![file; 10], "{ctx}");
        }
    }
}

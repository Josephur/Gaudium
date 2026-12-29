//! Tokens from the best scores of a logits row, without reading the row.
//!
//! The kernel keeps the [`KEPT`] largest scores of each of a row's 128 lanes (the tokens whose
//! numbers agree modulo 128) with their places, and the largest score it left out. Let the bound
//! be the largest score left out of any lane: every token above it is listed. The largest token,
//! or a draw whose support begins above the bound, is then the one of the whole row, bit for bit.
//! In every other case [`pick`] gives none and the caller reads the row.
//!
//! A list takes 3.5 KB, a row of 200,000 scores 400 KB. A row runs on one core, 24 at a time.
use crate::{
    engine::{graph_shared::softcap_bf16_keeping_top, direct_abi::{dense, pin, space, Program, Sig, TableKernel, TableKernels, TableTexts}, direct_prefix, direct_refusal::preparation_failed, qwen4::direct::device::Lease},
    fp8::bf16_to_f32,
    logit_row::Near,
    sampler::{
        draw, key_ceil, search_step, totals, val_of_key, DevSampleParams, SampleResult, SearchState,
        F_GREEDY, F_MINP, F_TOPP, NEG, NIT, PINF,
    },
};
use g2cf_exec::{
    arena::Span,
    packets::{dag::{Node, Operation}, PacketError},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Element::Bf16,
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
        Tensor,
    },
};
use std::path::Path;

pub(crate) const FILE: &str = "direct_row_list_gaudi2.o";
pub(crate) const ROW_LIST_PIN: [u8; 48] = pin("338a10aadb4af5fb90d027481eef2210ec5ae24716c4a28079a162ef38ffe9e8b7a34d43f3ad05214d9e5b775a6beae0");
/// The scores kept of each lane.
const KEPT: usize = 6;
pub(crate) const LANES: usize = 128;
/// The keys, their vectors, the largest key left out and the smallest key, 128 lanes each.
const PLANES: usize = 2 * KEPT + 2;
/// Bytes of a row's list on the card.
pub(crate) const LIST_BYTES: u64 = (2 * LANES * PLANES) as u64;
/// The keys of the largest and the smallest finite BF16 number.
const FINITE: std::ops::RangeInclusive<i16> = -0x7F80..=0x7F7F;
/// A list says little about a wider top-k: some lane then holds more than [`KEPT`] of its tokens.
const WIDEST: i32 = 128;

pub(crate) const OPS: &[Operand] = &[Input(Bf16), Output(Bf16)];

/// Whether the kernel lists rows of `scores` scores.
pub(crate) const fn lists(scores: u32) -> bool {
    scores > 0 && scores.is_multiple_of(LANES as u32) && scores / (LANES as u32) <= i16::MAX as u32
}

/// The steps of a launch of `rows` rows.
pub(crate) const fn steps(rows: u32) -> IndexSpace {
    space([rows, 1, 1, 1, 1], [rows.div_ceil(24), 1, 1, 1, 1])
}

/// The launch for `T` rows of `V` scores.
struct Shape<const V: u32, const T: u32>;

impl<const V: u32, const T: u32> Shape<V, T> {
    // TODO(rusty-bends-overhaul): one point a row, whole vectors, and every row's list is a range of its own.
    const SPACE: IndexSpace = {
        assert!(lists(V));
        steps(T)
    };
    const SIG: Sig = Sig {
        ops: OPS,
        dims: &[&[V, T], &[LANES as u32, PLANES as u32, T]],
        space: Self::SPACE,
        scalars: &[V / LANES as u32],
    };
}

/// The program that lists `T` rows of `V` BF16 scores: the rows (`[T][V]`, whole vectors, what
/// lies behind the vocabulary finite) and the lists ([`LIST_BYTES`] a row, 16-bit words).
pub(crate) fn program<const V: u32, const T: u32>() -> Program {
    Program {
        file: FILE,
        spec: KernelSpec {
            text_sha384: ROW_LIST_PIN,
            operands: Shape::<V, T>::SIG.ops,
            scalar_words: 1,
            validate: |x, p, g| Shape::<V, T>::SIG.validate(x, p, g),
        },
        sig: &Shape::<V, T>::SIG,
    }
}

/// The operands of the launch for a number of rows known at run time: their kinds and shapes, and its scalars.
pub(crate) fn operands(scores: u32, rows: u32) -> (Vec<(Operand, Vec<u32>)>, Vec<u32>) {
    assert!(lists(scores));
    (OPS.iter().copied().zip(shapes(scores, rows)).collect(), vec![scores / LANES as u32])
}

/// The kernel for engines whose other programs do not hold it.
static KERNEL: [TableKernel; 1] = [TableKernel { file: FILE, pin: ROW_LIST_PIN, operands: OPS, scalars: 1, validate: checked }];

// TODO(rusty-bends-overhaul): a launch reads whole rows of one size and writes the list of each to a range of its own.
fn checked(args: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [rows, out] = args else { return Err(PacketError::Job) };
    let (scores, count) = (rows.size[0], rows.size[1]);
    if !lists(scores) || count == 0 || scalars != [scores / LANES as u32] || *space != steps(count) || rows.buffer.overlaps(out.buffer) {
        return Err(PacketError::Job);
    }
    dense(rows, &[scores, count], 2)?;
    dense(out, &[LANES as u32, PLANES as u32, count], 2)
}

/// Lists the rows a step left on the card when a request asks for them: a program of its own beside the steps,
/// so that a step whose tokens the card names itself costs what it did.
pub(crate) struct Lister {
    launches: Vec<Listing>,
    /// The launch that listed the rows of the last step, and the lists read of it with the row of the first one.
    now: Option<(usize, usize, Vec<u8>)>,
}

/// The text of [`KERNEL`], for an engine that prepares its launches itself ([`prepared`]).
pub(crate) fn texts(kernels: &Path) -> Result<TableTexts, Box<dyn std::error::Error>> {
    TableTexts::load(&KERNEL, kernels)
}

/// The program that writes the lists of `rows` (of `scores` scores each, as [`Lister::build`] says) to `lists`.
// TODO(rusty-bends-overhaul): it reads whole rows of `rows` alone and writes the first of `lists`, one list a row.
pub(crate) fn prepared(session: &mut DagSession, table: &TableKernels<'_>, scores: u32, rows: Span, lists: Span) -> Result<PreparedDag, Box<dyn std::error::Error>> {
    let count = u32::try_from(rows.bytes() / (2 * u64::from(scores)))?;
    let ([own, out], words) = (shapes(scores, count), [scores / LANES as u32]);
    let lists = lists.subspan(0, u64::from(count) * LIST_BYTES)?;
    let program = session.prepare(|b| {
        let launch = table.launch(b, 0, &[(rows, &own), (lists, &out)], &words, steps(count))?;
        Ok(vec![Node { op: Operation::Tpc(launch), after: vec![] }])
    })?;
    if let Err(e) = session.verify_program(&program) {
        return Err(preparation_failed(e, session.release(program)));
    }
    Ok(program)
}

/// A program that lists the rows of one buffer, and where in `hbm` it leaves the lists.
struct Listing {
    program: PreparedDag,
    hbm: ResidentBuffer,
    lists: Span,
}

impl Lister {
    /// `launches`: the allocation of the lists, the rows of `scores` scores each (whole vectors, what lies behind the
    /// vocabulary finite), and where in that allocation their lists go ([`LIST_BYTES`] a row).
    pub(crate) fn build(session: &mut DagSession, kernels: &Path, scores: u32, launches: &[(ResidentBuffer, Span, Span)]) -> Result<Self, Box<dyn std::error::Error>> {
        if !lists(scores) {
            return Err(format!("no lists of rows of {scores} scores").into());
        }
        let texts = texts(kernels)?;
        let table = texts.stage(session)?;
        let mut made = Vec::with_capacity(launches.len());
        for &(hbm, rows, lists) in launches {
            match prepared(session, &table, scores, rows, lists) {
                Ok(program) => made.push(Listing { program, hbm, lists }),
                // TODO(rusty-bends-overhaul): a list of launches that is not whole leaves no program behind.
                Err(e) => return Err(preparation_failed(e, direct_prefix::release(session, made.into_iter().map(|l| l.program)))),
            }
        }
        Ok(Self { launches: made, now: None })
    }

    /// None: every row is read.
    pub(crate) fn none() -> Self {
        Self { launches: vec![], now: None }
    }

    /// The launch that lists the rows from address `at` on, `count` at least, among launches made for `rows`.
    pub(crate) fn of(rows: &[Span], at: Span) -> Option<usize> {
        rows.iter().position(|r| r.address() == at.address() && r.bytes() >= at.bytes())
    }

    /// The buffers of `rows` that need a launch: each address once, with the most rows it has.
    // TODO(rusty-bends-overhaul): every buffer of `rows` starts where one of these does and is no longer.
    pub(crate) fn distinct(rows: impl IntoIterator<Item = Span>) -> Vec<Span> {
        let mut all: Vec<Span> = Vec::new();
        for r in rows {
            match all.iter_mut().find(|a| a.address() == r.address()) {
                Some(a) if a.bytes() < r.bytes() => *a = r,
                Some(_) => {}
                None => all.push(r),
            }
        }
        all
    }

    /// A step wrote new rows: no list made before is one of theirs.
    pub(crate) fn stale(&mut self) {
        self.now = None;
    }

    /// The list of row `row` of launch `i`, whose rows a step wrote after the last [`Self::stale`]. They are listed
    /// once, and read `together` at a time. `lease`: the card's grant, looked at before a program runs.
    // TODO(rusty-bends-overhaul): a list is one of the rows the last step wrote, and no program runs without the grant.
    pub(crate) fn row(&mut self, session: &mut DagSession, lease: &Lease, i: usize, row: usize, together: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let at = self.launches.get(i).ok_or("no program lists these rows")?;
        if self.now.as_ref().is_none_or(|n| n.0 != i) {
            lease.before_program()?;
            session.run(&at.program)?;
            self.now = Some((i, 0, vec![]));
        }
        let (_, first, read) = self.now.as_mut().ok_or("no lists")?;
        if !(*first..*first + read.len() / LIST_BYTES as usize).contains(&row) {
            *first = row / together.max(1) * together.max(1);
            let part = at.lists.subspan(*first as u64 * LIST_BYTES, together.max(1) as u64 * LIST_BYTES)?;
            session.audit_sobs()?;
            *read = session.download_range(at.hbm, part.address() - at.hbm.address(), part.bytes())?;
        }
        Ok(of_row(read, row - *first)?.to_vec())
    }

    /// The lists of all rows of launch `i` as they are now.
    pub(crate) fn all(&mut self, session: &mut DagSession, lease: &Lease, i: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.stale();
        let at = self.launches.get(i).ok_or("no program lists these rows")?;
        lease.before_program()?;
        session.run(&at.program)?;
        session.audit_sobs()?;
        Ok(session.download_range(at.hbm, at.lists.address() - at.hbm.address(), at.lists.bytes())?)
    }
}

/// The shapes of a launch's rows and lists.
fn shapes(scores: u32, rows: u32) -> [Vec<u32>; 2] {
    [vec![scores, rows], vec![LANES as u32, PLANES as u32, rows]]
}

/// The list of row `row` among the lists of one launch.
pub(crate) fn of_row(lists: &[u8], row: usize) -> Result<&[u8], String> {
    let whole = lists.chunks_exact(LIST_BYTES as usize).nth(row);
    whole.ok_or_else(|| format!("no list of row {row} in {} bytes", lists.len()))
}

/// Whether lists can give the tokens of a request: greedy (`None`), or sampled over a top-k they cover.
pub(crate) fn serves(sampled: Option<&DevSampleParams>) -> bool {
    sampled.is_none_or(|dev| supported(dev) && dev.i[0] <= WIDEST)
}

/// The token of a row from its list: the largest score's (`None`), or the draw at `seq_pos`.
/// `Ok(None)`: the list does not decide it, or the row holds a score that is no finite number.
// TODO(rusty-bends-overhaul): a token only where the whole row gives the same one: it, and every token its draw weighs, lie above the largest score left out.
pub(crate) fn pick(list: &[u8], vocab: usize, sampled: Option<&DevSampleParams>, seq_pos: u32) -> Result<Option<u32>, String> {
    let words = planes(list)?;
    let plane = |p: usize| words[p].map(i16::from_le_bytes);
    if !finite(words) {
        return Ok(None);
    }
    let bound = plane(PLANES - 2).into_iter().fold(i16::MIN, i16::max);
    let mut near: Vec<(i16, i32)> = Vec::with_capacity(LANES * KEPT);
    for k in 0..KEPT {
        let at = plane(KEPT + k);
        let above = plane(k).into_iter().enumerate().filter(|e| e.1 > bound);
        let before = near.len();
        near.extend(above.map(|(lane, key)| (key, token(at[lane], lane))));
        // a lane's keys fall from place to place
        if near.len() == before {
            break;
        }
    }
    near.retain(|e| (e.1 as usize) < vocab);
    let Some(dev) = sampled else {
        // the first token of the largest score, whatever the sign of a zero
        let first = near.into_iter().reduce(|a, b| if score(b.0) > score(a.0) || score(b.0) == score(a.0) && b.1 < a.1 { b } else { a });
        return Ok(first.filter(|e| score(e.0) > score(bound)).map(|e| e.1 as u32));
    };
    Ok(drawn(near, bound, vocab, dev, seq_pos).map(|t| t as u32))
}

/// The planes of a list ([`PLANES`]).
fn planes(list: &[u8]) -> Result<&[[[u8; 2]; LANES]; PLANES], String> {
    let words = list.as_chunks::<2>().0.as_chunks::<LANES>().0;
    let words = words.try_into().ok().filter(|_| list.len() as u64 == LIST_BYTES);
    words.ok_or_else(|| format!("a list of {} bytes", list.len()))
}

/// Whether every score of the row is a finite number.
fn finite(words: &[[[u8; 2]; LANES]; PLANES]) -> bool {
    let plane = |p: usize| words[p].map(i16::from_le_bytes);
    plane(0).iter().all(|k| k <= FINITE.end()) && plane(PLANES - 1).iter().all(|k| k >= FINITE.start())
}

fn token(vector: i16, lane: usize) -> i32 {
    i32::from(vector) * LANES as i32 + lane as i32
}

/// All a list says of its row: the listed tokens, their scores, and the key of the largest score each lane
/// leaves out (`i16::MIN`: none). None: the row holds a score that is no finite number.
// TODO(rusty-bends-overhaul): every token of the vocabulary is listed with its score or has at most its lane's bound.
pub(crate) fn part(list: &[u8], vocab: usize) -> Result<Option<(Vec<i32>, Vec<u16>, [i16; LANES])>, String> {
    let words = planes(list)?;
    if !finite(words) {
        return Ok(None);
    }
    let (mut ids, mut bits) = (Vec::with_capacity(LANES * KEPT), Vec::with_capacity(LANES * KEPT));
    for (keys, at) in words[..KEPT].iter().zip(&words[KEPT..]) {
        for (lane, (&key, &at)) in keys.iter().zip(at).enumerate() {
            let (key, id) = (i16::from_le_bytes(key), token(i16::from_le_bytes(at), lane));
            // (a lane of few tokens leaves places empty)
            if key != i16::MIN && (id as usize) < vocab {
                ids.push(id);
                bits.push(bits_of(key));
            }
        }
    }
    Ok(Some((ids, bits, words[PLANES - 2].map(i16::from_le_bytes))))
}

/// The list of a row as the host reads it where the model caps its scores behind the card's list of them
/// ([`softcap_bf16_keeping_top`]) and has scores for the first `scored` tokens alone. None: a score that is no
/// finite number, or a list that does not hold the largest one.
///
/// Neither the cap nor the step below the capped top lets a smaller score pass a larger one, so what a lane
/// leaves out is still below what it lists, and at most its capped bound.
// TODO(rusty-bends-overhaul): every token below `scored` is listed with its score of the capped row, or that is at most its lane's bound.
pub(crate) fn capped(list: &[u8], scored: usize, cap: f32) -> Result<Option<Vec<u8>>, String> {
    let words = planes(list)?;
    if !finite(words) {
        return Ok(None);
    }
    let mut out = words.map(|p| p.map(i16::from_le_bytes));
    for lane in 0..LANES {
        let mut kept = 0;
        for k in 0..KEPT {
            let (key, at) = (out[k][lane], out[KEPT + k][lane]);
            (out[k][lane], out[KEPT + k][lane]) = (i16::MIN, 0);
            if key != i16::MIN && (token(at, lane) as usize) < scored {
                (out[kept][lane], out[KEPT + kept][lane]) = (key, at);
                kept += 1;
            }
        }
        // (what is not scored has the lowest score there is)
        out[PLANES - 2][lane] = out[PLANES - 2][lane].max(*FINITE.start());
    }
    let largest = |planes: &[[i16; LANES]]| planes.iter().flatten().copied().fold(i16::MIN, i16::max);
    let (top, left) = (largest(&out[..1]), largest(&out[PLANES - 2..PLANES - 1]));
    if top == i16::MIN || score(left) > score(top) {
        return Ok(None);
    }
    let mut keys: Vec<u16> = vec![bits_of(top)];
    keys.extend(out[..KEPT].iter().chain([&out[PLANES - 2]]).flatten().map(|&k| bits_of(k.max(*FINITE.start()))));
    softcap_bf16_keeping_top(&mut keys, cap);
    let mut keys = keys.into_iter().skip(1).map(key_of);
    for (p, plane) in out.iter_mut().enumerate().filter(|e| e.0 < KEPT || e.0 == PLANES - 2) {
        for key in plane {
            let new = keys.next().ok_or("a list without its keys")?;
            // (an empty place stays one)
            if p == PLANES - 2 || *key != i16::MIN {
                *key = new;
            }
        }
    }
    Ok(Some(out.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()))
}

/// The score below which the sampler draws nothing, behind the largest key of its row.
pub(crate) fn window(largest: i16, dev: &DevSampleParams) -> f32 {
    val_of_key(floor_key(score(largest), dev))
}

/// The sampler's key below which no token of a row can be drawn, by the row's largest score `m` alone: the end
/// of the window or, without top-p, the min-p floor. Top-p weighs all of the window before min-p cuts it, so
/// with it the scores between the two still move the threshold.
// TODO(rusty-bends-overhaul): never above the key of the threshold `row_support` ends at.
fn floor_key(m: f32, dev: &DevSampleParams) -> i32 {
    let window = key_ceil(m - dev.f[1]);
    if dev.i[3] & (F_MINP | F_TOPP) == F_MINP {
        window.max(key_ceil(m + dev.f[3]))
    } else {
        window
    }
}

/// The draw at `seq_pos` from `near`, every token whose key is above `bound`, where these decide it.
pub(crate) fn drawn(mut near: Vec<(i16, i32)>, bound: i16, vocab: usize, dev: &DevSampleParams, seq_pos: u32) -> Option<i32> {
    let largest = near.iter().map(|e| e.0).max().filter(|_| supported(dev))?;
    let mut tail = bound;
    let top_k = dev.i[0] as usize;
    if (1..=near.len()).contains(&top_k) {
        // the k-th largest score ends the support: nothing below it matters
        near.select_nth_unstable_by_key(top_k - 1, |e| std::cmp::Reverse(e.0));
        let last = near[top_k - 1].0;
        tail = near[top_k..].iter().map(|e| e.0).filter(|&k| k < last).fold(bound, i16::max);
        near.retain(|e| e.0 >= last);
    } else if window(largest, dev) <= score(bound) {
        // the sampler's window reaches below the bound, and fewer than top-k tokens lie above it
        return None;
    }
    let (bits, ids): (Vec<u16>, Vec<i32>) = near.into_iter().map(|(k, id)| (bits_of(k), id)).unzip();
    match sample_entries(&ids, &bits, score(tail), bits_of(tail), vocab, dev, seq_pos) {
        ShortlistOutcome::Exact(drawn) => Some(drawn.token as i32),
        ShortlistOutcome::NonFinite | ShortlistOutcome::Fallback(_) => None,
    }
}

/// The BF16 bits of a key of the kernel: the bits as an integer, whose low 15 are turned when the sign is set.
pub(crate) fn bits_of(key: i16) -> u16 {
    (if key < 0 { key ^ i16::MAX } else { key }) as u16
}

/// The key of a score, given by its BF16 bits ([`bits_of`]).
pub(crate) fn key_of(bits: u16) -> i16 {
    (if bits >> 15 == 1 { bits ^ 0x7FFF } else { bits }) as i16
}

/// The score of a key; an empty place is below every score.
pub(crate) fn score(key: i16) -> f32 {
    if key == i16::MIN {
        f32::NEG_INFINITY
    } else {
        bf16_to_f32(bits_of(key))
    }
}

/// Why a part of a row did not decide its token, so that the whole row is needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    /// Parameters are outside the proven exact subset (greedy, a top-k wider than the part, or
    /// non-finite `temperature` / `DELTA * T`).
    UnsupportedParams,
    /// Metadata or ordering violated a structural invariant.
    MalformedRow,
    /// No valid entries, or `max_logit <= NEG` (`-1e30`).
    EmptyOrUnderflowMax,
    /// Unused search lanes use a finite sentinel. A zero maximum may
    /// also depend on the exact order in which signs of zero were seen.
    AmbiguousMaximum,
    /// Support threshold `thr_A <= tail_max`: ties or truncation may cross the end of the
    /// part (including `-0.0` / `+0.0` ties across it).
    TiedOrTruncatedSupport,
    /// Defensive guard: no candidate survived `>= thr` with finite score `> NEG`.
    EmptySupport,
}

/// What host sampling from a part of a row says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShortlistOutcome {
    /// Mathematically proven bit-for-bit identical to
    /// `crate::sampler::sample_row(full_row, dev, 0, seq_pos, true)`, but for the search's `state` where a
    /// min-p floor above the part's end decides in place of a top-k.
    Exact(SampleResult),
    /// At least one BF16 element in `0..vocab` was NaN or ±Inf (`(bits & 0x7F80) == 0x7F80`).
    NonFinite,
    /// Cannot prove exactness from the part alone; caller MUST read the full BF16 row.
    Fallback(FallbackReason),
}

/// The device sampling settings are ones [`sample_entries`] can prove: sampled, all of them finite.
pub(crate) fn supported(dev: &DevSampleParams) -> bool {
    let [inv_t, delta_t, top_p, min_p_cut, ..] = dev.f;
    (dev.i[3] & F_GREEDY) == 0
        && dev.i[0] >= 0
        && inv_t.is_finite()
        && inv_t > 0.0
        && delta_t.is_finite()
        && delta_t >= 0.0
        && (dev.i[3] & F_TOPP == 0 || (top_p > 0.0 && top_p <= 1.0))
        && (dev.i[3] & F_MINP == 0 || (min_p_cut.is_finite() && min_p_cut <= 0.0))
}

/// The draw of [`crate::sampler::sample_row`] from a part of the row: `ids` / `bits` hold every
/// token whose score may be above `tail_max` (`tail_bits` its BF16), and at least top-k of them
/// reach it, unless the sampler's window or its min-p floor ([`floor_key`]) ends above it.
// TODO(rusty-bends-overhaul): Never emit a token unless thr_A > tail_max strictly and every entry at or above thr_A is listed.
pub(crate) fn sample_entries(
    ids: &[i32],
    bits: &[u16],
    tail_max: f32,
    tail_bits: u16,
    vocab: usize,
    dev: &DevSampleParams,
    seq_pos: u32,
) -> ShortlistOutcome {
    let n = ids.len();
    if n == 0 {
        return ShortlistOutcome::Fallback(FallbackReason::EmptyOrUnderflowMax);
    }
    let inv_t = dev.f[0];
    let min_p_cut = dev.f[3];

    // Exact row maximum `m` (matches `sampler::row_support`, including `-0.0` vs `+0.0`).
    let mut m = NEG;
    for &b in bits {
        m = m.max(bf16_to_f32(b));
    }
    if !m.is_finite() || m <= NEG {
        return ShortlistOutcome::Fallback(FallbackReason::EmptyOrUnderflowMax);
    }

    // Phase A (rounds 0..NIT): exact 16-ary threshold search for top_k.
    // TODO(rusty-bends-overhaul): unused threshold lanes must be strictly
    // above every logit. The full sampler also fixes the sign of a zero
    // maximum by its block and token order, which the shortlist reorders.
    if m >= PINF
        || (m == 0.0
            && bits.contains(&0)
            && (bits.contains(&0x8000) || tail_bits == 0x8000))
    {
        return ShortlistOutcome::Fallback(FallbackReason::AmbiguousMaximum);
    }
    let mut st = SearchState {
        max_logit: m,
        ..SearchState::default()
    };
    let listed = Near { ids: Vec::new(), logits: bits.iter().map(|&b| bf16_to_f32(b)).collect() };
    for round in 0..NIT {
        st = search_step(round, st, dev, true, |tv, phase_b| totals(vocab, &listed, m, inv_t, tv, phase_b));
    }
    // (a top-k the part cannot count ends at or below `tail_max`: the floor then is the threshold)
    let k_a = st.lo.max(floor_key(m, dev));
    let thr_a = val_of_key(k_a);
    // Strict IEEE-754 `>`: rejects ties at the cutoff (including `+0.0` vs `-0.0`).
    if !thr_a.is_finite() || thr_a <= tail_max || thr_a > m {
        return ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport);
    }

    // All tokens in `0..vocab` with `l >= thr_a` are inside `row[..n]`, by ascending ID as in a
    // whole row.
    let mut active: Vec<(u32, f32)> = ids.iter().map(|&id| id as u32).zip(listed.logits).filter(|e| e.1 >= thr_a).collect();
    active.sort_unstable_by_key(|e| e.0);
    let (ids, logits) = active.into_iter().unzip();
    let mut near = Near { ids, logits };

    // Phase B (rounds NIT..2*NIT): the whole row's top_p search, whose other tokens add nothing.
    for round in NIT..2 * NIT {
        st = search_step(round, st, dev, true, |tv, phase_b| totals(vocab, &near, m, inv_t, tv, phase_b));
    }

    let mut tau = st.lo;
    if (dev.i[3] & F_MINP) != 0 {
        let km = key_ceil(m + min_p_cut);
        if km > tau {
            tau = km;
        }
    }
    let thr = val_of_key(tau);

    // Position-keyed Gumbel-max draw in strictly ascending token ID order.
    if !thr.is_finite() || thr < thr_a || thr > m {
        return ShortlistOutcome::Fallback(FallbackReason::EmptySupport);
    }
    near.raise(thr);
    let result = draw(&near, dev, seq_pos, true, st, tau);
    if !result.z_best.is_finite() || result.z_best <= NEG {
        return ShortlistOutcome::Fallback(FallbackReason::EmptySupport);
    }
    ShortlistOutcome::Exact(result)
}

/// What the kernel writes for a row of whole vectors, by its definition: every lane sorted.
#[cfg(test)]
pub(crate) fn list_of(row: &[u16]) -> Vec<u8> {
    assert!(row.len().is_multiple_of(LANES));
    let mut words = vec![0i16; LANES * PLANES];
    for lane in 0..LANES {
        let mut keys: Vec<(i16, i16)> = row.iter().skip(lane).step_by(LANES).enumerate().map(|(v, &b)| (key_of(b), v as i16)).collect();
        words[(PLANES - 1) * LANES + lane] = keys.iter().map(|k| k.0).min().unwrap();
        // among equal scores any may be the one left out: here the later one stays
        keys.sort_by_key(|&(k, v)| std::cmp::Reverse((k, v)));
        keys.resize(keys.len().max(KEPT + 1), (i16::MIN, 0));
        for k in 0..KEPT {
            (words[k * LANES + lane], words[(KEPT + k) * LANES + lane]) = keys[k];
        }
        words[(PLANES - 2) * LANES + lane] = keys[KEPT].0;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        fp8::f32_to_bf16_rne,
        sampler::{key_of_bits, sample_row, SampleParams},
    };
    use g2cf_exec::arena::{Arena, Span};

    /// Pseudo-random numbers (splitmix64).
    fn numbers(mut seed: u64) -> impl FnMut() -> u64 {
        move || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Scores like a model's: a bell of `spread` around -2, whose best tokens are coarse numbers.
    fn row(seed: u64, vocab: usize, spread: f32) -> Vec<u16> {
        let mut next = numbers(seed);
        let bell = |bits: u64| (0..4).map(|i| f32::from((bits >> (16 * i)) as u16) / 65536.0 - 0.5).sum::<f32>();
        (0..vocab).map(|_| f32_to_bf16_rne(bell(next()) * spread - 2.0)).collect()
    }

    fn padded(mut row: Vec<u16>) -> Vec<u16> {
        row.resize(row.len().next_multiple_of(LANES), f32_to_bf16_rne(-1000.0));
        row
    }

    /// A row whose scores the host caps gives the same tokens from its list, changed as the row is.
    #[test]
    fn the_list_of_a_capped_row_is_the_row_capped() {
        let (mut decided, mut tried, mut unlisted) = (0, 0, 0);
        // (narrow rows: the cap makes ties; the last ones of a row are not scored, some of them its largest)
        for (seed, spread, cap) in [(1, 12.0, 30.0), (2, 60.0, 10.0), (3, 200.0, 5.0), (4, 30.0, 0.0), (5, 0.001, 30.0)] {
            let (scored, vocab) = (20_011, 20_100);
            let mut raw = padded(row(seed, vocab, spread));
            for (i, x) in raw.iter_mut().enumerate().skip(scored) {
                *x = f32_to_bf16_rne(if i % 3 == 0 { 90.0 } else { -3.0 });
            }
            let mut whole = raw[..scored].to_vec();
            softcap_bf16_keeping_top(&mut whole, cap);
            whole.resize(vocab, 0xff7f);
            let Some(list) = capped(&list_of(&raw), scored, cap).unwrap() else {
                unlisted += 1;
                continue;
            };
            let (ids, bits, left) = part(&list, vocab).unwrap().unwrap();
            assert!(ids.iter().zip(&bits).all(|(&id, &b)| whole[id as usize] == b));
            for (id, &b) in whole.iter().enumerate().filter(|e| !ids.contains(&(e.0 as i32))) {
                assert!(key_of(b) <= left[id % LANES], "token {id}");
            }
            let best = pick(&list, vocab, None, 0).unwrap();
            let top = whole.iter().map(|&b| bf16_to_f32(b)).fold(f32::MIN, f32::max);
            assert!(best.is_none_or(|t| t as usize == whole.iter().position(|&b| bf16_to_f32(b) == top).unwrap()));
            for (i, dev) in settings(seed, vocab).iter().enumerate() {
                tried += 1;
                if let Some(t) = pick(&list, vocab, Some(dev), i as u32).unwrap() {
                    decided += 1;
                    assert_eq!(t as usize, sample_row(&whole, dev, 0, i as u32, true).token, "{seed} {dev:?}");
                }
            }
        }
        assert!(decided * 3 > tried && unlisted < 2, "{decided} of {tried}, {unlisted} rows without");
        // zeros of both signs are one score, and the first of them is the row's
        for signs in [[0x8000, 0x0000], [0x0000, 0x8000]] {
            let mut zeros = vec![f32_to_bf16_rne(-1.0); 20 * LANES];
            zeros[..2].copy_from_slice(&signs);
            let list = capped(&list_of(&zeros), zeros.len(), 30.0).unwrap().unwrap();
            assert_eq!([&list_of(&zeros), &list].map(|l| pick(l, zeros.len(), None, 0).unwrap()), [Some(0); 2]);
            // one lane full of zeros leaves some out: the first may be among them
            (0..20).for_each(|v| zeros[v * LANES] = 0x8000);
            zeros[LANES] = 0;
            assert_eq!(pick(&list_of(&zeros), zeros.len(), None, 0), Ok(None));
        }
        let mut bad = padded(row(9, 5_000, 10.0));
        bad[77] = 0x7fc0;
        assert_eq!(capped(&list_of(&bad), 5_000, 30.0), Ok(None));
    }

    fn check(row: &[u16], dev: &DevSampleParams, pos: u32) -> bool {
        let got = pick(&list_of(&padded(row.to_vec())), row.len(), Some(dev), pos).unwrap();
        got.inspect(|&t| assert_eq!(t as usize, sample_row(row, dev, 0, pos, true).token, "position {pos}, {dev:?}")).is_some()
    }

    const SETTINGS: [(f32, u64, f32, f32); 10] = [
        (1.0, 64, 0.95, 0.0), (1.0, 20, 0.95, 0.0), (0.7, 20, 0.8, 0.0), (0.6, 128, 1.0, 0.05),
        (1.3, 1, 1.0, 0.0), (2.0, 40, 0.5, 0.1), (0.05, 0, 0.9, 0.0), (1.0, 100, 1.0, 0.0),
        (1.0, 0, 1.0, 0.005), (0.7, 128, 1.0, 0.005),
    ];

    fn settings(seed: u64, vocab: usize) -> Vec<DevSampleParams> {
        let of = |(temperature, top_k, top_p, min_p)| SampleParams { temperature, top_k, top_p, min_p, seed, coupled: true, draft_trunc: true }.to_dev(vocab as u64);
        SETTINGS.map(of).to_vec()
    }

    #[test]
    fn a_draw_from_the_list_is_the_draw_from_the_whole_row() {
        let (mut tried, mut decided) = (0, 0);
        for (seed, vocab) in [(1, 202_048), (2, 202_048), (3, 151_936), (4, 32_000)] {
            for spread in [12.0, 30.0] {
                let row = row(seed, vocab, spread);
                for (i, dev) in settings(seed * 1_000_003, vocab).iter().enumerate() {
                    tried += 1;
                    decided += u32::from(check(&row, dev, 40 + i as u32));
                }
            }
        }
        assert!(decided * 10 >= tried * 9, "{decided} of {tried} rows decided");
    }

    /// Without a top-k the min-p floor ends the support: the list decides wherever its bound is below that
    /// floor, also where the floor is a score many tokens share, and nowhere else.
    #[test]
    fn a_min_p_floor_above_the_bound_decides_the_draw() {
        let of = |temperature, top_k, top_p, min_p, seed| SampleParams { temperature, top_k, top_p, min_p, seed, ..Default::default() }.to_dev(131_072);
        let (mut told, mut asked) = (0, 0);
        for seed in 0..12 {
            let row = row(seed, 131_072, 30.0);
            for (t, k, p) in [(1.0, 0, 0.005), (0.7, 0, 0.005), (1.0, 0, 1.0), (1.0, 64, 0.05), (1.0, 128, 0.005)] {
                asked += 1;
                told += u32::from(check(&row, &of(t, k, 1.0, p, seed), seed as u32));
            }
            // the same rows without the floor, or with a top-p that weighs what lies below it
            for dev in [of(1.0, 0, 1.0, 0.0, seed), of(1.0, 0, 0.95, 0.005, seed)] {
                assert!(!check(&row, &dev, seed as u32));
            }
        }
        assert!(told * 10 >= asked * 9, "{told} of {asked}");
        // the tokens at the floor itself: `at` of them in lane 9, which keeps six, behind the largest score
        let best = 8.0f32;
        for (min_p, step) in [(0.5f32, 0.0f32), (0.005, 0.0), (0.005, 0.03125), (0.005, -0.03125)] {
            let dev = of(1.0, 0, 1.0, min_p, 3);
            let floor = val_of_key(key_ceil(best + dev.f[3]));
            for at in [1, KEPT - 1, KEPT, KEPT + 1, 40] {
                let mut row = vec![f32_to_bf16_rne(-20.0); 131_072];
                row[77] = f32_to_bf16_rne(best);
                (0..at).for_each(|v| row[9 + LANES * (v + 2)] = f32_to_bf16_rne(floor + step));
                let reaches = bf16_to_f32(row[9 + LANES * 2]) >= floor;
                let got = (0..64).filter(|&pos| check(&row, &dev, pos)).count();
                assert_eq!(got, if at > KEPT && reaches { 0 } else { 64 }, "{at} tokens {step} from the floor of {min_p}");
            }
        }
    }

    #[test]
    fn rows_of_equal_scores_are_drawn_from_the_list_only_when_it_holds_them_all() {
        // steps of a quarter: many tokens share the score at which the support ends
        let mut next = numbers(9);
        let (mut told, mut asked) = (0, 0);
        for round in 0..60 {
            let vocab = [2_048, 5_000, 700][round % 3];
            let steps = [40, 400, 4][round / 3 % 3];
            let row: Vec<u16> = (0..vocab).map(|_| f32_to_bf16_rne((next() % steps) as f32 / 4.0 - 3.0)).collect();
            for dev in settings(round as u64, vocab) {
                asked += 1;
                told += u32::from(check(&row, &dev, round as u32));
            }
        }
        assert!(told > 0 && told < asked);
    }

    #[test]
    fn zeros_of_both_signs_and_the_smallest_numbers_keep_their_order() {
        let mut next = numbers(5);
        for round in 0..40u32 {
            let near = [0x0000u16, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080];
            let row: Vec<u16> = (0..3_000).map(|_| match next() % 40 { k if k < u64::from(round % 7) => near[(next() % 6) as usize], _ => 0xC000 | (next() % 0x100) as u16 }).collect();
            for dev in settings(u64::from(round), row.len()) {
                check(&row, &dev, round);
            }
            let list = list_of(&padded(row.clone()));
            if let Some(t) = pick(&list, row.len(), None, 0).unwrap() {
                let first = (0..row.len()).max_by_key(|&i| (key_of_bits(u32::from(row[i])), std::cmp::Reverse(i))).unwrap();
                assert_eq!(t as usize, first);
            }
        }
    }

    #[test]
    fn the_largest_score_is_the_first_token_that_has_it_or_undecided() {
        let mut row = row(8, 202_048, 20.0);
        // (the row's own scores end at 38)
        let largest = f32_to_bf16_rne(50.0);
        for at in [202_047, 90_000, 777] {
            row[at] = largest;
            assert_eq!(pick(&list_of(&padded(row.clone())), row.len(), None, 0).unwrap(), Some(at as u32));
        }
        // more equal ones in a lane than it keeps
        for v in 0..KEPT + 1 {
            row[5 + v * LANES] = largest;
        }
        assert_eq!(pick(&list_of(&padded(row.clone())), row.len(), None, 0).unwrap(), None);
        // what lies behind the vocabulary is no token
        let mut wide = padded(row);
        *wide.last_mut().unwrap() = f32_to_bf16_rne(99.0);
        assert_eq!(pick(&list_of(&wide), 202_048, None, 0).unwrap(), None);
        let few = padded(vec![largest; 300]);
        assert_eq!(pick(&list_of(&few), 300, None, 0).unwrap(), Some(0));
    }

    #[test]
    fn a_score_that_is_no_finite_number_leaves_the_row_to_the_caller() {
        let good = row(6, 20_000, 20.0);
        let dev = settings(1, good.len())[0];
        assert!(check(&good, &dev, 3));
        for odd in [0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0xFFFF, 0x7FFF] {
            for at in [0, 9_999, 19_999] {
                let mut bad = good.clone();
                bad[at] = odd;
                let list = list_of(&padded(bad));
                assert_eq!((pick(&list, 20_000, Some(&dev), 3).unwrap(), pick(&list, 20_000, None, 3).unwrap()), (None, None), "{odd:#x} at {at}");
            }
        }
        // the largest and the smallest finite numbers are fine
        let mut ends = good;
        (ends[4], ends[5]) = (0x7F7F, 0xFF7F);
        assert_eq!(pick(&list_of(&padded(ends)), 20_000, None, 0).unwrap(), Some(4));
    }

    #[test]
    fn requests_outside_the_proof_and_lists_of_another_size_are_refused() {
        let good = row(6, 20_000, 20.0);
        let list = list_of(&padded(good));
        for bad in [&list[..list.len() - 2], &list[..0], &[&list[..], &[0, 0]].concat()[..]] {
            assert!(pick(bad, 20_000, None, 0).is_err());
        }
        let of = |temperature, top_k| SampleParams { temperature, top_k, ..Default::default() }.to_dev(20_000);
        assert!(serves(None) && serves(Some(&of(1.0, 64))) && serves(Some(&of(1.0, 128))) && serves(Some(&of(1.0, 0))));
        assert!(!serves(Some(&of(1.0, 129))) && !serves(Some(&of(0.0, 64))) && !serves(Some(&of(1e-39, 64))));
        // the whole vocabulary at a high temperature is more than a list holds
        assert_eq!(pick(&list, 20_000, Some(&of(1.0, 0)), 0).unwrap(), None);
    }

    #[test]
    fn the_launch_takes_whole_rows_and_gives_each_row_its_own_list() {
        fn holds<const V: u32, const T: u32>() -> usize {
            let p = program::<V, T>();
            let rows = u64::from(V) * u64::from(T) * 2;
            let lists = LIST_BYTES * u64::from(T);
            let all = Arena::hbm(0x1001_6000_8000_0000, 2 * rows).unwrap().backing();
            let span = |at: u64, bytes: u64| all.subspan(at, bytes).unwrap();
            let good = [span(0, rows), span(rows, lists)];
            assert_eq!(p.args(&good).unwrap().len(), 2);
            let bad: [[Span; 2]; 3] = [[good[1], good[0]], [good[0], span(rows - 128, lists)], [good[0], span(rows, lists + 128)]];
            assert!(bad.iter().all(|b| p.args(b).is_err()));
            assert!(p.args_with_scalars(&good, &[V / 128 + 1]).is_err());
            let s = p.sig.space;
            assert_eq!(s.grid[0], T);
            s.grid[0].div_ceil(s.box_size[0]) as usize
        }
        assert_eq!([holds::<202_240, 1>(), holds::<202_240, 16>(), holds::<262_144, 32>()], [1, 16, 16]);
    }
}

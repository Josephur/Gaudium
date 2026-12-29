//! Every byte a target step reads and writes, taken from its call lists, against the waits between
//! the calls. This reads the declared operands: a kernel that touches bytes outside them is caught
//! by its simulator test, not here.
use super::*;
use crate::model_spec::ModelSpec;
use g2cf_exec::{arena::SRAM_BYTES, tpc::Operand};

pub(super) type Bytes = (u64, u64);

struct Use {
    call: usize,
    at: Bytes,
    write: bool,
}

/// What the call reads and writes, the bytes between strided rows included.
pub(super) fn uses(w: &Work) -> Vec<(Bytes, bool)> {
    let span = |s: Span| (s.address(), s.bytes());
    let product = |[a, b, c]: [Bytes; 3]| vec![(a, false), (b, false), (c, true)];
    match w {
        Work::Kernel(p, args, _) => {
            assert_eq!(p.spec.operands.len(), args.len(), "{}", p.file);
            args.iter().zip(p.spec.operands).map(|(t, role)| (span(t.buffer), matches!(role, Operand::Output(_)))).collect()
        }
        Work::Matrix(Operation::Gemm(g)) => product(g.matrix_spans()),
        Work::Matrix(Operation::Fp32(g)) => product(g.matrix_spans()),
        Work::Matrix(Operation::DenseF32(g)) => product(g.matrix_spans()),
        Work::Matrix(Operation::Reduction(g)) => product(g.matrix_spans()),
        // (a bank is a weight, and no call writes one)
        Work::Routed(t, _) => [(t.a(), false), (t.b(), false), (t.routes(), false), (t.c(), true)].map(|(s, w)| (span(s), w)).to_vec(),
        Work::Matrix(_) => panic!("an operation without a footprint"),
    }
}

/// The parts of `at` no span of `by` covers.
fn holes(at: Bytes, mut by: Vec<Bytes>) -> Vec<Bytes> {
    by.sort_unstable();
    let (mut from, end) = (at.0, at.0 + at.1);
    let mut out = vec![];
    for (a, n) in by {
        if a > from && from < end {
            out.push((from, a.min(end) - from));
        }
        from = from.max(a + n);
    }
    if from < end {
        out.push((from, end - from));
    }
    out
}

pub(super) struct Audit {
    /// Reads of bytes no earlier call of the step wrote.
    pub(super) before: Vec<(String, Bytes)>,
    /// Two calls that touch the same bytes, one of them writing, or that write into the same cache
    /// line, with no wait between them.
    races: Vec<(String, String)>,
    /// Two calls with no wait between them of which one reads a cache line and the other writes other
    /// bytes of it: a store changes only the bytes it writes.
    lines: Vec<(String, String)>,
    writes: Vec<Bytes>,
    /// Calls that have no wait between them, neighbours in the list.
    beside: usize,
}

/// `controls` are the explicit waits. The SDK adds a wait of each read for the earlier writes it
/// overlaps, and none for a write, so this does the same.
pub(super) fn audit(ops: &[Work], pairs: &[ParallelGemm], labels: &[String], controls: &[Vec<usize>]) -> Audit {
    let n = ops.len();
    let mut all: Vec<Use> = vec![];
    for (call, w) in ops.iter().enumerate() {
        all.extend(uses(w).into_iter().map(|(at, write)| Use { call, at, write }));
    }
    for p in pairs {
        all.extend(uses(&Work::Matrix(Operation::Gemm(p.second))).into_iter().map(|(at, write)| Use { call: p.node, at, write }));
    }
    all.retain(|u| u.at.1 > 0);
    // (sorted by address, so a use meets only those that start before its end)
    all.sort_by_key(|u| u.at.0);
    let (mut meets, mut shares) = (vec![], vec![]);
    let mut open: Vec<usize> = vec![];
    let line = |x: u64| x / CACHE_LINE;
    for (i, u) in all.iter().enumerate() {
        open.retain(|&j| line(all[j].at.0 + all[j].at.1 - 1) >= line(u.at.0));
        for &j in &open {
            let v = &all[j];
            if v.call == u.call || !(u.write || v.write) {
                continue;
            }
            let (first, last) = if u.call < v.call { (i, j) } else { (j, i) };
            if v.at.0 + v.at.1 > u.at.0 { &mut meets } else { &mut shares }.push((first, last));
        }
        open.push(i);
    }
    let mut waits: Vec<Vec<usize>> = controls.to_vec();
    let mut written: BTreeMap<usize, Vec<Bytes>> = BTreeMap::new();
    for &(first, last) in &meets {
        if all[first].write && !all[last].write {
            waits[all[last].call].push(all[first].call);
            written.entry(last).or_default().push(all[first].at);
        }
    }
    let words = n.div_ceil(64);
    let mut known = vec![vec![0u64; words]; n];
    for i in 0..n {
        for &j in &waits[i] {
            assert!(j < i, "a call waits for a later one");
            let (head, tail) = known.split_at_mut(i);
            tail[0].iter_mut().zip(&head[j]).for_each(|(a, b)| *a |= b);
            tail[0][j / 64] |= 1 << (j % 64);
        }
    }
    let waited = |first: usize, last: usize| known[last][first / 64] >> (first % 64) & 1 == 1;
    let label = |i: usize| labels[all[i].call].clone();
    let open_pairs = |found: &mut dyn Iterator<Item = &(usize, usize)>| -> Vec<(String, String)> {
        found.filter(|&&(a, b)| !waited(all[a].call, all[b].call)).map(|&(a, b)| (label(a), label(b))).collect()
    };
    Audit {
        before: all
            .iter()
            .enumerate()
            .filter(|(_, u)| !u.write)
            .flat_map(|(i, u)| holes(u.at, written.remove(&i).unwrap_or_default()).into_iter().map(move |h| (i, h)))
            .map(|(i, h)| (label(i), h))
            .collect(),
        races: open_pairs(&mut meets.iter().chain(shares.iter().filter(|&&(a, b)| all[a].write && all[b].write))),
        lines: open_pairs(&mut shares.iter().filter(|&&(a, b)| all[a].write != all[b].write)),
        writes: all.iter().filter(|u| u.write).map(|u| u.at).collect(),
        beside: (1..n).filter(|&i| !waited(i - 1, i)).count(),
    }
}


const CONTEXTS: [u64; 2] = [4096, 262_144];

/// One step as the live engine binds it: on the chip where the plan has places there.
struct Bank {
    model: Span,
    slab: Span,
    ids: Span,
    routes: Span,
    chip: Span,
}

fn bank(p: &RowsPlan) -> Result<Bank> {
    let [model, slab, ids, routes] = storage(p)?;
    Ok(Bank { model, slab, ids, routes, chip: Arena::sram(SRAM_BYTES)?.backing() })
}

pub(super) fn inside(s: Span, b: Bytes) -> bool {
    s.address() <= b.0 && b.0 + b.1 <= s.address() + s.bytes()
}

fn check(spec: &ModelSpec, ctx: u64, t: u64) -> Result<()> {
    let p = RowsPlan::build_replay_ctx(spec, t, ctx)?;
    let m = bank(&p)?;
    let taps = crate::engine::qwen4::insight::tap_model(spec);
    for odd in [false, true] {
        let what = format!("T{t} context {ctx} odd {odd}");
        let b = p.bind_on_chip(m.model, m.slab, (p.chip_bytes() > 0).then_some(m.chip))?;
        let s = Bound { p: &p, b, odd, id_lines: m.ids, prefill_commit: false }.lower_paired(m.routes, Reach::whole(&p))?;
        let sections = s.sections(&p)?;
        let [x] = sections.as_slice() else { return Err(format!("{what}: more than one program").into()) };
        let a = audit(x.ops, &x.pairs, x.labels, &x.controls());
        // (a recurrent layer of one row is one kernel instead of four)
        assert!(a.beside > if t == 1 { 400 } else { 500 }, "{what}: {} calls beside another", a.beside);
        assert_eq!((a.races, a.lines), (vec![], vec![]), "{what}");
        // The step finds in its scratch what the host has just put there, nothing else.
        let input = b.tensor("L1_ple_emb", odd)?;
        let tokens = m.ids.subspan(0, t * CACHE_LINE)?;
        for (call, at) in &a.before {
            let given = inside(m.model, *at) || inside(tokens, *at) || inside(input, *at);
            assert!(given, "{what}: {call} reads {at:x?} before the step writes it");
        }
        let weights = m.model.subspan(0, p.layout.weights)?;
        for &w in &a.writes {
            assert!(!overlap(w, weights) && !overlap(w, input) && !overlap(w, tokens), "{what}: writes {w:x?}");
        }
        // What the host, the drafter and the readouts take from the scratch after the step.
        let layers = (0..taps.units).map(|l| (taps.hidden_name)(l));
        let queries = taps.attention_units.iter().map(|&l| (taps.query_name)(l));
        let rows = drafter::LAYERS_OF_INTEREST.iter().map(|l| format!("L{l}_R_out"));
        for name in layers.chain(queries).chain(rows).chain(["tokens".into(), "logits".into()]) {
            let at = b.tensor(&name, odd)?;
            assert_eq!(holes((at.address(), at.bytes()), a.writes.clone()), vec![], "{what}: {name}");
        }
    }
    Ok(())
}

pub(super) fn overlap(a: Bytes, s: Span) -> bool {
    a.0 < s.address() + s.bytes() && s.address() < a.0 + a.1
}

/// Every width and context of one format, a thread each.
#[cfg(test)]
fn steps(spec: &ModelSpec) {
    std::thread::scope(|scope| {
        for ctx in CONTEXTS {
            for t in [1, 2, 4, 8] {
                scope.spawn(move || check(spec, ctx, t).unwrap());
            }
        }
    });
}

#[test]
fn every_read_of_a_bf16_step_follows_its_write() {
    steps(&crate::engine::qwen4::tests::spec_35b());
}

#[test]
fn every_read_of_an_fp8_step_follows_its_write() {
    steps(&super::super::decode::resolved_fp8_spec(true));
}

#[test]
fn every_read_of_a_step_with_fp8_experts_follows_its_write() {
    steps(&super::super::decode::resolved_fp8_spec(false));
}

/// Whether a product and a copy of route words behind it meet in a view alone: that of the copy starts at the
/// cache line of its first word, where the words of the product may end. (`direct_experts` checks the words
/// themselves.)
fn words((product, copy): &(String, String)) -> bool {
    let (Some((a, product)), Some((b, copy))) = (product.rsplit_once('_'), copy.rsplit_once('_')) else { return false };
    a.contains("_mw_") && a != b && matches!(product, "W12" | "W3") && matches!(copy, "pa" | "pb")
}

/// The reply steps of a lane alone and those lanes share, with groups in their attention, and the steps of
/// a lane alone that read their first positions in place: no two calls of a program meet without a wait,
/// and what a program reads of the scratch, a call before it wrote.
/// A step for `used` lanes is without the calls of the slots behind them, which leaves no two others
/// without a wait.
// TODO(rusty-bends-overhaul): so does every step that takes groups, whatever lanes it serves.
fn a_grouped_step(spec: &ModelSpec, [lanes, used]: [u64; 2], rows: Option<u64>) -> Result<()> {
    const CTX: u64 = 98_304;
    let one = RowsPlan::build_replay_ctx(spec, 64, CTX)?.layout;
    let mut p = match rows {
        Some(rows) if lanes == 1 => RowsPlan::build_replay_ctx(spec, rows, CTX)?,
        Some(rows) => RowsPlan::build_shared_ctx(spec, [lanes, used], rows, CTX, &one)?,
        None if used < lanes => RowsPlan::build_batched_ctx(spec, lanes, CTX)?.beside(&one, used)?,
        None => RowsPlan::build_batched_ctx(spec, lanes, CTX)?,
    };
    super::groups::take(&mut [&mut p], 32_768)?;
    let m = bank(&p)?;
    let (values, end) = (p.values_at(), p.scratch_bytes);
    let front = (lanes == 1).then(|| super::in_place::front_of(&p, 32_768)).transpose()?;
    for (odd, reach) in [Some(Reach::whole(&p)), front].into_iter().flatten().flat_map(|reach| [(false, reach), (true, reach)]) {
        let what = format!("{used} lanes in {lanes} slots, {rows:?} rows, odd {odd}, {reach:?}");
        let b = p.bind(m.model, m.slab)?;
        let s = Bound { p: &p, b, odd, id_lines: m.ids, prefill_commit: false }.lower_paired(m.routes, reach)?;
        let mut written: Vec<Bytes> = vec![];
        for x in s.sections(&p)? {
            let a = audit(x.ops, &x.pairs, x.labels, &x.controls());
            let found: Vec<_> = a.races.iter().chain(&a.lines).filter(|&pair| !words(pair)).collect();
            assert!(found.is_empty(), "{what}: {found:?}");
            for (call, at) in a.before.iter().filter(|(_, at)| overlap(*at, m.slab)) {
                for (from, bytes) in holes(*at, written.clone()) {
                    // (the place of the values holds zeros or older values, see groups::Values)
                    let cleared = from >= m.slab.address() + values && from + bytes <= m.slab.address() + end;
                    // (and the host puts the embedding rows there)
                    let given = b.tensor("L1_ple_emb", odd).is_ok_and(|g| inside(g, (from, bytes)));
                    assert!(cleared || given, "{what}: {call} reads {bytes} bytes at {:#x} of the scratch before the step writes them", from - m.slab.address());
                }
            }
            written.extend(a.writes);
        }
    }
    Ok(())
}

#[test]
fn every_read_of_a_grouped_step_follows_its_write() {
    let specs = [crate::engine::qwen4::tests::spec_35b(), super::super::decode::resolved_fp8_spec(true)];
    std::thread::scope(|scope| {
        for spec in &specs {
            for (lanes, rows) in [(1, Some(1)), (1, Some(2)), (1, Some(4)), (1, Some(8)), (2, Some(4)), (4, Some(1)), (4, Some(2)), (2, None), (4, None), (8, None)] {
                scope.spawn(move || a_grouped_step(spec, [lanes; 2], rows).unwrap());
            }
            for (lanes, rows) in [([4, 3], Some(1)), ([4, 3], Some(4)), ([8, 5], Some(2)), ([8, 5], None), ([16, 10], None)] {
                scope.spawn(move || a_grouped_step(spec, lanes, rows).unwrap());
            }
        }
    });
}

/// A prompt tile, however its attention reads the cache, reads nothing in the scratch that neither
/// it nor the host wrote for it: pictures are encoded there before it runs
/// ([`crate::engine::direct_vit::room`]).
#[test]
fn a_prompt_tile_reads_nothing_an_earlier_launch_left() {
    let specs = [crate::engine::qwen4::tests::spec_35b(), super::super::decode::resolved_fp8_spec(true)];
    let tile = |spec: &ModelSpec, ctx: u64, form| -> Result<()> {
        let p = Widths::new(spec, ctx)?.plan(form)?;
        let m = bank(&p)?;
        let b = p.bind(m.model, m.slab)?;
        let given = ["L1_ple_emb", "cursor", "zero_slot", "a_in", "ids"].into_iter().filter_map(|n| b.tensor(n, false).ok()).collect::<Vec<_>>();
        let whole = Reach::whole(&p);
        for reach in [whole, Reach { until: ctx.min(32_768), in_place: true, behind: false }] {
            let s = Bound { p: &p, b, odd: false, id_lines: m.ids, prefill_commit: !p.prompt_only }.lower_reach(m.routes, reach)?;
            for (call, at) in audit(&s.ops, &s.pairs, &s.labels, &vec![vec![]; s.ops.len()]).before {
                assert!(!overlap(at, m.slab) || given.iter().any(|&g| inside(g, at)), "{form:?} {ctx} in place {}: {call} reads {at:x?} of the scratch", reach.in_place);
            }
            // (as the load builds it: a context read in place to its end takes this as one program, and an
            // attention core of a wide tile ends its program where it uses a place again)
            for x in s.split(&p, p.prompt_only)?.iter().flat_map(|x| x.pieces(PIECE_TILES)) {
                let a = audit(x.ops, &x.pairs, x.labels, &x.controls());
                let found: Vec<_> = a.races.iter().chain(&a.lines).filter(|&pair| !words(pair)).collect();
                assert!(found.is_empty(), "{form:?} {ctx} in place {}: {found:?}", reach.in_place);
            }
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        for spec in &specs {
            for ctx in CONTEXTS {
                for form in [(32, false), (64, false), (128, false), (128, true), (512, false)] {
                    scope.spawn(move || tile(spec, ctx, form).unwrap());
                }
            }
        }
    });
}

/// So does a prompt block, over all its launches with the tile's attention cores between them.
fn a_block_reads_nothing_left(dense: Option<bool>) -> Result<()> {
    let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::decode::resolved_fp8_spec);
    let p = Widths::new(&spec, 262_144)?.plan((512, false))?;
    let block = block::Plan::new(&p, 4)?;
    let m = bank(&p)?;
    let mut arena = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
    let mut take = |bytes| arena.persistent(bytes, CACHE_LINE);
    let [model, scratch, ids, words, routes] = [take(p.layout.bytes())?, take(block.bytes)?, take(m.ids.bytes())?, take(m.routes.bytes())?, take(ROUTE_ARENA)?];
    let b = p.bind(model, scratch.subspan(0, p.scratch_bytes)?)?;
    // (the two the tile's cores take from the host lie with the model's state)
    for name in ["cursor", "zero_slot"] {
        let at = b.tensor(name, false)?;
        assert!(!overlap((at.address(), at.bytes()), scratch), "{name} lies in the scratch");
    }
    let mut given = vec![];
    for part in 0..4 {
        given.extend([block.tensor(scratch, part, block::CURSOR_LINE)?, block.tensor(scratch, part, "L1_ple_emb")?, block.token_lines(scratch, part)?.subspan(0, p.rows * CACHE_LINE)?]);
    }
    let (steps, _) = block.lower(model, scratch, words, routes)?;
    for reach in [Reach::whole(&p), Reach { until: 32_768, in_place: true, behind: false }] {
        let tile = Bound { p: &p, b, odd: false, id_lines: ids, prefill_commit: false }.lower_reach(words, reach)?;
        let sections = tile.split(&p, true)?;
        let cores: Vec<_> = sections.iter().filter(|s| s.core).collect();
        // start and end of every written stretch, none touching the next
        let write = |(at, n): Bytes, written: &mut BTreeMap<u64, u64>| {
            let (mut from, mut to) = (at, at + n);
            while let Some((&a, &z)) = written.range(..=to).next_back().filter(|&(_, &z)| z >= from) {
                (from, to) = (from.min(a), to.max(z));
                written.remove(&a);
            }
            written.insert(from, to);
        };
        // the first read of a cell that neither the host (`given`) nor an earlier launch of the block wrote
        let unwritten = |given: &[Span]| {
            let mut written: BTreeMap<u64, u64> = BTreeMap::new();
            given.iter().for_each(|s| write((s.address(), s.bytes()), &mut written));
            for step in &steps {
                let ops: Vec<&Work> = match step {
                    block::Step::Program { ops, .. } => ops.iter().collect(),
                    block::Step::Core { core, .. } => cores[*core].ops.iter().collect(),
                };
                for op in ops {
                    let all: Vec<_> = uses(op).into_iter().filter(|&(at, _)| at.1 > 0 && overlap(at, scratch)).collect();
                    for &(at, _) in all.iter().filter(|u| !u.1) {
                        if !written.range(..=at.0).next_back().is_some_and(|(_, &z)| z >= at.0 + at.1) {
                            return Some(at);
                        }
                    }
                    all.iter().filter(|u| u.1).for_each(|&(at, _)| write(at, &mut written));
                }
            }
            None
        };
        assert_eq!(unwritten(&given), None, "{dense:?} in place {}: a launch of the block reads what another left", reach.in_place);
        // (and the check sees each input of the host that is missing)
        for i in 0..given.len() {
            let rest: Vec<_> = given.iter().enumerate().filter(|g| g.0 != i).map(|g| *g.1).collect();
            assert!(unwritten(&rest).is_some(), "{dense:?}: input {i} of the block is read by nothing");
        }
    }
    Ok(())
}

#[test]
fn a_prompt_block_reads_nothing_an_earlier_launch_left() {
    std::thread::scope(|scope| {
        for dense in [None, Some(false), Some(true)] {
            scope.spawn(move || a_block_reads_nothing_left(dense).unwrap());
        }
    });
}

/// The narrow widths share the chip, so a step of one leaves its rows over the embedding rows the
/// host gave another. `Session::step` uploads them right before every step.
#[test]
fn a_step_of_another_width_overwrites_the_embedding_rows_of_this_one() -> Result<()> {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let [one, two] = [1, 2].map(|t| RowsPlan::build_replay_ctx(&spec, t, 4096).unwrap());
    let at = |p: &RowsPlan| -> Result<Span> {
        let m = bank(p)?;
        Ok(p.bind_on_chip(m.model, m.slab, Some(m.chip))?.tensor("L1_ple_emb", false)?)
    };
    let m = bank(&two)?;
    let b = two.bind_on_chip(m.model, m.slab, Some(m.chip))?;
    let s = Bound { p: &two, b, odd: false, id_lines: m.ids, prefill_commit: false }.lower_paired(m.routes, Reach::whole(&two))?;
    let writes = audit(&s.ops, &s.pairs, &s.labels, &vec![vec![]; s.ops.len()]).writes;
    let input = at(&one)?;
    assert!(inside(m.chip, (input.address(), input.bytes())));
    assert!(writes.iter().any(|&w| overlap(w, input)));
    Ok(())
}

#[test]
fn the_audit_finds_a_missing_wait_and_a_missing_write() {
    let at = 0x1001_6000_0000_0000;
    let product = |a: u64, b: u64, c: u64| {
        let g = Gemm::bf16(1, 512, 64, Bf16Matrix::new(at + a, 1024, 512), Bf16Matrix::new(at + b, 65_536, 64), Bf16Matrix::new(at + c, 128, 64));
        Work::Matrix(Operation::Gemm(g.unwrap()))
    };
    let find = |ops: Vec<Work>, waits: &[Vec<usize>]| {
        let labels: Vec<String> = (0..ops.len()).map(|i| i.to_string()).collect();
        let a = audit(&ops, &[], &labels, waits);
        (a.races.len(), a.before.iter().filter(|(l, _)| l == "1").map(|(_, at)| at.1).collect::<Vec<_>>())
    };
    let (free, held) = ([vec![], vec![]], [vec![], vec![0]]);
    // the second reads 128 bytes the first wrote, and 896 nobody did; its weights are never written
    assert_eq!(find(vec![product(0, 1 << 20, 4096), product(4096, 2 << 20, 8192)], &free), (0, vec![896, 65_536]));
    // it writes what the first reads, and what the first writes
    for c in [0, 4096] {
        let ops = || vec![product(0, 1 << 20, 4096), product(16_384, 2 << 20, c)];
        assert_eq!((find(ops(), &free).0, find(ops(), &held).0), (1, 0));
    }
}

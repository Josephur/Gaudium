//! Runs the plans of one tile on symbols instead of numbers and compares what they leave behind.
//!
//! Every value is the hash of the operation and the inputs it comes from. Work that treats each row
//! alone is followed row group by row group, so a product over the whole tile and four over its
//! pieces are the same. Everything else counts as reading all of its operands.
use super::verify::Call;
use super::*;
use crate::engine::nemochonk::state::BoundLaneState;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Rows followed together. The recurrence works on whole groups of them.
const GROUP: u64 = 64;
const PIECE: u64 = 1_024;
/// What a byte holds that no program has written: its own address.
const UNTOUCHED: u64 = 1;

fn hash(of: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    of.hash(&mut h);
    h.finish() | 1 << 63
}

/// `bytes` bytes from byte `from` on of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Part {
    value: u64,
    from: u64,
    bytes: u64,
}

#[derive(Clone, Default)]
struct Memory(BTreeMap<u64, Part>);

impl Memory {
    fn read(&self, at: u64, bytes: u64) -> Vec<Part> {
        let end = at + bytes;
        let mut out: Vec<Part> = Vec::new();
        let mut push = |p: Part| match out.last_mut() {
            Some(l) if l.value == p.value && l.from + l.bytes == p.from => l.bytes += p.bytes,
            _ => out.push(p),
        };
        let mut next = at;
        let first = self.0.range(..=at).next_back().map_or(at, |(&s, _)| s);
        for (&s, p) in self.0.range(first..end) {
            let (from, to) = (s.max(at), (s + p.bytes).min(end));
            if from >= to {
                continue;
            }
            if from > next {
                push(Part { value: UNTOUCHED, from: next, bytes: from - next });
            }
            push(Part { value: p.value, from: p.from + from - s, bytes: to - from });
            next = to;
        }
        if next < end {
            push(Part { value: UNTOUCHED, from: next, bytes: end - next });
        }
        out
    }

    fn put(&mut self, at: u64, part: Part) {
        let end = at + part.bytes;
        let first = self.0.range(..at).next_back().map_or(at, |(&s, _)| s);
        let hit: Vec<_> = self.0.range(first..end).map(|(&s, &p)| (s, p)).collect();
        for (s, p) in hit {
            if s + p.bytes <= at {
                continue;
            }
            self.0.remove(&s);
            if s < at {
                self.0.insert(s, Part { bytes: at - s, ..p });
            }
            if s + p.bytes > end {
                self.0.insert(end, Part { value: p.value, from: p.from + end - s, bytes: s + p.bytes - end });
            }
        }
        self.0.insert(at, part);
    }
}

/// One operand that a step reads or writes, all of it or one equal part for each row group.
#[derive(Clone, Copy, Debug)]
struct Place {
    at: u64,
    bytes: u64,
    by_rows: bool,
}

struct Machine<'a> {
    memory: Memory,
    /// The key caches, one row for each position: `(address, bytes, bytes of a row)`.
    caches: Vec<(u64, u64, u64)>,
    cursor: Span,
    /// Values of the cursor lines, as rows from the start of the tile.
    cursors: HashMap<u64, u64>,
    /// The end of the piece the scan that led to a value belongs to.
    seen: HashMap<u64, u64>,
    what: &'a str,
    /// Steps followed by row group, and steps in all.
    steps: [usize; 2],
    /// Where a value came from, to explain a difference.
    source: HashMap<u64, String>,
}

impl Machine<'_> {
    fn cache_of(&self, at: u64) -> Option<(u64, u64)> {
        self.caches.iter().find(|&&(start, bytes, _)| (start..start + bytes).contains(&at)).map(|&(start, _, row)| (start, row))
    }

    /// The contents of an operand. A key cache only counts up to `limit` rows of this tile: a scan
    /// masks the later ones and attention never selects them.
    fn contents(&self, at: u64, bytes: u64, limit: Option<u64>) -> u64 {
        let end = match self.cache_of(at) {
            Some((start, row)) => {
                let rows = limit.unwrap_or_else(|| panic!("{}: a step reads keys without a position", self.what));
                (at + bytes).min(start + rows * row).max(at)
            }
            None => at + bytes,
        };
        hash(self.memory.read(at, end - at))
    }

    fn limit_of(&self, reads: &[Place]) -> Option<u64> {
        let parts = reads.iter().filter(|r| self.cache_of(r.at).is_none()).flat_map(|r| self.memory.read(r.at, r.bytes.min(4_096)));
        parts.filter_map(|p| self.seen.get(&p.value).copied()).max()
    }

    /// A step that gives `writes` from `reads`; `at` is its position in the tile when it has one.
    fn step(&mut self, name: &str, words: &[u32], reads: &[Place], writes: &[Place], at: Option<u64>, groups: u64) {
        let by_rows = writes.iter().all(|w| w.by_rows) && !writes.is_empty();
        let n = if by_rows { groups } else { 1 };
        self.steps[0] += usize::from(by_rows);
        self.steps[1] += 1;
        let mut done = Vec::new();
        for g in 0..n {
            let part = |p: &Place| {
                let bytes = if by_rows && p.by_rows { p.bytes / n } else { p.bytes };
                (p.at + if by_rows && p.by_rows { g * bytes } else { 0 }, bytes)
            };
            let position = at.map(|a| a + g * GROUP);
            let limit = position.map(|p| (p / PIECE + 1) * PIECE).or_else(|| self.limit_of(reads));
            let inputs: Vec<u64> = reads.iter().map(|r| { let (a, b) = part(r); self.contents(a, b, limit) }).collect();
            for (k, w) in writes.iter().enumerate() {
                let value = hash((name, words, &inputs, position, k));
                self.source.entry(value).or_insert_with(|| format!("{name} {words:?} position {position:?} output {k} of {inputs:x?}"));
                self.seen.extend(limit.map(|l| (value, l)));
                let (to, bytes) = part(w);
                done.push((to, Part { value, from: 0, bytes }));
            }
        }
        done.into_iter().for_each(|(to, p)| self.memory.put(to, p));
    }

    fn matrices(&mut self, name: &str, spans: [(u64, u64); 3], [m, k, n]: [u32; 3]) {
        // (a product with weights, which nothing writes, gives each row by itself)
        let weights = self.memory.read(spans[1].0, spans[1].1);
        let alone = weights.iter().all(|p| p.value == UNTOUCHED) && self.cache_of(spans[1].0).is_none();
        let rows = u64::from(m);
        let by_rows = alone && rows.is_multiple_of(GROUP) && spans[0].1.is_multiple_of(rows) && spans[2].1.is_multiple_of(rows);
        let place = |i: usize, by_rows| Place { at: spans[i].0, bytes: spans[i].1, by_rows };
        let words = if by_rows { vec![k, n] } else { vec![m, k, n] };
        self.step(name, &words, &[place(0, by_rows), place(1, false)], &[place(2, by_rows)], None, rows / GROUP);
    }

    fn call(&mut self, call: &Call) {
        let name = call.file.trim_end_matches(".o").trim_end_matches("_gaudi2");
        let cursor = call.tensors.iter().position(|t| t.at == self.cursor.address());
        let mut words = call.scalars.clone();
        let at = cursor.map(|_| {
            let i = match name {
                "dsa_idx_prep" | "dsa_idx_prep_bf16" | "dsa_idx_score" | "dsa_idx_score_raw16" | "dsa_idx_score_bf16"
                | "dsa_idx_stream_score" | "dsa_idx_select" | "dsa_idx_pack0" | "dsa_idx_pack1" | "dsa_idx_pack2" => 1,
                "dsa_idx_stream_sel" => 2,
                "dsa_kv_write_fp8" | "dsa_kv_write_bf16" | "dsa_softmax" => 0,
                _ => panic!("{}: {name} reads the position in a way this test does not know", self.what),
            };
            let line = self.memory.read(self.cursor.address(), 4);
            let from = *self.cursors.get(&line[0].value).expect("the cursor holds a position of the tile");
            from + u64::from(std::mem::take(&mut words[i]))
        });
        let alone = ["nc_wres_", "gdp_gate", "nc_relu2", "dsa_layernorm", "dsa_idx_prep", "dsa_kv_write"];
        let rows = call.tensors.iter().filter(|t| !t.write && t.dims.len() > 1).map(|t| u64::from(*t.dims.last().unwrap())).next();
        let rows = rows.filter(|r| alone.iter().any(|a| name.starts_with(a)) && r.is_multiple_of(GROUP));
        if name == "gdp_gate" {
            // (the rows, and how many of them a thread takes)
            (words[0], words[2]) = (0, 0);
        }
        let mut places = [Vec::new(), Vec::new()];
        for (i, t) in call.tensors.iter().enumerate().filter(|(i, _)| Some(*i) != cursor) {
            let last = u64::from(*t.dims.last().unwrap());
            let by_rows = rows.is_some_and(|r| t.dims.len() > 1 && last.is_multiple_of(r));
            let mut place = Place { at: t.at, bytes: t.bytes, by_rows };
            if let (true, Some((start, row))) = (t.write, self.cache_of(t.at)) {
                let (from, rows) = (at.expect("a write of keys has a position"), rows.expect("keys are written by row"));
                assert_eq!((start, t.bytes), (t.at, row * last), "{} {name} operand {i}", self.what);
                assert!(from + rows <= last);
                place = Place { at: start + from * row, bytes: rows * row, by_rows: true };
            }
            places[usize::from(t.write)].push(place);
        }
        let [reads, writes] = places;
        let groups = rows.unwrap_or(0) / GROUP;
        match name.strip_prefix("nc_wres_").filter(|_| rows.is_some()) {
            Some(rest) => self.streams(rest, &words, &reads, &writes, groups),
            None => self.step(name, &words, &reads, &writes, at, groups),
        }
    }

    /// A write to the residual streams, the reads after it, or both in one launch, as single parts.
    fn streams(&mut self, name: &str, words: &[u32], reads: &[Place], writes: &[Place], groups: u64) {
        if name == "init" {
            return self.step(name, words, reads, writes, None, groups);
        }
        let (write, read) = match name.split_once("_rn") {
            Some((_, rest)) => (true, Some(rest)),
            None if name.starts_with("write") => (true, None),
            None => (false, Some(name.strip_prefix("read").unwrap_or_else(|| panic!("{}: streams {name}", self.what)))),
        };
        let (mut reads, mut writes, mut words) = (reads, writes, words);
        let mut streams = reads[0];
        let next = read.map_or(0, |r| if r.starts_with('2') { 2 } else { 1 });
        if write {
            let (mine, rest) = reads.split_at(reads.len() - 2 * next);
            self.step("write", &words[..1], mine, &writes[..1], None, groups);
            streams = writes[0];
            (reads, writes, words) = (rest, &writes[1..], &words[1..]);
        } else {
            reads = &reads[1..];
        }
        let Some(kind) = read else { return assert!(reads.is_empty() && writes.is_empty()) };
        let fp8 = kind.ends_with("fp8") || kind.ends_with("dual");
        let (rows, codes) = writes.split_at(writes.len() - if fp8 { 2 } else { 0 });
        for (h, from) in rows.iter().zip(reads.chunks(2)) {
            self.step("read", words, &[streams, from[0], from[1]], &[*h], None, groups);
        }
        if fp8 {
            self.step("read fp8", words, &[streams, reads[0], reads[1]], codes, None, groups);
        } else {
            assert_eq!(rows.len(), next);
        }
    }
}

/// A plan with the launches of its programs.
enum Work {
    Program(Vec<Step>),
    Loop(Vec<Vec<super::super::layout::SplitCopySpec>>, Vec<Work>, Vec<Vec<super::super::layout::SplitCopySpec>>),
    Experts(WideMoeStepSpec),
}

enum Step {
    Call(Call),
    Product(&'static str, [(u64, u64); 3], [u32; 3]),
}

/// Pairs the steps of `dags` with their launches and checks each program as the card would run it.
/// Adds its command pages to `pages`.
fn work(dags: Vec<PlannedPrefillDag>, calls: &mut impl Iterator<Item = Call>, buffers: &[Span], pages: &mut usize, what: &str) -> Vec<Work> {
    let one = |dag: PlannedPrefillDag| match dag.kind {
        PrefillDagKind::WideMoe(w) => Work::Experts(w),
        PrefillDagKind::Edma => panic!("{what}: a copy outside a loop"),
        PrefillDagKind::SplitLoop(l) => {
            for copies in l.per_chunk_in_copies.iter().chain(&l.per_chunk_out_copies) {
                // (copies are prepared as they are, without windows)
                let nodes: Vec<_> = copies.iter().map(|c| c.to_node().unwrap()).collect();
                *pages += Dag::command_pages_upper_bound(&nodes).unwrap();
            }
            assert_eq!([l.per_chunk_in_copies.len(), l.per_chunk_out_copies.len()], [l.chunks as usize; 2]);
            Work::Loop(l.per_chunk_in_copies, work(l.body, calls, buffers, pages, what), l.per_chunk_out_copies)
        }
        PrefillDagKind::Compute | PrefillDagKind::AttentionWave => {
            let wired = Dag::with_tiled_reuse(dag.nodes, buffers, &dag.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            *pages += Dag::tiled_window_pages(&wired, &dag.reuse, STOCK_COMPLETION_DEPTH).unwrap();
            let steps: Vec<Step> = wired
                .iter()
                .map(|n| match &n.op {
                    Operation::Tpc(_) => Step::Call(calls.next().expect("a launch for each kernel step")),
                    Operation::Gemm(g) => Step::Product("bf16", g.matrix_spans(), g.dimensions()),
                    Operation::Fp32(g) => Step::Product("f32", g.matrix_spans(), g.dimensions()),
                    Operation::DenseF32(g) => Step::Product("dense f32", g.matrix_spans(), [0; 3]),
                    Operation::Reduction(g) => Step::Product("reduction", g.matrix_spans(), [0; 3]),
                    _ => panic!("{what}: a step this test does not know"),
                })
                .collect();
            verify::ordered(&wired, steps.iter().map(|s| match s {
                Step::Call(c) => c.tensors.iter().map(|t| (t.at, t.bytes, t.write)).collect(),
                Step::Product(_, m, _) => (0..3).map(|i| (m[i].0, m[i].1, i == 2)).collect(),
            }))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
            Work::Program(steps)
        }
    };
    dags.into_iter().map(one).collect()
}

fn run(m: &mut Machine, work: &[Work]) {
    for w in work {
        match w {
            Work::Program(steps) => {
                for s in steps {
                    match s {
                        Step::Call(c) => m.call(c),
                        Step::Product(name, spans, dims) => m.matrices(name, *spans, *dims),
                    }
                }
            }
            Work::Loop(before, body, after) => {
                for (load, store) in before.iter().zip(after) {
                    copy(m, load);
                    run(m, body);
                    copy(m, store);
                }
            }
            Work::Experts(w) => {
                let place = |s: Span| Place { at: s.address(), bytes: s.bytes(), by_rows: false };
                // (they may overwrite all of their scratch)
                m.step("experts", &[w.block_idx as u32], &[place(w.r_block_in), place(w.r_post_mixer)], &[place(w.r_out), place(w.work_base)], None, 0);
            }
        }
    }
}

fn copy(m: &mut Machine, copies: &[super::super::layout::SplitCopySpec]) {
    let read: Vec<_> = copies.iter().map(|c| (c.dst.address(), m.memory.read(c.src.address(), c.src.bytes()))).collect();
    for (mut to, parts) in read {
        for p in parts {
            m.memory.put(to, p);
            to += p.bytes;
        }
    }
}

/// What a tile leaves for the next one, the next card and the sampler.
fn left(m: &Machine, plan: &Ends, lane: &BoundLaneState, sent: Option<Span>, rows: u32) -> Vec<(String, Vec<Part>)> {
    let read = |s: Span| m.memory.read(s.address(), s.bytes());
    let mut out = Vec::new();
    for g in &lane.gdp {
        let slot = (rows / 16) % g.slots;
        out.push((format!("state of {}", g.block_idx), read(g.state_slot(slot).unwrap())));
        out.push((format!("convolution of {}", g.block_idx), read(g.conv_slot(plan.conv).unwrap())));
    }
    for s in &lane.sparse {
        let c = &s.cache;
        for (k, span) in [Some(c.k_cache), Some(c.v_cache), c.kv_scale, c.idx_k_cache, c.idx_k_scale].into_iter().enumerate() {
            out.extend(span.map(|s| (format!("cache {k} at {:x}", s.address()), read(s))));
        }
    }
    out.extend(sent.map(|s| ("streams for the next card".to_owned(), read(s))));
    for (i, s) in plan.heads.iter().enumerate() {
        out.push((format!("head output {i}"), read(*s)));
    }
    out
}

struct Ends {
    conv: u32,
    heads: Vec<Span>,
}

#[test]
fn nano_tiles_in_pieces_leave_what_the_ordinary_ones_leave() {
    std::thread::scope(|threads| {
        for rows in [2_048, 4_096, 8_192] {
            for fp8 in [false, true] {
                threads.spawn(move || check_stage("Nano-95B", nano_spec_for_tests(), 1, 262_144, 0, fp8, true, Check::Tiles(rows)));
            }
        }
    });
}

#[test]
fn flash_tiles_in_pieces_leave_what_the_ordinary_ones_leave() {
    std::thread::scope(|threads| {
        for rank in 0..4 {
            for rows in [2_048, 4_096, 8_192] {
                threads.spawn(move || check_stage("Flash-422B", flash_spec_for_tests(), 4, 262_144, rank, false, true, Check::Tiles(rows)));
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compare(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    backing: Span,
    sram: Span,
    host: &mut HostPinnedLauncher<'_>,
    lane: &BoundLaneState,
    gdp: GdpGeometry,
    dsa: DsaGeometry,
    dense: &BTreeMap<usize, DenseFfnConfig>,
    moe: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index: &BTreeMap<usize, usize>,
    sparse_index: &BTreeMap<usize, usize>,
    rows: u32,
    fp8: bool,
) {
    let last = arena.rank + 1 == arena.world_size;
    let buffers = [backing, sram];
    let row_bytes = (spec.dim * spec.wide_residual.num_residuals * 2) as u64;
    let sent = (!last).then(|| arena.border_tx.bind(backing).unwrap().subspan(0, u64::from(rows) * row_bytes).unwrap());
    let mut caches = Vec::new();
    for s in &lane.sparse {
        let c = &s.cache;
        for span in [Some(c.k_cache), Some(c.v_cache), c.kv_scale, c.idx_k_cache, c.idx_k_scale].into_iter().flatten() {
            caches.push((span.address(), span.bytes(), span.bytes() / u64::from(c.max_len)));
        }
    }
    caches.sort_unstable();
    caches.dedup();
    let modes = [
        MixerSplit::Off,
        MixerSplit::Loop,
        MixerSplit::Hoisted(ZeroEdma::Off),
        MixerSplit::Hoisted(ZeroEdma::Gdp),
        MixerSplit::Hoisted(ZeroEdma::All),
        MixerSplit::Hoisted(ZeroEdma::Auto),
    ];
    for (ctx_bucket, pingpong) in [(8_192u32, false), (32_768, true), (262_144, false)] {
        let mut reference: Option<Vec<(String, Vec<Part>)>> = None;
        let mut sources = HashMap::new();
        for split in modes {
            // (one program for each piece needs more pages than a card has above 4,096 rows)
            if (split == MixerSplit::Off && rows > 4_096) || (fp8 && matches!(split, MixerSplit::Hoisted(_))) {
                continue;
            }
            let what = format!("rank {} T={rows} ctx={ctx_bucket} {split:?} fp8={fp8}", arena.rank);
            let options = PrefillOptions {
                head_pingpong: pingpong,
                tiles: TileOptions { split, slot_h: 64, pool_pin: true, ..Default::default() },
                ..Default::default()
            };
            let key = PrefillProgramKey {
                full_only: false,
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: last,
                want_last_row_head: last,
                expert_class: ExpertClass::Reading,
            };
            host.trace = verify::Trace::with_calls();
            let plan = |host: &HostPinnedLauncher, ctx_bucket| {
                plan_cached_stage_prefill(
                    host, spec, arena, backing, Some(sram), lane, gdp, dsa, dense, moe, gdp_index, sparse_index,
                    PrefillProgramKey { ctx_bucket, ..key }, true, options, |_| Ok(()),
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let planned = plan(host, ctx_bucket);
            let ends = Ends {
                conv: planned.next_conv_slot,
                heads: planned.all_hidden.into_iter().chain(planned.last_head.into_iter().flat_map(|(h, l)| [h, l])).collect(),
            };
            let ctrl = planned.ctrl.clone();
            let direct = planned.zero_edma_tiers;
            let mut calls = std::mem::take(&mut host.trace).into_calls().into_iter();
            let mut pages = 0;
            let count = planned.dags.len();
            let steps = work(planned.dags, &mut calls, &buffers, &mut pages, &what);
            assert!(calls.next().is_none(), "{what}: a launch belongs to no program");

            let mut m = Machine {
                memory: Memory::default(),
                caches: caches.clone(),
                cursor: ctrl.s_cur_4,
                cursors: HashMap::new(),
                seen: HashMap::new(),
                what: &what,
                steps: [0; 2],
                source: HashMap::new(),
            };
            let lines = std::iter::once((0, ctrl.s_cur_line)).chain((0..).map(|i| i * PIECE).zip(ctrl.s_chunk_cur_lines));
            for (from, line) in lines {
                let value = hash(("cursor", from));
                m.cursors.insert(value, from);
                m.memory.put(line.address(), Part { value, from: 0, bytes: line.bytes() });
            }
            run(&mut m, &steps);
            let cursor = m.memory.read(ctrl.s_cur_4.address(), 4);
            assert_eq!(m.cursors[&cursor[0].value], 0, "{what}: the position is not back at the start of the tile");
            let got = left(&m, &ends, lane, sent, rows);
            eprintln!("PIECES {what} {direct:?} programs={count} pages={pages} steps by row group and in all={:?} left={:x}", m.steps, hash(&got));
            let estimate = super::super::stage_pages(spec, arena.blocks[0].block_idx..arena.blocks.last().unwrap().block_idx + 1, rows, u64::from(ctx_bucket), options).unwrap();
            assert!(pages as u64 <= estimate.prefill, "{what}: {pages} pages, {estimate:?} expected");
            match &reference {
                None => {
                    sources = m.source;
                    reference = Some(got);
                }
                Some(want) => {
                    for ((name, a), (_, b)) in want.iter().zip(&got) {
                        if a != b {
                            let (x, y) = a.iter().zip(b).find(|(x, y)| x != y).unwrap_or((&a[0], &b[0]));
                            panic!("{what}: {name} differs: {x:?} {:?}\n{y:?} {:?}", sources.get(&x.value), m.source.get(&y.value));
                        }
                    }
                }
            }
        }
    }
}

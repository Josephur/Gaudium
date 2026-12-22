//! Card microbenchmark of paged-attention building blocks (`GAUDIUM_PAGES_BENCH`).
//!
//! Runs without model weights: every operand is scratch memory, whose contents do not
//! change the time of a matrix product or of a whole-block exponential. A candidate runs
//! as two programs of different lengths; the difference gives the time of one more copy
//! without the cost of a launch, and the remainder is that cost.
use super::kernels::{exp_box, space, sum_rows, ExpArgs, PageKernel, PageKernels, PageTexts};
use super::program::{self, matrix_bytes, Geometry, Pipeline, Unit};
use super::Error;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};

const SHORT: usize = 8;
const LONG: usize = 40;
/// HBM scratch of the benchmark.
const HBM_BYTES: u64 = 256 << 20;
const SLOT: u64 = 8 << 20;
const ROWS: u32 = 1024;
const DIM: u32 = 128;
/// Rows of a 4,096-key unit's partial, the widest here.
const CHANNELS: u32 = program::partial_rows(DIM, 4096);

struct Pool {
    span: Span,
    used: u64,
}

impl Pool {
    fn take(&mut self, bytes: u64) -> Result<Span, Error> {
        let bytes = bytes.next_multiple_of(4096);
        let s = self.span.subspan(self.used, bytes).map_err(|_| "benchmark scratch is too small")?;
        self.used += bytes;
        Ok(s)
    }
}

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

type Build<'x> = dyn Fn(&DagBinder<'_>, usize) -> Result<Vec<Node>, Error> + 'x;

/// Best wall time in microseconds of a program of `n` copies.
fn wall(session: &mut DagSession, reuse: &[Span], n: usize, build: &Build<'_>) -> Result<f64, Error> {
    let dag = session
        .prepare_tiled_windows_reusing(reuse, |b| Ok(b.with_tiled_reuse(build(b, n)?, reuse)?))
        .map_err(|e| format!("prepare: {e}"))?;
    let mut best = f64::MAX;
    let mut run = Ok(());
    for _ in 0..6 {
        let t = std::time::Instant::now();
        if let Err(e) = session.run_streamed(&dag) {
            run = Err(format!("run: {e}"));
            break;
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e6);
    }
    session.release(dag)?;
    run?;
    Ok(best)
}

/// Time of one more copy and of the launch itself, in microseconds.
fn slope(session: &mut DagSession, reuse: &[Span], build: &Build<'_>) -> Result<(f64, f64), Error> {
    let a = wall(session, reuse, SHORT, build)?;
    let b = wall(session, reuse, LONG, build)?;
    let each = (b - a) / (LONG - SHORT) as f64;
    Ok((each, a - each * SHORT as f64))
}

fn time(session: &mut DagSession, name: &str, reuse: &[Span], build: &Build<'_>) {
    match slope(session, reuse, build) {
        Ok((each, launch)) => eprintln!("[pages-bench] {name}: each_us={each:.1} launch_us={launch:.0}"),
        Err(e) => eprintln!("[pages-bench] {name}: refused: {e}"),
    }
}

/// Copies of one operation, each after the one before.
fn chain(op: Result<Operation, Error>, n: usize) -> Result<Vec<Node>, Error> {
    let op = op?;
    Ok((0..n).map(|i| Node { op: op.clone(), after: if i == 0 { vec![] } else { vec![i - 1] } }).collect())
}

/// The parts named in `GAUDIUM_PAGES_BENCH` (comma separated): `mme` = matrix products,
/// `tpc` = the kernels, `unit` = whole units with shared score slots, `dense` = 512-row
/// projections of `GAUDIUM_PAGES_BENCH_DENSE` (`KxN` pairs, default a 6656-wide model),
/// `trace` = which one-operation programs the device trace accepts, `overlap` = whether the
/// two engine kinds work at the same time, `shapes` = other heights,
/// widths and operand formats of the two unit products.
pub(crate) fn run(session: &mut DagSession, kernels_dir: &std::path::Path) -> Result<(), Error> {
    let want = std::env::var("GAUDIUM_PAGES_BENCH").unwrap_or_default();
    let texts = PageTexts::load(kernels_dir)?;
    let kernels = texts.stage(session)?;
    eprintln!("[pages-bench] sram_capacity={} sram_free={}", session.sram_capacity(), session.sram_remaining());
    let hbm = session.alloc_hbm_aligned(HBM_BYTES, 4096)?;
    let sram_bytes = (session.sram_remaining() / SLOT).min(5) * SLOT;
    let sram = session.alloc_sram_aligned(sram_bytes, 128)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    // Positions: a tile far into the prompt, so that a page program's rows see every key.
    let cursors = session.alloc_hbm_aligned(4096, 4096)?;
    let mut words = vec![0u8; 4096];
    words[..4].copy_from_slice(&(1u32 << 20).to_le_bytes());
    session.upload(cursors, &words)?;
    let cursor = cursors.span().subspan(0, 256)?;
    let origin = cursors.span().subspan(256, 256)?;
    let s = Scratch {
        keys: h.take(matrix_bytes(16384, DIM, 2))?,
        staged: h.take(matrix_bytes(16384, DIM, 2))?,
        queries: h.take(matrix_bytes(ROWS, DIM, 2))?,
        values: h.take(matrix_bytes(4096, DIM, 2))?,
        values_t: h.take(matrix_bytes(DIM, 4096, 2))?,
        identity: h.take(matrix_bytes(DIM, DIM, 2))?,
        partials: h.take(matrix_bytes(CHANNELS, ROWS, 4) * LONG as u64)?,
        sums: h.take(matrix_bytes(CHANNELS, ROWS, 4) * 16)?,
        out: h.take(matrix_bytes(DIM, ROWS, 4) * 16)?,
        origin_copy: h.take(256)?.subspan(0, 256)?,
        hbm_slots: (0..4).map(|_| h.take(SLOT)).collect::<Result<_, _>>()?,
        sram_slots: (0..sram_bytes / SLOT).map(|i| sram.span().subspan(i * SLOT, SLOT)).collect::<Result<_, _>>()?,
        cursor,
        origin,
    };
    for part in want.split(',') {
        match part.trim() {
            "mme" => mme(session, &s),
            "tpc" => tpc(session, &kernels, &s),
            "unit" => units(session, &kernels, &s),
            "shapes" => shapes(session)?,
            "narrow" => narrow(session, &kernels, &s)?,
            "rows" => rows(session, &s)?,
            "dense" => dense(session)?,
            "trace" => trace(session, &kernels, &s),
            "overlap" => overlap(session, &kernels, &s),
            other => return Err(format!("unknown GAUDIUM_PAGES_BENCH part {other:?}").into()),
        }
    }
    Ok(())
}

struct Scratch {
    keys: Span,
    staged: Span,
    queries: Span,
    values: Span,
    values_t: Span,
    identity: Span,
    partials: Span,
    sums: Span,
    out: Span,
    origin_copy: Span,
    hbm_slots: Vec<Span>,
    sram_slots: Vec<Span>,
    cursor: Span,
    origin: Span,
}

/// The two products with the queries as rows: `S = Q K^T` and `O = P V`, whose large
/// operand is the first one.
fn rows(session: &mut DagSession, s: &Scratch) -> Result<(), Error> {
    let hbm = session.alloc_hbm_aligned(192 << 20, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let queries = h.take(matrix_bytes(8192, DIM, 2))?;
    let scores = h.take(matrix_bytes(8192, 4096, 2))?;
    let out = h.take(matrix_bytes(8192, 2 * DIM, 4))?;
    let wide = h.take(matrix_bytes(8192, 2 * DIM, 2))?;
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    // Values twice as wide: two heads' channels side by side, over one or both heads' keys.
    for (m, k) in [(1024u32, 4096u32), (2048, 4096), (1024, 8192), (2048, 8192)] {
        for fp8 in [false, true] {
            let el = if fp8 { 1 } else { 2 };
            let n = 2 * DIM;
            let part = sub(out, matrix_bytes(m, n, 4))?;
            let pv = || -> Result<Operation, Error> {
                let (a, b) = (sub(scores, matrix_bytes(m, k, el))?, sub(wide, matrix_bytes(k, n, el))?);
                let c = Fp32Matrix::new(part.address(), part.bytes(), n);
                Ok(Operation::Fp32(if fp8 {
                    let fp = |s: Span, stride: u32| Fp8Matrix::new(s.address(), s.bytes(), stride, 7);
                    Fp32Gemm::fp8_143(m, k, n, BLayout::Kn, fp(a, k), fp(b, n), c)?
                } else {
                    Fp32Gemm::new(m, k, n, BLayout::Kn, bf(a, k), bf(b, n), c)?
                }))
            };
            let kind = if fp8 { "fp8" } else { "bf16" };
            time(session, &format!("row values {kind} {m}x{k}x{n} hbm"), &[part], &|_, c| chain(pv(), c));
        }
    }
    for (place, block) in [("hbm", Some(scores)), ("sram", s.sram_slots.first().copied())] {
        let Some(block) = block else { continue };
        for m in [1024u32, 2048, 4096, 8192] {
            let Ok(sc) = sub(block, matrix_bytes(m, 4096, 2)) else { continue };
            let qk = || -> Result<Gemm, Error> {
                let (a, b) = (sub(queries, matrix_bytes(m, DIM, 2))?, sub(s.keys, matrix_bytes(4096, DIM, 2))?);
                Ok(Gemm::bf16_nk(m, DIM, 4096, bf(a, DIM), bf(b, DIM), bf(sc, 4096))?)
            };
            time(session, &format!("row scores {m}x4096 {place} standard"), &[sc], &|_, c| chain(qk().map(Operation::Gemm), c));
            time(session, &format!("row scores {m}x4096 {place} loop"), &[sc], &|_, c| {
                chain(qk().and_then(|g| g.with_row_loop().ok_or_else(|| "no row loop".into())).map(Operation::Gemm), c)
            });
            time(session, &format!("row scores {m}x4096 {place} block512"), &[sc], &|_, c| {
                chain(qk().and_then(|g| g.with_row_block(512).ok_or_else(|| "no row block".into())).map(Operation::Gemm), c)
            });
            for fp8 in [false, true] {
                let el = if fp8 { 1 } else { 2 };
                let part = sub(out, matrix_bytes(m, DIM, 4))?;
                let pv = || -> Result<Operation, Error> {
                    let (a, b) = (sub(block, matrix_bytes(m, 4096, el))?, sub(s.values, matrix_bytes(4096, DIM, el))?);
                    let c = Fp32Matrix::new(part.address(), part.bytes(), DIM);
                    Ok(Operation::Fp32(if fp8 {
                        let fp = |s: Span, stride: u32| Fp8Matrix::new(s.address(), s.bytes(), stride, 7);
                        Fp32Gemm::fp8_143(m, 4096, DIM, BLayout::Kn, fp(a, 4096), fp(b, DIM), c)?
                    } else {
                        Fp32Gemm::new(m, 4096, DIM, BLayout::Kn, bf(a, 4096), bf(b, DIM), c)?
                    }))
                };
                let kind = if fp8 { "fp8" } else { "bf16" };
                time(session, &format!("row values {kind} {m}x4096x{DIM} {place}"), &[part], &|_, c| chain(pv(), c));
            }
        }
    }
    Ok(())
}

fn mme(session: &mut DagSession, s: &Scratch) {
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    for (place, slots) in [("sram", &s.sram_slots), ("hbm", &s.hbm_slots)] {
        let Some(&slot) = slots.first() else { continue };
        for keys in [4096u32, 2560, 2048] {
            let Ok(scores) = sub(slot, matrix_bytes(keys, ROWS, 2)) else { continue };
            let qk = || -> Result<Gemm, Error> {
                Ok(Gemm::bf16_nk(keys, DIM, ROWS, bf(sub(s.keys, matrix_bytes(keys, DIM, 2))?, DIM), bf(s.queries, DIM), bf(scores, ROWS))?)
            };
            time(session, &format!("scores {keys}x{ROWS} {place} standard"), &[scores], &|_, n| chain(qk().map(Operation::Gemm), n));
            time(session, &format!("scores {keys}x{ROWS} {place} loop"), &[scores], &|_, n| {
                chain(qk().and_then(|g| g.with_row_loop().ok_or_else(|| "no row loop".into())).map(Operation::Gemm), n)
            });
            time(session, &format!("scores {keys}x{ROWS} {place} block512"), &[scores], &|_, n| {
                chain(qk().and_then(|g| g.with_row_block(512).ok_or_else(|| "no row block".into())).map(Operation::Gemm), n)
            });
            for m in [DIM + 1, DIM] {
                let part = s.partials.subspan(0, matrix_bytes(m, ROWS, 4));
                let pv = || -> Result<Operation, Error> {
                    let part = part.clone()?;
                    Ok(Operation::Fp32(Fp32Gemm::new(
                        m,
                        keys,
                        ROWS,
                        BLayout::Kn,
                        bf(sub(s.values_t, matrix_bytes(m, keys, 2))?, keys),
                        bf(scores, ROWS),
                        Fp32Matrix::new(part.address(), part.bytes(), ROWS),
                    )?))
                };
                let Ok(part) = part.clone() else { continue };
                time(session, &format!("values {m}x{keys}x{ROWS} {place}"), &[part], &|_, n| chain(pv(), n));
            }
        }
    }
    for keys in [4096u32, 2560] {
        let Ok(out) = sub(s.values_t, matrix_bytes(DIM, keys, 2)) else { continue };
        time(session, &format!("transpose {DIM}x{keys}"), &[out], &|_, n| {
            chain(program::transpose_values(DIM, keys, s.identity, s.values, s.values_t), n)
        });
    }
}

fn page_mask() -> ExpArgs {
    ExpArgs { block: 64, first_token: 0, key_offset: 0, window: 0, ring: 0, tile: 512, interleaved: true }
}
fn ring_mask() -> ExpArgs {
    ExpArgs { block: 64, first_token: 0, key_offset: 0, window: 2048, ring: 2560, tile: 512, interleaved: true }
}

fn tpc(session: &mut DagSession, k: &PageKernels<'_>, s: &Scratch) {
    for (place, slots) in [("sram", &s.sram_slots), ("hbm", &s.hbm_slots)] {
        let Some(&slot) = slots.first() else { continue };
        for (name, keys, mask) in [("page", 4096u32, page_mask()), ("ring", 2560, ring_mask())] {
            let Ok(scores) = slot.subspan(0, matrix_bytes(keys, ROWS, 2)) else { continue };
            let boxes = sum_rows(keys);
            let Ok(weights) = s.sums.subspan(0, matrix_bytes(boxes, ROWS, 4)) else { continue };
            time(session, &format!("exp {name} {keys}x{ROWS} {place}"), &[scores, weights], &|b, n| {
                let op = k
                    .launch(
                        b,
                        PageKernel::Exp,
                        &[(s.cursor, &[64]), (s.origin, &[64]), (scores, &[ROWS, keys]), (weights, &[ROWS, boxes])],
                        &mask.words(exp_box(keys)),
                        space([keys, 1], [exp_box(keys), 1]),
                    )
                    .map(Operation::Tpc);
                chain(op, n)
            });
        }
    }
    time(session, "stage 16384 keys x 2 heads", &[s.staged, s.origin_copy], &|b, n| {
        chain(program::stage_keys(b, k, [DIM, 8192, 2], s.keys, s.origin, s.staged, s.origin_copy), n)
    });
    let sums = [ROWS, CHANNELS, 16];
    time(session, "fold 2 pages x 16", &[s.sums], &|b, n| {
        let parts = s.partials.subspan(0, 2 * 16 * matrix_bytes(CHANNELS, ROWS, 4))?;
        chain(program::fold(b, k, sums, 2, parts, s.sums, false), n)
    });
    time(session, "finish 16", &[s.out], &|b, n| chain(program::finish(b, k, sums, DIM, s.sums, s.out), n));
}

fn units(session: &mut DagSession, k: &PageKernels<'_>, s: &Scratch) {
    let geometry = Geometry { rows: ROWS, live_rows: ROWS, dim: DIM, cursor: (s.cursor, 64), origin: (s.origin, 64) };
    let mut cases: Vec<(String, Vec<Span>, u32, ExpArgs)> = vec![];
    // A product of more than 2,048 rows takes HBM operands only: SRAM slots serve 2,048 keys.
    for n in [2usize, 4] {
        cases.push((format!("unit page 4096 hbm x{n}"), s.hbm_slots[..n].to_vec(), 4096, page_mask()));
        cases.push((format!("unit page 2048 hbm x{n}"), s.hbm_slots[..n].to_vec(), 2048, page_mask()));
        if s.sram_slots.len() >= n {
            cases.push((format!("unit page 2048 sram x{n}"), s.sram_slots[..n].to_vec(), 2048, page_mask()));
        }
    }
    cases.push(("unit ring 2560 hbm x2".into(), s.hbm_slots[..2].to_vec(), 2560, ring_mask()));
    for (name, slots, keys, mask) in cases {
        let part_bytes = matrix_bytes(program::partial_rows(DIM, keys), ROWS, 4);
        let mut reuse = slots.clone();
        reuse.push(s.partials);
        time(session, &name, &reuse, &|b, n| {
            let mut pipe = Pipeline::new(k, geometry, &slots)?;
            let mut nodes = vec![];
            for i in 0..n {
                let unit = Unit {
                    keys: s.staged,
                    key_rows: keys,
                    queries: s.queries,
                    values_t: s.values_t,
                    partial: s.partials.subspan(i as u64 * part_bytes, part_bytes)?,
                    mask,
                };
                pipe.unit(b, &mut nodes, &unit)?;
            }
            pipe.finish(&mut nodes);
            Ok(nodes)
        });
    }
}

/// `[K, N]` pairs of `GAUDIUM_PAGES_BENCH_DENSE` (`6656x4096,6656x19968`).
fn dense_shapes() -> Vec<[u32; 2]> {
    let text = std::env::var("GAUDIUM_PAGES_BENCH_DENSE").unwrap_or_default();
    let named: Vec<[u32; 2]> = text
        .split(',')
        .filter_map(|p| {
            let (k, n) = p.trim().split_once('x')?;
            Some([k.parse().ok()?, n.parse().ok()?])
        })
        .collect();
    if named.is_empty() {
        vec![[6656, 4096], [6656, 512], [4096, 6656], [6656, 19968], [19968, 6656]]
    } else {
        named
    }
}

/// Projections `[M x K] x [N x K]^T` of 128 to 1,024 rows as a prompt tile runs them: one
/// after another, and as two independent chains that the two engine pairs may share.
fn dense(session: &mut DagSession) -> Result<(), Error> {
    let shapes = dense_shapes();
    let top = |f: fn(&[u32; 2]) -> u64| shapes.iter().map(f).max().unwrap_or(0);
    let (a_bytes, b_bytes, c_bytes) = (
        top(|s| matrix_bytes(1024, s[0], 2)),
        top(|s| matrix_bytes(s[1], s[0], 2)),
        top(|s| matrix_bytes(1024, s[1], 2)),
    );
    let total = (a_bytes + b_bytes + 2 * c_bytes).next_multiple_of(1 << 20) + (1 << 20);
    let hbm = session.alloc_hbm_aligned(total, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let (a, b, c) = (h.take(a_bytes)?, h.take(b_bytes)?, [h.take(c_bytes)?, h.take(c_bytes)?]);
    for &[k, n] in &shapes {
        for m in [128u32, 256, 512, 1024] {
            for fp8 in [false, true] {
                let el = if fp8 { 1 } else { 2 };
                let product = |out: Span| -> Result<Operation, Error> {
                    let (a, b) = (a.subspan(0, matrix_bytes(m, k, el))?, b.subspan(0, matrix_bytes(n, k, el))?);
                    let out = out.subspan(0, matrix_bytes(m, n, 2))?;
                    let panel = if fp8 {
                        let fp = |s: Span| Fp8Matrix::new(s.address(), s.bytes(), k, 7);
                        Gemm::fp8_143_panel_nk(m, k, n, fp(a), fp(b), bf(out, n))?
                    } else {
                        Gemm::bf16_panel_nk(m, k, n, bf(a, k), bf(b, k), bf(out, n))?
                    };
                    let walk = panel.with_panel_walk(512, n.clamp(512, 32768), false).unwrap_or(panel);
                    Ok(Operation::Gemm(walk))
                };
                let mac = f64::from(m) * f64::from(k) * f64::from(n);
                let kind = if fp8 { "fp8" } else { "bf16" };
                for lanes in [1usize, 2] {
                    let name = format!("dense {kind} {m}x{k}x{n} chains={lanes}");
                    let reuse = &c[..lanes];
                    let built = |_: &DagBinder<'_>, count: usize| -> Result<Vec<Node>, Error> {
                        (0..count)
                            .map(|i| Ok(Node { op: product(c[i % lanes])?, after: if i < lanes { vec![] } else { vec![i - lanes] } }))
                            .collect()
                    };
                    match slope(session, reuse, &built) {
                        Ok((each, launch)) => eprintln!(
                            "[pages-bench] {name}: each_us={each:.1} launch_us={launch:.0} tmac_per_s={:.1}",
                            mac / each / 1e6
                        ),
                        Err(e) => eprintln!("[pages-bench] {name}: refused: {e}"),
                    }
                }
            }
        }
    }
    Ok(())
}

/// Whether the matrix engines and the vector cores work at the same time. Every case repeats
/// one step: three score products of 4,096 keys (the matrix work) and one weighting of such
/// a block (the vector work). `apart`: two chains with no edge between them. `halves`: two
/// rows, each product after its row's last weighting and each weighting after its row's
/// product, so that a row's matrix work can run under the other row's vector work. `serial`:
/// one such row. Work that overlaps costs the larger of its two parts a step, not their sum.
fn overlap(session: &mut DagSession, k: &PageKernels<'_>, s: &Scratch) {
    let keys = 4096u32;
    let Some(slots) = s.hbm_slots.get(..2) else { return };
    let product = |slot: Span| -> Result<Operation, Error> {
        let out = slot.subspan(0, matrix_bytes(keys, ROWS, 2))?;
        Ok(Operation::Gemm(Gemm::bf16_nk(keys, DIM, ROWS, bf(s.keys.subspan(0, matrix_bytes(keys, DIM, 2))?, DIM), bf(s.queries, DIM), bf(out, ROWS))?))
    };
    let weigh = |b: &DagBinder<'_>, row: usize| -> Result<Operation, Error> {
        let boxes = sum_rows(keys);
        let bytes = matrix_bytes(boxes, ROWS, 4);
        let weights = s.sums.subspan(row as u64 * bytes, bytes)?;
        let scores = slots[row].subspan(0, matrix_bytes(keys, ROWS, 2))?;
        Ok(Operation::Tpc(k.launch(
            b,
            PageKernel::Exp,
            &[(s.cursor, &[64]), (s.origin, &[64]), (scores, &[ROWS, keys]), (weights, &[ROWS, boxes])],
            &page_mask().words(exp_box(keys)),
            space([keys, 1], [exp_box(keys), 1]),
        )?))
    };
    const PRODUCTS: usize = 3;
    // One step of `rows` rows: every row's products, then every row's weighting. `tied`: the
    // edges between a row's two kinds of work.
    let steps = |b: &DagBinder<'_>, n: usize, rows: usize, matrix: bool, vector: bool, tied: bool| -> Result<Vec<Node>, Error> {
        let mut nodes: Vec<Node> = vec![];
        let mut last_m = vec![None; rows];
        let mut last_t = vec![None; rows];
        for _ in 0..n {
            for row in 0..rows.min(if matrix { rows } else { 0 }) {
                for i in 0..PRODUCTS {
                    let mut after: Vec<usize> = last_m[row].into_iter().collect();
                    if tied && i == 0 {
                        after.extend(last_t[row]);
                    }
                    // Untied chains share no bytes: the products of row 0 fill the other slot.
                    let slot = if tied || !vector { row } else { 1 - row };
                    nodes.push(Node { op: product(slots[slot])?, after });
                    last_m[row] = Some(nodes.len() - 1);
                }
            }
            for row in 0..rows.min(if vector { rows } else { 0 }) {
                let mut after: Vec<usize> = last_t[row].into_iter().collect();
                if tied {
                    after.extend(last_m[row]);
                }
                nodes.push(Node { op: weigh(b, row)?, after });
                last_t[row] = Some(nodes.len() - 1);
            }
        }
        Ok(nodes)
    };
    let reuse = [slots[0], slots[1], s.sums];
    for (name, rows, matrix, vector, tied) in [
        ("matrix only", 1usize, true, false, false),
        ("vector only", 1, false, true, false),
        ("apart", 1, true, true, false),
        ("serial", 1, true, true, true),
        ("matrix only x2", 2, true, false, false),
        ("vector only x2", 2, false, true, false),
        ("halves", 2, true, true, true),
    ] {
        time(session, &format!("overlap {name}"), &reuse, &|b, n| steps(b, n, rows, matrix, vector, tied));
    }
    // A wide projection (little memory traffic for its time) beside as much weighting.
    let (m, kk, nn) = (512u32, 6656u32, 4096u32);
    let total = matrix_bytes(m, kk, 2) + matrix_bytes(nn, kk, 2) + matrix_bytes(m, nn, 2) + (3 << 20);
    let Ok(buffer) = session.alloc_hbm_aligned(total, 4096) else {
        eprintln!("[pages-bench] overlap dense: no room");
        return;
    };
    let mut h = Pool { span: buffer.span(), used: 0 };
    let (Ok(a), Ok(w), Ok(c)) = (h.take(matrix_bytes(m, kk, 2)), h.take(matrix_bytes(nn, kk, 2)), h.take(matrix_bytes(m, nn, 2))) else { return };
    let wide = || -> Result<Operation, Error> {
        let panel = Gemm::bf16_panel_nk(m, kk, nn, bf(a, kk), bf(w, kk), bf(c, nn))?;
        Ok(Operation::Gemm(panel.with_panel_walk(512, nn, false).unwrap_or(panel)))
    };
    const WEIGHINGS: usize = 8;
    let reuse = [slots[0], s.sums, c];
    for (name, matrix, vector) in [("dense only", true, false), ("dense weighting only", false, true), ("dense apart", true, true)] {
        time(session, &format!("overlap {name}"), &reuse, &|b, n| {
            let mut nodes: Vec<Node> = vec![];
            let (mut last_m, mut last_t) = (None, None);
            for _ in 0..n {
                if matrix {
                    nodes.push(Node { op: wide()?, after: last_m.into_iter().collect() });
                    last_m = Some(nodes.len() - 1);
                }
                for _ in 0..if vector { WEIGHINGS } else { 0 } {
                    nodes.push(Node { op: weigh(b, 0)?, after: last_t.into_iter().collect() });
                    last_t = Some(nodes.len() - 1);
                }
            }
            Ok(nodes)
        });
    }
}

/// Which one-operation programs the device's queue trace accepts.
fn trace(session: &mut DagSession, k: &PageKernels<'_>, s: &Scratch) {
    let scores = s.hbm_slots[0];
    let small = |keys: u32| -> Result<Gemm, Error> {
        let out = scores.subspan(0, matrix_bytes(keys, ROWS, 2))?;
        Ok(Gemm::bf16_nk(keys, DIM, ROWS, bf(s.keys.subspan(0, matrix_bytes(keys, DIM, 2))?, DIM), bf(s.queries, DIM), bf(out, ROWS))?)
    };
    let exp = |b: &DagBinder<'_>| -> Result<Operation, Error> {
        let out = scores.subspan(0, matrix_bytes(4096, ROWS, 2))?;
        let weights = s.sums.subspan(0, matrix_bytes(sum_rows(4096), ROWS, 4))?;
        Ok(Operation::Tpc(k.launch(
            b,
            PageKernel::Exp,
            &[(s.cursor, &[64]), (s.origin, &[64]), (out, &[ROWS, 4096]), (weights, &[ROWS, sum_rows(4096)])],
            &page_mask().words(exp_box(4096)),
            space([4096, 1], [exp_box(4096), 1]),
        )?))
    };
    type One<'x> = Box<dyn Fn(&DagBinder<'_>) -> Result<Vec<Operation>, Error> + 'x>;
    let cases: Vec<(&str, One<'_>)> = vec![
        ("one product 128x128x1024", Box::new(|_| Ok(vec![Operation::Gemm(small(128)?)]))),
        ("one product 2048x128x1024", Box::new(|_| Ok(vec![Operation::Gemm(small(2048)?)]))),
        ("one product 4096x128x1024", Box::new(|_| Ok(vec![Operation::Gemm(small(4096)?)]))),
        (
            "one row-loop product 2048x128x1024",
            Box::new(|_| Ok(vec![Operation::Gemm(small(2048)?.with_row_loop().ok_or("no row loop")?)])),
        ),
        ("one kernel launch on 24 cores", Box::new(|b| Ok(vec![exp(b)?]))),
        ("product then kernel", Box::new(|b| Ok(vec![Operation::Gemm(small(4096)?), exp(b)?]))),
    ];
    for (name, build) in &cases {
        let reuse = [scores];
        let dag = session.prepare_tiled_windows_reusing(&reuse, |b| {
            let nodes = build(b)?.into_iter().enumerate().map(|(i, op)| Node { op, after: if i == 0 { vec![] } else { vec![i - 1] } });
            Ok(b.with_tiled_reuse(nodes.collect(), &reuse)?)
        });
        let dag = match dag {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[pages-bench] trace {name}: prepare refused: {e}");
                continue;
            }
        };
        match crate::engine::direct_trace::capture(session, &dag) {
            Ok((split, steps)) => eprintln!("[pages-bench] trace {name}: ok, {} steps, {split}", steps.len()),
            Err(e) => eprintln!("[pages-bench] trace {name}: refused: {e}"),
        }
        if let Err(e) = session.release(dag) {
            eprintln!("[pages-bench] trace {name}: release: {e}");
        }
    }
}

/// The two products of a unit at other shapes: value rows from 64 to 256, FP8-143 operands
/// of the value product, 8,192 keys and 2,048 query rows.
fn shapes(session: &mut DagSession) -> Result<(), Error> {
    let hbm = session.alloc_hbm_aligned(128 << 20, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let (keys, queries) = (h.take(matrix_bytes(8192, DIM, 2))?, h.take(matrix_bytes(8192, DIM, 2))?);
    let scores = h.take(matrix_bytes(8192, 4096, 2))?;
    let values_t = h.take(matrix_bytes(256, 8192, 2))?;
    let partial = h.take(matrix_bytes(256, 8192, 4))?;
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    for (m, n) in [(4096u32, 1024u32), (8192, 1024), (4096, 2048), (2048, 2048), (8192, 2048), (4096, 4096), (4096, 8192)] {
        let out = sub(scores, matrix_bytes(m, n, 2))?;
        let qk = || -> Result<Gemm, Error> {
            Ok(Gemm::bf16_nk(m, DIM, n, bf(sub(keys, matrix_bytes(m, DIM, 2))?, DIM), bf(sub(queries, matrix_bytes(n, DIM, 2))?, DIM), bf(out, n))?)
        };
        time(session, &format!("scores {m}x{n} standard"), &[out], &|_, c| chain(qk().map(Operation::Gemm), c));
        time(session, &format!("scores {m}x{n} loop"), &[out], &|_, c| {
            chain(qk().and_then(|g| g.with_row_loop().ok_or_else(|| "no row loop".into())).map(Operation::Gemm), c)
        });
    }
    for (rows, k, n) in [(64u32, 4096u32, 1024u32), (128, 4096, 1024), (129, 4096, 1024), (192, 4096, 1024), (256, 4096, 1024), (128, 8192, 1024), (128, 4096, 2048), (129, 4096, 2048), (128, 4096, 4096), (128, 4096, 8192), (256, 4096, 8192)] {
        for fp8 in [false, true] {
            let el = if fp8 { 1 } else { 2 };
            let part = sub(partial, matrix_bytes(rows, n, 4))?;
            let pv = || -> Result<Operation, Error> {
                let (a, b) = (sub(values_t, matrix_bytes(rows, k, el))?, sub(scores, matrix_bytes(k, n, el))?);
                let c = Fp32Matrix::new(part.address(), part.bytes(), n);
                Ok(Operation::Fp32(if fp8 {
                    let fp = |s: Span, stride: u32| Fp8Matrix::new(s.address(), s.bytes(), stride, 7);
                    Fp32Gemm::fp8_143(rows, k, n, BLayout::Kn, fp(a, k), fp(b, n), c)?
                } else {
                    Fp32Gemm::new(rows, k, n, BLayout::Kn, bf(a, k), bf(b, n), c)?
                }))
            };
            let kind = if fp8 { "fp8" } else { "bf16" };
            time(session, &format!("values {kind} {rows}x{k}x{n}"), &[part], &|_, c| chain(pv(), c));
        }
    }
    Ok(())
}

/// Time one 4,096-key page across decode query counts (16, 128, 256, 512):
/// - `K Q^T` (`4096 x 128 x q`) showing G2CFirm's N % 512 == 0 planner cap,
/// - `Q K^T` (`q x 128 x 4096`) where the query count is M (allowed to be small),
/// - `V^T P^T` (`128 x 4096 x q`) and `P V` (`q x 4096 x 128`),
/// - `exp_out` (`512 -> live`) and full decode page units (`rows=512, live=128/256/512`).
fn narrow(session: &mut DagSession, k: &PageKernels<'_>, s: &Scratch) -> Result<(), Error> {
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    let slot = s.hbm_slots[0];
    // 1) K Q^T: keys as M=4096, queries as N=q
    for q in [16u32, 128, 256, 512] {
        let out = sub(slot, matrix_bytes(4096, q, 2))?;
        let qk = || -> Result<Operation, Error> {
            let g = Gemm::bf16_nk(4096, DIM, q, bf(sub(s.keys, matrix_bytes(4096, DIM, 2))?, DIM), bf(sub(s.queries, matrix_bytes(q, DIM, 2))?, DIM), bf(out, q))?;
            Ok(Operation::Gemm(g.with_row_loop().or_else(|| g.with_row_block(512)).unwrap_or(g)))
        };
        time(session, &format!("narrow KQt 4096x128x{q}"), &[out], &|_, c| chain(qk(), c));
    }
    // 2) Q K^T: queries as M=q, keys as N=4096 (HBM and SRAM)
    for (place, block) in [("hbm", Some(slot)), ("sram", s.sram_slots.first().copied())] {
        let Some(block) = block else { continue };
        for q in [16u32, 128, 256, 512] {
            let out = sub(block, matrix_bytes(q, 4096, 2))?;
            let qk = || -> Result<Operation, Error> {
                let g = Gemm::bf16_nk(q, DIM, 4096, bf(sub(s.queries, matrix_bytes(q, DIM, 2))?, DIM), bf(sub(s.keys, matrix_bytes(4096, DIM, 2))?, DIM), bf(out, 4096))?;
                Ok(Operation::Gemm(g))
            };
            time(session, &format!("narrow QKt {q}x128x4096 {place}"), &[out], &|_, c| chain(qk(), c));
        }
    }
    // 3) V^T P^T (128 x 4096 x q) and P V (q x 4096 x 128)
    for q in [16u32, 128, 256, 512] {
        let part = sub(s.partials, matrix_bytes(DIM, q, 4))?;
        let pv_t = || -> Result<Operation, Error> {
            Ok(Operation::Fp32(Fp32Gemm::new(
                DIM, 4096, q, BLayout::Kn,
                bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                bf(sub(slot, matrix_bytes(4096, q, 2))?, q),
                Fp32Matrix::new(part.address(), part.bytes(), q),
            )?))
        };
        time(session, &format!("narrow VtPt 128x4096x{q}"), &[part], &|_, c| chain(pv_t(), c));
        if matches!(q, 256 | 512) {
            let pv_tall = || -> Result<Operation, Error> {
                let g = Fp32Gemm::new(
                    DIM, 4096, q, BLayout::Kn,
                    bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                    bf(sub(slot, matrix_bytes(4096, q, 2))?, q),
                    Fp32Matrix::new(part.address(), part.bytes(), q),
                )?;
                Ok(Operation::Fp32(g.with_tall_rows().ok_or("no tall rows")?))
            };
            time(session, &format!("narrow VtPt tall 128x4096x{q}"), &[part], &|_, c| chain(pv_tall(), c));
        }
        if q == 256 {
            let pv_split = || -> Result<Operation, Error> {
                let g = Fp32Gemm::new(
                    DIM, 4096, q, BLayout::Kn,
                    bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                    bf(sub(slot, matrix_bytes(4096, q, 2))?, q),
                    Fp32Matrix::new(part.address(), part.bytes(), q),
                )?;
                Ok(Operation::Fp32(g.with_split_rows().ok_or("no split rows")?))
            };
            time(session, &format!("narrow VtPt split 128x4096x{q}"), &[part], &|_, c| chain(pv_split(), c));
        }
        let part_r = sub(s.partials, matrix_bytes(q, DIM, 4))?;
        let pv = || -> Result<Operation, Error> {
            Ok(Operation::Fp32(Fp32Gemm::new(
                q, 4096, DIM, BLayout::Kn,
                bf(sub(slot, matrix_bytes(q, 4096, 2))?, 4096),
                bf(sub(s.values, matrix_bytes(4096, DIM, 2))?, DIM),
                Fp32Matrix::new(part_r.address(), part_r.bytes(), DIM),
            )?))
        };
        time(session, &format!("narrow PV {q}x4096x128"), &[part_r], &|_, c| chain(pv(), c));
    }
    // 4) Full decode page unit (K Q^T 4096x512 + exp_out/exp + V^T P^T 128x4096xlive)
    for live in [128u32, 256, 512] {
        let reuse = [s.hbm_slots[0], s.hbm_slots[1]];
        let g = Geometry { rows: 512, live_rows: live, dim: DIM, cursor: (s.cursor, 64), origin: (s.origin, 64) };
        time(session, &format!("narrow unit 4096 rows=512 live={live}"), &reuse, &|b, n| {
            let mut pipe = Pipeline::new(k, g, &reuse)?;
            let mut nodes = Vec::with_capacity(n * 3);
            let pbytes = matrix_bytes(CHANNELS, live, 4);
            for i in 0..n {
                pipe.unit(b, &mut nodes, &Unit {
                    keys: sub(s.staged, matrix_bytes(4096, DIM, 2))?,
                    key_rows: 4096,
                    queries: sub(s.queries, matrix_bytes(512, DIM, 2))?,
                    values_t: s.values_t,
                    partial: s.partials.subspan(i as u64 * pbytes, pbytes)?,
                    mask: ExpArgs { block: if live == 128 { 1 } else { 16 }, first_token: 0, key_offset: 0, window: 0, ring: 0, tile: if live == 128 { 1 } else { 16 }, interleaved: true },
                })?;
            }
            pipe.finish(&mut nodes);
            Ok(nodes)
        });
    }
    Ok(())
}

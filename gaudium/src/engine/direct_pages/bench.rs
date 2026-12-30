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

mod flat;
mod heads;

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
            "longctx" => longctx(session, &s)?,
            "lc2" => lc2(session, &kernels, kernels_dir, &s)?,
            "rows" => rows(session, &s)?,
            "heads" => heads::run(session)?,
            "flat" => flat::run(session, &s)?,
            "flat-tiles" => flat::tiles(session, &s)?,
            "dense" => dense(session)?,
            "numbers" => numbers(session, kernels_dir)?,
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

/// The FP8 weight that attn_softmax8 stores at key position `key` for a score of `x` / 512 octaves, in a row whose reference is
/// `n` octaves: the rule in the kernel's header, with its two tables in 1/256 of the format's steps.
fn softmax_code(x: f32, n: f32, key: usize) -> u8 {
    const FINE: [usize; 32] = [
        0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280,
        1408, 1536, 1856, 2048, 2112,
    ];
    const DEEP: [usize; 32] =
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 256, 256, 384, 512, 768, 1024, 1536];
    let sum = f64::from(x) / 64.0 - 8.0 * f64::from(n);
    // the nearest whole number to the exact sum, for every key alike; below 0 the kernel's sum, 240 above this one, has eight bits first
    let mut y = (sum + 112.0).round_ties_even();
    if y < 0.0 {
        let unit = 2f64.powi((((sum + 240.0).to_bits() >> 52) & 2047) as i32 - 1023 - 7);
        y = (((sum + 240.0) / unit).round_ties_even() * unit).round_ties_even().max(0.0) - 128.0;
    }
    let (group, block, fine) = (key / 32 % 4, key / 512 % 8, key % 512 < 256);
    let z = y as i32 - 8;
    let entry = if fine { z.max(-32) } else { (z + group as i32).max(-128) >> 2 };
    if entry >= 0 {
        return y as u8;
    }
    let (table, first) = if fine { (&FINE, 90 + 184 * group + 32 * block) } else { (&DEEP, 227 + 56 * group + 160 * block) };
    ((table[(entry + 32) as usize] + first % 256) / 256) as u8
}

/// Compares the queries-as-rows attention of [`super::row_pipe`] with the CPU, stage by stage: two K/V heads over a page and
/// over a window's ring, with BF16 and with FP8 weights and values. Prints the rms error of each stage relative to its rms, and how
/// many FP8 weights are not the byte of [`softmax_code`]. Then runs the units once more, each alone and joined
/// ([`RowPipeline::run`]), and fails unless every byte of their sums is the same.
fn numbers(session: &mut DagSession, dir: &std::path::Path) -> Result<(), Error> {
    use super::row_pipe::{self, RowMask, RowPageTexts, RowPipeline, RowRun, RowUnit};
    const D: usize = DIM as usize;
    let half = |x: f32| ((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) >> 16) as u16;
    let bf16 = |b: &[u8]| -> Vec<f32> { b.as_chunks::<2>().0.iter().map(|x| f32::from_bits(u32::from(u16::from_le_bytes(*x)) << 16)).collect() };
    let f32s = |b: &[u8]| -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect() };
    let e4m3 = |c: u8| {
        let (e, m) = (i32::from((c >> 3) & 15), f32::from(c & 7));
        let v = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
        if c & 0x80 != 0 { -v } else { v }
    };
    let codes: Vec<(f32, u8)> = (0..=0x77u8).map(|c| (e4m3(c), c)).collect();
    let fp8 = |x: f32| {
        let i = codes.partition_point(|c| c.0 < x.abs()).min(codes.len() - 1);
        let c = if i > 0 && x.abs() - codes[i - 1].0 < codes[i].0 - x.abs() { codes[i - 1].1 } else { codes[i].1 };
        c | if x < 0.0 { 0x80 } else { 0 }
    };
    let place = |k: usize| (k & !255) | ((k & 127) << 1) | ((k >> 7) & 1);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut normal = || {
        // (a sum of uniforms is normal enough)
        (0..12).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32
        }).sum::<f32>() - 6.0
    };
    let hbm = session.alloc_hbm_aligned(160 << 20, 4096)?;
    let texts = RowPageTexts::load(dir)?;
    let base = hbm.span();
    let err = |got: &[f32], want: &[f32]| {
        let (d, n) = got.iter().zip(want).fold((0f64, 0f64), |(d, n), (&g, &w)| (d + f64::from(g - w).powi(2), n + f64::from(w).powi(2)));
        (d / n.max(1e-300)).sqrt()
    };
    for (rows, block) in [(1024usize, 64usize), (64, 4), (16, 1)] {
        for (keys, cur, ring) in [(4096usize, 9000usize, false), (4096, 700, false), (2560, 700, true), (2560, 9000, true)] {
            // K unit rms, Q the same times Glimmer's score scale in 1/512 octaves, V as wide as Glimmer's
            let unit = |scale: f32, n: usize, rnd: &mut dyn FnMut() -> f32| -> Vec<f32> {
                (0..n).flat_map(|_| {
                    let v: Vec<f32> = (0..D).map(|_| rnd()).collect();
                    let s = scale / (v.iter().map(|x| x * x).sum::<f32>() / D as f32).sqrt();
                    v.into_iter().map(|x| f32::from_bits(u32::from(half(x * s)) << 16)).collect::<Vec<_>>()
                }).collect()
            };
            let q = unit(252.0, 2 * rows, &mut normal);
            let k = unit(1.0, 2 * keys, &mut normal);
            let v: Vec<f32> = (0..keys * 2 * D).map(|_| f32::from_bits(u32::from(half(0.6 * normal())) << 16)).collect();
            let bytes = |x: &[f32]| x.iter().flat_map(|&x| half(x).to_le_bytes()).collect::<Vec<u8>>();
            for eight in [false, true] {
                let kernels = texts.stage(session)?.with_fp8_values(eight);
                let mut h = Pool { span: base, used: 0 };
                let (qs, ks) = (h.take((2 * rows * D * 2) as u64)?, h.take((2 * keys * D * 2) as u64)?);
                let el = if eight { 1 } else { 2 };
                let vs = h.take((keys * 2 * D * el) as u64)?;
                let line_at = h.take(4096)?;
                let line = line_at;
                let scores = [h.take(SLOT)?, h.take(SLOT)?];
                let probs = [h.take(SLOT)?, h.take(SLOT)?];
                let (pu, su) = ((rows * 2 * D * 4) as u64, (rows * 128 * 4) as u64);
                let (part, stats, out) = (h.take(2 * pu)?, h.take(2 * su)?, h.take((2 * rows * D * 4) as u64)?);
                let at = |s: Span| s.address() - base.address();
                let stored = if eight {
                    let mut b = vec![0u8; keys * 2 * D];
                    for key in 0..keys {
                        for c in 0..2 * D {
                            b[place(key) * 2 * D + c] = fp8(0.5 * v[key * 2 * D + c]);
                        }
                    }
                    b
                } else {
                    bytes(&v)
                };
                let mut word = vec![0u8; 4096];
                word[..4].copy_from_slice(&(cur as u32).to_le_bytes());
                for (s, b) in [(qs, bytes(&q)), (ks, bytes(&k)), (vs, stored.clone()), (line, word)] {
                    session.upload_range(hbm, at(s), &b)?;
                }
                let dag = session.prepare_tiled_windows_reusing(&[], |b| {
                    let mut nodes = Vec::new();
                    let mut pipe = RowPipeline::new(&kernels, rows as u32, DIM, scores, probs)?;
                    let cursor = line.subspan(0, 4)?;
                    let mask = if ring {
                        RowMask::Ring { cursor, block_t: block as u32, t0: 0, window: 2048, ring: keys as u32 }
                    } else {
                        RowMask::Causal { cursor, block_t: block as u32, coff: 0, pbase: 0 }
                    };
                    for g in 0..2u64 {
                        pipe.unit(b, &mut nodes, &RowUnit {
                            queries: qs.subspan(g * (rows * D * 2) as u64, (rows * D * 2) as u64)?,
                            keys: ks.subspan(g * (keys * D * 2) as u64, (keys * D * 2) as u64)?,
                            key_rows: keys as u32,
                            values_pair: vs.subspan(0, (keys * 2 * D * el) as u64)?,
                            partial: part.subspan(g * pu, pu)?,
                            stats: stats.subspan(g * su, su)?,
                            mask,
                            block: None,
                        }, None, None)?;
                    }
                    pipe.finish(&mut nodes);
                    let whole = |s: Span, n: u64| s.subspan(0, n);
                    nodes.push(Node {
                        op: row_pipe::combine_vp(b, &kernels, rows as u32, 2, 1, whole(part, 2 * pu)?, whole(stats, 2 * su)?, whole(out, (2 * rows * D * 4) as u64)?)?,
                        after: vec![],
                    });
                    Ok(b.with_tiled_reuse(nodes, &[])?)
                }).map_err(|e| format!("prepare numbers: {e}"))?;
                session.run_streamed(&dag)?;
                session.release(dag)?;
                let mut line = format!("[numbers] rows={rows} keys={keys} cursor={cur} {} {}:", if ring { "ring" } else { "page" }, if eight { "fp8" } else { "bf16" });
                for g in 0..2usize {
                    let sc = bf16(&session.download_range(hbm, at(scores[g]), (rows * keys * 2) as u64)?);
                    let raw = session.download_range(hbm, at(probs[g]), (rows * keys * el) as u64)?;
                    let st = f32s(&session.download_range(hbm, at(stats) + g as u64 * su, su)?);
                    let pa = f32s(&session.download_range(hbm, at(part) + g as u64 * pu, pu)?);
                    let ou = f32s(&session.download_range(hbm, at(out) + (g * rows * D * 4) as u64, (rows * D * 4) as u64)?);
                    let p = if eight { raw.iter().map(|&c| e4m3(c)).collect() } else { bf16(&raw) };
                    let [mut ws, mut wp, mut wsum, mut wpart, mut wout] = [(); 5].map(|()| Vec::new());
                    let [mut gs, mut gp, mut gsum, mut gpart, mut gout] = [(); 5].map(|()| Vec::new());
                    let mut bytes = (0usize, 0usize, 0usize);
                    let mut first = String::new();
                    for r in (0..rows).step_by(rows.div_ceil(48)) {
                        let pos = (cur + r % block) as i64;
                        let sees = |key: usize| if ring { let back = (pos - key as i64).rem_euclid(keys as i64); back < 2048 && back <= pos } else { key as i64 <= pos };
                        let x: Vec<f32> = (0..keys).map(|key| (0..D).map(|c| q[(g * rows + r) * D + c] * k[(g * keys + key) * D + c]).sum()).collect();
                        let top = (0..keys).filter(|&key| sees(key)).map(|key| x[key]).fold(f32::MIN, f32::max);
                        let w: Vec<f32> = (0..keys).map(|key| if sees(key) { ((x[key] - top) / 512.0).exp2() } else { 0.0 }).collect();
                        let total: f32 = w.iter().sum();
                        let row = &p[r * keys..][..keys];
                        let mine: f32 = row.iter().sum();
                        for key in 0..keys {
                            ws.push(x[key]);
                            gs.push(sc[r * keys + key]);
                            wp.push(w[key] / total);
                            gp.push(row[if eight { place(key) } else { key }] / mine);
                            if eight {
                                let want = if sees(key) { softmax_code(sc[r * keys + key], st[r * 128], key) } else { 0 };
                                let got = raw[r * keys + place(key)];
                                if got != want && bytes.0 < 6 {
                                    first += &format!(" score {} against {} octaves at key {key}: {got}, not {want};", sc[r * keys + key], st[r * 128]);
                                }
                                bytes.0 += usize::from(got != want);
                                bytes.1 += usize::from((1..8).contains(&want));
                                bytes.2 += 1;
                            }
                        }
                        wsum.push(if eight { 0.5 * mine } else { mine });
                        gsum.push(st[r * 128 + 64]);
                        for c in 0..2 * D {
                            // the product of what the card stored, and the output of an exact softmax
                            let stored = |row: usize| if eight { e4m3(stored[row * 2 * D + c]) } else { v[row * 2 * D + c] };
                            wpart.push((0..keys).map(|n| row[n] * stored(n)).sum());
                            gpart.push(pa[r * 2 * D + c]);
                            if c / D == g {
                                wout.push((0..keys).map(|key| w[key] * v[key * 2 * D + c]).sum::<f32>() / total);
                                gout.push(ou[r * D + c % D]);
                            }
                        }
                    }
                    line += &format!(" head {g}: scores {:.4} weights {:.4} sums {:.4} products {:.4} output {:.4};", err(&gs, &ws), err(&gp, &wp), err(&gsum, &wsum), err(&gpart, &wpart), err(&gout, &wout));
                    if eight {
                        line += &format!(" {} of {} weights not as computed, {} below the normal numbers;{first}", bytes.0, bytes.2, bytes.1);
                    }
                }
                eprintln!("{line}");
                // (a second page of the same rows, one page further on)
                let pages = if ring { 1 } else { 2 };
                let units = 2 * pages as u64;
                let (part, stats) = (h.take(units * pu)?, h.take(units * su)?);
                let places = [h.take(SLOT)?, h.take(SLOT)?];
                let mut sums = |joined: bool| -> Result<Vec<u8>, Error> {
                    let dag = session.prepare_tiled_windows_reusing(&[], |b| {
                        let mut nodes = Vec::new();
                        let mut pipe = RowPipeline::new(&kernels, rows as u32, DIM, scores, probs)?.with_places(&places)?;
                        let cursor = line_at.subspan(0, 4)?;
                        let mask = |page: usize| if ring {
                            RowMask::Ring { cursor, block_t: block as u32, t0: 0, window: 2048, ring: keys as u32 }
                        } else {
                            RowMask::Causal { cursor, block_t: block as u32, coff: 0, pbase: (page * keys) as u32 }
                        };
                        let head = |s: Span, n: usize, g: usize| s.subspan((g * n * D * 2) as u64, (n * D * 2) as u64);
                        let (queries, page_keys) = ([head(qs, rows, 0)?, head(qs, rows, 1)?], [head(ks, keys, 0)?, head(ks, keys, 1)?]);
                        if joined {
                            pipe.run(b, &mut nodes, &RowRun {
                                queries: &queries, keys: &page_keys.repeat(pages), values: &vec![vs; pages], key_rows: keys as u32,
                                partial: part, stats, mask: mask(0), block: None,
                            }, |_| Ok(()))?;
                        } else {
                            for u in 0..2 * pages {
                                pipe.unit(b, &mut nodes, &RowUnit {
                                    queries: queries[u % 2], keys: page_keys[u % 2], key_rows: keys as u32, values_pair: vs,
                                    partial: part.subspan(u as u64 * pu, pu)?, stats: stats.subspan(u as u64 * su, su)?, mask: mask(u / 2), block: None,
                                }, None, None)?;
                            }
                        }
                        pipe.finish(&mut nodes);
                        Ok(b.with_tiled_reuse(nodes, &[])?)
                    }).map_err(|e| format!("prepare sums: {e}"))?;
                    session.upload_range(hbm, at(part), &vec![0x7f; (units * pu) as usize])?;
                    session.upload_range(hbm, at(stats), &vec![0x7f; (units * su) as usize])?;
                    session.run_streamed(&dag)?;
                    session.release(dag)?;
                    let mut got = session.download_range(hbm, at(part), units * pu)?;
                    got.extend(session.download_range(hbm, at(stats), units * su)?);
                    Ok(got)
                };
                let (alone, joined) = (sums(false)?, sums(true)?);
                let odd = alone.iter().zip(&joined).filter(|(a, b)| a != b).count();
                eprintln!("[numbers] rows={rows} keys={keys} cursor={cur}: {odd} of {} bytes of the joined sums differ", alone.len());
                if odd > 0 {
                    return Err("joined units do not give the sums of single ones".into());
                }
            }
        }
    }
    Ok(())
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

/// Comprehensive long-context MME & SRAM microbenchmark plus bit-identity verification:
/// - Decode Q@K^T (`block128`/`block256` SRAM vs HBM), V^T@P^T (`Kn` split SRAM/HBM, `Nk` tall HBM,
///   `Nk` standard SRAM), and P@V (SRAM vs HBM), for both 4096 full pages and 2560 SWA rings.
/// - Prefill Q@K^T (`512/1024/2048` SRAM vs HBM), V^T@P^T (`Nk` tall/standard/bf16_long_nk/fp8),
///   and dense FP8 projections at `M = 512` vs `M = 1024` with `A` in SRAM vs HBM.
/// - Exact bit-identity check between T=1 (`M=16`) and T=16 (`M=256 block256`) Q@K^T, and between
///   standard / tall / split-SRAM / Nk-tall V^T@P^T and P@V.
fn longctx(session: &mut DagSession, s: &Scratch) -> Result<(), Error> {
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    let hbm_slot = s.hbm_slots[0];
    let sram0 = s.sram_slots.first().copied();
    let sram1 = s.sram_slots.get(1).copied();
    let sram_all = if let (Some(a), Some(b)) = (sram0, sram1) {
        // Combine contiguous SRAM slots into one large span if needed (e.g. for 1024x19968 FP8).
        let _ = (a, b);
        s.sram_slots.len()
    } else {
        0
    };
    eprintln!("[pages-bench] longctx: sram_slots={sram_all} (each {} MiB)", SLOT >> 20);

    // 1) Decode Q @ K^T (4096 and 2560 keys), standard vs with_row_block, HBM vs SRAM
    for keys in [4096u32, 2560] {
        for (place, out_buf) in [("hbm", Some(hbm_slot)), ("sram", sram0)] {
            let Some(out_buf) = out_buf else { continue };
            for q in [16u32, 128, 256] {
                let out = sub(out_buf, matrix_bytes(q, keys, 2))?;
                let qk = || -> Result<Gemm, Error> {
                    Ok(Gemm::bf16_nk(
                        q,
                        DIM,
                        keys,
                        bf(sub(s.queries, matrix_bytes(q, DIM, 2))?, DIM),
                        bf(sub(s.keys, matrix_bytes(keys, DIM, 2))?, DIM),
                        bf(out, keys),
                    )?)
                };
                time(session, &format!("lc QKt {q}x128x{keys} {place} std"), &[out], &|_, c| chain(qk().map(Operation::Gemm), c));
                if matches!(q, 128 | 256) {
                    time(session, &format!("lc QKt {q}x128x{keys} {place} blk{q}"), &[out], &|_, c| {
                        chain(qk().and_then(|g| g.with_row_block(q).ok_or_else(|| "no row block".into())).map(Operation::Gemm), c)
                    });
                }
            }
        }
    }

    // 2) Decode V^T @ P^T (128 x keys x q): Kn vs Nk, standard vs tall vs split, B/C in HBM vs SRAM
    for keys in [4096u32, 2560] {
        for q in [128u32, 256] {
            let part_hbm = sub(s.partials, matrix_bytes(DIM, q, 4))?;
            let part_sram = sram1.and_then(|sp| sp.subspan(0, matrix_bytes(DIM, q, 4)).ok());
            for (b_place, b_buf) in [("hbm", Some(hbm_slot)), ("sram", sram0)] {
                let Some(b_buf) = b_buf else { continue };
                let b_span = sub(b_buf, matrix_bytes(keys, q, 2))?;
                for (bl_name, bl, b_stride) in [("Kn", BLayout::Kn, q), ("Nk", BLayout::Nk, keys)] {
                    let mk = |dst: Span| -> Result<Fp32Gemm, Error> {
                        Ok(Fp32Gemm::new(
                            DIM,
                            keys,
                            q,
                            bl,
                            bf(sub(s.values_t, matrix_bytes(DIM, keys, 2))?, keys),
                            bf(b_span, b_stride),
                            Fp32Matrix::new(dst.address(), dst.bytes(), q),
                        )?)
                    };
                    time(session, &format!("lc VtPt {bl_name} 128x{keys}x{q} B={b_place} C=hbm std"), &[part_hbm], &|_, c| {
                        chain(mk(part_hbm).map(Operation::Fp32), c)
                    });
                    if q == 256 {
                        time(session, &format!("lc VtPt {bl_name} 128x{keys}x{q} B={b_place} C=hbm tall"), &[part_hbm], &|_, c| {
                            chain(mk(part_hbm).and_then(|g| g.with_tall_rows().ok_or_else(|| "no tall".into())).map(Operation::Fp32), c)
                        });
                        if bl == BLayout::Kn {
                            time(session, &format!("lc VtPt {bl_name} 128x{keys}x{q} B={b_place} C=hbm split"), &[part_hbm], &|_, c| {
                                chain(mk(part_hbm).and_then(|g| g.with_split_rows().ok_or_else(|| "no split".into())).map(Operation::Fp32), c)
                            });
                            if let Some(ps) = part_sram {
                                time(session, &format!("lc VtPt {bl_name} 128x{keys}x{q} B={b_place} C=sram split"), &[ps], &|_, c| {
                                    chain(mk(ps).and_then(|g| g.with_split_rows().ok_or_else(|| "no split".into())).map(Operation::Fp32), c)
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 3) Decode P @ V (q x 4096 x 128) with A=P in SRAM vs HBM, C in HBM vs SRAM
    for q in [16u32, 128, 256] {
        let part_hbm = sub(s.partials, matrix_bytes(q, DIM, 4))?;
        let part_sram = sram1.and_then(|sp| sp.subspan(0, matrix_bytes(q, DIM, 4)).ok());
        for (a_place, a_buf) in [("hbm", Some(hbm_slot)), ("sram", sram0)] {
            let Some(a_buf) = a_buf else { continue };
            let a_span = sub(a_buf, matrix_bytes(q, 4096, 2))?;
            for (c_place, dst) in [("hbm", Some(part_hbm)), ("sram", part_sram)] {
                let Some(dst) = dst else { continue };
                let pv = || -> Result<Operation, Error> {
                    Ok(Operation::Fp32(Fp32Gemm::new(
                        q,
                        4096,
                        DIM,
                        BLayout::Kn,
                        bf(a_span, 4096),
                        bf(sub(s.values, matrix_bytes(4096, DIM, 2))?, DIM),
                        Fp32Matrix::new(dst.address(), dst.bytes(), DIM),
                    )?))
                };
                time(session, &format!("lc PV {q}x4096x128 A={a_place} C={c_place}"), &[dst], &|_, c| chain(pv(), c));
            }
        }
    }

    // 4) Prefill Q @ K^T (512, 1024, 2048 x 128 x 4096) SRAM vs HBM
    let pf_hbm = session.alloc_hbm_aligned(96 << 20, 4096)?;
    let mut ph = Pool { span: pf_hbm.span(), used: 0 };
    let pf_q = ph.take(matrix_bytes(2048, DIM, 2))?;
    let pf_s = ph.take(matrix_bytes(2048, 4096, 2))?;
    let pf_p = ph.take(matrix_bytes(DIM, 2048, 4))?;
    let pf_sram16 = if s.sram_slots.len() >= 2 {
        // Check contiguous 16 MiB SRAM window for 2048x4096 if slots are contiguous.
        let a = s.sram_slots[0];
        let b = s.sram_slots[1];
        if a.address() + a.bytes() == b.address() {
            Some(a) // 8 MiB slot for 1024x4096
        } else {
            Some(a)
        }
    } else {
        sram0
    };
    for m in [512u32, 1024, 2048] {
        for (place, buf) in [("hbm", Some(pf_s)), ("sram", pf_sram16)] {
            let Some(buf) = buf else { continue };
            let Ok(out) = buf.subspan(0, matrix_bytes(m, 4096, 2)) else { continue };
            let qk = || -> Result<Gemm, Error> {
                Ok(Gemm::bf16_nk(
                    m,
                    DIM,
                    4096,
                    bf(sub(pf_q, matrix_bytes(m, DIM, 2))?, DIM),
                    bf(sub(s.keys, matrix_bytes(4096, DIM, 2))?, DIM),
                    bf(out, 4096),
                )?)
            };
            time(session, &format!("lc pf QKt {m}x128x4096 {place} blk512"), &[out], &|_, c| {
                chain(qk().and_then(|g| g.with_row_block(512).ok_or_else(|| "no blk512".into())).map(Operation::Gemm), c)
            });
            if m >= 1024 {
                time(session, &format!("lc pf QKt {m}x128x4096 {place} loop"), &[out], &|_, c| {
                    chain(qk().and_then(|g| g.with_row_loop().ok_or_else(|| "no loop".into())).map(Operation::Gemm), c)
                });
            }
        }
    }

    // 5) Prefill V^T @ P^T (128 x 4096 x {512, 1024, 2048}): Fp32 Nk/Kn, tall(512), bf16_long_nk + with_tall_nk, fp8
    for n in [512u32, 1024, 2048] {
        let dst_f32 = sub(pf_p, matrix_bytes(DIM, n, 4))?;
        let dst_bf = sub(pf_p, matrix_bytes(DIM, n, 2))?;
        for (bl_name, bl, b_stride) in [("Kn", BLayout::Kn, n), ("Nk", BLayout::Nk, 4096)] {
            let b_span = sub(pf_s, matrix_bytes(4096, n, 2))?;
            let mk = || -> Result<Fp32Gemm, Error> {
                Ok(Fp32Gemm::new(
                    DIM,
                    4096,
                    n,
                    bl,
                    bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                    bf(b_span, b_stride),
                    Fp32Matrix::new(dst_f32.address(), dst_f32.bytes(), n),
                )?)
            };
            time(session, &format!("lc pf VtPt f32 {bl_name} 128x4096x{n} hbm std"), &[dst_f32], &|_, c| {
                chain(mk().map(Operation::Fp32), c)
            });
            if n == 512 {
                time(session, &format!("lc pf VtPt f32 {bl_name} 128x4096x{n} hbm tall"), &[dst_f32], &|_, c| {
                    chain(mk().and_then(|g| g.with_tall_rows().ok_or_else(|| "no tall".into())).map(Operation::Fp32), c)
                });
            }
            if let Some(sb) = sram0 {
                if let Ok(b_sram) = sb.subspan(0, matrix_bytes(4096, n, 2)) {
                    let mks = || -> Result<Fp32Gemm, Error> {
                        Ok(Fp32Gemm::new(
                            DIM,
                            4096,
                            n,
                            bl,
                            bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                            bf(b_sram, b_stride),
                            Fp32Matrix::new(dst_f32.address(), dst_f32.bytes(), n),
                        )?)
                    };
                    time(session, &format!("lc pf VtPt f32 {bl_name} 128x4096x{n} B=sram std"), &[dst_f32], &|_, c| {
                        chain(mks().map(Operation::Fp32), c)
                    });
                }
            }
        }
        // BF16-output single-pass 128-row with_tall_nk (BLayout::Nk -> P row-major!)
        let b_span = sub(pf_s, matrix_bytes(4096, n, 2))?;
        let mk_bf = || -> Result<Gemm, Error> {
            let g = Gemm::bf16_long_nk(
                DIM,
                4096,
                n,
                bf(sub(s.values_t, matrix_bytes(DIM, 4096, 2))?, 4096),
                bf(b_span, 4096),
                bf(dst_bf, n),
            )?;
            g.with_tall_nk().ok_or_else(|| "no tall_nk".into())
        };
        time(session, &format!("lc pf VtPt bf16_long_nk 128x4096x{n} hbm tall"), &[dst_bf], &|_, c| {
            chain(mk_bf().map(Operation::Gemm), c)
        });
    }

    // 6) Prefill dense FP8 projections at M=512 vs M=1024, A in HBM vs SRAM
    {
        let shapes = [[6656u32, 4096u32], [6656, 512], [4096, 6656], [6656, 19968], [19968, 6656]];
        let dhbm = session.alloc_hbm_aligned(256 << 20, 4096)?;
        let mut dh = Pool { span: dhbm.span(), used: 0 };
        let a_hbm = dh.take(matrix_bytes(1024, 19968, 1))?;
        let b_hbm = dh.take(matrix_bytes(19968, 6656, 1))?;
        let c_hbm = dh.take(matrix_bytes(1024, 19968, 2))?;
        // Use remaining SRAM or sram0 for A when it fits in 8 MiB (up to 1024x6656 = 6.5 MiB!)
        for &[k, n] in &shapes {
            for m in [512u32, 1024] {
                let a_bytes = matrix_bytes(m, k, 1);
                let a_sram = sram0.and_then(|sp| sp.subspan(0, a_bytes).ok());
                for (place, a_sp) in [("hbm", Some(a_hbm)), ("sram", a_sram)] {
                    let Some(a_sp) = a_sp else { continue };
                    let a_sub = sub(a_sp, a_bytes)?;
                    let b_sub = sub(b_hbm, matrix_bytes(n, k, 1))?;
                    let c_sub = sub(c_hbm, matrix_bytes(m, n, 2))?;
                    let prod = || -> Result<Operation, Error> {
                        let fp = |sp: Span| Fp8Matrix::new(sp.address(), sp.bytes(), k, 7);
                        let panel = Gemm::fp8_143_panel_nk(m, k, n, fp(a_sub), fp(b_sub), bf(c_sub, n))?;
                        let walk = panel.with_panel_walk(512, n.clamp(512, 32768), false).unwrap_or(panel);
                        Ok(Operation::Gemm(walk))
                    };
                    let mac = f64::from(m) * f64::from(k) * f64::from(n);
                    match slope(session, &[c_sub], &|_, cnt| chain(prod(), cnt)) {
                        Ok((each, launch)) => eprintln!(
                            "[pages-bench] lc dense fp8 {m}x{k}x{n} A={place}: each_us={each:.1} launch_us={launch:.0} tmac_per_s={:.1}",
                            mac / each / 1e6
                        ),
                        Err(e) => eprintln!("[pages-bench] lc dense fp8 {m}x{k}x{n} A={place}: refused: {e}"),
                    }
                }
            }
        }
    }

    // 7) Bit-identity checks on real device data (T=1 vs T=16 QKt; VtPt std/tall/split-SRAM/Nk-tall vs PV)
    {
        let chk = session.alloc_hbm_aligned(32 << 20, 4096)?;
        let mut ch = Pool { span: chk.span(), used: 0 };
        let q_buf = ch.take(matrix_bytes(256, DIM, 2))?;
        let k_buf = ch.take(matrix_bytes(4096, DIM, 2))?;
        let vt_buf = ch.take(matrix_bytes(DIM, 4096, 2))?;
        let v_buf = ch.take(matrix_bytes(4096, DIM, 2))?;
        let p_kn = ch.take(matrix_bytes(4096, 256, 2))?; // [4096, 256] (P^T)
        let p_nk = ch.take(matrix_bytes(256, 4096, 2))?; // [256, 4096] (P)
        let s16 = ch.take(matrix_bytes(16, 4096, 2))?;
        let s256 = ch.take(matrix_bytes(256, 4096, 2))?;
        let o_std = ch.take(matrix_bytes(DIM, 256, 4))?;
        let o_tall = ch.take(matrix_bytes(DIM, 256, 4))?;
        let o_split = ch.take(matrix_bytes(DIM, 256, 4))?;
        let o_nk = ch.take(matrix_bytes(DIM, 256, 4))?;
        let o_pv16 = ch.take(matrix_bytes(16, DIM, 4))?;

        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_bf16 = || -> u16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((seed >> 40) as i32) as f32 / (1 << 24) as f32 - 0.5) * 0.5;
            (f.to_bits() >> 16) as u16
        };
        let fill = |n: usize, gen: &mut dyn FnMut() -> u16| -> Vec<u16> { (0..n).map(|_| gen()).collect() };
        let to_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let qv = fill(256 * 128, &mut next_bf16);
        let kv = fill(4096 * 128, &mut next_bf16);
        let vv = fill(4096 * 128, &mut next_bf16);
        let mut vtv = vec![0u16; 128 * 4096];
        for r in 0..4096 { for d in 0..128 { vtv[d * 4096 + r] = vv[r * 128 + d]; } }
        let p_nkv = fill(256 * 4096, &mut next_bf16);
        let mut p_knv = vec![0u16; 4096 * 256];
        for r in 0..256 { for k in 0..4096 { p_knv[k * 256 + r] = p_nkv[r * 4096 + k]; } }

        let base = chk.address();
        let up = |sess: &mut DagSession, sp: Span, b: &[u8]| -> Result<(), Error> {
            sess.upload_range(chk, sp.address() - base, b)?;
            Ok(())
        };
        up(session, q_buf, &to_bytes(&qv))?;
        up(session, k_buf, &to_bytes(&kv))?;
        up(session, v_buf, &to_bytes(&vv))?;
        up(session, vt_buf, &to_bytes(&vtv))?;
        up(session, p_nk, &to_bytes(&p_nkv))?;
        up(session, p_kn, &to_bytes(&p_knv))?;

        let run1 = |sess: &mut DagSession, op: Operation| -> Result<(), Error> {
            let dag = sess.prepare_tiled_windows_reusing(&[], |_| Ok(vec![Node { op, after: vec![] }]))?;
            let r = sess.run_streamed(&dag);
            sess.release(dag)?;
            r?;
            Ok(())
        };
        // QKt 16 vs QKt 256 block256
        run1(session, Operation::Gemm(Gemm::bf16_nk(16, DIM, 4096, bf(sub(q_buf, matrix_bytes(16, DIM, 2))?, DIM), bf(k_buf, DIM), bf(s16, 4096))?))?;
        run1(session, Operation::Gemm(Gemm::bf16_nk(256, DIM, 4096, bf(q_buf, DIM), bf(k_buf, DIM), bf(s256, 4096))?.with_row_block(256).unwrap()))?;
        let d_s16 = session.download_range(chk, s16.address() - base, s16.bytes())?;
        let d_s256 = session.download_range(chk, s256.address() - base, s16.bytes())?;
        let qk_diff = d_s16.iter().zip(&d_s256).filter(|(a, b)| a != b).count();
        eprintln!("[pages-bench] lc bit-check QKt 16 vs 256_blk256: diff_bytes={qk_diff}/{}", d_s16.len());

        // VtPt Kn std vs Kn tall vs Kn split (HBM) vs Nk tall vs PV 16
        run1(session, Operation::Fp32(Fp32Gemm::new(DIM, 4096, 256, BLayout::Kn, bf(vt_buf, 4096), bf(p_kn, 256), Fp32Matrix::new(o_std.address(), o_std.bytes(), 256))?))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(DIM, 4096, 256, BLayout::Kn, bf(vt_buf, 4096), bf(p_kn, 256), Fp32Matrix::new(o_tall.address(), o_tall.bytes(), 256))?.with_tall_rows().unwrap()))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(DIM, 4096, 256, BLayout::Kn, bf(vt_buf, 4096), bf(p_kn, 256), Fp32Matrix::new(o_split.address(), o_split.bytes(), 256))?.with_split_rows().unwrap()))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(DIM, 4096, 256, BLayout::Nk, bf(vt_buf, 4096), bf(p_nk, 4096), Fp32Matrix::new(o_nk.address(), o_nk.bytes(), 256))?.with_tall_rows().unwrap()))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(16, 4096, DIM, BLayout::Kn, bf(sub(p_nk, matrix_bytes(16, 4096, 2))?, 4096), bf(v_buf, DIM), Fp32Matrix::new(o_pv16.address(), o_pv16.bytes(), DIM))?))?;

        let dl_f32 = |sess: &mut DagSession, sp: Span| -> Result<Vec<f32>, Error> {
            let b = sess.download_range(chk, sp.address() - base, sp.bytes())?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let f_std = dl_f32(session, o_std)?;
        let f_tall = dl_f32(session, o_tall)?;
        let f_split = dl_f32(session, o_split)?;
        let f_nk = dl_f32(session, o_nk)?;
        let f_pv16 = dl_f32(session, o_pv16)?;
        let cmp = |name: &str, a: &[f32], b: &[f32]| {
            let mut exact = 0usize;
            let mut max_d = 0.0f32;
            for (&x, &y) in a.iter().zip(b) {
                if x.to_bits() != y.to_bits() { exact += 1; }
                max_d = max_d.max((x - y).abs());
            }
            eprintln!("[pages-bench] lc bit-check {name}: diff_elems={exact}/{} max_abs={max_d:.3e}", a.len());
        };
        cmp("VtPt Kn std vs Kn tall", &f_std, &f_tall);
        cmp("VtPt Kn std vs Kn split", &f_std, &f_split);
        cmp("VtPt Kn std vs Nk tall", &f_std, &f_nk);
        let mut f_std_16t = Vec::with_capacity(16 * 128);
        for r in 0..16 { for d in 0..128 { f_std_16t.push(f_std[d * 256 + r]); } }
        cmp("VtPt Kn std[0..16] vs PV 16", &f_std_16t, &f_pv16);
    }
    Ok(())
}

/// Phase-2 unified paged-attention benchmark (`GAUDIUM_PAGES_BENCH=lc2`):
/// measures K=4096/8192 PV (Kn/Nk, N=128 vs N=256 split_rows/split_loop),
/// TPC attn_softmax16i / attn_cols_exp / attn128_combinex in SRAM vs HBM,
/// and real pipelined 4-page decode & prefill units.
fn lc2(
    session: &mut DagSession,
    kernels: &PageKernels<'_>,
    kernels_dir: &std::path::Path,
    s: &Scratch,
) -> Result<(), Error> {
    use g2cf_exec::{
        kernel::Kernel as Elf,
        tpc::{Cache, Element::{Bf16, F32, I32}, KernelSpec, Operand::{Input, Output}, Tensor},
    };
    let sub = |sp: Span, bytes: u64| sp.subspan(0, bytes).map_err(Error::from);
    let sram0 = s.sram_slots.first().copied();
    let sram1 = s.sram_slots.get(1).copied();
    let sram2 = s.sram_slots.get(2).copied();
    let sram3 = s.sram_slots.get(3).copied();
    let hbm_slot = s.hbm_slots[0];

    let big = session.alloc_hbm_aligned(256 << 20, 4096)?;
    let mut bh = Pool { span: big.span(), used: 0 };
    let v_8k = bh.take(matrix_bytes(8192, DIM, 2))?;
    let vt_8k = bh.take(matrix_bytes(DIM, 8192, 2))?;
    let v_both = bh.take(matrix_bytes(4096, 256, 2))?;
    let p_hbm = bh.take(matrix_bytes(2048, 4096, 2))?;
    let p_hbm2 = bh.take(matrix_bytes(2048, 4096, 2))?;
    let out_hbm = bh.take(matrix_bytes(2048, 256, 4))?;
    let stats_hbm = bh.take(matrix_bytes(2048, 128, 4) * 32)?;
    let parts_hbm = bh.take(matrix_bytes(256, DIM, 4) * 32 * 2)?;
    let ao_hbm = bh.take(matrix_bytes(256, DIM, 4) * 2)?;

    // 1) Decode T=1 PV: 16x4096x128 (Kn/Nk), 16x8192x128 (Kn/Nk), 16x4096x256 (Kn)
    for k in [4096u32, 8192] {
        for (bl_name, bl, b_span, b_ld) in [("Kn", BLayout::Kn, v_8k, DIM), ("Nk", BLayout::Nk, vt_8k, k)] {
            for (a_place, a_buf) in [("sram", sram0), ("hbm", Some(hbm_slot))] {
                let Some(a_buf) = a_buf else { continue };
                let a = sub(a_buf, matrix_bytes(16, k, 2))?;
                let c_dst = sram1.and_then(|sp| sp.subspan(0, matrix_bytes(16, DIM, 4)).ok()).unwrap_or(out_hbm);
                let c_dst = sub(c_dst, matrix_bytes(16, DIM, 4))?;
                let op = || -> Result<Operation, Error> {
                    Ok(Operation::Fp32(Fp32Gemm::new(
                        16,
                        k,
                        DIM,
                        bl,
                        bf(a, k),
                        bf(sub(b_span, matrix_bytes(k, DIM, 2))?, b_ld),
                        Fp32Matrix::new(c_dst.address(), c_dst.bytes(), DIM),
                    )?))
                };
                time(session, &format!("lc2 PV 16x{k}x128 {bl_name} A={a_place}"), &[c_dst], &|_, cnt| chain(op(), cnt));
            }
        }
    }

    // 2) Idea 2A: V_both [4096, 256] (two KV heads side by side, N=256 unlocks with_split_rows & with_split_loop!)
    for (m, k) in [(16u32, 4096u32), (256, 4096), (256, 2560), (512, 4096), (1024, 4096), (2048, 4096)] {
        for (a_place, a_buf) in [("sram", sram0), ("hbm", Some(p_hbm))] {
            let Some(a_buf) = a_buf else { continue };
            let Ok(a) = a_buf.subspan(0, matrix_bytes(m, k, 2)) else { continue };
            let b = sub(v_both, matrix_bytes(k, 256, 2))?;
            let c_hbm = sub(out_hbm, matrix_bytes(m, 256, 4))?;
            let c_sram = sram1.and_then(|sp| sp.subspan(0, matrix_bytes(m, 256, 4)).ok());
            for (c_place, dst) in [("hbm", Some(c_hbm)), ("sram", c_sram)] {
                if m > 256 && c_place == "sram" { continue; }
                let Some(dst) = dst else { continue };
                let mk = || -> Result<Fp32Gemm, Error> {
                    Ok(Fp32Gemm::new(m, k, 256, BLayout::Kn, bf(a, k), bf(b, 256), Fp32Matrix::new(dst.address(), dst.bytes(), 256))?)
                };
                if m == 16 {
                    time(session, &format!("lc2 PV256 {m}x{k}x256 A={a_place} C={c_place} std"), &[dst], &|_, cnt| {
                        chain(mk().map(Operation::Fp32), cnt)
                    });
                } else {
                    time(session, &format!("lc2 PV256 {m}x{k}x256 A={a_place} C={c_place} split"), &[dst], &|_, cnt| {
                        chain(mk().and_then(|g| g.with_split_rows().ok_or_else(|| "no split".into())).map(Operation::Fp32), cnt)
                    });
                    if m >= 1024 {
                        time(session, &format!("lc2 PV256 {m}x{k}x256 A={a_place} C={c_place} sploop"), &[dst], &|_, cnt| {
                            chain(mk().and_then(|g| g.with_split_loop(false).ok_or_else(|| "no sploop".into())).map(Operation::Fp32), cnt)
                        });
                    }
                }
            }
        }
    }

    // 3) Prefill PV N=128 BF16-output vs Fp32-output (512, 1024, 2048 x 4096 x 128)
    for m in [512u32, 1024, 2048] {
        let a = sub(p_hbm, matrix_bytes(m, 4096, 2))?;
        let b = sub(v_8k, matrix_bytes(4096, DIM, 2))?;
        let c_f32 = sub(out_hbm, matrix_bytes(m, DIM, 4))?;
        let c_bf = sub(out_hbm, matrix_bytes(m, DIM, 2))?;
        time(session, &format!("lc2 PV128 f32 {m}x4096x128 hbm"), &[c_f32], &|_, cnt| {
            chain(Fp32Gemm::new(m, 4096, DIM, BLayout::Kn, bf(a, 4096), bf(b, DIM), Fp32Matrix::new(c_f32.address(), c_f32.bytes(), DIM)).map(Operation::Fp32).map_err(Error::from), cnt)
        });
        time(session, &format!("lc2 PV128 bf16 {m}x4096x128 hbm"), &[c_bf], &|_, cnt| {
            chain(Gemm::bf16(m, 4096, DIM, bf(a, 4096), bf(b, DIM), bf(c_bf, DIM)).map(Operation::Gemm).map_err(Error::from), cnt)
        });
    }

    // 4) TPC timings: attn_cols_exp (SRAM vs HBM), attn_softmax16i (SRAM vs HBM), attn128_combinex
    for (place, slot) in [("sram", sram0), ("hbm", Some(hbm_slot))] {
        let Some(slot) = slot else { continue };
        for rows in [256u32, 1024] {
            let Ok(sc) = slot.subspan(0, matrix_bytes(4096, rows, 2)) else { continue };
            let sums = sub(s.sums, matrix_bytes(sum_rows(4096), rows, 4))?;
            let mask = ExpArgs { block: if rows == 256 { 16 } else { 64 }, first_token: 0, key_offset: 0, window: 0, ring: 0, tile: if rows == 256 { 16 } else { 512 }, interleaved: true };
            time(session, &format!("lc2 exp_inplace 4096x{rows} {place}"), &[sc, sums], &|b, cnt| {
                let op = Operation::Tpc(kernels.launch(
                    b,
                    PageKernel::Exp,
                    &[(s.cursor, &[64]), (s.origin, &[64]), (sc, &[rows, 4096]), (sums, &[rows, sum_rows(4096)])],
                    &mask.words(exp_box(4096)),
                    space([4096, 1], [exp_box(4096), 1]),
                )?);
                chain(Ok(op), cnt)
            });
        }
    }

    // Stage attn_softmax16i and attn128_combinex directly for bench
    let s16i_bytes = std::fs::read(kernels_dir.join("attn_softmax16i_gaudi2.o"))
        .map_err(|e| format!("read attn_softmax16i_gaudi2.o: {e}"))?;
    let comb_bytes = std::fs::read(kernels_dir.join("attn128_combinex_gaudi2.o"))
        .map_err(|e| format!("read attn128_combinex_gaudi2.o: {e}"))?;
    let auth_s16i = KernelSpec {
        text_sha384: crate::engine::direct_abi::pin(
            "1c344e13f4e2924fe1fe7696501d83c1dea2d2f3a1d0b1fb7e596803de20cf7d75eb38f9c841bd1482a0d06d25f7dcfa",
        ),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(F32)],
        scalar_words: 4,
        validate: |_, _, _| Ok(()),
    }
    .authenticate(Elf::elf(&s16i_bytes, ".text")?)
    .map_err(|e| format!("auth attn_softmax16i: {e}"))?;
    let auth_comb = KernelSpec {
        text_sha384: crate::engine::direct_abi::pin(
            "2afab3b07e5db186860e532ca7ade7f8dd9de6c325036ca82985468af2aed80378cab4f1265753517f85570e8722c2f5",
        ),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalar_words: 1,
        validate: |_, _, _| Ok(()),
    }
    .authenticate(Elf::elf(&comb_bytes, ".text")?)
    .map_err(|e| format!("auth attn128_combinex: {e}"))?;
    let h_s16i = session.stage_kernel(&auth_s16i).map_err(|e| format!("stage s16i: {e}"))?;
    let h_comb = session.stage_kernel(&auth_comb).map_err(|e| format!("stage comb: {e}"))?;

    let mk_s16i = |b: &DagBinder<'_>, rows: u32, batch: u32, t: u32, sc_sp: Span, p_sp: Span, st_sp: Span| -> Result<Operation, Error> {
        let bx = if batch >= 24 { [rows, batch.div_ceil(24)] } else { [rows.div_ceil((24 / batch).max(1)).next_multiple_of(2).max(2), 1] };
        let tensors = [
            Tensor::dense(sc_sp, &[4096, rows, batch])?,
            Tensor::dense(s.cursor.subspan(0, 4)?, &[1])?,
            Tensor::dense(p_sp, &[4096, rows, batch])?,
            Tensor::dense(st_sp, &[64, 2, rows, batch])?,
        ];
        Ok(Operation::Tpc(b.tpc_launch(
            h_s16i,
            &auth_s16i,
            &tensors,
            &[t, 1, 0, 0],
            space([rows, batch], bx),
            Cache::Prefetch,
        )?))
    };

    for (rows, t, batch) in [(16u32, 1u32, 1u32), (16, 1, 2), (256, 16, 1), (256, 16, 2), (1024, 64, 1)] {
        let bytes = matrix_bytes(rows * batch, 4096, 2);
        let st = sub(stats_hbm, 64 * 2 * u64::from(rows) * u64::from(batch) * 4)?;
        for (mode, sc_opt, p_opt) in [
            ("sram->sram", sram0, sram1),
            ("sram->hbm", sram0, Some(p_hbm)),
            ("hbm->hbm", Some(p_hbm), Some(p_hbm2)),
        ] {
            let (Some(sc_b), Some(p_b)) = (sc_opt, p_opt) else { continue };
            let (Ok(sc_sp), Ok(p_sp)) = (sc_b.subspan(0, bytes), p_b.subspan(0, bytes)) else { continue };
            time(session, &format!("lc2 softmax16i {rows}x4096x{batch} {mode}"), &[p_sp, st], &|b, cnt| {
                chain(mk_s16i(b, rows, batch, t, sc_sp, p_sp, st), cnt)
            });
        }
    }

    // attn128_combinex at 16 and 256 rows x 32 pages (128K)
    for (rows, nch) in [(16u32, 32u32), (256, 32), (16, 64), (256, 64)] {
        let g = 2u32;
        let parts = sub(parts_hbm, u64::from(DIM) * u64::from(rows) * u64::from(g * nch) * 4)?;
        let st = sub(stats_hbm, 64 * 2 * u64::from(rows) * u64::from(g * nch) * 4)?;
        let ao = sub(ao_hbm, u64::from(DIM) * u64::from(rows) * u64::from(g) * 4)?;
        let bx = rows.div_ceil(12).max(1);
        time(session, &format!("lc2 attn128_combinex R={rows} nch={nch}"), &[ao], &|b, cnt| {
            let tensors = [
                Tensor::dense(parts, &[DIM, rows, g * nch])?,
                Tensor::dense(st, &[64, 2, rows, g * nch])?,
                Tensor::dense(ao, &[DIM, rows, g])?,
            ];
            let op = Operation::Tpc(b.tpc_launch(
                h_comb,
                &auth_comb,
                &tensors,
                &[nch],
                space([rows, g], [bx, 1]),
                Cache::Prefetch,
            )?);
            chain(Ok(op), cnt)
        });
    }

    // 5) Real pipelined decode unit timing (per 4K page-head, 2-slot SRAM ping-pong, QKt+PV overlapped with softmax16i!)
    if let (Some(sl0), Some(sl1), Some(sl2), Some(sl3)) = (sram0, sram1, sram2, sram3) {
        // 5a) T=1 pipelined: QKt(16x128x4096 -> sram_sc) -> softmax16i(sram_sc -> sram_p) -> PV(16x4096x128 -> hbm)
        let q16 = sub(s.queries, matrix_bytes(16, DIM, 2))?;
        let k4 = sub(s.keys, matrix_bytes(4096, DIM, 2))?;
        let v4 = sub(v_8k, matrix_bytes(4096, DIM, 2))?;
        let sc_s = [sub(sl0, matrix_bytes(16, 4096, 2))?, sub(sl1, matrix_bytes(16, 4096, 2))?];
        let p_s = [sub(sl2, matrix_bytes(16, 4096, 2))?, sub(sl3, matrix_bytes(16, 4096, 2))?];
        let reuse = [sc_s[0], sc_s[1], p_s[0], p_s[1]];
        time(session, "lc2 pipe T=1 QKt+s16i+PV128 (sram)", &reuse, &|b, cnt| {
            let mut nodes = Vec::with_capacity(cnt * 3);
            let mut last_sm = [None::<usize>; 2];
            let mut last_pv = [None::<usize>; 2];
            let mut held: Option<(Operation, usize, usize)> = None;
            for i in 0..cnt {
                let slot = i % 2;
                let qk = Gemm::bf16_nk(16, DIM, 4096, bf(q16, DIM), bf(k4, DIM), bf(sc_s[slot], 4096))?;
                let qk_id = nodes.len();
                nodes.push(Node { op: Operation::Gemm(qk), after: last_sm[slot].into_iter().collect() });
                if let Some((pv_op, sm_id, pslot)) = held.take() {
                    let pv_id = nodes.len();
                    last_pv[pslot] = Some(pv_id);
                    nodes.push(Node { op: pv_op, after: vec![sm_id] });
                }
                let st_i = stats_hbm.subspan(i as u64 * 64 * 2 * 16 * 4, 64 * 2 * 16 * 4)?;
                let sm_id = nodes.len();
                last_sm[slot] = Some(sm_id);
                let mut sm_after = vec![qk_id];
                if let Some(pv_prev) = last_pv[slot] { sm_after.push(pv_prev); }
                nodes.push(Node { op: mk_s16i(b, 16, 1, 1, sc_s[slot], p_s[slot], st_i)?, after: sm_after });
                let part_i = parts_hbm.subspan((i % 32) as u64 * matrix_bytes(16, DIM, 4), matrix_bytes(16, DIM, 4))?;
                let pv = Fp32Gemm::new(16, 4096, DIM, BLayout::Kn, bf(p_s[slot], 4096), bf(v4, DIM), Fp32Matrix::new(part_i.address(), part_i.bytes(), DIM))?;
                held = Some((Operation::Fp32(pv), sm_id, slot));
            }
            if let Some((pv_op, sm_id, _)) = held.take() {
                nodes.push(Node { op: pv_op, after: vec![sm_id] });
            }
            Ok(nodes)
        });

        // 5b) T=16 Idea 2A pipelined: QKt(256x128x4096 blk256 -> sram_sc) -> softmax16i(sram_sc -> sram_p) -> PV256 split(256x4096x256 -> hbm)
        let q256 = sub(s.queries, matrix_bytes(256, DIM, 2))?;
        let sc256 = [sub(sl0, matrix_bytes(256, 4096, 2))?, sub(sl1, matrix_bytes(256, 4096, 2))?];
        let p256 = [sub(sl2, matrix_bytes(256, 4096, 2))?, sub(sl3, matrix_bytes(256, 4096, 2))?];
        let reuse256 = [sc256[0], sc256[1], p256[0], p256[1]];
        time(session, "lc2 pipe T=16 Idea2A QKt+s16i+PV256split (sram)", &reuse256, &|b, cnt| {
            let mut nodes = Vec::with_capacity(cnt * 3);
            let mut last_sm = [None::<usize>; 2];
            let mut last_pv = [None::<usize>; 2];
            let mut held: Option<(Operation, usize, usize)> = None;
            for i in 0..cnt {
                let slot = i % 2;
                let qk = Gemm::bf16_nk(256, DIM, 4096, bf(q256, DIM), bf(k4, DIM), bf(sc256[slot], 4096))?.with_row_block(256).unwrap();
                let qk_id = nodes.len();
                nodes.push(Node { op: Operation::Gemm(qk), after: last_sm[slot].into_iter().collect() });
                if let Some((pv_op, sm_id, pslot)) = held.take() {
                    let pv_id = nodes.len();
                    last_pv[pslot] = Some(pv_id);
                    nodes.push(Node { op: pv_op, after: vec![sm_id] });
                }
                let st_i = stats_hbm.subspan((i % 32) as u64 * 64 * 2 * 256 * 4, 64 * 2 * 256 * 4)?;
                let sm_id = nodes.len();
                last_sm[slot] = Some(sm_id);
                let mut sm_after = vec![qk_id];
                if let Some(pv_prev) = last_pv[slot] { sm_after.push(pv_prev); }
                nodes.push(Node { op: mk_s16i(b, 256, 1, 16, sc256[slot], p256[slot], st_i)?, after: sm_after });
                let part_i = out_hbm.subspan(0, matrix_bytes(256, 256, 4))?;
                let pv = Fp32Gemm::new(256, 4096, 256, BLayout::Kn, bf(p256[slot], 4096), bf(v_both, 256), Fp32Matrix::new(part_i.address(), part_i.bytes(), 256))?.with_split_rows().unwrap();
                held = Some((Operation::Fp32(pv), sm_id, slot));
            }
            if let Some((pv_op, sm_id, _)) = held.take() {
                nodes.push(Node { op: pv_op, after: vec![sm_id] });
            }
            Ok(nodes)
        });

        // 5c) T=16 Idea 2B pipelined: QKt(256x128x4096 blk256 -> sram) -> softmax16i(sram -> hbm) -> VtPt Nk tall(128x4096x256 -> hbm)
        let p_hbm_2 = [sub(p_hbm, matrix_bytes(256, 4096, 2))?, sub(p_hbm2, matrix_bytes(256, 4096, 2))?];
        let reuse2b = [sc256[0], sc256[1], p_hbm_2[0], p_hbm_2[1]];
        let vt4 = sub(vt_8k, matrix_bytes(DIM, 4096, 2))?;
        time(session, "lc2 pipe T=16 Idea2B QKt(sram)+s16i(->hbm)+VtPtNk_tall", &reuse2b, &|b, cnt| {
            let mut nodes = Vec::with_capacity(cnt * 3);
            let mut last_sm = [None::<usize>; 2];
            let mut last_pv = [None::<usize>; 2];
            let mut held: Option<(Operation, usize, usize)> = None;
            for i in 0..cnt {
                let slot = i % 2;
                let qk = Gemm::bf16_nk(256, DIM, 4096, bf(q256, DIM), bf(k4, DIM), bf(sc256[slot], 4096))?.with_row_block(256).unwrap();
                let qk_id = nodes.len();
                nodes.push(Node { op: Operation::Gemm(qk), after: last_sm[slot].into_iter().collect() });
                if let Some((pv_op, sm_id, pslot)) = held.take() {
                    let pv_id = nodes.len();
                    last_pv[pslot] = Some(pv_id);
                    nodes.push(Node { op: pv_op, after: vec![sm_id] });
                }
                let st_i = stats_hbm.subspan((i % 32) as u64 * 64 * 2 * 256 * 4, 64 * 2 * 256 * 4)?;
                let sm_id = nodes.len();
                last_sm[slot] = Some(sm_id);
                let mut sm_after = vec![qk_id];
                if let Some(pv_prev) = last_pv[slot] { sm_after.push(pv_prev); }
                nodes.push(Node { op: mk_s16i(b, 256, 1, 16, sc256[slot], p_hbm_2[slot], st_i)?, after: sm_after });
                let part_i = out_hbm.subspan(0, matrix_bytes(DIM, 256, 4))?;
                let pv = Fp32Gemm::new(DIM, 4096, 256, BLayout::Nk, bf(vt4, 4096), bf(p_hbm_2[slot], 4096), Fp32Matrix::new(part_i.address(), part_i.bytes(), 256))?.with_tall_rows().unwrap();
                held = Some((Operation::Fp32(pv), sm_id, slot));
            }
            if let Some((pv_op, sm_id, _)) = held.take() {
                nodes.push(Node { op: pv_op, after: vec![sm_id] });
            }
            Ok(nodes)
        });
    }

    // 6) Bit-checks: PV16 Kn vs PV16 Nk vs PV16x4096x256 vs PV256x4096x256 split
    {
        let chk = session.alloc_hbm_aligned(32 << 20, 4096)?;
        let mut ch = Pool { span: chk.span(), used: 0 };
        let p_buf = ch.take(matrix_bytes(256, 4096, 2))?;
        let v_buf = ch.take(matrix_bytes(4096, DIM, 2))?;
        let vt_buf = ch.take(matrix_bytes(DIM, 4096, 2))?;
        let vb_buf = ch.take(matrix_bytes(4096, 256, 2))?;
        let o_kn16 = ch.take(matrix_bytes(16, DIM, 4))?;
        let o_nk16 = ch.take(matrix_bytes(16, DIM, 4))?;
        let o_w16 = ch.take(matrix_bytes(16, 256, 4))?;
        let o_w256 = ch.take(matrix_bytes(256, 256, 4))?;
        let mut seed = 0x9876_5432_10fe_dcba_u64;
        let mut next_bf16 = || -> u16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((seed >> 40) as i32) as f32 / (1 << 24) as f32 - 0.5) * 0.5;
            (f.to_bits() >> 16) as u16
        };
        let to_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let pv: Vec<u16> = (0..256 * 4096).map(|_| next_bf16()).collect();
        let vv: Vec<u16> = (0..4096 * 128).map(|_| next_bf16()).collect();
        let mut vtv = vec![0u16; 128 * 4096];
        let mut vbv = vec![0u16; 4096 * 256];
        for r in 0..4096 {
            for d in 0..128 {
                vtv[d * 4096 + r] = vv[r * 128 + d];
                vbv[r * 256 + d] = vv[r * 128 + d];
                vbv[r * 256 + 128 + d] = next_bf16();
            }
        }
        let base = chk.address();
        session.upload_range(chk, p_buf.address() - base, &to_bytes(&pv))?;
        session.upload_range(chk, v_buf.address() - base, &to_bytes(&vv))?;
        session.upload_range(chk, vt_buf.address() - base, &to_bytes(&vtv))?;
        session.upload_range(chk, vb_buf.address() - base, &to_bytes(&vbv))?;
        let run1 = |sess: &mut DagSession, op: Operation| -> Result<(), Error> {
            let dag = sess.prepare_tiled_windows_reusing(&[], |_| Ok(vec![Node { op, after: vec![] }]))?;
            let r = sess.run_streamed(&dag);
            sess.release(dag)?;
            r?;
            Ok(())
        };
        let p16 = sub(p_buf, matrix_bytes(16, 4096, 2))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(16, 4096, DIM, BLayout::Kn, bf(p16, 4096), bf(v_buf, DIM), Fp32Matrix::new(o_kn16.address(), o_kn16.bytes(), DIM))?))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(16, 4096, DIM, BLayout::Nk, bf(p16, 4096), bf(vt_buf, 4096), Fp32Matrix::new(o_nk16.address(), o_nk16.bytes(), DIM))?))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(16, 4096, 256, BLayout::Kn, bf(p16, 4096), bf(vb_buf, 256), Fp32Matrix::new(o_w16.address(), o_w16.bytes(), 256))?))?;
        run1(session, Operation::Fp32(Fp32Gemm::new(256, 4096, 256, BLayout::Kn, bf(p_buf, 4096), bf(vb_buf, 256), Fp32Matrix::new(o_w256.address(), o_w256.bytes(), 256))?.with_split_rows().unwrap()))?;
        let dl_f32 = |sess: &mut DagSession, sp: Span| -> Result<Vec<f32>, Error> {
            let b = sess.download_range(chk, sp.address() - base, sp.bytes())?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let f_kn16 = dl_f32(session, o_kn16)?;
        let f_nk16 = dl_f32(session, o_nk16)?;
        let f_w16 = dl_f32(session, o_w16)?;
        let f_w256 = dl_f32(session, o_w256)?;
        let f_w16_h0: Vec<f32> = (0..16).flat_map(|r| f_w16[r * 256..r * 256 + 128].iter().copied()).collect();
        let f_w256_h0: Vec<f32> = (0..16).flat_map(|r| f_w256[r * 256..r * 256 + 128].iter().copied()).collect();
        let cmp = |name: &str, a: &[f32], b: &[f32]| {
            let exact = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let max_d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            eprintln!("[pages-bench] lc2 bit-check {name}: diff_elems={exact}/{} max_abs={max_d:.3e}", a.len());
        };
        cmp("PV16 Kn vs Nk", &f_kn16, &f_nk16);
        cmp("PV16 Kn vs PV16_256[0..128]", &f_kn16, &f_w16_h0);
        cmp("PV16 Kn vs PV256_256split[0..16,0..128]", &f_kn16, &f_w256_h0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::softmax_code;
    use crate::engine::direct_pages::row_pipe::SOFTMAX_F8_PERIOD;

    /// One large weight over equal small ones, at every depth: the small ones get their exact share of the row, within 0.1 % over a
    /// page, 0.4 % over the first keys of one, and 0.2 % in a window of 2,048 of a ring's 2,560 slots.
    #[test]
    fn small_softmax_weights_add_up() {
        let at = |y: i32, key: usize| softmax_code(64.0 * (y - 112) as f32, 0.0, key);
        assert_eq!([at(8, 0), at(9, 40), at(119, 7), at(-130, 3), at(-130, 511)], [8, 9, 119, 0, 0]);
        for y in -120..8i32 {
            let exact = f64::from(8 + y.rem_euclid(8)) * 2f64.powi(y.div_euclid(8) - 1);
            let runs: Vec<f64> = (0..128).map(|run| (0..32).map(|key| f64::from(at(y, 32 * run + key))).sum()).collect();
            let share = |sum: f64| 65536.0 / (65536.0 + sum);
            let off = |sum: f64, runs: usize| (share(sum) - share(32.0 * runs as f64 * exact)).abs();
            let first = (1..=128).map(|n| off(runs[..n].iter().sum(), n)).fold(0f64, f64::max);
            let window = (0..80).map(|lo| off((0..64).map(|run| runs[(lo + run) % 80]).sum(), 64)).fold(0f64, f64::max);
            let page = off(runs.iter().sum(), 128);
            assert!(page <= 0.001 && first <= 0.004 && window <= 0.002, "code {y}: {page} {first} {window}");
        }
    }

    /// A normal weight is the nearest one to the exact sum, and the same for every key: 512 equal scores of 40 among them.
    #[test]
    fn equal_scores_have_equal_weights() {
        for (x, n) in (0..2000).flat_map(|i| [(40.0 + 8.25 * i as f32, 0.0), (0.625 * i as f32, 1.0), (-7.0 * i as f32, 0.0)]) {
            let x = f32::from_bits(x.to_bits() & 0xffff_0000);
            let exact = f64::from(x) / 64.0 - 8.0 * f64::from(n) + 112.0;
            if (7.5..119.5).contains(&exact) {
                let code = exact.round_ties_even() as u8;
                assert!((0..4096).step_by(31).chain([0, 255, 256, 511]).all(|key| softmax_code(x, n, key) == code), "score {x} against {n} octaves");
            }
        }
    }

    /// A page's positions may be counted from the start of its chunk or of the context.
    #[test]
    fn softmax_weights_repeat_with_the_page() {
        let period = SOFTMAX_F8_PERIOD as usize;
        for key in (0..period).step_by(7) {
            let x = -(key as f32) * 3.0;
            assert_eq!(softmax_code(x, 0.0, key), softmax_code(x, 0.0, key + 5 * period), "{key}");
        }
    }
}

//! Attention over K/V pages whose rows hold all heads side by side (`GAUDIUM_PAGES_BENCH=flat`):
//! the products of a head read their columns out of wider rows, and one product can serve the
//! rows of all heads. Times are per 4,096-key page and layer, scores in SRAM as in the engine.
use super::*;

/// K/V heads, their width and the query heads of each.
const SHAPES: [[u32; 3]; 3] = [[8, 128, 4], [4, 256, 6], [2, 256, 8]];
const KEYS: u32 = 4096;
const PAGES: usize = 4;
/// Pages of the longer program.
const MOST: usize = 10;

#[derive(Clone, Copy, PartialEq)]
enum Out {
    F32,
    B16,
}
#[derive(Clone, Copy)]
struct View {
    at: Span,
    stride: u32,
}

/// `A[m, k] x B` with rows of B `b.stride` elements apart, `form` picks the walk.
fn product(size: [u32; 3], nk: bool, fp8: bool, a: Span, b: View, c: Span, out: Out, form: &str) -> Result<Operation, Error> {
    product_at(size, nk, fp8.then_some(7), a, b, c, out, form)
}

/// [`product`] of FP8 operands with this exponent bias, or of BF16 ones.
#[allow(clippy::too_many_arguments)]
fn product_at([m, k, n]: [u32; 3], nk: bool, bias: Option<u8>, a: Span, b: View, c: Span, out: Out, form: &str) -> Result<Operation, Error> {
    let fp8 = bias.is_some();
    let fp = |s: Span, stride: u32| Fp8Matrix::new(s.address(), s.bytes(), stride, bias.unwrap_or(7));
    let el = if fp8 { 1 } else { 2 };
    let a = a.subspan(0, matrix_bytes(m, k, el))?;
    let layout = if nk { BLayout::Nk } else { BLayout::Kn };
    if out == Out::B16 {
        let c = c.subspan(0, matrix_bytes(m, n, 2))?;
        let g = if fp8 {
            Gemm::fp8_143(m, k, n, layout, fp(a, k), fp(b.at, b.stride), bf(c, n))?
        } else {
            Gemm::bf16_nk(m, k, n, bf(a, k), bf(b.at, b.stride), bf(c, n))?
        };
        let g = match form {
            "plain" => Some(g),
            "block128" => g.with_row_block(128),
            "block256" => g.with_row_block(256),
            "block512" => g.with_row_block(512),
            "loop" => g.with_row_loop(),
            "diagonal" => g.with_diagonal_halves(),
            _ => None,
        };
        return Ok(Operation::Gemm(g.ok_or("this form does not take the product")?));
    }
    let c = c.subspan(0, matrix_bytes(m, n, 4))?;
    let c = Fp32Matrix::new(c.address(), c.bytes(), n);
    let g = if fp8 { Fp32Gemm::fp8_143(m, k, n, layout, fp(a, k), fp(b.at, b.stride), c)? } else { Fp32Gemm::new(m, k, n, layout, bf(a, k), bf(b.at, b.stride), c)? };
    let g = match form {
        "plain" => Some(g),
        "split" => g.with_split_rows(),
        "loop" => g.with_split_loop(false),
        "diagonal" => g.with_diagonal_halves(),
        _ => None,
    };
    Ok(Operation::Fp32(g.ok_or("this form does not take the product")?))
}

fn cut(s: Span, n: u32, i: u32) -> Result<Span, Error> {
    let one = s.bytes() / u64::from(n);
    Ok(s.subspan(u64::from(i) * one, one)?)
}

type Part<'x> = Box<dyn Fn(usize) -> Result<Vec<Operation>, Error> + 'x>;

/// Microseconds of one more page of `parts`, each page on its own.
fn page(session: &mut DagSession, label: &str, gb: f64, parts: &[&Part<'_>]) {
    let build = |_: &DagBinder<'_>, n: usize| -> Result<Vec<Node>, Error> {
        let mut nodes = vec![];
        for i in 0..n {
            for p in parts {
                nodes.extend(p(i)?.into_iter().map(|op| Node { op, after: vec![] }));
            }
        }
        Ok(nodes)
    };
    match wall(session, &[], 2, &build).and_then(|a| Ok((wall(session, &[], MOST, &build)? - a) / (MOST - 2) as f64)) {
        Ok(us) => eprintln!("[pages-bench] {label}: page_us={us:.2} gbs={:.0}", gb / us * 1e6),
        Err(e) => eprintln!("[pages-bench] {label}: refused: {e}"),
    }
}

pub(super) fn run(session: &mut DagSession, s: &Scratch) -> Result<(), Error> {
    let hbm = session.alloc_hbm_aligned(1 << 30, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let whole = matrix_bytes(KEYS, 1024, 2);
    let keys: Vec<Span> = (0..PAGES).map(|_| h.take(whole)).collect::<Result<_, _>>()?;
    let values: Vec<Span> = (0..PAGES).map(|_| h.take(whole)).collect::<Result<_, _>>()?;
    let queries = h.take(matrix_bytes(512, 1024, 2))?;
    let outs: Vec<Span> = (0..MOST).map(|_| h.take(matrix_bytes(512, 1024, 4))).collect::<Result<_, _>>()?;
    // (one slot of 8 MiB holds two pages of the scores of 512 rows, the last one the probabilities)
    let slots = &s.sram_slots;
    if slots.len() < 5 {
        return Err("the bench needs five SRAM slots".into());
    }
    let hbm_scores = h.take(matrix_bytes(512, KEYS, 4) * MOST as u64)?;
    let probs = h.take(matrix_bytes(512, KEYS, 2))?;
    let score = |i: usize, bytes: u64| -> Result<Span, Error> {
        let one = (4 << 20) as u64;
        if bytes <= one && i < 2 * slots.len() {
            return Ok(slots[i / 2].subspan((i as u64 % 2) * one, bytes)?);
        }
        Ok(hbm_scores.subspan(i as u64 * matrix_bytes(512, KEYS, 4), bytes)?)
    };
    for [kv, w, q] in SHAPES {
        let row = kv * w;
        for t in [1u32, 8, 16] {
            let (m, all) = (q * t, q * t * kv);
            for fp8 in [false, true] {
                let el = if fp8 { 1u64 } else { 2 };
                let bytes = matrix_bytes(KEYS, row, el);
                let gb = bytes as f64 / 1e9;
                let kind = if fp8 { "fp8" } else { "bf16" };
                let name = format!("flat {kv}x{w} rows {t} {kind}");
                let dense = |b: Span, j: u32| -> Result<View, Error> { Ok(View { at: cut(b.subspan(0, bytes)?, kv, j)?, stride: w }) };
                let flat = |b: Span, j: u32| -> Result<View, Error> {
                    let off = u64::from(j) * u64::from(w) * el;
                    Ok(View { at: b.subspan(off, bytes - off)?, stride: row })
                };
                let heads = |v: bool, wide: bool, out: Out, form: &'static str| -> Part<'_> {
                    let (keys, values, outs, score) = (&keys, &values, &outs, &score);
                    Box::new(move |i| {
                        (0..kv).map(|j| {
                            let b = if v { values[i % PAGES] } else { keys[i % PAGES] };
                            let b = if wide { flat(b, j)? } else { dense(b, j)? };
                            if v {
                                product([m, KEYS, w], false, fp8, cut(probs.subspan(0, matrix_bytes(all, KEYS, el))?, kv, j)?, b, cut(outs[i].subspan(0, matrix_bytes(all, w, 4))?, kv, j)?, out, form)
                            } else {
                                let c = score(i, matrix_bytes(all, KEYS, if out == Out::F32 { 4 } else { 2 }))?;
                                product([m, w, KEYS], true, fp8, cut(queries.subspan(0, matrix_bytes(all, w, el))?, kv, j)?, b, cut(c, kv, j)?, out, form)
                            }
                        }).collect()
                    })
                };
                let joint = |v: bool, out: Out, form: &'static str| -> Part<'_> {
                    let (keys, values, outs, score) = (&keys, &values, &outs, &score);
                    Box::new(move |i| {
                        let b = View { at: (if v { values[i % PAGES] } else { keys[i % PAGES] }).subspan(0, bytes)?, stride: row };
                        Ok(vec![if v {
                            product([all, KEYS, row], false, fp8, probs, b, outs[i], out, form)?
                        } else {
                            product([all, row, KEYS], true, fp8, queries, b, score(i, matrix_bytes(all, KEYS, if out == Out::F32 { 4 } else { 2 }))?, out, form)?
                        }])
                    })
                };
                // two products, each over half of the heads side by side
                let halves = |v: bool| -> Part<'_> {
                    let (keys, values, outs, score) = (&keys, &values, &outs, &score);
                    Box::new(move |i| {
                        (0..2).map(|u| {
                            let at = if v { values[i % PAGES] } else { keys[i % PAGES] };
                            let off = u64::from(u * row / 2) * el;
                            let b = View { at: at.subspan(off, bytes - off)?, stride: row };
                            if v {
                                let p = cut(probs.subspan(0, matrix_bytes(all, KEYS, el))?, 2, u)?;
                                product([all / 2, KEYS, row / 2], false, fp8, p, b, cut(outs[i], 2, u)?, Out::F32, "diagonal")
                            } else {
                                let c = cut(score(i, matrix_bytes(all, KEYS, 2))?, 2, u)?;
                                product([all / 2, row / 2, KEYS], true, fp8, cut(queries, 2, u)?, b, c, Out::B16, "diagonal")
                            }
                        }).collect()
                    })
                };
                let (s6, v4) = (halves(false), halves(true));
                let wide = if all >= 256 { "block256" } else if all >= 96 { "block128" } else { "plain" };
                let s1 = heads(false, false, Out::B16, "plain");
                let s2 = heads(false, true, Out::B16, "plain");
                let s3 = joint(false, Out::B16, wide);
                let s4 = joint(false, Out::B16, "diagonal");
                let s5 = joint(false, Out::F32, "diagonal");
                let v1 = heads(true, false, Out::F32, "plain");
                let v2 = joint(true, Out::F32, "plain");
                let v3 = joint(true, Out::F32, "diagonal");
                page(session, &format!("{name}: scores, a product a head"), gb, &[&s1]);
                page(session, &format!("{name}: scores, a product a head, flat rows"), gb, &[&s2]);
                page(session, &format!("{name}: scores, one product ({wide})"), gb, &[&s3]);
                page(session, &format!("{name}: scores, one product, diagonal halves"), gb, &[&s4]);
                if !fp8 {
                    page(session, &format!("{name}: FP32 scores, one product, diagonal halves"), gb, &[&s5]);
                }
                page(session, &format!("{name}: values, a product a head"), gb, &[&v1]);
                page(session, &format!("{name}: values, one product"), gb, &[&v2]);
                page(session, &format!("{name}: values, one product, diagonal halves"), gb, &[&v3]);
                page(session, &format!("{name}: scores, two products of half the heads, diagonal halves"), gb, &[&s6]);
                page(session, &format!("{name}: values, two products of half the heads, diagonal halves"), gb, &[&v4]);
                page(session, &format!("{name}: both, two products of half the heads, diagonal halves"), 2.0 * gb, &[&s6, &v4]);
                page(session, &format!("{name}: both, flat rows, scores a head, values diagonal"), 2.0 * gb, &[&s2, &v3]);
                page(session, &format!("{name}: both, one product each, diagonal halves"), 2.0 * gb, &[&s4, &v3]);
            }
        }
    }
    let half = hbm_scores.bytes() / 2;
    let halves = [hbm_scores.subspan(0, half)?, hbm_scores.subspan(half, half)?];
    tall_bits(session, hbm, [probs, values[0], halves[0], halves[1]])?;
    bits(session, hbm, [probs, values[0], values[1], outs[0], outs[1], queries, hbm_scores])
}

/// Prompt tiles of 512 rows: a head's products over dense rows and over rows of all heads.
pub(super) fn tiles(session: &mut DagSession, s: &Scratch) -> Result<(), Error> {
    let hbm = session.alloc_hbm_aligned(1 << 30, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let bank = h.take(matrix_bytes(KEYS, 1024, 2) * PAGES as u64)?;
    let rows = h.take(matrix_bytes(3072, KEYS, 2))?;
    let outs = h.take(matrix_bytes(3072, 256, 4) * 40)?;
    let scores = h.take(matrix_bytes(3072, KEYS, 2) * 10)?;
    let _ = s;
    for [kv, w, q] in SHAPES {
        let (m, row) = (q * 512, kv * w);
        for (what, nk, fp8, forms) in [
            ("scores", true, false, ["block512", "loop"]),
            ("values", false, true, ["split", "loop"]),
            ("values", false, false, ["split", "loop"]),
        ] {
            let el = if fp8 { 1u64 } else { 2 };
            let page_bytes = matrix_bytes(KEYS, row, el);
            for form in forms {
                for wide in [false, true] {
                    let part: Part<'_> = Box::new(move |i| {
                        let j = i as u32 % kv;
                        let at = bank.subspan((i as u64 / u64::from(kv)) % PAGES as u64 * page_bytes, page_bytes)?;
                        let off = u64::from(j) * u64::from(w) * el;
                        let b = if wide { View { at: at.subspan(off, page_bytes - off)?, stride: row } } else { View { at: cut(at, kv, j)?, stride: w } };
                        Ok(vec![if nk {
                            product([m, w, KEYS], true, fp8, rows, b, scores.subspan(i as u64 * matrix_bytes(m, KEYS, 2), matrix_bytes(m, KEYS, 2))?, Out::B16, form)?
                        } else {
                            product([m, KEYS, w], false, fp8, rows, b, outs.subspan(i as u64 * matrix_bytes(m, w, 4), matrix_bytes(m, w, 4))?, Out::F32, form)?
                        }])
                    });
                    let kind = if fp8 { "fp8" } else { "bf16" };
                    page(session, &format!("flat {kv}x{w} rows 512 {kind}: {what} of one head, {form}, {} rows", if wide { "flat" } else { "dense" }), page_bytes as f64 / f64::from(kv) / 1e9, &[&part]);
                }
            }
        }
    }
    Ok(())
}

/// Whether every form stores the bits of a head's own product over dense rows.
fn bits(session: &mut DagSession, hbm: g2cf_exec::runtime::dag::ResidentBuffer, [probs, apart, beside, each, joint, queries, scores]: [Span; 7]) -> Result<(), Error> {
    let base = hbm.address();
    let mut seed = 0x9876_5432_10fe_dcba_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let half = scores.bytes() / 2;
    let (own_scores, all_scores) = (scores.subspan(0, half)?, scores.subspan(half, half)?);
    for [kv, width, q] in SHAPES {
        for (t, fp8) in [1u32, 8, 16].into_iter().flat_map(|t| [(t, false), (t, true)]) {
            let (el, m, wide) = (if fp8 { 1usize } else { 2 }, q * t, kv * width);
            // Finite numbers of either sign over six octaves, in the element's own bits.
            let mut numbers = |n: u32| -> Vec<u8> {
                (0..n).flat_map(|_| {
                    let r = next();
                    let b = if fp8 { u16::from((r & 0x87) as u8 | (((r >> 8) % 6 + 4) << 3) as u8) } else { (r & 0x807f) as u16 | (((r >> 16) % 6 + 118) << 7) as u16 };
                    b.to_le_bytes().into_iter().take(el)
                }).collect()
            };
            let (p, v, qs) = (numbers(m * kv * KEYS), numbers(KEYS * wide), numbers(m * kv * width));
            let (row, page) = (width as usize * el, (KEYS * width) as usize * el);
            let mut side = vec![0u8; v.len()];
            for head in 0..kv as usize {
                for key in 0..KEYS as usize {
                    side[(key * kv as usize + head) * row..][..row].copy_from_slice(&v[head * page + key * row..][..row]);
                }
            }
            // the queries of all heads in one matrix, zeros beside a head's own columns
            let mut block = vec![0u8; qs.len() * kv as usize];
            for r in 0..(m * kv) as usize {
                block[r * row * kv as usize + r / m as usize * row..][..row].copy_from_slice(&qs[r * row..][..row]);
            }
            let block_at = queries;
            let own_q = each.subspan(each.bytes() / 2, qs.len() as u64)?;
            for (span, bytes) in [(probs, &p), (apart, &v), (beside, &side), (block_at, &block), (own_q, &qs)] {
                session.upload_range(hbm, span.address() - base, bytes)?;
            }
            let el = el as u64;
            let piece = |s: Span, all: u64, j: u32| cut(s.subspan(0, all)?, kv, j);
            let piece2 = |s: Span, all: u64, u: u32| cut(s.subspan(0, all)?, 2, u);
            let dense = |j: u32| -> Result<View, Error> { Ok(View { at: piece(apart, matrix_bytes(KEYS, wide, el), j)?, stride: width }) };
            let flat = |j: u32| -> Result<View, Error> {
                let off = u64::from(j) * u64::from(width) * el;
                Ok(View { at: beside.subspan(off, matrix_bytes(KEYS, wide, el) - off)?, stride: wide })
            };
            let all_v = View { at: beside.subspan(0, matrix_bytes(KEYS, wide, el))?, stride: wide };
            let values = |b: &dyn Fn(u32) -> Result<View, Error>, to: Span| -> Result<Vec<Operation>, Error> {
                (0..kv).map(|j| product([m, KEYS, width], false, fp8, piece(probs, matrix_bytes(m * kv, KEYS, el), j)?, b(j)?, piece(to, matrix_bytes(m * kv, width, 4), j)?, Out::F32, "plain")).collect()
            };
            let one = |b: &dyn Fn(u32) -> Result<View, Error>, to: Span, out: Out| -> Result<Vec<Operation>, Error> {
                let size = if out == Out::F32 { 4 } else { 2 };
                (0..kv).map(|j| product([m, width, KEYS], true, fp8, piece(own_q, qs.len() as u64, j)?, b(j)?, piece(to, matrix_bytes(m * kv, KEYS, size), j)?, out, "plain")).collect()
            };
            run_once(session, values(&dense, each)?)?;
            run_once(session, one(&dense, own_scores, Out::B16)?)?;
            let own = session.download_range(hbm, each.address() - base, matrix_bytes(m * kv, width, 4))?;
            let own_s = session.download_range(hbm, own_scores.address() - base, matrix_bytes(m * kv, KEYS, 2))?;
            let some = own.iter().chain(&own_s).filter(|&&b| b != 0).count();
            let r4 = width as usize * 4;
            let say = |what: &str, odd: usize| eprintln!("[pages-bench] flat {kv}x{width} rows {t} fp8={fp8}: {what}: {odd} of {} rows differ ({some} bytes set)", m * kv);
            for form in ["plain", "diagonal"] {
                run_once(session, vec![product([m * kv, KEYS, wide], false, fp8, probs, all_v, joint, Out::F32, form)?])?;
                let all = session.download_range(hbm, joint.address() - base, matrix_bytes(m * kv, wide, 4))?;
                say(form, (0..(m * kv) as usize).filter(|&r| own[r * r4..][..r4] != all[r * wide as usize * 4 + r / m as usize * r4..][..r4]).count());
            }
            if wide / 2 >= 512 {
                // each half of the heads by itself: rows of B further apart than the product is wide
                let (rows, w) = (m * kv / 2, wide / 2);
                let ops = (0..2).map(|u| {
                    let off = u64::from(u * w) * el;
                    let b = View { at: all_v.at.subspan(off, all_v.at.bytes() - off)?, stride: wide };
                    product([rows, KEYS, w], false, fp8, piece2(probs, matrix_bytes(m * kv, KEYS, el), u)?, b, piece2(joint, matrix_bytes(m * kv, w, 4), u)?, Out::F32, "diagonal")
                });
                run_once(session, ops.collect::<Result<_, Error>>()?)?;
                let all = session.download_range(hbm, joint.address() - base, matrix_bytes(m * kv, w, 4))?;
                say("two products of half the heads", (0..(m * kv) as usize).filter(|&r| own[r * r4..][..r4] != all[r * w as usize * 4 + r / m as usize % (kv as usize / 2) * r4..][..r4]).count());
            }
            run_once(session, values(&flat, joint)?)?;
            say("values, flat rows", usize::from(session.download_range(hbm, joint.address() - base, own.len() as u64)? != own));
            run_once(session, one(&flat, all_scores, Out::B16)?)?;
            say("scores, flat rows", usize::from(session.download_range(hbm, all_scores.address() - base, own_s.len() as u64)? != own_s));
            for form in ["plain", "diagonal"] {
                run_once(session, vec![product([m * kv, wide, KEYS], true, fp8, block_at, all_v, all_scores, Out::B16, form)?])?;
                say(&format!("scores, one product {form}"), usize::from(session.download_range(hbm, all_scores.address() - base, own_s.len() as u64)? != own_s));
            }
            if fp8 {
                for form in ["plain", "diagonal"] {
                    run_once(session, vec![product_at([m * kv, wide, KEYS], true, Some(3), block_at, all_v, all_scores, Out::B16, form)?])?;
                    say(&format!("scores at bias 3, one product {form}"), raised(&own_s, &session.download_range(hbm, all_scores.address() - base, own_s.len() as u64)?));
                }
            }
            if !fp8 {
                run_once(session, one(&dense, own_scores, Out::F32)?)?;
                let own_s = session.download_range(hbm, own_scores.address() - base, matrix_bytes(m * kv, KEYS, 4))?;
                for form in ["plain", "diagonal"] {
                    run_once(session, vec![product([m * kv, wide, KEYS], true, fp8, block_at, all_v, all_scores, Out::F32, form)?])?;
                    say(&format!("FP32 scores, one product {form}"), usize::from(session.download_range(hbm, all_scores.address() - base, own_s.len() as u64)? != own_s));
                }
            }
        }
    }
    Ok(())
}

/// How many of the BF16 numbers `high` are not 256 times those of `low`.
fn raised(low: &[u8], high: &[u8]) -> usize {
    let of = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    low.chunks_exact(2).zip(high.chunks_exact(2)).filter(|(l, h)| of(h) != if of(l) & 0x7fff == 0 { of(l) } else { of(l) + (8 << 7) }).count()
}

/// The FP8 scores of one head in every row form of a prompt tile, at exponent bias 7 and 3.
fn tall_bits(session: &mut DagSession, hbm: g2cf_exec::runtime::dag::ResidentBuffer, [rows, page, low, high]: [Span; 4]) -> Result<(), Error> {
    let base = hbm.address();
    let mut seed = 0x0123_4567_89ab_cdef_u64;
    let mut numbers = |n: u64| -> Vec<u8> {
        (0..n).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (seed >> 33) as u32;
            (r & 0x87) as u8 | (((r >> 8) % 6 + 4) << 3) as u8
        }).collect()
    };
    for [kv, w, q] in SHAPES {
        let (row, head) = (kv * w, kv - 1);
        session.upload_range(hbm, rows.address() - base, &numbers(matrix_bytes(q * 512, w, 1)))?;
        session.upload_range(hbm, page.address() - base, &numbers(matrix_bytes(KEYS, row, 1)))?;
        let off = u64::from(head * w);
        let b = View { at: page.subspan(off, matrix_bytes(KEYS, row, 1) - off)?, stride: row };
        for t in [64, 128, 256, 512] {
            let m = q * t;
            let bytes = matrix_bytes(m, KEYS, 2);
            run_once(session, vec![product([m, w, KEYS], true, true, rows, b, low, Out::B16, "plain")?])?;
            let own = session.download_range(hbm, low.address() - base, bytes)?;
            for form in ["block512", "loop"].into_iter().filter(|f| *f != "loop" || m >= 1024 && m % 512 == 0) {
                for bias in [7, 3] {
                    run_once(session, vec![product_at([m, w, KEYS], true, Some(bias), rows, b, high, Out::B16, form)?])?;
                    let got = session.download_range(hbm, high.address() - base, bytes)?;
                    let odd = if bias == 3 { raised(&own, &got) } else { own.chunks_exact(2).zip(got.chunks_exact(2)).filter(|(a, b)| a != b).count() };
                    eprintln!("[pages-bench] flat {kv}x{w} rows {t} fp8: scores of one head at bias {bias}, {form}: {odd} of {} differ", bytes / 2);
                }
            }
        }
    }
    Ok(())
}

fn run_once(session: &mut DagSession, ops: Vec<Operation>) -> Result<(), Error> {
    let dag = session.prepare_tiled_windows_reusing(&[], |_| Ok(ops.into_iter().map(|op| Node { op, after: vec![] }).collect()))?;
    let ran = session.run_streamed(&dag);
    session.release(dag)?;
    ran?;
    Ok(())
}

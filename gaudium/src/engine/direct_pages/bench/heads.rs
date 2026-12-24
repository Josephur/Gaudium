//! Attention of a step of few rows over one page of keys (`GAUDIUM_PAGES_BENCH=heads`): a product
//! of its own for every K/V head, against one value product of the rows of all heads over the
//! values of all heads side by side, of whose answer only the blocks on the diagonal are read.
use super::*;

/// K/V heads, their width and the query heads of each.
const SHAPES: [[u32; 3]; 2] = [[8, 128, 4], [4, 256, 6]];
const KEYS: u32 = 4096;
const PAGES: usize = 4;

fn fp(s: Span, stride: u32) -> Fp8Matrix {
    Fp8Matrix::new(s.address(), s.bytes(), stride, 7)
}

/// `A[m, k] x B`, BF16 or FP8 (bias 7) into FP32.
fn product([m, k, n]: [u32; 3], layout: BLayout, fp8: bool, a: Span, b: Span, c: Span) -> Result<Fp32Gemm, Error> {
    let el = if fp8 { 1 } else { 2 };
    let (a, b) = (a.subspan(0, matrix_bytes(m, k, el))?, b.subspan(0, matrix_bytes(k, n, el))?);
    let ldb = if matches!(layout, BLayout::Nk) { k } else { n };
    let c = c.subspan(0, matrix_bytes(m, n, 4))?;
    let c = Fp32Matrix::new(c.address(), c.bytes(), n);
    Ok(if fp8 {
        Fp32Gemm::fp8_143(m, k, n, layout, fp(a, k), fp(b, ldb), c)?
    } else {
        Fp32Gemm::new(m, k, n, layout, bf(a, k), bf(b, ldb), c)?
    })
}

pub(super) fn run(session: &mut DagSession) -> Result<(), Error> {
    let page = matrix_bytes(KEYS, 1024, 2);
    let hbm = session.alloc_hbm_aligned(768 << 20, 4096)?;
    let mut h = Pool { span: hbm.span(), used: 0 };
    let keys: Vec<Span> = (0..PAGES).map(|_| h.take(page)).collect::<Result<_, _>>()?;
    let values: Vec<Span> = (0..PAGES).map(|_| h.take(page)).collect::<Result<_, _>>()?;
    let queries = h.take(matrix_bytes(256, 256, 2))?;
    let probs = h.take(matrix_bytes(256, KEYS, 2))?;
    // (an answer of its own for every page of the longest program, so that nothing waits)
    let answers: Vec<Span> = (0..10).map(|_| h.take(matrix_bytes(256, KEYS, 4))).collect::<Result<_, _>>()?;
    let outs: Vec<Span> = (0..10).map(|_| h.take(matrix_bytes(256, 1024, 4))).collect::<Result<_, _>>()?;

    let cut = |s: Span, n: u32, i: u32| -> Result<Span, Error> {
        let one = s.bytes() / u64::from(n);
        Ok(s.subspan(u64::from(i) * one, one)?)
    };
    for [kv, width, q] in SHAPES {
        for t in [1u32, 8] {
            let m = q * t;
            for fp8 in [false, true] {
                let el = if fp8 { 1 } else { 2 };
                let used = |s: Span, bytes: u64| s.subspan(0, bytes).map_err(Error::from);
                let scores = |i: usize| -> Result<Vec<Operation>, Error> {
                    let (b, a) = (used(keys[i % PAGES], matrix_bytes(KEYS, 1024, el))?, used(queries, matrix_bytes(m * kv, width, el))?);
                    let c = used(answers[i], matrix_bytes(m * kv, KEYS, 4))?;
                    (0..kv).map(|j| product([m, width, KEYS], BLayout::Nk, fp8, cut(a, kv, j)?, cut(b, kv, j)?, cut(c, kv, j)?).map(Operation::Fp32)).collect()
                };
                let each = |i: usize| -> Result<Vec<Operation>, Error> {
                    let (a, b) = (used(probs, matrix_bytes(m * kv, KEYS, el))?, used(values[i % PAGES], matrix_bytes(KEYS, 1024, el))?);
                    let c = used(outs[i], matrix_bytes(m * kv, width, 4))?;
                    (0..kv).map(|j| product([m, KEYS, width], BLayout::Kn, fp8, cut(a, kv, j)?, cut(b, kv, j)?, cut(c, kv, j)?).map(Operation::Fp32)).collect()
                };
                let joint = |i: usize| -> Result<Vec<Operation>, Error> {
                    Ok(vec![Operation::Fp32(product([m * kv, KEYS, 1024], BLayout::Kn, fp8, probs, values[i % PAGES], outs[i])?)])
                };
                type Part<'x> = &'x dyn Fn(usize) -> Result<Vec<Operation>, Error>;
                let cases: [(&str, Vec<Part<'_>>); 5] = [
                    ("scores", vec![&scores]),
                    ("values, a product a head", vec![&each]),
                    ("values, one product", vec![&joint]),
                    ("both, a product a head", vec![&scores, &each]),
                    ("both, one value product", vec![&scores, &joint]),
                ];
                let gb = matrix_bytes(KEYS, 1024, el) as f64 / 1e9;
                for (name, parts) in cases {
                    let build = |_: &DagBinder<'_>, n: usize| -> Result<Vec<Node>, Error> {
                        let mut nodes = vec![];
                        for i in 0..n {
                            for p in &parts {
                                nodes.extend(p(i)?.into_iter().map(|op| Node { op, after: vec![] }));
                            }
                        }
                        Ok(nodes)
                    };
                    let kind = if fp8 { "fp8" } else { "bf16" };
                    let label = format!("heads {kv}x{width} rows {t} {kind}: {name}");
                    match wall(session, &[], 2, &build).and_then(|a| Ok((wall(session, &[], 10, &build)? - a) / 8.0)) {
                        Ok(us) => eprintln!("[pages-bench] {label}: page_us={us:.2} gbs={:.0}", gb * parts.len() as f64 / us * 1e6),
                        Err(e) => eprintln!("[pages-bench] {label}: refused: {e}"),
                    }
                }
            }
        }
    }
    bits(session, hbm, [probs, values[0], values[1], outs[0], outs[1]])
}

/// Whether the diagonal blocks of the one product are the heads' own products, bit for bit.
fn bits(session: &mut DagSession, hbm: g2cf_exec::runtime::dag::ResidentBuffer, [probs, apart, beside, each, joint]: [Span; 5]) -> Result<(), Error> {
    let base = hbm.address();
    let mut seed = 0x9876_5432_10fe_dcba_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    for [kv, width, q] in SHAPES {
        for (t, fp8) in [(1u32, false), (8, false), (1, true), (8, true)] {
            let (el, m) = (if fp8 { 1usize } else { 2 }, q * t);
            // Finite numbers of either sign over six octaves, in the element's own bits.
            let mut number = || {
                let r = next();
                if fp8 {
                    vec![(r & 0x87) as u8 | (((r >> 8) % 6 + 4) << 3) as u8]
                } else {
                    ((r & 0x807f) as u16 | (((r >> 16) % 6 + 118) << 7) as u16).to_le_bytes().to_vec()
                }
            };
            let p: Vec<u8> = (0..m * kv * KEYS).flat_map(|_| number()).collect();
            let v: Vec<u8> = (0..KEYS * 1024).flat_map(|_| number()).collect();
            let (row, page) = (width as usize * el, (KEYS * width) as usize * el);
            let mut side = vec![0u8; v.len()];
            for head in 0..kv as usize {
                for key in 0..KEYS as usize {
                    let to = (key * kv as usize + head) * row;
                    side[to..to + row].copy_from_slice(&v[head * page + key * row..][..row]);
                }
            }
            for (span, bytes) in [(probs, &p), (apart, &v), (beside, &side)] {
                session.upload_range(hbm, span.address() - base, bytes)?;
            }
            let cut = |s: Span, all: u64, j: u32| s.subspan(u64::from(j) * all / u64::from(kv), all / u64::from(kv)).map_err(Error::from);
            let el = el as u64;
            let mut ops = (0..kv)
                .map(|j| product([m, KEYS, width], BLayout::Kn, fp8, cut(probs, matrix_bytes(m * kv, KEYS, el), j)?, cut(apart, matrix_bytes(KEYS, 1024, el), j)?, cut(each, matrix_bytes(m * kv, width, 4), j)?))
                .collect::<Result<Vec<_>, Error>>()?;
            ops.push(product([m * kv, KEYS, 1024], BLayout::Kn, fp8, probs, beside, joint)?);
            let dag = session.prepare_tiled_windows_reusing(&[], |_| Ok(ops.into_iter().map(|g| Node { op: Operation::Fp32(g), after: vec![] }).collect()))?;
            let ran = session.run_streamed(&dag);
            session.release(dag)?;
            ran?;
            let own = session.download_range(hbm, each.address() - base, matrix_bytes(m * kv, width, 4))?;
            let all = session.download_range(hbm, joint.address() - base, matrix_bytes(m * kv, 1024, 4))?;
            let row = width as usize * 4;
            let odd = (0..(m * kv) as usize)
                .filter(|&r| own[r * row..][..row] != all[r * 4096 + r / m as usize * row..][..row])
                .count();
            let some = own.iter().filter(|&&b| b != 0).count();
            eprintln!("[pages-bench] heads {kv}x{width} rows {t} fp8={fp8}: {odd} of {} rows differ ({some} bytes set)", m * kv);
        }
    }
    Ok(())
}

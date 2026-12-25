//! On the card: the router's scores and the experts picked from them, in every width a step, a lane
//! or a prompt tile has.
use super::*;
use crate::engine::{
    direct_dense::router_scores,
    direct_graph::Take,
    direct_load::upload,
    direct_vit::card_tests::{path, time, with_room},
};
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use g2cf_mme_desc::{Bf16Matrix, BLayout, Fp32Gemm, Fp32Matrix};
use std::collections::BTreeMap;

const HIDDEN: u32 = 2048;
const BANK: u32 = 256;
const ROWS: u32 = 2048;
/// Rows that also run in blocks of fewer than 16.
const NARROW: u32 = 512;

/// Numbers of either sign and of exponents 2^-9 to 2^3, so that a sum taken in another order, or
/// beside other rows, ends in other bits.
struct Draw(u64);

impl Draw {
    fn word(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn bf16(&mut self, count: u32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let w = self.word();
                (((w & 1) << 15 | (118 + (w >> 1) % 13) << 7 | (w >> 8) & 0x7f) as u16).to_le_bytes()
            })
            .collect()
    }
}

fn words(session: &mut DagSession, buffer: g2cf_exec::runtime::dag::ResidentBuffer, s: Span) -> Vec<u32> {
    let raw = session.download_range(buffer, s.address() - buffer.address(), s.bytes()).unwrap();
    raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

/// Runs `ops`, which write nothing twice, a part at a time.
fn run(session: &mut DagSession, ops: &[Operation]) {
    for part in ops.chunks(96) {
        let nodes = |b: &g2cf_exec::runtime::dag::DagBinder<'_>| b.with_tiled_dependencies(part.iter().map(|op| Node { op: op.clone(), after: vec![] }).collect());
        let dag = session.prepare_tiled_windows(nodes).unwrap();
        session.run(&dag).unwrap();
        session.release(dag).unwrap();
    }
}

fn one_row(w: Span, x: Span, out: Span, columns: u32) -> [Bf16Matrix; 3] {
    [Bf16Matrix::new(x.address(), x.bytes(), HIDDEN), Bf16Matrix::new(w.address(), w.bytes(), columns), Bf16Matrix::new(out.address(), out.bytes(), columns)]
}

/// The eight best experts of a row by its whole scores, the lowest number first among equals, in the
/// order the kernel writes them: by their numbers.
fn best(scores: &[u32]) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..BANK).collect();
    let score = |i: u32| f32::from_bits(scores[i as usize]);
    ids.sort_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(&b)));
    ids.truncate(8);
    ids.sort_unstable();
    ids
}

/// The product and the picks of a row have the same bits whatever block the row is in, and the picks
/// are those of a sort on the host. Also prints what the shared expert's gate costs behind the router
/// and beside it. Needs the card, `GAUDIUM_KERNELS`, `GAUDIUM_H6` and `GAUDIUM_MODEL` (a model with
/// experts, for the firmware's choice and the dashboard's record alone).
#[test]
#[ignore = "needs the card"]
fn card_router_scores_and_picks_are_the_same_in_every_block() {
    let dir = path("GAUDIUM_KERNELS");
    with_room(&path("GAUDIUM_MODEL"), 1 << 30, true, |session, live| {
        live.set_phase("prefill", "comparing the router's scores in blocks of every width");
        let buffer = session.alloc_hbm_aligned((1 << 30) - (1 << 20), 4096).unwrap();
        let mut all = Take { from: buffer.span(), used: 0 };
        let mut draw = Draw(7);
        let put = |session: &mut DagSession, s: Span, v: &[u8]| {
            assert_eq!(v.len() as u64, s.bytes());
            upload(session, buffer, s.address() - buffer.address(), v).unwrap();
        };
        let w = all.take(HIDDEN, BANK, 2).unwrap();
        let x = all.take(HIDDEN, ROWS, 2).unwrap();
        put(session, w, &draw.bf16(HIDDEN * BANK));
        put(session, x, &draw.bf16(HIDDEN * ROWS));
        let rows_of = |s: Span, first: u32, rows: u32, row: u64| s.subspan(u64::from(first) * row, u64::from(rows) * row).unwrap();
        let mut wrong = Vec::new();

        // the product
        let mut seen: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        let mut check = |wrong: &mut Vec<String>, what: &str, first: u32, got: &[u32]| {
            let mut off = 0;
            for (i, row) in got.chunks_exact(BANK as usize).enumerate() {
                assert!(row.iter().all(|&v| f32::from_bits(v).is_finite()) && row.iter().any(|&v| v != 0), "{what}: row {i}");
                let want = seen.entry(first + i as u32).or_insert_with(|| row.to_vec());
                off += want.iter().zip(row).filter(|(a, b)| a != b).count();
            }
            eprintln!("{} {what}: {} scores, {off} differ", if off == 0 { "SAME BITS" } else { "DIFFERENT" }, got.len());
            if off > 0 {
                wrong.push(format!("{what}: {off} scores differ"));
            }
        };
        let out = all.take(BANK, ROWS, 4).unwrap();
        // (the form of a step of one row, whose weights may lie in SRAM)
        let own = (0..NARROW).map(|i| {
            let [a, b, _] = one_row(w, rows_of(x, i, 1, 4096), out, BANK);
            let c = rows_of(out, i, 1, 1024);
            Operation::Fp32(Fp32Gemm::new(1, HIDDEN, BANK, BLayout::Kn, a, b, Fp32Matrix::new(c.address(), c.bytes(), BANK)).unwrap())
        });
        run(session, &own.collect::<Vec<_>>());
        let got = words(session, buffer, rows_of(out, 0, NARROW, 1024));
        check(&mut wrong, "one row of a one-row step", 0, &got);
        let mut scores = Vec::new();
        for width in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            // (from row 3 on, a row lies elsewhere in its block and beside others)
            for start in [0, 3] {
                let end = if width < 16 { NARROW } else { ROWS };
                let blocks = (end - start) / width;
                if blocks == 0 {
                    continue;
                }
                put(session, out, &vec![0xff; out.bytes() as usize]);
                let ops: Vec<_> = (0..blocks)
                    .flat_map(|i| {
                        let first = start + i * width;
                        router_scores(width, HIDDEN, BANK, [rows_of(x, first, width, 4096), w, rows_of(out, first, width, 1024)]).unwrap()
                    })
                    .collect();
                run(session, &ops);
                let got = words(session, buffer, rows_of(out, start, blocks * width, 1024));
                check(&mut wrong, &format!("blocks of {width} from row {start}"), start, &got);
                if width == ROWS {
                    scores = got;
                }
            }
        }

        // the picks, over those scores: every fourth row as it is, the others with the eighth and ninth
        // equal, with one value in all places, and with negative scores alone
        for (i, row) in scores.chunks_exact_mut(BANK as usize).enumerate() {
            match i % 4 {
                1 => {
                    let mut order: Vec<usize> = (0..BANK as usize).collect();
                    order.sort_by(|&a, &b| f32::from_bits(row[b]).partial_cmp(&f32::from_bits(row[a])).unwrap());
                    row[order[8]] = row[order[7]];
                }
                2 => row.fill(row[0]),
                3 => row.iter_mut().for_each(|v| *v |= 1 << 31),
                _ => {}
            }
        }
        put(session, out, &scores.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        // (a launch takes buffers that begin on a cache line, as the engine's do, so blocks of small rows
        // lie a line apart; `held` is how many rows a buffer needs for that)
        let line = |width: u32, row: u64| (u64::from(width) * row).next_multiple_of(128);
        let held = |row: u32| ROWS.max((NARROW * 128).div_ceil(row));
        let shared = all.take(1, held(2), 2).unwrap();
        let gate = draw.bf16(ROWS);
        // (numbers of a row and the bytes of one: the experts, their weights and the other forms of them)
        let forms = [(8, 4), (8, 4), (BANK, 2), (192 * 2, 4), (8, 2)];
        let results = forms.map(|(n, el)| all.take(n, held(n * el as u32), el).unwrap());
        let mut first: Option<Vec<Vec<u32>>> = None;
        let mut widths = Vec::new();
        for width in [1u32, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
            // (a step has up to 64 rows, wider blocks are the tiles of a prompt)
            let p = if width <= 64 { contract("gaudium_moe_route", width.into(), 4096, false) } else { super::super::wide_prompt::contract("gaudium_moe_route", width.into(), 4096) };
            let Some(p) = p else { continue };
            widths.push(width);
            let bytes = std::fs::read(dir.join(p.file)).unwrap();
            let text = p.authenticate(&bytes, None).unwrap();
            let staged = session.stage_kernel(&text).unwrap();
            for r in results {
                put(session, r, &vec![0; r.bytes() as usize]);
            }
            let mut laid = vec![0; shared.bytes() as usize];
            let rows = if width < 16 { NARROW } else { ROWS };
            for (to, from) in laid.chunks_mut(line(width, 2) as usize).zip(gate[..rows as usize * 2].chunks_exact(width as usize * 2)) {
                to[..from.len()].copy_from_slice(from);
            }
            put(session, shared, &laid);
            for part in (0..rows / width).collect::<Vec<_>>().chunks(64) {
                let dag = session
                    .prepare_tiled_windows(|b| {
                        let nodes = part.iter().map(|&i| {
                            let cut = |s: Span, dims: &[u32], row: u64| Tensor::dense(s.subspan(u64::from(i) * line(width, row), u64::from(width) * row).unwrap(), dims);
                            let mut args = vec![cut(out, &[BANK, width], 1024)?, cut(shared, &[1, width], 2)?];
                            for ((n, el), r) in forms.into_iter().zip(results) {
                                let row = u64::from(n) * el;
                                args.push(if n == 384 { cut(r, &[192, 2, width], row)? } else { cut(r, &[n, width], row)? });
                            }
                            Ok(Node { op: Operation::Tpc(b.tpc_launch(staged, &text, &args, p.scalars, p.space, Cache::Prefetch)?), after: vec![] })
                        });
                        nodes.collect()
                    })
                    .unwrap();
                session.run(&dag).unwrap();
                session.release(dag).unwrap();
            }
            let got: Vec<Vec<u32>> = forms.iter().zip(results).map(|(&(n, el), r)| {
                let row = u64::from(n) * el;
                let raw = words(session, buffer, r.subspan(0, u64::from(rows / width) * line(width, row)).unwrap());
                raw.chunks_exact(line(width, row) as usize / 4).flat_map(|b| &b[..(u64::from(width) * row) as usize / 4]).copied().collect()
            }).collect();
            let lost = got[0].chunks_exact(8).zip(scores.chunks_exact(BANK as usize)).filter(|(ids, row)| **ids != best(row)[..]).count();
            let want = first.get_or_insert_with(|| got.clone());
            // (a narrow block ran fewer rows)
            let off: Vec<usize> = got.iter().zip(want.iter()).map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a != b).count()).collect();
            let what = format!("picks in blocks of {width}: {rows} rows, {lost} not those of a sort, words of the five results that differ {off:?}");
            eprintln!("{} {what}", if lost + off.iter().sum::<usize>() == 0 { "SAME BITS" } else { "DIFFERENT" });
            if lost + off.iter().sum::<usize>() > 0 {
                wrong.push(what);
            }
            if want[0].len() < got[0].len() {
                first = Some(got);
            }
        }
        assert!(widths.len() >= 8, "{widths:?}");

        // what the gate costs: forty layers, as a one-row step has them
        let gates: Vec<[Span; 5]> = (0..40).map(|_| [(HIDDEN, BANK, 2), (HIDDEN, 1, 2), (BANK, 1, 2), (BANK, 1, 4), (1, 1, 2)].map(|(n, rows, el)| all.take(n, rows, el).unwrap())).collect();
        for g in &gates {
            put(session, g[0], &draw.bf16(HIDDEN * BANK));
            put(session, g[1], &draw.bf16(HIDDEN));
        }
        let mut program = |session: &mut DagSession, rounded: Option<bool>, gate: bool| -> PreparedDag {
            let (mut nodes, mut pairs) = (vec![], vec![]);
            for [w, s, b, f, o] in &gates {
                let line = rows_of(x, 0, 1, 4096);
                let small = {
                    let [a, b, c] = one_row(*s, line, *o, 1);
                    Gemm::bf16(1, HIDDEN, 1, a, b, c).unwrap()
                };
                let mut push = |op| nodes.push(Node { op, after: vec![] });
                match rounded {
                    Some(beside) => {
                        let [a, b, c] = one_row(*w, line, *b, BANK);
                        push(Operation::Gemm(Gemm::bf16(1, HIDDEN, BANK, a, b, c).unwrap()));
                        if gate && beside {
                            pairs.push(ParallelGemm { node: nodes.len() - 1, second: small });
                        } else if gate {
                            push(Operation::Gemm(small));
                        }
                    }
                    None => {
                        let [a, b, _] = one_row(*w, line, *f, BANK);
                        let c = Fp32Matrix::new(f.address(), f.bytes(), BANK);
                        push(Operation::Fp32(Fp32Gemm::new(1, HIDDEN, BANK, BLayout::Kn, a, b, c).unwrap()));
                        if gate {
                            push(Operation::Gemm(small));
                        }
                    }
                }
            }
            session.prepare_parallel_gemms(|b| Ok((b.with_parallel_dependencies(nodes, &pairs)?, pairs))).unwrap()
        };
        for (what, rounded, gate) in [
            ("40 routers in BF16, their gates beside them (before)", Some(true), true),
            ("40 routers in BF16 alone", Some(true), false),
            ("40 routers in BF16, their gates behind them", Some(false), true),
            ("40 routers in f32 alone", None, false),
            ("40 routers in f32, their gates behind them (now)", None, true),
        ] {
            let dag = program(session, rounded, gate);
            time(session, what, true, &|i| vec![&dag; i]);
            session.release(dag).unwrap();
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}

//! What the card tests of the encoders share: a session, and the comparison with host rows.
use super::*;
use crate::engine::direct_owner;
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use g2cf_exec::{
    packets::dag::Node,
    runtime::dag::{DagConfig, DagSession, MAX_COMPACT_SHARED_BYTES},
    tpc::{Coefficients, H6_VERSION},
};
use g2cf_mme_desc::Gemm;
use std::path::{Path, PathBuf};

/// A path from the environment.
pub(crate) fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Run `check` in a session with room for the towers, on the matrix-engine firmware the model needs:
/// one with experts has its own. Needs the card and `GAUDIUM_H6`.
pub(crate) fn on_card(model: &Path, towers: &[super::Tower], check: impl FnOnce(&mut DagSession, &LiveReporter)) {
    let bytes = towers.iter().map(|t| DirectVit::hbm_bytes(t).unwrap()).sum();
    with_room(model, bytes, crate::engine::model_spec(model).is_ok_and(|m| m.is_moe()), check);
}

/// Run `check` in a session of `bytes` of HBM, on the routed matrix-engine firmware or the stock one.
pub(crate) fn with_room(model: &Path, bytes: u64, routed: bool, check: impl FnOnce(&mut DagSession, &LiveReporter)) {
    let _grant = direct_owner::acquire(None).unwrap();
    let live = LiveReporter::for_active_device(model);
    live.set_phase("loading", "encoder test");
    let h6 = std::fs::read(path("GAUDIUM_H6")).unwrap();
    let mut session = if routed {
        let config = DagConfig { hbm_bytes: bytes, shared_bytes: MAX_COMPACT_SHARED_BYTES };
        let config = config.validate_compact().unwrap();
        let reports = g2cf_exec::runtime::dag_report_preflight().is_ok();
        eprintln!("routed firmware, completion reports {reports}");
        if reports { DagSession::open_compact_mme_reports(config) } else { DagSession::open_compact_mme(config) }.unwrap()
    } else {
        DagSession::open_stock_sram(direct_owner::stock_config(bytes).unwrap()).unwrap()
    };
    session.install_h6(&Coefficients::verify(H6_VERSION, &h6).unwrap()).unwrap();
    check(&mut session, &live);
    session.close().unwrap();
}

/// The mean and the lowest cosine between the BF16 rows of `got` and `want`.
pub(crate) fn cosines(got: &[u16], want: &[u16], width: usize) -> [f64; 2] {
    assert_eq!(got.len(), want.len());
    let mut all = Vec::new();
    for (a, b) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let mut s = [0f64; 3];
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f64::from(bf16_to_f32(a)), f64::from(bf16_to_f32(b)));
            s = [s[0] + a * b, s[1] + a * a, s[2] + b * b];
        }
        all.push(s[0] / (s[1] * s[2]).sqrt());
    }
    assert!(!all.is_empty() && all.iter().all(|c| c.is_finite()));
    [all.iter().sum::<f64>() / all.len() as f64, all.iter().copied().fold(1.0, f64::min)]
}

/// Prints the time one more copy of a program sequence takes: `run(i)` gives `i` copies.
pub(crate) fn time<'p>(session: &mut DagSession, name: &str, streamed: bool, run: &dyn Fn(usize) -> Vec<&'p PreparedDag>) {
    let us = [8, 40].map(|copies| {
        let dags = run(copies);
        let one = |_| {
            let t0 = std::time::Instant::now();
            if streamed {
                session.run_sequence_streamed(&dags).unwrap();
            } else {
                session.run_sequence(&dags).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e6
        };
        (0..3).map(one).fold(f64::MAX, f64::min)
    });
    eprintln!("TIME {name}: {:.0} us", (us[1] - us[0]) / 32.0);
}

/// Where the time of a layer goes: its parts on their own. Needs `GAUDIUM_VIT_MODEL` (for the
/// dashboard's record alone), `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card. A part runs 8 and 40
/// times; the difference is free of the launch.
#[test]
#[ignore = "needs the card"]
fn card_times_of_the_parts_of_a_layer() {
    let (model, dir) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_KERNELS"));
    // (a layer reads the keys of its patches' images alone, so small images leave it less to do)
    let runs = [(1024, 760usize), (4096, 4096), (4096, 760)].map(|(slots, image)| super::tests::towers().map(|t| (Tower { slots, ..t }, image)));
    for (t, image) in runs.into_iter().flatten() {
        eprintln!("{:?}, {} layers, images of {image} patches", t.form, t.layers());
        on_card(&model, std::slice::from_ref(&t), |session, live| {
            live.set_phase("prefill", "timing the vision encoder");
            let vit = DirectVit::open(session, &dir, t.clone()).unwrap();
            let l = vit.layout();
            let mut all = Ranges::new(t.slots);
            for place in places(&vec![image; t.slots as usize / image.next_multiple_of(IMAGE_STEP)]) {
                all.skip_to(place.start);
                all.push(place.len());
            }
            let all = all.bytes(t.slots).unwrap();
            // (the copy in front of a layer writes its ranges from one of the other two)
            for to in [l.ranges, l.whole, l.windows] {
                vit.put(session, to, &all).unwrap();
            }
            let texts = TableTexts::load(kernels::table(&t), &dir).unwrap();
            let k = texts.stage(session).unwrap();
            let n = t.slots;
            // `f(slot, rows of the block, first row, head)` for every score block of the layer
            let blocks = |f: &mut dyn FnMut(usize, u32, u32, u32) -> Result<()>| -> Result<()> {
                let mut unit = 0;
                for h in 0..t.heads {
                    for at in (0..n).step_by(t.score_rows() as usize) {
                        f(unit % SCORE_SLOTS, t.score_rows().min(n - at), at, h)?;
                        unit += 1;
                    }
                }
                Ok(())
            };
            type Part<'x> = Box<dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()> + 'x>;
            let parts: Vec<(&str, Part<'_>)> = vec![
                ("projections in front", Box::new(|b, g| project_rows(b, g, &t, l))),
                ("attention", Box::new(|b, g| attention(b, g, &t, l))),
                ("everything behind", Box::new(|b, g| finish_rows(b, g, &t, l))),
                ("softmax", Box::new(|b, g| {
                    blocks(&mut |slot, rows, at, _| {
                        let (s, w, r) = (rows_of(l.scores[slot], n, 4, 0, rows)?, rows_of(l.weights[slot], n, 2, 0, rows)?, rows_of(l.ranges, 2, 4, at, rows)?);
                        g.push(b.launch(SOFTMAX, &[(s, &[n, rows]), (r, &[2, rows]), (w, &[n, rows])], &[], rows_space(rows))?, &[s, r], &[w]);
                        Ok(())
                    })
                })),
                ("weights x values", Box::new(|_, g| {
                    blocks(&mut |slot, rows, at, h| {
                        let (w, v, o) = (rows_of(l.weights[slot], n, 2, 0, rows)?, rows_of(l.heads[2], LANES, 2, h * n, n)?, rows_of(l.mixed, LANES, 4, h * n + at, rows)?);
                        tower_tiles(&t, l).weigh(g, rows, w, v, o)?;
                        Ok(())
                    })
                })),
            ];
            let layer = |i: usize| std::iter::once(&vit.fetch[0]).chain(&vit.sizes[vit.sizes.len() - 1].layer).cycle().take(i * 4).collect::<Vec<_>>();
            time(session, &format!("{} slots, weights' copy and layer, a wait at every window", t.slots), false, &layer);
            time(session, &format!("{} slots, weights' copy and layer", t.slots), true, &layer);
            for (name, part) in &parts {
                match prepare(session, &k, &[l.slots(), vec![l.stream]].concat(), part) {
                    Ok(dag) => {
                        time(session, &format!("{} slots, {name}", t.slots), true, &|i| vec![&dag; i]);
                        session.release(dag).unwrap();
                    }
                    Err(e) => eprintln!("TIME {} slots, {name}: refused: {e}", t.slots),
                }
            }
            drop(parts);
            vit.release(session).unwrap();
        });
    }
}

/// Dense products of BF16 operands with an f32 result on the panel walk: against sums of the host,
/// the tiles of the same product, and the BF16 panel, on both kinds of matrix-engine firmware. Needs
/// `GAUDIUM_VIT_MODEL` (which names the firmware), `GAUDIUM_H6` and the card.
#[test]
#[ignore = "needs the card"]
fn card_f32_panels() {
    let model = path("GAUDIUM_VIT_MODEL");
    let mut x = 1u64;
    let mut noise = move || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((x >> 40) as f32 / 16777216.0 - 0.5) * (1u32 << ((x >> 33) % 4)) as f32;
        crate::fp8::f32_to_bf16_rne(v)
    };
    let routed = crate::engine::model_spec(&model).is_ok_and(|m| m.is_moe());
    {
        with_room(&model, 2 << 30, routed, |session, live| {
            live.set_phase("prefill", "timing matrix products");
            let buffer = session.alloc_hbm_aligned(1 << 30, 4096).unwrap();
            for [m, k, n] in [[256, 1152, 2048], [1024, 1152, 2048], [1024, 2304, 2048], [1024, 2304, 4352], [1024, 8704, 1152], [1024, 4096, 1152], [1024, 128, 8192], [1024, 256, 8192], [1024, 256, 4096], [512, 1152, 640]] {
                let mut p = crate::engine::direct_graph::Take { from: buffer.span(), used: 0 };
                let (a, b) = (p.take(k, m, 2).unwrap(), p.take(k, n, 2).unwrap());
                let (wide, tiles, narrow) = (p.take(n, m, 4).unwrap(), p.take(n, m, 4).unwrap(), p.take(n, m, 2).unwrap());
                let [va, vb] = [m, n].map(|r| (0..r * k).map(|_| noise()).collect::<Vec<u16>>());
                let at = |s: Span| s.address() - buffer.address();
                for (to, v) in [(a, &va), (b, &vb)] {
                    let bytes: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                    direct_load::upload(session, buffer, at(to), &bytes).unwrap();
                }
                let f32s = |s: Span| Fp32Matrix::new(s.address(), s.bytes(), n);
                let height = if m.is_multiple_of(512) { 512 } else { 256 };
                let panel = Fp32Gemm::bf16_panel_nk(m, k, n, bf(a, k), bf(b, k), f32s(wide)).unwrap();
                let panel = panel.with_panel_walk(height, n.next_multiple_of(512), false).unwrap();
                let rounded = Gemm::bf16_panel_nk(m, k, n, bf(a, k), bf(b, k), bf(narrow, n)).unwrap();
                let rounded = rounded.with_panel_walk(height, n.next_multiple_of(512), false).unwrap();
                let mut ops = vec![("f32 panel", Operation::Fp32(panel), wide), ("bf16 panel", Operation::Gemm(rounded), narrow)];
                if k <= 8192 {
                    ops.push(("f32 tiles", Operation::Fp32(Fp32Gemm::new(m, k, n, BLayout::Nk, bf(a, k), bf(b, k), f32s(tiles)).unwrap()), tiles));
                }
                let mut got = Vec::new();
                for (name, op, out) in ops {
                    let dag = match session.prepare(|_| Ok(vec![Node { op, after: vec![] }])) {
                        Ok(dag) => dag,
                        Err(e) => {
                            eprintln!("routed {routed} {m} x {k} x {n} {name}: refused: {e}");
                            continue;
                        }
                    };
                    time(session, &format!("routed {routed} {m} x {k} x {n} {name}"), false, &|i| vec![&dag; i]);
                    got.push(session.download_range(buffer, at(out), out.bytes()).unwrap());
                    session.release(dag).unwrap();
                }
                let f32s = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|&v| f32::from_le_bytes(v)).collect::<Vec<f32>>();
                let wide = f32s(&got[0]);
                let halves = got[1].as_chunks::<2>().0.iter().map(|&v| u16::from_le_bytes(v));
                let other = wide.iter().zip(halves).filter(|&(&w, h)| crate::fp8::f32_to_bf16_rne(w) != h).count();
                let moved = got.get(2).map(|t| f32s(t).iter().zip(&wide).filter(|(a, b)| a.to_bits() != b.to_bits()).count());
                let mut worst = 0f64;
                for i in [0, 1, m / 2 + 3, m - 1] {
                    for j in (0..n).step_by(37).chain([n - 1]) {
                        let (row, column) = (&va[(i * k) as usize..][..k as usize], &vb[(j * k) as usize..][..k as usize]);
                        let terms = row.iter().zip(column).map(|(&a, &b)| f64::from(bf16_to_f32(a)) * f64::from(bf16_to_f32(b)));
                        let (sum, size) = terms.fold((0f64, 0f64), |s, t| (s.0 + t, s.1 + t.abs()));
                        worst = worst.max((f64::from(wide[(i * n + j) as usize]) - sum).abs() / size);
                    }
                }
                eprintln!("CHECK routed {routed} {m} x {k} x {n}: worst error {worst:.2e} of the sum of sizes, {other} differ from the BF16 panel once rounded, {moved:?} from the tiles, of {}", wide.len());
                assert!(worst < 1e-6);
            }
        });
    }
}

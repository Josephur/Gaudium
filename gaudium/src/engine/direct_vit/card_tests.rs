//! What the card tests of the encoders share: a session, and the comparison with host rows.
use super::*;
use crate::engine::direct_owner;
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use g2cf_exec::{
    runtime::dag::DagSession,
    tpc::{Coefficients, H6_VERSION},
};
use std::path::{Path, PathBuf};

/// A path from the environment.
pub(crate) fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Run `check` in a session with room for the towers. Needs the card and `GAUDIUM_H6`.
pub(crate) fn on_card(model: &Path, towers: &[super::Tower], check: impl FnOnce(&mut DagSession, &LiveReporter)) {
    let bytes = towers.iter().map(|t| DirectVit::hbm_bytes(t).unwrap()).sum();
    let _grant = direct_owner::acquire(None).unwrap();
    let live = LiveReporter::for_active_device(model);
    live.set_phase("loading", "vision encoder test");
    let h6 = std::fs::read(path("GAUDIUM_H6")).unwrap();
    let mut session = DagSession::open_stock_sram(direct_owner::stock_config(bytes).unwrap()).unwrap();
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
fn time<'p>(session: &mut DagSession, name: &str, streamed: bool, run: &dyn Fn(usize) -> Vec<&'p PreparedDag>) {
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

/// Where the time of a layer goes: its parts on their own, for a tower on tiles and one on row loops.
/// Needs `GAUDIUM_VIT_MODEL` (for the dashboard's record alone), `GAUDIUM_KERNELS`, `GAUDIUM_H6` and
/// the card. A part runs 8 and 40 times; the difference is free of the launch.
#[test]
#[ignore = "needs the card"]
fn card_times_of_the_parts_of_a_layer() {
    let (model, dir) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_KERNELS"));
    let tiles = super::tests::sandwich();
    let loops = Tower { loops: true, slots: Tower::loop_slots(2520), ..tiles.clone() };
    for t in [tiles, loops] {
        on_card(&model, std::slice::from_ref(&t), |session, live| {
            live.set_phase("prefill", "timing the vision encoder");
            let vit = DirectVit::open(session, &dir, t.clone()).unwrap();
            let l = &vit.layout;
            let mut all = Ranges::new(t.slots);
            all.push(2304);
            vit.put(session, l.ranges, &all.bytes(t.slots).unwrap()).unwrap();
            let texts = TableTexts::load(kernels::table(t.form), &dir).unwrap();
            let k = texts.stage(session).unwrap();
            let n = t.slots;
            let of = |s: Span, h: u32| rows_of(s, LANES, 2, h * n, n);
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
                ("layer", Box::new(|b, g| whole_layer(b, g, &t, l))),
                ("projections in front", Box::new(|b, g| project_rows(b, g, &t, l))),
                ("attention", Box::new(|b, g| {
                    let mut unit = 0;
                    (0..t.heads).try_for_each(|h| attend(b, g, &t, l, [of(l.heads[0], h)?, of(l.heads[1], h)?, of(l.heads[2], h)?, of(l.mixed, h)?], &mut unit))
                })),
                ("everything behind", Box::new(|b, g| finish_rows(b, g, &t, l))),
                ("softmax", Box::new(|b, g| {
                    blocks(&mut |slot, rows, at, _| {
                        let (s, w, r) = (rows_of(l.scores[slot], n, 4, 0, rows)?, rows_of(l.weights[slot], n, 2, 0, rows)?, rows_of(l.ranges, 2, 4, at, rows)?);
                        g.push(b.launch(softmax(&t), &[(s, &[n, rows]), (r, &[2, rows]), (w, &[n, rows])], &[], rows_space(rows))?, &[s, r], &[w]);
                        Ok(())
                    })
                })),
                ("weights x values", Box::new(|_, g| {
                    blocks(&mut |slot, rows, at, h| {
                        let (w, v, o) = (rows_of(l.weights[slot], n, 2, 0, rows)?, of(l.heads[2], h)?, rows_of(of(l.mixed, h)?, LANES, 2, at, rows)?);
                        weigh(g, [rows, n], w, v, o)?;
                        Ok(())
                    })
                })),
                ("weights x values, split loop into f32", Box::new(|_, g| {
                    blocks(&mut |slot, rows, _, h| {
                        let (w, v, o) = (rows_of(l.weights[slot], n, 2, 0, rows)?, of(l.heads[2], h)?, rows_of(l.scores[slot], LANES, 4, 0, rows)?);
                        let p = Fp32Gemm::new(rows, n, LANES, BLayout::Kn, bf(w, n), bf(v, LANES), Fp32Matrix::new(o.address(), o.bytes(), LANES))?;
                        g.push(Operation::Fp32(p.with_split_loop(false).ok_or("no split loop")?), &[w, v], &[o]);
                        Ok(())
                    })
                })),
            ];
            let layer = |i: usize| std::iter::once(&vit.fetch[0]).chain(vit.layer[0].run.iter()).cycle().take(i * 2).collect::<Vec<_>>();
            time(session, &format!("{} slots, weights' copy and layer, a wait at every window", t.slots), false, &layer);
            time(session, &format!("{} slots, weights' copy and layer", t.slots), true, &layer);
            for (name, part) in &parts {
                match prepare(session, &k, Mode::Windows, &l.slots(), part) {
                    Ok(mut dag) => {
                        let dag = dag.pop().unwrap();
                        time(session, &format!("{} slots, {name}", t.slots), true, &|i| vec![&dag; i]);
                        session.release(dag).unwrap();
                    }
                    Err(e) => eprintln!("TIME {} slots, {name}: refused: {e}", t.slots),
                }
            }
            drop(parts);
            vit.release(session);
        });
    }
}

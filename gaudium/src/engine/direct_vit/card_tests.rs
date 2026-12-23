//! What the card tests of the encoders share: a session, and the comparison with host rows.
use super::*;
use crate::engine::direct_owner;
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use g2cf_exec::{
    runtime::dag::{DagConfig, DagSession, MAX_COMPACT_SHARED_BYTES},
    tpc::{Coefficients, H6_VERSION},
};
use std::path::{Path, PathBuf};

/// A path from the environment.
pub(crate) fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Run `check` in a session with room for the towers, on the matrix-engine firmware they were
/// planned for. Needs the card and `GAUDIUM_H6`.
pub(crate) fn on_card(model: &Path, towers: &[super::Tower], check: impl FnOnce(&mut DagSession, &LiveReporter)) {
    let bytes = towers.iter().map(|t| DirectVit::hbm_bytes(t).unwrap()).sum();
    let _grant = direct_owner::acquire(None).unwrap();
    let live = LiveReporter::for_active_device(model);
    live.set_phase("loading", "vision encoder test");
    let h6 = std::fs::read(path("GAUDIUM_H6")).unwrap();
    let mut session = if towers.iter().any(|t| t.routed) {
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

/// `t` with its products cut into tiles, over slots for images of up to `patches`: the form every
/// tower had before the row loops.
pub(crate) fn tiled(t: &super::Tower, patches: u64) -> super::Tower {
    Tower { loops: false, slots: Tower::slots_for(patches), ..t.clone() }
}

/// One image: its rows in front of the first layer, and the merge behind the last.
pub(crate) struct Case<'a> {
    pub(crate) name: String,
    pub(crate) patches: Box<dyn Fn() -> Patches + 'a>,
    pub(crate) merge: Box<dyn Fn(&[u16]) -> Vec<u16> + 'a>,
}

impl Case<'_> {
    /// The adapter's rows, and the milliseconds of every part of the way there.
    fn encode(&self, session: &mut DagSession, vit: &DirectVit) -> (Vec<u16>, [f64; 6]) {
        let mut ms = [0.0; 6];
        let mut at = std::time::Instant::now();
        let mut lap = |i: usize| {
            ms[i] = at.elapsed().as_secs_f64() * 1e3;
            at = std::time::Instant::now();
        };
        let held = [(self.patches)()];
        lap(0);
        let counts = vit.enter(session, &held).unwrap();
        lap(1);
        vit.layers(session, counts[0]).unwrap();
        lap(2);
        let rows = vit.leave(session, &counts).unwrap();
        lap(3);
        let mut out = (self.merge)(&rows[0]);
        lap(4);
        if !vit.tower.adapter.is_empty() {
            out = vit.adapt(session, &out).unwrap();
        }
        lap(5);
        (out, ms)
    }
}

/// Encodes every image with both encoders, alone and all in as few runs as they need, prints where
/// the time goes and returns the names of the images whose rows differ in a bit.
pub(crate) fn differing(session: &mut DagSession, live: &LiveReporter, vits: [(&str, &DirectVit); 2], cases: &[Case<'_>]) -> Vec<String> {
    live.set_phase("prefill", "encoding images");
    let mut bad = Vec::new();
    let mut alone = Vec::new();
    for case in cases {
        let rows = vits.map(|(form, vit)| {
            let mut runs: Vec<_> = (0..3).map(|_| case.encode(session, vit)).collect();
            if runs.iter().any(|r| r.0 != runs[0].0) {
                bad.push(format!("{}, {form}, twice", case.name));
            }
            let total = |r: &(Vec<u16>, [f64; 6])| r.1.iter().sum::<f64>();
            let first = total(&runs[0]);
            runs.sort_by(|a, b| total(a).total_cmp(&total(b)));
            let [rows, upload, layers, download, merge, adapter] = runs[0].1;
            eprintln!(
                "TIME {} {form}: {:.1} ms (the first {first:.1}): host rows {rows:.1}, upload {upload:.1}, layers {layers:.1}, download {download:.1}, merge {merge:.1}, adapter {adapter:.1}",
                case.name,
                total(&runs[0]),
            );
            runs.swap_remove(0).0
        });
        let off = rows[0].iter().zip(&rows[1]).filter(|(a, b)| a != b).count();
        eprintln!("SAME {}: {off} of {} values differ", case.name, rows[0].len());
        if rows[0] != rows[1] {
            bad.push(case.name.clone());
        }
        alone.push(rows);
    }
    // An image behind others in a run has its keys at another place, and its sums other partners: what
    // counts is that both forms return the same bits.
    let sizes: Vec<usize> = cases.iter().map(|c| (c.patches)().windows.iter().sum()).collect();
    let shared = vits.map(|(_, vit)| vit.run(session, &sizes, |i| (cases[i].patches)(), |i, rows| (cases[i].merge)(rows), &|| false).unwrap().unwrap());
    for (i, case) in cases.iter().enumerate() {
        let off = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        let [tiles, loops] = shared.each_ref().map(|s| &s[i][..]);
        eprintln!("SAME {} beside others: {} of {} values differ, {} from the image alone", case.name, off(tiles, loops), tiles.len(), off(tiles, &alone[i][0]));
        if tiles != loops {
            bad.push(format!("{}, beside others", case.name));
        }
    }
    bad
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
    let loops = Tower { loops: true, slots: Tower::loop_slots(2520, 1), ..tiles.clone() };
    for t in [tiles, loops] {
        on_card(&model, std::slice::from_ref(&t), |session, live| {
            live.set_phase("prefill", "timing the vision encoder");
            let vit = DirectVit::open(session, &dir, t.clone()).unwrap();
            let l = vit.layout();
            let mut all = Ranges::new(t.slots);
            all.push(2304);
            vit.put(session, l.ranges, &all.bytes(t.slots).unwrap()).unwrap();
            let texts = TableTexts::load(kernels::table(t.form), &dir).unwrap();
            let k = texts.stage(session).unwrap();
            let n = t.slots;
            let of = |s: Span, h: u32| rows_of(s, LANES, 2, h * n, n);
            let result = |h: u32| rows_of(l.mixed, LANES, t.mixed_bytes(), h * n, n);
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
                    (0..t.heads).try_for_each(|h| attend(b, g, &t, l, [of(l.heads[0], h)?, of(l.heads[1], h)?, of(l.heads[2], h)?, result(h)?], &mut unit))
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
                        let (w, v, o) = (rows_of(l.weights[slot], n, 2, 0, rows)?, of(l.heads[2], h)?, rows_of(result(h)?, LANES, t.mixed_bytes(), at, rows)?);
                        weigh(g, &t, rows, w, v, o)?;
                        Ok(())
                    })
                })),
            ];
            let layer = |i: usize| std::iter::once(&vit.fetch[0]).chain(vit.sizes[vit.sizes.len() - 1].layer[0].run.iter()).cycle().take(i * 2).collect::<Vec<_>>();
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

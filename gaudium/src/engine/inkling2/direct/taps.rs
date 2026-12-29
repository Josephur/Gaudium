//! What Inkling 2 Direct tells the shared taps (`engine/insight/direct`): the family's description at the
//! chunk of this load's caches, and where a step's rows are. A step keeps the rows the readers take
//! ([`plan::TapRows`]) until the next one, and the rest is its scratch, so the taps add nothing to its
//! programs. A prompt tile has rows of its own and writes none of
//! them, but for the steered application's. Of that one the taps see the rows before the steering, as in
//! every other family.
use crate::engine::direct_experts::pieces::WIDTHS;
use crate::engine::inkling2::{insight_rt::tap_model, IkDims};
use crate::engine::insight::direct::lanes::{LaneTaps, Shape};
use crate::engine::insight::direct::decode_capture;
use crate::engine::insight::direct::link::MAX_GROUP;
use crate::engine::insight::direct::observer::{Model, Source};
use crate::engine::insight::direct::{stock, workspace_bytes, Blocks, DirectPlan, Lanes, TapSource, Taps, VerifiedArcs, View};
use crate::engine::insight::TapModel;
use super::{plan::{self, Place, Plan, TapRows}, runtime};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{collections::BTreeMap, path::Path};

type Buffers = BTreeMap<String, Span>;

/// The family's step tensors as this load holds them: a long context has caches of longer chunks.
fn model(d: &IkDims) -> TapModel {
    TapModel { kv_chunk: d.chunk, ..tap_model(d) }
}

/// The most rows a lane has in a step of a load of `d`: the drafter's block, or one.
fn block(d: &IkDims) -> u64 {
    d.drafter.as_ref().map_or(1, |c| c.block)
}

/// The rows of the steps a lane takes alone: one, and with the drafter each width up to its block.
fn widths(d: &IkDims) -> Vec<u32> {
    WIDTHS.into_iter().filter(|&w| w <= block(d)).map(|w| w as u32).collect()
}

/// The steps that several of `lanes` lanes take together ([`plan::shared_shapes`]).
fn sets(d: &IkDims, lanes: usize) -> Vec<Shape> {
    plan::shared_shapes(lanes, block(d)).map(|(n, rows)| (n as u32, rows as u32)).collect()
}

/// The lanes of a load, and the rows of its largest step.
fn lanes_of(d: &IkDims, lanes: usize) -> Lanes {
    if lanes < 2 {
        return Lanes::ONE;
    }
    let shared = sets(d, lanes).into_iter().map(|(n, rows)| u64::from(n * rows)).max();
    Lanes { count: lanes as u64, rows: shared.unwrap_or(1).max(block(d)) }
}

/// The taps a load of `lanes` lanes of `ctx` positions runs with the model's `probes`, and what its steps
/// and its memory keep for them. `nic`: whether the worker's images hold the readers' own.
pub(super) fn plan(d: &IkDims, ctx: u64, lanes: usize, probes: Option<&Path>, nic: bool) -> Result<(Option<DirectPlan>, TapRows), String> {
    let plan = stock::on_routed_images(DirectPlan::select(model(d), ctx, lanes_of(d, lanes), probes, true)?, nic)?;
    if plan.is_some() && block(d) > MAX_GROUP as u64 {
        return Err(format!("Inkling 2 Direct reads its step taps for steps of up to {MAX_GROUP} rows, not {}", block(d)));
    }
    let rows = kept(plan.as_ref())?;
    Ok((plan, rows))
}

/// What the readers of `plan` take and read.
fn kept(plan: Option<&DirectPlan>) -> Result<TapRows, String> {
    let Some(p) = plan else { return Ok(TapRows::default()) };
    let app = |unit: Option<u64>| unit.map(usize::try_from).transpose().map_err(|e| e.to_string());
    Ok(TapRows { bytes: workspace_bytes(plan)?, radar: app(p.radar_unit())?, probed: app(p.probe_unit())?, all: p.observes(), ..TapRows::default() })
}

pub(super) fn capture_plan(d: &IkDims, lanes: usize) -> Result<Option<decode_capture::Plan>, String> {
    if crate::nic::options::get().capture_dir.is_none() {
        return Ok(None);
    }
    decode_capture::Plan::selected(&model(d), lanes as u64, !d.fp8 && !d.kv_fp8 && !d.fp8_banks)
}

/// What a step writes of buffer `name`, which has room for the widest one.
fn leading(bufs: &Buffers, name: &str, bytes: u64) -> Result<Span, String> {
    let all = bufs.get(name).ok_or_else(|| format!("no step buffer {name}"))?;
    all.subspan(0, bytes).map_err(|e| format!("{name}: {e}"))
}

fn app_of(d: &IkDims, unit: u64) -> Result<usize, String> {
    usize::try_from(unit).ok().filter(|&a| a < d.n_apps).ok_or_else(|| format!("no application {unit}"))
}

/// The output rows of application `unit` after a step of `rows` rows in all.
// TODO(rusty-bends-overhaul): the rows of the steered application are those the steering reads, of any other
// one those the next application reads.
fn hidden(d: &IkDims, p: &Plan, bufs: &Buffers, unit: u64, rows: u32) -> Result<Span, String> {
    leading(bufs, &p.step_residual_name(app_of(d, unit)?), u64::from(rows) * 2 * d.hid)
}

/// The numbers of the experts that ran for each of its rows.
fn routes(d: &IkDims, bufs: &Buffers, unit: u64, rows: u32) -> Result<Span, String> {
    leading(bufs, &format!("A{}_rids", app_of(d, unit)?), u64::from(rows) * 4 * d.ek)
}

/// The name a tensor of global application `unit` has.
fn global(d: &IkDims, unit: u64, name: impl Fn(&TapModel) -> fn(u64) -> String) -> Result<String, String> {
    let m = tap_model(d);
    if !m.attention_units.contains(&unit) {
        return Err(format!("application {unit} keeps no keys of the whole context"));
    }
    Ok(name(&m)(unit))
}

/// The queries of global application `unit` in a step of `rows` rows a lane, which all chunks of its keys
/// share: of the lane that takes the step alone, or of the one at `place` of a shared step.
// TODO(rusty-bends-overhaul): a radar unit is a global application, whose queries no other one writes.
fn queries(d: &IkDims, bufs: &Buffers, unit: u64, place: Option<usize>, rows: u32) -> Result<Span, String> {
    let name = global(d, unit, |m| m.query_name)?;
    let [_, q] = blocks(d);
    leading(bufs, &place.map_or(name.clone(), |i| plan::tap_name(i, &name)), u64::from(rows) * q.count * q.row)
}

/// The whole key cache of global application `unit`: of lane `lane`, or the one the prompts are read in,
/// which a load of one lane has alone.
// TODO(rusty-bends-overhaul): the keys are the load's positions in chunks of d.chunk.
fn keys(d: &IkDims, bufs: &Buffers, unit: u64, lane: Option<usize>) -> Result<Span, String> {
    let name = global(d, unit, |m| m.kcache_name)?;
    let name = lane.map_or(name.clone(), |i| Place::Lane(i).name(&name));
    bufs.get(&name).copied().ok_or_else(|| format!("no cache {name}"))
}

/// How the graphs lay the keys of a chunk and the queries of a step: the rows of one head behind another's.
fn blocks(d: &IkDims) -> [Blocks; 2] {
    [d.nkv, d.nkv * d.gq].map(|count| Blocks { count, row: 2 * d.head_dim })
}

/// The rows of a load whose plan is `p`. A lane's own steps leave theirs in the buffers of a load of one
/// lane, whichever lane takes them.
struct Rows<'a> {
    d: &'a IkDims,
    p: &'a Plan,
    bufs: &'a Buffers,
    hbm: ResidentBuffer,
}

pub(super) fn bind_host_rows(
    m: &runtime::Model,
    bufs: &Buffers,
    hbm: ResidentBuffer,
    capture: Option<&decode_capture::Plan>,
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>, String> {
    let tm = model(&m.d);
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &Rows { d: &m.d, p: &m.plan, bufs, hbm },
        m.plan.lanes,
        tm.hidden * 2,
        tm.hidden_stride,
        capture,
        steer,
    )
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        widths(self.d)
    }

    fn hidden(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, hidden(self.d, self.p, self.bufs, unit, rows)?))
    }

    fn query(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, queries(self.d, self.bufs, unit, None, rows)?))
    }

    fn keys(&self, unit: u64, lane: usize) -> Result<View, String> {
        Ok((self.hbm, keys(self.d, self.bufs, unit, (self.p.lanes > 1).then_some(lane))?))
    }

    fn attention_blocks(&self, _: u64) -> Result<[Blocks; 2], String> {
        Ok(blocks(self.d))
    }

    fn staged_keys(&self, unit: u64) -> Result<Option<View>, String> {
        Ok((self.p.lanes > 1).then(|| keys(self.d, self.bufs, unit, None)).transpose()?.map(|k| (self.hbm, k)))
    }

    fn sets(&self, lanes: u32) -> Vec<Shape> {
        sets(self.d, lanes as usize)
    }

    fn hidden_of_set(&self, unit: u64, (n, each): Shape) -> Result<View, String> {
        Ok((self.hbm, hidden(self.d, self.p, self.bufs, unit, n * each)?))
    }

    fn query_of_set(&self, unit: u64, (n, each): Shape) -> Result<Vec<View>, String> {
        (0..n as usize).map(|i| Ok((self.hbm, queries(self.d, self.bufs, unit, Some(i), each)?))).collect()
    }

    fn routes(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<Option<View>, String> {
        Ok(Some((self.hbm, routes(self.d, self.bufs, unit, rows)?)))
    }

    fn routes_of_set(&self, unit: u64, (n, each): Shape) -> Result<Option<View>, String> {
        self.routes(unit, 0, n * each, false)
    }
}

/// The model as the observatory's records name it.
fn watched(plan: &DirectPlan, d: &IkDims, checkpoint: &Path) -> Model {
    let precision = if d.fp8_banks { "HYBRID-MOE-FP8" } else { "BF16" };
    Model::routed_with_peaks(checkpoint, precision, d.n_apps, d.ne as usize, d.ek as usize, plan.model().hidden_stride)
}

/// Binds the readers of a load of one lane, after authenticated discovery and before the first program.
/// `bufs`: the load's named buffers in `hbm`; `checkpoint`: its directory, which names the model in the
/// observatory.
pub(super) fn bind(plan: DirectPlan, m: &runtime::Model, bufs: &Buffers, hbm: ResidentBuffer, checkpoint: &Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Result<Taps, String> {
    let (d, p) = (&m.d, &m.plan);
    let observe = if plan.observes() {
        let max_rows = widths(d).last().copied().ok_or("a load without a step")?;
        let of_all = |rows: &dyn Fn(u64) -> Result<Span, String>| (0..d.n_apps as u64).map(rows).collect::<Result<Vec<_>, _>>();
        Some(Source {
            model: watched(&plan, d, checkpoint),
            allocation: hbm,
            planes: of_all(&|unit| hidden(d, p, bufs, unit, max_rows))?,
            max_rows,
            route_planes: Some(of_all(&|unit| routes(d, bufs, unit, 1))?),
        })
    } else {
        None
    };
    Taps::bind(plan, &Rows { d, p, bufs, hbm }, session, arcs, observe)
}

/// The same for a load of several lanes.
pub(super) fn bind_lanes(plan: DirectPlan, m: &runtime::Model, bufs: &Buffers, hbm: ResidentBuffer, checkpoint: &Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Result<LaneTaps, String> {
    let (d, p) = (&m.d, &m.plan);
    let watched = watched(&plan, d, checkpoint);
    LaneTaps::bind(plan, &Rows { d, p, bufs, hbm }, watched, session, arcs)
}

#[cfg(test)]
mod tests {
    use super::super::{bind, draft, lower::Lowered};
    use super::*;
    use crate::engine::inkling2::{try_build_step_graph, IK_CHUNK};
    use g2cf_exec::arena::Arena;

    fn carved_lanes(d: &IkDims, ctx: u64, lanes: usize, taps: TapRows, app: Option<usize>) -> (Plan, Buffers) {
        let p = plan::fit_lanes_steered(d, ctx, u64::MAX, lanes, Default::default(), taps, [0; 3], plan::MAX_TILE, app).unwrap();
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
        let bufs = plan::placed(d, &p.buffers).into_iter().map(|(n, bytes)| (n.to_string(), arena.persistent(bind::up(bytes).unwrap(), bind::ALIGN).unwrap())).collect();
        (p, bufs)
    }

    /// The readers of a load with these images, and what its steps keep for them.
    fn plan_of(d: &IkDims, ctx: u64, lanes: usize, nic: bool) -> Result<(Option<DirectPlan>, TapRows), String> {
        super::plan(d, ctx, lanes, None, nic)
    }

    /// The bytes the operations of `l` write of buffer `name`, and the dims of the last one's view.
    fn written(l: &Lowered, name: &str) -> (u64, Vec<u64>) {
        let at = l.buffers.iter().position(|b| b.persistent && b.name == name).unwrap_or_else(|| panic!("the step keeps no {name}"));
        let of: Vec<_> = l.ops.iter().flat_map(|o| &o.outputs).filter(|v| v.buffer == at).collect();
        let end = of.iter().map(|v| v.offset + v.bytes).max().unwrap_or_else(|| panic!("no operation writes {name}"));
        assert_eq!(of.iter().map(|v| v.offset).min(), Some(0), "{name}");
        (end, of.last().unwrap().dims.clone())
    }

    #[test]
    fn capture_keeps_only_selected_application_outputs() {
        let ctx = 4 * IK_CHUNK;
        let d = draft::tests::drafting(false);
        let (plain, _) = carved_lanes(&d, ctx, 1, TapRows::default(), None);
        let selected = TapRows { capture: [2, 4].into(), ..TapRows::default() };
        let (capture, bufs) = carved_lanes(&d, ctx, 1, selected, None);
        assert!(capture.acts > plain.acts);
        assert_eq!(capture.weights, plain.weights);
        assert_eq!(capture.kv, plain.kv);
        let retained = |p: &Plan, rows| {
            plan::lane_lower(&d, p, 2, rows).unwrap().buffers.into_iter()
                .filter(|b| b.persistent && b.name.starts_with('A') && b.name.ends_with("_out"))
                .map(|b| b.name).collect::<std::collections::BTreeSet<_>>()
        };
        for rows in plan::lane_rows(&d) {
            let before = retained(&plain, rows);
            let after = retained(&capture, rows);
            let requested = ["A2_out".to_owned(), "A4_out".to_owned()].into();
            assert_eq!(after, &before | &requested);
            assert!(after.len() > before.len());
            for unit in [2, 4] {
                let span = hidden(&d, &capture, &bufs, unit, rows as u32).unwrap();
                assert_eq!(span.bytes(), rows * d.hid * 2);
            }
        }
    }

    /// The planning of the test below, in a process of its own: a process sets its options once.
    #[test]
    fn planning_with_displays_peer() {
        use crate::nic::options::{self, OBSERVATORY_FLAG, RADAR_FLAG};
        if std::env::var_os("DISPLAYS_TEST").is_none() {
            return;
        }
        options::configure(options::Options { radar: true, observatory: true, ..Default::default() });
        let ctx = 16 * IK_CHUNK;
        let d = draft::tests::drafting(true);
        let why = "--context-radar and --observatory need a staged NIC profile: add --direct-nic <dir> and name a folder";
        for lanes in [1, 4] {
            let (read, rows) = plan_of(&d, ctx, lanes, true).unwrap();
            assert!(read.is_some_and(|p| p.observes() && p.radar_unit().is_some()) && rows.bytes > 0 && rows.all);
            assert!(plan_of(&d, ctx, lanes, false).unwrap_err().starts_with(why), "alone it is refused");
        }
        assert!(options::load_notes().is_empty());
        options::set_several_models(true);
        for lanes in [1, 4] {
            let (read, rows) = plan_of(&d, ctx, lanes, false).unwrap();
            assert!(read.is_none() && rows == TapRows::default());
        }
        let off = options::load_notes();
        assert_eq!(off.iter().map(|u| u.flag).collect::<Vec<_>>(), [RADAR_FLAG, OBSERVATORY_FLAG]);
        assert!(off.iter().all(|u| u.why.starts_with(why)), "{off:?}");
    }

    #[test]
    fn images_without_the_readers_leave_the_displays_off_beside_other_models() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "--nocapture", concat!(module_path!(), "::planning_with_displays_peer").strip_prefix("gaudium::").unwrap()])
            .env("DISPLAYS_TEST", "1")
            .output()
            .unwrap();
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
    }

    /// Every step leaves the rows of all applications, and the queries of the global ones, where the
    /// readers look, as many as the shared plan reads; and the keys lie as the radar walks over them.
    #[test]
    fn every_step_leaves_its_rows_where_the_readers_look() {
        for (ctx, fp8) in [(IK_CHUNK, false), (16 * IK_CHUNK, true), (256 * IK_CHUNK, true)] {
            let d = draft::tests::drafting(fp8);
            let plan = DirectPlan::planned(model(&d), ctx, true, true, true).unwrap();
            let (query_row, hidden_row) = plan.row_bytes();
            let (radar, probed) = (plan.radar_unit().unwrap(), plan.probe_unit().unwrap());
            assert!(plan.reads(blocks(&d)).is_ok());
            let (p, bufs) = carved_lanes(&d, ctx, 1, kept(Some(&plan)).unwrap(), None);
            plan.check_keys(&[keys(&d, &bufs, radar, None).unwrap()]).unwrap();
            assert!(keys(&d, &bufs, radar - 1, None).is_err(), "a sliding application has no such keys");
            assert_eq!(widths(&d), [1, 2, 4, 8]);
            let chunks = ctx / d.chunk;
            for rows in widths(&d) {
                let n = u64::from(rows);
                let l = plan::lane_lower(&d, &p, chunks, n).unwrap();
                for unit in 0..d.n_apps as u64 {
                    let all = hidden(&d, &p, &bufs, unit, rows).unwrap();
                    assert_eq!((all.bytes(), written(&l, &format!("A{unit}_out")).0), (n * hidden_row, n * hidden_row), "application {unit}, {rows} rows");
                    // the experts of a row lie together, those of the next one behind them
                    let ran = routes(&d, &bufs, unit, rows).unwrap().bytes();
                    assert_eq!((ran, written(&l, &format!("A{unit}_rids"))), (n * 4 * d.ek, (n * 4 * d.ek, vec![d.ek, n])), "application {unit}, {rows} rows");
                }
                let (bytes, dims) = written(&l, &format!("A{radar}_qb"));
                let own = queries(&d, &bufs, radar, None, rows).unwrap();
                assert_eq!((own.bytes(), bytes), (n * query_row, n * query_row));
                // a head's rows lie together: those of its first query, then those of the next one
                assert_eq!(dims, [d.head_dim, d.gq * n, d.nkv]);
                assert!(probed < d.n_apps as u64);
            }
        }
    }

    /// The readers see what the network made of a steered application, not what the steering makes of it,
    /// and every other application where it always is.
    #[test]
    fn the_readers_see_the_rows_before_the_steering() {
        let d = draft::tests::drafting(true);
        let steered = d.n_apps / 2;
        let taps = DirectPlan::planned(model(&d), IK_CHUNK, true, true, true).unwrap();
        let of = |app| carved_lanes(&d, IK_CHUNK, 1, kept(Some(&taps)).unwrap(), app);
        let ((p, bufs), (plain, _)) = (of(Some(steered)), of(None));
        for rows in widths(&d) {
            let l = plan::lane_lower(&d, &p, 1, u64::from(rows)).unwrap();
            for app in 0..d.n_apps {
                let name = if app == steered { "steer_in".to_string() } else { format!("A{app}_out") };
                let seen = hidden(&d, &p, &bufs, app as u64, rows).unwrap();
                assert_eq!((seen.address(), seen.bytes()), (bufs[&name].address(), u64::from(rows) * 2 * d.hid), "application {app}, {rows} rows");
                assert_eq!(written(&l, &name).0, seen.bytes(), "application {app}, {rows} rows");
                assert_eq!(plain.step_residual_name(app), format!("A{app}_out"));
            }
            // the steering is what reads those rows, and the next application reads what it writes
            let of = |name: &str| l.buffers.iter().position(|b| b.name == name).unwrap();
            let (before, after) = (of("steer_in"), of(&format!("A{steered}_out")));
            let writes = |b: usize| l.ops.iter().filter(|o| o.outputs.iter().any(|v| v.buffer == b)).collect::<Vec<_>>();
            assert!(writes(after).iter().all(|o| o.inputs.iter().any(|v| v.buffer == before)));
            assert!(writes(before).iter().all(|o| o.inputs.iter().all(|v| v.buffer != before)));
        }
        assert!(hidden(&d, &p, &bufs, d.n_apps as u64, 1).is_err());
    }

    /// Whatever is read behind a step a lane takes alone has a buffer in it, whichever readers a load has,
    /// steered or not, alone or beside other lanes; the rest is scratch, but for a dump.
    // TODO(rusty-bends-overhaul): a tensor read behind the step that writes it is no scratch of the step.
    #[test]
    fn what_is_read_behind_a_step_outlives_it() {
        let ctx = 4 * IK_CHUNK;
        let d = draft::tests::drafting(true);
        let names = |l: &Lowered| l.buffers.iter().filter(|b| b.persistent).map(|b| b.name.clone()).collect::<std::collections::BTreeSet<_>>();
        for lanes in [1, 4] {
            for (radar, probes, observe) in (0..8).map(|i| (i & 1 > 0, i & 2 > 0, i & 4 > 0)) {
                let plan = (radar || probes || observe).then(|| DirectPlan::planned_lanes(model(&d), ctx, lanes_of(&d, lanes), radar, probes, observe).unwrap());
                for steered in [None, Some(d.n_apps / 2)] {
                    let (p, bufs) = carved_lanes(&d, ctx, lanes, kept(plan.as_ref()).unwrap(), steered);
                    let mut read: Vec<String> = [plan::READOUT, "logits"].map(String::from).into();
                    read.extend(draft::step_taps(&d));
                    read.extend(steered.into_iter().flat_map(|a| ["steer_in".to_string(), "steer_dir".into(), "steer_dose".into(), format!("A{a}_out")]));
                    if let Some(plan) = &plan {
                        read.extend(plan.radar_unit().map(|u| global(&d, u, |m| m.query_name).unwrap()));
                        read.extend(plan.probe_unit().map(|u| p.step_residual_name(u as usize)));
                        read.extend((0..d.n_apps).filter(|_| plan.observes()).flat_map(|a| [p.step_residual_name(a), format!("A{a}_rids")]));
                    }
                    for rows in widths(&d).into_iter().map(u64::from) {
                        let all = plan::step_lower_steered(&try_build_step_graph(&d, ctx, 2, rows, &[]).unwrap(), steered, d.hid).unwrap();
                        // (a lane's own state and words, and the weights)
                        let own = |n: &String| plan::of_lane(&d, n) || plan::class(&d, n) == plan::Class::Weight;
                        let want: std::collections::BTreeSet<String> = names(&all).into_iter().filter(own).chain(read.iter().cloned()).collect();
                        let l = plan::lane_lower(&d, &p, 2, rows).unwrap();
                        assert_eq!(names(&l), want, "{lanes} lanes, {rows} rows, radar {radar}, probes {probes}, all {observe}, steered {steered:?}");
                        assert!(l.buffers.iter().filter(|b| b.persistent).all(|b| bufs.get(&b.name).is_some_and(|s| s.bytes() >= b.bytes)));
                        // (whatever another graph of the load has a buffer of is no scratch, and the binder says so)
                        let no_buffer = |l: &Lowered| l.buffers.iter().filter(|b| !b.persistent).all(|b| !bufs.contains_key(&b.name));
                        assert!(no_buffer(&l));
                        for (n, t) in plan::shared_shapes(lanes, block(&d)).filter(|&(_, t)| lanes > 1 && t == rows) {
                            assert!(no_buffer(&plan::lanes_lower(&d, &p, 2, t, n).unwrap()), "{n} lanes of {t} rows");
                        }
                        let dump = Plan { taps: TapRows { every: true, ..p.taps.clone() }, ..p.clone() };
                        assert_eq!(names(&plan::lane_lower(&d, &dump, 2, rows).unwrap()), names(&all));
                    }
                }
            }
        }
    }

    /// Every step that several lanes share leaves for the readers, and only with them, the rows and the
    /// experts of its lanes one behind another, and the queries of each where the plan has a buffer for the
    /// lane at that place. A lane's own steps leave theirs where those of a load of one lane do.
    #[test]
    fn a_shared_step_leaves_the_rows_of_its_lanes_where_the_readers_look() {
        let ctx = 4 * IK_CHUNK;
        for (lanes, drafts, app) in [(2, true, None), (4, false, None), (4, true, Some(5)), (16, true, None)] {
            let d = draft::tests::drafting(true);
            let d = if drafts { d } else { IkDims { drafter: None, ..d } };
            let of = lanes_of(&d, lanes);
            assert_eq!((of.count, of.rows), (lanes as u64, if drafts { 16 } else { 4 }));
            let taps = DirectPlan::planned_lanes(model(&d), ctx, of, true, true, true).unwrap();
            let (query_row, hidden_row) = taps.row_bytes();
            let (radar, all) = (taps.radar_unit().unwrap(), kept(Some(&taps)).unwrap());
            let (p, bufs) = carved_lanes(&d, ctx, lanes, all, app);
            let (plain, _) = carved_lanes(&d, ctx, lanes, TapRows::default(), app);
            assert_eq!(p.serving_bytes().unwrap() - p.acts, plain.serving_bytes().unwrap() - plain.acts + p.taps.bytes + p.scratch - plain.scratch);
            assert!(plain.buffers.iter().all(|(n, b)| p.buffers[n] >= *b) && !plain.buffers.keys().any(|n| n.starts_with("tap")));
            eprintln!("{lanes} lanes: {} KiB of rows for the readers", (p.acts - plain.acts) >> 10);
            // every lane has keys of its own, and the prompts are read in another cache
            let own: Vec<Span> = (0..lanes).map(Some).chain([None]).map(|lane| keys(&d, &bufs, radar, lane).unwrap()).collect();
            taps.check_keys(&own).unwrap();
            for (n, each) in sets(&d, lanes) {
                let (places, rows) = (n as usize, u64::from(n * each));
                let lower = |p: &Plan| plan::lanes_lower(&d, p, 2, u64::from(each), places).unwrap();
                let l = lower(&p);
                for unit in 0..d.n_apps as u64 {
                    let name = p.step_residual_name(unit as usize);
                    assert_eq!((hidden(&d, &p, &bufs, unit, n * each).unwrap().bytes(), written(&l, &name).0), (rows * hidden_row, rows * hidden_row), "application {unit}, {n} x {each}");
                    let ran = routes(&d, &bufs, unit, n * each).unwrap().bytes();
                    assert_eq!((ran, written(&l, &format!("A{unit}_rids"))), (rows * 4 * d.ek, (rows * 4 * d.ek, vec![d.ek, rows])), "application {unit}, {n} x {each}");
                }
                for place in 0..places {
                    let (bytes, dims) = written(&l, &plan::tap_name(place, &format!("A{radar}_qb")));
                    let seen = queries(&d, &bufs, radar, Some(place), each).unwrap();
                    assert_eq!((seen.bytes(), bytes, dims), (u64::from(each) * query_row, u64::from(each) * query_row, vec![d.head_dim, d.gq * u64::from(each), d.nkv]));
                }
                // nothing else of the step has a buffer, and without the readers none of this has one
                let kept = |l: &Lowered| l.buffers.iter().filter(|b| b.persistent).map(|b| b.name.clone()).collect::<std::collections::BTreeSet<_>>();
                let (with, without) = (kept(&l), kept(&lower(&plain)));
                let more: Vec<&String> = with.difference(&without).collect();
                assert!(without.is_subset(&with) && more.iter().all(|n| n.ends_with("_out") || n.ends_with("_rids") || n.starts_with("tap")), "{more:?}");
                assert_eq!(more.iter().filter(|n| n.starts_with("tap")).count(), places);
                assert!(with.iter().filter(|n| plan::of(n).0.is_none()).all(|n| bufs.contains_key(n)));
            }
        }
    }

    /// The mind reader alone keeps the rows of its application, and the radar alone its queries.
    #[test]
    fn a_shared_step_keeps_what_was_asked_for() {
        let ctx = 4 * IK_CHUNK;
        let d = draft::tests::drafting(true);
        for (radar, probes) in [(true, false), (false, true)] {
            let taps = DirectPlan::planned_lanes(model(&d), ctx, lanes_of(&d, 4), radar, probes, false).unwrap();
            let (p, _) = carved_lanes(&d, ctx, 4, kept(Some(&taps)).unwrap(), None);
            let (plain, _) = carved_lanes(&d, ctx, 4, TapRows::default(), None);
            let names = |p: &Plan| plan::lanes_lower(&d, p, 1, 2, 4).unwrap().buffers.into_iter().filter(|b| b.persistent).map(|b| b.name).collect::<std::collections::BTreeSet<_>>();
            let want: Vec<String> = match (taps.radar_unit(), taps.probe_unit()) {
                (Some(u), None) => (0..4).map(|i| format!("tap{i}_A{u}_qb")).collect(),
                (None, Some(u)) => vec![format!("A{u}_out")],
                other => panic!("{other:?}"),
            };
            assert_eq!(names(&p).difference(&names(&plain)).cloned().collect::<Vec<_>>(), want);
        }
    }

    /// A load without the drafter runs steps of one row alone, and no reader takes no memory.
    #[test]
    fn a_plain_load_reads_one_row() {
        let d = IkDims { drafter: None, ..draft::tests::drafting(false) };
        assert_eq!(widths(&d), [1]);
        assert_eq!(workspace_bytes(None), Ok(0));
        for (radar, probes, observe) in [(true, false, false), (false, true, true), (true, true, true)] {
            let plan = DirectPlan::planned(model(&d), IK_CHUNK, radar, probes, observe).unwrap();
            assert!(workspace_bytes(Some(&plan)).unwrap().is_multiple_of(4096) && workspace_bytes(Some(&plan)).unwrap() > 0);
        }
    }
}

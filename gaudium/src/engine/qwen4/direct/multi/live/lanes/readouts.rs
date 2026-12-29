//! Where the readers of the lanes find what they read (`engine/insight/direct/lanes`).
//!
//! A step keeps the output rows of every layer and every query block until the next one, whoever takes
//! it, so the readers add nothing to a program. The keys are read in the lane's own caches, and while a
//! prompt is read in those of the staging.
use super::super::taps::stable;
use super::*;
use crate::engine::{
    insight::{
        direct::{lanes::LaneTaps, observer::Model as Watched, stock, Blocks, Lanes as Watching, TapSource, VerifiedArcs, View},
        TapModel,
    },
    qwen4::insight::tap_model,
};

/// The readers the lanes of `cfg` run, as this process was asked for them. `profile`: whether the load
/// was given a staged NIC profile.
pub(crate) fn plan(cfg: &EngineConfig, spec: &ModelSpec, profile: bool) -> Answered<Option<DirectPlan>> {
    let steps = Watching { count: cfg.lanes, rows: widest(cfg.lanes, drafter_dir(cfg).is_some())? };
    let plan = DirectPlan::for_lanes(tap_model(spec), cfg.max_ctx, steps, cfg.probes_file.as_deref())?;
    stock::require_profile(plan.as_ref(), profile, "--q4-direct-nic")?;
    Ok(plan)
}

/// The rows of `lanes` lanes in the widest step they share, or those of the widest one takes alone.
// TODO(rusty-bends-overhaul): no step of the load has more rows of its lanes.
fn widest(lanes: u64, drafts: bool) -> Answered<u64> {
    if !drafts {
        return Ok(lanes);
    }
    let slots = super::super::super::batch::step_width_for_lanes(u32::try_from(lanes).map_err(|e| e.to_string())?)?;
    let shared = shared_rows(slots).into_iter().chain([1]).max().unwrap_or(1);
    Ok((lanes * shared).max(VERIFY[VERIFY.len() - 1]))
}

/// Where the steps of a load leave their rows, and the caches they read.
struct Places<'a> {
    names: &'a TapModel,
    model: Span,
    /// The prompt tiles, on the caches of the staging.
    staging: RowsBindings<'a>,
    /// By lane: where each cache lies in the staging, where in the lane's part, and its bytes.
    caches: Vec<Vec<(u64, u64, u64)>>,
    /// The steps one lane takes alone, by their rows. (Every lane's leave their rows in one place.)
    own: Vec<(u32, RowsBindings<'a>)>,
    /// The steps the lanes share, by the rows each lane has there.
    shared: Vec<(u32, RowsBindings<'a>)>,
}

impl<'a> Places<'a> {
    /// Those of a load of `plan` with the one-lane `widths`, whose first are the prompt tiles of 64 rows.
    fn of(plan: &'a LanePlan, widths: &'a [RowsPlan], names: &'a TapModel, model: Span, scratch: Span, sram: Option<Span>) -> Answered<Self> {
        let tile = widths.first().ok_or("a load without prompt tiles")?;
        let one = &tile.layout;
        let text = |e: Box<dyn std::error::Error>| e.to_string();
        let (own, shared) = match &plan.decode {
            Decode::Together(step) => (vec![], vec![(1, step.bind(model, scratch)?)]),
            Decode::Apart(apart) => {
                let [first, _] = apart.lane(one, model, 0).map_err(text)?;
                let alone = widths.iter().filter(|p| VERIFY.contains(&p.rows));
                let own = alone.map(|p| Ok((p.rows as u32, p.bind_lane(model, first, scratch, sram)?))).collect::<Answered<_>>()?;
                let parts = || apart.parts(one, model).map_err(text);
                let each = |p: &RowsPlan| p.rows as u32 / apart.slots as u32;
                (own, apart.shared.iter().map(|p| Ok((each(p), p.bind_lanes(model, parts()?, scratch)?))).collect::<Answered<_>>()?)
            }
        };
        let caches = (0..plan.lanes).map(|lane| plan.lane_caches(one, lane).map_err(text)).collect::<Answered<_>>()?;
        Ok(Self { names, model, staging: tile.bind(model, scratch)?, caches, own, shared })
    }

    /// The tensor `name` of the step of `rows` rows (of each lane) in `steps`.
    fn row_of(steps: &[(u32, RowsBindings<'_>)], rows: u32, name: &str) -> Answered<Span> {
        let step = steps.iter().find(|s| s.0 == rows).ok_or_else(|| format!("no step of {rows} rows a lane"))?;
        stable(&step.1, name).map_err(|e| e.to_string())
    }

    /// The keys of attention `unit` in the staging, or lane `lane`'s own.
    // TODO(rusty-bends-overhaul): a lane's keys are where the copies of its prompt go, so no other lane's.
    fn keys(&self, unit: u64, lane: Option<usize>) -> Answered<Span> {
        let staged = stable(&self.staging, &(self.names.kcache_name)(unit)).map_err(|e| e.to_string())?;
        let Some(lane) = lane else { return Ok(staged) };
        let at = staged.address() - self.model.address();
        let of = self.caches.get(lane).into_iter().flatten().find(|c| (c.0, c.2) == (at, staged.bytes()));
        let (_, to, bytes) = *of.ok_or_else(|| format!("lane {lane} has no keys of layer {unit}"))?;
        self.model.subspan(to, bytes).map_err(|e| e.to_string())
    }

    /// How the keys and the queries of attention `unit` lie: in every step, and in the prompt tiles, the same.
    fn attention_blocks(&self, unit: u64) -> Answered<[Blocks; 2]> {
        let (keys, queries) = ((self.names.kcache_name)(unit), (self.names.query_name)(unit));
        let of = |step: &RowsBindings<'_>, lane: &str| step.plan.attention_blocks(&format!("{lane}{keys}"), &format!("{lane}{queries}"));
        let first = of(&self.staging, "")?;
        let own = self.own.iter().map(|s| of(&s.1, ""));
        for lie in own.chain(self.shared.iter().map(|s| of(&s.1, "s0_"))) {
            if lie? != first {
                return Err(format!("the steps of layer {unit} keep their keys and queries in two orders"));
            }
        }
        Ok(first)
    }

    /// The output rows of layer `unit` in a step with `each` rows of every lane. (A step may have more
    /// slots than there are lanes; theirs come behind.)
    // TODO(rusty-bends-overhaul): the rows of the lanes alone, in their order.
    fn hidden_of_all(&self, unit: u64, each: u32) -> Answered<Span> {
        let all = Self::row_of(&self.shared, each, &(self.names.hidden_name)(unit))?;
        all.subspan(0, self.caches.len() as u64 * u64::from(each) * self.names.hidden_stride).map_err(|e| e.to_string())
    }

    /// The queries of attention `unit` in such a step, a block for each lane.
    fn query_of_all(&self, unit: u64, each: u32) -> Answered<Vec<Span>> {
        let name = (self.names.query_name)(unit);
        (0..self.caches.len()).map(|lane| Self::row_of(&self.shared, each, &format!("s{lane}_{name}"))).collect()
    }

    /// Routed expert IDs (`[top_k, rows]` i32) of layer `unit` in a step one lane takes alone.
    fn routes_own(&self, unit: u64, rows: u32) -> Answered<Span> {
        Self::row_of(&self.own, rows, &format!("L{unit}_rid"))
    }

    /// Routed expert IDs (`[top_k, lanes * each]` i32) of layer `unit` in a shared step,
    /// trimmed to the active lanes in lane order.
    // TODO(rusty-bends-overhaul): the route rows of the active lanes alone, in their order.
    fn routes_of_all(&self, unit: u64, each: u32, top_k: usize) -> Answered<Span> {
        let all = Self::row_of(&self.shared, each, &format!("L{unit}_rid"))?;
        let bytes = self.caches.len() as u64 * u64::from(each) * top_k as u64 * 4;
        all.subspan(0, bytes).map_err(|e| e.to_string())
    }
}

/// [`Places`] in the buffers of a load.
struct Rows<'a> {
    at: Places<'a>,
    buf: Buffers,
    top_k: usize,
    /// When steering is active, `(steered_layer, steer_buf, steer_in_span)` so NIC displays read
    /// the unsteered residual at `steered_layer` instead of the projected `L{sl}_R_out`.
    steer: Option<(usize, ResidentBuffer, Span)>,
}

impl Rows<'_> {
    fn view(&self, span: Answered<Span>) -> Answered<View> {
        let span = span?;
        Ok((self.buf.owner(span).map_err(|e| e.to_string())?.0, span))
    }

    fn steered_hidden(&self, unit: u64, rows: u64) -> Option<Answered<View>> {
        let (layer, buf, input) = self.steer?;
        if unit as usize != layer {
            return None;
        }
        let bytes = rows.checked_mul(STEER_ROW_BYTES)?;
        Some(input.subspan(0, bytes).map(|s| (buf, s)).map_err(|e| e.to_string()))
    }
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        self.at.own.iter().map(|s| s.0).collect()
    }

    fn hidden(&self, unit: u64, _: usize, rows: u32, _: bool) -> Answered<View> {
        if let Some(v) = self.steered_hidden(unit, u64::from(rows)) {
            return v;
        }
        self.view(Places::row_of(&self.at.own, rows, &(self.at.names.hidden_name)(unit)))
    }

    fn query(&self, unit: u64, _: usize, rows: u32, _: bool) -> Answered<View> {
        self.view(Places::row_of(&self.at.own, rows, &(self.at.names.query_name)(unit)))
    }

    fn keys(&self, unit: u64, lane: usize) -> Answered<View> {
        self.view(self.at.keys(unit, Some(lane)))
    }

    fn attention_blocks(&self, unit: u64) -> Answered<[Blocks; 2]> {
        self.at.attention_blocks(unit)
    }

    fn staged_keys(&self, unit: u64) -> Answered<Option<View>> {
        self.view(self.at.keys(unit, None)).map(Some)
    }

    fn shared(&self) -> Vec<u32> {
        self.at.shared.iter().map(|s| s.0).collect()
    }

    fn hidden_of_all(&self, unit: u64, each: u32) -> Answered<View> {
        if let Some(v) = self.steered_hidden(unit, self.at.caches.len() as u64 * u64::from(each)) {
            return v;
        }
        self.view(self.at.hidden_of_all(unit, each))
    }

    fn query_of_all(&self, unit: u64, each: u32) -> Answered<Vec<View>> {
        self.at.query_of_all(unit, each)?.into_iter().map(|q| self.view(Ok(q))).collect()
    }

    fn routes(&self, unit: u64, _: usize, rows: u32, _: bool) -> Answered<Option<View>> {
        self.view(self.at.routes_own(unit, rows)).map(Some)
    }

    fn routes_of_all(&self, unit: u64, each: u32) -> Answered<Option<View>> {
        self.view(self.at.routes_of_all(unit, each, self.top_k)).map(Some)
    }
}

/// Starts the readers of `plan`, after the cores of the open session were `verified` and before the first
/// step of a lane. `checkpoint` names the model in the observatory.
pub(super) fn bind(plan: DirectPlan, s: &mut Session<'_, '_>, setup: &Setup, checkpoint: &Path, verified: &VerifiedArcs) -> Answered<LaneTaps> {
    let (lanes, _) = setup.lanes.as_ref().ok_or("a load of one lane")?;
    let names = plan.model().clone();
    let at = Places::of(lanes, &setup.plans, &names, s.buf.model.span(), s.buf.scratch.span(), s.buf.sram.map(|b| b.span()))?;
    let experts = setup.plans[0].experts.experts as usize;
    let top_k = setup.plans[0].experts.routes as usize;
    let watched = Watched::routed_with_peaks(checkpoint, setup.plans[0].weight_format(), LAYERS, experts, top_k, names.hidden_stride);
    let steer = s.steer.as_ref().map(|st| (st.arena.layer, st.buf, st.arena.input));
    LaneTaps::bind(plan, &Rows { at, buf: s.buf, top_k, steer }, watched, s.s, verified)
}

/// Binds one shared [`HostRows`] for multi-lane Qwen4 steering readouts (`Ok(None)` when
/// `--steer` is off).
pub(super) fn bind_host_rows(
    s: &Session<'_, '_>,
    setup: &Setup,
    spec: &ModelSpec,
) -> Answered<Option<crate::engine::insight::direct::host_rows::HostRows>> {
    let Some(st) = s.steer.as_ref() else {
        return Ok(None);
    };
    let (lanes, _) = setup.lanes.as_ref().ok_or("a load of one lane")?;
    let names = tap_model(spec);
    let at = Places::of(
        lanes,
        &setup.plans,
        &names,
        s.buf.model.span(),
        s.buf.scratch.span(),
        s.buf.sram.map(|b| b.span()),
    )?;
    let top_k = setup.plans[0].experts.routes as usize;
    let steer = Some((st.arena.layer, st.buf, st.arena.input));
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &Rows { at, buf: s.buf, top_k, steer },
        lanes.lanes,
        names.hidden * 2,
        names.hidden_stride,
        None,
        Some(&st.plan),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    /// Each reader looks where the step it was told of has the rows of its lane, and at that lane's keys.
    #[test]
    fn the_rows_of_the_lanes_are_where_their_readers_look() {
        let drafter = [1200 << 20, 12 << 20, 21 << 20];
        let spec = |fp8: bool| if fp8 { super::super::tests::fp8(true) } else { super::super::tests::spec() };
        for (fp8, lanes, ctx, drafter) in [(false, 3, 8192, None), (false, 3, 8192, Some(drafter)), (true, 2, 131_072, Some(drafter)), (false, 7, 4096, Some(drafter))] {
            let spec = spec(fp8);
            let rows = widest(lanes, drafter.is_some()).unwrap();
            let taps = DirectPlan::planned_lanes(tap_model(&spec), ctx, Watching { count: lanes, rows }, true, true, true).unwrap();
            let (widths, plan, memory) = super::super::tests::plans(&spec, lanes, ctx, false, 1, drafter, Some(&taps), None, false).unwrap();
            let (_, _, without) = super::super::tests::plans(&spec, lanes, ctx, false, 1, drafter, None, None, false).unwrap();
            let nic = |m: &Memory| m.report.part_bytes("NIC");
            assert_eq!((nic(&memory), nic(&without)), (taps.hbm_bytes(), 0), "the plan counts the readers, and none where there are none");
            let one = &widths[0].layout;
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 200 << 30).unwrap();
            let model = arena.persistent(plan.model_bytes(one), CACHE_LINE).unwrap();
            let scratch = arena.persistent(memory.scratch, CACHE_LINE).unwrap();
            let chip = widths.iter().map(RowsPlan::chip_bytes).max().unwrap();
            let sram = (chip > 0).then(|| Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().persistent(chip, CACHE_LINE).unwrap());
            let names = tap_model(&spec);
            let at = Places::of(&plan, &widths, &names, model, scratch, sram).unwrap();
            let (query_row, hidden_row) = taps.row_bytes();
            let (unit, probe) = (taps.radar_unit().unwrap(), taps.probe_unit().unwrap());
            // the keys: a lane's own, of the size the radar reads, apart from everybody else's
            let mut keys: Vec<Span> = (0..lanes as usize).map(|lane| at.keys(unit, Some(lane)).unwrap()).collect();
            keys.push(at.keys(unit, None).unwrap());
            taps.check_keys(&keys).unwrap();
            taps.reads(at.attention_blocks(unit).unwrap()).unwrap();
            for (i, a) in keys.iter().enumerate() {
                assert!(model.contains(*a) && keys[i + 1..].iter().all(|b| !a.overlaps(*b)));
            }
            assert!(at.keys(unit, Some(lanes as usize)).is_err());
            let one_buffer = |rows: &[Span]| rows.iter().all(|r| scratch.contains(*r)) || sram.is_some_and(|c| rows.iter().all(|r| c.contains(*r)));
            let layers = |of: &dyn Fn(u64) -> Span| (0..LAYERS as u64).map(of).collect::<Vec<_>>();
            for &(each, step) in &at.shared {
                assert!(lanes * u64::from(each) <= rows);
                let queries = at.query_of_all(unit, each).unwrap();
                let rows = at.hidden_of_all(probe, each).unwrap();
                assert_eq!((queries.len() as u64, rows.bytes()), (lanes, lanes * u64::from(each) * hidden_row));
                for (lane, q) in queries.iter().enumerate() {
                    assert_eq!(q.bytes(), u64::from(each) * query_row);
                    assert!(!q.overlaps(rows) && queries[lane + 1..].iter().all(|o| !q.overlaps(*o)));
                    // (the step reads this lane's keys with them)
                    assert_eq!(stable(&step, &format!("s{lane}_{}", (names.kcache_name)(unit))).unwrap(), keys[lane]);
                }
                assert!(one_buffer(&layers(&|l| at.hidden_of_all(l, each).unwrap())), "the observatory copies a step's rows out of one buffer");
                let rids = layers(&|l| at.routes_of_all(l, each, 8).unwrap());
                assert!(rids.iter().all(|r| r.bytes() == lanes * u64::from(each) * 32 && scratch.contains(*r)));
            }
            assert_eq!(at.own.iter().map(|s| u64::from(s.0)).collect::<Vec<_>>(), if drafter.is_some() { VERIFY.to_vec() } else { vec![] });
            for &(rows, _) in &at.own {
                let of = |name: &dyn Fn(u64) -> String, unit| Places::row_of(&at.own, rows, &name(unit)).unwrap();
                assert_eq!(of(&names.query_name, unit).bytes(), u64::from(rows) * query_row);
                assert_eq!(of(&names.hidden_name, probe).bytes(), u64::from(rows) * hidden_row);
                assert!(one_buffer(&layers(&|l| of(&names.hidden_name, l))), "{rows} rows alone");
                for l in 0..LAYERS as u64 {
                    let rid = at.routes_own(l, rows).unwrap();
                    assert_eq!(rid.bytes(), u64::from(rows) * 32);
                    assert!(scratch.contains(rid) || sram.is_some_and(|c| c.contains(rid)));
                }
            }
        }
    }

    #[test]
    fn the_readers_have_room_for_the_widest_step() {
        for (lanes, drafts, rows) in [(2, false, 2), (3, false, 3), (2, true, 8), (3, true, 12), (4, true, 16), (16, true, 64), (32, true, 64), (33, true, 33), (64, true, 64), (64, false, 64)] {
            assert_eq!(widest(lanes, drafts).unwrap(), rows, "{lanes} lanes, drafts {drafts}");
        }
        assert!(widest(65, true).is_err());
    }
}

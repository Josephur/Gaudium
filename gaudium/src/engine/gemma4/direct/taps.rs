//! What Gemma 4 Direct tells the shared taps (`engine/insight/direct`): the family's description
//! at this layout's strides, and where a step's rows are. A step keeps every layer's output row
//! and every global layer's query block until the next one ([`super::plan::Acts`]), so the taps
//! add nothing to a program. That holds for a step of several lanes too, in buffers of its own.
use super::plan::{global_blocks, LaneLayout, Layout, Round, CHUNK};
use crate::engine::gemma4::ins_rt::tap_model;
use crate::engine::gemma4::G4Dims;
use crate::engine::insight::direct::observer::{Model, Source};
use crate::engine::insight::direct::decode_capture;
use crate::engine::insight::direct::link::MAX_GROUP;
use crate::engine::insight::direct::lanes::LaneTaps;
use crate::engine::insight::direct::{stock, Blocks, DirectPlan, Lanes, TapSource, Taps, VerifiedArcs, View};
pub(super) use crate::engine::insight::direct::workspace_bytes;
use crate::engine::insight::TapModel;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;

/// The family's step tensors as this layout holds them: rows at the padded width.
fn model(d: &G4Dims) -> TapModel {
    TapModel { hidden_stride: super::plan::padded_hidden(d) * 2, kv_chunk: u64::from(CHUNK), ..tap_model(d) }
}

/// The taps a load of `lanes` lanes of `ctx` positions and steps of up to `rows` rows a lane runs with
/// the model's `probes`. `profile`: whether a staged NIC profile was given to it.
pub(super) fn plan(d: &G4Dims, ctx: u32, lanes: u64, rows: u32, probes: Option<&Path>, profile: bool) -> Result<Option<DirectPlan>, String> {
    let steps = if lanes > 1 { Lanes { count: lanes, rows: lanes * u64::from(rows) } } else { Lanes::ONE };
    let plan = DirectPlan::select(model(d), u64::from(ctx), steps, probes, true)?;
    stock::require_profile(plan.as_ref(), profile, "--direct-nic")?;
    if plan.is_some() && rows as usize > MAX_GROUP {
        return Err(format!("Gemma 4 Direct reads its step taps for up to {} drafts a step, not {}", MAX_GROUP - 1, rows - 1));
    }
    Ok(plan)
}

pub(super) fn capture_plan(d: &G4Dims, lanes: u64) -> Result<Option<decode_capture::Plan>, String> {
    if crate::nic::options::get().capture_dir.is_none() {
        return Ok(None);
    }
    decode_capture::Plan::selected(&model(d), lanes, !d.fp8 && !d.kv8)
}

pub(super) fn bind_host_rows(
    l: &Layout,
    widths: &[u32],
    hbm: ResidentBuffer,
    capture: Option<&decode_capture::Plan>,
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>, String> {
    let m = model(&l.d);
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &Rows { l, hbm, widths },
        1,
        m.hidden * 2,
        m.hidden_stride,
        capture,
        steer,
    )
}

pub(super) fn bind_lane_host_rows(
    l: &Layout,
    widths: &[u32],
    hbm: ResidentBuffer,
    (own, lanes): (ResidentBuffer, &LaneLayout),
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>, String> {
    let m = model(&l.d);
    crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &LaneRows { one: Rows { l, hbm, widths }, lanes, own },
        lanes.seats.len(),
        m.hidden * 2,
        m.hidden_stride,
        None,
        steer,
    )
}

struct Rows<'a> {
    l: &'a Layout,
    hbm: ResidentBuffer,
    /// The rows a step may run.
    widths: &'a [u32],
}

/// The output rows of layer `unit` after a step of `rows` rows.
fn hidden(l: &Layout, unit: u64, rows: u32) -> Result<Span, String> {
    let a = l.step.get(unit as usize).ok_or_else(|| format!("no layer {unit}"))?;
    leading(a.x[1], l, rows)
}

/// What a step of `rows` rows writes of a buffer sized for the widest one.
fn leading(all: Span, l: &Layout, rows: u32) -> Result<Span, String> {
    all.subspan(0, all.bytes() / u64::from(l.rows) * u64::from(rows)).map_err(|e| format!("{rows} rows of a step: {e}"))
}

/// The query block of a step of `rows` rows and the whole key cache of global layer `unit`.
// TODO(rusty-bends-overhaul): a radar unit is a global layer, whose step query block no other
// layer writes and whose keys are the load's positions in chunks of 4,096.
fn attention(l: &Layout, unit: u64, rows: u32) -> Result<(Span, Span), String> {
    let layer = unit as usize;
    if layer >= l.d.n_layers || !l.d.is_global(layer) {
        return Err(format!("layer {unit} keeps no keys of the whole context"));
    }
    let kv = l.kv[l.d.kv_source(layer)].ok_or("a global layer without a cache")?;
    Ok((leading(l.step[layer].gqb, l, rows)?, kv.k))
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        self.widths.to_vec()
    }

    fn hidden(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, hidden(self.l, unit, rows)?))
    }

    fn query(&self, unit: u64, _: usize, rows: u32, _: bool) -> Result<View, String> {
        Ok((self.hbm, attention(self.l, unit, rows)?.0))
    }

    fn keys(&self, unit: u64, _: usize) -> Result<View, String> {
        Ok((self.hbm, attention(self.l, unit, self.l.rows)?.1))
    }

    fn attention_blocks(&self, _: u64) -> Result<[Blocks; 2], String> {
        Ok(global_blocks(&self.l.d))
    }
}

/// The rows of several lanes. What a lane steps alone lies in the buffers of the one-lane load, over
/// the lane's own keys, and what all of them step together in the lanes' own.
struct LaneRows<'a> {
    one: Rows<'a>,
    lanes: &'a LaneLayout,
    own: ResidentBuffer,
}

impl LaneRows<'_> {
    fn rounds(&self) -> impl Iterator<Item = &Round> {
        std::iter::once(&self.lanes.plain).chain(&self.lanes.drafted)
    }

    fn round(&self, each: u32) -> Result<&Layout, String> {
        let of = self.rounds().find(|r| r.each == each);
        of.map(|r| &r.step).ok_or_else(|| format!("no step of {each} rows a lane"))
    }
}

impl TapSource for LaneRows<'_> {
    fn widths(&self) -> Vec<u32> {
        self.one.widths()
    }

    fn hidden(&self, unit: u64, lane: usize, rows: u32, odd: bool) -> Result<View, String> {
        self.one.hidden(unit, lane, rows, odd)
    }

    fn query(&self, unit: u64, lane: usize, rows: u32, odd: bool) -> Result<View, String> {
        self.one.query(unit, lane, rows, odd)
    }

    fn keys(&self, unit: u64, lane: usize) -> Result<View, String> {
        let seat = self.lanes.seats.get(lane).ok_or_else(|| format!("no lane {lane}"))?;
        Ok((self.own, attention(&seat.own, unit, seat.own.rows)?.1))
    }

    fn attention_blocks(&self, unit: u64) -> Result<[Blocks; 2], String> {
        self.one.attention_blocks(unit)
    }

    fn staged_keys(&self, unit: u64) -> Result<Option<View>, String> {
        self.one.keys(unit, 0).map(Some)
    }

    fn shared(&self) -> Vec<u32> {
        self.rounds().map(|r| r.each).collect()
    }

    fn hidden_of_all(&self, unit: u64, each: u32) -> Result<View, String> {
        let l = self.round(each)?;
        Ok((self.own, hidden(l, unit, l.rows)?))
    }

    fn query_of_all(&self, unit: u64, each: u32) -> Result<Vec<View>, String> {
        let (l, n) = (self.round(each)?, self.lanes.seats.len() as u64);
        let all = attention(l, unit, l.rows)?.0;
        let share = all.bytes() / n;
        (0..n).map(|lane| Ok((self.own, all.subspan(lane * share, share).map_err(|e| e.to_string())?))).collect()
    }
}

/// Binds the readers of several lanes, whose caches and steps `lanes` holds, as [`bind`] does those of one.
pub(super) fn bind_lanes(plan: DirectPlan, l: &Layout, widths: &[u32], hbm: ResidentBuffer, (own, lanes): (ResidentBuffer, &LaneLayout), checkpoint: &Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Result<LaneTaps, String> {
    let watched = watched(&plan, l, checkpoint);
    LaneTaps::bind(plan, &LaneRows { one: Rows { l, hbm, widths }, lanes, own }, watched, session, arcs)
}

/// The model as the observatory's records name it.
fn watched(plan: &DirectPlan, l: &Layout, checkpoint: &Path) -> Model {
    Model::dense(checkpoint, if l.d.fp8 { "FP8" } else { "BF16" }, l.d.n_layers, plan.model().hidden_stride)
}

/// Binds the readers, after authenticated discovery and before the first model program. `checkpoint`:
/// its directory, which names the model in the observatory; `widths`: the rows a step may run.
pub(super) fn bind(plan: DirectPlan, l: &Layout, widths: &[u32], hbm: ResidentBuffer, checkpoint: &std::path::Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Result<Taps, String> {
    let observe = plan.observes().then(|| Source {
        model: watched(&plan, l, checkpoint),
        allocation: hbm,
        planes: l.step.iter().map(|a| a.x[1]).collect(),
        max_rows: l.rows,
        route_planes: None,
    });
    Taps::bind(plan, &Rows { l, hbm, widths }, session, arcs, observe)
}

#[cfg(test)]
mod tests {
    use super::super::plan::{dims, Draft, Extra, STEP_ROWS};
    use super::*;
    use crate::engine::direct_lanes::LaneKeep;
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    #[test]
    fn the_kept_rows_match_the_shared_plan_and_overlap_nothing() {
        // The radar's firmware takes 1,024 key elements a position: 31B's global layers have 2,048.
        for (spec, radar) in [(b12(), true), (b31(), false)] {
            let d = dims(&spec).unwrap();
            assert_eq!(DirectPlan::planned(model(&d), 4096, true, false, false).is_ok(), radar);
            for ctx in [4096u32, 131_072, 262_144] {
                let plan = DirectPlan::planned(model(&d), u64::from(ctx), radar, true, true).unwrap();
                let l = Layout::plan(&d, ctx, &Extra::default()).unwrap();
                let (query_row, hidden_row) = plan.row_bytes();
                assert_eq!(hidden(&l, plan.probe_unit().unwrap(), STEP_ROWS).unwrap().bytes(), hidden_row);
                if let Some(unit) = plan.radar_unit() {
                    let (q, keys) = attention(&l, unit, STEP_ROWS).unwrap();
                    assert_eq!(q.bytes(), query_row);
                    plan.check_keys(&[keys]).unwrap();
                    assert!(attention(&l, unit - 1, STEP_ROWS).is_err());
                }
                // each layer reads the row the one before it left
                assert!(l.step.windows(2).all(|w| w[0].x[1] == w[1].x[0]));
            }
        }
    }
    /// The rows every layer of a step leaves lie one behind the other, as the observatory copies them.
    fn together(l: &Layout) {
        let all: Vec<Span> = (0..l.d.n_layers as u64).map(|unit| hidden(l, unit, l.rows).unwrap()).collect();
        assert!(all.windows(2).all(|s| s[0].address() + s[0].bytes() == s[1].address()));
    }

    /// Where the lanes' readers look: a step of all lanes has the rows of one lane behind those of another
    /// one, as many as the plan copies, and the queries a lane's attention reads are its own. A lane's own
    /// step leaves its rows where the one-lane load's does.
    #[test]
    fn the_rows_of_several_lanes_are_where_their_readers_look() {
        for (spec, radar) in [(b12(), true), (e4b(), true), (e2b(), true), (b31(), false)] {
            let d = G4Dims { kv8: true, ..dims(&spec).unwrap() };
            let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            for (n, draft) in [(2u32, None), (4, None), (4, draft)] {
                let drafts = draft.is_some();
                let one = Layout::plan(&d, 8192, &Extra { draft, watched: true, ..Extra::default() }).unwrap();
                let l = LaneLayout::build(&one, n, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
                let lanes = Lanes { count: u64::from(n), rows: u64::from(n * one.rows) };
                let plan = DirectPlan::planned_lanes(model(&d), 8192, lanes, radar, true, false).unwrap();
                let (query_row, hidden_row) = plan.row_bytes();
                let (unit, asked) = (plan.probe_unit().unwrap(), plan.radar_unit());
                assert!(asked.is_none() || plan.reads(global_blocks(&d)).is_ok());
                let rounds: Vec<&Round> = std::iter::once(&l.plain).chain(&l.drafted).collect();
                assert_eq!(rounds.iter().map(|r| r.each).collect::<Vec<_>>(), if drafts { vec![1, one.rows] } else { vec![1] });
                for r in rounds {
                    let rows = u64::from(n * r.each);
                    assert_eq!(hidden(&r.step, unit, r.step.rows).unwrap().bytes(), rows * hidden_row);
                    together(&r.step);
                    if let Some(unit) = asked {
                        let all = attention(&r.step, unit, r.step.rows).unwrap().0;
                        let share = u64::from(r.each) * query_row;
                        assert_eq!(all.bytes(), u64::from(n) * share);
                        for (lane, acts) in (0..).zip(&r.acts) {
                            assert_eq!(acts[unit as usize].gqb, all.subspan(lane * share, share).unwrap());
                        }
                    }
                }
                together(&one);
                let keys = |unit| l.seats.iter().map(|s| attention(&s.own, unit, STEP_ROWS).unwrap().1).collect::<Vec<_>>();
                asked.into_iter().for_each(|unit| plan.check_keys(&keys(unit)).unwrap());
                for s in &l.seats {
                    assert!(s.own.step.iter().zip(&one.step).all(|(a, b)| (a.x, a.gqb) == (b.x, b.gqb)));
                }
            }
        }
    }
}

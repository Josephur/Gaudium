//! Optional guarded NICs. Keep the scheduler, MME, compute workers and
//! scale-out NICs stock. Discovery runs before allocating any model memory.
use super::{layout::Layout, ModelSpec, Result};
use crate::engine::insight::direct::observer::{Model, Observer, Source};
use crate::{
    core::kv_cache,
    engine::{
        insight::{
            direct::{DirectPlan, TapSource, Taps, VerifiedArcs, View},
            TapModel,
        },
        qwen3::tap_model,
    },
    nic::layout as fw,
};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;
pub(super) use crate::engine::insight::direct::stock::open;

/// The taps of a one-lane load, for a model of any sizes: the shared plan checks what its
/// checkpoint describes (layers, channels, attention layers, heads) against the firmware. A model
/// that embeds has no decode step to observe, so it has none.
pub(crate) fn plan(model: &ModelSpec, max_ctx: u64, probes: Option<&Path>) -> std::result::Result<Option<DirectPlan>, String> {
    // (the profiles bind their taps to an owner that routes no experts)
    if model.is_embedding || model.is_moe() {
        return Ok(None);
    }
    DirectPlan::new(tap_model(model, model.kv_dtype), max_ctx, 1, probes)
}

// TODO(rusty-bends-overhaul): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..l.geom.layers)
        .map(|layer| l.decode_plane(slab, &format!("L{layer}_out")))
        .collect()
}

/// The step widths and one-row parities a reader is bound to.
const WIDTHS: [u32; 3] = [1, 8, 16];
const PARITIES: [bool; 2] = [false, true];

/// Where this engine keeps a step's rows: the whole description a Direct
/// model gives the shared taps besides its `TapModel`.
struct Rows<'a> {
    layout: &'a Layout,
    slab: Span,
    model: &'a TapModel,
}

type Place = std::result::Result<Span, String>;

impl Rows<'_> {
    // TODO(rusty-bends-overhaul): a field view starts past the weights and
    // stays inside its own field of the slab.
    fn field(&self, name: &str, n: u64) -> Place {
        let l = self.layout;
        let f = l.fields.get(name).ok_or_else(|| format!("unbound tap {name}"))?;
        if f.offset < l.weight_bytes || n > f.bytes || n == 0 {
            return Err(format!("invalid tap view {name}"));
        }
        self.slab.subspan(f.offset, n).map_err(|e| e.to_string())
    }

    fn hidden(&self, unit: u64, width: u32, odd: bool) -> Place {
        let (l, m) = (self.layout, self.model);
        let name = (m.hidden_name)(unit);
        let span = l
            .bind(self.slab, width, odd)
            .and_then(|views| views.part(&name, m.hidden_stride * u64::from(width)))
            .map_err(|e| e.to_string())?;
        if span.address() - self.slab.address() < l.state_end {
            return Err("Direct hidden tap overlaps weights or state".into());
        }
        Ok(span)
    }

    fn query(&self, unit: u64, width: u32) -> Place {
        let m = self.model;
        // the decode widths' queries have the type of the keys (`step::Lower::ordinary`)
        let row = m.nkv * m.gq * m.dh * kv_cache::elem_bytes(m.kv_dtype);
        self.field(&(m.query_name)(unit), row * u64::from(width))
    }

    fn keys(&self, unit: u64) -> Place {
        let m = self.model;
        let position = m.nkv * m.dh * kv_cache::elem_bytes(m.kv_dtype);
        self.field(&(m.kcache_name)(unit), self.layout.context() * position)
    }
}

/// [`Rows`] in the allocation of a load.
struct Resident<'a>(ResidentBuffer, Rows<'a>);

impl TapSource for Resident<'_> {
    fn widths(&self) -> Vec<u32> {
        WIDTHS.to_vec()
    }

    // A one-row step alternates between two rows of its output plane.
    fn parities(&self) -> &'static [bool] {
        &PARITIES
    }

    fn hidden(&self, unit: u64, _: usize, width: u32, odd: bool) -> std::result::Result<View, String> {
        Ok((self.0, self.1.hidden(unit, width, odd)?))
    }

    fn query(&self, unit: u64, _: usize, width: u32, _: bool) -> std::result::Result<View, String> {
        Ok((self.0, self.1.query(unit, width)?))
    }

    fn keys(&self, unit: u64, _: usize) -> std::result::Result<View, String> {
        Ok((self.0, self.1.keys(unit)?))
    }
}

pub(super) struct Hooks {
    pub observer: Option<Observer>,
    pub readouts: Taps,
}

impl Hooks {
    pub(super) fn bind(
        l: &Layout,
        s: &mut DagSession,
        arcs: &VerifiedArcs,
        slab: ResidentBuffer,
        plan: DirectPlan,
        checkpoint: &Path,
        fp8: bool,
    ) -> Result<Self> {
        let model = plan.model().clone();
        let source = if plan.observes() {
            Some(Source {
                model: Model::dense(
                    checkpoint,
                    if fp8 { "FP8" } else { "BF16" },
                    l.geom.layers,
                    model.hidden_stride,
                ),
                allocation: slab,
                planes: observer_planes(l, slab.span())?,
                max_rows: fw::OBS_ROWS,
            })
        } else {
            None
        };
        let rows = Resident(slab, Rows { layout: l, slab: slab.span(), model: &model });
        // Keep activation tickets on the target owner. The delivery thread
        // only needs the staged rows and its own NIC links.
        let mut readouts = Taps::bind(plan, &rows, s, arcs, source)?;
        let observer = readouts.split_observer();
        Ok(Self { observer, readouts })
    }
    pub(super) fn close(self) -> Result<()> {
        self.readouts.close(self.observer)?;
        Ok(())
    }
}

pub(crate) use crate::engine::insight::direct::stock::preflight;
/// Build or verify a private, process-local stock compute profile.
pub fn nic_profile(args: &[String]) -> std::result::Result<(), String> {
    crate::engine::insight::direct::stock::nic_profile(args)
}

#[cfg(test)]
mod taps_tests {
    use super::super::{engine::Proposals, plan_context, tests};
    use super::*;
    use crate::engine::insight::{calibration_unit, default_radar_unit};
    use g2cf_exec::arena::Arena;

    /// Every tap of a layout, for its largest step and both parities: inside the scratch of the
    /// programs that write it, apart from every other, and of the sizes the shared plan names.
    fn check(s: &ModelSpec, l: &Layout, ctx: u64, observe: bool) -> Result<()> {
        let m = tap_model(s, s.kv_dtype);
        let plan = DirectPlan::planned(m.clone(), ctx, true, true, observe)?;
        assert_eq!((plan.observes(), plan.max_ctx()), (observe, ctx));
        let (radar, probe) = (plan.radar_unit().ok_or("no radar")?, plan.probe_unit().ok_or("no probes")?);
        assert_eq!((radar, probe), (default_radar_unit(m.units, &m.attention_units).ok_or("no attention")?, calibration_unit(m.units)));
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let rows = Rows { layout: l, slab, model: &m };
        let (query_row, hidden_row) = plan.row_bytes();
        let keys = rows.keys(radar)?;
        assert_eq!(keys.bytes(), ctx * m.nkv * m.dh * kv_cache::elem_bytes(m.kv_dtype));
        let planes = observer_planes(l, slab)?;
        assert_eq!(planes.len() as u64, m.units);
        for (i, a) in planes.iter().enumerate() {
            assert_eq!(a.bytes(), u64::from(fw::OBS_ROWS) * m.hidden_stride);
            assert!(planes[..i].iter().all(|b| !a.overlaps(*b)) && !a.overlaps(keys));
        }
        for width in WIDTHS {
            let query = rows.query(radar, width)?;
            assert!(query.bytes() >= query_row * u64::from(width) && !query.overlaps(keys));
            for odd in PARITIES {
                let hidden = rows.hidden(probe, width, odd)?;
                assert!(hidden.bytes() >= hidden_row * u64::from(width) && !hidden.overlaps(query));
                let shift = if width == 1 && odd && l.split_k0 { m.hidden_stride } else { 0 };
                assert_eq!(hidden.address(), planes[probe as usize].address() + shift);
            }
        }
        Ok(())
    }

    /// The taps follow the checkpoint: the 27B, of which 16 of 64 layers keep K/V, and the 8B, of
    /// which all 36 do, with and without a drafter, short and at the largest context.
    #[test]
    fn the_taps_of_every_size_are_bound_from_its_own_description() -> Result<()> {
        let (s, _) = tests::model_8b();
        for ctx in [4096, 131_072] {
            let mut dc = tests::model_8b().1;
            plan_context(&mut dc, ctx)?;
            for source in [Proposals::Plain, Proposals::Drafter { draft: "draft".into(), block: crate::engine::qwen3::direct::Drafter::DSpine(dc) }] {
                for observe in [false, true] {
                    let (_, l) = source.layout_observed(&s, ctx, true, false, observe)?;
                    // the reader takes row 0 of rows this far apart, so every step writes it
                    assert_eq!((l.split_k0, l.geom.layers), (false, 36));
                    check(&s, &l, ctx, observe)?;
                }
            }
        }
        for fp8 in [false, true] {
            let (s, dc) = tests::model(fp8);
            let source = Proposals::Drafter { draft: "draft".into(), block: crate::engine::qwen3::direct::Drafter::DSpine(dc) };
            let (_, l) = source.layout_observed(&s, 4096, true, false, true)?;
            assert!(l.split_k0);
            check(&s, &l, 4096, true)?;
        }
        Ok(())
    }
}

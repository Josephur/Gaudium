//! Optional guarded NICs. Keep the scheduler, MME, compute workers and
//! scale-out NICs stock. Discovery runs before allocating any model memory.
use super::{layout::Layout, ModelSpec, Result};
use crate::engine::insight::direct::observer::{Model, Observer, Source};
use crate::{
    core::kv_cache,
    engine::{
        insight::{
            direct::{Blocks, DirectPlan, Lanes, TapSource, Taps, VerifiedArcs, View},
            TapModel,
        },
        qwen3::tap_model,
    },
};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;
pub(super) use crate::engine::insight::direct::stock::open;

/// The taps of a load, for a model of any sizes: the shared plan checks what its checkpoint
/// describes (layers, channels, attention layers, heads) against the firmware. A model that embeds
/// has no decode step to observe, so it has none. Several `lanes` take every step together.
pub(crate) fn plan(model: &ModelSpec, max_ctx: u64, lanes: u64, probes: Option<&Path>) -> std::result::Result<Option<DirectPlan>, String> {
    if model.is_embedding {
        return Ok(None);
    }
    let lanes = if lanes > 1 { Lanes { count: lanes, rows: lanes } } else { Lanes::ONE };
    DirectPlan::for_lanes(tap_model(model, model.kv_dtype), max_ctx, lanes, probes)
}

// TODO(rusty-bends-overhaul): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..l.geom.layers)
        .map(|layer| l.decode_plane(slab, &format!("L{layer}_out")))
        .collect()
}

/// The widths of the steps a reader is bound to, up to the widest the load runs.
// TODO(rusty-bends-overhaul): every step width of a load is bound, and none its rows do not hold.
fn step_widths(l: &Layout) -> Vec<u32> {
    [1, 8, 16].into_iter().filter(|&t| t <= l.step_rows).collect()
}
/// The one-row parities a reader is bound to.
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

/// The key cache of attention `unit` among the buffers of a load, whose layout is `layout`.
pub(super) fn keys_of(layout: &Layout, slab: ResidentBuffer, model: &TapModel, unit: u64) -> std::result::Result<View, String> {
    Ok((slab, Rows { layout, slab: slab.span(), model }.keys(unit)?))
}

/// [`Rows`] in the allocation of a load.
struct Resident<'a>(ResidentBuffer, Rows<'a>);

impl TapSource for Resident<'_> {
    fn widths(&self) -> Vec<u32> {
        step_widths(self.1.layout)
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

    fn attention_blocks(&self, _: u64) -> std::result::Result<[Blocks; 2], String> {
        Ok(self.1.layout.attention_blocks())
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
                max_rows: l.observed_rows(),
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

/// Checks the staged profile of an owner before it is started: its NIC image, and beside it the
/// stock MME, or the Reports image where the owner routes experts.
pub(crate) fn preflight(root: &Path, routed: bool) -> std::result::Result<(), String> {
    if routed {
        return crate::engine::qwen4::direct::nic_profile::check_reports(root).map_err(|e| e.to_string());
    }
    crate::engine::insight::direct::stock::preflight(root)
}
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
        plan.reads(l.attention_blocks())?;
        let keys = rows.keys(radar)?;
        assert_eq!(keys.bytes(), ctx * m.nkv * m.dh * kv_cache::elem_bytes(m.kv_dtype));
        let planes = observer_planes(l, slab)?;
        assert_eq!(planes.len() as u64, m.units);
        for (i, a) in planes.iter().enumerate() {
            assert_eq!(a.bytes(), u64::from(l.observed_rows()) * m.hidden_stride);
            assert!(planes[..i].iter().all(|b| !a.overlaps(*b)) && !a.overlaps(keys));
        }
        for width in step_widths(l) {
            let query = rows.query(radar, width)?;
            assert!(query.bytes() >= query_row * u64::from(width) && !query.overlaps(keys));
            for odd in PARITIES {
                let hidden = rows.hidden(probe, width, odd)?;
                assert!(hidden.bytes() >= hidden_row * u64::from(width) && !hidden.overlaps(query));
                let shift = if width == 1 && odd && l.split_k0 { m.hidden_stride } else { 0 };
                assert_eq!(hidden.address(), planes[probe as usize].address() + shift);
            }
        }
        // A verify block is a chain however its programs are held; the fields hold the tables.
        match l.chain() {
            None => assert_eq!(l.step_rows, 1),
            Some((depths, parents)) => {
                let deep = if l.seed { 16 } else { l.prompt_rows };
                assert_eq!((parents.len(), depths.len()), (l.step_rows as usize, deep as usize));
                assert_eq!((parents[0], depths[0]), (u32::MAX, 0));
                assert!((1..parents.len()).all(|i| parents[i] as usize == i - 1 && depths[i] as usize == i));
                assert!(l.fields["sp_parent"].bytes >= 4 * parents.len() as u64);
                assert!(l.fields["sp_depth"].bytes >= 4 * depths.len() as u64);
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

    /// A DFlash2 drafter verifies 8 rows at most, so a reader is bound to no wider step: on the 27B
    /// and on the 35B, which routes experts and keeps K/V in 10 of 40 layers.
    #[test]
    fn the_taps_of_a_dflash2_load_end_at_its_widest_step() -> Result<()> {
        use crate::engine::qwen3::direct::Drafter;
        let drafts = |block: Drafter| Proposals::Drafter { draft: "draft".into(), block };
        for ctx in [4096, 262_144] {
            for fp8 in [false, true] {
                let experts = tests::model_35b(fp8);
                assert!(plan(&experts, ctx, 1, None)?.is_none(), "a load that asks for no taps has none");
                for (s, source, widths) in [
                    (tests::model(fp8).0, drafts(tests::dflash2_27b(ctx)), vec![1, 8]),
                    (experts.clone(), drafts(tests::dflash2_35b(ctx)), vec![1, 8]),
                    (experts, Proposals::Plain, vec![1, 8, 16]),
                ] {
                    let (_, l) = source.layout_observed(&s, ctx, true, fp8 && ctx > 4096, true)?;
                    let name = format!("{} layers fp8={fp8} ctx={ctx}", s.n_layers);
                    assert_eq!(step_widths(&l), widths, "{name}");
                    check(&s, &l, ctx, true).map_err(|e| format!("{name}: {e}"))?;
                }
            }
        }
        Ok(())
    }

    /// The staged profile of an owner that routes experts is not the one of the stock MME.
    #[test]
    fn a_profile_without_its_images_is_refused_for_either_owner() {
        let none = std::env::temp_dir().join("gaudium-no-such-profile");
        assert!(preflight(&none, false).is_err() && preflight(&none, true).is_err());
    }
}

//! The radar, mind reader and observatory of a Qwen3 load, through the firmware on the NIC cores.
//!
//! Optional guarded NICs. Keep the scheduler, MME, compute workers and
//! scale-out NICs stock. Discovery runs before allocating any model memory.
use super::{layout::Layout, ModelSpec, Result};
use crate::engine::insight::direct::observer::{Model, Observer, Source};
use crate::engine::insight::direct::decode_capture;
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
use crate::engine::insight::direct::stock;
pub(super) use stock::open;

/// The taps of a load, for a model of any sizes: the shared plan checks what its checkpoint
/// describes (layers, channels, attention layers, heads) against the firmware. A model that embeds
/// has no decode step to observe, so it has none. Several lanes (`[lanes, rows]`) take
/// every step together, of up to `rows` rows each. `profile`:
/// whether the load's worker opens on images with the readers' own; a model that routes experts is served
/// without readers where they lack it.
pub(crate) fn plan(model: &ModelSpec, max_ctx: u64, [lanes, each]: [u64; 2], probes: Option<&Path>, profile: bool) -> std::result::Result<Option<DirectPlan>, String> {
    capture_plan(model, lanes)?;
    if model.is_embedding {
        return Ok(None);
    }
    let lanes = if lanes > 1 { Lanes { count: lanes, rows: lanes * each } } else { Lanes::ONE };
    let plan = DirectPlan::select(described(model), max_ctx, lanes, probes, true)?;
    if model.is_moe() {
        return stock::on_routed_images(plan, profile);
    }
    stock::require_profile(plan.as_ref(), profile, "--direct-nic")?;
    Ok(plan)
}

pub(super) fn capture_plan(model: &ModelSpec, lanes: u64) -> std::result::Result<Option<decode_capture::Plan>, String> {
    if crate::nic::options::get().capture_dir.is_none() {
        return Ok(None);
    }
    decode_capture::Plan::selected(&tap_model(model, model.kv_dtype), lanes,
        !model.is_embedding && !model.fp8_weights && model.kv_dtype == kv_cache::KvDtype::KvBf16)
}

pub(super) fn bind_host_rows(
    model: &ModelSpec,
    layout: &Layout,
    slab: ResidentBuffer,
    capture: Option<&decode_capture::Plan>,
    steer: Option<&crate::engine::direct_steer::SteerPlan>,
) -> Result<Option<crate::engine::insight::direct::host_rows::HostRows>> {
    let m = tap_model(model, model.kv_dtype);
    Ok(crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
        &Resident(slab, Rows { layout, slab: slab.span(), model: &m }),
        1,
        m.hidden * 2,
        m.hidden_stride,
        capture,
        steer,
    )?)
}

/// The step tensors of a load, as the taps read them: a row of the key cache holds every head, and a
/// step writes the radar a row a token of the same channels (`gaudium_attn_watch`).
pub(super) fn described(model: &ModelSpec) -> TapModel {
    let m = tap_model(model, model.kv_dtype);
    TapModel { dh: m.nkv * m.dh, nkv: 1, gq: 1, query_name: super::layout::watch_name, ..m }
}

/// The layer whose queries the context radar reads, if a load of `model` runs it.
pub(super) fn watched(model: &ModelSpec) -> Option<u64> {
    let o = crate::nic::options::get();
    if !o.radar || model.is_embedding {
        return None;
    }
    let m = described(model);
    // (a layer without attention is refused where the taps are planned)
    o.radar_layer.or(m.default_radar_unit).filter(|l| m.attention_units.contains(l))
}

// TODO(proof #1217): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..l.geom.layers)
        .map(|layer| l.decode_plane(slab, &format!("L{layer}_out")))
        .collect()
}

/// The widths of the steps a reader is bound to, up to the widest the load runs.
// TODO(proof #1217): every step width of a load is bound, and none its rows do not hold.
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
    // TODO(proof #1217): a field view starts past the weights and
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
            let precision = if fp8 { "FP8" } else { "BF16" };
            let (observed, route_planes) = if l.geom.experts > 0 {
                (
                    Model::routed_with_peaks(
                        checkpoint,
                        precision,
                        l.geom.layers,
                        l.geom.experts as usize,
                        l.geom.top_k,
                        model.hidden_stride,
                    ),
                    Some(l.route_planes(slab.span())?),
                )
            } else {
                (
                    Model::dense(checkpoint, precision, l.geom.layers, model.hidden_stride),
                    None,
                )
            };
            Some(Source {
                model: observed,
                allocation: slab,
                planes: observer_planes(l, slab.span())?,
                max_rows: l.observed_rows(),
                route_planes,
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
        return crate::engine::shared::nic_profile::check_reports(root).map_err(|e| e.to_string());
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
    use g2cf_exec::{arena::Arena, runtime::dag::{CommandFootprint, StockCommandPlan}};

    /// Every tap of a layout, for its largest step and both parities: inside the scratch of the
    /// programs that write it, apart from every other, and of the sizes the shared plan names.
    fn check(s: &ModelSpec, l: &Layout, ctx: u64, observe: bool) -> Result<()> {
        let m = described(s);
        let plan = DirectPlan::planned(m.clone(), ctx, true, true, observe)?;
        assert_eq!((plan.observes(), plan.max_ctx()), (observe, ctx));
        let (radar, probe) = (plan.radar_unit().ok_or("no radar")?, plan.probe_unit().ok_or("no probes")?);
        assert_eq!((radar, probe), (default_radar_unit(m.units, &m.attention_units).ok_or("no attention")?, calibration_unit(m.units)));
        // the load's own report takes the layout: no gap before the rows the radar reads
        let commands = StockCommandPlan::new(CommandFootprint { command_pages: 1024, kernel_windows: 16 }, u64::MAX)?;
        let (_, ledger) = super::super::runtime::memory(l, 0, commands)?;
        super::super::engine::report(l, 0, ledger, commands)?;
        super::super::clear::reset_end(l, l.bytes)?;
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
        if l.geom.experts > 0 {
            let rplanes = l.route_planes(slab)?;
            assert_eq!((rplanes.len() as u64, l.geom.top_k), (m.units, 8));
            for (i, a) in rplanes.iter().enumerate() {
                assert_eq!(a.bytes(), 4 * l.geom.top_k as u64);
                assert!(rplanes[..i].iter().all(|b| !a.overlaps(*b)) && !a.overlaps(keys));
            }
        } else {
            assert!(l.route_planes(slab).is_err());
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
                    let (_, l) = source.layout_observed(&s, ctx, true, false, observe, described(&s).default_radar_unit)?;
                    // the reader takes row 0 of rows this far apart, so every step writes it
                    assert_eq!((l.split_k0, l.geom.layers), (false, 36));
                    check(&s, &l, ctx, observe)?;
                }
            }
        }
        for fp8 in [false, true] {
            let (s, dc) = tests::model(fp8);
            let source = Proposals::Drafter { draft: "draft".into(), block: crate::engine::qwen3::direct::Drafter::DSpine(dc) };
            let (_, l) = source.layout_observed(&s, 4096, true, false, true, described(&s).default_radar_unit)?;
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
                assert!(plan(&experts, ctx, [1, 1], None, false)?.is_none(), "a load that asks for no taps has none");
                for (s, source, widths) in [
                    (tests::model(fp8).0, drafts(tests::dflash2_27b(ctx)), vec![1, 8]),
                    (experts.clone(), drafts(tests::dflash2_35b(ctx)), vec![1, 8]),
                    (experts, Proposals::Plain, vec![1, 8, 16]),
                ] {
                    let (_, l) = source.layout_observed(&s, ctx, true, fp8 && ctx > 4096, true, described(&s).default_radar_unit)?;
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

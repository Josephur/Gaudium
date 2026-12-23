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
    nic::{layout as fw, options, probes as probe_files},
    verified::NcFeature,
};
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::path::Path;
pub(super) use crate::engine::insight::direct::stock::open;

/// The taps of a one-lane load. A model of other sizes than the measured ones has none yet: beside
/// other models it is served without what the server asks for, which its load notes say, and alone
/// the option is refused.
// TODO(rusty-bends-overhaul): only a model of measured sizes gets taps.
pub(crate) fn plan(model: &ModelSpec, max_ctx: u64, probes: Option<&Path>) -> std::result::Result<Option<DirectPlan>, String> {
    if super::commands::measured(model) {
        return DirectPlan::new(tap_model(model, model.kv_dtype), max_ctx, 1, probes);
    }
    // a load that only captures the rows for new probes would open the card for nothing
    if probes.is_some_and(probe_files::capture_request) {
        return Err(untapped(model));
    }
    leave_off(model, options::get(), |flag, why| options::decide(flag, NcFeature::NfEngine, true, why))?;
    Ok(None)
}

fn untapped(model: &ModelSpec) -> String {
    format!("it has no taps yet for a model of {} layers and {} channels", model.n_layers, model.hidden)
}

/// Gives `leave` every option of `o` that needs a tap, with why `model` runs without it.
fn leave_off(
    model: &ModelSpec,
    o: &options::Options,
    mut leave: impl FnMut(&'static str, String) -> std::result::Result<bool, String>,
) -> std::result::Result<(), String> {
    let (engine, why) = ("Direct Qwen3", untapped(model));
    options::untapped_reason_with(o, engine, &why, &mut leave)?;
    if o.observatory {
        let flag = options::OBSERVATORY_FLAG;
        leave(flag, format!("{flag} is not supported by the {engine} engine: {why}"))?;
    }
    Ok(())
}

#[test]
fn a_model_without_taps_names_every_option_it_leaves_off() {
    use options::Options;
    let (model, _) = super::tests::model_8b();
    let all = Options { radar: true, observatory: true, probes_file: Some("auto".into()), ..Options::default() };
    let mut off = vec![];
    leave_off(&model, &all, |flag, why| {
        assert!(why.starts_with(flag) && why.contains("36 layers and 4096 channels"), "{why}");
        off.push(flag);
        Ok(false)
    })
    .unwrap();
    assert_eq!(off, [options::RADAR_FLAG, options::PROBES_FLAG, options::OBSERVATORY_FLAG]);
    // alone on the server: the first of them fails the load
    for o in [Options { radar: true, ..Options::default() }, Options { observatory: true, ..Options::default() }] {
        assert!(leave_off(&model, &o, |_, why| Err(why)).unwrap_err().contains("not supported by the Direct Qwen3 engine"));
    }
    leave_off(&model, &Options::default(), |_, _| unreachable!()).unwrap();
    // nothing is loaded to calibrate probes that no tap could feed
    let capture = Path::new("/models/x").join(probe_files::CAPTURE_NAME);
    assert!(plan(&model, 4096, Some(&capture)).unwrap_err().contains("no taps yet"));
    assert!(plan(&model, 4096, None).unwrap().is_none());
}

// TODO(rusty-bends-overhaul): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..l.geom.layers)
        .map(|layer| l.decode_plane(slab, &format!("L{layer}_out")))
        .collect()
}

/// Where this engine keeps a step's rows: the whole description a Direct
/// model gives the shared taps besides its `TapModel`.
struct Rows<'a> {
    layout: &'a Layout,
    slab: ResidentBuffer,
    model: &'a TapModel,
}

impl Rows<'_> {
    // TODO(rusty-bends-overhaul): a field view starts past the weights and
    // stays inside its own field of the slab.
    fn field(&self, name: &str, n: u64) -> std::result::Result<View, String> {
        let l = self.layout;
        let f = l.fields.get(name).ok_or_else(|| format!("unbound tap {name}"))?;
        if f.offset < l.weight_bytes || n > f.bytes || n == 0 {
            return Err(format!("invalid tap view {name}"));
        }
        let span = self.slab.span().subspan(f.offset, n).map_err(|e| e.to_string())?;
        Ok((self.slab, span))
    }
}

impl TapSource for Rows<'_> {
    fn widths(&self) -> Vec<u32> {
        vec![1, 8, 16]
    }

    // A one-row step alternates between two rows of its output plane.
    fn parities(&self) -> &'static [bool] {
        &[false, true]
    }

    fn hidden(&self, unit: u64, _: usize, width: u32, odd: bool) -> std::result::Result<View, String> {
        let (l, slab, m) = (self.layout, self.slab, self.model);
        let name = (m.hidden_name)(unit);
        let span = l
            .bind(slab.span(), width, odd)
            .and_then(|views| views.part(&name, m.hidden_stride * u64::from(width)))
            .map_err(|e| e.to_string())?;
        if span.address() - slab.address() < l.state_end {
            return Err("Direct hidden tap overlaps weights or state".into());
        }
        Ok((slab, span))
    }

    fn query(&self, unit: u64, _: usize, width: u32, _: bool) -> std::result::Result<View, String> {
        let m = self.model;
        // the decode widths' queries have the type of the keys (`step::Lower::ordinary`)
        let row = m.nkv * m.gq * m.dh * kv_cache::elem_bytes(m.kv_dtype);
        self.field(&(m.query_name)(unit), row * u64::from(width))
    }

    fn keys(&self, unit: u64, _: usize) -> std::result::Result<View, String> {
        let m = self.model;
        let position = m.nkv * m.dh * kv_cache::elem_bytes(m.kv_dtype);
        self.field(&(m.kcache_name)(unit), self.layout.context() * position)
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
        fp8: bool,
    ) -> Result<Self> {
        let model = plan.model().clone();
        let source = if crate::nic::options::get().observatory {
            Some(Source {
                model: Model::dense(
                    "Qwen3.8-27B",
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
        let rows = Rows {
            layout: l,
            slab,
            model: &model,
        };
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

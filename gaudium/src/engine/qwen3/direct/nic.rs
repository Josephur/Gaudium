//! Optional guarded NICs. Keep the scheduler, MME, compute workers and
//! scale-out NICs stock. Discovery runs before allocating any model memory.
use super::{layout::Layout, ModelSpec, Result};
use crate::engine::insight::direct::observer::{Model, Observer, Source};
use crate::{
    core::kv_cache::{self, KvDtype},
    engine::{
        insight::{
            direct::{
                profile::{Release, NAME},
                DirectPlan, TapSource, Taps, VerifiedArcs, View,
            },
            TapModel,
        },
        qwen3::tap_model,
        qwen4::direct::device::Lease,
    },
    nic::{layout as fw, start::check_image},
    synapse::scal_fw::STOCK_DIR,
};
use g2cf_exec::{
    arena::Span,
    firmware::{Plan, Role},
    runtime::{
        custom,
        dag::{DagSession, ResidentBuffer, StockCommandPlan},
    },
};
use g2cf_proto::crypto::sha256;
use std::{fs::File, io::Read, path::Path};
fn read(path: &Path, len: usize) -> std::io::Result<Vec<u8>> {
    let mut data = vec![];
    File::open(path)?
        .take(len as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() != len {
        return Err(std::io::Error::other("wrong worker length"));
    }
    Ok(data)
}
fn profile(path: &Path) -> Result<(Plan, Release)> {
    let nic = read(path, fw::IMAGE_BYTES as usize)?;
    check_image(&nic)?;
    let id = Release::identify(sha256(&nic))?;
    id.check_requested()?;
    let selection = id.stock_mme()?;
    let plan = selection.verify(|role, name| {
        if role == Role::NicScaleUp {
            return Ok(nic.clone());
        }
        let image = selection.image(role).map_err(std::io::Error::other)?;
        read(&Path::new(STOCK_DIR).join(name), image.size())
    })?;
    Ok((plan, id))
}
pub(super) fn open(
    root: &Path,
    hbm_bytes: u64,
    offers: &[StockCommandPlan],
    lease: &Lease,
    verified: &VerifiedArcs,
) -> Result<DagSession> {
    let (plan, release) = profile(&root.join("images").join(NAME))?;
    let active = plan.check_deployment(root, Path::new(STOCK_DIR))?;
    if custom::dag_preflight(&active)?.is_some() {
        return Err("expected the stock MME".into());
    }
    lease.verify()?;
    // SAFETY: The process owns one leased context. Only our pinned scale-up
    // image differs. It boots idle and keeps the stock status protocol.
    // A physical ID and role must be confirmed twice before any commands.
    let session = unsafe {
        custom::open_stock_dag_planned(&active, hbm_bytes, offers, |entry| {
            if entry.image.sha256() != release.hash()? {
                return Err("NIC image changed".into());
            }
            verified.confirmed(&entry)?;
            Ok(())
        })?
    };
    eprintln!("DSNIC verified {release:?} on stock MME");
    Ok(session)
}

pub(super) fn plan(
    model: &ModelSpec,
    probes: Option<&Path>,
    limit: u64,
) -> Result<Option<DirectPlan>> {
    Ok(DirectPlan::new(
        tap_model(model, KvDtype::KvBf16),
        limit,
        1,
        probes,
    )?)
}

// TODO(rusty-bends-overhaul): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..super::layout::LAYERS)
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
        let row = m.nkv * m.gq * m.dh * kv_cache::elem_bytes(KvDtype::KvBf16);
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
                    super::layout::LAYERS,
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

pub(crate) fn preflight(root: &Path) -> std::result::Result<(), String> {
    let (plan, _) = profile(&root.join("images").join(NAME)).map_err(|e| e.to_string())?;
    plan.check_deployment(root, Path::new(STOCK_DIR))
        .map_err(|e| e.to_string())?;
    Ok(())
}
/// Build or verify a private, process-local stock compute profile.
pub fn nic_profile(args: &[String]) -> std::result::Result<(), String> {
    match args {
        [op, src, dest] if op == "stage" => {
            let (plan, release) = profile(Path::new(src)).map_err(|e| e.to_string())?;
            plan.stage(Path::new(dest), Path::new(STOCK_DIR))
                .map_err(|e| e.to_string())?;
            preflight(Path::new(dest))?;
            eprintln!("[gaudium] staged stock MME, guarded NIC {release:?}");
            Ok(())
        }
        [op, dest] if op == "preflight" => preflight(Path::new(dest)),
        _ => Err("use --q3-nic-profile stage <nic> <dir> or preflight <dir>".into()),
    }
}

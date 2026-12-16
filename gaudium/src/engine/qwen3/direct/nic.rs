//! Optional guarded NICs. Keep the scheduler, MME, compute workers and
//! scale-out NICs stock. Discovery runs before allocating any model memory.
use super::{layout::Layout, ModelSpec, Result};
use crate::engine::insight::direct::observer::{Model, Observer, Source};
use crate::{
    core::kv_cache::KvDtype,
    engine::{
        insight::direct::{
            profile::{Release, NAME},
            Delivery, DirectPlan, DirectStep, DirectTaps, TapNames, VerifiedArcs, View,
        },
        qwen3::tap_model,
        qwen4::direct::device::Lease,
    },
    nic::{insight::InsightTap, layout as fw, start::check_image},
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

struct Fields {
    names: TapNames,
    slab: ResidentBuffer,
}
impl Fields {
    fn view(&self, l: &Layout, name: &Option<String>, n: u64) -> Result<Option<View>> {
        let Some(k) = name else { return Ok(None) };
        let f = l.fields.get(k).ok_or_else(|| format!("unbound tap {k}"))?;
        let all = self.slab.span();
        if f.offset < l.weight_bytes || n > f.bytes || n == 0 {
            return Err(format!("invalid tap view {k}").into());
        }
        Ok(Some((self.slab, all.subspan(f.offset, n)?)))
    }
}
// TODO(rusty-bends-overhaul): The maximum-width target outputs all
// belong to disjoint work slots. State, aliases and weights are excluded.
pub(super) fn observer_planes(l: &Layout, slab: Span) -> Result<Vec<Span>> {
    (0..super::layout::LAYERS)
        .map(|layer| l.decode_plane(slab, &format!("L{layer}_out")))
        .collect()
}

pub(super) struct Hooks {
    pub observer: Option<Observer>,
    pub readouts: Readouts,
}

pub(super) struct Readouts {
    fields: Fields,
    inner: DirectTaps,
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
        let fields = Fields {
            names: plan.names().clone(),
            slab,
        };
        let keys = fields.view(l, &fields.names.kcache, l.context() * 1024 * 2)?;
        let source = if crate::nic::options::get().observatory {
            Some(Source {
                model: Model::Dense { fp8 },
                allocation: slab,
                planes: observer_planes(l, slab.span())?,
                max_rows: fw::OBS_ROWS,
            })
        } else {
            None
        };
        // Keep activation tickets on the target owner. The delivery thread
        // only needs the staged rows and its own NIC links.
        let mut inner = plan.bind(s, arcs, keys.as_slice(), source)?;
        let observer = inner.observer.take();
        Ok(Self {
            observer,
            readouts: Readouts { fields, inner },
        })
    }
    pub(super) fn close(mut self) -> Result<()> {
        self.readouts.inner.observer = self.observer;
        self.readouts.inner.close()?;
        Ok(())
    }
}

impl Readouts {
    pub(super) fn previous<'a>(
        &'a mut self,
        session: &mut DagSession,
        pos: usize,
    ) -> Result<Option<impl FnOnce() -> std::result::Result<(), String> + Send + 'a>> {
        Ok(self.inner.completed_keys(session, 0, pos.try_into()?)?)
    }

    pub(super) fn begin(&mut self, tap: Option<InsightTap>, retained: u64) -> Result<()> {
        self.inner.begin_with_keys(0, tap, retained)?;
        Ok(())
    }
    // TODO(rusty-bends-overhaul): publish just the committed input rows.
    // The final proposed suffix may be rejected or cut by the token limit.
    pub(super) fn stage(
        &mut self,
        l: &Layout,
        s: &mut DagSession,
        pos: usize,
        t: u32,
        count: usize,
        odd: bool,
    ) -> Result<Delivery<'_>> {
        let (valid, rows) = committed(l.context(), pos, t, count)?;
        let query = self
            .fields
            .view(l, &self.fields.names.query, 12288 * u64::from(t))?;
        let hidden = if let Some(k) = self.fields.names.hidden.as_deref() {
            let slab = self.fields.slab;
            let bytes = u64::from(fw::OBS_STRIDE) * u64::from(t);
            let span = l.bind(slab.span(), t, odd)?.part(k, bytes)?;
            if span.address() - slab.address() < l.state_end {
                return Err("Direct hidden tap overlaps weights or state".into());
            }
            Some((slab, span))
        } else {
            None
        };
        Ok(self.inner.stage(
            s,
            DirectStep {
                lane: 0,
                valid,
                trows: u64::from(t),
                rows: &rows,
                query,
                hidden,
            },
        )?)
    }
}
fn committed(limit: u64, pos: usize, t: u32, count: usize) -> Result<(u64, Vec<u32>)> {
    if !matches!(t, 1 | 8 | 16)
        || count == 0
        || count > t as usize
        || pos.checked_add(t as usize).is_none_or(|n| n as u64 > limit)
    {
        return Err("invalid tap cursor, width or accepted prefix".into());
    }
    Ok(((pos + count) as u64, (0..count as u32).collect()))
}
#[test]
fn only_committed_rows() {
    for t in [1, 8, 16] {
        for n in 1..=t {
            assert_eq!(
                committed(super::KV_CHUNK, 17, t, n as usize).unwrap(),
                (17 + u64::from(n), (0..n).collect())
            );
        }
        assert!(
            committed(super::KV_CHUNK, 17, t, 0).is_err()
                && committed(super::KV_CHUNK, 17, t, t as usize + 1).is_err()
        );
        assert!(
            committed(super::KV_CHUNK, usize::MAX, t, 1).is_err()
                && committed(
                    super::KV_CHUNK,
                    super::KV_CHUNK as usize + 1 - t as usize,
                    t,
                    1
                )
                .is_err()
        );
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

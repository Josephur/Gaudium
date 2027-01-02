//! What a card stage reads for the radar, the mind reader and the observatory.
//!
//! Stage-local observations. Decode retains proposed rows, and only the scheduler
//! may publish their committed prefix. The radar owner joins hidden rows from host-memory peers.
use super::*;
use crate::engine::multi_card::placement::BlockWorkspace;
use crate::engine::{
    insight::direct::{
        self,
        lanes::{LaneEvent, LaneTaps, StepPlanes, Stepped},
        link, observer, Blocks, DirectPlan, InPlace, OneLane, TapSource, Taps, VerifiedArcs, View,
    },
    multi_card::worker::Observation,
};
use crate::nic::insight::InsightTap;

pub(crate) fn select(
    spec: &NemoChonkSpec,
    ctx: u64,
    lanes: usize,
    kv: KvCacheFormat,
    available: bool,
    probes: Option<&Path>,
    profile: Option<&Path>,
) -> Result<(link::Ask, Option<BlockWorkspace>, bool), String> {
    let plan = if available {
        plan(spec, ctx, lanes, probes, profile.is_some())?
    } else {
        None
    };
    let ask = link::Ask::selected(plan.as_ref(), probes).map_err(|e| e.to_string())?;
    if plan.is_some() {
        verify_images(profile, direct_owner::routed_nic_root().as_deref())?;
    }
    let prefill_keys = match &plan {
        Some(p) if p.lanes() == 1 => sizes(p, kv)?.live,
        _ => false,
    };
    Ok((ask, workspace(plan.as_ref(), kv)?, prefill_keys))
}

// Only the owner needs the mirror. Peer stages retain their selected
// outputs in writing scratch until the transfer to host memory.
pub(super) fn workspace(
    plan: Option<&DirectPlan>,
    kv: KvCacheFormat,
) -> Result<Option<BlockWorkspace>, String> {
    let Some(p) = plan else { return Ok(None) };
    Ok(Some(BlockWorkspace {
        block: reader_unit(p),
        bytes: bytes(Some(p), kv)?,
        keep_all: p.observes(),
        keep_one: p.probe_unit().map(|u| u as usize),
        owner_row_bytes: p.row_bytes().0,
    }))
}

// TODO(proof #1217): bind only the requested, authenticated NIC image alongside the verified routed MME.
fn verify_images(profile: Option<&Path>, routed: Option<&Path>) -> Result<(), String> {
    let profile = profile.ok_or("readers require --direct-nic")?;
    let routed = routed.ok_or("missing routed NIC images")?;
    direct_owner::check_routed_images()?;
    crate::engine::shared::nic_profile::check_reports(routed).map_err(|e| e.to_string())?;
    if profile != routed {
        direct::stock::preflight(profile)?;
        let image = |p: &Path| -> std::io::Result<Vec<u8>> {
            let mut data = vec![];
            std::fs::File::open(p.join("images").join(direct::profile::NAME))?
                .take(crate::nic::layout::IMAGE_BYTES as u64 + 1)
                .read_to_end(&mut data)?;
            Ok(data)
        };
        let expected = image(profile).map_err(|e| e.to_string())?;
        if expected.len() != crate::nic::layout::IMAGE_BYTES as usize
            || expected != image(routed).map_err(|e| e.to_string())?
        {
            return Err("--direct-nic and routed worker NIC images differ".into());
        }
    }
    Ok(())
}

fn reader_model(spec: &NemoChonkSpec) -> Result<crate::engine::insight::TapModel, String> {
    let mut model = crate::engine::nemochonk::tap_model(
        &crate::model_spec::ModelSpec::from_nemochonk_spec(spec.clone()),
    )?;
    // The reader sees committed BF16 keys, including when the trunk uses FP8.
    model.kv_dtype = crate::decisions::KvDtype::KvBf16;
    // The contiguous view covers the full summary width,
    // independently of the trunk's 128-position KV allocation granularity.
    model.kv_chunk = crate::nic::layout::DEF_CHUNK_POS;
    // TODO(proof #1217): split MQA heads into equal groups over identical
    // keys. Every original query contributes exactly once to the score.
    let limit = crate::nic::layout::MAX_GQ;
    if model.nkv != 1 {
        return Err("NemoChonk reader requires shared DSA keys".into());
    }
    if model.gq > limit {
        let groups = (2..=crate::nic::layout::MAX_KV_HEADS)
            .find(|&n| model.gq.is_multiple_of(n) && model.gq / n <= limit);
        if let Some(n) = groups {
            model.nkv = n;
            model.gq /= n;
        }
    }
    Ok(model)
}

pub(super) fn plan(
    spec: &NemoChonkSpec,
    ctx: u64,
    lanes: usize,
    probes: Option<&Path>,
    nic: bool,
) -> Result<Option<DirectPlan>, String> {
    let o = crate::nic::options::get();
    if !o.radar && !o.asks_probes() && !o.observatory {
        return Ok(None);
    }
    let model = reader_model(spec)?;
    let plan = direct::profile::with_profile_lazy(
        || if nic { direct_owner::routed_nic_root() } else { None },
        || {
            direct::DirectPlan::select(
                model,
                ctx,
                direct::Lanes {
                    count: lanes as u64,
                    rows: 1,
                },
                probes,
                true,
            )
        },
    )?;
    direct::stock::require_profile(plan.as_ref(), nic, "--direct-nic")?;
    if plan.is_some() && direct_owner::routed_nic_root().is_none() {
        return Err("missing routed NIC images".into());
    }
    Ok(plan)
}

pub(crate) fn capture(
    spec: &NemoChonkSpec,
    kv: KvCacheFormat,
) -> Result<Option<TapCaptureConfig>, String> {
    let o = crate::nic::options::get();
    let Some(dir) = &o.capture_dir else {
        return Ok(None);
    };
    Ok(Some(TapCaptureConfig {
        dir: dir.join(crate::observatory::new_id()),
        block_indices: TapCaptureConfig::parse_block_taps(&o.capture_tensors, spec.blocks.len())?,
        hidden_dim: spec.dim as u32,
        n_kv_heads: spec.n_kv_heads as u32,
        gq: (spec.n_heads / spec.n_kv_heads.max(1)) as u32,
        head_dim: spec.head_dim as u32,
        kv_elem_bytes: if kv == KvCacheFormat::Bf16 { 2 } else { 1 },
    }))
}

const KEY: u64 = DSA_HEAD_DIM as u64 * 2;

struct PlaneSizes {
    bytes: u64,
    key: u64,
    live: bool,
}

// The radar uses [chunk, group, position, channel]. For one BF16
// group this is the lane's K layout, provided the last chunk fits.
fn sizes(p: &DirectPlan, kv: KvCacheFormat) -> Result<PlaneSizes, String> {
    let m = p.model();
    let key = if p.radar_unit().is_some() {
        if m.nkv == 0 || m.dh != DSA_HEAD_DIM as u64 || m.kv_chunk == 0 {
            return Err("unsupported radar geometry".into());
        }
        p.max_ctx()
            .checked_next_multiple_of(m.kv_chunk)
            .and_then(|n| n.checked_mul(KEY))
            .and_then(|n| n.checked_mul(m.nkv))
            .ok_or("key mirror overflow")?
    } else {
        0
    };
    let capacity = u32::try_from(p.max_ctx()).ok()
        .and_then(crate::engine::nemochonk::state::StateLayoutConfig::padded_rows)
        .ok_or("invalid reader context")?;
    // Only the synchronous reader finishes every key read before lane reuse.
    // LaneTaps invalidates stale results but can still be finishing a chunk
    // when the next owner starts overwriting the cache. Keep its mirror.
    // TODO(proof #1217): no asynchronous reader may borrow the writing cache.
    // reader_model checks MQA before it splits the queries. Only a mirror
    // has one copy per logical group. The trunk always holds one physical key.
    let physical = crate::decisions::rd_live_key_bytes(
        kv == KvCacheFormat::Bf16, 1, p.max_ctx(), u64::from(capacity), m.kv_chunk, KEY,
    );
    let live = key != 0 && p.lanes() == 1 && physical.checked_mul(m.nkv) == Some(key);
    let mirror = if live { 0 } else { key };
    let key = if live { physical } else { key };
    let units = if p.observes() {
        m.units
    } else {
        u64::from(p.probe_unit().is_some())
    };
    let n = m
        .hidden_stride
        .checked_mul(units)
        .and_then(|n| n.checked_add(p.row_bytes().0))
        .and_then(|n| n.checked_add(mirror.checked_mul(p.lanes())?))
        .and_then(|n| n.checked_next_multiple_of(4096))
        .ok_or("tap planes overflow")?;
    Ok(PlaneSizes { bytes: n, key, live })
}

pub(super) fn bytes(plan: Option<&DirectPlan>, kv: KvCacheFormat) -> Result<u64, String> {
    let Some(p) = plan else { return Ok(0) };
    direct::workspace_bytes(plan)?
        .checked_add(sizes(p, kv)?.bytes)
        .ok_or_else(|| "Direct reader size overflow".into())
}

struct Planes {
    buf: ResidentBuffer,
    hidden: BTreeMap<usize, Span>,
    radar: Option<usize>,
    query: Option<Span>,
    keys: Vec<Span>,
    live_keys: Option<ResidentBuffer>,
    groups: u64,
    heads: u64,
}

impl TapSource for Planes {
    fn widths(&self) -> Vec<u32> {
        vec![1]
    }
    fn hidden(&self, u: u64, _: usize, _: u32, _: bool) -> Result<View, String> {
        Ok((
            self.buf,
            *self.hidden.get(&(u as usize)).ok_or("no hidden plane")?,
        ))
    }
    fn query(&self, _: u64, _: usize, _: u32, _: bool) -> Result<View, String> {
        Ok((self.buf, self.query.ok_or("no query plane")?))
    }
    fn keys(&self, _: u64, lane: usize) -> Result<View, String> {
        Ok((self.live_keys.unwrap_or(self.buf), *self.keys.get(lane).ok_or("no keys")?))
    }
    fn attention_blocks(&self, _: u64) -> Result<[Blocks; 2], String> {
        Ok([self.groups, self.heads].map(|count| Blocks { count, row: KEY }))
    }
}

enum Readers {
    Single(OneLane),
    Many(LaneTaps),
}
const OWN: StepPlanes = StepPlanes::Own {
    width: 1,
    odd: false,
};

struct Nic {
    planes: Planes,
    readers: Readers,
    /// One contiguous upload from the first hidden layer through the query.
    /// No row of the key mirror lies in this host staging area.
    row: Vec<u8>,
}

// Observe can interrupt a different lane between programs of one prompt tile.
// TODO(proof #1217): a radar gather never overwrites the suspended tile's intermediates.
pub(super) fn radar_scratch(arena: &StageArenaPlan) -> SpanSlice {
    arena.step_mem.as_ref().map_or(arena.scratch, |step| step.scratch)
}

// TODO(proof #1217): key replicas follow [chunk, group, position, channel],
// including a partial restore or accepted step straddling the next chunk.
fn mirror_rows(
    mut pos: u64,
    rows: usize,
    groups: u64,
    mut upload: impl FnMut(u64, std::ops::Range<usize>) -> Result<(), String>,
) -> Result<(), String> {
    let chunk = crate::nic::layout::DEF_CHUNK_POS;
    let mut done = 0;
    while done < rows {
        let n = (rows - done).min((chunk - pos % chunk) as usize);
        for group in 0..groups {
            let start = crate::decisions::kv_batch_off(pos / chunk, group, groups, chunk * KEY);
            upload(
                start + pos % chunk * KEY,
                done * KEY as usize..(done + n) * KEY as usize,
            )?;
        }
        done += n;
        pos += n as u64;
    }
    Ok(())
}

impl Nic {
    // The planning calculation covers the rounded byte count. Confirm the
    // actual bound cache still describes that one contiguous BF16 key group.
    fn live_span(
        p: &DirectPlan, arena: &StageArenaPlan, backing: Span, lane: usize, unit: usize, bytes: u64,
    ) -> Result<Span, String> {
        let state = DirectStageBackend::bind_lane_at(arena, backing, lane)?;
        let block = state.sparse.iter().find(|b| b.block_idx == unit).ok_or("no radar cache")?;
        let cache = block.cache;
        if cache.kv_scale.is_some() || block.offsets.k_row_bytes != KEY
            || u64::from(arena.lane_state.context_len) != p.max_ctx()
            || bytes / KEY > u64::from(cache.max_len)
        {
            return Err("incompatible live radar cache".into());
        }
        cache.k_cache.subspan(0, bytes).map_err(|e| e.to_string())
    }

    fn bind(
        mut p: DirectPlan,
        arena: &StageArenaPlan,
        backing: ResidentBuffer,
        dir: &Path,
        s: &mut DagSession,
        arcs: &VerifiedArcs,
    ) -> Result<Self, String> {
        let layout = sizes(&p, arena.lane_state.kv_format)?;
        if layout.live {
            p.share_radar_keys()?;
        }
        let buf = s.alloc_hbm_aligned(layout.bytes, 4096).map_err(|e| e.to_string())?;
        let mut offset = 0;
        let mut take = |n| -> Result<Span, String> {
            let span = buf.span().subspan(offset, n).map_err(|e| e.to_string())?;
            offset += n;
            Ok(span)
        };
        let m = p.model();
        let mut hidden = BTreeMap::new();
        for u in 0..m.units {
            if p.observes() || p.probe_unit() == Some(u) {
                hidden.insert(u as usize, take(m.hidden_stride)?);
            }
        }
        let radar = p.radar_unit().map(|n| n as usize);
        let query = radar.map(|_| take(p.row_bytes().0)).transpose()?;
        let mut keys = Vec::new();
        let live_keys = layout.live.then_some(backing);
        if let Some(unit) = radar {
            for lane in 0..p.lanes() {
                if let Some(buf) = live_keys {
                    keys.push(Self::live_span(&p, arena, buf.span(), lane as usize, unit, layout.key)?);
                } else {
                    keys.push(take(layout.key)?);
                }
            }
        }
        // The host stages hidden and query rows only. A live K plane
        // belongs to a different allocation and must never be uploaded here.
        let data_end = if layout.live {
            offset
        } else {
            keys.first().map_or(offset, |k| k.address() - buf.address())
        };
        let row = vec![0; usize::try_from(data_end).map_err(|_| "reader row too large")?];
        let planes = Planes {
            buf,
            hidden,
            radar,
            query,
            keys,
            live_keys,
            groups: p.key_groups(),
            heads: m.nkv * m.gq,
        };
        let model = observer::Model::dense(dir, "BF16", m.units as usize, m.hidden_stride);
        let readers = if p.lanes() == 1 {
            let source = p.observes().then(|| observer::Source {
                model,
                allocation: buf,
                planes: planes.hidden.values().copied().collect(),
                max_rows: 1,
                route_planes: None,
            });
            Readers::Single(OneLane::new(Taps::bind(p, &planes, s, arcs, source)?))
        } else {
            Readers::Many(LaneTaps::bind(p, &planes, model, s, arcs)?)
        };
        Ok(Self { planes, readers, row })
    }

    // Rebuild from the actual bound cache after restore. The existing DSA gather
    // handles both BF16 and group-scaled FP8 without touching trunk state.
    fn mirror(
        &self,
        b: &mut DirectStageBackend,
        lane: usize,
        start: u64,
        rows: usize,
    ) -> Result<(), String> {
        let Some(unit) = self.planes.radar else {
            return Ok(());
        };
        let key = *self.planes.keys.get(lane).ok_or("no radar lane")?;
        let end = start.checked_add(rows as u64).ok_or("radar row overflow")?;
        if end > u64::from(b.arena.lane_state.context_len) || end > key.bytes() / KEY / self.planes.groups {
            return Err("radar rows exceed view".into());
        }
        if self.planes.live_keys.is_some() {
            return Ok(());
        }
        let index = *b.sparse_index_of_block.get(&unit).ok_or("no radar cache")?;
        let cache = b.bound_lane(lane)?.sparse[index].cache;
        if end > u64::from(cache.max_len) {
            return Err("radar rows exceed cache".into());
        }
        let g = b.dsa_geom;
        let mut sc = ScratchBump::new(radar_scratch(&b.arena).bind(b.arena_base()?)?);
        let ids = sc.take(g.topk, 1, 4)?;
        let kg = sc.take(DSA_HEAD_DIM, g.topk, 2)?;
        let vg = sc.take(DSA_HEAD_DIM, g.topk, 2)?;
        let step = crate::engine::nemochonk::sparse::lower_gather(
            g,
            1,
            cache.max_len,
            1,
            cache.k_cache,
            cache.v_cache,
            cache.kv_scale,
            ids,
            kg,
            vg,
        )
        .map_err(|e| e.to_string())?;
        b.ensure_dsa_steps_staged(std::slice::from_ref(&step))?;
        let mut positions = vec![0; g.topk as usize];
        for off in (0..rows).step_by(positions.len()) {
            let n = (rows - off).min(positions.len());
            let pos = start + off as u64;
            for (i, x) in positions.iter_mut().enumerate() {
                *x = (pos + i.min(n - 1) as u64) as i32;
            }
            b.upload_i32s(ids, &positions)?;
            b.run_compute_dag(&[], |binder, bank| {
                let DsaStep::Kernel(p, t, s) = &step else {
                    return Err("invalid radar gather".into());
                };
                Ok(vec![Node {
                    op: Operation::Tpc(bank.launch_pinned(binder, p, t, s)?),
                    after: vec![],
                }])
            })?;
            let data =
                b.download_bytes(kg.subspan(0, n as u64 * KEY).map_err(|e| e.to_string())?)?;
            let mut guard = b.shared.lock().map_err(|_| "session poisoned")?;
            let s = &mut guard.as_mut().ok_or("closed session")?.session;
            mirror_rows(pos, n, self.planes.groups, |offset, range| {
                direct_load::upload(
                    s,
                    self.planes.buf,
                    key.address() - self.planes.buf.address() + offset,
                    &data[range],
                )
                .map_err(|e| e.to_string())
            })?;
        }
        Ok(())
    }

    fn commit(
        &mut self,
        s: &mut DagSession,
        lane: usize,
        r: &Request,
        n: usize,
    ) -> Result<(), String> {
        let p = &self.planes;
        for i in 0..n {
            r.stage_row(i, &p.hidden, p.query, &mut self.row)?;
            match &mut self.readers {
                Readers::Single(t) => t.before_buffered_row(i != 0)?,
                Readers::Many(t) => {
                    // Two lanes can commit back to back without a compute step.
                    t.before_buffered_row();
                    t.told(s, LaneEvent::Runs, OWN);
                }
            }
            direct_load::upload(s, p.buf, 0, &self.row).map_err(|e| e.to_string())?;
            let pos = r.pos as usize + i;
            match &mut self.readers {
                Readers::Single(t) => t.step(s, pos, 1, 1)?,
                Readers::Many(t) => t.told(
                    s,
                    LaneEvent::Wrote(&[Stepped {
                        lane,
                        pos,
                        rows: 1,
                        reply: true,
                    }]),
                    OWN,
                ),
            }
        }
        Ok(())
    }
}

fn reader_unit(p: &DirectPlan) -> usize {
    p.radar_unit().or_else(|| p.probe_unit()).unwrap_or(0) as usize
}

/// All peers reconstruct the same plan. Only the owner binds a reader, so
/// query and key planes stay local and observatory sees the full model once.
pub(in crate::engine::nemochonk) struct LayerShare {
    pub(super) owner: bool,
    local: std::ops::Range<usize>,
    units: usize,
    observe: bool,
    probe: Option<usize>,
    stride: usize,
}

impl LayerShare {
    pub(super) fn new(p: &DirectPlan, arena: &StageArenaPlan) -> Self {
        Self::for_range(p, arena.block_start..arena.block_end)
    }

    fn for_range(p: &DirectPlan, local: std::ops::Range<usize>) -> Self {
        Self {
            owner: local.contains(&reader_unit(p)),
            local,
            units: p.model().units as usize,
            observe: p.observes(),
            probe: p.probe_unit().map(|u| u as usize),
            stride: p.model().hidden_stride as usize,
        }
    }

    // TODO(proof #1217): at the widest step the owner can receive exactly the sum of peer frames.
    pub(super) fn validate_split(p: &DirectPlan, split: &PlacementPlan) -> Result<(), String> {
        let mut sent = 0usize;
        let mut received = None;
        for s in &split.stages {
            let share = Self::for_range(p, s.block_start..s.block_end);
            if s.block_start >= s.block_end || s.block_end > share.units {
                return Err("invalid observation layer range".into());
            }
            let plane = share
                .stride
                .checked_mul(s.step_rows as usize)
                .ok_or("observation row overflow")?;
            let bytes = share.payload_bytes(plane)?;
            if share.owner {
                if received.replace(bytes).is_some() {
                    return Err("multiple observation owners".into());
                }
            } else {
                sent = sent
                    .checked_add(bytes)
                    .ok_or("observation frame overflow")?;
            }
        }
        if received != Some(sent) {
            return Err("observation frame sizes disagree".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::engine::nemochonk) fn fixture(rank: usize, world: usize) -> Self {
        Self {
            owner: rank == world / 2,
            local: rank * 12..(rank + 1) * 12,
            units: world * 12,
            observe: true,
            probe: None,
            stride: 16,
        }
    }

    fn wants(&self, unit: usize) -> bool {
        self.observe || self.probe == Some(unit)
    }

    // Peers read existing trunk planes into host memory. The wire adds a u32
    // index to each selected layer, with no additional HBM on those stages.
    // TODO(proof #1217): only remote planes enter the owner and every peer frame fits the wire.
    fn payload_bytes(&self, plane: usize) -> Result<usize, String> {
        let count = if self.observe {
            if self.owner {
                self.units - self.local.len()
            } else {
                self.local.len()
            }
        } else {
            usize::from(
                self.probe
                    .is_some_and(|u| self.local.contains(&u) != self.owner),
            )
        };
        plane
            .checked_add(4)
            .and_then(|n| n.checked_mul(count))
            .filter(|&n| n <= crate::engine::multi_card::worker::OBSERVATION_BYTES)
            .ok_or_else(|| "committed layer payload too large".into())
    }

    // TODO(proof #1217): copy only committed rows, with exactly one plane per selected layer in global order.
    pub(in crate::engine::nemochonk) fn exchange(
        &self,
        rows: usize,
        hidden: &mut BTreeMap<usize, Vec<u8>>,
        mut incoming: &[u8],
    ) -> Result<Vec<u8>, String> {
        let size = self
            .stride
            .checked_mul(rows)
            .ok_or("observation row overflow")?;
        let bytes = self.payload_bytes(size)?;
        if incoming.len() != if self.owner { bytes } else { 0 } {
            return Err("unexpected observation payload length".into());
        }
        let mut out = Vec::with_capacity(if self.owner { 0 } else { bytes });
        for unit in 0..self.units {
            // A peer sends its own layers. The reader consumes only remote ones.
            let local = self.local.contains(&unit);
            let exchange = if self.owner { !local } else { local };
            if !exchange || !self.wants(unit) {
                continue;
            }
            if self.owner {
                let (id, rest) = incoming.split_at_checked(4).ok_or("missing layer index")?;
                let (data, rest) = rest.split_at_checked(size).ok_or("short committed layer")?;
                if id != (unit as u32).to_le_bytes() || hidden.contains_key(&unit) {
                    return Err("duplicate or out-of-order observation layer".into());
                }
                hidden.insert(unit, data.to_vec());
                incoming = rest;
            } else {
                let data = hidden
                    .get(&unit)
                    .and_then(|p| p.get(..size))
                    .ok_or("missing committed layer")?;
                out.extend_from_slice(&(unit as u32).to_le_bytes());
                out.extend_from_slice(data);
            }
        }
        Ok(out)
    }
}

struct Request {
    tapped: bool,
    id: u64,
    pos: u64,
    tap: Option<InsightTap>,
    writer: Option<TapCaptureWriter>,
    hidden: BTreeMap<usize, Vec<u8>>,
    query: Vec<u8>,
}

pub(in crate::engine::nemochonk) fn write_frames(
    bytes: &mut Vec<u8>,
    items: Vec<crate::nic::insight::Item>,
) -> Result<(), String> {
    for item in items {
        if matches!(item, crate::nic::insight::Item::Steer(_)) {
            return Err("unexpected NemoChonk steering readout".into());
        }
        let (step, from, 1) = link::extent_of(&item).ok_or("unexpected tap")? else {
            return Err("invalid committed frame".into());
        };
        let mut row = vec![];
        link::write_items(&mut row, [item], true, |kind| match kind {
            link::Kind::Radar => 1,
            link::Kind::Probes => 2,
            link::Kind::Steer => 4,
        })
        .map_err(|e| e.to_string())?;
        bytes.push(row[0]);
        bytes.extend(step.to_le_bytes());
        bytes.extend(from.to_le_bytes());
        bytes.extend(&row[1..]);
    }

    Ok(())
}

impl Request {
    /// The order is the one used by Nic::bind. Every plane contributes
    /// exactly one accepted row. Never stage a suffix after a rejection.
    fn stage_row(
        &self, i: usize, hidden: &BTreeMap<usize, Span>, query: Option<Span>, mut row: &mut [u8],
    ) -> Result<(), String> {
        let mut put = |span: Span, data: &[u8]| -> Result<(), String> {
            let size = span.bytes() as usize;
            let start = i.checked_mul(size).ok_or("tap row offset overflow")?;
            let src = data.get(start..).and_then(|v| v.get(..size)).ok_or("missing committed tap row")?;
            if size > row.len() {
                return Err("tap plane exceeds staged row".into());
            }
            let (dst, next) = std::mem::take(&mut row).split_at_mut(size);
            dst.copy_from_slice(src);
            row = next;
            Ok(())
        };
        for (&unit, &span) in hidden {
            put(span, self.hidden.get(&unit).ok_or("missing tap block")?)?;
        }
        if let Some(q) = query {
            put(q, &self.query)?;
        }
        if !row.is_empty() {
            return Err("incomplete committed reader row".into());
        }
        Ok(())
    }

    fn frames(&self) -> Result<Vec<u8>, String> {
        let mut bytes = vec![];
        link::write_observations(&mut bytes, 0).map_err(|e| e.to_string())?;
        if let Some(tap) = &self.tap {
            write_frames(&mut bytes, tap.drain())?;
            if let Some(reason) = tap.take_no_readout() {
                bytes.push(3);
                bytes.extend(reason.as_bytes());
            }
        }
        Ok(bytes)
    }

    fn capture(
        &mut self,
        lane: usize,
        dim: usize,
        inputs: &[i32],
        outputs: &[i32],
    ) -> Result<(), String> {
        let Some(w) = &mut self.writer else {
            return Ok(());
        };
        let n = inputs.len();
        let mut slices = BTreeMap::new();
        for &unit in w.local_blocks() {
            let data = self
                .hidden
                .get(&unit)
                .and_then(|v| v.get(..n * dim * 2))
                .ok_or("missing committed capture rows")?;
            slices.insert(unit, data);
        }
        w.record_step(
            &TapStepMeta {
                path_code: u32::from(n > 1),
                slot: lane as u32,
                total_rows: n as u32,
                cursor: self.pos,
                toks_in: inputs,
                toks_out: outputs,
                top1: &[],
            },
            &slices,
        )
    }
}

pub(super) struct Observations {
    share: Option<LayerShare>,
    nic: Option<Nic>,
    capture: Option<TapCaptureConfig>,
    lanes: Vec<Option<Request>>,
    // This does not activate the writing hooks inside a prompt tile.
    preparing: Option<u64>,
    sequence: u64,
    pub(super) hbm: u64,
}

/// Writes the request-end record (tag 3 with 0 key dumps) and flushes the capture writer.
fn finish_request_writer(writer: &mut Option<TapCaptureWriter>) -> Result<(), String> {
    if let Some(w) = writer.as_mut() {
        w.end_request()?;
        w.flush()?;
    }
    Ok(())
}

impl Observations {
    pub(super) fn new(
        arena: &StageArenaPlan,
        backing: ResidentBuffer,
        dir: &Path,
        capture: Option<TapCaptureConfig>,
        plan: Option<DirectPlan>,
        share: Option<LayerShare>,
        session: &mut DagSession,
        arcs: &VerifiedArcs,
    ) -> Result<Self, String> {
        let hbm = bytes(plan.as_ref(), arena.lane_state.kv_format)?;
        let nic = plan.map(|p| Nic::bind(p, arena, backing, dir, session, arcs)).transpose()?;
        Ok(Self {
            nic,
            share,
            capture,
            lanes: (0..arena.lanes).map(|_| None).collect(),
            preparing: None,
            sequence: 0,
            hbm,
        })
    }

    pub(super) fn step_readers(&self) -> Option<crate::engine::nemochonk::cards::decode_stage_join::StepReaders> {
        // File captures have their own selection and write protocol.
        if self.capture.is_some() {
            return None;
        }
        let share = self.share.as_ref()?;
        let hidden = if share.observe {
            share.local.clone()
        } else if let Some(unit) = share.probe.filter(|u| share.local.contains(u)) {
            unit..unit + 1
        } else {
            0..0
        };
        let query = self.nic.as_ref().and_then(|n| n.planes.radar);
        if hidden.is_empty() && query.is_none() {
            return None;
        }
        Some(crate::engine::nemochonk::cards::decode_stage_join::StepReaders { hidden, query })
    }

    pub(super) fn preparing_keys(&self) -> bool {
        self.preparing.is_some()
    }

    fn key_reader(nic: &mut Option<Nic>, lane: usize) -> Result<&mut OneLane, String> {
        let Some(nic) = nic.as_mut() else { return Err("missing prompt radar".into()) };
        if lane != 0 || nic.planes.live_keys.is_none() {
            return Err("prompt radar needs a live key view".into());
        }
        match &mut nic.readers {
            Readers::Single(t) => Ok(t),
            Readers::Many(_) => Err("prompt radar needs one lane".into()),
        }
    }

    // TODO(proof #1217): the previous tile is drained and the next tile
    // and its MTP prime write no trunk K row strictly before start.
    pub(super) fn beside_tile<R>(
        &mut self,
        b: &mut DirectStageBackend,
        lane: usize,
        start: u64,
        run: impl FnOnce(&mut DirectStageBackend) -> Result<R, String>,
    ) -> Result<R, String> {
        let reader = Self::key_reader(&mut self.nic, lane)?;
        {
            let mut guard = b.shared.lock().map_err(|_| "session poisoned")?;
            let session = &mut guard.as_mut().ok_or("closed session")?.session;
            reader.before_tile(session, start)?;
        }
        // Never hold the session lock across a tile. The scoped read joins
        // on both success and failure before any restore or lane retirement.
        reader.tile(|| run(b))?
    }

    pub(super) fn active(&self, lane: usize) -> bool {
        self.lanes
            .get(lane)
            .and_then(Option::as_ref)
            .is_some_and(|r| {
                r.writer.is_some()
                    || (r.tapped
                        && (self.nic.is_some()
                            || self.share.as_ref().is_some_and(|s| {
                                s.observe || s.probe.is_some_and(|u| s.local.contains(&u))
                            })))
            })
    }

    // Only the outer request owns the proposed rows. A fragmented step may
    // append several segments but a second step must wait for Commit or End.
    pub(super) fn check_proposal(&self, lane: usize, pos: u64) -> Result<(), String> {
        if let Some(r) = self.lanes.get(lane).and_then(Option::as_ref).filter(|r| r.tapped || r.writer.is_some()) {
            if r.pos != pos || !r.hidden.is_empty() || !r.query.is_empty() {
                return Err("observation proposal overlaps an unresolved step".into());
            }
        }
        Ok(())
    }

    pub(super) fn wants(&self, lane: usize, unit: usize) -> bool {
        self.lanes[lane].as_ref().is_some_and(|r| {
            r.writer
                .as_ref()
                .is_some_and(|w| w.local_blocks().contains(&unit))
                || (r.tapped && self.share.as_ref().is_some_and(|s| s.wants(unit)))
        })
    }

    pub(super) fn retain(&mut self, lane: usize, unit: usize, bytes: &[u8]) {
        if let Some(r) = &mut self.lanes[lane] {
            r.hidden.entry(unit).or_default().extend_from_slice(bytes);
        }
    }
    pub(super) fn query_unit(&self, lane: usize) -> Option<usize> {
        self.lanes.get(lane)?.as_ref().filter(|r| r.tapped)?;
        self.nic.as_ref()?.planes.radar
    }
    pub(super) fn radar(&self, lane: usize, unit: usize) -> bool {
        self.query_unit(lane) == Some(unit)
    }
    pub(super) fn query(&mut self, lane: usize, bytes: &[u8]) {
        if let Some(r) = &mut self.lanes[lane] {
            r.query.extend_from_slice(bytes);
        }
    }

    // TODO(proof #1217): only the active request may advance the lane's cursor.
    // Discard the entire proposal after each decision, including every rejected row.
    pub(super) fn process(
        &mut self,
        b: &mut DirectStageBackend,
        lane: usize,
        id: u64,
        event: Observation,
    ) -> Result<Vec<u8>, String> {
        let slot = self.lanes.get_mut(lane).ok_or("unknown observation lane")?;
        if matches!(event, Observation::Prefill) {
            if slot.is_some() || self.preparing.is_some() {
                return Err("duplicate radar preparation".into());
            }
            Self::key_reader(&mut self.nic, lane)?.start_key_prefill()?;
            self.preparing = Some(id);
            return Ok(vec![]);
        }
        let kept = if let Some(owner) = self.preparing {
            if owner != id || lane != 0 || slot.is_some() {
                return Err("stale radar preparation".into());
            }
            let reader = Self::key_reader(&mut self.nic, lane)?;
            let len = match &event {
                Observation::Begin { prompt, base: Some(_), .. } => prompt.len() as u64,
                Observation::End => 0,
                _ => return Err("invalid event during radar preparation".into()),
            };
            let kept = reader.finish_key_prefill(len)?;
            self.preparing = None;
            if matches!(event, Observation::End) {
                return Ok(vec![]);
            }
            kept
        } else {
            InPlace::default()
        };
        let shared = b.shared.clone();
        let session = || shared.lock().map_err(|_| "session poisoned");
        if let Observation::Begin {
            prompt,
            cached,
            base,
        } = event
        {
            if slot.is_some() || cached > prompt.len() as u64 {
                return Err("invalid observation start".into());
            }
            self.sequence += 1;
            let mut writer = if let Some(mut c) = self.capture.clone() {
                c.dir
                    .push(format!("request-{}-{id}-lane-{lane}", self.sequence));
                TapCaptureWriter::open_for_stage(
                    &c,
                    b.arena.rank,
                    b.arena.world_size,
                    b.arena.block_start,
                    b.arena.block_end,
                )?
            } else {
                None
            };
            if let Some(w) = &mut writer {
                w.begin_request(&prompt)?;
            }
            let tap = base.filter(|_| self.nic.is_some()).map(|base| {
                let t = InsightTap::for_job(id);
                t.set_base(base);
                t
            });
            let len = prompt.len();
            if let Some(nic) = self.nic.as_mut().filter(|_| tap.is_some()) {
                nic.mirror(b, lane, 0, len)?;
                match &mut nic.readers {
                    Readers::Single(t) => {
                        t.begin(tap.clone(), len, kept)?;
                        t.prefilled(len, cached);
                    }
                    Readers::Many(t) => {
                        let mut guard = session()?;
                        let s = &mut guard.as_mut().ok_or("closed session")?.session;
                        for e in [
                            LaneEvent::Begins {
                                lane,
                                tap: tap.as_ref(),
                                kept: 0,
                                prompt: len,
                                reused: cached as usize,
                            },
                            LaneEvent::Read { lane, rows: len },
                            LaneEvent::First { lane },
                        ] {
                            t.told(s, e, OWN);
                        }
                    }
                }
            }
            *slot = Some(Request {
                tapped: base.is_some(),
                id,
                pos: len as u64,
                tap,
                writer,
                hidden: BTreeMap::new(),
                query: vec![],
            });
            return Ok(vec![]);
        }
        let r = slot
            .as_mut()
            .filter(|r| r.id == id)
            .ok_or("stale observation request")?;
        let ending = matches!(event, Observation::End);
        let mut outgoing = vec![];
        match event {
            Observation::Commit {
                pos,
                inputs,
                outputs,
                layers,
            } => {
                let n = inputs.len();
                if pos != r.pos || n == 0 || n != outputs.len() {
                    return Err("invalid observation cursor".into());
                }
                if let Some(s) = self.share.as_ref().filter(|_| r.tapped) {
                    outgoing = s.exchange(n, &mut r.hidden, &layers)?;
                } else if !layers.is_empty() {
                    return Err("unsolicited observation layers".into());
                }
                if let Some(nic) = self.nic.as_mut().filter(|_| r.tap.is_some()) {
                    nic.mirror(b, lane, pos, n)?;
                    let mut guard = session()?;
                    nic.commit(
                        &mut guard.as_mut().ok_or("closed session")?.session,
                        lane,
                        r,
                        n,
                    )?;
                }
                r.capture(lane, b.spec.dim as usize, &inputs, &outputs)?;
                r.pos += n as u64;
                r.hidden.clear();
                r.query.clear();
            }
            Observation::End => {
                finish_request_writer(&mut r.writer)?;
                if let Some(nic) = self.nic.as_mut().filter(|_| r.tap.is_some()) {
                    match &mut nic.readers {
                        Readers::Single(t) => t.end()?,
                        Readers::Many(t) => t.told(
                            &mut session()?.as_mut().ok_or("closed session")?.session,
                            LaneEvent::Ends { lane },
                            OWN,
                        ),
                    }
                }
            }
            Observation::Begin { .. } | Observation::Prefill => unreachable!(),
        }
        let bytes = if r.tap.is_some() {
            r.frames()?
        } else {
            outgoing
        };
        if ending {
            *slot = None;
        }
        Ok(bytes)
    }

    pub(super) fn close(self) -> Result<(), String> {
        match self.nic.map(|nic| nic.readers) {
            Some(Readers::Single(mut t)) => t.close(),
            Some(Readers::Many(t)) => t.close(),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::cards::{pci::parse_pci_list, placement::plan_placement_in};

    #[test]
    fn step_readers_reject_an_unresolved_proposal_only_in_its_own_lane() {
        let mut obs = Observations {
            preparing: None,
            share: None, nic: None, capture: None, sequence: 0, hbm: 0,
            lanes: vec![None, Some(Request {
                tapped: true, id: 9, pos: 512, tap: None, writer: None,
                hidden: BTreeMap::new(), query: Vec::new(),
            })],
        };
        assert!(obs.check_proposal(1, 511).is_err());
        obs.check_proposal(1, 512).unwrap();
        obs.retain(1, 3, &[5, 6]);
        assert!(obs.check_proposal(1, 512).is_err());
        obs.check_proposal(0, 512).unwrap();
        obs.lanes[1].as_mut().unwrap().hidden.clear();
        obs.query(1, &[7, 8]);
        assert!(obs.check_proposal(1, 512).is_err());
        obs.lanes[1] = None;
        obs.check_proposal(1, 0).unwrap();
    }

    #[test]
    fn step_readers_stage_only_committed_rows_in_layer_order() {
        let base = g2cf_exec::arena::Arena::hbm(0x1001_6080_0000_0000, 1024).unwrap().backing();
        let layers = BTreeMap::from([(4, base.subspan(0, 128).unwrap()), (10, base.subspan(128, 128).unwrap())]);
        let query = base.subspan(256, 256).unwrap();
        let mut r = Request {
            tapped: true, id: 7, pos: 1024, tap: None, writer: None,
            hidden: BTreeMap::from([
                (10, [[3; 128], [4; 128], [255; 128]].concat()),
                (4, [[1; 128], [2; 128], [255; 128]].concat()),
            ]),
            query: [[5; 256], [6; 256], [255; 256]].concat(),
        };
        let mut row = [0; 512];
        for i in [0, 1] {
            r.stage_row(i, &layers, Some(query), &mut row).unwrap();
            assert_eq!(row[..128], [1 + i as u8; 128]);
            assert_eq!(row[128..256], [3 + i as u8; 128]);
            assert_eq!(row[256..], [5 + i as u8; 256]);
        }
        r.stage_row(1, &layers, None, &mut row[..256]).unwrap();
        r.stage_row(1, &BTreeMap::new(), Some(query), &mut row[..256]).unwrap();
        assert!(r.stage_row(1, &layers, Some(query), &mut row[..511]).is_err());
        assert!(r.stage_row(1, &layers, None, &mut row).is_err());
        assert!(r.stage_row(3, &layers, Some(query), &mut row).is_err());
        r.hidden.remove(&4);
        assert!(r.stage_row(0, &layers, Some(query), &mut row).is_err());
    }

    #[test]
    fn missing_or_unverified_reader_images_are_refused_before_open() {
        let missing = Path::new("missing-reader-images");
        assert!(verify_images(None, Some(missing))
            .unwrap_err()
            .contains("--direct-nic"));
        assert!(verify_images(Some(missing), None).is_err());
        assert!(verify_images(Some(missing), Some(missing)).is_err());
    }

    #[test]
    fn live_radar_needs_contiguous_bf16_and_every_padded_key() {
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let nano = reader_model(&spec).unwrap();
        for count in [1, 2, 5] {
            for (rows, live) in [(8192, true), (8193, false), (9088, false), (9089, true), (9216, true)] {
                let plan = DirectPlan::planned_lanes(
                    nano.clone(), rows, direct::Lanes { count, rows: 1 }, true, false, true,
                ).unwrap();
                let plain = sizes(&plan, KvCacheFormat::Bf16).unwrap();
                let packed = sizes(&plan, KvCacheFormat::Fp8Group128F32Scale).unwrap();
                let live = live && count == 1;
                assert_eq!(plain.live, live);
                assert!(!packed.live);
                assert_eq!(plain.key, rows.next_multiple_of(nano.kv_chunk) * KEY);
                assert_eq!(plain.key, packed.key);
                let saved = if live { plain.key * count } else { 0 };
                assert_eq!(packed.bytes - plain.bytes, saved);
                let workspace_for = |kv| workspace(Some(&plan), kv).unwrap().unwrap().bytes;
                assert_eq!(workspace_for(KvCacheFormat::Fp8Group128F32Scale)
                    - workspace_for(KvCacheFormat::Bf16), saved);
            }
        }
        let spec = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        for (rows, count, eligible) in [(8192, 1, true), (8193, 1, false), (8192, 2, false)] {
            let mut plan = DirectPlan::planned_lanes(
                reader_model(&spec).unwrap(), rows, direct::Lanes { count, rows: 1 },
                true, false, false,
            ).unwrap();
            let plain = sizes(&plan, KvCacheFormat::Bf16).unwrap();
            let packed = sizes(&plan, KvCacheFormat::Fp8Group128F32Scale).unwrap();
            assert_eq!(plain.live, eligible);
            assert!(!packed.live);
            assert_eq!(plain.key * if eligible { 2 } else { 1 }, packed.key);
            if count != 1 {
                assert!(plan.share_radar_keys().is_err());
            }
            if !eligible {
                assert_eq!(plain.bytes, packed.bytes);
                continue;
            }
            assert_eq!(packed.bytes - plain.bytes, 2 * rows * KEY);
            let whole = g2cf_exec::arena::Arena::hbm(0x1001_6080_0000_0000, packed.key).unwrap().backing();
            let one = whole.subspan(0, plain.key).unwrap();
            let blocks = |count| Blocks { count, row: KEY };
            let heads = blocks(spec.n_heads);
            assert!(plan.check_key_spans(&[(one, None)]).is_err());
            assert!(plan.reads([blocks(1), heads]).is_err());
            plan.share_radar_keys().unwrap();
            assert_eq!(plan.model().nkv, 2);
            assert_eq!(plan.key_groups(), 1);
            plan.reads([blocks(1), heads]).unwrap();
            assert!(plan.reads([blocks(2), heads]).is_err());
            assert!(plan.reads([blocks(1), blocks(spec.n_heads / 2)]).is_err());
            plan.check_key_spans(&[(one, None)]).unwrap();
            assert!(plan.check_key_spans(&[(whole, None)]).is_err());
            assert!(plan.check_key_spans(&[(one.subspan(0, plain.key - KEY).unwrap(), None)]).is_err());
        }
    }

    #[test]
    fn nano_readers_reserve_every_lane_on_the_owner() {
        assert_eq!(bytes(None, KvCacheFormat::Bf16).unwrap(), 0);
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let m = reader_model(&spec).unwrap();
        for count in [1, 4, 8, 16] {
            for (radar, probe, observe) in [
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (true, true, true),
            ] {
                let plan = DirectPlan::planned_lanes(
                    m.clone(),
                    32769,
                    direct::Lanes { count, rows: 1 },
                    radar,
                    probe,
                    observe,
                )
                .unwrap();
                let n = bytes(Some(&plan), KvCacheFormat::Bf16).unwrap();
                let hidden = m.hidden_stride * if observe { m.units } else { u64::from(probe) };
                let attention = if radar {
                    assert_eq!(plan.radar_unit(), m.default_radar_unit);
                    (33792 * count + m.gq) * KEY
                } else {
                    0
                };
                assert_eq!(
                    n,
                    plan.hbm_bytes().next_multiple_of(4096)
                        + (attention + hidden).next_multiple_of(4096)
                );
                let w = workspace(Some(&plan), KvCacheFormat::Bf16).unwrap().unwrap();
                assert_eq!((w.block, w.bytes), (reader_unit(&plan), n));
            }
        }
    }

    #[test]
    fn step_readers_fit_the_bound_writing_area_after_the_packed_join_is_split_off() {
        use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageFormats};
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let ctx = 16_384;
        for lanes in [1, 2] {
            let plan = DirectPlan::planned_lanes(
                reader_model(&spec).unwrap(), ctx,
                direct::Lanes { count: lanes, rows: 1 }, true, false, true,
            ).unwrap();
            let w = workspace(Some(&plan), KvCacheFormat::Bf16).unwrap().unwrap();
            let state = spec.default_state_opts(ctx, lanes);
            let opts = SpecPlacementOpts {
                state, max_step_rows: 8, tile_rows: 64, prefix_slots: 0,
                include_vision: false, include_mtp: false, kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            };
            for vars in [
                FormatVars::default(),
                FormatVars { moe_v2: Some("1"), ..Default::default() },
                FormatVars { lbf16_trunk: Some("1"), ..Default::default() },
            ] {
                let formats = StageFormats::resolve(&spec, vars).unwrap();
                let cards = parse_pci_list("01:00.0").unwrap().into_iter().map(CardBudget::test_hl225).collect();
                let req = PlacementRequest::from_spec_with_formats(&spec, opts, cards, &formats).unwrap();
                let split = plan_placement_in(&req, Some(w), None).unwrap();
                let stage = &split.stages[0];
                let arena = StageArenaPlan::plan_with_formats(&spec, &split, stage, state, 64, 2, 8, &formats).unwrap();
                let backing = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, arena.total_hbm_bytes)
                    .unwrap().backing();
                let unit = plan.radar_unit().unwrap() as usize;
                let size = sizes(&plan, KvCacheFormat::Bf16).unwrap();
                assert_eq!(size.live, lanes == 1);
                let mut bound = Vec::new();
                for lane in 0..lanes as usize {
                    let span = Nic::live_span(&plan, &arena, backing, lane, unit, size.key).unwrap();
                    assert_eq!(span.bytes(), size.key);
                    bound.push((span, None));
                }
                plan.check_key_spans(&bound).unwrap();
                for pair in bound.windows(2) {
                    assert!(pair[0].0.address() + size.key <= pair[1].0.address());
                }
                assert!(Nic::live_span(&plan, &arena, backing, lanes as usize, unit, size.key).is_err());
                assert!(Nic::live_span(&plan, &arena, backing, 0, unit, size.key + KEY).is_err());
                let kept = req.residual.bytes_for_rows(8).unwrap() * spec.blocks.len() as u64 + w.owner_row_bytes * 8;
                let mut ordinary = req.blocks.iter().map(|b| b.bytes.step_scratch).max().unwrap()
                    .max(req.final_head.step_scratch);
                let area = if lanes == 1 {
                    assert!(arena.step_mem.is_none());
                    ordinary -= arena.packed_join.map_or(0, |s| s.bytes);
                    arena.scratch
                } else {
                    arena.step_mem.as_ref().unwrap().scratch
                };
                assert!(area.bytes >= ordinary.max(16 << 20) + kept);
                assert_eq!(arena.packed_join.is_some(), formats.lbf16_trunk);
            }
        }
    }

    #[test]
    fn flash_only_charges_the_stage_holding_the_reader_layer() {
        let spec = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        for ctx in [262144, 524288, 1048576] {
            let plan = DirectPlan::planned_lanes(
                reader_model(&spec).unwrap(),
                ctx,
                direct::Lanes { count: 1, rows: 1 },
                true,
                true,
                true,
            )
            .unwrap();
            let w = workspace(Some(&plan), KvCacheFormat::Bf16).unwrap().unwrap();
            let model = plan.model();
            assert_eq!(model.nkv * model.gq, spec.n_heads);
            assert_eq!(model.nkv, 2);
            let mirrored = workspace(Some(&plan), KvCacheFormat::Fp8Group128F32Scale).unwrap().unwrap();
            assert_eq!(mirrored.bytes - w.bytes, ctx * KEY * model.nkv);
            let cards = parse_pci_list("01:00.0,02:00.0,03:00.0,04:00.0")
                .unwrap()
                .into_iter()
                .map(CardBudget::test_hl225)
                .collect();
            let req = PlacementRequest::from_spec(
                &spec,
                SpecPlacementOpts {
                    state: spec.default_state_opts(ctx, 1),
                    max_step_rows: 8,
                    tile_rows: 1024,
                    prefix_slots: 0,
                    include_vision: true,
                    include_mtp: true,
                    kernel_code_bytes_per_card: 16 << 20,
                    border_buffers: 2,
                },
                cards,
            )
            .unwrap();
            let split = plan_placement_in(&req, Some(w), None).unwrap();
            LayerShare::validate_split(&plan, &split).unwrap();
            let mut mismatch = split.clone();
            mismatch.stages[0].step_rows += 1;
            assert!(LayerShare::validate_split(&plan, &mismatch).is_err());
            let mut recovered = 0;
            for stage in &split.stages {
                let base = req.cards[stage.rank].session_reserve_bytes;
                let owns = (stage.block_start..stage.block_end).contains(&w.block);
                assert_eq!(
                    stage.session_reserve_bytes,
                    base + if owns { w.bytes } else { 0 }
                );
                recovered += base + w.bytes - stage.session_reserve_bytes;
                assert!(stage.fits());
            }
            assert_eq!(recovered, 3 * w.bytes);
            eprintln!("ctx={ctx} recovered per peer {} bytes", w.bytes);
            for bad in [
                BlockWorkspace {
                    block: spec.blocks.len(),
                    ..w
                },
                BlockWorkspace {
                    bytes: u64::MAX,
                    ..w
                },
                BlockWorkspace { bytes: 0, ..w },
            ] {
                assert!(plan_placement_in(&req, Some(bad), None).is_err());
            }
        }
    }

    #[test]
    fn radar_replicas_match_every_key_across_chunk_boundaries() {
        let chunk = crate::nic::layout::DEF_CHUNK_POS;
        for groups in [1, 2, 4] {
            let mut copies = vec![];
            mirror_rows(chunk - 2, 5, groups, |offset, range| {
                copies.push((
                    offset / KEY,
                    range.start as u64 / KEY,
                    range.len() as u64 / KEY,
                ));
                Ok(())
            })
            .unwrap();
            for g in 0..groups {
                assert_eq!(copies[g as usize], ((g + 1) * chunk - 2, 0, 2));
                assert_eq!(copies[(g + groups) as usize], ((groups + g) * chunk, 2, 3));
            }
        }
    }

    #[test]
    fn peer_taps_use_bounded_host_frames_only_for_selected_layers() {
        for rank in 0..4 {
            let mut s = LayerShare::fixture(rank, 4);
            assert_eq!(
                s.payload_bytes(32).unwrap(),
                if rank == 2 { 36 * 36 } else { 12 * 36 }
            );
            assert!(s.payload_bytes(usize::MAX).is_err());
            assert!(s
                .payload_bytes(crate::engine::multi_card::worker::OBSERVATION_BYTES)
                .is_err());
            s.observe = false;
            assert_eq!(s.payload_bytes(32).unwrap(), 0);
            s.probe = Some(12);
            assert_eq!(
                s.payload_bytes(32).unwrap(),
                if matches!(rank, 1 | 2) { 36 } else { 0 }
            );
        }
    }

    #[test]
    fn only_globally_ordered_committed_layers_reach_the_reader() {
        let mut planes = BTreeMap::new();
        let mut all = vec![];
        for rank in [0, 1, 3] {
            let s = LayerShare::fixture(rank, 4);
            let mut proposed = BTreeMap::new();
            for u in s.local.clone() {
                proposed.insert(u, [vec![u as u8; 32], vec![255; 32]].concat());
            }
            assert!(s.exchange(5, &mut proposed, &[]).is_err());
            all.extend(s.exchange(2, &mut proposed, &[]).unwrap());
        }
        let s = LayerShare::fixture(2, 4);
        assert_eq!(all.len(), 36 * 36);
        for malformed in [
            &all[..all.len() - 1],
            &all[36..],
            &[all.clone(), vec![1]].concat()[..],
        ] {
            assert!(s.exchange(2, &mut BTreeMap::new(), malformed).is_err());
        }
        s.exchange(2, &mut planes, &all).unwrap();
        assert_eq!(planes.len(), 36);
        for (u, data) in &planes {
            assert!(!s.local.contains(u));
            assert_eq!(data, &vec![*u as u8; 32]);
        }
        assert!(s.exchange(2, &mut planes, &all).is_err());
    }

    #[test]
    fn capture_only_writes_the_committed_prefix_to_each_request_and_rank() {
        let root = std::env::temp_dir().join(crate::observatory::new_id());
        for world in [1, 4] {
            for lane in 0..16 {
                for rank in 0..world {
                    let tag = (lane * 4 + rank) as u8;
                    let cfg = TapCaptureConfig {
                        dir: root.join(format!("{world}-{lane}")),
                        block_indices: (0..world).collect(),
                        hidden_dim: 2,
                        n_kv_heads: 1,
                        gq: 16,
                        head_dim: 256,
                        kv_elem_bytes: 1,
                    };
                    let mut writer =
                        TapCaptureWriter::open_for_stage(&cfg, rank, world, rank, rank + 1)
                            .unwrap()
                            .unwrap();
                    writer.begin_request(&[2, 3]).unwrap();
                    let mut r = Request {
                        tapped: false,
                        id: lane as u64,
                        pos: 2,
                        tap: None,
                        writer: Some(writer),
                        hidden: BTreeMap::from([(rank, [vec![tag; 8], vec![255; 8]].concat())]),
                        query: vec![],
                    };
                    r.capture(lane, 2, &[7, 8], &[8, 9]).unwrap();
                    finish_request_writer(&mut r.writer).unwrap();
                    let w = r.writer.unwrap();
                    let data = std::fs::read(w.path()).unwrap();
                    assert_eq!(&data[data.len() - 8..], b"\x03\0\0\0\0\0\0\0");
                    let body = &data[..data.len() - 8];
                    assert_eq!(&body[body.len() - 8..], &[tag; 8]);
                    assert_eq!(
                        u32::from_le_bytes(
                            body[body.len() - 12..body.len() - 8].try_into().unwrap()
                        ),
                        8
                    );
                }
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}

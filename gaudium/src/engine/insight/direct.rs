//! Radar, Mind Reader and the optional observer share one leased DAG owner.
//!
//! Every view is a named, drained tensor of the current step. A producer
//! preserves the planes and the committed KV prefix through staging.
//! Only the summary update reads live keys. Scores and probes can use
//! independent private row copies while the model computes the next step.
//! The observer samples retained HBM asynchronously and drains at request end.
pub(crate) mod capture;
pub(crate) mod decode_capture;
pub(crate) mod stock;
pub(crate) mod lanes;
pub(crate) mod link;
pub(crate) mod observer;
pub(crate) mod profile;
pub(crate) mod source;
pub(crate) use profile::VerifiedArcs;
pub(crate) use source::{workspace_bytes, Blocks, OneLane, Step, TapSource, Taps};

use super::{
    fw, kv_cache, options, probes as probe_files, selftest, v, Cores, KeyCache, ProbeAsk, ProbeSet,
    ProbeSetup, RadarGeometry, RadarPick, RadarSetup, SteerAsk, TapModel,
};
use crate::engine::direct_close::both;
use crate::nic::{
    cores::DirectLink,
    insight::{InsightTap, Item, ProbeFrame, RadarFrame},
    twin::RadarShape,
    wire,
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::{
    os::raw::c_int,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) type View = (ResidentBuffer, Span);

/// One lane's (or the prompt staging's) bound key cache views: key rows, plus per-row BF16 step
/// scales when keys are packed 8-bit (`TapModel::kstep_name.is_some()`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct KeyViews {
    pub(crate) rows: View,
    pub(crate) steps: Option<View>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TapNames {
    pub(crate) query: Option<String>,
    pub(crate) kcache: Option<String>,
    pub(crate) kstep: Option<String>,
    pub(crate) hidden: Option<String>,
}

/// The rows belong to a single lane, in the order delivered to the caller.
/// valid counts final KV positions, excluding rejected or future rows.
pub(crate) struct DirectStep<'a> {
    pub(crate) lane: usize,
    pub(crate) valid: u64,
    pub(crate) trows: u64,
    pub(crate) rows: &'a [u32],
    pub(crate) query: Option<View>,
    pub(crate) hidden: Option<View>,
}

/// The lanes of a load, and the rows of its largest step: of all of them together, or of one alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lanes {
    pub(crate) count: u64,
    pub(crate) rows: u64,
}

impl Lanes {
    pub(crate) const ONE: Self = Self { count: 1, rows: fw::MAX_STEP_ROWS };
}

#[derive(Debug)]
pub(crate) struct DirectPlan {
    model: TapModel,
    max_ctx: u64,
    lanes: u64,
    names: TapNames,
    observe: bool,
    radar: Option<RadarPick>,
    probes: Option<Arc<ProbeSet>>,
    calibration: Option<Calibration>,
    layout: Layout,
    /// Planned HBM staging bytes for observatory gather (dense cells or routed `L{l}_rid`).
    /// Zero when `--observatory` is off; allocated once at bind time, never during decode.
    cells_bytes: u64,
}

/// A load whose probes are still to make. It keeps the calibration unit's
/// rows as a probed load keeps its layer's, and reserves what the largest
/// probe set of this model would take, so the load that follows fits.
#[derive(Debug, Clone)]
struct Calibration {
    unit: u64,
    /// Where this load writes its committed rows (`None`: a plan only).
    file: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Layout {
    query_row: u64,
    hidden_row: u64,
    weights: u64,
    staging: u64,
    /// What `staging` holds with several lanes (one has a single place, free again once it is read).
    ring: Option<lanes::Ring>,
    /// With several lanes and the observatory: where the lines it reads of a step lie, and their bytes.
    lines: Option<[u64; 2]>,
    bytes: u64,
}

impl Layout {
    // TODO(rusty-bends-overhaul): Summary, probe and staging intervals
    // are disjoint. The alternative placement fits a single ARC window.
    fn new(
        model: &TapModel,
        radar: Option<RadarPick>,
        radar_caps: u32,
        // probes and the values of each: a file's, or the most a calibration may write
        probes: Option<(u64, u64)>,
        lanes: Lanes,
        observe: bool,
    ) -> Result<Self, String> {
        let (summary, query_row) = if let Some(pick) = radar {
            super::radar_reads(model, radar_caps)?;
            let row = v::rd_row_bytes(model.nkv, model.dh, fw::EXP_PAD);
            (
                pick.cap() * row,
                model.nkv * model.gq * model.dh * kv_cache::elem_bytes(model.kv_dtype),
            )
        } else {
            (0, 0)
        };
        let (weight_bytes, hidden_row) = match probes {
            Some((count, hidden)) => (hidden * count, model.hidden_stride),
            None => (0, 0),
        };
        let weights = summary.next_multiple_of(CACHE_LINE);
        let staging = weights + weight_bytes.next_multiple_of(CACHE_LINE);
        let several = lanes.count > 1;
        let most = fw::WIN_SPAN / 2;
        let watched = if several && observe { observer::lanes::place_bytes(lanes) } else { 0 };
        let ring = if several && (query_row, hidden_row) != (0, 0) {
            let room = most.saturating_sub(staging + watched + CACHE_LINE);
            Some(lanes::Ring::new(lanes, query_row, hidden_row, room).ok_or("invalid Direct NIC workspace")?)
        } else {
            None
        };
        let copies = match ring {
            Some(ring) => ring.bytes(),
            None if several => Some(0),
            None => query_row.max(hidden_row).checked_mul(lanes.rows),
        };
        let end = copies.and_then(|n| staging.checked_add(n)).and_then(|n| n.checked_next_multiple_of(CACHE_LINE));
        // TODO(rusty-bends-overhaul): the observatory's lines are behind every other byte of the workspace.
        let lines = end.filter(|_| several && observe).map(|at| [at, watched]);
        let bytes = end
            .and_then(|n| n.checked_add(lines.map_or(0, |l| l[1])))
            .filter(|&n| n > staging && n <= most)
            .ok_or("invalid Direct NIC workspace")?;
        Ok(Self {
            query_row,
            hidden_row,
            weights,
            staging,
            ring,
            lines,
            bytes,
        })
    }

    fn window(self, allocation: Span) -> Result<Span, String> {
        if !wire::in_device_range(allocation.address(), allocation.bytes())
            || !allocation.address().is_multiple_of(CACHE_LINE)
            || allocation.bytes() != v::nc_window_room(self.bytes)
        {
            return Err("invalid Direct NIC allocation".into());
        }
        let addr = v::nc_window_place(allocation.address(), self.bytes, fw::WIN_SPAN);
        if !v::nc_in_window(addr, self.bytes, fw::WIN_SPAN) {
            return Err("Direct NIC allocation crossed an ARC window".into());
        }
        allocation
            .subspan(addr - allocation.address(), self.bytes)
            .map_err(|e| e.to_string())
    }
}

impl DirectPlan {
    /// Use the same active model and feature decisions as Wave. The caller
    /// must also enforce the backend's profile, schedule and lease policy.
    #[cfg(test)]
    pub(crate) fn new(
        model: TapModel,
        max_ctx: u64,
        lanes: u64,
        probes_file: Option<&Path>,
    ) -> Result<Option<Self>, String> {
        let lanes = Lanes { count: lanes, ..Lanes::ONE };
        Self::for_lanes(model, max_ctx, lanes, probes_file)
    }

    /// The same for a load whose largest step is known.
    pub(crate) fn for_lanes(
        model: TapModel,
        max_ctx: u64,
        lanes: Lanes,
        probes_file: Option<&Path>,
    ) -> Result<Option<Self>, String> {
        Self::select(model, max_ctx, lanes, probes_file, false)
    }

    /// A family that handles GDMTAPS1 itself can also run the shared readers.
    pub(crate) fn select(
        model: TapModel, max_ctx: u64, lanes: Lanes, probes_file: Option<&Path>, captures: bool,
    ) -> Result<Option<Self>, String> {
        let o = options::get();
        if o.watchdog || o.recorder || (!captures && o.capture_dir.is_some()) {
            return Err(
                "Direct NIC taps support only context radar, mind reader and observatory".into(),
            );
        }
        // Manual steering runs on the TPC kernel without requiring a NIC core; only radar,
        // probes and observatory open Direct NIC taps here.
        if !o.radar && !o.asks_probes() && !o.observatory {
            return Ok(None);
        }
        let radar_caps = if o.radar { profile::current_radar_caps() } else { 0 };
        Self::select_with_caps(model, max_ctx, lanes, probes_file, captures, radar_caps)
    }

    pub(crate) fn select_with_caps(
        model: TapModel,
        max_ctx: u64,
        lanes: Lanes,
        probes_file: Option<&Path>,
        captures: bool,
        radar_caps: u32,
    ) -> Result<Option<Self>, String> {
        let o = options::get();
        if o.watchdog || o.recorder || (!captures && o.capture_dir.is_some()) {
            return Err(
                "Direct NIC taps support only context radar, mind reader and observatory".into(),
            );
        }
        let observe = o.observatory;
        if !o.radar && !o.asks_probes() && !observe {
            return Ok(None);
        }
        if !(1..=fw::MAX_CHUNKS).contains(&lanes.count)
            || !(1..=u32::MAX as u64).contains(&max_ctx)
            || !(1..=u32::MAX as u64).contains(&model.kv_chunk)
        {
            return Err("invalid Direct NIC lane or context geometry".into());
        }
        // A model that makes its own probes has none to read yet.
        let ask = match probes_file {
            Some(path) if probe_files::pending(path) => ProbeAsk::Calibrate,
            file => ProbeAsk::File(file),
        };
        let cores = Cores { radar_caps, ..Cores::all() };
        // A separately owned capture has its own lane and tensor contract.
        let readers;
        let o = if captures && o.capture_dir.is_some() {
            readers = options::Options { capture_dir: None, capture_tensors: vec![], ..o.clone() };
            &readers
        } else { o };
        let (radar, probes, unit) =
            match super::want_with(o, &model, max_ctx, lanes.count, cores, ask, SteerAsk::Kernel)? {
                Some(w) => (w.radar, w.probes, w.calibrate),
                None if observe => (None, None, None),
                None => return Ok(None),
            };
        let calibration = unit.map(|unit| Calibration {
            unit,
            file: probes_file
                .filter(|p| probe_files::capture_request(p))
                .map(Path::to_path_buf),
        });
        Self::from_selection(model, max_ctx, lanes, radar, radar_caps, probes, calibration, observe)
            .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_selection(
        model: TapModel,
        max_ctx: u64,
        lanes: Lanes,
        radar: Option<RadarPick>,
        radar_caps: u32,
        probes: Option<Arc<ProbeSet>>,
        calibration: Option<Calibration>,
        observe: bool,
    ) -> Result<Self, String> {
        if probes.is_some() && calibration.is_some() {
            return Err("a Direct load reads probes or calibrates them, not both".into());
        }
        let unit = probes
            .as_ref()
            .map(|p| p.layer)
            .or(calibration.as_ref().map(|c| c.unit));
        let names = TapNames {
            query: radar.map(|r| (model.query_name)(r.unit)),
            kcache: radar.map(|r| (model.kcache_name)(r.unit)),
            kstep: radar.and_then(|r| model.kstep_name.map(|f| f(r.unit))),
            hidden: unit.map(|u| (model.hidden_name)(u)),
        };
        // TODO(rusty-bends-overhaul): a calibrating load reserves at least
        // the workspace of any probe set its calibration can write.
        let shape = probes
            .as_ref()
            .map(|p| (p.probes.len() as u64, p.hidden))
            .or(calibration.as_ref().map(|_| (fw::MAX_PROBES, model.hidden)));
        let layout = if lanes.count == 1 && observe && radar.is_none() && shape.is_none() {
            Layout::default() // The observer of one lane reads retained planes in place.
        } else {
            Layout::new(&model, radar, radar_caps, shape, lanes, observe)?
        };
        // TODO(rusty-bends-overhaul): every byte allocated by the observer staging buffer is
        // counted in `DirectPlan::hbm_bytes()` before launch and never allocated during decode.
        let cells_bytes = if observe && model.hidden_bf16 {
            observer::gather::staging_bytes(model.units, model.hidden)
                .ok_or("Direct observatory staging overflow")?
        } else {
            0
        };
        Ok(Self {
            model,
            max_ctx,
            lanes: lanes.count,
            names,
            observe,
            radar,
            probes,
            calibration,
            layout,
            cells_bytes,
        })
    }

    /// A plan as a load with these features would make it, for an owner's
    /// own geometry tests: no process option or probe file is read.
    #[cfg(test)]
    pub(crate) fn planned(
        model: TapModel,
        max_ctx: u64,
        radar: bool,
        hidden: bool,
        observe: bool,
    ) -> Result<Self, String> {
        Self::planned_lanes(model, max_ctx, Lanes::ONE, radar, hidden, observe)
    }

    #[cfg(test)]
    pub(crate) fn planned_lanes(
        model: TapModel,
        max_ctx: u64,
        lanes: Lanes,
        radar: bool,
        hidden: bool,
        observe: bool,
    ) -> Result<Self, String> {
        Self::planned_lanes_with_caps(model, max_ctx, lanes, radar, 0, hidden, observe)
    }

    #[cfg(test)]
    pub(crate) fn planned_lanes_with_caps(
        model: TapModel,
        max_ctx: u64,
        lanes: Lanes,
        radar: bool,
        radar_caps: u32,
        hidden: bool,
        observe: bool,
    ) -> Result<Self, String> {
        let radar = radar
            .then(|| super::radar_shape(&model, max_ctx, lanes.count, radar_caps))
            .transpose()?;
        let calibration = hidden.then(|| Calibration {
            unit: super::calibration_unit(model.units),
            file: None,
        });
        Self::from_selection(model, max_ctx, lanes, radar, radar_caps, None, calibration, observe)
    }

    /// Radar firmware capabilities (`fw::CAP_RADAR_*`) required by this plan's chosen chunk size
    /// and key cache layout.
    pub(crate) fn required_radar_caps(&self) -> u32 {
        let Some(pick) = self.radar else {
            return 0;
        };
        let mut caps = 0;
        if pick.chunk_tokens > fw::DEF_CHUNK_POS {
            caps |= fw::CAP_RADAR_WIDE;
        }
        if self.model.kstep_name.is_some() {
            caps |= fw::CAP_RADAR_PACKED;
        }
        caps
    }

    pub(crate) fn observes(&self) -> bool {
        self.observe
    }

    /// The options that asked for what this plan reads.
    fn asked(&self) -> Vec<&'static str> {
        let probes = self.probes.is_some() || self.calibration.is_some();
        [(self.radar.is_some(), "--context-radar"), (probes, "--mind-reader"), (self.observe, "--observatory")]
            .into_iter()
            .filter_map(|(on, option)| on.then_some(option))
            .collect()
    }

    /// Whether the observatory reads the steps of several lanes: it copies a row of every layer at once.
    pub(crate) fn observes_lanes(&self) -> bool {
        self.layout.lines.is_some()
    }

    /// The description this plan was made for.
    pub(crate) fn model(&self) -> &TapModel {
        &self.model
    }

    pub(crate) fn lanes(&self) -> u64 {
        self.lanes
    }

    pub(crate) fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// The attention unit whose queries and keys Radar reads, if it runs.
    pub(crate) fn radar_unit(&self) -> Option<u64> {
        self.radar.map(|r| r.unit)
    }

    /// The unit whose output rows the probes read, if they run, or the
    /// one a calibrating load keeps for them.
    pub(crate) fn probe_unit(&self) -> Option<u64> {
        self.probes
            .as_ref()
            .map(|p| p.layer)
            .or(self.calibration.as_ref().map(|c| c.unit))
    }

    /// Bytes of one step row of the query block and of the hidden plane
    /// (zero for a plane no reader takes).
    pub(crate) fn row_bytes(&self) -> (u64, u64) {
        (self.layout.query_row, self.layout.hidden_row)
    }

    #[cfg(test)]
    pub(crate) fn names(&self) -> &TapNames {
        &self.names
    }

    /// ARC-windowed HBM workspace for radar, probes and multi-lane observer cache lines.
    pub(crate) fn workspace_hbm_bytes(&self) -> u64 {
        if self.layout.bytes == 0 {
            0
        } else {
            v::nc_window_room(self.layout.bytes)
        }
    }

    /// Planned HBM staging bytes for observatory cell/route gathers (zero when off).
    pub(crate) fn cells_hbm_bytes(&self) -> u64 {
        self.cells_bytes
    }

    pub(crate) fn hbm_bytes(&self) -> u64 {
        self.workspace_hbm_bytes() + self.cells_bytes
    }

    /// Worst-case command pages taken by this plan's observatory copy and gather programs
    /// (zero when `--observatory` is off), for a family that bills its pages and whose shared steps
    /// take every lane. (Inkling 2 bills none: it prepares its steps in what is free. Its lanes share
    /// more kinds of steps, whose copies take more than this: 714 pages with four lanes.)
    // TODO(rusty-bends-overhaul): `command_pages` is zero when `!self.observe` and, for steps that
    // every lane takes, never below the command pages prepared by `SingleGather` or `LaneObserver`.
    pub(crate) fn command_pages(&self) -> usize {
        if !self.observe {
            return 0;
        }
        let layers = self.model.units as usize;
        if self.lanes <= 1 {
            if self.model.hidden_bf16 {
                // SingleGather prepares up to 2 banks (odd/even), at most 1 page per layer.
                2 * layers
            } else {
                // Routed 1-lane reads directly via NIC OBS_ROUTES without gather DAGs.
                0
            }
        } else {
            // Multi-lane Copies (first cache line of every layer across active step kinds) plus
            // LaneGather (shared routes or up to 8-lane dense cells); 1 page per layer per kind.
            let copies = 4 * layers;
            let gather = if self.model.hidden_bf16 {
                (self.lanes as usize).min(8) * layers
            } else {
                0
            };
            copies + gather
        }
    }

    /// `keys`: those of each lane, and behind those of several lanes the
    /// ones their prompts are read in, if there are any.
    // TODO(rusty-bends-overhaul): Each lane owns a complete, disjoint
    // cache for this layer, including the padding of its last KV chunk.
    #[cfg(test)]
    pub(crate) fn check_keys(&self, keys: &[Span]) -> Result<(), String> {
        let pairs: Vec<(Span, Option<Span>)> = keys.iter().map(|&s| (s, None)).collect();
        self.check_key_spans(&pairs)
    }

    /// Like [`Self::check_keys`], carrying the optional per-row BF16 step scale span for packed
    /// 8-bit key rows (`TapModel::kstep_name.is_some()`).
    // TODO(rusty-bends-overhaul): Every key-row span and packed step-scale span is 4-byte aligned,
    // inside device range, sized for the chunk-rounded context, and pairwise disjoint.
    pub(crate) fn check_key_spans(&self, keys: &[(Span, Option<Span>)]) -> Result<(), String> {
        let count = if self.radar.is_some() { self.lanes } else { 0 };
        let staging = u64::from(count > 1);
        if !(count..=count + staging).contains(&(keys.len() as u64)) {
            return Err("wrong Direct NIC key-cache count".into());
        }
        let m = &self.model;
        let packed = m.kstep_name.is_some();
        let positions = self.max_ctx.next_multiple_of(m.kv_chunk);
        let key_elem = if packed { 1 } else { kv_cache::elem_bytes(m.kv_dtype) };
        let row_bytes = positions * m.nkv * m.dh * key_elem;
        let step_bytes = positions * m.nkv * 2;
        let mut seen: Vec<Span> = Vec::with_capacity(keys.len() * if packed { 2 } else { 1 });
        let mut check_span = |span: Span, want: u64, what: &str, i: usize| -> Result<(), String> {
            if !wire::in_device_range(span.address(), span.bytes())
                || span.bytes() != want
                || !span.address().is_multiple_of(4)
                || seen.iter().any(|&other| other.overlaps(span))
            {
                return Err(format!("invalid Direct NIC {what} {i} of {count} lanes"));
            }
            seen.push(span);
            Ok(())
        };
        for (i, &(rows, steps)) in keys.iter().enumerate() {
            check_span(rows, row_bytes, "key cache", i)?;
            match (packed, steps) {
                (true, Some(step_span)) => check_span(step_span, step_bytes, "key step cache", i)?,
                (true, None) => {
                    return Err(format!("missing Direct NIC packed key steps {i} of {count} lanes"));
                }
                (false, Some(_)) => {
                    return Err(format!("unexpected Direct NIC packed key steps {i} of {count} lanes"));
                }
                (false, None) => {}
            }
        }
        Ok(())
    }

    /// The readers of this plan are the ones discovery verified, and every
    /// lane's keys are memory of `session`. Returns the open accelerator.
    fn admit(
        &self,
        session: &DagSession,
        verified: &VerifiedArcs,
        keys: &[KeyViews],
        observes: bool,
    ) -> Result<c_int, String> {
        verified.take(
            self.radar.is_some(),
            self.required_radar_caps(),
            self.probes.is_some(),
            observes,
        )?;
        let spans: Vec<(Span, Option<Span>)> = keys
            .iter()
            .map(|k| (k.rows.1, k.steps.map(|s| s.1)))
            .collect();
        self.check_key_spans(&spans)?;
        let segments = session.hbm_segments();
        for k in keys {
            for (allocation, span) in std::iter::once(k.rows).chain(k.steps) {
                if !allocation.span().contains(span) || !segments.iter().any(|s| s.contains(span)) {
                    return Err("Direct NIC key cache is outside the owner".into());
                }
            }
        }
        crate::synapse::flight_recorder::find_device_fd()
            .ok_or_else(|| "Direct NIC taps require exactly one open accelerator".into())
    }

    /// Allocates the workspace and uploads the probes' weights.
    fn place(&self, session: &mut DagSession, keys: &[KeyViews]) -> Result<Placed, String> {
        let buffer = session
            .alloc_hbm(self.workspace_hbm_bytes())
            .map_err(|e| e.to_string())?;
        let window = self.layout.window(buffer.span())?;
        if keys.iter().any(|k| {
            k.rows.1.overlaps(buffer.span())
                || k.steps.is_some_and(|s| s.1.overlaps(buffer.span()))
        }) {
            return Err("Direct NIC key cache aliases workspace".into());
        }
        let offset = window.address() - buffer.address();
        let mut caches = keys.iter().map(|k| KeyCache {
            rows: (k.rows.1.address(), k.rows.1.bytes()),
            steps: k.steps.map(|(_, s)| (s.address(), s.bytes())),
        });
        let kcaches = caches.by_ref().take(self.lanes as usize).collect();
        let radar = self.radar.map(|pick| RadarGeometry {
            layer: pick.unit,
            setup: RadarSetup {
                shape: super::core_shape(&self.model, pick.chunk_tokens),
                cap: pick.cap(),
                sum_addr: window.address(),
            },
            chunk_tokens: pick.chunk_tokens,
            kv_chunk: self.model.kv_chunk,
            kcaches,
            staging: caches.next(),
        });
        let probes = if let Some(set) = &self.probes {
            let setup = ProbeSetup {
                probes: set.probes.len() as u64,
                hidden: set.hidden,
                x_base: set.x_base,
                w_addr: window.address() + self.layout.weights,
            };
            let weights = set.weight_bytes();
            if weights.len() as u64 != setup.w_bytes()
                || setup.w_bytes() > self.layout.staging - self.layout.weights
            {
                return Err("Direct NIC probe weights do not fit".into());
            }
            session
                .upload_range(buffer, offset + self.layout.weights, &weights)
                .map_err(|e| e.to_string())?;
            Some((setup, Arc::clone(set)))
        } else {
            None
        };
        let lines = self.layout.lines.map(|[at, bytes]| window.subspan(at, bytes)).transpose();
        Ok(Placed {
            radar,
            probes,
            lines: lines.map_err(|e| e.to_string())?.map(|span| (buffer, span)),
            workspace: Workspace {
                buffer,
                offset: offset + self.layout.staging,
                bytes: self.layout.lines.map_or(self.layout.bytes, |l| l[0]) - self.layout.staging,
            },
        })
    }

    fn report(&self, workspace: &Workspace) {
        eprintln!(
            "[gaudium] Direct-SCAL NIC configured for radar={:?} probes={:?}, {} lanes, {} bytes",
            self.names.query,
            self.names.hidden,
            self.lanes,
            workspace.buffer.bytes()
        );
    }

    /// After authenticated discovery, on the owning thread. One cache
    /// view per lane in lane order, or none for a probes-only plan.
    pub(crate) fn bind(
        self,
        session: &mut DagSession,
        verified: &VerifiedArcs,
        keys: &[KeyViews],
        source: Option<observer::Source>,
    ) -> Result<DirectTaps, String> {
        if source.is_some() != self.observe {
            return Err("missing or unexpected Direct observer binding".into());
        }
        if self.lanes != 1 {
            return Err("the readers of one lane were given several".into());
        }
        let fd = self.admit(session, verified, keys, source.is_some())?;
        let cells_bytes = self.cells_bytes;
        let observer = source.map(|src| src.open(session, fd, cells_bytes)).transpose()?;
        let capture = match &self.calibration {
            Some(Calibration { unit, file: Some(file) }) => {
                Some(capture::Writer::open(file, *unit, self.model.hidden)?)
            }
            Some(_) => return Err("this model's probes are not calibrated yet".into()),
            None => None,
        };
        let mut active = DirectTaps {
            observer,
            radar: None,
            probes: None,
            capture,
            workspace: None,
            layout: self.layout,
            lanes: (0..self.lanes).map(|_| Lane::default()).collect(),
            keys: keys.to_vec(),
            max_ctx: self.max_ctx,
            failed: false,
            held: None,
        };
        if self.layout.bytes == 0 {
            return Ok(active);
        }
        let placed = self.place(session, keys)?;
        if let Some(geo) = placed.radar {
            let mut link = DirectLink::open(fd, fw::ARC_RADAR, fw::ROLE_RADAR)?;
            check_live_radar_caps(&geo.setup.shape, link.0.caps())?;
            geo.setup.configure(&mut link.0)?;
            active.radar = Some((link, geo));
        }
        if let Some((setup, set)) = placed.probes {
            let mut link = DirectLink::open(fd, fw::ARC_PROBES, fw::ROLE_PROBES)?;
            setup.configure(&mut link.0)?;
            active.probes = Some((link, setup, set));
        }
        self.report(&placed.workspace);
        active.workspace = Some(placed.workspace);
        Ok(active)
    }
}

/// Capabilities (`fw::CAP_RADAR_*`) required on the live radar core for `shape`.
pub(super) fn shape_radar_caps(shape: &RadarShape) -> u32 {
    let mut caps = 0;
    if shape.pos > fw::DEF_CHUNK_POS {
        caps |= fw::CAP_RADAR_WIDE;
    }
    if shape.packed {
        caps |= fw::CAP_RADAR_PACKED;
    }
    caps
}

/// Verifies that the live radar core's `block::CAPS` advertises every capability required by
/// `shape`, failing closed before sending `REQ_RADAR_CONFIG`.
// TODO(rusty-bends-overhaul): no `REQ_RADAR_CONFIG` with `pos > DEF_CHUNK_POS` or `packed` is sent
// to a live ARC whose `block::CAPS` lacks the corresponding `CAP_RADAR_*` bit.
pub(super) fn check_live_radar_caps(shape: &RadarShape, live_caps: u32) -> Result<(), String> {
    let need = shape_radar_caps(shape);
    if live_caps & need != need {
        return Err(format!(
            "Direct NIC ARC {} reports radar capabilities {live_caps:#x}, below required {need:#x} (chunk={}, packed={})",
            fw::ARC_RADAR,
            shape.pos,
            shape.packed,
        ));
    }
    Ok(())
}

/// What the readers of a load work with, in place.
struct Placed {
    radar: Option<RadarGeometry>,
    probes: Option<(ProbeSetup, Arc<ProbeSet>)>,
    /// With several lanes: the place of the lines the observatory reads.
    lines: Option<View>,
    /// Where the copies of step rows go.
    workspace: Workspace,
}

#[derive(Default)]
struct Lane {
    tap: Option<InsightTap>,
    step: u64,
    valid: u64,
    emitted: u64,
    summarised: u64,
}

struct Workspace {
    buffer: ResidentBuffer,
    offset: u64,
    bytes: u64,
}

impl Workspace {
    // TODO(rusty-bends-overhaul): The SDK checks both handles against the
    // active owner. The private plane is reused only after an acknowledgement.
    fn stage(
        &self,
        session: &mut DagSession,
        (allocation, span): View,
        at: u64,
    ) -> Result<u64, String> {
        if !allocation.span().contains(span)
            || span.overlaps(self.buffer.span())
            || !at.is_multiple_of(CACHE_LINE)
            || at
                .checked_add(span.bytes())
                .is_none_or(|end| end > self.bytes)
        {
            return Err("unowned Direct NIC activation".into());
        }
        let data = session
            .download_range(
                allocation,
                span.address() - allocation.address(),
                span.bytes(),
            )
            .map_err(|e| e.to_string())?;
        self.put(session, at, &data, span.bytes())
    }

    /// Writes `data` to the `room` bytes from `at` on. Returns its address.
    // TODO(rusty-bends-overhaul): what is written stays inside the place it
    // was given and inside the workspace.
    fn put(&self, session: &mut DagSession, at: u64, data: &[u8], room: u64) -> Result<u64, String> {
        let offset = self
            .offset
            .checked_add(at)
            .ok_or("NIC stage offset overflow")?;
        if data.len() as u64 > room || at.checked_add(room).is_none_or(|end| end > self.bytes) {
            return Err("a Direct NIC copy larger than its place".into());
        }
        session
            .upload_range(self.buffer, offset, data)
            .map_err(|e| e.to_string())?;
        Ok(self.buffer.address() + offset)
    }
}

// TODO(rusty-bends-overhaul): Keep the private query immutable until Radar
// acknowledges it. With very wide rows, finish scoring before reusing offset
// zero for the hidden plane. No second reservation is needed.
fn hidden_offset(capacity: u64, query: u64, hidden: u64) -> Option<u64> {
    let start = query.checked_next_multiple_of(CACHE_LINE)?;
    (start.checked_add(hidden)? <= capacity).then_some(start)
}

struct Query {
    address: u64,
    trows: u64,
    first: u64,
    need: u64,
}

impl Query {
    fn score(
        self,
        link: &mut DirectLink,
        frame: &Staged,
        step: u64,
        chunk_tokens: u64,
    ) -> Result<Item, String> {
        let (scores, exp, ack) = wire::radar_score(
            &mut link.0,
            self.address,
            self.trows,
            &frame.rows,
            self.first + self.need,
        )?;
        let scores = scores
            .get(self.first as usize..)
            .filter(|r| r.len() == self.need as usize && !r.contains(&i32::MIN))
            .ok_or("incomplete Direct NIC scores")?
            .to_vec();
        Ok(Item::Radar(RadarFrame {
            step,
            gen_from: frame.gen_from,
            gen_to: frame.gen_to,
            chunk_tokens,
            scores,
            exp,
            core_us: core_us(ack.value)?,
        }))
    }
}

struct Staged {
    frames: Vec<Item>,
    query: Option<Query>,
    rows: Vec<u32>,
    probe: Option<u64>,
    base: u64,
    gen_from: u64,
    gen_to: u64,
    valid: u64,
}

/// A single NIC slot, pinned until completion. This handle has no session
/// or access to mutable model state. Nothing is enqueued by moving it.
#[must_use = "settle the readout before publishing its tokens"]
pub(crate) struct Delivery<'a> {
    owner: &'a mut DirectTaps,
    lane: usize,
    staged: Option<Staged>,
}

impl Delivery<'_> {
    pub(crate) fn pending(&self) -> bool {
        self.staged
            .as_ref()
            .is_some_and(|s| s.query.is_some() || s.probe.is_some())
    }

    pub(crate) fn observer(&mut self) -> Option<&mut observer::Observer> {
        self.owner.observer.as_mut()
    }

    pub(crate) fn finish(mut self) -> Result<(), String> {
        self.settle()
    }

    pub(crate) fn settle(&mut self) -> Result<(), String> {
        if let Some(staged) = self.staged.take() {
            if let Err(why) = self.owner.publish(self.lane, staged) {
                return Err(self.owner.retire(self.lane, why));
            }
        }
        Ok(())
    }
}

pub(crate) struct DirectTaps {
    radar: Option<(DirectLink, RadarGeometry)>,
    probes: Option<(DirectLink, ProbeSetup, Arc<ProbeSet>)>,
    capture: Option<capture::Writer>,
    pub(crate) observer: Option<observer::Observer>,
    workspace: Option<Workspace>,
    layout: Layout,
    lanes: Vec<Lane>,
    keys: Vec<KeyViews>,
    max_ctx: u64,
    failed: bool,
    /// The last staged step of an owner that publishes beside its next
    /// program ([`DirectTaps::stage_held`]).
    held: Option<(usize, Staged)>,
}

/// Validates every HBM handle of `key` (rows and, when packed, step scales) against `session`
/// before handing their device addresses to ARC 45.
fn probe_key_views(session: &mut DagSession, key: KeyViews) -> Result<(), String> {
    for (buffer, span) in std::iter::once(key.rows).chain(key.steps) {
        session
            .download_range(buffer, span.address() - buffer.address(), 4)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn core_us(cycles: u32) -> Result<f32, String> {
    if cycles == 0 {
        return Err("Direct NIC returned zero elapsed cycles".into());
    }
    Ok((f64::from(cycles) / selftest::CORE_HZ * 1e6) as f32)
}

// TODO(rusty-bends-overhaul): Only committed rows from this step are read,
// and only complete chunks of the new monotonic KV prefix are summarised.
fn validate_rows(
    trows: u64,
    rows: &[u32],
    previous: u64,
    valid: u64,
    max_ctx: u64,
) -> Result<(), String> {
    if !(1..=fw::MAX_STEP_ROWS).contains(&trows)
        || rows.is_empty()
        || rows.len() as u64 > fw::MAX_ROWS
        || rows.iter().any(|&r| u64::from(r) >= trows)
        || rows.windows(2).any(|r| r[0] >= r[1])
        || valid > max_ctx
        || valid.saturating_sub(previous) < rows.len() as u64
    {
        return Err("invalid Direct NIC rows or committed KV prefix".into());
    }
    Ok(())
}

fn check_plane(
    plane: Option<View>,
    row_bytes: u64,
    trows: u64,
    keys: &[KeyViews],
) -> Result<(), String> {
    match plane {
        None if row_bytes == 0 => Ok(()),
        Some((buffer, span))
            if span.bytes() == row_bytes * trows
                && buffer.span().contains(span)
                && keys.iter().all(|k| {
                    !span.overlaps(k.rows.1)
                        && !k.steps.is_some_and(|s| span.overlaps(s.1))
                }) =>
        {
            Ok(())
        }
        _ => Err("Direct NIC activation is absent, aliased or the wrong size".into()),
    }
}

// TODO(rusty-bends-overhaul): one completed, disjoint range of whole key
// chunks. An ACK advances the watermark before a later score can see it.
fn completed_range(
    done: u64,
    valid: u64,
    size: u64,
    cap: u64,
) -> Result<std::ops::Range<u64>, String> {
    let end = v::rd_ready(valid, size);
    if size == 0 || done > end || end > cap {
        return Err("invalid Direct NIC key prefix".into());
    }
    Ok(done..end)
}

/// The first rows of a request that lay in its lane's caches before it began. Rows that came back from
/// anywhere else (host memory, a parking slot, the disk) are none of them, though they lie at the same
/// addresses: the key summaries there are those of the rows they replaced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InPlace(u64);

impl InPlace {
    /// The request goes on from `rows` rows, and some of them `came` from elsewhere for it.
    // TODO(rusty-bends-overhaul): a key summary outlives a request only with the rows it sums up.
    pub(crate) fn of(rows: u64, came: bool) -> Self {
        Self(if came { 0 } else { rows })
    }

    pub(crate) fn rows(self) -> u64 {
        self.0
    }
}

// TODO(rusty-bends-overhaul): a resumed lane can retain at most the
// acknowledged whole chunks of the exact in-place prefix. In particular,
// discard every chunk touching a suffix that may be overwritten.
fn retained_chunks(done: u64, reused: u64, size: u64, cap: u64) -> Result<u64, String> {
    let ready = completed_range(0, reused, size, cap)?.end;
    if done > cap {
        return Err("invalid Direct NIC watermark".into());
    }
    Ok(done.min(ready))
}

fn summarize(
    link: &mut DirectLink,
    geo: &RadarGeometry,
    lane: usize,
    range: std::ops::Range<u64>,
) -> Result<(), String> {
    for chunk in range {
        let pieces = geo
            .chunk_pieces(lane, chunk)
            .ok_or("invalid Direct NIC key pieces")?;
        if pieces.is_empty() || pieces.len() as u64 > fw::MAX_PIECES {
            return Err("Direct NIC key chunk exceeds piece limit".into());
        }
        wire::radar_chunk(
            &mut link.0,
            v::rd_lane_chunk(lane as u64, geo.per_lane(), chunk),
            &pieces,
        )?;
    }
    Ok(())
}

impl DirectTaps {
    // This borrows only the readout owner. The session stays on the
    // inference thread and the caller can append to the disjoint suffix.
    pub(crate) fn completed_keys<'a>(
        &'a mut self,
        session: &mut DagSession,
        lane: usize,
        valid: u64,
    ) -> Result<Option<impl FnOnce() -> Result<(), String> + Send + 'a>, String> {
        if self.failed || valid > self.max_ctx {
            return Err("invalid Direct NIC prefix".into());
        }
        let state = self.lanes.get(lane).ok_or("invalid Direct NIC lane")?;
        let Some((_, geo)) = &self.radar else {
            return Ok(None);
        };
        if state.tap.is_none() {
            return Ok(None);
        }
        let range = completed_range(state.summarised, valid, geo.chunk_tokens, geo.per_lane())?;
        if range.is_empty() {
            return Ok(None);
        }
        if range.start == 0 {
            probe_key_views(session, self.keys[lane])?;
        }
        Ok(Some(move || {
            let (link, geo) = self.radar.as_mut().ok_or("missing Direct radar link")?;
            let end = range.end;
            if let Err(e) = summarize(link, geo, lane, range) {
                return Err(self.retire(lane, e));
            }
            self.lanes[lane].summarised = end;
            Ok(())
        }))
    }
    /// Call even on an opt-out. The first `reused` rows of this lane are
    /// still the ones of the request before (none for a fresh one). Keep their
    /// key summaries. A new job always owns fresh scores, query rows,
    /// probes, counters and delivery handles.
    pub(crate) fn begin_with_keys(
        &mut self,
        lane: usize,
        tap: Option<InsightTap>,
        reused: InPlace,
    ) -> Result<(), String> {
        let reused = reused.rows();
        if self.failed {
            return Err("Direct NIC taps retired after failure".into());
        }
        if reused > self.max_ctx {
            return Err("invalid Direct NIC restore length".into());
        }
        if let (Some(capture), true) = (&mut self.capture, tap.is_some()) {
            capture.begin();
        }
        let state = self.lanes.get_mut(lane).ok_or("invalid Direct NIC lane")?;
        let summarised = match &self.radar {
            Some((_, geo)) if reused != 0 => {
                retained_chunks(state.summarised, reused, geo.chunk_tokens, geo.per_lane())?
            }
            _ => 0,
        };
        *state = Lane {
            tap,
            summarised,
            ..Lane::default()
        };
        Ok(())
    }

    fn retire(&mut self, lane: usize, why: String) -> String {
        self.failed = true;
        if let Some(tap) = self.lanes.get(lane).and_then(|l| l.tap.as_ref()) {
            tap.no_readout(&why);
        }
        why
    }

    /// Called after the producer drain and before the next overwrite.
    /// A failure retires the session. No fabricated or partial frames.
    // TODO(rusty-bends-overhaul): all live KV reads finish here. The borrowed
    // owner pins the summary table and both private planes until all pending
    // readers have acknowledged or the session has been retired.
    pub(crate) fn stage(
        &mut self,
        session: &mut DagSession,
        step: DirectStep<'_>,
    ) -> Result<Delivery<'_>, String> {
        if self.failed {
            return Err("Direct NIC taps retired after failure".into());
        }
        let lane = step.lane;
        let staged = self
            .collect(session, step)
            .map_err(|why| self.retire(lane, why))?;
        Ok(Delivery {
            owner: self,
            lane,
            staged,
        })
    }

    /// [`Self::stage`] for an owner that publishes later. The readers work
    /// on the copies this call makes, so the owner may start its next
    /// program first and publish beside it ([`Self::settle_held`]).
    // TODO(rusty-bends-overhaul): at most one step is held, and it is
    // published before the next one is staged or the request ends.
    pub(crate) fn stage_held(
        &mut self,
        session: &mut DagSession,
        step: DirectStep<'_>,
    ) -> Result<(), String> {
        self.settle_held()?;
        if self.failed {
            return Err("Direct NIC taps retired after failure".into());
        }
        let lane = step.lane;
        let staged = self
            .collect(session, step)
            .map_err(|why| self.retire(lane, why))?;
        self.held = staged.map(|staged| (lane, staged));
        Ok(())
    }

    pub(crate) fn holds(&self) -> bool {
        self.held.is_some()
    }

    /// Publish the held step. It uses the readers' links only: no session.
    pub(crate) fn settle_held(&mut self) -> Result<(), String> {
        if let Some((lane, staged)) = self.held.take() {
            if let Err(why) = self.publish(lane, staged) {
                return Err(self.retire(lane, why));
            }
        }
        Ok(())
    }

    fn collect(
        &mut self,
        session: &mut DagSession,
        s: DirectStep<'_>,
    ) -> Result<Option<Staged>, String> {
        let lane = self
            .lanes
            .get_mut(s.lane)
            .ok_or("invalid Direct NIC lane")?;
        let Some(tap) = &lane.tap else {
            return Ok(None);
        };
        validate_rows(s.trows, s.rows, lane.valid, s.valid, self.max_ctx)?;
        check_plane(s.query, self.layout.query_row, s.trows, &self.keys)?;
        check_plane(s.hidden, self.layout.hidden_row, s.trows, &self.keys)?;
        if let (Some(q), Some(h)) = (s.query, s.hidden) {
            if q.1.overlaps(h.1) {
                return Err("Direct NIC query and hidden views overlap".into());
            }
        }
        let base = tap.base();
        let gen_from = base
            .checked_add(lane.emitted)
            .ok_or("Direct NIC token offset overflow")?;
        let gen_to = gen_from
            .checked_add(s.rows.len() as u64)
            .ok_or("Direct NIC token count overflow")?;
        let mut pending = Staged {
            frames: Vec::with_capacity(2),
            query: None,
            probe: None,
            rows: s.rows.to_vec(),
            base,
            gen_from,
            gen_to,
            valid: s.valid,
        };
        let mut hidden_at = 0;
        if let (Some((link, geo)), Some(query)) = (&mut self.radar, s.query) {
            let need = v::rd_ready(s.valid, geo.chunk_tokens);
            let per = geo.per_lane();
            if need > per {
                return Err("short Direct NIC summary table".into());
            }
            if need > 0 {
                let workspace = self
                    .workspace
                    .as_ref()
                    .ok_or("missing Direct NIC workspace")?;
                let addr = workspace.stage(session, query, 0)?;
                if lane.summarised == 0 {
                    // Let the SDK verify the session ID of the complete HBM
                    // handle before giving the NIC any of its key addresses.
                    probe_key_views(session, self.keys[s.lane])?;
                }
                let range = completed_range(lane.summarised, s.valid, geo.chunk_tokens, per)?;
                summarize(link, geo, s.lane, range)?;
                lane.summarised = need;
                let first = v::rd_lane_chunk(s.lane as u64, per, 0);
                let task = Query {
                    address: addr,
                    trows: s.trows,
                    first,
                    need,
                };
                let bytes = s.hidden.map_or(0, |(_, span)| span.bytes());
                if let Some(at) = hidden_offset(workspace.bytes, query.1.bytes(), bytes) {
                    hidden_at = at;
                    pending.query = Some(task);
                } else {
                    let frame = task.score(link, &pending, lane.step, geo.chunk_tokens)?;
                    pending.frames.push(frame);
                }
            }
        }
        if let (Some(capture), Some((buffer, span))) = (&mut self.capture, s.hidden) {
            // The calibration's rows: read once, here, after the producer
            // drained and before the next step may overwrite the plane.
            let plane = session
                .download_range(buffer, span.address() - buffer.address(), span.bytes())
                .map_err(|e| e.to_string())?;
            capture.rows(gen_from, &plane, self.layout.hidden_row, s.rows)?;
        }
        if let (Some(_), Some(hidden)) = (&self.probes, s.hidden) {
            pending.probe = Some(
                self.workspace
                    .as_ref()
                    .ok_or("missing Direct NIC workspace")?
                    .stage(session, hidden, hidden_at)?,
            );
        }
        Ok(Some(pending))
    }

    fn publish(&mut self, index: usize, staged: Staged) -> Result<(), String> {
        let lane = &mut self.lanes[index];
        let tap = lane.tap.as_ref().ok_or("missing staged Direct tap")?;
        let mut staged = staged;
        if let Some(task) = staged.query.take() {
            let (link, geo) = self.radar.as_mut().ok_or("missing staged Direct radar")?;
            let frame = task.score(link, &staged, lane.step, geo.chunk_tokens)?;
            staged.frames.push(frame);
        }
        let Staged {
            mut frames,
            rows,
            probe,
            base,
            gen_from,
            gen_to,
            valid,
            ..
        } = staged;
        if let Some(addr) = probe {
            let (link, setup, set) = self.probes.as_mut().ok_or("missing staged Direct probes")?;
            let (raw, ack) = setup.step(&mut link.0, addr, self.layout.hidden_row, &rows)?;
            let values = products(set, raw, rows.len())?;
            frames.push(Item::Probes(ProbeFrame {
                step: lane.step,
                base,
                gen_from,
                values,
                core_us: core_us(ack.value)?,
            }));
        }
        for frame in frames {
            tap.push(frame);
        }
        lane.emitted = gen_to - base;
        lane.valid = valid;
        lane.step += 1;
        Ok(())
    }

    /// All mailboxes must settle before the DAG releases user memory.
    pub(crate) fn close(mut self) -> Result<(), String> {
        // A held step of a request that never ended has no reader left.
        self.held = None;
        let observer = self.observer.as_mut().map_or(Ok(()), observer::Observer::close);
        let radar = self.radar.as_mut().map_or(Ok(()), |v| v.0.close());
        let probes = self.probes.as_mut().map_or(Ok(()), |v| v.0.close());
        mailboxes_closed(observer, radar, probes)?;
        eprintln!("[gaudium] Direct-SCAL NIC taps stopped");
        Ok(())
    }
}

fn mailboxes_closed(observer: Result<(), String>, radar: Result<(), String>, probes: Result<(), String>) -> Result<(), String> {
    both(both(observer, radar), probes).map_err(|e| e.to_string())
}

fn products(set: &ProbeSet, raw: Vec<Vec<i32>>, rows: usize) -> Result<Vec<Vec<f32>>, String> {
    if raw.len() != rows || raw.iter().any(|r| r.len() != set.probes.len()) {
        return Err("incomplete Direct NIC probe products".into());
    }
    let values: Vec<Vec<_>> = raw
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(p, &x)| set.value(p, x))
                .collect()
        })
        .collect();
    if !values.iter().flatten().all(|v| v.is_finite()) {
        return Err("non-finite Direct NIC probe value".into());
    }
    Ok(values)
}

#[cfg(test)]
mod tests;

//! Step taps of the Qwen3 engine: what the features on the NIC cores (`--context-radar`,
//! `--mind-reader`) and the capture (`--tap-capture`) read of a decode step. A child module of
//! `engine::qwen3`.
//!
//! Nothing is added to a compiled graph. The tensors a feature reads are already persistent
//! tensors of every decode-step recipe, each with its own device buffer: a layer's output rows
//! (`L<l>_out`) and an attention layer's query block (`L<l>_qb`). The engine only gives a tapped
//! tensor more buffers and binds them in turn, so that a reader has time to read one before it
//! is written again: two buffers where a step is launched after the one before it was collected
//! (by the step parity, which already alternates), four where two launches are in flight (by the
//! parity and by the pair of launches, `nc_tap_slot`). Recipes, their fingerprints and their
//! cache entries are those of an engine without taps; only prepared launches are added.
//!
//! Whether a buffer is still the launch's that a reader took it for is decided by launch
//! numbers ([`launch`], `nc_fresh`): the launch that writes a buffer again cannot run before the
//! engine has made it, and the engine counts every launch before it submits it. What the engine
//! has collected proves nothing: a launch queued behind another starts when that one ends on
//! the card.
//!
//! The extra buffers (a tapped tensor's further buffers, the radar's summaries, the probes'
//! weights) are planned with
//! the step activations before anything is allocated, and itemised in the memory report.
//!
//! The decode loops report every collected step here ([`step`]); the report is forwarded to the
//! feature threads over a channel and never waits for a core. Which loops report: the
//! non-speculative loops of a greedy request and the chain verify loop. A request that runs
//! another loop gets no readout, and its tap says so.

use super::*;
use crate::nic::insight::{InsightTap, RadarShadow};
use crate::nic::options::{self, TapKind};
use crate::nic::probes::{self, MindReader, ProbeSet};
use crate::nic::radar::{Radar, RadarGeometry, StepJob};
use crate::nic::twin::RadarShape;
use crate::nic::watchdog::{self, Watchdog};
use crate::nic::wire::{ProbeSetup, RadarSetup, WatchdogSetup};
use crate::nic::{layout as fw, selftest};
use crate::verified as v;
use std::io::Write;
use std::sync::atomic::AtomicU64;

/// Name of buffer `slot` of a tapped tensor (`slot` 0 is the tensor's own buffer).
pub(super) fn alt_name(name: &str, slot: u64) -> String {
    format!("nc_alt{slot}_{name}")
}

/// Buffers of a tapped tensor: the ring of the loops that launch ahead (the others use the
/// first two of them). No loop's ring is larger (`nc_tap_ring_ahead_is_largest`), so counting
/// this many launches puts every outstanding readout out of date.
fn tap_slots() -> u64 {
    v::nc_tap_ring(true)
}

/// The radar's summary buffer.
pub(super) const RADAR_SUM: &str = "nc_radar_sum";
/// The probes' weight rows.
pub(super) const PROBE_W: &str = "nc_probe_w";

/// Chunk sizes the radar tries, smallest first: the finest minimap the core's summary count
/// allows for the served context.
const CHUNK_SIZES: [u64; 6] = [32, 64, 128, 256, 512, 1024];

/// The full-attention layer the radar reads when none is named: the one nearest to four fifths
/// of the depth. (Measured on the 27B with `tools/nic_insight/radar_check.py`: of its 16
/// attention layers, layers 51 and 55 of 64 give most of their attention to the passage a reply
/// is reading, and the radar's score ranks that passage highest there; `docs/context-radar.md`.)
pub(super) fn default_radar_layer(spec: &ModelSpec) -> Option<u64> {
    let want = spec.n_layers * 4 / 5;
    (0..spec.n_layers)
        .filter(|&l| spec.is_full_attention_layer(l as usize))
        .min_by_key(|&l| l.abs_diff(want))
}

/// What the options ask this engine for, checked against the model before the plan.
pub(super) struct Want {
    /// The tapped step tensors, by name.
    pub tensors: Vec<String>,
    /// The radar's layer, chunk size and summary count.
    pub radar: Option<(u64, u64, u64)>,
    pub draft_radar_shadow: bool,
    /// The mind reader's probes.
    pub probes: Option<Arc<ProbeSet>>,
    /// The circuit breaker's watchdog scans the last layer's output rows.
    pub watchdog: bool,
    pub capture: bool,
}

/// The layer whose output rows the circuit breaker's watchdog scans: the last, the hidden state
/// the head reads (a NaN or an infinity any layer makes reaches it).
pub(super) fn watchdog_layer(spec: &ModelSpec) -> u64 {
    spec.n_layers.saturating_sub(1)
}

/// Decides what this load taps, or why a requested feature cannot run on it. `cores` /
/// `probe_core` / `wd_core`: the engine's firmware answers on the radar's / the probes' / the
/// watchdog's core; `draft`: the verify loop this model loads.
#[allow(clippy::too_many_arguments)]
pub(super) fn want(
    spec: &ModelSpec,
    max_ctx: u64,
    n_lanes: usize,
    cores: bool,
    probe_core: bool,
    wd_core: bool,
    draft: Option<&spec::SpecConfig>,
    kv_dtype: crate::core::kv_cache::KvDtype,
) -> Result<Option<Want>, String> {
    let o = options::get();
    if !o.any() {
        return Ok(None);
    }
    let engine_ok = draft.is_none_or(|sc| {
        matches!(sc.method, spec::SpecMethod::DSpine { .. } | spec::SpecMethod::Oracle { .. })
    });
    let mut tensors: Vec<String> = Vec::new();
    let mut radar = None;
    if o.radar {
        let fit = v::nc_feature(cores, n_lanes == 1, engine_ok);
        // the model's shape is looked at only where the cores, the lanes and the loop fit
        let shape = match fit {
            v::NcFeature::NfOn => radar_shape(spec, max_ctx, kv_dtype),
            _ => Err(fit_reason(options::RADAR_FLAG, fit)),
        };
        let shape_ok = shape.is_ok() || !matches!(fit, v::NcFeature::NfOn);
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide(options::RADAR_FLAG, fit, shape_ok, why)? {
            let (layer, tokens, n) = shape?;
            radar = Some((layer, tokens, n));
            tensors.push(format!("L{layer}_qb"));
        }
    }
    let draft_radar_shadow = if o.draft_radar_shadow {
        let flag = options::DRAFT_RADAR_WIDTH_FLAG;
        let fit = v::nc_feature(cores, n_lanes == 1, draft.is_some_and(|sc| {
            matches!(sc.method, spec::SpecMethod::DSpine { .. })
        }));
        let widths_fit = draft.is_some_and(|sc| matches!(sc.draft_k.as_slice(), [7, 15] | [15, 7]));
        options::decide(
            flag,
            fit,
            radar.is_some() && widths_fit,
            format!("{flag} shadow needs active context radar and single-lane DSpine with --draft-k 7,15"),
        )?
    } else {
        false
    };
    let mut probe_set = None;
    if let Some(path) = &o.probes_file {
        let fit = v::nc_feature(probe_core, n_lanes == 1, engine_ok);
        // the probes file is read only where the cores, the lanes and the loop fit; a file that
        // cannot be read fails the load (no model could use it)
        let shape = match fit {
            v::NcFeature::NfOn => {
                let set = probes::load(path).map_err(|e| format!("{}: {e}", options::PROBES_FLAG))?;
                probes_shape(spec, set)
            }
            _ => Err(fit_reason(options::PROBES_FLAG, fit)),
        };
        let shape_ok = shape.is_ok() || !matches!(fit, v::NcFeature::NfOn);
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide(options::PROBES_FLAG, fit, shape_ok, why)? {
            let set = shape?;
            let t = format!("L{}_out", set.layer);
            if !tensors.contains(&t) {
                tensors.push(t);
            }
            probe_set = Some(set);
        }
    }
    let mut watchdog = false;
    if o.watchdog {
        let flag = crate::circuit_breaker::NIC_FLAG;
        let fit = v::nc_feature(wd_core, n_lanes == 1, engine_ok);
        let shape = match fit {
            v::NcFeature::NfOn if spec.hidden == 0 || spec.hidden > fw::MAX_WD_ELEMS || spec.n_layers == 0 => {
                Err(format!("{flag}: the firmware scans rows of up to {} elements; this model's hidden state has {}", fw::MAX_WD_ELEMS, spec.hidden))
            }
            v::NcFeature::NfOn => Ok(()),
            _ => Err(fit_reason(flag, fit)),
        };
        let shape_ok = shape.is_ok() || !matches!(fit, v::NcFeature::NfOn);
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide(flag, fit, shape_ok, why)? {
            shape?;
            let t = format!("L{}_out", watchdog_layer(spec));
            if !tensors.contains(&t) {
                tensors.push(t);
            }
            watchdog = true;
        }
    }
    if o.capture_dir.is_some() {
        match v::nc_feature(true, n_lanes == 1, engine_ok) {
            v::NcFeature::NfOn => {}
            _ => return Err(format!("{} follows one request at a time and the non-speculative or chain verify loops", options::CAPTURE_FLAG)),
        }
        for t in &o.capture_tensors {
            let (layer, kind) = options::parse_tensor(t).ok_or_else(|| format!("{}: '{t}'", options::CAPTURE_TENSORS_FLAG))?;
            if layer >= spec.n_layers || (kind == TapKind::Query && !spec.is_full_attention_layer(layer as usize)) {
                return Err(format!("{}: '{t}' is not a step tensor of this model", options::CAPTURE_TENSORS_FLAG));
            }
            if !tensors.contains(t) {
                tensors.push(t.clone());
            }
        }
    }
    if tensors.is_empty() && o.capture_dir.is_none() {
        // every feature asked for is off for this model
        return Ok(None);
    }
    Ok(Some(Want { tensors, radar, draft_radar_shadow, probes: probe_set, watchdog, capture: o.capture_dir.is_some() }))
}

/// Why a feature cannot run on this load, for an answer of `nc_feature` other than `NfOn`.
fn fit_reason(flag: &str, fit: v::NcFeature) -> String {
    match fit {
        v::NcFeature::NfOn => String::new(),
        v::NcFeature::NfNoCores => format!(
            "{flag} needs the engine's firmware on the NIC cores: add {} <image> (and {})",
            crate::nic::start::FLAG,
            crate::synapse::comm_layer::FLAG
        ),
        v::NcFeature::NfLanes => format!("{flag} follows one request at a time: load with one lane (--parallel 1)"),
        v::NcFeature::NfEngine => format!(
            "{flag} is not supported with this drafter: it follows the non-speculative loops and the chain verify loop (DSpine)"
        ),
    }
}

/// The probes if they are for this model (its hidden size and a layer it has), or why not.
fn probes_shape(spec: &ModelSpec, set: Arc<ProbeSet>) -> Result<Arc<ProbeSet>, String> {
    if !v::nc_probes_fit(set.hidden, set.layer, spec.hidden, spec.n_layers) {
        return Err(format!(
            "{}: the probes are for layer {} of a model with hidden states of {} values; this model has {} layers and {}",
            options::PROBES_FLAG,
            set.layer,
            set.hidden,
            spec.n_layers,
            spec.hidden
        ));
    }
    Ok(set)
}

/// The radar's layer, chunk size and summary count on this model, or why its shape does not
/// fit the radar (the layer, the firmware's limits, the K/V element type, the context).
fn radar_shape(spec: &ModelSpec, max_ctx: u64, kv_dtype: crate::core::kv_cache::KvDtype) -> Result<(u64, u64, u64), String> {
    let o = options::get();
    let layer = match o.radar_layer {
        Some(l) => l,
        None => default_radar_layer(spec).ok_or_else(|| format!("{}: the model has no full-attention layer", options::RADAR_FLAG))?,
    };
    if layer >= spec.n_layers || !spec.is_full_attention_layer(layer as usize) {
        return Err(format!("{} {layer}: not a full-attention layer of this model", options::RADAR_LAYER_FLAG));
    }
    let gq = spec.n_heads / spec.n_kv_heads.max(1);
    if spec.n_kv_heads > fw::MAX_KV_HEADS
        || spec.n_kv_heads * spec.head_dim > fw::MAX_ROW_ELEMS
        || spec.head_dim % 4 != 0
        || gq == 0
        || gq > fw::MAX_GQ
    {
        return Err(format!(
            "{}: the firmware takes at most {} kv heads, {} elements per position and {} query heads per kv head; the model has {} x {} and {}",
            options::RADAR_FLAG,
            fw::MAX_KV_HEADS,
            fw::MAX_ROW_ELEMS,
            fw::MAX_GQ,
            spec.n_kv_heads,
            spec.head_dim,
            gq
        ));
    }
    if !matches!(kv_dtype, crate::core::kv_cache::KvDtype::KvBf16 | crate::core::kv_cache::KvDtype::KvFp8) {
        return Err(format!("{}: this K/V cache element type is not supported (BF16 and FP8 E4M3 are)", options::RADAR_FLAG));
    }
    let tokens = CHUNK_SIZES
        .iter()
        .copied()
        .find(|&t| v::rd_chunk_ok(t, max_ctx, fw::MAX_CHUNKS, KV_CHUNK, fw::MAX_CHUNK_POS))
        .ok_or_else(|| format!("{}: no chunk size covers a context of {max_ctx} positions with {} summaries", options::RADAR_FLAG, fw::MAX_CHUNKS))?;
    Ok((layer, tokens, v::rd_chunks_for(max_ctx, tokens)))
}

/// The buffers a core reads through one window setting, by name, with the bytes each holds. The
/// plan gives each the room of `nc_window_room`; [`place`] puts it into that room once the
/// allocator has said where the room starts.
pub(super) type CoreRead = BTreeMap<String, u64>;

fn room(acts: &mut BTreeMap<String, u64>, lens: &mut CoreRead, name: String, bytes: u64) {
    acts.insert(name.clone(), v::nc_window_room(bytes));
    lens.insert(name, bytes);
}

/// Places every buffer of `lens` in its room (`nc_window_place`) and checks that it lies in one
/// window there (`nc_in_window`): `addr` then holds the placed addresses. A buffer no place in
/// its room serves (one longer than half a window can be) fails the load, before a core is
/// ever given it.
pub(super) fn place(lens: &CoreRead, addr: &mut BTreeMap<String, u64>) -> Result<(), String> {
    for (name, &len) in lens {
        let Some(a) = addr.get_mut(name) else { continue };
        let at = v::nc_window_place(*a, len, fw::WIN_SPAN);
        if !v::nc_in_window(at, len, fw::WIN_SPAN) {
            return Err(format!(
                "the {len} bytes of {name} cannot be placed in one address window of the NIC cores ({} MiB)",
                fw::WIN_SPAN >> 20
            ));
        }
        *a = at;
    }
    Ok(())
}

/// Adds the further buffers of every tapped tensor (and the radar's summary buffer) to a map of
/// step activations. A tapped tensor the step graphs do not have is refused.
pub(super) fn plan(w: &Want, spec: &ModelSpec, acts: &mut BTreeMap<String, u64>, with_summaries: bool) -> Result<CoreRead, String> {
    let mut lens = plan_alternates(w, acts)?;
    if let (true, Some((_, _, cap))) = (with_summaries, w.radar) {
        // a summary holds one signed byte per key element, whatever the cache's element type
        let row = v::rd_row_bytes(spec.n_kv_heads, spec.head_dim, fw::EXP_PAD);
        room(acts, &mut lens, RADAR_SUM.to_string(), v::nc_rows_bytes(cap, row));
    }
    if let (true, Some(set)) = (with_summaries, &w.probes) {
        room(acts, &mut lens, PROBE_W.to_string(), v::nc_rows_bytes(set.probes.len() as u64, set.hidden));
    }
    Ok(lens)
}

/// The further buffers alone (the verify steps' activations; the summaries are the engine's).
/// Every buffer of a tapped tensor, its own included, gets the room to lie in one window.
pub(super) fn plan_alternates(w: &Want, acts: &mut BTreeMap<String, u64>) -> Result<CoreRead, String> {
    let mut lens = CoreRead::new();
    for t in &w.tensors {
        let bytes = *acts.get(t).ok_or_else(|| format!("the decode step has no tensor {t} to tap"))?;
        room(acts, &mut lens, t.clone(), bytes);
        for slot in 1..tap_slots() {
            room(acts, &mut lens, alt_name(t, slot), bytes);
        }
    }
    Ok(lens)
}

/// Binds the tapped tensors in the pool of a launch of step parity `parity`, in the first or
/// the second pair of four launches (`second`; always the first where nothing is launched
/// ahead): buffer `nc_tap_slot` of each.
pub(super) fn bind(names: &[String], addr: &BTreeMap<String, u64>, parity: usize, second: bool, pool: &mut BTreeMap<String, u64>) {
    let slot = v::nc_tap_slot(parity == 1, second);
    if slot > 0 {
        for t in names {
            if let Some(&a) = addr.get(&alt_name(t, slot)) {
                pool.insert(t.clone(), a);
            }
        }
    }
}

/// What a decode-step launch is to the taps: its number among the engine's launches, the
/// buffer of each tapped tensor it writes, and whether its prepared launch is the second
/// pair's.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Launch {
    pub n: u64,
    pub slot: u64,
    pub second: bool,
    pub ahead: bool,
}

/// Counts a decode-step launch, before it is submitted. `ahead`: the loop keeps two launches in
/// flight; `parity`: the launch's step parity. Without taps: the first pair, nothing counted.
pub(super) fn launch(eng: &mut Qwen3Engine, ahead: bool, parity: usize) -> Launch {
    let Some(ins) = eng.insight.as_mut() else {
        return Launch { n: 0, slot: parity as u64 & 1, second: false, ahead };
    };
    if ins.last_ahead.replace(ahead).is_some_and(|was| was != ahead) {
        // the other kind of loop wrote the buffers in another order: nothing outstanding counts
        ins.launched.fetch_add(tap_slots(), Ordering::AcqRel);
    }
    let second = v::nc_launch_second(ahead, ins.turn);
    if ahead {
        ins.turn = v::nc_turn_next(ins.turn);
    }
    let n = ins.launched.fetch_add(1, Ordering::AcqRel);
    Launch { n, slot: v::nc_tap_slot(parity == 1, second), second, ahead }
}

/// A launch that writes tapped tensors without being reported (the on-card sampler's steps, a
/// one-row prompt): whatever a reader holds of earlier launches no longer counts.
pub(super) fn stray(eng: &mut Qwen3Engine) {
    if let Some(ins) = eng.insight.as_mut() {
        ins.launched.fetch_add(tap_slots(), Ordering::AcqRel);
        ins.last_ahead = None;
    }
}

/// Which decode loop a step ran in (their step buffers differ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Path {
    K0,
    Spec,
}

struct Tap {
    name: String,
    kind: TapKind,
    layer: u64,
    /// The tensor's buffers by slot (`nc_tap_slot`), on each path that has the tensor.
    k0: Option<Vec<u64>>,
    spec: Option<Vec<u64>>,
}

impl Tap {
    fn addr(&self, path: Path, slot: u64) -> Option<u64> {
        match path {
            Path::K0 => self.k0.as_ref().and_then(|a| a.get(slot as usize).copied()),
            Path::Spec => self.spec.as_ref().and_then(|a| a.get(slot as usize).copied()),
        }
    }
}

struct Capture {
    file: std::io::BufWriter<std::fs::File>,
    path: std::path::PathBuf,
    steps: u64,
}

/// The step taps of an engine.
pub(super) struct Insight {
    taps: Vec<Tap>,
    radar: Option<Radar>,
    reader: Option<MindReader>,
    /// The circuit breaker's watchdog and the layer whose output it scans.
    watchdog: Option<(Watchdog, u64)>,
    capture: Option<Capture>,
    /// Decode-step launches the engine has made, counted before each is submitted (the clock
    /// of `nc_fresh`). Never reset: a reader's launch number stays comparable across requests.
    launched: Arc<AtomicU64>,
    /// Where the launches of a loop that launches ahead are in their cycle of four.
    turn: v::NcTurn,
    /// The kind of loop the last counted launch was made by.
    last_ahead: Option<bool>,
    tap: Option<InsightTap>,
    draft_radar_shadow: bool,
    shadow: Option<RadarShadow>,
    prompt_len: u64,
    /// Steps reported in the current request (what a readout shows as its step).
    step: u64,
    /// Context positions whose rows are final (the prompt, then the accepted rows of each step).
    valid: u64,
    /// The tokens the radar's summaries were made from, and the first image position in them.
    ctx: Vec<i32>,
    ctx_first_image: u64,
}

fn slots(addr: &BTreeMap<String, u64>, name: &str) -> Option<Vec<u64>> {
    let mut out = vec![*addr.get(name)?];
    for slot in 1..tap_slots() {
        out.push(*addr.get(&alt_name(name, slot))?);
    }
    Some(out)
}

impl Insight {
    /// Builds the taps from the allocated step buffers, starts the radar's thread and opens the
    /// capture file. `k0` / `spec`: the step buffers of the non-speculative and of the verify
    /// steps by name.
    pub(super) fn build(
        w: &Want,
        spec: &ModelSpec,
        kv_dtype: crate::core::kv_cache::KvDtype,
        k0: &BTreeMap<String, u64>,
        spec_addr: Option<&BTreeMap<String, u64>>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        dev: &HpuDevice,
        verbose: bool,
    ) -> Result<Self, String> {
        let mut taps = Vec::new();
        for t in &w.tensors {
            let (layer, kind) = options::parse_tensor(t).ok_or("tap name")?;
            taps.push(Tap { name: t.clone(), kind, layer, k0: slots(k0, t), spec: spec_addr.and_then(|a| slots(a, t)) });
        }
        let launched = Arc::new(AtomicU64::new(0));
        let mut radar = None;
        if let Some((layer, tokens, cap)) = w.radar {
            let fp8 = v::kv_is_fp8(kv_dtype);
            let elem = crate::core::kv_cache::elem_bytes(kv_dtype) as usize;
            let nkv = spec.n_kv_heads as usize;
            let geo = RadarGeometry {
                layer,
                setup: RadarSetup {
                    shape: RadarShape {
                        nkv,
                        dh: spec.head_dim as usize,
                        elem,
                        gq: (spec.n_heads / spec.n_kv_heads) as usize,
                        // one fixed-point unit = 2^-12 of a BF16 element; a one-byte code is its table value
                        k_base: 122,
                        // one q and one K multiplier per layer: every head's products share a scale
                        hx: vec![0; nkv],
                        lut: if fp8 { selftest::fp8_lut() } else { vec![0; 256] },
                    },
                    cap,
                    sum_addr: *k0.get(RADAR_SUM).ok_or("the radar's summary buffer was not planned")?,
                },
                chunk_tokens: tokens,
                kv_chunk: KV_CHUNK,
                kcache: *kv_addr.get(&format!("L{layer}_kcache")).ok_or_else(|| format!("no key cache of layer {layer}"))?,
            };
            let core = dev
                .nic_cores()
                .and_then(|c| c.radar.clone())
                .ok_or("the radar's NIC core does not answer")?;
            if verbose {
                eprintln!(
                    "[gaudium] context radar: layer {layer}, {} keys per position ({}), one summary per {tokens} positions, up to {cap} summaries ({:.2} MiB), on NIC core ARC {}",
                    spec.n_kv_heads * spec.head_dim,
                    if fp8 { "FP8" } else { "BF16" },
                    geo.setup.sum_bytes() as f64 / (1 << 20) as f64,
                    fw::ARC_RADAR
                );
            }
            radar = Some(Radar::start(geo, core, Arc::clone(&launched))?);
        }
        let mut reader = None;
        if let Some(set) = &w.probes {
            let w_addr = *k0.get(PROBE_W).ok_or("the probes' weight buffer was not planned")?;
            dev.copy_h2d_sync(&set.weight_bytes(), w_addr).map_err(|e| format!("upload the probe weights: {e}"))?;
            let core = dev
                .nic_cores()
                .and_then(|c| c.probes.clone())
                .ok_or("the mind reader's NIC core does not answer")?;
            let setup = ProbeSetup { probes: set.probes.len() as u64, hidden: set.hidden, x_base: set.x_base, w_addr };
            if verbose {
                eprintln!(
                    "[gaudium] mind reader: {} probes on the output of layer {} ({}), {:.1} KiB of weights, on NIC core ARC {}",
                    set.probes.len(),
                    set.layer,
                    set.probes.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", "),
                    setup.w_bytes() as f64 / 1024.0,
                    fw::ARC_PROBES
                );
            }
            reader = Some(MindReader::start(Arc::clone(set), setup, core, Arc::clone(&launched))?);
        }
        let mut wd = None;
        if w.watchdog {
            let core = dev
                .nic_cores()
                .and_then(|c| c.watchdog.clone())
                .ok_or("the circuit breaker's NIC core does not answer")?;
            let setup = WatchdogSetup { elems: spec.hidden, stride: v::nc_bf16_row(spec.hidden) };
            let layer = watchdog_layer(spec);
            if verbose {
                eprintln!(
                    "[gaudium] circuit breaker: NaN / infinity scan of the output of layer {layer} ({} values per row) on NIC core ARC {}",
                    spec.hidden,
                    fw::ARC_WATCHDOG
                );
            }
            wd = Some((Watchdog::start(setup, core, Arc::clone(&launched))?, layer));
        }
        let mut capture = None;
        if w.capture {
            let dir = options::get().capture_dir.clone().expect("capture dir");
            std::fs::create_dir_all(&dir).map_err(|e| format!("{}: create {}: {e}", options::CAPTURE_FLAG, dir.display()))?;
            // one file per engine load of this process: a server that releases the card when
            // idle, or changes its model, loads again, and the earlier requests stay in their file
            static LOADS: AtomicU64 = AtomicU64::new(0);
            let load = LOADS.fetch_add(1, Ordering::AcqRel);
            let path = dir.join(options::capture_file_name(load));
            let f = std::fs::File::create(&path).map_err(|e| format!("{}: create {}: {e}", options::CAPTURE_FLAG, path.display()))?;
            let mut file = std::io::BufWriter::with_capacity(1 << 20, f);
            let mut h: Vec<u8> = b"GDMTAPS1".to_vec();
            let cap_taps: Vec<&Tap> = taps.iter().filter(|t| options::get().capture_tensors.contains(&t.name)).collect();
            for x in [
                spec.hidden as u32,
                spec.n_kv_heads as u32,
                (spec.n_heads / spec.n_kv_heads) as u32,
                spec.head_dim as u32,
                crate::core::kv_cache::elem_bytes(kv_dtype) as u32,
                cap_taps.len() as u32,
            ] {
                h.extend(x.to_le_bytes());
            }
            for t in cap_taps {
                h.extend((t.name.len() as u32).to_le_bytes());
                h.extend(t.name.as_bytes());
                h.extend((if t.kind == TapKind::Hidden { 0u32 } else { 1 }).to_le_bytes());
                h.extend((t.layer as u32).to_le_bytes());
            }
            file.write_all(&h).map_err(|e| format!("{}: {e}", options::CAPTURE_FLAG))?;
            if verbose {
                eprintln!("[gaudium] tap capture: {} of every decode step to {}", options::get().capture_tensors.join(", "), path.display());
            }
            capture = Some(Capture { file, path, steps: 0 });
        }
        Ok(Self {
            taps,
            radar,
            reader,
            watchdog: wd,
            capture,
            launched,
            turn: v::NcTurn::NcTurn0,
            last_ahead: None,
            tap: None,
            draft_radar_shadow: w.draft_radar_shadow,
            shadow: None,
            prompt_len: 0,
            step: 0,
            valid: 0,
            ctx: Vec::new(),
            ctx_first_image: u64::MAX,
        })
    }

}

fn first_image(eng: &Qwen3Engine, ids: &[i32]) -> u64 {
    let Some(vt) = eng.vision.as_ref() else {
        return u64::MAX;
    };
    let (img, vid) = (vt.spec().image_token_id, vt.spec().video_token_id);
    ids.iter().position(|&t| t == img || t == vid).map_or(u64::MAX, |p| p as u64)
}

/// A request begins: the radar keeps the summaries that are still good for this prompt, and
/// stops reading the key cache until this request says which rows are written. Every request
/// says so, also one that asks for no readout: its prefill writes the same cache.
pub(super) fn begin_request(eng: &mut Qwen3Engine, prompt_ids: &[i32], params: &Qwen3GenParams) -> Result<(), String> {
    if eng.insight.is_none() {
        return Ok(());
    }
    let shadow_run = eng.insight.as_ref().is_some_and(|ins| ins.draft_radar_shadow)
        && eng.request_uses_spec(params);
    let fi = first_image(eng, prompt_ids);
    let ins = eng.insight.as_mut().unwrap();
    // whatever a reader still holds of an earlier request's launches no longer counts
    ins.launched.fetch_add(tap_slots(), Ordering::AcqRel);
    ins.turn = v::NcTurn::NcTurn0;
    ins.last_ahead = None;
    ins.step = 0;
    ins.prompt_len = prompt_ids.len() as u64;
    ins.valid = ins.prompt_len;
    ins.tap = params.insight.clone();
    ins.shadow = shadow_run.then(RadarShadow::default);
    if let Some(r) = &ins.radar {
        let lcp = ins.ctx.iter().zip(prompt_ids).take_while(|(a, b)| a == b).count() as u64;
        let keep = v::rd_keep(lcp, ins.ctx_first_image.min(fi), r.summarised(), r.geo.chunk_tokens);
        ins.ctx = prompt_ids.to_vec();
        ins.ctx_first_image = fi;
        r.begin(ins.tap.clone(), ins.shadow.clone(), keep, 0);
    }
    if let Some(m) = &ins.reader {
        m.begin(ins.tap.clone());
    }
    if let Some((w, _)) = &ins.watchdog {
        w.begin(eng.breaker.clone());
    }
    if let Some(c) = ins.capture.as_mut() {
        let mut rec: Vec<u8> = Vec::with_capacity(8 + 4 * prompt_ids.len());
        rec.extend(1u32.to_le_bytes());
        rec.extend((prompt_ids.len() as u32).to_le_bytes());
        for t in prompt_ids {
            rec.extend(t.to_le_bytes());
        }
        c.file.write_all(&rec).map_err(|e| format!("{}: {e}", options::CAPTURE_FLAG))?;
    }
    Ok(())
}

/// The prefill has written and synchronised the key rows `[0, rows)` of the prompt (a tile's end,
/// or the whole prompt): the radar may summarise them, beside the rest of the prefill.
pub(super) fn prefill_rows(eng: &mut Qwen3Engine, rows: u64) {
    if let Some(ins) = eng.insight.as_ref() {
        if let Some(r) = ins.radar.as_ref().filter(|_| ins.tap.is_some() || ins.shadow.is_some()) {
            r.valid(rows);
        }
    }
}

/// Per-run observation handle for the speculative loop. No consumer drains this
/// handle, so reading the UI stream cannot change a width decision's observation.
pub(super) fn shadow_reader(eng: &Qwen3Engine) -> Option<RadarShadow> {
    eng.insight.as_ref()?.shadow.clone()
}

/// One collected decode step, launched as `tl`: `trows` rows at `cursor`, of which the first
/// `n_acc` are final (row `i` read token `toks_in[i]` and gave `toks_out[i]`; `top1[i]`: the
/// log-probability of that token where the request asked for it).
#[allow(clippy::too_many_arguments)]
pub(super) fn step(
    eng: &mut Qwen3Engine,
    path: Path,
    tl: Launch,
    trows: u64,
    n_acc: usize,
    cursor: u64,
    toks_in: &[i32],
    toks_out: &[i32],
    top1: &[f32],
) -> Result<(), String> {
    let Some(ins) = eng.insight.as_mut() else {
        return Ok(());
    };
    let shown = ins.step;
    ins.step += 1;
    if n_acc == 0 || trows == 0 {
        return Ok(());
    }
    let ring = v::nc_tap_ring(tl.ahead);
    ins.valid = cursor + n_acc as u64;
    let rows: Vec<u32> = (0..n_acc.min(fw::MAX_ROWS as usize) as u32).collect();
    let radar_needed = ins.tap.is_some() || (path == Path::Spec && ins.shadow.is_some());
    if let Some(r) = ins.radar.as_ref().filter(|_| radar_needed) {
        let qb = ins.taps.iter().find(|t| t.kind == TapKind::Query && t.layer == r.geo.layer).and_then(|t| t.addr(path, tl.slot));
        if let (Some(qb_addr), true) = (qb, trows <= fw::MAX_STEP_ROWS) {
            ins.ctx.truncate(cursor as usize);
            ins.ctx.extend_from_slice(&toks_in[..n_acc]);
            r.step(
                ins.tap.as_ref(),
                StepJob {
                    launch: tl.n,
                    ring,
                    step: shown,
                    qb_addr,
                    trows,
                    rows: rows.clone(),
                    gen_from: cursor.saturating_sub(ins.prompt_len),
                    client_base: ins.tap.as_ref().map_or(0, InsightTap::base),
                    valid: cursor + n_acc as u64,
                },
            );
        }
    }
    if let (Some(m), Some(tap)) = (&ins.reader, &ins.tap) {
        let layer = m.set.layer;
        let hid = ins.taps.iter().find(|t| t.kind == TapKind::Hidden && t.layer == layer).and_then(|t| t.addr(path, tl.slot));
        if let (Some(tap_addr), true) = (hid, trows <= fw::MAX_STEP_ROWS) {
            m.step(
                tap,
                probes::StepJob {
                    launch: tl.n,
                    ring,
                    step: shown,
                    tap_addr,
                    stride: v::nc_bf16_row(m.set.hidden),
                    rows: rows.clone(),
                    gen_from: tap.base() + cursor.saturating_sub(ins.prompt_len),
                    base: tap.base(),
                },
            );
        }
    }
    if let Some((w, layer)) = &ins.watchdog {
        let hid = ins.taps.iter().find(|t| t.kind == TapKind::Hidden && t.layer == *layer).and_then(|t| t.addr(path, tl.slot));
        if let (Some(addr), true) = (hid, trows <= fw::MAX_STEP_ROWS) {
            if crate::circuit_breaker::test_nan_step() == Some(shown) {
                // the test hook: a NaN in this step's row, which nothing reads after the step
                let at = addr + 2 * crate::circuit_breaker::TEST_NAN_ELEM;
                eng.dev
                    .copy_h2d_sync(&crate::circuit_breaker::TEST_NAN_BITS.to_le_bytes(), at)
                    .map_err(|e| format!("{}: {e}", crate::circuit_breaker::TEST_NAN_ENV))?;
                eprintln!("[gaudium] {}: a NaN planted in the row the NIC core scans for decode step {shown}", crate::circuit_breaker::TEST_NAN_ENV);
            }
            w.step(watchdog::StepJob { launch: tl.n, ring, step: shown, addr, rows: rows.clone() });
        }
    }
    if ins.capture.is_none() {
        return Ok(());
    }
    // ---- capture: the accepted rows of every captured tensor, read back at once ----
    let (hid, nkv, gq, dh) = (eng.spec.hidden as usize, eng.spec.n_kv_heads as usize, (eng.spec.n_heads / eng.spec.n_kv_heads) as usize, eng.spec.head_dim as usize);
    let elem = crate::core::kv_cache::elem_bytes(kv8::trunk_dtype(&eng.spec)) as usize;
    let mut rec: Vec<u8> = Vec::new();
    rec.extend(2u32.to_le_bytes());
    for x in [u32::from(path == Path::Spec), tl.slot as u32, trows as u32, n_acc as u32] {
        rec.extend(x.to_le_bytes());
    }
    rec.extend(cursor.to_le_bytes());
    for i in 0..n_acc {
        rec.extend(toks_in[i].to_le_bytes());
        rec.extend(toks_out[i].to_le_bytes());
        rec.extend(top1.get(i).copied().unwrap_or(f32::NAN).to_le_bytes());
    }
    let wanted = &options::get().capture_tensors;
    let list: Vec<(TapKind, Option<u64>)> = ins.taps.iter().filter(|t| wanted.contains(&t.name)).map(|t| (t.kind, t.addr(path, tl.slot))).collect();
    for (kind, addr) in list {
        let Some(addr) = addr else {
            rec.extend(0u32.to_le_bytes());
            continue;
        };
        let t = trows as usize;
        let data = match kind {
            TapKind::Hidden => {
                let mut buf = vec![0u8; t * hid * 2];
                eng.dev.copy_d2h_sync(addr, &mut buf).map_err(|e| format!("tap capture D2H: {e}"))?;
                buf.truncate(n_acc * hid * 2);
                buf
            }
            TapKind::Query => {
                // the block of kv head g: rows hl * t + row; written out as [row][g][hl]
                let mut buf = vec![0u8; nkv * gq * t * dh * elem];
                eng.dev.copy_d2h_sync(addr, &mut buf).map_err(|e| format!("tap capture D2H: {e}"))?;
                let rb = dh * elem;
                let mut out = Vec::with_capacity(n_acc * nkv * gq * rb);
                for row in 0..n_acc {
                    for g in 0..nkv {
                        for hl in 0..gq {
                            let q = v::rd_q_row(g as u64, hl as u64, row as u64, gq as u64, t as u64) as usize;
                            out.extend_from_slice(&buf[q * rb..(q + 1) * rb]);
                        }
                    }
                }
                out
            }
        };
        rec.extend((data.len() as u32).to_le_bytes());
        rec.extend(data);
    }
    let c = eng.insight.as_mut().unwrap().capture.as_mut().unwrap();
    c.steps += 1;
    c.file.write_all(&rec).map_err(|e| format!("{}: {e}", options::CAPTURE_FLAG))
}

/// A request ends (`prompt_len` positions of prompt; the decode steps' rows after it).
pub(super) fn end_request_of(eng: &mut Qwen3Engine, prompt_len: usize) -> Result<(), String> {
    let valid = match eng.insight.as_ref() {
        Some(ins) => ins.valid.max(prompt_len as u64),
        None => return Ok(()),
    };
    end_request(eng, valid)
}

/// A request ends. With a capture: the key rows of every captured query layer for the request's
/// context (the first 65,536 positions), then the file is flushed.
pub(super) fn end_request(eng: &mut Qwen3Engine, valid: u64) -> Result<(), String> {
    let Some(ins) = eng.insight.as_mut() else {
        return Ok(());
    };
    if let Some(r) = &ins.radar {
        r.end();
    }
    if let Some((w, _)) = &ins.watchdog {
        w.end();
    }
    ins.tap = None;
    ins.shadow = None;
    if ins.capture.is_none() {
        return Ok(());
    }
    let wanted = &options::get().capture_tensors;
    let layers: Vec<u64> = ins.taps.iter().filter(|t| t.kind == TapKind::Query && wanted.contains(&t.name)).map(|t| t.layer).collect();
    let dt = kv8::trunk_dtype(&eng.spec);
    let (nkv, dh, elem) = (eng.spec.n_kv_heads, eng.spec.head_dim, crate::core::kv_cache::elem_bytes(dt));
    let row1 = dh * elem;
    let head_bytes = v::nc_rows_bytes(KV_CHUNK, row1);
    let positions = valid.min(65_536);
    let mut rec: Vec<u8> = Vec::new();
    rec.extend(3u32.to_le_bytes());
    rec.extend((layers.len() as u32).to_le_bytes());
    unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }.map_err(|e| format!("sync before the key read-back: {e}"))?;
    for l in layers {
        let (base, bytes) = eng.kv_addr[&format!("L{l}_kcache")];
        rec.extend((l as u32).to_le_bytes());
        rec.extend((positions as u32).to_le_bytes());
        rec.extend((elem as u32).to_le_bytes());
        // [position][kv head][channel]
        let mut out = vec![0u8; (positions * nkv * row1) as usize];
        let mut buf = vec![0u8; head_bytes as usize];
        for ch in 0..positions.div_ceil(KV_CHUNK) {
            let rows = (positions - ch * KV_CHUNK).min(KV_CHUNK);
            for g in 0..nkv {
                let off = v::kv_batch_off(ch, g, nkv, head_bytes);
                let len = v::nc_rows_bytes(rows, row1);
                if !v::kv_range_inside(off, len, bytes) {
                    return Err(format!("tap capture: chunk {ch} of L{l}_kcache lies past the cache"));
                }
                eng.dev.copy_d2h_sync(base + off, &mut buf[..len as usize]).map_err(|e| format!("tap capture key D2H: {e}"))?;
                for r in 0..rows {
                    let dst = (((ch * KV_CHUNK + r) * nkv + g) * row1) as usize;
                    let src = (r * row1) as usize;
                    out[dst..dst + row1 as usize].copy_from_slice(&buf[src..src + row1 as usize]);
                }
            }
        }
        rec.extend(out);
    }
    let c = eng.insight.as_mut().unwrap().capture.as_mut().unwrap();
    c.file.write_all(&rec).and_then(|()| c.file.flush()).map_err(|e| format!("{}: {}: {e}", options::CAPTURE_FLAG, c.path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_is_bound_to_the_buffer_of_its_parity_and_pair() {
        let names = vec!["L47_out".to_string(), "L35_qb".to_string()];
        let mut addr = BTreeMap::new();
        addr.insert("L47_out".to_string(), 100u64);
        for slot in 1..tap_slots() {
            addr.insert(alt_name("L47_out", slot), 100 + 100 * slot);
        }
        addr.insert("L35_qb".to_string(), 900);
        // (no further buffers for L35_qb on this path: it keeps its own)
        let bound = |parity: usize, second: bool| {
            let mut p = addr.clone();
            bind(&names, &addr, parity, second, &mut p);
            (p["L47_out"], p["L35_qb"])
        };
        assert_eq!(bound(0, false), (100, 900));
        assert_eq!(bound(1, false), (200, 900));
        assert_eq!(bound(0, true), (300, 900));
        assert_eq!(bound(1, true), (400, 900));
    }

    #[test]
    fn the_plan_gives_every_core_read_buffer_the_room_for_one_window() {
        let spec = ModelSpec::from_config_json(crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        let w = Want { tensors: vec!["L47_out".into(), "L35_qb".into()], radar: Some((35, 256, 1024)), draft_radar_shadow: false, probes: None, watchdog: false, capture: false };
        let (out, qb, sum) = (5120 * 16 * 2, 256 * 96 * 256 * 2, 1024 * (4 * 256 + fw::EXP_PAD));
        let mut acts = BTreeMap::new();
        acts.insert("L47_out".to_string(), out);
        acts.insert("L35_qb".to_string(), qb);
        acts.insert("ids".to_string(), 64);
        let lens = plan(&w, &spec, &mut acts, true).unwrap();
        // four buffers per tapped tensor (its own and three more) and the summaries: each is planned
        // with twice its bytes, and remembered with the bytes it holds
        assert_eq!(tap_slots(), 4);
        for (name, len) in [("L47_out", out), ("L35_qb", qb)] {
            assert_eq!((acts[name], lens[name]), (2 * len, len));
            for slot in 1..tap_slots() {
                assert_eq!((acts[&alt_name(name, slot)], lens[&alt_name(name, slot)]), (2 * len, len));
            }
        }
        assert_eq!((acts[RADAR_SUM], lens[RADAR_SUM]), (2 * sum, sum));
        assert_eq!((acts["ids"], lens.contains_key("ids")), (64, false));
        // a tensor the step does not have is refused
        let w2 = Want { tensors: vec!["L46_qb".into()], radar: None, draft_radar_shadow: false, probes: None, watchdog: false, capture: true };
        assert!(plan(&w2, &spec, &mut acts, false).is_err());
    }

    #[test]
    fn a_placed_buffer_is_in_its_room_and_in_one_window() {
        // every start and length on a small scale: a window of 16, buffers up to half a window
        let span = 16u64;
        for addr in 0..4 * span {
            for len in 0..=span / 2 {
                let at = v::nc_window_place(addr, len, span);
                assert!(at >= addr && at + len <= addr + v::nc_window_room(len), "addr {addr} len {len}: {at}");
                assert!(v::nc_in_window(at, len, span), "addr {addr} len {len}: {at}");
                assert!(at % span + len <= span);
            }
        }
        // on the card's scale: a 12.6 MiB query block whose room starts 1 MiB before a window's end
        let (len, start) = (256 * 96 * 256 * 2u64, 3 * fw::WIN_SPAN - (1 << 20));
        let mut addr = BTreeMap::new();
        addr.insert("L51_qb".to_string(), start);
        addr.insert("other".to_string(), 7);
        let mut lens = CoreRead::new();
        lens.insert("L51_qb".to_string(), len);
        place(&lens, &mut addr).unwrap();
        assert_eq!((addr["L51_qb"], addr["other"]), (start + len, 7));
        assert!(addr["L51_qb"] >= 3 * fw::WIN_SPAN && addr["L51_qb"] + len <= start + 2 * len);
        // a buffer longer than half a window can have no place in its room: the load fails
        let mut big = CoreRead::new();
        big.insert("L51_qb".to_string(), fw::WIN_SPAN - 4096);
        let mut addr = BTreeMap::new();
        addr.insert("L51_qb".to_string(), 3 * fw::WIN_SPAN - (1 << 20));
        assert!(place(&big, &mut addr).unwrap_err().contains("one address window"));
    }

    #[test]
    fn the_default_radar_layer_is_a_full_attention_layer() {
        let spec = ModelSpec::from_config_json(crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        let l = default_radar_layer(&spec).unwrap();
        assert!(spec.is_full_attention_layer(l as usize));
        assert_eq!(l, 51);
    }
}

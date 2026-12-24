//! Step taps shared by every engine family: what the features on the NIC cores
//! (`--context-radar`, `--mind-reader`, `--steer`, `--circuit-breaker-nic`) and the capture
//! (`--tap-capture`) read of a decode step, for any model, any lane count and any decode loop.
//!
//! An engine family supplies a description of its step tensors ([`TapModel`]: the tensor names,
//! the hidden rows' width and stride, the head shape and the query block's row order, the key
//! cache of each lane, and whether its unit is a layer or an application of a looped block), and
//! calls the hooks of [`Taps`] from its decode loops. Everything else is here: what a load taps
//! ([`want`]), the plan of the extra buffers ([`plan`], [`plan_alternates`]), their placement in
//! the cores' address windows ([`place`]), which buffer a launch writes ([`bind`],
//! [`Taps::launch`], [`Taps::launch_turn`]), each lane's request state, the step reports and the
//! prefill's progress.
//!
//! The tensors a feature reads are a unit's output rows and an attention unit's query block. The
//! engine gives a tapped tensor more buffers and binds them in turn, so that a reader has time to
//! read one before it is written again (`nc_tap_slot`, `it_turn_slot`). Where an engine's recipes
//! already hold these tensors as persistent (Qwen3, the single-stream steps of Gemma 4 and
//! Inkling 2), nothing is added to a compiled graph: recipes, fingerprints and cache entries are
//! those of an engine without taps, and only prepared launches are added. Where a step holds them
//! as compiler intermediates (every Qwen4-MoE step, the batched lane steps of Gemma 4 and
//! Inkling 2), a load that taps them makes exactly the tapped ones persistent, in buffers of their
//! own (`GraphBuilder::expose`): those recipes are other cache entries with the same nodes, and an
//! untapped recipe stays byte-identical. With every feature off, nothing here runs: no tensor is
//! exposed, no buffer is planned, no launch is prepared, and the decode loops make the same
//! launches.
//!
//! Whether a buffer is still the launch's that a reader took it for is decided by launch numbers
//! ([`Taps::launch`], `nc_fresh`): the launch that writes a buffer again cannot run before the
//! engine has made it, and the engine counts every launch before it submits it.
//!
//! Every report names the lane whose rows it gives, and carries that lane's request tap and
//! breaker: a readout reaches the request whose buffers the core read, and no other. A loop that
//! cannot give a readout for a step says why on the request's tap ([`Taps::no_readout`]).

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod calibrate;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path as FsPath;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::circuit_breaker::Breaker;
use crate::core::kv_cache::{self, KvDtype};
use crate::model_spec::ModelFamily;
use crate::nic::insight::InsightTap;
use crate::nic::options::{self, TapKind};
use crate::nic::probes::{self, MindReader, ProbeSet};
use crate::nic::radar::{self, KeyCache, Radar, RadarGeometry};
use crate::nic::steer::{self as nic_steer, Steerer};
use crate::nic::twin::RadarShape;
use crate::nic::watchdog::{self, Watchdog};
use crate::nic::wire::{steer_buf_bytes, ProbeSetup, RadarSetup, SteerSetup, WatchdogSetup};
use crate::nic::{layout as fw, selftest};
use crate::steer::Steering;
use crate::synapse::device::HpuDevice;
use crate::verified as v;

/// Engine families whose tap description is still to be written, with the issue that tracks
/// it. A feature asked for is off for their models beside other models (and `/props` says so),
/// and fails the load of a process that serves one alone (`options::untapped_engine`). The one
/// place this list is kept: `tests/tap_contract.rs` fails when a family is neither described nor
/// listed here.
pub const PENDING: [(ModelFamily, &str, u32); 0] = [];

/// The pending entry of `family`, if its taps are not described yet.
pub fn pending(family: ModelFamily) -> Option<(&'static str, u32)> {
    PENDING.iter().find(|(f, _, _)| *f == family).map(|&(_, name, issue)| (name, issue))
}

// ---------------------------------------------------------------------------------------------
// The description an engine family supplies
// ---------------------------------------------------------------------------------------------

/// What one step of the engine's trunk is called in a readout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// A layer of a plain stack.
    Layer,
    /// One application of a looped block (a block run several times per token).
    Application,
}

impl Unit {
    pub fn word(self) -> &'static str {
        match self {
            Unit::Layer => "layer",
            Unit::Application => "application",
        }
    }
}

/// How the rows of a query block are laid out, as the radar's firmware reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryOrder {
    /// Row `(g * gq + hl) * trows + t` holds query head `hl` of kv head `g` for step row `t`
    /// (`rd_q_row`): the only order the firmware reads.
    HeadGroupRows,
    /// Another order: the radar cannot read this family's query blocks.
    Other,
}

/// The step tensors of an engine family, as the taps read them.
#[derive(Debug, Clone)]
pub struct TapModel {
    /// The engine's name in messages.
    pub family: &'static str,
    pub unit: Unit,
    /// Units of the trunk (layers, or applications of the looped block).
    pub units: u64,
    /// Elements of one hidden row, and bytes from one row of a unit's output to the next.
    pub hidden: u64,
    pub hidden_stride: u64,
    /// Whether the output rows are BF16 (what the probes and the watchdog read).
    pub hidden_bf16: bool,
    /// Units whose query block and key cache the radar may read.
    pub attention_units: Vec<u64>,
    /// The attention head shape of those units: kv heads, query heads per kv head, channels.
    pub nkv: u64,
    pub gq: u64,
    pub dh: u64,
    pub query_order: QueryOrder,
    /// The key cache's element type, and positions per cache chunk.
    pub kv_dtype: KvDtype,
    pub kv_chunk: u64,
    /// The unit the radar reads when none is named.
    pub default_radar_unit: Option<u64>,
    /// The unit whose output rows the watchdog scans (the hidden state the head reads).
    pub watchdog_unit: u64,
    /// Names of a unit's output rows, query block and key cache in the engine's buffer maps.
    pub hidden_name: fn(u64) -> String,
    pub query_name: fn(u64) -> String,
    pub kcache_name: fn(u64) -> String,
    /// The name of the steps of a unit's key rows, when the key cache holds packed 8-bit rows
    /// (`kv_dtype` is BF16 then: what the queries are).
    pub kstep_name: Option<fn(u64) -> String>,
}

/// Channels of a packed 8-bit key row (256 signed 8-bit codes + 1 BF16 step per row).
pub const PACKED_ROW: u64 = 256;

/// Index of channel `c` inside a packed 8-bit key row (`2 * (c % 128) + c / 128`).
pub fn packed_code_place(c: u64) -> u64 {
    2 * (c % (PACKED_ROW / 2)) + c / (PACKED_ROW / 2)
}

/// Unpacks a packed 8-bit key row into BF16 bytes using its per-row BF16 step.
fn unpack_packed_row(codes: &[u8], step: u16) -> Vec<u8> {
    let step = crate::fp8::bf16_to_f32(step);
    (0..PACKED_ROW)
        .flat_map(|c| {
            let code = codes[packed_code_place(c) as usize] as i8;
            crate::fp8::f32_to_bf16_rne(f32::from(code) * step).to_le_bytes()
        })
        .collect()
}

impl TapModel {
    /// The name of the step tensor a capture or a feature means by `(unit, kind)`.
    pub fn tensor_name(&self, unit: u64, kind: TapKind) -> String {
        match kind {
            TapKind::Hidden => (self.hidden_name)(unit),
            TapKind::Query => (self.query_name)(unit),
        }
    }

    /// The key cache of `unit` in an engine's buffers: `at` gives the address and bytes of a
    /// buffer by name.
    pub fn key_cache(&self, unit: u64, at: impl Fn(&str) -> Option<(u64, u64)>) -> Result<KeyCache, String> {
        let find = |name: String| at(&name).ok_or_else(|| format!("no key cache {name}"));
        Ok(KeyCache { rows: find((self.kcache_name)(unit))?, steps: self.kstep_name.map(|name| find(name(unit))).transpose()? })
    }

    /// Whether the description is consistent: the units it names lie inside the trunk. (Whether
    /// the model's trunk, hidden state and row stride fit a feature is the feature's verified
    /// decision in [`want`], which leaves the feature off beside other models.)
    pub fn check(&self) -> Result<(), String> {
        if let Some(u) = self.attention_units.iter().find(|&&u| u >= self.units) {
            return Err(format!("{}: attention {} {u} past the trunk", self.family, self.unit.word()));
        }
        if self.watchdog_unit >= self.units {
            return Err(format!("{}: the watchdog's {} past the trunk", self.family, self.unit.word()));
        }
        Ok(())
    }
}

/// The unit nearest to four fifths of the depth among `attention` (the radar's default reading
/// point; measured on the 27B with `tools/nic_insight/radar_check.py`: of its 16 attention
/// layers, layers 51 and 55 of 64 give most of their attention to the passage a reply is
/// reading, and the radar's score ranks that passage highest there; `docs/context-radar.md`).
pub fn default_radar_unit(units: u64, attention: &[u64]) -> Option<u64> {
    let want = units * 4 / 5;
    attention.iter().copied().min_by_key(|&l| l.abs_diff(want))
}

// ---------------------------------------------------------------------------------------------
// What a load taps
// ---------------------------------------------------------------------------------------------

/// Name of buffer `slot` of a tapped tensor (`slot` 0 is the tensor's own buffer).
pub fn alt_name(name: &str, slot: u64) -> String {
    format!("nc_alt{slot}_{name}")
}

/// Buffers of a tapped tensor: the ring of the loops that launch ahead (the others use the first
/// two of them). No loop's ring is larger (`nc_tap_ring_ahead_is_largest`), so counting this
/// many launches puts every outstanding readout out of date.
pub fn tap_slots() -> u64 {
    v::nc_tap_ring(true)
}

/// The radar's summary buffer.
pub const RADAR_SUM: &str = "nc_radar_sum";
/// The probes' weight rows.
pub const PROBE_W: &str = "nc_probe_w";
/// The steering patcher's buffer: its control table, then one direction row per layer.
pub const STEER_BUF: &str = "nc_steer";

/// Chunk sizes the radar tries, smallest first: the finest minimap the core's summary count
/// allows for the served context.
const CHUNK_SIZES: [u64; 8] = [32, 64, 128, 256, 512, 1024, 2048, 4096];

/// The radar of a load: its unit, chunk size and the summaries of the core's table each lane
/// keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadarPick {
    pub unit: u64,
    pub chunk_tokens: u64,
    pub per_lane: u64,
    pub lanes: u64,
}

impl RadarPick {
    /// Summaries of the whole table (every lane's range).
    pub fn cap(&self) -> u64 {
        // the first summary past the last lane's range
        v::rd_lane_chunk(self.lanes, self.per_lane, 0)
    }
}

/// What the options ask this load for, checked against the model before the plan.
#[derive(Debug, Clone)]
pub struct Want {
    /// The tapped step tensors, by name.
    pub tensors: Vec<String>,
    pub radar: Option<RadarPick>,
    pub probes: Option<Arc<ProbeSet>>,
    /// The unit whose rows a load keeps for probes still to be made ([`ProbeAsk::Calibrate`]).
    pub calibrate: Option<u64>,
    /// The steering patch (`--steer`) with its live control.
    pub steer: Option<Arc<Steering>>,
    /// The circuit breaker's watchdog scans this unit's output rows.
    pub watchdog: Option<u64>,
    /// The captured tensors (`--tap-capture`), by name.
    pub capture: Option<Vec<String>>,
    /// Lanes of the load.
    pub lanes: u64,
}

/// Which of the features' cores answer on this load.
#[derive(Debug, Clone, Copy, Default)]
pub struct Cores {
    pub radar: bool,
    /// What the radar's image does (`fw::CAP_*`; an older image does less).
    pub radar_caps: u32,
    pub probes: bool,
    pub watchdog: bool,
    pub patcher: bool,
}

impl Cores {
    /// Every core answering, with this tree's image: what a plan without a device assumes.
    pub fn all() -> Self {
        Self { radar: true, radar_caps: fw::CAPS, probes: true, watchdog: true, patcher: true }
    }

    /// A feature's core answers when it is there and may be configured: a core a refused
    /// request took out of use is no core, so the load decides as for one that never answered.
    pub fn of(dev: &HpuDevice) -> Self {
        let c = dev.nic_cores();
        let up = |l: Option<&Arc<Mutex<crate::nic::cores::CoreLink>>>| l.is_some_and(|l| l.lock().is_ok_and(|c| c.usable()));
        let radar = c.and_then(|c| c.radar.as_ref());
        Self {
            radar: up(radar),
            radar_caps: radar.and_then(|l| l.lock().ok()).map_or(0, |c| c.caps()),
            probes: up(c.and_then(|c| c.probes.as_ref())),
            watchdog: up(c.and_then(|c| c.watchdog.as_ref())),
            patcher: up(c.and_then(|c| c.patcher.as_ref())),
        }
    }
}

fn no_cores(flag: &str) -> String {
    format!(
        "{flag} needs the engine's firmware on the NIC cores, its core answering and in use (a core that refused a request stays out of use until the server restarts): add {} <image> (and {})",
        crate::nic::start::FLAG,
        crate::synapse::comm_layer::FLAG
    )
}

/// Decides what a load of `m` with `lanes` lanes taps, or why a requested feature cannot run on
/// it (`it_use`: its core answers and the model's shape fits; the lane count, the decode loop and
/// the family are no reason). `probes_file`: the model's probes (`options::probes_for`);
/// `steer_file`: its steering patch (`options::steer_for`).
pub fn want(m: &TapModel, max_ctx: u64, lanes: u64, cores: Cores, probes_file: Option<&FsPath>, steer_file: Option<&crate::steer::Source>) -> Result<Option<Want>, String> {
    want_for(m, max_ctx, lanes, cores, ProbeAsk::File(probes_file), SteerAsk::Core(steer_file))
}

/// Where a load's probes come from.
#[derive(Debug, Clone, Copy)]
pub enum ProbeAsk<'a> {
    /// The model's probes file, if one is named.
    File(Option<&'a FsPath>),
    /// None yet: the load keeps the calibration unit's rows for the probes to be made from.
    Calibrate,
}

/// Where a load applies its steering patch.
#[derive(Debug, Clone, Copy)]
pub enum SteerAsk<'a> {
    /// The patcher core reads for it, with the model's patch file, if one is named.
    Core(Option<&'a crate::steer::Source>),
    /// A kernel of the load alone (`engine/direct_steer.rs`): no core and no row is asked for it.
    Kernel,
}

/// Elements of one hidden row the probes of a model read: all residual streams where a model has
/// several.
pub fn hidden_width(spec: &crate::model_spec::ModelSpec) -> u64 {
    match spec.family {
        crate::model_spec::ModelFamily::Qwen4Moe => super::qwen4::insight::tap_model(spec).hidden,
        _ => spec.hidden,
    }
}

/// The unit a model's own probes are calibrated on: the one nearest to 23 of 25 parts of the
/// depth (measured on the 27B, whose probes separate best at the deepest of four layers tried:
/// mean held-out AUC 0.962, 0.971, 0.983 and 0.986 at layers 23, 35, 47 and 59 of 64;
/// `docs/mind-reader.md`). The rule gives that layer 59.
pub fn calibration_unit(units: u64) -> u64 {
    ((units * 23 + 12) / 25).min(units.saturating_sub(1))
}

/// The calibration unit if probes can be made for this model (rows the firmware takes), or why
/// not: the probes' own shape rule ([`probes_shape`]), for a set as wide as the model.
// TODO(rusty-bends-overhaul): calibration is planned only where `it_probes_take` holds for the
// unit and width the probes will be written with.
fn calibration_shape(m: &TapModel) -> Result<u64, String> {
    let unit = calibration_unit(m.units);
    if !v::it_probes_take(m.hidden_bf16, m.hidden, unit, m.hidden, m.units, m.hidden_stride, fw::MAX_HIDDEN) {
        return Err(format!(
            "{}: probes are rows of BF16 hidden states of up to {} values; this model's {} {} has {} ({}), rows {} bytes apart",
            options::PROBES_FLAG,
            fw::MAX_HIDDEN,
            m.unit.word(),
            unit,
            m.hidden,
            if m.hidden_bf16 { "BF16" } else { "not BF16" },
            m.hidden_stride
        ));
    }
    Ok(unit)
}

/// [`want`] for a load whose probes may still be to make, or that steers without a core.
pub fn want_for(m: &TapModel, max_ctx: u64, lanes: u64, cores: Cores, probes: ProbeAsk<'_>, steering: SteerAsk<'_>) -> Result<Option<Want>, String> {
    want_with(options::get(), m, max_ctx, lanes, cores, probes, steering)
}

/// [`want_for`] with the options `o`.
fn want_with(o: &options::Options, m: &TapModel, max_ctx: u64, lanes: u64, cores: Cores, probes: ProbeAsk<'_>, steering: SteerAsk<'_>) -> Result<Option<Want>, String> {
    if !o.any() {
        return Ok(None);
    }
    m.check()?;
    let lanes = lanes.max(1);
    let mut tensors: Vec<String> = Vec::new();
    let add = |tensors: &mut Vec<String>, t: String| {
        if !tensors.contains(&t) {
            tensors.push(t);
        }
    };
    let mut radar = None;
    if o.radar {
        let shape = if cores.radar { radar_shape(m, max_ctx, lanes, cores.radar_caps) } else { Err(no_cores(options::RADAR_FLAG)) };
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide_tapped(options::RADAR_FLAG, cores.radar, shape.is_ok(), why)? {
            let pick = shape?;
            add(&mut tensors, (m.query_name)(pick.unit));
            radar = Some(pick);
        }
    }
    let mut probe_set = None;
    let mut calibrate = None;
    if let (true, ProbeAsk::Calibrate) = (o.asks_probes(), probes) {
        let shape = if cores.probes { calibration_shape(m) } else { Err(no_cores(options::PROBES_FLAG)) };
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide_tapped(options::PROBES_FLAG, cores.probes, shape.is_ok(), why)? {
            let unit = shape?;
            add(&mut tensors, (m.hidden_name)(unit));
            calibrate = Some(unit);
        }
    } else if let (true, ProbeAsk::File(probes_file)) = (o.asks_probes(), probes) {
        // a probes file that cannot be read fails the load (no model could use it); a model
        // whose calibration gave none runs without, and says why
        let shape = match (cores.probes, probes_file) {
            (false, _) => Err(no_cores(options::PROBES_FLAG)),
            (true, None) => Err(format!("{}: no probes file is named for this model", options::PROBES_FLAG)),
            (true, Some(path)) if probes::pending(path) || probes::failure(path).is_some() => {
                Err(format!("{}: {}", options::PROBES_FLAG, probes::load(path).err().unwrap_or_default()))
            }
            (true, Some(path)) => {
                let set = probes::load(path).map_err(|e| format!("{}: {e}", options::PROBES_FLAG))?;
                probes_shape(m, set)
            }
        };
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide_tapped(options::PROBES_FLAG, cores.probes, shape.is_ok(), why)? {
            let set = shape?;
            add(&mut tensors, (m.hidden_name)(set.layer));
            probe_set = Some(set);
        }
    }
    let mut steer = None;
    // TODO(rusty-bends-overhaul): a load that steers in a kernel plans the readouts of the same load without
    // steering.
    if let (true, SteerAsk::Core(steer_file)) = (o.asks_steer(), steering) {
        // a patch file that cannot be read fails the load (no model could use it)
        let shape = match (cores.patcher, steer_file) {
            (false, _) => Err(no_cores(options::STEER_FLAG)),
            (true, None) => Err(format!("{}: no patch file is named for this model", options::STEER_FLAG)),
            (true, Some(src)) => {
                let st = crate::steer::load(src).map_err(|e| format!("{}: {e}", options::STEER_FLAG))?;
                steer_shape(m, lanes, st)
            }
        };
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide_tapped(options::STEER_FLAG, cores.patcher, shape.is_ok(), why)? {
            let st = shape?;
            for l in &st.patch.layers {
                add(&mut tensors, (m.hidden_name)(l.layer));
            }
            steer = Some(st);
        }
    }
    let mut wd = None;
    if o.watchdog {
        let flag = crate::circuit_breaker::NIC_FLAG;
        let fits = v::it_wd_ok(m.hidden_bf16, m.hidden, m.units, m.hidden_stride, fw::MAX_WD_ELEMS);
        let shape = match (cores.watchdog, fits) {
            (false, _) => Err(no_cores(flag)),
            (true, false) => Err(format!(
                "{flag}: the firmware scans BF16 rows of up to {} elements, whole words apart; this model's hidden state has {} ({}), rows {} bytes apart",
                fw::MAX_WD_ELEMS,
                m.hidden,
                if m.hidden_bf16 { "BF16" } else { "not BF16" },
                m.hidden_stride
            )),
            (true, true) => Ok(()),
        };
        let why = shape.as_ref().err().cloned().unwrap_or_default();
        if options::decide_tapped(flag, cores.watchdog, shape.is_ok(), why)? {
            shape?;
            add(&mut tensors, (m.hidden_name)(m.watchdog_unit));
            wd = Some(m.watchdog_unit);
        }
    }
    let mut capture = None;
    if o.capture_dir.is_some() {
        // the capture is a tool for one stream: its file holds one request's steps after another
        if !v::nc_feature_on(v::nc_feature(true, lanes == 1, true)) {
            return Err(format!("{} follows one request at a time: load with one lane (--parallel 1)", options::CAPTURE_FLAG));
        }
        let mut names = Vec::new();
        for t in &o.capture_tensors {
            let (unit, kind) = options::parse_tensor(t).ok_or_else(|| format!("{}: '{t}'", options::CAPTURE_TENSORS_FLAG))?;
            // the name is the model's own (`L<l>_..` for the layers of a plain stack, `A<a>_..` for
            // the applications of a looped block)
            if unit >= m.units || (kind == TapKind::Query && !m.attention_units.contains(&unit)) || m.tensor_name(unit, kind) != *t {
                return Err(format!(
                    "{}: '{t}' is not a step tensor of this model (its {}s are named like {})",
                    options::CAPTURE_TENSORS_FLAG,
                    m.unit.word(),
                    m.tensor_name(m.watchdog_unit, TapKind::Hidden)
                ));
            }
            // the capture copies each hidden row's BF16 values out of its stride
            if kind == TapKind::Hidden && m.hidden_stride < v::nc_bf16_row(m.hidden) {
                return Err(format!("{}: '{t}': a row stride of {} bytes does not hold {} BF16 values", options::CAPTURE_TENSORS_FLAG, m.hidden_stride, m.hidden));
            }
            let name = m.tensor_name(unit, kind);
            add(&mut tensors, name.clone());
            names.push(name);
        }
        capture = Some(names);
    }
    if tensors.is_empty() && capture.is_none() {
        // every feature asked for is off for this model
        return Ok(None);
    }
    Ok(Some(Want { tensors, radar, probes: probe_set, calibrate, steer, watchdog: wd, capture, lanes }))
}

/// The probes if they are for this model (its hidden size and a unit it has), or why not.
fn probes_shape(m: &TapModel, set: Arc<ProbeSet>) -> Result<Arc<ProbeSet>, String> {
    if !v::it_probes_take(m.hidden_bf16, set.hidden, set.layer, m.hidden, m.units, m.hidden_stride, fw::MAX_HIDDEN) {
        return Err(format!(
            "{}: the probes are for {} {} of a model with BF16 hidden states of {} values (the firmware holds up to {}); this model has {} {}s and {} (rows {} bytes apart)",
            options::PROBES_FLAG,
            m.unit.word(),
            set.layer,
            set.hidden,
            fw::MAX_HIDDEN,
            m.units,
            m.unit.word(),
            m.hidden,
            m.hidden_stride
        ));
    }
    Ok(set)
}

/// The patch if it is for this model (its hidden size, layers it has, a lane count the patcher
/// keeps a dose for), or why not. The shape rule of a layer's rows is the probes'
/// (`it_probes_take`): BF16 rows of the patch's width, a unit of the trunk, a stride that holds a
/// row.
// TODO(rusty-bends-overhaul): a patch is taken only when every one of its layers passes
// `it_probes_take` and the load's lanes are at most MAX_STEER_LANES (each lane then has a slot of
// its own in the control table).
fn steer_shape(m: &TapModel, lanes: u64, st: Arc<Steering>) -> Result<Arc<Steering>, String> {
    let p = &st.patch;
    let flag = options::STEER_FLAG;
    if let Some(l) = p.layers.iter().find(|l| !v::it_probes_take(m.hidden_bf16, p.hidden, l.layer, m.hidden, m.units, m.hidden_stride, fw::MAX_HIDDEN)) {
        return Err(format!(
            "{flag}: the patch '{}' reads {} {} of a model with BF16 hidden states of {} values (the firmware holds up to {}); this model has {} {}s and {} (rows {} bytes apart)",
            p.name,
            m.unit.word(),
            l.layer,
            p.hidden,
            fw::MAX_HIDDEN,
            m.units,
            m.unit.word(),
            m.hidden,
            m.hidden_stride
        ));
    }
    if lanes > fw::MAX_STEER_LANES {
        return Err(format!("{flag}: the patcher keeps a dose for up to {} lanes; this load has {lanes}", fw::MAX_STEER_LANES));
    }
    Ok(st)
}

/// What to do about an image that lacks a capability.
fn older_image() -> String {
    format!("build firmware/nic-core and give its image to {}", crate::nic::start::FLAG)
}

/// Whether the radar's firmware, an image that does `caps`, reads this model's attention
/// (`rd_take`), and if not, what of it the model misses.
pub fn radar_reads(m: &TapModel, caps: u32) -> Result<(), String> {
    let flag = options::RADAR_FLAG;
    if m.kstep_name.is_some() {
        if caps & fw::CAP_RADAR_PACKED == 0 {
            return Err(format!("{flag}: the NIC firmware image in use does not read packed 8-bit keys (--kv-cache int8): {}", older_image()));
        }
        if m.dh != PACKED_ROW {
            return Err(format!("{flag}: packed keys of {} channels have no table of places ({} have)", m.dh, PACKED_ROW));
        }
    }
    let in_order = m.query_order == QueryOrder::HeadGroupRows;
    let kv_known = v::rd_kv_known(m.kv_dtype);
    if !v::rd_take(in_order, kv_known, m.nkv, m.dh, m.gq, fw::MAX_KV_HEADS, fw::MAX_ROW_ELEMS, fw::MAX_GQ) {
        // the decision is rd_take's; the message names what of it the model misses
        if !in_order {
            return Err(format!("{flag}: the firmware does not read this engine's query blocks (their rows are in another order)"));
        }
        if !kv_known {
            return Err(format!("{flag}: this K/V cache element type is not supported (BF16 and FP8 E4M3 are)"));
        }
        return Err(format!(
            "{flag}: the firmware takes at most {} kv heads, {} elements per position (in groups of four) and {} query heads per kv head; the model has {} x {} and {}",
            fw::MAX_KV_HEADS,
            fw::MAX_ROW_ELEMS,
            fw::MAX_GQ,
            m.nkv,
            m.dh,
            m.gq
        ));
    }
    Ok(())
}

/// The radar's unit, chunk size and summaries per lane on this model, or why its shape does not
/// fit the radar (the unit, the limits of the firmware image, which does `caps`, the key element
/// type, the context, the lanes).
// TODO(rusty-bends-overhaul): a chunk of more than DEF_CHUNK_POS positions is picked only for an
// image with CAP_RADAR_WIDE, packed keys are taken only by one with CAP_RADAR_PACKED, and the
// configuration sent names the chunk's positions.
fn radar_shape(m: &TapModel, max_ctx: u64, lanes: u64, caps: u32) -> Result<RadarPick, String> {
    let flag = options::RADAR_FLAG;
    let o = options::get();
    let unit = match o.radar_layer {
        Some(l) => l,
        None => m.default_radar_unit.ok_or_else(|| format!("{flag}: the model has no attention {} the radar reads", m.unit.word()))?,
    };
    if !m.attention_units.contains(&unit) {
        return Err(format!("{} {unit}: not an attention {} of this model", options::RADAR_LAYER_FLAG, m.unit.word()));
    }
    radar_reads(m, caps)?;
    // every lane keeps its own range of the core's one table
    let per_cap = v::rd_lane_cap(fw::MAX_CHUNKS, lanes);
    let pick = |most: u64| CHUNK_SIZES.iter().copied().find(|&t| v::rd_chunk_ok(t, max_ctx, per_cap, m.kv_chunk, most));
    let most = if caps & fw::CAP_RADAR_WIDE != 0 { fw::MAX_CHUNK_POS } else { fw::DEF_CHUNK_POS };
    let tokens = pick(most).ok_or_else(|| {
        let why = if pick(fw::MAX_CHUNK_POS).is_some() { format!("; the NIC firmware image in use sums at most {most} positions each: {}", older_image()) } else { String::new() };
        format!("{flag}: no chunk size covers a context of {max_ctx} positions with {per_cap} summaries per lane ({} summaries, {lanes} lanes){why}", fw::MAX_CHUNKS)
    })?;
    Ok(RadarPick { unit, chunk_tokens: tokens, per_lane: v::rd_chunks_for(max_ctx, tokens), lanes })
}

/// The shape of the model's keys and queries as the radar's core is told it, for summaries of
/// `pos` positions.
fn core_shape(m: &TapModel, pos: u64) -> RadarShape {
    let packed = m.kstep_name.is_some();
    RadarShape {
        nkv: m.nkv as usize,
        dh: m.dh as usize,
        elem: kv_cache::elem_bytes(m.kv_dtype) as usize,
        gq: m.gq as usize,
        // one fixed-point unit = 2^-12 of a BF16 element; a one-byte code is its table value
        k_base: 122,
        // one q and one K multiplier per unit: every head's products share a scale
        hx: vec![0; m.nkv as usize],
        lut: if packed {
            (0..PACKED_ROW).map(|c| packed_code_place(c) as i32).collect()
        } else if v::kv_uses_fp8_qk(m.kv_dtype) {
            selftest::fp8_lut()
        } else {
            vec![0; 256]
        },
        pos,
        packed,
    }
}

// ---------------------------------------------------------------------------------------------
// The plan of the extra buffers
// ---------------------------------------------------------------------------------------------

/// The buffers a core reads through one window setting, by name, with the bytes each holds. The
/// plan gives each the room of `nc_window_room`; [`place`] puts it into that room once the
/// allocator has said where the room starts.
pub type CoreRead = BTreeMap<String, u64>;

fn room(acts: &mut BTreeMap<String, u64>, lens: &mut CoreRead, name: String, bytes: u64) {
    acts.insert(name.clone(), v::nc_window_room(bytes));
    lens.insert(name, bytes);
}

/// Places every buffer of `lens` in its room (`nc_window_place`) and checks that it lies in one
/// window there (`nc_in_window`): `addr` then holds the placed addresses. A buffer no place in its
/// room serves (one longer than half a window can be) fails the load, before a core is ever
/// given it.
pub fn place(lens: &CoreRead, addr: &mut BTreeMap<String, u64>) -> Result<(), String> {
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

/// Adds the further buffers of every tapped tensor (and the radar's summaries, the probes'
/// weights and the steering patcher's buffer) to a map of step activations. A tapped tensor the step graphs do not have is
/// refused.
pub fn plan(w: &Want, m: &TapModel, acts: &mut BTreeMap<String, u64>, with_summaries: bool) -> Result<CoreRead, String> {
    let mut lens = plan_alternates(&w.tensors, acts)?;
    if let (true, Some(r)) = (with_summaries, w.radar) {
        // a summary holds one signed byte per key element, whatever the cache's element type
        let row = v::rd_row_bytes(m.nkv, m.dh, fw::EXP_PAD);
        room(acts, &mut lens, RADAR_SUM.to_string(), v::nc_rows_bytes(r.cap(), row));
    }
    if let (true, Some(set)) = (with_summaries, &w.probes) {
        room(acts, &mut lens, PROBE_W.to_string(), v::nc_rows_bytes(set.probes.len() as u64, set.hidden));
    }
    if let (true, Some(st)) = (with_summaries, &w.steer) {
        room(acts, &mut lens, STEER_BUF.to_string(), steer_buf_bytes(st.patch.rows(), st.patch.hidden));
    }
    Ok(lens)
}

/// The further buffers of `tensors` alone (the verify steps', a batched step's). Every buffer of
/// a tapped tensor, its own included, gets the room to lie in one window.
pub fn plan_alternates(tensors: &[String], acts: &mut BTreeMap<String, u64>) -> Result<CoreRead, String> {
    let mut lens = CoreRead::new();
    for t in tensors {
        let bytes = *acts.get(t).ok_or_else(|| format!("the decode step has no tensor {t} to tap"))?;
        room(acts, &mut lens, t.clone(), bytes);
        for slot in 1..tap_slots() {
            room(acts, &mut lens, alt_name(t, slot), bytes);
        }
    }
    Ok(lens)
}

/// The address of buffer `slot` of the step tensor `name` in `addr` (slot 0 is the tensor's own
/// buffer, slot `s > 0` its alternate [`alt_name`]); `None` when `addr` holds no such buffer.
pub fn slot_addr(addr: &BTreeMap<String, u64>, name: &str, slot: u64) -> Option<u64> {
    if slot > 0 {
        addr.get(&alt_name(name, slot)).copied()
    } else {
        addr.get(name).copied()
    }
}

/// Binds the tapped tensors `names` in the pool of a launch that writes buffer `slot` of each
/// (`nc_tap_slot`, `it_turn_slot`); slot 0 is the tensor's own buffer.
pub fn bind_slot(names: &[String], addr: &BTreeMap<String, u64>, slot: u64, pool: &mut BTreeMap<String, u64>) {
    for t in names {
        if let Some(a) = slot_addr(addr, t, slot) {
            pool.insert(t.clone(), a);
        }
    }
}

/// Binds buffer `slot` of each tapped tensor in `names` into the bindings `map` of a prepared
/// launch, for the tensors the launch's recipe has (`map` holds exactly the recipe's tensors).
pub fn rebind(map: &mut BTreeMap<String, u64>, names: &[String], addr: &BTreeMap<String, u64>, slot: u64) {
    let mut pool = BTreeMap::new();
    bind_slot(names, addr, slot, &mut pool);
    for (n, a) in pool {
        if let Some(e) = map.get_mut(&n) {
            *e = a;
        }
    }
}

/// The first image or video position of a prompt for a model with the vision tower `vision`
/// (`u64::MAX`: none, or no vision tower).
pub fn first_image(vision: Option<&crate::vision::vit::VisionTower>, ids: &[i32]) -> u64 {
    vision.map_or(u64::MAX, |vt| first_media(ids, vt.spec().image_token_id, vt.spec().video_token_id))
}

/// The first position of `ids` holding the image token `img` or the video token `vid`
/// (`u64::MAX`: none).
pub fn first_media(ids: &[i32], img: i32, vid: i32) -> u64 {
    ids.iter().position(|&t| t == img || t == vid).map_or(u64::MAX, |p| p as u64)
}

/// The tapped tensors of a path whose step tensors carry name prefixes (a batched step's slots):
/// every `prefix + tensor` that `acts` holds, in the order of `tensors`, then of `prefixes`.
pub fn path_tensors(tensors: &[String], prefixes: &[String], acts: &BTreeMap<String, u64>) -> Vec<String> {
    let mut out = Vec::new();
    for t in tensors {
        for p in prefixes {
            let name = format!("{p}{t}");
            if acts.contains_key(&name) && !out.contains(&name) {
                out.push(name);
            }
        }
    }
    out
}

/// The names an engine whose tapped tensors are compiler intermediates exposes in its step
/// graphs (`GraphBuilder::expose`): every tapped tensor, and each with the name prefix of a slot
/// of a batched step (`slot_prefixes`). A graph exposes the ones it has.
pub fn exposed_names(tensors: &[String], slot_prefixes: &[String]) -> Vec<String> {
    let mut out: Vec<String> = tensors.to_vec();
    for p in slot_prefixes {
        out.extend(tensors.iter().map(|t| format!("{p}{t}")));
    }
    out
}

/// [`Taps::launch`] of a load's taps; without taps, the tensors' own buffers (slot 0) in the
/// first pair, nothing counted. (An engine that picks a prepared tap launch by `slot` must find
/// the untapped launch there: no other slot is prepared without taps.)
pub fn launch_of(t: Option<&mut Taps>, ahead: bool, parity: usize) -> Launch {
    match t {
        Some(t) => t.launch(ahead, parity),
        None => Launch { n: 0, slot: 0, second: false, ahead },
    }
}

/// [`Taps::launch_turn`] of a load's taps; without taps, the tensors' own buffers, nothing
/// counted.
pub fn launch_turn_of(t: Option<&mut Taps>, ahead: bool) -> Launch {
    match t {
        Some(t) => t.launch_turn(ahead),
        None => Launch { n: 0, slot: 0, second: false, ahead },
    }
}

/// Binds the tapped tensors in the pool of a launch of step parity `parity`, in the first or the
/// second pair of four launches (`second`; always the first where nothing is launched ahead):
/// buffer `nc_tap_slot` of each.
pub fn bind(names: &[String], addr: &BTreeMap<String, u64>, parity: usize, second: bool, pool: &mut BTreeMap<String, u64>) {
    bind_slot(names, addr, v::nc_tap_slot(parity == 1, second), pool);
}

// ---------------------------------------------------------------------------------------------
// The runtime
// ---------------------------------------------------------------------------------------------

/// What a decode-step launch is to the taps: its number among the engine's launches, the buffer
/// of each tapped tensor it writes, and whether its prepared launch is the second pair's.
#[derive(Debug, Clone, Copy, Default)]
pub struct Launch {
    pub n: u64,
    pub slot: u64,
    pub second: bool,
    pub ahead: bool,
}

/// Which set of step buffers a step ran in (an engine's loops may have their own).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Path {
    /// The non-speculative step.
    K0,
    /// The verify step of a speculative loop.
    Verify,
    /// A batched step of several lanes.
    Batched,
}

impl Path {
    fn code(self) -> u32 {
        match self {
            Path::K0 => 0,
            Path::Verify => 1,
            Path::Batched => 2,
        }
    }
}

/// One lane's part of a collected decode step.
#[derive(Debug, Clone, Copy)]
pub struct LaneStep<'a> {
    pub lane: usize,
    /// The name prefix of the lane's own step tensors on a batched path (its query block); empty
    /// on a path of one stream.
    pub prefix: &'a str,
    /// The lane's first row in the step's hidden rows (a batched step holds every lane's rows,
    /// slot after slot), and its rows per query head.
    pub row0: u64,
    pub trows: u64,
    /// The lane's accepted rows, in the order of the tokens they read (a tree step's accepted
    /// rows are not contiguous).
    pub rows: &'a [u32],
    /// The context position of the first accepted token.
    pub cursor: u64,
    /// Context positions whose keys are final after the step (`it_final_rows`).
    pub valid: u64,
    /// Row `i` read token `toks_in[i]` and gave `toks_out[i]`; `top1[i]`: the log-probability of
    /// that token where the request asked for it.
    pub toks_in: &'a [i32],
    pub toks_out: &'a [i32],
    pub top1: &'a [f32],
}

/// One slot of a batched launch, in the launch's slot order: its lane, its rows per query head,
/// and what the step gave the lane when its step is reported (`None`: a slot whose request ended
/// or failed in the step; its rows still come before the next slot's).
#[derive(Debug, Clone)]
pub struct SlotStep {
    pub lane: usize,
    pub trows: u64,
    pub out: Option<SlotOut>,
}

/// What a batched step gave one lane: its accepted rows (indices in the slot), the context
/// position of the first, the positions whose keys are final after it, and the tokens each
/// accepted row read and gave.
#[derive(Debug, Clone, Default)]
pub struct SlotOut {
    pub rows: Vec<u32>,
    pub cursor: u64,
    pub valid: u64,
    pub toks_in: Vec<i32>,
    pub toks_out: Vec<i32>,
}

/// The first row of each slot of a batched step whose slots hold `trows` rows each, in slot
/// order: the slots lie one after the other from row 0, where the step packs them
/// (`it_next_row0`, equal to the packing's `ln_pack_end`).
pub fn slot_row0s(trows: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let mut row0 = 0;
    trows
        .into_iter()
        .map(|t| {
            let at = row0;
            row0 = v::it_next_row0(row0, t);
            at
        })
        .collect()
}

/// The rows of a lane a core is given, as indices of the step tensor: `it_row` of each accepted
/// row that `it_lane_row_ok` keeps, at most `it_rows_taken` of them.
pub fn core_rows(row0: u64, width: u64, rows: &[u32]) -> Vec<u32> {
    let n = v::it_rows_taken(rows.len() as u64, fw::MAX_ROWS) as usize;
    rows.iter()
        .take(n)
        .map(|&i| u64::from(i))
        .take_while(|&i| v::it_lane_row_ok(row0, width, i, fw::MAX_STEP_ROWS))
        .map(|i| v::it_row(row0, i) as u32)
        .collect()
}

/// The rows of a step's buffer the NaN watchdog scans for a lane whose block starts at row
/// `row0` and is `width` rows wide: its accepted rows up to the first past the width (as
/// [`core_rows`]), with no cap on the
/// count or on the row (the scan is split into requests the core takes, `watchdog::scan_parts`).
pub fn watchdog_rows(row0: u64, width: u64, rows: &[u32]) -> Vec<u64> {
    // TODO(rusty-bends-overhaul): every accepted row below the lane's width is listed, at
    // row0 + its index, so no lane of a batched step goes unscanned.
    rows.iter().map(|&i| u64::from(i)).take_while(|&i| i < width).map(|i| v::it_row(row0, i)).collect()
}

/// The rows `0..n` (a chain's accepted rows, each at its own position).
pub fn first_rows(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// Of a step's accepted rows (`rows[i]` = the row of the token at position `cursor + i`), how
/// many hold final keys once the step is collected (`it_final_rows`): the ones up to the first
/// row that does not lie at its own position (a tree slot, which the next step moves).
pub fn final_rows(rows: &[u32]) -> u64 {
    let in_place = rows.iter().enumerate().take_while(|&(i, &r)| r as usize == i).count() as u64;
    v::it_final_rows(rows.len() as u64, in_place)
}

/// What a chain step (a verify of drafts, or a single row) gave one lane, for a report: the step
/// read `tok` at `cursor` and emitted `em` (its accepted drafts, then the bonus token; a negative
/// value ends the list), of which the loop handed the first `handed` to the client. Its reported
/// rows are its first `n`, one per token handed over: row 0 read `tok`, row `i` the draft the step
/// accepted as its token `i - 1`. A token the client never receives (past the request's budget,
/// after its end-of-text token, or one the circuit breaker stopped at) gives no readout: `handed`
/// is the loop's own count of the tokens it handed over, so the cut is the hand-out's, not a
/// second rule.
pub fn chain_out(cursor: u64, tok: i32, em: &[i32], handed: usize) -> SlotOut {
    let n = em.iter().take(handed).take_while(|&&t| t >= 0).count();
    let toks_out = em[..n].to_vec();
    let mut toks_in = vec![tok];
    toks_in.extend_from_slice(&toks_out[..n.saturating_sub(1)]);
    let rows = first_rows(n);
    let valid = cursor + final_rows(&rows);
    SlotOut { rows, cursor, valid, toks_in, toks_out }
}

/// What a lane had before the loop handed a chain step's tokens over: the context position of
/// the step's first row, the token that row read, and how many tokens the request had handed over
/// (`had`). A batched loop takes it before its lanes take a launch's tokens and reports the step
/// after ([`Handing::out`]), so a lane's readouts are those of the tokens it handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handing {
    pub cursor: u64,
    pub tok: i32,
    pub had: usize,
}

impl Handing {
    /// What the step that emitted `em` gave the lane, now that its request has handed `now`
    /// tokens over in all ([`chain_out`]); `None` when the step handed none over.
    pub fn out(&self, now: usize, em: &[i32]) -> Option<SlotOut> {
        let handed = now.saturating_sub(self.had);
        (handed > 0).then(|| chain_out(self.cursor, self.tok, em, handed))
    }
}

struct Tap {
    name: String,
    kind: TapKind,
    unit: u64,
}

struct Capture {
    file: std::io::BufWriter<std::fs::File>,
    path: std::path::PathBuf,
    names: Vec<String>,
    steps: u64,
}

/// A lane's request, as the taps know it.
#[derive(Default)]
struct LaneState {
    tap: Option<InsightTap>,
    breaker: Option<Arc<Breaker>>,
    prompt_len: u64,
    /// Steps of the request so far (what a readout shows as its step).
    step: u64,
    /// Context positions whose rows are final (the prompt, then the accepted rows of each step).
    valid: u64,
    /// Steering was on for the lane when its request began: its steps are reported also when the
    /// request asked for no readout.
    steer_on: bool,
    /// The dose the lane's projection runs with (`None`: the engine's steps apply none).
    steer_applied: Option<f32>,
    /// The tokens the radar's summaries of this lane were made from, and the first image
    /// position in them.
    ctx: Vec<i32>,
    ctx_first_image: u64,
    /// The form of the positions in those rows.
    ctx_form: crate::engine::rope::Positions,
}

/// The tokens of a lane's summarised context after a step whose first row is at `cursor` and
/// whose accepted rows read `toks`: they are replaced from `cursor` on where the step continues
/// them (`it_ctx_continues`), and stay as they are after a gap (steps that gave no readout), so
/// every token stays at its own position.
fn ctx_step(ctx: &mut Vec<i32>, cursor: u64, toks: &[i32]) {
    if v::it_ctx_continues(ctx.len() as u64, cursor) {
        ctx.truncate(cursor as usize);
        ctx.extend_from_slice(toks);
    }
}

/// The step taps of a load.
pub struct Taps {
    model: TapModel,
    taps: Vec<Tap>,
    /// Each tapped tensor's buffers by slot, by path and tensor name.
    addrs: BTreeMap<(Path, String), Vec<u64>>,
    radar: Option<Radar>,
    reader: Option<MindReader>,
    steer: Option<Steerer>,
    /// The circuit breaker's watchdog and the unit whose output it scans.
    watchdog: Option<(Watchdog, u64)>,
    capture: Option<Capture>,
    /// Decode-step launches the engine has made, counted before each is submitted (the clock of
    /// `nc_fresh`). Never reset: a reader's launch number stays comparable across requests.
    launched: Arc<AtomicU64>,
    /// Where the launches of a loop that launches ahead are in their cycle of four.
    turn: v::NcTurn,
    /// The kind of loop the last counted launch was made by.
    /// The kind of the last launch (`it_same_kind`): its buffer picked by turn, and launched
    /// ahead. `None` after a launch the taps were not told about (the clock already moved).
    last_kind: Option<(bool, bool)>,
    lanes: Vec<LaneState>,
}

fn slots(addr: &BTreeMap<String, u64>, name: &str) -> Option<Vec<u64>> {
    let mut out = vec![*addr.get(name)?];
    for slot in 1..tap_slots() {
        out.push(*addr.get(&alt_name(name, slot))?);
    }
    Some(out)
}

impl Taps {
    /// Builds the taps from the allocated step buffers, starts the features' threads and opens
    /// the capture file. `k0`: the non-speculative step's buffers by name (the radar's summaries
    /// and the probes' weights among them); `kcaches`: each lane's key cache of the radar's unit.
    pub fn build(w: &Want, m: &TapModel, k0: &BTreeMap<String, u64>, kcaches: Vec<impl Into<KeyCache>>, dev: &HpuDevice, verbose: bool) -> Result<Self, String> {
        let kcaches: Vec<KeyCache> = kcaches.into_iter().map(Into::into).collect();
        let mut taps = Vec::new();
        for t in &w.tensors {
            let (unit, kind) = (0..m.units)
                .find_map(|u| {
                    if (m.hidden_name)(u) == *t {
                        Some((u, TapKind::Hidden))
                    } else if (m.query_name)(u) == *t {
                        Some((u, TapKind::Query))
                    } else {
                        None
                    }
                })
                .ok_or_else(|| format!("{t}: not a step tensor of the {} engine", m.family))?;
            taps.push(Tap { name: t.clone(), kind, unit });
        }
        let launched = Arc::new(AtomicU64::new(0));
        let mut radar = None;
        if let Some(r) = w.radar {
            if kcaches.len() as u64 != r.lanes {
                return Err(format!("the radar reads {} lanes' key caches; {} were given", r.lanes, kcaches.len()));
            }
            let geo = RadarGeometry {
                layer: r.unit,
                setup: RadarSetup {
                    shape: core_shape(m, r.chunk_tokens),
                    cap: r.cap(),
                    sum_addr: *k0.get(RADAR_SUM).ok_or("the radar's summary buffer was not planned")?,
                },
                chunk_tokens: r.chunk_tokens,
                kv_chunk: m.kv_chunk,
                kcaches,
                staging: None,
            };
            let core = dev.nic_cores().and_then(|c| c.radar.clone()).ok_or("the radar's NIC core does not answer")?;
            if verbose {
                eprintln!(
                    "[gaudium] context radar: {} {}, {} keys per position ({}), one summary per {} positions, up to {} summaries per lane x {} lanes ({:.2} MiB), on NIC core ARC {}",
                    m.unit.word(),
                    r.unit,
                    m.nkv * m.dh,
                    if m.kstep_name.is_some() {
                        "packed 8-bit"
                    } else if v::kv_uses_fp8_qk(m.kv_dtype) {
                        "FP8"
                    } else {
                        "BF16"
                    },
                    r.chunk_tokens,
                    r.per_lane,
                    r.lanes,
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
            let core = dev.nic_cores().and_then(|c| c.probes.clone()).ok_or("the mind reader's NIC core does not answer")?;
            let setup = ProbeSetup { probes: set.probes.len() as u64, hidden: set.hidden, x_base: set.x_base, w_addr };
            if verbose {
                eprintln!(
                    "[gaudium] mind reader: {} probes on the output of {} {} ({}), {:.1} KiB of weights, on NIC core ARC {}",
                    set.probes.len(),
                    m.unit.word(),
                    set.layer,
                    set.probes.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", "),
                    setup.w_bytes() as f64 / 1024.0,
                    fw::ARC_PROBES
                );
            }
            reader = Some(MindReader::start(Arc::clone(set), setup, core, Arc::clone(&launched))?);
        }
        let mut steer = None;
        if let Some(st) = &w.steer {
            let p = &st.patch;
            let buf_addr = *k0.get(STEER_BUF).ok_or("the steering buffer was not planned")?;
            // the control table (cleared again by the core when it is configured), then the rows
            let mut bytes = vec![0u8; fw::CT_BYTES as usize];
            bytes.extend(p.weight_bytes());
            dev.copy_h2d_sync(&bytes, buf_addr).map_err(|e| format!("upload the steering directions: {e}"))?;
            let core = dev.nic_cores().and_then(|c| c.patcher.clone()).ok_or("the steering NIC core does not answer")?;
            let setup = SteerSetup {
                layers: p.layers.len() as u64,
                hidden: p.hidden,
                x_base: p.x_base,
                trigger: p.trigger as u64,
                rule: p.rule_fixed(),
                lanes: w.lanes.max(1),
                reads: p.prompt.len() as u64,
                read_thr: p.reads_fixed(),
                buf_addr,
            };
            if verbose {
                let c = st.control();
                eprintln!(
                    "[gaudium] steering: patch '{}' on the output of {}s {} (rule on {} {}), {:.1} KiB of directions and control table, on NIC core ARC {}; {}",
                    p.name,
                    m.unit.word(),
                    p.layer_numbers().iter().map(u64::to_string).collect::<Vec<_>>().join(", "),
                    m.unit.word(),
                    p.layers[p.trigger].layer,
                    setup.buf_bytes() as f64 / 1024.0,
                    fw::ARC_PATCHER,
                    if c.enabled { format!("on ({})", c.mode.word()) } else { "off until it is turned on".to_string() }
                );
            }
            steer = Some(Steerer::start(Arc::clone(st), setup, core, Arc::clone(&launched))?);
        }
        let mut wd = None;
        if let Some(unit) = w.watchdog {
            let core = dev.nic_cores().and_then(|c| c.watchdog.clone()).ok_or("the circuit breaker's NIC core does not answer")?;
            let setup = WatchdogSetup { elems: m.hidden, stride: m.hidden_stride };
            if verbose {
                eprintln!(
                    "[gaudium] circuit breaker: NaN / infinity scan of the output of {} {unit} ({} values per row) on NIC core ARC {}",
                    m.unit.word(),
                    m.hidden,
                    fw::ARC_WATCHDOG
                );
            }
            wd = Some((Watchdog::start(setup, core, Arc::clone(&launched))?, unit));
        }
        let mut capture = None;
        if let Some(names) = &w.capture {
            capture = Some(open_capture(m, &taps, names, verbose)?);
        }
        let mut addrs = BTreeMap::new();
        for t in &taps {
            if let Some(s) = slots(k0, &t.name) {
                addrs.insert((Path::K0, t.name.clone()), s);
            }
        }
        Ok(Self {
            model: m.clone(),
            taps,
            addrs,
            radar,
            reader,
            steer,
            watchdog: wd,
            capture,
            launched,
            turn: v::NcTurn::NcTurn0,
            last_kind: None,
            lanes: (0..w.lanes.max(1)).map(|_| LaneState { ctx_first_image: u64::MAX, ..LaneState::default() }).collect(),
        })
    }

    /// Registers the buffers of another path's step tensors (a verify step's, a batched step's):
    /// every tapped tensor `prefix + name` that `addr` has with its further buffers.
    pub fn add_path(&mut self, path: Path, addr: &BTreeMap<String, u64>, prefixes: &[String]) {
        for t in &self.taps {
            for p in prefixes {
                let name = format!("{p}{}", t.name);
                if let Some(s) = slots(addr, &name) {
                    self.addrs.insert((path, name), s);
                }
            }
        }
    }

    /// The tapped tensors' names (what a launch binds).
    pub fn tensor_names(&self) -> Vec<String> {
        self.taps.iter().map(|t| t.name.clone()).collect()
    }

    fn addr(&self, path: Path, name: &str, slot: u64) -> Option<u64> {
        self.addrs.get(&(path, name.to_string())).and_then(|a| a.get(slot as usize).copied())
    }

    /// Counts a decode-step launch, before it is submitted. `ahead`: the loop keeps two launches
    /// in flight; `parity`: the launch's step parity.
    pub fn launch(&mut self, ahead: bool, parity: usize) -> Launch {
        self.switch_kind(false, ahead);
        let second = v::nc_launch_second(ahead, self.turn);
        if ahead {
            self.turn = v::nc_turn_next(self.turn);
        }
        let n = self.launched.fetch_add(1, Ordering::AcqRel);
        Launch { n, slot: v::nc_tap_slot(parity == 1, second), second, ahead }
    }

    /// Counts a batched launch, before it is submitted: its lanes have state parities of their
    /// own, so the launch's turn picks the buffer it writes (`it_turn_slot`).
    pub fn launch_turn(&mut self, ahead: bool) -> Launch {
        self.switch_kind(true, ahead);
        let t = self.turn;
        self.turn = v::nc_turn_next(t);
        let n = self.launched.fetch_add(1, Ordering::AcqRel);
        Launch { n, slot: v::it_turn_slot(ahead, t), second: v::nc_launch_second(ahead, t), ahead }
    }

    /// A launch of `turn` / `ahead` (`it_same_kind`): after a launch of another kind, which wrote
    /// the buffers in another order, nothing outstanding counts (`it_kind_gap`).
    fn switch_kind(&mut self, turn: bool, ahead: bool) {
        if let Some((was_turn, was_ahead)) = self.last_kind.replace((turn, ahead)) {
            self.launched.fetch_add(v::it_kind_gap(was_turn, was_ahead, turn, ahead), Ordering::AcqRel);
        }
    }

    /// A launch that writes tapped tensors without being reported (a one-row prompt, a drafter's
    /// pass over the trunk's buffers): whatever a reader holds of earlier launches no longer
    /// counts.
    pub fn stray(&mut self) {
        self.launched.fetch_add(tap_slots(), Ordering::AcqRel);
        self.last_kind = None;
    }

    /// The positions the rows of `lane`'s next request have (`engine/rope.rs`), said before
    /// [`Self::begin_request`]: summaries of rows in the other form are none of its own.
    pub fn positions(&mut self, lane: usize, form: crate::engine::rope::Positions) {
        if let Some(st) = self.lanes.get_mut(lane) {
            if std::mem::replace(&mut st.ctx_form, form) != form {
                st.ctx.clear();
            }
        }
    }

    /// A request begins on `lane`: the radar keeps the lane's summaries that are still good for
    /// this prompt, and stops reading the lane's key cache until this request says which rows are
    /// written. Every request says so, also one that asks for no readout: its prefill writes the
    /// same cache. `first_image`: the prompt's first image position (`u64::MAX`: none). `ask`: the
    /// request's own steering control (`gaudium_steer`).
    pub fn begin_request(&mut self, lane: usize, prompt_ids: &[i32], first_image: u64, tap: Option<InsightTap>, ask: Option<crate::steer::Ask>, breaker: Option<Arc<Breaker>>) -> Result<(), String> {
        // whatever a reader still holds of an earlier request's launches no longer counts
        self.launched.fetch_add(tap_slots(), Ordering::AcqRel);
        if self.lanes.len() == 1 {
            // one stream: its loops start their cycle afresh
            self.turn = v::NcTurn::NcTurn0;
            self.last_kind = None;
        }
        let Some(st) = self.lanes.get_mut(lane) else {
            return Err(format!("the taps have no lane {lane}"));
        };
        st.step = 0;
        st.prompt_len = prompt_ids.len() as u64;
        st.valid = st.prompt_len;
        st.tap = tap;
        st.breaker = breaker;
        st.steer_on = false;
        if let Some(s) = &self.steer {
            // the lane's mode: the live control, with the request's own on top
            st.steer_on = nic_steer::control_for(&s.steering.control(), ask.as_ref(), &s.steering).enabled;
            s.begin(lane, ask);
        }
        if let Some(r) = &self.radar {
            let lcp = st.ctx.iter().zip(prompt_ids).take_while(|(a, b)| a == b).count() as u64;
            let keep = v::rd_keep(lcp, st.ctx_first_image.min(first_image), r.summarised(lane), r.geo.chunk_tokens);
            st.ctx = prompt_ids.to_vec();
            st.ctx_first_image = first_image;
            r.begin(lane, keep, 0);
        }
        if let (Some((w, _)), Some(_)) = (&self.watchdog, &st.breaker) {
            w.begin(lane);
        }
        if let Some(c) = self.capture.as_mut() {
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

    /// The prefill of `lane` has written and synchronised the key rows `[0, rows)` of the prompt
    /// (a tile's end, or the whole prompt): the radar may summarise them, beside the rest of the
    /// prefill.
    pub fn prefill_rows(&self, lane: usize, rows: u64) {
        if let (Some(r), Some(st)) = (&self.radar, self.lanes.get(lane)) {
            if st.tap.is_some() {
                r.valid(lane, rows);
            }
        }
    }

    /// Steering: the dose the projection of `lane` runs with from the next launch on (an engine
    /// that applies the dose says so at every write of the lane's dose cell, with no launch of
    /// the lane queued: every step collected before the write ran with the dose before it).
    pub fn steer_applied(&mut self, lane: usize, dose: f32) {
        if let Some(st) = self.lanes.get_mut(lane) {
            st.steer_applied = Some(dose);
        }
    }

    /// Steering: the request of `lane` shows its readings (it has a tap).
    pub fn steer_reads(&self, lane: usize) -> bool {
        self.steer.is_some() && self.lanes.get(lane).is_some_and(|st| st.tap.is_some())
    }

    /// Steering: the prompt boundary of `lane`'s request (`nic::steer::Steerer::prompt`): row
    /// `row` of the trigger layer's rows at `addr`, before the projection, with the patch's
    /// prompt reading `reading` (`None`: the trigger layer's own).
    pub fn steer_prompt(&self, lane: usize, addr: u64, row: u32, reading: Option<usize>) -> Option<nic_steer::PromptRead> {
        let s = self.steer.as_ref()?;
        let st = self.lanes.get(lane)?;
        s.prompt(lane, st.tap.clone(), addr, self.model.hidden_stride, row, reading, st.steer_applied.unwrap_or(0.0))
    }

    /// The prefill of `lane` starts again from the prompt's first row (steering armed at the
    /// boundary of a prompt of several tiles): the radar's summaries of the lane are of key rows
    /// that are written anew.
    pub fn prefill_restart(&self, lane: usize) {
        if let (Some(r), Some(st)) = (&self.radar, self.lanes.get(lane)) {
            if st.tap.is_some() {
                r.begin(lane, 0, 0);
            }
        }
    }

    /// The request of `lane` asked for readouts, or steering is on for it.
    pub fn reads(&self, lane: usize) -> bool {
        self.lanes.get(lane).is_some_and(|st| st.tap.is_some() || st.breaker.is_some() || st.steer_on)
    }

    /// A collected step of `lane` gives no readout, for `why` (a loop that cannot report it): its
    /// request's tap says so.
    pub fn no_readout(&mut self, lane: usize, why: &str) {
        if let Some(st) = self.lanes.get_mut(lane) {
            st.step += 1;
            if let Some(t) = &st.tap {
                t.no_readout(why);
            }
        }
    }

    /// One collected decode step of path `path`, launched as `tl`, with the part of each lane it
    /// served. `dev`: for the capture's read-back and the watchdog's test hook.
    pub fn step(&mut self, dev: &HpuDevice, path: Path, tl: Launch, parts: &[LaneStep]) -> Result<(), String> {
        let ring = v::nc_tap_ring(tl.ahead);
        for p in parts {
            let Some(st) = self.lanes.get_mut(p.lane) else { continue };
            let shown = st.step;
            st.step += 1;
            st.valid = p.valid;
            let gen_from = |tap: &InsightTap| tap.base() + p.cursor.saturating_sub(st.prompt_len);
            let n_acc = p.rows.len();
            // a core is given the step when it fits and names rows (`it_step_give`)
            let give = |rows: &[u32]| v::it_step_give(p.trows, rows.len() as u64, fw::MAX_STEP_ROWS);
            if let (Some(r), Some(tap)) = (&self.radar, &st.tap) {
                let name = format!("{}{}", p.prefix, (self.model.query_name)(r.geo.layer));
                let qb = self.addrs.get(&(path, name)).and_then(|a| a.get(tl.slot as usize).copied());
                // the query block is the lane's own: its rows are numbered from 0
                let rows = core_rows(0, p.trows, p.rows);
                if let (Some(qb_addr), true) = (qb, give(&rows)) {
                    // the tokens of the summarised context: a step extends them only where it
                    // continues them (after a step that gave no readout they end before its
                    // cursor, and stay there: a token at a wrong position would let `rd_keep`
                    // keep a summary of text that is not in the next prompt)
                    ctx_step(&mut st.ctx, p.cursor, &p.toks_in[..n_acc.min(p.toks_in.len())]);
                    r.step(radar::StepJob {
                        lane: p.lane,
                        tap: tap.clone(),
                        launch: tl.n,
                        ring,
                        step: shown,
                        qb_addr,
                        trows: p.trows,
                        rows,
                        gen_from: gen_from(tap),
                        valid: p.valid,
                    });
                } else if let Some(t) = &st.tap {
                    t.no_readout("a step's query rows are past what the radar's core reads");
                }
            }
            if let (Some(m), Some(tap)) = (&self.reader, &st.tap) {
                let name = (self.model.hidden_name)(m.set.layer);
                let hid = self.addrs.get(&(path, name)).and_then(|a| a.get(tl.slot as usize).copied());
                let rows = core_rows(p.row0, p.trows, p.rows);
                if let (Some(tap_addr), true) = (hid, give(&rows)) {
                    m.step(probes::StepJob {
                        tap: tap.clone(),
                        launch: tl.n,
                        ring,
                        step: shown,
                        tap_addr,
                        stride: self.model.hidden_stride,
                        rows,
                        gen_from: gen_from(tap),
                        base: tap.base(),
                    });
                } else {
                    tap.no_readout("a step's hidden rows are past what the mind reader's core reads");
                }
            }
            if let (Some(s), true) = (&self.steer, st.tap.is_some() || st.steer_on) {
                let rows = core_rows(p.row0, p.trows, p.rows);
                // every layer of the patch has its rows in a buffer of this path, or none is read
                let taps: Option<Vec<u64>> = s
                    .steering
                    .patch
                    .layers
                    .iter()
                    .map(|l| self.addrs.get(&(path, (self.model.hidden_name)(l.layer))).and_then(|a| a.get(tl.slot as usize).copied()))
                    .collect();
                if let (Some(taps), true) = (taps, give(&rows)) {
                    s.step(nic_steer::StepJob {
                        lane: p.lane,
                        tap: st.tap.clone(),
                        launch: tl.n,
                        ring,
                        step: shown,
                        taps,
                        stride: self.model.hidden_stride,
                        rows,
                        gen_from: st.tap.as_ref().map_or(p.cursor.saturating_sub(st.prompt_len), &gen_from),
                        base: st.tap.as_ref().map_or(0, InsightTap::base),
                        applied: st.steer_applied,
                    });
                } else if let Some(t) = &st.tap {
                    t.no_readout("a step's hidden rows are past what the steering core reads");
                }
            }
            if let (Some((w, unit)), Some(b)) = (&self.watchdog, &st.breaker) {
                let name = (self.model.hidden_name)(*unit);
                let hid = self.addrs.get(&(path, name)).and_then(|a| a.get(tl.slot as usize).copied());
                // every accepted row of the lane, wherever it lies in the batched step: rows past
                // the core's row list go in further requests from a later address (#362)
                let rows = watchdog_rows(p.row0, p.trows, p.rows);
                if let (Some(addr), false) = (hid, rows.is_empty()) {
                    let (parts, unscanned) = watchdog::scan_parts(addr, self.model.hidden_stride, 2 * self.model.hidden, &rows);
                    if let (Some(part), Some(_)) = (parts.first(), crate::circuit_breaker::test_nan_step().filter(|&s| s == shown)) {
                        // the test hook: a NaN in this step's first scanned row, which nothing reads after the step
                        let at = part.addr + u64::from(part.rows[0]) * self.model.hidden_stride + 2 * crate::circuit_breaker::TEST_NAN_ELEM;
                        dev.copy_h2d_sync(&crate::circuit_breaker::TEST_NAN_BITS.to_le_bytes(), at)
                            .map_err(|e| format!("{}: {e}", crate::circuit_breaker::TEST_NAN_ENV))?;
                        eprintln!("[gaudium] {}: a NaN planted in the row the NIC core scans for decode step {shown}", crate::circuit_breaker::TEST_NAN_ENV);
                    }
                    w.step(watchdog::StepJob { lane: p.lane, breaker: Arc::clone(b), launch: tl.n, ring, step: shown, parts, unscanned });
                }
            }
        }
        if self.capture.is_some() {
            if let Some(p) = parts.first() {
                self.capture_step(dev, path, tl, p)?;
            }
        }
        Ok(())
    }

    /// One collected batched launch `tl` on path `path` with its slots in slot order: slot `j`'s
    /// query block is `prefix(j)` + the unit's name, and its hidden rows start at its
    /// [`slot_row0s`] row. Only the slots with an outcome are reported.
    pub fn step_slots(&mut self, dev: &HpuDevice, path: Path, tl: Launch, slots: &[SlotStep], prefix: &dyn Fn(u64) -> String) -> Result<(), String> {
        let row0s = slot_row0s(slots.iter().map(|s| s.trows));
        let prefixes: Vec<String> = (0..slots.len() as u64).map(prefix).collect();
        let parts: Vec<LaneStep> = slots
            .iter()
            .zip(&row0s)
            .zip(&prefixes)
            .filter_map(|((s, &row0), pfx)| {
                s.out.as_ref().map(|o| LaneStep {
                    lane: s.lane,
                    prefix: pfx,
                    row0,
                    trows: s.trows,
                    rows: &o.rows,
                    cursor: o.cursor,
                    valid: o.valid,
                    toks_in: &o.toks_in,
                    toks_out: &o.toks_out,
                    top1: &[],
                })
            })
            .collect();
        self.step(dev, path, tl, &parts)
    }

    /// The capture's record of one step: the accepted rows of every captured tensor.
    fn capture_step(&mut self, dev: &HpuDevice, path: Path, tl: Launch, p: &LaneStep) -> Result<(), String> {
        let m = &self.model;
        let (hid, nkv, gq, dh) = (m.hidden as usize, m.nkv as usize, m.gq as usize, m.dh as usize);
        let elem = kv_cache::elem_bytes(m.kv_dtype) as usize;
        let n_acc = p.rows.len();
        let mut rec: Vec<u8> = Vec::new();
        rec.extend(2u32.to_le_bytes());
        for x in [path.code(), tl.slot as u32, p.trows as u32, n_acc as u32] {
            rec.extend(x.to_le_bytes());
        }
        rec.extend(p.cursor.to_le_bytes());
        for i in 0..n_acc {
            rec.extend(p.toks_in.get(i).copied().unwrap_or(-1).to_le_bytes());
            rec.extend(p.toks_out.get(i).copied().unwrap_or(-1).to_le_bytes());
            rec.extend(p.top1.get(i).copied().unwrap_or(f32::NAN).to_le_bytes());
        }
        let names = self.capture.as_ref().map(|c| c.names.clone()).unwrap_or_default();
        for name in names {
            let kind = self.taps.iter().find(|t| t.name == name).map_or(TapKind::Hidden, |t| t.kind);
            let Some(addr) = self.addr(path, &format!("{}{name}", p.prefix), tl.slot).or_else(|| self.addr(path, &name, tl.slot)) else {
                rec.extend(0u32.to_le_bytes());
                continue;
            };
            let t = p.trows as usize;
            let data = match kind {
                TapKind::Hidden => {
                    let stride = m.hidden_stride as usize;
                    let rows_total = p.row0 as usize + t;
                    let mut buf = vec![0u8; rows_total * stride];
                    dev.copy_d2h_sync(addr, &mut buf).map_err(|e| format!("tap capture D2H: {e}"))?;
                    let mut out = Vec::with_capacity(n_acc * hid * 2);
                    for &r in p.rows {
                        let at = (p.row0 as usize + r as usize) * stride;
                        out.extend_from_slice(&buf[at..at + hid * 2]);
                    }
                    out
                }
                TapKind::Query => {
                    // the block of kv head g: rows hl * t + row; written out as [row][g][hl]
                    let mut buf = vec![0u8; nkv * gq * t * dh * elem];
                    dev.copy_d2h_sync(addr, &mut buf).map_err(|e| format!("tap capture D2H: {e}"))?;
                    let rb = dh * elem;
                    let mut out = Vec::with_capacity(n_acc * nkv * gq * rb);
                    for &row in p.rows {
                        for g in 0..nkv {
                            for hl in 0..gq {
                                let q = v::rd_q_row(g as u64, hl as u64, u64::from(row), gq as u64, t as u64) as usize;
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
        let c = self.capture.as_mut().expect("capture");
        c.steps += 1;
        c.file.write_all(&rec).map_err(|e| format!("{}: {e}", options::CAPTURE_FLAG))
    }

    /// Context positions of `lane` whose rows are final (at least `prompt_len`).
    pub fn valid(&self, lane: usize, prompt_len: u64) -> u64 {
        self.lanes.get(lane).map_or(prompt_len, |st| st.valid.max(prompt_len))
    }

    /// The request of `lane` ends. With a capture: the key rows of every captured query unit for
    /// the request's context (the first 65,536 positions), read from `kv_addr` (the lane's
    /// caches by name), then the file is flushed.
    pub fn end_request(&mut self, lane: usize, dev: &HpuDevice, kv_addr: &BTreeMap<String, (u64, u64)>) -> Result<(), String> {
        let Some(st) = self.lanes.get_mut(lane) else {
            return Ok(());
        };
        let valid = st.valid.max(st.prompt_len);
        if let (Some((w, _)), Some(_)) = (&self.watchdog, &st.breaker) {
            w.end(lane);
        }
        if let Some(s) = &self.steer {
            s.end(lane);
        }
        st.steer_on = false;
        st.tap = None;
        st.breaker = None;
        if self.capture.is_none() {
            return Ok(());
        }
        // a failed drain is the device's trouble and ends the request; a failed read-back or
        // write costs only this request's record: the reply, already streamed, stays good
        unsafe { dev.sync_stream(dev.compute_stream()) }.map_err(|e| format!("sync before the key read-back: {e}"))?;
        if let Err(e) = self.capture_keys(valid, dev, kv_addr) {
            eprintln!("[gaudium] {}: this request's keys are not recorded: {e}", options::CAPTURE_FLAG);
        }
        Ok(())
    }

    /// Appends the request's key rows to the capture file (`--tap-capture`); the compute stream
    /// is drained. Nothing is written unless the whole record was read.
    fn capture_keys(&mut self, valid: u64, dev: &HpuDevice, kv_addr: &BTreeMap<String, (u64, u64)>) -> Result<(), String> {
        let c = self.capture.as_ref().expect("capture");
        let m = &self.model;
        let units: Vec<u64> = self.taps.iter().filter(|t| t.kind == TapKind::Query && c.names.contains(&t.name)).map(|t| t.unit).collect();
        let (nkv, elem) = (m.nkv, kv_cache::elem_bytes(m.kv_dtype));
        let row1 = m.dh * elem;
        let positions = valid.min(65_536);
        let mut rec: Vec<u8> = Vec::new();
        rec.extend(3u32.to_le_bytes());
        rec.extend((units.len() as u32).to_le_bytes());
        for l in units {
            let cache = m.key_cache(l, |n| kv_addr.get(n).copied()).map_err(|e| format!("tap capture: {e}"))?;
            // `rows` rows of head `g` from the start of cache chunk `ch`, `row1` bytes each
            let read = |(base, bytes): (u64, u64), row1: u64, ch: u64, g: u64, rows: u64| {
                let off = v::kv_batch_off(ch, g, nkv, v::nc_rows_bytes(m.kv_chunk, row1));
                let len = v::nc_rows_bytes(rows, row1);
                if !v::kv_range_inside(off, len, bytes) {
                    return Err(format!("tap capture: chunk {ch} of {} {l}'s keys lies past the cache", m.unit.word()));
                }
                let mut buf = vec![0u8; len as usize];
                dev.copy_d2h_sync(base + off, &mut buf).map_err(|e| format!("tap capture key D2H: {e}"))?;
                Ok(buf)
            };
            rec.extend((l as u32).to_le_bytes());
            rec.extend((positions as u32).to_le_bytes());
            rec.extend((elem as u32).to_le_bytes());
            // [position][kv head][channel]
            let mut out = vec![0u8; (positions * nkv * row1) as usize];
            for ch in 0..positions.div_ceil(m.kv_chunk) {
                let rows = (positions - ch * m.kv_chunk).min(m.kv_chunk);
                for g in 0..nkv {
                    // packed rows are written as the BF16 values the graphs compute with
                    let buf = match cache.steps {
                        None => read(cache.rows, row1, ch, g, rows)?,
                        Some(steps) => {
                            let (codes, steps) = (read(cache.rows, m.dh, ch, g, rows)?, read(steps, 2, ch, g, rows)?);
                            codes.chunks(m.dh as usize).zip(steps.chunks(2)).flat_map(|(c, s)| unpack_packed_row(c, u16::from_le_bytes([s[0], s[1]]))).collect()
                        }
                    };
                    for (r, row) in buf.chunks(row1 as usize).enumerate() {
                        let dst = (((ch * m.kv_chunk + r as u64) * nkv + g) * row1) as usize;
                        out[dst..dst + row1 as usize].copy_from_slice(row);
                    }
                }
            }
            rec.extend(out);
        }
        let c = self.capture.as_mut().expect("capture");
        c.file.write_all(&rec).and_then(|()| c.file.flush()).map_err(|e| format!("{}: {}: {e}", options::CAPTURE_FLAG, c.path.display()))
    }
}

fn open_capture(m: &TapModel, taps: &[Tap], names: &[String], verbose: bool) -> Result<Capture, String> {
    let dir = options::get().capture_dir.clone().ok_or("no capture directory")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: create {}: {e}", options::CAPTURE_FLAG, dir.display()))?;
    // one file per engine load of this process: a server that releases the card when idle, or
    // changes its model, loads again, and the earlier requests stay in their file
    static LOADS: AtomicU64 = AtomicU64::new(0);
    let load = LOADS.fetch_add(1, Ordering::AcqRel);
    let path = dir.join(options::capture_file_name(load));
    let f = std::fs::File::create(&path).map_err(|e| format!("{}: create {}: {e}", options::CAPTURE_FLAG, path.display()))?;
    let mut file = std::io::BufWriter::with_capacity(1 << 20, f);
    let mut h: Vec<u8> = b"GDMTAPS1".to_vec();
    let cap_taps: Vec<&Tap> = names.iter().filter_map(|n| taps.iter().find(|t| &t.name == n)).collect();
    for x in [m.hidden as u32, m.nkv as u32, m.gq as u32, m.dh as u32, kv_cache::elem_bytes(m.kv_dtype) as u32, cap_taps.len() as u32] {
        h.extend(x.to_le_bytes());
    }
    for t in &cap_taps {
        h.extend((t.name.len() as u32).to_le_bytes());
        h.extend(t.name.as_bytes());
        h.extend((if t.kind == TapKind::Hidden { 0u32 } else { 1 }).to_le_bytes());
        h.extend((t.unit as u32).to_le_bytes());
    }
    file.write_all(&h).map_err(|e| format!("{}: {e}", options::CAPTURE_FLAG))?;
    if verbose {
        eprintln!("[gaudium] tap capture: {} of every decode step to {}", names.join(", "), path.display());
    }
    Ok(Capture { file, path, names: names.to_vec(), steps: 0 })
}

#[cfg(test)]
mod tests;

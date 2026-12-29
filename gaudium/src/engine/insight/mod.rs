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
use std::path::Path as FsPath;
use std::sync::Arc;

use crate::core::kv_cache::{self, KvDtype};
use crate::model_spec::ModelFamily;
use crate::nic::options::{self, TapKind};
use crate::nic::probes::{self, ProbeSet};
use crate::nic::radar::RadarGeometry;
use crate::nic::twin::RadarShape;
use crate::nic::wire::{steer_buf_bytes, ProbeSetup, RadarSetup};
use crate::nic::{layout as fw, selftest};
use crate::steer::Steering;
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

impl TapModel {
    /// The name of the step tensor a capture or a feature means by `(unit, kind)`.
    pub fn tensor_name(&self, unit: u64, kind: TapKind) -> String {
        match kind {
            TapKind::Hidden => (self.hidden_name)(unit),
            TapKind::Query => (self.query_name)(unit),
        }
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

#[cfg(test)]
mod tests;

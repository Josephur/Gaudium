//! What the readouts of a decode step (`--context-radar`, `--mind-reader`) read of a model, for
//! every engine family.
//!
//! A family supplies a description of its step tensors ([`TapModel`]: the tensor names, the
//! hidden rows' width and stride, the head shape and the query block's row order, the key cache,
//! and whether its unit is a layer or an application of a looped block). [`want`] checks what the
//! options ask for against it: the radar's unit and summaries, the probes' layer, or the unit a
//! model's own probes are calibrated on. The readers themselves, their rows and their buffers are
//! in [`direct`]; [`tap_file`] writes the capture's file (`--tap-capture`).

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod calibrate;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use direct::selftest as nic_selftest;
pub(crate) mod tap_file;

use std::path::Path as FsPath;
use std::sync::Arc;

use crate::core::kv_cache::{self, KvDtype};
use crate::nic::options::{self, TapKind};
use crate::nic::probes::{self, ProbeSet};
use crate::nic::twin::RadarShape;
use crate::nic::{layout as fw, selftest};
use crate::decisions as v;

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
    /// Whether the output rows are BF16 (what the probes read).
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

/// What the options ask this load for, checked against the model.
#[derive(Debug, Clone)]
pub struct Want {
    pub radar: Option<RadarPick>,
    pub probes: Option<Arc<ProbeSet>>,
    /// The unit whose rows a load keeps for probes still to be made ([`ProbeAsk::Calibrate`]).
    pub calibrate: Option<u64>,
}

/// Where a load's probes come from.
#[derive(Debug, Clone, Copy)]
pub enum ProbeAsk<'a> {
    /// The model's probes file, if one is named.
    File(Option<&'a FsPath>),
    /// None yet: the load keeps the calibration unit's rows for the probes to be made from.
    Calibrate,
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
// TODO(proof #1217): calibration is planned only where `it_probes_take` holds for the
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

/// A readout's shape if the model takes it, `None` where the readout is off for this model, or why
/// the load fails (`options::decide_tapped`: Direct's readers always answer).
fn taken<T>(flag: &'static str, shape: Result<T, String>) -> Result<Option<T>, String> {
    let why = shape.as_ref().err().cloned().unwrap_or_default();
    Ok(if options::decide_tapped(flag, true, shape.is_ok(), why)? { Some(shape?) } else { None })
}

/// Decides what a load of `m` with `lanes` lanes reads for the options `o`, or why a requested
/// readout cannot run on it. A model whose shape does not fit a readout goes without it beside
/// other models and fails a load of its own ([`taken`]). `caps`: what the radar's
/// reader does (`fw::CAP_*`). `None`: no readout runs.
// TODO(proof #1217): a load that steers plans the readouts of the same load without
// steering.
fn want(o: &options::Options, m: &TapModel, max_ctx: u64, lanes: u64, caps: u32, probes: ProbeAsk<'_>) -> Result<Option<Want>, String> {
    m.check()?;
    let mut w = Want { radar: None, probes: None, calibrate: None };
    if o.radar {
        w.radar = taken(options::RADAR_FLAG, radar_shape(m, max_ctx, lanes.max(1), caps))?;
    }
    if o.asks_probes() {
        match probes {
            ProbeAsk::Calibrate => w.calibrate = taken(options::PROBES_FLAG, calibration_shape(m))?,
            ProbeAsk::File(file) => {
                if file.is_none() && options::has_load_note(options::PROBES_FLAG) {
                    // A named probes file was already refused (e.g. checkpoint fingerprint mismatch)
                    // with an unavailable note: load the model without the mind reader.
                    w.probes = None;
                } else {
                    // a probes file that cannot be read fails the load (no model could use it); a model
                    // whose calibration gave none runs without, and says why
                    let set = match file {
                        None => Err(format!("{}: no probes file is named for this model", options::PROBES_FLAG)),
                        Some(path) if probes::pending(path) || probes::failure(path).is_some() => {
                            Err(format!("{}: {}", options::PROBES_FLAG, probes::load(path).err().unwrap_or_default()))
                        }
                        Some(path) => probes_shape(m, probes::load(path).map_err(|e| format!("{}: {e}", options::PROBES_FLAG))?),
                    };
                    w.probes = taken(options::PROBES_FLAG, set)?;
                }
            }
        }
    }
    Ok((w.radar.is_some() || w.probes.is_some() || w.calibrate.is_some()).then_some(w))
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

/// Whether the radar's reader, which does `caps`, reads this model's attention
/// (`rd_take`), and if not, what of it the model misses.
pub fn radar_reads(m: &TapModel, caps: u32) -> Result<(), String> {
    let flag = options::RADAR_FLAG;
    if m.kstep_name.is_some() {
        if caps & fw::CAP_RADAR_PACKED == 0 {
            return Err(format!("{flag}: the radar of this backend does not read packed 8-bit keys (--kv-cache int8)"));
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
/// fit the radar (the unit, the limits of the reader, which does `caps`, the key element
/// type, the context, the lanes).
// TODO(proof #1217): a chunk of more than DEF_CHUNK_POS positions is picked only for a
// reader with CAP_RADAR_WIDE, packed keys are taken only by one with CAP_RADAR_PACKED, and the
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
        let why = if pick(fw::MAX_CHUNK_POS).is_some() { format!("; the radar of this backend sums at most {most} positions each") } else { String::new() };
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

#[cfg(test)]
mod tests;

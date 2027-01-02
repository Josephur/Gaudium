//! V2 FP8-143 expert route census, invariant validation, CPU reconstruction, and JSON dump/replay.
//!
//! Pure host logic with zero card dependencies and zero runtime overhead when diagnostics are
//! disabled. Reuses proved `crate::decisions::v2_moe_*` helpers for compact route words and wave
//! offsets. Validates snapshots captured from already-drained V2 buffers (`exp_meta`, `ids`,
//! `rw_in`, `rw_sorted`, `hist`, `row_map`, `slot_map`, `slot_meta`, optional `route_words`)
//! against all structural invariants and a CPU reconstruction matching
//! `kernels/tpc/v2_route_plan_gaudi2.c`.

use crate::checkpoint_id::hash_text;
use crate::decisions::{
    v2_moe_chunk_route_words, v2_moe_route_word, v2_moe_wave_route_off,
};
use crate::json::{parse_json, quote_json, JsonValue};
use crate::sha256::Sha256;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::OpenOptionsExt;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Versioned schema for census records and full replayable route dumps.
pub const ROUTE_CENSUS_SCHEMA_VERSION: u32 = 1;

/// Maximum slot count supported by `v2_route_plan_gaudi2.c`.
pub const V2_ROUTE_MAX_SLOTS: u32 = 2048;

/// Maximum experts supported by `v2_route_plan_gaudi2.c`.
pub const V2_ROUTE_MAX_EXPERTS: u32 = 512;

/// Maximum top-K supported by V2 placement (`v2_route_plan_gaudi2.c`).
pub const V2_ROUTE_MAX_TOP_K: u32 = 16;

/// Dispatch layout under which a route snapshot was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteDispatchMode {
    Static,
    Compact,
}

impl RouteDispatchMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Compact => "compact",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "static" => Ok(Self::Static),
            "compact" => Ok(Self::Compact),
            other => Err(format!(
                "invalid dispatch mode {other:?}; expected 'static' or 'compact'"
            )),
        }
    }
}

/// Whether routes came from the block's router or were forced during a controlled replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteSource {
    Routed,
    Forced,
}

impl RouteSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Routed => "routed",
            Self::Forced => "forced",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "routed" => Ok(Self::Routed),
            "forced" => Ok(Self::Forced),
            other => Err(format!(
                "invalid route source {other:?}; expected 'routed' or 'forced'"
            )),
        }
    }
}

/// Capture detail level for `v2-route-census`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteCaptureMode {
    Counts,
    Full,
}

impl RouteCaptureMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Counts => "counts",
            Self::Full => "full",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "counts" => Ok(Self::Counts),
            "full" => Ok(Self::Full),
            other => Err(format!(
                "invalid capture mode {other:?}; expected 'counts' or 'full'"
            )),
        }
    }
}

/// Compact `CompactTrain` geometry active when `route_words` is captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteCompactLayout {
    pub c_waves: u32,
    pub w1_cols: u32,
    pub w2_cols: u32,
}

/// Metadata identifying a V2 route snapshot or census record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2RouteMeta {
    pub schema_version: u32,
    pub block_idx: usize,
    pub checkpoint_layer: Option<usize>,
    pub rows: u32,
    pub valid_rows: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub slot_rows: u32,
    pub n_slots: u32,
    pub w_exp: u32,
    pub d_lat: u32,
    pub d_exp_orig: u32,
    pub d_exp_live: u32,
    pub dispatch_mode: RouteDispatchMode,
    pub route_source: RouteSource,
    pub compact: Option<RouteCompactLayout>,
    pub input_source: String,
    pub ref_rows_available: u32,
    pub checkpoint_digest: String,
    pub input_bi_sha256: String,
    pub input_mx_sha256: String,
    pub output_sha256: String,
    pub experiment: String,
    pub build: String,
}

impl V2RouteMeta {
    /// Checks geometry, capacity, and digest-format bounds matching `v2_route_plan_gaudi2.c` and §9.1.
    // TODO(proof #1217): validated dimensions keep n_slots <= 2048, top_k <= min(16, E),
    // E in 64..=512 multiple of 64, slot_rows power of two in 1..=64, and n_slots >= raw bound.
    pub fn validate_bounds(&self) -> Result<(), String> {
        if self.schema_version != ROUTE_CENSUS_SCHEMA_VERSION {
            return Err(format!(
                "unsupported route census schema_version {} (expected {ROUTE_CENSUS_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.rows == 0 {
            return Err("rows must be > 0".into());
        }
        if self.valid_rows > self.rows {
            return Err(format!("valid_rows {} exceeds rows {}", self.valid_rows, self.rows));
        }
        if self.num_experts == 0
            || self.num_experts > V2_ROUTE_MAX_EXPERTS
            || self.num_experts % 64 != 0
        {
            return Err(format!(
                "num_experts {} must be a multiple of 64 in 64..={V2_ROUTE_MAX_EXPERTS}",
                self.num_experts
            ));
        }
        if self.top_k == 0 || self.top_k > V2_ROUTE_MAX_TOP_K || self.top_k > self.num_experts {
            return Err(format!(
                "top_k {} outside 1..=min({V2_ROUTE_MAX_TOP_K}, num_experts={})",
                self.top_k, self.num_experts
            ));
        }
        if self.slot_rows == 0 || self.slot_rows > 64 || !self.slot_rows.is_power_of_two() {
            return Err(format!("slot_rows {} must be a power of two in 1..=64", self.slot_rows));
        }
        if self.d_lat == 0 || self.d_lat % 64 != 0 {
            return Err(format!("d_lat {} must be a positive multiple of 64", self.d_lat));
        }
        if self.d_exp_orig == 0
            || self.d_exp_orig % 256 != 0
            || self.d_exp_live == 0
            || self.d_exp_live % 256 != 0
            || self.d_exp_live > self.d_exp_orig
        {
            return Err(format!(
                "invalid expert dims d_exp_orig={} d_exp_live={}",
                self.d_exp_orig, self.d_exp_live
            ));
        }
        if self.w_exp == 0 || self.w_exp > 6 {
            return Err(format!("w_exp {} outside 1..=6", self.w_exp));
        }
        if self.n_slots == 0 || self.n_slots > V2_ROUTE_MAX_SLOTS {
            return Err(format!("n_slots {} outside 1..={V2_ROUTE_MAX_SLOTS}", self.n_slots));
        }
        if self.n_slots % self.w_exp != 0 {
            return Err(format!("n_slots {} is not divisible by w_exp {}", self.n_slots, self.w_exp));
        }
        let min_slots = required_min_slots(self.num_experts, self.top_k, self.rows, self.slot_rows)?;
        if self.n_slots < min_slots {
            return Err(format!(
                "n_slots {} < minimum required {min_slots} for E={} K={} T={} H={}",
                self.n_slots, self.num_experts, self.top_k, self.rows, self.slot_rows
            ));
        }
        let m_total = u64::from(self.n_slots) * u64::from(self.slot_rows);
        if 2 * m_total * u64::from(self.d_exp_live) > i32::MAX as u64
            || 2 * m_total * u64::from(self.d_lat) * 4 > i32::MAX as u64
        {
            return Err(format!(
                "pooled buffers for T={} m_total={m_total} exceed signed 32-bit byte limit",
                self.rows
            ));
        }
        for (name, val) in [
            ("checkpoint_digest", &self.checkpoint_digest),
            ("input_bi_sha256", &self.input_bi_sha256),
            ("input_mx_sha256", &self.input_mx_sha256),
            ("output_sha256", &self.output_sha256),
        ] {
            if !is_sha256_hex(val) {
                return Err(format!("field {name:?} must be 64 lowercase hex chars, got {val:?}"));
            }
        }
        match (self.dispatch_mode, self.compact) {
            (RouteDispatchMode::Compact, None) => {
                return Err("compact dispatch requires compact layout parameters".into());
            }
            (RouteDispatchMode::Compact, Some(c)) => {
                let n_waves = self.n_slots / self.w_exp;
                if c.c_waves == 0 || c.c_waves > n_waves || c.w1_cols == 0 || c.w2_cols == 0 {
                    return Err(format!(
                        "invalid compact layout c_waves={} (n_waves={n_waves}) w1_cols={} w2_cols={}",
                        c.c_waves, c.w1_cols, c.w2_cols
                    ));
                }
            }
            (RouteDispatchMode::Static, Some(_)) => {
                return Err("static dispatch must not set compact layout parameters".into());
            }
            (RouteDispatchMode::Static, None) => {}
        }
        Ok(())
    }

    pub fn h_shift(&self) -> u32 {
        self.slot_rows.trailing_zeros()
    }

    pub fn m_total(&self) -> usize {
        (self.n_slots as usize) * (self.slot_rows as usize)
    }

    pub fn n_waves(&self) -> u32 {
        self.n_slots / self.w_exp
    }
}

/// Minimum unrounded slot bound from Project Slither §9.1:
/// `Dmax + floor((K*T - Dmax) / H)`, tightened to `Dmax` when `T <= H`.
// TODO(proof #1217): matches V2WidePlan::derive_as raw_slots calculation for all valid inputs.
pub fn required_min_slots(
    num_experts: u32,
    top_k: u32,
    rows: u32,
    slot_rows: u32,
) -> Result<u32, String> {
    let kt = top_k.checked_mul(rows).ok_or("required_min_slots K*T overflow")?;
    let d_max = num_experts.min(kt);
    if rows <= slot_rows {
        Ok(d_max)
    } else {
        Ok(d_max + (kt - d_max) / slot_rows)
    }
}

/// Raw routing snapshot captured from drained V2 device buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct V2RouteSnapshot {
    pub meta: V2RouteMeta,
    /// `i32 [4, E]`: `{w1_tile_base, tiles_w1, (p_base_w2<<1)|use_hi, l_live4}`.
    pub exp_meta: Vec<i32>,
    /// `i32 [K, T]`: `ids[t * K + k]`.
    pub ids: Vec<i32>,
    /// Optional `f32 [K, T]` unsorted router weights passed into the planner.
    pub rw_in: Option<Vec<f32>>,
    /// Optional `f32 [K, T]` sorted router weights emitted by the planner.
    pub rw_sorted: Option<Vec<f32>>,
    /// Optional `i32 [E, G]` histogram emitted by `V2PlanCount` (3-pass path when `T > 64`).
    pub hist: Option<Vec<i32>>,
    /// `i32 [M_total]`: token row owning each pooled row.
    pub row_map: Vec<i32>,
    /// `i32 [4, K, T]`: `{y_hi_vec, y_lo_vec, rg, expert_id}`.
    pub slot_map: Vec<i32>,
    /// `i32 [4, N_slots]`: `{e, w1_tile_base, w2_packed, (p_base_w2 << 7) | used}`.
    pub slot_meta: Vec<i32>,
    /// Optional `u32` compact route words written by `V2RoutePlanR` / `V2PlanPlaceR`.
    pub route_words: Option<Vec<u32>>,
}

/// CPU reference output matching `kernels/tpc/v2_route_plan_gaudi2.c`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReconstructedRoutePlan {
    pub counts_physical: Vec<u32>,
    pub counts_useful: Vec<u32>,
    pub slot_expert: Vec<i32>,
    pub slot_used: Vec<u32>,
    /// All four `slot_meta` words per slot, rebuilt verbatim from `exp_meta`.
    pub slot_meta: Vec<i32>,
    /// `row_map[rg] = Some(t)` for active pooled rows, `None` for unused rows.
    pub row_map: Vec<Option<i32>>,
    /// `slot_map` packed as `i32 [4, K, T]`.
    pub slot_map: Vec<i32>,
    pub rw_sorted: Option<Vec<f32>>,
    pub route_words: Option<Vec<u32>>,
}

/// Per-output-group `w2` overflow correction hit summary derived from `w2_ovf_idx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrectionHitSummary {
    pub num_groups: usize,
    pub total_group_hits: u64,
    pub total_entry_evals: u64,
    pub hits_by_group: Vec<u64>,
    pub entries_by_group: Vec<u64>,
    pub top_experts: Vec<ExpertCorrectionStat>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertCorrectionStat {
    pub expert_id: u32,
    pub useful_count: u32,
    pub ovf_groups: u32,
    pub ovf_entries_per_hit: u32,
    pub total_entry_evals: u64,
}

/// Validated route census metrics required by Project Slither §7.2.
#[derive(Clone, Debug, PartialEq)]
pub struct V2RouteCensus {
    pub meta: V2RouteMeta,
    pub plan_digest: String,
    pub total_useful_routes: u64,
    pub total_physical_routes: u64,
    pub masked_routes: u64,
    pub distinct_experts_useful: u32,
    pub distinct_experts_physical: u32,
    pub max_expert_id_useful: u32,
    pub max_expert_count_useful: u32,
    pub max_expert_id_physical: u32,
    pub max_expert_count_physical: u32,
    pub occupied_slots_actual: u32,
    pub occupied_slots_h32_useful: u32,
    pub occupied_slots_h64_useful: u32,
    pub occupied_slots_h32_physical: u32,
    pub occupied_slots_h64_physical: u32,
    pub fills_w1: u32,
    pub fills_w2: u32,
    pub active_waves: u32,
    pub non_null_tiles_w1: Option<u32>,
    pub non_null_tiles_w2: Option<u32>,
    pub same_wave_dup_pairs: u32,
    pub per_expert_useful: Vec<u32>,
    pub per_expert_physical: Vec<u32>,
    pub hist_groups: Option<usize>,
    pub correction_hits: Option<CorrectionHitSummary>,
}

pub const SERVED_ROUTE_CAPTURE_ENV: &str = "GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE";

/// `input_source` marker written for real served prefill captures that include `r_block_in` and
/// `r_post_mixer` (and optional `r_out`) in a companion `NCSVACT1` bundle.
pub const INPUT_SOURCE_SERVED_PREFILL_PM: &str = "served_prefill_pm";

/// `input_source` marker written for lightweight served prefill counts-only captures (`inputs=0`).
pub const INPUT_SOURCE_SERVED_PREFILL_COUNTS_ONLY: &str = "served_prefill_counts_only";

/// Magic bytes, format version, flags, and fixed header size for companion activation bundles.
pub const SERVED_ACT_BUNDLE_MAGIC: &[u8; 8] = b"NCSVACT1";
pub const SERVED_ACT_BUNDLE_VERSION: u32 = 1;
pub const SERVED_ACT_FLAG_HAS_OUT: u32 = 1;
pub const SERVED_ACT_HEADER_BYTES: usize = 220;

/// Default byte cap (`512 MiB`) for one served prefill tile's companion activation bundle
/// (fits one full 4,096-row Flash tile: `3 * 128 MiB = 384 MiB` plus header).
pub const DEFAULT_SERVED_ACT_MAX_BYTES: u64 = 512 << 20;

pub fn sha256_bytes_raw(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize()
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    hex_encode(&sha256_bytes_raw(bytes))
}

pub fn decode_sha256_hex(s: &str) -> Result<[u8; 32], String> {
    if !is_sha256_hex(s) {
        return Err(format!("invalid sha256 hex digest {s:?}"));
    }
    let b = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(b[i * 2])?;
        let lo = hex_nibble(b[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        _ => Err(format!("invalid lowercase hex byte {b:#x}")),
    }
}

/// Fast digest of checkpoint metadata (`params.json` + safetensors index JSON(s)).
/// Shard payloads are bound via the index together with uploaded `exp_meta` / `w2_ovf_idx`.
pub fn checkpoint_index_digest(dir: &Path) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update(b"NCV2CKPTIDX1\0");
    hash_text(&mut h, &dir.join("params.json")).map_err(|e| format!("hash params.json: {e}"))?;
    let cons = dir.join("consolidated.safetensors.index.json");
    let model = dir.join("model.safetensors.index.json");
    let mut any = false;
    for p in [&cons, &model] {
        if p.is_file() {
            hash_text(&mut h, p).map_err(|e| format!("hash {}: {e}", p.display()))?;
            any = true;
        }
    }
    if !any {
        return Err(format!(
            "missing safetensors index JSON under {} (expected consolidated.safetensors.index.json or model.safetensors.index.json)",
            dir.display()
        ));
    }
    Ok(hex_encode(&h.finalize()))
}

/// Computes the per-block checkpoint/packer digest shared by served capture and one-card replay.
#[allow(clippy::too_many_arguments)]
pub fn block_checkpoint_digest_fields(
    ckpt_index_digest: &str,
    blk_idx: usize,
    d_exp_live: u32,
    w1_total_tiles: u32,
    w1_tiles_lo: u32,
    w1_tiles_hi: u32,
    w2_pairs_lo: u32,
    w2_pairs_hi: u32,
    w2_ovf_entries: u32,
    has_ovf: bool,
    total_bytes: u64,
    saved_bytes: u64,
    exp_meta: &[i32],
    ovf_idx: &[i32],
) -> String {
    let mut h = Sha256::new();
    h.update(b"NCV2BLK1\0");
    h.update_str(ckpt_index_digest);
    h.update_u64(blk_idx as u64);
    for v in [
        d_exp_live,
        w1_total_tiles,
        w1_tiles_lo,
        w1_tiles_hi,
        w2_pairs_lo,
        w2_pairs_hi,
        w2_ovf_entries,
        u32::from(has_ovf),
    ] {
        h.update_u64(u64::from(v));
    }
    h.update_u64(total_bytes);
    h.update_u64(saved_bytes);
    h.update_u64(exp_meta.len() as u64);
    for &x in exp_meta {
        h.update(&x.to_le_bytes());
    }
    h.update_u64(ovf_idx.len() as u64);
    for &x in ovf_idx {
        h.update(&x.to_le_bytes());
    }
    hex_encode(&h.finalize())
}

/// Parsed selector for opt-in served prefill route capture (`GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedRouteCaptureSpec {
    pub rank: usize,
    pub block_idx: usize,
    pub tile_occurrence: usize,
    pub pos: Option<u64>,
    pub rows: Option<u32>,
    pub mode: RouteCaptureMode,
    pub save_inputs: bool,
    pub out_dir: PathBuf,
    pub max_bytes: u64,
    pub experiment: String,
}

fn activation_limit(raw: &str) -> Result<u64, String> {
    let limit = raw.parse::<u64>().map_err(|_| format!("invalid max_bytes {raw:?}"))?;
    if limit < SERVED_ACT_HEADER_BYTES as u64 {
        return Err(format!("max_bytes {limit} must be >= {SERVED_ACT_HEADER_BYTES}"));
    }
    Ok(limit)
}

/// Parses `GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE` (`key=val,key=val`).
pub fn parse_served_route_capture_spec(spec: &str) -> Result<ServedRouteCaptureSpec, String> {
    let mut rank: Option<usize> = None;
    let mut block_idx: Option<usize> = None;
    let mut tile_occurrence: usize = 0;
    let mut pos: Option<u64> = None;
    let mut rows: Option<u32> = None;
    let mut mode: Option<RouteCaptureMode> = None;
    let mut save_inputs: Option<bool> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut max_bytes: u64 = DEFAULT_SERVED_ACT_MAX_BYTES;
    let mut experiment = String::new();
    let mut seen: BTreeMap<&str, ()> = BTreeMap::new();

    if spec.trim().is_empty() {
        return Err(format!("{SERVED_ROUTE_CAPTURE_ENV} must not be empty when set"));
    }
    for entry in spec.split(',') {
        let (k, v) = entry
            .split_once('=')
            .ok_or_else(|| format!("{SERVED_ROUTE_CAPTURE_ENV} entry {entry:?} missing '='"))?;
        let k = k.trim();
        let v = v.trim();
        if k.is_empty() || v.is_empty() {
            return Err(format!(
                "{SERVED_ROUTE_CAPTURE_ENV} entry {entry:?} has empty key or value"
            ));
        }
        if seen.insert(k, ()).is_some() {
            return Err(format!("duplicate key {k:?} in {SERVED_ROUTE_CAPTURE_ENV}"));
        }
        match k {
            "rank" => {
                rank = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid rank {v:?} in {SERVED_ROUTE_CAPTURE_ENV}"))?,
                );
            }
            "block" => {
                block_idx = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid block {v:?} in {SERVED_ROUTE_CAPTURE_ENV}"))?,
                );
            }
            "tile" => {
                tile_occurrence = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid tile {v:?} in {SERVED_ROUTE_CAPTURE_ENV}"))?;
            }
            "pos" => {
                pos = Some(
                    v.parse::<u64>()
                        .map_err(|_| format!("invalid pos {v:?} in {SERVED_ROUTE_CAPTURE_ENV}"))?,
                );
            }
            "rows" => {
                let r = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid rows {v:?} in {SERVED_ROUTE_CAPTURE_ENV}"))?;
                if r == 0 {
                    return Err(format!("rows must be > 0 in {SERVED_ROUTE_CAPTURE_ENV}"));
                }
                rows = Some(r);
            }
            "mode" => mode = Some(RouteCaptureMode::parse(v)?),
            "inputs" => {
                save_inputs = Some(match v {
                    "0" | "false" => false,
                    "1" | "true" => true,
                    other => {
                        return Err(format!(
                            "invalid inputs {other:?} in {SERVED_ROUTE_CAPTURE_ENV}; expected 0 or 1"
                        ));
                    }
                });
            }
            "out" => out_dir = Some(PathBuf::from(v)),
            "max_bytes" => max_bytes = activation_limit(v)?,
            "experiment" => {
                if v.contains('\n') || v.contains('\r') {
                    return Err("experiment label must not contain newlines".into());
                }
                experiment = v.to_owned();
            }
            other => {
                return Err(format!(
                    "unknown {SERVED_ROUTE_CAPTURE_ENV} key {other:?} (supported: rank, block, tile, pos, rows, mode, inputs, out, max_bytes, experiment)"
                ));
            }
        }
    }

    let rank = rank.ok_or_else(|| format!("{SERVED_ROUTE_CAPTURE_ENV} requires rank=<idx>"))?;
    let block_idx =
        block_idx.ok_or_else(|| format!("{SERVED_ROUTE_CAPTURE_ENV} requires block=<idx>"))?;
    let out_dir =
        out_dir.ok_or_else(|| format!("{SERVED_ROUTE_CAPTURE_ENV} requires out=<dir>"))?;
    let mode = mode.unwrap_or(RouteCaptureMode::Counts);
    let save_inputs = match (mode, save_inputs) {
        (RouteCaptureMode::Counts, Some(true)) => {
            return Err(format!(
                "{SERVED_ROUTE_CAPTURE_ENV}: inputs=1 requires mode=full"
            ));
        }
        (RouteCaptureMode::Counts, None) => false,
        (RouteCaptureMode::Full, Some(b)) => b,
        (RouteCaptureMode::Full, None) => false,
        (RouteCaptureMode::Counts, Some(false)) => false,
    };
    Ok(ServedRouteCaptureSpec {
        rank,
        block_idx,
        tile_occurrence,
        pos,
        rows,
        mode,
        save_inputs,
        out_dir,
        max_bytes,
        experiment,
    })
}

/// Reads and validates `GAUDIUM_NEMO_SERVED_ROUTE_CAPTURE`, returning `Ok(None)` when unset.
pub fn served_route_capture_from_env() -> Result<Option<ServedRouteCaptureSpec>, String> {
    match std::env::var_os(SERVED_ROUTE_CAPTURE_ENV) {
        None => Ok(None),
        Some(raw) => {
            let s = raw
                .to_str()
                .ok_or_else(|| format!("{SERVED_ROUTE_CAPTURE_ENV} must be valid UTF-8"))?;
            if s.trim().is_empty() {
                return Ok(None);
            }
            parse_served_route_capture_spec(s).map(Some)
        }
    }
}

/// Fixed header for a companion `NCSVACT1` served prefill activation bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedActBundleHeader {
    pub version: u32,
    pub rows: u32,
    pub valid_rows: u32,
    pub dim: u32,
    pub num_streams: u32,
    pub block_idx: u32,
    pub rank: u32,
    pub pos: u64,
    pub flags: u32,
    pub plan_digest: [u8; 32],
    pub checkpoint_digest: [u8; 32],
    pub bi_sha256: [u8; 32],
    pub pm_sha256: [u8; 32],
    pub out_sha256: [u8; 32],
    pub payload_bytes: u64,
}

impl ServedActBundleHeader {
    pub fn has_out(&self) -> bool {
        (self.flags & SERVED_ACT_FLAG_HAS_OUT) != 0
    }
}

/// Decoded and digest-verified served prefill activation bundle (`r_block_in`, `r_post_mixer`,
/// and optional served `r_out`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServedActBundle {
    pub header: ServedActBundleHeader,
    pub bi: Vec<u8>,
    pub pm: Vec<u8>,
    pub out: Option<Vec<u8>>,
}

// TODO(proof #1217): rows * dim * num_streams * 2 is computed with checked arithmetic and
// matches the exact BF16 byte size of each stream tensor.
fn served_stream_bytes(rows: u32, dim: u32, num_streams: u32) -> Result<u64, String> {
    u64::from(rows)
        .checked_mul(u64::from(dim))
        .and_then(|v| v.checked_mul(u64::from(num_streams)))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "served activation stream byte size overflow".to_string())
}

/// Encodes one served prefill tile's `r_block_in`, `r_post_mixer`, and optional `r_out` into a
/// self-describing `NCSVACT1` byte buffer bound to `plan_digest` and `checkpoint_digest`.
#[allow(clippy::too_many_arguments)]
pub fn encode_served_act_bundle(
    rows: u32,
    valid_rows: u32,
    dim: u32,
    num_streams: u32,
    block_idx: usize,
    rank: usize,
    pos: u64,
    plan_digest_hex: &str,
    checkpoint_digest_hex: &str,
    bi: &[u8],
    pm: &[u8],
    out: Option<&[u8]>,
    max_bytes: u64,
) -> Result<Vec<u8>, String> {
    if rows == 0 || valid_rows == 0 || valid_rows > rows {
        return Err(format!(
            "invalid served activation row counts rows={rows} valid_rows={valid_rows}"
        ));
    }
    if dim == 0 || num_streams == 0 {
        return Err(format!("invalid stream dims dim={dim} num_streams={num_streams}"));
    }
    let block_u32 = u32::try_from(block_idx).map_err(|_| "block_idx overflows u32")?;
    let rank_u32 = u32::try_from(rank).map_err(|_| "rank overflows u32")?;
    let stream_bytes = served_stream_bytes(rows, dim, num_streams)?;
    if bi.len() as u64 != stream_bytes || pm.len() as u64 != stream_bytes {
        return Err(format!(
            "served activation bi/pm sizes ({}, {}) != expected {stream_bytes}",
            bi.len(),
            pm.len()
        ));
    }
    if let Some(o) = out {
        if o.len() as u64 != stream_bytes {
            return Err(format!(
                "served activation out size {} != expected {stream_bytes}",
                o.len()
            ));
        }
    }
    let payload_bytes = stream_bytes
        .checked_mul(if out.is_some() { 3 } else { 2 })
        .ok_or("served activation payload size overflow")?;
    let total_bytes = (SERVED_ACT_HEADER_BYTES as u64)
        .checked_add(payload_bytes)
        .ok_or("served activation total size overflow")?;
    if total_bytes > max_bytes {
        return Err(format!(
            "served activation bundle size {total_bytes} B exceeds max_bytes={max_bytes} B"
        ));
    }
    let plan_digest = decode_sha256_hex(plan_digest_hex)?;
    let checkpoint_digest = decode_sha256_hex(checkpoint_digest_hex)?;
    let bi_sha = sha256_bytes_raw(bi);
    let pm_sha = sha256_bytes_raw(pm);
    let (flags, out_sha) = match out {
        Some(o) => (SERVED_ACT_FLAG_HAS_OUT, sha256_bytes_raw(o)),
        None => (0u32, [0u8; 32]),
    };

    let mut buf = Vec::with_capacity(total_bytes as usize);
    buf.extend_from_slice(SERVED_ACT_BUNDLE_MAGIC);
    buf.extend_from_slice(&SERVED_ACT_BUNDLE_VERSION.to_le_bytes());
    buf.extend_from_slice(&rows.to_le_bytes());
    buf.extend_from_slice(&valid_rows.to_le_bytes());
    buf.extend_from_slice(&dim.to_le_bytes());
    buf.extend_from_slice(&num_streams.to_le_bytes());
    buf.extend_from_slice(&block_u32.to_le_bytes());
    buf.extend_from_slice(&rank_u32.to_le_bytes());
    buf.extend_from_slice(&pos.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&plan_digest);
    buf.extend_from_slice(&checkpoint_digest);
    buf.extend_from_slice(&bi_sha);
    buf.extend_from_slice(&pm_sha);
    buf.extend_from_slice(&out_sha);
    buf.extend_from_slice(&payload_bytes.to_le_bytes());
    debug_assert_eq!(buf.len(), SERVED_ACT_HEADER_BYTES);
    buf.extend_from_slice(bi);
    buf.extend_from_slice(pm);
    if let Some(o) = out {
        buf.extend_from_slice(o);
    }
    Ok(buf)
}

/// Strictly decodes and verifies an `NCSVACT1` activation bundle (header, exact length, SHA-256).
// TODO(proof #1217): every slice offset is checked against total buffer length and exact
// payload_bytes derived from checked rows * dim * num_streams * 2.
pub fn decode_and_verify_served_act_bundle(bytes: &[u8]) -> Result<ServedActBundle, String> {
    if bytes.len() < SERVED_ACT_HEADER_BYTES {
        return Err(format!(
            "served activation bundle too short ({} B < header {SERVED_ACT_HEADER_BYTES} B)",
            bytes.len()
        ));
    }
    if &bytes[0..8] != SERVED_ACT_BUNDLE_MAGIC {
        return Err("served activation bundle has invalid magic".into());
    }
    let rd_u32 = |off: usize| u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    let rd_u64 = |off: usize| {
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    };
    let rd_32 = |off: usize| {
        let mut a = [0u8; 32];
        a.copy_from_slice(&bytes[off..off + 32]);
        a
    };
    let version = rd_u32(8);
    if version != SERVED_ACT_BUNDLE_VERSION {
        return Err(format!(
            "unsupported served activation bundle version {version} (expected {SERVED_ACT_BUNDLE_VERSION})"
        ));
    }
    let rows = rd_u32(12);
    let valid_rows = rd_u32(16);
    let dim = rd_u32(20);
    let num_streams = rd_u32(24);
    let block_idx = rd_u32(28);
    let rank = rd_u32(32);
    let pos = rd_u64(36);
    let flags = rd_u32(44);
    let reserved = rd_u32(48);
    if reserved != 0 {
        return Err(format!("served activation bundle reserved field must be 0, got {reserved}"));
    }
    if (flags & !SERVED_ACT_FLAG_HAS_OUT) != 0 {
        return Err(format!("served activation bundle has unknown flags {flags:#x}"));
    }
    if rows == 0 || valid_rows == 0 || valid_rows > rows || dim == 0 || num_streams == 0 {
        return Err(format!(
            "invalid served activation bundle geometry rows={rows} valid_rows={valid_rows} dim={dim} s={num_streams}"
        ));
    }
    let plan_digest = rd_32(52);
    let checkpoint_digest = rd_32(84);
    let bi_sha256 = rd_32(116);
    let pm_sha256 = rd_32(148);
    let out_sha256 = rd_32(180);
    let payload_bytes = rd_u64(212);

    let has_out = (flags & SERVED_ACT_FLAG_HAS_OUT) != 0;
    let stream_bytes = served_stream_bytes(rows, dim, num_streams)?;
    let want_payload = stream_bytes
        .checked_mul(if has_out { 3 } else { 2 })
        .ok_or("served activation bundle payload overflow")?;
    if payload_bytes != want_payload {
        return Err(format!(
            "served activation bundle payload_bytes {payload_bytes} != expected {want_payload}"
        ));
    }
    let want_total = (SERVED_ACT_HEADER_BYTES as u64)
        .checked_add(want_payload)
        .ok_or("served activation bundle total overflow")?;
    if bytes.len() as u64 != want_total {
        return Err(format!(
            "served activation bundle length {} B != expected {want_total} B",
            bytes.len()
        ));
    }
    let sb = stream_bytes as usize;
    let bi_off = SERVED_ACT_HEADER_BYTES;
    let pm_off = bi_off + sb;
    let bi = &bytes[bi_off..pm_off];
    let pm = &bytes[pm_off..pm_off + sb];
    if sha256_bytes_raw(bi) != bi_sha256 {
        return Err("served activation bundle bi_sha256 mismatch".into());
    }
    if sha256_bytes_raw(pm) != pm_sha256 {
        return Err("served activation bundle pm_sha256 mismatch".into());
    }
    let out = if has_out {
        let o = &bytes[pm_off + sb..pm_off + 2 * sb];
        if sha256_bytes_raw(o) != out_sha256 {
            return Err("served activation bundle out_sha256 mismatch".into());
        }
        Some(o.to_vec())
    } else {
        if out_sha256 != [0u8; 32] {
            return Err("served activation bundle without has_out flag has non-zero out_sha256".into());
        }
        None
    };

    Ok(ServedActBundle {
        header: ServedActBundleHeader {
            version,
            rows,
            valid_rows,
            dim,
            num_streams,
            block_idx,
            rank,
            pos,
            flags,
            plan_digest,
            checkpoint_digest,
            bi_sha256,
            pm_sha256,
            out_sha256,
            payload_bytes,
        },
        bi: bi.to_vec(),
        pm: pm.to_vec(),
        out,
    })
}

/// Writes an encoded `NCSVACT1` activation bundle without overwriting any existing file.
pub fn write_served_act_bundle_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| {
            format!(
                "create served activation bundle {} (refusing overwrite): {e}",
                path.display()
            )
        })?;
    f.write_all(bytes)
        .map_err(|e| format!("write served activation bundle {}: {e}", path.display()))
}

/// Reads and strictly verifies an `NCSVACT1` activation bundle from disk within `max_bytes`.
pub fn load_and_verify_served_act_bundle_file(
    path: &Path,
    max_bytes: u64,
) -> Result<ServedActBundle, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("stat served activation bundle {}: {e}", path.display()))?;
    if meta.len() > max_bytes {
        return Err(format!(
            "served activation bundle {} is {} B > max_bytes={max_bytes} B",
            path.display(),
            meta.len()
        ));
    }
    let bytes = fs::read(path)
        .map_err(|e| format!("read served activation bundle {}: {e}", path.display()))?;
    decode_and_verify_served_act_bundle(&bytes)
}

/// Verifies that a decoded `NCSVACT1` bundle matches the loaded/validated route dump.
pub fn verify_bundle_against_dump(
    bundle: &ServedActBundle,
    snap: &V2RouteSnapshot,
    census: &V2RouteCensus,
) -> Result<(), String> {
    if snap.meta.input_source != INPUT_SOURCE_SERVED_PREFILL_PM {
        return Err(format!(
            "route dump input_source {:?} is not {:?} (cannot replay served activation bundle)",
            snap.meta.input_source, INPUT_SOURCE_SERVED_PREFILL_PM
        ));
    }
    let h = &bundle.header;
    if h.block_idx as usize != snap.meta.block_idx
        || h.rows != snap.meta.rows
        || h.valid_rows != snap.meta.valid_rows
    {
        return Err(format!(
            "served activation bundle (blk={}, rows={}, valid={}) does not match dump (blk={}, rows={}, valid={})",
            h.block_idx, h.rows, h.valid_rows, snap.meta.block_idx, snap.meta.rows, snap.meta.valid_rows
        ));
    }
    let plan_hex = hex_encode(&h.plan_digest);
    if plan_hex != census.plan_digest {
        return Err(format!(
            "served activation bundle plan_digest {plan_hex} != dump plan_digest {}",
            census.plan_digest
        ));
    }
    let ckpt_hex = hex_encode(&h.checkpoint_digest);
    if ckpt_hex != snap.meta.checkpoint_digest {
        return Err(format!(
            "served activation bundle checkpoint_digest {ckpt_hex} != dump checkpoint_digest {}",
            snap.meta.checkpoint_digest
        ));
    }
    let bi_hex = hex_encode(&h.bi_sha256);
    if bi_hex != snap.meta.input_bi_sha256 {
        return Err(format!(
            "served activation bundle bi_sha256 {bi_hex} != dump input_bi_sha256 {}",
            snap.meta.input_bi_sha256
        ));
    }
    let pm_hex = hex_encode(&h.pm_sha256);
    if pm_hex != snap.meta.input_mx_sha256 {
        return Err(format!(
            "served activation bundle pm_sha256 {pm_hex} != dump input_mx_sha256 {}",
            snap.meta.input_mx_sha256
        ));
    }
    if h.has_out() {
        let out_hex = hex_encode(&h.out_sha256);
        if out_hex != snap.meta.output_sha256 {
            return Err(format!(
                "served activation bundle out_sha256 {out_hex} != dump output_sha256 {}",
                snap.meta.output_sha256
            ));
        }
    }
    Ok(())
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Computes a stable SHA-256 hex digest over all snapshot metadata and routing arrays.
pub fn snapshot_digest_hex(snap: &V2RouteSnapshot) -> String {
    let mut h = Sha256::new();
    let m = &snap.meta;
    h.update(b"NCV2RC2\0");
    h.update_u64(u64::from(m.schema_version));
    h.update_u64(m.block_idx as u64);
    h.update_u64(m.checkpoint_layer.map_or(u64::MAX, |v| v as u64));
    for v in [
        m.rows,
        m.valid_rows,
        m.num_experts,
        m.top_k,
        m.slot_rows,
        m.n_slots,
        m.w_exp,
        m.d_lat,
        m.d_exp_orig,
        m.d_exp_live,
        m.ref_rows_available,
    ] {
        h.update_u64(u64::from(v));
    }
    for s in [
        m.dispatch_mode.as_str(),
        m.route_source.as_str(),
        &m.input_source,
        &m.checkpoint_digest,
        &m.input_bi_sha256,
        &m.input_mx_sha256,
        &m.output_sha256,
        &m.experiment,
        &m.build,
    ] {
        h.update_u64(s.len() as u64);
        h.update_str(s);
    }
    match m.compact {
        Some(c) => {
            h.update(&[1]);
            for v in [c.c_waves, c.w1_cols, c.w2_cols] {
                h.update_u64(u64::from(v));
            }
        }
        None => h.update(&[0]),
    }
    hash_i32_slice(&mut h, &snap.exp_meta);
    hash_i32_slice(&mut h, &snap.ids);
    hash_opt_f32_bits(&mut h, snap.rw_in.as_deref());
    hash_opt_f32_bits(&mut h, snap.rw_sorted.as_deref());
    match &snap.hist {
        Some(v) => {
            h.update(&[1]);
            hash_i32_slice(&mut h, v);
        }
        None => h.update(&[0]),
    }
    hash_i32_slice(&mut h, &snap.row_map);
    hash_i32_slice(&mut h, &snap.slot_map);
    hash_i32_slice(&mut h, &snap.slot_meta);
    match &snap.route_words {
        Some(v) => {
            h.update(&[1]);
            h.update_u64(v.len() as u64);
            for &x in v {
                h.update(&x.to_le_bytes());
            }
        }
        None => h.update(&[0]),
    }
    hex_encode(&h.finalize())
}

fn hash_i32_slice(h: &mut Sha256, xs: &[i32]) {
    h.update_u64(xs.len() as u64);
    for &x in xs {
        h.update(&x.to_le_bytes());
    }
}

fn hash_opt_f32_bits(h: &mut Sha256, opt: Option<&[f32]>) {
    match opt {
        Some(xs) => {
            h.update(&[1]);
            h.update_u64(xs.len() as u64);
            for &x in xs {
                h.update(&x.to_bits().to_le_bytes());
            }
        }
        None => h.update(&[0]),
    }
}

/// Validates `ids` (bounds + per-row uniqueness) and returns `(counts_physical, counts_useful)`.
fn validate_and_count_ids(meta: &V2RouteMeta, ids: &[i32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let k = meta.top_k as usize;
    let t = meta.rows as usize;
    let e_cnt = meta.num_experts as usize;
    let valid_t = meta.valid_rows as usize;
    let expected = t.checked_mul(k).ok_or("ids element count overflow")?;
    if ids.len() != expected {
        return Err(format!("ids length {} != expected K*T={expected}", ids.len()));
    }
    let mut counts_phys = vec![0u32; e_cnt];
    let mut counts_useful = vec![0u32; e_cnt];
    let mut row_seen = Vec::with_capacity(k);
    for row in 0..t {
        row_seen.clear();
        let base = row * k;
        for col in 0..k {
            let e_i32 = ids[base + col];
            if e_i32 < 0 || e_i32 >= meta.num_experts as i32 {
                return Err(format!(
                    "ids[row={row}, k={col}] = {e_i32} out of range 0..{}",
                    meta.num_experts
                ));
            }
            if row_seen.contains(&e_i32) {
                return Err(format!(
                    "ids[row={row}] contains duplicate winner expert {e_i32}"
                ));
            }
            row_seen.push(e_i32);
            let e = e_i32 as usize;
            counts_phys[e] += 1;
            if row < valid_t {
                counts_useful[e] += 1;
            }
        }
    }
    Ok((counts_phys, counts_useful))
}

/// Rebuilds the 4 `slot_meta` words for one occupied slot exactly like `v2_emit_slot_meta`.
pub fn pack_slot_meta_words(exp_meta: &[i32], e: usize, used: u32) -> [i32; 4] {
    let base = e * 4;
    let tbase = exp_meta[base];
    let tw1 = exp_meta[base + 1] as u32;
    let p_hi = exp_meta[base + 2] as u32;
    let l_live4 = exp_meta[base + 3] as u32;
    let w2 = ((l_live4 << 16) | ((tw1 & 0x7fff) << 1) | (p_hi & 1)) as i32;
    let w3 = (((p_hi >> 1) << 7) | (used & 0x7f)) as i32;
    [e as i32, tbase, w2, w3]
}

/// Reconstructs the deterministic V2 route plan on CPU matching `kernels/tpc/v2_route_plan_gaudi2.c`.
pub fn reconstruct_v2_route_plan(
    meta: &V2RouteMeta,
    exp_meta: &[i32],
    ids: &[i32],
    rw_in: Option<&[f32]>,
) -> Result<ReconstructedRoutePlan, String> {
    meta.validate_bounds()?;
    let e_cnt = meta.num_experts as usize;
    if exp_meta.len() != 4 * e_cnt {
        return Err(format!(
            "exp_meta length {} != expected 4*E={}",
            exp_meta.len(),
            4 * e_cnt
        ));
    }
    let (counts_physical, counts_useful) = validate_and_count_ids(meta, ids)?;
    let k = meta.top_k as usize;
    let t = meta.rows as usize;
    let h = meta.slot_rows as usize;
    let h_shift = meta.h_shift();
    let h_mask = h - 1;
    let n_slots = meta.n_slots as usize;
    let m_total = n_slots * h;
    let y_vecs_per_row = (meta.d_lat / 64) as i32;

    if let Some(rw) = rw_in {
        if rw.len() != t * k {
            return Err(format!("rw_in length {} != expected K*T={}", rw.len(), t * k));
        }
    }

    let mut base_slot = vec![0usize; e_cnt];
    let mut slot_expert = vec![-1i32; n_slots];
    let mut slot_used = vec![0u32; n_slots];
    let mut slot_meta = vec![0i32; 4 * n_slots];
    let mut cur = 0usize;
    for e in 0..e_cnt {
        base_slot[e] = cur;
        let cnt = counts_physical[e] as usize;
        if cnt == 0 {
            continue;
        }
        let ns = cnt.div_ceil(h);
        if cur + ns > n_slots {
            return Err(format!(
                "reconstruct overflow: expert {e} needs {ns} slots at {cur} >= n_slots={n_slots}"
            ));
        }
        for off in 0..ns {
            let s = cur + off;
            let rem = cnt - (off << h_shift);
            let used = rem.min(h) as u32;
            slot_expert[s] = e as i32;
            slot_used[s] = used;
            let words = pack_slot_meta_words(exp_meta, e, used);
            slot_meta[s * 4..s * 4 + 4].copy_from_slice(&words);
        }
        cur += ns;
    }
    for s in cur..n_slots {
        slot_meta[s * 4] = -1;
    }

    let mut fill = vec![0usize; e_cnt];
    let mut row_map = vec![None; m_total];
    let mut slot_map = vec![0i32; 4 * k * t];
    let mut rw_sorted = rw_in.map(|_| vec![0f32; k * t]);
    let mut pairs = Vec::with_capacity(k);

    for row in 0..t {
        pairs.clear();
        for col in 0..k {
            pairs.push((ids[row * k + col], col));
        }
        pairs.sort_by_key(|&(e, col)| (e, col));
        for (sk, &(e_i32, orig_col)) in pairs.iter().enumerate() {
            let e = e_i32 as usize;
            let p = fill[e];
            fill[e] += 1;
            let s = base_slot[e] + (p >> h_shift);
            let j = p & h_mask;
            let rg = (s << h_shift) + j;
            row_map[rg] = Some(row as i32);
            let sm_off = (row * k + sk) * 4;
            slot_map[sm_off] = (2 * rg as i32) * y_vecs_per_row;
            slot_map[sm_off + 1] = (2 * rg as i32 + 1) * y_vecs_per_row;
            slot_map[sm_off + 2] = rg as i32;
            slot_map[sm_off + 3] = e_i32;
            if let (Some(src), Some(dst)) = (rw_in, rw_sorted.as_mut()) {
                dst[row * k + sk] = src[row * k + orig_col];
            }
        }
    }

    let route_words = if let Some(c) = meta.compact {
        let n_waves = meta.n_waves();
        let total = v2_moe_chunk_route_words(n_waves, meta.w_exp, c.w1_cols, c.w2_cols)
            .ok_or("compact route words overflow")? as usize;
        let mut words = vec![0u32; total];
        let mut w0 = 0u32;
        while w0 < n_waves {
            let w_cnt = c.c_waves.min(n_waves - w0);
            let chunk_base = v2_moe_chunk_route_words(w0, meta.w_exp, c.w1_cols, c.w2_cols)
                .ok_or("compact chunk base overflow")?;
            for dw in 0..w_cnt {
                let wave = w0 + dw;
                for u in 0..meta.w_exp {
                    let s = (wave * meta.w_exp + u) as usize;
                    let used = if slot_expert[s] >= 0 { slot_used[s] } else { 0 };
                    let word = v2_moe_route_word(used, meta.slot_rows, u, meta.w_exp)
                        .ok_or("v2_moe_route_word rejected valid slot")?;
                    let w1_base = v2_moe_wave_route_off(
                        chunk_base, dw, w_cnt, meta.w_exp, c.w1_cols, c.w2_cols, false,
                    )
                    .ok_or("v2_moe_wave_route_off w1 overflow")? as usize;
                    for col in 0..c.w1_cols as usize {
                        words[w1_base + col * meta.w_exp as usize + u as usize] = word;
                    }
                    let w2_base = v2_moe_wave_route_off(
                        chunk_base, dw, w_cnt, meta.w_exp, c.w1_cols, c.w2_cols, true,
                    )
                    .ok_or("v2_moe_wave_route_off w2 overflow")? as usize;
                    for col in 0..c.w2_cols as usize {
                        words[w2_base + col * meta.w_exp as usize + u as usize] = word;
                    }
                }
            }
            w0 += w_cnt;
        }
        Some(words)
    } else {
        None
    };

    Ok(ReconstructedRoutePlan {
        counts_physical,
        counts_useful,
        slot_expert,
        slot_used,
        slot_meta,
        row_map,
        slot_map,
        rw_sorted,
        route_words,
    })
}

/// Computes `w2` correction hit counts per 128-output group from `w2_ovf_idx` (`I32 [2, G, E]`).
pub fn compute_correction_hits(
    num_experts: u32,
    d_lat: u32,
    per_expert_useful: &[u32],
    w2_ovf_idx: &[i32],
) -> Result<CorrectionHitSummary, String> {
    if d_lat == 0 || d_lat % 128 != 0 {
        return Err(format!("d_lat {d_lat} must be a positive multiple of 128"));
    }
    let e_cnt = num_experts as usize;
    let n_groups = (d_lat / 128) as usize;
    if per_expert_useful.len() != e_cnt {
        return Err(format!(
            "per_expert_useful length {} != num_experts {e_cnt}",
            per_expert_useful.len()
        ));
    }
    let expected = e_cnt
        .checked_mul(n_groups)
        .and_then(|v| v.checked_mul(2))
        .ok_or("w2_ovf_idx size overflow")?;
    if w2_ovf_idx.len() != expected {
        return Err(format!(
            "w2_ovf_idx length {} != expected 2*(d_lat/128)*E={expected}",
            w2_ovf_idx.len()
        ));
    }
    let mut hits_by_group = vec![0u64; n_groups];
    let mut entries_by_group = vec![0u64; n_groups];
    let mut total_group_hits = 0u64;
    let mut total_entry_evals = 0u64;
    let mut expert_stats = Vec::new();

    for e in 0..e_cnt {
        let ucnt = per_expert_useful[e];
        let mut e_groups = 0u32;
        let mut e_entries = 0u32;
        for g in 0..n_groups {
            let cnt = w2_ovf_idx[(e * n_groups + g) * 2 + 1];
            if cnt < 0 {
                return Err(format!("negative w2_ovf_idx count {cnt} at e={e} g={g}"));
            }
            if cnt > 0 {
                e_groups += 1;
                e_entries = e_entries
                    .checked_add(cnt as u32)
                    .ok_or("expert overflow entry count overflow")?;
                if ucnt > 0 {
                    hits_by_group[g] += u64::from(ucnt);
                    let evals = u64::from(ucnt) * u64::from(cnt as u32);
                    entries_by_group[g] += evals;
                    total_group_hits += u64::from(ucnt);
                    total_entry_evals += evals;
                }
            }
        }
        if ucnt > 0 && e_entries > 0 {
            expert_stats.push(ExpertCorrectionStat {
                expert_id: e as u32,
                useful_count: ucnt,
                ovf_groups: e_groups,
                ovf_entries_per_hit: e_entries,
                total_entry_evals: u64::from(ucnt) * u64::from(e_entries),
            });
        }
    }

    expert_stats.sort_by(|a, b| {
        b.total_entry_evals
            .cmp(&a.total_entry_evals)
            .then_with(|| b.useful_count.cmp(&a.useful_count))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    expert_stats.truncate(10);

    Ok(CorrectionHitSummary {
        num_groups: n_groups,
        total_group_hits,
        total_entry_evals,
        hits_by_group,
        entries_by_group,
        top_experts: expert_stats,
    })
}

/// Validates a captured V2 route snapshot against all §7.2/§9.1 invariants and CPU reconstruction
/// (including all four words of every `slot_meta` entry), returning the structured census record.
pub fn validate_v2_route_snapshot(
    snap: &V2RouteSnapshot,
    w2_ovf_idx: Option<&[i32]>,
) -> Result<V2RouteCensus, String> {
    let meta = &snap.meta;
    let recon = reconstruct_v2_route_plan(meta, &snap.exp_meta, &snap.ids, snap.rw_in.as_deref())?;
    let k = meta.top_k as usize;
    let t = meta.rows as usize;
    let e_cnt = meta.num_experts as usize;
    let h = meta.slot_rows as usize;
    let n_slots = meta.n_slots as usize;
    let m_total = meta.m_total();

    if snap.row_map.len() != m_total {
        return Err(format!("row_map length {} != expected M_total={m_total}", snap.row_map.len()));
    }
    if snap.slot_map.len() != 4 * k * t {
        return Err(format!(
            "slot_map length {} != expected 4*K*T={}",
            snap.slot_map.len(),
            4 * k * t
        ));
    }
    if snap.slot_meta.len() != 4 * n_slots {
        return Err(format!(
            "slot_meta length {} != expected 4*N_slots={}",
            snap.slot_meta.len(),
            4 * n_slots
        ));
    }

    let hist_groups = if let Some(hist) = &snap.hist {
        if hist.is_empty() || hist.len() % e_cnt != 0 {
            return Err(format!("hist length {} is not a positive multiple of E={e_cnt}", hist.len()));
        }
        let g_cnt = hist.len() / e_cnt;
        let mut sum_e = vec![0u64; e_cnt];
        for g in 0..g_cnt {
            for e in 0..e_cnt {
                let v = hist[g * e_cnt + e];
                if v < 0 {
                    return Err(format!("hist[g={g}, e={e}] = {v} is negative"));
                }
                sum_e[e] += v as u64;
            }
        }
        for e in 0..e_cnt {
            if sum_e[e] != u64::from(recon.counts_physical[e]) {
                return Err(format!(
                    "hist sum for expert {e} = {} != id count {}",
                    sum_e[e], recon.counts_physical[e]
                ));
            }
        }
        Some(g_cnt)
    } else {
        None
    };

    let mut seen_empty = false;
    let mut occupied_slots = 0u32;
    let mut total_used = 0u64;
    let mut slot_meta_counts = vec![0u64; e_cnt];
    let mut prev_e = -1i32;
    let mut prev_used = h as u32;
    let mut slot_used_actual = vec![0u32; n_slots];
    let mut slot_e_actual = vec![-1i32; n_slots];

    for s in 0..n_slots {
        let base = s * 4;
        let e = snap.slot_meta[base];
        let w1_base = snap.slot_meta[base + 1];
        let w2_packed = snap.slot_meta[base + 2];
        let w3 = snap.slot_meta[base + 3] as u32;
        if e == -1 {
            if w1_base != 0 || w2_packed != 0 || w3 != 0 {
                return Err(format!(
                    "empty slot_meta[{s}] has non-zero payload ({w1_base}, {w2_packed}, {w3})"
                ));
            }
            seen_empty = true;
        } else {
            if seen_empty {
                return Err(format!("slot_meta[{s}] is occupied after an empty slot"));
            }
            if e < 0 || e >= meta.num_experts as i32 {
                return Err(format!(
                    "slot_meta[{s}].e = {e} out of range 0..{}",
                    meta.num_experts
                ));
            }
            let used = w3 & 0x7f;
            if used == 0 || used > meta.slot_rows {
                return Err(format!(
                    "slot_meta[{s}].used = {used} outside 1..={}",
                    meta.slot_rows
                ));
            }
            if e < prev_e {
                return Err(format!(
                    "slot_meta[{s}].e = {e} breaks ascending order after {prev_e}"
                ));
            }
            if e == prev_e && prev_used != meta.slot_rows {
                return Err(format!(
                    "slot_meta[{s}] repeats expert {e} after partial slot used={prev_used} < {}",
                    meta.slot_rows
                ));
            }
            prev_e = e;
            prev_used = used;
            occupied_slots += 1;
            total_used += u64::from(used);
            slot_meta_counts[e as usize] += u64::from(used);
            slot_e_actual[s] = e;
            slot_used_actual[s] = used;
        }

        let want = &recon.slot_meta[base..base + 4];
        if snap.slot_meta[base] != want[0] {
            return Err(format!(
                "slot_meta[{s}] word 0 (expert) = {} != expected {}",
                snap.slot_meta[base], want[0]
            ));
        }
        if snap.slot_meta[base + 1] != want[1] {
            return Err(format!(
                "slot_meta[{s}] word 1 (w1_tile_base) = {} != expected {}",
                snap.slot_meta[base + 1],
                want[1]
            ));
        }
        if snap.slot_meta[base + 2] != want[2] {
            return Err(format!(
                "slot_meta[{s}] word 2 (l_live4/tiles_w1/uhi) = 0x{:08x} != expected 0x{:08x}",
                snap.slot_meta[base + 2] as u32,
                want[2] as u32
            ));
        }
        if snap.slot_meta[base + 3] != want[3] {
            return Err(format!(
                "slot_meta[{s}] word 3 (p_base_w2/used) = 0x{:08x} != expected 0x{:08x}",
                snap.slot_meta[base + 3] as u32,
                want[3] as u32
            ));
        }
    }

    let expected_phys_routes = (t as u64) * (k as u64);
    if total_used != expected_phys_routes {
        return Err(format!(
            "slot_meta sum(used) = {total_used} != physical routes K*T={expected_phys_routes}"
        ));
    }
    for e in 0..e_cnt {
        if slot_meta_counts[e] != u64::from(recon.counts_physical[e]) {
            return Err(format!(
                "slot_meta count for expert {e} = {} != id count {}",
                slot_meta_counts[e], recon.counts_physical[e]
            ));
        }
    }

    let mut visited_rg = vec![false; m_total];
    let mut visited_count = 0u64;
    let y_vecs_per_row = (meta.d_lat / 64) as i32;
    for row in 0..t {
        let mut prev_slot_e = -1i32;
        for sk in 0..k {
            let sm_off = (row * k + sk) * 4;
            let y_hi = snap.slot_map[sm_off];
            let y_lo = snap.slot_map[sm_off + 1];
            let rg = snap.slot_map[sm_off + 2];
            let e = snap.slot_map[sm_off + 3];
            if e < 0 || e >= meta.num_experts as i32 {
                return Err(format!(
                    "slot_map[row={row}, sk={sk}].e = {e} out of range 0..{}",
                    meta.num_experts
                ));
            }
            if sk > 0 && e <= prev_slot_e {
                return Err(format!(
                    "slot_map[row={row}, sk={sk}].e = {e} not strictly ascending after {prev_slot_e}"
                ));
            }
            prev_slot_e = e;
            if rg < 0 || rg as usize >= m_total {
                return Err(format!(
                    "slot_map[row={row}, sk={sk}].rg = {rg} out of range 0..{m_total}"
                ));
            }
            let rgu = rg as usize;
            let s = rgu / h;
            let j = rgu % h;
            if slot_e_actual[s] != e || j >= slot_used_actual[s] as usize {
                return Err(format!(
                    "slot_map[row={row}, sk={sk}] points to rg={rg} (slot={s}, j={j}) incompatible with slot_meta (e={}, used={})",
                    slot_e_actual[s], slot_used_actual[s]
                ));
            }
            if y_hi != (2 * rg) * y_vecs_per_row || y_lo != (2 * rg + 1) * y_vecs_per_row {
                return Err(format!(
                    "slot_map[row={row}, sk={sk}] y_vecs=({y_hi}, {y_lo}) != expected ({}, {})",
                    (2 * rg) * y_vecs_per_row,
                    (2 * rg + 1) * y_vecs_per_row
                ));
            }
            if visited_rg[rgu] {
                return Err(format!(
                    "duplicate pooled row rg={rg} referenced by slot_map[row={row}, sk={sk}]"
                ));
            }
            visited_rg[rgu] = true;
            visited_count += 1;
            if snap.row_map[rgu] != row as i32 {
                return Err(format!(
                    "row_map[rg={rg}] = {} != inverse token row {row}",
                    snap.row_map[rgu]
                ));
            }
            for f in 0..4 {
                if snap.slot_map[sm_off + f] != recon.slot_map[sm_off + f] {
                    return Err(format!(
                        "slot_map[row={row}, sk={sk}][{f}] = {} != CPU reconstruction {}",
                        snap.slot_map[sm_off + f],
                        recon.slot_map[sm_off + f]
                    ));
                }
            }
        }
    }
    if visited_count != expected_phys_routes {
        return Err(format!(
            "visited pooled rows {visited_count} != physical routes {expected_phys_routes}"
        ));
    }
    for s in 0..occupied_slots as usize {
        for j in 0..slot_used_actual[s] as usize {
            let rg = s * h + j;
            if !visited_rg[rg] {
                return Err(format!("active pooled row rg={rg} (slot={s}, j={j}) unvisited"));
            }
            if Some(snap.row_map[rg]) != recon.row_map[rg] {
                return Err(format!(
                    "row_map[rg={rg}] = {} != CPU reconstruction {:?}",
                    snap.row_map[rg], recon.row_map[rg]
                ));
            }
        }
    }

    if let Some(got_rw) = &snap.rw_sorted {
        if got_rw.len() != k * t {
            return Err(format!("rw_sorted length {} != expected K*T={}", got_rw.len(), k * t));
        }
        for (i, &v) in got_rw.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("rw_sorted[{i}] = {v} is not finite"));
            }
        }
        if let Some(want_rw) = &recon.rw_sorted {
            for (i, (&g, &w)) in got_rw.iter().zip(want_rw).enumerate() {
                if g.to_bits() != w.to_bits() {
                    return Err(format!(
                        "rw_sorted[{i}] = {g} (0x{:08x}) != CPU reconstruction {w} (0x{:08x})",
                        g.to_bits(),
                        w.to_bits()
                    ));
                }
            }
        }
    }

    match (meta.dispatch_mode, &snap.route_words, &recon.route_words) {
        (RouteDispatchMode::Compact, None, _) => {
            return Err("compact dispatch snapshot is missing route_words".into());
        }
        (RouteDispatchMode::Static, Some(_), _) => {
            return Err("static dispatch snapshot unexpectedly includes route_words".into());
        }
        (RouteDispatchMode::Compact, Some(got), Some(want)) => {
            if got.len() != want.len() {
                return Err(format!("route_words length {} != expected {}", got.len(), want.len()));
            }
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                if g != w {
                    return Err(format!(
                        "route_words[{i}] = 0x{g:08x} != CPU reconstruction 0x{w:08x}"
                    ));
                }
            }
        }
        _ => {}
    }

    let (distinct_u, max_eu, max_cu, s32_u, s64_u) = summarize_counts(&recon.counts_useful);
    let (distinct_p, max_ep, max_cp, s32_p, s64_p) = summarize_counts(&recon.counts_physical);
    let total_useful_routes = (meta.valid_rows as u64) * (meta.top_k as u64);
    let masked_routes = expected_phys_routes - total_useful_routes;

    let mut active_waves = 0u32;
    let mut same_wave_dup_pairs = 0u32;
    let w_exp = meta.w_exp as usize;
    for wave in 0..meta.n_waves() as usize {
        let base = wave * w_exp;
        let mut any = false;
        for u in 0..w_exp {
            if slot_e_actual[base + u] >= 0 {
                any = true;
            }
            if u + 1 < w_exp
                && slot_e_actual[base + u] >= 0
                && slot_e_actual[base + u] == slot_e_actual[base + u + 1]
            {
                same_wave_dup_pairs += 1;
            }
        }
        if any {
            active_waves += 1;
        }
    }

    let (non_null_tiles_w1, non_null_tiles_w2) = match meta.compact {
        Some(c) => (
            Some(occupied_slots.saturating_mul(c.w1_cols)),
            Some(occupied_slots.saturating_mul(c.w2_cols)),
        ),
        None => (None, None),
    };

    let correction_hits = match w2_ovf_idx {
        Some(idx) => Some(compute_correction_hits(
            meta.num_experts,
            meta.d_lat,
            &recon.counts_useful,
            idx,
        )?),
        None => None,
    };

    Ok(V2RouteCensus {
        meta: meta.clone(),
        plan_digest: snapshot_digest_hex(snap),
        total_useful_routes,
        total_physical_routes: expected_phys_routes,
        masked_routes,
        distinct_experts_useful: distinct_u,
        distinct_experts_physical: distinct_p,
        max_expert_id_useful: max_eu,
        max_expert_count_useful: max_cu,
        max_expert_id_physical: max_ep,
        max_expert_count_physical: max_cp,
        occupied_slots_actual: occupied_slots,
        occupied_slots_h32_useful: s32_u,
        occupied_slots_h64_useful: s64_u,
        occupied_slots_h32_physical: s32_p,
        occupied_slots_h64_physical: s64_p,
        fills_w1: occupied_slots,
        fills_w2: occupied_slots,
        active_waves,
        non_null_tiles_w1,
        non_null_tiles_w2,
        same_wave_dup_pairs,
        per_expert_useful: recon.counts_useful,
        per_expert_physical: recon.counts_physical,
        hist_groups,
        correction_hits,
    })
}

fn summarize_counts(counts: &[u32]) -> (u32, u32, u32, u32, u32) {
    let mut distinct = 0u32;
    let mut max_e = 0u32;
    let mut max_c = 0u32;
    let mut s32 = 0u32;
    let mut s64 = 0u32;
    for (e, &c) in counts.iter().enumerate() {
        if c > 0 {
            distinct += 1;
            s32 += c.div_ceil(32);
            s64 += c.div_ceil(64);
            if c > max_c {
                max_c = c;
                max_e = e as u32;
            }
        }
    }
    (distinct, max_e, max_c, s32, s64)
}

fn push_meta_fields(o: &mut String, m: &V2RouteMeta, plan_digest: &str) {
    push_kv_u64(o, "schema_version", u64::from(m.schema_version), true);
    push_kv_str(o, "plan_digest", plan_digest);
    push_kv_u64(o, "block_idx", m.block_idx as u64, false);
    o.push_str(",\"checkpoint_layer\":");
    match m.checkpoint_layer {
        Some(l) => {
            let _ = write!(o, "{l}");
        }
        None => o.push_str("null"),
    }
    push_kv_u64(o, "rows", u64::from(m.rows), false);
    push_kv_u64(o, "valid_rows", u64::from(m.valid_rows), false);
    push_kv_u64(o, "num_experts", u64::from(m.num_experts), false);
    push_kv_u64(o, "top_k", u64::from(m.top_k), false);
    push_kv_u64(o, "slot_rows", u64::from(m.slot_rows), false);
    push_kv_u64(o, "n_slots", u64::from(m.n_slots), false);
    push_kv_u64(o, "w_exp", u64::from(m.w_exp), false);
    push_kv_u64(o, "d_lat", u64::from(m.d_lat), false);
    push_kv_u64(o, "d_exp_orig", u64::from(m.d_exp_orig), false);
    push_kv_u64(o, "d_exp_live", u64::from(m.d_exp_live), false);
    push_kv_str(o, "dispatch_mode", m.dispatch_mode.as_str());
    push_kv_str(o, "route_source", m.route_source.as_str());
    push_kv_str(o, "input_source", &m.input_source);
    push_kv_u64(o, "ref_rows_available", u64::from(m.ref_rows_available), false);
    push_kv_str(o, "checkpoint_digest", &m.checkpoint_digest);
    push_kv_str(o, "input_bi_sha256", &m.input_bi_sha256);
    push_kv_str(o, "input_mx_sha256", &m.input_mx_sha256);
    push_kv_str(o, "output_sha256", &m.output_sha256);
    push_kv_str(o, "experiment", &m.experiment);
    push_kv_str(o, "build", &m.build);
}

impl V2RouteCensus {
    /// Serializes this census record as a single compact JSON line.
    pub fn to_json_line(&self) -> String {
        let mut o = String::with_capacity(2048);
        o.push('{');
        push_meta_fields(&mut o, &self.meta, &self.plan_digest);
        push_kv_u64(&mut o, "total_useful_routes", self.total_useful_routes, false);
        push_kv_u64(&mut o, "total_physical_routes", self.total_physical_routes, false);
        push_kv_u64(&mut o, "masked_routes", self.masked_routes, false);
        push_kv_u64(&mut o, "distinct_experts_useful", u64::from(self.distinct_experts_useful), false);
        push_kv_u64(&mut o, "distinct_experts_physical", u64::from(self.distinct_experts_physical), false);
        push_kv_u64(&mut o, "max_expert_id_useful", u64::from(self.max_expert_id_useful), false);
        push_kv_u64(&mut o, "max_expert_count_useful", u64::from(self.max_expert_count_useful), false);
        push_kv_u64(&mut o, "max_expert_id_physical", u64::from(self.max_expert_id_physical), false);
        push_kv_u64(&mut o, "max_expert_count_physical", u64::from(self.max_expert_count_physical), false);
        push_kv_u64(&mut o, "occupied_slots_actual", u64::from(self.occupied_slots_actual), false);
        push_kv_u64(&mut o, "occupied_slots_h32_useful", u64::from(self.occupied_slots_h32_useful), false);
        push_kv_u64(&mut o, "occupied_slots_h64_useful", u64::from(self.occupied_slots_h64_useful), false);
        push_kv_u64(&mut o, "occupied_slots_h32_physical", u64::from(self.occupied_slots_h32_physical), false);
        push_kv_u64(&mut o, "occupied_slots_h64_physical", u64::from(self.occupied_slots_h64_physical), false);
        push_kv_u64(&mut o, "fills_w1", u64::from(self.fills_w1), false);
        push_kv_u64(&mut o, "fills_w2", u64::from(self.fills_w2), false);
        push_kv_u64(&mut o, "active_waves", u64::from(self.active_waves), false);
        push_kv_opt_u64(&mut o, "non_null_tiles_w1", self.non_null_tiles_w1.map(u64::from));
        push_kv_opt_u64(&mut o, "non_null_tiles_w2", self.non_null_tiles_w2.map(u64::from));
        push_kv_u64(&mut o, "same_wave_dup_pairs", u64::from(self.same_wave_dup_pairs), false);
        push_kv_opt_u64(&mut o, "hist_groups", self.hist_groups.map(|v| v as u64));
        o.push_str(",\"per_expert_useful\":");
        push_u32_array(&mut o, &self.per_expert_useful);
        o.push_str(",\"correction_hits\":");
        match &self.correction_hits {
            None => o.push_str("null"),
            Some(ch) => {
                o.push('{');
                push_kv_u64(&mut o, "num_groups", ch.num_groups as u64, true);
                push_kv_u64(&mut o, "total_group_hits", ch.total_group_hits, false);
                push_kv_u64(&mut o, "total_entry_evals", ch.total_entry_evals, false);
                o.push_str(",\"hits_by_group\":");
                push_u64_array(&mut o, &ch.hits_by_group);
                o.push_str(",\"entries_by_group\":");
                push_u64_array(&mut o, &ch.entries_by_group);
                o.push_str(",\"top_experts\":[");
                for (i, ex) in ch.top_experts.iter().enumerate() {
                    if i > 0 {
                        o.push(',');
                    }
                    let _ = write!(
                        &mut o,
                        "{{\"expert_id\":{},\"useful_count\":{},\"ovf_groups\":{},\"ovf_entries_per_hit\":{},\"total_entry_evals\":{}}}",
                        ex.expert_id, ex.useful_count, ex.ovf_groups, ex.ovf_entries_per_hit, ex.total_entry_evals
                    );
                }
                o.push_str("]}");
            }
        }
        o.push('}');
        o
    }
}

/// Serializes a full validated [`V2RouteSnapshot`] to JSON with its SHA-256 `plan_digest`.
pub fn dump_snapshot_to_json(snap: &V2RouteSnapshot) -> Result<String, String> {
    snap.meta.validate_bounds()?;
    let digest = snapshot_digest_hex(snap);
    let mut o = String::with_capacity(4096 + snap.slot_map.len() * 6);
    o.push('{');
    push_meta_fields(&mut o, &snap.meta, &digest);
    o.push_str(",\"compact\":");
    match snap.meta.compact {
        None => o.push_str("null"),
        Some(c) => {
            let _ = write!(
                &mut o,
                "{{\"c_waves\":{},\"w1_cols\":{},\"w2_cols\":{}}}",
                c.c_waves, c.w1_cols, c.w2_cols
            );
        }
    }
    o.push_str(",\"exp_meta\":");
    push_i32_array(&mut o, &snap.exp_meta);
    o.push_str(",\"ids\":");
    push_i32_array(&mut o, &snap.ids);
    o.push_str(",\"rw_in_bits\":");
    match &snap.rw_in {
        None => o.push_str("null"),
        Some(v) => push_f32_bits_array(&mut o, v),
    }
    o.push_str(",\"rw_sorted_bits\":");
    match &snap.rw_sorted {
        None => o.push_str("null"),
        Some(v) => push_f32_bits_array(&mut o, v),
    }
    o.push_str(",\"hist\":");
    match &snap.hist {
        None => o.push_str("null"),
        Some(v) => push_i32_array(&mut o, v),
    }
    o.push_str(",\"row_map\":");
    push_i32_array(&mut o, &snap.row_map);
    o.push_str(",\"slot_map\":");
    push_i32_array(&mut o, &snap.slot_map);
    o.push_str(",\"slot_meta\":");
    push_i32_array(&mut o, &snap.slot_meta);
    o.push_str(",\"route_words\":");
    match &snap.route_words {
        None => o.push_str("null"),
        Some(v) => push_u32_array(&mut o, v),
    }
    o.push('}');
    Ok(o)
}

/// Parses and strictly validates a JSON route dump (schema version, bounds, digest, and invariants).
pub fn parse_and_validate_dump_json(text: &str) -> Result<(V2RouteSnapshot, V2RouteCensus), String> {
    let val = parse_json(text).map_err(|e| format!("parse route dump JSON: {e}"))?;
    let schema_version = req_u32(&val, "schema_version")?;
    if schema_version != ROUTE_CENSUS_SCHEMA_VERSION {
        return Err(format!(
            "unsupported route dump schema_version {schema_version} (expected {ROUTE_CENSUS_SCHEMA_VERSION})"
        ));
    }
    let want_digest = req_str(&val, "plan_digest")?;
    if !is_sha256_hex(&want_digest) {
        return Err(format!("invalid plan_digest format {want_digest:?}"));
    }
    let compact = match val.get("compact") {
        None | Some(JsonValue::Null) => None,
        Some(c) => Some(RouteCompactLayout {
            c_waves: req_u32(c, "c_waves")?,
            w1_cols: req_u32(c, "w1_cols")?,
            w2_cols: req_u32(c, "w2_cols")?,
        }),
    };
    let checkpoint_layer = match val.get("checkpoint_layer") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(
            usize::try_from(v.as_u64().ok_or("checkpoint_layer must be non-negative integer")?)
                .map_err(|_| "checkpoint_layer overflow")?,
        ),
    };
    let meta = V2RouteMeta {
        schema_version,
        block_idx: req_usize(&val, "block_idx")?,
        checkpoint_layer,
        rows: req_u32(&val, "rows")?,
        valid_rows: req_u32(&val, "valid_rows")?,
        num_experts: req_u32(&val, "num_experts")?,
        top_k: req_u32(&val, "top_k")?,
        slot_rows: req_u32(&val, "slot_rows")?,
        n_slots: req_u32(&val, "n_slots")?,
        w_exp: req_u32(&val, "w_exp")?,
        d_lat: req_u32(&val, "d_lat")?,
        d_exp_orig: req_u32(&val, "d_exp_orig")?,
        d_exp_live: req_u32(&val, "d_exp_live")?,
        dispatch_mode: RouteDispatchMode::parse(&req_str(&val, "dispatch_mode")?)?,
        route_source: RouteSource::parse(&req_str(&val, "route_source")?)?,
        compact,
        input_source: req_str(&val, "input_source")?,
        ref_rows_available: req_u32(&val, "ref_rows_available")?,
        checkpoint_digest: req_str(&val, "checkpoint_digest")?,
        input_bi_sha256: req_str(&val, "input_bi_sha256")?,
        input_mx_sha256: req_str(&val, "input_mx_sha256")?,
        output_sha256: req_str(&val, "output_sha256")?,
        experiment: opt_str(&val, "experiment").unwrap_or_default(),
        build: opt_str(&val, "build").unwrap_or_default(),
    };
    let snap = V2RouteSnapshot {
        meta,
        exp_meta: req_i32_vec(&val, "exp_meta")?,
        ids: req_i32_vec(&val, "ids")?,
        rw_in: opt_f32_bits_vec(&val, "rw_in_bits")?,
        rw_sorted: opt_f32_bits_vec(&val, "rw_sorted_bits")?,
        hist: opt_i32_vec(&val, "hist")?,
        row_map: req_i32_vec(&val, "row_map")?,
        slot_map: req_i32_vec(&val, "slot_map")?,
        slot_meta: req_i32_vec(&val, "slot_meta")?,
        route_words: opt_u32_vec(&val, "route_words")?,
    };
    let got_digest = snapshot_digest_hex(&snap);
    if got_digest != want_digest {
        return Err(format!(
            "route dump plan_digest mismatch: file={want_digest} computed={got_digest}"
        ));
    }
    let census = validate_v2_route_snapshot(&snap, None)?;
    Ok((snap, census))
}

/// Loads and validates a route dump JSON file from disk.
pub fn load_and_validate_dump_file(path: &Path) -> Result<(V2RouteSnapshot, V2RouteCensus), String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("read route dump {}: {e}", path.display()))?;
    parse_and_validate_dump_json(&text)
}

/// Writes a route dump JSON file without overwriting any existing file.
pub fn write_dump_file_new(path: &Path, snap: &V2RouteSnapshot) -> Result<(), String> {
    let json = dump_snapshot_to_json(snap)?;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("create route dump {} (refusing overwrite): {e}", path.display()))?;
    f.write_all(json.as_bytes())
        .map_err(|e| format!("write route dump {}: {e}", path.display()))
}

/// Parsed options for `--nc-direct-check v2-route-census:<spec>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteCensusCliSpec {
    pub flash_dir: Option<PathBuf>,
    pub ref_dir: Option<PathBuf>,
    pub inputs_path: Option<PathBuf>,
    pub max_bytes: u64,
    pub blocks: Vec<usize>,
    pub rows: Vec<u32>,
    pub slot_h: u32,
    pub dispatch: RouteDispatchMode,
    pub mode: RouteCaptureMode,
    pub replay_path: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub experiment: String,
    pub valid_rows: Option<u32>,
}

/// Parses a strict `key=val,key=val` spec for `v2-route-census:<spec>` (`;` separates list items).
pub fn parse_route_census_cli_spec(spec: &str) -> Result<RouteCensusCliSpec, String> {
    let mut flash_dir = None;
    let mut ref_dir = None;
    let mut inputs_path = None;
    let mut max_bytes = None;
    let mut blocks: Option<Vec<usize>> = None;
    let mut rows: Option<Vec<u32>> = None;
    let mut slot_h = 32u32;
    let mut dispatch = RouteDispatchMode::Static;
    let mut mode: Option<RouteCaptureMode> = None;
    let mut replay_path = None;
    let mut out_dir = None;
    let mut experiment = String::new();
    let mut valid_rows = None;
    let mut seen: BTreeMap<&str, ()> = BTreeMap::new();

    if !spec.trim().is_empty() {
        for entry in spec.split(',') {
            let (k, v) = entry
                .split_once('=')
                .ok_or_else(|| format!("v2-route-census spec entry {entry:?} missing '='"))?;
            let k = k.trim();
            let v = v.trim();
            if k.is_empty() || v.is_empty() {
                return Err(format!("v2-route-census spec entry {entry:?} has empty key or value"));
            }
            if seen.insert(k, ()).is_some() {
                return Err(format!("duplicate key {k:?} in v2-route-census spec"));
            }
            match k {
                "flash" => flash_dir = Some(PathBuf::from(v)),
                "ref" => ref_dir = Some(PathBuf::from(v)),
                "inputs" => inputs_path = Some(PathBuf::from(v)),
                "max_bytes" => max_bytes = Some(activation_limit(v)?),
                "blocks" => {
                    let mut list = Vec::new();
                    for item in v.split(';') {
                        let b = item
                            .trim()
                            .parse::<usize>()
                            .map_err(|_| format!("invalid block index {item:?}"))?;
                        list.push(b);
                    }
                    if list.is_empty() {
                        return Err("blocks list must not be empty".into());
                    }
                    blocks = Some(list);
                }
                "rows" => {
                    let mut list = Vec::new();
                    for item in v.split(';') {
                        let t = item
                            .trim()
                            .parse::<u32>()
                            .map_err(|_| format!("invalid rows value {item:?}"))?;
                        if t == 0 {
                            return Err("rows entry must be > 0".into());
                        }
                        list.push(t);
                    }
                    if list.is_empty() {
                        return Err("rows list must not be empty".into());
                    }
                    rows = Some(list);
                }
                "slot_h" => {
                    let h = v
                        .parse::<u32>()
                        .map_err(|_| format!("invalid slot_h {v:?}; expected 32 or 64"))?;
                    if h != 32 && h != 64 {
                        return Err(format!("unsupported slot_h {h}; expected 32 or 64"));
                    }
                    slot_h = h;
                }
                "dispatch" => dispatch = RouteDispatchMode::parse(v)?,
                "mode" => mode = Some(RouteCaptureMode::parse(v)?),
                "replay" => replay_path = Some(PathBuf::from(v)),
                "out" => out_dir = Some(PathBuf::from(v)),
                "experiment" => experiment = v.to_string(),
                "valid_rows" => {
                    let vr = v
                        .parse::<u32>()
                        .map_err(|_| format!("invalid valid_rows {v:?}"))?;
                    valid_rows = Some(vr);
                }
                other => {
                    return Err(format!(
                        "unknown v2-route-census key {other:?} (supported: flash, ref, inputs, blocks, rows, slot_h, dispatch, mode, replay, out, experiment, valid_rows)"
                    ));
                }
            }
        }
    }

    let mode = match (mode, &out_dir) {
        (Some(RouteCaptureMode::Full), None) => {
            return Err(
                "mode=full requires out=<dir> so route dumps are not discarded; pass mode=counts to omit dump files".into(),
            );
        }
        (Some(m), _) => m,
        (None, Some(_)) if replay_path.is_none() => RouteCaptureMode::Full,
        (None, Some(_)) => RouteCaptureMode::Counts,
        (None, None) => RouteCaptureMode::Counts,
    };
    let blocks = blocks.unwrap_or_else(|| vec![11, 12, 13, 17, 27, 30]);
    let rows = rows.unwrap_or_else(|| {
        if slot_h >= 64 {
            vec![1, 4, 1024, 4096]
        } else {
            vec![1, 4, 1024]
        }
    });
    let max_t = if slot_h >= 64 { 8192u32 } else { 4096u32 };
    for &t in &rows {
        if t > max_t {
            return Err(format!("rows={t} exceeds limit {max_t} for slot_h={slot_h}"));
        }
        if let Some(vr) = valid_rows {
            if vr > t {
                return Err(format!("valid_rows={vr} exceeds rows={t}"));
            }
        }
    }
    if max_bytes.is_some() && inputs_path.is_none() {
        return Err("max_bytes requires inputs=<bundle>".into());
    }
    if inputs_path.is_some() && ref_dir.is_some() {
        return Err("inputs=<bundle> and ref=<dir> are mutually exclusive".into());
    }
    if inputs_path.is_some() && replay_path.is_none() {
        return Err("inputs=<bundle> requires replay=<dump.json>".into());
    }
    if replay_path.is_some() {
        if blocks.len() != 1 {
            return Err("replay mode requires exactly one block in blocks=<idx>".into());
        }
        if rows.len() != 1 {
            return Err("replay mode requires exactly one row count in rows=<T>".into());
        }
    }
    Ok(RouteCensusCliSpec {
        flash_dir,
        ref_dir,
        inputs_path,
        max_bytes: max_bytes.unwrap_or(DEFAULT_SERVED_ACT_MAX_BYTES),
        blocks,
        rows,
        slot_h,
        dispatch,
        mode,
        replay_path,
        out_dir,
        experiment,
        valid_rows,
    })
}

fn push_kv_u64(o: &mut String, k: &str, v: u64, first: bool) {
    if !first {
        o.push(',');
    }
    let _ = write!(o, "{}:{v}", quote_json(k));
}

fn push_kv_opt_u64(o: &mut String, k: &str, v: Option<u64>) {
    o.push(',');
    match v {
        Some(n) => {
            let _ = write!(o, "{}:{n}", quote_json(k));
        }
        None => {
            let _ = write!(o, "{}:null", quote_json(k));
        }
    }
}

fn push_kv_str(o: &mut String, k: &str, v: &str) {
    o.push(',');
    let _ = write!(o, "{}:{}", quote_json(k), quote_json(v));
}

fn push_i32_array(o: &mut String, xs: &[i32]) {
    o.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
}

fn push_u32_array(o: &mut String, xs: &[u32]) {
    o.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
}

fn push_u64_array(o: &mut String, xs: &[u64]) {
    o.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{x}");
    }
    o.push(']');
}

fn push_f32_bits_array(o: &mut String, xs: &[f32]) {
    o.push('[');
    for (i, &x) in xs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "{}", x.to_bits());
    }
    o.push(']');
}

fn req_u32(obj: &JsonValue, key: &str) -> Result<u32, String> {
    let v = obj.get(key).ok_or_else(|| format!("missing field {key:?}"))?;
    let n = v
        .as_u64()
        .ok_or_else(|| format!("field {key:?} must be non-negative integer"))?;
    u32::try_from(n).map_err(|_| format!("field {key:?} overflows u32"))
}

fn req_usize(obj: &JsonValue, key: &str) -> Result<usize, String> {
    let v = obj.get(key).ok_or_else(|| format!("missing field {key:?}"))?;
    let n = v
        .as_u64()
        .ok_or_else(|| format!("field {key:?} must be non-negative integer"))?;
    usize::try_from(n).map_err(|_| format!("field {key:?} overflows usize"))
}

fn req_str(obj: &JsonValue, key: &str) -> Result<String, String> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .map(|s| s.to_owned())
        .ok_or_else(|| format!("missing or non-string field {key:?}"))
}

fn opt_str(obj: &JsonValue, key: &str) -> Option<String> {
    obj.get(key).and_then(JsonValue::as_str).map(|s| s.to_owned())
}

fn req_i32_vec(obj: &JsonValue, key: &str) -> Result<Vec<i32>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field {key:?}"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let n = item.as_i64().ok_or_else(|| format!("{key}[{i}] must be integer"))?;
        out.push(i32::try_from(n).map_err(|_| format!("{key}[{i}] overflows i32"))?);
    }
    Ok(out)
}

fn opt_i32_vec(obj: &JsonValue, key: &str) -> Result<Option<Vec<i32>>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(_) => req_i32_vec(obj, key).map(Some),
    }
}

fn opt_u32_vec(obj: &JsonValue, key: &str) -> Result<Option<Vec<u32>>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| format!("field {key:?} must be array or null"))?;
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let n = item
                    .as_u64()
                    .ok_or_else(|| format!("{key}[{i}] must be non-negative integer"))?;
                out.push(u32::try_from(n).map_err(|_| format!("{key}[{i}] overflows u32"))?);
            }
            Ok(Some(out))
        }
    }
}

fn opt_f32_bits_vec(obj: &JsonValue, key: &str) -> Result<Option<Vec<f32>>, String> {
    opt_u32_vec(obj, key).map(|opt| opt.map(|v| v.into_iter().map(f32::from_bits).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_exp_meta(num_experts: usize) -> Vec<i32> {
        let mut exp_meta = Vec::with_capacity(4 * num_experts);
        for e in 0..num_experts {
            let tbase = (e * 2) as i32;
            let tw1 = 2i32;
            let p_hi = (((e * 10) as u32) << 1) | ((e as u32) & 1);
            let l_live4 = 512i32;
            exp_meta.extend_from_slice(&[tbase, tw1, p_hi as i32, l_live4]);
        }
        exp_meta
    }

    fn make_meta(rows: u32, valid_rows: u32, slot_rows: u32, dispatch_mode: RouteDispatchMode) -> V2RouteMeta {
        let num_experts = 64u32;
        let top_k = 4u32;
        let w_exp = 2u32;
        let min_s = required_min_slots(num_experts, top_k, rows, slot_rows).unwrap();
        let n_slots = min_s.next_multiple_of(w_exp);
        let compact = match dispatch_mode {
            RouteDispatchMode::Static => None,
            RouteDispatchMode::Compact => Some(RouteCompactLayout {
                c_waves: (n_slots / w_exp).min(4),
                w1_cols: 2,
                w2_cols: 1,
            }),
        };
        V2RouteMeta {
            schema_version: ROUTE_CENSUS_SCHEMA_VERSION,
            block_idx: 13,
            checkpoint_layer: Some(23),
            rows,
            valid_rows,
            num_experts,
            top_k,
            slot_rows,
            n_slots,
            w_exp,
            d_lat: 256,
            d_exp_orig: 512,
            d_exp_live: 512,
            dispatch_mode,
            route_source: RouteSource::Routed,
            compact,
            input_source: "unit_test".into(),
            ref_rows_available: rows,
            checkpoint_digest: sha256_bytes_hex(b"ckpt"),
            input_bi_sha256: sha256_bytes_hex(b"bi"),
            input_mx_sha256: sha256_bytes_hex(b"mx"),
            output_sha256: sha256_bytes_hex(b"out"),
            experiment: "t7".into(),
            build: "host".into(),
        }
    }

    fn build_valid_snapshot(
        meta: V2RouteMeta,
        ids: Vec<i32>,
        rw_in: Vec<f32>,
        hist_groups: Option<usize>,
    ) -> V2RouteSnapshot {
        let exp_meta = test_exp_meta(meta.num_experts as usize);
        let recon = reconstruct_v2_route_plan(&meta, &exp_meta, &ids, Some(&rw_in)).unwrap();
        let row_map = recon.row_map.into_iter().map(|v| v.unwrap_or(-1)).collect();
        let hist = hist_groups.map(|g_cnt| {
            let e_cnt = meta.num_experts as usize;
            let k = meta.top_k as usize;
            let t = meta.rows as usize;
            let t_per_g = t.div_ceil(g_cnt);
            let mut h_buf = vec![0i32; g_cnt * e_cnt];
            for g in 0..g_cnt {
                let t0 = g * t_per_g;
                let t1 = (t0 + t_per_g).min(t);
                for row in t0..t1 {
                    for col in 0..k {
                        h_buf[g * e_cnt + ids[row * k + col] as usize] += 1;
                    }
                }
            }
            h_buf
        });
        V2RouteSnapshot {
            meta,
            exp_meta,
            ids,
            rw_in: Some(rw_in),
            rw_sorted: recon.rw_sorted,
            hist,
            row_map,
            slot_map: recon.slot_map,
            slot_meta: recon.slot_meta,
            route_words: recon.route_words,
        }
    }

    #[test]
    fn valid_single_pass_static_and_compact_round_trip() {
        let meta = make_meta(16, 12, 16, RouteDispatchMode::Static);
        let ids: Vec<i32> = (0..16)
            .flat_map(|r| [(r % 64), (r + 1) % 64, (r + 5) % 64, (r + 9) % 64])
            .collect();
        let rw: Vec<f32> = (0..ids.len()).map(|i| 0.1 + (i as f32) * 0.01).collect();
        let snap = build_valid_snapshot(meta, ids.clone(), rw.clone(), None);
        let census = validate_v2_route_snapshot(&snap, None).expect("static valid");
        assert_eq!(census.total_physical_routes, 64);
        assert_eq!(census.total_useful_routes, 48);
        assert_eq!(census.masked_routes, 16);
        assert_eq!(census.fills_w1, census.occupied_slots_actual);
        assert_eq!(census.fills_w2, census.occupied_slots_actual);

        let dumped = dump_snapshot_to_json(&snap).expect("dump json");
        let (reloaded, reloaded_census) =
            parse_and_validate_dump_json(&dumped).expect("reload dump");
        assert_eq!(reloaded, snap);
        assert_eq!(reloaded_census.plan_digest, census.plan_digest);
        let line = census.to_json_line();
        let parsed = parse_json(&line).expect("census json line parses");
        assert_eq!(parsed.get("schema_version").and_then(JsonValue::as_u64), Some(1));
        assert_eq!(parsed.get("masked_routes").and_then(JsonValue::as_u64), Some(16));

        let c_meta = make_meta(16, 16, 16, RouteDispatchMode::Compact);
        let c_snap = build_valid_snapshot(c_meta, ids, rw, None);
        let c_census = validate_v2_route_snapshot(&c_snap, None).expect("compact valid");
        assert_eq!(c_census.non_null_tiles_w1, Some(c_census.occupied_slots_actual * 2));
        assert_eq!(c_census.non_null_tiles_w2, Some(c_census.occupied_slots_actual));
    }

    #[test]
    fn valid_three_pass_with_hist_same_wave_dup_and_correction_hits() {
        let meta = make_meta(96, 80, 32, RouteDispatchMode::Compact);
        let mut ids = Vec::with_capacity(96 * 4);
        for row in 0..96 {
            if row % 2 == 0 {
                ids.extend_from_slice(&[3, 1, 0, 2]);
            } else {
                ids.extend_from_slice(&[0, 2, 3, 1]);
            }
        }
        let rw: Vec<f32> = (0..ids.len()).map(|i| 0.25 + (i % 7) as f32 * 0.05).collect();
        let snap = build_valid_snapshot(meta, ids, rw, Some(6));

        let mut ovf_idx = vec![0i32; 2 * 2 * 64];
        ovf_idx[(0 * 2 + 1) * 2 + 1] = 5;
        ovf_idx[(2 * 2 + 0) * 2 + 1] = 3;

        let census = validate_v2_route_snapshot(&snap, Some(&ovf_idx)).expect("3-pass valid");
        assert_eq!(census.hist_groups, Some(6));
        assert_eq!(census.distinct_experts_useful, 4);
        assert_eq!(census.occupied_slots_actual, 12);
        assert_eq!(census.occupied_slots_h32_useful, 12);
        assert_eq!(census.occupied_slots_h64_useful, 8);
        assert!(census.same_wave_dup_pairs >= 4);
        let ch = census.correction_hits.unwrap();
        assert_eq!(ch.hits_by_group, vec![80, 80]);
        assert_eq!(ch.entries_by_group, vec![240, 400]);
        assert_eq!(ch.total_entry_evals, 640);
        assert_eq!(ch.top_experts[0].expert_id, 0);
        assert_eq!(ch.top_experts[0].total_entry_evals, 400);
    }

    #[test]
    fn rejects_bad_data_cases_and_every_slot_meta_word() {
        let meta = make_meta(16, 16, 16, RouteDispatchMode::Compact);
        let ids: Vec<i32> = (0..16)
            .flat_map(|r| [r % 64, (r + 1) % 64, (r + 2) % 64, (r + 3) % 64])
            .collect();
        let rw: Vec<f32> = (0..ids.len()).map(|i| 0.1 + i as f32 * 0.001).collect();
        let good = build_valid_snapshot(meta, ids, rw, Some(4));

        // Unknown schema version
        let mut bad = good.clone();
        bad.meta.schema_version = 99;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("schema_version"));

        // Duplicate winner inside one row
        let mut bad = good.clone();
        bad.ids[1] = bad.ids[0];
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("duplicate winner"));

        // Out-of-bounds expert ID
        let mut bad = good.clone();
        bad.ids[2] = 64;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("out of range"));

        // Bad histogram sum & negative value
        let mut bad = good.clone();
        bad.hist.as_mut().unwrap()[0] += 1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("hist sum"));
        let mut bad = good.clone();
        bad.hist.as_mut().unwrap()[0] = -1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("negative"));

        // Broken row_map inverse
        let mut bad = good.clone();
        let first_rg = bad.slot_map[2] as usize;
        bad.row_map[first_rg] = 15;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("row_map"));

        // Non-empty payload on empty slot
        let mut bad = good.clone();
        let last = (bad.meta.n_slots as usize - 1) * 4;
        assert_eq!(bad.slot_meta[last], -1);
        bad.slot_meta[last + 1] = 1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("empty slot_meta"));

        // Corrupt slot_meta word 1 (w1_tile_base)
        let mut bad = good.clone();
        bad.slot_meta[1] += 1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("w1_tile_base"));

        // Corrupt slot_meta word 2 (l_live4/tiles_w1/uhi)
        let mut bad = good.clone();
        bad.slot_meta[2] ^= 1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("word 2"));

        // Corrupt slot_meta word 3 high bits (p_base_w2)
        let mut bad = good.clone();
        bad.slot_meta[3] ^= 1 << 7;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("p_base_w2"));

        // Corrupted sorted weight & compact route word
        let mut bad = good.clone();
        bad.rw_sorted.as_mut().unwrap()[0] += 1.0;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("rw_sorted"));
        let mut bad = good.clone();
        bad.route_words.as_mut().unwrap()[0] ^= 1;
        assert!(validate_v2_route_snapshot(&bad, None).unwrap_err().contains("route_words"));

        // Every metadata identity field is covered by plan_digest
        let good_json = dump_snapshot_to_json(&good).unwrap();
        for (old, new) in [
            ("\"valid_rows\":16", "\"valid_rows\":15"),
            ("\"input_source\":\"unit_test\"", "\"input_source\":\"other\""),
            ("\"experiment\":\"t7\"", "\"experiment\":\"t8\""),
            ("\"build\":\"host\"", "\"build\":\"other\""),
            ("\"ref_rows_available\":16", "\"ref_rows_available\":8"),
        ] {
            let tampered = good_json.replacen(old, new, 1);
            assert!(
                parse_and_validate_dump_json(&tampered)
                    .unwrap_err()
                    .contains("plan_digest mismatch"),
                "tampering {old} must fail digest check"
            );
        }
        let alt_hash = sha256_bytes_hex(b"other");
        for field in ["checkpoint_digest", "input_bi_sha256", "input_mx_sha256", "output_sha256"] {
            let old = match field {
                "checkpoint_digest" => &good.meta.checkpoint_digest,
                "input_bi_sha256" => &good.meta.input_bi_sha256,
                "input_mx_sha256" => &good.meta.input_mx_sha256,
                _ => &good.meta.output_sha256,
            };
            let tampered = good_json.replacen(
                &format!("\"{field}\":\"{old}\""),
                &format!("\"{field}\":\"{alt_hash}\""),
                1,
            );
            assert!(
                parse_and_validate_dump_json(&tampered)
                    .unwrap_err()
                    .contains("plan_digest mismatch"),
                "tampering {field} must fail digest check"
            );
        }
        let bad_ver = good_json.replacen("\"schema_version\":1", "\"schema_version\":2", 1);
        assert!(parse_and_validate_dump_json(&bad_ver).unwrap_err().contains("schema_version"));
    }

    #[test]
    fn cli_spec_parser_positive_and_negative() {
        let ok = parse_route_census_cli_spec(
            "flash=/m/flash,ref=/m/ref,blocks=11;12;13,rows=1;4;1024;4096,slot_h=64,dispatch=compact,mode=full,out=/o,experiment=e21",
        )
        .expect("valid cli spec");
        assert_eq!(ok.blocks, vec![11, 12, 13]);
        assert_eq!(ok.rows, vec![1, 4, 1024, 4096]);
        assert_eq!(ok.slot_h, 64);
        assert_eq!(ok.dispatch, RouteDispatchMode::Compact);
        assert_eq!(ok.mode, RouteCaptureMode::Full);
        assert_eq!(ok.experiment, "e21");

        // Default mode adapts to presence of out=
        assert_eq!(parse_route_census_cli_spec("blocks=13,rows=1024").unwrap().mode, RouteCaptureMode::Counts);
        assert_eq!(parse_route_census_cli_spec("blocks=13,rows=1024,out=/o").unwrap().mode, RouteCaptureMode::Full);

        assert_eq!(
            parse_route_census_cli_spec("blocks=13,rows=1024,out=/o,replay=/o/r.json").unwrap().mode,
            RouteCaptureMode::Counts
        );
        assert!(parse_route_census_cli_spec("mode=full,blocks=13,rows=1024").unwrap_err().contains("requires out="));
        assert!(parse_route_census_cli_spec("bogus=1").unwrap_err().contains("unknown"));
        assert!(parse_route_census_cli_spec("slot_h=128").unwrap_err().contains("unsupported slot_h"));
        assert!(parse_route_census_cli_spec("slot_h=32,rows=8192").unwrap_err().contains("exceeds limit"));
        assert!(parse_route_census_cli_spec("dispatch=auto").unwrap_err().contains("invalid dispatch"));
        assert!(parse_route_census_cli_spec("slot_h=32,slot_h=64").unwrap_err().contains("duplicate key"));
        assert!(parse_route_census_cli_spec("replay=/tmp/r.json,blocks=11;13,rows=1024").unwrap_err().contains("exactly one block"));
        assert!(parse_route_census_cli_spec("replay=/tmp/r.json,blocks=13,rows=1;4").unwrap_err().contains("exactly one row"));
        assert!(parse_route_census_cli_spec("replay=/tmp/r.json,blocks=13").unwrap_err().contains("exactly one row"));
        assert!(parse_route_census_cli_spec("inputs=/tmp/a.bin,blocks=13,rows=1024").unwrap_err().contains("requires replay="));
        assert!(parse_route_census_cli_spec("inputs=/tmp/a.bin,ref=/tmp/ref,replay=/tmp/r.json,blocks=13,rows=1024").unwrap_err().contains("mutually exclusive"));
        let with_inputs = parse_route_census_cli_spec(
            "replay=/tmp/r.json,inputs=/tmp/a.bin,blocks=13,rows=1024,slot_h=64,dispatch=compact",
        )
        .expect("valid replay+inputs spec");
        assert_eq!(with_inputs.inputs_path, Some(PathBuf::from("/tmp/a.bin")));
        assert_eq!(with_inputs.ref_dir, None);
        assert_eq!(with_inputs.max_bytes, DEFAULT_SERVED_ACT_MAX_BYTES);
        let input = "inputs=/tmp/a.bin,replay=/tmp/r.json,blocks=13,rows=8192,slot_h=64";
        let raised = parse_route_census_cli_spec(&format!("{input},max_bytes=1073741824")).unwrap();
        assert_eq!(raised.max_bytes, 1 << 30);
        assert!(parse_route_census_cli_spec(&format!("{input},max_bytes=1")).is_err());
        assert!(parse_route_census_cli_spec("blocks=13,rows=1024,max_bytes=1048576").is_err());
        assert_eq!(with_inputs.mode, RouteCaptureMode::Counts);
    }

    #[test]
    fn served_route_capture_spec_parser_positive_and_negative() {
        let ok = parse_served_route_capture_spec(
            "rank=1,block=13,tile=2,pos=4096,rows=1024,mode=full,inputs=1,out=/tmp/rc,max_bytes=1048576,experiment=s1",
        )
        .expect("valid served capture spec");
        assert_eq!(ok.rank, 1);
        assert_eq!(ok.block_idx, 13);
        assert_eq!(ok.tile_occurrence, 2);
        assert_eq!(ok.pos, Some(4096));
        assert_eq!(ok.rows, Some(1024));
        assert_eq!(ok.mode, RouteCaptureMode::Full);
        assert!(ok.save_inputs);
        assert_eq!(ok.out_dir, PathBuf::from("/tmp/rc"));
        assert_eq!(ok.max_bytes, 1_048_576);
        assert_eq!(ok.experiment, "s1");

        let counts = parse_served_route_capture_spec("rank=0,block=11,mode=counts,out=/tmp/rc")
            .expect("counts default inputs=0");
        assert!(!counts.save_inputs);
        assert_eq!(counts.tile_occurrence, 0);

        let default = parse_served_route_capture_spec("rank=0,block=11,out=/tmp/rc").unwrap();
        assert_eq!(default.mode, RouteCaptureMode::Counts);
        assert!(!default.save_inputs);
        let maps = parse_served_route_capture_spec("rank=0,block=11,mode=full,out=/tmp/rc").unwrap();
        assert!(!maps.save_inputs);

        assert!(parse_served_route_capture_spec("").is_err());
        assert!(parse_served_route_capture_spec("block=13,out=/tmp/rc").unwrap_err().contains("rank="));
        assert!(parse_served_route_capture_spec("rank=0,out=/tmp/rc").unwrap_err().contains("block="));
        assert!(parse_served_route_capture_spec("rank=0,block=13").unwrap_err().contains("out="));
        assert!(parse_served_route_capture_spec("rank=0,block=13,mode=counts,inputs=1,out=/tmp/rc").unwrap_err().contains("mode=full"));
        assert!(parse_served_route_capture_spec("rank=0,block=13,rank=1,out=/tmp/rc").unwrap_err().contains("duplicate key"));
        assert!(parse_served_route_capture_spec("rank=0,block=13,rows=0,out=/tmp/rc").unwrap_err().contains("rows must be > 0"));
        assert!(parse_served_route_capture_spec("rank=0,block=13,max_bytes=16,out=/tmp/rc").unwrap_err().contains("max_bytes"));
        assert!(parse_served_route_capture_spec("rank=0,block=13,foo=1,out=/tmp/rc").unwrap_err().contains("unknown"));
    }

    #[test]
    fn served_act_bundle_round_trip_and_rejections() {
        let mut meta = make_meta(16, 12, 16, RouteDispatchMode::Compact);
        meta.input_source = INPUT_SOURCE_SERVED_PREFILL_PM.into();
        meta.ref_rows_available = 12;
        let dim = 8u32;
        let s = 2u32;
        let n = (meta.rows * dim * s * 2) as usize;
        let bi: Vec<u8> = (0..n).map(|i| (i * 3) as u8).collect();
        let pm: Vec<u8> = (0..n).map(|i| (i * 5 + 1) as u8).collect();
        let out: Vec<u8> = (0..n).map(|i| (i * 7 + 2) as u8).collect();
        meta.input_bi_sha256 = sha256_bytes_hex(&bi);
        meta.input_mx_sha256 = sha256_bytes_hex(&pm);
        meta.output_sha256 = sha256_bytes_hex(&out);
        let ids: Vec<i32> = (0..16)
            .flat_map(|r| [r % 64, (r + 1) % 64, (r + 2) % 64, (r + 3) % 64])
            .collect();
        let rw: Vec<f32> = (0..ids.len()).map(|i| 0.2 + i as f32 * 0.002).collect();
        let snap = build_valid_snapshot(meta, ids, rw, None);
        let census = validate_v2_route_snapshot(&snap, None).unwrap();

        let encoded = encode_served_act_bundle(
            snap.meta.rows,
            snap.meta.valid_rows,
            dim,
            s,
            snap.meta.block_idx,
            1,
            4096,
            &census.plan_digest,
            &snap.meta.checkpoint_digest,
            &bi,
            &pm,
            Some(&out),
            DEFAULT_SERVED_ACT_MAX_BYTES,
        )
        .expect("encode bundle");
        let decoded = decode_and_verify_served_act_bundle(&encoded).expect("decode bundle");
        assert_eq!(decoded.header.rows, 16);
        assert_eq!(decoded.header.valid_rows, 12);
        assert_eq!(decoded.header.rank, 1);
        assert_eq!(decoded.header.pos, 4096);
        assert_eq!(decoded.bi, bi);
        assert_eq!(decoded.pm, pm);
        assert_eq!(decoded.out.as_deref(), Some(out.as_slice()));
        verify_bundle_against_dump(&decoded, &snap, &census).expect("bundle matches dump");

        // Size cap enforcement
        assert!(encode_served_act_bundle(
            16, 12, dim, s, 13, 1, 0, &census.plan_digest, &snap.meta.checkpoint_digest,
            &bi, &pm, Some(&out), SERVED_ACT_HEADER_BYTES as u64,
        ).unwrap_err().contains("max_bytes"));

        // Corrupt magic
        let mut bad = encoded.clone();
        bad[0] ^= 1;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("magic"));

        // Corrupt version
        let mut bad = encoded.clone();
        bad[8] = 9;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("version"));

        // Unknown flag
        let mut bad = encoded.clone();
        bad[44] |= 0x2;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("flags"));

        // Non-zero reserved
        let mut bad = encoded.clone();
        bad[48] = 1;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("reserved"));

        // Truncated & trailing bytes
        assert!(decode_and_verify_served_act_bundle(&encoded[..encoded.len() - 1]).unwrap_err().contains("length"));
        let mut bad = encoded.clone();
        bad.push(0);
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("length"));

        // Flipped payload byte in bi, pm, and out
        let mut bad = encoded.clone();
        bad[SERVED_ACT_HEADER_BYTES] ^= 1;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("bi_sha256"));
        let mut bad = encoded.clone();
        bad[SERVED_ACT_HEADER_BYTES + n] ^= 1;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("pm_sha256"));
        let mut bad = encoded.clone();
        bad[SERVED_ACT_HEADER_BYTES + 2 * n] ^= 1;
        assert!(decode_and_verify_served_act_bundle(&bad).unwrap_err().contains("out_sha256"));

        // Dump cross-check rejects counts-only input_source, wrong valid_rows, wrong plan_digest
        let mut counts_snap = snap.clone();
        counts_snap.meta.input_source = INPUT_SOURCE_SERVED_PREFILL_COUNTS_ONLY.into();
        let counts_census = validate_v2_route_snapshot(&counts_snap, None).unwrap();
        assert!(verify_bundle_against_dump(&decoded, &counts_snap, &counts_census).unwrap_err().contains("input_source"));

        let mut bad_valid = snap.clone();
        bad_valid.meta.valid_rows = 16;
        let bad_valid_census = validate_v2_route_snapshot(&bad_valid, None).unwrap();
        assert!(verify_bundle_against_dump(&decoded, &bad_valid, &bad_valid_census).unwrap_err().contains("valid"));

        let mut bad_plan = census.clone();
        bad_plan.plan_digest = sha256_bytes_hex(b"wrong-plan");
        assert!(verify_bundle_against_dump(&decoded, &snap, &bad_plan).unwrap_err().contains("plan_digest"));
    }

    #[test]
    fn block_checkpoint_digest_changes_on_metadata_or_ovf_change() {
        let idx = sha256_bytes_hex(b"idx");
        let em = vec![1i32, 2, 3, 4];
        let ovf = vec![0i32, 0, 0, 1];
        let a = block_checkpoint_digest_fields(&idx, 13, 512, 10, 5, 5, 8, 8, 1, true, 100, 20, &em, &ovf);
        let b = block_checkpoint_digest_fields(&idx, 13, 512, 10, 5, 5, 8, 8, 1, true, 100, 20, &em, &ovf);
        let c = block_checkpoint_digest_fields(&idx, 13, 512, 10, 5, 5, 8, 8, 1, true, 100, 20, &em, &[0, 0, 0, 2]);
        let d = block_checkpoint_digest_fields(&idx, 14, 512, 10, 5, 5, 8, 8, 1, true, 100, 20, &em, &ovf);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }
}

//! K/V cache element type and the FP8 scale table of the trunk's attention: the Rust shell of
//! `verified/kv_cache.bend`.
//!
//! The FP8 attention kernels (`attn_prep` / `attn_softmax_chunk` / `attn_softmax_fresh` /
//! `kv_commit`, `-DKV8` builds) store q, K, V and the softmax's P as Gaudi 2 `fp8_143` (E4M3, IEEE
//! style: largest finite value 240, exponent 15 is Inf / NaN) and run the QK / PV GEMMs on FP8
//! operands with FP32 accumulation. Every tensor is scaled into the format by a power of two
//! before its conversion, so a multiplier changes no value but the ones it pushes past 240
//! (clipped) or below 2^-9 (lost). One table per layer, `L<l>_kv8` f32 {32}, carries them:
//!
//! | index | value |
//! |---|---|
//! | `g` (0..4) | q multiplier of kv group `g`, the attention scale 1/sqrt(head_dim) folded in |
//! | `4 + g` | K multiplier |
//! | `8 + g` | V multiplier |
//! | `12 + g` | P multiplier |
//! | 16 | score scale: 1 / (q x K multiplier), the softmax's unit of a raw QK sum |
//! | 17 | stats scale: P x V multiplier, which the combine's division by the sums cancels |
//!
//! Where the multipliers come from:
//! - **q and K**: from a bound the RMSNorm in front of them guarantees. A normed row has
//!   `sum(x_c^2) = head_dim` (the epsilon only lowers it), so `|x_c| <= sqrt(head_dim)`, also for
//!   the pairs RoPE rotates; times the norm weight, `|k_c| <= sqrt(head_dim) * max|kn_w|` and
//!   `|q_c / sqrt(head_dim)| <= max|qn_w|`. Neither can saturate, whatever the input (text or
//!   image), and the values a bound-derived multiplier leaves below the FP8 floor are thousands
//!   of times smaller than a typical element.
//! - **V**: no such bound exists (no norm after the projection), so V is calibrated: the largest
//!   |V| per layer and kv head over a set of prompts (`gaudium --kv-calibrate`), with one bit of
//!   margin. A layer takes one V multiplier, the smallest of its heads': the kernels' statistics
//!   carry one P x V scale per layer, and keeping P's multiplier the same for every group keeps P
//!   (the tensor with the widest range, all of it in [0, 1]) as far from the FP8 floor as it gets.
//! - **P**: its largest value is exactly 1 (the row maximum's exponential), so it takes the largest
//!   power of two the format holds at 1.0 without a margin.
//!
//! The multipliers are powers of two, so their products are exact in f32 and the two scales cancel
//! them exactly. The exponent rules (no clipping, the cap, the layer's V multiplier) are the
//! verified functions; this module only reads and writes their inputs and outputs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub use crate::verified::{Kv8Refusal, KvDecode, KvDtype, KvScaleMode};
use crate::verified::{
    kv8_fit, kv8_load_check, kv8_min4, kv8_shape_ok, kv8_table_heads_ok, kv_elem_bytes,
    kv_engine_setting_taken, kv_is_fp8, kv_is_k8v4, kv_k8v4_load_check, kv_k8v4_pack_ok,
    kv_k_row_bytes, kv_row_bytes, kv_scale_mode_select, kv_setting_taken, kv_uniform_row_layout,
    kv_uses_fp8_qk, kv_v_code_row_bytes, kv_v_scale_row_bytes, kv_vperm_rows,
};
const _: () = assert!(KV8_ROW == 256, "the attention scale below assumes 256-channel rows");

/// The kernels' FP8 vector: one 256-channel cache row.
pub const KV8_ROW: u64 = 256;
/// Kv groups the table holds per kind.
pub const KV8_SLOTS: u64 = 4;
/// Entries of one layer's table (`L<l>_kv8` f32 {32}; the kernels read 0..18).
pub const KV8_TABLE_LEN: u64 = 32;
/// Channels per INT4-V quantization scale group in `k8v4` (one 64-lane f32 TPC register).
pub const K8V4_GROUP_SIZE: u64 = 64;
/// Bytes per INT4-V group scale in `k8v4` (`bf16`).
pub const K8V4_SCALE_BYTES: u64 = 2;
/// File name of a model's K/V scale table in its `<model_dir>-gaudium-pc` directory.
pub const KV_TABLE_FILE: &str = "kv_scales.txt";

/// f32 exponent bias: a field e stands for 2^(e - 127).
const F32_BIAS: u64 = 127;
/// Exponent field of the Gaudi 2 `fp8_143` maximum (240 = 1.875 * 2^7) at the format's default
/// exponent bias, which the FP8 attention kernels' conversions use. A parameter of the verified
/// rules, not part of them: a kernel built for another bias passes its own maximum.
const FP8_143_MAX_FIELD: u64 = 134;
/// The fit rule's `top`: the format's largest exponent field plus the bias.
const FP8_TOP: u64 = FP8_143_MAX_FIELD + F32_BIAS;
/// Margin bits of a bound (q, K: covers the kernel's f32 rounding of the norm).
const MARGIN_BOUND: u64 = 1;
/// Margin bits of a calibrated maximum (V: a later input may exceed what calibration saw).
const MARGIN_CALIBRATED: u64 = 1;
/// P's maximum is exactly 1.0: no margin. Valid only for a maximum that is an exact power of two
/// (zero mantissa: scaled, it lands exactly on 2^(f - 127), which the format holds).
const MARGIN_EXACT: u64 = 0;
/// No multiplier above 2^24 (a head calibrated as all zero is not blown up past that).
const CAP_FIELD: u64 = F32_BIAS + 24;

/// Parses a `--kv-cache` value.
pub fn parse_kv_dtype(s: &str) -> Option<KvDtype> {
    match s.trim().to_ascii_lowercase().as_str() {
        "bf16" => Some(KvDtype::KvBf16),
        "fp8" => Some(KvDtype::KvFp8),
        "k8v4" => Some(KvDtype::KvK8v4),
        _ => None,
    }
}

/// Whether Direct Qwen3 keeps FP8 values beside BF16 keys with FP8 weights where `--kv-cache` is not
/// given.
const FP8_VALUES_UNASKED: bool = true;

/// [`FP8_VALUES_UNASKED`] of a load, `embeds`: one that serves embeddings. Such a load keeps BF16
/// values: its vectors stay closer to those of BF16 weights, and most texts are short. `experts`: one of
/// a model that routes experts. It keeps them too: over FP8 values its programs leave the fast one-row
/// step of a short chat no room.
pub const fn fp8_values_unasked(embeds: bool, experts: bool) -> bool {
    FP8_VALUES_UNASKED && !embeds && !experts
}

/// Parses a `--kv-cache` value of a load that may keep its values in another format than its keys: the
/// format, and whether BF16 keys go with FP8 values (`bf16-fp8`) or with BF16 ones (`bf16`).
pub fn parse_kv_cache(s: &str) -> Option<(KvDtype, Option<bool>)> {
    if s.trim().eq_ignore_ascii_case("bf16-fp8") {
        return Some((KvDtype::KvBf16, Some(true)));
    }
    let d = parse_kv_dtype(s)?;
    Some((d, (d == KvDtype::KvBf16).then_some(false)))
}

/// Refuses `--kv-cache bf16-fp8` on an engine without that pair of formats.
pub fn check_values(fp8_values: Option<bool>, engine: &str) -> Result<(), String> {
    match fp8_values {
        Some(true) => Err(format!("--kv-cache bf16-fp8 is for Qwen3, Qwen3.6, Qwen3.8, Qwen4 and Muse Glimmer models on the Direct engine, not for {engine}")),
        _ => Ok(()),
    }
}

/// The K/V format of a load as its worker is told it. `fp8_values`: what the values of a BF16 cache are,
/// or what was asked of them ([`parse_kv_cache`]).
// TODO(rusty-bends-overhaul): `of_word(word(d, asked)) == (d, asked)` for every load a worker takes.
pub(crate) fn word(d: KvDtype, fp8_values: Option<bool>) -> u8 {
    match (d, fp8_values) {
        (KvDtype::KvFp8, _) => 1,
        (_, Some(false)) => 2,
        (_, Some(true)) => 3,
        _ => 0,
    }
}

/// Reads [`word`].
pub(crate) fn of_word(w: u64) -> Option<(KvDtype, Option<bool>)> {
    match w {
        0 => Some((KvDtype::KvBf16, None)),
        1 => Some((KvDtype::KvFp8, None)),
        2 => Some((KvDtype::KvBf16, Some(false))),
        3 => Some((KvDtype::KvBf16, Some(true))),
        _ => None,
    }
}

/// The `--kv-cache` spelling of a dtype.
pub fn kv_dtype_name(d: KvDtype) -> &'static str {
    if kv_is_fp8(d) {
        "fp8"
    } else if kv_is_k8v4(d) {
        "k8v4"
    } else {
        "bf16"
    }
}

/// Whether `d` uses FP8 Q/K GEMMs and per-layer Q/K scale tables (`fp8` or `k8v4`).
pub fn uses_fp8_qk(d: KvDtype) -> bool {
    kv_uses_fp8_qk(d)
}

/// Bytes of one cache element (K element; symmetric V element for `bf16`/`fp8`).
pub fn elem_bytes(d: KvDtype) -> u64 {
    kv_elem_bytes(d)
}

/// Bytes of one position of one layer's K (or symmetric V) cache.
pub fn row_bytes(heads: u64, head_dim: u64, d: KvDtype) -> u64 {
    kv_row_bytes(heads, head_dim, d)
}

/// Bytes of one position of one layer's K cache (`kv_k_row_bytes`).
pub fn k_row_bytes(heads: u64, head_dim: u64, d: KvDtype) -> u64 {
    kv_k_row_bytes(heads, head_dim, d)
}

/// Bytes of one position of one layer's V code cache (`kv_v_code_row_bytes`).
pub fn v_code_row_bytes(heads: u64, head_dim: u64, d: KvDtype) -> u64 {
    kv_v_code_row_bytes(heads, head_dim, d)
}

/// Bytes of one position of one layer's V scale cache (`kv_v_scale_row_bytes`).
pub fn v_scale_row_bytes(heads: u64, head_dim: u64, d: KvDtype) -> u64 {
    kv_v_scale_row_bytes(heads, head_dim, K8V4_GROUP_SIZE, K8V4_SCALE_BYTES, d)
}

/// Whether every K/V cache buffer of dtype `d` shares a single uniform row width
/// (`kv_uniform_row_layout`), required by single-width layouts such as prefix parking.
pub fn has_uniform_row_layout(d: KvDtype) -> bool {
    kv_uniform_row_layout(d)
}

/// Selects whether `--kv-cache fp8` (or explicit-file refusal on `k8v4`) uses a calibration file
/// or computes analytical bounds.
pub fn select_scale_mode(
    explicit_file: bool,
    force_auto: bool,
    default_exists: bool,
) -> KvScaleMode {
    kv_scale_mode_select(explicit_file, force_auto, default_exists)
}

/// Checks `k8v4` packing and chunk alignment (`kv_k8v4_pack_ok`).
pub fn check_k8v4_pack(head_dim: u64, chunk_rows: u64) -> Result<(), String> {
    let vperm = kv_vperm_rows(KvDtype::KvK8v4);
    if kv_k8v4_pack_ok(head_dim, K8V4_GROUP_SIZE, chunk_rows, vperm) {
        Ok(())
    } else {
        Err(format!(
            "k8v4 requires even head_dim divisible by {K8V4_GROUP_SIZE} and chunk size divisible by {vperm} (got head_dim={head_dim}, chunk={chunk_rows})"
        ))
    }
}

/// Load check for `--kv-cache k8v4` (`kv_k8v4_load_check`).
pub fn check_k8v4_load(l: &Kv8Load, chunk_rows: u64) -> Result<(), String> {
    let vperm = kv_vperm_rows(KvDtype::KvK8v4);
    match kv_k8v4_load_check(
        l.kv_calibrate,
        l.act_calibrate,
        l.moe,
        l.n_linear,
        l.head_dim,
        l.n_kv_heads,
        KV8_ROW,
        KV8_SLOTS,
        K8V4_GROUP_SIZE,
        chunk_rows,
        vperm,
        l.form,
    ) {
        Kv8Refusal::KrNone => Ok(()),
        Kv8Refusal::KrCalibration => {
            Err("a calibration load measures the BF16 graphs (leave --kv-cache at bf16)".into())
        }
        Kv8Refusal::KrFamily => Err(format!(
            "k8v4 K/V is supported on dense hybrid Qwen3.5 / 3.8 models only (this model: {}{})",
            l.family,
            if l.moe { ", mixture of experts" } else { "" }
        )),
        Kv8Refusal::KrShape => Err(format!(
            "k8v4 needs {KV8_ROW}-channel heads (divisible by {K8V4_GROUP_SIZE}), 1..={KV8_SLOTS} kv heads, and chunk multiple of {vperm} (got head_dim={}, n_kv_heads={}, chunk={chunk_rows})",
            l.head_dim, l.n_kv_heads
        )),
        Kv8Refusal::KrDecode => Err(format!(
            "k8v4 K/V has not been validated with {}: run it with --kv-cache bf16, or with K=0 / chain drafter",
            l.form_name
        )),
    }
}

/// An engine whose graphs lack FP8 or `k8v4` attention kernels refuses the unsupported K/V
/// setting (`kv_engine_setting_taken`) instead of running BF16 caches under it.
pub fn check_engine_setting_taken(
    fp8_attention: bool,
    k8v4_attention: bool,
    d: KvDtype,
    engine: &str,
) -> Result<(), String> {
    if kv_engine_setting_taken(fp8_attention, k8v4_attention, d) {
        Ok(())
    } else if !fp8_attention {
        Err(format!(
            "--kv-cache {}: the {engine} engine has no FP8 K/V (dense Qwen3.5 / 3.8 hybrids only)",
            kv_dtype_name(d)
        ))
    } else {
        Err(format!(
            "--kv-cache {} is not supported on {engine} (use bf16 or fp8)",
            kv_dtype_name(d)
        ))
    }
}

/// An engine whose graphs have no FP8 attention (`fp8_attention == false`) refuses an FP8 K/V
/// setting (`kv_setting_taken`) instead of running BF16 caches under it.
pub fn check_setting_taken(fp8_attention: bool, d: KvDtype, engine: &str) -> Result<(), String> {
    if kv_setting_taken(fp8_attention, d) {
        Ok(())
    } else {
        Err(format!(
            "--kv-cache {}: the {engine} engine has no FP8 K/V (dense Qwen3.5 / 3.8 hybrids only)",
            kv_dtype_name(d)
        ))
    }
}

fn shape_refusal(head_dim: u64, n_kv_heads: u64) -> String {
    format!(
        "FP8 K/V needs {KV8_ROW}-channel heads and 1..={KV8_SLOTS} kv heads (this model: {head_dim}-channel heads, {n_kv_heads} kv heads)"
    )
}

/// The FP8 attention kernels take this head shape.
pub fn check_fp8_shape(head_dim: u64, n_kv_heads: u64) -> Result<(), String> {
    if kv8_shape_ok(head_dim, n_kv_heads, KV8_ROW, KV8_SLOTS) {
        Ok(())
    } else {
        Err(shape_refusal(head_dim, n_kv_heads))
    }
}

/// What decides whether a load configured for FP8 K/V takes it (`kv8_load_check`).
#[derive(Debug, Clone, Copy)]
pub struct Kv8Load<'a> {
    /// A K/V calibration load (`--kv-calibrate`).
    pub kv_calibrate: bool,
    /// An activation-scale calibration load (`--fp8-calibrate`).
    pub act_calibrate: bool,
    pub moe: bool,
    /// DeltaNet (linear-attention) layers of the model.
    pub n_linear: u64,
    pub head_dim: u64,
    pub n_kv_heads: u64,
    /// The decode form the load serves, and what it is (for the message).
    pub form: KvDecode,
    pub form_name: &'a str,
    /// The model's family (for the message).
    pub family: &'a str,
}

/// The load takes FP8 K/V (`kv8_load_check`) exactly when the check returns `KrNone`: the laws
/// `kv8_accepted_*` state what that result rules out. The error says what refused it.
pub fn check_fp8_load(l: &Kv8Load) -> Result<(), String> {
    match kv8_load_check(
        l.kv_calibrate,
        l.act_calibrate,
        l.moe,
        l.n_linear,
        l.head_dim,
        l.n_kv_heads,
        KV8_ROW,
        KV8_SLOTS,
        l.form,
    ) {
        Kv8Refusal::KrNone => Ok(()),
        Kv8Refusal::KrCalibration => {
            Err("a calibration load measures the BF16 graphs (leave --kv-cache at bf16)".into())
        }
        Kv8Refusal::KrFamily => Err(format!(
            "FP8 K/V has run on the dense hybrid Qwen3.5 / 3.8 models only (this model: {}{})",
            l.family,
            if l.moe { ", mixture of experts" } else { "" }
        )),
        Kv8Refusal::KrShape => Err(shape_refusal(l.head_dim, l.n_kv_heads)),
        Kv8Refusal::KrDecode => Err(format!(
            "FP8 K/V has not been validated with {}: its tokens are not yet known to match FP8-K/V K=0 (run it with --kv-cache bf16, or without the drafter)",
            l.form_name
        )),
    }
}

/// The calibration's V maxima of a layer cover the model's kv heads (`kv8_table_heads_ok`).
pub fn check_table_heads(listed: usize, n_kv_heads: u64) -> Result<(), String> {
    if kv8_table_heads_ok(listed as u64, n_kv_heads) {
        Ok(())
    } else {
        Err(format!(
            "it lists {listed} kv heads, the model has {n_kv_heads}"
        ))
    }
}

/// Default location of a model's K/V scale table.
pub fn default_table_path(model_dir: &Path) -> PathBuf {
    let name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    model_dir
        .with_file_name(format!("{name}-gaudium-pc"))
        .join(KV_TABLE_FILE)
}

// ============================================================================
// The calibration file
// ============================================================================

/// Largest |K| and |V| per kv head of one layer, as calibration saw them in the BF16 caches.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerAmax {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// A model's K/V calibration: per full-attention layer and kv head, the largest magnitudes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvCalibration {
    pub layers: BTreeMap<usize, LayerAmax>,
    /// Free-text header lines (what was measured, on what).
    pub notes: Vec<String>,
}

impl KvCalibration {
    /// Notes how the texts of the calibration were framed.
    pub fn note_texts(&mut self, framing: &str) {
        self.notes.push(crate::fp8::texts_line(framing).trim_start_matches("# ").to_string());
    }

    /// Folds one more measurement of layer `l` in (per-head maxima).
    pub fn observe(&mut self, l: usize, k: &[f32], v: &[f32]) {
        let e = self.layers.entry(l).or_insert_with(|| LayerAmax {
            k: vec![0.0; k.len()],
            v: vec![0.0; v.len()],
        });
        for (a, &b) in e.k.iter_mut().zip(k) {
            *a = a.max(b);
        }
        for (a, &b) in e.v.iter_mut().zip(v) {
            *a = a.max(b);
        }
    }

    /// The file's text.
    pub fn to_text(&self) -> String {
        let mut s = String::from(
            "# Gaudium K/V calibration: per full-attention layer and kv head, the largest |K| and |V|\n# of the trunk's BF16 caches over the calibration prompts (gaudium --kv-calibrate).\n",
        );
        for n in &self.notes {
            s.push_str("# ");
            s.push_str(n);
            s.push('\n');
        }
        for (l, a) in &self.layers {
            s.push_str(&format!("layer {l} k"));
            for x in &a.k {
                s.push_str(&format!(" {x:e}"));
            }
            s.push_str(" v");
            for x in &a.v {
                s.push_str(&format!(" {x:e}"));
            }
            s.push('\n');
        }
        s
    }

    /// Parses a file's text.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for (no, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(n) = line.strip_prefix('#') {
                out.notes.push(n.trim().to_string());
                continue;
            }
            let bad = |why: &str| format!("line {}: {why}: '{line}'", no + 1);
            let mut it = line.split_whitespace();
            if it.next() != Some("layer") {
                return Err(bad("expected 'layer <l> k <amax..> v <amax..>'"));
            }
            let l: usize = it
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| bad("bad layer index"))?;
            if it.next() != Some("k") {
                return Err(bad("expected 'k'"));
            }
            let (mut k, mut v) = (Vec::new(), Vec::new());
            let mut in_v = false;
            for tok in it {
                if tok == "v" && !in_v {
                    in_v = true;
                    continue;
                }
                let x: f32 = tok.parse().map_err(|_| bad("bad number"))?;
                if !x.is_finite() || x < 0.0 {
                    return Err(bad("a maximum is negative or not finite"));
                }
                if in_v {
                    v.push(x);
                } else {
                    k.push(x);
                }
            }
            if !in_v || k.is_empty() || k.len() != v.len() {
                return Err(bad("expected as many V maxima as K maxima"));
            }
            if out.layers.insert(l, LayerAmax { k, v }).is_some() {
                return Err(bad("layer listed twice"));
            }
        }
        if out.layers.is_empty() {
            return Err("no layer in the table".into());
        }
        Ok(out)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read K/V scale table {}: {e}", path.display()))?;
        crate::fp8::note_unmarked_table(path, &text);
        Self::parse(&text).map_err(|e| format!("K/V scale table {}: {e}", path.display()))
    }

    pub fn store(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        std::fs::write(path, self.to_text()).map_err(|e| format!("write {}: {e}", path.display()))
    }

    /// A digest of what the multipliers are made from (the engine identity of the host tier).
    pub fn id(&self) -> String {
        let mut text = String::new();
        for (l, a) in &self.layers {
            text.push_str(&format!("{l}:{:?}:{:?};", a.k, a.v));
        }
        let d = crate::cache_ram::digest128(text.as_bytes());
        format!("{:016x}{:016x}", d[0], d[1])
    }
}

// ============================================================================
// One layer's table
// ============================================================================

/// Steps of a score in the softmax of the Direct engines: 512 to an octave.
pub const SCORE_UNIT: f32 = 512.0 * std::f32::consts::LOG2_E;
/// What reading two FP8 operands at exponent bias 3 multiplies the product of their codes with.
pub const ROWS_GAIN: f32 = 256.0;

/// The f32 exponent field of a positive finite maximum (0 for zero, which the cap then bounds).
fn field_of(x: f32) -> Result<u64, String> {
    if !x.is_finite() || x < 0.0 {
        return Err(format!("a maximum of {x} has no FP8 multiplier"));
    }
    Ok(u64::from((x.to_bits() >> 23) & 0xff))
}

/// 2^(e - 127) as an f32, which must be a normal number.
fn pow2_of(e: u64) -> Result<f32, String> {
    if !(1..=254).contains(&e) {
        return Err(format!("multiplier 2^{} is outside f32", e as i64 - 127));
    }
    Ok(f32::from_bits((e as u32) << 23))
}

/// Safe power-of-two FP8 multiplier (`<= 2^24`) fitting values bounded by `max_abs` into
/// `fp8_143` (exact `max_abs = 2^k` uses `MARGIN_EXACT`, general bounds use `MARGIN_BOUND`).
pub(crate) fn ik_kv8_fit_mul(max_abs: f32, exact: bool) -> Result<f32, String> {
    let margin = if exact { MARGIN_EXACT } else { MARGIN_BOUND };
    let e = kv8_fit(field_of(max_abs)?, FP8_TOP, margin, CAP_FIELD);
    pow2_of(e)
}

/// Multipliers of one layer (the table's distinct values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kv8Layer {
    /// q multiplier with the attention scale folded in.
    pub q: f32,
    pub k: f32,
    pub v: f32,
    pub p: f32,
    /// 1 / (q x K multiplier, without the attention scale).
    pub score: f32,
    /// P x V multiplier.
    pub stats: f32,
}

impl Kv8Layer {
    /// The multipliers of a layer whose norm weights reach `max_qn` / `max_kn` (absolute, as the
    /// kernels read them), whose heads' calibrated V maxima are `v_amax` (1..=4 heads) and whose
    /// heads have `head_dim` channels (a power of four: the attention scale is a power of two).
    pub fn new(max_qn: f32, max_kn: f32, v_amax: &[f32], head_dim: u64) -> Result<Self, String> {
        // the kernels' shape rule: one FP8 vector per row, 1 ..= slots groups (`kv8_shape_ok`)
        check_fp8_shape(head_dim, v_amax.len() as u64)?;
        // head_dim is the kernels' 256-channel row: the attention scale 1/16 is a power of two
        let root = (head_dim as f32).sqrt();
        // q / sqrt(head_dim) <= max|qn_w|, K <= sqrt(head_dim) * max|kn_w| (module docs)
        let eq = kv8_fit(field_of(max_qn)?, FP8_TOP, MARGIN_BOUND, CAP_FIELD);
        let ek = kv8_fit(field_of(max_kn * root)?, FP8_TOP, MARGIN_BOUND, CAP_FIELD);
        let mut ev = Vec::with_capacity(4);
        for &a in v_amax {
            ev.push(kv8_fit(field_of(a)?, FP8_TOP, MARGIN_CALIBRATED, CAP_FIELD));
        }
        while ev.len() < 4 {
            ev.push(ev[0]);
        }
        let ev = kv8_min4(ev[0], ev[1], ev[2], ev[3]);
        let ep = kv8_fit(field_of(1.0)?, FP8_TOP, MARGIN_EXACT, CAP_FIELD);
        Self::of([eq, ek, ev, ep], 1.0 / root)
    }

    /// The multipliers of a layer whose q, K and V rows all leave an RMSNorm of `head_dim` channels:
    /// the norms bound every value (module docs), so nothing is calibrated. `weights` are the
    /// largest magnitudes of the three norms' weights (1 for a norm without weights), `scale` is the
    /// attention scale (a power of two), and heads may be two FP8 vectors wide.
    // TODO(rusty-bends-overhaul): every |x| <= sqrt(head_dim) max|w| times its multiplier is at most
    // 240, the format's largest value, so no q, K or V of such a layer is clipped.
    pub fn normed(weights: [f32; 3], head_dim: u64, scale: f32) -> Result<Self, String> {
        if head_dim != KV8_ROW && head_dim != 2 * KV8_ROW {
            return Err(format!("FP8 K/V needs heads of {KV8_ROW} or {} channels, not {head_dim}", 2 * KV8_ROW));
        }
        let root = (head_dim as f32).sqrt();
        let fit = |x: f32, margin| Ok::<_, String>(kv8_fit(field_of(x)?, FP8_TOP, margin, CAP_FIELD));
        let [q, k, v] = weights;
        Self::of([fit(q * root * scale, MARGIN_BOUND)?, fit(k * root, MARGIN_BOUND)?, fit(v * root, MARGIN_BOUND)?, fit(1.0, MARGIN_EXACT)?], scale)
    }

    /// The same layer for the softmax that counts its scores in octaves (`attn_softmax8 -DTABLE`): q
    /// takes the factor `log2 e / 2`, which keeps it inside the format, so an octave stays a power of
    /// two of a score, and the statistics carry twice the multiplier of V.
    // TODO(rusty-bends-overhaul): the table's unit and statistic are powers of two, and no q grows.
    pub fn octaves(self) -> Self {
        Self { q: self.q * (std::f32::consts::LOG2_E / 2.0), score: 2.0 * self.score, stats: 2.0 * self.v, ..self }
    }

    /// The table of the exponent fields of q (with the attention scale in it), K, V and P.
    fn of([eq, ek, ev, ep]: [u64; 4], scale: f32) -> Result<Self, String> {
        let (mq, mk, mv, mp) = (pow2_of(eq)?, pow2_of(ek)?, pow2_of(ev)?, pow2_of(ep)?);
        let l = Self {
            q: mq * scale,
            k: mk,
            v: mv,
            p: mp,
            score: 1.0 / (mq * mk),
            stats: mp * mv,
        };
        for x in [l.q, l.score, l.stats] {
            if !x.is_normal() {
                return Err(format!("an FP8 K/V scale of {x} is not a normal f32"));
            }
        }
        Ok(l)
    }

    /// Calibration-free Q/K scale table: only q, K, and score scale are used (the V of `k8v4` has
    /// dynamic per-64-group BF16 scales and its P stays BF16, and the Direct engine stores V / 2).
    // TODO(rusty-bends-overhaul): one multiplier serves every head of a layer, so any number of
    // heads of a width with a kernel takes the table.
    pub fn new_qk_only(max_qn: f32, max_kn: f32, n_kv_heads: u64, head_dim: u64) -> Result<Self, String> {
        if n_kv_heads == 0 || !matches!(head_dim, 128 | 256) {
            return Err(format!("FP8 keys have kernels for heads of 128 or 256 channels, not {n_kv_heads} of {head_dim}"));
        }
        let root = (head_dim as f32).sqrt();
        let eq = kv8_fit(field_of(max_qn)?, FP8_TOP, MARGIN_BOUND, CAP_FIELD);
        let ek = kv8_fit(field_of(max_kn * root)?, FP8_TOP, MARGIN_BOUND, CAP_FIELD);
        let (mq, mk) = (pow2_of(eq)?, pow2_of(ek)?);
        let l = Self {
            q: mq / root,
            k: mk,
            v: 1.0,
            p: 1.0,
            score: 1.0 / (mq * mk),
            stats: 1.0,
        };
        for x in [l.q, l.score] {
            if !x.is_normal() {
                return Err(format!("an FP8 Q/K scale of {x} is not a normal f32"));
            }
        }
        Ok(l)
    }

    /// The multipliers of the Direct engine's FP8 keys and queries, by the largest norm weights of a
    /// layer. The matrix engines read both at exponent bias 3, not the 7 they are written with, so
    /// the product of two codes counts [`ROWS_GAIN`] times itself. The scores come in the unit of
    /// the softmax ([`SCORE_UNIT`]), which fixes the product of the two multipliers. That of the
    /// keys is the power of two that leaves both about the same room below the largest code.
    // TODO(rusty-bends-overhaul): no key and no query of the layer saturates.
    pub fn new_rows(max_qn: f32, max_kn: f32, head_dim: u64) -> Result<Self, String> {
        // |q| <= root max_qn and |K| <= root max_kn, and a score is q K / root
        let root = (head_dim as f32).sqrt();
        let (q, k) = (max_qn * SCORE_UNIT / ROWS_GAIN, max_kn * root);
        let mk = 2f32.powi((q / k).sqrt().log2().round() as i32);
        let l = Self { q: 1.0 / root, k: mk, v: 1.0, p: 1.0, score: 1.0 / (mk * ROWS_GAIN), stats: 1.0 };
        let largest = crate::fp8::FP8_MAX;
        if !(l.k.is_normal() && l.score.is_normal() && q / mk <= largest && k * mk <= largest) {
            return Err(format!("FP8 has no scales for queries up to {max_qn} and keys up to {max_kn} times {root}"));
        }
        Ok(l)
    }

    /// The device table (`L<l>_kv8` f32 {32}, little-endian bytes).
    pub fn table_bytes(&self) -> Vec<u8> {
        let mut t = [0.0f32; KV8_TABLE_LEN as usize];
        for g in 0..KV8_SLOTS as usize {
            t[g] = self.q;
            t[4 + g] = self.k;
            t[8 + g] = self.v;
            t[12 + g] = self.p;
        }
        t[16] = self.score;
        t[17] = self.stats;
        t.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Neither operand of a score saturates at the largest norm weights of two checkpoints, or of
    /// one, and both keep the rest of the format's range; the scores come in the softmax's unit.
    #[test]
    fn the_scales_of_rows_leave_every_query_and_key_room() {
        let largest = crate::fp8::FP8_MAX;
        for (dh, qn, kn) in [(128, 3.44, 34.0), (128, 2.34, 2.77), (128, 4.53, 15.88), (256, 1.48, 1.75), (256, 2.4, 3.22), (128, 1.0, 1.0), (256, 40.0, 0.5)] {
            let l = Kv8Layer::new_rows(qn, kn, dh).unwrap();
            let root = (dh as f32).sqrt();
            let query = l.q * l.score * SCORE_UNIT;
            let [q, k] = [qn * root * query, kn * root * l.k];
            assert!(q <= largest && k <= largest && (0.4..2.5).contains(&(q / k)), "{dh} {qn} {kn}: {q} and {k}");
            assert!(q.min(k) > 4.0, "{q} and {k} lie far below the largest code");
            assert!((query * l.k * ROWS_GAIN * root / SCORE_UNIT - 1.0).abs() < 1e-5);
            assert_eq!(l.k.log2().fract(), 0.0);
            let t: Vec<f32> = l.table_bytes().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            assert_eq!([t[0], t[4], t[16]], [l.q, l.k, l.score]);
        }
        for (qn, kn) in [(0.0, 1.0), (1.0, 0.0), (f32::NAN, 1.0), (1.0, f32::INFINITY), (300.0, 300.0)] {
            assert!(Kv8Layer::new_rows(qn, kn, 128).is_err(), "{qn} {kn}");
        }
        // positions that lengthen queries and keys take part in both
        assert!(Kv8Layer::new_rows(1.2 * 3.44, 1.2 * 34.0, 128).is_ok());
    }

    #[test]
    fn dtype_spellings_round_trip() {
        for d in [KvDtype::KvBf16, KvDtype::KvFp8, KvDtype::KvK8v4] {
            assert_eq!(parse_kv_dtype(kv_dtype_name(d)), Some(d));
        }
        assert_eq!(parse_kv_dtype("FP8"), Some(KvDtype::KvFp8));
        assert_eq!(parse_kv_dtype("K8V4"), Some(KvDtype::KvK8v4));
        assert_eq!(parse_kv_dtype("fp8e5"), None);
        assert_eq!(parse_kv_dtype("bf16-fp8"), None);
        for (s, want) in [
            ("bf16", (KvDtype::KvBf16, Some(false))),
            ("BF16-FP8", (KvDtype::KvBf16, Some(true))),
            ("fp8", (KvDtype::KvFp8, None)),
        ] {
            assert_eq!(parse_kv_cache(s), Some(want));
            assert_eq!(of_word(word(want.0, want.1).into()), Some(want));
        }
        assert_eq!(of_word(word(KvDtype::KvBf16, None).into()), Some((KvDtype::KvBf16, None)));
        assert_eq!((parse_kv_cache("k8v4"), parse_kv_cache("fp8e5")), (Some((KvDtype::KvK8v4, None)), None));
        assert!(check_values(Some(true), "x").is_err() && check_values(Some(false), "x").is_ok() && check_values(None, "x").is_ok());
        assert_eq!(elem_bytes(KvDtype::KvBf16), 2);
        assert_eq!(elem_bytes(KvDtype::KvFp8), 1);
        assert_eq!(elem_bytes(KvDtype::KvK8v4), 1);
        assert!(!uses_fp8_qk(KvDtype::KvBf16));
        assert!(uses_fp8_qk(KvDtype::KvFp8));
        assert!(uses_fp8_qk(KvDtype::KvK8v4));
        // the 27B: 4 kv heads of 256 channels
        assert_eq!(row_bytes(4, 256, KvDtype::KvBf16), 2048);
        assert_eq!(row_bytes(4, 256, KvDtype::KvFp8), 1024);
        assert_eq!(k_row_bytes(4, 256, KvDtype::KvK8v4), 1024);
        assert_eq!(v_code_row_bytes(4, 256, KvDtype::KvK8v4), 512);
        assert_eq!(v_scale_row_bytes(4, 256, KvDtype::KvK8v4), 32);
        assert_eq!(
            k_row_bytes(4, 256, KvDtype::KvK8v4)
                + v_code_row_bytes(4, 256, KvDtype::KvK8v4)
                + v_scale_row_bytes(4, 256, KvDtype::KvK8v4),
            1568
        );
        assert!(has_uniform_row_layout(KvDtype::KvBf16));
        assert!(has_uniform_row_layout(KvDtype::KvFp8));
        assert!(!has_uniform_row_layout(KvDtype::KvK8v4));
        // Today's scale-mode policy & defaults (explicit rules verified in Bend; defaults pinned here)
        assert_eq!(select_scale_mode(true, true, false), KvScaleMode::KsFile);
        assert_eq!(select_scale_mode(true, false, false), KvScaleMode::KsFile);
        assert_eq!(select_scale_mode(false, true, true), KvScaleMode::KsAnalytical);
        assert_eq!(select_scale_mode(false, false, false), KvScaleMode::KsAnalytical);
        assert_eq!(select_scale_mode(false, false, true), KvScaleMode::KsFile);
        // Today's k8v4 acceptance at kernel geometry (256 / 64 / 4096 / 128) and decode/family policies
        assert!(crate::verified::kv_k8v4_pack_ok(256, K8V4_GROUP_SIZE, 4096, 128));
        assert!(!crate::verified::kv_k8v4_pack_ok(255, K8V4_GROUP_SIZE, 4096, 128));
        assert!(!crate::verified::kv_k8v4_pack_ok(256, 60, 4096, 128));
        assert!(!crate::verified::kv_k8v4_pack_ok(256, K8V4_GROUP_SIZE, 4000, 128));
        assert!(check_k8v4_load(&load_27b(KvDecode::KdPlain), 4096).is_ok());
        assert!(check_k8v4_load(&load_27b(KvDecode::KdChain), 4096).is_ok());
        assert!(check_k8v4_load(&load_27b(KvDecode::KdTree), 4096).is_err());
        assert!(check_k8v4_load(&load_27b(KvDecode::KdOther), 4096).is_err());
        assert!(check_k8v4_load(&Kv8Load { moe: true, ..load_27b(KvDecode::KdPlain) }, 4096).is_err());
        assert!(check_k8v4_load(&Kv8Load { n_linear: 0, ..load_27b(KvDecode::KdPlain) }, 4096).is_err());
        assert!(check_k8v4_load(&load_27b(KvDecode::KdPlain), 4000).is_err());
        assert!(check_setting_taken(false, KvDtype::KvK8v4, "Gemma 4").is_err());
        assert!(check_setting_taken(true, KvDtype::KvK8v4, "Qwen3.5").is_ok());
        assert!(check_engine_setting_taken(false, false, KvDtype::KvBf16, "Gemma 4").is_ok());
        assert!(check_engine_setting_taken(false, false, KvDtype::KvFp8, "Gemma 4").is_err());
        assert!(check_engine_setting_taken(false, false, KvDtype::KvK8v4, "Gemma 4").is_err());
        assert!(check_engine_setting_taken(true, false, KvDtype::KvFp8, "Inkling 2").is_ok());
        assert!(check_engine_setting_taken(true, false, KvDtype::KvK8v4, "Inkling 2").is_err());
        assert!(check_engine_setting_taken(true, true, KvDtype::KvK8v4, "Qwen3.5").is_ok());
    }

    #[test]
    fn bounded_rows_never_reach_the_top_of_the_format() {
        // E and 12B/31B global heads: norms with weights on q and K, one without on V
        for (weights, dh, scale) in [([0.93f32, 1.7, 1.0], 512u64, 1.0f32), ([0.02, 11.0, 1.0], 256, 1.0), ([1.0, 1.0, 1.0], 256, 0.0625)] {
            let l = Kv8Layer::normed(weights, dh, scale).unwrap();
            let root = (dh as f32).sqrt();
            for (mul, bound) in [(l.q, weights[0] * root), (l.k, weights[1] * root), (l.v, weights[2] * root), (l.p, 1.0)] {
                assert!(mul * bound <= 240.0 && mul * bound > 30.0, "{mul} x {bound}");
            }
            // the softmax's unit undoes the two multipliers and leaves the attention scale
            assert_eq!(l.score * l.q * l.k, scale);
            assert_eq!(l.stats, l.p * l.v);
        }
        // counted in octaves: exact powers of two, and q no larger than before
        let (l, scale) = (Kv8Layer::normed([0.93, 1.7, 1.0], 512, 1.0).unwrap(), std::f64::consts::LOG2_E);
        let o = l.octaves();
        let octave = |l: Kv8Layer| f64::from(l.score) * f64::from(l.q) * f64::from(l.k);
        assert!((octave(o) / octave(l) - scale).abs() < 1e-6 && o.q < l.q);
        assert!([o.score, o.stats].iter().all(|x| x.to_bits().trailing_zeros() >= 23) && (o.k, o.v, o.stats) == (l.k, l.v, 2.0 * l.v));
        assert!(Kv8Layer::normed([1.0; 3], 128, 1.0).is_err());
        assert!(Kv8Layer::normed([f32::NAN, 1.0, 1.0], 256, 1.0).is_err());
        // calibrated V: the same q and K as the bounds give
        let (a, b) = (Kv8Layer::new(0.9, 1.3, &[5.0; 4], 256).unwrap(), Kv8Layer::normed([0.9, 1.3, 1.0], 256, 0.0625).unwrap());
        assert_eq!((a.q, a.k, a.p, a.score), (b.q, b.k, b.p, b.score));
    }

    #[test]
    fn shape_rule_takes_the_hybrid_heads_and_refuses_the_rest() {
        assert!(check_fp8_shape(256, 4).is_ok()); // Qwen3.8-27B
        assert!(check_fp8_shape(256, 2).is_ok()); // the 35B MoE's heads
        assert!(check_fp8_shape(128, 8).is_err()); // plain Qwen3: 128-channel heads
        assert!(check_fp8_shape(256, 8).is_err());
        assert!(check_fp8_shape(256, 0).is_err());
    }

    /// The 27B: dense hybrid, 48 DeltaNet layers, 4 kv heads of 256 channels.
    fn load_27b(form: KvDecode) -> Kv8Load<'static> {
        Kv8Load {
            kv_calibrate: false,
            act_calibrate: false,
            moe: false,
            n_linear: 48,
            head_dim: 256,
            n_kv_heads: 4,
            form,
            form_name: "test",
            family: "Qwen35Dense",
        }
    }

    /// Today's policies (decode forms, families), pinned here rather than in sealed laws.
    #[test]
    fn loads_and_decode_forms_today() {
        assert!(check_fp8_load(&load_27b(KvDecode::KdPlain)).is_ok());
        assert!(check_fp8_load(&load_27b(KvDecode::KdChain)).is_ok());
        assert!(check_fp8_load(&load_27b(KvDecode::KdTree)).is_err());
        assert!(check_fp8_load(&load_27b(KvDecode::KdOther)).is_err());
        let refusal = |l: Kv8Load| {
            kv8_load_check(
                l.kv_calibrate,
                l.act_calibrate,
                l.moe,
                l.n_linear,
                l.head_dim,
                l.n_kv_heads,
                KV8_ROW,
                KV8_SLOTS,
                l.form,
            )
        };
        let ok = load_27b(KvDecode::KdPlain);
        let cases = [
            (ok, Kv8Refusal::KrNone),
            (Kv8Load { kv_calibrate: true, ..ok }, Kv8Refusal::KrCalibration),
            (Kv8Load { act_calibrate: true, ..ok }, Kv8Refusal::KrCalibration),
            // the 35B MoE's heads fit the kernels, its family has not run FP8 K/V
            (Kv8Load { moe: true, n_kv_heads: 2, ..ok }, Kv8Refusal::KrFamily),
            // plain Qwen3: no DeltaNet layers
            (Kv8Load { n_linear: 0, ..ok }, Kv8Refusal::KrFamily),
            (Kv8Load { n_kv_heads: 8, ..ok }, Kv8Refusal::KrShape),
            (Kv8Load { form: KvDecode::KdTree, ..ok }, Kv8Refusal::KrDecode),
        ];
        for (l, want) in cases {
            assert_eq!(refusal(l), want, "{l:?}");
        }
        assert!(check_setting_taken(false, KvDtype::KvBf16, "Gemma 4").is_ok());
        assert!(check_setting_taken(false, KvDtype::KvFp8, "Gemma 4").is_err());
        assert!(check_setting_taken(true, KvDtype::KvFp8, "Qwen3.5").is_ok());
        assert!(check_table_heads(4, 4).is_ok());
        assert!(check_table_heads(2, 4).is_err());
        assert!(check_table_heads(8, 4).is_err());
    }

    #[test]
    fn calibration_text_round_trips() {
        let mut c = KvCalibration::default();
        c.notes.push("model test".into());
        c.observe(3, &[10.0, 12.5, 9.0, 11.0], &[3.0, 4.0, 2.5, 5.0]);
        c.observe(3, &[11.0, 12.0, 9.5, 10.0], &[3.5, 3.0, 2.0, 6.0]);
        c.observe(7, &[1.0, 2.0, 3.0, 4.0], &[0.5, 0.25, 0.125, 1.0]);
        let back = KvCalibration::parse(&c.to_text()).unwrap();
        assert_eq!(back.layers, c.layers);
        assert_eq!(back.layers[&3].k, vec![11.0, 12.5, 9.5, 11.0]);
        assert_eq!(back.layers[&3].v, vec![3.5, 4.0, 2.5, 6.0]);
        assert_eq!(back.id(), c.id());
        assert!(KvCalibration::parse("layer 3 k 1 2 v 1\n").is_err());
        assert!(KvCalibration::parse("layer 3 k 1 v -1\n").is_err());
        assert!(KvCalibration::parse("# only notes\n").is_err());
        assert!(KvCalibration::parse("layer 3 k 1 v 1\nlayer 3 k 1 v 1\n").is_err());
    }

    /// Today's rule on the 27B's numbers: the multipliers and that nothing it is built from clips.
    #[test]
    fn layer_multipliers_fit_and_cancel() {
        // layer 3 of Qwen3.8-27B: max|1 + q_norm| 1.480, max|1 + k_norm| 1.754
        let l = Kv8Layer::new(1.480, 1.754, &[3.0, 5.5, 2.0, 4.0], 256).unwrap();
        // q / 16 <= 1.48 -> x64 (94.7 < 128); K <= 28.06 -> x4 (112.3 < 128);
        // V: the largest head (5.5) -> x16 (88 < 128); P: 1.0 -> x128
        assert_eq!(l.q, 64.0 / 16.0);
        assert_eq!(l.k, 4.0);
        assert_eq!(l.v, 16.0);
        assert_eq!(l.p, 128.0);
        assert_eq!(l.score, 1.0 / 256.0);
        assert_eq!(l.stats, 2048.0);
        for (amax, m) in [(1.480 * 16.0, l.q), (1.754 * 16.0, l.k), (5.5, l.v), (1.0, l.p)] {
            assert!(amax * m <= 240.0, "{amax} x {m} clips");
        }
        // the score scale undoes q x K exactly (powers of two)
        assert_eq!(l.q * 16.0 * l.k * l.score, 1.0);
        let b = l.table_bytes();
        assert_eq!(b.len(), 128);
        let at = |i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!((at(0), at(3), at(4), at(8), at(12), at(16), at(17)), (4.0, 4.0, 4.0, 16.0, 128.0, 1.0 / 256.0, 2048.0));
        assert_eq!(at(18), 0.0);
        // a head measured as all zero is bounded by the cap, and the others still decide
        assert!(Kv8Layer::new(1.0, 1.0, &[0.0], 256).unwrap().v <= (1u32 << 24) as f32);
        assert_eq!(Kv8Layer::new(1.0, 1.0, &[0.0, 5.5], 256).unwrap().v, 16.0);
        assert!(Kv8Layer::new(1.0, 1.0, &[], 256).is_err());
        assert!(Kv8Layer::new(1.0, 1.0, &[1.0], 128).is_err());
        assert!(Kv8Layer::new(f32::NAN, 1.0, &[1.0], 256).is_err());
    }
}

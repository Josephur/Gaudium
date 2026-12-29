//! [kv8] FP8 K/V caches of the trunk's attention (`--kv-cache fp8`).
//!
//! What changes against the BF16 graphs, layer by layer (the rules are `verified/kv_cache.bend`,
//! the table's layout and sources `core/kv_cache.rs`):
//! - the q block, the K / V caches and the softmax's P are `fp8_143`, so the QK and PV GEMMs run
//!   on FP8 operands with FP32 accumulation (raw sums: the kernels apply the scales);
//! - `attn_prep` and `attn_softmax_chunk` take the layer's scale table `L<l>_kv8` as one more,
//!   last, input (the glue picks their `-DKV8` builds from the FP8 tensors);
//! - the V projection's rows are stored in the FP8 V byte order (`kv_wv_row`), so the PV GEMM
//!   gives the attention output in the channel order the BF16 path has: everything after it is
//!   unchanged.
//!
//! Only the trunk's caches follow `--kv-cache` (`kv_layer_dtype`): an MTP head's cache and the
//! drafters' context caches stay BF16. The dtype is a property of each cache tensor, so a plan
//! that lays caches out per lane allocates either kind from the same graph shapes.

use super::*;
use crate::core::kv_cache::{
    check_fp8_load, check_k8v4_load, check_table_heads, default_table_path, kv_dtype_name,
    select_scale_mode, uses_fp8_qk, Kv8Layer, Kv8Load, KvCalibration, KvDecode, KvScaleMode,
    KV8_TABLE_LEN,
};
use crate::verified::{
    kv_batch_off, kv_is_fp8, kv_is_k8v4, kv_layer_dtype, kv_piece_len, kv_range_inside,
    kv_uses_fp8_qk, KvDtype,
};

/// Layer suffix of a scale table: `L<l>_kv8` (the prefill's generic `L_kv8`).
pub const KV8_SUFFIX: &str = "kv8";

/// Kernel ELFs every FP8 K/V load uses beyond the BF16 set (decode step and chain verify).
pub const KV8_ELFS: &[&str] = &["GAUDIUM_APREP8_ELF", "GAUDIUM_ASOFTC8_ELF"];
/// The prefill tiles' fast-exp softmax build on FP8 P.
pub const KV8_PREFILL_ELFS: &[&str] = &["GAUDIUM_ASOFTCX8_ELF"];
/// The draft-tree verify's builds.
pub const KV8_TREE_ELFS: &[&str] = &["GAUDIUM_APREPT8_ELF", "GAUDIUM_ASOFTCT8_ELF"];
/// Kernel ELFs every Walsh-Hadamard `k8v4` load uses beyond the BF16 set (decode & chain verify).
pub const K8V4_ELFS: &[&str] = &[
    "GAUDIUM_AV4DQ_ELF",
    "GAUDIUM_APREP_K8V4_ELF",
    "GAUDIUM_ASOFTC_K8V4_ELF",
    "GAUDIUM_ASOFTCX_K8V4_ELF",
    "GAUDIUM_ACOMB_K8V4_ELF",
    "GAUDIUM_ACOMBX_K8V4_ELF",
];
/// The prefill tiles' paired-row combine build for `k8v4`.
pub const K8V4_PREFILL_ELFS: &[&str] = &["GAUDIUM_ASOFTCX_K8V4_ELF", "GAUDIUM_ACOMB_PAIR_K8V4_ELF"];

pub fn is_kv8_suffix(suffix: &str) -> bool {
    suffix == KV8_SUFFIX
}

/// A trunk layer prefix: `L<l>_`, or the prefill's generic `L_` (the layers whose graphs have the
/// FP8 attention kernels and a scale table).
fn is_trunk_prefix(lpfx: &str) -> bool {
    lpfx.strip_prefix('L')
        .and_then(|r| r.strip_suffix('_'))
        .is_some_and(|d| d.bytes().all(|c| c.is_ascii_digit()))
}

/// The dtype of the cache of the attention layer of prefix `lpfx` (`kv_layer_dtype`): what its
/// graph builds and what its packer and copies assume, from one place.
pub fn cache_dtype(spec: &ModelSpec, lpfx: &str) -> KvDtype {
    kv_layer_dtype(is_trunk_prefix(lpfx), spec.kv_dtype)
}

/// The dtype of the trunk's caches.
pub fn trunk_dtype(spec: &ModelSpec) -> KvDtype {
    cache_dtype(spec, "L_")
}

/// The cache dtype of one attention layer and the tensors its graph needs for it.
#[derive(Debug, Clone, Copy)]
pub struct AttnKv {
    /// Verified cache dtype (`KvBf16`, `KvFp8`, or `KvK8v4`).
    pub dtype: KvDtype,
    /// Element type of the q block and the K cache (`fp8_143` for `fp8` and `k8v4`, else `bf16`).
    pub dt: SynDataType,
    /// Element type of the V cache (`u8` packed nibbles for `k8v4`, `fp8_143` for `fp8`, else `bf16`).
    pub v_dt: SynDataType,
    /// Element type of softmax probabilities `P` (`fp8_143` for `fp8`, `bf16` for `bf16` and `k8v4`).
    pub p_dt: SynDataType,
    /// The layer's scale table (`fp8` and `k8v4`): the last input of `attn_prep` and of the softmax.
    pub kv8: Option<TensorId>,
}

impl AttnKv {
    /// The attention layer of prefix `lpfx` in `spec`'s graphs.
    pub fn of(gb: &mut GraphBuilder, spec: &ModelSpec, lpfx: &str) -> Self {
        let d = cache_dtype(spec, lpfx);
        let kv8 = if kv_uses_fp8_qk(d) {
            Some(gb.get_or_add_persistent_tensor(
                format!("{lpfx}{KV8_SUFFIX}"),
                SynDataType::Float,
                &[KV8_TABLE_LEN],
            ))
        } else {
            None
        };
        if kv_is_k8v4(d) {
            Self {
                dtype: d,
                dt: SynDataType::Fp8_143,
                v_dt: SynDataType::Uint8,
                p_dt: SynDataType::Bf16,
                kv8,
            }
        } else if kv_is_fp8(d) {
            Self {
                dtype: d,
                dt: SynDataType::Fp8_143,
                v_dt: SynDataType::Fp8_143,
                p_dt: SynDataType::Fp8_143,
                kv8,
            }
        } else {
            Self {
                dtype: d,
                dt: SynDataType::Bf16,
                v_dt: SynDataType::Bf16,
                p_dt: SynDataType::Bf16,
                kv8: None,
            }
        }
    }

    pub fn is_k8v4(&self) -> bool {
        kv_is_k8v4(self.dtype)
    }

    /// Inner dimension of `vcache`: packed nibbles (`dh / 2`) for `k8v4`, else `dh`.
    pub fn v_dim0(&self, dh: u64) -> u64 {
        if self.is_k8v4() {
            crate::verified::kv_v_code_row_bytes(1, dh, self.dtype)
        } else {
            dh
        }
    }

    /// Number of BF16 half-scale entries per row of `vscale` for `k8v4` (4 for 256-dim / group 64).
    pub fn v_scale_dim0(&self, dh: u64) -> u64 {
        crate::core::kv_cache::v_scale_row_bytes(1, dh, self.dtype)
            / crate::core::kv_cache::K8V4_SCALE_BYTES
    }

    /// Combine kernel GUID (`gaudium_attn_combine_k8v4` applies inverse Rademacher + FWHT256).
    pub fn combine_guid(&self, default_guid: &'static str) -> &'static str {
        if self.is_k8v4() {
            "gaudium_attn_combine_k8v4"
        } else {
            default_guid
        }
    }

    /// `ins` with the scale table appended (FP8 and `k8v4` layers).
    pub fn inputs(&self, ins: &[TensorId]) -> Vec<TensorId> {
        let mut v = ins.to_vec();
        v.extend(self.kv8);
        v
    }
}

/// The decode form a speculative configuration reads the trunk's cache with.
pub fn decode_form(sc: Option<&spec::SpecConfig>) -> (KvDecode, &'static str) {
    match sc.map(|s| &s.method) {
        None => (KvDecode::KdPlain, "K=0"),
        Some(spec::SpecMethod::DSpine { .. }) => (KvDecode::KdChain, "the DSpine drafter"),
        Some(spec::SpecMethod::DFlash2 { .. }) => (KvDecode::KdChain, "the DFlash2 drafter"),
        Some(spec::SpecMethod::Oracle { .. }) => (KvDecode::KdChain, "oracle drafts"),
        Some(spec::SpecMethod::DFusion) => (KvDecode::KdChain, "DFusion drafts"),
        Some(spec::SpecMethod::LayerSkip { .. }) => (KvDecode::KdChain, "layer-skip self-drafting"),
        Some(spec::SpecMethod::OracleTree { .. }) => (KvDecode::KdTree, "a draft tree"),
        Some(spec::SpecMethod::Mtp { tree: Some(_), .. }) => (KvDecode::KdTree, "the MTP tree"),
        Some(spec::SpecMethod::Mtp { .. }) => (KvDecode::KdOther, "the MTP drafter"),
        Some(spec::SpecMethod::Assistant { .. }) => (KvDecode::KdOther, "an assistant drafter"),
    }
}

/// Source of per-layer FP8 Q/K/V scale tables (`L<l>_kv8`) for a compressed-KV load.
#[derive(Debug, Clone)]
pub enum Kv8Tables {
    /// Calibrated per-head V maxima loaded from a `kv_scales.txt` file.
    Calibrated { cal: KvCalibration, path: PathBuf },
    /// Calibration-free analytical Cauchy-Schwarz V bounds derived from `(w_in, W_v)`.
    Analytical,
    /// Calibration-free Q/K-only tables for `k8v4` (V uses dynamic per-64-group BF16 scales).
    QkOnly,
    /// The FP8 keys and queries of the Direct engines, whose products read them at exponent bias 3
    /// ([`Kv8Layer::new_rows`]). Their values take no scale.
    Rows,
}

impl Kv8Tables {
    /// Stable identity string for the host-RAM prefix tier.
    pub fn id(&self) -> String {
        match self {
            Self::Calibrated { cal, .. } => cal.id(),
            Self::Analytical => "analytical-cs".to_string(),
            Self::QkOnly => "k8v4-wh256-g64".to_string(),
            Self::Rows => "rows".to_string(),
        }
    }
}

/// Settles the trunk's K/V dtype of a load into `spec.kv_dtype` (before any graph is built) and
/// returns the scale-table source its FP8 Q/K(/V) tables are built from.
pub fn resolve(
    cfg: &Qwen3Config,
    spec: &mut ModelSpec,
) -> Result<Option<Kv8Tables>, String> {
    spec.kv_dtype = KvDtype::KvBf16;
    if !uses_fp8_qk(cfg.kv_dtype) {
        return Ok(None);
    }
    let name = kv_dtype_name(cfg.kv_dtype);
    let refuse = |why: String| format!("--kv-cache {name}: {why}");
    let (form, form_name) = decode_form(cfg.spec.as_ref());
    let family = format!("{:?}", spec.family);
    let load = Kv8Load {
        kv_calibrate: cfg.kv_calibrate,
        // the trunk's activation calibration. The drafter's (`--draft-fp8-calibrate`) is not a
        // calibration load here: it reads back only the drafter's own BF16 buffers, the table it
        // writes feeds neither K/V table (`--kv-calibrate` loads no drafter), and the FP8-K/V
        // chain verify keeps the tokens those of FP8-K/V K=0 whatever the drafter proposes
        act_calibrate: cfg.fp8_calibrate,
        moe: spec.is_moe(),
        n_linear: spec.n_linear_layers() as u64,
        head_dim: spec.head_dim,
        n_kv_heads: spec.n_kv_heads,
        form,
        form_name,
        family: &family,
    };
    let force_auto = cfg
        .kv_scales
        .as_deref()
        .is_some_and(|p| p.to_str().is_some_and(|s| s.eq_ignore_ascii_case("auto")));
    let explicit_file = cfg.kv_scales.is_some() && !force_auto;
    if kv_is_k8v4(cfg.kv_dtype) {
        check_k8v4_load(&load, KV_CHUNK).map_err(refuse)?;
        if matches!(
            select_scale_mode(explicit_file, true, false),
            KvScaleMode::KsFile
        ) {
            return Err(refuse(format!(
                "--kv-scales {} is not used by k8v4 (k8v4 computes Q/K scales analytically and per-group V scales dynamically; omit --kv-scales or pass --kv-scales auto)",
                cfg.kv_scales.as_ref().unwrap().display()
            )));
        }
        spec.kv_dtype = KvDtype::KvK8v4;
        if cfg.verbose {
            eprintln!(
                "[gaudium] K/V cache: {} (calibration-free FP8-K + Walsh-Hadamard INT4-V)",
                kv_dtype_name(spec.kv_dtype)
            );
        }
        return Ok(Some(Kv8Tables::QkOnly));
    }
    check_fp8_load(&load).map_err(refuse)?;
    let default_path = default_table_path(&cfg.model_dir);
    let mode = select_scale_mode(explicit_file, force_auto, default_path.exists());
    match mode {
        KvScaleMode::KsFile => {
            let path = if explicit_file {
                cfg.kv_scales.clone().unwrap()
            } else {
                default_path
            };
            if !path.exists() {
                return Err(refuse(format!(
                    "no K/V scale table at {} (create it with `gaudium --kv-calibrate --model {}`, or pass `--kv-scales auto` for calibration-free analytical bounds)",
                    path.display(),
                    cfg.model_dir.display()
                )));
            }
            let cal = KvCalibration::load(&path)?;
            for l in (0..spec.n_layers as usize).filter(|&l| spec.is_full_attention_layer(l)) {
                let a = cal.layers.get(&l).ok_or_else(|| {
                    refuse(format!(
                        "the K/V scale table {} has no layer {l} (made for another model?)",
                        path.display()
                    ))
                })?;
                check_table_heads(a.v.len(), spec.n_kv_heads).map_err(|e| {
                    refuse(format!("the K/V scale table {}, layer {l}: {e}", path.display()))
                })?;
            }
            spec.kv_dtype = KvDtype::KvFp8;
            if cfg.verbose {
                eprintln!(
                    "[gaudium] K/V cache: {} (scale table {})",
                    kv_dtype_name(spec.kv_dtype),
                    path.display()
                );
            }
            Ok(Some(Kv8Tables::Calibrated { cal, path }))
        }
        KvScaleMode::KsAnalytical => {
            spec.kv_dtype = KvDtype::KvFp8;
            if cfg.verbose {
                eprintln!(
                    "[gaudium] K/V cache: {} (calibration-free analytical Cauchy-Schwarz V bounds)",
                    kv_dtype_name(spec.kv_dtype)
                );
            }
            Ok(Some(Kv8Tables::Analytical))
        }
    }
}

fn max_abs_f32_bytes(b: &[u8]) -> f32 {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs())
        .fold(0.0f32, f32::max)
}

/// The device bytes of layer `l`'s scale table (`L<l>_kv8`), from the layer's norm weights
/// (`qn_w` / `kn_w`, as packed for the kernels) and its calibrated V maxima. `gain`: what the
/// positions multiply a rotated pair of q and k by (a plain rotation keeps its length: 1).
pub fn table_bytes(
    spec: &ModelSpec,
    cal: &KvCalibration,
    l: usize,
    qn_w: &[u8],
    kn_w: &[u8],
    gain: f32,
) -> Result<Vec<u8>, String> {
    let a = cal
        .layers
        .get(&l)
        .ok_or_else(|| format!("K/V scale table: no layer {l}"))?;
    let layer = Kv8Layer::new(
        max_abs_f32_bytes(qn_w) * gain,
        max_abs_f32_bytes(kn_w) * gain,
        &a.v,
        spec.head_dim,
    )
    .map_err(|e| format!("K/V scale table, layer {l}: {e}"))?;
    Ok(layer.table_bytes())
}

/// Device bytes of layer `l`'s scale table from calibration-free analytical per-head V bounds.
pub fn table_bytes_from_bounds(
    spec: &ModelSpec,
    l: usize,
    qn_w: &[u8],
    kn_w: &[u8],
    gain: f32,
    v_bounds: &[f32],
) -> Result<Vec<u8>, String> {
    let layer = Kv8Layer::new(
        max_abs_f32_bytes(qn_w) * gain,
        max_abs_f32_bytes(kn_w) * gain,
        v_bounds,
        spec.head_dim,
    )
    .map_err(|e| format!("K/V analytical scale table, layer {l}: {e}"))?;
    Ok(layer.table_bytes())
}

/// Device bytes of layer `l`'s Q/K-only scale table for `k8v4` (no V calibration required).
pub fn table_bytes_qk_only(
    spec: &ModelSpec,
    l: usize,
    qn_w: &[u8],
    kn_w: &[u8],
    gain: f32,
) -> Result<Vec<u8>, String> {
    let layer = Kv8Layer::new_qk_only(
        max_abs_f32_bytes(qn_w) * gain,
        max_abs_f32_bytes(kn_w) * gain,
        spec.n_kv_heads,
        spec.head_dim,
    )
    .map_err(|e| format!("K/V k8v4 Q/K scale table, layer {l}: {e}"))?;
    Ok(layer.table_bytes())
}

/// Device bytes of layer `l`'s table for keys and queries read at exponent bias 3
/// ([`Kv8Tables::Rows`]).
pub fn table_bytes_rows(spec: &ModelSpec, l: usize, qn_w: &[u8], kn_w: &[u8], gain: f32) -> Result<Vec<u8>, String> {
    let layer = Kv8Layer::new_rows(max_abs_f32_bytes(qn_w) * gain, max_abs_f32_bytes(kn_w) * gain, spec.head_dim)
        .map_err(|e| format!("FP8 K/V scale table, layer {l}: {e}"))?;
    Ok(layer.table_bytes())
}

/// Deterministic Cauchy-Schwarz per-head upper bound on `|V| = |W_v * (RMSNorm(x) * w_in)|` for a
/// BF16 `v_proj.weight` matrix `[n_kv_heads * head_dim, hidden_size]`:
/// `|V_i| <= sqrt(H) * ||W_v[i, :] * w_in||_2`.
pub fn analytical_v_bounds_bf16(
    w_in: &[f32],
    w_v_bf16: &[u8],
    n_kv_heads: u64,
    head_dim: u64,
) -> Result<Vec<f32>, String> {
    let h = w_in.len();
    let nkv = n_kv_heads as usize;
    let dh = head_dim as usize;
    let expected = nkv * dh * h * 2;
    if w_v_bf16.len() != expected {
        return Err(format!(
            "analytical V bound: W_v BF16 has {} bytes, expected {expected}",
            w_v_bf16.len()
        ));
    }
    let root_h = (h as f64).sqrt();
    let mut out = vec![0.0f32; nkv];
    for (g, slot) in out.iter_mut().enumerate() {
        let mut head_max = 0.0f64;
        for c in 0..dh {
            let row = g * dh + c;
            let row_bytes = &w_v_bf16[row * h * 2..(row + 1) * h * 2];
            let mut sum_sq = 0.0f64;
            for (j, chunk) in row_bytes.chunks_exact(2).enumerate() {
                let wv = crate::fp8::bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) as f64;
                let prod = wv * (w_in[j] as f64);
                sum_sq += prod * prod;
            }
            head_max = head_max.max(sum_sq.sqrt() * root_h);
        }
        *slot = head_max as f32;
    }
    Ok(out)
}

/// Deterministic Cauchy-Schwarz per-head upper bound on `|V|` for a block-FP8 (`F8_E4M3`)
/// `v_proj.weight` with block scale tensor `scales` of shape `[ceil(rows/br), ceil(cols/bc)]`.
pub fn analytical_v_bounds_block_fp8(
    w_in: &[f32],
    w_v_fp8: &[u8],
    scales: &[f32],
    n_kv_heads: u64,
    head_dim: u64,
    block_rows: usize,
    block_cols: usize,
) -> Result<Vec<f32>, String> {
    let h = w_in.len();
    let nkv = n_kv_heads as usize;
    let dh = head_dim as usize;
    let rows = nkv * dh;
    if w_v_fp8.len() != rows * h {
        return Err(format!(
            "analytical V bound: W_v FP8 has {} bytes, expected {}",
            w_v_fp8.len(),
            rows * h
        ));
    }
    let sb_r = rows.div_ceil(block_rows);
    let sb_c = h.div_ceil(block_cols);
    if scales.len() != sb_r * sb_c {
        return Err(format!(
            "analytical V bound: W_v scales has {} entries, expected {}x{}",
            scales.len(),
            sb_r,
            sb_c
        ));
    }
    let root_h = (h as f64).sqrt();
    let mut out = vec![0.0f32; nkv];
    for (g, slot) in out.iter_mut().enumerate() {
        let mut head_max = 0.0f64;
        for c in 0..dh {
            let row = g * dh + c;
            let br = row / block_rows;
            let row_codes = &w_v_fp8[row * h..(row + 1) * h];
            let mut sum_sq = 0.0f64;
            for (j, &code) in row_codes.iter().enumerate() {
                let sc = scales[br * sb_c + j / block_cols] as f64;
                let wv = (crate::fp8::e4m3_to_f32(code) as f64) * sc;
                let prod = wv * (w_in[j] as f64);
                sum_sq += prod * prod;
            }
            head_max = head_max.max(sum_sq.sqrt() * root_h);
        }
        *slot = head_max as f32;
    }
    Ok(out)
}

/// Largest |x| of a run of BF16 values.
fn bf16_max_abs(b: &[u8]) -> f32 {
    b.chunks_exact(2)
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]]) & 0x7fff) << 16))
        .fold(0.0f32, f32::max)
}

impl Qwen3Engine {
    /// Calibration load: reads the trunk's caches back for the first `rows` positions (whole
    /// chunks: a row past them holds an earlier calibration prompt's values or zero) and folds
    /// the per-head maxima of K and V into the running calibration.
    pub fn kv_measure(&mut self, rows: u64) -> Result<(), String> {
        let Some(mut cal) = self.kv_calib.take() else {
            return Err("not a K/V calibration load".into());
        };
        let r = self.kv_measure_into(&mut cal, rows);
        self.kv_calib = Some(cal);
        r
    }

    fn kv_measure_into(&mut self, cal: &mut KvCalibration, rows: u64) -> Result<(), String> {
        let nkv = self.spec.n_kv_heads as usize;
        // a calibration load reads BF16 caches (`resolve` refuses compressed K/V on one)
        let dt = trunk_dtype(&self.spec);
        if kv_uses_fp8_qk(dt) {
            return Err("the K/V read-back measures BF16 caches only".into());
        }
        // one {head_dim, C} batch of one kv head
        let head_bytes = (KV_CHUNK * crate::core::kv_cache::row_bytes(1, self.spec.head_dim, dt)) as usize;
        let chunks = rows.div_ceil(KV_CHUNK).clamp(1, self.max_chunks) as usize;
        let piece = self.stage_io.len() - self.stage_io.len() % 2;
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("sync before the K/V read-back: {e}"))?;
        for l in (0..self.spec.n_layers as usize).filter(|&l| self.spec.is_full_attention_layer(l)) {
            let mut amax = [vec![0.0f32; nkv], vec![0.0f32; nkv]];
            for (kind, name) in ["kcache", "vcache"].iter().enumerate() {
                let (base, bytes) = self.kv_addr[&format!("L{l}_{name}")];
                for ch in 0..chunks {
                    for g in 0..nkv {
                        // the batch's range and each copy of it (`kv_batch_off`: two batches
                        // never overlap; `kv_range_inside`, `kv_piece_len`: every copy lies
                        // inside the cache and fits the staging buffer, and moves at least one
                        // byte while `piece` holds one: `load_or_plan` gives `stage_io` a floor
                        // of 4096 bytes)
                        let off = kv_batch_off(ch as u64, g as u64, nkv as u64, head_bytes as u64);
                        if !kv_range_inside(off, head_bytes as u64, bytes) {
                            return Err(format!("L{l}_{name}: chunk {ch} lies past the cache"));
                        }
                        let mut done = 0usize;
                        while done < head_bytes {
                            let n = kv_piece_len(done as u64, head_bytes as u64, piece as u64) as usize;
                            self.dev
                                .copy_d2h_pinned_sync(base + off + done as u64, &mut self.stage_io, n)
                                .map_err(|e| format!("read back L{l}_{name}: {e}"))?;
                            let m = bf16_max_abs(&self.stage_io.as_slice()[..n]);
                            amax[kind][g] = amax[kind][g].max(m);
                            done += n;
                        }
                    }
                }
            }
            cal.observe(l, &amax[0], &amax[1]);
        }
        Ok(())
    }

    /// The running K/V calibration of a calibration load (`None`: not one).
    pub fn kv_calibration(&self) -> Option<KvCalibration> {
        self.kv_calib.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::prefill::{build_attn_tile_graph, PrefillOpts, TileForm, KV8_TILE_MAX};
    use crate::verified::kv_tile_rows;

    fn spec_27b(kv: KvDtype) -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        s.kv_dtype = kv;
        s
    }

    const LEGACY_TABLE: &str = include_str!("../../tests/data/qwen/kv_scales.txt");

    fn calibration_load(dir: &std::path::Path) -> (Qwen3Config, ModelSpec) {
        let mut cfg = Qwen3Config::new(dir.join("synthetic"), PathBuf::new());
        cfg.kv_dtype = KvDtype::KvFp8;
        let mut s = spec_27b(KvDtype::KvBf16);
        s.n_layers = 8;
        s.layer_types.truncate(8); // full attention only at layers 3 and 7
        (cfg, s)
    }

    #[test]
    fn checkpoint_fixtures_reload_the_explicit_table_and_pack_all_32_words() {
        use crate::engine::test_dir::{write_st, TestDir};

        let dir = TestDir::new("kv_calibration");
        let (mut cfg, mut s) = calibration_load(&dir);
        let file = dir.join("chosen.txt");
        let mut measured = KvCalibration::default();
        measured.observe(7, &[2.; 4], &[0.5; 4]);
        measured.observe(3, &[16., 1., 3., 2.], &[1., 8., 2., 1.]);
        measured.observe(3, &[2., 12., 1., 4.], &[0., 1., 4., 2.]);
        measured.notes.push("model synthetic, 2 prompts, 9 rows, weights Bf16".into());
        measured.note_texts("token ids");
        measured.store(&file).unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), LEGACY_TABLE);

        // An unmarked legacy default has different maxima. Explicit selection
        // must override it, and "auto" must bypass both files.
        let default = default_table_path(&cfg.model_dir);
        std::fs::create_dir_all(default.parent().unwrap()).unwrap();
        std::fs::write(&default, "layer 3 k 1 1 1 1 v 1 1 1 1\nlayer 7 k 1 1 1 1 v 1 1 1 1\n").unwrap();
        let fallback = resolve(&cfg, &mut s).unwrap().unwrap();
        assert!(matches!(&fallback, Kv8Tables::Calibrated { path, .. } if path == &default));
        cfg.kv_scales = Some("auto".into());
        assert!(matches!(resolve(&cfg, &mut s), Ok(Some(Kv8Tables::Analytical))));
        cfg.kv_scales = Some(file.clone());
        let source = resolve(&cfg, &mut s).unwrap().unwrap();
        assert_eq!(s.kv_dtype, KvDtype::KvFp8);
        let Kv8Tables::Calibrated { cal, path } = &source else { panic!("{source:?}") };
        assert_eq!(path, &file);
        assert_eq!(cal.layers, measured.layers);
        assert!(cal.notes.ends_with(&measured.notes));
        assert_eq!(source.id(), measured.id());
        assert_ne!(source.id(), fallback.id());

        let norm = |role: &str, value: f32| {
            let mut values = [0f32; 256];
            values[173] = value;
            let name = format!("model.language_model.layers.3.self_attn.{role}_norm.weight");
            (name, "F32", vec![256], values.into_iter().flat_map(f32::to_le_bytes).collect())
        };
        write_st(&dir.join("model.safetensors"), &[norm("q", 1.), norm("k", -5.)]);
        let store = SafetensorsStore::open(&*dir).unwrap();
        let mut packer = WeightPacker::new(&store, &s);
        packer.kv8 = Some(&source);
        packer.rope_gain = 2.;
        // Norms include +1. With gain 2 the Q bound is 4 and the K bound
        // is 8 * sqrt(256). Only V uses the observed maximum (8 across heads).
        let words: [f32; 32] = [
            1., 1., 1., 1., 0.5, 0.5, 0.5, 0.5, 8., 8., 8., 8., 128., 128., 128., 128.,
            0.125, 1024., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        ];
        let expected: Vec<_> = words.into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(&*packer.pack_weight("L3_kv8").unwrap(), expected);
    }

    #[test]
    fn checkpoint_fixtures_bad_explicit_scales_never_use_a_valid_default() {
        use crate::engine::test_dir::TestDir;

        let dir = TestDir::new("kv_errors");
        let (mut cfg, mut s) = calibration_load(&dir);
        let default = default_table_path(&cfg.model_dir);
        std::fs::create_dir_all(default.parent().unwrap()).unwrap();
        std::fs::write(default, LEGACY_TABLE).unwrap();
        let file = dir.join("explicit.txt");
        cfg.kv_scales = Some(file.clone());
        for (text, why) in [
            (None, "no K/V scale table"),
            (Some("layer 3 k 1 2 3 4 v 1 2 3 4"), "no layer 7"),
            (Some("layer 3 k 1 2 v 3 4"), "lists 2 kv heads"),
            (Some("# calibration\nlayer 3 k 1 v NaN"), "line 2"),
        ] {
            if let Some(text) = text {
                std::fs::write(&file, text).unwrap();
            }
            let err = resolve(&cfg, &mut s).unwrap_err();
            assert!(err.contains("explicit.txt") && err.contains(why), "{err}");
            assert_eq!(s.kv_dtype, KvDtype::KvBf16);
        }
    }

    fn tensor(gb: &GraphBuilder, name: &str) -> Option<(SynDataType, Vec<u64>, u64)> {
        gb.persistent_tensor_specs()
            .into_iter()
            .find(|t| t.0 == name)
            .map(|t| (t.1, t.2, t.3))
    }

    fn node_inputs(gb: &GraphBuilder, name: &str) -> Vec<String> {
        gb.node_io_views()
            .into_iter()
            .find(|n| n.name == name)
            .map(|n| n.inputs.iter().map(|t| t.name.to_string()).collect())
            .unwrap_or_default()
    }

    /// The decode step and the chain verify: FP8 q / caches / P, the table as the last input of
    /// the prep and of the softmax, half the cache bytes; the DeltaNet layers are untouched.
    #[test]
    fn step_graphs_carry_fp8_caches_and_their_tables() {
        let (b, f) = (spec_27b(KvDtype::KvBf16), spec_27b(KvDtype::KvFp8));
        for (gb16, gb8) in [
            (
                build_decode_step_graph(&b, 8192, 2, &[]),
                build_decode_step_graph(&f, 8192, 2, &[]),
            ),
            (
                spec::build_spec_step_graph(&b, 8192, 2, 8, 8, None, &[]),
                spec::build_spec_step_graph(&f, 8192, 2, 8, 8, None, &[]),
            ),
        ] {
            let (dt, dims, bytes) = tensor(&gb8, "L3_kcache").unwrap();
            assert_eq!((dt, dims), (SynDataType::Fp8_143, vec![256, KV_CHUNK, 8]));
            assert_eq!(bytes * 2, tensor(&gb16, "L3_kcache").unwrap().2);
            assert_eq!(tensor(&gb8, "L3_vcache").unwrap().0, SynDataType::Fp8_143);
            assert_eq!(tensor(&gb8, "L3_qb").unwrap().0, SynDataType::Fp8_143);
            let p8_bytes = gb8
                .node_io_views()
                .into_iter()
                .find(|n| n.name == "L3_softmax")
                .and_then(|n| n.outputs.iter().find(|t| t.name == "L3_P").map(|t| t.bytes))
                .unwrap();
            let p16_bytes = gb16
                .node_io_views()
                .into_iter()
                .find(|n| n.name == "L3_softmax")
                .and_then(|n| n.outputs.iter().find(|t| t.name == "L3_P").map(|t| t.bytes))
                .unwrap();
            assert_eq!(p8_bytes * 2, p16_bytes);
            assert_eq!(
                tensor(&gb8, "L3_kv8").unwrap(),
                (SynDataType::Float, vec![KV8_TABLE_LEN], KV8_TABLE_LEN * 4)
            );
            assert!(tensor(&gb16, "L3_kv8").is_none());
            assert!(tensor(&gb8, "L0_kv8").is_none(), "a DeltaNet layer has no K/V table");
            let prep = node_inputs(&gb8, "L3_attn_prep");
            assert_eq!(prep.len(), 9);
            assert_eq!(prep.last().map(String::as_str), Some("L3_kv8"));
            let soft = node_inputs(&gb8, "L3_softmax");
            assert_eq!(soft, ["L3_scores", "cursor", "L3_kv8"]);
            assert_eq!(node_inputs(&gb16, "L3_attn_prep").len(), 8);
            // a different recipe: the fingerprint covers the dtypes
            assert_ne!(gb16.fingerprint("d"), gb8.fingerprint("d"));
            // the FP8 tables are layer weights, bound like the norms
            assert!(is_weight_or_table("L3_kv8"));
        }
    }

    /// The prefill tiles, plain and fast-exp with chunk groups: FP8 caches and P with the generic
    /// table `L_kv8`; the half-width core (a BF16-cache form) is off.
    #[test]
    fn prefill_tiles_carry_fp8_caches_and_drop_the_half_width_core() {
        let f = spec_27b(KvDtype::KvFp8);
        let b = spec_27b(KvDtype::KvBf16);
        let form = TileForm::resolve(&PrefillOpts::default(), &f);
        assert_eq!(form.s16, 0);
        // the widths of a BF16 cache, widest first (512 rows measured on the card, issue #63),
        // pinned here (the law only bounds an FP8 tile by it)
        assert_eq!(form.tile_candidates(&f), &[512, 256]);
        assert_eq!(KV8_TILE_MAX, 512);
        for (asked, fp8, bf16) in [(512, 512, 512), (256, 256, 256), (128, 128, 128)] {
            assert_eq!(kv_tile_rows(asked, KvDtype::KvFp8, KV8_TILE_MAX), fp8);
            assert_eq!(kv_tile_rows(asked, KvDtype::KvBf16, KV8_TILE_MAX), bf16);
        }
        assert_eq!(TileForm::resolve(&PrefillOpts::default(), &b).tile_candidates(&b)[0], 512);
        assert!(form.extra_elfs(&f).contains(&"GAUDIUM_ASOFTCX8_ELF"));
        assert!(!form.extra_elfs(&b).contains(&"GAUDIUM_ASOFTCX8_ELF"));
        for form in [TileForm::PLAIN, form, TileForm { s16: 2, ..form }] {
            let att = build_attn_tile_graph(&f, 256, 262144, 64, &form, &[], &[]);
            assert_eq!(tensor(&att, "L_kcache").unwrap().0, SynDataType::Fp8_143);
            assert_eq!(tensor(&att, "L_vcache").unwrap().0, SynDataType::Fp8_143);
            assert!(tensor(&att, "L_kv8").is_some());
            assert!(is_generic_layer_weight("L_kv8"));
            let softmaxes: Vec<_> = att
                .node_io_views()
                .into_iter()
                .filter(|n| n.guid == "gaudium_attn_softmax_chunk")
                .collect();
            assert!(!softmaxes.is_empty());
            for n in &softmaxes {
                assert_eq!(n.inputs.last().map(|t| t.name), Some("L_kv8"));
            }
            assert!(att
                .node_io_views()
                .iter()
                .all(|n| n.guid != "gaudium_attn_softmax16"));
        }
        // today a BF16 cache builds the core whenever its form asks for it (a policy, pinned
        // here: the law only says an FP8 cache never does)
        let mut b8w = spec_27b(KvDtype::KvBf16);
        b8w.fp8_weights = true;
        let bform = TileForm::resolve(&PrefillOpts::default(), &b8w);
        assert_eq!(bform.s16, 2);
        let att = build_attn_tile_graph(&b8w, 256, 262144, 64, &bform, &[], &[]);
        assert!(att
            .node_io_views()
            .iter()
            .any(|n| n.guid == "gaudium_attn_softmax16"));
        assert!(crate::verified::kv_half_core_taken(true, KvDtype::KvBf16));
    }

    /// Every channel of a head lands on one row of the same 128-row block, for both dtypes (a
    /// bijection: checked over the whole 256-channel domain), and the FP8 order is the BF16 order
    /// followed by the softmax's P byte order.
    #[test]
    fn v_rows_are_a_permutation_inside_each_block() {
        use crate::verified::{kv8_vpos, kv_wv_row, lane256};
        for d in [KvDtype::KvBf16, KvDtype::KvFp8] {
            let mut seen = [false; 256];
            for c in 0..256u64 {
                let r = kv_wv_row(c, 256, d);
                assert!(r < 256 && r / 128 == c / 128, "{d:?}: channel {c} -> row {r}");
                assert!(!seen[r as usize], "{d:?}: row {r} taken twice");
                seen[r as usize] = true;
            }
            let mut seen = [false; 128];
            for c in 0..128u64 {
                let r = kv_wv_row(c, 128, d) as usize;
                assert!(r < 128 && !seen[r]);
                seen[r] = true;
            }
        }
        for c in 0..256u64 {
            assert_eq!(kv_wv_row(c, 256, KvDtype::KvFp8), kv8_vpos(lane256(c)));
            assert_eq!(kv_wv_row(c, 256, KvDtype::KvBf16), lane256(c));
        }
    }

    #[test]
    fn only_trunk_prefixes_follow_the_setting() {
        for p in ["L0_", "L63_", "L_"] {
            assert!(is_trunk_prefix(p), "{p}");
        }
        for p in ["M_", "D0_", "L3", "Lx_", "G_", ""] {
            assert!(!is_trunk_prefix(p), "{p}");
        }
        // today the trunk takes the configured dtype (a policy, pinned here, not a sealed law)
        let f = spec_27b(KvDtype::KvFp8);
        assert_eq!(trunk_dtype(&f), KvDtype::KvFp8);
        assert_eq!(cache_dtype(&f, "L3_"), KvDtype::KvFp8);
        assert_eq!(cache_dtype(&f, "M_"), KvDtype::KvBf16);
        assert_eq!(trunk_dtype(&spec_27b(KvDtype::KvBf16)), KvDtype::KvBf16);
        // the V permutation blocks of the kernels (attn_prep VPERM / VPERM8)
        assert_eq!(crate::verified::kv_vperm_rows(KvDtype::KvBf16), 128);
        assert_eq!(crate::verified::kv_vperm_rows(KvDtype::KvFp8), 256);
    }

    #[test]
    fn bf16_maxima() {
        let v: Vec<u8> = [0x3f80u16, 0xc040, 0x0000, 0x8000]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(bf16_max_abs(&v), 3.0); // 1.0, -3.0, +0, -0
    }

    /// The read-back's batch offsets follow the cache layout the attention prep writes
    /// (`attn_prep_gaudi2.c`): a `{head_dim, C, nkv * nch}` tensor whose batch `ch * nkv + g`
    /// holds kv head g of chunk ch. The verified `kv_batches_apart` only rules out overlap;
    /// this pins today's order.
    #[test]
    fn batch_offsets_follow_the_chunk_major_cache_layout() {
        for (dh, nkv, nch) in [(256u64, 4u64, 3u64), (128, 2, 5), (256, 1, 2)] {
            let row = crate::core::kv_cache::row_bytes(1, dh, KvDtype::KvBf16);
            let elem = row / dh;
            let head = KV_CHUNK * row;
            // byte of element (channel c, position p, batch b) of the {dh, C, nkv * nch} tensor
            let at = |c: u64, p: u64, b: u64| ((b * KV_CHUNK + p) * dh + c) * elem;
            for ch in 0..nch {
                for g in 0..nkv {
                    let b = ch * nkv + g;
                    let off = kv_batch_off(ch, g, nkv, head);
                    assert_eq!(off, at(0, 0, b), "dh {dh} nkv {nkv}: chunk {ch} head {g}");
                    // the batch's last element lies inside it, and the next batch starts at its end
                    assert_eq!(off + head - elem, at(dh - 1, KV_CHUNK - 1, b));
                    assert_eq!(off + head, at(0, 0, b + 1));
                }
            }
        }
    }

    #[test]
    fn k8v4_graphs_carry_asymmetric_v_and_v4dq_and_combine_k8v4() {
        let (b, f, k4) = (
            spec_27b(KvDtype::KvBf16),
            spec_27b(KvDtype::KvFp8),
            spec_27b(KvDtype::KvK8v4),
        );
        // Both single-group (8192 = 2 chunks) and multi-group (32768 = 8 chunks) decode & verify
        for (ctx, nch) in [(8192u64, 2u64), (32768u64, 8u64)] {
            for (gb16, gb8, gbk4) in [
                (
                    build_decode_step_graph(&b, ctx, nch, &[]),
                    build_decode_step_graph(&f, ctx, nch, &[]),
                    build_decode_step_graph(&k4, ctx, nch, &[]),
                ),
                (
                    spec::build_spec_step_graph(&b, ctx, nch, 8, 8, None, &[]),
                    spec::build_spec_step_graph(&f, ctx, nch, 8, 8, None, &[]),
                    spec::build_spec_step_graph(&k4, ctx, nch, 8, 8, None, &[]),
                ),
            ] {
                let batch = 4 * nch;
                let (kdt, kdims, kbytes) = tensor(&gbk4, "L3_kcache").unwrap();
                assert_eq!((kdt, kdims), (SynDataType::Fp8_143, vec![256, KV_CHUNK, batch]));
                let (vdt, vdims, vbytes) = tensor(&gbk4, "L3_vcache").unwrap();
                assert_eq!((vdt, vdims), (SynDataType::Uint8, vec![128, KV_CHUNK, batch]));
                let (sdt, sdims, sbytes) = tensor(&gbk4, "L3_vscale").unwrap();
                assert_eq!((sdt, sdims), (SynDataType::Bf16, vec![4, KV_CHUNK, batch]));
                assert_eq!(kbytes * 2, tensor(&gb16, "L3_kcache").unwrap().2);
                assert_eq!(vbytes * 4, tensor(&gb16, "L3_vcache").unwrap().2);
                // 392 B/pos/head vs 512 fp8 / 1024 bf16
                let total_k4 = kbytes + vbytes + sbytes;
                let total_f8 = tensor(&gb8, "L3_kcache").unwrap().2
                    + tensor(&gb8, "L3_vcache").unwrap().2;
                assert_eq!(total_k4 * 512, total_f8 * 392);
                assert!(tensor(&gbk4, "L3_kv8").is_some());
                assert!(is_kv_tensor("L3_vscale"));
                let views = gbk4.node_io_views();
                assert!(views.iter().any(|n| n.guid == "gaudium_attn_v4dq"));
                assert!(views.iter().any(|n| n.guid == "gaudium_attn_combine_k8v4"));
                assert!(views
                    .iter()
                    .filter(|n| n.guid == "gaudium_attn_prep" && n.name == "L3_attn_prep")
                    .all(|n| n.outputs.len() == 4 && n.inputs.len() == 9));
                // P stays BF16 so PV GEMM runs in BF16 after v4dq
                for n in views.iter().filter(|n| n.guid == "gaudium_attn_softmax_chunk") {
                    assert!(n.inputs.last().is_some_and(|t| t.name.ends_with("_kv8")));
                }
                assert_ne!(gbk4.fingerprint("d"), gb8.fingerprint("d"));
            }
        }
        // Prefill tiles (plain and chunk-grouped fast-exp)
        let form = TileForm::resolve(&PrefillOpts::default(), &k4);
        assert_eq!(form.s16, 0);
        assert_eq!(form.tile_candidates(&k4), &[512, 256]);
        assert!(form.extra_elfs(&k4).contains(&"GAUDIUM_ACOMB_PAIR_K8V4_ELF"));
        for tf in [TileForm::PLAIN, form] {
            let att = build_attn_tile_graph(&k4, 256, 262144, 64, &tf, &[], &[]);
            assert_eq!(tensor(&att, "L_kcache").unwrap().0, SynDataType::Fp8_143);
            assert_eq!(tensor(&att, "L_vcache").unwrap().0, SynDataType::Uint8);
            assert_eq!(tensor(&att, "L_vscale").unwrap().0, SynDataType::Bf16);
            assert!(att.node_io_views().iter().any(|n| n.guid == "gaudium_attn_v4dq"));
            assert!(att
                .node_io_views()
                .iter()
                .any(|n| n.guid == "gaudium_attn_combine_k8v4"));
        }
        // k8v4 shares BF16 W_v lane256 order and 128-row VPERM block
        assert_eq!(crate::verified::kv_vperm_rows(KvDtype::KvK8v4), 128);
        for c in 0..256u64 {
            assert_eq!(
                crate::verified::kv_wv_row(c, 256, KvDtype::KvK8v4),
                crate::verified::kv_wv_row(c, 256, KvDtype::KvBf16)
            );
        }
    }

    #[test]
    fn analytical_cauchy_schwarz_v_bounds_and_qk_only_tables() {
        // 2 heads x head_dim=2, hid=4: check exact Cauchy-Schwarz bound sqrt(H) * ||W_v * w_in||_2
        let dh = 2usize;
        let nkv = 2usize;
        let w_in: Vec<f32> = vec![1.0, 2.0, 0.5, 0.0];
        let to_bf16 = |xs: &[f32]| -> Vec<u8> {
            xs.iter()
                .flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        // Row 0 (head 0): [3, 0, 0, 0] -> w_in*row = [3, 0, 0, 0], norm=3, *sqrt(4)=6
        // Row 1 (head 0): [0, 4, 0, 0] -> w_in*row = [0, 8, 0, 0], norm=8, *sqrt(4)=16 -> head 0 = 16
        // Row 2 (head 1): [0, 0, 4, 0] -> w_in*row = [0, 0, 2, 0], norm=2, *sqrt(4)=4
        // Row 3 (head 1): [0, 0, 0, 10] -> w_in*row = [0, 0, 0, 0], norm=0 -> head 1 = 4
        let wv_bf16 = to_bf16(&[
            3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 10.0,
        ]);
        let bounds = analytical_v_bounds_bf16(&w_in, &wv_bf16, nkv as u64, dh as u64).unwrap();
        assert_eq!(bounds.len(), 2);
        assert!((bounds[0] - 16.0).abs() < 1e-4, "got {}", bounds[0]);
        assert!((bounds[1] - 4.0).abs() < 1e-4, "got {}", bounds[1]);

        // Q/K-only table for k8v4: V & P multipliers must be 1.0, Q/K multipliers finite & positive
        let s = spec_27b(KvDtype::KvK8v4);
        let ones: Vec<u8> = vec![1.0f32; 256]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tb = table_bytes_qk_only(&s, 3, &ones, &ones, 1.0).unwrap();
        // positions that lengthen q and k take room from the scales: the bound stays below the
        // format's largest value (here the step to the next power of two)
        let wide = table_bytes_qk_only(&s, 3, &ones, &ones, 1.1386).unwrap();
        let first = |b: &[u8]| f32::from_le_bytes([b[16], b[17], b[18], b[19]]);
        let near: Vec<u8> = 1.9f32.to_le_bytes().repeat(ones.len() / 4);
        let (a, b) = (
            table_bytes_qk_only(&s, 3, &near, &near, 1.0).unwrap(),
            table_bytes_qk_only(&s, 3, &near, &near, 1.1386).unwrap(),
        );
        assert_eq!(first(&wide), first(&tb));
        assert_eq!(first(&b), first(&a) / 2.0);
        assert_eq!(tb.len(), (KV8_TABLE_LEN * 4) as usize);
        let vals: Vec<f32> = tb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for g in 0..4 {
            assert!(vals[g] > 0.0 && vals[g].is_finite());
            assert!(vals[4 + g] > 0.0 && vals[4 + g].is_finite());
            assert_eq!(vals[8 + g], 1.0);
            assert_eq!(vals[12 + g], 1.0);
        }
        assert!(vals[16] > 0.0 && vals[16].is_finite());
        assert_eq!(vals[17], 1.0);
    }

    #[test]
    fn k8v4_per_lane_kv_bytes_and_scale_flag_handling() {
        use crate::core::kv_cache::{k_row_bytes, v_code_row_bytes, v_scale_row_bytes};

        const GIB: u64 = 1 << 30;
        let n_attn = 16u64;
        let n_kv = 4u64;
        let dh = 256u64;
        let lane_bytes = |ctx: u64, d: KvDtype| -> u64 {
            let k = n_attn * ctx * k_row_bytes(n_kv, dh, d);
            let vc = n_attn * ctx * v_code_row_bytes(n_kv, dh, d);
            let vs = n_attn * ctx * v_scale_row_bytes(n_kv, dh, d);
            k + vc + vs
        };

        // 128K context per lane: 8.00 GiB (bf16), 4.00 GiB (fp8), 3.0625 GiB (k8v4)
        let b128 = lane_bytes(131_072, KvDtype::KvBf16);
        let f128 = lane_bytes(131_072, KvDtype::KvFp8);
        let k128 = lane_bytes(131_072, KvDtype::KvK8v4);
        assert_eq!(b128, 8 * GIB);
        assert_eq!(f128, 4 * GIB);
        assert_eq!(k128 * 512, f128 * 392);

        // 256K context per lane: 16.00 GiB (bf16), 8.00 GiB (fp8), 6.125 GiB (k8v4)
        let b256 = lane_bytes(262_144, KvDtype::KvBf16);
        let f256 = lane_bytes(262_144, KvDtype::KvFp8);
        let k256 = lane_bytes(262_144, KvDtype::KvK8v4);
        assert_eq!(b256, 16 * GIB);
        assert_eq!(f256, 8 * GIB);
        assert_eq!(k256, 2 * k128);

        // --kv-cache k8v4 refuses an explicit --kv-scales <file>, accepts omitted or "auto"
        let mut cfg = Qwen3Config::new(PathBuf::new(), PathBuf::new());
        cfg.kv_dtype = KvDtype::KvK8v4;
        let mut s = spec_27b(KvDtype::KvBf16);
        assert!(matches!(resolve(&cfg, &mut s), Ok(Some(Kv8Tables::QkOnly))));
        cfg.kv_scales = Some(PathBuf::from("auto"));
        assert!(matches!(resolve(&cfg, &mut s), Ok(Some(Kv8Tables::QkOnly))));
        cfg.kv_scales = Some(PathBuf::from("/tmp/explicit_kv_scales.txt"));
        let err = resolve(&cfg, &mut s).unwrap_err();
        assert!(err.contains("--kv-scales"), "{err}");
    }

    #[test]
    fn dflash2_chain_verify_uses_k8v4_trunk_and_bf16_drafter_caches() {
        let dc = spec::dflash2::DFlash2Cfg::from_json(spec::dflash2::tests::CFG_27B).unwrap();
        let k4 = spec_27b(KvDtype::KvK8v4);
        let gb =
            spec::dflash2_step::build_step_graph_as(&k4, &dc, 8192, 2, dc.block, dc.block, &[], false);
        assert_eq!(tensor(&gb, "L3_kcache").unwrap().0, SynDataType::Fp8_143);
        assert_eq!(tensor(&gb, "L3_vcache").unwrap().0, SynDataType::Uint8);
        assert_eq!(tensor(&gb, "L3_vscale").unwrap().0, SynDataType::Bf16);
        assert!(tensor(&gb, "L3_kv8").is_some());
        // Drafter context caches stay BF16 (non-trunk D<l>_ prefix).
        assert_eq!(tensor(&gb, "D0_kcache").unwrap().0, SynDataType::Bf16);
        assert_eq!(tensor(&gb, "D0_vcache").unwrap().0, SynDataType::Bf16);
        assert!(tensor(&gb, "D0_vscale").is_none());
        let views = gb.node_io_views();
        assert!(views.iter().any(|n| n.guid == "gaudium_attn_v4dq"));
        assert!(views.iter().any(|n| n.guid == "gaudium_attn_combine_k8v4"));

        // Batched speculative step with DFlash2 across 2 lanes.
        let draft = spec::lanes::LaneDraft::DFlash2(dc.clone());
        let gbl = spec::lanes::build_batched_spec_step_graph(
            &k4,
            8192,
            2,
            &[dc.block, dc.block],
            dc.block,
            &draft,
            &[],
            false,
        );
        for j in 0..2 {
            assert_eq!(
                tensor(&gbl, &format!("s{j}_L3_kcache")).unwrap().0,
                SynDataType::Fp8_143
            );
            assert_eq!(
                tensor(&gbl, &format!("s{j}_L3_vcache")).unwrap().0,
                SynDataType::Uint8
            );
            assert_eq!(
                tensor(&gbl, &format!("s{j}_L3_vscale")).unwrap().0,
                SynDataType::Bf16
            );
            assert_eq!(
                tensor(&gbl, &format!("s{j}_D0_kcache")).unwrap().0,
                SynDataType::Bf16
            );
            assert_eq!(
                spec::lanes::spec_slot_bound(&format!("s{j}_L3_vscale")),
                Some((j, "L3_vscale"))
            );
        }

        // Policy pin: DFlash2 maps to KdChain and passes k8v4 / fp8 load checks.
        let sc = spec::SpecConfig {
            method: spec::SpecMethod::DFlash2 {
                draft_model: PathBuf::from("dflash2"),
            },
            draft_k: vec![7],
        };
        assert_eq!(decode_form(Some(&sc)).0, KvDecode::KdChain);
    }
}

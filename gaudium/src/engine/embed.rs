//! Gaudi 2 execution engine for Qwen3 / Qwen3-VL embedding models.
//!
//! Uses packed multi-sequence graphs (`gaudium_attn128_prep_pack` + `gaudium_attn_softmax_pack`)
//! for batches totaling up to `--embed-batch` tokens with zero persistent KV-cache HBM when
//! `--max-ctx <= --embed-batch`, and falls back seamlessly to chunked single-stream KV prefill
//! (`build_attn_tile_graph`) for long sequences (`--max-ctx > --embed-batch`).
//!
//! Final `output_norm.weight`, sequence pooling (`Last` / `Mean` / `Cls`), optional MRL
//! truncation (`dimensions`), and L2 normalization execute on host in `f64` precision after
//! D2H of only the required final hidden rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::packer::WeightPacker;
use super::qwen3::{
    append_attn_proj, append_post_and_mlp, build_embed_graph, is_generic_layer_weight,
    is_kv_tensor, is_weight_or_table, prefill, q3_align256, select_exact_bindings, KV_CHUNK,
    MIN_SHARED_WORKSPACE_BYTES,
};
use super::{EmbedOpts, EmbedReport, EngineConfig};
use crate::kernels::KernelEnv;
use crate::model_spec::{ModelFamily, ModelSpec, PoolingType};
use crate::safetensors::SafetensorsStore;
use crate::synapse::device::{HpuDevice, PinnedBuf};
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{align_up, HbmCat};

/// Default packed sequence batch budget in tokens.
pub const DEFAULT_EMBED_BATCH: u64 = 512;
/// Minimum packed bucket size (tokens).
pub const MIN_EMBED_BATCH: u64 = 64;
/// Maximum packed bucket size (tokens), matching softmax VLM `C <= 4096` staging limit.
pub const MAX_EMBED_BATCH: u64 = 4096;

const PACKED_ELFS: &[&str] = &[
    "GAUDIUM_A128PREPP_G8Q4_ELF",
    "GAUDIUM_ASOFTPACK_ELF",
    "GAUDIUM_A128COMB_PAIR_ELF",
    "GAUDIUM_A128COMB_ELF",
    "GAUDIUM_A128POST_G8Q4_ELF",
];

const LONG_KV_ELFS: &[&str] = &[
    "GAUDIUM_A128PREP_G8Q4_ELF",
    "GAUDIUM_ASOFTCX_ELF",
    "GAUDIUM_ASOFTC_ELF",
];

/// Validates and clamps an asked `--embed-batch` capacity to `[MIN_EMBED_BATCH, MAX_EMBED_BATCH]`,
/// aligned up to a multiple of `64`.
// TODO(rusty-bends-overhaul): prove normalized embed_batch stays in [64, 4096] and 64-aligned.
pub fn normalize_embed_batch(asked: u64) -> Result<u64, String> {
    if asked == 0 {
        return Ok(DEFAULT_EMBED_BATCH);
    }
    if !(MIN_EMBED_BATCH..=MAX_EMBED_BATCH).contains(&asked) {
        return Err(format!(
            "--embed-batch {asked} must be between {MIN_EMBED_BATCH} and {MAX_EMBED_BATCH}"
        ));
    }
    Ok(align_up(asked, 64))
}

/// Ordered bucket sizes `64, 128, 256, ... <= cap`, including `cap` itself.
pub fn pack_buckets(cap: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut b = MIN_EMBED_BATCH;
    while b <= cap {
        out.push(b);
        b *= 2;
    }
    if *out.last().unwrap_or(&0) != cap {
        out.push(cap);
    }
    out
}

/// Picks the smallest compiled bucket `>= total_tokens` (within `buckets`).
fn pick_bucket(buckets: &[u64], total_tokens: usize) -> Result<u64, String> {
    let want = total_tokens.max(1) as u64;
    buckets
        .iter()
        .copied()
        .find(|&b| b >= want)
        .ok_or_else(|| format!("packed batch size {total_tokens} exceeds max bucket"))
}

/// The rows a text of `len` tokens takes in a shared tile of `cap` rows, so that its vector has the bits it has
/// alone: the next power of two, or beyond 128 whole pieces of 128. In a tile the longest texts come first, so
/// every text starts at a multiple of its own size (or of 128). The sums over its keys are grouped by key: 64
/// lanes that a reduction adds in pairs of 1, 2, 4, 8, 16 and 32 apart, two such vectors interleaved for the
/// matrix engines, and pieces of 128. From such a start each group holds the keys it holds in a text alone.
// TODO(rusty-bends-overhaul): slots of falling size lie at multiples of their size, none is shorter than its text.
pub(crate) fn slot(len: usize, cap: usize) -> usize {
    let whole = if len <= 128 { len.next_power_of_two().max(8) } else { len.next_multiple_of(128) };
    whole.min(cap.max(len))
}

/// First-Fit Decreasing (FFD) bin packing of sequence indices `[0..lengths.len()]` with `len <= cap`.
///
/// Sequences exceeding `cap` are skipped here (handled by long-sequence chunked prefill).
// TODO(rusty-bends-overhaul): prove every emitted bin sums to <= cap and covers every idx with len <= cap once.
pub fn plan_packed_batches(lengths: &[usize], cap: usize) -> Vec<Vec<usize>> {
    let mut short: Vec<usize> = lengths
        .iter()
        .enumerate()
        .filter(|&(_, &l)| l > 0 && l <= cap)
        .map(|(i, _)| i)
        .collect();
    short.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]).then_with(|| a.cmp(&b)));

    let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
    for idx in short {
        let len = lengths[idx];
        if let Some((sum, bin)) = bins.iter_mut().find(|(s, _)| *s + len <= cap) {
            *sum += len;
            bin.push(idx);
        } else {
            bins.push((len, vec![idx]));
        }
    }
    bins.into_iter().map(|(_, b)| b).collect()
}

fn is_pack_loop_bound(name: &str) -> bool {
    matches!(
        name,
        "x_in" | "L_out" | "pos_ids" | "bounds" | "rope_c" | "rope_s" | "norm_ones"
    ) || is_generic_layer_weight(name)
}

/// Sequential 256-aligned offsets for all non-bound persistent tensors in [`build_embed_pack_layer_graph`].
// TODO(rusty-bends-overhaul): prove returned offsets are disjoint and total >= end of every tensor.
fn pack_scratch_layout(gb: &GraphBuilder) -> (BTreeMap<String, u64>, u64) {
    let mut map = BTreeMap::new();
    let mut off = 0u64;
    for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
        if is_pack_loop_bound(&name) {
            continue;
        }
        map.insert(name, off);
        off += align_up(bytes.max(256), 256);
    }
    (map, off)
}

/// Validates that `spec` is runnable by [`Qwen3EmbedEngine`] (`Qwen3` family, `DH=128`, dense `g8q4`).
pub fn validate_embed_spec(spec: &ModelSpec) -> Result<(), String> {
    validate_encoder_geometry(spec)?;
    if spec.fp8_weights {
        return Err("embedding engine supports BF16 / GGUF-dequantized weights only".into());
    }
    Ok(())
}

/// The embedding and image paths use the same Qwen3-VL text geometry.
/// Each backend resolves its own checkpoint precision.
pub(super) fn validate_encoder_geometry(spec: &ModelSpec) -> Result<(), String> {
    if spec.family != ModelFamily::Qwen3 {
        return Err(format!(
            "embedding engine supports Qwen3 / Qwen3-VL dense models only, got {:?}",
            spec.family
        ));
    }
    if spec.is_moe() || spec.n_linear_layers() > 0 {
        return Err("embedding engine supports dense attention Qwen3 models only".into());
    }
    if spec.head_dim != 128 || spec.n_heads != 32 || spec.n_kv_heads != 8 {
        return Err(format!(
            "embedding engine currently requires g8q4 geometry (head_dim=128, n_heads=32, n_kv_heads=8), got head_dim={}, n_heads={}, n_kv_heads={}",
            spec.head_dim, spec.n_heads, spec.n_kv_heads
        ));
    }
    Ok(())
}

/// Builds the generic single-layer packed embedding graph `g_qwen_embed_pack_T{b}` (`C = align_up(max(b, 256), 256)`).
pub fn build_embed_pack_layer_graph(
    spec: &ModelSpec,
    b: u64,
    lmax: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = nh / nkv;
    let r = gq * b;
    let c = q3_align256(b.max(256));
    let mut gb = GraphBuilder::new(format!("g_qwen_embed_pack_T{b}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    gb.set_fp8_weights(false);

    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[hid, b]);
    let pos_ids = gb.add_persistent_tensor("pos_ids", SynDataType::Int32, &[b]);
    let bounds = gb.add_persistent_tensor("bounds", SynDataType::Int32, &[2, b]);
    let rope_c = gb.add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);

    let (qg, k, v) = append_attn_proj(&mut gb, spec, x_in, None, "L_", b);
    let qn_w = gb.get_or_add_persistent_tensor("L_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("L_kn_w", SynDataType::Float, &[dh]);

    let qb = gb.add_intermediate("L_qb", SynDataType::Bf16, &[dh, r, nkv]);
    let kc = gb.add_persistent_tensor("L_kcache_p", SynDataType::Bf16, &[dh, c, nkv]);
    let vc = gb.add_persistent_tensor("L_vcache_p", SynDataType::Bf16, &[dh, c, nkv]);
    let coff_params = 0u32.to_le_bytes();
    gb.add_node(
        "gaudium_attn128_prep_pack",
        "L_attn128_prep_pack",
        &[qg, k, v, qn_w, kn_w, rope_c, rope_s, pos_ids],
        &[qb, kc, vc],
        &coff_params,
    );

    let scores = gb.add_persistent_tensor("L_scores", SynDataType::Float, &[c, r, nkv]);
    gb.op_batch_gemm("L_qk", qb, kc, scores, false, true);

    let pm = gb.add_persistent_tensor("L_P", SynDataType::Bf16, &[c, r, nkv]);
    let stats = gb.add_persistent_tensor("L_stats", SynDataType::Float, &[64, 2, r, nkv]);
    let sm_params: [u8; 16] = {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&(b as u32).to_le_bytes());
        p[4..8].copy_from_slice(&1u32.to_le_bytes());
        p[8..12].copy_from_slice(&0u32.to_le_bytes());
        p[12..16].copy_from_slice(&0u32.to_le_bytes());
        p
    };
    gb.add_node(
        "gaudium_attn_softmax_pack",
        "L_softmax_pack",
        &[scores, bounds],
        &[pm, stats],
        &sm_params,
    );

    let ao_part = gb.add_persistent_tensor("L_ao_part", SynDataType::Float, &[dh, r, nkv]);
    gb.op_batch_gemm("L_pv", pm, vc, ao_part, false, false);

    let ao = gb.add_intermediate("L_ao", SynDataType::Float, &[dh, r, nkv]);
    let comb_params: [u8; 8] = {
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&1u32.to_le_bytes());
        p[4..8].copy_from_slice(&2u32.to_le_bytes());
        p
    };
    gb.add_node(
        "gaudium_attn128_combine",
        "L_combine_pack",
        &[ao_part, stats],
        &[ao],
        &comb_params,
    );

    let core = gb.add_intermediate("L_core", SynDataType::Bf16, &[nh * dh, b]);
    gb.add_node("gaudium_attn128_post", "L_post_pack", &[ao, qg], &[core], &[]);

    let attn = super::qwen3::add_linear_bf16_interm(
        &mut gb,
        core,
        "L_W_o",
        nh * dh,
        hid,
        b,
        "L_attn",
    );
    let _ = append_post_and_mlp(&mut gb, spec, x_in, attn, "L_", b, false, None);
    gb
}

pub(crate) fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

fn read_final_norm_f32(
    model_dir: &Path,
    store: &SafetensorsStore,
    spec: &ModelSpec,
) -> Result<Vec<f32>, String> {
    if crate::gguf::looks_like_gguf(model_dir) {
        return crate::gguf::qwen3::read_output_norm_f32(model_dir);
    }
    let name = format!("{}norm.weight", spec.text_prefix);
    let meta = store
        .get(&name)
        .map_err(|e| format!("missing final norm '{name}': {e}"))?;
    let bytes = store
        .tensor_data(&name)
        .map_err(|e| format!("read '{name}': {e}"))?;
    let out: Vec<f32> = match meta.dtype.as_str() {
        "F32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
            .collect(),
        other => return Err(format!("unsupported dtype '{other}' for '{name}'")),
    };
    if out.len() != spec.hidden as usize {
        return Err(format!(
            "final norm '{name}' length {} != hidden {}",
            out.len(),
            spec.hidden
        ));
    }
    Ok(out)
}

/// Applies exact `f64` RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`) to `raw_hidden` into `normed_out`.
pub fn rmsnorm_row_f64(
    raw_hidden: &[f64],
    norm_w: &[f32],
    rms_eps: f64,
    norm_plus1: bool,
    normed_out: &mut [f64],
) -> Result<(), String> {
    let hid = raw_hidden.len();
    if hid == 0 || norm_w.len() != hid || normed_out.len() != hid {
        return Err(format!(
            "host RMSNorm shape mismatch: hidden={hid}, norm_w={}, out={}",
            norm_w.len(),
            normed_out.len()
        ));
    }
    let mut sum_sq = 0.0f64;
    for &x in raw_hidden {
        if !x.is_finite() {
            return Err("non-finite hidden state returned by embedding model".into());
        }
        sum_sq += x * x;
    }
    let inv = 1.0f64 / (sum_sq / (hid as f64) + rms_eps).sqrt();

    for i in 0..hid {
        let w = if norm_plus1 {
            1.0f64 + (norm_w[i] as f64)
        } else {
            norm_w[i] as f64
        };
        let v = (raw_hidden[i] * inv) * w;
        if !v.is_finite() {
            return Err("non-finite value after embedding RMSNorm".into());
        }
        normed_out[i] = v;
    }
    Ok(())
}

/// Applies optional MRL truncation `dims` and optional L2 normalization to an RMSNormed row.
pub fn finalize_embedding_row(
    normed: &[f64],
    dims: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, String> {
    let hid = normed.len();
    if hid == 0 {
        return Err("empty normalized embedding vector".into());
    }
    let keep = match dims {
        Some(d) => {
            if d == 0 || d > hid {
                return Err(format!(
                    "dimensions={d} out of supported range 1..={hid}"
                ));
            }
            d
        }
        None => hid,
    };

    let scale = if normalize {
        let mut norm_sq = 0.0f64;
        for &v in &normed[..keep] {
            if !v.is_finite() {
                return Err("non-finite value in embedding output".into());
            }
            norm_sq += v * v;
        }
        let l2 = norm_sq.sqrt();
        if l2 > 0.0 && l2.is_finite() {
            1.0f64 / l2
        } else {
            return Err("zero or non-finite L2 norm in embedding output".into());
        }
    } else {
        for &v in &normed[..keep] {
            if !v.is_finite() {
                return Err("non-finite value in embedding output".into());
            }
        }
        1.0f64
    };
    Ok(normed[..keep].iter().map(|&v| (v * scale) as f32).collect())
}

/// Applies exact `f64` RMSNorm with `norm_w`, optional MRL truncation `dims`, and optional L2
/// normalization, verifying zero non-finite values.
pub fn host_postprocess_row(
    pooled_hidden: &[f64],
    norm_w: &[f32],
    rms_eps: f64,
    norm_plus1: bool,
    dims: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, String> {
    let mut normed = vec![0.0f64; pooled_hidden.len()];
    rmsnorm_row_f64(pooled_hidden, norm_w, rms_eps, norm_plus1, &mut normed)?;
    finalize_embedding_row(&normed, dims, normalize)
}

/// Pools per-token raw BF16 rows using `PoolingType::Mean` (applying `output_norm` before averaging),
/// then truncates and L2-normalizes.
fn mean_pool_bf16_rows(
    raw: &[u8],
    start: usize,
    end: usize,
    norm_w: &[f32],
    rms_eps: f64,
    norm_plus1: bool,
    dims: Option<usize>,
    normalize: bool,
) -> Result<Vec<f32>, String> {
    let hid = norm_w.len();
    let row_bytes = hid * 2;
    let mut tok_f64 = vec![0.0f64; hid];
    let mut tok_normed = vec![0.0f64; hid];
    let mut mean_f64 = vec![0.0f64; hid];
    for t in start..end {
        let row_off = t * row_bytes;
        for (c, ch) in raw[row_off..row_off + row_bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
        {
            tok_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
        }
        rmsnorm_row_f64(&tok_f64, norm_w, rms_eps, norm_plus1, &mut tok_normed)?;
        for (acc, &v) in mean_f64.iter_mut().zip(&tok_normed) {
            *acc += v;
        }
    }
    let cnt = (end - start) as f64;
    for v in &mut mean_f64 {
        *v /= cnt;
    }
    finalize_embedding_row(&mean_f64, dims, normalize)
}

/// Refuses inputs or options no embedding request can have on a model of `hidden` channels.
// TODO(rusty-bends-overhaul): an admitted input has 1 to `max_ctx` ids, all in the vocabulary.
pub(crate) fn check_inputs(inputs: &[Vec<i32>], opts: &EmbedOpts, vocab: u64, hidden: u64, max_ctx: u64) -> Result<(), String> {
    for (i, seq) in inputs.iter().enumerate() {
        if seq.is_empty() {
            return Err(format!("embedding input[{i}] must contain at least 1 token"));
        }
        if seq.len() as u64 > max_ctx {
            return Err(format!(
                "request ({} tokens) exceeds the available context size ({max_ctx} tokens), try increasing it",
                seq.len()
            ));
        }
        if let Some(id) = seq.iter().find(|&&id| id < 0 || id as u64 >= vocab) {
            return Err(format!("token id {id} out of vocabulary range [0, {vocab})"));
        }
    }
    match opts.dimensions {
        Some(d) if d == 0 || d as u64 > hidden => Err(format!("dimensions={d} out of supported range 1..={hidden}")),
        _ => Ok(()),
    }
}

/// What a request that was stopped before its last launch answers.
pub(crate) const CANCELLED: &str = "embedding request cancelled";

/// The inputs of a tile of `b` rows with these texts, one behind the other, each on `rows(its length)` rows.
/// Returns the rows of every text.
pub(crate) fn fill_packed_metadata(
    seqs: &[&[i32]],
    rows: impl Fn(usize) -> usize,
    b: usize,
    ids_out: &mut [u8],
    pos_out: &mut [u8],
    bounds_out: &mut [u8],
) -> Vec<(usize, usize)> {
    ids_out.fill(0);
    pos_out.fill(0);
    bounds_out.fill(0);
    // Padding rows must still have a non-empty valid span [0, 1) so attn128_combine's
    // unguarded v_reciprocal_f32(sums[r]) never emits inf/NaN into subsequent layers.
    for t in 0..b {
        bounds_out[t * 8 + 4..t * 8 + 8].copy_from_slice(&1i32.to_le_bytes());
    }
    let mut spans = Vec::with_capacity(seqs.len());
    let mut offset = 0usize;
    for seq in seqs {
        let start = offset;
        for (pos, &tok) in seq.iter().enumerate() {
            let t = offset + pos;
            debug_assert!(t < b);
            ids_out[t * 4..(t + 1) * 4].copy_from_slice(&tok.to_le_bytes());
            pos_out[t * 4..(t + 1) * 4].copy_from_slice(&(pos as i32).to_le_bytes());
            let b_off = t * 8;
            bounds_out[b_off..b_off + 4].copy_from_slice(&(start as i32).to_le_bytes());
            bounds_out[b_off + 4..b_off + 8].copy_from_slice(&((t + 1) as i32).to_le_bytes());
        }
        offset += rows(seq.len());
        spans.push((start, start + seq.len()));
    }
    spans
}

fn open_cache(cfg: &EngineConfig, offcard: bool) -> RecipeCache {
    if cfg.no_cache {
        RecipeCache::disabled()
    } else if let Some(dir) = &cfg.cache_dir {
        RecipeCache::at_dir(dir)
    } else {
        RecipeCache::from_env()
    }
    .for_offcard_build(offcard)
}

fn required_elf_list(has_long_kv: bool) -> Vec<&'static str> {
    let mut vars = PACKED_ELFS.to_vec();
    if has_long_kv {
        vars.extend_from_slice(LONG_KV_ELFS);
    }
    vars
}

fn collect_weight_specs(
    spec: &ModelSpec,
    embed_gb: &GraphBuilder,
    pack_gb: &GraphBuilder,
) -> BTreeMap<String, u64> {
    let mut specs = BTreeMap::new();
    for gb in [embed_gb, pack_gb] {
        for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
            let sz = q3_align256(bytes);
            if let Some(sfx) = name.strip_prefix("L_") {
                if is_generic_layer_weight(&name) {
                    for l in 0..spec.n_layers {
                        specs.insert(format!("L{l}_{sfx}"), sz);
                    }
                }
            } else if is_weight_or_table(&name) {
                specs.insert(name, sz);
            }
        }
    }
    specs
}

fn make_base_pool(
    weights_addr: &BTreeMap<String, u64>,
    x_a: u64,
    pos_ids: u64,
    bounds: u64,
    rope_c: u64,
    rope_s: u64,
) -> BTreeMap<String, u64> {
    let mut pool = BTreeMap::new();
    pool.insert("x_in".into(), x_a);
    pool.insert("pos_ids".into(), pos_ids);
    pool.insert("bounds".into(), bounds);
    pool.insert("rope_c".into(), rope_c);
    pool.insert("rope_s".into(), rope_s);
    if let Some(&ones) = weights_addr.get("norm_ones") {
        pool.insert("norm_ones".into(), ones);
    }
    pool
}

/// Gaudi 2 execution engine for dense Qwen3 / Qwen3-VL embedding models.
pub struct Qwen3EmbedEngine {
    spec: ModelSpec,
    max_ctx: u64,
    embed_batch: u64,
    default_pooling: PoolingType,
    buckets: Vec<u64>,
    t_tile: u64,
    output_norm_f32: Vec<f32>,
    embed_recipes: BTreeMap<u64, CompiledRecipe>,
    pack_recipes: BTreeMap<u64, CompiledRecipe>,
    pack_layouts: BTreeMap<u64, BTreeMap<String, u64>>,
    long_tile_recipes: BTreeMap<(u64, u64), CompiledRecipe>,
    long_tile_layouts: BTreeMap<(u64, u64), BTreeMap<String, u64>>,
    weights_addr: BTreeMap<String, u64>,
    kv_addr: BTreeMap<String, u64>,
    x_a: u64,
    x_b: u64,
    d_ids: u64,
    d_pos_ids: u64,
    d_bounds: u64,
    d_cursor: u64,
    scratch_base: u64,
    stage_io: PinnedBuf,
    hbm_bytes: [u64; 5],
    dev: HpuDevice,
    live: Arc<crate::live_report::LiveReporter>,
}

// SAFETY: `HpuDevice`, `CompiledRecipe`, and `PinnedBuf` are exclusively owned by this engine
// instance and never shared across threads concurrently without exclusive `&mut self` access.
unsafe impl Send for Qwen3EmbedEngine {}

impl Qwen3EmbedEngine {
    /// Loads the embedding checkpoint on Gaudi 2, compiles/loads recipes, uploads trunk weights
    /// (excluding `lm_head` and `w_final`), and allocates optional long-sequence KV caches.
    pub fn load(cfg: &EngineConfig) -> Result<Self, String> {
        super::fp8_graph::require_bf16(cfg, "embedding")?;
        let t_start = Instant::now();
        let mt = crate::model_text::ModelText::open(&cfg.model_dir)?;
        let spec = mt.spec()?;
        validate_embed_spec(&spec)?;
        crate::nic::options::untapped_reason(
            "embedding",
            "embedding models have no decode steps",
        )?;

        let embed_batch = normalize_embed_batch(cfg.embed_batch)?;
        let default_pooling = cfg.embed_pooling.unwrap_or(spec.pooling);
        let max_ctx = if cfg.max_ctx > embed_batch {
            align_up(cfg.max_ctx, KV_CHUNK)
        } else {
            cfg.max_ctx.max(MIN_EMBED_BATCH)
        };
        let has_long_kv = max_ctx > embed_batch;
        let max_chunks = if has_long_kv { max_ctx / KV_CHUNK } else { 0 };
        let lmax = if has_long_kv {
            max_ctx
        } else {
            align_up(embed_batch.max(max_ctx), 256)
        };
        let buckets = pack_buckets(embed_batch);
        let t_tile = prefill::TILE_MAX;

        let store = super::qwen3::open_weights(&cfg.model_dir, None, cfg.verbose)?;
        let output_norm_f32 = read_final_norm_f32(&cfg.model_dir, &store, &spec)?;

        let pf_opts = prefill::PrefillOpts::default();
        let pf_form = prefill::TileForm::resolve(&pf_opts, &spec);

        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let elf_vars = required_elf_list(has_long_kv);
        let elf_hashes = kenv.fingerprint_hashes(&elf_vars)?;
        let elf_tile = if has_long_kv {
            kenv.fingerprint_hashes(&pf_form.extra_elfs(&spec))?
        } else {
            Vec::new()
        };

        let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        let dev = HpuDevice::open_gaudi2_with_teardown(Arc::clone(&api), cfg.teardown_err.clone())
            .map_err(|e| format!("open Gaudi 2 device: {e}"))?;
        let live = crate::live_report::LiveReporter::for_device(Some(&dev), &cfg.model_dir);
        let cache = open_cache(cfg, false);

        if cfg.verbose {
            eprintln!(
                "[gaudium] embed load: max_ctx={max_ctx} embed_batch={embed_batch} buckets={buckets:?} pooling={} long_kv={has_long_kv}",
                default_pooling.as_str()
            );
        }

        let mut embed_recipes = BTreeMap::new();
        let mut pack_recipes = BTreeMap::new();
        let mut pack_layouts = BTreeMap::new();
        let mut max_scratch = 0u64;
        let mut max_ws = MIN_SHARED_WORKSPACE_BYTES;

        let mut need_embed: BTreeSet<u64> = buckets.iter().copied().collect();
        if has_long_kv {
            need_embed.insert(t_tile);
        }
        for b in need_embed {
            let gb = build_embed_graph(&spec, b);
            let r = gb
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile embed T={b}: {e}"))?;
            max_ws = max_ws.max(r.ws_size);
            embed_recipes.insert(b, r);
        }
        for &b in &buckets {
            let gb = build_embed_pack_layer_graph(&spec, b, lmax, &elf_hashes);
            let (layout, sbytes) = pack_scratch_layout(&gb);
            max_scratch = max_scratch.max(sbytes);
            let r = gb
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile embed_pack T={b}: {e}"))?;
            max_ws = max_ws.max(r.ws_size);
            pack_layouts.insert(b, layout);
            pack_recipes.insert(b, r);
        }

        let mut long_tile_recipes = BTreeMap::new();
        let mut long_tile_layouts = BTreeMap::new();
        let mut tile_sample_gb = None;
        if has_long_kv {
            for nch in 1..=max_chunks {
                let gb = prefill::build_attn_tile_graph(
                    &spec,
                    t_tile,
                    lmax,
                    nch,
                    &pf_form,
                    &elf_hashes,
                    &elf_tile,
                );
                let (layout, sbytes) = prefill::scratch_layout(&gb);
                max_scratch = max_scratch.max(sbytes);
                let r = gb
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile long embed tile T={t_tile} C={nch}: {e}"))?;
                max_ws = max_ws.max(r.ws_size);
                long_tile_layouts.insert((t_tile, nch), layout);
                long_tile_recipes.insert((t_tile, nch), r);
                if tile_sample_gb.is_none() {
                    tile_sample_gb = Some(gb);
                }
            }
        }

        // Plan HBM categories up front
        let sample_embed = build_embed_graph(&spec, *buckets.last().unwrap_or(&DEFAULT_EMBED_BATCH));
        let sample_pack = build_embed_pack_layer_graph(
            &spec,
            *buckets.last().unwrap_or(&DEFAULT_EMBED_BATCH),
            lmax,
            &[],
        );
        let weight_specs = collect_weight_specs(&spec, &sample_embed, &sample_pack);
        let weight_bytes: u64 = weight_specs.values().sum();

        let mut kv_specs = BTreeMap::new();
        if let Some(tgb) = tile_sample_gb.as_ref() {
            for (name, _dt, dims, bytes) in tgb.persistent_tensor_specs() {
                if let Some(sfx) = name.strip_prefix("L_") {
                    if is_kv_tensor(&name) {
                        let per_chunk = bytes / dims[2] * spec.n_kv_heads;
                        let total_sz = q3_align256(per_chunk * max_chunks);
                        for l in 0..spec.n_layers {
                            kv_specs.insert(format!("L{l}_{sfx}"), total_sz);
                        }
                    }
                }
            }
        }
        let kv_bytes: u64 = kv_specs.values().sum();

        let max_t = embed_batch.max(if has_long_kv { t_tile } else { 0 });
        let act_x_bytes = q3_align256(spec.hidden * max_t * 2);
        let ids_bytes = q3_align256(max_t * 4);
        let pos_bytes = q3_align256(embed_batch * 4);
        let bounds_bytes = q3_align256(2 * embed_batch * 4);
        let cursor_bytes = q3_align256(8);
        let scratch_region_bytes = q3_align256(max_scratch.max(256));
        let io_scratch_total =
            act_x_bytes * 2 + ids_bytes + pos_bytes + bounds_bytes + cursor_bytes + scratch_region_bytes;
        let ws_bytes = q3_align256(max_ws);

        let planned_total = weight_bytes + kv_bytes + io_scratch_total + ws_bytes;
        let mem_report = {
            use crate::engine::mem_report::{qwen3_weight_part, MemReport};
            let mut r = MemReport::new();
            r.add_classified_map(HbmCat::CatWeights, &weight_specs, qwen3_weight_part);
            for (name, &bytes) in &kv_specs {
                r.add(HbmCat::CatKv, "kv-cache", name, align_up(bytes.max(256), 256));
            }
            r.add(HbmCat::CatScratch, "activations", "x_a", act_x_bytes);
            r.add(HbmCat::CatScratch, "activations", "x_b", act_x_bytes);
            r.add(HbmCat::CatScratch, "activations", "ids", ids_bytes);
            r.add(HbmCat::CatScratch, "activations", "pos_ids", pos_bytes);
            r.add(HbmCat::CatScratch, "activations", "bounds", bounds_bytes);
            r.add(HbmCat::CatScratch, "activations", "cursor", cursor_bytes);
            r.add(HbmCat::CatScratch, "scratch", "op_scratch", scratch_region_bytes);
            r.add(HbmCat::CatOther, "workspace", "shared_workspace", ws_bytes);
            r
        };
        let mem_report_ok = mem_report.matches_plan(planned_total);
        if cfg.verbose && mem_report_ok {
            mem_report.log_plan();
        }
        dev.check_plan_fits(planned_total, 256 * 1024 * 1024)
            .map_err(|e| format!("HBM check failed ({planned_total} B planned): {e}"))?;

        live.set_phase("loading", "uploading embedding weights");
        if mem_report_ok {
            mem_report.publish_live(&live);
        }

        let mut dev = dev;
        let mut w_arena = dev
            .alloc_arena(weight_bytes.max(256), HbmCat::CatWeights, "embed_weights")
            .map_err(|e| format!("alloc embed weights HBM: {e}"))?;
        let mut weights_addr = BTreeMap::new();
        for (name, sz) in &weight_specs {
            let (addr, _) = w_arena
                .suballoc(*sz, 256)
                .map_err(|e| format!("suballoc weight {name}: {e}"))?;
            weights_addr.insert(name.clone(), addr);
        }

        let mut kv_addr = BTreeMap::new();
        if kv_bytes > 0 {
            let mut kv_arena = dev
                .alloc_arena(kv_bytes, HbmCat::CatKv, "embed_long_kv")
                .map_err(|e| format!("alloc embed KV HBM: {e}"))?;
            for (name, sz) in &kv_specs {
                let (addr, _) = kv_arena
                    .suballoc(*sz, 256)
                    .map_err(|e| format!("suballoc kv {name}: {e}"))?;
                kv_addr.insert(name.clone(), addr);
                dev.zero_hbm_compute(addr, *sz)
                    .map_err(|e| format!("zero kv {name}: {e}"))?;
            }
        }

        let mut s_arena = dev
            .alloc_arena(io_scratch_total, HbmCat::CatScratch, "embed_scratch")
            .map_err(|e| format!("alloc embed scratch HBM: {e}"))?;
        let x_a = s_arena.suballoc(act_x_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let x_b = s_arena.suballoc(act_x_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let d_ids = s_arena.suballoc(ids_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let d_pos_ids = s_arena.suballoc(pos_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let d_bounds = s_arena.suballoc(bounds_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let d_cursor = s_arena.suballoc(cursor_bytes, 256).map_err(|e| format!("{e}"))?.0;
        let scratch_base = s_arena
            .suballoc(scratch_region_bytes, 256)
            .map_err(|e| format!("{e}"))?
            .0;

        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal embed device workspace: {e}"))?;

        for r in embed_recipes
            .values_mut()
            .chain(pack_recipes.values_mut())
            .chain(long_tile_recipes.values_mut())
        {
            r.bind_shared_workspace(&dev)
                .map_err(|e| format!("bind workspace {}: {e}", r.name))?;
        }

        // Upload weights + RoPE tables via H2dStreamer
        let packer = WeightPacker::new(&store, &spec);
        let (rope_c_bytes, rope_s_bytes) = packer.build_rope_tables(lmax as usize);
        let mut up = crate::synapse::upload::H2dStreamer::new(
            &dev,
            crate::synapse::upload::RING_BUFS,
            crate::synapse::upload::RING_BUF_BYTES,
            crate::synapse::upload::H2dStreamer::default_threads(),
        )
        .map_err(|e| format!("init embed H2dStreamer: {e}"))?;

        for (name, &addr) in &weights_addr {
            let expected = weight_specs[name];
            if name == "rope_c" {
                if rope_c_bytes.len() as u64 > expected {
                    return Err("rope_c size exceeds HBM slot".into());
                }
                up.put(&rope_c_bytes, addr)
                    .map_err(|e| format!("upload rope_c: {e}"))?;
                continue;
            }
            if name == "rope_s" {
                if rope_s_bytes.len() as u64 > expected {
                    return Err("rope_s size exceeds HBM slot".into());
                }
                up.put(&rope_s_bytes, addr)
                    .map_err(|e| format!("upload rope_s: {e}"))?;
                continue;
            }
            if let Some(parts) = packer.concat_parts(name)? {
                let mut at = addr;
                for part in parts {
                    up.put(part, at)
                        .map_err(|e| format!("upload weight '{name}' part: {e}"))?;
                    at += part.len() as u64;
                }
                continue;
            }
            let data = packer.pack_weight(name)?;
            if data.len() as u64 > expected {
                return Err(format!(
                    "weight '{name}' packed size {} > slot {expected}",
                    data.len()
                ));
            }
            up.put(&data, addr)
                .map_err(|e| format!("upload weight '{name}': {e}"))?;
        }
        up.finish()
            .map_err(|e| format!("finish embed weight upload: {e}"))?;

        // Sync KV zeroing stream if active
        if kv_bytes > 0 {
            // SAFETY: compute stream belongs to `dev`.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync embed KV zeroing: {e}"))?;
        }

        let hidden_row_bytes = (spec.hidden as usize) * 2;
        let stage_io_bytes = (max_t as usize)
            .saturating_mul(hidden_row_bytes)
            .max((embed_batch as usize) * 16 + 256)
            .max(16 * 1024);
        let stage_io = dev
            .alloc_pinned(stage_io_bytes)
            .map_err(|e| format!("alloc embed pinned stage buffer: {e}"))?;

        let hbm_bytes = [weight_bytes, kv_bytes, 0, io_scratch_total, ws_bytes];
        if cfg.verbose {
            eprintln!(
                "[gaudium] embed ready in {:.2}s | HBM weights={:.2} GiB kv={:.2} GiB scratch={:.2} MiB ws={:.2} MiB",
                t_start.elapsed().as_secs_f64(),
                weight_bytes as f64 / (1u64 << 30) as f64,
                kv_bytes as f64 / (1u64 << 30) as f64,
                io_scratch_total as f64 / (1u64 << 20) as f64,
                ws_bytes as f64 / (1u64 << 20) as f64,
            );
        }

        live.set_phase("idle", "embeddings ready");
        Ok(Self {
            spec,
            max_ctx,
            embed_batch,
            default_pooling,
            buckets,
            t_tile,
            output_norm_f32,
            embed_recipes,
            pack_recipes,
            pack_layouts,
            long_tile_recipes,
            long_tile_layouts,
            weights_addr,
            kv_addr,
            x_a,
            x_b,
            d_ids,
            d_pos_ids,
            d_bounds,
            d_cursor,
            scratch_base,
            stage_io,
            hbm_bytes,
            dev,
            live,
        })
    }

    /// Pre-compiles packed and long-sequence recipes into the cache without opening `/dev/accel`.
    pub fn build_cache(cfg: &EngineConfig) -> Result<(), String> {
        let t_start = Instant::now();
        let mt = crate::model_text::ModelText::open(&cfg.model_dir)?;
        let spec = mt.spec()?;
        validate_embed_spec(&spec)?;

        let embed_batch = normalize_embed_batch(cfg.embed_batch)?;
        let max_ctx = if cfg.max_ctx > embed_batch {
            align_up(cfg.max_ctx, KV_CHUNK)
        } else {
            cfg.max_ctx.max(MIN_EMBED_BATCH)
        };
        let has_long_kv = max_ctx > embed_batch;
        let max_chunks = if has_long_kv { max_ctx / KV_CHUNK } else { 0 };
        let lmax = if has_long_kv {
            max_ctx
        } else {
            align_up(embed_batch.max(max_ctx), 256)
        };
        let buckets = pack_buckets(embed_batch);
        let t_tile = prefill::TILE_MAX;
        let pf_form = prefill::TileForm::resolve(&prefill::PrefillOpts::default(), &spec);

        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let elf_vars = required_elf_list(has_long_kv);
        let elf_hashes = kenv.fingerprint_hashes(&elf_vars)?;
        let elf_tile = if has_long_kv {
            kenv.fingerprint_hashes(&pf_form.extra_elfs(&spec))?
        } else {
            Vec::new()
        };

        let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        let st = unsafe { (api.syn_initialize)() };
        if st != 0 {
            return Err(format!("synInitialize failed with status {st}"));
        }
        let cache = open_cache(cfg, true);
        let mut counts = [0usize; 2];

        let res: Result<(), String> = (|| {
            let mut note = |r: CompiledRecipe| {
                counts[usize::from(r.from_cache)] += 1;
            };
            let mut need_embed: BTreeSet<u64> = buckets.iter().copied().collect();
            if has_long_kv {
                need_embed.insert(t_tile);
            }
            for b in need_embed {
                let r = build_embed_graph(&spec, b)
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile embed T={b}: {e}"))?;
                note(r);
            }
            for &b in &buckets {
                let r = build_embed_pack_layer_graph(&spec, b, lmax, &elf_hashes)
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile embed_pack T={b}: {e}"))?;
                note(r);
            }
            if has_long_kv {
                for nch in 1..=max_chunks {
                    let r = prefill::build_attn_tile_graph(
                        &spec,
                        t_tile,
                        lmax,
                        nch,
                        &pf_form,
                        &elf_hashes,
                        &elf_tile,
                    )
                    .compile(Arc::clone(&api), &cache, &driver_version)
                    .map_err(|e| format!("compile long embed tile T={t_tile} C={nch}: {e}"))?;
                    note(r);
                }
            }
            Ok(())
        })();

        // SAFETY: every compiled recipe was dropped before synDestroy.
        unsafe { (api.syn_destroy)() };
        res?;
        eprintln!(
            "[gaudium] embed build-cache done in {:.2}s ({} compiled, {} cached; buckets={buckets:?} max_ctx={max_ctx})",
            t_start.elapsed().as_secs_f64(),
            counts[0],
            counts[1],
        );
        Ok(())
    }

    fn final_hidden_addr(&self) -> u64 {
        if self.spec.n_layers % 2 == 0 {
            self.x_a
        } else {
            self.x_b
        }
    }

    fn sync_compute(&self, what: &str) -> Result<(), String> {
        // SAFETY: compute stream belongs to `self.dev`.
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("{what}: {e}"))
    }

    fn run_packed_bin(
        &mut self,
        seqs: &[&[i32]],
        pooling: PoolingType,
        dims: Option<usize>,
        normalize: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<Vec<f32>>, String> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CANCELLED.into());
        }
        let total_tokens: usize = seqs.iter().map(|s| s.len()).sum();
        let b = pick_bucket(&self.buckets, total_tokens)? as usize;

        let ids_bytes = b * 4;
        let pos_off = align_up(ids_bytes as u64, 64) as usize;
        let bounds_off = pos_off + align_up(ids_bytes as u64, 64) as usize;
        let bounds_bytes = b * 8;
        let mut ids_tmp = vec![0u8; ids_bytes];
        let mut pos_tmp = vec![0u8; ids_bytes];
        let mut bounds_tmp = vec![0u8; bounds_bytes];
        let spans = fill_packed_metadata(seqs, |n| n, b, &mut ids_tmp, &mut pos_tmp, &mut bounds_tmp);

        let buf = self.stage_io.as_mut_slice();
        buf[0..ids_bytes].copy_from_slice(&ids_tmp);
        buf[pos_off..pos_off + ids_bytes].copy_from_slice(&pos_tmp);
        buf[bounds_off..bounds_off + bounds_bytes].copy_from_slice(&bounds_tmp);
        self.dev
            .copy_h2d_pinned_batch_sync(
                &self.stage_io,
                &[
                    (0, ids_bytes, self.d_ids),
                    (pos_off, ids_bytes, self.d_pos_ids),
                    (bounds_off, bounds_bytes, self.d_bounds),
                ],
            )
            .map_err(|e| format!("embed packed H2D: {e}"))?;

        let embed_recipe = &self.embed_recipes[&(b as u64)];
        let mut emb_pool = BTreeMap::new();
        emb_pool.insert("embed_table".into(), self.weights_addr["embed_table"]);
        emb_pool.insert("ids".into(), self.d_ids);
        emb_pool.insert("x0".into(), self.x_a);
        let emb_exact = select_exact_bindings(embed_recipe, &emb_pool)?;
        embed_recipe
            .launch_checked(&self.dev, &emb_exact)
            .map_err(|e| format!("launch embed T={b}: {e}"))?;

        let pack_recipe = &self.pack_recipes[&(b as u64)];
        let mut base_pool = make_base_pool(
            &self.weights_addr,
            self.x_a,
            self.d_pos_ids,
            self.d_bounds,
            self.weights_addr["rope_c"],
            self.weights_addr["rope_s"],
        );
        for (name, &off) in &self.pack_layouts[&(b as u64)] {
            base_pool.insert(name.clone(), self.scratch_base + off);
        }

        for l in 0..self.spec.n_layers {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                self.sync_compute("drain before cancel")?;
                return Err(CANCELLED.into());
            }
            let (xin, xout) = if l % 2 == 0 {
                (self.x_a, self.x_b)
            } else {
                (self.x_b, self.x_a)
            };
            base_pool.insert("x_in".into(), xin);
            base_pool.insert("L_out".into(), xout);
            for sfx in [
                "w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate",
                "W_up", "W_down",
            ] {
                let real = format!("L{l}_{sfx}");
                base_pool.insert(format!("L_{sfx}"), self.weights_addr[&real]);
            }
            let exact = select_exact_bindings(pack_recipe, &base_pool)?;
            pack_recipe
                .launch_checked(&self.dev, &exact)
                .map_err(|e| format!("launch embed_pack T={b} layer {l}: {e}"))?;
        }
        self.sync_compute("sync embed packed compute")?;

        let hid = self.spec.hidden as usize;
        let total_bytes = total_tokens * hid * 2;
        self.dev
            .copy_d2h_pinned_sync(self.final_hidden_addr(), &mut self.stage_io, total_bytes)
            .map_err(|e| format!("embed packed D2H: {e}"))?;

        let raw = &self.stage_io.as_slice()[..total_bytes];
        let mut hidden_f64 = vec![0.0f64; hid];
        let mut results = Vec::with_capacity(seqs.len());
        for (start, end) in spans {
            let emb = match pooling {
                PoolingType::Last => {
                    let row_off = (end - 1) * hid * 2;
                    for (c, ch) in raw[row_off..row_off + hid * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        hidden_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
                    }
                    host_postprocess_row(
                        &hidden_f64,
                        &self.output_norm_f32,
                        self.spec.rms_eps,
                        self.spec.norm_plus1,
                        dims,
                        normalize,
                    )?
                }
                PoolingType::Cls => {
                    let row_off = start * hid * 2;
                    for (c, ch) in raw[row_off..row_off + hid * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        hidden_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
                    }
                    host_postprocess_row(
                        &hidden_f64,
                        &self.output_norm_f32,
                        self.spec.rms_eps,
                        self.spec.norm_plus1,
                        dims,
                        normalize,
                    )?
                }
                PoolingType::Mean => mean_pool_bf16_rows(
                    raw,
                    start,
                    end,
                    &self.output_norm_f32,
                    self.spec.rms_eps,
                    self.spec.norm_plus1,
                    dims,
                    normalize,
                )?,
            };
            results.push(emb);
        }
        Ok(results)
    }

    fn run_long_sequence(
        &mut self,
        toks: &[i32],
        completed: usize,
        pooling: PoolingType,
        dims: Option<usize>,
        normalize: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<f32>, usize), String> {
        let t_tile = self.t_tile as usize;
        let hid = self.spec.hidden as usize;
        let mut pooled_f64 = vec![0.0f64; hid];
        let mut tok_f64 = vec![0.0f64; hid];
        let mut tok_normed = vec![0.0f64; hid];
        let mut tiles = 0usize;
        let total_len = toks.len();

        for (tile_idx, chunk) in toks.chunks(t_tile).enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(CANCELLED.into());
            }
            tiles += 1;
            let pos = tile_idx * t_tile;
            let valid = chunk.len();
            let end = pos + valid;
            let nch = (end as u64).div_ceil(KV_CHUNK).max(1);
            debug_assert!(
                pos + t_tile <= (nch * KV_CHUNK) as usize && pos + t_tile <= self.max_ctx as usize
            );

            let ids_bytes = t_tile * 4;
            let cur_off = align_up(ids_bytes as u64, 64) as usize;
            let buf = self.stage_io.as_mut_slice();
            buf[0..ids_bytes].fill(0);
            for (i, &id) in chunk.iter().enumerate() {
                buf[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
            }
            buf[cur_off..cur_off + 4].copy_from_slice(&(pos as i32).to_le_bytes());
            buf[cur_off + 4..cur_off + 8].copy_from_slice(&0i32.to_le_bytes());
            self.dev
                .copy_h2d_pinned_batch_sync(
                    &self.stage_io,
                    &[(0, ids_bytes, self.d_ids), (cur_off, 8, self.d_cursor)],
                )
                .map_err(|e| format!("embed long tile H2D: {e}"))?;

            let embed_recipe = &self.embed_recipes[&(t_tile as u64)];
            let mut emb_pool = BTreeMap::new();
            emb_pool.insert("embed_table".into(), self.weights_addr["embed_table"]);
            emb_pool.insert("ids".into(), self.d_ids);
            emb_pool.insert("x0".into(), self.x_a);
            let emb_exact = select_exact_bindings(embed_recipe, &emb_pool)?;
            embed_recipe
                .launch_checked(&self.dev, &emb_exact)
                .map_err(|e| format!("launch long embed T={t_tile}: {e}"))?;

            let key = (t_tile as u64, nch);
            let tile_recipe = &self.long_tile_recipes[&key];
            let mut apool = BTreeMap::new();
            for (name, &off) in &self.long_tile_layouts[&key] {
                apool.insert(name.clone(), self.scratch_base + off);
            }
            apool.insert("cursor".into(), self.d_cursor);
            apool.insert("rope_c".into(), self.weights_addr["rope_c"]);
            apool.insert("rope_s".into(), self.weights_addr["rope_s"]);
            if let Some(&ones) = self.weights_addr.get("norm_ones") {
                apool.insert("norm_ones".into(), ones);
            }

            for l in 0..self.spec.n_layers {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    self.sync_compute("drain before cancel")?;
                    return Err(CANCELLED.into());
                }
                let (xin, xout) = if l % 2 == 0 {
                    (self.x_a, self.x_b)
                } else {
                    (self.x_b, self.x_a)
                };
                apool.insert("x_in".into(), xin);
                apool.insert("L_out".into(), xout);
                for sfx in [
                    "w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate",
                    "W_up", "W_down",
                ] {
                    let real = format!("L{l}_{sfx}");
                    apool.insert(format!("L_{sfx}"), self.weights_addr[&real]);
                }
                apool.insert("L_kcache".into(), self.kv_addr[&format!("L{l}_kcache")]);
                apool.insert("L_vcache".into(), self.kv_addr[&format!("L{l}_vcache")]);
                let exact = select_exact_bindings(tile_recipe, &apool)?;
                tile_recipe
                    .launch_checked(&self.dev, &exact)
                    .map_err(|e| format!("launch long tile T={t_tile} C={nch} L={l}: {e}"))?;
            }
            self.sync_compute("sync embed long tile compute")?;
            self.live.prefill_progress((completed + end) as u64);

            let fin = self.final_hidden_addr();
            let row_bytes = hid * 2;
            match pooling {
                PoolingType::Cls if tile_idx == 0 => {
                    self.dev
                        .copy_d2h_pinned_sync(fin, &mut self.stage_io, row_bytes)
                        .map_err(|e| format!("embed long cls D2H: {e}"))?;
                    for (c, ch) in self.stage_io.as_slice()[..row_bytes]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        pooled_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
                    }
                }
                PoolingType::Last if end == total_len => {
                    let src = fin + ((valid - 1) * row_bytes) as u64;
                    self.dev
                        .copy_d2h_pinned_sync(src, &mut self.stage_io, row_bytes)
                        .map_err(|e| format!("embed long last D2H: {e}"))?;
                    for (c, ch) in self.stage_io.as_slice()[..row_bytes]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        pooled_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
                    }
                }
                PoolingType::Mean => {
                    let bytes = valid * row_bytes;
                    self.dev
                        .copy_d2h_pinned_sync(fin, &mut self.stage_io, bytes)
                        .map_err(|e| format!("embed long mean D2H: {e}"))?;
                    let raw = &self.stage_io.as_slice()[..bytes];
                    for row in 0..valid {
                        let off = row * row_bytes;
                        for (c, ch) in raw[off..off + row_bytes].as_chunks::<2>().0.iter().enumerate() {
                            tok_f64[c] = bf16_to_f64(u16::from_le_bytes(*ch));
                        }
                        rmsnorm_row_f64(
                            &tok_f64,
                            &self.output_norm_f32,
                            self.spec.rms_eps,
                            self.spec.norm_plus1,
                            &mut tok_normed,
                        )?;
                        for (acc, &v) in pooled_f64.iter_mut().zip(&tok_normed) {
                            *acc += v;
                        }
                    }
                }
                _ => {}
            }
        }

        let emb = if pooling == PoolingType::Mean {
            let cnt = total_len as f64;
            for v in &mut pooled_f64 {
                *v /= cnt;
            }
            finalize_embedding_row(&pooled_f64, dims, normalize)?
        } else {
            host_postprocess_row(
                &pooled_f64,
                &self.output_norm_f32,
                self.spec.rms_eps,
                self.spec.norm_plus1,
                dims,
                normalize,
            )?
        };
        Ok((emb, tiles))
    }
}

impl Qwen3EmbedEngine {
    /// Model configuration metadata.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Maximum sequence length in tokens.
    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    /// Planned 5-category HBM ledger bytes `[weights, kv, state, scratch, workspace]`.
    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    /// Live telemetry handle.
    pub fn live_profile(&self) -> crate::live_report::ProfileHandle {
        self.live.profile_handle()
    }

    /// Whether device state is poisoned from an undrained stream or failed staging allocation.
    pub fn is_poisoned(&self) -> bool {
        self.dev.is_undrained() || self.stage_io.is_empty()
    }

    /// Shared teardown failure status slot from device ownership.
    pub fn teardown_status(&self) -> Option<Arc<std::sync::Mutex<Option<String>>>> {
        Some(self.dev.teardown_status_handle())
    }

    /// Ensures streams are drained cleanly before releasing device HBM.
    pub fn before_release(&mut self) {
        if self.dev.sync_all().is_err() || self.dev.is_undrained() {
            self.dev.mark_undrained();
            self.stage_io.leak_for_device_teardown();
        }
    }

    /// Runs a batch of token-ID sequences using packed buckets and/or long-sequence KV prefill.
    pub fn embed_batch(
        &mut self,
        inputs: &[Vec<i32>],
        opts: &EmbedOpts,
        cancel: Option<&AtomicBool>,
    ) -> Result<EmbedReport, String> {
        if inputs.is_empty() {
            return Ok(EmbedReport::default());
        }
        let t0 = Instant::now();
        check_inputs(inputs, opts, self.spec.vocab, self.spec.hidden, self.max_ctx)?;

        let pooling = opts.pooling.unwrap_or(self.default_pooling);
        let lengths: Vec<usize> = inputs.iter().map(Vec::len).collect();
        let bins = plan_packed_batches(&lengths, self.embed_batch as usize);

        let mut out: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
        let mut batches = 0usize;
        let prompt_tokens: usize = lengths.iter().sum();

        self.live.begin_request(prompt_tokens as u64, "embeddings", "pooling input rows");
        self.live.prefill_progress(0);
        let result = (|| {
            let mut completed = 0;
            for bin in bins {
                let seqs: Vec<&[i32]> = bin.iter().map(|&idx| inputs[idx].as_slice()).collect();
                let vecs = self.run_packed_bin(&seqs, pooling, opts.dimensions, opts.normalize, cancel)?;
                for (&orig_idx, emb) in bin.iter().zip(vecs) {
                    out[orig_idx] = Some(emb);
                }
                batches += 1;
                completed += seqs.iter().map(|s| s.len()).sum::<usize>();
                self.live.prefill_progress(completed as u64);
            }

            for (idx, &len) in lengths.iter().enumerate() {
                if len > self.embed_batch as usize {
                    let (emb, tiles) = self.run_long_sequence(
                        &inputs[idx],
                        completed,
                        pooling,
                        opts.dimensions,
                        opts.normalize,
                        cancel,
                    )?;
                    out[idx] = Some(emb);
                    batches += tiles;
                    completed += len;
                }
            }

            let embeddings = out
                .into_iter()
                .enumerate()
                .map(|(i, v)| v.ok_or_else(|| format!("missing embedding result for item {i}")))
                .collect::<Result<Vec<_>, _>>()?;

            Ok(EmbedReport {
                embeddings,
                prompt_tokens,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                batches,
            })
        })();
        self.live.end_request_with(if result.is_ok() { "done" } else { "error" });
        result
    }
}

impl Drop for Qwen3EmbedEngine {
    fn drop(&mut self) {
        self.before_release();
    }
}

/// Formats an OpenAI-compatible `/v1/embeddings` JSON payload (`float` arrays or IEEE-754 little-endian `base64`).
pub fn format_embeddings_json(
    model_id: &str,
    embeddings: &[Vec<f32>],
    prompt_tokens: usize,
    base64_out: bool,
) -> String {
    let mut out = format!(
        "{{\"object\":\"list\",\"model\":{},\"data\":[",
        crate::json::quote_json(model_id)
    );
    for (idx, emb) in embeddings.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"object\":\"embedding\",\"index\":{idx},\"embedding\":");
        if base64_out {
            let mut bytes = Vec::with_capacity(emb.len() * 4);
            for &v in emb {
                let clean = if v.is_finite() { v } else { 0.0 };
                bytes.extend_from_slice(&clean.to_le_bytes());
            }
            let b64 = crate::vision::media::base64_encode(&bytes);
            out.push_str(&crate::json::quote_json(&b64));
        } else {
            out.push('[');
            for (j, &v) in emb.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let clean = if v.is_finite() { v } else { 0.0 };
                let _ = write!(out, "{clean}");
            }
            out.push(']');
        }
        out.push('}');
    }
    let _ = write!(
        out,
        "],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"total_tokens\":{prompt_tokens}}}}}"
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_embed_spec() -> ModelSpec {
        ModelSpec::from_config_json(
            r#"{
                "architectures": ["Qwen3VLForEmbedding"],
                "model_type": "qwen3vl",
                "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
                "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
                "head_dim": 128, "rope_theta": 5000000.0
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn bucket_generation_and_ffd_bin_packing_cover_short_and_long_inputs() {
        assert_eq!(normalize_embed_batch(0).unwrap(), 512);
        assert_eq!(normalize_embed_batch(256).unwrap(), 256);
        assert_eq!(normalize_embed_batch(1000).unwrap(), 1024);
        assert!(normalize_embed_batch(32).is_err());
        assert!(normalize_embed_batch(8192).is_err());

        assert_eq!(pack_buckets(256), vec![64, 128, 256]);
        assert_eq!(pack_buckets(768), vec![64, 128, 256, 512, 768]);
        assert_eq!(pack_buckets(1024), vec![64, 128, 256, 512, 1024]);

        let lens = vec![300, 600, 200, 12, 500];
        let bins = plan_packed_batches(&lens, 512);
        assert_eq!(bins, vec![vec![4, 3], vec![0, 2]]);
        for b in &bins {
            let sum: usize = b.iter().map(|&i| lens[i]).sum();
            assert!(sum <= 512);
        }
    }

    #[test]
    fn texts_that_share_a_tile_start_where_their_sums_are_grouped_as_alone() {
        assert_eq!([1, 8, 9, 20, 55, 64, 65, 128, 129, 300, 512].map(|n| slot(n, 512)), [8, 8, 16, 32, 64, 64, 128, 128, 256, 384, 512]);
        assert_eq!([300, 200, 192].map(|n| slot(n, 320)), [320, 256, 256]);
        for cap in [64, 192, 320, 512] {
            for seed in 1..200usize {
                let lens: Vec<usize> = (0..12).map(|i| 1 + (seed * 7919 + i * i * 131 + i * 31) % cap).collect();
                let slots: Vec<usize> = lens.iter().map(|&n| slot(n, cap)).collect();
                let bins = plan_packed_batches(&slots, cap);
                assert_eq!(bins.iter().map(Vec::len).sum::<usize>(), lens.len());
                for bin in bins {
                    let texts: Vec<Vec<i32>> = bin.iter().map(|&i| vec![7; lens[i]]).collect();
                    let texts: Vec<&[i32]> = texts.iter().map(|t| &t[..]).collect();
                    let (mut ids, mut pos, mut bounds) = (vec![0; cap * 4], vec![0; cap * 4], vec![0; cap * 8]);
                    let spans = fill_packed_metadata(&texts, |n| slot(n, cap), cap, &mut ids, &mut pos, &mut bounds);
                    let mut free = 0;
                    for (&(a, b), &i) in spans.iter().zip(&bin) {
                        assert!(a >= free && b - a == lens[i] && b <= cap, "{lens:?}");
                        assert_eq!(a % slots[i].min(128).next_power_of_two(), 0, "{lens:?}: {} at {a}", lens[i]);
                        free = b;
                    }
                    // a row between two texts is padding: it reads the first key alone
                    let word = |t: usize| i32::from_le_bytes(bounds[t * 4..t * 4 + 4].try_into().unwrap());
                    for t in 0..cap {
                        let own = spans.iter().find(|s| (s.0..s.1).contains(&t));
                        assert_eq!([word(2 * t), word(2 * t + 1)], own.map_or([0, 1], |s| [s.0 as i32, t as i32 + 1]));
                    }
                }
            }
        }
    }

    #[test]
    fn packed_metadata_resets_positions_and_isolates_sequences() {
        let s0 = [10, 20, 30];
        let s1 = [40, 50];
        let mut ids = vec![0u8; 8 * 4];
        let mut pos = vec![0u8; 8 * 4];
        let mut bnd = vec![0u8; 8 * 8];
        let spans = fill_packed_metadata(&[&s0, &s1], |n| n, 8, &mut ids, &mut pos, &mut bnd);
        assert_eq!(spans, vec![(0, 3), (3, 5)]);
        let pos_i32: Vec<i32> = pos
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pos_i32, vec![0, 1, 2, 0, 1, 0, 0, 0]);
        let bnd_pairs: Vec<(i32, i32)> = bnd
            .chunks_exact(8)
            .map(|c| {
                (
                    i32::from_le_bytes(c[0..4].try_into().unwrap()),
                    i32::from_le_bytes(c[4..8].try_into().unwrap()),
                )
            })
            .collect();
        assert_eq!(
            bnd_pairs,
            vec![(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (0, 1), (0, 1), (0, 1)]
        );
    }

    #[test]
    fn host_postprocess_applies_rmsnorm_mrl_and_unit_l2() {
        let hidden = vec![3.0, -4.0, 0.0, 5.0];
        let norm_w = vec![2.0f32, 2.0, 2.0, 2.0];
        let full = host_postprocess_row(&hidden, &norm_w, 1e-6, false, None, true).unwrap();
        assert_eq!(full.len(), 4);
        let l2: f64 = full.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-6);

        let mrl = host_postprocess_row(&hidden, &norm_w, 1e-6, false, Some(2), true).unwrap();
        assert_eq!(mrl.len(), 2);
        let l2_mrl: f64 = mrl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!((l2_mrl - 1.0).abs() < 1e-6);
        assert!(host_postprocess_row(&[f64::NAN, 1.0, 1.0, 1.0], &norm_w, 1e-6, false, None, true).is_err());
        assert!(host_postprocess_row(&hidden, &norm_w, 1e-6, false, Some(0), true).is_err());
    }

    #[test]
    fn mean_pooling_applies_rmsnorm_per_token_before_averaging() {
        let f64_to_bf16_bytes = |xs: &[f64]| -> Vec<u8> {
            let mut out = Vec::with_capacity(xs.len() * 2);
            for &x in xs {
                let bits = (x as f32).to_bits();
                let hi = (bits >> 16) as u16;
                out.extend_from_slice(&hi.to_le_bytes());
            }
            out
        };
        let r0 = [2.0, 0.0, 0.0, 0.0];
        let r1 = [0.0, 8.0, 0.0, 0.0];
        let norm_w = [1.0f32; 4];
        let mut raw = f64_to_bf16_bytes(&r0);
        raw.extend_from_slice(&f64_to_bf16_bytes(&r1));

        let pooled = mean_pool_bf16_rows(&raw, 0, 2, &norm_w, 1e-6, false, None, true).unwrap();
        // Norm([2,0,0,0]) = [2,0,0,0], Norm([0,8,0,0]) = [0,2,0,0]; mean = [1,1,0,0] -> unit [1/sqrt(2), 1/sqrt(2), 0, 0]
        assert!(
            (pooled[0] - pooled[1]).abs() < 1e-5,
            "RMSNorm-before-mean must equalize norms first, got {:?}",
            pooled
        );
    }

    #[test]
    fn pack_layer_graph_wires_packed_kernels_and_all_weights_without_kv_or_lm_head() {
        let spec = test_embed_spec();
        let emb_gb = build_embed_graph(&spec, 256);
        let gb = build_embed_pack_layer_graph(&spec, 256, 32768, &[]);
        let nodes = gb.node_io_views();
        assert!(nodes.iter().any(|n| n.guid == "gaudium_attn128_prep_pack"));
        assert!(nodes.iter().any(|n| n.guid == "gaudium_attn_softmax_pack"));
        assert!(nodes.iter().any(|n| n.guid == "gaudium_attn128_combine"));
        assert!(nodes.iter().any(|n| n.guid == "gaudium_attn128_post"));
        let specs = gb.persistent_tensor_specs();
        assert!(!specs.iter().any(|(n, ..)| n == "L_kcache" || n == "L_vcache" || n == "W_lm" || n == "w_final"));
        assert!(specs.iter().any(|(n, ..)| n == "L_W_o"));
        assert!(specs.iter().any(|(n, ..)| n == "pos_ids"));
        assert!(specs.iter().any(|(n, ..)| n == "bounds"));

        let wspecs = collect_weight_specs(&spec, &emb_gb, &gb);
        for sfx in [
            "w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate",
            "W_up", "W_down",
        ] {
            assert!(wspecs.contains_key(&format!("L0_{sfx}")), "missing L0_{sfx}");
        }
        assert!(!wspecs.contains_key("W_lm"));
        assert!(!wspecs.contains_key("w_final"));
    }
}

//! Embedding batch planning, host postprocessing, and JSON formatting for Qwen3 / Qwen3-VL
//! embedding models (shared by Direct embeddings and the remaining `#895` offline cache builder).

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use super::qwen3::{
    append_attn_proj, append_post_and_mlp, build_embed_graph, prefill, q3_align256, KV_CHUNK,
};
use super::{EmbedOpts, EngineConfig};
use crate::kernels::KernelEnv;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::align_up;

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

/// Validates that `spec` is runnable by the dense Qwen3 embedding encoder (`Qwen3` family, `DH=128`, dense `g8q4`).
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

/// Pre-compiles packed and long-sequence recipes into the cache without opening `/dev/accel`.
/// Owned by the `#895` offline cache builder retirement PR.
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
    fn pack_layer_graph_wires_packed_kernels_and_all_weights_without_kv_or_lm_head() {
        let spec = test_embed_spec();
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
        for sfx in [
            "w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate",
            "W_up", "W_down",
        ] {
            assert!(specs.iter().any(|(n, ..)| n == &format!("L_{sfx}")), "missing L_{sfx}");
        }
    }
}

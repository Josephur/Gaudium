//! Batch planning, host postprocessing and the JSON answer of Direct embeddings (Qwen3 / Qwen3-VL).

use std::fmt::Write as _;

use super::EmbedOpts;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::verified::align_up;

/// Default packed sequence batch budget in tokens.
pub const DEFAULT_EMBED_BATCH: u64 = 512;
/// Minimum packed bucket size (tokens).
pub const MIN_EMBED_BATCH: u64 = 64;
/// Maximum packed bucket size (tokens), matching softmax VLM `C <= 4096` staging limit.
pub const MAX_EMBED_BATCH: u64 = 4096;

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

pub(crate) fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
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

    #[test]
    fn batch_sizes_and_bin_packing_cover_short_and_long_inputs() {
        assert_eq!(normalize_embed_batch(0).unwrap(), 512);
        assert_eq!(normalize_embed_batch(256).unwrap(), 256);
        assert_eq!(normalize_embed_batch(1000).unwrap(), 1024);
        assert!(normalize_embed_batch(32).is_err());
        assert!(normalize_embed_batch(8192).is_err());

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
    fn a_finished_row_is_cut_to_its_dimensions_and_has_unit_length() {
        let row = [3.0, -4.0, 0.0, 5.0];
        for (dims, len) in [(None, 4), (Some(2), 2)] {
            let out = finalize_embedding_row(&row, dims, true).unwrap();
            assert_eq!(out.len(), len);
            let l2: f64 = out.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
            assert!((l2 - 1.0).abs() < 1e-6);
        }
        assert_eq!(finalize_embedding_row(&row, Some(2), false).unwrap(), [3.0, -4.0]);
        for (row, dims) in [(&[f64::NAN, 1.0][..], None), (&row[..], Some(0)), (&row[..], Some(5)), (&[0.0, 0.0][..], None), (&[][..], None)] {
            assert!(finalize_embedding_row(row, dims, true).is_err());
        }
    }
}

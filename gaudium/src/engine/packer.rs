//! Model weight packer & RoPE table generator.
//!
//! Reads Safetensors shards via zero-copy mmap (`SafetensorsStore`), applies Gaudi 2
//! deinterleaved lane permutations verified in `gaudium/decisions/src/tensor_bounds.rs`
//! (`decisions::lane128` / `decisions::lane256`), and produces device-ready byte slices
//! (`Cow::Borrowed` directly from mmap for un-permuted matrices to avoid multi-GiB host copies).

use std::borrow::Cow;

use crate::fp8::bf16_to_f32;
use crate::model_spec::ModelSpec;
use crate::safetensors::{SafetensorsStore, TensorMeta};
use crate::decisions::{kv_wv_row, lane128, lane256};

/// Weight packer for Qwen3 & Qwen3.5/3.8 hybrid (Gated DeltaNet + Full Attention) BF16 models.
pub struct WeightPacker<'a> {
    store: &'a SafetensorsStore,
    spec: &'a ModelSpec,
    /// Permute `W_v` rows per KV head via `lane128`/`lane256` for Gaudium's chunked TPC attention kernels.
    pub chunked_attn: bool,
    /// [moe/fp8 hook] Extension asked first for every device tensor: FP8 checkpoints, FP8 device
    /// weights and MoE wide MLPs (`engine/fp8_pack.rs`).
    pub ext: Option<&'a crate::engine::fp8_pack::ExtPacker<'a>>,
    /// [kv8] The load has FP8 keys and queries: the layers' scale tables (`L<l>_kv8`) are packed.
    pub kv8: bool,
    /// What the load's positions multiply the rotated channels of q and k by
    /// (`rope::RopePlan::gain`): the scale tables leave that much more room.
    pub rope_gain: f32,
}

impl<'a> WeightPacker<'a> {
    pub fn new(store: &'a SafetensorsStore, spec: &'a ModelSpec) -> Self {
        Self {
            store,
            spec,
            chunked_attn: true,
            ext: None,
            kv8: false,
            rope_gain: 1.0,
        }
    }

    /// The checkpoint this packer reads (drafter heads stored beside the trunk pack from it).
    pub fn store(&self) -> &'a SafetensorsStore {
        self.store
    }

    fn tensor_ref(&self, suffix: &str) -> Result<(String, &'a TensorMeta), String> {
        let full = format!("{}{}", self.spec.text_prefix, suffix);
        let meta = self
            .store
            .get(&full)
            .map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
        Ok((full, meta))
    }

    fn need_bf16(
        &self,
        name: &str,
        t: &TensorMeta,
        d0: u64,
        d1: Option<u64>,
    ) -> Result<(), String> {
        if t.dtype != "BF16" {
            return Err(format!(
                "weight '{name}' has dtype {}, expected BF16",
                t.dtype
            ));
        }
        let expected: Vec<u64> = match d1 {
            Some(c) => vec![d0, c],
            None => vec![d0],
        };
        if t.shape != expected {
            return Err(format!(
                "weight '{name}' has shape {:?}, expected {:?}",
                t.shape, expected
            ));
        }
        Ok(())
    }

    /// A checkpoint tensor's bytes in its dtype: borrowed from the mapping when they sit there as
    /// they are (a safetensors tensor, or a GGUF BF16 tensor kept in place), else produced by the
    /// tensor's lazy reader (a GGUF tensor decoded or transformed on read).
    fn raw_bytes(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        self.store
            .tensor_data(name)
            .map_err(|e| format!("read '{name}': {e}"))
    }

    /// The vocabulary matrix `name` as the card holds it: the checkpoint's rows, one per token, and
    /// zeros in the rows that fill the last block of 128 of a model whose tokens are no whole blocks
    /// ([`ModelSpec::tokens`]). A model whose tokens are whole blocks gets the checkpoint's bytes as
    /// they are.
    // TODO(proof #1217): the matrix has `vocab * hidden * 2` bytes, of which the first
    // `tokens * hidden * 2` are the checkpoint's and the others zero.
    fn vocab_rows(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        let m = self.spec;
        let raw = self.raw_bytes(name)?;
        let row = usize::try_from(m.hidden).ok().and_then(|h| h.checked_mul(2));
        let size = |rows: u64| usize::try_from(rows).ok().and_then(|r| r.checked_mul(row?));
        let (Some(have), Some(want)) = (size(m.tokens), size(m.vocab)) else {
            return Err(format!("'{name}': {} rows of {} do not fit an address", m.vocab, m.hidden));
        };
        if raw.len() != have || want < have {
            return Err(format!(
                "'{name}' has {} bytes, {} tokens of {} need {have}",
                raw.len(),
                m.tokens,
                m.hidden
            ));
        }
        if want == have {
            return Ok(raw);
        }
        let mut all = raw.into_owned();
        all.resize(want, 0);
        Ok(Cow::Owned(all))
    }

    /// [`Self::raw_bytes`] when they sit in the mapping as they are; `None` when they would have
    /// to be produced.
    fn mapped_bytes(&self, name: &str) -> Result<Option<&'a [u8]>, String> {
        let store: &'a SafetensorsStore = self.store;
        if let Some(b) = store
            .tensor_bytes(name)
            .map_err(|e| format!("read '{name}': {e}"))?
        {
            return Ok(Some(b));
        }
        let meta = store
            .get(name)
            .map_err(|e| format!("read '{name}': {e}"))?;
        Ok(meta.lazy.as_ref().and_then(|l| l.mapped_bytes()))
    }

    /// Reads a 1-D BF16 or F32 tensor and converts every element to `f32`.
    fn read_1d_as_f32(
        &self,
        name: &str,
        t: &TensorMeta,
        expected_len: u64,
    ) -> Result<Vec<f32>, String> {
        if t.shape != [expected_len] {
            return Err(format!(
                "weight '{name}' has shape {:?}, expected [{expected_len}]",
                t.shape
            ));
        }
        let bytes = self.raw_bytes(name)?;
        match t.dtype.as_str() {
            "BF16" => {
                let mut out = Vec::with_capacity(expected_len as usize);
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            "F32" => {
                let mut out = Vec::with_capacity(expected_len as usize);
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            other => Err(format!(
                "weight '{name}' has dtype {other}, expected BF16 or F32"
            )),
        }
    }

    /// The parts of a device tensor that is a plain concatenation of checkpoint tensors, in
    /// device order and straight from the mapped checkpoint, so an upload can send them one
    /// after the other without first copying them into one buffer. `None`: use [`Self::pack_weight`].
    ///
    /// Covers the Gated DeltaNet input projection `L{l}_W_qkvz` = `in_proj_qkv | in_proj_z` of a
    /// plain BF16 checkpoint run in BF16 (the largest tensor `pack_weight` has to build); the
    /// concatenated bytes are exactly what `pack_weight` returns for it.
    pub fn concat_parts(&self, name: &str) -> Result<Option<Vec<&'a [u8]>>, String> {
        if let Some(parts) = self.ext.map_or(Ok(None), |e| e.packed_parts(name))? {
            return Ok(Some(parts));
        }
        let m = self.spec;
        if m.fp8_quantized || m.fp8_weights || m.is_moe() {
            return Ok(None); // the extension packer owns the matrices of those models
        }
        let Some(layer) = name
            .strip_prefix('L')
            .and_then(|r| r.strip_suffix("_W_qkvz"))
            .and_then(|l| l.parse::<usize>().ok())
        else {
            return Ok(None);
        };
        if layer >= m.n_layers as usize || m.is_full_attention_layer(layer) {
            return Ok(None);
        }
        let lpfx = format!("layers.{layer}.");
        let (fa, ta) = self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_qkv.weight"))?;
        self.need_bf16(&fa, ta, m.gdn_qkv_dim(), Some(m.hidden))?;
        let (fz, tz) = self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_z.weight"))?;
        self.need_bf16(&fz, tz, m.gdn_v_heads * m.gdn_v_dim, Some(m.hidden))?;
        // a tensor produced on read (GGUF) goes through `pack_weight`
        match (self.mapped_bytes(&fa)?, self.mapped_bytes(&fz)?) {
            (Some(a), Some(z)) => Ok(Some(vec![a, z])),
            _ => Ok(None),
        }
    }

    /// Packs a named device weight tensor into its exact HBM byte representation.
    /// Returns `Cow::Borrowed` directly from the mmap shard whenever no layout transform is needed.
    pub fn pack_weight(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        // [moe/fp8 hook] tensors the extension owns never reach the BF16 paths below
        if let Some(packed) = self.ext.and_then(|e| e.pack(name, self.chunked_attn)) {
            return packed;
        }
        let m = self.spec;
        let hid = m.hidden;
        let inter = m.intermediate;
        let nh = m.n_heads;
        let nkv = m.n_kv_heads;
        let dh = m.head_dim;
        let qg = m.qg_dim();
        let kvd = m.kv_dim();

        match name {
            "embed_table" => {
                let (full, t) = self.tensor_ref("embed_tokens.weight")?;
                self.need_bf16(&full, t, m.tokens, Some(hid))?;
                return self.vocab_rows(&full);
            }
            "W_lm" => {
                let full = m.head_tensor.as_str();
                let t = self
                    .store
                    .get(full)
                    .map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
                self.need_bf16(full, t, m.tokens, Some(hid))?;
                return self.vocab_rows(full);
            }
            "w_final" => {
                let (full, t) = self.tensor_ref("norm.weight")?;
                self.need_bf16(&full, t, hid, None)?;
                return Ok(self.raw_bytes(&full)?);
            }
            "norm_ones" => {
                let mut buf = Vec::with_capacity((hid as usize) * 2);
                for _ in 0..hid {
                    buf.extend_from_slice(&0x3F80u16.to_le_bytes());
                }
                return Ok(Cow::Owned(buf));
            }
            "zero_slot" => {
                return Ok(Cow::Owned(vec![0u8; 4]));
            }
            _ => {}
        }
        if let Some([tokens, rows]) = crate::engine::lm_head::tail_of(name) {
            if tokens != m.tokens {
                return Err(format!("'{name}' is of a model with {tokens} tokens, this one has {}", m.tokens));
            }
            return crate::engine::lm_head::tail_bytes(tokens, m.vocab, rows).map(Cow::Owned);
        }

        // Parse layer-prefixed name `L{idx}_{what}`
        let rest = name
            .strip_prefix('L')
            .ok_or_else(|| format!("unknown weight tensor '{name}'"))?;
        let sep = rest
            .find('_')
            .ok_or_else(|| format!("malformed layer weight tensor '{name}'"))?;
        let layer_idx: usize = rest[..sep]
            .parse()
            .map_err(|_| format!("invalid layer index in '{name}'"))?;
        let what = &rest[sep + 1..];
        let lpfx = format!("layers.{layer_idx}.");
        let is_attn = m.is_full_attention_layer(layer_idx);

        // Shared norm + dense MLP weights
        match what {
            "w_in" => {
                let (full, t) = self.tensor_ref(&format!("{lpfx}input_layernorm.weight"))?;
                self.need_bf16(&full, t, hid, None)?;
                return Ok(self.raw_bytes(&full)?);
            }
            "w_post" => {
                let (full, t) =
                    self.tensor_ref(&format!("{lpfx}post_attention_layernorm.weight"))?;
                self.need_bf16(&full, t, hid, None)?;
                return Ok(self.raw_bytes(&full)?);
            }
            "W_gate" => {
                let (full, t) = self.tensor_ref(&format!("{lpfx}mlp.gate_proj.weight"))?;
                self.need_bf16(&full, t, inter, Some(hid))?;
                return Ok(self.raw_bytes(&full)?);
            }
            "W_up" => {
                let (full, t) = self.tensor_ref(&format!("{lpfx}mlp.up_proj.weight"))?;
                self.need_bf16(&full, t, inter, Some(hid))?;
                return Ok(self.raw_bytes(&full)?);
            }
            "W_down" => {
                let (full, t) = self.tensor_ref(&format!("{lpfx}mlp.down_proj.weight"))?;
                self.need_bf16(&full, t, hid, Some(inter))?;
                return Ok(self.raw_bytes(&full)?);
            }
            _ => {}
        }

        if is_attn {
            match what {
                // [kv8] the layer's FP8 scale table, from its norm weights as packed above
                "kv8" => {
                    if !self.kv8 {
                        return Err(format!("'{name}': an FP8 K/V scale table for a load without FP8 K/V"));
                    }
                    let qn = self.pack_weight(&format!("L{layer_idx}_qn_w"))?;
                    let kn = self.pack_weight(&format!("L{layer_idx}_kn_w"))?;
                    return crate::engine::qwen3::kv8::table_bytes_rows(m, layer_idx, &qn, &kn, self.rope_gain).map(Cow::Owned);
                }
                "W_qg" => {
                    let (full, t) = self.tensor_ref(&format!("{lpfx}self_attn.q_proj.weight"))?;
                    self.need_bf16(&full, t, qg, Some(hid))?;
                    let src = self.raw_bytes(&full)?;
                    if !m.attn_gate {
                        return Ok(src);
                    }
                    // Gated Qwen3.5: de-interleave per-head [Q_h | G_h] into [Q_0..Q_{NH-1} | G_0..G_{NH-1}]
                    let row_bytes = (hid as usize) * 2;
                    let head_bytes = (dh as usize) * row_bytes;
                    let mut dst = vec![0u8; src.len()];
                    for h in 0..(nh as usize) {
                        let src_q = (2 * h) * head_bytes;
                        let src_g = (2 * h + 1) * head_bytes;
                        let dst_q = h * head_bytes;
                        let dst_g = ((nh as usize) + h) * head_bytes;
                        dst[dst_q..dst_q + head_bytes]
                            .copy_from_slice(&src[src_q..src_q + head_bytes]);
                        dst[dst_g..dst_g + head_bytes]
                            .copy_from_slice(&src[src_g..src_g + head_bytes]);
                    }
                    Ok(Cow::Owned(dst))
                }
                "W_k" => {
                    let (full, t) = self.tensor_ref(&format!("{lpfx}self_attn.k_proj.weight"))?;
                    self.need_bf16(&full, t, kvd, Some(hid))?;
                    Ok(self.raw_bytes(&full)?)
                }
                "W_v" => {
                    let (full, t) = self.tensor_ref(&format!("{lpfx}self_attn.v_proj.weight"))?;
                    self.need_bf16(&full, t, kvd, Some(hid))?;
                    let src = self.raw_bytes(&full)?;
                    if !self.chunked_attn {
                        return Ok(src);
                    }
                    let row_bytes = (hid as usize) * 2;
                    let mut dst = vec![0u8; src.len()];
                    for g in 0..(nkv as usize) {
                        for c in 0..(dh as usize) {
                            // [kv8] the cache dtype's V row order (`gaudium/decisions/src/kv_cache.rs`)
                            let dst_c = kv_wv_row(
                                c as u64,
                                dh,
                                crate::engine::qwen3::kv8::trunk_dtype(m),
                            ) as usize;
                            let s_off = (g * (dh as usize) + c) * row_bytes;
                            let d_off = (g * (dh as usize) + dst_c) * row_bytes;
                            dst[d_off..d_off + row_bytes]
                                .copy_from_slice(&src[s_off..s_off + row_bytes]);
                        }
                    }
                    Ok(Cow::Owned(dst))
                }
                "qn_w" | "kn_w" => {
                    let sub = if what == "qn_w" {
                        "self_attn.q_norm.weight"
                    } else {
                        "self_attn.k_norm.weight"
                    };
                    let (full, t) = self.tensor_ref(&format!("{lpfx}{sub}"))?;
                    let w = self.read_1d_as_f32(&full, t, dh)?;
                    let offset = if m.norm_plus1 { 1.0f32 } else { 0.0f32 };
                    let mut perm = vec![0.0f32; dh as usize];
                    for (i, &val) in w.iter().enumerate().take(dh as usize) {
                        let dst_i = if dh == 128 {
                            lane128(i as u64) as usize
                        } else {
                            lane256(i as u64) as usize
                        };
                        perm[dst_i] = offset + val;
                    }
                    Ok(Cow::Owned(f32_slice_to_bytes(&perm)))
                }
                "W_o" => {
                    let (full, t) = self.tensor_ref(&format!("{lpfx}self_attn.o_proj.weight"))?;
                    self.need_bf16(&full, t, hid, Some(nh * dh))?;
                    Ok(self.raw_bytes(&full)?)
                }
                _ => Err(format!("unsupported full-attention weight '{name}'")),
            }
        } else {
            // Gated DeltaNet (`linear_attn.*`) weights
            let hv = m.gdn_v_heads;
            let dl = m.gdn_v_dim;
            let qkv = m.gdn_qkv_dim();
            let qkvz = m.gdn_qkvz_dim();
            let hvp = m.gdn_hvp();
            let ba = m.gdn_ba_dim();
            let row_bytes = (hid as usize) * 2;

            match what {
                "W_qkvz" => {
                    let (fa, ta) =
                        self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_qkv.weight"))?;
                    self.need_bf16(&fa, ta, qkv, Some(hid))?;
                    let (fz, tz) =
                        self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_z.weight"))?;
                    self.need_bf16(&fz, tz, hv * dl, Some(hid))?;
                    let a_bytes = self.raw_bytes(&fa)?;
                    let z_bytes = self.raw_bytes(&fz)?;
                    let mut dst = Vec::with_capacity((qkvz as usize) * row_bytes);
                    dst.extend_from_slice(&a_bytes);
                    dst.extend_from_slice(&z_bytes);
                    Ok(Cow::Owned(dst))
                }
                "W_ba" => {
                    let (fb, tb) =
                        self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_b.weight"))?;
                    self.need_bf16(&fb, tb, hv, Some(hid))?;
                    let (fa, ta) =
                        self.tensor_ref(&format!("{lpfx}linear_attn.in_proj_a.weight"))?;
                    self.need_bf16(&fa, ta, hv, Some(hid))?;
                    let b_bytes = self.raw_bytes(&fb)?;
                    let a_bytes = self.raw_bytes(&fa)?;
                    let mut dst = vec![0u8; (ba as usize) * row_bytes];
                    for j in 0..(hv as usize) {
                        let b_off = j * row_bytes;
                        let a_off = j * row_bytes;
                        let d_b = (2 * j) * row_bytes;
                        let d_a = (2 * j + 1) * row_bytes;
                        dst[d_b..d_b + row_bytes]
                            .copy_from_slice(&b_bytes[b_off..b_off + row_bytes]);
                        dst[d_a..d_a + row_bytes]
                            .copy_from_slice(&a_bytes[a_off..a_off + row_bytes]);
                    }
                    Ok(Cow::Owned(dst))
                }
                "conv_w" => {
                    let (fc, tc) = self.tensor_ref(&format!("{lpfx}linear_attn.conv1d.weight"))?;
                    if tc.dtype != "BF16" || tc.shape != [qkv, 1, 4] {
                        return Err(format!(
                            "weight '{fc}' has dtype {} shape {:?}, expected BF16 [{qkv}, 1, 4]",
                            tc.dtype, tc.shape
                        ));
                    }
                    let src = self.raw_bytes(&fc)?;
                    let mut f32_out = vec![0.0f32; (qkv as usize) * 4];
                    let elems = src.as_chunks::<2>().0;
                    for c in 0..(qkv as usize) {
                        let cd = (c / 128) * 128 + (lane128((c % 128) as u64) as usize);
                        for tap in 0..4usize {
                            let bits = u16::from_le_bytes(elems[c * 4 + tap]);
                            f32_out[tap * (qkv as usize) + cd] = bf16_to_f32(bits);
                        }
                    }
                    Ok(Cow::Owned(f32_slice_to_bytes(&f32_out)))
                }
                "conv_b" => Ok(Cow::Owned(vec![0u8; (qkv as usize) * 4])),
                "A_log" => {
                    let (fl, tl) = self.tensor_ref(&format!("{lpfx}linear_attn.A_log"))?;
                    let mut v = self.read_1d_as_f32(&fl, tl, hv)?;
                    v.resize(hvp as usize, 0.0f32);
                    Ok(Cow::Owned(f32_slice_to_bytes(&v)))
                }
                "dt_bias" => {
                    let (fd, td) = self.tensor_ref(&format!("{lpfx}linear_attn.dt_bias"))?;
                    let mut v = self.read_1d_as_f32(&fd, td, hv)?;
                    v.resize(hvp as usize, 0.0f32);
                    Ok(Cow::Owned(f32_slice_to_bytes(&v)))
                }
                "norm_w" => {
                    let (fnw, tnw) = self.tensor_ref(&format!("{lpfx}linear_attn.norm.weight"))?;
                    let w = self.read_1d_as_f32(&fnw, tnw, dl)?;
                    let mut perm = vec![0.0f32; dl as usize];
                    for (i, &val) in w.iter().enumerate().take(dl as usize) {
                        perm[lane128(i as u64) as usize] = val;
                    }
                    Ok(Cow::Owned(f32_slice_to_bytes(&perm)))
                }
                "W_o" => {
                    let (fo, to) =
                        self.tensor_ref(&format!("{lpfx}linear_attn.out_proj.weight"))?;
                    self.need_bf16(&fo, to, hid, Some(hv * dl))?;
                    Ok(self.raw_bytes(&fo)?)
                }
                _ => Err(format!("unsupported linear-attention weight '{name}'")),
            }
        }
    }

    /// Builds `{128, lmax}` F32 `rope_c` and `rope_s` tables matching `attn_prep_gaudi2.c`, with
    /// the checkpoint's own positions (`engine/rope.rs`).
    pub fn build_rope_tables(&self, lmax: usize) -> Result<(Vec<u8>, Vec<u8>), crate::threads::Parked> {
        rope_tables(&self.spec.own_rope(), lmax)
    }
}

/// The `{128, lmax}` F32 cos and sin tables of every slot at its own number.
pub fn rope_tables(rope: &crate::engine::rope::Rope, lmax: usize) -> Result<(Vec<u8>, Vec<u8>), crate::threads::Parked> {
    let (c, s) = rope.rows(0, lmax, |_| 0, |slot, _| slot as i64)?;
    Ok((f32_slice_to_bytes(&c), f32_slice_to_bytes(&s)))
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal safetensors file image: `(name, dtype, shape, bytes)` entries.
    fn st_image(entries: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut hdr = String::from("{");
        let mut payload = Vec::new();
        for (i, (name, dtype, shape, data)) in entries.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let shape_s: Vec<String> = shape.iter().map(u64::to_string).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                shape_s.join(","),
                payload.len(),
                payload.len() + data.len()
            ));
            payload.extend_from_slice(data);
        }
        hdr.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn concat_parts_are_exactly_the_packed_deltanet_projection() {
        // a small hybrid model: layer 0 linear (Gated DeltaNet), layer 1 full attention
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        let spec = ModelSpec::from_config_json(cfg).unwrap();
        assert!(!spec.is_full_attention_layer(0) && spec.is_full_attention_layer(1));
        let (hid, qkv, z) = (
            spec.hidden,
            spec.gdn_qkv_dim(),
            spec.gdn_v_heads * spec.gdn_v_dim,
        );
        let bytes = |rows: u64, seed: u8| -> Vec<u8> {
            (0..rows * hid * 2)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
                .collect()
        };
        let pfx = &spec.text_prefix;
        let n_qkv = format!("{pfx}layers.0.linear_attn.in_proj_qkv.weight");
        let n_z = format!("{pfx}layers.0.linear_attn.in_proj_z.weight");
        let dir = std::env::temp_dir().join(format!("gaudium-concat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("model.safetensors"),
            st_image(&[
                (&n_qkv, "BF16", vec![qkv, hid], bytes(qkv, 1)),
                (&n_z, "BF16", vec![z, hid], bytes(z, 2)),
            ]),
        )
        .unwrap();
        let store = SafetensorsStore::open(&dir).unwrap();
        let packer = WeightPacker::new(&store, &spec);

        let parts = packer
            .concat_parts("L0_W_qkvz")
            .unwrap()
            .expect("a concatenation");
        assert_eq!(parts.len(), 2);
        let joined: Vec<u8> = parts.concat();
        let packed = packer.pack_weight("L0_W_qkvz").unwrap();
        assert_eq!(joined.len() as u64, spec.gdn_qkvz_dim() * hid * 2);
        assert!(joined == packed.as_ref(), "parts differ from pack_weight");
        // every other tensor keeps the packing path
        assert!(packer.concat_parts("L1_W_qg").unwrap().is_none());
        assert!(packer.concat_parts("L1_W_qkvz").unwrap().is_none()); // an attention layer
        assert!(packer.concat_parts("embed_table").unwrap().is_none());
        // a model whose matrices the extension packer owns is never bypassed
        let mut fp8 = spec.clone();
        fp8.fp8_weights = true;
        assert!(WeightPacker::new(&store, &fp8)
            .concat_parts("L0_W_qkvz")
            .unwrap()
            .is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The vocabulary matrices of a MiniCPM-o file whose tokens fill no whole blocks of 128: read
    /// under the names the file saves them with, with rows of zeros behind the tokens, and beside
    /// them the tail rows a readout adds to its product.
    #[test]
    fn a_wrapped_file_of_no_whole_blocks_packs_zero_rows_and_tail_rows() {
        use crate::engine::lm_head::{tail_bytes, tail_name};
        let full = ModelSpec::from_config_json(include_str!("../../tests/data/minicpm-o-5_5.json")).unwrap();
        assert_eq!((full.text_prefix.as_str(), full.head_tensor.as_str()), ("llm.model.", "llm.lm_head.weight"));
        let (hid, tokens, vocab) = (64u64, 300u64, 384u64);
        let spec = ModelSpec { hidden: hid, tokens, vocab, ..full };
        let bytes = |rows: u64, seed: u8| -> Vec<u8> {
            (0..rows * hid * 2).map(|i| (i as u8).wrapping_mul(29).wrapping_add(seed) | 1).collect()
        };
        let store_of = |tag: &str, rows: u64| {
            let dir = std::env::temp_dir().join(format!("gaudium-vocab-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let image = st_image(&[
                ("llm.model.embed_tokens.weight", "BF16", vec![rows, hid], bytes(rows, 1)),
                ("llm.lm_head.weight", "BF16", vec![rows, hid], bytes(rows, 2)),
                ("llm.model.norm.weight", "BF16", vec![hid], bytes(1, 3)),
            ]);
            std::fs::write(dir.join("model.safetensors"), image).unwrap();
            (SafetensorsStore::open(&dir).unwrap(), dir)
        };
        let (store, dir) = store_of("tokens", tokens);
        let packer = WeightPacker::new(&store, &spec);
        let (have, want) = ((tokens * hid * 2) as usize, (vocab * hid * 2) as usize);
        for (name, seed) in [("embed_table", 1), ("W_lm", 2)] {
            let m = packer.pack_weight(name).unwrap();
            assert_eq!(m.len(), want, "{name}");
            assert!(m[..have] == bytes(tokens, seed)[..], "{name}: the checkpoint's rows");
            assert!(m[have..].iter().all(|&b| b == 0), "{name}: zeros behind them");
        }
        assert!(packer.pack_weight("w_final").unwrap().as_ref() == &bytes(1, 3)[..]);
        // the tail rows of every width, and only those of this model's tokens
        for rows in [1, 16] {
            let tail = packer.pack_weight(&tail_name(tokens, rows)).unwrap();
            assert!(tail.as_ref() == &tail_bytes(tokens, vocab, rows).unwrap()[..]);
            assert_eq!(tail.len() as u64, vocab * rows * 2);
        }
        assert!(packer.pack_weight(&tail_name(tokens + 1, 1)).unwrap_err().contains("300"));
        // a file with a row for every row of the card is not this model's
        let (other, other_dir) = store_of("rows", vocab);
        let e = WeightPacker::new(&other, &spec).pack_weight("embed_table").unwrap_err();
        assert!(e.contains("expected [300, 64]"), "{e}");
        // whole blocks: the file's bytes as they are
        let whole = ModelSpec { tokens: vocab, ..spec.clone() };
        let m = WeightPacker::new(&other, &whole).pack_weight("W_lm").unwrap();
        assert!(matches!(m, Cow::Borrowed(_)) && m.as_ref() == &bytes(vocab, 2)[..]);
        for d in [dir, other_dir] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn rope_tables_qwen3_8b_and_qwen38_27b() {
        let cfg8 = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        let spec8 = ModelSpec::from_config_json(cfg8).unwrap();
        let store = SafetensorsStore::empty();
        let packer8 = WeightPacker::new(&store, &spec8);
        let (rc, rs) = packer8.build_rope_tables(2).unwrap();
        let read_f32 = |b: &[u8], i: usize| {
            f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
        };
        for lane in 0..128 {
            assert_eq!(read_f32(&rc, lane), 1.0);
            assert_eq!(read_f32(&rs, lane), 0.0);
        }
        assert!((read_f32(&rc, 128) - 1.0f32.cos()).abs() < 1e-6);
        assert!((read_f32(&rc, 128 + 32) - 1.0f32.cos()).abs() < 1e-6);
        assert!((read_f32(&rs, 128) + 1.0f32.sin()).abs() < 1e-6);
        assert!((read_f32(&rs, 128 + 32) - 1.0f32.sin()).abs() < 1e-6);

        // Qwen3.8-27B partial RoPE (rotary_dim=64 -> NP=16; lanes [32..64] and [96..128] stay 1.0 / 0.0)
        let cfg27 = r#"{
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
        let spec27 = ModelSpec::from_config_json(cfg27).unwrap();
        assert_eq!(spec27.rotary_dim, 64);
        assert_eq!(spec27.gdn_qkv_dim(), 10240);
        assert_eq!(spec27.gdn_qkvz_dim(), 16384);
        assert_eq!(spec27.gdn_ba_dim(), 128);
        let packer27 = WeightPacker::new(&store, &spec27);
        let (rc27, rs27) = packer27.build_rope_tables(2).unwrap();
        assert!((read_f32(&rc27, 128) - 1.0f32.cos()).abs() < 1e-6);
        assert!((read_f32(&rc27, 128 + 16) - 1.0f32.cos()).abs() < 1e-6);
        assert_eq!(read_f32(&rc27, 128 + 32), 1.0);
        assert_eq!(read_f32(&rs27, 128 + 32), 0.0);

        // A table long enough to be filled by several threads is bit-identical to the
        // position-by-position formula, at every row (the tables decide token exactness).
        let lmax = 5000usize;
        let (rc, rs) = packer27.build_rope_tables(lmax).unwrap();
        let (theta, rot) = (spec27.rope_theta, spec27.rotary_dim as usize);
        let np = rot / 4;
        for pos in [0usize, 1, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 4999] {
            let p = pos as f64;
            for j in 0..np {
                let fe = theta.powf(-2.0 * (2 * j) as f64 / rot as f64);
                let fo = theta.powf(-2.0 * (2 * j + 1) as f64 / rot as f64);
                let base = pos * 128;
                let want = [
                    (base + j, (p * fe).cos() as f32, -((p * fe).sin() as f32)),
                    (base + np + j, (p * fe).cos() as f32, (p * fe).sin() as f32),
                    (
                        base + 64 + j,
                        (p * fo).cos() as f32,
                        -((p * fo).sin() as f32),
                    ),
                    (
                        base + 64 + np + j,
                        (p * fo).cos() as f32,
                        (p * fo).sin() as f32,
                    ),
                ];
                for (i, c, s) in want {
                    assert_eq!(
                        read_f32(&rc, i).to_bits(),
                        c.to_bits(),
                        "cos pos {pos} lane {j}"
                    );
                    assert_eq!(
                        read_f32(&rs, i).to_bits(),
                        s.to_bits(),
                        "sin pos {pos} lane {j}"
                    );
                }
            }
            // lanes outside the rotary part keep the identity rotation
            assert_eq!(read_f32(&rc, pos * 128 + 2 * np), 1.0);
            assert_eq!(read_f32(&rs, pos * 128 + 2 * np), 0.0);
        }
        assert_eq!(rc.len(), lmax * 128 * 4);
    }
}

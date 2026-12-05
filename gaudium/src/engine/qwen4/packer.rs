//! Qwen4 MoE weight packer: the hyper-connection, per-layer-embedding (PLE) and QSA indexer
//! tensors of a Qwen4 checkpoint in their device layouts, on top of the shared
//! [`WeightPacker`] (embeddings, LM head, Gated DeltaNet, gated attention, MoE through its
//! extension packer).
//!
//! Device tensor contract (`H` = hidden, `S` = `hc_count`, `RW = S * H`, `LR` = `hc_lowrank`,
//! `PE` = `ple_embed_dim`, `ID` = `indexer_head_dim`, `IQK = (indexer_n_heads +
//! indexer_kv_heads) * ID`, `K` = `ple_conv_kernel_size`):
//!
//! | device name          | checkpoint tensor (under the text prefix)                    | device form |
//! |----------------------|--------------------------------------------------------------|-------------|
//! | `F_hc_norm_w`        | `hyper_connection_mixer.hc_norm.weight` `[RW]`               | BF16 as stored (Synapse `{H, S}`; the kernel adds `1`) |
//! | `F_hc_W_dn`          | `hyper_connection_mixer.input_mix_weight_down.weight` `[LR, RW]` | BF16, every element times `1 / S` |
//! | `F_hc_W_up`          | `hyper_connection_mixer.input_mix_weight_up.weight` `[RW, LR]` | BF16 as stored |
//! | `q4_quarter`         | (constant)                                                   | one BF16 `1 / S` |
//! | `L<l>_{a,m}hc_norm_w`| `layers.<l>.{attn,mlp}_hyper_connection.hc_norm.weight` `[RW]` | BF16 as stored |
//! | `L<l>_{a,m}hc_W_dn`  | `....input_mix_weight_down.weight` `[LR, RW]`                | BF16 times `1 / S` |
//! | `L<l>_{a,m}hc_W_up`  | `....input_mix_weight_up.weight` `[RW, LR]`                  | BF16 as stored |
//! | `L<l>_{a,m}hc_W_inj` | `....block_inject_weight.weight` `[S, RW]`                   | BF16 times `1 / S` |
//! | `L<l>_W_ple_k`       | `layers.<l>.ple.key_proj.weight` `[RW, PE]`                  | BF16 as stored |
//! | `L<l>_W_ple_v`       | `layers.<l>.ple.value_proj.weight` `[H, PE]`                 | BF16 as stored |
//! | `L<l>_ple_{nk,nq,nc}_w` | `layers.<l>.ple.norm_{key,query,conv}.weight` `[RW]`      | BF16 as stored |
//! | `L<l>_ple_conv_w`    | `layers.<l>.ple.conv1d.weight` `[RW, 1, K]`                  | F32 `[K, RW]`, channels in 128-lane deinterleaved order |
//! | `L<l>_W_iqk`         | `layers.<l>.self_attn.indexer.index_qk_proj.weight` `[IQK, H]` | BF16 as stored |
//! | `L<l>_iqn_w`, `L<l>_ikn_w` | `....indexer.{q,k}_layernorm.weight` `[ID]`            | F32 `1 + w`, 128-lane deinterleaved order |
//!
//! The `1 / S` folded into the mixer and injection matrices is the division the model applies
//! to their outputs (`silu(W_dn x / S)`, `2 sigmoid(W_inj x / S)`); with `S` a power of two the
//! scaled BF16 values are exact ([`bf16_scale_pow2`]). Every other tensor is the shared
//! packer's. Lane positions come from the verified `lane256` (`verified/tensor_bounds.bend`),
//! the order of the BF16 -> F32 conversion the kernels read with.

use std::borrow::Cow;

use crate::engine::packer::WeightPacker;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::{ModelSpec, Qwen4Spec};
use crate::safetensors::{SafetensorsStore, TensorMeta};
use crate::verified::lane256;

/// Per-layer Qwen4 device tensors (`L<l>_<suffix>`) this packer builds.
const Q4_LAYER_SUFFIXES: [&str; 27] = [
    "ahc_norm_w",
    "ahc_W_dn",
    "ahc_W_up",
    "ahc_W_inj",
    "ahc_W_dn_inj",
    "mhc_norm_w",
    "mhc_W_dn",
    "mhc_W_up",
    "mhc_W_inj",
    "mhc_W_dn_inj",
    "W_ple_k",
    "W_ple_v",
    "ple_nk_w",
    "ple_nq_w",
    "ple_nc_w",
    "ple_conv_w",
    "W_iqk",
    "iqn_w",
    "ikn_w",
    "W_qkvzba",
    "W_qkv_iqk",
    "W_qkv",
    "W_qkv_scale",
    "W_gurs",
    "W_gu",
    "W_gu_scale",
    "W_rsg",
];

/// Global Qwen4 device tensors this packer builds.
const Q4_GLOBALS: [&str; 4] = ["F_hc_norm_w", "F_hc_W_dn", "F_hc_W_up", "q4_quarter"];

/// Device weight or table of a Qwen4 model: the Qwen4 tensors of this packer, the RoPE tables
/// and every tensor of the shared packer.
pub(crate) fn is_q4_weight_or_table(name: &str) -> bool {
    if Q4_GLOBALS.contains(&name) || matches!(name, "rope_c" | "rope_s" | "zero_slot") {
        return true;
    }
    if let Some((_, suffix)) = split_layer(name) {
        if Q4_LAYER_SUFFIXES.contains(&suffix) {
            return true;
        }
    }
    crate::engine::qwen3::is_weight_or_table(name)
}

/// Generic per-layer weight name of a prefill recipe (`L_<suffix>`, bound per layer at launch).
#[cfg(test)]
pub(crate) fn is_q4_generic_layer_weight(name: &str) -> bool {
    name.strip_prefix("L_")
        .is_some_and(|s| Q4_LAYER_SUFFIXES.contains(&s))
        || crate::engine::qwen3::is_generic_layer_weight(name)
}

/// `L<digits>_<suffix>` -> `(layer, suffix)`.
fn split_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let digits = &rest[..sep];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok()?, &rest[sep + 1..]))
}

/// Each little-endian BF16 element of `src` times `factor`, rounded to nearest even BF16.
///
/// Exact when `factor` is a power of two and no product leaves the normal BF16 range (BF16 has
/// the exponent range of F32, so only products below `2^-126` round). NaN stays NaN and
/// infinities stay infinite. A trailing odd byte is dropped.
pub fn bf16_scale_pow2(src: &[u8], factor: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() & !1);
    for &c in src.as_chunks::<2>().0 {
        let v = bf16_to_f32(u16::from_le_bytes(c)) * factor;
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Weight packer of a Qwen4 MoE checkpoint (module docs for the tensor contract).
pub struct Qwen4Packer<'a> {
    /// The shared packer every non-Qwen4 tensor goes to (set its `ext` for MoE / FP8 loads).
    pub base: WeightPacker<'a>,
    spec: &'a ModelSpec,
    store: &'a SafetensorsStore,
}

impl<'a> Qwen4Packer<'a> {
    /// A packer over `store` with a fresh shared packer.
    pub fn new(store: &'a SafetensorsStore, spec: &'a ModelSpec) -> Self {
        Self::with_base(WeightPacker::new(store, spec), spec)
    }

    /// A packer around a configured shared packer (its extension, K/V calibration and lane
    /// switch are kept). `spec` must be the spec `base` was made with.
    pub fn with_base(base: WeightPacker<'a>, spec: &'a ModelSpec) -> Self {
        let store = base.store();
        Self { base, spec, store }
    }

    /// The checkpoint this packer reads.
    pub fn store(&self) -> &'a SafetensorsStore {
        self.store
    }

    fn q4(&self) -> Result<&'a Qwen4Spec, String> {
        self.spec
            .qwen4
            .as_ref()
            .ok_or_else(|| "Qwen4 packer on a model without Qwen4 geometry".to_owned())
    }

    /// `(hidden, hc_count, RW)`: the widened stream width from the verified
    /// `q4_hc_stream_dim` (the device's dims rules are checked at load, `ModelSpec::validate`).
    fn hc_dims(&self) -> Result<(u64, u64, u64), String> {
        let q4 = self.q4()?;
        let h = self.spec.hidden;
        let rw = crate::verified::q4_hc_stream_dim(q4.hc_count, h)
            .ok_or_else(|| format!("hyper-connection width overflow: {} * {h}", q4.hc_count))?;
        Ok((h, q4.hc_count, rw))
    }

    /// `1 / hc_count` as the scale folded into the mixer-down and injection matrices. Folding is
    /// exact only for a power-of-two count (verified `q4_hc_fold_exact`); any other count is
    /// refused, because the reference divides after the projection.
    fn inv_streams(&self) -> Result<f32, String> {
        let s = self.q4()?.hc_count;
        if !crate::verified::q4_hc_fold_exact(s) {
            return Err(format!(
                "Qwen4 hc_count {s}: 1/{s} is not an exact power of two, so it cannot be folded into BF16 weights"
            ));
        }
        Ok(1.0 / s as f32)
    }

    fn tensor(&self, suffix: &str) -> Result<(String, &'a TensorMeta), String> {
        let full = format!("{}{}", self.spec.text_prefix, suffix);
        let meta = self
            .store
            .get(&full)
            .map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
        Ok((full, meta))
    }

    fn bytes(&self, full: &str) -> Result<Cow<'a, [u8]>, String> {
        self.store
            .tensor_data(full)
            .map_err(|e| format!("read '{full}': {e}"))
    }

    /// Checkpoint tensor `suffix` of shape `shape` as BF16 bytes: borrowed when stored as BF16,
    /// rounded to nearest even from F32.
    fn bf16(&self, suffix: &str, shape: &[u64]) -> Result<Cow<'a, [u8]>, String> {
        let (full, t) = self.tensor(suffix)?;
        if t.shape != shape {
            return Err(format!(
                "weight '{full}' has shape {:?}, expected {shape:?}",
                t.shape
            ));
        }
        match t.dtype.as_str() {
            "BF16" => self.bytes(&full),
            "F32" => {
                let b = self.bytes(&full)?;
                Ok(Cow::Owned(
                    b.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|&c| f32_to_bf16_rne(f32::from_le_bytes(c)).to_le_bytes())
                        .collect(),
                ))
            }
            other => Err(format!(
                "weight '{full}' has dtype {other}, expected BF16 or F32"
            )),
        }
    }

    /// [`Self::bf16`] with every element times `1 / hc_count`.
    fn bf16_div_streams(&self, suffix: &str, shape: &[u64]) -> Result<Cow<'a, [u8]>, String> {
        let src = self.bf16(suffix, shape)?;
        Ok(Cow::Owned(bf16_scale_pow2(&src, self.inv_streams()?)))
    }

    /// A 1-D BF16 / F32 tensor of `len` elements as `f32`.
    fn f32_1d(&self, suffix: &str, len: u64) -> Result<Vec<f32>, String> {
        let (full, t) = self.tensor(suffix)?;
        if t.shape != [len] {
            return Err(format!(
                "weight '{full}' has shape {:?}, expected [{len}]",
                t.shape
            ));
        }
        let b = self.bytes(&full)?;
        match t.dtype.as_str() {
            "BF16" => Ok(b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            "F32" => Ok(b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            other => Err(format!(
                "weight '{full}' has dtype {other}, expected BF16 or F32"
            )),
        }
    }

    /// `1 + w` of a zero-centred head norm, as F32 in 128-lane deinterleaved order.
    fn lane_norm_plus1(&self, suffix: &str, len: u64) -> Result<Cow<'a, [u8]>, String> {
        let w = self.f32_1d(suffix, len)?;
        let mut perm = vec![0.0f32; w.len()];
        for (i, &v) in w.iter().enumerate() {
            let dst = perm.get_mut(lane256(i as u64) as usize).ok_or_else(|| {
                format!("'{suffix}': {len} channels do not fill whole 128-lane groups")
            })?;
            *dst = 1.0 + v;
        }
        Ok(Cow::Owned(f32_bytes(&perm)))
    }

    /// Hyper-connection tensor `what` (`norm_w`, `W_dn`, `W_up`, `W_inj`) of module `module`
    /// (the full name prefix, e.g. `layers.3.attn_hyper_connection.`).
    fn hc_tensor(&self, module: &str, what: &str) -> Result<Cow<'a, [u8]>, String> {
        let (_, s, rw) = self.hc_dims()?;
        let lr = self.q4()?.hc_lowrank;
        match what {
            "norm_w" => self.bf16(&format!("{module}hc_norm.weight"), &[rw]),
            "W_dn" => {
                self.bf16_div_streams(&format!("{module}input_mix_weight_down.weight"), &[lr, rw])
            }
            "W_up" => self.bf16(&format!("{module}input_mix_weight_up.weight"), &[rw, lr]),
            "W_inj" => {
                self.bf16_div_streams(&format!("{module}block_inject_weight.weight"), &[s, rw])
            }
            "W_dn_inj" => {
                let dn = self.hc_tensor(module, "W_dn")?;
                let inj = self.hc_tensor(module, "W_inj")?;
                let mut out = Vec::with_capacity(dn.len() + inj.len());
                out.extend_from_slice(&dn);
                out.extend_from_slice(&inj);
                Ok(Cow::Owned(out))
            }
            _ => Err(format!("unknown hyper-connection tensor '{what}'")),
        }
    }

    /// The PLE conv taps `[RW, 1, K]` as F32 `[K, RW]`, channels in 128-lane deinterleaved order.
    fn ple_conv(&self, lpfx: &str) -> Result<Cow<'a, [u8]>, String> {
        let (_, _, rw) = self.hc_dims()?;
        let k = self.q4()?.ple_conv_kernel_size;
        let (full, t) = self.tensor(&format!("{lpfx}ple.conv1d.weight"))?;
        if t.shape != [rw, 1, k] {
            return Err(format!(
                "weight '{full}' has shape {:?}, expected [{rw}, 1, {k}]",
                t.shape
            ));
        }
        let src = self.bytes(&full)?;
        let vals: Vec<f32> = match t.dtype.as_str() {
            "BF16" => src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect(),
            "F32" => src
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            other => {
                return Err(format!(
                    "weight '{full}' has dtype {other}, expected BF16 or F32"
                ));
            }
        };
        let (rw, k) = (rw as usize, k as usize);
        let mut out = vec![0.0f32; rw * k];
        for c in 0..rw {
            let cd = lane256(c as u64) as usize;
            if cd >= rw {
                return Err(format!(
                    "'{full}': {rw} channels do not fill whole 128-lane groups"
                ));
            }
            for tap in 0..k {
                out[tap * rw + cd] = vals[c * k + tap];
            }
        }
        Ok(Cow::Owned(f32_bytes(&out)))
    }

    /// Packs device tensor `name` into its exact device bytes (module docs); names that are not
    /// Qwen4's go to the shared packer.
    pub fn pack_weight(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        let pfx_mixer = "hyper_connection_mixer.";
        match name {
            "F_hc_norm_w" => return self.hc_tensor(pfx_mixer, "norm_w"),
            "F_hc_W_dn" => return self.hc_tensor(pfx_mixer, "W_dn"),
            "F_hc_W_up" => return self.hc_tensor(pfx_mixer, "W_up"),
            "q4_quarter" => {
                let v = f32_to_bf16_rne(self.inv_streams()?);
                return Ok(Cow::Owned(v.to_le_bytes().to_vec()));
            }
            "W_lm" => return self.pack_lm_head(),
            _ => {}
        }
        let Some((l, what)) = split_layer(name) else {
            return self.base.pack_weight(name);
        };
        if !Q4_LAYER_SUFFIXES.contains(&what) {
            return self.base.pack_weight(name);
        }
        if l as u64 >= self.spec.n_layers {
            return Err(format!(
                "'{name}': layer {l} of a model with {} layers",
                self.spec.n_layers
            ));
        }
        let lpfx = format!("layers.{l}.");
        let (h, _, rw) = self.hc_dims()?;
        let q4 = self.q4()?;
        let pe = q4.ple_embed_dim;
        let id = q4.indexer_head_dim;
        match what {
            "ahc_norm_w" | "ahc_W_dn" | "ahc_W_up" | "ahc_W_inj" | "ahc_W_dn_inj" => {
                self.hc_tensor(&format!("{lpfx}attn_hyper_connection."), &what[4..])
            }
            "mhc_norm_w" | "mhc_W_dn" | "mhc_W_up" | "mhc_W_inj" | "mhc_W_dn_inj" => {
                self.hc_tensor(&format!("{lpfx}mlp_hyper_connection."), &what[4..])
            }
            "W_ple_k" => self.bf16(&format!("{lpfx}ple.key_proj.weight"), &[rw, pe]),
            "W_ple_v" => self.bf16(&format!("{lpfx}ple.value_proj.weight"), &[h, pe]),
            "ple_nk_w" => self.bf16(&format!("{lpfx}ple.norm_key.weight"), &[rw]),
            "ple_nq_w" => self.bf16(&format!("{lpfx}ple.norm_query.weight"), &[rw]),
            "ple_nc_w" => self.bf16(&format!("{lpfx}ple.norm_conv.weight"), &[rw]),
            "ple_conv_w" => self.ple_conv(&lpfx),
            "W_iqk" => {
                let heads = crate::core::qwen4::qsa_proj_dim(
                    q4.indexer_n_heads,
                    q4.indexer_kv_heads,
                    id,
                )
                .ok_or("QSA indexer projection width overflow")?;
                self.bf16(
                    &format!("{lpfx}self_attn.indexer.index_qk_proj.weight"),
                    &[heads, h],
                )
            }
            "iqn_w" => {
                self.lane_norm_plus1(&format!("{lpfx}self_attn.indexer.q_layernorm.weight"), id)
            }
            "ikn_w" => {
                self.lane_norm_plus1(&format!("{lpfx}self_attn.indexer.k_layernorm.weight"), id)
            }
            "W_qkvzba" => self.concat_weights(&[&format!("L{l}_W_qkvz"), &format!("L{l}_W_ba")]),
            "W_qkv_iqk" => self.concat_weights(&[
                &format!("L{l}_W_qg"),
                &format!("L{l}_W_k"),
                &format!("L{l}_W_v"),
                &format!("L{l}_W_iqk"),
            ]),
            "W_qkv" => self.concat_weights(&[
                &format!("L{l}_W_qg"),
                &format!("L{l}_W_k"),
                &format!("L{l}_W_v"),
            ]),
            "W_qkv_scale" => self.concat_weights(&[
                &format!("L{l}_W_qg_scale"),
                &format!("L{l}_W_k_scale"),
                &format!("L{l}_W_v_scale"),
            ]),
            "W_gurs" => self.concat_weights(&[
                &format!("L{l}_W_gate"),
                &format!("L{l}_W_up"),
                &format!("L{l}_W_router"),
                &format!("L{l}_W_sgate"),
            ]),
            "W_gu" => self.concat_weights(&[&format!("L{l}_W_gate"), &format!("L{l}_W_up")]),
            "W_gu_scale" => {
                self.concat_weights(&[&format!("L{l}_W_gate_scale"), &format!("L{l}_W_up_scale")])
            }
            "W_rsg" => self.concat_weights(&[&format!("L{l}_W_router"), &format!("L{l}_W_sgate")]),
            _ => unreachable!("every Qwen4 layer suffix is matched above"),
        }
    }

    /// Concatenates packed output-channel matrices (or per-channel scale vectors) along the
    /// output-channel axis.
    fn concat_weights(&self, names: &[&str]) -> Result<Cow<'a, [u8]>, String> {
        let mut parts = Vec::with_capacity(names.len());
        let mut total = 0usize;
        for &n in names {
            let p = self.pack_weight(n)?;
            total += p.len();
            parts.push(p);
        }
        let mut out = Vec::with_capacity(total);
        for p in parts {
            out.extend_from_slice(&p);
        }
        Ok(Cow::Owned(out))
    }

    /// The LM head: the checkpoint's `lm_head.weight` through the shared packer, or the token
    /// embedding of a model with tied embeddings that stores no head.
    fn pack_lm_head(&self) -> Result<Cow<'a, [u8]>, String> {
        if self.store.find("lm_head.weight").is_none() && self.spec.tie_word_embeddings {
            return self.base.pack_weight("embed_table");
        }
        self.base.pack_weight("W_lm")
    }

    /// The `{128, lmax}` F32 RoPE tables of the shared packer.
    pub fn build_rope_tables(&self, lmax: usize) -> (Vec<u8>, Vec<u8>) {
        self.base.build_rope_tables(lmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::fp8_pack::ExtPacker;
    use crate::engine::qwen4::ref_twin::test_ckpt::{Dims, Synth};

    fn rd_bf16(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()
    }

    fn rd_f32(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn scale_pow2_is_exact_and_keeps_specials() {
        let vals: [u16; 8] = [
            0x3F80, // 1
            0xC040, // -3
            0x3E2B, // 0.1669...
            0x7F80, // +inf
            0xFF80, // -inf
            0x7FC1, // NaN
            0x0000, // +0
            0x8000, // -0
        ];
        let src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out = bf16_scale_pow2(&src, 0.25);
        let got: Vec<u16> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        assert_eq!(got[0], 0x3E80); // 0.25
        assert_eq!(bf16_to_f32(got[1]), -0.75);
        assert_eq!(bf16_to_f32(got[2]), bf16_to_f32(0x3E2B) / 4.0);
        assert_eq!(got[3], 0x7F80);
        assert_eq!(got[4], 0xFF80);
        assert!(bf16_to_f32(got[5]).is_nan());
        assert_eq!(got[6], 0x0000);
        assert_eq!(got[7], 0x8000);
        // every finite normal BF16 value divided by 4 is exact (the exponent moves, the mantissa
        // does not), across the whole normal range above 2^-124
        for bits in 0u16..=0xFFFF {
            let v = bf16_to_f32(bits);
            if !v.is_finite() || v.abs() < f32::MIN_POSITIVE * 4.0 {
                continue;
            }
            let o = bf16_scale_pow2(&bits.to_le_bytes(), 0.25);
            assert_eq!(rd_bf16(&o)[0], v / 4.0, "bits {bits:#06x}");
        }
        // a non power of two rounds to nearest even
        let o = bf16_scale_pow2(&0x3F80u16.to_le_bytes(), 1.0 / 3.0);
        assert_eq!(
            u16::from_le_bytes([o[0], o[1]]),
            f32_to_bf16_rne(1.0 / 3.0)
        );
        // a trailing odd byte is dropped
        assert_eq!(bf16_scale_pow2(&[0x80, 0x3F, 0x11], 2.0).len(), 2);
    }

    #[test]
    fn names_are_q4_weights() {
        for n in [
            "F_hc_norm_w",
            "F_hc_W_dn",
            "F_hc_W_up",
            "q4_quarter",
            "rope_c",
            "rope_s",
            "zero_slot",
            "embed_table",
            "W_lm",
            "L0_ahc_norm_w",
            "L12_mhc_W_inj",
            "L1_W_ple_k",
            "L1_ple_conv_w",
            "L3_W_iqk",
            "L3_iqn_w",
            "L3_ikn_w",
            "L3_W_qg",
            "L0_W_qkvz",
            "L0_W_router",
            "L0_EW12",
        ] {
            assert!(is_q4_weight_or_table(n), "{n}");
        }
        for n in ["L_ahc_W_dn", "Lx_ahc_W_dn", "L1_ple_bogus", "F_hc_bogus", "hc_norm"] {
            assert!(!is_q4_weight_or_table(n), "{n}");
        }
        for n in [
            "L_ahc_norm_w",
            "L_ahc_W_dn",
            "L_mhc_W_up",
            "L_mhc_W_inj",
            "L_W_ple_k",
            "L_W_ple_v",
            "L_ple_nk_w",
            "L_ple_conv_w",
            "L_W_iqk",
            "L_iqn_w",
            "L_ikn_w",
            "L_W_qg",
            "L_W_router",
        ] {
            assert!(is_q4_generic_layer_weight(n), "{n}");
        }
        for n in ["L0_ahc_W_dn", "L_ple_bogus", "F_hc_norm_w"] {
            assert!(!is_q4_generic_layer_weight(n), "{n}");
        }
        assert_eq!(split_layer("L12_W_ple_k"), Some((12, "W_ple_k")));
        assert_eq!(split_layer("L_W_ple_k"), None);
        assert_eq!(split_layer("L+1_x"), None);
    }

    /// Every Qwen4 global, hyper-connection, PLE, QSA, Gated DeltaNet, attention and MoE tensor of
    /// a small checkpoint with the lane geometry of the kernels: sizes and transforms.
    #[test]
    fn packs_every_tensor_with_its_device_transform() {
        let syn = Synth::write("packer-all", Dims::lanes(), false);
        let spec = &syn.spec;
        let q4 = spec.qwen4.as_ref().unwrap();
        let store = &syn.store;
        let ext = ExtPacker::new(store, spec, Default::default(), None);
        let mut base = WeightPacker::new(store, spec);
        base.ext = Some(&ext);
        let p = Qwen4Packer::with_base(base, spec);
        let (h, s, lr) = (spec.hidden, q4.hc_count, q4.hc_lowrank);
        let rw = h * s;
        let pfx = spec.text_prefix.clone();
        let raw = |n: &str| store.tensor_data(&format!("{pfx}{n}")).unwrap().into_owned();
        let pk = |n: &str| p.pack_weight(n).unwrap_or_else(|e| panic!("{n}: {e}")).into_owned();

        // -- globals
        assert_eq!(pk("F_hc_norm_w"), raw("hyper_connection_mixer.hc_norm.weight"));
        assert_eq!(pk("F_hc_norm_w").len() as u64, rw * 2);
        let dn = pk("F_hc_W_dn");
        assert_eq!(dn.len() as u64, lr * rw * 2);
        let src = rd_bf16(&raw("hyper_connection_mixer.input_mix_weight_down.weight"));
        for (a, b) in rd_bf16(&dn).iter().zip(&src) {
            assert_eq!(*a, *b / 4.0);
        }
        assert_eq!(pk("F_hc_W_up"), raw("hyper_connection_mixer.input_mix_weight_up.weight"));
        assert_eq!(pk("q4_quarter"), 0x3E80u16.to_le_bytes());
        assert_eq!(
            pk("embed_table"),
            raw("embed_tokens.weight")
        );
        assert_eq!(pk("W_lm"), store.tensor_data("lm_head.weight").unwrap().as_ref());
        assert_eq!(pk("zero_slot"), [0u8; 4]);

        for l in 0..spec.n_layers as usize {
            let lp = format!("layers.{l}.");
            // -- hyper-connections
            for (tag, module) in [("ahc", "attn_hyper_connection"), ("mhc", "mlp_hyper_connection")] {
                let m = format!("{lp}{module}.");
                assert_eq!(pk(&format!("L{l}_{tag}_norm_w")), raw(&format!("{m}hc_norm.weight")));
                assert_eq!(
                    pk(&format!("L{l}_{tag}_W_up")),
                    raw(&format!("{m}input_mix_weight_up.weight"))
                );
                for (what, rows) in [("W_dn", lr), ("W_inj", s)] {
                    let ck = if what == "W_dn" {
                        "input_mix_weight_down"
                    } else {
                        "block_inject_weight"
                    };
                    let got = pk(&format!("L{l}_{tag}_{what}"));
                    assert_eq!(got.len() as u64, rows * rw * 2);
                    let want = rd_bf16(&raw(&format!("{m}{ck}.weight")));
                    for (a, b) in rd_bf16(&got).iter().zip(&want) {
                        assert_eq!(*a, *b / 4.0, "L{l}_{tag}_{what}");
                    }
                }
            }
            // -- PLE (layer index 1 only)
            if q4.ple_layer_ids.contains(&(l as u64 + 1)) {
                let pe = q4.ple_embed_dim;
                assert_eq!(pk(&format!("L{l}_W_ple_k")).len() as u64, rw * pe * 2);
                assert_eq!(pk(&format!("L{l}_W_ple_k")), raw(&format!("{lp}ple.key_proj.weight")));
                assert_eq!(pk(&format!("L{l}_W_ple_v")).len() as u64, h * pe * 2);
                for (n, ck) in [("nk", "norm_key"), ("nq", "norm_query"), ("nc", "norm_conv")] {
                    assert_eq!(
                        pk(&format!("L{l}_ple_{n}_w")),
                        raw(&format!("{lp}ple.{ck}.weight"))
                    );
                }
                let conv = rd_f32(&pk(&format!("L{l}_ple_conv_w")));
                let k = q4.ple_conv_kernel_size as usize;
                assert_eq!(conv.len(), rw as usize * k);
                let src = rd_bf16(&raw(&format!("{lp}ple.conv1d.weight")));
                for c in 0..rw as usize {
                    // lane order: f32 index 128 b + j holds channel 128 b + 2 j (j < 64) or
                    // 128 b + 2 (j - 64) + 1 (ple_conv_gaudi2.c)
                    let (b, r) = (c / 128, c % 128);
                    let j = if r % 2 == 0 { r / 2 } else { 64 + r / 2 };
                    for tap in 0..k {
                        assert_eq!(conv[tap * rw as usize + b * 128 + j], src[c * k + tap]);
                    }
                }
            } else {
                assert!(p.pack_weight(&format!("L{l}_W_ple_k")).is_err());
            }
            if spec.is_full_attention_layer(l) {
                // -- QSA indexer
                let id = q4.indexer_head_dim;
                let iqk = (q4.indexer_n_heads + q4.indexer_kv_heads) * id;
                assert_eq!(pk(&format!("L{l}_W_iqk")).len() as u64, iqk * h * 2);
                assert_eq!(
                    pk(&format!("L{l}_W_iqk")),
                    raw(&format!("{lp}self_attn.indexer.index_qk_proj.weight"))
                );
                for (n, ck) in [("iqn_w", "q_layernorm"), ("ikn_w", "k_layernorm")] {
                    let got = rd_f32(&pk(&format!("L{l}_{n}")));
                    let w = rd_bf16(&raw(&format!("{lp}self_attn.indexer.{ck}.weight")));
                    assert_eq!(got.len() as u64, id);
                    for (i, &wi) in w.iter().enumerate() {
                        let (b, r) = (i / 128, i % 128);
                        let j = if r % 2 == 0 { r / 2 } else { 64 + r / 2 };
                        assert_eq!(got[b * 128 + j], 1.0 + wi, "{n}[{i}]");
                    }
                }
                // -- gated attention (shared packer)
                let (nh, nkv, dh) = (spec.n_heads, spec.n_kv_heads, spec.head_dim);
                assert_eq!(pk(&format!("L{l}_W_qg")).len() as u64, 2 * nh * dh * h * 2);
                assert_eq!(pk(&format!("L{l}_W_k")).len() as u64, nkv * dh * h * 2);
                assert_eq!(pk(&format!("L{l}_W_v")).len() as u64, nkv * dh * h * 2);
                assert_eq!(pk(&format!("L{l}_W_o")).len() as u64, h * nh * dh * 2);
                assert_eq!(pk(&format!("L{l}_qn_w")).len() as u64, dh * 4);
                assert_eq!(pk(&format!("L{l}_kn_w")).len() as u64, dh * 4);
            } else {
                assert!(p.pack_weight(&format!("L{l}_W_iqk")).is_err());
                // -- Gated DeltaNet (shared packer)
                let (qkv, qkvz) = (spec.gdn_qkv_dim(), spec.gdn_qkvz_dim());
                let hvp = spec.gdn_hvp();
                assert_eq!(pk(&format!("L{l}_W_qkvz")).len() as u64, qkvz * h * 2);
                assert_eq!(pk(&format!("L{l}_W_ba")).len() as u64, spec.gdn_ba_dim() * h * 2);
                assert_eq!(pk(&format!("L{l}_conv_w")).len() as u64, qkv * 4 * 4);
                assert_eq!(pk(&format!("L{l}_conv_b")).len() as u64, qkv * 4);
                assert_eq!(pk(&format!("L{l}_A_log")).len() as u64, hvp * 4);
                assert_eq!(pk(&format!("L{l}_dt_bias")).len() as u64, hvp * 4);
                assert_eq!(pk(&format!("L{l}_norm_w")).len() as u64, spec.gdn_v_dim * 4);
                assert_eq!(
                    pk(&format!("L{l}_W_o")).len() as u64,
                    h * spec.gdn_v_heads * spec.gdn_v_dim * 2
                );
            }
            // -- MoE (extension packer behind the shared packer)
            let (ne, ef, sf) = (spec.n_experts, spec.moe_intermediate, spec.shared_expert_intermediate);
            assert_eq!(pk(&format!("L{l}_W_router")), raw(&format!("{lp}mlp.gate.weight")));
            assert_eq!(pk(&format!("L{l}_W_router")).len() as u64, ne * h * 2);
            assert_eq!(pk(&format!("L{l}_W_sgate")).len() as u64, h * 2);
            let ew12 = pk(&format!("L{l}_EW12"));
            assert_eq!(ew12.len() as u64, ne * 2 * ef * h * 2);
            // stacked per expert: its gate rows then its up rows = the fused tensor's rows
            assert_eq!(ew12, raw(&format!("{lp}mlp.experts.gate_up_proj")));
            assert_eq!(pk(&format!("L{l}_EW3")), raw(&format!("{lp}mlp.experts.down_proj")));
            // wide (dense-masked) form: every expert, then the shared expert
            let wg = pk(&format!("L{l}_W_gate"));
            assert_eq!(wg.len() as u64, (ne * ef + sf) * h * 2);
            let gu = raw(&format!("{lp}mlp.experts.gate_up_proj"));
            let row = (h * 2) as usize;
            let (efu, neu) = (ef as usize, ne as usize);
            for e in 0..neu {
                let at = e * efu * row;
                assert_eq!(&wg[at..at + efu * row], &gu[2 * e * efu * row..(2 * e + 1) * efu * row]);
            }
            assert_eq!(
                &wg[neu * efu * row..],
                &raw(&format!("{lp}mlp.shared_expert.gate_proj.weight"))[..]
            );
            assert_eq!(pk(&format!("L{l}_W_up")).len() as u64, (ne * ef + sf) * h * 2);
            assert_eq!(pk(&format!("L{l}_W_down")).len() as u64, h * (ne * ef + sf) * 2);
        }
        // names out of range or unknown are refused
        assert!(p.pack_weight(&format!("L{}_ahc_W_dn", spec.n_layers)).is_err());
        assert!(p.pack_weight("L0_bogus").is_err());
        assert!(p.pack_weight("bogus").is_err());
        // RoPE tables are the shared packer's
        let (c, sn) = p.build_rope_tables(4);
        assert_eq!((c.len(), sn.len()), (128 * 4 * 4, 128 * 4 * 4));
        assert_eq!((c.clone(), sn.clone()), p.base.build_rope_tables(4));
        syn.cleanup();
    }

    #[test]
    fn tied_embeddings_serve_as_the_lm_head() {
        let syn = Synth::write("packer-tied", Dims::lanes(), true);
        assert!(syn.spec.tie_word_embeddings);
        assert!(syn.store.find("lm_head.weight").is_none());
        let p = Qwen4Packer::new(&syn.store, &syn.spec);
        assert_eq!(
            p.pack_weight("W_lm").unwrap(),
            p.pack_weight("embed_table").unwrap()
        );
        // untied without a head: refused
        let mut untied = syn.spec.clone();
        untied.tie_word_embeddings = false;
        assert!(Qwen4Packer::new(&syn.store, &untied).pack_weight("W_lm").is_err());
        syn.cleanup();
    }

    #[test]
    fn an_indexer_norm_off_the_lane_grid_is_refused() {
        // the twin geometry has a 32-channel indexer head: no whole 128-lane group
        let syn = Synth::write("packer-offgrid", Dims::tiny(), false);
        let p = Qwen4Packer::new(&syn.store, &syn.spec);
        let e = p.pack_weight("L3_iqn_w").unwrap_err();
        assert!(e.contains("128-lane"), "{e}");
        // the hyper-connection tensors of the same model pack
        assert!(p.pack_weight("L3_ahc_W_dn").is_ok());
        syn.cleanup();
    }

    #[test]
    fn ple_conv_accepts_f32_weights() {
        let syn = Synth::write("packer-ple-f32", Dims::lanes(), false);
        let rw = (syn.spec.qwen4.as_ref().unwrap().hc_count * syn.spec.hidden) as usize;
        let k = syn.spec.qwen4.as_ref().unwrap().ple_conv_kernel_size as usize;
        let f32_vals: Vec<f32> = (0..rw * k).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dir = std::env::temp_dir().join(format!(
            "gaudium-packer-ple-f32-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let key = "model.language_model.layers.1.ple.conv1d.weight";
        let header = format!(
            "{{\"{key}\":{{\"dtype\":\"F32\",\"shape\":[{rw},1,{k}],\"data_offsets\":[0,{}]}}}}\n",
            f32_raw.len()
        );
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&f32_raw);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        let store = SafetensorsStore::open(&dir).unwrap();
        let p = Qwen4Packer::new(&store, &syn.spec);
        let packed = p.pack_weight("L1_ple_conv_w").unwrap();
        assert_eq!(packed.len(), rw * k * 4);
        let got: Vec<f32> = packed
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        for c in 0..rw {
            let cd = lane256(c as u64) as usize;
            for tap in 0..k {
                assert_eq!(got[tap * rw + cd], f32_vals[c * k + tap]);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        syn.cleanup();
    }
}

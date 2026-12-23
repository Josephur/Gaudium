//! FP8-143 dense weights with one power-of-two scale per matrix, and the scale table that cancels
//! those scales on the card without a dequantising pass.
//!
//! Shared by engines whose GEMMs run at exponent biases 7/7, so that every product leaves the
//! power-of-two factor `2^(ka + kb)` on its BF16 output. Usable by a model whose layer
//!
//! - normalises the query and key heads and both sub-layer outputs (post norms) scale-invariantly:
//!   the Q, K, `o_proj` and `down_proj` factors vanish there;
//! - uses V and the MLP up projection linearly: their factors move into the next cast scale;
//! - applies its attention and MLP gates through a non-linearity: the kernel rescales them first.
//!
//! A layer without post norms (residual added straight from `o_proj` / `down_proj`) needs the
//! per-row dequantising form of [`super::fp8_pack`] instead.
//!
//! Activation scales come from the model's table (`L<l>_{h, core, h2, m}`,
//! [`super::fp8_graph::ActCalibrator`]); [`layer_table`] writes the factors into the `[64] f32`
//! table (slots [`sidx`]) that the FP8 producer kernels read.
use super::fp8_pack::e4m3_rne;
use crate::fp8::{bf16_to_f32, cache_map_fp8, cache_store_fp8, FP8_MAX};
use crate::engine::{fp8_pack, EngineConfig};
use crate::fp8::ActScale;
use crate::model_spec::ModelSpec;
use crate::safetensors::MappedShard;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What an FP8 weight upload needs beyond the checkpoint.
pub(crate) struct Fp8Files {
    /// The model's activation-scale table (`L<l>_{h, core, h2, m}`).
    pub(crate) act: BTreeMap<String, ActScale>,
    /// Optional directory of quantised matrices (`--fp8-cache`).
    pub(crate) cache: Option<PathBuf>,
}

impl Fp8Files {
    /// The files of a load of `spec`, none when it runs BF16 weights. `calibrate` is the command
    /// that writes a missing table.
    pub(crate) fn of(cfg: &EngineConfig, spec: &ModelSpec, calibrate: &str) -> Result<Option<Self>, String> {
        if !spec.fp8_weights {
            return Ok(None);
        }
        let path = fp8_pack::act_path_of(cfg);
        let act = fp8_pack::load_act_table(&path, spec).map_err(|e| format!("{e} ({calibrate})"))?;
        if cfg.verbose {
            eprintln!(
                "[gaudium] precision: FP8 dense projections (one power-of-two scale per matrix), {} activation sites from {}",
                act.len(),
                path.display()
            );
        }
        Ok(Some(Self { act, cache: fp8_pack::cache_dir_of(cfg) }))
    }
}

/// Scale-table slots of one layer (`[64] f32`).
pub(crate) mod sidx {
    /// Cast scale of the attention input (`2^k`, attention-input norm output).
    pub(crate) const ATTN_IN: u32 = 0;
    /// Rescale of the attention gate projection before the sigmoid.
    pub(crate) const ATTN_GATE: u32 = 1;
    /// Cast scale of the gated attention output (`o_proj` input), over the V factor.
    pub(crate) const AO: u32 = 2;
    /// Cast scale of the MLP input (pre-feed-forward norm output).
    pub(crate) const MLP_IN: u32 = 3;
    /// Rescale of the MLP gate projection before silu.
    pub(crate) const MLP_GATE: u32 = 4;
    /// Cast scale of the SwiGLU output (`down_proj` input), over the up factor.
    pub(crate) const ACT: u32 = 5;
}

/// Per-tensor power-of-two scale exponent: the largest `kb` with `amax * 2^kb <= 240`.
// TODO(rusty-bends-overhaul): kb is the largest integer with amax * 2^kb <= FP8_MAX (no saturation).
pub(crate) fn pow2_exponent(amax: f32) -> i32 {
    if !(amax.is_finite() && amax > 0.0) {
        return 0;
    }
    let mut k = (FP8_MAX / amax).log2().floor() as i32;
    while amax * 2f32.powi(k) > FP8_MAX {
        k -= 1;
    }
    while amax * 2f32.powi(k + 1) <= FP8_MAX {
        k += 1;
    }
    k
}

fn bf16_at(src: &[u8], i: usize) -> f32 {
    bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]))
}

/// Quantises a BF16 matrix to FP8-143 with one power-of-two scale: returns the codes and `kb`
/// (`W8 = e4m3_rne(W * 2^kb)`). Runs on every host core.
pub(crate) fn quantize_pow2(src: &[u8]) -> Result<(Vec<u8>, i32), String> {
    if src.len() % 2 != 0 {
        return Err("BF16 tensor has an odd byte count".into());
    }
    let n = src.len() / 2;
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get()).clamp(1, 32);
    let per = n.div_ceil(threads).max(1 << 16);
    let amax = std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .step_by(per)
            .map(|lo| {
                s.spawn(move || {
                    let hi = (lo + per).min(n);
                    (lo..hi).fold(0f32, |m, i| {
                        let v = bf16_at(src, i).abs();
                        if v.is_nan() { f32::INFINITY } else { m.max(v) }
                    })
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap_or(f32::INFINITY)).fold(0f32, f32::max)
    });
    if !amax.is_finite() {
        return Err("BF16 tensor holds a NaN or infinity".into());
    }
    let kb = pow2_exponent(amax);
    let scale = 2f32.powi(kb);
    let mut out = vec![0u8; n];
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                let lo = ci * per;
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = e4m3_rne(bf16_at(src, lo + j) * scale);
                }
            });
        }
    });
    Ok((out, kb))
}

/// The FP8 codes of one matrix: quantised by this load, or mapped from the FP8 cache.
pub(crate) enum Codes {
    Owned(Vec<u8>),
    Mapped(MappedShard),
}

impl Codes {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped(m) => m.as_bytes(),
        }
    }
}

/// [`quantize_pow2`] of an `[n, k]` BF16 matrix through the optional FP8 cache directory
/// (`--fp8-cache`): entry `<name>_onescale`, in the house format with the one scale repeated per
/// row, so it cannot be taken for a per-row entry of the same matrix. `src` is read only when the
/// directory does not hold the matrix.
// TODO(rusty-bends-overhaul): a cache entry is used only when all n scales are one power of two.
pub(crate) fn load_matrix<'a>(
    cache: Option<&Path>,
    name: &str,
    n: usize,
    k: usize,
    src: impl FnOnce() -> Result<Cow<'a, [u8]>, String>,
) -> Result<(Codes, i32), String> {
    let entry = format!("{name}_onescale");
    if let Some(dir) = cache {
        let hit = cache_map_fp8(dir, &entry, n, k)
            .map_err(|e| format!("read FP8 cache entry {entry}: {e}"))?;
        if let Some((codes, scale)) = hit {
            let kb = one_exponent(&scale)
                .ok_or_else(|| format!("FP8 cache entry {entry} does not hold one power-of-two scale"))?;
            return Ok((Codes::Mapped(codes), kb));
        }
    }
    let src = src()?;
    if src.len() != 2 * n * k {
        return Err(format!("{name}: {} bytes are not a BF16 [{n}, {k}] matrix", src.len()));
    }
    let (w8, kb) = quantize_pow2(&src).map_err(|e| format!("{name}: {e}"))?;
    if let Some(dir) = cache {
        cache_store_fp8(dir, &entry, &w8, &vec![2f32.powi(-kb); n])
            .map_err(|e| format!("write FP8 cache entry {entry} in {}: {e}", dir.display()))?;
    }
    Ok((Codes::Owned(w8), kb))
}

/// `kb` when every dequantising scale is the same normal `2^-kb`.
fn one_exponent(scale: &[f32]) -> Option<i32> {
    let &s = scale.first()?;
    let bits = s.to_bits();
    (s.is_normal() && s > 0.0 && bits.trailing_zeros() >= 23 && scale.iter().all(|x| x.to_bits() == bits))
        .then(|| 127 - (bits >> 23) as i32)
}

/// Per-tensor scale exponents of one layer's FP8 projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerKb {
    pub(crate) q: i32,
    pub(crate) k: i32,
    pub(crate) v: i32,
    pub(crate) gate: i32,
    pub(crate) o: i32,
    pub(crate) mlp_gate: i32,
    pub(crate) mlp_up: i32,
    pub(crate) mlp_down: i32,
}

/// The layer's `[64] f32` scale table (`sidx` slots 0..6, rest zero), after checking that
/// every factor left on a BF16 product stays where the scale-invariant consumers tolerate it.
// TODO(rusty-bends-overhaul): every factor is a finite power of two; Q/K factors >= 2^-2 (RMS eps
// 1e-5 stays negligible), post-norm input factors in [2^-6, 2^60] (eps 1e-8, BF16 range).
pub(crate) fn layer_table(layer: usize, ka: [i32; 4], kb: LayerKb) -> Result<[f32; 64], String> {
    let [ka_in, k_ao, ka_mlp, k_act] = ka;
    let check = |what: &str, e: i32, lo: i32, hi: i32| -> Result<(), String> {
        if (lo..=hi).contains(&e) {
            Ok(())
        } else {
            Err(format!(
                "layer {layer}: FP8 {what} factor 2^{e} is outside [2^{lo}, 2^{hi}] (activation table or weights out of range)"
            ))
        }
    };
    check("query", ka_in + kb.q, -2, 60)?;
    check("key", ka_in + kb.k, -2, 60)?;
    check("value", ka_in + kb.v, -40, 60)?;
    check("o_proj output", k_ao + kb.o, -6, 60)?;
    check("down_proj output", k_act + kb.mlp_down, -6, 60)?;
    check("attention gate", ka_in + kb.gate, -60, 60)?;
    check("MLP gate", ka_mlp + kb.mlp_gate, -60, 60)?;
    check("MLP up", ka_mlp + kb.mlp_up, -60, 60)?;
    for (what, e) in [("attention input", ka_in), ("attention output", k_ao), ("MLP input", ka_mlp), ("MLP act", k_act)] {
        check(what, e, -60, 60)?;
    }
    let p = |e: i32| 2f32.powi(e);
    let mut t = [0f32; 64];
    t[sidx::ATTN_IN as usize] = p(ka_in);
    t[sidx::ATTN_GATE as usize] = p(-(ka_in + kb.gate));
    t[sidx::AO as usize] = p(k_ao - ka_in - kb.v);
    t[sidx::MLP_IN as usize] = p(ka_mlp);
    t[sidx::MLP_GATE as usize] = p(-(ka_mlp + kb.mlp_gate));
    t[sidx::ACT as usize] = p(k_act - ka_mlp - kb.mlp_up);
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::e4m3_to_f32;

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn pow2_exponent_is_the_largest_unsaturated_power() {
        for amax in [1e-4f32, 0.0123, 0.5, 1.0, 1.875, 3.0, 240.0, 241.0, 1e4] {
            let k = pow2_exponent(amax);
            assert!(amax * 2f32.powi(k) <= FP8_MAX, "{amax}");
            assert!(amax * 2f32.powi(k + 1) > FP8_MAX, "{amax}");
        }
        assert_eq!(pow2_exponent(0.0), 0);
        assert_eq!(pow2_exponent(f32::NAN), 0);
    }

    #[test]
    fn quantize_pow2_round_trips_within_fp8_precision() {
        let vals: Vec<f32> = (0..300_000).map(|i| ((i as f32) * 0.37).sin() * 0.05).collect();
        let (w8, kb) = quantize_pow2(&bf16_bytes(&vals)).unwrap();
        assert_eq!(w8.len(), vals.len());
        assert_eq!(kb, pow2_exponent(0.05f32.max(vals.iter().fold(0f32, |m, v| m.max(v.abs())))));
        let inv = 2f32.powi(-kb);
        for (i, (&c, &x)) in w8.iter().zip(&vals).enumerate().step_by(97) {
            let xb = bf16_at(&bf16_bytes(&[x]), 0);
            let y = e4m3_to_f32(c) * inv;
            // e4m3: 3 mantissa bits -> relative error <= 2^-4 for normals, plus a subnormal floor.
            assert!((y - xb).abs() <= xb.abs() / 16.0 + 2f32.powi(-9) * inv, "{i}: {xb} vs {y}");
        }
        assert!(quantize_pow2(&bf16_bytes(&[1.0, f32::NAN])).is_err());
    }

    #[test]
    fn layer_table_cancels_the_projection_factors() {
        let kb = LayerKb { q: 7, k: 7, v: 6, gate: 8, o: 7, mlp_gate: 6, mlp_up: 6, mlp_down: 7 };
        let t = layer_table(3, [-1, 2, 0, 3], kb).unwrap();
        assert_eq!(t[0], 0.5);
        // gate: (gate * 2^(ka_in + kb_gate)) * gs == gate
        assert_eq!(t[1] * 2f32.powi(-1 + 8), 1.0);
        // ao: (ao * 2^(ka_in + kb_v)) * cs_ao == ao * 2^k_ao
        assert_eq!(t[2] * 2f32.powi(-1 + 6), 4.0);
        assert_eq!(t[3], 1.0);
        assert_eq!(t[4] * 2f32.powi(6), 1.0);
        assert_eq!(t[5] * 2f32.powi(6), 8.0);
        assert!(t[6..].iter().all(|&x| x == 0.0));
        let bad = LayerKb { q: -5, ..kb };
        assert!(layer_table(3, [0, 0, 0, 0], bad).is_err());
        assert!(layer_table(3, [0, -20, 0, 0], kb).is_err());
    }

    #[test]
    fn a_cached_matrix_is_the_quantised_one() {
        let dir = std::env::temp_dir().join(format!("gaudium-onescale-{}", std::process::id()));
        let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.013).collect();
        let src = bf16_bytes(&vals);
        let (want, kb) = quantize_pow2(&src).unwrap();
        for hit in [false, true] {
            let (codes, k) = load_matrix(Some(&dir), "L0_q", 4, 16, || Ok(src.as_slice().into())).unwrap();
            assert_eq!(matches!(codes, Codes::Mapped(_)), hit);
            assert_eq!((codes.as_bytes(), k), (&want[..], kb));
        }
        // Another shape, or per-row scales under the entry's name, is never used as one scale.
        assert!(load_matrix(None, "L0_q", 4, 15, || Ok(src.as_slice().into())).is_err());
        cache_store_fp8(&dir, "L1_q_onescale", &want, &[0.5, 0.5, 0.25, 0.5]).unwrap();
        assert!(load_matrix(Some(&dir), "L1_q", 4, 16, || Ok(src.as_slice().into())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(one_exponent(&[0.125; 3]), Some(3));
        assert_eq!(one_exponent(&[4.0]), Some(-2));
        assert_eq!(one_exponent(&[0.3; 3]), None);
        assert_eq!(one_exponent(&[]), None);
    }
}

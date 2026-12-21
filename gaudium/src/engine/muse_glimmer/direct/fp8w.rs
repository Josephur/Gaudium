//! FP8 dense weights for Muse Glimmer Direct-SCAL (`--precision fp8`).
//!
//! Every dense projection is one FP8-143 matrix with a single power-of-two scale
//! (`W8 = e4m3(W * 2^kb)`), and every MME A operand is cast to FP8 with a static
//! power-of-two scale from the model's activation table (`L<l>_{h, core, h2, m}`).
//! The FP8 GEMMs run with exponent biases 7/7, so each product leaves a power-of-two
//! factor on its BF16 output. The factors cancel without extra launches:
//!
//! - Q and K pass a weightless per-head RMSNorm (scale-invariant);
//! - `o_proj` and `down_proj` outputs pass the post norms (scale-invariant);
//! - V's factor flows linearly into the attention output and is folded into the
//!   `o_proj` input cast scale; the MLP up factor likewise into the `down_proj` input scale;
//! - only the two gates (attention gate, MLP gate) are rescaled before their sigmoid / silu.
//!
//! [`layer_table`] writes those six factors into the layer's `[64] f32` scale table
//! (`catalog::sidx`), read by the FP8 producer kernels.
use crate::fp8::ActScale;
use std::collections::BTreeMap;

/// Largest finite FP8-143 magnitude.
const FP8_MAX: f32 = 240.0;

/// Calibration headroom: activation scales leave `amax * MARGIN` below the FP8 maximum.
pub(super) const ACT_MARGIN: f32 = 2.0;

/// The four activation sites of a layer, in table order: attention input, attention output
/// (o_proj input), MLP input, MLP intermediate (down_proj input).
pub(super) const SITES: [&str; 4] = ["h", "core", "h2", "m"];

/// Per-tensor power-of-two scale exponent: the largest `kb` with `amax * 2^kb <= 240`.
// TODO(rusty-bends-overhaul): kb is the largest integer with amax * 2^kb <= FP8_MAX (no saturation).
pub(super) fn pow2_exponent(amax: f32) -> i32 {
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
    f32::from_bits(u32::from(u16::from_le_bytes([src[2 * i], src[2 * i + 1]])) << 16)
}

/// Quantises a BF16 matrix to FP8-143 with one power-of-two scale: returns the codes and `kb`
/// (`W8 = e4m3_rne(W * 2^kb)`). Runs on every host core.
pub(super) fn quantize_pow2(src: &[u8]) -> Result<(Vec<u8>, i32), String> {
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
                    *o = crate::engine::fp8_pack::e4m3_rne(bf16_at(src, lo + j) * scale);
                }
            });
        }
    });
    Ok((out, kb))
}

/// Per-tensor scale exponents of one layer's FP8 projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LayerKb {
    pub(super) q: i32,
    pub(super) k: i32,
    pub(super) v: i32,
    pub(super) gate: i32,
    pub(super) o: i32,
    pub(super) mlp_gate: i32,
    pub(super) mlp_up: i32,
    pub(super) mlp_down: i32,
}

/// The activation cast exponents of one layer (`SITES` order).
pub(super) fn layer_act(act: &BTreeMap<String, ActScale>, layer: usize) -> Result<[i32; 4], String> {
    let mut k = [0i32; 4];
    for (i, s) in SITES.iter().enumerate() {
        let site = format!("L{layer}_{s}");
        k[i] = act
            .get(&site)
            .ok_or_else(|| format!("activation-scale table has no site {site}"))?
            .k;
    }
    Ok(k)
}

/// The layer's `[64] f32` scale table (`catalog::sidx` slots 0..6, rest zero), after checking that
/// every factor left on a BF16 product stays where the scale-invariant consumers tolerate it.
// TODO(rusty-bends-overhaul): every factor is a finite power of two; Q/K factors >= 2^-2 (RMS eps
// 1e-5 stays negligible), post-norm input factors in [2^-6, 2^60] (eps 1e-8, BF16 range).
pub(super) fn layer_table(layer: usize, ka: [i32; 4], kb: LayerKb) -> Result<[f32; 64], String> {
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
    t[super::catalog::sidx::ATTN_IN as usize] = p(ka_in);
    t[super::catalog::sidx::ATTN_GATE as usize] = p(-(ka_in + kb.gate));
    t[super::catalog::sidx::AO as usize] = p(k_ao - ka_in - kb.v);
    t[super::catalog::sidx::MLP_IN as usize] = p(ka_mlp);
    t[super::catalog::sidx::MLP_GATE as usize] = p(-(ka_mlp + kb.mlp_gate));
    t[super::catalog::sidx::ACT as usize] = p(k_act - ka_mlp - kb.mlp_up);
    Ok(t)
}

/// Running activation statistics of a calibration load: per layer and site, the maximum
/// magnitude and the sum of squares over every measured row.
#[derive(Clone, Debug)]
pub(super) struct Calibration {
    amax: Vec<[f32; 4]>,
    sumsq: Vec<[f64; 4]>,
    count: Vec<[u64; 4]>,
}

impl Calibration {
    pub(super) fn new(layers: usize) -> Self {
        Self {
            amax: vec![[0.0; 4]; layers],
            sumsq: vec![[0.0; 4]; layers],
            count: vec![[0; 4]; layers],
        }
    }

    /// Folds `rows` valid rows of a `[width, ROWS]` BF16 buffer (row-major, `width` per row).
    pub(super) fn fold(&mut self, layer: usize, site: usize, bf16: &[u8], width: usize, rows: usize) {
        let n = (width * rows).min(bf16.len() / 2);
        let (mut m, mut ss) = (self.amax[layer][site], 0f64);
        for i in 0..n {
            let v = bf16_at(bf16, i);
            let a = if v.is_nan() { f32::INFINITY } else { v.abs() };
            m = m.max(a);
            ss += f64::from(v) * f64::from(v);
        }
        self.amax[layer][site] = m;
        self.sumsq[layer][site] += ss;
        self.count[layer][site] += n as u64;
    }

    /// The activation table (`L<l>_{h, core, h2, m}`, `k` with [`ACT_MARGIN`] headroom).
    pub(super) fn table(&self) -> BTreeMap<String, ActScale> {
        let mut t = BTreeMap::new();
        for (l, (am, (ss, n))) in self.amax.iter().zip(self.sumsq.iter().zip(&self.count)).enumerate() {
            for (i, s) in SITES.iter().enumerate() {
                if n[i] == 0 {
                    continue;
                }
                let rms = (ss[i] / n[i] as f64).sqrt() as f32;
                t.insert(
                    format!("L{l}_{s}"),
                    ActScale { k: ActScale::compute_k(am[i], ACT_MARGIN), amax: am[i], rms },
                );
            }
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let y = crate::fp8::e4m3_to_f32(c) * inv;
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
    fn calibration_table_has_margin_and_rms() {
        let mut c = Calibration::new(2);
        c.fold(1, 2, &bf16_bytes(&[1.0, -3.0, 2.0, 100.0]), 2, 1);
        let t = c.table();
        assert_eq!(t.len(), 1);
        let a = t["L1_h2"];
        assert_eq!(a.amax, 3.0);
        assert_eq!(a.k, ActScale::compute_k(3.0, ACT_MARGIN));
        assert!(3.0 * 2f32.powi(a.k) * ACT_MARGIN <= FP8_MAX);
        assert!((a.rms - (5f32).sqrt()).abs() < 1e-6);
    }
}

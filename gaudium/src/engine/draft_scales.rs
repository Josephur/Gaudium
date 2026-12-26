//! FP8 input scales of a block drafter's layers, from its weights alone.
//!
//! An FP8 product needs its input inside +-240. E4M3 holds a number with the same relative error over
//! fourteen powers of two, so a scale has to be right to a few powers of two only: the usual size of an
//! input (its RMS as the norm in front of it and the matrices make it) is put just below 1. That leaves
//! more than 240 times the usual size before anything clips, and as much below it before a number loses
//! bits. No text has to be read for that, so every drafter has its scales as soon as it is loaded.
//! A drafter's format never decides a token: a clipped input can cost an accepted draft, no more.
use crate::fp8::bf16_to_f32;

/// Rows of a matrix the sizes are taken from: every one of this many.
const STRIDE: usize = 16;

/// The BF16 numbers of `bytes`.
fn numbers(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
}

fn rms(v: impl IntoIterator<Item = f64>) -> f64 {
    let (n, sum) = v.into_iter().fold((0u64, 0.0), |(n, sum), x| (n + 1, sum + x * x));
    (sum / n.max(1) as f64).sqrt()
}

/// The usual size of each sampled output of the BF16 `weights`, rows of `x.len()`, for an input whose
/// channels have the usual sizes `x`.
fn outputs(weights: &[u8], x: &[f64]) -> Vec<f64> {
    weights.chunks_exact(2 * x.len()).step_by(STRIDE).map(|row| numbers(row).zip(x).map(|(w, x)| (f64::from(w) * x).powi(2)).sum::<f64>().sqrt()).collect()
}

/// The power of two that puts the usual size `size` into [1/2, 1).
// TODO(rusty-bends-overhaul): the result and its inverse are normal BF16 powers of two.
fn scale(size: f64) -> Result<f32, String> {
    let k = -size.log2().floor() - 1.0;
    if !size.is_finite() || size <= 0.0 || k.abs() > 60.0 {
        return Err(format!("a drafter layer whose inputs have the size {size:e} has no FP8 scale"));
    }
    Ok(2f32.powi(k as i32))
}

/// The usual size of every channel behind an RMS norm with the BF16 weights `norm` and the taps of a
/// convolution over it, FP32 rows of a gain each (`None`: no convolution).
fn normed(norm: &[u8], taps: Option<&[u8]>) -> Vec<f64> {
    let mut x: Vec<f64> = numbers(norm).map(|w| f64::from(w).abs()).collect();
    if let Some(taps) = taps {
        let taps: Vec<f64> = numbers(taps).map(f64::from).collect();
        let n = x.len();
        for (i, x) in x.iter_mut().enumerate() {
            *x *= taps.iter().skip(i).step_by(n).map(|t| t * t).sum::<f64>().sqrt();
        }
    }
    x
}

/// The input scale of a product behind an RMS norm with the BF16 weights `norm`.
pub(crate) fn behind_norm(norm: &[u8]) -> Result<f32, String> {
    scale(rms(normed(norm, None)))
}

/// The BF16 weights of a drafter layer that decide the sizes of its products' inputs.
pub(crate) struct Layer<'a> {
    /// The norm in front of the attention and the taps of the convolution behind it.
    pub attention: (&'a [u8], Option<&'a [u8]>),
    /// The value matrix (`None`: values with a norm of their own, of the usual size 1).
    pub values: Option<&'a [u8]>,
    pub mlp: (&'a [u8], Option<&'a [u8]>),
    pub gate: &'a [u8],
    pub up: &'a [u8],
}

impl Layer<'_> {
    /// The input scales of the Q / K / V products, the output product, the gate and up products and
    /// the down product.
    pub(crate) fn scales(&self) -> Result<[f32; 4], String> {
        let [x, y] = [self.attention, self.mlp].map(|(norm, taps)| normed(norm, taps));
        let whole = |w: &[u8], x: &[f64]| !x.is_empty() && !w.is_empty() && w.len().is_multiple_of(2 * x.len());
        if !(self.values.is_none_or(|v| whole(v, &x)) && whole(self.gate, &y) && self.up.len() == self.gate.len() && whole(self.up, &y)) {
            return Err("a drafter layer whose matrices do not fit its norms".into());
        }
        let gated = outputs(self.gate, &y).into_iter().zip(outputs(self.up, &y)).map(|(g, u)| g * u);
        // (an attention output is a mean of values, and SiLU or GELU halves what it lets through)
        Ok([scale(rms(x.iter().copied()))?, scale(self.values.map_or(1.0, |v| rms(outputs(v, &x))))?, scale(rms(y.iter().copied()))?, scale(rms(gated) / 2.0)?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::{f32_to_bf16_rne, FP8_MAX};

    fn bf16(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
        v.into_iter().flat_map(|x| f32_to_bf16_rne(x).to_le_bytes()).collect()
    }

    #[test]
    fn a_scale_puts_the_usual_size_below_one_and_leaves_room() {
        for size in [1e-6f64, 0.24, 0.5, 0.99, 1.0, 3.7, 4096.0] {
            let c = scale(size).unwrap();
            assert!((0.5..1.0).contains(&(size * f64::from(c))), "{size}: {c}");
            assert!(c.log2().fract() == 0.0 && size * 240.0 * f64::from(c) < f64::from(FP8_MAX) + 1e-9);
        }
        assert!([0.0, f64::NAN, f64::INFINITY, 1e-30].into_iter().all(|s| scale(s).is_err()));
    }

    #[test]
    fn the_scales_follow_the_weights() {
        let (hidden, inter) = (64usize, 128usize);
        let of = |norm: f32, matrix: f32, tap: f32| {
            let n = bf16(vec![norm; hidden]);
            let taps = bf16([tap, 0.0].into_iter().flat_map(|t| vec![t; hidden]));
            let m = |rows: usize| bf16((0..rows * hidden).map(|i| if i % 3 == 0 { matrix } else { -matrix }));
            let (v, g) = (m(32), m(inter));
            Layer { attention: (&n, Some(&taps)), values: Some(&v), mlp: (&n, None), gate: &g, up: &g }.scales()
        };
        // norm 1, matrix entries 1/8 over 64 channels: every output has the size 1, the gated product 1/2
        assert_eq!(of(1.0, 0.125, 1.0).unwrap(), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(of(4.0, 0.125, 1.0).unwrap(), [0.125, 0.125, 0.125, 0.0625]);
        assert_eq!(of(1.0, 0.125, 2.0).unwrap(), [0.25, 0.25, 0.5, 1.0]);
        let (n, g) = (bf16([4.0; 64]), bf16([0.125; 128 * 64]));
        assert_eq!(Layer { attention: (&n, None), values: None, mlp: (&n, None), gate: &g, up: &g }.scales().unwrap(), [0.125, 0.5, 0.125, 0.0625]);
        assert_eq!(behind_norm(&bf16([4.0; 8])).unwrap(), 0.125);
        assert!(of(0.0, 0.125, 1.0).is_err() && of(1.0, f32::NAN, 1.0).is_err());
        let (n, short) = (bf16([1.0; 4]), bf16([1.0; 6]));
        assert!(Layer { attention: (&n, None), values: Some(&short), mlp: (&n, None), gate: &n, up: &n }.scales().is_err());
    }
}

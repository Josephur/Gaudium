//! The log-mel features of the Gemma 4 audio frontend, as the model's feature extractor makes them
//! (16 kHz samples; half a frame of zeros before the clip; 320-sample frames every 160 samples
//! through a periodic Hann window; a 512-point FFT; magnitudes through 128 HTK mel filters from
//! 0 to 8000 Hz; `log(x + 0.001)`), for the frames whose window holds only real samples (the
//! others the extractor zeroes and masks, and the encoder never reads).
//!
//! The extractor multiplies the window in single precision and sums the filters in double; the
//! FFT here runs in double, so a value can differ from the reference's in its last float bits
//! (`tests/data/audio/make_audio_refs.py` and the test below measure it).

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::{FFT, HALF, HOP, MELS, MEL_FLOOR, RATE, WIN};

/// The periodic Hann window, in single precision as the extractor keeps it.
fn window() -> &'static [f32; WIN] {
    static W: OnceLock<[f32; WIN]> = OnceLock::new();
    W.get_or_init(|| {
        let mut w = [0f32; WIN];
        for (n, v) in w.iter_mut().enumerate() {
            *v = (0.5 - 0.5 * (2.0 * PI * n as f64 / WIN as f64).cos()) as f32;
        }
        w
    })
}

/// The HTK mel filter bank, `[bin][mel]` for the `FFT / 2 + 1` bins (no area normalisation).
fn filters() -> &'static Vec<[f64; MELS]> {
    static F: OnceLock<Vec<[f64; MELS]>> = OnceLock::new();
    F.get_or_init(|| {
        let mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let (lo, hi) = (mel(0.0), mel(f64::from(RATE) / 2.0));
        let n = MELS + 2;
        // numpy's linspace: start + i * step, the last point exactly the end
        let points: Vec<f64> = (0..n)
            .map(|i| if i == n - 1 { hz(hi) } else { hz(lo + i as f64 * ((hi - lo) / (n - 1) as f64)) })
            .collect();
        let bins = FFT / 2 + 1;
        let nyq = f64::from(RATE / 2);
        (0..bins)
            .map(|b| {
                let f = if b == bins - 1 { nyq } else { b as f64 * (nyq / (bins - 1) as f64) };
                let mut row = [0f64; MELS];
                for (m, v) in row.iter_mut().enumerate() {
                    let down = -(points[m] - f) / (points[m + 1] - points[m]);
                    let up = (points[m + 2] - f) / (points[m + 2] - points[m + 1]);
                    *v = down.min(up).max(0.0);
                }
                row
            })
            .collect()
    })
}

/// In-place radix-2 FFT of `FFT` complex values.
fn fft(re: &mut [f64; FFT], im: &mut [f64; FFT]) {
    let n = FFT;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// The log-mel rows (`MELS` values each, row-major) of the first `frames` frames of `samples`
/// (16 kHz). Frame i reads samples `[i * HOP - HALF, i * HOP - HALF + WIN)`, zeros before the
/// clip; the caller counts the frames with the verified rule, which keeps every read inside.
pub fn log_mel(samples: &[f32], frames: usize) -> Vec<f32> {
    let win = window();
    let bank = filters();
    let mut out = Vec::with_capacity(frames * MELS);
    let mut re = [0f64; FFT];
    let mut im = [0f64; FFT];
    for i in 0..frames {
        re.fill(0.0);
        im.fill(0.0);
        for (k, (r, &w)) in re.iter_mut().zip(win.iter()).enumerate() {
            let at = (i * HOP + k).checked_sub(HALF);
            let x = at.map_or(0.0, |a| samples[a]);
            *r = f64::from(x * w);
        }
        fft(&mut re, &mut im);
        let mut mel = [0f64; MELS];
        for (b, row) in bank.iter().enumerate() {
            // the extractor's magnitudes are single precision
            let mag = f64::from((re[b] * re[b] + im[b] * im[b]).sqrt() as f32);
            if mag == 0.0 {
                continue;
            }
            for (m, &f) in mel.iter_mut().zip(row.iter()) {
                *m += mag * f;
            }
        }
        out.extend(mel.iter().map(|&m| (m + MEL_FLOOR).ln() as f32));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_filter_bank_is_triangles_between_mel_points() {
        let bank = filters();
        assert_eq!(bank.len(), FFT / 2 + 1);
        // bin 0 is in no filter; every filter peaks at most at 1 and none is negative
        assert!(bank[0].iter().all(|&v| v == 0.0));
        // (the lowest filters are narrower than one bin and can miss every bin, as the
        // extractor's own bank does)
        let mut live = 0;
        for m in 0..MELS {
            let peak = bank.iter().map(|r| r[m]).fold(0.0f64, f64::max);
            assert!(peak <= 1.0, "{m}: {peak}");
            live += usize::from(peak > 0.0);
        }
        assert!(live > MELS - 8, "{live} filters reach a bin");
        assert!(bank.iter().all(|r| r.iter().all(|&v| v >= 0.0)));
    }

    #[test]
    fn the_fft_finds_a_bin_tone() {
        let mut re = [0f64; FFT];
        let mut im = [0f64; FFT];
        for (n, r) in re.iter_mut().enumerate() {
            *r = (2.0 * PI * 10.0 * n as f64 / FFT as f64).cos();
        }
        fft(&mut re, &mut im);
        let mag = |b: usize| (re[b] * re[b] + im[b] * im[b]).sqrt();
        assert!((mag(10) - FFT as f64 / 2.0).abs() < 1e-9);
        assert!(mag(11) < 1e-9 && mag(0) < 1e-9);
    }

    #[test]
    fn silence_is_the_floor() {
        let rows = log_mel(&[0.0; 1600], 9);
        assert_eq!(rows.len(), 9 * MELS);
        assert!(rows.iter().all(|&v| v == (MEL_FLOOR.ln() as f32)));
    }
}

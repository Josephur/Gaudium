//! Rounding to the formats of the card, and numbers that repeat.

use crate::engine::nemochonk::sparse::GAUDI2_FP8_143_MAX;

#[inline]
pub(super) fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7f80_0000) == 0x7f80_0000 && (u & 0x007f_ffff) != 0 {
        return ((u >> 16) as u16) | 0x0040;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline]
pub(super) fn f32_to_fp8_143(x: f32) -> u8 {
    // Gaudi 2 fp8_143 (bias 7): max finite = 240.0 (exp=14, mant=7 -> 0x77 / 0xF7).
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = x.abs().min(GAUDI2_FP8_143_MAX);
    if a == 0.0 {
        return sign;
    }
    // Nearest representable finite fp8_143 (bias 7, 3 mantissa bits, subnormals down to 2^-9).
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    let mut best_val = 0.0f32;
    for code in 0u8..=0x77 {
        let v = fp8_143_to_f32(code);
        let err = (a - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0 && (best_code & 1) == 1) {
            best_err = err;
            best_code = code;
            best_val = v;
        }
    }
    let _ = best_val;
    sign | best_code
}

#[inline]
pub(super) fn fp8_143_to_f32(code: u8) -> f32 {
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (code >> 3) & 0x0f;
    let mant = code & 0x07;
    if exp == 15 {
        return if mant == 0 { sign * f32::INFINITY } else { f32::NAN };
    }
    let mag = if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    };
    sign * mag
}

pub(super) struct Rng(pub(super) u32);

impl Rng {
    pub(super) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
    pub(super) fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

//! Decimal ranges for structured output: `minimum`, `maximum`, their exclusive forms and
//! `multipleOf`. Bound digits come from the JSON parser's decimal rendering. Compare prefixes as
//! integers, never rounded floats. Bounded numbers use plain decimal notation within the existing
//! digit limits.
//!
//! A `multipleOf` step `D / 10^n` (D digits, n fraction places) is followed by the remainder of
//! the digits read so far modulo D, in the frame's `z`; a number holds at most n fraction digits,
//! and each digit is kept only while some completion is a multiple inside the range.

use super::{Frame, FRAC_DIGITS, INT_DIGITS, N_DOT, N_INT, N_MINUS, N_START, N_ZERO};
use crate::json::JsonValue;

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[path = "rattle/range.rs"]
pub(super) mod rattle;

const SCALE: i128 = 10_i128.pow(FRAC_DIGITS);
const LIMIT: i128 = 10_i128.pow(INT_DIGITS) * SCALE - 1;
const NEGATIVE: u8 = 1;
const AT_MIN: u8 = 2;
const AT_MAX: u8 = 4;

/// The largest `multipleOf` digit count a number's remainder can be followed with (the frame's
/// 16-bit `z`).
pub const MAX_MODULUS: i128 = u16::MAX as i128;

#[derive(Debug, Clone, PartialEq)]
pub struct Range {
    min: i128,
    max: i128,
    integer: bool,
    /// `multipleOf` as `modulus / 10^places`; 0: no step.
    modulus: i128,
    places: u32,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `multipleOf` as `(digits, fraction places)`, trailing fraction zeros dropped.
pub(super) fn step_digits(value: &JsonValue) -> Option<(i128, u32)> {
    super::in_both!(size_of::<f64>(), step_digits_in_rust(value), rattle::step_digits(value))
}

pub(super) fn step_digits_in_rust(value: &JsonValue) -> Option<(i128, u32)> {
    let text = match value {
        JsonValue::Int(i) if *i > 0 => return Some((*i as i128, 0)),
        JsonValue::Float(f) if f.is_finite() && *f > 0.0 => f.to_string(),
        _ => return None,
    };
    let (whole, fraction) = text.split_once('.').unwrap_or((&text, ""));
    let fraction = fraction.trim_end_matches('0');
    if whole.len() + fraction.len() > 36 {
        return None;
    }
    let digits = format!("{whole}{fraction}").parse::<i128>().ok()?;
    Some((digits, fraction.len() as u32))
}

/// Some multiple of `m` lies in `[a, b]`.
fn multiple_in(a: i128, b: i128, m: i128) -> bool {
    a <= b && a.div_euclid(m) * m + if a.rem_euclid(m) == 0 { 0 } else { m } <= b
}

/// A number times 10^18, exactly; `None`: it has more fraction digits.
pub(super) fn scaled(value: &JsonValue) -> Option<i128> {
    super::in_both!(size_of::<f64>(), scaled_in_rust(value), rattle::scaled(value))
}

pub(super) fn scaled_in_rust(value: &JsonValue) -> Option<i128> {
    let n = match value {
        JsonValue::Int(i) => return Some(*i as i128 * SCALE),
        JsonValue::Float(f) if f.is_finite() => *f,
        _ => return None,
    };
    // Past the digits a number may have, only the side matters: `new` clamps it to LIMIT.
    if n.abs() >= (LIMIT / SCALE) as f64 + 1.0 {
        return Some(if n < 0.0 { -LIMIT - SCALE } else { LIMIT + SCALE });
    }
    let decimal = n.abs().to_string();
    let (whole, fraction) = decimal.split_once('.').unwrap_or((&decimal, ""));
    let shift = FRAC_DIGITS.checked_sub(fraction.len() as u32)?;
    let whole = whole.parse::<i128>().ok()?.checked_mul(SCALE)?;
    let tail = if fraction.is_empty() {
        0
    } else {
        fraction.parse::<i128>().ok()?
    };
    let v = whole.checked_add(tail * 10_i128.pow(shift))?;
    Some(if n.is_sign_negative() { -v } else { v })
}

/// Why a schema's range is refused: the keyword and what is wrong with it.
type Refused = (&'static str, String);

const PRECISION: &str = "must be a finite number within the supported decimal precision";
const NO_VALUE: &str = "leaves no representable value in the range";
const NO_STEP: &str = "must be a number above 0";
const NO_MULTIPLE: &str = "leaves no multiple inside the range";

fn without(inclusive: &str) -> String {
    format!("is true without '{inclusive}'")
}

fn many_places(n: impl std::fmt::Display) -> String {
    format!("has {n} fraction digits; at most {FRAC_DIGITS} are supported")
}

fn large_step(modulus: i128) -> String {
    format!("needs a remainder modulo {modulus}; at most {MAX_MODULUS} is supported")
}

impl Range {
    pub(super) fn new(schema: &JsonValue, integer: bool) -> Result<Self, Refused> {
        super::in_both!(5 * size_of::<f64>(), Self::new_in_rust(schema, integer), rattle::new(schema, integer))
    }

    pub(super) fn new_in_rust(schema: &JsonValue, integer: bool) -> Result<Self, Refused> {
        let bound = |key: &'static str| match schema.get(key) {
            None => Ok(None),
            Some(v) => scaled_in_rust(v).map(Some).ok_or((key, PRECISION.to_string())),
        };
        // an exclusive bound is the next value of the finest step a number can write; the
        // draft-4 boolean form makes `minimum` / `maximum` exclusive
        let exclusive = |key: &'static str, inclusive: &'static str| match schema.get(key) {
            None | Some(JsonValue::Bool(false)) => Ok((None, false)),
            Some(JsonValue::Bool(true)) if schema.get(inclusive).is_some() => Ok((None, true)),
            Some(JsonValue::Bool(true)) => Err((key, without(inclusive))),
            Some(v) => scaled_in_rust(v).map(|v| (Some(v), false)).ok_or((key, PRECISION.to_string())),
        };
        let (xmin, min_open) = exclusive("exclusiveMinimum", "minimum")?;
        let (xmax, max_open) = exclusive("exclusiveMaximum", "maximum")?;
        let mut min = -LIMIT;
        if let Some(m) = bound("minimum")? {
            min = min.max(m + min_open as i128);
        }
        if let Some(m) = xmin {
            min = min.max(m.saturating_add(1));
        }
        let mut max = LIMIT;
        if let Some(m) = bound("maximum")? {
            max = max.min(m - max_open as i128);
        }
        if let Some(m) = xmax {
            max = max.min(m.saturating_sub(1));
        }
        min = min.max(-LIMIT);
        max = max.min(LIMIT);
        if min <= max && integer {
            min = -(-min).div_euclid(SCALE) * SCALE;
            max = max.div_euclid(SCALE) * SCALE;
        }
        let first = ["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"]
            .into_iter()
            .find(|k| schema.get(k).is_some())
            .unwrap_or("minimum");
        if min > max {
            return Err((first, NO_VALUE.to_string()));
        }
        let (mut modulus, mut places) = (0, 0);
        if let Some(step) = schema.get("multipleOf") {
            let Some((digits, n)) = step_digits_in_rust(step) else {
                return Err(("multipleOf", NO_STEP.to_string()));
            };
            if n > FRAC_DIGITS {
                return Err(("multipleOf", many_places(n)));
            }
            (modulus, places) = (digits, n);
            if integer {
                // an integer is a multiple of D / 10^n iff it is one of D / gcd(D, 10^n)
                modulus /= gcd(modulus, 10_i128.pow(n));
                places = 0;
            }
            if modulus > MAX_MODULUS {
                return Err(("multipleOf", large_step(modulus)));
            }
            let unit = modulus * 10_i128.pow(FRAC_DIGITS - places);
            if !multiple_in(min, max, unit) {
                return Err(("multipleOf", NO_MULTIPLE.to_string()));
            }
            if modulus == 1 && places == 0 && integer {
                modulus = 0;
            }
        }
        Ok(Self { min, max, integer, modulus, places })
    }

    /// The range's ends, scaled by 10^18.
    pub(super) fn bounds(&self) -> (i128, i128) {
        (self.min, self.max)
    }

    /// The number `v` lies in the range and on its step.
    pub(super) fn holds(&self, v: &JsonValue) -> bool {
        super::in_both!(size_of::<f64>(), self.holds_in_rust(v), rattle::holds(self, v))
    }

    pub(super) fn holds_in_rust(&self, v: &JsonValue) -> bool {
        let Some(x) = scaled_in_rust(v) else {
            return false;
        };
        (self.min..=self.max).contains(&x)
            && (!self.integer || x % SCALE == 0)
            && (self.modulus == 0 || x % (self.modulus * self.unit()) == 0)
    }

    /// The scaled size of one unit of the `multipleOf` step's last place.
    fn unit(&self) -> i128 {
        10_i128.pow(FRAC_DIGITS - self.places)
    }

    /// The remainder of the digits read, carried `left` more places.
    fn carried(&self, z: u16, left: u32) -> i128 {
        (z as i128 * 10_i128.pow(left)).rem_euclid(self.modulus)
    }

    /// Some completion of `f` (just stepped) is a multiple of the step inside the range.
    // TODO(rusty-bends-overhaul): with a step, keep a digit iff some completion is a multiple in range.
    fn multiple_ahead(&self, f: Frame) -> bool {
        let (lo, hi) = self.limits(f);
        if hi < 0 {
            return false;
        }
        let u = self.unit();
        // the range in units of the step's last place, as a magnitude
        let (l, h) = ((lo + u - 1).div_euclid(u), hi.div_euclid(u));
        let m = self.modulus;
        let n = self.places;
        match f.ph {
            N_START | N_MINUS => multiple_in(l, h, m),
            N_ZERO | N_INT => {
                let p = Self::digits(f);
                let k = if p == 0 { INT_DIGITS } else { p.ilog10() + 1 };
                // `j` more whole digits, then up to `n` fraction digits
                (0..=INT_DIGITS - k).any(|j| {
                    let span = 10_i128.pow(j + n);
                    multiple_in((p * span).max(l), ((p + 1) * span - 1).min(h), m)
                })
            }
            ph => {
                let fd = (ph - N_DOT) as u32;
                if fd > n || n == 0 {
                    return false;
                }
                let (flo, fhi) = self.fraction_limits(f);
                let have = Self::digits(f) / u;
                let s_lo = ((flo + u - 1).div_euclid(u) - have).max(0);
                let s_hi = (fhi.div_euclid(u) - have).min(10_i128.pow(n - fd) - 1);
                let want = (-self.carried(f.z, n - fd)).rem_euclid(m);
                s_lo <= s_hi && s_lo + (want - s_lo).rem_euclid(m) <= s_hi
            }
        }
    }

    // Reflect a negative interval so the automaton always reads a magnitude.
    fn limits(&self, f: Frame) -> (i128, i128) {
        if f.w & NEGATIVE != 0 {
            ((-self.max).max(0), -self.min)
        } else {
            (self.min.max(0), self.max)
        }
    }

    // x:y holds up to 18 digits of either part. At the point only the whole
    // part's equality with each endpoint is needed, so reuse the same space.
    fn digits(f: Frame) -> i128 {
        ((f.x as i128) << 32) | f.y as i128
    }

    fn fraction_limits(&self, f: Frame) -> (i128, i128) {
        let (min, max) = self.limits(f);
        (
            if f.w & AT_MIN != 0 { min % SCALE } else { 0 },
            if f.w & AT_MAX != 0 { max % SCALE } else { SCALE - 1 },
        )
    }

    pub(super) fn complete(&self, f: Frame) -> bool {
        if self.modulus != 0 {
            let left = match f.ph {
                N_ZERO | N_INT => self.places,
                n if n > N_DOT => self.places.saturating_sub((n - N_DOT) as u32),
                _ => return false,
            };
            if self.carried(f.z, left) != 0 {
                return false;
            }
        }
        match f.ph {
            N_ZERO | N_INT => {
                let (lo, hi) = self.limits(f);
                (lo..=hi).contains(&(Self::digits(f) * SCALE))
            }
            n if n > N_DOT => {
                let (lo, hi) = self.fraction_limits(f);
                (lo..=hi).contains(&Self::digits(f))
            }
            _ => false,
        }
    }

    pub(super) fn step(&self, f: Frame, b: u8) -> Option<Frame> {
        let next = self.step_range(f, b)?;
        if self.modulus == 0 {
            return Some(next);
        }
        let mut next = next;
        if b.is_ascii_digit() {
            next.z = ((f.z as i128 * 10 + (b - b'0') as i128) % self.modulus) as u16;
        }
        self.multiple_ahead(next).then_some(next)
    }

    fn step_range(&self, mut f: Frame, b: u8) -> Option<Frame> {
        if f.ph == N_START && b == b'-' && self.min <= 0 {
            f.ph = N_MINUS;
            f.w = NEGATIVE;
            return Some(f);
        }
        let (lo, hi) = self.limits(f);
        let prefix = Self::digits(f);
        if matches!(f.ph, N_ZERO | N_INT) && b == b'.' && !self.integer {
            if !(lo / SCALE..=hi / SCALE).contains(&prefix) {
                return None;
            }
            if prefix == lo / SCALE {
                f.w |= AT_MIN;
            }
            if prefix == hi / SCALE {
                f.w |= AT_MAX;
            }
            f.ph = N_DOT;
            f.x = 0;
            f.y = 0;
            return Some(f);
        }
        if !b.is_ascii_digit() || hi < 0 {
            return None;
        }
        let digit = (b - b'0') as i128;
        let next = if f.ph >= N_DOT {
            // ph - N_DOT is the number of fractional digits consumed.
            let left = FRAC_DIGITS.checked_sub((f.ph - N_DOT) as u32 + 1)?;
            let unit = 10_i128.pow(left);
            let value = prefix + digit * unit;
            let (low, high) = self.fraction_limits(f);
            if value > high || value + unit <= low {
                return None;
            }
            f.ph += 1;
            value
        } else {
            if f.ph == N_ZERO {
                return None;
            }
            let value = prefix * 10 + digit;
            // TODO(rusty-bends-overhaul): keep a digit iff some suffix can reach the interval.
            // At most INT_DIGITS iterations. A leading zero admits no more whole digits.
            let mut first = value;
            let mut last = value;
            while last < lo / SCALE && first != 0 {
                first *= 10;
                last = last * 10 + 9;
            }
            if first > hi / SCALE || last < lo / SCALE {
                return None;
            }
            f.ph = if value == 0 { N_ZERO } else { N_INT };
            value
        };
        f.x = (next >> 32) as u32;
        f.y = next as u32;
        Some(f)
    }
}

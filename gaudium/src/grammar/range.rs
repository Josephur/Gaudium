//! Inclusive decimal ranges for structured output. Bound digits come from the JSON
//! parser's decimal rendering. Compare prefixes as integers, never rounded floats.
//! Bounded numbers use plain decimal notation within the existing digit limits.

use super::{Frame, FRAC_DIGITS, INT_DIGITS, N_DOT, N_INT, N_MINUS, N_START, N_ZERO};
use crate::json::JsonValue;

const SCALE: i128 = 10_i128.pow(FRAC_DIGITS);
const LIMIT: i128 = 10_i128.pow(INT_DIGITS) * SCALE - 1;
const NEGATIVE: u8 = 1;
const AT_MIN: u8 = 2;
const AT_MAX: u8 = 4;

#[derive(Debug, Clone)]
pub struct Range {
    min: i128,
    max: i128,
    integer: bool,
}

fn scaled(value: &JsonValue) -> Option<i128> {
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

impl Range {
    pub(super) fn new(schema: &JsonValue, integer: bool) -> Result<Self, (&'static str, &'static str)> {
        let bound = |key, fallback| match schema.get(key) {
            None => Ok(fallback),
            Some(v) => scaled(v).ok_or((
                key,
                "must be a finite number within the supported decimal precision",
            )),
        };
        let mut min = bound("minimum", -LIMIT)?.max(-LIMIT);
        let mut max = bound("maximum", LIMIT)?.min(LIMIT);
        if min <= max && integer {
            min = -(-min).div_euclid(SCALE) * SCALE;
            max = max.div_euclid(SCALE) * SCALE;
        }
        if min > max {
            return Err((
                if schema.get("minimum").is_some() {
                    "minimum"
                } else {
                    "maximum"
                },
                "leaves no representable value in the range",
            ));
        }
        Ok(Self { min, max, integer })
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

    pub(super) fn step(&self, mut f: Frame, b: u8) -> Option<Frame> {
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

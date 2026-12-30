//! The engine's own model of what the NIC-core firmware computes, in integers, bit for bit.
//!
//! The firmware turns BF16 (or one-byte) elements into fixed-point integers, sums them, and
//! forms dot products; nothing in it is floating point. This module is the same arithmetic on the
//! host. It is what turns a core's raw answers into numbers a reader understands
//! ([`RadarShape::score_scale`], [`probe_value`]), what the self-check compares a card's answers
//! with, and what the tests run against the scenario files of `firmware/nic-core/check/` (the
//! files the firmware itself passes under two emulators).
//!
//! Index arithmetic (rows of a buffer, rows of the query block) goes through the decision crate
//! (`gaudium/decisions/src/nic_core.rs`); the sums and products are telemetry.

use super::layout as fw;
use crate::decisions as v;

mod observe;
mod steer;
#[cfg(test)]
mod tests;
pub use self::{observe::*, steer::*};

/// A BF16 element as a signed fixed-point number: its 8-bit significand shifted left by
/// (exponent field - `base`), rounded when the shift is to the right, saturated at
/// `(0x100 << maxk) - 1`. Returns the value and whether it saturated.
pub fn dec16(x: u16, base: i32, maxk: i32) -> (i32, bool) {
    let e = i32::from((x >> 7) & 0xff);
    let m = i32::from(x & 0x7f) | 0x80;
    if e == 0 {
        return (0, false);
    }
    let k = e - base;
    let (mag, sat) = if k > maxk {
        ((0x100 << maxk) - 1, true)
    } else if k >= 0 {
        (m << k, false)
    } else if k < -8 {
        (0, false)
    } else {
        ((m + (1 << (-k - 1))) >> (-k), false)
    };
    (if x & 0x8000 != 0 { -mag } else { mag }, sat)
}

/// Bits to drop so that `mag` fits in `bits` bits.
pub fn drop_bits(mag: u32, bits: u32) -> u32 {
    let mut ex = 0;
    while (mag >> ex) >> bits != 0 {
        ex += 1;
    }
    ex
}

/// `v / 2^ex` rounded to nearest (ties up), limited to `+-limit`.
pub fn round_shift(v: i32, ex: u32, limit: i32) -> i32 {
    let r = if ex > 0 { (v + (1 << (ex - 1))) >> ex } else { v };
    r.clamp(-limit, limit)
}

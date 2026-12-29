//! The scales of the FP8 key and value cache of Inkling 2 (`engine::inkling2`).

use super::IkDims;
use crate::core::kv_cache::ik_kv8_fit_mul;

/// Deterministic power-of-two FP8 KV-cache multipliers `(q_mul_s, q_mul_g, k_mul, v_mul, p_mul)`:
/// derived from `qk_clip`, `tau(max_ctx)`, RMS-norm bound `sqrt(128)`, and `max(P) = 1.0`.
pub fn kv8_multipliers(d: &IkDims, max_ctx: u64) -> Result<(f32, f32, f32, f32, f32), String> {
    let x = ((max_ctx.max(1) as f32) / (d.log_floor.max(1) as f32)).max(1.0);
    let tau_max = 1.0 + d.log_alpha * x.ln();
    let q_mul_s = ik_kv8_fit_mul(d.qk_clip, false)?;
    let q_mul_g = ik_kv8_fit_mul(d.qk_clip * tau_max, false)?;
    let k_mul = ik_kv8_fit_mul(d.qk_clip, false)?;
    let v_mul = ik_kv8_fit_mul(128.0f32.sqrt(), false)?;
    let p_mul = ik_kv8_fit_mul(1.0, true)?;
    Ok((q_mul_s, q_mul_g, k_mul, v_mul, p_mul))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv8_multipliers_are_exact_powers_of_two() {
        let d = IkDims::from_spec(&super::super::tests::mini(), 8).unwrap().with_kv_fp8(true, 262_144).unwrap();
        let (qs, qg, k, v, p) = kv8_multipliers(&d, 262_144).unwrap();
        for (name, val) in [("qs", qs), ("qg", qg), ("k", k), ("v", v), ("p", p)] {
            assert!(val > 0.0 && val.is_finite(), "{name}={val}");
            assert_eq!(val.to_bits() & ((1 << 23) - 1), 0, "{name}={val} not pow2");
        }
        assert!(qg <= qs, "qg={qg} qs={qs}");
    }
}

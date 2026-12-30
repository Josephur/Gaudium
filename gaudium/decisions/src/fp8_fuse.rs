//! When the fused FP8 decode kernels may replace the separate operations.
//!
//! Fused FP8 decode kernel planning and eligibility rules.
//! Governs when fixed-shape FP8-output TPC-C kernels (`gaudium_fused_add_norm_fp8`,
//! `gaudium_gdn_post_fp8`, `gaudium_attn_post_f32_fp8`) may replace unfused BF16
//! ops + `convert_to_fp8_bf16`, and whether fused add-norm must also emit BF16 `y`
//! for BF16 consumers. Every public function is called by `engine::qwen3`.

/// Output plan for `gaudium_fused_add_norm_fp8`:
/// - `Fp8AnormNone`: fall back to unfused BF16 add-norm.
/// - `Fp8AnormOnly`: 2-output kernel writing `(sum, y_xq)` (FP8 consumers only).
/// - `Fp8AnormBoth`: 3-output kernel writing `(sum, y, y_xq)` (mixed BF16 + FP8 consumers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8AddNormPlan {
    Fp8AnormNone,
    Fp8AnormOnly,
    Fp8AnormBoth,
}

/// Whether the plan uses `gaudium_fused_add_norm_fp8`. Called by `engine::qwen3`.
#[inline]
pub fn fp8_anorm_is_fused(plan: Fp8AddNormPlan) -> bool {
    match plan {
        Fp8AddNormPlan::Fp8AnormNone => false,
        Fp8AddNormPlan::Fp8AnormOnly => true,
        Fp8AddNormPlan::Fp8AnormBoth => true,
    }
}

/// Whether the plan also emits BF16 `y` alongside FP8 `y_xq`. Called by `engine::qwen3`.
#[inline]
pub fn fp8_anorm_writes_y(plan: Fp8AddNormPlan) -> bool {
    match plan {
        Fp8AddNormPlan::Fp8AnormNone => false,
        Fp8AddNormPlan::Fp8AnormOnly => false,
        Fp8AddNormPlan::Fp8AnormBoth => true,
    }
}

/// Plans fused FP8 add-norm given:
/// - `fp8_weights`: graph runs FP8 trunk weights,
/// - `consumer_fp8`: site has an FP8 matrix consumer (false for BF16 MTP `M_*` and `h_final`),
/// - `needs_bf16_y`: site also has a BF16 consumer (e.g. GDN `W_ba`),
/// - `policy_ok`: shell opt-in (fused add-norm enabled, supported layout/tuning),
/// - `norm_plus1` / `elf_norm_plus1`: model vs compiled ELF norm formula,
/// - `hidden`, `align`, `max_hidden`: vector store alignment and static VLM ceiling.
#[inline]
pub fn fp8_add_norm_plan(fp8_weights: bool, consumer_fp8: bool, needs_bf16_y: bool, policy_ok: bool, norm_plus1: bool, elf_norm_plus1: bool, hidden: u64, align: u64, max_hidden: u64) -> Fp8AddNormPlan {
    if ((policy_ok) && (((fp8_weights) && (((consumer_fp8) && ((((!(((norm_plus1) ^ (elf_norm_plus1))))) && (((((align) > (0_u64))) && (((((hidden) > (0_u64))) && (((((hidden) <= (max_hidden))) && ((({ let __a = hidden; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))))))))))))))) { if needs_bf16_y { Fp8AddNormPlan::Fp8AnormBoth } else { Fp8AddNormPlan::Fp8AnormOnly } } else { Fp8AddNormPlan::Fp8AnormNone }
}

/// Eligible when policy, FP8 weights, and an FP8 consumer (`{wpfx}W_o` on matching
/// prefix) are active, head counts, key/value dims, and the ELF's value-head
/// store grouping (`elf_head_group`) are positive, `v_heads` is divisible by
/// `elf_head_group` and `k_heads`, and all four shape dimensions match the ELF.
#[inline]
pub fn fp8_gdn_post_eligible(fp8_weights: bool, consumer_fp8: bool, policy_ok: bool, k_heads: u64, v_heads: u64, k_dim: u64, v_dim: u64, elf_k_heads: u64, elf_v_heads: u64, elf_k_dim: u64, elf_v_dim: u64, elf_head_group: u64) -> bool {
    ((policy_ok) && (((fp8_weights) && (((consumer_fp8) && (((((k_heads) > (0_u64))) && (((((v_heads) > (0_u64))) && (((((k_dim) > (0_u64))) && (((((v_dim) > (0_u64))) && (((((elf_head_group) > (0_u64))) && ((((({ let __a = v_heads; let __b = elf_head_group; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = v_heads; let __b = k_heads; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((k_heads) == (elf_k_heads))) && (((((v_heads) == (elf_v_heads))) && (((((k_dim) == (elf_k_dim))) && (((v_dim) == (elf_v_dim))))))))))))))))))))))))))))
}

/// Eligible when policy, FP8 weights, and an FP8 consumer (single unprefixed slot
/// feeding FP8 `{wpfx}W_o`) are active, head_dim / n_kv_heads / n_heads are
/// positive, n_heads is a multiple of n_kv_heads (valid GQA), and the shape
/// matches the compiled ELF.
#[inline]
pub fn fp8_attn_post_eligible(fp8_weights: bool, consumer_fp8: bool, policy_ok: bool, head_dim: u64, n_kv_heads: u64, n_heads: u64, elf_head_dim: u64, elf_kv_heads: u64, elf_n_heads: u64) -> bool {
    ((policy_ok) && (((fp8_weights) && (((consumer_fp8) && (((((head_dim) > (0_u64))) && (((((n_kv_heads) > (0_u64))) && (((((n_heads) > (0_u64))) && ((((({ let __a = n_heads; let __b = n_kv_heads; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((head_dim) == (elf_head_dim))) && (((((n_kv_heads) == (elf_kv_heads))) && (((n_heads) == (elf_n_heads))))))))))))))))))))
}

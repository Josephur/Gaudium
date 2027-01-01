//! Wrappers for tensor alignment, channel permutation, kernel-baked dimension
//! validation, ViT patch grids, and lane state-block relocation.
//!
//! All predicates and bounds math delegate directly to `gaudium/decisions/src/tensor_bounds.rs`.

use crate::decisions::{
    align128, gdn_dims_valid, gqa_dims_valid, hidden_dims_valid, kv8_vpos, kv8_vpos128,
    lane128, lane256, moe_dims_valid,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShapeError {
    InvalidGqa {
        n_heads: u64,
        n_kv_heads: u64,
        head_dim: u64,
    },
    InvalidGdn {
        k_heads: u64,
        v_heads: u64,
        conv_k: u64,
    },
    InvalidHidden {
        hidden: u64,
        vocab: u64,
    },
    InvalidMoe {
        n_experts: u64,
        top_k: u64,
        expert_ff: u64,
    },
}

/// 128-element / 128-byte upward alignment.
pub fn align_128(x: u64) -> u64 {
    align128(x)
}

/// Deinterleaved 128-lane channel permutation.
pub fn permute_lane128(c: u64) -> u64 {
    lane128(c)
}

/// Deinterleaved 256-channel head permutation.
pub fn permute_lane256(c: u64) -> u64 {
    lane256(c)
}

/// FP8 KV V-row permutation within a 128-row block.
pub fn permute_kv8_vpos128(q: u64) -> u64 {
    kv8_vpos128(q)
}

/// FP8 KV V-row permutation across blocks.
pub fn permute_kv8_vpos(q: u64) -> u64 {
    kv8_vpos(q)
}

/// Validates kernel-baked GQA attention dimensions.
pub fn validate_gqa(n_heads: u64, n_kv_heads: u64, head_dim: u64) -> Result<(), ShapeError> {
    if gqa_dims_valid(n_heads, n_kv_heads, head_dim) {
        Ok(())
    } else {
        Err(ShapeError::InvalidGqa {
            n_heads,
            n_kv_heads,
            head_dim,
        })
    }
}

/// Validates kernel-baked Gated DeltaNet dimensions.
pub fn validate_gdn(k_heads: u64, v_heads: u64, conv_k: u64) -> Result<(), ShapeError> {
    if gdn_dims_valid(k_heads, v_heads, conv_k) {
        Ok(())
    } else {
        Err(ShapeError::InvalidGdn {
            k_heads,
            v_heads,
            conv_k,
        })
    }
}

/// Validates hidden & vocabulary alignment bounds.
pub fn validate_hidden(hidden: u64, vocab: u64) -> Result<(), ShapeError> {
    if hidden_dims_valid(hidden, vocab) {
        Ok(())
    } else {
        Err(ShapeError::InvalidHidden { hidden, vocab })
    }
}

/// Validates MoE expert counts and expert FF alignment.
pub fn validate_moe(n_experts: u64, top_k: u64, expert_ff: u64) -> Result<(), ShapeError> {
    if moe_dims_valid(n_experts, top_k, expert_ff) {
        Ok(())
    } else {
        Err(ShapeError::InvalidMoe {
            n_experts,
            top_k,
            expert_ff,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::align_up;

    #[test]
    fn alignment_bounds() {
        assert_eq!(align_up(0, 128), 0);
        assert_eq!(align_up(1, 128), 128);
        assert_eq!(align_up(128, 128), 128);
        assert_eq!(align_up(129, 128), 256);
        assert_eq!(align_up(777, 0), 777); // div-by-zero safe
        assert_eq!(align_128(5120), 5120);
    }

    #[test]
    fn channel_and_kv8_permutations_are_bijections() {
        let mut seen_l128 = [false; 128];
        for c in 0..128u64 {
            let p = permute_lane128(c) as usize;
            assert!(
                p < 128 && !seen_l128[p],
                "lane128 collision at c={c} -> {p}"
            );
            seen_l128[p] = true;
        }
        assert_eq!(permute_lane128(0), 0);
        assert_eq!(permute_lane128(1), 64);
        assert_eq!(permute_lane128(2), 1);
        assert_eq!(permute_lane128(127), 127);

        let mut seen_l256 = [false; 256];
        for c in 0..256u64 {
            let p = permute_lane256(c) as usize;
            assert!(
                p < 256 && !seen_l256[p],
                "lane256 collision at c={c} -> {p}"
            );
            seen_l256[p] = true;
        }

        let mut seen_v128 = [false; 128];
        for q in 0..128u64 {
            let p = permute_kv8_vpos128(q) as usize;
            assert!(
                p < 128 && !seen_v128[p],
                "kv8_vpos128 collision at q={q} -> {p}"
            );
            seen_v128[p] = true;
        }
        assert_eq!(permute_kv8_vpos(128), 128);
        assert_eq!(permute_kv8_vpos(130), 192);
    }

    #[test]
    fn real_gaudi_model_dimensions_validate() {
        // Qwen3.8-27B (dense hybrid GQA + GDN)
        validate_gqa(24, 4, 256).unwrap();
        validate_gdn(16, 48, 4).unwrap();
        validate_hidden(5120, 248_320).unwrap();

        // Qwen3.6-35B-A3B (MoE hybrid)
        validate_gqa(16, 2, 256).unwrap();
        validate_gdn(16, 32, 4).unwrap();
        validate_moe(256, 8, 512).unwrap();

        // Qwen3-8B (pure GQA, dh=128)
        validate_gqa(32, 8, 128).unwrap();
        validate_hidden(4096, 151_936).unwrap();

        // Zero-dim and misalignment guards
        assert!(validate_gqa(24, 0, 256).is_err());
        assert!(validate_gqa(24, 5, 256).is_err());
        assert!(validate_gqa(24, 4, 64).is_err());
        assert!(validate_gdn(0, 48, 4).is_err());
        assert!(validate_gdn(16, 0, 4).is_err());
        assert!(validate_gdn(16, 48, 3).is_err());
        assert!(validate_hidden(0, 248_320).is_err());
        assert!(validate_hidden(5120, 248_321).is_err());
        assert!(validate_moe(0, 8, 512).is_err());
        assert!(validate_moe(256, 16, 512).is_err()); // ek > 12
    }
}

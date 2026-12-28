//! Online low-rank bilinear residual adapter for Gaudium DFusion.
//!
//! # Model
//!
//! Given a frozen speculative drafter's candidate set `(ids, base)` of length
//! `C in 1..=16`, draft edge `position in 0..=30`, and recent token `history`
//! of length `0..=8` (ending in the anchor or immediate predecessor), the
//! adapter emits bounded residual logits:
//!
//! ```text
//! raw_c   = dot(cal_w, z_c) + sum_{r=0..rank} (dot(U_r, x) * dot(V_r, y_c))
//! delta_c = MAX_RESIDUAL * tanh(raw_c / MAX_RESIDUAL)
//! out_c   = base_c + delta_c
//! ```
//!
//! - `x` (`CTX_DIM = 560`) is an L2-normalized sparse context vector combining
//!   `48` collision-free structural slots (bias, exact position `0..=30`, smooth
//!   position ramps/buckets, base-distribution entropy/margin, history stats)
//!   with `512` signed Count-Sketch buckets hashing history unigrams, bigrams,
//!   skip-bigram, trigram, position-conditioned predecessor, and bag-of-history.
//! - `y_c` (`CAND_DIM = 544`) is an L2-normalized sparse candidate vector
//!   combining `32` collision-free structural slots (exact sorted candidate
//!   rank, bounded relative base-logit/probability features, lag-`1..=8`
//!   history-copy indicators) with `512` signed buckets hashing the candidate
//!   token ID, `(token, pos_bucket)`, and `(prev_token, token)`.
//! - `z_c` (`CAL_DIM = 32`) is a compact dense candidate-varying calibration
//!   vector (rank, temperature, position-modulated temperature/margin, repeat
//!   indicators) that adapts base calibration immediately without rank pressure.
//! - Candidate ranking sorts by `(base desc, id asc)`, making both `logits` and
//!   `train` bit-for-bit permutation-equivariant with respect to candidate order.
//!
//! Growth leaves the outputs unchanged by initializing only the new U
//! columns randomly. Shrink keeps the strongest rank-one contributions.
//! Clipped AdamW updates only parameters touched by a verified example.
//! The clocks for sparse features travel with their moments across resizes.

use std::mem::size_of;


mod codec;
mod features;
mod train;
#[cfg(test)]
mod tests;

use codec::encoded_byte_len;
use features::{init_u_entry, validate_rank};
#[cfg(test)]
use codec::checkpoint_crc64;
#[cfg(test)]
use features::{adam_bias_correction, mix64};

/// Maximum supported low-rank adapter width (`32 <= MAX_RANK <= 128`).
pub(crate) const MAX_RANK: usize = 64;

const MAX_CANDIDATES: usize = 16;
const MAX_POSITION: usize = 30;
const MAX_HISTORY: usize = 8;

const CTX_DENSE: usize = 48;
const CTX_HASH: usize = 512;
const CTX_DIM: usize = CTX_DENSE + CTX_HASH; // 560

const CAND_DENSE: usize = 32;
const CAND_HASH: usize = 512;
const CAND_DIM: usize = CAND_DENSE + CAND_HASH; // 544

const CAL_DIM: usize = 32;

const CTX_HASH_MASK: usize = CTX_HASH - 1;
const CAND_HASH_MASK: usize = CAND_HASH - 1;

const MAX_CTX_ACTIVE: usize = 40;
const MAX_CAND_ACTIVE: usize = 24;
const CAND_MASK_WORDS: usize = CAND_DIM.div_ceil(64);

const MAX_RESIDUAL: f32 = 12.0;
const MAX_WEIGHT_ABS: f32 = 8.0;
const MAX_GRAD_NORM: f32 = 1.0;
const INIT_U_SCALE: f32 = 0.5; // Irwin-Hall(3) std 0.5 * 0.5 = 0.25, bounded in [-0.75, 0.75]

const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
const ADAM_EPS: f64 = 1e-8;
const WEIGHT_DECAY: f64 = 1e-4;

const CHECKPOINT_MAGIC: [u8; 4] = *b"GDFA";
const CHECKPOINT_VERSION: u16 = 1;
const CHECKPOINT_HEADER_LEN: usize = 48;
const FLAG_HAS_OPTIMIZER: u8 = 0x01;

// Domain-separated hashing salts for signed Count-Sketch projections.
const SALT_CTX_LAG1_A: u64 = 0x243f_6a88_85a3_08d3;
const SALT_CTX_LAG1_B: u64 = 0x1319_8a2e_0370_7344;
const SALT_CTX_LAG1_POS: u64 = 0xa409_3822_299f_31d0;
const SALT_CTX_LAG2_A: u64 = 0x082e_fa98_ec4e_6c89;
const SALT_CTX_LAG2_B: u64 = 0x4528_21e6_38d0_1377;
const SALT_CTX_LAG3: u64 = 0xbe54_66cf_34e9_0c6c;
const SALT_CTX_LAG4: u64 = 0xc0ac_29b7_c97c_50dd;
const SALT_CTX_BIGRAM_A: u64 = 0x3f84_d5b5_b547_0917;
const SALT_CTX_BIGRAM_B: u64 = 0x9216_d5d9_8979_fb1b;
const SALT_CTX_SKIP_BIGRAM: u64 = 0xd131_0ba6_98df_b5ac;
const SALT_CTX_TRIGRAM: u64 = 0x2ffd_72db_d01a_dfb7;
const SALT_CTX_BAG: u64 = 0xb8e1_afed_6a26_7e96;

const SALT_CAND_TOK_A: u64 = 0xba7c_9045_f12c_7f99;
const SALT_CAND_TOK_B: u64 = 0x24a1_9947_b391_6cf7;
const SALT_CAND_TOK_C: u64 = 0x0801_f2e2_858e_fc16;
const SALT_CAND_TOK_POS: u64 = 0x6369_20d8_7157_4e69;
const SALT_CAND_PAIR: u64 = 0xa458_fea3_f493_3d7e;

/// Online low-rank bilinear residual adapter with resumable sparse AdamW state.
#[derive(Clone, Debug)]
pub(crate) struct Adapter {
    rank: usize,
    seed: u64,
    next_lane_id: u64,
    steps: u64,

    // Context factor U and Adam moments: feature-major [CTX_DIM][rank].
    u: Vec<f32>,
    u_m: Vec<f32>,
    u_v: Vec<f32>,

    // Candidate factor V and Adam moments: feature-major [CAND_DIM][rank].
    v: Vec<f32>,
    v_m: Vec<f32>,
    v_v: Vec<f32>,

    // New lanes and rare features can have different ages within one row.
    // Advance each clock only when the corresponding moments are updated.
    // At u16::MAX both Adam bias corrections have rounded to 1.0 in f64.
    u_steps: Vec<u16>,
    v_steps: Vec<u16>,

    // Compact dense candidate-calibration linear head and Adam state.
    cal_w: [f32; CAL_DIM],
    cal_m: [f32; CAL_DIM],
    cal_v: [f32; CAL_DIM],
    cal_step: u64,
}

impl Adapter {
    /// Creates a new exact-identity adapter of the requested `rank` (`1..=MAX_RANK`)
    /// with deterministic gradient-live `U` projections derived from `seed`.
    pub(crate) fn new(rank: usize, seed: u64) -> Result<Self, String> {
        validate_rank(rank)?;

        let u_len = CTX_DIM
            .checked_mul(rank)
            .ok_or_else(|| "context factor element count overflow".to_string())?;
        let v_len = CAND_DIM
            .checked_mul(rank)
            .ok_or_else(|| "candidate factor element count overflow".to_string())?;

        let mut u = vec![0.0_f32; u_len];
        for feat_idx in 0..CTX_DIM {
            let row_base = feat_idx * rank;
            for r in 0..rank {
                u[row_base + r] = init_u_entry(seed, r as u64, feat_idx);
            }
        }

        Ok(Self {
            rank,
            seed,
            next_lane_id: rank as u64,
            steps: 0,
            u,
            u_m: vec![0.0_f32; u_len],
            u_v: vec![0.0_f32; u_len],
            v: vec![0.0_f32; v_len],
            v_m: vec![0.0_f32; v_len],
            v_v: vec![0.0_f32; v_len],
            u_steps: vec![0_u16; u_len],
            v_steps: vec![0_u16; v_len],
            cal_w: [0.0_f32; CAL_DIM],
            cal_m: [0.0_f32; CAL_DIM],
            cal_v: [0.0_f32; CAL_DIM],
            cal_step: 0,
        })
    }

    pub(crate) fn has_optimizer(&self) -> bool {
        !self.u_steps.is_empty()
    }

    // Read-only exports need only the two weight matrices. The internal
    // adapter can lazily start a fresh optimizer for a training caller.
    // The checkpoint controller never enrolls an export in learning.
    // TODO(rusty-bends-overhaul): all trainable factors have one pair of
    // moments and one sparse clock per element before any indexed update.
    fn ensure_optimizer(&mut self) {
        if !self.has_optimizer() {
            self.u_steps = vec![0; self.u.len()];
            self.v_steps = vec![0; self.v.len()];
            self.u_m = vec![0.; self.u.len()];
            self.u_v = vec![0.; self.u.len()];
            self.v_m = vec![0.; self.v.len()];
            self.v_v = vec![0.; self.v.len()];
        }
    }

    /// Returns the active low-rank lane count (`1..=MAX_RANK`).
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the total number of accepted training updates applied to this adapter.
    pub(crate) fn steps(&self) -> u64 {
        self.steps
    }

    /// Parameter count and portable coefficient bytes, excluding the
    /// optimizer. Evaluated before allocating or resizing a candidate.
    pub(crate) fn layout(rank: usize) -> Result<(usize, usize), String> {
        let bytes = encoded_byte_len(rank, false)?;
        Ok((rank * (CTX_DIM + CAND_DIM) + CAL_DIM, bytes))
    }
    pub(crate) fn parameters(&self) -> usize {
        Self::layout(self.rank).expect("validated adapter rank").0
    }

    pub(crate) fn inference_bytes(&self) -> usize {
        encoded_byte_len(self.rank, false).expect("validated adapter rank")
    }

    // TODO(rusty-bends-overhaul): prove bytes_for(rank) upper-bounds total live Vec capacity for all rank in 1..=MAX_RANK
    pub(crate) fn bytes_for(rank: usize) -> Result<usize, String> {
        validate_rank(rank)?;

        let u_elems = CTX_DIM
            .checked_mul(rank)
            .ok_or_else(|| "context factor size overflow".to_string())?;
        let v_elems = CAND_DIM
            .checked_mul(rank)
            .ok_or_else(|| "candidate factor size overflow".to_string())?;
        let factor_elems = u_elems
            .checked_add(v_elems)
            .ok_or_else(|| "factor element sum overflow".to_string())?;
        // Weights + first moment + second moment.
        let factor_bytes = factor_elems
            .checked_mul(3)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| "factor byte size overflow".to_string())?;

        let step_bytes = factor_elems
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| "step counter byte size overflow".to_string())?;

        factor_bytes
            .checked_add(step_bytes)
            .ok_or_else(|| "total heap byte size overflow".to_string())
    }
}

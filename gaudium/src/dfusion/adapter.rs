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

    /// Computes adapted candidate logits `out[c] = base[c] + delta[c]`.
    ///
    /// Performs zero heap allocations and guarantees finite outputs whenever
    /// inputs pass validation.
    pub(crate) fn logits(
        &self,
        history: &[u32],
        position: usize,
        ids: &[u32],
        base: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        validate_inputs(history, position, ids, base)?;
        if out.len() != ids.len() {
            return Err(format!(
                "output length {} does not match candidate length {}",
                out.len(),
                ids.len()
            ));
        }

        let summary = BaseSummary::compute(ids, base);
        let ctx_x = extract_context_features(history, position, &summary);
        let a = self.project_context(&ctx_x);

        let n = ids.len();
        for c in 0..n {
            let y_c = extract_candidate_features(history, position, ids[c], c, &summary);
            let z_c = extract_cal_features(history, position, ids[c], c, &summary);
            let raw = self.score_candidate(&a, &y_c, &z_c);
            let delta = squash_residual(raw);
            out[c] = if delta == 0.0 {
                base[c]
            } else {
                base[c] + delta
            };
        }

        Ok(())
    }

    /// Performs one online cross-entropy gradient step over the candidate set.
    ///
    /// Returns `Ok(None)` without mutating state when `target` is absent from `ids`,
    /// or `Ok(Some(loss))` with the finite pre-update cross-entropy loss in nats.
    pub(crate) fn train(
        &mut self,
        history: &[u32],
        position: usize,
        ids: &[u32],
        base: &[f32],
        target: u32,
        lr: f32,
    ) -> Result<Option<f32>, String> {
        validate_inputs(history, position, ids, base)?;
        if !lr.is_finite() || lr <= 0.0 {
            return Err(format!("learning rate must be finite and > 0, got {lr}"));
        }

        let Some(target_idx) = ids.iter().position(|&id| id == target) else {
            return Ok(None);
        };

        let grad = self.compute_gradients(history, position, ids, base, target_idx)?;
        self.ensure_optimizer();

        // Commit state updates only after loss and gradients are validated finite.
        self.steps = self.steps.saturating_add(1);

        // A single candidate has a trivial 100% probability distribution and zero gradient.
        if ids.len() == 1 {
            return Ok(Some(grad.loss));
        }

        let clip = if grad.raw_norm > MAX_GRAD_NORM as f64 {
            (MAX_GRAD_NORM as f64) / grad.raw_norm
        } else {
            1.0_f64
        };
        let lr_f64 = lr as f64;
        let rank = self.rank;

        self.cal_step = self.cal_step.saturating_add(1);
        let decay = (1.0 - lr_f64 * WEIGHT_DECAY).clamp(0.0, 1.0);

        // 1. Update calibration head (dense, CAL_DIM = 32).
        let calibration_bias = adam_bias_correction(self.cal_step);
        for k in 0..CAL_DIM {
            let g = grad.cal_grad[k] * clip;
            adamw_update(
                &mut self.cal_w[k],
                &mut self.cal_m[k],
                &mut self.cal_v[k],
                g,
                lr_f64,
                decay,
                calibration_bias,
            );
        }

        // 2. Update active rows of context factor U: grad U[i, r] = x_i * d_a[r].
        for idx_pos in 0..grad.ctx_x.len {
            let i = grad.ctx_x.idx[idx_pos] as usize;
            let x_val = grad.ctx_x.val[idx_pos] as f64;
            let row_base = i * rank;

            for r in 0..rank {
                let g = x_val * grad.d_a[r] * clip;
                if g == 0.0 && self.u_m[row_base + r] == 0.0 && self.u_v[row_base + r] == 0.0 {
                    continue;
                }
                let step = &mut self.u_steps[row_base + r];
                *step = step.saturating_add(1);
                let bias = adam_bias_correction(u64::from(*step));
                adamw_update(
                    &mut self.u[row_base + r],
                    &mut self.u_m[row_base + r],
                    &mut self.u_v[row_base + r],
                    g,
                    lr_f64,
                    decay,
                    bias,
                );
            }
        }

        // 3. Update active rows of candidate factor V: grad V[j, r] = q_j * a[r].
        for word_idx in 0..CAND_MASK_WORDS {
            let mut word = grad.q_mask[word_idx];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let j = word_idx * 64 + bit;
                let q_val = grad.q_acc[j];
                let row_base = j * rank;

                for r in 0..rank {
                    let g = q_val * (grad.a[r] as f64) * clip;
                    if g == 0.0 && self.v_m[row_base + r] == 0.0 && self.v_v[row_base + r] == 0.0 {
                        continue;
                    }
                    let step = &mut self.v_steps[row_base + r];
                    *step = step.saturating_add(1);
                    let bias = adam_bias_correction(u64::from(*step));
                    adamw_update(
                        &mut self.v[row_base + r],
                        &mut self.v_m[row_base + r],
                        &mut self.v_v[row_base + r],
                        g,
                        lr_f64,
                        decay,
                        bias,
                    );
                }
            }
        }

        Ok(Some(grad.loss))
    }

    /// Resizes the adapter to `new_rank` (`1..=MAX_RANK`).
    ///
    /// - Growing appends fresh gradient-live lanes (`U` deterministic, `V = 0`,
    ///   zero optimizer moments) without altering existing lanes, optimizer
    ///   state, or prior outputs.
    /// - Shrinking retains the `new_rank` most useful lanes ranked by exact
    ///   rank-1 Frobenius norm `||U_r||_2 * ||V_r||_2` (tie-broken by `V`
    ///   second-moment energy, then lane index), preserving their weights and
    ///   optimizer state while reclaiming excess heap memory.
    pub(crate) fn resize(&mut self, new_rank: usize) -> Result<(), String> {
        validate_rank(new_rank)?;
        if new_rank == self.rank {
            return Ok(());
        }

        self.ensure_optimizer();
        let old_rank = self.rank;
        let new_u_len = CTX_DIM
            .checked_mul(new_rank)
            .ok_or_else(|| "resized context factor size overflow".to_string())?;
        let new_v_len = CAND_DIM
            .checked_mul(new_rank)
            .ok_or_else(|| "resized candidate factor size overflow".to_string())?;

        if new_rank > old_rank {
            let added = new_rank - old_rank;
            let first_lane_id = self.next_lane_id;
            let next_lane_id = first_lane_id
                .checked_add(added as u64)
                .ok_or_else(|| "lane id counter overflow".to_string())?;

            let mut new_u = vec![0.0_f32; new_u_len];
            let mut new_u_m = vec![0.0_f32; new_u_len];
            let mut new_u_v = vec![0.0_f32; new_u_len];
            let mut new_u_steps = vec![0_u16; new_u_len];
            for i in 0..CTX_DIM {
                let src = i * old_rank;
                let dst = i * new_rank;
                new_u[dst..dst + old_rank].copy_from_slice(&self.u[src..src + old_rank]);
                new_u_m[dst..dst + old_rank].copy_from_slice(&self.u_m[src..src + old_rank]);
                new_u_v[dst..dst + old_rank].copy_from_slice(&self.u_v[src..src + old_rank]);
                new_u_steps[dst..dst + old_rank]
                    .copy_from_slice(&self.u_steps[src..src + old_rank]);
                for k in 0..added {
                    new_u[dst + old_rank + k] =
                        init_u_entry(self.seed, first_lane_id + k as u64, i);
                }
            }

            let mut new_v = vec![0.0_f32; new_v_len];
            let mut new_v_m = vec![0.0_f32; new_v_len];
            let mut new_v_v = vec![0.0_f32; new_v_len];
            let mut new_v_steps = vec![0_u16; new_v_len];
            for j in 0..CAND_DIM {
                let src = j * old_rank;
                let dst = j * new_rank;
                new_v[dst..dst + old_rank].copy_from_slice(&self.v[src..src + old_rank]);
                new_v_m[dst..dst + old_rank].copy_from_slice(&self.v_m[src..src + old_rank]);
                new_v_v[dst..dst + old_rank].copy_from_slice(&self.v_v[src..src + old_rank]);
                new_v_steps[dst..dst + old_rank]
                    .copy_from_slice(&self.v_steps[src..src + old_rank]);
            }

            self.rank = new_rank;
            self.next_lane_id = next_lane_id;
            self.u = new_u;
            self.u_m = new_u_m;
            self.u_v = new_u_v;
            self.u_steps = new_u_steps;
            self.v = new_v;
            self.v_m = new_v_m;
            self.v_v = new_v_v;
            self.v_steps = new_v_steps;
            return Ok(());
        }

        // Shrinking: score each lane by exact rank-1 Frobenius norm ||U_r||_2 * ||V_r||_2,
        // tie-breaking by V Adam second-moment energy and then original lane index.
        let mut scores = [(0.0_f64, 0.0_f64, 0_usize); MAX_RANK];
        for r in 0..old_rank {
            let mut u_norm_sq = 0.0_f64;
            for i in 0..CTX_DIM {
                let val = self.u[i * old_rank + r] as f64;
                u_norm_sq += val * val;
            }
            let mut v_norm_sq = 0.0_f64;
            let mut v_energy = 0.0_f64;
            for j in 0..CAND_DIM {
                let idx = j * old_rank + r;
                let val = self.v[idx] as f64;
                v_norm_sq += val * val;
                v_energy += self.v_v[idx] as f64;
            }
            let frob = u_norm_sq.sqrt() * v_norm_sq.sqrt();
            scores[r] = (frob, v_energy, r);
        }

        let ranked = &mut scores[..old_rank];
        ranked.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut keep = [0_usize; MAX_RANK];
        for k in 0..new_rank {
            keep[k] = ranked[k].2;
        }
        // Preserve original relative order of retained lanes.
        keep[..new_rank].sort_unstable();

        let mut new_u = vec![0.0_f32; new_u_len];
        let mut new_u_m = vec![0.0_f32; new_u_len];
        let mut new_u_v = vec![0.0_f32; new_u_len];
        let mut new_u_steps = vec![0_u16; new_u_len];
        for i in 0..CTX_DIM {
            let src = i * old_rank;
            let dst = i * new_rank;
            for k in 0..new_rank {
                let old_r = keep[k];
                new_u[dst + k] = self.u[src + old_r];
                new_u_m[dst + k] = self.u_m[src + old_r];
                new_u_v[dst + k] = self.u_v[src + old_r];
                new_u_steps[dst + k] = self.u_steps[src + old_r];
            }
        }

        let mut new_v = vec![0.0_f32; new_v_len];
        let mut new_v_m = vec![0.0_f32; new_v_len];
        let mut new_v_v = vec![0.0_f32; new_v_len];
        let mut new_v_steps = vec![0_u16; new_v_len];
        for j in 0..CAND_DIM {
            let src = j * old_rank;
            let dst = j * new_rank;
            for k in 0..new_rank {
                let old_r = keep[k];
                new_v[dst + k] = self.v[src + old_r];
                new_v_m[dst + k] = self.v_m[src + old_r];
                new_v_v[dst + k] = self.v_v[src + old_r];
                new_v_steps[dst + k] = self.v_steps[src + old_r];
            }
        }

        self.rank = new_rank;
        self.u = new_u;
        self.u_m = new_u_m;
        self.u_v = new_u_v;
        self.u_steps = new_u_steps;
        self.v = new_v;
        self.v_m = new_v_m;
        self.v_v = new_v_v;
        self.v_steps = new_v_steps;
        Ok(())
    }

    /// Encodes the adapter into deterministic portable little-endian bytes.
    ///
    /// Pass `optimizer = false` for a compact inference-only export (weights and
    /// metadata only, no Adam moments or step counters) or `true` for a full
    /// bit-exact resumable training checkpoint.
    pub(crate) fn encode(&self, optimizer: bool) -> Vec<u8> {
        let total_len = encoded_byte_len(self.rank, optimizer)
            .expect("valid adapter rank cannot overflow encoded length");
        let mut out = Vec::with_capacity(total_len);

        let flags = if optimizer { FLAG_HAS_OPTIMIZER } else { 0 };
        out.extend_from_slice(&CHECKPOINT_MAGIC);
        out.extend_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
        out.push(flags);
        out.push(0_u8); // reserved
        out.extend_from_slice(&(self.rank as u16).to_le_bytes());
        out.extend_from_slice(&(CTX_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(CAND_DIM as u16).to_le_bytes());
        out.extend_from_slice(&(CAL_DIM as u16).to_le_bytes());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.next_lane_id.to_le_bytes());
        out.extend_from_slice(&(if optimizer { self.steps } else { 0 }).to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes()); // checksum placeholder

        write_f32_slice(&mut out, &self.cal_w);
        write_f32_slice(&mut out, &self.u);
        write_f32_slice(&mut out, &self.v);

        if optimizer && !self.has_optimizer() {
            // A never-started optimizer serializes as the all-zero state.
            out.resize(total_len, 0);
        } else if optimizer {
            out.extend_from_slice(&self.cal_step.to_le_bytes());
            write_f32_slice(&mut out, &self.cal_m);
            write_f32_slice(&mut out, &self.cal_v);
            write_u16_slice(&mut out, &self.u_steps);
            write_u16_slice(&mut out, &self.v_steps);
            write_f32_slice(&mut out, &self.u_m);
            write_f32_slice(&mut out, &self.u_v);
            write_f32_slice(&mut out, &self.v_m);
            write_f32_slice(&mut out, &self.v_v);
        }

        let checksum = checkpoint_crc64(&out);
        out[40..48].copy_from_slice(&checksum.to_le_bytes());
        debug_assert_eq!(out.len(), total_len);
        out
    }

    /// Decodes an adapter from portable bytes, rejecting any malformed,
    /// truncated, trailing-garbage, corrupted, out-of-bounds, or non-finite
    /// payload **before** performing any heap allocations.
    ///
    /// Inference-only payloads keep only the weights and shape metadata.
    /// They carry no heap allocation for optimizer moments or clocks.
    // TODO(rusty-bends-overhaul): prove decode validates header bounds, exact length, CRC-64, and finiteness before any heap allocation
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < CHECKPOINT_HEADER_LEN {
            return Err(format!(
                "checkpoint too short: {} bytes (minimum {})",
                bytes.len(),
                CHECKPOINT_HEADER_LEN
            ));
        }

        let mut hdr = ByteReader::new(bytes);
        let magic = hdr.read_array::<4>()?;
        if magic != CHECKPOINT_MAGIC {
            return Err("invalid checkpoint magic".to_string());
        }
        let version = hdr.read_u16()?;
        if version != CHECKPOINT_VERSION {
            return Err(format!("unsupported checkpoint version {version}"));
        }
        let flags = hdr.read_u8()?;
        if (flags & !FLAG_HAS_OPTIMIZER) != 0 {
            return Err(format!("unsupported checkpoint flags 0x{flags:02x}"));
        }
        let has_optimizer = (flags & FLAG_HAS_OPTIMIZER) != 0;
        let reserved = hdr.read_u8()?;
        if reserved != 0 {
            return Err(format!(
                "non-zero checkpoint reserved byte 0x{reserved:02x}"
            ));
        }

        let rank = hdr.read_u16()? as usize;
        validate_rank(rank)?;

        let ctx_dim = hdr.read_u16()? as usize;
        if ctx_dim != CTX_DIM {
            return Err(format!(
                "checkpoint context dimension {ctx_dim} does not match expected {CTX_DIM}"
            ));
        }
        let cand_dim = hdr.read_u16()? as usize;
        if cand_dim != CAND_DIM {
            return Err(format!(
                "checkpoint candidate dimension {cand_dim} does not match expected {CAND_DIM}"
            ));
        }
        let cal_dim = hdr.read_u16()? as usize;
        if cal_dim != CAL_DIM {
            return Err(format!(
                "checkpoint calibration dimension {cal_dim} does not match expected {CAL_DIM}"
            ));
        }

        let seed = hdr.read_u64()?;
        let next_lane_id = hdr.read_u64()?;
        if next_lane_id < rank as u64 {
            return Err(format!(
                "checkpoint next_lane_id {next_lane_id} is smaller than rank {rank}"
            ));
        }
        let steps = hdr.read_u64()?;
        let stored_checksum = hdr.read_u64()?;

        let expected_len = encoded_byte_len(rank, has_optimizer)?;
        if bytes.len() != expected_len {
            return Err(format!(
                "checkpoint length mismatch: got {} bytes, expected {expected_len}",
                bytes.len()
            ));
        }

        let computed_checksum = checkpoint_crc64(bytes);
        if computed_checksum != stored_checksum {
            return Err("checkpoint CRC-64 checksum mismatch".to_string());
        }

        // Pre-validate every float and step counter directly from `bytes`
        // BEFORE performing any heap allocation.
        let u_len = CTX_DIM * rank;
        let v_len = CAND_DIM * rank;
        let mut scan = ByteReader::new(&bytes[CHECKPOINT_HEADER_LEN..]);

        validate_f32_stream(&mut scan, CAL_DIM, FloatConstraint::Weight, "cal_w")?;
        validate_f32_stream(&mut scan, u_len, FloatConstraint::Weight, "u")?;
        validate_f32_stream(&mut scan, v_len, FloatConstraint::Weight, "v")?;

        if has_optimizer {
            let cal_step = scan.read_u64()?;
            if cal_step > steps {
                return Err(format!(
                    "checkpoint cal_step {cal_step} exceeds total steps {steps}"
                ));
            }
            validate_f32_stream(&mut scan, CAL_DIM, FloatConstraint::Finite, "cal_m")?;
            validate_f32_stream(
                &mut scan,
                CAL_DIM,
                FloatConstraint::NonNegativeFinite,
                "cal_v",
            )?;
            validate_u16_le(&mut scan, u_len, steps, "u_steps")?;
            validate_u16_le(&mut scan, v_len, steps, "v_steps")?;
            validate_f32_stream(&mut scan, u_len, FloatConstraint::Finite, "u_m")?;
            validate_f32_stream(&mut scan, u_len, FloatConstraint::NonNegativeFinite, "u_v")?;
            validate_f32_stream(&mut scan, v_len, FloatConstraint::Finite, "v_m")?;
            validate_f32_stream(&mut scan, v_len, FloatConstraint::NonNegativeFinite, "v_v")?;
        }
        if scan.remaining() != 0 {
            return Err("checkpoint internal length accounting mismatch".to_string());
        }

        // All bounds, checksums, and float constraints verified: allocate exact buffers.
        let mut reader = ByteReader::new(&bytes[CHECKPOINT_HEADER_LEN..]);
        let mut cal_w = [0.0_f32; CAL_DIM];
        reader.read_f32_into(&mut cal_w)?;
        let u = reader.read_f32_vec(u_len)?;
        let v = reader.read_f32_vec(v_len)?;

        let (cal_step, cal_m, cal_v, u_steps, v_steps, u_m, u_v, v_m, v_v) = if has_optimizer {
            let cal_step = reader.read_u64()?;
            let mut cal_m = [0.0_f32; CAL_DIM];
            let mut cal_v = [0.0_f32; CAL_DIM];
            reader.read_f32_into(&mut cal_m)?;
            reader.read_f32_into(&mut cal_v)?;
            let u_steps = reader.read_u16_vec(u_len)?;
            let v_steps = reader.read_u16_vec(v_len)?;
            let u_m = reader.read_f32_vec(u_len)?;
            let u_v = reader.read_f32_vec(u_len)?;
            let v_m = reader.read_f32_vec(v_len)?;
            let v_v = reader.read_f32_vec(v_len)?;
            (cal_step, cal_m, cal_v, u_steps, v_steps, u_m, u_v, v_m, v_v)
        } else {
            (
                0_u64,
                [0.0_f32; CAL_DIM],
                [0.0_f32; CAL_DIM],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };

        Ok(Self {
            rank,
            seed,
            next_lane_id,
            steps,
            u,
            u_m,
            u_v,
            v,
            v_m,
            v_v,
            u_steps,
            v_steps,
            cal_w,
            cal_m,
            cal_v,
            cal_step,
        })
    }

    fn project_context(&self, ctx_x: &SparseVec<MAX_CTX_ACTIVE>) -> [f32; MAX_RANK] {
        let mut a = [0.0_f32; MAX_RANK];
        let rank = self.rank;
        for p in 0..ctx_x.len {
            let row_base = (ctx_x.idx[p] as usize) * rank;
            let x_val = ctx_x.val[p];
            let u_row = &self.u[row_base..row_base + rank];
            for r in 0..rank {
                a[r] += x_val * u_row[r];
            }
        }
        a
    }

    fn project_candidate(&self, y_c: &SparseVec<MAX_CAND_ACTIVE>) -> [f32; MAX_RANK] {
        let mut b = [0.0_f32; MAX_RANK];
        let rank = self.rank;
        for p in 0..y_c.len {
            let row_base = (y_c.idx[p] as usize) * rank;
            let y_val = y_c.val[p];
            let v_row = &self.v[row_base..row_base + rank];
            for r in 0..rank {
                b[r] += y_val * v_row[r];
            }
        }
        b
    }

    fn score_candidate(
        &self,
        a: &[f32; MAX_RANK],
        y_c: &SparseVec<MAX_CAND_ACTIVE>,
        z_c: &[f32; CAL_DIM],
    ) -> f32 {
        let mut raw = 0.0_f32;
        for k in 0..CAL_DIM {
            raw += self.cal_w[k] * z_c[k];
        }
        let b = self.project_candidate(y_c);
        for r in 0..self.rank {
            raw += a[r] * b[r];
        }
        raw
    }

    fn compute_gradients(
        &self,
        history: &[u32],
        position: usize,
        ids: &[u32],
        base: &[f32],
        target_idx: usize,
    ) -> Result<StepGradients, String> {
        let n = ids.len();
        let rank = self.rank;
        let summary = BaseSummary::compute(ids, base);
        let ctx_x = extract_context_features(history, position, &summary);
        let a = self.project_context(&ctx_x);

        let mut y_all = [SparseVec::<MAX_CAND_ACTIVE>::new(); MAX_CANDIDATES];
        let mut z_all = [[0.0_f32; CAL_DIM]; MAX_CANDIDATES];
        let mut b_all = [[0.0_f32; MAX_RANK]; MAX_CANDIDATES];
        let mut logits_f64 = [0.0_f64; MAX_CANDIDATES];
        let mut sech2 = [1.0_f64; MAX_CANDIDATES];

        let mut max_logit = f64::NEG_INFINITY;
        for &c in &summary.order[..n] {
            let y_c = extract_candidate_features(history, position, ids[c], c, &summary);
            let z_c = extract_cal_features(history, position, ids[c], c, &summary);
            let b_c = self.project_candidate(&y_c);

            let mut raw = 0.0_f32;
            for k in 0..CAL_DIM {
                raw += self.cal_w[k] * z_c[k];
            }
            for r in 0..rank {
                raw += a[r] * b_c[r];
            }

            let t = if raw == 0.0 {
                0.0_f64
            } else {
                ((raw as f64) / (MAX_RESIDUAL as f64)).tanh()
            };
            let delta = (MAX_RESIDUAL as f64) * t;
            let logit = (base[c] as f64) + delta;
            if !logit.is_finite() {
                return Err("non-finite adapted logit during training".to_string());
            }
            if logit > max_logit {
                max_logit = logit;
            }

            y_all[c] = y_c;
            z_all[c] = z_c;
            b_all[c] = b_c;
            logits_f64[c] = logit;
            sech2[c] = 1.0_f64 - t * t;
        }

        // Numerically stable log-softmax & cross-entropy shifted by max_logit
        // (avoids catastrophic cancellation even when |base| ~ 1e38).
        let mut sum_exp = 0.0_f64;
        for &c in &summary.order[..n] {
            sum_exp += (logits_f64[c] - max_logit).exp();
        }
        let log_z = sum_exp.ln();
        let loss_f64 = (log_z - (logits_f64[target_idx] - max_logit)).max(0.0_f64);
        let loss = loss_f64 as f32;
        if !loss.is_finite() {
            return Err(
                "cross-entropy loss overflows finite f32 for extreme base logit span".to_string(),
            );
        }

        let mut cal_grad = [0.0_f64; CAL_DIM];
        let mut d_a = [0.0_f64; MAX_RANK];
        let mut q_acc = [0.0_f64; CAND_DIM];
        let mut q_mask = [0_u64; CAND_MASK_WORDS];

        for &c in &summary.order[..n] {
            let p_c = ((logits_f64[c] - max_logit) - log_z).exp();
            let g_c = p_c - if c == target_idx { 1.0_f64 } else { 0.0_f64 };
            let g_raw = g_c * sech2[c];

            for k in 0..CAL_DIM {
                cal_grad[k] += g_raw * (z_all[c][k] as f64);
            }
            for r in 0..rank {
                d_a[r] += g_raw * (b_all[c][r] as f64);
            }
            let y_c = &y_all[c];
            for p in 0..y_c.len {
                let j = y_c.idx[p] as usize;
                q_acc[j] += g_raw * (y_c.val[p] as f64);
                q_mask[j >> 6] |= 1_u64 << (j & 63);
            }
        }

        // Exact global L2 gradient norm via rank-1 outer product factorization.
        let mut cal_norm_sq = 0.0_f64;
        for &g in &cal_grad {
            cal_norm_sq += g * g;
        }
        let mut x_norm_sq = 0.0_f64;
        for &value in &ctx_x.val[..ctx_x.len] {
            let xv = value as f64;
            x_norm_sq += xv * xv;
        }
        let mut da_norm_sq = 0.0_f64;
        let mut a_norm_sq = 0.0_f64;
        for r in 0..rank {
            da_norm_sq += d_a[r] * d_a[r];
            let av = a[r] as f64;
            a_norm_sq += av * av;
        }
        let mut q_norm_sq = 0.0_f64;
        for (word_idx, &mask) in q_mask.iter().enumerate() {
            let mut word = mask;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let j = word_idx * 64 + bit;
                let qv = q_acc[j];
                q_norm_sq += qv * qv;
            }
        }

        let raw_norm_sq = cal_norm_sq + x_norm_sq * da_norm_sq + q_norm_sq * a_norm_sq;
        let raw_norm = raw_norm_sq.sqrt();
        if !raw_norm.is_finite() {
            return Err("non-finite gradient norm during training".to_string());
        }

        Ok(StepGradients {
            loss,
            raw_norm,
            ctx_x,
            a,
            cal_grad,
            d_a,
            q_acc,
            q_mask,
        })
    }
}

struct StepGradients {
    loss: f32,
    raw_norm: f64,
    ctx_x: SparseVec<MAX_CTX_ACTIVE>,
    a: [f32; MAX_RANK],
    cal_grad: [f64; CAL_DIM],
    d_a: [f64; MAX_RANK],
    q_acc: [f64; CAND_DIM],
    q_mask: [u64; CAND_MASK_WORDS],
}

#[derive(Clone, Copy)]
struct SparseVec<const N: usize> {
    idx: [u16; N],
    val: [f32; N],
    len: usize,
}

impl<const N: usize> SparseVec<N> {
    #[inline]
    const fn new() -> Self {
        Self {
            idx: [0; N],
            val: [0.0; N],
            len: 0,
        }
    }

    #[inline]
    fn push_unique(&mut self, index: usize, value: f32) {
        if value != 0.0 && self.len < N {
            self.idx[self.len] = index as u16;
            self.val[self.len] = value;
            self.len += 1;
        }
    }

    #[inline]
    fn add_hashed(&mut self, dense_end: usize, index: usize, value: f32) {
        if value == 0.0 {
            return;
        }
        let target = index as u16;
        for p in dense_end..self.len {
            if self.idx[p] == target {
                self.val[p] += value;
                return;
            }
        }
        if self.len < N {
            self.idx[self.len] = target;
            self.val[self.len] = value;
            self.len += 1;
        }
    }

    fn normalize_l2(&mut self) {
        let mut norm_sq = 0.0_f64;
        let mut write = 0;
        for read in 0..self.len {
            let v = self.val[read];
            if v != 0.0 {
                self.idx[write] = self.idx[read];
                self.val[write] = v;
                norm_sq += (v as f64) * (v as f64);
                write += 1;
            }
        }
        self.len = write;
        if norm_sq > 0.0 {
            let inv = 1.0_f64 / norm_sq.sqrt();
            for p in 0..self.len {
                self.val[p] = ((self.val[p] as f64) * inv) as f32;
            }
        }
    }
}

struct BaseSummary {
    len: usize,
    order: [usize; MAX_CANDIDATES],
    rank_of: [usize; MAX_CANDIDATES],
    shifted: [f64; MAX_CANDIDATES],   // base[c] - base_max (<= 0.0)
    centered: [f64; MAX_CANDIDATES],  // base[c] - base_mean (shift-invariant)
    log_probs: [f64; MAX_CANDIDATES], // log softmax(base)[c] (<= 0.0)
    probs: [f32; MAX_CANDIDATES],
    entropy_norm: f32,
    margin01: f32,
}

impl BaseSummary {
    fn compute(ids: &[u32], base: &[f32]) -> Self {
        let n = ids.len();
        let mut order = [0_usize; MAX_CANDIDATES];
        for (i, slot) in order[..n].iter_mut().enumerate() {
            *slot = i;
        }
        // Deterministic permutation-invariant sort: higher base logit first, lower token ID breaks ties.
        order[..n].sort_unstable_by(|&a, &b| {
            base[b]
                .total_cmp(&base[a])
                .then_with(|| ids[a].cmp(&ids[b]))
        });

        let mut rank_of = [0_usize; MAX_CANDIDATES];
        for r in 0..n {
            rank_of[order[r]] = r;
        }

        let base_max = base[order[0]] as f64;
        let base_second = if n >= 2 {
            base[order[1]] as f64
        } else {
            base_max
        };

        let mut shifted = [0.0_f64; MAX_CANDIDATES];
        let mut sum_shifted = 0.0_f64;
        let mut sum_exp = 0.0_f64;
        for &c in &order[..n] {
            let s = (base[c] as f64) - base_max;
            shifted[c] = s;
            sum_shifted += s;
            sum_exp += s.exp();
        }
        let shifted_mean = sum_shifted / (n as f64);
        let log_z = sum_exp.ln();

        let mut centered = [0.0_f64; MAX_CANDIDATES];
        let mut log_probs = [0.0_f64; MAX_CANDIDATES];
        let mut probs = [0.0_f32; MAX_CANDIDATES];
        let mut entropy = 0.0_f64;
        for &c in &order[..n] {
            centered[c] = shifted[c] - shifted_mean;
            let lp = shifted[c] - log_z;
            log_probs[c] = lp;
            let p = lp.exp();
            probs[c] = p as f32;
            if p > 1e-15 {
                entropy -= p * lp;
            }
        }
        let max_entropy = (n.max(2) as f64).ln();
        let entropy_norm = (entropy / max_entropy).clamp(0.0, 1.0) as f32;
        let margin01 = (((base_max - base_second).clamp(0.0, 64.0)) / 4.0).tanh() as f32;

        Self {
            len: n,
            order,
            rank_of,
            shifted,
            centered,
            log_probs,
            probs,
            entropy_norm,
            margin01,
        }
    }
}

#[inline]
fn validate_rank(rank: usize) -> Result<(), String> {
    // TODO(rusty-bends-overhaul): prove rank in 1..=MAX_RANK enforces bounded allocations and gradient-live factors
    if rank == 0 || rank > MAX_RANK {
        return Err(format!("rank must be in 1..={MAX_RANK}, got {rank}"));
    }
    Ok(())
}

fn validate_inputs(
    history: &[u32],
    position: usize,
    ids: &[u32],
    base: &[f32],
) -> Result<(), String> {
    if ids.is_empty() || ids.len() > MAX_CANDIDATES {
        return Err(format!(
            "candidate count must be in 1..={MAX_CANDIDATES}, got {}",
            ids.len()
        ));
    }
    if base.len() != ids.len() {
        return Err(format!(
            "base logit length {} does not match candidate length {}",
            base.len(),
            ids.len()
        ));
    }
    if position > MAX_POSITION {
        return Err(format!(
            "draft position must be in 0..={MAX_POSITION}, got {position}"
        ));
    }
    if history.len() > MAX_HISTORY {
        return Err(format!(
            "history length must be <= {MAX_HISTORY}, got {}",
            history.len()
        ));
    }
    for (i, &b) in base.iter().enumerate() {
        if !b.is_finite() {
            return Err(format!("non-finite base logit at index {i}: {b}"));
        }
    }
    for i in 0..ids.len() {
        for j in (i + 1)..ids.len() {
            if ids[i] == ids[j] {
                return Err(format!("duplicate candidate token id {}", ids[i]));
            }
        }
    }
    Ok(())
}

#[inline]
fn position_bucket(position: usize) -> usize {
    match position {
        0 => 0,
        1..=3 => 1,
        4..=10 => 2,
        _ => 3,
    }
}

fn extract_context_features(
    history: &[u32],
    position: usize,
    summary: &BaseSummary,
) -> SparseVec<MAX_CTX_ACTIVE> {
    let mut x = SparseVec::<MAX_CTX_ACTIVE>::new();
    let p_norm = (position as f32) / (MAX_POSITION as f32);
    let pos_bucket = position_bucket(position);
    let h_len = history.len();

    // Unique history tokens (small stack buffer, h_len <= 8).
    let mut unique = [0_u32; MAX_HISTORY];
    let mut unique_len = 0_usize;
    for &tok in history {
        if !unique[..unique_len].contains(&tok) {
            unique[unique_len] = tok;
            unique_len += 1;
        }
    }
    let unique_ratio = if h_len > 0 {
        (unique_len as f32) / (h_len as f32)
    } else {
        0.0
    };
    let hist_repeat = if h_len >= 2 && history[h_len - 1] == history[h_len - 2] {
        1.0
    } else {
        0.0
    };

    // Dense collision-free context slots [0..48).
    x.push_unique(0, 1.0);
    x.push_unique(1 + position, 1.0);
    x.push_unique(32, p_norm);
    x.push_unique(33, 1.0 - p_norm);
    x.push_unique(34, p_norm * p_norm);
    x.push_unique(35 + pos_bucket, 1.0);
    x.push_unique(39, summary.entropy_norm);
    x.push_unique(40, 1.0 - summary.entropy_norm);
    x.push_unique(41, summary.margin01);
    x.push_unique(42, 1.0 - summary.margin01);
    x.push_unique(43, (h_len as f32) / (MAX_HISTORY as f32));
    x.push_unique(44, if h_len == 0 { 1.0 } else { 0.0 });
    x.push_unique(45, hist_repeat);
    x.push_unique(46, unique_ratio);
    x.push_unique(
        47,
        ((summary.len as f32) - 1.0) / ((MAX_CANDIDATES - 1) as f32),
    );

    let dense_end = x.len;

    // Signed Count-Sketch context hashes [48..560).
    if h_len >= 1 {
        let t1 = history[h_len - 1];
        let (b, s) = hash_tok(SALT_CTX_LAG1_A, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.75 * s);
        let (b, s) = hash_tok(SALT_CTX_LAG1_B, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.75 * s);
        let (b, s) = hash_pair(SALT_CTX_LAG1_POS, t1, pos_bucket as u32, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.50 * s);
    }
    if h_len >= 2 {
        let t1 = history[h_len - 1];
        let t2 = history[h_len - 2];
        let (b, s) = hash_tok(SALT_CTX_LAG2_A, t2, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.55 * s);
        let (b, s) = hash_tok(SALT_CTX_LAG2_B, t2, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.55 * s);
        let (b, s) = hash_pair(SALT_CTX_BIGRAM_A, t2, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.70 * s);
        let (b, s) = hash_pair(SALT_CTX_BIGRAM_B, t2, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.70 * s);
    }
    if h_len >= 3 {
        let t1 = history[h_len - 1];
        let t2 = history[h_len - 2];
        let t3 = history[h_len - 3];
        let (b, s) = hash_tok(SALT_CTX_LAG3, t3, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.45 * s);
        let (b, s) = hash_pair(SALT_CTX_SKIP_BIGRAM, t3, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.45 * s);
        let (b, s) = hash_triple(SALT_CTX_TRIGRAM, t3, t2, t1, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.60 * s);
    }
    if h_len >= 4 {
        let t4 = history[h_len - 4];
        let (b, s) = hash_tok(SALT_CTX_LAG4, t4, CTX_HASH_MASK);
        x.add_hashed(dense_end, CTX_DENSE + b, 0.35 * s);
    }
    if unique_len > 0 {
        let bag_w = 0.30 / (unique_len as f32).sqrt();
        for &tok in &unique[..unique_len] {
            let (b, s) = hash_tok(SALT_CTX_BAG, tok, CTX_HASH_MASK);
            x.add_hashed(dense_end, CTX_DENSE + b, bag_w * s);
        }
    }

    x.normalize_l2();
    x
}

fn extract_candidate_features(
    history: &[u32],
    position: usize,
    tok: u32,
    cand_idx: usize,
    summary: &BaseSummary,
) -> SparseVec<MAX_CAND_ACTIVE> {
    let mut y = SparseVec::<MAX_CAND_ACTIVE>::new();
    let rank_c = summary.rank_of[cand_idx];
    let pos_bucket = position_bucket(position);

    let centered = summary.centered[cand_idx].clamp(-16.0, 16.0);
    let linear_scaled = (centered / 16.0) as f32;
    let tanh_centered = (centered / 4.0).tanh() as f32;
    let gap_top = (summary.shifted[cand_idx].clamp(-64.0, 0.0) / 4.0).tanh() as f32;
    let log_prob_norm = (summary.log_probs[cand_idx].clamp(-12.0, 0.0) / 12.0) as f32;
    let norm_rank = (rank_c as f32) / ((summary.len.saturating_sub(1)).max(1) as f32);
    let top2_signed = match rank_c {
        0 => summary.margin01,
        1 => -summary.margin01,
        _ => 0.0,
    };

    // Dense collision-free candidate slots [0..32).
    y.push_unique(rank_c, 1.0);
    y.push_unique(16, linear_scaled);
    y.push_unique(17, tanh_centered);
    y.push_unique(18, gap_top);
    y.push_unique(19, summary.probs[cand_idx]);
    y.push_unique(20, log_prob_norm);
    y.push_unique(21, norm_rank);
    y.push_unique(22, top2_signed);

    let h_len = history.len();
    let mut matched_any = false;
    for lag in 1..=h_len {
        if history[h_len - lag] == tok {
            y.push_unique(23 + (lag - 1), 1.0);
            matched_any = true;
        }
    }
    if matched_any {
        y.push_unique(31, 1.0);
    }

    let dense_end = y.len;

    // Signed Count-Sketch candidate token hashes [32..544).
    let (b, s) = hash_tok(SALT_CAND_TOK_A, tok, CAND_HASH_MASK);
    y.add_hashed(dense_end, CAND_DENSE + b, 0.85 * s);
    let (b, s) = hash_tok(SALT_CAND_TOK_B, tok, CAND_HASH_MASK);
    y.add_hashed(dense_end, CAND_DENSE + b, 0.85 * s);
    let (b, s) = hash_tok(SALT_CAND_TOK_C, tok, CAND_HASH_MASK);
    y.add_hashed(dense_end, CAND_DENSE + b, 0.85 * s);
    let (b, s) = hash_pair(SALT_CAND_TOK_POS, tok, pos_bucket as u32, CAND_HASH_MASK);
    y.add_hashed(dense_end, CAND_DENSE + b, 0.50 * s);
    if h_len >= 1 {
        let (b, s) = hash_pair(SALT_CAND_PAIR, history[h_len - 1], tok, CAND_HASH_MASK);
        y.add_hashed(dense_end, CAND_DENSE + b, 0.65 * s);
    }

    y.normalize_l2();
    y
}

fn extract_cal_features(
    history: &[u32],
    position: usize,
    tok: u32,
    cand_idx: usize,
    summary: &BaseSummary,
) -> [f32; CAL_DIM] {
    let mut z = [0.0_f32; CAL_DIM];
    let rank_c = summary.rank_of[cand_idx];
    let p_norm = (position as f32) / (MAX_POSITION as f32);
    let is_anchor = if position == 0 { 1.0 } else { 0.0 };

    let centered = summary.centered[cand_idx].clamp(-16.0, 16.0);
    let s_c = (centered / 4.0) as f32; // Linear temperature feature in [-4, 4]
    let tanh_centered = (centered / 4.0).tanh() as f32;
    let gap_top = (summary.shifted[cand_idx].clamp(-64.0, 0.0) / 4.0).tanh() as f32;
    let log_prob_norm = (summary.log_probs[cand_idx].clamp(-12.0, 0.0) / 12.0) as f32;
    let norm_rank = (rank_c as f32) / ((summary.len.saturating_sub(1)).max(1) as f32);

    z[rank_c] = 1.0;
    z[16] = s_c;
    z[17] = s_c * p_norm;
    z[18] = s_c * is_anchor;
    z[19] = tanh_centered;
    z[20] = gap_top;
    z[21] = gap_top * p_norm;
    z[22] = summary.probs[cand_idx];
    z[23] = log_prob_norm;
    z[24] = norm_rank;
    z[25] = norm_rank * p_norm;
    z[26] = match rank_c {
        0 => summary.margin01,
        1 => -summary.margin01,
        _ => 0.0,
    };
    z[27] = if rank_c == 1 {
        1.0 - summary.margin01
    } else {
        0.0
    };

    let h_len = history.len();
    let lag1 = h_len >= 1 && history[h_len - 1] == tok;
    let lag2 = h_len >= 2 && history[h_len - 2] == tok;
    let older = h_len >= 3 && history[..h_len - 2].contains(&tok);
    z[28] = if lag1 { 1.0 } else { 0.0 };
    z[29] = if lag2 { 1.0 } else { 0.0 };
    z[30] = if older { 1.0 } else { 0.0 };
    z[31] = if lag1 || lag2 || older { p_norm } else { 0.0 };
    z
}

#[inline]
fn squash_residual(raw: f32) -> f32 {
    if raw == 0.0 {
        0.0
    } else {
        ((MAX_RESIDUAL as f64) * ((raw as f64) / (MAX_RESIDUAL as f64)).tanh()) as f32
    }
}

#[inline]
fn pow_u64(mut base: f64, mut exp: u64) -> f64 {
    if exp >= 100_000 {
        return 0.0;
    }
    let mut acc = 1.0_f64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        base *= base;
        exp >>= 1;
    }
    acc
}

#[inline]
fn adam_bias_correction(step: u64) -> (f64, f64) {
    let bc1 = (1.0_f64 - pow_u64(ADAM_BETA1, step)).max(1e-12);
    let bc2 = (1.0_f64 - pow_u64(ADAM_BETA2, step)).max(1e-12);
    (1.0_f64 / bc1, 1.0_f64 / bc2)
}

#[inline]
fn adamw_update(
    weight: &mut f32,
    m: &mut f32,
    v: &mut f32,
    grad: f64,
    lr: f64,
    decay: f64,
    (inv_bc1, inv_bc2): (f64, f64),
) {
    let m_next = ADAM_BETA1 * (*m as f64) + (1.0 - ADAM_BETA1) * grad;
    let v_next = (ADAM_BETA2 * (*v as f64) + (1.0 - ADAM_BETA2) * grad * grad).max(0.0);
    let m_hat = m_next * inv_bc1;
    let v_hat = v_next * inv_bc2;
    let step = lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
    let w_next =
        ((*weight as f64) * decay - step).clamp(-(MAX_WEIGHT_ABS as f64), MAX_WEIGHT_ABS as f64);

    if w_next.is_finite() && m_next.is_finite() && v_next.is_finite() {
        *weight = w_next as f32;
        *m = m_next as f32;
        *v = (v_next as f32).max(0.0);
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn bucket_and_sign(h: u64, mask: usize) -> (usize, f32) {
    let bucket = (h as usize) & mask;
    let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
    (bucket, sign)
}

#[inline]
fn hash_tok(salt: u64, tok: u32, mask: usize) -> (usize, f32) {
    let h = mix64(salt ^ mix64(tok as u64));
    bucket_and_sign(h, mask)
}

#[inline]
fn hash_pair(salt: u64, a: u32, b: u32, mask: usize) -> (usize, f32) {
    let packed = ((a as u64) << 32) | (b as u64);
    let h = mix64(salt ^ mix64(packed));
    bucket_and_sign(h, mask)
}

#[inline]
fn hash_triple(salt: u64, a: u32, b: u32, c: u32, mask: usize) -> (usize, f32) {
    let packed = ((a as u64) << 32) | (b as u64);
    let h = mix64(salt ^ mix64(packed) ^ mix64((c as u64).wrapping_mul(0x517c_c1b7_2722_0a95)));
    bucket_and_sign(h, mask)
}

#[inline]
fn init_u_entry(seed: u64, lane_id: u64, feat_idx: usize) -> f32 {
    let h = mix64(
        seed ^ mix64(lane_id.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ mix64((feat_idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95)),
    );
    const INV_20: f32 = 1.0 / 1_048_576.0;
    let u0 = (h & 0xF_FFFF) as f32 * INV_20;
    let u1 = ((h >> 20) & 0xF_FFFF) as f32 * INV_20;
    let u2 = ((h >> 40) & 0xF_FFFF) as f32 * INV_20;
    // Centered Irwin-Hall(3): mean 0, std 0.5 * INIT_U_SCALE = 0.25, bounded in [-0.75, 0.75].
    (u0 + u1 + u2 - 1.5) * INIT_U_SCALE
}

fn encoded_byte_len(rank: usize, optimizer: bool) -> Result<usize, String> {
    validate_rank(rank)?;
    let u_elems = CTX_DIM
        .checked_mul(rank)
        .ok_or_else(|| "encoded context factor length overflow".to_string())?;
    let v_elems = CAND_DIM
        .checked_mul(rank)
        .ok_or_else(|| "encoded candidate factor length overflow".to_string())?;
    let weight_elems = CAL_DIM
        .checked_add(u_elems)
        .and_then(|n| n.checked_add(v_elems))
        .ok_or_else(|| "encoded weight element count overflow".to_string())?;
    let weight_bytes = weight_elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| "encoded weight byte count overflow".to_string())?;

    let mut total = CHECKPOINT_HEADER_LEN
        .checked_add(weight_bytes)
        .ok_or_else(|| "encoded total byte count overflow".to_string())?;

    if optimizer {
        let moment_bytes = weight_bytes
            .checked_mul(2)
            .ok_or_else(|| "encoded moment byte count overflow".to_string())?;
        let step_elems = u_elems
            .checked_add(v_elems)
            .ok_or_else(|| "encoded step counter count overflow".to_string())?;
        let step_bytes = step_elems
            .checked_mul(size_of::<u16>())
            .and_then(|n| n.checked_add(size_of::<u64>())) // dense calibration clock
            .ok_or_else(|| "encoded step counter byte count overflow".to_string())?;
        total = total
            .checked_add(moment_bytes)
            .and_then(|n| n.checked_add(step_bytes))
            .ok_or_else(|| "encoded optimizer checkpoint byte count overflow".to_string())?;
    }

    Ok(total)
}

fn write_f32_slice(out: &mut Vec<u8>, values: &[f32]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_u16_slice(out: &mut Vec<u8>, values: &[u16]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

const CRC64_TABLE: [u64; 256] = make_crc64_table();

const fn make_crc64_table() -> [u64; 256] {
    // Standard CRC-64/XZ (ECMA-182 reflected polynomial).
    const POLY: u64 = 0xc96c_5795_d787_0f42;
    let mut table = [0_u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u64;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

fn crc64_update(mut crc: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        let idx = ((crc ^ (b as u64)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC64_TABLE[idx];
    }
    crc
}

fn checkpoint_crc64(bytes: &[u8]) -> u64 {
    // Hash header prefix [0..40) and entire payload [48..), skipping the checksum slot [40..48).
    let mut crc = !0_u64;
    crc = crc64_update(crc, &bytes[..40]);
    crc = crc64_update(crc, &bytes[CHECKPOINT_HEADER_LEN..]);
    !crc
}

#[derive(Clone, Copy)]
enum FloatConstraint {
    Weight,
    Finite,
    NonNegativeFinite,
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or_else(|| "checkpoint read offset overflow".to_string())?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "unexpected end of checkpoint".to_string())?;
        self.pos = end;
        let mut out = [0_u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_f32_into(&mut self, dst: &mut [f32]) -> Result<(), String> {
        for slot in dst {
            *slot = self.read_f32()?;
        }
        Ok(())
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0_f32; len];
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    fn read_u16_vec(&mut self, len: usize) -> Result<Vec<u16>, String> {
        let mut out = vec![0_u16; len];
        for slot in &mut out {
            *slot = self.read_u16()?;
        }
        Ok(out)
    }
}

fn validate_f32_stream(
    reader: &mut ByteReader<'_>,
    count: usize,
    constraint: FloatConstraint,
    label: &str,
) -> Result<(), String> {
    for idx in 0..count {
        let val = reader.read_f32()?;
        let ok = match constraint {
            FloatConstraint::Weight => val.is_finite() && val.abs() <= MAX_WEIGHT_ABS,
            FloatConstraint::Finite => val.is_finite() && val.abs() <= MAX_GRAD_NORM,
            FloatConstraint::NonNegativeFinite => {
                (0.0..=MAX_GRAD_NORM * MAX_GRAD_NORM).contains(&val)
            }
        };
        if !ok {
            return Err(format!(
                "invalid float in checkpoint field {label}[{idx}]: {val}"
            ));
        }
    }
    Ok(())
}

fn validate_u16_le(
    reader: &mut ByteReader<'_>,
    count: usize,
    max_val: u64,
    label: &str,
) -> Result<(), String> {
    for idx in 0..count {
        let val = u64::from(reader.read_u16()?);
        if val > max_val {
            return Err(format!(
                "checkpoint field {label}[{idx}] = {val} exceeds total steps {max_val}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    type Probe<'a> = (&'a [u32], usize, &'a [u32], &'a [f32]);
    type Example<'a> = (&'a [u32], usize, &'a [u32], &'a [f32], u32);

    fn heap_capacity_bytes(adapter: &Adapter) -> usize {
        (adapter.u.capacity()
            + adapter.u_m.capacity()
            + adapter.u_v.capacity()
            + adapter.v.capacity()
            + adapter.v_m.capacity()
            + adapter.v_v.capacity())
            * size_of::<f32>()
            + (adapter.u_steps.capacity() + adapter.v_steps.capacity()) * size_of::<u16>()
    }

    fn eval_ce_loss_f64(
        adapter: &Adapter,
        history: &[u32],
        position: usize,
        ids: &[u32],
        base: &[f32],
        target_idx: usize,
    ) -> f64 {
        let mut out = vec![0.0_f32; ids.len()];
        adapter
            .logits(history, position, ids, base, &mut out)
            .expect("logits must succeed");
        let max_l = out
            .iter()
            .map(|&v| v as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = out.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
        let lse = max_l + sum_exp.ln();
        (lse - (out[target_idx] as f64)).max(0.0)
    }

    fn resign_checkpoint(buf: &mut [u8]) {
        let crc = checkpoint_crc64(buf);
        buf[40..48].copy_from_slice(&crc.to_le_bytes());
    }

    #[test]
    fn exact_identity_at_init_and_gradient_live() {
        assert!((32..=128).contains(&MAX_RANK));

        for &rank in &[1, 4, 16, MAX_RANK] {
            let mut adapter = Adapter::new(rank, 0x1234_5678_9abc_def0).unwrap();
            assert_eq!(adapter.rank(), rank);
            assert_eq!(adapter.steps(), 0);
            assert!(adapter.u.iter().any(|&x| x != 0.0));
            assert!(adapter.v.iter().all(|&x| x == 0.0));
            assert!(adapter.cal_w.iter().all(|&x| x == 0.0));

            let cases: &[Probe<'_>] = &[
                (&[], 0, &[7], &[1.25]),
                (&[10, 20, 30], 0, &[100, 101, 102], &[2.5, -0.5, 0.25]),
                (
                    &[1, 2, 3, 4, 5, 6, 7, 8],
                    30,
                    &[
                        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                    ],
                    &[
                        3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0,
                        -3.5, -4.0, -4.5,
                    ],
                ),
                (&[0, u32::MAX], 15, &[0, u32::MAX], &[-1e10, 1e10]),
            ];

            for &(hist, pos, ids, base) in cases {
                let mut out = vec![999.0_f32; ids.len()];
                adapter.logits(hist, pos, ids, base, &mut out).unwrap();
                for i in 0..ids.len() {
                    assert_eq!(
                        out[i].to_bits(),
                        base[i].to_bits(),
                        "rank={rank} pos={pos} idx={i} not bit-identical at init"
                    );
                }
            }

            // Step 1: V and cal_w move immediately; step 2: U moves immediately.
            let ids = [500, 501, 502, 503];
            let base = [2.0, 0.2, -0.5, -1.0];
            let u_before = adapter.u.clone();
            let loss1 = adapter
                .train(&[11, 22, 33], 2, &ids, &base, 501, 0.05)
                .unwrap()
                .unwrap();
            assert!(loss1.is_finite() && loss1 > 0.0);
            assert_eq!(adapter.steps(), 1);
            assert!(
                adapter.v.iter().any(|&x| x != 0.0),
                "V must be gradient-live on step 1"
            );
            assert!(
                adapter.cal_w.iter().any(|&x| x != 0.0),
                "cal_w must be gradient-live on step 1"
            );
            assert_eq!(adapter.u, u_before, "U has zero step-1 grad when V=0");

            let loss2 = adapter
                .train(&[11, 22, 33], 2, &ids, &base, 501, 0.05)
                .unwrap()
                .unwrap();
            assert!(loss2.is_finite() && loss2 < loss1);
            assert_eq!(adapter.steps(), 2);
            assert_ne!(adapter.u, u_before, "U must be gradient-live by step 2");
        }
    }

    #[test]
    fn finite_difference_gradients_match_analytic() {
        let mut adapter = Adapter::new(6, 42).unwrap();
        let history = [101, 202, 303, 202];
        let position = 5;
        let ids = [401, 202, 403, 404, 405];
        let base = [1.4, 0.9, 0.3, -0.4, -1.2];
        let target_idx = 2;

        // Warm up a few steps so cal_w, U, and V are all non-zero and interacting.
        for step in 0..6 {
            let tgt = ids[(step + 1) % ids.len()];
            adapter
                .train(&history, position, &ids, &base, tgt, 0.08)
                .unwrap()
                .unwrap();
        }

        let grads = adapter
            .compute_gradients(&history, position, &ids, &base, target_idx)
            .unwrap();
        let eps = 1e-3_f32;
        let rank = adapter.rank();

        // 1. Check all calibration weights cal_w.
        for k in 0..CAL_DIM {
            let mut plus = adapter.clone();
            let mut minus = adapter.clone();
            plus.cal_w[k] += eps;
            minus.cal_w[k] -= eps;
            let num = (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
                - eval_ce_loss_f64(&minus, &history, position, &ids, &base, target_idx))
                / (2.0 * eps as f64);
            let ana = grads.cal_grad[k];
            let err = (num - ana).abs();
            let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
            assert!(
                err <= tol,
                "cal_w[{k}] finite diff mismatch: num={num}, ana={ana}, err={err}"
            );
        }

        // 2. Check active rows of U across all lanes.
        for p in 0..grads.ctx_x.len {
            let i = grads.ctx_x.idx[p] as usize;
            let xv = grads.ctx_x.val[p] as f64;
            for r in 0..rank {
                let mut plus = adapter.clone();
                let mut minus = adapter.clone();
                plus.u[i * rank + r] += eps;
                minus.u[i * rank + r] -= eps;
                let num = (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
                    - eval_ce_loss_f64(&minus, &history, position, &ids, &base, target_idx))
                    / (2.0 * eps as f64);
                let ana = xv * grads.d_a[r];
                let err = (num - ana).abs();
                let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
                assert!(
                    err <= tol,
                    "U[{i},{r}] finite diff mismatch: num={num}, ana={ana}, err={err}"
                );
            }
        }

        // 3. Check a sample of active rows of V across all lanes.
        let mut checked_v = 0_usize;
        for word_idx in 0..CAND_MASK_WORDS {
            let mut word = grads.q_mask[word_idx];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let j = word_idx * 64 + bit;
                let qv = grads.q_acc[j];
                for r in 0..rank {
                    let mut plus = adapter.clone();
                    let mut minus = adapter.clone();
                    plus.v[j * rank + r] += eps;
                    minus.v[j * rank + r] -= eps;
                    let num =
                        (eval_ce_loss_f64(&plus, &history, position, &ids, &base, target_idx)
                            - eval_ce_loss_f64(
                                &minus, &history, position, &ids, &base, target_idx,
                            ))
                            / (2.0 * eps as f64);
                    let ana = qv * (grads.a[r] as f64);
                    let err = (num - ana).abs();
                    let tol = 2e-3 + 1e-2 * ana.abs().max(num.abs());
                    assert!(
                        err <= tol,
                        "V[{j},{r}] finite diff mismatch: num={num}, ana={ana}, err={err}"
                    );
                }
                checked_v += 1;
            }
        }
        assert!(
            checked_v >= 15,
            "expected many active V rows, got {checked_v}"
        );
    }

    #[test]
    fn online_learning_bilinear_disambiguation_and_calibration() {
        // Pure long-range bilinear test: identical base logits AND identical immediate predecessor (20),
        // differing ONLY in lag-2/lag-3 history tokens. Neither cal_w nor (prev, cand) can solve this.
        let mut adapter = Adapter::new(8, 1337).unwrap();
        let ids = [9001, 9002, 9003, 9004];
        let base = [0.5, 0.5, 0.5, 0.5];
        let tasks: &[(&[u32], usize, u32)] = &[
            (&[10, 100, 20], 1, 9001),
            (&[11, 200, 20], 1, 9002),
            (&[12, 300, 20], 1, 9003),
            (&[13, 400, 20], 1, 9004),
        ];

        let mut init_loss = 0.0_f64;
        for &(hist, pos, tgt) in tasks {
            let idx = ids.iter().position(|&id| id == tgt).unwrap();
            init_loss += eval_ce_loss_f64(&adapter, hist, pos, &ids, &base, idx);
        }
        init_loss /= tasks.len() as f64;

        for _epoch in 0..40 {
            for &(hist, pos, tgt) in tasks {
                let loss = adapter
                    .train(hist, pos, &ids, &base, tgt, 0.05)
                    .unwrap()
                    .unwrap();
                assert!(loss.is_finite());
            }
        }

        let mut final_loss = 0.0_f64;
        let mut out = [0.0_f32; 4];
        for &(hist, pos, tgt) in tasks {
            let idx = ids.iter().position(|&id| id == tgt).unwrap();
            final_loss += eval_ce_loss_f64(&adapter, hist, pos, &ids, &base, idx);
            adapter.logits(hist, pos, &ids, &base, &mut out).unwrap();
            let pred = out
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(pred, idx, "adapter failed to disambiguate bilinear context");
        }
        final_loss /= tasks.len() as f64;
        assert!(
            final_loss < init_loss * 0.1,
            "expected >10x loss reduction: init={init_loss:.4}, final={final_loss:.4}"
        );

        // Position-dependent base-logit recalibration test.
        let mut cal_adapter = Adapter::new(4, 99).unwrap();
        let cal_ids = [1000, 2000, 3000];
        let cal_base = [2.2, 0.4, -1.0];
        let loss_before = eval_ce_loss_f64(&cal_adapter, &[50], 24, &cal_ids, &cal_base, 1);
        for _ in 0..40 {
            // At position 0, drafter rank-0 is right; at position 24, drafter rank-1 is right.
            cal_adapter
                .train(&[50], 0, &cal_ids, &cal_base, 1000, 0.05)
                .unwrap();
            cal_adapter
                .train(&[50], 24, &cal_ids, &cal_base, 2000, 0.05)
                .unwrap();
        }
        let loss_after = eval_ce_loss_f64(&cal_adapter, &[50], 24, &cal_ids, &cal_base, 1);
        assert!(loss_after < loss_before * 0.25);

        let mut out0 = [0.0_f32; 3];
        let mut out24 = [0.0_f32; 3];
        cal_adapter
            .logits(&[50], 0, &cal_ids, &cal_base, &mut out0)
            .unwrap();
        cal_adapter
            .logits(&[50], 24, &cal_ids, &cal_base, &mut out24)
            .unwrap();
        assert!(out0[0] > out0[1]);
        assert!(out24[1] > out24[0]);
    }

    #[test]
    fn missing_target_returns_none_without_mutation() {
        let mut adapter = Adapter::new(8, 7).unwrap();
        adapter
            .train(&[1, 2], 0, &[10, 20, 30], &[1.0, 0.0, -1.0], 20, 0.05)
            .unwrap()
            .unwrap();
        let before = adapter.encode(true);
        let steps_before = adapter.steps();

        let res = adapter
            .train(&[1, 2], 0, &[10, 20, 30], &[1.0, 0.0, -1.0], 999, 0.05)
            .unwrap();
        assert_eq!(res, None);
        assert_eq!(adapter.steps(), steps_before);
        assert_eq!(adapter.encode(true), before);
    }

    #[test]
    fn permutation_equivariance_logits_and_train() {
        let mut a = Adapter::new(8, 77).unwrap();
        let mut b = Adapter::new(8, 77).unwrap();

        let hist = [5, 15, 25];
        let ids_a = [101, 202, 303, 404, 505];
        let base_a = [1.5, 0.5, 0.5, -0.3, -1.8];
        let perm = [3, 0, 4, 2, 1];
        let ids_b: Vec<u32> = perm.iter().map(|&i| ids_a[i]).collect();
        let base_b: Vec<f32> = perm.iter().map(|&i| base_a[i]).collect();

        for step in 0..10 {
            let tgt = ids_a[step % ids_a.len()];
            let la = a
                .train(&hist, 3, &ids_a, &base_a, tgt, 0.04)
                .unwrap()
                .unwrap();
            let lb = b
                .train(&hist, 3, &ids_b, &base_b, tgt, 0.04)
                .unwrap()
                .unwrap();
            assert_eq!(la.to_bits(), lb.to_bits());
        }

        assert_eq!(a.encode(true), b.encode(true));

        let mut out_a = [0.0_f32; 5];
        let mut out_b = [0.0_f32; 5];
        a.logits(&hist, 3, &ids_a, &base_a, &mut out_a).unwrap();
        b.logits(&hist, 3, &ids_b, &base_b, &mut out_b).unwrap();
        for (pb, &pa) in perm.iter().enumerate() {
            assert_eq!(out_b[pb].to_bits(), out_a[pa].to_bits());
        }
    }

    #[test]
    fn grow_preserves_outputs_and_optimizer_and_learns_new_lanes() {
        let mut adapter = Adapter::new(4, 555).unwrap();
        let probes: &[Probe<'_>] = &[
            (&[10, 20], 0, &[100, 101, 102, 103], &[1.2, 0.4, -0.2, -1.0]),
            (&[30, 40, 50], 7, &[200, 201, 202], &[0.1, 0.1, 0.1]),
            (&[], 29, &[300, 301], &[2.0, -2.0]),
        ];

        for _ in 0..15 {
            adapter
                .train(
                    &[10, 20],
                    0,
                    &[100, 101, 102, 103],
                    &[1.2, 0.4, -0.2, -1.0],
                    102,
                    0.05,
                )
                .unwrap();
        }

        let before_outs: Vec<Vec<u32>> = probes
            .iter()
            .map(|&(h, p, ids, base)| {
                let mut out = vec![0.0_f32; ids.len()];
                adapter.logits(h, p, ids, base, &mut out).unwrap();
                out.iter().map(|v| v.to_bits()).collect()
            })
            .collect();
        let before_u = adapter.u.clone();
        let before_um = adapter.u_m.clone();
        let before_uv = adapter.u_v.clone();
        let before_v = adapter.v.clone();
        let before_vm = adapter.v_m.clone();
        let before_vv = adapter.v_v.clone();
        let before_us = adapter.u_steps.clone();
        let before_vs = adapter.v_steps.clone();
        let before_steps = adapter.steps();

        // Grow from 4 -> 12 lanes.
        adapter.resize(12).unwrap();
        assert_eq!(adapter.rank(), 12);
        assert_eq!(adapter.steps(), before_steps);
        assert_eq!(
            heap_capacity_bytes(&adapter),
            Adapter::bytes_for(12).unwrap()
        );

        // Outputs must be bit-for-bit identical on all probes.
        for (k, &(h, p, ids, base)) in probes.iter().enumerate() {
            let mut out = vec![0.0_f32; ids.len()];
            adapter.logits(h, p, ids, base, &mut out).unwrap();
            let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, before_outs[k], "grow altered output on probe {k}");
        }

        // Old lanes 0..4 and their optimizer moments must be untouched; new lanes 4..12 have V=0.
        for i in 0..CTX_DIM {
            assert_eq!(&adapter.u[i * 12..i * 12 + 4], &before_u[i * 4..i * 4 + 4]);
            assert_eq!(
                &adapter.u_m[i * 12..i * 12 + 4],
                &before_um[i * 4..i * 4 + 4]
            );
            assert_eq!(
                &adapter.u_v[i * 12..i * 12 + 4],
                &before_uv[i * 4..i * 4 + 4]
            );
            assert!(adapter.u[i * 12 + 4..i * 12 + 12].iter().any(|&x| x != 0.0));
        }
        for j in 0..CAND_DIM {
            assert_eq!(&adapter.v[j * 12..j * 12 + 4], &before_v[j * 4..j * 4 + 4]);
            assert_eq!(
                &adapter.v_m[j * 12..j * 12 + 4],
                &before_vm[j * 4..j * 4 + 4]
            );
            assert_eq!(
                &adapter.v_v[j * 12..j * 12 + 4],
                &before_vv[j * 4..j * 4 + 4]
            );
            assert!(adapter.v[j * 12 + 4..j * 12 + 12].iter().all(|&x| x == 0.0));
        }
        for (before, after) in [
            (&before_us, &adapter.u_steps),
            (&before_vs, &adapter.v_steps),
        ] {
            for (old, row) in before
                .as_chunks::<4>()
                .0
                .iter()
                .zip(after.as_chunks::<12>().0)
            {
                assert_eq!(&row[..4], old);
                assert_eq!(&row[4..], &[0; 8]);
            }
        }

        // Shrinking right back to 4 before training new lanes drops the 8 idle lanes cleanly.
        let mut shrunk_back = adapter.clone();
        shrunk_back.resize(4).unwrap();
        assert_eq!(shrunk_back.u, before_u);
        assert_eq!(shrunk_back.v, before_v);
        assert_eq!(shrunk_back.u_m, before_um);
        assert_eq!(shrunk_back.v_m, before_vm);
        for (k, &(h, p, ids, base)) in probes.iter().enumerate() {
            let mut out = vec![0.0_f32; ids.len()];
            shrunk_back.logits(h, p, ids, base, &mut out).unwrap();
            let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits, before_outs[k]);
        }

        // Continuing training activates the newly appended lanes 4..12.
        for _ in 0..10 {
            adapter
                .train(
                    &[30, 40, 50],
                    7,
                    &[200, 201, 202],
                    &[0.1, 0.1, 0.1],
                    202,
                    0.05,
                )
                .unwrap();
        }
        for r in 4..12 {
            let v_sq: f64 = (0..CAND_DIM)
                .map(|j| {
                    let val = adapter.v[j * 12 + r] as f64;
                    val * val
                })
                .sum();
            assert!(v_sq > 0.0, "newly appended lane {r} did not learn");
        }
    }

    #[test]
    fn shrink_keeps_useful_lanes_and_reclaims_memory() {
        let mut adapter = Adapter::new(8, 2025).unwrap();
        let hist = [11, 22, 33];
        let ids = [700, 701, 702, 703];
        let base = [1.0, 0.5, 0.0, -0.5];

        for _ in 0..25 {
            adapter.train(&hist, 2, &ids, &base, 702, 0.05).unwrap();
        }

        // Artificially weaken lanes 0, 2, 5, 7 to verify shrink selects exact top-4 useful lanes (1, 3, 4, 6).
        let weak = [0_usize, 2, 5, 7];
        let strong = [1_usize, 3, 4, 6];
        for &r in &weak {
            for j in 0..CAND_DIM {
                adapter.v[j * 8 + r] *= 0.01;
            }
        }
        let strong_v_col1: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 8 + 1]).collect();
        let strong_v_col6: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 8 + 6]).collect();
        let loss_before = eval_ce_loss_f64(&adapter, &hist, 2, &ids, &base, 2);

        // No-op resize preserves everything.
        let snap = adapter.encode(true);
        adapter.resize(8).unwrap();
        assert_eq!(adapter.encode(true), snap);

        // Shrink 8 -> 4.
        adapter.resize(4).unwrap();
        assert_eq!(adapter.rank(), 4);
        assert_eq!(
            heap_capacity_bytes(&adapter),
            Adapter::bytes_for(4).unwrap()
        );

        // Retained lane 0 corresponds to old lane 1; retained lane 3 corresponds to old lane 6.
        let kept_v_col0: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 4]).collect();
        let kept_v_col3: Vec<f32> = (0..CAND_DIM).map(|j| adapter.v[j * 4 + 3]).collect();
        assert_eq!(kept_v_col0, strong_v_col1);
        assert_eq!(kept_v_col3, strong_v_col6);
        let _ = strong;

        let loss_after = eval_ce_loss_f64(&adapter, &hist, 2, &ids, &base, 2);
        assert!(
            (loss_after - loss_before).abs() < 0.05,
            "shrinking weak lanes degraded loss unexpectedly: before={loss_before}, after={loss_after}"
        );
    }

    #[test]
    fn encode_decode_resumable_and_inference_only_export() {
        let mut orig = Adapter::new(10, 0xfeed_face).unwrap();
        let seq: &[Example<'_>] = &[
            (
                &[1, 2, 3],
                0,
                &[10, 11, 12, 13],
                &[1.2, 0.3, -0.4, -1.1],
                11,
            ),
            (&[4, 5], 4, &[20, 21, 22], &[0.5, 0.5, 0.5], 22),
            (
                &[6, 7, 8, 9],
                12,
                &[30, 31, 32, 33, 34],
                &[2.0, 1.0, 0.0, -1.0, -2.0],
                31,
            ),
        ];

        for i in 0..18 {
            let (h, p, ids, base, tgt) = seq[i % seq.len()];
            orig.train(h, p, ids, base, tgt, 0.04).unwrap().unwrap();
        }

        // Full checkpoint round-trip + bit-exact training replay.
        let full_bytes = orig.encode(true);
        let mut resumed = Adapter::decode(&full_bytes).unwrap();
        assert_eq!(resumed.rank(), orig.rank());
        assert_eq!(resumed.steps(), orig.steps());
        assert_eq!(resumed.encode(true), full_bytes);
        assert_eq!(
            heap_capacity_bytes(&resumed),
            Adapter::bytes_for(10).unwrap()
        );

        let mut replay_orig = orig.clone();
        for i in 0..18 {
            let (h, p, ids, base, tgt) = seq[(i + 1) % seq.len()];
            let l1 = replay_orig
                .train(h, p, ids, base, tgt, 0.04)
                .unwrap()
                .unwrap();
            let l2 = resumed.train(h, p, ids, base, tgt, 0.04).unwrap().unwrap();
            assert_eq!(l1.to_bits(), l2.to_bits());
        }
        assert_eq!(replay_orig.encode(true), resumed.encode(true));

        // Inference-only export keeps the same logits without optimizer storage.
        let inf_bytes = orig.encode(false);
        assert!(
            inf_bytes.len() * 2 < full_bytes.len(),
            "inference export ({}) should be >2x smaller than full ({})",
            inf_bytes.len(),
            full_bytes.len()
        );

        let mut inf_decoded = Adapter::decode(&inf_bytes).unwrap();
        assert_eq!(inf_decoded.rank(), orig.rank());
        assert_eq!(inf_decoded.steps(), 0);
        assert!(!inf_decoded.has_optimizer());
        assert_eq!(
            heap_capacity_bytes(&inf_decoded),
            (CTX_DIM + CAND_DIM) * 10 * size_of::<f32>()
        );
        assert_eq!(inf_decoded.encode(false), inf_bytes);
        let mut fresh = Adapter::decode(&inf_decoded.encode(true)).unwrap();
        assert!(fresh.has_optimizer());
        assert!(fresh.u_steps.iter().chain(&fresh.v_steps).all(|&n| n == 0));
        let mut shrunk = inf_decoded.clone();
        shrunk.resize(4).unwrap();
        assert_eq!(heap_capacity_bytes(&shrunk), Adapter::bytes_for(4).unwrap());
        assert_eq!(inf_decoded.cal_step, 0);

        for &(h, p, ids, base, _) in seq {
            let mut o1 = vec![0.0_f32; ids.len()];
            let mut o2 = vec![0.0_f32; ids.len()];
            orig.logits(h, p, ids, base, &mut o1).unwrap();
            inf_decoded.logits(h, p, ids, base, &mut o2).unwrap();
            assert_eq!(
                o1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                o2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        // Freshly decoded inference export can cleanly resume training and resize.
        let loss_resumed = inf_decoded
            .train(seq[0].0, seq[0].1, seq[0].2, seq[0].3, seq[0].4, 0.03)
            .unwrap()
            .unwrap();
        assert!(loss_resumed.is_finite());
        assert_eq!(
            heap_capacity_bytes(&inf_decoded),
            Adapter::bytes_for(10).unwrap()
        );
        fresh
            .train(seq[0].0, seq[0].1, seq[0].2, seq[0].3, seq[0].4, 0.03)
            .unwrap();
        assert_eq!(fresh.encode(true), inf_decoded.encode(true));
        assert_eq!(inf_decoded.steps(), 1);
        inf_decoded.resize(14).unwrap();
        assert_eq!(inf_decoded.rank(), 14);
    }

    #[test]
    fn bytes_for_accounts_exact_heap_across_ranks() {
        assert!(Adapter::bytes_for(0).is_err());
        assert!(Adapter::bytes_for(MAX_RANK + 1).is_err());
        assert!(Adapter::bytes_for(usize::MAX).is_err());

        let mut prev = 0;
        for rank in [1, 2, 4, 8, 16, 32, MAX_RANK] {
            let b = Adapter::bytes_for(rank).unwrap();
            assert!(b > prev);
            prev = b;
            let a = Adapter::new(rank, 1).unwrap();
            assert_eq!(heap_capacity_bytes(&a), b);
        }
        assert_eq!(adam_bias_correction(u64::from(u16::MAX)), (1., 1.));
        // Includes per-weight sparse clocks and both moment arrays.
        assert!(Adapter::bytes_for(MAX_RANK).unwrap() < 1024 * 1024);
    }

    #[test]
    fn bad_inputs_rejected_without_panic_or_mutation() {
        assert!(Adapter::new(0, 1).is_err());
        assert!(Adapter::new(MAX_RANK + 1, 1).is_err());
        assert!(Adapter::new(usize::MAX, 1).is_err());

        let mut adapter = Adapter::new(4, 1).unwrap();
        let snap = adapter.encode(true);

        assert!(adapter.resize(0).is_err());
        assert!(adapter.resize(MAX_RANK + 1).is_err());

        let mut out1 = [0.0_f32; 1];
        let mut out2 = [0.0_f32; 2];
        let mut out17 = [0.0_f32; 17];
        let ids17: [u32; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let base17 = [0.0_f32; 17];

        // Empty candidates, >16 candidates, mismatched lengths, duplicates, bad position, >8 history, non-finite base.
        assert!(adapter.logits(&[], 0, &[], &[], &mut []).is_err());
        assert!(adapter.logits(&[], 0, &ids17, &base17, &mut out17).is_err());
        assert!(adapter.logits(&[], 0, &[1, 2], &[0.0], &mut out2).is_err());
        assert!(adapter
            .logits(&[], 0, &[1, 2], &[0.0, 1.0], &mut out1)
            .is_err());
        assert!(adapter
            .logits(&[], 0, &[5, 5], &[0.0, 1.0], &mut out2)
            .is_err());
        assert!(adapter.logits(&[], 31, &[1], &[0.0], &mut out1).is_err());
        assert!(adapter
            .logits(&[], usize::MAX, &[1], &[0.0], &mut out1)
            .is_err());
        assert!(adapter
            .logits(&[1, 2, 3, 4, 5, 6, 7, 8, 9], 0, &[1], &[0.0], &mut out1)
            .is_err());
        assert!(adapter
            .logits(&[], 0, &[1, 2], &[f32::NAN, 0.0], &mut out2)
            .is_err());
        assert!(adapter
            .logits(&[], 0, &[1, 2], &[f32::INFINITY, 0.0], &mut out2)
            .is_err());
        assert!(adapter
            .logits(&[], 0, &[1, 2], &[f32::NEG_INFINITY, 0.0], &mut out2)
            .is_err());

        // Bad learning rates (even when target is absent, validation must fail first).
        for bad_lr in [0.0_f32, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(adapter
                .train(&[], 0, &[1, 2], &[0.0, 1.0], 999, bad_lr)
                .is_err());
            assert!(adapter
                .train(&[], 0, &[1, 2], &[0.0, 1.0], 1, bad_lr)
                .is_err());
        }

        // Extreme base span that overflows f32 cross-entropy loss must error cleanly without mutating.
        assert!(adapter
            .train(&[], 0, &[1, 2], &[3.0e38, -3.0e38], 2, 0.01)
            .is_err());

        assert_eq!(
            adapter.encode(true),
            snap,
            "failed calls must not mutate adapter"
        );
    }

    #[test]
    fn malicious_and_malformed_checkpoints_rejected() {
        let mut adapter = Adapter::new(4, 123).unwrap();
        adapter
            .train(&[1, 2], 1, &[10, 20, 30], &[1.0, 0.2, -0.5], 20, 0.05)
            .unwrap();
        let valid_full = adapter.encode(true);
        let valid_inf = adapter.encode(false);

        // Short / empty / truncated / trailing garbage.
        assert!(Adapter::decode(&[]).is_err());
        assert!(Adapter::decode(&valid_inf[..10]).is_err());
        assert!(Adapter::decode(&valid_inf[..valid_inf.len() - 1]).is_err());
        assert!(Adapter::decode(&valid_full[..valid_full.len() - 1]).is_err());
        let mut with_extra = valid_inf.clone();
        with_extra.push(0);
        assert!(Adapter::decode(&with_extra).is_err());

        // Header-only malicious huge rank / dimensions (must reject immediately without allocating).
        let mut malicious_hdr = valid_inf[..CHECKPOINT_HEADER_LEN].to_vec();
        malicious_hdr[8..10].copy_from_slice(&u16::MAX.to_le_bytes()); // rank = 65535
        assert!(Adapter::decode(&malicious_hdr).is_err());

        let mut malicious_zero_rank = valid_inf.clone();
        malicious_zero_rank[8..10].copy_from_slice(&0_u16.to_le_bytes());
        resign_checkpoint(&mut malicious_zero_rank);
        assert!(Adapter::decode(&malicious_zero_rank).is_err());

        let mut malicious_over_rank = valid_inf.clone();
        malicious_over_rank[8..10].copy_from_slice(&((MAX_RANK + 1) as u16).to_le_bytes());
        resign_checkpoint(&mut malicious_over_rank);
        assert!(Adapter::decode(&malicious_over_rank).is_err());

        let mut bad_magic = valid_inf.clone();
        bad_magic[0] = b'X';
        resign_checkpoint(&mut bad_magic);
        assert!(Adapter::decode(&bad_magic).is_err());

        let mut bad_ver = valid_inf.clone();
        bad_ver[4..6].copy_from_slice(&2_u16.to_le_bytes());
        resign_checkpoint(&mut bad_ver);
        assert!(Adapter::decode(&bad_ver).is_err());

        let mut bad_flags = valid_inf.clone();
        bad_flags[6] = 0x80;
        resign_checkpoint(&mut bad_flags);
        assert!(Adapter::decode(&bad_flags).is_err());

        let mut bad_reserved = valid_inf.clone();
        bad_reserved[7] = 1;
        resign_checkpoint(&mut bad_reserved);
        assert!(Adapter::decode(&bad_reserved).is_err());

        let mut bad_ctx = valid_inf.clone();
        bad_ctx[10..12].copy_from_slice(&u16::MAX.to_le_bytes());
        resign_checkpoint(&mut bad_ctx);
        assert!(Adapter::decode(&bad_ctx).is_err());

        let mut bad_cand = valid_inf.clone();
        bad_cand[12..14].copy_from_slice(&1234_u16.to_le_bytes());
        resign_checkpoint(&mut bad_cand);
        assert!(Adapter::decode(&bad_cand).is_err());

        let mut bad_cal = valid_inf.clone();
        bad_cal[14..16].copy_from_slice(&99_u16.to_le_bytes());
        resign_checkpoint(&mut bad_cal);
        assert!(Adapter::decode(&bad_cal).is_err());

        let mut bad_next_lane = valid_inf.clone();
        bad_next_lane[24..32].copy_from_slice(&2_u64.to_le_bytes()); // < rank 4
        resign_checkpoint(&mut bad_next_lane);
        assert!(Adapter::decode(&bad_next_lane).is_err());

        // Single bit-flip without re-signing fails CRC-64.
        let mut flipped = valid_full.clone();
        flipped[CHECKPOINT_HEADER_LEN + 17] ^= 0x01;
        assert!(Adapter::decode(&flipped).is_err());

        // Re-signed checkpoints containing NaN, +Inf, -Inf, or out-of-range weight in cal_w / U / V.
        for bad_val in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            MAX_WEIGHT_ABS + 1.0,
        ] {
            let mut tampered = valid_inf.clone();
            tampered[CHECKPOINT_HEADER_LEN..CHECKPOINT_HEADER_LEN + 4]
                .copy_from_slice(&bad_val.to_le_bytes());
            resign_checkpoint(&mut tampered);
            assert!(Adapter::decode(&tampered).is_err());
        }

        // Re-signed full checkpoint with negative Adam second moment `v < 0` must be rejected.
        let weights_bytes = (CAL_DIM + (CTX_DIM + CAND_DIM) * 4) * 4;
        let cal_v_offset = CHECKPOINT_HEADER_LEN + weights_bytes + 8 + CAL_DIM * 4;
        let mut neg_v = valid_full.clone();
        neg_v[cal_v_offset..cal_v_offset + 4].copy_from_slice(&(-1e-6_f32).to_le_bytes());
        resign_checkpoint(&mut neg_v);
        assert!(Adapter::decode(&neg_v).is_err());

        // Re-signed full checkpoint with step counter exceeding total steps must be rejected.
        let cal_step_offset = CHECKPOINT_HEADER_LEN + weights_bytes;
        let mut bad_step = valid_full.clone();
        bad_step[cal_step_offset..cal_step_offset + 8]
            .copy_from_slice(&(adapter.steps() + 1).to_le_bytes());
        resign_checkpoint(&mut bad_step);
        assert!(Adapter::decode(&bad_step).is_err());
    }

    #[test]
    fn no_raw_token_ids_stored_in_checkpoints() {
        let mut adapter = Adapter::new(8, 31415).unwrap();
        let sentinels: [u32; 4] = [0x1357_9bdf, 0xcafe_babe, 0xdead_beef, 0x2468_ace0];
        let base = [1.0, 0.5, 0.0, -0.5];

        for _ in 0..20 {
            adapter
                .train(&sentinels, 3, &sentinels, &base, sentinels[2], 0.05)
                .unwrap();
        }

        for optimizer in [false, true] {
            let bytes = adapter.encode(optimizer);
            for &tok in &sentinels {
                let le = tok.to_le_bytes();
                let be = tok.to_be_bytes();
                assert!(
                    !bytes.windows(4).any(|w| w == le || w == be),
                    "raw sentinel token 0x{tok:08x} found in encoded checkpoint (optimizer={optimizer})"
                );
            }
        }
    }

    #[test]
    fn single_candidate_and_stress_stability() {
        let mut adapter = Adapter::new(16, 8080).unwrap();

        // Single candidate edge case.
        let mut out1 = [0.0_f32; 1];
        adapter.logits(&[42], 0, &[77], &[1.5], &mut out1).unwrap();
        assert_eq!(out1[0].to_bits(), 1.5_f32.to_bits());
        assert_eq!(
            adapter.train(&[42], 0, &[77], &[1.5], 77, 0.05).unwrap(),
            Some(0.0)
        );
        assert_eq!(adapter.steps(), 1);
        assert_eq!(
            adapter.train(&[42], 0, &[77], &[1.5], 88, 0.05).unwrap(),
            None
        );
        assert_eq!(adapter.steps(), 1);

        // Aggressive 300-step stress test across varying sizes, positions, histories, and high lr.
        let mut state = 0x1234_5678_u64;
        for step in 0..300_u64 {
            state = mix64(state ^ step);
            let n = ((state as usize) % MAX_CANDIDATES) + 1;
            let h_len = ((state >> 8) as usize) % (MAX_HISTORY + 1);
            let pos = ((state >> 16) as usize) % (MAX_POSITION + 1);

            let mut hist = Vec::with_capacity(h_len);
            for k in 0..h_len {
                hist.push((mix64(state ^ (k as u64)) & 0x3ffff) as u32);
            }
            let mut ids = Vec::with_capacity(n);
            let mut base = Vec::with_capacity(n);
            for k in 0..n {
                let tok = ((mix64(state.wrapping_add(k as u64 * 17)) & 0x3ffff) as u32)
                    .wrapping_add((k as u32) << 18);
                ids.push(tok);
                let b = (((mix64(state ^ (k as u64 * 31)) & 0xffff) as f32) / 65535.0 - 0.5) * 10.0;
                base.push(b);
            }
            let target = ids[((state >> 24) as usize) % n];
            let loss = adapter
                .train(&hist, pos, &ids, &base, target, 0.5)
                .unwrap()
                .unwrap();
            assert!(loss.is_finite() && loss >= 0.0);

            let mut out = vec![0.0_f32; n];
            adapter.logits(&hist, pos, &ids, &base, &mut out).unwrap();
            for i in 0..n {
                assert!(out[i].is_finite());
                assert!(
                    (out[i] - base[i]).abs() <= MAX_RESIDUAL + 1e-4,
                    "residual exceeded safety bound: {}",
                    out[i] - base[i]
                );
            }
        }

        // All internal weights and moments must stay finite and bounded.
        assert!(adapter
            .u
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        assert!(adapter
            .v
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        assert!(adapter
            .cal_w
            .iter()
            .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        assert!(adapter.u_v.iter().all(|&x| x.is_finite() && x >= 0.0));
        assert!(adapter.v_v.iter().all(|&x| x.is_finite() && x >= 0.0));
        assert!(adapter.cal_v.iter().all(|&x| x.is_finite() && x >= 0.0));
    }

    #[test]
    fn shift_invariant_extreme_base_and_extreme_lr_stability() {
        // Huge identical base logits must not suffer catastrophic cancellation in log-softmax.
        let mut adapter = Adapter::new(4, 909).unwrap();
        let loss = adapter
            .train(&[1, 2], 0, &[10, 20], &[1.0e38, 1.0e38], 10, 0.01)
            .unwrap()
            .unwrap();
        assert!(
            (loss as f64 - std::f64::consts::LN_2).abs() < 1e-5,
            "expected ln(2) loss at huge equal base logits, got {loss}"
        );
        // Step 1 had V=0 so U rows must not have burned u_steps yet.
        assert!(adapter.u_steps.iter().all(|&s| s == 0));

        // Step 2 activates U rows and gives them exact step-1 count.
        let loss2 = adapter
            .train(&[1, 2], 0, &[10, 20], &[1.0, 1.0], 10, 0.01)
            .unwrap()
            .unwrap();
        assert!(loss2.is_finite());
        assert!(adapter.u_steps.contains(&1));
        assert!(adapter.u_steps.iter().all(|&s| s <= 1));

        // Extreme positive learning rates stay finite and bounded.
        for lr in [1.0e-12_f32, 1.0e20_f32] {
            let l = adapter
                .train(&[1, 2], 1, &[10, 20, 30], &[1.0, 0.0, -1.0], 20, lr)
                .unwrap()
                .unwrap();
            assert!(l.is_finite());
            assert!(adapter
                .u
                .iter()
                .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
            assert!(adapter
                .v
                .iter()
                .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
            assert!(adapter
                .cal_w
                .iter()
                .all(|&x| x.is_finite() && x.abs() <= MAX_WEIGHT_ABS));
        }
    }

    #[test]
    fn rare_features_in_new_lanes_start_on_their_first_actual_update() {
        let mut a = Adapter::new(1, 42).unwrap();
        let train = |a: &mut Adapter, x: u32| {
            a.train(&[x], 0, &[x + 1, x + 2], &[0.0, 0.1], x + 1, 0.0001)
                .unwrap()
                .unwrap();
        };
        for _ in 0..16 {
            train(&mut a, 77);
        }
        a.resize(2).unwrap();
        for _ in 0..32 {
            train(&mut a, 91);
        }
        let untouched: Vec<_> = a
            .v_steps
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r[0] >= 16 && r[1] == 0).then_some(i))
            .collect();
        assert!(!untouched.is_empty());
        train(&mut a, 77);
        for i in untouched {
            let k = i * 2 + 1;
            assert_eq!(a.v_steps[k], 1);
            assert!((a.v[k].abs() - 0.0001).abs() < 1e-6);
        }
    }

    #[test]
    fn grow_shrink_grow_cycles_and_seed_determinism() {
        let a1 = Adapter::new(6, 777).unwrap();
        let a2 = Adapter::new(6, 777).unwrap();
        let a3 = Adapter::new(6, 778).unwrap();
        assert_eq!(a1.encode(true), a2.encode(true));
        assert_ne!(a1.u, a3.u);

        // Shrink on freshly initialized adapter (tie-breaking) keeps lower indices deterministically.
        let mut a = a1.clone();
        let orig_u_col0: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6]).collect();
        let orig_u_col1: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6 + 1]).collect();
        a.resize(2).unwrap();
        let kept_u_col0: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 2]).collect();
        let kept_u_col1: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 2 + 1]).collect();
        assert_eq!(kept_u_col0, orig_u_col0);
        assert_eq!(kept_u_col1, orig_u_col1);

        // Growing back after shrinking uses fresh lane IDs distinct from original lanes 2..6.
        a.resize(6).unwrap();
        assert_eq!(a.next_lane_id, 10);
        let new_u_col2: Vec<f32> = (0..CTX_DIM).map(|i| a.u[i * 6 + 2]).collect();
        let old_u_col2: Vec<f32> = (0..CTX_DIM).map(|i| a1.u[i * 6 + 2]).collect();
        assert_ne!(new_u_col2, old_u_col2);
    }
}

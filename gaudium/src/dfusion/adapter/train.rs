//! One training step of the adapter: its loss, its gradients and the optimizer.

use super::features::{
    adam_bias_correction, adamw_update, extract_cal_features, extract_candidate_features,
    extract_context_features, init_u_entry, squash_residual, validate_inputs, validate_rank,
    BaseSummary, SparseVec,
};
use super::{
    Adapter, CAL_DIM, CAND_DIM, CAND_MASK_WORDS, CTX_DIM, MAX_CANDIDATES, MAX_CAND_ACTIVE,
    MAX_CTX_ACTIVE, MAX_GRAD_NORM, MAX_RANK, MAX_RESIDUAL, WEIGHT_DECAY,
};

impl Adapter {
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

    pub(super) fn compute_gradients(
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

pub(super) struct StepGradients {
    pub(super) loss: f32,
    pub(super) raw_norm: f64,
    pub(super) ctx_x: SparseVec<MAX_CTX_ACTIVE>,
    pub(super) a: [f32; MAX_RANK],
    pub(super) cal_grad: [f64; CAL_DIM],
    pub(super) d_a: [f64; MAX_RANK],
    pub(super) q_acc: [f64; CAND_DIM],
    pub(super) q_mask: [u64; CAND_MASK_WORDS],
}

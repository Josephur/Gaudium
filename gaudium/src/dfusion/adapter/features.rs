//! The features the adapter scores: of the context, of a candidate token, and the base scores.

use super::{
    ADAM_BETA1, ADAM_BETA2, ADAM_EPS, CAL_DIM, CAND_DENSE, CAND_HASH_MASK, CTX_DENSE,
    CTX_HASH_MASK, INIT_U_SCALE, MAX_CANDIDATES, MAX_CAND_ACTIVE, MAX_CTX_ACTIVE, MAX_HISTORY,
    MAX_POSITION, MAX_RANK, MAX_RESIDUAL, MAX_WEIGHT_ABS, SALT_CAND_PAIR, SALT_CAND_TOK_A,
    SALT_CAND_TOK_B, SALT_CAND_TOK_C, SALT_CAND_TOK_POS, SALT_CTX_BAG, SALT_CTX_BIGRAM_A,
    SALT_CTX_BIGRAM_B, SALT_CTX_LAG1_A, SALT_CTX_LAG1_B, SALT_CTX_LAG1_POS, SALT_CTX_LAG2_A,
    SALT_CTX_LAG2_B, SALT_CTX_LAG3, SALT_CTX_LAG4, SALT_CTX_SKIP_BIGRAM, SALT_CTX_TRIGRAM,
};

#[derive(Clone, Copy)]
pub(super) struct SparseVec<const N: usize> {
    pub(super) idx: [u16; N],
    pub(super) val: [f32; N],
    pub(super) len: usize,
}

impl<const N: usize> SparseVec<N> {
    #[inline]
    pub(super) const fn new() -> Self {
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

pub(super) struct BaseSummary {
    len: usize,
    pub(super) order: [usize; MAX_CANDIDATES],
    rank_of: [usize; MAX_CANDIDATES],
    shifted: [f64; MAX_CANDIDATES],   // base[c] - base_max (<= 0.0)
    centered: [f64; MAX_CANDIDATES],  // base[c] - base_mean (shift-invariant)
    log_probs: [f64; MAX_CANDIDATES], // log softmax(base)[c] (<= 0.0)
    probs: [f32; MAX_CANDIDATES],
    entropy_norm: f32,
    margin01: f32,
}

impl BaseSummary {
    pub(super) fn compute(ids: &[u32], base: &[f32]) -> Self {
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
pub(super) fn validate_rank(rank: usize) -> Result<(), String> {
    // TODO(rusty-bends-overhaul): prove rank in 1..=MAX_RANK enforces bounded allocations and gradient-live factors
    if rank == 0 || rank > MAX_RANK {
        return Err(format!("rank must be in 1..={MAX_RANK}, got {rank}"));
    }
    Ok(())
}

pub(super) fn validate_inputs(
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

pub(super) fn extract_context_features(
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

pub(super) fn extract_candidate_features(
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

pub(super) fn extract_cal_features(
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
pub(super) fn squash_residual(raw: f32) -> f32 {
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
pub(super) fn adam_bias_correction(step: u64) -> (f64, f64) {
    let bc1 = (1.0_f64 - pow_u64(ADAM_BETA1, step)).max(1e-12);
    let bc2 = (1.0_f64 - pow_u64(ADAM_BETA2, step)).max(1e-12);
    (1.0_f64 / bc1, 1.0_f64 / bc2)
}

#[inline]
pub(super) fn adamw_update(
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
pub(super) const fn mix64(mut x: u64) -> u64 {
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
pub(super) fn init_u_entry(seed: u64, lane_id: u64, feat_idx: usize) -> f32 {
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

//! The selection on the host, to compare with.


/// Exact monotonic 32-bit unsigned sort key matching `dsa_idx_score_gaudi2.c`.
#[inline]
pub fn encode_ukey(score: f32, valid: bool) -> u32 {
    if !valid {
        return 0;
    }
    if score.is_nan() {
        return 1;
    }
    let sc = score + 0.0f32; // canonicalize -0.0 -> +0.0
    let bits = sc.to_bits();
    let skey = if (bits & 0x8000_0000) != 0 {
        bits ^ 0x7FFF_FFFF
    } else {
        bits
    };
    skey ^ 0x8000_0000
}

/// Exact upward power-of-two UE8M0 scale for Gaudi 2 `fp8_143` (max finite `240.0`).
#[inline]
pub fn ue8m0_240(vals: &[f32]) -> (f32, f32) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if !(amax > 1e-30) {
        return (1.0, 0.0);
    }
    let u = amax.to_bits();
    let e = (((u + 0x0F_FFFF) >> 23) as i32 - 7).clamp(1, 254) as u32;
    (f32::from_bits(e << 23), f32::from_bits((254 - e) << 23))
}

/// Exact single-stage top-`k` on `ukeys[0..n_valid]` (higher `ukey` wins, lower position wins ties,
/// returned in ascending original position order, padded with `-1`).
pub fn topk_single_stage(ukeys: &[u32], n_valid: usize, k: usize) -> Vec<i32> {
    let nv = n_valid.min(ukeys.len());
    let mut out = vec![-1i32; k];
    if nv <= k {
        for (i, dst) in out.iter_mut().enumerate().take(nv) {
            *dst = i as i32;
        }
        return out;
    }
    let mut idx: Vec<usize> = (0..nv).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| ukeys[b].cmp(&ukeys[a]).then_with(|| a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    for (i, &pos) in idx.iter().enumerate() {
        out[i] = pos as i32;
    }
    out
}

/// Exact two-stage top-`k` mirroring `dsa_idx_select` + `dsa_idx_pack1/2` over arbitrary chunks
/// up to `1,048,576` positions.
pub fn topk_two_stage(ukeys: &[u32], n_valid: usize, k: usize, chunk_len: usize) -> Vec<i32> {
    let nv = n_valid.min(ukeys.len());
    if nv <= k {
        let mut out = vec![-1i32; k];
        for (i, dst) in out.iter_mut().enumerate().take(nv) {
            *dst = i as i32;
        }
        return out;
    }
    let n_chunks = ukeys.len().div_ceil(chunk_len);
    let mut cand_ukey = Vec::with_capacity(n_chunks * k);
    let mut cand_pos = Vec::with_capacity(n_chunks * k);
    for ch in 0..n_chunks {
        let base = ch * chunk_len;
        let end = (base + chunk_len).min(ukeys.len());
        let ch_valid = nv.saturating_sub(base).min(end - base);
        let picked = topk_single_stage(&ukeys[base..end], ch_valid, k);
        for p in picked {
            if p < 0 {
                cand_ukey.push(0);
                cand_pos.push(-1);
            } else {
                cand_ukey.push(ukeys[base + p as usize]);
                cand_pos.push((base + p as usize) as i32);
            }
        }
    }
    let picked2 = topk_single_stage(&cand_ukey, cand_ukey.len(), k);
    picked2
        .into_iter()
        .map(|ci| if ci < 0 { -1 } else { cand_pos[ci as usize] })
        .collect()
}

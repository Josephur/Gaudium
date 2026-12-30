//! The sampler over every entry of a row, block by block as its kernels run: what the pass over the
//! entries near the largest one has to give, bit for bit.
use super::*;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};

fn tree(a: &[f32; 64]) -> f32 {
    let mut v: [f32; 16] = std::array::from_fn(|i| (a[i] + a[16 + i]) + (a[32 + i] + a[48 + i]));
    for d in [8, 4, 2, 1] {
        v = std::array::from_fn(|i| v[i] + v[i ^ d]);
    }
    v[0]
}

fn block(row: &[u16], tv: &[f32; NTH], phase_b: bool, m: f32, inv_t: f32) -> [f32; NTH] {
    let mut acc = [[0.0f32; 64]; NTH];
    let whole = row.len() / 128 * 128;
    for (i, &bits) in row.iter().enumerate() {
        let l = bf16_to_f32(bits);
        let lane = if i < whole { i % 128 / 2 } else { (i - whole) % 64 };
        let x = (l - m) * inv_t;
        let w = if phase_b { mexp(if x < -30.0 { -30.0 } else { x }) } else { 1.0 };
        for (acc, &t) in acc.iter_mut().zip(tv) {
            acc[lane] += if l >= t { w } else { 0.0 };
        }
    }
    acc.map(|a| tree(&a))
}

#[test]
fn paired_thresholds_keep_each_lanes_sum_in_order() {
    let row: Vec<_> = (0..BLK + 127)
        .map(|i| f32_to_bf16_rne(((i * 37) % 101) as f32 * 0.125 - 8.0))
        .collect();
    let near = Near {
        ids: (0..row.len() as u32).collect(),
        logits: row.iter().copied().map(bf16_to_f32).collect(),
    };
    let tv = std::array::from_fn(|j| j as f32 * 0.75 - 8.0);
    let got = totals(row.len(), &near, 4.5, 1.25, &tv, true);
    let first = block(&row[..BLK], &tv, true, 4.5, 1.25);
    let tail = block(&row[BLK..], &tv, true, 4.5, 1.25);
    assert_eq!(got.map(f32::to_bits), std::array::from_fn(|j| (first[j] + tail[j]).to_bits()));
}

/// The search state and the threshold key of a row.
fn support(row: &[u16], dev: &DevSampleParams, role: i32, searched: bool) -> (SearchState, i32, bool) {
    let on = |f| dev.i[3] & f != 0;
    let noise = !on(F_GREEDY) && (role == 0 || on(F_COUPLED));
    let cut = !on(F_GREEDY) && (role == 0 || on(F_COUPLED) && on(F_DTRUNC));
    // `f32::max` leaves the sign of a zero open, so the first of the largest entries is taken
    let m = row.iter().map(|&b| bf16_to_f32(b)).fold(NEG, |m, l| if l > m { l } else { m });
    let mut st = SearchState { max_logit: m, ..SearchState::default() };
    for round in 0..if searched { 2 * NIT } else { 0 } {
        st = search_step(round, st, dev, cut, |tv, phase_b| {
            row.chunks(BLK).fold([0.0; NTH], |tot, c| {
                let part = block(c, tv, phase_b, m, dev.f[0]);
                std::array::from_fn(|j| tot[j] + part[j])
            })
        });
    }
    let mut tau = match (noise, cut && searched) {
        (false, _) => key_of(m),
        (_, true) => st.lo,
        _ => key_ceil(m - dev.f[1]),
    };
    if noise && cut && on(F_MINP) {
        tau = tau.max(key_ceil(m + dev.f[3]));
    }
    (st, tau, noise)
}

fn sample(row: &[u16], dev: &DevSampleParams, role: i32, pos: u32, searched: bool) -> SampleResult {
    let (st, tau, noise) = support(row, dev, role, searched);
    let (thr, rk) = (val_of_key(tau), row_key(dev.i[1] as u32, dev.i[2] as u32, pos));
    let mut r = SampleResult { token: 0, tau_key: tau, thr, state: st, z_best: NEG, second: None, z_second: NEG };
    for (v, l) in row.iter().map(|&b| bf16_to_f32(b)).enumerate().filter(|e| e.1 >= thr) {
        let x = (l - st.max_logit) * dev.f[0];
        let z = if noise { x + gumbel(rk, v as u32) } else { x };
        if z > r.z_best {
            if r.z_best > NEG {
                (r.z_second, r.second) = (r.z_best, Some(r.token));
            }
            (r.z_best, r.token) = (z, v);
        } else if z > r.z_second {
            (r.z_second, r.second) = (z, Some(v));
        }
    }
    r
}

/// Rows of every kind: near a normal spread, with leaders, ties, zeros of both signs, bans and
/// entries that are no number.
pub(crate) fn rows() -> Vec<Vec<u16>> {
    let mut h = 11u32;
    let mut rows = Vec::new();
    for n in [1usize, 5, 130, 1000, 1024, 2500, 9000] {
        for kind in 0..12 {
            rows.push((0..n).map(|i| {
                h = fmix32(h ^ i as u32);
                let (u, pick) = ((h >> 8) as f32 / (1u32 << 24) as f32, h % 89);
                let wide = -9.0 + 14.0 * u * u;
                match (kind, pick) {
                    (1, 0) => f32_to_bf16_rne(wide + 9.0),
                    (2, _) => 0x40A0,
                    (3, 0..=60) => 0xFF80,
                    (4, 0..=30) => 0x8000,
                    (4, 31..=60) => 0,
                    (4, _) => 0x8001 + pick as u16,
                    (5, 0..=2) => [0x7FC0, 0xFFC0, 0xFF81][pick as usize],
                    (6, _) => 0xFF80,
                    (7, _) => f32_to_bf16_rne(wide * 1e30),
                    (8, _) => f32_to_bf16_rne(wide * 0.01),
                    (9, _) => f32_to_bf16_rne((u * 4.0).floor()),
                    (10, 0..=1) => [0, 0x8000][pick as usize],
                    (10, _) => f32_to_bf16_rne(-u),
                    (11, 0) => 0x7F80,
                    _ => f32_to_bf16_rne(wide),
                }
            }).collect());
        }
    }
    rows
}

/// Rows longer than the entries looked at together, with NaNs of both signs, infinities, both zeros and ties.
fn long_rows() -> Vec<Vec<u16>> {
    let mut h = 5u32;
    let odd = [0x7FC0u16, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF, 0xFF80, 0, 0x8000, 1, 0x8001, 0x7F80];
    [(16_384, 11), (16_385, 7), (40_000, 12)].map(|(n, odds)| {
        (0..n).map(|i| {
            h = fmix32(h ^ i);
            if h % 50 == 0 { odd[(h >> 8) as usize % odds] } else { f32_to_bf16_rne(((h >> 12) % 700) as f32 * 0.02 - 6.0) }
        }).collect()
    }).into()
}

/// Settings from greedy to an almost flat draw.
pub(crate) fn settings() -> Vec<SampleParams> {
    let mut all = vec![SampleParams::default()];
    for temperature in [0.05, 0.7, 1.0, 4.0] {
        for (top_k, top_p, min_p) in [(0, 1.0, 0.0), (0, 0.95, 0.0), (0, 0.4, 0.1), (1, 1.0, 0.0), (20, 1.0, 0.0), (300, 0.9, 0.02), (40, 0.99, 0.0)] {
            all.push(SampleParams { temperature, top_k, top_p, min_p, seed: 77 + top_k, ..SampleParams::default() });
        }
    }
    all
}

#[test]
fn the_entries_near_the_largest_give_the_whole_rows_draw() {
    let bits = |r: &SampleResult| {
        let of = |f: f32| if f.is_nan() { u32::MAX } else { f.to_bits() };
        let st = &r.state;
        ([r.token, r.second.unwrap_or(usize::MAX)], [r.tau_key, st.lo, st.hi, i32::from(st.done)], [r.thr, r.z_best, r.z_second, st.target, st.max_logit].map(of))
    };
    let mut drawn = 0;
    // (a long row before the short ones: each draw takes the memory of the last)
    let long = long_rows();
    for (i, row) in long.iter().chain(&rows()).enumerate() {
        for p in settings().into_iter().step_by(if i < long.len() { 3 } else { 1 }) {
            for (role, coupled, draft_trunc, searched) in [(0, true, true, true), (0, false, false, false), (1, true, false, true), (1, false, true, true), (1, true, true, true)] {
                let dev = SampleParams { coupled, draft_trunc, ..p }.to_dev(row.len() as u64);
                let (got, want) = (sample_row(row, &dev, role, i as u32, searched), sample(row, &dev, role, i as u32, searched));
                assert_eq!(bits(&got), bits(&want), "row {i} of {}, role {role}, searched {searched}, {p:?}", row.len());
                drawn += usize::from(got.second.is_some());
            }
        }
    }
    assert!(drawn > 2000, "{drawn} draws had a choice");
}

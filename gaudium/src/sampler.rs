//! Bit-exact CPU reference of the Gaudium on-card Gumbel-max sampler.
//!
//! Uses identical IEEE-754 single-precision arithmetic order, identical murmur3 position-keyed
//! Gumbel noise, identical `mlog`/`mexp` polynomials, identical 16-ary 4-round BF16 order-key
//! threshold search, and identical 64-lane reduction tree as the Gaudi 2 TPC sampler kernels.

use crate::core::budget::bounded_top_k;
use crate::logit_row::{Near, Row};
use crate::wide::wide;

pub const BLK: usize = 1024; // vocab block (8 bf16 vectors of 128 lanes)
pub const NTH: usize = 16; // test thresholds per search round
// Two independent thresholds per pass, one from each half of the search.
const HALF: usize = NTH / 2;
const _: () = assert!(NTH == 2 * HALF);
pub const NIT: usize = 4; // rounds per phase (16-ary over 16-bit bf16 keys)
pub const DELTA: f32 = 20.5;
pub const NEG: f32 = -1e30;
pub const PINF: f32 = 3.0e38;

// Device sampler flag bits (`spi[3]`)
pub const F_TOPP: i32 = 1;
pub const F_MINP: i32 = 2;
pub const F_COUPLED: i32 = 4;
pub const F_DTRUNC: i32 = 8;
pub const F_GREEDY: i32 = 16;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: u64,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub coupled: bool,
    pub draft_trunc: bool,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            coupled: true,
            draft_trunc: true,
        }
    }
}

impl SampleParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature.is_nan() || self.temperature <= 0.0
    }

    pub fn to_dev(&self, vocab: u64) -> DevSampleParams {
        let mut d = DevSampleParams::default();
        if self.is_greedy() {
            d.f[0] = 1.0;
            d.f[1] = DELTA;
            d.f[2] = 1.0;
            d.f[3] = 0.0;
            d.i[1] = (self.seed & 0xFFFF_FFFF) as u32 as i32;
            d.i[2] = (self.seed >> 32) as u32 as i32;
            d.i[3] = F_GREEDY;
            return d;
        }
        let inv_t = 1.0f32 / self.temperature;
        d.f[0] = inv_t;
        d.f[1] = DELTA / inv_t;
        d.f[2] = self.top_p;
        d.f[3] = if self.min_p > 0.0 {
            ((self.min_p as f64).ln() as f32) / inv_t
        } else {
            0.0
        };
        let clamped_k = if self.top_k > 0 {
            bounded_top_k(self.top_k, vocab)
        } else {
            0
        };
        d.i[0] = clamped_k.min(i32::MAX as u64) as i32;
        d.i[1] = (self.seed & 0xFFFF_FFFF) as u32 as i32;
        d.i[2] = (self.seed >> 32) as u32 as i32;
        let mut flags = 0i32;
        if self.top_p > 0.0 && self.top_p < 1.0 {
            flags |= F_TOPP;
        }
        if self.min_p > 0.0 {
            flags |= F_MINP;
        }
        if self.coupled {
            flags |= F_COUPLED;
        }
        if self.draft_trunc {
            flags |= F_DTRUNC;
        }
        d.i[3] = flags;
        d
    }
}

/// Device parameter tensors: `spf f32 {8}`, `spi i32 {8}`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DevSampleParams {
    pub f: [f32; 8],
    pub i: [i32; 8],
}

pub use gaudium_base::digest::fmix32;

#[inline]
pub fn row_key(seed_lo: u32, seed_hi: u32, seq_pos: u32) -> u32 {
    let base = fmix32(seed_lo ^ fmix32(seed_hi ^ 0x5BD1_E995));
    fmix32(base.wrapping_add(seq_pos.wrapping_mul(0x9E37_79B9)))
}

#[inline]
pub fn elem_hash(rk: u32, v: u32) -> u32 {
    fmix32(rk ^ v.wrapping_mul(0x27D4_EB2F))
}

#[inline]
pub fn u01(h: u32) -> f32 {
    let u = ((h >> 9) as f32) + 0.5f32;
    u * 1.192_092_9e-7f32 // 2^-23
}

// ---- Polynomial log / exp matching the Gaudi 2 TPC sampler kernels bit-for-bit ----
const LC: [f32; 9] = [
    1.0,
    -0.499_999_88,
    0.333_341_84,
    -0.250_021_55,
    0.199_569_78,
    -0.165_606_96,
    0.149_490_95,
    -0.143_773_3,
    0.087_439_455,
];
const EC: [f32; 6] = [
    1.0,
    0.5,
    0.166_665_05,
    0.041_666_35,
    0.008_369_151,
    0.001_394_111_1,
];
const LN2F: f32 = std::f32::consts::LN_2;
const LOG2EF: f32 = std::f32::consts::LOG2_E;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;
const RND: f32 = 12_582_912.0;

#[inline]
pub fn mlog(y: f32) -> f32 {
    let b = y.to_bits() as i32;
    let mut e = (b >> 23) - 127;
    let mut mb = (b & 0x007F_FFFF) | 0x3F80_0000;
    if mb > 0x3FB5_04F3 {
        mb -= 0x0080_0000;
        e += 1;
    }
    let t = f32::from_bits(mb as u32) - 1.0f32;
    let mut q = LC[8];
    for &c in LC[..8].iter().rev() {
        q *= t;
        q += c;
    }
    let p = q * t;
    let r = (e as f32) * LN2F;
    r + p
}

#[inline]
pub fn mexp(x: f32) -> f32 {
    let y = x * LOG2EF;
    let n = (y + RND) - RND;
    let mut r = x - (n * LN2_HI);
    r -= n * LN2_LO;
    let mut q = EC[5];
    for &c in EC[..5].iter().rev() {
        q *= r;
        q += c;
    }
    let p = (q * r) + 1.0f32;
    let ni = n as i32;
    let sc = f32::from_bits(((ni + 127) as u32) << 23);
    p * sc
}

#[inline]
pub fn gumbel(rk: u32, v: u32) -> f32 {
    let u = u01(elem_hash(rk, v));
    let e = -mlog(u);
    -mlog(e)
}

// ---- BF16 16-bit order-preserving keys ----
#[inline]
pub fn key_of_bits(b: u32) -> i32 {
    if (b & 0x8000) != 0 {
        ((!b) & 0xFFFF) as i32
    } else {
        (b | 0x8000) as i32
    }
}

#[inline]
pub fn bits_of_key(k: i32) -> u32 {
    let ku = k as u32;
    if (ku & 0x8000) != 0 {
        ku & 0x7FFF
    } else {
        (!ku) & 0xFFFF
    }
}

#[inline]
pub fn val_of_key(k: i32) -> f32 {
    f32::from_bits(bits_of_key(k) << 16)
}

#[inline]
pub fn key_of(f: f32) -> i32 {
    key_of_bits(f.to_bits() >> 16)
}

#[inline]
pub fn key_ceil(f: f32) -> i32 {
    let mut k = key_of(f);
    if val_of_key(k) < f {
        k += 1;
    }
    k
}

/// 64-lane butterfly reduction tree matching TPC `REDUCE64`, for one sum per threshold.
#[inline(always)]
fn reduce64(a: &[[f32; NTH]; 64]) -> [f32; NTH] {
    let add = |a: &[f32; NTH], b: &[f32; NTH]| -> [f32; NTH] { std::array::from_fn(|j| a[j] + b[j]) };
    let mut v: [[f32; NTH]; 16] = std::array::from_fn(|i| add(&add(&a[i], &a[16 + i]), &add(&a[32 + i], &a[48 + i])));
    for d in [8, 4, 2, 1] {
        v = std::array::from_fn(|i| add(&v[i], &v[i ^ d]));
    }
    v[0]
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchState {
    pub lo: i32,
    pub hi: i32,
    pub done: bool,
    pub target: f32,
    pub max_logit: f32,
}

impl Default for SearchState {
    fn default() -> Self {
        Self {
            lo: 0,
            hi: 0,
            done: true,
            target: 0.0,
            max_logit: 0.0,
        }
    }
}

/// Test thresholds of one search round over the key bracket `[lo, hi]`, exactly as the kernels
/// derive them: a bracket of at most 16 keys is tested key by key (unused lanes test `PINF`),
/// a wider one at stride `ceil(n / 16)` (clamped to the last key).
pub fn round_thresholds(lo: i32, hi: i32) -> ([i32; NTH], [f32; NTH]) {
    let n = hi - lo + 1;
    let mut tk = [0i32; NTH];
    let mut tv = [PINF; NTH];
    let s = (n + NTH as i32 - 1) / NTH as i32;
    for j in 0..NTH {
        if n <= NTH as i32 {
            tk[j] = lo + (j as i32);
            tv[j] = if (j as i32) < n {
                val_of_key(tk[j])
            } else {
                PINF
            };
        } else {
            let k = (lo + (j as i32) * s).min(65535);
            tk[j] = k;
            tv[j] = val_of_key(k);
        }
    }
    (tk, tv)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleResult {
    pub token: usize,
    pub tau_key: i32,
    pub thr: f32,
    pub state: SearchState,
    pub z_best: f32,
    pub second: Option<usize>,
    pub z_second: f32,
}

wide! {
    /// How many of the entries each threshold lets through.
    counts(logits: &[f32], tv: &[f32; NTH]) -> [f32; NTH] {
        // Each threshold gets a contiguous reduction the host compilers can vectorize.
        // TODO(rusty-bends-overhaul): each count visits every logit once, including ties.
        let mut n = [0i32; NTH];
        for i in 0..HALF {
            let (a, b) = (tv[i], tv[i + HALF]);
            let (mut left, mut right) = (0, 0);
            for &l in logits {
                left += i32::from(l >= a);
                right += i32::from(l >= b);
            }
            n[i] = left;
            n[i + HALF] = right;
        }
        n.map(|n| n as f32)
    }
}

wide! {
    /// The weight `exp((l - m) / T)` of each entry, never below that of `-30`.
    weights(logits: &[f32], m: f32, inv_t: f32, out: &mut [f32]) {
        for (w, &l) in out.iter_mut().zip(logits) {
            let x = (l - m) * inv_t;
            *w = mexp(if x < -30.0 { -30.0 } else { x });
        }
    }
}

/// [`weights`] into `out`, whatever it held.
fn weights_into(logits: &[f32], m: f32, inv_t: f32, out: &mut Vec<f32>) {
    out.resize(logits.len(), 0.0);
    weights(logits, m, inv_t, out);
}

/// The memory one draw needs, kept for the next one: a row has some 250,000 entries.
#[derive(Default)]
struct Scratch {
    tops: Vec<i16>,
    near: Near,
    weights: Vec<f32>,
    scores: Vec<f32>,
}

/// `f` with this thread's [`Scratch`]. One that is in use is not there for a call inside `f`, which
/// gets an empty one.
fn with_scratch<T>(f: impl FnOnce(&mut Scratch) -> T) -> T {
    thread_local!(static SCRATCH: std::cell::Cell<Scratch> = const { std::cell::Cell::new(Scratch { tops: Vec::new(), near: Near { ids: Vec::new(), logits: Vec::new() }, weights: Vec::new(), scores: Vec::new() }) });
    let mut scratch = SCRATCH.take();
    let got = f(&mut scratch);
    SCRATCH.set(scratch);
    got
}

// TODO(rusty-bends-overhaul): the sums are those of the kernels, which add every entry of a block:
// an entry below a threshold adds 0.0 to its lane, and a block without an entry adds 0.0.
wide! {
    /// The weight each threshold lets through, added in the order of the kernels: per block of
    /// [`BLK`] entries in 64 lanes, the lanes by [`reduce64`], then the blocks. `near`: the entries
    /// of a row of `n` that reach the lowest threshold, or more, and `w` their weights.
    masses(n: usize, near: &Near, w: &[f32], tv: &[f32; NTH]) -> [f32; NTH] {
        let mut tot = [0.0f32; NTH];
        let mut i = 0;
        while i < near.ids.len() {
            let start = near.ids[i] as usize / BLK * BLK;
            // entries 2k and 2k + 1 of a vector of 128 share lane k; a tail runs in plain order
            let whole = (n - start).min(BLK) / 128 * 128;
            let mut acc = [[0.0f32; NTH]; 64];
            let entries = near.ids[i..].iter().zip(&near.logits[i..]).zip(&w[i..]);
            for ((&id, &l), &w) in entries.take(BLK) {
                let at = id as usize - start;
                if at >= BLK {
                    break;
                }
                let lane = if at < whole { at / 2 } else { at - whole } % 64;
                // Visit both halves together. Each threshold still sees entries in
                // token order, and the lane and block reductions are unchanged.
                for j in 0..HALF {
                    for k in [j, j + HALF] {
                        acc[lane][k] += if l >= tv[k] { w } else { 0.0 };
                    }
                }
                i += 1;
            }
            for (tot, part) in tot.iter_mut().zip(reduce64(&acc)) {
                *tot += part;
            }
        }
        tot
    }
}

/// What the thresholds of one search round let through of a row of `n` entries: the count, or in
/// phase B the weight. `near` holds every entry that reaches the lowest threshold.
pub(crate) fn totals(n: usize, near: &Near, m: f32, inv_t: f32, tv: &[f32; NTH], phase_b: bool) -> [f32; NTH] {
    if phase_b {
        with_scratch(|s| {
            weights_into(&near.logits, m, inv_t, &mut s.weights);
            masses(n, near, &s.weights, tv)
        })
    } else {
        counts(&near.logits, tv)
    }
}

/// The dense sampler and a complete top-k support must use the same bracket
/// updates, including the transition between the count and mass searches.
pub(crate) fn search_step(
    round: usize,
    prev: SearchState,
    dev: &DevSampleParams,
    trunc_active: bool,
    totals: impl FnOnce(&[f32; NTH], bool) -> [f32; NTH],
) -> SearchState {
    let m = prev.max_logit;
    let (lo, hi, done) = if round == 0 {
        (
            key_ceil(m - dev.f[1]),
            key_of(m),
            !(dev.i[0] > 0) || !trunc_active,
        )
    } else if round == NIT {
        (
            prev.lo,
            key_of(m),
            (dev.i[3] & F_TOPP) == 0 || !trunc_active,
        )
    } else {
        (prev.lo, prev.hi, prev.done)
    };
    let mut s = SearchState {
        lo,
        hi,
        done,
        target: if round > NIT { prev.target } else { 0.0 },
        max_logit: m,
    };
    if done {
        s.done = true;
        return s;
    }
    let phase_b = round >= NIT;
    let (tk, tv) = round_thresholds(lo, hi);
    let tot = totals(&tv, phase_b);
    let target = if round == NIT {
        dev.f[2] * tot[0]
    } else {
        s.target
    };
    let mut cnt = 0i32;
    for &t_val in &tot {
        if phase_b {
            if t_val >= target {
                cnt += 1;
            }
        } else if t_val >= (dev.i[0] as f32) {
            cnt += 1;
        }
    }
    let j_idx = cnt - 1;
    let n = hi - lo + 1;
    if j_idx < 0 {
        s.lo = lo;
        s.hi = lo;
        s.done = true;
    } else if n <= NTH as i32 {
        let idx = j_idx as usize;
        s.lo = tk[idx];
        s.hi = tk[idx];
        s.done = true;
    } else {
        let idx = j_idx as usize;
        s.lo = tk[idx];
        s.hi = if idx < NTH - 1 { tk[idx + 1] - 1 } else { hi };
        s.done = s.lo == s.hi;
    }
    s.target = if phase_b { target } else { 0.0 };
    s
}

/// The support of one row's draw: every token whose logit is at least `thr` (and not NaN) is in
/// the distribution the Gumbel-max draw runs over, with weight `exp((l - max_logit) * inv_t)`.
#[derive(Debug, Clone, PartialEq)]
pub struct RowSupport {
    /// Largest logit of the row.
    pub max_logit: f32,
    /// BF16 order key of the support threshold.
    pub tau_key: i32,
    /// Support threshold (a BF16 value).
    pub thr: f32,
    /// The draw adds noise (a sampled row; `false`: the row's argmax).
    pub noise: bool,
    /// Final search state.
    pub state: SearchState,
    /// The tokens of the support, in the order of their ids.
    pub near: Near,
}

// TODO(rusty-bends-overhaul): the entries left out are below every threshold a later round tests
// and below the final one: a round never lowers `lo`, and min-p only raises the threshold.
/// The support threshold of one row exactly as the sampler kernels derive it: the largest logit,
/// the 8 search rounds (when `searched`) and the min-p floor. `role` as in [`sample_row`].
pub fn row_support(
    logits_bf16: &[u16],
    dev: &DevSampleParams,
    role: i32,
    searched: bool,
) -> RowSupport {
    with_scratch(|s| {
        let found = support_into(logits_bf16, dev, role, searched, s);
        RowSupport { near: Near { ids: s.near.ids.clone(), logits: s.near.logits.clone() }, ..found }
    })
}

/// [`row_support`], its tokens left in `s.near`.
fn support_into(logits_bf16: &[u16], dev: &DevSampleParams, role: i32, searched: bool, s: &mut Scratch) -> RowSupport {
    assert!(!logits_bf16.is_empty());
    let coupled = (dev.i[3] & F_COUPLED) != 0;
    let dtrunc = (dev.i[3] & F_DTRUNC) != 0;
    let greedy = (dev.i[3] & F_GREEDY) != 0;
    let noise = !greedy && (role == 0 || coupled);
    let trunc_active = !greedy && (role == 0 || (coupled && dtrunc));

    let Scratch { tops, near, weights, .. } = s;
    let row = Row::with(logits_bf16, std::mem::take(tops));
    let m = NEG.max(row.max());
    // only what is this near the largest logit can be drawn
    let window = if noise { key_ceil(m - dev.f[1]) } else { key_of(m) };
    row.from_into(val_of_key(window), near);
    *tops = row.into_memory();
    // the weights of `near`, once a round has asked for them
    weights.clear();
    let mut st = SearchState {
        max_logit: m,
        ..SearchState::default()
    };
    let mut tau = window;
    if searched {
        for round in 0..(2 * NIT) {
            let of = |tv: &[f32; NTH], phase_b: bool| {
                if !phase_b {
                    return counts(&near.logits, tv);
                }
                if weights.is_empty() {
                    weights_into(&near.logits, m, dev.f[0], weights);
                }
                masses(logits_bf16.len(), near, weights, tv)
            };
            st = search_step(round, st, dev, trunc_active, of);
            if trunc_active && st.lo > tau {
                tau = st.lo;
                // over several entries of plus infinity the search can end at a key that is no
                // number: later rounds still weigh those entries, and the final cut drops them
                let floor = val_of_key(tau);
                if !floor.is_nan() {
                    near.raise_with(floor, weights);
                }
            }
        }
    }
    if trunc_active && (dev.i[3] & F_MINP) != 0 {
        tau = tau.max(key_ceil(m + dev.f[3]));
    }
    let thr = val_of_key(tau);
    near.raise(thr);
    RowSupport {
        max_logit: m,
        tau_key: tau,
        thr,
        noise,
        state: st,
        near: Near::default(),
    }
}

/// Samples one vocab row of BF16 logits (`role = 0` target/verify, `role = 1` draft).
pub fn sample_row(
    logits_bf16: &[u16],
    dev: &DevSampleParams,
    role: i32,
    seq_pos: u32,
    searched: bool,
) -> SampleResult {
    with_scratch(|s| {
        let sup = support_into(logits_bf16, dev, role, searched, s);
        draw_with(&s.near, dev, seq_pos, sup.noise, sup.state, sup.tau_key, &mut s.scores)
    })
}

wide! {
    /// What each token of a support scores in the draw at row key `rk`.
    noisy(near: &Near, m: f32, inv_t: f32, rk: u32, out: &mut [f32]) {
        for (z, (&id, &l)) in out.iter_mut().zip(near.ids.iter().zip(&near.logits)) {
            *z = (l - m) * inv_t + gumbel(rk, id);
        }
    }
}

wide! {
    /// Whether an entry is above `floor`.
    any_above(z: &[f32], floor: f32) -> bool {
        let mut any = false;
        for &z in z {
            any |= z > floor;
        }
        any
    }
}

/// The scores looked at together for one that matters.
const DRAW_PART: usize = 256;

/// Draws from a support, whose tokens keep the ids of the vocabulary: they key the noise, and the
/// lowest one wins a tie.
pub(crate) fn draw(near: &Near, dev: &DevSampleParams, seq_pos: u32, noise: bool, st: SearchState, tau: i32) -> SampleResult {
    with_scratch(|s| draw_with(near, dev, seq_pos, noise, st, tau, &mut s.scores))
}

/// [`draw`] with memory for the scores.
fn draw_with(near: &Near, dev: &DevSampleParams, seq_pos: u32, noise: bool, st: SearchState, tau: i32, scores: &mut Vec<f32>) -> SampleResult {
    let (m, inv_t) = (st.max_logit, dev.f[0]);
    scores.resize(near.ids.len(), 0.0);
    if noise {
        noisy(near, m, inv_t, row_key(dev.i[1] as u32, dev.i[2] as u32, seq_pos), scores);
    } else {
        for (z, l) in scores.iter_mut().zip(&near.logits) {
            *z = (l - m) * inv_t;
        }
    }
    let mut best = NEG;
    let mut bi = 0usize;
    let mut best2 = NEG;
    let mut bi2 = None;

    // TODO(rusty-bends-overhaul): a part left out has no score above the second best, so none of its
    // entries would change a thing.
    for (ids, scores) in near.ids.chunks(DRAW_PART).zip(scores.chunks(DRAW_PART)) {
        if !any_above(scores, best2) {
            continue;
        }
        for (&v, &z) in ids.iter().zip(scores) {
            let v = v as usize;
            if z > best {
                if best > NEG {
                    best2 = best;
                    bi2 = Some(bi);
                }
                best = z;
                bi = v;
            } else if z > best2 {
                best2 = z;
                bi2 = Some(v);
            }
        }
    }

    SampleResult {
        token: bi,
        tau_key: tau,
        thr: val_of_key(tau),
        state: st,
        z_best: best,
        second: bi2,
        z_second: best2,
    }
}

/// CPU twin of the coupled DSpine walk kernel (`gaudium_ds_cwalk`), operation for operation.
///
/// `scores` f32 `{16, 16, S}` (`[s][j][k]`: row `s`, sender lane `j`, candidate `k`), `cand` i32
/// `{16, T}` (`[t][k]`), `cs` = the card's per-row scale (`alpha / rms_t`, its fourth output),
/// `base` = the block anchor's sequence index. Returns the `S` drafts. Without `F_COUPLED` it is
/// the greedy walk on the raw scores.
#[cfg(test)]
#[allow(clippy::needless_range_loop)] // lane-indexed on purpose: mirrors the kernel's lanes
fn ds_cwalk(
    scores: &[f32],
    cand: &[i32],
    cs: &[f32],
    s_rows: usize,
    dev: &DevSampleParams,
    base: u32,
) -> Vec<i32> {
    let flags = dev.i[3];
    let coupled = (flags & F_COUPLED) != 0;
    let trunc = coupled && (flags & F_DTRUNC) != 0;
    let (inv_t, d_t, topp, mpc) = (dev.f[0], dev.f[1], dev.f[2], dev.f[3]);
    let topk = dev.i[0];
    const WNEG: f32 = -3.0e38;
    let mut out = Vec::with_capacity(s_rows);
    let mut prev = 0usize;
    for s in 0..s_rows {
        let r = &scores[(s * 16 + prev) * 16..(s * 16 + prev) * 16 + 16];
        let cv = &cand[(s + 1) * 16..(s + 1) * 16 + 16];
        let mut z = [0f32; 16];
        if !coupled {
            z.copy_from_slice(r);
        } else {
            let mut y = [0f32; 16];
            let mut m = WNEG;
            for k in 0..16 {
                y[k] = r[k] * cs[s];
                m = m.max(y[k]);
            }
            let mut x = [0f32; 16];
            let mut w = [0f32; 16];
            for k in 0..16 {
                let in_c = y[k] >= m - d_t;
                x[k] = (y[k] - m) * inv_t;
                w[k] = if in_c { mexp(x[k].max(-30.0)) } else { 0.0 };
            }
            let mut cnt = [0f32; 16];
            let mut mass = [0f32; 16];
            for p in 0..16 {
                for k in 0..16 {
                    // (the kernel adds a selected 0.0 otherwise, which changes nothing)
                    if y[p] >= y[k] {
                        cnt[k] += 1.0;
                        mass[k] += w[p];
                    }
                }
            }
            let mut thr = m - d_t;
            if trunc {
                let mut tk = thr;
                if topk > 0 {
                    tk = WNEG;
                    for k in 0..16 {
                        if cnt[k] >= topk as f32 {
                            tk = tk.max(y[k]);
                        }
                    }
                    tk = tk.max(thr);
                }
                thr = tk;
                if (flags & F_TOPP) != 0 {
                    let in_k = |k: usize| y[k] >= tk && y[k] >= m - d_t;
                    let mut tot = 0f32;
                    for k in 0..16 {
                        if in_k(k) {
                            tot = tot.max(mass[k]);
                        }
                    }
                    let tgt = tot * topp;
                    let mut tp = WNEG;
                    for k in 0..16 {
                        if in_k(k) && mass[k] >= tgt {
                            tp = tp.max(y[k]);
                        }
                    }
                    thr = thr.max(tp);
                }
                if (flags & F_MINP) != 0 {
                    thr = thr.max(m + mpc);
                }
            }
            let rk = row_key(
                dev.i[1] as u32,
                dev.i[2] as u32,
                base.wrapping_add(s as u32 + 1),
            );
            for k in 0..16 {
                let zz = x[k] + gumbel(rk, cv[k] as u32);
                z[k] = if y[k] >= thr { zz } else { WNEG };
            }
        }
        let mut best = 0usize;
        for k in 1..16 {
            if z[k] > z[best] {
                best = k; // ties -> the lowest lane
            }
        }
        out.push(cv[best]);
        prev = best;
    }
    out
}

#[cfg(test)]
pub(crate) mod whole;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};

    #[test]
    fn threshold_counts_match_the_entry_first_scan() {
        let row: Vec<_> = (0..=u16::MAX).map(bf16_to_f32).collect();
        let mut tv = [PINF; NTH];
        tv[..9].copy_from_slice(&[
            f32::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, 1.0, f32::INFINITY, f32::NAN, -f32::NAN,
        ]);
        for n in [0, 1, 15, 16, 17, 63, 64, 65, 511, 513, row.len()] {
            let mut want = [0i32; NTH];
            for &l in &row[..n] {
                for (count, &t) in want.iter_mut().zip(&tv) {
                    *count += i32::from(l >= t);
                }
            }
            assert_eq!(counts(&row[..n], &tv), want.map(|x| x as f32));
        }
    }

    #[test]
    fn bf16_order_keys_strictly_monotone() {
        let vals = [-100.0f32, -1.0, -0.001, 0.0, 0.001, 1.0, 100.0];
        let keys: Vec<i32> = vals
            .iter()
            .map(|&v| key_of(bf16_to_f32(f32_to_bf16_rne(v))))
            .collect();
        for w in keys.windows(2) {
            assert!(w[0] < w[1], "order violated: {} >= {}", w[0], w[1]);
        }
        for (&v, &k) in vals.iter().zip(&keys) {
            let bv = bf16_to_f32(f32_to_bf16_rne(v));
            assert_eq!(val_of_key(k), bv);
        }
    }

    #[test]
    fn greedy_keeps_smallest_id_on_exact_ties() {
        let mut logits = vec![f32_to_bf16_rne(-5.0); 256];
        logits[42] = f32_to_bf16_rne(3.5);
        logits[17] = f32_to_bf16_rne(3.5); // tie with smaller index
        logits[200] = f32_to_bf16_rne(3.5);
        let dev = SampleParams::default().to_dev(256);
        let res = sample_row(&logits, &dev, 0, 10, true);
        assert_eq!(res.token, 17);
    }

    #[test]
    fn position_keyed_gumbel_sampling_is_deterministic_and_respects_topk() {
        let mut logits = vec![f32_to_bf16_rne(-10.0); 256];
        logits[10] = f32_to_bf16_rne(5.0);
        logits[20] = f32_to_bf16_rne(4.75);
        logits[30] = f32_to_bf16_rne(4.5);
        logits[40] = f32_to_bf16_rne(0.0);

        let params = SampleParams {
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            min_p: 0.0,
            seed: 12345,
            coupled: true,
            draft_trunc: true,
        };
        let dev = params.to_dev(256);
        // Same position -> identical token across repeated verifications (speculative exactness!)
        let r1 = sample_row(&logits, &dev, 0, 7, true);
        let r2 = sample_row(&logits, &dev, 0, 7, true);
        assert_eq!(r1.token, r2.token);
        assert!(
            r1.token == 10 || r1.token == 20,
            "top_k=2 violated: got {}",
            r1.token
        );

        // Verify polynomial accuracy for mlog / mexp
        assert!((mlog(0.5) - 0.5f32.ln()).abs() < 1e-5);
        assert!((mexp(-2.5) - (-2.5f32).exp()).abs() < 1e-5);
    }
    #[test]
    fn round_thresholds_match_the_kernel_stride() {
        // a bracket of at most 16 keys is tested key by key, the unused lanes with PINF
        let lo = key_of(1.0);
        let (tk, tv) = round_thresholds(lo, lo + 4);
        assert_eq!(&tk[..5], &[lo, lo + 1, lo + 2, lo + 3, lo + 4]);
        assert_eq!(tv[0], 1.0);
        assert_eq!(tv[4], val_of_key(lo + 4));
        assert!(tv[5..].iter().all(|&v| v == PINF));
        // a wider bracket: stride ceil(n / 16), clamped to the last key
        let (tk, _) = round_thresholds(lo, lo + 999);
        assert_eq!(tk[0], lo);
        assert_eq!(tk[1], lo + 63); // ceil(1000 / 16) = 63
        assert_eq!(tk[15], lo + 15 * 63);
        let (tk, _) = round_thresholds(65000, 65535);
        assert!(tk.iter().all(|&k| k <= 65535));
    }

    #[test]
    fn top_k_threshold_search_is_exact_on_a_wide_row() {
        // 4096 distinct logits: the support under top-k must be exactly the k largest
        let n = 4096usize;
        let vals: Vec<f32> = (0..n)
            .map(|i| bf16_to_f32(f32_to_bf16_rne(-8.0 + (i as f32) * 0.0039)))
            .collect();
        let logits: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        for k in [1u64, 2, 20, 300] {
            let p = SampleParams {
                temperature: 1.0,
                top_k: k,
                top_p: 1.0,
                min_p: 0.0,
                seed: 3,
                coupled: true,
                draft_trunc: true,
            };
            let dev = p.to_dev(n as u64);
            let res = sample_row(&logits, &dev, 0, 11, true);
            let mut sorted = vals.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let kth = sorted[k as usize - 1];
            assert_eq!(res.thr, kth, "top_k={k}");
            assert!(vals[res.token] >= kth);
        }
    }

    #[test]
    fn coupled_walk_without_the_flag_is_the_greedy_walk() {
        let s_rows = 3usize;
        let mut scores = vec![0f32; s_rows * 16 * 16];
        let mut cand = vec![0i32; (s_rows + 1) * 16];
        for (i, c) in cand.iter_mut().enumerate() {
            *c = 1000 + i as i32;
        }
        // row 0 from lane 0 prefers lane 5; row 1 from lane 5 prefers lane 2; row 2 from lane 2 -> 9
        scores[5] = 4.0;
        scores[(16 + 5) * 16 + 2] = 3.0;
        scores[(2 * 16 + 2) * 16 + 9] = 2.0;
        let greedy = SampleParams {
            temperature: 1.0,
            coupled: false,
            ..SampleParams::default()
        }
        .to_dev(248_320);
        let cs = vec![1.0f32; s_rows];
        let d = ds_cwalk(&scores, &cand, &cs, s_rows, &greedy, 100);
        assert_eq!(d, vec![1000 + 16 + 5, 1000 + 32 + 2, 1000 + 48 + 9]);
        // coupled at a very low temperature follows the same dominant candidates
        let cold = SampleParams {
            temperature: 0.01,
            coupled: true,
            ..SampleParams::default()
        }
        .to_dev(248_320);
        let d2 = ds_cwalk(&scores, &cand, &cs, s_rows, &cold, 100);
        assert_eq!(d2, d);
        // and is a pure function of (seed, base)
        let warm = SampleParams {
            temperature: 1.0,
            seed: 9,
            coupled: true,
            ..SampleParams::default()
        }
        .to_dev(248_320);
        assert_eq!(
            ds_cwalk(&scores, &cand, &cs, s_rows, &warm, 100),
            ds_cwalk(&scores, &cand, &cs, s_rows, &warm, 100)
        );
    }
}

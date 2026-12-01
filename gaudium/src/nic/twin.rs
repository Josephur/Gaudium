//! The engine's own model of what the NIC-core firmware computes, in integers, bit for bit.
//!
//! The firmware turns BF16 (or one-byte) elements into fixed-point integers, sums them, and
//! forms dot products; nothing in it is floating point. This module is the same arithmetic on the
//! host. It is what turns a core's raw answers into numbers a reader understands
//! ([`RadarShape::score_scale`], [`probe_value`]), what the self-check compares a card's answers
//! with, and what the tests run against the scenario files of `firmware/nic-core/check/` (the
//! files the firmware itself passes under two emulators).
//!
//! Index arithmetic (rows of a buffer, rows of the query block) goes through the verified core
//! (`verified/nic_core.bend`); the sums and products are telemetry.

use super::layout as fw;
use crate::verified as v;

/// A BF16 element as a signed fixed-point number: its 8-bit significand shifted left by
/// (exponent field - `base`), rounded when the shift is to the right, saturated at
/// `(0x100 << maxk) - 1`. Returns the value and whether it saturated.
pub fn dec16(x: u16, base: i32, maxk: i32) -> (i32, bool) {
    let e = i32::from((x >> 7) & 0xff);
    let m = i32::from(x & 0x7f) | 0x80;
    if e == 0 {
        return (0, false);
    }
    let k = e - base;
    let (mag, sat) = if k > maxk {
        ((0x100 << maxk) - 1, true)
    } else if k >= 0 {
        (m << k, false)
    } else if k < -8 {
        (0, false)
    } else {
        ((m + (1 << (-k - 1))) >> (-k), false)
    };
    (if x & 0x8000 != 0 { -mag } else { mag }, sat)
}

/// Bits to drop so that `mag` fits in `bits` bits.
pub fn drop_bits(mag: u32, bits: u32) -> u32 {
    let mut ex = 0;
    while (mag >> ex) >> bits != 0 {
        ex += 1;
    }
    ex
}

/// `v / 2^ex` rounded to nearest (ties up), limited to `+-limit`.
pub fn round_shift(v: i32, ex: u32, limit: i32) -> i32 {
    let r = if ex > 0 { (v + (1 << (ex - 1))) >> ex } else { v };
    r.clamp(-limit, limit)
}

/// The shape of the radar's data: kv heads, elements per head row, bytes per element, query
/// heads per kv head, the BF16 exponent base, each head's product exponent, and the value of
/// each one-byte code (unused for two-byte elements).
#[derive(Clone, Debug)]
pub struct RadarShape {
    pub nkv: usize,
    pub dh: usize,
    pub elem: usize,
    pub gq: usize,
    pub k_base: i32,
    pub hx: Vec<i32>,
    pub lut: Vec<i32>,
}

/// One chunk's summary: per head `dh` signed bytes and the exponent they share.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Summary {
    pub row: Vec<i8>,
    pub exps: Vec<u8>,
}

impl RadarShape {
    /// Bytes of one summary row in the summary buffer.
    pub fn row_bytes(&self) -> u64 {
        v::rd_row_bytes(self.nkv as u64, self.dh as u64, fw::EXP_PAD)
    }

    fn value(&self, bytes: &[u8], i: usize) -> (i32, bool) {
        if self.elem == 2 {
            dec16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]), self.k_base, fw::ACC_MAX_SHIFT)
        } else {
            (self.lut[bytes[i] as usize], false)
        }
    }

    /// The summary of one chunk from its pieces `(head, first channel, bytes)`, and how many
    /// elements saturated.
    pub fn summarise(&self, pieces: &[(usize, usize, &[u8])]) -> (Summary, u32) {
        let mut acc = vec![0i32; self.nkv * self.dh];
        let mut sat = 0;
        for &(head, ch0, bytes) in pieces {
            let mut ch = ch0;
            for i in 0..bytes.len() / self.elem {
                let (x, s) = self.value(bytes, i);
                acc[head * self.dh + ch] += x;
                sat += u32::from(s);
                ch = (ch + 1) % self.dh;
            }
        }
        let mut row = Vec::with_capacity(acc.len());
        let mut exps = Vec::with_capacity(self.nkv);
        for a in acc.chunks(self.dh) {
            let mag = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            let ex = drop_bits(mag, 7);
            exps.push(ex as u8);
            row.extend(a.iter().map(|&x| round_shift(x, ex, fw::S8_LIMIT) as i8));
        }
        (Summary { row, exps }, sat)
    }

    /// The scores of the first `chunks.len()` chunks for the step rows `rows` of a query block
    /// of `trows` rows per query head (`None`: a chunk without a summary, scored
    /// `i32::MIN`), the exponent the scores share, and how many elements saturated.
    pub fn score(
        &self,
        qb: &[u8],
        trows: usize,
        rows: &[usize],
        chunks: &[Option<&Summary>],
    ) -> (Vec<i32>, i32, u32) {
        let mut acc = vec![0i32; self.nkv * self.dh];
        let mut sat = 0;
        for g in 0..self.nkv {
            for hl in 0..self.gq {
                for &t in rows {
                    let qrow = v::rd_q_row(g as u64, hl as u64, t as u64, self.gq as u64, trows as u64) as usize;
                    let at = qrow * self.dh * self.elem;
                    let bytes = &qb[at..at + self.dh * self.elem];
                    for i in 0..self.dh {
                        let (x, s) = self.value(bytes, i);
                        acc[g * self.dh + i] += x;
                        sat += u32::from(s);
                    }
                }
            }
        }
        let mut q12 = Vec::with_capacity(acc.len());
        let mut qex = Vec::with_capacity(self.nkv);
        for a in acc.chunks(self.dh) {
            let mag = a.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            let ex = drop_bits(mag, 11);
            qex.push(ex as i32);
            q12.extend(a.iter().map(|&x| round_shift(x, ex, fw::X_LIMIT)));
        }
        let term_exp = |s: &Summary, g: usize| i32::from(s.exps[g]) + qex[g] + self.hx[g];
        let gmax = chunks
            .iter()
            .flatten()
            .flat_map(|s| (0..self.nkv).map(move |g| (s, g)))
            .map(|(s, g)| term_exp(s, g))
            .max()
            .unwrap_or(-0x7fff_ffff);
        let scores = chunks
            .iter()
            .map(|c| match c {
                None => i32::MIN,
                Some(s) => {
                    let mut sum = 0i32;
                    for g in 0..self.nkv {
                        let d: i32 = (0..self.dh)
                            .map(|i| q12[g * self.dh + i] * i32::from(s.row[g * self.dh + i]))
                            .sum();
                        let sh = gmax - term_exp(s, g);
                        if sh < 31 {
                            sum += d >> sh;
                        }
                    }
                    sum
                }
            })
            .collect();
        (scores, gmax, sat)
    }
}

/// The products of every weight row with every hidden-state row: `out[row][probe]`, and how many
/// hidden elements saturated. `xrows` = BF16 rows of `hidden` elements; `weights` = `probes`
/// rows of `hidden` signed bytes.
pub fn probe_products(
    xrows: &[&[u8]],
    weights: &[i8],
    hidden: usize,
    x_base: i32,
) -> (Vec<Vec<i32>>, u32) {
    let probes = weights.len() / hidden;
    let mut sat = 0;
    let out = xrows
        .iter()
        .map(|x| {
            let x12: Vec<i32> = (0..hidden)
                .map(|i| {
                    let (val, s) = dec16(u16::from_le_bytes([x[2 * i], x[2 * i + 1]]), x_base, fw::X_MAX_SHIFT);
                    sat += u32::from(s);
                    val
                })
                .collect();
            (0..probes)
                .map(|p| {
                    let at = v::nc_row_off(p as u64, hidden as u64) as usize;
                    x12.iter()
                        .zip(&weights[at..at + hidden])
                        .fold(0i32, |a, (&x, &w)| a.wrapping_add(x * i32::from(w)))
                })
                .collect()
        })
        .collect();
    (out, sat)
}

/// The non-finite elements (exponent field all ones: an infinity or a NaN) of BF16 rows of
/// `elems` elements, in the order given: how many, and the first one's row (its place in `rows`),
/// element and bits.
pub fn nonfinite(rows: &[&[u8]], elems: usize) -> (u32, Option<(u32, u32, u16)>) {
    let mut bad = 0u32;
    let mut first = None;
    for (r, row) in rows.iter().enumerate() {
        for e in 0..elems {
            let x = u16::from_le_bytes([row[2 * e], row[2 * e + 1]]);
            if (x >> 7) & 0xff == 0xff {
                if bad == 0 {
                    first = Some((r as u32, e as u32, x));
                }
                bad += 1;
            }
        }
    }
    (bad, first)
}

/// The real number a probe input of fixed-point value 1 stands for: `2^(x_base - 134)`.
pub fn x_unit(x_base: i32) -> f64 {
    2f64.powi(x_base - 134)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn dec16_matches_the_format() {
        // 1.0 = 0x3f80: exponent field 127, significand 0x80
        assert_eq!(dec16(0x3f80, 127, 12), (0x80, false));
        assert_eq!(dec16(0xbf80, 127, 12), (-0x80, false));
        assert_eq!(dec16(0x3f80, 122, 12), (0x80 << 5, false));
        // rounded right shift: 0x80 >> 1 = 0x40; 0x81 rounds up to 0x41
        assert_eq!(dec16(0x3f80, 128, 3), (0x40, false));
        assert_eq!(dec16(0x3f81, 128, 3), (0x41, false));
        // nine bits below the base: gone; zero and denormals: zero
        assert_eq!(dec16(0x3f80, 127 + 9, 3), (0, false));
        assert_eq!(dec16(0x0000, 127, 3), (0, false));
        assert_eq!(dec16(0x007f, 0, 3), (0, false));
        // above the cap: the limit, flagged; infinity too
        assert_eq!(dec16(0x3f80, 123, 3), (fw::X_LIMIT, true));
        assert_eq!(dec16(0xff80, 127, 12), (-((0x100 << 12) - 1), true));
    }

    #[test]
    fn rounding_and_dropping() {
        assert_eq!(drop_bits(127, 7), 0);
        assert_eq!(drop_bits(128, 7), 1);
        assert_eq!(drop_bits(0xffff_ffff, 7), 25);
        assert_eq!(round_shift(-3, 1, 127), -1); // -1.5 rounds up to -1
        assert_eq!(round_shift(3, 1, 127), 2);
        assert_eq!(round_shift(255, 1, 127), 127);
        assert_eq!(round_shift(-1000, 0, 127), -127);
    }

    // ---- the scenario files of the firmware checks, run through this model ----

    const WIN0: u64 = 0x6000_0000;
    const WIN1: u64 = 0x7000_0000;
    const DCCM: u64 = 0x8000_0000;

    struct Machine {
        mem: BTreeMap<u64, u32>,
        radar: Option<(RadarShape, u64, u64, BTreeMap<u64, Summary>)>, // shape, summary base, cap
        probes: Option<(usize, usize, i32, u64)>,                         // probes, hidden, x base, weights base
        watchdog: Option<(u64, u64)>,                                     // elements, stride
        recorder: Option<Recorder>,
        role: u32,
        checked: usize,
    }

    impl Machine {
        fn word(&self, a: u64) -> u32 {
            *self.mem.get(&a).unwrap_or(&0)
        }
        fn bytes(&self, a: u64, n: usize) -> Vec<u8> {
            (0..n as u64)
                .map(|i| (self.word((a + i) & !3) >> (8 * ((a + i) & 3))) as u8)
                .collect()
        }
        fn put_bytes(&mut self, a: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                let at = a + i as u64;
                let w = self.mem.entry(at & !3).or_insert(0);
                let sh = 8 * (at & 3);
                *w = (*w & !(0xff << sh)) | (u32::from(b) << sh);
            }
        }
        fn param(&self, i: usize) -> u32 {
            self.word(DCCM + fw::PARAM_OFF + 4 * i as u64)
        }
        fn addr_ok(lo: u32, hi: u32, len: u64) -> bool {
            hi & fw::WIN_MSB_MASK == fw::WIN_MSB_BITS
                && lo & 1 == 0
                && len > 0
                && len <= fw::WIN_SPAN
                && u64::from(lo) % fw::WIN_SPAN <= fw::WIN_SPAN - len
        }

        /// One request: `(status, extra)` and the result words it leaves.
        fn request(&mut self, kind: u32, a0: u32, a1: u32, a2: u32) -> (u32, u32) {
            match kind {
                fw::REQ_PING => (fw::OK, self.role),
                fw::REQ_STOP => {
                    if self.role == fw::ROLE_IDLE {
                        return (fw::REFUSED_ROLE, 0);
                    }
                    self.radar = None;
                    self.probes = None;
                    self.watchdog = None;
                    self.recorder = None;
                    (fw::OK, 0)
                }
                fw::REQ_RADAR_CONFIG | fw::REQ_RADAR_CHUNK | fw::REQ_RADAR_SCORE if self.role != fw::ROLE_RADAR => {
                    (fw::REFUSED_ROLE, 0)
                }
                fw::REQ_PROBE_CONFIG | fw::REQ_PROBE_STEP if self.role != fw::ROLE_PROBES => (fw::REFUSED_ROLE, 0),
                fw::REQ_WD_CONFIG | fw::REQ_WD_SCAN if self.role != fw::ROLE_WATCHDOG => (fw::REFUSED_ROLE, 0),
                fw::REQ_WD_CONFIG => (self.wd_config(a0, a1), 0),
                fw::REQ_WD_SCAN => self.wd_scan(a0),
                fw::REQ_FR_START | fw::REQ_FR_READ if self.role != fw::ROLE_RECORDER => (fw::REFUSED_ROLE, 0),
                fw::REQ_FR_START => {
                    self.recorder = Some(Recorder::default());
                    (fw::OK, fw::FR_RING as u32)
                }
                fw::REQ_FR_READ => self.fr_read(a0),
                fw::REQ_RADAR_CONFIG => (self.radar_config(), 0),
                fw::REQ_RADAR_CHUNK => self.radar_chunk(a0, a1),
                fw::REQ_RADAR_SCORE => self.radar_score(a0, a1, a2),
                fw::REQ_PROBE_CONFIG => (self.probe_config(), 0),
                fw::REQ_PROBE_STEP => self.probe_step(a0, a1),
                _ => (fw::REFUSED_KIND, 0),
            }
        }

        fn radar_config(&mut self) -> u32 {
            self.radar = None;
            let p = |i| u64::from(self.param(i));
            let (nkv, dh, elem, cap, gq, bytes) =
                (p(fw::RC_NKV), p(fw::RC_DH), p(fw::RC_ELEM_BYTES), p(fw::RC_CHUNK_CAP), p(fw::RC_GQ), p(fw::RC_SUM_BYTES));
            if nkv == 0 || nkv > fw::MAX_KV_HEADS || dh == 0 || dh % 4 != 0 || dh > fw::MAX_ROW_ELEMS / nkv {
                return fw::REFUSED_ARG;
            }
            if !(elem == 1 || elem == 2) || cap == 0 || cap > fw::MAX_CHUNKS || gq == 0 || gq > fw::MAX_GQ {
                return fw::REFUSED_ARG;
            }
            let row_bytes = nkv * dh + fw::EXP_PAD;
            if bytes / row_bytes < cap || p(fw::RC_K_BASE) > 255 {
                return fw::REFUSED_ARG;
            }
            let hx: Vec<i32> = (0..nkv as usize).map(|g| self.param(fw::RC_HX + g) as i32).collect();
            let lut: Vec<i32> = (0..256).map(|i| self.param(fw::RC_LUT + i) as i32).collect();
            if hx.iter().any(|h| h.abs() > 64) || lut.iter().any(|x| x.abs() >= 1 << 20) {
                return fw::REFUSED_ARG;
            }
            let (lo, hi) = (self.param(fw::RC_SUM_LO), self.param(fw::RC_SUM_HI));
            if !Self::addr_ok(lo, hi, cap * row_bytes) {
                return fw::REFUSED_ARG;
            }
            let shape = RadarShape {
                nkv: nkv as usize,
                dh: dh as usize,
                elem: elem as usize,
                gq: gq as usize,
                k_base: p(fw::RC_K_BASE) as i32,
                hx,
                lut,
            };
            self.radar = Some((shape, WIN1 + u64::from(lo) % fw::WIN_SPAN, cap, BTreeMap::new()));
            fw::OK
        }

        fn radar_chunk(&mut self, chunk: u32, pieces: u32) -> (u32, u32) {
            let Some((shape, base, cap, _)) = self.radar.clone() else {
                return (fw::REFUSED_STATE, 0);
            };
            if u64::from(chunk) >= cap || pieces == 0 || u64::from(pieces) > fw::MAX_PIECES {
                return (fw::REFUSED_ARG, 0);
            }
            let mut count = vec![0u64; shape.nkv];
            let mut list = Vec::new();
            for i in 0..pieces as usize {
                let w = |j| self.param(i * fw::RP_WORDS + j);
                let (n, head, ch) = (u64::from(w(2)), w(3) as usize, w(4) as usize);
                let most = fw::MAX_CHUNK_POS * shape.dh as u64;
                if head >= shape.nkv || ch >= shape.dh || n == 0 || n > most {
                    return (fw::REFUSED_ARG, 0);
                }
                count[head] += n;
                if count[head] > most {
                    return (fw::REFUSED_ARG, 0);
                }
                list.push((w(0), w(1), n, head, ch));
            }
            let mut data = Vec::new();
            for &(lo, hi, n, head, ch) in &list {
                if !Self::addr_ok(lo, hi, n * shape.elem as u64) {
                    return (fw::REFUSED_ARG, 0);
                }
                data.push((head, ch, self.bytes(WIN0 + u64::from(lo) % fw::WIN_SPAN, n as usize * shape.elem)));
            }
            let pieces: Vec<(usize, usize, &[u8])> = data.iter().map(|(h, c, b)| (*h, *c, b.as_slice())).collect();
            let (s, sat) = shape.summarise(&pieces);
            // the row as the firmware stores it: the bytes, then one exponent per head
            let at = base + v::nc_row_off(u64::from(chunk), shape.row_bytes());
            let row: Vec<u8> = s.row.iter().map(|&b| b as u8).collect();
            self.put_bytes(at, &row);
            self.put_bytes(at + row.len() as u64, &s.exps);
            self.radar.as_mut().unwrap().3.insert(u64::from(chunk), s);
            (fw::OK, sat)
        }

        fn radar_score(&mut self, chunks: u32, rows: u32, trows: u32) -> (u32, u32) {
            let Some((shape, _, cap, sums)) = self.radar.clone() else {
                return (fw::REFUSED_STATE, 0);
            };
            if u64::from(chunks) > cap || rows == 0 || u64::from(rows) > fw::MAX_ROWS {
                return (fw::REFUSED_ARG, 0);
            }
            if trows == 0 || u64::from(trows) > fw::MAX_STEP_ROWS {
                return (fw::REFUSED_ARG, 0);
            }
            let list: Vec<usize> = (0..rows as usize).map(|r| self.param(fw::RS_ROWS + r) as usize).collect();
            if list.iter().any(|&t| t >= trows as usize) {
                return (fw::REFUSED_ARG, 0);
            }
            let bytes = shape.nkv * shape.gq * trows as usize * shape.dh * shape.elem;
            let (lo, hi) = (self.param(fw::RS_Q_LO), self.param(fw::RS_Q_HI));
            if !Self::addr_ok(lo, hi, bytes as u64) {
                return (fw::REFUSED_ARG, 0);
            }
            let qb = self.bytes(WIN0 + u64::from(lo) % fw::WIN_SPAN, bytes);
            let cs: Vec<Option<&Summary>> = (0..u64::from(chunks)).map(|c| sums.get(&c)).collect();
            let (scores, gmax, _) = shape.score(&qb, trows as usize, &list, &cs);
            for (c, s) in scores.iter().enumerate() {
                self.mem.insert(DCCM + fw::RESULT_OFF + 4 * c as u64, *s as u32);
            }
            (fw::OK, gmax as u32)
        }

        fn probe_config(&mut self) -> u32 {
            self.probes = None;
            let p = |i| u64::from(self.param(i));
            let (probes, hidden, bytes) = (p(fw::PC_PROBES), p(fw::PC_HIDDEN), p(fw::PC_W_BYTES));
            if probes == 0 || probes > fw::MAX_PROBES || hidden == 0 || hidden > fw::MAX_HIDDEN {
                return fw::REFUSED_ARG;
            }
            if p(fw::PC_X_BASE) > 255 || bytes / hidden < probes {
                return fw::REFUSED_ARG;
            }
            let (lo, hi) = (self.param(fw::PC_W_LO), self.param(fw::PC_W_HI));
            if !Self::addr_ok(lo, hi, probes * hidden) {
                return fw::REFUSED_ARG;
            }
            self.probes = Some((probes as usize, hidden as usize, p(fw::PC_X_BASE) as i32, WIN1 + u64::from(lo) % fw::WIN_SPAN));
            fw::OK
        }

        fn probe_step(&mut self, rows: u32, stride: u32) -> (u32, u32) {
            let Some((probes, hidden, x_base, wbase)) = self.probes else {
                return (fw::REFUSED_STATE, 0);
            };
            if rows == 0 || u64::from(rows) > fw::MAX_ROWS {
                return (fw::REFUSED_ARG, 0);
            }
            if stride & 1 != 0 || ((stride / 2) as usize) < hidden || u64::from(stride) > 4 * fw::MAX_HIDDEN {
                return (fw::REFUSED_ARG, 0);
            }
            let list: Vec<u64> = (0..rows as usize).map(|r| u64::from(self.param(fw::PS_ROWS + r))).collect();
            if list.iter().any(|&t| t >= fw::MAX_STEP_ROWS) {
                return (fw::REFUSED_ARG, 0);
            }
            let top = *list.iter().max().unwrap();
            let (lo, hi) = (self.param(fw::PS_TAP_LO), self.param(fw::PS_TAP_HI));
            if !Self::addr_ok(lo, hi, top * u64::from(stride) + hidden as u64 * 2) {
                return (fw::REFUSED_ARG, 0);
            }
            let tap = WIN0 + u64::from(lo) % fw::WIN_SPAN;
            let x: Vec<Vec<u8>> = list
                .iter()
                .map(|&t| self.bytes(tap + v::nc_row_off(t, u64::from(stride)), hidden * 2))
                .collect();
            let xr: Vec<&[u8]> = x.iter().map(Vec::as_slice).collect();
            let w: Vec<i8> = self.bytes(wbase, probes * hidden).iter().map(|&b| b as i8).collect();
            let (out, sat) = probe_products(&xr, &w, hidden, x_base);
            for (r, row) in out.iter().enumerate() {
                for (p, val) in row.iter().enumerate() {
                    self.mem.insert(DCCM + fw::RESULT_OFF + 4 * (r * probes + p) as u64, *val as u32);
                }
            }
            (fw::OK, sat)
        }
    }

    impl Machine {
        fn wd_config(&mut self, elems: u32, stride: u32) -> u32 {
            self.watchdog = None;
            let (e, s) = (u64::from(elems), u64::from(stride));
            if e == 0 || e > fw::MAX_WD_ELEMS || s % 4 != 0 || s / 2 < e || s > 2 * fw::MAX_WD_ELEMS {
                return fw::REFUSED_ARG;
            }
            self.watchdog = Some((e, s));
            fw::OK
        }

        fn wd_scan(&mut self, rows: u32) -> (u32, u32) {
            let Some((elems, stride)) = self.watchdog else {
                return (fw::REFUSED_STATE, 0);
            };
            if rows == 0 || u64::from(rows) > fw::MAX_ROWS {
                return (fw::REFUSED_ARG, 0);
            }
            let (lo, hi) = (self.param(fw::WS_TAP_LO), self.param(fw::WS_TAP_HI));
            if lo % 4 != 0 {
                return (fw::REFUSED_ARG, 0);
            }
            let list: Vec<u64> = (0..rows as usize).map(|r| u64::from(self.param(fw::WS_ROWS + r))).collect();
            if list.iter().any(|&t| t >= fw::MAX_STEP_ROWS) {
                return (fw::REFUSED_ARG, 0);
            }
            let top = *list.iter().max().unwrap();
            if !Self::addr_ok(lo, hi, top * stride + 2 * elems) {
                return (fw::REFUSED_ARG, 0);
            }
            let tap = WIN0 + u64::from(lo) % fw::WIN_SPAN;
            let data: Vec<Vec<u8>> = list.iter().map(|&t| self.bytes(tap + v::nc_row_off(t, stride), 2 * elems as usize)).collect();
            let rows: Vec<&[u8]> = data.iter().map(Vec::as_slice).collect();
            let (bad, first) = nonfinite(&rows, elems as usize);
            let (r, e, b) = first.map_or((fw::WR_NONE, fw::WR_NONE, 0), |(r, e, b)| (r, e, u32::from(b)));
            for (i, w) in [bad, r, e, b].into_iter().enumerate() {
                self.mem.insert(DCCM + fw::RESULT_OFF + 4 * i as u64, w);
            }
            (fw::OK, bad)
        }
    }

    /// The recorder: the verified machine `fw_sm3_step` per signal set, and the records it made
    /// (sequence number, set, highest counts, flags, marks reached). Times are not modelled.
    #[derive(Default)]
    struct Recorder {
        sets: BTreeMap<u32, (v::FwSm3State, usize)>,
        records: Vec<[u32; 7]>,
    }

    impl Machine {
        /// One sample of every set, as the core takes at least once per scenario `loops` step.
        fn fr_sample_all(&mut self) {
            let Some(mut r) = self.recorder.take() else { return };
            for set in 0..fw::FR_SETS as u32 {
                let at = |off: u32| u64::from(fw::FR_SM_BASE + set * fw::FR_SET_STRIDE + off);
                let c = |off: u32| u64::from(self.word(at(off)) & fw::FR_COUNT_MASK);
                let (m, t, e) = (c(fw::FR_MME_OFF), c(fw::FR_TPC_OFF), c(fw::FR_EDMA_OFF));
                let (st, marks) = r.sets.remove(&set).unwrap_or((v::FwSm3State::FwSm3Idle, 0));
                let out = v::fw_sm3_step(st.clone(), m, t, e);
                let next = v::fw_out_next(out.clone());
                // marks: reached as the counts rose (a new launch starts with none)
                let mut marks = if v::fw_sm3_is_idle(st) { 0 } else { marks };
                while marks < fw::FR_BUCKETS && v::fw_state_mme(next.clone()) >= fw::FR_BUCKET_STEP * (marks as u64 + 1) {
                    marks += 1;
                }
                if v::fw_out_commit(out.clone()) {
                    let seq = r.records.len() as u32 + 1;
                    r.records.push([
                        seq,
                        set,
                        v::fw_out_mme(out.clone()) as u32,
                        v::fw_out_tpc(out.clone()) as u32,
                        v::fw_out_edma(out.clone()) as u32,
                        u32::from(v::fw_out_race(out)),
                        marks as u32,
                    ]);
                }
                if !v::fw_sm3_is_idle(next.clone()) {
                    r.sets.insert(set, (next, marks));
                }
            }
            self.recorder = Some(r);
        }

        fn fr_read(&mut self, want: u32) -> (u32, u32) {
            let Some(r) = self.recorder.as_ref() else {
                return (fw::REFUSED_STATE, 0);
            };
            let written = r.records.len() as u32;
            let oldest = written.saturating_sub(fw::FR_RING as u32 - 1).max(1);
            let first = want.max(1).max(oldest);
            let n = if first <= written { (written - first + 1).min(fw::FR_READ_MAX as u32) } else { 0 };
            let res = DCCM + fw::RESULT_OFF;
            let mut put = |i: usize, w: u32| {
                self.mem.insert(res + 4 * i as u64, w);
            };
            let recs: Vec<[u32; 7]> = r.records.iter().skip(first as usize - 1).take(n as usize).copied().collect();
            put(fw::FRS_WRITTEN, written);
            put(fw::FRS_FIRST, first);
            put(fw::FRS_COUNT, n);
            for (i, rec) in recs.iter().enumerate() {
                let b = fw::FR_RES_HEAD + i * fw::FR_REC_WORDS;
                for k in 0..fw::FR_REC_WORDS {
                    put(b + k, 0);
                }
                put(b + fw::FRR_SEQ, rec[0]);
                put(b + fw::FRR_SET, rec[1]);
                put(b + fw::FRR_MME, rec[2]);
                put(b + fw::FRR_TPC, rec[3]);
                put(b + fw::FRR_EDMA, rec[4]);
                put(b + fw::FRR_FLAGS, rec[5]);
                for k in 0..rec[6] as usize {
                    put(b + fw::FRR_BUCKET0 + k, 1);
                }
            }
            (fw::OK, n)
        }
    }

    fn num(s: &str) -> u64 {
        match s.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16).unwrap(),
            None => s.parse().unwrap(),
        }
    }

    /// Runs one scenario file: every request's status and second result word, and every
    /// expected word of the result area and of the summary buffer, must come out of the model.
    fn run_scenario(name: &str) -> usize {
        let path = format!("{}/../firmware/nic-core/check/{name}", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&path).expect("read scenario");
        let mut m = Machine { mem: BTreeMap::new(), radar: None, probes: None, watchdog: None, recorder: None, role: fw::ROLE_IDLE, checked: 0 };
        for (ln, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.first().copied() {
                Some("aux") if num(f[1]) == 0x8000_0114 => {
                    m.role = match num(f[2]) as u32 {
                        fw::ARC_RADAR => fw::ROLE_RADAR,
                        fw::ARC_PROBES => fw::ROLE_PROBES,
                        fw::ARC_WATCHDOG => fw::ROLE_WATCHDOG,
                        fw::ARC_RECORDER => fw::ROLE_RECORDER,
                        _ => fw::ROLE_IDLE,
                    }
                }
                Some("mem") => {
                    m.mem.insert(num(f[1]), num(f[2]) as u32);
                }
                Some("loops") => m.fr_sample_all(),
                Some("req") | Some("reqw") => {
                    // req <kind> <a0> <status> [value] [extra]; reqw <kind> <a0> <a1> <a2> <a3> <status> [value] [extra]
                    let w = f[0] == "reqw";
                    let (kind, a0) = (num(f[1]) as u32, num(f[2]) as u32);
                    let (a1, a2) = if w { (num(f[3]) as u32, num(f[4]) as u32) } else { (0, 0) };
                    let rest = if w { &f[6..] } else { &f[3..] };
                    let (st, extra) = m.request(kind, a0, a1, a2);
                    assert_eq!(u64::from(st), num(rest[0]), "{name}:{}: status of `{line}`", ln + 1);
                    if let Some(x) = rest.get(2) {
                        assert_eq!(u64::from(extra), num(x), "{name}:{}: extra of `{line}`", ln + 1);
                    }
                    m.checked += 1;
                }
                Some("expectmem") => {
                    let a = num(f[1]);
                    // config-space words (the start acknowledgement) are the firmware's alone
                    if a < 0xf000_0000 {
                        assert_eq!(u64::from(m.word(a)), num(f[2]), "{name}:{}: `{line}`", ln + 1);
                        m.checked += 1;
                    }
                }
                _ => {}
            }
        }
        m.checked
    }

    #[test]
    fn the_model_passes_the_radar_scenario() {
        assert!(run_scenario("scenario_radar.txt") > 100);
    }

    #[test]
    fn the_model_passes_the_probe_scenario() {
        assert!(run_scenario("scenario_probes.txt") > 40);
    }

    #[test]
    fn the_model_passes_the_watchdog_scenario() {
        assert!(run_scenario("scenario_watchdog.txt") > 40);
    }

    #[test]
    fn the_model_passes_the_recorder_scenario() {
        assert!(run_scenario("scenario_recorder.txt") > 300);
    }

    #[test]
    fn the_model_passes_the_idle_scenario() {
        assert!(run_scenario("scenario_idle.txt") >= 8);
    }
}

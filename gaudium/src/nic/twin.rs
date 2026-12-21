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

/// The shape of the radar's data.
#[derive(Clone, Debug)]
pub struct RadarShape {
    /// Kv heads, and elements of one head's row.
    pub nkv: usize,
    pub dh: usize,
    /// Bytes of an element of the queries, and of the keys unless they are `packed`.
    pub elem: usize,
    /// Query heads per kv head.
    pub gq: usize,
    /// The BF16 exponent base, and each head's product exponent.
    pub k_base: i32,
    pub hx: Vec<i32>,
    /// The value of each one-byte code; of packed keys, the place of each channel of a group of 256
    /// in a row of codes; unused for two-byte elements.
    pub lut: Vec<i32>,
    /// Positions one summary may hold.
    pub pos: u64,
    /// The keys are packed 8-bit rows (`dh` signed codes and one BF16 step, element = code x step);
    /// the queries are BF16.
    pub packed: bool,
}

/// A run of one kv head's key elements in device memory: the bytes from channel `chan` of a row on
/// (of packed rows: from byte `chan` on), and of packed rows the step of every row they touch.
#[derive(Clone, Copy, Debug)]
pub struct KeyRun<'a> {
    pub head: usize,
    pub chan: usize,
    pub bytes: &'a [u8],
    pub steps: &'a [u8],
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

    /// Bits the elements are decoded coarser, so that the sum of `pos` of them fits: one for
    /// every doubling of `fw::DEF_CHUNK_POS` positions.
    // TODO(rusty-bends-overhaul): for every pos up to MAX_CHUNK_POS, pos elements of at most
    // 2^(8 + ACC_MAX_SHIFT - coarse), and 2^7 steps of 2^(8 + STEP_MAX_SHIFT - coarse), sum to at
    // most 2^30.
    fn coarse(&self) -> i32 {
        (0..).find(|&c| fw::DEF_CHUNK_POS << c >= self.pos).unwrap_or(0)
    }

    fn value(&self, bytes: &[u8], i: usize) -> (i32, bool) {
        let c = self.coarse();
        if self.elem == 2 {
            dec16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]), self.k_base + c, fw::ACC_MAX_SHIFT - c)
        } else {
            (round_shift(self.lut[bytes[i] as usize], c as u32, (1 << 20) - 1), false)
        }
    }

    /// Where channel `i` of a head's row stands in a summary.
    fn place(&self, i: usize) -> usize {
        if self.packed {
            (i & !255) + self.lut[i & 255] as usize
        } else {
            i
        }
    }

    /// The summary of one chunk from its runs of keys, and how many elements (of packed keys: rows'
    /// steps) saturated.
    pub fn summarise(&self, runs: &[KeyRun]) -> (Summary, u32) {
        let mut acc = vec![0i32; self.nkv * self.dh];
        let mut sat = 0;
        for r in runs {
            let acc = &mut acc[r.head * self.dh..(r.head + 1) * self.dh];
            if self.packed {
                let c = self.coarse();
                let steps: Vec<i32> = r
                    .steps
                    .chunks(2)
                    .map(|s| {
                        let (x, over) = dec16(u16::from_le_bytes([s[0], s[1]]), self.k_base + c, fw::STEP_MAX_SHIFT - c);
                        sat += u32::from(over);
                        x
                    })
                    .collect();
                for (i, &b) in r.bytes.iter().enumerate() {
                    let at = r.chan + i;
                    acc[at % self.dh] += i32::from(b as i8) * steps[at / self.dh];
                }
                continue;
            }
            for i in 0..r.bytes.len() / self.elem {
                let (x, s) = self.value(r.bytes, i);
                acc[(r.chan + i) % self.dh] += x;
                sat += u32::from(s);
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
            // in the order the summaries have their channels in
            let from = q12.len();
            q12.resize(from + self.dh, 0);
            for (i, &x) in a.iter().enumerate() {
                q12[from + self.place(i)] = round_shift(x, ex, fw::X_LIMIT);
            }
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

/// One reading of the patcher: how far a hidden-state row points along a layer's direction (the
/// product of its 12-bit fixed-point values with the direction's signed bytes), and the row's sum
/// of squares / 2^`fw::SR_NORM_SHIFT`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerCell {
    pub dot: i32,
    pub norm: u32,
}

/// The patcher's readings: `out[row][layer]`, and how many hidden elements saturated.
/// `xrows[layer][row]` = one BF16 row of `hidden` elements; `weights` = one direction row of
/// `hidden` signed bytes per layer.
pub fn steer_cells(xrows: &[Vec<&[u8]>], weights: &[i8], hidden: usize, x_base: i32) -> (Vec<Vec<SteerCell>>, u32) {
    let layers = xrows.len();
    let rows = xrows.first().map_or(0, Vec::len);
    let mut out = vec![vec![SteerCell::default(); layers]; rows];
    let mut sat = 0;
    for (l, layer) in xrows.iter().enumerate() {
        let at = v::nc_row_off(l as u64, hidden as u64) as usize;
        let w = &weights[at..at + hidden];
        for (r, x) in layer.iter().enumerate() {
            let (mut dot, mut sq) = (0i32, 0u64);
            for i in 0..hidden {
                let (val, s) = dec16(u16::from_le_bytes([x[2 * i], x[2 * i + 1]]), x_base, fw::X_MAX_SHIFT);
                sat += u32::from(s);
                dot = dot.wrapping_add(val * i32::from(w[i]));
                sq += (val * val) as u64;
            }
            out[r][l] = SteerCell { dot, norm: (sq >> fw::SR_NORM_SHIFT) as u32 };
        }
    }
    (out, sat)
}

/// Is `dose` one the patcher takes (`+-fw::ALPHA_LIMIT`)?
pub fn steer_dose_ok(dose: i32) -> bool {
    (-fw::ALPHA_LIMIT..=fw::ALPHA_LIMIT).contains(&dose)
}

/// The dose rule's numbers (the `NICFW_SC_*` words of a configuration): the trigger product above
/// which the rule fires and below which an armed rule counts its hold down, the dose of an armed
/// rule, the dose step per row (0 = at once), and the hold count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SteerRule {
    pub on: i32,
    pub off: i32,
    pub alpha: i32,
    pub ramp: u32,
    pub hold: u32,
}

impl SteerRule {
    /// The rule of a prompt reading: this one with the reading's threshold for both of its own.
    pub fn with_threshold(self, thr: i32) -> Self {
        Self { on: thr, off: thr, ..self }
    }

    /// Does the firmware take this rule?
    pub fn valid(&self) -> bool {
        self.off <= self.on && steer_dose_ok(self.alpha) && self.ramp <= 2 * fw::ALPHA_LIMIT as u32
    }
}

/// One lane's state on the patcher: its mode, the dose a control request gave, its dose now, the
/// rule's state, and the counts since the lane's request began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SteerLane {
    pub mode: u32,
    pub manual: i32,
    pub alpha: i32,
    pub armed: bool,
    pub left: u32,
    pub fired: u32,
    pub rows: u32,
}

impl SteerLane {
    /// A control request: the lane's mode and dose; `begin` clears the rule's state and the counts.
    // TODO(rusty-bends-overhaul): whatever the mode and the history, the dose a control request
    // leaves is inside +-ALPHA_LIMIT, it is 0 in mode OFF, and `begin` leaves the rule released.
    pub fn ctl(&mut self, rule: &SteerRule, mode: u32, dose: i32, begin: bool) {
        self.mode = mode;
        self.manual = dose;
        if begin {
            self.armed = false;
            self.left = 0;
            self.fired = 0;
            self.rows = 0;
        }
        match mode {
            fw::SM_MANUAL => self.alpha = dose,
            fw::SM_OFF => {
                self.alpha = 0;
                self.armed = false;
                self.left = 0;
            }
            _ => self.alpha = if self.armed { rule.alpha } else { 0 },
        }
    }

    /// One row's trigger product through the rule of a lane in mode AUTO. Returns whether the
    /// row fired the rule.
    // TODO(rusty-bends-overhaul): the dose never leaves the range between 0 and the rule's dose
    // (so it stays inside +-ALPHA_LIMIT), a released rule only moves it toward 0, and an armed
    // rule is released only after `hold` + 1 rows below THR_OFF (never when HOLD_FOREVER).
    pub fn row(&mut self, rule: &SteerRule, d: i32) -> bool {
        let mut fired = false;
        if d > rule.on {
            self.armed = true;
            self.left = rule.hold;
            self.fired += 1;
            fired = true;
        } else if self.armed && d < rule.off {
            if self.left == fw::HOLD_FOREVER {
            } else if self.left != 0 {
                self.left -= 1;
            } else {
                self.armed = false;
            }
        }
        let target = if self.armed { rule.alpha } else { 0 };
        let ramp = rule.ramp as i32;
        if ramp == 0 {
            self.alpha = target;
        } else if self.alpha < target {
            self.alpha = (self.alpha + ramp).min(target);
        } else if self.alpha > target {
            self.alpha = (self.alpha - ramp).max(target);
        }
        fired
    }

    /// The rows of one step request through the lane (`rule`: the request's flag): every row is
    /// counted, and in mode AUTO goes through the rule. Returns how many fired it.
    pub fn step(&mut self, rule: &SteerRule, trigger: &[i32], through_rule: bool) -> u32 {
        let mut fired = 0;
        if through_rule {
            for &d in trigger {
                self.rows += 1;
                if self.mode == fw::SM_AUTO {
                    fired += u32::from(self.row(rule, d));
                }
            }
        }
        fired
    }
}

/// The control table as the patcher keeps it in device memory: `fw::CT_BYTES` of 32-bit words,
/// two slots of doses, one of them live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SteerTable {
    pub words: Vec<u32>,
}

impl SteerTable {
    /// The table a configuration leaves: every dose 0, slot 0 live.
    pub fn new(lanes: u32) -> Self {
        let mut words = vec![0u32; (fw::CT_BYTES / 4) as usize];
        words[fw::CT_MAGIC] = fw::CT_MAGIC_WORD;
        words[fw::CT_LANES] = lanes;
        Self { words }
    }

    /// Every lane's dose into the slot that is not live, which then is the live one. Returns the
    /// table's new epoch.
    pub fn put(&mut self, doses: &[i32]) -> u32 {
        let other = (self.words[fw::CT_LIVE] ^ 1) as usize;
        let epoch = self.words[fw::CT_EPOCH].wrapping_add(1);
        let at = fw::CT_SLOT0 + other * fw::CT_SLOT_WORDS;
        self.words[at + fw::CTS_SEQ] = epoch;
        for l in 0..fw::MAX_STEER_LANES as usize {
            self.words[at + fw::CTS_ALPHA + l] = doses.get(l).copied().unwrap_or(0) as u32;
        }
        self.words[fw::CT_EPOCH] = epoch;
        self.words[fw::CT_LIVE] = other as u32;
        epoch
    }
}

/// What a reader of the control table takes: the live slot's epoch and the dose of each of the
/// table's lanes. `None`: not a table (no magic, a slot number that is none, more lanes than a
/// slot holds, a dose outside the range): such a table is never applied.
// TODO(rusty-bends-overhaul): a reader never indexes outside the `fw::CT_BYTES` of the table
// whatever its words hold, and never returns a dose outside +-ALPHA_LIMIT.
pub fn steer_table_read(words: &[u32]) -> Option<(u32, Vec<i32>)> {
    if words.len() < (fw::CT_BYTES / 4) as usize || words[fw::CT_MAGIC] != fw::CT_MAGIC_WORD {
        return None;
    }
    let (live, lanes) = (words[fw::CT_LIVE] as usize, words[fw::CT_LANES] as usize);
    if live > 1 || lanes == 0 || lanes > fw::MAX_STEER_LANES as usize {
        return None;
    }
    let at = fw::CT_SLOT0 + live * fw::CT_SLOT_WORDS;
    let doses: Vec<i32> = words[at + fw::CTS_ALPHA..at + fw::CTS_ALPHA + lanes].iter().map(|&w| w as i32).collect();
    doses.iter().all(|&d| steer_dose_ok(d)).then_some((words[at + fw::CTS_SEQ], doses))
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
        steer: Option<Steer>,
        observer: Option<(u32, u32, Vec<u64>)>,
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

        fn obs_config(&mut self, mode: u32, layers: u32, rows: u32) -> u32 {
            self.observer = None;
            let (width, alignment) = match mode {
                fw::OBS_ROUTES if rows == 1 => (64, 4),
                fw::OBS_DENSE if (1..=fw::OBS_ROWS).contains(&rows) => (2 * u64::from(fw::OBS_CHANNELS), 32),
                _ => return fw::REFUSED_ARG,
            };
            if !(1..=fw::OBS_LAYERS).contains(&layers) {
                return fw::REFUSED_ARG;
            }
            let mut bases = vec![];
            for i in 0..layers as usize {
                let base = u64::from(self.param(2*i)) | u64::from(self.param(2*i+1)) << 32;
                for r in 0..rows {
                    let at = base.wrapping_add(u64::from(r * fw::OBS_STRIDE));
                    if at % alignment != 0 || !Self::addr_ok(at as u32, (at >> 32) as u32, width) {
                        return fw::REFUSED_ARG;
                    }
                }
                bases.push(base);
            }
            self.observer = Some((mode, rows, bases));
            fw::OK
        }

        fn obs_step(&mut self, rows: u32, first: u32) -> (u32, u32) {
            let Some((mode, max, bases)) = &self.observer else { return (fw::REFUSED_STATE, 0) };
            if !(1..=*max).contains(&rows) || (first != 0 && (first != 1 || rows != 1 || *max < 2)) {
                return (fw::REFUSED_ARG, 0);
            }
            let mut out = vec![];
            let mut bad = 0;
            for &base in bases {
                for r in first..first+rows {
                    let at = WIN0 + (base + u64::from(r * fw::OBS_STRIDE)) % fw::WIN_SPAN;
                    if *mode == fw::OBS_ROUTES {
                        for slot in 0..8 {
                            let a = self.word(at + 4*slot);
                            if !(65536..=65791).contains(&a) || a != self.word(at + 4*slot + 32) { bad += 1; }
                            out.push(a as u8);
                        }
                    } else {
                        let peak = self.bytes(at, 2 * fw::OBS_CHANNELS as usize)
                            .chunks_exact(2).map(|v| u16::from_le_bytes([v[0],v[1]]) & 0x7fff).max().unwrap();
                        out.extend(peak.to_le_bytes());
                    }
                }
            }
            out.resize(out.len().next_multiple_of(4), 0);
            self.put_bytes(DCCM + fw::RESULT_OFF, &out);
            (fw::OK, bad)
        }

        /// One request: `(status, extra)` and the result words it leaves.
        fn request(&mut self, kind: u32, a0: u32, a1: u32, a2: u32, a3: u32) -> (u32, u32) {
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
                    self.steer = None;
                    self.observer = None;
                    (fw::OK, 0)
                }
                fw::REQ_RADAR_CONFIG | fw::REQ_RADAR_CHUNK | fw::REQ_RADAR_SCORE if self.role != fw::ROLE_RADAR => {
                    (fw::REFUSED_ROLE, 0)
                }
                fw::REQ_PROBE_CONFIG | fw::REQ_PROBE_STEP if self.role != fw::ROLE_PROBES => (fw::REFUSED_ROLE, 0),
                fw::REQ_WD_CONFIG | fw::REQ_WD_SCAN if self.role != fw::ROLE_WATCHDOG => (fw::REFUSED_ROLE, 0),
                fw::REQ_OBS_CONFIG | fw::REQ_OBS_STEP if self.role != fw::ROLE_OBSERVER => (fw::REFUSED_ROLE, 0),
                fw::REQ_OBS_CONFIG => (self.obs_config(a0, a1, a2), 0),
                fw::REQ_OBS_STEP => self.obs_step(a0, a1),
                fw::REQ_WD_CONFIG => (self.wd_config(a0, a1), 0),
                fw::REQ_WD_SCAN => self.wd_scan(a0),
                fw::REQ_FR_START | fw::REQ_FR_READ if self.role != fw::ROLE_RECORDER => (fw::REFUSED_ROLE, 0),
                fw::REQ_FR_START => {
                    self.recorder = Some(Recorder::default());
                    (fw::OK, fw::FR_RING as u32)
                }
                fw::REQ_FR_READ => self.fr_read(a0),
                fw::REQ_STEER_CONFIG | fw::REQ_STEER_CTL | fw::REQ_STEER_STEP if self.role != fw::ROLE_PATCHER => (fw::REFUSED_ROLE, 0),
                fw::REQ_STEER_CONFIG => (self.steer_config(), 0),
                fw::REQ_STEER_CTL => self.steer_ctl(a0, a1, a2 as i32, a3),
                fw::REQ_STEER_STEP => self.steer_step(a0, a1, a2, a3),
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
            let pos = if p(fw::RC_CHUNK_POS) == 0 { fw::DEF_CHUNK_POS } else { p(fw::RC_CHUNK_POS) };
            let (packed, group) = (p(fw::RC_PACKED), dh.min(256));
            if pos > fw::MAX_CHUNK_POS || packed > 1 {
                return fw::REFUSED_ARG;
            }
            let placed = |x: &i32| (0..group as i32).contains(x);
            if packed == 1 && (elem != 2 || dh % group != 0 || !lut[..group as usize].iter().all(placed)) {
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
                pos,
                packed: packed == 1,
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
            let words = if shape.packed { fw::RP_WORDS_PACKED } else { fw::RP_WORDS };
            for i in 0..pieces as usize {
                let w = |j| self.param(i * words + j);
                let (n, head, ch) = (u64::from(w(2)), w(3) as usize, w(4) as usize);
                let most = shape.pos * shape.dh as u64;
                if head >= shape.nkv || ch >= shape.dh || n == 0 || n > most {
                    return (fw::REFUSED_ARG, 0);
                }
                count[head] += n;
                if count[head] > most {
                    return (fw::REFUSED_ARG, 0);
                }
                list.push((w(0), w(1), n, head, ch, w(5), w(6)));
            }
            let mut data = Vec::new();
            for &(lo, hi, n, head, ch, slo, shi) in &list {
                let bytes = if shape.packed { n } else { n * shape.elem as u64 };
                let rows = if shape.packed { (ch as u64 + n).div_ceil(shape.dh as u64) } else { 0 };
                if !Self::addr_ok(lo, hi, bytes) || (shape.packed && !Self::addr_ok(slo, shi, 2 * rows)) {
                    return (fw::REFUSED_ARG, 0);
                }
                let at = |lo: u32, n: u64| self.bytes(WIN0 + u64::from(lo) % fw::WIN_SPAN, n as usize);
                data.push((head, ch, at(lo, bytes), at(slo, 2 * rows)));
            }
            let runs: Vec<KeyRun> = data.iter().map(|(head, chan, bytes, steps)| KeyRun { head: *head, chan: *chan, bytes, steps }).collect();
            let (s, sat) = shape.summarise(&runs);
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

    /// The patcher's configuration and state: layers, hidden, x base, trigger layer, the rule,
    /// lanes, the buffer's address in the model's memory, each lane, the control table.
    struct Steer {
        layers: usize,
        hidden: usize,
        x_base: i32,
        trigger: usize,
        rule: SteerRule,
        lanes: usize,
        /// The thresholds of the prompt readings.
        reads: Vec<i32>,
        buf: u64,
        lane: Vec<SteerLane>,
        table: SteerTable,
    }

    impl Machine {
        fn steer_table_out(&mut self) {
            let Some(s) = self.steer.as_ref() else { return };
            let (buf, words) = (s.buf, s.table.words.clone());
            for (i, w) in words.into_iter().enumerate() {
                self.mem.insert(buf + 4 * i as u64, w);
            }
        }

        fn steer_put(&mut self) -> u32 {
            let s = self.steer.as_mut().unwrap();
            let doses: Vec<i32> = s.lane.iter().map(|l| l.alpha).collect();
            let epoch = s.table.put(&doses);
            self.steer_table_out();
            epoch
        }

        fn steer_config(&mut self) -> u32 {
            self.steer = None;
            let p = |i| u64::from(self.param(i));
            let (layers, hidden, bytes, lanes) = (p(fw::SC_LAYERS), p(fw::SC_HIDDEN), p(fw::SC_BUF_BYTES), p(fw::SC_LANES));
            if layers == 0 || layers > fw::MAX_STEER_LAYERS || hidden == 0 || hidden > fw::MAX_HIDDEN {
                return fw::REFUSED_ARG;
            }
            let reads = p(fw::SC_READS);
            if p(fw::SC_X_BASE) > 255 || p(fw::SC_TRIGGER) >= layers || lanes == 0 || lanes > fw::MAX_STEER_LANES || reads > fw::MAX_STEER_READS {
                return fw::REFUSED_ARG;
            }
            let rule = SteerRule {
                on: self.param(fw::SC_THR_ON) as i32,
                off: self.param(fw::SC_THR_OFF) as i32,
                alpha: self.param(fw::SC_ALPHA) as i32,
                ramp: self.param(fw::SC_RAMP),
                hold: self.param(fw::SC_HOLD),
            };
            let need = fw::CT_BYTES + (layers + reads) * hidden;
            let (lo, hi) = (self.param(fw::SC_BUF_LO), self.param(fw::SC_BUF_HI));
            if !rule.valid() || bytes < need || lo & 3 != 0 || !Self::addr_ok(lo, hi, need) {
                return fw::REFUSED_ARG;
            }
            self.steer = Some(Steer {
                layers: layers as usize,
                hidden: hidden as usize,
                x_base: p(fw::SC_X_BASE) as i32,
                trigger: p(fw::SC_TRIGGER) as usize,
                rule,
                lanes: lanes as usize,
                reads: (0..reads as usize).map(|i| self.param(fw::SC_READ_THR + i) as i32).collect(),
                buf: WIN1 + u64::from(lo) % fw::WIN_SPAN,
                lane: vec![SteerLane::default(); fw::MAX_STEER_LANES as usize],
                table: SteerTable::new(lanes as u32),
            });
            self.steer_table_out();
            fw::OK
        }

        fn steer_ctl(&mut self, lane: u32, mode: u32, dose: i32, flags: u32) -> (u32, u32) {
            let Some(s) = self.steer.as_mut() else {
                return (fw::REFUSED_STATE, 0);
            };
            if mode > fw::SM_AUTO || !steer_dose_ok(dose) || flags > fw::SF_BEGIN {
                return (fw::REFUSED_ARG, 0);
            }
            let range = if lane == fw::LANE_ALL {
                0..s.lanes
            } else if (lane as usize) < s.lanes {
                lane as usize..lane as usize + 1
            } else {
                return (fw::REFUSED_ARG, 0);
            };
            let rule = s.rule;
            for l in &mut s.lane[range] {
                l.ctl(&rule, mode, dose, flags & fw::SF_BEGIN != 0);
            }
            (fw::OK, self.steer_put())
        }

        fn steer_step(&mut self, rows: u32, stride: u32, lane: u32, flags: u32) -> (u32, u32) {
            let Some(s) = self.steer.as_ref() else {
                return (fw::REFUSED_STATE, 0);
            };
            let (mut layers, hidden, x_base, mut trigger, mut rule, buf) = (s.layers, s.hidden, s.x_base, s.trigger, s.rule, s.buf);
            let read = (flags >> fw::SF_READ_SHIFT) as usize;
            let flags = flags & ((1 << fw::SF_READ_SHIFT) - 1);
            if rows == 0 || u64::from(rows) > fw::MAX_ROWS || lane as usize >= s.lanes || flags > fw::SF_RULE || read > s.reads.len() {
                return (fw::REFUSED_ARG, 0);
            }
            // a prompt reading: its direction row and threshold in place of the layers'
            let mut first = 0;
            if read > 0 {
                rule = rule.with_threshold(s.reads[read - 1]);
                (first, layers, trigger) = (layers + read - 1, 1, 0);
            }
            if stride & 1 != 0 || ((stride / 2) as usize) < hidden || u64::from(stride) > 4 * fw::MAX_HIDDEN {
                return (fw::REFUSED_ARG, 0);
            }
            if rows as usize * layers * fw::SR_CELL_WORDS > fw::RESULT_WORDS as usize - fw::SR_HEAD {
                return (fw::REFUSED_ARG, 0);
            }
            let list: Vec<u64> = (0..rows as usize).map(|r| u64::from(self.param(fw::SS_ROWS + r))).collect();
            if list.iter().any(|&t| t >= fw::MAX_STEP_ROWS) {
                return (fw::REFUSED_ARG, 0);
            }
            let top = *list.iter().max().unwrap();
            let mut data: Vec<Vec<Vec<u8>>> = Vec::new();
            for l in 0..layers {
                let (lo, hi) = (self.param(fw::SS_TAPS + 2 * l), self.param(fw::SS_TAPS + 2 * l + 1));
                if !Self::addr_ok(lo, hi, top * u64::from(stride) + hidden as u64 * 2) {
                    return (fw::REFUSED_ARG, 0);
                }
                let tap = WIN0 + u64::from(lo) % fw::WIN_SPAN;
                data.push(list.iter().map(|&t| self.bytes(tap + v::nc_row_off(t, u64::from(stride)), hidden * 2)).collect());
            }
            let xr: Vec<Vec<&[u8]>> = data.iter().map(|l| l.iter().map(Vec::as_slice).collect()).collect();
            let w: Vec<i8> = self.bytes(buf + fw::CT_BYTES + (first * hidden) as u64, layers * hidden).iter().map(|&b| b as i8).collect();
            let (cells, sat) = steer_cells(&xr, &w, hidden, x_base);
            let trig: Vec<i32> = cells.iter().map(|row| row[trigger].dot).collect();
            let s = self.steer.as_mut().unwrap();
            let ln = &mut s.lane[lane as usize];
            let before = ln.alpha;
            let fired = ln.step(&rule, &trig, flags & fw::SF_RULE != 0);
            let ln = *ln;
            if ln.alpha != before {
                self.steer_put();
            }
            let epoch = self.steer.as_ref().unwrap().table.words[fw::CT_EPOCH];
            let head = [before as u32, ln.alpha as u32, u32::from(ln.armed), fired, ln.fired, ln.rows, epoch, 0];
            let res = DCCM + fw::RESULT_OFF;
            for (i, w) in head.into_iter().enumerate() {
                self.mem.insert(res + 4 * i as u64, w);
            }
            for (r, row) in cells.iter().enumerate() {
                for (l, c) in row.iter().enumerate() {
                    let at = res + 4 * (fw::SR_HEAD + (r * layers + l) * fw::SR_CELL_WORDS) as u64;
                    self.mem.insert(at, c.dot as u32);
                    self.mem.insert(at + 4, c.norm);
                }
            }
            (fw::OK, sat)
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
        let mut m = Machine { mem: BTreeMap::new(), radar: None, probes: None, watchdog: None, recorder: None, steer: None, observer: None, role: fw::ROLE_IDLE, checked: 0 };
        for (ln, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.first().copied() {
                Some("aux") if num(f[1]) == 0x8000_0114 => {
                    m.role = match num(f[2]) as u32 {
                        fw::ARC_RADAR => fw::ROLE_RADAR,
                        fw::ARC_PROBES => fw::ROLE_PROBES,
                        fw::ARC_WATCHDOG => fw::ROLE_WATCHDOG,
                        fw::ARC_RECORDER => fw::ROLE_RECORDER,
                        fw::ARC_PATCHER => fw::ROLE_PATCHER,
                        fw::ARC_OBSERVER => fw::ROLE_OBSERVER,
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
                    let (a1, a2, a3) = if w { (num(f[3]) as u32, num(f[4]) as u32, num(f[5]) as u32) } else { (0, 0, 0) };
                    let rest = if w { &f[6..] } else { &f[3..] };
                    let (st, extra) = m.request(kind, a0, a1, a2, a3);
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
    fn the_model_passes_the_patcher_scenario() {
        assert!(run_scenario("scenario_patcher.txt") > 2000);
    }

    #[test]
    fn the_model_passes_the_idle_scenario() {
        assert!(run_scenario("scenario_idle.txt") >= 11);
    }

    #[test]
    fn observer_scenario() {
        assert!(run_scenario("scenario_observer.txt") >= 30);
    }

    #[test]
    fn the_dose_rule_fires_ramps_holds_and_releases() {
        let rule = SteerRule { on: 100, off: 50, alpha: 230, ramp: 100, hold: 1 };
        assert!(rule.valid());
        let mut l = SteerLane::default();
        l.ctl(&rule, fw::SM_AUTO, 0, true);
        // below the threshold nothing happens; between the two an armed rule stays as it is
        assert!(!l.row(&rule, 100) && l.alpha == 0 && !l.armed);
        assert!(l.row(&rule, 101) && l.alpha == 100 && l.armed && l.left == 1);
        assert!(!l.row(&rule, 75) && l.alpha == 200 && l.left == 1);
        // below THR_OFF: the hold count, then the release; the dose reaches the rule's and not more
        assert!(!l.row(&rule, 49) && l.alpha == 230 && l.armed && l.left == 0);
        assert!(!l.row(&rule, 49) && l.alpha == 130 && !l.armed);
        assert!(!l.row(&rule, 49) && l.alpha == 30);
        assert!(!l.row(&rule, 49) && l.alpha == 0);
        assert!(!l.row(&rule, 49) && l.alpha == 0);
        assert_eq!((l.fired, l.rows), (1, 0)); // rows are counted by `step`
        // a negative dose ramps the other way and stops at it
        let neg = SteerRule { alpha: -150, ..rule };
        let mut l = SteerLane::default();
        l.ctl(&neg, fw::SM_AUTO, 0, true);
        l.row(&neg, 1000);
        l.row(&neg, 1000);
        assert_eq!(l.alpha, -150);
        // a latch: at once, and never released
        let latch = SteerRule { ramp: 0, hold: fw::HOLD_FOREVER, ..rule };
        let mut l = SteerLane::default();
        l.ctl(&latch, fw::SM_AUTO, 0, true);
        assert_eq!(l.step(&latch, &[0, 500, 0, 0, 0, 0], true), 1);
        assert!(l.armed && l.alpha == 230 && l.rows == 6 && l.left == fw::HOLD_FOREVER);
        // a new request of the lane starts released; off and manual do not run the rule
        l.ctl(&latch, fw::SM_AUTO, 0, true);
        assert!(!l.armed && l.alpha == 0 && l.fired == 0 && l.rows == 0);
        l.ctl(&latch, fw::SM_MANUAL, -128, false);
        assert_eq!(l.step(&latch, &[500, 500], true), 0);
        assert!(l.alpha == -128 && l.rows == 2 && !l.armed);
        l.ctl(&latch, fw::SM_OFF, 77, false);
        assert_eq!(l.alpha, 0);
        // rows that only are read leave the lane alone
        let before = l;
        assert_eq!(l.step(&latch, &[500], false), 0);
        assert_eq!(l, before);
    }

    #[test]
    fn the_dose_never_leaves_the_range_of_the_rule() {
        // every rule of a small grid, over a pseudo-random walk of trigger products
        let mut x = 0x2545_f491u32;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for alpha in [-fw::ALPHA_LIMIT, -77, 0, 1, 230, fw::ALPHA_LIMIT] {
            for ramp in [0u32, 1, 100, 2 * fw::ALPHA_LIMIT as u32] {
                for hold in [0u32, 1, 3, fw::HOLD_FOREVER] {
                    let rule = SteerRule { on: 10, off: -10, alpha, ramp, hold };
                    assert!(rule.valid());
                    let mut l = SteerLane::default();
                    l.ctl(&rule, fw::SM_AUTO, 0, true);
                    for _ in 0..400 {
                        l.row(&rule, (next() % 61) as i32 - 30);
                        assert!((alpha.min(0)..=alpha.max(0)).contains(&l.alpha), "{rule:?} {l:?}");
                        assert!(steer_dose_ok(l.alpha));
                        assert!(l.armed || hold != fw::HOLD_FOREVER || l.fired == 0);
                    }
                }
            }
        }
        assert!(!SteerRule { on: 0, off: 1, alpha: 0, ramp: 0, hold: 0 }.valid());
        assert!(!SteerRule { on: 0, off: 0, alpha: fw::ALPHA_LIMIT + 1, ramp: 0, hold: 0 }.valid());
        assert!(!SteerRule { on: 0, off: 0, alpha: 0, ramp: 2 * fw::ALPHA_LIMIT as u32 + 1, hold: 0 }.valid());
    }

    #[test]
    fn a_reader_of_the_control_table_takes_the_live_slot_or_nothing() {
        let mut t = SteerTable::new(3);
        assert_eq!(steer_table_read(&t.words), Some((0, vec![0, 0, 0])));
        assert_eq!(t.put(&[10, -20, 30, 999]), 1);
        assert_eq!(t.words[fw::CT_LIVE], 1);
        assert_eq!(steer_table_read(&t.words), Some((1, vec![10, -20, 30])));
        // the slot that is not live still holds the doses before: a reader that took LIVE before
        // the update reads a whole slot
        let mut old = t.words.clone();
        old[fw::CT_LIVE] = 0;
        assert_eq!(steer_table_read(&old), Some((0, vec![0, 0, 0])));
        assert_eq!(t.put(&[1, 2, 3]), 2);
        assert_eq!(steer_table_read(&t.words), Some((2, vec![1, 2, 3])));
        // not a table: nothing
        let mut bad = t.words.clone();
        bad[fw::CT_MAGIC] = 0;
        assert_eq!(steer_table_read(&bad), None);
        for (word, val) in [(fw::CT_LIVE, 2), (fw::CT_LANES, 0), (fw::CT_LANES, 17), (fw::CT_SLOT0 + fw::CTS_ALPHA, 1025)] {
            let mut bad = t.words.clone();
            bad[word] = val;
            assert_eq!(steer_table_read(&bad), None, "word {word}");
        }
        assert_eq!(steer_table_read(&t.words[..40]), None);
    }

    #[test]
    fn a_reading_is_the_product_and_the_sum_of_squares() {
        // two layers of one row each: 1.0 and -2.0 at base 127 are 0x80 and -0x100
        let row: Vec<u8> = [0x3f80u16, 0xc000, 0x0000, 0x3f80].iter().flat_map(|c| c.to_le_bytes()).collect();
        let w: Vec<i8> = vec![1, 1, 1, 1, 2, -3, 127, 0];
        let (cells, sat) = steer_cells(&[vec![row.as_slice()], vec![row.as_slice()]], &w, 4, 127);
        assert_eq!(sat, 0);
        assert_eq!(cells[0][0], SteerCell { dot: 0x80 - 0x100 + 0x80, norm: (2 * 0x80 * 0x80 + 0x100 * 0x100) >> 4 });
        assert_eq!(cells[0][1].dot, 2 * 0x80 + 3 * 0x100);
        assert_eq!(cells[0][1].norm, cells[0][0].norm);
    }
}

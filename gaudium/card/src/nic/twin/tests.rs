//! Tests of the integer model of the NIC firmware.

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
    let path = format!("{}/../../firmware/nic-core/check/{name}", env!("CARGO_MANIFEST_DIR"));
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

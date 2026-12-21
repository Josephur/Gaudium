//! The requests the engine sends a NIC core: their parameter words, and the cutting of a run of
//! device memory into pieces that each lie inside one of the core's address windows.
//!
//! Where a piece ends is the verified `nc_piece_len` (never past the run, never past the
//! window's end, never empty while bytes are left); where a row of a buffer starts is
//! `nc_row_off`. The firmware checks every address and length again before it reads.

use std::time::Duration;

use super::cores::{Ack, CoreLink};
use super::layout as fw;
use super::twin::{RadarShape, SteerCell, SteerRule};
use crate::verified as v;

/// How long a core gets for one request before it counts as gone.
pub const TIMEOUT: Duration = Duration::from_millis(1500);

/// Is `[addr, addr + len)` in the range the runtime hands out for device memory (what the
/// firmware accepts)? The engine never names another address to a core.
pub fn in_device_range(addr: u64, len: u64) -> bool {
    let end = match addr.checked_add(len) {
        Some(e) if len > 0 => e - 1,
        _ => return false,
    };
    let ok = |a: u64| ((a >> 32) as u32) & fw::WIN_MSB_MASK == fw::WIN_MSB_BITS;
    ok(addr) && ok(end)
}

fn halves(addr: u64) -> [u32; 2] {
    [addr as u32, (addr >> 32) as u32]
}

/// One piece of a chunk: `elems` elements at `addr` of kv head `head`, the first being channel
/// `chan` of a row (byte `chan`, when the rows are packed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub addr: u64,
    pub elems: u64,
    pub head: u64,
    pub chan: u64,
    /// Where the steps of the rows it touches are, when the rows are packed.
    pub steps: Option<u64>,
}

/// Cuts `bytes` bytes of kv head `head` at `addr` (whole rows of `dh` elements of `elem` bytes,
/// starting at channel 0) into pieces that each lie inside one address window. `None`: the run
/// is not made of whole elements, or a piece would split one.
pub fn pieces(addr: u64, bytes: u64, head: u64, dh: u64, elem: u64) -> Option<Vec<Piece>> {
    if elem == 0 || dh == 0 || bytes % elem != 0 {
        return None;
    }
    let (mut at, mut left, mut chan, mut out) = (addr, bytes, 0u64, Vec::new());
    while left > 0 {
        let n = v::nc_piece_len(at, left, fw::WIN_SPAN);
        if n == 0 || n % elem != 0 {
            return None;
        }
        out.push(Piece { addr: at, elems: n / elem, head, chan, steps: None });
        chan = (chan + n / elem) % dh;
        at += n;
        left -= n;
    }
    Some(out)
}

/// The same for `rows` packed rows of kv head `head` (`dh` codes each at `codes`, a BF16 step each
/// at `steps`): the codes of a piece lie inside one window, and so do the steps of the rows it
/// touches. `None`: a window would end inside a step.
// TODO(rusty-bends-overhaul): the pieces hold every code of the run once and in order, none is
// empty, and the steps a piece names are those of its own rows.
pub fn packed_pieces(codes: u64, steps: u64, rows: u64, head: u64, dh: u64) -> Option<Vec<Piece>> {
    if dh == 0 || steps % 2 != 0 {
        return None;
    }
    let bytes = v::nc_rows_bytes(rows, dh);
    let (mut done, mut out) = (0u64, Vec::new());
    while done < bytes {
        let (row, chan) = (done / dh, done % dh);
        let at = steps + v::nc_row_off(row, 2);
        // the rows whose steps lie before the window of the steps ends
        let near = v::nc_piece_len(at, v::nc_rows_bytes(rows - row, 2), fw::WIN_SPAN) / 2;
        let n = v::nc_piece_len(codes + done, v::nc_rows_bytes(near, dh) - chan, fw::WIN_SPAN);
        out.push(Piece { addr: codes + done, elems: n, head, chan, steps: Some(at) });
        done += n;
    }
    Some(out)
}

/// The radar's configuration: the shape of its data and its summary buffer.
#[derive(Debug, Clone)]
pub struct RadarSetup {
    pub shape: RadarShape,
    /// Summaries the buffer holds.
    pub cap: u64,
    pub sum_addr: u64,
}

impl RadarSetup {
    /// Bytes of the summary buffer.
    pub fn sum_bytes(&self) -> u64 {
        v::nc_rows_bytes(self.cap, self.shape.row_bytes())
    }

    pub fn config_words(&self) -> Vec<u32> {
        let s = &self.shape;
        let mut p = vec![0u32; fw::RC_LUT + 256];
        let [lo, hi] = halves(self.sum_addr);
        p[fw::RC_SUM_LO] = lo;
        p[fw::RC_SUM_HI] = hi;
        p[fw::RC_SUM_BYTES] = self.sum_bytes() as u32;
        p[fw::RC_NKV] = s.nkv as u32;
        p[fw::RC_DH] = s.dh as u32;
        p[fw::RC_ELEM_BYTES] = s.elem as u32;
        p[fw::RC_CHUNK_CAP] = self.cap as u32;
        p[fw::RC_K_BASE] = s.k_base as u32;
        p[fw::RC_GQ] = s.gq as u32;
        p[fw::RC_CHUNK_POS] = s.pos as u32;
        p[fw::RC_PACKED] = u32::from(s.packed);
        for (g, &h) in s.hx.iter().enumerate() {
            p[fw::RC_HX + g] = h as u32;
        }
        for (i, &x) in s.lut.iter().take(256).enumerate() {
            p[fw::RC_LUT + i] = x as u32;
        }
        p
    }

    pub fn configure(&self, core: &mut CoreLink) -> Result<Ack, String> {
        core.request(fw::REQ_RADAR_CONFIG, [0; 4], &self.config_words(), TIMEOUT)
    }
}

/// Summarises one chunk from its pieces; the answer's `extra` is the elements that saturated.
pub fn radar_chunk(core: &mut CoreLink, chunk: u64, pieces: &[Piece]) -> Result<Ack, String> {
    let mut p = Vec::with_capacity(pieces.len() * fw::RP_WORDS_PACKED);
    for q in pieces {
        let [lo, hi] = halves(q.addr);
        p.extend([lo, hi, q.elems as u32, q.head as u32, q.chan as u32]);
        p.extend(q.steps.map(halves).into_iter().flatten());
    }
    core.request(fw::REQ_RADAR_CHUNK, [chunk as u32, pieces.len() as u32, 0, 0], &p, TIMEOUT)
}

/// Scores the first `chunks` chunks against the step rows `rows` of the query block at
/// `qb_addr` (`trows` rows per query head): the scores, and the exponent they share.
pub fn radar_score(
    core: &mut CoreLink,
    qb_addr: u64,
    trows: u64,
    rows: &[u32],
    chunks: u64,
) -> Result<(Vec<i32>, i32, Ack), String> {
    let [lo, hi] = halves(qb_addr);
    let mut p = vec![lo, hi];
    p.extend_from_slice(rows);
    let ack = core.request(fw::REQ_RADAR_SCORE, [chunks as u32, rows.len() as u32, trows as u32, 0], &p, TIMEOUT)?;
    let scores = core.results(chunks as usize).into_iter().map(|w| w as i32).collect();
    Ok((scores, ack.extra as i32, ack))
}

/// The probes' configuration: `probes` weight rows of `hidden` signed bytes at `w_addr`, and
/// the BF16 exponent base of the hidden states.
#[derive(Debug, Clone, Copy)]
pub struct ProbeSetup {
    pub probes: u64,
    pub hidden: u64,
    pub x_base: i32,
    pub w_addr: u64,
}

impl ProbeSetup {
    pub fn w_bytes(&self) -> u64 {
        v::nc_rows_bytes(self.probes, self.hidden)
    }

    pub fn configure(&self, core: &mut CoreLink) -> Result<Ack, String> {
        let [lo, hi] = halves(self.w_addr);
        let p = [lo, hi, self.w_bytes() as u32, self.probes as u32, self.hidden as u32, self.x_base as u32];
        core.request(fw::REQ_PROBE_CONFIG, [0; 4], &p, TIMEOUT)
    }

    /// The products of every weight row with the hidden-state rows `rows` of the buffer at
    /// `tap_addr` (rows `stride` bytes apart): `out[row][probe]`.
    pub fn step(&self, core: &mut CoreLink, tap_addr: u64, stride: u64, rows: &[u32]) -> Result<(Vec<Vec<i32>>, Ack), String> {
        if !v::nc_count_fits(rows.len() as u64, self.probes, fw::RESULT_WORDS) {
            return Err(format!("{} rows of {} products do not fit the result area", rows.len(), self.probes));
        }
        let [lo, hi] = halves(tap_addr);
        let mut p = vec![lo, hi];
        p.extend_from_slice(rows);
        let ack = core.request(fw::REQ_PROBE_STEP, [rows.len() as u32, stride as u32, 0, 0], &p, TIMEOUT)?;
        let words = core.results(rows.len() * self.probes as usize);
        let out = words
            .chunks(self.probes as usize)
            .map(|r| r.iter().map(|&w| w as i32).collect())
            .collect();
        Ok((out, ack))
    }
}

/// The patcher's configuration: `layers` direction rows of `hidden` signed bytes after the
/// control table in the buffer at `buf_addr`, the BF16 exponent base of the hidden states, which
/// of the layers drives the dose rule, the rule, and the lanes with a dose of their own. `reads`
/// prompt readings follow the layers in the buffer, a direction row each, with a threshold of
/// their own (`read_thr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SteerSetup {
    pub layers: u64,
    pub hidden: u64,
    pub x_base: i32,
    pub trigger: u64,
    pub rule: SteerRule,
    pub lanes: u64,
    pub reads: u64,
    pub read_thr: [i32; fw::MAX_STEER_READS as usize],
    pub buf_addr: u64,
}

/// What one step request of the patcher gave: the lane's dose before and after the rows, the
/// rule's state, the rows that fired it (of this request, and since the lane's request began, with
/// the rows the rule saw), the control table's epoch, and the readings `cells[row][layer]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerStep {
    pub alpha_in: i32,
    pub alpha_out: i32,
    pub armed: bool,
    pub fired: u32,
    pub fired_all: u32,
    pub rows_all: u32,
    pub epoch: u32,
    pub cells: Vec<Vec<SteerCell>>,
}

/// Bytes of the patcher's buffer for `rows` directions of `hidden` values (one per layer, then
/// one per prompt reading): the control table, then the direction rows.
pub fn steer_buf_bytes(rows: u64, hidden: u64) -> u64 {
    fw::CT_BYTES + v::nc_rows_bytes(rows, hidden)
}

/// Rows one step request may name for a patch of `layers` layers: the request's row limit, and
/// what the result area holds after the head (two words per row and layer). 0: no row fits.
// TODO(rusty-bends-overhaul): for every layer count, SR_HEAD + rows * layers * SR_CELL_WORDS
// stays inside RESULT_WORDS, and rows never exceeds MAX_ROWS.
pub fn steer_rows_per_request(layers: u64) -> usize {
    let cell = layers.max(1) * fw::SR_CELL_WORDS as u64;
    ((fw::RESULT_WORDS - fw::SR_HEAD as u64) / cell).min(fw::MAX_ROWS) as usize
}

impl SteerSetup {
    pub fn buf_bytes(&self) -> u64 {
        steer_buf_bytes(self.layers + self.reads, self.hidden)
    }

    /// Does the firmware take this configuration (its own checks, made before anything is sent)?
    pub fn valid(&self) -> bool {
        (1..=fw::MAX_STEER_LAYERS).contains(&self.layers)
            && (1..=fw::MAX_HIDDEN).contains(&self.hidden)
            && (0..=255).contains(&self.x_base)
            && self.trigger < self.layers
            && (1..=fw::MAX_STEER_LANES).contains(&self.lanes)
            && self.reads <= fw::MAX_STEER_READS
            && self.rule.valid()
            && self.buf_addr % 4 == 0
    }

    pub fn config_words(&self) -> Vec<u32> {
        let mut p = vec![0u32; fw::SC_READ_THR + fw::MAX_STEER_READS as usize];
        let [lo, hi] = halves(self.buf_addr);
        p[fw::SC_BUF_LO] = lo;
        p[fw::SC_BUF_HI] = hi;
        p[fw::SC_BUF_BYTES] = self.buf_bytes() as u32;
        p[fw::SC_LAYERS] = self.layers as u32;
        p[fw::SC_HIDDEN] = self.hidden as u32;
        p[fw::SC_X_BASE] = self.x_base as u32;
        p[fw::SC_TRIGGER] = self.trigger as u32;
        p[fw::SC_THR_ON] = self.rule.on as u32;
        p[fw::SC_THR_OFF] = self.rule.off as u32;
        p[fw::SC_ALPHA] = self.rule.alpha as u32;
        p[fw::SC_RAMP] = self.rule.ramp;
        p[fw::SC_HOLD] = self.rule.hold;
        p[fw::SC_LANES] = self.lanes as u32;
        p[fw::SC_READS] = self.reads as u32;
        for (i, &thr) in self.read_thr.iter().take(self.reads as usize).enumerate() {
            p[fw::SC_READ_THR + i] = thr as u32;
        }
        p
    }

    /// Gives the core its configuration: it clears the control table (every dose 0) and every
    /// lane's state.
    pub fn configure(&self, core: &mut CoreLink) -> Result<Ack, String> {
        if !self.valid() {
            return Err("the steering configuration is not one the firmware takes".into());
        }
        core.request(fw::REQ_STEER_CONFIG, [0; 4], &self.config_words(), TIMEOUT)
    }

    /// Sets the mode and dose of `lane` (`None`: of every lane); `begin`: a request begins on it.
    /// The answer's `extra` is the control table's epoch after the update.
    pub fn ctl(&self, core: &mut CoreLink, lane: Option<u32>, mode: u32, dose: i32, begin: bool) -> Result<Ack, String> {
        let flags = if begin { fw::SF_BEGIN } else { 0 };
        core.request(fw::REQ_STEER_CTL, [lane.unwrap_or(fw::LANE_ALL), mode, dose as u32, flags], &[], TIMEOUT)
    }

    /// The readings of the rows `rows` of each layer's output buffer (`taps`: one address per
    /// layer, in the order of the direction rows; rows `stride` bytes apart) for `lane`;
    /// `through_rule`: the rows drive the lane's dose rule.
    pub fn step(&self, core: &mut CoreLink, taps: &[u64], stride: u64, rows: &[u32], lane: u32, through_rule: bool) -> Result<(SteerStep, Ack), String> {
        if taps.len() as u64 != self.layers {
            return Err(format!("{} buffers for a patch of {} layers", taps.len(), self.layers));
        }
        Self::rows(core, taps, stride, rows, lane, if through_rule { fw::SF_RULE } else { 0 })
    }

    /// The prompt reading `read` of one row of `hidden` values at `addr` for `lane`, through the
    /// lane's rule with the reading's threshold. The answer has one cell.
    pub fn read(&self, core: &mut CoreLink, read: u64, addr: u64, stride: u64, lane: u32) -> Result<(SteerStep, Ack), String> {
        if read >= self.reads {
            return Err(format!("prompt reading {read} of a patch with {}", self.reads));
        }
        Self::rows(core, &[addr], stride, &[0], lane, fw::SF_RULE | ((read as u32 + 1) << fw::SF_READ_SHIFT))
    }

    /// One `STEER_STEP`: a cell per row and buffer.
    fn rows(core: &mut CoreLink, taps: &[u64], stride: u64, rows: &[u32], lane: u32, flags: u32) -> Result<(SteerStep, Ack), String> {
        let layers = taps.len();
        if rows.is_empty() || rows.len() > steer_rows_per_request(layers as u64) {
            return Err(format!("{} rows of {layers} readings do not fit one request", rows.len()));
        }
        let mut p = vec![0u32; fw::SS_ROWS];
        for (l, &a) in taps.iter().enumerate() {
            let [lo, hi] = halves(a);
            p[fw::SS_TAPS + 2 * l] = lo;
            p[fw::SS_TAPS + 2 * l + 1] = hi;
        }
        p.extend_from_slice(rows);
        let ack = core.request(fw::REQ_STEER_STEP, [rows.len() as u32, stride as u32, lane, flags], &p, TIMEOUT)?;
        let n = fw::SR_HEAD + rows.len() * layers * fw::SR_CELL_WORDS;
        let w = core.results(n);
        if w.len() < n {
            return Err("the patcher's answer does not fit the result area".into());
        }
        let cells = w[fw::SR_HEAD..]
            .chunks(layers * fw::SR_CELL_WORDS)
            .map(|row| row.chunks(fw::SR_CELL_WORDS).map(|c| SteerCell { dot: c[0] as i32, norm: c[1] }).collect())
            .collect();
        let step = SteerStep {
            alpha_in: w[fw::SR_ALPHA_IN] as i32,
            alpha_out: w[fw::SR_ALPHA_OUT] as i32,
            armed: w[fw::SR_ARMED] != 0,
            fired: w[fw::SR_FIRED],
            fired_all: w[fw::SR_FIRED_ALL],
            rows_all: w[fw::SR_ROWS_ALL],
            epoch: w[fw::SR_EPOCH],
            cells,
        };
        Ok((step, ack))
    }
}

/// The watchdog's configuration: rows of `elems` BF16 elements, `stride` bytes apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchdogSetup {
    pub elems: u64,
    pub stride: u64,
}

/// What one scan found: the non-finite elements of the rows named, and the first one's row (as
/// named), element and bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanFound {
    pub bad: u32,
    pub first: Option<(u32, u32, u16)>,
}

impl WatchdogSetup {
    pub fn configure(&self, core: &mut CoreLink) -> Result<Ack, String> {
        core.request(fw::REQ_WD_CONFIG, [self.elems as u32, self.stride as u32, 0, 0], &[], TIMEOUT)
    }

    /// Scans the rows `rows` of the buffer at `addr` for non-finite elements.
    pub fn scan(&self, core: &mut CoreLink, addr: u64, rows: &[u32]) -> Result<(ScanFound, Ack), String> {
        let [lo, hi] = halves(addr);
        let mut p = vec![lo, hi];
        p.extend_from_slice(rows);
        let ack = core.request(fw::REQ_WD_SCAN, [rows.len() as u32, 0, 0, 0], &p, TIMEOUT)?;
        let r = core.results(fw::WR_BITS + 1);
        let first = (r[fw::WR_BAD] > 0 && r[fw::WR_ROW] != fw::WR_NONE).then(|| (r[fw::WR_ROW], r[fw::WR_ELEM], r[fw::WR_BITS] as u16));
        Ok((ScanFound { bad: r[fw::WR_BAD], first }, ack))
    }
}

/// One record of the flight recorder's core (`fw::FRR_*` words).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrRecord {
    pub seq: u32,
    pub set: u32,
    pub t_start: u32,
    pub t_last: u32,
    pub t_reset: u32,
    pub t_done: u32,
    pub mme: u32,
    pub tpc: u32,
    pub edma: u32,
    pub samples: u32,
    pub flags: u32,
    pub marks: Vec<u32>,
}

impl FrRecord {
    pub fn from_words(w: &[u32]) -> Self {
        Self {
            seq: w[fw::FRR_SEQ],
            set: w[fw::FRR_SET],
            t_start: w[fw::FRR_T_START],
            t_last: w[fw::FRR_T_LAST],
            t_reset: w[fw::FRR_T_RESET],
            t_done: w[fw::FRR_T_DONE],
            mme: w[fw::FRR_MME],
            tpc: w[fw::FRR_TPC],
            edma: w[fw::FRR_EDMA],
            samples: w[fw::FRR_SAMPLES],
            flags: w[fw::FRR_FLAGS],
            marks: w[fw::FRR_BUCKET0..fw::FRR_BUCKET0 + fw::FR_BUCKETS].to_vec(),
        }
    }
}

/// What one read of the recorder's core gave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrRead {
    /// Records the core wrote since its start; the first copied (later than the one asked for
    /// when the core's ring had moved on); the copies; the core's sampling passes.
    pub written: u32,
    pub first: u32,
    pub records: Vec<FrRecord>,
    pub passes: u32,
}

/// Clears the core's record and starts it.
pub fn fr_start(core: &mut CoreLink) -> Result<Ack, String> {
    core.request(fw::REQ_FR_START, [0; 4], &[], TIMEOUT)
}

/// The records from number `want` on (at most `fw::FR_READ_MAX`).
pub fn fr_read(core: &mut CoreLink, want: u32) -> Result<FrRead, String> {
    let ack = core.request(fw::REQ_FR_READ, [want, 0, 0, 0], &[], TIMEOUT)?;
    let n = (ack.extra as u64).min(fw::FR_READ_MAX) as usize;
    let w = core.results(fw::FR_RES_HEAD + n * fw::FR_REC_WORDS);
    if w.len() < fw::FR_RES_HEAD + n * fw::FR_REC_WORDS {
        return Err("the recorder's answer does not fit the result area".into());
    }
    let records = (0..n)
        .map(|i| FrRecord::from_words(&w[fw::FR_RES_HEAD + i * fw::FR_REC_WORDS..fw::FR_RES_HEAD + (i + 1) * fw::FR_REC_WORDS]))
        .collect();
    Ok(FrRead { written: w[fw::FRS_WRITTEN], first: w[fw::FRS_FIRST], records, passes: w[fw::FRS_PASSES] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_range_is_the_firmwares() {
        assert!(in_device_range(0x1001_6001_660c_8000, 16 << 20));
        assert!(in_device_range(0x1001_60ff_ffff_fff0, 16));
        assert!(!in_device_range(0x1001_60ff_ffff_fff0, 17)); // runs out of the range
        assert!(!in_device_range(0x1001_7000_0000_0000, 4));
        assert!(!in_device_range(0x1000_007f_fd41_0000, 4)); // a register block
        assert!(!in_device_range(0x1001_6001_0000_0000, 0));
        assert!(!in_device_range(u64::MAX, 2));
    }

    #[test]
    fn a_run_inside_one_window_is_one_piece() {
        let p = pieces(0x1001_6001_1000_0200, 4096, 2, 256, 2).unwrap();
        assert_eq!(p, vec![Piece { addr: 0x1001_6001_1000_0200, elems: 2048, head: 2, chan: 0, steps: None }]);
    }

    #[test]
    fn a_run_across_a_window_end_is_cut_there() {
        // 300 bytes before the end of a window, rows of 256 two-byte elements
        let addr = 0x1001_6001_2000_0000 - 300;
        let p = pieces(addr, 1024, 1, 256, 2).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[0], Piece { addr, elems: 150, head: 1, chan: 0, steps: None });
        assert_eq!(p[1], Piece { addr: 0x1001_6001_2000_0000, elems: 362, head: 1, chan: 150, steps: None });
        // every piece inside one window, the pieces cover the run in order
        for q in &p {
            let off = q.addr % fw::WIN_SPAN;
            assert!(off + q.elems * 2 <= fw::WIN_SPAN);
        }
        assert_eq!(p.iter().map(|q| q.elems).sum::<u64>(), 512);
        // the second piece's first channel wraps with the row length
        let p = pieces(addr, 2048, 0, 100, 2).unwrap();
        assert_eq!(p[1].chan, 150 % 100);
    }

    #[test]
    fn a_run_that_splits_an_element_is_refused() {
        assert_eq!(pieces(0x1001_6001_2000_0000 - 3, 8, 0, 4, 2), None);
        assert_eq!(pieces(0x1001_6001_0000_0000, 7, 0, 4, 2), None);
        assert_eq!(pieces(0x1001_6001_0000_0000, 8, 0, 4, 0), None);
    }

    #[test]
    fn config_words_follow_the_layout() {
        let s = RadarSetup {
            shape: RadarShape { nkv: 4, dh: 256, elem: 1, gq: 6, k_base: 122, hx: vec![1, -2, 0, 3], lut: (0..256).map(|i| i - 128).collect(), pos: 2048, packed: false },
            cap: 1024,
            sum_addr: 0x1001_6002_3000_0100,
        };
        let p = s.config_words();
        assert_eq!(s.sum_bytes(), 1024 * (4 * 256 + fw::EXP_PAD));
        assert_eq!((p[fw::RC_SUM_LO], p[fw::RC_SUM_HI]), (0x3000_0100, 0x1001_6002));
        assert_eq!(p[fw::RC_SUM_BYTES] as u64, s.sum_bytes());
        assert_eq!((p[fw::RC_NKV], p[fw::RC_DH], p[fw::RC_ELEM_BYTES], p[fw::RC_CHUNK_CAP], p[fw::RC_GQ]), (4, 256, 1, 1024, 6));
        assert_eq!(p[fw::RC_HX + 1] as i32, -2);
        assert_eq!(p[fw::RC_LUT] as i32, -128);
        assert_eq!(p.len(), fw::RC_LUT + 256);
        assert!(p.len() as u64 <= fw::PARAM_WORDS);
    }
    #[test]
    fn a_steering_configuration_follows_the_layout() {
        let s = SteerSetup {
            layers: 3,
            hidden: 3840,
            x_base: 131,
            trigger: 1,
            rule: SteerRule { on: 5000, off: -40, alpha: 230, ramp: 16, hold: fw::HOLD_FOREVER },
            lanes: 2,
            reads: 1,
            read_thr: [-7, 9, 9, 9],
            buf_addr: 0x1001_6002_3000_0100,
        };
        assert!(s.valid());
        // a direction row per layer, then one per prompt reading
        assert_eq!(s.buf_bytes(), 256 + 4 * 3840);
        let p = s.config_words();
        assert_eq!((p[fw::SC_BUF_LO], p[fw::SC_BUF_HI], p[fw::SC_BUF_BYTES]), (0x3000_0100, 0x1001_6002, 256 + 4 * 3840));
        assert_eq!((p[fw::SC_LAYERS], p[fw::SC_HIDDEN], p[fw::SC_X_BASE], p[fw::SC_TRIGGER], p[fw::SC_LANES]), (3, 3840, 131, 1, 2));
        assert_eq!((p[fw::SC_THR_ON] as i32, p[fw::SC_THR_OFF] as i32, p[fw::SC_ALPHA] as i32, p[fw::SC_RAMP], p[fw::SC_HOLD]), (5000, -40, 230, 16, fw::HOLD_FOREVER));
        // the thresholds of the readings there are, nothing for the others
        assert_eq!((p[fw::SC_READS], p[fw::SC_READ_THR] as i32, p[fw::SC_READ_THR + 1]), (1, -7, 0));
        assert!(p.len() as u64 <= fw::PARAM_WORDS);
        // what the firmware would refuse is not sent
        for bad in [
            SteerSetup { layers: 0, ..s },
            SteerSetup { layers: 17, ..s },
            SteerSetup { hidden: 8193, ..s },
            SteerSetup { x_base: 256, ..s },
            SteerSetup { trigger: 3, ..s },
            SteerSetup { lanes: 0, ..s },
            SteerSetup { lanes: 17, ..s },
            SteerSetup { reads: 5, ..s },
            SteerSetup { buf_addr: s.buf_addr + 2, ..s },
            SteerSetup { rule: SteerRule { off: 5001, ..s.rule }, ..s },
            SteerSetup { rule: SteerRule { alpha: 1025, ..s.rule }, ..s },
        ] {
            assert!(!bad.valid(), "{bad:?}");
        }
    }

    #[test]
    fn a_step_request_never_names_more_rows_than_the_result_area_holds() {
        for layers in 1..=fw::MAX_STEER_LAYERS {
            let rows = steer_rows_per_request(layers) as u64;
            assert!(rows >= 1 && rows <= fw::MAX_ROWS, "{layers}");
            assert!(fw::SR_HEAD as u64 + rows * layers * fw::SR_CELL_WORDS as u64 <= fw::RESULT_WORDS, "{layers}");
            // and one row more would not fit, or is past the request's limit
            assert!(rows == fw::MAX_ROWS || fw::SR_HEAD as u64 + (rows + 1) * layers * fw::SR_CELL_WORDS as u64 > fw::RESULT_WORDS, "{layers}");
        }
        assert_eq!(steer_rows_per_request(1), 32);
        assert_eq!(steer_rows_per_request(16), 31);
    }
}

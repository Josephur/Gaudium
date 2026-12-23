//! Exact BF16 top-64 readout for Qwen4 Direct K=0 and DFlash2.
//!
//! The TPCs return the 64 largest (raw bits, token ID) pairs, the maximum
//! omitted logit and a nonfinite flag for the entire vocabulary. Ties are
//! ordered by ascending ID. The order key distinguishes the signs of zero.
//!
//! For 1 <= top_k <= 64 a count test above the omitted maximum is exact.
//! At or below that maximum all 64 qualify, so the threshold search makes
//! the same decision as a full scan. For top-p and the draw we require the
//! first threshold to be strictly greater than the omitted maximum. Every
//! eligible logit, including boundary ties, is then present. Min-p can
//! only raise the threshold. Processing candidates in token ID order
//! preserves the reference sampler's per-block lane accumulation, reduction
//! and position-keyed noise.
//!
//! Nonfinite logits fail the request. Ambiguous support, a maximum at the
//! finite search sentinel or a mixed-sign zero maximum require the full
//! still-live row. Requests with penalties, a grammar or a wider support
//! bypass the shortlist.

use super::{
    abi::{grid, Signature},
    device::Lease,
    experts,
    resident::Result as DirectResult,
    Program,
};
use crate::{
    core::budget::bounded_top_k,
    engine::{qwen4::sample_settings, GenParams},
    fp8::bf16_to_f32,
    sampler::{
        bits_of_key, draw_candidates, key_ceil, key_of_bits, mexp, reduce64, search_step,
        val_of_key, DevSampleParams, SampleResult, SearchState, BLK, DELTA, F_GREEDY, F_MINP,
        F_TOPP, NEG, NIT, NTH, PINF,
    },
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Authenticated, Cache,
        Element::{Bf16, I32},
        Operand::{Input, Output},
        Tensor,
    },
};
use std::{
    io::{self, Read, Write},
    path::Path,
};

/// Number of top BF16 candidates extracted per row (matches one 64-lane Gaudi 2 TPC vector).
pub const SHORTLIST_K: usize = 64;
/// Stage-1 chunk partition matching Gaudi 2's 24 TPC cores.
pub const SHORTLIST_CH: usize = 24;
/// Number of 128-element BF16 vectors in Qwen4's vocabulary (`248_320 / 128 = 1940`).
pub const SHORTLIST_VB: usize = 1940;
/// Qwen4 vocabulary width (`128 * 1940 = 248_320`).
pub const SHORTLIST_VOCAB: usize = 128 * SHORTLIST_VB;
/// Supported target verify/decode widths (`T` rows).
pub const SHORTLIST_WIDTHS: [u64; 4] = [1, 2, 4, 8];

/// Words per row in Stage-2 output tensor `out: i32 [64, 3, T]` (3 planes of 64 `i32`s).
pub const SHORTLIST_ROW_WORDS: usize = 3 * SHORTLIST_K;
/// Device-to-host DMA bytes per row (`192 * 4 = 768` bytes = 6 cache lines).
pub const SHORTLIST_ROW_BYTES: u64 = 4 * SHORTLIST_ROW_WORDS as u64;
/// Baseline full BF16 logit row D2H bytes (`248_320 * 2 = 496_640` bytes).
#[cfg(test)]
pub const FULL_ROW_BYTES: u64 = 2 * SHORTLIST_VOCAB as u64;
/// Fixed header bytes in the compact Unix-socket wire encoding of one `ShortlistRow`.
pub const SHORTLIST_WIRE_HEADER_BYTES: usize = 12;
/// Maximum Unix-socket wire bytes for one `ShortlistRow` (`12 + 64 * (4 + 2) = 396` bytes).
#[cfg(test)]
pub const SHORTLIST_WIRE_MAX_BYTES: usize = SHORTLIST_WIRE_HEADER_BYTES + SHORTLIST_K * 6;

/// Lowest finite positive order key (`key_of_bits(0xFF7F) = 128`, `-3.39e38`).
const MIN_FINITE_KEY: i32 = 0x0080;
/// Highest finite positive order key (`key_of_bits(0x7F7F) = 65407`, `+3.39e38`).
const MAX_FINITE_KEY: i32 = 0xFF7F;
/// Empty-slot sentinel key (`0 < MIN_FINITE_KEY`).
const NEG_KEY: i32 = 0;
/// Empty-slot raw BF16 sentinel (`-inf`, matching `sampler_penalty::BF16_NEG_INF`).
const EMPTY_BF16_BITS: u16 = 0xFF80;
/// Stage-1 packed sort-key empty sentinel (`i32::MIN`).
#[cfg(test)]
const NEG_CODE: i32 = i32::MIN;
/// Stage-1 VLM bound (`__local__ int64 CODE[2 * MAX_NV]` = 44 KiB < 80 KiB Large VLM).
const STAGE1_MAX_NV: usize = 88;
/// Stage-2 VLM bound (`__local__ int64 PK[MAX_CH], PI[MAX_CH]` = 16 KiB < 80 KiB Large VLM).
const STAGE2_MAX_CH: usize = 32;
/// HBM allocation page alignment.
const PAGE_BYTES: u64 = 4096;

/// Compiled object filenames expected in `kernels_dir`.
pub(super) const STAGE1_FILE: &str = "direct_shortlist1_gaudi2.o";
pub(super) const STAGE2_FILE: &str = "direct_shortlist2_gaudi2.o";

const TEXT_PINS: [[u8; 48]; 2] = [
    super::abi::pin("dea5e6d35569c4b059f29c8a61e08d6895b69b6396ca54c09ce2b636fb7053fa3bde6f06e89cd19cb3e272a9a980632a"),
    super::abi::pin("9f13ab2067409d79fe2bb27be1fdf2d2f8a7a5ce23b8e1df9c095f2d1e78f364e0f9cd0f26e626f4c264a7e957537966"),
];

/// Reserve the maximum scratch even for an older, full-row-only kernel set.
/// Memory planning can precede discovery of the worker's kernel directory.
pub(super) fn reserved_bytes(max_rows: u64) -> u64 {
    ScratchLayout::for_max_rows(max_rows)
        .expect("the Direct sampler uses widths 1 or 8")
        .total_bytes
}

/// Measured D2H and worker-socket payload comparison for `rows` rows.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D2hFootprint {
    pub rows: u64,
    pub full_d2h_bytes: u64,
    pub shortlist_d2h_bytes: u64,
    pub full_ipc_bytes: u64,
    pub shortlist_ipc_bytes: u64,
}

#[cfg(test)]
impl D2hFootprint {
    /// Exact D2H & IPC byte footprints for `rows` committed rows of Qwen4 (`V = 248_320`).
    pub const fn for_rows(rows: u64) -> Self {
        Self {
            rows,
            full_d2h_bytes: rows * FULL_ROW_BYTES,
            shortlist_d2h_bytes: rows * SHORTLIST_ROW_BYTES,
            // Full ROW frame: 1B tag + 8B predicted + 496_640B row.
            full_ipc_bytes: rows * (9 + FULL_ROW_BYTES),
            // Compact SHORTLIST frame: 1B tag + 8B predicted + 396B payload.
            shortlist_ipc_bytes: rows * (9 + SHORTLIST_WIRE_MAX_BYTES as u64),
        }
    }

    pub fn d2h_reduction_ratio(self) -> f64 {
        self.full_d2h_bytes as f64 / self.shortlist_d2h_bytes.max(1) as f64
    }

    pub fn ipc_reduction_ratio(self) -> f64 {
        self.full_ipc_bytes as f64 / self.shortlist_ipc_bytes.max(1) as f64
    }
}

/// Why `sample_shortlist` declined to emit a token and required exact full-row fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    /// Parameters are outside the proven exact subset (`greedy`, `top_k == 0`,
    /// `top_k > 64`, or non-finite `temperature` / `DELTA * T`).
    UnsupportedParams,
    /// Shortlist metadata or ordering violated a structural invariant.
    MalformedRow,
    /// Shortlist had zero valid entries or `max_logit <= NEG` (`-1e30`).
    EmptyOrUnderflowMax,
    /// Unused search lanes use a finite sentinel. A zero maximum may
    /// also depend on the exact order in which signs of zero were seen.
    AmbiguousMaximum,
    /// Support threshold `thr_A <= tail_max`: ties or truncation may cross the
    /// 64-entry boundary (including `-0.0` / `+0.0` cross-boundary ties).
    TiedOrTruncatedSupport,
    /// Defensive guard: no candidate survived `>= thr` with finite score `> NEG`.
    EmptySupport,
}

/// Exact outcome of host sampling from a compact 64-entry BF16 shortlist.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShortlistOutcome {
    /// Mathematically proven bit-for-bit identical to
    /// `crate::sampler::sample_row(full_row, dev, 0, seq_pos, true)`.
    Exact(SampleResult),
    /// At least one BF16 element in `0..vocab` was NaN or ±Inf (`(bits & 0x7F80) == 0x7F80`).
    NonFinite,
    /// Cannot prove exactness from the shortlist alone; caller MUST read the full BF16 row.
    Fallback(FallbackReason),
}

/// Decoded Stage-2 shortlist for one logit row (`768` bytes on device, `<= 396` bytes over IPC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortlistRow {
    /// Top `valid_count` token IDs sorted descending by BF16 order key, ascending ID on ties.
    /// Unused tail slots `valid_count..64` hold `-1`.
    pub ids: [i32; SHORTLIST_K],
    /// Exact raw 16-bit BF16 values matching `ids`, preserving `-0.0` (`0x8000`) vs `+0.0` (`0x0000`)
    /// and subnormals. Unused tail slots hold `0xFF80` (`-inf`).
    pub bf16_bits: [u16; SHORTLIST_K],
    /// Exact raw 16-bit BF16 of the maximum unselected element across all `V - 64` remaining
    /// tokens (`0xFF80` when `tail_max_key == 0`).
    pub tail_max_bits: u16,
    /// Positive BF16 order key of `tail_max_bits` (`128..=65407`, or `0` when `V <= 64`).
    pub tail_max_key: i32,
    /// True iff ANY element in the entire `V`-element row was NaN or ±Inf.
    pub nonfinite: bool,
    /// Number of valid entries in `ids`/`bf16_bits` (`0..=64`; equals `min(V, 64)`).
    pub valid_count: u32,
    /// Positive order key of `ids[0]` (`0` if `valid_count == 0`), cross-checked on decode.
    pub top0_key: i32,
}

fn is_nonfinite_bf16(bits: u16) -> bool {
    (bits & 0x7F80) == 0x7F80
}

fn is_valid_finite_key(k: i32) -> bool {
    (MIN_FINITE_KEY..=MAX_FINITE_KEY).contains(&k)
}

impl ShortlistRow {
    /// Checks all structural invariants of a decoded shortlist row against `vocab`.
    // TODO(rusty-bends-overhaul): Every active entry has a distinct in-bounds ID,
    // finite BF16 bits matching its monotonic order key, and `tail_max_key <= last_key`.
    pub fn validate(&self, vocab: usize) -> Result<(), String> {
        let n = self.valid_count as usize;
        if n > SHORTLIST_K || n > vocab {
            return Err(format!(
                "shortlist valid_count {n} exceeds capacity/vocab ({SHORTLIST_K}/{vocab})"
            ));
        }
        if !self.nonfinite && n != vocab.min(SHORTLIST_K) {
            return Err(format!(
                "shortlist valid_count {n} != expected {}",
                vocab.min(SHORTLIST_K)
            ));
        }
        // Check tail_max consistency.
        if self.tail_max_key == NEG_KEY {
            if self.tail_max_bits != EMPTY_BF16_BITS {
                return Err("shortlist empty tail_max_key disagrees with tail_max_bits".into());
            }
            if !self.nonfinite && vocab > SHORTLIST_K {
                return Err("shortlist missing tail_max for vocab > 64".into());
            }
        } else {
            if vocab <= SHORTLIST_K {
                return Err("unexpected tail for a complete shortlist".into());
            }
            if !is_valid_finite_key(self.tail_max_key)
                || is_nonfinite_bf16(self.tail_max_bits)
                || key_of_bits(u32::from(self.tail_max_bits)) != self.tail_max_key
                || bits_of_key(self.tail_max_key) != u32::from(self.tail_max_bits)
            {
                return Err("shortlist tail_max key/bits mismatch".into());
            }
        }
        let mut prev: Option<(i32, i32)> = None;
        for i in 0..n {
            let id = self.ids[i];
            let bits = self.bf16_bits[i];
            if id < 0 || id as usize >= vocab {
                return Err(format!("shortlist id {id} out of 0..{vocab}"));
            }
            if is_nonfinite_bf16(bits) {
                return Err(format!(
                    "shortlist entry {i} holds non-finite BF16 {bits:#06x}"
                ));
            }
            let k = key_of_bits(u32::from(bits));
            if !is_valid_finite_key(k) {
                return Err(format!("shortlist entry {i} key {k} out of range"));
            }
            if i == 0 && self.top0_key != k {
                return Err("shortlist top0_key disagrees with entry 0".into());
            }
            // Distinct keys alone do not rule out a duplicate token.
            if self.ids[..i].contains(&id) {
                return Err(format!("shortlist repeats token {id}"));
            }
            if let Some((pk, pid)) = prev {
                if k > pk || (k == pk && id <= pid) {
                    return Err(format!(
                        "shortlist order/uniqueness violated at {i}: ({k}, {id}) after ({pk}, {pid})"
                    ));
                }
            }
            prev = Some((k, id));
        }
        if n == 0 && self.top0_key != NEG_KEY {
            return Err("shortlist empty row has nonzero top0_key".into());
        }
        if let Some((last_k, _)) = prev {
            if self.tail_max_key > last_k {
                return Err(format!(
                    "shortlist tail_max_key {} exceeds smallest shortlisted key {last_k}",
                    self.tail_max_key
                ));
            }
        }
        for i in n..SHORTLIST_K {
            if self.ids[i] != -1 || self.bf16_bits[i] != EMPTY_BF16_BITS {
                return Err(format!("shortlist inactive slot {i} not cleared"));
            }
        }
        Ok(())
    }

    /// Decodes one row (`768` bytes = `192` little-endian `u32` words) downloaded from `out: i32 [64, 3, T]`.
    pub fn from_device_bytes(bytes: &[u8], vocab: usize) -> Result<Self, String> {
        if bytes.len() as u64 != SHORTLIST_ROW_BYTES {
            return Err(format!(
                "shortlist device row length {} != {SHORTLIST_ROW_BYTES}",
                bytes.len()
            ));
        }
        let mut words = [0u32; SHORTLIST_ROW_WORDS];
        for (dst, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_le_bytes(chunk.try_into().unwrap());
        }
        Self::from_device_words(&words, vocab)
    }

    /// Decodes one row from its raw `192` device `u32` words (`ids[64]`, `bits[64]`, `meta[64]`).
    // TODO(rusty-bends-overhaul): Reject any nonzero upper bits, nonzero reserved
    // metadata lanes, invalid flags, or inconsistent keys fail-closed.
    pub fn from_device_words(words: &[u32], vocab: usize) -> Result<Self, String> {
        if words.len() != SHORTLIST_ROW_WORDS {
            return Err(format!(
                "shortlist device word count {} != {SHORTLIST_ROW_WORDS}",
                words.len()
            ));
        }
        let ids_raw = &words[0..SHORTLIST_K];
        let bits_raw = &words[SHORTLIST_K..2 * SHORTLIST_K];
        let meta = &words[2 * SHORTLIST_K..3 * SHORTLIST_K];
        if meta[5..].iter().any(|&w| w != 0) {
            return Err("shortlist reserved metadata lanes are nonzero".into());
        }
        let tail_bits_w = meta[0];
        if (tail_bits_w >> 16) != 0 {
            return Err("shortlist tail_max_bits upper 16 bits nonzero".into());
        }
        let nonfinite = match meta[2] {
            0 => false,
            1 => true,
            other => return Err(format!("shortlist invalid nonfinite flag {other}")),
        };
        let mut ids = [-1i32; SHORTLIST_K];
        let mut bf16_bits = [EMPTY_BF16_BITS; SHORTLIST_K];
        for i in 0..SHORTLIST_K {
            ids[i] = ids_raw[i] as i32;
            if (bits_raw[i] >> 16) != 0 {
                return Err(format!("shortlist bf16_bits[{i}] upper 16 bits nonzero"));
            }
            bf16_bits[i] = bits_raw[i] as u16;
        }
        let row = Self {
            ids,
            bf16_bits,
            tail_max_bits: tail_bits_w as u16,
            tail_max_key: meta[1] as i32,
            nonfinite,
            valid_count: meta[3],
            top0_key: meta[4] as i32,
        };
        row.validate(vocab)?;
        Ok(row)
    }

    /// Serializes into the exact 192-word device layout (used by offline tests and CPU twin).
    #[cfg(test)]
    pub fn to_device_words(&self) -> [u32; SHORTLIST_ROW_WORDS] {
        let mut words = [0u32; SHORTLIST_ROW_WORDS];
        for i in 0..SHORTLIST_K {
            words[i] = self.ids[i] as u32;
            words[SHORTLIST_K + i] = u32::from(self.bf16_bits[i]);
        }
        let base = 2 * SHORTLIST_K;
        words[base] = u32::from(self.tail_max_bits);
        words[base + 1] = self.tail_max_key as u32;
        words[base + 2] = u32::from(self.nonfinite);
        words[base + 3] = self.valid_count;
        words[base + 4] = self.top0_key as u32;
        words
    }

    /// Serializes into the exact `768`-byte device layout.
    #[cfg(test)]
    pub fn to_device_bytes(&self) -> [u8; SHORTLIST_ROW_BYTES as usize] {
        let words = self.to_device_words();
        let mut out = [0u8; SHORTLIST_ROW_BYTES as usize];
        for (dst, &w) in out.chunks_exact_mut(4).zip(&words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Compact Unix-socket wire encoding (`12 + 6 * valid_count <= 396` bytes).
    pub fn write_wire(&self, w: &mut impl Write) -> io::Result<()> {
        if self.valid_count as usize > SHORTLIST_K {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid shortlist valid_count",
            ));
        }
        let n = self.valid_count as usize;
        let mut hdr = [0u8; SHORTLIST_WIRE_HEADER_BYTES];
        hdr[0] = n as u8;
        hdr[1] = u8::from(self.nonfinite);
        hdr[2..4].copy_from_slice(&self.tail_max_bits.to_le_bytes());
        hdr[4..8].copy_from_slice(&(self.tail_max_key as u32).to_le_bytes());
        hdr[8..12].copy_from_slice(&(self.top0_key as u32).to_le_bytes());
        w.write_all(&hdr)?;
        let mut body = [0u8; SHORTLIST_K * 6];
        for i in 0..n {
            body[4 * i..4 * i + 4].copy_from_slice(&self.ids[i].to_le_bytes());
        }
        let bits_off = 4 * n;
        for i in 0..n {
            body[bits_off + 2 * i..bits_off + 2 * i + 2]
                .copy_from_slice(&self.bf16_bits[i].to_le_bytes());
        }
        w.write_all(&body[..6 * n])
    }

    /// Decodes and validates one `ShortlistRow` from the compact Unix-socket wire format.
    pub fn read_wire(r: &mut impl Read, vocab: usize) -> io::Result<Self> {
        let mut hdr = [0u8; SHORTLIST_WIRE_HEADER_BYTES];
        r.read_exact(&mut hdr)?;
        let n = usize::from(hdr[0]);
        if n > SHORTLIST_K {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shortlist wire valid_count exceeds 64",
            ));
        }
        let nonfinite = match hdr[1] {
            0 => false,
            1 => true,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid shortlist wire nonfinite flag",
                ))
            }
        };
        let tail_max_bits = u16::from_le_bytes([hdr[2], hdr[3]]);
        let tail_max_key = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as i32;
        let top0_key = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as i32;
        let mut body = [0u8; SHORTLIST_K * 6];
        r.read_exact(&mut body[..6 * n])?;
        let mut ids = [-1i32; SHORTLIST_K];
        let mut bf16_bits = [EMPTY_BF16_BITS; SHORTLIST_K];
        for i in 0..n {
            ids[i] = i32::from_le_bytes([
                body[4 * i],
                body[4 * i + 1],
                body[4 * i + 2],
                body[4 * i + 3],
            ]);
        }
        let bits_off = 4 * n;
        for i in 0..n {
            bf16_bits[i] = u16::from_le_bytes([body[bits_off + 2 * i], body[bits_off + 2 * i + 1]]);
        }
        let row = Self {
            ids,
            bf16_bits,
            tail_max_bits,
            tail_max_key,
            nonfinite,
            valid_count: n as u32,
            top0_key,
        };
        row.validate(vocab)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(row)
    }
}

/// Bit-exact CPU twin of `kernels/tpc/direct_shortlist_gaudi2.c` (Stage 1 + Stage 2).
///
/// Reproduces every integer bit-packing, non-finite latch/scrub, per-chunk top-64 +
/// 65th-element `rest_k`, and Stage-2 merge + bijective `bits_of_key` decode.
#[cfg(test)]
pub fn extract_shortlist_cpu(logits_bf16: &[u16], ch: usize) -> ShortlistRow {
    assert!((1..=STAGE2_MAX_CH).contains(&ch));
    let v = logits_bf16.len();
    let vb = v.div_ceil(128);
    let nv = vb.div_ceil(ch);
    assert!(
        nv * 128 <= 65_536,
        "chunk size {} exceeds 16-bit local index",
        nv * 128
    );

    let mut pk = vec![[NEG_KEY; SHORTLIST_K]; ch];
    let mut pi = vec![[-1i32; SHORTLIST_K]; ch];
    let mut pm_rest = vec![NEG_KEY; ch];
    let mut pm_nf = vec![0i32; ch];

    // Stage 1: per-chunk exact top-64 + exact 65th-largest key + non-finite flag.
    for c in 0..ch {
        let v0 = c * nv;
        let v1 = ((c + 1) * nv).min(vb);
        let ncnt = v1.saturating_sub(v0);
        let start = (v0 * 128).min(v);
        let end = (start + ncnt * 128).min(v);
        let mut codes: Vec<i32> = Vec::with_capacity(end.saturating_sub(start));
        let mut nf = false;
        for (loc, &raw) in logits_bf16[start..end].iter().enumerate() {
            let mut u = raw as i16;
            if (u & 0x7F80) == 0x7F80 {
                nf = true;
                u = 0;
            }
            let ks: i16 = if u < 0 { u ^ 0x7FFF } else { u };
            let code = (i32::from(ks) << 16) | (0xFFFF - loc as i32);
            codes.push(code);
        }
        pm_nf[c] = i32::from(nf);
        // Sort descending by unique signed i32 code (identical to 64+1 rounds of REDUCE_MAX_I).
        codes.sort_unstable_by(|a, b| b.cmp(a));
        for k in 0..SHORTLIST_K {
            let w = codes.get(k).copied().unwrap_or(NEG_CODE);
            if w == NEG_CODE {
                pi[c][k] = -1;
                pk[c][k] = NEG_KEY;
            } else {
                let loc = 0xFFFF - (w & 0xFFFF);
                pi[c][k] = (start as i32) + loc;
                pk[c][k] = ((w >> 16) & 0xFFFF) ^ 0x8000;
            }
        }
        let rest_w = codes.get(SHORTLIST_K).copied().unwrap_or(NEG_CODE);
        pm_rest[c] = if rest_w == NEG_CODE {
            NEG_KEY
        } else {
            ((rest_w >> 16) & 0xFFFF) ^ 0x8000
        };
    }

    // Stage 2: merge across CH chunks (largest key, lowest global ID on ties).
    let mut chunk_rest = NEG_KEY;
    let mut nonfinite = false;
    for c in 0..ch {
        chunk_rest = chunk_rest.max(pm_rest[c]);
        nonfinite |= pm_nf[c] != 0;
    }

    let mut out_k = [NEG_KEY; SHORTLIST_K];
    let mut out_i = [-1i32; SHORTLIST_K];
    for k in 0..SHORTLIST_K {
        let mut m = NEG_KEY;
        for c in 0..ch {
            for &key in &pk[c] {
                m = m.max(key);
            }
        }
        if m == NEG_KEY {
            break;
        }
        let mut w = i32::MAX;
        for c in 0..ch {
            for lane in 0..SHORTLIST_K {
                if pk[c][lane] == m {
                    w = w.min(pi[c][lane]);
                }
            }
        }
        out_k[k] = m;
        out_i[k] = w;
        for c in 0..ch {
            for lane in 0..SHORTLIST_K {
                if pi[c][lane] == w {
                    pk[c][lane] = NEG_KEY;
                }
            }
        }
    }

    let mut rem = NEG_KEY;
    for c in 0..ch {
        for &key in &pk[c] {
            rem = rem.max(key);
        }
    }
    let tail_k = rem.max(chunk_rest);

    let decode_bits = |k: i32| -> u16 {
        if k == NEG_KEY {
            EMPTY_BF16_BITS
        } else if (k & 0x8000) == 0 {
            ((k ^ 0xFFFF) & 0xFFFF) as u16
        } else {
            (k & 0x7FFF) as u16
        }
    };

    let mut bf16_bits = [EMPTY_BF16_BITS; SHORTLIST_K];
    let mut valid_count = 0u32;
    for i in 0..SHORTLIST_K {
        bf16_bits[i] = decode_bits(out_k[i]);
        if out_k[i] != NEG_KEY {
            valid_count = (i + 1) as u32;
        }
    }

    ShortlistRow {
        ids: out_i,
        bf16_bits,
        tail_max_bits: decode_bits(tail_k),
        tail_max_key: tail_k,
        nonfinite,
        valid_count,
        top0_key: out_k[0],
    }
}

/// Returns `true` iff `params` belongs to the mathematically proven exact shortlist subset.
///
/// Explicitly refuses (forcing exact full-row readout):
/// - greedy (`temperature <= 0`) or non-finite `temperature` / `1/T` / `DELTA * T`,
/// - `top_k == 0` or `clamped_top_k > 64`,
/// - penalties, logit bias, or grammar (`params.host_picked()`),
/// - forced tokens (`force_tokens`), logprobs (`logprobs`), or `sample_check`.
// TODO(rusty-bends-overhaul): Only requests whose entire support can be certified
// from top-64 + tail_max without altering penalty/grammar/logprob ledgers are eligible.
pub fn eligible(params: &GenParams, vocab: u64) -> bool {
    !params.host_picked() && sampled_eligible(params, vocab)
}

/// The sampling settings (not the penalties or grammar) are in the proven subset.
fn sampled_eligible(params: &GenParams, vocab: u64) -> bool {
    if vocab == 0
        || !params.temperature.is_finite()
        || params.temperature <= 0.0
        || !params.top_p.is_finite()
        || !(0.0..=1.0).contains(&params.top_p)
        || !params.min_p.is_finite()
        || !(0.0..=1.0).contains(&params.min_p)
        || params.force_tokens.is_some()
        || params.logprobs.is_some()
        || params.sample_check
        || params.top_k == 0
    {
        return false;
    }
    let inv_t = 1.0f32 / params.temperature;
    let delta_t = DELTA / inv_t;
    if !inv_t.is_finite() || !delta_t.is_finite() {
        return false;
    }
    let clamped_k = bounded_top_k(params.top_k, vocab);
    (1..=SHORTLIST_K as u64).contains(&clamped_k)
}

/// A host-picked request (penalties, `logit_bias`, a grammar) whose pick a shortlist may prove
/// ([`pick_adjusted`]): greedy, or sampled in the [`eligible`] settings, with penalties whose
/// adjustment never decreases as the raw logit grows.
// TODO(rusty-bends-overhaul): a host-picked request is shortlist-eligible only without forced tokens, logprobs or a sample check, with monotone penalties, greedy or in the sampled subset.
pub fn eligible_adjusted(params: &GenParams, vocab: u64) -> bool {
    params.host_picked()
        && params.force_tokens.is_none()
        && params.logprobs.is_none()
        && !params.sample_check
        && vocab > 0
        && crate::sampler_penalty::monotone(&params.penalties)
        && (params.temperature == 0.0 || sampled_eligible(params, vocab))
}

/// The parent may ask the worker for shortlists of this request's rows.
pub fn proves(params: &GenParams, vocab: u64) -> bool {
    eligible(params, vocab) || eligible_adjusted(params, vocab)
}

/// Host reference sampler over a compact 64-entry BF16 shortlist.
///
/// Whenever this returns `ShortlistOutcome::Exact(res)`, `res` is guaranteed to be
/// **bit-for-bit identical** to `crate::sampler::sample_row(full_row, dev, 0, seq_pos, true)`
/// (same `token`, `tau_key`, `thr`, `state`, `z_best`, `second`, `z_second`), including
/// exact `reduce64` butterfly order and ascending-block Phase-B `top_p` reduction order.
// TODO(rusty-bends-overhaul): Never emit a token unless `nonfinite == false`,
// `m > NEG`, `1 <= top_k <= SHORTLIST_K`, and `thr_A > tail_max` strictly in IEEE-754 f32.
pub fn sample_shortlist(
    row: &ShortlistRow,
    vocab: usize,
    dev: &DevSampleParams,
    seq_pos: u32,
) -> ShortlistOutcome {
    if row.nonfinite {
        return ShortlistOutcome::NonFinite;
    }
    if !dev_supported(dev) {
        return ShortlistOutcome::Fallback(FallbackReason::UnsupportedParams);
    }
    if row.validate(vocab).is_err() {
        return ShortlistOutcome::Fallback(FallbackReason::MalformedRow);
    }
    let n = row.valid_count as usize;
    let tail_max = if row.tail_max_key == NEG_KEY {
        f32::NEG_INFINITY
    } else {
        bf16_to_f32(row.tail_max_bits)
    };
    sample_entries(&row.ids[..n], &row.bf16_bits[..n], tail_max, row.tail_max_bits, vocab, dev, seq_pos)
}

/// The device sampling settings are in the proven subset: sampled, `1 <= top_k <= 64`, finite.
fn dev_supported(dev: &DevSampleParams) -> bool {
    let top_k = dev.i[0];
    let inv_t = dev.f[0];
    let delta_t = dev.f[1];
    let top_p = dev.f[2];
    let min_p_cut = dev.f[3];
    (dev.i[3] & F_GREEDY) == 0
        && top_k > 0
        && top_k as usize <= SHORTLIST_K
        && inv_t.is_finite()
        && inv_t > 0.0
        && delta_t.is_finite()
        && delta_t >= 0.0
        && (dev.i[3] & F_TOPP == 0 || (top_p > 0.0 && top_p <= 1.0))
        && (dev.i[3] & F_MINP == 0 || (min_p_cut.is_finite() && min_p_cut <= 0.0))
}

/// [`sample_shortlist`] after its checks: `ids` / `bits` hold every token of the row whose
/// logit may be above `tail_max` (`tail_bits` its BF16), and each entry is either at least
/// `tail_max` or (in [`pick_adjusted`]) counted only above it.
// TODO(rusty-bends-overhaul): Never emit a token unless thr_A > tail_max strictly and every entry at or above thr_A is listed.
fn sample_entries(
    ids: &[i32],
    bits: &[u16],
    tail_max: f32,
    tail_bits: u16,
    vocab: usize,
    dev: &DevSampleParams,
    seq_pos: u32,
) -> ShortlistOutcome {
    let n = ids.len();
    if n == 0 {
        return ShortlistOutcome::Fallback(FallbackReason::EmptyOrUnderflowMax);
    }
    let inv_t = dev.f[0];
    let min_p_cut = dev.f[3];

    // Exact row maximum `m` (matches `sampler::row_support`, including `-0.0` vs `+0.0`).
    let mut m = NEG;
    for &b in bits {
        m = m.max(bf16_to_f32(b));
    }
    if !m.is_finite() || m <= NEG {
        return ShortlistOutcome::Fallback(FallbackReason::EmptyOrUnderflowMax);
    }

    // Phase A (rounds 0..NIT): exact 16-ary threshold search for top_k.
    // TODO(rusty-bends-overhaul): unused threshold lanes must be strictly
    // above every logit. The full sampler also fixes the sign of a zero
    // maximum by its block and token order, which the shortlist reorders.
    if m >= PINF
        || (m == 0.0
            && bits.contains(&0)
            && (bits.contains(&0x8000) || tail_bits == 0x8000))
    {
        return ShortlistOutcome::Fallback(FallbackReason::AmbiguousMaximum);
    }
    let mut st = SearchState {
        max_logit: m,
        ..SearchState::default()
    };
    for round in 0..NIT {
        st = search_step(round, st, dev, true, |tv, _| {
            tv.map(|t| bits.iter().filter(|&&b| bf16_to_f32(b) >= t).count() as f32)
        });
    }
    let k_a = st.lo;
    let thr_a = val_of_key(k_a);
    // Strict IEEE-754 `>`: rejects ties at the cutoff (including `+0.0` vs `-0.0`).
    if !thr_a.is_finite() || thr_a <= tail_max || thr_a > m {
        return ShortlistOutcome::Fallback(FallbackReason::TiedOrTruncatedSupport);
    }

    // All tokens in `0..vocab` with `l >= thr_a` are inside `row[..n]`.
    // Sort by strictly ascending token ID to match `sampler::block_partial` and `sample_row`.
    let mut active = Vec::with_capacity(n);
    for i in 0..n {
        let l = bf16_to_f32(bits[i]);
        if l >= thr_a {
            active.push((ids[i] as usize, l));
        }
    }
    active.sort_unstable_by_key(|&(v, _)| v);

    // Phase B (rounds NIT..2*NIT): exact top_p reduction matching `sampler::search_round` bit-for-bit.
    for round in NIT..2 * NIT {
        st = search_step(round, st, dev, true, |tv, _| {
            let mut tot = [0.0f32; NTH];
            let mut cursor = 0usize;
            while cursor < active.len() {
                let b = active[cursor].0 / BLK;
                let mut end = cursor + 1;
                while end < active.len() && active[end].0 / BLK == b {
                    end += 1;
                }
                let block_items = &active[cursor..end];
                cursor = end;
                // Skip blocks whose block_max < tv[0] (identical to `bmax >= tv[0]` because tv[0] >= thr_a > tail_max).
                if !block_items.iter().any(|&(_, l)| l >= tv[0]) {
                    continue;
                }
                let rem = vocab.saturating_sub(b * BLK);
                let nv = (rem / 128).min(8);
                let tail_start = b * BLK + nv * 128;
                let mut acc = [[0.0f32; 64]; NTH];
                for &(v, l) in block_items {
                    let lane = if v < tail_start {
                        ((v - b * BLK) % 128) / 2
                    } else {
                        (v - tail_start) % 64
                    };
                    let mut x = (l - m) * inv_t;
                    if x < -30.0 {
                        x = -30.0;
                    }
                    let w = mexp(x);
                    for (acc_row, &t_val) in acc.iter_mut().zip(tv.iter()) {
                        if l >= t_val {
                            acc_row[lane] += w;
                        }
                    }
                }
                for j in 0..NTH {
                    tot[j] += reduce64(&acc[j]);
                }
            }
            tot
        });
    }

    let mut tau = st.lo;
    if (dev.i[3] & F_MINP) != 0 {
        let km = key_ceil(m + min_p_cut);
        if km > tau {
            tau = km;
        }
    }
    let thr = val_of_key(tau);

    // Position-keyed Gumbel-max draw in strictly ascending token ID order.
    if !thr.is_finite() || thr < thr_a || thr > m {
        return ShortlistOutcome::Fallback(FallbackReason::EmptySupport);
    }
    let result = draw_candidates(active, dev, seq_pos, true, st, tau);
    if !result.z_best.is_finite() || result.z_best <= NEG {
        return ShortlistOutcome::Fallback(FallbackReason::EmptySupport);
    }
    ShortlistOutcome::Exact(result)
}

/// Request-level shortlist pick matching `qwen4::pick::Picker::pick` position and settings rules.
pub fn pick_from_shortlist(
    params: &GenParams,
    vocab: usize,
    row: &ShortlistRow,
    input_pos: u64,
) -> Result<ShortlistOutcome, String> {
    if !eligible(params, vocab as u64) {
        return Ok(ShortlistOutcome::Fallback(
            FallbackReason::UnsupportedParams,
        ));
    }
    let pos = u32::try_from(input_pos).map_err(|_| "Qwen4 sampler position overflow")?;
    let settings = sample_settings(vocab as u64, params);
    Ok(sample_shortlist(row, vocab, &settings, pos))
}

/// What the shortlist of a host-picked request's row proves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proof {
    /// The token the whole row's pick takes.
    Token(i32),
    /// Read the whole row: the shortlist can not decide it, or the whole row's pick fails and
    /// must say why.
    NeedRow,
    /// The row holds a NaN or an infinity.
    NonFinite,
}

/// The pick [`crate::sampler_penalty::pick_masked_at`] makes from the whole row (the request's
/// penalties, `logit_bias` and grammar mask, then its sampler), proven from the row's
/// shortlist. An adjustment never decreases as the raw logit grows
/// ([`crate::sampler_penalty::monotone`]), so a token outside the shortlist (raw logit at most
/// `tail_max`) is at most its adjustment of `tail_max`: `tail_max` itself unless the penalties
/// or the bias touch it, and nothing when the mask admits no token outside the shortlist. A
/// greedy pick is proven when the best admitted entry is above that bound; a sampled one when
/// at least `top_k` admitted entries are above it (every support threshold the search tests at
/// or below the bound then counts at least `top_k` on both rows; with no bound both rows hold
/// the same admitted entries) and the support's threshold is above it, as in
/// [`sample_shortlist`]. `seq_pos` is the output's sequence index (the ledger's),
/// `noise_pos` the input row's (the draw's).
// TODO(rusty-bends-overhaul): Token(t) only when the whole adjusted row's pick is t: no unlisted token reaches the bound, and every pick that fails on the whole row is NeedRow.
#[allow(clippy::too_many_arguments)]
pub fn pick_adjusted(
    params: &GenParams,
    vocab: usize,
    row: &ShortlistRow,
    counts: &crate::sampler_penalty::PenaltyState,
    mask: Option<&crate::grammar::constraint::Mask>,
    seq_pos: u32,
    noise_pos: u32,
) -> Proof {
    use crate::sampler_penalty::{adjusted, touched, unorderable, BF16_NEG_INF};
    if row.nonfinite {
        return Proof::NonFinite;
    }
    if !eligible_adjusted(params, vocab as u64)
        || row.validate(vocab).is_err()
        || !counts.matches(seq_pos)
        || mask.is_some_and(|m| m.count() == 0)
    {
        return Proof::NeedRow;
    }
    let p = &params.penalties;
    let n = row.valid_count as usize;
    let ids = &row.ids[..n];
    let admitted = |id: u32| mask.is_none_or(|m| m.has(id));
    // the entries after the penalties and the mask
    let mut bits = Vec::with_capacity(n);
    for (&id, &raw) in ids.iter().zip(&row.bf16_bits[..n]) {
        let b = if admitted(id as u32) { adjusted(p, counts, id as u32, raw) } else { BF16_NEG_INF };
        if unorderable(b) {
            return Proof::NeedRow;
        }
        bits.push(b);
    }
    // a bound on every other admitted token after the penalties
    let listed = ids.iter().filter(|&&id| admitted(id as u32)).count() as u64;
    let others = row.tail_max_key != NEG_KEY && mask.is_none_or(|m| m.count() > listed);
    let (mut bound, mut bound_bits) = (f32::NEG_INFINITY, BF16_NEG_INF);
    if others {
        let tail = row.tail_max_bits;
        (bound, bound_bits) = (bf16_to_f32(tail), tail);
        for id in touched(p, counts) {
            if id as usize >= vocab || ids.contains(&(id as i32)) || !admitted(id) {
                continue;
            }
            let b = adjusted(p, counts, id, tail);
            if unorderable(b) {
                return Proof::NeedRow;
            }
            if bf16_to_f32(b) > bound {
                (bound, bound_bits) = (bf16_to_f32(b), b);
            }
        }
    }
    let emit = crate::verified::pen_emit_vocab(vocab as u64, p.vocab);
    let token = if params.temperature == 0.0 {
        // the lowest id of the largest admitted entry, above every other token
        let mut best: Option<(i32, f32)> = None;
        for (&id, &b) in ids.iter().zip(&bits) {
            if b == BF16_NEG_INF {
                continue;
            }
            let v = bf16_to_f32(b);
            if best.is_none_or(|(bid, bv)| v > bv || (v == bv && id < bid)) {
                best = Some((id, v));
            }
        }
        match best {
            Some((id, v)) if v > bound => id,
            _ => return Proof::NeedRow,
        }
    } else {
        // (with no bound every other token is refused: both rows count the same entries)
        let k = bounded_top_k(params.top_k, vocab as u64);
        if others && (bits.iter().filter(|&&b| bf16_to_f32(b) > bound).count() as u64) < k {
            return Proof::NeedRow;
        }
        let dev = sample_settings(vocab as u64, params);
        if !dev_supported(&dev) {
            return Proof::NeedRow;
        }
        match sample_entries(ids, &bits, bound, bound_bits, vocab, &dev, noise_pos) {
            ShortlistOutcome::Exact(r) => r.token as i32,
            ShortlistOutcome::NonFinite => return Proof::NonFinite,
            ShortlistOutcome::Fallback(_) => return Proof::NeedRow,
        }
    };
    let entry = ids.iter().position(|&id| id == token).map(|i| bits[i]);
    if token < 0 || token as u64 >= emit || entry.is_none_or(|b| b == BF16_NEG_INF) {
        return Proof::NeedRow;
    }
    Proof::Token(token)
}

// Pinned TPC ABI and HBM layout

/// Disjoint cache-line-aligned HBM scratch layout for Stage 1 intermediates (`pk`, `pi`, `pm`)
/// and Stage 2 compact output (`out`). Shared across all widths `1..=max_rows` (never concurrent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ScratchLayout {
    pub max_rows: u64,
    pub pk_offset: u64,
    pub pi_offset: u64,
    pub pm_offset: u64,
    pub out_offset: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BoundScratch {
    pub pk: Span,
    pub pi: Span,
    pub pm: Span,
    pub out: Span,
}

impl ScratchLayout {
    // TODO(rusty-bends-overhaul): Stage 1 intermediates and Stage 2 output are disjoint,
    // cache-line aligned, and page-rounded within `total_bytes`.
    pub(super) fn for_max_rows(max_rows: u64) -> Result<Self, String> {
        if !SHORTLIST_WIDTHS.contains(&max_rows) {
            return Err(format!("unsupported shortlist max_rows {max_rows}"));
        }
        let chunk_plane = 4u64
            .checked_mul(SHORTLIST_K as u64)
            .and_then(|n| n.checked_mul(SHORTLIST_CH as u64))
            .and_then(|n| n.checked_mul(max_rows))
            .ok_or("shortlist plane overflow")?;
        let out_plane = SHORTLIST_ROW_BYTES
            .checked_mul(max_rows)
            .ok_or("shortlist output overflow")?;
        if !chunk_plane.is_multiple_of(CACHE_LINE) || !out_plane.is_multiple_of(CACHE_LINE) {
            return Err("shortlist scratch plane not cache-line aligned".into());
        }
        let pk_offset = 0;
        let pi_offset = chunk_plane;
        let pm_offset = pi_offset
            .checked_add(chunk_plane)
            .ok_or("shortlist pm offset overflow")?;
        let out_offset = pm_offset
            .checked_add(chunk_plane)
            .ok_or("shortlist out offset overflow")?;
        let total_bytes = out_offset
            .checked_add(out_plane)
            .and_then(|n| n.checked_next_multiple_of(PAGE_BYTES))
            .ok_or("shortlist total size overflow")?;
        Ok(Self {
            max_rows,
            pk_offset,
            pi_offset,
            pm_offset,
            out_offset,
            total_bytes,
        })
    }

    pub(super) fn bind(&self, base: Span, rows: u64) -> Result<BoundScratch, String> {
        if !SHORTLIST_WIDTHS.contains(&rows) || rows > self.max_rows {
            return Err(format!(
                "shortlist width {rows} outside 1..={}",
                self.max_rows
            ));
        }
        if !base.address().is_multiple_of(CACHE_LINE) || base.bytes() < self.total_bytes {
            return Err("invalid shortlist scratch span".into());
        }
        let chunk_bytes = 4 * SHORTLIST_K as u64 * SHORTLIST_CH as u64 * rows;
        let out_bytes = SHORTLIST_ROW_BYTES * rows;
        let sub = |off, len| base.subspan(off, len).map_err(|e| e.to_string());
        let bound = BoundScratch {
            pk: sub(self.pk_offset, chunk_bytes)?,
            pi: sub(self.pi_offset, chunk_bytes)?,
            pm: sub(self.pm_offset, chunk_bytes)?,
            out: sub(self.out_offset, out_bytes)?,
        };
        let all = [bound.pk, bound.pi, bound.pm, bound.out];
        for i in 0..all.len() {
            if !all[i].address().is_multiple_of(CACHE_LINE) {
                return Err("unaligned shortlist subspan".into());
            }
            for j in (i + 1)..all.len() {
                if all[i].overlaps(all[j]) {
                    return Err("overlapping shortlist scratch spans".into());
                }
            }
        }
        Ok(bound)
    }
}

/// Pinned Stage-1 + Stage-2 TPC program contracts for `rows` in `{1, 2, 4, 8}`,
/// using explicit SHA-384 `.text` pins `[stage1, stage2]`.
// TODO(rusty-bends-overhaul): Every width binds exact dense `[248320, T]` BF16 input,
// `[64, 24, T]` intermediates, `[64, 3, T]` output, exact scalars `[24, 1940]` / `[24]`,
// and whole-box index spaces covering every point once within 24 TPCs.
pub(super) fn programs_with_pins(
    rows: u64,
    text_pins: [[u8; 48]; 2],
) -> Result<[Program; 2], String> {
    const _: () = assert!(SHORTLIST_VB.div_ceil(SHORTLIST_CH) <= STAGE1_MAX_NV);
    const _: () = assert!(SHORTLIST_CH <= STAGE2_MAX_CH);
    macro_rules! pair {
        ($t:literal) => {{
            const S1_ABI: Signature = Signature::new(
                &[Input(Bf16), Output(I32), Output(I32), Output(I32)],
                &[
                    &[SHORTLIST_VOCAB as u32, $t],
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                ],
                &[SHORTLIST_CH as u32, SHORTLIST_VB as u32],
                grid([SHORTLIST_CH as u32 * $t, 1], $t),
            );
            const S2_ABI: Signature = Signature::new(
                &[Input(I32), Input(I32), Input(I32), Output(I32)],
                &[
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                    &[SHORTLIST_K as u32, SHORTLIST_CH as u32, $t],
                    &[SHORTLIST_K as u32, 3, $t],
                ],
                &[SHORTLIST_CH as u32],
                grid([$t, 1], 1),
            );
            [
                S1_ABI.program(STAGE1_FILE, text_pins[0], |a, s, g| S1_ABI.check(a, s, g)),
                S2_ABI.program(STAGE2_FILE, text_pins[1], |a, s, g| S2_ABI.check(a, s, g)),
            ]
        }};
    }
    Ok(match rows {
        1 => pair!(1),
        2 => pair!(2),
        4 => pair!(4),
        8 => pair!(8),
        _ => return Err(format!("no Direct shortlist ABI for {rows} rows")),
    })
}

/// Validates and builds the exact Stage-1 and Stage-2 dense `Tensor` argument vectors.
pub(super) fn bind_tensors(
    rows: u64,
    logits: Span,
    scratch: BoundScratch,
    progs: &[Program; 2],
) -> Result<(Vec<Tensor>, Vec<Tensor>), PacketError> {
    if [scratch.pk, scratch.pi, scratch.pm, scratch.out]
        .iter()
        .any(|s| s.overlaps(logits))
    {
        return Err(PacketError::Address);
    }
    let t = u32::try_from(rows).map_err(|_| PacketError::Job)?;
    let s1_args = vec![
        Tensor::dense(logits, &[SHORTLIST_VOCAB as u32, t])?,
        Tensor::dense(scratch.pk, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
        Tensor::dense(scratch.pi, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
        Tensor::dense(scratch.pm, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
    ];
    let s2_args = vec![
        Tensor::dense(scratch.pk, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
        Tensor::dense(scratch.pi, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
        Tensor::dense(scratch.pm, &[SHORTLIST_K as u32, SHORTLIST_CH as u32, t])?,
        Tensor::dense(scratch.out, &[SHORTLIST_K as u32, 3, t])?,
    ];
    (progs[0].spec.validate)(&s1_args, progs[0].scalars, &progs[0].space)?;
    (progs[1].spec.validate)(&s2_args, progs[1].scalars, &progs[1].space)?;
    Ok((s1_args, s2_args))
}

/// Loaded (and pre-verified) ELF bytes for the two shortlist stages, kept outside the card owner
/// so missing or mismatched `.o` files fail before opening `/dev/accel/accel0`.
pub(super) struct Objects {
    stage1: Vec<u8>,
    stage2: Vec<u8>,
}

impl Objects {
    /// Old kernel directories have neither object. Partial installs,
    /// dangling links and invalid images must fail before device setup.
    // TODO(rusty-bends-overhaul): a launch requires both pinned binaries.
    pub(super) fn load_if_present(kernels_dir: &Path) -> DirectResult<Option<Self>> {
        let absent = |file: &str| {
            kernels_dir
                .join(file)
                .symlink_metadata()
                .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
        };
        if absent(STAGE1_FILE) && absent(STAGE2_FILE) {
            return Ok(None);
        }
        let obj = Self {
            stage1: experts::object(kernels_dir, STAGE1_FILE)?,
            stage2: experts::object(kernels_dir, STAGE2_FILE)?,
        };
        obj.authenticate(1)?;
        Ok(Some(obj))
    }

    pub(super) fn authenticate(
        &self,
        rows: u64,
    ) -> DirectResult<([Program; 2], [Authenticated<'_>; 2])> {
        let progs = programs_with_pins(rows, TEXT_PINS)?;
        let k1 = experts::checked(&self.stage1, STAGE1_FILE, progs[0].spec)?;
        let k2 = experts::checked(&self.stage2, STAGE2_FILE, progs[1].spec)?;
        // Both shortlist stages are pure integer kernels: zero SFU LUTs, 80 KiB Large VLM.
        if k1.needs_h6() || k1.small_vlm() || k2.needs_h6() || k2.small_vlm() {
            return Err("shortlist kernels must use Large VLM with zero H6/SFU LUTs".into());
        }
        Ok((progs, [k1, k2]))
    }
}

/// Selects the matching `DagSession::prepare_*` mode for each Direct owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrepareMode {
    Grouped,
    MixedPipeline,
    TiledMixedPipeline,
}

/// Prepared on-card shortlist extractor (`stage1 -> stage2`) for one Direct session.
pub(super) struct DeviceShortlist {
    scratch: ResidentBuffer,
    layout: ScratchLayout,
    programs: Vec<(u64, PreparedDag)>,
}

impl DeviceShortlist {
    // TODO(rusty-bends-overhaul): Scratch HBM is disjoint from every bound logits span,
    // zero-initialized at load, and each prepared DAG runs only Stage 1 -> Stage 2 on TPC.
    pub(super) fn prepare(
        session: &mut DagSession,
        lease: &Lease,
        objects: &Objects,
        logits_by_width: &[(u64, Span)],
        max_rows: u64,
        mode: PrepareMode,
    ) -> DirectResult<Self> {
        if logits_by_width.is_empty() {
            return Err("shortlist requires at least one width".into());
        }
        lease.verify()?;
        let layout = ScratchLayout::for_max_rows(max_rows)?;
        let scratch = session
            .alloc_hbm(layout.total_bytes)
            .map_err(|e| format!("allocate shortlist HBM: {e}"))?;
        let zeros = vec![0u8; layout.total_bytes as usize];
        session.upload(scratch, &zeros)?;
        if session.download(scratch)? != zeros {
            return Err("shortlist scratch zero-init readback mismatch".into());
        }
        let (_, [auth1, auth2]) = objects.authenticate(logits_by_width[0].0)?;
        let h1 = session
            .stage_kernel(&auth1)
            .map_err(|e| format!("stage {STAGE1_FILE}: {e}"))?;
        let h2 = session
            .stage_kernel(&auth2)
            .map_err(|e| format!("stage {STAGE2_FILE}: {e}"))?;
        let mut programs = Vec::with_capacity(logits_by_width.len());
        for &(rows, logits_span) in logits_by_width {
            lease.before_program()?;
            let bound = layout.bind(scratch.span(), rows)?;
            let (progs, [k1, k2]) = objects.authenticate(rows)?;
            let (s1_args, s2_args) = bind_tensors(rows, logits_span, bound, &progs)
                .map_err(|e| format!("shortlist T={rows} tensors: {e}"))?;
            let build = |binder: &g2cf_exec::runtime::dag::DagBinder<'_>| {
                let l1 = binder.tpc_launch(
                    h1,
                    &k1,
                    &s1_args,
                    progs[0].scalars,
                    progs[0].space,
                    Cache::Prefetch,
                )?;
                let l2 = binder.tpc_launch(
                    h2,
                    &k2,
                    &s2_args,
                    progs[1].scalars,
                    progs[1].space,
                    Cache::Prefetch,
                )?;
                Ok(vec![
                    Node {
                        op: Operation::Tpc(l1),
                        after: vec![],
                    },
                    Node {
                        op: Operation::Tpc(l2),
                        after: vec![0],
                    },
                ])
            };
            let dag = match mode {
                PrepareMode::Grouped => session.prepare_grouped(build),
                PrepareMode::MixedPipeline => session.prepare_mixed_pipeline(build),
                PrepareMode::TiledMixedPipeline => session.prepare_tiled_mixed_pipeline(build),
            }
            .map_err(|e| format!("prepare shortlist T={rows}: {e}"))?;
            if dag.uses_compact_mme() || dag.increments() == 0 {
                return Err(format!("unexpected shortlist T={rows} DAG plan").into());
            }
            session.verify_program(&dag)?;
            programs.push((rows, dag));
        }
        Ok(Self {
            scratch,
            layout,
            programs,
        })
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> DirectResult<()> {
        for (_, dag) in &self.programs {
            session.verify_program(dag)?;
        }
        Ok(())
    }

    /// Runs Stage 1 -> Stage 2 for `rows` (`1`, `2`, `4`, or `8`) and downloads ONLY
    /// `rows * 768` bytes (`0.75 KiB/row` vs `485 KiB/row`).
    pub(super) fn extract(
        &self,
        session: &mut DagSession,
        lease: &Lease,
        rows: u64,
    ) -> DirectResult<Vec<ShortlistRow>> {
        let (_, dag) = self
            .programs
            .iter()
            .find(|(w, _)| *w == rows)
            .ok_or_else(|| format!("missing shortlist program for T={rows}"))?;
        lease.verify()?;
        let r = session.run(dag)?;
        if r.compute_increments != dag.increments()
            || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, 0)
        {
            return Err(format!(
                "shortlist T={rows} unexpected completion report: inc={}/{} mme={}/{}/{}",
                r.compute_increments,
                dag.increments(),
                r.mme_patched,
                r.mme_skipped,
                r.mme_passthrough
            )
            .into());
        }
        lease.verify()?;
        let bytes = session.download_range(
            self.scratch,
            self.layout.out_offset,
            rows * SHORTLIST_ROW_BYTES,
        )?;
        if bytes.len() as u64 != rows * SHORTLIST_ROW_BYTES {
            return Err("short shortlist D2H readback".into());
        }
        bytes
            .chunks_exact(SHORTLIST_ROW_BYTES as usize)
            .map(|chunk| {
                ShortlistRow::from_device_bytes(chunk, SHORTLIST_VOCAB).map_err(Into::into)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "shortlist/tests.rs"]
mod tests;

//! Shared family-agnostic draft-only FP8 shortlist LM head, host-side adaptive OOV gate,
//! and 24-core on-card coupled Gumbel-max / greedy sampler.
//!
//! Large-vocabulary models (e.g. `262,144` tokens) pay `~2.95 GiB` per full BF16 LM-head pass,
//! evaluated once per autoregressive draft depth. Because the target verifier always keeps its
//! untouched full-vocabulary BF16/FP32 head, a drafter can evaluate a frequency-balanced
//! `65,536..=98,304`-token shortlist (or full FP8 head) in Gaudi 2 `fp8_143` with exact per-row
//! power-of-two weight scales and an on-card 24-core coupled sampler (`samp_noise.h` keyed by
//! full-vocabulary token IDs via `vocab_map`, matching [`crate::sampler::sample_row`] bit-for-bit).
//!
//! Multilingual fairness:
//! 1. Shortlist selection follows the tokenizer's natural multilingual frequency order (special
//!    tokens + all 256 single bytes + ascending BPE merge-frequency ranks) without English/ASCII-only
//!    filtering.
//! 2. [`DraftShortlistGate`] tracks each request's observed shortlist coverage over tokens seen so
//!    far (host-side, no fixed language list). Whenever a request's observed OOV rate exceeds
//!    `max_oov_rate`, drafting for that request switches seamlessly to the full head (full FP8 if
//!    resident, else full BF16) while keeping 100% K=0 identical target verification.

use std::collections::VecDeque;
use std::path::Path;

use g2cf_exec::{
    arena::Span,
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    tpc::{Element, IndexSpace, KernelSpec, Launch, Operand, Tensor},
};

use crate::engine::direct_abi::{pin, Pinned};
use crate::fp8::{
    bf16_to_f32, f32_to_bf16_rne, f32_to_e4m3, pow2_ceil, weight_scale_quotient, MIN_WEIGHT_SCALE,
};
use crate::sampler::{
    key_ceil, key_of, row_key, search_step, val_of_key, DevSampleParams, SampleResult, SearchState,
    F_COUPLED, F_DTRUNC, F_GREEDY, F_MINP, F_TOPP, NEG, NIT, NTH,
};
use crate::tokenizer::tekken::{tekken_vocab_bytes, TEKKEN_FILE};

/// Environment variable selecting the draft-only FP8 shortlist size (`0`/`off`/`full` = disable
/// shortlist and use full BF16 head; `fp8`/`full-fp8` = full-vocab FP8 head; `groups` = the grouped head ([`groups`]); or a multiple of
/// `256` in `65,536..=131,072` / `full_vocab`; unset = the full BF16 head: a fixed
/// shortlist drops many tokens of most languages).
pub const DRAFT_SHORTLIST_ENV: &str = "GAUDIUM_DRAFT_SHORTLIST";

/// Optional environment variable setting the maximum observed request OOV fraction in `[0.0, 1.0]`
/// before [`DraftShortlistGate`] switches that request to the full head (`off` disables fallback).
pub const DRAFT_SHORTLIST_MAX_OOV_ENV: &str = "GAUDIUM_DRAFT_SHORTLIST_MAX_OOV";

/// Optional environment variable controlling whether to keep the full vocabulary in FP8-143 behind
/// the shortlist prefix so OOV-triggered fallback runs full FP8 (`2x` faster than BF16) instead of
/// falling back to BF16 (`1` = on, `0` = shortlist rows only; default `1` when full FP8 <= 2 GiB).
pub const DRAFT_SHORTLIST_FULL_FP8_ENV: &str = "GAUDIUM_DRAFT_SHORTLIST_FULL_FP8";

/// Minimum allowed nonzero draft shortlist vocabulary size (sub-64K clips too many tokens).
pub const MIN_DRAFT_SHORTLIST_VOCAB: usize = 65_536;
/// Maximum allowed partial draft shortlist vocabulary size (above this, use full vocab).
pub const MAX_DRAFT_SHORTLIST_VOCAB: usize = 131_072;
/// Required column/row alignment for FP8 MME GEMM and 128-element sampler blocks.
pub const DRAFT_SHORTLIST_ALIGN: usize = 256;
/// Default maximum observed request OOV fraction before falling back to full head (host-side).
pub const DEFAULT_SHORTLIST_MAX_OOV: f32 = 0.08;
/// Minimum observed tokens on a request before switching off shortlist.
pub const DEFAULT_SHORTLIST_MIN_SAMPLES: usize = 8;
/// Sliding window length (in recent committed tokens) for mid-conversation script switches.
pub const DEFAULT_SHORTLIST_WINDOW: usize = 64;
/// Sampler block size matching `BLK` in `draft_shortlist_head_gaudi2.c` and `sampler.rs`.
pub const DRAFT_SAMP_BLK: u32 = 1024;
/// Size in bytes of the single-cache-line sampler control block (`32 x i32`).
pub const DRAFT_SAMP_CTRL_BYTES: u64 = 128;

const CACHE_LINE: u64 = 128;

pub mod groups;
const MAX_FULL_FP8_AUTO_BYTES: u64 = 2u64 << 30;

/// Resolved draft LM-head configuration for a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftShortlistConfig {
    /// Active shortlist prefix size (`0` = disabled / BF16 full head; `== full_vocab` = full FP8).
    pub shortlist_vocab: usize,
    /// Total rows stored in the resident FP8 head (`0`, `shortlist_vocab`, or `full_vocab`).
    pub resident_fp8_vocab: usize,
    /// The grouped head ([`groups`]) in place of an FP8 prefix.
    pub groups: Option<groups::GroupShape>,
}

impl DraftShortlistConfig {
    pub const fn disabled() -> Self {
        Self { shortlist_vocab: 0, resident_fp8_vocab: 0, groups: None }
    }

    /// Card memory of the head of this configuration.
    pub fn weight_bytes(&self, dim: u64, full_vocab: usize) -> Result<u64, String> {
        match self.groups {
            Some(shape) => Ok(groups::GroupsPlan::new(shape, dim, full_vocab)?.total_bytes),
            None => draft_shortlist_weight_bytes(dim, self.resident_fp8_vocab),
        }
    }

    pub const fn has_fp8_head(&self) -> bool {
        self.resident_fp8_vocab > 0
    }

    pub const fn has_partial_shortlist(&self) -> bool {
        self.shortlist_vocab > 0 && self.shortlist_vocab < self.resident_fp8_vocab
            || (self.shortlist_vocab > 0 && self.resident_fp8_vocab == self.shortlist_vocab)
    }

    pub const fn has_full_fp8(&self, full_vocab: usize) -> bool {
        self.resident_fp8_vocab == full_vocab && full_vocab > 0
    }
}

/// Exact HBM byte requirement (rounded up to 4 KiB) for a resident FP8 draft head
/// (`w_fp8 [V, D]` + `w_scale [V]` BF16 + optional `vocab_map [V]` I32), or `0` when `vocab == 0`.
pub fn draft_shortlist_weight_bytes_with_map(
    dim: u64,
    vocab: usize,
    include_vocab_map: bool,
) -> Result<u64, String> {
    if vocab == 0 {
        return Ok(0);
    }
    let v = vocab as u64;
    let w_fp8 = v
        .checked_mul(dim)
        .ok_or("draft shortlist w_fp8 byte overflow")?;
    let w_scale = v.checked_mul(2).ok_or("draft shortlist w_scale overflow")?;
    let vmap = if include_vocab_map {
        v.checked_mul(4).ok_or("draft shortlist vocab_map overflow")?
    } else {
        0
    };
    let total = w_fp8
        .checked_add(w_scale)
        .and_then(|x| x.checked_add(vmap))
        .and_then(|x| x.checked_add(4096))
        .ok_or("draft shortlist total bytes overflow")?;
    Ok(total.next_multiple_of(4096))
}

/// Conservative HBM byte requirement (including `vocab_map`) for pre-open memory planning.
pub fn draft_shortlist_weight_bytes(dim: u64, vocab: usize) -> Result<u64, String> {
    draft_shortlist_weight_bytes_with_map(dim, vocab, true)
}

/// Parses a draft shortlist size specification (`None`, `"0"`/`"off"`/`"full"` = the full BF16 head,
/// `"fp8"`/`"full-fp8"` = full vocab in FP8, or a multiple of `256` in
/// `65,536..=131,072` or equal to `full_vocab_size`).
// TODO(rusty-bends-overhaul): every nonzero returned size satisfies
// `MIN_DRAFT_SHORTLIST_VOCAB <= v <= full_vocab_size` and `v % DRAFT_SHORTLIST_ALIGN == 0`.
pub fn parse_draft_shortlist_vocab(
    raw: Option<&str>,
    full_vocab_size: usize,
) -> Result<usize, String> {
    let val = raw.unwrap_or_default().trim();
    if val.is_empty() {
        return Ok(0);
    }
    match val.to_ascii_lowercase().as_str() {
        "0" | "off" | "none" | "full" | "false" => return Ok(0),
        "fp8" | "full-fp8" | "full_fp8" => {
            if !full_vocab_size.is_multiple_of(DRAFT_SHORTLIST_ALIGN) {
                return Err(format!(
                    "{DRAFT_SHORTLIST_ENV}={val} requires full_vocab_size {full_vocab_size} multiple of {DRAFT_SHORTLIST_ALIGN}"
                ));
            }
            return Ok(full_vocab_size);
        }
        _ => {}
    }
    let parsed: usize = val.parse().map_err(|_| {
        format!(
            "invalid {DRAFT_SHORTLIST_ENV}='{val}' (expected 0/off/full/full-fp8/groups or integer in {MIN_DRAFT_SHORTLIST_VOCAB}..={MAX_DRAFT_SHORTLIST_VOCAB} or {full_vocab_size})"
        )
    })?;
    if parsed == 0 {
        return Ok(0);
    }
    if parsed < MIN_DRAFT_SHORTLIST_VOCAB {
        return Err(format!(
            "{DRAFT_SHORTLIST_ENV}={parsed} is below minimum {MIN_DRAFT_SHORTLIST_VOCAB} (use 0 for full BF16, full-fp8, or {MIN_DRAFT_SHORTLIST_VOCAB}..={MAX_DRAFT_SHORTLIST_VOCAB})"
        ));
    }
    if parsed > full_vocab_size {
        return Err(format!(
            "{DRAFT_SHORTLIST_ENV}={parsed} exceeds model vocab size {full_vocab_size}"
        ));
    }
    if parsed > MAX_DRAFT_SHORTLIST_VOCAB && parsed != full_vocab_size {
        return Err(format!(
            "{DRAFT_SHORTLIST_ENV}={parsed} exceeds maximum partial shortlist {MAX_DRAFT_SHORTLIST_VOCAB} (use full-fp8 for {full_vocab_size})"
        ));
    }
    if !parsed.is_multiple_of(DRAFT_SHORTLIST_ALIGN) {
        return Err(format!(
            "{DRAFT_SHORTLIST_ENV}={parsed} must be a multiple of {DRAFT_SHORTLIST_ALIGN}"
        ));
    }
    Ok(parsed)
}

/// The configuration for the values of [`DRAFT_SHORTLIST_ENV`] and [`DRAFT_SHORTLIST_FULL_FP8_ENV`].
pub fn draft_shortlist_config(
    dim: u64,
    full_vocab_size: usize,
    head: Option<&str>,
    full_fp8: Option<&str>,
) -> Result<DraftShortlistConfig, String> {
    if head.is_some_and(|v| v.trim().eq_ignore_ascii_case("groups")) {
        let shape = groups::GroupShape::DEFAULT;
        shape.max_tiles(full_vocab_size)?;
        return Ok(DraftShortlistConfig { groups: Some(shape), ..DraftShortlistConfig::disabled() });
    }
    let shortlist_vocab = parse_draft_shortlist_vocab(head, full_vocab_size)?;
    if shortlist_vocab == 0 {
        return Ok(DraftShortlistConfig::disabled());
    }
    if shortlist_vocab == full_vocab_size {
        return Ok(DraftShortlistConfig {
            shortlist_vocab,
            resident_fp8_vocab: full_vocab_size,
            groups: None,
        });
    }
    let want_full_fp8 = match full_fp8 {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => full_vocab_size.is_multiple_of(DRAFT_SHORTLIST_ALIGN),
        Some(other) => {
            return Err(format!(
                "invalid {DRAFT_SHORTLIST_FULL_FP8_ENV}='{other}' (expected 0 or 1)"
            ));
        }
        None => {
            full_vocab_size.is_multiple_of(DRAFT_SHORTLIST_ALIGN)
                && draft_shortlist_weight_bytes_with_map(dim, full_vocab_size, false)?
                    <= MAX_FULL_FP8_AUTO_BYTES
        }
    };
    Ok(DraftShortlistConfig {
        shortlist_vocab,
        resident_fp8_vocab: if want_full_fp8 { full_vocab_size } else { shortlist_vocab },
        groups: None,
    })
}

/// Parses [`DRAFT_SHORTLIST_MAX_OOV_ENV`] (`None` = default `0.08`, `"off"`/`"1.0"` = disable
/// adaptive fallback, or float in `[0.0, 1.0]`).
pub fn parse_shortlist_max_oov(raw: Option<&str>) -> Result<f32, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_SHORTLIST_MAX_OOV);
    };
    if matches!(s.to_ascii_lowercase().as_str(), "off" | "none" | "disable" | "disabled") {
        return Ok(1.0);
    }
    let v: f32 = s.parse().map_err(|_| {
        format!("invalid {DRAFT_SHORTLIST_MAX_OOV_ENV}='{s}' (expected float in 0.0..=1.0 or 'off')")
    })?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!(
            "{DRAFT_SHORTLIST_MAX_OOV_ENV}={v} out of range 0.0..=1.0"
        ));
    }
    Ok(v)
}

pub fn resolve_shortlist_max_oov() -> Result<f32, String> {
    parse_shortlist_max_oov(std::env::var(DRAFT_SHORTLIST_MAX_OOV_ENV).ok().as_deref())
}

/// Returns `true` iff `ids` is the exact identity prefix `0, 1, ..., ids.len() - 1`.
pub fn is_identity_prefix(ids: &[i32]) -> bool {
    ids.iter().enumerate().all(|(i, &id)| id == i as i32)
}

/// Selects `shortlist_vocab` unique token IDs in `0..full_vocab_size` from `(num_special_tokens,
/// regular_token_bytes)` in multilingual-fair frequency order:
/// 1. All special/control tokens (`0..num_special_tokens`),
/// 2. All single-byte tokens (`bytes.len() == 1`, guarantees byte fallback for every UTF-8 byte),
/// 3. All remaining tokens in ascending BPE merge-frequency rank order (natural multilingual
///    distribution across Latin, Cyrillic, CJK, code, JSON, and other scripts — no ASCII-only bias).
///
/// The returned IDs are sorted strictly ascending so lowest-ID tie breaking matches full argmax.
// TODO(rusty-bends-overhaul): returned vector has exact length `shortlist_vocab`, strictly
// ascending unique IDs, and every ID lies in `0..full_vocab_size`.
pub fn select_draft_shortlist_ids_from_vocab_bytes(
    full_vocab_size: usize,
    num_special_tokens: usize,
    regular_token_bytes: &[Vec<u8>],
    shortlist_vocab: usize,
) -> Result<Vec<i32>, String> {
    if shortlist_vocab == 0 || shortlist_vocab > full_vocab_size {
        return Err(format!(
            "draft shortlist size {shortlist_vocab} invalid for full_vocab_size {full_vocab_size}"
        ));
    }
    if !shortlist_vocab.is_multiple_of(128) {
        return Err(format!(
            "draft shortlist size {shortlist_vocab} must be a multiple of 128"
        ));
    }
    let mut picked = vec![false; full_vocab_size];
    let mut ids = Vec::with_capacity(shortlist_vocab);
    let mut take = |id: usize| -> bool {
        if ids.len() >= shortlist_vocab {
            return true;
        }
        if id < full_vocab_size && !picked[id] {
            picked[id] = true;
            ids.push(id as i32);
        }
        ids.len() >= shortlist_vocab
    };

    // Tier 1: special tokens (EOS, BOS, chat/tool/thinking delimiters).
    for id in 0..num_special_tokens.min(full_vocab_size) {
        if take(id) {
            break;
        }
    }
    // Tier 2: all single-byte tokens (guarantees byte coverage for every UTF-8 byte).
    for (rank, bytes) in regular_token_bytes.iter().enumerate() {
        if bytes.len() == 1 && take(num_special_tokens + rank) {
            break;
        }
    }
    // Tier 3: remaining tokens in ascending BPE frequency rank order (multilingual fair).
    for rank in 0..regular_token_bytes.len() {
        if take(num_special_tokens + rank) {
            break;
        }
    }
    // Safety fallback if regular_token_bytes had fewer entries than full_vocab_size.
    for id in 0..full_vocab_size {
        if take(id) {
            break;
        }
    }
    if ids.len() != shortlist_vocab {
        return Err(format!(
            "draft shortlist selected {} IDs, expected {shortlist_vocab}",
            ids.len()
        ));
    }
    ids.sort_unstable();
    Ok(ids)
}

/// Selects `shortlist_vocab` token IDs for `model_dir` (reads `tekken.json` when present;
/// falls back cleanly to ascending `0..shortlist_vocab` for other tokenizers / synthetic fixtures).
pub fn select_draft_shortlist_ids(
    model_dir: Option<&Path>,
    full_vocab_size: usize,
    shortlist_vocab: usize,
) -> Result<Vec<i32>, String> {
    if shortlist_vocab == 0 || shortlist_vocab > full_vocab_size {
        return Err(format!(
            "draft shortlist size {shortlist_vocab} invalid for full_vocab_size {full_vocab_size}"
        ));
    }
    if shortlist_vocab == full_vocab_size {
        return Ok((0..full_vocab_size as i32).collect());
    }
    if let Some(dir) = model_dir {
        if dir.join(TEKKEN_FILE).is_file() {
            let (num_special, regular) = tekken_vocab_bytes(dir)
                .map_err(|e| format!("draft shortlist read {TEKKEN_FILE}: {e}"))?;
            return select_draft_shortlist_ids_from_vocab_bytes(
                full_vocab_size,
                num_special,
                &regular,
                shortlist_vocab,
            );
        }
    }
    Ok((0..shortlist_vocab as i32).collect())
}

/// Builds the full-vocabulary row permutation `[shortlist_ids | remaining_ids_ascending]` so the
/// first `shortlist_ids.len()` rows are the exact shortlist prefix and all `full_vocab_size` rows
/// cover the full vocabulary with zero duplication.
pub fn expand_shortlist_to_full_order(
    shortlist_ids: &[i32],
    full_vocab_size: usize,
) -> Result<Vec<i32>, String> {
    if shortlist_ids.len() > full_vocab_size {
        return Err("shortlist_ids longer than full_vocab_size".into());
    }
    if is_identity_prefix(shortlist_ids) {
        return Ok((0..full_vocab_size as i32).collect());
    }
    let mut seen = vec![false; full_vocab_size];
    let mut out = Vec::with_capacity(full_vocab_size);
    for &id in shortlist_ids {
        let uid = usize::try_from(id).map_err(|_| format!("negative shortlist id {id}"))?;
        if uid >= full_vocab_size || seen[uid] {
            return Err(format!("invalid or duplicate shortlist id {id}"));
        }
        seen[uid] = true;
        out.push(id);
    }
    for (uid, &used) in seen.iter().enumerate() {
        if !used {
            out.push(uid as i32);
        }
    }
    Ok(out)
}

/// Packed host buffers ready to upload to a card's resident draft-head arena.
#[derive(Clone, Debug)]
pub struct PackedDraftShortlistHead {
    /// Active shortlist prefix length (`<= resident_vocab`).
    pub shortlist_vocab: u32,
    /// Total packed rows (`shortlist_vocab` or `full_vocab`).
    pub resident_vocab: u32,
    pub dim: u32,
    /// `true` iff `vocab_map_logical[i] == i` for every row `0..resident_vocab` (no HBM `vocab_map` needed).
    pub is_identity: bool,
    /// `[resident_vocab, dim]` Gaudi 2 `fp8_143` row-major weights (`1 B/wt`).
    pub w_fp8: Vec<u8>,
    /// `[resident_vocab]` exact upward power-of-two BF16 per-row weight scales (`2 B/row`).
    pub w_scale_bf16: Vec<u16>,
    /// `[resident_vocab]` full-vocabulary token IDs interleaved in 128-element even/odd blocks
    /// matching `draft_samp_gumbel_map_gaudi2.o` (`lanes 0..63 = 2*k`, `lanes 64..127 = 2*k+1`).
    pub vocab_map_interleaved: Vec<i32>,
    /// Logical full-vocabulary token IDs for every packed row (`len == resident_vocab`).
    pub vocab_map_logical: Vec<i32>,
}

/// Quantizes the ordered rows `ordered_ids` of a BF16 LM-head `[full_vocab, dim]` into Gaudi 2
/// `fp8_143` weights with exact zero-clip upward power-of-two per-row BF16 weight scales.
// TODO(rusty-bends-overhaul): every row's scale is a finite positive power of two >= MIN_WEIGHT_SCALE
// so no weight clips in e4m3; `vocab_map_interleaved` bijectively encodes `ordered_ids` in 128-blocks.
pub fn pack_shortlist_head_fp8(
    raw_bf16: &[u8],
    full_vocab: usize,
    dim: usize,
    shortlist_vocab: usize,
    ordered_ids: &[i32],
) -> Result<PackedDraftShortlistHead, String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);
    pack_shortlist_head_fp8_with_threads(
        raw_bf16,
        full_vocab,
        dim,
        shortlist_vocab,
        ordered_ids,
        threads,
    )
}

/// Like [`pack_shortlist_head_fp8`], strictly bounded to at most `threads.clamp(1, 16)`
/// simultaneous worker threads (`threads == 1` executes inline with zero spawned OS threads).
pub fn pack_shortlist_head_fp8_with_threads(
    raw_bf16: &[u8],
    full_vocab: usize,
    dim: usize,
    shortlist_vocab: usize,
    ordered_ids: &[i32],
    threads: usize,
) -> Result<PackedDraftShortlistHead, String> {
    let v_res = ordered_ids.len();
    if v_res == 0
        || !v_res.is_multiple_of(128)
        || shortlist_vocab == 0
        || shortlist_vocab > v_res
        || !shortlist_vocab.is_multiple_of(128)
        || dim == 0
        || !dim.is_multiple_of(256)
    {
        return Err(format!(
            "pack_shortlist_head_fp8 invalid shortlist={shortlist_vocab} resident={v_res} dim={dim}"
        ));
    }
    let expected_bytes = full_vocab
        .checked_mul(dim)
        .and_then(|x| x.checked_mul(2))
        .ok_or("pack_shortlist_head_fp8 input byte overflow")?;
    if raw_bf16.len() != expected_bytes {
        return Err(format!(
            "pack_shortlist_head_fp8 input bytes {} != expected {expected_bytes}",
            raw_bf16.len()
        ));
    }
    for &id in ordered_ids {
        if id < 0 || (id as usize) >= full_vocab {
            return Err(format!("pack_shortlist_head_fp8 id {id} out of 0..{full_vocab}"));
        }
    }

    let mut w_fp8 = vec![0u8; v_res * dim];
    let mut w_scale_bf16 = vec![0u16; v_res];
    let threads = threads.clamp(1, 16);
    let rows_per_chunk = v_res.div_ceil(threads);
    let row_bytes_in = dim * 2;
    let pack_chunk = |out_w: &mut [u8], out_sc: &mut [u16], id_chunk: &[i32]| {
        for (local_r, &tok_id) in id_chunk.iter().enumerate() {
            let src_off = (tok_id as usize) * row_bytes_in;
            let src_row = &raw_bf16[src_off..src_off + row_bytes_in];
            let mut amax = 0.0f32;
            for c in 0..dim {
                let bits = u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]);
                let v = bf16_to_f32(bits).abs();
                if v > amax {
                    amax = v;
                }
            }
            let sc = pow2_ceil(weight_scale_quotient(amax).unwrap_or(MIN_WEIGHT_SCALE));
            let inv_sc = 1.0f32 / sc;
            out_sc[local_r] = f32_to_bf16_rne(sc);
            let dst_row = &mut out_w[local_r * dim..(local_r + 1) * dim];
            for c in 0..dim {
                let bits = u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]);
                dst_row[c] = f32_to_e4m3(bf16_to_f32(bits) * inv_sc);
            }
        }
    };

    if threads == 1 || rows_per_chunk >= v_res {
        pack_chunk(&mut w_fp8, &mut w_scale_bf16, ordered_ids);
    } else {
        crate::threads::scope_result(|scope| -> Result<(), String> {
            let mut chunks = w_fp8
                .chunks_mut(rows_per_chunk * dim)
                .zip(w_scale_bf16.chunks_mut(rows_per_chunk))
                .zip(ordered_ids.chunks(rows_per_chunk));
            let mine = chunks.next();
            let mut handles = Vec::new();
            for ((out_w, out_sc), id_chunk) in chunks {
                handles.push(scope.spawn(move || pack_chunk(out_w, out_sc, id_chunk)));
            }
            if let Some(((out_w, out_sc), id_chunk)) = mine {
                pack_chunk(out_w, out_sc, id_chunk);
            }
            let mut failed = false;
            for h in handles {
                if crate::threads::wait(h).is_err() {
                    failed = true;
                }
            }
            if failed {
                return Err("draft shortlist FP8 packer thread panicked".into());
            }
            Ok(())
        })?;
    }

    let is_identity = is_identity_prefix(ordered_ids);
    let mut vocab_map_interleaved = vec![0i32; v_res];
    for j in 0..(v_res / 128) {
        let base = j * 128;
        for k in 0..64 {
            vocab_map_interleaved[base + k] = ordered_ids[base + 2 * k];
            vocab_map_interleaved[base + 64 + k] = ordered_ids[base + 2 * k + 1];
        }
    }

    Ok(PackedDraftShortlistHead {
        shortlist_vocab: u32::try_from(shortlist_vocab).map_err(|_| "shortlist_vocab > u32")?,
        resident_vocab: u32::try_from(v_res).map_err(|_| "resident_vocab > u32")?,
        dim: u32::try_from(dim).map_err(|_| "dim > u32")?,
        is_identity,
        w_fp8,
        w_scale_bf16,
        vocab_map_interleaved,
        vocab_map_logical: ordered_ids.to_vec(),
    })
}

// ===========================================================================
// Host-side adaptive request-level OOV gate (no fixed language list!)
// ===========================================================================

/// Per-request sliding-window tracker of observed token shortlist membership.
#[derive(Clone, Debug, Default)]
pub struct ShortlistLaneTracker {
    recent_oov: VecDeque<u8>,
    oov_count: usize,
    total_seen: u64,
    total_oov: u64,
}

impl ShortlistLaneTracker {
    pub fn clear(&mut self) {
        self.recent_oov.clear();
        self.oov_count = 0;
        self.total_seen = 0;
        self.total_oov = 0;
    }

    pub fn window_len(&self) -> usize {
        self.recent_oov.len()
    }

    pub fn window_oov_rate(&self) -> f32 {
        if self.recent_oov.is_empty() {
            0.0
        } else {
            (self.oov_count as f32) / (self.recent_oov.len() as f32)
        }
    }

    pub fn total_seen(&self) -> u64 {
        self.total_seen
    }

    pub fn total_oov(&self) -> u64 {
        self.total_oov
    }
}

/// Script-agnostic host-side shortlist gate decided strictly from the tokens seen so far on each
/// request. Never consults a fixed language list, wall clock, or other lanes.
#[derive(Clone, Debug)]
pub struct DraftShortlistGate {
    in_shortlist: Vec<bool>,
    max_oov_rate: f32,
    min_samples: usize,
    window: usize,
}

impl DraftShortlistGate {
    pub fn new(
        full_vocab_size: usize,
        shortlist_ids: &[i32],
        max_oov_rate: f32,
        min_samples: usize,
        window: usize,
    ) -> Self {
        let mut in_shortlist = vec![false; full_vocab_size];
        for &id in shortlist_ids {
            if let Ok(uid) = usize::try_from(id) {
                if uid < full_vocab_size {
                    in_shortlist[uid] = true;
                }
            }
        }
        Self {
            in_shortlist,
            max_oov_rate: max_oov_rate.clamp(0.0, 1.0),
            min_samples: min_samples.max(1),
            window: window.max(1),
        }
    }

    pub fn default_from_ids(full_vocab_size: usize, shortlist_ids: &[i32], max_oov_rate: f32) -> Self {
        Self::new(
            full_vocab_size,
            shortlist_ids,
            max_oov_rate,
            DEFAULT_SHORTLIST_MIN_SAMPLES,
            DEFAULT_SHORTLIST_WINDOW,
        )
    }

    #[inline]
    pub fn contains(&self, token_id: i32) -> bool {
        usize::try_from(token_id)
            .ok()
            .and_then(|u| self.in_shortlist.get(u).copied())
            .unwrap_or(false)
    }

    pub fn record_token(&self, tracker: &mut ShortlistLaneTracker, token_id: i32) {
        let is_oov = u8::from(!self.contains(token_id));
        if tracker.recent_oov.len() >= self.window {
            if let Some(old) = tracker.recent_oov.pop_front() {
                tracker.oov_count = tracker.oov_count.saturating_sub(usize::from(old));
            }
        }
        tracker.recent_oov.push_back(is_oov);
        tracker.oov_count += usize::from(is_oov);
        tracker.total_seen += 1;
        tracker.total_oov += u64::from(is_oov);
    }

    pub fn record_tokens(&self, tracker: &mut ShortlistLaneTracker, token_ids: &[i32]) {
        for &tok in token_ids {
            self.record_token(tracker, tok);
        }
    }

    /// Returns `true` iff this request should draft using the shortlist head; `false` switches
    /// the request to the full head (still exact K=0 on target verify).
    // TODO(rusty-bends-overhaul): depends solely on the request's committed tokens in `tracker`
    // and static `in_shortlist` / `max_oov_rate` (deterministic across runs and cards).
    pub fn should_use_shortlist(&self, tracker: &ShortlistLaneTracker) -> bool {
        if self.max_oov_rate >= 1.0 {
            return true;
        }
        if tracker.recent_oov.len() < self.min_samples {
            return true;
        }
        tracker.window_oov_rate() <= self.max_oov_rate
    }

    pub fn max_oov_rate(&self) -> f32 {
        self.max_oov_rate
    }
}

// ===========================================================================
// Single-cache-line control block + pinned descriptors + generic DAG emitter
// ===========================================================================

/// Packs `DevSampleParams` and `base_seq_pos` into the 128-byte single-cache-line `ctrl` buffer
/// consumed by the on-card draft sampler kernels.
pub fn pack_draft_sample_ctrl(dev: &DevSampleParams, base_seq_pos: u32) -> [u8; 128] {
    let mut words = [0u32; 32];
    for j in 0..8 {
        words[j] = dev.f[j].to_bits();
        words[8 + j] = dev.i[j] as u32;
    }
    words[16] = base_seq_pos;
    let mut out = [0u8; 128];
    for (i, &w) in words.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// Packs a greedy (`F_GREEDY`, no noise, no truncation) 128-byte `ctrl` buffer.
pub fn pack_draft_sample_ctrl_greedy(base_seq_pos: u32) -> [u8; 128] {
    let dev = crate::sampler::SampleParams::default().to_dev(1);
    pack_draft_sample_ctrl(&dev, base_seq_pos)
}

/// Returns `true` iff `dev` needs the 8-round `top_k` / `top_p` search (`draft_samp_part/red`).
/// Pure greedy, pure temperature, and `min_p`-only (`T=1.0, min_p=0.005`) all return `false`!
pub const fn needs_search_rounds(dev: &DevSampleParams, role: i32) -> bool {
    let fl = dev.i[3];
    let tact = (fl & F_GREEDY) == 0 && (role == 0 || ((fl & F_COUPLED) != 0 && (fl & F_DTRUNC) != 0));
    tact && (dev.i[0] > 0 || (fl & F_TOPP) != 0)
}

// SHA-384 pins verified against rebuilt TPC `.o` files (`stale_s0=none`, all <= 18.4 KiB).
const DRAFT_RMSNORM_FP8_PIN: [u8; 48] = pin(
    "c302e23bf24ac285df10af53a60b74ab74c25563d7b17c3999d69dae777582d67cb59e1f1f2615fdf891a4e509b76e2b",
);
const DRAFT_SAMP_SCALE_BMAX_PIN: [u8; 48] = pin(
    "164c5538cdd1972382343d66fbbec497242f0171b4eeb42b2de7dcc9505be760449a48e7c0299ca734c36a6842a8a4d2",
);
const DRAFT_SAMP_BMAX_RAW_PIN: [u8; 48] = pin(
    "b010849b4e66eb12aaa35de6f74387e6f0220d8393ede291ebb4eed61bbfed4989d26be9941deebdb0c5db7fcff56feb",
);
const DRAFT_SAMP_INIT_PIN: [u8; 48] = pin(
    "207a2c9eac6e46226578ca22f9cbf3da0fb7a2d6c46902df88ba0d157cfc652d3e78e428473480df7b2f5f6d668fd9a7",
);
const DRAFT_SAMP_PART_PIN: [u8; 48] = pin(
    "97a52a7bd7c4791da18ac66cda0d182bd0129147d670861e9ad70f8ecf49faf048bc383a4c90f8e1e1c19d55028996d3",
);
const DRAFT_SAMP_RED_PIN: [u8; 48] = pin(
    "b7b5dd8774b64d274e499d7526d92734dcc9081a9fc9bab30f7a58ffee545db82ff1ddab71d9f1655fbd0996280efc94",
);
const DRAFT_SAMP_GUMBEL_MAP_PIN: [u8; 48] = pin(
    "57fb51222ec0f973c5120904ae3261cad7b4ba2027624edf5fb497578ee2aea6aec5b6c1a336ece017a5962fc6e71326",
);
const DRAFT_SAMP_GUMBEL_ID_PIN: [u8; 48] = pin(
    "b1cc92a5b00ebfaeecd43ee208b73628d13763cfe952cb89e36523a0fb75843c2119d8ad3d5ba4c52faa20b6526ffd4d",
);
const DRAFT_SAMP_FINAL_PIN: [u8; 48] = pin(
    "a975f533e3ecff78eea0b8869ac73abbf2a973dca42fb4e011cd3d389d3fb9faa0526a044a63f54840e61a7ab8bcc5e8",
);

fn space_1d(n: u32) -> Result<IndexSpace, String> {
    if n == 0 {
        return Err("draft_shortlist index space 1d n=0".into());
    }
    Ok(IndexSpace {
        base: [0; 5],
        grid: [n, 1, 1, 1, 1],
        box_size: [n.div_ceil(24), 1, 1, 1, 1],
        first_tpc: 0,
    })
}

fn space_2d(nx: u32, ny: u32) -> Result<IndexSpace, String> {
    if nx == 0 || ny == 0 {
        return Err(format!("draft_shortlist index space 2d nx={nx} ny={ny}"));
    }
    Ok(IndexSpace {
        base: [0; 5],
        grid: [nx, ny, 1, 1, 1],
        box_size: [nx.div_ceil(24), 1, 1, 1, 1],
        first_tpc: 0,
    })
}

// TODO(rusty-bends-overhaul): every draft_shortlist kernel validator enforces exact tensor
// dimensions, alignment (`C % 256 == 0`, `V % 128 == 0`, `NB = ceil(V / 1024)`), non-overlapping
// outputs, and exact index-space coverage.
fn validate_draft_rmsnorm_fp8(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if scalars.len() != 1 || t.len() != 5 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [x, w, out_bf16, out_fp8, out_scale] = t else {
        return Err(PacketError::Job);
    };
    let (c, rows) = (x.size[0], x.size[1]);
    if c == 0
        || rows == 0
        || !c.is_multiple_of(256)
        || x.size[2..] != [1, 1, 1]
        || w.size != [c, 1, 1, 1, 1]
        || out_bf16.size != [c, rows, 1, 1, 1]
        || out_fp8.size != [c, rows, 1, 1, 1]
        || out_scale.size != [64, rows, 1, 1, 1]
        || space.grid != [rows, 1, 1, 1, 1]
        || out_bf16.buffer.overlaps(x.buffer)
        || out_bf16.buffer.overlaps(w.buffer)
        || out_fp8.buffer.overlaps(x.buffer)
        || out_fp8.buffer.overlaps(w.buffer)
        || out_bf16.buffer.overlaps(out_fp8.buffer)
        || out_scale.buffer.overlaps(x.buffer)
        || out_scale.buffer.overlaps(w.buffer)
        || out_scale.buffer.overlaps(out_bf16.buffer)
        || out_scale.buffer.overlaps(out_fp8.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_scale_bmax(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if !scalars.is_empty() || t.len() != 5 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [raw, w_scale, act_scale, scaled, bm] = t else {
        return Err(PacketError::Job);
    };
    let (v, rows) = (raw.size[0], raw.size[1]);
    let nb = v.div_ceil(DRAFT_SAMP_BLK);
    if v == 0
        || rows == 0
        || !v.is_multiple_of(128)
        || raw.size[2..] != [1, 1, 1]
        || w_scale.size != [v, 1, 1, 1, 1]
        || act_scale.size != [64, rows, 1, 1, 1]
        || scaled.size != [v, rows, 1, 1, 1]
        || bm.size != [64, 2, nb, rows, 1]
        || space.grid != [nb, rows, 1, 1, 1]
        || scaled.buffer.overlaps(raw.buffer)
        || scaled.buffer.overlaps(w_scale.buffer)
        || scaled.buffer.overlaps(act_scale.buffer)
        || bm.buffer.overlaps(raw.buffer)
        || bm.buffer.overlaps(w_scale.buffer)
        || bm.buffer.overlaps(act_scale.buffer)
        || bm.buffer.overlaps(scaled.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_bmax_raw(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if !scalars.is_empty() || t.len() != 2 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [raw, bm] = t else {
        return Err(PacketError::Job);
    };
    let (v, rows) = (raw.size[0], raw.size[1]);
    let nb = v.div_ceil(DRAFT_SAMP_BLK);
    if v == 0
        || rows == 0
        || !v.is_multiple_of(128)
        || raw.size[2..] != [1, 1, 1]
        || bm.size != [64, 2, nb, rows, 1]
        || space.grid != [nb, rows, 1, 1, 1]
        || bm.buffer.overlaps(raw.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_init(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if !scalars.is_empty() || t.len() != 2 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [bm, st] = t else {
        return Err(PacketError::Job);
    };
    let (nb, rows) = (bm.size[2], bm.size[3]);
    if nb == 0
        || rows == 0
        || bm.size != [64, 2, nb, rows, 1]
        || st.size != [64, 8, rows, 1, 1]
        || space.grid != [rows, 1, 1, 1, 1]
        || st.buffer.overlaps(bm.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_part(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if scalars.len() != 2 || t.len() != 5 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [logits, ctrl, st, bm, part] = t else {
        return Err(PacketError::Job);
    };
    let (v, rows) = (logits.size[0], logits.size[1]);
    let nb = v.div_ceil(DRAFT_SAMP_BLK);
    if v == 0
        || rows == 0
        || !v.is_multiple_of(128)
        || logits.size[2..] != [1, 1, 1]
        || ctrl.size != [32, 1, 1, 1, 1]
        || st.size != [64, 8, rows, 1, 1]
        || bm.size != [64, 2, nb, rows, 1]
        || part.size != [64, nb, rows, 1, 1]
        || space.grid != [nb, rows, 1, 1, 1]
        || scalars[0] >= (2 * NIT) as u32
        || scalars[1] > 1
        || part.buffer.overlaps(logits.buffer)
        || part.buffer.overlaps(ctrl.buffer)
        || part.buffer.overlaps(st.buffer)
        || part.buffer.overlaps(bm.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_red(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if scalars.len() != 2 || t.len() != 4 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [part, ctrl, st, st_out] = t else {
        return Err(PacketError::Job);
    };
    let (nb, rows) = (part.size[1], part.size[2]);
    if nb == 0
        || rows == 0
        || part.size != [64, nb, rows, 1, 1]
        || ctrl.size != [32, 1, 1, 1, 1]
        || st.size != [64, 8, rows, 1, 1]
        || st_out.size != [64, 8, rows, 1, 1]
        || space.grid != [rows, 1, 1, 1, 1]
        || scalars[0] >= (2 * NIT) as u32
        || scalars[1] > 1
        || st_out.buffer.overlaps(part.buffer)
        || st_out.buffer.overlaps(ctrl.buffer)
        || st_out.buffer.overlaps(st.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_gumbel_map(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if scalars.len() != 3 || t.len() != 7 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [logits, vmap, ctrl, bm, st, gp_z, gp_id] = t else {
        return Err(PacketError::Job);
    };
    let (v, rows) = (logits.size[0], logits.size[1]);
    let nb = v.div_ceil(DRAFT_SAMP_BLK);
    if v == 0
        || rows == 0
        || !v.is_multiple_of(128)
        || logits.size[2..] != [1, 1, 1]
        || vmap.size != [v, 1, 1, 1, 1]
        || ctrl.size != [32, 1, 1, 1, 1]
        || bm.size != [64, 2, nb, rows, 1]
        || st.size != [64, 8, rows, 1, 1]
        || gp_z.size != [64, nb, rows, 1, 1]
        || gp_id.size != [64, nb, rows, 1, 1]
        || space.grid != [nb, rows, 1, 1, 1]
        || scalars[1] > 1
        || scalars[2] > 1
        || gp_z.buffer.overlaps(gp_id.buffer)
        || gp_z.buffer.overlaps(logits.buffer)
        || gp_z.buffer.overlaps(vmap.buffer)
        || gp_z.buffer.overlaps(ctrl.buffer)
        || gp_z.buffer.overlaps(bm.buffer)
        || gp_z.buffer.overlaps(st.buffer)
        || gp_id.buffer.overlaps(logits.buffer)
        || gp_id.buffer.overlaps(vmap.buffer)
        || gp_id.buffer.overlaps(ctrl.buffer)
        || gp_id.buffer.overlaps(bm.buffer)
        || gp_id.buffer.overlaps(st.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_gumbel_id(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if scalars.len() != 3 || t.len() != 6 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [logits, ctrl, bm, st, gp_z, gp_id] = t else {
        return Err(PacketError::Job);
    };
    let (v, rows) = (logits.size[0], logits.size[1]);
    let nb = v.div_ceil(DRAFT_SAMP_BLK);
    if v == 0
        || rows == 0
        || !v.is_multiple_of(128)
        || logits.size[2..] != [1, 1, 1]
        || ctrl.size != [32, 1, 1, 1, 1]
        || bm.size != [64, 2, nb, rows, 1]
        || st.size != [64, 8, rows, 1, 1]
        || gp_z.size != [64, nb, rows, 1, 1]
        || gp_id.size != [64, nb, rows, 1, 1]
        || space.grid != [nb, rows, 1, 1, 1]
        || scalars[1] > 1
        || scalars[2] > 1
        || gp_z.buffer.overlaps(gp_id.buffer)
        || gp_z.buffer.overlaps(logits.buffer)
        || gp_z.buffer.overlaps(ctrl.buffer)
        || gp_z.buffer.overlaps(bm.buffer)
        || gp_z.buffer.overlaps(st.buffer)
        || gp_id.buffer.overlaps(logits.buffer)
        || gp_id.buffer.overlaps(ctrl.buffer)
        || gp_id.buffer.overlaps(bm.buffer)
        || gp_id.buffer.overlaps(st.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

fn validate_samp_final(
    t: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    if !scalars.is_empty() || t.len() != 4 || space.base != [0; 5] {
        return Err(PacketError::Job);
    }
    let [gp_z, gp_id, st, tokens] = t else {
        return Err(PacketError::Job);
    };
    let (nb, rows) = (gp_z.size[1], gp_z.size[2]);
    if nb == 0
        || rows == 0
        || gp_z.size != [64, nb, rows, 1, 1]
        || gp_id.size != [64, nb, rows, 1, 1]
        || st.size != [64, 8, rows, 1, 1]
        || tokens.size != [1, rows, 1, 1, 1]
        || space.grid != [rows, 1, 1, 1, 1]
        || tokens.buffer.overlaps(gp_z.buffer)
        || tokens.buffer.overlaps(gp_id.buffer)
        || tokens.buffer.overlaps(st.buffer)
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

pub fn pinned_draft_rmsnorm_fp8(rows: u32) -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_rmsnorm_fp8_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_RMSNORM_FP8_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::Bf16),
                Operand::Output(Element::Bf16),
                Operand::Output(Element::Fp8_143),
                Operand::Output(Element::F32),
            ],
            scalar_words: 1,
            validate: validate_draft_rmsnorm_fp8,
        },
        scalars: &[],
        space: space_1d(rows)?,
    })
}

pub fn pinned_draft_samp_scale_bmax(vocab: u32, rows: u32) -> Result<Pinned, String> {
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    Ok(Pinned {
        file: "draft_samp_scale_bmax_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_SCALE_BMAX_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::Bf16),
                Operand::Input(Element::F32),
                Operand::Output(Element::Bf16),
                Operand::Output(Element::F32),
            ],
            scalar_words: 0,
            validate: validate_samp_scale_bmax,
        },
        scalars: &[],
        space: space_2d(nb, rows)?,
    })
}

pub fn pinned_draft_samp_bmax_raw(vocab: u32, rows: u32) -> Result<Pinned, String> {
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    Ok(Pinned {
        file: "draft_samp_bmax_raw_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_BMAX_RAW_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Output(Element::F32),
            ],
            scalar_words: 0,
            validate: validate_samp_bmax_raw,
        },
        scalars: &[],
        space: space_2d(nb, rows)?,
    })
}

pub fn pinned_draft_samp_init(rows: u32) -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_samp_init_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_INIT_PIN,
            operands: &[Operand::Input(Element::F32), Operand::Output(Element::F32)],
            scalar_words: 0,
            validate: validate_samp_init,
        },
        scalars: &[],
        space: space_1d(rows)?,
    })
}

pub fn pinned_draft_samp_part(vocab: u32, rows: u32) -> Result<Pinned, String> {
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    Ok(Pinned {
        file: "draft_samp_part_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_PART_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::I32),
                Operand::Input(Element::F32),
                Operand::Input(Element::F32),
                Operand::Output(Element::F32),
            ],
            scalar_words: 2,
            validate: validate_samp_part,
        },
        scalars: &[],
        space: space_2d(nb, rows)?,
    })
}

pub fn pinned_draft_samp_red(rows: u32) -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_samp_red_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_RED_PIN,
            operands: &[
                Operand::Input(Element::F32),
                Operand::Input(Element::I32),
                Operand::Input(Element::F32),
                Operand::Output(Element::F32),
            ],
            scalar_words: 2,
            validate: validate_samp_red,
        },
        scalars: &[],
        space: space_1d(rows)?,
    })
}

pub fn pinned_draft_samp_gumbel_map(vocab: u32, rows: u32) -> Result<Pinned, String> {
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    Ok(Pinned {
        file: "draft_samp_gumbel_map_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_GUMBEL_MAP_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::I32),
                Operand::Input(Element::I32),
                Operand::Input(Element::F32),
                Operand::Input(Element::F32),
                Operand::Output(Element::F32),
                Operand::Output(Element::I32),
            ],
            scalar_words: 3,
            validate: validate_samp_gumbel_map,
        },
        scalars: &[],
        space: space_2d(nb, rows)?,
    })
}

pub fn pinned_draft_samp_gumbel_id(vocab: u32, rows: u32) -> Result<Pinned, String> {
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    Ok(Pinned {
        file: "draft_samp_gumbel_id_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_GUMBEL_ID_PIN,
            operands: &[
                Operand::Input(Element::Bf16),
                Operand::Input(Element::I32),
                Operand::Input(Element::F32),
                Operand::Input(Element::F32),
                Operand::Output(Element::F32),
                Operand::Output(Element::I32),
            ],
            scalar_words: 3,
            validate: validate_samp_gumbel_id,
        },
        scalars: &[],
        space: space_2d(nb, rows)?,
    })
}

pub fn pinned_draft_samp_final(rows: u32) -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_samp_final_gaudi2.o",
        spec: KernelSpec {
            text_sha384: DRAFT_SAMP_FINAL_PIN,
            operands: &[
                Operand::Input(Element::F32),
                Operand::Input(Element::I32),
                Operand::Input(Element::F32),
                Operand::Output(Element::I32),
            ],
            scalar_words: 0,
            validate: validate_samp_final,
        },
        scalars: &[],
        space: space_1d(rows)?,
    })
}

/// Optional per-row scaling operands for FP8 shortlist logits.
#[derive(Clone, Copy, Debug)]
pub struct DraftScaleSpans {
    pub w_scale: Span,
    pub act_scale: Span,
}

/// Generic scratch requirements for [`emit_draft_sample_nodes`].
pub fn draft_sampler_scratch_bytes(vocab: u32, rows: u32, scaled: bool, searched: bool) -> Result<u64, String> {
    let nb = u64::from(vocab.div_ceil(DRAFT_SAMP_BLK));
    let r = u64::from(rows);
    let align = |n: u64| n.next_multiple_of(CACHE_LINE);
    let mut tot = 0u64;
    if scaled {
        tot += align(u64::from(vocab) * r * 2);
    }
    tot += align(64 * 2 * nb * r * 4); // bm
    tot += align(64 * 8 * r * 4); // st0
    if searched {
        tot += align(64 * 8 * r * 4); // st1
        tot += align(64 * nb * r * 4); // part
    }
    tot += align(64 * nb * r * 4); // gp_z
    tot += align(64 * nb * r * 4); // gp_id
    Ok(tot)
}

/// Emits the complete 24-core on-card coupled Gumbel-max / greedy sampler into `nodes`, writing
/// full-vocabulary token IDs into `s_tok_out` (`I32 {1, rows}`). Works for ANY MTP model family,
/// both scaled FP8 shortlist heads and unscaled full BF16 heads, with or without `vocab_map`, and
/// with or without 8-round `top_k`/`top_p` search.
#[allow(clippy::too_many_arguments)]
pub fn emit_draft_sample_nodes(
    vocab: u32,
    rows: u32,
    s_raw: Span,
    scale_spans: Option<DraftScaleSpans>,
    vocab_map: Option<Span>,
    s_ctrl: Span,
    s_tok_out: Span,
    scratch: Span,
    step_off: u32,
    role: u32,
    searched: bool,
    after: &[usize],
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
    mut launch_pinned: impl FnMut(&Pinned, &[Tensor], &[u32]) -> Result<Launch, String>,
) -> Result<usize, String> {
    if vocab == 0 || !vocab.is_multiple_of(128) || rows == 0 {
        return Err(format!("emit_draft_sample_nodes invalid vocab={vocab} rows={rows}"));
    }
    let nb = vocab.div_ceil(DRAFT_SAMP_BLK);
    let need = draft_sampler_scratch_bytes(vocab, rows, scale_spans.is_some(), searched)?;
    if scratch.bytes() < need {
        return Err(format!(
            "draft sampler scratch {} B < required {need} B (vocab={vocab} rows={rows})",
            scratch.bytes()
        ));
    }

    let mut off = 0u64;
    let mut take = |bytes: u64| -> Result<Span, String> {
        let aligned = bytes.next_multiple_of(CACHE_LINE);
        let sp = scratch
            .subspan(off, aligned)
            .map_err(|e| format!("draft sampler subspan: {e}"))?;
        off += aligned;
        Ok(sp)
    };

    let s_scaled = if scale_spans.is_some() {
        Some(take(u64::from(vocab) * u64::from(rows) * 2)?)
    } else {
        None
    };
    let s_bm = take(64 * 2 * u64::from(nb) * u64::from(rows) * 4)?;
    let s_st0 = take(64 * 8 * u64::from(rows) * 4)?;
    let (s_st1, s_part) = if searched {
        (
            Some(take(64 * 8 * u64::from(rows) * 4)?),
            Some(take(64 * u64::from(nb) * u64::from(rows) * 4)?),
        )
    } else {
        (None, None)
    };
    let s_gp_z = take(64 * u64::from(nb) * u64::from(rows) * 4)?;
    let s_gp_id = take(64 * u64::from(nb) * u64::from(rows) * 4)?;

    // 1. Scale + block max (or raw BF16 block max).
    let (s_logits, n_bmax) = if let (Some(sc), Some(s_sc)) = (scale_spans, s_scaled) {
        let p = pinned_draft_samp_scale_bmax(vocab, rows)?;
        let ts = [
            Tensor::dense(s_raw, &[vocab, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(sc.w_scale, &[vocab]).map_err(|e| e.to_string())?,
            Tensor::dense(sc.act_scale, &[64, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_sc, &[vocab, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
        ];
        let l = launch_pinned(&p, &ts, &[])?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
        (s_sc, idx)
    } else {
        let p = pinned_draft_samp_bmax_raw(vocab, rows)?;
        let ts = [
            Tensor::dense(s_raw, &[vocab, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
        ];
        let l = launch_pinned(&p, &ts, &[])?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
        (s_raw, idx)
    };

    // 2. Global max + nonfinite init.
    let p_init = pinned_draft_samp_init(rows)?;
    let t_init = [
        Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_st0, &[64, 8, rows]).map_err(|e| e.to_string())?,
    ];
    let l_init = launch_pinned(&p_init, &t_init, &[])?;
    let mut cur_dep = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_init), after: vec![n_bmax] });

    // 3. Optional 8-round top_k / top_p bracket search.
    let mut cur_st = s_st0;
    if searched {
        let st1 = s_st1.unwrap();
        let part = s_part.unwrap();
        // Ping-pong st0/st1 and reuse part across all 8 rounds.
        for sp in [s_st0, st1, part] {
            if !reuse.iter().any(|x| x.address() == sp.address() && x.bytes() == sp.bytes()) {
                reuse.push(sp);
            }
        }
        let p_part = pinned_draft_samp_part(vocab, rows)?;
        let p_red = pinned_draft_samp_red(rows)?;
        for it in 0..(2 * NIT as u32) {
            let nxt_st = if cur_st.address() == s_st0.address() { st1 } else { s_st0 };
            let t_part = [
                Tensor::dense(s_logits, &[vocab, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(s_ctrl, &[32]).map_err(|e| e.to_string())?,
                Tensor::dense(cur_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(part, &[64, nb, rows]).map_err(|e| e.to_string())?,
            ];
            let l_part = launch_pinned(&p_part, &t_part, &[it, role])?;
            let n_part = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_part), after: vec![cur_dep] });

            let t_red = [
                Tensor::dense(part, &[64, nb, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(s_ctrl, &[32]).map_err(|e| e.to_string())?,
                Tensor::dense(cur_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
                Tensor::dense(nxt_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
            ];
            let l_red = launch_pinned(&p_red, &t_red, &[it, role])?;
            cur_dep = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_red), after: vec![n_part] });
            cur_st = nxt_st;
        }
    }

    // 4. 24-core Gumbel-max (or greedy argmax when F_GREEDY is set in ctrl).
    let n_gumbel = if let Some(vmap) = vocab_map {
        let p_g = pinned_draft_samp_gumbel_map(vocab, rows)?;
        let t_g = [
            Tensor::dense(s_logits, &[vocab, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(vmap, &[vocab]).map_err(|e| e.to_string())?,
            Tensor::dense(s_ctrl, &[32]).map_err(|e| e.to_string())?,
            Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(cur_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_gp_z, &[64, nb, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_gp_id, &[64, nb, rows]).map_err(|e| e.to_string())?,
        ];
        let l_g = launch_pinned(&p_g, &t_g, &[step_off, role, u32::from(searched)])?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_g), after: vec![cur_dep] });
        idx
    } else {
        let p_g = pinned_draft_samp_gumbel_id(vocab, rows)?;
        let t_g = [
            Tensor::dense(s_logits, &[vocab, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_ctrl, &[32]).map_err(|e| e.to_string())?,
            Tensor::dense(s_bm, &[64, 2, nb, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(cur_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_gp_z, &[64, nb, rows]).map_err(|e| e.to_string())?,
            Tensor::dense(s_gp_id, &[64, nb, rows]).map_err(|e| e.to_string())?,
        ];
        let l_g = launch_pinned(&p_g, &t_g, &[step_off, role, u32::from(searched)])?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_g), after: vec![cur_dep] });
        idx
    };

    // 5. Final block reduction -> full-vocab token ID in `s_tok_out`.
    let p_fin = pinned_draft_samp_final(rows)?;
    let t_fin = [
        Tensor::dense(s_gp_z, &[64, nb, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_gp_id, &[64, nb, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(cur_st, &[64, 8, rows]).map_err(|e| e.to_string())?,
        Tensor::dense(s_tok_out, &[1, rows]).map_err(|e| e.to_string())?,
    ];
    let l_fin = launch_pinned(&p_fin, &t_fin, &[])?;
    let n_fin = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_fin), after: vec![n_gumbel] });
    Ok(n_fin)
}

// ===========================================================================
// Exact CPU twin of the on-card coupled shortlist sampler
// ===========================================================================

/// Bit-exact CPU twin of `draft_samp_scale_bmax -> init -> [part/red] -> gumbel_map -> final`.
/// Keys Gumbel noise by `vocab_map[i]` (full-vocabulary token ID) so noise is coupled bit-for-bit
/// with [`crate::sampler::sample_row`] on the full-vocabulary target verifier.
pub fn sample_shortlist_row(
    raw_bf16: &[u16],
    w_scale_bf16: Option<&[u16]>,
    act_scale: f32,
    vocab_map: &[i32],
    dev: &DevSampleParams,
    role: i32,
    seq_pos: u32,
    searched: bool,
) -> SampleResult {
    assert_eq!(raw_bf16.len(), vocab_map.len());
    let mut scaled_bf16 = Vec::with_capacity(raw_bf16.len());
    let mut nonfinite = !act_scale.is_finite();
    if let Some(ws) = w_scale_bf16 {
        assert_eq!(ws.len(), raw_bf16.len());
        for (&rb, &sb) in raw_bf16.iter().zip(ws) {
            if (rb & 0x7F80) == 0x7F80 || (sb & 0x7F80) == 0x7F80 {
                nonfinite = true;
                scaled_bf16.push(0);
            } else {
                let a = bf16_to_f32(rb) * (bf16_to_f32(sb) * act_scale);
                if !a.is_finite() {
                    nonfinite = true;
                    scaled_bf16.push(0);
                } else {
                    scaled_bf16.push(f32_to_bf16_rne(a));
                }
            }
        }
    } else {
        for &rb in raw_bf16 {
            if (rb & 0x7F80) == 0x7F80 {
                nonfinite = true;
                scaled_bf16.push(0);
            } else {
                scaled_bf16.push(rb);
            }
        }
    }
    if nonfinite {
        return SampleResult {
            token: 0,
            tau_key: 0,
            thr: 0.0,
            state: SearchState::default(),
            z_best: NEG,
            second: None,
            z_second: NEG,
        };
    }

    // Run exact same support threshold logic as `sampler::row_support`.
    let coupled = (dev.i[3] & F_COUPLED) != 0;
    let dtrunc = (dev.i[3] & F_DTRUNC) != 0;
    let greedy = (dev.i[3] & F_GREEDY) != 0;
    let noise = !greedy && (role == 0 || coupled);
    let trunc_active = !greedy && (role == 0 || (coupled && dtrunc));

    let mut m = NEG;
    for &b in &scaled_bf16 {
        m = m.max(bf16_to_f32(b));
    }
    let mut tau = if noise { key_ceil(m - dev.f[1]) } else { key_of(m) };
    let mut st = SearchState { max_logit: m, ..SearchState::default() };
    if searched {
        let mut near_logits = Vec::new();
        let mut near_ids = Vec::new();
        let w_thr = val_of_key(tau);
        for (i, &b) in scaled_bf16.iter().enumerate() {
            let l = bf16_to_f32(b);
            if l >= w_thr {
                near_logits.push(l);
                near_ids.push(i as u32);
            }
        }
        let near = crate::logit_row::Near { ids: near_ids, logits: near_logits };
        for round in 0..(2 * NIT) {
            let of = |tv: &[f32; NTH], phase_b| {
                crate::sampler::totals(scaled_bf16.len(), &near, m, dev.f[0], tv, phase_b)
            };
            st = search_step(round, st, dev, trunc_active, of);
            if trunc_active && st.lo > tau {
                tau = st.lo;
            }
        }
    }
    if trunc_active && (dev.i[3] & F_MINP) != 0 {
        tau = tau.max(key_ceil(m + dev.f[3]));
    }
    let thr = val_of_key(tau);
    let rk = row_key(dev.i[1] as u32, dev.i[2] as u32, seq_pos);

    let mut best = NEG;
    let mut bi = i32::MAX;
    let mut best2 = NEG;
    let mut bi2 = None;
    for (&b, &mapped_id) in scaled_bf16.iter().zip(vocab_map) {
        let l = bf16_to_f32(b);
        if l < thr {
            continue;
        }
        let x = (l - m) * dev.f[0];
        let z = if noise {
            x + crate::sampler::gumbel(rk, mapped_id as u32)
        } else {
            x
        };
        if z > best || (z == best && mapped_id < bi) {
            if best > NEG {
                best2 = best;
                bi2 = Some(bi as usize);
            }
            best = z;
            bi = mapped_id;
        } else if z > best2 {
            best2 = z;
            bi2 = Some(mapped_id as usize);
        }
    }
    SampleResult {
        token: if bi == i32::MAX { 0 } else { bi as usize },
        tau_key: tau,
        thr,
        state: st,
        z_best: best,
        second: bi2,
        z_second: best2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::e4m3_to_f32;
    use crate::sampler::{sample_row, SampleParams};

    #[test]
    fn parse_shortlist_enforces_bounds_and_full_fp8() {
        assert_eq!(parse_draft_shortlist_vocab(None, 262_144).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(Some(" "), 262_144).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(None, 32_768).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(Some("0"), 262_144).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(Some("off"), 262_144).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(Some("full"), 262_144).unwrap(), 0);
        assert_eq!(parse_draft_shortlist_vocab(Some("full-fp8"), 262_144).unwrap(), 262_144);
        assert_eq!(parse_draft_shortlist_vocab(Some("65536"), 262_144).unwrap(), 65_536);
        assert_eq!(parse_draft_shortlist_vocab(Some("98304"), 262_144).unwrap(), 98_304);
        assert_eq!(parse_draft_shortlist_vocab(Some("131072"), 262_144).unwrap(), 131_072);
        assert!(parse_draft_shortlist_vocab(Some("32768"), 262_144).is_err());
        assert!(parse_draft_shortlist_vocab(Some("65280"), 262_144).is_err());
        assert!(parse_draft_shortlist_vocab(Some("65600"), 262_144).is_err());
        assert!(parse_draft_shortlist_vocab(Some("196608"), 262_144).is_err());
    }

    #[test]
    fn select_shortlist_is_multilingual_fair_by_frequency_rank() {
        let mut regular = Vec::new();
        for b in 0u8..=255 {
            regular.push(vec![b]);
        }
        // High-frequency non-ASCII tokens (German, Russian, Chinese) at early ranks 256..320.
        for i in 0..20 {
            regular.push(format!("Wort_{i}äöü").into_bytes());
        }
        for i in 0..20 {
            regular.push(format!("слово_{i}").into_bytes());
        }
        for i in 0..24 {
            regular.push(format!("汉字{i}").into_bytes());
        }
        // Lower-frequency ASCII tokens at later ranks 320..500.
        for i in 0..180 {
            regular.push(format!("rare_ascii_ident_{i}").into_bytes());
        }
        let num_special = 16;
        let full_vocab = num_special + regular.len();
        let ids = select_draft_shortlist_ids_from_vocab_bytes(full_vocab, num_special, &regular, 384)
            .unwrap();
        assert_eq!(ids.len(), 384);
        assert!(is_identity_prefix(&ids));
        // Frequent German, Russian, and Chinese tokens must NOT be displaced by lower-rank ASCII!
        for r in 256..320 {
            assert!(ids.contains(&((num_special + r) as i32)), "missing multilingual rank {r}");
        }
    }

    #[test]
    fn host_oov_gate_switches_on_observed_tokens_without_language_list() {
        let ids: Vec<i32> = (0..1024).collect();
        let gate = DraftShortlistGate::new(4096, &ids, 0.10, 8, 16);
        let mut tr = ShortlistLaneTracker::default();
        // Covered request (1/16 = 6.25% OOV <= 10%) stays on shortlist.
        for t in 0..15 {
            gate.record_token(&mut tr, t * 10);
        }
        gate.record_token(&mut tr, 2000);
        assert!(gate.should_use_shortlist(&tr));
        // Mid-conversation switch to higher-OOV tokens (3/16 = 18.75% > 10%) falls back to full head!
        gate.record_token(&mut tr, 2500);
        gate.record_token(&mut tr, 3000);
        assert!(!gate.should_use_shortlist(&tr));
        // Returning to well-covered tokens slides old OOVs out of the window and re-enables shortlist.
        for t in 0..16 {
            gate.record_token(&mut tr, t);
        }
        assert!(gate.should_use_shortlist(&tr));
    }

    #[test]
    fn sample_shortlist_row_matches_sampler_sample_row_bit_for_bit() {
        let v = 1024usize;
        let logits: Vec<u16> = (0..v)
            .map(|i| f32_to_bf16_rne(((i as i32 * 37 % 200) - 100) as f32 * 0.08))
            .collect();
        let id_map: Vec<i32> = (0..v as i32).collect();
        let params_list = [
            (SampleParams::default(), false),
            (
                SampleParams {
                    temperature: 1.0,
                    min_p: 0.005,
                    seed: 0x517c_c1b7_2722_0a95,
                    coupled: true,
                    draft_trunc: true,
                    ..Default::default()
                },
                false,
            ),
            (
                SampleParams {
                    temperature: 0.7,
                    top_k: 32,
                    top_p: 0.9,
                    min_p: 0.01,
                    seed: 1337,
                    coupled: true,
                    draft_trunc: true,
                    ..Default::default()
                },
                true,
            ),
        ];
        for (sp, searched) in params_list {
            let dev = sp.to_dev(v as u64);
            assert_eq!(needs_search_rounds(&dev, 1), searched);
            for pos in [0u32, 17, 1024] {
                let want = sample_row(&logits, &dev, 1, pos, searched);
                let got = sample_shortlist_row(&logits, None, 1.0, &id_map, &dev, 1, pos, searched);
                assert_eq!(got.token, want.token, "mismatch for {sp:?} pos={pos}");
            }
        }
        // Coupled noise check on a subset: if full vocab has its highest tokens inside the subset,
        // keying by full-vocab ID `vocab_map[i]` yields the EXACT same draw as full `sample_row`!
        let mut full_logits = vec![f32_to_bf16_rne(-40.0); 4096];
        let sub_ids: Vec<i32> = (0..256).map(|i| 500 + i * 7).collect();
        let mut sub_logits = Vec::with_capacity(256);
        for (idx, &gid) in sub_ids.iter().enumerate() {
            let val = f32_to_bf16_rne(4.0 - (idx as f32) * 0.03);
            full_logits[gid as usize] = val;
            sub_logits.push(val);
        }
        let sp = SampleParams {
            temperature: 1.0,
            min_p: 0.005,
            seed: 9999,
            coupled: true,
            draft_trunc: true,
            ..Default::default()
        };
        let dev = sp.to_dev(4096);
        for pos in 0..8u32 {
            let full_draw = sample_row(&full_logits, &dev, 0, pos, false);
            let draft_draw = sample_shortlist_row(&sub_logits, None, 1.0, &sub_ids, &dev, 1, pos, false);
            assert_eq!(draft_draw.token, full_draw.token, "shared-noise coupling broke at pos={pos}");
        }
    }

    #[test]
    fn pack_shortlist_head_fp8_preserves_argmax_and_full_prefix() {
        let full_vocab = 512usize;
        let dim = 256usize;
        let mut raw_bf16 = vec![0u8; full_vocab * dim * 2];
        for r in 0..full_vocab {
            let val = if r == 407 { 2.5f32 } else { -0.25f32 + (r as f32) * 0.001 };
            let bits = f32_to_bf16_rne(val).to_le_bytes();
            for c in 0..dim {
                let off = (r * dim + c) * 2;
                raw_bf16[off] = bits[0];
                raw_bf16[off + 1] = bits[1];
            }
        }
        let prefix: Vec<i32> = (256..512).collect();
        let ordered = expand_shortlist_to_full_order(&prefix, full_vocab).unwrap();
        let packed = pack_shortlist_head_fp8(&raw_bf16, full_vocab, dim, 256, &ordered).unwrap();
        assert_eq!(packed.shortlist_vocab, 256);
        assert_eq!(packed.resident_vocab, 512);
        assert!(!packed.is_identity);
        assert_eq!(packed.vocab_map_interleaved[0], 256);
        assert_eq!(packed.vocab_map_interleaved[1], 258);
        assert_eq!(packed.vocab_map_interleaved[64], 257);
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = -1i32;
        for (i, &tok_id) in packed.vocab_map_logical[..256].iter().enumerate() {
            let sc = bf16_to_f32(packed.w_scale_bf16[i]);
            let mut dot = 0.0f32;
            for c in 0..dim {
                dot += e4m3_to_f32(packed.w_fp8[i * dim + c]) * sc;
            }
            if dot > best_v {
                best_v = dot;
                best_id = tok_id;
            }
        }
        assert_eq!(best_id, 407);
        let p1 = pack_shortlist_head_fp8_with_threads(&raw_bf16, full_vocab, dim, 256, &ordered, 1).unwrap();
        let p2 = pack_shortlist_head_fp8_with_threads(&raw_bf16, full_vocab, dim, 256, &ordered, 2).unwrap();
        let p10 = pack_shortlist_head_fp8_with_threads(&raw_bf16, full_vocab, dim, 256, &ordered, 10).unwrap();
        assert_eq!(p1.w_fp8, packed.w_fp8);
        assert_eq!(p1.w_scale_bf16, packed.w_scale_bf16);
        assert_eq!(p1.w_fp8, p2.w_fp8);
        assert_eq!(p1.w_fp8, p10.w_fp8);
        assert_eq!(p1.w_scale_bf16, p2.w_scale_bf16);
        assert_eq!(p1.w_scale_bf16, p10.w_scale_bf16);
    }
}

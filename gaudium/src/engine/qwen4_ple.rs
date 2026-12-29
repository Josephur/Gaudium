//! Host-side n-gram tables of the Qwen4 per-layer embedding (PLE), read row by row from the
//! checkpoint files.
//!
//! A PLE layer hashes, for every token, the 2-gram and 3-gram ending at it (with the previous
//! tokens of its segment; an end-of-sequence token starts a new segment) into one row of each of
//! `(ngram_size - 1) * heads_per_ngram` hash tables, and concatenates the rows into the token's
//! `ple_embed_dim` vector. The tables are tens of GiB, sharded on rows over many safetensors
//! tensors (`<prefix>.ngram_embedding.shard_<k>.weight`). Placement selects a flat HBM or
//! RAM table, positioned checkpoint reads, or exclusive frequency-gated row caches.
//!
//! The hash follows the model's definition: per-layer odd multipliers from a SplitMix64 stream
//! seeded with `seed + 10007 * ple_layer_index`, head table sizes the consecutive primes after
//! `ngram_vocab_size_base - 1` (head `g` of layer `l` takes the `(l * heads + g + 1)`-th), the
//! n-gram id `(t0*m0 ^ t1*m1 ^ ...) mod size + offset` with 64-bit wrapping products and a floor
//! modulo (`torch.remainder`, never negative for a positive size).
//!
//! The row index to (shard, row in shard) split is the verified one
//! (`core::qwen4::resolve_q4_ple_shard`); the geometry is checked by `validate_q4_ple`.
//!
//! [`PleContext`] is the per-sequence state: the last `ngram_size - 1` tokens (end-of-sequence
//! before the first token). Lookups read it without changing it; [`PleContext::advance`] moves it
//! past accepted tokens, and [`PleContext::snapshot`] / [`PleContext::restore`] undo an advance
//! (rejected draft tokens).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[repr(i32)]
pub(crate) enum FileAdvice {
    Random = 1,
    Sequential = 2,
    WillNeed = 3,
    DontNeed = 4,
}

#[cfg(target_os = "linux")]
pub(crate) fn advise(f: &File, offset: u64, len: u64, advice: FileAdvice) {
    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }
    if let (Ok(off), Ok(len)) = (i64::try_from(offset), i64::try_from(len)) {
        // SAFETY: the file remains open during this advisory call.
        let _ = unsafe { posix_fadvise(f.as_raw_fd(), off, len, advice as i32) };
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn advise(_f: &File, _offset: u64, _len: u64, _advice: FileAdvice) {}

use super::file_awake::FileAwake;
use super::qwen4::ple_storage;
use super::host_table::{self, Kept, Seen};
use super::qwen4_ple_ram::{
    GroupTable, InRam, PleActivity, PleIoPool, ResidentBacking, ResidentTable, TableKey, DEFAULT_CHUNK_BYTES,
};
pub use super::qwen4_ple_ram::PleLookupStats;
use super::qwen4_ple_tier::{DirectRamPlan, PleTier};
use crate::core::qwen4::{resolve_q4_ple_shard, validate_q4_ple, validate_q4_ple_layer_id};
use crate::fp8::e4m3_to_f32;
use crate::hostmem::{Admitted, AnonMap, HostMemory};
use crate::json::JsonValue;
use crate::safetensors::{SafetensorsStore, TensorMeta};

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// One SplitMix64 output for state `value` (the state is advanced by the golden gamma first).
pub fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

/// The odd hash multipliers of one PLE layer, one per n-gram position. Each is below
/// `i64::MAX / unigram_vocab_size`, so a token id times its multiplier never overflows.
pub fn build_layer_multipliers(
    unigram_vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: i64,
) -> Vec<i64> {
    let multiplier_max = (i64::MAX as u64) / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    // Python's unbounded `seed + 10007 * index` taken mod 2^64, as the reference masks it
    let base_seed = (seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size as u64)
        .map(|i| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

/// Trial-division primality.
pub fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3u64;
    while d.saturating_mul(d) <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// The `count`-th prime above `start`.
pub fn find_nth_prime_after(start: u64, count: u64) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p = next_prime_after(p);
    }
    p
}

fn next_prime_after(p: u64) -> u64 {
    let mut q = p + 1;
    while !is_prime(q) {
        q += 1;
    }
    q
}

/// `torch.remainder(a, m)` for a positive `m`: the floor modulo, in `[0, m)` also when `a` is
/// negative (bit 63 set), unlike Rust's `%`.
#[inline]
pub fn torch_remainder(a: i64, m: i64) -> i64 {
    debug_assert!(m > 0);
    a.rem_euclid(m)
}

/// The head table sizes and offsets of one PLE layer, and the layer's total rows.
pub fn head_layout(
    ngram_vocab_size_base: u64,
    ple_layer_index: u64,
    ngram_heads: u64,
) -> (Vec<i64>, Vec<i64>, u64) {
    // head g of layer l is the (l * heads + g + 1)-th prime after base - 1: consecutive primes
    let mut p = find_nth_prime_after(
        ngram_vocab_size_base.saturating_sub(1),
        ple_layer_index * ngram_heads,
    );
    let (mut sizes, mut offsets, mut total) = (Vec::new(), Vec::new(), 0u64);
    for _ in 0..ngram_heads {
        p = next_prime_after(p);
        sizes.push(p as i64);
        offsets.push(total as i64);
        total += p;
    }
    (sizes, offsets, total)
}

/// The PLE settings of a Qwen4 text config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    /// The token vocabulary (`vocab_size`).
    pub vocab_size: u64,
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub ngram_vocab_size_base: u64,
    /// `make_ngram_vocab_size_divisible_by`: the table's row count is padded to a multiple.
    pub vocab_divisor: u64,
    pub seed: i64,
    /// The end-of-sequence id that starts a new n-gram segment (the first of a list).
    pub eos_token_id: i64,
    pub ple_embed_dim: u64,
    pub conv_kernel_size: u64,
    /// Checkpoint shards of each layer's table.
    pub split_ngram_parts: u64,
    /// One-indexed decoder layers with a PLE module.
    pub ple_layer_ids: Vec<u64>,
}

impl PleConfig {
    /// Reads the PLE fields of a text config (`text_config` of a `config.json`), with the
    /// reference defaults for the fields it omits; `None` when it names no PLE layer.
    pub fn from_text_config(tc: &JsonValue) -> Result<Option<Self>, String> {
        let ids = match tc.get("ple_layer_ids") {
            None | Some(JsonValue::Null) => return Ok(None),
            Some(v) => v
                .as_array()
                .ok_or("ple_layer_ids is not a list")?
                .iter()
                .map(|x| x.as_u64().ok_or("ple_layer_ids holds a non-integer"))
                .collect::<Result<Vec<u64>, _>>()?,
        };
        if ids.is_empty() {
            return Ok(None);
        }
        let u = |k: &str, d: u64| -> Result<u64, String> {
            match tc.get(k) {
                None | Some(JsonValue::Null) => Ok(d),
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| format!("{k} is not a non-negative integer")),
            }
        };
        let vocab_size = u("vocab_size", 0)?;
        let hidden = u("hidden_size", 0)?;
        let eos_token_id = match tc.get("eos_token_id") {
            Some(JsonValue::Array(a)) => a.first().and_then(JsonValue::as_i64),
            Some(v) => v.as_i64(),
            None => None,
        }
        .ok_or("PLE needs an eos_token_id")?;
        let seed = match tc.get("seed") {
            None | Some(JsonValue::Null) => 1234,
            Some(v) => v.as_i64().ok_or("seed is not an integer")?,
        };
        Ok(Some(Self {
            vocab_size,
            ngram_size: u("ngram_size", 3)?,
            heads_per_ngram: u("heads_per_ngram", 8)?,
            ngram_vocab_size_base: u("ngram_vocab_size_base", 20_000_000)?,
            vocab_divisor: u("make_ngram_vocab_size_divisible_by", 128)?,
            seed,
            eos_token_id,
            ple_embed_dim: u("ple_embed_dim", hidden)?,
            conv_kernel_size: u("ple_conv_kernel_size", 4)?,
            split_ngram_parts: u("split_ngram_parts", 512)?,
            ple_layer_ids: ids,
        }))
    }

    /// Hash heads per layer: `(ngram_size - 1) * heads_per_ngram`.
    pub fn ngram_heads(&self) -> u64 {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Tokens of context kept per sequence: `ngram_size - 1`.
    pub fn context_len(&self) -> usize {
        self.ngram_size.saturating_sub(1) as usize
    }

    /// The PLE index of 0-based decoder layer `layer` of `n_layers` (its position in
    /// `ple_layer_ids`), when the layer has a PLE module. Ids map to layers through the verified
    /// conversion (`core::qwen4::validate_q4_ple_layer_id`).
    pub fn ple_layer_index(&self, layer: u64, n_layers: u64) -> Option<u64> {
        let layer = usize::try_from(layer).ok()?;
        self.ple_layer_ids
            .iter()
            .position(|&id| validate_q4_ple_layer_id(id, n_layers) == Ok(layer))
            .map(|i| i as u64)
    }

    /// Host-RAM bytes for all PLE tables declared by this config, with `value_bytes` a value,
    /// computed directly from `config.json` without opening safetensors shards.
    pub fn resident_bytes_estimate(&self, value_bytes: u64) -> Option<u64> {
        let heads = self.ngram_heads();
        if heads == 0 || !self.ple_embed_dim.is_multiple_of(heads) {
            return None;
        }
        let row_width = (self.ple_embed_dim / heads).checked_mul(value_bytes)?;
        let divisor = self.vocab_divisor.max(1);
        let mut total = 0u64;
        for idx in 0..self.ple_layer_ids.len() as u64 {
            let (_, _, rows) = head_layout(self.ngram_vocab_size_base, idx, heads);
            let padded = rows.div_ceil(divisor).checked_mul(divisor)?;
            let bytes = padded.checked_mul(row_width)?;
            let mapped = AnonMap::base_mapped_len(bytes)?;
            total = total.checked_add(mapped)?;
        }
        Some(total)
    }
}

/// Host-RAM bytes of the PLE tables of the model in `dir`, from its `config.json` alone.
fn declared_table_bytes(dir: &Path) -> Option<u64> {
    let root = crate::json::parse_json(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    let cfg = PleConfig::from_text_config(root.get("text_config").unwrap_or(&root)).ok()??;
    // An FP8 release names the table among the modules it converted.
    let converted = root.get("quantization_config").and_then(|q| q.get("modules_to_convert")).and_then(JsonValue::as_array);
    let fp8 = converted.is_some_and(|all| all.iter().any(|m| m.as_str().is_some_and(|m| m.ends_with("ngram_embedding"))));
    cfg.resident_bytes_estimate(if fp8 { 1 } else { 2 })
}

/// Host-RAM bytes a Direct Qwen4 load wants for its PLE table (0 for `nvme` or non-PLE models),
/// passed to `direct_host::tell` so the shared `hostmem::share` rule budgets table and prompt cache together.
pub(crate) fn direct_ple_requested_bytes(model_dir: &Path, ple_tier: Option<PleTier>) -> u64 {
    let tier = ple_tier.unwrap_or_default();
    if tier.requests_hbm() || tier.is_nvme_only() {
        return 0;
    }
    declared_table_bytes(model_dir).map_or(0, |total| tier.direct_requested_bytes(total))
}

/// Shares host memory between this Direct worker's PLE table and saved prompts via
/// `direct_host::tell`, falling back `auto` to `nvme` when the shared policy keeps the table on
/// disk. Returns a borrowed or adjusted `EngineConfig` to send to the worker.
pub(crate) fn tell_worker_ple<'a>(
    cmd: &mut gaudium_base::process::Command,
    cfg: &'a crate::engine::EngineConfig,
    is_qwen4: bool,
) -> std::borrow::Cow<'a, crate::engine::EngineConfig> {
    // (the cards of a group have their tables from the server, which shared the memory out)
    if let (true, Some(share)) = (is_qwen4, cfg.card_at.as_ref().map(|seat| &seat.host)) {
        crate::engine::direct_host::tell(cmd, cfg.host_cache.as_ref(), 0, cfg.beside());
        if let Some(all) = share.prompts {
            crate::engine::direct_host::give(cmd, all / cfg.beside());
        }
        crate::engine::host_table::tell(cmd, share);
        if share.places.is_empty() {
            let ple_tier = "nvme".parse().ok();
            return std::borrow::Cow::Owned(crate::engine::EngineConfig { ple_tier, ..cfg.clone() });
        }
        return std::borrow::Cow::Borrowed(cfg);
    }
    let ple_bytes = if is_qwen4 {
        direct_ple_requested_bytes(&cfg.model_dir, cfg.ple_tier)
    } else {
        0
    };
    let ple_fits = crate::engine::direct_host::tell(cmd, cfg.host_cache.as_ref(), ple_bytes, cfg.beside());
    if is_qwen4 && ple_bytes > 0 && !ple_fits && cfg.ple_tier.unwrap_or_default().is_auto() {
        let mut owned = cfg.clone();
        owned.ple_tier = "nvme".parse().ok();
        std::borrow::Cow::Owned(owned)
    } else {
        std::borrow::Cow::Borrowed(cfg)
    }
}

/// [`plan_direct_ple_dir`] for the load `cfg`, unless the server keeps the table for it and has planned it.
pub(crate) fn plan_direct_ple(cfg: &crate::engine::EngineConfig) -> Result<(), String> {
    if cfg.card_at.is_some() || !crate::engine::host_table::told().is_empty() {
        return Ok(());
    }
    plan_direct_ple_dir(&cfg.model_dir, cfg.ple_tier, ple_storage::direct_prefix_reserve(cfg)).map(|_| ())
}

/// Validates `--ple-tier` for a Direct Qwen4 model directory before opening the card.
/// Refuses unsupported HBM tiers and any explicit RAM request that exceeds available host/cgroup
/// memory after prompt-cache and OS headroom reserves. Never fails for `auto` or `nvme`.
pub(crate) fn plan_direct_ple_dir(
    model_dir: &Path,
    ple_tier: Option<PleTier>,
    prefix_reserve: Option<u64>,
) -> Result<DirectRamPlan, String> {
    let tier = ple_tier.unwrap_or_default();
    if tier.requests_hbm() {
        return Err(
            "--ple-tier HBM placement is not supported on Direct Qwen4 (use auto, ram, ram:<size>,nvme or nvme)"
                .into(),
        );
    }
    if tier.is_nvme_only() {
        return Ok(DirectRamPlan {
            target_bytes: 0,
            strict: false,
        });
    }
    let total_bytes = match declared_table_bytes(model_dir) {
        Some(b) => b,
        None => {
            if tier.is_auto() {
                return Ok(DirectRamPlan {
                    target_bytes: 0,
                    strict: false,
                });
            }
            return Err(format!(
                "cannot determine Qwen4 PLE table size from {}",
                model_dir.join("config.json").display()
            ));
        }
    };
    let mem = HostMemory::read();
    let ram_free = ple_storage::direct_ram_available(&mem, prefix_reserve);
    let reserve = ple_storage::direct_reserved_bytes(&mem, prefix_reserve);
    tier.direct_plan(total_bytes, ram_free, reserve, &mem.describe())
}

/// The per-sequence n-gram context: the last `ngram_size - 1` tokens, oldest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleContext {
    prev: Vec<i64>,
}

/// A saved [`PleContext`] to return to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleSnapshot(Vec<i64>);

impl PleContext {
    /// A fresh sequence: the context is end-of-sequence tokens.
    pub fn new(cfg: &PleConfig) -> Self {
        Self {
            prev: vec![cfg.eos_token_id; cfg.context_len()],
        }
    }

    /// The context tokens, oldest first.
    pub fn tokens(&self) -> &[i64] {
        &self.prev
    }

    pub fn snapshot(&self) -> PleSnapshot {
        PleSnapshot(self.prev.clone())
    }

    pub fn restore(&mut self, snap: &PleSnapshot) {
        self.prev.clone_from(&snap.0);
    }

    /// Moves the context past `tokens` (the last `ngram_size - 1` of context and tokens remain).
    pub fn advance(&mut self, tokens: &[i32]) {
        let n = self.prev.len();
        if n == 0 {
            return;
        }
        if tokens.len() >= n {
            self.prev.clear();
            self.prev
                .extend(tokens[tokens.len() - n..].iter().map(|&t| t as i64));
        } else {
            self.prev.drain(..tokens.len());
            self.prev.extend(tokens.iter().map(|&t| t as i64));
        }
    }
}

/// Element type of the stored table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowDtype {
    Bf16,
    F32,
    /// FP8 with one scale for the whole table: the BF16 value of each code.
    Fp8([u16; 256]),
}

impl RowDtype {
    /// An FP8 table whose codes are multiplied by `scale`.
    // TODO(rusty-bends-overhaul): every code but the two NaNs has a finite value.
    fn fp8(scale: f32) -> Result<Self, String> {
        if !(scale > 0.0 && f32::from_bits(u32::from(f32_to_bf16(448.0 * scale)) << 16).is_finite()) {
            return Err(format!("an FP8 table cannot have the scale {scale}"));
        }
        Ok(Self::Fp8(std::array::from_fn(|code| f32_to_bf16(e4m3_to_f32(code as u8) * scale))))
    }

    /// Bytes of a value in the checkpoint.
    pub(crate) fn size(&self) -> u64 {
        match self {
            Self::Fp8(_) => 1,
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }

    /// Bytes of a value in the table Direct keeps in host memory: BF16, or the FP8 codes as they are.
    pub(crate) fn kept(&self) -> u64 {
        self.size().min(2)
    }

    /// The BF16 bytes of stored values.
    pub(crate) fn to_bf16(&self, stored: &[u8], dst: &mut [u8]) {
        match self {
            Self::Bf16 => dst.copy_from_slice(stored),
            Self::F32 => f32_row_to_bf16(stored, dst),
            Self::Fp8(value) => {
                for (d, &code) in dst.chunks_exact_mut(2).zip(stored) {
                    d.copy_from_slice(&value[code as usize].to_le_bytes());
                }
            }
        }
    }
}

/// One shard tensor: which open file, where its rows start.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShardRef {
    pub(crate) file: usize,
    pub(crate) offset: u64,
}

/// The n-gram table of one PLE layer, read from the checkpoint files on demand.
pub struct Qwen4Ple {
    cfg: PleConfig,
    ple_layer_index: u64,
    multipliers: Vec<i64>,
    head_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    /// Columns of one head's row: `ple_embed_dim / ngram_heads`.
    head_dim: usize,
    dtype: RowDtype,
    split_parts: u64,
    shard_rows: u64,
    shards: Vec<ShardRef>,
    files: Arc<Vec<File>>,
    table_key: TableKey,
    /// Its reads run while rows are looked up in the files.
    awake: FileAwake,
    resident: Option<AnonMap>,
    /// Background-loaded chunked host-RAM table (Direct Qwen4), shared per checkpoint.
    chunked: OnceLock<InRam>,
    /// Persistent parallel I/O thread pool for disk misses, created lazily on first miss.
    io_pool: OnceLock<PleIoPool>,
    activity: Arc<PleActivity>,
    conv_state_len: u64,
}

/// A small integer tensor of the checkpoint, read with a positioned read.
fn read_i64_tensor(
    dir: &Path,
    meta: &TensorMeta,
    name: &str,
    want_len: usize,
) -> Result<Vec<i64>, String> {
    if meta.dtype != "I64" || meta.shape.iter().product::<u64>() != want_len as u64 {
        return Err(format!(
            "{name}: expected I64[{want_len}], found {}{:?}",
            meta.dtype, meta.shape
        ));
    }
    if meta.shard_idx.is_none() || meta.nbytes != want_len * 8 {
        return Err(format!("{name}: not a stored tensor of {want_len} values"));
    }
    let f =
        File::open(dir.join(&meta.shard_name)).map_err(|e| format!("{}: {e}", meta.shard_name))?;
    let mut buf = vec![0u8; meta.nbytes];
    f.read_exact_at(&mut buf, meta.byte_offset as u64)
        .map_err(|e| format!("{name}: {e}"))?;
    Ok(buf
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// The one scale of an FP8 table.
fn read_table_scale(dir: &Path, store: &SafetensorsStore, name: &str) -> Result<f32, String> {
    let meta = store.find(name).ok_or_else(|| format!("the FP8 table has no {name}"))?;
    let mut raw = [0u8; 4];
    // a BF16 value is the upper half of the same number in FP32
    let value = match meta.dtype.as_str() {
        "BF16" => &mut raw[2..],
        "F32" => &mut raw[..],
        other => return Err(format!("{name}: unsupported scale dtype {other}")),
    };
    if meta.shard_idx.is_none() || meta.nbytes != value.len() {
        return Err(format!("{name}: expected one stored scale, found {:?}", meta.shape));
    }
    File::open(dir.join(&meta.shard_name))
        .and_then(|f| f.read_exact_at(value, meta.byte_offset as u64))
        .map_err(|e| format!("{name}: {e}"))?;
    Ok(f32::from_le_bytes(raw))
}

/// The checkpoint's copy of a derived table, when it has one, must equal the derived values.
fn check_buffer(
    dir: &Path,
    store: &SafetensorsStore,
    name: &str,
    derived: &[i64],
) -> Result<(), String> {
    let Some(meta) = store.find(name) else {
        return Ok(());
    };
    let stored = read_i64_tensor(dir, meta, name, derived.len())?;
    if stored != derived {
        return Err(format!(
            "{name}: the checkpoint holds {stored:?}, the config derives {derived:?}"
        ));
    }
    Ok(())
}

/// The PLE module prefixes of a checkpoint (`<...>.ple.ple_embedding`), in name order.
pub fn find_ple_embedding_prefixes(store: &SafetensorsStore) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in store.names() {
        for suffix in [".ngram_embedding.shard_0.weight", ".ngram_embedding.weight"] {
            if let Some(p) = name.strip_suffix(suffix) {
                if !out.iter().any(|x| x == p) {
                    out.push(p.to_string());
                }
            }
        }
    }
    out
}

impl Qwen4Ple {
    /// Opens the n-gram table of the PLE module `prefix` (e.g.
    /// `model.language_model.layers.1.ple.ple_embedding`) of PLE layer `ple_layer_index`, from
    /// the checkpoint directory `dir` whose header `store` read. Checks the geometry, the shard
    /// tensors and the stored multipliers / head sizes / offsets against the config.
    pub fn open(
        dir: &Path,
        store: &SafetensorsStore,
        prefix: &str,
        cfg: &PleConfig,
        ple_layer_index: u64,
    ) -> Result<Self, String> {
        let conv_state_len = validate_q4_ple(
            cfg.ple_embed_dim,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.conv_kernel_size,
        )?;
        let heads = cfg.ngram_heads();
        let head_dim = (cfg.ple_embed_dim / heads) as usize;
        let multipliers = build_layer_multipliers(
            cfg.vocab_size,
            cfg.ngram_size as usize,
            ple_layer_index,
            cfg.seed,
        );
        let (head_sizes, head_offsets, total) =
            head_layout(cfg.ngram_vocab_size_base, ple_layer_index, heads);
        let divisor = cfg.vocab_divisor.max(1);
        let padded = total.div_ceil(divisor) * divisor;
        check_buffer(
            dir,
            store,
            &format!("{prefix}.layer_multipliers"),
            &multipliers,
        )?;
        check_buffer(
            dir,
            store,
            &format!("{prefix}.ngram_heads_vocab_sizes"),
            &head_sizes,
        )?;
        check_buffer(
            dir,
            store,
            &format!("{prefix}.ngram_heads_offsets"),
            &head_offsets,
        )?;

        // the shard tensors: `shard_0..shard_{N-1}`, or one unsharded table
        let mut metas: Vec<(String, &TensorMeta)> = Vec::new();
        loop {
            let name = format!("{prefix}.ngram_embedding.shard_{}.weight", metas.len());
            match store.find(&name) {
                Some(m) => metas.push((name, m)),
                None => break,
            }
        }
        if metas.is_empty() {
            let name = format!("{prefix}.ngram_embedding.weight");
            let m = store
                .find(&name)
                .ok_or_else(|| format!("no n-gram table under {prefix}.ngram_embedding"))?;
            metas.push((name, m));
        } else if metas.len() as u64 != cfg.split_ngram_parts {
            return Err(format!(
                "{prefix}: {} n-gram shards, the config says split_ngram_parts={}",
                metas.len(),
                cfg.split_ngram_parts
            ));
        }
        let split_parts = metas.len() as u64;
        let dtype = match metas[0].1.dtype.as_str() {
            "BF16" => RowDtype::Bf16,
            "F32" => RowDtype::F32,
            "F8_E4M3" => {
                let name = format!("{prefix}.ngram_embedding.weight_scale");
                RowDtype::fp8(read_table_scale(dir, store, &name)?)?
            }
            other => {
                return Err(format!(
                    "{}: unsupported n-gram table dtype {other}",
                    metas[0].0
                ))
            }
        };
        let shard_rows = metas[0].1.shape.first().copied().unwrap_or(0);
        // the shards are equal row blocks that together hold the padded table
        if shard_rows.checked_mul(split_parts) != Some(padded) {
            return Err(format!(
                "{prefix}: {split_parts} shards of {shard_rows} rows, the table has {padded} rows \
                 ({total} hashed, padded to a multiple of {divisor})"
            ));
        }
        let mut files: Vec<File> = Vec::new();
        let mut paths = Vec::new();
        let mut file_of: HashMap<String, usize> = HashMap::new();
        let mut shards = Vec::with_capacity(metas.len());
        for (name, m) in &metas {
            let row_bytes = head_dim as u64 * dtype.size();
            let ok = m.dtype == metas[0].1.dtype
                && m.shape == [shard_rows, head_dim as u64]
                && m.nbytes as u64 == shard_rows * row_bytes
                && m.shard_idx.is_some();
            if !ok {
                return Err(format!(
                    "{name}: expected {:?}[{shard_rows}, {head_dim}] stored, found {}{:?} ({} bytes)",
                    metas[0].1.dtype, m.dtype, m.shape, m.nbytes
                ));
            }
            let file = match file_of.get(&m.shard_name) {
                Some(&i) => i,
                None => {
                    let path = dir.join(&m.shard_name);
                    let f = File::open(&path)
                        .map_err(|e| format!("{}: {e}", m.shard_name))?;
                    advise(&f, 0, 0, FileAdvice::Random);
                    files.push(f);
                    paths.push(path);
                    file_of.insert(m.shard_name.clone(), files.len() - 1);
                    files.len() - 1
                }
            };
            shards.push(ShardRef {
                file,
                offset: m.byte_offset as u64,
            });
        }
        let canon_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let table_key = TableKey {
            dir: canon_dir,
            prefix: prefix.to_string(),
            ple_layer_index,
            total_rows: shard_rows * split_parts,
            row_width: head_dim * dtype.kept() as usize,
            group: false,
        };
        Ok(Self {
            cfg: cfg.clone(),
            ple_layer_index,
            multipliers,
            head_sizes,
            head_offsets,
            head_dim,
            dtype,
            split_parts,
            shard_rows,
            shards,
            files: Arc::new(files),
            table_key,
            awake: FileAwake::new(paths),
            resident: None,
            chunked: OnceLock::new(),
            io_pool: OnceLock::new(),
            activity: Arc::new(PleActivity::new()),
            conv_state_len,
        })
    }

    pub fn config(&self) -> &PleConfig {
        &self.cfg
    }

    pub fn ple_layer_index(&self) -> u64 {
        self.ple_layer_index
    }

    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    pub fn head_sizes(&self) -> &[i64] {
        &self.head_sizes
    }

    pub fn head_offsets(&self) -> &[i64] {
        &self.head_offsets
    }

    /// Rolling state length of the layer's dilated convolution, `(conv_k - 1) * ngram_size`.
    pub fn conv_state_len(&self) -> u64 {
        self.conv_state_len
    }

    /// All validated shard payloads in row order, including padding in the last shard.
    #[cfg(test)]
    fn table_bytes(&self) -> Option<usize> {
        let rows = usize::try_from(self.shard_rows).ok()?.checked_mul(self.shards.len())?;
        rows.checked_mul(self.head_dim)?
            .checked_mul(self.dtype.size() as usize)
            .filter(|&bytes| bytes > 0 && bytes <= isize::MAX as usize)
    }

    pub(super) fn rows(&self) -> u64 {
        self.shard_rows * self.split_parts
    }

    /// Bytes of a row as it is looked up, in BF16.
    pub(super) fn row_width(&self) -> usize {
        self.head_dim * 2
    }

    /// Bytes of a row in the table that Direct keeps in host memory.
    fn kept_width(&self) -> usize {
        self.head_dim * self.dtype.kept() as usize
    }

    /// The on-disk span of a row: twice as wide for an F32 checkpoint as for the BF16 cache, half
    /// as wide for an FP8 one.
    fn cached_span(&self, row: u32) -> Result<(u64, usize, u64, usize), String> {
        // TODO(rusty-bends-overhaul): advice and reads use the same complete row of an open shard.
        let (shard, local) = resolve_q4_ple_shard(row.into(), self.split_parts, self.shard_rows)?;
        let s = self.shards[shard as usize];
        if s.file >= self.files.len() {
            return Err(format!("PLE row {row}: backing file is closed"));
        }
        let width = self.head_dim.checked_mul(self.dtype.size() as usize)
            .filter(|&w| (1..=512).contains(&w))
            .ok_or("PLE cache row wider than the conversion buffer")?;
        let at = local.checked_mul(width as u64)
            .and_then(|off| s.offset.checked_add(off))
            .filter(|&off| off <= i64::MAX as u64 - width as u64)
            .ok_or("PLE row offset overflow")?;
        Ok((shard, s.file, at, width))
    }

    /// Start independent checkpoint misses together. The positioned read below remains
    /// authoritative, including on filesystems that ignore the advice.
    pub(super) fn prefetch_cached_row(&self, row: u32) {
        if let Ok((_, file, at, width)) = self.cached_span(row) {
            self.awake.touch();
            advise(&self.files[file], at, width as u64, FileAdvice::WillNeed);
        }
    }

    pub(super) fn read_cached_row(&self, row: u32, dst: &mut [u8]) -> Result<(), String> {
        let (shard, file, at, width) = self.cached_span(row)?;
        if dst.len() != self.row_width() {
            return Err(format!("PLE row {row}: expected {} output bytes, got {}", self.row_width(), dst.len()));
        }
        let mut scratch = [0u8; 512];
        self.read_row_bf16(row.into(), shard, file, at, dst, &mut scratch[..width])
    }

    /// Stream each validated range into bounded staging, preserving BF16 bit patterns.
    pub(super) fn stream_device(
        &self,
        buf: &mut [u8],
        mut send: impl FnMut(&[u8], u64) -> Result<(), String>,
    ) -> Result<(), String> {
        let raw_width = self.head_dim * self.dtype.size() as usize;
        let chunk_rows = buf.len() / raw_width.max(self.row_width());
        if chunk_rows == 0 {
            return Err("PLE staging cannot hold one checkpoint row".into());
        }
        let mut offset = 0u64;
        let mut stored_row = vec![0u8; raw_width];
        for s in &self.shards {
            let mut row = 0u64;
            while row < self.shard_rows {
                let count = (self.shard_rows - row).min(chunk_rows as u64) as usize;
                let (bytes, stored) = (count * self.row_width(), count * raw_width);
                // Rows narrower than BF16 go to the end of its span, so that none is overwritten
                // before its turn to be converted in place, front to back.
                let at = bytes.saturating_sub(stored);
                self.files[s.file]
                    .read_exact_at(&mut buf[at..at + stored], s.offset + row * raw_width as u64)
                    .map_err(|e| format!("stream PLE shard: {e}"))?;
                if self.dtype != RowDtype::Bf16 {
                    for i in 0..count {
                        stored_row.copy_from_slice(&buf[at + i * raw_width..][..raw_width]);
                        self.dtype.to_bf16(&stored_row, &mut buf[i * self.row_width()..][..self.row_width()]);
                    }
                }
                send(&buf[..bytes], offset)?;
                offset += bytes as u64;
                row += count as u64;
            }
        }
        Ok(())
    }

    pub(super) fn close_backing(&mut self) {
        self.files = Arc::new(Vec::new());
        self.awake = FileAwake::default();
    }

    /// Host memory of the flat BF16 table of [`Self::load_resident`].
    pub(super) fn resident_bytes(&self) -> Option<u64> {
        AnonMap::base_mapped_len(self.rows().checked_mul(self.row_width() as u64)?)
    }

    /// Host memory of the table Direct loads in the background.
    fn kept_bytes(&self) -> Option<u64> {
        AnonMap::base_mapped_len(self.rows().checked_mul(self.kept_width() as u64)?)
    }

    fn backing(&self, layer_label: usize, kept: Option<Arc<Kept>>) -> ResidentBacking {
        ResidentBacking {
            layer_label,
            dtype: self.dtype,
            head_dim: self.head_dim,
            split_parts: self.split_parts,
            shard_rows: self.shard_rows,
            shards: self.shards.clone(),
            files: Arc::clone(&self.files),
            kept,
        }
    }

    fn group_key(&self) -> TableKey {
        TableKey { group: true, ..self.table_key.clone() }
    }

    /// Rows of a chunk of the table for several cards.
    fn group_rows(&self) -> u64 {
        // (tests have tables of a few rows)
        let bytes = if cfg!(test) { 4096 } else { DEFAULT_CHUNK_BYTES };
        (bytes / self.kept_width() as u64).max(1)
    }

    /// What this table holds, as every process that opens the checkpoint finds it.
    // TODO(rusty-bends-overhaul): two checkpoints, formats or layouts have different marks.
    fn mark(&self) -> Result<u64, String> {
        use std::os::unix::fs::MetadataExt;
        let values = if let RowDtype::Fp8(v) = &self.dtype { v.as_slice() } else { &[] };
        let mut words = vec![self.ple_layer_index, self.dtype.size(), self.head_dim as u64, self.split_parts, self.shard_rows];
        words.extend(values.iter().map(|&v| u64::from(v)));
        words.extend(self.shards.iter().flat_map(|s| [s.file as u64, s.offset]));
        for f in self.files.iter() {
            let m = f.metadata().map_err(|e| format!("a file of the PLE table: {e}"))?;
            words.extend([m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64]);
        }
        let words: Vec<u8> = words.into_iter().flat_map(u64::to_le_bytes).collect();
        Ok(host_table::mark([self.table_key.prefix.as_bytes(), words.as_slice()]))
    }

    /// The table of this checkpoint that this process keeps for several cards already.
    pub(super) fn kept_for_cards(&self) -> Option<Arc<ResidentTable>> {
        ResidentTable::live(&self.group_key())
    }

    /// Makes the one table that the processes of several cards read. It loads when it is told to
    /// ([`ResidentTable::begin`]). `None`: there is no room for a part of it.
    pub(super) fn keep_for_cards(
        &self,
        layer_label: usize,
        tier: PleTier,
        prefix_reserve: Option<u64>,
        mem: HostMemory,
    ) -> Result<Option<Arc<ResidentTable>>, String> {
        let total = self.kept_bytes().ok_or("PLE resident table size overflow")?;
        let free = ple_storage::direct_ram_available(&mem, prefix_reserve);
        let reserve = ple_storage::direct_reserved_bytes(&mem, prefix_reserve);
        let plan = tier.direct_plan(total, free, reserve, &mem.describe())?;
        let rows = self.group_rows();
        let chunks = ResidentTable::chunks_for_budget(self.rows(), self.kept_width(), rows, plan.target_bytes);
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        super::mem_report::say(format_args!(
            "[gaudium] PLE L{layer_label}: {} of {:.2} GiB in memory once for all cards ({:.2} GiB available for it, {:.2} GiB reserved; {})",
            if chunks == 0 { "nothing".into() } else { format!("{:.2}", gib(plan.target_bytes.min(total))) },
            gib(total),
            gib(free),
            gib(reserve),
            mem.describe(),
        ));
        if chunks == 0 {
            return if plan.strict { Err("--ple-tier needs at least one part of the table in memory".into()) } else { Ok(None) };
        }
        let width = self.kept_width() as u64;
        let kept = Arc::new(Kept::make(self.mark()?, self.rows() * width, rows * width)?);
        let host = cfg!(test).then_some(mem);
        Ok(Some(ResidentTable::open_or_start_inner(
            self.group_key(),
            self.backing(layer_label, Some(kept)),
            // (its own: this one looks up no rows, and holds nothing longer than the table lives)
            Arc::new(PleActivity::new()),
            plan.target_bytes,
            prefix_reserve,
            rows,
            host,
        )))
    }

    /// Reads this table's rows from the one the server keeps at one of `places`.
    pub(super) fn join_group(&self, places: &[String]) -> Result<(), String> {
        let (rows, width) = (self.group_rows(), self.kept_width() as u64);
        let seen = Seen::find(places, self.mark()?, self.rows() * width, rows * width)?;
        let table = GroupTable::new(seen, self.dtype, rows, width as usize, &self.activity);
        self.chunked.set(InRam::Group(table)).map_err(|_| "this PLE table is in memory already".to_string())
    }

    /// Starts background host-RAM loading for Direct Qwen4 according to `tier` and live host/cgroup
    /// memory (reserving `prefix_reserve` for prompt cache plus OS headroom). Never blocks "ready".
    pub(crate) fn start_background_ram(
        &self,
        layer_label: usize,
        tier: PleTier,
        prefix_reserve: Option<u64>,
    ) -> Result<(), String> {
        self.start_background_ram_with_host(layer_label, tier, prefix_reserve, None)
    }

    fn start_background_ram_with_host(
        &self,
        layer_label: usize,
        tier: PleTier,
        prefix_reserve: Option<u64>,
        host_override: Option<HostMemory>,
    ) -> Result<(), String> {
        if let Some(InRam::Group(_)) = self.chunked.get() {
            super::mem_report::say(format_args!("[gaudium] PLE L{layer_label}: rows come from the one table the server keeps for all cards"));
            return Ok(());
        }
        let total_bytes = self
            .kept_bytes()
            .ok_or("PLE resident table size overflow")?;
        let mem = host_override.clone().unwrap_or_else(HostMemory::read);
        let ram_free = ple_storage::direct_ram_available(&mem, prefix_reserve);
        let reserve = ple_storage::direct_reserved_bytes(&mem, prefix_reserve);
        let plan = tier.direct_plan(total_bytes, ram_free, reserve, &mem.describe())?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if plan.target_bytes == 0 {
            if tier.is_nvme_only() {
                super::mem_report::say(format_args!(
                    "[gaudium] PLE L{layer_label}: NVMe file reads (--ple-tier nvme, parallel disk reads)"
                ));
            } else {
                super::mem_report::say(format_args!(
                    "[gaudium] PLE L{layer_label}: host RAM short for {:.2} GiB table; using parallel file reads (available for PLE {:.2} GiB, reserved {:.2} GiB; {})",
                    gib(total_bytes),
                    gib(ram_free),
                    gib(reserve),
                    mem.describe(),
                ));
            }
            return Ok(());
        }
        let chunk_rows = (DEFAULT_CHUNK_BYTES / self.kept_width() as u64).max(1);
        let target_chunks =
            ResidentTable::chunks_for_budget(self.rows(), self.kept_width(), chunk_rows, plan.target_bytes);
        if target_chunks == 0 {
            if plan.strict {
                return Err(format!(
                    "--ple-tier needs at least one RAM chunk, and {:.2} GiB are available after reserves ({})",
                    gib(ram_free),
                    mem.describe()
                ));
            }
            super::mem_report::say(format_args!(
                "[gaudium] PLE L{layer_label}: host RAM short for one chunk; using parallel file reads (available for PLE {:.2} GiB, reserved {:.2} GiB; {})",
                gib(ram_free),
                gib(reserve),
                mem.describe(),
            ));
            return Ok(());
        }
        let backing = self.backing(layer_label, None);
        #[cfg(test)]
        let table = match host_override {
            Some(host) => ResidentTable::open_or_start_with_host(
                self.table_key.clone(),
                backing,
                Arc::clone(&self.activity),
                plan.target_bytes,
                prefix_reserve,
                chunk_rows,
                host,
            ),
            None => ResidentTable::open_or_start(
                self.table_key.clone(),
                backing,
                Arc::clone(&self.activity),
                plan.target_bytes,
                prefix_reserve,
                chunk_rows,
            ),
        };
        #[cfg(not(test))]
        let table = {
            let _ = host_override;
            ResidentTable::open_or_start(
                self.table_key.clone(),
                backing,
                Arc::clone(&self.activity),
                plan.target_bytes,
                prefix_reserve,
                chunk_rows,
            )
        };
        let total_chunks = table.total_chunks();
        let _ = self.chunked.set(InRam::Own(table));
        if (target_chunks as u64) < total_chunks {
            super::mem_report::say(format_args!(
                "[gaudium] PLE L{layer_label}: host RAM partial load started in background ({:.2}/{:.2} GiB, {}/{} chunks; available for PLE {:.2} GiB, reserved {:.2} GiB; {})",
                gib(plan.target_bytes),
                gib(total_bytes),
                target_chunks,
                total_chunks,
                gib(ram_free),
                gib(reserve),
                mem.describe(),
            ));
        } else {
            super::mem_report::say(format_args!(
                "[gaudium] PLE L{layer_label}: background RAM load started ({:.2} GiB, {} chunks; available for PLE {:.2} GiB, reserved {:.2} GiB; {})",
                gib(total_bytes),
                total_chunks,
                gib(ram_free),
                gib(reserve),
                mem.describe(),
            ));
        }
        Ok(())
    }

    /// Snapshot of cumulative PLE lookup counters and RAM residency.
    pub fn stats(&self) -> PleLookupStats {
        let width = if self.resident.is_some() { self.row_width() } else { self.kept_width() };
        let total_bytes = self.rows().saturating_mul(width as u64);
        let (loaded_chunks, total_chunks, loaded_bytes, corrupt_chunks) =
            if let Some(ram) = self.chunked.get() {
                ram.counts()
            } else if self.resident.is_some() {
                (1, 1, total_bytes, 0)
            } else {
                (0, 0, 0, 0)
            };
        PleLookupStats {
            ram_rows: self.activity.ram_rows.load(Ordering::Relaxed),
            disk_rows: self.activity.disk_rows.load(Ordering::Relaxed),
            disk_wait_ns: self.activity.disk_wait_ns.load(Ordering::Relaxed),
            loaded_chunks,
            total_chunks,
            loaded_bytes,
            total_bytes,
            corrupt_chunks,
        }
    }

    /// Publish the resident rows only after every read completes successfully.
    pub(super) fn load_resident(&mut self, budget: &mut Admitted) -> Result<(), String> {
        let bytes = self
            .rows()
            .checked_mul(self.row_width() as u64)
            .ok_or("PLE table exceeds host address space")?;
        let mut table = AnonMap::base_pages(bytes, budget)?;
        if self.dtype == RowDtype::Bf16 {
            let shard_bytes = bytes as usize / self.shards.len();
            let payloads = table.as_mut_slice()[..bytes as usize].chunks_exact_mut(shard_bytes);
            for (shard, dst) in self.shards.iter().zip(payloads) {
                let file = &self.files[shard.file];
                advise(file, 0, 0, FileAdvice::Sequential);
                let result = file.read_exact_at(dst, shard.offset);
                advise(file, 0, 0, FileAdvice::Random);
                result.map_err(|e| format!("read PLE shard at byte {}: {e}", shard.offset))?;
            }
        } else {
            // Store canonical BF16 once. The RAM budget describes the same rows as HBM.
            let mut block = vec![0; (self.shard_rows as usize * self.head_dim * 4).min(1 << 20)];
            self.stream_device(&mut block, |rows, off| {
                let at = off as usize;
                table.as_mut_slice()[at..at + rows.len()].copy_from_slice(rows);
                Ok(())
            })?;
        }
        self.resident = Some(table);
        self.awake = FileAwake::default();
        Ok(())
    }

    /// Open checkpoint files (one per safetensors file holding a shard).
    pub fn open_files(&self) -> usize {
        self.files.len()
    }

    /// The table rows of `tokens` following the context `ctx` (the context is not changed):
    /// `tokens.len() * ngram_heads` rows, token-major, heads of the 2-gram first.
    pub fn ngram_rows(&self, ctx: &PleContext, tokens: &[i32]) -> Vec<u64> {
        ngram_rows_of(
            &self.multipliers,
            &self.head_sizes,
            &self.head_offsets,
            self.cfg.ngram_size as usize,
            self.cfg.heads_per_ngram as usize,
            self.cfg.eos_token_id,
            ctx,
            tokens,
        )
    }

    /// Asks for the rows of several sequences before the first is waited for, `inputs` being each
    /// one's context and tokens. Lookups still read every row themselves and report its faults.
    pub(super) fn request<'a>(&self, inputs: impl Iterator<Item = (&'a PleContext, &'a [i32])>) {
        if self.resident.is_some() {
            return;
        }
        if let Some(ram) = self.chunked.get() {
            let (there, all, _, damaged) = ram.counts();
            if there == all && damaged == 0 {
                return;
            }
        }
        for (ctx, tokens) in inputs {
            for row in self.ngram_rows(ctx, tokens) {
                if let Ok(row) = u32::try_from(row) {
                    self.prefetch_cached_row(row);
                }
            }
        }
    }

    /// Writes the `[tokens.len(), ple_embed_dim]` BF16 embedding rows of `tokens` following the
    /// context `ctx` as little-endian BF16 bytes into `out` (the context is not changed).
    pub fn lookup_bf16_bytes(
        &self,
        ctx: &PleContext,
        tokens: &[i32],
        out: &mut [u8],
    ) -> Result<(), String> {
        self.lookup_with_worker_limit(ctx, tokens, out, 16)
    }

    /// Looks up multiple `(ctx, tokens)` slices in one call so all disk misses across lanes
    /// issue in parallel together. `out` receives each slice's BF16 rows concatenated in order.
    pub fn lookup_batch_bf16_bytes(
        &self,
        inputs: &[(&PleContext, &[i32])],
        out: &mut [u8],
    ) -> Result<(), String> {
        let dim = self.cfg.ple_embed_dim as usize;
        let total_tokens: usize = inputs.iter().map(|(_, t)| t.len()).sum();
        let want = total_tokens * dim * 2;
        if out.len() != want {
            return Err(format!(
                "PLE byte output holds {} bytes, {} tokens need {want}",
                out.len(),
                total_tokens,
            ));
        }
        if total_tokens == 0 {
            return Ok(());
        }
        let heads = self.cfg.ngram_heads() as usize;
        let mut rows = Vec::with_capacity(total_tokens * heads);
        for &(ctx, tokens) in inputs {
            rows.extend(self.ngram_rows(ctx, tokens));
        }
        self.lookup_rows_bf16_bytes(&rows, out, 16)
    }

    /// Cap the number of workers without changing the read order, row
    /// deduplication, or precision. All work finishes in this call.
    pub(super) fn lookup_with_worker_limit(
        &self,
        ctx: &PleContext,
        tokens: &[i32],
        out: &mut [u8],
        worker_limit: usize,
    ) -> Result<(), String> {
        let dim = self.cfg.ple_embed_dim as usize;
        let want = tokens.len() * dim * 2;
        if out.len() != want {
            return Err(format!(
                "PLE byte output holds {} bytes, {} tokens need {want}",
                out.len(),
                tokens.len(),
            ));
        }
        let rows = self.ngram_rows(ctx, tokens);
        self.lookup_rows_bf16_bytes(&rows, out, worker_limit)
    }

    fn lookup_rows_bf16_bytes(
        &self,
        rows: &[u64],
        out: &mut [u8],
        worker_limit: usize,
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        self.activity.note_lookup();
        let head_bytes = self.head_dim * 2;
        let row_bytes = self.head_dim * self.dtype.size() as usize;
        if let Some(table) = &self.resident {
            for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(head_bytes)) {
                // TODO(rusty-bends-overhaul): validated equal-sized shards concatenate in global row order.
                resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let at = row as usize * head_bytes;
                dst.copy_from_slice(&table.as_slice()[at..at + head_bytes]);
            }
            self.activity
                .ram_rows
                .fetch_add(rows.len() as u64, Ordering::Relaxed);
            return Ok(());
        }

        // Fast pass over chunked RAM table when active; only missing rows hit disk.
        let mut misses: Vec<(u64, usize)> = Vec::new();
        if let Some(ram) = self.chunked.get() {
            let mut ram_hits = 0u64;
            for (k, &row) in rows.iter().enumerate() {
                resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let dst = &mut out[k * head_bytes..(k + 1) * head_bytes];
                if ram.try_read_row(row, dst) {
                    ram_hits += 1;
                } else {
                    misses.push((row, k));
                }
            }
            if ram_hits > 0 {
                self.activity.ram_rows.fetch_add(ram_hits, Ordering::Relaxed);
            }
            if misses.is_empty() {
                return Ok(());
            }
        } else {
            misses.reserve(rows.len());
            for (k, &row) in rows.iter().enumerate() {
                misses.push((row, k));
            }
        }

        // Disk miss path: deduplicate, sort by (file, offset), and read in parallel so a step
        // waits for ~1 disk read RTT rather than 16 (or 128 for drafted tokens).
        let t_disk = Instant::now();
        let _miss_guard = self.activity.begin_disk_miss();
        self.awake.touch();
        let miss_count = misses.len() as u64;
        misses.sort_unstable_by_key(|&(r, _)| r);
        let mut uniq: Vec<(u64, u64, usize, u64)> = Vec::with_capacity(misses.len());
        let mut dst_of: Vec<(usize, usize)> = Vec::with_capacity(misses.len());
        let mut prev_row = u64::MAX;
        for &(row, k) in &misses {
            if row != prev_row || uniq.is_empty() {
                let (shard, in_shard) =
                    resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let s = self.shards[shard as usize];
                if s.file >= self.files.len() {
                    return Err(format!("PLE row {row}: backing file is closed"));
                }
                let at = s.offset + in_shard * row_bytes as u64;
                uniq.push((row, shard, s.file, at));
                prev_row = row;
            }
            dst_of.push((uniq.len() - 1, k));
        }
        let mut read_order: Vec<usize> = (0..uniq.len()).collect();
        read_order.sort_unstable_by_key(|&i| (uniq[i].2, uniq[i].3));
        let ordered_items: Vec<(u64, u64, usize, u64)> =
            read_order.iter().map(|&i| uniq[i]).collect();
        let pool = self.io_pool.get_or_init(PleIoPool::default_pool);
        let ordered_buf = pool.read_parallel(
            &self.files,
            &self.dtype,
            head_bytes,
            row_bytes,
            ordered_items,
            worker_limit,
        )?;
        let mut uniq_buf = vec![0u8; uniq.len() * head_bytes];
        for (j, &ui) in read_order.iter().enumerate() {
            uniq_buf[ui * head_bytes..(ui + 1) * head_bytes]
                .copy_from_slice(&ordered_buf[j * head_bytes..(j + 1) * head_bytes]);
        }
        for &(ui, k) in &dst_of {
            out[k * head_bytes..(k + 1) * head_bytes]
                .copy_from_slice(&uniq_buf[ui * head_bytes..(ui + 1) * head_bytes]);
        }
        self.activity
            .disk_rows
            .fetch_add(miss_count, Ordering::Relaxed);
        self.activity
            .disk_wait_ns
            .fetch_add(t_disk.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn read_row_bf16(
        &self,
        row: u64,
        shard: u64,
        file: usize,
        at: u64,
        dst: &mut [u8],
        stored: &mut [u8],
    ) -> Result<(), String> {
        read_row_bf16_at(&self.files[file], &self.dtype, at, row, shard, dst, stored)
    }

    /// Writes the `[tokens.len(), ple_embed_dim]` BF16 embedding rows of `tokens` following the
    /// context `ctx` into `out` (the context is not changed; [`PleContext::advance`] it past the
    /// tokens the sequence keeps).
    pub fn lookup_bf16(
        &self,
        ctx: &PleContext,
        tokens: &[i32],
        out: &mut [u16],
    ) -> Result<(), String> {
        let dim = self.cfg.ple_embed_dim as usize;
        if out.len() != tokens.len() * dim {
            return Err(format!(
                "PLE output holds {} values, {} tokens need {}",
                out.len(),
                tokens.len(),
                tokens.len() * dim
            ));
        }
        let mut raw = vec![0u8; out.len() * 2];
        self.lookup_bf16_bytes(ctx, tokens, &mut raw)?;
        for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
            *d = u16::from_le_bytes([c[0], c[1]]);
        }
        Ok(())
    }

    /// [`Self::lookup_bf16`], then advances the context past `tokens`.
    pub fn lookup_and_advance(
        &self,
        ctx: &mut PleContext,
        tokens: &[i32],
        out: &mut [u16],
    ) -> Result<(), String> {
        self.lookup_bf16(ctx, tokens, out)?;
        ctx.advance(tokens);
        Ok(())
    }
}

/// The embedding rows of a prompt tile, read while the card runs the tile before it.
pub(super) struct PleAhead {
    ctx: PleContext,
    tokens: Vec<i32>,
    rows: Vec<u8>,
}

impl PleAhead {
    /// Workers of one read ahead. It has a whole step's time, so it leaves the other cores alone.
    const WORKERS: usize = 8;

    /// The rows of `tokens` behind `ctx`. `None` when they cannot be read: the step that needs
    /// them reads them itself and reports the fault.
    pub(super) fn read(table: &Qwen4Ple, ctx: PleContext, tokens: Vec<i32>) -> Option<Self> {
        let mut rows = vec![0; tokens.len() * table.config().ple_embed_dim as usize * 2];
        table.lookup_with_worker_limit(&ctx, &tokens, &mut rows, Self::WORKERS).ok()?;
        Some(Self { ctx, tokens, rows })
    }

    /// The rows, when they are those of exactly `tokens` behind `ctx`.
    // TODO(rusty-bends-overhaul): a row depends on nothing but the context and the tokens, so
    // rows read ahead for equal ones are the rows a lookup returns now.
    pub(super) fn matching(self, ctx: &PleContext, tokens: &[i32]) -> Option<Vec<u8>> {
        (self.ctx == *ctx && self.tokens == tokens).then_some(self.rows)
    }
}

/// Reads one PLE row from `file` at byte offset `at` into canonical BF16 bytes in `dst`,
/// converting from any other type via `stored`, which holds a row as the file has it.
pub(crate) fn read_row_bf16_at(
    file: &File,
    dtype: &RowDtype,
    at: u64,
    row: u64,
    shard: u64,
    dst: &mut [u8],
    stored: &mut [u8],
) -> Result<(), String> {
    let plain = *dtype == RowDtype::Bf16;
    let into = if plain { &mut *dst } else { &mut *stored };
    file.read_exact_at(into, at)
        .map_err(|e| format!("PLE row {row} (shard {shard}): {e}"))?;
    if !plain {
        dtype.to_bf16(stored, dst);
    }
    Ok(())
}

pub(crate) fn f32_row_to_bf16(src: &[u8], dst: &mut [u8]) {
    for (d, c) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
        d.copy_from_slice(&f32_to_bf16(f32::from_le_bytes(c.try_into().unwrap())).to_le_bytes());
    }
}

/// Round-to-nearest-even BF16 of an `f32` (NaN stays NaN).
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let round = 0x7FFF + ((b >> 16) & 1);
    (b.wrapping_add(round) >> 16) as u16
}

/// The n-gram rows of `tokens` after the context: for the token at history position `p`, the
/// token `s` back is the history token there unless an end-of-sequence token lies in
/// `[p - s, p - 1]` (the n-gram would cross a segment start), in which case it is
/// end-of-sequence.
#[allow(clippy::too_many_arguments)]
fn ngram_rows_of(
    multipliers: &[i64],
    head_sizes: &[i64],
    head_offsets: &[i64],
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: i64,
    ctx: &PleContext,
    tokens: &[i32],
) -> Vec<u64> {
    let c = ctx.prev.len();
    let hist: Vec<i64> = ctx
        .prev
        .iter()
        .copied()
        .chain(tokens.iter().map(|&t| t as i64))
        .collect();
    let mut out = Vec::with_capacity(tokens.len() * (ngram_size - 1) * heads_per_ngram);
    let mut shifted = vec![0i64; ngram_size];
    for p in c..hist.len() {
        let mut crossed = false;
        for (s, slot) in shifted.iter_mut().enumerate() {
            // `crossed`: an end-of-sequence token at one of p - 1 ..= p - s
            let src = hist[p - s];
            if s > 0 && src == eos {
                crossed = true;
            }
            *slot = if s > 0 && crossed { eos } else { src };
        }
        for n in 2..=ngram_size {
            let mut mixed = shifted[0].wrapping_mul(multipliers[0]);
            for q in 1..n {
                mixed ^= shifted[q].wrapping_mul(multipliers[q]);
            }
            let first = (n - 2) * heads_per_ngram;
            for h in first..first + heads_per_ngram {
                let id = torch_remainder(mixed, head_sizes[h]) + head_offsets[h];
                out.push(id as u64);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn splitmix64_matches_the_reference_stream() {
        // values of the reference definition (the first is SplitMix64's known first output)
        assert_eq!(splitmix64(0), 0xe220a8397b1dcdaf);
        assert_eq!(splitmix64(1), 0x910a2dec89025cc1);
        assert_eq!(splitmix64(SPLITMIX_GAMMA), 0x6e789e6aa1b965f4);
        assert_eq!(splitmix64(u64::MAX), 0xe4d971771b652c20);
        assert_eq!(splitmix64(1234), 0xbb0cf61b2f181cdb);
    }

    #[test]
    fn layer_multipliers_match_the_reference() {
        assert_eq!(
            build_layer_multipliers(248320, 3, 0, 1234),
            [23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(
            build_layer_multipliers(248320, 3, 1, 1234),
            [3352040966061, 19752442147475, 10742103100073]
        );
        // a negative seed wraps as the reference's 64-bit mask does
        assert_eq!(
            build_layer_multipliers(1000, 3, 2, -5),
            [769203090989079, 7508402903417567, 547542906940797]
        );
        for m in build_layer_multipliers(248320, 3, 7, 99) {
            assert!(m % 2 == 1 && m > 0 && m < i64::MAX / 248320);
            assert!(m.checked_mul(248319).is_some());
        }
    }

    #[test]
    fn primes_and_head_layout_match_the_reference() {
        assert!(!is_prime(0) && !is_prime(1) && is_prime(2) && is_prime(3) && !is_prime(9));
        assert!(is_prime(10000019) && !is_prime(10000021));
        let small: Vec<u64> = (1..8).map(|c| find_nth_prime_after(0, c)).collect();
        assert_eq!(small, [2, 3, 5, 7, 11, 13, 17]);
        assert_eq!(find_nth_prime_after(13, 1), 17);
        assert_eq!(find_nth_prime_after(14, 2), 19);
        let (sizes, offsets, total) = head_layout(10_000_000, 0, 16);
        assert_eq!(
            sizes,
            [
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
            ]
        );
        assert_eq!(offsets[0], 0);
        for h in 1..16 {
            assert_eq!(offsets[h], offsets[h - 1] + sizes[h - 1]);
        }
        assert_eq!(total as i64, offsets[15] + sizes[15]);
        // layer 1 continues the prime sequence where layer 0 stopped
        let (s1, _, _) = head_layout(10_000_000, 1, 16);
        assert_eq!(s1[0], 10000349);
        assert_eq!(s1[0] as u64, find_nth_prime_after(9_999_999, 17));
    }

    #[test]
    fn remainder_is_a_floor_modulo_for_negative_values() {
        assert_eq!(torch_remainder(-7, 5), 3);
        assert_eq!(-7 % 5, -2); // what Rust's `%` would give
        assert_eq!(torch_remainder(i64::MIN, 10000019), 8797923);
        assert_eq!(torch_remainder(i64::MAX, 10000019), 1202095);
        assert_eq!(torch_remainder(-1, 1009), 1008);
        // a hash with bit 63 set still lands in its head's rows
        for a in [i64::MIN, -1, i64::MIN + 12345, -(1 << 40)] {
            let r = torch_remainder(a, 1013);
            assert!((0..1013).contains(&r));
        }
    }

    const EOS: i64 = 248044;

    fn tiny_cfg() -> PleConfig {
        PleConfig {
            vocab_size: 248320,
            ngram_size: 3,
            heads_per_ngram: 2,
            ngram_vocab_size_base: 1000,
            vocab_divisor: 64,
            seed: 1234,
            eos_token_id: EOS,
            ple_embed_dim: 8,
            conv_kernel_size: 4,
            split_ngram_parts: 4,
            ple_layer_ids: vec![2],
        }
    }

    /// The reference's full-sequence computation, step by step: the history is the context then
    /// the tokens; the segment start of each position is one past the last end-of-sequence
    /// position before it; shift `s` is valid when the position is at least `s` into its segment.
    fn reference_rows(cfg: &PleConfig, prev: &[i64], tokens: &[i32]) -> Vec<u64> {
        let mult = build_layer_multipliers(cfg.vocab_size, cfg.ngram_size as usize, 0, cfg.seed);
        let (sizes, offsets, _) = head_layout(cfg.ngram_vocab_size_base, 0, cfg.ngram_heads());
        let hist: Vec<i64> = prev
            .iter()
            .copied()
            .chain(tokens.iter().map(|&t| t as i64))
            .collect();
        let l = hist.len() as i64;
        let eos_pos: Vec<i64> = (0..l)
            .map(|i| {
                if hist[i as usize] == cfg.eos_token_id {
                    i
                } else {
                    -1
                }
            })
            .collect();
        let mut cummax = Vec::new();
        let mut c = -1;
        for &v in &eos_pos {
            c = c.max(v);
            cummax.push(c);
        }
        let prev_eos: Vec<i64> = std::iter::once(-1)
            .chain(cummax[..cummax.len() - 1].iter().copied())
            .collect();
        let seg_start: Vec<i64> = prev_eos.iter().map(|p| p + 1).collect();
        let n = cfg.ngram_size as usize;
        let shifted: Vec<Vec<i64>> = (0..n as i64)
            .map(|s| {
                (0..l)
                    .map(|p| {
                        let src = p - s;
                        let valid = p - seg_start[p as usize] >= s && src >= 0;
                        if valid {
                            hist[src.max(0) as usize]
                        } else {
                            cfg.eos_token_id
                        }
                    })
                    .collect()
            })
            .collect();
        let hpn = cfg.heads_per_ngram as usize;
        let mut rows = Vec::new();
        for p in prev.len()..l as usize {
            for g in 2..=n {
                let mut mixed = shifted[0][p].wrapping_mul(mult[0]);
                for q in 1..g {
                    mixed ^= shifted[q][p].wrapping_mul(mult[q]);
                }
                for h in (g - 2) * hpn..(g - 1) * hpn {
                    rows.push((mixed.rem_euclid(sizes[h]) + offsets[h]) as u64);
                }
            }
        }
        rows
    }

    /// Ids written by the reference definition (a pure-Python transcription of it) for this
    /// sequence, layer 0, heads of size the first four primes after 999.
    #[test]
    fn rows_match_the_reference_values() {
        let cfg = tiny_cfg();
        let seq = [5, 248044, 7, 7, 248044, 248044, 9, 3, 100000, 248043];
        let want: [[u64; 4]; 10] = [
            [136, 1304, 2261, 3762],
            [925, 1474, 2252, 3640],
            [363, 1453, 2777, 3595],
            [246, 1970, 2521, 3271],
            [913, 1676, 2847, 3819],
            [641, 1042, 2269, 3155],
            [639, 1576, 2988, 3752],
            [150, 1236, 2496, 3769],
            [350, 1075, 2454, 3151],
            [151, 1781, 2944, 3311],
        ];
        let want: Vec<u64> = want.iter().flatten().copied().collect();
        assert_eq!(reference_rows(&cfg, &[EOS, EOS], &seq), want);
        let mult = build_layer_multipliers(cfg.vocab_size, 3, 0, cfg.seed);
        let (sizes, offsets, _) = head_layout(cfg.ngram_vocab_size_base, 0, cfg.ngram_heads());
        let ctx = PleContext::new(&cfg);
        assert_eq!(
            ngram_rows_of(&mult, &sizes, &offsets, 3, 2, EOS, &ctx, &seq),
            want
        );
    }

    /// A small deterministic token stream with frequent end-of-sequence tokens.
    fn stream(len: usize, seed: u64) -> Vec<i32> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = splitmix64(x);
                if x % 5 == 0 {
                    EOS as i32
                } else {
                    (x % 248320) as i32
                }
            })
            .collect()
    }

    #[test]
    fn decode_steps_equal_one_prefill_and_rollback_restores() {
        let cfg = tiny_cfg();
        let mult = build_layer_multipliers(cfg.vocab_size, 3, 0, cfg.seed);
        let (sizes, offsets, _) = head_layout(cfg.ngram_vocab_size_base, 0, cfg.ngram_heads());
        let rows =
            |ctx: &PleContext, t: &[i32]| ngram_rows_of(&mult, &sizes, &offsets, 3, 2, EOS, ctx, t);
        for seed in 0..20 {
            let seq = stream(64, seed);
            let full = rows(&PleContext::new(&cfg), &seq);
            assert_eq!(full, reference_rows(&cfg, &[EOS, EOS], &seq));
            // chunks of 1, 2, 3, ... tokens (decode steps, verify blocks)
            let mut ctx = PleContext::new(&cfg);
            let mut got = Vec::new();
            let mut i = 0;
            let mut k = 1 + seed as usize % 3;
            while i < seq.len() {
                let j = (i + k).min(seq.len());
                got.extend(rows(&ctx, &seq[i..j]));
                // a rejected draft: look up and advance past junk, then roll back
                let snap = ctx.snapshot();
                let junk = stream(1 + k % 4, seed + 100 + i as u64);
                let _ = rows(&ctx, &junk);
                ctx.advance(&junk);
                ctx.restore(&snap);
                assert_eq!(ctx.snapshot(), snap);
                ctx.advance(&seq[i..j]);
                i = j;
                k = k % 4 + 1;
            }
            assert_eq!(got, full, "seed {seed}");
            assert_eq!(ctx.tokens(), [seq[62] as i64, seq[63] as i64]);
        }
    }

    #[test]
    fn an_end_of_sequence_token_starts_a_new_segment() {
        let cfg = tiny_cfg();
        let mult = build_layer_multipliers(cfg.vocab_size, 3, 0, cfg.seed);
        let (sizes, offsets, _) = head_layout(cfg.ngram_vocab_size_base, 0, cfg.ngram_heads());
        let rows =
            |ctx: &PleContext, t: &[i32]| ngram_rows_of(&mult, &sizes, &offsets, 3, 2, EOS, ctx, t);
        let fresh = PleContext::new(&cfg);
        // after an end-of-sequence token the n-grams are those of a fresh sequence
        let after = rows(&fresh, &[11, 12, EOS as i32, 21, 22]);
        let alone = rows(&fresh, &[21, 22]);
        assert_eq!(&after[3 * 4..], &alone[..]);
        // ... also when the end-of-sequence token is only in the carried context
        let mut ctx = PleContext::new(&cfg);
        ctx.advance(&[11, 12, EOS as i32]);
        assert_eq!(rows(&ctx, &[21, 22]), alone);
        let mut ctx2 = PleContext::new(&cfg);
        ctx2.advance(&[11, EOS as i32, 12]);
        // the 3-gram of 21 crosses the boundary before 12: its first token reads as eos
        let r = rows(&ctx2, &[21]);
        assert_eq!(r, reference_rows(&cfg, &[EOS as i64, 12], &[21]));
        assert_eq!(r, reference_rows(&cfg, &[11, EOS, 12], &[21])[..]);
    }

    // ------------------------------------------------------------------ checkpoint shards

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-q4ple-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A safetensors file of `(name, dtype, shape, bytes)` tensors.
    fn write_st(path: &Path, tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) {
        let mut header = Vec::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let beg = data.len();
            data.extend_from_slice(bytes);
            let dims: Vec<String> = shape.iter().map(u64::to_string).collect();
            header.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{beg},{}]}}",
                dims.join(","),
                data.len()
            ));
        }
        let h = format!("{{{}}}", header.join(","));
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(h.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    /// The BF16 value stored at (row, col): a pattern that names its row.
    fn cell(row: u64, col: u64) -> u16 {
        (row as u16).wrapping_mul(31) ^ (col as u16) ^ ((row >> 16) as u16)
    }

    const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding";

    /// The scale of the released FP8 table, a BF16 number: 21 / 4096.
    const SCALE: f32 = 0.005126953125;

    /// Every type a table can be stored in.
    fn dtypes() -> [RowDtype; 3] {
        [RowDtype::Bf16, RowDtype::F32, RowDtype::fp8(SCALE).unwrap()]
    }

    /// A checkpoint of the tiny config's table: `parts` equal shards over two files, with or
    /// without the derived buffers.
    fn write_checkpoint(dir: &Path, cfg: &PleConfig, with_buffers: bool, dtype: RowDtype) -> SafetensorsStore {
        let heads = cfg.ngram_heads();
        let head_dim = cfg.ple_embed_dim / heads;
        let (sizes, offsets, total) = head_layout(cfg.ngram_vocab_size_base, 0, heads);
        let padded = total.div_ceil(cfg.vocab_divisor) * cfg.vocab_divisor;
        let parts = cfg.split_ngram_parts;
        let rows = padded / parts;
        let mut files: Vec<Vec<(String, &str, Vec<u64>, Vec<u8>)>> = vec![Vec::new(), Vec::new()];
        for k in 0..parts {
            let mut bytes = Vec::new();
            for r in k * rows..(k + 1) * rows {
                for c in 0..head_dim {
                    let val = cell(r, c);
                    match dtype {
                        RowDtype::Bf16 => bytes.extend_from_slice(&val.to_le_bytes()),
                        RowDtype::F32 => bytes.extend_from_slice(&((u32::from(val) << 16) | 0x8000).to_le_bytes()),
                        RowDtype::Fp8(_) => bytes.push(val as u8),
                    }
                }
            }
            files[(k % 2) as usize].push((
                format!("{PREFIX}.ngram_embedding.shard_{k}.weight"),
                match dtype { RowDtype::Bf16 => "BF16", RowDtype::F32 => "F32", RowDtype::Fp8(_) => "F8_E4M3" },
                vec![rows, head_dim],
                bytes,
            ));
        }
        if matches!(dtype, RowDtype::Fp8(_)) {
            let scale = f32_to_bf16(SCALE).to_le_bytes().to_vec();
            files[1].push((format!("{PREFIX}.ngram_embedding.weight_scale"), "BF16", vec![1], scale));
        }
        if with_buffers {
            let i64s = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let mult = build_layer_multipliers(cfg.vocab_size, 3, 0, cfg.seed);
            files[0].push((
                format!("{PREFIX}.layer_multipliers"),
                "I64",
                vec![3],
                i64s(&mult),
            ));
            files[1].push((
                format!("{PREFIX}.ngram_heads_vocab_sizes"),
                "I64",
                vec![heads],
                i64s(&sizes),
            ));
            files[1].push((
                format!("{PREFIX}.ngram_heads_offsets"),
                "I64",
                vec![heads],
                i64s(&offsets),
            ));
        }
        let mut map = Vec::new();
        for (i, f) in files.iter().enumerate() {
            let name = format!("model-0000{}-of-00002.safetensors", i + 1);
            write_st(&dir.join(&name), f);
            for (t, _, _, _) in f {
                map.push(format!("\"{t}\":\"{name}\""));
            }
        }
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{{{}}}}}", map.join(",")),
        )
        .unwrap();
        SafetensorsStore::open(dir).unwrap()
    }

    #[test]
    fn lookups_read_the_hashed_rows_from_the_shards() {
        let cfg = tiny_cfg();
        let dir = temp_dir("read");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        assert_eq!(find_ple_embedding_prefixes(&store), [PREFIX]);
        let mut ple = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        assert_eq!(ple.open_files(), 2);
        let stored_bytes: u64 = store.names()
            .into_iter()
            .filter(|name| name.contains(".ngram_embedding.shard_"))
            .map(|name| store.get(name).unwrap().nbytes as u64)
            .sum();
        assert_eq!(ple.table_bytes().unwrap() as u64, stored_bytes);
        assert_eq!(ple.conv_state_len(), 9);
        let seq = stream(40, 7);
        let mut ctx = PleContext::new(&cfg);
        let mut out = vec![0u16; seq.len() * 8];
        ple.lookup_bf16(&ctx, &seq, &mut out).unwrap();
        let bytes = ple.resident_bytes().unwrap();
        let mut too_small = Admitted::ask(bytes - 1, bytes).unwrap();
        assert!(ple.load_resident(&mut too_small).is_err());
        assert!(ple.resident.is_none());
        let mut budget = Admitted::ask(bytes, bytes).unwrap();
        ple.load_resident(&mut budget).unwrap();
        assert_eq!(budget.left(), 0);
        let mut resident = vec![0; out.len()];
        ple.lookup_bf16(&ctx, &seq, &mut resident).unwrap();
        assert_eq!(resident, out);
        let rows = ple.ngram_rows(&ctx, &seq);
        assert_eq!(rows, reference_rows(&cfg, &[EOS, EOS], &seq));
        for (k, &row) in rows.iter().enumerate() {
            for c in 0..2u64 {
                assert_eq!(out[k * 2 + c as usize], cell(row, c), "row {row}");
            }
        }
        // step by step, with the context advanced, gives the same rows
        let mut step = vec![0u16; 8];
        for (i, &t) in seq.iter().enumerate() {
            ple.lookup_and_advance(&mut ctx, &[t], &mut step).unwrap();
            assert_eq!(step, out[i * 8..(i + 1) * 8]);
        }
        // a wrong output size is refused
        assert!(ple.lookup_bf16(&ctx, &seq[..2], &mut step).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A server closes the weight files behind its load and goes on reading rows from the drive.
    #[test]
    fn rows_come_from_the_drive_when_the_weight_files_are_closed() {
        for dtype in dtypes() {
            let cfg = tiny_cfg();
            let dir = temp_dir(&format!("closed-{}", dtype.size()));
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let ple = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let seq = stream(40, 7);
            let read = || {
                let mut out = vec![0u16; seq.len() * 8];
                ple.lookup_bf16(&PleContext::new(&cfg), &seq, &mut out).unwrap();
                out
            };
            let mapped = || std::fs::read_to_string("/proc/self/maps").unwrap().matches(dir.to_str().unwrap()).count();
            assert_eq!(mapped(), 2);
            let before = read();
            drop(store);
            assert_eq!((mapped(), ple.open_files()), (0, 2));
            assert!(read() == before);
            // its handles are its own: the names may go too
            std::fs::remove_dir_all(&dir).unwrap();
            assert!(read() == before);
        }
    }

    #[test]
    fn cached_spans_stay_in_the_shard_and_need_an_open_file() {
        let mut cfg = tiny_cfg();
        cfg.ple_embed_dim = cfg.ngram_heads() * 128;
        for dtype in dtypes() {
            let dir = temp_dir("span");
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let mut table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            for (i, shard) in table.shards.iter().enumerate() {
                let last = (i as u64 + 1) * table.shard_rows - 1;
                let (part, file, at, n) = table.cached_span(last as u32).unwrap();
                assert_eq!((part, file, n as u64), (i as u64, shard.file, 128 * dtype.size()));
                assert_eq!(at + n as u64, shard.offset + table.shard_rows * n as u64);
            }
            assert!(table.cached_span(table.rows() as u32).is_err());
            assert!(table.read_cached_row(0, &mut [0; 255]).is_err());
            table.shards[0].offset = u64::MAX - 32;
            assert!(table.cached_span(0).is_err());
            assert!(table.cached_span(1).is_err());
            table.close_backing();
            table.prefetch_cached_row(0);
            assert!(table.read_cached_row(0, &mut [0; 256]).is_err());
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rows_asked_for_ahead_are_the_rows_looked_up() {
        let cfg = tiny_cfg();
        let dir = temp_dir("request");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let mut table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        let mut ctx = PleContext::new(&cfg);
        let lookup = |table: &Qwen4Ple, ctx: &PleContext, id: i32| {
            let mut out = vec![0; cfg.ple_embed_dim as usize * 2];
            table.lookup_bf16_bytes(ctx, &[id], &mut out).map(|()| out)
        };
        let plain = lookup(&table, &ctx, 3).unwrap();
        ctx.advance(&[3]);
        let (first, second) = (PleContext::new(&cfg), ctx);
        table.request([(&first, &[3][..]), (&second, &[4][..])].into_iter());
        assert_eq!(lookup(&table, &first, 3).unwrap(), plain);
        assert!(lookup(&table, &second, 4).is_ok());
        // a table that has moved to the card has no files to ask
        table.close_backing();
        table.request([(&first, &[3][..])].into_iter());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn tiered_rows_match_flat_after_evictions_and_context_rollback() {
        use crate::engine::qwen4_ple_cache::{HotCache, ROW};
        let mut cfg = tiny_cfg();
        cfg.ple_embed_dim = cfg.ngram_heads() * 128;
        for dtype in dtypes() {
            let dir = temp_dir("tiered");
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let mut flat = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let source = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let bytes = flat.resident_bytes().unwrap();
            flat.load_resident(&mut Admitted::ask(bytes, bytes).unwrap())
                .unwrap();
            let mut device = vec![0; 3 * ROW];
            let mut cache = HotCache::new(3, 7).unwrap();
            let mut ctx = PleContext::new(&cfg);
            let mut streamed = Vec::new();
            source
                .stream_device(&mut vec![0; 3 * ROW * 2], |data, off| {
                    assert_eq!(off, streamed.len() as u64);
                    streamed.extend_from_slice(data);
                    Ok(())
                })
                .unwrap();
            for r in 0..120 {
                let saved = ctx.snapshot();
                let ids = [11 + (r / 12) % 4, 12, 13];
                let rows: Vec<_> = source
                    .ngram_rows(&ctx, &ids)
                    .into_iter()
                    .map(|n| n as u32)
                    .collect();
                let batch = cache
                    .lookup_prefetched(
                        &rows,
                        |row| source.prefetch_cached_row(row),
                        |row, dst| source.read_cached_row(row, dst),
                        64,
                    )
                    .unwrap();
                let mut expected = vec![0; rows.len() * ROW];
                flat.lookup_bf16_bytes(&ctx, &ids, &mut expected).unwrap();
                for &(k, slot) in &batch.uploads {
                    device[slot as usize * ROW..(slot as usize + 1) * ROW]
                        .copy_from_slice(&batch.host[k * ROW..(k + 1) * ROW]);
                }
                for (k, &slot) in batch.indices.iter().enumerate() {
                    let got = if slot < 0 {
                        &batch.host[k * ROW..(k + 1) * ROW]
                    } else {
                        &device[slot as usize * ROW..(slot as usize + 1) * ROW]
                    };
                    assert_eq!(got, &expected[k * ROW..(k + 1) * ROW]);
                    let source = rows[k] as usize * ROW;
                    assert_eq!(got, &streamed[source..source + ROW]);
                }
                ctx.advance(&ids);
                if r % 3 != 0 {
                    ctx.restore(&saved);
                }
            }
            assert!(cache.stats.hbm_evictions > 0 && cache.stats.ram_evictions > 0);
            assert!(
                cache.stats.hbm_hits > 0 && cache.stats.ram_hits > 0 && cache.stats.nvme_hits > 0
            );
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn a_checkpoint_that_disagrees_with_the_config_is_refused() {
        let cfg = tiny_cfg();
        let dir = temp_dir("bad");
        let store = write_checkpoint(&dir, &cfg, false, RowDtype::Bf16);
        // without the derived buffers the derived values serve
        assert!(Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).is_ok());
        // stored buffers of another layer index disagree
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let err = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 1).err().unwrap();
        assert!(err.contains("layer_multipliers"), "{err}");
        // another shard count
        let mut c2 = cfg.clone();
        c2.split_ngram_parts = 8;
        assert!(Qwen4Ple::open(&dir, &store, PREFIX, &c2, 0).is_err());
        // a padding the shards do not hold
        let mut c3 = cfg.clone();
        c3.vocab_divisor = 3000;
        assert!(Qwen4Ple::open(&dir, &store, PREFIX, &c3, 0).is_err());
        // geometry the verified check refuses
        let mut c4 = cfg.clone();
        c4.ple_embed_dim = 6;
        assert!(Qwen4Ple::open(&dir, &store, PREFIX, &c4, 0).is_err());
        assert!(Qwen4Ple::open(&dir, &store, "nope", &cfg, 0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_fields_and_layer_indices() {
        let tc = crate::json::parse_json(
            r#"{"vocab_size": 248320, "hidden_size": 2048, "eos_token_id": [248044, 248046],
                "ple_layer_ids": [2, 10], "ngram_vocab_size_base": 10000000,
                "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128}"#,
        )
        .unwrap();
        let cfg = PleConfig::from_text_config(&tc).unwrap().unwrap();
        assert_eq!(cfg.eos_token_id, 248044);
        assert_eq!(cfg.ple_embed_dim, 2048);
        assert_eq!(
            (cfg.ngram_size, cfg.heads_per_ngram, cfg.seed),
            (3, 8, 1234)
        );
        assert_eq!(cfg.ngram_heads(), 16);
        assert_eq!(cfg.ple_layer_index(1, 40), Some(0));
        assert_eq!(cfg.ple_layer_index(9, 40), Some(1));
        assert_eq!(cfg.ple_layer_index(2, 40), None);
        // an id past the model's layers maps to no layer
        assert_eq!(cfg.ple_layer_index(9, 9), None);
        let none = crate::json::parse_json(r#"{"vocab_size": 10}"#).unwrap();
        assert_eq!(PleConfig::from_text_config(&none).unwrap(), None);
        // the 35B layout: 128 equal shards hold the padded table
        let (_, _, total) = head_layout(10_000_000, 0, 16);
        let padded = total.div_ceil(512) * 512;
        assert_eq!(padded % 128, 0);
    }

    #[test]
    fn bounded_workers_match_default_reads_with_history_and_padding() {
        for dtype in dtypes() {
            let cfg = tiny_cfg();
            let dir = temp_dir("bounded-ple");
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let mut ctx = PleContext::new(&cfg);
            ctx.advance(&[454, 39]);
            for n in [16, 32, 64] {
                let mut tokens = stream(n - 5, 37);
                tokens.resize(n, tokens[n - 6]);
                let mut expected = vec![0; n * cfg.ple_embed_dim as usize * 2];
                let mut got = vec![0; expected.len()];
                table.lookup_bf16_bytes(&ctx, &tokens, &mut expected).unwrap();
                for limit in [1, 8] {
                    got.fill(0);
                    table.lookup_with_worker_limit(&ctx, &tokens, &mut got, limit).unwrap();
                    assert_eq!(got, expected);
                }
                assert!(table.lookup_with_worker_limit(&ctx, &tokens, &mut got[1..], 8).is_err());
            }
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn rows_read_ahead_serve_only_the_tile_they_were_read_for() {
        let cfg = tiny_cfg();
        let dir = temp_dir("ahead-ple");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        let prompt = stream(96, 41);
        let (first, next) = prompt.split_at(32);
        let mut ctx = PleContext::new(&cfg);
        ctx.advance(first);
        let mut expected = vec![0; next.len() * cfg.ple_embed_dim as usize * 2];
        table.lookup_bf16_bytes(&ctx, next, &mut expected).unwrap();
        let read = || PleAhead::read(&table, ctx.clone(), next.to_vec()).unwrap();
        assert_eq!(read().matching(&ctx, next).unwrap(), expected);
        // Another context, another token or another width reads its own rows.
        assert!(read().matching(&PleContext::new(&cfg), next).is_none());
        let mut other = next.to_vec();
        other[7] += 1;
        assert!(read().matching(&ctx, &other).is_none());
        assert!(read().matching(&ctx, &next[..32]).is_none());
        // A table that cannot be read gives nothing here. The step's own lookup fails.
        for f in std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "safetensors")) {
            std::fs::OpenOptions::new().write(true).open(f).unwrap().set_len(16).unwrap();
        }
        assert!(PleAhead::read(&table, ctx.clone(), next.to_vec()).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_resident_table_holds_the_rows_that_positioned_reads_convert() {
        for dtype in dtypes() {
            let cfg = tiny_cfg();
            let dir = temp_dir("resident-converted");
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let mut table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let ctx = PleContext::new(&cfg);
            let tokens = stream(40, 7);
            let mut expected = vec![0; tokens.len() * cfg.ple_embed_dim as usize];
            table.lookup_bf16(&ctx, &tokens, &mut expected).unwrap();
            let bytes = table.resident_bytes().unwrap();
            table.load_resident(&mut Admitted::ask(bytes, bytes).unwrap()).unwrap();
            let mut got = vec![0; expected.len()];
            table.lookup_bf16(&ctx, &tokens, &mut got).unwrap();
            assert_eq!(got, expected);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A code stands for its FP8 value times the table's scale, rounded once to BF16.
    #[test]
    fn an_fp8_table_reads_as_its_codes_times_the_scale() {
        let RowDtype::Fp8(value) = RowDtype::fp8(SCALE).unwrap() else { unreachable!() };
        assert_eq!(value[0x38], 0x3BA8); // 1.0
        assert_eq!(value[0xB8], 0xBBA8); // -1.0
        assert_eq!(value[0x00], 0);
        assert_eq!(value[0x3F], f32_to_bf16(1.875 * SCALE)); // 315 / 32768: a tie, to the even 0x3C1E
        assert_eq!(value[0x3F], 0x3C1E);
        assert_eq!(value[0x7E], f32_to_bf16(448.0 * SCALE));
        for (code, v) in value.iter().enumerate() {
            assert_eq!(f32::from_bits(u32::from(*v) << 16).is_nan(), code & 0x7F == 0x7F, "{code:#x}");
        }
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e36] {
            assert!(RowDtype::fp8(bad).is_err(), "{bad}");
        }
        // The rows of a checkpoint are those values, and without its scale it is refused.
        let cfg = tiny_cfg();
        let dir = temp_dir("fp8-rows");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Fp8(value));
        let table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        let (ctx, seq) = (PleContext::new(&cfg), stream(40, 7));
        let mut out = vec![0u16; seq.len() * 8];
        table.lookup_bf16(&ctx, &seq, &mut out).unwrap();
        for (k, &row) in table.ngram_rows(&ctx, &seq).iter().enumerate() {
            for c in 0..2u64 {
                assert_eq!(out[k * 2 + c as usize], value[usize::from(cell(row, c) as u8)], "row {row}");
            }
        }
        let err = read_table_scale(&dir, &store, &format!("{PREFIX}.ngram_embedding.shard_0.weight")).unwrap_err();
        assert!(err.contains("unsupported scale dtype F8_E4M3"), "{err}");
        assert!(read_table_scale(&dir, &store, "nope").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The host memory asked for before the checkpoint is opened is what the table will take.
    #[test]
    fn the_config_tells_the_size_of_the_table_in_either_format() {
        let dir = temp_dir("declared");
        let text = r#""text_config": {"vocab_size": 248320, "hidden_size": 2048, "eos_token_id": 248044, "ple_layer_ids": [2],
            "ngram_vocab_size_base": 10000000, "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128}"#;
        let bytes = |rest: &str| {
            std::fs::write(dir.join("config.json"), format!("{{{text}{rest}}}")).unwrap();
            declared_table_bytes(&dir).unwrap()
        };
        let (_, _, total) = head_layout(10_000_000, 0, 16);
        let rows = total.div_ceil(512) * 512;
        assert_eq!(bytes(""), AnonMap::base_mapped_len(rows * 256).unwrap());
        let fp8 = r#", "quantization_config": {"quant_method": "fp8", "modules_to_convert": ["ple.ple_embedding.ngram_embedding"]}"#;
        assert_eq!(bytes(fp8), AnonMap::base_mapped_len(rows * 128).unwrap());
        assert_eq!(bytes(r#", "quantization_config": {"quant_method": "fp8"}"#), bytes(""));
        assert_eq!(declared_table_bytes(&dir.join("nope")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f32_tables_round_to_bf16() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-2.5), 0xC020);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80); // tie to even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert!(f32_to_bf16(f32::NAN) & 0x7F80 == 0x7F80);
    }

    #[test]
    fn chunked_ram_partial_full_batch_and_checksum_fallback_match_disk_bit_for_bit() {
        use std::time::Duration;
        let cfg = tiny_cfg();
        for dtype in dtypes() {
            let dir = temp_dir(&format!("chunked-{}", dtype.size()));
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let disk_table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let seq = stream(48, 19);
            let ctx0 = PleContext::new(&cfg);
            let mut ctx1 = PleContext::new(&cfg);
            ctx1.advance(&seq[..5]);

            let bytes_one = seq.len() * cfg.ple_embed_dim as usize * 2;
            let mut want_single = vec![0u8; bytes_one];
            disk_table.lookup_bf16_bytes(&ctx0, &seq, &mut want_single).unwrap();

            // Multi-lane batched lookup matches concatenated single-lane lookups.
            let mut want_lane1 = vec![0u8; seq.len() * cfg.ple_embed_dim as usize * 2];
            disk_table.lookup_bf16_bytes(&ctx1, &seq, &mut want_lane1).unwrap();
            let mut got_batch = vec![0u8; bytes_one * 2];
            disk_table
                .lookup_batch_bf16_bytes(&[(&ctx0, &seq), (&ctx1, &seq)], &mut got_batch)
                .unwrap();
            assert_eq!(&got_batch[..bytes_one], want_single.as_slice());
            assert_eq!(&got_batch[bytes_one..], want_lane1.as_slice());
            assert_eq!(disk_table.stats().ram_rows, 0);
            assert!(disk_table.stats().disk_rows > 0);

            // Split into 4 small chunks: load only the first 2 chunks (partial RAM).
            let chunk_rows = disk_table.rows().div_ceil(4);
            let one_chunk_mapped =
                AnonMap::base_mapped_len(chunk_rows * disk_table.kept_width() as u64).unwrap();
            assert_eq!(
                ResidentTable::chunks_for_budget(
                    disk_table.rows(),
                    disk_table.kept_width(),
                    chunk_rows,
                    one_chunk_mapped * 2,
                ),
                2
            );
            assert_eq!(
                ResidentTable::chunks_for_budget(
                    disk_table.rows(),
                    disk_table.kept_width(),
                    chunk_rows,
                    one_chunk_mapped - 1,
                ),
                0
            );

            let part_table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let backing = ResidentBacking {
                layer_label: 1,
                dtype: part_table.dtype,
                head_dim: part_table.head_dim,
                split_parts: part_table.split_parts,
                shard_rows: part_table.shard_rows,
                shards: part_table.shards.clone(),
                files: Arc::clone(&part_table.files),
                kept: None,
            };
            let ram = Arc::new(ResidentTable::start_with_host(
                backing,
                Arc::clone(&part_table.activity),
                one_chunk_mapped * 2,
                Some(0),
                chunk_rows,
                false,
                HostMemory::of_host(64 << 30),
            ));
            assert!(ram.wait_until_loaded(Duration::from_secs(10)));
            assert_eq!(ram.loaded_chunks(), 2);
            assert_eq!(ram.total_chunks(), 4);
            let _ = part_table.chunked.set(InRam::Own(Arc::clone(&ram)));

            let mut got_part = vec![0u8; bytes_one];
            part_table.lookup_bf16_bytes(&ctx0, &seq, &mut got_part).unwrap();
            assert_eq!(got_part, want_single);
            let st_part = part_table.stats();
            assert!(st_part.ram_rows > 0 && st_part.disk_rows > 0, "{st_part:?}");

            // Full RAM load + checksum corruption detection and seamless fallback to disk.
            let full_table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let backing_full = ResidentBacking {
                layer_label: 1,
                dtype: full_table.dtype,
                head_dim: full_table.head_dim,
                split_parts: full_table.split_parts,
                shard_rows: full_table.shard_rows,
                shards: full_table.shards.clone(),
                files: Arc::clone(&full_table.files),
                kept: None,
            };
            let ram_full = Arc::new(ResidentTable::start_with_host(
                backing_full,
                Arc::clone(&full_table.activity),
                one_chunk_mapped * 4,
                Some(0),
                chunk_rows,
                false,
                HostMemory::of_host(64 << 30),
            ));
            assert!(ram_full.wait_until_loaded(Duration::from_secs(10)));
            assert_eq!(ram_full.loaded_chunks(), 4);
            let _ = full_table.chunked.set(InRam::Own(Arc::clone(&ram_full)));

            let mut got_full = vec![0u8; bytes_one];
            full_table.lookup_bf16_bytes(&ctx0, &seq, &mut got_full).unwrap();
            assert_eq!(got_full, want_single);
            assert_eq!(full_table.stats().disk_rows, 0);
            assert_eq!(full_table.stats().ram_rows, (seq.len() * 4) as u64);
            // FP8 codes are kept as they are: half of what the BF16 rows would take.
            let st = full_table.stats();
            assert_eq!((st.loaded_bytes, st.total_bytes), (st.total_bytes, full_table.rows() * 2 * dtype.size().min(2)));

            // Corrupt 1 bit in chunk 0, verify scrubber catches and drops only chunk 0,
            // and subsequent lookup still returns exact uncorrupted bytes from disk.
            assert!(ram_full.verify_chunk(0));
            assert!(ram_full.corrupt_byte_for_test(0, 0));
            assert!(!ram_full.verify_chunk(0));
            assert_eq!(ram_full.corrupt_chunks(), 1);
            assert_eq!(ram_full.loaded_chunks(), 3);
            let mut got_after_corrupt = vec![0u8; bytes_one];
            full_table
                .lookup_bf16_bytes(&ctx0, &seq, &mut got_after_corrupt)
                .unwrap();
            assert_eq!(got_after_corrupt, want_single);
            assert!(full_table.stats().disk_rows > 0);

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn two_entries_of_one_checkpoint_share_one_ram_copy_and_release_on_drop() {
        use std::time::Duration;
        let cfg = tiny_cfg();
        let dir = temp_dir("shared-copy");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let t1 = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        let t2 = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        let synthetic = HostMemory::of_host(64 << 30);
        t1.start_background_ram_with_host(1, "ram".parse().unwrap(), Some(0), Some(synthetic.clone()))
            .unwrap();
        t2.start_background_ram_with_host(1, "ram".parse().unwrap(), Some(0), Some(synthetic))
            .unwrap();
        let (Some(InRam::Own(r1)), Some(InRam::Own(r2))) = (t1.chunked.get(), t2.chunked.get()) else { panic!() };
        assert!(Arc::ptr_eq(r1, r2));
        assert!(r1.wait_until_loaded(Duration::from_secs(10)));
        let weak = Arc::downgrade(r1);
        drop(t1);
        assert!(weak.upgrade().is_some(), "second entry must keep shared copy alive");
        drop(t2);
        assert!(weak.upgrade().is_none(), "unloading last entry must release all host memory");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What the process of a card does in [`a_table_kept_once_serves_two_processes_and_outlives_a_dead_one`].
    #[test]
    #[ignore = "started by the test of the table that several processes read"]
    fn a_card_that_reads_the_one_table() {
        use std::time::Duration;
        let Some(dir) = std::env::var_os("GAUDIUM_TEST_TABLE_DIR").map(PathBuf::from) else { return };
        let cfg = tiny_cfg();
        let store = SafetensorsStore::open(&dir).unwrap();
        let [own, table] = [0, 1].map(|_| Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap());
        table.join_group(&host_table::told()).unwrap();
        let (ctx, seq) = (PleContext::new(&cfg), stream(48, 19));
        let mut want = vec![0u8; seq.len() * cfg.ple_embed_dim as usize * 2];
        own.lookup_bf16_bytes(&ctx, &seq, &mut want).unwrap();
        let read = || {
            let mut got = vec![0u8; want.len()];
            table.lookup_bf16_bytes(&ctx, &seq, &mut got).unwrap();
            assert_eq!(got, want);
        };
        // (before the table is there, in part and whole: always the same rows)
        println!("CARD reads");
        while table.stats().loaded_chunks < table.stats().total_chunks {
            read();
            std::thread::sleep(Duration::from_millis(1));
        }
        let before = table.stats();
        read();
        let now = table.stats().delta_since(before);
        assert_eq!((now.ram_rows, now.disk_rows), (seq.len() as u64 * 4, 0));
        assert_eq!(now.loaded_bytes, now.total_bytes);
        println!("CARD whole");
        // (until its server closes the pipe, or for good)
        std::io::Read::read(&mut std::io::stdin(), &mut [0]).unwrap();
        read();
        println!("CARD ends");
    }

    #[test]
    fn a_table_kept_once_serves_two_processes_and_outlives_a_dead_one() {
        use std::io::{BufRead, BufReader};
        use std::process::{Child, ChildStdout, Command, Stdio};
        let cfg = tiny_cfg();
        for dtype in dtypes() {
            let dir = temp_dir(&format!("one-table-{}", dtype.size()));
            let store = write_checkpoint(&dir, &cfg, true, dtype);
            let table = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
            let host = || HostMemory::of_host(64 << 30);
            assert!(table.kept_for_cards().is_none());
            let kept = table.keep_for_cards(1, "ram".parse().unwrap(), Some(0), host()).unwrap().unwrap();
            assert!(Arc::ptr_eq(&kept, &table.kept_for_cards().unwrap()));
            let place = kept.place().unwrap();
            let share = host_table::Share { places: vec![place.clone()], prompts: None };
            // Through a program that closes what it inherits, or through one that shuts it off from other processes.
            let closes = r#"for f in /proc/self/fd/*; do f=${f##*/}; [ "$f" -gt 2 ] && eval "exec $f>&-"; done; exec "$@""#;
            let card = |sandbox: bool| {
                let mut c = Command::new("bash");
                c.args(["-c", if sandbox { r#"exec "$@""# } else { closes }, "launch"]).arg(std::env::current_exe().unwrap());
                if sandbox {
                    crate::shared_mem::sandboxed(&mut c);
                }
                c.args(["--ignored", "--exact", "--nocapture", "engine::qwen4_ple::tests::a_card_that_reads_the_one_table"]);
                host_table::tell(&mut c, &share);
                let mut c = c.env("GAUDIUM_TEST_TABLE_DIR", &dir).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
                let out = BufReader::new(c.stdout.take().unwrap());
                (c, out)
            };
            let until = |out: &mut BufReader<ChildStdout>, what: &str| {
                let found = out.lines().map(Result::unwrap).any(|l| l.contains(what));
                assert!(found, "a card ended before {what:?}");
            };
            let mut cards: Vec<(Child, _)> = [false, true].map(card).into();
            cards.iter_mut().for_each(|(_, out)| until(out, "CARD reads"));
            assert_eq!(kept.loaded_chunks(), 0, "nothing loads before the cards have their weights");
            kept.begin();
            cards.iter_mut().for_each(|(_, out)| until(out, "CARD whole"));
            assert!(kept.loaded_chunks() > 1);
            // One dies at once. The table stays, for the other and for one that starts later.
            let (mut dead, _) = cards.remove(0);
            dead.kill().unwrap();
            dead.wait().unwrap();
            let (mut late, mut late_out) = card(false);
            until(&mut late_out, "CARD whole");
            for i in 0..kept.total_chunks() as usize {
                assert!(kept.verify_chunk(i));
            }
            // The server lets go first: who reads keeps reading, and nobody new finds it.
            drop(kept);
            assert!(table.kept_for_cards().is_none() && table.join_group(&[place]).is_err());
            let (mut other, mut other_out) = cards.remove(0);
            for (card, out) in [(&mut late, &mut late_out), (&mut other, &mut other_out)] {
                drop(card.stdin.take());
                until(out, "CARD ends");
                assert!(card.wait().unwrap().success());
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Another file, format or size of table is not read, and a damaged part comes from the file.
    #[test]
    fn a_card_reads_only_its_own_table_and_never_a_damaged_part() {
        use std::time::Duration;
        let cfg = tiny_cfg();
        let dir = temp_dir("group-own");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let [server, card, other] = [0, 1, 2].map(|_| Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap());
        let kept = server.keep_for_cards(1, "auto".parse().unwrap(), Some(0), HostMemory::of_host(64 << 30)).unwrap().unwrap();
        let places = [kept.place().unwrap()];
        card.join_group(&places).unwrap();
        kept.begin();
        assert!(kept.wait_until_loaded(Duration::from_secs(10)));
        let (ctx, seq) = (PleContext::new(&cfg), stream(48, 19));
        let look = |t: &Qwen4Ple| {
            let mut out = vec![0u8; seq.len() * cfg.ple_embed_dim as usize * 2];
            t.lookup_bf16_bytes(&ctx, &seq, &mut out).unwrap();
            out
        };
        let want = look(&other);
        assert_eq!(look(&card), want);
        assert_eq!(card.stats().disk_rows, 0);
        for i in 0..kept.total_chunks() as usize {
            assert!(kept.corrupt_byte_for_test(i, 1) && !kept.verify_chunk(i));
        }
        assert_eq!(look(&card), want);
        assert!(card.stats().disk_rows > 0 && card.stats().corrupt_chunks == kept.total_chunks());
        // The same rows written again are another file.
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::Bf16);
        let changed = Qwen4Ple::open(&dir, &store, PREFIX, &cfg, 0).unwrap();
        assert!(changed.join_group(&places).unwrap_err().contains("checkpoint"));
        // No room: the rows stay in the files, or a load that asked for memory is refused.
        assert!(changed.keep_for_cards(1, "auto".parse().unwrap(), Some(0), HostMemory::of_host(16 << 30)).unwrap().is_none());
        assert!(changed.keep_for_cards(1, "ram".parse().unwrap(), Some(0), HostMemory::of_host(16 << 30)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_ram_budget_respects_16gib_headroom_cgroup_and_explicit_cache_ram() {
        use crate::hostmem::{Group, HostMemory};
        let g = 1u64 << 30;
        // 85 GiB container limit, 2 GiB in use -> 83 GiB available; 16 GiB headroom -> 67 GiB for PLE.
        let host = HostMemory {
            host_available: 86 * g,
            groups: vec![Group {
                limit: Some(85 * g),
                high: None,
                in_use: Some(2 * g),
            }],
            unread: None,
        };
        assert_eq!(ple_storage::direct_ram_available(&host, Some(0)), 67 * g);
        assert_eq!(ple_storage::direct_ram_available(&host, Some(20 * g)), 47 * g);
        assert_eq!(ple_storage::direct_ram_available(&host, Some(40 * g)), 27 * g);
        // Tight host (16 GiB available -> 0 for PLE, never underflows).
        let tight = HostMemory::of_host(16 * g);
        assert_eq!(ple_storage::direct_ram_available(&tight, Some(0)), 0);
        // Unknown cgroup/host limits -> 0 (safe fallback to file reads).
        let unknown = HostMemory {
            host_available: 100 * g,
            groups: vec![],
            unread: Some("unreadable".into()),
        };
        assert_eq!(ple_storage::direct_ram_available(&unknown, Some(0)), 0);
    }
}

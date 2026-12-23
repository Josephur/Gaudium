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
use crate::core::qwen4::{resolve_q4_ple_shard, validate_q4_ple, validate_q4_ple_layer_id};
use crate::hostmem::{Admitted, AnonMap};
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
enum RowDtype {
    Bf16,
    F32,
}

impl RowDtype {
    fn size(self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

/// One shard tensor: which open file, where its rows start.
#[derive(Debug, Clone, Copy)]
struct ShardRef {
    file: usize,
    offset: u64,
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
    files: Vec<File>,
    /// Its reads run while rows are looked up in the files.
    awake: FileAwake,
    resident: Option<AnonMap>,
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
            files,
            awake: FileAwake::new(paths),
            resident: None,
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

    pub(super) fn row_width(&self) -> usize {
        self.head_dim * 2
    }

    /// The on-disk span is twice as wide for an F32 checkpoint as for the BF16 cache.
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
        let chunk_rows = buf.len() / raw_width;
        if chunk_rows == 0 {
            return Err("PLE staging cannot hold one checkpoint row".into());
        }
        let mut offset = 0u64;
        for s in &self.shards {
            let mut row = 0u64;
            while row < self.shard_rows {
                let count = (self.shard_rows - row).min(chunk_rows as u64) as usize;
                let raw = &mut buf[..count * raw_width];
                self.files[s.file]
                    .read_exact_at(raw, s.offset + row * raw_width as u64)
                    .map_err(|e| format!("stream PLE shard: {e}"))?;
                if self.dtype == RowDtype::F32 {
                    for i in 0..count * self.head_dim {
                        let val: [u8; 4] = raw[4 * i..4 * i + 4].try_into().unwrap();
                        f32_row_to_bf16(&val, &mut raw[2 * i..2 * i + 2]);
                    }
                }
                let bytes = count * self.row_width();
                send(&raw[..bytes], offset)?;
                offset += bytes as u64;
                row += count as u64;
            }
        }
        Ok(())
    }

    pub(super) fn close_backing(&mut self) {
        self.files.clear();
        self.awake = FileAwake::default();
    }

    pub(super) fn resident_bytes(&self) -> Option<u64> {
        AnonMap::base_mapped_len(self.rows().checked_mul(self.row_width() as u64)?)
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
        self.lookup_with_worker_limit(ctx, tokens, out, 64)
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
        let head_bytes = self.head_dim * 2;
        let row_bytes = self.head_dim * self.dtype.size() as usize;
        if let Some(table) = &self.resident {
            for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(head_bytes)) {
                // TODO(rusty-bends-overhaul): validated equal-sized shards concatenate in global row order.
                resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let at = row as usize * head_bytes;
                dst.copy_from_slice(&table.as_slice()[at..at + head_bytes]);
            }
            return Ok(());
        }
        self.awake.touch();
        if tokens.len() <= 8 || rows.len() <= 32 {
            // Keep short verify blocks on the decode thread. Issue readahead first so the kernel
            // queues their page reads concurrently, then read each row.
            let mut locs = Vec::with_capacity(rows.len());
            for &row in &rows {
                let (shard, in_shard) =
                    resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let s = self.shards[shard as usize];
                let at = s.offset + in_shard * row_bytes as u64;
                advise(&self.files[s.file], at, row_bytes as u64, FileAdvice::WillNeed);
                locs.push((row, shard, s.file, at));
            }
            let mut f32_buf = if self.dtype == RowDtype::F32 {
                vec![0u8; row_bytes]
            } else {
                Vec::new()
            };
            for (k, &(row, shard, file, at)) in locs.iter().enumerate() {
                let dst = &mut out[k * head_bytes..(k + 1) * head_bytes];
                self.read_row_bf16(row, shard, file, at, dst, &mut f32_buf)?;
            }
            return Ok(());
        }

        // Prefill tile: deduplicate identical rows, sort by `(file, offset)` for NVMe/page-cache
        // locality, and read unique rows in parallel across worker threads.
        let mut order: Vec<(u64, usize)> = rows.iter().copied().enumerate().map(|(k, r)| (r, k)).collect();
        order.sort_unstable_by_key(|&(r, _)| r);
        let mut uniq: Vec<(u64, u64, usize, u64)> = Vec::with_capacity(order.len());
        let mut dst_of: Vec<(usize, usize)> = Vec::with_capacity(order.len());
        let mut prev_row = u64::MAX;
        for &(row, k) in &order {
            if row != prev_row || uniq.is_empty() {
                let (shard, in_shard) =
                    resolve_q4_ple_shard(row, self.split_parts, self.shard_rows)?;
                let s = self.shards[shard as usize];
                let at = s.offset + in_shard * row_bytes as u64;
                uniq.push((row, shard, s.file, at));
                prev_row = row;
            }
            dst_of.push((uniq.len() - 1, k));
        }
        // Re-order unique reads by `(file, at)` while remembering each unique entry's slot.
        let mut read_order: Vec<usize> = (0..uniq.len()).collect();
        read_order.sort_unstable_by_key(|&i| (uniq[i].2, uniq[i].3));
        let mut uniq_buf = vec![0u8; uniq.len() * head_bytes];
        let n_threads = worker_limit.clamp(1, 64).min(uniq.len().div_ceil(16).max(1));
        let chunk_items = uniq.len().div_ceil(n_threads);
        // Materialize in read_order so each thread writes a disjoint contiguous slice of `ordered_buf`.
        let mut ordered_buf = vec![0u8; uniq.len() * head_bytes];
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            let mut rest_buf = ordered_buf.as_mut_slice();
            let mut rest_idx = read_order.as_slice();
            while !rest_idx.is_empty() {
                let take = chunk_items.min(rest_idx.len());
                let (idx_chunk, idx_next) = rest_idx.split_at(take);
                let (buf_chunk, buf_next) = rest_buf.split_at_mut(take * head_bytes);
                rest_idx = idx_next;
                rest_buf = buf_next;
                let uniq_ref = &uniq;
                let err_ref = &first_err;
                s.spawn(move || {
                    for &ui in idx_chunk {
                        let (_, _, file, at) = uniq_ref[ui];
                        advise(&self.files[file], at, row_bytes as u64, FileAdvice::WillNeed);
                    }
                    let mut f32_buf = if self.dtype == RowDtype::F32 {
                        vec![0u8; row_bytes]
                    } else {
                        Vec::new()
                    };
                    for (j, &ui) in idx_chunk.iter().enumerate() {
                        let (row, shard, file, at) = uniq_ref[ui];
                        let dst = &mut buf_chunk[j * head_bytes..(j + 1) * head_bytes];
                        if let Err(e) = self.read_row_bf16(row, shard, file, at, dst, &mut f32_buf) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        for (j, &ui) in read_order.iter().enumerate() {
            uniq_buf[ui * head_bytes..(ui + 1) * head_bytes]
                .copy_from_slice(&ordered_buf[j * head_bytes..(j + 1) * head_bytes]);
        }
        for &(ui, k) in &dst_of {
            out[k * head_bytes..(k + 1) * head_bytes]
                .copy_from_slice(&uniq_buf[ui * head_bytes..(ui + 1) * head_bytes]);
        }
        Ok(())
    }

    fn read_row_bf16(
        &self,
        row: u64,
        shard: u64,
        file: usize,
        at: u64,
        dst: &mut [u8],
        f32_buf: &mut [u8],
    ) -> Result<(), String> {
        match self.dtype {
            RowDtype::Bf16 => self.files[file]
                .read_exact_at(dst, at)
                .map_err(|e| format!("PLE row {row} (shard {shard}): {e}")),
            RowDtype::F32 => {
                self.files[file]
                    .read_exact_at(f32_buf, at)
                    .map_err(|e| format!("PLE row {row} (shard {shard}): {e}"))?;
                f32_row_to_bf16(f32_buf, dst);
                Ok(())
            }
        }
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

fn f32_row_to_bf16(src: &[u8], dst: &mut [u8]) {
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
                    }
                }
            }
            files[(k % 2) as usize].push((
                format!("{PREFIX}.ngram_embedding.shard_{k}.weight"),
                match dtype { RowDtype::Bf16 => "BF16", RowDtype::F32 => "F32" },
                vec![rows, head_dim],
                bytes,
            ));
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

    #[test]
    fn cached_spans_stay_in_the_shard_and_need_an_open_file() {
        let mut cfg = tiny_cfg();
        cfg.ple_embed_dim = cfg.ngram_heads() * 128;
        for dtype in [RowDtype::F32, RowDtype::Bf16] {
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
        for dtype in [RowDtype::Bf16, RowDtype::F32] {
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
        for dtype in [RowDtype::Bf16, RowDtype::F32] {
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
    fn resident_f32_shards_preserve_positioned_read_rounding() {
        let cfg = tiny_cfg();
        let dir = temp_dir("resident-f32");
        let store = write_checkpoint(&dir, &cfg, true, RowDtype::F32);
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

    #[test]
    fn f32_tables_round_to_bf16() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-2.5), 0xC020);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80); // tie to even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert!(f32_to_bf16(f32::NAN) & 0x7F80 == 0x7F80);
    }
}

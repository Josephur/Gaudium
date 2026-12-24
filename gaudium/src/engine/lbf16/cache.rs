//! Atomic on-disk `*.lbf16` cache for tiled `LBF16-4E` v7 weights.
//!
//! Mirrors Gaudium's `<model_dir>-gaudium-pc` pre-pack convention with zero external
//! dependencies, keying every file by checkpoint fingerprint, tensor name, full matrix
//! shape, tile geometry, and storage layout, protected by a full-file SHA-256 digest.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::safetensors::{advise_dontneed, advise_sequential, MappedShard};
use crate::synapse::recipe_cache::Sha256;

use super::codec::{
    validate_lbf16_slices, EscDataLeBytes, Lbf16Encoded, Lbf16Tile, Lbf16Tiled, TileLayout,
};
use super::{
    LBF16_ABI_VERSION, LBF16_CACHE_LINE, LBF16_LUT_BYTES, LBF16_MAX_ROWS, LBF16_WORKERS,
    ROWS_PER_GRID, ROW_ELEMS,
};

/// 4-byte file magic (`GLBF` = Gaudium Lossless BF16).
pub const CACHE_MAGIC: [u8; 4] = *b"GLBF";

/// Container header layout version inside `*.lbf16` files.
pub const CACHE_CONTAINER_VERSION: u32 = 1;

/// On-disk file extension for cached LBF16 matrices.
pub const CACHE_EXT: &str = "lbf16";

/// Fixed header byte size before the variable-length UTF-8 tensor name.
const FIXED_HEADER_BYTES: usize = 80;

/// Trailing SHA-256 integrity digest byte length.
const DIGEST_BYTES: usize = 32;

/// Maximum safetensors JSON header bytes hashed per shard when fingerprinting a checkpoint.
const MAX_SAFETENSORS_HEADER_HASH: u64 = 64 << 20;

/// Sample window size (64 KiB) read at head/mid/tail of each safetensors shard payload
/// so same-length fine-tunes invalidate cached weights cleanly without scanning tens of GiB.
const SHARD_SAMPLE_BYTES: usize = 64 << 10;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cache lookup and validation key stored in every `*.lbf16` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    /// SHA-256 fingerprint of the source checkpoint (`config.json` + shard metadata).
    pub checkpoint_fingerprint: [u8; 32],
    /// Canonical checkpoint tensor name (e.g. `model.layers.0.mlp.gate_proj.weight`).
    pub tensor_name: String,
    /// Full stored matrix rows (`N` for `Nk`, `K` for `Kn`).
    pub rows: u32,
    /// Full stored matrix columns (`K` for `Nk`, `N` for `Kn`).
    pub cols: u32,
    /// Nominal tile extent along the tiled axis (`N`).
    pub tile_extent: u32,
    /// Stored tile orientation (`Nk` or `Kn`).
    pub layout: TileLayout,
}

impl CacheKey {
    /// Build a content-keyed [`CacheKey`] mixing `checkpoint_fingerprint`, codec/precision
    /// metadata (`"lbf16"`, `LBF16_ABI_VERSION`, shape, tile extent, layout), and the shared
    /// `dspine::hash_chunk_heads` (`FP8_KEY_GRID`) samples over every source tensor in `sources`
    /// (for example both `k_proj` and `v_proj` for combined `kv_proj_vlanes`).
    pub fn for_sources(
        checkpoint_fingerprint: &[u8; 32],
        tensor_name: impl Into<String>,
        rows: u32,
        cols: u32,
        tile_extent: u32,
        layout: TileLayout,
        sources: &[(&str, &[u8])],
    ) -> Self {
        let tensor_name = tensor_name.into();
        let fp = entry_fingerprint(
            checkpoint_fingerprint,
            &tensor_name,
            rows,
            cols,
            tile_extent,
            layout,
            sources,
        );
        Self {
            checkpoint_fingerprint: fp,
            tensor_name,
            rows,
            cols,
            tile_extent,
            layout,
        }
    }
}

/// Content-keyed per-entry SHA-256 digest combining `checkpoint_fingerprint`, codec version,
/// precision, tensor geometry, and `dspine::hash_chunk_heads` (`FP8_KEY_GRID`) samples over
/// every source tensor slice.
///
/// Changed bytes between the samples with an unchanged file time are not noticed, the same as
/// for the FP8 weight caches.
pub fn entry_fingerprint(
    checkpoint_fingerprint: &[u8; 32],
    tensor_name: &str,
    rows: u32,
    cols: u32,
    tile_extent: u32,
    layout: TileLayout,
    sources: &[(&str, &[u8])],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"gaudium-lbf16-entry-v2");
    h.update_str("lbf16");
    h.update_u64(u64::from(LBF16_ABI_VERSION));
    h.update(checkpoint_fingerprint);
    h.update_str(tensor_name);
    h.update_u64(u64::from(rows));
    h.update_u64(u64::from(cols));
    h.update_u64(u64::from(tile_extent));
    h.update_u64(u64::from(layout.to_tag()));
    h.update_u64(sources.len() as u64);
    for &(src_name, bytes) in sources {
        h.update_str(src_name);
        h.update_u64(bytes.len() as u64);
        crate::engine::qwen3::spec::dspine::hash_chunk_heads(
            &mut h,
            bytes,
            crate::engine::qwen3::spec::dspine::FP8_KEY_GRID.0,
            crate::engine::qwen3::spec::dspine::FP8_KEY_GRID.1,
            None,
        );
    }
    h.finalize()
}

/// Failure modes when reading, validating, or persisting an `*.lbf16` cache entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    Io(String),
    Corrupt(String),
    VersionMismatch { found: u32, expected: u32 },
    KeyMismatch(String),
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "LBF16 cache I/O error: {msg}"),
            Self::Corrupt(msg) => write!(f, "LBF16 cache corrupt: {msg}"),
            Self::VersionMismatch { found, expected } => {
                write!(
                    f,
                    "LBF16 cache ABI version mismatch: found {found}, expected {expected}"
                )
            }
            Self::KeyMismatch(msg) => write!(f, "LBF16 cache key mismatch: {msg}"),
        }
    }
}

impl std::error::Error for CacheError {}

/// Default LBF16 pre-pack directory: `<model_dir>-gaudium-pc/lbf16`, matching `fp8_pack`.
pub fn default_cache_dir(model_dir: &Path) -> PathBuf {
    crate::engine::fp8_pack::default_fp8_dir(model_dir).join("lbf16")
}

/// Collision-free deterministic file path for `key` inside `cache_dir`.
///
/// Appends a 16-hex-char SHA-256 digest of the canonical key (ABI version, container version,
/// checkpoint fingerprint, raw tensor name, dimensions, tile extent, and layout) so distinct
/// tensor names that sanitize similarly or different tile/checkpoint configurations never collide.
pub fn cache_file_path(cache_dir: &Path, key: &CacheKey) -> PathBuf {
    let mut safe: String = key
        .tensor_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(96)
        .collect();
    if safe.is_empty() {
        safe.push_str("tensor");
    }
    let mut h = Sha256::new();
    h.update(b"gaudium-lbf16-cache-path-v1");
    h.update_u64(u64::from(LBF16_ABI_VERSION));
    h.update_u64(u64::from(CACHE_CONTAINER_VERSION));
    h.update(&key.checkpoint_fingerprint);
    h.update_str(&key.tensor_name);
    h.update_u64(u64::from(key.rows));
    h.update_u64(u64::from(key.cols));
    h.update_u64(u64::from(key.tile_extent));
    h.update_u64(u64::from(key.layout.to_tag()));
    let digest = h.finalize();
    let hex: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
    cache_dir.join(format!("{safe}_{}_{hex}.{CACHE_EXT}", key.layout.suffix()))
}

fn hash_mtime_ns(h: &mut Sha256, meta: &fs::Metadata, path: &Path) -> Result<(), CacheError> {
    let mtime = meta
        .modified()
        .map_err(|e| CacheError::Io(format!("mtime {}: {e}", path.display())))?;
    match mtime.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => {
            h.update_u64(1);
            h.update_u64(d.as_secs());
            h.update_u64(u64::from(d.subsec_nanos()));
        }
        Err(err) => {
            let d = err.duration();
            h.update_u64(0);
            h.update_u64(d.as_secs());
            h.update_u64(u64::from(d.subsec_nanos()));
        }
    }
    Ok(())
}

fn hash_file_contents(h: &mut Sha256, path: &Path, max_bytes: u64) -> Result<(), CacheError> {
    let mut f =
        File::open(path).map_err(|e| CacheError::Io(format!("open {}: {e}", path.display())))?;
    let meta = f
        .metadata()
        .map_err(|e| CacheError::Io(format!("stat {}: {e}", path.display())))?;
    let len = meta.len();
    if len > max_bytes {
        return Err(CacheError::Corrupt(format!(
            "{} exceeds fingerprint size cap ({len} B > {max_bytes} B)",
            path.display()
        )));
    }
    let mut data = Vec::with_capacity(len as usize);
    f.read_to_end(&mut data)
        .map_err(|e| CacheError::Io(format!("read {}: {e}", path.display())))?;
    hash_mtime_ns(h, &meta, path)?;
    h.update_u64(data.len() as u64);
    h.update(&data);
    Ok(())
}

fn hash_safetensors_shard(
    h: &mut Sha256,
    f: &mut File,
    path: &Path,
    len: u64,
) -> Result<(), CacheError> {
    let mut buf = vec![0u8; SHARD_SAMPLE_BYTES];

    // If the file looks like a safetensors shard (8-byte LE header len + JSON header), hash
    // the full JSON header first (captures tensor names, dtypes, shapes, and byte offsets).
    let mut payload_start = 0u64;
    if len >= 8 {
        let mut hdr_len_bytes = [0u8; 8];
        f.read_exact(&mut hdr_len_bytes)
            .map_err(|e| CacheError::Io(format!("read header len {}: {e}", path.display())))?;
        h.update(&hdr_len_bytes);
        let hdr_len = u64::from_le_bytes(hdr_len_bytes);
        if hdr_len > 0
            && hdr_len <= MAX_SAFETENSORS_HEADER_HASH
            && 8u64.saturating_add(hdr_len) <= len
        {
            let mut rem = hdr_len;
            while rem > 0 {
                let take = (rem as usize).min(buf.len());
                f.read_exact(&mut buf[..take])
                    .map_err(|e| CacheError::Io(format!("read header {}: {e}", path.display())))?;
                h.update(&buf[..take]);
                rem -= take as u64;
            }
            payload_start = 8 + hdr_len;
        }
    }

    // Hash payload content windows (head, middle, tail up to 64 KiB each; full payload if small)
    // so replacing weights with a same-size fine-tune invalidates stale cache files.
    let payload_len = len.saturating_sub(payload_start);
    if payload_len == 0 {
        return Ok(());
    }
    if payload_len <= (SHARD_SAMPLE_BYTES as u64) * 3 {
        f.seek(SeekFrom::Start(payload_start))
            .map_err(|e| CacheError::Io(format!("seek {}: {e}", path.display())))?;
        let mut rem = payload_len;
        while rem > 0 {
            let take = (rem as usize).min(buf.len());
            f.read_exact(&mut buf[..take])
                .map_err(|e| CacheError::Io(format!("read payload {}: {e}", path.display())))?;
            h.update(&buf[..take]);
            rem -= take as u64;
        }
    } else {
        let offsets = [
            payload_start,
            payload_start + (payload_len - SHARD_SAMPLE_BYTES as u64) / 2,
            len - SHARD_SAMPLE_BYTES as u64,
        ];
        for off in offsets {
            f.seek(SeekFrom::Start(off))
                .map_err(|e| CacheError::Io(format!("seek {}: {e}", path.display())))?;
            f.read_exact(&mut buf)
                .map_err(|e| CacheError::Io(format!("read sample {}: {e}", path.display())))?;
            h.update_u64(off);
            h.update(&buf);
        }
    }
    Ok(())
}

/// Compute a deterministic content-aware SHA-256 checkpoint fingerprint from `config.json`,
/// `model.safetensors.index.json` (when present), and sorted `*.safetensors` shard headers,
/// lengths, nanosecond modification times (links followed via open file descriptors), and
/// head/mid/tail payload samples.
///
/// Changed bytes between the samples with an unchanged file time are not noticed, the same as
/// for the FP8 weight caches.
pub fn checkpoint_fingerprint(model_dir: &Path) -> Result<[u8; 32], CacheError> {
    let mut h = Sha256::new();
    h.update(b"gaudium-lbf16-checkpoint-v4");

    hash_file_contents(
        &mut h,
        &model_dir.join("config.json"),
        MAX_SAFETENSORS_HEADER_HASH,
    )?;

    let index_path = model_dir.join("model.safetensors.index.json");
    let mut index_shards: Option<Vec<(String, PathBuf)>> = None;
    match File::open(&index_path) {
        Ok(mut f) => {
            let meta = f
                .metadata()
                .map_err(|e| CacheError::Io(format!("stat {}: {e}", index_path.display())))?;
            let len = meta.len();
            if len > MAX_SAFETENSORS_HEADER_HASH {
                return Err(CacheError::Corrupt(format!(
                    "{} exceeds fingerprint size cap ({len} B > {MAX_SAFETENSORS_HEADER_HASH} B)",
                    index_path.display()
                )));
            }
            let mut data = Vec::with_capacity(len as usize);
            f.read_to_end(&mut data)
                .map_err(|e| CacheError::Io(format!("read {}: {e}", index_path.display())))?;
            h.update_u64(1);
            hash_mtime_ns(&mut h, &meta, &index_path)?;
            h.update_u64(data.len() as u64);
            h.update(&data);
            // Match SafetensorsStore::open: when an index is present, enumerate every unique
            // weight_map target path (including subdirectories such as `shards/part.safetensors`).
            let parsed = crate::json::parse_json_bytes(&data).map_err(|e| {
                CacheError::Corrupt(format!("parse {}: {e}", index_path.display()))
            })?;
            let wm = parsed
                .get("weight_map")
                .and_then(crate::json::JsonValue::as_object)
                .ok_or_else(|| {
                    CacheError::Corrupt(format!(
                        "{} has no weight_map object",
                        index_path.display()
                    ))
                })?;
            let mut seen = std::collections::BTreeSet::new();
            for (_, v) in wm {
                let s = v.as_str().ok_or_else(|| {
                    CacheError::Corrupt(format!(
                        "{} weight_map entry is not a string",
                        index_path.display()
                    ))
                })?;
                seen.insert(s.to_owned());
            }
            index_shards = Some(
                seen.into_iter()
                    .map(|rel| {
                        let p = model_dir.join(&rel);
                        (rel, p)
                    })
                    .collect(),
            );
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            h.update_u64(0);
        }
        Err(e) => {
            return Err(CacheError::Io(format!(
                "open {}: {e}",
                index_path.display()
            )));
        }
    }

    let mut shards: Vec<(String, PathBuf)> = if let Some(list) = index_shards {
        list
    } else {
        let mut found = Vec::new();
        let entries = fs::read_dir(model_dir)
            .map_err(|e| CacheError::Io(format!("read_dir {}: {e}", model_dir.display())))?;
        for entry in entries {
            let entry = entry.map_err(|e| CacheError::Io(e.to_string()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                found.push((name, entry.path()));
            }
        }
        found
    };
    shards.sort_by(|a, b| a.0.cmp(&b.0));
    h.update_u64(shards.len() as u64);
    for (name, path) in shards {
        let mut f = File::open(&path)
            .map_err(|e| CacheError::Io(format!("open {}: {e}", path.display())))?;
        let meta = f
            .metadata()
            .map_err(|e| CacheError::Io(format!("stat {}: {e}", path.display())))?;
        let len = meta.len();
        h.update_str(&name);
        h.update_u64(len);
        hash_mtime_ns(&mut h, &meta, &path)?;
        hash_safetensors_shard(&mut h, &mut f, &path, len)?;
    }
    Ok(h.finalize())
}

/// Compute the canonical tile count and strict upper bound on serialized `*.lbf16` file size
/// for `expected`, so [`load_tiled`] rejects oversized or crafted files before reading them.
fn expected_tile_bounds(expected: &CacheKey) -> Result<(usize, u64), CacheError> {
    if expected.rows == 0 || expected.cols == 0 || expected.tile_extent == 0 {
        return Err(CacheError::KeyMismatch(
            "expected CacheKey has zero dimension or tile_extent".into(),
        ));
    }
    let axis_len = match expected.layout {
        TileLayout::Nk => u64::from(expected.rows),
        TileLayout::Kn => u64::from(expected.cols),
    };
    let tile_count_u64 = axis_len.div_ceil(u64::from(expected.tile_extent));
    let tile_count = usize::try_from(tile_count_u64)
        .map_err(|_| CacheError::Corrupt("expected tile count overflow".into()))?;
    let total_elems = u64::from(expected.rows)
        .checked_mul(u64::from(expected.cols))
        .ok_or_else(|| CacheError::Corrupt("expected matrix element overflow".into()))?;
    // TODO(rusty-bends-overhaul): the file bound covers headers, LUTs, all prefixes and sentinels.
    // The planes plus one escape per pair require at most 5.5 bytes per element.
    let per_tile_overhead = tile_count_u64
        .checked_mul(40 + LBF16_LUT_BYTES as u64 + 4 * (LBF16_WORKERS as u64 + 1) + 8)
        .ok_or_else(|| CacheError::Corrupt("expected tile overhead overflow".into()))?;
    let max_payload = total_elems
        .checked_mul(6)
        .ok_or_else(|| CacheError::Corrupt("expected payload size overflow".into()))?;
    let max_file_bytes = (FIXED_HEADER_BYTES as u64)
        .checked_add(expected.tensor_name.len() as u64)
        .and_then(|v| v.checked_add(per_tile_overhead))
        .and_then(|v| v.checked_add(max_payload))
        .and_then(|v| v.checked_add(DIGEST_BYTES as u64))
        .ok_or_else(|| CacheError::Corrupt("expected file bound overflow".into()))?;
    Ok((tile_count, max_file_bytes))
}

struct HashWriter<W: Write> {
    writer: BufWriter<W>,
    sha: Sha256,
}

impl<W: Write> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            writer: BufWriter::with_capacity(64 << 10, inner),
            sha: Sha256::new(),
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.sha.update(bytes);
        self.writer.write_all(bytes)
    }

    fn finish(mut self) -> io::Result<()> {
        let digest = self.sha.finalize();
        self.writer.write_all(&digest)?;
        self.writer.flush()
    }
}

/// Read-only memory-mapped `*.lbf16` file wrapper that advises `MADV_DONTNEED` on drop so
/// Linux reclaims file page-cache pages promptly inside memory-constrained cgroups.
pub struct EvictingShard(MappedShard);

impl EvictingShard {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl Drop for EvictingShard {
    fn drop(&mut self) {
        advise_dontneed(self.0.as_bytes());
    }
}

/// Zero-copy descriptor of one validated tile inside a memory-mapped `*.lbf16` cache file.
#[derive(Debug, Clone)]
pub struct MappedLbf16Tile {
    pub tile_offset: u32,
    pub tile_rows: u32,
    pub tile_cols: u32,
    pub rows: u32,
    pub n_esc: u32,
    pub n_esc_raw: u64,
    pub esc_meta: [u32; LBF16_WORKERS + 1],
    pub lut_range: Range<usize>,
    pub e4_range: Range<usize>,
    pub low_range: Range<usize>,
    pub esc_data_range: Range<usize>,
}

impl MappedLbf16Tile {
    pub const fn grid1(&self) -> u32 {
        self.rows / ROWS_PER_GRID as u32
    }

    pub const fn esc_slots(&self) -> u32 {
        if self.n_esc == 0 {
            1
        } else {
            self.n_esc
        }
    }

    pub const fn weight_count(&self) -> u64 {
        self.rows as u64 * ROW_ELEMS as u64
    }

    pub fn aligned_hbm_bytes(&self) -> u64 {
        let a = |n: u64| {
            n.checked_next_multiple_of(LBF16_CACHE_LINE)
                .unwrap_or(u64::MAX)
        };
        a(self.e4_range.len() as u64)
            .saturating_add(a(self.low_range.len() as u64))
            .saturating_add(a(self.lut_range.len() as u64))
            .saturating_add(a(self.esc_data_range.len() as u64))
    }
}

/// Zero-copy validated `*.lbf16` cache mapping backed by read-only `mmap` (zero heap copies
/// of `e4`, `low`, `lut`, or `esc_data`).
pub struct MappedLbf16Tiled {
    pub shard: Arc<EvictingShard>,
    pub rows: u32,
    pub cols: u32,
    pub tile_extent: u32,
    pub layout: TileLayout,
    pub tiles: Vec<MappedLbf16Tile>,
}

impl MappedLbf16Tiled {
    pub fn file_bytes(&self) -> u64 {
        self.shard.as_bytes().len() as u64
    }

    pub fn total_aligned_hbm_bytes(&self) -> u64 {
        self.tiles.iter().map(MappedLbf16Tile::aligned_hbm_bytes).sum()
    }

    /// Materialize an owned [`Lbf16Tiled`] (for callers and tests that require owned buffers).
    pub fn to_owned_tiled(&self) -> Lbf16Tiled {
        let raw = self.shard.as_bytes();
        let tiles = self
            .tiles
            .iter()
            .map(|t| {
                let mut lut = [0u8; LBF16_LUT_BYTES];
                lut.copy_from_slice(&raw[t.lut_range.clone()]);
                let e4 = raw[t.e4_range.clone()].to_vec();
                let low = raw[t.low_range.clone()].to_vec();
                let esc_bytes = &raw[t.esc_data_range.clone()];
                let mut esc_data = Vec::with_capacity(esc_bytes.len() / 4);
                for c in esc_bytes.chunks_exact(4) {
                    esc_data.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Lbf16Tile {
                    tile_offset: t.tile_offset,
                    tile_rows: t.tile_rows,
                    tile_cols: t.tile_cols,
                    encoded: Lbf16Encoded {
                        rows: t.rows,
                        e4,
                        low,
                        lut,
                        esc_meta: t.esc_meta,
                        esc_data,
                        n_esc: t.n_esc,
                        n_esc_raw: t.n_esc_raw,
                    },
                }
            })
            .collect();
        Lbf16Tiled {
            rows: self.rows,
            cols: self.cols,
            tile_extent: self.tile_extent,
            layout: self.layout,
            tiles,
        }
    }
}

/// Cap on concurrent + retained host bytes reserved for LBF16 preparation (half of real
/// cgroup-available memory, capped at 1.5 GiB so large hosts stay bounded too).
// TODO(rusty-bends-overhaul): usable_host_budget(avail) <= avail / 2 and <= 1536 MiB.
pub fn usable_host_budget(available_bytes: u64) -> u64 {
    const MAX_BUDGET: u64 = 1536 << 20;
    (available_bytes / 2).min(MAX_BUDGET)
}

struct BudgetState {
    used_bytes: u64,
    active_units: usize,
    peak_used_bytes: u64,
    cancelled: bool,
}

/// Byte-accounted semaphore bounding both concurrently running LBF16 jobs and finished
/// retained results against real cgroup-available host memory ([`crate::hostmem::HostMem`]).
///
/// Guarantees at least one unit always runs (`active_units == 0`) even when a single matrix
/// exceeds `budget_bytes`.
// TODO(rusty-bends-overhaul): whenever active_units > 1, used_bytes <= budget_bytes; every
// acquired permit releases its exact current byte charge on Drop.
pub struct Lbf16HostBudget {
    budget_bytes: u64,
    state: Mutex<BudgetState>,
    cv: Condvar,
}

pub struct BudgetPermit<'a> {
    owner: &'a Lbf16HostBudget,
    bytes: u64,
}

impl Lbf16HostBudget {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            state: Mutex::new(BudgetState {
                used_bytes: 0,
                active_units: 0,
                peak_used_bytes: 0,
                cancelled: false,
            }),
            cv: Condvar::new(),
        }
    }

    /// Construct a budget admitting `min_job_bytes` against `available_bytes` (refusing cleanly
    /// if even one job exceeds real cgroup-available memory, while allowing >= 1 job whenever
    /// `min_job_bytes <= available_bytes`).
    // TODO(rusty-bends-overhaul): try_new returns Err whenever min_job_bytes > available_bytes,
    // so a single job never exceeds the cgroup's available host memory.
    pub fn try_new(what: &str, available_bytes: u64, min_job_bytes: u64) -> Result<Self, String> {
        if !crate::verified::hm_admit(min_job_bytes, available_bytes) {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            return Err(format!(
                "{what} needs {:.2} GiB of host memory for one matrix, and only {:.2} GiB are available",
                gib(min_job_bytes),
                gib(available_bytes)
            ));
        }
        Ok(Self::new(usable_host_budget(available_bytes)))
    }

    /// Construct a budget from the process's real cgroup- and host-available memory, refusing
    /// cleanly if even a single `min_job_bytes` matrix cannot fit in the cgroup.
    pub fn try_from_host(what: &str, min_job_bytes: u64) -> Result<Self, String> {
        let mem = crate::hostmem::HostMemory::read();
        mem.admit(what, min_job_bytes)?;
        Ok(Self::new(usable_host_budget(mem.available())))
    }

    /// Construct a budget from the process's real cgroup- and host-available memory.
    pub fn from_host() -> Self {
        let avail = crate::hostmem::HostMemory::read().available();
        Self::new(usable_host_budget(avail))
    }

    pub const fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn peak_used_bytes(&self) -> u64 {
        self.state.lock().unwrap().peak_used_bytes
    }

    pub fn cancel(&self) {
        let mut st = self.state.lock().unwrap();
        st.cancelled = true;
        self.cv.notify_all();
    }

    /// Acquire `bytes` of host budget (blocking while `active_units > 0` and adding `bytes`
    /// would exceed `budget_bytes`). Returns `None` if cancelled while waiting.
    pub fn acquire(&self, bytes: u64) -> Option<BudgetPermit<'_>> {
        let mut st = self.state.lock().unwrap();
        while !st.cancelled
            && st.active_units > 0
            && st.used_bytes.saturating_add(bytes) > self.budget_bytes
        {
            st = self.cv.wait(st).unwrap();
        }
        if st.cancelled {
            return None;
        }
        st.used_bytes = st.used_bytes.saturating_add(bytes);
        st.active_units += 1;
        st.peak_used_bytes = st.peak_used_bytes.max(st.used_bytes);
        Some(BudgetPermit { owner: self, bytes })
    }
}

impl BudgetPermit<'_> {
    /// Reduce this permit's accounted bytes once temporary working buffers are freed and only
    /// `retained_bytes` remain held while awaiting upload.
    pub fn shrink_to(&mut self, retained_bytes: u64) {
        if retained_bytes >= self.bytes {
            return;
        }
        let delta = self.bytes - retained_bytes;
        self.bytes = retained_bytes;
        let mut st = self.owner.state.lock().unwrap();
        st.used_bytes = st.used_bytes.saturating_sub(delta);
        self.owner.cv.notify_all();
    }
}

impl Drop for BudgetPermit<'_> {
    fn drop(&mut self) {
        let mut st = self.owner.state.lock().unwrap();
        st.used_bytes = st.used_bytes.saturating_sub(self.bytes);
        st.active_units = st.active_units.saturating_sub(1);
        self.owner.cv.notify_all();
    }
}

/// Atomically stream-write a validated [`Lbf16Tiled`] matrix and its [`CacheKey`] to `path`
/// using a 64 KiB buffered hash writer (zero full-matrix serialization buffer).
// TODO(rusty-bends-overhaul): written file is complete before rename and its trailing SHA-256
// covers every preceding header and payload byte.
pub fn store_tiled(path: &Path, key: &CacheKey, tiled: &Lbf16Tiled) -> Result<(), CacheError> {
    tiled.validate().map_err(CacheError::Corrupt)?;
    if tiled.rows != key.rows
        || tiled.cols != key.cols
        || tiled.tile_extent != key.tile_extent
        || tiled.layout != key.layout
    {
        return Err(CacheError::KeyMismatch(format!(
            "tiled geometry [{}, {}, tile={}, {:?}] != key [{}, {}, tile={}, {:?}]",
            tiled.rows,
            tiled.cols,
            tiled.tile_extent,
            tiled.layout,
            key.rows,
            key.cols,
            key.tile_extent,
            key.layout
        )));
    }
    let name_bytes = key.tensor_name.as_bytes();
    let name_len = u32::try_from(name_bytes.len())
        .map_err(|_| CacheError::Corrupt("tensor_name length overflow".into()))?;
    let tile_count = u32::try_from(tiled.tiles.len())
        .map_err(|_| CacheError::Corrupt("tile_count overflow".into()))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| CacheError::Io(format!("mkdir {}: {e}", parent.display())))?;
        }
    }
    let mut tmp = PathBuf::new();
    let mut file = None;
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = path.with_extension(format!("{CACHE_EXT}.tmp.{}.{seq}", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&cand) {
            Ok(f) => {
                tmp = cand;
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(CacheError::Io(format!("create {}: {e}", cand.display()))),
        }
    }
    let f = file.ok_or_else(|| {
        CacheError::Io(format!(
            "failed to allocate unique temp file for {}",
            path.display()
        ))
    })?;

    let write_res = (|| -> io::Result<()> {
        let mut hw = HashWriter::new(f);
        // Fixed 80-byte header.
        let mut hdr = Vec::with_capacity(FIXED_HEADER_BYTES);
        hdr.extend_from_slice(&CACHE_MAGIC);
        hdr.extend_from_slice(&LBF16_ABI_VERSION.to_le_bytes());
        hdr.extend_from_slice(&CACHE_CONTAINER_VERSION.to_le_bytes());
        hdr.extend_from_slice(&key.layout.to_tag().to_le_bytes());
        hdr.extend_from_slice(&key.checkpoint_fingerprint);
        hdr.extend_from_slice(&u64::from(key.rows).to_le_bytes());
        hdr.extend_from_slice(&u64::from(key.cols).to_le_bytes());
        hdr.extend_from_slice(&u64::from(key.tile_extent).to_le_bytes());
        hdr.extend_from_slice(&tile_count.to_le_bytes());
        hdr.extend_from_slice(&name_len.to_le_bytes());
        debug_assert_eq!(hdr.len(), FIXED_HEADER_BYTES);
        hw.write_all(&hdr)?;
        hw.write_all(name_bytes)?;

        // Tile records.
        for tile in &tiled.tiles {
            let enc = &tile.encoded;
            hw.write_all(&u64::from(tile.tile_offset).to_le_bytes())?;
            hw.write_all(&u64::from(tile.tile_rows).to_le_bytes())?;
            hw.write_all(&u64::from(tile.tile_cols).to_le_bytes())?;
            hw.write_all(&enc.rows.to_le_bytes())?;
            hw.write_all(&enc.n_esc.to_le_bytes())?;
            hw.write_all(&enc.n_esc_raw.to_le_bytes())?;
            hw.write_all(&enc.lut)?;
            hw.write_all(&enc.e4)?;
            hw.write_all(&enc.low)?;
            for &m in &enc.esc_meta {
                hw.write_all(&m.to_le_bytes())?;
            }
            for &d in &enc.esc_data {
                hw.write_all(&d.to_le_bytes())?;
            }
        }
        hw.finish()
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(CacheError::Io(format!("write {}: {e}", tmp.display())));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(CacheError::Io(format!(
            "rename {} -> {}: {e}",
            tmp.display(),
            path.display()
        )));
    }
    Ok(())
}

/// Memory-map and strictly validate a cached `*.lbf16` file against `expected` without copying
/// tile planes into heap memory.
///
/// Returns `Ok(None)` solely when `path` does not exist. Any corruption, truncation,
/// oversized file, bad SHA-256, ABI version mismatch, or key mismatch returns `Err(...)`.
// TODO(rusty-bends-overhaul): file length is bounded from expected geometry prior to mapping,
// full-file SHA-256 and canonical per-tile LUT/CSR/conservation checks succeed over the mapped
// bytes before returning, and EvictingShard calls MADV_DONTNEED on drop.
pub fn load_mapped_tiled(
    path: &Path,
    expected: &CacheKey,
) -> Result<Option<MappedLbf16Tiled>, CacheError> {
    let (expected_tile_count, max_file_bytes) = expected_tile_bounds(expected)?;
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CacheError::Io(format!("stat {}: {e}", path.display()))),
    };
    if meta.len() > max_file_bytes {
        return Err(CacheError::Corrupt(format!(
            "cache file {} ({} B) exceeds maximum bound {max_file_bytes} B for expected key",
            path.display(),
            meta.len()
        )));
    }
    if meta.len() < (FIXED_HEADER_BYTES + DIGEST_BYTES) as u64 {
        return Err(CacheError::Corrupt(format!(
            "file too short ({} B < {})",
            meta.len(),
            FIXED_HEADER_BYTES + DIGEST_BYTES
        )));
    }
    let shard = match MappedShard::open(path) {
        Ok(m) => Arc::new(EvictingShard(m)),
        Err(crate::safetensors::SafetensorsError::Io(_)) if !path.exists() => return Ok(None),
        Err(e) => return Err(CacheError::Io(format!("mmap {}: {e}", path.display()))),
    };
    let bytes = shard.as_bytes();
    advise_sequential(bytes);
    if (bytes.len() as u64) > max_file_bytes {
        return Err(CacheError::Corrupt(format!(
            "cache file grew past maximum bound ({} B > {max_file_bytes} B)",
            bytes.len()
        )));
    }
    if bytes.len() < FIXED_HEADER_BYTES + DIGEST_BYTES {
        return Err(CacheError::Corrupt(format!(
            "file too short ({} B < {})",
            bytes.len(),
            FIXED_HEADER_BYTES + DIGEST_BYTES
        )));
    }
    let (body, tail) = bytes.split_at(bytes.len() - DIGEST_BYTES);
    let mut sha = Sha256::new();
    sha.update(body);
    if sha.finalize().as_slice() != tail {
        return Err(CacheError::Corrupt("SHA-256 integrity check failed".into()));
    }

    let mut cur = Reader::new(body);
    let magic = cur.take_array::<4>()?;
    if magic != CACHE_MAGIC {
        return Err(CacheError::Corrupt(format!(
            "invalid magic {:?}, expected {:?}",
            magic, CACHE_MAGIC
        )));
    }
    let abi_version = cur.take_u32()?;
    if abi_version != LBF16_ABI_VERSION {
        return Err(CacheError::VersionMismatch {
            found: abi_version,
            expected: LBF16_ABI_VERSION,
        });
    }
    let container_ver = cur.take_u32()?;
    if container_ver != CACHE_CONTAINER_VERSION {
        return Err(CacheError::Corrupt(format!(
            "unsupported container version {container_ver} (expected {CACHE_CONTAINER_VERSION})"
        )));
    }
    let layout_tag = cur.take_u32()?;
    let layout = TileLayout::from_tag(layout_tag)
        .ok_or_else(|| CacheError::Corrupt(format!("unknown layout tag {layout_tag}")))?;
    let fp = cur.take_array::<32>()?;
    let rows = cur.take_u64()?;
    let cols = cur.take_u64()?;
    let tile_extent = cur.take_u64()?;
    let tile_count = cur.take_u32()? as usize;
    let name_len = cur.take_u32()? as usize;
    let name_bytes = cur.take_slice(name_len)?;
    let tensor_name = std::str::from_utf8(name_bytes)
        .map_err(|_| CacheError::Corrupt("tensor_name is not valid UTF-8".into()))?;

    if fp != expected.checkpoint_fingerprint {
        return Err(CacheError::KeyMismatch(
            "checkpoint fingerprint differs".into(),
        ));
    }
    if tensor_name != expected.tensor_name {
        return Err(CacheError::KeyMismatch(format!(
            "tensor name '{tensor_name}' != expected '{}'",
            expected.tensor_name
        )));
    }
    if layout != expected.layout {
        return Err(CacheError::KeyMismatch(format!(
            "layout {layout:?} != expected {:?}",
            expected.layout
        )));
    }
    if rows != u64::from(expected.rows)
        || cols != u64::from(expected.cols)
        || tile_extent != u64::from(expected.tile_extent)
    {
        return Err(CacheError::KeyMismatch(format!(
            "shape [{rows}, {cols}, tile={tile_extent}] != expected [{}, {}, tile={}]",
            expected.rows, expected.cols, expected.tile_extent
        )));
    }
    if tile_count == 0 || tile_count != expected_tile_count {
        return Err(CacheError::Corrupt(format!(
            "tile count {tile_count} != expected {expected_tile_count} for key geometry"
        )));
    }

    let mut tiles = Vec::new();
    tiles
        .try_reserve_exact(tile_count)
        .map_err(|_| CacheError::Corrupt(format!("failed to reserve {tile_count} tiles")))?;
    let mut cursor: u64 = 0;
    let axis_len = match layout {
        TileLayout::Nk => u64::from(expected.rows),
        TileLayout::Kn => u64::from(expected.cols),
    };
    for t in 0..tile_count {
        let tile_offset = u32::try_from(cur.take_u64()?)
            .map_err(|_| CacheError::Corrupt(format!("tile {t} offset overflow")))?;
        let tile_rows = u32::try_from(cur.take_u64()?)
            .map_err(|_| CacheError::Corrupt(format!("tile {t} rows overflow")))?;
        let tile_cols = u32::try_from(cur.take_u64()?)
            .map_err(|_| CacheError::Corrupt(format!("tile {t} cols overflow")))?;
        let lbf16_rows = cur.take_u32()?;
        let n_esc = cur.take_u32()?;
        let n_esc_raw = cur.take_u64()?;

        let r_usize = lbf16_rows as usize;
        if r_usize < ROWS_PER_GRID || r_usize % ROWS_PER_GRID != 0 || r_usize > LBF16_MAX_ROWS {
            return Err(CacheError::Corrupt(format!(
                "tile {t} invalid lbf16_rows {lbf16_rows}"
            )));
        }
        let max_pairs = r_usize * (ROW_ELEMS / 2);
        if (n_esc as usize) > max_pairs {
            return Err(CacheError::Corrupt(format!(
                "tile {t} n_esc {n_esc} exceeds max {max_pairs}"
            )));
        }
        let elems = u64::from(tile_rows)
            .checked_mul(u64::from(tile_cols))
            .ok_or_else(|| CacheError::Corrupt(format!("tile {t} element count overflow")))?;
        if elems == 0 || elems != (r_usize as u64) * (ROW_ELEMS as u64) {
            return Err(CacheError::Corrupt(format!(
                "tile {t} shape [{tile_rows}x{tile_cols}] != encoded {lbf16_rows}*512"
            )));
        }
        if u64::from(tile_offset) != cursor {
            return Err(CacheError::Corrupt(format!(
                "tile {t} offset {tile_offset} != expected cursor {cursor}"
            )));
        }
        let span = match layout {
            TileLayout::Nk => {
                if tile_cols != expected.cols {
                    return Err(CacheError::Corrupt(format!(
                        "NK tile {t} cols {tile_cols} != matrix cols {}",
                        expected.cols
                    )));
                }
                u64::from(tile_rows)
            }
            TileLayout::Kn => {
                if tile_rows != expected.rows {
                    return Err(CacheError::Corrupt(format!(
                        "KN tile {t} rows {tile_rows} != matrix rows {}",
                        expected.rows
                    )));
                }
                u64::from(tile_cols)
            }
        };
        if span == 0 || span > u64::from(expected.tile_extent) {
            return Err(CacheError::Corrupt(format!(
                "tile {t} span {span} outside 1..={}",
                expected.tile_extent
            )));
        }
        cursor = cursor
            .checked_add(span)
            .ok_or_else(|| CacheError::Corrupt("tile cursor overflow".into()))?;

        let lut_range = cur.take_range(LBF16_LUT_BYTES)?;
        let vec_len = r_usize * (ROW_ELEMS / 2);
        let e4_range = cur.take_range(vec_len)?;
        let low_range = cur.take_range(vec_len * 2)?;

        let mut esc_meta = [0u32; LBF16_WORKERS + 1];
        for prefix in &mut esc_meta {
            *prefix = cur.take_u32()?;
        }
        let data_words = (n_esc as usize).max(1) * 2;
        let esc_data_range = cur.take_range(data_words * 4)?;

        validate_lbf16_slices(
            lbf16_rows,
            &body[e4_range.clone()],
            &body[low_range.clone()],
            &body[lut_range.clone()],
            &esc_meta,
            &EscDataLeBytes(&body[esc_data_range.clone()]),
            n_esc,
            n_esc_raw,
        )
        .map_err(|e| CacheError::Corrupt(format!("tile {t}: {e}")))?;

        tiles.push(MappedLbf16Tile {
            tile_offset,
            tile_rows,
            tile_cols,
            rows: lbf16_rows,
            n_esc,
            n_esc_raw,
            esc_meta,
            lut_range,
            e4_range,
            low_range,
            esc_data_range,
        });
    }

    if cursor != axis_len {
        return Err(CacheError::Corrupt(format!(
            "tiles cover {cursor} along tiled axis, expected {axis_len}"
        )));
    }
    if !cur.is_empty() {
        return Err(CacheError::Corrupt(format!(
            "{} unexpected trailing bytes before digest",
            cur.remaining()
        )));
    }

    Ok(Some(MappedLbf16Tiled {
        shard,
        rows: expected.rows,
        cols: expected.cols,
        tile_extent: expected.tile_extent,
        layout,
        tiles,
    }))
}

/// Load and strictly validate a cached `*.lbf16` file against `expected`, reading via `mmap`
/// rather than duplicating the raw file into a heap buffer.
///
/// Returns `Ok(None)` solely when `path` does not exist. Any corruption, truncation,
/// oversized file, bad SHA-256, ABI version mismatch, or key mismatch returns `Err(...)`.
// TODO(rusty-bends-overhaul): file length is bounded from expected geometry prior to mapping,
// full-file SHA-256 is verified before accepting any tile payload, and the returned Lbf16Tiled
// passes canonical validate().
pub fn load_tiled(path: &Path, expected: &CacheKey) -> Result<Option<Lbf16Tiled>, CacheError> {
    Ok(load_mapped_tiled(path, expected)?.map(|m| m.to_owned_tiled()))
}

/// Peek at a cached `*.lbf16` file's header, key, and per-tile `(tile_elems, n_esc)` without
/// reading or allocating tile payloads. Returns `Ok(None)` solely when `path` does not exist.
pub fn peek_tiled_escape_counts(
    path: &Path,
    expected: &CacheKey,
) -> Result<Option<Vec<(u64, u32)>>, CacheError> {
    let (expected_tile_count, max_file_bytes) = expected_tile_bounds(expected)?;
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CacheError::Io(format!("open {}: {e}", path.display()))),
    };
    let file_len = f
        .metadata()
        .map_err(|e| CacheError::Io(format!("stat {}: {e}", path.display())))?
        .len();
    if file_len > max_file_bytes {
        return Err(CacheError::Corrupt(format!(
            "cache file {} ({file_len} B) exceeds maximum bound {max_file_bytes} B for expected key",
            path.display()
        )));
    }
    if file_len < (FIXED_HEADER_BYTES + DIGEST_BYTES) as u64 {
        return Err(CacheError::Corrupt(format!(
            "file too short ({file_len} B < {})",
            FIXED_HEADER_BYTES + DIGEST_BYTES
        )));
    }
    let mut hdr = [0u8; FIXED_HEADER_BYTES];
    f.read_exact(&mut hdr)
        .map_err(|e| CacheError::Io(format!("read header {}: {e}", path.display())))?;
    let mut cur = Reader::new(&hdr);
    let magic = cur.take_array::<4>()?;
    if magic != CACHE_MAGIC {
        return Err(CacheError::Corrupt(format!(
            "invalid magic {:?}, expected {:?}",
            magic, CACHE_MAGIC
        )));
    }
    let abi_version = cur.take_u32()?;
    if abi_version != LBF16_ABI_VERSION {
        return Err(CacheError::VersionMismatch {
            found: abi_version,
            expected: LBF16_ABI_VERSION,
        });
    }
    let container_ver = cur.take_u32()?;
    if container_ver != CACHE_CONTAINER_VERSION {
        return Err(CacheError::Corrupt(format!(
            "unsupported container version {container_ver} (expected {CACHE_CONTAINER_VERSION})"
        )));
    }
    let layout_tag = cur.take_u32()?;
    let layout = TileLayout::from_tag(layout_tag)
        .ok_or_else(|| CacheError::Corrupt(format!("unknown layout tag {layout_tag}")))?;
    let fp = cur.take_array::<32>()?;
    let rows = cur.take_u64()?;
    let cols = cur.take_u64()?;
    let tile_extent = cur.take_u64()?;
    let tile_count = cur.take_u32()? as usize;
    let name_len = cur.take_u32()? as usize;
    if name_len != expected.tensor_name.len() {
        return Err(CacheError::KeyMismatch(format!(
            "tensor name length {name_len} != expected {}",
            expected.tensor_name.len()
        )));
    }
    let mut name_buf = vec![0u8; name_len];
    f.read_exact(&mut name_buf)
        .map_err(|e| CacheError::Io(format!("read name {}: {e}", path.display())))?;
    let tensor_name = std::str::from_utf8(&name_buf)
        .map_err(|_| CacheError::Corrupt("tensor_name is not valid UTF-8".into()))?;
    if fp != expected.checkpoint_fingerprint {
        return Err(CacheError::KeyMismatch(
            "checkpoint fingerprint differs".into(),
        ));
    }
    if tensor_name != expected.tensor_name {
        return Err(CacheError::KeyMismatch(format!(
            "tensor name '{tensor_name}' != expected '{}'",
            expected.tensor_name
        )));
    }
    if layout != expected.layout {
        return Err(CacheError::KeyMismatch(format!(
            "layout {layout:?} != expected {:?}",
            expected.layout
        )));
    }
    if rows != u64::from(expected.rows)
        || cols != u64::from(expected.cols)
        || tile_extent != u64::from(expected.tile_extent)
    {
        return Err(CacheError::KeyMismatch(format!(
            "shape [{rows}, {cols}, tile={tile_extent}] != expected [{}, {}, tile={}]",
            expected.rows, expected.cols, expected.tile_extent
        )));
    }
    if tile_count == 0 || tile_count != expected_tile_count {
        return Err(CacheError::Corrupt(format!(
            "tile count {tile_count} != expected {expected_tile_count} for key geometry"
        )));
    }

    let mut out = Vec::with_capacity(tile_count);
    let mut thdr = [0u8; 40];
    let body_end = file_len - DIGEST_BYTES as u64;
    let mut pos = (FIXED_HEADER_BYTES + name_len) as u64;
    for t in 0..tile_count {
        f.read_exact(&mut thdr)
            .map_err(|e| CacheError::Io(format!("read tile {t} hdr {}: {e}", path.display())))?;
        let mut tc = Reader::new(&thdr);
        let _tile_offset = tc.take_u64()?;
        let tile_rows = tc.take_u64()?;
        let tile_cols = tc.take_u64()?;
        let lbf16_rows = tc.take_u32()?;
        let n_esc = tc.take_u32()?;
        let _n_esc_raw = tc.take_u64()?;
        let r_usize = lbf16_rows as usize;
        if r_usize < ROWS_PER_GRID || r_usize % ROWS_PER_GRID != 0 || r_usize > LBF16_MAX_ROWS {
            return Err(CacheError::Corrupt(format!(
                "tile {t} invalid lbf16_rows {lbf16_rows}"
            )));
        }
        let max_pairs = r_usize * (ROW_ELEMS / 2);
        if (n_esc as usize) > max_pairs {
            return Err(CacheError::Corrupt(format!(
                "tile {t} n_esc {n_esc} exceeds max {max_pairs}"
            )));
        }
        let elems = tile_rows
            .checked_mul(tile_cols)
            .ok_or_else(|| CacheError::Corrupt(format!("tile {t} element count overflow")))?;
        if elems != (r_usize as u64) * (ROW_ELEMS as u64) {
            return Err(CacheError::Corrupt(format!(
                "tile {t} elems {elems} != lbf16_rows*512"
            )));
        }
        let payload_skip = (LBF16_LUT_BYTES as u64)
            + (r_usize as u64) * (ROW_ELEMS as u64 / 2)
            + (r_usize as u64) * (ROW_ELEMS as u64)
            + ((LBF16_WORKERS + 1) as u64) * 4
            + (u64::from(n_esc).max(1) * 8);
        pos = pos
            .checked_add(40 + payload_skip)
            .ok_or_else(|| CacheError::Corrupt("tile offset overflow".into()))?;
        if pos > body_end {
            return Err(CacheError::Corrupt(format!(
                "tile {t} truncated before digest ({pos} > {body_end})"
            )));
        }
        f.seek(SeekFrom::Start(pos))
            .map_err(|e| CacheError::Io(format!("seek {}: {e}", path.display())))?;
        out.push((elems, n_esc));
    }
    if pos != body_end {
        return Err(CacheError::Corrupt(format!(
            "{} unexpected trailing bytes before digest",
            body_end - pos
        )));
    }
    Ok(Some(out))
}

/// Load a cached [`Lbf16Tiled`] matrix on hit, or encode, validate with `check`, and atomically
/// store it on miss. If `check` fails on a miss, nothing is written to `path`.
pub fn load_or_encode_checked_tiled(
    path: &Path,
    key: &CacheKey,
    encode: impl FnOnce() -> Result<Lbf16Tiled, String>,
    check: impl FnOnce(&Lbf16Tiled) -> Result<(), String>,
) -> Result<(Lbf16Tiled, bool), CacheError> {
    if let Some(hit) = load_tiled(path, key)? {
        check(&hit).map_err(CacheError::Corrupt)?;
        return Ok((hit, true));
    }
    let tiled = encode().map_err(CacheError::Corrupt)?;
    check(&tiled).map_err(CacheError::Corrupt)?;
    store_tiled(path, key, &tiled)?;
    Ok((tiled, false))
}

/// Load a cached [`Lbf16Tiled`] matrix on hit, or encode and atomically store it on miss.
///
/// Returns `(tiled, cache_hit)`. Corrupt or key-mismatched cache files return `Err`
/// rather than being silently overwritten.
pub fn load_or_encode_tiled(
    path: &Path,
    key: &CacheKey,
    encode: impl FnOnce() -> Result<Lbf16Tiled, String>,
) -> Result<(Lbf16Tiled, bool), CacheError> {
    load_or_encode_checked_tiled(path, key, encode, |_| Ok(()))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }
    fn take_range(&mut self, len: usize) -> Result<Range<usize>, CacheError> {
        let start = self.pos;
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| CacheError::Corrupt("reader offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(CacheError::Corrupt(format!(
                "truncated file: need {len} B at offset {}, only {} B left",
                self.pos,
                self.remaining()
            )));
        }
        self.pos = end;
        Ok(start..end)
    }
    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], CacheError> {
        let r = self.take_range(len)?;
        Ok(&self.buf[r])
    }
    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], CacheError> {
        let s = self.take_slice(N)?;
        Ok(s.try_into().unwrap())
    }
    fn take_u32(&mut self) -> Result<u32, CacheError> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }
    fn take_u64(&mut self) -> Result<u64, CacheError> {
        Ok(u64::from_le_bytes(self.take_array::<8>()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::lbf16::codec::{
        decode_tiled_to_nk_ref, encode_tiled_4e_bf16, encode_tiled_kn_from_nk_4e_bf16,
    };

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-lbf16-cache-{tag}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cache_round_trip_and_corruption_rejection() {
        let dir = temp_dir("rt");
        let w: Vec<u16> = (0..256 * 1024)
            .map(|i| {
                let sign = ((i & 1) as u16) << 15;
                let exp = if i % 97 == 0 {
                    200u16
                } else {
                    (118 + (i % 15)) as u16
                };
                sign | (exp << 7) | ((i & 0x7F) as u16)
            })
            .collect();
        let tiled = encode_tiled_4e_bf16(&w, 256, 1024, 128).unwrap();
        let key = CacheKey {
            checkpoint_fingerprint: [0xA5; 32],
            tensor_name: "model.layers.0.mlp.gate_proj.weight".into(),
            rows: 256,
            cols: 1024,
            tile_extent: 128,
            layout: TileLayout::Nk,
        };
        let path = cache_file_path(&dir, &key);

        // Cache miss before writing.
        assert_eq!(load_tiled(&path, &key).unwrap(), None);

        // Store + reload via load_or_encode_tiled.
        let (loaded1, hit1) = load_or_encode_tiled(&path, &key, || Ok(tiled.clone())).unwrap();
        assert!(!hit1);
        assert_eq!(loaded1, tiled);

        let (loaded2, hit2) =
            load_or_encode_tiled(&path, &key, || panic!("should not re-encode on cache hit"))
                .unwrap();
        assert!(hit2);
        assert_eq!(loaded2, tiled);
        assert_eq!(decode_tiled_to_nk_ref(&loaded2).unwrap(), w);

        // Key mismatches rejected (fingerprint, tensor name, tile geometry, layout).
        let mut wrong_fp = key.clone();
        wrong_fp.checkpoint_fingerprint[0] ^= 1;
        assert!(matches!(
            load_tiled(&path, &wrong_fp),
            Err(CacheError::KeyMismatch(_))
        ));

        let mut wrong_name = key.clone();
        wrong_name.tensor_name = "model.layers.1.mlp.gate_proj.weight".into();
        assert!(matches!(
            load_tiled(&path, &wrong_name),
            Err(CacheError::KeyMismatch(_))
        ));

        let mut wrong_tile = key.clone();
        wrong_tile.tile_extent = 64;
        assert!(matches!(
            load_tiled(&path, &wrong_tile),
            Err(CacheError::KeyMismatch(_))
        ));

        let mut wrong_layout = key.clone();
        wrong_layout.layout = TileLayout::Kn;
        assert!(matches!(
            load_tiled(&path, &wrong_layout),
            Err(CacheError::KeyMismatch(_))
        ));

        // Single-bit flip in payload rejected by SHA-256.
        let orig_bytes = fs::read(&path).unwrap();
        let mut flipped = orig_bytes.clone();
        flipped[FIXED_HEADER_BYTES + 10] ^= 0x01;
        fs::write(&path, &flipped).unwrap();
        assert!(matches!(
            load_tiled(&path, &key),
            Err(CacheError::Corrupt(_))
        ));

        // Truncation rejected.
        fs::write(&path, &orig_bytes[..orig_bytes.len() - 1]).unwrap();
        assert!(matches!(
            load_tiled(&path, &key),
            Err(CacheError::Corrupt(_))
        ));

        // ABI version mismatch with valid SHA-256 reports VersionMismatch.
        let mut bad_ver = orig_bytes[..orig_bytes.len() - DIGEST_BYTES].to_vec();
        bad_ver[4..8].copy_from_slice(&6u32.to_le_bytes());
        let mut sha = Sha256::new();
        sha.update(&bad_ver);
        bad_ver.extend_from_slice(&sha.finalize());
        fs::write(&path, &bad_ver).unwrap();
        assert_eq!(
            load_tiled(&path, &key),
            Err(CacheError::VersionMismatch {
                found: 6,
                expected: LBF16_ABI_VERSION
            })
        );

        // Oversized crafted file rejected before full read/allocation.
        let (_, max_bound) = expected_tile_bounds(&key).unwrap();
        let big_path = dir.join("oversized.lbf16");
        {
            let f = File::create(&big_path).unwrap();
            f.set_len(max_bound + 4096).unwrap();
        }
        assert!(matches!(
            load_tiled(&big_path, &key),
            Err(CacheError::Corrupt(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kn_and_nk_cache_paths_are_distinct_and_fingerprint_tracks_same_length_changes() {
        let dir = temp_dir("fp");
        fs::write(dir.join("config.json"), b"{\"hidden_size\":6656}").unwrap();
        fs::write(dir.join("model-00001.safetensors"), b"12345678abcdefgh").unwrap();
        let fp1 = checkpoint_fingerprint(&dir).unwrap();
        let fp2 = checkpoint_fingerprint(&dir).unwrap();
        assert_eq!(fp1, fp2);

        // Same-length weight change MUST change checkpoint fingerprint (catches same-size fine-tunes!).
        fs::write(dir.join("model-00001.safetensors"), b"12345678abcdefgX").unwrap();
        let fp_same_len = checkpoint_fingerprint(&dir).unwrap();
        assert_ne!(fp1, fp_same_len);

        // Length change also changes fingerprint.
        fs::write(dir.join("model-00001.safetensors"), b"123456789").unwrap();
        let fp3 = checkpoint_fingerprint(&dir).unwrap();
        assert_ne!(fp_same_len, fp3);

        // Distinct tensor names that sanitize to identical strings MUST produce distinct paths.
        let key_nk = CacheKey {
            checkpoint_fingerprint: fp3,
            tensor_name: "layers/0:q_proj".into(),
            rows: 128,
            cols: 512,
            tile_extent: 64,
            layout: TileLayout::Nk,
        };
        let mut key_san_collision = key_nk.clone();
        key_san_collision.tensor_name = "layers_0_q_proj".into();
        let p_nk = cache_file_path(&dir, &key_nk);
        let p_col = cache_file_path(&dir, &key_san_collision);
        assert_ne!(p_nk, p_col);

        // KN vs NK and different tile_extent also produce distinct paths.
        let key_kn = CacheKey {
            checkpoint_fingerprint: fp3,
            tensor_name: "layers/0:q_proj".into(),
            rows: 512,
            cols: 128,
            tile_extent: 64,
            layout: TileLayout::Kn,
        };
        let p_kn = cache_file_path(&dir, &key_kn);
        assert_ne!(p_nk, p_kn);
        assert!(p_nk.to_string_lossy().contains("_nk_"));
        assert!(p_kn.to_string_lossy().contains("_kn_"));

        // Verify KN tiled cache round-trip too.
        let w = vec![0x3F80u16; 128 * 512];
        let kn = encode_tiled_kn_from_nk_4e_bf16(&w, 128, 512, 64).unwrap();
        store_tiled(&p_kn, &key_kn, &kn).unwrap();
        assert_eq!(load_tiled(&p_kn, &key_kn).unwrap().unwrap(), kn);

        assert_eq!(
            default_cache_dir(Path::new("/models/Glimmer")),
            PathBuf::from("/models/Glimmer-gaudium-pc/lbf16")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn changed_middle_shard_tensor_kv_pair_and_symlink_target_all_miss_cache() {
        let dir = temp_dir("sources");
        let cache_dir = dir.join("cache");
        fs::write(dir.join("config.json"), b"{\"hidden_size\":6656}").unwrap();

        // Build a >512 KiB shard whose dense tensor `mid_w` lies strictly between the 64 KiB
        // head window and 64 KiB mid window (bytes [80 KiB .. 144 KiB] of payload), plus a
        // combined K+V pair.
        let hdr = br#"{"pad0":{"dtype":"BF16","shape":[128,320],"data_offsets":[0,81920]},"mid_w":{"dtype":"BF16","shape":[64,512],"data_offsets":[81920,147456]},"k_w":{"dtype":"BF16","shape":[64,512],"data_offsets":[147456,212992]},"v_w":{"dtype":"BF16","shape":[64,512],"data_offsets":[212992,278528]},"tail":{"dtype":"BF16","shape":[512,512],"data_offsets":[278528,802816]}}"#;
        let payload_len = 802_816usize;
        let mut shard = Vec::with_capacity(8 + hdr.len() + payload_len);
        shard.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        shard.extend_from_slice(hdr);
        let payload_base = shard.len();
        shard.resize(payload_base + payload_len, 0x3F);
        let shard_path = dir.join("model-00001.safetensors");
        fs::write(&shard_path, &shard).unwrap();

        let fp1 = checkpoint_fingerprint(&dir).unwrap();
        let mid_slice = &shard[payload_base + 81_920..payload_base + 147_456];
        let k_slice = &shard[payload_base + 147_456..payload_base + 212_992];
        let v_slice = &shard[payload_base + 212_992..payload_base + 278_528];

        let key_mid1 = CacheKey::for_sources(
            &fp1,
            "L0_mid_w",
            64,
            512,
            64,
            TileLayout::Nk,
            &[("mid_w", mid_slice)],
        );
        let words: Vec<u16> = mid_slice
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let tiled = encode_tiled_4e_bf16(&words, 64, 512, 64).unwrap();
        let path_mid1 = cache_file_path(&cache_dir, &key_mid1);
        store_tiled(&path_mid1, &key_mid1, &tiled).unwrap();
        assert!(load_tiled(&path_mid1, &key_mid1).unwrap().is_some());

        // Mutate `mid_w` outside all 3 shard sample windows while keeping file size, JSON header,
        // AND mtime identical: `FP8_KEY_GRID` per-tensor sampling still catches it and misses.
        let orig_mtime = fs::metadata(&shard_path).unwrap().modified().unwrap();
        let mut shard_mut = shard.clone();
        shard_mut[payload_base + 81_920] ^= 0x01;
        fs::write(&shard_path, &shard_mut).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&shard_path)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        let fp2 = checkpoint_fingerprint(&dir).unwrap();
        assert_eq!(fp1, fp2, "mutation with preserved mtime lies outside the 3 shard windows");
        let mid_slice2 = &shard_mut[payload_base + 81_920..payload_base + 147_456];
        let key_mid2 = CacheKey::for_sources(
            &fp2,
            "L0_mid_w",
            64,
            512,
            64,
            TileLayout::Nk,
            &[("mid_w", mid_slice2)],
        );
        assert_ne!(key_mid1, key_mid2);
        let path_mid2 = cache_file_path(&cache_dir, &key_mid2);
        assert_ne!(path_mid1, path_mid2);
        assert_eq!(load_tiled(&path_mid2, &key_mid2).unwrap(), None);

        // Same bytes, new modification time -> MUST change checkpoint fingerprint and miss cache
        // (catches in-place edits even between FP8_KEY_GRID samples, e.g. offset +64).
        fs::write(&shard_path, &shard).unwrap();
        let bumped_mtime = orig_mtime + std::time::Duration::from_secs(2);
        OpenOptions::new()
            .write(true)
            .open(&shard_path)
            .unwrap()
            .set_modified(bumped_mtime)
            .unwrap();
        let fp_mtime = checkpoint_fingerprint(&dir).unwrap();
        assert_ne!(fp1, fp_mtime, "new modification time with identical bytes must miss cache");
        let key_mtime = CacheKey::for_sources(
            &fp_mtime,
            "L0_mid_w",
            64,
            512,
            64,
            TileLayout::Nk,
            &[("mid_w", mid_slice)],
        );
        assert_ne!(key_mid1, key_mtime);
        assert_eq!(load_tiled(&cache_file_path(&cache_dir, &key_mtime), &key_mtime).unwrap(), None);

        // Indexed subdirectory shard (e.g. `shards/part.safetensors`): editing a byte and
        // bumping mtime on the subdirectory shard without touching the index MUST miss cache.
        let sub_dir = temp_dir("indexed_subdir");
        fs::write(sub_dir.join("config.json"), b"{\"hidden_size\":6656}").unwrap();
        fs::create_dir_all(sub_dir.join("shards")).unwrap();
        let sub_shard = sub_dir.join("shards/part.safetensors");
        fs::write(&sub_shard, &shard).unwrap();
        fs::write(
            sub_dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"mid_w":"shards/part.safetensors"}}"#,
        )
        .unwrap();
        let sub_mtime = fs::metadata(&sub_shard).unwrap().modified().unwrap();
        let fp_sub1 = checkpoint_fingerprint(&sub_dir).unwrap();
        let mut shard_off64 = shard.clone();
        shard_off64[payload_base + 81_984] ^= 0x01;
        fs::write(&sub_shard, &shard_off64).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&sub_shard)
            .unwrap()
            .set_modified(sub_mtime + std::time::Duration::from_secs(2))
            .unwrap();
        let fp_sub2 = checkpoint_fingerprint(&sub_dir).unwrap();
        assert_ne!(
            fp_sub1, fp_sub2,
            "edited indexed subdirectory shard must change checkpoint fingerprint"
        );
        let _ = fs::remove_dir_all(&sub_dir);

        // Combined K+V key MUST change when either K or V changes independently.
        let key_kv = CacheKey::for_sources(
            &fp1,
            "L0_kv",
            128,
            512,
            128,
            TileLayout::Nk,
            &[("k_w", k_slice), ("v_w", v_slice)],
        );
        let mut k_mut = k_slice.to_vec();
        k_mut[0] ^= 0x01;
        let key_kv_kmut = CacheKey::for_sources(
            &fp1,
            "L0_kv",
            128,
            512,
            128,
            TileLayout::Nk,
            &[("k_w", &k_mut), ("v_w", v_slice)],
        );
        let mut v_mut = v_slice.to_vec();
        v_mut[0] ^= 0x01;
        let key_kv_vmut = CacheKey::for_sources(
            &fp1,
            "L0_kv",
            128,
            512,
            128,
            TileLayout::Nk,
            &[("k_w", k_slice), ("v_w", &v_mut)],
        );
        assert_ne!(key_kv, key_kv_kmut);
        assert_ne!(key_kv, key_kv_vmut);
        assert_ne!(key_kv_kmut, key_kv_vmut);

        // Symlinked shard: repointing link to a target with different length/contents must miss.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link_dir = temp_dir("symlink");
            let ext_dir = temp_dir("symlink_targets");
            fs::write(link_dir.join("config.json"), b"{\"hidden_size\":6656}").unwrap();
            let t_a = ext_dir.join("target_a.safetensors");
            let t_b = ext_dir.join("target_b.safetensors");
            fs::write(&t_a, vec![0x11u8; 4096]).unwrap();
            fs::write(&t_b, vec![0x22u8; 8192]).unwrap();
            let link = link_dir.join("model-00001.safetensors");
            symlink(&t_a, &link).unwrap();
            let fp_a = checkpoint_fingerprint(&link_dir).unwrap();
            fs::remove_file(&link).unwrap();
            symlink(&t_b, &link).unwrap();
            let fp_b = checkpoint_fingerprint(&link_dir).unwrap();
            assert_ne!(fp_a, fp_b);
            // Also verify identical-content targets of different length miss (length comes from target, not symlink).
            fs::write(&t_b, vec![0x11u8; 8192]).unwrap();
            let fp_b2 = checkpoint_fingerprint(&link_dir).unwrap();
            assert_ne!(fp_a, fp_b2);
            let _ = fs::remove_dir_all(&link_dir);
            let _ = fs::remove_dir_all(&ext_dir);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mapped_cache_load_and_host_budget_bound_concurrent_and_retained_bytes() {
        use std::sync::atomic::AtomicUsize;

        // 1. Mapped zero-copy load matches owned load and encode_tiled_4e_bf16_le_bytes bit-for-bit.
        let dir = temp_dir("mapped");
        let w: Vec<u16> = (0..256 * 1024)
            .map(|i| {
                let hi = if i % 101 == 0 {
                    0x7Au8
                } else {
                    0x38 + (i % 15) as u8
                };
                u16::from_le_bytes([(i & 0xFF) as u8, hi])
            })
            .collect();
        let w_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tiled = encode_tiled_4e_bf16(&w, 256, 1024, 128).unwrap();
        let tiled_stream =
            crate::engine::lbf16::codec::encode_tiled_4e_bf16_le_bytes(&w_bytes, 256, 1024, 128)
                .unwrap();
        assert_eq!(tiled, tiled_stream);
        let key = CacheKey {
            checkpoint_fingerprint: [0x33; 32],
            tensor_name: "L0_mlp.gate_proj".into(),
            rows: 256,
            cols: 1024,
            tile_extent: 128,
            layout: TileLayout::Nk,
        };
        let path = cache_file_path(&dir, &key);
        store_tiled(&path, &key, &tiled).unwrap();
        let mapped = load_mapped_tiled(&path, &key).unwrap().unwrap();
        assert_eq!(mapped.to_owned_tiled(), tiled);
        assert_eq!(mapped.total_aligned_hbm_bytes(), tiled.total_aligned_hbm_bytes());
        drop(mapped);
        let _ = fs::remove_dir_all(&dir);

        // 2. Host budget:
        // - A 64 MiB cgroup CANNOT fit a single 220 MiB cold MLP job -> refused cleanly before work!
        // - A 300 MiB cgroup CAN fit one 220 MiB job (`budget = 150 MiB < 220 MiB`) -> admits
        //   strictly one job at a time without deadlock and stays <= 300 MiB available.
        // - A 2 GiB free cgroup (`budget = 1 GiB`) bounds concurrent + retained strictly <= 1 GiB.
        assert_eq!(usable_host_budget(2 << 30), 1 << 30);
        assert_eq!(usable_host_budget(64 << 30), 1536 << 20);
        assert!(
            Lbf16HostBudget::try_new("cold MLP", 64 << 20, 220 << 20).is_err(),
            "64 MiB cgroup must refuse a 220 MiB cold MLP job"
        );
        let tight = Lbf16HostBudget::try_new("cold MLP", 300 << 20, 220 << 20)
            .expect("300 MiB cgroup admits a single 220 MiB job");
        {
            let p = tight.acquire(220 << 20).expect("at least one job runs when admitted");
            assert_eq!(tight.peak_used_bytes(), 220 << 20);
            drop(p);
        }

        // 3. Adversarial all-escaping tie-break pattern ((0x20,0x30)..(0x2f,0x3f), low=0):
        // every odd element escapes (100% pair escape rate). Bounded encoder MUST abort
        // before allocating planes or bloated escape vectors.
        let (an, ak) = (256usize, 1024usize);
        let mut adv = vec![0u16; an * ak];
        for (i, w) in adv.iter_mut().enumerate() {
            let pair = (i / 2) % 16;
            let hi = if i % 2 == 0 {
                0x20 + pair as u8
            } else {
                0x30 + pair as u8
            };
            *w = u16::from_le_bytes([0, hi]);
        }
        let err = crate::engine::lbf16::codec::encode_4e_bf16_bounded(&adv, Some(8_192))
            .err()
            .expect("adversarial all-escaping tile must be refused during encoding");
        assert!(err.contains("escape pairs"), "{err}");
        // Borderline case: non_top16 = 8,193 elements placed 1 per pair -> min_pairs = 4,097 <= 8,192
        // passes Pass-1 lower bound, then aborts inside the encode loop right at n_esc == 8,192.
        let mut border = vec![0u16; an * ak];
        for (i, w) in border.iter_mut().enumerate() {
            let is_esc = (i % 2 == 0) && (i / 2 < 8_193);
            let hi = if is_esc { 0x70 } else { 0x38 + (i % 16) as u8 };
            let lo = (i % 251) as u8;
            *w = u16::from_le_bytes([lo, hi]);
        }
        let err2 = crate::engine::lbf16::codec::encode_4e_bf16_bounded(&border, Some(8_192))
            .err()
            .expect("borderline over-cap tile must abort inside encode loop");
        assert!(err2.contains("during encoding"), "{err2}");

        let budget = Lbf16HostBudget::new(usable_host_budget(2 << 30)); // 1024 MiB
        let peak = 220u64 << 20;
        let retained = 200u64 << 20;
        let in_flight = AtomicUsize::new(0);
        let max_in_flight = AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..8 {
                sc.spawn(|| {
                    let mut p = budget.acquire(peak).unwrap();
                    let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(cur, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    p.shrink_to(retained);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert!(
            budget.peak_used_bytes() <= budget.budget_bytes(),
            "peak {} > budget {}",
            budget.peak_used_bytes(),
            budget.budget_bytes()
        );
        // 4 retained (4 * 200 = 800 MiB) + 1 active (220 MiB) = 1020 MiB <= 1024 MiB,
        // whereas a 6th concurrent unit would require >= 5 * 200 + 220 = 1220 MiB > 1024 MiB.
        assert!(
            max_in_flight.load(Ordering::SeqCst) <= 5,
            "at most 4 retained (200 MiB) + 1 active (220 MiB) fit in 1024 MiB"
        );
    }
}

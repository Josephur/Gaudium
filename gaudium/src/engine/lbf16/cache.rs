//! Atomic on-disk `*.lbf16` cache for tiled `LBF16-4E` v7 weights.
//!
//! Mirrors Gaudium's `<model_dir>-gaudium-pc` pre-pack convention with zero external
//! dependencies, keying every file by checkpoint fingerprint, tensor name, full matrix
//! shape, tile geometry, and storage layout, protected by a full-file SHA-256 digest.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::synapse::recipe_cache::Sha256;

use super::codec::{Lbf16Encoded, Lbf16Tile, Lbf16Tiled, TileLayout};
use super::{
    LBF16_ABI_VERSION, LBF16_LUT_BYTES, LBF16_MAX_ROWS, LBF16_WORKERS, ROWS_PER_GRID, ROW_ELEMS,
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

fn hash_file_contents(h: &mut Sha256, path: &Path, max_bytes: u64) -> Result<(), CacheError> {
    let meta =
        fs::metadata(path).map_err(|e| CacheError::Io(format!("stat {}: {e}", path.display())))?;
    let len = meta.len();
    if len > max_bytes {
        return Err(CacheError::Corrupt(format!(
            "{} exceeds fingerprint size cap ({len} B > {max_bytes} B)",
            path.display()
        )));
    }
    let data =
        fs::read(path).map_err(|e| CacheError::Io(format!("read {}: {e}", path.display())))?;
    h.update_u64(data.len() as u64);
    h.update(&data);
    Ok(())
}

fn hash_safetensors_shard(h: &mut Sha256, path: &Path, len: u64) -> Result<(), CacheError> {
    let mut f =
        File::open(path).map_err(|e| CacheError::Io(format!("open {}: {e}", path.display())))?;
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
/// `model.safetensors.index.json` (when present), and sorted `*.safetensors` shard headers
/// plus head/mid/tail payload samples.
pub fn checkpoint_fingerprint(model_dir: &Path) -> Result<[u8; 32], CacheError> {
    let mut h = Sha256::new();
    h.update(b"gaudium-lbf16-checkpoint-v2");

    hash_file_contents(
        &mut h,
        &model_dir.join("config.json"),
        MAX_SAFETENSORS_HEADER_HASH,
    )?;

    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        h.update_u64(1);
        hash_file_contents(&mut h, &index_path, MAX_SAFETENSORS_HEADER_HASH)?;
    } else {
        h.update_u64(0);
    }

    let mut shards: Vec<(String, PathBuf, u64)> = Vec::new();
    let entries = fs::read_dir(model_dir)
        .map_err(|e| CacheError::Io(format!("read_dir {}: {e}", model_dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| CacheError::Io(e.to_string()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            let meta = entry
                .metadata()
                .map_err(|e| CacheError::Io(format!("stat {name}: {e}")))?;
            shards.push((name, entry.path(), meta.len()));
        }
    }
    shards.sort_by(|a, b| a.0.cmp(&b.0));
    h.update_u64(shards.len() as u64);
    for (name, path, len) in shards {
        h.update_str(&name);
        h.update_u64(len);
        hash_safetensors_shard(&mut h, &path, len)?;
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

/// Atomically write a validated [`Lbf16Tiled`] matrix and its [`CacheKey`] to `path`.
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

    let payload_est: usize = FIXED_HEADER_BYTES
        + name_bytes.len()
        + tiled
            .tiles
            .iter()
            .map(|t| 40 + 4 * (LBF16_WORKERS + 1) + t.encoded.compressed_bytes() as usize)
            .sum::<usize>()
        + DIGEST_BYTES;
    let mut buf = Vec::with_capacity(payload_est);

    // Fixed 80-byte header.
    buf.extend_from_slice(&CACHE_MAGIC);
    buf.extend_from_slice(&LBF16_ABI_VERSION.to_le_bytes());
    buf.extend_from_slice(&CACHE_CONTAINER_VERSION.to_le_bytes());
    buf.extend_from_slice(&key.layout.to_tag().to_le_bytes());
    buf.extend_from_slice(&key.checkpoint_fingerprint);
    buf.extend_from_slice(&u64::from(key.rows).to_le_bytes());
    buf.extend_from_slice(&u64::from(key.cols).to_le_bytes());
    buf.extend_from_slice(&u64::from(key.tile_extent).to_le_bytes());
    buf.extend_from_slice(&tile_count.to_le_bytes());
    buf.extend_from_slice(&name_len.to_le_bytes());
    debug_assert_eq!(buf.len(), FIXED_HEADER_BYTES);
    buf.extend_from_slice(name_bytes);

    // Tile records.
    for tile in &tiled.tiles {
        let enc = &tile.encoded;
        buf.extend_from_slice(&u64::from(tile.tile_offset).to_le_bytes());
        buf.extend_from_slice(&u64::from(tile.tile_rows).to_le_bytes());
        buf.extend_from_slice(&u64::from(tile.tile_cols).to_le_bytes());
        buf.extend_from_slice(&enc.rows.to_le_bytes());
        buf.extend_from_slice(&enc.n_esc.to_le_bytes());
        buf.extend_from_slice(&enc.n_esc_raw.to_le_bytes());
        buf.extend_from_slice(&enc.lut);
        buf.extend_from_slice(&enc.e4);
        buf.extend_from_slice(&enc.low);
        for &m in &enc.esc_meta {
            buf.extend_from_slice(&m.to_le_bytes());
        }
        for &d in &enc.esc_data {
            buf.extend_from_slice(&d.to_le_bytes());
        }
    }

    // Trailing SHA-256 over all preceding bytes.
    let mut sha = Sha256::new();
    sha.update(&buf);
    buf.extend_from_slice(&sha.finalize());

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
    let mut f = file.ok_or_else(|| {
        CacheError::Io(format!(
            "failed to allocate unique temp file for {}",
            path.display()
        ))
    })?;
    if let Err(e) = f.write_all(&buf) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(CacheError::Io(format!("write {}: {e}", tmp.display())));
    }
    drop(f);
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

/// Load and strictly validate a cached `*.lbf16` file against `expected`.
///
/// Returns `Ok(None)` solely when `path` does not exist. Any corruption, truncation,
/// oversized file, bad SHA-256, ABI version mismatch, or key mismatch returns `Err(...)`.
// TODO(rusty-bends-overhaul): file length is bounded from expected geometry prior to allocation,
// full-file SHA-256 is verified before accepting any tile payload, and the returned Lbf16Tiled
// passes canonical validate().
pub fn load_tiled(path: &Path, expected: &CacheKey) -> Result<Option<Lbf16Tiled>, CacheError> {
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
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CacheError::Io(format!("read {}: {e}", path.display()))),
    };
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

        let lut = cur.take_array::<LBF16_LUT_BYTES>()?;
        let vec_len = r_usize * (ROW_ELEMS / 2);
        let e4 = cur.take_slice(vec_len)?.to_vec();

        let low = cur.take_slice(vec_len * 2)?.to_vec();

        let mut esc_meta = [0; LBF16_WORKERS + 1];
        for prefix in &mut esc_meta {
            *prefix = cur.take_u32()?;
        }

        let data_words = (n_esc as usize).max(1) * 2;
        let data_bytes = cur.take_slice(data_words * 4)?;
        let mut esc_data = Vec::with_capacity(data_words);
        for chunk in data_bytes.chunks_exact(4) {
            esc_data.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        tiles.push(Lbf16Tile {
            tile_offset,
            tile_rows,
            tile_cols,
            encoded: Lbf16Encoded {
                rows: lbf16_rows,
                e4,
                low,
                lut,
                esc_meta,
                esc_data,
                n_esc,
                n_esc_raw,
            },
        });
    }

    if !cur.is_empty() {
        return Err(CacheError::Corrupt(format!(
            "{} unexpected trailing bytes before digest",
            cur.remaining()
        )));
    }

    let tiled = Lbf16Tiled {
        rows: expected.rows,
        cols: expected.cols,
        tile_extent: expected.tile_extent,
        layout,
        tiles,
    };
    tiled.validate().map_err(CacheError::Corrupt)?;
    Ok(Some(tiled))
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
    if let Some(hit) = load_tiled(path, key)? {
        return Ok((hit, true));
    }
    let tiled = encode().map_err(CacheError::Corrupt)?;
    store_tiled(path, key, &tiled)?;
    Ok((tiled, false))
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
    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], CacheError> {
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
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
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
}

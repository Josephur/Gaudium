//! Zero-copy memory-mapped Safetensors multi-shard reader.
//!
//! Reads either `model.safetensors.index.json` (multi-shard) or a single `model.safetensors`,
//! validates every JSON header and `[begin, end]` byte range strictly, and exposes zero-copy
//! `&[u8]` tensor views.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::os::unix::{fs::MetadataExt, io::AsRawFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::json::{parse_json_bytes, JsonError, JsonValue};

/// Maximum elements decoded per temporary chunk when [`SafetensorsStore::tensor_data`]
/// materializes a lazy tensor into an owned byte buffer (`<= 2 MiB` for BF16, `<= 4 MiB` for F32),
/// avoiding a second full-size allocation alongside the output `Vec<u8>`.
// TODO(rusty-bends-overhaul): lazy tensor materialization checks element/byte overflow, keeps its
// temporary decode chunk <= 4 MiB (or one row when `cols > LAZY_DECODE_CHUNK_ELEMS`), and writes
// every row once into `out`.
pub const LAZY_DECODE_CHUNK_ELEMS: u64 = 1 << 20;

/// Optional lazy row producer for quantised/transformed external containers (e.g. GGUF).
pub trait LazyRows: Send + Sync {
    /// Materialises rows `[r0, r1)` of the `[shape[0], rest]` matrix as row-major BF16.
    fn rows_bf16(&self, r0: u64, r1: u64, out: &mut [u16]);

    /// [`Self::rows_bf16`] that reports a bad row range or output length instead of panicking.
    fn try_rows_bf16(&self, r0: u64, r1: u64, out: &mut [u16]) -> Result<(), String> {
        self.rows_bf16(r0, r1, out);
        Ok(())
    }

    /// The same rows as `f32` (a producer that decodes to `f32` gives its values before any
    /// rounding to BF16; the default widens the BF16 rows).
    fn try_rows_f32(&self, r0: u64, r1: u64, out: &mut [f32]) -> Result<(), String> {
        let mut b = vec![0u16; out.len()];
        self.try_rows_bf16(r0, r1, &mut b)?;
        out.iter_mut()
            .zip(&b)
            .for_each(|(o, &x)| *o = f32::from_bits((x as u32) << 16));
        Ok(())
    }

    /// The tensor's bytes in its registered dtype when they already sit in memory as they are
    /// (e.g. a BF16 tensor in a mapped file); `None` when they have to be produced.
    fn mapped_bytes(&self) -> Option<&[u8]> {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsError {
    Io(String),
    Json(JsonError),
    Malformed(String),
    OutOfRange {
        tensor: String,
        beg: u64,
        end: u64,
        avail: u64,
    },
    NotFound(String),
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "safetensors io error: {m}"),
            Self::Json(e) => write!(f, "safetensors {e}"),
            Self::Malformed(m) => write!(f, "safetensors malformed: {m}"),
            Self::OutOfRange {
                tensor,
                beg,
                end,
                avail,
            } => {
                write!(
                    f,
                    "safetensors offsets [{beg}, {end}) out of range (avail {avail}) for {tensor}"
                )
            }
            Self::NotFound(name) => write!(f, "safetensors tensor not found: {name}"),
        }
    }
}

impl std::error::Error for SafetensorsError {}

impl From<JsonError> for SafetensorsError {
    fn from(e: JsonError) -> Self {
        Self::Json(e)
    }
}

impl From<io::Error> for SafetensorsError {
    fn from(e: io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

/// Which file was read, and as what: its device, inode, length and time of the last change of its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pin {
    path: PathBuf,
    of: [u64; 5],
}

impl Pin {
    fn new(path: &Path, m: &fs::Metadata) -> Self {
        Self { path: path.to_owned(), of: [m.dev(), m.ino(), m.len(), m.mtime() as u64, m.mtime_nsec() as u64] }
    }

    /// Of the file at `path`. Take it before the file is read, so a change while it is read is seen too.
    pub fn of(path: &Path) -> io::Result<Self> {
        Ok(Self::new(path, &fs::metadata(path)?))
    }

    /// An error once `path` names another file, or the same file with other bytes.
    // TODO(rusty-bends-overhaul): a file that was replaced, cut, or written with a new time is never called the same.
    pub fn check(&self) -> Result<(), SafetensorsError> {
        match Self::of(&self.path) {
            Ok(now) if now == *self => Ok(()),
            Ok(_) => Err(SafetensorsError::Io(format!("{} changed after its header was checked", self.path.display()))),
            Err(e) => Err(SafetensorsError::Io(format!("{} after its header was checked: {e}", self.path.display()))),
        }
    }
}

/// Safe RAII wrapper over a read-only POSIX `mmap` shard.
pub struct MappedShard {
    ptr: *const u8,
    len: usize,
    _file: File,
    pin: Pin,
}

// SAFETY: Mapping is immutable (`PROT_READ`, `MAP_PRIVATE`) and outlives any borrowed slice tied to `&Store`.
unsafe impl Send for MappedShard {}
unsafe impl Sync for MappedShard {}

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}
const MADV_SEQUENTIAL: i32 = 2;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;

fn madvise_range(bytes: &[u8], advice: i32) {
    const PAGE: usize = 4096;
    let start = (bytes.as_ptr() as usize) & !(PAGE - 1);
    let end = (bytes.as_ptr() as usize + bytes.len()).next_multiple_of(PAGE);
    if end > start {
        // SAFETY: `madvise` with read-only private mappings only hints page-cache residency and
        // never mutates mapping contents or protection.
        unsafe {
            madvise(start as *mut c_void, end - start, advice);
        }
    }
}

/// Read-ahead hint for a slice of a mapped file about to be read from start to end: the kernel
/// queues the whole (page-rounded) range instead of faulting it in page by page, which is what
/// decides the read rate when the file is not in the page cache. A no-op for other memory.
pub fn advise_willneed(bytes: &[u8]) {
    madvise_range(bytes, MADV_WILLNEED);
}

/// Sequential access hint for streaming a mapped safetensors shard without random-access stalls.
pub fn advise_sequential(bytes: &[u8]) {
    madvise_range(bytes, MADV_SEQUENTIAL);
}

/// Evicts the page-cache pages backing a read-only mapped slice once its bytes have been consumed,
/// keeping host RSS bounded while streaming multi-shard checkpoints (e.g. mixed-bit AutoRound).
pub fn advise_dontneed(bytes: &[u8]) {
    madvise_range(bytes, MADV_DONTNEED);
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

impl MappedShard {
    pub fn open(path: &Path) -> Result<Self, SafetensorsError> {
        let file = File::open(path)
            .map_err(|e| SafetensorsError::Io(format!("{}: {e}", path.display())))?;
        let meta = file
            .metadata()
            .map_err(|e| SafetensorsError::Io(format!("stat {}: {e}", path.display())))?;
        let len = usize::try_from(meta.len()).map_err(|_| {
            SafetensorsError::Malformed(format!("file too large: {}", path.display()))
        })?;
        if len < 8 {
            return Err(SafetensorsError::Malformed(format!(
                "file too small (< 8 bytes): {}",
                path.display()
            )));
        }
        // SAFETY: Valid read-only fd, non-zero len, checked against MAP_FAILED (-1isize).
        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw as isize == -1 {
            return Err(SafetensorsError::Io(format!(
                "mmap failed for {}: {}",
                path.display(),
                io::Error::last_os_error()
            )));
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
            _file: file,
            pin: Pin::new(path, &meta),
        })
    }

    pub fn pin(&self) -> &Pin {
        &self.pin
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` valid read-only bytes for lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MappedShard {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: Matches `mmap` allocation in `MappedShard::open`.
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

#[derive(Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub shard_idx: Option<usize>,
    pub byte_offset: usize,
    pub nbytes: usize,
    pub shard_name: String,
    pub lazy: Option<Arc<dyn LazyRows>>,
}

impl fmt::Debug for TensorMeta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorMeta")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("nbytes", &self.nbytes)
            .field("shard_name", &self.shard_name)
            .field("is_lazy", &self.lazy.is_some())
            .finish()
    }
}

/// Multi-shard zero-copy Safetensors checkpoint store.
pub struct SafetensorsStore {
    dir: PathBuf,
    shards: Vec<MappedShard>,
    tensors: BTreeMap<String, TensorMeta>,
    /// The other files it was made from: the index, or the files of a GGUF model.
    others: Vec<Pin>,
}

/// The weight files that the text of a checkpoint's index names, each once.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn indexed_shards(index: &[u8]) -> Result<Vec<String>, SafetensorsError> {
    let parsed = parse_json_bytes(index)?;
    let wm = parsed
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| SafetensorsError::Malformed("index has no weight_map object".into()))?;
    let mut shard_names = Vec::new();
    for (_, v) in wm {
        let s = v.as_str().ok_or_else(|| {
            SafetensorsError::Malformed("weight_map entry is not a string".into())
        })?;
        if !shard_names.iter().any(|x| x == s) {
            shard_names.push(s.to_owned());
        }
    }
    Ok(shard_names)
}

/// A tensor as the header of its file lists it. Its bytes are `begin..end` behind the header.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
}

/// The tensors of a header, in its order, each inside the `avail` bytes behind it.
#[cfg_attr(feature = "rattle", track_caller)]
fn header(json: &[u8], avail: u64) -> Result<Vec<Entry>, SafetensorsError> {
    #[cfg(feature = "rattle")]
    return crate::both::run(crate::both::Part::SafetensorsHeader, json.len(), || header_in_rust(json, avail).map(Entries), || header_in_rattle(json, avail).map(Entries)).map(|e| e.0);
    #[cfg(not(feature = "rattle"))]
    header_in_rust(json, avail)
}

/// The entries of a header, to be compared.
#[cfg(feature = "rattle")]
#[doc(hidden)]
pub struct Entries(pub Vec<Entry>);

#[cfg(feature = "rattle")]
impl crate::both::SameBits for Entries {
    fn same_bits(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

#[cfg(feature = "rattle")]
#[doc(hidden)]
pub fn header_in_rattle(json: &[u8], avail: u64) -> Result<Vec<Entry>, SafetensorsError> {
    use gaudium_rattle::files::safetensors::{Header, Wrong};
    let header = Header::of(json, avail).map_err(|e| match e {
        Wrong::Json(offset, message) => SafetensorsError::Json(JsonError { offset, message }),
        Wrong::NotAnObject => SafetensorsError::Malformed("header is not a JSON object".into()),
        Wrong::Tensor(name, what) => SafetensorsError::Malformed(format!("{what} {name}")),
        Wrong::Range { name, begin, end } => SafetensorsError::OutOfRange { tensor: name, beg: begin, end, avail },
    })?;
    let entry = |t: gaudium_rattle::files::safetensors::Tensor| Entry { name: t.name.to_owned(), dtype: t.dtype.to_owned(), shape: t.shape.to_vec(), begin: t.begin, end: t.end };
    Ok(header.tensors().map(entry).collect())
}

#[doc(hidden)]
pub fn header_in_rust(json: &[u8], avail: u64) -> Result<Vec<Entry>, SafetensorsError> {
    let header = crate::json::parse_in_rust(json)?;
    let obj = header
        .as_object()
        .ok_or_else(|| SafetensorsError::Malformed("header is not a JSON object".into()))?;
    let mut entries = Vec::with_capacity(obj.len());
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let malformed = |what: &str| SafetensorsError::Malformed(format!("{what} {name}"));
        let array = |key| val.get(key).and_then(JsonValue::as_array);
        let dtype = val.get("dtype").and_then(JsonValue::as_str).ok_or_else(|| malformed("missing dtype for"))?;
        let dims = array("shape").ok_or_else(|| malformed("missing shape for"))?;
        let offsets = array("data_offsets").filter(|a| a.len() == 2).ok_or_else(|| malformed("bad data_offsets for"))?;
        let beg = offsets[0].as_u64().ok_or_else(|| malformed("non-u64 begin offset for"))?;
        let end = offsets[1].as_u64().ok_or_else(|| malformed("non-u64 end offset for"))?;
        if beg > end || end > avail {
            return Err(SafetensorsError::OutOfRange { tensor: name.clone(), beg, end, avail });
        }
        let shape = dims.iter().map(|d| d.as_u64().ok_or_else(|| malformed("bad dim in"))).collect::<Result<_, _>>()?;
        entries.push(Entry { name: name.clone(), dtype: dtype.to_owned(), shape, begin: beg, end });
    }
    Ok(entries)
}

impl SafetensorsStore {
    #[cfg_attr(feature = "rattle", track_caller)]
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        Self::open_stems(dir.as_ref(), &["model", "consolidated"])
    }

    /// A pipeline component uses the same index and shard format with its own stem.
    #[cfg_attr(feature = "rattle", track_caller)]
    pub fn open_component(dir: &Path, stem: &str) -> Result<Self, SafetensorsError> {
        // TODO(rusty-bends-overhaul): a component stem names a file in this directory only.
        if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            return Err(SafetensorsError::Io("invalid component stem".into()));
        }
        Self::open_stems(dir, &[stem])
    }

    #[cfg_attr(feature = "rattle", track_caller)]
    fn open_stems(dir: &Path, stems: &[&str]) -> Result<Self, SafetensorsError> {
        let dir = dir.to_path_buf();
        let mut store = Self {
            dir: dir.clone(),
            shards: Vec::new(),
            tensors: BTreeMap::new(),
            others: Vec::new(),
        };
        let index_path = stems.iter()
            .map(|stem| dir.join(format!("{stem}.safetensors.index.json")))
            .find(|p| p.is_file());
        if let Some(index_path) = index_path {
            store.others.push(Pin::of(&index_path)?);
            let raw = fs::read(&index_path)?;
            let shard_names = indexed_shards(&raw)?;
            for s in shard_names {
                store.load_shard(&s)?;
            }
        } else {
            let name = stems.iter().map(|stem| format!("{stem}.safetensors"))
                .find(|name| dir.join(name).is_file())
                .unwrap_or_else(|| format!("{}.safetensors", stems[0]));
            store.load_shard(&name)?;
        }
        Ok(store)
    }

    /// Opens one safetensors file that is not part of a checkpoint's index (a drafter's own file
    /// beside the model's).
    #[cfg_attr(feature = "rattle", track_caller)]
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, SafetensorsError> {
        let path = path.as_ref();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| SafetensorsError::Io(format!("not a file name: {}", path.display())))?
            .to_string();
        let mut store = Self {
            dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
            shards: Vec::new(),
            tensors: BTreeMap::new(),
            others: Vec::new(),
        };
        store.load_shard(&name)?;
        Ok(store)
    }

    /// Creates an empty store for programmatic / GGUF lazy tensor population.
    pub fn empty() -> Self {
        Self {
            dir: PathBuf::new(),
            shards: Vec::new(),
            tensors: BTreeMap::new(),
            others: Vec::new(),
        }
    }

    pub fn add_lazy(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<u64>,
        lazy: Arc<dyn LazyRows>,
    ) {
        self.tensors.insert(
            name,
            TensorMeta {
                dtype,
                shape,
                shard_idx: None,
                byte_offset: 0,
                nbytes: 0,
                shard_name: String::new(),
                lazy: Some(lazy),
            },
        );
    }

    #[cfg_attr(feature = "rattle", track_caller)]
    fn load_shard(&mut self, file_name: &str) -> Result<(), SafetensorsError> {
        let path = self.dir.join(file_name);
        let mapped = MappedShard::open(&path)?;
        let bytes = mapped.as_bytes();
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let avail_after_len = (bytes.len() - 8) as u64;
        if hdr_len > avail_after_len {
            return Err(SafetensorsError::Malformed(format!(
                "bad header length {hdr_len} > {avail_after_len} in {}",
                path.display()
            )));
        }
        let data0 = 8usize + (hdr_len as usize);
        let avail = (bytes.len() - data0) as u64;
        let entries = header(&bytes[8..data0], avail)?;
        let shard_idx = self.shards.len();
        for t in entries {
            self.tensors.insert(
                t.name,
                TensorMeta {
                    dtype: t.dtype,
                    shape: t.shape,
                    shard_idx: Some(shard_idx),
                    byte_offset: data0 + (t.begin as usize),
                    nbytes: (t.end - t.begin) as usize,
                    shard_name: file_name.to_owned(),
                    lazy: None,
                },
            );
        }
        self.shards.push(mapped);
        Ok(())
    }

    /// Another file whose bytes this store gives out ([`Self::add_lazy`]).
    pub fn made_from(&mut self, file: &Pin) {
        if !self.others.contains(file) {
            self.others.push(file.clone());
        }
    }

    /// An error once a file of this store is not what it was when its header was checked. A load asks before it
    /// copies the first tensor: it opens the store ahead of the card, and may have waited for that long.
    // TODO(rusty-bends-overhaul): what a load copies comes from the files whose headers were checked.
    pub fn unchanged(&self) -> Result<(), SafetensorsError> {
        self.others.iter().chain(self.shards.iter().map(MappedShard::pin)).try_for_each(Pin::check)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Mapped tensor headers in name order, without reading any payload.
    pub fn metadata(&self) -> impl Iterator<Item = (&str, &TensorMeta)> {
        self.tensors.iter().map(|(name, tensor)| (name.as_str(), tensor))
    }

    /// Sum of declared tensor bytes. File padding and index bytes are excluded.
    // TODO(rusty-bends-overhaul): the sum is exact or rejected before usize overflow.
    pub fn total_tensor_bytes(&self) -> Option<usize> {
        self.tensors.values().try_fold(0usize, |n, tensor| n.checked_add(tensor.nbytes))
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn find(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn get(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        self.find(name)
            .ok_or_else(|| SafetensorsError::NotFound(name.to_owned()))
    }

    /// The tensor's bytes in its dtype: borrowed from the mapping for a mapped tensor or a lazy
    /// one whose bytes are in memory as they are, else produced by its [`LazyRows`] (BF16 or
    /// F32 lazy tensors) into an owned buffer.
    pub fn tensor_data(&self, name: &str) -> Result<Cow<'_, [u8]>, SafetensorsError> {
        let meta = self.get(name)?;
        let Some(lazy) = &meta.lazy else {
            return Ok(Cow::Borrowed(self.tensor_bytes(name)?.unwrap_or(&[])));
        };
        if let Some(b) = lazy.mapped_bytes() {
            return Ok(Cow::Borrowed(b));
        }
        let fail = |e: String| SafetensorsError::Malformed(format!("{name}: {e}"));
        let rows = meta.shape.first().copied().unwrap_or(1);
        let n: u64 = meta
            .shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| fail("tensor element count overflow".into()))?;
        let cols = if rows > 0 { n / rows } else { 0 };
        let chunk_rows = if cols == 0 {
            1
        } else {
            (LAZY_DECODE_CHUNK_ELEMS / cols).clamp(1, rows.max(1))
        };
        let chunk_elems = usize::try_from(
            chunk_rows
                .checked_mul(cols)
                .ok_or_else(|| fail("decode chunk overflow".into()))?,
        )
        .map_err(|_| fail("decode chunk overflow".into()))?;
        match meta.dtype.as_str() {
            "BF16" => {
                let byte_len = usize::try_from(
                    n.checked_mul(2)
                        .ok_or_else(|| fail("tensor size overflow".into()))?,
                )
                .map_err(|_| fail("tensor size overflow".into()))?;
                let mut out = Vec::with_capacity(byte_len);
                let mut chunk = vec![0u16; chunk_elems];
                let mut r0 = 0u64;
                while r0 < rows {
                    let r1 = r0.saturating_add(chunk_rows).min(rows);
                    let elems = ((r1 - r0) * cols) as usize;
                    lazy.try_rows_bf16(r0, r1, &mut chunk[..elems]).map_err(fail)?;
                    for &w in &chunk[..elems] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                    r0 = r1;
                }
                Ok(Cow::Owned(out))
            }
            "F32" => {
                let byte_len = usize::try_from(
                    n.checked_mul(4)
                        .ok_or_else(|| fail("tensor size overflow".into()))?,
                )
                .map_err(|_| fail("tensor size overflow".into()))?;
                let mut out = Vec::with_capacity(byte_len);
                let mut chunk = vec![0f32; chunk_elems];
                let mut r0 = 0u64;
                while r0 < rows {
                    let r1 = r0.saturating_add(chunk_rows).min(rows);
                    let elems = ((r1 - r0) * cols) as usize;
                    lazy.try_rows_f32(r0, r1, &mut chunk[..elems]).map_err(fail)?;
                    for &w in &chunk[..elems] {
                        out.extend_from_slice(&w.to_le_bytes());
                    }
                    r0 = r1;
                }
                Ok(Cow::Owned(out))
            }
            other => Err(SafetensorsError::Malformed(format!(
                "{name}: lazy tensor of dtype {other} cannot be produced"
            ))),
        }
    }

    /// Returns the zero-copy byte slice of a mapped tensor (`None` for lazy tensors).
    pub fn tensor_bytes(&self, name: &str) -> Result<Option<&[u8]>, SafetensorsError> {
        let meta = self.get(name)?;
        let Some(idx) = meta.shard_idx else {
            return Ok(None);
        };
        let shard = &self.shards[idx];
        Ok(Some(
            &shard.as_bytes()[meta.byte_offset..meta.byte_offset + meta.nbytes],
        ))
    }

    /// Streams a mapped tensor's bytes with sequential read-ahead and drops its pages from the
    /// host page cache as soon as `f` finishes, bounding RSS during multi-shard weight packing.
    pub fn stream_tensor_bytes<T>(
        &self,
        name: &str,
        f: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        let bytes = self
            .tensor_bytes(name)
            .map_err(|e| format!("read '{name}': {e}"))?
            .ok_or_else(|| format!("tensor '{name}' is not backed by a mapped safetensors shard"))?;
        advise_sequential(bytes);
        let res = f(bytes);
        advise_dontneed(bytes);
        res
    }

    /// Hints the kernel that all pages of mapped shard `shard_idx` may be released from host RAM.
    pub fn drop_shard_cache(&self, shard_idx: usize) {
        if let Some(shard) = self.shards.get(shard_idx) {
            advise_dontneed(shard.as_bytes());
        }
    }

    /// Number of mapped safetensors shards opened in this store.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn header_totals_are_exact_or_rejected_without_accessing_payloads() {
        let mut store = SafetensorsStore::empty();
        let header = |nbytes| TensorMeta {
            dtype: "U8".into(),
            shape: vec![nbytes as u64],
            shard_idx: None,
            byte_offset: 0,
            nbytes,
            shard_name: String::new(),
            lazy: None,
        };
        assert_eq!(store.total_tensor_bytes(), Some(0));
        store.tensors.insert("z".into(), header(usize::MAX));
        assert_eq!(store.total_tensor_bytes(), Some(usize::MAX));
        store.tensors.insert("a".into(), header(1));
        assert_eq!(store.total_tensor_bytes(), None);
        assert_eq!(store.metadata().map(|(name, _)| name).collect::<Vec<_>>(), ["a", "z"]);
    }

    fn make_safetensors_bytes(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let hb = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        out.extend_from_slice(payload);
        out
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("gaudium_st_{tag}_{nanos}"));
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn reads_multi_shard_safetensors_and_validates_bounds() {
        let dir = temp_dir("multi");
        let idx_json =
            r#"{"weight_map":{"a.weight":"s1.safetensors","b.weight":"s2.safetensors"}}"#;
        fs::write(dir.join("model.safetensors.index.json"), idx_json).unwrap();

        let s1 = make_safetensors_bytes(
            r#"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#,
            &[1, 2, 3, 4, 5, 6, 7, 8],
        );
        let s2 = make_safetensors_bytes(
            r#"{"b.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &42.0f32.to_le_bytes(),
        );
        fs::write(dir.join("s1.safetensors"), s1).unwrap();
        fs::write(dir.join("s2.safetensors"), s2).unwrap();

        let store = SafetensorsStore::open(&dir).unwrap();
        assert_eq!(store.len(), 2);
        assert_eq!(store.names(), vec!["a.weight", "b.weight"]);
        let a = store.get("a.weight").unwrap();
        assert_eq!(a.dtype, "BF16");
        assert_eq!(a.shape, vec![2, 2]);
        assert_eq!(
            store.tensor_bytes("a.weight").unwrap().unwrap(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );
        let b_bytes = store.tensor_bytes("b.weight").unwrap().unwrap();
        assert_eq!(f32::from_le_bytes(b_bytes.try_into().unwrap()), 42.0);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// What a file can become between the check of its header and the load: rewritten in place, cut, replaced, gone.
    #[test]
    fn a_file_that_changed_after_its_header_was_checked_is_noticed() {
        let dir = temp_dir("pin");
        let shard = |x: u8| make_safetensors_bytes(r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#, &[x; 4]);
        let (a, index) = (dir.join("a.safetensors"), dir.join("model.safetensors.index.json"));
        let changes: [(&str, &dyn Fn()); 6] = [
            ("rewritten", &|| fs::write(&a, shard(2)).unwrap()),
            ("cut", &|| fs::OpenOptions::new().write(true).open(&a).unwrap().set_len(20).unwrap()),
            ("replaced", &|| {
                // the same bytes and the same time in another file
                let time = fs::metadata(&a).unwrap().modified().unwrap();
                fs::write(dir.join("new"), shard(1)).unwrap();
                File::options().write(true).open(dir.join("new")).unwrap().set_modified(time).unwrap();
                fs::rename(dir.join("new"), &a).unwrap();
            }),
            ("gone", &|| fs::remove_file(&a).unwrap()),
            ("other index", &|| fs::write(&index, r#"{"weight_map":{}}"#).unwrap()),
            ("read again", &|| drop(fs::read(&a).unwrap())),
        ];
        for (what, change) in changes {
            fs::write(&a, shard(1)).unwrap();
            fs::write(&index, r#"{"weight_map":{"a":"a.safetensors"}}"#).unwrap();
            let store = SafetensorsStore::open(&dir).unwrap();
            store.unchanged().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(10));
            change();
            assert_eq!(store.unchanged().is_err(), what != "read again", "{what}");
        }
        let mut made = SafetensorsStore::empty();
        fs::write(&a, shard(1)).unwrap();
        let pin = Pin::of(&a).unwrap();
        made.made_from(&pin);
        made.made_from(&pin);
        assert_eq!(made.others.len(), 1);
        fs::remove_file(&a).unwrap();
        assert!(made.unchanged().unwrap_err().to_string().contains("after its header was checked"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_out_of_range_tensor_offsets() {
        let dir = temp_dir("oob");
        let bad = make_safetensors_bytes(
            r#"{"bad.weight":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]}}"#,
            &[0u8; 4], // only 4 bytes available!
        );
        fs::write(dir.join("model.safetensors"), bad).unwrap();
        let err = SafetensorsStore::open(&dir).err().unwrap();
        assert!(matches!(err, SafetensorsError::OutOfRange { .. }));
        fs::remove_dir_all(&dir).unwrap();
    }
}

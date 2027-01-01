//! Mapped single-file (`GgufFile`) and multi-shard (`Gguf`) checkpoint containers plus tensor
//! metadata (`TensorInfo`) and directory/split discovery helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::safetensors::MappedShard;
use crate::decisions as v;

use super::cursor::parse;
use super::dequant;
use super::types::GgmlType;
use super::values::{ArrayView, Stored, Value};
use super::{err, GgufError};

/// One tensor of the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: `dims[0]` is the innermost (contiguous) axis.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset from the start of its shard's data section, as stored.
    pub offset: u64,
    /// Bytes of tensor data.
    pub nbytes: u64,
    /// Elements (product of the dims).
    pub n_elems: u64,
    /// Index of the shard (file) that holds it.
    pub shard: usize,
    /// Offset of its first byte in its shard's mapping.
    pub(super) abs: u64,
}

impl TensorInfo {
    /// Elements per row (`dims[0]`).
    pub fn row_len(&self) -> u64 {
        self.dims[0]
    }
    /// Rows: every axis but the innermost, flattened.
    pub fn rows(&self) -> u64 {
        self.n_elems / self.dims[0]
    }
    /// Bytes per row.
    pub fn row_bytes(&self) -> u64 {
        let ti = self.ty.info();
        v::gg_nbytes(self.dims[0], ti.block_weights, ti.block_bytes)
    }
    /// The shape in row-major order (outermost first), as safetensors lists it: GGUF dims
    /// reversed. The bytes are the same; nothing is transposed.
    pub fn shape_row_major(&self) -> Vec<u64> {
        self.dims.iter().rev().copied().collect()
    }
}

/// One mapped GGUF file.
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    /// Offset of the data section in the file.
    pub data_start: u64,
    map: MappedShard,
    kvs: Vec<(String, Stored)>,
    tensors: Vec<TensorInfo>,
}

impl GgufFile {
    /// Maps and parses one GGUF file.
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let name = path.display().to_string();
        let map = MappedShard::open(path).map_err(|e| err(&name, e.to_string()))?;
        let (version, alignment, data_start, kvs, tensors) = parse(map.as_bytes(), &name)?;
        Ok(Self {
            path: path.to_path_buf(),
            version,
            alignment,
            data_start,
            map,
            kvs,
            tensors,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        self.map.as_bytes()
    }

    pub(crate) fn pin(&self) -> &crate::safetensors::Pin {
        self.map.pin()
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Keys in file order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.kvs.iter().map(|(k, _)| k.as_str())
    }

    pub fn kv(&self, key: &str) -> Option<Value<'_>> {
        let (_, s) = self.kvs.iter().find(|(k, _)| k == key)?;
        Some(self.value(s))
    }

    fn value(&self, s: &Stored) -> Value<'_> {
        let b = self.bytes();
        match *s {
            Stored::U64(u, t) => Value::UInt(u, t),
            Stored::I64(i, t) => Value::Int(i, t),
            Stored::F64(f, t) => Value::Float(f, t),
            Stored::Bool(x) => Value::Bool(x),
            // checked as UTF-8 when the file was opened
            Stored::Str(sp) => {
                Value::Str(std::str::from_utf8(&b[sp.start..sp.start + sp.len]).unwrap_or(""))
            }
            Stored::Array { elem, count, body } => Value::Array(ArrayView {
                elem,
                count,
                body: &b[body.start..body.start + body.len],
            }),
        }
    }

    fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv(key).and_then(|v| v.as_u64())
    }
}

/// `<stem>-00002-of-00003.gguf` -> (stem, 2, 3). Read on the name's bytes, so a name whose
/// last 20 bytes cut a multi-byte character is an ordinary unsplit file, never a panic.
pub(super) fn split_name(path: &Path) -> Option<(String, u32, u32)> {
    let s = path.to_str()?;
    let b = s.as_bytes();
    let tail = b.get(b.len().checked_sub(20)?..)?; // -NNNNN-of-NNNNN.gguf
    if tail[0] != b'-' || &tail[6..10] != b"-of-" || &tail[15..] != b".gguf" {
        return None;
    }
    let number = |d: &[u8]| -> Option<u32> {
        if !d.iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(d).ok()?.parse().ok()
    };
    let no = number(&tail[1..6])?;
    let count = number(&tail[10..15])?;
    // every byte of the tail is ASCII now, so the stem ends on a character boundary
    Some((s.get(..s.len() - 20)?.to_owned(), no, count))
}

fn is_gguf_name(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gguf")
}

/// True when `path` is a `.gguf` file, or a directory holding at least one and no
/// `config.json` (a checkpoint directory with a config is read as safetensors).
pub fn looks_like_gguf(path: &Path) -> bool {
    if path.is_dir() {
        if path.join("config.json").is_file() {
            return false;
        }
        list_gguf(path).map(|l| !l.is_empty()).unwrap_or(false)
    } else {
        is_gguf_name(path) && path.is_file()
    }
}

pub(super) fn list_gguf(dir: &Path) -> Result<Vec<PathBuf>, GgufError> {
    let rd = fs::read_dir(dir).map_err(|e| err(&dir.display().to_string(), e.to_string()))?;
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_gguf_name(p))
        .collect();
    out.sort();
    Ok(out)
}

/// A file that holds only a model's next-token-prediction (MTP) blocks: its architecture
/// declares `nextn_predict_layers` and it has no tensor of the first trunk block (a converter
/// writes the head of a model into a file of its own this way).
fn head_only(f: &GgufFile) -> bool {
    let arch = f
        .kv("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let heads = f
        .kv(&format!("{arch}.nextn_predict_layers"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    heads > 0 && !f.tensors.iter().any(|t| t.name.starts_with("blk.0."))
}

/// A model: one GGUF file or every shard of a split model.
pub struct Gguf {
    /// What was opened (a file or a directory).
    pub source: PathBuf,
    /// The model's shards in split order (one entry for an unsplit file).
    pub files: Vec<GgufFile>,
    /// Other GGUF files of a directory that are not part of the model: projector files
    /// (`general.architecture` `clip`, or `general.type` `mmproj`), block-drafter files
    /// (`general.architecture` `dflash`) and files of MTP blocks only, which a model's loader
    /// finds beside it. Not opened.
    pub side_files: Vec<PathBuf>,
    by_name: BTreeMap<String, (usize, usize)>,
}

impl fmt::Debug for Gguf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gguf")
            .field("source", &self.source)
            .field("shards", &self.files.len())
            .field("tensors", &self.by_name.len())
            .finish()
    }
}

impl Gguf {
    /// Opens a `.gguf` file (a shard of a split finds its siblings) or a directory of them.
    /// In a directory the companion files (projectors, block drafters) are set aside; more than
    /// one other model is refused.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref();
        let where_ = path.display().to_string();
        let mut files = Vec::new();
        let mut side_files = Vec::new();
        if path.is_dir() {
            let cand = list_gguf(path)?;
            if cand.is_empty() {
                return Err(err(&where_, "no .gguf file in the directory"));
            }
            for c in cand {
                let f = GgufFile::open(&c)?;
                let arch = f
                    .kv("general.architecture")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let ty = f.kv("general.type").and_then(|v| v.as_str()).unwrap_or("");
                if arch == "clip" || ty == "mmproj" || arch == "dflash" || head_only(&f) {
                    side_files.push(c);
                } else {
                    files.push(f);
                }
            }
            if files.is_empty() {
                return Err(err(
                    &where_,
                    "holds only companion files (projectors, drafters, MTP heads), no model",
                ));
            }
        } else if let Some((stem, _, count)) = split_name(path) {
            // TODO(proof #1217): a split filename with count == 0 is refused before the loop,
            // and `files` is nonempty before shard 0 is read.
            if count == 0 {
                return Err(err(&where_, "split filename declares 0 shards"));
            }
            for k in 1..=count {
                files.push(GgufFile::open(Path::new(&format!(
                    "{stem}-{k:05}-of-{count:05}.gguf"
                )))?);
            }
        } else {
            files.push(GgufFile::open(path)?);
        }

        files.sort_by_key(|f| f.get_u64("split.no").unwrap_or(0));
        let Some(first) = files.first() else {
            return Err(err(&where_, "no GGUF shard opened"));
        };
        let count = first.get_u64("split.count").unwrap_or(0);
        if count == 0 {
            if files.len() > 1 {
                return Err(err(
                    &where_,
                    format!(
                        "holds {} unrelated models ({}, {}): name one file",
                        files.len(),
                        files[0].path.display(),
                        files[1].path.display()
                    ),
                ));
            }
        } else {
            if !v::gg_split_complete(files.len() as u64, count) {
                return Err(err(
                    &where_,
                    format!("{} of {count} shards present", files.len()),
                ));
            }
            for (k, f) in files.iter().enumerate() {
                let no = f.get_u64("split.no").unwrap_or(u64::MAX);
                let c = f.get_u64("split.count").unwrap_or(0);
                if !v::gg_shard_in_set(no, c, k as u64, count) {
                    return Err(err(
                        &f.path.display().to_string(),
                        "split.no / split.count do not form one set with the other shards",
                    ));
                }
            }
        }
        let mut by_name = BTreeMap::new();
        let mut total: u64 = 0;
        for (fi, f) in files.iter_mut().enumerate() {
            for (ti, t) in f.tensors.iter_mut().enumerate() {
                t.shard = fi;
                if by_name.insert(t.name.clone(), (fi, ti)).is_some() {
                    return Err(err(
                        &f.path.display().to_string(),
                        format!("tensor {} appears twice", t.name),
                    ));
                }
            }
            total = v::gg_count_add(total, f.tensors.len() as u64)
                .ok_or_else(|| err(&where_, "split tensor count overflow"))?;
        }
        // whether the shards' total may be used, given what the first shard declares, is the
        // verified rule's (`gg_split_total_ok`): a split model's first shard must declare it
        let raw = files[0].kv("split.tensors.count");
        let declared = raw.and_then(|v| v.as_u64());
        if !v::gg_split_total_ok(count, declared.is_some(), declared.unwrap_or(0), total) {
            // the message only: the rule above has already refused, and a key that is not a
            // tensor count (a negative or non-integer value) counts as no declared count
            let msg = match (declared, raw) {
                (Some(want), _) => format!("split.tensors.count is {want}, the shards hold {total}"),
                (None, Some(_)) => format!(
                    "the first shard's split.tensors.count is not a tensor count, the shards hold {total}"
                ),
                (None, None) => {
                    format!("the first shard has no split.tensors.count, the shards hold {total}")
                }
            };
            return Err(err(&where_, msg));
        }
        Ok(Self {
            source: path.to_path_buf(),
            files,
            side_files,
            by_name,
        })
    }

    /// Metadata of the model (shard 0).
    pub fn kv(&self, key: &str) -> Option<Value<'_>> {
        self.files[0].kv(key)
    }
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.files[0].keys()
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv(key)?.as_str()
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv(key)?.as_u64()
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.kv(key)?.as_f64()
    }
    /// `general.architecture` (empty when missing).
    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("")
    }
    /// `<arch>.<suffix>`, the per-architecture hyper-parameter keys.
    pub fn arch_kv(&self, suffix: &str) -> Option<Value<'_>> {
        self.kv(&format!("{}.{suffix}", self.arch()))
    }

    /// The positions the file asks for past the context its model was trained on
    /// (`<arch>.rope.scaling.*`), as fields of a `config.json` rotary object; empty for the
    /// model's own. The model description refuses a form it has no positions for.
    pub(crate) fn rope_scaling_fields(&self) -> String {
        let kind = match self.arch_kv("rope.scaling.type").and_then(|v| v.as_str()) {
            None | Some("" | "none") => return String::new(),
            Some(k) => k,
        };
        let mut out = format!("\"rope_type\":\"{}\"", kind.escape_default());
        for (key, field) in [
            ("rope.scaling.factor", "factor"),
            ("rope.scaling.attn_factor", "attention_factor"),
            ("rope.scaling.yarn_beta_fast", "beta_fast"),
            ("rope.scaling.yarn_beta_slow", "beta_slow"),
        ] {
            if let Some(x) = self
                .arch_kv(key)
                .and_then(|v| v.as_f64())
                .filter(|x| x.is_finite() && *x > 0.0)
            {
                // (an f32 written as the shortest decimal that gives it back)
                out.push_str(&format!(",\"{field}\":{}", x as f32));
            }
        }
        if let Some(n) = self
            .arch_kv("rope.scaling.original_context_length")
            .and_then(|v| v.as_u64())
        {
            out.push_str(&format!(",\"original_max_position_embeddings\":{n}"));
        }
        out
    }

    /// All tensors, shard by shard in file order.
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.files.iter().flat_map(|f| f.tensors.iter())
    }
    pub fn tensor_count(&self) -> usize {
        self.by_name.len()
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        let &(f, t) = self.by_name.get(name)?;
        Some(&self.files[f].tensors[t])
    }
    pub fn get(&self, name: &str) -> Result<&TensorInfo, GgufError> {
        self.tensor(name).ok_or_else(|| {
            err(
                &self.source.display().to_string(),
                format!("tensor not found: {name}"),
            )
        })
    }
    /// The stored bytes of a tensor (its range was checked when the file was opened).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        let b = self.files[t.shard].bytes();
        &b[t.abs as usize..v::gg_pos_add(t.abs, t.nbytes) as usize]
    }
    /// A small F32 tensor (e.g. an NVFP4 per-expert `.scale`) as values.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let t = self.get(name)?;
        let mut out = vec![0f32; t.n_elems as usize];
        dequant::rows_f32(self, t, 0, t.rows(), &mut out)?;
        Ok(out)
    }
}

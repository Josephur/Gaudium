//! A checkpoint's folder with edited weights in it.
//!
//! A Direct load reads its weights by the names of the checkpoint. An edited load is given another
//! folder: links to every file of the checkpoint, one more weight file with the edited tensors, and
//! an index that names it for them. No family knows of the edits, and whatever is kept for a
//! checkpoint (saved prompts, converted weights) is kept apart, as it goes by the folder's files.
use super::{Edit, Patch, Selection};
use crate::engine::fp8_pack::default_fp8_dir;
use crate::engine::EngineConfig;
use crate::json::quote_json;
use crate::safetensors::SafetensorsStore;
use crate::synapse::recipe_cache::Sha256;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

const PREFIX: &str = "gaudium-edited-";
const LOCK: &str = "in-use";
const INDEX: &str = "model.safetensors.index.json";
/// Matrices that are edited at a time.
const AHEAD: usize = 8;

/// The patches of a load, in the order they apply, each with its strength.
pub type Edits = Vec<(Arc<Patch>, f64)>;

/// The patches of a load with the `--weight-patch` file `base` that runs with `chosen` of the
/// `--allow-runtime-patch` files `live`.
pub fn edits_of(base: Option<Arc<Patch>>, live: &[Arc<Patch>], chosen: &Selection) -> Result<Edits, String> {
    let mut all: Edits = base.into_iter().map(|p| (p, 1.)).collect();
    if let Some(name) = chosen.name.as_ref().filter(|_| chosen.strength != 0.) {
        let found = live.iter().find(|p| &p.name == name);
        all.push((found.ok_or_else(|| format!("unknown live patch '{name}'"))?.clone(), chosen.strength));
    }
    Ok(all)
}

/// Whether `model_dir` is the folder of a [`View`]. What such a load converts is not worth keeping.
pub fn is_edited(model_dir: &Path) -> bool {
    model_dir.parent().and_then(Path::file_name).and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(PREFIX))
}

/// The folder of an edited checkpoint. It is gone with this value.
#[derive(Debug)]
pub struct View {
    root: PathBuf,
    dir: PathBuf,
    /// The checkpoint and the digest of the edits.
    of: (PathBuf, String),
    /// The folder is this process's while the lock is held.
    _lock: File,
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// One matrix of an edited tensor: its bytes in the checkpoint and what is done to them.
struct Matrix<'a> {
    tensor: &'a str,
    at: usize,
    shape: &'a [u64],
    bytes: &'a [u8],
    edits: &'a [(&'a Edit, f64)],
}

impl Matrix<'_> {
    fn made(&self) -> Result<Vec<u8>, String> {
        let mut out = self.bytes.to_vec();
        for (e, dose) in self.edits.iter().filter(|(e, _)| e.takes(self.at)) {
            e.edit(&mut out, self.shape, *dose).map_err(|e| format!("{}: {e}", self.tensor))?;
        }
        Ok(out)
    }
}

/// The edits of every tensor of `store` that `edits` name.
// TODO(rusty-bends-overhaul): every name of a patch is one BF16 tensor of the checkpoint, or the
// patch is refused.
fn by_tensor<'e>(store: &SafetensorsStore, prefix: &str, layers: usize, edits: &'e Edits) -> Result<BTreeMap<String, Vec<(&'e Edit, f64)>>, String> {
    let mut all = BTreeMap::<String, Vec<_>>::new();
    for (patch, dose) in edits {
        let named = patch.resolve(prefix, layers).map_err(|e| format!("weight patch '{}': {e}", patch.name))?;
        for (name, list) in named {
            let full = [format!("{prefix}{name}"), name.clone()].into_iter().find(|n| store.find(n).is_some());
            let full = full.ok_or_else(|| format!("weight patch '{}': the checkpoint has no tensor '{name}'", patch.name))?;
            let t = store.get(&full).map_err(|e| e.to_string())?;
            if t.dtype != "BF16" || t.shard_idx.is_none() {
                return Err(format!("weight patch '{}': {full} is stored as {}; only BF16 tensors can be edited", patch.name, t.dtype));
            }
            let stack = stacked(&t.shape).0;
            for e in &list {
                e.check(stack, matrix_of(&t.shape)).map_err(|e| format!("weight patch '{}': {full}: {e}", patch.name))?;
            }
            all.entry(full).or_default().extend(list.into_iter().map(|e| (e, *dose)));
        }
    }
    Ok(all)
}

/// How many matrices a tensor of `shape` holds, and whether it is a stack of them.
fn stacked(shape: &[u64]) -> (Option<usize>, usize) {
    let lead = shape.len().saturating_sub(2);
    let n = shape[..lead].iter().product::<u64>() as usize;
    ((lead > 0).then_some(n), n)
}

fn matrix_of(shape: &[u64]) -> &[u64] {
    &shape[shape.len().saturating_sub(2)..]
}

/// The checkpoint in `model` and its description, for the names of a patch.
fn open(model: &Path) -> Result<(SafetensorsStore, String, usize), String> {
    if crate::gguf::looks_like_gguf(model) {
        return Err("weight patches need a Safetensors checkpoint".into());
    }
    let spec = crate::engine::model_spec(model)?;
    let store = SafetensorsStore::open(model).map_err(|e| format!("open checkpoint: {e}"))?;
    Ok((store, spec.text_prefix, spec.n_layers as usize))
}

/// Refuses a patch that names what the checkpoint in `model` does not have, or not in BF16.
pub fn check(model: &Path, patch: &Arc<Patch>) -> Result<(), String> {
    let (store, prefix, layers) = open(model)?;
    by_tensor(&store, &prefix, layers, &vec![(patch.clone(), 1.)]).map(drop)
}

impl View {
    /// Whether this is the checkpoint in `model` with `edits`.
    pub fn is(&self, model: &Path, edits: &Edits) -> bool {
        std::path::absolute(model).is_ok_and(|m| m == self.of.0) && digest(edits) == self.of.1
    }

    /// The checkpoint in `model` with `edits`, in a new folder in `place`. `None` without edits.
    /// The checkpoint is only read.
    // TODO(rusty-bends-overhaul): the edits start from the checkpoint's own bytes every time, a
    // tensor nobody names is the checkpoint's, and two different lists of edits give two names.
    pub fn new(model: &Path, edits: &Edits, place: &Path) -> Result<Option<Self>, String> {
        if edits.is_empty() {
            return Ok(None);
        }
        let model = std::path::absolute(model).map_err(|e| format!("{}: {e}", model.display()))?;
        let (store, prefix, layers) = open(&model)?;
        let tensors = by_tensor(&store, &prefix, layers, edits)?;
        clear_left(place);
        let digest = digest(edits);
        let need: u64 = tensors.keys().filter_map(|n| store.find(n)).map(|t| t.nbytes as u64).sum();
        fs::create_dir_all(place).map_err(|e| format!("{}: {e}", place.display()))?;
        room(need, crate::prompt_store::free_bytes(place)?).map_err(|e| format!("the edited weights do not fit into {}: {e}", place.display()))?;
        let made = Self::folder(&model, place, digest.clone()).map_err(|e| format!("a folder for the edited weights in {}: {e}", place.display()))?;
        let name = format!("edited-{digest}.safetensors");
        let file = made.dir.join(&name);
        let failed = |e: std::io::Error| format!("write the edited weights to {}: {e}", file.display());
        let mut out = File::create_new(&file).map_err(failed)?;
        write(&mut out, &store, &tensors).map_err(|e| e.unwrap_or_else(failed))?;
        // (the same edits are the same checkpoint in every run)
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1);
        out.set_modified(time).map_err(failed)?;
        let index = File::create_new(made.dir.join(INDEX)).and_then(|mut f| {
            f.write_all(index(&store, &tensors, &name).as_bytes())?;
            f.set_modified(time)
        });
        index.map_err(failed)?;
        Ok(Some(made))
    }

    /// A folder with links to everything in `model` but its index.
    fn folder(model: &Path, place: &Path, digest: String) -> std::io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::path::absolute(place)?.join(format!("{PREFIX}{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&root)?;
        let lock = File::create_new(root.join(LOCK));
        let lock = lock.and_then(|f| f.try_lock().map(|()| f).map_err(std::io::Error::from));
        let lock = lock.inspect_err(|_| drop(fs::remove_dir_all(&root)))?;
        let dir = root.join(model.file_name().unwrap_or("model".as_ref()));
        let made = Self { root, dir, of: (model.into(), digest), _lock: lock };
        fs::create_dir(&made.dir)?;
        for entry in fs::read_dir(model)? {
            let name = entry?.file_name();
            if name != INDEX {
                std::os::unix::fs::symlink(model.join(&name), made.dir.join(&name))?;
            }
        }
        // (the tables beside the checkpoint are for the edited one too)
        let beside = default_fp8_dir(model);
        if beside.is_dir() {
            std::os::unix::fs::symlink(beside, default_fp8_dir(&made.dir))?;
        }
        Ok(made)
    }
}

/// Disk space the edited weights leave free.
const SPARE: u64 = 1 << 30;

// TODO(rusty-bends-overhaul): a folder is started only where its weights and SPARE fit.
fn room(need: u64, free: u64) -> Result<(), String> {
    match need.checked_add(SPARE) {
        Some(all) if all <= free => Ok(()),
        _ => {
            let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
            Err(format!("they take {:.2} GiB, {:.2} GiB are free and 1 GiB stays free", gib(need), gib(free)))
        }
    }
}

/// Removes the folders in `place` whose process ended without doing so. A server does it when it
/// starts, every process before it makes one.
// TODO(rusty-bends-overhaul): a folder goes only while this process holds its lock.
pub fn clear_left(place: &Path) {
    let Ok(all) = fs::read_dir(place) else { return };
    for root in all.flatten().filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(PREFIX))).map(|e| e.path()) {
        let lock = File::open(root.join(LOCK)).ok().filter(|f| f.try_lock().is_ok());
        if lock.is_some() {
            let _ = fs::remove_dir_all(&root);
        }
    }
}

fn digest(edits: &Edits) -> String {
    let mut h = Sha256::new();
    for (patch, dose) in edits {
        h.update(&patch.digest);
        h.update_u64(dose.to_bits());
    }
    h.finalize_hex()[..16].to_owned()
}

/// The index of the edited checkpoint: `file` for the tensors in `edited`, else as in `store`.
fn index(store: &SafetensorsStore, edited: &BTreeMap<String, Vec<(&Edit, f64)>>, file: &str) -> String {
    // A reader takes a tensor from the last file that has it, so the edited ones are named last.
    let kept = store.names().into_iter().filter(|n| !edited.contains_key(*n)).filter_map(|n| Some((n, store.find(n)?.shard_name.as_str())));
    let all = kept.chain(edited.keys().map(|n| (n.as_str(), file)));
    let all: Vec<String> = all.map(|(n, f)| format!("{}:{}", quote_json(n), quote_json(f))).collect();
    format!("{{\"weight_map\":{{{}}}}}", all.join(","))
}

/// Writes the tensors in `edited` as a Safetensors file. The error is a reason, or one of the file.
fn write(out: &mut File, store: &SafetensorsStore, edited: &BTreeMap<String, Vec<(&Edit, f64)>>) -> Result<(), WriteError> {
    let (mut header, mut at, mut work) = (Vec::new(), 0, Vec::new());
    for (name, edits) in edited {
        let t = store.get(name).map_err(|e| e.to_string())?;
        let bytes = store.tensor_bytes(name).map_err(|e| e.to_string())?.ok_or_else(|| format!("{name} is not in a file"))?;
        header.push(format!("{}:{{\"dtype\":\"BF16\",\"shape\":{:?},\"data_offsets\":[{at},{}]}}", quote_json(name), t.shape, at + bytes.len()));
        at += bytes.len();
        let n = stacked(&t.shape).1.max(1);
        if bytes.len() % n != 0 || bytes.is_empty() {
            return Err(format!("{name}: {} bytes for {:?}", bytes.len(), t.shape).into());
        }
        let each = bytes.chunks(bytes.len() / n).enumerate();
        work.extend(each.map(|(at, bytes)| Matrix { tensor: name, at, shape: matrix_of(&t.shape), bytes, edits }));
    }
    let mut header = format!("{{{}}}", header.join(","));
    // The weights start at a page.
    header.push_str(&" ".repeat((header.len() + 8).next_multiple_of(4096) - header.len() - 8));
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for some in work.chunks(AHEAD) {
        let made: Vec<Result<Vec<u8>, String>> = std::thread::scope(|s| {
            let all: Vec<_> = some.iter().map(|m| s.spawn(|| m.made())).collect();
            all.into_iter().map(|t| t.join().unwrap_or_else(|_| Err("a thread that edits weights panicked".into()))).collect()
        });
        for bytes in made {
            out.write_all(&bytes?)?;
        }
    }
    Ok(())
}

enum WriteError {
    Why(String),
    File(std::io::Error),
}

impl WriteError {
    fn unwrap_or_else(self, file: impl FnOnce(std::io::Error) -> String) -> String {
        match self {
            Self::Why(e) => e,
            Self::File(e) => file(e),
        }
    }
}

impl From<String> for WriteError {
    fn from(e: String) -> Self {
        Self::Why(e)
    }
}

impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> Self {
        Self::File(e)
    }
}

/// The folder for edited checkpoints: beside the recipes, or among the temporary files.
pub fn place(cache: Option<&Path>) -> PathBuf {
    cache.map_or_else(std::env::temp_dir, Path::to_path_buf)
}

/// `cfg` for a Direct load that runs with `chosen` of its live patches: the owners of a card take
/// their weights from the folder it names and know of no patch. The folder is to be kept while the
/// engine is. `ready`: one that was made before, used if it is the one this load needs.
pub fn direct(cfg: &EngineConfig, chosen: &Selection, ready: Option<View>) -> Result<(EngineConfig, Option<View>), String> {
    let edits = edits_of(cfg.weight_patch.clone(), &cfg.live_patches, chosen)?;
    let view = match ready.filter(|v| v.is(&cfg.model_dir, &edits)) {
        Some(view) => Some(view),
        None => View::new(&cfg.model_dir, &edits, &place(cfg.cache_dir.as_deref()))?,
    };
    if let Some(v) = &view {
        eprintln!("[gaudium] edited weights: this load reads {}, {:.2} GiB of it edited", v.dir.display(), v.edited_bytes() as f64 / (1u64 << 30) as f64);
    }
    let model_dir = view.as_ref().map_or_else(|| cfg.model_dir.clone(), |v| v.dir.clone());
    Ok((EngineConfig { model_dir, weight_patch: None, live_patches: Vec::new(), ..cfg.clone() }, view))
}

impl View {
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn edited_bytes(&self) -> u64 {
        fs::metadata(self.dir.join(format!("edited-{}.safetensors", self.of.1))).map_or(0, |m| m.len())
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;

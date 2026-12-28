use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use crate::synapse::placement;
use super::sha256::Sha256;

// ============================================================================
// 4. On-Disk Compiled-Recipe Cache Directory
// ============================================================================

/// Extension of a cached recipe file.
pub const RECIPE_EXT: &str = ".recipe";
/// Extension of a cached recipe's SHA-256 sidecar.
pub const SHA256_EXT: &str = ".sha256";

/// Entries (`<name>-<hash>`) this process has loaded, looked up or written: a trim run by this
/// process never removes them (`recipe_trim`), and the server refreshes their recency before
/// each trim so they still count as recent after a restart.
pub fn in_use_registry() -> &'static Mutex<BTreeSet<String>> {
    static IN_USE: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();
    IN_USE.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn note_in_use(stem: &str) {
    let mut set = in_use_registry().lock().unwrap_or_else(|p| p.into_inner());
    if !set.contains(stem) {
        set.insert(stem.to_owned());
    }
}

/// Sets a file's modification time to now. Recency of cache entries is kept this way rather than
/// in access times, which `noatime` / `relatime` mounts do not keep.
fn touch(path: &Path) -> io::Result<()> {
    fs::File::open(path)?.set_modified(SystemTime::now())
}

/// Refreshes the sidecar time of every entry this process holds that is in `dir` (best effort:
/// an entry another process removed is skipped).
pub fn refresh_recency(dir: &Path) {
    let stems: Vec<String> = in_use_registry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .cloned()
        .collect();
    for stem in stems {
        let _ = touch(&dir.join(format!("{stem}{SHA256_EXT}")));
    }
}

/// A fixed shard's writer lock. Its staging directory can only be used while this lock lives.
pub(in crate::synapse) struct CompileLock {
    file: fs::File,
    stage: PathBuf,
}

impl Drop for CompileLock {
    fn drop(&mut self) {
        // A concurrent fork can briefly inherit the open description. Unlock explicitly
        // rather than leaving the shard held until the last inherited descriptor closes.
        let _ = self.file.unlock();
    }
}

pub(super) fn file_sha256(path: &Path) -> io::Result<String> {
    let mut input = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buf = [0; 64 * 1024];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            return Ok(hash.finalize_hex());
        }
        hash.update(&buf[..n]);
    }
}

#[derive(Debug, Clone)]
pub struct RecipeCache {
    root: Option<PathBuf>,
    required_writes: bool,
}

impl RecipeCache {
    pub fn from_env() -> Self {
        match std::env::var("GAUDIUM_RECIPE_CACHE") {
            Ok(v) if v.eq_ignore_ascii_case("off") || v.trim().is_empty() => Self::disabled(),
            Ok(v) => Self {
                root: Some(PathBuf::from(v)),
                required_writes: false,
            },
            Err(_) => Self::disabled(),
        }
    }

    pub fn at_dir(dir: impl AsRef<Path>) -> Self {
        Self {
            root: Some(dir.as_ref().to_path_buf()),
            required_writes: false,
        }
    }

    pub fn disabled() -> Self {
        Self { root: None, required_writes: false }
    }

    /// The explicit off-card build must report a recipe it could not publish.
    pub fn for_offcard_build(mut self, build: bool) -> Self {
        self.required_writes = build && self.is_enabled() && placement::dir().is_none();
        self
    }

    pub(in crate::synapse) fn requires_writes(&self) -> bool {
        self.required_writes
    }

    pub fn is_enabled(&self) -> bool {
        self.root.is_some()
    }

    /// The cache directory, when the cache is on.
    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    pub(super) fn stem(name: &str, fingerprint_hex: &str) -> String {
        let short = &fingerprint_hex[..fingerprint_hex.len().min(16)];
        format!("{name}-{short}")
    }

    pub fn recipe_path(&self, name: &str, fingerprint_hex: &str) -> Option<PathBuf> {
        let root = self.root.as_ref()?;
        Some(root.join(format!("{}{RECIPE_EXT}", Self::stem(name, fingerprint_hex))))
    }

    pub fn meta_path(&self, name: &str, fingerprint_hex: &str) -> Option<PathBuf> {
        let root = self.root.as_ref()?;
        Some(root.join(format!("{}{SHA256_EXT}", Self::stem(name, fingerprint_hex))))
    }

    /// Marks the entry as held by this process before it is written, so a trim in this process
    /// leaves a recipe that is being serialized alone.
    pub fn mark_in_use(&self, name: &str, fingerprint_hex: &str) {
        if self.root.is_some() {
            note_in_use(&Self::stem(name, fingerprint_hex));
        }
    }

    /// Returns cached recipe path iff the `.recipe` file exists and matches its stored `.sha256`
    /// without marking the entry held in `IN_USE` or bumping sidecar recency (for non-resident
    /// workspace-size inspection that must stay evictable under `--cache-max-gb`).
    pub fn lookup_verified_readonly(
        &self,
        name: &str,
        fingerprint_hex: &str,
    ) -> Option<PathBuf> {
        let rpath = self.recipe_path(name, fingerprint_hex)?;
        let mpath = self.meta_path(name, fingerprint_hex)?;
        self.verified_path(rpath, &mpath)
    }

    /// Returns cached recipe path iff the `.recipe` file exists and matches its stored `.sha256`.
    ///
    /// A hit sets the sidecar's modification time to now (the entry's recency for trims). The
    /// entry is marked as held by this process before anything is read, so a trim in this
    /// process either removed it before (a miss) or keeps it. A trim in another process may
    /// remove the files at any moment: a file that is gone fails its read (a miss), and the bytes
    /// that were read are checked against the sidecar. Writers publish only complete files. The
    /// caller loads the recipe again by its path; a file removed after this check fails that
    /// load, which callers take as a miss as well.
    pub fn lookup_verified(&self, name: &str, fingerprint_hex: &str) -> Option<PathBuf> {
        let rpath = self.recipe_path(name, fingerprint_hex)?;
        let mpath = self.meta_path(name, fingerprint_hex)?;
        note_in_use(&Self::stem(name, fingerprint_hex));
        let path = self.verified_path(rpath, &mpath)?;
        let _ = touch(&mpath);
        Some(path)
    }

    /// Preparation tests the digest without loading the recipe or protecting it from evictions.
    pub fn contains_verified(&self, name: &str, fp: &str) -> bool {
        self.recipe_path(name, fp)
            .zip(self.meta_path(name, fp))
            .is_some_and(|(recipe, meta)| self.verified_path(recipe, &meta).is_some())
    }

    fn verified_path(&self, recipe: PathBuf, meta: &Path) -> Option<PathBuf> {
        let expected_sha = fs::read_to_string(meta).ok()?;
        let sha = file_sha256(&recipe).ok()?;
        (sha == expected_sha.trim()).then_some(recipe)
    }

    /// There are at most 256 lock files per cache. The lock is never taken in blocking mode.
    pub(in crate::synapse) fn try_compile_lock(&self, fp: &str) -> io::Result<Option<CompileLock>> {
        let root = self.root.as_ref().expect("cache enabled");
        let dir = root.join(".compile-locks");
        fs::create_dir_all(&dir)?;
        // Restrict the file names even for callers supplying a non-canonical digest.
        let shard = fp.get(..2).and_then(|s| u8::from_str_radix(s, 16).ok()).unwrap_or(0);
        Self::try_shard(&dir, shard)
    }

    /// The off-card builder can give a live server's writer a short head start.
    /// Each attempt is nonblocking and the deadline bounds its total lock wait.
    pub(in crate::synapse) fn compile_lock_until(
        &self,
        fp: &str,
        deadline: Instant,
        stopping: impl Fn() -> bool,
    ) -> io::Result<Option<CompileLock>> {
        while !stopping() {
            if let Some(writer) = self.try_compile_lock(fp)? {
                return Ok(Some(writer));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            std::thread::sleep(remaining.min(Duration::from_millis(25)));
        }
        Ok(None)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(in crate::synapse) fn test_compile_lock(&self, fp: &str) -> CompileLock {
        self.compile_lock_until(fp, Instant::now() + Duration::from_secs(5), || false)
            .expect("writer lock I/O")
            .expect("writer shard should become available")
    }

    fn try_shard(dir: &Path, shard: u8) -> io::Result<Option<CompileLock>> {
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(format!("{shard:02x}.lock")))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(CompileLock { file, stage: dir.join(format!("{shard:02x}.stage")) })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(e)) => Err(e),
        }
    }

    /// Reclaim interrupted staging from an earlier run. A locked shard belongs to a live
    /// writer, including writers in a different PID namespace.
    pub fn reclaim_abandoned_stages(&self) -> io::Result<()> {
        let Some(root) = &self.root else { return Ok(()) };
        let locks = root.join(".compile-locks");
        if locks.is_dir() {
            for item in fs::read_dir(&locks)? {
                let item = item?;
                let name = item.file_name();
                if let Some(shard) = name.to_str()
                    .and_then(|n| n.strip_suffix(".stage"))
                    .filter(|stem| stem.len() == 2)
                    .and_then(|stem| u8::from_str_radix(stem, 16).ok())
                {
                    if let Some(lock) = Self::try_shard(&locks, shard)? {
                        remove_stage(&lock.stage)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Publish a complete serialized recipe and its digest while holding the writer lock.
    /// A reader between renames gets a miss. Failed serialization keeps the previous entry.
    pub(in crate::synapse) fn publish(
        &self,
        lock: &CompileLock,
        name: &str,
        fp: &str,
        serialize: impl FnOnce(&Path) -> io::Result<()>,
    ) -> io::Result<()> {
        let recipe = self.recipe_path(name, fp).unwrap();
        let digest = self.meta_path(name, fp).unwrap();
        remove_stage(&lock.stage)?;
        fs::create_dir(&lock.stage)?;
        let result = (|| {
            let staged_recipe = lock.stage.join(recipe.file_name().unwrap());
            let staged_digest = lock.stage.join(digest.file_name().unwrap());
            serialize(&staged_recipe)?;
            let hash = file_sha256(&staged_recipe)?;
            fs::write(&staged_digest, format!("{hash}\n"))?;
            fs::rename(staged_recipe, recipe)?;
            fs::rename(staged_digest, digest)
        })();
        let cleanup = remove_stage(&lock.stage);
        result.and(cleanup)
    }

    pub fn ensure_dir(&self) -> io::Result<()> {
        if let Some(root) = &self.root {
            fs::create_dir_all(root)?;
        }
        Ok(())
    }
}

fn remove_stage(path: &Path) -> io::Result<()> {
    match fs::remove_dir_all(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

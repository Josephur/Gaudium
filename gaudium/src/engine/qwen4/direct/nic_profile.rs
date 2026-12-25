//! Stock-scheduler Direct-SCAL with Gaudium's scale-up image. Discovery
//! is read-only. Explicit taps own their mailboxes after discovery finishes.
use super::{device::Lease, options::Reader, resident::Result};
use crate::{
    engine::insight::direct::{
        profile::{Release, NAME},
        VerifiedArcs,
    },
    nic::{layout as fw, start::check_image},
    synapse::scal_fw::STOCK_DIR,
};
use g2cf_exec::{
    firmware::{Base, Deployment, MmeImage, Overrides, Plan, Role},
    runtime::{
        custom::{self, NicBinding},
        dag::{DagCandidate, DagConfig, DagSession},
    },
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use g2cf_proto::crypto::sha256;
use std::{
    cell::Cell,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

/// The check of one NIC core while a session opens.
type Confirm<'a> = dyn Fn(NicBinding<'_>) -> Result<()> + 'a;

fn read(path: &Path, size: usize) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(path)?
        .take(size as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() != size {
        return Err(std::io::Error::other(format!(
            "wrong image size for {}",
            path.display()
        )));
    }
    Ok(data)
}

fn mme_file() -> Result<g2cf_exec::firmware::Image> {
    Ok(Overrides::new(Base::G2cfDag(MmeImage::Reports)).image(Role::Mme)?)
}

/// The matrix engine image with these `bytes`, read from `path`. The images of a release belong to
/// its program: another release's are refused here, before the card is opened.
// TODO(rusty-bends-overhaul): only bytes with a digest the SDK names for an image are taken for it.
fn identify(path: &Path, bytes: &[u8]) -> Result<MmeImage> {
    let hash = sha256(bytes);
    let named = |kind| Overrides::new(Base::G2cfDag(kind)).image(Role::Mme).map(|image| image.sha256());
    let known = [MmeImage::Reports, MmeImage::Compact, MmeImage::SramB].into_iter().find(|&kind| named(kind).is_ok_and(|h| h == hash));
    let short = |h: &[u8]| h[..4].iter().map(|b| format!("{b:02x}")).collect::<String>();
    known.ok_or_else(|| {
        let wanted = named(MmeImage::Reports).map_or("unknown".into(), |h| short(&h));
        format!(
            "{} is from another release than this program: its sha256 starts with {}, the program needs {wanted}. \
             Start the program with the profile of its own release, or make one with --q4-nic-profile stage",
            path.display(),
            short(&hash)
        )
        .into()
    })
}

struct Profile {
    mme: MmeImage,
    nic: Release,
    plan: Plan,
}

impl Profile {
    /// `wide`: with 224 MiB for commands instead of 128 ([`Wide`]).
    fn verify(mme_path: &Path, nic_path: &Path, wide: bool) -> Result<Self> {
        let mme_bytes = read(mme_path, mme_file()?.size())?;
        let mme = identify(mme_path, &mme_bytes)?;
        let nic_bytes = read(nic_path, fw::IMAGE_BYTES as usize)?;
        check_image(&nic_bytes)?;
        let nic = Release::identify(sha256(&nic_bytes))?;
        nic.check_requested()?;
        let mut selection = nic.select(mme)?;
        selection.set_wide_shared(wide);
        let plan = selection.verify(|role, name| match role {
            Role::NicScaleUp => Ok(nic_bytes.clone()),
            Role::Mme => Ok(mme_bytes.clone()),
            _ => {
                let expected = selection.image(role).map_err(std::io::Error::other)?;
                read(&Path::new(STOCK_DIR).join(name), expected.size())
            }
        })?;
        Ok(Self { mme, nic, plan })
    }

    fn of_images(root: &Path, wide: bool) -> Result<Self> {
        let images = root.join("images");
        Self::verify(&images.join(mme_file()?.filename()), &images.join(NAME), wide)
    }

    /// The profile staged at `root`: the wide one if its patch is that one's, else the common one,
    /// which every later check compares with the whole directory.
    // TODO(rusty-bends-overhaul): a profile is wide exactly if the patch the session opens on is.
    fn from_dir(root: &Path) -> Result<Self> {
        let common = Self::of_images(root, false)?;
        let patch = std::fs::read(root.join("config.json")).unwrap_or_default();
        if patch == common.plan.patch_json().as_bytes() {
            return Ok(common);
        }
        let wide = Self::of_images(root, true)?;
        Ok(if patch == wide.plan.patch_json().as_bytes() { wide } else { common })
    }

    fn check_reports(&self, root: &Path) -> Result<()> {
        check_reader(Reader::G2r1Reports, self.mme)?;
        self.plan.check_deployment(root, Path::new(STOCK_DIR))?;
        Ok(())
    }

    fn active<'a>(&'a self, root: &Path) -> Result<g2cf_exec::firmware::Deployment<'a>> {
        let deployed = self.plan.check_deployment(root, Path::new(STOCK_DIR))?;
        if custom::dag_preflight(&deployed)? != Some(self.mme) {
            return Err("inconsistent MME selection during NIC preflight".into());
        }
        Ok(deployed)
    }

    fn open(
        &self,
        root: &Path,
        config: DagConfig,
        segment: Option<u64>,
        lease: &Lease,
        verified: &VerifiedArcs,
    ) -> Result<DagSession> {
        self.open_with(root, lease, verified, |deployed, confirm| {
            // SAFETY: as [`Self::open_with`] says.
            unsafe { custom::open_dag(deployed, config, segment, confirm) }
        })
    }

    /// Opens the deployment at `root` through `open`, which hands every NIC core it finds to the
    /// check given to it.
    fn open_with(
        &self,
        root: &Path,
        lease: &Lease,
        verified: &VerifiedArcs,
        open: impl FnOnce(&Deployment<'_>, &Confirm<'_>) -> Result<DagSession>,
    ) -> Result<DagSession> {
        let deployed = self.active(root)?;
        lease.verify()?;
        let count = Cell::new(0);
        let active = Cell::new(0);
        // SAFETY: A fresh leased process selected a pinned, private full-SRAM
        // deployment. All admitted NIC releases poll their own mailbox until
        // commanded. Discovery reads only the prefix. The session owner
        // retires any opted-in taps before close, including on unwind.
        let session = open(&deployed, &|entry| {
            if entry.image.sha256() != self.nic.hash()? {
                return Err("NIC image changed during discovery".into());
            }
            verified.confirmed(&entry)?;
            count.set(count.get() + 1);
            active.set(active.get() + u32::from(entry.second[8] != fw::ROLE_IDLE));
            Ok(())
        })?;
        eprintln!("[gaudium] Direct-SCAL NIC {:?} with {:?} MME, verified {} scale-up ARCs ({} assigned roles), read-only discovery, stock scale-out",
            self.nic, self.mme, count.get(), active.get());
        crate::engine::direct_experts::routes::opened(session)
    }
}

fn check_reader(reader: Reader, mme: MmeImage) -> Result<()> {
    let required = match reader {
        Reader::Compact => MmeImage::Compact,
        Reader::G2r1Parallel | Reader::G2r1Reports => MmeImage::Reports,
    };
    if mme != required {
        return Err(
            format!("Direct-SCAL reader {reader:?} requires {required:?}, got {mme:?}").into(),
        );
    }
    Ok(())
}

/// Whether the profile at `root` holds the Reports MME image and a pinned NIC image, for an owner
/// that routes experts. Its commands have the common room: only [`Wide`] makes the other kind, and
/// the plans count it for no other folder.
// TODO(rusty-bends-overhaul): a folder the operator names never opens with more commands than planned.
pub(crate) fn check_reports(root: &Path) -> Result<()> {
    Profile::of_images(root, false)?.check_reports(root)
}

/// [`check_reports`] of a worker's own profile, which may be the server's [`Wide`] copy.
pub(crate) fn check_worker_reports(root: &Path) -> Result<()> {
    Profile::from_dir(root)?.check_reports(root)
}

const WIDE_PREFIX: &str = "gaudium-wide-";
const WIDE_LOCK: &str = ".lock";
const WIDE_PROFILE_SUBDIR: &str = "profile";
const LEGACY_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "riscv64")))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
const O_NOFOLLOW: i32 = 0o100000;

/// Extracts the canonical positive decimal PID from a direct temp-dir entry named
/// `gaudium-wide-<pid>-<rest>`. Rejects zero, non-digit, leading-zero, and suffixless names.
// TODO(rusty-bends-overhaul): only direct children matching `gaudium-wide-<pid>-<rest>` with a
// canonical positive numeric PID are eligible for stale-directory cleanup.
fn parse_wide_pid(name: &std::ffi::OsStr) -> Option<u32> {
    let rest = name.to_str()?.strip_prefix(WIDE_PREFIX)?;
    let (pid_str, suffix) = rest.split_once('-')?;
    if suffix.is_empty()
        || pid_str.is_empty()
        || pid_str.starts_with('0')
        || !pid_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    pid_str.parse::<u32>().ok().filter(|&pid| pid > 0)
}

/// Conservatively checks whether `pid` may still be alive using `proc_root`.
/// Treats `self_pid`, any present `proc_root/<pid>` entry (including zombies), any unreadable or
/// missing `proc_root/<self_pid>`, and any non-`NotFound` error as alive so a live worker's active
/// profile is never deleted.
// TODO(rusty-bends-overhaul): a PID is treated as dead only when `/proc/<self>` is confirmed
// readable as a directory and `/proc/<pid>` is definitively absent (`NotFound`).
fn pid_alive_in(proc_root: &Path, self_pid: u32, pid: u32) -> bool {
    if pid == self_pid {
        return true;
    }
    if !std::fs::metadata(proc_root.join(self_pid.to_string())).is_ok_and(|m| m.is_dir()) {
        return true;
    }
    match std::fs::symlink_metadata(proc_root.join(pid.to_string())) {
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

fn pid_is_alive(pid: u32) -> bool {
    pid_alive_in(Path::new("/proc"), std::process::id(), pid)
}

/// Opens an existing regular lock file without following symlinks on Linux.
fn open_lock_nofollow(lock_path: &Path) -> std::io::Result<File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "aarch64",
            target_arch = "arm"
        )
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(O_NOFOLLOW);
    }
    let file = opts.open(lock_path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "lock path is not a regular file",
        ));
    }
    Ok(file)
}

/// Best-effort sweep of stale `gaudium-wide-<pid>-<rest>` directories left in `root` by dead
/// processes, safe even when multiple PID namespaces share the same temporary directory.
/// - Inspects only direct children via `symlink_metadata`, never following symlinks, and ignores
///   regular files and live PIDs.
/// - When `.lock` exists as a regular file, removes the directory only after acquiring a
///   non-blocking exclusive `flock` on `.lock` (held across `remove_dir_all`).
/// - When `.lock` is absent (`NotFound`, legacy pre-lock layout), removes the directory only if
///   its modification time is at least `legacy_max_age` (7 days) older than `now`.
/// - Conservatively preserves entries with unexpected `.lock` file types, future/missing mtimes,
///   held locks, or metadata/open errors, and ignores per-entry removal errors.
// TODO(rusty-bends-overhaul): stale-directory cleanup never follows symlinks, never deletes
// regular files or live-PID directories, removes a locked-layout directory only when its PID is
// dead and an exclusive flock on its regular `.lock` file is acquired across removal, removes a
// lockless legacy directory only when its PID is dead and its mtime is at least 7 days old, and
// never fails staging on individual entry errors.
fn sweep_stale_wide_dirs_at(
    root: &Path,
    now: SystemTime,
    legacy_max_age: Duration,
    mut is_alive: impl FnMut(u32) -> bool,
) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let self_pid = std::process::id();
    for entry in entries.flatten() {
        let Some(pid) = parse_wide_pid(&entry.file_name()) else {
            continue;
        };
        if pid == self_pid || is_alive(pid) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let lock_path = path.join(WIDE_LOCK);
        match std::fs::symlink_metadata(&lock_path) {
            Ok(lock_meta) => {
                let lft = lock_meta.file_type();
                if lft.is_symlink() || !lft.is_file() {
                    continue;
                }
                let Ok(lock_file) = open_lock_nofollow(&lock_path) else {
                    continue;
                };
                if lock_file.try_lock().is_err() {
                    continue;
                }
                // Hold `lock_file` across removal so concurrent sweepers cannot race.
                let _ = std::fs::remove_dir_all(&path);
                drop(lock_file);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Ok(modified) = meta.modified() else {
                    continue;
                };
                let Ok(age) = now.duration_since(modified) else {
                    continue;
                };
                if age < legacy_max_age {
                    continue;
                }
                let _ = std::fs::remove_dir_all(&path);
            }
            Err(_) => continue,
        }
    }
}

fn sweep_stale_wide_dirs(root: &Path, is_alive: impl FnMut(u32) -> bool) {
    sweep_stale_wide_dirs_at(root, SystemTime::now(), LEGACY_MAX_AGE, is_alive);
}

/// A private copy of a staged profile whose sessions have 224 MiB for commands instead of 128, for one
/// worker. It lies in the directory for temporary files (`<dir>/profile` beside an exclusively
/// locked `<dir>/.lock`) and goes when this value does, which must be after the worker's session.
// TODO(rusty-bends-overhaul): the copy holds an exclusive flock on `.lock` before staging
// `profile/` until after `Drop` removes the directory, outlives the session that opened on it, and
// its removal takes links, never the stock images they name.
pub(crate) struct Wide {
    dir: PathBuf,
    profile: PathBuf,
    _lock: File,
}

impl Wide {
    /// Creates `dir` (`0o700`) and acquires an exclusive `flock` on `dir/.lock` before staging any
    /// profile files inside `dir/profile`. Cleans up `dir` if creating or locking `.lock` fails.
    fn create_locked(dir: PathBuf) -> std::io::Result<Self> {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        // (the copy is new, so nothing of another process is removed if this fails)
        if dir.symlink_metadata().is_ok() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("{} is there already", dir.display()),
            ));
        }
        std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let lock_path = dir.join(WIDE_LOCK);
        let locked = (|| -> std::io::Result<File> {
            let mut opts = std::fs::OpenOptions::new();
            opts.create_new(true).read(true).write(true).mode(0o600);
            #[cfg(all(
                target_os = "linux",
                any(
                    target_arch = "x86_64",
                    target_arch = "x86",
                    target_arch = "riscv64",
                    target_arch = "aarch64",
                    target_arch = "arm"
                )
            ))]
            opts.custom_flags(O_NOFOLLOW);
            let file = opts.open(&lock_path)?;
            file.try_lock().map_err(|e| {
                std::io::Error::other(format!("lock {}: {e}", lock_path.display()))
            })?;
            Ok(file)
        })();
        let lock = match locked {
            Ok(file) => file,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(e);
            }
        };
        let profile = dir.join(WIDE_PROFILE_SUBDIR);
        Ok(Self { dir, profile, _lock: lock })
    }

    /// The copy of the profile at `root`, whose images are checked first. The worker checks the copy
    /// again before it opens the card.
    pub(crate) fn of(root: &Path) -> Result<Self> {
        check_reports(root)?;
        let profile = Profile::of_images(root, true)?;
        let dir = std::fs::canonicalize(std::env::temp_dir())?;
        sweep_stale_wide_dirs(&dir, pid_is_alive);
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let to = dir.join(format!("{WIDE_PREFIX}{}-{n}-{:x}", std::process::id(), std::time::UNIX_EPOCH.elapsed()?.as_nanos()));
        let copy = Self::create_locked(to)?;
        profile.plan.stage(&copy.profile, Path::new(STOCK_DIR))?;
        Ok(copy)
    }

    pub(crate) fn root(&self) -> &Path {
        &self.profile
    }
}

impl Drop for Wide {
    fn drop(&mut self) {
        // `_lock` is dropped after `Drop::drop` returns, keeping the exclusive flock held across
        // directory removal.
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Whether the profile at `root` holds a NIC image beside its MME image.
pub(crate) fn holds_nic(root: &Path) -> bool {
    root.join("images").join(NAME).exists()
}

/// Whether the profile at `root` holds the images an owner that routes experts runs: the Reports
/// MME image, alone or beside a pinned NIC image.
// TODO(rusty-bends-overhaul): an owner that routes experts is never started on another MME image.
pub(crate) fn check_routed(root: &Path) -> Result<()> {
    if holds_nic(root) {
        return check_reports(root);
    }
    let image = mme_file()?;
    let path = root.join("images").join(image.filename());
    let bytes = read(&path, image.size())?;
    identify(&path, &bytes)?;
    Ok(image.check(&bytes)?)
}

pub(super) fn open(
    root: &Path,
    reader: Reader,
    config: DagConfig,
    lease: &Lease,
    verified: &VerifiedArcs,
) -> Result<DagSession> {
    let profile = Profile::from_dir(root)?;
    check_reader(reader, profile.mme)?;
    crate::engine::direct_hbm::check_free(config.hbm_bytes.saturating_add(config.shared_bytes))?;
    profile.open(root, config, None, lease, verified)
}

/// [`open`] on the Reports image with the first of `sizes` the card has room for.
// TODO(rusty-bends-overhaul): the images are verified before the first size is tried, and every
// size is one the image takes.
pub(crate) fn open_choosing(root: &Path, sizes: &[DagCandidate], lease: &Lease, verified: &VerifiedArcs) -> Result<DagSession> {
    let profile = Profile::from_dir(root)?;
    check_reader(Reader::G2r1Reports, profile.mme)?;
    profile.open_with(root, lease, verified, |deployed, confirm| {
        // SAFETY: as [`Profile::open_with`] says.
        unsafe { custom::open_dag_choosing(deployed, sizes, confirm) }.map(|(session, ..)| session)
    })
}

const SEGMENT: u64 = 8 << 20;

// TODO(rusty-bends-overhaul): The eight distinct sentinels fit inside their segments.
fn sentinels(index: u8) -> [(u64, [u8; 128]); 2] {
    let first = 0x41 + 2 * index;
    [(0, [first; 128]), (SEGMENT - 128, [first + 1; 128])]
}

fn probe(root: &Path, h6: &Path) -> Result<()> {
    let data = read(h6, H6_BYTES as usize)?;
    let verified = Coefficients::verify(H6_VERSION, &data)?;
    let profile = Profile::from_dir(root)?;
    let (_exclusive, lease) = Lease::acquire()?;
    let mut session = profile.open(
        root,
        DagConfig {
            hbm_bytes: 4 * SEGMENT,
            shared_bytes: 24 << 20,
        },
        Some(SEGMENT),
        &lease,
        &VerifiedArcs::default(),
    )?;
    let check = (|| -> Result<()> {
        lease.verify()?;
        session.install_h6(&verified)?;
        if session.hbm_segments().len() != 4 || session.hbm_max_alloc() != SEGMENT {
            return Err("expected four 8 MiB model segments".into());
        }
        let mut expected_bytes = Vec::new();
        for i in 0..4u8 {
            let buffer = session.alloc_hbm(SEGMENT)?;
            for (offset, data) in sentinels(i) {
                session.upload_range(buffer, offset, &data)?;
                expected_bytes.push((buffer, offset, data));
            }
        }
        for (buffer, offset, expected) in expected_bytes {
            if session.download_range(buffer, offset, 128)? != expected {
                return Err("NIC profile segmented HBM readback mismatch".into());
            }
        }
        lease.verify()?;
        Ok(())
    })();
    if let Err(e) = session.close() {
        return Err(format!("Direct-SCAL NIC probe {check:?}, close failed: {e}").into());
    }
    check?;
    eprintln!("[gaudium] NIC profile probe passed, H6 installed, four segments verified and session closed");
    Ok(())
}

pub fn nic_profile(args: &[String]) -> std::result::Result<(), String> {
    fn run(args: &[String]) -> Result<()> {
        match args {
            [op, mme, nic, dest] if op == "stage" => {
                let p = Profile::verify(Path::new(mme), Path::new(nic), false)?;
                p.plan.stage(Path::new(dest), Path::new(STOCK_DIR))?;
                eprintln!(
                    "[gaudium] staged private {:?} MME and {:?} NIC profile",
                    p.mme, p.nic
                );
            }
            [op, dest] if op == "preflight" => {
                let root = Path::new(dest);
                let p = Profile::from_dir(root)?;
                p.active(root)?;
                eprintln!(
                    "[gaudium] verified {:?} MME and {:?} NIC deployment offline",
                    p.mme, p.nic
                );
            }
            [op] if op == "preflight-lanes" => drop(super::multi::batch::firmware()?),
            [op, dest, h6] if op == "probe" => probe(Path::new(dest), Path::new(h6))?,
            _ => return Err("see --help for --q4-nic-profile stage, preflight, preflight-lanes or probe".into()),
        }
        Ok(())
    }
    run(args).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::insight::direct::profile::WORDS;
    use g2cf_exec::firmware::{Layout, NicDiscovery, Source};

    #[test]
    fn a_dropped_copy_takes_its_links_and_not_what_they_name() -> Result<()> {
        let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
        let dir = std::env::temp_dir().join(format!("gaudium-wide-test-{}-{nanos:x}", std::process::id()));
        let (stock, copy) = (dir.join("stock"), dir.join("copy"));
        std::fs::create_dir_all(&stock)?;
        std::fs::write(stock.join("a.bin"), "stock")?;
        let wide = Wide::create_locked(copy.clone())?;
        let probe = std::fs::OpenOptions::new().read(true).write(true).open(copy.join(WIDE_LOCK))?;
        assert!(matches!(probe.try_lock(), Err(std::fs::TryLockError::WouldBlock)));
        drop(probe);
        std::fs::create_dir_all(wide.root().join("images"))?;
        std::os::unix::fs::symlink(stock.join("a.bin"), wide.root().join("images/a.bin"))?;
        std::os::unix::fs::symlink(&stock, wide.root().join("images/all"))?;
        drop(wide);
        assert!(copy.symlink_metadata().is_err());
        assert_eq!(std::fs::read_to_string(stock.join("a.bin"))?, "stock");
        Ok(std::fs::remove_dir_all(&dir)?)
    }

    #[test]
    fn parse_wide_pid_accepts_only_canonical_positive_pid_with_suffix() {
        use std::ffi::OsStr;
        assert_eq!(parse_wide_pid(OsStr::new("gaudium-wide-1-0-1")), Some(1));
        assert_eq!(parse_wide_pid(OsStr::new("gaudium-wide-99999999-0-1")), Some(99_999_999));
        assert_eq!(parse_wide_pid(OsStr::new("gaudium-wide-42-12-abcdef")), Some(42));
        assert_eq!(parse_wide_pid(OsStr::new("gaudium-wide-4294967295-x")), Some(u32::MAX));
        for bad in [
            "gaudium-wide-0-0-1",
            "gaudium-wide-0123-0-1",
            "gaudium-wide-+123-0-1",
            "gaudium-wide--123-0-1",
            "gaudium-wide-abc-0-1",
            "gaudium-wide-12345",
            "gaudium-wide-12345-",
            "gaudium-wide-99999999999999999999-0-1",
            "gaudium-wide-test-123",
            "other-wide-123-0-1",
            "gaudium-wide-",
        ] {
            assert_eq!(parse_wide_pid(OsStr::new(bad)), None, "{bad}");
        }
    }

    #[test]
    fn sweep_removes_dead_pid_dirs_and_preserves_live_symlinks_files_and_unmatched() -> Result<()> {
        let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
        let self_pid = std::process::id();
        let other_live_pid = if self_pid == 50_000_001 { 50_000_002 } else { 50_000_001 };
        let base = std::env::temp_dir().join(format!("gaudium-wide-sweep-test-{self_pid}-{nanos:x}"));
        let root = base.join("tmp");
        let external_stock = base.join("stock");
        let external_target = base.join("target");
        std::fs::create_dir_all(&root)?;
        std::fs::create_dir_all(&external_stock)?;
        std::fs::create_dir_all(&external_target)?;
        std::fs::write(external_stock.join("a.bin"), "stock")?;
        std::fs::write(external_target.join("keep.txt"), "untouched")?;

        let dead_dir = root.join("gaudium-wide-99999999-0-1");
        std::fs::create_dir_all(dead_dir.join("profile/images"))?;
        std::fs::write(dead_dir.join(WIDE_LOCK), "")?;
        std::fs::write(dead_dir.join("profile/config.json"), "{}")?;
        std::os::unix::fs::symlink(external_stock.join("a.bin"), dead_dir.join("profile/images/a.bin"))?;
        std::os::unix::fs::symlink(&external_stock, dead_dir.join("profile/images/all"))?;

        let dead_dir_2 = root.join("gaudium-wide-99999998-1-abc");
        std::fs::create_dir_all(&dead_dir_2)?;
        std::fs::write(dead_dir_2.join(WIDE_LOCK), "")?;

        let live_self_dir = root.join(format!("gaudium-wide-{self_pid}-0-1"));
        std::fs::create_dir_all(&live_self_dir)?;
        std::fs::write(live_self_dir.join(WIDE_LOCK), "")?;

        let live_other_dir = root.join(format!("gaudium-wide-{other_live_pid}-0-1"));
        std::fs::create_dir_all(&live_other_dir)?;
        std::fs::write(live_other_dir.join(WIDE_LOCK), "")?;

        let symlink_to_dir = root.join("gaudium-wide-99999997-0-1");
        std::os::unix::fs::symlink(&external_target, &symlink_to_dir)?;

        let dangling_symlink = root.join("gaudium-wide-99999996-0-1");
        std::os::unix::fs::symlink(base.join("does-not-exist"), &dangling_symlink)?;

        let regular_file = root.join("gaudium-wide-99999995-0-1");
        std::fs::write(&regular_file, "file")?;

        let nested_dead = root.join("unrelated/gaudium-wide-99999994-0-1");
        std::fs::create_dir_all(&nested_dead)?;
        std::fs::write(nested_dead.join(WIDE_LOCK), "")?;

        let malformed: Vec<PathBuf> = [
            "gaudium-wide-0-0-1",
            "gaudium-wide-abc-0-1",
            "gaudium-wide-99999993",
            "gaudium-wide-99999993-",
            "not-gaudium-wide-99999992-0-1",
        ]
        .into_iter()
        .map(|name| root.join(name))
        .collect();
        for dir in &malformed {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join(WIDE_LOCK), "")?;
        }

        // Predicate intentionally reports only `other_live_pid` alive; `self_pid` must still be
        // preserved unconditionally.
        sweep_stale_wide_dirs(&root, |pid| pid == other_live_pid);

        assert!(dead_dir.symlink_metadata().is_err());
        assert!(dead_dir_2.symlink_metadata().is_err());
        assert_eq!(std::fs::read_to_string(external_stock.join("a.bin"))?, "stock");

        assert!(live_self_dir.is_dir());
        assert!(live_other_dir.is_dir());
        assert!(symlink_to_dir.symlink_metadata()?.file_type().is_symlink());
        assert_eq!(std::fs::read_to_string(external_target.join("keep.txt"))?, "untouched");
        assert!(dangling_symlink.symlink_metadata()?.file_type().is_symlink());
        assert_eq!(std::fs::read_to_string(&regular_file)?, "file");
        assert!(nested_dead.is_dir());
        for dir in &malformed {
            assert!(dir.is_dir(), "expected {} to be preserved", dir.display());
        }

        Ok(std::fs::remove_dir_all(&base)?)
    }

    #[test]
    fn sweep_respects_flock_and_legacy_age_rules() -> Result<()> {
        let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
        let self_pid = std::process::id();
        let other_live_pid = if self_pid == 50_000_003 { 50_000_004 } else { 50_000_003 };
        let base = std::env::temp_dir().join(format!("gaudium-wide-lock-test-{self_pid}-{nanos:x}"));
        let root = base.join("tmp");
        let external_lock = base.join("external-lock");
        std::fs::create_dir_all(&root)?;
        std::fs::write(&external_lock, "outside")?;

        // 1. Lock held + absent PID (e.g. live worker in another PID namespace) -> stays.
        let held_dir = root.join("gaudium-wide-99999989-0-1");
        let held_wide = Wide::create_locked(held_dir.clone())?;

        // 2. Lock free + absent PID -> goes.
        let free_dead_dir = root.join("gaudium-wide-99999988-0-1");
        std::fs::create_dir_all(&free_dead_dir)?;
        std::fs::write(free_dead_dir.join(WIDE_LOCK), "")?;

        // 3. Lock free + live PID -> stays.
        let free_live_dir = root.join(format!("gaudium-wide-{other_live_pid}-0-1"));
        std::fs::create_dir_all(&free_live_dir)?;
        std::fs::write(free_live_dir.join(WIDE_LOCK), "")?;

        // 4. Symlink `.lock` -> stays (never followed, target untouched).
        let symlink_lock_dir = root.join("gaudium-wide-99999987-0-1");
        std::fs::create_dir_all(&symlink_lock_dir)?;
        std::os::unix::fs::symlink(&external_lock, symlink_lock_dir.join(WIDE_LOCK))?;

        // 5. Unexpected `.lock` kind (directory) -> stays conservatively.
        let dir_lock_dir = root.join("gaudium-wide-99999986-0-1");
        std::fs::create_dir_all(dir_lock_dir.join(WIDE_LOCK))?;

        // 6. Legacy directory without `.lock`, absent PID: younger than 7 days -> stays.
        let legacy_dead_dir = root.join("gaudium-wide-99999985-0-1");
        std::fs::create_dir_all(&legacy_dead_dir)?;

        // 7. Legacy directory without `.lock`, live PID -> stays regardless of age.
        let legacy_live_dir = root.join(format!("gaudium-wide-{other_live_pid}-0-2"));
        std::fs::create_dir_all(&legacy_live_dir)?;

        let now = SystemTime::now();
        // First pass at current time (and future-mtime check):
        // - `free_dead_dir` goes immediately (unlocked `.lock` + dead PID).
        // - `held_dir` stays (flock held despite dead PID).
        // - `legacy_dead_dir` stays (younger than 7 days).
        sweep_stale_wide_dirs_at(&root, now - Duration::from_secs(60), LEGACY_MAX_AGE, |p| p == other_live_pid);
        assert!(legacy_dead_dir.is_dir(), "future mtime must be preserved conservatively");
        assert!(free_dead_dir.symlink_metadata().is_err());
        assert!(held_dir.is_dir());
        assert!(free_live_dir.is_dir());
        assert!(symlink_lock_dir.is_dir());
        assert!(dir_lock_dir.is_dir());
        assert!(legacy_live_dir.is_dir());

        sweep_stale_wide_dirs_at(&root, now + Duration::from_secs(3600), LEGACY_MAX_AGE, |p| p == other_live_pid);
        assert!(legacy_dead_dir.is_dir(), "lockless dir younger than 7 days must stay");

        // Second pass past 7 days:
        // - `legacy_dead_dir` goes (lockless + >7 days + dead PID).
        // - `legacy_live_dir` stays (live PID even past 7 days).
        // - `held_dir`, `symlink_lock_dir`, `dir_lock_dir` stay even past 7 days.
        let past_seven_days = now + LEGACY_MAX_AGE + Duration::from_secs(60);
        sweep_stale_wide_dirs_at(&root, past_seven_days, LEGACY_MAX_AGE, |p| p == other_live_pid);
        assert!(legacy_dead_dir.symlink_metadata().is_err());
        assert!(legacy_live_dir.is_dir());
        assert!(held_dir.is_dir());
        assert!(free_live_dir.is_dir());
        assert!(symlink_lock_dir.is_dir());
        assert!(symlink_lock_dir.join(WIDE_LOCK).symlink_metadata()?.file_type().is_symlink());
        assert_eq!(std::fs::read_to_string(&external_lock)?, "outside");
        assert!(dir_lock_dir.is_dir());

        // Dropping `held_wide` removes `held_dir` cleanly while holding its flock.
        drop(held_wide);
        assert!(held_dir.symlink_metadata().is_err());

        Ok(std::fs::remove_dir_all(&base)?)
    }

    #[test]
    fn pid_alive_in_handles_proc_conservatively() -> Result<()> {
        let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
        let self_pid = std::process::id();
        let base = std::env::temp_dir().join(format!("gaudium-wide-proc-test-{self_pid}-{nanos:x}"));
        let fake_proc = base.join("proc");

        // Missing /proc root: conservatively treat every PID as alive.
        assert!(pid_alive_in(&fake_proc, 100, 200));

        // Present /proc without /proc/<self>: conservatively alive.
        std::fs::create_dir_all(&fake_proc)?;
        assert!(pid_alive_in(&fake_proc, 100, 200));

        // /proc/<self> is not a directory: conservatively alive.
        std::fs::write(fake_proc.join("100"), "not-a-dir")?;
        assert!(pid_alive_in(&fake_proc, 100, 200));
        std::fs::remove_file(fake_proc.join("100"))?;

        // Healthy /proc/<self> directory: present PIDs (including zombies) are alive, absent are dead.
        std::fs::create_dir_all(fake_proc.join("100"))?;
        std::fs::create_dir_all(fake_proc.join("200"))?;
        assert!(pid_alive_in(&fake_proc, 100, 100));
        assert!(pid_alive_in(&fake_proc, 100, 200));
        assert!(!pid_alive_in(&fake_proc, 100, 300));

        // Real /proc check for the current process and an impossible dead PID.
        assert!(pid_is_alive(self_pid));
        if Path::new("/proc").join(self_pid.to_string()).is_dir() {
            assert!(!pid_is_alive(u32::MAX));
        }

        Ok(std::fs::remove_dir_all(&base)?)
    }

    #[test]
    fn sweep_ignores_per_entry_removal_errors_and_continues() -> Result<()> {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
        let self_pid = std::process::id();
        let base = std::env::temp_dir().join(format!("gaudium-wide-err-test-{self_pid}-{nanos:x}"));

        // Non-existent root is a silent no-op.
        sweep_stale_wide_dirs(&base.join("missing"), |_| false);

        std::fs::create_dir_all(&base)?;
        let locked = base.join("gaudium-wide-99999991-0-1");
        let removable = base.join("gaudium-wide-99999990-0-1");
        std::fs::create_dir_all(&locked)?;
        std::fs::write(locked.join(WIDE_LOCK), "")?;
        std::fs::write(locked.join("inner"), "x")?;
        std::fs::create_dir_all(&removable)?;
        std::fs::write(removable.join(WIDE_LOCK), "")?;

        let is_root = std::fs::metadata("/proc/self").is_ok_and(|m| m.uid() == 0);
        if !is_root {
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555))?;
        }
        sweep_stale_wide_dirs(&base, |_| false);
        assert!(removable.symlink_metadata().is_err());
        if !is_root {
            assert!(locked.is_dir());
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))?;
        }

        Ok(std::fs::remove_dir_all(&base)?)
    }

    #[test]
    fn release_pins_constrain_the_cluster_and_each_discovery_field() -> Result<()> {
        for release in [Release::RadarProbes, Release::FiveRoles, Release::Observer] {
            let mut hash = release.hash()?;
            assert_eq!(Release::identify(hash)?, release);
            hash[31] ^= 1;
            assert!(Release::identify(hash).is_err());
            assert_eq!(NAME, format!("{}.bin", fw::IMAGE_NAME));
            for mme in [MmeImage::Compact, MmeImage::Reports, MmeImage::SramB] {
                let selected = release.select(mme)?;
                assert_eq!(selected.layout(), Layout::FullSram);
                let nic = selected.image(Role::NicScaleUp)?;
                assert_eq!(nic.sha256(), release.hash()?);
                assert_eq!(
                    nic.nic_discovery(),
                    Some(NicDiscovery {
                        words: 16,
                        heartbeat_word: 3
                    })
                );
                assert_eq!(nic.zero_kind_arc_word(), Some(7));
                let tag = nic.guarded_tag().unwrap();
                assert_eq!(tag.offset as u64 + 0x2c + fw::DCCM_BYTES, fw::IMAGE_TAG_OFF);
                assert_eq!(tag.marker, fw::IMAGE_TAG_WORD);
                for role in Role::ALL {
                    let item = selected.image(role)?;
                    match role {
                        Role::NicScaleUp => assert!(matches!(item.source(), Source::External(_))),
                        Role::Mme => {
                            assert_eq!(item, Overrides::new(Base::G2cfDag(mme)).image(role)?);
                            assert_eq!(item.filename(), mme_file()?.filename());
                            assert_eq!(item.size(), mme_file()?.size());
                        }
                        _ => assert_eq!(item.source(), Source::Stock),
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn an_image_of_another_release_is_refused_with_the_reason() {
        let path = Path::new("/r/profiles/q4/images/eng_g2cf_mme.bin");
        let said = identify(path, &[0; 64]).unwrap_err().to_string();
        let wanted = mme_file().unwrap().sha256();
        let wanted: String = wanted[..4].iter().map(|b| format!("{b:02x}")).collect();
        for part in [path.to_str().unwrap(), "from another release", "f5a5fd42", &wanted, "--q4-nic-profile stage"] {
            assert!(said.contains(part), "{said}");
        }
    }

    #[test]
    fn both_observations_must_be_clean_and_consistent() -> Result<()> {
        for release in [Release::RadarProbes, Release::FiveRoles, Release::Observer] {
            let mut active = Vec::new();
            for arc in 45..=68 {
                let role = release.role(arc)?;
                if role != 0 {
                    active.push((arc, role));
                }
                let mut a = [0; WORDS];
                a[..9].copy_from_slice(&[fw::MAGIC, 1, 2, u32::MAX, 18, 4, 0x10000, arc, role]);
                let mut b = a;
                b[3] = 0;
                b[4] = 19;
                release.validate(arc, &a, &b)?;
                assert!(release.validate(arc, &a, &a).is_err());
                assert!(release.validate(arc, &a[..15], &b).is_err());
                for i in (0..WORDS).filter(|&i| i != 3 && i != 4) {
                    let mut corrupt = a;
                    corrupt[i] ^= 1;
                    assert!(
                        release.validate(arc, &corrupt, &b).is_err(),
                        "first word {i}"
                    );
                    corrupt = b;
                    corrupt[i] ^= 1;
                    assert!(
                        release.validate(arc, &a, &corrupt).is_err(),
                        "second word {i}"
                    );
                }
            }
            let mut expected = vec![(45, 1), (46, 2)];
            if release != Release::RadarProbes {
                expected.extend([(47, 4), (48, 5)]);
                if release == Release::Observer {
                    expected.push((49, 6));
                }
                expected.push((68, 3));
            }
            assert_eq!(active, expected);
            assert!(release.role(44).is_err() && release.role(69).is_err());
        }
        Ok(())
    }

    #[test]
    fn a_nic_profile_does_not_relax_the_mme_gate() {
        for reader in [Reader::Compact, Reader::G2r1Reports, Reader::G2r1Parallel] {
            assert_eq!(
                check_reader(reader, MmeImage::Compact).is_ok(),
                reader == Reader::Compact
            );
            assert_eq!(
                check_reader(reader, MmeImage::Reports).is_ok(),
                reader != Reader::Compact
            );
            assert!(check_reader(reader, MmeImage::SramB).is_err());
        }
    }

    #[test]
    fn transfer_checks_both_edges_without_aliasing_segments() {
        let mut values = std::collections::HashSet::new();
        for i in 0..4 {
            let [head, tail] = sentinels(i);
            assert_eq!(head.0, 0);
            assert!(head.0 + head.1.len() as u64 <= tail.0);
            assert_eq!(tail.0 + tail.1.len() as u64, SEGMENT);
            assert!(values.insert(head.1));
            assert!(values.insert(tail.1));
        }
    }
}

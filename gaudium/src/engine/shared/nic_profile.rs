//! Stock-scheduler Direct-SCAL with Gaudium's scale-up image. Discovery
//! is read-only. Explicit taps own their mailboxes after discovery finishes.
use crate::engine::direct_owner::WIDE_PATCH;
use crate::engine::shared::lease::Lease;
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

pub(in crate::engine) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Which reader of the reports a staged image has.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::engine) enum Reader {
    #[default]
    Compact,
    G2r1Parallel,
    G2r1Reports,
}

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

pub(in crate::engine) struct Profile {
    pub(in crate::engine) mme: MmeImage,
    pub(in crate::engine) nic: Release,
    pub(in crate::engine) plan: Plan,
}

impl Profile {
    /// `wide`: with 224 MiB for commands instead of 128 ([`Wide`]).
    pub(in crate::engine) fn verify(mme_path: &Path, nic_path: &Path, wide: bool) -> Result<Self> {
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
    pub(in crate::engine) fn from_dir(root: &Path) -> Result<Self> {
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

    pub(in crate::engine) fn active<'a>(&'a self, root: &Path) -> Result<g2cf_exec::firmware::Deployment<'a>> {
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

/// Everything [`open`] asks of the profile at `root` before it takes the card, for a worker that reads
/// the reports and inherits this process's environment. No card is opened.
// TODO(rusty-bends-overhaul): a profile that passes here passes every check of [`open`] ahead of the card.
pub(crate) fn preflight_worker(root: &Path) -> Result<()> {
    let profile = Profile::from_dir(root)?;
    check_reader(Reader::G2r1Reports, profile.mme)?;
    profile.active(root).map(drop)
}

/// Whether the profile at `root` is a [`Wide`] copy.
pub(crate) fn is_wide(root: &Path) -> Result<bool> {
    Ok(Profile::from_dir(root)?.plan.wide_shared())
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
        Self::staged(&Profile::of_images(root, true)?.plan)
    }

    /// A copy with the wide command area that holds what `plan` stages: its images and its patch.
    pub(crate) fn staged(plan: &Plan) -> Result<Self> {
        let copy = Self::fresh()?;
        plan.stage(&copy.profile, Path::new(STOCK_DIR))?;
        Ok(copy)
    }

    /// A copy, with the wide command area, of the profile at `root` for a process that opens the
    /// plain session of the Reports MME image (so without a reader, and no NIC image is used). Its
    /// images are those of `root`, its patch ([`WIDE_PATCH`]) is the one the SDK itself compares,
    /// byte for byte, before the card opens. Start the process on it with
    /// [`crate::engine::direct_owner::wide_environment`].
    // TODO(rusty-bends-overhaul): the copy holds the Reports image of this program's release and
    // the SDK's own wide patch for it, or it is not made.
    pub(crate) fn of_reports(root: &Path) -> Result<Self> {
        let from = root.join("images");
        let mme = from.join(mme_file()?.filename());
        let image = identify(&mme, &read(&mme, mme_file()?.size())?)?;
        if image != MmeImage::Reports {
            return Err(format!("{} is not the Reports MME image", mme.display()).into());
        }
        Self::plain(&from, g2cf_exec::runtime::dag_override(image, true))
    }

    /// A copy that holds the images in `from` and `patch` as its [`WIDE_PATCH`].
    fn plain(from: &Path, patch: &[u8]) -> Result<Self> {
        let copy = Self::fresh()?;
        let to = copy.profile.join("images");
        std::fs::create_dir(&copy.profile)?;
        std::fs::create_dir(&to)?;
        // (links stay links to the installed images; the files of the profile itself are copied)
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let (path, name) = (entry.path(), entry.file_name());
            if entry.file_type()?.is_symlink() {
                let target = std::fs::read_link(&path)?;
                std::os::unix::fs::symlink(if target.is_absolute() { target } else { from.join(target) }, to.join(name))?;
            } else {
                std::fs::copy(&path, to.join(name))?;
            }
        }
        std::fs::write(copy.profile.join(WIDE_PATCH), patch)?;
        Ok(copy)
    }

    /// A new, empty and locked copy in the directory for temporary files.
    fn fresh() -> Result<Self> {
        let dir = std::fs::canonicalize(std::env::temp_dir())?;
        sweep_stale_wide_dirs(&dir, pid_is_alive);
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let to = dir.join(format!("{WIDE_PREFIX}{}-{n}-{:x}", std::process::id(), std::time::UNIX_EPOCH.elapsed()?.as_nanos()));
        Ok(Self::create_locked(to)?)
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

pub(in crate::engine) fn open(
    root: &Path,
    reader: Reader,
    config: DagConfig,
    lease: &Lease,
    verified: &VerifiedArcs,
) -> Result<DagSession> {
    let profile = Profile::from_dir(root)?;
    check_reader(reader, profile.mme)?;
    let pool = super::session_size::profile(true, profile.plan.wide_shared());
    let reservation = super::session_size::reserved(config, pool)?;
    crate::engine::direct_hbm::check_free(&reservation, pool)?;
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

pub(in crate::engine) fn probe(root: &Path, h6: &Path) -> Result<()> {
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

#[cfg(test)]
#[path = "nic_profile_tests.rs"]
mod tests;

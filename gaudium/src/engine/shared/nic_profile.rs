//! A private folder of firmware images with the engine's own NIC image in it, checked before use.
//!
//! Stock-scheduler Direct-SCAL with Gaudium's scale-up image. Discovery
//! is read-only. Explicit taps own their mailboxes after discovery finishes.
use crate::engine::direct_owner::WIDE_PATCH;
use crate::engine::shared::{lease::Lease, private_dir::PrivateDir};
use crate::{
    engine::insight::direct::{
        profile::{Release, NAME},
        VerifiedArcs,
    },
    nic::{layout as fw, start::check_image},
    scal_fw::STOCK_DIR,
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
// TODO(proof #1217): only bytes with a digest the SDK names for an image are taken for it.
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
    // TODO(proof #1217): a profile is wide exactly if the patch the session opens on is.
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
    let ok = match reader {
        Reader::Compact => mme == MmeImage::Compact,
        Reader::G2r1Parallel | Reader::G2r1Reports => {
            matches!(mme, MmeImage::Reports | MmeImage::SramB)
        }
    };
    if !ok {
        let required = match reader {
            Reader::Compact => "Compact",
            Reader::G2r1Parallel | Reader::G2r1Reports => "Reports or SramB",
        };
        return Err(
            format!("Direct-SCAL reader {reader:?} requires {required}, got {mme:?}").into(),
        );
    }
    Ok(())
}

/// Whether the profile at `root` holds the Reports MME image and a pinned NIC image, for an owner
/// that routes experts. Its commands have the common room: only [`Wide`] makes the other kind, and
/// the plans count it for no other folder.
// TODO(proof #1217): a folder the operator names never opens with more commands than planned.
pub(crate) fn check_reports(root: &Path) -> Result<()> {
    Profile::of_images(root, false)?.check_reports(root)
}

/// [`check_reports`] of a worker's own profile, which may be the server's [`Wide`] copy.
pub(crate) fn check_worker_reports(root: &Path) -> Result<()> {
    Profile::from_dir(root)?.check_reports(root)
}

/// Verify a routed worker's own deployment against the common one the operator
/// named. Only the command area may differ, even if the NIC will sit idle.
// TODO(proof #1217): the two deployment checks authenticate the images compared here.
pub(crate) fn routed_worker_wide(named: &Path, staged: &Path) -> Result<bool> {
    let original = Profile::of_images(named, false)?;
    original.check_reports(named)?;
    if named == staged {
        return Ok(false);
    }
    let copy = Profile::from_dir(staged)?;
    copy.check_reports(staged)?;
    if !routed_copy_matches((original.mme, original.nic), (copy.mme, copy.nic), copy.plan.wide_shared()) {
        return Err("the routed worker needs a wide copy of the requested MME and NIC images".into());
    }
    Ok(true)
}

fn routed_copy_matches(named: (MmeImage, Release), staged: (MmeImage, Release), wide: bool) -> bool {
    let reports = matches!(named.0, MmeImage::Reports | MmeImage::SramB);
    crate::decisions::routed_copy_matches(wide, reports, named.0 == staged.0, named.1 == staged.1)
}

/// Everything [`open`] asks of the profile at `root` before it takes the card, for a worker that reads
/// the reports and inherits this process's environment. No card is opened.
// TODO(proof #1217): a profile that passes here passes every check of [`open`] ahead of the card.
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
const WIDE_PROFILE_SUBDIR: &str = "profile";

/// A private copy of a staged profile whose sessions have 224 MiB for commands instead of 128, for one
/// worker. It lies in the directory for temporary files (`<dir>/profile` beside an exclusively
/// locked `<dir>/.lock`) and goes when this value does, which must be after the worker's session.
// TODO(proof #1217): the copy holds an exclusive flock on `.lock` before staging
// `profile/` until after `Drop` removes the directory, outlives the session that opened on it, and
// its removal takes links, never the stock images they name.
pub(crate) struct Wide {
    profile: PathBuf,
    _dir: PrivateDir,
}

impl Wide {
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
    // TODO(proof #1217): the copy holds the Reports image of this program's release and
    // the SDK's own wide patch for it, or it is not made.
    pub(crate) fn of_reports(root: &Path) -> Result<Self> {
        let from = root.join("images");
        let mme = from.join(mme_file()?.filename());
        let image = identify(&mme, &read(&mme, mme_file()?.size())?)?;
        if !matches!(image, MmeImage::Reports | MmeImage::SramB) {
            return Err(format!("{} is not a G2R1 Reports or SramB MME image", mme.display()).into());
        }
        Self::plain(&from, g2cf_exec::runtime::dag_override(image, true))
    }

    /// A copy that holds the images in `from` and `patch` as its [`WIDE_PATCH`].
    pub(crate) fn plain(from: &Path, patch: &[u8]) -> Result<Self> {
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
        Ok(Self::within(PrivateDir::new(WIDE_PREFIX)?))
    }

    fn within(dir: PrivateDir) -> Self {
        Self { profile: dir.path().join(WIDE_PROFILE_SUBDIR), _dir: dir }
    }

    pub(crate) fn root(&self) -> &Path {
        &self.profile
    }
}

/// Whether the profile at `root` holds a NIC image beside its MME image.
pub(crate) fn holds_nic(root: &Path) -> bool {
    root.join("images").join(NAME).exists()
}

/// A plain deployment must match the worker's opener. With readers, verify both pinned images.
// TODO(proof #1217): an owner that routes experts is never started on another MME image.
pub(crate) fn check_routed(root: &Path, plain_sram_b: bool) -> Result<()> {
    if holds_nic(root) {
        return check_reports(root);
    }
    let image = mme_file()?;
    let path = root.join("images").join(image.filename());
    let bytes = read(&path, image.size())?;
    let kind = identify(&path, &bytes)?;
    if plain_sram_b && kind == MmeImage::SramB {
        return Ok(Overrides::new(Base::G2cfDag(kind)).image(Role::Mme)?.check(&bytes)?);
    }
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
// TODO(proof #1217): the images are verified before the first size is tried, and every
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

// TODO(proof #1217): The eight distinct sentinels fit inside their segments.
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

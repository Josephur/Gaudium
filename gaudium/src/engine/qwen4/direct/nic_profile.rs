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

/// A private copy of a staged profile whose sessions have 224 MiB for commands instead of 128, for one
/// worker. It lies in the directory for temporary files and goes when this value does, which must be
/// after the worker's session.
// TODO(rusty-bends-overhaul): the copy outlives the session that opened on it, and its removal takes
// links, never the stock images they name.
pub(crate) struct Wide(PathBuf);

impl Wide {
    /// The copy of the profile at `root`, whose images are checked first. The worker checks the copy
    /// again before it opens the card.
    pub(crate) fn of(root: &Path) -> Result<Self> {
        check_reports(root)?;
        let profile = Profile::of_images(root, true)?;
        let dir = std::fs::canonicalize(std::env::temp_dir())?;
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let to = dir.join(format!("gaudium-wide-{}-{n}-{:x}", std::process::id(), std::time::UNIX_EPOCH.elapsed()?.as_nanos()));
        // (the copy is new, so nothing of another process is removed if this fails)
        if to.symlink_metadata().is_ok() {
            return Err(format!("{} is there already", to.display()).into());
        }
        let copy = Self(to);
        profile.plan.stage(&copy.0, Path::new(STOCK_DIR))?;
        Ok(copy)
    }

    pub(crate) fn root(&self) -> &Path {
        &self.0
    }
}

impl Drop for Wide {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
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
        let dir = std::env::temp_dir().join(format!("gaudium-wide-test-{}", std::process::id()));
        let (stock, copy) = (dir.join("stock"), dir.join("copy"));
        std::fs::create_dir_all(&stock)?;
        std::fs::create_dir_all(copy.join("images"))?;
        std::fs::write(stock.join("a.bin"), "stock")?;
        std::os::unix::fs::symlink(stock.join("a.bin"), copy.join("images/a.bin"))?;
        std::os::unix::fs::symlink(&stock, copy.join("images/all"))?;
        drop(Wide(copy.clone()));
        assert!(copy.symlink_metadata().is_err());
        assert_eq!(std::fs::read_to_string(stock.join("a.bin"))?, "stock");
        Ok(std::fs::remove_dir_all(&dir)?)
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

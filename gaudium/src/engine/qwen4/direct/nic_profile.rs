//! Stock-scheduler Direct-SCAL with Gaudium's scale-up image. Discovery
//! is read-only. This owner never sends the NICs commands or HBM addresses.
use super::{device::Lease, options::Reader, resident::Result};
use crate::{
    nic::{layout as fw, start::check_image},
    synapse::scal_fw::STOCK_DIR,
};
use g2cf_exec::{
    firmware::{
        digest, Abi, Base, Choice, External, GuardedTag, Layout, MmeImage, NicDiscovery, Overrides,
        Plan, Role,
    },
    runtime::{
        custom::{self, NicBinding},
        dag::{DagConfig, DagSession},
    },
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use g2cf_proto::crypto::sha256;
use std::{cell::Cell, fs::File, io::Read, path::Path};

const RADAR_PROBES: &str = "4a379c81998a13e7d303bbc53345a9caf063bf3b263c7369bf68ed9bdcf0e8bb";
const FIVE_ROLES: &str = "ac358d80ca98eaf3a32e9191d08959f658add97884aef3a972e7c34e29984caa";
const NAME: &str = "eng_gaudium_nic.bin";
const WORDS: usize = 16;
const HEARTBEAT: usize = fw::block::HEARTBEAT as usize / 4;
const ARC: usize = fw::block::ARC_NUM as usize / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    RadarProbes,
    FiveRoles,
}

impl Release {
    // TODO(rusty-bends-overhaul): The complete image pin determines the ABI and every role.
    fn identify(hash: [u8; 32]) -> Result<Self> {
        for release in [Self::RadarProbes, Self::FiveRoles] {
            if hash == release.hash()? {
                return Ok(release);
            }
        }
        Err("unrecognized Gaudium NIC image digest".into())
    }

    fn hash(self) -> Result<[u8; 32]> {
        Ok(digest(match self {
            Self::RadarProbes => RADAR_PROBES,
            Self::FiveRoles => FIVE_ROLES,
        })?)
    }

    fn role(self, arc: u32) -> Result<u32> {
        use fw::*;
        Ok(match arc {
            ARC_RADAR => ROLE_RADAR,
            ARC_PROBES => ROLE_PROBES,
            ARC_WATCHDOG if self == Self::FiveRoles => ROLE_WATCHDOG,
            ARC_RECORDER if self == Self::FiveRoles => ROLE_RECORDER,
            ARC_PATCHER if self == Self::FiveRoles => ROLE_PATCHER,
            45..=68 => ROLE_IDLE,
            _ => return Err("outside the NIC ARC range".into()),
        })
    }

    fn select(self, mme: MmeImage) -> Result<Overrides> {
        let mut overrides = Overrides::new(Base::G2cfDag(mme));
        let nic = External::new(
            NAME,
            self.hash()?,
            Abi {
                magic: fw::MAGIC,
                version: fw::VERSION,
                caps: 0,
                control_offset: fw::BLOCK_OFF as u32,
            },
        )?
        .with_guarded_tag(GuardedTag {
            offset: 0x100,
            marker: fw::IMAGE_TAG_WORD,
        })?
        .with_nic_discovery(NicDiscovery {
            words: WORDS as u32,
            heartbeat_word: HEARTBEAT as u32,
        })?
        .with_zero_nic_kind(ARC as u32)?;
        overrides.set_layout(Layout::FullSram);
        overrides.set(Role::NicScaleUp, Choice::External(nic))?;
        Ok(overrides)
    }

    // TODO(rusty-bends-overhaul): Both samples must identify the same idle, healthy physical ARC.
    fn validate(self, arc: u32, first: &[u32], second: &[u32]) -> Result<()> {
        let role = self.role(arc)?;
        for s in [first, second] {
            // Word 9 is configured, 10..15 are fault registers and 15 counts answered requests.
            if s.len() != WORDS
                || s[..3] != [fw::MAGIC, fw::VERSION, fw::ST_RUN]
                || s[6..9] != [0x10000, arc, role]
                || s[9..].iter().any(|&w| w != 0)
            {
                return Err(format!(
                    "NIC ARC {arc} expected role {role} in clean idle state, got {s:x?}"
                )
                .into());
            }
        }
        if first[HEARTBEAT] == second[HEARTBEAT] || first[5] != second[5] {
            return Err(format!("NIC ARC {arc} stalled or restarted during discovery").into());
        }
        Ok(())
    }

    fn confirm(self, entry: &NicBinding<'_>) -> Result<()> {
        let s = entry.status;
        if entry.image.role() != Role::NicScaleUp
            || entry.image.sha256() != self.hash()?
            || s.cluster != "nic_scaleup"
            || s.kind != 0
            || s.canary != 0x10000
            || s.assertion != 0
            || s.exception != 0
        {
            return Err(format!("unexpected scale-up NIC status {s:?}").into());
        }
        self.validate(s.core.id(), &entry.first, &entry.second)
    }
}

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

struct Profile {
    mme: MmeImage,
    nic: Release,
    plan: Plan,
}

impl Profile {
    fn verify(mme_path: &Path, nic_path: &Path) -> Result<Self> {
        let mme_bytes = read(mme_path, mme_file()?.size())?;
        let nic_bytes = read(nic_path, fw::IMAGE_BYTES as usize)?;
        check_image(&nic_bytes)?;
        let nic = Release::identify(sha256(&nic_bytes))?;
        let hash = sha256(&mme_bytes);
        let mme = [MmeImage::Reports, MmeImage::Compact, MmeImage::SramB]
            .into_iter()
            .find(|&kind| {
                Overrides::new(Base::G2cfDag(kind))
                    .image(Role::Mme)
                    .is_ok_and(|img| img.sha256() == hash)
            })
            .ok_or("expected a pinned standalone Compact, Reports or SRAM B MME")?;
        let selection = nic.select(mme)?;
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

    fn from_dir(root: &Path) -> Result<Self> {
        let images = root.join("images");
        Self::verify(&images.join(mme_file()?.filename()), &images.join(NAME))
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
    ) -> Result<DagSession> {
        let deployed = self.active(root)?;
        lease.verify()?;
        let count = Cell::new(0);
        let active = Cell::new(0);
        // SAFETY: A fresh leased process selected a pinned, private full-SRAM
        // deployment. Both admitted NIC releases poll their own mailbox until
        // commanded. The callback only reads the published prefix. No CoreLink,
        // NIC command or NIC-visible buffer is created for this owner.
        let session = unsafe {
            custom::open_dag(&deployed, config, segment, |entry| {
                self.nic.confirm(&entry)?;
                count.set(count.get() + 1);
                active.set(active.get() + u32::from(entry.second[8] != fw::ROLE_IDLE));
                Ok(())
            })?
        };
        eprintln!("[gaudium] Direct-SCAL NIC {:?} with {:?} MME, verified {} scale-up ARCs ({} assigned roles), read-only, stock scale-out",
            self.nic, self.mme, count.get(), active.get());
        Ok(session)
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

pub(super) fn open(
    root: &Path,
    reader: Reader,
    config: DagConfig,
    lease: &Lease,
) -> Result<DagSession> {
    let profile = Profile::from_dir(root)?;
    check_reader(reader, profile.mme)?;
    profile.open(root, config, None, lease)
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
                let p = Profile::verify(Path::new(mme), Path::new(nic))?;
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
            [op, dest, h6] if op == "probe" => probe(Path::new(dest), Path::new(h6))?,
            _ => return Err("see --help for --q4-nic-profile stage, preflight or probe".into()),
        }
        Ok(())
    }
    run(args).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::firmware::Source;

    #[test]
    fn release_pins_constrain_the_cluster_and_each_discovery_field() -> Result<()> {
        for release in [Release::RadarProbes, Release::FiveRoles] {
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
    fn both_observations_must_be_clean_and_consistent() -> Result<()> {
        for release in [Release::RadarProbes, Release::FiveRoles] {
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
            if release == Release::FiveRoles {
                expected.extend([(47, 4), (48, 5), (68, 3)]);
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

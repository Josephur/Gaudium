//! Release pins and read-only discovery checks shared by Direct-SCAL owners.
use crate::nic::layout as fw;
use g2cf_exec::{
    firmware::{
        digest, Abi, Base, Choice, External, GuardedTag, Layout, MmeImage, NicDiscovery, Overrides,
        Role,
    },
    runtime::custom::NicBinding,
};
use g2cf_proto::crypto::sha256;
use std::cell::Cell;
use std::path::{Path, PathBuf};

thread_local! {
    /// Scoped radar capabilities resolved from the explicit NIC profile during parent/standalone
    /// planning (`None`: fall back to this worker's `direct_owner::staged_profile()`).
    static SCOPED_RADAR_CAPS: Cell<Option<u32>> = const { Cell::new(None) };
}

#[must_use]
pub(crate) struct RadarCapsGuard(Option<Option<u32>>);

impl Drop for RadarCapsGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            SCOPED_RADAR_CAPS.with(|c| c.set(prev));
        }
    }
}

/// Runs `f` with radar capabilities `caps` visible to Direct tap planning on this thread.
#[cfg(test)]
pub(crate) fn with_radar_caps<R>(caps: u32, f: impl FnOnce() -> R) -> R {
    let prev = SCOPED_RADAR_CAPS.with(|c| c.replace(Some(caps)));
    let _reset = RadarCapsGuard(Some(prev));
    f()
}

/// Enters a panic-safe scope with the radar capabilities of the staged NIC profile at `root`
/// (`None` or unrecognized profile fails closed to `0`). Performs zero filesystem I/O when
/// `--context-radar` is off.
pub(crate) fn enter_profile(root: Option<&Path>) -> RadarCapsGuard {
    if !crate::nic::options::get().radar {
        return RadarCapsGuard(None);
    }
    let caps = root
        .and_then(|p| Release::of_profile(p).ok())
        .map_or(0, Release::radar_caps);
    let prev = SCOPED_RADAR_CAPS.with(|c| c.replace(Some(caps)));
    RadarCapsGuard(Some(prev))
}

/// The effective NIC profile for a routed load, when it requested NIC readers.
pub(crate) fn routed_profile(requested: Option<&Path>) -> Option<PathBuf> {
    requested.and_then(|_| crate::engine::direct_owner::routed_nic_root())
}

/// Like [`enter_profile`], resolving the profile directory lazily only when `--context-radar` is
/// enabled so the radar-off path performs strictly zero filesystem or environment lookups.
pub(crate) fn enter_profile_lazy(resolve: impl FnOnce() -> Option<PathBuf>) -> RadarCapsGuard {
    if !crate::nic::options::get().radar {
        return RadarCapsGuard(None);
    }
    let root = resolve();
    enter_profile(root.as_deref())
}

/// Runs `f` with the radar capabilities of the staged NIC profile at `root`.
pub(crate) fn with_profile<R>(root: Option<&Path>, f: impl FnOnce() -> R) -> R {
    let _guard = enter_profile(root);
    f()
}

/// Like [`with_profile`], resolving `root` lazily only when `--context-radar` is enabled.
pub(crate) fn with_profile_lazy<R>(
    resolve: impl FnOnce() -> Option<PathBuf>,
    f: impl FnOnce() -> R,
) -> R {
    let _guard = enter_profile_lazy(resolve);
    f()
}

/// Radar capabilities (`fw::CAP_RADAR_*`) of the NIC profile in scope for the current Direct
/// planning call, failing closed to `0` when no recognized profile is staged.
pub(crate) fn current_radar_caps() -> u32 {
    if let Some(caps) = SCOPED_RADAR_CAPS.with(Cell::get) {
        return caps;
    }
    crate::engine::direct_owner::staged_profile()
        .and_then(|root| Release::of_profile(&root).ok())
        .map_or(0, Release::radar_caps)
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const RADAR_PROBES: &str = "4a379c81998a13e7d303bbc53345a9caf063bf3b263c7369bf68ed9bdcf0e8bb";
const FIVE_ROLES: &str = "ac358d80ca98eaf3a32e9191d08959f658add97884aef3a972e7c34e29984caa";
const OBSERVER: &str = "33ba639103de244b938a6d4ec81a0fa372cbd0ae325bbebe19c9fdc84def3130";
const LONG_RADAR: &str = "886e4b361c34bc92610cc791e5aaa06ce6c9306cb2fe7559273ea08ee2eef12e";
pub(crate) const NAME: &str = "eng_gaudium_nic.bin";
pub(crate) const WORDS: usize = 16;
const HEARTBEAT: usize = fw::block::HEARTBEAT as usize / 4;
const ARC: usize = fw::block::ARC_NUM as usize / 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release {
    RadarProbes,
    FiveRoles,
    Observer,
    /// The observer's roles; its radar also reads packed keys and sums up to 4,096 positions.
    LongRadar,
}

impl Release {
    pub(crate) const ALL: [Self; 4] = [Self::RadarProbes, Self::FiveRoles, Self::Observer, Self::LongRadar];

    // TODO(proof #1217): The complete image pin determines the ABI and every role.
    pub(crate) fn identify(hash: [u8; 32]) -> Result<Self> {
        for release in Self::ALL {
            if hash == release.hash()? {
                return Ok(release);
            }
        }
        Err("unrecognized Gaudium NIC image digest".into())
    }

    pub(crate) fn hash(self) -> Result<[u8; 32]> {
        Ok(digest(match self {
            Self::RadarProbes => RADAR_PROBES,
            Self::FiveRoles => FIVE_ROLES,
            Self::Observer => OBSERVER,
            Self::LongRadar => LONG_RADAR,
        })?)
    }

    pub(crate) fn has_observer(self) -> bool {
        matches!(self, Self::Observer | Self::LongRadar)
    }

    /// Radar capabilities (`fw::CAP_RADAR_*`) advertised by this pinned NIC image release.
    pub(crate) fn radar_caps(self) -> u32 {
        match self {
            Self::LongRadar => fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED,
            Self::RadarProbes | Self::FiveRoles | Self::Observer => 0,
        }
    }

    /// Identifies the pinned NIC image inside a staged profile directory (`<root>/images/eng_gaudium_nic.bin`).
    pub(crate) fn of_profile(root: &Path) -> Result<Self> {
        use std::io::Read;
        let path = root.join("images").join(NAME);
        let mut data = Vec::new();
        std::fs::File::open(&path)?
            .take(fw::IMAGE_BYTES + 1)
            .read_to_end(&mut data)?;
        if data.len() as u64 != fw::IMAGE_BYTES {
            return Err(format!("wrong NIC image size for {}", path.display()).into());
        }
        crate::nic::start::check_image(&data)
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        Self::identify(sha256(&data))
    }

    pub(crate) fn role(self, arc: u32) -> Result<u32> {
        use fw::*;
        Ok(match arc {
            ARC_RADAR => ROLE_RADAR,
            ARC_PROBES => ROLE_PROBES,
            ARC_WATCHDOG if self != Self::RadarProbes => ROLE_WATCHDOG,
            ARC_RECORDER if self != Self::RadarProbes => ROLE_RECORDER,
            ARC_PATCHER if self != Self::RadarProbes => ROLE_PATCHER,
            ARC_OBSERVER if self.has_observer() => ROLE_OBSERVER,
            45..=68 => ROLE_IDLE,
            _ => return Err("outside the NIC ARC range".into()),
        })
    }

    pub(crate) fn check_requested(self) -> Result<()> {
        if crate::nic::options::get().observatory && !self.has_observer() {
            return Err("Direct observatory needs the observer NIC image. Restage the Direct NIC profile".into());
        }
        Ok(())
    }

    pub(crate) fn select(self, mme: MmeImage) -> Result<Overrides> {
        self.with_base(Base::G2cfDag(mme))
    }

    pub(crate) fn stock_mme(self) -> Result<Overrides> {
        self.with_base(Base::Stock)
    }

    fn with_base(self, base: Base) -> Result<Overrides> {
        let mut overrides = Overrides::new(base);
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

    // TODO(proof #1217): Both samples must identify the same idle, healthy physical ARC.
    pub(crate) fn validate(self, arc: u32, first: &[u32], second: &[u32]) -> Result<()> {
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

    pub(crate) fn confirm(self, entry: &NicBinding<'_>) -> Result<()> {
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

/// A single owner collects these while the SDK validates the live inventory.
/// A bind consumes the discovery result, even if configuration fails.
#[derive(Default)]
pub(crate) struct VerifiedArcs {
    observed: Cell<u32>,
    release: Cell<Option<Release>>,
}

impl VerifiedArcs {
    /// Call only from this session's read-only custom DAG callback.
    pub(crate) fn confirmed(&self, entry: &NicBinding<'_>) -> Result<()> {
        let release = Release::identify(entry.image.sha256())?;
        release.confirm(entry)?;
        let bit = 1_u32 << (entry.status.core.id() - fw::ARC_RADAR);
        if self.release.get().is_some_and(|r| r != release) || self.observed.get() & bit != 0 {
            return Err("inconsistent Direct NIC discovery".into());
        }
        self.release.set(Some(release));
        self.observed.set(self.observed.get() | bit);
        Ok(())
    }

    // TODO(proof #1217): The owner may send work only to an
    // independently authenticated physical ARC with the requested role and
    // pinned radar capabilities.
    pub(super) fn take(
        &self,
        radar: bool,
        radar_caps: u32,
        probes: bool,
        observer: bool,
    ) -> std::result::Result<(), String> {
        let mask = self.observed.take();
        let release = self.release.take().ok_or("missing Direct NIC discovery")?;
        for (needed, arc, role) in [
            (radar, fw::ARC_RADAR, fw::ROLE_RADAR),
            (probes, fw::ARC_PROBES, fw::ROLE_PROBES),
            (observer, fw::ARC_OBSERVER, fw::ROLE_OBSERVER),
        ] {
            if needed
                && (mask & (1 << (arc - fw::ARC_RADAR)) == 0
                    || release.role(arc).ok() != Some(role))
            {
                return Err(format!(
                    "Direct NIC ARC {arc} was not authenticated for role {role}"
                ));
            }
        }
        if radar && release.radar_caps() & radar_caps != radar_caps {
            return Err(format!(
                "Direct NIC release {release:?} lacks required radar capabilities (need {radar_caps:#x}, has {:#x}). Restage the Direct NIC profile with the LongRadar image",
                release.radar_caps()
            ));
        }
        Ok(())
    }

    /// As [`Self::take`] for the radar and the probes. Whether the watchdog's core was confirmed in its role too.
    pub(super) fn take_with_watchdog(&self) -> std::result::Result<bool, String> {
        let (mask, release) = (self.observed.get(), self.release.get());
        self.take(true, 0, true, false)?;
        let role = release.and_then(|r| r.role(fw::ARC_WATCHDOG).ok());
        Ok(mask & (1 << (fw::ARC_WATCHDOG - fw::ARC_RADAR)) != 0 && role == Some(fw::ROLE_WATCHDOG))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::runtime::topology::ArcStatus;
    use g2cf_proto::topology::ArcCore;

    fn discover(v: &VerifiedArcs, release: Release, arc: u32) -> Result<()> {
        let image = release.select(MmeImage::Reports)?.image(Role::NicScaleUp)?;
        let status = ArcStatus {
            core: ArcCore::new(arc).unwrap(),
            cluster: "nic_scaleup",
            rank: arc - fw::ARC_RADAR,
            canary: 0x10000,
            heartbeat: 1,
            kind: 0,
            assertion: 0,
            exception: 0,
        };
        let mut first = vec![0; WORDS];
        first[..9].copy_from_slice(&[
            fw::MAGIC,
            fw::VERSION,
            fw::ST_RUN,
            1,
            18,
            4,
            0x10000,
            arc,
            release.role(arc)?,
        ]);
        let mut second = first.clone();
        second[HEARTBEAT] += 1;
        v.confirmed(&NicBinding {
            image: &image,
            status: &status,
            first,
            second,
        })
    }

    #[test]
    fn a_bind_consumes_its_own_discovery_even_when_a_requested_core_is_absent() {
        for release in Release::ALL {
            let v = VerifiedArcs::default();
            assert!(v.take(true, 0, true, false).is_err());
            discover(&v, release, fw::ARC_RADAR).unwrap();
            assert!(v.take(true, 0, true, false).is_err());
            assert!(v.take(true, 0, false, false).is_err());
            discover(&v, release, fw::ARC_PROBES).unwrap();
            v.take(false, 0, true, false).unwrap();
            for arc in 45..=68 {
                discover(&v, release, arc).unwrap();
            }
            v.take(true, 0, true, false).unwrap();
            assert!(v.take(true, 0, true, false).is_err());
        }
    }

    #[test]
    fn observer_needs_both_its_pin_and_its_own_discovery() {
        let v = VerifiedArcs::default();
        for image in Release::ALL {
            discover(&v, image, fw::ARC_RADAR).unwrap();
            assert!(v.take(false, 0, false, true).is_err());
            discover(&v, image, fw::ARC_OBSERVER).unwrap();
            assert_eq!(v.take(false, 0, false, true).is_ok(), image.has_observer());
            assert!(v.take(false, 0, false, true).is_err());
        }
    }

    #[test]
    fn wide_and_packed_radar_require_long_radar_pin() {
        let v = VerifiedArcs::default();
        for release in Release::ALL {
            for need in [
                fw::CAP_RADAR_WIDE,
                fw::CAP_RADAR_PACKED,
                fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED,
            ] {
                discover(&v, release, fw::ARC_RADAR).unwrap();
                let res = v.take(true, need, false, false);
                assert_eq!(
                    res.is_ok(),
                    release == Release::LongRadar,
                    "release={release:?} need={need:#x} res={res:?}"
                );
                assert!(v.take(true, 0, false, false).is_err(), "discovery must be consumed on both pass and fail");
            }
        }
    }

    #[test]
    fn reject_mixed_and_duplicate_discovery() {
        let v = VerifiedArcs::default();
        discover(&v, Release::FiveRoles, fw::ARC_RADAR).unwrap();
        assert!(discover(&v, Release::FiveRoles, fw::ARC_RADAR).is_err());
        assert!(discover(&v, Release::RadarProbes, fw::ARC_PROBES).is_err());
        assert!(v.take(true, 0, true, false).is_err());
    }

    #[test]
    fn scoped_radar_caps_restores_previous_value_and_fails_closed() {
        assert_eq!(current_radar_caps(), 0);
        assert!(Release::of_profile(Path::new("/nonexistent/direct/nic/profile")).is_err());
        assert_eq!(Release::RadarProbes.radar_caps(), 0);
        assert_eq!(Release::FiveRoles.radar_caps(), 0);
        assert_eq!(Release::Observer.radar_caps(), 0);
        assert_eq!(
            Release::LongRadar.radar_caps(),
            fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED
        );
        with_radar_caps(fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED, || {
            assert_eq!(current_radar_caps(), fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED);
            with_radar_caps(fw::CAP_RADAR_WIDE, || {
                assert_eq!(current_radar_caps(), fw::CAP_RADAR_WIDE);
            });
            assert_eq!(current_radar_caps(), fw::CAP_RADAR_WIDE | fw::CAP_RADAR_PACKED);
        });
        assert_eq!(current_radar_caps(), 0);
        let called = Cell::new(false);
        with_profile_lazy(
            || {
                called.set(true);
                Some(PathBuf::from("/nonexistent/direct/nic/profile"))
            },
            || assert_eq!(current_radar_caps(), 0),
        );
        assert!(!called.get(), "with_profile_lazy must not resolve profile when --context-radar is off");
    }
}

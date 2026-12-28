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
fn a_plain_copy_holds_the_images_and_the_wide_patch_its_worker_is_started_on() -> Result<()> {
    use crate::engine::direct_owner::{wide_commands_of, wide_environment, CommandArea};
    let nanos = std::time::UNIX_EPOCH.elapsed()?.as_nanos();
    let dir = std::env::temp_dir().join(format!("gaudium-plain-test-{}-{nanos:x}", std::process::id()));
    let (stock, images) = (dir.join("stock"), dir.join("profile/images"));
    std::fs::create_dir_all(&stock)?;
    std::fs::create_dir_all(&images)?;
    std::fs::write(stock.join("a.bin"), "stock")?;
    std::fs::write(images.join("mme.bin"), "own")?;
    std::os::unix::fs::symlink(stock.join("a.bin"), images.join("a.bin"))?;
    std::os::unix::fs::symlink("mme.bin", images.join("b.bin"))?;
    let patch = g2cf_exec::runtime::dag_override(MmeImage::Reports, true);
    assert_ne!(patch, g2cf_exec::runtime::dag_override(MmeImage::Reports, false));
    let copy = Wide::plain(&images, patch)?;
    let root = copy.root().to_path_buf();
    assert_eq!(std::fs::read(root.join(WIDE_PATCH))?, patch);
    assert!(!root.join("images/mme.bin").symlink_metadata()?.file_type().is_symlink());
    for (name, holds) in [("mme.bin", "own"), ("a.bin", "stock"), ("b.bin", "own")] {
        assert_eq!(std::fs::read_to_string(root.join("images").join(name))?, holds, "{name}");
    }
    assert_eq!(std::fs::read_link(root.join("images/a.bin"))?, stock.join("a.bin"));
    // The worker started on the copy finds the 96 MiB more by the two names it is given.
    let mut cmd = std::process::Command::new("worker");
    wide_environment(&mut cmd, &root);
    let named = |name: &str| cmd.get_envs().find(|(k, _)| *k == name).and_then(|(_, v)| v).map(PathBuf::from);
    let (config, bin) = (named("SCAL_CFG_OVERRIDE_PATH"), named("HABANA_SCAL_BIN_PATH"));
    assert_eq!(wide_commands_of(config.as_deref(), bin.as_deref()), CommandArea::WIDE);
    drop(copy);
    assert!(root.symlink_metadata().is_err());
    assert_eq!(std::fs::read_to_string(stock.join("a.bin"))?, "stock");
    assert_eq!(std::fs::read_to_string(images.join("mme.bin"))?, "own");
    // A profile without the Reports image of this release gets no copy.
    assert!(Wide::of_reports(&dir.join("profile")).is_err());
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

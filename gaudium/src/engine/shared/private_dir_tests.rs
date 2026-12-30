//! Tests of the private temporary folders and of what a dead process left.

use super::*;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// The prefix of one user of these directories.
const WIDE: &str = "gaudium-wide-";

#[test]
fn parse_pid_accepts_only_canonical_positive_pid_with_suffix() {
    use std::ffi::OsStr;
    assert_eq!(parse_pid(WIDE, OsStr::new("gaudium-wide-1-0-1")), Some(1));
    assert_eq!(parse_pid(WIDE, OsStr::new("gaudium-wide-99999999-0-1")), Some(99_999_999));
    assert_eq!(parse_pid(WIDE, OsStr::new("gaudium-wide-42-12-abcdef")), Some(42));
    assert_eq!(parse_pid(WIDE, OsStr::new("gaudium-wide-4294967295-x")), Some(u32::MAX));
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
        assert_eq!(parse_pid(WIDE, OsStr::new(bad)), None, "{bad}");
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
    std::fs::write(dead_dir.join(LOCK), "")?;
    std::fs::write(dead_dir.join("profile/config.json"), "{}")?;
    std::os::unix::fs::symlink(external_stock.join("a.bin"), dead_dir.join("profile/images/a.bin"))?;
    std::os::unix::fs::symlink(&external_stock, dead_dir.join("profile/images/all"))?;

    let dead_dir_2 = root.join("gaudium-wide-99999998-1-abc");
    std::fs::create_dir_all(&dead_dir_2)?;
    std::fs::write(dead_dir_2.join(LOCK), "")?;

    let live_self_dir = root.join(format!("gaudium-wide-{self_pid}-0-1"));
    std::fs::create_dir_all(&live_self_dir)?;
    std::fs::write(live_self_dir.join(LOCK), "")?;

    let live_other_dir = root.join(format!("gaudium-wide-{other_live_pid}-0-1"));
    std::fs::create_dir_all(&live_other_dir)?;
    std::fs::write(live_other_dir.join(LOCK), "")?;

    let symlink_to_dir = root.join("gaudium-wide-99999997-0-1");
    std::os::unix::fs::symlink(&external_target, &symlink_to_dir)?;

    let dangling_symlink = root.join("gaudium-wide-99999996-0-1");
    std::os::unix::fs::symlink(base.join("does-not-exist"), &dangling_symlink)?;

    let regular_file = root.join("gaudium-wide-99999995-0-1");
    std::fs::write(&regular_file, "file")?;

    let nested_dead = root.join("unrelated/gaudium-wide-99999994-0-1");
    std::fs::create_dir_all(&nested_dead)?;
    std::fs::write(nested_dead.join(LOCK), "")?;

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
        std::fs::write(dir.join(LOCK), "")?;
    }

    // Predicate intentionally reports only `other_live_pid` alive; `self_pid` must still be
    // preserved unconditionally.
    sweep_stale_at(&root, WIDE, SystemTime::now(), LEGACY_MAX_AGE, |pid| pid == other_live_pid);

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
    let held_wide = PrivateDir::create_locked(held_dir.clone())?;

    // 2. Lock free + absent PID -> goes.
    let free_dead_dir = root.join("gaudium-wide-99999988-0-1");
    std::fs::create_dir_all(&free_dead_dir)?;
    std::fs::write(free_dead_dir.join(LOCK), "")?;

    // 3. Lock free + live PID -> stays.
    let free_live_dir = root.join(format!("gaudium-wide-{other_live_pid}-0-1"));
    std::fs::create_dir_all(&free_live_dir)?;
    std::fs::write(free_live_dir.join(LOCK), "")?;

    // 4. Symlink `.lock` -> stays (never followed, target untouched).
    let symlink_lock_dir = root.join("gaudium-wide-99999987-0-1");
    std::fs::create_dir_all(&symlink_lock_dir)?;
    std::os::unix::fs::symlink(&external_lock, symlink_lock_dir.join(LOCK))?;

    // 5. Unexpected `.lock` kind (directory) -> stays conservatively.
    let dir_lock_dir = root.join("gaudium-wide-99999986-0-1");
    std::fs::create_dir_all(dir_lock_dir.join(LOCK))?;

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
    sweep_stale_at(&root, WIDE, now - Duration::from_secs(60), LEGACY_MAX_AGE, |p| p == other_live_pid);
    assert!(legacy_dead_dir.is_dir(), "future mtime must be preserved conservatively");
    assert!(free_dead_dir.symlink_metadata().is_err());
    assert!(held_dir.is_dir());
    assert!(free_live_dir.is_dir());
    assert!(symlink_lock_dir.is_dir());
    assert!(dir_lock_dir.is_dir());
    assert!(legacy_live_dir.is_dir());

    sweep_stale_at(&root, WIDE, now + Duration::from_secs(3600), LEGACY_MAX_AGE, |p| p == other_live_pid);
    assert!(legacy_dead_dir.is_dir(), "lockless dir younger than 7 days must stay");

    // Second pass past 7 days:
    // - `legacy_dead_dir` goes (lockless + >7 days + dead PID).
    // - `legacy_live_dir` stays (live PID even past 7 days).
    // - `held_dir`, `symlink_lock_dir`, `dir_lock_dir` stay even past 7 days.
    let past_seven_days = now + LEGACY_MAX_AGE + Duration::from_secs(60);
    sweep_stale_at(&root, WIDE, past_seven_days, LEGACY_MAX_AGE, |p| p == other_live_pid);
    assert!(legacy_dead_dir.symlink_metadata().is_err());
    assert!(legacy_live_dir.is_dir());
    assert!(held_dir.is_dir());
    assert!(free_live_dir.is_dir());
    assert!(symlink_lock_dir.is_dir());
    assert!(symlink_lock_dir.join(LOCK).symlink_metadata()?.file_type().is_symlink());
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
    sweep_stale_at(&base.join("missing"), WIDE, SystemTime::now(), LEGACY_MAX_AGE, |_| false);

    std::fs::create_dir_all(&base)?;
    let locked = base.join("gaudium-wide-99999991-0-1");
    let removable = base.join("gaudium-wide-99999990-0-1");
    std::fs::create_dir_all(&locked)?;
    std::fs::write(locked.join(LOCK), "")?;
    std::fs::write(locked.join("inner"), "x")?;
    std::fs::create_dir_all(&removable)?;
    std::fs::write(removable.join(LOCK), "")?;

    let is_root = std::fs::metadata("/proc/self").is_ok_and(|m| m.uid() == 0);
    if !is_root {
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555))?;
    }
    sweep_stale_at(&base, WIDE, SystemTime::now(), LEGACY_MAX_AGE, |_| false);
    assert!(removable.symlink_metadata().is_err());
    if !is_root {
        assert!(locked.is_dir());
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))?;
    }

    Ok(std::fs::remove_dir_all(&base)?)
}

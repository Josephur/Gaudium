use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::verified::{rt_gone_after, rt_off_disk_bytes, rt_on_disk_bytes, rt_recheck};

use super::walk::{scan, walk, FileStat};
use super::*;

use crate::synapse::recipe_cache::{sha256_hex, RecipeCache};
use std::fs::File;

const H1: &str = "0123456789abcdef";
const H2: &str = "fedcba9876543210";
const H3: &str = "00112233445566aa";
const DAY: u64 = 86_400;
const NOW: u64 = 1_800_000_000;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-trim-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn set_time(path: &Path, secs: u64) {
    File::open(path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(secs))
        .unwrap();
}

/// An entry of `bytes` recipe bytes whose files were last touched at `used`.
fn entry(dir: &Path, name: &str, hash: &str, bytes: usize, used: u64) {
    let r = dir.join(format!("{name}-{hash}.recipe"));
    let m = dir.join(format!("{name}-{hash}.sha256"));
    let body = vec![b'x'; bytes];
    fs::write(&r, &body).unwrap();
    fs::write(&m, format!("{}\n", sha256_hex(&body))).unwrap();
    set_time(&r, used);
    set_time(&m, used);
}

fn exists(dir: &Path, f: &str) -> bool {
    dir.join(f).exists()
}

fn opts(target: u64, keep: u64) -> TrimOptions {
    TrimOptions {
        target_bytes: target,
        keep_secs: keep,
        dry_run: false,
    }
}

#[test]
fn names_that_are_entries() {
    assert_eq!(
        parse_entry_file("qwen-step-0123456789abcdef.recipe"),
        Some(("qwen-step-0123456789abcdef", EntryFile::Recipe))
    );
    assert_eq!(
        parse_entry_file("a-0123456789abcdef.sha256"),
        Some(("a-0123456789abcdef", EntryFile::Sidecar))
    );
    for other in [
        "dspine-tables-0123456789abcdef.bin",
        "a-0123456789abcdef.tmp",
        "a-0123456789ABCDEF.recipe",
        "a-0123456789abcde.recipe",
        "-0123456789abcdef.recipe",
        "0123456789abcdef.recipe",
        "a-0123456789abcdefg.recipe",
        "notes.recipe",
    ] {
        assert_eq!(parse_entry_file(other), None, "{other}");
    }
}

#[test]
fn evicts_least_recently_used_first_until_within_budget() {
    let d = tmp("lru");
    let sha = 65; // sidecar: 64 hex digits and a newline
    entry(&d, "old", H1, 1000, NOW - 30 * DAY);
    entry(&d, "mid", H2, 1000, NOW - 20 * DAY);
    entry(&d, "new", H3, 1000, NOW - 10 * DAY);
    let rep = trim_at(&d, &opts(2 * (1000 + sha), DAY), NOW, false).unwrap();
    assert_eq!(rep.entries, 3);
    assert_eq!(rep.evicted, 1);
    assert_eq!(rep.freed_bytes, 1000 + sha);
    assert_eq!(rep.bytes_after, 2 * (1000 + sha));
    assert!(!exists(&d, &format!("old-{H1}.recipe")));
    assert!(!exists(&d, &format!("old-{H1}.sha256")));
    assert!(exists(&d, &format!("mid-{H2}.recipe")));
    assert!(exists(&d, &format!("new-{H3}.recipe")));
    // a hit refreshes the sidecar alone: that entry is now the most recent one
    set_time(&d.join(format!("mid-{H2}.sha256")), NOW - 5 * DAY);
    let rep = trim_at(&d, &opts(1000 + sha, DAY), NOW, false).unwrap();
    assert_eq!(rep.evicted, 1);
    assert!(exists(&d, &format!("mid-{H2}.recipe")));
    assert!(!exists(&d, &format!("new-{H3}.recipe")));
    // within budget: nothing goes
    let rep = trim_at(&d, &opts(1 << 30, 0), NOW, false).unwrap();
    assert_eq!((rep.evicted, rep.freed_bytes), (0, 0));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn removes_pairs_and_orphans_and_leaves_other_files() {
    let d = tmp("pairs");
    entry(&d, "a", H1, 500, NOW - 9 * DAY);
    fs::write(d.join(format!("lone-{H2}.recipe")), b"r").unwrap();
    set_time(&d.join(format!("lone-{H2}.recipe")), NOW - 9 * DAY);
    fs::write(d.join(format!("side-{H3}.sha256")), b"s").unwrap();
    set_time(&d.join(format!("side-{H3}.sha256")), NOW - 9 * DAY);
    let others = [
        "dspine-tables-0123456789abcdef.bin",
        "a-0123456789abcdef.tmp",
        "README",
        "x-0123456789ABCDEF.recipe",
    ];
    for f in others {
        fs::write(d.join(f), vec![0u8; 4096]).unwrap();
        set_time(&d.join(f), NOW - 400 * DAY);
    }
    // a directory and a link at an entry's recipe path, each beside a real sidecar: the
    // sidecars go, the directory and the link (and the link's target) stay
    fs::create_dir(d.join(format!("dir-{H1}.recipe"))).unwrap();
    fs::write(d.join(format!("dir-{H1}.sha256")), b"s").unwrap();
    set_time(&d.join(format!("dir-{H1}.sha256")), NOW - 9 * DAY);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(d.join("README"), d.join(format!("link-{H2}.recipe")))
            .unwrap();
        fs::write(d.join(format!("link-{H2}.sha256")), b"s").unwrap();
        set_time(&d.join(format!("link-{H2}.sha256")), NOW - 9 * DAY);
    }
    let rep = trim_at(&d, &opts(0, 0), NOW, false).unwrap();
    let sidecar_only = if cfg!(unix) { 2 } else { 1 };
    assert_eq!(rep.entries, 3 + sidecar_only);
    assert_eq!(rep.evicted, 3 + sidecar_only);
    assert_eq!(rep.bytes_after, 0);
    assert!(rep.errors.is_empty(), "{:?}", rep.errors);
    assert!(!exists(&d, &format!("a-{H1}.recipe")) && !exists(&d, &format!("a-{H1}.sha256")));
    assert!(!exists(&d, &format!("lone-{H2}.recipe")));
    assert!(!exists(&d, &format!("side-{H3}.sha256")));
    for f in others {
        assert!(exists(&d, f), "{f} must stay");
    }
    assert!(d.join(format!("dir-{H1}.recipe")).is_dir());
    assert!(!exists(&d, &format!("dir-{H1}.sha256")));
    #[cfg(unix)]
    {
        assert!(fs::symlink_metadata(d.join(format!("link-{H2}.recipe"))).is_ok());
        assert!(!exists(&d, &format!("link-{H2}.sha256")));
        assert_eq!(rep.unknown_files, 6);
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn concurrent_recipe_writers_publish_only_complete_entries() {
    let root = tmp("publish");
    let cache = RecipeCache::at_dir(&root);
    let fp = format!("{H1}{}", "0".repeat(48));
    let other = format!("{H2}{}", "0".repeat(48));
    let writer = cache.test_compile_lock(&fp);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert!(cache.try_compile_lock(&fp).unwrap().is_none());
            let _other_writer = cache.test_compile_lock(&other);
        }).join().unwrap();
        cache.publish(&writer, "step", &fp, |path| {
            fs::write(path, b"complete")?;
            assert!(!cache.contains_verified("step", &fp));
            cache.reclaim_abandoned_stages()?;
            assert!(path.exists());
            Ok(())
        }).unwrap();
    });
    drop(writer);
    let writer = cache.test_compile_lock(&fp);
    assert!(cache.contains_verified("step", &fp));
    assert!(!cache.contains_verified("step", &other));
    let published = cache.recipe_path("step", &fp).unwrap();
    assert_eq!(fs::read(&published).unwrap(), b"complete");
    let failed = cache.publish(&writer, "step", &fp, |path| {
        fs::write(path, b"partial")?;
        Err(io::Error::other("interrupted serialization"))
    });
    assert!(failed.is_err());
    assert!(cache.contains_verified("step", &fp));
    assert_eq!(fs::read(&published).unwrap(), b"complete");

    // A failed process leaves its staged file in the shard directory. As long as a
    // writer holds the shard the sweep leaves it alone, then removes it on the next pass.
    let orphan = root.join(".compile-locks").join(format!("{}.stage", &fp[..2]));
    fs::create_dir(&orphan).unwrap();
    cache.reclaim_abandoned_stages().unwrap();
    assert!(orphan.is_dir());
    drop(writer);
    cache.reclaim_abandoned_stages().unwrap();
    assert!(!orphan.exists());

    fs::write(&published, b"corrupt").unwrap();
    assert!(!cache.contains_verified("step", &fp));
    let rep = trim_at(&root, &opts(0, 0), u64::MAX / 2, true).unwrap();
    assert_eq!(rep.evicted, 1, "preparation and verification leave the entry evictable");
    let _ = fs::remove_dir_all(root);
}

#[test]
fn an_offcard_writer_wait_has_a_deadline_and_observes_shutdown() {
    let root = tmp("lock-deadline");
    let cache = RecipeCache::at_dir(&root);
    let fp = format!("{H1}{}", "0".repeat(48));
    let writer = cache.test_compile_lock(&fp);
    let deadline = std::time::Instant::now() + Duration::from_millis(25);
    assert!(cache.compile_lock_until(&fp, deadline, || false).unwrap().is_none());
    assert!(std::time::Instant::now() >= deadline);
    drop(writer);
    assert!(cache.compile_lock_until(&fp, deadline, || true).unwrap().is_none());
    assert!(cache.try_compile_lock(&fp).unwrap().is_some());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn keep_window_and_clock_skew_protect() {
    let d = tmp("keep");
    entry(&d, "recent", H1, 100, NOW - 3600);
    entry(&d, "ahead", H2, 100, NOW + DAY);
    entry(&d, "stale", H3, 100, NOW - 3 * DAY);
    let rep = trim_at(&d, &opts(0, DAY), NOW, false).unwrap();
    assert_eq!(rep.evicted, 1);
    assert_eq!(rep.protected_over_budget, 2);
    assert!(rep.bytes_after > 0, "over budget, and says so");
    assert!(exists(&d, &format!("recent-{H1}.recipe")));
    assert!(exists(&d, &format!("ahead-{H2}.recipe")));
    assert!(!exists(&d, &format!("stale-{H3}.recipe")));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn dry_run_removes_nothing_and_reports_the_same() {
    let d = tmp("dry");
    entry(&d, "a", H1, 300, NOW - 9 * DAY);
    entry(&d, "b", H2, 300, NOW - 8 * DAY);
    entry(&d, "c", H3, 300, NOW - 1);
    let mut o = opts(0, DAY);
    o.dry_run = true;
    let dry = trim_at(&d, &o, NOW, false).unwrap();
    for s in ["a", "b", "c"] {
        let h = [H1, H2, H3][(s.as_bytes()[0] - b'a') as usize];
        assert!(
            exists(&d, &format!("{s}-{h}.recipe")) && exists(&d, &format!("{s}-{h}.sha256"))
        );
    }
    assert!(dry.summary(&d, &o).contains("would free"));
    o.dry_run = false;
    let real = trim_at(&d, &o, NOW, false).unwrap();
    assert_eq!(
        (
            dry.evicted,
            dry.freed_bytes,
            dry.bytes_after,
            dry.protected_over_budget
        ),
        (
            real.evicted,
            real.freed_bytes,
            real.bytes_after,
            real.protected_over_budget
        )
    );
    assert_eq!(real.evicted, 2);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn entries_this_process_holds_are_kept() {
    let d = tmp("inuse");
    let name = "trim-inuse-test";
    entry(&d, name, H1, 100, NOW - 9 * DAY);
    let cache = RecipeCache::at_dir(&d);
    let fp = format!("{H1}{}", "0".repeat(48));
    assert!(cache.lookup_verified(name, &fp).is_some());
    // the hit refreshed the sidecar's time: protected by the window as well as held
    let rep = trim_at(&d, &opts(0, 0), NOW + 100 * DAY, true).unwrap();
    assert_eq!((rep.evicted, rep.protected_over_budget), (0, 1));
    // another process does not hold it
    let rep = trim_at(&d, &opts(0, 0), NOW + 100 * DAY, false).unwrap();
    assert_eq!(rep.evicted, 1);
    assert!(cache.lookup_verified(name, &fp).is_none());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn hit_refreshes_recency_without_atime() {
    let d = tmp("touch");
    let name = "trim-touch-test";
    entry(&d, name, H2, 10, NOW - 50 * DAY);
    let cache = RecipeCache::at_dir(&d);
    let fp = format!("{H2}{}", "1".repeat(48));
    let before = SystemTime::now() - Duration::from_secs(5);
    assert!(cache.lookup_verified(name, &fp).is_some());
    let m = fs::metadata(d.join(format!("{name}-{H2}.sha256"))).unwrap();
    assert!(m.modified().unwrap() >= before);
    let _ = fs::remove_dir_all(&d);
}

/// A trim in another process running against loads: every load is a verified hit or a clean
/// miss, and the bytes of a hit are whole. Runs until both outcomes were seen.
#[test]
fn load_racing_a_trim_misses_cleanly() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let d = tmp("race");
    let cache = RecipeCache::at_dir(&d);
    let names: Vec<String> = (0..8).map(|i| format!("race{i}")).collect();
    let fp = format!("{H3}{}", "2".repeat(48));
    struct StopTrim<'a>(&'a AtomicBool);
    impl Drop for StopTrim<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let stop = AtomicBool::new(false);
    let (mut hits, mut misses, mut rounds) = (0u64, 0u64, 0usize);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                trim_at(&d, &opts(0, 0), u64::MAX / 2, false).unwrap();
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let _stop_on_scope_exit = StopTrim(&stop);
        while rounds < 20_000 && (hits < 20 || misses < 20) {
            let n = &names[rounds % names.len()];
            let body = vec![(rounds % 251) as u8; 2048];
            rounds += 1;
            let writer = cache.test_compile_lock(&fp);
            let _ = cache.publish(&writer, n, &fp, |path| fs::write(path, &body));
            match cache.lookup_verified(n, &fp) {
                // the load reads the file again by its path: gone is a miss
                Some(p) => match fs::read(&p) {
                    Ok(b) => {
                        assert_eq!(b, body, "a hit is the whole recipe");
                        hits += 1;
                    }
                    Err(e) => {
                        assert_eq!(e.kind(), io::ErrorKind::NotFound);
                        misses += 1;
                    }
                },
                None => misses += 1,
            }
        }
    });
    assert!(
        hits > 0 && misses > 0,
        "{hits} hits, {misses} misses in {rounds} rounds"
    );
    let _ = fs::remove_dir_all(&d);
}

/// Each point where a trim can remove an entry under a load: before the sidecar is read,
/// between the sidecar and the recipe, and after the check (the load by path).
#[test]
fn a_removed_entry_is_a_miss_at_every_step_of_a_load() {
    let d = tmp("steps");
    let cache = RecipeCache::at_dir(&d);
    let fp = format!("{H1}{}", "3".repeat(48));
    let (r, m) = (
        d.join(format!("s-{H1}.recipe")),
        d.join(format!("s-{H1}.sha256")),
    );
    entry(&d, "s", H1, 64, NOW);
    fs::remove_file(&m).unwrap(); // sidecar gone first, as a trim removes it
    assert!(cache.lookup_verified("s", &fp).is_none());
    entry(&d, "s", H1, 64, NOW);
    fs::remove_file(&r).unwrap(); // the recipe gone after the sidecar was read
    assert!(cache.lookup_verified("s", &fp).is_none());
    entry(&d, "s", H1, 64, NOW);
    let p = cache.lookup_verified("s", &fp).expect("hit");
    trim_at(&d, &opts(0, 0), NOW + DAY, false).unwrap();
    assert_eq!(fs::read(p).unwrap_err().kind(), io::ErrorKind::NotFound);
    assert!(cache.lookup_verified("s", &fp).is_none());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn second_look_of_today() {
    use crate::verified::RtRecheck::*;
    // the laws bound this; what they leave open is pinned here: an entry with only its
    // sidecar on disk goes like any other, and one that is kept is kept whatever is on disk
    assert_eq!(rt_recheck(10, 5, false, true, false), RtRecheckRemove);
    assert_eq!(rt_recheck(10, 5, true, true, false), RtRecheckRemove);
    assert_eq!(rt_recheck(10, 5, false, true, true), RtRecheckKeep);
    assert_eq!(rt_recheck(5, 5, true, false, false), RtRecheckKeep);
    assert_eq!(rt_recheck(10, 5, false, false, true), RtRecheckGone);
}

/// An entry kept at the second look while someone else already removed one of its files: only
/// the file still on disk stays counted, so the walk removes no more than the budget asks.
#[test]
fn kept_entry_counts_only_what_is_on_disk() {
    let d = tmp("keptgone");
    let sha = 65;
    entry(&d, "a", H1, 1000, NOW - 30 * DAY);
    entry(&d, "b", H2, 1000, NOW - 20 * DAY);
    entry(&d, "c", H3, 1000, NOW - 10 * DAY);
    let found = scan(&d).unwrap();
    // since the scan: a hit refreshed a's sidecar (a is now recent) and someone else removed
    // a's recipe
    set_time(&d.join(format!("a-{H1}.sha256")), NOW);
    fs::remove_file(d.join(format!("a-{H1}.recipe"))).unwrap();
    let budget = (1000 + sha) + sha;
    let rep = walk(&d, &opts(budget, DAY), NOW, false, found).unwrap();
    assert_eq!(rep.bytes_before, 3 * (1000 + sha));
    assert_eq!(rep.protected_over_budget, 1);
    assert_eq!((rep.evicted, rep.freed_bytes), (1, 1000 + sha));
    // a's sidecar and c are what is left, and that is the budget: c stays
    assert_eq!(rep.bytes_after, budget);
    assert!(exists(&d, &format!("a-{H1}.sha256")));
    assert!(!exists(&d, &format!("b-{H2}.recipe")));
    assert!(exists(&d, &format!("c-{H3}.recipe")) && exists(&d, &format!("c-{H3}.sha256")));
    let _ = fs::remove_dir_all(&d);
}

/// A dry run whose entry lost a file to someone else after the scan reports only the bytes it
/// would free itself, as the real trim does.
#[test]
fn dry_run_does_not_count_bytes_already_gone() {
    let d = tmp("drygone");
    let sha = 65;
    entry(&d, "a", H1, 1000, NOW - 30 * DAY);
    entry(&d, "b", H2, 1000, NOW - 20 * DAY);
    let mut o = opts(0, DAY);
    o.dry_run = true;
    let found = scan(&d).unwrap();
    fs::remove_file(d.join(format!("a-{H1}.sha256"))).unwrap();
    let dry = walk(&d, &o, NOW, false, found).unwrap();
    assert_eq!(
        (dry.evicted, dry.freed_bytes, dry.bytes_after),
        (2, 1000 + (1000 + sha), 0)
    );
    assert!(exists(&d, &format!("a-{H1}.recipe")) && exists(&d, &format!("b-{H2}.sha256")));
    // the real trim from the same scan frees the same
    let mut found = scan(&d).unwrap();
    found.entries.get_mut(&format!("a-{H1}")).unwrap().sidecar = Some(FileStat {
        bytes: sha,
        mtime: NOW - 30 * DAY,
    });
    o.dry_run = false;
    let real = walk(&d, &o, NOW, false, found).unwrap();
    assert_eq!(
        (real.evicted, real.freed_bytes, real.bytes_after),
        (dry.evicted, dry.freed_bytes, dry.bytes_after)
    );
    assert!(real.errors.is_empty(), "{:?}", real.errors);
    let _ = fs::remove_dir_all(&d);
}

/// Someone else removed an entry's recipe after the scan, and this trim then fails to remove
/// its sidecar: the recipe is not tried, but its bytes are gone and come off the count.
#[cfg(unix)]
#[test]
fn failed_sidecar_removal_still_counts_a_recipe_already_gone() {
    use std::os::unix::fs::PermissionsExt;
    let d = tmp("sidefail");
    let sha = 65;
    entry(&d, "a", H1, 1000, NOW - 30 * DAY);
    entry(&d, "b", H2, 1000, NOW - 20 * DAY);
    let found = scan(&d).unwrap();
    fs::remove_file(d.join(format!("a-{H1}.recipe"))).unwrap();
    fs::set_permissions(&d, fs::Permissions::from_mode(0o555)).unwrap();
    // a privileged user can remove files from a read-only directory: nothing to show then
    let probe = d.join(format!("b-{H2}.sha256"));
    let read_only = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(d.join("probe"))
        .is_err();
    let rep = walk(&d, &opts(0, 0), NOW, false, found);
    fs::set_permissions(&d, fs::Permissions::from_mode(0o755)).unwrap();
    let rep = rep.unwrap();
    if read_only && probe.exists() {
        assert_eq!(rep.errors.len(), 2, "{:?}", rep.errors);
        assert_eq!(rep.evicted, 0);
        // what is on disk: a's sidecar and b
        assert_eq!(rep.bytes_after, sha + (1000 + sha));
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn gone_after_of_today() {
    assert!(rt_gone_after(false, false));
    assert!(rt_gone_after(false, true));
    assert!(rt_gone_after(true, true));
    assert!(!rt_gone_after(true, false));
}

#[test]
fn bytes_off_and_on_disk_of_today() {
    // the laws make these exact; pinned here as the shell sees them (`None` past 64 bits)
    assert_eq!(rt_off_disk_bytes(1000, true, 65, true), Some(0));
    assert_eq!(rt_off_disk_bytes(1000, false, 65, true), Some(1000));
    assert_eq!(rt_off_disk_bytes(1000, true, 65, false), Some(65));
    assert_eq!(rt_off_disk_bytes(1000, false, 65, false), Some(1065));
    assert_eq!(rt_on_disk_bytes(1000, true, 65, true), Some(1065));
    assert_eq!(rt_on_disk_bytes(1000, false, 65, true), Some(65));
    assert_eq!(rt_on_disk_bytes(1000, true, 65, false), Some(1000));
    assert_eq!(rt_on_disk_bytes(1000, false, 65, false), Some(0));
    assert_eq!(rt_on_disk_bytes(u64::MAX, true, 1, true), None);
    assert_eq!(rt_off_disk_bytes(u64::MAX, false, 1, false), None);
    assert_eq!(rt_on_disk_bytes(u64::MAX, true, 1, false), Some(u64::MAX));
}

#[test]
fn budget_units() {
    let o = TrimOptions::from_gib_days(1.5, 0.5, false).unwrap();
    assert_eq!(o.target_bytes, 3 << 29);
    assert_eq!(o.keep_secs, 43_200);
    assert!(TrimOptions::from_gib_days(-1.0, 1.0, false).is_err());
    assert!(TrimOptions::from_gib_days(1.0, f64::NAN, false).is_err());
    // today's defaults (tuning, not laws)
    assert_eq!(DEFAULT_KEEP_DAYS, 1.0);
    assert_eq!(DEFAULT_TRIM_EVERY_MIN, 60);
    assert_eq!(size(512), "512 B");
    assert_eq!(size(3 << 29), "1.50 GiB");
}

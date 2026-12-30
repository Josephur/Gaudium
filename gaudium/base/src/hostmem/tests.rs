//! Tests of the host memory admission, the large mappings and the limits of control groups.

use super::*;

#[test]
fn a_load_needs_what_its_steps_kept_so_far_and_the_scratch_of_the_running_one() {
    let (m, step) = (1u64 << 20, |what, keeps, scratch| Stage { what, keeps, scratch });
    assert_eq!(peak(&[]), (0, ""));
    let tower = step("the tower", 3_500 * m, 40 * m);
    assert_eq!(peak(&[tower]), (3_540 * m, "the tower"));
    // a later step runs beside what the tower keeps, not beside its scratch
    let head = step("the head", 0, 1_283 * m);
    assert_eq!(peak(&[tower, head, step("a layer", 0, 422 * m)]), (4_783 * m, "the head"));
    // the order counts: before the tower, the head's scratch is gone again
    assert_eq!(peak(&[head, tower]), (3_540 * m, "the tower"));
    assert_eq!(peak(&[step("a", u64::MAX, 1), step("b", 1, 1)]).0, u64::MAX);
}

#[test]
fn a_load_that_does_not_fit_is_refused_with_its_numbers() {
    let m = 1u64 << 20;
    let steps = [Stage { what: "the tower", keeps: 1024 * m, scratch: 0 }, Stage { what: "the head", keeps: 0, scratch: 512 * m }];
    assert_eq!(HostMemory::of_host(1536 * m).admit_load(&steps), Ok(()));
    let e = HostMemory::of_host(1536 * m - 1).admit_load(&steps).unwrap_err();
    for part in ["this load (the head) needs 1.50 GiB", "available now", "the tower keeps 1024.0 MiB", "takes 512.0 MiB while it runs"] {
        assert!(e.contains(part), "{part}: {e}");
    }
    // the limit of a control group counts as the host's own memory does
    let mut tight = HostMemory::of_host(64 << 30);
    tight.groups = vec![Group { limit: Some(2048 * m), in_use: Some(1024 * m), ..Group::default() }];
    assert!(tight.admit_load(&steps).unwrap_err().contains("control group limit 2.00 GiB with 1.00 GiB in use"));
}

#[test]
fn trim_allocator_heap_is_safe_after_threaded_allocations() {
    let h = std::thread::spawn(|| {
        let mut v: Vec<u8> = vec![0x5a; 4 * 1024 * 1024];
        std::hint::black_box(&mut v);
    });
    h.join().unwrap();
    trim_allocator_heap();
}

#[test]
fn a_mapping_is_whole_huge_pages_aligned_and_writable() {
    assert_eq!(AnonMap::mapped_len(1), HUGE_PAGE);
    assert_eq!(AnonMap::mapped_len(HUGE_PAGE), HUGE_PAGE);
    assert_eq!(AnonMap::mapped_len(HUGE_PAGE + 1), 2 * HUGE_PAGE);
    let mut leave = Admitted::ask(2 * HUGE_PAGE, 2 * HUGE_PAGE).unwrap();
    let mut m = AnonMap::new(3 * 1024 * 1024, &mut leave).unwrap();
    assert_eq!(leave.left(), 0);
    assert_eq!(m.len() as u64, 2 * HUGE_PAGE);
    assert_eq!(m.as_ptr() as u64 % HUGE_PAGE, 0);
    // fresh anonymous memory reads as zeros and takes writes over its whole length
    assert!(m.as_slice().iter().all(|&b| b == 0));
    let n = m.len();
    m.as_mut_slice()[n - 1] = 7;
    m.as_mut_slice()[0] = 9;
    assert_eq!((m.as_slice()[0], m.as_slice()[n - 1]), (9, 7));
}

#[test]
fn stored_data_is_charged_like_a_mapping_and_lies_in_ordinary_pages() {
    let bytes = 3 * 1024 * 1024;
    let mut leave = Admitted::ask(AnonMap::mapped_len(bytes), u64::MAX).unwrap();
    let mut m = AnonMap::stored(bytes, &mut leave).unwrap();
    assert_eq!((leave.left(), m.len() as u64), (0, AnonMap::mapped_len(bytes)));
    assert!(m.as_slice().iter().all(|&b| b == 0));
    let n = m.len();
    m.as_mut_slice()[n - 1] = 7;
    assert_eq!(m.as_slice()[n - 1], 7);
    // a leave that does not cover it maps nothing
    assert!(AnonMap::stored(1, &mut leave).is_err());
}

/// What mapping, writing and unmapping segments costs on this machine (`cargo test --release
/// -- --ignored segment_costs --nocapture`).
#[test]
#[ignore]
fn segment_costs() {
    use std::time::Instant;
    for (n, bytes) in [(96usize, 32u64 << 20), (20, 150 << 20)] {
        let t0 = Instant::now();
        let mut leave = Admitted::ask(n as u64 * AnonMap::mapped_len(bytes), u64::MAX).unwrap();
        let mut maps: Vec<AnonMap> = (0..n)
            .map(|_| AnonMap::new(bytes, &mut leave).unwrap())
            .collect();
        let t_map = t0.elapsed();
        let t1 = Instant::now();
        for m in &mut maps {
            m.as_mut_slice().fill(7);
        }
        let t_fill = t1.elapsed();
        let t2 = Instant::now();
        for m in &mut maps {
            m.as_mut_slice().fill(9);
        }
        let t_again = t2.elapsed();
        let total = n as u64 * bytes;
        let t3 = Instant::now();
        drop(maps);
        let t_unmap = t3.elapsed();
        let gib = total as f64 / (1u64 << 30) as f64;
        println!(
            "{n} segments of {} MiB ({gib:.2} GiB): map {:.1} ms, first write {:.0} ms ({:.1} GiB/s), second write {:.0} ms ({:.1} GiB/s), unmap {:.1} ms ({:.1} GiB/s)",
            bytes >> 20,
            t_map.as_secs_f64() * 1e3,
            t_fill.as_secs_f64() * 1e3,
            gib / t_fill.as_secs_f64(),
            t_again.as_secs_f64() * 1e3,
            gib / t_again.as_secs_f64(),
            t_unmap.as_secs_f64() * 1e3,
            gib / t_unmap.as_secs_f64(),
        );
    }
}

/// What one reading of the host and the control groups costs on this machine (`cargo test
/// --release -- --ignored reading_cost --nocapture`): every admission makes one.
#[test]
#[ignore]
fn reading_cost() {
    let t0 = std::time::Instant::now();
    let n = 2000;
    let mut last = HostMemory::of_host(0);
    for _ in 0..n {
        last = HostMemory::read();
    }
    println!(
        "{:.1} us per reading; {} group(s); {}",
        t0.elapsed().as_secs_f64() * 1e6 / n as f64,
        last.groups.len(),
        last.describe()
    );
}

#[test]
fn meminfo_and_cgroup_texts_are_read_in_bytes() {
    let mi =
        "MemTotal:       115000000 kB\nMemFree:        1000 kB\nMemAvailable:   90000000 kB\n";
    assert_eq!(parse_meminfo_available(mi), Some(90_000_000 * 1024));
    assert_eq!(parse_meminfo_available("MemTotal: 1 kB\n"), None);
    let stat = "anon 100\nfile 5000\ninactive_file 3000\nactive_file 1000\n";
    assert_eq!(
        parse_cgroup("92233720368\n", "10000\n", stat),
        (Some(92_233_720_368), Some(6000))
    );
    // no limit
    assert_eq!(parse_cgroup("max\n", "10000\n", stat), (None, Some(6000)));
    assert_eq!(parse_cgroup("", "", ""), (None, None));
}

#[test]
fn available_is_the_smaller_of_host_and_control_group() {
    let gib = 1u64 << 30;
    let own = |limit: Option<u64>, in_use: Option<u64>, host: u64| HostMemory {
        host_available: host * gib,
        groups: vec![Group {
            limit: limit.map(|l| l * gib),
            high: None,
            in_use: in_use.map(|u| u * gib),
        }],
        unread: None,
    };
    assert_eq!(own(Some(86), Some(40), 80).available(), 46 * gib);
    assert_eq!(own(Some(86), Some(40), 20).available(), 20 * gib);
    assert_eq!(own(None, None, 20).available(), 20 * gib);
    assert_eq!(HostMemory::of_host(20 * gib).available(), 20 * gib);
    // a group over its limit has nothing left
    assert_eq!(own(Some(10), Some(12), 20).available(), 0);
}

/// The groups of the unified hierarchy mounted at `mount` for a process in `rel`.
fn read_groups(mount: &std::path::Path, rel: &str) -> (Vec<Group>, Option<String>) {
    let rel = std::path::Path::new(rel.trim().trim_start_matches('/'));
    let dirs: Vec<_> = rel.ancestors().map(|up| mount.join(up)).collect();
    read_chain(MemoryHierarchy::Unified, &dirs, true)
}

/// A made-up control group tree under a directory of its own: `groups` are `(path below
/// the mount, memory.max, memory.current)`, each with a `memory.stat` of 1 GiB of file
/// pages that can be dropped.
fn cgroup_tree(name: &str, groups: &[(&str, &str, u64)]) -> std::path::PathBuf {
    let root =
        std::env::temp_dir().join(format!("gaudium-cgroup-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for (rel, max, current) in groups {
        let dir = root.join(rel);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("memory.max"), format!("{max}\n")).unwrap();
        std::fs::write(dir.join("memory.current"), format!("{current}\n")).unwrap();
        std::fs::write(
            dir.join("memory.stat"),
            format!("anon 0\ninactive_file {}\nactive_file 0\n", 1u64 << 30),
        )
        .unwrap();
    }
    root
}

#[test]
fn a_limit_on_any_group_above_bounds_what_is_available() {
    let gib = 1u64 << 30;
    let g = |n: u64| (n * gib).to_string();
    // the process is in a/b/c; 64 GiB are available on the host; every group has 11 GiB
    // charged, 1 GiB of it file pages
    let available = |name: &str, a: &str, b: &str, c: &str| {
        let root = cgroup_tree(
            name,
            &[
                ("", "max", 11 * gib),
                ("a", a, 11 * gib),
                ("a/b", b, 11 * gib),
                ("a/b/c", c, 11 * gib),
            ],
        );
        let (groups, unread) = read_groups(&root, "/a/b/c");
        let mem = HostMemory {
            host_available: 64 * gib,
            groups,
            unread,
        };
        assert!(mem.limits_known());
        let _ = std::fs::remove_dir_all(&root);
        (mem.available(), mem.groups.len(), mem.describe())
    };
    // no limit anywhere: the host's figure
    let (left, n, text) = available("none", "max", "max", "max");
    assert_eq!((left, n), (64 * gib, 4));
    assert!(text.ends_with("no control group limit"), "{text}");
    // only on the process's own group
    assert_eq!(available("own", "max", "max", &g(30)).0, 20 * gib);
    // only on the parent: the group itself says `max`, and is bounded all the same
    let (left, _, text) = available("parent", "max", &g(30), "max");
    assert_eq!(left, 20 * gib);
    assert!(
        text.contains("30.00 GiB with 10.00 GiB in use (the group above)"),
        "{text}"
    );
    // only on the grandparent
    let (left, _, text) = available("grandparent", &g(26), "max", "max");
    assert_eq!(left, 16 * gib);
    assert!(text.contains("(2 groups above)"), "{text}");
    // on both, the parent tighter
    assert_eq!(
        available("parent-tighter", &g(50), &g(22), "max").0,
        12 * gib
    );
    // on both, the parent looser: the grandparent's is the one that counts
    assert_eq!(available("parent-looser", &g(18), &g(50), "max").0, 8 * gib);
    // a limit above what the host has available changes nothing
    assert_eq!(available("loose", &g(500), &g(400), &g(300)).0, 64 * gib);
    // a group that is already over its limit leaves nothing, whatever the others say
    assert_eq!(available("over", &g(9), &g(50), &g(40)).0, 0);
}

#[test]
fn groups_are_read_from_the_process_s_own_up_to_the_mount() {
    let gib = 1u64 << 30;
    let root = cgroup_tree(
        "walk",
        &[
            ("", "max", gib),
            ("svc", &(8 * gib).to_string(), 3 * gib),
            ("svc/unit", "max", 2 * gib),
        ],
    );
    let (groups, unread) = read_groups(&root, "/svc/unit\n");
    assert_eq!(unread, None);
    let group = |limit: Option<u64>, in_use: Option<u64>| Group {
        limit,
        high: None,
        in_use,
    };
    // what a group has in use is read only where a bound makes it matter
    assert_eq!(
        groups,
        vec![
            group(None, None),
            group(Some(8 * gib), Some(2 * gib)),
            group(None, None),
        ]
    );
    // a process in the mount's own group has that one group
    assert_eq!(read_groups(&root, "/").0.len(), 1);
    // a group whose directory cannot be read: the groups above are read all the same, and
    // the limits are not established
    let (gone, unread) = read_groups(&root, "/svc/gone");
    assert_eq!(gone, vec![group(None, None), groups[1], groups[2]]);
    assert!(
        unread
            .as_deref()
            .is_some_and(|w| w.contains("its own group")),
        "{unread:?}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// A made-up system below a directory of its own, removed when it is dropped: the files
/// given, as `(path below the root, content)`. A path that ends in `/` is a directory.
struct Tree(std::path::PathBuf);

impl Tree {
    fn new(name: &str, files: &[(&str, String)]) -> Self {
        let root = std::env::temp_dir().join(format!(
            "gaudium-hostmem-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        for (path, content) in files {
            let at = root.join(path);
            if path.ends_with('/') {
                std::fs::create_dir_all(&at).unwrap();
            } else {
                std::fs::create_dir_all(at.parent().unwrap()).unwrap();
                std::fs::write(&at, content).unwrap();
            }
        }
        Self(root)
    }

    fn read(&self) -> HostMemory {
        HostMemory::read_at(&self.0)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const GIB: u64 = 1 << 30;

/// `proc/meminfo` of a host with 64 GiB available.
fn meminfo() -> (&'static str, String) {
    (
        "proc/meminfo",
        format!(
            "MemTotal: 134217728 kB\nMemAvailable: {} kB\n",
            64 * GIB / 1024
        ),
    )
}

fn file(path: &'static str, content: impl ToString) -> (&'static str, String) {
    (path, content.to_string())
}

const UNIFIED_MOUNT: &str =
    "35 27 0:29 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:8 - cgroup2 cgroup2 rw,nsdelegate\n";
const V1_MOUNT: &str =
    "40 30 0:35 / /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime shared:15 - cgroup cgroup rw,memory\n";
#[test]
fn a_table_comes_before_prompts_whose_budget_nobody_named() {
    let (free, table) = (83 * GIB, 38 * GIB);
    // both fit: 83 - 38 - 20 leaves 25
    assert_eq!(share(free, table, 20 * GIB, false), (true, 20 * GIB));
    // the prompts give way down to nothing, then the table stays out
    assert_eq!(share(60 * GIB, table, 20 * GIB, false), (true, 6 * GIB));
    assert_eq!(share(54 * GIB, table, 20 * GIB, false), (true, 0));
    assert_eq!(share(54 * GIB - 1, table, 20 * GIB, false), (false, 20 * GIB));
    // a named budget stays whole
    assert_eq!(share(74 * GIB, table, 20 * GIB, true), (true, 20 * GIB));
    assert_eq!(share(74 * GIB - 1, table, 20 * GIB, true), (false, 20 * GIB));
    // a table without room or at u64 limits
    assert_eq!(share(1, 0, 20 * GIB, false), (false, 20 * GIB));
    assert_eq!(share(u64::MAX, u64::MAX, u64::MAX, true), (false, u64::MAX));
}

#[test]
fn share_preserves_zero_table_named_unnamed_and_overflow_boundaries() {
    for named in [false, true] {
        for free in [0, 1, ROOM - 1, ROOM, ROOM + 1, u64::MAX] {
            for prompts in [0, 1, 20 * GIB, u64::MAX] {
                assert_eq!(share(free, 0, prompts, named), (false, prompts));
            }
        }
    }
    assert_eq!(share(ROOM - 1, 1, 0, false), (false, 0));
    assert_eq!(share(ROOM, 1, 0, false), (false, 0));
    assert_eq!(share(ROOM + 1, 1, 0, false), (true, 0));
    assert_eq!(share(ROOM + 1, 1, 5, false), (true, 0));
    assert_eq!(share(ROOM + 1, 1, 5, true), (false, 5));
    assert_eq!(share(ROOM + 6, 1, 5, true), (true, 5));
    assert_eq!(share(ROOM + 5, 1, 5, true), (false, 5));
    assert_eq!(share(ROOM + 5, 1, 5, false), (true, 4));

    let max_table = u64::MAX - ROOM;
    assert_eq!(share(u64::MAX, max_table, 0, false), (true, 0));
    assert_eq!(share(u64::MAX, max_table, 0, true), (true, 0));
    assert_eq!(share(u64::MAX, max_table, 1, false), (true, 0));
    assert_eq!(share(u64::MAX, max_table, 1, true), (false, 1));
    assert_eq!(share(u64::MAX, max_table + 1, 0, false), (false, 0));
    assert_eq!(share(u64::MAX, max_table + 1, 0, true), (false, 0));

    let max_prompts = u64::MAX - ROOM - 1;
    assert_eq!(share(u64::MAX, 1, u64::MAX, false), (true, max_prompts));
    assert_eq!(share(u64::MAX, 1, u64::MAX, true), (false, u64::MAX));
    assert_eq!(share(u64::MAX, 1, max_prompts, true), (true, max_prompts));
    assert_eq!(share(u64::MAX, 1, max_prompts + 1, true), (false, max_prompts + 1));
}

#[test]
fn peak_preserves_empty_zero_tie_saturation_and_large_list_contracts() {
    let step = |what, keeps, scratch| Stage { what, keeps, scratch };

    // Empty and all-zero stage lists never select a stage label.
    assert_eq!(peak(&[]), (0, ""));
    assert_eq!(peak(&[step("zero", 0, 0)]), (0, ""));
    assert_eq!(peak(&[step("z0", 0, 0), step("z1", 0, 0), step("z2", 0, 0)]), (0, ""));
    assert_eq!(peak(&[step("z0", 0, 0), step("real", 0, 1), step("z1", 0, 0)]), (1, "real"));

    // Exact first-on-tie selection across scratch ties, kept ties, and mixed ties.
    assert_eq!(peak(&[step("first", 0, 100), step("second", 0, 100)]), (100, "first"));
    assert_eq!(peak(&[step("kept", 500, 0), step("idle", 0, 0)]), (500, "kept"));
    assert_eq!(
        peak(&[step("small", 10, 10), step("tie-a", 90, 200), step("tie-b", 200, 0), step("tie-c", 0, 0)]),
        (300, "tie-a")
    );
    let dup = [step("same", 0, 64), step("same", 0, 64)];
    assert_eq!(peak_index_in_rust(&dup), (64, Some(0)));
    assert_eq!(peak(&dup), (64, "same"));

    // Maximum and saturated steps, including ties at u64::MAX.
    assert_eq!(peak(&[step("max-k", u64::MAX, 0)]), (u64::MAX, "max-k"));
    assert_eq!(peak(&[step("max-s", 0, u64::MAX)]), (u64::MAX, "max-s"));
    assert_eq!(peak(&[step("max-both", u64::MAX, u64::MAX)]), (u64::MAX, "max-both"));
    let half_up = (u64::MAX / 2) + 1;
    assert_eq!(peak(&[step("half-sat", half_up, half_up)]), (u64::MAX, "half-sat"));
    assert_eq!(
        peak(&[step("pre", u64::MAX - 10, 0), step("sat-keep", 20, 0), step("after", 1, u64::MAX)]),
        (u64::MAX, "sat-keep")
    );
    assert_eq!(
        peak(&[step("sat-scratch", 10, u64::MAX - 5), step("later-max", u64::MAX, u64::MAX)]),
        (u64::MAX, "sat-scratch")
    );

    // Stage list exceeding the 32-stage stack fast path (exercises the heap fallback).
    let mut wide: Vec<Stage> = (0..64).map(|_| step("pad", 1, 0)).collect();
    wide[31] = step("slot-31", 1, 500);
    wide[32] = step("slot-32", 1, 499); // kept is 33 -> 33 + 499 = 532 == slot-31's 32 + 500
    assert_eq!(peak(&wide), (532, "slot-31"));
    wide[40] = step("sat-40", u64::MAX, 0);
    wide[55] = step("sat-55", u64::MAX, u64::MAX);
    assert_eq!(peak(&wide), (u64::MAX, "sat-40"));

    // HostMemory::admit_load keeps exact diagnostics on zero and saturated lists.
    assert_eq!(HostMemory::of_host(0).admit_load(&[step("zero", 0, 0)]), Ok(()));
    let sat = [step("pre", u64::MAX - 10, 0), step("sat-keep", 20, 0)];
    let err = HostMemory::of_host(u64::MAX - 1).admit_load(&sat).unwrap_err();
    assert!(err.contains("this load (sat-keep)"), "{err}");
    assert_eq!(HostMemory::of_host(u64::MAX).admit_load(&sat), Ok(()));
}

/// What the kernel shows for a version 1 group without a limit.
const V1_UNLIMITED: u64 = 9_223_372_036_854_771_712;

#[test]
fn a_unified_hierarchy_is_read_with_its_limits_and_its_throttle_size() {
    // the process is in /svc/unit; /svc has a limit; /mid controls no memory; the root
    // group of the hierarchy has no limit file
    let stat = format!("anon 0\ninactive_file {GIB}\nactive_file 0\n");
    let tree = |name: &str, unit_high: &str| {
        Tree::new(
            name,
            &[
                meminfo(),
                file("proc/self/cgroup", "0::/svc/mid/unit\n"),
                file("proc/self/mountinfo", UNIFIED_MOUNT),
                file("sys/fs/cgroup/cgroup.controllers", "cpu memory pids\n"),
                file("sys/fs/cgroup/svc/cgroup.controllers", "cpu memory pids\n"),
                file("sys/fs/cgroup/svc/memory.max", 30 * GIB),
                file("sys/fs/cgroup/svc/memory.high", "max\n"),
                file("sys/fs/cgroup/svc/memory.current", 11 * GIB),
                file("sys/fs/cgroup/svc/memory.stat", &stat),
                // memory is not controlled at this level: no memory files at all
                file("sys/fs/cgroup/svc/mid/cgroup.controllers", "cpu pids\n"),
                file(
                    "sys/fs/cgroup/svc/mid/unit/cgroup.controllers",
                    "cpu pids\n",
                ),
                file("sys/fs/cgroup/svc/mid/unit/memory.max", "max\n"),
                file("sys/fs/cgroup/svc/mid/unit/memory.high", unit_high),
                file("sys/fs/cgroup/svc/mid/unit/memory.current", 5 * GIB),
                file("sys/fs/cgroup/svc/mid/unit/memory.stat", &stat),
            ],
        )
        .read()
    };
    let mem = tree("unified", "max\n");
    assert_eq!(mem.unread, None, "{mem:?}");
    assert_eq!(mem.groups.len(), 4);
    assert_eq!(mem.groups[2].limit, Some(30 * GIB));
    assert_eq!(mem.groups[1], Group::default());
    // the limit two groups above: 30 GiB, 11 GiB charged, 1 GiB of it file pages
    assert_eq!(mem.available(), 20 * GIB);
    assert!(
        mem.describe()
            .contains("30.00 GiB with 10.00 GiB in use (2 groups above)"),
        "{}",
        mem.describe()
    );
    // the size above which the kernel slows the group down bounds it like a limit
    let mem = tree("unified-high", &(12 * GIB).to_string());
    assert_eq!(mem.unread, None);
    assert_eq!(mem.groups[0].high, Some(12 * GIB));
    assert_eq!(mem.available(), 8 * GIB);
    assert!(
        mem.describe()
            .contains("12.00 GiB before the kernel slows the group down"),
        "{}",
        mem.describe()
    );
}

#[test]
fn a_version_1_memory_hierarchy_is_read_with_the_groups_above() {
    let cgroup = "12:memory:/pods/abc\n11:cpu,cpuacct:/pods/abc\n1:name=systemd:/pods/abc\n";
    // 2 GiB charged below /pods/abc, 1 GiB of it file pages of the whole subtree (the
    // group's own are fewer)
    let stat = format!(
        "cache 0\ninactive_file 4096\nactive_file 0\ntotal_inactive_file {}\ntotal_active_file {}\n",
        GIB / 2,
        GIB / 2
    );
    let tree = |name: &str, own: u64, above: u64, above_hierarchical: &str| {
        Tree::new(
            name,
            &[
                meminfo(),
                file("proc/self/cgroup", cgroup),
                file("proc/self/mountinfo", V1_MOUNT),
                file("sys/fs/cgroup/memory/memory.limit_in_bytes", V1_UNLIMITED),
                file("sys/fs/cgroup/memory/memory.usage_in_bytes", 40 * GIB),
                file("sys/fs/cgroup/memory/memory.use_hierarchy", "1\n"),
                file("sys/fs/cgroup/memory/pods/memory.limit_in_bytes", above),
                file("sys/fs/cgroup/memory/pods/memory.usage_in_bytes", 9 * GIB),
                file("sys/fs/cgroup/memory/pods/memory.stat", &stat),
                file(
                    "sys/fs/cgroup/memory/pods/memory.use_hierarchy",
                    above_hierarchical,
                ),
                file("sys/fs/cgroup/memory/pods/abc/memory.limit_in_bytes", own),
                file(
                    "sys/fs/cgroup/memory/pods/abc/memory.usage_in_bytes",
                    2 * GIB,
                ),
                file("sys/fs/cgroup/memory/pods/abc/memory.stat", &stat),
                file("sys/fs/cgroup/memory/pods/abc/memory.use_hierarchy", "1\n"),
            ],
        )
        .read()
    };
    // a limit on the process's own group: 6 GiB, 2 GiB charged, 1 GiB of it file pages
    let mem = tree("v1-own", 6 * GIB, V1_UNLIMITED, "1\n");
    assert_eq!(mem.unread, None, "{mem:?}");
    assert_eq!(mem.groups.len(), 3);
    assert_eq!(
        mem.groups[0],
        Group {
            limit: Some(6 * GIB),
            high: None,
            in_use: Some(GIB)
        }
    );
    // "no limit" as the kernel shows it is no limit
    assert_eq!((mem.groups[1].limit, mem.groups[2].limit), (None, None));
    assert_eq!(mem.available(), 5 * GIB);
    // a limit on the group above only: it bounds the process through the hierarchy
    let mem = tree("v1-above", V1_UNLIMITED, 12 * GIB, "1\n");
    assert_eq!(mem.unread, None);
    assert_eq!(mem.available(), 4 * GIB);
    assert!(
        mem.describe().contains("(the group above)"),
        "{}",
        mem.describe()
    );
    // ... unless that group does not account for the groups below it
    let mem = tree("v1-flat", V1_UNLIMITED, 12 * GIB, "0\n");
    assert_eq!(mem.unread, None);
    assert_eq!(mem.groups.len(), 1);
    assert_eq!(mem.available(), 64 * GIB);
}

#[test]
fn a_hybrid_host_is_read_where_its_memory_is_controlled() {
    // the unified hierarchy exists and names the process, but controls no memory: the
    // limit is in the version 1 hierarchy
    let cgroup = "5:memory:/user.slice/x.scope\n1:name=systemd:/user.slice/x.scope\n0::/user.slice/x.scope\n";
    let mountinfo = format!(
        "36 27 0:30 / /sys/fs/cgroup/unified rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n{V1_MOUNT}"
    );
    let mem = Tree::new(
        "hybrid",
        &[
            meminfo(),
            file("proc/self/cgroup", cgroup),
            file("proc/self/mountinfo", &mountinfo),
            // what a reader of the unified hierarchy alone would find: nothing
            file("sys/fs/cgroup/unified/cgroup.controllers", "\n"),
            file("sys/fs/cgroup/unified/user.slice/cgroup.controllers", "\n"),
            file(
                "sys/fs/cgroup/unified/user.slice/x.scope/cgroup.controllers",
                "\n",
            ),
            file("sys/fs/cgroup/memory/memory.limit_in_bytes", V1_UNLIMITED),
            file(
                "sys/fs/cgroup/memory/user.slice/memory.limit_in_bytes",
                V1_UNLIMITED,
            ),
            file(
                "sys/fs/cgroup/memory/user.slice/x.scope/memory.limit_in_bytes",
                3 * GIB,
            ),
            file(
                "sys/fs/cgroup/memory/user.slice/x.scope/memory.usage_in_bytes",
                GIB,
            ),
        ],
    )
    .read();
    assert_eq!(
        memory_group(cgroup),
        Some((MemoryHierarchy::V1, "/user.slice/x.scope".to_owned()))
    );
    assert_eq!(mem.unread, None, "{mem:?}");
    assert_eq!(mem.groups[0].limit, Some(3 * GIB));
    assert_eq!(mem.available(), 2 * GIB);
    // a hybrid host whose memory controller is in the unified hierarchy is read there
    assert_eq!(
        memory_group("1:name=systemd:/a\n0::/b\n"),
        Some((MemoryHierarchy::Unified, "/b".to_owned()))
    );
    assert_eq!(memory_group("garbage\n"), None);
}

#[test]
fn a_mount_that_shows_part_of_a_hierarchy_is_followed_and_one_that_hides_the_group_is_not() {
    // a container that sees the hierarchy from its own group down: the group's files are
    // at the mount point
    let cgroup = "9:memory:/pods/abc\n";
    let files = |mountinfo: &str| {
        vec![
            meminfo(),
            file("proc/self/cgroup", cgroup),
            ("proc/self/mountinfo", mountinfo.to_owned()),
            file("sys/fs/cgroup/memory/memory.limit_in_bytes", 5 * GIB),
            file("sys/fs/cgroup/memory/memory.usage_in_bytes", GIB),
        ]
    };
    let shown =
        "40 30 0:35 /pods/abc /sys/fs/cgroup/memory ro,nosuid - cgroup cgroup rw,memory\n";
    let mem = Tree::new("part", &files(shown)).read();
    assert_eq!(mem.unread, None, "{mem:?}");
    assert_eq!((mem.groups.len(), mem.available()), (1, 4 * GIB));
    // the top of such a mount is a group like any other: without its limit file the
    // limit is unknown (the root group of a hierarchy may lack one)
    let mut bare = files(shown);
    bare.remove(3);
    let mem = Tree::new("part-bare", &bare).read();
    assert!(
        mem.unread.as_deref().is_some_and(
            |w| w.contains("memory.limit_in_bytes of its own group cannot be read")
        ),
        "{mem:?}"
    );
    // a group above what the process can see
    let above = Tree::new(
        "above",
        &[
            meminfo(),
            file("proc/self/cgroup", "0::/../outside\n"),
            file("proc/self/mountinfo", UNIFIED_MOUNT),
            file("sys/fs/cgroup/cgroup.controllers", "memory\n"),
        ],
    )
    .read();
    assert!(!above.limits_known(), "{above:?}");
    // a mount that shows another part of the hierarchy: the group's limit cannot be found
    let other =
        "40 30 0:35 /pods/zzz /sys/fs/cgroup/memory ro,nosuid - cgroup cgroup rw,memory\n";
    let mem = Tree::new("hidden", &files(other)).read();
    assert!(!mem.limits_known());
    assert!(
        mem.unread
            .as_deref()
            .unwrap()
            .contains("not inside what its control group mount shows"),
        "{:?}",
        mem.unread
    );
    // a mount point with a space in it is unescaped
    assert_eq!(
        memory_mounts(
            "40 30 0:35 / /mnt/my\\040groups rw - cgroup2 cgroup2 rw\n",
            MemoryHierarchy::Unified
        ),
        vec![("/mnt/my groups".to_owned(), "/".to_owned())]
    );
}

#[test]
fn limits_that_cannot_be_read_are_not_established() {
    let unified = |name: &str, files: &[(&'static str, String)]| {
        let mut all = vec![
            meminfo(),
            file("proc/self/cgroup", "0::/svc\n"),
            file("proc/self/mountinfo", UNIFIED_MOUNT),
            file("sys/fs/cgroup/cgroup.controllers", "memory pids\n"),
        ];
        all.extend_from_slice(files);
        Tree::new(name, &all).read()
    };
    let why = |mem: &HostMemory| mem.unread.clone().unwrap_or_default();
    // everything readable: established
    let mem = unified(
        "ok",
        &[
            file("sys/fs/cgroup/svc/memory.max", 8 * GIB),
            file("sys/fs/cgroup/svc/memory.current", GIB),
        ],
    );
    assert!(mem.limits_known(), "{mem:?}");
    assert_eq!(mem.available(), 7 * GIB);
    // a group that controls memory and has no limit file
    let mem = unified(
        "no-max",
        &[file(
            "sys/fs/cgroup/svc/cgroup.controllers",
            "memory pids\n",
        )],
    );
    assert!(
        why(&mem).contains("controls memory and has no memory.max"),
        "{mem:?}"
    );
    // a limit file that cannot be read (here: a directory in its place)
    let mem = unified("unreadable", &[file("sys/fs/cgroup/svc/memory.max/", "")]);
    assert!(
        why(&mem).contains("memory.max of its own group cannot be read"),
        "{mem:?}"
    );
    // a limit file with something else than a size in it
    let mem = unified("garbage", &[file("sys/fs/cgroup/svc/memory.max", "lots\n")]);
    assert!(why(&mem).contains("is not a number"), "{mem:?}");
    // a limit without the bytes in use
    let mem = unified(
        "no-current",
        &[file("sys/fs/cgroup/svc/memory.max", 8 * GIB)],
    );
    assert!(
        why(&mem).contains("memory in use of its own group cannot be read"),
        "{mem:?}"
    );
    // what could be read still bounds the process
    assert_eq!(mem.groups[0].limit, Some(8 * GIB));
    // the group's directory is not there
    let mem = unified("no-dir", &[]);
    assert!(
        why(&mem).contains("directory of its own group cannot be read"),
        "{mem:?}"
    );
    assert!(
        mem.describe().contains("not established"),
        "{}",
        mem.describe()
    );

    // version 1: the group has no limit file
    let v1 = |name: &str, files: &[(&'static str, String)]| {
        let mut all = vec![meminfo(), file("proc/self/cgroup", "7:memory:/svc\n")];
        all.extend_from_slice(files);
        Tree::new(name, &all).read()
    };
    let mem = v1(
        "v1-no-limit-file",
        &[
            file("proc/self/mountinfo", V1_MOUNT),
            file("sys/fs/cgroup/memory/memory.limit_in_bytes", V1_UNLIMITED),
            file("sys/fs/cgroup/memory/svc/memory.usage_in_bytes", GIB),
        ],
    );
    assert!(
        why(&mem).contains("memory.limit_in_bytes of its own group cannot be read"),
        "{mem:?}"
    );
    // version 1: the hierarchy is mounted nowhere this process can read
    let mem = v1("v1-no-mount", &[file("proc/self/mountinfo", UNIFIED_MOUNT)]);
    assert!(
        why(&mem).contains("not mounted where it can be read"),
        "{mem:?}"
    );
    assert!(why(&mem).contains("/sys/fs/cgroup/memory"), "{mem:?}");

    // what the host has available cannot be read at all
    let mem = Tree::new("no-meminfo", &[file("proc/self/cgroup", "0::/\n")]).read();
    assert!(why(&mem).contains("/proc/meminfo"), "{mem:?}");
    assert_eq!(mem.host_available, u64::MAX);
    assert!(
        mem.describe().starts_with("host available unknown"),
        "{}",
        mem.describe()
    );

    // a kernel without control groups: nothing bounds the process, and that is known
    let mem = Tree::new("no-cgroups", &[meminfo()]).read();
    assert!(mem.limits_known());
    assert_eq!((mem.groups.len(), mem.available()), (0, 64 * GIB));
}

#[test]
fn nothing_is_mapped_beyond_what_was_admitted() {
    // a leave is refused beyond what is available at that moment
    assert!(Admitted::ask(4 * HUGE_PAGE, 4 * HUGE_PAGE).is_some());
    assert!(Admitted::ask(4 * HUGE_PAGE, 4 * HUGE_PAGE - 1).is_none());
    assert!(Admitted::ask(1, 0).is_none());
    // a reading admits what it has left, and says what is missing otherwise
    let mem = HostMemory {
        host_available: 64 * GIB,
        groups: vec![
            Group::default(),
            Group {
                limit: Some(3 * GIB),
                high: None,
                in_use: Some(GIB),
            },
        ],
        unread: None,
    };
    assert_eq!(mem.admit("a buffer", 2 * GIB).unwrap().left(), 2 * GIB);
    let e = mem.admit("a buffer", 2 * GIB + 1).unwrap_err();
    assert!(
        e.contains("a buffer needs 2.00 GiB of host memory, and 2.00 GiB are available now")
            && e.contains("3.00 GiB with 1.00 GiB in use (the group above)"),
        "{e}"
    );
    // mappings are taken out of the leave, and one it does not cover is not made
    let mut leave = Admitted::ask(3 * HUGE_PAGE, u64::MAX).unwrap();
    let a = AnonMap::new(HUGE_PAGE + 1, &mut leave).unwrap();
    assert_eq!((a.len() as u64, leave.left()), (2 * HUGE_PAGE, HUGE_PAGE));
    let e = AnonMap::new(HUGE_PAGE + 1, &mut leave).unwrap_err();
    assert!(e.contains("were not admitted"), "{e}");
    assert_eq!(leave.left(), HUGE_PAGE);
    let _b = AnonMap::new(HUGE_PAGE, &mut leave).unwrap();
    assert_eq!(leave.left(), 0);
    assert!(AnonMap::new(1, &mut leave).is_err());
}

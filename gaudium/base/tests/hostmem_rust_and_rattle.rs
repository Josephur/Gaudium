//! Mixed Rust-vs-OpenRattle differential equivalence for `gaudium_base::hostmem::admission`
//! (`share`, `peak`, and `HostMemory::admit_load`).
//!
//! Exercises boundary grids, exact ties, zero/empty lists, `u64::MAX` saturation, stack and
//! heap-sized stage lists, and randomized workloads across both implementations.
#![cfg(feature = "rattle")]

use gaudium_base::both::{self, Dice, Part, Same};
use gaudium_base::hostmem::{
    self, peak, peak_in_rattle, peak_in_rust, peak_index_in_rattle, peak_index_in_rust, share,
    share_in_rattle, share_in_rust, HostMemory, Stage, ROOM,
};
use gaudium_rattle::hostmem::admission as rt;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const EDGES: [u64; 18] = [
    0,
    1,
    2,
    ROOM - 1,
    ROOM,
    ROOM + 1,
    ROOM + 2,
    1 << 35,
    u64::MAX / 3,
    u64::MAX / 2,
    (u64::MAX / 2) + 1,
    u64::MAX - ROOM - 1,
    u64::MAX - ROOM,
    u64::MAX - ROOM + 1,
    u64::MAX - 2,
    u64::MAX - 1,
    u64::MAX,
    42,
];

const LABELS: [&str; 16] = [
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "dup", "dup", "", "weights", "vision",
    "head", "shelf", "max",
];

fn pick_u64(d: &mut Dice) -> u64 {
    match d.below(5) {
        0 => EDGES[d.below(EDGES.len())],
        1 => d.below(16) as u64,
        2 => u64::MAX.saturating_sub(d.below(32) as u64),
        3 => ROOM.saturating_add(d.below(64) as u64).saturating_sub(32),
        _ => d.next() >> d.below(64),
    }
}

#[test]
fn hostmem_share_matches_between_rust_and_openrattle_across_grid_and_random() {
    let seen = [const { AtomicUsize::new(0) }; 7];
    let check = |free: u64, table: u64, prompts: u64, named: bool| {
        let (ans, same) = both::compare(
            Part::SafetyCore,
            25,
            || Same(share_in_rust(free, table, prompts, named)),
            || Same(share_in_rattle(free, table, prompts, named)),
        );
        assert!(same);
        let (fits, got) = ans.0;
        assert_eq!(share(free, table, prompts, named), (fits, got));

        // Direct invariant checks matching the proved OpenRattle contracts.
        assert!(got <= prompts);
        if table == 0 {
            assert!(!fits && got == prompts);
            seen[0].fetch_add(1, Relaxed);
        } else if !fits {
            assert_eq!(got, prompts);
            if named {
                assert!(u128::from(ROOM) + u128::from(table) + u128::from(prompts) > u128::from(free));
                seen[1].fetch_add(1, Relaxed);
            } else {
                assert!(u128::from(ROOM) + u128::from(table) > u128::from(free));
                seen[2].fetch_add(1, Relaxed);
            }
        } else {
            assert!(u128::from(ROOM) + u128::from(table) + u128::from(got) <= u128::from(free));
            if named {
                assert_eq!(got, prompts);
                seen[3].fetch_add(1, Relaxed);
            } else if got == prompts {
                seen[4].fetch_add(1, Relaxed);
            } else if got == 0 {
                assert_eq!(u128::from(ROOM) + u128::from(table), u128::from(free));
                seen[5].fetch_add(1, Relaxed);
            } else {
                assert_eq!(u128::from(ROOM) + u128::from(table) + u128::from(got), u128::from(free));
                seen[6].fetch_add(1, Relaxed);
            }
        }
    };

    // Exhaustive cartesian grid over all edge values (18^3 * 2 = 11,664 cases).
    for &free in &EDGES {
        for &table in &EDGES {
            for &prompts in &EDGES {
                check(free, table, prompts, false);
                check(free, table, prompts, true);
            }
        }
    }

    // 50,000 seeded random cases including near-boundary differences.
    let mut d = Dice(0x900_54a7_e001);
    for _ in 0..50_000 {
        let table = pick_u64(&mut d);
        let prompts = pick_u64(&mut d);
        let free = match d.below(4) {
            0 => ROOM.saturating_add(table).saturating_add(d.below(5) as u64).saturating_sub(2),
            1 => ROOM
                .saturating_add(table)
                .saturating_add(prompts)
                .saturating_add(d.below(5) as u64)
                .saturating_sub(2),
            _ => pick_u64(&mut d),
        };
        let named = d.below(2) == 0;
        check(free, table, prompts, named);
    }

    for (idx, count) in seen.iter().enumerate() {
        let n = count.load(Relaxed);
        assert!(n >= 50, "share branch {idx} only hit {n} times");
    }
}

#[test]
fn hostmem_peak_matches_between_rust_and_openrattle_across_boundaries_and_random() {
    let step = |what, keeps, scratch| Stage { what, keeps, scratch };
    let seen = [const { AtomicUsize::new(0) }; 7];

    let check = |stages: &[Stage]| {
        let (idx_ans, same) = both::compare(
            Part::SafetyCore,
            stages.len().saturating_mul(16),
            || Same(peak_index_in_rust(stages)),
            || Same(peak_index_in_rattle(stages)),
        );
        assert!(same);
        let (bytes, winner) = idx_ans.0;
        let rust_label = peak_in_rust(stages);
        let rattle_label = peak_in_rattle(stages);
        let public = peak(stages);
        assert_eq!(rust_label, rattle_label);
        assert_eq!(public, rust_label);
        assert_eq!(public.0, bytes);

        // Verify direct raw FFI contract on StageBytes.
        let raw: Vec<rt::StageBytes> = stages
            .iter()
            .map(|s| rt::StageBytes { keeps: s.keeps, scratch: s.scratch })
            .collect();
        let raw_peak = rt::peak(&raw);
        assert_eq!(raw_peak.bytes, bytes);
        assert_eq!(raw_peak.found, winner.is_some());
        if let Some(w) = winner {
            assert_eq!(raw_peak.stage, w);
            assert!(bytes > 0 && w < stages.len());
            assert_eq!(public.1, stages[w].what);
        } else {
            assert_eq!((raw_peak.bytes, raw_peak.stage, public.1), (0, 0, ""));
        }

        // Track coverage across distinct behavioral classes.
        if stages.is_empty() {
            seen[0].fetch_add(1, Relaxed);
        } else if winner.is_none() {
            seen[1].fetch_add(1, Relaxed);
        }
        if bytes == u64::MAX {
            seen[2].fetch_add(1, Relaxed);
        }
        if stages.len() > 32 {
            seen[3].fetch_add(1, Relaxed);
        }
        // Check exact tie and strict first-on-tie.
        let mut kept = 0u64;
        let mut tied = 0usize;
        for (i, s) in stages.iter().enumerate() {
            kept = kept.saturating_add(s.keeps);
            let now = kept.saturating_add(s.scratch);
            assert!(now <= bytes);
            if let Some(w) = winner {
                if i < w {
                    assert!(now < bytes, "stage {i} tied or beat winner {w}");
                }
                if i == w {
                    assert_eq!(now, bytes);
                }
                if now == bytes {
                    tied += 1;
                }
            }
        }
        if tied >= 2 {
            seen[4].fetch_add(1, Relaxed);
            if bytes == u64::MAX {
                seen[5].fetch_add(1, Relaxed);
            }
        }
        if winner.is_some() && bytes < u64::MAX {
            seen[6].fetch_add(1, Relaxed);
        }
    };

    // Focused cases: empty, all-zero, exact ties, duplicate labels, u64::MAX saturation, >32 stages.
    let focused: Vec<Vec<Stage>> = vec![
        vec![],
        vec![step("z", 0, 0)],
        vec![step("z0", 0, 0), step("z1", 0, 0), step("z2", 0, 0)],
        vec![step("z0", 0, 0), step("a", 0, 1), step("z1", 0, 0)],
        vec![step("t0", 0, 100), step("t1", 0, 100)],
        vec![step("dup", 0, 100), step("dup", 0, 100)],
        vec![step("k", 500, 0), step("idle", 0, 0)],
        vec![step("a", 100, 200), step("b", 200, 0), step("c", 0, 0)],
        vec![step("max-k", u64::MAX, 0)],
        vec![step("max-s", 0, u64::MAX)],
        vec![step("max-both", u64::MAX, u64::MAX)],
        vec![step("half", (u64::MAX / 2) + 1, (u64::MAX / 2) + 1)],
        vec![step("pre", u64::MAX - 5, 0), step("sat", 10, 0), step("tie-sat", 1, u64::MAX)],
        vec![step("sat-s", 5, u64::MAX - 2), step("later", u64::MAX, u64::MAX)],
        // Exact boundary around the 32-stage stack buffer (31, 32, 33, 64).
        (0..31).map(|i| step(LABELS[i % LABELS.len()], 1, 10)).collect(),
        (0..32).map(|i| step(LABELS[i % LABELS.len()], 1, 10)).collect(),
        (0..33).map(|i| step(LABELS[i % LABELS.len()], 1, 10)).collect(),
        {
            let mut v: Vec<Stage> = (0..64).map(|i| step(LABELS[i % LABELS.len()], 1, 0)).collect();
            v[31] = step("b31", 1, 500);
            v[32] = step("b32", 1, 499);
            v
        },
        {
            let mut v: Vec<Stage> = (0..64).map(|i| step(LABELS[i % LABELS.len()], 0, 0)).collect();
            v[40] = step("sat40", u64::MAX - 3, 10);
            v[50] = step("sat50", u64::MAX, u64::MAX);
            v
        },
    ];
    for case in &focused {
        check(case);
    }

    // Exercise HostMemory::admit_load end-to-end across focused cases.
    for case in &focused {
        let (need, _) = peak_in_rust(case);
        assert_eq!(HostMemory::of_host(need).admit_load(case), Ok(()));
        if need > 0 {
            let err = HostMemory::of_host(need - 1).admit_load(case).unwrap_err();
            let (_, expected_label) = peak_in_rust(case);
            assert!(err.contains(&format!("this load ({expected_label})")), "{err}");
        }
    }

    // 40,000 seeded random stage lists of lengths 0..=80.
    let mut d = Dice(0x900_9ea4_0002);
    for _ in 0..40_000 {
        let len = match d.below(6) {
            0 => 0,
            1 => 1 + d.below(5),
            2 => 30 + d.below(6), // straddles 32-stage stack threshold
            3 => 33 + d.below(48),
            _ => d.below(16),
        };
        let mode = d.below(5);
        let stages: Vec<Stage> = (0..len)
            .map(|i| {
                let what = LABELS[d.below(LABELS.len())];
                let (keeps, scratch) = match mode {
                    0 => (0, 0),                                       // all-zero lists
                    1 => (d.below(3) as u64 * 10, d.below(3) as u64 * 10), // dense ties
                    2 => (pick_u64(&mut d), pick_u64(&mut d)),         // saturation & edges
                    3 => (if i % 3 == 0 { u64::MAX / 2 } else { 1 }, if i % 2 == 0 { u64::MAX / 2 } else { 0 }),
                    _ => (d.below(1 << 20) as u64, d.below(1 << 20) as u64),
                };
                Stage { what, keeps, scratch }
            })
            .collect();
        check(&stages);
    }

    for (idx, count) in seen.iter().enumerate() {
        let n = count.load(Relaxed);
        assert!(n >= 50, "peak branch {idx} only hit {n} times");
    }

    // Confirm check_load admits empty/zero lists through the live production entry.
    assert_eq!(hostmem::check_load(&[]), Ok(()));
    assert_eq!(hostmem::check_load(&[step("zero", 0, 0)]), Ok(()));

    let report = both::report();
    let line = report.lines().find(|l| l.contains("SafetyCore")).expect("SafetyCore report line");
    println!("{line}");
    assert!(line.contains(" 0 differ"), "{line}");
}

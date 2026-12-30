//! Tests of the issue policies of a stage.

use super::*;
use crate::engine::nemochonk::cards::decode_cache::dummy_launch;
use std::os::unix::ffi::OsStrExt;

#[test]
fn dag_sched_settings_fail_closed() {
    use Schedule::*;
    assert_eq!(Schedule::parse(None), Ok(Default));
    for (s, mode, listed, timed) in [
        ("default", Default, StageOrder::Listed, StageOrder::Time),
        (
            "large-gemm-first",
            LargeGemmFirst,
            StageOrder::LargeGemm,
            StageOrder::TimeLargeGemm,
        ),
        (
            "polish-burst",
            PolishBurst,
            StageOrder::PolishBurst,
            StageOrder::PolishBurst,
        ),
        (
            "chain-polish-burst",
            ChainPolishBurst,
            StageOrder::PolishBurst,
            StageOrder::PolishBurst,
        ),
        (
            "feed-polish-burst",
            FeedPolishBurst,
            StageOrder::PolishBurst,
            StageOrder::PolishBurst,
        ),
        (
            "polish-short-cover",
            PolishShortCover,
            StageOrder::PolishShortCover,
            StageOrder::PolishShortCover,
        ),
        (
            "polish-v2-gentle",
            PolishV2Gentle,
            StageOrder::PolishV2Gentle,
            StageOrder::PolishV2Gentle,
        ),
        (
            "chain-polish-v2",
            ChainPolishV2,
            StageOrder::PolishV2Gentle,
            StageOrder::PolishV2Gentle,
        ),
        (
            "feed-polish-v2",
            FeedPolishV2,
            StageOrder::PolishV2Gentle,
            StageOrder::PolishV2Gentle,
        ),
        (
            "chain-ticket-local",
            ChainTicketLocal,
            StageOrder::PolishV2TicketLocal,
            StageOrder::PolishV2TicketLocal,
        ),
        (
            "feed-ticket-local",
            FeedTicketLocal,
            StageOrder::PolishV2TicketLocal,
            StageOrder::PolishV2TicketLocal,
        ),
        (
            "chain-v2-burst",
            ChainV2Burst,
            StageOrder::PolishV2Burst,
            StageOrder::PolishV2Burst,
        ),
        (
            "chain-siblings",
            ChainSiblings,
            StageOrder::PolishV2Siblings,
            StageOrder::PolishV2Siblings,
        ),
        ("chain-time", ChainTime, StageOrder::Time, StageOrder::Time),
        (
            "chained-priority",
            ChainedPriority,
            StageOrder::TimeLargeGemm,
            StageOrder::TimeLargeGemm,
        ),
    ] {
        assert_eq!(Schedule::parse(Some(s.as_ref())), Ok(mode));
        if matches!(
            mode,
            ChainTicketLocal | FeedTicketLocal | ChainV2Burst | ChainSiblings
        ) {
            assert!(mode.check(true, false, false).is_err());
        }
        assert_eq!(mode.decode(StageOrder::Listed), listed);
        assert_eq!(mode.decode(StageOrder::Time), timed);
        let mtp = if matches!(
            mode,
            PolishBurst
                | ChainPolishBurst
                | FeedPolishBurst
                | PolishShortCover
                | PolishV2Gentle
                | ChainPolishV2
                | FeedPolishV2
                | ChainV2Burst
                | ChainSiblings
                | FeedTicketLocal
                | ChainTicketLocal
        ) {
            listed
        } else {
            StageOrder::Listed
        };
        assert_eq!(listed.for_mtp(), mtp);
        assert_eq!(timed.for_mtp(), mtp);
        if mode != Default {
            assert!(mode.check(false, false, true).is_err());
            assert!(mode.check(true, true, true).is_err());
            assert!(mode.check(true, false, true).is_ok());
            assert_eq!(mode.check(true, false, false).is_err(), mode.chains());
            assert!(listed.require_inside(0, 1, 2).is_err());
        }
    }
    for bad in [
        b"".as_slice(),
        b"Default",
        b"time",
        b"chain-time ",
        b"polish-burst ",
        b"chain-polish",
        b"polish-v2",
        b"chain-polish-v2 ",
        b"feed-polish-V2",
        b"chain-ticket-local ",
        b"feed-ticket",
        b"chain-v2-Burst",
        b"chain-sibling",
        b"\xff",
    ] {
        assert!(Schedule::parse(Some(OsStr::from_bytes(bad)))
            .unwrap_err()
            .contains(ENV));
    }
}

fn node(p: &[usize]) -> Node {
    Node {
        op: Operation::Tpc(dummy_launch().unwrap()),
        after: p.to_vec(),
    }
}

#[test]
fn dag_sched_selects_ready_work_and_preserves_edges() {
    let nodes = vec![node(&[]), node(&[]), node(&[0]), node(&[1]), node(&[2, 3])];
    let initial = [
        Work::new(Some(1 << 12), &[]),
        Work::new(Some(1 << 24), &[]),
        Work::new(None, &[0]),
        Work::new(None, &[1]),
        Work::new(None, &[2, 3]),
    ];
    let mut work = initial;
    let order = Priority::LargeGemm.order(&mut work).unwrap();
    for rule in [
        Priority::LargeGemm,
        Priority::FeedMatrix,
        Priority::PolishBurst,
        Priority::PolishShortCover,
    ] {
        let run = || rule.order(&mut initial.clone()).unwrap();
        assert_eq!(run(), run());
    }
    assert_eq!(order, [1, 0, 2, 3, 4]);
    assert_eq!(work[0].depth, 2);
    let out = remap(nodes.clone(), &order).unwrap();
    assert_eq!(out[2].after, [1]);
    assert_eq!(out[3].after, [0]);
    assert_eq!(out[4].after, [2, 3]);
    let mut tie = [Work::new(None, &[]); 65];
    tie[64] = Work::new(Some(1 << 24), &[]);
    assert_eq!(
        &Priority::FeedMatrix.order(&mut tie).unwrap()[..2],
        &[0, 64]
    );
    for bad in [
        vec![0, 1],
        vec![1, 0, 3, 3, 4],
        vec![2, 0, 1, 3, 4],
        vec![0, 1, 2, 3, 5],
    ] {
        assert!(remap(nodes.clone(), &bad).is_err());
    }
    for bad in [node(&[0, 0]), node(&[1]), node(&[2])] {
        for rule in [
            Priority::LargeGemm,
            Priority::PolishBurst,
            Priority::PolishShortCover,
        ] {
            assert!(rule.issue(vec![node(&[]), bad.clone()]).is_err());
        }
    }
}

#[test]
fn dag_sched_polish_moves_a_vector_across_two_siblings_in_two_passes() {
    // The ready-set seed starts 0, 6, 3, 1. Each pass moves node 1 one place closer to 0.
    let v = |p: &'static [usize]| Work::new(None, p);
    let m = |mib, p: &'static [usize]| Work::new(Some(mib << 20), p);
    let mut work = [
        v(&[]),
        v(&[0]),
        m(48u64, &[1]),
        v(&[]),
        m(1363, &[0, 2]),
        v(&[1, 2, 3, 4]),
        v(&[]),
        v(&[6]),
        v(&[2, 6]),
        v(&[4]),
        m(1087, &[0, 2, 6, 9]),
        m(1155, &[8]),
    ];
    assert_eq!(
        Priority::PolishBurst.order(&mut work).unwrap(),
        [0, 1, 6, 3, 2, 7, 8, 4, 9, 11, 5, 10]
    );
    let mut vectors = [v(&[]), v(&[]), v(&[1])];
    assert_eq!(
        Priority::PolishBurst.order(&mut vectors).unwrap(),
        [0, 1, 2]
    );
}

#[test]
fn dag_sched_polish_tracks_earlier_inputs_past_equal_clocks() {
    // Swapping two vector steps leaves both clocks unchanged. The matrix still
    // consumes the earlier result of step 4, so its release must be recomputed.
    let v = Work::new(None, &[]);
    let mut work = [
        v,
        v,
        v,
        v,
        Work::new(None, &[0, 1]),
        Work::new(Some(1 << 20), &[1, 3, 4]),
    ];
    assert_eq!(
        Priority::PolishBurst.order(&mut work).unwrap(),
        [1, 3, 0, 4, 2, 5]
    );
}

#[test]
fn dag_sched_short_cover_uses_earliest_finish_for_equal_starts() {
    // The first vector keeps its engine busy for 6000 ticks. A 1 MiB product
    // takes 2000 ticks in the release model, while the larger product needs more.
    let mut work = [
        Work::new(None, &[]),
        Work::new(Some(64 << 20), &[]),
        Work::new(Some(1 << 20), &[]),
        Work::new(None, &[0, 1, 2]),
    ];
    assert_eq!(
        Priority::PolishShortCover.order(&mut work).unwrap(),
        [2, 0, 1, 3]
    );
}

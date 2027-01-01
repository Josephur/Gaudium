//! The free blocks of host memory that the preflight reports (`hostmem/free_blocks.rt`): texts as the kernel writes them
//! and damaged ones.
use super::{alike, num, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_decisions::{HpBlocksUnknown as Unknown, HpBlocksVerdict as Verdict, HpFreeBlocks, HpOverall as Overall};
use gaudium_rattle::hostmem::free_blocks::{self as rt, Unknown as RtUnknown};

fn both(status: &[u8], lists: &[u8], page: u64) -> Result<HpFreeBlocks, Unknown> {
    let in_rattle = || match rt::nodes(status, lists, page) {
        Ok((order, nodes)) => Ok(HpFreeBlocks { order, nodes }),
        Err(RtUnknown::PageSize) => Err(Unknown::PageSize),
        Err(RtUnknown::Status) => Err(Unknown::Status),
        Err(RtUnknown::Lists) => Err(Unknown::Lists),
        Err(RtUnknown::NoZone) => Err(Unknown::NoZone),
    };
    alike(|| v::hp_free_blocks_in_rust(status, lists, page), in_rattle)
}

fn verdict(free: Option<u64>) -> Verdict {
    let code = |v: Verdict| v as u8;
    alike(|| code(v::hp_blocks_check_in_rust(free)), || rt::check(free));
    v::hp_blocks_check_in_rust(free)
}

const LOW_ZONES: &str = "Node 0, zone      DMA 1 1 1 1 1 1 1 1 0 1 2 \nNode 0, zone    DMA32 1722 1546 614 495 90 50 25 9 38 131 22 \n";
const SMALL_ALONE: &str = "46600 43392 29411 28324 18105 12228 6690 3147 380 0 0 \n";
const LARGE: &str = "9 9 9 9 9 9 9 9 9 3 4 \n";

#[test]
fn blocks_of_dma32_or_of_a_node_that_is_not_allowed_do_not_count() {
    let normal = |node: u32, counts: &str| format!("Node {node}, zone   Normal {counts}");
    let first = b"Name:\tx\nMems_allowed_list:\t0\nThreads:\t1\n";
    // the texts of an open that failed: large blocks in the lower zones alone
    let failed = format!("{LOW_ZONES}{}", normal(0, SMALL_ALONE));
    let none = both(first, failed.as_bytes(), 4096).unwrap();
    assert_eq!(none, HpFreeBlocks { order: 9, nodes: vec![(0, 0)] });
    assert_eq!(verdict(Some(none.total())), Verdict::HpBlocksNone);
    // no zone Normal at all: not known, and no warning
    assert_eq!(both(first, LOW_ZONES.as_bytes(), 4096), Err(Unknown::NoZone));
    // the second node has large blocks, and only a process that may use it counts them
    let two = format!("{failed}{}", normal(1, LARGE));
    assert_eq!(both(first, two.as_bytes(), 4096).unwrap().nodes, [(0, 0)]);
    assert_eq!(both(b"Mems_allowed_list:\t0-1\n", two.as_bytes(), 4096).unwrap().nodes, [(0, 0), (1, 7)]);
    assert_eq!(both(b"Mems_allowed_list:\t7\n", two.as_bytes(), 4096), Err(Unknown::NoZone));
    assert_eq!(both(b"Name:\tx\n", two.as_bytes(), 4096).unwrap().total(), 7);
}

#[test]
fn texts_as_the_kernel_writes_them_and_damaged_ones_read_alike() {
    let mut d = Dice(691);
    let mut reached = Reached::default();
    for _ in 0..40_000 {
        let nodes = 1 + d.below(3);
        let list = match d.below(6) {
            0 => String::new(),
            1 => "Mems_allowed_list:\t0-1,3\n".into(),
            2 => format!("Mems_allowed_list:\t{}-{}\n", d.below(3), d.below(4)),
            3 => format!("Mems_allowed_list:\t{},{}\n", d.below(4), d.below(4)),
            _ => format!("Mems_allowed_list:\t0-{}\n", nodes - 1),
        };
        let mut status = format!("Name:\tx\nMems_allowed:\t3\n{list}Threads:\t1\n").into_bytes();
        let mut lists = String::new();
        for node in 0..nodes {
            for zone in ["DMA", "DMA32", "Normal", "Movable"] {
                if d.below(4) > 0 {
                    lists += &format!("Node {node}, zone {zone:>8} ");
                    let empty = d.below(3) == 0;
                    for order in 0..if d.below(20) == 0 { d.below(12) } else { 11 } {
                        lists += &format!("{:6} ", if empty && order > 4 { 0 } else { num(&mut d) });
                    }
                    lists += "\n";
                }
            }
        }
        let mut lists = lists.into_bytes();
        for text in [&mut status, &mut lists] {
            if d.below(4) == 0 && !text.is_empty() {
                let at = d.below(text.len());
                match d.below(3) {
                    0 => text[at] = b" \t\n,-+0:x\xff"[d.below(10)],
                    1 => text.truncate(at),
                    _ => drop(text.remove(at)),
                }
            }
        }
        let page = [4096, 4096, 16 << 10, 64 << 10, 2 << 20, num(&mut d)][d.below(6)];
        let answer = both(&status, &lists, page);
        let free = answer.as_ref().ok().map(|b| alike(|| v::hp_blocks_total_in_rust(&b.nodes), || rt::total(&b.nodes)));
        let verdict = verdict(free);
        for (what, is) in [("page size", Unknown::PageSize), ("status", Unknown::Status), ("lists", Unknown::Lists), ("no zone", Unknown::NoZone)] {
            reached.note(what, answer == Err(is));
        }
        reached.note("some", verdict == Verdict::HpBlocksFree);
        reached.note("none", verdict == Verdict::HpBlocksNone);
        assert_eq!(answer.is_err(), verdict == Verdict::HpBlocksUnknown);
    }
    reached.each_at_least(400);
}

#[test]
fn the_order_holds_two_mib_and_no_smaller_one_does() {
    let mut d = Dice(692);
    for page in (0..64).map(|bit| 1u64 << bit).chain((0..20_000).map(|_| num(&mut d))) {
        let order = alike(|| v::hp_open_block_order(page), || rt::order(page));
        let holds = |order: u32| u128::from(page) << order >= 2 << 20;
        match order {
            Some(order) => assert!(holds(order) && (order == 0 || !holds(order - 1)), "{page}"),
            None => assert!(!page.is_power_of_two() && page < 2 << 20, "{page}"),
        }
    }
}

#[test]
fn free_blocks_never_block_an_open() {
    for block in [false, true] {
        for warn in [false, true] {
            for free in [None, Some(0), Some(1), Some(u64::MAX)] {
                let blocks = verdict(free);
                alike(|| v::hp_overall_of_in_rust(block, warn, blocks) as u8, || rt::overall(block, warn, blocks as u8));
                let overall = v::hp_overall_of(block, warn, blocks);
                assert_eq!(overall == Overall::HpBlock, block);
                assert!(block || free != Some(0) || overall == Overall::HpWarn);
                assert!(block || warn || free == Some(0) || overall == Overall::HpPass);
            }
        }
    }
}

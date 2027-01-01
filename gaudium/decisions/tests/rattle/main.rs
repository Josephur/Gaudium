//! Decisions of this crate that exist in Rattle too (`gaudium/rattle/rt/src/safety/`, and
//! `hostmem/free_blocks.rt`), each asked of both: numbers at
//! the limits of 64 bits and around each other, and every state with every event. Where Rust ends the process over a
//! number that does not fit, Rattle says that there is none. One file for each module of Rattle.
#![cfg(feature = "rattle")]
use gaudium_both::both::{self, Dice, Part, Same};
use std::panic::{catch_unwind, resume_unwind, UnwindSafe};

mod cache_pieces;
mod cache_store;
mod free_blocks;
mod draft_head;
mod heap_table;
mod lanes;
mod lm_head;
mod load_parts;
mod nic_core;
mod prefix_reuse;
mod radar;
mod slabs;
mod snapshot_mem;
mod snapshot_slots;
mod v2_moe_sram;

const EDGES: [u64; 22] = [
    0, 1, 2, 3, 4, 7, 8, 127, 128, 4095, 4096, 1 << 20, (1 << 28) - 1, 1 << 28, (1 << 32) - 1, 1 << 32, 96 << 30, 1 << 62,
    u64::MAX / 3, u64::MAX / 2, u64::MAX - 1, u64::MAX,
];

/// A number at a limit, a small one, or any.
fn num(d: &mut Dice) -> u64 {
    match d.below(3) {
        0 => EDGES[d.below(EDGES.len())],
        1 => d.below(20) as u64,
        _ => d.next() >> d.below(64),
    }
}

/// A number at `x`, beside it, or any.
fn near(d: &mut Dice, x: u64) -> u64 {
    match d.below(4) {
        0 => x,
        1 => x.wrapping_add(1),
        2 => x.wrapping_sub(1),
        _ => num(d),
    }
}

/// What Rust answers, or none where it ends the process over a number that does not fit 64 bits. That panic alone
/// counts as none and is not written. Any other goes on and fails the test.
fn or_none<T>(f: impl FnOnce() -> T + UnwindSafe) -> Option<T> {
    fn no_number(why: &(dyn std::any::Any + Send)) -> bool {
        let text = why.downcast_ref::<String>().map(String::as_str).or_else(|| why.downcast_ref::<&str>().copied());
        text == Some("a number past 64 bits")
    }
    static QUIET: std::sync::Once = std::sync::Once::new();
    QUIET.call_once(|| {
        let written = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !no_number(info.payload()) {
                written(info)
            }
        }));
    });
    let answer = match catch_unwind(f) {
        Ok(answer) => Some(answer),
        Err(why) if no_number(&*why) => None,
        Err(why) => resume_unwind(why),
    };
    answer
}

/// Both answers to one question, and Rust's back. A difference fails the test in every profile (`both::compare` alone
/// only writes it in a release build).
#[track_caller]
fn alike<T: PartialEq>(rust: impl Fn() -> T, rattle: impl Fn() -> T) -> T {
    let (answer, same) = both::compare(Part::SafetyCore, 8, || Same(rust()), || Same(rattle()));
    assert!(same, "Rust and Rattle differ");
    answer.0
}

/// How often each answer came up, so that a test of refusals alone does not pass.
#[derive(Default)]
struct Reached(std::collections::BTreeMap<&'static str, usize>);

impl Reached {
    fn note(&mut self, what: &'static str, it: bool) {
        *self.0.entry(what).or_default() += usize::from(it);
    }

    /// Yes, no and no number, each on its own.
    fn answer(&mut self, names: [&'static str; 3], answer: Option<bool>) {
        self.note(names[0], answer == Some(true));
        self.note(names[1], answer == Some(false));
        self.note(names[2], answer.is_none());
    }

    fn each_at_least(self, times: usize) {
        for (what, seen) in self.0 {
            println!("{what}: {seen} times");
            assert!(seen >= times, "{what}: only {seen} times");
        }
    }
}

#[test]
#[should_panic(expected = "something else")]
fn another_panic_is_no_answer() {
    or_none(|| -> u64 { panic!("something else") });
}

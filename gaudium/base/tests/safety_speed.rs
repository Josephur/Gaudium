//! How long the safety decisions take in Rust and in Rattle. No card and no test of an answer
//! (`safety_rust_and_rattle.rs` is that): a table to read.
//!
//! ```text
//! GAUDIUM_RATTLE=rattle tools/rattle/cargo test --release --locked -p gaudium-base --test safety_speed -- --ignored --nocapture
//! ```
//!
//! The first table is each decision alone, both languages in one process. The second is what the engine calls, in
//! the language that `GAUDIUM_RATTLE` names: run it with `rust` and with `rattle` and compare the two.
// the twins `_in_rust` are functions of the snapshot: a build that generates `verified` has none
#![cfg(all(feature = "rattle", not(feature = "rusty-bends")))]
use gaudium_base::both::{self, race};
use gaudium_base::circuit_breaker::replay;
use gaudium_base::prefix_park::{self, plan, plan::SlotAsk};
use gaudium_base::verified as v;
use gaudium_rattle::safety::{circuit_breaker as cb, prefix_park as park, snapshot_mem as mem, snapshot_slots as slots};
use std::hint::black_box as bb;
use std::time::Instant;

const GIB: u64 = 1 << 30;

/// The plan of a load: 96 GiB of card, 80 planned, parking of 3 GiB in slots of 4096 rows.
fn ask() -> SlotAsk {
    SlotAsk { most: 3 * GIB, rows: 4096, tile: 128, runs: 16, piece: 128 * 256, state: 4096, ring: 65_536, planned: 80 * GIB, usable: Some(94 * GIB) }
}

/// An answer that is computed and not looked at.
fn eat<T>(answer: T) {
    let _ = answer;
}

/// The best time of a call in ns, of many turns.
fn best(mut f: impl FnMut()) -> f64 {
    let mut turn = |calls: u32| {
        let t = Instant::now();
        (0..calls).for_each(|_| f());
        t.elapsed().as_nanos() as f64 / f64::from(calls)
    };
    let calls = (200_000.0 / turn(1).max(1.0)).clamp(1.0, 20_000.0) as u32;
    (0..40).map(|_| turn(calls)).fold(f64::MAX, f64::min)
}

#[test]
#[ignore = "a speed table, no card: run with --release --ignored --nocapture"]
fn how_long_the_safety_decisions_take() {
    let (total, planned, usable, slot) = (96 * GIB, 80 * GIB, 94 * GIB, 135 * (1 << 20));
    println!("\n| Decision alone | Bytes | Rust | Rattle | Rattle / Rust |\n|---|---|---|---|---|");
    race("hbm_usable", 24, || eat(bb(v::hbm_usable_in_rust(bb(total), bb(GIB), bb(GIB)))), || eat(bb(mem::usable(bb(total), bb(GIB), bb(GIB)))));
    race("hbm_check_fit", 16, || eat(bb(v::hbm_check_fit_in_rust(bb(planned), bb(usable)))), || eat(bb(mem::fit(bb(planned), bb(usable)))));
    race("hbm_grant_prefix_slots", 32, || eat(bb(v::hbm_grant_prefix_slots_in_rust(bb(22), bb(slot), bb(planned), bb(usable)))), || eat(bb(slots::grant(bb(22), bb(slot), bb(planned), bb(usable)))));
    race("pc_grant_checked", 32, || eat(bb(v::pc_grant_checked_in_rust(bb(22), bb(slot), bb(planned), bb(usable)))), || eat(bb(slots::grant_checked(bb(22), bb(slot), bb(planned), bb(usable)))));
    race("ln_plan_fits", 32, || eat(bb(v::ln_plan_fits_in_rust(bb(4), bb(3 * GIB), bb(planned), bb(usable)))), || eat(bb(mem::plan_fits(bb(4), bb(3 * GIB), bb(planned), bb(usable)))));
    race("ln_lanes_fit", 24, || eat(bb(v::ln_lanes_fit_in_rust(bb(3 * GIB), bb(planned), bb(usable)))), || eat(bb(mem::lanes_fit(bb(3 * GIB), bb(planned), bb(usable)))));
    race("hc_budget_fits", 24, || eat(bb(v::hc_budget_fits_in_rust(bb(8 * GIB), bb(40 * GIB), bb(64 * GIB)))), || eat(bb(mem::host_budget_fits(bb(8 * GIB), bb(40 * GIB), bb(64 * GIB)))));
    race("admit_gib", 8, || eat(bb(plan::admit_gib_in_rust(bb(2.7)))), || eat(bb(park::admit_gib(bb(2.7)))));
    let a = ask();
    race("slot_plan", 72, || eat(bb(plan::slot_plan_in_rust(bb(&a)))), || eat(bb(plan::slot_plan_in_rattle(bb(&a)))));
    race("life of a slot, all 28", 28, || eat(bb(plan::life_table_in_rust())), || eat(bb(park::life_table())));
    race("guard, all states at 16 nudges", 152, || eat(bb(replay::guard_table_in_rust(bb(16)))), || eat(bb(cb::guard_table(bb(16)))));
    // a reply that loops at 5 tokens through 2 nudges to the end, and one of 4096 tokens that never loops
    for (name, reply, nudges) in [("reply that loops, 390 tokens", vec![5u64; 390], 2), ("reply of 4096 tokens", (0..4096).map(|i| 300 + i % 7).collect(), 0)] {
        race(name, reply.len() * 8, || eat(bb(replay::replay_in_rust(bb(&reply), 8, 128, nudges))), || eat(bb(replay::replay_in_rattle(bb(&reply), 8, 128, nudges))));
    }
    let row: Vec<u16> = (0..32_000u32).map(|i| (i.wrapping_mul(40_503) as u16) & 0x7f7f).collect();
    race("first_bad, row of 32,000", row.len() * 2, || eat(bb(gaudium_base::circuit_breaker::first_bad(bb(&row)))), || eat(bb(cb::first_bad(bb(&row)))));

    let side = format!("{:?}", both::side()).to_lowercase();
    println!("\n| What the engine calls | GAUDIUM_RATTLE={side} |\n|---|---|");
    let row = |name: &str, ns: f64| println!("| {name} | {ns:.1} ns |");
    row("hbm_usable", best(|| eat(bb(v::hbm_usable(bb(total), bb(GIB), bb(GIB))))));
    row("hbm_check_fit", best(|| eat(bb(v::hbm_check_fit(bb(planned), bb(usable))))));
    row("hbm_grant_prefix_slots", best(|| eat(bb(v::hbm_grant_prefix_slots(bb(22), bb(slot), bb(planned), bb(usable))))));
    row("pc_grant_checked", best(|| eat(bb(v::pc_grant_checked(bb(22), bb(slot), bb(planned), bb(usable))))));
    row("ln_plan_fits", best(|| eat(bb(v::ln_plan_fits(bb(4), bb(3 * GIB), bb(planned), bb(usable))))));
    row("ln_lanes_fit", best(|| eat(bb(v::ln_lanes_fit(bb(3 * GIB), bb(planned), bb(usable))))));
    row("hc_budget_fits", best(|| eat(bb(v::hc_budget_fits(bb(8 * GIB), bb(40 * GIB), bb(64 * GIB))))));
    row("slot_plan", best(|| eat(bb(plan::slot_plan(bb(&a))))));
    // what a start and a load decide of their memory, once each
    let load = || {
        let usable = v::hbm_usable(bb(total), bb(GIB), bb(GIB));
        let fit = v::hbm_check_fit(bb(planned), usable);
        let lanes = v::ln_lanes_fit(bb(3 * GIB), bb(planned), usable);
        let fits = v::ln_plan_fits(lanes.min(4), bb(3 * GIB), bb(planned), usable);
        let host = v::hc_budget_fits(bb(8 * GIB), bb(40 * GIB), bb(64 * GIB));
        eat(bb((fit, fits, host, plan::slot_plan(bb(&SlotAsk { usable: Some(usable), ..a })))));
    };
    row("the memory decisions of a load, 6", best(load));
    let options = || {
        let mut args: Vec<String> = ["gaudium", prefix_park::FLAG_GB, "2.7", prefix_park::FLAG_ROWS, "2048", "--serve"].map(String::from).to_vec();
        let mut front = prefix_park::FrontOptions::default();
        while front.take_one(&mut args).unwrap() {}
        eat(bb(front.finish()));
    };
    row("the parking options of a start", best(options));
    row("check at a start: breaker (8 periods, 128 tokens, 0 nudges)", best(|| replay::proved(bb(8), bb(128), bb(0)).unwrap()));
    row("check at a start: breaker with 16 nudges", best(|| replay::proved(bb(8), bb(128), bb(16)).unwrap()));
    row("check at a start: life of a parking slot", best(|| plan::proved().unwrap()));
}

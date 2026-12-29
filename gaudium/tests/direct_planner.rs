//! The shared Direct planner as a host program (`gaudium/rattle/planner`), built by two compilers.
//!
//! The planner is the engine's own files, read here once more from where they are. The requests
//! below go through them and the program's words (`protocol.rs`), and the answers are pinned by a
//! digest. So a change of what the planner answers shows here, with no other compiler at hand.
//!
//! `the_native_planner_answers_as_rust_does` gives the same requests to a program that speaks those
//! words, and takes no answer but the one of this build. `tools/rattle/planner check` builds that
//! program from the same files with OpenRattle and runs the test on it.
#[path = "../src/engine/direct_order.rs"]
mod direct_order;
#[path = "../src/engine/direct_prompt.rs"]
mod direct_prompt;
#[path = "../src/engine/direct_schedule/priority.rs"]
mod priority;
#[path = "../rattle/planner/src/protocol.rs"]
mod protocol;

use std::fmt::Write as _;
use std::io::Write as _;
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, Stdio};

/// The number of requests, and the digests of their lines and of the lines of their answers. A
/// change of the planner that changes an answer changes the last one: run
/// `tools/rattle/planner check` on the new code before you write the new numbers here.
const PINNED: (usize, u64, u64) = (48078, 0xA77ECE43CE28E7CD, 0x4FF02B05F64CF3E5);

/// The largest number of the program's words.
const MOST: u64 = u64::MAX;

/// Numbers that the same seed gives on every host (SplitMix64).
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn of<T: Copy>(&mut self, all: impl AsRef<[T]>) -> T {
        let all = all.as_ref();
        all[self.below(all.len() as u64) as usize]
    }
}

fn digest(lines: &[String]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for byte in lines.iter().flat_map(|line| line.bytes().chain([b'\n'])) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

const CUTS: [&str; 9] = ["end", "end", "end", "stay", "over", "zero", "most", "grid 5", "less 1"];
const TOGETHER: [&str; 6] = ["yes", "yes", "no", "even 4", "long 3", "long 0"];
const TAILS: [&str; 2] = ["shift", "smaller"];

/// Every cursor of every prompt at four widths, at the limits around one and two tiles: the cases of
/// the planner's own test of its capacity edges, and one row past the capacity.
fn tiles_at_every_edge(out: &mut Vec<String>) {
    for width in [1u64, 3, 8, 17] {
        let capacity = width * 4;
        for tail in TAILS {
            for len in 1..=capacity + 1 {
                for at in 0..=len {
                    for limit in [0, width - 1, width, 2 * width - 1, 2 * width] {
                        out.push(format!("tile {width} {capacity} 1 {tail} {at} {len} {limit} end yes"));
                    }
                }
            }
        }
    }
}

/// Loads and prompts at the ends of the numbers, where a sum or a product could leave them.
fn tiles_at_the_ends_of_the_numbers(out: &mut Vec<String>, n: &mut Numbers) {
    let near = |n: &mut Numbers, x: u64| match n.below(4) {
        0 => x,
        1 => x.saturating_sub(1),
        2 => x.saturating_add(1),
        _ => n.next() % x.max(1),
    };
    for _ in 0..6000 {
        let width = n.of([1, 2, 16, 1 << 31, 1 << 62, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, MOST - 1, MOST]);
        // a load has room for its width
        let capacity = match n.below(4) {
            0 => width,
            1 => width.saturating_add(1),
            2 => width.saturating_add(n.next() % width),
            _ => MOST,
        };
        let len = n.of([1, width, capacity, capacity - width, MOST]);
        let len = near(n, len);
        let at = n.of([0, len, capacity - width, width, MOST]);
        let at = near(n, at);
        let limit = n.of([0, width, width.saturating_mul(2), width.wrapping_mul(2), MOST]);
        let limit = near(n, limit);
        let (paired, tail) = (n.below(2), n.of(TAILS));
        let (cut, together) = (n.of(CUTS), n.of(TOGETHER));
        out.push(format!("tile {width} {capacity} {paired} {tail} {at} {len} {limit} {cut} {together}"));
    }
}

/// Whole prompts, tile after tile, under each rule of cutting and pairing.
fn walks(out: &mut Vec<String>, n: &mut Numbers) {
    for _ in 0..3000 {
        let width = 1 + n.below(48);
        let capacity = width + n.below(width * 8);
        let len = n.below(capacity + 2);
        let at = n.below(len + 1);
        let some = n.below(width * 3);
        let limit = n.of([width, width * 2, width * 2 - 1, MOST, some]);
        let cut = match n.below(6) {
            0 => format!("grid {}", 1 + n.below(width * 2)),
            1 => format!("less {}", n.below(width + 1)),
            2 => n.of(CUTS).to_string(),
            _ => "end".to_string(),
        };
        let together = match n.below(5) {
            0 => format!("even {}", 1 + n.below(width * 2)),
            1 => format!("long {}", n.below(width + 2)),
            2 => "no".to_string(),
            _ => "yes".to_string(),
        };
        let (paired, tail) = (n.below(2), n.of(TAILS));
        out.push(format!("walk {width} {capacity} {paired} {tail} {at} {len} {limit} {cut} {together}"));
    }
    // more submissions than one answer holds
    out.push("walk 1 5000 0 shift 0 5000 1 end no".to_string());
    out.push(format!("walk 2 {MOST} 1 shift 0 {MOST} {MOST} end yes"));
}

/// A range of device bytes: in one of a few buffers, so that many meet, with the empty, the
/// reversed, the touching and the largest among them.
fn range(n: &mut Numbers, buffers: u64) -> (u64, u64) {
    let base = n.below(buffers) * 1024 + n.below(128);
    match n.below(16) {
        0 => (base, base),
        1 => (base + 8, base),
        2 => (MOST - n.below(4), MOST),
        3 => (0, MOST),
        4 => (n.below(buffers) * 1024, n.below(buffers) * 1024 + 1024),
        _ => (base, base + 1 + n.below(256)),
    }
}

fn access(line: &mut String, n: &mut Numbers, buffers: u64) {
    let (reads, writes) = (n.below(5), n.below(4));
    write!(line, " {reads} {writes}").unwrap();
    for _ in 0..reads + writes {
        let (from, to) = range(n, buffers);
        write!(line, " {from} {to}").unwrap();
    }
}

/// Control edges of `ops` operations. One in `bad` lists goes wrong in one of the ways the planner
/// refuses, and may do so more than once, so that the first one named counts.
fn control(line: &mut String, n: &mut Numbers, ops: u64, bad: u64) {
    let count = if ops < 2 { n.below(2) } else { n.below(ops + 1) };
    let wrong = n.one_in(bad);
    write!(line, " {count}").unwrap();
    for _ in 0..count {
        let (before, after) = if ops >= 2 && !(wrong && n.one_in(3)) {
            let before = n.below(ops - 1);
            (before, before + 1 + n.below(ops - 1 - before))
        } else {
            match n.below(4) {
                0 => (n.below(ops + 1), ops + n.below(3)),
                1 => (n.below(ops + 2), n.below(ops + 2)),
                2 => (MOST, n.below(ops + 1)),
                _ => (n.below(ops + 1), n.below(ops + 1).min(1)),
            }
        };
        write!(line, " {before} {after}").unwrap();
    }
}

fn orders(out: &mut Vec<String>, n: &mut Numbers) {
    // the cases of the planner's own tests
    out.push("order 6 0 1 0 10 1 1 0 10 10 20 1 1 0 10 20 30 1 1 10 30 0 10 1 1 40 50 50 60 1 0 5 6 0".to_string());
    out.push("order 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 0 2".to_string());
    out.push("order 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 2 1".to_string());
    out.push("order 2 0 1 4 4 1 1 4 4 4 4 0".to_string());
    out.push("order 0 0".to_string());
    out.push("order 0 1 0 0".to_string());
    out.push("order 1 0 0 1 0 0".to_string());
    for case in 0..1700 {
        let ops = if case < 1500 { n.below(40) } else { 65 + n.below(140) };
        let buffers = 2 + n.below(16);
        let mut line = format!("order {ops}");
        for _ in 0..ops {
            access(&mut line, n, buffers);
        }
        control(&mut line, n, ops, 6);
        out.push(line);
    }
    // more independent writers than one operation can wait for, in chains and without
    for (writers, chained) in [(64u64, false), (65, false), (65, true), (200, true), (200, false)] {
        let mut line = format!("order {}", writers + 1);
        for i in 0..writers {
            write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
        }
        write!(line, " 1 1 0 {} {} {}", writers * 8, 1u64 << 20, (1u64 << 20) + 8).unwrap();
        let edges = if chained { writers.saturating_sub(64) } else { 0 };
        write!(line, " {edges}").unwrap();
        for i in 0..edges {
            write!(line, " {} {}", i, i + 64).unwrap();
        }
        out.push(line);
    }
}

/// The operations of a schedule: ` N` and then each one's kind, bytes and predecessors. One in
/// `bad` has an edge the planner refuses.
fn work(line: &mut String, n: &mut Numbers, ops: u64, bad: u64) -> Vec<Vec<u64>> {
    let dense = 1 + n.below(6);
    let wrong = n.one_in(bad);
    let mut edges = Vec::new();
    write!(line, " {ops}").unwrap();
    for i in 0..ops {
        let bytes = match n.below(8) {
            0 => 0,
            1 => 1,
            2 => MOST,
            3 => 1u64 << n.below(64),
            4 => (1u64 << n.below(64)) - 1,
            _ => n.below(1 << 30),
        };
        let mut after: Vec<u64> = (0..i).filter(|_| n.below(dense * 4) == 0).collect();
        if n.one_in(3) {
            after.reverse();
        }
        if wrong && n.one_in(ops.max(2) / 2) {
            match n.below(4) {
                0 => after.push(i),
                1 => after.push(i + 1 + n.below(3)),
                2 => after.push(MOST),
                _ => after.extend(after.first().copied().or(Some(i))),
            }
        }
        write!(line, " {} {bytes} {}", n.below(2), after.len()).unwrap();
        for p in &after {
            write!(line, " {p}").unwrap();
        }
        edges.push(after);
    }
    edges
}

fn weights(n: &mut Numbers) -> String {
    match n.below(6) {
        0 => "critical".to_string(),
        1 => "0 0 0 0 0 0".to_string(),
        2 => (0..6).map(|_| n.of(["-2147483648", "2147483647", "0", "-1", "1"])).collect::<Vec<_>>().join(" "),
        // few values, so that many operations tie
        3 => (0..6).map(|_| (n.below(3) as i64 - 1).to_string()).collect::<Vec<_>>().join(" "),
        _ => (0..6).map(|_| (n.below(65) as i64 - 32).to_string()).collect::<Vec<_>>().join(" "),
    }
}

fn issues(out: &mut Vec<String>, n: &mut Numbers) {
    out.push("issue critical 0".to_string());
    out.push("issue 0 0 0 0 0 0 1 1 0 0".to_string());
    out.push("issue critical 3 0 0 0 1 1 1 0 0 2 0".to_string());
    // the last operation with a wrong edge is the one named
    out.push("issue critical 4 0 0 1 2 0 0 0 0 0 1 3 0 0 0".to_string());
    out.push("issue critical 4 0 0 0 0 0 0 0 0 2 1 1 0 0 2 0 0".to_string());
    for case in 0..2600 {
        let ops = if case < 2400 { n.below(48) } else { 100 + n.below(160) };
        let mut line = format!("issue {}", weights(n));
        work(&mut line, n, ops, 8);
        out.push(line);
    }
}

fn places(out: &mut Vec<String>, n: &mut Numbers) {
    for _ in 0..1800 {
        let ops = n.below(40);
        let mut line = "place".to_string();
        let edges = work(&mut line, n, ops, 12);
        let mut order: Vec<u64> = match n.below(6) {
            0 => (0..ops).rev().collect(),
            // an order that keeps every edge: of the operations whose predecessors are out, any one
            1 | 2 | 3 => {
                let mut left: Vec<u64> = (0..ops).collect();
                let mut order = Vec::new();
                while !left.is_empty() {
                    let ready: Vec<usize> = (0..left.len()).filter(|&k| edges[left[k] as usize].iter().all(|p| order.contains(p))).collect();
                    if ready.is_empty() {
                        order.append(&mut left);
                    } else {
                        order.push(left.remove(n.of(&ready)));
                    }
                }
                order
            }
            _ => (0..ops).collect(),
        };
        if !order.is_empty() {
            let at = n.below(order.len() as u64) as usize;
            match n.below(12) {
                0 => order[at] = n.below(ops),
                1 => order[at] = ops + n.below(2),
                2 => order[at] = MOST,
                3 => drop(order.pop()),
                4 => order.push(n.below(ops)),
                5 => order.swap(at, 0),
                _ => {}
            }
        }
        write!(line, " {}", order.len()).unwrap();
        for i in &order {
            write!(line, " {i}").unwrap();
        }
        out.push(line);
    }
}

fn plans(out: &mut Vec<String>, n: &mut Numbers) {
    out.push("plan critical 3 0 0 0 1 0 32 1 1 1 1 8 20 64 90 0 2 0 1 20 25 0 0".to_string());
    out.push("plan critical 0 0 0".to_string());
    // a group that is no run of the operations
    out.push("plan critical 1 0 0 0 0 1 1 0 0".to_string());
    out.push("plan critical 1 0 0 0 0 1 0 2 0".to_string());
    out.push(format!("plan critical 1 0 0 0 0 1 {MOST} {MOST} 0"));
    for case in 0..900 {
        let ops = if case < 800 { n.below(40) } else { 70 + n.below(150) };
        let buffers = 2 + n.below(16);
        let mut line = format!("plan {} {ops}", weights(n));
        for _ in 0..ops {
            write!(line, " {} {}", n.below(2), n.below(1 << 24)).unwrap();
            access(&mut line, n, buffers);
        }
        let groups = n.below(3);
        write!(line, " {groups}").unwrap();
        for _ in 0..groups {
            let from = n.below(ops + 1);
            write!(line, " {from} {}", from + n.below(ops + 1 - from)).unwrap();
        }
        control(&mut line, n, ops, 10);
        out.push(line);
    }
}

/// Lines that are no request.
const NO_REQUESTS: [&str; 30] = [
    "",
    " ",
    "plan",
    "tiles 1 1 0 shift 0 1 1 end yes",
    "tile",
    "tile 1 1 0 shift 0 1 1 end",
    "tile 1 1 0 shift 0 1 1 end yes 0",
    "tile 1 1 2 shift 0 1 1 end yes",
    "tile 1 1 0 Shift 0 1 1 end yes",
    "tile 1 1 0 shift 0 1 1 grid 0 yes",
    "tile 1 1 0 shift 0 1 1 end even 0",
    "tile 1 1 0 shift 0 1 -1 end yes",
    "tile 1 1 0 shift 0 1 +1 end yes",
    "tile 1 1 0 shift 0 1 0x1 end yes",
    "tile 1 1 0 shift 0 1 18446744073709551616 end yes",
    "tile 1 1 0 shift 0 1 99999999999999999999999999 end yes",
    "order",
    "order 1",
    "order 2 0 0 0",
    "order 1 0 1 5 0",
    "order 18446744073709551615 0",
    "order 1 9 9 0",
    "issue 0 0 0 0 0 1 0 0 0",
    "issue 0 0 0 0 0 2147483648 1 0 0 0",
    "issue 0 0 0 0 0 -2147483649 1 0 0 0",
    "issue 0 0 0 0 0 - 1 0 0 0",
    "issue 0 0 0 0 0 --1 1 0 0 0",
    "issue critical 1 2 0 0",
    "issue critical 1 0 0 3 0",
    "place 1 0 0 0 5 0",
];

/// Loads that no engine makes: the planner ends the program with these words.
const IMPOSSIBLE_LOADS: [&str; 5] = [
    "tile 0 5 1 shift 0 1 1 end yes",
    "tile 6 5 1 smaller 0 1 6 end yes",
    "walk 0 0 0 shift 0 0 0 end no",
    "tile 18446744073709551615 1 1 shift 0 1 1 end yes",
    "walk 2 1 0 smaller 0 1 2 end yes",
];
const IMPOSSIBLE: &str = "assertion failed: width > 0 && width <= capacity";

fn requests() -> Vec<String> {
    let (mut out, mut n) = (Vec::new(), Numbers(0x0802_D12E_C7_91A2));
    out.push("tile 32 90 1 shift 32 76 64 end yes".to_string());
    out.push("tile 16 64 1 shift 48 65 32 end yes".to_string());
    out.push("tile 16 64 1 shift 10 53 32 stay yes".to_string());
    out.push("tile 16 64 1 shift 10 53 32 over yes".to_string());
    tiles_at_every_edge(&mut out);
    tiles_at_the_ends_of_the_numbers(&mut out, &mut n);
    walks(&mut out, &mut n);
    orders(&mut out, &mut n);
    issues(&mut out, &mut n);
    places(&mut out, &mut n);
    plans(&mut out, &mut n);
    out.extend(NO_REQUESTS.map(String::from));
    out
}

fn answers(requests: &[String]) -> Vec<String> {
    requests.iter().map(|request| protocol::answer(request)).collect()
}

#[test]
fn the_answers_are_the_pinned_ones() {
    let requests = requests();
    let answers = answers(&requests);
    let now = (requests.len(), digest(&requests), digest(&answers));
    assert_eq!(now, PINNED, "the requests or the planner's answers changed: PINNED = ({}, {:#018X}, {:#018X})", now.0, now.1, now.2);
}

#[test]
fn answers_with_a_known_reading() {
    for (request, answer) in [
        // the second tile of a pair starts earlier, so that its padding ends with the load
        ("tile 32 90 1 shift 32 76 64 end yes", "tile 32-64 58-76 read 1:17"),
        ("tile 32 90 1 smaller 32 76 64 end yes", "tile 32-64 read -"),
        ("tile 16 64 1 shift 48 65 32 end yes", "tile none"),
        ("tile 16 64 1 shift 10 53 32 stay yes", "tile none"),
        ("tile 16 64 1 shift 10 53 32 over yes", "tile none"),
        ("tile 16 64 1 shift 10 53 15 end yes", "tile none"),
        ("walk 16 64 1 shift 0 53 32 end yes", "walk 0-16 16-32 read - | 32-48 48-53 read 1:4 | none"),
        ("walk 16 64 0 shift 0 20 32 grid 5 yes", "walk 0-5 read - | 5-10 read - | 10-15 read - | 15-20 read 0:4 | none"),
        // a pair needs twice the largest width that has a double
        (
            "tile 9223372036854775808 18446744073709551615 1 shift 0 18446744073709551615 18446744073709551615 end yes",
            "tile 0-9223372036854775808 read -",
        ),
        ("order 6 0 1 0 10 1 1 0 10 10 20 1 1 0 10 20 30 1 1 10 30 0 10 1 1 40 50 50 60 1 0 5 6 0", "order [] [0] [0] [1,2] [] [3]"),
        ("order 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 0 2", "order [] [0] [0]"),
        ("order 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 2 1", "order refused: control edge 2 -> 1 does not go forward inside 3 operations"),
        // of two wrong edges, the first in the list is the one named
        ("order 2 0 0 0 0 2 1 5 1 0", "order refused: control edge 1 -> 5 does not go forward inside 2 operations"),
        ("order 2 0 1 4 4 1 1 4 4 4 4 0", "order [] []"),
        ("issue 0 0 0 0 0 0 3 0 0 0 1 1 1 0 0 2 0", "issue order 0,1,2 at 0,1,2"),
        // the lower of equal operations goes first, here after the one that keeps the engine of the last
        ("issue 0 0 0 0 0 1 3 0 0 0 1 0 0 0 0 0", "issue order 0,2,1 at 0,2,1"),
        // of two operations with a wrong edge, the later one is named
        ("issue critical 4 0 0 1 2 0 0 0 0 0 1 3 0 0 0", "issue refused: invalid edge 3 -> 2"),
        ("issue critical 4 0 0 0 0 0 0 0 0 2 1 1 0 0 2 0 0", "issue refused: invalid edge 0 -> 3"),
        ("place 2 0 0 0 0 0 1 0 2 1 0", "place order 1,0 refused: invalid issue at 0, source 1"),
        ("place 2 0 0 0 0 0 1 0 1 0", "place order 0 refused: wrong schedule length"),
        ("plan critical 3 0 0 0 1 0 32 1 1 1 1 8 20 64 90 0 2 0 1 20 25 0 0", "plan [] [0] [0] order 0,1,2 at 0,1,2"),
        ("plan critical 1 0 0 0 0 1 0 2 0", "bad request"),
        ("", "bad request"),
    ] {
        assert_eq!(protocol::answer(request), answer, "{request}");
    }
    for request in NO_REQUESTS {
        assert_eq!(protocol::answer(request), "bad request", "{request}");
    }
}

/// A number of the answer `words`, which may end one of its lists.
fn numbers(words: &str) -> Vec<usize> {
    words.split(',').filter(|word| !word.is_empty()).map(|word| word.parse().unwrap()).collect()
}

/// The proved bounds of the native program (`gaudium/rattle/planner/specs/Lib.antt`), read once more
/// from the answers of this build: none of them may make that program refuse.
#[test]
fn every_answer_keeps_the_bounds_the_native_program_proves() {
    let requests = requests();
    let (mut tiles, mut lists, mut orders) = (0, 0, 0);
    for (request, answer) in requests.iter().zip(answers(&requests)) {
        let (ask, said): (Vec<&str>, Vec<&str>) = (request.split(' ').collect(), answer.split(' ').collect());
        match said[0] {
            "tile" | "walk" if said[1] != "none" || said.len() > 2 => {
                let number = |word: &str| word.parse::<usize>().unwrap();
                let (width, capacity, len, limit) = (number(ask[1]), number(ask[2]), number(ask[6]), number(ask[7]));
                let mut at = number(ask[5]);
                for step in said[1..].split(|word| *word == "|") {
                    let read = step.iter().position(|word| *word == "read");
                    let Some(read) = read else { continue };
                    let spans: Vec<(usize, usize)> = step[..read].iter().map(|span| span.split_once('-').unwrap()).map(|(a, b)| (number(a), number(b))).collect();
                    assert!(spans.len() == 1 || spans.len() == 2 && width.checked_mul(2).is_some_and(|pair| pair <= limit), "{request}");
                    assert!(width <= limit, "{request}");
                    for &(start, end) in &spans {
                        assert!(start <= at && at < end && end <= len && end - start <= width && start.checked_add(width).is_some_and(|reach| reach <= capacity), "{request}: {answer}");
                        at = end;
                        tiles += 1;
                    }
                    let (start, end) = spans[spans.len() - 1];
                    match step[read + 1].split_once(':') {
                        Some((buffer, row)) => assert!(end == len && number(row) == len - start - 1 && number(row) < width && number(buffer) == spans.len() - 1, "{request}"),
                        None => assert!(end < len, "{request}"),
                    }
                }
            }
            "order" | "plan" | "issue" | "place" => {
                let mut k = 1;
                while said.get(k).is_some_and(|word| word.starts_with('[')) {
                    let list = numbers(said[k].trim_matches(|c| c == '[' || c == ']'));
                    assert!(list.iter().all(|&p| p < k - 1) && list.windows(2).all(|pair| pair[0] < pair[1]), "{request}");
                    lists += 1;
                    k += 1;
                }
                if said.get(k) == Some(&"order") && said.get(k + 2) == Some(&"at") {
                    let (order, at) = (numbers(said[k + 1]), numbers(said[k + 3]));
                    assert_eq!(order.len(), at.len(), "{request}");
                    assert!(order.iter().enumerate().all(|(place, &old)| old < at.len() && at[old] == place), "{request}");
                    orders += 1;
                }
            }
            _ => {}
        }
    }
    assert!(tiles > 20_000 && lists > 20_000 && orders > 2_000, "{tiles} tiles, {lists} lists, {orders} orders");
}

#[test]
fn an_impossible_load_ends_the_program_with_the_planners_words() {
    for request in IMPOSSIBLE_LOADS {
        let end = std::panic::catch_unwind(|| protocol::answer(request)).expect_err(request);
        assert_eq!(end.downcast_ref::<&str>(), Some(&IMPOSSIBLE), "{request}");
    }
}

/// What `program` writes for these lines, and how it ends.
fn run(program: &std::ffi::OsStr, lines: &[String]) -> (Vec<String>, String, std::process::ExitStatus) {
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("the planner starts");
    let mut input = child.stdin.take().unwrap();
    let text: String = lines.iter().flat_map(|line| [line.as_str(), "\n"]).collect();
    let writer = std::thread::spawn(move || input.write_all(text.as_bytes()));
    let out = child.wait_with_output().unwrap();
    // a program that ended early no longer reads
    let _ = writer.join().unwrap();
    let said = String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect();
    (said, String::from_utf8_lossy(&out.stderr).into_owned(), out.status)
}

/// `GAUDIUM_DIRECT_PLANNER` names the program. `tools/rattle/planner check` builds it with OpenRattle
/// and runs this test. The Rust example `direct_planner` of any profile passes it too.
#[test]
#[ignore = "needs a built planner program: tools/rattle/planner check"]
fn the_native_planner_answers_as_rust_does() {
    let program = std::env::var_os("GAUDIUM_DIRECT_PLANNER").expect("GAUDIUM_DIRECT_PLANNER: the planner program to compare");
    let requests = requests();
    let rust = answers(&requests);
    assert_eq!((requests.len(), digest(&requests), digest(&rust)), PINNED, "run this test on the pinned answers");
    let (native, errors, status) = run(&program, &requests);
    assert!(status.success() && errors.is_empty(), "{status}: {errors}");
    for (k, request) in requests.iter().enumerate() {
        assert_eq!(native.get(k), Some(&rust[k]), "request {k}: {request}");
    }
    assert_eq!(native.len(), rust.len());
    // A panic ends an OpenRattle program by an illegal instruction, and a Rust one with status 101.
    for request in IMPOSSIBLE_LOADS {
        let (said, errors, status) = run(&program, &[request.to_string(), "tile 1 1 0 shift 0 1 1 end no".to_string()]);
        assert!(said.is_empty() && errors.contains(IMPOSSIBLE), "{request}: {said:?} {errors}");
        assert!(status.signal() == Some(4) || status.code() == Some(101), "{request}: {status}");
    }
    println!("{} requests, answers {:#018X}, {} loads refused by the program's end", requests.len(), digest(&native), IMPOSSIBLE_LOADS.len());
}

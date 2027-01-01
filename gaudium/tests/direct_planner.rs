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
use gaudium_base::process::{Command, ExitStatus, Stdio};

/// The number of requests, and the digests of their lines and of the lines of their answers. A
/// change of the planner that changes an answer changes the last one: run
/// `tools/rattle/planner check` on the new code before you write the new numbers here.
const PINNED: (usize, u64, u64) = (48347, 0x89BF0322FC52A722, 0x5D87A018E5A19B9D);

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
    // more independent writers than one packet can name, in chains and without
    for (writers, chained) in [(64u64, false), (65, false), (65, true), (200, true), (200, false)] {
        out.push(fan_in(writers, chained));
    }
}

/// `order`: a reader of all the bytes of `writers` operations that write 8 bytes each, with the
/// control edges of the planner's chains or with none.
fn fan_in(writers: u64, chained: bool) -> String {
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
    line
}

/// `bound`: a reader of all the bytes of `writers` operations that write 8 bytes each.
fn fan_in_bound(writers: u64) -> String {
    let mut line = format!("bound {}", writers + 1);
    for i in 0..writers {
        write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
    }
    write!(line, " 1 1 0 {} {} {} 0", writers * 8, 1u64 << 20, (1u64 << 20) + 8).unwrap();
    line
}

/// `bound`: 2-stage interlocking cascade where node 128 has 64 waits and node 129 has 65 waits.
fn cascade_bound() -> String {
    let mut line = String::from("bound 130");
    for i in 0..128u64 {
        write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
    }
    write!(line, " 1 1 0 {} {} {}", 64 * 8, 1u64 << 20, (1u64 << 20) + 8).unwrap();
    write!(line, " 2 1 {} {} {} {} {} {} 0", 64 * 8, 128 * 8, 1u64 << 20, (1u64 << 20) + 8, 1u64 << 21, (1u64 << 21) + 8).unwrap();
    line
}

/// `bound`: 4-stage deep cascade requiring four repair passes.
fn deep_cascade_bound() -> String {
    let mut line = String::from("bound 258");
    for i in 0..254u64 {
        write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
    }
    let base = 1u64 << 20;
    write!(line, " 1 1 0 {} {} {}", 64 * 8, base, base + 8).unwrap();
    write!(line, " 2 1 {} {} {} {} {} {}", 64 * 8, 127 * 8, base, base + 8, base + 8, base + 16).unwrap();
    write!(line, " 2 1 {} {} {} {} {} {}", 127 * 8, 190 * 8, base + 8, base + 16, base + 16, base + 24).unwrap();
    write!(line, " 2 1 {} {} {} {} {} {} 0", 190 * 8, 254 * 8, base + 16, base + 24, base + 24, base + 32).unwrap();
    line
}

/// `bound`: 65 interlocking joins piling edges onto one shared target node.
fn shared_target_bound(prefill_target: bool) -> String {
    let base = if prefill_target { 64u64 } else { 0 };
    let total = base + 128 + 1 + 65;
    let mut line = format!("bound {total}");
    for i in 0..base {
        write!(line, " 0 1 {} {}", (1u64 << 22) + i * 8, (1u64 << 22) + i * 8 + 8).unwrap();
    }
    for i in 0..128u64 {
        write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
    }
    let target_out = 1u64 << 20;
    if prefill_target {
        write!(line, " 1 1 {} {} {} {}", 1u64 << 22, (1u64 << 22) + 64 * 8, target_out, target_out + 8).unwrap();
    } else {
        write!(line, " 0 1 {} {}", target_out, target_out + 8).unwrap();
    }
    for t in 0..65u64 {
        let out = (1u64 << 21) + t * 8;
        write!(line, " 2 1 {} {} {} {} {} {}", t * 8, (t + 64) * 8, target_out, target_out + 8, out, out + 8).unwrap();
    }
    line.push_str(" 0");
    line
}

/// `bound`: 70 even writers interleaved with 70 unrelated odd operations.
fn noncontiguous_bound() -> String {
    let writers = 70u64;
    let mut line = format!("bound {}", writers * 2 + 1);
    for i in 0..writers {
        write!(line, " 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
        let side = (1u64 << 24) + i * 8;
        write!(line, " 0 1 {} {}", side, side + 8).unwrap();
    }
    write!(line, " 1 1 0 {} {} {} 0", writers * 8, 1u64 << 20, (1u64 << 20) + 8).unwrap();
    line
}

fn bounds(out: &mut Vec<String>, n: &mut Numbers) {
    out.push("bound 0 0".to_string());
    out.push("bound 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 0 2".to_string());
    out.push("bound 3 1 1 0 4 8 12 0 1 0 4 1 0 100 101 1 2 1".to_string());
    out.push("bound 2 0 0 0 0 2 1 5 1 0".to_string());
    for writers in [64u64, 65, 130, 200] {
        out.push(fan_in_bound(writers));
    }
    out.push(noncontiguous_bound());
    out.push(cascade_bound());
    out.push(deep_cascade_bound());
    out.push(shared_target_bound(false));
    out.push(shared_target_bound(true));
    // Control edges pushing past MAX_WAITS with duplicates.
    let mut ctrl_over = format!("bound 69{} 72", " 0 0".repeat(69));
    for i in 0..68 {
        write!(ctrl_over, " {i} 68").unwrap();
    }
    ctrl_over.push_str(" 0 68 1 68 0 1 0 1");
    out.push(ctrl_over);
    // Over-budget graph and wrong control edge priority under `bound`.
    let [dense_order, _] = dense(256, 257);
    out.push(dense_order.replacen("order ", "bound ", 1));
    out.push(KNOWN.0.to_string());
    for (control, _) in WRONG_EDGES {
        let [order_req, _] = dense_with(control);
        out.push(order_req.replacen("order ", "bound ", 1));
    }
    for case in 0..200 {
        let ops = if case < 140 { n.below(40) } else { 65 + n.below(140) };
        let buffers = 2 + n.below(16);
        let mut line = format!("bound {ops}");
        for _ in 0..ops {
            access(&mut line, n, buffers);
        }
        control(&mut line, n, ops, 8);
        out.push(line);
    }
}

/// `plan`: the same reader and writers, with the writers as one group or as none.
fn fan_in_plan(writers: u64, grouped: bool) -> String {
    let mut line = format!("plan critical {}", writers + 1);
    for i in 0..writers {
        write!(line, " 0 0 0 1 {} {}", i * 8, i * 8 + 8).unwrap();
    }
    write!(line, " 0 0 1 1 0 {} {} {}", writers * 8, 1u64 << 20, (1u64 << 20) + 8).unwrap();
    if grouped {
        write!(line, " 1 0 {writers} 0").unwrap();
    } else {
        line.push_str(" 0 0");
    }
    line
}

/// A request that has an answer, to follow one that has none.
const KNOWN: (&str, &str) = ("tile 32 90 1 shift 32 76 64 end yes", "tile 32-64 58-76 read 1:17");

/// What is said of a graph whose lists are too long for an answer.
const LONG: &str = "too large: more than 65536 predecessors";

/// The most operations and edges of a graph request (`OPERATIONS` and `EDGES` of the program's words).
const OPERATIONS: usize = 8192;
const EDGES: usize = 65536;

/// A graph of `ops` operations that touch no byte and wait for nothing, as `order` and as `issue`.
fn idle(ops: usize) -> [String; 2] {
    [format!("order {ops}{} 0", " 0 0".repeat(ops)), format!("issue critical {ops}{}", " 0 0 0".repeat(ops))]
}

/// Two operations with `edges` control edges between them, all the same one.
fn edged(edges: usize) -> String {
    format!("order 2 0 0 0 0 {edges}{}", " 0 1".repeat(edges))
}

/// 200 operations with `groups` groups of all of them: 136 chain edges each.
fn grouped(groups: usize) -> String {
    format!("plan critical 200{} {groups}{} 0", " 0 0 0 0".repeat(200), " 0 200".repeat(groups))
}

/// `writers` operations that write 8 bytes each and `readers` that each read all of them, as `order`
/// and as `plan`: each reader waits for each writer, and no list implies another.
fn dense(writers: u64, readers: u64) -> [String; 2] {
    let (ops, all) = (writers + readers, writers * 8);
    let write = |kind: &str| (0..writers).map(|i| format!("{kind} 0 1 {} {}", i * 8, i * 8 + 8)).collect::<String>();
    let read = |kind: &str| format!("{kind} 1 0 0 {all}").repeat(readers as usize);
    [format!("order {ops}{}{} 0", write(""), read("")), format!("plan critical {ops}{}{} 0 0", write(" 0 0"), read(" 1 9"))]
}

/// The verbs of a graph whose first operations already have more predecessors than an answer may,
/// before 1,000 writes that nothing reads, with these control edges: `order` and `plan`.
fn dense_with(control: &str) -> [String; 2] {
    let more = |kind: &str| (0..1000).map(|i| format!("{kind} 0 1 {} {}", (1 << 20) + i * 8, (1 << 20) + i * 8 + 8)).collect::<String>();
    let [order, plan] = dense(256, 257);
    let order = order.replacen("order 513", "order 1513", 1);
    let plan = plan.replacen("critical 513", "critical 1513", 1);
    [
        format!("{}{} {control}", order.strip_suffix(" 0").unwrap(), more("")),
        format!("{}{} 0 {control}", plan.strip_suffix(" 0 0").unwrap(), more(" 0 0")),
    ]
}

/// Control edges of [`dense_with`]: two wrong ones after a right one, each kind of wrong first, and
/// what the planner says of them.
const WRONG_EDGES: [(&str, &str); 3] = [
    ("3 0 1512 9 7 5 1513", "control edge 9 -> 7 does not go forward inside 1513 operations"),
    ("3 0 1512 5 1513 9 7", "control edge 5 -> 1513 does not go forward inside 1513 operations"),
    ("2 1512 1512 9 7", "control edge 1512 -> 1512 does not go forward inside 1513 operations"),
];

/// `order`: `ops` operations that each read what the last one wrote, with these control edges.
fn chain(ops: u64, control: &str) -> String {
    let links: String = (1..ops).map(|i| format!(" 1 1 {} {} {} {}", i * 8 - 8, i * 8, i * 8, i * 8 + 8)).collect();
    format!("order {ops} 0 1 0 8{links} {control}")
}

/// The bounds of the program itself: a walk of as many submissions as one answer holds, of one
/// fewer and of one more, a cut past the largest number, and graphs at and past the budget. A
/// request with a known answer follows each that is refused, since the program has to go on.
fn at_the_bounds_of_the_program(out: &mut Vec<String>) {
    for len in [4095, 4096, 4097] {
        out.push(format!("walk 1 5000 0 shift 0 {len} 1 end no"));
    }
    let last = MOST - 1;
    out.push(format!("tile 1 {MOST} 0 shift {last} {MOST} 1 over yes"));
    out.push(format!("tile {MOST} {MOST} 0 shift 0 {MOST} {MOST} over yes"));
    out.push(format!("walk 1 {MOST} 0 shift {last} {MOST} 1 over yes"));
    out.push(format!("tile 1 {MOST} 0 shift {last} {MOST} 1 end yes"));
    out.push(format!("tile 1 {MOST} 0 shift {} {last} 1 over yes", last - 1));
    // the planner's table for these would be 298 MiB
    out.extend(idle(50_000));
    out.push(KNOWN.0.to_string());
    out.extend(idle(OPERATIONS));
    out.extend(idle(OPERATIONS + 1));
    out.push(KNOWN.0.to_string());
    out.extend([edged(EDGES), edged(EDGES + 1), KNOWN.0.to_string()]);
    out.extend([grouped(481), grouped(482), KNOWN.0.to_string()]);
    out.push(format!("issue critical 2 0 0 0 0 0 {}{}", EDGES + 1, " 0".repeat(EDGES + 1)));
    // a short request with a long answer: 4 million predecessors in the last two
    for (writers, readers) in [(256, 256), (256, 257), (2048, 2048)] {
        out.extend(dense(writers, readers));
        out.push(KNOWN.0.to_string());
    }
    // a wrong control edge counts before the length of the answer
    for (control, _) in WRONG_EDGES {
        out.extend(dense_with(control));
    }
    out.extend(dense_with("1 0 1512"));
    out.push(KNOWN.0.to_string());
    // a program so long that the planner is asked about it in parts
    out.push(chain(2000, "2 0 1999 7 9"));
    out.push(chain(2000, "2 9 7 0 2000"));
    // a count past the budget is refused where it is read, whatever follows it
    out.push(format!("order 9000{}", " x".repeat(9000)));
    out.push(KNOWN.0.to_string());
    for (writers, grouped) in [(64, false), (65, false), (65, true)] {
        out.push(fan_in_plan(writers, grouped));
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
const NO_REQUESTS: [&str; 32] = [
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
    "bound",
    "bound 1",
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
    at_the_bounds_of_the_program(&mut out);
    bounds(&mut out, &mut n);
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

#[test]
fn a_walk_ends_with_more_only_where_the_planner_has_another_submission() {
    for (len, end) in [
        (4095, " | 4093-4094 read - | 4094-4095 read 0:0 | none"),
        // as many as one answer holds, and the prompt ends with the last
        (4096, " | 4094-4095 read - | 4095-4096 read 0:0 | none"),
        (4097, " | 4094-4095 read - | 4095-4096 read - | more"),
        (5000, " | 4094-4095 read - | 4095-4096 read - | more"),
    ] {
        let answer = protocol::answer(&format!("walk 1 5000 0 shift 0 {len} 1 end no"));
        assert!(answer.ends_with(end), "{len}: {}", &answer[answer.len() - 60..]);
        assert_eq!(answer.matches(" read ").count(), len.min(4096), "{len}");
    }
    // a walk the planner ends early says so, at any length
    assert_eq!(protocol::answer("walk 1 5000 0 shift 4096 4096 1 end no"), "walk none");
}

#[test]
fn a_cut_past_the_end_is_refused_at_the_largest_number_too() {
    let last = MOST - 1;
    for (request, answer) in [
        (format!("tile 1 {MOST} 0 shift {last} {MOST} 1 over yes"), "tile none".to_string()),
        (format!("tile {MOST} {MOST} 0 shift 0 {MOST} {MOST} over yes"), "tile none".to_string()),
        (format!("walk 1 {MOST} 0 shift {last} {MOST} 1 over yes"), "walk none".to_string()),
        // the tile is there for a cut that keeps its end
        (format!("tile 1 {MOST} 0 shift {last} {MOST} 1 end yes"), format!("tile {last}-{MOST} read 0:0")),
        (format!("tile 1 {MOST} 0 shift {last} {MOST} 1 most yes"), format!("tile {last}-{MOST} read 0:0")),
        // one row lower there is a row past the end, as anywhere
        (format!("tile 1 {MOST} 0 shift {} {last} 1 over yes", last - 1), "tile none".to_string()),
        (format!("tile 1 {MOST} 0 shift {} {last} 1 end yes", last - 1), format!("tile {}-{last} read 0:0", last - 1)),
    ] {
        assert_eq!(protocol::answer(&request), answer, "{request}");
    }
}

/// The planner keeps a bit for each pair of operations, and its chains an edge for each operation
/// of each group. A request is held to the budget before any of that is made.
#[test]
fn a_graph_past_the_budget_is_refused_before_the_planner_and_the_next_request_answered() {
    let large = |n: usize, what: &str, most: usize| format!("too large: {n} {what}, at most {most}");
    for request in idle(50_000) {
        assert_eq!(protocol::answer(&request), large(50_000, "operations", OPERATIONS));
        assert_eq!(protocol::answer(KNOWN.0), KNOWN.1);
    }
    let [order, issue] = idle(OPERATIONS).map(|request| protocol::answer(&request));
    assert_eq!(order, format!("order{}", " []".repeat(OPERATIONS)));
    assert!(issue.starts_with("issue order 0,1,2,") && issue.ends_with(",8190,8191"), "{}", &issue[..40]);
    for request in idle(OPERATIONS + 1) {
        assert_eq!(protocol::answer(&request), large(OPERATIONS + 1, "operations", OPERATIONS));
    }
    assert_eq!(protocol::answer(&edged(EDGES)), "order [] [0]");
    assert_eq!(protocol::answer(&edged(EDGES + 1)), large(EDGES + 1, "edges", EDGES));
    // 136 chain edges for each group of 200 operations
    assert!(protocol::answer(&grouped(481)).starts_with("plan [] [] "));
    assert_eq!(protocol::answer(&grouped(482)), large(482 * 136, "edges", EDGES));
    assert_eq!(protocol::answer(&format!("issue critical 2 0 0 0 0 0 {}{}", EDGES + 1, " 0".repeat(EDGES + 1))), large(EDGES + 1, "edges", EDGES));
    // the count is judged where it is read: a line that cannot hold it is no request, and one
    // that can is too large whatever follows
    assert_eq!(protocol::answer("order 9000"), "bad request");
    assert_eq!(protocol::answer(&format!("order 9000{}", " x".repeat(9000))), large(9000, "operations", OPERATIONS));
    assert_eq!(protocol::answer(KNOWN.0), KNOWN.1);
}

/// The planner bounds no answer: with 2,048 writers and as many readers of all they wrote, a request
/// of 54 KB has 4 million predecessors.
#[test]
fn an_answer_past_the_budget_is_refused_and_the_next_request_answered() {
    let list = format!(" [{}]", (0..256).map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    let lists = format!("{}{}", " []".repeat(256), list.repeat(256));
    let [order, plan] = dense(256, 256).map(|request| protocol::answer(&request));
    assert_eq!(order, format!("order{lists}"));
    assert!(plan.starts_with(&format!("plan{lists} order ")) && plan.contains(" at "));
    for (writers, readers) in [(256, 257), (2048, 2048)] {
        for request in dense(writers, readers) {
            assert_eq!(protocol::answer(&request), LONG);
            assert_eq!(protocol::answer(KNOWN.0), KNOWN.1);
        }
    }
    // of a wrong control edge the planner's own words come first, as they do for a short answer
    for (control, why) in WRONG_EDGES {
        let [order, plan] = dense_with(control).map(|request| protocol::answer(&request));
        assert_eq!(order, format!("order refused: {why}"));
        assert_eq!(plan, format!("plan refused: {why}"));
    }
    for request in dense_with("1 0 1512") {
        assert_eq!(protocol::answer(&request), LONG);
    }
    // a long program in parts has the lists of the whole, and its control edges at any place
    let links: String = (1..2000).map(|i| format!(" [{}]", i - 1)).collect();
    assert_eq!(protocol::answer(&chain(2000, "2 0 1999 7 9")), format!("order []{links}"));
    assert_eq!(protocol::answer(&chain(2000, "2 9 7 0 2000")), "order refused: control edge 9 -> 7 does not go forward inside 2000 operations");
    let apart = format!("order 3000{} 3 0 1 1500 2999 2998 2999", " 0 0".repeat(3000));
    assert_eq!(protocol::answer(&apart), format!("order [] [0]{} [1500,2998]", " []".repeat(2997)));
}

/// The lists of an answer are the planner's own, of operations as the request names them. The
/// planner does not hold them to the predecessors a packet can name: it makes chains for a group it
/// is told of, and a family holds the nodes it makes of the list to its own bound afterwards.
#[test]
fn the_lists_are_the_planners_own_past_the_predecessors_a_packet_can_name() {
    assert_eq!(direct_order::MAX_WAITS, 64);
    let list = |from: usize, to: usize| format!("[{}]", (from..to).map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    let last = |answer: &str| answer.split(' ').filter(|word| word.starts_with('[')).last().unwrap().to_string();
    // 64 fit a packet
    assert_eq!(last(&protocol::answer(&fan_in(64, false))), list(0, 64));
    // 65 do not, and the list has them all the same: this answer is no program yet
    assert_eq!(last(&protocol::answer(&fan_in(65, false))), list(0, 65));
    // with the planner's chain the first writer goes before the last, and the reader waits for 64
    let chained = protocol::answer(&fan_in(65, true));
    assert_eq!(last(&chained), list(1, 65));
    assert!(chained.ends_with(&format!(" [0] {}", list(1, 65))), "{chained}");
    // `plan` makes the chains itself, of a group that the request names
    let alone = protocol::answer(&fan_in_plan(65, false));
    assert!(alone.contains(&format!(" [] {} order ", list(0, 65))), "{alone}");
    let grouped = protocol::answer(&fan_in_plan(65, true));
    assert!(grouped.contains(&format!(" [0] {} order ", list(1, 65))), "{grouped}");
    assert!(protocol::answer(&fan_in_plan(64, true)).contains(&format!(" [] {} order ", list(0, 64))));
}

#[test]
fn an_in_budget_bound_request_scans_the_graph_once() {
    let request = fan_in_bound(direct_order::MAX_WAITS as u64);
    direct_order::PREDECESSOR_SCANS.with(|scans| scans.set(0));

    let answer = protocol::answer(&request);

    assert!(answer.starts_with("bound ["), "{answer}");
    assert_eq!(direct_order::PREDECESSOR_SCANS.with(|scans| scans.get()), 1);
}

#[test]
fn bound_requests_repair_wait_limits_controls_and_interlocking_joins() {
    let parse_lists = |answer: &str| -> Vec<Vec<usize>> {
        answer
            .split(' ')
            .skip(1)
            .map(|word| numbers(word.trim_matches(|c| c == '[' || c == ']')))
            .collect()
    };
    // Exact MAX_WAITS matches `order` unchanged.
    assert_eq!(
        protocol::answer(&fan_in_bound(64)).strip_prefix("bound ").unwrap(),
        protocol::answer(&fan_in(64, false)).strip_prefix("order ").unwrap()
    );
    // Over-limit contiguous fan-ins match chained `order`.
    for writers in [65u64, 130, 200] {
        assert_eq!(
            protocol::answer(&fan_in_bound(writers)).strip_prefix("bound ").unwrap(),
            protocol::answer(&fan_in(writers, true)).strip_prefix("order ").unwrap()
        );
    }
    // Noncontiguous interleaved writers leave unrelated odd ops completely unchained.
    let noncontig = parse_lists(&protocol::answer(&noncontiguous_bound()));
    assert_eq!(noncontig.len(), 141);
    assert!(noncontig.iter().all(|l| l.len() <= direct_order::MAX_WAITS));
    for i in 0..70 {
        assert!(noncontig[2 * i + 1].is_empty());
    }
    // Adversarial cascades and 65-join shared-target pile-ups keep every node <= MAX_WAITS.
    for req in [
        cascade_bound(),
        deep_cascade_bound(),
        shared_target_bound(false),
        shared_target_bound(true),
    ] {
        let ans = protocol::answer(&req);
        assert!(ans.starts_with("bound "), "{ans}");
        let lists = parse_lists(&ans);
        assert!(lists.iter().all(|l| l.len() <= direct_order::MAX_WAITS), "{req}: {ans}");
    }
    // Invalid control edges use the same error as `order` and precede answer-size refusal.
    assert_eq!(
        protocol::answer("bound 2 0 0 0 0 2 1 5 1 0"),
        "bound refused: control edge 1 -> 5 does not go forward inside 2 operations"
    );
    for (control, why) in WRONG_EDGES {
        let [order_req, _] = dense_with(control);
        assert_eq!(protocol::answer(&order_req.replacen("order ", "bound ", 1)), format!("bound refused: {why}"));
    }
    let [dense_req, _] = dense(256, 257);
    assert_eq!(protocol::answer(&dense_req.replacen("order ", "bound ", 1)), LONG);
}

/// A number of the answer `words`, which may end one of its lists.
fn numbers(words: &str) -> Vec<usize> {
    words.split(',').filter(|word| !word.is_empty()).map(|word| word.parse().unwrap()).collect()
}

/// Check edge order without calling the planner's mapping function. A plan
/// reports its inferred dependencies. For issue and place the request gives
/// the dependencies, including ones listed in a non-canonical order.
fn edges_in_order(ask: &[&str], inferred: &[Vec<usize>], at: &[usize]) -> bool {
    let precedes = |from: usize, to: usize| from < at.len() && at[from] < at[to];
    if ask[0] == "plan" {
        return inferred.len() == at.len()
            && inferred.iter().enumerate().all(|(to, waits)| {
                waits.iter().all(|&from| precedes(from, to))
            });
    }

    let start = match ask[0] {
        "place" => 1,
        "issue" if ask[1] == "critical" => 2,
        "issue" => 7, // six weights
        _ => unreachable!(),
    };
    let mut input = ask[start..].iter();
    let mut next = || input.next().unwrap().parse::<usize>().unwrap();
    if next() != at.len() {
        return false;
    }
    for to in 0..at.len() {
        let (_matrix, _bytes, count) = (next(), next(), next());
        if !(0..count).all(|_| precedes(next(), to)) {
            return false;
        }
    }
    true
}

#[test]
fn an_inverse_permutation_can_still_reverse_a_dependency() {
    let dependencies = [vec![], vec![0]];
    for request in [
        "place 2 0 0 0 0 0 1 0 2 1 0",
        "issue critical 2 0 0 0 0 0 1 0",
        "issue 0 0 0 0 0 0 2 0 0 0 0 0 1 0",
        "plan",
    ] {
        let ask: Vec<_> = request.split_whitespace().collect();
        assert!(edges_in_order(&ask, &dependencies, &[0, 1]));
        assert!(!edges_in_order(&ask, &dependencies, &[1, 0]));
    }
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
            "order" | "bound" | "plan" | "issue" | "place" => {
                let mut k = 1;
                let mut inferred = Vec::new();
                while said.get(k).is_some_and(|word| word.starts_with('[')) {
                    let list = numbers(said[k].trim_matches(|c| c == '[' || c == ']'));
                    assert!(list.iter().all(|&p| p < k - 1) && list.windows(2).all(|pair| pair[0] < pair[1]), "{request}");
                    if said[0] == "bound" {
                        assert!(list.len() <= direct_order::MAX_WAITS, "{request}: {answer}");
                    }
                    inferred.push(list);
                    lists += 1;
                    k += 1;
                }
                if said.get(k) == Some(&"order") && said.get(k + 2) == Some(&"at") {
                    let (order, at) = (numbers(said[k + 1]), numbers(said[k + 3]));
                    assert_eq!(order.len(), at.len(), "{request}");
                    assert!(order.iter().enumerate().all(|(place, &old)| old < at.len() && at[old] == place), "{request}");
                    assert!(edges_in_order(&ask, &inferred, &at), "{request}: {answer}");
                    orders += 1;
                }
            }
            _ => {}
        }
    }
    assert!(tiles > 20_000 && lists > 20_000 && orders > 2_000, "{tiles} tiles, {lists} lists, {orders} orders");
}

const _: [(); 5] = [(); IMPOSSIBLE_LOADS.len()];

#[test]
#[should_panic(expected = "assertion failed: width > 0 && width <= capacity")]
fn an_impossible_load_ends_the_program_with_the_planners_words_0() {
    let _ = protocol::answer(IMPOSSIBLE_LOADS[0]);
}

#[test]
#[should_panic(expected = "assertion failed: width > 0 && width <= capacity")]
fn an_impossible_load_ends_the_program_with_the_planners_words_1() {
    let _ = protocol::answer(IMPOSSIBLE_LOADS[1]);
}

#[test]
#[should_panic(expected = "assertion failed: width > 0 && width <= capacity")]
fn an_impossible_load_ends_the_program_with_the_planners_words_2() {
    let _ = protocol::answer(IMPOSSIBLE_LOADS[2]);
}

#[test]
#[should_panic(expected = "assertion failed: width > 0 && width <= capacity")]
fn an_impossible_load_ends_the_program_with_the_planners_words_3() {
    let _ = protocol::answer(IMPOSSIBLE_LOADS[3]);
}

#[test]
#[should_panic(expected = "assertion failed: width > 0 && width <= capacity")]
fn an_impossible_load_ends_the_program_with_the_planners_words_4() {
    let _ = protocol::answer(IMPOSSIBLE_LOADS[4]);
}

/// The address space the program gets, in KiB: the 256 MiB that an OpenRattle program reserves at
/// its start and half as much again. The planner's table for a graph of 50,000 operations alone
/// is 298 MiB, so a program that does not refuse one ends here.
const ROOM: u64 = 384 << 10;

/// What `program` writes for these lines within [`ROOM`], and how it ends.
fn run(program: &std::ffi::OsStr, lines: &[String]) -> (Vec<String>, String, ExitStatus) {
    let limited = format!("ulimit -v {ROOM} && exec \"$0\"");
    let mut child = Command::new("sh").arg("-c").arg(limited).arg(program).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("the planner starts");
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
    // The graph that once ended the program: 16,777,216 predecessors, more than [`ROOM`] has space
    // for. Each verb gets a program of its own, which has to go on to the next line.
    for request in dense(4096, 4096) {
        let (said, errors, status) = run(&program, &[request.clone(), KNOWN.0.to_string()]);
        assert!(status.success() && errors.is_empty(), "{}: {status}: {errors}", &request[..14]);
        assert_eq!(said, [LONG, KNOWN.1], "{}", &request[..14]);
    }
    // A panic ends an OpenRattle program by an illegal instruction, and a Rust one with status 101.
    for request in IMPOSSIBLE_LOADS {
        let (said, errors, status) = run(&program, &[request.to_string(), "tile 1 1 0 shift 0 1 1 end no".to_string()]);
        assert!(said.is_empty() && errors.contains(IMPOSSIBLE), "{request}: {said:?} {errors}");
        assert!(status.signal() == Some(4) || status.code() == Some(101), "{request}: {status}");
    }
    println!("{} requests, answers {:#018X}, {} loads refused by the program's end", requests.len(), digest(&native), IMPOSSIBLE_LOADS.len());
}

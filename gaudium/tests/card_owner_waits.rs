//! Card owners and the code they wait on use gaudium_both's backend-aware waits.

use std::{fs, path::Path};

#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
#[path = "support/production_code.rs"]
mod production_code;
use ownership_tokens::Tok;
use production_code::production;

const ROOTS: &[&str] = &[
    "src/engine",
    "src/dfusion",
    "src/gguf",
    "src/nic",
    "src/server/fusion.rs",
    "src/server/shutdown.rs",
    "src/vision/host_vit.rs",
    "src/vision/mrope.rs",
    "src/vision/packer.rs",
    "base/src/fp8.rs",
    "card/src/live_report",
    "card/src/nic",
    "card/src/synapse/upload",
    "pictures/src/audio",
    "src/weight_patch/view.rs",
    "video/src/native",
];

const OUTSIDE_OWNER: &[(&str, &str)] = &[
    ("src/engine/moe_slots.rs", "Wave expert staging"),
    (
        "src/engine/multi_card/live_bench.rs",
        "standalone benchmark coordinator, separate card processes",
    ),
    (
        "src/engine/multi_card/transport/roce/live.rs",
        "standalone RoCE qualification owner and offline fixtures",
    ),
    (
        "src/engine/nemochonk/reference/mod.rs",
        "host reference, no card waits for it",
    ),
    ("src/engine/qwen4/ref_twin.rs", "test-only Wave comparison"),
    (
        "card/src/nic/probe_train.rs",
        "host probe fitting after capture closes",
    ),
];

#[derive(Debug, Default, PartialEq, Eq)]
struct Waits {
    scopes: usize,
    joins: usize,
    receives: usize,
    condition_waits: usize,
}

impl Waits {
    const EMPTY: Self = Self { scopes: 0, joins: 0, receives: 0, condition_waits: 0 };
}

// Count, rather than skip, each exception so another wait in the same file fails the check.
const ALLOWED: &[(&str, Waits, &str)] = &[
    (
        "src/engine/direct_load/packing.rs",
        Waits {
            scopes: 2,
            joins: 2,
            ..Waits::EMPTY
        },
        "two unwinding-only scopes, one raw producer join, and one tracked TaskGroup join",
    ),
    (
        "src/engine/direct_sampling.rs",
        Waits {
            scopes: 1,
            joins: 1,
            ..Waits::EMPTY
        },
        "unwinding-only sampling, native already waits with ParkTracker",
    ),
    (
        "src/engine/nemochonk/experts/weights/upload_v2/stream.rs",
        Waits {
            scopes: 0,
            joins: 1,
            ..Waits::EMPTY
        },
        "TaskGroup wait already selects a native ParkTracker",
    ),
    (
        "src/engine/multi_card/worker/launch.rs",
        Waits {
            scopes: 0,
            joins: 1,
            ..Waits::EMPTY
        },
        "in-process host fixture, live workers are subprocesses",
    ),
    (
        "src/engine/muse_glimmer/direct/engine.rs",
        Waits {
            scopes: 0,
            joins: 2,
            ..Waits::EMPTY
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "src/engine/qwen3/direct/engine.rs",
        Waits {
            scopes: 0,
            joins: 2,
            ..Waits::EMPTY
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "src/engine/qwen4/direct/decode.rs",
        Waits {
            scopes: 0,
            joins: 2,
            ..Waits::EMPTY
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "card/src/nic/cores.rs",
        Waits { scopes: 1, ..Waits::EMPTY },
        "test-support player over an ordinary host buffer",
    ),
    (
        "src/weight_patch/view.rs",
        Waits { scopes: 1, joins: 1, ..Waits::EMPTY },
        "host checkpoint view is materialized before opening the engine",
    ),
];

const SOCKET_WORD: &str = "worker socket protocol reads a u64, not a thread channel";
const CARD_OWNER_START: &str = "startup waits for the actual card owner; it cannot treat a parked owner as closed";

const ALLOWED_RECEIVES: &[(&str, usize, &str)] = &[
    ("src/engine/direct_load/packing.rs", 4, "unwinding-only packing; native uses recv_or_stop"),
    ("src/engine/direct_worker/dspine.rs", 27, SOCKET_WORD),
    ("src/engine/direct_worker/embed.rs", 2, SOCKET_WORD),
    ("src/engine/direct_worker/fusion.rs", 14, SOCKET_WORD),
    ("src/engine/direct_worker/link.rs", 1, SOCKET_WORD),
    ("src/engine/direct_worker/owner.rs", 1, SOCKET_WORD),
    ("src/engine/direct_worker.rs", 3, SOCKET_WORD),
    ("src/engine/muse_glimmer/direct/engine.rs", 1, CARD_OWNER_START),
    ("src/engine/nemochonk/runtime/multiuser_tests/host/prompt_store/delta.rs", 1, "host scheduler test fixture"),
    ("src/engine/nemochonk/runtime/multiuser_tests/host.rs", 1, "host scheduler test fixture"),
    ("src/engine/qwen3/direct/engine.rs", 1, CARD_OWNER_START),
    ("src/engine/qwen4/direct/decode.rs", 1, CARD_OWNER_START),
    ("src/engine/shared/worker_link.rs", 5, SOCKET_WORD),
];

const ALLOWED_CONDITION_WAITS: &[(&str, usize, &str)] = &[
    ("src/engine/direct_load/packing.rs", 1, "unwinding-only packing; native uses a bounded check"),
    ("src/engine/multi_card/rotation.rs", 4, "bounded interprocess board wait"),
    ("src/engine/multi_card/users.rs", 1, "unwinding-only feed wait preserves poison recovery"),
    ("src/engine/nemochonk/runtime/scheduler.rs", 1, "records a queued prefix follower without blocking"),
    ("video/src/native/loan.rs", 1, "never release a real card until every borrowed descriptor and mapping returns"),
    ("video/src/native/vcmd.rs", 1, "bounded driver ioctl while draining a submitted video command"),
];

fn waits(src: &str) -> Waits {
    let tokens = production(src);
    let scopes = tokens
        .windows(3)
        .filter(|w| {
            matches!(w, [Tok::Word(path), Tok::Sep, Tok::Word(scope)]
            if path == "thread" && scope == "scope")
        })
        .count();
    let joins = tokens
        .windows(4)
        .filter(|w| {
            matches!(w, [Tok::Punct('.'), Tok::Word(join), Tok::Punct('('), Tok::Punct(')')]
            if join == "join")
        })
        .count();
    let associated_joins = tokens
        .windows(3)
        .filter(|w| {
            matches!(w, [Tok::Word(ty), Tok::Sep, Tok::Word(join)]
            if (ty == "JoinHandle" || ty == "ScopedJoinHandle") && join == "join")
        })
        .count();
    let receives = tokens.windows(4).filter(|w| {
        matches!(w, [Tok::Punct('.'), Tok::Word(recv), Tok::Punct('('), Tok::Punct(')')] if recv == "recv")
    }).count() + tokens.windows(3).filter(|w| {
        matches!(w, [Tok::Word(ty), Tok::Sep, Tok::Word(recv)] if ty == "Receiver" && recv == "recv")
    }).count();
    let condition_waits = tokens.windows(4).filter(|w| {
        matches!(w, [Tok::Punct('.'), Tok::Word(wait), Tok::Punct('('), arg]
            if wait == "wait" && !matches!(arg, Tok::Punct(')')))
    }).count() + tokens.windows(3).filter(|w| {
        matches!(w, [Tok::Word(ty), Tok::Sep, Tok::Word(wait)] if ty == "Condvar" && wait == "wait")
    }).count();
    Waits { scopes, joins: joins + associated_joins, receives, condition_waits }
}

fn scan(root: &Path, dir: &Path, found: &mut Vec<String>) {
    if dir.is_dir() {
        let mut paths: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        for child in paths {
            scan(root, &child, found);
        }
        return;
    }
    if dir.extension().is_none_or(|ext| ext != "rs")
        || dir
            .file_stem()
            .is_some_and(|name| name.to_string_lossy().ends_with("tests"))
    {
        return;
    }
    let rel = dir.strip_prefix(root).unwrap().to_str().unwrap();
    if OUTSIDE_OWNER.iter().any(|(file, _)| *file == rel) {
        return;
    }
    let default = "use gaudium_both::threads";
    let (allowed, why) = ALLOWED.iter().find(|(file, _, _)| *file == rel)
        .map_or((&Waits::EMPTY, default), |(_, count, why)| (count, *why));
    let seen = waits(&fs::read_to_string(dir).unwrap());
    let raw = |list: &[(&str, usize, &'static str)]| list.iter().find(|(file, _, _)| *file == rel)
        .map_or((0, default), |(_, count, why)| (*count, *why));
    let fields = [
        ("scopes", seen.scopes, (allowed.scopes, why)),
        ("joins", seen.joins, (allowed.joins, why)),
        ("receives", seen.receives, raw(ALLOWED_RECEIVES)),
        ("condition waits", seen.condition_waits, raw(ALLOWED_CONDITION_WAITS)),
    ];
    for (kind, count, (expected, why)) in fields {
        if count != expected {
            found.push(format!("{rel}: {kind} {count}, expected {expected} ({why})"));
        }
    }
}

#[test]
fn finds_thread_waits_outside_the_shared_api() {
    assert_eq!(
        waits("fn f() { std::thread::scope(|_| {}); h.join(); }"),
        Waits {
            scopes: 1,
            joins: 1,
            ..Waits::EMPTY
        }
    );
    assert_eq!(
        waits("fn f() { thread::scope(|_| {}); JoinHandle::join(h); }"),
        Waits {
            scopes: 1,
            joins: 1,
            ..Waits::EMPTY
        }
    );
    assert_eq!(
        waits("use std::thread::scope as plain; fn f() { plain(|_| {}); }"),
        Waits {
            scopes: 1,
            joins: 0,
            ..Waits::EMPTY
        }
    );
    assert_eq!(
        waits("fn f() { ready.recv(); Receiver::recv(&idle); more.wait(state); Condvar::wait(&more, state); }"),
        Waits { receives: 2, condition_waits: 2, ..Waits::EMPTY }
    );
    assert_eq!(
        waits(
            r#"
        #[cfg(test)] fn check() { std::thread::scope(|_| {}); h.join(); }
        fn f() { threads::scope(|_| {}); threads::wait(h); dir.join("file"); }
        // h.join()
    "#
        ),
        Waits::default()
    );
}

#[test]
fn card_owners_and_helpers_use_tracked_waits() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut found = Vec::new();
    for rel in ROOTS {
        scan(root, &root.join(rel), &mut found);
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

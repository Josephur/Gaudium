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
    "video/src/native/track.rs",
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
}

// Count, rather than skip, each exception so another wait in the same file fails the check.
const ALLOWED: &[(&str, Waits, &str)] = &[
    (
        "src/engine/direct_load/packing.rs",
        Waits {
            scopes: 2,
            joins: 2,
        },
        "two unwinding-only scopes, one raw producer join, and one tracked TaskGroup join",
    ),
    (
        "src/engine/direct_sampling.rs",
        Waits {
            scopes: 1,
            joins: 1,
        },
        "unwinding-only sampling, native already waits with ParkTracker",
    ),
    (
        "src/engine/nemochonk/experts/weights/upload_v2/stream.rs",
        Waits {
            scopes: 0,
            joins: 1,
        },
        "TaskGroup wait already selects a native ParkTracker",
    ),
    (
        "src/engine/multi_card/worker/launch.rs",
        Waits {
            scopes: 0,
            joins: 1,
        },
        "in-process host fixture, live workers are subprocesses",
    ),
    (
        "src/engine/muse_glimmer/direct/engine.rs",
        Waits {
            scopes: 0,
            joins: 2,
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "src/engine/qwen3/direct/engine.rs",
        Waits {
            scopes: 0,
            joins: 2,
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "src/engine/qwen4/direct/decode.rs",
        Waits {
            scopes: 0,
            joins: 2,
        },
        "the external proxy waits for the actual card owner to close",
    ),
    (
        "card/src/nic/cores.rs",
        Waits {
            scopes: 1,
            joins: 0,
        },
        "test-support player over an ordinary host buffer",
    ),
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
    Waits {
        scopes,
        joins: joins + associated_joins,
    }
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
    let (allowed, why) = ALLOWED
        .iter()
        .find(|(file, _, _)| *file == rel)
        .map(|(_, count, why)| (count, *why))
        .unwrap_or((
            &Waits {
                scopes: 0,
                joins: 0,
            },
            "use gaudium_both::threads",
        ));
    let seen = waits(&fs::read_to_string(dir).unwrap());
    if &seen != allowed {
        found.push(format!("{rel}: saw {seen:?}, expected {allowed:?} ({why})"));
    }
}

#[test]
fn finds_thread_waits_outside_the_shared_api() {
    assert_eq!(
        waits("fn f() { std::thread::scope(|_| {}); h.join(); }"),
        Waits {
            scopes: 1,
            joins: 1
        }
    );
    assert_eq!(
        waits("fn f() { thread::scope(|_| {}); JoinHandle::join(h); }"),
        Waits {
            scopes: 1,
            joins: 1
        }
    );
    assert_eq!(
        waits("use std::thread::scope as plain; fn f() { plain(|_| {}); }"),
        Waits {
            scopes: 1,
            joins: 0
        }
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

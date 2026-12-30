//! The engine families in the source tree, for the tests that must cover every one.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The module a live engine (`impl GenEngine for <Type>`) is defined in, for every non-mock
/// engine under `src/engine/`.
pub fn live_engines(engine_dir: &Path) -> BTreeSet<String> {
    let mut rs_files = Vec::new();
    collect_rs_files(engine_dir, &mut rs_files);
    rs_files.sort();
    let mut out = BTreeSet::new();
    for path in &rs_files {
        let rel = path.strip_prefix(engine_dir).unwrap().to_string_lossy();
        if rel == "mock.rs" || rel.ends_with("_tests.rs") {
            continue;
        }
        let text = fs::read_to_string(path).expect("read engine source");
        for line in text.lines() {
            if let Some(rest) = line.trim().strip_prefix("impl GenEngine for ") {
                let ty = rest
                    .split(|c: char| c.is_whitespace() || c == '{')
                    .next()
                    .unwrap();
                let module = match ty.split_once("::") {
                    Some((m, _)) => m.to_string(),
                    // Unqualified implementations can be nested, e.g. qwen4/direct/decode.rs.
                    None => rel
                        .strip_suffix("/mod.rs")
                        .or_else(|| rel.strip_suffix(".rs"))
                        .unwrap()
                        .to_owned(),
                };
                out.insert(module);
            }
        }
    }
    out
}

/// Whether `module` is a pure delegating wrapper over `Box<dyn GenEngine>` (multi-card card router
/// or edited-weight view lifetime guard). It has no step, memory or taps of its own: the engines
/// behind it come from the ordinary loader, and each has its own entry here.
pub fn over_cards(engine_dir: &Path, module: &str) -> bool {
    if module == "direct_open" {
        let src = fs::read_to_string(engine_dir.join("direct_open.rs")).expect("read direct_open.rs");
        let prod = src.split("#[cfg(test)]").next().unwrap();
        assert!(
            prod.contains("struct EditedEngine")
                && prod.contains("engine: Box<dyn GenEngine>")
                && prod.contains("_view: WeightPatchView")
                && prod.contains("self.engine\n            .generate_cancellable(")
                && prod.contains("self.engine.serve_lanes(feed)")
                && prod.contains("attach_view(engine, view)")
        );
        for own in ["LaneOut::Token(", "LiveReporter", "direct_owner", "DagSession"] {
            assert!(!prod.contains(own), "{module} has `{own}` of its own");
        }
        return true;
    }
    if module != "multi_card/users" {
        return false;
    }
    let read = |file: &str| fs::read_to_string(engine_dir.join("multi_card").join(file)).expect("read multi_card source");
    let (users, seat) = (read("users.rs"), read("seat.rs"));
    let users = users.split("#[cfg(test)]").next().unwrap();
    assert!(users.contains("cards: Vec<Box<dyn GenEngine>>") && users.contains("engine.serve_lanes(&mut CardFeed {"));
    for own in ["LaneOut::Token(", "LiveReporter", "direct_owner"] {
        assert!(!users.contains(own), "{module} has `{own}` of its own");
    }
    let seat = seat.split("#[cfg(test)]\nmod tests").next().unwrap();
    assert!(
        seat.contains("scope.spawn(move ||")
            && seat.contains("load(&own)")
            && seat.contains("UsersOverCards::new(engines)")
    );
    true
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read dir") {
        let p = entry.expect("dir entry").path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

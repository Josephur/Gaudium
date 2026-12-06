//! Every lane engine reports each request's decode launches (`LaneOut::Step`, #315).
//!
//! The server builds a lane reply's whole-launch stream chunks, `timings.launches` and `aseq` from
//! these events (`server/lane_launches.rs`; the contract over every serving mode is
//! `server/launch_feed_tests.rs`). The lane engines run only on the card, so this test reads their
//! sources and fails `cargo test` when an engine file under `src/engine/`:
//! 1. hands a lane request tokens (`LaneOut::Token`) without reporting its launches (`LaneSteps`,
//!    or `generate_in_lane` for the single-request path);
//! 2. starts a lane request saying its launches will not be reported (`steps: false`);
//! 3. runs a lane request on the single-request path (`generate_cancellable`) without
//!    `generate_in_lane`, which forwards the engine's launch feed;
//! 4. ends a lane request with its report (`done_event(Ok(..))`) without reporting its last
//!    launches first (`report_steps()` just before).

use std::fs;
use std::path::{Path, PathBuf};

fn engine_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            engine_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// The file's code before its test module (the lane engines keep their tests at the end).
fn non_test(src: &str) -> &str {
    src.find("#[cfg(test)]\nmod tests").map_or(src, |i| &src[..i])
}

#[test]
fn every_lane_engine_reports_its_requests_launches() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let mut files = Vec::new();
    engine_files(&root, &mut files);
    files.sort();
    let mut checked = 0;
    let mut problems = Vec::new();
    for f in &files {
        let name = f.strip_prefix(&root).unwrap().display().to_string();
        // (test-only files)
        if name.ends_with("_tests.rs") || name == "mock.rs" {
            continue;
        }
        let src = fs::read_to_string(f).unwrap();
        let code = non_test(&src);
        let tokens = code.contains("LaneOut::Token(");
        let started = code.contains("LaneOut::Started {");
        if !tokens && !started {
            continue;
        }
        checked += 1;
        if tokens && !code.contains("LaneSteps") && !code.contains("generate_in_lane") {
            problems.push(format!(
                "{name}: hands lane requests tokens but never reports their launches (LaneSteps)"
            ));
        }
        if code.contains("steps: false") {
            problems.push(format!("{name}: starts a lane request with `steps: false`"));
        }
        if started && code.contains(".generate_cancellable(") && !code.contains("generate_in_lane(")
        {
            problems.push(format!(
                "{name}: runs a lane request with generate_cancellable outside generate_in_lane"
            ));
        }
        let lines: Vec<&str> = code.lines().collect();
        for (i, l) in lines.iter().enumerate() {
            if l.contains("done_event(Ok(") {
                let before = &lines[i.saturating_sub(3)..i];
                if !before.iter().any(|b| b.contains("report_steps()")) {
                    problems.push(format!(
                        "{name}:{}: ends a lane request without reporting its last launches",
                        i + 1
                    ));
                }
            }
        }
    }
    // mod.rs (serial lanes), qwen3, qwen4, gemma4, inkling2
    assert!(checked >= 5, "only {checked} lane engine files found under {}", root.display());
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

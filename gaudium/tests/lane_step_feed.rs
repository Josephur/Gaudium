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
    ["#[cfg(test)]\nmod tests", "#[cfg(test)]\npub(super) mod tests"].iter().filter_map(|m| src.find(m)).min().map_or(src, |i| &src[..i])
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
        if name.ends_with("_tests.rs") || name.ends_with("/tests.rs") || name == "mock.rs" {
            continue;
        }
        let src = fs::read_to_string(f).unwrap();
        let code = non_test(&src);
        // (a file that only matches on a token takes it from an engine and hands none out)
        let tokens = code.lines().any(|l| l.split("LaneOut::Token(").skip(1).any(|t| !t.contains("=>")));
        let started = code.contains("LaneOut::Started {");
        if !tokens && !started {
            continue;
        }
        // (no engine: it watches the events of the engines behind it and passes each on, launches
        // too, which its own test `every_event_passes_through_in_order` holds it to)
        if name == "multi_card/telemetry.rs" {
            if !code.contains("LaneOut::Step {") || !src.contains("fn every_event_passes_through_in_order()") {
                problems.push(format!("{name}: watches lane requests without passing on their launches"));
            }
            continue;
        }
        checked += 1;
        if tokens && !code.contains("LaneSteps") && !code.contains("generate_in_lane") && !code.contains(")(LaneOut::Step {") {
            problems.push(format!(
                "{name}: hands lane requests tokens but never reports their launches (LaneSteps)"
            ));
        }
        if code.contains("steps: false") {
            problems.push(format!("{name}: starts a lane request with `steps: false`"));
        }
        if started
            && code.contains(".generate_cancellable(")
            && !code.contains("generate_in_lane(")
            && !code.contains("serve_lanes_serially(self, feed)")
            // (hands lane requests on to the engines of several cards)
            && !code.contains("engine.serve_lanes(&mut CardFeed {")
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

/// Every engine file that populates non-zero `reused_tokens` must also report cached prompt rows
/// mid-stream: `set_cached(` for single-stream engines and `LaneOut::PromptCached(` for lane
/// engines (and `generate_in_lane` in `engine/mod.rs` forwards `prompt_cached` for serial lanes).
#[test]
fn every_engine_with_prefix_reuse_reports_prompt_cached() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let mut files = Vec::new();
    engine_files(&root, &mut files);
    files.sort();
    let mut checked_single = 0;
    let mut checked_lanes = 0;
    let mut problems = Vec::new();
    for f in &files {
        let name = f.strip_prefix(&root).unwrap().display().to_string();
        if name.ends_with("_tests.rs") || name.ends_with("/tests.rs") || name == "mock.rs" {
            continue;
        }
        let src = fs::read_to_string(f).unwrap();
        let code = non_test(&src);
        if name == "mod.rs" {
            if !code.contains("LaneOut::PromptCached(") {
                problems.push(
                    "mod.rs: generate_in_lane does not forward prompt_cached via LaneOut::PromptCached"
                        .to_string(),
                );
            }
            continue;
        }
        let assigns_nonzero_reused = code.lines().any(|l| {
            let t = l.trim();
            !t.starts_with("//")
                && (t.contains("reused_tokens = ") || t.contains("reused_tokens:"))
                && !t.contains("reused_tokens: 0")
                && !t.contains("reused_tokens = 0")
                && !t.contains("pub reused_tokens:")
                // (the worker link carries what the engine behind it reported)
                && !t.contains("self.recv_")
        });
        if !assigns_nonzero_reused {
            continue;
        }
        if code.contains("LaneOut::Started {") {
            checked_lanes += 1;
            if !code.contains("LaneOut::PromptCached(") {
                problems.push(format!(
                    "{name}: reports reused_tokens in lanes without emitting LaneOut::PromptCached"
                ));
            }
        } else {
            checked_single += 1;
            // An engine split over a folder reports from any file of that folder.
            let folder = f.parent().filter(|d| *d != root);
            let reports = |g: &PathBuf| non_test(&fs::read_to_string(g).unwrap()).contains("set_cached(");
            if !code.contains("set_cached(")
                && !files.iter().any(|g| folder.is_some() && g.parent() == folder && reports(g))
            {
                problems.push(format!(
                    "{name}: reports reused_tokens without calling live.set_cached"
                ));
            }
        }
    }
    // Direct single-stream engines (gemma4, muse_glimmer, qwen3, qwen4) and NemoChonk lanes;
    // Direct multi-lane batch workers report cached rows via LaneOut::PromptRead in
    // direct_batch_worker/client.rs.
    assert!(checked_single >= 2, "only {checked_single} single-stream prefix-reuse engines found");
    assert!(checked_lanes >= 1, "only {checked_lanes} lane prefix-reuse engines found");
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

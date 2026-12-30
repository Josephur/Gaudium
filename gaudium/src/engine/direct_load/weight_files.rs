//! The weight files of a load. They are opened, and every header in them checked, before the card is asked for: a
//! damaged file then leaves the card to the other models, and nothing parses while a thread drives the card. The load
//! copies from these very mappings, not from files opened again by name.
use crate::safetensors::SafetensorsStore;
use std::path::Path;

pub(crate) struct WeightFiles {
    pub(crate) model: SafetensorsStore,
    /// The drafters' own files, in the order they were named.
    pub(crate) drafters: Vec<SafetensorsStore>,
}

impl WeightFiles {
    pub(crate) fn open<'a>(model: &Path, drafters: impl IntoIterator<Item = &'a Path>) -> Result<Self, String> {
        let open = |what: &str, dir: &Path| SafetensorsStore::open(dir).map_err(|e| format!("open the {what}: {e}"));
        Ok(Self { model: open("checkpoint", model)?, drafters: drafters.into_iter().map(|dir| open("drafter", dir)).collect::<Result<_, _>>()? })
    }

    /// Asked with the card open, before the first copy: the wait for the card may have been long.
    // TODO(rusty-bends-overhaul): no tensor is copied from a file that is not the one whose header was checked.
    pub(crate) fn unchanged(&self) -> Result<(), String> {
        std::iter::once(&self.model).chain(&self.drafters).try_for_each(SafetensorsStore::unchanged).map_err(|e| e.to_string())
    }
}

/// A load of a family run on the host up to the grant of the card.
#[cfg(test)]
pub(crate) mod up_to_the_grant {
    use std::path::Path;
    use std::process::Command;

    const DIR: &str = "GAUDIUM_TEST_UP_TO_THE_GRANT";
    /// What a [`Lease`](crate::engine::shared::lease::Lease) says without an owner in the environment.
    const NO_GRANT: &str = "no grant for the card: GAUDI_CARD_OWNER and GAUDI_CARDLOCK_DIR are not set";

    /// `header` and `payload` bytes behind it, as a safetensors file.
    pub(crate) fn file(header: &str, payload: usize) -> Vec<u8> {
        [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &vec![0; payload]].concat()
    }

    /// Every kind of damaged header ends `load` ahead of the grant, with what is wrong in it; behind a sound one it
    /// is the grant that is missing. `test` is the caller's own path. The loads run in a process of their own whose
    /// environment is empty: it names no card and no grant, so it never gets one.
    pub(crate) fn damaged_headers_end_it(test: &str, config: &str, load: impl Fn(&Path) -> String) {
        let sound = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let cases = [
            ("not JSON", file("{\"a\":", 4), "safetensors json"),
            ("no object", file("[1]", 4), "not a JSON object"),
            ("no type", file(r#"{"a":{"shape":[2],"data_offsets":[0,4]}}"#, 4), "missing dtype for a"),
            ("past the end", file(sound, 3), "out of range"),
            ("a header longer than the file", [&u64::MAX.to_le_bytes()[..], b"{}"].concat(), "bad header length"),
            ("cut", vec![1, 2, 3], "file too small"),
            ("sound", file(sound, 4), NO_GRANT),
        ];
        if let Ok(dir) = std::env::var(DIR) {
            for (what, bytes, _) in cases {
                std::fs::write(Path::new(&dir).join("model.safetensors"), bytes).unwrap();
                println!("\n[{what}] {}", load(Path::new(&dir)).replace('\n', " "));
            }
            return;
        }
        let dir = std::env::temp_dir().join(format!("gaudium-grant-{}-{}", std::process::id(), test.replace("::", "-")));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let name = test.strip_prefix("gaudium::").unwrap();
        let out = Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env_clear().env(DIR, &dir).output().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
        for (what, _, want) in cases {
            let said = text.lines().find_map(|l| l.strip_prefix(&format!("[{what}] "))).unwrap_or_else(|| panic!("no answer to {what}: {text}"));
            assert!(said.contains(want) && said.contains(NO_GRANT) == (what == "sound"), "{what}: {said}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{up_to_the_grant::file, WeightFiles};
    use std::collections::BTreeSet;
    use std::path::Path;

    #[test]
    fn a_damaged_or_changed_file_is_named_with_its_part_in_the_load() {
        let dir = std::env::temp_dir().join(format!("gaudium-weight-files-{}", std::process::id()));
        let of = |name: &str| dir.join(name);
        let good = file(r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#, 4);
        for name in ["model", "one", "two"] {
            std::fs::create_dir_all(of(name)).unwrap();
            std::fs::write(of(name).join("model.safetensors"), &good).unwrap();
        }
        let drafters = [of("one"), of("two")];
        let open = || WeightFiles::open(&of("model"), drafters.iter().map(|d| d.as_path()));
        for (name, part) in [("model", "checkpoint"), ("two", "drafter")] {
            let files = open().unwrap();
            assert_eq!(files.drafters.len(), 2);
            files.unchanged().unwrap();
            let mapped = || std::fs::read_to_string("/proc/self/maps").unwrap().matches(dir.to_str().unwrap()).count();
            assert_eq!(mapped(), 3);
            drop(files);
            assert_eq!(mapped(), 0, "closed files stay mapped");
            let files = open().unwrap();
            std::fs::write(of(name).join("model.safetensors"), file("{", 4)).unwrap();
            assert!(files.unchanged().unwrap_err().contains(&format!("{name}/model.safetensors changed")));
            let e = open().err().unwrap();
            assert!(e.starts_with(&format!("open the {part}: safetensors json")), "{e}");
            std::fs::write(of(name).join("model.safetensors"), &good).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every place in the loads of these families that opens a file of the checkpoint or parses one: all of them run
    /// ahead of the grant. A new one belongs there too, or in [`WeightFiles`]; then it is added here.
    // TODO(rusty-bends-overhaul): no function that a load calls behind its grant is on this list.
    #[test]
    fn the_places_that_read_a_checkpoint_are_known() {
        const READS: [&str; 17] = [
            "SafetensorsStore::open", "WeightFiles::open", "Checkpoints::open", "open_weights(", "DSpine::open", "DSpine::admit_headers", "DFlash2::open", "Gguf::open",
            "parse_json", "model_spec(", "from_model_dir(", "ModelText::open", "read_draft_logit_scale(", "first_added_token(",
            "Checkpoint::open(", "HostPle::open(", "setup.files(",
        ];
        const GRANT: [&str; 3] = ["direct_owner::acquire(", "Owner::open(", "Lease::acquire"];
        const KNOWN: [(&str, &str); 59] = [
            ("gemma4/direct/calibrate.rs", "calibrate"), ("gemma4/direct/check.rs", "check"), ("gemma4/direct/engine.rs", "admit"),
            ("gemma4/direct/engine.rs", "files"),
            ("inkling2/direct/cli.rs", "run"), ("inkling2/direct/draft.rs", "file"), ("inkling2/direct/runtime.rs", "describe_tiled"),
            // (a check by hand, and what it opens; it is not part of a load)
            ("muse_glimmer/direct/verify.rs", "run_step3_unit_checks"), ("muse_glimmer/direct/verify.rs", "run_step4_full_model_check"),
            ("muse_glimmer/direct/verify.rs", "verify_stage3_and_4"),
            ("muse_glimmer/direct/batch.rs", "load_with_parent"), ("muse_glimmer/direct/batch.rs", "open_mode"),
            ("muse_glimmer/direct/batch.rs", "open_with_parent"), ("muse_glimmer/direct/batch.rs", "run_cli"),
            ("muse_glimmer/direct/engine.rs", "descriptor"), ("muse_glimmer/direct/engine.rs", "owner_loop"), ("muse_glimmer/direct/engine.rs", "weight_mode"),
            ("muse_glimmer/direct/runtime.rs", "check_matrices"), ("muse_glimmer/direct/spec.rs", "check_draft_checkpoint"),
            ("muse_glimmer/direct/spec.rs", "parse_draft_logit_scale_json"),
            ("qwen3/direct/batch.rs", "run_cli"), ("qwen3/direct/batch_worker.rs", "options"), ("qwen3/direct/batch_worker.rs", "start_with_grant"),
            ("qwen3/direct/engine.rs", "descriptor"), ("qwen3/direct/engine.rs", "load_with_transport"),
            ("qwen3/direct/engine.rs", "qualify"), ("qwen3/direct/engine.rs", "target"), ("qwen3/direct/engine.rs", "vision"),
            ("qwen3/direct/runtime.rs", "plans"), ("qwen3/direct/runtime.rs", "run"), ("qwen3/direct/runtime.rs", "short_of_commands"),
            ("qwen3/direct/stream.rs", "open"),
            ("qwen4/direct/batch_worker.rs", "admitted"), ("qwen4/direct/decode.rs", "admit"), ("qwen4/direct/decode.rs", "run"),
            ("qwen4/direct/decode.rs", "vision_site"), ("qwen4/direct/decode/speculative.rs", "run"), ("qwen4/direct/draft/store.rs", "open"),
            ("qwen4/direct/group.rs", "tables"), ("qwen4/direct/multi/batch.rs", "add_terminator"), ("qwen4/direct/multi/batch.rs", "open_ple"),
            ("qwen4/direct/multi/live.rs", "files"), ("qwen4/direct/multi/live/lanes.rs", "formats"), ("qwen4/direct/multi/live/lanes.rs", "image_input"), ("qwen4/direct/multi/live/lanes.rs", "model_spec"),
            ("qwen4/direct/multi/live/lanes.rs", "report"), ("qwen4/direct/multi/live/lanes.rs", "serve"), ("qwen4/direct/multi/live/lanes.rs", "told"),
            ("qwen4/direct/multi/live/speculate.rs", "admit_drafter"), ("direct_worker.rs", "start"), ("direct_worker/dspine.rs", "qwen4"),
            ("direct_worker/dspine.rs", "start_dspine"), ("direct_worker/owner.rs", "run"),
            // (a request of a file, a replay and a check by hand, and plans no load uses)
            ("qwen4/direct/multi/batch/spec/cli.rs", "parse_spec_jsonl_line"), ("qwen4/direct/hot.rs", "replay"), ("qwen4/direct/v5/head.rs", "verify"),
            // the encoder on the host, loaded by `Early`
            ("muse_glimmer/vision.rs", "load_on"),
            // the loads of the Rapid family runner (feature `rapid-family`), which open their files before they take a card
            ("muse_glimmer/direct/rapid.rs", "run"), ("qwen4/direct/decode/step/rapid.rs", "load"),
        ];
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
        // (the worker of the two Qwen families is above them)
        let mut files = vec!["muse_glimmer/vision.rs".to_string(), "direct_worker.rs".to_string()];
        let mut dirs = ["gemma4", "inkling2", "muse_glimmer", "qwen3", "qwen4"].map(|family| format!("{family}/direct")).to_vec();
        dirs.push("direct_worker".to_string());
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(engine.join(&dir)).unwrap() {
                let e = e.unwrap();
                let name = e.file_name().into_string().unwrap();
                if e.file_type().unwrap().is_dir() {
                    dirs.extend((name != "tests").then(|| format!("{dir}/{name}")));
                } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
                    files.push(format!("{dir}/{name}"));
                }
            }
        }
        let (mut found, mut grants) = (BTreeSet::new(), 0);
        for name in &files {
            let text = std::fs::read_to_string(engine.join(name)).unwrap();
            let (mut function, mut granted, mut test) = ("", false, false);
            let lines: Vec<_> = text.lines().map(str::trim_start).collect();
            for (i, &code) in lines.iter().enumerate() {
                if code == "#[cfg(test)]" && lines.get(i + 1).is_some_and(|l| l.ends_with('{') && l.contains("mod ")) {
                    break;
                }
                let word = |w: &str| w.starts_with("pub") || w.ends_with("super)") || w.starts_with("crate::") || ["const", "unsafe"].contains(&w);
                if let Some((_, rest)) = code.split_once("fn ").filter(|(before, _)| before.split_whitespace().all(word)) {
                    function = rest.split(['(', '<']).next().unwrap();
                    granted = false;
                    test = lines[..i].iter().rev().take_while(|l| l.starts_with('#')).any(|l| *l == "#[test]");
                }
                if test || code.starts_with("//") || code.starts_with("use ") {
                    continue;
                }
                if READS.iter().any(|r| code.contains(r) && !code.contains(&format!("fn {r}"))) {
                    assert!(!granted, "{name}: {function} reads a checkpoint behind the grant: {code}");
                    found.insert((name.clone(), function.to_string()));
                }
                if GRANT.iter().any(|g| code.contains(g)) {
                    (granted, grants) = (true, grants + 1);
                }
            }
        }
        assert_eq!(found, KNOWN.map(|(file, function)| (file.to_string(), function.to_string())).into());
        // the load of each family, Gemma 4's calibration and its check, and Glimmer's lanes
        assert!(grants >= 6, "found only {grants} grants");
    }

    /// The loads that serve in the function that opened their files close them when all are on the card. The others
    /// return, or give their files away, before they serve.
    #[test]
    fn a_server_does_not_keep_its_weight_files() {
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
        for (name, function, last, serves) in [
            ("muse_glimmer/direct/engine.rs", "\nfn owner_loop(", "upload_draft_weights(", "next_request("),
            ("qwen4/direct/decode.rs", "\nfn run(", "weights::upload(", "in requests.into_iter()"),
            ("qwen4/direct/decode/speculative.rs", "\npub(super) fn run(", "setup.load(", "next_request("),
            // (the lanes' own steps come behind the model, and the drafter's weights with them)
            ("qwen4/direct/multi/live/lanes.rs", "\npub(crate) fn serve(", "Lanes::prepare(", "serve(&mut server)"),
        ] {
            let text = std::fs::read_to_string(engine.join(name)).unwrap();
            let owner = &text[text.find(function).unwrap_or_else(|| panic!("no {function} in {name}"))..];
            let at = |what: &str| owner.find(what).unwrap_or_else(|| panic!("{name}: no {what}"));
            assert!(at(last) < at("drop(files);") && at("drop(files);") < at(serves), "{name}");
        }
    }

    /// Host tests cannot run what follows a grant, so this holds the order of it: each opener of a card closes the
    /// trial parts first, and each load looks at its files again before the first one goes to the card.
    // TODO(rusty-bends-overhaul): no card is opened ahead of `before_a_card`, and no weight file is packed ahead of `unchanged`.
    #[test]
    fn each_opener_and_each_load_has_its_check_in_front() {
        const CLOSE: &str = "before_a_card()";
        const SAME: &str = "files.unchanged()?;";
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for (name, check, then) in [
            ("src/engine/shared/lease.rs", CLOSE, "GRANTED.store(true"),
            ("card/src/synapse/device.rs", CLOSE, "(api.syn_initialize)()"),
            ("video/src/native/thunk.rs", CLOSE, "open(DEVICE_GAUDI2"),
            ("src/engine/muse_glimmer/direct/verify.rs", CLOSE, "DagSession::open"),
            ("src/engine/gemma4/direct/runtime.rs", SAME, "Card { session: &mut session, buffers"),
            ("src/engine/inkling2/direct/runtime.rs", SAME, "Card { session: &mut *session, buffers"),
            ("src/engine/muse_glimmer/direct/runtime.rs", SAME, "session.install_h6("),
            ("src/engine/muse_glimmer/direct/batch.rs", SAME, "session.install_h6("),
            ("src/engine/qwen3/direct/runtime.rs", SAME, "QwenVision::load("),
            ("src/engine/qwen4/direct/decode.rs", SAME, "weights::upload("),
            ("src/engine/qwen4/direct/decode/speculative.rs", SAME, "setup.load("),
            ("src/engine/qwen4/direct/multi/live/lanes.rs", SAME, "setup.load("),
            ("src/engine/qwen3/direct/stream.rs", "self.files.unchanged()?;", "DSpine::of("),
        ] {
            let text = std::fs::read_to_string(root.join(name)).unwrap();
            let lines: Vec<_> = text.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
            let at: Vec<_> = (0..lines.len()).filter(|&i| lines[i].contains(check)).collect();
            assert_eq!(at.len(), 1, "{name}: {check}");
            assert!(lines[at[0]..].iter().take(12).any(|l| l.contains(then)), "{name}: {then} does not follow {check}");
            let first = lines.iter().position(|l| l.contains(then)).unwrap();
            assert!(first > at[0], "{name}: {then} ahead of {check}");
        }
        // the workers of several cards open theirs without a `Lease`: they close the trial parts before anything else
        for (name, worker) in [
            ("nemochonk/cards/direct_stage/ref_check.rs", "serve_ref_worker"),
            ("nemochonk/cards/direct_stage/live_worker.rs", "serve_live_card_worker"),
            ("nemochonk/cards/stage_loader/live.rs", "serve_load_worker"),
            ("multi_card/live_bench.rs", "serve_transport_worker"),
        ] {
            let text = std::fs::read_to_string(root.join("src/engine").join(name)).unwrap();
            let body = text.split_once(&format!("pub fn {worker}(")).unwrap().1.split_once("{\n").unwrap().1;
            let first = body.lines().map(str::trim).find(|l| !l.starts_with("//")).unwrap();
            assert_eq!(first, "gaudium_base::before_a_card()?;", "{worker}");
        }
    }

    /// Every place that opens a card, found in the source: Rattle is closed ahead of it in the same function, by the
    /// grant or by hand, or the function takes the `Lease` of a grant. The few whose caller holds the grant are named.
    // TODO(rusty-bends-overhaul): no function outside this rule opens a card.
    #[test]
    fn every_opener_of_a_card_is_behind_the_close() {
        const OPENS: [&str; 5] = ["DagSession::open", "custom::open_", ".hlthunk_open)(", ".syn_device_acquire_by_type)(", "open(DEVICE_GAUDI2"];
        const CLOSED: [&str; 6] = ["before_a_card()?", "before_a_card().map_err(", "Lease::acquire", "direct_owner::acquire(", "Owner::open(", "lease: &Lease"];
        // each with the calls that lead to it, all behind a grant or a close
        const CALLER: [(&str, &str); 2] = [
            // `decode::run`, behind `Lease::acquire_for`
            ("src/engine/qwen4/direct/decode.rs", "open"),
            // `engine::owner_loop` behind its grant, and `verify` behind the close of its first step
            ("src/engine/muse_glimmer/direct/runtime.rs", "open_and_load_inner"),
        ];
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let (mut dirs, mut found, mut by_caller) = (["src", "card/src", "base/src", "files/src", "both/src", "decisions/src", "text/src", "pictures/src", "video/src"].map(|d| root.join(d)).to_vec(), 0, BTreeSet::new());
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(&dir).unwrap() {
                let path = e.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                // (this file holds the names as text)
                if path.extension().is_none_or(|e| e != "rs") || path.ends_with("direct_load/weight_files.rs") {
                    continue;
                }
                let name = path.strip_prefix(root).unwrap().to_str().unwrap().to_string();
                let text = std::fs::read_to_string(&path).unwrap();
                let (mut function, mut closed) = ("", false);
                for code in text.lines().map(str::trim_start).filter(|l| !l.starts_with("//")) {
                    let word = |w: &str| w.starts_with("pub") || w.ends_with("super)") || w.starts_with("crate::") || ["const", "unsafe"].contains(&w);
                    if let Some((_, rest)) = code.split_once("fn ").filter(|(before, _)| before.split_whitespace().all(word)) {
                        (function, closed) = (rest.split(['(', '<']).next().unwrap(), false);
                    }
                    closed |= CLOSED.iter().any(|c| code.contains(c));
                    if OPENS.iter().any(|o| code.contains(o) && !code.contains(&format!("\"{o}"))) {
                        found += 1;
                        if !closed {
                            let place = CALLER.iter().find(|(f, n)| *f == name && *n == function);
                            by_caller.insert(place.unwrap_or_else(|| panic!("{name}: {function} opens a card and Rattle may run: {code}")));
                        }
                    }
                }
            }
        }
        assert!(found >= 30, "found only {found} openers");
        assert_eq!(by_caller.len(), CALLER.len(), "a named place is no opener any more: {by_caller:?}");
    }
}

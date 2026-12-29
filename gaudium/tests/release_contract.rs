//! No Direct owner drops how a release or a close ended, and none stops behind the first that failed.
use std::{fs, path::Path};

#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
#[path = "support/production_code.rs"]
mod production_code;
use ownership_tokens::Tok;
use production_code::{group_end, production};

/// The owners of the shared Direct programs, and the shared parts that hold programs for them.
const OWNERS: [&str; 11] = [
    "direct_prefix.rs", "direct_row_list.rs", "direct_vit", "direct_lanes", "insight/direct/observer/gather.rs", "gemma4/direct",
    "inkling2/direct", "muse_glimmer/direct", "muse_glimmer/vision.rs", "qwen3/direct", "qwen4/direct",
];

fn sources(at: &Path, out: &mut Vec<(String, String)>) {
    if at.is_dir() {
        let mut inside: Vec<_> = fs::read_dir(at).unwrap().map(|e| e.unwrap().path()).collect();
        inside.sort();
        inside.iter().for_each(|p| sources(p, out));
    } else if at.extension().is_some_and(|e| e == "rs") && !at.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("tests")) {
        out.push((at.display().to_string(), fs::read_to_string(at).unwrap()));
    }
}

/// Whether `toks` call `.release(` or `.close(`.
fn ends_something(toks: &[Tok]) -> bool {
    toks.windows(3).any(|w| matches!(w, [Tok::Punct('.'), Tok::Word(name), Tok::Punct('(')] if name == "release" || name == "close"))
}

/// The places of `src` that let go of an error of a release or a close: `let _ =`, and a `try_for_each`,
/// which leaves the rest of its programs behind.
fn dropped(src: &str) -> Vec<String> {
    let toks = production(src);
    let word = |i: usize, w: &str| matches!(toks.get(i), Some(Tok::Word(t)) if t == w);
    let mut found = Vec::new();
    for i in 0..toks.len() {
        if word(i, "let") && word(i + 1, "_") && toks.get(i + 2) == Some(&Tok::Punct('=')) {
            let mut end = i + 3;
            while end < toks.len() && !matches!(toks[end], Tok::Punct(';' | ')' | ']' | '}')) {
                end = if matches!(toks[end], Tok::Punct('(' | '[' | '{')) { group_end(&toks, end) } else { end + 1 };
            }
            if ends_something(&toks[i..end]) {
                found.push(format!("{:?}", &toks[i..end]));
            }
        }
        if word(i, "try_for_each") {
            let end = group_end(&toks, i + 1);
            if ends_something(&toks[i..end]) {
                found.push(format!("{:?}", &toks[i..end]));
            }
        }
    }
    found
}

#[test]
fn a_dropped_release_is_found() {
    for bad in [
        "fn close(self) { for d in all { let _ = session.release(d); } }",
        "fn close(self) { let _ = resident.close(); }",
        "fn close(self) { all.try_for_each(|p| session.release(p))?; }",
        "#[cfg(test)] fn of() -> Result<(), String> { Ok(()) } fn close(self) { let _ = session.release(d); }",
    ] {
        assert_eq!(dropped(bad).len(), 1, "{bad}");
    }
    for good in [
        "fn close(self) -> Result<()> { all(programs.map(|p| session.release(p))) }",
        "fn close(self) { let _ = reply.send(1); let ended = session.close(); }",
        "#[cfg(test)] mod tests { fn of() { let _ = session.release(d); } }",
    ] {
        assert!(dropped(good).is_empty(), "{good}");
    }
}

#[test]
fn no_direct_owner_drops_a_release_or_a_close() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let mut files = Vec::new();
    for owner in OWNERS.into_iter().chain(["nemochonk/cards"]) {
        let before = files.len();
        sources(&engine.join(owner), &mut files);
        assert!(files.len() > before, "{owner} has no source");
    }
    let found: Vec<_> = files.iter().flat_map(|(file, src)| dropped(src).into_iter().map(move |at| format!("{file}: {at}"))).collect();
    assert!(found.is_empty(), "{}", found.join("\n"));
}

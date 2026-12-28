//! No model family names a sibling family, and nothing in `engine::shared` names a family: read off the sources.
//! A family does not reach a sibling through a module that hosts several of them either ([`HOSTS`]).
//!
//! The modules of `engine` are walked from `engine/mod.rs` along their `mod` declarations (`#[path]` included, so
//! a file with a neutral name belongs to the family that declares it). Every path that starts at `crate` or at
//! `super`, in a `use` or written in place, is resolved to the module it names.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

const FAMILIES: [&str; 6] = ["qwen3", "qwen4", "gemma4", "muse_glimmer", "inkling2", "nemochonk"];

/// Modules above the families that run the engines of more than one of them. A family that names one would
/// reach its sibling through it.
const HOSTS: [&str; 1] = ["direct_worker"];

/// The sibling imports that are left, each with the reason it is still here: none. A fixed entry fails the test
/// until it is taken out, so the list only gets shorter.
const LEFT: [(&str, &str, &str); 0] = [];

/// The names of a host that a family still carries, each with the reason. They are names for callers outside
/// the engine, never a use by the family itself.
const HOST_NAMES: [(&str, &str, &str); 1] = [(
    "qwen4/direct/mod.rs",
    "engine::direct_worker",
    "the server starts and checks the worker as `qwen4::direct::worker`; the name goes when those calls name the host",
)];

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Text(String),
    Sep,
    Punct(char),
}

/// The tokens of Rust source with their lines: comments dropped, string contents kept apart from the code.
fn tokens(src: &str) -> Vec<(Tok, usize)> {
    let (b, mut out, mut i, mut line) = (src.as_bytes(), Vec::new(), 0, 1);
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let text = |from: usize, to: usize| String::from_utf8_lossy(&b[from..to]).into_owned();
    while i < b.len() {
        let (c, rest) = (b[i], &b[i..]);
        if c == b'\n' {
            line += 1;
            i += 1;
        } else if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while depth > 0 && i < b.len() {
                if b[i..].starts_with(b"/*") {
                    (depth, i) = (depth + 1, i + 2);
                } else if b[i..].starts_with(b"*/") {
                    (depth, i) = (depth - 1, i + 2);
                } else {
                    line += usize::from(b[i] == b'\n');
                    i += 1;
                }
            }
        } else if c == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            let j = j.min(b.len());
            out.push((Tok::Text(text(i + 1, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + 1;
        } else if c == b'r' && (i == 0 || !word(b[i - 1])) && rest[1..].iter().find(|&&c| c != b'#') == Some(&b'"') {
            // a raw string: r"..", r#".."#
            let hashes = rest[1..].iter().take_while(|&&c| c == b'#').count();
            let (start, close) = (i + 2 + hashes, [&b"\""[..], &b"#".repeat(hashes)].concat());
            let j = (start..b.len()).find(|&j| b[j..].starts_with(&close)).unwrap_or(b.len());
            out.push((Tok::Text(text(start, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + close.len();
        } else if c == b'\'' {
            // a character (`'x'`, `'\n'`, `'\u{..}'`) or the tick of a lifetime
            let len = if rest.get(1) == Some(&b'\\') {
                rest[2..].iter().position(|&c| c == b'\'').map(|n| n + 2)
            } else {
                // one character of 1 to 4 bytes, then the closing tick
                (2..=5).find(|&n| rest.get(n) == Some(&b'\'') && std::str::from_utf8(&rest[1..n]).is_ok_and(|s| s.chars().count() == 1))
            };
            i += 1 + len.unwrap_or(0);
        } else if word(c) {
            let end = i + rest.iter().position(|&c| !word(c)).unwrap_or(rest.len());
            out.push((Tok::Word(text(i, end)), line));
            i = end;
        } else if rest.starts_with(b"::") {
            out.push((Tok::Sep, line));
            i += 2;
        } else {
            if c.is_ascii_punctuation() {
                out.push((Tok::Punct(c as char), line));
            }
            i += 1;
        }
    }
    out
}

/// The paths a `use` tree that starts at `t[*i]` names, each as its segments. Leaves `*i` behind the tree.
fn use_tree(t: &[(Tok, usize)], i: &mut usize, prefix: &[String], out: &mut Vec<Vec<String>>) {
    let mut path = prefix.to_vec();
    loop {
        match t.get(*i).map(|x| &x.0) {
            Some(Tok::Word(w)) if w == "as" => *i += 2,
            Some(Tok::Word(w)) => {
                path.push(w.clone());
                *i += 1;
            }
            Some(Tok::Sep) => *i += 1,
            Some(Tok::Punct('*')) => *i += 1,
            Some(Tok::Punct('{')) => {
                *i += 1;
                while !matches!(t.get(*i).map(|x| &x.0), Some(Tok::Punct('}')) | None) {
                    use_tree(t, i, &path, out);
                    if matches!(t.get(*i).map(|x| &x.0), Some(Tok::Punct(','))) {
                        *i += 1;
                    }
                }
                *i += 1;
                return;
            }
            _ => break,
        }
    }
    out.push(path);
}

/// The family a module of `engine` belongs to, by the name of its top module.
fn family(module: &[String]) -> Option<&'static str> {
    let top = module.get(1)?;
    FAMILIES.into_iter().find(|f| top == f || top.strip_prefix(f).is_some_and(|rest| rest.starts_with('_')))
}

/// `path` as written in the module `at`, as the module it names from the crate's root (`None`: not one of ours).
fn resolved(path: &[String], at: &[String]) -> Option<Vec<String>> {
    match path.first().map(String::as_str) {
        Some("crate") => Some(path[1..].to_vec()),
        Some("self") => Some([at, &path[1..]].concat()),
        Some("super") => {
            let ups = path.iter().take_while(|s| *s == "super").count();
            (ups <= at.len()).then(|| [&at[..at.len() - ups], &path[ups..]].concat())
        }
        _ => None,
    }
}

struct Found {
    files: usize,
    in_family: usize,
    /// (file, module named) and the first line that names it
    bad: BTreeMap<(String, String), usize>,
}

/// Walks the modules of `engine` and collects every path that crosses the rule.
fn scan() -> Found {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
    let mut queue: VecDeque<(PathBuf, Vec<String>)> = VecDeque::from([(root.join("mod.rs"), vec!["engine".to_string()])]);
    let mut found = Found { files: 0, in_family: 0, bad: BTreeMap::new() };
    let mut seen = BTreeSet::new();
    while let Some((file, module)) = queue.pop_front() {
        let Ok(src) = std::fs::read_to_string(&file) else { continue };
        if !seen.insert(file.clone()) {
            continue;
        }
        found.files += 1;
        found.in_family += usize::from(family(&module).is_some());
        let name = file.strip_prefix(&root).unwrap().to_str().unwrap().to_string();
        // where `mod x;` of this file looks: beside a `mod.rs`, else in the directory named after the file
        let here = file.parent().unwrap().to_path_buf();
        let below = if file.ends_with("mod.rs") { here.clone() } else { here.join(file.file_stem().unwrap()) };
        let t = tokens(&src);
        let (mut at, mut inline, mut depth, mut named, mut i) = (module.clone(), Vec::<usize>::new(), 0usize, None::<String>, 0);
        while i < t.len() {
            let is = |k: usize, w: &str| matches!(t.get(k), Some((Tok::Word(x), _)) if x == w);
            let line = t[i].1;
            match &t[i].0 {
                Tok::Punct('{') => depth += 1,
                Tok::Punct('}') => {
                    depth -= 1;
                    if inline.last() == Some(&depth) {
                        inline.pop();
                        at.pop();
                    }
                }
                // #[path = "file.rs"]
                Tok::Punct('#') if is(i + 2, "path") => {
                    if let Some((Tok::Text(p), _)) = t.get(i + 4) {
                        named = Some(p.clone());
                    }
                }
                Tok::Word(w) if w == "mod" && !matches!(t.get(i.wrapping_sub(1)), Some((Tok::Sep, _))) => {
                    if let (Some((Tok::Word(child), _)), Some((next, _))) = (t.get(i + 1), t.get(i + 2)) {
                        let mut path = at.clone();
                        path.push(child.clone());
                        if *next == Tok::Punct('{') {
                            inline.push(depth);
                            at = path;
                        } else if *next == Tok::Punct(';') {
                            let nested = at[module.len()..].iter().fold(below.clone(), |d, m| d.join(m));
                            match named.take() {
                                Some(p) => queue.push_back((if inline.is_empty() { here.join(p) } else { nested.join(p) }, path)),
                                None => {
                                    queue.push_back((nested.join(format!("{child}.rs")), path.clone()));
                                    queue.push_back((nested.join(child).join("mod.rs"), path));
                                }
                            }
                        }
                        named = None;
                    }
                }
                Tok::Word(w) if w == "use" => {
                    let (mut paths, mut k) = (Vec::new(), i + 1);
                    use_tree(&t, &mut k, &[], &mut paths);
                    for p in paths {
                        judge(&p, &at, &name, line, &mut found.bad);
                    }
                    i = k;
                    continue;
                }
                Tok::Word(w) if ["crate", "super", "self"].contains(&w.as_str()) && !matches!(t.get(i.wrapping_sub(1)), Some((Tok::Sep, _))) => {
                    let mut p = vec![w.clone()];
                    while let (Some((Tok::Sep, _)), Some((Tok::Word(x), _))) = (t.get(i + 1), t.get(i + 2)) {
                        p.push(x.clone());
                        i += 2;
                    }
                    judge(&p, &at, &name, line, &mut found.bad);
                }
                _ => {}
            }
            i += 1;
        }
    }
    found
}

/// Adds `path`, written in the module `at` of `file`, when it leaves a family for a sibling or `shared` for any.
fn judge(path: &[String], at: &[String], file: &str, line: usize, bad: &mut BTreeMap<(String, String), usize>) {
    let Some(target) = resolved(path, at).filter(|p| p.first().is_some_and(|s| s == "engine")) else { return };
    let (from, to) = (family(at), family(&target));
    let shared = at.get(1).is_some_and(|m| m == "shared");
    let host = target.get(1).is_some_and(|m| HOSTS.contains(&m.as_str()));
    if to.is_some() && (shared || from.is_some_and(|f| Some(f) != to)) {
        bad.entry((file.to_string(), target[..target.len().min(4)].join("::"))).or_insert(line);
    } else if host && (shared || from.is_some()) {
        bad.entry((file.to_string(), target[..2].join("::"))).or_insert(line);
    }
}

/// The rule that lets each family become a crate of its own: a family reaches a sibling only through what both
/// share, and what they share reaches no family.
// TODO(rusty-bends-overhaul): the import graph of the families is a forest under `engine::shared`.
#[test]
fn no_sibling_model_family_imports() {
    let found = scan();
    // the walk reached the engine: every family has files, and the sources are not a handful
    assert!(found.files > 400 && found.in_family > 250, "{} files, {} in a family", found.files, found.in_family);
    let left: BTreeSet<(String, String)> = LEFT.iter().chain(&HOST_NAMES).map(|(f, p, _)| (f.to_string(), p.to_string())).collect();
    let new: Vec<_> = found.bad.iter().filter(|(k, _)| !left.contains(*k)).map(|((f, p), line)| format!("{f}:{line} names {p}")).collect();
    let fixed: Vec<_> = left.iter().filter(|k| !found.bad.contains_key(*k)).collect();
    assert!(new.is_empty(), "a model family names a sibling or a host of several, or `shared` names a family: {new:#?}");
    assert!(fixed.is_empty(), "no longer there, take them out of LEFT or HOST_NAMES: {fixed:#?}");
}

#[test]
fn the_reader_resolves_what_the_sources_write() {
    let m = |s: &str| s.split("::").map(str::to_string).collect::<Vec<_>>();
    let t = tokens("use crate::engine::{a, qwen3::{self, direct as ds}}; // crate::engine::qwen4\nlet s = \"crate::engine::gemma4\"; super::super::x::y('}', 'a)");
    let (mut paths, mut i) = (Vec::new(), 1);
    use_tree(&t, &mut i, &[], &mut paths);
    assert_eq!(paths, [m("crate::engine::a"), m("crate::engine::qwen3::self"), m("crate::engine::qwen3::direct")]);
    assert!(!t.iter().any(|(x, _)| matches!(x, Tok::Word(w) if w == "qwen4" || w == "gemma4")));
    assert_eq!(resolved(&m("super::super::qwen4::x"), &m("engine::qwen3::spec")), Some(m("engine::qwen4::x")));
    assert_eq!(resolved(&m("super::lease"), &m("engine::shared::park")), Some(m("engine::shared::lease")));
    assert_eq!((family(&m("engine::qwen4_ple::x")), family(&m("engine::qwen3")), family(&m("engine::spec"))), (Some("qwen4"), Some("qwen3"), None));
    let mut bad = BTreeMap::new();
    judge(&m("crate::engine::qwen3::KV_CHUNK"), &m("engine::qwen4::graphs"), "f", 1, &mut bad);
    judge(&m("super::gemma4::recipes"), &m("engine::inkling2"), "f", 1, &mut bad);
    judge(&m("crate::engine::qwen3::x"), &m("engine::shared::kv"), "f", 1, &mut bad);
    judge(&m("crate::core::gemma4::x"), &m("engine::inkling2_packer"), "f", 1, &mut bad);
    judge(&m("crate::engine::qwen3::x"), &m("engine::qwen3::spec::dspine"), "f", 1, &mut bad);
    judge(&m("crate::engine::qwen3::x"), &m("engine::lm_head"), "f", 1, &mut bad);
    assert_eq!(bad.len(), 3, "{bad:?}");
    judge(&m("crate::engine::direct_worker::start"), &m("engine::qwen4::direct"), "f", 1, &mut bad);
    judge(&m("crate::engine::direct_worker::start"), &m("engine::mod"), "f", 1, &mut bad);
    assert_eq!(bad.len(), 4, "{bad:?}");
}

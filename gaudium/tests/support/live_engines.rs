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

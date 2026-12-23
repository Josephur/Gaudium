//! Notices a kernel source edit that needs new Direct pins.
//!
//! A Direct engine launches a TPC object only when its text matches a digest in the Rust source.
//! Kernels build on the SDK host, so the ordinary suite never sees an object: an edit to a source
//! that a pinned object is built from passes every host check, and the engine then refuses the
//! rebuilt object at load. `kernels/tpc/direct_sources.txt` records which source each pinned
//! object was built from, and the digests of those sources and of the headers they include.
//! After an edit:
//!
//! 1. rebuild the kernels, and update the pins of the objects whose text changed;
//! 2. run the `--ignored` tests that take `GAUDIUM_KERNELS` against the rebuilt directory;
//! 3. `GAUDIUM_KERNELS=<dir> GAUDIUM_UPDATE_KERNEL_SOURCES=1 cargo test --test
//!    direct_kernel_sources`. It records nothing unless every object is built from the current
//!    source and has a pinned text.

use g2cf_proto::crypto::sha384;
use gaudium::synapse::recipe_cache::sha256_hex;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const UPDATE_VAR: &str = "GAUDIUM_UPDATE_KERNEL_SOURCES";
/// Named by a Direct test that checks it is absent, never launched.
const UNUSED: &str = "qsa_select_gaudi2.o";

/// The object names and the text digests in the Direct engines' sources.
fn literals(dir: &Path, objects: &mut BTreeSet<String>, pins: &mut BTreeSet<String>) {
    for path in fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        if path.is_dir() {
            literals(&path, objects, pins);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = fs::read_to_string(&path).unwrap();
            let direct = path.to_string_lossy().contains("direct");
            for s in text.split('"') {
                let name = |b: u8| b.is_ascii_alphanumeric() || b"_.".contains(&b);
                if direct && s.ends_with("_gaudi2.o") && s.bytes().all(name) {
                    objects.insert(s.to_string());
                } else if s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                    pins.insert(s.to_string());
                }
            }
        }
    }
}

/// A named section of a 32-bit little-endian TPC object.
fn section<'a>(object: &'a [u8], name: &str) -> &'a [u8] {
    let word = |at: usize| u32::from_le_bytes(object[at..at + 4].try_into().unwrap()) as usize;
    let half = |at: usize| u16::from_le_bytes(object[at..at + 2].try_into().unwrap()) as usize;
    let (table, entry, count, strings) = (word(32), half(46), half(48), half(50));
    let body = |i: usize| {
        let at = table + i * entry;
        &object[word(at + 16)..word(at + 16) + word(at + 20)]
    };
    let want = [name.as_bytes(), &[0]].concat();
    let found = (1..count).find(|i| body(strings)[word(table + i * entry)..].starts_with(&want));
    body(found.unwrap_or_else(|| panic!("no section {name}")))
}

/// The digests of the named sources and of every quoted include below them.
fn digests<'a>(dir: &Path, roots: impl Iterator<Item = &'a String>) -> BTreeSet<String> {
    let mut open: Vec<String> = roots.cloned().collect();
    let mut seen = BTreeSet::new();
    let mut out = BTreeSet::new();
    while let Some(file) = open.pop() {
        if !seen.insert(file.clone()) {
            continue;
        }
        let bytes = fs::read(dir.join(&file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        out.insert(format!("source {} {file}", sha256_hex(&bytes)));
        let text = String::from_utf8_lossy(&bytes);
        let quoted = text
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("#include \""));
        open.extend(quoted.filter_map(|r| Some(r.split_once('"')?.0.to_string())));
    }
    out
}

/// The source of each object in `kernels`, once its text is pinned and its source is current.
fn checked(
    kernels: &Path,
    dir: &Path,
    objects: &BTreeSet<String>,
    pins: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    let sources: BTreeMap<Vec<u8>, String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().extension().is_some_and(|x| x == "c"))
        .map(|e| {
            let name = e.file_name().into_string().unwrap();
            (fs::read(e.path()).unwrap(), name)
        })
        .collect();
    let mut stale = vec![];
    let mut out = BTreeMap::new();
    for object in objects {
        let data = fs::read(kernels.join(object)).unwrap_or_else(|e| panic!("{object}: {e}"));
        let text = sha384(section(&data, ".text"));
        let text: String = text.iter().map(|b| format!("{b:02x}")).collect();
        match sources.get(section(&data, ".source")) {
            None => stale.push(format!("{object}: not built from the current source")),
            Some(_) if !pins.contains(&text) => stale.push(format!("{object}: text {text}")),
            Some(source) => _ = out.insert(object.clone(), source.clone()),
        }
    }
    assert!(stale.is_empty(), "unpinned objects:\n{}", stale.join("\n"));
    out
}

#[test]
fn direct_pins_were_checked_against_these_kernel_sources() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../kernels/tpc");
    let (mut objects, mut pins) = (BTreeSet::new(), BTreeSet::new());
    literals(&root.join("src/engine"), &mut objects, &mut pins);
    assert!(objects.remove(UNUSED));
    let list = dir.join("direct_sources.txt");
    if std::env::var(UPDATE_VAR).is_ok_and(|v| v == "1") {
        let kernels = std::env::var_os("GAUDIUM_KERNELS").expect("GAUDIUM_KERNELS");
        let built = checked(Path::new(&kernels), &dir, &objects, &pins);
        let lines = built.iter().map(|(o, s)| format!("object {o} {s}"));
        let text: Vec<String> = lines.chain(digests(&dir, built.values())).collect();
        fs::write(&list, text.join("\n") + "\n").unwrap();
    }
    let text = fs::read_to_string(&list).unwrap();
    let mut built = BTreeMap::new();
    let mut have = BTreeSet::new();
    for line in text.lines() {
        match *line.split(' ').collect::<Vec<_>>() {
            ["object", o, s] => _ = built.insert(o.to_string(), s.to_string()),
            _ => _ = have.insert(line.to_string()),
        }
    }
    let now = digests(&dir, built.values());
    let mut changed: BTreeSet<&str> = have
        .symmetric_difference(&now)
        .filter_map(|l| l.rsplit(' ').next())
        .collect();
    changed.extend(
        objects
            .iter()
            .filter(|o| !built.contains_key(*o))
            .map(String::as_str),
    );
    assert!(
        changed.is_empty(),
        "Direct kernels changed since their pins were checked: {changed:?}. Rebuild the kernels, \
         run the `--ignored` tests that take GAUDIUM_KERNELS, then rerun this test with \
         GAUDIUM_KERNELS=<dir> {UPDATE_VAR}=1"
    );
}

//! `--check-placement <dir>`: refuse a compiled recipe that puts one of the graph compiler's
//! workspace tensors inside a kept tensor (a K/V cache, a ring: a persistent tensor whose node
//! writes only some of its rows, see [`GraphBuilder::mark_kept`]).
//!
//! The graph compiler may place its own tensors (a graph's declared intermediates, the slices
//! and partial sums it adds) in the buffer of a persistent tensor that a later node writes, on
//! the assumption that the node rewrites all of it. A kept tensor's earlier rows are context, so
//! such a placement overwrites the context. Graphs with kept tensors therefore compile with that
//! reuse off ([`GraphBuilder::persistent_reuse_off`]); this check confirms on the compiled result
//! that the compiler did as asked.
//!
//! With the flag, the process environment gets `DUMP_POST_GRAPHS=<dir>` before the runtime is
//! loaded, so the compiler writes its record of every compiled graph (`<recipe>.<pid>.<id>.post.json`,
//! each tensor with its offset) into `<dir>`. Every recipe is then compiled (the recipe cache is
//! not read; it is still written) and checked: the recipe is refused when a non-persistent tensor
//! of the record shares a byte with a kept tensor (the verified rule `gc_place_refused`). The
//! record of a recipe that passes is deleted; the record of a refused one stays for inspection.
//!
//! [`GraphBuilder::mark_kept`]: super::graph::GraphBuilder::mark_kept
//! [`GraphBuilder::persistent_reuse_off`]: super::graph::GraphBuilder::persistent_reuse_off

use crate::json::JsonValue;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

/// The command-line flag (taken from the front, before the mode).
pub const FLAG: &str = "--check-placement";
/// The graph compiler's setting the flag puts in the environment: the directory of its records.
pub const DUMP_VAR: &str = "DUMP_POST_GRAPHS";
/// Offsets and lengths at or above this are refused when the record is read (so the sums of the
/// verified rule cannot overflow).
const MAX_BYTES: u64 = 1 << 62;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Takes `FLAG <dir>` from the front of `args` (right after the program name, before the mode).
/// `Ok(None)`: not there. Every later argument is left alone.
pub fn take_flag(args: &mut Vec<String>) -> Result<Option<PathBuf>, String> {
    if args.get(1).map(String::as_str) != Some(FLAG) {
        return Ok(None);
    }
    let Some(dir) = args.get(2).filter(|v| !v.is_empty()).cloned() else {
        return Err(format!("{FLAG} needs a directory"));
    };
    args.drain(1..3);
    Ok(Some(PathBuf::from(dir)))
}

/// Switches the check on for this process: creates `dir`, puts [`DUMP_VAR`] into the environment
/// and says so in the start log.
///
/// Must run before the SynapseAI library is loaded, while the process is single-threaded.
pub fn configure(dir: PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(&dir).map_err(|e| format!("{FLAG} {}: {e}", dir.display()))?;
    let prev = std::env::var_os(DUMP_VAR);
    // SAFETY: called first thing in `main`, before any other thread exists and before the
    // runtime library is loaded.
    unsafe { gaudium_base::environment::install(&[(DUMP_VAR, dir.as_os_str())])? };
    eprintln!(
        "[gaudium] placement check on ({FLAG}): {DUMP_VAR}={}; every recipe is compiled (the recipe cache is not read) and refused when the compiler puts a workspace tensor inside a kept tensor",
        dir.display()
    );
    if let Some(p) = prev.filter(|p| p.as_os_str() != dir.as_os_str()) {
        eprintln!(
            "[gaudium] {FLAG}: {DUMP_VAR} was '{}' in the environment, replaced",
            p.to_string_lossy()
        );
    }
    let _ = DIR.set(dir);
    Ok(())
}

/// The record directory when the check is on.
pub fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

/// One data tensor of the compiler's record: where it landed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    pub name: String,
    pub persistent: bool,
    /// a view of another tensor's memory (it owns none of its own)
    pub alias: bool,
    pub offset: u64,
    pub bytes: u64,
}

/// A workspace tensor of the compiler's that shares bytes with a kept tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    pub tensor: String,
    pub kept: String,
}

fn field_u64(t: &JsonValue, key: &str, name: &str) -> Result<u64, String> {
    let v = t
        .get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("tensor {name}: no '{key}'"))?;
    if v >= MAX_BYTES {
        return Err(format!("tensor {name}: '{key}' {v} is out of range"));
    }
    Ok(v)
}

fn u64_list(t: &JsonValue, key: &str, name: &str) -> Result<Vec<u64>, String> {
    t.get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("tensor {name}: no '{key}'"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .filter(|&v| v < MAX_BYTES)
                .ok_or_else(|| format!("tensor {name}: bad '{key}' entry"))
        })
        .collect()
}

/// The bytes a tensor spans from its offset: the last byte its strides reach (`strides[i]` is
/// the step of dim `i` in bytes, as the record writes them), or the dense size without strides.
fn span_bytes(shape: &[u64], strides: &[u64], bit_size: u64) -> Option<u64> {
    let elem = bit_size.div_ceil(8).max(1);
    if shape.contains(&0) {
        return Some(0);
    }
    if strides.len() >= shape.len() {
        let mut last = 0u64;
        for (&n, &s) in shape.iter().zip(strides) {
            last = last.checked_add((n - 1).checked_mul(s)?)?;
        }
        last.checked_add(elem)
    } else {
        shape.iter().try_fold(elem, |acc, &n| acc.checked_mul(n))
    }
}

/// Reads the data tensors of a compiler record (`{"graphs": [{"tensors": [...]}]}`).
pub fn read_record(json: &JsonValue) -> Result<Vec<Placed>, String> {
    let g = json
        .get("graphs")
        .and_then(JsonValue::as_array)
        .and_then(|g| g.first())
        .ok_or("no graph in the record")?;
    let tensors = g
        .get("tensors")
        .and_then(JsonValue::as_array)
        .ok_or("no tensors in the record")?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let name = t
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("?")
            .to_string();
        if t.get("type").and_then(JsonValue::as_str) != Some("DATA_TENSOR") {
            continue;
        }
        let flag = |k: &str| t.get(k).and_then(JsonValue::as_bool).unwrap_or(false);
        let shape = u64_list(t, "max_shape", &name)?;
        // A control edge the compiler adds between nodes (a memset ordered before another, say)
        // is a data tensor of no element type and no shape: it holds no byte, and the record
        // writes "no address" for its offset. It cannot share a byte with anything.
        if shape.is_empty() && t.get("dtype_bit_size").and_then(JsonValue::as_u64) == Some(0) {
            continue;
        }
        let strides = t
            .get("strides")
            .map(|_| u64_list(t, "strides", &name))
            .transpose()?
            .unwrap_or_default();
        let bits = field_u64(t, "dtype_bit_size", &name)?;
        let bytes = span_bytes(&shape, &strides, bits)
            .filter(|&b| b < MAX_BYTES)
            .ok_or_else(|| format!("tensor {name}: size out of range"))?;
        out.push(Placed {
            offset: field_u64(t, "offset", &name)?,
            persistent: flag("persistent"),
            alias: flag("alias"),
            bytes,
            name,
        });
    }
    Ok(out)
}

/// The workspace tensors of `placed` that share a byte with a kept tensor (named in `kept`).
/// A kept name missing from the record is an error: the check would hold nothing.
pub fn violations(placed: &[Placed], kept: &[String]) -> Result<Vec<Violation>, String> {
    if let Some(k) = kept
        .iter()
        .find(|k| !placed.iter().any(|p| p.persistent && &p.name == *k))
    {
        return Err(format!("kept tensor {k} is not in the compiler's record"));
    }
    // every persistent tensor of the record, with whether the graph marked it as kept (the
    // verified rule refuses a placement for kept tensors only)
    let hosts: Vec<(&Placed, bool)> = placed
        .iter()
        .filter(|p| p.persistent)
        .map(|p| (p, kept.contains(&p.name)))
        .collect();
    let mut out = Vec::new();
    for t in placed.iter().filter(|p| !p.persistent && !p.alias) {
        for &(h, is_kept) in &hosts {
            if crate::decisions::gc_place_refused(t.offset, t.bytes, h.offset, h.bytes, is_kept) {
                out.push(Violation {
                    tensor: t.name.clone(),
                    kept: h.name.clone(),
                });
            }
        }
    }
    Ok(out)
}

/// How far a file's time may lag the clock it is compared with: Linux stamps files from its
/// coarse clock (one scheduler tick behind at most), so a record a fast compile writes right
/// after `since` was read can carry an earlier time. A record that passes is deleted, so no
/// earlier record of the same recipe from this process is left to be mistaken for it.
const STAMP_SLACK: std::time::Duration = std::time::Duration::from_secs(1);

/// The newest record of `recipe` in `dir` written at or after `since` (this process's).
fn find_record(dir: &Path, recipe: &str, since: SystemTime) -> Option<PathBuf> {
    let since = since.checked_sub(STAMP_SLACK).unwrap_or(since);
    let prefix = format!("{recipe}.{}.", std::process::id());
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter(|e| {
            let n = e.file_name();
            let n = n.to_string_lossy();
            n.starts_with(&prefix) && n.ends_with(".post.json")
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .filter(|(m, _)| *m >= since)
        .max_by_key(|(m, _)| *m)
        .map(|(_, p)| p)
}

/// Checks the record of the recipe just compiled from a graph with the `kept` tensors. The
/// record of a recipe that passes is deleted.
pub fn check_compiled(
    dir: &Path,
    recipe: &str,
    kept: &[String],
    since: SystemTime,
) -> Result<(), String> {
    let Some(path) = find_record(dir, recipe, since) else {
        return Err(format!(
            "placement check: the graph compiler wrote no record of {recipe} in {}",
            dir.display()
        ));
    };
    let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let json = crate::json::parse_json_bytes(&bytes)
        .map_err(|e| format!("placement check: {}: {e}", path.display()))?;
    let placed =
        read_record(&json).map_err(|e| format!("placement check: {}: {e}", path.display()))?;
    let bad = violations(&placed, kept).map_err(|e| format!("placement check: {recipe}: {e}"))?;
    if bad.is_empty() {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    let shown: Vec<String> = bad
        .iter()
        .take(6)
        .map(|v| format!("{} inside {}", v.tensor, v.kept))
        .collect();
    Err(format!(
        "placement check: recipe {recipe} puts {} compiler workspace tensor(s) inside kept tensors ({}{}); record kept at {}",
        bad.len(),
        shown.join(", "),
        if bad.len() > shown.len() { ", ..." } else { "" },
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    // One tensor of a record, the fields the compiler writes (offsets in its address space: the
    // section in the high bits).
    fn tensor(
        name: &str,
        persistent: bool,
        alias: bool,
        offset: u64,
        shape: &[u64],
        bits: u64,
    ) -> String {
        let mut strides = vec![bits / 8];
        for &n in shape {
            let last = *strides.last().unwrap();
            strides.push(last * n);
        }
        format!(
            r#"{{"alias": {alias}, "allocation": "DRAM", "dtype_bit_size": {bits}, "in_persist_storage": true, "max_shape": {shape:?}, "min_shape": {shape:?}, "name": "{name}", "offset": {offset}, "persistent": {persistent}, "strides": {strides:?}, "type": "DATA_TENSOR"}}"#
        )
    }

    fn record(tensors: &[String]) -> JsonValue {
        let s = format!(
            r#"{{"graphs": [{{"name": "g", "tensors": [{}], "workspace_size": 256}}], "name": "g.1.1.post", "version": 2}}"#,
            tensors.join(", ")
        );
        crate::json::parse_json(&s).unwrap()
    }

    const L7_K: u64 = 0x1970000000000;

    // #180: the 16-row verify at two K/V chunks, as the compiler placed it: layer 3's f32 scores
    // {4096, 96, 8} at the start of layer 7's K cache {256, 4096, 8} bf16
    fn issue_180() -> Vec<String> {
        vec![
            tensor("L7_kcache", true, false, L7_K, &[256, 4096, 8], 16),
            tensor("L3_scores", false, false, L7_K, &[4096, 96, 8], 32),
            tensor("logits", true, false, 0xd5f0000000000, &[248320, 16], 16),
            tensor("L3_P", false, false, 0xd5f0000000000, &[4096, 96, 8], 16),
            tensor("L7_kc_slice", false, true, L7_K + 4096, &[256, 8], 16),
        ]
    }

    #[test]
    fn the_issue_180_placement_is_refused() {
        let placed = read_record(&record(&issue_180())).unwrap();
        let bad = violations(&placed, &v(&["L7_kcache"])).unwrap();
        assert_eq!(
            bad,
            vec![Violation {
                tensor: "L3_scores".into(),
                kept: "L7_kcache".into()
            }]
        );
    }

    #[test]
    fn placements_in_tensors_that_are_not_kept_pass() {
        // P inside the logits (written in full by the head) is the compiler's to make
        let placed = read_record(&record(&issue_180())).unwrap();
        assert!(violations(&placed, &v(&["logits_never_named"])).is_err());
        assert!(violations(&placed, &[]).unwrap().is_empty());
        // and an alias (a view of the cache itself) is never a placement
        let only_alias = vec![
            tensor("L7_kcache", true, false, L7_K, &[256, 4096, 8], 16),
            tensor("L7_kc_slice", false, true, L7_K + 4096, &[256, 8], 16),
        ];
        let placed = read_record(&record(&only_alias)).unwrap();
        assert!(violations(&placed, &v(&["L7_kcache"])).unwrap().is_empty());
    }

    #[test]
    fn a_workspace_tensor_beside_a_kept_tensor_passes_and_one_that_reaches_in_is_refused() {
        let k_bytes = 256 * 4096 * 8 * 2;
        let beside = vec![
            tensor("L7_kcache", true, false, L7_K, &[256, 4096, 8], 16),
            tensor("after", false, false, L7_K + k_bytes, &[64], 32),
            tensor("before", false, false, L7_K - 256, &[64], 32),
        ];
        let placed = read_record(&record(&beside)).unwrap();
        assert!(violations(&placed, &v(&["L7_kcache"])).unwrap().is_empty());
        let reaching = vec![
            tensor("L7_kcache", true, false, L7_K, &[256, 4096, 8], 16),
            tensor("tail", false, false, L7_K + k_bytes - 4, &[64], 32),
            tensor("head", false, false, L7_K - 252, &[64], 32),
        ];
        let placed = read_record(&record(&reaching)).unwrap();
        let bad = violations(&placed, &v(&["L7_kcache"])).unwrap();
        assert_eq!(bad.len(), 2, "{bad:?}");
    }

    #[test]
    fn spans_follow_the_strides() {
        // dense: the element size times the shape
        assert_eq!(
            span_bytes(&[128, 64, 8], &[2, 256, 16384, 131072], 16),
            Some(131072)
        );
        // a strided view reaches its last element only
        assert_eq!(span_bytes(&[4, 2], &[2, 64], 16), Some(64 + 3 * 2 + 2));
        assert_eq!(span_bytes(&[4, 0], &[2, 8], 16), Some(0));
        assert_eq!(span_bytes(&[3], &[], 8), Some(3));
    }

    #[test]
    fn out_of_range_records_are_refused() {
        let big = vec![tensor("x", false, false, 1 << 62, &[4], 8)];
        assert!(read_record(&record(&big)).is_err());
        assert!(read_record(&crate::json::parse_json(r#"{"graphs": []}"#).unwrap()).is_err());
    }

    // a record stamped a moment before the compile began (the file clock lags) is still found
    #[test]
    fn a_record_stamped_just_before_the_compile_is_found() {
        let dir = std::env::temp_dir().join(format!("gaudium-placement-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("g_x.{}.0.post.json", std::process::id()));
        std::fs::write(&path, "{}").unwrap();
        let written = std::fs::metadata(&path).unwrap().modified().unwrap();
        let since = written + std::time::Duration::from_millis(4);
        assert_eq!(find_record(&dir, "g_x", since), Some(path.clone()));
        assert_eq!(find_record(&dir, "g_x", written + std::time::Duration::from_secs(5)), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // a control edge as the compiler writes it (seen in a Qwen4 head recipe): no type, no shape,
    // offset "no address"; it is skipped, and a real tensor at that offset is still refused
    #[test]
    fn a_control_edge_holds_no_bytes_and_is_skipped() {
        let edge = r#"{"alias": false, "allocation": "DRAM", "dtype": "invalid", "dtype_bit_size": 0, "max_shape": [], "min_shape": [], "name": "bf16-1_188_memset_zero_control_edge_210", "offset": 18446744073709551615, "persistent": false, "type": "DATA_TENSOR"}"#;
        let mut tensors = issue_180();
        tensors.push(edge.to_string());
        let placed = read_record(&record(&tensors)).unwrap();
        assert!(!placed.iter().any(|p| p.name.contains("control_edge")));
        assert_eq!(violations(&placed, &v(&["L7_kcache"])).unwrap().len(), 1);
        let real = vec![tensor("x", false, false, u64::MAX, &[4], 8)];
        assert!(read_record(&record(&real)).is_err());
    }

    #[test]
    fn take_flag_takes_it_with_its_directory_before_the_mode() {
        let mut a = v(&["gaudium", FLAG, "/tmp/d", "--generate", "--prompt", FLAG]);
        assert_eq!(take_flag(&mut a).unwrap(), Some(PathBuf::from("/tmp/d")));
        assert_eq!(a, v(&["gaudium", "--generate", "--prompt", FLAG]));
        let mut b = v(&["gaudium", "--generate", FLAG, "/tmp/d"]);
        assert_eq!(take_flag(&mut b).unwrap(), None);
        assert_eq!(b.len(), 4);
        let mut c = v(&["gaudium", FLAG]);
        assert!(take_flag(&mut c).is_err());
    }
}

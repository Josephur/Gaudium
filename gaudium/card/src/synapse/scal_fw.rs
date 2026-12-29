//! Shared Gaudi 2 SCAL engine-cluster firmware staging helpers (`HABANA_SCAL_BIN_PATH` and
//! RFC 6902 `SCAL_CFG_OVERRIDE_PATH` composition).
//!
//! Used by both `--nic-firmware` (`crate::nic::start`) and `--mme-firmware` (`crate::mme::start`)
//! so private directory creation, stock-image linking, and RFC 6902 conflict detection live in
//! one place.

use std::path::{Path, PathBuf};

use crate::json::{parse_json, JsonValue};

/// Runtime variables read and updated before `libSynapse.so` loads.
pub const OVERRIDE_ENV: &str = "SCAL_CFG_OVERRIDE_PATH";
pub const BIN_PATH_ENV: &str = "HABANA_SCAL_BIN_PATH";

/// Install the patch and image search path as one change. Child launchers
/// undo MME then NIC by applying the returned values to their Command.
pub(crate) unsafe fn install(patch: &Path, bins: &str) -> Result<[(&'static str, Option<std::ffi::OsString>); 2], String> {
    let previous = [OVERRIDE_ENV, BIN_PATH_ENV].map(|k| (k, std::env::var_os(k)));
    // SAFETY: both callers stage firmware during exclusive CLI startup.
    unsafe {
        gaudium_base::environment::install(&[
            (OVERRIDE_ENV, patch.as_os_str()),
            (BIN_PATH_ENV, std::ffi::OsStr::new(bins)),
        ])?;
    }
    Ok(previous)
}

/// Optional override directory of stock engine firmware images.
pub const STOCK_ENV: &str = "ENGINES_FW_RELEASE_BUILD";
/// Default installed directory of stock engine firmware images.
pub const STOCK_DIR: &str = "/opt/habanalabs/engines_fw";

/// Returns whether an RFC 6902 JSON pointer `ptr` overlaps `cluster_path` (exact match,
/// descendant of `cluster_path`, or ancestor of `cluster_path` including root `""`).
pub fn pointer_overlaps_cluster(ptr: &str, cluster_path: &str) -> bool {
    ptr.is_empty()
        || ptr == cluster_path
        || ptr.starts_with(&format!("{cluster_path}/"))
        || cluster_path.starts_with(&format!("{ptr}/"))
}

/// Builds the three RFC 6902 operations (two `test` guards + one `replace`) that redirect
/// `cluster_path`'s `binary_name` from `stock_image` to `image_name`.
pub fn cluster_firmware_ops(
    cluster_path: &str,
    cluster_name: &str,
    stock_image: &str,
    image_name: &str,
) -> Vec<JsonValue> {
    let op = |kind: &str, path: String, value: &str| {
        JsonValue::Object(vec![
            ("op".into(), JsonValue::Str(kind.into())),
            ("path".into(), JsonValue::Str(path)),
            ("value".into(), JsonValue::Str(value.into())),
        ])
    };
    vec![
        op("test", format!("{cluster_path}/name"), cluster_name),
        op("test", format!("{cluster_path}/binary_name"), stock_image),
        op("replace", format!("{cluster_path}/binary_name"), image_name),
    ]
}

fn is_earlier_or_same_sibling(ptr: &str, cluster_path: &str) -> bool {
    let Some((parent, idx_str)) = cluster_path.rsplit_once('/') else {
        return false;
    };
    let Ok(target_idx) = idx_str.parse::<usize>() else {
        return false;
    };
    let Some(rest) = ptr.strip_prefix(&format!("{parent}/")) else {
        return false;
    };
    if rest.contains('/') {
        return false;
    }
    rest.parse::<usize>().is_ok_and(|k| k <= target_idx)
}

/// Returns whether an RFC 6902 operation's `path` (`add`, `remove`, `move`, or `copy`) can shift
/// the array index of `cluster_path` (e.g., inserting or removing an earlier sibling element
/// `/gaudi2/cores/engine_clusters/0` before `/gaudi2/cores/engine_clusters/1`).
pub fn path_shifts_cluster(op: &str, path: &str, cluster_path: &str) -> bool {
    matches!(op, "add" | "remove" | "move" | "copy")
        && is_earlier_or_same_sibling(path, cluster_path)
}

/// Returns whether an RFC 6902 operation's `from` (`move` only; `copy` reads `from` without
/// modifying indices) can shift the array index of `cluster_path`.
pub fn from_shifts_cluster(op: &str, from: &str, cluster_path: &str) -> bool {
    op == "move" && is_earlier_or_same_sibling(from, cluster_path)
}

/// Composes `cluster_path`'s firmware patch onto any existing RFC 6902 JSON patch array,
/// refusing any existing operation whose `path` or `from` overlaps `cluster_path` (exact,
/// descendant, or ancestor) or structurally shifts an earlier sibling array index.
pub fn compose_cluster_patch(
    existing: Option<&str>,
    cluster_path: &str,
    cluster_name: &str,
    stock_image: &str,
    image_name: &str,
    label: &str,
) -> Result<String, String> {
    let mut ops = match existing {
        None => Vec::new(),
        Some(text) => match parse_json(text).map_err(|e| format!("not JSON ({e})"))? {
            JsonValue::Array(a) => a,
            _ => return Err("not a JSON patch (an array of operations)".into()),
        },
    };
    for o in &ops {
        let op_kind = o.get("op").and_then(JsonValue::as_str).unwrap_or("");
        if let Some(path) = o.get("path").and_then(JsonValue::as_str) {
            if pointer_overlaps_cluster(path, cluster_path)
                || path_shifts_cluster(op_kind, path, cluster_path)
            {
                return Err(format!("it already changes {path}, affecting the {label} cluster"));
            }
        }
        if let Some(from) = o.get("from").and_then(JsonValue::as_str) {
            if pointer_overlaps_cluster(from, cluster_path)
                || from_shifts_cluster(op_kind, from, cluster_path)
            {
                return Err(format!(
                    "it already references {from} (from), affecting the {label} cluster"
                ));
            }
        }
    }
    ops.extend(cluster_firmware_ops(
        cluster_path,
        cluster_name,
        stock_image,
        image_name,
    ));
    Ok(JsonValue::Array(ops).dump())
}

/// Prepends `dir` ahead of any existing `;`-delimited `HABANA_SCAL_BIN_PATH`.
///
/// Limits, while the runtime's own delimiter is unconfirmed: libscal's `Scal::parseBinPath`
/// (1.24.1) splits the variable at a one-byte delimiter string (tier C, decompiled; the corpus
/// does not resolve which byte). With the variable unset, the usual case, only `dir` is given and
/// the delimiter never matters. With it set, a runtime that splits on another byte would read the
/// joined value as one directory that does not exist and fall back to its configuration's search
/// path, which holds no image under our name: the acquire fails, it never loads a wrong image. The stock images are linked into `dir`, so they come ahead
/// of a stock directory of the user's own in the previous value.
// TODO(card): run --nic-firmware with HABANA_SCAL_BIN_PATH preset to a second directory to settle
// the delimiter (tier A)
pub fn bin_path(dir: &Path, previous: Option<&str>) -> String {
    match previous {
        Some(p) if !p.is_empty() => format!("{};{p}", dir.display()),
        _ => dir.display().to_string(),
    }
}

/// Removes stale private staging directories created by dead processes with `prefix`.
pub fn sweep(root: &Path, prefix: &str) {
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let pid = name
            .strip_prefix(prefix)
            .and_then(|p| p.split('-').next())
            .and_then(|p| p.parse::<u32>().ok());
        if let Some(pid) = pid {
            if pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

/// Symlinks every stock `*.bin` from `stock` into `dir` except `skip_name` (if present).
pub fn link_stock_images(stock: &Path, dir: &Path, skip_name: &str) -> Result<usize, String> {
    let rd = std::fs::read_dir(stock)
        .map_err(|e| format!("read the stock images in {}: {e}", stock.display()))?;
    let mut n = 0;
    for e in rd.flatten() {
        let name = e.file_name();
        if name.to_string_lossy() == skip_name {
            continue;
        }
        if Path::new(&name).extension().is_some_and(|x| x == "bin") {
            std::os::unix::fs::symlink(e.path(), dir.join(&name))
                .map_err(|e| format!("link {}: {e}", name.to_string_lossy()))?;
            n += 1;
        }
    }
    if n == 0 {
        return Err(format!("no stock image (*.bin) in {}", stock.display()));
    }
    Ok(n)
}

/// Creates a brand-new `0700` private staging directory under `root` with an unguessable nonce.
pub fn private_dir(root: &Path, prefix: &str, flag: &str) -> Result<PathBuf, String> {
    use std::os::unix::fs::DirBuilderExt;
    let mut last = String::new();
    for _ in 0..8 {
        let mut nonce = [0u8; 8];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut nonce))
            .map_err(|e| format!("{flag}: read /dev/urandom: {e}"))?;
        let dir = root.join(format!(
            "{prefix}{}-{:016x}",
            std::process::id(),
            u64::from_le_bytes(nonce)
        ));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                last = format!("{} exists", dir.display())
            }
            Err(e) => return Err(format!("{flag}: create {}: {e}", dir.display())),
        }
    }
    Err(format!(
        "{flag}: no new private directory under {}: {last}",
        root.display()
    ))
}

/// Writes `bytes` to a file that must not already exist (`O_CREAT | O_EXCL`).
pub fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_overlap_catches_exact_descendant_ancestor_and_root() {
        let c = "/gaudi2/cores/engine_clusters/1";
        assert!(pointer_overlaps_cluster(c, c));
        assert!(pointer_overlaps_cluster("/gaudi2/cores/engine_clusters/1/binary_name", c));
        assert!(pointer_overlaps_cluster("/gaudi2/cores/engine_clusters", c));
        assert!(pointer_overlaps_cluster("/gaudi2/cores", c));
        assert!(pointer_overlaps_cluster("", c));
        assert!(!pointer_overlaps_cluster("/gaudi2/cores/engine_clusters/10", c));
        assert!(!pointer_overlaps_cluster("/gaudi2/cores/engine_clusters/6/binary_name", c));
        assert!(!pointer_overlaps_cluster(
            "/gaudi2/memory/control_cores_memory_pools/3/size",
            c
        ));
    }

    #[test]
    fn conflict_check_refuses_ancestor_replace_and_move_from_cluster() {
        let c = "/gaudi2/cores/engine_clusters/1";
        let ancestor = r#"[{"op":"replace","path":"/gaudi2/cores/engine_clusters","value":[]}]"#;
        assert!(compose_cluster_patch(Some(ancestor), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("already changes"));
        let move_from = r#"[{"op":"move","from":"/gaudi2/cores/engine_clusters/1/binary_name","path":"/tmp"}]"#;
        assert!(compose_cluster_patch(Some(move_from), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("from"));
        let shift_remove = r#"[{"op":"remove","path":"/gaudi2/cores/engine_clusters/0"}]"#;
        assert!(compose_cluster_patch(Some(shift_remove), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("already changes"));
        let shift_add = r#"[{"op":"add","path":"/gaudi2/cores/engine_clusters/0","value":{}}]"#;
        assert!(compose_cluster_patch(Some(shift_add), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("already changes"));
        // RFC 6902 `copy` inserts at `path`, shifting elements at or after that index:
        let shift_copy = r#"[{"op":"copy","from":"/gaudi2/cores/engine_clusters/0","path":"/gaudi2/cores/engine_clusters/0"}]"#;
        assert!(compose_cluster_patch(Some(shift_copy), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("already changes"));
        // `move` from an earlier sibling removes that element and shifts target down:
        let shift_move_from = r#"[{"op":"move","from":"/gaudi2/cores/engine_clusters/0","path":"/tmp/moved"}]"#;
        assert!(compose_cluster_patch(Some(shift_move_from), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME")
            .unwrap_err()
            .contains("from"));
        // `copy` reading an earlier sibling into an unrelated path leaves array indices intact:
        let copy_from_sibling = r#"[{"op":"copy","from":"/gaudi2/cores/engine_clusters/0","path":"/tmp/saved"}]"#;
        assert!(compose_cluster_patch(Some(copy_from_sibling), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME").is_ok());
        // Editing a field INSIDE an earlier sibling (not removing/inserting the element) does not shift indices:
        let sibling_replace = r#"[{"op":"replace","path":"/gaudi2/cores/engine_clusters/0/binary_name","value":"eng_tpc_custom"}]"#;
        assert!(compose_cluster_patch(Some(sibling_replace), c, "mme", "eng_mme_cmpt", "eng_g2cf_mme", "MME").is_ok());
    }
}

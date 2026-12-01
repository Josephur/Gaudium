//! `--nic-firmware <image>`: load the engine's own firmware on the card's NIC cores.
//!
//! The runtime loads one firmware image per engine cluster at every device acquire, from the
//! directories of `HABANA_SCAL_BIN_PATH`, under the name its configuration gives the cluster. A
//! configuration patch (`SCAL_CFG_OVERRIDE_PATH`, RFC 6902) can change that name. So, before the
//! runtime library is loaded, the flag:
//!
//! 1. checks the image file (size, container header, an all-zero data-memory part, and the tag
//!    this engine's firmware carries with the interface version);
//! 2. makes a private directory with a link to every stock image and a copy of ours, and puts it
//!    first in `HABANA_SCAL_BIN_PATH`;
//! 3. appends three operations to the patch already named by `SCAL_CFG_OVERRIDE_PATH` (or starts
//!    one) and points the variable at the merged file: two `test` operations that make the
//!    acquire fail, not patch the wrong cluster, should the runtime's layout ever change, and the
//!    `replace` of the NIC cluster's image name.
//!
//! Nothing installed is written: the stock images and the driver stay as they are, and the next
//! process that starts without the flag gets the stock firmware again. The runtime's
//! communication layer must be off (`--no-comm-layer`): its start waits without limit for an
//! answer only the stock NIC firmware gives. Whether the firmware is started is the verified
//! `nc_start`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::layout as fw;
use crate::json::{parse_json, JsonValue};
use crate::verified as v;

/// The command-line flag naming the firmware image.
pub const FLAG: &str = "--nic-firmware";
/// The runtime's variables the flag reads and sets.
pub const OVERRIDE_ENV: &str = "SCAL_CFG_OVERRIDE_PATH";
pub const BIN_PATH_ENV: &str = "HABANA_SCAL_BIN_PATH";
/// The runtime's variable naming another directory of stock images.
pub const STOCK_ENV: &str = "ENGINES_FW_RELEASE_BUILD";
/// Where the runtime's package installs the stock images.
pub const STOCK_DIR: &str = "/opt/habanalabs/engines_fw";

/// The runtime's engine cluster of the NIC cores, and the stock image it names.
pub const CLUSTER_PATH: &str = "/gaudi2/cores/engine_clusters/6";
pub const CLUSTER_NAME: &str = "nic_scaleup";
pub const STOCK_IMAGE: &str = "eng_nic_scale_up";

/// What the flag set up, for the start log and for the device open.
#[derive(Debug, Clone)]
pub struct Started {
    pub image: PathBuf,
    pub sha256: String,
    pub dir: PathBuf,
    pub patch: PathBuf,
    /// [`OVERRIDE_ENV`] and [`BIN_PATH_ENV`] as the process had them before [`prepare`] set
    /// them (`None`: unset). A child process gets these back ([`restore_for_child`]).
    pub previous_env: [(&'static str, Option<std::ffi::OsString>); 2],
}

static STARTED: OnceLock<Started> = OnceLock::new();

/// The firmware this process loads on the NIC cores, if any.
pub fn started() -> Option<&'static Started> {
    STARTED.get()
}

/// Gives a child process the two variables [`prepare`] set back as they were before, so a
/// child started without [`FLAG`] (a vision-suite row, for example) loads the stock NIC
/// firmware. Does nothing when this process loads no firmware of its own.
pub fn restore_for_child(cmd: &mut std::process::Command) {
    let Some(s) = started() else {
        return;
    };
    for (k, v) in &s.previous_env {
        match v {
            Some(v) => cmd.env(k, v),
            None => cmd.env_remove(k),
        };
    }
}

/// Takes [`FLAG`] and its value from `args[1..]` (right after the program name, before the
/// mode), and returns the image path if it took one. Later arguments are never looked at.
pub fn take_flag(args: &mut Vec<String>) -> Result<Option<PathBuf>, String> {
    if args.get(1).map(String::as_str) != Some(FLAG) {
        return Ok(None);
    }
    let Some(value) = args.get(2).cloned() else {
        return Err(format!("{FLAG} needs an image file"));
    };
    if value.is_empty() || value.starts_with("--") {
        return Err(format!("{FLAG} needs an image file, got '{value}'"));
    }
    args.drain(1..3);
    Ok(Some(PathBuf::from(value)))
}

/// Is `bytes` an image of this engine's NIC firmware with the interface version it speaks?
pub fn check_image(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() as u64 != fw::IMAGE_BYTES {
        return Err(format!("{} bytes, an engine image has {}", bytes.len(), fw::IMAGE_BYTES));
    }
    let word = |off: usize| u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    for (i, want) in fw::IMAGE_HEADER.iter().enumerate() {
        if word(4 * i) != *want {
            return Err(format!("header word {i} is {:#x}, an engine image has {want:#x}", word(4 * i)));
        }
    }
    let dccm = &bytes[0x2c..0x2c + fw::DCCM_BYTES as usize];
    if dccm.iter().any(|&b| b != 0) {
        return Err("its data-memory part is not all zero (the runtime's canary word must start at zero)".into());
    }
    let t = fw::IMAGE_TAG_OFF as usize;
    let tag = [word(t), word(t + 4), word(t + 8), word(t + 12)];
    if tag[0] != fw::IMAGE_TAG_WORD || tag[3] != !fw::IMAGE_TAG_WORD || tag[1] != fw::MAGIC {
        return Err("it does not carry the tag of this engine's NIC firmware".into());
    }
    if tag[2] != fw::VERSION {
        return Err(format!(
            "it speaks interface version {}, this engine speaks {}: rebuild firmware/nic-core",
            tag[2],
            fw::VERSION
        ));
    }
    Ok(())
}

/// The three operations that give the NIC cluster our image.
pub fn firmware_ops() -> Vec<JsonValue> {
    let op = |kind: &str, path: String, value: &str| {
        JsonValue::Object(vec![
            ("op".into(), JsonValue::Str(kind.into())),
            ("path".into(), JsonValue::Str(path)),
            ("value".into(), JsonValue::Str(value.into())),
        ])
    };
    vec![
        op("test", format!("{CLUSTER_PATH}/name"), CLUSTER_NAME),
        op("test", format!("{CLUSTER_PATH}/binary_name"), STOCK_IMAGE),
        op("replace", format!("{CLUSTER_PATH}/binary_name"), fw::IMAGE_NAME),
    ]
}

/// The patch to hand the runtime: the operations of `existing` (the text of the patch the
/// environment already names, if any), then ours. A patch that already touches the NIC
/// cluster's image is refused: two sets of firmware operations cannot both hold.
pub fn compose_patch(existing: Option<&str>) -> Result<String, String> {
    let mut ops = match existing {
        None => Vec::new(),
        Some(text) => match parse_json(text).map_err(|e| format!("not JSON ({e})"))? {
            JsonValue::Array(a) => a,
            _ => return Err("not a JSON patch (an array of operations)".into()),
        },
    };
    for o in &ops {
        let path = o.get("path").and_then(JsonValue::as_str).unwrap_or("");
        if path == CLUSTER_PATH || path.starts_with(&format!("{CLUSTER_PATH}/")) {
            return Err(format!("it already changes {path}, the NIC cores' cluster"));
        }
    }
    ops.extend(firmware_ops());
    Ok(JsonValue::Array(ops).dump())
}

/// The directory value for [`BIN_PATH_ENV`]: ours first, then what was there.
pub fn bin_path(dir: &Path, previous: Option<&str>) -> String {
    match previous {
        Some(p) if !p.is_empty() => format!("{};{p}", dir.display()),
        _ => dir.display().to_string(),
    }
}

fn communication_layer_off() -> bool {
    crate::synapse::comm_layer::SETTINGS
        .iter()
        .all(|(k, want)| std::env::var(k).is_ok_and(|have| have == *want))
}

/// Removes the private directories of processes that are gone.
fn sweep(root: &Path) {
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let pid = name.strip_prefix("gaudium-nic-").and_then(|p| p.split('-').next()).and_then(|p| p.parse::<u32>().ok());
        if let Some(pid) = pid {
            if pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

fn link_stock_images(stock: &Path, dir: &Path) -> Result<usize, String> {
    let rd = std::fs::read_dir(stock).map_err(|e| format!("read the stock images in {}: {e}", stock.display()))?;
    let mut n = 0;
    for e in rd.flatten() {
        let name = e.file_name();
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

/// Makes this process's private directory under `root`: a new directory (never one that is
/// already there, which someone else could have made and could still write to) with a name no
/// other process can guess ahead of time, readable and writable by this user only.
fn private_dir(root: &Path) -> Result<PathBuf, String> {
    use std::os::unix::fs::DirBuilderExt;
    let mut last = String::new();
    for _ in 0..8 {
        let mut nonce = [0u8; 8];
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut nonce))
            .map_err(|e| format!("{FLAG}: read /dev/urandom: {e}"))?;
        let dir = root.join(format!("gaudium-nic-{}-{:016x}", std::process::id(), u64::from_le_bytes(nonce)));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => last = format!("{} exists", dir.display()),
            Err(e) => return Err(format!("{FLAG}: create {}: {e}", dir.display())),
        }
    }
    Err(format!("{FLAG}: no new private directory under {}: {last}", root.display()))
}

/// Writes a file that must not exist yet (and is never a link someone left in its place).
fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new().write(true).create_new(true).open(path)?.write_all(bytes)
}

/// Sets the process up to load `image` on the NIC cores, or says why not. Must run before the
/// SynapseAI library is loaded, while the process is single-threaded, and after
/// `--no-comm-layer` has been applied.
pub fn prepare(image: &Path) -> Result<&'static Started, String> {
    let bytes = std::fs::read(image).map_err(|e| format!("{FLAG}: read {}: {e}", image.display()))?;
    let checked = check_image(&bytes);
    match v::nc_start(communication_layer_off(), checked.is_ok()) {
        v::NcStart::NcRun => {}
        v::NcStart::NcCommLayerOn => {
            return Err(format!(
                "{FLAG} needs the runtime's communication layer off: add {} (the layer's start waits for an answer only the stock NIC firmware gives)",
                crate::synapse::comm_layer::FLAG
            ))
        }
        v::NcStart::NcBadImage => {
            return Err(format!(
                "{FLAG}: {} is not usable: {}",
                image.display(),
                checked.err().unwrap_or_else(|| "no image".into())
            ))
        }
    }
    let root = std::env::temp_dir();
    sweep(&root);
    let dir = private_dir(&root)?;
    let stock = std::env::var(STOCK_ENV)
        .ok()
        .filter(|s| !s.is_empty())
        .map_or_else(|| PathBuf::from(STOCK_DIR), PathBuf::from);
    let linked = link_stock_images(&stock, &dir).map_err(|e| format!("{FLAG}: {e}"))?;
    write_new(&dir.join(format!("{}.bin", fw::IMAGE_NAME)), &bytes).map_err(|e| format!("{FLAG}: copy the image: {e}"))?;

    let previous = std::env::var(OVERRIDE_ENV).ok().filter(|s| !s.is_empty());
    let existing = match &previous {
        None => None,
        Some(p) => Some(std::fs::read_to_string(p).map_err(|e| format!("{FLAG}: read {OVERRIDE_ENV}={p}: {e}"))?),
    };
    let merged = compose_patch(existing.as_deref())
        .map_err(|e| format!("{FLAG}: {OVERRIDE_ENV}={} cannot be merged: {e}", previous.as_deref().unwrap_or("")))?;
    let patch = dir.join("scal_override.json");
    write_new(&patch, merged.as_bytes()).map_err(|e| format!("{FLAG}: write {}: {e}", patch.display()))?;
    let bins = bin_path(&dir, std::env::var(BIN_PATH_ENV).ok().as_deref());
    let previous_env = [OVERRIDE_ENV, BIN_PATH_ENV].map(|k| (k, std::env::var_os(k)));
    // SAFETY: called from `main` before any other thread exists and before the runtime library
    // is loaded.
    unsafe {
        std::env::set_var(OVERRIDE_ENV, &patch);
        std::env::set_var(BIN_PATH_ENV, bins);
    }
    let sha256 = crate::synapse::recipe_cache::sha256_hex(&bytes);
    eprintln!(
        "[gaudium] NIC firmware ({FLAG}): {} (sha256 {}, interface version {}) for the {CLUSTER_NAME} cluster; {linked} stock images linked beside it",
        image.display(),
        &sha256[..16],
        fw::VERSION
    );
    match &previous {
        Some(p) => eprintln!("[gaudium] {FLAG}: {OVERRIDE_ENV} = the operations of {p}, then the NIC cluster's image name"),
        None => eprintln!("[gaudium] {FLAG}: {OVERRIDE_ENV} = the NIC cluster's image name"),
    }
    let _ = STARTED.set(Started { image: image.to_path_buf(), sha256, dir, patch, previous_env });
    Ok(STARTED.get().expect("just set"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Vec<u8> {
        let mut b = vec![0u8; fw::IMAGE_BYTES as usize];
        for (i, w) in fw::IMAGE_HEADER.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let t = fw::IMAGE_TAG_OFF as usize;
        for (i, w) in [fw::IMAGE_TAG_WORD, fw::MAGIC, fw::VERSION, !fw::IMAGE_TAG_WORD].iter().enumerate() {
            b[t + 4 * i..t + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        b
    }

    #[test]
    fn the_private_directory_is_new_and_ours_only() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("gaudium-nic-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let a = private_dir(&root).unwrap();
        let b = private_dir(&root).unwrap();
        assert_ne!(a, b, "two calls never share a directory");
        assert_eq!(std::fs::metadata(&a).unwrap().permissions().mode() & 0o777, 0o700);
        let f = a.join("x.bin");
        write_new(&f, b"1").unwrap();
        assert!(write_new(&f, b"2").is_err(), "an existing file is never written through");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_tagged_image_is_accepted() {
        assert_eq!(check_image(&image()), Ok(()));
    }

    #[test]
    fn other_files_are_refused() {
        let good = image();
        assert!(check_image(&good[..good.len() - 1]).unwrap_err().contains("bytes"));
        let mut b = good.clone();
        b[0] ^= 1;
        assert!(check_image(&b).unwrap_err().contains("header word 0"));
        // a stock image: right container, no tag
        let mut b = good.clone();
        let t = fw::IMAGE_TAG_OFF as usize;
        b[t..t + 16].fill(0);
        assert!(check_image(&b).unwrap_err().contains("tag"));
        // our firmware of another interface version
        let mut b = good.clone();
        b[t + 8] = b[t + 8].wrapping_add(1);
        assert!(check_image(&b).unwrap_err().contains("interface version"));
        // a canary that would not start at zero
        let mut b = good;
        b[0x2c] = 1;
        assert!(check_image(&b).unwrap_err().contains("canary"));
    }

    #[test]
    fn the_flag_is_taken_only_at_the_front() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut a = v(&["gaudium", FLAG, "fw.bin", "--serve"]);
        assert_eq!(take_flag(&mut a), Ok(Some(PathBuf::from("fw.bin"))));
        assert_eq!(a, v(&["gaudium", "--serve"]));
        let mut b = v(&["gaudium", "--generate", "--prompt", FLAG]);
        assert_eq!(take_flag(&mut b), Ok(None));
        assert_eq!(b.len(), 4);
        assert!(take_flag(&mut v(&["gaudium", FLAG])).is_err());
        assert!(take_flag(&mut v(&["gaudium", FLAG, "--serve"])).is_err());
    }

    #[test]
    fn our_operations_follow_an_existing_patch() {
        let existing = r#"[ {"op":"test","path":"/gaudi2/memory/control_cores_memory_pools/3/name","value":"hbm_binary"},
            {"op":"replace","path":"/gaudi2/memory/control_cores_memory_pools/3/size","value":20} ]"#;
        let merged = parse_json(&compose_patch(Some(existing)).unwrap()).unwrap();
        let ops = merged.as_array().unwrap();
        assert_eq!(ops.len(), 5);
        // the existing operations first, unchanged
        assert_eq!(ops[1].get("value").and_then(JsonValue::as_i64), Some(20));
        assert_eq!(ops[1].get("path").and_then(JsonValue::as_str), Some("/gaudi2/memory/control_cores_memory_pools/3/size"));
        // then ours: both tests before the replace
        let kinds: Vec<&str> = ops[2..].iter().map(|o| o.get("op").and_then(JsonValue::as_str).unwrap()).collect();
        assert_eq!(kinds, ["test", "test", "replace"]);
        assert_eq!(ops[4].get("value").and_then(JsonValue::as_str), Some(fw::IMAGE_NAME));
        assert_eq!(ops[4].get("path").and_then(JsonValue::as_str), Some("/gaudi2/cores/engine_clusters/6/binary_name"));
    }

    #[test]
    fn a_patch_alone_is_ours() {
        let merged = parse_json(&compose_patch(None).unwrap()).unwrap();
        assert_eq!(merged.as_array().unwrap().len(), 3);
    }

    #[test]
    fn a_patch_that_cannot_be_merged_is_refused() {
        assert!(compose_patch(Some("{\"op\":\"test\"}")).unwrap_err().contains("array"));
        assert!(compose_patch(Some("[ nonsense")).unwrap_err().contains("JSON"));
        let other = r#"[{"op":"replace","path":"/gaudi2/cores/engine_clusters/6/binary_name","value":"x"}]"#;
        assert!(compose_patch(Some(other)).unwrap_err().contains("already changes"));
    }

    #[test]
    fn our_directory_comes_first() {
        let d = Path::new("/x/fw");
        assert_eq!(bin_path(d, None), "/x/fw");
        assert_eq!(bin_path(d, Some("")), "/x/fw");
        assert_eq!(bin_path(d, Some("/a;/b")), "/x/fw;/a;/b");
    }
}

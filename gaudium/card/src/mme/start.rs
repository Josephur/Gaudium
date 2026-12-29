//! `--mme-firmware <image>`: load an external MME Engine ARC firmware image (ABI 1, optional V2)
//! on Gaudi 2's compute MME ARCs (`DCORE0_MME_0` / `ARC31` and `DCORE2_MME_0` / `ARC32`).
//!
//! Composes cleanly with `--nic-firmware` and any existing `SCAL_CFG_OVERRIDE_PATH` patch via
//! the shared `crate::synapse::scal_fw` staging helpers.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use g2cf_proto::mme_indirect as abi;

use super::layout as fw;
use crate::json::JsonValue;
use crate::synapse::scal_fw;
use crate::verified as v;

/// Command-line flag naming the MME Engine ARC firmware image.
pub const FLAG: &str = "--mme-firmware";
/// Runtime variables read and updated before `libSynapse.so` loads.
pub const OVERRIDE_ENV: &str = scal_fw::OVERRIDE_ENV;
pub const BIN_PATH_ENV: &str = scal_fw::BIN_PATH_ENV;
/// Optional override directory of stock engine firmware images.
pub const STOCK_ENV: &str = scal_fw::STOCK_ENV;
/// Default installed directory of stock engine firmware images.
pub const STOCK_DIR: &str = scal_fw::STOCK_DIR;

/// Gaudi 2 SCAL engine cluster for compute MME ARCs (`DCORE0_MME_0`, `DCORE2_MME_0`).
pub const CLUSTER_PATH: &str = "/gaudi2/cores/engine_clusters/1";
pub const CLUSTER_NAME: &str = "mme";
pub const STOCK_IMAGE: &str = "eng_mme_cmpt";

/// ABI 1 MME-only overrides and the exact capabilities required on *each* live core.
/// The Compact and Reports builds at SDK c7dd673 share the G2MC tag. Wave uses
/// ordinary MMIO on both, with reports and retained profiles left disabled.
const V2_PINS: [(&str, u32); 5] = [
    ("c604f7051c1fbda8b978aef7b4473907ab240d7c5ebab0736779c8cdf604c70a", abi::CAP_V2),
    ("af807551f6be1574f3ba96d7ee34996efd1005c07051c0a18119728f111454d3", abi::CAP_V2),
    ("ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269", abi::CAP_ALL),
    ("f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff", abi::CAP_ALL),
    (
        "abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05",
        abi::CAP_ALL | abi::report::CAP_REPORTS | abi::profile::CAP_PROFILES,
    ),
];

// TODO(rusty-bends-overhaul): Only a full image pin selects a slot layout and live capability mask.
fn pinned_caps(digest: &str) -> Option<u32> {
    V2_PINS.iter().find_map(|&(pin, caps)| (pin == digest).then_some(caps))
}

/// Staged MME firmware state recorded before SynapseAI initialization.
#[derive(Debug, Clone)]
pub struct Started {
    pub image: PathBuf,
    pub sha256: String,
    pub buckets_requested: bool,
    pub dir: PathBuf,
    pub patch: PathBuf,
    /// [`OVERRIDE_ENV`] and [`BIN_PATH_ENV`] as the process had them before [`prepare`] ran.
    pub previous_env: [(&'static str, Option<std::ffi::OsString>); 2],
}

impl Started {
    /// Offline eligibility only. Live use additionally requires a verified ARC pair.
    pub fn is_v2(&self) -> bool {
        self.expected_caps().is_some()
    }

    pub(super) fn expected_caps(&self) -> Option<u32> {
        pinned_caps(&self.sha256)
    }

    pub fn is_compact(&self) -> bool {
        self.expected_caps().is_some_and(|caps| caps & abi::CAP_COMPACT_BUCKETS != 0)
    }
}

static STARTED: OnceLock<Started> = OnceLock::new();

/// Returns the staged MME firmware metadata if `--mme-firmware` was prepared.
pub fn started() -> Option<&'static Started> {
    STARTED.get()
}

/// Restores [`OVERRIDE_ENV`] and [`BIN_PATH_ENV`] to their pre-[`prepare`] values for a child
/// process spawned without `--mme-firmware`. When both `--nic-firmware` and `--mme-firmware` are
/// active, call this before `crate::nic::start::restore_for_child` (reverse order of `prepare`).
pub fn restore_for_child(cmd: &mut gaudium_base::process::Command) {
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

/// Consumes `--mme-firmware <image>` from `args[1..]` (front global options, before the mode).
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

/// Validate the engine container, including the image pin for the optional V2 extension.
pub fn check_image(bytes: &[u8]) -> Result<(), String> {
    checked_digest(bytes).map(|_| ())
}

fn checked_digest(bytes: &[u8]) -> Result<String, String> {
    if bytes.len() as u64 != fw::IMAGE_BYTES {
        return Err(format!(
            "{} bytes, an engine image has {}",
            bytes.len(),
            fw::IMAGE_BYTES
        ));
    }
    let word = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    for (i, want) in fw::IMAGE_HEADER.iter().enumerate() {
        if word(4 * i) != *want {
            return Err(format!(
                "header word {i} is {:#x}, an engine image has {want:#x}",
                word(4 * i)
            ));
        }
    }
    let dccm_start = fw::CONTAINER_HDR_BYTES;
    let dccm_end = dccm_start + fw::DCCM_BYTES as usize;
    if bytes[dccm_start..dccm_end].iter().any(|&b| b != 0) {
        return Err(
            "its data-memory part is not all zero (the runtime's canary word must start at zero)"
                .into(),
        );
    }
    let hbm = &bytes[dccm_end..];
    let mirror = &hbm[fw::HBM_MIRROR_HDR_OFF..fw::HBM_MIRROR_HDR_OFF + fw::CONTAINER_HDR_BYTES];
    if mirror != &bytes[..fw::CONTAINER_HDR_BYTES] {
        return Err(format!(
            "HBM header mirror at +{:#x} does not match the container header",
            fw::HBM_MIRROR_HDR_OFF
        ));
    }
    let reset_vec = u32::from_le_bytes([hbm[0], hbm[1], hbm[2], hbm[3]]);
    if !(fw::HBM_CODE_BASE..fw::HBM_CODE_END).contains(&reset_vec) || (reset_vec & 1) != 0 {
        return Err(format!(
            "reset vector {reset_vec:#x} must be an even address in [{:#x}, {:#x})",
            fw::HBM_CODE_BASE,
            fw::HBM_CODE_END
        ));
    }
    let magic_le = fw::MAGIC.to_le_bytes();
    let magic_limm = fw::MAGIC_ARC_LIMM.to_le_bytes();
    let has_magic = hbm.windows(4).any(|w| w == magic_le || w == magic_limm);
    if !has_magic {
        return Err("it does not carry the G2M1 magic of G2CF_MME_INDIRECT_V1 firmware".into());
    }
    let digest = crate::synapse::recipe_cache::sha256_hex(bytes);
    // TODO(rusty-bends-overhaul): A tagged V2 image must match the complete measured binary.
    // V1 leaves this IVT-to-text gap zero. The digest covers the V2 and optional compact tags
    // (G2M2, capabilities and both strides), including corruption of the tag itself.
    if hbm[0x80..0xa0] != [0; 32] && pinned_caps(&digest).is_none() {
        return Err(format!("unrecognized G2M2 firmware SHA-256 {digest}"));
    }
    Ok(digest)
}

/// The three RFC 6902 patch operations switching the MME compute cluster to `eng_g2cf_mme`.
pub fn firmware_ops() -> Vec<JsonValue> {
    scal_fw::cluster_firmware_ops(CLUSTER_PATH, CLUSTER_NAME, STOCK_IMAGE, fw::IMAGE_NAME)
}

/// Composes our MME cluster patch onto any existing `SCAL_CFG_OVERRIDE_PATH` JSON array (such as
/// HBM pool tuning or `--nic-firmware`'s NIC cluster patch). Refuses conflicting edits on
/// `/gaudi2/cores/engine_clusters/1` (direct, descendant, ancestor, or `from`).
pub fn compose_patch(existing: Option<&str>) -> Result<String, String> {
    scal_fw::compose_cluster_patch(
        existing,
        CLUSTER_PATH,
        CLUSTER_NAME,
        STOCK_IMAGE,
        fw::IMAGE_NAME,
        "MME cores'",
    )
}

/// Prepends `dir` ahead of any existing `;`-delimited `HABANA_SCAL_BIN_PATH`.
pub fn bin_path(dir: &Path, previous: Option<&str>) -> String {
    scal_fw::bin_path(dir, previous)
}

/// Validates and stages `image` for the MME Engine ARC cluster before `libSynapse.so` loads.
///
/// # Safety
/// Mutates `SCAL_CFG_OVERRIDE_PATH` and `HABANA_SCAL_BIN_PATH` in the process environment.
/// Caller must ensure no other threads are running (call from single-threaded startup before
/// `libSynapse.so` loads, and after `nic::start::prepare` when both flags are given).
pub unsafe fn prepare(image: &Path) -> Result<&'static Started, String> {
    // SAFETY: identical startup requirements, with the default V1 routing policy.
    unsafe { prepare_with_buckets(image, false) }
}

/// Stages the same firmware and requests experimental V2 routing for eligible decode steps.
///
/// # Safety
/// Same single-threaded startup requirements as [`prepare`].
pub unsafe fn prepare_with_buckets(image: &Path, buckets_requested: bool) -> Result<&'static Started, String> {
    if std::env::var_os("HABANA_SCAL_DEBUG_BIN_PATH").is_some() {
        return Err(format!("{FLAG}: unset HABANA_SCAL_DEBUG_BIN_PATH before staging firmware"));
    }
    let bytes = std::fs::read(image).map_err(|e| format!("{FLAG}: read {}: {e}", image.display()))?;
    let checked = checked_digest(&bytes);
    let decision = v::mme_start(checked.is_ok());
    if !v::mme_started(decision) {
        return Err(format!(
            "{FLAG}: {} is not usable: {}",
            image.display(),
            checked.err().unwrap_or_else(|| "invalid image".into())
        ));
    }
    let sha256 = checked?;
    let root = std::env::temp_dir();
    scal_fw::sweep(&root, "gaudium-mme-");
    let dir = scal_fw::private_dir(&root, "gaudium-mme-", FLAG)?;
    let stock = std::env::var(STOCK_ENV)
        .ok()
        .filter(|s| !s.is_empty())
        .map_or_else(|| PathBuf::from(STOCK_DIR), PathBuf::from);
    let our_file = format!("{}.bin", fw::IMAGE_NAME);
    let linked = scal_fw::link_stock_images(&stock, &dir, &our_file)
        .map_err(|e| format!("{FLAG}: {e}"))?;
    scal_fw::write_new(&dir.join(&our_file), &bytes)
        .map_err(|e| format!("{FLAG}: copy the image: {e}"))?;

    let previous = std::env::var(OVERRIDE_ENV).ok().filter(|s| !s.is_empty());
    let existing = match &previous {
        None => None,
        Some(p) => Some(
            std::fs::read_to_string(p)
                .map_err(|e| format!("{FLAG}: read {OVERRIDE_ENV}={p}: {e}"))?,
        ),
    };
    let merged = compose_patch(existing.as_deref()).map_err(|e| {
        format!(
            "{FLAG}: {OVERRIDE_ENV}={} cannot be merged: {e}",
            previous.as_deref().unwrap_or("")
        )
    })?;
    let patch = dir.join("scal_override.json");
    scal_fw::write_new(&patch, merged.as_bytes())
        .map_err(|e| format!("{FLAG}: write {}: {e}", patch.display()))?;
    let bins = bin_path(&dir, std::env::var(BIN_PATH_ENV).ok().as_deref());
    let previous_env = [OVERRIDE_ENV, BIN_PATH_ENV].map(|k| (k, std::env::var_os(k)));
    // SAFETY: called from `main` while single-threaded, before `libSynapse.so` loads.
    unsafe {
        std::env::set_var(OVERRIDE_ENV, &patch);
        std::env::set_var(BIN_PATH_ENV, bins);
    }
    eprintln!(
        "[gaudium] MME firmware ({FLAG}): {} (sha256 {}, ABI v{}) for the {CLUSTER_NAME} cluster; {linked} stock images linked beside it",
        image.display(),
        &sha256[..16],
        fw::ABI_VERSION
    );
    match &previous {
        Some(p) => eprintln!(
            "[gaudium] {FLAG}: {OVERRIDE_ENV} = the operations of {p}, then the MME cluster's image name"
        ),
        None => eprintln!("[gaudium] {FLAG}: {OVERRIDE_ENV} = the MME cluster's image name"),
    }
    if buckets_requested && pinned_caps(&sha256).is_none() {
        eprintln!("[gaudium] --mme-buckets-v2: V1 image, retaining V1 routing");
    }
    let _ = STARTED.set(Started {
        buckets_requested,
        image: image.to_path_buf(),
        sha256,
        dir,
        patch,
        previous_env,
    });
    Ok(STARTED.get().expect("just set"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn valid_image() -> Vec<u8> {
        let mut b = vec![0u8; fw::IMAGE_BYTES as usize];
        for (i, w) in fw::IMAGE_HEADER.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let hbm = fw::CONTAINER_HDR_BYTES + fw::DCCM_BYTES as usize;
        b[hbm..hbm + 4].copy_from_slice(&0x4000_0100u32.to_le_bytes());
        b[hbm + 0x200..hbm + 0x204].copy_from_slice(&fw::MAGIC_ARC_LIMM.to_le_bytes());
        let hdr_copy = b[..fw::CONTAINER_HDR_BYTES].to_vec();
        let mirror = hbm + fw::HBM_MIRROR_HDR_OFF;
        b[mirror..mirror + fw::CONTAINER_HDR_BYTES].copy_from_slice(&hdr_copy);
        b
    }

    #[test]
    fn valid_mme_image_is_accepted_and_invalid_ones_refused() {
        let good = valid_image();
        assert_eq!(check_image(&good), Ok(()));
        assert!(check_image(&good[..good.len() - 1]).unwrap_err().contains("bytes"));

        let mut bad_hdr = good.clone();
        bad_hdr[0] ^= 1;
        assert!(check_image(&bad_hdr).unwrap_err().contains("header word 0"));

        let mut bad_dccm = good.clone();
        bad_dccm[0x2c] = 1;
        assert!(check_image(&bad_dccm).unwrap_err().contains("canary"));

        let hbm = fw::CONTAINER_HDR_BYTES + fw::DCCM_BYTES as usize;
        let mut bad_mirror = good.clone();
        bad_mirror[hbm + fw::HBM_MIRROR_HDR_OFF] ^= 0xFF;
        assert!(check_image(&bad_mirror).unwrap_err().contains("mirror"));

        let mut bad_rst_oob = good.clone();
        bad_rst_oob[hbm..hbm + 4].copy_from_slice(&0x8000_0000u32.to_le_bytes());
        assert!(check_image(&bad_rst_oob).unwrap_err().contains("reset vector"));

        let mut bad_rst_odd = good.clone();
        bad_rst_odd[hbm..hbm + 4].copy_from_slice(&0x4000_0101u32.to_le_bytes());
        assert!(check_image(&bad_rst_odd).unwrap_err().contains("even"));

        let mut stock_like = good;
        stock_like[hbm + 0x200..hbm + 0x204].fill(0);
        assert!(check_image(&stock_like).unwrap_err().contains("G2M1"));
    }

    #[test]
    fn pin_selects_one_live_contract_and_rejects_partial_or_unknown_digests() {
        let mut seen = std::collections::HashSet::new();
        for ((pin, _), expected) in V2_PINS.into_iter().zip([0xff, 0xff, 0x1ff, 0x1ff, 0x7ff]) {
            assert_eq!(pin.len(), 64);
            assert!(seen.insert(pin));
            assert_eq!(pinned_caps(pin), Some(expected));
            assert_eq!(pinned_caps(&pin[..63]), None);
            assert_eq!(pinned_caps(&format!("{pin}0")), None);
        }
        assert_eq!(pinned_caps(&"0".repeat(64)), None);
    }

    #[test]
    fn a_v2_tag_alone_cannot_authenticate_the_container() {
        let mut image = valid_image();
        let tag = fw::CONTAINER_HDR_BYTES + fw::DCCM_BYTES as usize + 0x80;
        image[tag..tag + 16].copy_from_slice(b"G2M2\xff\0\0\0\x40\0\0\0\x20\0\0\0");
        assert!(check_image(&image).unwrap_err().contains("SHA-256"));
        image[tag] ^= 1;
        assert!(check_image(&image).unwrap_err().contains("SHA-256"));
        image[tag..tag+16].fill(0);
        image[tag+16..tag+20].copy_from_slice(b"G2MC");
        assert!(check_image(&image).unwrap_err().contains("SHA-256"));
    }

    #[test]
    fn take_flag_parses_only_front_position() {
        let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut a = v(&["gaudium", FLAG, "eng_g2cf_mme.bin", "--serve"]);
        assert_eq!(take_flag(&mut a), Ok(Some(PathBuf::from("eng_g2cf_mme.bin"))));
        assert_eq!(a, v(&["gaudium", "--serve"]));

        let mut later = v(&["gaudium", "--generate", "--prompt", FLAG]);
        assert_eq!(take_flag(&mut later), Ok(None));
        assert_eq!(later.len(), 4);

        assert!(take_flag(&mut v(&["gaudium", FLAG])).is_err());
        assert!(take_flag(&mut v(&["gaudium", FLAG, "--serve"])).is_err());
    }

    #[test]
    fn composes_cleanly_with_existing_hbm_and_nic_patches() {
        let nic_merged = crate::nic::start::compose_patch(Some(
            r#"[{"op":"test","path":"/gaudi2/memory/control_cores_memory_pools/3/name","value":"hbm_binary"},
                {"op":"replace","path":"/gaudi2/memory/control_cores_memory_pools/3/size","value":20}]"#,
        ))
        .unwrap();
        let both = parse_json(&compose_patch(Some(&nic_merged)).unwrap()).unwrap();
        let ops = both.as_array().unwrap();
        assert_eq!(ops.len(), 8);
        assert_eq!(
            ops[4].get("path").and_then(JsonValue::as_str),
            Some("/gaudi2/cores/engine_clusters/6/binary_name")
        );
        assert_eq!(
            ops[7].get("path").and_then(JsonValue::as_str),
            Some("/gaudi2/cores/engine_clusters/1/binary_name")
        );
        assert_eq!(
            ops[7].get("value").and_then(JsonValue::as_str),
            Some(fw::IMAGE_NAME)
        );
        let kinds: Vec<&str> = ops[5..]
            .iter()
            .map(|o| o.get("op").and_then(JsonValue::as_str).unwrap())
            .collect();
        assert_eq!(kinds, ["test", "test", "replace"]);
    }

    #[test]
    fn conflicting_mme_cluster_patch_is_refused() {
        let conflict = r#"[{"op":"replace","path":"/gaudi2/cores/engine_clusters/1/binary_name","value":"other"}]"#;
        assert!(compose_patch(Some(conflict)).unwrap_err().contains("already changes"));
        let ancestor = r#"[{"op":"replace","path":"/gaudi2/cores/engine_clusters","value":[]}]"#;
        assert!(compose_patch(Some(ancestor)).unwrap_err().contains("already changes"));
        let move_from = r#"[{"op":"move","from":"/gaudi2/cores/engine_clusters/1/binary_name","path":"/x"}]"#;
        assert!(compose_patch(Some(move_from)).unwrap_err().contains("from"));
        assert!(compose_patch(Some("{\"op\":\"test\"}")).unwrap_err().contains("array"));
    }

    #[test]
    fn bin_path_prepends_ahead_of_nic_and_previous() {
        let mme = Path::new("/tmp/mme");
        let nic = Path::new("/tmp/nic");
        let after_nic = crate::nic::start::bin_path(nic, Some("/opt/fw"));
        assert_eq!(bin_path(mme, Some(&after_nic)), "/tmp/mme;/tmp/nic;/opt/fw");
        assert_eq!(bin_path(mme, None), "/tmp/mme");
    }
}

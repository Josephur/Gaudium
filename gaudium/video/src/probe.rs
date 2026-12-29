//! Non-exclusive questions to the driver about this process's Gaudi 2 card, and which card that is.
//!
//! Queries `DRM_IOCTL_HL_INFO` on the card's non-exclusive control device node, so we never acquire
//! or disturb an active compute context. A machine may have several cards: [`control_node`] says
//! which one is meant, and it never guesses.

use gaudium_base::card_node::{self, Readers};
use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::mem::{offset_of, size_of};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

pub use gaudium_base::card_node::{card_number, ACCEL_INDEX_ENV, CARD_CONTROL_ENV};
pub(super) use gaudium_base::card_node::{control_beside as control_beside_in_rust, control_number as number_of_in_rust};

/// The readers of this crate, for the choice in [`gaudium_base::card_node`].
const READERS: Readers = Readers { index: parse_card_index, control_beside, number_of };

/// The control node of the card this process has open; before it opens one, the node that
/// `GAUDIUM_CARD_CONTROL` names or whose number `GAUDI_CARD_ACCEL_INDEX` is, or the only one of this
/// machine. `Ok(None)`: no card is here.
/// An error says why it is not known which of several cards is meant.
pub fn control_node() -> Result<Option<PathBuf>, String> {
    card_node::control_node(&READERS)
}

/// The control node of the card that descriptor `fd` of this process has open, for a process with several.
pub fn control_node_of_fd(fd: std::os::fd::RawFd) -> Result<PathBuf, String> {
    let target = gaudium_base::card_meter::target("self", fd).ok_or_else(|| format!("descriptor {fd} is not open"))?;
    control_beside(&target).ok_or_else(|| format!("descriptor {fd} is {target}, not a card"))
}

/// The control node that the environment names: `node`, else that of the card with this `number`.
#[cfg(test)]
pub(super) fn name_of(node: Option<String>, number: Option<String>) -> Option<String> {
    card_node::name_of(node, number, &READERS)
}

#[cfg_attr(feature = "rattle", track_caller)]
fn parse_card_index(s: &str) -> Option<u32> {
    let trimmed = if s.is_ascii() { s } else { s.trim() };
    #[cfg(feature = "rattle")]
    return super::container_rattle::parse_card_index(trimmed, || trimmed.trim().parse::<u32>().ok());
    #[cfg(not(feature = "rattle"))]
    trimmed.trim().parse::<u32>().ok()
}

/// `/dev/accel/accel5` -> `/dev/accel/accel_controlD5`.
#[cfg_attr(feature = "rattle", track_caller)]
pub(super) fn control_beside(card: &str) -> Option<PathBuf> {
    #[cfg(feature = "rattle")]
    return super::container_rattle::control_beside(card, || control_beside_in_rust(card));
    #[cfg(not(feature = "rattle"))]
    control_beside_in_rust(card)
}

#[cfg_attr(feature = "rattle", track_caller)]
pub(super) fn number_of(control: &Path) -> Option<u32> {
    let file_name = control.file_name()?.to_str()?;
    #[cfg(feature = "rattle")]
    return super::container_rattle::control_number(file_name, || number_of_in_rust(file_name));
    #[cfg(not(feature = "rattle"))]
    number_of_in_rust(file_name)
}

/// `_IOWR('d', 0x40, struct hl_info_args)` where `sizeof(struct hl_info_args) == 24`.
const DRM_IOCTL_HL_INFO: c_ulong = 0xc018_6440;
const HL_INFO_HW_IP_INFO: u32 = 0;
const HL_INFO_DRAM_USAGE: u32 = 2;

const O_RDONLY: c_int = 0;
const O_CLOEXEC: c_int = 0x80000;

#[repr(C)]
struct HlInfoArgs {
    return_pointer: u64,
    return_size: u32,
    op: u32,
    arg: u32,
    pad: u32,
}

/// Verified C ABI projection of `struct hl_info_hw_ip_info` (304 bytes).
#[repr(C)]
struct HlInfoHwIpInfo {
    _head: [u8; 16],
    dram_size: u64,
    _mid1: [u8; 8],
    device_id: u32,
    _module_id: u32,
    decoder_enabled_mask: u32,
    _mid2: [u8; 156],
    card_name: [u8; 64],
    _tail1: [u8; 13],
    revision_id: u8,
    _pad_rev: [u8; 2],
    rotator_enabled_mask: u32,
    _tail2: [u8; 20],
}

/// `struct hl_info_dram_usage`.
#[repr(C)]
#[derive(Default)]
struct HlInfoDramUsage {
    dram_free_mem: u64,
    ctx_dram_mem: u64,
}

const _: () = {
    assert!(size_of::<HlInfoDramUsage>() == 16);
    assert!(size_of::<HlInfoArgs>() == 24);
    assert!(offset_of!(HlInfoArgs, return_pointer) == 0);
    assert!(offset_of!(HlInfoArgs, return_size) == 8);
    assert!(offset_of!(HlInfoArgs, op) == 12);
    assert!(size_of::<HlInfoHwIpInfo>() == 304);
    assert!(offset_of!(HlInfoHwIpInfo, dram_size) == 16);
    assert!(offset_of!(HlInfoHwIpInfo, device_id) == 32);
    assert!(offset_of!(HlInfoHwIpInfo, decoder_enabled_mask) == 40);
    assert!(offset_of!(HlInfoHwIpInfo, card_name) == 200);
    assert!(offset_of!(HlInfoHwIpInfo, revision_id) == 277);
    assert!(offset_of!(HlInfoHwIpInfo, rotator_enabled_mask) == 280);
};

unsafe extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

struct ControlFd(c_int);

impl Drop for ControlFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: closes the fd opened in `probe_hw_media_at`.
            unsafe {
                close(self.0);
            }
        }
    }
}

/// Hardware media capabilities discovered from `HL_INFO_HW_IP_INFO`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HwMediaProbe {
    pub card_name: String,
    pub device_id: u32,
    pub revision_id: u8,
    pub dram_size_bytes: u64,
    /// Bitmask of fused-on hardware video decoders (e.g. `0x1ff` on HL-225 = 9/10 active).
    pub decoder_enabled_mask: u32,
    /// Bitmask of fused-on rotator engines (e.g. `0x3` on HL-225 = 2/2 active).
    pub rotator_enabled_mask: u32,
}

impl HwMediaProbe {
    /// Count of active hardware VDEC engines (`decoder_enabled_mask.count_ones()`).
    pub fn active_decoders(&self) -> u32 {
        self.decoder_enabled_mask.count_ones()
    }

    /// Count of active hardware rotator engines (`rotator_enabled_mask.count_ones()`).
    pub fn active_rotators(&self) -> u32 {
        self.rotator_enabled_mask.count_ones()
    }

    /// Indices of active hardware VDEC engines in ascending order.
    pub fn active_decoder_indices(&self) -> Vec<u8> {
        (0..32u8)
            .filter(|&bit| (self.decoder_enabled_mask & (1u32 << bit)) != 0)
            .collect()
    }
}

/// Non-exclusively queries this process's card ([`control_node`]) for its size and its VDEC/rotator masks.
///
/// Returns `Ok(None)` cleanly on hosts without an HPU device or driver, an error where it is not known
/// which of several cards is meant.
pub fn probe_hw_media() -> Result<Option<HwMediaProbe>, String> {
    Ok(control_node()?.and_then(|n| probe_hw_media_at(&n)))
}

/// The HBM the driver states for this process's card, as [`probe_hw_media`].
pub fn card_hbm() -> Result<Option<u64>, String> {
    Ok(probe_hw_media()?.map(|p| p.dram_size_bytes).filter(|&n| n > 0))
}

/// One `DRM_IOCTL_HL_INFO` query of `op` on a control node, filling `out`. `None` when the node
/// is missing or the driver refuses the query.
fn info_at<T>(path: &Path, op: u32, out: &mut T) -> Option<()> {
    // SAFETY: `out` is a repr(C) buffer of `size_of::<T>()` bytes that this call alone uses.
    unsafe { info_into(path, op, (out as *mut T).cast(), u32::try_from(size_of::<T>()).ok()?) }
}

/// [`info_at`] for the buffer of any answer. C's variadic functions are called here and not in a generic
/// function, with the types that C reads: the flags an `int`, the request an `unsigned long`, then a pointer.
///
/// # Safety
/// `out` is valid for writes of `size` bytes.
unsafe fn info_into(path: &Path, op: u32, out: *mut c_void, size: u32) -> Option<()> {
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: NUL-terminated path opened read-only on non-exclusive control device node.
    let raw_fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC) };
    if raw_fd < 0 {
        return None;
    }
    let fd = ControlFd(raw_fd);
    let mut args = HlInfoArgs { return_pointer: out as u64, return_size: size, op, arg: 0, pad: 0 };
    // SAFETY: `fd.0` is valid, `args` points to initialized `HlInfoArgs` and to `out`, a
    // repr(C) buffer of `return_size` bytes.
    let rc = unsafe { ioctl(fd.0, DRM_IOCTL_HL_INFO, (&mut args as *mut HlInfoArgs) as *mut c_void) };
    (rc >= 0).then_some(())
}

/// The driver's device-memory account, read on the control node without opening a compute
/// context (`HL_INFO_DRAM_USAGE`; the driver answers it on the control node in any device state).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DramUsage {
    /// HBM no process has allocated: the stated size less the driver's reserve and every
    /// allocation on the device.
    pub free_bytes: u64,
}

/// Reads [`DramUsage`] from an accel control device path.
pub fn dram_usage_at(path: &Path) -> Option<DramUsage> {
    let mut u = HlInfoDramUsage::default();
    info_at(path, HL_INFO_DRAM_USAGE, &mut u)?;
    Some(DramUsage { free_bytes: u.dram_free_mem })
}

/// Non-exclusively queries an accel control device path for `HL_INFO_HW_IP_INFO`.
pub fn probe_hw_media_at(path: &Path) -> Option<HwMediaProbe> {
    // SAFETY: an all-zero `HlInfoHwIpInfo` is a valid value (integers and byte arrays only).
    let mut info: HlInfoHwIpInfo = unsafe { std::mem::zeroed() };
    info_at(path, HL_INFO_HW_IP_INFO, &mut info)?;

    let name_len = info
        .card_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(info.card_name.len());
    let card_name = String::from_utf8_lossy(&info.card_name[..name_len])
        .trim()
        .to_string();

    Some(HwMediaProbe {
        card_name,
        device_id: info.device_id,
        revision_id: info.revision_id,
        dram_size_bytes: info.dram_size,
        decoder_enabled_mask: info.decoder_enabled_mask,
        rotator_enabled_mask: info.rotator_enabled_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node_of(open: Vec<String>, named: Option<&str>, nodes: &Path) -> Result<Option<PathBuf>, String> {
        card_node::node_of(open, named, nodes, &READERS)
    }

    #[test]
    fn missing_control_node_returns_none_cleanly() {
        assert!(probe_hw_media_at(Path::new("/nonexistent/accel_controlD999")).is_none());
    }

    /// A made-up folder of the driver's nodes, with cards of these numbers.
    fn nodes(name: &str, cards: &[u32]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-nodes-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for n in cards {
            for node in [format!("accel{n}"), format!("accel_controlD{n}")] {
                std::fs::write(d.join(node), "").unwrap();
            }
        }
        d
    }

    #[test]
    fn the_only_card_needs_no_name_and_several_do() {
        let (none, one, other, three) = (nodes("none", &[]), nodes("one", &[0]), nodes("other", &[6]), nodes("three", &[0, 2, 11]));
        assert_eq!(node_of(vec![], None, &none), Ok(None));
        assert_eq!(node_of(vec![], None, &none.join("missing")), Ok(None));
        assert_eq!(node_of(vec![], None, &one), Ok(Some(one.join("accel_controlD0"))));
        assert_eq!(node_of(vec![], None, &other), Ok(Some(other.join("accel_controlD6"))));
        let why = node_of(vec![], None, &three).unwrap_err();
        assert!(why.contains("3 cards") && why.contains("accel_controlD11") && why.contains(CARD_CONTROL_ENV), "{why}");
        let named = three.join("accel_controlD2");
        assert_eq!(node_of(vec![], named.to_str(), &three), Ok(Some(named)));
        for d in [none, one, other, three] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }

    #[test]
    fn a_control_node_or_a_number_names_the_card() {
        let name = |node: Option<&str>, number: Option<&str>| name_of(node.map(String::from), number.map(String::from));
        for (number, n) in [("0", 0), ("6", 6), (" 4\n", 4)] {
            assert_eq!(name(None, Some(number)), Some(format!("/dev/accel/accel_controlD{n}")));
            assert_eq!(name(Some("scan:/tmp/x"), Some(number)), name(Some(""), Some(number)));
            assert_eq!(name(Some("/dev/accel/accel_controlD3"), Some(number)).as_deref(), Some("/dev/accel/accel_controlD3"));
        }
        for number in [None, Some(""), Some("../accel1"), Some("-1")] {
            assert_eq!(name(None, number), None, "{number:?} names no card, least of all card 0");
        }
    }

    #[test]
    fn the_open_card_is_asked_and_no_other() {
        let three = nodes("open", &[0, 2, 11]);
        let card = |n: u32| three.join(format!("accel{n}")).to_str().unwrap().to_string();
        // (the names the driver gives, as /proc shows them)
        let open = |n: u32| format!("/dev/accel/accel{n}");
        let control = |n: u32| PathBuf::from(format!("/dev/accel/accel_controlD{n}"));
        assert_eq!(node_of(vec![open(11)], None, &three), Ok(Some(control(11))));
        assert_eq!(node_of(vec![open(2), open(2)], control(2).to_str(), &three), Ok(Some(control(2))), "one card through two descriptors");
        let why = node_of(vec![open(0)], control(2).to_str(), &three).unwrap_err();
        assert!(why.contains("accel0 open") && why.contains("accel_controlD2"), "{why}");
        for named in [None, control(0).to_str()] {
            assert!(node_of(vec![open(0), open(2)], named, &three).unwrap_err().contains("2 cards open"));
        }
        assert!(node_of(vec![card(2)], None, &three).is_err(), "a file elsewhere is no card");
        assert_eq!((control_beside("/dev/hl3"), control_beside("/dev/accel/accel_controlD3")), (Some("/dev/hl_controlD3".into()), None));
        assert_eq!((number_of(&control(11)), number_of(Path::new("/dev/accel/accel11"))), (Some(11), None));
        std::fs::remove_dir_all(three).unwrap();
    }

    #[test]
    fn a_descriptor_that_is_no_card_has_no_control_node() {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open("/dev/null").unwrap();
        assert!(control_node_of_fd(f.as_raw_fd()).unwrap_err().contains("not a card"));
        assert!(control_node_of_fd(-1).is_err());
    }

    /// Opens the cards that `GAUDIUM_TEST_CARDS` names (`/dev/accel/accel2,...`) one after the other in this
    /// process. Needs those cards alone, so it runs only when asked for by name, inside a card job.
    #[test]
    #[ignore = "opens the cards named in GAUDIUM_TEST_CARDS"]
    fn every_open_card_answers_for_itself() {
        use std::os::fd::AsRawFd;
        let names = std::env::var("GAUDIUM_TEST_CARDS").expect("GAUDIUM_TEST_CARDS");
        let module = |node: &Path| {
            // SAFETY: as in `probe_hw_media_at`.
            let mut info: HlInfoHwIpInfo = unsafe { std::mem::zeroed() };
            info_at(node, HL_INFO_HW_IP_INFO, &mut info).map(|()| info._module_id)
        };
        let mut open = Vec::new();
        for name in names.split(',') {
            let f = std::fs::OpenOptions::new().read(true).write(true).open(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            let node = control_node_of_fd(f.as_raw_fd()).unwrap();
            println!("{name}: {} module {:?} free {:?}, one card meant: {:?}", node.display(), module(&node), dram_usage_at(&node), control_node());
            assert_eq!(control_beside(name), Some(node.clone()));
            assert_eq!(control_node().is_ok(), open.is_empty(), "with several cards open none may be guessed");
            open.push((f, module(&node).expect("the card's own node answers")));
        }
        let mut modules: Vec<u32> = open.iter().map(|o| o.1).collect();
        modules.sort_unstable();
        modules.dedup();
        assert_eq!(modules.len(), open.len(), "each answer came from another card");
    }

    #[test]
    fn mask_helpers_decode_active_engines_without_hardcoding_ten() {
        let probe = HwMediaProbe {
            card_name: "HL225".to_string(),
            device_id: 0x1020,
            revision_id: 1,
            dram_size_bytes: 102_273_908_736,
            decoder_enabled_mask: 0x1ff,
            rotator_enabled_mask: 0x3,
        };
        assert_eq!(probe.active_decoders(), 9);
        assert_eq!(probe.active_rotators(), 2);
        assert_eq!(probe.active_decoder_indices(), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);

        let zero = HwMediaProbe {
            decoder_enabled_mask: 0,
            rotator_enabled_mask: 0,
            ..probe
        };
        assert_eq!(zero.active_decoders(), 0);
        assert_eq!(zero.active_rotators(), 0);
        assert!(zero.active_decoder_indices().is_empty());
    }

    #[test]
    fn dram_usage_reads_the_control_node_if_device_present() {
        assert!(dram_usage_at(Path::new("/nonexistent/accel_controlD999")).is_none());
        let node = control_node().ok().flatten();
        if let Some((u, p)) = node.and_then(|n| Some((dram_usage_at(&n)?, probe_hw_media_at(&n)?))) {
            println!("control node dram usage: free={} of {}", u.free_bytes, p.dram_size_bytes);
            assert!(u.free_bytes <= p.dram_size_bytes);
        }
    }

    #[test]
    fn control_node_probe_succeeds_if_device_present() {
        if let Ok(Some(p)) = probe_hw_media() {
            println!(
                "control node probe: card={} devid=0x{:x} rev={} dec_mask=0x{:x} ({}) rot_mask=0x{:x} ({}) dram={}",
                p.card_name,
                p.device_id,
                p.revision_id,
                p.decoder_enabled_mask,
                p.active_decoders(),
                p.rotator_enabled_mask,
                p.active_rotators(),
                p.dram_size_bytes
            );
            assert!(p.dram_size_bytes > 0);
        }
    }
}

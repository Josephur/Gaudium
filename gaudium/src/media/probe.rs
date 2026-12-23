//! Non-exclusive Gaudi 2 media capability probe via `/dev/accel/accel_controlD0`.
//!
//! Queries `DRM_IOCTL_HL_INFO(HL_INFO_HW_IP_INFO)` on the non-exclusive control device node so
//! we never acquire or disturb an active compute context on `/dev/accel/accel0`.

use std::ffi::{c_char, c_int, c_ulong, c_void};
use std::mem::{offset_of, size_of};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Non-exclusive HabanaLabs control device path.
pub const ACCEL_CONTROL_PATH: &str = "/dev/accel/accel_controlD0";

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

/// Non-exclusively queries `/dev/accel/accel_controlD0` for VDEC/rotator hardware masks.
///
/// Returns `None` cleanly on hosts without an HPU device or driver.
pub fn probe_hw_media() -> Option<HwMediaProbe> {
    probe_hw_media_at(Path::new(ACCEL_CONTROL_PATH))
}

/// One `DRM_IOCTL_HL_INFO` query of `op` on a control node, filling `out`. `None` when the node
/// is missing or the driver refuses the query.
fn info_at<T>(path: &Path, op: u32, out: &mut T) -> Option<()> {
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: NUL-terminated path opened read-only on non-exclusive control device node.
    let raw_fd = unsafe { open(c_path.as_ptr(), O_RDONLY | O_CLOEXEC) };
    if raw_fd < 0 {
        return None;
    }
    let fd = ControlFd(raw_fd);
    let mut args = HlInfoArgs {
        return_pointer: (out as *mut T) as u64,
        return_size: u32::try_from(size_of::<T>()).ok()?,
        op,
        arg: 0,
        pad: 0,
    };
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

/// Reads [`DramUsage`] from `/dev/accel/accel_controlD0`; `None` without a device or driver.
pub fn dram_usage() -> Option<DramUsage> {
    dram_usage_at(Path::new(ACCEL_CONTROL_PATH))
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

    #[test]
    fn missing_control_node_returns_none_cleanly() {
        assert!(probe_hw_media_at(Path::new("/nonexistent/accel_controlD999")).is_none());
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
        if let (Some(u), Some(p)) = (dram_usage(), probe_hw_media()) {
            println!("control node dram usage: free={} of {}", u.free_bytes, p.dram_size_bytes);
            assert!(u.free_bytes <= p.dram_size_bytes);
        }
    }

    #[test]
    fn control_node_probe_succeeds_if_device_present() {
        if let Some(p) = probe_hw_media() {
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

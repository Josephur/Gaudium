//! Dynamic `dlopen` loader for Intel Gaudi `libhvldec.so` + `libhl-thunk.so` HMMU mapper,
//! `HvldecDecoder` skeleton, JPEG SOF inspection, and `CpuImageDecoder` bridge.
//!
//! Because container / SDK installations vary and `--vdec cpu` / CI require zero link-time
//! dependency on media shared libraries, all symbols are resolved at runtime with graceful
//! CPU fallback when absent.

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::Arc;

use crate::core::vdec::VdecCodec;
use crate::media::{MediaCodec, MediaDecoder, MediaError, MediaFrame};
use crate::vision::decode::{decode_image, DecodeLimits};

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Candidate shared library locations checked for Gaudi 2 VDEC support.
pub const DEFAULT_HVLDEC_SEARCH_PATHS: &[&str] = &[
    "/opt/habanalabs/media/codec/lib/libhvldec.so",
    "/usr/lib/habanalabs/libhvldec.so",
    "libhvldec.so",
];

type OpaqueFn = unsafe extern "C" fn() -> c_int;

unsafe fn lookup_raw<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, String> {
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    let cname = CString::new(name).map_err(|_| format!("invalid C symbol name '{name}'"))?;
    // SAFETY: `handle` is an open `dlopen` handle and `cname` is NUL-terminated.
    let ptr = unsafe { dlsym(handle, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol '{name}'"));
    }
    // SAFETY: Caller specifies exact C function pointer ABI `T`.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

/// Dynamically resolved `libhvldec.so` C entrypoints (tier C ABI surface).
#[allow(dead_code)]
pub struct HvldecApi {
    handle: *mut c_void,
    library_path: String,
    dwl_init: OpaqueFn,
    dwl_malloc_linear: OpaqueFn,
    h264_open: OpaqueFn,
    h264_decode: OpaqueFn,
    h264_get_frame: OpaqueFn,
    h264_flush: OpaqueFn,
    h264_close: OpaqueFn,
    h264_consumed: OpaqueFn,
    h264_enable_mvc: OpaqueFn,
    h264_post_process: OpaqueFn,
    hevc_open: OpaqueFn,
    hevc_decode: OpaqueFn,
    hevc_get_frame: OpaqueFn,
    hevc_flush: OpaqueFn,
    hevc_close: OpaqueFn,
    hevc_consumed: OpaqueFn,
    vp9_open: OpaqueFn,
    vp9_decode: OpaqueFn,
    vp9_get_frame: OpaqueFn,
    vp9_flush: OpaqueFn,
    vp9_close: OpaqueFn,
    vp9_consumed: OpaqueFn,
    vp9_post_process: OpaqueFn,
    jpeg_open: OpaqueFn,
    jpeg_decode: OpaqueFn,
    jpeg_get_frame: OpaqueFn,
    jpeg_close: OpaqueFn,
    jpeg_consumed: OpaqueFn,
}

// SAFETY: `HvldecApi` only stores an immutable shared-library handle and function pointers.
unsafe impl Send for HvldecApi {}
unsafe impl Sync for HvldecApi {}

impl Drop for HvldecApi {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Matches `dlopen` handle opened in `load_from`.
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

impl std::fmt::Debug for HvldecApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvldecApi")
            .field("library_path", &self.library_path)
            .finish()
    }
}

impl HvldecApi {
    /// Attempts to load `libhvldec.so`, checking `GAUDIUM_VDEC_LIB` first, then standard
    /// HabanaLabs paths. Returns `None` cleanly when the library is not installed.
    pub fn load() -> Option<Self> {
        let mut candidates: Vec<String> = Vec::with_capacity(DEFAULT_HVLDEC_SEARCH_PATHS.len() + 1);
        if let Ok(env_path) = std::env::var("GAUDIUM_VDEC_LIB") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(trimmed.to_string());
            }
        }
        for &p in DEFAULT_HVLDEC_SEARCH_PATHS {
            candidates.push(p.to_string());
        }
        let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
        Self::load_from(&refs).ok()
    }

    /// Attempts to open the first valid `libhvldec.so` path in `candidates` and resolve all
    /// VDEC codec symbols.
    pub fn load_from(candidates: &[&str]) -> Result<Self, String> {
        let mut opened_handle = std::ptr::null_mut();
        let mut opened_path = String::new();

        for &candidate in candidates {
            let Ok(c_name) = CString::new(candidate) else {
                continue;
            };
            // SAFETY: Valid NUL-terminated library path and dlopen flags.
            let h = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            // Reassert Gaudium signal handlers in case the DSO constructor adjusted them.
            crate::signals::reassert();
            if !h.is_null() {
                opened_handle = h;
                opened_path = candidate.to_string();
                break;
            }
        }

        if opened_handle.is_null() {
            return Err("libhvldec.so not found in GAUDIUM_VDEC_LIB or default library paths".to_string());
        }

        let res = (|| -> Result<Self, String> {
            // SAFETY: Valid open handle and C function pointer signatures.
            unsafe {
                Ok(Self {
                    handle: opened_handle,
                    library_path: opened_path.clone(),
                    dwl_init: lookup_raw(opened_handle, "DWLInit")?,
                    dwl_malloc_linear: lookup_raw(opened_handle, "DWLMallocLinear")?,
                    h264_open: lookup_raw(opened_handle, "HvlH264DecoderOpen")?,
                    h264_decode: lookup_raw(opened_handle, "HvlH264DecoderDecode")?,
                    h264_get_frame: lookup_raw(opened_handle, "HvlH264DecoderGetFrame")?,
                    h264_flush: lookup_raw(opened_handle, "HvlH264DecoderFlush")?,
                    h264_close: lookup_raw(opened_handle, "HvlH264DecoderClose")?,
                    h264_consumed: lookup_raw(opened_handle, "HvlH264DecoderConsumed")?,
                    h264_enable_mvc: lookup_raw(opened_handle, "HvlH264DecoderEnableMvc")?,
                    h264_post_process: lookup_raw(opened_handle, "HvlH264DecoderPostProcessPicture")?,
                    hevc_open: lookup_raw(opened_handle, "HvlHevcDecoderOpen")?,
                    hevc_decode: lookup_raw(opened_handle, "HvlHevcDecoderDecode")?,
                    hevc_get_frame: lookup_raw(opened_handle, "HvlHevcDecoderGetFrame")?,
                    hevc_flush: lookup_raw(opened_handle, "HvlHevcDecoderFlush")?,
                    hevc_close: lookup_raw(opened_handle, "HvlHevcDecoderClose")?,
                    hevc_consumed: lookup_raw(opened_handle, "HvlHevcDecoderConsumed")?,
                    vp9_open: lookup_raw(opened_handle, "HvlVp9DecoderOpen")?,
                    vp9_decode: lookup_raw(opened_handle, "HvlVp9DecoderDecode")?,
                    vp9_get_frame: lookup_raw(opened_handle, "HvlVp9DecoderGetFrame")?,
                    vp9_flush: lookup_raw(opened_handle, "HvlVp9DecoderFlush")?,
                    vp9_close: lookup_raw(opened_handle, "HvlVp9DecoderClose")?,
                    vp9_consumed: lookup_raw(opened_handle, "HvlVp9DecoderConsumed")?,
                    vp9_post_process: lookup_raw(opened_handle, "HvlVp9DecoderPostProcessPicture")?,
                    jpeg_open: lookup_raw(opened_handle, "HvlJpegDecoderOpen")?,
                    jpeg_decode: lookup_raw(opened_handle, "HvlJpegDecoderDecode")?,
                    jpeg_get_frame: lookup_raw(opened_handle, "HvlJpegDecoderGetFrame")?,
                    jpeg_close: lookup_raw(opened_handle, "HvlJpegDecoderClose")?,
                    jpeg_consumed: lookup_raw(opened_handle, "HvlJpegDecoderConsumed")?,
                })
            }
        })();

        if res.is_err() {
            // SAFETY: Close partial handle if any symbol lookup failed.
            unsafe {
                dlclose(opened_handle);
            }
        }
        res
    }

    pub fn library_path(&self) -> &str {
        &self.library_path
    }
}

type HlthunkHostMapFn =
    unsafe extern "C" fn(fd: c_int, host_virt: *mut c_void, hint_addr: u64, size: u64) -> u64;
type HlthunkUnmapFn = unsafe extern "C" fn(fd: c_int, device_virt: u64) -> c_int;

/// Dynamic `libhl-thunk.so` host-RAM HMMU mapper (`hlthunk_host_memory_map` /
/// `hlthunk_memory_unmap`) so VDEC buffers in host RAM can be exposed cleanly in device VA space.
pub struct HlthunkHostMapper {
    handle: *mut c_void,
    map_fn: HlthunkHostMapFn,
    unmap_fn: HlthunkUnmapFn,
}

// SAFETY: Immutable DSO handle and thread-safe thunk entrypoints.
unsafe impl Send for HlthunkHostMapper {}
unsafe impl Sync for HlthunkHostMapper {}

impl Drop for HlthunkHostMapper {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Matches `dlopen` handle opened in `load`.
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

impl HlthunkHostMapper {
    /// Dynamically opens `libhl-thunk.so` if installed on the system.
    pub fn load() -> Option<Self> {
        for &name in &[
            "libhl-thunk.so",
            "libhl-thunk.so.1",
            "/usr/lib/habanalabs/libhl-thunk.so",
        ] {
            let Ok(c_name) = CString::new(name) else {
                continue;
            };
            // SAFETY: Valid NUL-terminated library name.
            let h = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            crate::signals::reassert();
            if h.is_null() {
                continue;
            }
            // SAFETY: Valid `hlthunk` function pointer types.
            let loaded = unsafe {
                (|| -> Result<Self, String> {
                    Ok(Self {
                        handle: h,
                        map_fn: lookup_raw(h, "hlthunk_host_memory_map")?,
                        unmap_fn: lookup_raw(h, "hlthunk_memory_unmap")?,
                    })
                })()
            };
            match loaded {
                Ok(m) => return Some(m),
                Err(_) => unsafe {
                    dlclose(h);
                },
            }
        }
        None
    }

    /// Maps `[host_virt, host_virt + size)` into the open device context `fd`'s HMMU VA space.
    ///
    /// # Safety
    /// Caller must provide an open Synapse/HabanaLabs compute device file descriptor `fd` and
    /// a valid host buffer pinned/mapped for at least `size` bytes.
    pub unsafe fn map_host_memory(
        &self,
        fd: c_int,
        host_virt: *mut c_void,
        size: u64,
    ) -> Result<u64, String> {
        if fd < 0 || host_virt.is_null() || size == 0 {
            return Err("invalid arguments to hlthunk_host_memory_map".to_string());
        }
        // SAFETY: Caller guarantees valid open `fd` and valid host buffer range.
        let va = unsafe { (self.map_fn)(fd, host_virt, 0, size) };
        if va == 0 || va == u64::MAX {
            return Err("hlthunk_host_memory_map failed".to_string());
        }
        Ok(va)
    }

    /// Unmaps a previously mapped `device_virt` address from `fd`.
    ///
    /// # Safety
    /// Caller must ensure `device_virt` came from `map_host_memory` on `fd` and is no longer
    /// referenced by any in-flight VDEC/HPU command.
    pub unsafe fn unmap_host_memory(&self, fd: c_int, device_va: u64) -> Result<(), String> {
        if fd < 0 || device_va == 0 {
            return Err("invalid arguments to hlthunk_memory_unmap".to_string());
        }
        // SAFETY: Caller guarantees active valid `fd` and previously mapped `device_va`.
        let rc = unsafe { (self.unmap_fn)(fd, device_va) };
        if rc != 0 {
            return Err(format!("hlthunk_memory_unmap failed with code {rc}"));
        }
        Ok(())
    }
}

/// Hardware Gaudi 2 VDEC decoder session skeleton backed by `libhvldec.so`.
#[derive(Debug)]
pub struct HvldecDecoder {
    api: Option<Arc<HvldecApi>>,
    codec: MediaCodec,
    flushed: bool,
}

impl HvldecDecoder {
    pub fn new(codec: MediaCodec, api: Option<Arc<HvldecApi>>) -> Result<Self, MediaError> {
        let Some(api) = api else {
            return Err(MediaError::BackendUnavailable(
                "libhvldec.so is not present in this runtime environment".to_string(),
            ));
        };
        Ok(Self {
            api: Some(api),
            codec,
            flushed: false,
        })
    }

    pub fn codec(&self) -> MediaCodec {
        self.codec
    }

    pub fn backend_path(&self) -> Option<&str> {
        self.api.as_ref().map(|a| a.library_path())
    }
}

impl MediaDecoder for HvldecDecoder {
    fn push_packet(&mut self, _packet: &[u8]) -> Result<(), MediaError> {
        if self.api.is_none() {
            return Err(MediaError::BackendUnavailable(
                "libhvldec.so backend not loaded".to_string(),
            ));
        }
        Err(MediaError::UnimplementedHwCall(format!(
            "Hvl{:?}DecoderDecode C ABI submission awaits live libhvldec.so card validation",
            self.codec
        )))
    }

    fn pull_frame(&mut self) -> Result<Option<MediaFrame>, MediaError> {
        if self.flushed {
            return Ok(None);
        }
        Err(MediaError::UnimplementedHwCall(format!(
            "Hvl{:?}DecoderGetFrame C ABI retrieval awaits live libhvldec.so card validation",
            self.codec
        )))
    }

    fn flush(&mut self) -> Result<(), MediaError> {
        self.flushed = true;
        Ok(())
    }
}

/// CPU still-image decoder bridging directly to [`crate::vision::decode::decode_image`]
/// so `vision/decode/*` behavior and exact pixel output remain 100% unchanged.
#[derive(Debug, Clone)]
pub struct CpuImageDecoder {
    limits: DecodeLimits,
}

impl CpuImageDecoder {
    pub fn new(limits: DecodeLimits) -> Self {
        Self { limits }
    }

    pub fn decode_still(&self, bytes: &[u8]) -> Result<MediaFrame, MediaError> {
        let rgb = decode_image(bytes, &self.limits).map_err(MediaError::Decode)?;
        let width = u32::try_from(rgb.width)
            .map_err(|_| MediaError::Decode("image width overflows u32".to_string()))?;
        let height = u32::try_from(rgb.height)
            .map_err(|_| MediaError::Decode("image height overflows u32".to_string()))?;
        MediaFrame::from_rgb8(width, height, rgb.data, 0)
    }
}

/// Inspects a JPEG bitstream header to classify baseline 8-bit (`VdecCodecJpegBaseline`) vs
/// extended/progressive/lossless/12-bit (`VdecCodecJpegOther`) alongside `(width, height)`.
///
/// Returns `None` when `bytes` does not start with JPEG SOI or lacks a valid SOF segment.
pub fn inspect_jpeg_for_vdec(bytes: &[u8]) -> Option<(VdecCodec, u64, u64)> {
    if bytes.get(0..2) != Some(&[0xFF, 0xD8]) {
        return None;
    }
    let mut pos = 2usize;
    while pos < bytes.len() {
        while *bytes.get(pos)? != 0xFF {
            pos += 1;
        }
        while *bytes.get(pos)? == 0xFF {
            pos += 1;
        }
        let marker = *bytes.get(pos)?;
        pos += 1;

        match marker {
            // Standalone markers with no length field (SOI, RST0..7, TEM)
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            // EOI / SOS end header scanning
            0xD9 | 0xDA => return None,
            _ => {}
        }

        let seg_len = usize::from(u16::from_be_bytes([*bytes.get(pos)?, *bytes.get(pos + 1)?]));
        if seg_len < 2 {
            return None;
        }
        let seg_end = pos.checked_add(seg_len)?;
        let payload = bytes.get(pos + 2..seg_end)?;

        // SOF markers: 0xC0..=0xCF except DHT (0xC4), JPG (0xC8), DAC (0xCC).
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if payload.len() < 5 {
                return None;
            }
            let precision = payload[0];
            let height = u16::from_be_bytes([payload[1], payload[2]]) as u64;
            let width = u16::from_be_bytes([payload[3], payload[4]]) as u64;
            let codec = if marker == 0xC0 && precision == 8 {
                VdecCodec::VdecCodecJpegBaseline
            } else {
                VdecCodec::VdecCodecJpegOther
            };
            return Some((codec, width, height));
        }
        pos = seg_end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_jpeg_with_sof(marker: u8, precision: u8, width: u16, height: u16) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8, 0xFF, marker, 0x00, 11, precision];
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0, 0xFF, 0xD9]);
        out
    }

    #[test]
    fn jpeg_sof_inspector_separates_baseline_from_progressive() {
        let baseline = minimal_jpeg_with_sof(0xC0, 8, 1920, 1080);
        assert_eq!(
            inspect_jpeg_for_vdec(&baseline),
            Some((VdecCodec::VdecCodecJpegBaseline, 1920, 1080))
        );

        let progressive = minimal_jpeg_with_sof(0xC2, 8, 800, 600);
        assert_eq!(
            inspect_jpeg_for_vdec(&progressive),
            Some((VdecCodec::VdecCodecJpegOther, 800, 600))
        );

        let ten_bit = minimal_jpeg_with_sof(0xC0, 12, 640, 480);
        assert_eq!(
            inspect_jpeg_for_vdec(&ten_bit),
            Some((VdecCodec::VdecCodecJpegOther, 640, 480))
        );

        assert_eq!(inspect_jpeg_for_vdec(b"not a jpeg"), None);
    }

    #[test]
    fn dlopen_missing_libhvldec_fails_gracefully_without_panicking() {
        let err = HvldecApi::load_from(&["/nonexistent/path/libhvldec.so"]).unwrap_err();
        assert!(err.contains("libhvldec.so"));
        let res = HvldecDecoder::new(MediaCodec::H264, None);
        assert!(matches!(res, Err(MediaError::BackendUnavailable(_))));
    }

    #[test]
    fn cpu_image_decoder_is_bit_exact_with_vision_decode_image() {
        // Minimal valid binary PPM image (3x2 pixels, exact with `vision::decode::decode_image`).
        let mut ppm = b"P6\n3 2\n255\n".to_vec();
        ppm.extend_from_slice(&[
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180,
        ]);

        let limits = DecodeLimits {
            max_pixels: 4096 * 4096,
        };
        let direct = decode_image(&ppm, &limits).unwrap();
        let via_media = CpuImageDecoder::new(limits).decode_still(&ppm).unwrap();

        assert_eq!(via_media.surface.width, direct.width as u32);
        assert_eq!(via_media.surface.height, direct.height as u32);
        assert_eq!(via_media.surface.backing.as_host_slice(), Some(direct.data.as_slice()));
    }
}

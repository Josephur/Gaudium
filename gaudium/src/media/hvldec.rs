//! Dynamic `dlopen` loader for Intel Gaudi `libhvldec.so` + `libhl-thunk.so` HMMU mapper,
//! live Gaudi 2 VDEC hardware decoders (`HvldecDecoder` for JPEG, H.264, and HEVC),
//! JPEG SOF inspection, and `CpuImageDecoder` bridge.
//!
//! Because container / SDK installations vary and `--vdec cpu` / CI require zero link-time
//! dependency on media shared libraries, all symbols are resolved at runtime with graceful
//! CPU fallback when absent.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CString};
use std::marker::PhantomData;
use std::sync::Arc;

use crate::core::vdec::VdecCodec;
use crate::media::{Colour, MediaCodec, MediaDecoder, MediaDirection, MediaError, MediaFrame, MediaSurface, PixelFormat};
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

// ---------------------------------------------------------------------------
// Binary-verified `libhvldec.so` C ABI constants & raw buffer wrappers
// ---------------------------------------------------------------------------

/// `DWL` internal host-RAM / HMMU toggle byte offset (`is_host_mem`), verified in
/// `DWLInit`, `DWLMallocLinear`, `DWLFreeLinear`, and `DWLUpCopy`/`DWLDownCopy`.
const DWL_IS_HOST_MEM_OFFSET: usize = 0x35d50;

const DEVICE_ID_UNINITIALIZED: i32 = -1;
const SYN_DEVICE_GAUDI2: i32 = 4;

const DEC_ALIGN_64B: u32 = 6;
const DEC_ALIGN_128B: u32 = 7;

const DEC_OUT_FRM_RASTER_SCAN: u32 = 1; // NV12 semi-planar
const DEC_OUT_PIXEL_DEFAULT: u32 = 0;
const DEC_OUT_FRM_RGB888: u32 = 0x27;
const PP_RGB_STAN_BT601: u32 = 0;

const JPEGDEC_OK: c_int = 0;
const JPEGDEC_FRAME_READY: c_int = 1;
const JPEGDEC_END_OF_STREAM: c_int = 5;
const JPEGDEC_WAITING_FOR_BUFFER: c_int = 9;

const DEC_OK: c_int = 0;
const DEC_STRM_PROCESSED: c_int = 1;
const DEC_PIC_RDY: c_int = 2;
const DEC_PIC_DECODED: c_int = 3;
const DEC_HDRS_RDY: c_int = 4;
const DEC_ADVANCED_TOOLS: c_int = 5;
const DEC_NONREF_PIC_SKIPPED: c_int = 7;
const DEC_END_OF_STREAM: c_int = 8;
const DEC_WAITING_FOR_BUFFER: c_int = 9;
const DEC_FLUSHED: c_int = 10;
const DEC_ABORTED: c_int = 11;
const DEC_NO_DECODING_BUFFER: c_int = 12;

const DEFAULT_VIDEO_STREAM_BUF_BYTES: usize = 1024 * 1024;
const STREAM_BUF_TAIL_PAD: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct DwlLinearMem {
    virtual_address: *mut u8,
    bus_address: u64,
    size: u32,
    logical_size: u32,
    mem_type: u32,
    reserved: u32,
}

impl Default for DwlLinearMem {
    fn default() -> Self {
        Self {
            virtual_address: std::ptr::null_mut(),
            bus_address: 0,
            size: 0,
            logical_size: 0,
            mem_type: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct HvlDeviceParam {
    device_id: i32,
    device_type: i32,
    ref_count: i32,
    _pad: u32,
    pci_address: *const c_char,
}

impl HvlDeviceParam {
    fn from_shared_device(shared_syn_device_id: Option<u32>) -> Self {
        match shared_syn_device_id {
            Some(id) => Self {
                device_id: i32::try_from(id).unwrap_or(DEVICE_ID_UNINITIALIZED),
                device_type: SYN_DEVICE_GAUDI2,
                // Keep ref_count >= 1 so `HvlSynDeviceRelease` never destroys the caller's device.
                ref_count: 1,
                _pad: 0,
                pci_address: std::ptr::null(),
            },
            None => Self {
                device_id: DEVICE_ID_UNINITIALIZED,
                device_type: SYN_DEVICE_GAUDI2,
                ref_count: 0,
                _pad: 0,
                pci_address: std::ptr::null(),
            },
        }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct RawAbiBuf<const N: usize> {
    bytes: [u8; N],
}

impl<const N: usize> Default for RawAbiBuf<N> {
    fn default() -> Self {
        Self { bytes: [0u8; N] }
    }
}

impl<const N: usize> RawAbiBuf<N> {
    fn zeroed() -> Self {
        Self::default()
    }

    fn write_u32(&mut self, offset: usize, val: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&val.to_ne_bytes());
    }

    fn read_u32(&self, offset: usize) -> u32 {
        let b: [u8; 4] = self.bytes[offset..offset + 4].try_into().unwrap();
        u32::from_ne_bytes(b)
    }

    fn write_u64(&mut self, offset: usize, val: u64) {
        self.bytes[offset..offset + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn read_u64(&self, offset: usize) -> u64 {
        let b: [u8; 8] = self.bytes[offset..offset + 8].try_into().unwrap();
        u64::from_ne_bytes(b)
    }

    fn write_ptr<T>(&mut self, offset: usize, ptr: *const T) {
        self.write_u64(offset, ptr as usize as u64);
    }

    fn read_ptr<T>(&self, offset: usize) -> *mut T {
        self.read_u64(offset) as usize as *mut T
    }

    fn write_struct<T: Copy>(&mut self, offset: usize, val: T) {
        let size = std::mem::size_of::<T>();
        assert!(offset + size <= N);
        // SAFETY: `RawAbiBuf` owns `N` bytes and source `T` is `Copy`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const val).cast::<u8>(),
                self.bytes.as_mut_ptr().add(offset),
                size,
            );
        }
    }

    fn read_struct<T: Copy>(&self, offset: usize) -> T {
        let size = std::mem::size_of::<T>();
        assert!(offset + size <= N);
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        // SAFETY: `RawAbiBuf` owns `N` bytes and `out` is sized for `T`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.bytes.as_ptr().add(offset),
                out.as_mut_ptr().cast::<u8>(),
                size,
            );
            out.assume_init()
        }
    }
}

#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct PpUnitConfigBuf {
    bytes: [u8; 0xc4],
}

impl PpUnitConfigBuf {
    fn zeroed() -> Self {
        Self { bytes: [0u8; 0xc4] }
    }

    fn write_u32(&mut self, offset: usize, val: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&val.to_ne_bytes());
    }
}

fn build_ppu_unit(output_rgb: bool) -> PpUnitConfigBuf {
    let mut ppu = PpUnitConfigBuf::zeroed();
    ppu.write_u32(0x00, 1); // enabled
    if output_rgb {
        ppu.write_u32(0x08, 1); // rgb
        ppu.write_u32(0x90, 1); // video_range (full-range YCbCr for JPEG)
        ppu.write_u32(0xa0, DEC_OUT_FRM_RGB888); // rgb_format = 0x27
        ppu.write_u32(0xa4, PP_RGB_STAN_BT601); // rgb_stan = 0 (BT.601)
    }
    ppu
}

type TbCfgBuf = RawAbiBuf<0x800>;

type HvlJpegParamBuf = RawAbiBuf<0x840>;
type JpegDecInputBuf = RawAbiBuf<0xc0>;
type JpegDecImageInfoBuf = RawAbiBuf<0x48>;
type JpegDecConfigBuf = RawAbiBuf<0x430>;
type JpegDecOutputBuf = RawAbiBuf<0x2e0>;

type HvlH264ParamBuf = RawAbiBuf<0x580>;
type H264DecConfigBuf = RawAbiBuf<0x480>;
type H264DecInputBuf = RawAbiBuf<0xc0>;
type H264DecOutputBuf = RawAbiBuf<0x40>;
type H264DecPictureBuf = RawAbiBuf<0x178>;

type HvlHevcParamBuf = RawAbiBuf<0x380>;
type HevcDecConfigBuf = RawAbiBuf<0x480>;
type HevcDecInputBuf = RawAbiBuf<0x80>;
type HevcDecOutputBuf = RawAbiBuf<0x40>;
type HevcDecPictureBuf = RawAbiBuf<0x1c8>;

const _: () = {
    assert!(std::mem::size_of::<DwlLinearMem>() == 0x20);
    assert!(std::mem::size_of::<HvlDeviceParam>() == 0x18);
    assert!(std::mem::size_of::<PpUnitConfigBuf>() == 0xc4);
    assert!(std::mem::size_of::<HvlJpegParamBuf>() == 0x840);
    assert!(std::mem::size_of::<JpegDecInputBuf>() == 0xc0);
    assert!(std::mem::size_of::<JpegDecImageInfoBuf>() == 0x48);
    assert!(std::mem::size_of::<JpegDecConfigBuf>() == 0x430);
    assert!(std::mem::size_of::<JpegDecOutputBuf>() == 0x2e0);
    assert!(std::mem::size_of::<HvlH264ParamBuf>() == 0x580);
    assert!(std::mem::size_of::<H264DecConfigBuf>() == 0x480);
    assert!(std::mem::size_of::<H264DecInputBuf>() == 0xc0);
    assert!(std::mem::size_of::<H264DecOutputBuf>() == 0x40);
    assert!(std::mem::size_of::<H264DecPictureBuf>() == 0x178);
    assert!(std::mem::size_of::<HvlHevcParamBuf>() == 0x380);
    assert!(std::mem::size_of::<HevcDecConfigBuf>() == 0x480);
    assert!(std::mem::size_of::<HevcDecInputBuf>() == 0x80);
    assert!(std::mem::size_of::<HevcDecOutputBuf>() == 0x40);
    assert!(std::mem::size_of::<HevcDecPictureBuf>() == 0x1c8);
};

// ---------------------------------------------------------------------------
// Dynamic `libhvldec.so` C ABI bindings
// ---------------------------------------------------------------------------

type OpaqueFn = unsafe extern "C" fn() -> c_int;
type DwlMallocLinearFn =
    unsafe extern "C" fn(instance: *const c_void, size: u32, info: *mut DwlLinearMem) -> c_int;
type DwlFreeLinearFn = unsafe extern "C" fn(instance: *const c_void, info: *mut DwlLinearMem);
type DwlReleaseFn = unsafe extern "C" fn(instance: *const c_void) -> c_int;

type HvlJpegDefaultParamFn = unsafe extern "C" fn(param: *mut HvlJpegParamBuf);
type HvlJpegDecoderOpenFn = unsafe extern "C" fn(
    param: *mut HvlJpegParamBuf,
    dec_inst: *mut *mut c_void,
    tb_cfg: *mut TbCfgBuf,
) -> c_int;
type JpegDecGetImageInfoFn = unsafe extern "C" fn(
    dec_inst: *mut c_void,
    dec_in: *const JpegDecInputBuf,
    image_info: *mut JpegDecImageInfoBuf,
) -> c_int;
type JpegDecSetInfoFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, dec_cfg: *const JpegDecConfigBuf) -> c_int;
type HvlJpegDecoderDecodeFn = unsafe extern "C" fn(
    dec_in: *mut JpegDecInputBuf,
    dec_out: *mut JpegDecOutputBuf,
    dec_inst: *mut c_void,
    param: *mut HvlJpegParamBuf,
    image_info: *mut JpegDecImageInfoBuf,
    tb_cfg: *mut TbCfgBuf,
    extra: *const c_void,
) -> c_int;
type HvlJpegDecoderGetFrameFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, dec_out: *mut JpegDecOutputBuf) -> c_int;
type HvlJpegDecoderConsumedFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, dec_out: *const JpegDecOutputBuf) -> c_int;
type HvlJpegDecoderCloseFn =
    unsafe extern "C" fn(param: *mut HvlJpegParamBuf, dec_inst: *mut c_void) -> c_int;

type HvlH264DecoderOpenFn = unsafe extern "C" fn(
    param: *mut HvlH264ParamBuf,
    dec_inst: *mut *mut c_void,
    dec_cfg: *mut H264DecConfigBuf,
) -> c_int;
type HvlH264DecoderDecodeFn = unsafe extern "C" fn(
    dec_in: *mut H264DecInputBuf,
    dec_out: *mut H264DecOutputBuf,
    dec_inst: *mut c_void,
    param: *mut HvlH264ParamBuf,
    dec_cfg: *mut H264DecConfigBuf,
    extra: *mut c_void,
) -> c_int;
type HvlH264DecoderGetFrameFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, pic: *mut H264DecPictureBuf) -> c_int;
type HvlH264DecoderFlushFn = unsafe extern "C" fn(dec_inst: *mut c_void) -> c_int;
type HvlH264DecoderConsumedFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, pic: *const H264DecPictureBuf) -> c_int;
type HvlH264DecoderCloseFn =
    unsafe extern "C" fn(param: *mut HvlH264ParamBuf, dec_inst: *mut c_void) -> c_int;

type HvlHevcDecoderOpenFn = unsafe extern "C" fn(
    param: *mut HvlHevcParamBuf,
    dec_inst: *mut *mut c_void,
    dec_cfg: *mut HevcDecConfigBuf,
) -> c_int;
type HvlHevcDecoderDecodeFn = unsafe extern "C" fn(
    dec_in: *mut HevcDecInputBuf,
    dec_out: *mut HevcDecOutputBuf,
    dec_inst: *mut c_void,
    param: *mut HvlHevcParamBuf,
    dec_cfg: *mut HevcDecConfigBuf,
    extra: *mut c_void,
) -> c_int;
type HvlHevcDecoderGetFrameFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, pic: *mut HevcDecPictureBuf) -> c_int;
type HvlHevcDecoderFlushFn = unsafe extern "C" fn(dec_inst: *mut c_void);
type HvlHevcDecoderConsumedFn =
    unsafe extern "C" fn(dec_inst: *mut c_void, pic: *const HevcDecPictureBuf) -> c_int;
type HvlHevcDecoderCloseFn =
    unsafe extern "C" fn(param: *mut HvlHevcParamBuf, dec_inst: *mut c_void) -> c_int;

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

/// Dynamically resolved `libhvldec.so` C entrypoints.
#[allow(dead_code)]
pub struct HvldecApi {
    handle: *mut c_void,
    library_path: String,
    dwl_init: OpaqueFn,
    dwl_malloc_linear: DwlMallocLinearFn,
    dwl_free_linear: DwlFreeLinearFn,
    dwl_release: DwlReleaseFn,
    h264_open: HvlH264DecoderOpenFn,
    h264_decode: HvlH264DecoderDecodeFn,
    h264_get_frame: HvlH264DecoderGetFrameFn,
    h264_flush: HvlH264DecoderFlushFn,
    h264_close: HvlH264DecoderCloseFn,
    h264_consumed: HvlH264DecoderConsumedFn,
    h264_enable_mvc: OpaqueFn,
    h264_post_process: OpaqueFn,
    hevc_open: HvlHevcDecoderOpenFn,
    hevc_decode: HvlHevcDecoderDecodeFn,
    hevc_get_frame: HvlHevcDecoderGetFrameFn,
    hevc_flush: HvlHevcDecoderFlushFn,
    hevc_close: HvlHevcDecoderCloseFn,
    hevc_consumed: HvlHevcDecoderConsumedFn,
    vp9_open: OpaqueFn,
    vp9_decode: OpaqueFn,
    vp9_get_frame: OpaqueFn,
    vp9_flush: OpaqueFn,
    vp9_close: OpaqueFn,
    vp9_consumed: OpaqueFn,
    vp9_post_process: OpaqueFn,
    jpeg_default_param: HvlJpegDefaultParamFn,
    jpeg_open: HvlJpegDecoderOpenFn,
    jpeg_get_image_info: JpegDecGetImageInfoFn,
    jpeg_set_info: JpegDecSetInfoFn,
    jpeg_decode: HvlJpegDecoderDecodeFn,
    jpeg_get_frame: HvlJpegDecoderGetFrameFn,
    jpeg_close: HvlJpegDecoderCloseFn,
    jpeg_consumed: HvlJpegDecoderConsumedFn,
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
            // SAFETY: Valid open handle and binary-verified C function pointer signatures.
            unsafe {
                Ok(Self {
                    handle: opened_handle,
                    library_path: opened_path.clone(),
                    dwl_init: lookup_raw(opened_handle, "DWLInit")?,
                    dwl_malloc_linear: lookup_raw(opened_handle, "DWLMallocLinear")?,
                    dwl_free_linear: lookup_raw(opened_handle, "DWLFreeLinear")?,
                    dwl_release: lookup_raw(opened_handle, "DWLRelease")?,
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
                    jpeg_default_param: lookup_raw(opened_handle, "HvlJpegDefaultParam")?,
                    jpeg_open: lookup_raw(opened_handle, "HvlJpegDecoderOpen")?,
                    jpeg_get_image_info: lookup_raw(opened_handle, "JpegDecGetImageInfo")?,
                    jpeg_set_info: lookup_raw(opened_handle, "JpegDecSetInfo")?,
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

// ---------------------------------------------------------------------------
// Hardware session helpers (shared DWL / NV12 / Video / JPEG adapters)
// ---------------------------------------------------------------------------

/// Runtime options controlling a hardware [`HvldecDecoder`] session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HvldecSessionOptions {
    /// Allocate bitstream & frame buffers in HMMU host-mapped RAM (0 MiB HBM when `true`)
    /// rather than device HBM (`false`). Defaults to `true` (`--vdec-split 0,1`).
    pub use_host_ram: bool,
    /// Optional already-acquired Synapse `synDeviceId` to share instead of acquiring a new
    /// device inside `libhvldec.so`.
    pub shared_syn_device_id: Option<u32>,
    /// Output RGB888 directly from JPEG post-processor (`true`) instead of NV12 (`false`).
    pub jpeg_output_rgb: bool,
}

impl Default for HvldecSessionOptions {
    fn default() -> Self {
        Self {
            use_host_ram: true,
            shared_syn_device_id: None,
            jpeg_output_rgb: true,
        }
    }
}

/// Applies `opts.use_host_ram` to `p_dwl + DWL_IS_HOST_MEM_OFFSET` right after `Open` returns.
///
/// # Safety
/// `p_dwl` must point to an initialized DWL instance (`size >= 0x37d80`) allocated by `DWLInit`.
unsafe fn configure_dwl_memory_mode(p_dwl: *mut u8, use_host_ram: bool) -> Result<(), MediaError> {
    if p_dwl.is_null() {
        return Err(MediaError::Decode(
            "libhvldec returned null DWL instance pointer".to_string(),
        ));
    }
    // SAFETY: `p_dwl` points to a valid `0x37d80`-byte `DWLInit` struct; offset `0x35d50` is the
    // `is_host_mem` byte checked by `DWLMallocLinear`, `DWLFreeLinear`, and copy helpers.
    unsafe {
        *p_dwl.add(DWL_IS_HOST_MEM_OFFSET) = u8::from(use_host_ram);
    }
    Ok(())
}

fn alloc_dwl_stream(
    api: &HvldecApi,
    p_dwl: *mut u8,
    bytes: usize,
) -> Result<DwlLinearMem, MediaError> {
    let alloc_len = u32::try_from(bytes)
        .map_err(|_| MediaError::Decode("stream buffer size exceeds u32".to_string()))?;
    let mut mem = DwlLinearMem::default();
    // SAFETY: `p_dwl` is initialized and `mem` points to valid output storage.
    let rc = unsafe { (api.dwl_malloc_linear)(p_dwl.cast::<c_void>(), alloc_len, &raw mut mem) };
    if rc != 0 || mem.virtual_address.is_null() || mem.bus_address == 0 {
        return Err(MediaError::Decode(format!(
            "DWLMallocLinear({alloc_len} bytes) failed (rc={rc}, bus=0x{:x})",
            mem.bus_address
        )));
    }
    Ok(mem)
}

fn free_dwl_stream(api: &HvldecApi, p_dwl: *mut u8, mem: &mut DwlLinearMem) {
    if !p_dwl.is_null() && !mem.virtual_address.is_null() {
        // SAFETY: `mem` was returned by `DWLMallocLinear` on the still-live `p_dwl`.
        unsafe {
            (api.dwl_free_linear)(p_dwl.cast::<c_void>(), &raw mut *mem);
        }
    }
    *mem = DwlLinearMem::default();
}

unsafe fn copy_strided_rgb8(
    y_ptr: *const u8,
    width: u32,
    height: u32,
    pic_stride: u32,
    pts_ns: i64,
) -> Result<MediaFrame, MediaError> {
    if y_ptr.is_null() || width == 0 || height == 0 {
        return Err(MediaError::Decode(
            "VDEC returned null pointer or zero RGB dimensions".to_string(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w
        .checked_mul(3)
        .ok_or_else(|| MediaError::Decode("RGB row size overflow".to_string()))?;
    let stride = (pic_stride as usize).max(row_bytes);
    let total = row_bytes
        .checked_mul(h)
        .ok_or_else(|| MediaError::Decode("RGB frame size overflow".to_string()))?;
    let mut out = vec![0u8; total];
    for row in 0..h {
        // SAFETY: `y_ptr` points to a valid decoded RGB surface of `h` rows with `stride` pitch.
        let src = unsafe { std::slice::from_raw_parts(y_ptr.add(row * stride), row_bytes) };
        out[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src);
    }
    MediaFrame::from_rgb8(width, height, out, pts_ns)
}

unsafe fn copy_strided_nv12(
    y_ptr: *const u8,
    uv_ptr: *const u8,
    width: u32,
    height: u32,
    pic_stride: u32,
    pic_stride_ch: u32,
    pts_ns: i64,
    colour: Colour,
) -> Result<MediaFrame, MediaError> {
    if y_ptr.is_null() || width == 0 || height == 0 {
        return Err(MediaError::Decode(
            "VDEC returned null pointer or zero NV12 dimensions".to_string(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let y_src_stride = (pic_stride as usize).max(w);
    let uv_row_bytes = w.div_ceil(2) * 2;
    let uv_src_stride = if pic_stride_ch > 0 {
        (pic_stride_ch as usize).max(uv_row_bytes)
    } else {
        y_src_stride
    };
    let uv_base = if !uv_ptr.is_null() {
        uv_ptr
    } else {
        // SAFETY: Some VDEC firmware/PP paths pack UV immediately after Y at `y_src_stride * h`.
        unsafe { y_ptr.add(y_src_stride * h) }
    };

    let expected = PixelFormat::Nv12
        .frame_byte_len(width, height)
        .ok_or_else(|| MediaError::Decode("NV12 output size overflow".to_string()))?;
    let mut out = vec![0u8; expected];
    let y_bytes = w * h;
    for row in 0..h {
        // SAFETY: Valid decoded Y plane of `h` rows and `y_src_stride` pitch.
        let src = unsafe { std::slice::from_raw_parts(y_ptr.add(row * y_src_stride), w) };
        out[row * w..(row + 1) * w].copy_from_slice(src);
    }
    let uv_rows = h.div_ceil(2);
    let uv_dst = &mut out[y_bytes..];
    for row in 0..uv_rows {
        // SAFETY: Valid decoded UV plane of `uv_rows` rows and `uv_src_stride` pitch.
        let src = unsafe {
            std::slice::from_raw_parts(uv_base.add(row * uv_src_stride), uv_row_bytes)
        };
        uv_dst[row * uv_row_bytes..(row + 1) * uv_row_bytes].copy_from_slice(src);
    }

    let surface = MediaSurface::from_host_ram(width, height, PixelFormat::Nv12, MediaDirection::Decode, out)
        .map_err(MediaError::Decode)?;
    Ok(MediaFrame { surface, pts_ns, colour })
}

// ---------------------------------------------------------------------------
// Hardware JPEG session
// ---------------------------------------------------------------------------

struct JpegSession {
    api: Arc<HvldecApi>,
    opts: HvldecSessionOptions,
    param: Box<HvlJpegParamBuf>,
    tb_cfg: Box<TbCfgBuf>,
    dec_inst: *mut c_void,
    p_dwl: *mut u8,
    last_output_dims: Option<(u32, u32)>,
}

impl JpegSession {
    fn open(api: Arc<HvldecApi>, opts: HvldecSessionOptions) -> Result<Self, MediaError> {
        let mut param = Box::new(HvlJpegParamBuf::zeroed());
        let mut tb_cfg = Box::new(TbCfgBuf::zeroed());

        // SAFETY: Initializes default `HvlJpegParam` before overriding device & PP config.
        unsafe {
            (api.jpeg_default_param)(&raw mut *param);
        }
        param.write_u32(0x0c, 0); // mc_enable = 0 (avoids 21x 64 MiB alloc inside Open)
        param.write_u32(0x34, 1); // pp_enabled = 1
        param.write_u32(0x48, 0); // sliced_mode = 0
        param.write_u32(0x440, 1); // use_ext_buffers = 1
        param.write_u32(0x820, 0); // user_alloc_output_buf = 0
        param.write_u32(0x824, 0); // ext_dwl_provided = 0
        param.write_struct(0x7c0, HvlDeviceParam::from_shared_device(opts.shared_syn_device_id));
        param.write_struct(0xf4, build_ppu_unit(opts.jpeg_output_rgb));

        let mut dec_inst: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid `param`, output `dec_inst`, and `tb_cfg`.
        let rc = unsafe { (api.jpeg_open)(&raw mut *param, &raw mut dec_inst, &raw mut *tb_cfg) };
        if rc != JPEGDEC_OK || dec_inst.is_null() {
            return Err(MediaError::Decode(format!(
                "HvlJpegDecoderOpen failed (rc={rc})"
            )));
        }

        let p_dwl = param.read_ptr::<u8>(0x00);
        // SAFETY: `p_dwl` was just initialized by `HvlJpegDecoderOpen`.
        if let Err(e) = unsafe { configure_dwl_memory_mode(p_dwl, opts.use_host_ram) } {
            // SAFETY: Close already opened instance on error.
            unsafe {
                (api.jpeg_close)(&raw mut *param, dec_inst);
            }
            return Err(e);
        }

        Ok(Self {
            api,
            opts,
            param,
            tb_cfg,
            dec_inst,
            p_dwl,
            last_output_dims: None,
        })
    }

    fn reopen(&mut self) -> Result<(), MediaError> {
        let new_session = Self::open(Arc::clone(&self.api), self.opts)?;
        // Replace old fields; dropping the temporary swaps in old state and runs `Drop` cleanly.
        let mut old = std::mem::replace(self, new_session);
        old.close_inner();
        Ok(())
    }

    fn decode_jpeg(&mut self, bytes: &[u8], pts_ns: i64) -> Result<MediaFrame, MediaError> {
        if bytes.is_empty() {
            return Err(MediaError::Decode("empty JPEG input".to_string()));
        }

        let alloc_bytes = bytes.len().max(4096);
        let mut stream_mem = alloc_dwl_stream(&self.api, self.p_dwl, alloc_bytes)?;
        let res = self.decode_jpeg_with_stream(bytes, &mut stream_mem, pts_ns);
        free_dwl_stream(&self.api, self.p_dwl, &mut stream_mem);
        res
    }

    fn decode_jpeg_with_stream(
        &mut self,
        bytes: &[u8],
        stream_mem: &mut DwlLinearMem,
        pts_ns: i64,
    ) -> Result<MediaFrame, MediaError> {
        // SAFETY: `stream_mem.virtual_address` holds at least `bytes.len().max(4096)` bytes.
        unsafe {
            std::ptr::write_bytes(stream_mem.virtual_address, 0, stream_mem.size as usize);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), stream_mem.virtual_address, bytes.len());
        }

        let len_u32 = u32::try_from(bytes.len())
            .map_err(|_| MediaError::Decode("JPEG input size exceeds u32".to_string()))?;
        self.param.write_u32(0x43c, len_u32);
        self.param.write_ptr(0x468, bytes.as_ptr());

        let mut jpeg_in = JpegDecInputBuf::zeroed();
        jpeg_in.write_struct(0x00, *stream_mem);
        jpeg_in.write_u32(0x20, len_u32);
        jpeg_in.write_u32(0x24, 0); // single-buffer full image
        jpeg_in.write_u32(0x28, 0); // JPEGDEC_IMAGE
        jpeg_in.write_ptr(0xa8, stream_mem.virtual_address);

        let mut image_info = JpegDecImageInfoBuf::zeroed();
        // SAFETY: Valid open JPEG instance, populated `jpeg_in`, and output `image_info`.
        let rc = unsafe {
            (self.api.jpeg_get_image_info)(
                self.dec_inst,
                &raw const jpeg_in,
                &raw mut image_info,
            )
        };
        if rc != JPEGDEC_OK {
            return Err(MediaError::Decode(format!(
                "JpegDecGetImageInfo failed (rc={rc})"
            )));
        }

        let disp_w = image_info.read_u32(0x00);
        let disp_h = image_info.read_u32(0x04);
        let raw_out_w = image_info.read_u32(0x08);
        let raw_out_h = image_info.read_u32(0x0c);
        let aligned_out_w = (raw_out_w + 127) & !127;

        // Reopen if dimensions changed after external output buffers were bound to prior size.
        if let Some(prev) = self.last_output_dims {
            if prev != (raw_out_w, raw_out_h) && self.param.read_u32(0x44) != 0 {
                self.reopen()?;
                let mut unused = JpegDecImageInfoBuf::zeroed();
                // SAFETY: Re-parse header on the newly opened `dec_inst`.
                let rc2 = unsafe {
                    (self.api.jpeg_get_image_info)(
                        self.dec_inst,
                        &raw const jpeg_in,
                        &raw mut unused,
                    )
                };
                if rc2 != JPEGDEC_OK {
                    return Err(MediaError::Decode(format!(
                        "JpegDecGetImageInfo after reopen failed (rc={rc2})"
                    )));
                }
            }
        }

        image_info.write_u32(0x44, DEC_ALIGN_128B);
        image_info.write_u32(0x08, aligned_out_w);

        let ppu0 = build_ppu_unit(self.opts.jpeg_output_rgb);
        self.param.write_struct(0xf4, ppu0);

        let mut dec_cfg = JpegDecConfigBuf::zeroed();
        dec_cfg.write_u32(0x00, DEC_ALIGN_128B);
        dec_cfg.write_struct(0x04, ppu0);
        dec_cfg.write_u32(0x428, 0); // JPEGDEC_IMAGE

        // SAFETY: Valid `dec_inst` and `dec_cfg`.
        let set_rc = unsafe { (self.api.jpeg_set_info)(self.dec_inst, &raw const dec_cfg) };
        if set_rc != JPEGDEC_OK {
            return Err(MediaError::Decode(format!(
                "JpegDecSetInfo failed (rc={set_rc})"
            )));
        }

        let mut jpeg_out = JpegDecOutputBuf::zeroed();
        jpeg_out.write_u32(0x2d8, 1); // enable_upcopy = 1

        let mut frame_ready = false;
        for _ in 0..32 {
            // SAFETY: Valid open JPEG decoder session and structs matching C ABI.
            let dec_rc = unsafe {
                (self.api.jpeg_decode)(
                    &raw mut jpeg_in,
                    &raw mut jpeg_out,
                    self.dec_inst,
                    &raw mut *self.param,
                    &raw mut image_info,
                    &raw mut *self.tb_cfg,
                    std::ptr::null(),
                )
            };
            if dec_rc == JPEGDEC_FRAME_READY {
                frame_ready = true;
                break;
            }
            if dec_rc == JPEGDEC_WAITING_FOR_BUFFER || dec_rc == JPEGDEC_OK {
                continue;
            }
            return Err(MediaError::Decode(format!(
                "HvlJpegDecoderDecode failed (rc={dec_rc})"
            )));
        }
        if !frame_ready {
            return Err(MediaError::Decode(
                "HvlJpegDecoderDecode exceeded iteration limit without FRAME_READY".to_string(),
            ));
        }

        let mut dec_pic = JpegDecOutputBuf::zeroed();
        dec_pic.write_u32(0x2d8, 1); // enable_upcopy = 1
        // SAFETY: Frame is ready in `dec_inst`; retrieve populated host/upcopied pointers.
        let pic_rc = unsafe { (self.api.jpeg_get_frame)(self.dec_inst, &raw mut dec_pic) };
        if pic_rc != JPEGDEC_FRAME_READY && pic_rc != JPEGDEC_OK {
            return Err(MediaError::Decode(format!(
                "HvlJpegDecoderGetFrame failed (rc={pic_rc})"
            )));
        }

        let out_y = dec_pic.read_struct::<DwlLinearMem>(0x08);
        let out_uv = dec_pic.read_struct::<DwlLinearMem>(0x28);
        let out_w = dec_pic.read_u32(0x68);
        let out_h = dec_pic.read_u32(0x6c);
        let pic_disp_w = dec_pic.read_u32(0x70);
        let pic_disp_h = dec_pic.read_u32(0x74);
        let pic_stride = dec_pic.read_u32(0x88);
        let pic_stride_ch = dec_pic.read_u32(0x8c);

        let w = if pic_disp_w > 0 {
            pic_disp_w
        } else if disp_w > 0 {
            disp_w
        } else {
            out_w
        };
        let h = if pic_disp_h > 0 {
            pic_disp_h
        } else if disp_h > 0 {
            disp_h
        } else {
            out_h
        };

        let frame_res = if self.opts.jpeg_output_rgb {
            // SAFETY: `out_y.virtual_address` holds the unpacked/upcopied RGB888 output surface.
            unsafe { copy_strided_rgb8(out_y.virtual_address, w, h, pic_stride, pts_ns) }
        } else {
            // SAFETY: `out_y` and `out_uv` hold Y and interleaved UV planes for NV12 output.
            unsafe {
                copy_strided_nv12(
                    out_y.virtual_address,
                    out_uv.virtual_address,
                    w,
                    h,
                    pic_stride,
                    pic_stride_ch,
                    pts_ns,
                    Colour::JPEG,
                )
            }
        };

        // SAFETY: Always return picture buffer ownership to `dec_inst`.
        let cons_rc = unsafe { (self.api.jpeg_consumed)(self.dec_inst, &raw const dec_pic) };
        if cons_rc != JPEGDEC_OK && cons_rc != JPEGDEC_END_OF_STREAM && frame_res.is_ok() {
            return Err(MediaError::Decode(format!(
                "HvlJpegDecoderConsumed failed (rc={cons_rc})"
            )));
        }

        self.last_output_dims = Some((raw_out_w, raw_out_h));
        frame_res
    }

    fn close_inner(&mut self) {
        if !self.dec_inst.is_null() {
            // SAFETY: Matches successful `HvlJpegDecoderOpen`.
            unsafe {
                (self.api.jpeg_close)(&raw mut *self.param, self.dec_inst);
            }
            self.dec_inst = std::ptr::null_mut();
        }
    }
}

impl Drop for JpegSession {
    fn drop(&mut self) {
        self.close_inner();
    }
}

// ---------------------------------------------------------------------------
// Hardware Video (H.264 / HEVC) shared parameterized adapter
// ---------------------------------------------------------------------------

trait VideoCodecOps {
    type Param: Default;
    type Cfg: Default;
    type Input: Default;
    type Output: Default;
    type Pic: Default;

    fn codec_name() -> &'static str;
    fn init_param(param: &mut Self::Param, opts: HvldecSessionOptions);
    fn read_dwl_ptr(param: &Self::Param) -> *mut u8;
    unsafe fn open(
        api: &HvldecApi,
        param: *mut Self::Param,
        dec_inst: *mut *mut c_void,
        cfg: *mut Self::Cfg,
    ) -> c_int;
    unsafe fn decode(
        api: &HvldecApi,
        input: *mut Self::Input,
        output: *mut Self::Output,
        dec_inst: *mut c_void,
        param: *mut Self::Param,
        cfg: *mut Self::Cfg,
    ) -> c_int;
    unsafe fn get_frame(api: &HvldecApi, dec_inst: *mut c_void, pic: *mut Self::Pic) -> c_int;
    unsafe fn consumed(api: &HvldecApi, dec_inst: *mut c_void, pic: *const Self::Pic) -> c_int;
    unsafe fn flush(api: &HvldecApi, dec_inst: *mut c_void) -> Result<(), MediaError>;
    unsafe fn close(api: &HvldecApi, param: *mut Self::Param, dec_inst: *mut c_void);

    fn prepare_input(
        input: &mut Self::Input,
        virt: *const u8,
        bus: u64,
        data_len: u32,
        buf_cap: u32,
    );
    fn read_input_len(input: &Self::Input) -> u32;
    fn read_output(output: &Self::Output) -> (*const u8, u64, u32);
    fn prepare_picture(pic: &mut Self::Pic);
    fn read_picture_nv12(pic: &Self::Pic) -> (u32, u32, u32, u32, *const u8, *const u8);
}

fn fill_common_video_input<const N: usize>(
    buf: &mut RawAbiBuf<N>,
    virt: *const u8,
    bus: u64,
    data_len: u32,
    buf_cap: u32,
) {
    let align_offset = (bus & 0x0f) as u32;
    let aligned_virt = ((virt as usize) & !0x0fusize) as *const u8;
    let aligned_bus = bus & !0x0fu64;
    let buff_len = data_len
        .saturating_add(1)
        .saturating_add(align_offset)
        .min(buf_cap);
    buf.write_ptr(0x00, virt);
    buf.write_u64(0x08, bus);
    buf.write_u32(0x10, data_len);
    buf.write_ptr(0x18, aligned_virt);
    buf.write_u64(0x20, aligned_bus);
    buf.write_u32(0x28, buff_len);
}

struct H264Ops;

impl VideoCodecOps for H264Ops {
    type Param = HvlH264ParamBuf;
    type Cfg = H264DecConfigBuf;
    type Input = H264DecInputBuf;
    type Output = H264DecOutputBuf;
    type Pic = H264DecPictureBuf;

    fn codec_name() -> &'static str {
        "HvlH264"
    }

    fn init_param(param: &mut Self::Param, opts: HvldecSessionOptions) {
        param.write_u32(0x10, 0); // enable_mc = 0
        param.write_u32(0x20, 1); // use_adaptive_buffers = 1
        param.write_u32(0x24, 1); // use_video_compressor = 1
        param.write_u32(0x28, 1); // use_ringbuffer = 1
        param.write_u32(0x30, DEC_OUT_FRM_RASTER_SCAN); // NV12
        param.write_u32(0x40, DEC_ALIGN_64B);
        param.write_u32(0x94, 0); // max_num_pics = unlimited
        param.write_u32(0x9c, 128); // stride_align
        param.write_u32(0xb0, 1); // pp_enabled = 1 (required so Close uses DWLFreeLinear)
        param.write_u32(0xf8, 0); // user_alloc_buffers = 0
        param.write_struct(0x548, HvlDeviceParam::from_shared_device(opts.shared_syn_device_id));
        param.write_u32(0x568, 0); // ext_dwl_provided = 0
    }

    fn read_dwl_ptr(param: &Self::Param) -> *mut u8 {
        param.read_ptr::<u8>(0x00)
    }

    unsafe fn open(
        api: &HvldecApi,
        param: *mut Self::Param,
        dec_inst: *mut *mut c_void,
        cfg: *mut Self::Cfg,
    ) -> c_int {
        unsafe { (api.h264_open)(param, dec_inst, cfg) }
    }

    unsafe fn decode(
        api: &HvldecApi,
        input: *mut Self::Input,
        output: *mut Self::Output,
        dec_inst: *mut c_void,
        param: *mut Self::Param,
        cfg: *mut Self::Cfg,
    ) -> c_int {
        unsafe { (api.h264_decode)(input, output, dec_inst, param, cfg, std::ptr::null_mut()) }
    }

    unsafe fn get_frame(api: &HvldecApi, dec_inst: *mut c_void, pic: *mut Self::Pic) -> c_int {
        unsafe { (api.h264_get_frame)(dec_inst, pic) }
    }

    unsafe fn consumed(api: &HvldecApi, dec_inst: *mut c_void, pic: *const Self::Pic) -> c_int {
        unsafe { (api.h264_consumed)(dec_inst, pic) }
    }

    unsafe fn flush(api: &HvldecApi, dec_inst: *mut c_void) -> Result<(), MediaError> {
        let rc = unsafe { (api.h264_flush)(dec_inst) };
        if rc != DEC_OK && rc != DEC_END_OF_STREAM && rc != DEC_FLUSHED {
            return Err(MediaError::Decode(format!(
                "HvlH264DecoderFlush failed (rc={rc})"
            )));
        }
        Ok(())
    }

    unsafe fn close(api: &HvldecApi, param: *mut Self::Param, dec_inst: *mut c_void) {
        unsafe {
            (api.h264_close)(param, dec_inst);
        }
    }

    fn prepare_input(
        input: &mut Self::Input,
        virt: *const u8,
        bus: u64,
        data_len: u32,
        buf_cap: u32,
    ) {
        fill_common_video_input(input, virt, bus, data_len, buf_cap);
        // Set `multi_options = -1` (matches C wrapper initialization).
        input.write_u32(0x44, u32::MAX);
    }

    fn read_input_len(input: &Self::Input) -> u32 {
        input.read_u32(0x10)
    }

    fn read_output(output: &Self::Output) -> (*const u8, u64, u32) {
        (
            output.read_ptr::<u8>(0x00).cast_const(),
            output.read_u64(0x08),
            output.read_u32(0x10),
        )
    }

    fn prepare_picture(pic: &mut Self::Pic) {
        pic.write_u32(0x170, 1); // enable_upcopy = 1
    }

    fn read_picture_nv12(pic: &Self::Pic) -> (u32, u32, u32, u32, *const u8, *const u8) {
        (
            pic.read_u32(0x58),
            pic.read_u32(0x5c),
            pic.read_u32(0x60),
            pic.read_u32(0x64),
            pic.read_ptr::<u8>(0x68).cast_const(),
            pic.read_ptr::<u8>(0x78).cast_const(),
        )
    }
}

struct HevcOps;

impl VideoCodecOps for HevcOps {
    type Param = HvlHevcParamBuf;
    type Cfg = HevcDecConfigBuf;
    type Input = HevcDecInputBuf;
    type Output = HevcDecOutputBuf;
    type Pic = HevcDecPictureBuf;

    fn codec_name() -> &'static str {
        "HvlHevc"
    }

    fn init_param(param: &mut Self::Param, opts: HvldecSessionOptions) {
        param.write_u32(0x20, 1); // use_video_compressor = 1
        param.write_u32(0x24, 1); // use_ringbuffer = 1
        param.write_u32(0x2c, DEC_OUT_FRM_RASTER_SCAN); // NV12
        param.write_u32(0x30, DEC_OUT_PIXEL_DEFAULT);
        param.write_u32(0x3c, 1); // pp_enabled = 1
        param.write_u32(0x74, 0); // mc_enabled = 0
        param.write_u32(0xc0, 0); // user_alloc_buffers = 0
        param.write_u32(0xc4, DEC_ALIGN_64B);
        param.write_struct(0x348, HvlDeviceParam::from_shared_device(opts.shared_syn_device_id));
        param.write_u32(0x368, 0); // ext_dwl_provided = 0
    }

    fn read_dwl_ptr(param: &Self::Param) -> *mut u8 {
        param.read_ptr::<u8>(0x00)
    }

    unsafe fn open(
        api: &HvldecApi,
        param: *mut Self::Param,
        dec_inst: *mut *mut c_void,
        cfg: *mut Self::Cfg,
    ) -> c_int {
        unsafe { (api.hevc_open)(param, dec_inst, cfg) }
    }

    unsafe fn decode(
        api: &HvldecApi,
        input: *mut Self::Input,
        output: *mut Self::Output,
        dec_inst: *mut c_void,
        param: *mut Self::Param,
        cfg: *mut Self::Cfg,
    ) -> c_int {
        unsafe { (api.hevc_decode)(input, output, dec_inst, param, cfg, std::ptr::null_mut()) }
    }

    unsafe fn get_frame(api: &HvldecApi, dec_inst: *mut c_void, pic: *mut Self::Pic) -> c_int {
        unsafe { (api.hevc_get_frame)(dec_inst, pic) }
    }

    unsafe fn consumed(api: &HvldecApi, dec_inst: *mut c_void, pic: *const Self::Pic) -> c_int {
        unsafe { (api.hevc_consumed)(dec_inst, pic) }
    }

    unsafe fn flush(api: &HvldecApi, dec_inst: *mut c_void) -> Result<(), MediaError> {
        // Note: `HevcDecFlushStream` has a `void` C return type.
        unsafe {
            (api.hevc_flush)(dec_inst);
        }
        Ok(())
    }

    unsafe fn close(api: &HvldecApi, param: *mut Self::Param, dec_inst: *mut c_void) {
        unsafe {
            (api.hevc_close)(param, dec_inst);
        }
    }

    fn prepare_input(
        input: &mut Self::Input,
        virt: *const u8,
        bus: u64,
        data_len: u32,
        buf_cap: u32,
    ) {
        fill_common_video_input(input, virt, bus, data_len, buf_cap);
    }

    fn read_input_len(input: &Self::Input) -> u32 {
        input.read_u32(0x10)
    }

    fn read_output(output: &Self::Output) -> (*const u8, u64, u32) {
        (
            output.read_ptr::<u8>(0x00).cast_const(),
            output.read_u64(0x08),
            output.read_u32(0x10),
        )
    }

    fn prepare_picture(pic: &mut Self::Pic) {
        pic.write_u32(0x1c0, 1); // enable_upcopy = 1
    }

    fn read_picture_nv12(pic: &Self::Pic) -> (u32, u32, u32, u32, *const u8, *const u8) {
        (
            pic.read_u32(0xa8),
            pic.read_u32(0xac),
            pic.read_u32(0xb0),
            pic.read_u32(0xb4),
            pic.read_ptr::<u8>(0xb8).cast_const(),
            pic.read_ptr::<u8>(0xc8).cast_const(),
        )
    }
}

struct VideoSession<O: VideoCodecOps> {
    api: Arc<HvldecApi>,
    param: Box<O::Param>,
    dec_cfg: Box<O::Cfg>,
    dec_inst: *mut c_void,
    p_dwl: *mut u8,
    stream_buf: DwlLinearMem,
    _ops: PhantomData<O>,
}

impl<O: VideoCodecOps> VideoSession<O> {
    fn open(api: Arc<HvldecApi>, opts: HvldecSessionOptions) -> Result<Self, MediaError> {
        let mut param = Box::new(O::Param::default());
        O::init_param(&mut param, opts);
        let mut dec_cfg = Box::new(O::Cfg::default());
        let mut dec_inst: *mut c_void = std::ptr::null_mut();

        // SAFETY: Valid codec param/cfg structs and `dec_inst` out-pointer.
        let rc = unsafe { O::open(&api, &raw mut *param, &raw mut dec_inst, &raw mut *dec_cfg) };
        if rc != DEC_OK || dec_inst.is_null() {
            return Err(MediaError::Decode(format!(
                "{}DecoderOpen failed (rc={rc})",
                O::codec_name()
            )));
        }

        let p_dwl = O::read_dwl_ptr(&param);
        // SAFETY: `p_dwl` was just initialized inside `Open` with zero linear allocs so far.
        if let Err(e) = unsafe { configure_dwl_memory_mode(p_dwl, opts.use_host_ram) } {
            // SAFETY: Close already opened instance on error.
            unsafe {
                O::close(&api, &raw mut *param, dec_inst);
            }
            return Err(e);
        }

        let stream_buf = match alloc_dwl_stream(&api, p_dwl, DEFAULT_VIDEO_STREAM_BUF_BYTES) {
            Ok(mem) => mem,
            Err(e) => {
                // SAFETY: Close already opened instance on error.
                unsafe {
                    O::close(&api, &raw mut *param, dec_inst);
                }
                return Err(e);
            }
        };

        Ok(Self {
            api,
            param,
            dec_cfg,
            dec_inst,
            p_dwl,
            stream_buf,
            _ops: PhantomData,
        })
    }

    fn ensure_stream_capacity(&mut self, needed: usize) -> Result<(), MediaError> {
        if needed <= self.stream_buf.size as usize {
            return Ok(());
        }
        let next_bytes = needed
            .next_power_of_two()
            .max(DEFAULT_VIDEO_STREAM_BUF_BYTES);
        free_dwl_stream(&self.api, self.p_dwl, &mut self.stream_buf);
        self.stream_buf = alloc_dwl_stream(&self.api, self.p_dwl, next_bytes)?;
        Ok(())
    }

    fn push_packet(
        &mut self,
        packet: &[u8],
        ready: &mut VecDeque<MediaFrame>,
        next_pts: &mut i64,
    ) -> Result<(), MediaError> {
        if packet.is_empty() {
            return Ok(());
        }
        let needed = packet
            .len()
            .checked_add(STREAM_BUF_TAIL_PAD)
            .ok_or_else(|| MediaError::Decode("video packet size overflow".to_string()))?;
        self.ensure_stream_capacity(needed)?;

        let pkt_u32 = u32::try_from(packet.len())
            .map_err(|_| MediaError::Decode("video packet exceeds u32".to_string()))?;

        // SAFETY: `stream_buf.virtual_address` holds at least `packet.len() + STREAM_BUF_TAIL_PAD`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                packet.as_ptr(),
                self.stream_buf.virtual_address,
                packet.len(),
            );
            std::ptr::write_bytes(
                self.stream_buf.virtual_address.add(packet.len()),
                0,
                STREAM_BUF_TAIL_PAD,
            );
        }

        let mut dec_in = O::Input::default();
        O::prepare_input(
            &mut dec_in,
            self.stream_buf.virtual_address,
            self.stream_buf.bus_address,
            pkt_u32,
            self.stream_buf.size,
        );

        let mut prev_ret = DEC_OK;
        for _ in 0..256 {
            if O::read_input_len(&dec_in) == 0 {
                break;
            }
            let mut dec_out = O::Output::default();
            // SAFETY: Valid open video instance and C ABI structs.
            let rc = unsafe {
                O::decode(
                    &self.api,
                    &raw mut dec_in,
                    &raw mut dec_out,
                    self.dec_inst,
                    &raw mut *self.param,
                    &raw mut *self.dec_cfg,
                )
            };

            if rc == DEC_NO_DECODING_BUFFER {
                self.drain_ready(ready, next_pts)?;
                prev_ret = rc;
                continue;
            }
            if rc == DEC_HDRS_RDY
                || rc == DEC_WAITING_FOR_BUFFER
                || rc == DEC_ADVANCED_TOOLS
                || ((prev_ret == DEC_HDRS_RDY || prev_ret == DEC_WAITING_FOR_BUFFER)
                    && rc == DEC_STRM_PROCESSED)
            {
                let (next_pos, next_bus, data_left) = O::read_output(&dec_out);
                let prev_len = O::read_input_len(&dec_in);
                if rc == DEC_STRM_PROCESSED && data_left == 0 {
                    break;
                }
                // Re-submit unchanged buffer on HDRS_RDY/WAITING_FOR_BUFFER unless DPB/headers
                // explicitly moved the read cursor forward inside an access unit.
                if rc == DEC_STRM_PROCESSED
                    && data_left > 0
                    && data_left < prev_len
                    && !next_pos.is_null()
                    && next_bus != 0
                {
                    O::prepare_input(&mut dec_in, next_pos, next_bus, data_left, self.stream_buf.size);
                }
                prev_ret = rc;
                continue;
            }
            if rc == DEC_PIC_DECODED || rc == DEC_STRM_PROCESSED || rc == DEC_OK || rc == DEC_NONREF_PIC_SKIPPED {
                self.drain_ready(ready, next_pts)?;
                let (next_pos, next_bus, data_left) = O::read_output(&dec_out);
                let prev_len = O::read_input_len(&dec_in);
                if data_left > 0
                    && data_left < prev_len
                    && !next_pos.is_null()
                    && next_bus != 0
                {
                    O::prepare_input(&mut dec_in, next_pos, next_bus, data_left, self.stream_buf.size);
                    prev_ret = rc;
                    continue;
                }
                break;
            }
            return Err(MediaError::Decode(format!(
                "{}DecoderDecode failed (rc={rc})",
                O::codec_name()
            )));
        }

        self.drain_ready(ready, next_pts)
    }

    fn drain_ready(
        &mut self,
        ready: &mut VecDeque<MediaFrame>,
        next_pts: &mut i64,
    ) -> Result<(), MediaError> {
        for _ in 0..64 {
            let mut pic = O::Pic::default();
            O::prepare_picture(&mut pic);
            // SAFETY: `dec_inst` is open and `pic` is properly initialized (`enable_upcopy = 1`).
            let rc = unsafe { O::get_frame(&self.api, self.dec_inst, &raw mut pic) };
            if rc == DEC_PIC_RDY {
                let (w, h, stride, stride_ch, y_ptr, uv_ptr) = O::read_picture_nv12(&pic);
                let pts = *next_pts;
                *next_pts = next_pts.saturating_add(1);
                // SAFETY: `pic` holds valid pointers until `consumed` is invoked.
                let frame_res = unsafe {
                    copy_strided_nv12(y_ptr, uv_ptr, w, h, stride, stride_ch, pts, Colour::VIDEO)
                };
                // SAFETY: Always return picture buffer ownership to `dec_inst`.
                let cons_rc = unsafe { O::consumed(&self.api, self.dec_inst, &raw const pic) };
                let frame = frame_res?;
                if cons_rc != DEC_OK {
                    return Err(MediaError::Decode(format!(
                        "{}DecoderConsumed failed (rc={cons_rc})",
                        O::codec_name()
                    )));
                }
                ready.push_back(frame);
                continue;
            }
            if rc == DEC_OK || rc == DEC_END_OF_STREAM || rc == DEC_FLUSHED || rc == DEC_ABORTED {
                break;
            }
            return Err(MediaError::Decode(format!(
                "{}DecoderGetFrame failed (rc={rc})",
                O::codec_name()
            )));
        }
        Ok(())
    }

    fn flush(
        &mut self,
        ready: &mut VecDeque<MediaFrame>,
        next_pts: &mut i64,
    ) -> Result<(), MediaError> {
        // SAFETY: Valid open video decoder instance.
        unsafe { O::flush(&self.api, self.dec_inst)? };
        self.drain_ready(ready, next_pts)
    }
}

impl<O: VideoCodecOps> Drop for VideoSession<O> {
    fn drop(&mut self) {
        // Free stream buffer while `p_dwl` is still alive, before closing `dec_inst`.
        free_dwl_stream(&self.api, self.p_dwl, &mut self.stream_buf);
        if !self.dec_inst.is_null() {
            // SAFETY: Matches successful `Open` in `VideoSession::open`.
            unsafe {
                O::close(&self.api, &raw mut *self.param, self.dec_inst);
            }
            self.dec_inst = std::ptr::null_mut();
        }
    }
}

enum SessionState {
    Jpeg(Box<JpegSession>),
    H264(Box<VideoSession<H264Ops>>),
    Hevc(Box<VideoSession<HevcOps>>),
}

// SAFETY: `SessionState` owns its decoder instance and buffers exclusively; never shared across threads.
unsafe impl Send for SessionState {}

/// Hardware Gaudi 2 VDEC decoder session backed by dynamically loaded `libhvldec.so`.
pub struct HvldecDecoder {
    api: Arc<HvldecApi>,
    codec: MediaCodec,
    opts: HvldecSessionOptions,
    state: SessionState,
    ready_frames: VecDeque<MediaFrame>,
    next_pts: i64,
    flushed: bool,
}

impl std::fmt::Debug for HvldecDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HvldecDecoder")
            .field("library_path", &self.api.library_path())
            .field("codec", &self.codec)
            .field("opts", &self.opts)
            .field("queued_frames", &self.ready_frames.len())
            .field("flushed", &self.flushed)
            .finish()
    }
}

impl HvldecDecoder {
    /// Opens a hardware VDEC decoder session using default host-RAM-backed [`HvldecSessionOptions`].
    pub fn new(codec: MediaCodec, api: Option<Arc<HvldecApi>>) -> Result<Self, MediaError> {
        Self::open(codec, api, HvldecSessionOptions::default())
    }

    /// Opens a hardware VDEC decoder session configured with explicit [`HvldecSessionOptions`].
    pub fn open(
        codec: MediaCodec,
        api: Option<Arc<HvldecApi>>,
        opts: HvldecSessionOptions,
    ) -> Result<Self, MediaError> {
        // TODO(rusty-bends-overhaul): A shared id must fit the decoder ABI.
        // Only an explicit standalone session may pass the uninitialized id.
        if opts.shared_syn_device_id.is_some_and(|id| i32::try_from(id).is_err()) {
            return Err(MediaError::Unsupported("invalid shared Synapse device id".into()));
        }
        let Some(api) = api else {
            return Err(MediaError::BackendUnavailable(
                "libhvldec.so is not present in this runtime environment".to_string(),
            ));
        };
        let state = match codec {
            MediaCodec::Jpeg => SessionState::Jpeg(Box::new(JpegSession::open(Arc::clone(&api), opts)?)),
            MediaCodec::H264 => {
                SessionState::H264(Box::new(VideoSession::<H264Ops>::open(Arc::clone(&api), opts)?))
            }
            MediaCodec::Hevc => {
                SessionState::Hevc(Box::new(VideoSession::<HevcOps>::open(Arc::clone(&api), opts)?))
            }
            MediaCodec::Vp9 => {
                return Err(MediaError::Unsupported(
                    "VP9 hardware decode is not yet wired in HvldecDecoder".to_string(),
                ));
            }
        };
        Ok(Self {
            api,
            codec,
            opts,
            state,
            ready_frames: VecDeque::new(),
            next_pts: 0,
            flushed: false,
        })
    }

    pub fn codec(&self) -> MediaCodec {
        self.codec
    }

    pub fn options(&self) -> HvldecSessionOptions {
        self.opts
    }

    pub fn backend_path(&self) -> Option<&str> {
        Some(self.api.library_path())
    }
}

impl MediaDecoder for HvldecDecoder {
    fn push_packet(&mut self, packet: &[u8]) -> Result<(), MediaError> {
        self.flushed = false;
        match &mut self.state {
            SessionState::Jpeg(s) => {
                let pts = self.next_pts;
                self.next_pts = self.next_pts.saturating_add(1);
                let frame = s.decode_jpeg(packet, pts)?;
                self.ready_frames.push_back(frame);
                Ok(())
            }
            SessionState::H264(s) => {
                s.push_packet(packet, &mut self.ready_frames, &mut self.next_pts)
            }
            SessionState::Hevc(s) => {
                s.push_packet(packet, &mut self.ready_frames, &mut self.next_pts)
            }
        }
    }

    fn pull_frame(&mut self) -> Result<Option<MediaFrame>, MediaError> {
        Ok(self.ready_frames.pop_front())
    }

    fn flush(&mut self) -> Result<(), MediaError> {
        if self.flushed {
            return Ok(());
        }
        match &mut self.state {
            SessionState::Jpeg(_) => {}
            SessionState::H264(s) => {
                s.flush(&mut self.ready_frames, &mut self.next_pts)?;
            }
            SessionState::Hevc(s) => {
                s.flush(&mut self.ready_frames, &mut self.next_pts)?;
            }
        }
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

    #[test]
    fn abi_struct_sizes_and_defaults_match_verified_offsets() {
        assert_eq!(std::mem::size_of::<DwlLinearMem>(), 0x20);
        assert_eq!(std::mem::size_of::<HvlDeviceParam>(), 0x18);
        assert_eq!(std::mem::size_of::<PpUnitConfigBuf>(), 0xc4);
        assert_eq!(std::mem::size_of::<HvlJpegParamBuf>(), 0x840);
        assert_eq!(std::mem::size_of::<JpegDecInputBuf>(), 0xc0);
        assert_eq!(std::mem::size_of::<JpegDecImageInfoBuf>(), 0x48);
        assert_eq!(std::mem::size_of::<JpegDecConfigBuf>(), 0x430);
        assert_eq!(std::mem::size_of::<JpegDecOutputBuf>(), 0x2e0);
        assert_eq!(std::mem::size_of::<HvlH264ParamBuf>(), 0x580);
        assert_eq!(std::mem::size_of::<H264DecInputBuf>(), 0xc0);
        assert_eq!(std::mem::size_of::<H264DecOutputBuf>(), 0x40);
        assert_eq!(std::mem::size_of::<H264DecPictureBuf>(), 0x178);
        assert_eq!(std::mem::size_of::<HvlHevcParamBuf>(), 0x380);
        assert_eq!(std::mem::size_of::<HevcDecInputBuf>(), 0x80);
        assert_eq!(std::mem::size_of::<HevcDecOutputBuf>(), 0x40);
        assert_eq!(std::mem::size_of::<HevcDecPictureBuf>(), 0x1c8);

        let opts = HvldecSessionOptions::default();
        assert!(opts.use_host_ram);
        assert_eq!(opts.shared_syn_device_id, None);
        assert!(opts.jpeg_output_rgb);

        let mut h264_param = HvlH264ParamBuf::zeroed();
        H264Ops::init_param(&mut h264_param, opts);
        assert_eq!(h264_param.read_u32(0x30), DEC_OUT_FRM_RASTER_SCAN);
        assert_eq!(h264_param.read_u32(0xb0), 1);
        assert_eq!(h264_param.read_struct::<HvlDeviceParam>(0x548).device_id, DEVICE_ID_UNINITIALIZED);

        let mut hevc_param = HvlHevcParamBuf::zeroed();
        HevcOps::init_param(
            &mut hevc_param,
            HvldecSessionOptions {
                shared_syn_device_id: Some(0),
                ..opts
            },
        );
        assert_eq!(hevc_param.read_u32(0x2c), DEC_OUT_FRM_RASTER_SCAN);
        assert_eq!(hevc_param.read_u32(0x3c), 1);
        let shared = hevc_param.read_struct::<HvlDeviceParam>(0x348);
        assert_eq!(shared.device_id, 0);
        assert_eq!(shared.ref_count, 1);
    }

    #[test]
    fn invalid_shared_device_cannot_select_standalone_open() {
        for codec in [MediaCodec::Jpeg, MediaCodec::H264, MediaCodec::Hevc] {
            let opts = HvldecSessionOptions {
                shared_syn_device_id: Some(u32::MAX),
                ..Default::default()
            };
            assert!(matches!(
                HvldecDecoder::open(codec, None, opts),
                Err(MediaError::Unsupported(_))
            ));
        }
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn query_synapse_hbm_free_total(dev_id: u32) -> Option<(u64, u64)> {
        type SynGetMemInfoFn = unsafe extern "C" fn(u32, *mut u64, *mut u64) -> c_int;
        for path in ["/usr/lib/habanalabs/libSynapse.so", "libSynapse.so"] {
            let Ok(c_path) = CString::new(path) else {
                continue;
            };
            // SAFETY: Dynamic read-only lookup for memory info on an already-acquired device.
            let h = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            crate::signals::reassert();
            if h.is_null() {
                continue;
            }
            let info_fn: Result<SynGetMemInfoFn, _> = unsafe { lookup_raw(h, "synDeviceGetMemoryInfo") };
            let out = if let Ok(f) = info_fn {
                let mut free = 0u64;
                let mut total = 0u64;
                let rc = unsafe { f(dev_id, &raw mut free, &raw mut total) };
                if rc == 0 {
                    Some((free, total))
                } else {
                    None
                }
            } else {
                None
            };
            unsafe {
                dlclose(h);
            }
            if out.is_some() {
                return out;
            }
        }
        None
    }

    fn fixture_path(file: &str) -> std::path::PathBuf {
        let dir = std::env::var("VDEC_SLICE3_FIXTURE_DIR")
            .expect("VDEC_SLICE3_FIXTURE_DIR must be set for live hardware fixture tests");
        std::path::PathBuf::from(dir).join(file)
    }

    fn pixel_diff_stats(a: &[u8], b: &[u8]) -> (u8, f64, usize, [u8; 3]) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0u8;
        let mut sum_abs = 0u64;
        let mut exact = 0usize;
        let mut ch_max = [0u8; 3];
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            let d = x.abs_diff(y);
            if d == 0 {
                exact += 1;
            }
            if d > max_abs {
                max_abs = d;
            }
            let c = i % 3;
            if d > ch_max[c] {
                ch_max[c] = d;
            }
            sum_abs += u64::from(d);
        }
        (max_abs, sum_abs as f64 / a.len() as f64, exact, ch_max)
    }

    fn measure_hbm_delta_mib(before: Option<(u64, u64)>, after: Option<(u64, u64)>) -> String {
        match (before, after) {
            (Some((f0, tot)), Some((f1, _))) => {
                let used_delta = f0 as i128 - f1 as i128;
                format!(
                    "{:.3} MiB (free {:.2} -> {:.2} GiB / total {:.2} GiB)",
                    used_delta as f64 / (1024.0 * 1024.0),
                    f0 as f64 / (1024.0 * 1024.0 * 1024.0),
                    f1 as f64 / (1024.0 * 1024.0 * 1024.0),
                    tot as f64 / (1024.0 * 1024.0 * 1024.0),
                )
            }
            _ => "unavailable".to_string(),
        }
    }

    #[test]
    #[ignore = "Requires exclusive live Gaudi 2 card access via card queue"]
    fn hw_gaudi2_jpeg_1080p_single_and_batch_vs_cpu() {
        let api = Arc::new(HvldecApi::load().expect("HvldecApi::load must succeed on card host"));
        eprintln!("HVLDEC_LIB={}", api.library_path());
        assert!(api.library_path().contains("libhvldec.so"));

        let jpeg_path = fixture_path("sample_1080p.jpg");
        let jpeg_bytes = std::fs::read(&jpeg_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", jpeg_path.display()));
        let limits = DecodeLimits {
            max_pixels: 8192 * 8192,
        };
        let cpu = CpuImageDecoder::new(limits);

        // CPU single + 16-image batch benchmark
        let t0 = std::time::Instant::now();
        let cpu_single = cpu.decode_still(&jpeg_bytes).unwrap();
        let cpu_single_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let cpu_rgb = cpu_single.into_rgb8().unwrap();
        let cpu_hash = fnv1a64(&cpu_rgb);

        let t_batch_cpu = std::time::Instant::now();
        for _ in 0..16 {
            let f = cpu.decode_still(&jpeg_bytes).unwrap();
            assert_eq!(f.surface.width, 1920);
        }
        let cpu_batch16_ms = t_batch_cpu.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "CPU JPEG 1080p: single={cpu_single_ms:.3} ms, batch16={cpu_batch16_ms:.3} ms ({:.3} ms/img), hash=0x{cpu_hash:016x}",
            cpu_batch16_ms / 16.0
        );

        // Hardware JPEG: test RGB888 output then NV12 -> nv12_to_rgb8 output
        for jpeg_output_rgb in [true, false] {
            let label = if jpeg_output_rgb { "HW-RGB888" } else { "HW-NV12->RGB8" };
            let opts = HvldecSessionOptions {
                use_host_ram: true,
                shared_syn_device_id: None,
                jpeg_output_rgb,
            };
            let mut dec = HvldecDecoder::open(MediaCodec::Jpeg, Some(Arc::clone(&api)), opts)
                .unwrap_or_else(|e| panic!("{label} open failed: {e}"));
            let hbm_open = query_synapse_hbm_free_total(0);

            let t_cold = std::time::Instant::now();
            dec.push_packet(&jpeg_bytes).unwrap();
            let frame0 = dec.pull_frame().unwrap().expect("JPEG must emit 1 frame");
            let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
            let hbm_after = query_synapse_hbm_free_total(0);

            assert_eq!(frame0.surface.width, 1920);
            assert_eq!(frame0.surface.height, 1080);
            let hw_rgb0 = frame0.into_rgb8().unwrap();
            assert_eq!(hw_rgb0.len(), cpu_rgb.len());

            // Warm single & 16-image sequential batch
            let t_warm = std::time::Instant::now();
            dec.push_packet(&jpeg_bytes).unwrap();
            let _ = dec.pull_frame().unwrap().unwrap();
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

            let t_b = std::time::Instant::now();
            for _ in 0..16 {
                dec.push_packet(&jpeg_bytes).unwrap();
                let f = dec.pull_frame().unwrap().expect("JPEG batch frame");
                assert_eq!(f.surface.width, 1920);
                assert_eq!(f.surface.height, 1080);
            }
            let batch16_ms = t_b.elapsed().as_secs_f64() * 1000.0;

            let (max_abs, mean_abs, exact, ch_max) = pixel_diff_stats(&cpu_rgb, &hw_rgb0);
            let hw_hash = fnv1a64(&hw_rgb0);
            let min_px = *hw_rgb0.iter().min().unwrap();
            let max_px = *hw_rgb0.iter().max().unwrap();
            assert!(max_px > min_px, "{label} produced flat image");

            eprintln!(
                "{label} JPEG 1080p: cold={cold_ms:.3} ms, warm={warm_ms:.3} ms, batch16={batch16_ms:.3} ms ({:.3} ms/img), \
                 diff(max={max_abs} ch={ch_max:?}, mean={mean_abs:.4}, exact={exact}/{}), px=[{min_px}..{max_px}], hash=0x{hw_hash:016x}, hbm_delta={}",
                batch16_ms / 16.0,
                hw_rgb0.len(),
                measure_hbm_delta_mib(hbm_open, hbm_after),
            );
            drop(dec);
        }
    }

    #[test]
    #[ignore = "Requires exclusive live Gaudi 2 card access via card queue"]
    fn hw_gaudi2_h264_mp4_end_to_end() {
        run_hw_video_mp4_e2e("sample_1080p_h264.mp4", MediaCodec::H264);
    }

    #[test]
    #[ignore = "Requires exclusive live Gaudi 2 card access via card queue"]
    fn hw_gaudi2_hevc_mp4_end_to_end() {
        run_hw_video_mp4_e2e("sample_1080p_hevc.mp4", MediaCodec::Hevc);
    }

    fn run_hw_video_mp4_e2e(file_name: &str, expected_codec: MediaCodec) {
        let api = Arc::new(HvldecApi::load().expect("HvldecApi::load must succeed on card host"));
        let mp4_path = fixture_path(file_name);
        let mp4_bytes = std::fs::read(&mp4_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", mp4_path.display()));
        let track = crate::media::mp4::demux_mp4_video(&mp4_bytes).unwrap();
        assert_eq!(track.codec, expected_codec);
        assert_eq!((track.width, track.height), (1920, 1080));
        assert!(!track.samples.is_empty());

        let mut dec = HvldecDecoder::open(
            track.codec,
            Some(Arc::clone(&api)),
            HvldecSessionOptions {
                use_host_ram: true,
                shared_syn_device_id: None,
                jpeg_output_rgb: false,
            },
        )
        .unwrap_or_else(|e| panic!("{expected_codec:?} open failed: {e}"));
        let hbm_open = query_synapse_hbm_free_total(0);

        let t0 = std::time::Instant::now();
        let mut rgb_frames: Vec<Vec<u8>> = Vec::with_capacity(track.samples.len());
        let mut pull_all = |dec: &mut HvldecDecoder| {
            while let Some(frame) = dec.pull_frame().unwrap() {
                assert_eq!(frame.surface.width, 1920);
                assert_eq!(frame.surface.height, 1080);
                let rgb = frame.into_rgb8().unwrap();
                assert_eq!(rgb.len(), 1920 * 1080 * 3);
                rgb_frames.push(rgb);
            }
        };

        for idx in 0..track.samples.len() {
            let pkt = track.extract_annex_b_sample(idx, &mp4_bytes, true).unwrap();
            dec.push_packet(&pkt).unwrap();
            pull_all(&mut dec);
        }
        dec.flush().unwrap();
        pull_all(&mut dec);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let hbm_after = query_synapse_hbm_free_total(0);

        assert_eq!(
            rgb_frames.len(),
            track.samples.len(),
            "{expected_codec:?} frame count mismatch: got {}, expected {}",
            rgb_frames.len(),
            track.samples.len()
        );
        let f0 = &rgb_frames[0];
        let flast = rgb_frames.last().unwrap();
        let min0 = *f0.iter().min().unwrap();
        let max0 = *f0.iter().max().unwrap();
        assert!(max0 > min0, "{expected_codec:?} first frame pixels are uniform {min0}");
        let h0 = fnv1a64(f0);
        let hlast = fnv1a64(flast);
        let fps = (rgb_frames.len() as f64) / (elapsed_ms / 1000.0);

        eprintln!(
            "HW {:?} MP4 E2E ({}x{}): frames={}/{}, elapsed={elapsed_ms:.3} ms ({:.3} ms/frame, {fps:.1} fps), px0=[{min0}..{max0}], hash0=0x{h0:016x}, hash_last=0x{hlast:016x}, hbm_delta={}",
            expected_codec,
            track.width,
            track.height,
            rgb_frames.len(),
            track.samples.len(),
            elapsed_ms / rgb_frames.len() as f64,
            measure_hbm_delta_mib(hbm_open, hbm_after),
        );
        drop(dec);

        // Also validate full `MediaRuntime::decode_mp4_video` path with default `--vdec-split 0,1`.
        let rt = crate::media::MediaRuntime::init(&crate::media::VdecConfig::default(), Some(0), 32)
            .expect("MediaRuntime::init must succeed");
        let kept = vec![0usize, track.samples.len() - 1];
        let rt = std::sync::Mutex::new(rt);
        let kept_imgs = crate::media::MediaRuntime::decode_mp4_video(&rt, &mp4_bytes, &kept, &Ok, &|| false).unwrap();
        assert_eq!(kept_imgs.len(), 2);
        assert_eq!(fnv1a64(&kept_imgs[0].data), h0);
        assert_eq!(fnv1a64(&kept_imgs[1].data), hlast);
    }
}

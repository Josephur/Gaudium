//! Hardware-agnostic media buffers (`MediaSurface`), split HBM/Host-RAM buffer pools
//! (`SplitMediaPool`), and `core::hbm` / `MemReport` budget accounting.
//!
//! Designed cleanly for both current VLM image/video decoding (`MediaDirection::Decode`) and
//! future Gaudi 2 video generation (`MediaDirection::Encode`).

use std::fmt;

use crate::core::hbm::HbmLedgerGuard;
use crate::verified::HbmCat;
use crate::core::vdec::{
    plan_vdec_pool, VdecPoolPlanResult, VdecSlotError, VdecSlotGuard, VDEC_POOL_ALIGN_BYTES,
};
use crate::engine::mem_report::MemReport;
use crate::hostmem::{AnonMap, HostMemory};
use crate::media::config::VdecConfig;

/// Hardware VDEC DMA alignment requirement (128 bytes).
pub const VDEC_SURFACE_ALIGN_BYTES: usize = 128;

/// Direction of a media codec operation on a [`MediaSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaDirection {
    Decode,
    Encode,
}

/// Uncompressed pixel layout of a decoded or pre-encode [`MediaSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Semi-planar 4:2:0 Y + interleaved UV (native Gaudi 2 VDEC / rotator output).
    Nv12,
    /// Planar 4:2:0 Y + U + V.
    I420,
    /// Packed 8-bit RGB (`width * height * 3` bytes, bit-exact with `vision::preprocess::RgbImage`).
    Rgb8,
    /// Three-channel BF16 tensor surface (`width * height * 3 * 2` bytes) for direct HPU/VLM input.
    Bf16,
}

impl PixelFormat {
    /// Minimum row stride in bytes for plane 0 (luma / packed pixels).
    pub fn default_stride(self, width: u32) -> Option<u32> {
        match self {
            Self::Nv12 | Self::I420 => Some(width),
            Self::Rgb8 => width.checked_mul(3),
            Self::Bf16 => width.checked_mul(6),
        }
    }

    /// Total byte size of a contiguous frame of `(width, height)`.
    pub fn frame_byte_len(self, width: u32, height: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        if w == 0 || h == 0 {
            return None;
        }
        match self {
            Self::Nv12 | Self::I420 => {
                let luma = w.checked_mul(h)?;
                let cw = w.div_ceil(2);
                let ch = h.div_ceil(2);
                let chroma = cw.checked_mul(ch)?.checked_mul(2)?;
                luma.checked_add(chroma)
            }
            Self::Rgb8 => w.checked_mul(h)?.checked_mul(3),
            Self::Bf16 => w.checked_mul(h)?.checked_mul(6),
        }
    }
}

/// Optional callback invoked before a mapped buffer's virtual memory is released.
pub type UnmapHook = Box<dyn FnOnce(u64) + Send + Sync>;

/// Anonymously mmapped, page- & 128B-aligned host buffer optionally mapped into the
/// Gaudi 2 device VA space via HMMU (`hlthunk_host_memory_map` / `synHostMap`).
pub struct HostMappedBuffer {
    map: AnonMap,
    used_bytes: usize,
    device_va: Option<u64>,
    unmap_hook: Option<UnmapHook>,
}

impl HostMappedBuffer {
    /// Allocates an anonymous 2 MiB-aligned mapping for at least `size` bytes.
    pub fn allocate(size: usize) -> Result<Self, String> {
        if size == 0 {
            return Err("cannot allocate zero-sized HostMappedBuffer".to_string());
        }
        let mapped_len = AnonMap::mapped_len(size as u64);
        let mem = HostMemory::read();
        let mut leave = mem.admit("vdec host-mapped surface", mapped_len)?;
        let map = AnonMap::new(size as u64, &mut leave)?;
        Ok(Self {
            map,
            used_bytes: size,
            device_va: None,
            unmap_hook: None,
        })
    }

    /// Attaches a device virtual address mapping and unmap callback (run before `munmap` on drop).
    pub fn attach_device_mapping(&mut self, device_va: u64, unmap: UnmapHook) {
        if let (Some(old_va), Some(old_unmap)) = (self.device_va.take(), self.unmap_hook.take()) {
            old_unmap(old_va);
        }
        self.device_va = Some(device_va);
        self.unmap_hook = Some(unmap);
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn capacity_bytes(&self) -> usize {
        self.map.len()
    }

    pub fn device_va(&self) -> Option<u64> {
        self.device_va
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.map.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.map.as_mut_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `used_bytes <= map.len()` and mapping is valid for `self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr(), self.used_bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `used_bytes <= map.len()` and exclusive borrow via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.map.as_mut_ptr(), self.used_bytes) }
    }

    pub fn is_128b_aligned(&self) -> bool {
        (self.map.as_ptr() as usize).is_multiple_of(VDEC_SURFACE_ALIGN_BYTES)
    }
}

impl fmt::Debug for HostMappedBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostMappedBuffer")
            .field("used_bytes", &self.used_bytes)
            .field("capacity_bytes", &self.map.len())
            .field("device_va", &self.device_va)
            .finish()
    }
}

impl Drop for HostMappedBuffer {
    fn drop(&mut self) {
        if let (Some(va), Some(unmap)) = (self.device_va.take(), self.unmap_hook.take()) {
            unmap(va);
        }
        // `self.map` (`AnonMap`) unmaps itself next in field drop order.
    }
}

/// Memory backing for a [`MediaSurface`].
pub enum SurfaceBacking {
    /// Device HBM allocation reachable by VDEC, Rotator, TPC, and MME directly.
    Hbm {
        device_va: u64,
        size: usize,
        free_hook: Option<UnmapHook>,
    },
    /// 128B-aligned, page-rounded anonymous host RAM optionally mapped into device VA via HMMU.
    HostMapped(HostMappedBuffer),
    /// Plain CPU heap buffer (`Vec<u8>`), used by CPU software decoders.
    HostRam(Vec<u8>),
}

impl fmt::Debug for SurfaceBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hbm {
                device_va, size, ..
            } => f
                .debug_struct("Hbm")
                .field("device_va", device_va)
                .field("size", size)
                .finish(),
            Self::HostMapped(buf) => f.debug_tuple("HostMapped").field(buf).finish(),
            Self::HostRam(v) => f.debug_struct("HostRam").field("len", &v.len()).finish(),
        }
    }
}

impl Drop for SurfaceBacking {
    fn drop(&mut self) {
        if let Self::Hbm {
            device_va,
            free_hook,
            ..
        } = self
        {
            if let Some(free) = free_hook.take() {
                free(*device_va);
            }
        }
    }
}

impl SurfaceBacking {
    pub fn size_bytes(&self) -> usize {
        match self {
            Self::Hbm { size, .. } => *size,
            Self::HostMapped(b) => b.used_bytes(),
            Self::HostRam(v) => v.len(),
        }
    }

    pub fn device_va(&self) -> Option<u64> {
        match self {
            Self::Hbm { device_va, .. } => Some(*device_va),
            Self::HostMapped(b) => b.device_va(),
            Self::HostRam(_) => None,
        }
    }

    pub fn as_host_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Hbm { .. } => None,
            Self::HostMapped(b) => Some(b.as_slice()),
            Self::HostRam(v) => Some(v.as_slice()),
        }
    }

    pub fn as_host_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Hbm { .. } => None,
            Self::HostMapped(b) => Some(b.as_mut_slice()),
            Self::HostRam(v) => Some(v.as_mut_slice()),
        }
    }

    pub fn is_128b_aligned(&self) -> bool {
        match self {
            Self::Hbm { device_va, .. } => (*device_va as usize).is_multiple_of(VDEC_SURFACE_ALIGN_BYTES),
            Self::HostMapped(b) => b.is_128b_aligned(),
            Self::HostRam(v) => (v.as_ptr() as usize).is_multiple_of(VDEC_SURFACE_ALIGN_BYTES),
        }
    }
}

/// Geometry and role metadata for requesting a [`MediaSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaSurfaceSpec {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub direction: MediaDirection,
    pub slot_id: Option<u64>,
}

/// Generic decode/encode surface abstraction bridging VDEC/Rotator hardware and CPU pipelines.
#[derive(Debug)]
pub struct MediaSurface {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub direction: MediaDirection,
    pub backing: SurfaceBacking,
    pub slot_id: Option<u64>,
}

impl MediaSurface {
    /// Creates a CPU heap-backed surface cleanly validated for `format`, `width`, and `height`.
    pub fn from_host_ram(
        width: u32,
        height: u32,
        format: PixelFormat,
        direction: MediaDirection,
        data: Vec<u8>,
    ) -> Result<Self, String> {
        let min_stride = format
            .default_stride(width)
            .ok_or_else(|| "invalid surface width".to_string())?;
        let expected = format
            .frame_byte_len(width, height)
            .ok_or_else(|| "invalid surface dimensions".to_string())?;
        if data.len() < expected {
            return Err(format!(
                "surface buffer too small: got {} bytes, expected at least {expected}",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            stride: min_stride,
            format,
            direction,
            backing: SurfaceBacking::HostRam(data),
            slot_id: None,
        })
    }
}

/// Callback that maps a host pointer range `[ptr, ptr + len)` into device VA space.
pub type HostDeviceMapper<'a> =
    &'a dyn Fn(*mut u8, usize) -> Result<(u64, UnmapHook), String>;

/// Split HBM + Host-RAM media pool planned and guarded by `verified/vdec.bend`.
#[derive(Debug)]
pub struct SplitMediaPool {
    plan: VdecPoolPlanResult,
    slots: VdecSlotGuard,
    hbm_bytes_used: u64,
    host_bytes_used: u64,
}

impl SplitMediaPool {
    /// Creates a pool whose HBM/host split is partitioned by [`plan_vdec_pool`] and whose
    /// DPB/frame slot capacity is bounded by [`VdecSlotGuard`].
    pub fn new(
        cfg: &VdecConfig,
        usable_hbm_margin: u64,
        slot_capacity: u64,
    ) -> Result<Self, String> {
        let plan = plan_vdec_pool(
            cfg.pool_bytes,
            cfg.hbm_bps,
            usable_hbm_margin,
            VDEC_POOL_ALIGN_BYTES,
        )?;
        Ok(Self {
            plan,
            slots: VdecSlotGuard::new(slot_capacity),
            hbm_bytes_used: 0,
            host_bytes_used: 0,
        })
    }

    pub fn plan(&self) -> VdecPoolPlanResult {
        self.plan
    }

    pub fn hbm_bytes(&self) -> u64 {
        self.plan.hbm_bytes
    }

    pub fn host_bytes(&self) -> u64 {
        self.plan.host_bytes
    }

    pub fn total_bytes(&self) -> u64 {
        self.plan.total_bytes
    }

    pub fn hbm_bytes_used(&self) -> u64 {
        self.hbm_bytes_used
    }

    pub fn host_bytes_used(&self) -> u64 {
        self.host_bytes_used
    }

    pub fn allocated_slots(&self) -> u64 {
        self.slots.allocated()
    }

    pub fn free_slots(&self) -> u64 {
        self.slots.free()
    }

    pub fn capacity_slots(&self) -> u64 {
        self.slots.capacity()
    }

    pub fn can_acquire_slots(&self, req: u64) -> bool {
        self.slots.can_acquire(req)
    }

    pub fn can_release_slots(&self, rel: u64) -> bool {
        self.slots.can_release(rel)
    }

    /// Acquires `slots` frame/DPB slots explicitly using the verified [`VdecSlotGuard`].
    pub fn acquire_slots(&mut self, count: u64) -> Result<(), VdecSlotError> {
        self.slots.acquire(count)
    }

    /// Releases `count` frame/DPB slots back into the verified pool.
    pub fn release_slots(&mut self, count: u64) -> Result<(), VdecSlotError> {
        self.slots.release(count)
    }

    /// Reserves `bytes` out of the planned HBM share and constructs an HBM-backed surface.
    pub fn register_hbm_surface(
        &mut self,
        spec: MediaSurfaceSpec,
        device_va: u64,
        allocated_bytes: usize,
        free_hook: Option<UnmapHook>,
    ) -> Result<MediaSurface, String> {
        let min_bytes = validate_surface_spec(&spec)?;
        if allocated_bytes < min_bytes {
            return Err(format!(
                "HBM surface size {allocated_bytes} below required {min_bytes} bytes"
            ));
        }
        let next_hbm = self
            .hbm_bytes_used
            .checked_add(allocated_bytes as u64)
            .ok_or_else(|| "HBM pool byte counter overflow".to_string())?;
        if next_hbm > self.plan.hbm_bytes {
            return Err(format!(
                "VDEC HBM share exhausted: need {allocated_bytes}, only {} remaining of {}",
                self.plan.hbm_bytes.saturating_sub(self.hbm_bytes_used),
                self.plan.hbm_bytes
            ));
        }
        self.slots.acquire(1).map_err(|e| e.to_string())?;
        self.hbm_bytes_used = next_hbm;
        Ok(MediaSurface {
            width: spec.width,
            height: spec.height,
            stride: spec.stride,
            format: spec.format,
            direction: spec.direction,
            backing: SurfaceBacking::Hbm {
                device_va,
                size: allocated_bytes,
                free_hook,
            },
            slot_id: spec.slot_id,
        })
    }

    /// Allocates one page- & 128B-aligned host-mapped surface out of `host_bytes`, acquiring one
    /// verified DPB/frame slot and optionally mapping it into the device HMMU VA space.
    pub fn allocate_host_surface(
        &mut self,
        spec: MediaSurfaceSpec,
        mapper: Option<HostDeviceMapper<'_>>,
    ) -> Result<MediaSurface, String> {
        let byte_len = validate_surface_spec(&spec)?;
        let byte_len_u64 = byte_len as u64;
        const HUGE_PAGE_GUARD: u64 = 2 * 1024 * 1024;
        if byte_len_u64 > u64::MAX - HUGE_PAGE_GUARD {
            return Err(format!(
                "surface size {byte_len_u64} overflows {HUGE_PAGE_GUARD}-byte huge-page mapping alignment"
            ));
        }
        // Charge the exact AnonMap huge-page mapped length so admission, pool accounting, and
        // HMMU mapping use one consistent byte count.
        let aligned_len = AnonMap::mapped_len(byte_len_u64);
        let next_host = self
            .host_bytes_used
            .checked_add(aligned_len)
            .ok_or_else(|| "host media pool byte counter overflow".to_string())?;
        if next_host > self.plan.host_bytes {
            return Err(format!(
                "VDEC host media pool exhausted: need {aligned_len}, only {} remaining of {}",
                self.plan.host_bytes.saturating_sub(self.host_bytes_used),
                self.plan.host_bytes
            ));
        }

        self.slots.acquire(1).map_err(|e| e.to_string())?;
        let alloc_res = (|| -> Result<HostMappedBuffer, String> {
            let mut buf = HostMappedBuffer::allocate(byte_len)?;
            if let Some(map_fn) = mapper {
                let (va, hook) = map_fn(buf.as_mut_ptr(), buf.capacity_bytes())?;
                buf.attach_device_mapping(va, hook);
            }
            Ok(buf)
        })();

        match alloc_res {
            Ok(buf) => {
                self.host_bytes_used = next_host;
                Ok(MediaSurface {
                    width: spec.width,
                    height: spec.height,
                    stride: spec.stride,
                    format: spec.format,
                    direction: spec.direction,
                    backing: SurfaceBacking::HostMapped(buf),
                    slot_id: spec.slot_id,
                })
            }
            Err(err) => {
                let _ = self.slots.release(1);
                Err(err)
            }
        }
    }
}

fn validate_surface_spec(spec: &MediaSurfaceSpec) -> Result<usize, String> {
    let min_stride = spec
        .format
        .default_stride(spec.width)
        .ok_or_else(|| "surface stride overflows u32".to_string())?;
    if spec.stride < min_stride {
        return Err(format!(
            "surface stride {} smaller than minimum {} for width {}",
            spec.stride, min_stride, spec.width
        ));
    }
    let base_bytes = spec
        .format
        .frame_byte_len(spec.width, spec.height)
        .ok_or_else(|| "invalid zero or overflowing surface dimensions".to_string())?;
    if spec.stride == min_stride {
        return Ok(base_bytes);
    }
    let h = usize::try_from(spec.height).map_err(|_| "height overflows usize".to_string())?;
    let s = usize::try_from(spec.stride).map_err(|_| "stride overflows usize".to_string())?;
    match spec.format {
        PixelFormat::Nv12 | PixelFormat::I420 => {
            let luma = s.checked_mul(h).ok_or_else(|| "luma overflows".to_string())?;
            let ch = h.div_ceil(2);
            let chroma = s.checked_mul(ch).ok_or_else(|| "chroma overflows".to_string())?;
            luma.checked_add(chroma)
                .ok_or_else(|| "YUV surface overflows".to_string())
        }
        PixelFormat::Rgb8 | PixelFormat::Bf16 => s
            .checked_mul(h)
            .ok_or_else(|| "packed surface overflows".to_string()),
    }
}

/// Plans the VDEC HBM vs Host-RAM pool within the remaining `usable_hbm_bytes - ledger.total_bytes()`
/// margin so weights, KV cache, checkpoints, and scratch always win over optional VDEC HBM.
pub fn plan_vdec_in_hbm_ledger(
    ledger: &HbmLedgerGuard,
    usable_hbm_bytes: u64,
    cfg: &VdecConfig,
) -> Result<VdecPoolPlanResult, String> {
    let margin = usable_hbm_bytes.saturating_sub(ledger.total_bytes());
    plan_vdec_pool(cfg.pool_bytes, cfg.hbm_bps, margin, VDEC_POOL_ALIGN_BYTES)
}

/// Records the HBM share of a [`VdecPoolPlanResult`] into [`HbmLedgerGuard`] under
/// `HbmCat::CatOther`.
pub fn record_vdec_in_hbm_ledger(ledger: &mut HbmLedgerGuard, plan: VdecPoolPlanResult) {
    if plan.hbm_bytes > 0 {
        ledger.record(HbmCat::CatOther, plan.hbm_bytes);
    }
}

/// Records any HBM share of `plan` inside [`MemReport`] under `(HbmCat::CatOther, "vdec")`.
pub fn record_vdec_in_mem_report(
    report: &mut MemReport,
    cfg: &VdecConfig,
    plan: VdecPoolPlanResult,
) {
    if plan.hbm_bytes > 0 {
        report.set_source("vdec", format!("vdec split {} bps", cfg.hbm_bps));
        report.add(HbmCat::CatOther, "vdec", "vdec_hbm_pool", plan.hbm_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::config::parse_vdec_split;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn default_split_displaces_zero_hbm_bytes_and_conserves_ledger() {
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, 54 * GIB);
        ledger.record(HbmCat::CatKv, 35 * GIB);
        let usable = 91 * GIB;
        let before = ledger.total_bytes();

        let cfg = VdecConfig::default();
        let plan = plan_vdec_in_hbm_ledger(&ledger, usable, &cfg).unwrap();
        assert_eq!(plan.hbm_bytes, 0);
        assert_eq!(plan.host_bytes, cfg.pool_bytes);

        record_vdec_in_hbm_ledger(&mut ledger, plan);
        assert_eq!(ledger.total_bytes(), before);
    }

    #[test]
    fn tight_hbm_margin_caps_hbm_share_without_reducing_kv() {
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, 54 * GIB);
        ledger.record(HbmCat::CatKv, 35 * GIB + 17);
        let usable = 90 * GIB;
        let remaining_margin = usable - ledger.total_bytes();

        let cfg = VdecConfig {
            hbm_bps: parse_vdec_split("1,0").unwrap(),
            pool_bytes: 2 * GIB,
            ..VdecConfig::default()
        };
        let plan = plan_vdec_in_hbm_ledger(&ledger, usable, &cfg).unwrap();
        assert!(plan.hbm_bytes <= remaining_margin);
        assert_eq!(plan.hbm_bytes + plan.host_bytes, 2 * GIB);

        let before = ledger.total_bytes();
        record_vdec_in_hbm_ledger(&mut ledger, plan);
        assert_eq!(ledger.total_bytes(), before + plan.hbm_bytes);
        assert!(ledger.total_bytes() <= usable);

        let mut report = MemReport::new();
        record_vdec_in_mem_report(&mut report, &cfg, plan);
        assert_eq!(report.total_bytes(), plan.hbm_bytes);
        assert_eq!(report.part_bytes("vdec"), plan.hbm_bytes);
    }

    #[test]
    fn host_mapped_surface_is_128b_aligned_and_runs_unmap_hook_on_drop() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;

        let cfg = VdecConfig {
            pool_bytes: 32 * MIB,
            hbm_bps: 0,
            ..VdecConfig::default()
        };
        let mut pool = SplitMediaPool::new(&cfg, GIB, 2).unwrap();
        let unmapped = Arc::new(AtomicU64::new(0));
        let unmapped_hook = Arc::clone(&unmapped);

        let spec = MediaSurfaceSpec {
            width: 1920,
            height: 1080,
            stride: 1920,
            format: PixelFormat::Nv12,
            direction: MediaDirection::Decode,
            slot_id: Some(7),
        };
        let surface = pool
            .allocate_host_surface(
                spec,
                Some(&|ptr, len| {
                    assert_eq!(ptr as usize % VDEC_SURFACE_ALIGN_BYTES, 0);
                    assert!(len >= 1920 * 1080 * 3 / 2);
                    let hook = Arc::clone(&unmapped_hook);
                    Ok((
                        0xDEAD_BEEF_0000,
                        Box::new(move |va| {
                            hook.store(va, Ordering::SeqCst);
                        }),
                    ))
                }),
            )
            .unwrap();

        assert!(surface.backing.is_128b_aligned());
        assert_eq!(surface.backing.device_va(), Some(0xDEAD_BEEF_0000));
        assert_eq!(pool.allocated_slots(), 1);
        assert_eq!(pool.free_slots(), 1);
        assert!(!pool.can_acquire_slots(2));
        assert!(pool.can_release_slots(1));

        drop(surface);
        assert_eq!(unmapped.load(Ordering::SeqCst), 0xDEAD_BEEF_0000);
        pool.release_slots(1).unwrap();
        assert_eq!(pool.allocated_slots(), 0);
        assert!(pool.release_slots(1).is_err());
    }

    #[test]
    fn allocate_host_surface_rejects_u64_max_alignment_overflow_without_panicking() {
        let cfg = VdecConfig {
            pool_bytes: 32 * MIB,
            hbm_bps: 0,
            ..VdecConfig::default()
        };
        let mut pool = SplitMediaPool::new(&cfg, 0, 0).unwrap();
        let spec = MediaSurfaceSpec {
            width: 1,
            height: 2_863_311_531,
            stride: u32::MAX,
            format: PixelFormat::Nv12,
            direction: MediaDirection::Decode,
            slot_id: None,
        };
        let err = pool.allocate_host_surface(spec, None).unwrap_err();
        assert!(
            err.contains("overflow"),
            "expected clean overflow error without panic, got: {err}"
        );
    }

    #[test]
    fn nv12_to_rgb8_converts_neutral_grey_and_bounds_checks() {
        let (w, h, stride) = (4, 4, 4);
        let mut nv12 = vec![128u8; stride * h * 3 / 2];
        // Neutral grey in BT.601 full/studio: Y=128, U=128, V=128 -> R=G=B=128
        let rgb = nv12_to_rgb8(&nv12, w, h, stride).unwrap();
        assert_eq!(rgb.len(), w * h * 3);
        for px in rgb.chunks_exact(3) {
            assert_eq!(px, &[128, 128, 128]);
        }
        // Truncated buffer must fail cleanly.
        nv12.pop();
        assert!(nv12_to_rgb8(&nv12, w, h, stride).is_err());
    }
}

/// Converts a semi-planar NV12 buffer (`Y` plane of `stride * height` followed by interleaved `UV`
/// plane of `stride * (height / 2)`) into packed 8-bit RGB (`width * height * 3`).
pub fn nv12_to_rgb8(
    nv12: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || stride < width || (height % 2) != 0 {
        return Err(format!(
            "invalid NV12 geometry {width}x{height} (stride {stride})"
        ));
    }
    let y_bytes = stride
        .checked_mul(height)
        .ok_or_else(|| "NV12 Y plane size overflow".to_string())?;
    let uv_rows = height / 2;
    let uv_bytes = stride
        .checked_mul(uv_rows)
        .ok_or_else(|| "NV12 UV plane size overflow".to_string())?;
    let total = y_bytes
        .checked_add(uv_bytes)
        .ok_or_else(|| "NV12 total size overflow".to_string())?;
    if nv12.len() < total {
        return Err(format!(
            "NV12 buffer too short: need {total} bytes, got {}",
            nv12.len()
        ));
    }
    let out_len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "RGB8 output size overflow".to_string())?;
    let mut rgb = vec![0u8; out_len];
    let uv_plane = &nv12[y_bytes..total];
    for row in 0..height {
        let y_row = &nv12[row * stride..row * stride + width];
        let uv_row = &uv_plane[(row / 2) * stride..(row / 2) * stride + width];
        let out_row = &mut rgb[row * width * 3..(row + 1) * width * 3];
        for col in 0..width {
            let y = i32::from(y_row[col]);
            let uv_idx = (col / 2) * 2;
            let u = i32::from(uv_row[uv_idx]) - 128;
            let v = i32::from(uv_row[uv_idx + 1]) - 128;
            let r = (y + ((91_881 * v + 32_768) >> 16)).clamp(0, 255) as u8;
            let g = (y - ((22_554 * u + 46_802 * v + 32_768) >> 16)).clamp(0, 255) as u8;
            let b = (y + ((116_130 * u + 32_768) >> 16)).clamp(0, 255) as u8;
            let dst = col * 3;
            out_row[dst] = r;
            out_row[dst + 1] = g;
            out_row[dst + 2] = b;
        }
    }
    Ok(rgb)
}

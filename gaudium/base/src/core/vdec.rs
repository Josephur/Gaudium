//! Rust Shell wrappers for Gaudi 2 VDEC split buffer planning, codec/hardware routing,
//! and DPB/frame slot pool accounting.
//!
//! All split math, conservation, HBM-margin precedence, codec/bounds routing, and slot
//! pool invariants delegate directly to the build-time verified Bend 2 core (`verified/vdec.bend`).

use std::fmt;

use crate::verified::{
    vdec_codec_hw_supported, vdec_dim_aligned, vdec_dims_ok, vdec_is_hw, vdec_mode_allows_hw,
    vdec_plan_hbm, vdec_plan_host, vdec_plan_pool, vdec_plan_total, vdec_route,
    vdec_slot_acquire, vdec_slot_allocated, vdec_slot_can_acquire, vdec_slot_can_release,
    vdec_slot_free, vdec_slot_init, vdec_slot_release, vdec_slot_total, VdecSlotPool,
};
pub use crate::verified::{VdecCodec, VdecMode, VdecPoolPlan, VdecRoute};

/// Default alignment for split VDEC HBM + host-mapped buffers: 4 KiB page size
/// (also a multiple of the 128-byte linear alignment required by hardware VDEC).
pub const VDEC_POOL_ALIGN_BYTES: u64 = 4096;

/// Full-scale basis points (100% = 10,000 bps).
pub const VDEC_BPS_SCALE: u64 = 10_000;

/// Verified result of partitioning a media pool across device HBM and pinned/mapped host RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdecPoolPlanResult {
    pub hbm_bytes: u64,
    pub host_bytes: u64,
    pub total_bytes: u64,
}

/// Plans a split HBM + host-RAM media buffer pool using the verified `vdec_plan_pool`.
///
/// Context and KV cache always win: `hbm_bytes` never exceeds `usable_hbm_margin`, and any
/// remaining aligned pool capacity is placed in `host_bytes`.
pub fn plan_vdec_pool(
    total_bytes: u64,
    hbm_bps: u64,
    usable_hbm_margin: u64,
    align: u64,
) -> Result<VdecPoolPlanResult, String> {
    let plan = vdec_plan_pool(
        total_bytes,
        hbm_bps,
        VDEC_BPS_SCALE,
        usable_hbm_margin,
        align,
    )
    .ok_or_else(|| format!("VDEC pool size {total_bytes} overflows 64-bit aligned bounds"))?;
    Ok(VdecPoolPlanResult {
        hbm_bytes: vdec_plan_hbm(plan),
        host_bytes: vdec_plan_host(plan),
        total_bytes: vdec_plan_total(plan),
    })
}

/// Codec-specific hardware dimension bounds (kept as tunable Rust parameters, not pinned
/// in sealed Bend laws).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdecDimBounds {
    pub min_w: u64,
    pub min_h: u64,
    pub max_w: u64,
    pub max_h: u64,
    pub dim_align: u64,
}

impl VdecDimBounds {
    /// Default Gaudi 2 VDEC dimension bounds for `codec`.
    pub const fn for_codec(codec: VdecCodec) -> Self {
        match codec {
            VdecCodec::VdecCodecH264 | VdecCodec::VdecCodecHevc | VdecCodec::VdecCodecVp9 => {
                Self {
                    min_w: 64,
                    min_h: 64,
                    max_w: 8192,
                    max_h: 8192,
                    // 4:2:0 video codecs require even chroma dimensions.
                    dim_align: 2,
                }
            }
            VdecCodec::VdecCodecJpegBaseline => Self {
                min_w: 16,
                min_h: 16,
                max_w: 16384,
                max_h: 16384,
                dim_align: 0,
            },
            VdecCodec::VdecCodecPng
            | VdecCodec::VdecCodecWebp
            | VdecCodec::VdecCodecGif
            | VdecCodec::VdecCodecBmp
            | VdecCodec::VdecCodecJpegOther => Self {
                min_w: 1,
                min_h: 1,
                max_w: 16384,
                max_h: 16384,
                dim_align: 0,
            },
        }
    }
}

/// Routes a media decode operation to Gaudi 2 hardware VDEC or CPU fallback via verified `vdec_route`.
pub fn route_decode(
    mode: VdecMode,
    decoder_mask: u32,
    hw_available: bool,
    codec: VdecCodec,
    width: u64,
    height: u64,
    bounds: VdecDimBounds,
) -> VdecRoute {
    vdec_route(
        mode,
        u64::from(decoder_mask),
        hw_available,
        codec,
        width,
        height,
        bounds.min_w,
        bounds.min_h,
        bounds.max_w,
        bounds.max_h,
        bounds.dim_align,
    )
}

/// Returns `true` when `route` selects hardware VDEC execution.
pub fn is_hw_route(route: VdecRoute) -> bool {
    vdec_is_hw(route)
}

/// Returns `true` when `mode` permits hardware VDEC (`Auto` or `Gaudi2`).
pub fn mode_allows_hw(mode: VdecMode) -> bool {
    vdec_mode_allows_hw(mode)
}

/// Returns `true` when `codec` has hardware VDEC support on Gaudi 2.
pub fn codec_hw_supported(codec: VdecCodec) -> bool {
    vdec_codec_hw_supported(codec)
}

/// Returns `true` when `(width, height)` satisfy `dim_align`.
pub fn dims_aligned(width: u64, height: u64, dim_align: u64) -> bool {
    vdec_dim_aligned(width, height, dim_align)
}

/// Returns `true` when `(width, height)` satisfy `bounds`.
pub fn dims_ok(width: u64, height: u64, bounds: VdecDimBounds) -> bool {
    vdec_dims_ok(
        width,
        height,
        bounds.min_w,
        bounds.min_h,
        bounds.max_w,
        bounds.max_h,
        bounds.dim_align,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VdecSlotError {
    Exhausted { requested: u64, free: u64 },
    DoubleRelease { requested: u64, allocated: u64 },
}

impl fmt::Display for VdecSlotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exhausted { requested, free } => {
                write!(f, "VDEC slot pool exhausted: requested {requested}, free {free}")
            }
            Self::DoubleRelease {
                requested,
                allocated,
            } => write!(
                f,
                "VDEC slot release exceeds allocated count: requested {requested}, allocated {allocated}"
            ),
        }
    }
}

impl std::error::Error for VdecSlotError {}

/// Verified frame / DPB slot pool guard (`allocated + free == capacity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VdecSlotGuard {
    pool: VdecSlotPool,
}

impl VdecSlotGuard {
    pub fn new(capacity: u64) -> Self {
        Self {
            pool: vdec_slot_init(capacity),
        }
    }

    pub fn allocated(&self) -> u64 {
        vdec_slot_allocated(self.pool)
    }

    pub fn free(&self) -> u64 {
        vdec_slot_free(self.pool)
    }

    pub fn capacity(&self) -> u64 {
        vdec_slot_total(self.pool)
    }

    pub fn can_acquire(&self, req: u64) -> bool {
        vdec_slot_can_acquire(self.pool, req)
    }

    pub fn can_release(&self, rel: u64) -> bool {
        vdec_slot_can_release(self.pool, rel)
    }

    pub fn acquire(&mut self, req: u64) -> Result<(), VdecSlotError> {
        if !vdec_slot_can_acquire(self.pool, req) {
            return Err(VdecSlotError::Exhausted {
                requested: req,
                free: self.free(),
            });
        }
        self.pool = vdec_slot_acquire(self.pool, req);
        Ok(())
    }

    pub fn release(&mut self, rel: u64) -> Result<(), VdecSlotError> {
        if !vdec_slot_can_release(self.pool, rel) {
            return Err(VdecSlotError::DoubleRelease {
                requested: rel,
                allocated: self.allocated(),
            });
        }
        self.pool = vdec_slot_release(self.pool, rel);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn split_pool_conserves_bytes_and_respects_hbm_margin() {
        // Default 0,1 host-only split on 512 MiB pool loses 0 HBM bytes.
        let host_only = plan_vdec_pool(512 * MIB, 0, 6 * GIB, VDEC_POOL_ALIGN_BYTES).unwrap();
        assert_eq!(host_only.hbm_bytes, 0);
        assert_eq!(host_only.host_bytes, 512 * MIB);
        assert_eq!(host_only.total_bytes, 512 * MIB);

        // 50/50 split on 1 GiB pool with plenty of HBM margin.
        let half = plan_vdec_pool(GIB, 5000, 6 * GIB, VDEC_POOL_ALIGN_BYTES).unwrap();
        assert_eq!(half.hbm_bytes, 512 * MIB);
        assert_eq!(half.host_bytes, 512 * MIB);
        assert_eq!(half.total_bytes, GIB);

        // Tight HBM margin (100 MiB) caps HBM even when 100% HBM requested; rest goes to host RAM.
        let tight = plan_vdec_pool(GIB, 10_000, 100 * MIB + 123, VDEC_POOL_ALIGN_BYTES).unwrap();
        assert_eq!(tight.hbm_bytes, 100 * MIB);
        assert_eq!(tight.host_bytes, GIB - 100 * MIB);
        assert_eq!(tight.hbm_bytes % VDEC_POOL_ALIGN_BYTES, 0);
        assert_eq!(tight.host_bytes % VDEC_POOL_ALIGN_BYTES, 0);
        assert_eq!(tight.total_bytes, GIB);

        // Overflow near u64::MAX returns Err cleanly via `# rusty-bends: total`.
        assert!(plan_vdec_pool(u64::MAX, 5000, GIB, VDEC_POOL_ALIGN_BYTES).is_err());
    }

    #[test]
    fn split_pool_enforces_ratio_ceiling() {
        let total = 200 * MIB;
        let plan_25 = plan_vdec_pool(total, 2500, 10 * GIB, VDEC_POOL_ALIGN_BYTES).unwrap();
        assert_eq!(plan_25.hbm_bytes, 50 * MIB);
        assert_eq!(plan_25.host_bytes, 150 * MIB);
        assert!(
            u128::from(plan_25.hbm_bytes) * u128::from(VDEC_BPS_SCALE)
                <= u128::from(plan_25.total_bytes) * 2500
        );

        // Ratio > 100% clamps cleanly to 100%.
        let clamped = plan_vdec_pool(total, 25_000, 10 * GIB, VDEC_POOL_ALIGN_BYTES).unwrap();
        assert_eq!(clamped.hbm_bytes, total);
        assert_eq!(clamped.host_bytes, 0);
    }

    #[test]
    fn routing_enforces_mode_mask_availability_codec_and_bounds() {
        let h264_bounds = VdecDimBounds::for_codec(VdecCodec::VdecCodecH264);
        assert_eq!(
            route_decode(
                VdecMode::VdecModeAuto,
                0x1ff,
                true,
                VdecCodec::VdecCodecH264,
                1920,
                1080,
                h264_bounds
            ),
            VdecRoute::VdecHw
        );
        // CPU mode forces fallback.
        assert_eq!(
            route_decode(
                VdecMode::VdecModeCpu,
                0x1ff,
                true,
                VdecCodec::VdecCodecH264,
                1920,
                1080,
                h264_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
        // Zero mask (no active VDECs) forces fallback.
        assert_eq!(
            route_decode(
                VdecMode::VdecModeAuto,
                0,
                true,
                VdecCodec::VdecCodecH264,
                1920,
                1080,
                h264_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
        // Unavailable hardware decoder backend forces fallback.
        assert_eq!(
            route_decode(
                VdecMode::VdecModeGaudi2,
                0x1ff,
                false,
                VdecCodec::VdecCodecHevc,
                1920,
                1080,
                h264_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
        // Progressive JPEG / PNG fall back to CPU.
        let jpg_bounds = VdecDimBounds::for_codec(VdecCodec::VdecCodecJpegBaseline);
        assert_eq!(
            route_decode(
                VdecMode::VdecModeAuto,
                0x1ff,
                true,
                VdecCodec::VdecCodecJpegOther,
                1920,
                1080,
                jpg_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
        // Auto mode keeps baseline JPEG on CPU for Section 7 bit-exactness; explicit Gaudi2
        // mode opts baseline JPEG into VDEC.
        assert_eq!(
            route_decode(
                VdecMode::VdecModeAuto,
                0x1ff,
                true,
                VdecCodec::VdecCodecJpegBaseline,
                1920,
                1080,
                jpg_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
        assert_eq!(
            route_decode(
                VdecMode::VdecModeGaudi2,
                0x1ff,
                true,
                VdecCodec::VdecCodecJpegBaseline,
                1920,
                1080,
                jpg_bounds
            ),
            VdecRoute::VdecHw
        );
        // Odd height violates 4:2:0 alignment for H.264.
        assert_eq!(
            route_decode(
                VdecMode::VdecModeAuto,
                0x1ff,
                true,
                VdecCodec::VdecCodecH264,
                1920,
                1081,
                h264_bounds
            ),
            VdecRoute::VdecCpuFallback
        );
    }

    #[test]
    fn slot_guard_enforces_conservation_and_double_release() {
        let mut guard = VdecSlotGuard::new(16);
        assert_eq!(guard.capacity(), 16);
        assert_eq!(guard.free(), 16);
        assert_eq!(guard.allocated(), 0);

        guard.acquire(6).unwrap();
        assert_eq!((guard.allocated(), guard.free(), guard.capacity()), (6, 10, 16));
        assert!(guard.can_acquire(10));
        assert!(!guard.can_acquire(11));
        assert!(guard.acquire(11).is_err());
        assert_eq!((guard.allocated(), guard.free()), (6, 10));

        assert!(guard.can_release(4));
        guard.release(4).unwrap();
        assert_eq!((guard.allocated(), guard.free()), (2, 14));
        assert!(!guard.can_release(3));
        assert_eq!(
            guard.release(3),
            Err(VdecSlotError::DoubleRelease {
                requested: 3,
                allocated: 2,
            })
        );
        assert_eq!((guard.allocated(), guard.free()), (2, 14));
    }
}

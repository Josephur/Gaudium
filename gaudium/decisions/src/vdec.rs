//! The video decoder: which codec runs where, its memory plan and its slots.

use crate::tensor_bounds::align_up_or_none;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdecPoolPlan {
    VdecPoolPlan(u64, u64),
}

#[inline]
pub fn vdec_plan_hbm(p: VdecPoolPlan) -> u64 {
    match p {
        VdecPoolPlan::VdecPoolPlan(hbm, _) => hbm,
    }
}

#[inline]
pub fn vdec_plan_host(p: VdecPoolPlan) -> u64 {
    match p {
        VdecPoolPlan::VdecPoolPlan(_, host) => host,
    }
}

#[inline]
pub fn vdec_plan_total(p: VdecPoolPlan) -> u64 {
    match p {
        VdecPoolPlan::VdecPoolPlan(hbm, host) => (hbm).checked_add(host).expect("a number past 64 bits"),
    }
}

/// Overflow-safe rational share `floor(units * min(ratio_num, ratio_den) / ratio_den)`.
/// Returns 0 when `ratio_den == 0`. Rust passes `(hbm_bps, 10000)`.
#[inline]
pub fn vdec_ratio_share(units: u64, ratio_num: u64, ratio_den: u64) -> u64 {
    match ratio_den {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let dp = __rb_n0 - 1_u64; {
        let clamped = (ratio_num).min((1_u64).checked_add(dp).expect("a number past 64 bits"));
        {
        let q = { let __a = units; let __b = (1_u64).checked_add(dp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let r = { let __a = units; let __b = (1_u64).checked_add(dp).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } };
        ((q).checked_mul(clamped).expect("a number past 64 bits")).checked_add({ let __a = (r).checked_mul(clamped).expect("a number past 64 bits"); let __b = (1_u64).checked_add(dp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
    }
    }
    } },
    }
}

#[inline]
fn vdec_ratio_share_or_none(units: u64, ratio_num: u64, ratio_den: u64) -> Option<u64> {
    Some(match ratio_den {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let dp = __rb_n0 - 1_u64; {
        let clamped = (ratio_num).min((1_u64).checked_add(dp)?);
        {
        let q = { let __a = units; let __b = (1_u64).checked_add(dp)?; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let r = { let __a = units; let __b = (1_u64).checked_add(dp)?; if __b == 0_u64 { __a } else { __a % __b } };
        ((q).checked_mul(clamped)?).checked_add({ let __a = (r).checked_mul(clamped)?; let __b = (1_u64).checked_add(dp)?; if __b == 0_u64 { 0_u64 } else { __a / __b } })?
    }
    }
    } },
    })
}

#[inline]
pub fn vdec_plan_pool_units(total_units: u64, ratio_num: u64, ratio_den: u64, margin_units: u64, align: u64) -> VdecPoolPlan {
    {
        let req = vdec_ratio_share(total_units, ratio_num, ratio_den);
        {
        let hbm_u = (req).min(margin_units);
        {
        let host_u = (total_units).saturating_sub(hbm_u);
        VdecPoolPlan::VdecPoolPlan((hbm_u).checked_mul(align).expect("a number past 64 bits"), (host_u).checked_mul(align).expect("a number past 64 bits"))
    }
    }
    }
}

#[inline]
fn vdec_plan_pool_units_or_none(total_units: u64, ratio_num: u64, ratio_den: u64, margin_units: u64, align: u64) -> Option<VdecPoolPlan> {
    Some({
        let req = vdec_ratio_share_or_none(total_units, ratio_num, ratio_den)?;
        {
        let hbm_u = (req).min(margin_units);
        {
        let host_u = (total_units).saturating_sub(hbm_u);
        VdecPoolPlan::VdecPoolPlan((hbm_u).checked_mul(align)?, (host_u).checked_mul(align)?)
    }
    }
    })
}

/// Plans split HBM + Host-RAM buffer pool bytes.
/// Context/KV always wins: HBM allocation never exceeds usable_hbm_margin (aligned down when align > 0),
/// and all remaining aligned pool capacity is placed in host RAM.
#[inline]
pub fn vdec_plan_pool(total_bytes: u64, ratio_num: u64, ratio_den: u64, usable_hbm_margin: u64, align: u64) -> Option<VdecPoolPlan> {
    Some(match align {
        0_u64 => {
        let hbm = (vdec_ratio_share_or_none(total_bytes, ratio_num, ratio_den)?).min(usable_hbm_margin);
        VdecPoolPlan::VdecPoolPlan(hbm, (total_bytes).saturating_sub(hbm))
    },
        __rb_n0 @ 1_u64..=u64::MAX => { let ap = __rb_n0 - 1_u64; {
        let aligned_total = align_up_or_none(total_bytes, (1_u64).checked_add(ap)?)?;
        {
        let total_units = { let __a = aligned_total; let __b = (1_u64).checked_add(ap)?; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        {
        let margin_units = { let __a = usable_hbm_margin; let __b = (1_u64).checked_add(ap)?; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        vdec_plan_pool_units_or_none(total_units, ratio_num, ratio_den, margin_units, (1_u64).checked_add(ap)?)?
    }
    }
    } },
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdecMode {
    VdecModeCpu,
    VdecModeGaudi2,
    VdecModeAuto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdecCodec {
    VdecCodecH264,
    VdecCodecHevc,
    VdecCodecVp9,
    VdecCodecJpegBaseline,
    VdecCodecPng,
    VdecCodecWebp,
    VdecCodecGif,
    VdecCodecBmp,
    VdecCodecJpegOther,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdecRoute {
    VdecHw,
    VdecCpuFallback,
}

#[inline]
pub fn vdec_is_hw(r: VdecRoute) -> bool {
    match r {
        VdecRoute::VdecHw => true,
        VdecRoute::VdecCpuFallback => false,
    }
}

#[inline]
pub fn vdec_mode_allows_hw(mode: VdecMode) -> bool {
    match mode {
        VdecMode::VdecModeCpu => false,
        VdecMode::VdecModeGaudi2 => true,
        VdecMode::VdecModeAuto => true,
    }
}

#[inline]
pub fn vdec_codec_hw_supported(codec: VdecCodec) -> bool {
    match codec {
        VdecCodec::VdecCodecH264 => true,
        VdecCodec::VdecCodecHevc => true,
        VdecCodec::VdecCodecVp9 => true,
        VdecCodec::VdecCodecJpegBaseline => true,
        VdecCodec::VdecCodecPng => false,
        VdecCodec::VdecCodecWebp => false,
        VdecCodec::VdecCodecGif => false,
        VdecCodec::VdecCodecBmp => false,
        VdecCodec::VdecCodecJpegOther => false,
    }
}

#[inline]
pub fn vdec_auto_codec_hw_supported(codec: VdecCodec) -> bool {
    match codec {
        VdecCodec::VdecCodecH264 => true,
        VdecCodec::VdecCodecHevc => true,
        VdecCodec::VdecCodecVp9 => true,
        VdecCodec::VdecCodecJpegBaseline => false,
        VdecCodec::VdecCodecPng => false,
        VdecCodec::VdecCodecWebp => false,
        VdecCodec::VdecCodecGif => false,
        VdecCodec::VdecCodecBmp => false,
        VdecCodec::VdecCodecJpegOther => false,
    }
}

#[inline]
pub fn vdec_mode_codec_allowed(mode: VdecMode, codec: VdecCodec) -> bool {
    match mode {
        VdecMode::VdecModeCpu => false,
        VdecMode::VdecModeGaudi2 => vdec_codec_hw_supported(codec),
        VdecMode::VdecModeAuto => vdec_auto_codec_hw_supported(codec),
    }
}

#[inline]
pub fn vdec_dim_aligned(w: u64, h: u64, dim_align: u64) -> bool {
    match dim_align {
        0_u64 => true,
        __rb_n0 @ 1_u64..=u64::MAX => { let ap = __rb_n0 - 1_u64; (((({ let __a = w; let __b = (1_u64).checked_add(ap).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = h; let __b = (1_u64).checked_add(ap).expect("a number past 64 bits"); if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))) },
    }
}

#[inline]
pub fn vdec_dims_ok(w: u64, h: u64, min_w: u64, min_h: u64, max_w: u64, max_h: u64, dim_align: u64) -> bool {
    ((((((w) > (0_u64))) && (((h) > (0_u64))))) && (((((((min_w) <= (w))) && (((min_h) <= (h))))) && (((((((w) <= (max_w))) && (((h) <= (max_h))))) && (vdec_dim_aligned(w, h, dim_align)))))))
}

#[inline]
pub fn vdec_route_if(allow: bool) -> VdecRoute {
    match allow {
        true => VdecRoute::VdecHw,
        false => VdecRoute::VdecCpuFallback,
    }
}

#[inline]
pub fn vdec_route(mode: VdecMode, decoder_mask: u64, hw_available: bool, codec: VdecCodec, width: u64, height: u64, min_w: u64, min_h: u64, max_w: u64, max_h: u64, dim_align: u64) -> VdecRoute {
    vdec_route_if(((vdec_mode_codec_allowed(mode, codec)) && (((((decoder_mask) > (0_u64))) && (((hw_available) && (vdec_dims_ok(width, height, min_w, min_h, max_w, max_h, dim_align))))))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VdecSlotPool {
    VdecSlotPool(u64, u64),
}

#[inline]
pub fn vdec_slot_init(cap: u64) -> VdecSlotPool {
    VdecSlotPool::VdecSlotPool(0_u64, cap)
}

#[inline]
pub fn vdec_slot_allocated(p: VdecSlotPool) -> u64 {
    match p {
        VdecSlotPool::VdecSlotPool(a, _) => a,
    }
}

#[inline]
pub fn vdec_slot_free(p: VdecSlotPool) -> u64 {
    match p {
        VdecSlotPool::VdecSlotPool(_, f) => f,
    }
}

#[inline]
pub fn vdec_slot_total(p: VdecSlotPool) -> u64 {
    match p {
        VdecSlotPool::VdecSlotPool(a, f) => (a).checked_add(f).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn vdec_slot_can_acquire(p: VdecSlotPool, req: u64) -> bool {
    ((req) <= (vdec_slot_free(p)))
}

#[inline]
pub fn vdec_slot_can_release(p: VdecSlotPool, rel: u64) -> bool {
    ((rel) <= (vdec_slot_allocated(p)))
}

#[inline]
pub fn vdec_slot_acquire_if(a: u64, f: u64, req: u64, ok: bool) -> VdecSlotPool {
    match ok {
        true => VdecSlotPool::VdecSlotPool((a).checked_add(req).expect("a number past 64 bits"), (f).saturating_sub(req)),
        false => VdecSlotPool::VdecSlotPool(a, f),
    }
}

#[inline]
pub fn vdec_slot_acquire(p: VdecSlotPool, req: u64) -> VdecSlotPool {
    match p {
        VdecSlotPool::VdecSlotPool(a, f) => vdec_slot_acquire_if(a, f, req, ((req) <= (f))),
    }
}

#[inline]
pub fn vdec_slot_release_if(a: u64, f: u64, rel: u64, ok: bool) -> VdecSlotPool {
    match ok {
        true => VdecSlotPool::VdecSlotPool((a).saturating_sub(rel), (f).checked_add(rel).expect("a number past 64 bits")),
        false => VdecSlotPool::VdecSlotPool(a, f),
    }
}

#[inline]
pub fn vdec_slot_release(p: VdecSlotPool, rel: u64) -> VdecSlotPool {
    match p {
        VdecSlotPool::VdecSlotPool(a, f) => vdec_slot_release_if(a, f, rel, ((rel) <= (a))),
    }
}

//! Model-independent hardware/CPU media codec, split HBM/Host-RAM surface pool, and
//! MP4 container demuxing abstractions for Gaudium.
//!
//! Designed for both current VLM image/video decoding (`MediaDecoder`) and future Gaudi 2
//! video generation (`MediaEncoder`).

pub mod config;
pub mod hvldec;
pub mod mp4;
pub mod probe;
pub mod surface;

use std::fmt;
use std::sync::Arc;

pub use config::{
    parse_vdec_mode, parse_vdec_pool_size, parse_vdec_split, vdec_mode_name, VdecConfig,
    DEFAULT_VDEC_HBM_BPS, DEFAULT_VDEC_POOL_BYTES,
};
pub use hvldec::{
    inspect_jpeg_for_vdec, CpuImageDecoder, HlthunkHostMapper, HvldecApi, HvldecDecoder,
    HvldecSessionOptions,
};
pub use mp4::{demux_mp4_video, Mp4Error, Mp4ParameterSets, Mp4Sample, Mp4VideoTrack};
pub use probe::{probe_hw_media, probe_hw_media_at, HwMediaProbe, ACCEL_CONTROL_PATH};
pub use surface::{
    plan_vdec_in_hbm_ledger, record_vdec_in_hbm_ledger, record_vdec_in_mem_report,
    HostMappedBuffer, MediaDirection, MediaSurface, MediaSurfaceSpec, PixelFormat,
    SplitMediaPool, SurfaceBacking, UnmapHook, VDEC_SURFACE_ALIGN_BYTES,
};

use crate::core::vdec::{
    codec_hw_supported, dims_aligned, dims_ok, is_hw_route, mode_allows_hw, route_decode,
    VdecCodec, VdecDimBounds, VdecRoute,
};
use crate::vision::decode::{sniff, DecodeLimits, ImageFormat};

/// Compressed media codec supported by Gaudium's decode/encode abstractions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaCodec {
    Jpeg,
    H264,
    Hevc,
    Vp9,
}

impl MediaCodec {
    /// Maps a compressed codec onto the default verified VDEC codec discriminant.
    pub const fn as_vdec_codec(self) -> VdecCodec {
        match self {
            Self::Jpeg => VdecCodec::VdecCodecJpegBaseline,
            Self::H264 => VdecCodec::VdecCodecH264,
            Self::Hevc => VdecCodec::VdecCodecHevc,
            Self::Vp9 => VdecCodec::VdecCodecVp9,
        }
    }
}

/// Compressed packet ready for decoding or produced by a future [`MediaEncoder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPacket {
    pub codec: MediaCodec,
    pub data: Vec<u8>,
    pub pts_ns: i64,
    pub is_keyframe: bool,
}

/// Target parameters for a future hardware/software [`MediaEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeConfig {
    pub codec: MediaCodec,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub bitrate_bps: u64,
    pub gop_frames: u32,
    pub input_format: PixelFormat,
}

/// Decoded or pre-encode frame pairing a [`MediaSurface`] with presentation timestamp.
#[derive(Debug)]
pub struct MediaFrame {
    pub surface: MediaSurface,
    pub pts_ns: i64,
}

impl MediaFrame {
    /// Wraps raw RGB8 pixel bytes into a CPU-accessible frame without copying pixels.
    pub fn from_rgb8(
        width: u32,
        height: u32,
        data: Vec<u8>,
        pts_ns: i64,
    ) -> Result<Self, MediaError> {
        let surface = MediaSurface::from_host_ram(
            width,
            height,
            PixelFormat::Rgb8,
            MediaDirection::Decode,
            data,
        )
        .map_err(MediaError::Decode)?;
        Ok(Self { surface, pts_ns })
    }

    /// Extracts packed 8-bit RGB bytes from a host-accessible frame (`Rgb8` zero-copy when
    /// backed by `HostRam`, or `Nv12` converted via [`surface::nv12_to_rgb8`]).
    pub fn into_rgb8(mut self) -> Result<Vec<u8>, String> {
        let w = self.surface.width as usize;
        let h = self.surface.height as usize;
        let stride = self.surface.stride as usize;
        match self.surface.format {
            PixelFormat::Rgb8 => match &mut self.surface.backing {
                SurfaceBacking::HostRam(v) => Ok(std::mem::take(v)),
                SurfaceBacking::HostMapped(b) => Ok(b.as_slice().to_vec()),
                SurfaceBacking::Hbm { .. } => {
                    Err("VDEC returned device-only HBM surface without host RGB pixels".to_string())
                }
            },
            PixelFormat::Nv12 => {
                let raw = self.surface.backing.as_host_slice().ok_or_else(|| {
                    "VDEC returned device-only HBM NV12 surface without host access".to_string()
                })?;
                surface::nv12_to_rgb8(raw, w, h, stride)
            }
            other => Err(format!(
                "unsupported VDEC output pixel format {:?} for vision tower",
                other
            )),
        }
    }
}

/// Errors returned by media decode/encode backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    BackendUnavailable(String),
    UnimplementedHwCall(String),
    PoolExhausted(String),
    Unsupported(String),
    Decode(String),
    Encode(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BackendUnavailable(m) => write!(f, "hardware media backend unavailable: {m}"),
            Self::UnimplementedHwCall(m) => write!(f, "hardware media ABI call unimplemented: {m}"),
            Self::PoolExhausted(m) => write!(f, "media decode pool exhausted: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported media operation: {m}"),
            Self::Decode(m) => write!(f, "media decode failed: {m}"),
            Self::Encode(m) => write!(f, "media encode failed: {m}"),
        }
    }
}

impl std::error::Error for MediaError {}

/// Packet-in / frame-out decoder interface (shared by CPU and Gaudi 2 VDEC implementations).
pub trait MediaDecoder: Send {
    fn push_packet(&mut self, packet: &[u8]) -> Result<(), MediaError>;
    fn pull_frame(&mut self) -> Result<Option<MediaFrame>, MediaError>;
    fn flush(&mut self) -> Result<(), MediaError>;
}

/// Future video generation interface: frame-in / packet-out encoder trait cleanly paired
/// with [`MediaSurface`] and [`EncodedPacket`].
pub trait MediaEncoder: Send {
    fn configure(&mut self, cfg: EncodeConfig) -> Result<(), MediaError>;
    fn push_frame(&mut self, frame: &MediaFrame) -> Result<(), MediaError>;
    fn pull_packet(&mut self) -> Result<Option<EncodedPacket>, MediaError>;
    fn flush(&mut self) -> Result<(), MediaError>;
}

/// Initialized media subsystem holding non-exclusive hardware probe state, optional
/// dynamically loaded `libhvldec.so`, and the verified [`SplitMediaPool`].
#[derive(Debug)]
pub struct MediaRuntime {
    pub config: VdecConfig,
    pub probe: Option<HwMediaProbe>,
    pub hw_api: Option<Arc<HvldecApi>>,
    pub pool: SplitMediaPool,
    /// Optional already-acquired Synapse `synDeviceId` shared with `libhvldec.so` so VDEC never
    /// tears down the active serving context.
    pub shared_syn_device_id: Option<u32>,
}

impl MediaRuntime {
    /// Initializes hardware probe (non-exclusive control node only), dynamic `libhvldec.so`
    /// lookup, and split HBM/Host-RAM buffer planning.
    pub fn init(
        cfg: &VdecConfig,
        usable_hbm_margin: Option<u64>,
        slot_capacity: u64,
    ) -> Result<Self, String> {
        let allow_hw = mode_allows_hw(cfg.mode);
        let probe = if allow_hw { probe_hw_media() } else { None };
        let hw_api = if allow_hw {
            HvldecApi::load().map(Arc::new)
        } else {
            None
        };
        // Never treat raw card DRAM as free HBM margin: KV cache and weights always take
        // precedence, so callers without a verified post-KV HBM ledger margin default to 0 HBM.
        let effective_margin = usable_hbm_margin.unwrap_or(0);
        let pool = SplitMediaPool::new(cfg, effective_margin, slot_capacity)?;
        Ok(Self {
            config: *cfg,
            probe,
            hw_api,
            pool,
            shared_syn_device_id: None,
        })
    }

    /// Associates an already-acquired Synapse device id so hardware VDEC sessions reuse it.
    pub fn set_shared_device_id(&mut self, device_id: Option<u32>) {
        self.shared_syn_device_id = device_id;
    }

    /// Builds [`HvldecSessionOptions`] reflecting the active `--vdec-split` HBM budget.
    pub fn session_options(&self) -> HvldecSessionOptions {
        HvldecSessionOptions {
            use_host_ram: self.pool.hbm_bytes() == 0,
            shared_syn_device_id: self.shared_syn_device_id,
            jpeg_output_rgb: true,
        }
    }

    pub fn decoder_mask(&self) -> u32 {
        self.probe.as_ref().map_or(0, |p| p.decoder_enabled_mask)
    }

    pub fn hw_backend_available(&self) -> bool {
        self.hw_api.is_some()
    }

    /// Routes `(codec, width, height)` to hardware VDEC or CPU fallback using `verified/vdec.bend`.
    pub fn route_vdec(&self, codec: VdecCodec, width: u64, height: u64) -> VdecRoute {
        let bounds = VdecDimBounds::for_codec(codec);
        route_decode(
            self.config.mode,
            self.decoder_mask(),
            self.hw_backend_available(),
            codec,
            width,
            height,
            bounds,
        )
    }

    /// Routes and decodes a still image file via hardware VDEC (when routed & ready) or exact
    /// CPU fallback [`CpuImageDecoder`], acquiring and releasing a verified pool slot so active
    /// serving decode work is bounded by [`SplitMediaPool`].
    pub fn decode_still_image(
        &mut self,
        bytes: &[u8],
        limits: &DecodeLimits,
    ) -> Result<MediaFrame, MediaError> {
        self.with_still_slot(|rt| rt.decode_still_image_inner(bytes, limits))
    }

    /// Use the same pool before admission without consulting a shared device
    /// that may be on loan to a different request.
    pub(crate) fn decode_cpu_still(
        &mut self,
        bytes: &[u8],
        limits: &DecodeLimits,
    ) -> Result<MediaFrame, MediaError> {
        self.with_still_slot(|_| CpuImageDecoder::new(*limits).decode_still(bytes))
    }

    // TODO(rusty-bends-overhaul): Both still decoders return their one slot
    // on success or failure. An exhausted pool must never start decode.
    fn with_still_slot(
        &mut self,
        decode: impl FnOnce(&Self) -> Result<MediaFrame, MediaError>,
    ) -> Result<MediaFrame, MediaError> {
        if !self.pool.can_acquire_slots(1) {
            return Err(MediaError::PoolExhausted(format!(
                "VDEC decode slot pool exhausted (0 of {} slots free)",
                self.pool.capacity_slots()
            )));
        }
        self.pool
            .acquire_slots(1)
            .map_err(|e| MediaError::PoolExhausted(e.to_string()))?;
        let res = decode(self);
        if self.pool.can_release_slots(1) {
            let _ = self.pool.release_slots(1);
        }
        res
    }

    fn decode_still_image_inner(
        &self,
        bytes: &[u8],
        limits: &DecodeLimits,
    ) -> Result<MediaFrame, MediaError> {
        if let Ok(fmt) = sniff(bytes) {
            let vdec_info = match fmt {
                ImageFormat::Jpeg => inspect_jpeg_for_vdec(bytes),
                ImageFormat::Png => Some((VdecCodec::VdecCodecPng, 1, 1)),
                ImageFormat::Webp => Some((VdecCodec::VdecCodecWebp, 1, 1)),
                ImageFormat::Gif => Some((VdecCodec::VdecCodecGif, 1, 1)),
                ImageFormat::Bmp => Some((VdecCodec::VdecCodecBmp, 1, 1)),
                ImageFormat::Ppm => None,
            };
            if let Some((codec, w, h)) = vdec_info {
                let route = self.route_vdec(codec, w, h);
                // Input-bounds refusal stays in the Rust shell (`DecodeLimits`); codec/mode
                // routing (including keeping `VdecModeAuto` JPEG bit-exact via CPU fallback)
                // lives exclusively in `verified/vdec.bend::vdec_route`.
                let within_pixel_limit =
                    w.checked_mul(h).is_some_and(|px| px <= limits.max_pixels as u64);
                if is_hw_route(route) && within_pixel_limit {
                    if let Ok(mut hw_dec) = HvldecDecoder::open(
                        MediaCodec::Jpeg,
                        self.hw_api.clone(),
                        self.session_options(),
                    ) {
                        if hw_dec.push_packet(bytes).is_ok() {
                            if let Ok(Some(frame)) = hw_dec.pull_frame() {
                                return Ok(frame);
                            }
                        }
                    }
                }
            }
        }
        CpuImageDecoder::new(*limits).decode_still(bytes)
    }

    /// Routes an MP4 elementary video stream (`H.264` / `HEVC`) through the verified VDEC router
    /// and acquires/releases verified DPB slots from [`SplitMediaPool`].
    pub fn decode_mp4_video(
        &mut self,
        bytes: &[u8],
        kept_indices: &[usize],
    ) -> Result<(mp4::Mp4VideoTrack, Vec<crate::vision::preprocess::RgbImage>), String> {
        let track = mp4::demux_mp4_video(bytes).map_err(|e| e.to_string())?;
        let vdec_codec = match track.codec {
            MediaCodec::H264 => VdecCodec::VdecCodecH264,
            MediaCodec::Hevc => VdecCodec::VdecCodecHevc,
            MediaCodec::Vp9 => VdecCodec::VdecCodecVp9,
            MediaCodec::Jpeg => VdecCodec::VdecCodecJpegBaseline,
        };
        let route = self.route_vdec(vdec_codec, u64::from(track.width), u64::from(track.height));
        if !is_hw_route(route) {
            return Err(format!(
                "MP4 {:?} ({}x{}) routed to CPU fallback (mode={}, hw_backend={}, dec_mask=0x{:x}); install libhvldec.so (GAUDIUM_VDEC_LIB) and use --vdec gaudi2/auto, or send frames / animated GIF / WebP",
                track.codec,
                track.width,
                track.height,
                vdec_mode_name(self.config.mode),
                self.hw_backend_available(),
                self.decoder_mask(),
            ));
        }
        let dpb_slots = (kept_indices.len() as u64).clamp(1, self.pool.capacity_slots().max(1));
        if !self.pool.can_acquire_slots(dpb_slots) {
            return Err(format!(
                "VDEC DPB slot pool exhausted: need {dpb_slots}, {} free",
                self.pool.free_slots()
            ));
        }
        self.pool
            .acquire_slots(dpb_slots)
            .map_err(|e| e.to_string())?;
        let opts = self.session_options();
        let decode_res = (|| -> Result<Vec<crate::vision::preprocess::RgbImage>, String> {
            let mut dec = HvldecDecoder::open(track.codec, self.hw_api.clone(), opts)
                .map_err(|e| e.to_string())?;
            let max_idx = kept_indices.iter().copied().max().unwrap_or(0);
            let mut decoded: Vec<crate::vision::preprocess::RgbImage> = Vec::new();
            let drain_frames = |dec: &mut HvldecDecoder,
                                decoded: &mut Vec<crate::vision::preprocess::RgbImage>|
             -> Result<(), String> {
                while let Some(frame) = dec.pull_frame().map_err(|e| e.to_string())? {
                    let w = frame.surface.width as usize;
                    let h = frame.surface.height as usize;
                    let rgb = frame.into_rgb8()?;
                    decoded.push(crate::vision::preprocess::RgbImage::from_raw(w, h, rgb)?);
                }
                Ok(())
            };
            for idx in 0..track.samples.len() {
                if idx > max_idx {
                    break;
                }
                let pkt = track
                    .extract_annex_b_sample(idx, bytes, true)
                    .map_err(|e| e.to_string())?;
                dec.push_packet(&pkt).map_err(|e| e.to_string())?;
                drain_frames(&mut dec, &mut decoded)?;
            }
            dec.flush().map_err(|e| e.to_string())?;
            drain_frames(&mut dec, &mut decoded)?;
            let mut out = Vec::with_capacity(kept_indices.len());
            for &k in kept_indices {
                let img = decoded
                    .get(k)
                    .ok_or_else(|| format!("VDEC produced {} frames, missing frame {k}", decoded.len()))?;
                out.push(img.clone());
            }
            Ok(out)
        })();
        if self.pool.can_release_slots(dpb_slots) {
            let _ = self.pool.release_slots(dpb_slots);
        }
        decode_res.map(|frames| (track, frames))
    }

    /// Concise startup summary describing mode, hardware masks, backend status, and split pool.
    pub fn status_summary(&self) -> String {
        let mode = vdec_mode_name(self.config.mode);
        let hbm_mib = self.pool.hbm_bytes() / (1024 * 1024);
        let host_mib = self.pool.host_bytes() / (1024 * 1024);
        let total_mib = self.pool.total_bytes() / (1024 * 1024);
        let h264_bounds = VdecDimBounds::for_codec(VdecCodec::VdecCodecH264);
        let h264_1080p_ready = codec_hw_supported(VdecCodec::VdecCodecH264)
            && dims_ok(1920, 1080, h264_bounds)
            && dims_aligned(1920, 1080, h264_bounds.dim_align)
            && is_hw_route(self.route_vdec(VdecCodec::VdecCodecH264, 1920, 1080));
        let slots_free = self.pool.free_slots();
        let slots_cap = self.pool.capacity_slots();
        let slots_used = self.pool.allocated_slots();

        match (&self.probe, &self.hw_api) {
            (Some(p), Some(api)) => format!(
                "mode={mode} card={} dec_mask=0x{:x} ({} decoders) rot_mask=0x{:x} ({} rotators) backend={} hw_1080p={} pool={}MiB (hbm={}MiB host={}MiB) slots={}/{}/{}",
                p.card_name,
                p.decoder_enabled_mask,
                p.active_decoders(),
                p.rotator_enabled_mask,
                p.active_rotators(),
                api.library_path(),
                h264_1080p_ready,
                total_mib,
                hbm_mib,
                host_mib,
                slots_used,
                slots_free,
                slots_cap
            ),
            (Some(p), None) => format!(
                "mode={mode} card={} dec_mask=0x{:x} ({} decoders) rot_mask=0x{:x} ({} rotators) backend=cpu-fallback (libhvldec.so absent) hw_1080p={} pool={}MiB (hbm={}MiB host={}MiB) slots={}/{}/{}",
                p.card_name,
                p.decoder_enabled_mask,
                p.active_decoders(),
                p.rotator_enabled_mask,
                p.active_rotators(),
                h264_1080p_ready,
                total_mib,
                hbm_mib,
                host_mib,
                slots_used,
                slots_free,
                slots_cap
            ),
            (None, _) => format!(
                "mode={mode} card=none backend=cpu-fallback hw_1080p={} pool={}MiB (hbm={}MiB host={}MiB) slots={}/{}/{}",
                h264_1080p_ready,
                total_mib,
                hbm_mib,
                host_mib,
                slots_used,
                slots_free,
                slots_cap
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_initializes_cleanly_in_cpu_mode_without_hardware_or_libhvldec() {
        let cfg = VdecConfig {
            mode: crate::core::vdec::VdecMode::VdecModeCpu,
            pool_bytes: 16 * 1024 * 1024,
            hbm_bps: 0,
        };
        let rt = MediaRuntime::init(&cfg, Some(0), 8).unwrap();
        assert_eq!(rt.decoder_mask(), 0);
        assert!(!rt.hw_backend_available());
        assert_eq!(
            rt.route_vdec(VdecCodec::VdecCodecH264, 1920, 1080),
            VdecRoute::VdecCpuFallback
        );
        let summary = rt.status_summary();
        assert!(summary.contains("mode=cpu"));
        assert!(summary.contains("cpu-fallback"));
    }

    #[test]
    fn decode_still_image_routes_ppm_to_cpu_exact() {
        let mut rt = MediaRuntime::init(&VdecConfig::default(), Some(0), 4).unwrap();
        let mut ppm = b"P6\n2 1\n255\n".to_vec();
        ppm.extend_from_slice(&[1, 2, 3, 250, 251, 252]);
        let frame = rt
            .decode_still_image(&ppm, &DecodeLimits { max_pixels: 4096 * 4096 })
            .unwrap();
        assert_eq!(frame.surface.width, 2);
        assert_eq!(frame.surface.height, 1);
        assert_eq!(
            frame.surface.backing.as_host_slice(),
            Some([1u8, 2, 3, 250, 251, 252].as_slice())
        );
        // Slot acquired during decode must be cleanly released afterward.
        assert_eq!(rt.pool.allocated_slots(), 0);
        assert_eq!(rt.pool.free_slots(), 4);
    }

    #[test]
    fn decode_still_image_refuses_when_slot_pool_exhausted() {
        let mut rt = MediaRuntime::init(&VdecConfig::default(), Some(0), 0).unwrap();
        let mut ppm = b"P6\n1 1\n255\n".to_vec();
        ppm.extend_from_slice(&[10, 20, 30]);
        let err = rt
            .decode_still_image(&ppm, &DecodeLimits { max_pixels: 1024 })
            .unwrap_err();
        assert!(matches!(err, MediaError::PoolExhausted(_)));
        assert!(matches!(
            rt.decode_cpu_still(&ppm, &DecodeLimits { max_pixels: 1024 }),
            Err(MediaError::PoolExhausted(_))
        ));
    }

    #[test]
    fn cpu_still_uses_one_slot_and_preserves_another_requests_binding() {
        let cfg = VdecConfig {
            mode: crate::verified::VdecMode::VdecModeCpu,
            ..Default::default()
        };
        let mut rt = MediaRuntime::init(&cfg, Some(0), 2).unwrap();
        rt.set_shared_device_id(Some(23));
        rt.pool.acquire_slots(1).unwrap();
        let limits = DecodeLimits { max_pixels: 1024 };
        assert!(rt.decode_cpu_still(b"no pixels", &limits).is_err());
        assert_eq!(rt.pool.free_slots(), 1);
        let pixel = rt.decode_cpu_still(b"P6\n1 1\n255\nRGB", &limits).unwrap();
        assert_eq!(pixel.into_rgb8().unwrap(), b"RGB");
        assert_eq!(rt.pool.free_slots(), 1);
        assert_eq!(rt.shared_syn_device_id, Some(23));
        rt.pool.release_slots(1).unwrap();
    }

    #[test]
    fn decode_still_image_auto_mode_keeps_jpeg_bit_exact_with_vision_decode() {
        #[rustfmt::skip]
        const BASELINE_16X16_JPEG: &[u8] = &[
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
            0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x05, 0x03, 0x04, 0x04, 0x04, 0x03, 0x05,
            0x04, 0x04, 0x04, 0x05, 0x05, 0x05, 0x06, 0x07, 0x0c, 0x08, 0x07, 0x07, 0x07, 0x07, 0x0f, 0x0b,
            0x0b, 0x09, 0x0c, 0x11, 0x0f, 0x12, 0x12, 0x11, 0x0f, 0x11, 0x11, 0x13, 0x16, 0x1c, 0x17, 0x13,
            0x14, 0x1a, 0x15, 0x11, 0x11, 0x18, 0x21, 0x18, 0x1a, 0x1d, 0x1d, 0x1f, 0x1f, 0x1f, 0x13, 0x17,
            0x22, 0x24, 0x22, 0x1e, 0x24, 0x1c, 0x1e, 0x1f, 0x1e, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x05, 0x05,
            0x05, 0x07, 0x06, 0x07, 0x0e, 0x08, 0x08, 0x0e, 0x1e, 0x14, 0x11, 0x14, 0x1e, 0x1e, 0x1e, 0x1e,
            0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e,
            0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e,
            0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0xff, 0xc0,
            0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
            0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00, 0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
            0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
            0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21,
            0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23,
            0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17,
            0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a,
            0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
            0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
            0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
            0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7,
            0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5,
            0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1,
            0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xff, 0xc4, 0x00, 0x1f, 0x01, 0x00, 0x03,
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0xff, 0xc4, 0x00, 0xb5, 0x11, 0x00,
            0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04, 0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77, 0x00,
            0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13,
            0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15,
            0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27,
            0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
            0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
            0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88,
            0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
            0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4,
            0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe2,
            0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9,
            0xfa, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0xf1,
            0xcd, 0x0b, 0xc2, 0x98, 0xdb, 0xfb, 0xbc, 0x63, 0xdb, 0xa7, 0xf2, 0xf4, 0xf6, 0xe9, 0xdb, 0x1f,
            0x27, 0x7b, 0xa1, 0x78, 0x53, 0x1b, 0x7f, 0x75, 0x8c, 0x7b, 0x63, 0x1f, 0xcb, 0xd3, 0xdb, 0xa7,
            0x6c, 0x7c, 0x9d, 0xde, 0x85, 0xe1, 0x4c, 0x6d, 0xfd, 0xde, 0x31, 0xed, 0x8c, 0x7f, 0x2f, 0x4f,
            0x6e, 0x9d, 0xb1, 0xf2, 0x77, 0xba, 0x17, 0x85, 0x31, 0xb7, 0xf7, 0x58, 0xc7, 0xb6, 0x31, 0xfc,
            0xbd, 0x3d, 0xba, 0x76, 0xc7, 0xc9, 0xe9, 0xe6, 0x9c, 0x4f, 0xbe, 0xa4, 0x70, 0x2f, 0x18, 0xfc,
            0x3e, 0xf1, 0xff, 0xd9,
        ];
        let limits = DecodeLimits { max_pixels: 4096 * 4096 };
        let direct = crate::vision::decode::decode_image(BASELINE_16X16_JPEG, &limits).unwrap();
        let mut rt = MediaRuntime::init(&VdecConfig::default(), Some(0), 4).unwrap();
        assert_eq!(
            rt.route_vdec(VdecCodec::VdecCodecJpegBaseline, 16, 16),
            VdecRoute::VdecCpuFallback
        );
        let frame = rt.decode_still_image(BASELINE_16X16_JPEG, &limits).unwrap();
        assert_eq!(frame.surface.width, direct.width as u32);
        assert_eq!(frame.surface.height, direct.height as u32);
        assert_eq!(frame.surface.backing.as_host_slice(), Some(direct.data.as_slice()));
    }
}

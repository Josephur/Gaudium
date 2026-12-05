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
pub use hvldec::{inspect_jpeg_for_vdec, CpuImageDecoder, HlthunkHostMapper, HvldecApi, HvldecDecoder};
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
        })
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
        if !self.pool.can_acquire_slots(1) {
            return Err(MediaError::PoolExhausted(format!(
                "VDEC decode slot pool exhausted (0 of {} slots free)",
                self.pool.capacity_slots()
            )));
        }
        self.pool
            .acquire_slots(1)
            .map_err(|e| MediaError::PoolExhausted(e.to_string()))?;
        let res = self.decode_still_image_inner(bytes, limits);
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
                if is_hw_route(route) {
                    if let Ok(mut hw_dec) = HvldecDecoder::new(MediaCodec::Jpeg, self.hw_api.clone()) {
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
        let decode_res = (|| -> Result<Vec<crate::vision::preprocess::RgbImage>, String> {
            let mut dec = HvldecDecoder::new(track.codec, self.hw_api.clone())
                .map_err(|e| e.to_string())?;
            let max_idx = kept_indices.iter().copied().max().unwrap_or(0);
            let mut decoded: Vec<crate::vision::preprocess::RgbImage> = Vec::new();
            for idx in 0..track.samples.len() {
                if idx > max_idx {
                    break;
                }
                let pkt = track
                    .extract_annex_b_sample(idx, bytes, true)
                    .map_err(|e| e.to_string())?;
                dec.push_packet(&pkt).map_err(|e| e.to_string())?;
                while let Some(frame) = dec.pull_frame().map_err(|e| e.to_string())? {
                    let w = frame.surface.width as usize;
                    let h = frame.surface.height as usize;
                    let rgb = frame.into_rgb8()?;
                    decoded.push(crate::vision::preprocess::RgbImage::from_raw(w, h, rgb)?);
                }
            }
            dec.flush().map_err(|e| e.to_string())?;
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
    }
}

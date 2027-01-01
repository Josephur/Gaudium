//! Rust FFI bridge to the proved `#![never_panics]` video container parsing modules in
//! `gaudium/rattle/rt/src/video*.rt` (`family-crates.md` Layer 1 `video` boundary).

pub mod mp4;
pub mod probe;
pub mod units;
pub mod webm;

pub const STATUS_OK: u8 = 0;
pub const STATUS_NEED_ROOM: u8 = 1;
pub const STATUS_ERR: u8 = 2;

pub const CODEC_H264: u8 = 1;
pub const CODEC_HEVC: u8 = 2;
pub const CODEC_VP9: u8 = 3;

pub const PARAM_VPS: u8 = 0;
pub const PARAM_SPS: u8 = 1;
pub const PARAM_PPS: u8 = 2;

pub const ERR_NONE: u8 = 0;
pub const ERR_TRUNCATED_BOX: u8 = 1;
pub const ERR_INVALID_BOX_SIZE: u8 = 2;
pub const ERR_NO_VIDEO_TRACK: u8 = 3;
pub const ERR_UNSUPPORTED_CODEC: u8 = 4;
pub const ERR_UNSUPPORTED_FORMAT: u8 = 5;
pub const ERR_SAMPLE_OUT_OF_BOUNDS: u8 = 6;
pub const ERR_SAMPLE_LIMIT_EXCEEDED: u8 = 7;

pub const ERR_MP4_MISSING_MOOV: u8 = 10;
pub const ERR_MP4_MISSING_HDLR: u8 = 11;
pub const ERR_MP4_HDLR_SHORT: u8 = 12;
pub const ERR_MP4_MISSING_MDHD: u8 = 13;
pub const ERR_MP4_MISSING_MINF: u8 = 14;
pub const ERR_MP4_MISSING_STBL: u8 = 15;
pub const ERR_MP4_MISSING_STSD: u8 = 16;
pub const ERR_MP4_MISSING_STSZ: u8 = 17;
pub const ERR_MP4_SAMPLES_EXCEED_FILE: u8 = 18;
pub const ERR_MP4_TOO_MANY_PARAMS: u8 = 19;
pub const ERR_MP4_MISSING_STTS: u8 = 20;
pub const ERR_MP4_MISSING_STCO: u8 = 21;
pub const ERR_MP4_MISSING_STSC: u8 = 22;
pub const ERR_MP4_DTS_OVERFLOW: u8 = 23;
pub const ERR_MP4_MDHD_MISSING_VER: u8 = 24;
pub const ERR_MP4_MDHD_V0_TRUNC: u8 = 25;
pub const ERR_MP4_MDHD_V1_TRUNC: u8 = 26;
pub const ERR_MP4_MDHD_BAD_VER: u8 = 27;
pub const ERR_MP4_STSD_TRUNC: u8 = 28;
pub const ERR_MP4_STSD_ZERO: u8 = 29;
pub const ERR_MP4_STSD_NO_ENTRY: u8 = 30;
pub const ERR_MP4_VISUAL_ENTRY_TRUNC: u8 = 31;
pub const ERR_MP4_MISSING_AVCC: u8 = 32;
pub const ERR_MP4_MISSING_HVCC: u8 = 33;
pub const ERR_MP4_AVCC_SHORT: u8 = 34;
pub const ERR_MP4_AVCC_SPS_LEN: u8 = 35;
pub const ERR_MP4_AVCC_SPS_EXCEEDS: u8 = 36;
pub const ERR_MP4_AVCC_MISSING_PPS: u8 = 37;
pub const ERR_MP4_AVCC_PPS_LEN: u8 = 38;
pub const ERR_MP4_AVCC_PPS_EXCEEDS: u8 = 39;
pub const ERR_MP4_HVCC_SHORT: u8 = 40;
pub const ERR_MP4_HVCC_ARRAY_HDR: u8 = 41;
pub const ERR_MP4_HVCC_ARRAY_CNT: u8 = 42;
pub const ERR_MP4_HVCC_NALU_LEN: u8 = 43;
pub const ERR_MP4_HVCC_NALU_EXCEEDS: u8 = 44;
pub const ERR_MP4_STSZ_TRUNC: u8 = 45;
pub const ERR_MP4_STSZ_TABLE_TRUNC: u8 = 46;
pub const ERR_MP4_STTS_TRUNC: u8 = 47;
pub const ERR_MP4_STTS_OVERFLOW: u8 = 48;
pub const ERR_MP4_STTS_TABLE_TRUNC: u8 = 49;
pub const ERR_MP4_STTS_FEWER: u8 = 50;
pub const ERR_MP4_CTTS_TRUNC: u8 = 51;
pub const ERR_MP4_CTTS_OVERFLOW: u8 = 52;
pub const ERR_MP4_CTTS_TABLE_TRUNC: u8 = 53;
pub const ERR_MP4_STSS_TRUNC: u8 = 54;
pub const ERR_MP4_STSS_TABLE_TRUNC: u8 = 55;
pub const ERR_MP4_STCO_TRUNC: u8 = 56;
pub const ERR_MP4_STCO_TABLE_TRUNC: u8 = 57;
pub const ERR_MP4_CO64_TRUNC: u8 = 58;
pub const ERR_MP4_CO64_TABLE_TRUNC: u8 = 59;
pub const ERR_MP4_STSC_TRUNC: u8 = 60;
pub const ERR_MP4_STSC_BAD_COUNT: u8 = 61;
pub const ERR_MP4_STSC_TABLE_TRUNC: u8 = 62;
pub const ERR_MP4_STSC_ZERO_CHUNK: u8 = 63;
pub const ERR_MP4_CHUNKS_SHORT: u8 = 64;

pub const ERR_WEBM_NO_ID: u8 = 70;
pub const ERR_WEBM_NO_SIZE: u8 = 71;
pub const ERR_WEBM_UINT_WIDE: u8 = 72;
pub const ERR_WEBM_ENCODED_TRACK: u8 = 73;
pub const ERR_WEBM_BLOCK_NO_TRACK: u8 = 74;
pub const ERR_WEBM_BLOCK_CUT: u8 = 75;
pub const ERR_WEBM_LACING: u8 = 76;
pub const ERR_WEBM_NO_HEADER: u8 = 77;
pub const ERR_WEBM_NO_SEGMENT: u8 = 78;
pub const ERR_WEBM_FRAMES_BEFORE_TRACKS: u8 = 79;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub offset: usize,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParamSpan {
    pub kind: u8,
    pub offset: usize,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoSample {
    pub offset: usize,
    pub size: usize,
    pub dts_ticks: u64,
    pub pts_ticks: i64,
    pub duration_ticks: u32,
    pub is_keyframe: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoTrackInfo {
    pub status: u8,
    pub err_code: u8,
    pub err_kind: [u8; 4],
    pub err_offset: usize,
    pub err_size: u64,
    pub err_index: usize,
    pub err_span: Span,
    pub codec: u8,
    pub fourcc: [u8; 4],
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration_ticks: u64,
    pub nal_length_size: u8,
    pub orientation: u8,
    pub n_params: usize,
    pub n_samples: usize,
}

/// Demuxed video track metadata, codec parameter-set spans, and sample table returned by Rattle.
pub struct DemuxedTrack {
    pub info: VideoTrackInfo,
    pub params: Vec<ParamSpan>,
    pub samples: Vec<VideoSample>,
}

/// Shared two-pass caller-owned buffer driver for `gr_mp4_demux` and `gr_webm_demux`.
/// Uses stack storage for parameter sets (up to 8) and small sample tables (up to 256) so small
/// containers perform zero intermediate heap allocations, and sizes larger heap buffers to finish
/// typical containers in a single pass.
// TODO(proof #1217): Rattle writes at most the provided `params_room` and `samples_room`
// entries during a call, and on `STATUS_OK` every entry in `0..n_params` and `0..n_samples` is
// initialized with byte spans lying inside `file`.
pub(super) fn run_demux_with<T>(
    file: &[u8],
    f: unsafe extern "C" fn(*const u8, usize, *mut ParamSpan, usize, *mut VideoSample, usize, *mut VideoTrackInfo),
    build: impl FnOnce(&VideoTrackInfo, &[ParamSpan], &[VideoSample]) -> T,
) -> Result<T, VideoTrackInfo> {
    use std::mem::MaybeUninit;

    const STACK_PARAMS: usize = 8;
    const STACK_SAMPLES: usize = 256;

    let mut stack_params = [MaybeUninit::<ParamSpan>::uninit(); STACK_PARAMS];
    let mut heap_params = Vec::<ParamSpan>::new();
    let mut stack_samples = [MaybeUninit::<VideoSample>::uninit(); STACK_SAMPLES];
    let mut heap_samples = Vec::<VideoSample>::new();

    let use_heap_init = file.len() > 2048;
    if use_heap_init {
        let init_samples = (file.len() / 10).clamp(STACK_SAMPLES, 8192);
        heap_samples.reserve_exact(init_samples);
    }

    let mut info = VideoTrackInfo::default();
    for pass in 0..2 {
        let (p_ptr, p_cap) = if heap_params.capacity() > 0 {
            (heap_params.as_mut_ptr(), heap_params.capacity())
        } else {
            (stack_params.as_mut_ptr().cast::<ParamSpan>(), STACK_PARAMS)
        };
        let (s_ptr, s_cap) = if heap_samples.capacity() > 0 {
            (heap_samples.as_mut_ptr(), heap_samples.capacity())
        } else {
            (stack_samples.as_mut_ptr().cast::<VideoSample>(), STACK_SAMPLES)
        };
        // SAFETY: `file` is valid for reads of `file.len()` bytes; `p_ptr` and `s_ptr` point to
        // at least `p_cap` and `s_cap` writable elements for the call; `info` is valid for writes.
        unsafe {
            f(file.as_ptr(), file.len(), p_ptr, p_cap, s_ptr, s_cap, &mut info);
        }
        match info.status {
            STATUS_OK => {
                assert!(info.n_params <= p_cap && info.n_samples <= s_cap);
                // SAFETY: on `STATUS_OK`, Rattle initialized `0..info.n_params` and `0..info.n_samples`.
                let params_slice = unsafe { std::slice::from_raw_parts(p_ptr, info.n_params) };
                let samples_slice = unsafe { std::slice::from_raw_parts(s_ptr, info.n_samples) };
                return Ok(build(&info, params_slice, samples_slice));
            }
            STATUS_NEED_ROOM if pass == 0 => {
                if info.n_params > p_cap {
                    heap_params.reserve_exact(info.n_params);
                }
                if info.n_samples > s_cap {
                    heap_samples.reserve_exact(info.n_samples);
                }
            }
            _ => return Err(info),
        }
    }
    Err(info)
}

pub(super) fn run_demux(
    file: &[u8],
    f: unsafe extern "C" fn(*const u8, usize, *mut ParamSpan, usize, *mut VideoSample, usize, *mut VideoTrackInfo),
) -> Result<DemuxedTrack, VideoTrackInfo> {
    run_demux_with(file, f, |info, params, samples| DemuxedTrack {
        info: *info,
        params: params.to_vec(),
        samples: samples.to_vec(),
    })
}

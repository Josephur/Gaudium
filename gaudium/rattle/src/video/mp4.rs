//! Safe Rust wrapper for `video/mp4_tracks.rt` (`gr_mp4_demux`).

use super::{run_demux, run_demux_with, DemuxedTrack, ParamSpan, VideoSample, VideoTrackInfo};

extern "C" {
    fn gr_mp4_demux(
        file: *const u8,
        file_len: usize,
        params_out: *mut ParamSpan,
        params_room: usize,
        samples_out: *mut VideoSample,
        samples_room: usize,
        out: *mut VideoTrackInfo,
    );
}

/// Demuxes the primary video track from an untrusted MP4 / ISOBMFF buffer.
// TODO(rusty-bends-overhaul): every returned sample span and parameter-set span lies within `file`.
pub fn demux(file: &[u8]) -> Result<DemuxedTrack, VideoTrackInfo> {
    run_demux(file, gr_mp4_demux)
}

/// Demuxes an MP4 buffer and converts the borrowed Rattle slices directly into caller types without
/// allocating intermediate `Vec` copies on small containers.
// TODO(rusty-bends-overhaul): slices passed to `build` are initialized and bounded by `file.len()`.
pub fn demux_with<T>(
    file: &[u8],
    build: impl FnOnce(&VideoTrackInfo, &[ParamSpan], &[VideoSample]) -> T,
) -> Result<T, VideoTrackInfo> {
    run_demux_with(file, gr_mp4_demux, build)
}

//! Shared subprocess proxy and worker loop for Direct-SCAL multi-lane batch servers.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::{
    engine::{
        direct_close::{both, Failed, Left, Repeats, Teardown},
        direct_owner, mem_report::MemReport, EngineConfig, FeedHead, GenEngine, GenParams,
        GenReport, LaneDone, LaneFeed, LaneJob, LaneOut, LaneSteps, LaneView,
    },
    engine::insight::direct::link as taps,
    engine::qwen3::prefix_cache::PrefixStats,
    nic::insight::{InsightTap, Item},
    model_spec::ModelSpec,
    vision::{PreparedImage, VisionReport, VisionSpec},
};
use gaudium_base::process::Stdio;
use std::{
    fs::File,
    io,
    os::unix::{
        io::{FromRawFd, OwnedFd},
        net::UnixStream,
    },
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub(crate) type Reply<T> = Result<T, String>;
/// What a step of the lanes gives, or the failure that ends the worker.
pub(crate) type Stepped = Result<BatchLaneStepResult, Failed>;

// The batch worker link carries prompts, sampler settings, stop ids, draft
// widths and forced tokens, and the readouts of a `tapped` load's requests.
// A load that does not draft (`drafts`) and other host callbacks refuse the
// request before a header is sent or a lane is occupied.
// TODO(proof #1217): every admitted batch request decodes K=0 unless
// the load drafts, and has no steering, ghost draft or insight callback the
// worker would drop.
pub(crate) fn untransmitted(p: &GenParams, tapped: bool, drafts: bool, steered: bool) -> Option<&'static str> {
    if !drafts && (p.spec_k.is_some_and(|k| k != 0) || p.force_draft_k.is_some() || p.draft_tokens.check(0).is_err()) {
        Some("speculative decoding (only K=0)")
    } else if (p.steer.is_some() && !steered) || (p.ghost.is_some() && !drafts) || (p.insight.is_some() && !tapped && !steered) {
        Some("steering, ghost drafts or insight taps")
    } else {
        None
    }
}

/// The draft widths a request runs on a load that has `loaded`: all of them, those for the number of
/// drafts it names, the one it pins, or none. What the load does not have is refused.
// TODO(proof #1217): every returned width is a loaded one.
pub(crate) fn request_widths(loaded: &[u64], p: &GenParams) -> Reply<Vec<u64>> {
    if (loaded.is_empty() && p.draft_tokens.check(0).is_ok()) || p.non_speculative || (p.spec_k == Some(0) && p.force_draft_k.is_none()) {
        return Ok(Vec::new());
    }
    super::option_support::pinned_widths(loaded, p)
}

/// The draft widths of the drafter that `cfg.spec` names, for the worker's own plan: `drafting` also holds
/// those of the drafter beside it, which the worker finds itself.
// TODO(proof #1217): a worker plans the drafters, and so the buffers, that its parent planned.
fn own_widths<'a>(cfg: &'a EngineConfig, drafting: &'a SpecInfo) -> &'a [u64] {
    cfg.spec.as_ref().filter(|_| cfg.draft_beside.is_some()).map_or(&drafting.draft_k, |s| &s.draft_k)
}

/// The drafting of a load whose worker says which draft widths it `loaded` (`None`: all it was asked
/// for). Without any it does not draft.
// TODO(proof #1217): a load announces no draft width that no step of it verifies.
fn announced(drafter: Option<SpecInfo>, loaded: Option<Vec<u64>>) -> Option<SpecInfo> {
    match loaded {
        Some(draft_k) => drafter.filter(|_| !draft_k.is_empty()).map(|d| SpecInfo { draft_k, ..d }),
        None => drafter,
    }
}

/// Why a batched lane refuses a request before it takes a lane: an empty prompt, one that leaves no
/// row for a reply, or a setting the link cannot carry. `widths`: the draft widths the lanes are
/// loaded with. `tapped`: whether they run the step taps. (What its images and clips must be:
/// [`Proxy::admit_media`].)
// TODO(proof #1217): an admitted request has 1 <= prompt length < max_ctx.
pub(crate) fn lane_refusal(
    short: &str,
    prompt_len: usize,
    max_ctx: u64,
    params: &GenParams,
    widths: &[u64],
    tapped: bool,
    steered: bool,
) -> Option<String> {
    if let Some(what) = untransmitted(params, tapped, !widths.is_empty(), steered) {
        Some(format!("batched {short} Direct does not support {what}"))
    } else if let Some(why) = super::option_support::lane_pin(params) {
        Some(why.into())
    } else if let Err(e) = request_widths(widths, params) {
        Some(e)
    } else if let Err(e) = super::qwen4::direct::validate_sampler(params) {
        Some(e)
    } else if prompt_len == 0 || prompt_len as u64 >= max_ctx {
        Some(format!("a prompt of {prompt_len} tokens leaves batched {short} Direct no room to reply in a context of {max_ctx}"))
    } else {
        None
    }
}

/// The device images a worker opens on, before a staged profile replaces them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Environment {
    /// The parent's.
    Inherited,
    /// The stock ones ([`direct_owner::stock_environment`]).
    Stock,
    /// Those that route experts ([`direct_owner::routed_environment`]).
    Routed,
}

/// Static identity and launch contract for one Direct-SCAL batch worker family.
#[derive(Clone, Copy)]
pub(crate) struct WorkerProfile {
    /// Distinct wire protocol version magic checked during the open/ready handshake.
    pub version: u64,
    /// Worker CLI flag passed to `/proc/self/exe` (e.g. `"--q3-direct-batch-worker"`).
    pub worker_arg: &'static str,
    /// Long human-readable label used in plan, spawn, readiness, and link diagnostics.
    pub long_name: &'static str,
    /// Short family label used in session and child-side diagnostics.
    pub short_name: &'static str,
    /// The device images the worker opens on.
    pub environment: Environment,
    pub predicted_position: bool,
    pub dense_conversion: bool,
}

/// Model-specific batch server operations executed inside the worker subprocess.
pub(crate) trait LaneServer {
    fn hbm_bytes(&self) -> [u64; 5];
    /// The draft widths this load verifies (`None`: all it was asked for).
    fn draft_widths(&self) -> Option<Vec<u64>> {
        None
    }
    /// Prompt reuse as of the last finished request (`None`: this load keeps no position).
    fn prefix_stats(&self) -> Option<PrefixStats> {
        None
    }
    /// The same with the reuse of lane `lane`'s own last request.
    fn prefix_stats_of(&self, _lane: usize) -> Option<PrefixStats> {
        self.prefix_stats()
    }
    /// The image input of this load (`None`: it takes none).
    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        None
    }
    /// The images of the request that `lane` admits next, in prompt order, inside the load's limits.
    fn set_images(&mut self, _lane: usize, _images: Vec<PreparedImage>) {}
    /// The audio input of this load (`None`: it takes none).
    fn audio_input(&self) -> Option<AudioInput> {
        None
    }
    /// The audio clips of the request that `lane` admits next, in prompt order, inside the load's
    /// limits.
    fn set_clips(&mut self, _lane: usize, _clips: Vec<Clip>) {}
    /// The soft tokens of the last request's clips (BF16 rows of the decoder's width); empty when it
    /// had no clips or did not need the rows of all of them.
    fn clip_rows(&self) -> Vec<u16> {
        Vec::new()
    }
    /// What the encoder did for the last finished request, if it had images.
    fn vision_report(&mut self) -> Option<VisionReport> {
        None
    }
    /// The same for lane `lane`'s own last request.
    fn vision_report_of(&mut self, _lane: usize) -> Option<VisionReport> {
        self.vision_report()
    }
    /// How much of the prompt a one-lane request has read, and how much of that it took over from an
    /// earlier one (`None`: no request, or a family that does not say).
    fn prompt_rows(&self) -> Option<[u64; 2]> {
        None
    }
    /// The drafts the last step of a one-lane request verified (empty: it drafted none).
    fn take_drafts(&mut self) -> Vec<i32> {
        Vec::new()
    }
    fn clear_all(&mut self);
    /// Digest of the steering patch the worker actually loaded (`None` when steering is off).
    fn steer_digest(&self) -> Option<[u64; 2]> {
        None
    }
    /// Reports any deferred device fault (such as a failed steering dose reset on cancel/clear)
    /// so the worker ends the session before another request can be admitted.
    fn check_healthy(&self) -> Reply<()> {
        Ok(())
    }
    /// Sets the steering dose and wire mode (`direct_steer::WIRE_MODE_*`) to apply to the next
    /// request admitted on `lane`.
    fn set_steer_dose_next(&mut self, _lane: usize, _dose: f32, _mode: u8) -> Reply<()> {
        Ok(())
    }
    /// Queues a Phase-1 `Mode::Auto` prompt-boundary probe for the next request admitted on `lane`.
    fn set_steer_auto_next(
        &mut self,
        _lane: usize,
        _reading: Option<usize>,
        _verdict_row: usize,
    ) -> Reply<()> {
        Err("Mode::Auto steering is not wired on this Direct worker".into())
    }
    /// Updates `lane`'s steering dose and wire mode between drained steps of an active request.
    fn set_steer_dose_live(&mut self, _lane: usize, _dose: f32, _mode: u8) -> Reply<()> {
        Ok(())
    }
    /// Work for the time between two requests; it ends soon after `stop` says that one waits.
    fn idle(&mut self, _stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        Ok(())
    }
    fn step_lanes(
        &mut self,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        host: HostRows<'_>,
    ) -> Stepped;
}

/// A server that a worker opens, serves and closes. (One that borrows its session instead is handed
/// to the worker by the function that owns it, [`serve_worker_in`].)
pub(crate) trait BatchLaneServer: LaneServer + Sized {
    fn open_with_parent(
        cfg: &EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> Reply<Self>;
    /// Releases what the session still has and closes it.
    fn close(self, left: Left) -> Reply<()>;
}

/// What a worker opens: the settings its parent sent, the H6 file, the lanes and the parent's
/// process where it holds the card's queue.
pub(crate) struct Opening<'a> {
    pub cfg: &'a EngineConfig,
    pub h6: &'a Path,
    pub lanes: u32,
    pub parent: Option<u32>,
}

/// Answers the parent with an open server until it has no more to ask, and says what is left to close.
pub(crate) type Serve<'a> = &'a mut dyn FnMut(&mut dyn LaneServer) -> Reply<Left>;

pub(crate) fn open_serve_close<S: BatchLaneServer>(o: Opening<'_>, serve: Serve<'_>) -> Reply<()> {
    let mut srv = S::open_with_parent(o.cfg, o.h6, o.lanes, o.parent)?;
    let served = serve(&mut srv);
    let closed = srv.close(*served.as_ref().unwrap_or(&Left::Whole));
    both(served.map(drop), closed.map_err(|e| format!("Direct batch close: {e}"))).map_err(|e| e.to_string())
}

/// Human-readable representation of a worker wire version (`G4DRAW07`, or hex if non-ASCII).
pub(super) fn format_wire_version(version: u64) -> String {
    let bytes = version.to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic()) {
        std::str::from_utf8(&bytes).unwrap_or_default().to_owned()
    } else {
        format!("0x{version:016x}")
    }
}

/// Refuses a worker wire version mismatch with a clear message naming both sides.
pub(super) fn check_wire_version(profile: WorkerProfile, got: u64) -> Reply<()> {
    if got != profile.version {
        return Err(format!(
            "incompatible {} worker wire version: got {}, expected {}",
            profile.long_name,
            format_wire_version(got),
            format_wire_version(profile.version),
        ));
    }
    Ok(())
}

use super::direct_batch_pick::{Control, HostRows, LANE_DRAFTS, LIST, ROW, ROW_LOGPROB};
use super::direct_audio::{AudioInput, Clip};
use super::direct_feed::{self, Feed, Launch};
use super::direct_image::ImageLimits;
use super::gemma4::audio::paired_runs;
use super::direct_wire::{bad, Link};
use super::lane_reuse::LaneHomes;
use super::listed_pick;
use super::rope::RopeScaling;
use super::shared::spec::SpecInfo;
use crate::decisions::VisDevice;

mod client;
mod protocol;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(super) use tests::told;
mod worker;
pub use self::protocol::*;
pub(crate) use self::{client::*, worker::*};

//! The protocol between a parent and its batch worker: the tags of the link, the messages of a lane, and how requests and readouts cross it.

use super::*;

pub(super) const READY: u8 = 2;
pub(super) const GENERATE: u8 = 3;
pub(super) const TOKEN: u8 = 4;
pub(super) const DONE: u8 = 5;
pub(super) const ERROR: u8 = 6;
pub(super) const CLOSE: u8 = 7;
pub(super) const LANE_SESSION_START: u8 = 9;
pub(super) const LANE_STEP: u8 = 10;
pub(super) const LANE_STEP_RESULT: u8 = 11;
pub(super) const LANE_SESSION_END: u8 = 12;
pub(super) const H6_PATH: &str = "/proc/self/fd/1";

/// One lane admission decoded from the wire and handed to a model's batch server.
pub struct BatchLaneAdmit {
    pub lane: usize,
    pub prompt: Vec<i32>,
    pub params: GenParams,
}

/// Tokens emitted and lanes completed by a single `step_lanes` call.
#[derive(Default)]
pub struct BatchLaneStepResult {
    pub tokens: Vec<(usize, i32)>,
    pub dones: Vec<(usize, GenReport)>,
    /// The drafts each lane verified, where several lanes draft.
    pub drafted: Vec<(usize, u64)>,
    /// The requests that ended because their lane cannot serve them, with the reason.
    pub refused: Vec<(usize, String)>,
    /// `Mode::Auto` prompt-boundary verdicts `(lane, verdict)` resolved during this step so the
    /// parent can persist `steer::Request::set_verdict(verdict.armed)` and emit the prompt frame.
    pub(crate) steer_verdicts: Vec<(usize, super::super::direct_steer::AutoVerdict)>,
    /// The lane that read on in its prompt: the tokens of it in the context, and how many of them
    /// come from a held prefix.
    pub read: Option<(usize, [u64; 2])>,
}

pub(super) const HOST_GENERATE: u8 = 13;
pub(super) const HOST_STEP: u8 = 14;
/// Behind each engine step of a one-request generation that did not end it. The parent answers
/// with [`GO`] or [`STOP`].
pub(super) const STEPPED: u8 = 16;
/// One completed observatory record of the worker.
pub(super) const OBSERVATION: u8 = 17;
/// A readout of a one-lane request: its step, the reply tokens it covers (first and count), then
/// the frame behind the tag of its kind. (Those of several lanes are a list of their step's result.)
pub(super) const READOUT: u8 = 18;
/// Why the rest of a one-lane request gives no readout.
pub(super) const UNREAD: u8 = 27;
pub(super) const RADAR: u8 = 19;
pub(super) const PROBES: u8 = 20;
pub(super) const STEER_FRAME: u8 = 35;
/// Asks for the soft tokens of the last request's clips; the answer has the same tag.
pub(super) const CLIP_ROWS: u8 = 21;
/// What the last step of a one-lane request did, behind its tokens.
pub(super) const LAUNCH: u8 = 22;
/// A one-request generation ends here, refused: the reason follows. The worker serves the next one.
pub(super) const REFUSED: u8 = 25;
/// Parent to child, ahead of a request: the lane that reads it ([`GenEngine::read_ahead`]).
pub(super) const READ_AHEAD: u8 = 33;
/// Parent to child, ahead of a request: lane index and initial manual steering dose (f32), then mode (u8).
pub(super) const STEER_DOSE: u8 = 24;
/// Parent to child, between drained steps of a lane session: lane index and updated live steering
/// dose (f32) and mode (u8) for an active request that follows `POST /gaudium/patch`.
pub(super) const STEER_DOSE_LIVE: u8 = 26;
/// Parent to child, ahead of a request: lane index, reading index (`u64::MAX` for trigger), and
/// prompt verdict row for a Phase-1 `Mode::Auto` probe.
pub(super) const STEER_AUTO: u8 = 28;
/// Child to parent: `Mode::Auto` verdict resolved on a lane (`lane: u64`, sized `AutoVerdict`).
pub(super) const STEER_VERDICT: u8 = 29;
/// Child to parent, ahead of a lane step's result: the lane that read on in its prompt, the tokens of it
/// in the context, and how many of them come from a held prefix.
pub(super) const LANE_READ: u8 = 30;
pub(super) const GO: u8 = 0;
pub(super) const STOP: u8 = 1;
/// Answer to [`STEPPED`]: continue and update lane 0's steering dose and mode (f32 then u8).
pub(super) const GO_DOSE: u8 = 2;
/// Steps the worker may run ahead of the parent's answers. A request whose rows the parent picks
/// runs none: its answers and picks would share the link.
pub(super) const AHEAD: u32 = 1;

/// The parent's side of a request's readouts.
#[derive(Default)]
pub(super) struct Readouts {
    /// The first step a radar, probe, or steering frame may still belong to, and its first reply token.
    pub(super) next: [(u64, u64); 3],
}

impl Readouts {
    // TODO(proof #1217): a readout covers reply tokens the parent has, and each step has at
    // most one of each kind, in order, behind the tokens of the one before.
    pub(super) fn read(&mut self, link: &mut Link, base: u64, generated: usize) -> io::Result<Item> {
        let (step, offset, rows) = (link.recv_u64()?, link.recv_u64()?, link.recv_u64()?);
        let (kind, next) = match link.code()? {
            RADAR => (taps::Kind::Radar, &mut self.next[0]),
            PROBES => (taps::Kind::Probes, &mut self.next[1]),
            STEER_FRAME => (taps::Kind::Steer, &mut self.next[2]),
            _ => return Err(bad("unknown worker readout")),
        };
        let end = offset.checked_add(rows).filter(|&end| rows > 0 && end <= generated as u64);
        let Some(end) = end.filter(|_| step >= next.0 && offset >= next.1) else {
            return Err(bad("worker readout outside the reply"));
        };
        *next = (step + 1, end);
        taps::read_frame(&mut link.read, kind, taps::Expect { base, step, offset, rows: rows as usize, grouped: true })
    }
}

/// The readouts of a lane step ([`send_lanes`]), each for the request in its lane.
// TODO(proof #1217): a readout reaches the request whose reply it covers, never the one
// that was in its lane before or comes after.
pub(super) fn read_lanes(link: &mut Link, active: &[Option<LaneJob>], generated: &[u64], readouts: &mut [Readouts]) -> io::Result<()> {
    let tap_of = |lane: usize| {
        let job = active.get(lane).and_then(Option::as_ref);
        job.and_then(|job| job.params.insight.as_ref()).ok_or_else(|| bad("unsolicited worker readout"))
    };
    for _ in 0..link.recv_u64()? {
        let lane = link.recv_u64()? as usize;
        let tap = tap_of(lane)?;
        tap.push(readouts[lane].read(link, tap.base(), generated[lane] as usize)?);
    }
    for _ in 0..link.recv_u64()? {
        let lane = link.recv_u64()? as usize;
        let why = link.recv_text()?;
        tap_of(lane)?.no_readout(&why);
    }
    Ok(())
}

/// One readout of a request whose reply begins behind `base` tokens.
pub(super) fn send_readout(link: &mut Link, base: u64, item: Item) -> io::Result<()> {
    let (step, from, rows) = taps::extent_of(&item).ok_or_else(|| bad("unexpected Direct steering"))?;
    let offset = from.checked_sub(base).ok_or_else(|| bad("a readout before its reply"))?;
    for n in [step, offset, rows] {
        link.send_u64(n)?;
    }
    taps::write_items(&mut link.write, [item], true, |kind| match kind {
        taps::Kind::Radar => RADAR,
        taps::Kind::Probes => PROBES,
        taps::Kind::Steer => STEER_FRAME,
    })
}

/// The worker's side: what the taps of a one-lane request have published by now.
pub(super) fn send_readouts(link: &mut Link, tap: Option<&InsightTap>) -> io::Result<()> {
    taps::write_observations(&mut link.write, OBSERVATION)?;
    let Some(tap) = tap else { return Ok(()) };
    for item in tap.drain() {
        link.tag(READOUT)?;
        send_readout(link, tap.base(), item)?;
    }
    if let Some(why) = tap.take_no_readout() {
        link.tag(UNREAD)?;
        link.send_text(&why)?;
    }
    Ok(())
}

/// The same of the lanes, behind the tokens of their step: the readouts, then the reasons of those
/// that give no more, each behind its lane.
pub(super) fn send_lanes(link: &mut Link, taps: &[Option<InsightTap>]) -> io::Result<()> {
    let of = || taps.iter().enumerate().filter_map(|(lane, tap)| Some((lane as u64, tap.as_ref()?)));
    let items: Vec<(u64, u64, Item)> = of().flat_map(|(lane, tap)| tap.drain().into_iter().map(move |i| (lane, tap.base(), i))).collect();
    let reasons: Vec<(u64, String)> = of().filter_map(|(lane, tap)| Some((lane, tap.take_no_readout()?))).collect();
    link.send_u64(items.len() as u64)?;
    for (lane, base, item) in items {
        link.send_u64(lane)?;
        send_readout(link, base, item)?;
    }
    link.send_u64(reasons.len() as u64)?;
    for (lane, why) in reasons {
        link.send_u64(lane)?;
        link.send_text(&why)?;
    }
    Ok(())
}

/// [`shown`](super::super::lane_reuse::shown) of a request's images and clips.
pub(super) fn seen(images: &[PreparedImage], clips: &[Clip]) -> u64 {
    super::super::lane_reuse::shown(images.iter().map(|i| &i.pixels[..]).chain(clips.iter().map(|c| &c.values[..])))
}

/// A request as the worker reads it: the prompt, the sampler settings, whether it may start from
/// a kept position, whether it wants readouts (behind how many reply tokens) and its drafts, and its
/// images and clips.
pub(super) fn send_request(link: &mut Link, prompt: &[i32], p: &GenParams, images: &[PreparedImage], clips: &[Clip]) -> io::Result<()> {
    link.send_u64(prompt.len() as u64)?;
    for &t in prompt {
        link.send_i32(t)?;
    }
    link.send_params(p)?;
    link.tag(u8::from(p.non_speculative))?;
    link.send_width(p.spec_k)?;
    link.send_width(p.force_draft_k)?;
    link.send_draft_tokens(p)?;
    link.tag(p.reuse().word())?;
    link.tag(u8::from(p.insight.is_some()))?;
    link.send_u64(p.insight.as_ref().map_or(0, InsightTap::base))?;
    link.tag(u8::from(p.ghost.is_some()))?;
    link.send_images(images)?;
    link.send_clips(clips)
}

pub(super) fn recv_request(link: &mut Link, lane: usize, srv: &mut dyn LaneServer) -> io::Result<BatchLaneAdmit> {
    let n = link.recv_u64()? as usize;
    let prompt = (0..n).map(|_| link.recv_i32()).collect::<io::Result<_>>()?;
    let mut params = link.recv_params()?;
    let flag = |link: &mut Link| match link.code()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(bad("invalid worker flag")),
    };
    params.non_speculative = flag(link)?;
    params.spec_k = link.recv_width()?;
    params.force_draft_k = link.recv_width()?;
    params.draft_tokens = link.recv_draft_tokens()?;
    params.set_reuse(link.code()?)?;
    let wants = flag(link)?;
    let base = link.recv_u64()?;
    if wants {
        let tap = InsightTap::new();
        tap.set_base(base);
        params.insight = Some(tap);
    }
    if flag(link)? {
        // The parent holds the request's own tap: here it says that the drafts are wanted.
        params.ghost = Some(crate::ghost::GhostTap::new(|_| ()));
    }
    match srv.image_input() {
        Some((spec, limits)) => {
            let images = link.recv_images(&limits, Some(spec))?;
            srv.set_images(lane, images);
        }
        None if link.recv_u64()? == 0 => {}
        None => return Err(bad("a text load received images")),
    }
    let clips = link.recv_clips(srv.audio_input().as_ref())?;
    srv.set_clips(lane, clips);
    Ok(BatchLaneAdmit { lane, prompt, params })
}

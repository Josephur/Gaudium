//! Direct batch owners return verified target tokens at K=0. The learner
//! can consume these while leaving admission, lane widths and sampling alone.
use super::*;
use crate::engine::{FeedHead, LaneFeed, LaneJob, LaneOut, LaneView};

pub(crate) struct Capture<'a> {
    runtime: &'a Runtime,
    version: u64,
    group: u8,
    explicit: Option<u8>,
    prompts: bool,
    responses: bool,
    request: Request<'a>,
}

impl Runtime {
    pub(crate) fn lane_capture<'a>(&'a self, prompt: &[i32], request: Request<'a>) -> Option<Capture<'a>> {
        let sh = &self.shared;
        let version = self.admission_version();
        let modes = sh.modes();
        let prompts = !request.media && sh.options.source.prompts();
        let responses = sh.options.source.responses();
        if !sh.teacher_only
            || !request.current(version)
            || !(modes.passive || modes.idle)
            || !(prompts || responses)
            || !sh.progress.lock().unwrap().learning()
        {
            return None;
        }
        let explicit = request.category.map(|s| sh.course.group(s));
        let (group, _) = self.request_group(prompt, explicit, prompts);
        Some(Capture {
            runtime: self,
            version,
            group,
            explicit,
            prompts,
            responses,
            request,
        })
    }
}

impl Capture<'_> {
    // TODO(rusty-bends-overhaul): each successful choice has fresh history,
    // the prompt counts once, and a revoked permission cannot be restored
    // for an old request by a concurrent pause/resume.
    pub(crate) fn finish(self, prompt: &[i32], reports: &[Result<GenReport, String>]) {
        let request = self.request;
        let replies = reports
            .iter()
            .flatten()
            .filter(|r| r.drafted == 0 && !request.cuts(r))
            .map(|r| r.generated_tokens.as_slice());
        self.replies(prompt, replies)
    }

    pub(super) fn replies<'a>(self, prompt: &[i32], replies: impl Iterator<Item = &'a [i32]>) {
        let sh = &self.runtime.shared;
        let make_tap = || {
            let p = sh.progress.lock().unwrap();
            (sh.version.load(Ordering::Acquire) == self.version && p.learning()).then(|| {
                let obs = self.runtime.observation(self.group, self.explicit, true);
                Tap::new(None, Some(obs), 0, History::default())
            })
        };
        let mut seen = Observed::default();
        let mut first = true;
        for reply in replies {
            if first && self.prompts {
                let Some(tap) = make_tap() else { return };
                tap.seed_labels(&prompt[prompt.len().saturating_sub(4096)..]);
                seen.languages |= tap.observed().languages;
            }
            first = false;
            if self.responses {
                let Some(tap) = make_tap() else { return };
                tap.seed_labels(reply);
                seen.languages |= tap.observed().languages;
            }
        }
        if !first {
            self.runtime
                .observe(seen, Duration::ZERO, self.version, false);
            self.runtime.wake();
        }
    }
}

/// Send a synthetic lesson through the native lane session, including its
/// normal cancellation and drain handshake. Never close an active worker
/// just because a foreground ticket arrived.
pub(super) fn lesson(
    engine: &mut dyn GenEngine,
    prompt: Vec<i32>,
    params: GenParams,
    cancel: Arc<AtomicBool>,
) -> Result<GenReport, String> {
    struct One(Option<LaneJob>);
    impl LaneFeed for One {
        fn head(&mut self, idle: bool) -> FeedHead {
            if self.0.is_some() {
                FeedHead::Job { exclusive: true }
            } else if idle {
                FeedHead::End
            } else {
                FeedHead::Empty
            }
        }
        fn take(&mut self) -> Option<LaneJob> {
            self.0.take()
        }
        fn lanes(&mut self, _: &[LaneView]) {}
    }
    let (send, recv) = std::sync::mpsc::sync_channel(1);
    let job = LaneJob {
        id: 0,
        prompt,
        params,
        cancel,
        images: None,
        audio: None,
        out: Box::new(move |event| {
            if let LaneOut::Done(done) = event {
                let _ = send.try_send(done.report);
            }
        }),
    };
    engine.serve_lanes(&mut One(Some(job)))?;
    recv.try_recv()
        .map_err(|_| "DFusion lesson ended without a lane report")?
}

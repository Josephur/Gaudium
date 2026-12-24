//! What a Direct worker tells its parent of a request as it runs: the prompt rows read, the first
//! token, each decode step and the drafts a step verifies. The parent replays it on a reporter of
//! its own, so the server's live numbers, `return_progress` and draft previews are those of an
//! engine in its own process.
use super::direct_wire::{bad, Link};
use super::GenParams;
use crate::ghost::GhostDraft;
use crate::live_report::{LaunchEvent, LaunchKind, LiveReporter, ProfileHandle};
use std::io;

/// Longest block of drafts one step verifies.
const MAX_DRAFTS: usize = 64;

/// One report of a worker's request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Launch {
    /// `rows` prompt rows are in the context, `cached` of them from an earlier request.
    Prompt { rows: u64, cached: u64 },
    First { ttft_ms: f64 },
    Step { emitted: u64, drafted: u64, accepted: u64 },
}

impl Launch {
    pub(super) fn of(ev: &LaunchEvent) -> Self {
        match ev.kind {
            LaunchKind::Prefill => Self::Prompt { rows: ev.prefill_pos, cached: ev.prompt_cached },
            LaunchKind::First => Self::First { ttft_ms: ev.ttft_ms },
            LaunchKind::Step => Self::Step { emitted: ev.launch_emitted, drafted: ev.launch_drafted, accepted: ev.launch_accepted },
        }
    }

    /// A step that verified `drafts` and handed out `tokens`.
    // TODO(rusty-bends-overhaul): accepted <= min(emitted, drafted), and counts the leading tokens
    // that are the step's drafts.
    pub(super) fn step(drafts: &[i32], tokens: &[(usize, i32)]) -> Self {
        let accepted = drafts.iter().zip(tokens).take_while(|(d, t)| **d == t.1).count();
        Self::Step { emitted: tokens.len() as u64, drafted: drafts.len() as u64, accepted: accepted as u64 }
    }
}

impl Link {
    pub(super) fn send_launch(&mut self, l: Launch) -> io::Result<()> {
        let (kind, words) = match l {
            Launch::Prompt { rows, cached } => (0, [rows, cached, 0]),
            Launch::First { ttft_ms } => (1, [ttft_ms.to_bits(), 0, 0]),
            Launch::Step { emitted, drafted, accepted } => (2, [emitted, drafted, accepted]),
        };
        self.tag(kind)?;
        words.into_iter().try_for_each(|w| self.send_u64(w))
    }

    pub(super) fn recv_launch(&mut self) -> io::Result<Launch> {
        let kind = self.code()?;
        let [a, b, c] = [self.recv_u64()?, self.recv_u64()?, self.recv_u64()?];
        match kind {
            0 if b <= a => Ok(Launch::Prompt { rows: a, cached: b }),
            1 if f64::from_bits(a).is_finite() => Ok(Launch::First { ttft_ms: f64::from_bits(a) }),
            2 if c <= a.min(b) => Ok(Launch::Step { emitted: a, drafted: b, accepted: c }),
            _ => Err(bad("invalid worker launch")),
        }
    }

    pub(super) fn send_drafts(&mut self, drafts: &[i32]) -> io::Result<()> {
        self.send_u64(drafts.len() as u64)?;
        drafts.iter().try_for_each(|&id| self.send_i32(id))
    }

    pub(super) fn recv_drafts(&mut self) -> io::Result<Vec<i32>> {
        match self.recv_u64()? as usize {
            n @ 1..=MAX_DRAFTS => (0..n).map(|_| self.recv_i32()).collect(),
            _ => Err(bad("invalid worker drafts")),
        }
    }
}

/// What a request that has `generated` tokens is shown of the `drafts` a worker sent.
// TODO(rusty-bends-overhaul): only a request that asked is shown drafts, behind its first token, and
// only words of the vocabulary, no more than the tokens it still takes.
pub(super) fn shown(p: &GenParams, vocab: usize, generated: u64, drafts: &[i32]) -> io::Result<Option<GhostDraft>> {
    if p.ghost.is_none() {
        return Err(bad("unsolicited worker drafts"));
    }
    if generated == 0 {
        return Err(bad("worker drafts before the first token"));
    }
    // (a drafter that proposes an id that is no word ends the preview there, not the request)
    let words = drafts.iter().take_while(|&&id| id >= 0 && (id as usize) < vocab).count();
    let shown = GhostDraft::of(&drafts[..words], p.max_new.saturating_sub(generated));
    Ok(shown.map(|d| GhostDraft { width: drafts.len() as u64, ..d }))
}

/// The parent's side: the reporter the server reads.
pub(super) struct Feed {
    live: LiveReporter,
    /// Tokens of the current request the worker has reported in a launch.
    told: u64,
}

impl Feed {
    pub(super) fn new(label: &str) -> Self {
        Self { live: LiveReporter::in_memory("gaudium", env!("CARGO_PKG_VERSION"), label), told: 0 }
    }

    pub(super) fn handle(&self) -> ProfileHandle {
        self.live.profile_handle()
    }

    pub(super) fn begin(&mut self, prompt: usize, label: &str, notes: &str) {
        self.told = 0;
        self.live.begin_request(prompt as u64, label, notes);
    }

    // TODO(rusty-bends-overhaul): a launch is replayed only when the parent holds its tokens, so the
    // counts the server shows never run ahead of the reply.
    pub(super) fn launch(&mut self, l: Launch, generated: usize) -> io::Result<()> {
        let told = self.told + match l {
            Launch::Prompt { .. } | Launch::First { .. } => 0,
            Launch::Step { emitted, .. } => emitted,
        };
        match l {
            Launch::Prompt { rows, cached } => {
                self.live.set_cached(cached);
                self.live.prefill_progress(rows);
            }
            Launch::First { ttft_ms } if self.told == 0 => {
                self.told = 1;
                self.live.first_token(Some(ttft_ms), 1);
            }
            Launch::Step { emitted, drafted, accepted } if self.told > 0 && told <= generated as u64 => {
                self.told = told;
                self.live.step(emitted, drafted, accepted);
            }
            _ => return Err(bad("a worker launch without its tokens")),
        }
        Ok(())
    }

    /// The worker's newest profile block, if the observation it sent is one.
    pub(super) fn observed(&self, block: Option<String>) {
        if let Some(block) = block {
            self.live.set_profile(block);
        }
    }

    /// Shows the request the drafts of the step whose tokens come next.
    pub(super) fn drafts(p: &GenParams, vocab: usize, generated: &[i32], drafts: &[i32]) -> io::Result<()> {
        if let Some(d) = shown(p, vocab, generated.len() as u64, drafts)? {
            p.ghost.iter().for_each(|tap| tap.emit(&d));
        }
        Ok(())
    }

    pub(super) fn end(&self, cancelled: Option<bool>) {
        self.live.end_request_with(match cancelled {
            Some(true) => "cancelled",
            Some(false) => "done",
            None => "error",
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{os::unix::net::UnixStream, sync::{Arc, Mutex}};

    #[test]
    fn a_step_counts_its_leading_drafts() {
        let of = |drafts: &[i32], tokens: &[i32]| match Launch::step(drafts, &tokens.iter().map(|&t| (0, t)).collect::<Vec<_>>()) {
            Launch::Step { emitted, drafted, accepted } => (emitted, drafted, accepted),
            _ => unreachable!(),
        };
        assert_eq!(of(&[], &[5]), (1, 0, 0));
        assert_eq!(of(&[5, 6, 7], &[5, 9]), (2, 3, 1));
        assert_eq!(of(&[5, 6], &[5, 6, 8]), (3, 2, 2));
        // an end token among the drafts ends the reply there
        assert_eq!(of(&[5, 6, 7], &[5, 6]), (2, 3, 2));
        assert_eq!(of(&[5, 6], &[9]), (1, 2, 0));
    }

    #[test]
    fn launches_and_drafts_cross_the_link() {
        let (a, b) = UnixStream::pair().unwrap();
        let (mut a, mut b) = (Link::new(a).unwrap(), Link::new(b).unwrap());
        let all = [Launch::Prompt { rows: 512, cached: 64 }, Launch::First { ttft_ms: 12.5 }, Launch::Step { emitted: 4, drafted: 7, accepted: 3 }];
        for l in all {
            a.send_launch(l).unwrap();
        }
        a.send_drafts(&[3, 4]).unwrap();
        a.send_launch(Launch::Step { emitted: 1, drafted: 7, accepted: 2 }).unwrap();
        a.send_drafts(&[0; MAX_DRAFTS + 1]).unwrap();
        a.flush().unwrap();
        for l in all {
            assert_eq!(b.recv_launch().unwrap(), l);
        }
        assert_eq!(b.recv_drafts().unwrap(), [3, 4]);
        assert!(b.recv_launch().is_err());
        assert!(b.recv_drafts().is_err());
    }

    #[test]
    fn the_parent_reports_what_the_worker_did() {
        let mut feed = Feed::new("test");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        feed.handle().set_launch_sink(Some(Box::new(move |ev| sink.lock().unwrap().push(Launch::of(ev)))));
        feed.begin(10, "test", "");
        assert!(feed.launch(Launch::Step { emitted: 1, drafted: 0, accepted: 0 }, 1).is_err());
        let run = [Launch::Prompt { rows: 8, cached: 4 }, Launch::First { ttft_ms: 3.0 }, Launch::Step { emitted: 3, drafted: 4, accepted: 2 }];
        for l in run {
            feed.launch(l, 4).unwrap();
        }
        assert_eq!(*seen.lock().unwrap(), run);
        // the reply holds no fifth token yet
        assert!(feed.launch(Launch::Step { emitted: 1, drafted: 0, accepted: 0 }, 4).is_err());
        let sum = feed.handle().request_summary().unwrap();
        assert_eq!((sum.gen_tokens, sum.launches, sum.drafted, sum.accepted), (4, 1, 4, 2));
    }

    #[test]
    fn drafts_are_shown_to_a_request_that_asked() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let p = GenParams { max_new: 8, ghost: Some(crate::ghost::GhostTap::new(move |d| sink.lock().unwrap().push(d.ids.clone()))), ..Default::default() };
        Feed::drafts(&p, 100, &[1, 2], &[7, 8, 9]).unwrap();
        assert_eq!(*seen.lock().unwrap(), [vec![7, 8, 9]]);
        assert!(Feed::drafts(&p, 100, &[], &[7]).is_err());
        Feed::drafts(&p, 100, &[1], &[100, 7]).unwrap();
        Feed::drafts(&p, 100, &[1], &[-1]).unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
        let cut = shown(&p, 100, 1, &[7, 8, 100, 9]).unwrap().unwrap();
        assert_eq!((cut.ids, cut.width), (vec![7, 8], 4));
        assert!(Feed::drafts(&GenParams::default(), 100, &[1], &[7]).is_err());
    }
}

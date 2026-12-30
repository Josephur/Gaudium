//! The server's side of a pick in a batch, for requests with a grammar, penalties or logprobs.
//!
//! The server owns grammar state, token counts and the logprob sink. Only
//! requests using those features send a row across the worker socket.
use super::{
    direct_wire::{bad, Link},
    direct_close::Failed,
    host_pick::Picker,
    listed_pick,
    qwen3::{park_tier::ParkReport, ForkRecord},
    GenParams,
};
use std::io::{self, Read, Write};

pub(super) const ROW: u8 = 15;
/// The list of a row's best scores ([`direct_row_list`]) in place of the row: the answer is a token,
/// a refusal, or [`NEED_ROW`].
pub(super) const LIST: u8 = 32;
/// Capture-only [`ROW`] request: on an accepted pick the parent replies with the token (`i32`)
/// followed by the unmasked selected-token log-probability (`f32`, or `NaN` when a request mask —
/// bias, penalties, or grammar — was active). Never sent when capture is off.
// TODO(rusty-bends-overhaul): ROW_LOGPROB is sent only when capture asks for logprobs; capture-off
// frames remain byte-identical and masked rows report NaN.
pub(super) const ROW_LOGPROB: u8 = 34;
/// The answers to a row or a list that name no token.
const REFUSED: i32 = -1;
const NEED_ROW: i32 = -2;
/// The drafts a lane's step verifies, ahead of its tokens.
pub(super) const LANE_DRAFTS: u8 = 31;
pub(super) struct Control {
    picker: Picker,
    pub error: Option<String>,
    /// Prompt tokens in front of output index 0.
    prompt: usize,
    /// Where the pick differed from the token the request forces.
    pub forks: Vec<ForkRecord>,
}

impl Control {
    pub fn new(p: &GenParams, prompt: usize) -> Option<Self> {
        (p.host_picked() || p.logprobs.is_some()).then(|| Self {
            picker: Picker::begin(p, prompt),
            error: None,
            prompt,
            forks: Vec::new(),
        })
    }

    /// Picks the token of output index `pos` from a full logits row with the request's
    /// penalties, bias and grammar (`noise`: the sampler's draw index), and records its log
    /// probabilities when the request asked for them. A row with a NaN or an infinity is refused.
    /// A token the request forces at that position takes the pick's place.
    // TODO(rusty-bends-overhaul): the token returned, scored and committed is the forced one where
    // there is one, and a fork is recorded exactly where the pick differs from it.
    pub fn pick_row(&mut self, p: &GenParams, row: &mut [u16], pos: u32, noise: u32) -> Result<i32, String> {
        self.picker.pick_checked_row(p, row, self.prompt, pos, noise, &mut self.forks)
    }

    pub fn pick_row_with_logprob(
        &mut self,
        p: &GenParams,
        row: &mut [u16],
        pos: u32,
        noise: u32,
    ) -> Result<(i32, Option<f32>), String> {
        self.picker
            .pick_checked_row_with_logprob(p, row, self.prompt, pos, noise, &mut self.forks)
    }

    /// The token [`Self::pick_row`] picks from the row, taken from the list of its best scores. None: the list
    /// does not decide it, and nothing has changed.
    // TODO(rusty-bends-overhaul): a list and then its row pick one token and commit it once.
    pub fn pick_list(&mut self, p: &GenParams, list: &[u8], vocab: usize, pos: u32, noise: u32) -> Result<Option<i32>, String> {
        if !listed_pick::serves(p, vocab as u64) {
            return Ok(None);
        }
        self.picker.pick_proven(p, |counts, gate| listed_pick::of_list(p, vocab, list, counts, gate, pos, noise))
    }

    /// Answers a row, or its list (`tag`), with the pick; whether there was one: behind a list that does not decide it
    /// comes the row. Ordinary path for capture-off connections (does not inspect `ROW_LOGPROB`).
    // TODO(rusty-bends-overhaul): accept one complete row per output token;
    // the history index and random draw index differ by the model's offset.
    pub fn answer(
        &mut self,
        link: &mut Link,
        tag: u8,
        p: &GenParams,
        vocab: u64,
        position: u64,
        predicted: bool,
    ) -> io::Result<bool> {
        self.answer_mode::<false>(link, tag, p, vocab, position, predicted)
    }

    /// Capture-on variant of [`Self::answer`]: also handles [`ROW_LOGPROB`] by appending the
    /// unmasked selected-token log-probability (`f32::NAN` when a request mask was active).
    pub fn answer_with_logprob(
        &mut self,
        link: &mut Link,
        tag: u8,
        p: &GenParams,
        vocab: u64,
        position: u64,
        predicted: bool,
    ) -> io::Result<bool> {
        self.answer_mode::<true>(link, tag, p, vocab, position, predicted)
    }

    fn answer_mode<const ACCEPT_LOGPROB: bool>(
        &mut self,
        link: &mut Link,
        tag: u8,
        p: &GenParams,
        vocab: u64,
        position: u64,
        predicted: bool,
    ) -> io::Result<bool> {
        let n = link.recv_u64()?;
        if n == 0 || n != vocab || self.error.is_some() {
            return Err(bad("invalid batch host readout"));
        }
        let n = usize::try_from(n).map_err(|_| bad("row overflow"))?;
        let pos = u32::try_from(position).map_err(|_| bad("batch position overflow"))?;
        let noise = if predicted {
            pos
        } else {
            pos.checked_sub(1)
                .ok_or_else(|| bad("empty batch prompt"))?
        };
        let picked = if tag == LIST {
            let mut list = [0; direct_row_list::LIST_BYTES as usize];
            link.read.read_exact(&mut list)?;
            self.pick_list(p, &list, n, pos, noise)
                .map(|t| t.map(|tok| (tok, None)))
        } else {
            let mut row = link.recv_bf16(n)?;
            if ACCEPT_LOGPROB && tag == ROW_LOGPROB {
                self.pick_row_with_logprob(p, &mut row, pos, noise).map(Some)
            } else {
                self.pick_row(p, &mut row, pos, noise)
                    .map(|tok| Some((tok, None)))
            }
        };
        let decided = !matches!(picked, Ok(None));
        match picked {
            Ok(Some((tok, lp))) => {
                link.send_i32(tok)?;
                if ACCEPT_LOGPROB && tag == ROW_LOGPROB {
                    link.send_f32(lp.unwrap_or(f32::NAN))?;
                }
            }
            Ok(None) => link.send_i32(NEED_ROW)?,
            Err(e) => {
                self.error = Some(e);
                link.send_i32(REFUSED)?;
            }
        }
        link.flush()?;
        Ok(decided)
    }
}

/// The lanes whose rows the parent picks from.
#[derive(Default)]
pub(crate) struct HostRows<'a> {
    pub(super) mask: u64,
    /// Those of them whose picks a list of the row's best scores may decide ([`listed_pick::serves`]).
    pub(super) lists: u64,
    pub(super) link: Option<&'a mut Link>,
    /// Capture-only sink for unmasked selected-token log-probabilities returned by the parent on
    /// decode steps (`None` whenever capture is off).
    pub(super) logprobs: Option<&'a mut Vec<f32>>,
}

impl HostRows<'_> {
    pub fn needs(&self, lane: usize) -> bool {
        lane < 64 && self.mask & (1u64 << lane) != 0
    }

    /// Whether the parent may pick lane `lane`'s token from a list.
    pub(super) fn takes_lists(&self, lane: usize) -> bool {
        self.needs(lane) && self.lists & (1u64 << lane) != 0
    }

    /// The parent's pick from the list of a row's best scores. None: it needs the row.
    // TODO(rusty-bends-overhaul): behind a list that does not decide a token comes its row, before any other message.
    fn pick_list_mode<const CAPTURE_LP: bool>(
        &mut self,
        lane: usize,
        list: &[u8],
        vocab: usize,
    ) -> io::Result<Option<Result<i32, Stopped>>> {
        let w = self.link.as_deref_mut().ok_or_else(|| bad("missing host link"))?;
        w.tag(LIST)?;
        w.send_u64(lane as u64)?;
        w.send_u64(vocab as u64)?;
        w.write.write_all(list)?;
        w.flush()?;
        match w.recv_pick()? {
            NEED_ROW => Ok(None),
            REFUSED => Ok(Some(Err(Stopped::ByParent))),
            t if (t as usize) < vocab => {
                // `listed_pick::serves` only holds for masked (`p.host_picked()`) requests, so
                // GDMTAPS1 records NaN rather than mixing masked rows with unmasked rows.
                if CAPTURE_LP {
                    if let Some(lps) = self.logprobs.as_deref_mut() {
                        lps.push(f32::NAN);
                    }
                }
                Ok(Some(Ok(t)))
            }
            _ => Err(bad("invalid host batch token")),
        }
    }

    /// Tells the parent at once which drafts the step of `lane` verifies (at least one). Without a
    /// parent nobody asked.
    pub(super) fn show_drafts(&mut self, lane: usize, drafts: &[i32]) -> io::Result<()> {
        let Some(w) = self.link.as_deref_mut() else { return Ok(()) };
        w.tag(LANE_DRAFTS)?;
        w.send_u64(lane as u64)?;
        w.send_drafts(drafts)?;
        w.flush()
    }

    // TODO(rusty-bends-overhaul): send only this active lane's vocabulary.
    // A rejected pick retires that lane before another input is submitted.
    #[cfg(test)]
    pub fn pick_strided(
        &mut self,
        lane: usize,
        raw: &[u8],
        vocab: usize,
        stride: usize,
    ) -> io::Result<Option<i32>> {
        self.pick_row(lane, lane, raw, vocab, stride)
    }

    /// The row of a lane inside a transfer that need not start at lane zero (ordinary capture-off path).
    #[cfg(test)]
    pub(super) fn pick_row(
        &mut self,
        lane: usize,
        row: usize,
        raw: &[u8],
        vocab: usize,
        stride: usize,
    ) -> io::Result<Option<i32>> {
        self.pick_row_mode::<false>(lane, row, raw, vocab, stride)
    }

    /// Capture-on variant of [`Self::pick_row`]: sends [`ROW_LOGPROB`] and records the parent's
    /// unmasked selected-token log-probability into `self.logprobs`.
    #[cfg(test)]
    pub(super) fn pick_row_with_logprob(
        &mut self,
        lane: usize,
        row: usize,
        raw: &[u8],
        vocab: usize,
        stride: usize,
    ) -> io::Result<Option<i32>> {
        self.pick_row_mode::<true>(lane, row, raw, vocab, stride)
    }

    fn pick_row_mode<const CAPTURE_LP: bool>(
        &mut self,
        lane: usize,
        row: usize,
        raw: &[u8],
        vocab: usize,
        stride: usize,
    ) -> io::Result<Option<i32>> {
        if stride < vocab {
            return Err(bad("invalid host row stride"));
        }
        let bytes = vocab
            .checked_mul(2)
            .ok_or_else(|| bad("vocabulary overflow"))?;
        let start = row
            .checked_mul(stride)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| bad("lane overflow"))?;
        let row = raw
            .get(start..)
            .and_then(|r| r.get(..bytes))
            .filter(|_| self.needs(lane))
            .ok_or_else(|| bad("invalid host batch row"))?;
        let w = self
            .link
            .as_deref_mut()
            .ok_or_else(|| bad("missing host link"))?;
        w.tag(if CAPTURE_LP { ROW_LOGPROB } else { ROW })?;
        w.send_u64(lane as u64)?;
        w.send_u64(vocab as u64)?;
        w.write.write_all(row)?;
        w.flush()?;
        match w.recv_pick()? {
            REFUSED => Ok(None),
            t if (t as usize) < vocab => {
                if CAPTURE_LP {
                    let lp = w.recv_f32()?;
                    if let Some(lps) = self.logprobs.as_deref_mut() {
                        lps.push(lp);
                    }
                }
                Ok(Some(t))
            }
            _ => Err(bad("invalid host batch token")),
        }
    }
}

use super::{direct_row_list, direct_sampling::{Draw, Row}, GenReport};
use std::time::Instant;

/// The model owns only its token representation and auxiliary recurrence.
pub(super) struct Lane<T, A = ()> {
    pub prompt: Vec<T>,
    pub params: GenParams,
    pub generated: Vec<i32>,
    pub pos: usize,
    pub auxiliary: A,
    pub started: Instant,
    pub first_tok_at: Option<Instant>,
    /// The steps that wrote the reply ([`Lane::stepped`]).
    steps: u64,
    /// Its tokens taken from the lists of their rows' best scores, and from whole rows.
    pub rows: [u64; 2],
    /// Rows of the prompt that were not read again, and tokens it shared with the prompt they are of.
    pub reused: [usize; 2],
    pub drafts: Drafts,
    /// What parking did for it (`None`: the load parks nothing).
    pub park: Option<ParkReport>,
}

/// The drafts of a request, step by step.
#[derive(Default)]
pub(super) struct Drafts {
    /// Drafts verified and kept, by their place in the step.
    tried: Vec<u64>,
    kept: Vec<u64>,
}

impl Drafts {
    /// A step verified `drafted` drafts and kept the first `accepted`.
    // TODO(rusty-bends-overhaul): no place keeps more drafts than it tried.
    pub(super) fn step(&mut self, drafted: usize, accepted: usize) {
        for (list, n) in [(&mut self.tried, drafted), (&mut self.kept, accepted.min(drafted))] {
            if list.len() < drafted {
                list.resize(drafted, 0);
            }
            list[..n].iter_mut().for_each(|v| *v += 1);
        }
    }

    /// The share of kept drafts by their place in the step.
    pub(super) fn rates(&self) -> Vec<f64> {
        self.kept.iter().zip(&self.tried).map(|(&k, &n)| k as f64 / n.max(1) as f64).collect()
    }
}

impl<T, A> Lane<T, A> {
    pub(super) fn new(prompt: Vec<T>, params: GenParams, auxiliary: A) -> Self {
        Self {
            prompt,
            params,
            generated: Vec::new(),
            pos: 0,
            auxiliary,
            started: Instant::now(),
            first_tok_at: None,
            steps: 0,
            rows: [0; 2],
            reused: [0; 2],
            drafts: Drafts::default(),
            park: None,
        }
    }

    /// Counts a step of this lane. What runs before the first token reads the prompt and is part of
    /// the time to that token, so it is no step of the reply.
    // TODO(rusty-bends-overhaul): a reply without drafts reports one step fewer than its tokens.
    pub(super) fn stepped(&mut self) {
        self.steps += u64::from(!self.generated.is_empty());
    }

    pub(super) fn finish(
        self,
        method: &str,
        stopped_by_eos: bool,
        stopped_by_cancel: bool,
    ) -> GenReport {
        let now = Instant::now();
        let st = self;
        let ttft_ms = st
            .first_tok_at
            .map(|t| t.duration_since(st.started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| now.duration_since(st.started).as_secs_f64() * 1000.0);
        let decode_ms = st
            .first_tok_at
            .map(|t| now.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let mut r = GenReport { park: st.park, ..GenReport::default() };
        r.prompt_tokens = st.prompt.len();
        r.ttft_ms = ttft_ms;
        r.prefill_tok_s = if ttft_ms > 0.0 {
            st.prompt.len() as f64 / (ttft_ms / 1000.0)
        } else {
            0.0
        };
        r.decode_ms = decode_ms;
        r.decode_tok_s = if decode_ms > 0.0 && st.generated.len() > 1 {
            (st.generated.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        r.stopped_by_eos = stopped_by_eos;
        r.stopped_by_cancel = stopped_by_cancel;
        r.launches = st.steps;
        if st.steps > 0 {
            // (the first token is the prompt's)
            r.ms_per_step = decode_ms / st.steps as f64;
            r.tokens_per_launch = st.generated.len().saturating_sub(1) as f64 / st.steps as f64;
        }
        [r.shortlist_rows, r.full_rows] = st.rows;
        (r.reused_tokens, r.prefix_common) = (st.reused[0] as u64, st.reused[1] as u64);
        let Drafts { tried, kept } = &st.drafts;
        if !tried.is_empty() {
            (r.drafted, r.draft_accepted) = (tried.iter().sum(), kept.iter().sum());
            r.accept_per_pos = st.drafts.rates();
        }
        r.generated_tokens = st.generated;
        r.method = method.to_owned();
        r
    }
}

/// The scores of a finished row are not finite. The step is over and the card at rest: the request ends, and
/// an engine that cannot clear what it wrote closes ([`Failed::not_finite`]).
pub(super) use super::direct_close::NOT_FINITE;

/// What the card's arg-max names when any score of a row is not finite. It is a token too, so a row it is
/// named for is read.
pub(super) const NO_PICK: i32 = 0;

/// Whether the card's own choice `pick` comes from the `vocab` scores of `row` that are not finite. Only a
/// row whose choice may be none is read.
// TODO(rusty-bends-overhaul): no token the card names for a row containing any non-finite score is handed out.
pub(super) fn unfounded(pick: i32, vocab: usize, row: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<bool, String> {
    if pick != NO_PICK {
        return Ok(false);
    }
    let row = row()?;
    Ok(!crate::logit_row::finite_bytes(row.get(..vocab * 2).ok_or("a short row of scores")?))
}

/// A request that ends without its next token.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Stopped {
    /// The parent refused the row and knows why. The rows of the request are sound.
    ByParent,
    /// Of a row the parent never saw: it is told, and the request leaves no rows for another one.
    Refused(&'static str),
}

#[derive(Default)]
pub(super) struct Picks {
    pub greedy: Vec<usize>,
    samples: Vec<Draw>,
    host: Vec<usize>,
    /// The lanes of `host` that a list may decide.
    hosted_lists: Vec<usize>,
}

impl Picks {
    pub(super) fn add<T, A>(
        &mut self,
        i: usize,
        lane: &Lane<T, A>,
        position: usize,
        host: &HostRows<'_>,
    ) -> Result<(), String> {
        if host.needs(i) {
            self.host.push(i);
            if host.takes_lists(i) {
                self.hosted_lists.push(i);
            }
        } else if !lane
            .params
            .force_tokens
            .as_ref()
            .is_some_and(|f| lane.generated.len() < f.len())
        {
            if lane.params.temperature <= 0.0 {
                self.greedy.push(i);
            } else {
                self.samples.push(Draw::new(i, position, &lane.params)?);
            }
        }
        Ok(())
    }
    /// Removes a lane from every pick list (used when a Phase-1 `Mode::Auto` probe arms and
    /// restarts its prompt instead of emitting an unsteered token 0).
    pub(super) fn drop_lane(&mut self, lane: usize) {
        self.greedy.retain(|&l| l != lane);
        self.samples.retain(|d| d.lane != lane);
        self.host.retain(|&l| l != lane);
        self.hosted_lists.retain(|&l| l != lane);
    }

    /// Lanes whose token the list of their row can decide: a draw of few enough tokens, the parent's pick, or the largest where the
    /// card does not name it (`named`: it does).
    pub(super) fn lists(&self, named: bool) -> bool {
        !named && !self.greedy.is_empty() || self.samples.iter().any(Draw::takes_lists) || !self.hosted_lists.is_empty()
    }

    /// Takes the tokens of [`Self::lists`] that the lists of the lanes' rows decide ([`direct_row_list`], one a lane),
    /// and names their lanes, and those the parent refused. The others are read from their rows ([`Self::rows`]).
    // TODO(rusty-bends-overhaul): a lane's token comes from its list or from its row, and is the same from both.
    pub(super) fn listed(&mut self, lists: &[u8], vocab: usize, named: bool, host: &mut HostRows<'_>, picked: &mut [i32]) -> Result<Listed, Failed> {
        self.listed_from(0, lists, vocab, named, host, picked)
    }

    /// [`Self::listed`] of lists whose first is of lane `first`.
    fn listed_from(&mut self, first: usize, lists: &[u8], vocab: usize, named: bool, host: &mut HostRows<'_>, picked: &mut [i32]) -> Result<Listed, Failed> {
        self.listed_from_mode::<false>(first, lists, vocab, named, host, picked)
    }

    fn listed_from_mode<const CAPTURE_LP: bool>(&mut self, first: usize, lists: &[u8], vocab: usize, named: bool, host: &mut HostRows<'_>, picked: &mut [i32]) -> Result<Listed, Failed> {
        let list = |lane: usize| direct_row_list::of_row(lists, lane.checked_sub(first).ok_or("a list before the first lane's")?);
        let largest = if named { vec![] } else { std::mem::take(&mut self.greedy) }.into_iter().map(Draw::largest);
        let draws: Vec<Draw> = largest.chain(std::mem::take(&mut self.samples)).collect();
        let mut out = Listed::default();
        for draw in draws {
            let lane = draw.lane();
            match draw.listed(list(lane)?, vocab)? {
                Some(token) => {
                    picked[lane] = token as i32;
                    out.decided.push(lane);
                }
                None => self.samples.push(draw),
            }
        }
        for lane in std::mem::take(&mut self.hosted_lists) {
            match host.pick_list_mode::<CAPTURE_LP>(lane, list(lane)?, vocab).map_err(lost)? {
                Some(Ok(token)) => {
                    picked[lane] = token;
                    out.decided.push(lane);
                }
                Some(Err(why)) => out.stopped.push((lane, why)),
                None => continue,
            }
            self.host.retain(|&l| l != lane);
        }
        Ok(out)
    }

    // Share one device download across ordinary draws and host-controlled lanes.
    // Only a failed constraint and scores that are not finite retire a lane, and that lane alone.
    // Protocol errors abort the session.
    pub(super) fn resolve(
        self,
        raw: &[u8],
        stride: usize,
        vocab: usize,
        host: &mut HostRows<'_>,
        picked: &mut [i32],
    ) -> Result<Vec<(usize, Stopped)>, Failed> {
        self.resolve_from(0, raw, stride, vocab, host, picked)
    }

    /// The lanes whose logits must leave the card.
    pub(super) fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        let samples = self.samples.iter().map(Row::lane);
        samples.chain(self.host.iter().copied())
    }

    // TODO(rusty-bends-overhaul): `raw` starts at the row of lane `first`,
    // which is at or below every lane that needs one.
    pub(super) fn resolve_from(
        self,
        first: usize,
        raw: &[u8],
        stride: usize,
        vocab: usize,
        host: &mut HostRows<'_>,
        picked: &mut [i32],
    ) -> Result<Vec<(usize, Stopped)>, Failed> {
        self.resolve_from_mode::<false>(first, raw, stride, vocab, host, picked)
    }

    fn resolve_from_mode<const CAPTURE_LP: bool>(
        self,
        first: usize,
        raw: &[u8],
        stride: usize,
        vocab: usize,
        host: &mut HostRows<'_>,
        picked: &mut [i32],
    ) -> Result<Vec<(usize, Stopped)>, Failed> {
        if self.rows().any(|lane| lane < first) {
            return Err("Direct batch row before its transfer".into());
        }
        // TODO(rusty-bends-overhaul): every lane of these picks gets a token or is among the stopped ones,
        // and no lane is stopped by the row of another.
        let mut stopped = Vec::new();
        if !self.samples.is_empty() {
            let drawn = super::direct_sampling::sample_from(first, raw, stride, vocab, &self.samples)?;
            for (row, draw) in self.samples.iter().zip(drawn) {
                match draw {
                    Ok((lane, token)) => picked[lane] = token as i32,
                    // (a draw refuses nothing else: [`Draw::pick`])
                    Err(_) => stopped.push((super::direct_sampling::Row::lane(row), Stopped::Refused(NOT_FINITE))),
                }
            }
        }
        for lane in self.host {
            let row = (lane - first).checked_mul(stride * 2).and_then(|at| raw.get(at..)?.get(..vocab * 2));
            if row.is_some_and(|row| !crate::logit_row::finite_bytes(row)) {
                stopped.push((lane, Stopped::Refused(NOT_FINITE)));
                continue;
            }
            match host
                .pick_row_mode::<CAPTURE_LP>(lane, lane - first, raw, vocab, stride)
                .map_err(lost)?
            {
                Some(token) => picked[lane] = token,
                None => stopped.push((lane, Stopped::ByParent)),
            }
        }
        Ok(stopped)
    }

    pub(super) fn needs_rows(&self) -> bool {
        !self.samples.is_empty() || !self.host.is_empty()
    }
}

/// What the lists of a step gave.
#[derive(Default)]
pub(super) struct Listed {
    /// The lanes whose tokens they decided.
    pub decided: Vec<usize>,
    pub stopped: Vec<(usize, Stopped)>,
}

/// (A row or an answer that is wrong is no lost link.)
fn lost(e: io::Error) -> Failed {
    if e.kind() == io::ErrorKind::InvalidData { Failed::from(e.to_string()) } else { Failed::link(e) }
}

/// The next token of lane `i` alone, from the row behind input row `position`: the one its request
/// forces, or the pick of the host, the sampler or the card (`predicted`). `list`: the row's best scores,
/// which may decide a draw or the host's pick. `row` reads the logits. Both run only where they are needed. [`Stopped`]:
/// there is none, and the request ends.
// TODO(rusty-bends-overhaul): the pick is the one a step of a row a lane makes of the same row.
pub(super) fn pick_alone<T, A>(
    i: usize,
    lane: &mut Lane<T, A>,
    position: usize,
    predicted: i32,
    [stride, vocab]: [usize; 2],
    host: &mut HostRows<'_>,
    list: impl FnOnce() -> Result<Option<Vec<u8>>, String>,
    row: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<Result<i32, Stopped>, Failed> {
    let mut picks = Picks::default();
    picks.add(i, lane, position, host)?;
    let mut picked = vec![0; i + 1];
    picked[i] = predicted;
    if let Some(list) = if picks.lists(true) { list()? } else { None } {
        if let Some((_, why)) = picks.listed_from(i, &list, vocab, true, host, &mut picked)?.stopped.pop() {
            return Ok(Err(why));
        }
        lane.rows[0] += u64::from(!picks.needs_rows());
    }
    if picks.needs_rows() {
        lane.rows[1] += 1;
        if let Some((_, why)) = picks.resolve_from(i, &row()?, stride, vocab, host, &mut picked)?.pop() {
            return Ok(Err(why));
        }
    } else if !picks.greedy.is_empty() && unfounded(predicted, vocab, row)? {
        return Ok(Err(Stopped::Refused(NOT_FINITE)));
    }
    let forced = lane.params.force_tokens.as_ref().and_then(|f| f.get(lane.generated.len()));
    Ok(Ok(forced.copied().unwrap_or(picked[i])))
}

/// The rows of one step as its model reads them: row `i` follows the step's input and its first `i`
/// drafts.
pub(super) trait StepRows {
    /// The card's own choice of row `row`.
    fn pick(&mut self, row: usize) -> Result<i32, String>;
    /// The logits of row `row`, one BF16 per token of the vocabulary.
    fn logits(&mut self, row: usize) -> Result<Vec<u8>, String>;
    /// The list of the best scores of that row ([`direct_row_list`]). `None`: the card makes none.
    fn list(&mut self, _row: usize) -> Result<Option<Vec<u8>>, String> {
        Ok(None)
    }
}

/// What a step of a lane stands for.
pub(super) struct Block<'a> {
    /// The position of its first row.
    pub at: usize,
    /// The drafts its further rows embed.
    pub drafts: &'a [i32],
    pub vocab: usize,
    /// Tokens the prompt and the reply may have together.
    pub limit: usize,
    /// The tokens that end a reply.
    pub eos: &'a [i32],
}

/// What a lane took from a step.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Taken {
    pub tokens: Vec<i32>,
    pub eos: bool,
    pub full: bool,
    /// A row gave no token, and the request ends.
    pub stopped: Option<Stopped>,
    /// The last token is the card's own choice.
    pub own: bool,
}

impl Taken {
    /// Of an engine that does not clear its caches between two requests: scores that are not finite close the
    /// model. `doubt`: [`Failed::not_finite`]'s.
    // TODO(rusty-bends-overhaul): what comes back never stands for such scores.
    pub(super) fn sound(self, doubt: bool) -> Result<Self, Failed> {
        if matches!(self.stopped, Some(Stopped::Refused(_))) { Err(Failed::not_finite(doubt)) } else { Ok(self) }
    }
}

/// Takes the tokens of a step for lane `i`, row by row: each is the pick a plain step makes at that
/// position, and the next row counts only where the pick is the draft it embeds.
// TODO(rusty-bends-overhaul): row i's token is taken only when the tokens of the rows before it are
// the drafts the rows embed, so each token follows from the ones handed out.
pub(super) fn take_rows<T, A>(i: usize, lane: &mut Lane<T, A>, step: Block<'_>, rows: &mut dyn StepRows, host: &mut HostRows<'_>) -> Result<Taken, Failed> {
    take_rows_mode::<false, T, A>(i, lane, step, rows, host)
}

/// Capture-on variant of [`take_rows`]: asks the parent for unmasked selected-token log-probabilities
/// via [`ROW_LOGPROB`] (or records `f32::NAN` on masked shortlist picks) into `host.logprobs`.
pub(super) fn take_rows_with_capture_logprobs<T, A>(
    i: usize,
    lane: &mut Lane<T, A>,
    step: Block<'_>,
    rows: &mut dyn StepRows,
    host: &mut HostRows<'_>,
) -> Result<Taken, Failed> {
    take_rows_mode::<true, T, A>(i, lane, step, rows, host)
}

fn take_rows_mode<const CAPTURE_LP: bool, T, A>(i: usize, lane: &mut Lane<T, A>, step: Block<'_>, rows: &mut dyn StepRows, host: &mut HostRows<'_>) -> Result<Taken, Failed> {
    let mut out = Taken::default();
    // TODO(rusty-bends-overhaul): no row behind the number of drafts the request names gives a token.
    let drafts = lane.params.draft_tokens.keep(step.drafts);
    for row in 0..=drafts.len() {
        let forced = lane.params.force_tokens.as_ref().and_then(|f| f.get(lane.generated.len())).copied();
        let mut picks = Picks::default();
        picks.add(i, lane, step.at + row, host)?;
        out.own = !picks.greedy.is_empty();
        let mut picked = vec![0; i + 1];
        if out.own {
            picked[i] = rows.pick(row)?;
            if unfounded(picked[i], step.vocab, || rows.logits(row))? {
                out.stopped = Some(Stopped::Refused(NOT_FINITE));
                break;
            }
        }
        if let Some(list) = if picks.lists(true) { rows.list(row)? } else { None } {
            out.stopped = picks.listed_from_mode::<CAPTURE_LP>(i, &list, step.vocab, true, host, &mut picked)?.stopped.pop().map(|(_, why)| why);
            if out.stopped.is_some() {
                break;
            }
            lane.rows[0] += u64::from(!picks.needs_rows());
        }
        if picks.needs_rows() {
            lane.rows[1] += 1;
            out.stopped = picks.resolve_from_mode::<CAPTURE_LP>(i, &rows.logits(row)?, step.vocab, step.vocab, host, &mut picked)?.pop().map(|(_, why)| why);
            if out.stopped.is_some() {
                break;
            }
        }
        let tok = forced.unwrap_or(picked[i]);
        if tok < 0 || tok as usize >= step.vocab {
            return Err(format!("token {tok} is outside the vocabulary").into());
        }
        lane.first_tok_at.get_or_insert_with(Instant::now);
        lane.generated.push(tok);
        out.tokens.push(tok);
        out.eos = lane.params.stop_on_eos && (step.eos.contains(&tok) || lane.params.extra_eos_ids.contains(&tok));
        out.full = lane.generated.len() as u64 >= lane.params.max_new || lane.prompt.len() + lane.generated.len() >= step.limit;
        if out.eos || out.full || drafts.get(row) != Some(&tok) {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::shared::spec::DraftTokens;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};
    use std::os::unix::net::UnixStream;

    /// A draw of a drafted row is the same from its list as from the row, and the row stays on the card
    /// where the list decides.
    #[test]
    fn a_draw_behind_a_drafted_row_takes_its_token_from_the_list() {
        let of = crate::fp8::f32_to_bf16_rne;
        let row: Vec<u16> = (0..3072u32).map(|t| of((crate::sampler::fmix32(t ^ 77) % 4096) as f32 / 16.0 - 128.0)).collect();
        let (list, raw) = (direct_row_list::list_of(&row), row.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        let mut spared = 0;
        for at in 0..20 {
            let mut lane = Lane::new(vec![1i32; 5], GenParams { max_new: 9, temperature: 0.7, seed: 3, ..Default::default() }, ());
            let mut take = |list: Option<Vec<u8>>| {
                let mut read = false;
                let token = pick_alone(2, &mut lane, at, -1, [3072, 3000], &mut HostRows::default(), || Ok(list), || {
                    read = true;
                    Ok(raw.clone())
                });
                (token.unwrap().unwrap(), read)
            };
            let ((whole, true), (listed, read)) = (take(None), take(Some(list.clone()))) else { panic!("a draw without its row") };
            assert_eq!(whole, listed, "draw at {at}");
            assert_eq!(lane.rows, [u64::from(!read), 1 + u64::from(read)], "each token is counted by how it came");
            spared += usize::from(!read);
        }
        assert!(spared > 10, "the list decided {spared} of 20 draws");
    }

    /// The calls that read the prompt are no steps of the reply, however many there are.
    #[test]
    fn only_the_steps_of_the_reply_are_counted() {
        for (tiles, reply) in [(1, 1), (1, 2), (257, 256), (0, 0)] {
            let mut lane = Lane::new(vec![1i32; 9], GenParams::default(), ());
            (0..tiles).for_each(|_| lane.stepped());
            for token in 0..reply {
                if token > 0 {
                    lane.stepped();
                }
                lane.first_tok_at.get_or_insert_with(Instant::now);
                lane.generated.push(token);
            }
            let r = lane.finish("k0", false, false);
            let steps = (reply as u64).saturating_sub(1);
            assert_eq!(r.launches, steps, "{tiles} prompt calls, {reply} tokens");
            assert_eq!(r.tokens_per_launch, if steps > 0 { 1.0 } else { 0.0 });
            assert_eq!(r.ms_per_step, if steps > 0 { r.decode_ms / steps as f64 } else { 0.0 });
        }
    }

    /// A drafted reply is the plain one, whatever the drafts, the token limit and the end token.
    #[test]
    fn a_step_hands_out_the_tokens_of_plain_steps() {
        struct Card(Vec<i32>);
        impl StepRows for Card {
            fn pick(&mut self, row: usize) -> Result<i32, String> {
                Ok(self.0[row])
            }
            fn logits(&mut self, _: usize) -> Result<Vec<u8>, String> {
                Err("a greedy request reads no logits".into())
            }
        }
        // (a draw over more tokens than a list covers asks for none)
        for (top_k, asks) in [(0, true), (128, true), (129, false), (256, false)] {
            let p = GenParams { temperature: 0.8, top_k, ..Default::default() };
            let mut picks = Picks::default();
            picks.add(0, &Lane::<i32>::new(vec![1; 4], p, ()), 3, &HostRows::default()).unwrap();
            assert!(picks.lists(true) == asks && picks.needs_rows(), "top-k {top_k}");
        }
        // The model's reply: the token behind the first n is n + 10; 17 ends it.
        let lane = |max_new| {
            let mut l = Lane::new(vec![1i32; 5], GenParams { max_new, temperature: 0.0, stop_on_eos: true, ..Default::default() }, ());
            l.generated = vec![10, 11];
            l
        };
        for (drafts, max_new, limit, want) in [
            (&[][..], 100, 100, &[12][..]),
            (&[12, 13, 99, 15], 100, 100, &[12, 13, 14]),
            (&[12, 13, 14], 100, 100, &[12, 13, 14, 15]),
            (&[9, 13, 14], 100, 100, &[12]),
            (&[12, 13, 14], 4, 100, &[12, 13]),
            (&[12, 13, 14], 100, 8, &[12]),
            (&[12, 13, 14, 15, 16, 17, 18], 100, 100, &[12, 13, 14, 15, 16, 17]),
        ] {
            let mut l = lane(max_new);
            let step = Block { at: 6, drafts, vocab: 50, limit, eos: &[17] };
            let t = take_rows(0, &mut l, step, &mut Card((12..=12 + drafts.len() as i32).collect()), &mut HostRows::default()).unwrap();
            assert_eq!((&t.tokens[..], &l.generated[2..]), (want, want), "{drafts:?}");
            assert_eq!((t.eos, t.own, t.stopped), (want.last() == Some(&17), true, None));
            assert_eq!(t.full, max_new == 4 || limit == 8);
        }
        // No more drafts count than the request names, and the row behind the last one is the model's own token.
        for (n, want) in [(1, &[12, 13][..]), (2, &[12, 13, 14]), (3, &[12, 13, 14, 15]), (9, &[12, 13, 14, 15])] {
            for wish in [DraftTokens::Fixed(n), DraftTokens::UpTo(n)] {
                let mut l = lane(100);
                l.params.draft_tokens = wish;
                let step = Block { at: 6, drafts: &[12, 13, 14], vocab: 50, limit: 100, eos: &[17] };
                let t = take_rows(0, &mut l, step, &mut Card((12..=15).collect()), &mut HostRows::default()).unwrap();
                assert_eq!((&t.tokens[..], &l.generated[2..], t.full, t.eos), (want, want, false, false), "{wish}");
            }
        }
        // The same rule for Gemma and Inkling single owners at a block boundary
        // and at an accepted draft inside a block. The budget still ends the step.
        for (drafts, end, n) in [(&[][..], 12, 1), (&[12, 13, 14][..], 13, 4)] {
            let mut l = lane(2 + n);
            l.params.stop_on_eos = false;
            let step = Block { at: 6, drafts, vocab: 50, limit: 100, eos: &[end] };
            let t = take_rows(0, &mut l, step, &mut Card(vec![12, 13, 14, 15]), &mut HostRows::default()).unwrap();
            assert!(t.full && !t.eos);
            assert_eq!(t.tokens, [12, 13, 14, 15][..n as usize]);
        }
        let mut l = lane(9);
        l.params.force_tokens = Some(vec![0, 0, 30]);
        let step = Block { at: 6, drafts: &[], vocab: 50, limit: 100, eos: &[] };
        let t = take_rows(0, &mut l, step, &mut Card(vec![12]), &mut HostRows::default()).unwrap();
        assert_eq!((t.tokens, t.own), (vec![30], false));
    }

    /// Scores that are not finite end the request at their row: the tokens of the rows before it stand.
    #[test]
    fn a_drafted_step_stops_at_the_row_that_is_not_finite() {
        /// Row `i` allows token `i + 1` alone; the one at `.0` is not finite.
        struct Card(usize);
        impl StepRows for Card {
            fn pick(&mut self, _: usize) -> Result<i32, String> {
                Err("a sampled request takes no pick of the card".into())
            }
            fn logits(&mut self, row: usize) -> Result<Vec<u8>, String> {
                let of = |t: usize| if row == self.0 { 0x7FC0u16 } else if t == row + 1 { 0x4480 } else { 0xC480 };
                Ok((0..6).flat_map(|t| of(t).to_le_bytes()).collect())
            }
        }
        for bad in 0..4 {
            let mut l = Lane::new(vec![1i32; 5], GenParams { max_new: 9, temperature: 0.5, ..Default::default() }, ());
            let step = Block { at: 4, drafts: &[1, 2], vocab: 6, limit: 100, eos: &[] };
            let t = take_rows(0, &mut l, step, &mut Card(bad), &mut HostRows::default()).unwrap();
            assert_eq!(t.tokens, [1, 2, 3][..bad.min(3)]);
            let sound = Taken { stopped: t.stopped, ..Taken::default() }.sound(false);
            assert_eq!((sound.is_ok(), sound.err().map(|e| e.closed_as_usual().is_ok())), (bad >= 3, (bad < 3).then_some(true)));
            let t = Taken { stopped: (bad < 3).then_some(Stopped::Refused(NOT_FINITE)), ..t };
            assert_eq!((t.stopped, l.generated), ((bad < 3).then_some(Stopped::Refused(NOT_FINITE)), t.tokens));
        }
    }

    /// The card names token 0 for a row without a finite score: it is no pick then, and it is one where the
    /// row is finite. No other pick of the card reads a row.
    #[test]
    fn the_token_the_card_names_without_a_finite_score_is_never_handed_out() {
        /// The picks of the rows, and whether each is finite (`None`: nothing reads it).
        struct Card(Vec<(i32, Option<bool>)>);
        fn scores(finite: Option<bool>) -> Result<Vec<u8>, String> {
            let first = if finite.ok_or("a row nobody doubts")? { 0x4480u16 } else { 0x7FC0 };
            Ok([first, 0, 0, 0].into_iter().flat_map(u16::to_le_bytes).collect())
        }
        impl StepRows for Card {
            fn pick(&mut self, row: usize) -> Result<i32, String> {
                Ok(self.0[row].0)
            }
            fn logits(&mut self, row: usize) -> Result<Vec<u8>, String> {
                scores(self.0[row].1)
            }
        }
        let lane = || Lane::new(vec![1i32; 5], GenParams { max_new: 9, temperature: 0.0, ..Default::default() }, ());
        let refused = Stopped::Refused(NOT_FINITE);
        for (rows, want) in [
            ([(2, None), (0, Some(true)), (3, None)], &[2, 0, 3][..]),
            ([(2, None), (0, Some(false)), (3, None)], &[2]),
            ([(0, Some(false)), (0, Some(true)), (3, None)], &[]),
        ] {
            let mut l = lane();
            let step = Block { at: 4, drafts: &[2, 0], vocab: 4, limit: 100, eos: &[] };
            let t = take_rows(0, &mut l, step, &mut Card(rows.to_vec()), &mut HostRows::default()).unwrap();
            assert_eq!((&t.tokens[..], &l.generated[..], t.stopped), (want, want, (want.len() < 3).then_some(Stopped::Refused(NOT_FINITE))));
        }
        for (pick, finite, want) in [(2, None, Ok(2)), (0, Some(true), Ok(0)), (0, Some(false), Err(refused))] {
            let got = pick_alone(0, &mut lane(), 4, pick, [4, 4], &mut HostRows::default(), || Ok(None), || scores(finite)).unwrap();
            assert_eq!(got, want);
        }
        // (a token the request forces is no pick of the card)
        let mut forced = lane();
        forced.params.force_tokens = Some(vec![3]);
        assert_eq!(pick_alone(0, &mut forced, 4, 0, [4, 4], &mut HostRows::default(), || Ok(None), || scores(None)).unwrap(), Ok(3));
    }

    #[test]
    fn a_forced_row_scores_the_forced_token_and_records_the_fork() {
        let tap = crate::logprobs::LogprobTap::new(0);
        let p = GenParams { force_tokens: Some(vec![2, 1]), logprobs: Some(tap.clone()), ..Default::default() };
        let mut c = Control::new(&p, 5).unwrap();
        let row = [0x3f80u16, 0, 0x4040]; // 1, 0, 3
        let picks: Vec<_> = (5..8).map(|pos| c.pick_row(&p, &mut row.clone(), pos, pos).unwrap()).collect();
        assert_eq!(picks, [2, 1, 2], "two forced tokens, then the row's own");
        assert_eq!((0..3).map(|_| tap.pop().unwrap().token).collect::<Vec<_>>(), picks);
        let f = &c.forks[..];
        assert_eq!((f.len(), f[0].pos, f[0].engine_token, f[0].forced_token), (1, 1, 2, 1));
        assert_eq!((f[0].engine_logit, f[0].forced_logit), (3., 0.));
        let bad = GenParams { force_tokens: Some(vec![3]), ..p };
        assert!(Control::new(&bad, 5).unwrap().pick_row(&bad, &mut row.clone(), 5, 5).is_err());
    }

    /// A row that is not finite stops its lane, sampled or picked by the parent (which never sees it), and
    /// no other lane of the transfer.
    #[test]
    fn a_row_that_is_not_finite_stops_its_lane_alone() {
        let lane = || Lane::<i32>::new(vec![1], GenParams { temperature: 0.5, ..Default::default() }, ());
        let row = |bad: bool| [if bad { 0xFF80u16 } else { 0 }, 0x4480, 0, 0x7FC0];
        for bad in [[false; 3], [true, false, false], [false, true, false], [true, false, true]] {
            // (lanes 4 to 6 of a transfer that starts at lane 4; the padding is no score)
            let raw: Vec<u8> = bad.iter().flat_map(|&b| row(b)).flat_map(u16::to_le_bytes).collect();
            let (mut picks, mut picked) = (Picks::default(), [-1; 7]);
            for i in 4..7 {
                picks.add(i, &lane(), 9, &HostRows::default()).unwrap();
            }
            let stopped = picks.resolve_from(4, &raw, 4, 3, &mut HostRows::default(), &mut picked).unwrap();
            let want: Vec<_> = (0..3).filter(|&i| bad[i]).map(|i| (4 + i, Stopped::Refused(NOT_FINITE))).collect();
            assert_eq!(stopped, want);
            assert!((0..3).all(|i| picked[4 + i] == if bad[i] { -1 } else { 1 }), "{picked:?}");
        }
        // (a row for the parent is not sent: there is no link here to send it on)
        let host = || HostRows { mask: 1, ..HostRows::default() };
        let mut picks = Picks::default();
        picks.add(0, &lane(), 9, &host()).unwrap();
        let raw: Vec<u8> = row(true).iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(picks.resolve(&raw, 4, 3, &mut host(), &mut [0]).unwrap(), [(0, Stopped::Refused(NOT_FINITE))]);
        let mut picks = Picks::default();
        picks.add(0, &lane(), 9, &host()).unwrap();
        assert!(picks.resolve(&row(false).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), 4, 3, &mut host(), &mut [0]).is_err());
    }

    #[test]
    fn only_the_selected_lane_is_masked_and_scored() {
        let p = GenParams {
            temperature: 0.0,
            penalties: Penalties {
                bias: TokenMask::new(vec![(0, Bias::Ban)]),
                ..Penalties::for_vocab(3)
            },
            logprobs: Some(crate::logprobs::LogprobTap::new(1)),
            ..Default::default()
        };
        let (a, b) = UnixStream::pair().unwrap();
        let mut parent = Link::new(a).unwrap();
        let child = std::thread::spawn(move || {
            let mut link = Link::new(b).unwrap();
            let mut host = HostRows {
                mask: 2,
                lists: 0,
                link: Some(&mut link),
                logprobs: None,
            };
            let bytes: Vec<_> = [0u16, 0, 0x4040, 0x7fc0, 0x4040, 0x4000, 0x3f80, 0x7fc0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect();
            assert!(host.pick_strided(0, &bytes, 3, 4).is_err());
            assert!(host.pick_strided(1, &bytes[..13], 3, 4).is_err());
            assert_eq!(host.pick_strided(1, &bytes, 3, 4).unwrap(), Some(1));
        });
        assert_eq!(parent.code().unwrap(), ROW);
        assert_eq!(parent.recv_u64().unwrap(), 1);
        assert!(Control::new(&p, 2).unwrap().answer(&mut parent, ROW, &p, 3, 2, true).unwrap());
        child.join().unwrap();
        assert!(p.logprobs.unwrap().pop().is_some());
    }

    /// The parent picks from the list where it decides, asks for the row where it does not, and both ways give
    /// the tokens of whole rows, with the counts and the bias of the request.
    #[test]
    fn a_lane_of_the_parent_takes_its_tokens_from_lists_and_the_other_rows_whole() {
        const V: usize = 3072;
        let of = crate::fp8::f32_to_bf16_rne;
        let row = move |step: u32| -> Vec<u16> {
            // the best scores repeat from step to step, so the penalties matter
            (0..V as u32).map(|t| of((crate::sampler::fmix32(t ^ (step / 4)) % 4096) as f32 / 64.0 - 32.0 + if t == 9 { 40.0 } else { 0.0 })).collect()
        };
        for (temperature, bias) in [(0.0, Bias::Add(-3.0)), (0.7, Bias::Add(-3.0)), (0.0, Bias::Add(50.0)), (0.0, Bias::Ban)] {
            let p = GenParams {
                temperature,
                seed: 5,
                penalties: Penalties { frequency: 1.5, bias: TokenMask::new(vec![(77, bias)]), ..Penalties::for_vocab(V as u64) },
                ..Default::default()
            };
            assert!(listed_pick::serves(&p, V as u64));
            let mut whole = Control::new(&p, 4).unwrap();
            let want: Vec<i32> = (0..24).map(|i| whole.pick_row(&p, &mut row(i), 4 + i, 3 + i).unwrap()).collect();
            let (a, b) = UnixStream::pair().unwrap();
            let (mut parent, q) = (Link::new(a).unwrap(), p.clone());
            let child = std::thread::spawn(move || {
                let mut link = Link::new(b).unwrap();
                let mut host = HostRows { mask: 2, lists: 2, link: Some(&mut link), logprobs: None };
                let lane = Lane::<i32>::new(vec![1; 4], q, ());
                let mut got = Vec::new();
                let mut sent = 0;
                for i in 0..24 {
                    let (mut picks, mut picked) = (Picks::default(), [0; 2]);
                    picks.add(1, &lane, 3 + i as usize, &host).unwrap();
                    assert!(picks.lists(false));
                    let lists = [direct_row_list::list_of(&row(99)), direct_row_list::list_of(&row(i))].concat();
                    let from = picks.listed(&lists, V, false, &mut host, &mut picked).unwrap();
                    assert!(from.stopped.is_empty() && from.decided.is_empty() == picks.needs_rows() && !picks.lists(false));
                    if picks.needs_rows() {
                        sent += 1;
                        let raw: Vec<u8> = [row(99), row(i)].concat().iter().flat_map(|w| w.to_le_bytes()).collect();
                        assert!(picks.resolve(&raw, V, V, &mut host, &mut picked).unwrap().is_empty());
                    }
                    got.push(picked[1]);
                }
                (got, sent)
            });
            let (mut control, mut n) = (Control::new(&p, 4).unwrap(), 0);
            while n < 24 {
                let tag = parent.code().unwrap();
                assert_eq!(parent.recv_u64().unwrap(), 1);
                n += u64::from(control.answer(&mut parent, tag, &p, V as u64, 4 + n, false).unwrap());
            }
            let (got, sent) = child.join().unwrap();
            assert_eq!(got, want);
            assert!(sent < 12 || bias == Bias::Add(50.0), "{sent} of 24 rows were sent");
        }
    }

    /// Capture-off host-pick frames stay byte-identical (tag ROW and 4-byte token reply only),
    /// while capture-on uses ROW_LOGPROB for unmasked rows and writes NaN for masked rows.
    #[test]
    fn capture_off_host_pick_wire_frames_stay_byte_identical_and_masked_capture_writes_nan() {
        let row: [u16; 3] = [0x4040, 0x4000, 0x3f80]; // 3.0, 2.0, 1.0
        let raw: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tap = crate::logprobs::LogprobTap::new(0);
        let p_unmasked = GenParams {
            temperature: 0.0,
            logprobs: Some(tap.clone()),
            ..Default::default()
        };

        // 1. Capture off: exact raw wire bytes are [ROW, lane=0u64, vocab=3u64, row(6B)] -> [0i32] only.
        {
            let (a, b) = UnixStream::pair().unwrap();
            let (mut parent, mut child_link) = (Link::new(a).unwrap(), Link::new(b).unwrap());
            let p_parent = p_unmasked.clone();
            let srv = std::thread::spawn(move || {
                let mut raw_req = [0u8; 1 + 8 + 8 + 6];
                parent.read.read_exact(&mut raw_req).unwrap();
                let mut want_req = Vec::with_capacity(raw_req.len());
                want_req.push(ROW);
                want_req.extend_from_slice(&0u64.to_le_bytes());
                want_req.extend_from_slice(&3u64.to_le_bytes());
                want_req.extend_from_slice(&[0x40, 0x40, 0x00, 0x40, 0x80, 0x3f]);
                assert_eq!(&raw_req[..], &want_req[..], "capture-off wire request changed");
                let mut ctrl = Control::new(&p_parent, 2).unwrap();
                let tok = ctrl.pick_row(&p_parent, &mut row.clone(), 2, 1).unwrap();
                parent.send_i32(tok).unwrap();
                // Sentinel byte proves pick_row read ONLY the 4-byte token and no extra f32.
                parent.tag(0xA5).unwrap();
                parent.flush().unwrap();
            });
            let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut child_link), logprobs: None };
            assert_eq!(host.pick_row(0, 0, &raw, 3, 3).unwrap(), Some(0));
            assert_eq!(child_link.code().unwrap(), 0xA5, "capture-off read unexpected extra reply bytes");
            srv.join().unwrap();
            let _ = tap.pop().unwrap();
        }

        // 2. Capture on, masked (logit bias ban on token 0) + LIST shortlist hit -> NaN, never mixed.
        {
            const V: usize = 3072;
            let of = crate::fp8::f32_to_bf16_rne;
            let big: Vec<u16> = (0..V as u32)
                .map(|t| of(if t == 0 { 20.0 } else if t == 1 { 15.0 } else { -10.0 }))
                .collect();
            let list = direct_row_list::list_of(&big);
            let p_masked_list = GenParams {
                temperature: 0.0,
                penalties: Penalties {
                    bias: TokenMask::new(vec![(0, Bias::Ban)]),
                    ..Penalties::for_vocab(V as u64)
                },
                ..Default::default()
            };
            assert!(listed_pick::serves(&p_masked_list, V as u64));
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(a).unwrap();
            let p_parent = p_masked_list.clone();
            let srv = std::thread::spawn(move || {
                let tag = parent.code().unwrap();
                assert_eq!(tag, LIST);
                assert_eq!(parent.recv_u64().unwrap(), 0);
                let mut ctrl = Control::new(&p_parent, 2).unwrap();
                assert!(ctrl.answer_with_logprob(&mut parent, tag, &p_parent, V as u64, 2, false).unwrap());
            });
            let mut child_link = Link::new(b).unwrap();
            let mut lps = Vec::new();
            let mut host = HostRows { mask: 1, lists: 1, link: Some(&mut child_link), logprobs: Some(&mut lps) };
            assert_eq!(host.pick_list_mode::<true>(0, &list, V).unwrap(), Some(Ok(1)));
            srv.join().unwrap();
            assert_eq!(lps.len(), 1);
            assert!(lps[0].is_nan(), "masked LIST pick must record NaN");
        }

        // 3. Capture on, masked + logprobs: true (ROW_LOGPROB) -> API tap gets post-mask value,
        //    capture receives NaN.
        {
            let tap_m = crate::logprobs::LogprobTap::new(0);
            let p_masked = GenParams {
                temperature: 0.0,
                penalties: Penalties {
                    bias: TokenMask::new(vec![(0, Bias::Ban)]),
                    ..Penalties::for_vocab(3)
                },
                logprobs: Some(tap_m.clone()),
                ..Default::default()
            };
            let (a, b) = UnixStream::pair().unwrap();
            let mut parent = Link::new(a).unwrap();
            let p_parent = p_masked.clone();
            let srv = std::thread::spawn(move || {
                let tag = parent.code().unwrap();
                assert_eq!(tag, ROW_LOGPROB);
                assert_eq!(parent.recv_u64().unwrap(), 0);
                let mut ctrl = Control::new(&p_parent, 2).unwrap();
                assert!(ctrl.answer_with_logprob(&mut parent, tag, &p_parent, 3, 2, false).unwrap());
            });
            let mut child_link = Link::new(b).unwrap();
            let mut lps = Vec::new();
            let mut host = HostRows { mask: 1, lists: 0, link: Some(&mut child_link), logprobs: Some(&mut lps) };
            assert_eq!(host.pick_row_with_logprob(0, 0, &raw, 3, 3).unwrap(), Some(1));
            srv.join().unwrap();
            assert!(tap_m.pop().unwrap().logprob.is_finite());
            assert_eq!(lps.len(), 1);
            assert!(lps[0].is_nan());
        }
    }
}

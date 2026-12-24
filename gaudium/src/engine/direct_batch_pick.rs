//! The server owns grammar state, token counts and the logprob sink. Only
//! requests using those features send a row across the worker socket.
use super::{
    direct_wire::{bad, Link},
    host_pick::Picker,
    qwen3::ForkRecord,
    teacher_force::Forcing,
    GenParams,
};
use std::io::{self, Read, Write};

pub(super) const ROW: u8 = 15;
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
        if row.iter().any(|x| x & 0x7f80 == 0x7f80) {
            return Err("nonfinite logit row".to_owned());
        }
        let picked = self.picker.pick_at(p, row, pos, noise)?;
        let at = (pos as usize).checked_sub(self.prompt).ok_or("a pick inside the prompt")?;
        let token = Forcing::forced_at(p, at).unwrap_or(picked);
        if token != picked {
            self.forks.push(ForkRecord::of(at, picked, token, row)?);
        }
        if let Some(tap) = &p.logprobs {
            let dev = super::qwen3::samp_rt::dev_params(p, row.len() as u64);
            tap.push(crate::logprobs::row_logprobs_u16(row, &dev, token, tap.top));
        }
        Ok(token)
    }

    // TODO(rusty-bends-overhaul): accept one complete row per output token;
    // the history index and random draw index differ by the model's offset.
    pub fn answer(
        &mut self,
        link: &mut Link,
        p: &GenParams,
        vocab: u64,
        position: u64,
        predicted: bool,
    ) -> io::Result<()> {
        let n = link.recv_u64()?;
        if n == 0 || n != vocab || self.error.is_some() {
            return Err(bad("invalid batch host readout"));
        }
        let mut bytes = vec![
            0;
            usize::try_from(n)
                .ok()
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| bad("row overflow"))?
        ];
        link.read.read_exact(&mut bytes)?;
        let mut row: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let pos = u32::try_from(position).map_err(|_| bad("batch position overflow"))?;
        let noise = if predicted {
            pos
        } else {
            pos.checked_sub(1)
                .ok_or_else(|| bad("empty batch prompt"))?
        };
        match self.pick_row(p, &mut row, pos, noise) {
            Ok(token) => {
                link.send_i32(token)?;
            }
            Err(e) => {
                self.error = Some(e);
                link.send_i32(-1)?;
            }
        }
        link.flush()
    }
}

#[derive(Default)]
pub(crate) struct HostRows<'a> {
    pub(super) mask: u64,
    pub(super) link: Option<&'a mut Link>,
}

impl HostRows<'_> {
    pub fn needs(&self, lane: usize) -> bool {
        lane < 64 && self.mask & (1u64 << lane) != 0
    }

    // TODO(rusty-bends-overhaul): send only this active lane's vocabulary.
    // A rejected pick retires that lane before another input is submitted.
    pub fn pick_strided(
        &mut self,
        lane: usize,
        raw: &[u8],
        vocab: usize,
        stride: usize,
    ) -> io::Result<Option<i32>> {
        self.pick_row(lane, lane, raw, vocab, stride)
    }

    /// The row of a lane inside a transfer that need not start at lane zero.
    pub(super) fn pick_row(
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
        w.tag(ROW)?;
        w.send_u64(lane as u64)?;
        w.send_u64(vocab as u64)?;
        w.write.write_all(row)?;
        w.flush()?;
        match w.recv_i32()? {
            -1 => Ok(None),
            t if (t as usize) < vocab => Ok(Some(t)),
            _ => Err(bad("invalid host batch token")),
        }
    }
}

use super::{direct_sampling::Draw, GenReport};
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
    /// Rows of the prompt that were not read again, and tokens it shared with the prompt they are of.
    pub reused: [usize; 2],
    pub drafts: Drafts,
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
            reused: [0; 2],
            drafts: Drafts::default(),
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
        let mut r = GenReport::default();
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
        (r.reused_tokens, r.prefix_common) = (st.reused[0] as u64, st.reused[1] as u64);
        let Drafts { tried, kept } = &st.drafts;
        if !tried.is_empty() {
            (r.drafted, r.draft_accepted) = (tried.iter().sum(), kept.iter().sum());
            r.accept_per_pos = kept.iter().zip(tried).map(|(&k, &n)| k as f64 / n.max(1) as f64).collect();
        }
        r.generated_tokens = st.generated;
        r.method = method.to_owned();
        r
    }
}

#[derive(Default)]
pub(super) struct Picks {
    pub greedy: Vec<usize>,
    samples: Vec<Draw>,
    host: Vec<usize>,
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
    // Share one device download across ordinary draws and host-controlled lanes.
    // Only failed constraints retire a lane. Protocol errors abort the session.
    pub(super) fn resolve(
        self,
        raw: &[u8],
        stride: usize,
        vocab: usize,
        host: &mut HostRows<'_>,
        picked: &mut [i32],
    ) -> Result<Vec<usize>, String> {
        self.resolve_from(0, raw, stride, vocab, host, picked)
    }

    /// The lanes whose logits must leave the card.
    pub(super) fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        let samples = self.samples.iter().map(super::direct_sampling::Row::lane);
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
    ) -> Result<Vec<usize>, String> {
        if self.rows().any(|lane| lane < first) {
            return Err("Direct batch row before its transfer".into());
        }
        if !self.samples.is_empty() {
            let drawn = super::direct_sampling::sample_from(first, raw, stride, vocab, &self.samples)?;
            for (lane, tok) in drawn {
                picked[lane] = tok as i32;
            }
        }
        let mut rejected = Vec::new();
        for lane in self.host {
            match host
                .pick_row(lane, lane - first, raw, vocab, stride)
                .map_err(|e| e.to_string())?
            {
                Some(token) => picked[lane] = token,
                None => rejected.push(lane),
            }
        }
        Ok(rejected)
    }

    pub(super) fn needs_rows(&self) -> bool {
        !self.samples.is_empty() || !self.host.is_empty()
    }
}

/// The next token of lane `i` alone, from the row behind input row `position`: the one its request
/// forces, or the pick of the host, the sampler or the card (`predicted`). `row` reads the logits and
/// runs only where they are needed. `None`: the host refused the row, and the request ends.
// TODO(rusty-bends-overhaul): the pick is the one a step of a row a lane makes of the same row.
pub(super) fn pick_alone<T, A>(
    i: usize,
    lane: &Lane<T, A>,
    position: usize,
    predicted: i32,
    [stride, vocab]: [usize; 2],
    host: &mut HostRows<'_>,
    row: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<Option<i32>, String> {
    let mut picks = Picks::default();
    picks.add(i, lane, position, host)?;
    let mut picked = vec![0; i + 1];
    picked[i] = predicted;
    if picks.needs_rows() && !picks.resolve_from(i, &row()?, stride, vocab, host, &mut picked)?.is_empty() {
        return Ok(None);
    }
    let forced = lane.params.force_tokens.as_ref().and_then(|f| f.get(lane.generated.len()));
    Ok(Some(forced.copied().unwrap_or(picked[i])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};
    use std::os::unix::net::UnixStream;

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
                link: Some(&mut link),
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
        Control::new(&p, 2)
            .unwrap()
            .answer(&mut parent, &p, 3, 2, true)
            .unwrap();
        child.join().unwrap();
        assert!(p.logprobs.unwrap().pop().is_some());
    }
}

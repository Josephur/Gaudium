//! Bounded, adaptive host-side suffix lookup for 4K single-lane Direct DFlash2.
//!
//! Only target-verified, committed tokens enter the history (never padded prompt
//! tails and never rejected or in-flight speculative drafts). Every proposed
//! continuation is still verified row-by-row by the target (greedy or sampled).
//! On high-confidence suffix hits, the caller runs the drafter in `Mode::Context`
//! (`v.context`), updating all five drafter ring K/V caches identically while
//! skipping the ~1.0 ms block pass and `blk_scores` readout.

use super::{width, Result, KV_CHUNK, VOCAB};
use crate::engine::shared::spec::lookup::{SuffixIndex, SuffixMatch};

/// Maximum committed token history indexed for one 4K Direct DFlash2 request.
pub(super) const MAX_HISTORY: usize = KV_CHUNK as usize;
/// Exact n-gram anchor length for the hash chain (the shared index's).
pub(super) const GRAM: usize = crate::engine::shared::spec::lookup::GRAM;
/// Maximum backward suffix extension measured per candidate occurrence.
pub(super) const MAX_MATCH: usize = 32;
/// Hard bound on hash-chain hops per query (guarantees bounded O(1) CPU work).
pub(super) const MAX_CHAIN: usize = 128;

// Adaptive regime thresholds tuned for a 4K window against Direct BF16 DFlash2
// step costs (~7.8 / 9.3 / 12.4 ms with Mode::Context vs ~10.7 ms baseline at
// AL 3.006 greedy and AL 2.291 sampled).
const COLD_MIN_MATCH_GREEDY: usize = 6;
const COLD_MIN_MATCH_SAMPLED: usize = 7;
const WARM_MIN_MATCH: usize = 4;
const COOLDOWN_OVERRIDE_MATCH: usize = 16;
const MAX_COOLDOWN_LEVEL: u8 = 4;
const MAX_COLD_ESCALATION: usize = 6;
const WARM_IDLE_DECAY: u8 = 12;

const EMA_ALPHA: f64 = 0.35;
const GOOD_ACCEPT_RATE: f64 = 0.55;
const MISS_ACCEPT_RATE: f64 = 0.35;
const WARM_KEEP_EMA: f64 = 0.45;
const WARM_DROP_EMA: f64 = 0.40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Regime {
    Cold,
    Warm { idle_steps: u8 },
    Cooldown { remaining_steps: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LookupMeta {
    pub(super) match_len: usize,
    pub(super) match_end: usize,
    pub(super) width: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct LookupHit {
    pub(super) tokens: Vec<i32>,
    pub(super) meta: LookupMeta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StepOrigin {
    Plain,
    Drafter,
    Lookup(LookupMeta),
}

#[derive(Debug, Clone)]
pub(super) struct SuffixLookup {
    /// Committed tokens and their 4-gram chain (the index every family's lookup shares).
    index: SuffixIndex,
    /// Auxiliary code and its separator are outside the request's position space.
    offset: usize,
    closed: bool,
    sampled: bool,
    regime: Regime,
    cooldown_level: u8,
    ema_accept_rate: Option<f64>,
    miss_streak: u8,
    good_streak: u32,
    #[cfg(test)]
    stats: Stats,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) proposed_steps: u64,
    pub(super) context_only_skips: u64,
    pub(super) lookup_drafted: u64,
    pub(super) lookup_accepted: u64,
    pub(super) chain_hops_last: usize,
}

fn valid_token(id: i32) -> bool {
    (0..VOCAB as i32).contains(&id)
}

fn budget_width(need: u64) -> usize {
    if need <= 2 {
        2
    } else if need <= 4 {
        4
    } else {
        8
    }
}

impl SuffixLookup {
    pub(super) fn new(sampled: bool) -> Self {
        Self {
            index: SuffixIndex::new(&[]),
            offset: 0,
            closed: false,
            sampled,
            regime: Regime::Cold,
            cooldown_level: 0,
            ema_accept_rate: None,
            miss_streak: 0,
            good_streak: 0,
            #[cfg(test)]
            stats: Stats::default(),
        }
    }

    /// Indexes an auxiliary line-stripped lookup corpus before live committed history (separated
    /// by `-1` sentinels so matches never bridge across block boundaries).
    // TODO(rusty-bends-overhaul): auxiliary tokens precede live history and consume no lane positions.
    pub(super) fn push_corpus(&mut self, corpus: &[i32]) {
        if corpus.is_empty() || !self.index.tokens().is_empty() {
            return;
        }
        self.index.push_corpus(&corpus[..corpus.len().min(MAX_HISTORY)]);
        self.offset = self.index.tokens().len();
    }

    fn committed(&self) -> &[i32] {
        &self.index.tokens()[self.offset..]
    }

    /// Appends target-verified, committed tokens only.
    ///
    /// Never pass padded prompt suffixes or speculative draft tokens here.
    // TODO(rusty-bends-overhaul): only validated committed tokens in 0..VOCAB
    // enter history, and committed().len() never exceeds MAX_HISTORY.
    pub(super) fn push_committed(&mut self, tokens: &[i32]) -> Result<()> {
        for &tok in tokens {
            if !valid_token(tok) {
                return Err("invalid committed lookup token".into());
            }
            if self.closed || self.committed().len() >= MAX_HISTORY {
                // Terminal token at/past KV_CHUNK cannot start a speculative
                // step anyway; close cleanly without overflowing MAX_HISTORY.
                self.closed = true;
                continue;
            }
            self.index.push(tok);
        }
        Ok(())
    }

    /// Finds the longest suffix match ending strictly before the last token, breaking
    /// ties toward the most recent occurrence, within `MAX_CHAIN` hops (the shared index).
    fn find_match(&mut self) -> Option<SuffixMatch> {
        if self.closed || self.index.tokens().len() <= GRAM {
            #[cfg(test)]
            {
                self.stats.chain_hops_last = 0;
            }
            return None;
        }
        let (m, _hops) = self.index.longest(MAX_CHAIN, MAX_MATCH);
        #[cfg(test)]
        {
            self.stats.chain_hops_last = _hops;
        }
        m
    }

    fn continuation_token(&self, m: SuffixMatch, offset: usize) -> i32 {
        self.index.continuation(m, offset)
    }

    fn cold_min_match(&self) -> usize {
        let base = if self.sampled {
            COLD_MIN_MATCH_SAMPLED
        } else {
            COLD_MIN_MATCH_GREEDY
        };
        let extra = (usize::from(self.cooldown_level) * 2).min(MAX_COLD_ESCALATION);
        base + extra
    }

    /// Proposes a bounded, validated speculative block anchored at `anchor`
    /// when committed history has a sufficiently confident suffix match.
    ///
    /// Returns `Ok(None)` when `k == 0`, near the 4096 context ceiling, in
    /// cooldown without an override match, or when no strong suffix match exists.
    // TODO(rusty-bends-overhaul): every returned LookupHit satisfies
    // tokens[0] == anchor, tokens.len() in {2, 4, 8}, tokens.len() <= max_width,
    // (!adaptive => tokens.len() == max_width), next_pos + tokens.len() <= KV_CHUNK,
    // and every token in 0..VOCAB.
    pub(super) fn propose_block(
        &mut self,
        anchor: i32,
        next_pos: usize,
        k: usize,
        adaptive: bool,
        remaining: u64,
        mut is_eos: impl FnMut(i32) -> bool,
    ) -> Result<Option<LookupHit>> {
        if !valid_token(anchor) {
            return Err("invalid lookup anchor token".into());
        }
        let max_width = width(k, next_pos);
        if k == 0 || max_width <= 1 || remaining == 0 || self.closed {
            return Ok(None);
        }
        if !matches!(max_width, 2 | 4 | 8) || next_pos + max_width > MAX_HISTORY {
            return Err("invalid lookup schedule width".into());
        }
        let history = self.committed();
        if history.len() != next_pos + 1 || history.last() != Some(&anchor) {
            return Err("lookup history cursor drift".into());
        }
        let Some(matched) = self.find_match() else {
            return Ok(None);
        };

        let cold_min = self.cold_min_match();
        let cold_wide_min = (cold_min + 2).min(MAX_MATCH);
        let raw_want = match self.regime {
            Regime::Warm { .. } => {
                if matched.len < WARM_MIN_MATCH {
                    return Ok(None);
                }
                if adaptive {
                    if self.miss_streak > 0 && matched.len < COLD_MIN_MATCH_GREEDY {
                        4
                    } else {
                        8
                    }
                } else {
                    max_width
                }
            }
            Regime::Cold => {
                if adaptive {
                    if matched.len < cold_min {
                        return Ok(None);
                    }
                    if matched.len >= cold_wide_min {
                        8
                    } else {
                        4
                    }
                } else {
                    let need = if max_width == 8 {
                        cold_wide_min
                    } else {
                        cold_min
                    };
                    if matched.len < need {
                        return Ok(None);
                    }
                    max_width
                }
            }
            Regime::Cooldown { .. } => {
                if self.cooldown_level > 2 || matched.len < COOLDOWN_OVERRIDE_MATCH {
                    return Ok(None);
                }
                if adaptive {
                    8
                } else {
                    max_width
                }
            }
        };

        let probe_width = raw_want.min(max_width);
        let probe_drafts = probe_width - 1;
        let mut drafts = Vec::with_capacity(probe_drafts);
        let mut eos_cap = None;
        for j in 0..probe_drafts {
            let tok = self.continuation_token(matched, j);
            if !valid_token(tok) {
                // A continuation can reach the end of an auxiliary code fragment.
                return Ok(None);
            }
            // If row j predicts EOS (`tok`), r.verify stops at n = j + 1.
            if eos_cap.is_none() && is_eos(tok) {
                eos_cap = Some((j + 1) as u64);
            }
            drafts.push(tok);
        }

        let chosen_width = if adaptive {
            let need = remaining.min(eos_cap.unwrap_or(u64::MAX));
            raw_want.min(budget_width(need)).min(max_width)
        } else {
            max_width
        };
        if !matches!(chosen_width, 2 | 4 | 8)
            || chosen_width > max_width
            || (!adaptive && chosen_width != max_width)
            || next_pos + chosen_width > MAX_HISTORY
        {
            return Err("invalid lookup width selection".into());
        }

        let mut tokens = Vec::with_capacity(chosen_width);
        tokens.push(anchor);
        tokens.extend_from_slice(&drafts[..chosen_width - 1]);

        #[cfg(test)]
        {
            self.stats.proposed_steps += 1;
            self.stats.context_only_skips += 1;
        }

        Ok(Some(LookupHit {
            tokens,
            meta: LookupMeta {
                match_len: matched.len,
                match_end: matched.end.saturating_sub(self.offset),
                width: chosen_width,
            },
        }))
    }

    fn enter_cooldown(&mut self) {
        let steps = 4u8 << self.cooldown_level.min(MAX_COOLDOWN_LEVEL);
        self.cooldown_level = self
            .cooldown_level
            .saturating_add(1)
            .min(MAX_COOLDOWN_LEVEL);
        self.regime = Regime::Cooldown {
            remaining_steps: steps,
        };
    }

    /// Updates adaptive lookup regime from exact target verification outcomes.
    ///
    /// `t` is the verified block width (`1..=8`), `n` is the exact committed
    /// token count (`1..=t`), and `early_stop` is true when verification halted
    /// due to EOS, token budget exhaustion, or cancellation.
    // TODO(rusty-bends-overhaul): adaptive feedback consumes only verified
    // target acceptance (1 <= n <= t) and never alters accepted output tokens.
    pub(super) fn observe_step(
        &mut self,
        origin: StepOrigin,
        t: usize,
        n: usize,
        early_stop: bool,
    ) -> Result<()> {
        if t == 0 || n == 0 || n > t {
            return Err("invalid lookup verification accounting".into());
        }
        match origin {
            StepOrigin::Plain => Ok(()),
            StepOrigin::Drafter => {
                match self.regime {
                    Regime::Cooldown { remaining_steps } => {
                        if remaining_steps <= 1 {
                            self.regime = Regime::Cold;
                        } else {
                            self.regime = Regime::Cooldown {
                                remaining_steps: remaining_steps - 1,
                            };
                        }
                    }
                    Regime::Warm { idle_steps } => {
                        let next_idle = idle_steps.saturating_add(1);
                        if next_idle >= WARM_IDLE_DECAY {
                            self.regime = Regime::Cold;
                            self.miss_streak = 0;
                        } else {
                            self.regime = Regime::Warm {
                                idle_steps: next_idle,
                            };
                        }
                    }
                    Regime::Cold => {}
                }
                Ok(())
            }
            StepOrigin::Lookup(meta) => {
                if t != meta.width || t <= 1 {
                    return Err("lookup step width mismatch".into());
                }
                let drafted = t - 1;
                let accepted = n - 1;
                #[cfg(test)]
                {
                    self.stats.lookup_drafted += drafted as u64;
                    self.stats.lookup_accepted += accepted as u64;
                }
                if early_stop && n < t {
                    return Ok(());
                }
                let rate = accepted as f64 / drafted as f64;
                let ema = self
                    .ema_accept_rate
                    .map_or(rate, |prev| prev + EMA_ALPHA * (rate - prev));
                self.ema_accept_rate = Some(ema);

                if rate >= GOOD_ACCEPT_RATE {
                    self.miss_streak = 0;
                    self.good_streak = self.good_streak.saturating_add(1);
                    self.cooldown_level = 0;
                    self.regime = Regime::Warm { idle_steps: 0 };
                } else if rate < MISS_ACCEPT_RATE {
                    self.good_streak = 0;
                    self.miss_streak = self.miss_streak.saturating_add(1);
                    match self.regime {
                        Regime::Warm { .. } if self.miss_streak == 1 && ema >= WARM_KEEP_EMA => {
                            // Tolerate a single edit break inside a proven copy.
                            self.regime = Regime::Warm { idle_steps: 0 };
                        }
                        Regime::Warm { .. } | Regime::Cold | Regime::Cooldown { .. } => {
                            self.enter_cooldown();
                        }
                    }
                } else {
                    // Neutral acceptance (e.g. 3/7 at T=8, ~323 tok/s > baseline):
                    // keep current regime unless Warm EMA has drifted low.
                    self.miss_streak = 0;
                    if matches!(self.regime, Regime::Warm { .. }) {
                        if ema < WARM_DROP_EMA {
                            self.regime = Regime::Cold;
                        } else {
                            self.regime = Regime::Warm { idle_steps: 0 };
                        }
                    }
                }
                Ok(())
            }
        }
    }

    #[cfg(test)]
    pub(super) fn history(&self) -> &[i32] {
        self.index.tokens()
    }

    #[cfg(test)]
    pub(super) fn regime(&self) -> Regime {
        self.regime
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> Stats {
        self.stats
    }

    #[cfg(test)]
    pub(super) fn is_closed(&self) -> bool {
        self.closed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auxiliary_code_does_not_advance_the_request_cursor() -> Result<()> {
        let corpus: Vec<_> = (1..=20).collect();
        let mut lookup = SuffixLookup::new(false);
        lookup.push_corpus(&corpus);
        lookup.push_committed(&corpus[..8])?;
        let hit = lookup.propose_block(8, 7, 7, true, 8, |_| false)?.unwrap();
        assert_eq!(hit.tokens, &corpus[7..15]);
        // A candidate that would include the separator falls back to DFlash2.
        let mut short = SuffixLookup::new(false);
        short.push_corpus(&corpus[..11]);
        short.push_committed(&corpus[..8])?;
        assert!(short.propose_block(8, 7, 7, true, 8, |_| false)?.is_none());
        Ok(())
    }

    /// The Qwen4 search as it was before it shared `SuffixIndex` (a `u16` hash chain over the
    /// committed tokens), kept as the oracle the shared index must agree with.
    struct OldChain {
        history: Vec<i32>,
        prev: Vec<u16>,
        head: std::collections::HashMap<[i32; GRAM], u16>,
    }

    impl OldChain {
        fn push(&mut self, tok: i32) {
            let idx = self.history.len();
            self.history.push(tok);
            let link = if idx + 1 >= GRAM {
                let gram: [i32; GRAM] = self.history[idx + 1 - GRAM..=idx].try_into().unwrap();
                self.head.insert(gram, idx as u16).unwrap_or(u16::MAX)
            } else {
                u16::MAX
            };
            self.prev.push(link);
        }

        fn find_match(&self) -> Option<(usize, usize, usize)> {
            if self.history.len() <= GRAM {
                return None;
            }
            let last = self.history.len() - 1;
            let mut cursor = self.prev[last];
            let (mut best_len, mut best_end, mut hops) = (0usize, 0usize, 0usize);
            while cursor != u16::MAX && hops < MAX_CHAIN {
                hops += 1;
                let pos = usize::from(cursor);
                let mut m = GRAM;
                let limit = MAX_MATCH.min(pos + 1);
                while m < limit && self.history[pos - m] == self.history[last - m] {
                    m += 1;
                }
                if m > best_len {
                    best_len = m;
                    best_end = pos;
                    if m == MAX_MATCH {
                        break;
                    }
                }
                cursor = self.prev[pos];
            }
            (best_len >= GRAM).then_some((best_end, best_len, hops))
        }
    }

    #[test]
    fn the_shared_index_finds_the_old_matches_and_continuations() {
        for seed in 1..=60u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let alphabet = [2u64, 3, 7, 40][seed as usize % 4];
            let mut lu = SuffixLookup::new(seed % 2 == 0);
            let mut old = OldChain { history: Vec::new(), prev: Vec::new(), head: Default::default() };
            while old.history.len() < 1500 {
                let tok = if next() % 5 == 0 && old.history.len() > 8 {
                    let from = next() as usize % (old.history.len() - 4);
                    old.history[from]
                } else {
                    (next() % alphabet) as i32
                };
                lu.push_committed(&[tok]).unwrap();
                old.push(tok);
                let got = lu.find_match();
                let want = old.find_match();
                assert_eq!(got.map(|m| (m.end, m.len)), want.map(|(e, l, _)| (e, l)), "seed {seed}");
                assert_eq!(lu.stats().chain_hops_last, want.map_or(lu.stats().chain_hops_last, |w| w.2));
                if let Some(m) = got {
                    let last = old.history.len() - 1;
                    for j in 0..9 {
                        let period = last - m.end;
                        assert_eq!(lu.continuation_token(m, j), old.history[m.end + 1 + j % period]);
                    }
                }
            }
        }
    }

    fn push_and_propose(
        lu: &mut SuffixLookup,
        tokens: &[i32],
        k: usize,
        adaptive: bool,
        remaining: u64,
    ) -> Result<Option<LookupHit>> {
        lu.push_committed(tokens)?;
        let next_pos = lu.history().len() - 1;
        let anchor = *lu.history().last().unwrap();
        lu.propose_block(anchor, next_pos, k, adaptive, remaining, |_| false)
    }

    #[test]
    fn non_copy_prose_with_short_repeats_never_triggers_in_cold_mode() -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        // 5-token repeated phrase in a non-copy stream must not trigger Cold (min 6).
        let seq = [
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 10, 11, 12, 13, 14,
        ];
        assert_eq!(push_and_propose(&mut lu, &seq, 7, true, 64)?, None);
        assert_eq!(lu.regime(), Regime::Cold);
        assert_eq!(lu.stats().proposed_steps, 0);

        // Sampled mode requires 7 tokens cold, so even a 6-token repeat stays quiet.
        let mut sampled = SuffixLookup::new(true);
        let seq6 = [10, 11, 12, 13, 14, 15, 99, 100, 101, 10, 11, 12, 13, 14, 15];
        assert_eq!(push_and_propose(&mut sampled, &seq6, 7, true, 64)?, None);
        assert_eq!(sampled.stats().proposed_steps, 0);
        Ok(())
    }

    #[test]
    fn exact_copy_escalates_from_cold_probe_to_warm_t8_with_context_only() -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        let prompt: Vec<i32> = (100..130).collect();
        lu.push_committed(&prompt)?;
        // First 6 copied tokens trigger a cautious Cold T=4 probe with Mode::Context.
        let hit1 = push_and_propose(&mut lu, &[100, 101, 102, 103, 104, 105], 7, true, 64)?
            .expect("6-token match should probe");
        assert_eq!(hit1.meta.match_len, 6);
        assert_eq!(hit1.meta.width, 4);
        assert_eq!(hit1.tokens, vec![105, 106, 107, 108]);

        // Target verifies all 4 rows -> transitions to Warm!
        lu.observe_step(StepOrigin::Lookup(hit1.meta), 4, 4, false)?;
        assert_eq!(lu.regime(), Regime::Warm { idle_steps: 0 });
        let hit2 = push_and_propose(&mut lu, &[106, 107, 108, 109], 7, true, 64)?
            .expect("warm copy should fire T=8");
        assert_eq!(hit2.meta.width, 8);
        assert_eq!(hit2.tokens, vec![109, 110, 111, 112, 113, 114, 115, 116]);

        // Cold >= 8 match jumps straight to T=8 on the very first probe.
        let mut lu8 = SuffixLookup::new(false);
        lu8.push_committed(&prompt)?;
        let hit = push_and_propose(
            &mut lu8,
            &[100, 101, 102, 103, 104, 105, 106, 107],
            7,
            true,
            64,
        )?
        .expect("8-token cold match should fire T=8");
        assert_eq!(hit.meta.width, 8);
        assert_eq!(hit.tokens, vec![107, 108, 109, 110, 111, 112, 113, 114]);
        Ok(())
    }

    #[test]
    fn code_edit_survives_single_rename_and_relocks_after_four_tokens() -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        // Source file in prompt: 0..40
        let source: Vec<i32> = (1000..1040).collect();
        lu.push_committed(&source)?;
        // Copy 1000..1008 -> immediate T=8 hit and strong verify -> Warm.
        let h1 = push_and_propose(
            &mut lu,
            &[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007],
            7,
            true,
            100,
        )?
        .unwrap();
        assert_eq!(
            h1.tokens,
            vec![1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014]
        );
        lu.observe_step(StepOrigin::Lookup(h1.meta), 8, 8, false)?;
        let h2 = push_and_propose(
            &mut lu,
            &[1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015],
            7,
            true,
            100,
        )?
        .unwrap();
        // Suppose token 1016 was renamed to 9999 -> lookup accepts 0 drafts (n=1).
        lu.observe_step(StepOrigin::Lookup(h2.meta), 8, 1, false)?;
        // Single edit break keeps Warm alive because EMA is still high.
        assert_eq!(lu.regime(), Regime::Warm { idle_steps: 0 });
        // Push only committed edited token 9999 (never rejected 1016..1022!).
        assert_eq!(push_and_propose(&mut lu, &[9999], 7, true, 100)?, None);
        lu.observe_step(StepOrigin::Drafter, 4, 4, false)?;
        // DFlash2 predicts 4 unchanged tokens past the edit: 1017..1021.
        let h3 = push_and_propose(&mut lu, &[1017, 1018, 1019, 1020], 7, true, 100)?
            .expect("Warm mode must re-lock after 4 tokens past edit");
        // Cautious T=4 probe after miss_streak==1 on a 4-token match.
        assert_eq!(h3.meta.width, 4);
        assert_eq!(h3.tokens, vec![1020, 1021, 1022, 1023]);
        lu.observe_step(StepOrigin::Lookup(h3.meta), 4, 4, false)?;
        // Next step back at full T=8!
        let h4 = push_and_propose(&mut lu, &[1021, 1022, 1023, 1024], 7, true, 100)?.unwrap();
        assert_eq!(h4.meta.width, 8);
        assert_eq!(
            h4.tokens,
            vec![1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031]
        );
        Ok(())
    }

    #[test]
    fn warm_mode_decays_back_to_cold_after_prose_tail() -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        let source: Vec<i32> = (500..530).collect();
        lu.push_committed(&source)?;
        let h1 = push_and_propose(
            &mut lu,
            &[500, 501, 502, 503, 504, 505, 506, 507],
            7,
            true,
            100,
        )?
        .unwrap();
        lu.observe_step(StepOrigin::Lookup(h1.meta), 8, 8, false)?;
        assert_eq!(lu.regime(), Regime::Warm { idle_steps: 0 });
        for step in 0..WARM_IDLE_DECAY {
            lu.observe_step(StepOrigin::Drafter, 4, 3, false)?;
            if step + 1 < WARM_IDLE_DECAY {
                assert!(matches!(lu.regime(), Regime::Warm { .. }));
            }
        }
        assert_eq!(lu.regime(), Regime::Cold);
        // Now a coincidental 4-token repeat in later prose must NOT trigger.
        assert_eq!(
            push_and_propose(&mut lu, &[9000, 510, 511, 512, 513], 7, true, 100)?,
            None
        );
        Ok(())
    }

    #[test]
    fn adversarial_deceptive_repeats_trigger_exponential_cooldown_and_override_disable(
    ) -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        let motif: Vec<i32> = (2000..2020).collect();
        lu.push_committed(&motif)?;

        // Repeatedly feed the exact 20-token motif followed by a surprise mismatch.
        let mut hits = 0u32;
        for round in 0..50 {
            let mut chunk = motif.clone();
            chunk.push(30_000 + round); // break after query below
                                        // Push motif first, query, then fail verification.
            lu.push_committed(&motif)?;
            let pos = lu.history().len() - 1;
            let anchor = *lu.history().last().unwrap();
            if let Some(hit) = lu.propose_block(anchor, pos, 7, true, 100, |_| false)? {
                hits += 1;
                lu.observe_step(StepOrigin::Lookup(hit.meta), hit.meta.width, 1, false)?;
            } else {
                lu.observe_step(StepOrigin::Drafter, 4, 3, false)?;
            }
            lu.push_committed(&[30_000 + round])?;
        }
        // Exponential backoff + disabling the 16-gram override past level 2
        // severely limits total wasted probes across 50 adversarial rounds.
        assert!(
            hits <= 6,
            "too many wasted probes on deceptive repeats: {hits}"
        );
        Ok(())
    }

    #[test]
    fn periodic_and_constant_repetitions_continue_exactly_in_o1() -> Result<()> {
        // Constant run: [42; 7] -> match len 6 at end=5, period 1 -> all 42s.
        let mut lu = SuffixLookup::new(false);
        let h = push_and_propose(&mut lu, &[42; 7], 7, true, 32)?.unwrap();
        assert_eq!(h.meta.width, 4);
        assert_eq!(h.tokens, vec![42, 42, 42, 42]);
        lu.observe_step(StepOrigin::Lookup(h.meta), 4, 4, false)?;
        let h2 = push_and_propose(&mut lu, &[42, 42, 42, 42], 7, true, 32)?.unwrap();
        assert_eq!(h2.meta.width, 8);
        assert_eq!(h2.tokens, vec![42; 8]);

        // 3-token cycle: [1, 2, 3] repeated 3 times (9 tokens, match len 6, period 3).
        let mut cyc = SuffixLookup::new(false);
        let hc = push_and_propose(&mut cyc, &[1, 2, 3, 1, 2, 3, 1, 2, 3], 7, true, 32)?.unwrap();
        assert_eq!(hc.tokens, vec![3, 1, 2, 3]);
        cyc.observe_step(StepOrigin::Lookup(hc.meta), 4, 4, false)?;
        let hc2 = push_and_propose(&mut cyc, &[1, 2, 3, 1], 7, true, 32)?.unwrap();
        assert_eq!(hc2.tokens, vec![1, 2, 3, 1, 2, 3, 1, 2]);
        Ok(())
    }

    #[test]
    fn longest_match_beats_more_recent_shorter_match_and_chain_is_bounded() -> Result<()> {
        let mut lu = SuffixLookup::new(false);
        // Earlier 10-token match at indices 0..10 followed by 777, 778, 779...
        let mut seq = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 777, 778, 779, 780, 781, 782, 783,
        ];
        // Later shorter 4-token match [7, 8, 9, 10] followed by 888.
        seq.extend([99, 7, 8, 9, 10, 888]);
        // Now query ending with 1..=10: must pick the 10-token match -> 777..783!
        seq.extend([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let hit = push_and_propose(&mut lu, &seq, 7, true, 64)?.unwrap();
        assert_eq!(hit.meta.match_len, 10);
        assert_eq!(hit.tokens, vec![10, 777, 778, 779, 780, 781, 782, 783]);

        // Adversarial worst-case: 3000 identical tokens cannot exceed MAX_CHAIN hops.
        let mut dense = SuffixLookup::new(false);
        let mut noisy = Vec::with_capacity(3000);
        for i in 0..600 {
            noisy.extend([10, 20, 30, 40, 100 + i]);
        }
        noisy.extend([10, 20, 30, 40]);
        let _ = push_and_propose(&mut dense, &noisy, 7, true, 64)?;
        assert!(dense.stats().chain_hops_last <= MAX_CHAIN);
        assert_eq!(dense.stats().chain_hops_last, MAX_CHAIN);
        Ok(())
    }

    #[test]
    fn pinned_widths_k0_budget_eos_and_context_boundaries_are_enforced() -> Result<()> {
        let prompt: Vec<i32> = (10..40).collect();

        // K=0 never proposes.
        let mut lu0 = SuffixLookup::new(false);
        lu0.push_committed(&prompt)?;
        assert_eq!(
            push_and_propose(&mut lu0, &[10, 11, 12, 13, 14, 15, 16, 17], 0, false, 64)?,
            None
        );

        // Pinned K=1, K=3, K=7 ALWAYS return exact pinned width k+1.
        for k in [1usize, 3, 7] {
            let mut lu = SuffixLookup::new(false);
            lu.push_committed(&prompt)?;
            let hit = push_and_propose(
                &mut lu,
                &[10, 11, 12, 13, 14, 15, 16, 17],
                k,
                false,
                2, // even with small remaining budget, pinned width cannot shrink!
            )?
            .expect("pinned lookup should fire on 8-token match");
            assert_eq!(hit.tokens.len(), k + 1);
            assert_eq!(hit.meta.width, k + 1);
        }

        // Adaptive budget clipping: remaining 1..=2 -> T=2, 3..=4 -> T=4, >=5 -> T=8.
        for (rem, want) in [(1, 2), (2, 2), (3, 4), (4, 4), (5, 8), (64, 8)] {
            let mut lu = SuffixLookup::new(false);
            lu.push_committed(&prompt)?;
            let hit = push_and_propose(&mut lu, &[10, 11, 12, 13, 14, 15, 16, 17], 7, true, rem)?
                .unwrap();
            assert_eq!(hit.tokens.len(), want, "remaining={rem}");
        }

        // EOS-aware clipping: if cont(j) is EOS, at most j+1 emissions fit.
        // cont(0)=18, cont(1)=19, cont(2)=20, cont(3)=21, cont(4)=22.
        for (eos_id, want) in [(18, 2), (19, 2), (20, 4), (21, 4), (22, 8)] {
            let mut lu = SuffixLookup::new(false);
            lu.push_committed(&prompt)?;
            lu.push_committed(&[10, 11, 12, 13, 14, 15, 16, 17])?;
            let pos = lu.history().len() - 1;
            let hit = lu
                .propose_block(17, pos, 7, true, 64, |id| id == eos_id)?
                .unwrap();
            assert_eq!(hit.tokens.len(), want, "eos_id={eos_id}");
        }

        // Near-4096 boundary: next_pos=4088 fits T=8; next_pos=4089 drops to width 1 -> None.
        let mut near = SuffixLookup::new(false);
        let fill: Vec<i32> = (0..4089).map(|i| (i % 64) as i32).collect();
        near.push_committed(&fill)?;
        assert_eq!(near.history().len(), 4089);
        let hit_4088 = near
            .propose_block(fill[4088], 4088, 7, true, 64, |_| false)?
            .expect("pos 4088 + 8 == 4096 fits");
        assert_eq!(hit_4088.tokens.len(), 8);
        assert_eq!(4088 + hit_4088.tokens.len(), MAX_HISTORY);

        near.push_committed(&[fill[4089 % 64]])?;
        assert_eq!(near.history().len(), 4090);
        assert_eq!(
            near.propose_block(fill[4089 % 64], 4089, 7, true, 64, |_| false)?,
            None
        );

        // Terminal token pushing past MAX_HISTORY closes cleanly without overflow/error.
        let tail = vec![7; 10];
        near.push_committed(&tail)?;
        assert_eq!(near.history().len(), MAX_HISTORY);
        assert!(near.is_closed());
        assert_eq!(near.propose_block(7, 4088, 7, true, 64, |_| false)?, None);
        Ok(())
    }

    #[test]
    fn invalid_tokens_cursor_drift_and_bad_accounting_fail_closed() {
        let mut lu = SuffixLookup::new(false);
        assert!(lu.push_committed(&[-1]).is_err());
        assert!(lu.push_committed(&[VOCAB as i32]).is_err());
        assert!(lu.push_committed(&[i32::MIN]).is_err());
        assert!(lu.push_committed(&[i32::MAX]).is_err());
        assert!(lu.history().is_empty());

        lu.push_committed(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6])
            .unwrap();
        // Wrong anchor or wrong cursor must fail closed.
        assert!(lu.propose_block(99, 13, 7, true, 64, |_| false).is_err());
        assert!(lu.propose_block(6, 12, 7, true, 64, |_| false).is_err());
        assert!(lu.propose_block(-1, 13, 7, true, 64, |_| false).is_err());
        // Bad verification accounting must fail closed.
        assert!(lu.observe_step(StepOrigin::Drafter, 0, 1, false).is_err());
        assert!(lu.observe_step(StepOrigin::Drafter, 4, 0, false).is_err());
        assert!(lu.observe_step(StepOrigin::Drafter, 4, 5, false).is_err());
        assert!(lu
            .observe_step(
                StepOrigin::Lookup(LookupMeta {
                    match_len: 6,
                    match_end: 5,
                    width: 4,
                }),
                8,
                2,
                false,
            )
            .is_err());
    }
}

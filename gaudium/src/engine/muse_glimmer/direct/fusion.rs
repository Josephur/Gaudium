//! DFusion on the 16-row Direct block verifier of Muse Glimmer 1.5.
//!
//! One anchor (the last verified token) and 15 proposals fill a block. The
//! proposals come from the device DFlash2 drafter, optionally observed or
//! refined by a DFusion head, or from a promoted learned seed alone. Only the
//! target's own block pass commits tokens: the accepted prefix plus the
//! target's token at the first disagreement, so the stream is the `K = 0`
//! stream at the same precision whatever the proposals were.
//!
//! The proposals of the drafter may stand beside each other ([`Rows`]). What
//! the pass says of a row beside the chain is never emitted, it is a proposal
//! for the next block.
//!
//! The owner thread drives the device and holds no learned state. Every call
//! into the DFusion head travels as a [`Call`] to the thread that issued the
//! request, which holds the real tap (in a routed worker: the parent process).
use super::layout::Drafter;
use super::{Result, DRAFT_K, MAX_CTX, ROWS, VOCAB};
use crate::dfusion::Tap;
use crate::engine::draft_rows::{Rows, Verdict};
use crate::engine::shared::spec::DraftTokens;
use crate::live_profile::{during, part, Phase};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

/// Rows of one verified block: the anchor and `DRAFT_K` proposals.
pub(super) const BLOCK: usize = ROWS as usize;
/// The single draft width this engine verifies.
pub(super) const WIDTH: u64 = DRAFT_K as u64;
const _: () = assert!(WIDTH == crate::engine::muse_glimmer::DIRECT_WIDTH);

/// What a loaded engine can run besides the plain `K = 0` loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// No block verifier: every request is `K = 0`.
    Plain,
    /// Block verifier without drafter weights: a promoted DFusion seed proposes.
    Seed,
    /// Block verifier and the device DFlash2 drafter (assistant checkpoint).
    Assistant,
}

impl Mode {
    pub(super) fn info(self, drafter: Drafter) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.has_block()
            .then(|| crate::engine::shared::spec::SpecInfo {
                method: if self.has_drafter() {
                    "dflash2"
                } else {
                    "dfusion"
                },
                draft_k: vec![WIDTH],
                samples: crate::engine::muse_glimmer::DIRECT_DRAFTING.samples,
                tree: None,
                drafter_matrix: match drafter {
                    Drafter::Absent => None,
                    Drafter::Bf16 => Some(crate::synapse::ffi::SynDataType::Bf16),
                    Drafter::Fp8 => Some(crate::synapse::ffi::SynDataType::Fp8_143),
                },
            })
    }

    pub(super) fn code(self) -> u8 {
        match self {
            Mode::Plain => 0,
            Mode::Seed => 1,
            Mode::Assistant => 2,
        }
    }
    pub(super) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Mode::Plain),
            1 => Some(Mode::Seed),
            2 => Some(Mode::Assistant),
            _ => None,
        }
    }
    pub(super) fn has_block(self) -> bool {
        self != Mode::Plain
    }
    pub(super) fn has_drafter(self) -> bool {
        self == Mode::Assistant
    }
}

/// The scalar part of a request's tap: all the owner thread (or a worker
/// child) needs to decide when a proposal exchange is due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pace {
    pub(super) stride: u32,
    pub(super) active: bool,
    /// Capture overhead limit in parts per million (0: none).
    pub(super) limit: u32,
}

impl Pace {
    pub(super) fn of(tap: &Tap) -> Self {
        Self {
            stride: tap.stride,
            active: tap.active,
            limit: tap.limit(),
        }
    }
    /// A transport-only twin: it paces and budgets, and holds no learned state.
    pub(super) fn twin(self) -> Tap {
        Tap::remote(self.stride, self.active).with_limit(self.limit)
    }
}

/// The path one request takes on a loaded engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// The plain `T = 1` loop.
    K0,
    /// A promoted seed proposes; the block verifier commits.
    Seed(Pace),
    /// The device drafter proposes; a tap, if any, observes or refines.
    Assistant(Option<Pace>),
}

// TODO(rusty-bends-overhaul): a request runs the block verifier only on an engine that
// prepared it, never with forced tokens or a K=0 opt-out, and a seed only when promoted.
pub(super) fn route(mode: Mode, non_speculative: bool, forced: bool, pace: Option<Pace>) -> Route {
    if non_speculative || forced {
        return Route::K0;
    }
    match mode {
        Mode::Plain => Route::K0,
        Mode::Seed => match pace {
            Some(p) if p.active => Route::Seed(p),
            _ => Route::K0,
        },
        Mode::Assistant => Route::Assistant(pace),
    }
}

/// A request's width pins must name the one width this engine verifies.
pub(super) fn check_width(
    route: Route,
    drafts: bool,
    wish: DraftTokens,
    spec_k: Option<u64>,
    force_draft_k: Option<u64>,
) -> std::result::Result<(), String> {
    wish.check(if drafts { WIDTH } else { 0 })?;
    if route == Route::K0 {
        return Ok(());
    }
    for pin in [spec_k, force_draft_k].into_iter().flatten() {
        if pin != WIDTH {
            return Err(format!(
                "Direct Muse Glimmer verifies fixed K={WIDTH} blocks (requested K={pin}); use the non-speculative control for K=0"
            ));
        }
    }
    Ok(())
}

/// The reply's end conditions, shared by the `K = 0` loop and the block
/// verifier so both stop on exactly the same token.
#[derive(Clone, Debug, Default)]
pub(super) struct Stops {
    pub(super) stop_on_eos: bool,
    pub(super) model: Vec<i32>,
    pub(super) extra: Vec<i32>,
}

impl Stops {
    pub(super) fn hit(&self, tok: i32) -> bool {
        (self.stop_on_eos && self.model.contains(&tok)) || self.extra.contains(&tok)
    }
}

/// One call into the DFusion head. The receiver already holds every token
/// the request has emitted, in order, so calls carry counts, not histories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Call {
    /// The first verified token is the anchor of the first block.
    Anchor,
    /// The device drafter's block, anchor first. Answer: the block to verify.
    Propose { ids: [i32; BLOCK], step: u64 },
    /// The verifier committed the last `emitted` tokens of the reply.
    Committed {
        emitted: usize,
        drafted: usize,
        accepted: usize,
    },
    /// A block starting with the committed anchor, or None for a plain step.
    SeedChain,
    /// The verifier committed tokens proposed by the seed.
    SeedProgress { proposed: usize, accepted: usize },
}

impl Call {
    pub(super) fn answers(&self) -> bool {
        matches!(self, Call::Propose { .. } | Call::SeedChain)
    }
}

pub(super) fn token_ok(id: i32) -> bool {
    id >= 0 && (id as usize) < VOCAB
}

// TODO(rusty-bends-overhaul): every block that reaches the device has 16 in-vocabulary
// IDs and starts with the last verified token.
pub(super) fn check_block(ids: &[i32; BLOCK], anchor: i32) -> std::result::Result<(), String> {
    if !token_ok(anchor) {
        return Err(format!("DFusion anchor {anchor} outside the vocabulary"));
    }
    if ids[0] != anchor {
        return Err(format!(
            "DFusion block anchor {} lost alignment with the last verified token {anchor}",
            ids[0]
        ));
    }
    if let Some((i, id)) = ids.iter().enumerate().find(|(_, &id)| !token_ok(id)) {
        return Err(format!(
            "DFusion block row {i} holds token {id} outside the vocabulary"
        ));
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): an answer keeps the anchor, stays in the vocabulary, and a
// capture-only tap leaves every proposal untouched.
pub(super) fn check_answer(
    asked: &[i32; BLOCK],
    answer: &[i32; BLOCK],
    active: bool,
) -> std::result::Result<(), String> {
    check_block(answer, asked[0])?;
    if !active && answer != asked {
        return Err("DFusion capture-only tap attempted to modify proposals".into());
    }
    Ok(())
}

/// Run a tap's block adjustment on a staged copy. A callback error or a
/// misreported change leaves the verifier's block untouched.
pub(super) fn propose_checked(
    ids: &[i32; BLOCK],
    anchor: i32,
    active: bool,
    propose: impl FnOnce(&mut [i32]) -> std::result::Result<bool, String>,
) -> std::result::Result<[i32; BLOCK], String> {
    check_block(ids, anchor)?;
    let mut candidate = *ids;
    let reported = propose(&mut candidate)?;
    check_answer(ids, &candidate, active)?;
    if (candidate != *ids) != reported {
        return Err("DFusion tap misreported whether it changed the proposals".into());
    }
    Ok(candidate)
}

/// Serve one call with the real tap. `generated` is the reply so far.
/// Runs on the thread that owns the tap: the request's caller, or the parent
/// of a routed worker.
pub(super) fn serve_tap(
    tap: &Tap,
    call: Call,
    generated: &[i32],
) -> std::result::Result<Option<[i32; BLOCK]>, String> {
    let anchor = *generated
        .last()
        .ok_or("DFusion call before the first verified token")?;
    let began = Instant::now();
    match call {
        Call::Anchor => {
            if generated.len() != 1 || !token_ok(anchor) {
                return Err("DFusion anchor is not the first verified token".into());
            }
            tap.block_committed(&[anchor], 0, 0);
            Ok(None)
        }
        Call::Propose { ids, step } => {
            let block = propose_checked(&ids, anchor, tap.active, |b| {
                tap.block_proposals(b, VOCAB as u32, step)
            })?;
            tap.charge(began.elapsed());
            Ok(Some(block))
        }
        Call::Committed {
            emitted,
            drafted,
            accepted,
        } => {
            if emitted == 0
                || emitted > BLOCK
                || emitted >= generated.len()
                || drafted > DRAFT_K
                || accepted > drafted
                || accepted > emitted
            {
                return Err("DFusion commit does not match the verified block".into());
            }
            let tail = &generated[generated.len() - emitted..];
            if tail.iter().any(|&id| !token_ok(id)) {
                return Err("DFusion commit holds a token outside the vocabulary".into());
            }
            tap.block_committed(tail, drafted, accepted);
            Ok(None)
        }
        Call::SeedChain => {
            if !tap.active {
                return Err("a DFusion seed verifier needs a promoted head or K=0".into());
            }
            let chain = tap.seed_or_anchor(generated, BLOCK)?;
            if chain == [anchor] && token_ok(anchor) {
                tap.charge(began.elapsed());
                return Ok(None);
            }
            let block: [i32; BLOCK] = chain
                .as_slice()
                .try_into()
                .map_err(|_| "DFusion seed returned a block of the wrong length")?;
            check_block(&block, anchor)?;
            tap.charge(began.elapsed());
            Ok(Some(block))
        }
        Call::SeedProgress { proposed, accepted } => {
            if proposed > DRAFT_K || accepted > proposed {
                return Err("DFusion seed progress does not match the verified block".into());
            }
            tap.seed_progress(generated, proposed, accepted);
            Ok(None)
        }
    }
}

/// The owner thread's view of the DFusion head.
pub(super) trait Fusion {
    fn call(&mut self, call: Call) -> std::result::Result<Option<[i32; BLOCK]>, String>;
    /// The next pass verifies this block: the last token, then the drafts of its chain.
    fn verifying(&mut self, _block: &[i32]) {}
}

/// The device side of one block-verified request.
pub(super) trait Target {
    const CAPTURE: bool = false;
    /// Device drafter: the block after `anchor` at position `pos`. The tokens `sure` open it. `side`: rows beside the chain are
    /// of use.
    fn draft(&mut self, anchor: u32, pos: u32, sure: &[u32], side: bool) -> Result<Rows>;
    /// One target pass over a block at `pos`, and what it says of the drafts.
    fn verify(&mut self, block: &Rows, pos: u32) -> Result<Verdict>;
    /// Feed the rows of the last pass to the device drafter's context.
    fn absorb(&mut self) -> Result<()>;
    /// One `T = 1` step. Return the target pick after `token` at `pos`.
    fn step(&mut self, token: u32, pos: u32) -> Result<u32>;
    /// Positions the target's KV holds. Every launch stays below it.
    fn context(&self) -> u32;
    /// The step hook: of the `width`-row pass at `pos`, the first `rows`
    /// rows are final (their inputs are the anchor and emitted tokens).
    fn committed(&mut self, _pos: u32, _width: u32, _rows: usize) -> Result<()> {
        Ok(())
    }
    fn capture(&mut self, _pos: u32, _width: u32, _input: &[i32], _output: &[i32]) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Seed,
    Assistant,
}

pub(super) struct Plan<'a> {
    pub(super) source: Source,
    pub(super) pace: Option<Pace>,
    pub(super) prompt_len: usize,
    /// Prompt tokens (with image/video placeholder positions masked to `-1`)
    /// for lossless longest-suffix prompt lookup (`engine::spec_lookup`).
    pub(super) prompt_history: Option<&'a [i32]>,
    /// The target token after the last prompt row (prefill readout).
    pub(super) first: u32,
    pub(super) max_new: usize,
    /// The most drafts of a block that count.
    pub(super) most: usize,
    pub(super) stops: &'a Stops,
    pub(super) cancel: &'a AtomicBool,
}

#[derive(Debug, Default)]
pub(super) struct Outcome {
    pub(super) generated: Vec<i32>,
    /// Target launches: block passes plus `T = 1` tail steps.
    pub(super) launches: u64,
    pub(super) blocks: u64,
    pub(super) drafted: u64,
    /// Accepted proposals that were emitted.
    pub(super) accepted: u64,
    /// Blocks whose proposal `i` was accepted and emitted.
    pub(super) accepted_at_pos: [u64; DRAFT_K],
    pub(super) stopped_by_eos: bool,
    pub(super) stopped_by_cancel: bool,
}

/// A device failure ends the engine. A host failure ends only the request:
/// every launch is synchronous, so the device holds nothing in flight.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Fail {
    Device(String),
    Host(String),
    /// Scores that are not finite ended the request ([`super::sample::Choice::unreadable`]).
    Refused(String),
}

impl From<String> for Fail {
    fn from(e: String) -> Self {
        Fail::Host(e)
    }
}

impl Fail {
    fn device(e: super::Error) -> Self {
        Fail::Device(e.to_string())
    }
}

struct Emitter<'a> {
    out: &'a mut Outcome,
    max_new: usize,
    stops: &'a Stops,
    on_token: &'a mut dyn FnMut(i32),
}

impl Emitter<'_> {
    /// Emit one verified token. `false`: the reply ended with it.
    fn push(&mut self, tok: u32) -> bool {
        self.out.generated.push(tok as i32);
        (self.on_token)(tok as i32);
        if self.stops.hit(tok as i32) {
            self.out.stopped_by_eos = true;
            return false;
        }
        self.out.generated.len() < self.max_new
    }
}

/// Decode after the prefill: emit `plan.first`, then verify 16-row blocks
/// until the budget, an end token, a cancel or the context limit.
pub(super) fn decode<T: Target>(
    target: &mut T,
    fusion: &mut dyn Fusion,
    plan: &Plan<'_>,
    live: &crate::live_report::LiveReporter,
    prefill_ms: f64,
    on_token: &mut dyn FnMut(i32),
) -> std::result::Result<Outcome, Fail> {
    let mut out = Outcome::default();
    if plan.max_new == 0 {
        return Ok(out);
    }
    // TODO(rusty-bends-overhaul): prompt_len + max_new <= target.context() keeps every
    // committed position inside the allocated KV; a block is launched only when its 16
    // rows fit below target.context(), else the tail falls back to T = 1 steps.
    let limit = target.context().min(MAX_CTX);
    if plan.prompt_len == 0 || plan.prompt_len + plan.max_new > limit as usize {
        return Err(Fail::Host(format!(
            "block verification exceeds the {limit} context"
        )));
    }
    if plan.first as usize >= VOCAB {
        return Err(Fail::Device(
            "prefill readout outside the vocabulary".into(),
        ));
    }
    let twin = plan.pace.map(Pace::twin);
    let timing = std::env::var_os("GAUDIUM_MG_TIMING").is_some();
    let debug = std::env::var_os("GAUDIUM_MG_DRAFT_DEBUG").is_some();
    let mut step = 0u64;
    let lookup_min = if plan.source == Source::Assistant && plan.pace.is_none() {
        crate::engine::shared::spec::lookup::prompt_lookup_min()
    } else {
        None
    };
    let mut lookup = lookup_min.and_then(|_| {
        plan.prompt_history
            .map(crate::engine::shared::spec::lookup::SuffixLookup::new)
    });
    let mut lookup_hits = 0u64;
    // what the rows beside the last block's chain say comes after the last token
    let mut sure: Vec<u32> = Vec::new();

    live.first_token(Some(prefill_ms), 1);
    let mut alive = Emitter {
        out: &mut out,
        max_new: plan.max_new,
        stops: plan.stops,
        on_token: &mut *on_token,
    }
    .push(plan.first);
    if let Some(lk) = lookup.as_mut() {
        lk.push(plan.first as i32);
    }
    if alive && plan.source == Source::Assistant && plan.pace.is_some() {
        fusion.call(Call::Anchor).map_err(Fail::Host)?;
    }

    while alive {
        if plan.cancel.load(Ordering::Relaxed) {
            out.stopped_by_cancel = true;
            break;
        }
        let anchor = *out.generated.last().expect("an emitted anchor") as u32;
        let pos = (plan.prompt_len + out.generated.len() - 1) as u32;
        if pos >= limit {
            break;
        }
        let t0 = Instant::now();
        part(Phase::Draft);
        let room = pos + ROWS <= limit;
        let seed = if room && plan.source == Source::Seed {
            let answer = fusion.call(Call::SeedChain).map_err(Fail::Host)?;
            if let Some(t) = &twin {
                t.charge(t0.elapsed());
            }
            answer
        } else {
            None
        };
        // TODO(rusty-bends-overhaul): a plain step writes only the anchor
        // row at the same cursor as verification and consumes no proposals.
        if !room || (plan.source == Source::Seed && seed.is_none()) {
            part(Phase::Verify);
            let next = target.step(anchor, pos).map_err(Fail::device)?;
            part(Phase::Other);
            if next as usize >= VOCAB {
                return Err(Fail::Device("target token outside the vocabulary".into()));
            }
            out.launches += 1;
            alive = Emitter {
                out: &mut out,
                max_new: plan.max_new,
                stops: plan.stops,
                on_token: &mut *on_token,
            }
            .push(next);
            target.committed(pos, 1, 1).map_err(Fail::device)?;
            if T::CAPTURE {
                let end = out.generated.len();
                target.capture(pos, 1, &out.generated[end - 2..end - 1], &out.generated[end - 1..]).map_err(Fail::device)?;
            }
            live.step(1, 0, 0);
            match plan.source {
                Source::Seed => fusion.call(Call::SeedProgress {
                    proposed: 0,
                    accepted: 0,
                }),
                Source::Assistant if plan.pace.is_some() => fusion.call(Call::Committed {
                    emitted: 1,
                    drafted: 0,
                    accepted: 0,
                }),
                Source::Assistant => Ok(None),
            }
            .map_err(Fail::Host)?;
            continue;
        }

        let known = std::mem::take(&mut sure);
        let mut block = if let Some(answer) = seed {
            check_block(&answer, anchor as i32).map_err(Fail::Host)?;
            Rows::chain(answer.map(|t| t as u32))
        } else if let Some(prop) = lookup
            .as_ref()
            .zip(lookup_min)
            .and_then(|(lk, nmin)| lk.propose(DRAFT_K, nmin, VOCAB as i32))
            .filter(|prop| known.iter().zip(prop).all(|(&k, &p)| k as i32 == p))
        {
            let mut tokens = [anchor; BLOCK];
            for (slot, &tok) in tokens[1..].iter_mut().zip(&prop) {
                *slot = tok as u32;
            }
            lookup_hits += 1;
            Rows::chain(tokens)
        } else {
            // (a DFusion head observes and refines a chain)
            let drafted = target.draft(anchor, pos, &known, plan.pace.is_none()).map_err(Fail::device)?;
            if drafted.tokens[0] != anchor || drafted.tokens.iter().any(|&t| t as usize >= VOCAB) {
                return Err(Fail::Device("drafter block outside the vocabulary or behind another token".into()));
            }
            match twin.as_ref().filter(|t| t.due(step)) {
                None => drafted,
                Some(t) => {
                    let asked = Instant::now();
                    let ids = drafted.tokens.map(|t| t as i32);
                    let answer = fusion
                        .call(Call::Propose { ids, step })
                        .map_err(Fail::Host)?
                        .ok_or_else(|| Fail::Host("DFusion tap returned no block".into()))?;
                    check_answer(&ids, &answer, t.active).map_err(Fail::Host)?;
                    t.charge(asked.elapsed());
                    Rows::chain(answer.map(|t| t as u32))
                }
            }
        };
        block.limit(plan.most);
        fusion.verifying(&block.tokens[..=block.chain].iter().map(|&t| t as i32).collect::<Vec<_>>());
        let t1 = Instant::now();
        part(Phase::Verify);
        let said = target.verify(&block, pos).map_err(Fail::device)?;
        part(Phase::Other);
        out.launches += 1;
        out.blocks += 1;
        // (the rows beside the chain only propose for the next block, so they are no drafts that could be accepted)
        out.drafted += block.chain as u64;
        // TODO(rusty-bends-overhaul): the drafts accepted are the longest prefix of the block's chain that the target draws itself,
        // so the emitted tokens equal the K=0 stream row for row.
        let a = said.accepted;
        if a > block.chain || said.own as usize >= VOCAB {
            return Err(Fail::Device("target token outside the vocabulary".into()));
        }
        if timing && out.blocks <= 4 {
            crate::log_behind!(
                "[mg-timing] cycle {}: propose={:.2}ms verify={:.2}ms",
                out.blocks,
                (t1 - t0).as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3,
            );
        }
        if debug && out.blocks <= 6 {
            crate::log_behind!("[mg-draft] cycle {} pos={pos} sure={known:?} {block:?} {said:?}", out.blocks);
        }

        // Accepted proposals, then the target's own token at the first
        // disagreement. The budget or an end token may cut either short.
        let before = out.generated.len();
        {
            let mut emit = Emitter {
                out: &mut out,
                max_new: plan.max_new,
                stops: plan.stops,
                on_token: &mut *on_token,
            };
            for &tok in &block.tokens[1..=a] {
                if !emit.push(tok) {
                    alive = false;
                    break;
                }
            }
            if alive {
                alive = emit.push(said.own);
            }
        }
        // (a DFusion head refines a chain of the drafter's own)
        sure = if plan.pace.is_none() { said.sure } else { Vec::new() };
        let emitted = out.generated.len() - before;
        if let Some(lk) = lookup.as_mut() {
            for &tok in &out.generated[before..] {
                lk.push(tok);
            }
        }
        // TODO(rusty-bends-overhaul): a pass that reached emission emits at
        // least one token, and its first `emitted` rows read only the anchor
        // and emitted tokens.
        target.committed(pos, ROWS, emitted).map_err(Fail::device)?;
        if T::CAPTURE {
            target.capture(pos, ROWS, &out.generated[before - 1..out.generated.len() - 1], &out.generated[before..]).map_err(Fail::device)?;
        }
        let accepted = a.min(emitted);
        out.accepted += accepted as u64;
        for slot in out.accepted_at_pos.iter_mut().take(accepted) {
            *slot += 1;
        }
        live.step(emitted as u64, block.chain as u64, accepted as u64);
        match plan.source {
            Source::Seed => fusion.call(Call::SeedProgress {
                proposed: DRAFT_K,
                accepted,
            }),
            Source::Assistant if plan.pace.is_some() => fusion.call(Call::Committed {
                emitted,
                drafted: DRAFT_K,
                accepted,
            }),
            Source::Assistant => Ok(None),
        }
        .map_err(Fail::Host)?;
        step += 1;
        if alive && plan.source == Source::Assistant {
            // The drafter's context takes the rows of this pass before it drafts again.
            during(Phase::Draft, || target.absorb()).map_err(Fail::device)?;
        }
    }
    if timing && lookup_hits > 0 {
        crate::log_behind!(
            "[mg-timing] prompt_lookup: hits={lookup_hits}/{} blocks",
            out.blocks
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::draft_rows::Lattice;
    use std::{cell::RefCell, rc::Rc};

    const EOS: i32 = 7;

    /// A second-order toy target: the greedy token after position `p`
    /// depends on the tokens at `p - 1` and `p`, read from a KV-like row
    /// store that a block pass overwrites for all 16 rows, as the device does.
    struct Toy {
        kv: Vec<u32>,
        verifies: Vec<(u32, Rows)>,
        captured: Vec<(u32, u32, Vec<i32>, Vec<i32>)>,
        steps: usize,
        drafts: usize,
        absorbs: usize,
        draft_noise: u32,
        /// The drafter may use rows beside the chain where the loop asks for them.
        side: bool,
        /// Tokens the drafter was told to be sure of.
        sure: usize,
        poison_at: Option<u64>,
        /// Positions the toy KV holds (`Target::context`).
        limit: u32,
    }

    fn next(prev: u32, cur: u32, pos: u32) -> u32 {
        let h = prev
            .wrapping_mul(2_654_435_761)
            .wrapping_add(cur.wrapping_mul(40_503))
            .wrapping_add(pos.wrapping_mul(97));
        // Never the EOS token unless a test asks for it by prompt choice.
        100 + (h >> 7) % 1000
    }

    impl Toy {
        fn new(prompt: &[u32]) -> Self {
            Self {
                kv: prompt.to_vec(),
                verifies: Vec::new(),
                captured: Vec::new(),
                steps: 0,
                drafts: 0,
                absorbs: 0,
                draft_noise: 3,
                side: true,
                sure: 0,
                poison_at: None,
                limit: MAX_CTX,
            }
        }
        fn write(&mut self, pos: u32, tok: u32) -> u32 {
            let p = pos as usize;
            assert!(p <= self.kv.len(), "a row was fed past a gap at {p}");
            assert!(p < self.limit as usize);
            if p == self.kv.len() {
                self.kv.push(tok);
            } else {
                self.kv[p] = tok;
            }
            let prev = if p == 0 { 0 } else { self.kv[p - 1] };
            next(prev, tok, pos)
        }
        fn reference(prompt: &[u32], n: usize) -> Vec<i32> {
            let mut toy = Toy::new(&prompt[..prompt.len() - 1]);
            let mut tok = *prompt.last().unwrap();
            let mut out = Vec::new();
            for i in 0..n {
                tok = toy.write((prompt.len() - 1 + i) as u32, tok);
                out.push(tok as i32);
            }
            out
        }
    }

    impl Target for Toy {
        const CAPTURE: bool = true;

        fn draft(&mut self, anchor: u32, pos: u32, sure: &[u32], side: bool) -> Result<Rows> {
            self.drafts += 1;
            self.sure += sure.len();
            // A deterministic imperfect drafter. Where its guess is wrong, the right token is its
            // second choice; its other choices are never right.
            let mut cand: Vec<i32> = (0..(BLOCK as i32) * 16).map(|i| 2_000 + i % 16).collect();
            let mut prev = self.kv[pos as usize - 1];
            let mut cur = anchor;
            for (i, at) in cand.chunks_exact_mut(16).skip(1).enumerate() {
                let right = next(prev, cur, pos + i as u32);
                let wrong = self.draft_noise != 0 && (pos + i as u32).is_multiple_of(self.draft_noise);
                at[0] = (right + u32::from(wrong)) as i32;
                if wrong {
                    at[1] = right as i32;
                }
                if let Some(&s) = sure.get(i) {
                    assert_eq!(s, right, "a sure token at {pos} + {i}");
                    at[0] = s as i32;
                }
                prev = cur;
                cur = at[0] as u32;
            }
            let score = |i: usize| [3.0f32, 2.5].get(i % 16).copied().unwrap_or(-50.0).to_le_bytes();
            let scores: Vec<u8> = (0..DRAFT_K * 16 * 16).flat_map(score).collect();
            let cand: Vec<u8> = cand.iter().flat_map(|c| c.to_le_bytes()).collect();
            Ok(Rows::grow(anchor, sure, &Lattice::new(&cand, &scores, VOCAB, None)?, side && self.side))
        }
        fn verify(&mut self, block: &Rows, pos: u32) -> Result<Verdict> {
            assert!(pos + ROWS <= self.limit, "block past the context");
            assert!(block.tokens.iter().all(|&t| (t as usize) < VOCAB));
            self.verifies.push((pos, *block));
            // As on the card, row `r` lies at `pos + r` whatever its place in the reply is, and
            // reads the rows it sees.
            let mut out = [0u32; BLOCK];
            for (r, &tok) in block.tokens.iter().enumerate() {
                out[r] = self.write(pos + r as u32, tok);
                if r > block.chain {
                    let parent = 15 - (block.sees[r] & !(1 << r)).leading_zeros() as usize;
                    out[r] = next(block.tokens[parent], tok, pos + u32::from(block.depth[r]));
                }
            }
            if self.poison_at == Some(self.verifies.len() as u64) {
                out = [1_000_000_000; BLOCK];
            }
            block.read(true, |_| false, |r, place| {
                assert_eq!(place, usize::from(block.depth[r]));
                Ok(out[r])
            })
        }
        fn absorb(&mut self) -> Result<()> {
            self.absorbs += 1;
            Ok(())
        }
        fn step(&mut self, token: u32, pos: u32) -> Result<u32> {
            self.steps += 1;
            Ok(self.write(pos, token))
        }
        fn context(&self) -> u32 {
            self.limit
        }

        fn capture(&mut self, pos: u32, width: u32, input: &[i32], output: &[i32]) -> Result<()> {
            self.captured.push((pos, width, input.to_vec(), output.to_vec()));
            Ok(())
        }
    }

    /// A scripted head. The seed proposes the true continuation with every
    /// `wrong`-th proposal off by one; the block adjuster applies `adjust`.
    type EditBlock = fn(&mut [i32; BLOCK]);

    struct Head {
        prompt: Vec<u32>,
        generated: Rc<RefCell<Vec<i32>>>,
        wrong: usize,
        calls: Vec<Call>,
        adjust: EditBlock,
        seed_override: Option<[i32; BLOCK]>,
        /// What a watcher of the request was shown of each block.
        shown: Vec<Vec<i32>>,
    }

    impl Head {
        fn new(prompt: &[u32], wrong: usize) -> Self {
            Self {
                prompt: prompt.to_vec(),
                generated: Rc::default(),
                wrong,
                calls: Vec::new(),
                adjust: |_| {},
                seed_override: None,
                shown: Vec::new(),
            }
        }
    }

    impl Fusion for Head {
        fn verifying(&mut self, block: &[i32]) {
            self.shown.push(block.to_vec());
        }
        fn call(&mut self, call: Call) -> std::result::Result<Option<[i32; BLOCK]>, String> {
            self.calls.push(call);
            match call {
                Call::SeedChain => {
                    if let Some(b) = self.seed_override {
                        return Ok(Some(b));
                    }
                    let generated = self.generated.borrow();
                    let all: Vec<u32> = self
                        .prompt
                        .iter()
                        .copied()
                        .chain(generated.iter().map(|&t| t as u32))
                        .collect();
                    let n = all.len();
                    let truth = Toy::reference(&all, DRAFT_K);
                    let mut block = [*generated.last().unwrap(); BLOCK];
                    for i in 0..DRAFT_K {
                        let off = self.wrong != 0 && (n + i).is_multiple_of(self.wrong);
                        block[i + 1] = truth[i] + i32::from(off);
                        if off {
                            break;
                        }
                    }
                    Ok(Some(block))
                }
                Call::Propose { mut ids, .. } => {
                    (self.adjust)(&mut ids);
                    Ok(Some(ids))
                }
                _ => Ok(None),
            }
        }
    }

    fn live() -> crate::live_report::LiveReporter {
        crate::live_report::LiveReporter::in_memory("test", "0", "mg")
    }

    fn run(
        toy: &mut Toy,
        head: &mut Head,
        source: Source,
        pace: Option<Pace>,
        max_new: usize,
        stops: &Stops,
        cancel_after: Option<usize>,
    ) -> std::result::Result<Outcome, Fail> {
        run_most(toy, head, source, pace, max_new, stops, cancel_after, usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_most(
        toy: &mut Toy,
        head: &mut Head,
        source: Source,
        pace: Option<Pace>,
        max_new: usize,
        stops: &Stops,
        cancel_after: Option<usize>,
        most: usize,
    ) -> std::result::Result<Outcome, Fail> {
        let prompt = head.prompt.as_slice();
        // Prefill: the toy holds every prompt row; the readout is the first token.
        let mut pre = Toy::new(&prompt[..prompt.len() - 1]);
        let first = pre.write((prompt.len() - 1) as u32, *prompt.last().unwrap());
        toy.kv = pre.kv;
        let cancel = AtomicBool::new(false);
        let plan = Plan {
            source,
            pace,
            prompt_len: prompt.len(),
            prompt_history: None,
            first,
            max_new,
            most,
            stops,
            cancel: &cancel,
        };
        // The scripted head sees tokens as the caller of a request would.
        let seen_by_head = head.generated.clone();
        let mut seen = 0usize;
        let mut on_token = |t: i32| {
            seen_by_head.borrow_mut().push(t);
            seen += 1;
            if cancel_after == Some(seen) {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        decode(toy, head, &plan, &live(), 1.0, &mut on_token)
    }

    const ACTIVE: Pace = Pace {
        stride: 0,
        active: true,
        limit: 0,
    };
    const CAPTURE: Pace = Pace {
        stride: 1,
        active: false,
        limit: 0,
    };

    #[test]
    fn capture_records_the_selected_prefix_of_blocks_and_the_plain_tail() {
        let prompt = [11, 12, 13, 14, 15];
        let mut toy = Toy::new(&prompt);
        toy.limit = prompt.len() as u32 + 22;
        let mut head = Head::new(&prompt, 3);
        let out = run(&mut toy, &mut head, Source::Seed, Some(ACTIVE), 22, &Stops::default(), None).unwrap();
        assert_eq!(out.generated, Toy::reference(&prompt, 22));
        assert!(toy.captured.iter().any(|(_, width, input, _)| *width == ROWS && input.len() < ROWS as usize));
        assert!(toy.captured.iter().any(|(_, width, _, _)| *width == 1));
        let mut from = 0;
        for (pos, _, input, output) in toy.captured {
            let end = from + input.len();
            assert_eq!(pos as usize, prompt.len() + from);
            assert_eq!(input, out.generated[from..end]);
            assert_eq!(output, out.generated[from + 1..=end]);
            from = end;
        }
        assert_eq!(from, out.generated.len() - 1);
    }

    #[test]
    fn seed_blocks_emit_exactly_the_k0_stream_for_any_proposal_quality() {
        let prompt = [11u32, 12, 13, 14, 15];
        let stops = Stops::default();
        for wrong in [0usize, 1, 2, 3, 5, 16, 17] {
            for max_new in [1usize, 2, 15, 16, 17, 40, 97] {
                let mut toy = Toy::new(&prompt);
                let mut head = Head::new(&prompt, wrong);
                let out = run(
                    &mut toy,
                    &mut head,
                    Source::Seed,
                    Some(ACTIVE),
                    max_new,
                    &stops,
                    None,
                )
                .unwrap();
                assert_eq!(
                    out.generated,
                    Toy::reference(&prompt, max_new),
                    "wrong={wrong} n={max_new}"
                );
                assert!(!out.stopped_by_eos && !out.stopped_by_cancel);
                assert_eq!(out.launches, out.blocks);
                assert_eq!(out.drafted, out.blocks * WIDTH);
                assert_eq!(
                    toy.drafts + toy.absorbs + toy.steps,
                    0,
                    "a seed needs no device drafter"
                );
                // Every emitted token is the anchor, an accepted proposal or one bonus per block.
                assert!(out.accepted + out.blocks + 1 >= out.generated.len() as u64);
                assert!(out.accepted_at_pos.windows(2).all(|w| w[0] >= w[1]));
                // Each block starts at the position of its anchor, with no gap and no overlap.
                let mut pos = prompt.len() as u32;
                let mut progress = 0usize;
                for (call, (p, block)) in head
                    .calls
                    .iter()
                    .filter(|c| matches!(c, Call::SeedProgress { .. }))
                    .zip(&toy.verifies)
                {
                    assert_eq!(*p, pos);
                    assert_eq!(
                        block.tokens[0] as i32,
                        out.generated[(pos as usize) - prompt.len()]
                    );
                    let Call::SeedProgress { proposed, accepted } = *call else {
                        unreachable!()
                    };
                    assert_eq!(proposed, DRAFT_K);
                    progress += accepted;
                    pos += accepted as u32 + 1;
                }
                assert_eq!(progress as u64, out.accepted);
                if wrong == 0 && max_new > 1 {
                    assert_eq!(out.blocks as usize, (max_new - 1).div_ceil(BLOCK));
                }
            }
        }
    }

    #[test]
    fn assistant_blocks_are_lossless_with_and_without_a_tap() {
        let prompt = [21u32, 22, 23];
        let stops = Stops::default();
        for (pace, noise) in [
            (None, 3u32),
            (Some(CAPTURE), 4),
            (Some(ACTIVE), 0),
            (Some(ACTIVE), 2),
        ] {
            let mut toy = Toy::new(&prompt);
            toy.draft_noise = noise;
            let mut head = Head::new(&prompt, 0);
            if pace == Some(ACTIVE) {
                // A refinement that is sometimes wrong can cost speed, never tokens.
                head.adjust = |ids| ids[5] = (ids[5] + 1) % VOCAB as i32;
            }
            let out = run(
                &mut toy,
                &mut head,
                Source::Assistant,
                pace,
                64,
                &stops,
                None,
            )
            .unwrap();
            assert_eq!(out.generated, Toy::reference(&prompt, 64));
            assert_eq!(toy.drafts as u64, out.blocks);
            match pace {
                None => assert!(head.calls.is_empty(), "no tap, no host calls"),
                Some(p) => {
                    assert_eq!(head.calls[0], Call::Anchor);
                    let proposals = head
                        .calls
                        .iter()
                        .filter(|c| matches!(c, Call::Propose { .. }))
                        .count();
                    let commits: Vec<_> = head
                        .calls
                        .iter()
                        .filter_map(|c| match c {
                            Call::Committed {
                                emitted,
                                drafted,
                                accepted,
                            } => Some((*emitted, *drafted, *accepted)),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(proposals as u64, out.blocks, "{p:?}");
                    assert_eq!(commits.len() as u64, out.blocks);
                    assert_eq!(
                        commits.iter().map(|c| c.0).sum::<usize>(),
                        out.generated.len() - 1
                    );
                    assert_eq!(
                        commits.iter().map(|c| c.2 as u64).sum::<u64>(),
                        out.accepted
                    );
                    assert!(commits
                        .iter()
                        .all(|&(e, d, a)| d == DRAFT_K && a <= e && e <= a + 1));
                    // Proposal steps count blocks from zero, one exchange before each verify.
                    let steps: Vec<u64> = head
                        .calls
                        .iter()
                        .filter_map(|c| match c {
                            Call::Propose { step, .. } => Some(*step),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(steps, (0..out.blocks).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn rows_beside_the_chain_save_passes_and_never_change_a_reply() {
        let prompt = [21u32, 22, 23];
        let stops = Stops::default();
        for noise in [1u32, 2, 3, 5, 0] {
            let mut blocks = [0; 2];
            for side in [false, true] {
                let mut toy = Toy::new(&prompt);
                (toy.draft_noise, toy.side) = (noise, side);
                let mut head = Head::new(&prompt, 0);
                let out = run(&mut toy, &mut head, Source::Assistant, None, 97, &stops, None).unwrap();
                assert_eq!(out.generated, Toy::reference(&prompt, 97), "noise {noise}, side rows {side}");
                assert_eq!(toy.sure > 0, side && noise > 0, "noise {noise}");
                let beside = toy.verifies.iter().any(|(_, b)| b.chain < DRAFT_K);
                assert_eq!(beside, side, "noise {noise}");
                // the drafts a watcher sees are those that may be accepted
                let shown: Vec<_> = toy.verifies.iter().map(|(_, b)| b.tokens[..=b.chain].iter().map(|&t| t as i32).collect::<Vec<_>>()).collect();
                assert_eq!(head.shown, shown);
                blocks[usize::from(side)] = out.blocks;
            }
            if noise == 1 {
                // each guess is wrong and each second choice right: from the second pass on two tokens in place of one
                assert_eq!(blocks, [96, 49]);
            }
        }
    }

    #[test]
    fn a_named_number_shortens_the_chain_and_never_changes_a_reply() {
        let prompt = [21u32, 22, 23];
        let want = Toy::reference(&prompt, 97);
        for (noise, side) in [(1u32, false), (3, false), (0, false), (1, true), (3, true)] {
            for most in 1..=DRAFT_K {
                let mut toy = Toy::new(&prompt);
                (toy.draft_noise, toy.side) = (noise, side);
                let mut head = Head::new(&prompt, 0);
                let out = run_most(&mut toy, &mut head, Source::Assistant, None, 97, &Stops::default(), None, most).unwrap();
                assert_eq!(out.generated, want, "noise {noise}, side rows {side}, at most {most}");
                assert!(toy.verifies.iter().all(|(_, b)| b.chain <= most), "at most {most}");
                assert!(head.shown.iter().all(|s| s.len() <= most + 1), "at most {most}");
                assert!(out.accepted <= out.blocks * most as u64);
                if noise == 0 {
                    assert_eq!(out.blocks, 96u64.div_ceil(most as u64 + 1), "every draft is right, at most {most}");
                }
            }
        }
    }

    #[test]
    fn a_dfusion_head_gets_a_plain_chain() {
        let prompt = [21u32, 22, 23];
        for pace in [CAPTURE, ACTIVE] {
            let mut toy = Toy::new(&prompt);
            toy.draft_noise = 1;
            let out = run(&mut toy, &mut Head::new(&prompt, 0), Source::Assistant, Some(pace), 20, &Stops::default(), None).unwrap();
            assert_eq!(out.generated, Toy::reference(&prompt, 20));
            assert!(toy.verifies.iter().all(|(_, b)| b.chain == DRAFT_K));
            assert_eq!(toy.sure, 0);
        }
    }

    #[test]
    fn capture_stride_skips_exchanges_but_reports_every_commit() {
        let prompt = [31u32, 32];
        let mut toy = Toy::new(&prompt);
        let mut head = Head::new(&prompt, 0);
        let pace = Pace {
            stride: 4,
            active: false,
            limit: 0,
        };
        let out = run(
            &mut toy,
            &mut head,
            Source::Assistant,
            Some(pace),
            80,
            &Stops::default(),
            None,
        )
        .unwrap();
        assert_eq!(out.generated, Toy::reference(&prompt, 80));
        let steps: Vec<u64> = head
            .calls
            .iter()
            .filter_map(|c| match c {
                Call::Propose { step, .. } => Some(*step),
                _ => None,
            })
            .collect();
        assert!(out.blocks > 4);
        assert_eq!(
            steps,
            (0..out.blocks).filter(|s| s % 4 == 0).collect::<Vec<_>>()
        );
        let commits = head
            .calls
            .iter()
            .filter(|c| matches!(c, Call::Committed { .. }))
            .count();
        assert_eq!(commits as u64, out.blocks);
        // A capture tap that never asks for proposals still observes commits.
        let mut toy = Toy::new(&prompt);
        let mut head = Head::new(&prompt, 0);
        let quiet = Pace {
            stride: 0,
            active: false,
            limit: 0,
        };
        let out = run(
            &mut toy,
            &mut head,
            Source::Assistant,
            Some(quiet),
            40,
            &Stops::default(),
            None,
        )
        .unwrap();
        assert!(head
            .calls
            .iter()
            .all(|c| !matches!(c, Call::Propose { .. })));
        assert_eq!(
            head.calls
                .iter()
                .filter(|c| matches!(c, Call::Committed { .. }))
                .count() as u64,
            out.blocks
        );
    }

    #[test]
    fn end_tokens_and_budgets_cut_a_block_exactly_where_k0_stops() {
        let prompt = [41u32, 42, 43, 44];
        let reference = Toy::reference(&prompt, 60);
        for cut in [0usize, 1, 5, 15, 16, 17, 33] {
            // The model's own end token, with and without the request's stop flag.
            let stops = Stops {
                stop_on_eos: true,
                model: vec![reference[cut]],
                extra: Vec::new(),
            };
            let mut toy = Toy::new(&prompt);
            let mut head = Head::new(&prompt, 0);
            let out = run(
                &mut toy,
                &mut head,
                Source::Seed,
                Some(ACTIVE),
                60,
                &stops,
                None,
            )
            .unwrap();
            let first = reference.iter().position(|t| *t == reference[cut]).unwrap();
            assert_eq!(out.generated, reference[..=first]);
            assert!(out.stopped_by_eos);
            let stops = Stops {
                stop_on_eos: false,
                ..stops
            };
            let mut toy = Toy::new(&prompt);
            let mut head = Head::new(&prompt, 0);
            let out = run(
                &mut toy,
                &mut head,
                Source::Seed,
                Some(ACTIVE),
                60,
                &stops,
                None,
            )
            .unwrap();
            assert_eq!(out.generated, reference);
            assert!(!out.stopped_by_eos);
            // A request's extra end token stops the reply whatever the stop flag says.
            let stops = Stops {
                stop_on_eos: false,
                model: vec![EOS],
                extra: vec![reference[cut]],
            };
            let mut toy = Toy::new(&prompt);
            let mut head = Head::new(&prompt, 0);
            let out = run(
                &mut toy,
                &mut head,
                Source::Assistant,
                None,
                60,
                &stops,
                None,
            )
            .unwrap();
            assert_eq!(out.generated, reference[..=first]);
            assert!(out.stopped_by_eos);
        }
        // An empty budget emits nothing, not even the prefill readout.
        let mut toy = Toy::new(&prompt);
        let mut head = Head::new(&prompt, 0);
        let out = run(
            &mut toy,
            &mut head,
            Source::Seed,
            Some(ACTIVE),
            0,
            &Stops::default(),
            None,
        )
        .unwrap();
        assert!(out.generated.is_empty() && head.calls.is_empty() && toy.verifies.is_empty());
    }

    #[test]
    fn accepted_counts_only_cover_emitted_tokens() {
        // A perfect seed with a budget that ends inside the accepted prefix.
        let prompt = [51u32, 52, 53];
        let mut toy = Toy::new(&prompt);
        let mut head = Head::new(&prompt, 0);
        let out = run(
            &mut toy,
            &mut head,
            Source::Seed,
            Some(ACTIVE),
            6,
            &Stops::default(),
            None,
        )
        .unwrap();
        assert_eq!(out.generated.len(), 6);
        assert_eq!((out.blocks, out.accepted), (1, 5));
        assert_eq!(&out.accepted_at_pos[..6], &[1, 1, 1, 1, 1, 0]);
        assert_eq!(
            head.calls.last(),
            Some(&Call::SeedProgress {
                proposed: DRAFT_K,
                accepted: 5
            })
        );
    }

    #[test]
    fn cancel_stops_between_blocks_and_keeps_the_verified_prefix() {
        let prompt = [61u32, 62, 63];
        let mut toy = Toy::new(&prompt);
        let mut head = Head::new(&prompt, 0);
        let out = run(
            &mut toy,
            &mut head,
            Source::Seed,
            Some(ACTIVE),
            200,
            &Stops::default(),
            Some(20),
        )
        .unwrap();
        assert!(out.stopped_by_cancel && !out.stopped_by_eos);
        assert_eq!(out.generated, Toy::reference(&prompt, out.generated.len()));
        assert!(out.generated.len() >= 20 && out.generated.len() < 20 + BLOCK);
    }

    #[test]
    fn bad_host_blocks_never_reach_the_device() {
        let prompt = [71u32, 72, 73];
        let stops = Stops::default();
        let first = Toy::reference(&prompt, 1)[0];
        let cases: [(EditBlock, &str); 4] = [
            (|b| b[3] = VOCAB as i32, "outside the vocabulary"),
            (|b| b[15] = -1, "outside the vocabulary"),
            (|b| b[0] += 1, "lost alignment"),
            (|b| b[0] = -4, "lost alignment"),
        ];
        for (spoil, why) in cases {
            let mut block = [first; BLOCK];
            spoil(&mut block);
            let mut toy = Toy::new(&prompt);
            let mut head = Head::new(&prompt, 0);
            head.seed_override = Some(block);
            let err = run(
                &mut toy,
                &mut head,
                Source::Seed,
                Some(ACTIVE),
                30,
                &stops,
                None,
            )
            .unwrap_err();
            assert!(matches!(&err, Fail::Host(e) if e.contains(why)), "{err:?}");
            assert!(toy.verifies.is_empty(), "the device saw a rejected block");
        }
        // A capture-only tap may not change a proposal; an active one may not move the anchor.
        let cases: [(Pace, EditBlock); 3] = [
            (CAPTURE, |b| b[2] = 99),
            (ACTIVE, |b| b[0] = 99),
            (ACTIVE, |b| b[9] = i32::MAX),
        ];
        for (pace, spoil) in cases {
            let mut toy = Toy::new(&prompt);
            let mut head = Head::new(&prompt, 0);
            head.adjust = spoil;
            let err = run(
                &mut toy,
                &mut head,
                Source::Assistant,
                Some(pace),
                30,
                &stops,
                None,
            )
            .unwrap_err();
            assert!(matches!(err, Fail::Host(_)));
            assert!(toy.verifies.is_empty());
        }
    }

    #[test]
    fn a_target_token_outside_the_vocabulary_is_a_device_failure() {
        let prompt = [81u32, 82, 83];
        let mut toy = Toy::new(&prompt);
        toy.poison_at = Some(2);
        let mut head = Head::new(&prompt, 0);
        let err = run(
            &mut toy,
            &mut head,
            Source::Seed,
            Some(ACTIVE),
            90,
            &Stops::default(),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Fail::Device(_)));
    }

    #[test]
    fn the_last_rows_of_the_context_fall_back_to_single_steps() {
        // A KV sized below MAX_CTX (from --max-ctx) and the full 1M both bound blocks.
        for limit in [262_144u32, MAX_CTX] {
            last_rows_fall_back_at(limit);
        }
    }

    fn last_rows_fall_back_at(limit: u32) {
        // 20 positions before the limit: one block fits, the rest are T=1 steps.
        let start = limit as usize - 20;
        let tail = [91u32, 92];
        let mut toy = Toy {
            kv: vec![5; start],
            limit,
            ..Toy::new(&[])
        };
        toy.kv[start - 1] = tail[0];
        let first = toy.write(start as u32, tail[1]);
        let reference = {
            let mut t = Toy {
                kv: toy.kv.clone(),
                limit,
                ..Toy::new(&[])
            };
            let mut tok = first;
            let mut out = vec![first as i32];
            for i in 1..20 {
                tok = t.write((start + i) as u32, tok);
                out.push(tok as i32);
            }
            out
        };
        let cancel = AtomicBool::new(false);
        let stops = Stops::default();
        for source in [Source::Seed, Source::Assistant] {
            let mut run_toy = Toy {
                kv: toy.kv.clone(),
                draft_noise: 2,
                limit,
                ..Toy::new(&[])
            };
            let plan = Plan {
                source,
                pace: Some(ACTIVE),
                prompt_len: start + 1,
                prompt_history: None,
                first,
                max_new: 19,
                most: usize::MAX,
                stops: &stops,
                cancel: &cancel,
            };
            // The scripted seed here proposes nothing useful: repeat the anchor.
            struct Flat(Rc<RefCell<Vec<i32>>>);
            impl Fusion for Flat {
                fn call(
                    &mut self,
                    call: Call,
                ) -> std::result::Result<Option<[i32; BLOCK]>, String> {
                    Ok(match call {
                        Call::SeedChain => Some([*self.0.borrow().last().unwrap(); BLOCK]),
                        Call::Propose { ids, .. } => Some(ids),
                        _ => None,
                    })
                }
            }
            let seen: Rc<RefCell<Vec<i32>>> = Rc::default();
            let mut flat = Flat(seen.clone());
            let mut on_token = |t: i32| seen.borrow_mut().push(t);
            let out = decode(&mut run_toy, &mut flat, &plan, &live(), 1.0, &mut on_token).unwrap();
            assert_eq!(out.generated, reference[..19]);
            assert!(run_toy.verifies.iter().all(|(p, _)| p + ROWS <= limit));
            assert!(run_toy.steps > 0, "{source:?}");
            assert_eq!(out.launches, out.blocks + run_toy.steps as u64);
            assert_eq!(out.drafted, out.blocks * WIDTH);
        }
    }

    #[test]
    fn routes_keep_cold_forced_and_opted_out_requests_on_k0() {
        let cold = Pace {
            stride: 0,
            active: false,
            limit: 0,
        };
        assert_eq!(route(Mode::Plain, false, false, Some(ACTIVE)), Route::K0);
        assert_eq!(route(Mode::Seed, false, false, None), Route::K0);
        assert_eq!(route(Mode::Seed, false, false, Some(cold)), Route::K0);
        assert_eq!(route(Mode::Seed, false, false, Some(CAPTURE)), Route::K0);
        assert_eq!(
            route(Mode::Seed, false, false, Some(ACTIVE)),
            Route::Seed(ACTIVE)
        );
        assert_eq!(
            route(Mode::Assistant, false, false, None),
            Route::Assistant(None)
        );
        assert_eq!(
            route(Mode::Assistant, false, false, Some(cold)),
            Route::Assistant(Some(cold))
        );
        assert_eq!(
            route(Mode::Assistant, false, false, Some(ACTIVE)),
            Route::Assistant(Some(ACTIVE))
        );
        for mode in [Mode::Plain, Mode::Seed, Mode::Assistant] {
            assert_eq!(route(mode, true, false, Some(ACTIVE)), Route::K0);
            assert_eq!(route(mode, false, true, Some(ACTIVE)), Route::K0);
            assert_eq!(Mode::from_code(mode.code()), Some(mode));
        }
        assert_eq!(Mode::from_code(3), None);
        assert!(!Mode::Plain.has_block() && Mode::Seed.has_block() && Mode::Assistant.has_block());
        assert!(!Mode::Seed.has_drafter() && Mode::Assistant.has_drafter());

        assert!(check_width(Route::K0, true, DraftTokens::Auto, Some(3), Some(4)).is_ok());
        for r in [Route::Seed(ACTIVE), Route::Assistant(None)] {
            assert!(check_width(r, true, DraftTokens::Auto, None, None).is_ok());
            assert!(check_width(r, true, DraftTokens::Auto, Some(15), Some(15)).is_ok());
            assert!(check_width(r, true, DraftTokens::Auto, Some(7), None).is_err());
            assert!(check_width(r, true, DraftTokens::Auto, None, Some(0)).is_err());
            assert!(check_width(r, true, DraftTokens::Auto, Some(15), Some(16)).is_err());
        }
    }

    #[test]
    fn staged_proposals_keep_the_anchor_and_report_changes_honestly() {
        let ids: [i32; BLOCK] = std::array::from_fn(|i| 10 + i as i32);
        assert_eq!(propose_checked(&ids, 10, false, |_| Ok(false)), Ok(ids));
        assert!(propose_checked(&ids, 11, false, |_| panic!("must not call")).is_err());
        let mut bad = ids;
        bad[4] = VOCAB as i32;
        assert!(propose_checked(&bad, 10, true, |_| panic!("must not call")).is_err());
        assert!(propose_checked(&ids, 10, false, |b| {
            b[1] = 99;
            Ok(true)
        })
        .is_err());
        assert!(propose_checked(&ids, 10, true, |b| {
            b[1] = 99;
            Ok(false)
        })
        .is_err());
        assert!(propose_checked(&ids, 10, true, |_| Ok(true)).is_err());
        assert!(propose_checked(&ids, 10, true, |b| {
            b[0] = 99;
            Ok(true)
        })
        .is_err());
        assert!(propose_checked(&ids, 10, true, |b| {
            b[1] = 99;
            Err("interrupted".into())
        })
        .is_err());
        let mut want = ids;
        want[1] = 99;
        assert_eq!(
            propose_checked(&ids, 10, true, |b| {
                b[1] = 99;
                Ok(true)
            }),
            Ok(want)
        );
        let stops = Stops {
            stop_on_eos: false,
            model: vec![1],
            extra: vec![2],
        };
        assert!(!stops.hit(1) && stops.hit(2) && !stops.hit(3));
    }

    #[test]
    fn a_capture_tap_observes_blocks_through_serve_tap() {
        let tap = Tap::new(None, None, 1, Default::default());
        let mut generated = vec![40];
        assert!(serve_tap(&tap, Call::Anchor, &[]).is_err());
        assert_eq!(serve_tap(&tap, Call::Anchor, &generated), Ok(None));
        let mut ids = [41; BLOCK];
        ids[0] = 40;
        assert_eq!(
            serve_tap(&tap, Call::Propose { ids, step: 0 }, &generated),
            Ok(Some(ids))
        );
        assert_eq!(tap.observed().frames, 1);
        // A block whose anchor is not the last verified token is refused.
        let mut stale = ids;
        stale[0] = 39;
        assert!(serve_tap(
            &tap,
            Call::Propose {
                ids: stale,
                step: 1
            },
            &generated
        )
        .is_err());
        generated.extend([41, 41, 77]);
        let commit = Call::Committed {
            emitted: 3,
            drafted: DRAFT_K,
            accepted: 2,
        };
        assert_eq!(serve_tap(&tap, commit, &generated), Ok(None));
        for bad in [
            Call::Committed {
                emitted: 0,
                drafted: DRAFT_K,
                accepted: 0,
            },
            Call::Committed {
                emitted: 4,
                drafted: DRAFT_K,
                accepted: 0,
            },
            Call::Committed {
                emitted: 17,
                drafted: DRAFT_K,
                accepted: 0,
            },
            Call::Committed {
                emitted: 2,
                drafted: 16,
                accepted: 0,
            },
            Call::Committed {
                emitted: 2,
                drafted: DRAFT_K,
                accepted: 3,
            },
            Call::SeedProgress {
                proposed: 16,
                accepted: 0,
            },
            Call::SeedProgress {
                proposed: 3,
                accepted: 4,
            },
        ] {
            assert!(serve_tap(&tap, bad, &generated).is_err(), "{bad:?}");
        }
        // The next block is anchored at the committed bonus token.
        let mut next = [5; BLOCK];
        next[0] = 77;
        assert_eq!(
            serve_tap(&tap, Call::Propose { ids: next, step: 1 }, &generated),
            Ok(Some(next))
        );
        // A capture tap holds no promoted seed.
        assert!(serve_tap(&tap, Call::SeedChain, &generated).is_err());
        assert_eq!(
            serve_tap(
                &tap,
                Call::SeedProgress {
                    proposed: 0,
                    accepted: 0
                },
                &generated
            ),
            Ok(None)
        );
    }

    #[test]
    fn a_seed_can_skip_then_verify_then_resume_plain_steps_without_reusing_rejected_kv() {
        /// The real tap, served as the request's thread would serve it.
        struct Real {
            tap: Tap,
            generated: Rc<RefCell<Vec<i32>>>,
        }
        impl Fusion for Real {
            fn call(&mut self, call: Call) -> std::result::Result<Option<[i32; BLOCK]>, String> {
                serve_tap(&self.tap, call, &self.generated.borrow())
            }
        }
        let prompt = [101u32, 102, 103, 104];
        let reference = Toy::reference(&prompt, 50);
        let first_pair = [reference[0] as u32, reference[1] as u32];
        for trained in [false, true] {
            let mut pre = Toy::new(&prompt[..3]);
            let first = pre.write(3, prompt[3]);
            let mut toy = Toy {
                kv: pre.kv,
                ..Toy::new(&[])
            };
            let generated: Rc<RefCell<Vec<i32>>> = Rc::default();
            let mut head = Real {
                tap: if trained {
                    Tap::test_seed(&[(&first_pair, reference[2] as u32)])
                } else {
                    Tap::untrained_seed()
                },
                generated: generated.clone(),
            };
            let pace = Pace::of(&head.tap);
            assert_eq!(
                route(Mode::Seed, false, false, Some(pace)),
                Route::Seed(pace)
            );
            let cancel = AtomicBool::new(false);
            let stops = Stops::default();
            let plan = Plan {
                source: Source::Seed,
                pace: Some(pace),
                prompt_len: prompt.len(),
                prompt_history: None,
                first,
                max_new: 50,
                most: usize::MAX,
                stops: &stops,
                cancel: &cancel,
            };
            let mut on_token = |t: i32| generated.borrow_mut().push(t);
            let out = decode(&mut toy, &mut head, &plan, &live(), 1.0, &mut on_token).unwrap();
            assert_eq!(out.generated, reference);
            assert_eq!(out.blocks, u64::from(trained));
            assert_eq!(out.drafted, out.blocks * WIDTH);
            assert_eq!(out.launches, toy.steps as u64 + out.blocks);
            assert_eq!(toy.drafts, 0);
            if trained {
                assert_eq!(toy.verifies[0].0, prompt.len() as u32 + 1);
                assert!(out.accepted >= 1);
            } else {
                assert_eq!(toy.steps, 49);
            }
        }
    }

    #[test]
    fn pace_round_trips_through_its_transport_twin() {
        for pace in [
            ACTIVE,
            CAPTURE,
            Pace {
                stride: 8,
                active: false,
                limit: 10_000,
            },
        ] {
            assert_eq!(Pace::of(&pace.twin()), pace);
        }
        // An active tap carries no capture budget.
        let twin = Pace {
            stride: 4,
            active: true,
            limit: 500,
        }
        .twin();
        assert_eq!(Pace::of(&twin).limit, 0);
        assert!(twin.due(3));
        assert!(CAPTURE.twin().due(0));
    }

    #[test]
    fn prompt_lookup_skips_drafter_and_matches_k0_on_repeating_suffix() {
        let prompt2: Vec<u32> = (100..130).collect();
        let first_tok = Toy::reference(&prompt2, 1)[0] as u32;
        let mut prompt: Vec<u32> = Vec::new();
        prompt.extend(100..108);
        prompt.push(first_tok);
        prompt.extend(300..320);
        prompt.extend(100..108);
        let mut pre = Toy::new(&prompt[..prompt.len() - 1]);
        let first = pre.write((prompt.len() - 1) as u32, *prompt.last().unwrap());
        // Place the exact `[100..108, first]` into `prompt_history` (same length as prompt):
        let mut history: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        history[8] = first as i32;
        let reference = Toy::reference(&prompt, 24);
        let mut toy = Toy {
            kv: pre.kv,
            ..Toy::new(&[])
        };
        let mut head = Head::new(&prompt, 0);
        let cancel = AtomicBool::new(false);
        let stops = Stops::default();
        let plan = Plan {
            source: Source::Assistant,
            pace: None,
            prompt_len: prompt.len(),
            prompt_history: Some(&history),
            first,
            max_new: 24,
            most: usize::MAX,
            stops: &stops,
            cancel: &cancel,
        };
        let mut emitted = Vec::new();
        let out = decode(&mut toy, &mut head, &plan, &live(), 1.0, &mut |t| {
            emitted.push(t)
        })
        .unwrap();
        assert_eq!(out.generated, reference);
        assert_eq!(emitted, reference);
        assert!(
            (toy.drafts as u64) < out.blocks,
            "expected prompt lookup to skip at least one draft call (drafts={}, blocks={})",
            toy.drafts,
            out.blocks
        );
    }
}

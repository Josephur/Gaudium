//! One request on the served load, from its prompt to its last token.
//!
//! One committed stream. Proposal rows may run ahead of the cursor, but
//! only the exact accepted prefix can reach the callback or the PLE history.
use super::super::super::{
    decode::{finish_capture, NotFinite, PickRejected},
    shortlist::{ShortlistRow, SHORTLIST_WIDTHS},
    wide_prompt,
};
use super::*;
use crate::engine::shared::worker_remote::{PickReply, Remote};
use crate::{
    core::budget::SequenceBudget,
    engine::{GenParams, GenReport},
    live_profile::{during, part, Phase},
};

mod lookup;
use crate::engine::{direct_close::reading, multi_card::{relay::Read, Together}};
#[derive(Debug, Clone, PartialEq, Eq)]
enum Proposal {
    Empty,
    Drafter(Vec<i32>),
    Lookup(lookup::LookupHit),
    // Only constructed after a full draft pass, so the scores are current.
    Competing(Vec<i32>, lookup::LookupHit),
}

use lookup::{StepOrigin, SuffixLookup};

// TODO(proof #1217): every scheduled verify block begins at the
// last committed anchor, fits the loaded lane, honors pinned k, and never
// invokes confidence::choose on a context-only lookup proposal.
fn prepare_step(
    k: usize,
    adaptive: bool,
    pos: usize,
    limit: usize,
    prompt_len: usize,
    generated: &[i32],
    proposal: Proposal,
    choose_width: impl FnOnce() -> Result<usize>,
) -> Result<(Vec<i32>, StepOrigin)> {
    let max = width_for_ctx(k, pos, limit);
    let anchor = *generated.last().ok_or("no verified anchor")?;
    if pos >= limit || prompt_len.checked_add(generated.len()) != Some(pos + 1) {
        return Err("invalid DFlash2 anchor or cursor".into());
    }
    if max == 1 {
        return Ok((vec![anchor], StepOrigin::Plain));
    }
    let use_hit = |hit: lookup::LookupHit| -> Result<_> {
        let t = hit.tokens.len();
        if t > max
            || !matches!(t, 2 | 4 | 8)
            || (!adaptive && t != max)
            || t > limit - pos
            || hit.tokens.first() != Some(&anchor)
            || hit
                .tokens
                .iter()
                .any(|&id| !(0..VOCAB as i32).contains(&id))
        {
            return Err("invalid Direct lookup proposal".into());
        }
        Ok((hit.tokens, StepOrigin::Lookup(hit.meta)))
    };
    let (mut tokens, alternative) = match proposal {
        Proposal::Lookup(hit) => return use_hit(hit),
        Proposal::Drafter(tokens) => (tokens, None),
        Proposal::Competing(tokens, hit) if adaptive => (tokens, Some(hit)),
        _ => return Err("invalid DFlash2 anchor or cursor".into()),
    };
    let t = if adaptive { choose_width()? } else { max };
    if t > max || !matches!(t, 1 | 2 | 4 | 8) {
        return Err("invalid scheduled verify width".into());
    }
    if t == 1 {
        return Ok((vec![anchor], StepOrigin::Plain));
    }
    if tokens.first() != Some(&anchor) || tokens.len() < t || tokens[..t].iter().any(|&id| !(0..VOCAB as i32).contains(&id)) {
        return Err("invalid DFlash2 anchor or cursor".into());
    }
    // A self-match may repeat a delimiter but change the value after it.
    // Prefer the model unless the match can extend its chosen horizon.
    if let Some(hit) = alternative.filter(|hit| hit.tokens.len() > t) {
        return use_hit(hit);
    }
    tokens.truncate(t);
    Ok((tokens, StepOrigin::Drafter))
}

fn eos(p: &GenParams, spec: &ModelSpec, id: i32) -> bool {
    p.stop_on_eos && (spec.eos_token_ids.contains(&id) || p.extra_eos_ids.contains(&id))
}

// TODO(proof #1217): ragged prompt suffixes consume only their valid
// prefix. The uncommitted tail and the replay checkpoint are replaced next step.
/// The next prompt tile from `pos`: a full tile of a committed wide width, or a block of several, while more
/// than that is left and the lane is `settled`, else the width the remaining length asks for, or
/// the widest loaded prompt width (`wide`) below it, or 8 rows.
///
/// `keep` is the next position whose state is to be kept. A tile before it is full, ends there
/// at the latest and starts on a multiple of its own rows (128 for the wider ones: they begin with an
/// even chunk of the recurrence, [`replay::chunk_step`]). Where the cursor is only 8-aligned, the
/// next multiple of 64 counts as such a position too: narrow tiles lead back to it, whatever is
/// kept. Rows of a picture are rows like any other ([`placed`]). A stop of a prompt that is read ahead
/// may lie at the prompt's end or behind it, where it stops nothing.
///
/// `edge` is the position up to which the tiles above 8 rows read the cache in place (0: none do). It
/// is a stop like `keep`: such a tile lies on one side of it.
// TODO(proof #1217): the tile width is 1, 2, 4, 8 or a member of `wide`, and never
// runs past `limit`. No tile of prompt rows crosses `edge`. A tile above 64 rows holds prompt rows only and never the prompt's last.
// No tile ends past `keep`, and a tile before `keep` holds prompt rows only. Whatever `keep` is
// and wherever on the grid the pass resumes, the same rows go to tiles above 8 rows.
pub(super) fn prompt_block(prompt: &[i32], pos: usize, limit: usize, wide: &[usize], settled: bool, keep: Option<usize>, edge: usize) -> Result<(Vec<i32>, usize)> {
    prompt_tile(prompt, pos, limit, wide, settled, keep, edge, None)
}

// TODO(proof #1217): padding never advances the draft cursor. Only a restored
// slice has a new starting position and contains exactly its width of real rows.
fn draft_rows(committed: usize, width: usize, restored: bool) -> usize {
    if restored { width } else { committed }
}

// TODO(proof #1217): never cross a requested cache, read-ahead or saved position.
fn uncached_end(reuse: crate::engine::shared::prefix_cache::Reuse, block: Option<usize>, left: usize) -> bool {
    reuse == crate::engine::shared::prefix_cache::Reuse::Not && block == Some(left)
}

// TODO(proof #1217): only the loaded block with a separate final readout can end
// the prompt above 64 rows. All earlier stops (kept states, alignment and edge) still apply.
#[allow(clippy::too_many_arguments)]
pub(super) fn prompt_tile(prompt: &[i32], pos: usize, limit: usize, wide: &[usize], settled: bool, keep: Option<usize>, edge: usize, final_block: Option<usize>) -> Result<(Vec<i32>, usize)> {
    if pos >= prompt.len() || prompt.len() > limit || !pos.is_multiple_of(8) || !wide.iter().all(|&w| matches!(w, 32 | 64) || wide_prompt::is_wide_rows(w as u64) || super::super::block::is_rows(w as u64)) {
        return Err("bad Direct prompt offset".into());
    }
    let left = prompt.len() - pos;
    if keep.is_some_and(|at| at <= pos || !at.is_multiple_of(8)) {
        return Err("bad Direct kept position".into());
    }
    let stops = [pos.next_multiple_of(64), edge].into_iter().filter(|&at| at > pos && at < prompt.len());
    if let Some(at) = keep.into_iter().filter(|&at| at < prompt.len()).chain(stops).min() {
        let starts = |t: usize| pos.is_multiple_of(t.min(128)) && (t <= 64 || settled);
        let t = wide.iter().copied().filter(|&t| pos + t <= at && starts(t)).max().unwrap_or(8);
        return Ok((prompt[pos..pos + t].to_vec(), t));
    }
    if let Some(&t) = wide.iter().filter(|&&t| t > 64 && (t < left || (t == left && final_block == Some(t))) && settled && pos.is_multiple_of(128)).max() {
        return Ok((prompt[pos..pos + t].to_vec(), t));
    }
    let want = replay::prompt_width(left);
    // (four steps of 8 rows take longer than one of 64: a load without the 32-row width pads that one)
    let want = if want == 32 && left > 24 && !wide.contains(&32) { 64 } else { want };
    let rows = if want <= 8 { want } else { wide.iter().copied().filter(|&w| w <= want).max().unwrap_or(8) };
    // Never pad past the last chunk.
    let rows = if rows > limit - pos && rows > 8 { 8 } else { rows };
    // (nor over the edge: a padded tile across it would read its rows as those behind it)
    let rows = if pos < edge && pos + rows > edge { 8 } else { rows };
    if pos.checked_add(rows).is_none_or(|end| end > limit) {
        return Err("Direct prompt tile exceeds context".into());
    }
    let n = left.min(rows);
    let mut block = prompt[pos..pos + n].to_vec();
    block.resize(rows, block[n - 1]);
    Ok((block, n))
}

/// Said before a request that has to clear the rows of earlier ones.
const CLEARED: &str = "[gaudium] Qwen4 Direct: the K/V rows are cleared, an earlier request did not end cleanly";

/// Whether the state behind a prompt block that ends at row `end` may be kept: a block that ends
/// on the load's grid of `tile` rows, not the prompt's `last` (that one may be padded), that a
/// loaded drafter reads as context (`drafted`; a request at K=0 leaves the drafter's state
/// behind).
fn keeps_position(end: usize, tile: usize, last: bool, drafted: bool) -> bool {
    end.is_multiple_of(tile) && !last && drafted
}

/// Action to take on a cancelled block whose target step has already drained `from..committed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CancelBlock {
    /// Leave the lane at `from` and skip drafter/settle/drained; stop without copying live state.
    DropBlock,
    /// Target rows `from..committed` are unpadded and already drained within `begin_prompt`:
    /// advance only the CPU cursor and drop any skipped planned captures so already-held
    /// authorized positions at or inside `from..committed` survive without launching the drafter,
    /// settle, lane stamp or snapshot copy.
    RetainBlock,
    /// A planned or stop snapshot will actually be written at `committed`: run drafter catchup,
    /// advance, settle, drain captures and allow stop capture.
    CaptureBlock,
}

// TODO(proof #1217): drafter catchup, settle and lane-record stamp run on a cancelled
// block only when `committed` will write a planned or stop snapshot; `RetainBlock` advances the
// drained cursor only across unpadded blocks within `begin_prompt` without launching device work,
// and drops any uncopied planned captures in the block via `drained(..., false)`.
fn cancel_block_action(
    eligible: bool,
    term_requested: bool,
    unpadded: bool,
    in_begin: bool,
    has_planned_capture: bool,
    stop_plan: crate::engine::shared::prefix_cache::StopPlan,
) -> CancelBlock {
    use crate::engine::shared::prefix_cache::StopPlan;
    if eligible && !term_requested && (has_planned_capture || stop_plan == StopPlan::CopyNew) {
        CancelBlock::CaptureBlock
    } else if unpadded && in_begin {
        CancelBlock::RetainBlock
    } else {
        CancelBlock::DropBlock
    }
}

// The one-row replay form consumes the previous verify checkpoint even at
// the final positions of a full context. Do not transition to the plain kernel.
fn width_for_ctx(k: usize, pos: usize, limit: usize) -> usize {
    if pos.checked_add(k).is_some_and(|end| end < limit) {
        k + 1
    } else {
        1
    }
}

// TODO(proof #1217): select the final real input row of a
// padded prompt, then only row zero of the plain replay continuation.
pub(super) fn logits_row(logits: Span, t: usize, row: usize) -> Result<Span> {
    let bytes = 2 * VOCAB as u64;
    if !WIDTHS.contains(&(t as u64)) || row >= t || logits.bytes() != bytes * t as u64 {
        return Err("invalid Direct logits plane".into());
    }
    Ok(logits.subspan(row as u64 * bytes, bytes)?)
}

/// The scores of a finished row are not finite: its request ends alone, and its rows are cleared before
/// the next prompt ([`super::old_rows`]).
fn not_finite(rows: &mut old_rows::OldRows) -> Box<dyn std::error::Error> {
    rows.failed();
    NotFinite.into()
}

impl Reply {
    pub(super) fn replace(&mut self, row: usize, id: i32) {
        self.repicked |= self.tokens[row] != id;
        self.tokens[row] = id;
    }

    // TODO(proof #1217): request exactly one choice per commit.
    // Row i+1 is valid only if the chosen token for row i matches its input.
    // Stop before reading another row on a mismatch, EOS, budget or cancel.
    fn verify(
        &mut self,
        block: &[i32],
        mut choose: impl FnMut(usize, i32) -> Result<Option<(i32, bool)>>,
    ) -> Result<usize> {
        if self.tokens.len() != block.len()
            || self.count == 0
            || self.count > block.len()
            || self.tokens[..self.count - 1] != block[1..self.count]
        {
            return Err("invalid DFlash2 verify prefix".into());
        }
        let mut n = 0;
        for i in 0..block.len() {
            let Some((id, stop)) = choose(i, self.tokens[i])? else {
                break;
            };
            self.replace(i, id);
            n += 1;
            if stop || block.get(n) != Some(&id) {
                break;
            }
        }
        self.count = n;
        Ok(n)
    }
}

/// The pick behind the prompt is the request's first token, unless it was cancelled meanwhile. A pick the
/// host has made is `owed` a block all the same. Whether the request goes on with it.
// TODO(proof #1217): a successful host ROW needs one matching BLOCK before DONE, even if shutdown
// intervenes. A local draw or a greedy worker has no pending host pick.
fn take_first(report: &mut GenReport, budget: &mut SequenceBudget, id: i32, [stopping, owed, ends]: [bool; 3]) -> bool {
    if stopping && !owed {
        report.stopped_by_cancel = true;
        return false;
    }
    report.generated_tokens.push(id);
    report.stopped_by_eos = ends;
    budget.record_emitted(1);
    true
}

/// Takes the pick of the next row of a verify step, which is told at once. None: the request was cancelled,
/// and nothing is picked. The flag: the request ends with it.
// TODO(proof #1217): behind a cancel no row is picked, written or told.
fn take_row(
    report: &mut GenReport,
    budget: &mut SequenceBudget,
    cancelled: impl Fn() -> bool,
    ends: impl Fn(i32) -> bool,
    pick: impl FnOnce() -> Result<i32>,
    tell: impl FnOnce(i32) -> Result<()>,
) -> Result<Option<(i32, bool)>> {
    if cancelled() {
        report.stopped_by_cancel = true;
        return Ok(None);
    }
    let id = pick()?;
    report.generated_tokens.push(id);
    budget.record_emitted(1);
    tell(id)?;
    report.stopped_by_eos = ends(id);
    Ok(Some((id, report.stopped_by_eos || budget.is_exhausted())))
}

// The process that owns the request owns its random draws. The standalone
// runner uses the same input-position key as the K=0 reader and HTTP worker.
struct Readout<'a> {
    remote: Option<&'a Remote>,
    local: Option<(crate::engine::qwen4::pick::Picker, &'a GenParams)>,
    position: u64,
    /// Tokens a local request has emitted, and what it read off their rows.
    emitted: usize,
    forks: Vec<crate::engine::shared::fork_record::ForkRecord>,
    checked: u64,
}

impl<'a> Readout<'a> {
    fn new(remote: Option<&'a Remote>, p: &'a GenParams, prompt: usize) -> Self {
        Self {
            remote: remote.filter(|host| host.needs_row()),
            // (penalties, logit_bias and a grammar are applied by the host's pick, at K=0)
            local: (remote.is_none()
                && (p.temperature > 0. || p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some() || p.sample_check))
            .then(|| (crate::engine::qwen4::pick::Picker::begin(p, prompt), p)),
            position: prompt.saturating_sub(1) as u64,
            emitted: 0,
            forks: Vec::new(),
            checked: 0,
        }
    }

    fn needs_row(&self) -> bool {
        self.remote.is_some() || self.local.is_some()
    }

    // TODO(proof #1217): the sampler advances exactly once per
    // emitted token, including a sampled mismatch that ends the draft block.
    fn choose(&mut self, predicted: i32, scores: &mut [u16]) -> Result<i32> {
        let token = if let Some(host) = self.remote {
            host.pick(predicted, scores)?
                .ok_or_else(|| PickRejected("host rejected Direct row".into()))?
        } else if let Some((picker, params)) = self.local.as_mut() {
            if params.sample_check {
                let top = scores.iter().enumerate().fold(0, |top, (i, &v)| {
                    if crate::fp8::bf16_to_f32(v) > crate::fp8::bf16_to_f32(scores[top]) { i } else { top }
                });
                self.checked += 1;
                if top as i32 != predicted {
                    return Err(format!("direct argmax disagrees at row {}: card {predicted}, host {top}", self.emitted).into());
                }
            }
            let id = if params.temperature > 0. || params.host_picked() {
                picker.pick(params, scores, self.position).map_err(PickRejected)?
            } else {
                predicted
            };
            // (a reference token replaces the pick, and the row scores the token that is kept;
            // --sample-check prints the top of each forced row)
            let trace = params.sample_check && params.force_tokens.as_ref().is_some_and(|f| self.emitted < f.len());
            let id = crate::engine::qwen4::record_pick(
                params, VOCAB as u64, self.emitted, id, Some(&*scores), &mut self.forks, trace,
            );
            self.position += 1;
            self.emitted += 1;
            id
        } else {
            predicted
        };
        if !(0..VOCAB as i32).contains(&token) {
            return Err("bad host pick".into());
        }
        Ok(token)
    }
}

impl Session<'_, '_> {
    fn extract_shortlists(
        &mut self,
        remote: Option<&Remote>,
        t: usize,
    ) -> Result<Option<Vec<ShortlistRow>>> {
        if !remote.is_some_and(Remote::wants_shortlist) || !SHORTLIST_WIDTHS.contains(&(t as u64)) {
            return Ok(None);
        }
        let Some(sl_dev) = &self.shortlist else {
            return Ok(None);
        };
        Ok(Some(sl_dev.extract(self.s, self.lease, t as u64)?))
    }

    fn pick(
        &mut self,
        reader: &mut Readout<'_>,
        predicted: i32,
        t: usize,
        odd: bool,
        row: usize,
        shortlist: Option<&ShortlistRow>,
    ) -> Result<i32> {
        // TODO(proof #1217): no token is picked from scores that are not finite.
        if self.not_finite.contains(&row) {
            return Err(not_finite(&mut self.old_rows));
        }
        if !reader.needs_row() {
            return Ok(predicted);
        }
        // The compact top-64 readout answers the host's draw when it can prove the draw exact;
        // otherwise the host asks for the full row below (`NeedRow`).
        if let (Some(host), Some(sl)) = (reader.remote.filter(|h| h.wants_shortlist()), shortlist) {
            if sl.nonfinite {
                return Err(not_finite(&mut self.old_rows));
            }
            match host.pick_shortlist(predicted, sl)? {
                PickReply::Token(token) => {
                    if !(0..VOCAB as i32).contains(&token) {
                        return Err("bad host pick".into());
                    }
                    return Ok(token);
                }
                PickReply::Rejected => {
                    return Err(PickRejected("host rejected Direct row".into()).into());
                }
                PickReply::NeedRow => {}
            }
        }
        self.lease.verify()?;
        let p = self
            .pairs
            .iter()
            .find(|p| p.plan.rows == t as u64)
            .ok_or("missing readout width")?;
        let logits = logits_row(p.bindings.tensor("logits", odd)?, t, row)?;
        let bytes = self.buf.read(self.s, logits)?;
        super::super::super::finite(&[&bytes]).map_err(|_| not_finite(&mut self.old_rows))?;
        let mut scores: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        reader.choose(predicted, &mut scores)
    }
}

impl Resident<'_, '_> {
    /// Run one request. A request that fails forgets the kept prompt positions: its rows and
    /// slots may be partly written.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn generate(
        &mut self,
        prompt: &[i32],
        images: &[crate::vision::PreparedImage],
        params: &GenParams,
        k: usize,
        adaptive: bool,
        budget: SequenceBudget,
        remote: Option<&Remote>,
        taps: Option<&mut Taps>,
        host_rows: Option<&mut crate::engine::insight::direct::host_rows::HostRows>,
        capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
        mut steer_readout: Option<&mut crate::engine::direct_steer::SteerReadout>,
        cancelled: impl Fn() -> bool + Sync,
        token: impl FnMut(i32) -> std::result::Result<(), String>,
    ) -> Result<GenReport> {
        // (`None` for the standalone run of one card)
        let own = self.session.rotate.as_ref().filter(|_| remote.is_none() && images.is_empty()).map(|r| r.standalone());
        let together = params.together.or(own);
        if let Some(r) = self.session.rotate.as_ref().filter(|_| together.is_some()) {
            r.asked();
        }
        let done = if let Some(capture) = capture {
            capture.begin(prompt);
            let done = self.run::<true>(prompt, images, together, params, k, adaptive, budget, remote, taps, host_rows, Some(capture), steer_readout.as_deref_mut(), cancelled, token);
            finish_capture(capture, &done);
            done
        } else {
            self.run::<false>(prompt, images, together, params, k, adaptive, budget, remote, taps, host_rows, None, steer_readout.as_deref_mut(), cancelled, token)
        };
        if let Some(ro) = steer_readout {
            ro.end(0);
        }
        if let Some(r) = self.session.rotate.as_ref().filter(|_| together.is_some()) {
            r.over();
        }
        // (a pick the host rejected is no fault of the card; behind scores that are not finite the rows are)
        if done.as_ref().is_err_and(|e| !e.is::<PickRejected>()) {
            self.session.old_rows.failed();
        }
        if self.session.old_rows.bad() {
            self.kept.spoiled();
        } else if done.is_err() {
            self.kept.failed();
        }
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn run<const CAPTURE: bool>(
        &mut self,
        prompt: &[i32],
        images: &[crate::vision::PreparedImage],
        together: Option<Together>,
        params: &GenParams,
        k: usize,
        adaptive: bool,
        mut budget: SequenceBudget,
        remote: Option<&Remote>,
        mut taps: Option<&mut Taps>,
        mut host_rows: Option<&mut crate::engine::insight::direct::host_rows::HostRows>,
        mut capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
        mut steer_readout: Option<&mut crate::engine::direct_steer::SteerReadout>,
        cancelled: impl Fn() -> bool + Sync,
        mut token: impl FnMut(i32) -> std::result::Result<(), String>,
    ) -> Result<GenReport> {
        let s = &mut self.session;
        let mut reader = Readout::new(remote, params, prompt.len());
        let host = reader.needs_row();
        let flash = match &self.draft {
            Proposer::Flash(device) => Some(device.as_ref()),
            Proposer::Seed(_) | Proposer::Lanes(_) => None,
        };
        let fusion = params.dfusion.as_ref();
        let k = if flash.is_none() && !fusion.is_some_and(|tap| tap.active) { 0 } else { k };
        let wide: Vec<usize> = s.pairs.iter().map(|p| p.plan.rows as usize).filter(|&t| t > 8).chain(s.block.as_ref().map(|b| b.rows)).collect();
        // Only a Flash device stages the context-only programs. DFusion owns its proposals.
        let lookup_min = (k > 0 && flash.is_some() && fusion.is_none())
            .then(crate::engine::shared::spec::lookup::prompt_lookup_min).flatten();
        let use_lookup = lookup_min.is_some();
        let final_block = s.block.as_ref().filter(|b| {
            b.has_readout() && images.is_empty() && together.is_none() && fusion.is_none()
        }).map(|b| b.rows);
        let format = s.pairs[0].plan.weight_format();
        let mut report = GenReport {
            prompt_tokens: prompt.len(),
            method: if k == 0 {
                if host {
                    format!("K=0 {format} Direct-SCAL host readout")
                } else {
                    format!("K=0 {format} Direct-SCAL greedy")
                }
            } else {
                let mode = if host { "sampled" } else { "greedy" };
                let widths = if adaptive {
                    "1,3,7".to_owned()
                } else {
                    k.to_string()
                };
                let source = if use_lookup { "dflash2+lookup" } else if flash.is_some() { "dflash2" } else { "dfusion" };
                format!("{source} K={widths} {format} Direct-SCAL {mode}")
            },
            ..GenReport::default()
        };
        s.live
            .begin_request(prompt.len() as u64, &report.method, "");
        let start = Instant::now();
        if cancelled() {
            report.stopped_by_cancel = true;
            return Ok(report);
        }
        let image_ids = match &self.vision {
            Some(tower) => tower.image_ids(prompt, images)?,
            None if images.is_empty() => Vec::new(),
            None => return Err(PickRejected("Direct vision is disabled".into()).into()),
        };
        if s.steer.is_none() && params.steer.is_some() {
            return Err(PickRejected(format!(
                "{}: this engine was loaded without a steering patch",
                crate::nic::options::STEER_FLAG
            ))
            .into());
        }
        let steer_plan = s.steer.as_ref().map(|st| st.plan.clone());
        let mut active_dose = 0.0f32;
        let mut active_mode = crate::engine::direct_steer::WIRE_MODE_OFF;
        let mut auto_probe: Option<(Option<usize>, usize)> = None;
        let mut steer_tainted = false;
        let mut steer_local_verdict: Option<bool> = None;
        if let Some(st) = s.steer.as_ref() {
            if let Some(r) = remote {
                if let Some((reading, vrow)) = r.take_steer_auto() {
                    if vrow >= prompt.len() {
                        return Err("auto steering verdict row out of range".into());
                    }
                    auto_probe = Some((reading, vrow));
                    active_dose = 0.0;
                    active_mode = crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED;
                } else {
                    active_dose = f32::from_bits(r.steer_dose_cell().load(std::sync::atomic::Ordering::Acquire));
                    active_mode = r.steer_mode_cell().load(std::sync::atomic::Ordering::Acquire);
                }
            } else {
                let resolved = crate::engine::direct_steer::resolve_start(
                    &st.plan.steering,
                    params.steer.as_ref(),
                    prompt,
                )
                .map_err(PickRejected)?;
                steer_local_verdict = resolved.prior_verdict;
                active_mode = resolved.mode;
                match resolved.start {
                    crate::engine::direct_steer::SteerStart::Fixed(d) => active_dose = d,
                    crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                        if verdict_row >= prompt.len() {
                            return Err("auto steering verdict row out of range".into());
                        }
                        auto_probe = Some((reading, verdict_row));
                        active_dose = 0.0;
                    }
                }
            }
            if let Some(ro) = steer_readout.as_deref_mut() {
                ro.begin(0, params.insight.clone(), active_mode, active_dose);
            }
        }
        let build_marks = |dose: f32| -> Vec<crate::engine::shared::prefix_cache::ImageId> {
            let Some(plan) = steer_plan.as_ref() else {
                return image_ids.clone();
            };
            let mut out = Vec::with_capacity(image_ids.len() + 1);
            if let Some(mark) = crate::engine::direct_steer::fixed_dose_mark(plan, dose) {
                out.push(mark);
            }
            out.extend_from_slice(&image_ids);
            out
        };
        let read_live_steer = |st: &SteerDevice, cur_dose: f32, cur_mode: u8, local_verdict: Option<bool>| -> (bool, f32, u8) {
            if let Some(r) = remote {
                let ov = r.steer_live_overridden();
                let d = f32::from_bits(r.steer_dose_cell().load(std::sync::atomic::Ordering::Acquire));
                let m = r.steer_mode_cell().load(std::sync::atomic::Ordering::Acquire);
                return (ov, if ov { d } else { cur_dose }, if ov { m } else { cur_mode });
            }
            if params.steer.as_ref().is_some_and(|req| req.ask.is_some()) {
                return (false, cur_dose, cur_mode);
            }
            let d = crate::engine::direct_steer::resolve_live_dose(&st.plan.steering, local_verdict);
            let m = crate::engine::direct_steer::wire_mode_live(&st.plan.steering, local_verdict);
            (d.to_bits() != cur_dose.to_bits() || m != cur_mode, d, m)
        };
        // From here on the request ends the kept positions' table: finished, stopped or failed.
        let kept = &mut self.kept;
        // (every launch waits for the card, and a readout beside one reads rows of its own, so nothing
        // of an earlier request works in the workspace of the steps or is still to be read there)
        s.room.request()?;
        s.soil();
        // a loaded drafter reads the prompt too, so a later request can take the state behind it
        let primed = flash.is_none() || k > 0;
        let single = cfg!(feature = "q4-direct-single") && adaptive && !host && use_lookup;
        // (a prompt read again under another dose keeps them)
        let mut pictures = None;
        let mut hits = vec![0u64; k];
        let mut attempts = vec![0u64; k];
        let propose_next = |s: &mut Session<'_, '_>,
                            lane: &Lane,
                            r: &Reply,
                            n: usize,
                            prime: bool,
                            anchor: i32,
                            next_pos: usize,
                            remaining: u64,
                            lookup: &mut Option<SuffixLookup>|
         -> Result<Proposal> {
            let Some(draft) = flash else { return Ok(Proposal::Empty); };
            if single && remaining == 1 {
                // Only the target's next token can be emitted. There is no
                // subsequent proposal that could read the draft KV.
                return Ok(Proposal::Empty);
            }
            if let Some(index) = lookup {
                if let Some(hit) =
                    index.propose_block(anchor, next_pos, k, adaptive, remaining, |id| {
                        eos(params, self.spec, id)
                    })?
                {
                    if single && hit.meta.match_end + hit.tokens.len() > prompt.len() {
                        let draft = draft.propose(s, lane, r, n, prime, false)?;
                        return Ok(Proposal::Competing(draft, hit));
                    }
                    // Refresh the drafter KV from committed rows. A lookup hit
                    // supplies its own width and never reads the stale scores.
                    draft.propose(s, lane, r, n, prime, true)?;
                    return Ok(Proposal::Lookup(hit));
                }
            }
            Ok(Proposal::Drafter(
                draft.propose(s, lane, r, n, prime, false)?,
            ))
        };
        let near = s.near;
        let mut lane;
        let mut lookup = None;
        let mut pending_proposal;
        'prompt_pass: loop {
            if let Some(st) = s.steer.as_mut() {
                st.set_dose(s.s, s.lease, active_dose)?;
            }
            let ids = build_marks(active_dose);
            let probe_prefix_only = auto_probe.is_some_and(|(_, vrow)| vrow + 1 < prompt.len());
            let begin_prompt = match auto_probe {
                Some((_, vrow)) if probe_prefix_only => &prompt[..=vrow],
                _ => prompt,
            };
            // Allow prefix reuse up to `vrow` even when `back > 0` (`probe_prefix_only`): passing
            // `&prompt[..=vrow]` guarantees `plan.resume <= vrow`, so reuse never skips `vrow`.
            // (cards that read together all start at the first row)
            let begin_wanted = if together.is_some() { params.reuse().afresh() } else { params.reuse() }.only_if(!steer_tainted);
            // TODO(proof #1217): no prompt starts from its first row while the rows are `unsure`, and
            // none is cleared that is still to go to host memory.
            s.old_rows.begin();
            if s.old_rows.bad() {
                eprintln!("{CLEARED}");
                self.draft.clear_rows(s)?;
            }
            let (plan, restored) = kept.begin(s, begin_prompt, &ids, begin_wanted)?;
            lane = match restored {
                Some(lane) => lane,
                None => {
                    if s.old_rows.unsure() {
                        kept.before_step(s, usize::MAX)?;
                        eprintln!("{CLEARED}");
                        self.draft.clear_rows(s)?;
                    }
                    self.draft.fresh(s)?
                }
            };
            let edge = s.in_place;
            lane.edge = edge;
            let resume = lane.pos;
            if plan.resume != resume as u64 {
                return Err("a Direct prefix resume left the lane elsewhere".into());
            }
            report.reused_tokens = plan.resume;
            report.prefix_common = plan.lcp.max(plan.resume);
            if resume > 0 {
                s.live.set_cached(plan.resume);
            }
            if let Some(tap) = taps.as_deref_mut() {
                tap.begin(s, prompt.len(), params, kept.in_place(plan.resume))?;
            }
            let progress = |n: usize| -> Result<bool> {
                Ok(if let Some(r) = remote {
                    r.prompt_progress(n as u64, resume as u64)?
                } else {
                    false
                })
            };
            if cancelled() || progress(resume)? {
                if steer_tainted {
                    kept.spoiled();
                } else {
                    kept.stopped(s, prompt, &ids, &mut lane, !probe_prefix_only)?;
                }
                report.stopped_by_cancel = true;
                return Ok(report);
            }
            if let Some(vision) = self.vision.as_mut().filter(|_| !images.is_empty() && pictures.is_none()) {
                pictures = vision.begin(s, self.spec, prompt, images, &cancelled)?;
                if pictures.is_none() {
                    if steer_tainted {
                        kept.spoiled();
                    } else {
                        kept.stopped(s, prompt, &ids, &mut lane, !probe_prefix_only)?;
                    }
                    report.stopped_by_cancel = true;
                    return Ok(report);
                }
            }
            lane.pictures.clone_from(&pictures);
            // the device state is one a later request can go on from
            let mut consistent = !steer_tainted && !probe_prefix_only;
            pending_proposal = Proposal::Empty;
            let mut together = together;
            while lane.pos < prompt.len() {
                if cancelled() {
                    if steer_tainted {
                        kept.spoiled();
                    } else {
                        kept.stopped(s, prompt, &ids, &mut lane, consistent)?;
                    }
                    report.stopped_by_cancel = true;
                    return Ok(report);
                }
                // Check live steering update before launching the next prompt tile.
                if let Some(st) = s.steer.as_mut() {
                    let (ov, next_dose, next_mode) = read_live_steer(st, active_dose, active_mode, steer_local_verdict);
                    if ov {
                        auto_probe = None;
                        if next_dose.to_bits() != active_dose.to_bits() {
                            st.set_dose(s.s, s.lease, next_dose)?;
                            active_dose = next_dose;
                            steer_tainted = true;
                            consistent = false;
                        }
                        if next_mode != active_mode {
                            active_mode = next_mode;
                        }
                        if let Some(ro) = steer_readout.as_deref_mut() {
                            ro.note_live(0, active_mode, active_dose);
                        }
                    }
                }
                let (from, limit) = (lane.pos, lane.limit);
                let block = |from: usize, settled: bool| {
                    // Even cache_prompt=false plans may nominate positions. The final block
                    // can pass those slots only when no later request may reuse the rows.
                    // Snapshots::drained drops every skipped slot, including on a draft hit.
                    let cold_end = uncached_end(begin_wanted, final_block, prompt.len() - from);
                    let keep = if primed && !steer_tainted && !cold_end { kept.next(&plan, from) } else { None };
                    // (a load without the programs that read in place gives those rows to the narrow steps,
                    // which add the same numbers in the same order)
                    let wide = if from < edge && !near { &[][..] } else { &wide };
                    prompt_tile(prompt, from, limit, wide, settled, keep, edge, final_block)
                };
                if let Some(who) = together.take() {
                    // the whole blocks from here on, which every card counts alike: whatever it keeps
                    let rows = s.rotate.as_ref().map_or(0, |r| r.rows());
                    let whole = |at: usize| prompt_block(prompt, at, limit, &wide, true, None, edge).map(|(tile, _)| at < prompt.len() && tile.len() == rows);
                    let mut end = from;
                    while s.rotate.is_some() && lane.settled() && (from >= edge || near) && whole(end)? {
                        end += rows;
                    }
                    let read = if end - from >= 2 * rows && rows > 0 {
                        s.read_together(&mut lane, &prompt[from..end], flash.filter(|_| k > 0), who, &cancelled, &progress).map_err(|e| reading(end, e))?
                    } else if who.goes_on {
                        Read::Alone
                    } else {
                        Read::Elsewhere
                    };
                    match read {
                        Read::Alone => {}
                        Read::Elsewhere => {
                            kept.spoiled();
                            // (nobody has read the scores of its last block. Now no card waits for this)
                            kept.before_step(s, usize::MAX)?;
                            self.draft.clear_rows(s)?;
                            report.stopped_by_cancel = true;
                            return Ok(report);
                        }
                        Read::Here(rows) => {
                            let end = from + rows;
                            s.live.prefill_progress(end as u64);
                            consistent = keeps_position(end, kept.tile(), false, primed);
                            kept.drained(s, &plan, from, &mut lane, consistent)?;
                            continue;
                        }
                    }
                }
                let (input, n) = block(from, lane.settled())?;
                let last = lane.pos + n == prompt.len();
                // The tile this one leads to when it settles the lane. Another one reads its own rows.
                let next = if last { None } else { block(from + n, true).ok().map(|(tile, _)| tile) };
                let mut r = if s.block.as_ref().is_some_and(|b| b.rows == input.len()) {
                    match s.read_block(&lane, &input, next, &cancelled).map_err(|e| reading(from + n, e))? {
                        Some(r) => r,
                        None => {
                            if steer_tainted {
                                kept.spoiled();
                            } else {
                                kept.stopped(s, prompt, &ids, &mut lane, consistent)?;
                            }
                            report.stopped_by_cancel = true;
                            return Ok(report);
                        }
                    }
                } else {
                    s.step_with(&mut lane, &input, Some(n), next).map_err(|e| reading(from + n, e))?
                };
                let readout = last && final_block == Some(input.len());
                let draft_tail = flash.filter(|_| readout && k > 0)
                    .map(|draft| draft.before_readout(s, &lane, &r)).transpose()
                    .map_err(|e| reading(from + n, e))?;
                if readout {
                    s.finish_block(&lane, &mut r).map_err(|e| reading(from + n, e))?;
                }
                let committed = lane.pos + n;
                s.live.prefill_progress(committed as u64);
                // Evaluate Mode::Auto prompt verdict BEFORE PREFILL_PROGRESS ACK and BEFORE any
                // token pick so: (a) an armed verdict resets parent progress cleanly via
                // STEER_VERDICT before Pass 1 restarts from row 0, and (b) no live dose update
                // can interleave between the drained probe tile and the verdict decision.
                if let Some((reading, vrow)) = auto_probe {
                    if vrow >= from && vrow < committed {
                        if cancelled() {
                            if steer_tainted {
                                kept.spoiled();
                            } else {
                                kept.stopped(s, prompt, &ids, &mut lane, consistent)?;
                            }
                            report.stopped_by_cancel = true;
                            return Ok(report);
                        }
                        let st = s.steer.as_ref().ok_or("auto steering without device state")?;
                        let verdict = st.eval_auto(s.s, s.lease, reading, vrow - from)?;
                        if let Some(ro) = steer_readout.as_deref_mut() {
                            ro.note_prompt_verdict(0, &verdict);
                        }
                        steer_local_verdict = Some(verdict.armed);
                        auto_probe = None;
                        if let Some(r) = remote {
                            r.steer_verdict(verdict)?;
                        } else {
                            crate::engine::direct_steer::record_prompt_verdict(
                                &st.plan.steering,
                                params.steer.as_ref(),
                                params.insight.as_ref(),
                                verdict,
                            );
                        }
                        // Only a served worker can receive an asynchronous live POST /gaudium/patch
                        // override; a local CLI run has no live override and must not taint its own
                        // armed replay.
                        let live_override = remote.and_then(|r| {
                            r.steer_live_overridden().then(|| {
                                f32::from_bits(r.steer_dose_cell().load(std::sync::atomic::Ordering::Acquire))
                            })
                        });
                        if let Some(live_dose) = live_override {
                            if live_dose.to_bits() != active_dose.to_bits() {
                                kept.spoiled();
                                steer_tainted = true;
                                active_dose = live_dose;
                                continue 'prompt_pass;
                            }
                        } else if verdict.armed && verdict.dose != 0.0 {
                            kept.stopped(s, prompt, &ids, &mut lane, false)?;
                            active_dose = verdict.dose;
                            continue 'prompt_pass;
                        }
                    }
                }
                // Check cancellation / PREFILL ACK right after the tile drains (and after any
                // auto verdict on this tile). Any live dose update piggybacked on the ACK arrives
                // here, BEFORE the next tile or decode step.
                let ack_cancel = cancelled() || progress(committed)?;
                if let Some(st) = s.steer.as_mut() {
                    let (ov, next_dose, next_mode) = read_live_steer(st, active_dose, active_mode, steer_local_verdict);
                    if ov {
                        auto_probe = None;
                        if next_dose.to_bits() != active_dose.to_bits() {
                            st.set_dose(s.s, s.lease, next_dose)?;
                            active_dose = next_dose;
                            steer_tainted = true;
                        }
                        if next_mode != active_mode {
                            active_mode = next_mode;
                        }
                        if let Some(ro) = steer_readout.as_deref_mut() {
                            ro.note_live(0, active_mode, active_dose);
                        }
                    }
                }
                // TODO(proof #1217): a position is kept only behind a full block that is not
                // the prompt's last, lies within `begin_prompt`, and that the loaded drafter reads
                // too, and never behind mixed doses.
                let eligible = !steer_tainted
                    && committed <= begin_prompt.len()
                    && keeps_position(committed, kept.tile(), last, primed);
                if ack_cancel {
                    if steer_tainted {
                        kept.spoiled();
                    } else {
                        // The target has run and drained this block. Prepare drafter/settle/stamp
                        // only when a planned or stop snapshot will actually be written at
                        // `committed`; otherwise advance the drained cursor across unpadded blocks
                        // within `begin_prompt` without launching extra device work so already-held
                        // authorized positions at or inside `from..committed` survive.
                        let has_planned = kept.has_planned_capture(&plan, from, committed);
                        let action = cancel_block_action(
                            eligible,
                            crate::signals::term_requested(),
                            n == input.len(),
                            committed <= begin_prompt.len(),
                            has_planned,
                            kept.stop_plan(committed),
                        );
                        match action {
                            CancelBlock::CaptureBlock => {
                                if let Some(draft) = flash {
                                    draft.propose(s, &lane, &r, n, true, true)?;
                                }
                                lane.advance(&input, n)?;
                                s.settle(&mut lane, input.len())?;
                                kept.drained(s, &plan, from, &mut lane, true)?;
                            }
                            CancelBlock::RetainBlock => {
                                lane.advance(&input, n)?;
                                kept.drained(s, &plan, from, &mut lane, false)?;
                            }
                            CancelBlock::DropBlock => {}
                        }
                        kept.stopped(s, prompt, &ids, &mut lane, action == CancelBlock::CaptureBlock)?;
                    }
                    report.stopped_by_cancel = true;
                    return Ok(report);
                }
                let anchor = if last && !budget.is_exhausted() {
                    let (width, row) = if readout { (1, 0) } else { (input.len(), n - 1) };
                    let block_shortlists = s.extract_shortlists(reader.remote, width)?;
                    let sl = block_shortlists.as_deref().map(|v| &v[row]);
                    s.pick(&mut reader, r.tokens[n - 1], width, lane.odd, row, sl)?
                } else {
                    r.tokens[n - 1]
                };
                r.replace(n - 1, anchor);
                if last && !budget.is_exhausted() {
                    // Index the actual prompt once, including a restored prefix, after its final
                    // real row commits. Never index padded tiles or an abandoned steering pass.
                    if let Some(minimum) = lookup_min {
                        let mut index = SuffixLookup::from_prompt(
                            host, lane.limit, minimum, prompt, &image_ids, &params.lookup_extra_tokens,
                        )?;
                        index.push_committed(&[anchor])?;
                        lookup = Some(index);
                    }
                }
                if let Some(draft) = flash.filter(|_| k > 0
                    && (!last
                        || (budget.remaining() > 1
                            && !eos(params, self.spec, anchor)
                            && width_for_ctx(k, committed, lane.limit) > 1
                            && !cancelled())))
                {
                    if !last {
                        draft.propose(s, &lane, &r, n, true, true)?;
                    } else {
                        let tail = draft_tail.map(|rows| rows.restore(s, &lane, &mut r)).transpose()?;
                        let rows = draft_rows(n, r.tokens.len(), tail.is_some());
                        pending_proposal = propose_next(s, tail.as_ref().unwrap_or(&lane), &r, rows, true,
                            anchor, committed, budget.remaining() - 1, &mut lookup)?;
                    }
                }
                lane.advance(&input, n)?;
                if !last || readout {
                    s.settle(&mut lane, input.len())?;
                    // The target has settled in slot zero. Adaptive drafting reads the
                    // scores of its own last slice, never those of a whole prompt block.
                    if readout && k > 0 {
                        lane.prev = r.tokens.len();
                    }
                }
                kept.drained(s, &plan, from, &mut lane, eligible)?;
                consistent = eligible;
                if last {
                    if steer_tainted {
                        kept.spoiled();
                    } else {
                        // generation writes behind the prompt only, and never a slot
                        kept.finished(prompt, &ids);
                    }
                }
                if last && !budget.is_exhausted() {
                    let stopping = cancelled();
                    if !take_first(&mut report, &mut budget, anchor, [stopping, reader.remote.is_some(), eos(params, self.spec, anchor)]) {
                        return Ok(report);
                    }
                    if let Some(tap) = taps.as_deref_mut() {
                        tap.commit(s, start, 0, prompt.len(), 1)?;
                    }
                    if let Some(r) = remote {
                        let stop = r.block(&[anchor], 0, params.insight.as_ref())?;
                        report.stopped_by_cancel = stopping || stop;
                    } else {
                        if let Some(tap) = fusion.filter(|_| flash.is_some()) {
                            tap.committed(&[anchor], 0);
                        }
                        token(anchor)?;
                    }
                }
            }
            break 'prompt_pass;
        }
        let first = Instant::now();
        report.ttft_ms = first.duration_since(start).as_secs_f64() * 1000.;
        report.prefill_tok_s = prompt.len() as f64 * 1000. / report.ttft_ms.max(1e-9);
        if !report.generated_tokens.is_empty() {
            s.live.first_token(Some(report.ttft_ms), 1);
        }
        let prepare = |s: &mut Session<'_, '_>,
                       lane: &Lane,
                       proposal: Proposal,
                       report: &GenReport,
                       remaining: u64|
         -> Result<(Vec<i32>, StepOrigin)> {
            if use_lookup {
                return prepare_step(if single && remaining == 1 { 0 } else { k }, adaptive, lane.pos, lane.limit,
                    prompt.len(), &report.generated_tokens, proposal,
                    || flash.ok_or("missing DFlash2 device")?.choose(s, lane.prev, remaining.try_into()?).map(|t| t.min(k + 1)));
            }
            let mut inputs = match proposal {
                Proposal::Empty => Vec::new(),
                Proposal::Drafter(v) => v,
                _ => return Err("unexpected lookup without a Flash suffix index".into()),
            };
            let next = &mut inputs;
            let max = width_for_ctx(k, lane.pos, lane.limit);
            let mut t = if adaptive && max > 1 {
                flash.ok_or("adaptive width needs draft scores")?.choose(s, lane.prev, remaining.try_into()?)?.min(k + 1)
            } else {
                max
            };
            if t > max || !matches!(t, 1 | 2 | 4 | 8) {
                return Err("invalid scheduled verify width".into());
            }
            let anchor = *report.generated_tokens.last().ok_or("no verified anchor")?;
            if t == 1 {
                next.clear();
                next.push(anchor);
            } else if flash.is_none() {
                let tap = fusion.filter(|tap| tap.active).ok_or("missing DFusion seed")?;
                *next = if let Some(host) = remote {
                    host.seed(t)?.ok_or_else(|| PickRejected("DFusion proposal request rejected".into()))?
                } else {
                    tap.seed_or_anchor(&report.generated_tokens, t)?
                };
                // The normal T=1 target step uses the same committed slot.
                // Its token may make a longer learned suffix available again.
                if next.len() == 1 {
                    t = 1;
                }
            } else {
                next.truncate(t);
                if let Some(tap) = fusion.filter(|tap| tap.due(report.launches)) {
                    let start = Instant::now();
                    if let Some(host) = remote {
                        host.refine_block(next, report.launches)?;
                    } else {
                        tap.block_proposals(next, VOCAB as u32, report.launches)?;
                    }
                    tap.charge(start.elapsed());
                }
            }
            // TODO(proof #1217): no host-generated proposal may change the
            // verified anchor, requested row count, vocabulary or cursor.
            if next.first() != Some(&anchor)
                || next.len() != t
                || next.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
                || lane.pos + 1 != prompt.len() + report.generated_tokens.len()
            {
                return Err("invalid Direct proposal, anchor or cursor".into());
            }
            Ok((inputs, StepOrigin::Plain))
        };
        let most = params.draft_tokens.most();
        let mut next = Vec::new();
        let mut active_origin = StepOrigin::Plain;

        let mut ready = None;
        let mut ready_dose: Option<f32> = None;
        while !budget.is_exhausted() && !report.stopped_by_eos && !report.stopped_by_cancel {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            // Check live steering updates at the top of EVERY decode iteration (including when
            // `ready` is `Some` under NIC readouts / `host.while_delivering`). Any step in `ready`
            // has already drained, so updating the device dose cell here applies to the next launch.
            if let Some(st) = s.steer.as_mut() {
                let (ov, next_dose, next_mode) = read_live_steer(st, active_dose, active_mode, steer_local_verdict);
                if ov {
                    let mut changed = false;
                    if next_dose.to_bits() != active_dose.to_bits() {
                        st.set_dose(s.s, s.lease, next_dose)?;
                        active_dose = next_dose;
                        changed = true;
                    }
                    if next_mode != active_mode {
                        active_mode = next_mode;
                        changed = true;
                    }
                    if changed {
                        if let Some(ro) = steer_readout.as_deref_mut() {
                            ro.note_live(0, active_mode, active_dose);
                        }
                    }
                }
            }
            let (mut r, step_dose) = match ready.take() {
                Some(verified) => (verified, ready_dose.take().unwrap_or(active_dose)),
                None => {
                    part(Phase::Draft);
                    let (inputs, origin) = prepare(
                        s,
                        &lane,
                        std::mem::replace(&mut pending_proposal, Proposal::Empty),
                        &report,
                        budget.remaining(),
                    )?;
                    next = inputs;
                    active_origin = origin;
                    part(Phase::Other);
                    if let Some(host) = remote.filter(|_| next.len() > 1) {
                        host.preview(&next.iter().map(|&id| id as u32).collect::<Vec<_>>())?;
                    }
                    part(Phase::Verify);
                    kept.before_step(s, lane.pos)?;
                    (s.step(&mut lane, &next)?, active_dose)
                }
            };
            part(Phase::Readout);
            let block = next.as_slice();
            let t = block.len();
            let block_shortlists = s.extract_shortlists(reader.remote, t)?;
            let n = r.verify(block, |row, predicted| {
                let sl = block_shortlists.as_deref().map(|v| &v[row]);
                let pick = || s.pick(&mut reader, predicted, t, lane.odd, row, sl);
                let tell = |id| if remote.is_none() { Ok(token(id)?) } else { Ok(()) };
                let taken = take_row(&mut report, &mut budget, &cancelled, |id| eos(params, self.spec, id), pick, tell)?;
                // (no row behind the number of drafts the request takes gives a token)
                Ok(taken.map(|(id, stop)| (id, stop || row >= most)))
            })?;
            // The card may have accepted rows that the request did not take.
            r.repicked |= params.draft_tokens.cuts(t - 1);
            part(Phase::Other);
            if n == 0 {
                break;
            }
            report.launches += 1;
            report.drafted += (t - 1).min(most) as u64;
            report.draft_accepted += (n - 1) as u64;
            if t > 1 {
                for attempts in &mut attempts[..(t - 1).min(most)] {
                    *attempts += 1;
                }
                for v in &mut hits[..n - 1] {
                    *v += 1;
                }
            }
            let last = report.stopped_by_cancel || report.stopped_by_eos || budget.is_exhausted();
            let ids = &report.generated_tokens[report.generated_tokens.len() - n..];
            let wants_steer = steer_readout.as_deref().is_some_and(|ro| ro.wants_readout(0));
            if CAPTURE || wants_steer {
                let hr = host_rows.as_deref_mut().ok_or("missing shared HostRows")?;
                hr.begin_step();
                if CAPTURE {
                    if let Some(capture) = capture.as_deref_mut() {
                        let step = crate::engine::insight::direct::Step { lane: 0, pos: lane.pos, width: t as u32, committed: n, odd: false };
                        capture.step_on_rows(
                            hr,
                            step,
                            &block[..n],
                            ids,
                            &[],
                            |buf, off, len| s.s.download_range(buf, off, len).map_err(|e| e.to_string()),
                        )?;
                    }
                }
                if wants_steer {
                    let ro = steer_readout.as_deref_mut().ok_or("missing Direct steering readout")?;
                    ro.step_lane(
                        s.s,
                        hr,
                        crate::engine::insight::direct::lanes::StepPlanes::Own { width: t as u32, odd: false },
                        0,
                        n,
                        step_dose,
                    )?;
                }
            }
            if let Some(index) = &mut lookup {
                index.observe_step(active_origin, t, n, last || n > most)?;
                index.push_committed(ids)?;
            }
            let drafted = (t - 1) as u64;
            if let Some(tap) = fusion.filter(|_| remote.is_none()) {
                if flash.is_some() {
                    tap.committed(ids, t - 1);
                } else {
                    tap.seed_progress(&report.generated_tokens, t - 1, n - 1);
                }
            }
            let insight = params.insight.as_ref();
            let work = if let Some(tap) = taps.as_deref_mut() {
                // An active parent-side proposal requires the preceding commit
                // acknowledgement before another worker round trip can begin.
                tap.step(s, lane.pos, t, n, start, !last && remote.is_some() && fusion.is_none())?
            } else {
                None
            };
            s.live.step(n as u64, drafted.min(most as u64), (n - 1) as u64);
            let advance = |s: &mut Session<'_, '_>,
                           lane: &mut Lane,
                           lookup: &mut Option<SuffixLookup>|
             -> Result<Proposal> {
                let next_pos = lane.pos + n;
                let proposed = if width_for_ctx(k, next_pos, lane.limit) > 1 {
                    let anchor = *report.generated_tokens.last().ok_or("no verified anchor")?;
                    let left = budget.remaining();
                    during(Phase::Draft, || propose_next(s, lane, &r, n, false, anchor, next_pos, left, lookup))?
                } else {
                    Proposal::Empty
                };
                lane.advance(block, n)?;
                Ok(proposed)
            };
            if let Some(pending) = work {
                let host = remote.ok_or("missing readout owner")?;
                let computed =
                    host.while_delivering(pending, ids, drafted, insight, |preview| {
                        let proposal = advance(s, &mut lane, &mut lookup)?;
                        let left = budget.remaining();
                        let (inputs, origin) = during(Phase::Draft, || prepare(s, &lane, proposal, &report, left))?;
                        if inputs.len() > 1 {
                            // A dropped receiver means the parent stopped.
                            if preview
                                .send(inputs.iter().map(|&i| i as u32).collect())
                                .is_err()
                            {
                                return Ok(None);
                            }
                        }
                        kept.before_step(s, lane.pos)?;
                        let verified = during(Phase::Verify, || s.step(&mut lane, &inputs))?;
                        Ok(Some((inputs, verified, origin)))
                    })?;
                let Some((inputs, verified, origin)) = computed.flatten() else {
                    report.stopped_by_cancel = true;
                    break;
                };
                next = inputs;
                active_origin = origin;
                ready = Some(verified);
                ready_dose = Some(active_dose);
            } else {
                if let Some(host) = remote {
                    report.stopped_by_cancel |= host.block(ids, drafted, insight)?;
                }
                if last || report.stopped_by_cancel {
                    break;
                }
                if cancelled() {
                    report.stopped_by_cancel = true;
                    break;
                }
                pending_proposal = advance(s, &mut lane, &mut lookup)?;
            }
        }
        report.forks = std::mem::take(&mut reader.forks);
        report.sample_check_rows = reader.checked;
        let steps = report.launches as f64;
        let count = report.generated_tokens.len().saturating_sub(1);
        if count as u64 != report.launches + report.draft_accepted {
            return Err("Direct verification accounting drift".into());
        }
        if steps > 0. {
            report.decode_ms = first.elapsed().as_secs_f64() * 1000.;
            report.decode_tok_s = count as f64 * 1000. / report.decode_ms.max(1e-9);
            report.ms_per_step = report.decode_ms / steps;
            report.tokens_per_launch = count as f64 / steps;
        }
        report.accept_per_pos = hits
            .into_iter()
            .zip(attempts)
            .take_while(|&(_, count)| count > 0)
            .map(|(n, count)| n as f64 / count as f64)
            .collect();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_position_is_kept_only_on_the_grid_behind_a_block_the_drafter_reads() {
        assert!(keeps_position(64, 64, false, true));
        assert!(keeps_position(5 * 64, 64, false, true));
        assert!(!keeps_position(96, 64, false, true), "off the grid");
        assert!(!keeps_position(64, 64, true, true), "the prompt's last block");
        assert!(!keeps_position(64, 64, false, false), "a K=0 request on a DFlash2 load");
    }

    #[test]
    fn standalone_draws_use_the_same_input_cursor_as_plain_decode() -> Result<()> {
        let p = GenParams { temperature: 0.8, seed: 317, ..Default::default() };
        let mut readout = Readout::new(None, &p, 13);
        let mut plain = crate::engine::qwen4::pick::Picker::begin(&p, 13);
        for input in 12..44 {
            let mut row = [0x3f80u16; 32];
            assert_eq!(readout.choose(0, &mut row)?, plain.pick(&p, &mut row, input)?);
            assert_eq!(readout.position, input + 1);
        }
        assert!(!Readout::new(None, &GenParams::default(), 13).needs_row());
        // a reference stream replaces each pick in order, and records where the target disagrees
        let forced = GenParams { force_tokens: Some(vec![5, 9]), ..Default::default() };
        let mut readout = Readout::new(None, &forced, 13);
        assert!(readout.needs_row());
        let mut row = vec![0u16; VOCAB as usize];
        assert_eq!(readout.choose(5, &mut row)?, 5);
        assert_eq!(readout.choose(3, &mut row)?, 9);
        assert_eq!(readout.choose(4, &mut row)?, 4);
        assert_eq!(readout.forks.iter().map(|f| (f.pos, f.engine_token)).collect::<Vec<_>>(), [(1, 3)]);
        Ok(())
    }

    // A local request reads forced tokens, log probabilities and the argmax check off its rows,
    // counts them from its first token, and fails when the card's argmax is not the row's.
    #[test]
    fn a_local_request_forces_scores_and_checks_its_own_rows() {
        let row = || {
            let mut row = vec![0u16; VOCAB];
            row[7] = 0x4080;
            row
        };
        let tap = crate::logprobs::LogprobTap::new(0);
        let p = GenParams { force_tokens: Some(vec![3, 7]), logprobs: Some(tap.clone()), sample_check: true, ..Default::default() };
        let mut readout = Readout::new(None, &p, 13);
        assert!(readout.needs_row());
        for want in [3, 7, 7] {
            assert_eq!(readout.choose(7, &mut row()).unwrap(), want);
        }
        assert_eq!((readout.emitted, readout.checked), (3, 3));
        let scored: Vec<_> = std::iter::from_fn(|| tap.pop()).map(|e| e.token).collect();
        assert_eq!(scored, [3, 7, 7]);
        assert!(readout.choose(6, &mut row()).unwrap_err().to_string().contains("card 6, host 7"));
    }

    use crate::engine::{direct_files::save_row, direct_prefix::{block_captures, next_capture}};
    use crate::engine::shared::prefix_cache::{ImageId, PrefixCache, Reuse, AHEAD_BLOCK};

    /// Prompt tiles read this many positions in place in [`read`].
    const EDGE: usize = 4096;

    /// One prompt pass on the host as `run_request` drives it, with the table's calls: `(the row
    /// it resumes at, its blocks as (first row, tile, prompt rows))`.
    fn read(table: &mut PrefixCache, prompt: &[i32], images: &[ImageId], wide: &[usize], limit: usize) -> (usize, Vec<(usize, usize, usize)>) {
        read_saving(table, prompt, images, wide, limit, None, Reuse::Keep)
    }

    /// [`read`] of a prompt that `--prompt-store` saves at row `due`.
    fn read_saving(table: &mut PrefixCache, prompt: &[i32], images: &[ImageId], wide: &[usize], limit: usize, due: Option<u64>, reuse: Reuse) -> (usize, Vec<(usize, usize, usize)>) {
        let tile = table.tile() as usize;
        let plan = table.plan(prompt, images, reuse, false);
        // (a position is kept of a settled lane)
        let (mut pos, mut settled, mut blocks) = (plan.resume as usize, true, Vec::new());
        let mut kept = 0;
        // (a request that resumes at the row saves the state it starts from)
        let mut saved = due.is_none_or(|row| row <= plan.resume);
        while pos < prompt.len() {
            let keep = next_capture(&plan, tile as u64, pos as u64).map(|at| at as usize);
            let (input, n) = prompt_block(prompt, pos, limit, wide, settled, keep, EDGE).unwrap();
            assert_eq!(input[..n], prompt[pos..pos + n]);
            assert!(pos + input.len() <= limit);
            let (from, end) = (pos, pos + n);
            let eligible = keeps_position(end, tile, end == prompt.len(), true);
            let (slot, lost) = block_captures(&plan, tile as u64, from as u64, end as u64, eligible);
            assert!(lost.is_empty(), "{} rows, images {images:?}: the block {from}..{end} went past a position to keep", prompt.len());
            kept += slot.iter().count();
            saved |= slot.is_some() && due == Some(end as u64);
            if slot.is_some() {
                assert_eq!(n, input.len(), "a padded block's state is not the prompt's");
            }
            blocks.push((from, input.len(), n));
            (pos, settled) = (end, input.len() > 8 || slot.is_some());
        }
        assert_eq!(kept, plan.captures.len());
        assert!(saved, "the prompt of {} rows went past row {due:?} without saving it", prompt.len());
        table.tiles_done(prompt, images, (prompt.len() / tile) as u64);
        table.prefill_end(prompt, images, prompt.len() as u64);
        table.request_end(true, prompt.len() as u64);
        (plan.resume as usize, blocks)
    }

    fn table(wide: &[usize]) -> PrefixCache {
        kept::table(&wide.iter().map(|&w| w as u64).collect::<Vec<_>>(), 8, 1)
    }

    // The state at a row does not depend on the widths that led there (measured on the card: 8-,
    // 64-, 256- and 512-row blocks leave the same bits), so a request may go on at a position that its
    // own cold read crosses inside a wide tile. What the blocks owe the table is to end on every
    // position it keeps, whatever the length, the widths and the resume point.
    #[test]
    fn every_position_the_plan_keeps_is_a_block_end() {
        for (limit, wide) in [(4096, &[32, 64][..]), (8192, &[32, 64]), (8192, &[64]), (8192, &[32]), (8192, &[]),
            (8192, &[64, 256]), (8192, &[32, 64, 256]), (8192, &[64, 128]), (8192, &[32, 64, 512]), (8192, &[32, 64, 512, 2048])] {
            for short in (1..700).step_by(3).chain((limit - 300..limit).step_by(37)) {
                for long in [short + 1, short + 9, short + 64, short + 257, limit].into_iter().filter(|&l| l <= limit) {
                    let mut t = table(wide);
                    read(&mut t, &vec![1; short], &[], wide, limit);
                    let grid = t.tile() as usize;
                    let (resume, _) = read(&mut t, &vec![1; long], &[], wide, limit);
                    // the last grid position the table's end guard lets a prompt keep
                    assert_eq!(resume, short.saturating_sub(9) / grid * grid, "{short} then {long} rows, {wide:?}");
                }
            }
        }
    }

    // The kept positions are prepared before the prompt block, on whole blocks. A load that then finds no room for
    // the block reads the same rows tile by tile, keeps the same positions and resumes at them.
    #[test]
    fn a_prompt_without_its_block_is_read_tile_by_tile() {
        const TILES: [usize; 4] = [32, 64, 128, 512];
        const WITH: [usize; 5] = [32, 64, 128, 512, 2048];
        let limit = 262_144;
        for len in (1..6_000).step_by(173).chain([2_048, 4_096, 6_144, 8_192, 65_536, 200_000, limit]) {
            let prompt: Vec<i32> = (0..len).map(|i| (i % 91) as i32).collect();
            let [with, without] = [&WITH[..], &TILES].map(|wide| {
                let mut kept = table(&WITH);
                [0, 1].map(|_| read(&mut kept, &prompt, &[], wide, limit))
            });
            for ((resume, blocks), (from, tiles)) in with.iter().zip(&without) {
                assert_eq!(resume, from, "{len} rows");
                assert!(tiles.iter().all(|t| t.1 <= 512), "{len} rows");
                // every row once and in order, up to the prompt's end
                for pass in [blocks, tiles] {
                    assert_eq!(pass.iter().fold(*from, |at, t| { assert_eq!(t.0, at); at + t.2 }), len);
                }
                // the tiles end wherever a block does, so the state there is the same
                let ends: BTreeSet<usize> = tiles.iter().map(|t| t.0 + t.2).collect();
                assert!(blocks.iter().all(|b| ends.contains(&(b.0 + b.2))), "{len} rows");
            }
            assert!(len < 40_000 || with[0].1.iter().any(|b| b.1 == 2048), "{len} rows");
        }
    }

    // The next turn's opening ends on any row, so its last stop lies behind it. A request that arrives
    // waits for one block, and the turn itself goes on as behind a cold read.
    #[test]
    fn a_turn_is_read_ahead_in_short_blocks_to_any_last_row() {
        for (limit, wide) in [(8192, &[32, 64][..]), (8192, &[]), (8192, &[32, 64, 128, 512]), (8192, &[32, 64, 512, 2048])] {
            for (i, turn) in (1..1_400).step_by(7).chain([512, 1_024, 5_000, 8_100]).enumerate() {
                let saved = 600 * (i % 3);
                let next = [Reuse::Keep, Reuse::Ahead].map(|reuse| {
                    let mut t = table(wide);
                    if saved > 0 && saved < turn {
                        read(&mut t, &vec![1; saved], &[], wide, limit);
                    }
                    let (from, blocks) = read_saving(&mut t, &vec![1; turn], &[], wide, limit, None, reuse);
                    assert_eq!(blocks.iter().map(|b| b.2).sum::<usize>(), turn - from);
                    let long = blocks.iter().find(|b| b.0 / AHEAD_BLOCK as usize != (b.0 + b.2 - 1) / AHEAD_BLOCK as usize);
                    assert!(reuse == Reuse::Keep || long.is_none(), "{turn} rows from {from}, {wide:?}: {long:?}");
                    read(&mut t, &vec![1; turn + 60], &[], wide, limit).0
                });
                assert_eq!(next[0], next[1], "{turn} rows, {wide:?}");
            }
        }
    }

    // `--prompt-store` saves at the last position or at a row the user names, which need not be a
    // position the plan keeps: the pass ends a block there for every set of widths, cold or on
    // from a kept position, and a later load resumes there.
    #[test]
    fn a_prompt_is_saved_at_its_row_whatever_the_widths() {
        use crate::prompt_store::SaveAt;
        for wide in [&[][..], &[32], &[64], &[32, 64], &[32, 64, 128], &[32, 64, 256], &[32, 64, 512], &[32, 64, 512, 2048]] {
            for len in (700..1_400).step_by(13).chain([9_974, 29_538]) {
                for at in [SaveAt::Last, SaveAt::Row(200), SaveAt::Row(500), SaveAt::Row(20_100)] {
                    let mut t = table(wide);
                    let Some(row) = save_row(at, len as u64, t.tile()) else {
                        assert_eq!(at, SaveAt::Row(20_100));
                        continue;
                    };
                    assert!(row.is_multiple_of(t.tile()));
                    if let SaveAt::Row(n) = at {
                        t.keep_at(n);
                    }
                    let prompt = vec![1; len];
                    read_saving(&mut t, &prompt, &[], wide, 262_144, Some(row), Reuse::Keep);
                    // the same conversation, longer: on from a kept position, saved at its own row
                    let longer = vec![1; len + 900];
                    let next = save_row(SaveAt::Last, longer.len() as u64, t.tile());
                    assert!(read_saving(&mut t, &longer, &[], wide, 262_144, next, Reuse::Keep).0 > 0);
                }
            }
        }
    }

    #[test]
    fn drafting_stops_at_the_real_last_row_with_or_without_block_readout() -> Result<()> {
        let prompt: Vec<_> = (0..8181).map(|i| i % 47).collect();
        let hit = 8181 % 47;
        let image = [ImageId { start: 9, len: 127, rows: 1, cols: 127, pixels: [3, 4] }];
        let wide = [64, 512, 2048];
        for (readout, images) in [(None, &image[..]), (None, &[][..]), (Some(2048), &[][..])] {
            let mut cache = table(&wide);
            read(&mut cache, &prompt, images, &wide, 8192);
            let (resume, _) = read(&mut cache, &prompt, images, &wide, 8192);
            assert!(resume > 0);
            for start in [0, resume] {
                let mut pos = start;
                while pos < prompt.len() {
                    let (tile, n) = prompt_tile(&prompt, pos, 8192, &wide, true, None, 0, readout)?;
                    if pos + n == prompt.len() {
                        assert!(n < tile.len());
                        let rows = draft_rows(n, tile.len(), false);
                        assert_eq!(pos + rows, prompt.len());
                        for anchor in [hit, 99] {
                            let mut tokens = vec![100; tile.len()];
                            tokens[n - 1] = anchor;
                            let mut lookup = SuffixLookup::from_prompt(false, 8192, 5, &prompt, images, &[])?;
                            lookup.push_committed(&[anchor])?;
                            let next = lookup.propose_block(tokens[rows - 1], pos + rows, 7, true, 10, |_| false)?;
                            assert_eq!(next.is_some(), anchor == hit);
                        }
                    }
                    pos += n;
                }
            }
        }
        assert_eq!(draft_rows(2048, 64, true), 64);
        Ok(())
    }

    #[test]
    fn final_block_requires_a_complete_settled_tile_and_its_readout() {
        let wide = [64, 128, 512, 2048];
        assert!(uncached_end(Reuse::Not, Some(2048), 2048));
        assert!(!uncached_end(Reuse::Not, None, 2048));
        assert!(!uncached_end(Reuse::Not, Some(2048), 2049));
        for reuse in [Reuse::Keep, Reuse::Asked, Reuse::Ahead, Reuse::Afresh] {
            assert!(!uncached_end(reuse, Some(2048), 2048));
        }
        let prompt = vec![7; 8193];
        let next = |end, settled, keep, edge, block| {
            prompt_tile(&prompt[..end], 6144, 8193, &wide, settled, keep, edge, block).unwrap().1
        };
        assert_eq!(next(8192, true, None, 0, Some(2048)), 2048);
        assert_eq!(next(8192, true, Some(8192), 8192, Some(2048)), 2048);
        assert_eq!(next(8192, true, None, 0, None), 512);
        assert_eq!(next(8191, true, None, 0, Some(2048)), 512);
        assert_eq!(next(8193, true, None, 0, None), 2048);
        assert_eq!(next(8192, false, None, 0, Some(2048)), 64);
        assert_eq!(next(8192, true, Some(6656), 0, Some(2048)), 512);
        assert_eq!(next(8192, true, None, 7168, Some(2048)), 512);
    }

    // A picture goes in the tiles of a text of that length. The next turn goes on near the end of the
    // held prompt, so behind the picture as soon as a block of text follows it.
    #[test]
    fn a_follow_up_resumes_behind_an_image_wherever_it_ends() {
        let wide = [32, 64, 256];
        let limit = 262_144;
        for (len, at, rows) in [(9_974, 20, 1_000), (9_974, 4_700, 1_000), (9_974, 8_700, 1_000), (3_000, 1_900, 1_000), (1_100, 4, 1_000)] {
            let grid = table(&wide).tile() as usize;
            for off in 0..64 {
                let start = at + off;
                let end = start + rows;
                let len = len + off;
                let image = [ImageId { start: start as u64, len: rows as u64, rows: 1, cols: rows as u64, pixels: [7, 7] }];
                let mut prompt: Vec<i32> = (0..len as i32).collect();
                prompt[start..end].fill(-1);
                let mut t = table(&wide);
                let (_, blocks) = read(&mut t, &prompt, &image, &wide, limit);
                let last = (len - 9) / grid * grid;
                let mut next = prompt.clone();
                next.extend(0..300);
                let (resume, _) = read(&mut t, &next, &image, &wide, limit);
                assert_eq!(resume, last, "image {start}..{end} of {len} rows");
                // a full block of text behind the image: the image is not read again
                assert!(len < end.next_multiple_of(grid) + grid || resume >= end);
                // as in a text, narrow tiles read only the end of the prompt
                assert!(blocks.iter().all(|b| b.1 >= 64 || b.0 >= last), "narrow tiles about the picture {start}..{end}");

                // another question on the same image, new from the first token behind it (the one
                // that closes the image): on from less than a block before the image's end
                let mut t = table(&wide);
                read(&mut t, &prompt, &image, &wide, limit);
                let mut other = prompt[..end + 1].to_vec();
                other.resize(end + 200, -5);
                assert_eq!(read(&mut t, &other, &image, &wide, limit).0, end / grid * grid);
                // another picture in the same place: on from before it
                let other = [ImageId { pixels: [8, 8], ..image[0] }];
                let mut t = table(&wide);
                read(&mut t, &prompt, &image, &wide, limit);
                assert!(read(&mut t, &prompt, &other, &wide, limit).0 <= start);
            }
        }
    }

    // The block recurrence of the tiles above 8 rows takes its rows four at a time and rounds
    // differently from the row form of the narrower ones. A reply that does not depend on what
    // the table holds needs every row in the same form and the same group of four in any pass, and
    // every row of a block to read the cache in the same way.
    #[test]
    fn the_recurrence_reads_a_row_the_same_way_whatever_is_kept() {
        let limit = 8_192;
        for wide in [&[32, 64][..], &[64], &[32], &[32, 64, 256], &[32, 64, 512], &[32, 64, 512, 2048], &[32, 64, 128, 256, 512]] {
            let grid = kept::grid(wide.iter().map(|&w| w as u64), wide.len() == 2) as usize;
            for len in (1..700).step_by(7).chain([limit - 5, limit]).chain((0..72).flat_map(|off| [1_500 + off, 6_500 + off])) {
                let prompt = vec![1; len];
                let positions = [0, 512, 1_024, 4_096][len % 4];
                let edge = positions;
                // `(block form, group of four, read in place)` of every row from `resume`, a tile ending on every
                // `every`-th position of the grid (0: on none)
                let pass = |resume: usize, every: usize| {
                    let (mut pos, mut settled, mut rows) = (resume, true, vec![None; resume]);
                    while pos < len {
                        let step = grid * every;
                        let keep = (every > 0).then(|| (pos + 1).next_multiple_of(step.max(1))).filter(|&at| at < len);
                        let (input, n) = prompt_block(&prompt, pos, limit, wide, settled, keep, edge).unwrap();
                        let block = input.len() > 8;
                        assert!(!block || pos.is_multiple_of(4));
                        // a tile reads the cache in place when it ends before the edge
                        let in_place = block && serves(edge as u64, pos, input.len());
                        assert!(!block || in_place || pos >= edge, "{len} rows: a tile from {pos} over {edge}");
                        rows.extend((pos..pos + n).map(|row| Some((block, if block { row / 4 } else { 0 }, in_place))));
                        (pos, settled) = (pos + n, block);
                    }
                    rows
                };
                let cold = pass(0, 0);
                for every in [1, 2, 3, 7] {
                    assert_eq!(pass(0, every), cold, "{len} rows, {wide:?}, every {every}");
                }
                for resume in (grid..len).step_by(grid) {
                    assert_eq!(pass(resume, 0)[resume..], cold[resume..], "{len} rows, {wide:?}, from {resume}");
                }
            }
        }
    }

    /// What the kept positions cost a cold text read: from the first row of its last two wide
    /// blocks on it goes in narrow tiles, before that in none, whatever its length.
    #[test]
    fn a_kept_position_costs_a_long_prompt_few_extra_tiles() {
        for top in [256, 512] {
            let wide = [32, 64, top];
            for len in (1..5_000).step_by(7).chain(28_000..28_600) {
                let (_, blocks) = read(&mut table(&wide), &vec![1; len], &[], &wide, 262_144);
                let narrow = blocks.iter().find(|b| b.1 <= 64).map_or(len, |b| b.0);
                assert!(narrow.is_multiple_of(top) && narrow + 2 * top >= len, "{len} rows, narrow tiles from {narrow}");
                assert!(blocks.iter().filter(|b| b.1 <= 64).map(|b| b.2).sum::<usize>() < 3 * top / 2 + 64, "{len} rows");
            }
        }
    }

    #[test]
    fn a_prompt_goes_on_from_any_multiple_of_eight_in_wide_prefill() {
        for pos in (4096-64..4096).step_by(8) {
            for end in pos+1..=4096 {
                let mut cursor = pos;
                while cursor < end {
                    let (tile, valid) = prompt_block(&vec![1; end], cursor, 4096, &[32, 64], true, None, 0).unwrap();
                    assert!(cursor + tile.len() <= 4096 && valid > 0);
                    cursor += valid;
                }
                assert_eq!(cursor, end);
            }
        }
    }

    #[test]
    fn sampling_can_shorten_or_extend_the_greedy_prefix_without_extra_draws() -> Result<()> {
        for t in [1, 2, 4, 8] {
            let block = (0..t as i32).collect::<Vec<_>>();
            for greedy in 1..=t {
                let mut tokens = (1..=t as i32).collect::<Vec<_>>();
                tokens[greedy - 1] = 400;
                for accepted in 1..=t {
                    for limit in 1..=t {
                        let mut reply = Reply {
                            tokens: tokens.clone(),
                            count: greedy,
                            repicked: false,
                            running: crate::engine::direct_vit::room::Room::default().step(),
                        };
                        let mut picks = Vec::new();
                        let n = reply.verify(&block, |row, predicted| {
                            assert_eq!(row, picks.len());
                            assert_eq!(predicted, tokens[row]);
                            let id = if row + 1 == accepted {
                                500
                            } else {
                                block[row + 1]
                            };
                            picks.push(id);
                            Ok(Some((id, row + 1 == limit)))
                        })?;
                        assert_eq!(n, accepted.min(limit));
                        assert_eq!(reply.count, n);
                        assert_eq!(reply.tokens[..n], picks);
                        assert_eq!(reply.repicked, picks != tokens[..n]);
                        assert_eq!(reply.tokens[..n - 1], block[1..n]);
                        assert_eq!(reply.tokens[n..], tokens[n..]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Between the return of a step or a prompt block and the last read of what it left (the picks,
    /// then the drafter) nobody is lent its workspace; behind that, and behind a cancel, it is free.
    #[test]
    fn a_reply_keeps_the_workspace_until_its_last_reader_is_done() -> Result<()> {
        use crate::engine::direct_vit::room::Room;
        let mut room = Room::default();
        let returns = |room: &mut Room| Reply { tokens: vec![20, 30], count: 2, repicked: false, running: room.step() };
        for cancel in [false, true] {
            let mut reply = returns(&mut room);
            assert!(room.request().is_err() && room.lend().is_err());
            let n = reply.verify(&[10, 20], |_, id| {
                assert!(room.request().is_err());
                Ok((!cancel).then_some((id, false)))
            })?;
            assert_eq!(n, if cancel { 0 } else { 2 });
            // the drafter is still to read the rows (a lane keeps no more than this of a reply)
            let kept = reply.running.clone();
            drop(reply);
            assert!(room.request().is_err() && room.lend().is_err());
            drop(kept);
            assert!(room.lend().is_err());
            room.request()?;
            assert!(room.lend().is_ok());
        }
        // a block cancelled between two programs returns no reply
        let stopped: Option<Reply> = Some(returns(&mut room)).filter(|_| false);
        assert!(stopped.is_none() && room.request().is_ok() && room.lend().is_ok());
        Ok(())
    }

    #[test]
    fn cancelled_or_invalid_target_never_consumes_the_next_pick() -> Result<()> {
        let mut reply = Reply {
            tokens: vec![20, 30, 40, 50],
            count: 4,
            repicked: false,
            running: crate::engine::direct_vit::room::Room::default().step(),
        };
        let block = [10, 20, 30, 40];
        assert!(reply.verify(&block[..3], |_, _| unreachable!()).is_err());
        assert!(reply
            .verify(&[10, 20, 31, 40], |_, _| unreachable!())
            .is_err());
        let n = reply.verify(&block, |row, id| match row {
            0 => Ok(Some((id, false))),
            1 => Ok(None),
            _ => unreachable!(),
        })?;
        assert_eq!(n, 1);
        assert!(!reply.repicked);
        Ok(())
    }

    /// A request that is cancelled at its first pick, behind its prompt or at row 0 of its first verify step,
    /// writes nothing more and leaves the workspace free, and the next one draws the tokens it draws alone.
    #[test]
    fn a_request_cancelled_at_its_first_pick_spoils_nothing_for_the_next() -> Result<()> {
        use crate::engine::direct_vit::room::Room;
        use std::cell::{Cell, RefCell};
        const LAST: usize = 9; // tokens of a whole reply
        // ten tokens of like scores a row, others at each position of each prompt
        let scores = |salt: usize, at: usize| {
            let mut row = vec![0xC1A0u16; VOCAB];
            (0..10).for_each(|i| row[(salt * 7919 + at * 131 + i * 17) % VOCAB] = 0x4080 + i as u16);
            row
        };
        let best = |salt, at| (salt * 7919 + at * 131 + 9 * 17) as i32 % VOCAB as i32;
        // the reply to prompt `salt`, cancelled once `stop` tokens were picked: what was told, the picks, the report
        let reply = |room: &mut Room, salt: usize, temperature: f32, stop: Option<usize>| -> Result<(Vec<i32>, usize, GenReport)> {
            let p = GenParams { temperature, top_p: 0.95, seed: 7, max_new: LAST as u64, ..Default::default() };
            let mut reader = Readout::new(None, &p, 13);
            let (mut report, mut budget) = (GenReport::default(), SequenceBudget::admit(13, Some(LAST as u64), 4096).map_err(|e| format!("{e:?}"))?);
            let (told, picks) = (RefCell::new(Vec::new()), Cell::new(0));
            let mut pick = |predicted: i32, at: usize| {
                picks.set(picks.get() + 1);
                if reader.needs_row() { reader.choose(predicted, &mut scores(salt, at)) } else { Ok(predicted) }
            };
            room.request()?;
            let prompt = Reply { tokens: vec![best(salt, 0)], count: 1, repicked: false, running: room.step() };
            let first = pick(prompt.tokens[0], 0)?;
            drop(prompt);
            if take_first(&mut report, &mut budget, first, [stop == Some(0), false, false]) {
                told.borrow_mut().push(first);
                while !report.stopped_by_cancel && !budget.is_exhausted() {
                    let from = report.generated_tokens.len();
                    let tokens: Vec<i32> = (from..from + 4).map(|at| best(salt, at)).collect();
                    let block: Vec<i32> = report.generated_tokens.last().into_iter().chain(&tokens[..3]).copied().collect();
                    let mut step = Reply { tokens: tokens.clone(), count: 4, repicked: false, running: room.step() };
                    let n = step.verify(&block, |row, predicted| {
                        let tell = |id| { told.borrow_mut().push(id); Ok(()) };
                        take_row(&mut report, &mut budget, || stop == Some(told.borrow().len()), |_| false, || pick(predicted, from + row), tell)
                    })?;
                    assert_eq!((n == 0, step.count), (report.stopped_by_cancel && stop == Some(from), n));
                    assert!(n > 0 || step.tokens == tokens && !step.repicked, "a step nobody picked from is as it was");
                    assert!(room.lend().is_err(), "it is still read");
                }
            }
            assert_eq!(budget.remaining(), (LAST - report.generated_tokens.len()) as u64);
            Ok((told.into_inner(), picks.get(), report))
        };
        for temperature in [0.0, 0.8] {
            let alone = |salt| reply(&mut Room::default(), salt, temperature, None).map(|r| r.0);
            let (want, other) = (alone(2)?, alone(1)?);
            assert!(want.len() == LAST && want.iter().all(|id| !other.contains(id)));
            let mut room = Room::default();
            for stop in [0, 1] {
                let (told, picks, report) = reply(&mut room, 1, temperature, Some(stop))?;
                assert_eq!((&told[..], &report.generated_tokens[..], picks), (&other[..stop], &other[..stop], 1));
                assert!(report.stopped_by_cancel && !report.stopped_by_eos);
                room.request()?;
                assert!(room.lend().is_ok(), "the workspace is free");
                for (salt, want) in [(2, &want), (1, &other)] {
                    let (told, picks, report) = reply(&mut room, salt, temperature, None)?;
                    assert_eq!((&told, &report.generated_tokens, picks), (want, want, LAST), "behind a cancel at pick {stop}");
                }
            }
        }
        // a pick of the host is written, for it counts it already
        let (mut report, mut budget) = (GenReport::default(), SequenceBudget::admit(13, Some(4), 4096).map_err(|e| format!("{e:?}"))?);
        assert!(take_first(&mut report, &mut budget, 5, [true, true, false]) && report.generated_tokens == [5]);
        Ok(())
    }

    #[test]
    fn logit_rows_end_at_the_last_real_token() -> Result<()> {
        let h = Arena::hbm(0x1001_6000_0000_0000, 2 * VOCAB as u64 * 64)?.backing();
        for t in WIDTHS {
            let bytes = 2 * VOCAB as u64;
            let logits = h.subspan(0, bytes * t)?;
            for row in 0..t as usize {
                let slice = logits_row(logits, t as usize, row)?;
                assert_eq!(slice.address(), h.address() + bytes * row as u64);
                assert_eq!(slice.bytes(), bytes);
            }
            assert!(logits_row(logits, t as usize, t as usize).is_err());
            assert!(logits_row(logits, t as usize, usize::MAX).is_err());
        }
        assert!(logits_row(h, 2, 0).is_err());
        Ok(())
    }
    #[test]
    fn long_replay_cannot_cross_a_physical_limit() {
        for limit in [8192, 262144, 1048576] {
            let ids: Vec<_> = (0..limit as i32).collect();
            for count in 1..=16 {
                let end = limit - 16 + count;
                let (tile, n) = prompt_block(&ids[..end], limit - 16, limit, &[], true, None, 0).unwrap();
                assert_eq!(n, count.min(8));
                assert_eq!(&tile[..n], &ids[limit-16..limit-16+n]);
                assert!(tile.len() <= 8);
                for k in [1, 3, 7] {
                    let t = width_for_ctx(k, limit - count, limit);
                    assert_eq!(t, if count > k { k + 1 } else { 1 });
                }
            }
            assert!(prompt_block(&ids, 0, limit-1, &[], true, None, 0).is_err());
        }
        assert_eq!(width_for_ctx(usize::MAX, 1, 4096), 1);
    }

    #[test]
    fn prompt_tiles_use_only_the_loaded_prompt_widths() {
        for wide in [&[][..], &[32], &[64], &[32, 64]] {
            for len in 1..=200 {
                let prompt: Vec<_> = (0..len as i32).collect();
                let mut cursor = 0;
                while cursor < len {
                    let (b, n) = prompt_block(&prompt, cursor, 4096, wide, true, None, 0).unwrap();
                    assert!(b.len() <= 8 || wide.contains(&b.len()), "wide={wide:?} len={len}");
                    assert!(n > 0 && n <= b.len());
                    cursor += n;
                }
                assert_eq!(cursor, len);
            }
        }
        assert!(prompt_block(&[0; 8], 0, 4096, &[16], true, None, 0).is_err());
        // (without the 32-row width, more than three steps of 8 rows go into one padded tile)
        for left in 1..=64 {
            let (b, n) = prompt_block(&vec![1; left], 0, 4096, &[64], true, None, 0).unwrap();
            assert_eq!((b.len() == 64, n), if left > 24 { (true, left) } else { (false, left.min(8)) }, "{left}");
        }
    }

    /// A committed wide tile runs only from a settled lane and only while more than its rows
    /// are left, so the prompt's last row is always read by a width that can pick from it.
    #[test]
    fn a_wide_tile_takes_full_prompt_rows_from_a_settled_lane_only() {
        for top in [256, 512] {
            let wide = [32, 64, top];
            for len in (1..=1100).chain([4095, 4096]) {
                let prompt: Vec<_> = (0..len as i32).collect();
                for settled in [true, false] {
                    let (mut cursor, mut widths) = (0, Vec::new());
                    while cursor < len {
                        let (b, n) = prompt_block(&prompt, cursor, 4096, &wide, settled || cursor > 0, None, 0).unwrap();
                        assert!(b.len() < top || (b.len() == n && cursor + n < len), "len={len}");
                        assert!(cursor + b.len() <= 4096 && b[..n] == prompt[cursor..cursor + n]);
                        widths.push(b.len());
                        cursor += n;
                    }
                    assert_eq!(widths.contains(&top), len > if settled { top } else { top + 128 }, "len={len}");
                    assert!(*widths.last().unwrap() <= 64);
                }
            }
        }
    }

    #[test]
    fn prompt_padding_and_terminal_replay_fit_the_plan() {
        for len in (1..=65).chain(4032..=4096) {
            let prompt: Vec<_> = (0..len as i32).collect();
            let mut cursor = 0;
            while cursor < len {
                let (b, n) = prompt_block(&prompt, cursor, 4096, &[32, 64], true, None, 0).unwrap();
                let remaining = len - cursor;
                assert_eq!(
                    b.len(),
                    if remaining > 40 {
                        64
                    } else if remaining > 16 {
                        32
                    } else {
                        remaining.next_power_of_two().clamp(2, 8)
                    }
                );
                assert!(n > 0 && (n == b.len() || n == remaining));
                assert!(cursor + b.len() <= 4096);
                assert_eq!(&b[..n], &prompt[cursor..cursor + n]);
                assert!(b[n..].iter().all(|v| *v == b[n - 1]));
                cursor += n;
            }
            assert_eq!(cursor, len);
        }
        assert!(prompt_block(&[], 0, 4096, &[32, 64], true, None, 0).is_err());
        assert!(prompt_block(&[0; 9], 1, 4096, &[32, 64], true, None, 0).is_err());
        assert!(prompt_block(&[0; 4097], 0, 4096, &[32, 64], true, None, 0).is_err());
        for k in [0, 1, 3, 7] {
            for p in 0..4096 {
                let w = width_for_ctx(k, p, 4096);
                assert!(p + w <= 4096);
                assert_eq!(w, if p + k >= 4096 { 1 } else { 1 + k });
            }
        }
    }

    #[test]
    fn cancel_block_action_gates_bypass_and_retains_authorized_slots() {
        use crate::engine::direct_prefix::block_captures;
        use crate::engine::shared::prefix_cache::{PrefixCache, Reuse, StopPlan};

        #[derive(Debug, Default, PartialEq, Eq)]
        struct CancelOps {
            action: Option<CancelBlock>,
            draft: usize,
            settle: usize,
            stamp: usize,
            copy: usize,
        }

        // Replays the exact Qwen4 cancellation decision (`cancel_block_action`, `drained`,
        // `Kept::stopped`, `Snapshots::stopped`) against a real `PrefixCache` and measures every
        // side effect per branch.
        let run_cancel = |table: &mut PrefixCache,
                          plan: &crate::engine::shared::prefix_cache::Plan,
                          prompt: &[i32],
                          from: usize,
                          n: usize,
                          input_len: usize,
                          eligible: bool,
                          term_requested: bool,
                          in_begin: bool| -> (CancelOps, usize) {
            let tile = table.tile();
            let committed = from + n;
            let has_planned = block_captures(plan, tile, from as u64, committed as u64, true).0.is_some();
            let action = cancel_block_action(
                eligible,
                term_requested,
                n == input_len,
                in_begin,
                has_planned,
                table.stop_plan(committed as u64),
            );
            let mut ops = CancelOps { action: Some(action), ..CancelOps::default() };
            let mut pos = from;
            match action {
                CancelBlock::CaptureBlock => {
                    ops.draft += 1;
                    pos = committed;
                    ops.settle += 1;
                    let (keep, skip) = block_captures(plan, tile, from as u64, pos as u64, true);
                    for s in skip {
                        table.skip_capture(s);
                    }
                    if keep.is_some() {
                        ops.stamp += 1;
                        ops.copy += 1;
                    }
                }
                CancelBlock::RetainBlock => {
                    pos = committed;
                    let (keep, skip) = block_captures(plan, tile, from as u64, pos as u64, false);
                    assert!(keep.is_none());
                    for s in skip {
                        table.skip_capture(s);
                    }
                }
                CancelBlock::DropBlock => {}
            }
            // Mirrors `Kept::stopped` + `Snapshots::stopped`.
            let consistent = action == CancelBlock::CaptureBlock;
            let will_copy = consistent && table.stop_plan(pos as u64) == StopPlan::CopyNew;
            if will_copy {
                ops.stamp += 1;
            }
            let tiles = pos as u64 / tile.max(1);
            table.tiles_done(prompt, &[], tiles);
            table.prefill_end(prompt, &[], pos as u64);
            if table.keep_stop_with(prompt, &[], will_copy).is_some() {
                ops.copy += 1;
                table.tiles_done(prompt, &[], tiles);
            }
            table.request_end(true, pos as u64);
            table.unscored();
            (ops, pos)
        };

        let warm_pass = |table: &mut PrefixCache, prompt: &[i32]| {
            let plan = table.plan(prompt, &[], Reuse::Keep, false);
            assert!(!plan.captures.is_empty());
            table.tiles_done(prompt, &[], prompt.len() as u64 / table.tile());
            table.prefill_end(prompt, &[], prompt.len() as u64);
            table.request_end(true, prompt.len() as u64);
        };

        // 1. Seeded wide-block boundary regression with widths `[32, 64, 512]`, 800-token bypass
        //    cancelled at row 512: preserves authorized interior positions (384) and matching
        //    endpoint (512) with 0 drafter/settle/stamp/copy work, while refusing divergent 512.
        let widths = [32u64, 64, 512];
        let wide_usize = [32usize, 64, 512];
        let base: Vec<i32> = (0..800).map(|i| i * 11 + 3).collect();
        let mut div512 = base.clone();
        for (i, tok) in div512[512..].iter_mut().enumerate() {
            *tok = 90_000 + i as i32;
        }
        for (label, warm_prompt, bypass_prompt, expected_retry, expected_stop_plan) in [
            ("400 matching tokens", &base[..400], &base[..], 384u64, StopPlan::None),
            ("528 diverging at 512", &div512[..528], &base[..], 384u64, StopPlan::None),
            ("528 matching tokens", &base[..528], &base[..], 512u64, StopPlan::RetainExisting),
        ] {
            let mut table = super::kept::table(&widths, 3, 1024);
            warm_pass(&mut table, warm_prompt);
            let bypass = table.plan(bypass_prompt, &[], Reuse::Not, false);
            assert!(bypass.captures.is_empty(), "{label}");
            let (input, n) = prompt_tile(bypass_prompt, 0, 4096, &wide_usize, true, None, 0, None).unwrap();
            assert_eq!((input.len(), n), (512, 512), "{label}: bypass must take 512-row wide block");
            assert_eq!(table.stop_plan(512), expected_stop_plan, "{label}");
            let (ops, pos) = run_cancel(&mut table, &bypass, bypass_prompt, 0, n, input.len(), true, false, true);
            assert_eq!(pos, 512, "{label}");
            assert_eq!(
                ops,
                CancelOps { action: Some(CancelBlock::RetainBlock), draft: 0, settle: 0, stamp: 0, copy: 0 },
                "{label}: must launch zero drafter/settle/stamp/copy work"
            );
            assert_eq!(table.peek(bypass_prompt, &[], true, false).resume, expected_retry, "{label} retry on bypass prompt");
            assert_eq!(table.peek(warm_prompt, &[], true, false).resume, expected_retry, "{label} retry on warm prompt");
        }

        // 2. Fresh bypass on an eligible aligned block: RetainBlock still launches zero
        //    drafter/settle/stamp/copy work and leaves the table empty (0 reuse).
        let tile = 64u64;
        let prompt: Vec<i32> = (0..640).map(|i| i * 3 + 5).collect();
        let mut table = PrefixCache::new(tile, 3, 1024, true, 0);
        let plan = table.plan(&prompt, &[], Reuse::Not, false);
        assert!(plan.captures.is_empty());
        let (ops, _) = run_cancel(&mut table, &plan, &prompt, 0, 64, 64, true, false, true);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::RetainBlock), draft: 0, settle: 0, stamp: 0, copy: 0 });
        assert_eq!(table.peek(&prompt, &[], true, false).resume, 0);

        // 3. Padded final block (`n < input_len`) or block past `begin_prompt` (`in_begin = false`):
        //    DropBlock leaves cursor at `from` with zero device work.
        let mut table = PrefixCache::new(tile, 3, 1024, true, 0);
        warm_pass(&mut table, &prompt);
        let held_at = table.held_slots()[0].0 * tile;
        let bypass = table.plan(&prompt, &[], Reuse::Not, false);
        let (ops, pos) = run_cancel(&mut table, &bypass, &prompt, (held_at - 32) as usize, 16, 32, false, false, true);
        assert_eq!(pos, (held_at - 32) as usize);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::DropBlock), draft: 0, settle: 0, stamp: 0, copy: 0 });

        let mut table = PrefixCache::new(tile, 3, 1024, true, 0);
        warm_pass(&mut table, &prompt);
        let bypass = table.plan(&prompt, &[], Reuse::Not, false);
        let (ops, pos) = run_cancel(&mut table, &bypass, &prompt, (held_at - tile) as usize, tile as usize, tile as usize, false, false, false);
        assert_eq!(pos, (held_at - tile) as usize);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::DropBlock), draft: 0, settle: 0, stamp: 0, copy: 0 });

        // 4. Normal Reuse::Keep on a planned capture: CaptureBlock runs drafter+settle+1 stamp+1 copy
        //    (no redundant second stamp in Kept::stopped). Under term_requested, RetainBlock launches
        //    zero device work, skips the uncopied planned capture so tiles_done never commits it, and
        //    still preserves any earlier already-copied slot.
        let mut fresh = PrefixCache::new(tile, 3, 1024, true, 0);
        let plan = fresh.plan(&prompt, &[], Reuse::Keep, false);
        let planned_pos = plan.captures[0].0 * tile;
        let (ops, pos) = run_cancel(&mut fresh, &plan, &prompt, (planned_pos - tile) as usize, tile as usize, tile as usize, true, false, true);
        assert_eq!(pos, planned_pos as usize);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::CaptureBlock), draft: 1, settle: 1, stamp: 1, copy: 1 });
        assert_eq!(fresh.peek(&prompt, &[], true, false).resume, planned_pos);

        let mut shutting_down = PrefixCache::new(tile, 3, 1024, true, 0);
        let plan = shutting_down.plan(&prompt, &[], Reuse::Keep, false);
        let mut planned: Vec<u64> = plan.captures.iter().map(|&(k, _)| k * tile).collect();
        planned.sort_unstable();
        assert!(planned.len() >= 2);
        let (first_planned, second_planned) = (planned[0], planned[1]);
        // Simulate first planned capture already copied by an earlier block; second is uncopied
        // when term_requested fires.
        let (ops, pos) = run_cancel(&mut shutting_down, &plan, &prompt, (second_planned - tile) as usize, tile as usize, tile as usize, true, true, true);
        assert_eq!(pos, second_planned as usize);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::RetainBlock), draft: 0, settle: 0, stamp: 0, copy: 0 });
        assert_eq!(
            shutting_down.peek(&prompt, &[], true, false).resume,
            first_planned,
            "term_requested must skip uncopied planned slot while keeping earlier copied slot"
        );

        // 5. Normal Reuse::Keep on an unplanned boundary: CaptureBlock + StopPlan::CopyNew ->
        //    drafter, settle, 1 lane-record stamp and 1 stop copy.
        let mut fresh = PrefixCache::new(tile, 3, 1024, true, 0);
        let plan = fresh.plan(&prompt, &[], Reuse::Keep, false);
        let unplanned = (1..prompt.len() as u64 / tile)
            .map(|k| k * tile)
            .find(|&at| !plan.captures.iter().any(|&(k, _)| k * tile == at))
            .expect("expected an unplanned aligned boundary");
        let (ops, pos) = run_cancel(&mut fresh, &plan, &prompt, (unplanned - tile) as usize, tile as usize, tile as usize, true, false, true);
        assert_eq!(pos, unplanned as usize);
        assert_eq!(ops, CancelOps { action: Some(CancelBlock::CaptureBlock), draft: 1, settle: 1, stamp: 1, copy: 1 });
        assert_eq!(fresh.peek(&prompt, &[], true, false).resume, unplanned);
    }
}

#[cfg(test)]
mod lookup_tests;

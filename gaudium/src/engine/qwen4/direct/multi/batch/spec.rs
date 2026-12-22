//! Guarded standalone B=2 K=3 greedy speculative CLI path for Qwen4-35B-A3B Direct BF16.
//!
//! Connects [`TwoSlotPlans`] (`Verify4` `[4, 4]` + exact `Single1` `[1, 1]` tail) and
//! [`BatchedPlans`] / [`BatchedDrafter`] (shared-weight B=2 K=3 DFlash2 with `BatchHandoff::Owned`)
//! on one `DagSession`, one `Lease`, and one `LiveReporter`, with fail-closed validation and
//! zero changes to normal `--q4-direct-batch`.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::super::super::{
    decode::{COMPACT, SETUP},
    draft::batch::{B2_K3_TOTAL_ROWS, K3_ROWS_PER_LANE},
};
use super::super::{
    drafter::batch::{
        BatchHandoff, BatchedDrafter, BatchedPlans, LaneDraftOutput, LaneStepInput,
        TargetTapSources,
    },
    live::Buffers,
    packed, rows,
    two_slot::{
        TwoSlotLibraries, TwoSlotPanel, TwoSlotPlans, TwoSlotState, TwoSlotStep, HBM_LIMIT_BYTES,
        LANES, MAX_CTX, RESERVE_BYTES,
    },
    Lease, Result,
};
use super::{load_h6, open_compact_session, open_ple, HIDDEN, VOCAB};
use crate::engine::direct_owner::command::write_jsonl_result;
use crate::engine::{mem_report::MemReport, qwen4::HostPle, qwen4_ple::PleContext, LaneView};
use crate::live_report::LiveReporter;
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagConfig, DagSession},
    tpc::H6_BYTES,
};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

mod cli;
mod plan;
mod runner;

use cli::{parse_spec_jsonl_line, validate_cli, validate_requests};
use plan::{verify_span_disjointness, B2SpecPlan};

pub(super) fn run_cli(args: SpecCliArgs) -> std::result::Result<(), String> {
    runner::run(args)
}

const SHARED_BYTES: u64 = 64 << 20;
// Covers up to 9 resident HBM allocations even under 4 KiB per-allocation rounding.
const ALLOC_PAD_BYTES: u64 = 9 * 4096;
const METHOD_TAG: &str = "q4-direct-b2-dflash2-k3";
const DEFAULT_BENCH_PROMPT: [i32; 7] = [3838, 374, 279, 6722, 315, 9625, 30];

pub(super) struct SpecCliArgs {
    pub model_dir: Option<PathBuf>,
    pub kernels_dir: Option<PathBuf>,
    pub h6_path: Option<PathBuf>,
    pub prompts_path: Option<PathBuf>,
    pub out_path: Option<PathBuf>,
    pub draft_model: Option<PathBuf>,
    pub draft_k: Option<String>,
    pub lanes: u32,
    pub max_ctx: u64,
    pub max_new: u64,
    pub temperature: f32,
    pub top_k: u64,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub stop_on_eos: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SpecRequest {
    pub id: String,
    pub prompt: Vec<i32>,
    pub max_new: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ValidatedCli {
    model_dir: PathBuf,
    kernels_dir: PathBuf,
    h6_path: PathBuf,
    draft_model: PathBuf,
    prompts_path: Option<PathBuf>,
    out_path: Option<PathBuf>,
    max_new: u64,
    stop_on_eos: bool,
}

/// Cross-check on-device `accept_t_gaudi2.o` outputs against exact host greedy chain verification.
// TODO(rusty-bends-overhaul): On-device a_out, cursor_out and emitted must match the exact
// longest prefix `tokens[0..d] == ids[1..=d]` with `-1` tail padding.
fn verify_device_accept(
    ids: &[i32],
    tokens: &[i32],
    cursor: usize,
    dev_a_out: i32,
    dev_cursor_out: i32,
    dev_emitted: &[i32],
) -> Result<usize> {
    let w = ids.len();
    if !matches!(w, 1 | 4) || tokens.len() != w || dev_emitted.len() != w {
        return Err(format!(
            "invalid accept_t arity ids={w} tokens={} emitted={}",
            tokens.len(),
            dev_emitted.len()
        )
        .into());
    }
    if ids
        .iter()
        .chain(tokens)
        .any(|&t| !(0..VOCAB as i32).contains(&t))
    {
        return Err("out-of-vocab id in accept_t check".into());
    }
    let d = tokens
        .iter()
        .zip(&ids[1..])
        .take_while(|(pred, draft)| pred == draft)
        .count();
    let want_a = i32::try_from(d)?;
    let want_cur = i32::try_from(
        cursor
            .checked_add(d + 1)
            .ok_or("accept_t cursor overflow")?,
    )?;
    if dev_a_out != want_a || dev_cursor_out != want_cur {
        return Err(format!(
            "device accept_t mismatch: got a_out={dev_a_out} cursor_out={dev_cursor_out}, expected {want_a} / {want_cur}"
        )
        .into());
    }
    for (i, &got) in dev_emitted.iter().enumerate() {
        let want = if i < d {
            ids[i + 1]
        } else if i == d {
            tokens[d]
        } else {
            -1
        };
        if got != want {
            return Err(
                format!("device accept_t emitted[{i}]={got}, expected {want} (d={d})").into(),
            );
        }
    }
    Ok(d + 1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LanePhase {
    Prefill,
    Decode { pending_draft: Option<[i32; 4]> },
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SlotRole {
    Idle,
    Prefill {
        real_rows: usize,
        is_last_prompt: bool,
    },
    DecodeVerify {
        block: [i32; 4],
    },
    DecodePrime {
        anchor: i32,
    },
    DecodeSingle {
        anchor: i32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StepPlan {
    step: TwoSlotStep,
    roles: [SlotRole; LANES],
    input_ids: [Vec<i32>; LANES],
    /// Optional drafter lane resets (`Some(floor)`) to run before `Verify4`.
    drafter_resets: [Option<usize>; LANES],
    /// Whether this step should cross-check on-device `accept_t_gaudi2.o` per lane.
    check_device_accept: [bool; LANES],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrafterAction {
    Skip,
    Context,
    Full,
}

#[derive(Debug, Clone, PartialEq)]
struct PostTargetOutcome {
    committed: [Option<usize>; LANES],
    new_cursor: [usize; LANES],
    ple_advance: [Vec<i32>; LANES],
    just_finished: [bool; LANES],
    first_token_ttft: [Option<f64>; LANES],
    needs_draft: [bool; LANES],
    drafter_action: DrafterAction,
    drafter_inputs: Option<[LaneStepInput; LANES]>,
    step_decode_tokens: u64,
    step_drafted: u64,
    step_draft_accepted: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct LaneReport {
    pair: usize,
    lane: usize,
    id: String,
    prompt_tokens: usize,
    generated: Vec<i32>,
    ttft_ms: f64,
    prefill_tok_s: f64,
    decode_ms: f64,
    decode_tok_s: f64,
    prefill_cycles: u64,
    decode_cycles: u64,
    ms_per_cycle: f64,
    al: f64,
    drafted: u64,
    draft_accepted: u64,
    target_ms: f64,
    draft_ms: f64,
    stopped_by_eos: bool,
}

struct LaneRun {
    id: String,
    prompt: Vec<i32>,
    max_new: u64,
    generated: Vec<i32>,
    phase: LanePhase,
    stopped_by_eos: bool,
    first_tok_ms: Option<f64>,
    finished_ms: Option<f64>,
    prefill_cycles: u64,
    decode_cycles: u64,
    drafted: u64,
    draft_accepted: u64,
    target_ms: f64,
    draft_ms: f64,
    ple_pos: usize,
}

impl LaneRun {
    fn new(req: SpecRequest) -> Self {
        Self {
            id: req.id,
            prompt: req.prompt,
            max_new: req.max_new,
            generated: Vec::new(),
            phase: LanePhase::Prefill,
            stopped_by_eos: false,
            first_tok_ms: None,
            finished_ms: None,
            prefill_cycles: 0,
            decode_cycles: 0,
            drafted: 0,
            draft_accepted: 0,
            target_ms: 0.0,
            draft_ms: 0.0,
            ple_pos: 0,
        }
    }

    fn is_done(&self) -> bool {
        matches!(self.phase, LanePhase::Done)
    }

    fn remaining_new(&self) -> u64 {
        self.max_new.saturating_sub(self.generated.len() as u64)
    }

    fn build_report(&self, pair: usize, lane: usize) -> Result<LaneReport> {
        let decode_emitted = self.generated.len().saturating_sub(1) as u64;
        if decode_emitted != self.decode_cycles + self.draft_accepted {
            return Err(format!(
                "lane {lane} accounting drift: decode_emitted={decode_emitted} != decode_cycles={} + draft_accepted={}",
                self.decode_cycles, self.draft_accepted
            )
            .into());
        }
        let ttft_ms = self.first_tok_ms.unwrap_or(0.0);
        let end_ms = self.finished_ms.unwrap_or(ttft_ms);
        let decode_ms = (end_ms - ttft_ms).max(0.0);
        let prefill_tok_s = if ttft_ms > 0.0 {
            self.prompt.len() as f64 * 1000.0 / ttft_ms
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 && decode_emitted > 0 {
            decode_emitted as f64 * 1000.0 / decode_ms
        } else {
            0.0
        };
        let ms_per_cycle = if self.decode_cycles > 0 {
            decode_ms / self.decode_cycles as f64
        } else {
            0.0
        };
        let al = if self.decode_cycles > 0 {
            decode_emitted as f64 / self.decode_cycles as f64
        } else {
            0.0
        };
        Ok(LaneReport {
            pair,
            lane,
            id: self.id.clone(),
            prompt_tokens: self.prompt.len(),
            generated: self.generated.clone(),
            ttft_ms,
            prefill_tok_s,
            decode_ms,
            decode_tok_s,
            prefill_cycles: self.prefill_cycles,
            decode_cycles: self.decode_cycles,
            ms_per_cycle,
            al,
            drafted: self.drafted,
            draft_accepted: self.draft_accepted,
            target_ms: self.target_ms,
            draft_ms: self.draft_ms,
            stopped_by_eos: self.stopped_by_eos,
        })
    }
}

/// Pure, hardware-free B=2 K=3 speculative pair coordinator.
/// Drives both `Verify4` (`[4, 4]`) and exact `Single1` (`[1, 1]`) tails over `TwoSlotState`.
struct PairDriver {
    pair: usize,
    lanes: [LaneRun; LANES],
    stop_on_eos: bool,
    eos_ids: Vec<i32>,
    accept_checked_verify: [bool; LANES],
    accept_checked_single: [bool; LANES],
}

impl PairDriver {
    fn new(
        pair: usize,
        reqs: [SpecRequest; LANES],
        stop_on_eos: bool,
        eos_ids: Vec<i32>,
    ) -> Result<Self> {
        validate_requests(&reqs).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
        let [r0, r1] = reqs;
        Ok(Self {
            pair,
            lanes: [LaneRun::new(r0), LaneRun::new(r1)],
            stop_on_eos,
            eos_ids,
            accept_checked_verify: [false; LANES],
            accept_checked_single: [false; LANES],
        })
    }

    fn is_complete(&self) -> bool {
        self.lanes.iter().all(LaneRun::is_done)
    }

    fn is_eos(&self, tok: i32) -> bool {
        self.stop_on_eos && self.eos_ids.contains(&tok)
    }

    fn lane_views(&self) -> [LaneView; LANES] {
        std::array::from_fn(|j| match self.lanes[j].phase {
            LanePhase::Prefill => LaneView {
                state: "prefill",
                prompt_tokens: self.lanes[j].prompt.len() as u64,
                generated: self.lanes[j].generated.len() as u64,
                busy: true,
                ..LaneView::default()
            },
            LanePhase::Decode { .. } => LaneView {
                state: "decode",
                prompt_tokens: self.lanes[j].prompt.len() as u64,
                generated: self.lanes[j].generated.len() as u64,
                busy: true,
                ..LaneView::default()
            },
            LanePhase::Done => LaneView {
                state: "free",
                ..LaneView::default()
            },
        })
    }

    // TODO(rusty-bends-overhaul): Plan one physical target step (`Verify4` or `Single1`),
    // syncing drafter floor whenever a lane resumes `Verify4` after `Single1` or parked wrap.
    fn plan_step(
        &self,
        target: &TwoSlotState,
        drafter_pos: [usize; LANES],
    ) -> Result<Option<StepPlan>> {
        if self.is_complete() {
            return Ok(None);
        }
        let mut want_verify = [false; LANES];
        for j in 0..LANES {
            let slot = target.slot(j)?;
            match &self.lanes[j].phase {
                LanePhase::Done => {
                    if slot.active {
                        return Err(
                            format!("finished lane {j} is still active in target state").into()
                        );
                    }
                }
                LanePhase::Prefill => {
                    if !slot.active {
                        return Err(format!("prefill lane {j} is idle in target state").into());
                    }
                    want_verify[j] = true;
                }
                LanePhase::Decode { .. } => {
                    if !slot.active {
                        return Err(format!("decode lane {j} is idle in target state").into());
                    }
                    if self.lanes[j].remaining_new() == 0 {
                        return Err(format!("decode lane {j} has zero remaining budget").into());
                    }
                    want_verify[j] = self.lanes[j].remaining_new() > 1;
                }
            }
        }
        let step = target.select_step(want_verify)?;
        let mut drafter_resets = [None; LANES];
        if step == TwoSlotStep::Verify4 {
            for j in 0..LANES {
                let slot = target.slot(j)?;
                match &self.lanes[j].phase {
                    LanePhase::Done => {
                        if drafter_pos[j] + K3_ROWS_PER_LANE as usize > MAX_CTX as usize {
                            drafter_resets[j] = Some(0);
                        }
                    }
                    LanePhase::Prefill => {
                        if drafter_pos[j] != slot.cursor {
                            drafter_resets[j] = Some(slot.cursor);
                        }
                    }
                    LanePhase::Decode { pending_draft } => {
                        if drafter_pos[j] != slot.cursor {
                            if pending_draft.is_some() {
                                return Err(format!(
                                    "stale pending draft on lane {j} after cursor drift {} != {}",
                                    drafter_pos[j], slot.cursor
                                )
                                .into());
                            }
                            drafter_resets[j] = Some(slot.cursor);
                        }
                    }
                }
            }
        }

        let mut roles = [SlotRole::Idle, SlotRole::Idle];
        let mut input_ids = [Vec::new(), Vec::new()];
        let mut check_device_accept = [false; LANES];
        for j in 0..LANES {
            let slot = target.slot(j)?;
            let lane = &self.lanes[j];
            match (step, &lane.phase) {
                (TwoSlotStep::Verify4, LanePhase::Done) => {
                    roles[j] = SlotRole::Idle;
                    input_ids[j] = vec![0; 4];
                }
                (TwoSlotStep::Single1, LanePhase::Done) => {
                    roles[j] = SlotRole::Idle;
                    input_ids[j] = vec![0];
                }
                (TwoSlotStep::Verify4, LanePhase::Prefill) => {
                    if slot.cursor != lane.ple_pos || slot.cursor >= lane.prompt.len() {
                        return Err(format!("prefill cursor/PLE mismatch on lane {j}").into());
                    }
                    let real_rows = (lane.prompt.len() - slot.cursor).min(4);
                    let is_last_prompt = slot.cursor + real_rows == lane.prompt.len();
                    let mut ids = lane.prompt[slot.cursor..slot.cursor + real_rows].to_vec();
                    let pad = ids[real_rows - 1];
                    ids.resize(4, pad);
                    roles[j] = SlotRole::Prefill {
                        real_rows,
                        is_last_prompt,
                    };
                    input_ids[j] = ids;
                }
                (TwoSlotStep::Single1, LanePhase::Prefill) => {
                    if slot.cursor != lane.ple_pos || slot.cursor >= lane.prompt.len() {
                        return Err(
                            format!("single1 prefill cursor/PLE mismatch on lane {j}").into()
                        );
                    }
                    let is_last_prompt = slot.cursor + 1 == lane.prompt.len();
                    roles[j] = SlotRole::Prefill {
                        real_rows: 1,
                        is_last_prompt,
                    };
                    input_ids[j] = vec![lane.prompt[slot.cursor]];
                }
                (TwoSlotStep::Verify4, LanePhase::Decode { pending_draft }) => {
                    let expected_pos = lane.prompt.len() + lane.generated.len() - 1;
                    if slot.cursor != lane.ple_pos || slot.cursor != expected_pos {
                        return Err(format!(
                            "decode cursor mismatch on lane {j}: target={} ple={} expected={expected_pos}",
                            slot.cursor, lane.ple_pos
                        )
                        .into());
                    }
                    let anchor = *lane.generated.last().ok_or("missing decode anchor")?;
                    if lane.remaining_new() == 1 || pending_draft.is_none() {
                        roles[j] = SlotRole::DecodePrime { anchor };
                        input_ids[j] = vec![anchor; 4];
                    } else {
                        let block = pending_draft.unwrap();
                        if block[0] != anchor {
                            return Err(format!(
                                "lane {j} draft anchor {} != verified anchor {anchor}",
                                block[0]
                            )
                            .into());
                        }
                        roles[j] = SlotRole::DecodeVerify { block };
                        input_ids[j] = block.to_vec();
                        check_device_accept[j] = !self.accept_checked_verify[j];
                    }
                }
                (TwoSlotStep::Single1, LanePhase::Decode { .. }) => {
                    let expected_pos = lane.prompt.len() + lane.generated.len() - 1;
                    if slot.cursor != lane.ple_pos || slot.cursor != expected_pos {
                        return Err(format!("single1 decode cursor mismatch on lane {j}").into());
                    }
                    let anchor = *lane.generated.last().ok_or("missing single1 anchor")?;
                    roles[j] = SlotRole::DecodeSingle { anchor };
                    input_ids[j] = vec![anchor];
                    check_device_accept[j] = !self.accept_checked_single[j];
                }
            }
        }
        Ok(Some(StepPlan {
            step,
            roles,
            input_ids,
            drafter_resets,
            check_device_accept,
        }))
    }

    /// Validate all active target top IDs, compute exact accepted prefixes (honoring prompt
    /// bounds, EOS, `--no-eos`, `max_new`, and `MAX_CTX`), and determine the drafter step.
    /// Does not mutate any lane if token validation fails.
    // TODO(rusty-bends-overhaul): Only the exact committed prefix advances generated tokens,
    // PLE history, cursor and drafter; rejected speculative and padded rows are never committed.
    #[allow(clippy::too_many_arguments)]
    fn apply_target(
        &mut self,
        plan: &StepPlan,
        target: &TwoSlotState,
        target_tokens: [&[i32]; LANES],
        drafter_pos: [usize; LANES],
        drafter_floor: [usize; LANES],
        step_target_ms: f64,
        now_ms: f64,
    ) -> Result<PostTargetOutcome> {
        let w = plan.step.slot_rows() as usize;
        // Validate all active readbacks before mutating any state.
        for j in 0..LANES {
            if !matches!(plan.roles[j], SlotRole::Idle) {
                if target_tokens[j].len() != w {
                    return Err(format!(
                        "lane {j} target tokens length {}, expected {w}",
                        target_tokens[j].len()
                    )
                    .into());
                }
                if target_tokens[j]
                    .iter()
                    .any(|&tok| !(0..VOCAB as i32).contains(&tok))
                {
                    return Err(format!(
                        "lane {j} target prediction outside 0..{VOCAB}: {:?}",
                        target_tokens[j]
                    )
                    .into());
                }
            }
        }
        let prev_cursor = [target.slot(0)?.cursor, target.slot(1)?.cursor];
        let mut committed = [None; LANES];
        let mut new_cursor = prev_cursor;
        let mut ple_advance = [Vec::new(), Vec::new()];
        let mut just_finished = [false; LANES];
        let mut first_token_ttft = [None; LANES];
        let mut needs_draft = [false; LANES];
        let mut needs_context = [false; LANES];
        let mut step_decode_tokens = 0u64;
        let mut step_drafted = 0u64;
        let mut step_draft_accepted = 0u64;

        for j in 0..LANES {
            let role = plan.roles[j].clone();
            match role {
                SlotRole::Idle => {}
                SlotRole::Prefill {
                    real_rows,
                    is_last_prompt,
                } => {
                    let cur = prev_cursor[j];
                    let end = cur + real_rows;
                    committed[j] = Some(real_rows);
                    new_cursor[j] = end;
                    ple_advance[j] = plan.input_ids[j][..real_rows].to_vec();
                    let first = is_last_prompt.then(|| {
                        let anchor = target_tokens[j][real_rows - 1];
                        (anchor, self.is_eos(anchor))
                    });
                    let lane = &mut self.lanes[j];
                    lane.ple_pos = end;
                    lane.prefill_cycles += 1;
                    lane.target_ms += step_target_ms;
                    if let Some((anchor, hit_eos)) = first {
                        lane.first_tok_ms = Some(now_ms);
                        first_token_ttft[j] = Some(now_ms);
                        lane.generated.push(anchor);
                        let done = hit_eos || lane.remaining_new() == 0 || end >= MAX_CTX as usize;
                        if done {
                            lane.stopped_by_eos = hit_eos;
                            lane.finished_ms = Some(now_ms);
                            lane.phase = LanePhase::Done;
                            just_finished[j] = true;
                        } else {
                            let want_d = plan.step == TwoSlotStep::Verify4
                                && lane.remaining_new() > 1
                                && end + K3_ROWS_PER_LANE as usize <= MAX_CTX as usize;
                            lane.phase = LanePhase::Decode {
                                pending_draft: None,
                            };
                            needs_draft[j] = want_d;
                        }
                    } else if plan.step == TwoSlotStep::Verify4
                        && end + K3_ROWS_PER_LANE as usize <= MAX_CTX as usize
                    {
                        needs_context[j] = true;
                    }
                }
                SlotRole::DecodeVerify { block } => {
                    let cur = prev_cursor[j];
                    let lane = &mut self.lanes[j];
                    let rem = lane.remaining_new() as usize;
                    let max_emit = 4usize.min(rem).min(MAX_CTX as usize - cur);
                    let mut n = 0usize;
                    let mut hit_eos = false;
                    for r in 0..max_emit {
                        let pred = target_tokens[j][r];
                        lane.generated.push(pred);
                        n += 1;
                        if self.stop_on_eos && self.eos_ids.contains(&pred) {
                            hit_eos = true;
                            break;
                        }
                        if r + 1 >= max_emit || block[r + 1] != pred {
                            break;
                        }
                    }
                    let end = cur + n;
                    committed[j] = Some(n);
                    new_cursor[j] = end;
                    ple_advance[j] = block[..n].to_vec();
                    lane.ple_pos = end;
                    lane.decode_cycles += 1;
                    lane.drafted += 3;
                    lane.draft_accepted += (n - 1) as u64;
                    lane.target_ms += step_target_ms;
                    step_decode_tokens += n as u64;
                    step_drafted += 3;
                    step_draft_accepted += (n - 1) as u64;
                    if plan.check_device_accept[j] {
                        self.accept_checked_verify[j] = true;
                    }
                    let done = hit_eos || lane.remaining_new() == 0 || end >= MAX_CTX as usize;
                    if done {
                        lane.stopped_by_eos = hit_eos;
                        lane.finished_ms = Some(now_ms);
                        lane.phase = LanePhase::Done;
                        just_finished[j] = true;
                    } else {
                        let want_d = lane.remaining_new() > 1
                            && end + K3_ROWS_PER_LANE as usize <= MAX_CTX as usize;
                        lane.phase = LanePhase::Decode {
                            pending_draft: None,
                        };
                        needs_draft[j] = want_d;
                    }
                }
                SlotRole::DecodePrime { anchor } => {
                    let cur = prev_cursor[j];
                    let end = cur + 1;
                    let pred = target_tokens[j][0];
                    let hit_eos = self.is_eos(pred);
                    let lane = &mut self.lanes[j];
                    lane.generated.push(pred);
                    committed[j] = Some(1);
                    new_cursor[j] = end;
                    ple_advance[j] = vec![anchor];
                    lane.ple_pos = end;
                    lane.decode_cycles += 1;
                    lane.target_ms += step_target_ms;
                    step_decode_tokens += 1;
                    let done = hit_eos || lane.remaining_new() == 0 || end >= MAX_CTX as usize;
                    if done {
                        lane.stopped_by_eos = hit_eos;
                        lane.finished_ms = Some(now_ms);
                        lane.phase = LanePhase::Done;
                        just_finished[j] = true;
                    } else {
                        let want_d = lane.remaining_new() > 1
                            && end + K3_ROWS_PER_LANE as usize <= MAX_CTX as usize;
                        lane.phase = LanePhase::Decode {
                            pending_draft: None,
                        };
                        needs_draft[j] = want_d;
                    }
                }
                SlotRole::DecodeSingle { anchor } => {
                    let cur = prev_cursor[j];
                    let end = cur + 1;
                    let pred = target_tokens[j][0];
                    let hit_eos = self.is_eos(pred);
                    let lane = &mut self.lanes[j];
                    lane.generated.push(pred);
                    committed[j] = Some(1);
                    new_cursor[j] = end;
                    ple_advance[j] = vec![anchor];
                    lane.ple_pos = end;
                    lane.decode_cycles += 1;
                    lane.target_ms += step_target_ms;
                    step_decode_tokens += 1;
                    if plan.check_device_accept[j] {
                        self.accept_checked_single[j] = true;
                    }
                    let done = hit_eos || lane.remaining_new() == 0 || end >= MAX_CTX as usize;
                    if done {
                        lane.stopped_by_eos = hit_eos;
                        lane.finished_ms = Some(now_ms);
                        lane.phase = LanePhase::Done;
                        just_finished[j] = true;
                    } else {
                        // Single1 always invalidates any prior draft.
                        lane.phase = LanePhase::Decode {
                            pending_draft: None,
                        };
                    }
                }
            }
        }

        // Only launch the B=2 drafter after `Verify4` when the NEXT step will also fit `Verify4`
        // for all remaining active lanes (otherwise the next step is `Single1`, so drafting would
        // be discarded immediately).
        let next_fits_4 = (0..LANES).all(|j| {
            self.lanes[j].is_done() || new_cursor[j] + K3_ROWS_PER_LANE as usize <= MAX_CTX as usize
        });
        let drafter_action = if plan.step != TwoSlotStep::Verify4 || !next_fits_4 {
            needs_draft = [false; LANES];
            DrafterAction::Skip
        } else if needs_draft[0] || needs_draft[1] {
            DrafterAction::Full
        } else if needs_context[0] || needs_context[1] {
            DrafterAction::Context
        } else {
            DrafterAction::Skip
        };

        let drafter_inputs = if drafter_action == DrafterAction::Skip {
            None
        } else {
            let mut ins = Vec::with_capacity(LANES);
            for j in 0..LANES {
                match committed[j] {
                    Some(acc) => {
                        if drafter_pos[j] != prev_cursor[j] {
                            return Err(format!(
                                "lane {j} drafter pos {} drifted from target cursor {}",
                                drafter_pos[j], prev_cursor[j]
                            )
                            .into());
                        }
                        ins.push(LaneStepInput {
                            cursor: prev_cursor[j],
                            tokens: target_tokens[j].to_vec(),
                            accepted: acc,
                            floor: drafter_floor[j],
                        });
                    }
                    None => {
                        ins.push(LaneStepInput {
                            cursor: drafter_pos[j],
                            tokens: vec![0; 4],
                            accepted: 1,
                            floor: drafter_floor[j],
                        });
                    }
                }
            }
            Some(ins.try_into().map_err(|_| "drafter input arity")?)
        };

        Ok(PostTargetOutcome {
            committed,
            new_cursor,
            ple_advance,
            just_finished,
            first_token_ttft,
            needs_draft,
            drafter_action,
            drafter_inputs,
            step_decode_tokens,
            step_drafted,
            step_draft_accepted,
        })
    }

    fn apply_drafter(
        &mut self,
        post: &PostTargetOutcome,
        outputs: Option<[LaneDraftOutput; LANES]>,
        step_draft_ms: f64,
    ) -> Result<()> {
        match post.drafter_action {
            DrafterAction::Skip => {
                if outputs.is_some() {
                    return Err("unexpected drafter outputs on skipped step".into());
                }
                Ok(())
            }
            DrafterAction::Context => {
                if outputs.is_some() {
                    return Err("unexpected drafter outputs on context-only step".into());
                }
                for j in 0..LANES {
                    if post.committed[j].is_some() {
                        self.lanes[j].draft_ms += step_draft_ms;
                    }
                }
                Ok(())
            }
            DrafterAction::Full => {
                let outs = outputs.ok_or("missing drafter outputs for Full step")?;
                // Validate both lanes before installing either draft.
                for j in 0..LANES {
                    if post.needs_draft[j] {
                        let lane = &self.lanes[j];
                        let want_anchor =
                            *lane.generated.last().ok_or("missing verified anchor")?;
                        if outs[j].anchor != want_anchor
                            || outs[j].k3_ids[0] != want_anchor
                            || outs[j].next_cursor != post.new_cursor[j]
                            || outs[j]
                                .k3_ids
                                .iter()
                                .any(|&t| !(0..VOCAB as i32).contains(&t))
                        {
                            return Err(format!(
                                "lane {j} invalid draft output: anchor={} want={want_anchor} cursor={} want={} k3={:?}",
                                outs[j].anchor, outs[j].next_cursor, post.new_cursor[j], outs[j].k3_ids
                            )
                            .into());
                        }
                    }
                }
                for j in 0..LANES {
                    if post.committed[j].is_some() {
                        self.lanes[j].draft_ms += step_draft_ms;
                    }
                    if post.needs_draft[j] {
                        self.lanes[j].phase = LanePhase::Decode {
                            pending_draft: Some(outs[j].k3_ids),
                        };
                    }
                }
                Ok(())
            }
        }
    }

    fn commit_target(
        &mut self,
        target: &mut TwoSlotState,
        plan: &StepPlan,
        post: &PostTargetOutcome,
    ) -> Result<Vec<LaneReport>> {
        target.advance(plan.step, post.committed)?;
        let mut dones = Vec::new();
        for j in 0..LANES {
            if post.just_finished[j] {
                target.park_idle(j)?;
                dones.push(self.lanes[j].build_report(self.pair, j)?);
            }
        }
        Ok(dones)
    }
}

#[cfg(test)]
mod tests;

//! Steering (`--steer <patch file>`) on a NIC core: after each decode step the patcher core
//! reads the accepted rows of the patch's layers, returns how far each points along the layer's
//! direction, runs the patch's dose rule on the trigger layer's readings and keeps every lane's
//! dose in the control table in device memory.
//!
//! The thread here is the only one that talks to the patcher. It gives a lane its mode when a
//! request begins on it (the live control of `steer::Steering`, with the request's own
//! `gaudium_steer` on top), follows changes of the live control between steps, sends each step's
//! rows, and turns the answers into the frames a request's tap carries. The decode loop never
//! waits for it.
//!
//! Beside the core, the thread runs the engine's own model of the rule (`twin::SteerLane`) on the
//! same readings: it gives the dose after every row (the core answers with the dose after the
//! last), and a difference between the two is reported, once, as a fault of one of them.
//!
//! Whether a step's buffers were still that step's when the core had read them is `nc_fresh`,
//! as for the probes. A step that fails it gives no frame; its rows have then been through the
//! rule all the same, which is why no decode step takes its dose from the per-token rule.
//!
//! The dose a model's steps apply (`steer::apply_status_for`) is decided where it is a fixed function
//! of the request: mode manual's is the control's, and mode auto's is the rule's verdict on one
//! row, the prompt's last token at the trigger layer before the projection, or the token and
//! direction the patch names for this prompt's ending ([`Steerer::prompt`], the one call here an
//! engine waits for).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use crate::threads::{self, JoinHandle};

use super::cores::CoreLink;
use super::insight::{InsightTap, Item, SteerFrame};
use super::layout as fw;
use super::selftest::CORE_HZ;
use super::twin::{SteerCell, SteerLane, SteerRule};
use super::wire::{steer_rows_per_request, SteerSetup, SteerStep};
use crate::steer::{dose_real, Ask, Control, Steering};
use crate::verified as v;

/// How long a request's prefill waits for the prompt boundary's reading (a core answers in well
/// under a millisecond; one that does not answer must not hold the request).
const PROMPT_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// One decode step's report, for one lane.
#[derive(Debug, Clone)]
pub struct StepJob {
    pub lane: usize,
    /// The tap of the lane's request, if it asked for readouts.
    pub tap: Option<InsightTap>,
    /// The step's launch number and the ring of buffers its loop writes in turn (`nc_fresh`).
    pub launch: u64,
    pub ring: u64,
    /// The step's number in its request.
    pub step: u64,
    /// The output rows of each of the patch's layers for this step (one buffer per layer, in the
    /// patch's order), and the bytes from one row to the next.
    pub taps: Vec<u64>,
    pub stride: u64,
    pub rows: Vec<u32>,
    /// The reply token the first row is, and the reply tokens that came before this run.
    pub gen_from: u64,
    pub base: u64,
    /// The dose the step's projection ran with (`None`: the engine's steps apply none).
    pub applied: Option<f32>,
}

/// The prompt boundary's reading of a lane: the prompt's last row at the trigger layer, before
/// the projection, and what the rule made of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptRead {
    pub dot: f32,
    pub norm: f32,
    /// The rule is armed after the row (always false outside mode auto).
    pub armed: bool,
    pub core_us: f32,
}

/// The prompt boundary's row of a lane: the trigger layer's rows of the prompt's last prefill
/// tile, and the answer's way back.
struct PromptJob {
    lane: usize,
    tap: Option<InsightTap>,
    addr: u64,
    stride: u64,
    row: u32,
    /// The patch's prompt reading (`None`: the trigger layer's own).
    reading: Option<usize>,
    /// The dose the lane's projection ran with before the verdict.
    applied: f32,
    /// The caller's wait and the worker's answer: whichever claims it first decides whether the
    /// reading counts.
    claim: Arc<Claim>,
    reply: Sender<Option<PromptRead>>,
}

/// Who settled a prompt boundary: the caller that stopped waiting, or the worker with its answer.
/// A reading that comes after the caller went on is of rows the caller may have overwritten, and
/// its verdict steers nothing: it gives no frame.
#[derive(Debug, Default)]
struct Claim(AtomicBool);

impl Claim {
    // TODO(rusty-bends-overhaul): exactly one of the two sides gets `true`.
    fn take(&self) -> bool {
        !self.0.swap(true, Ordering::AcqRel)
    }

    fn taken(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

enum Job {
    Begin { lane: usize, ask: Option<Ask> },
    Prompt(PromptJob),
    Step(StepJob),
    End { lane: usize },
    Quit,
}

/// The steering of an engine: its patch with the live control, and the patcher's thread.
pub struct Steerer {
    pub steering: Arc<Steering>,
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
}

impl Steerer {
    pub fn start(steering: Arc<Steering>, setup: SteerSetup, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        super::cores::configure_at_start(&core, "steering", |c| setup.configure(c))?;
        let (tx, rx) = channel();
        let s2 = Arc::clone(&steering);
        let builder = std::thread::Builder::new().name("gdm-steer".into());
        let thread = threads::spawn_on(builder, move || run(s2, setup, core, rx, launched))
            .map_err(|e| format!("start the steering thread: {e}"))?;
        Ok(Self { steering, tx, thread: Some(thread) })
    }

    /// A request begins on `lane`; `ask`: its own control (`gaudium_steer`), if it named one.
    pub fn begin(&self, lane: usize, ask: Option<Ask>) {
        let _ = self.tx.send(Job::Begin { lane, ask });
    }

    pub fn step(&self, job: StepJob) {
        let tap = job.tap.clone();
        if let Some(t) = &tap {
            t.sent();
        }
        if self.tx.send(Job::Step(job)).is_err() {
            if let Some(t) = &tap {
                t.done();
            }
        }
    }

    /// The prompt boundary of `lane`'s request: the core reads row `row` of the trigger layer's
    /// rows at `addr` (rows `stride` bytes apart; the caller has synchronised the launch that
    /// wrote them and launches nothing over them until this returns), runs the lane's rule on
    /// it (with the patch's prompt reading `reading`, or the trigger layer's own), and the
    /// reading goes to the request's tap as its prompt frame. `None`: the core gave
    /// no answer in time (the caller then steers as if the rule had not armed).
    #[allow(clippy::too_many_arguments)]
    pub fn prompt(&self, lane: usize, tap: Option<InsightTap>, addr: u64, stride: u64, row: u32, reading: Option<usize>, applied: f32) -> Option<PromptRead> {
        let (reply, answer) = channel();
        let claim = Arc::new(Claim::default());
        self.tx.send(Job::Prompt(PromptJob { lane, tap, addr, stride, row, reading, applied, claim: Arc::clone(&claim), reply })).ok()?;
        match answer.recv_timeout(PROMPT_WAIT) {
            Ok(read) => read,
            Err(RecvTimeoutError::Timeout) if claim.take() => {
                eprintln!("[nic] steering: no reading of the prompt on lane {lane} within {} ms; the request runs as if the rule had not armed", PROMPT_WAIT.as_millis());
                None
            }
            // (the worker had claimed its answer, which is on its way; or the thread is gone)
            Err(_) => crate::threads::recv(&answer).ok().flatten(),
        }
    }

    /// The request of `lane` ended: the lane's dose goes back to 0.
    pub fn end(&self, lane: usize) {
        let _ = self.tx.send(Job::End { lane });
    }
}

impl Drop for Steerer {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Quit);
        if let Some(t) = self.thread.take() {
            let _ = threads::wait(t);
        }
    }
}

/// A lane as the thread knows it: whether a request runs on it, that request's own control, the
/// control in force, and the engine's model of the lane on the core.
#[derive(Clone, Copy, Default)]
struct LaneCtl {
    active: bool,
    ask: Option<Ask>,
    lane: (u32, i32),
    model: SteerLane,
}

/// Where row `row` of a buffer of rows `stride` bytes apart begins: the address the core is given
/// for the prompt boundary's row, which it then reads as row 0.
// TODO(rusty-bends-overhaul): for a row below the buffer's row count the address and the
// `hidden * 2` bytes the core reads from it lie inside the buffer (`row * stride + hidden * 2 <=
// rows * stride`, with `stride >= hidden * 2`), and the address keeps the buffer's alignment for
// an even stride.
pub fn prompt_row_addr(addr: u64, stride: u64, row: u32) -> u64 {
    addr + u64::from(row) * stride
}

/// The control in force for a lane: the live control with the request's own fields on top. A
/// request's control the patch does not take (the server refuses one before it runs) leaves the
/// live control in force.
pub fn control_for(live: &Control, ask: Option<&Ask>, steering: &Steering) -> Control {
    match ask {
        Some(a) => live.with(a, &steering.patch).unwrap_or(*live),
        None => *live,
    }
}

pub fn mode_word(mode: u32) -> &'static str {
    match mode {
        fw::SM_AUTO => "auto",
        fw::SM_MANUAL => "manual",
        _ => "off",
    }
}

/// The engine's model of the lane through the rows of one step request: the dose after each
/// row. `trigger`: the trigger layer's product of each row.
pub fn replay(model: &mut SteerLane, rule: &SteerRule, trigger: &[i32]) -> (Vec<i32>, u32) {
    let mut fired = 0;
    let doses = trigger
        .iter()
        .map(|d| {
            fired += model.step(rule, std::slice::from_ref(d), true);
            model.alpha
        })
        .collect();
    (doses, fired)
}

/// Does the core's answer agree with the engine's model of the lane after the same rows?
pub fn agrees(model: &SteerLane, core: &SteerStep) -> bool {
    model.alpha == core.alpha_out && model.armed == core.armed && model.fired == core.fired_all && model.rows == core.rows_all
}

/// The frame of one step from the core's readings (`cells[row][layer]`) and the doses.
#[allow(clippy::too_many_arguments)]
pub fn frame(steering: &Steering, s: &StepJob, cells: &[Vec<SteerCell>], alpha_in: i32, doses: &[i32], last: &SteerStep, fired: u32, mode: u32, saturated: u32, core_us: f32) -> SteerFrame {
    let p = &steering.patch;
    SteerFrame {
        step: s.step,
        base: s.base,
        gen_from: s.gen_from,
        dot: cells.iter().map(|row| row.iter().enumerate().map(|(l, c)| Some(p.reading(l, c.dot))).collect()).collect(),
        norm: cells.iter().map(|row| row.iter().map(|c| Some(p.norm(c.norm))).collect()).collect(),
        alpha_in: dose_real(alpha_in),
        alpha: doses.iter().map(|&d| dose_real(d)).collect(),
        armed: last.armed,
        fired,
        fired_all: last.fired_all,
        rows_all: last.rows_all,
        mode: mode_word(mode),
        saturated,
        core_us,
        applied: s.applied,
        prompt: false,
        reading: None,
    }
}

fn run(steering: Arc<Steering>, setup: SteerSetup, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>) {
    let rule = setup.rule;
    let trigger = setup.trigger as usize;
    let per_request = steer_rows_per_request(setup.layers).max(1);
    let mut lanes = vec![LaneCtl::default(); setup.lanes as usize];
    let mut seen = steering.version();
    let mut dead = false;
    let mut differed = false;
    // gives a lane its mode on the core and in the model
    let tell = |c: &mut CoreLink, l: &mut LaneCtl, i: usize, ctl: Control, begin: bool| -> bool {
        let (mode, dose) = ctl.lane();
        l.lane = (mode, dose);
        l.model.ctl(&rule, mode, dose, begin);
        setup.ctl(c, Some(i as u32), mode, dose, begin).is_ok()
    };
    while let Ok(job) = crate::threads::recv(&rx) {
        if matches!(job, Job::Quit) {
            return;
        }
        let Ok(mut c) = core.lock() else { return };
        // a core verified anew since steering started is given its configuration again (its
        // lanes then start released, as the model's do)
        if c.usable() && !c.may_work() {
            super::cores::configure_again(&mut c, "steering", |c| setup.configure(c));
            for l in &mut lanes {
                l.model = SteerLane::default();
            }
        }
        dead = dead || !c.may_work();
        // a change of the live control reaches every lane with a request before its next rows
        let now = steering.version();
        if now != seen && !dead {
            seen = now;
            let live = steering.control();
            for (i, l) in lanes.iter_mut().enumerate() {
                if l.active {
                    let ctl = control_for(&live, l.ask.as_ref(), &steering);
                    if ctl.lane() != l.lane && !tell(&mut c, l, i, ctl, false) {
                        dead = true;
                        break;
                    }
                }
            }
        }
        match job {
            Job::Quit => return,
            Job::Begin { lane, ask } => {
                let Some(l) = lanes.get_mut(lane) else { continue };
                l.active = true;
                l.ask = ask;
                if !dead {
                    let ctl = control_for(&steering.control(), ask.as_ref(), &steering);
                    dead = !tell(&mut c, l, lane, ctl, true);
                }
            }
            Job::End { lane } => {
                let Some(l) = lanes.get_mut(lane) else { continue };
                l.active = false;
                l.ask = None;
                if !dead && l.lane.0 != fw::SM_OFF {
                    let off = Control { enabled: false, ..steering.control() };
                    dead = !tell(&mut c, l, lane, off, false);
                }
            }
            Job::Prompt(pj) => {
                let Some(l) = lanes.get_mut(pj.lane) else {
                    let _ = pj.reply.send(None);
                    continue;
                };
                if dead || pj.claim.taken() {
                    let _ = pj.reply.send(None);
                    continue;
                }
                // (one buffer: the trigger layer's rows. The other layers' cells of this answer
                // are not readings of their layers and are not reported.) The row is named by its
                // own address, as row 0: a prefill tile has more rows than a step's tensor, and
                // the core takes row numbers of a step's tensor only.
                let at = prompt_row_addr(pj.addr, pj.stride, pj.row);
                let alpha_in = l.model.alpha;
                // (a prompt reading's answer is one cell, against its own direction and threshold)
                let (cell_at, rule, answer) = match pj.reading {
                    Some(i) => (0, rule.with_threshold(setup.read_thr[i]), setup.read(&mut c, i as u64, at, pj.stride, pj.lane as u32)),
                    None => (trigger, rule, setup.step(&mut c, &vec![at; setup.layers as usize], pj.stride, &[0], pj.lane as u32, true)),
                };
                match answer {
                    Ok((step, ack)) => {
                        let cell = step.cells.first().and_then(|r| r.get(cell_at)).copied().unwrap_or_default();
                        let (doses, fired) = replay(&mut l.model, &rule, &[cell.dot]);
                        if !agrees(&l.model, &step) && !differed {
                            differed = true;
                            eprintln!("[nic] steering: the core's rule and the engine's model of it differ on lane {} at the prompt boundary", pj.lane);
                        }
                        let core_us = (f64::from(ack.value) / CORE_HZ * 1e6) as f32;
                        let p = &steering.patch;
                        let read = PromptRead { dot: p.prompt_reading(pj.reading, cell.dot), norm: p.norm(cell.norm), armed: step.armed, core_us };
                        if let Some(t) = &pj.tap {
                            // one row, the trigger layer's reading in its place among the layers;
                            // unread layers stay `None` (JSON `null`) so callers distinguish them from 0.0
                            let mut dot = vec![None; setup.layers as usize];
                            let mut norm = vec![None; setup.layers as usize];
                            dot[trigger] = Some(read.dot);
                            norm[trigger] = Some(read.norm);
                            if pj.reading.is_some() {
                                // (the trigger layer's own reading of the row, which says what the
                                // projection takes out of it: read, not run through the rule)
                                match setup.step(&mut c, &vec![at; setup.layers as usize], pj.stride, &[0], pj.lane as u32, false) {
                                    Ok((own, _)) => dot[trigger] = Some(own.cells.first().and_then(|r| r.get(trigger)).map_or(0.0, |c| p.reading(trigger, c.dot))),
                                    Err(_) => dead = !c.may_work(),
                                }
                            }
                            let frame = SteerFrame {
                                step: 0,
                                base: t.base(),
                                gen_from: 0,
                                dot: vec![dot],
                                norm: vec![norm],
                                alpha_in: dose_real(alpha_in),
                                alpha: doses.iter().map(|&d| dose_real(d)).collect(),
                                armed: step.armed,
                                fired,
                                fired_all: step.fired_all,
                                rows_all: step.rows_all,
                                mode: mode_word(l.lane.0),
                                saturated: ack.extra,
                                core_us,
                                // the dose the reply begins with: mode auto's is this row's verdict
                                applied: Some(if l.lane.0 == fw::SM_AUTO { crate::steer::verdict_dose(&steering.patch.rule, step.armed) } else { pj.applied }),
                                prompt: true,
                                reading: pj.reading.map(|i| (i, read.dot)),
                            };
                            // (a caller that stopped waiting has gone on without this reading)
                            if pj.claim.take() {
                                t.push(Item::Steer(frame));
                            }
                        }
                        let _ = pj.reply.send(Some(read));
                    }
                    Err(e) => {
                        eprintln!("[nic] steering: no reading of the prompt on lane {} ({e}); the request runs as if the rule had not armed", pj.lane);
                        dead = !c.may_work();
                        let _ = pj.reply.send(None);
                    }
                }
            }
            Job::Step(s) => {
                let t = s.tap.as_ref();
                let done = || {
                    if let Some(t) = t {
                        t.done();
                    }
                };
                let Some(l) = lanes.get_mut(s.lane) else {
                    done();
                    continue;
                };
                // a lane that is off, for a request that asked for no readout: nothing to do
                let idle = t.is_none() && l.lane.0 == fw::SM_OFF;
                if dead || idle || !v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
                    if !dead && !idle {
                        if let Some(t) = t {
                            t.note_stale(super::insight::Feature::Steer);
                        }
                    }
                    done();
                    continue;
                }
                let alpha_in = l.model.alpha;
                let (mut cells, mut doses, mut fired, mut sat, mut cycles) = (Vec::new(), Vec::new(), 0u32, 0u32, 0f64);
                let mut last = None;
                for rows in s.rows.chunks(per_request) {
                    match setup.step(&mut c, &s.taps, s.stride, rows, s.lane as u32, true) {
                        Ok((step, ack)) => {
                            let trig: Vec<i32> = step.cells.iter().map(|r| r[trigger].dot).collect();
                            let (d, f) = replay(&mut l.model, &rule, &trig);
                            if !agrees(&l.model, &step) && !differed {
                                differed = true;
                                eprintln!(
                                    "[nic] steering: the core's rule and the engine's model of it differ on lane {} (core: dose {} armed {} fired {} of {} rows; model: dose {} armed {} fired {} of {} rows)",
                                    s.lane, step.alpha_out, step.armed, step.fired_all, step.rows_all, l.model.alpha, l.model.armed, l.model.fired, l.model.rows
                                );
                            }
                            doses.extend(d);
                            fired += f;
                            sat += ack.extra;
                            cycles += f64::from(ack.value);
                            cells.extend(step.cells.iter().cloned());
                            last = Some(step);
                        }
                        Err(_) => {
                            dead = !c.may_work();
                            last = None;
                            break;
                        }
                    }
                }
                if let (Some(last), Some(t)) = (last, t) {
                    if v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
                        let core_us = (cycles / CORE_HZ * 1e6) as f32;
                        t.push(Item::Steer(frame(&steering, &s, &cells, alpha_in, &doses, &last, fired, l.lane.0, sat, core_us)));
                    } else {
                        t.note_stale(super::insight::Feature::Steer);
                    }
                }
                done();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steer::tests::file;
    use crate::steer::{Mode, SteerPatch};

    fn steering() -> Steering {
        Steering::new(SteerPatch::parse(&file(24, &[3, 9], ",\"trigger_layer\":9")).unwrap())
    }

    #[test]
    fn a_prompt_boundary_is_settled_by_one_side() {
        let c = Claim::default();
        assert!(!c.taken());
        assert!(c.take());
        assert!(c.taken() && !c.take());
    }

    #[test]
    fn a_requests_own_control_lies_over_the_live_one() {
        let s = steering();
        let live = s.control();
        assert_eq!(control_for(&live, None, &s).lane(), (fw::SM_OFF, 0));
        let ask = Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(0.25) };
        assert_eq!(control_for(&live, Some(&ask), &s).lane(), (fw::SM_MANUAL, 64));
        // a dose the patch does not take leaves the live control in force
        let bad = Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(9.0) };
        assert_eq!(control_for(&live, Some(&bad), &s), live);
        // the live control on, a request that turns it off for itself
        s.set(&Ask { enabled: Some(true), ..Ask::default() }).unwrap();
        let off = Ask { enabled: Some(false), ..Ask::default() };
        assert_eq!(control_for(&s.control(), Some(&off), &s).lane(), (fw::SM_OFF, 0));
        assert_eq!(control_for(&s.control(), None, &s).lane(), (fw::SM_AUTO, 0));
    }

    #[test]
    fn the_model_replays_a_step_row_by_row_and_agrees_with_the_cores_answer() {
        let rule = SteerRule { on: 100, off: 50, alpha: 230, ramp: 100, hold: 0 };
        let mut m = SteerLane::default();
        m.ctl(&rule, fw::SM_AUTO, 0, true);
        let (doses, fired) = replay(&mut m, &rule, &[0, 200, 75, 10, 10, 10]);
        assert_eq!(doses, vec![0, 100, 200, 100, 0, 0]);
        assert_eq!(fired, 1);
        let core = SteerStep { alpha_in: 0, alpha_out: 0, armed: false, fired: 1, fired_all: 1, rows_all: 6, epoch: 4, cells: Vec::new() };
        assert!(agrees(&m, &core));
        assert!(!agrees(&m, &SteerStep { alpha_out: 30, ..core.clone() }));
        assert!(!agrees(&m, &SteerStep { rows_all: 5, ..core }));
        // a lane in mode manual keeps its dose; its rows are counted
        m.ctl(&rule, fw::SM_MANUAL, 128, true);
        assert_eq!(replay(&mut m, &rule, &[500, 500]), (vec![128, 128], 0));
        assert_eq!(m.rows, 2);
    }

    #[test]
    fn a_frame_carries_real_numbers_for_every_row_and_layer() {
        let s = steering();
        let job = StepJob { lane: 0, tap: None, launch: 0, ring: 2, step: 7, taps: vec![0, 0], stride: 48, rows: vec![0, 1], gen_from: 12, base: 0, applied: Some(0.75) };
        let cells = vec![
            vec![SteerCell { dot: 1000, norm: 16 }, SteerCell { dot: -500, norm: 64 }],
            vec![SteerCell { dot: 0, norm: 0 }, SteerCell { dot: 250, norm: 4 }],
        ];
        let last = SteerStep { alpha_in: 0, alpha_out: 256, armed: true, fired: 1, fired_all: 3, rows_all: 14, epoch: 9, cells: cells.clone() };
        let f = frame(&s, &job, &cells, 0, &[128, 256], &last, 1, fw::SM_AUTO, 2, 38.5);
        assert_eq!((f.step, f.gen_from, f.base), (7, 12, 0));
        assert_eq!((f.dot.len(), f.dot[0].len(), f.norm[1].len()), (2, 2, 2));
        assert_eq!(f.dot[0][0], Some(s.patch.reading(0, 1000)));
        assert_eq!(f.dot[0][1], Some(s.patch.reading(1, -500)));
        // sqrt(16 * 16) values of 2^(128 - 134)
        assert_eq!(f.norm[0][0], Some(16.0 / 64.0));
        assert_eq!((f.alpha_in, f.alpha.clone()), (0.0, vec![0.5, 1.0]));
        assert_eq!((f.armed, f.fired, f.fired_all, f.rows_all, f.mode, f.saturated, f.core_us), (true, 1, 3, 14, "auto", 2, 38.5));
        assert_eq!((mode_word(fw::SM_OFF), mode_word(fw::SM_MANUAL)), ("off", "manual"));
        // the dose the step's projection ran with rides on the frame; a step frame is no prompt frame
        assert_eq!((f.applied, f.prompt), (Some(0.75), false));
    }

    #[test]
    fn the_prompt_row_is_named_by_its_own_address() {
        // row 0 is the buffer's start; a later row lies whole rows further, inside a tile of
        // more rows than a step's tensor has (the core takes no such row number)
        assert_eq!(prompt_row_addr(0x1000, 7680, 0), 0x1000);
        let rows = 256u64;
        assert!(rows > fw::MAX_STEP_ROWS);
        let last = prompt_row_addr(0x1000, 7680, (rows - 1) as u32);
        assert_eq!(last, 0x1000 + 255 * 7680);
        // the row the core reads (hidden * 2 bytes) ends at the buffer's end
        assert_eq!(last + 3840 * 2, 0x1000 + rows * 7680);
        assert_eq!(last % 4, 0);
    }
}

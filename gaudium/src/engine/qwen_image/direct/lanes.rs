//! One resident owner batches timesteps. Optional QKV and MLP pairing
//! share a scheduler and leave the attention context private to each lane.
use super::*;
use crate::core::lanes::LaneTable;
use crate::live_report::LiveReporter;
use crate::engine::{
    graph_shared::{lane_views, LaneJobView},
    MAX_LANES,
};
use std::sync::Arc;

pub(super) fn pair_enabled(lanes: usize, value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value.map(|v| v.to_str()) {
        None | Some(Some("0")) => Ok(false),
        Some(Some("1")) => Ok(lanes > 1),
        _ => Err("GAUDIUM_IMAGE_PAIR_MLP and GAUDIUM_IMAGE_PAIR_QKV must be 0 or 1".into()),
    }
}

// TODO(proof #1217): pair each eligible batch row at most once, retaining both the physical lane and compact gain index.
fn pairs(
    indices: &[usize],
    mixed: bool,
    mut tokens: impl FnMut(usize) -> usize,
) -> Vec<[(usize, usize); 2]> {
    let mut waiting = BTreeMap::new();
    let mut pairs = vec![];
    for (row, &lane) in indices.iter().enumerate() {
        let n = tokens(lane);
        if let Some(other) = waiting.remove(&n) {
            pairs.push([other, (lane, row)]);
        } else {
            waiting.insert(n, (lane, row));
        }
    }
    if mixed {
        // Prefer equal row counts. Pair the remaining requests by arrival.
        let mut rest = waiting.into_values().collect::<Vec<_>>();
        rest.sort_unstable_by_key(|&(_, row)| row);
        pairs.extend_from_slice(rest.as_chunks::<2>().0);
    }
    pairs
}

#[derive(Default)]
enum Step {
    #[default]
    Pending,
    Paired(Option<Observation>),
}

// TODO(proof #1217): an interrupted pair publishes neither result. Replay only live members from the unchanged source latent.
fn stage_pair(
    ready: &mut [Step],
    pair: [(usize, usize); 2],
    result: Result<[Option<Observation>; 2]>,
) -> Result<()> {
    match result {
        Ok(samples) => {
            for ((lane, _), sample) in pair.into_iter().zip(samples) {
                ready[lane] = Step::Paired(sample);
            }
        }
        Err(e) if cancelled(&e) => {}
        Err(e) => return Err(e),
    }
    Ok(())
}

pub(crate) struct ImageJob {
    pub request: Request,
    pub prepared: Prepared,
    pub cancel: Arc<dyn Fn() -> bool + Send + Sync>,
    pub progress: Box<dyn FnMut(usize, Option<Observation>) -> Result<()> + Send>,
    pub done: Box<dyn FnOnce(Result<Vec<u8>>) + Send>,
}

// TODO(proof #1217): every admitted lane has a KV bank, a target and one row within the timestep tile.
pub(super) fn count(n: u64, direct: bool) -> Result<usize> {
    if !(1..=MAX_LANES).contains(&n) || (n > 1 && !direct) {
        return Err(format!(
            "image --parallel requires 1..={MAX_LANES} and --kernels above 1"
        ));
    }
    Ok(n as usize)
}

// TODO(proof #1217): charge all simultaneous prefixes, references and workspaces before the single owner opens.
fn host_sum(mut bytes: impl Iterator<Item = u64>) -> Result<u64> {
    bytes.try_fold(0u64, |sum, b| {
        sum.checked_add(b)
            .ok_or_else(|| "image batch host budget overflow".into())
    })
}

impl Model {
    pub(crate) fn admit_lane(&self, jobs: &[ImageJob], next: &Prepared) -> Result<()> {
        if jobs.len() >= self.lanes {
            return Err("invalid image batch size".into());
        }
        crate::hostmem::check_load(&[crate::hostmem::Stage {
            what: "image lanes",
            keeps: host_sum(
                jobs.iter()
                    .map(|j| j.prepared.host)
                    .chain([next.host, self.scale_bytes()]),
            )?,
            scratch: 2 << 30,
        }])
    }
}

enum Action<'a> {
    Project(&'a [usize]),
    Step { lane: usize, row: usize },
}
struct Rounds<'a> {
    live: &'a LiveReporter,
    table: LaneTable,
    step: usize,
}
impl<'a> Rounds<'a> {
    fn new(n: usize, live: &'a LiveReporter) -> Self {
        Self {
            live,
            table: LaneTable::new(n),
            step: 0,
        }
    }

    // TODO(proof #1217): the reported count includes each admitted, unreleased image lane exactly once.
    fn admit(&mut self, i: usize, prompt: usize) -> Result<()> {
        self.table.admit(i, false).map_err(err)?;
        self.live.begin_lane(i, prompt as u64, "flow", self.table.busy() as usize);
        Ok(())
    }

    fn retire(&mut self, i: usize, success: bool) -> Result<()> {
        if success {
            self.table.finish(i)
        } else {
            self.table.fail(i)
        }
        .map_err(err)?;
        self.table.release(i).map_err(err)?;
        self.live.lane_view(&lane_views(&self.table, self.table.len(), |_| None));
        Ok(())
    }

    // TODO(proof #1217): compact rows once before projection. A mid-round cancellation never renumbers later rows.
    fn advance(
        &mut self,
        mut apply: impl FnMut(usize, Action) -> Result<Option<bool>>,
    ) -> Result<()> {
        let batch = self.table.batch();
        if !batch.is_empty() {
            apply(self.step, Action::Project(&batch))?;
            for (row, i) in batch.into_iter().enumerate() {
                if let Some(success) = apply(self.step, Action::Step { lane: i, row })? {
                    self.retire(i, success)?;
                }
            }
            self.step += 1;
        }
        Ok(())
    }
}

/// Without a device error, every request of a group ends as a picture or cancelled.
fn group_summary(requests: usize, pictures: usize, sound: bool) -> String {
    let cancelled = if sound { requests - pictures } else { 0 };
    format!("image group requests={requests} pictures={pictures} cancelled={cancelled} failed={}", !sound)
}

#[test]
fn a_group_accounts_for_every_request() {
    // tools/bench/image_replay_check.py reads this line.
    assert_eq!(group_summary(3, 1, true), "image group requests=3 pictures=1 cancelled=2 failed=false");
    assert_eq!(group_summary(2, 1, false), "image group requests=2 pictures=1 cancelled=0 failed=true");
}

pub(crate) fn cancelled(e: &str) -> bool {
    matches!(
        e,
        "image request cancelled" | "cancelled during reference encoding"
    )
}

fn pair_cancel<'a>(left: &'a ImageJob, right: &'a ImageJob) -> impl Fn() -> bool + Sync + 'a {
    let (a, b) = (&left.cancel, &right.cancel);
    move || a() || b()
}

// The cohort owns admission, compact modulation rows, replay and completion.
// Only conditioning, projections and readout require the resident device.
trait BatchOps {
    fn start_lane(&mut self, i: usize, job: &ImageJob) -> Result<()>;
    fn batch_time(&mut self, sigmas: &[f32]) -> Result<()>;
    fn pair_step(
        &mut self,
        step: usize,
        pair: [(usize, usize); 2],
        jobs: &[Option<ImageJob>],
    ) -> Result<[Option<Observation>; 2]>;
    fn denoise_lane(
        &mut self,
        i: usize,
        row: usize,
        step: usize,
        job: &ImageJob,
        paired: Step,
    ) -> Result<Option<Observation>>;
    fn finish_lane(&mut self, i: usize, job: &ImageJob) -> Result<Vec<u8>>;
}

impl BatchOps for ResidentSession<'_> {
    fn batch_time(&mut self, sigmas: &[f32]) -> Result<()> {
        self.device(0, &|| false).0.batch_time(sigmas)
    }

    fn start_lane(&mut self, i: usize, job: &ImageJob) -> Result<()> {
        let vision = self.vision;
        let (mut dev, cache, _) = self.device(i, &*job.cancel);
        dev.check()?;
        let r = &job.request;
        let prefix = dev.condition_prompt(vision, &mut cache[i], &job.prepared.prompt, r)?;
        dev.start_target(
            prefix,
            r,
            &dit::noise(r.seed, r.tokens() * Z),
            &job.prepared.sigmas,
        )
    }

    fn pair_step(
        &mut self,
        step: usize,
        pair: [(usize, usize); 2],
        jobs: &[Option<ImageJob>],
    ) -> Result<[Option<Observation>; 2]> {
        let [(a, ar), (b, br)] = pair;
        let left = jobs[a].as_ref().unwrap();
        let right = jobs[b].as_ref().unwrap();
        let cancel = pair_cancel(left, right);
        let (mut dev, caches, _) = self.device(a, &cancel);
        dev.check()?;
        let mut samples = [dev.sample(), dev.sample()];
        let [first, second] = &mut samples;
        let delta = |job: &ImageJob| job.prepared.sigmas[step + 1] - job.prepared.sigmas[step];
        dev.owner.live.set_phase(
            "decode",
            format!("lanes {a},{b} denoising step {}", step + 1),
        );
        dev.denoise_pair(
            [left.request.tokens(), right.request.tokens()],
            step,
            [
                direct_flow::Member {
                    lane: a,
                    row: ar,
                    delta: delta(left),
                    prefix: &caches[a].as_ref().ok_or("missing lane prefix")?.1,
                    trace: first.as_mut().map(|(_, v)| v),
                },
                direct_flow::Member {
                    lane: b,
                    row: br,
                    delta: delta(right),
                    prefix: &caches[b].as_ref().ok_or("missing lane prefix")?.1,
                    trace: second.as_mut().map(|(_, v)| v),
                },
            ],
        )?;
        Ok(samples.map(|s| dev.observation(s)))
    }

    fn denoise_lane(
        &mut self,
        i: usize,
        row: usize,
        step: usize,
        job: &ImageJob,
        paired: Step,
    ) -> Result<Option<Observation>> {
        let live = &self.owner.live;
        let (mut dev, cache, _) = self.device(i, &*job.cancel);
        dev.check()?;
        dev.mod_row = Some(row);
        let r = &job.request;
        let grid = &job.prepared.sigmas;
        let total = grid.len() - 1;
        let observation = if let Step::Paired(sample) = paired {
            sample
        } else {
            let prefix = &cache[i].as_ref().ok_or("missing lane prefix")?.1;
            let mut sample = dev.sample();
            live.set_phase("decode", format!("lane {i} denoising {}/{total}", step + 1));
            dev.denoise(
                prefix,
                r.tokens(),
                step,
                grid[step + 1] - grid[step],
                sample.as_mut().map(|(_, v)| v),
            )?;
            dev.observation(sample)
        };
        Ok(observation)
    }

    fn finish_lane(&mut self, i: usize, job: &ImageJob) -> Result<Vec<u8>> {
        let (mut dev, _, _) = self.device(i, &*job.cancel);
        dev.check()?;
        let r = &job.request;
        let latent = dev.finish_target(r.tokens(), job.prepared.steps())?;
        let png = vae::decode(&mut dev, r, latent)?;
        dev.check()?;
        Ok(png)
    }
}

impl ResidentSession<'_> {
    pub(crate) fn render_batch(&mut self, batch: Vec<ImageJob>) -> Result<()> {
        if self.flow.is_none() {
            return Err("image lanes require Direct flow".into());
        }
        self.model.dispatch_batch(&self.owner.live, self, batch)
    }
}

impl Model {
    fn dispatch_batch(
        &self,
        live: &LiveReporter,
        device: &mut impl BatchOps,
        batch: Vec<ImageJob>,
    ) -> Result<()> {
        if self.lanes <= 1 || batch.len() > self.lanes || batch.is_empty() {
            return Err("invalid image resident batch".into());
        }
        let requests = batch.len();
        let mut rounds = Rounds::new(self.lanes, live);
        let mut jobs: Vec<_> = batch.into_iter().map(Some).collect();
        let mut completed = 0;
        let mut ready = [const { Step::Pending }; MAX_LANES as usize];
        let result = (|| -> Result<()> {
            for (i, slot) in jobs.iter_mut().enumerate() {
                let j = slot.as_ref().unwrap();
                rounds.admit(i, j.prepared.prompt.ids.len())?;
                match device.start_lane(i, j) {
                    Ok(()) => rounds.table.prefilled(i).map_err(err)?,
                    Err(e) if cancelled(&e) => {
                        (slot.take().unwrap().done)(Err(e));
                        rounds.retire(i, false)?;
                    }
                    Err(e) => return Err(e),
                }
            }
            while rounds.table.busy() > 0 {
                for i in rounds.table.batch() {
                    if (jobs[i].as_ref().unwrap().cancel)() {
                        (jobs[i].take().unwrap().done)(Err("image request cancelled".into()));
                        rounds.retire(i, false)?;
                    }
                }
                live.lane_view(&lane_views(&rounds.table, self.lanes, |i| {
                    jobs.get(i)?.as_ref().map(|j| LaneJobView {
                        id: i as u64,
                        prompt_tokens: j.prepared.prompt.ids.len() as u64,
                        generated: rounds.step as u64,
                        ..Default::default()
                    })
                }));
                rounds.advance(|step, action| match action {
                    Action::Project(indices) => {
                        let sigmas = indices
                            .iter()
                            .map(|&i| jobs[i].as_ref().unwrap().prepared.sigmas[step])
                            .collect::<Vec<_>>();
                        // No single client owns the shared projections.
                        device.batch_time(&sigmas)?;
                        if (self.pair_mlp || self.pair_qkv) && indices.len() > 1 {
                            for pair in pairs(indices, self.pair_qkv, |i| {
                                jobs[i].as_ref().unwrap().request.tokens()
                            }) {
                                stage_pair(&mut ready, pair, device.pair_step(step, pair, &jobs))?;
                            }
                        }
                        Ok(None)
                    }
                    Action::Step { lane: i, row } => {
                        let job = jobs[i].as_mut().unwrap();
                        let paired = std::mem::take(&mut ready[i]);
                        let run = || -> Result<Option<Vec<u8>>> {
                            if (job.cancel)() {
                                return Err("image request cancelled".into());
                            }
                            let sample = device.denoise_lane(i, row, step, job, paired)?;
                            live.step(1, 0, 0);
                            (job.progress)(step + 1, sample)
                                .map_err(|_| "image request cancelled")?;
                            if step + 1 < job.prepared.steps() {
                                return Ok(None);
                            }
                            live.set_phase("decode", format!("lane {i} decoding RGBA"));
                            device.finish_lane(i, job).map(Some)
                        };
                        let output = match run() {
                            Ok(None) => return Ok(None),
                            Ok(Some(png)) => {
                                completed += 1;
                                Ok(png)
                            }
                            Err(e) if cancelled(&e) => Err(e),
                            Err(e) => return Err(e),
                        };
                        let success = output.is_ok();
                        (jobs[i].take().unwrap().done)(output);
                        Ok(Some(success))
                    }
                })?;
            }
            Ok(())
        })();
        if let Err(e) = &result {
            for j in jobs.into_iter().flatten() {
                (j.done)(Err(e.clone()));
            }
            let _ = rounds.table.fail_all();
            live.lane_view(&lane_views(&rounds.table, self.lanes, |_| None));
        }
        // The only sign outside of which requests shared a group and how it ended.
        crate::log_behind!("{}", group_summary(requests, completed, result.is_ok()));
        live.end_request_with(if result.is_err() {
            "error"
        } else if completed == 0 {
            "cancelled"
        } else {
            "complete"
        });
        live.set_phase("idle", "image weights resident");
        result
    }
}

#[test]
fn bounded_admission_and_private_state_budget() {
    assert_eq!(count(1, false).unwrap(), 1);
    assert!(count(2, false).is_err());
    assert!(count(0, true).is_err());
    assert!(count(MAX_LANES + 1, true).is_err());
    assert_eq!(count(MAX_LANES, true).unwrap(), 16);
    assert_eq!(host_sum([10, 11, 12].into_iter()).unwrap(), 33);
    assert!(host_sum([u64::MAX, 1].into_iter()).is_err());
    let [scratch, kv, norm] = direct_flow::budget(32, 1);
    let [many, banks, norms] = direct_flow::budget(32, 3);
    assert!(many > scratch && many < scratch * 3);
    assert_eq!(banks, kv * 3);
    assert_eq!(norms, norm);
}

#[test]
fn image_report_counts_active_lanes_after_a_cancelled_start() {
    let root = crate::engine::test_dir::TestDir::new("image_lanes");
    let live = LiveReporter::in_dir(&*root, "engine", "test", "engine", false);
    let mut rounds = Rounds::new(3, &live);
    let check = |running| {
        live.flush_for_test();
        let text = std::fs::read_to_string(live.path().unwrap()).unwrap();
        let record = crate::json::parse_json(&text).unwrap();
        assert_eq!(record.get("requests_running").unwrap().as_u64(), Some(running), "{text}");
    };
    rounds.admit(0, 4).unwrap();
    check(1);
    rounds.retire(0, false).unwrap();
    check(0);
    for i in 1..=2 {
        rounds.admit(i, 8).unwrap();
        check(i as u64);
        rounds.table.prefilled(i).unwrap();
    }
    rounds.retire(1, false).unwrap();
    check(1);
    rounds.retire(2, true).unwrap();
    check(0);
}

#[test]
fn unequal_jobs_cancel_and_compact_only_between_rounds() {
    let live = LiveReporter::disabled();
    let mut r = Rounds::new(4, &live);
    for i in 0..4 {
        r.admit(i, 4).unwrap();
        if i == 1 {
            r.retire(i, false).unwrap()
        } else {
            r.table.prefilled(i).unwrap()
        }
    }
    let mut batches = vec![];
    let mut steps = vec![];
    while r.table.busy() != 0 {
        r.advance(|s, a| match a {
            Action::Project(ids) => {
                batches.push(ids.to_vec());
                Ok(None)
            }
            Action::Step { lane, row } => {
                steps.push((s, lane, row));
                Ok(match lane {
                    0 => Some(false),
                    2 if s == 1 => Some(true),
                    3 if s == 2 => Some(true),
                    _ => None,
                })
            }
        })
        .unwrap();
    }
    assert_eq!(batches, [vec![0, 2, 3], vec![2, 3], vec![3]]);
    assert_eq!(
        steps,
        [
            (0, 0, 0),
            (0, 2, 1),
            (0, 3, 2),
            (1, 2, 0),
            (1, 3, 1),
            (2, 3, 0)
        ]
    );
    assert!(r.table.can_admit(true));
}

#[test]
fn opt_in_prefers_equal_rows_then_pairs_mixed_targets_after_compaction() {
    let on = Some(std::ffi::OsStr::new("1"));
    assert!(!pair_enabled(2, None).unwrap());
    assert!(!pair_enabled(1, on).unwrap());
    assert!(!pair_enabled(2, Some(std::ffi::OsStr::new("0"))).unwrap());
    assert!(pair_enabled(2, on).unwrap());
    assert!(pair_enabled(2, Some(std::ffi::OsStr::new("true"))).is_err());
    let tokens = [20, 127, 8, 128, 127, 128, 127];
    assert_eq!(
        pairs(&[1, 3, 4, 5, 6], false, |i| tokens[i]),
        [[(1, 0), (4, 2)], [(3, 1), (5, 3)]]
    );
    assert_eq!(
        pairs(&[1, 2, 3, 4, 6], true, |i| tokens[i]),
        [[(1, 0), (4, 3)], [(2, 1), (3, 2)]]
    );
    assert_eq!(pairs(&[3, 4], true, |i| tokens[i]), [[(3, 0), (4, 1)]]);
    assert!(pairs(&[1], false, |_| 64).is_empty());
    assert!(pairs(&[1, 3], false, |i| tokens[i]).is_empty());
}

#[test]
fn cancelled_pair_replays_only_the_survivor_and_never_masks_a_failure() {
    let [pair] = pairs(&[1, 3], true, |i| [0, 131, 0, 273][i])[..] else {
        panic!("missing mixed pair");
    };
    let mut ready = [const { Step::Pending }; 4];
    let live = LiveReporter::disabled();
    let mut rounds = Rounds::new(4, &live);
    for (i, _) in pair {
        rounds.admit(i, 4).unwrap();
        rounds.table.prefilled(i).unwrap();
    }
    let mut replay = vec![];
    rounds
        .advance(|_, action| match action {
            Action::Project(_) => {
                stage_pair(&mut ready, pair, Err("image request cancelled".into()))?;
                Ok(None)
            }
            Action::Step { lane: 1, .. } => Ok(Some(false)),
            Action::Step { lane, .. } => {
                if matches!(ready[lane], Step::Pending) {
                    replay.push(lane)
                }
                Ok(None)
            }
        })
        .unwrap();
    assert_eq!(replay, [3]);
    assert_eq!(rounds.table.batch(), [3]);
    assert!(stage_pair(&mut ready, pair, Err("release failed".into())).is_err());
    assert!(ready.iter().all(|s| matches!(s, Step::Pending)));
    let observation = Observation {
        layers: 1,
        first_row: vec![71],
        elapsed: std::time::Duration::ZERO,
    };
    stage_pair(&mut ready, pair, Ok([None, Some(observation)])).unwrap();
    assert!(matches!(ready[1], Step::Paired(None)));
    assert!(matches!(&ready[3],Step::Paired(Some(s)) if s.first_row==[71]));
    assert!(matches!(ready[0], Step::Pending) && matches!(ready[2], Step::Pending));
}

#[cfg(test)]
pub(crate) mod host;

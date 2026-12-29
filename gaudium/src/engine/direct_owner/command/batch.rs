//! Standalone lane commands. Parse and validate the whole input before
//! opening the device. The same servers as HTTP own scheduling and teardown.
mod records;
mod serial;
use super::{prompt, Replies};
use crate::dfusion::{Arguments, BatchTeacher};
use crate::engine::{
    direct_batch_worker::{BatchLaneAdmit, LaneServer, Opening, Reply, Serve},
    direct_close::Left,
    fp8_graph::WeightPrecision,
    EngineConfig, FeedHead, GenEngine, GenParams, GenReport, LaneFeed, LaneJob, LaneOut, LaneView,
};
use crate::tokenizer::Tokenizer;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Instant,
};

type Request = (String, Vec<i32>, u64);

pub(in crate::engine) struct Batch {
    pub tag: &'static str,
    pub model: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    pub h6: Option<PathBuf>,
    pub prompts: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub lanes: u32,
    pub max_ctx: u64,
    pub params: GenParams,
    pub seed_set: bool,
    /// Wait for both replies before admitting the next pair.
    pub paired: bool,
    pub precision: WeightPrecision,
    pub fp8_act: Option<PathBuf>,
    pub fp8_cache: Option<PathBuf>,
    pub dfusion: Option<Arguments>,
}

impl Batch {
    pub fn new(tag: &'static str, lanes: u32, max_new: u64) -> Self {
        Self {
            tag,
            lanes,
            max_ctx: 4096,
            model: None,
            kernels: None,
            h6: None,
            prompts: None,
            out: None,
            params: GenParams { max_new, seed: 42, ..Default::default() },
            seed_set: false,
            paired: false,
            precision: WeightPrecision::Auto,
            fp8_act: None,
            fp8_cache: None,
            dfusion: None,
        }
    }

    pub fn unknown(&self, flag: &str) -> String {
        format!("unknown --{}-direct-batch option: {flag}", self.tag)
    }

    // TODO(rusty-bends-overhaul): every lane has a bit in the shared u64 lane mask.
    pub fn parse(
        mut self,
        args: &[String],
        mut extra: impl FnMut(&mut Self, &str, &mut dyn FnMut() -> Reply<String>) -> Reply<()>,
    ) -> Reply<Self> {
        let mut args = args.iter();
        while let Some(flag) = args.next() {
            let mut value = || args.next().cloned().ok_or_else(|| format!("missing value for {flag}"));
            let bad = |err: std::num::ParseIntError| format!("bad {}: {err}", flag.trim_start_matches('-'));
            match flag.as_str() {
                "--model" => self.model = Some(value()?.into()),
                "--kernels" => self.kernels = Some(value()?.into()),
                "--h6" => self.h6 = Some(value()?.into()),
                "--prompts" => self.prompts = Some(value()?.into()),
                "--out" => self.out = Some(value()?.into()),
                "--lanes" | "--parallel" => self.lanes = value()?.parse().map_err(bad)?,
                "--max-ctx" => self.max_ctx = value()?.parse().map_err(bad)?,
                "--max-new" => self.params.max_new = value()?.parse().map_err(bad)?,
                "--temperature" => {
                    self.params.temperature = value()?.parse().map_err(|e| format!("bad temperature: {e}"))?
                }
                "--top-k" => self.params.top_k = value()?.parse().map_err(bad)?,
                "--top-p" => self.params.top_p = value()?.parse().map_err(|e| format!("bad top-p: {e}"))?,
                "--seed" => {
                    self.params.seed = value()?.parse().map_err(bad)?;
                    self.seed_set = true;
                }
                "--no-eos" => self.params.stop_on_eos = false,
                "--precision" => {
                    let v = value()?;
                    self.precision =
                        WeightPrecision::parse(&v).ok_or_else(|| format!("unknown --precision value: {v}"))?;
                }
                "--fp8-act" => self.fp8_act = Some(value()?.into()),
                "--fp8-cache" => self.fp8_cache = Some(value()?.into()),
                flag if flag.starts_with("--dfusion-") => self.dfusion.get_or_insert_default().set(flag, value()?)?,
                flag => extra(&mut self, flag, &mut value)?,
            }
        }
        if !(1..=64).contains(&self.lanes) {
            return Err(format!("--{}-direct-batch lanes must be 1..=64, got {}", self.tag, self.lanes));
        }
        crate::engine::qwen4::direct::validate_sampler(&self.params)?;
        Ok(self)
    }

    // TODO(rusty-bends-overhaul): each width is positive and adding a bonus token cannot overflow u64.
    pub fn widths(value: &str) -> Reply<Vec<u64>> {
        value
            .split(',')
            .map(|v| {
                v.parse::<u32>()
                    .ok()
                    .filter(|&n| n > 0)
                    .map(u64::from)
                    .ok_or_else(|| format!("invalid --draft-k width: {v}"))
            })
            .collect()
    }

    pub fn config(&self) -> Reply<(EngineConfig, &Path)> {
        let missing = |flag: &str| format!("--{}-direct-batch requires {flag}", self.tag);
        let model = self.model.clone().ok_or_else(|| missing("--model <dir>"))?;
        let kernels = self.kernels.clone().ok_or_else(|| missing("--kernels <dir>"))?;
        let h6 = self.h6.as_deref().ok_or_else(|| missing("--h6 <file>"))?;
        let mut cfg = EngineConfig::new(model, kernels);
        cfg.max_ctx = self.max_ctx;
        cfg.lanes = u64::from(self.lanes);
        cfg.precision = self.precision;
        cfg.fp8_act = self.fp8_act.clone();
        cfg.fp8_cache = self.fp8_cache.clone();
        Ok((cfg, h6))
    }

    pub fn read(&self, vocab: u64, tokenizer: Option<&Tokenizer>) -> Reply<Vec<Request>> {
        self.rows(self.input()?, vocab, tokenizer)
    }

    fn input(&self) -> Reply<BufReader<File>> {
        let path = self.prompts.as_ref().ok_or_else(|| format!("--{}-direct-batch requires --prompts <file>", self.tag))?;
        File::open(path).map(BufReader::new).map_err(|e| format!("open {}: {e}", path.display()))
    }

    fn rows(&self, input: impl BufRead, vocab: u64, tokenizer: Option<&Tokenizer>) -> Reply<Vec<Request>> {
        let mut requests = Vec::new();
        self.scan(input, vocab, tokenizer, self.max_ctx, |row| requests.push(row))?;
        Ok(requests)
    }

    fn scan(&self, input: impl BufRead, vocab: u64, tokenizer: Option<&Tokenizer>, limit: u64, mut take: impl FnMut(Request)) -> Reply<()> {
        let mut any = false;
        for (idx, line) in input.lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if !line.trim().is_empty() {
                take(prompt(&line, idx, self.params.max_new, vocab, limit, tokenizer)?);
                any = true;
            }
        }
        if !any {
            return Err("no batch prompts".into());
        }
        Ok(())
    }

    pub fn tokens(&self, vocab: u64, bench: &[i32]) -> Reply<Vec<Request>> {
        if self.prompts.is_some() {
            return self.read(vocab, None);
        }
        Ok((0..self.lanes).map(|r| (format!("bench_{r}"), bench.to_vec(), self.params.max_new)).collect())
    }

    /// Use the HTTP worker launch for loads that need their own SCAL environment.
    /// This includes the wider command area for several lanes of routed experts.
    pub fn text(
        self,
        spec: Option<crate::engine::qwen3::spec::SpecConfig>,
        load: impl FnOnce(&EngineConfig, &Path) -> Reply<Box<dyn GenEngine>>,
    ) -> Reply<()> {
        if self.dfusion.is_some() {
            return Err(format!("--{}-direct-batch does not support DFusion", self.tag));
        }
        let (mut cfg, h6) = self.config()?;
        crate::engine::direct_hbm::check_single_worker_placement(&cfg)?;
        cfg.spec = spec;
        let vocab = crate::engine::model_spec(&cfg.model_dir)?.vocab;
        let tok = Tokenizer::from_model_dir(&cfg.model_dir).ok();
        let requests = self.read(vocab, tok.as_ref())?;
        for (id, ids, n) in &requests {
            check_room(id, ids.len(), *n, cfg.max_ctx)?;
        }
        drop(tok);
        let engine = load(&cfg, h6)?;
        self.with_engine(engine, requests, None, Queue::serve)
    }

    fn with_engine<'a>(
        &'a self,
        mut engine: Box<dyn GenEngine>,
        requests: Vec<Request>,
        teacher: Option<&'a BatchTeacher>,
        serve: impl FnOnce(Queue<'a>, &mut dyn GenEngine) -> Reply<()>,
    ) -> Reply<()> {
        let teardown = engine.teardown_status().ok_or("missing Direct-SCAL teardown status")?;
        let run = Queue::new(self, requests, teacher).and_then(|q| serve(q, engine.as_mut()));
        drop(engine);
        let close = teardown
            .lock()
            .map_err(|_| "Direct-SCAL teardown status poisoned".to_owned())
            .and_then(|mut s| s.take().map_or(Ok(()), Err));
        crate::engine::direct_owner::finish_command(run, close)
    }

    pub fn run(
        mut self,
        cfg: &EngineConfig,
        requests: Vec<Request>,
        open: impl FnOnce(Opening<'_>, Serve<'_>) -> Reply<()>,
    ) -> Reply<()> {
        crate::engine::direct_hbm::check_in_process_placement(cfg)?;
        let teacher = BatchTeacher::open(self.dfusion.take().unwrap_or_default(), cfg, None)?;
        let h6 = self.h6.as_deref().ok_or("missing --h6")?;
        let mut requests = Some(requests);
        open(Opening { cfg, h6, lanes: self.lanes, parent: None }, &mut |server| {
            let requests = requests.take().ok_or("the lanes were served twice")?;
            self.drive(server, requests, teacher.as_ref()).map(|()| Left::Whole)
        })
    }

    fn drive(&self, server: &mut dyn LaneServer, requests: Vec<Request>, teacher: Option<&BatchTeacher>) -> Reply<()> {
        let mut queue = Queue::new(self, requests, teacher)?;
        if self.tag == "q4" {
            queue.live(server.hbm_bytes());
        }
        let foreground = teacher.map(BatchTeacher::foreground);
        let mut steps = 0u64;
        loop {
            if crate::signals::term_requested() {
                return Err("stop requested during Direct batch".into());
            }
            let mut admits = Vec::new();
            // TODO(rusty-bends-overhaul): in paired mode only an empty queue of replies admits a pair.
            let slots = if self.paired && !queue.replies.empty() { 0 } else { self.lanes as usize };
            for lane in 0..slots {
                if queue.replies.vacant(lane) {
                    if let Some((_, a)) = queue.admit(lane)? {
                        admits.push(a);
                    }
                }
            }
            if queue.replies.empty() {
                break;
            }
            steps += 1;
            for (lane, rep) in step(server, admits)? {
                queue.complete(lane, lane, steps, &rep)?;
            }
        }
        queue.summary(steps);
        drop(foreground);
        if let Some(t) = teacher {
            t.finish_steps(|first| {
                let admits =
                    first.into_iter().map(|(prompt, params)| BatchLaneAdmit { lane: 0, prompt, params }).collect();
                step(server, admits)
            })?;
        }
        Ok(())
    }
}

/// The queue owns request identity and seeds. A local server uses its lane as the
/// reply slot. A worker chooses its own lane after taking a job, so its slot
/// follows the job through the completion callback.
struct Queue<'a> {
    batch: &'a Batch,
    requests: std::iter::Enumerate<std::vec::IntoIter<Request>>,
    replies: Replies<'a>,
    start: Instant,
    completed: usize,
    total_prompt: u64,
    total_gen: u64,
}

impl<'a> Queue<'a> {
    fn new(batch: &'a Batch, requests: Vec<Request>, teacher: Option<&'a BatchTeacher>) -> Reply<Self> {
        Ok(Self {
            batch,
            requests: requests.into_iter().enumerate(),
            replies: Replies::new(batch.lanes as usize, teacher, batch.out.as_deref())?,
            start: Instant::now(),
            completed: 0,
            total_prompt: 0,
            total_gen: 0,
        })
    }

    fn admit(&mut self, slot: usize) -> Reply<Option<(u64, BatchLaneAdmit)>> {
        let Some((idx, row)) = self.requests.next() else { return Ok(None) };
        Ok(Some((idx as u64, self.assign(slot, idx, row)?)))
    }

    fn assign(&mut self, slot: usize, idx: usize, (id, prompt, max_new): Request) -> Reply<BatchLaneAdmit> {
        self.replies.assign(slot, id, &prompt)?;
        let seed = self.batch.params.seed ^ ((idx as u64) << 16);
        let params = GenParams { max_new, seed, ..self.batch.params.clone() };
        Ok(BatchLaneAdmit { lane: slot, prompt, params })
    }

    fn live(&self, hbm: [u64; 5]) {
        eprintln!("{}", records::live(self.batch.lanes, self.batch.max_ctx, self.batch.paired, hbm));
    }

    fn complete(&mut self, slot: usize, lane: usize, step: u64, rep: &GenReport) -> Reply<()> {
        let id = self.replies.complete(slot, rep)?;
        let times = [rep.ttft_ms, rep.prefill_tok_s, rep.decode_ms, rep.decode_tok_s];
        eprintln!("{}", records::lane(self.batch.tag, lane, rep.prompt_tokens, rep.generated_tokens.len(), times));
        if self.batch.tag == "q4" {
            eprintln!("{}", records::reply(
                lane, &crate::json::quote_json(&id), step, rep.launches, rep.draft_accepted, rep.drafted, rep.stopped_by_eos,
            ));
        }
        self.completed += 1;
        self.total_prompt += rep.prompt_tokens as u64;
        self.total_gen += rep.generated_tokens.len() as u64;
        Ok(())
    }

    fn summary(&self, steps: u64) {
        let Self { completed, total_prompt, total_gen, .. } = self;
        let wall_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        eprintln!("{}", records::summary(self.batch.tag, *completed, steps, *total_prompt, *total_gen, wall_ms));
    }

    fn serve(self, engine: &mut dyn GenEngine) -> Reply<()> {
        let mut feed = WorkerFeed::new(self);
        let run = engine.serve_lanes(&mut feed);
        feed.drain();
        if let Some(error) = feed.error {
            return Err(error);
        }
        run?;
        if !feed.queue.replies.empty() || feed.queue.requests.len() != 0 {
            return Err("Direct batch ended with unanswered requests".into());
        }
        Ok(())
    }
}

type Completion = (usize, usize, Reply<GenReport>);

/// A worker callback must never block on the output file. Collect its reports
/// at the next scheduling boundary, before allowing a reply slot to be reused.
struct WorkerFeed<'a> {
    queue: Queue<'a>,
    send: mpsc::Sender<Completion>,
    recv: mpsc::Receiver<Completion>,
    cancel: Arc<AtomicBool>,
    error: Option<String>,
}

impl<'a> WorkerFeed<'a> {
    fn new(queue: Queue<'a>) -> Self {
        let (send, recv) = mpsc::channel();
        Self { queue, send, recv, cancel: Arc::default(), error: None }
    }

    // TODO(rusty-bends-overhaul): the first failure stops admission and cancels all outstanding jobs.
    fn fail(&mut self, error: String) {
        self.error.get_or_insert(error);
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn drain(&mut self) {
        if crate::signals::term_requested() {
            self.fail("stop requested during Direct batch".into());
        }
        while let Ok((slot, lane, report)) = self.recv.try_recv() {
            if self.error.is_none() {
                if let Err(e) = report.and_then(|rep| self.queue.complete(slot, lane, 0, &rep)) {
                    self.fail(e);
                }
            }
        }
    }
}

impl LaneFeed for WorkerFeed<'_> {
    fn head(&mut self, idle: bool) -> FeedHead {
        self.drain();
        if self.error.is_none() && self.queue.requests.len() > 0 {
            FeedHead::Job { exclusive: false }
        } else if idle {
            FeedHead::End
        } else {
            FeedHead::Empty
        }
    }

    // TODO(rusty-bends-overhaul): each admitted job reserves a distinct reply slot until its Done.
    fn take(&mut self) -> Option<LaneJob> {
        let Some(slot) = (0..self.queue.batch.lanes as usize).find(|&i| self.queue.replies.vacant(i)) else {
            self.fail("Direct batch worker took too many requests".into());
            return None;
        };
        let (id, job) = match self.queue.admit(slot) {
            Ok(job) => job?,
            Err(e) => {
                self.fail(e);
                return None;
            }
        };
        let send = self.send.clone();
        let mut lane = slot;
        Some(LaneJob {
            id,
            prompt: job.prompt,
            params: job.params,
            images: None,
            audio: None,
            cancel: self.cancel.clone(),
            out: Box::new(move |event| match event {
                LaneOut::Started { lane: i, .. } => lane = i,
                LaneOut::Done(done) => {
                    let _ = send.send((slot, lane, done.report));
                }
                _ => {}
            }),
        })
    }

    fn lanes(&mut self, _: &[LaneView]) {
        self.drain();
    }
}

// TODO(rusty-bends-overhaul): prompt and reserved reply together fit the lane, without wrapping.
pub(in crate::engine) fn check_room(id: &str, len: usize, n: u64, ctx: u64) -> Reply<()> {
    if (len as u64).checked_add(n).is_none_or(|end| end > ctx) {
        return Err(format!("{id}: {len} prompt tokens and {n} new exceed the context of {ctx}"));
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): a refused lane cannot produce a later completion. End the batch
// before admitting another request or waiting for the refused lane.
fn step(server: &mut dyn LaneServer, admits: Vec<BatchLaneAdmit>) -> Reply<Vec<(usize, GenReport)>> {
    let result = server.step_lanes(admits, &[], Default::default())?;
    if let Some((lane, why)) = result.refused.first() {
        return Err(format!("Direct batch lane {lane} refused: {why}"));
    }
    Ok(result.dones)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        direct_batch_pick::HostRows,
        direct_batch_worker::{BatchLaneStepResult, Stepped},
    };

    fn cli(args: &str) -> Reply<Batch> {
        let args = args.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        Batch::new("test", 1, 64).parse(&args, |b, flag, _| Err(b.unknown(flag)))
    }

    #[test]
    fn batch_options_and_rows_are_checked_before_open() {
        let batch = cli("--model dir --kernels k --h6 file --lanes 4 --max-ctx 4096 --max-new 5 --seed 17 --temperature 0.7 --top-k 3 --top-p 0.9 --no-eos").unwrap();
        let (cfg, h6) = batch.config().unwrap();
        assert_eq!((cfg.max_ctx, cfg.lanes, h6), (4096, 4, Path::new("file")));
        let p = &batch.params;
        assert_eq!((p.temperature, p.top_k, p.top_p, p.seed, p.stop_on_eos), (0.7, 3, 0.9, 17, false));
        let tok = crate::tokenizer::test_tokenizer(&[]);
        let rows = r#"{"id":"first","prompt":"hello","max_new":2}

{"prompt_ids":[3,5]}"#;
        assert_eq!(
            batch.rows(rows.as_bytes(), 256, Some(&tok)).unwrap(),
            [("first".into(), tok.encode("hello", true), 2), ("req_2".into(), vec![3, 5], 5),]
        );
        assert!(batch.rows(rows.as_bytes(), 256, None).is_err());
        assert!(batch.rows(&b"\n"[..], 256, None).is_err());
        assert_eq!(cli("--parallel 64").unwrap().lanes, 64);
        for bad in ["--lanes 0", "--lanes 65", "--temperature NaN", "--top-p 2", "--seed", "--unsupported"] {
            assert!(cli(bad).is_err(), "{bad}");
        }
        assert_eq!(Batch::widths("4,2,1").unwrap(), [4, 2, 1]);
        for bad in ["", "2,0", "1,", "18446744073709551615"] {
            assert!(Batch::widths(bad).is_err());
        }
        assert!(check_room("a", 4, 4, 8).is_ok());
        assert!(check_room("a", 4, 5, 8).is_err());
        assert!(check_room("a", 4, u64::MAX, 8).is_err());
    }

    #[test]
    fn worker_completion_uses_the_request_slot_even_when_lane_order_differs() {
        use crate::engine::LaneDone;
        let batch = cli("--parallel 2 --seed 11").unwrap();
        let requests = (1..=4).map(|n| (n.to_string(), vec![42], n)).collect();
        let mut feed = WorkerFeed::new(Queue::new(&batch, requests, None).unwrap());
        let mut first = feed.take().unwrap();
        let mut second = feed.take().unwrap();
        (first.out)(LaneOut::Started { lane: 1, steps: true });
        (second.out)(LaneOut::Started { lane: 0, steps: true });
        let done = |report| LaneOut::Done(Box::new(LaneDone { report, vision: None, prefix: None, host_tier: None }));
        (second.out)(done(Ok(GenReport::default())));
        assert_eq!(feed.head(false), FeedHead::Job { exclusive: false });
        assert!(!feed.queue.replies.vacant(0) && feed.queue.replies.vacant(1));
        let third = feed.take().unwrap();
        assert_eq!((third.id, third.params.max_new, third.params.seed), (2, 3, 11 ^ (2 << 16)));
        (first.out)(done(Err("bad request".into())));
        assert_eq!(feed.head(false), FeedHead::Empty);
        assert!(third.cancel.load(Ordering::Relaxed));
        assert_eq!(feed.head(true), FeedHead::End);
        assert_eq!(feed.error.as_deref(), Some("bad request"));
        assert_eq!(feed.queue.completed, 1);
    }

    struct Pairs(usize);

    impl LaneServer for Pairs {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            let rows: Vec<_> = admits.iter().map(|a| (a.lane, a.params.max_new)).collect();
            let mut result = BatchLaneStepResult::default();
            match self.0 {
                0 => assert_eq!(rows, [(0, 1), (1, 2)]),
                1 | 3 => assert!(rows.is_empty()),
                2 => assert_eq!(rows, [(0, 3), (1, 4)]),
                _ => panic!("unexpected additional step"),
            }
            result.dones.push((self.0 % 2, GenReport::default()));
            self.0 += 1;
            Ok(result)
        }
    }

    #[test]
    fn pairs_wait_for_the_slower_reply_before_reusing_either_slot() {
        let mut batch = cli("--parallel 2").unwrap();
        batch.paired = true;
        let mut server = Pairs(0);
        batch.drive(&mut server, (1..=4).map(|n| (n.to_string(), vec![42], n)).collect(), None).unwrap();
        assert_eq!(server.0, 4);
    }

    struct Refill(usize);
    impl LaneServer for Refill {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn clear_all(&mut self) {}
        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
            let mut result = BatchLaneStepResult::default();
            match self.0 {
                0 => {
                    assert_eq!(admits.len(), 2);
                    assert_eq!(admits[0].params.seed, 17);
                    assert_eq!(admits[1].params.seed, 17 ^ (1 << 16));
                    result.dones.push((1, GenReport::default()));
                }
                1 => {
                    assert_eq!(admits.len(), 1);
                    let a = &admits[0];
                    assert_eq!((a.lane, a.params.seed, a.params.max_new), (1, 17 ^ (2 << 16), 3));
                    result.refused.push((1, "no room".into()));
                }
                _ => panic!("waited for a refused lane"),
            }
            self.0 += 1;
            Ok(result)
        }
    }

    #[test]
    fn shorter_jobs_refill_first_and_a_refusal_ends_the_batch() {
        let batch = cli("--parallel 2 --seed 17").unwrap();
        let requests = (1..=3).map(|n| (n.to_string(), vec![42], n)).collect();
        let err = batch.drive(&mut Refill(0), requests, None).unwrap_err();
        assert!(err.contains("lane 1 refused: no room"), "{err}");
    }

    #[test]
    fn text_batch_refuses_multi_card_pci_before_reading_model_or_spawning() {
        if std::env::var_os("TEST_TEXT_BATCH_MULTI_PCI_ALONE").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .env("TEST_TEXT_BATCH_MULTI_PCI_ALONE", "1")
                .env("GAUDIUM_CARDS", "01:00.0,02:00.0")
                .args(["--exact", std::thread::current().name().unwrap()])
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "{out:?}"
            );
            return;
        }
        let batch = cli("--model missing-model --kernels missing-kernels --h6 missing-h6").unwrap();
        let err = batch
            .text(None, |_, _| panic!("worker loader must not run on multi-card standalone batch"))
            .unwrap_err();
        assert!(err.contains("single-worker") && err.contains("2 cards"), "{err}");
    }
}

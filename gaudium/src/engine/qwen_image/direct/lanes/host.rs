//! Scripted device boundary for the HTTP tests. No runtime or weight files.
use super::*;
use std::sync::{mpsc, Mutex};

pub(crate) fn model(root: &Path, precision: WeightPrecision) -> Result<Model> {
    use crate::vision::test_util::{qwen38_vision_spec, QWEN38_27B_CONFIG};
    let mut text =
        crate::model_spec::ModelSpec::from_config_json(QWEN38_27B_CONFIG).map_err(err)?;
    text.stated_ctx = Some(262144);
    let schedule = if root.ends_with("turbo") {
        config::Schedule::Saved(vec![1., 0.97, 0.95, 0.92, 0.89, 0.84, 0.70, 0.41])
    } else {
        config::Schedule::Dynamic {
            base: 0.5,
            slope: 0.00005,
            terminal: 0.02,
        }
    };
    Ok(Model {
        lanes: 1,
        pair_qkv: false,
        pair_mlp: false,
        root: root.into(),
        config: Config {
            text,
            vision: qwen38_vision_spec(),
            layers: 32,
            mean: vec![0.; Z],
            std: vec![1.; Z],
            schedule,
        },
        weights: Weights::empty(precision),
        tokenizer: crate::tokenizer::test_tokenizer(&[
            ("<|im_start|>", true),
            ("<|im_end|>", true),
        ]),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    Open(String),
    Pair(usize, [usize; 2], bool, bool),
    Lane(usize, usize, usize, bool),
}

#[derive(Clone, Default)]
pub(crate) struct Probe {
    pub events: Arc<Mutex<Vec<Event>>>,
    pub interrupt: Arc<AtomicBool>,
    second_pair: Arc<Mutex<Option<mpsc::Sender<Event>>>>,
    held: Arc<Mutex<Option<Held>>>,
}

/// Where lane 0 is held once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Hold {
    /// Between the preparation and the dispatch of a projection of its prompt. Its fault is a
    /// program that cannot be released.
    Prompt,
    /// In the second step. Its fault is an observation that no record can hold.
    SecondStep,
}

struct Held {
    at: Hold,
    reached: mpsc::Sender<()>,
    /// Hold the lane until its request is asked to stop.
    until_stopped: bool,
    fault: bool,
}

impl Held {
    fn announce_and_hold(&self, cancel: &dyn Fn() -> bool) {
        let _ = self.reached.send(());
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while self.until_stopped && !cancel() {
            assert!(std::time::Instant::now() < until, "missing stop");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// A device without a card. Its projections take the way of `Device` through `Dispatch`.
struct Cardless<'a> {
    /// The look between preparation and dispatch.
    cancel: &'a dyn Fn() -> bool,
    stuck: bool,
    ran: usize,
    released: usize,
}

impl Dispatch for Cardless<'_> {
    type Program = ();
    fn ready(&self) -> Result<()> {
        if (self.cancel)() {
            return Err(CANCELLED.into());
        }
        Ok(())
    }
    fn execute(&mut self, _: &str, _: &()) -> Result<()> {
        self.ran += 1;
        Ok(())
    }
    fn release(&mut self, _: ()) -> Result<()> {
        self.released += 1;
        if self.stuck {
            return Err("release: queue timeout".into());
        }
        Ok(())
    }
}

/// One projection of a prompt that is prepared already.
fn prompt_projection(cancel: &dyn Fn() -> bool, stuck: bool) -> Result<()> {
    let mut device = Cardless {
        cancel,
        stuck,
        ran: 0,
        released: 0,
    };
    let place = Tile {
        key: "prompt.weight",
        first: 0,
        count: 4,
    };
    let result = device.run_projection(&place, ());
    assert_eq!(device.released, 1);
    // A failure names the projection, and a cancellation keeps its one text.
    match &result {
        Err(e) if e == CANCELLED => assert!(device.ran == 0 && !stuck),
        Err(e) => assert_eq!(e, "image projection prompt.weight at 0+4: release: queue timeout"),
        Ok(()) => assert_eq!(device.ran, 1),
    }
    result
}

impl Probe {
    /// Says when lane 0 is there, after the last look at its cancellation.
    pub fn hold(&self, at: Hold, until_stopped: bool, fault: bool) -> mpsc::Receiver<()> {
        let (reached, rx) = mpsc::channel();
        *self.held.lock().unwrap() = Some(Held {
            at,
            reached,
            until_stopped,
            fault,
        });
        rx
    }

    fn held(&self, lane: usize, at: Hold) -> Option<Held> {
        self.held.lock().unwrap().take_if(|h| lane == 0 && h.at == at)
    }

    pub fn watch_second_pair(&self) -> mpsc::Receiver<Event> {
        let (tx, rx) = mpsc::channel();
        *self.second_pair.lock().unwrap() = Some(tx);
        rx
    }

    pub fn batch(&self, model: &Model, jobs: Vec<ImageJob>) -> Result<()> {
        let mut device = Script {
            model,
            probe: self,
            sigmas: vec![],
            second_pair: self.second_pair.lock().unwrap().take(),
        };
        model.dispatch_batch(
            &crate::live_report::LiveReporter::disabled(),
            &mut device,
            jobs,
        )
    }
}

/// More layers than one record has room for.
fn unrecordable() -> Observation {
    Observation {
        elapsed: Default::default(),
        first_row: vec![0; 200 * 2 * D],
        layers: 200,
    }
}

/// A prompt and three steps on one lane with the looks, the progress and the end of
/// `ResidentSession::render`. It looks before the prompt, before its projection starts, before each
/// step and after the last. `invalid` is the step whose observation no record can hold, and
/// `stuck` a projection that cannot be released.
pub(crate) fn one_lane(
    live: &crate::live_report::LiveReporter,
    invalid: Option<usize>,
    stuck: bool,
    release: impl FnOnce() -> Result<()>,
    cancel: &(dyn Fn() -> bool + Sync),
    progress: &mut dyn FnMut(usize, usize, Option<Observation>) -> Result<()>,
) -> Result<Vec<u8>> {
    let check = || if cancel() { Err(CANCELLED.to_string()) } else { Ok(()) };
    live.begin_request(4, "flow", "encoding image prompt");
    let result = (|| {
        check()?;
        prompt_projection(&|| cancel(), stuck)?;
        for step in 1..=3 {
            check()?;
            progress(step, 3, (invalid == Some(step)).then(unrecordable))?;
        }
        check()?;
        Ok(vec![42])
    })();
    super::super::end_render(live, release(), result)
}

struct Script<'a> {
    model: &'a Model,
    probe: &'a Probe,
    sigmas: Vec<f32>,
    second_pair: Option<mpsc::Sender<Event>>,
}

impl BatchOps for Script<'_> {
    fn start_lane(&mut self, i: usize, job: &ImageJob) -> Result<()> {
        let held = self.probe.held(i, Hold::Prompt);
        let look = || {
            held.iter().for_each(|h| h.announce_and_hold(&*job.cancel));
            (job.cancel)()
        };
        prompt_projection(&look, held.as_ref().is_some_and(|h| h.fault))
    }

    fn batch_time(&mut self, sigmas: &[f32]) -> Result<()> {
        self.sigmas = sigmas.to_vec();
        Ok(())
    }

    fn pair_step(
        &mut self,
        step: usize,
        pair: [(usize, usize); 2],
        jobs: &[Option<ImageJob>],
    ) -> Result<[Option<Observation>; 2]> {
        let members = pair.map(|(i, _)| jobs[i].as_ref().unwrap());
        let n = members.map(|j| j.request.tokens());
        let past = members.map(|j| j.prepared.prompt.ids.len());
        let (bases, mlp) = self.model.paired_layer(n, past);
        let event = Event::Pair(step, n, bases.is_some(), mlp);
        self.probe.events.lock().unwrap().push(event.clone());
        if step == 1 {
            if let Some(notify) = self.second_pair.take() {
                let _ = notify.send(event);
            }
        }
        if step == 1 && self.probe.interrupt.swap(false, Ordering::AcqRel) {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let cancelled = pair_cancel(members[0], members[1]);
            while !cancelled() {
                assert!(
                    std::time::Instant::now() < until,
                    "missing HTTP cancellation"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            return Err(CANCELLED.into());
        }
        Ok([None, None])
    }

    fn denoise_lane(
        &mut self,
        i: usize,
        row: usize,
        step: usize,
        job: &ImageJob,
        paired: Step,
    ) -> Result<Option<Observation>> {
        assert_eq!(self.sigmas[row], job.prepared.sigmas[step]);
        self.probe.events.lock().unwrap().push(Event::Lane(
            i,
            row,
            step,
            matches!(paired, Step::Paired(_)),
        ));
        let held = (step == 1).then(|| self.probe.held(i, Hold::SecondStep)).flatten();
        held.iter().for_each(|h| h.announce_and_hold(&*job.cancel));
        Ok(held.filter(|h| h.fault).map(|_| unrecordable()))
    }

    fn finish_lane(&mut self, _: usize, job: &ImageJob) -> Result<Vec<u8>> {
        Ok(job.request.seed.to_le_bytes().to_vec())
    }
}

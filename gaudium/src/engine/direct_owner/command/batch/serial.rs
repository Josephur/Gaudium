//! A single owner answers whole JSONL requests directly. It does not
//! participate in the worker lane event stream.
use super::{Batch, BatchTeacher, EngineConfig, GenEngine, GenParams, Path, Reply, Request};

impl Batch {
    /// Validate the entire input before the load. A context refusal affects only
    /// its own row. Syntax and vocabulary errors still invalidate the input file.
    // TODO(rusty-bends-overhaul): each surviving row keeps its original seed index.
    pub fn serial(
        mut self,
        cfg: &EngineConfig,
        vocab: u64,
        bench: &[i32],
        check: impl Fn(&[i32], &GenParams) -> Reply<()>,
        load: impl FnOnce(&EngineConfig, &Path) -> Reply<Box<dyn GenEngine>>,
    ) -> Reply<()> {
        let mut accepted = Vec::new();
        let mut refused = 0;
        let mut take = |(id, prompt, max_new): Request| {
            let idx = accepted.len() + refused;
            let params = GenParams { max_new, ..self.params.clone() };
            match check(&prompt, &params) {
                Ok(()) => accepted.push((idx, (id, prompt, max_new))),
                Err(why) => {
                    eprintln!("[{}-batch] refused id={id:?}: {why}", self.tag);
                    refused += 1;
                }
            }
        };
        if self.prompts.is_some() {
            // The owner's check above is the length limit. Even a prompt larger
            // than the physical context is refused here before reading another.
            self.scan(self.input()?, vocab, None, u64::MAX, take)?;
        } else {
            take(("bench_0".to_owned(), bench.to_vec(), self.params.max_new));
        }
        let result = || if refused == 0 { Ok(()) } else { Err(format!("{refused} batch request(s) refused")) };
        if accepted.is_empty() {
            return result();
        }
        let teacher = BatchTeacher::open(self.dfusion.take().unwrap_or_default(), cfg, None)?;
        let engine = load(cfg, self.h6.as_deref().ok_or("missing --h6")?)?;
        self.with_engine(engine, vec![], teacher.as_ref(), |mut queue, engine| {
            queue.live(engine.hbm_bytes());
            let foreground = teacher.as_ref().map(BatchTeacher::foreground);
            let mut generate = |prompt: &[i32], params: &GenParams| {
                if crate::signals::term_requested() {
                    return Err("stop requested during Direct batch".to_owned());
                }
                let rep = engine.generate_cancellable(prompt, params, None, &mut |_| {})?;
                // TODO(rusty-bends-overhaul): a partial reply never reaches the file or the teacher.
                if rep.stopped_by_cancel {
                    return Err("stop requested during Direct batch".to_owned());
                }
                Ok(rep)
            };
            let mut steps = 0;
            for (idx, row) in accepted {
                let job = queue.assign(0, idx, row)?;
                let rep = generate(&job.prompt, &job.params)?;
                steps += rep.launches;
                queue.complete(0, 0, steps, &rep)?;
            }
            queue.summary(steps);
            drop(foreground);
            if let Some(t) = &teacher {
                t.finish(|prompt, params| generate(&prompt, &params))?;
            }
            Ok(())
        })?;
        result()
    }
}

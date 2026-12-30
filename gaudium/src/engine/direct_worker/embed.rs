//! The exchange of an embedding worker: whole texts one way and their vectors back. In between the
//! worker reports the rows it has read after every tile, and the parent answers each report with
//! whether to go on.
use super::*;
use crate::model_spec::PoolingType;
use crate::vision::{PreparedImage, VisionSpec};

pub(super) const EMBED: u8 = 25;
/// Texts of one exchange, far above what a request may hold.
const MAX_TEXTS: usize = 1 << 20;

fn pooling_code(p: Option<PoolingType>) -> u8 {
    match p {
        None => 0,
        Some(PoolingType::Last) => 1,
        Some(PoolingType::Mean) => 2,
        Some(PoolingType::Cls) => 3,
    }
}
fn recv_pooling(w: &mut Link) -> io::Result<Option<PoolingType>> {
    Ok(match w.code()? {
        0 => None,
        1 => Some(PoolingType::Last),
        2 => Some(PoolingType::Mean),
        3 => Some(PoolingType::Cls),
        _ => return Err(bad("invalid embedding pooling")),
    })
}

/// The embedding options of a load.
pub(super) fn open(w: &mut Link, embeds: bool, cfg: &EngineConfig) -> io::Result<()> {
    w.tag(embeds as u8)?;
    if embeds {
        w.send(cfg.lanes.max(1))?;
        w.send(cfg.embed_batch)?;
        w.tag(pooling_code(cfg.embed_pooling))?;
    }
    Ok(())
}
// TODO(rusty-bends-overhaul): the worker embeds exactly when its parent planned an embedding load
// and preserves the admitted slot count, batch size, and pooling mode.
pub(super) fn configure(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    cfg.embed_mode = w.flag()?;
    if cfg.embed_mode {
        let lanes = w.recv()?;
        if lanes == 0 {
            return Err(bad("invalid embedding slot count"));
        }
        cfg.lanes = lanes;
        cfg.embed_batch = crate::engine::embed::normalize_embed_batch(w.recv()?).map_err(|e| bad(&e))?;
        cfg.embed_pooling = recv_pooling(w)?;
    }
    Ok(())
}

pub(super) struct Job {
    texts: Vec<Vec<i32>>,
    images: Vec<Vec<PreparedImage>>,
    opts: EmbedOpts,
    stop: bool,
}

/// `images`: those of every text, or none at all.
fn send(w: &mut Link, texts: &[Vec<i32>], images: Vec<Vec<PreparedImage>>, opts: &EmbedOpts, stop: bool) -> io::Result<()> {
    w.tag(EMBED)?;
    w.tag(pooling_code(opts.pooling))?;
    w.send(opts.dimensions.unwrap_or(0) as u64)?;
    w.tag(opts.normalize as u8)?;
    w.send(texts.len() as u64)?;
    for ids in texts {
        w.ids(ids)?;
    }
    w.tag(!images.is_empty() as u8)?;
    for own in images {
        dspine::send_images(w, own)?;
    }
    w.respond(stop as u8)
}
pub(super) fn recv(w: &mut Link, max_ctx: usize, vs: Option<&VisionSpec>) -> io::Result<Job> {
    let pooling = recv_pooling(w)?;
    let dimensions = Some(w.count(1 << 20)?).filter(|&d| d != 0);
    let normalize = w.flag()?;
    let count = w.count(MAX_TEXTS)?;
    let texts: Vec<Vec<i32>> = (0..count).map(|_| w.recv_ids(max_ctx)).collect::<io::Result<_>>()?;
    let images = match w.flag()? {
        true => texts.iter().map(|ids| dspine::recv_images(w, vs, ids.len())).collect::<io::Result<_>>()?,
        false => vec![],
    };
    Ok(Job { texts, images, opts: EmbedOpts { pooling, dimensions, normalize }, stop: w.flag()? })
}

/// One finite vector of `dims` channels for each text.
fn send_vectors(w: &mut Link, r: &EmbedReport) -> io::Result<()> {
    w.tag(DONE)?;
    w.send(r.batches as u64)?;
    for v in &r.embeddings {
        w.words(&v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())?;
    }
    w.flush()
}
// TODO(rusty-bends-overhaul): the parent sizes the reply from its own request, never from the reply.
fn recv_vectors(w: &mut Link, texts: usize, dims: usize) -> io::Result<(usize, Vec<Vec<f32>>)> {
    let batches = w.count(u32::MAX as usize)?;
    let vectors = (0..texts)
        .map(|_| {
            let v: Vec<f32> = w.recv_words(dims)?.into_iter().map(f32::from_bits).collect();
            if v.iter().all(|x| x.is_finite()) { Ok(v) } else { Err(bad("nonfinite embedding")) }
        })
        .collect::<io::Result<_>>()?;
    Ok((batches, vectors))
}

impl Remote {
    /// Answers one batch of texts. Returns whether the engine retired.
    pub(super) fn embed(&self, engine: &mut dyn GenEngine, job: Job) -> io::Result<bool> {
        let cancel = AtomicBool::new(job.stop);
        let result = engine.set_embed_images(job.images).and_then(|()| engine.embed_batch(&job.texts, &job.opts, Some(&cancel)));
        let mut w = self.link()?;
        match result {
            Ok(r) => send_vectors(&mut w, &r)?,
            Err(why) if engine.is_poisoned() => {
                w.error(ERROR, &why)?;
                return Ok(true);
            }
            Err(why) => w.error(REJECTED, &why)?,
        }
        Ok(false)
    }
}

impl Worker {
    pub(super) fn embed(&mut self, texts: &[Vec<i32>], opts: &EmbedOpts, cancel: Option<&AtomicBool>) -> Result<EmbedReport, String> {
        if self.state != State::Idle {
            return Err("Direct worker has retired".into());
        }
        let begin = Instant::now();
        let tokens: usize = texts.iter().map(Vec::len).sum();
        let stop = || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) || crate::signals::term_requested();
        self.state = State::Busy;
        self.live.begin_request(tokens as u64, crate::engine::qwen3::direct::label(self.spec.family), "embeddings");
        let dims = opts.dimensions.unwrap_or(self.spec.hidden as usize);
        let images = std::mem::take(&mut self.ds.pending_texts);
        let result = exchange(&mut self.link, texts, images, opts, dims, &stop, &mut |rows| self.live.prefill_progress(rows));
        self.live.end_request_with(match &result {
            Ok((Ok(_), _)) => "done",
            Ok((Err(why), _)) if why == crate::engine::embed::CANCELLED => "cancelled",
            _ => "error",
        });
        let (reply, next) = result.map_err(|e| format!("Direct embedding protocol: {e}"))?;
        self.state = next;
        let (batches, embeddings) = reply?;
        Ok(EmbedReport { embeddings, prompt_tokens: tokens, elapsed_ms: begin.elapsed().as_secs_f64() * 1e3, batches })
    }
}

type Vectors = (usize, Vec<Vec<f32>>);

/// One request to the worker: its answer, and the state it leaves the worker in.
// TODO(rusty-bends-overhaul): the reported rows never fall and never pass the request's own.
fn exchange(
    w: &mut Link,
    texts: &[Vec<i32>],
    images: Vec<Vec<PreparedImage>>,
    opts: &EmbedOpts,
    dims: usize,
    stop: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(u64),
) -> io::Result<(Result<Vectors, String>, State)> {
    let tokens = texts.iter().map(Vec::len).sum();
    send(w, texts, images, opts, stop())?;
    let mut done = 0;
    loop {
        match w.code()? {
            PREFILL => {
                let rows = w.count(tokens)?;
                if w.recv()? != 0 || rows < done {
                    return Err(bad("inconsistent embedding progress"));
                }
                done = rows;
                progress(rows as u64);
                w.respond(if stop() { CANCEL } else { CONTINUE })?;
            }
            DONE if done == tokens => return Ok((Ok(recv_vectors(w, texts.len(), dims)?), State::Idle)),
            REJECTED => return Ok((Err(w.reason()?), State::Idle)),
            ERROR => return Ok((Err(w.reason()?), State::Closing)),
            _ => return Err(bad("unexpected embedding reply")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> (Link, Link) {
        let (a, b) = UnixStream::pair().unwrap();
        (Link::new(a).unwrap(), Link::new(b).unwrap())
    }

    #[test]
    fn a_batch_crosses_the_link_and_its_vectors_return() {
        let (mut parent, mut child) = pair();
        let texts = vec![vec![1, 2, 3], vec![4]];
        let opts = EmbedOpts { pooling: Some(PoolingType::Mean), dimensions: Some(2), normalize: false };
        let sent = texts.clone();
        let worker = std::thread::spawn(move || {
            assert_eq!(child.code().unwrap(), EMBED);
            let job = recv(&mut child, 4096, None).unwrap();
            assert_eq!((job.texts, job.stop), (sent, false));
            assert_eq!((job.opts.pooling, job.opts.dimensions, job.opts.normalize), (Some(PoolingType::Mean), Some(2), false));
            for (rows, stop) in [(0_u64, false), (4, true)] {
                child.tag(PREFILL).unwrap();
                child.send(rows).unwrap();
                child.send(0).unwrap();
                child.flush().unwrap();
                assert_eq!(child.cancelled().unwrap(), stop);
            }
            let r = EmbedReport { embeddings: vec![vec![0.5, -1.0], vec![2.0, 0.0]], batches: 3, ..EmbedReport::default() };
            send_vectors(&mut child, &r).unwrap();
        });
        let seen = std::cell::Cell::new(0);
        let (reply, state) = exchange(&mut parent, &texts, vec![], &opts, 2, &|| seen.get() == 4, &mut |n| seen.set(n)).unwrap();
        assert_eq!(reply.unwrap(), (3, vec![vec![0.5, -1.0], vec![2.0, 0.0]]));
        assert!(state == State::Idle && seen.get() == 4);
        worker.join().unwrap();
    }

    /// Vectors before every row was read, rows past the request and a value that is no number all
    /// end the worker; a refusal does not.
    #[test]
    fn a_wrong_reply_is_never_an_answer() {
        let run = |reply: fn(&mut Link)| {
            let (mut parent, mut child) = pair();
            let worker = std::thread::spawn(move || {
                child.code().unwrap();
                recv(&mut child, 4096, None).unwrap();
                reply(&mut child);
                child.flush().unwrap();
                // (what the parent answers is not read)
            });
            let r = exchange(&mut parent, &[vec![7, 8]], vec![], &EmbedOpts::default(), 1, &|| false, &mut |_| ());
            worker.join().unwrap();
            r
        };
        fn rows(w: &mut Link, n: u64) {
            w.tag(PREFILL).unwrap();
            w.send(n).unwrap();
            w.send(0).unwrap();
            w.flush().unwrap();
        }
        fn vectors(w: &mut Link, x: f32) {
            send_vectors(w, &EmbedReport { embeddings: vec![vec![x]], ..EmbedReport::default() }).unwrap();
        }
        assert!(run(|w| vectors(w, 1.0)).is_err());
        assert!(run(|w| rows(w, 3)).is_err());
        assert!(run(|w| { rows(w, 2); w.cancelled().unwrap(); vectors(w, f32::NAN) }).is_err());
        let (reply, state) = run(|w| w.error(REJECTED, "no").unwrap()).unwrap();
        assert!(reply.unwrap_err() == "no" && state == State::Idle);
        let (_, state) = run(|w| w.error(ERROR, "card").unwrap()).unwrap();
        assert!(state == State::Closing);
    }

    #[test]
    fn a_load_embeds_as_its_parent_planned() {
        let (mut parent, mut child) = pair();
        for (embeds, lanes) in [(true, 1u64), (true, 3), (true, 16), (false, 1)] {
            let mut cfg = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
            (cfg.embed_batch, cfg.embed_pooling, cfg.lanes) = (256, Some(PoolingType::Cls), lanes);
            open(&mut parent, embeds, &cfg).unwrap();
            parent.flush().unwrap();
            let mut got = EngineConfig::new(std::path::PathBuf::new(), std::path::PathBuf::new());
            let batch = got.embed_batch;
            configure(&mut child, &mut got).unwrap();
            let want = if embeds { (true, 256, Some(PoolingType::Cls), lanes) } else { (false, batch, None, 1) };
            assert_eq!((got.embed_mode, got.embed_batch, got.embed_pooling, got.lanes), want);
        }
    }
}

//! Only this process loads SCAL for the selected alias. Finish each
//! handoff before the next pick, preview or readout. A decode worker
//! may compute one successor while the previous probe copy is read.
use super::*;
use std::sync::MutexGuard;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PickReply {
    Token(i32),
    NeedRow,
    Rejected,
}

pub(crate) struct Remote {
    wire: Mutex<Link>,
    pub(super) rows: AtomicBool,
    pub(super) shortlist: AtomicBool,
    pub(super) previews: AtomicBool,
    pub(crate) queue_member: Option<u32>,
}

impl Remote {
    // TODO(rusty-bends-overhaul): A server-managed ticket belongs to the queue
    // tool. Restore this process-local policy after checking the lease, before
    // the reporter's first write. External leases retain normal progress notes.
    pub(crate) fn inherit_queue_membership(&self) {
        if self.queue_member.is_some() {
            crate::live_report::set_queue_member();
        }
    }
    pub(super) fn link(&self) -> io::Result<MutexGuard<'_, Link>> {
        self.wire.lock().map_err(|_| bad("Direct link poisoned"))
    }
    pub(crate) fn needs_row(&self) -> bool {
        self.rows.load(Ordering::Acquire)
    }
    pub(crate) fn wants_shortlist(&self) -> bool {
        self.rows.load(Ordering::Acquire) && self.shortlist.load(Ordering::Acquire)
    }
    pub(crate) fn pick(&self, predicted: i32, row: &[u16]) -> io::Result<Option<i32>> {
        let mut w = self.link()?;
        w.row(predicted, row)?;
        match w.code()? {
            TOKEN => Ok(Some(w.id()?)),
            REJECTED => Ok(None),
            _ => Err(bad("missing Direct host pick")),
        }
    }
    pub(crate) fn pick_shortlist(
        &self,
        predicted: i32,
        row: &super::super::shortlist::ShortlistRow,
    ) -> io::Result<PickReply> {
        let mut w = self.link()?;
        w.shortlist(predicted, row)?;
        match w.code()? {
            TOKEN => Ok(PickReply::Token(w.id()?)),
            NEED_ROW => Ok(PickReply::NeedRow),
            REJECTED => Ok(PickReply::Rejected),
            _ => Err(bad("missing Direct shortlist pick")),
        }
    }
    /// `n` prompt rows are on the card, `cached` of them from an earlier prompt.
    pub(crate) fn cancelled(&self, n: u64, cached: u64) -> io::Result<bool> {
        let mut w = self.link()?;
        w.tag(PREFILL)?;
        w.send(n)?;
        w.send(cached)?;
        w.flush()?;
        w.cancelled()
    }
    fn deliver(&self, id: i32, tap: Option<&InsightTap>) -> io::Result<bool> {
        let mut w = self.link()?;
        w.observations()?;
        if let Some(tap) = tap {
            w.frames(tap)?;
        }
        w.tag(TOKEN)?;
        w.send(id as u64)?;
        w.flush()?;
        w.cancelled()
    }
    fn serve(&self, engine: &mut dyn GenEngine) -> io::Result<()> {
        let mut w = self.link()?;
        w.tag(READY)?;
        for n in engine.hbm_bytes() {
            w.send(n)?;
        }
        w.send(VERSION)?;
        w.flush()?;
        loop {
            match w.code()? {
                CLOSE => return Ok(()),
                GENERATE => (),
                _ => return Err(bad("unknown Direct command")),
            }
            let prompt = w.recv_ids(super::super::super::KV_CHUNK as usize)?;
            let max_new = w.recv()?;
            let stop_on_eos = w.flag()?;
            let extra_eos_ids = w.recv_ids(VOCAB)?;
            let rows = w.flag()?;
            let shortlist = w.flag()?;
            if shortlist && !rows {
                return Err(bad("invalid Direct shortlist flag"));
            }
            self.rows.store(rows, Ordering::Release);
            self.shortlist.store(shortlist, Ordering::Release);
            let sample_check = w.flag()?;
            let cache_prompt = w.flag()?;
            let insight = w.flag()?.then(InsightTap::new);
            let base = w.recv()?;
            if let Some(tap) = &insight {
                tap.set_base(base);
            }
            let cancel = AtomicBool::new(w.flag()?);
            drop(w);
            let params = GenParams {
                max_new,
                stop_on_eos,
                extra_eos_ids,
                sample_check,
                insight,
                cache_prompt,
                ..Default::default()
            };
            let mut error = None;
            let result = engine.generate_cancellable(
                &prompt,
                &params,
                Some(&cancel),
                &mut |token| match self.deliver(token, params.insight.as_ref()) {
                    Ok(false) => (),
                    Ok(true) => cancel.store(true, Ordering::Relaxed),
                    Err(e) => {
                        cancel.store(true, Ordering::Relaxed);
                        error = Some(e);
                    }
                },
            );
            if let Some(e) = error {
                return Err(e);
            }
            w = self.link()?;
            w.observations()?;
            match result {
                Ok(r) => {
                    w.tag(DONE)?;
                    w.ids(&r.generated_tokens)?;
                    for f in [
                        r.ttft_ms,
                        r.prefill_tok_s,
                        r.decode_ms,
                        r.decode_tok_s,
                        r.ms_per_step,
                        r.tokens_per_launch,
                    ] {
                        w.send(f.to_bits())?;
                    }
                    w.send(r.launches)?;
                    w.send(r.sample_check_rows)?;
                    w.send(r.prefix_common)?;
                    w.send(r.reused_tokens)?;
                    w.send_prefix(engine.prefix_stats())?;
                    w.send_park(r.park)?;
                    w.tag(r.stopped_by_eos as u8)?;
                    w.tag(r.stopped_by_cancel as u8)?;
                    w.flush()?;
                }
                Err(reason) if engine.is_poisoned() => {
                    w.error(ERROR, &reason)?;
                    return Ok(());
                }
                Err(reason) => w.error(REJECTED, &reason)?,
            }
        }
    }
}

fn read_open(w: &mut Link) -> io::Result<Option<u32>> {
    let kind = w.code()?;
    if !matches!(kind, OPEN | OPEN_QUEUED) || w.recv()? != VERSION {
        return Err(bad("Direct worker requires a private parent socket"));
    }
    if kind == OPEN {
        return Ok(None);
    }
    crate::engine::direct_owner::queue_parent().map(Some)
}

fn run(ds: bool) -> io::Result<()> {
    let socket = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
    let mut w = Link::new(socket)?;
    let queue_member = read_open(&mut w)?;
    let model = w.recv_path()?;
    let kernels = w.recv_path()?;
    let profile = w.flag()?.then(|| w.recv_path()).transpose()?;
    let verbose = w.flag()?;
    w.recv_ask()?.configure();
    let kind = if ds {
        Some(dspine::Kind::DSpine)
    } else if w.flag()? {
        Some(dspine::Kind::DFlash2)
    } else {
        None
    };
    let remote = Arc::new(Remote {
        wire: Mutex::new(w),
        rows: AtomicBool::new(false),
        shortlist: AtomicBool::new(false),
        previews: AtomicBool::new(false),
        queue_member,
    });
    let teardown = Teardown::default();
    let mut cfg = EngineConfig::new(model, kernels);
    cfg.teardown_err = Some(teardown.clone());
    cfg.precision = crate::engine::fp8_graph::WeightPrecision::Bf16;
    cfg.verbose = verbose;
    cfg.prefix_slots = 0;
    if ds {
        let model = crate::engine::model_spec(&cfg.model_dir).map_err(|e| bad(&e.to_string()))?;
        remote.link()?.set_vocab(model.vocab)?;
    }
    let loaded = if ds {
        let images = dspine::configure(&mut *remote.link()?, &mut cfg)?;
        crate::engine::qwen3::direct::load_with_transport(
            &cfg,
            Path::new(H6),
            profile.as_deref(),
            images,
            Some(remote.clone()),
        )
    } else {
        if kind == Some(dspine::Kind::DFlash2) {
            fusion::configure(&mut *remote.link()?, &mut cfg)?;
        } else {
            let mut w = remote.link()?;
            cfg.prefix_slots = w.recv()?;
            let park = (w.recv()?, w.recv()?);
            if park.0 > crate::engine::direct_prefix::MAX_SLOTS * 64 || (park.0 == 0) != (park.1 == 0) {
                return Err(bad("invalid worker prefix parking"));
            }
            cfg.park_told = Some(park);
            cfg.park = None;
        }
        // TODO(rusty-bends-overhaul): the worker loads the engine whose protocol its parent chose.
        if Options::TOKEN.one_row(&cfg, None).is_some() != kind.is_none() {
            return Err(bad("the Direct worker was told another engine than its settings select"));
        }
        decode::load_with_transport(
            &cfg,
            Path::new(H6),
            None,
            Options::TOKEN,
            None,
            profile.as_deref(),
            Some(remote.clone()),
        )
    };
    let outcome = match loaded {
        Ok(mut engine) => {
            let result = if let Some(kind) = kind {
                remote.serve_blocks(engine.as_mut(), kind)
            } else {
                remote.serve(engine.as_mut())
            };
            drop(engine);
            result
        }
        Err(error) => remote.link()?.error(ERROR, &error),
    };
    // TODO(rusty-bends-overhaul): A receipt is valid only after the owner
    // joined, both mailboxes retired and the device and loader closed.
    outcome?;
    if let Some(reason) = teardown
        .lock()
        .map_err(|_| bad("poisoned Direct teardown"))?
        .take()
    {
        return Err(bad(&reason));
    }
    g2cf_exec::runtime::signal_restore_status().map_err(bad)?;
    remote.link()?.respond(CLOSED)?;
    Ok(())
}

#[doc(hidden)]
pub fn serve_worker() -> Result<(), String> {
    run(false).map_err(|e| e.to_string())
}

#[doc(hidden)]
pub fn serve_dspine_worker() -> Result<(), String> {
    run(true).map_err(|e| e.to_string())
}

#[cfg(test)]
#[path = "owner_tests.rs"]
mod tests;

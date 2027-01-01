//! The worker's side of the link: it opens the card and serves the requests of its parent.
//!
//! Only this process loads SCAL for the selected alias. Finish each
//! handoff before the next pick, preview or readout. A decode worker
//! may compute one successor while the previous probe copy is read.
use super::*;
use std::sync::{atomic::AtomicU32, MutexGuard};

pub(crate) use crate::engine::shared::worker_remote::{PickReply, Remote};

impl Remote {
    // TODO(proof #1217): A server-managed ticket belongs to the queue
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
    pub(crate) fn steer_dose_cell(&self) -> &AtomicU32 {
        &self.steer_dose
    }
    pub(crate) fn steer_mode_cell(&self) -> &std::sync::atomic::AtomicU8 {
        &self.steer_mode
    }
    pub(crate) fn steer_live_overridden(&self) -> bool {
        self.steer_live_override.load(Ordering::Acquire)
    }
    pub(crate) fn take_steer_auto(&self) -> Option<(Option<usize>, usize)> {
        self.steer_auto.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
    pub(crate) fn steer_verdict(&self, verdict: crate::engine::direct_steer::AutoVerdict) -> io::Result<()> {
        let mut w = self.link()?;
        w.tag(dspine::STEER_VERDICT)?;
        crate::engine::direct_steer::write_steer_verdict(&mut w.write, &verdict)?;
        w.flush()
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
        row: &crate::engine::qwen4::direct::shortlist::ShortlistRow,
    ) -> io::Result<PickReply> {
        let mut w = self.link()?;
        w.shortlist(predicted, row)?;
        Self::compact_answer(&mut w)
    }
    /// The parent's token from the card's list of a row's best scores ([`direct_row_list`](crate::engine::direct_row_list)).
    pub(crate) fn pick_list(&self, predicted: i32, list: &[u8]) -> io::Result<PickReply> {
        let mut w = self.link()?;
        w.list(predicted, list)?;
        Self::compact_answer(&mut w)
    }
    fn compact_answer(w: &mut Link) -> io::Result<PickReply> {
        match w.code()? {
            TOKEN => Ok(PickReply::Token(w.id()?)),
            NEED_ROW => Ok(PickReply::NeedRow),
            REJECTED => Ok(PickReply::Rejected),
            _ => Err(bad("missing Direct shortlist pick")),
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
    let kind = if ds { dspine::Kind::DSpine } else { dspine::Kind::DFlash2 };
    let remote = Arc::new(Remote {
        wire: Mutex::new(w),
        rows: AtomicBool::new(false),
        shortlist: AtomicBool::new(false),
        previews: AtomicBool::new(false),
        steer_dose: AtomicU32::new(0.0f32.to_bits()),
        steer_mode: std::sync::atomic::AtomicU8::new(0),
        steer_live_override: AtomicBool::new(false),
        steer_auto: Mutex::new(None),
        queue_member,
    });
    let teardown = Teardown::default();
    let mut cfg = EngineConfig::new(model, kernels);
    cfg.cards = None;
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
        crate::engine::direct_hbm::verify_worker_card(&mut cfg).and_then(|_| {
            crate::engine::qwen3::direct::load_with_transport(
                &cfg,
                Path::new(H6),
                profile.as_deref(),
                images,
                Some(remote.clone()),
            )
        })
    } else {
        fusion::configure(&mut *remote.link()?, &mut cfg)?;
        crate::engine::direct_hbm::verify_worker_card(&mut cfg).and_then(|_| {
            decode::load_with_transport(
                &cfg,
                Path::new(H6),
                None,
                Options::TOKEN,
                None,
                profile.as_deref(),
                decode::Client::Worker(remote.clone()),
            )
        })
    };
    let outcome = match loaded {
        Ok(mut engine) => {
            let result = remote.serve_blocks(engine.as_mut(), kind);
            drop(engine);
            result
        }
        Err(error) => remote.link()?.error(ERROR, &error),
    };
    // TODO(proof #1217): A receipt is valid only after the owner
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

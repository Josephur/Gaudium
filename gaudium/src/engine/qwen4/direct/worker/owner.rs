//! Only this process loads SCAL for the selected alias. Finish each
//! handoff before the next pick, preview or readout. A decode worker
//! may compute one successor while the previous probe copy is read.
use super::*;
use std::sync::{atomic::AtomicU32, MutexGuard};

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
    pub(super) steer_dose: AtomicU32,
    pub(super) steer_live_override: AtomicBool,
    pub(super) steer_auto: Mutex<Option<(Option<usize>, usize)>>,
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
    #[cfg(test)]
    pub(crate) fn steer_dose(&self) -> f32 {
        f32::from_bits(self.steer_dose.load(Ordering::Acquire))
    }
    pub(crate) fn steer_dose_cell(&self) -> &AtomicU32 {
        &self.steer_dose
    }
    pub(crate) fn steer_live_overridden(&self) -> bool {
        self.steer_live_override.load(Ordering::Acquire)
    }
    pub(crate) fn take_steer_auto(&self) -> Option<(Option<usize>, usize)> {
        self.steer_auto.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
    pub(crate) fn steer_verdict(&self, armed: bool) -> io::Result<()> {
        let mut w = self.link()?;
        w.tag(dspine::STEER_VERDICT)?;
        w.tag(u8::from(armed))?;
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
        row: &super::super::shortlist::ShortlistRow,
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
        steer_live_override: AtomicBool::new(false),
        steer_auto: Mutex::new(None),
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
        fusion::configure(&mut *remote.link()?, &mut cfg)?;
        decode::load_with_transport(
            &cfg,
            Path::new(H6),
            None,
            Options::TOKEN,
            None,
            profile.as_deref(),
            decode::Client::Worker(remote.clone()),
        )
    };
    let outcome = match loaded {
        Ok(mut engine) => {
            let result = remote.serve_blocks(engine.as_mut(), kind);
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

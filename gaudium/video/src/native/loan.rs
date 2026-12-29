//! The decoder cores of a card that a worker process of this program has open.
//!
//! A Direct model runs in a worker that is the card's one opener. The worker's descriptor is copied
//! into this process, so both use the same open card: the driver sees one opener, the decoder
//! cores work beside the model's engines, and the memory they use belongs to this process. The
//! card is free again only when both have let go of it, so a worker's owner takes the card back
//! ([`withdraw`]) before it asks the worker to close.

use std::ffi::c_long;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::thunk::Thunk;
use super::NativeVdec;
use gaudium_base::card_meter::{handles, is_card, target};

const SYS_PIDFD_OPEN: c_long = 434;
const SYS_PIDFD_GETFD: c_long = 438;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

struct Offer {
    pid: u32,
    /// Made at the first use and kept: a core's command unit starts once per open card.
    dev: Option<Arc<NativeVdec>>,
    users: usize,
    ending: Arc<AtomicBool>,
}

static OFFER: Mutex<Option<Offer>> = Mutex::new(None);
static RETURNED: Condvar = Condvar::new();

fn table() -> MutexGuard<'static, Option<Offer>> {
    OFFER.lock().unwrap_or_else(|p| p.into_inner())
}

/// Whether this host has what a loan needs; the card itself may not be open yet.
pub fn possible() -> bool {
    Thunk::installed()
}

/// Says that the child process `pid`, not waited for yet, has the card open.
pub fn offer(pid: u32) {
    let mut t = table();
    if let Some(old) = &*t {
        // The card has one opener, so an earlier offer without a withdrawal is a mistake.
        eprintln!("[vdec] the card of worker {} was never taken back; worker {pid} lends no decoder cores", old.pid);
        return;
    }
    *t = Some(Offer { pid, dev: None, users: 0, ending: Arc::new(AtomicBool::new(false)) });
}

/// Takes the card of `pid` back: running decodes end at their next picture, and this process's hold
/// on the card is gone when this returns. Call it before the worker is told to close.
// TODO(rusty-bends-overhaul): no core, mapping or descriptor of the card is left in this process
// when `withdraw` returns.
pub fn withdraw(pid: u32) {
    let mut t = table();
    if t.as_ref().is_none_or(|o| o.pid != pid) {
        return;
    }
    t.as_ref().unwrap().ending.store(true, Ordering::Release);
    while t.as_ref().unwrap().users > 0 {
        t = RETURNED.wait(t).unwrap_or_else(|p| p.into_inner());
    }
    *t = None;
}

/// Decoder cores on loan until this is dropped.
pub struct Borrow {
    dev: Option<Arc<NativeVdec>>,
    ending: Arc<AtomicBool>,
}

impl std::fmt::Debug for Borrow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Borrow({} cores)", self.device().cores())
    }
}

impl Borrow {
    pub fn device(&self) -> &Arc<NativeVdec> {
        self.dev.as_ref().unwrap()
    }

    /// The card's owner waits for it.
    pub fn ending(&self) -> bool {
        self.ending.load(Ordering::Acquire)
    }
}

impl Drop for Borrow {
    fn drop(&mut self) {
        self.dev = None;
        let mut t = table();
        if let Some(o) = &mut *t {
            o.users -= 1;
        }
        drop(t);
        RETURNED.notify_all();
    }
}

/// Borrows the cores of `mask` of the card that a worker has open.
pub fn borrow(mask: u32) -> Result<Borrow, String> {
    let mut t = table();
    let o = t.as_mut().ok_or("no worker has the card open")?;
    if o.ending.load(Ordering::Acquire) {
        return Err("the card is being closed".into());
    }
    let dev = match &o.dev {
        Some(d) => Arc::clone(d),
        None => {
            // (the copy is a card that this process holds: a thread parked with it would never give it back)
            // TODO(rusty-bends-overhaul): this process has no copy of a card's descriptor while a call may be in Rattle.
            gaudium_both::before_a_card()?;
            let d = Arc::new(NativeVdec::borrowed(card_of(o.pid)?, mask)?);
            Arc::clone(o.dev.insert(d))
        }
    };
    o.users += 1;
    Ok(Borrow { dev: Some(dev), ending: Arc::clone(&o.ending) })
}

/// A copy of the descriptor that process `pid` has on its card.
// TODO(rusty-bends-overhaul): the copy refers to a card, and it is the only one the process has.
fn card_of(pid: u32) -> Result<OwnedFd, String> {
    let name = pid.to_string();
    let found = handles(&name).map_err(|e| format!("files of worker {pid}: {e}"))?;
    let theirs = found.first().ok_or_else(|| format!("worker {pid} has no card open"))?.0;
    let failed = |what: &str| format!("{what} of worker {pid}: {}", gaudium_both::c_error::last());
    // SAFETY: plain system calls; each result is checked before it becomes an owned descriptor.
    let ours = unsafe {
        // (each argument as wide as the register that the call reads)
        let process = syscall(SYS_PIDFD_OPEN, c_long::from(pid), 0 as c_long);
        if process < 0 {
            return Err(failed("process handle"));
        }
        let process = OwnedFd::from_raw_fd(process as RawFd);
        let fd = syscall(SYS_PIDFD_GETFD, c_long::from(process.as_raw_fd()), c_long::from(theirs), 0 as c_long);
        if fd < 0 {
            return Err(failed("card descriptor"));
        }
        OwnedFd::from_raw_fd(fd as RawFd)
    };
    if !target("self", ours.as_raw_fd()).is_some_and(|t| is_card(&t)) {
        return Err(format!("the descriptor of worker {pid} is not a card"));
    }
    Ok(ours)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worker_without_a_card_lends_nothing_and_is_taken_back() {
        let mut child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        offer(child.id());
        let e = borrow(1).err().unwrap();
        assert!(e.contains("no card open"), "{e}");
        withdraw(child.id() + 1);
        assert!(table().is_some());
        withdraw(child.id());
        assert!(borrow(1).err().unwrap().contains("no worker"));
        child.kill().unwrap();
        child.wait().unwrap();
    }
}

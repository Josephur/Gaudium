//! The grant a process holds while it has a card open: taken before the open, checked between programs, and the
//! one place that closes the trial parts.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type Result<T> = std::result::Result<T, String>;

pub(in crate::engine) fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// How a [`Lease`] says that the process was asked to stop.
pub(crate) const STOPPED_BEFORE_OPEN: &str = "stop requested before Direct SCAL open";
pub(crate) const STOPPED_BETWEEN_PROGRAMS: &str = "stop requested between Direct SCAL programs";

static OPEN: AtomicBool = AtomicBool::new(false);
/// Set with the first [`Lease`] of this process, and never taken back.
static GRANTED: AtomicBool = AtomicBool::new(false);

/// Whether this process never held a [`Lease`]. Every opener of the card holds one from before the
/// open, so such a process has not touched the card.
// TODO(rusty-bends-overhaul): a process that opened a card is never called untouched.
pub(crate) fn card_untouched() -> bool {
    !GRANTED.load(Ordering::Acquire)
}

pub(crate) struct Exclusive;

impl Drop for Exclusive {
    fn drop(&mut self) {
        OPEN.store(false, Ordering::Release);
    }
}

// A normal server can be a queue member. This isolated process requires
// a live grant from its parent even when live reporting is disabled.
// TODO(rusty-bends-overhaul): Only the unexpired named lease may publish new work.
fn granted(record: &str, owner: &str, now: u64) -> bool {
    let mut owners = record.lines().filter_map(|l| l.strip_prefix("owner="));
    let mut deadlines = record
        .lines()
        .filter_map(|l| l.strip_prefix("lease_until="));
    !owner.is_empty()
        && owners.next() == Some(owner)
        && owners.next().is_none()
        && deadlines
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .is_some_and(|t| t >= now)
        && deadlines.next().is_none()
        && !record
            .lines()
            .any(|l| l.strip_prefix("stuck=").is_some_and(|s| !s.is_empty()))
}

// TODO(rusty-bends-overhaul): a renewal may change the expiry, but a
// replacement ticket with the same owner name belongs to a different PID.
fn same_ticket(holder:&str, parent:Option<u32>)->bool{
    let Some(pid)=parent else{return true};
    let mut pids=holder.lines().filter_map(|l|l.strip_prefix("pid="));
    pid>0 && pids.next().and_then(|s|s.parse::<u32>().ok())==Some(pid) && pids.next().is_none()
}

// The expiry of a granted record, which `granted` requires to be unique.
fn expiry(record: &str) -> Option<u64> {
    record
        .lines()
        .find_map(|l| l.strip_prefix("lease_until="))
        .and_then(|s| s.parse().ok())
}

// A granted record read this recently stands for the holder file between
// programs. Its expiry is still compared with the clock on every check, so
// only a changed owner, ticket or stuck mark can take this long to be seen.
// Reading the file costs about 5 us, against programs of 0.2 to 2 ms.
const REREAD: Duration = Duration::from_millis(5);

pub(crate) struct Lease {
    parent: Option<u32>,
    owner: String,
    holder: PathBuf,
    // When the last granted record was read, and its expiry.
    last: std::sync::Mutex<Option<(Instant, u64)>>,
}

impl Lease {
    // TODO(rusty-bends-overhaul): All SCAL entry points hold this guard through final drain and context teardown.
    pub(crate) fn acquire() -> Result<(Exclusive, Self)> {
        Self::acquire_for(None)
    }

    pub(crate) fn acquire_for(parent: Option<u32>) -> Result<(Exclusive, Self)> {
        let owner = std::env::var("GAUDI_CARD_OWNER").map_err(error)?;
        let dir = PathBuf::from(std::env::var_os("GAUDI_CARDLOCK_DIR")
            .ok_or("Direct SCAL requires GAUDI_CARDLOCK_DIR")?);
        Self::acquire_at(parent, owner, &dir)
    }

    // TODO(rusty-bends-overhaul): an in-process server worker checks the same owner, holder and PID as its queue.
    pub(crate) fn acquire_at(parent: Option<u32>, owner: String, dir: &std::path::Path) -> Result<(Exclusive, Self)> {
        if crate::signals::term_requested() {
            return Err(STOPPED_BEFORE_OPEN.into());
        }
        OPEN.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| "Direct SCAL already active")?;
        let exclusive = Exclusive;
        if let Some(reason) = crate::live_report::lock_refusal_in(dir, Some(&owner)) {
            return Err(reason);
        }
        let lease = Lease {
            parent,
            owner,
            holder: dir.join("holder"),
            last: std::sync::Mutex::new(None),
        };
        lease.verify()?;
        gaudium_base::before_a_card()?;
        GRANTED.store(true, Ordering::Release);
        Ok((exclusive, lease))
    }

    // Only at a completed program boundary, never in the middle of a
    // submission, its completion wait or owner teardown.
    pub(crate) fn before_program(&self) -> Result<()> {
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        self.verify()
    }

    pub(crate) fn verify(&self) -> Result<()> {
        let mut last = self.last.lock().map_err(error)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(error)?
            .as_secs();
        if let Some((at, until)) = *last {
            if until >= now && at.elapsed() < REREAD {
                return Ok(());
            }
        }
        *last = None;
        let record = std::fs::read_to_string(&self.holder).map_err(error)?;
        if !granted(&record, &self.owner, now) || !same_ticket(&record,self.parent) {
            return Err("Direct SCAL requires an active gaudi-card grant".into());
        }
        *last = expiry(&record).map(|until| (Instant::now(), until));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grant itself closes the Rattle parts: with it in hand, a text that panics there is read by Rust. In a
    /// process of its own with a made-up holder record; nothing here opens a card.
    // TODO(rusty-bends-overhaul): a `Lease` exists only in a process whose trial parts are closed.
    #[cfg(feature = "rattle")]
    #[test]
    fn a_grant_closes_the_rattle_parts() {
        const DIR: &str = "GAUDI_CARDLOCK_DIR";
        const NAME: &str = "engine::shared::lease::tests::a_grant_closes_the_rattle_parts";
        if std::env::var("GAUDI_CARD_OWNER").as_deref() == Ok("made-up") {
            assert!(Lease::acquire_for(Some(1)).is_err() && !gaudium_base::both::closed(), "a refused grant closes nothing");
            let grant = Lease::acquire().unwrap();
            assert!(gaudium_base::both::closed());
            drop(grant);
            return;
        }
        let dir = std::env::temp_dir().join(format!("gaudium-made-up-grant-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("holder"), "owner=made-up\nlease_until=99999999999\npid=2\n").unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        let out = child.args(["--exact", NAME, "--nocapture"]).env_clear().env(DIR, &dir).env("GAUDI_CARD_OWNER", "made-up").output().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }

    #[test]
    fn image_worker_refuses_another_ticket_and_releases_the_guard() {
        let dir = crate::engine::test_dir::TestDir::new("image_ticket");
        let holder = dir.join("holder");
        let pid = std::process::id();
        let until = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() + 600;
        for (name, ticket, extra) in [
            ("another", pid, ""),
            ("image", pid + 1, ""),
            ("image", pid, "stuck=1"),
        ] {
            std::fs::write(&holder, format!("owner={name}\npid={ticket}\nlease_until={until}\n{extra}")).unwrap();
            assert!(Lease::acquire_at(Some(pid), "image".into(), &dir).is_err());
            assert!(!OPEN.load(Ordering::Acquire));
        }
    }

    #[test]
    fn queued_worker_must_keep_its_parent_ticket() {
        for suffix in ["", "pid=3", "pid=0", "pid=bad", "pid=13\npid=13", "pid=13\npid=0"] {
            let record=format!("owner=gaudium\nlease_until=99\n{suffix}");
            assert!(!same_ticket(&record, Some(13)));
            assert!(same_ticket(&record, None));
        }
        assert!(same_ticket("pid=13\nowner=x", Some(13)));
    }

    #[test]
    fn only_a_current_unambiguous_grant_can_publish() {
        let holder = "owner=one\nlease_until=20\n";
        assert!(granted(holder, "one", 20));
        assert!(!granted(holder, "one", 21));
        assert!(!granted(holder, "two", 10));
        assert!(!granted("owner=\nlease_until=20", "", 10));
        for bad in ["stuck=1", "owner=one", "owner=two", "lease_until=99"] {
            assert!(!granted(&format!("{holder}{bad}"), "one", 10));
        }
    }

    #[test]
    fn a_recent_grant_stands_in_for_the_holder_file() {
        let dir = std::env::temp_dir().join(format!("gaudium-lease-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let holder = dir.join("holder");
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        let lease = Lease {
            parent: Some(13),
            owner: "one".into(),
            holder: holder.clone(),
            last: std::sync::Mutex::new(None),
        };
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        // A revoked grant is read again once the reuse interval has passed.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\nstuck=1\n", now + 600))
            .unwrap();
        std::thread::sleep(REREAD);
        assert!(lease.verify().is_err());
        assert!(lease.last.lock().unwrap().is_none());
        // A grant that has expired is refused without reading the file.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        *lease.last.lock().unwrap() = Some((Instant::now(), now - 1));
        std::fs::remove_file(&holder).unwrap();
        assert!(lease.verify().is_err());
        std::fs::remove_dir(&dir).unwrap();
    }
}

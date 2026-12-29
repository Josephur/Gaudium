//! The grant a process holds while it has a card open: taken before the open, checked between programs, and the
//! one place that closes the trial parts.

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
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

const SLOW_READ: Duration = Duration::from_millis(20);
const O_NOATIME: i32 = 0o1000000;
const EPERM: i32 = 1;

fn open_holder(path: &Path) -> io::Result<File> {
    open_holder_with(|flags| OpenOptions::new().read(true).custom_flags(flags).open(path))
}

fn open_holder_with(mut open: impl FnMut(i32) -> io::Result<File>) -> io::Result<File> {
    match open(O_NOATIME) {
        // Linux requires ownership or CAP_FOWNER. Other open errors are reported as before.
        Err(err) if err.raw_os_error() == Some(EPERM) => open(0),
        result => result,
    }
}

#[derive(Default)]
struct Reads {
    // When the last granted record was read, and its expiry.
    last: Option<(Instant, u64)>,
    slow: u64,
    longest: Duration,
}

/// The owner and the directory of the grant this process was given, else why there is none.
// TODO(rusty-bends-overhaul): half a grant is none.
fn named_grant(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Result<(String, PathBuf)> {
    use crate::own_card::{refusal, LOCK_DIR, OWNER};
    match (get(OWNER), get(LOCK_DIR)) {
        (Some(owner), Some(dir)) => Ok((owner.into_string().map_err(|_| format!("{OWNER} is not text"))?, dir.into())),
        (None, None) => Err(refusal(&format!("{OWNER} and {LOCK_DIR} are"))),
        (None, _) => Err(refusal(&format!("{OWNER} is"))),
        (_, None) => Err(refusal(&format!("{LOCK_DIR} is"))),
    }
}

pub(crate) struct Lease {
    parent: Option<u32>,
    owner: String,
    holder: PathBuf,
    reads: std::sync::Mutex<Reads>,
}

impl Lease {
    // TODO(rusty-bends-overhaul): All SCAL entry points hold this guard through final drain and context teardown.
    pub(crate) fn acquire() -> Result<(Exclusive, Self)> {
        Self::acquire_for(None)
    }

    pub(crate) fn acquire_for(parent: Option<u32>) -> Result<(Exclusive, Self)> {
        let (owner, dir) = named_grant(|name| std::env::var_os(name))?;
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
            reads: std::sync::Mutex::new(Reads::default()),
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
        let mut reads = self.reads.lock().map_err(error)?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(error)?;
        let started = Instant::now();
        if let Some((at, until)) = reads.last {
            if until >= now.as_secs() && started.duration_since(at) < REREAD {
                return Ok(());
            }
        }
        reads.last = None;
        let mut record = String::new();
        let result = open_holder(&self.holder).and_then(|mut f| f.read_to_string(&mut record));
        let finished = Instant::now();
        let elapsed = finished.duration_since(started);
        reads.longest = reads.longest.max(elapsed);
        if elapsed > SLOW_READ {
            reads.slow = reads.slow.saturating_add(1);
        }
        result.map_err(error)?;
        // A read that stalled cannot extend a grant that expired while it was in progress.
        if !granted(&record, &self.owner, now.saturating_add(elapsed).as_secs())
            || !same_ticket(&record, self.parent)
        {
            return Err("Direct SCAL requires an active gaudi-card grant".into());
        }
        reads.last = expiry(&record).map(|until| (finished, until));
        Ok(())
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let Ok(reads) = self.reads.get_mut() else { return };
        if reads.slow == 0 {
            return;
        }
        let (slow, longest) = (reads.slow, reads.longest);
        let builder = std::thread::Builder::new().name("gaudium-grant-log".into());
        let Ok(log) = crate::threads::spawn_on(builder, move || {
            eprintln!(
                "[gaudium] Direct grant: {slow} holder reads over {} ms, longest {:.1} ms",
                SLOW_READ.as_millis(), longest.as_secs_f64() * 1e3,
            );
        }) else { return };
        let deadline = Instant::now() + Duration::from_millis(25);
        while !log.is_finished() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(Duration::from_millis(1)));
        }
        let _ = crate::threads::wait(log);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant_for_test(dir: &Path) -> Lease {
        Lease {
            parent: Some(12),
            owner: "owner".into(),
            holder: dir.join("holder"),
            reads: std::sync::Mutex::new(Reads::default()),
        }
    }

    const GRANT: &str = "owner=owner\npid=12\nlease_until=99999999999\n";

    #[test]
    fn holder_noatime_falls_back_only_on_eperm() {
        let dir = crate::engine::test_dir::TestDir::new("holder-flags");
        let holder = dir.join("holder");
        std::fs::write(&holder, GRANT).unwrap();

        let mut flags = Vec::new();
        open_holder_with(|flag| {
            flags.push(flag);
            if flag == O_NOATIME {
                Err(io::Error::from_raw_os_error(EPERM))
            } else {
                File::open(&holder)
            }
        }).unwrap();
        assert_eq!(flags, [O_NOATIME, 0]);

        flags.clear();
        let err = open_holder_with(|flag| {
            flags.push(flag);
            Err(io::Error::from(io::ErrorKind::NotFound))
        }).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(flags, [O_NOATIME]);
    }

    #[test]
    fn the_next_holder_read_refuses_a_changed_missing_expired_or_stuck_grant() {
        let dir = crate::engine::test_dir::TestDir::new("holder-refusals");
        let lease = grant_for_test(&dir);
        for next in [
            Some(GRANT.replace("owner=owner", "owner=other")),
            Some(GRANT.replace("pid=12", "pid=13")),
            Some(GRANT.replace("99999999999", "1")),
            Some(format!("{GRANT}stuck=1\n")),
            None,
        ] {
            std::fs::write(&lease.holder, GRANT).unwrap();
            lease.verify().unwrap();
            if let Some(next) = next {
                std::fs::write(&lease.holder, next).unwrap();
            } else {
                std::fs::remove_file(&lease.holder).unwrap();
            }
            // Make the cached read due without relying on a scheduler delay.
            lease.reads.lock().unwrap().last.as_mut().unwrap().0 -= REREAD;
            assert!(lease.verify().is_err());
            assert!(lease.reads.lock().unwrap().last.is_none());
        }
    }

    #[test]
    fn a_blocked_holder_is_counted_and_does_not_pass_a_launch_check() {
        use std::io::Write;
        use std::sync::mpsc;

        let dir = crate::engine::test_dir::TestDir::new("holder-delay");
        let lease = grant_for_test(&dir);
        let holder = lease.holder.clone();
        assert!(std::process::Command::new("mkfifo").arg(&holder).status().unwrap().success());
        let (started, starting) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let check = std::thread::spawn(move || {
            started.send(()).unwrap();
            let allowed = lease.before_program();
            let reads = lease.reads.lock().unwrap();
            done.send((allowed, reads.slow, reads.longest)).unwrap();
        });
        starting.recv().unwrap();
        assert!(result.recv_timeout(SLOW_READ * 3).is_err());
        File::options().write(true).open(&holder).unwrap()
            .write_all(format!("{GRANT}stuck=1\n").as_bytes()).unwrap();
        let (allowed, slow, longest) = result.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(allowed.is_err());
        assert_eq!(slow, 1);
        assert!(longest > SLOW_READ);
        check.join().unwrap();
    }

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
            reads: std::sync::Mutex::new(Reads::default()),
        };
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        // A revoked grant is read again once the reuse interval has passed.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\nstuck=1\n", now + 600))
            .unwrap();
        std::thread::sleep(REREAD);
        assert!(lease.verify().is_err());
        assert!(lease.reads.lock().unwrap().last.is_none());
        // Expiry invalidates the cached grant before the next read.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        lease.reads.lock().unwrap().last = Some((Instant::now(), now - 1));
        std::fs::remove_file(&holder).unwrap();
        assert!(lease.verify().is_err());
        std::fs::remove_dir(&dir).unwrap();
    }
}

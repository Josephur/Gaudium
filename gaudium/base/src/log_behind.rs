//! Lines of the log that no request waits for.
//!
//! `eprintln!` returns once the line is written. A log on a busy disk, or behind a reader that has
//! stopped, can take seconds for that, and a request that writes one ends as much later (#1082).
//! Between [`starts`] and the end of its [`Writer`], one thread writes the lines given to
//! [`log_behind!`](crate::log_behind!), in their order. Without it they are written at once, so a
//! process that never asks for the thread behaves as before.
//!
//! For every line written while a request is served: its times, its copies, a saved prompt that is not
//! read back. What a person needs to understand a fault of the engine, the card or the server goes to
//! the log directly, because the lines still on their way are lost when the process ends hard (`_exit`,
//! a signal). A log that takes more than a second for the last ones at the end loses them too. When
//! more than [`KEPT`] lines wait, new ones are left out and counted. The next written line is followed
//! by that number, so a log that never takes a line again never shows it.
//! `tests/request_log.rs` fails for a new direct write in the code that serves requests.

use std::fmt::Arguments;
use std::fs::File;
use std::io::Write;
use std::os::fd::AsFd;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The lines that may be on their way. A request writes a few of them, so this is many seconds of work.
const KEPT: usize = 4096;
/// A write that takes this long gets a line of its own.
const SLOW: Duration = Duration::from_millis(500);
/// How long the end of the process waits for the last lines.
const END: Duration = Duration::from_secs(1);

enum Said {
    Line(String),
    /// Answers once every line before it is written.
    Asks(SyncSender<()>),
}

struct Queue {
    to: SyncSender<Said>,
    left_out: Arc<AtomicU64>,
}

/// `None` where the thread could not be started.
static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();

/// Waits at its end, for [`END`] at most, until the lines so far are written.
#[must_use]
pub struct Writer(());

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(Some(q)) = QUEUE.get() {
            q.settle(END);
        }
    }
}

/// From here on this process writes the lines of [`log_behind!`](crate::log_behind!) on a thread of their own.
pub fn starts() -> Writer {
    QUEUE.get_or_init(|| {
        // (its own handle: a write that waits must not hold the lock `eprintln!` takes)
        let log = File::from(std::io::stderr().as_fd().try_clone_to_owned().ok()?);
        Queue::to(log, KEPT, SLOW)
    });
    Writer(())
}

/// Writes one line, behind the caller where this process has a [`Writer`].
pub fn line(words: Arguments) {
    match QUEUE.get() {
        Some(Some(q)) => q.line(words),
        _ => eprintln!("{words}"),
    }
}

/// `eprintln!` for a line that no request waits for ([`crate::log_behind`]).
#[macro_export]
macro_rules! log_behind {
    ($($words:tt)*) => { $crate::log_behind::line(format_args!($($words)*)) };
}

impl Queue {
    fn to(mut log: impl Write + Send + 'static, kept: usize, slow: Duration) -> Option<Self> {
        let (to, from) = sync_channel(kept);
        let left_out = Arc::new(AtomicU64::new(0));
        let missing = Arc::clone(&left_out);
        let run = move || writes(&from, &mut log, &missing, slow);
        gaudium_both::threads::spawn_os(std::thread::Builder::new().name("gaudium-log".into()), run).ok()?;
        Some(Self { to, left_out })
    }

    // TODO(rusty-bends-overhaul): returns without waiting, and a line is written or counted as left out.
    fn line(&self, words: Arguments) {
        if self.to.try_send(Said::Line(words.to_string())).is_err() {
            self.left_out.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether every line so far was written before `most` was over.
    fn settle(&self, most: Duration) -> bool {
        let end = Instant::now() + most;
        let (done, is) = sync_channel(1);
        let mut asks = Said::Asks(done);
        loop {
            match self.to.try_send(asks) {
                Ok(()) => return is.recv_timeout(end.saturating_duration_since(Instant::now())).is_ok(),
                Err(TrySendError::Full(back)) if Instant::now() < end => asks = back,
                Err(_) => return false,
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Writes what comes, and says when a line had to wait or was left out. A log that takes nothing any
/// more ends no request, and no process.
fn writes(from: &Receiver<Said>, log: &mut impl Write, left_out: &AtomicU64, slow: Duration) {
    for said in from {
        let words = match said {
            Said::Line(words) => words,
            Said::Asks(done) => {
                let _ = done.send(());
                continue;
            }
        };
        let began = Instant::now();
        // (one write for the line and its end, so that no other line comes between them)
        let _ = log.write_all(format!("{words}\n").as_bytes());
        let took = began.elapsed();
        if took >= slow {
            let _ = log.write_all(format!(
                "[gaudium] log: the line above waited {:.0} ms until it was written (a busy disk, or nothing reads the log); its request did not wait\n",
                took.as_secs_f64() * 1e3,
            ).as_bytes());
        }
        match left_out.swap(0, Ordering::Relaxed) {
            0 => {}
            n => {
                let _ = log.write_all(format!("[gaudium] log: {n} lines are left out, more than {KEPT} were waiting\n").as_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Condvar, Mutex};

    /// A log that takes nothing while it is shut.
    #[derive(Clone, Default)]
    struct Log(Arc<(Mutex<(bool, String)>, Condvar)>);

    impl Log {
        fn shut(&self, shut: bool) {
            self.0.0.lock().unwrap().0 = shut;
            self.0.1.notify_all();
        }

        fn text(&self) -> String {
            self.0.0.lock().unwrap().1.clone()
        }
    }

    impl Write for Log {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let mut log = self.0.1.wait_while(self.0.0.lock().unwrap(), |l| l.0).unwrap();
            log.1.push_str(std::str::from_utf8(bytes).unwrap());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    const LONG: Duration = Duration::from_secs(60);

    #[test]
    fn lines_come_in_their_order_and_an_ordinary_write_is_not_told() {
        let log = Log::default();
        let q = Queue::to(log.clone(), 8, LONG).unwrap();
        for n in 0..5 {
            q.line(format_args!("line {n}"));
        }
        assert!(q.settle(LONG));
        assert_eq!(log.text(), "line 0\nline 1\nline 2\nline 3\nline 4\n");
    }

    #[test]
    fn a_log_that_takes_nothing_holds_nobody_up_and_every_line_is_written_or_counted() {
        let log = Log::default();
        log.shut(true);
        let q = Queue::to(log.clone(), 4, Duration::ZERO).unwrap();
        // (these return although the log is shut)
        for n in 0..20 {
            q.line(format_args!("line {n}"));
        }
        assert!(!q.settle(Duration::from_millis(5)));
        log.shut(false);
        assert!(q.settle(LONG));
        let text = log.text();
        let written = text.lines().filter(|l| l.starts_with("line ")).count();
        let left_out: usize = text.lines().filter_map(|l| l.split_once(" lines are left out")?.0.rsplit(' ').next()?.parse::<usize>().ok()).sum();
        // (four that wait and at most the one the thread already took)
        assert!((4..=5).contains(&written) && written + left_out == 20, "{text}");
        assert!(text.contains("the line above waited"), "{text}");
    }
}

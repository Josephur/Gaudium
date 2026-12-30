//! Waiting for the other side of a Direct worker's link without falling asleep.
//!
//! When the server picks a request's tokens (penalties, a grammar, log probabilities), every row is
//! a round trip between the worker and the server, and the card is idle meanwhile. The work on
//! either side takes some tens of microseconds. A thread that slept until its turn adds more than
//! that: it has to be woken, and its core has lowered its clock. So a side can stay awake: it looks
//! for the next message before it sleeps for it. A look keeps one core busy, for at most [`AWAKE`].
//! A longer wait, as for a long prompt, sleeps as it always did.
//!
//! The worker's waits for the server are short, so it stays awake during every request. The
//! server's last as long as a step of the card, so it stays awake only while it picks the tokens.

use crate::signals::wait_readable;
use std::io::BufReader;
use std::os::fd::AsRawFd;
#[cfg(test)]
use std::os::unix::net::UnixStream;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

/// How long one wait looks before it sleeps: longer than a step of any served model.
const AWAKE: Duration = Duration::from_millis(50);

/// How one side waits for its next message.
#[derive(Default)]
pub(super) struct Wait {
    awake: bool,
    /// When the wait under way began. A timed wait may come back empty and go on.
    since: Option<Instant>,
}

impl Wait {
    pub(super) fn new(awake: bool) -> Self {
        Self { awake, since: None }
    }

    /// The message came: the next wait is a new one.
    pub(super) fn over(&mut self) {
        self.since = None;
    }

    /// Calls `ready` until it finds something or the wait is older than [`AWAKE`].
    // TODO(rusty-bends-overhaul): one wait looks for at most `AWAKE`, however often it comes back,
    // and a side that is not awake never looks.
    fn look<T>(&mut self, mut ready: impl FnMut() -> Option<T>) -> Option<T> {
        if !self.awake {
            return None;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        loop {
            let found = ready();
            if found.is_some() || since.elapsed() >= AWAKE {
                return found;
            }
            std::hint::spin_loop();
        }
    }

    /// Whether the socket behind `read` has something to read by now (its end counts).
    pub(super) fn socket<R: AsRawFd>(&mut self, read: &BufReader<R>) -> bool {
        let fd = read.get_ref().as_raw_fd();
        !read.buffer().is_empty() || self.look(|| wait_readable(fd, 0).then_some(())).is_some()
    }

    /// The next message of a channel. After the look it waits for `limit`, as `recv_timeout` does.
    pub(super) fn recv<T>(&mut self, rx: &Receiver<T>, limit: Duration) -> Result<T, RecvTimeoutError> {
        let looked = self.look(|| match rx.try_recv() {
            Ok(message) => Some(Ok(message)),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err(RecvTimeoutError::Disconnected)),
        });
        let got = looked.unwrap_or_else(|| rx.recv_timeout(limit));
        if !matches!(got, Err(RecvTimeoutError::Timeout)) {
            self.over();
        }
        got
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::mpsc;

    const TICK: Duration = Duration::from_millis(5);

    #[test]
    fn one_wait_looks_no_longer_than_its_time_and_a_sleeping_side_never() {
        let mut looks = 0;
        assert!(Wait::new(false).look(|| Some(looks += 1)).is_none());
        assert_eq!(looks, 0);

        let (mut wait, began) = (Wait::new(true), Instant::now());
        assert!(wait.look(|| None::<()>).is_none());
        assert!(began.elapsed() >= AWAKE);
        // the same wait, back again: one glance
        for _ in 0..3 {
            let mut looks = 0;
            assert!(wait.look(|| { looks += 1; None::<()> }).is_none());
            assert_eq!(looks, 1);
        }
        // its message came: the next wait looks again
        wait.over();
        let mut looks = 0;
        assert_eq!(wait.look(|| { looks += 1; (looks == 3).then_some(looks) }), Some(3));
    }

    #[test]
    fn a_socket_is_ready_with_bytes_and_at_its_end_and_loses_none_of_them() {
        let (a, mut b) = UnixStream::pair().unwrap();
        let (mut read, mut wait) = (BufReader::new(a), Wait::new(true));
        assert!(!wait.socket(&read));
        wait.over();
        let late = std::thread::spawn(move || {
            std::thread::sleep(TICK);
            b.write_all(b"xy").unwrap();
        });
        while !wait.socket(&read) {}
        let mut got = [0; 1];
        read.read_exact(&mut got).unwrap();
        assert!(wait.socket(&read), "the second byte is buffered");
        read.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"y");
        late.join().unwrap();
        assert!(wait.socket(&read), "a peer that has gone ends the wait");
        assert!(read.read_exact(&mut got).is_err());
        // a sleeping side knows what is buffered and leaves the rest to its own read
        let (a, mut b) = UnixStream::pair().unwrap();
        b.write_all(b"z").unwrap();
        assert!(!Wait::new(false).socket(&BufReader::new(a)));
    }

    #[test]
    fn a_channel_gives_every_message_once_in_order_awake_or_not() {
        for awake in [false, true] {
            let (tx, rx) = mpsc::sync_channel(1);
            let mut wait = Wait::new(awake);
            assert_eq!(wait.recv(&rx, TICK), Err(RecvTimeoutError::Timeout));
            let sender = std::thread::spawn(move || (0..200).for_each(|i| tx.send(i).unwrap()));
            let mut got = Vec::new();
            loop {
                match wait.recv(&rx, TICK) {
                    Ok(i) => got.push(i),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            sender.join().unwrap();
            assert_eq!(got, (0..200).collect::<Vec<_>>());
        }
    }
}

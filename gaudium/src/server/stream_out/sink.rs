//! Shared SSE connection sink, cancellation trait, and keep-alive heartbeat loop.

use super::*;

/// What a keep-alive or a write that finds the client gone cancels: the request's entry in the
/// cancel table, which reaches every generation the request runs (each choice of a chat request
/// with `n > 1`, whichever round of a reply with server-side tools runs then), or a flag.
pub(in crate::server) trait Cancel: Send + Sync {
    fn cancel(&self);
}

impl Cancel for AtomicBool {
    fn cancel(&self) {
        self.store(true, Ordering::Relaxed);
    }
}

/// Least time between two prefill progress chunks.
pub(super) const PROGRESS_EVERY_MS: u128 = 100;

/// The connection of one streamed reply, shared by everything that writes to it: the request's
/// own writer, the engine's launch feed and the keep-alive. Each write takes the lock, so a
/// keep-alive line never lands inside another chunk, and the time of the last write tells the
/// keep-alive when the stream has been quiet for a whole heartbeat.
#[derive(Clone)]
pub(in crate::server) struct SseSink {
    pub(super) inner: Arc<(Mutex<SinkState>, Condvar)>,
}

pub(super) struct SinkState {
    pub(super) conn: Conn,
    pub(super) last_write: Instant,
    /// A write failed (the client went away): every later write fails at once.
    pub(super) failed: bool,
    /// The stream ended, or its writer is gone: the keep-alive writes nothing more.
    pub(super) done: bool,
    /// What a failed keep-alive cancels: the request's entry in the cancel table (every
    /// generation it runs, whichever runs now), or, in tests, a flag.
    pub(super) cancel: Option<Arc<dyn Cancel>>,
    /// In tests: when each chunk was written (`last_write` after it) and whether it was a
    /// keep-alive.
    #[cfg(test)]
    pub(super) log: Vec<(Instant, bool)>,
}

impl SseSink {
    /// A sink on a connection whose response head is already written.
    pub fn new(conn: Conn) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(SinkState {
                    conn,
                    last_write: Instant::now(),
                    failed: false,
                    done: false,
                    cancel: None,
                    #[cfg(test)]
                    log: vec![(Instant::now(), false)],
                }),
                Condvar::new(),
            )),
        }
    }

    pub(super) fn state(&self) -> MutexGuard<'_, SinkState> {
        self.inner.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Writes one already-framed SSE payload as one chunk.
    pub fn write(&self, payload: &[u8]) -> io::Result<()> {
        let mut s = self.state();
        if s.failed || s.done {
            return Err(io::ErrorKind::BrokenPipe.into());
        }
        match crate::server::write_sse_chunk(&mut s.conn, payload) {
            Ok(()) => {
                s.last_write = Instant::now();
                #[cfg(test)]
                {
                    let t = s.last_write;
                    s.log.push((t, false));
                }
                Ok(())
            }
            Err(e) => {
                s.failed = true;
                self.inner.1.notify_all();
                Err(e)
            }
        }
    }

    /// A write failed: the client went away.
    pub fn failed(&self) -> bool {
        self.state().failed
    }

    /// Ends the stream: the terminating chunk, unless a write failed. Nothing is written after
    /// it, by the keep-alive or anyone else.
    pub fn end(&self) {
        let mut s = self.state();
        if !s.failed && !s.done {
            crate::server::write_sse_end(&mut s.conn);
        }
        s.done = true;
        self.inner.1.notify_all();
    }

    /// Starts writing `line` whenever `every` passes without a write, until the stream ends or
    /// the returned guard is dropped. A keep-alive write that fails calls `cancel` (the client
    /// went away). `None`: the keep-alive thread could not start (the stream still works).
    pub fn keep_alive(
        &self,
        line: String,
        every: Duration,
        cancel: Arc<dyn Cancel>,
    ) -> Option<KeepAlive> {
        self.state().cancel = Some(cancel);
        let sink = self.clone();
        crate::threads::spawn_os(
            thread::Builder::new().name("gaudium-sse-keepalive".into()),
            move || sink.keep_alive_loop(line.as_bytes(), every),
        )
        .ok()
        .map(|_| KeepAlive(self.clone()))
    }

    pub(super) fn keep_alive_loop(&self, line: &[u8], every: Duration) {
        let every = every.max(Duration::from_millis(1));
        let mut s = self.state();
        let mut probed = false;
        loop {
            if s.done || s.failed {
                return;
            }
            let quiet = s.last_write.elapsed();
            // A client that left is found at once, not a heartbeat later: the card may be reading
            // a long prompt for it, with the next request waiting. One that closed only its
            // sending side looks the same until something is written, so it gets one line early.
            // TODO(rusty-bends-overhaul): at most one line goes out before its heartbeat, and only
            // to a client whose sending side is closed.
            let left = s.conn.dead();
            let ask = !probed && s.conn.peer_closed();
            if quiet < every && !left && !ask {
                s = self
                    .inner
                    .1
                    .wait_timeout(s, (every - quiet).min(CLIENT_CHECK))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
            probed |= ask;
            #[cfg(test)]
            s.log.push((Instant::now(), true));
            // under the lock: no other chunk is half written
            if left || crate::server::write_sse_chunk(&mut s.conn, line).is_err() {
                s.failed = true;
                if let Some(c) = &s.cancel {
                    c.cancel();
                }
                return;
            }
            s.last_write = Instant::now();
        }
    }
}

/// The keep-alive of a streamed reply; dropping it stops it (the stream itself stays open).
pub(in crate::server) struct KeepAlive(pub(super) SseSink);

impl Drop for KeepAlive {
    fn drop(&mut self) {
        let mut s = self.0.state();
        s.done = true;
        self.0.inner.1.notify_all();
    }
}


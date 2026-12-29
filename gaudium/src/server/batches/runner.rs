//! Background batch runner thread, per-thread cancellation hook, and in-memory handler dispatch.

use super::record::{Job, JobEnd, Shape};
use super::*;

// ---------------------------------------------------------------------------------------------
// The runner

thread_local! {
    /// The batch request this thread runs, if any.
    static HOOK: RefCell<Option<Arc<Hook>>> = const { RefCell::new(None) };
}

/// What the runner and the request it runs share.
#[derive(Default)]
pub(super) struct Hook {
    /// The reply's cancel entry, once the request made it.
    pub(super) entry: Mutex<Option<Arc<CancelEntry>>>,
    pub(super) stopped: AtomicBool,
    /// The request found its model not resident and did not run.
    pub(super) deferred: AtomicBool,
}

impl Hook {
    /// The stop of the server cut its reply: the next start of the server runs it again.
    pub(super) fn ended_by_stop(&self) -> bool {
        self.entry.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|e| e.ended_by_stop())
    }

    pub(super) fn stop(&self) {
        let e = self.entry.lock().unwrap_or_else(|e| e.into_inner());
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(e) = e.as_ref() {
            e.cancel();
        }
    }
}

/// The current thread runs a batch request.
pub(in crate::server) fn in_batch() -> bool {
    HOOK.with(|h| h.borrow().is_some())
}

/// A generation starts on this thread: counted unless it is a batch request's.
pub(in crate::server) fn note_generation(state: &AppState) {
    if let Some(b) = state.batches.as_ref().filter(|_| !in_batch()) {
        b.interactive.fetch_add(1, Ordering::SeqCst);
    }
}

/// A request on this thread enters the engine slot's `waiting` count; call it under the slot
/// lock. `true` when it is a batch request's, which the store counts apart until
/// [`left_waiting`].
pub(in crate::server) fn note_waiting(state: &AppState) -> bool {
    let Some(b) = state.batches.as_ref().filter(|_| in_batch()) else {
        return false;
    };
    b.own_waiting.fetch_add(1, Ordering::SeqCst);
    true
}

/// A batch request [`note_waiting`] counted leaves the `waiting` count (under the slot lock, on
/// any thread).
pub(in crate::server) fn left_waiting(state: &AppState) {
    if let Some(b) = state.batches.as_ref() {
        if b.own_waiting.load(Ordering::SeqCst) > 0 {
            b.own_waiting.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Of the engine slot's `waiting` requests, those that are a batch's own (read under the slot
/// lock).
pub(in crate::server) fn own_waiting(state: &AppState) -> u64 {
    state.batches.as_ref().map_or(0, |b| b.own_waiting.load(Ordering::SeqCst))
}

/// A batch request's reply was made: the runner can now cut it short.
pub(in crate::server) fn note_cancel(entry: &Arc<CancelEntry>) {
    HOOK.with(|h| {
        if let Some(hook) = h.borrow().as_ref() {
            let mut slot = hook.entry.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(Arc::clone(entry));
            if hook.stopped.load(Ordering::SeqCst) {
                entry.cancel();
            }
        }
    });
}

/// A batch request on this thread found its model not resident: it is given back, not run.
pub(in crate::server) fn defer() {
    HOOK.with(|h| {
        if let Some(hook) = h.borrow().as_ref() {
            hook.deferred.store(true, Ordering::SeqCst);
        }
    });
}

/// Starts the runner thread.
pub(in crate::server) fn spawn_runner(state: Arc<AppState>) {
    let _ = crate::threads::spawn_os(
        thread::Builder::new().name("gaudium-batches".into()),
        move || {
            let Some(store) = state.batches.clone() else { return };
            while !crate::signals::term_requested() {
                if !step(&state, &store) {
                    store.wait(IDLE_POLL);
                }
            }
        },
    );
}

/// One step of the runner: `false` when there was nothing to run.
pub(in crate::server) fn step(state: &Arc<AppState>, store: &BatchStore) -> bool {
    store.sweep(now_secs(), state.files.as_deref());
    let Some(job) = store.next_job(&|model| state.batch_may_run(model)) else {
        return false;
    };
    let end = run_job(state, store, &job);
    store.finish_job(&job, end);
    true
}

/// The handler's answer, from the bytes it wrote: `(status, body)`.
pub(super) fn parse_response(raw: &[u8]) -> (u16, Vec<u8>) {
    let Some(split) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return (500, b"\"the request ended without a response\"".to_vec());
    };
    let head = String::from_utf8_lossy(&raw[..split]);
    let status = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(500);
    let mut rest = &raw[split + 4..];
    if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        return (status, rest.to_vec());
    }
    let mut out = Vec::new();
    while let Some(eol) = rest.windows(2).position(|w| w == b"\r\n") {
        let n = std::str::from_utf8(&rest[..eol]).ok().and_then(|s| usize::from_str_radix(s.trim(), 16).ok()).unwrap_or(0);
        if n == 0 || rest.len() < eol + 2 + n {
            break;
        }
        out.extend_from_slice(&rest[eol + 2..eol + 2 + n]);
        rest = &rest[(eol + 4 + n).min(rest.len())..];
    }
    (status, out)
}

/// Runs a request through its endpoint's handler on an in-memory connection.
pub(super) fn dispatch(state: &Arc<AppState>, job: &Job) -> (u16, Vec<u8>) {
    let mut headers = std::collections::HashMap::new();
    headers.insert("content-type".to_string(), "application/json".to_string());
    if job.shape == Shape::Messages {
        headers.insert("anthropic-version".to_string(), "2023-06-01".to_string());
    }
    // the request acts as the batch's owner: the server's own key, held in memory only
    if let Some(k) = &state.cfg.api_key {
        headers.insert("authorization".to_string(), format!("Bearer {k}"));
    }
    let req = HttpRequest {
        method: "POST".into(),
        target: job.url.clone(),
        path: job.url.clone(),
        query: Default::default(),
        headers,
        body: job.body.clone(),
        streamed: None,
    };
    let out = Arc::new(Mutex::new(Vec::new()));
    let mut conn = Conn::memory(Arc::clone(&out));
    match job.url.as_str() {
        MESSAGES => crate::server::handle_messages(state, &req, &mut conn),
        "/v1/chat/completions" => crate::server::handle_chat_completions(state, &req, &mut conn),
        "/v1/completions" => crate::server::handle_completions(state, &req, &mut conn, false),
        "/v1/responses" => crate::server::handle_responses(state, &req, &mut conn),
        "/v1/embeddings" => crate::server::embeddings::handle_embeddings(state, &req, &mut conn),
        other => return (400, jq(&format!("{other} is not an endpoint a batch may use")).into_bytes()),
    }
    let raw = std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner()));
    parse_response(&raw)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stop {
    Cancel,
    Preempt,
}

pub(super) fn run_job(state: &Arc<AppState>, store: &BatchStore, job: &Job) -> JobEnd {
    let hook = Arc::new(Hook::default());
    // the idle clock before the request: it runs as no activity of the idle rules
    let mark = state.slot.lock().unwrap().last_activity;
    let seq = store.interactive.load(Ordering::SeqCst);
    let (answer, stop) = thread::scope(|sc| {
        let h = sc.spawn(|| {
            HOOK.with(|c| *c.borrow_mut() = Some(Arc::clone(&hook)));
            let r = dispatch(state, job);
            HOOK.with(|c| *c.borrow_mut() = None);
            r
        });
        let mut stop = None;
        while !h.is_finished() {
            thread::sleep(RUN_POLL);
            // a request that ended while the runner slept keeps its answer
            if stop.is_some() || h.is_finished() {
                continue;
            }
            let quiet = store.interactive.load(Ordering::SeqCst) == seq;
            stop = if store.cancel_requested(&job.batch) {
                Some(Stop::Cancel)
            } else if state.interactive_waiting() || state.idle_verdict(quiet.then_some(mark)).is_some() {
                Some(Stop::Preempt)
            } else {
                None
            };
            if stop.is_some() {
                hook.stop();
            }
        }
        (h.join(), stop)
    });
    if store.interactive.load(Ordering::SeqCst) == seq {
        let mut s = state.slot.lock().unwrap();
        if s.last_activity > mark {
            s.last_activity = mark;
        }
    }
    match (answer, stop) {
        (_, Some(Stop::Cancel)) => JobEnd::Canceled,
        (_, Some(Stop::Preempt)) => JobEnd::GiveBack,
        _ if hook.deferred.load(Ordering::SeqCst) || hook.ended_by_stop() => JobEnd::GiveBack,
        // (refused before it had a reply: the next start of the server runs it)
        (Ok((503 | 529, _)), None) if state.fault_exit.stopping().is_some() => JobEnd::GiveBack,
        (Ok((status, body)), None) => JobEnd::Answered { status, body },
        (Err(_), None) => JobEnd::Answered { status: 500, body: jq("the request's handler panicked").into_bytes() },
    }
}


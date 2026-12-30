//! Waits used by card owners and by the helpers that must return before they can close.
//! On Linux x86-64 both plain Cargo and native OpenRattle builds share the same `ParkTracker`-backed
//! waits so a helper permanently parked by a fault signal ends every wait and lets the card owner
//! drain and close cleanly, while unwinding builds preserve standard Rust panic payloads and
//! unjoined scoped-panic propagation.

use std::{fmt, io, thread};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Parked;

impl fmt::Display for Parked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a card helper thread panicked")
    }
}

impl std::error::Error for Parked {}

impl From<Parked> for String {
    fn from(parked: Parked) -> Self {
        parked.to_string()
    }
}

impl From<Parked> for io::Error {
    fn from(parked: Parked) -> Self {
        io::Error::other(parked)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use tracked::{
    send_to, spawn, sync_channel, JoinHandle, Receiver, Scope, ScopedJoinHandle, SyncSender,
};
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub use {
    std::sync::mpsc::{sync_channel, Receiver, SyncSender},
    thread::{spawn, JoinHandle, Scope, ScopedJoinHandle},
};

#[cfg(not(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
)))]
pub type WaitResult<T> = thread::Result<T>;
#[cfg(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
))]
pub type WaitResult<T> = Result<T, Parked>;

/// A standard thread handle on platforms without the panic guard, or work registered with the guard.
pub trait Wait<T> {
    fn wait(self) -> WaitResult<T>;
    fn is_finished(&self) -> bool;
}

pub fn wait<T>(thread: impl Wait<T>) -> WaitResult<T> {
    thread.wait()
}

/// Propagates a joined Rust unwind in an unwinding build, or returns [`Parked`] when a fault signal
/// parked the helper thread.
pub fn wait_or_unwind<T>(thread: impl Wait<T>) -> Result<T, Parked> {
    #[cfg(not(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    return match thread.wait() {
        Ok(value) => Ok(value),
        Err(panic) if panic.is::<Parked>() => Err(Parked),
        Err(panic) => std::panic::resume_unwind(panic),
    };
    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    thread.wait()
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl<T> Wait<T> for JoinHandle<T> {
    fn wait(self) -> WaitResult<T> {
        self.join()
    }

    fn is_finished(&self) -> bool {
        JoinHandle::is_finished(self)
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
impl<T> Wait<T> for ScopedJoinHandle<'_, T> {
    fn wait(self) -> WaitResult<T> {
        self.join()
    }

    fn is_finished(&self) -> bool {
        ScopedJoinHandle::is_finished(self)
    }
}

/// Encodes a thread name for Linux `PR_SET_NAME`: at most 15 bytes before a guaranteed NUL,
/// stopping early at any interior NUL byte.
// TODO(rusty-bends-overhaul): the returned 16-byte buffer always has a NUL terminator at index <= 15.
#[cfg(any(
    test,
    all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    )
))]
fn comm_bytes(name: &str) -> [u8; 16] {
    let mut buf = [0u8; 16];
    let bytes = name.as_bytes();
    let len = bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(bytes.len())
        .min(15);
    buf[..len].copy_from_slice(&bytes[..len]);
    buf
}

/// Sets Linux's kernel thread name (`/proc/self/task/<tid>/comm`) from
/// `std::thread::current().name()`. OpenRattle's `std::thread::Builder::name` stores
/// the name on the userspace `Thread` without calling `prctl(PR_SET_NAME)`.
// TODO(rusty-bends-overhaul): the buffer passed to PR_SET_NAME is always 16 bytes, contains no
// interior NUL before its terminator, and ends with NUL.
#[cfg(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
))]
#[allow(unsafe_code)]
fn apply_os_name() {
    const PR_SET_NAME: i32 = 15;
    unsafe extern "C" {
        fn prctl(option: i32, ...) -> i32;
    }
    let current = thread::current();
    let Some(name) = current.name() else { return };
    let buf = comm_bytes(name);
    // SAFETY: `buf` is a valid, NUL-terminated 16-byte stack buffer for the duration of `prctl`.
    unsafe {
        let _ = prctl(PR_SET_NAME, buf.as_ptr() as usize, 0usize, 0usize, 0usize);
    }
}

/// Starts an OS thread with `builder`, setting its Linux kernel thread name (`prctl(PR_SET_NAME)`)
/// inside the new thread in native OpenRattle builds. Card helpers that an owner waits on should
/// use [`spawn_on`] (which routes through this helper via `ParkTracker::start`); daemon, guard,
/// and server threads use this helper directly.
pub fn spawn_os<F, T>(builder: thread::Builder, work: F) -> io::Result<thread::JoinHandle<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    #[cfg(not(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    return builder.spawn(work);
    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    builder.spawn(move || {
        crate::panic_guard::own_stack();
        apply_os_name();
        work()
    })
}

/// Starts a scoped OS thread on `std::thread::Scope`, setting its Linux kernel thread name
/// (`prctl(PR_SET_NAME)`) inside the new thread in native OpenRattle builds.
pub fn spawn_scoped_os<'scope, 'env, F, T>(
    builder: thread::Builder,
    scope: &'scope thread::Scope<'scope, 'env>,
    work: F,
) -> io::Result<thread::ScopedJoinHandle<'scope, T>>
where
    F: FnOnce() -> T + Send + 'env,
    T: Send + 'env,
{
    #[cfg(not(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    return builder.spawn_scoped(scope, work);
    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    builder.spawn_scoped(scope, move || {
        crate::panic_guard::own_stack();
        apply_os_name();
        work()
    })
}

pub fn spawn_on<F, T>(builder: thread::Builder, work: F) -> io::Result<JoinHandle<T>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    return builder.spawn(work);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    tracked::spawn_on(builder, work)
}

pub fn spawn_scoped_on<'scope, 'env, F, T>(
    builder: thread::Builder,
    scope: &'scope Scope<'scope, 'env>,
    work: F,
) -> io::Result<ScopedJoinHandle<'scope, T>>
where
    F: FnOnce() -> T + Send + 'env,
    T: Send + 'env,
{
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    return builder.spawn_scoped(scope, work);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    scope.spawn_on(builder, work)
}

/// A permanently parked helper can no longer deliver a message. Its copy of the
/// sender can stay on its stack, so a fault-signal park also ends the wait.
pub fn recv<T>(rx: &std::sync::mpsc::Receiver<T>) -> Result<T, std::sync::mpsc::RecvError> {
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    return rx.recv();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use std::{
            sync::mpsc::{RecvError, RecvTimeoutError},
            time::Duration,
        };
        loop {
            if crate::panic_guard::hit().is_some() {
                return rx.try_recv().map_err(|_| RecvError);
            }
            // The library's `recv` ends only by a sender of its own, and behind a panic none leaves. So look every
            // 20 ms, for 0.2 to 0.3 % of a core per idle worker (#1103).
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(value) => return Ok(value),
                Err(RecvTimeoutError::Disconnected) => return Err(RecvError),
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

/// Lets an owner leave a condition wait after a parked helper can no longer notify it.
/// The caller still checks its own condition after every normal wake.
pub fn wait_for_signal<'a, T>(
    cv: &std::sync::Condvar,
    state: std::sync::MutexGuard<'a, T>,
) -> Option<std::sync::MutexGuard<'a, T>> {
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    return Some(cv.wait(state).unwrap_or_else(|e| e.into_inner()));
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if crate::panic_guard::hit().is_some() {
            return None;
        }
        let (state, _) = cv
            .wait_timeout(state, std::time::Duration::from_millis(20))
            .unwrap_or_else(|e| e.into_inner());
        crate::panic_guard::hit().is_none().then_some(state)
    }
}

/// Sends to a worker's bounded queue, and waits for room in it. If it parked with a full queue,
/// it cannot read a new message and its owner must be able to continue to teardown.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn send_to<T, R>(
    worker: &impl Wait<R>,
    tx: &SyncSender<T>,
    value: T,
) -> Result<(), std::sync::mpsc::SendError<T>> {
    let _ = worker;
    tx.send(value)
}

/// Explicit waits return their normal result. The end of the scope also detects a parked worker
/// whose handle the caller never waited on.
pub fn scope<'env, F, T>(work: F) -> Result<T, Parked>
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
{
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    return Ok(thread::scope(work));
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    tracked::scope(work)
}

/// A fallible scope with an ordinary error path for an implicitly waited-on helper's panic.
pub fn scope_result<'env, F, T, E>(work: F) -> Result<T, E>
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> Result<T, E>,
    E: From<Parked>,
{
    scope(work)?
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod tracked {
    use super::{Parked, Wait, WaitResult};
    use crate::panic_guard::ParkTracker;
    #[cfg(not(feature = "openrattle-native"))]
    use std::{
        any::Any,
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicU8, Ordering},
    };
    use std::{
        cell::{RefCell, UnsafeCell},
        io,
        marker::PhantomData,
        sync::{
            mpsc::{self, RecvError, SendError, TrySendError},
            Arc, Mutex,
        },
        thread,
    };

    pub type JoinHandle<T> = Handle<'static, T>;
    pub type ScopedJoinHandle<'scope, T> = Handle<'scope, T>;

    #[cfg(not(feature = "openrattle-native"))]
    const ANSWER_RUNNING: u8 = 0;
    #[cfg(not(feature = "openrattle-native"))]
    const ANSWER_DROPPED: u8 = 1;
    #[cfg(not(feature = "openrattle-native"))]
    const ANSWER_DONE: u8 = 2;

    /// Captures the first unjoined Rust unwind from a scoped helper in an unwinding build so
    /// [`scope`] propagates it just like `std::thread::scope`. Never touched on the happy path.
    #[cfg(not(feature = "openrattle-native"))]
    #[derive(Default)]
    struct Unjoined(Mutex<Option<Box<dyn Any + Send>>>);

    #[cfg(not(feature = "openrattle-native"))]
    impl Unjoined {
        fn record(&self, payload: Box<dyn Any + Send>) {
            let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
        }

        fn take(&self) -> Option<Box<dyn Any + Send>> {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
        }
    }

    #[cfg(feature = "openrattle-native")]
    type AnswerValue<T> = T;
    #[cfg(not(feature = "openrattle-native"))]
    type AnswerValue<T> = thread::Result<T>;

    /// The worker is the only writer. The waiter reads only after observed completion (or atomic
    /// handoff on an unjoined handle drop in an unwinding build).
    // TODO(rusty-bends-overhaul): `ANSWER_RUNNING -> ANSWER_DROPPED/ANSWER_DONE` ensures at most
    // one side accesses `slot` after publication, and unjoined scoped values drop before `scope`
    // returns.
    struct Answer<T> {
        slot: UnsafeCell<Option<AnswerValue<T>>>,
        #[cfg(not(feature = "openrattle-native"))]
        state: AtomicU8,
        #[cfg(not(feature = "openrattle-native"))]
        unjoined: Option<Arc<Unjoined>>,
    }

    // SAFETY: the tracker (and in unwinding builds, the `ANSWER_*` atomic handoff) synchronizes
    // the worker's write with the sole reader/dropper. A parked worker never resumes and its
    // answer is left alone, even if it had started writing it.
    unsafe impl<T: Send> Sync for Answer<T> {}

    pub struct Handle<'scope, T> {
        tracker: Arc<ParkTracker>,
        answer: Arc<Answer<T>>,
        slot: usize,
        thread: thread::JoinHandle<()>,
        #[cfg(not(feature = "openrattle-native"))]
        waited: bool,
        scope: PhantomData<&'scope ()>,
    }

    impl<T> Handle<'_, T> {
        pub fn thread(&self) -> &thread::Thread {
            self.thread.thread()
        }

        pub fn is_finished(&self) -> bool {
            self.tracker.handle_finished(self.slot)
        }
    }

    impl<T> std::fmt::Debug for Handle<'_, T> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Debug::fmt(&self.thread, f)
        }
    }

    #[cfg(not(feature = "openrattle-native"))]
    impl<T> Drop for Handle<'_, T> {
        #[allow(unsafe_code)]
        fn drop(&mut self) {
            if !self.waited
                && self.answer.state.swap(ANSWER_DROPPED, Ordering::AcqRel) == ANSWER_DONE
            {
                // SAFETY: worker completed and published `slot` via `ANSWER_DONE`; nobody else can
                // access `slot` now.
                if let Some(Err(payload)) = unsafe { (&mut *self.answer.slot.get()).take() } {
                    if let Some(unjoined) = &self.answer.unjoined {
                        unjoined.record(payload);
                    }
                }
            }
        }
    }

    impl<T> Wait<T> for Handle<'_, T> {
        #[allow(unsafe_code)]
        fn wait(self) -> WaitResult<T> {
            #[cfg(not(feature = "openrattle-native"))]
            let mut this = self;
            #[cfg(feature = "openrattle-native")]
            let this = self;
            #[cfg(not(feature = "openrattle-native"))]
            {
                this.waited = true;
            }
            if this.tracker.wait_handle(this.slot) {
                #[cfg(feature = "openrattle-native")]
                return Err(Parked);
                #[cfg(not(feature = "openrattle-native"))]
                return Err(Box::new(Parked));
            }
            // SAFETY: this handle is the sole reader (`waited == true`). The acquired completion
            // indicates that the worker has written the answer and dropped its reference to the slot.
            let got = unsafe { (&mut *this.answer.slot.get()).take() }
                .expect("ended worker left no answer");
            #[cfg(feature = "openrattle-native")]
            return Ok(got);
            #[cfg(not(feature = "openrattle-native"))]
            got
        }

        fn is_finished(&self) -> bool {
            Handle::is_finished(self)
        }
    }

    /// The senders asleep before a full queue, each by the tracker of the worker that reads it. The
    /// worker's end and its park already wake whoever sleeps on that tracker, so room does too.
    #[derive(Default)]
    struct Room(Mutex<Vec<Arc<ParkTracker>>>);

    impl Room {
        fn ask(&self, tracker: &Arc<ParkTracker>) {
            let mut asked = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if !asked.iter().any(|t| Arc::ptr_eq(t, tracker)) {
                asked.push(Arc::clone(tracker));
            }
        }

        fn made(&self) {
            // (not under the lock: the last tracker of a worker may drop work of its caller)
            let asked = std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()));
            asked.iter().for_each(|t| t.notify_change());
        }
    }

    /// A standard bounded queue whose reader wakes [`send_to`]. There is no plain `send`: it would
    /// not return if the reader parked.
    pub fn sync_channel<T>(bound: usize) -> (SyncSender<T>, Receiver<T>) {
        assert!(bound > 0, "a queue without room has no place to wait for");
        let (tx, rx) = mpsc::sync_channel(bound);
        let room = Arc::new(Room::default());
        let gone = Gone(Arc::clone(&room));
        (SyncSender { tx, room }, Receiver { rx, gone })
    }

    pub struct SyncSender<T> {
        tx: mpsc::SyncSender<T>,
        room: Arc<Room>,
    }

    impl<T> SyncSender<T> {
        pub fn try_send(&self, value: T) -> Result<(), TrySendError<T>> {
            self.tx.try_send(value)
        }
    }

    /// Fields drop in this order: the queue is gone before its senders look again.
    pub struct Receiver<T> {
        rx: mpsc::Receiver<T>,
        gone: Gone,
    }

    struct Gone(Arc<Room>);

    impl Drop for Gone {
        fn drop(&mut self) {
            self.0.made();
        }
    }

    impl<T> Receiver<T> {
        pub fn recv(&self) -> Result<T, RecvError> {
            let value = self.rx.recv()?;
            self.gone.0.made();
            Ok(value)
        }

        pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
            std::iter::from_fn(|| self.recv().ok())
        }
    }

    pub struct IntoIter<T>(Receiver<T>);

    impl<T> Iterator for IntoIter<T> {
        type Item = T;

        fn next(&mut self) -> Option<T> {
            self.0.recv().ok()
        }
    }

    impl<T> IntoIterator for Receiver<T> {
        type Item = T;
        type IntoIter = IntoIter<T>;

        fn into_iter(self) -> IntoIter<T> {
            IntoIter(self)
        }
    }

    /// Sends to a worker's bounded queue, and sleeps while that is full. The worker wakes it when it
    /// takes a message, drops the queue, ends or parks. A stop alone gives no message up: a worker
    /// that still runs makes room or ends, and its owner needs the last message to have it end.
    // TODO(rusty-bends-overhaul): no wake is lost. The tracker's count is read first, then the
    // sender asks for room, then it looks at the queue and at the worker. Whatever changes either
    // does so before it adds to the count: the sender saw the change, or its sleep ends at once.
    pub fn send_to<T, R>(
        worker: &Handle<'_, R>,
        tx: &SyncSender<T>,
        mut value: T,
    ) -> Result<(), SendError<T>> {
        let mut asked = false;
        loop {
            let seen = worker.tracker.changes();
            if asked {
                tx.room.ask(&worker.tracker);
            }
            match tx.tx.try_send(value) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Disconnected(v)) => return Err(SendError(v)),
                Err(TrySendError::Full(v)) => value = v,
            }
            #[cfg(any(test, feature = "test-support"))]
            if asked {
                crate::panic_guard::comes_to(1);
            }
            if asked && !worker.tracker.sleep_while_it_works(worker.slot, seen) {
                return Err(SendError(value));
            }
            asked = true;
        }
    }

    pub struct Scope<'scope, 'env: 'scope> {
        tracker: &'scope RefCell<Option<Arc<ParkTracker>>>,
        #[cfg(not(feature = "openrattle-native"))]
        unjoined: &'scope RefCell<Option<Arc<Unjoined>>>,
        env: PhantomData<&'env mut &'env ()>,
    }

    impl<'scope, 'env: 'scope> Scope<'scope, 'env> {
        pub fn spawn<F, T>(&'scope self, work: F) -> ScopedJoinHandle<'scope, T>
        where
            F: FnOnce() -> T + Send + 'env,
            T: Send + 'env,
        {
            self.spawn_on(thread::Builder::new(), work)
                .expect("failed to spawn scoped thread")
        }

        #[allow(unsafe_code)]
        pub(super) fn spawn_on<F, T>(
            &'scope self,
            builder: thread::Builder,
            work: F,
        ) -> io::Result<ScopedJoinHandle<'scope, T>>
        where
            F: FnOnce() -> T + Send + 'env,
            T: Send + 'env,
        {
            // SAFETY: the scope waits for every unjoined worker before 'env ends. A worker
            // borrows 'env, so it cannot retain Scope or start more workers in this scope.
            let mut tracker = self.tracker.borrow_mut();
            let tracker = tracker.get_or_insert_with(ParkTracker::new);
            #[cfg(not(feature = "openrattle-native"))]
            let unjoined = Some(Arc::clone(
                self.unjoined
                    .borrow_mut()
                    .get_or_insert_with(|| Arc::new(Unjoined::default())),
            ));
            unsafe {
                start(
                    tracker,
                    builder,
                    #[cfg(not(feature = "openrattle-native"))]
                    unjoined,
                    work,
                )
            }
        }
    }

    pub(super) fn scope<'env, F, T>(work: F) -> Result<T, Parked>
    where
        F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
    {
        struct WaitOnDrop(RefCell<Option<Arc<ParkTracker>>>);
        impl Drop for WaitOnDrop {
            fn drop(&mut self) {
                if let Some(tracker) = self.0.get_mut() {
                    tracker.wait_all();
                }
            }
        }

        // Many decode steps have nothing to overlap. Keep those scopes on the stack and
        // create a tracker only when the owner starts a helper.
        #[cfg(not(feature = "openrattle-native"))]
        let mut unjoined = RefCell::new(None::<Arc<Unjoined>>);
        let mut wait = WaitOnDrop(RefCell::new(None));
        let result = work(&Scope {
            tracker: &wait.0,
            #[cfg(not(feature = "openrattle-native"))]
            unjoined: &unjoined,
            env: PhantomData,
        });
        // TODO(rusty-bends-overhaul): no scoped borrow leaves this call while a helper can
        // still access it, whether the caller waited explicitly or dropped a handle.
        let parked = wait
            .0
            .get_mut()
            .take()
            .is_some_and(|tracker| tracker.wait_all());
        if parked {
            return Err(Parked);
        }
        #[cfg(not(feature = "openrattle-native"))]
        if let Some(payload) = unjoined.get_mut().take().and_then(|u| u.take()) {
            std::panic::resume_unwind(payload);
        }
        Ok(result)
    }

    pub fn spawn<F, T>(work: F) -> JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        spawn_on(thread::Builder::new(), work).expect("failed to spawn thread")
    }

    #[allow(unsafe_code)]
    pub(super) fn spawn_on<F, T>(builder: thread::Builder, work: F) -> io::Result<JoinHandle<T>>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        // SAFETY: an owned helper and its answer borrow nothing.
        unsafe {
            start(
                &ParkTracker::new(),
                builder,
                #[cfg(not(feature = "openrattle-native"))]
                None,
                work,
            )
        }
    }

    /// `work` must be static, or its scope must wait before its borrows expire.
    #[allow(unsafe_code)]
    unsafe fn start<'scope, 'env: 'scope, F, T>(
        tracker: &Arc<ParkTracker>,
        builder: thread::Builder,
        #[cfg(not(feature = "openrattle-native"))] unjoined: Option<Arc<Unjoined>>,
        work: F,
    ) -> io::Result<Handle<'scope, T>>
    where
        F: FnOnce() -> T + Send + 'env,
        T: Send + 'env,
    {
        let answer = Arc::new(Answer {
            slot: UnsafeCell::new(None),
            #[cfg(not(feature = "openrattle-native"))]
            state: AtomicU8::new(ANSWER_RUNNING),
            #[cfg(not(feature = "openrattle-native"))]
            unjoined,
        });
        let worker = Arc::clone(&answer);
        // SAFETY: caller ensures this work is owned or waits for it before 'env ends.
        let (slot, thread) = unsafe {
            tracker.start(builder, move || {
                #[cfg(feature = "openrattle-native")]
                {
                    let end = work();
                    // SAFETY: this worker is the sole writer. Completion is recorded after it
                    // has returned and dropped its copy of the answer slot.
                    *worker.slot.get() = Some(end);
                }
                #[cfg(not(feature = "openrattle-native"))]
                {
                    let end = catch_unwind(AssertUnwindSafe(work));
                    // SAFETY: this worker is the sole writer before publishing `ANSWER_DONE`.
                    *worker.slot.get() = Some(end);
                    if worker.state.swap(ANSWER_DONE, Ordering::AcqRel) == ANSWER_DROPPED {
                        // SAFETY: handle already dropped; we are the sole remaining accessor.
                        if let Some(Err(payload)) = (&mut *worker.slot.get()).take() {
                            if let Some(unjoined) = &worker.unjoined {
                                unjoined.record(payload);
                            }
                        }
                    }
                }
            })?
        };
        Ok(Handle {
            tracker: Arc::clone(tracker),
            answer,
            slot,
            thread,
            #[cfg(not(feature = "openrattle-native"))]
            waited: false,
            scope: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_and_scoped_waits_keep_the_original_panic_payloads() {
        let panic = |n| move || std::panic::panic_any(n);
        let err = wait(spawn(panic(7u32))).unwrap_err();
        assert_eq!(err.downcast_ref::<u32>(), Some(&7));
        let err = scope(|s| wait(s.spawn(panic(9u32)))).unwrap().unwrap_err();
        assert_eq!(err.downcast_ref::<u32>(), Some(&9));
    }

    #[test]
    fn unwinding_helper_panics_let_the_mock_card_end_once() {
        struct Card<'a>(&'a mut Vec<&'static str>);
        impl Drop for Card<'_> {
            fn drop(&mut self) {
                self.0
                    .extend(["drain_compute", "drain_h2d", "drain_d2h", "unmap", "close"]);
            }
        }
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                std::panic::panic_any("drop");
            }
        }

        for phase in ["load", "serve", "drop"] {
            let mut trace = vec!["open", "submit"];
            let card = Card(&mut trace);
            match phase {
                "load" => {
                    assert!(std::panic::catch_unwind(|| scope(|s| {
                        s.spawn(|| panic!("load"));
                    }))
                    .is_err());
                }
                "serve" => {
                    let result = wait(spawn(|| std::panic::panic_any("serve")));
                    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"serve"));
                }
                _ => {
                    let result = scope(|s| wait(s.spawn(|| drop(PanicOnDrop)))).unwrap();
                    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"drop"));
                }
            }
            drop(card);
            assert_eq!(
                trace,
                [
                    "open",
                    "submit",
                    "drain_compute",
                    "drain_h2d",
                    "drain_d2h",
                    "unmap",
                    "close"
                ]
            );
        }
    }

    #[test]
    fn scope_waits_for_borrowed_work_and_preserves_the_owner_error() {
        let mut value = 0;
        let error = scope_result(|s| -> Result<(), String> {
            s.spawn(|| value += 1);
            Err("owner error".into())
        });
        assert_eq!(value, 1);
        assert_eq!(error, Err("owner error".into()));
        assert!(std::panic::catch_unwind(|| scope(|s| {
            s.spawn(|| panic!("unjoined helper"));
        }))
        .is_err());
    }

    #[test]
    fn comm_bytes_truncates_at_15_bytes_and_interior_nul() {
        assert_eq!(&comm_bytes("panic-guard")[..12], b"panic-guard\0");
        assert_eq!(comm_bytes("gaudium-idle-park"), *b"gaudium-idle-pa\0");
        assert_eq!(&comm_bytes("abc\0def")[..4], b"abc\0");
        assert_eq!(comm_bytes("abc\0def")[15], 0);
        assert_eq!(comm_bytes(""), [0u8; 16]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(unsafe_code)]
    fn named_threads_set_proc_task_comm() {
        unsafe extern "C" {
            fn gettid() -> i32;
        }
        let read_comm = || -> String {
            // SAFETY: `gettid` takes no arguments and returns the calling thread's kernel tid.
            let tid = unsafe { gettid() };
            std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                .unwrap()
                .trim_end_matches('\n')
                .to_string()
        };
        let got = spawn_os(thread::Builder::new().name("gaudium-idle-park".into()), read_comm)
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(got, "gaudium-idle-pa");
        let got = wait(
            spawn_on(thread::Builder::new().name("gaudium-live-hb".into()), read_comm).unwrap(),
        )
        .unwrap();
        assert_eq!(got, "gaudium-live-hb");
        let got = scope(|s| {
            wait(
                spawn_scoped_on(thread::Builder::new().name("direct-readouts".into()), s, read_comm)
                    .unwrap(),
            )
            .unwrap()
        })
        .unwrap();
        assert_eq!(got, "direct-readouts");
        let got = thread::scope(|s| {
            spawn_scoped_os(thread::Builder::new().name("image-group".into()), s, read_comm)
                .unwrap()
                .join()
                .unwrap()
        });
        assert_eq!(got, "image-group");
    }
}

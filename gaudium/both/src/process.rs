//! Native Linux subprocesses. The pinned OpenRattle library can build commands,
//! but does not yet start them on Linux. Keep all code in the parent. The
//! platform's spawn implementation applies the descriptor actions in the child.
//!
//! Every launch returns the kernel's handle to its child together with the
//! child. Signals and waits go through that handle, so they need no new
//! descriptor later and never reach a process that took over the number.
//!
//! The target may open a device as soon as it runs, so whatever a launch
//! needs is secured before its child exists, and no launch fails and ends a
//! target that has started. Only a queue waiter that could not become the
//! queue tool is ended by its launch: its target never ran.
use std::collections::BTreeMap;
use std::ffi::{CString, OsStr, OsString};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

mod linux;

pub struct Command {
    command: std::process::Command,
    clear: bool,
    stdio: [Stdio; 3],
    pass: Vec<i32>,
    queue_parent: Option<u32>,
}

pub enum Stdio {
    Default,
    Inherit,
    Pipe,
    Null,
    Descriptor(OwnedFd),
}

impl Stdio {
    pub fn piped() -> Self {
        Self::Pipe
    }

    pub fn null() -> Self {
        Self::Null
    }

    pub fn inherit() -> Self {
        Self::Inherit
    }
}

impl From<File> for Stdio {
    fn from(file: File) -> Self {
        Self::Descriptor(file.into())
    }
}

impl From<OwnedFd> for Stdio {
    fn from(fd: OwnedFd) -> Self {
        Self::Descriptor(fd)
    }
}

fn bad_input() -> io::Error {
    io::Error::from_raw_os_error(22)
}

fn argument(s: &OsStr) -> io::Result<CString> {
    CString::new(s.as_bytes()).map_err(|_| bad_input())
}

impl Command {
    pub fn new<S: AsRef<OsStr>>(program: S) -> Self {
        Self {
            command: std::process::Command::new(program.as_ref()),
            clear: false,
            stdio: [Stdio::Default, Stdio::Default, Stdio::Default],
            pass: Vec::new(),
            queue_parent: None,
        }
    }

    pub fn arg<S: AsRef<OsStr>>(&mut self, arg: S) -> &mut Self {
        self.command.arg(arg.as_ref());
        self
    }

    pub fn args<I: IntoIterator<Item = S>, S: AsRef<OsStr>>(&mut self, args: I) -> &mut Self {
        for arg in args {
            self.arg(arg);
        }
        self
    }

    pub fn env<K: AsRef<OsStr>, V: AsRef<OsStr>>(&mut self, k: K, v: V) -> &mut Self {
        self.command.env(k.as_ref(), v.as_ref());
        self
    }

    pub fn envs<I, K, V>(&mut self, vars: I) -> &mut Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        for (k, v) in vars {
            self.env(k, v);
        }
        self
    }

    pub fn env_remove<K: AsRef<OsStr>>(&mut self, k: K) -> &mut Self {
        self.command.env_remove(k.as_ref());
        self
    }

    pub fn env_clear(&mut self) -> &mut Self {
        self.command.env_clear();
        self.clear = true;
        self
    }

    pub fn stdin(&mut self, io: Stdio) -> &mut Self {
        self.stdio[0] = io;
        self
    }

    pub fn stdout(&mut self, io: Stdio) -> &mut Self {
        self.stdio[1] = io;
        self
    }

    pub fn stderr(&mut self, io: Stdio) -> &mut Self {
        self.stdio[2] = io;
        self
    }

    fn environment(&self) -> io::Result<Vec<CString>> {
        let mut vars: BTreeMap<OsString, OsString> = BTreeMap::new();
        if !self.clear {
            vars.extend(std::env::vars_os());
        }
        for (k, v) in self.command.get_envs() {
            if k.is_empty() || k.as_bytes().contains(&b'=') || k.as_bytes().contains(&0) {
                return Err(bad_input());
            }
            if let Some(value) = v {
                vars.insert(k.to_os_string(), value.to_os_string());
            } else {
                vars.remove(k);
            }
        }
        let mut env = Vec::with_capacity(vars.len());
        for (mut k, v) in vars {
            k.push("=");
            k.push(v);
            env.push(argument(&k)?);
        }
        Ok(env)
    }

    /// Pass this descriptor on the next launch attempt only. Reusing the
    /// command, even after an error, cannot reuse a recycled descriptor.
    ///
    /// # Safety
    /// The descriptor must name the same shared object until spawn returns.
    pub unsafe fn inherit_fd(&mut self, fd: i32) {
        self.pass.push(fd);
    }

    /// The queue lock must be released if the thread that started it dies.
    pub fn queue_waiter(&mut self) {
        self.queue_parent = Some(std::process::id());
    }

    pub fn spawn(&mut self) -> io::Result<Child> {
        self.start(false)
    }

    fn start(&mut self, capture: bool) -> io::Result<Child> {
        // Discard borrowed descriptor numbers on every exit, including failures
        // while encoding arguments or preparing the child's pipes.
        let mut pass = std::mem::take(&mut self.pass);
        let mut args = Vec::new();
        let handoff = if let Some(parent) = self.queue_parent {
            if self.command.get_args().next() != Some(OsStr::new("lock")) {
                return Err(bad_input());
            }
            let (reader, writer) = io::pipe()?;
            let writer = linux::above_stdio(writer.as_raw_fd())?;
            pass.push(writer.as_raw_fd());
            args.push(CString::new(WAITER).unwrap());
            args.push(CString::new(parent.to_string()).unwrap());
            args.push(CString::new(writer.as_raw_fd().to_string()).unwrap());
            Some((reader, writer))
        } else {
            None
        };
        args.push(argument(self.command.get_program())?);
        for arg in self.command.get_args() {
            args.push(argument(arg)?);
        }
        let env = self.environment()?;
        let mut fds = [-1; 3];
        let mut stdin = None;
        let mut input = None;
        let mut output = [None, None];
        let mut writers = Vec::new();
        for (dst, stream) in self.stdio.iter().enumerate() {
            fds[dst] = match stream {
                Stdio::Inherit => -1,
                Stdio::Null => -2,
                Stdio::Descriptor(file) => file.as_raw_fd(),
                Stdio::Default if !capture => -1,
                Stdio::Default if dst == 0 => -2,
                Stdio::Pipe | Stdio::Default => {
                    let (r, w) = io::pipe()?;
                    if dst == 0 {
                        let fd = r.as_raw_fd();
                        input = Some(r);
                        stdin = Some(w);
                        fd
                    } else {
                        let fd = w.as_raw_fd();
                        output[dst - 1] = Some(r);
                        writers.push(w);
                        fd
                    }
                }
            };
        }
        // A target that cannot be started or numbered fails the launch here,
        // before it runs.
        let (handle, number) = linux::start(&args, &env, &fds, &pass, self.queue_parent.is_some())?;
        drop(input);
        drop(writers);
        let [stdout, stderr] = output;
        // TODO(rusty-bends-overhaul): a launch never signals a target that has started.
        let (pid, state) = match number {
            linux::Number::Known(pid) => (pid, State::Running(Arc::new(handle))),
            // Reaped by somebody else already: nothing is left to own.
            linux::Number::Reaped => (unnumbered(), State::Lost),
            // The target runs and may hold a device. It stays under its
            // handle for its owner to end in order, without a number.
            linux::Number::Untold => (unnumbered(), State::Running(Arc::new(handle))),
        };
        let mut child = Child {
            pid,
            state,
            stdin,
            stdout,
            stderr,
        };
        if let Some((reader, writer)) = handoff {
            drop(writer);
            if let Err(e) = await_exec(reader) {
                // The child is still this program's own image, not the queue tool.
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        }
        Ok(child)
    }

    pub fn output(&mut self) -> io::Result<Output> {
        self.start(true)?.wait_with_output()
    }

    pub fn status(&mut self) -> io::Result<ExitStatus> {
        self.spawn()?.wait()
    }
}

pub struct Output {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

pub struct Child {
    pub stdin: Option<io::PipeWriter>,
    pub stdout: Option<io::PipeReader>,
    pub stderr: Option<io::PipeReader>,
    pid: i32,
    state: State,
}

enum State {
    /// Not reaped by this process yet. The handle names this child only.
    Running(Arc<File>),
    Exited(ExitStatus),
    /// Somebody else reaped it. Its status is gone and nothing names it.
    Lost,
}

/// A number for a child whose own number is not known: it was lost before
/// the launch returned, or the kernel did not tell it. It is above every
/// number Linux gives a process, so it can reach none, and no two children
/// get the same, so whoever keeps children by number keeps them apart.
// TODO(rusty-bends-overhaul): two children of one process never share a number that is not the kernel's.
fn unnumbered() -> i32 {
    // PID_MAX_LIMIT of the 64-bit kernel.
    const LAST_PROCESS: i32 = 1 << 22;
    static NEXT: AtomicI32 = AtomicI32::new(i32::MAX);
    let next = |n: i32| (n > LAST_PROCESS + 1).then(|| n - 1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, next)
        .unwrap_or(LAST_PROCESS + 1)
}

#[derive(Clone, Copy, Debug)]
pub struct ExitStatus(i32);

impl ExitStatus {
    pub fn success(&self) -> bool {
        self.0 == 0
    }

    pub fn code(&self) -> Option<i32> {
        (self.0 & 127 == 0).then_some((self.0 >> 8) & 255)
    }
}

impl std::fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.code() {
            Some(code) => write!(f, "exit status: {code}"),
            None => write!(f, "signal: {}", self.0 & 127),
        }
    }
}

impl Child {
    pub fn id(&self) -> u32 {
        self.pid as u32
    }

    /// The handle of the launch, until this process has reaped the child.
    pub(crate) fn handle(&self) -> Option<Arc<File>> {
        match &self.state {
            State::Running(handle) => Some(Arc::clone(handle)),
            _ => None,
        }
    }

    // TODO(rusty-bends-overhaul): only the handle of the launch ever carries a signal.
    fn signal(&self, signal: i32) -> io::Result<()> {
        match &self.state {
            State::Running(handle) => linux::signal(handle, signal),
            _ => Err(io::Error::from_raw_os_error(linux::ESRCH)),
        }
    }

    /// Ends the child at once. A child that is already reaped needs no
    /// signal: that is no error, and `try_wait` tells the two apart.
    pub fn kill(&mut self) -> io::Result<()> {
        match self.signal(linux::SIGKILL) {
            Err(e) if e.raw_os_error() == Some(linux::ESRCH) => Ok(()),
            sent => sent,
        }
    }

    /// Asks the child to end with SIGTERM, whether or not it handles the
    /// signal yet. `Ok`: sent to this child, which is not reaped. It may
    /// have exited already. ESRCH: it is reaped and nobody was signalled.
    /// Any other error is the kernel's own.
    pub fn terminate(&self) -> io::Result<()> {
        self.signal(linux::SIGTERM)
    }

    // TODO(rusty-bends-overhaul): an exit or a loss is final, and both release the handle.
    fn reap(&mut self, block: bool) -> io::Result<Option<ExitStatus>> {
        let found = match &self.state {
            State::Exited(status) => return Ok(Some(*status)),
            State::Lost => return Err(io::Error::from_raw_os_error(linux::ECHILD)),
            State::Running(handle) => linux::reap(handle, block),
        };
        match found {
            Ok(Some(word)) => {
                let status = ExitStatus(word);
                self.state = State::Exited(status);
                Ok(Some(status))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                if error.raw_os_error() == Some(linux::ECHILD) {
                    self.state = State::Lost;
                }
                Err(error)
            }
        }
    }

    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        self.reap(false)
    }

    pub fn wait_with_output(mut self) -> io::Result<Output> {
        drop(self.stdin.take());
        let [stdout, stderr] = match linux::capture([self.stdout.take(), self.stderr.take()]) {
            Ok(result) => result,
            Err(e) => {
                let _ = self.kill();
                let _ = self.wait();
                return Err(e);
            }
        };
        Ok(Output {
            status: self.wait()?,
            stdout,
            stderr,
        })
    }

    pub fn wait(&mut self) -> io::Result<ExitStatus> {
        drop(self.stdin.take());
        self.reap(true)?
            .ok_or_else(|| io::Error::from_raw_os_error(linux::ECHILD))
    }
}

/// The launcher stays alive until the waiter has armed its death signal
/// and the status pipe has closed on exec. A bare EOF is not success.
fn await_exec(pipe: io::PipeReader) -> io::Result<()> {
    use std::io::Read;
    let mut data = Vec::new();
    pipe.take(9).read_to_end(&mut data)?;
    let os_error = |bytes: &[u8]| {
        let code = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        io::Error::from_raw_os_error(if code > 0 { code } else { 5 })
    };
    match data.as_slice() {
        [0, 0, 0, 0] => Ok(()),
        [0, 0, 0, 0, _, _, _, _] => Err(os_error(&data[4..])),
        [_, _, _, _] => Err(os_error(&data)),
        _ => Err(io::Error::from_raw_os_error(5)),
    }
}

// posix_spawn cannot install a Linux parent-death signal. Only a queue
// waiter re-enters the current image under this private argv[0]. It arms
// the signal before replacing itself with the queue tool, retaining the PID.
const WAITER: &str = "gaudium/queue-waiter";

/// Call before starting the normal engine, registering handlers or opening
/// a device. A failed handoff must never enter the engine's main routine.
pub fn run_queue_waiter() {
    let mut words = std::env::args_os();
    if words.next().as_deref() != Some(OsStr::new(WAITER)) {
        return;
    }
    let parent = words.next().and_then(|s| s.to_str()?.parse::<i32>().ok());
    let descriptor = words.next().and_then(|s| s.to_str()?.parse::<i32>().ok());
    let args: io::Result<Vec<_>> = words.map(|s| argument(&s)).collect();
    if let (Some(parent), Some(fd), Ok(args)) = (parent, descriptor, args) {
        if parent > 0 && fd >= 3 && args.get(1).map(|s| s.as_bytes()) == Some(&b"lock"[..]) {
            linux::exec_waiter(parent, fd, &args);
        }
    }
    std::process::exit(126);
}

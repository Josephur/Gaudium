//! Finds the address a started test server listens on, in its log.

use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::Path;
use gaudium_base::process::Child;
use std::time::{Duration, Instant};

/// Upper bound on how long a test server may run without either announcing its
/// listening address or exiting. Generous enough for loaded CI/build hosts while
/// still failing with the server log if startup hangs.
const STARTUP_LIMIT: Duration = Duration::from_secs(300);

/// Why [`wait_for_listening`] did not observe a listening address.
#[derive(Debug)]
pub(crate) enum WaitError {
    /// The server process exited before announcing a listening address.
    Exited(String),
    /// The server stayed alive past [`STARTUP_LIMIT`] without announcing a listening address.
    TimedOut(String),
    /// Reading the server log failed with an error other than `NotFound`.
    LogIo(String),
}

impl fmt::Display for WaitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exited(msg) | Self::TimedOut(msg) | Self::LogIo(msg) => f.write_str(msg),
        }
    }
}

/// The address the server bound before announcing that it was ready.
fn listening_addr(log: &str) -> Option<SocketAddr> {
    log.lines().find_map(|line| {
        let (addr, _) = line.strip_prefix("[server] listening on http://")?.split_once('/')?;
        let addr: SocketAddr = addr.parse().ok()?;
        (addr.port() != 0).then_some(addr)
    })
}

fn read_log(log: &Path) -> Result<String, WaitError> {
    match std::fs::read_to_string(log) {
        Ok(text) => Ok(text),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(WaitError::LogIo(format!(
            "could not read server log {}: {e}",
            log.display()
        ))),
    }
}

/// Waits until `child` writes its `[server] listening on http://...` line to `log`
/// (`Ok(addr)`), exits before listening (`Err(WaitError::Exited(..))`), fails log I/O
/// (`Err(WaitError::LogIo(..))`), or exceeds [`STARTUP_LIMIT`] (`Err(WaitError::TimedOut(..))`).
pub(crate) fn wait_for_listening(child: &mut Child, log: &Path) -> Result<SocketAddr, WaitError> {
    let deadline = Instant::now() + STARTUP_LIMIT;
    loop {
        let text = read_log(log)?;
        if let Some(addr) = listening_addr(&text) {
            return Ok(addr);
        }
        if let Some(status) = child.try_wait().unwrap() {
            let text = read_log(log)?;
            if let Some(addr) = listening_addr(&text) {
                return Ok(addr);
            }
            return Err(WaitError::Exited(format!(
                "server exited early ({status}): {text}"
            )));
        }
        if Instant::now() >= deadline {
            return Err(WaitError::TimedOut(format!(
                "server did not announce a listening address within {}s: {text}",
                STARTUP_LIMIT.as_secs()
            )));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

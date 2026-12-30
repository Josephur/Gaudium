//! One accepted client connection: plain HTTP or TLS on the same port.
//!
//! The first byte a client sends says which protocol it speaks (`gaudium/decisions/src/tls_listener.rs`,
//! `ls_proto`): a TLS handshake record, or the first letter of an HTTP request line. Handlers
//! read and write a [`Conn`] and do not know which of the two it is, except where the protocol
//! decides what is sent: a plain-HTTP request may be sent to HTTPS (`ls_plain_act`), and a TLS
//! connection's responses carry Strict-Transport-Security (`ls_sends_hsts`, [`Conn::hsts_line`]).

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::stream_out::Cancel;
use crate::core::listener::{conn_protocol, sends_hsts, ConnProtocol};
use crate::tls::{TlsServer, TlsStream};

/// How long a client has to send its first byte and to finish the TLS handshake.
const OPENING_TIMEOUT: Duration = Duration::from_secs(30);

/// How often a request whose reply is written in one piece looks whether its client is there.
pub(super) const CLIENT_CHECK: Duration = Duration::from_millis(250);

/// What was written on a connection so far.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Written {
    Nothing,
    /// The interim response that asks a client that closed its sending side whether it still reads.
    Probe,
    Reply,
}

pub(super) struct Conn {
    pub(super) peer: Option<std::net::IpAddr>,
    io: Io,
    proto: ConnProtocol,
    /// The `Strict-Transport-Security` header line responses on this connection carry, with its
    /// CRLF, or empty.
    hsts: Arc<str>,
    /// Shared by every handle, so a probe never lands inside a reply.
    written: Arc<Mutex<Written>>,
    /// The client speaks HTTP/1.1, so it accepts an interim response.
    interim: bool,
    /// The response asks the client not to send the request again by itself.
    no_retry: bool,
}

enum Io {
    Plain(TcpStream),
    /// Shared so a streaming writer can hold a second handle; one thread uses it at a time.
    Tls(Arc<Mutex<TlsStream>>),
    /// A request the server makes of itself (a batch's): nothing to read, and the response
    /// collected in memory.
    Memory(Arc<Mutex<Vec<u8>>>),
}

/// The header line for `max_age` seconds: no `includeSubDomains`, no `preload` (the server
/// speaks for its own name only).
pub(super) fn hsts_header(max_age: u64) -> String {
    format!("Strict-Transport-Security: max-age={max_age}\r\n")
}

impl From<TcpStream> for Conn {
    fn from(s: TcpStream) -> Self {
        Conn {
            peer: s.peer_addr().ok().map(|a| a.ip().to_canonical()),
            io: Io::Plain(s),
            proto: ConnProtocol::Plain,
            hsts: Arc::from(""),
            written: Arc::new(Mutex::new(Written::Nothing)),
            interim: false,
            no_retry: false,
        }
    }
}

impl Conn {
    /// A connection whose response is collected in `out` (a request the server makes of itself:
    /// loopback, plain, nothing to read).
    pub fn memory(out: Arc<Mutex<Vec<u8>>>) -> Conn {
        Conn {
            peer: Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)),
            io: Io::Memory(out),
            proto: ConnProtocol::Plain,
            hsts: Arc::from(""),
            written: Arc::new(Mutex::new(Written::Nothing)),
            interim: false,
            no_retry: false,
        }
    }

    /// Takes an accepted socket: looks at the client's first byte and, for a TLS client, runs
    /// the handshake. `None`: the client sent nothing, spoke TLS to a server without a
    /// certificate, or the handshake failed (the socket is closed). Responses on a TLS
    /// connection carry `Strict-Transport-Security: max-age=<hsts_max_age>`.
    pub fn open(tcp: TcpStream, tls: Option<&TlsServer>, hsts_max_age: u64) -> Option<Conn> {
        let _ = tcp.set_read_timeout(Some(OPENING_TIMEOUT));
        let mut first = [0u8; 1];
        match tcp.peek(&mut first) {
            Ok(1) => {}
            _ => return None,
        }
        let proto = conn_protocol(first[0], tls.is_some());
        let peer = tcp.peer_addr().ok().map(|a| a.ip().to_canonical());
        let io = match proto {
            ConnProtocol::Plain => Io::Plain(tcp),
            ConnProtocol::Drop => return None,
            ConnProtocol::Tls => {
                let _ = tcp.set_write_timeout(Some(OPENING_TIMEOUT));
                let stream = tls?.accept(tcp).ok()?;
                let _ = stream.set_write_timeout(None);
                Io::Tls(Arc::new(Mutex::new(stream)))
            }
        };
        let hsts = if sends_hsts(proto) {
            Arc::from(hsts_header(hsts_max_age))
        } else {
            Arc::from("")
        };
        Some(Conn {
            peer,
            io,
            proto,
            hsts,
            written: Arc::new(Mutex::new(Written::Nothing)),
            interim: false,
            no_retry: false,
        })
    }

    /// The protocol the connection speaks.
    pub fn protocol(&self) -> ConnProtocol {
        self.proto
    }

    /// The `Strict-Transport-Security` header line (with its CRLF) every response head on this
    /// connection carries, or `""`.
    pub fn hsts_line(&self) -> &str {
        &self.hsts
    }

    /// The response that follows is one the same request would get again.
    pub fn no_retry(&mut self, yes: bool) {
        self.no_retry = yes;
    }

    /// The header line (with its CRLF) by which common client libraries leave out the repetitions they
    /// make behind a 5xx, or `""`.
    pub fn retry_line(&self) -> &'static str {
        if self.no_retry { "X-Should-Retry: false\r\n" } else { "" }
    }

    /// A second handle on the same connection.
    pub fn try_clone(&self) -> io::Result<Conn> {
        let io = match &self.io {
            Io::Plain(s) => Io::Plain(s.try_clone()?),
            Io::Tls(s) => Io::Tls(Arc::clone(s)),
            Io::Memory(m) => Io::Memory(Arc::clone(m)),
        };
        Ok(Conn {
            io,
            peer: self.peer,
            proto: self.proto,
            hsts: Arc::clone(&self.hsts),
            written: Arc::clone(&self.written),
            interim: self.interim,
            no_retry: self.no_retry,
        })
    }

    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match &self.io {
            Io::Plain(s) => s.set_read_timeout(t),
            Io::Tls(s) => lock(s).set_read_timeout(t),
            Io::Memory(_) => Ok(()),
        }
    }

    /// How long one write may block before it returns `WouldBlock` (`None`: as long as it takes).
    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        match &self.io {
            Io::Plain(s) => s.set_write_timeout(t),
            Io::Tls(s) => lock(s).set_write_timeout(t),
            Io::Memory(_) => Ok(()),
        }
    }

    /// The client closed its side of the connection (also seen while unread bytes wait, so a TLS
    /// client's goodbye counts). Asked while a request waits in the card queue. A client that
    /// closes only its sending side looks the same as one that went away, and is taken for
    /// one (as common HTTP servers do): the card is not taken from a job for a reply that nobody
    /// may read.
    pub fn peer_closed(&self) -> bool {
        match &self.io {
            Io::Plain(s) => poll_now(s) & (POLLRDHUP | POLLHUP | POLLERR) != 0,
            Io::Tls(s) => poll_now(lock(s).tcp()) & (POLLRDHUP | POLLHUP | POLLERR) != 0,
            Io::Memory(_) => false,
        }
    }

    /// The connection is dead in both directions: nobody can read a reply.
    pub(super) fn dead(&self) -> bool {
        match &self.io {
            Io::Plain(s) => poll_now(s) & (POLLHUP | POLLERR) != 0,
            Io::Tls(s) => poll_now(lock(s).tcp()) & (POLLHUP | POLLERR) != 0,
            Io::Memory(_) => false,
        }
    }

    /// The client speaks HTTP/1.1 (RFC 9110 15.2: it accepts interim responses, an HTTP/1.0
    /// client must not get one).
    pub fn accepts_interim(&mut self, yes: bool) {
        self.interim = yes;
    }

    /// The client went away and nobody will read the reply, as far as can be told before the
    /// reply begins. Ask again after a while: a client that closed only its sending side and one
    /// that left look the same until something is written, so the first call that finds the side
    /// closed sends one `100 Continue`, which a client that still reads skips and the host of one
    /// that left answers with a reset, which a later call sees.
    pub fn client_left(&self) -> bool {
        let mut written = self.written.lock().unwrap_or_else(|e| e.into_inner());
        // TODO(proof #1217): at most one probe is written, and none after the reply began
        if *written == Written::Nothing && self.interim && self.peer_closed() && !self.dead() {
            *written = Written::Probe;
            let line = b"HTTP/1.1 100 Continue\r\n\r\n";
            return match &self.io {
                Io::Plain(s) => (&*s).write_all(line).is_err(),
                Io::Tls(s) => lock(s).write_all(line).is_err(),
                Io::Memory(_) => false,
            };
        }
        *written != Written::Reply && self.dead()
    }

    /// Calls `cancel` when the client leaves before its reply begins, until the returned guard is
    /// dropped. For a reply written in one piece; a streamed one learns it from its keep-alive
    /// (`SseSink::keep_alive`). `None`: the watch could not start (the request still runs).
    pub fn watch_client(&self, every: Duration, cancel: Arc<dyn Cancel>) -> Option<ClientWatch> {
        if matches!(self.io, Io::Memory(_)) {
            return None;
        }
        let conn = self.try_clone().ok()?;
        let (guard, ended) = mpsc::channel::<()>();
        let every = every.max(Duration::from_millis(1));
        let watch = move || {
            while ended.recv_timeout(every) == Err(mpsc::RecvTimeoutError::Timeout) {
                if conn.client_left() {
                    cancel.cancel();
                    return;
                }
            }
        };
        crate::threads::spawn_os(
            thread::Builder::new().name("gaudium-client-watch".into()),
            watch,
        )
        .ok()
        .map(|_| ClientWatch(guard))
    }

    /// Tells a plain-HTTP client that nothing more will be written (a TCP half close), so it can
    /// read the answer to the end and close its side. A TLS connection is left as it is.
    pub fn close_writes(&self) {
        if let Io::Plain(s) = &self.io {
            let _ = s.shutdown(std::net::Shutdown::Write);
        }
    }

    /// Ends the connection at once, without a goodbye that could wait on a client that stopped
    /// reading: every later write fails at once.
    pub fn abandon(&self) {
        match &self.io {
            Io::Plain(s) => {
                let _ = s.shutdown(std::net::Shutdown::Both);
            }
            Io::Tls(s) => lock(s).abandon(),
            Io::Memory(_) => {}
        }
    }
}

/// The watch over the client of a reply that is not streamed; dropping it ends the watch.
pub(super) struct ClientWatch(#[allow(dead_code)] mpsc::Sender<()>);

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const POLLERR: i16 = 0x8;
const POLLHUP: i16 = 0x10;
const POLLRDHUP: i16 = 0x2000;

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
}

/// The state of the socket now (`POLLRDHUP`, `POLLHUP`, `POLLERR`).
#[allow(unsafe_code)]
fn poll_now(tcp: &TcpStream) -> i16 {
    let mut p = PollFd {
        fd: std::os::fd::AsRawFd::as_raw_fd(tcp),
        events: POLLRDHUP,
        revents: 0,
    };
    // SAFETY: `p` is one valid entry for the length of the call, which does not block.
    let n = unsafe { poll(&mut p, 1, 0) };
    if n > 0 {
        p.revents
    } else {
        0
    }
}

fn lock(s: &Mutex<TlsStream>) -> std::sync::MutexGuard<'_, TlsStream> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match &mut self.io {
            Io::Plain(s) => s.read(buf),
            Io::Tls(s) => lock(s).read(buf),
            Io::Memory(_) => Ok(0),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        *self.written.lock().unwrap_or_else(|e| e.into_inner()) = Written::Reply;
        match &mut self.io {
            Io::Plain(s) => s.write(buf),
            Io::Tls(s) => lock(s).write(buf),
            Io::Memory(m) => {
                m.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(buf);
                Ok(buf.len())
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match &mut self.io {
            Io::Plain(s) => s.flush(),
            Io::Tls(s) => lock(s).flush(),
            Io::Memory(_) => Ok(()),
        }
    }
}

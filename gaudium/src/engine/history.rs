//! Opt-in, single-flight measurement of root-based confirmed-history drafts.
//! Both producers use the same recent window, complete four-token key, and
//! periodic continuation rule. The target's normal accept kernel verifies them.
use super::dspine;
use crate::verified::{ds_history_reply, ds_lookup_extends, LookupMode};
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

const WINDOW: usize = 2048;
const KEY: usize = 4;
const BATCH: usize = 128;
const ROWS: usize = 32;

pub(super) fn configured() -> Option<String> {
    std::env::var_os("GAUDIUM_DSPINE_HISTORY").map(|s| s.to_string_lossy().into_owned())
}

#[derive(Default, Clone)]
#[repr(C)]
struct Reply {
    epoch: u32,
    end: u32,
    source: u32, // exclusive end of the earlier match
    count: u32,
    ids: [i32; ROWS],
}

#[repr(C)]
struct PortApi {
    open: unsafe extern "C" fn(i32) -> *mut c_void,
    close: unsafe extern "C" fn(*mut c_void),
    exchange:
        unsafe extern "C" fn(*mut c_void, u32, u32, u32, *const i32, u32, u32, *mut Reply) -> i32,
}

struct Port {
    api: &'static PortApi,
    map: *mut c_void,
}

impl Port {
    fn open() -> Result<Self, String> {
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        // The benchmark loads the matching versioned ABI before starting the engine.
        let ptr = unsafe { dlsym(std::ptr::null_mut(), c"gaudium_history_port_v1".as_ptr()) };
        let api = unsafe { ptr.cast::<PortApi>().as_ref() }.ok_or("history port v1 missing")?;
        let entries = std::fs::read_dir("/proc/self/fd").map_err(|e| e.to_string())?;
        for fd in entries.flatten() {
            if std::fs::read_link(fd.path()).ok().as_deref() != Some("/dev/accel/accel0".as_ref()) {
                continue;
            }
            let number = fd
                .file_name()
                .to_string_lossy()
                .parse()
                .map_err(|_| "invalid device fd")?;
            // The owning engine and its descriptor outlive this per-request mapping.
            let map = unsafe { (api.open)(number) };
            if !map.is_null() {
                return Ok(Self { api, map });
            }
        }
        Err("history port could not map the running index firmware on NIC0".into())
    }

    fn exchange(
        &self,
        reset: bool,
        epoch: u32,
        start: usize,
        ids: &[i32],
        want: usize,
    ) -> Result<Reply, String> {
        let start = u32::try_from(start).map_err(|_| "history cursor exceeds the wire format")?;
        let mut reply = Reply::default();
        // The C port checks both capacities before copying fixed-size mailbox records.
        let rc = unsafe {
            (self.api.exchange)(
                self.map,
                reset.into(),
                epoch,
                start,
                ids.as_ptr(),
                ids.len() as u32,
                want as u32,
                &mut reply,
            )
        };
        if rc != 0 {
            return Err(format!("history mailbox transaction failed ({rc})"));
        }
        Ok(reply)
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.map) };
    }
}

pub(super) struct History {
    mode: String,
    port: Option<Port>,
    epoch: u32,
    tokens: Vec<i32>,
    offset: usize,
    sent: usize,
    previous: Reply,
    queries: usize,
    rejected: usize,
    offered: usize,
    hit_steps: usize,
    accepted: usize,
    seed_ms: f64,
    query_ms: f64,
}

impl History {
    pub fn start(mode: String, prompt: &[i32]) -> Result<Self, String> {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let start = Instant::now();
        let port = match mode.as_str() {
            "scan" => None,
            "arc" | "arc-check" | "arc-stale" => Some(Port::open()?),
            _ => return Err(format!("unknown experimental history producer {mode}")),
        };
        let epoch = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| "history request IDs exhausted")?;
        let offset = prompt.len().saturating_sub(WINDOW);
        let mut h = Self {
            mode,
            port,
            epoch,
            tokens: prompt[offset..].to_vec(),
            offset,
            sent: 0,
            previous: Reply::default(),
            queries: 0,
            rejected: 0,
            offered: 0,
            hit_steps: 0,
            accepted: 0,
            seed_ms: 0.,
            query_ms: 0.,
        };
        if let Some(port) = &h.port {
            port.exchange(true, epoch, offset, &[], 0)?;
            for chunk in h.tokens.chunks(BATCH) {
                port.exchange(false, epoch, offset + h.sent, chunk, 0)?;
                h.sent += chunk.len();
            }
        }
        h.seed_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok(h)
    }

    pub fn confirmed(&mut self, ids: &[i32]) {
        self.tokens.extend_from_slice(ids);
    }

    /// Return root plus the producer's actual drafts, ready for the next verify input.
    pub fn propose(&mut self, capacity: usize) -> Result<Vec<i32>, String> {
        let start = Instant::now();
        let want = capacity.min(ROWS);
        let end = u32::try_from(self.offset + self.tokens.len())
            .map_err(|_| "history cursor too large")?;
        let recent = &self.tokens[self.tokens.len().saturating_sub(WINDOW)..];
        let root = *recent.last().ok_or("history missing root")?;
        let mut reply = if let Some(port) = &self.port {
            let r = port.exchange(
                false,
                self.epoch,
                self.offset + self.sent,
                &self.tokens[self.sent..],
                want,
            )?;
            self.sent = self.tokens.len();
            r
        } else {
            scan_reply(recent, root, want, self.epoch, end)
        };
        if self.mode == "arc-check" {
            let check = scan_reply(recent, root, want, self.epoch, end);
            let n = reply.count as usize;
            if check.count != reply.count
                || (n > 0
                    && (check.source != reply.source || check.ids.get(..n) != reply.ids.get(..n)))
            {
                return Err(format!(
                    "history mismatch at {end}: ARC source/count {}/{}, scan {}/{}",
                    reply.source, reply.count, check.source, check.count
                ));
            }
        }
        if self.mode == "arc-stale" {
            std::mem::swap(&mut reply, &mut self.previous);
        }
        self.queries += 1;
        let n = reply.count as usize;
        // Decode the producer's position against the current masked history. Compare only
        // its cited key and suggested rows, without searching for a match on the ARC path.
        let evidence = reply
            .source
            .checked_sub(end - recent.len() as u32)
            .and_then(|p| recent.split_at_checked(p as usize));
        let payload = evidence.is_some_and(|(prefix, period)| {
            let key = &recent[recent.len().saturating_sub(KEY)..];
            key.len() == KEY
                && key.iter().all(|&v| ds_lookup_extends(v < 0, true))
                && prefix.ends_with(key)
                && !period.is_empty()
                && reply.ids.get(..n).is_some_and(|ids| {
                    n <= want
                        && ids
                            .iter()
                            .zip(period.iter().cycle())
                            .all(|(&v, &t)| ds_lookup_extends(t < 0, v == t))
                })
        });
        let allowed = ds_history_reply(
            self.epoch.into(),
            reply.epoch.into(),
            end.into(),
            reply.end.into(),
            payload,
        );
        let mut rows = Vec::new();
        if allowed && n > 0 {
            rows.push(root);
            rows.extend_from_slice(&reply.ids[..n]);
            self.hit_steps += 1;
            self.offered += n;
        } else if reply.epoch != self.epoch || reply.end != end || n > 0 {
            self.rejected += 1;
        }
        self.query_ms += start.elapsed().as_secs_f64() * 1000.;
        Ok(rows)
    }

    pub fn accepted(&mut self, used: usize, accepted: usize) {
        self.accepted += used.min(accepted);
    }

    pub fn report(&self) {
        eprintln!("[gaudium] history producer={} queries={} hits={} proposed={} accepted={} rejected={} seed_ms={:.3} query_ms={:.3}",
                  self.mode, self.queries, self.hit_steps, self.offered, self.accepted, self.rejected,
                  self.seed_ms, self.query_ms);
    }
}

fn scan_reply(recent: &[i32], root: i32, want: usize, epoch: u32, end: u32) -> Reply {
    let twin = dspine::lookup_twin(
        recent,
        &[root],
        1,
        1,
        want + 1,
        LookupMode::LookTail,
        KEY as u64,
        KEY as u64,
        KEY as u64,
        0,
    );
    let mut r = Reply {
        epoch,
        end,
        ..Reply::default()
    };
    if twin.used {
        r.source = end - recent.len() as u32 + twin.p as u32 + 1;
        r.count = twin.valid as u32 - 1;
        r.ids[..r.count as usize].copy_from_slice(&twin.ids[1..twin.valid as usize]);
    }
    r
}

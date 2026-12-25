//! Request batches: `/v1/messages/batches` (the Messages-API shape) and `/v1/batches` (the
//! OpenAI shape, its input and output in the Files API) over one queue (`--batch-dir`).
//!
//! A batch is kept on disk under its own directory in the batch directory: `meta.json` (the
//! batch, rewritten whole), `requests.jsonl` (one request per line, as submitted) and
//! `results.jsonl` (one line per request that ended, appended and synced). The queue reads them
//! back at start: a request that ran when the server stopped runs again, and a line cut short by
//! the stop is dropped. The store is bounded by `--batch-quota-gb`, a batch by
//! `--batch-max-requests` and `--batch-max-mb`; a batch past one is refused with the numbers.
//! An ended batch is kept `--batch-keep-days`, then removed.
//!
//! The lifecycle (`core::batch`) is the queue's only state machine: requests start, end, are
//! given back, canceled or expired there, and the counts the API reports are its counts.
//!
//! One runner thread takes requests one at a time, at background priority: it starts one only
//! when the request's model is resident and ready, no interactive request runs or waits, and the
//! idle rules would not give the card back now. It never loads a model or opens the card: a batch
//! whose model is not resident waits. A batch request does not count as activity for the idle
//! rules, and one that runs when an interactive request comes, or when the idle rules would give
//! the card back, is cut short and runs again later. A request runs through the same handler as
//! a client's (an in-memory connection), so every field, limit and refusal is the same.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::core::batch::{Counts, ItemState, Lifecycle, Outcome, Phase};
use crate::json::{parse_json, JsonValue};

use super::conn::Conn;
use super::file_store::{FileStore, Owner};
use super::files::{owner_of, rfc3339};
use super::readout::jq;
use super::{anthropic, write_error, write_json, write_response, AppState, CancelEntry, HttpRequest};

pub const DEFAULT_QUOTA_BYTES: u64 = 8 << 30;
pub const DEFAULT_MAX_REQUESTS: u64 = 10_000;
pub const DEFAULT_MAX_INPUT_BYTES: u64 = 256 << 20;
pub const DEFAULT_KEEP_DAYS: u64 = 29;
/// How long a batch may take before its remaining requests expire.
pub const EXPIRY_SECS: u64 = 24 * 3600;
/// The longest `custom_id`.
const MAX_CUSTOM_ID: usize = 64;
/// How often the runner looks for work when nothing wakes it.
const IDLE_POLL: Duration = Duration::from_secs(1);
/// How often the runner looks at a running request (a cancel, an interactive request).
const RUN_POLL: Duration = Duration::from_millis(50);

/// The endpoints a batch's requests may name.
const ENDPOINTS: &[&str] = &["/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses"];
const MESSAGES: &str = "/v1/messages";

#[derive(Debug, Clone)]
pub struct BatchOptions {
    /// The batch directory; `None`: batches are off.
    pub dir: Option<PathBuf>,
    pub quota_bytes: u64,
    pub max_requests: u64,
    pub max_input_bytes: u64,
    pub keep_secs: u64,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            dir: None,
            quota_bytes: DEFAULT_QUOTA_BYTES,
            max_requests: DEFAULT_MAX_REQUESTS,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            keep_secs: DEFAULT_KEEP_DAYS * 86_400,
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Messages,
    OpenAi,
}

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::Messages => "messages",
            Shape::OpenAi => "openai",
        }
    }
}

struct Batch {
    id: String,
    shape: Shape,
    owner: String,
    created_at: u64,
    expires_at: u64,
    /// The OpenAI shape's endpoint (every request's url); `/v1/messages` for the other.
    endpoint: String,
    input_file_id: Option<String>,
    metadata: Option<JsonValue>,
    in_progress_at: Option<u64>,
    cancel_at: Option<u64>,
    ended_at: Option<u64>,
    output_file_id: Option<String>,
    error_file_id: Option<String>,
    /// The OpenAI shape's output files are written (or none are due).
    finalized: bool,
    life: Lifecycle,
    /// Each request's `(offset, length)` in `requests.jsonl`.
    lines: Vec<(u64, u32)>,
    custom_ids: Vec<String>,
    bytes: u64,
}

impl Batch {
    fn dir(&self, root: &Path) -> PathBuf {
        root.join(&self.id)
    }

    fn meta_json(&self) -> String {
        let opt_s = |v: &Option<String>| v.as_deref().map_or("null".to_string(), jq);
        let opt_n = |v: Option<u64>| v.map_or("null".to_string(), |n| n.to_string());
        format!(
            "{{\"id\":{},\"shape\":\"{}\",\"owner\":{},\"created_at\":{},\"expires_at\":{},\"endpoint\":{},\
             \"input_file_id\":{},\"metadata\":{},\"in_progress_at\":{},\"cancel_at\":{},\"ended_at\":{},\
             \"output_file_id\":{},\"error_file_id\":{},\"finalized\":{},\"expired\":{},\"requests\":{}}}",
            jq(&self.id),
            self.shape.name(),
            jq(&self.owner),
            self.created_at,
            self.expires_at,
            jq(&self.endpoint),
            opt_s(&self.input_file_id),
            self.metadata.as_ref().map_or("null".to_string(), JsonValue::dump),
            opt_n(self.in_progress_at),
            opt_n(self.cancel_at),
            opt_n(self.ended_at),
            opt_s(&self.output_file_id),
            opt_s(&self.error_file_id),
            self.finalized,
            self.life.expired(),
            self.lines.len(),
        )
    }

    /// The batch's phase, as each shape names it.
    fn status(&self) -> &'static str {
        let phase = self.life.phase();
        match self.shape {
            Shape::Messages => match phase {
                Phase::InProgress => "in_progress",
                Phase::Canceling => "canceling",
                Phase::Ended => "ended",
            },
            Shape::OpenAi => match phase {
                Phase::InProgress => "in_progress",
                Phase::Canceling => "cancelling",
                Phase::Ended if !self.finalized => "finalizing",
                Phase::Ended if self.life.cancel_requested() => "cancelled",
                Phase::Ended if self.life.expired() => "expired",
                Phase::Ended => "completed",
            },
        }
    }

    fn json(&self, results_base: &str) -> String {
        let c = self.life.counts();
        let opt_t = |v: Option<u64>| v.map_or("null".to_string(), |t| jq(&rfc3339(t)));
        match self.shape {
            Shape::Messages => {
                let results = if self.life.phase() == Phase::Ended {
                    jq(&format!("{results_base}/v1/messages/batches/{}/results", self.id))
                } else {
                    "null".to_string()
                };
                format!(
                    "{{\"id\":{},\"type\":\"message_batch\",\"processing_status\":\"{}\",\
                     \"request_counts\":{{\"processing\":{},\"succeeded\":{},\"errored\":{},\"canceled\":{},\"expired\":{}}},\
                     \"ended_at\":{},\"created_at\":{},\"expires_at\":{},\"archived_at\":null,\
                     \"cancel_initiated_at\":{},\"results_url\":{}}}",
                    jq(&self.id),
                    self.status(),
                    c.pending + c.running,
                    c.succeeded,
                    c.errored,
                    c.canceled,
                    c.expired,
                    opt_t(self.ended_at),
                    jq(&rfc3339(self.created_at)),
                    jq(&rfc3339(self.expires_at)),
                    opt_t(self.cancel_at),
                    results,
                )
            }
            Shape::OpenAi => {
                let opt_s = |v: &Option<String>| v.as_deref().map_or("null".to_string(), jq);
                let opt_n = |v: Option<u64>| v.map_or("null".to_string(), |n| n.to_string());
                let ended = self.life.phase() == Phase::Ended && self.finalized;
                let when = |cond: bool| if ended && cond { opt_n(self.ended_at) } else { "null".to_string() };
                let canceled = self.life.cancel_requested();
                let expired = self.life.expired() && !canceled;
                format!(
                    "{{\"id\":{},\"object\":\"batch\",\"endpoint\":{},\"errors\":null,\"input_file_id\":{},\
                     \"completion_window\":\"24h\",\"status\":\"{}\",\"output_file_id\":{},\"error_file_id\":{},\
                     \"created_at\":{},\"in_progress_at\":{},\"expires_at\":{},\"finalizing_at\":{},\
                     \"completed_at\":{},\"failed_at\":null,\"expired_at\":{},\"cancelling_at\":{},\
                     \"cancelled_at\":{},\"request_counts\":{{\"total\":{},\"completed\":{},\"failed\":{}}},\
                     \"metadata\":{}}}",
                    jq(&self.id),
                    jq(&self.endpoint),
                    opt_s(&self.input_file_id),
                    self.status(),
                    opt_s(&self.output_file_id),
                    opt_s(&self.error_file_id),
                    self.created_at,
                    opt_n(self.in_progress_at),
                    self.expires_at,
                    opt_n(self.ended_at),
                    when(!canceled && !expired),
                    when(expired),
                    opt_n(self.cancel_at),
                    when(canceled),
                    c.total(),
                    c.succeeded,
                    c.errored + c.canceled + c.expired,
                    self.metadata.as_ref().map_or("null".to_string(), JsonValue::dump),
                )
            }
        }
    }
}

/// One line of `results.jsonl`: request `i` ended `state`, with the reply's status and body.
fn result_line(i: usize, state: ItemState, status: u16, body: &str) -> String {
    format!("{{\"i\":{i},\"state\":\"{}\",\"status\":{status},\"body\":{body}}}\n", state.name())
}

/// A request the runner took.
pub(super) struct Job {
    batch: String,
    index: usize,
    shape: Shape,
    url: String,
    body: Vec<u8>,
}

/// How a request the runner took came back.
enum JobEnd {
    /// The handler answered.
    Answered { status: u16, body: Vec<u8> },
    /// The batch was canceled while it ran: the reply was cut short.
    Canceled,
    /// Not run to its end (an interactive request came, its model was not resident, the card is
    /// to be given back): it runs again later.
    GiveBack,
}

struct Inner {
    /// Oldest first.
    batches: Vec<Batch>,
    used: u64,
    /// Bytes promised to batches being written.
    next: u64,
}

pub struct BatchStore {
    dir: PathBuf,
    opts: BatchOptions,
    inner: Mutex<Inner>,
    wake: Condvar,
    /// Interactive (non-batch) generations started since the server began.
    interactive: AtomicU64,
    /// Batch requests counted in the engine slot's `waiting` (changed under the slot lock with
    /// it): the runner's own request waiting for its turn is not interactive work.
    own_waiting: AtomicU64,
}

fn io_err(what: &str, e: std::io::Error) -> String {
    format!("batch store: {what}: {e}")
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp).map_err(|e| io_err("writing metadata", e))?;
    f.write_all(bytes).and_then(|()| f.sync_data()).map_err(|e| io_err("writing metadata", e))?;
    fs::rename(&tmp, path).map_err(|e| io_err("writing metadata", e))
}

fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .map(|r| r.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum())
        .unwrap_or(0)
}

/// A new batch id: the shape's prefix and 24 hex digits.
fn new_id(shape: Shape) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let seed = format!("{nanos}:{}:{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed));
    let h = crate::synapse::recipe_cache::sha256_hex(seed.as_bytes());
    match shape {
        Shape::Messages => format!("msgbatch_{}", &h[..24]),
        Shape::OpenAi => format!("batch_{}", &h[..24]),
    }
}

/// An id of this store's form (it names a directory: nothing else may pass).
fn valid_id(id: &str) -> bool {
    let hex = |s: &str| s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit());
    id.strip_prefix("msgbatch_").or_else(|| id.strip_prefix("batch_")).is_some_and(hex)
}

impl BatchStore {
    /// Opens the store under `opts.dir`, reading back every batch in it.
    pub fn open(opts: BatchOptions) -> Result<BatchStore, String> {
        let dir = opts.dir.clone().ok_or("batch store: no directory")?;
        fs::create_dir_all(&dir).map_err(|e| io_err(&format!("creating {}", dir.display()), e))?;
        let mut batches = Vec::new();
        let mut used = 0;
        let entries = fs::read_dir(&dir).map_err(|e| io_err(&format!("reading {}", dir.display()), e))?;
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if !valid_id(&name) {
                continue;
            }
            match Self::load(&dir.join(&name)) {
                Ok(b) => {
                    used += b.bytes;
                    batches.push(b);
                }
                Err(why) => eprintln!("[server] batch store: {name} is not read back: {why}"),
            }
        }
        batches.sort_by(|a: &Batch, b: &Batch| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
        let store = BatchStore {
            dir,
            opts,
            inner: Mutex::new(Inner { batches, used, next: 0 }),
            wake: Condvar::new(),
            interactive: AtomicU64::new(0),
            own_waiting: AtomicU64::new(0),
        };
        // a request that ran in a batch canceled or expired before the stop ends that way now
        {
            let mut g = store.lock();
            let inner = &mut *g;
            for b in inner.batches.iter_mut() {
                if b.life.phase() == Phase::Ended {
                    continue;
                }
                let ended = if b.life.cancel_requested() {
                    b.life.cancel().into_iter().map(|i| (i, ItemState::Canceled)).collect()
                } else if b.life.expired() {
                    b.life.expire().into_iter().map(|i| (i, ItemState::Expired)).collect()
                } else {
                    Vec::new()
                };
                for (i, st) in ended {
                    store.record(b, &mut inner.used, i, st, 0, "null");
                }
                store.ended(b);
            }
        }
        Ok(store)
    }

    fn load(dir: &Path) -> Result<Batch, String> {
        let meta = fs::read_to_string(dir.join("meta.json")).map_err(|e| io_err("meta.json", e))?;
        let m = parse_json(&meta).map_err(|e| format!("meta.json: {e:?}"))?;
        let s = |k: &str| m.get(k).and_then(JsonValue::as_str).map(str::to_string);
        let n = |k: &str| m.get(k).and_then(JsonValue::as_u64);
        let shape = match s("shape").as_deref() {
            Some("messages") => Shape::Messages,
            Some("openai") => Shape::OpenAi,
            _ => return Err("meta.json: no shape".into()),
        };
        let mut lines = Vec::new();
        let mut custom_ids = Vec::new();
        let mut reader = BufReader::new(File::open(dir.join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?);
        let mut off = 0u64;
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let k = reader.read_until(b'\n', &mut buf).map_err(|e| io_err("requests.jsonl", e))?;
            if k == 0 {
                break;
            }
            let text = std::str::from_utf8(&buf).map_err(|_| "requests.jsonl: not UTF-8".to_string())?;
            let v = parse_json(text.trim_end()).map_err(|e| format!("requests.jsonl: {e:?}"))?;
            custom_ids.push(v.get("custom_id").and_then(JsonValue::as_str).unwrap_or("").to_string());
            lines.push((off, k as u32));
            off += k as u64;
        }
        if Some(lines.len() as u64) != n("requests") {
            return Err("requests.jsonl does not hold every request".into());
        }
        // the results: a line cut short by a stop is dropped (its request runs again)
        let results = dir.join("results.jsonl");
        let mut ended = Vec::new();
        if let Ok(f) = File::open(&results) {
            let mut r = BufReader::new(f);
            let mut good = 0u64;
            loop {
                buf.clear();
                let k = r.read_until(b'\n', &mut buf).map_err(|e| io_err("results.jsonl", e))?;
                if k == 0 || buf.last() != Some(&b'\n') {
                    break;
                }
                let Some(v) = std::str::from_utf8(&buf).ok().and_then(|t| parse_json(t.trim_end()).ok()) else {
                    break;
                };
                let i = v.get("i").and_then(JsonValue::as_u64);
                let st = v.get("state").and_then(JsonValue::as_str).and_then(ItemState::parse);
                let (Some(i), Some(st)) = (i, st) else { break };
                ended.push((i as usize, st));
                good += k as u64;
            }
            let len = fs::metadata(&results).map_or(0, |m| m.len());
            if good < len {
                OpenOptions::new()
                    .write(true)
                    .open(&results)
                    .and_then(|f| f.set_len(good))
                    .map_err(|e| io_err("truncating results.jsonl", e))?;
            }
        }
        let cancel_at = n("cancel_at");
        let expired = m.get("expired") == Some(&JsonValue::Bool(true));
        let life = Lifecycle::restore(lines.len(), &ended, cancel_at.is_some(), expired)
            .map_err(|e| format!("results.jsonl: {e:?}"))?;
        Ok(Batch {
            id: s("id").ok_or("meta.json: no id")?,
            shape,
            owner: s("owner").unwrap_or_default(),
            created_at: n("created_at").unwrap_or(0),
            expires_at: n("expires_at").unwrap_or(0),
            endpoint: s("endpoint").unwrap_or_else(|| MESSAGES.to_string()),
            input_file_id: s("input_file_id"),
            metadata: m.get("metadata").filter(|v| !matches!(v, JsonValue::Null)).cloned(),
            in_progress_at: n("in_progress_at"),
            cancel_at,
            ended_at: n("ended_at"),
            output_file_id: s("output_file_id"),
            error_file_id: s("error_file_id"),
            finalized: m.get("finalized") == Some(&JsonValue::Bool(true)),
            life,
            lines,
            custom_ids,
            bytes: dir_bytes(dir),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `(used, quota)` bytes.
    pub fn usage(&self) -> (u64, u64) {
        (self.lock().used, self.opts.quota_bytes)
    }

    pub fn count(&self) -> usize {
        self.lock().batches.len()
    }

    fn persist(&self, b: &Batch) -> Result<(), String> {
        write_atomic(&b.dir(&self.dir).join("meta.json"), b.meta_json().as_bytes())
    }

    /// Stores a new batch of `items` (`custom_id`, the request's url, its body) and returns it.
    // TODO(rusty-bends-overhaul): a batch is stored only when its bytes fit the quota with every other batch's.
    fn create(
        &self,
        shape: Shape,
        owner: &Owner,
        endpoint: &str,
        input_file_id: Option<String>,
        metadata: Option<JsonValue>,
        items: Vec<(String, String, JsonValue)>,
    ) -> Result<String, (u16, String)> {
        if items.is_empty() {
            return Err((400, "a batch needs at least one request".into()));
        }
        if items.len() as u64 > self.opts.max_requests {
            return Err((
                413,
                format!("the batch has {} requests; this server takes at most {} (--batch-max-requests)", items.len(), self.opts.max_requests),
            ));
        }
        let mut text = String::new();
        let mut lines = Vec::with_capacity(items.len());
        let mut custom_ids = Vec::with_capacity(items.len());
        for (cid, url, body) in &items {
            let line = format!("{{\"custom_id\":{},\"url\":{},\"body\":{}}}\n", jq(cid), jq(url), body.dump());
            lines.push((text.len() as u64, line.len() as u32));
            custom_ids.push(cid.clone());
            text.push_str(&line);
            if text.len() as u64 > self.opts.max_input_bytes {
                return Err((
                    413,
                    format!("the batch's requests take more than {} bytes (--batch-max-mb)", self.opts.max_input_bytes),
                ));
            }
        }
        let need = text.len() as u64 + 1024;
        {
            let mut g = self.lock();
            let (used, quota) = (g.used + g.next, self.opts.quota_bytes);
            if used.saturating_add(need) > quota {
                return Err((
                    413,
                    format!("the batch store holds {used} of {quota} bytes; this batch needs {need} more (--batch-quota-gb)"),
                ));
            }
            g.next += need;
        }
        let now = now_secs();
        let mut b = Batch {
            id: new_id(shape),
            shape,
            owner: owner.recorded().to_string(),
            created_at: now,
            expires_at: now + EXPIRY_SECS,
            endpoint: endpoint.to_string(),
            input_file_id,
            metadata,
            in_progress_at: Some(now),
            cancel_at: None,
            ended_at: None,
            output_file_id: None,
            error_file_id: None,
            finalized: shape == Shape::Messages,
            life: Lifecycle::new(items.len()),
            lines,
            custom_ids,
            bytes: 0,
        };
        let dir = b.dir(&self.dir);
        let written = fs::create_dir(&dir)
            .map_err(|e| io_err("creating the batch", e))
            .and_then(|()| {
                let mut f = File::create(dir.join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?;
                f.write_all(text.as_bytes()).and_then(|()| f.sync_data()).map_err(|e| io_err("requests.jsonl", e))?;
                File::create(dir.join("results.jsonl")).map_err(|e| io_err("results.jsonl", e))?;
                self.persist(&b)
            });
        let mut g = self.lock();
        g.next -= need;
        if let Err(e) = written {
            let _ = fs::remove_dir_all(&dir);
            return Err((500, e));
        }
        b.bytes = dir_bytes(&dir);
        g.used += b.bytes;
        let json = b.json("");
        g.batches.push(b);
        drop(g);
        self.wake.notify_all();
        Ok(json)
    }

    /// Appends request `i`'s end to the batch's results.
    fn record(&self, b: &mut Batch, used: &mut u64, i: usize, state: ItemState, status: u16, body: &str) {
        let mut line = result_line(i, state, status, body);
        // TODO(rusty-bends-overhaul): a result past the quota is recorded as a short error, never dropped.
        if used.saturating_add(line.len() as u64) > self.opts.quota_bytes {
            let msg = format!(
                "the reply ({} bytes) does not fit the batch store ({} of {} bytes used; --batch-quota-gb)",
                line.len(),
                used,
                self.opts.quota_bytes
            );
            line = result_line(i, ItemState::Errored, 507, &jq(&msg));
        }
        let path = b.dir(&self.dir).join("results.jsonl");
        let ok = OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(line.as_bytes()).and_then(|()| f.sync_data()));
        if let Err(e) = ok {
            eprintln!("[server] batch {}: recording request {i}: {e}", b.id);
        }
        b.bytes += line.len() as u64;
        *used += line.len() as u64;
    }

    fn ended(&self, b: &mut Batch) {
        if b.life.phase() == Phase::Ended && b.ended_at.is_none() {
            b.ended_at = Some(now_secs());
        }
        if let Err(e) = self.persist(b) {
            eprintln!("[server] batch {}: {e}", b.id);
        }
    }

    fn find<'a>(g: &'a mut Inner, owner: &Owner, id: &str, shape: Shape) -> Option<&'a mut Batch> {
        g.batches
            .iter_mut()
            .find(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())
    }

    /// Cancels a batch (idempotent): its pending requests end canceled now, a running one when
    /// the runner sees it.
    fn cancel(&self, owner: &Owner, id: &str, shape: Shape) -> Option<String> {
        let mut g = self.lock();
        let inner = &mut *g;
        let b = inner.batches.iter_mut().find(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())?;
        let ended = b.life.cancel();
        if b.life.cancel_requested() && b.cancel_at.is_none() {
            b.cancel_at = Some(now_secs());
        }
        for i in ended {
            self.record(b, &mut inner.used, i, ItemState::Canceled, 0, "null");
        }
        self.ended(b);
        let json = b.json("");
        drop(g);
        self.wake.notify_all();
        Some(json)
    }

    fn cancel_requested(&self, id: &str) -> bool {
        self.lock().batches.iter().any(|b| b.id == id && b.life.cancel_requested())
    }

    /// Removes an ended batch. `Err(true)`: it has not ended.
    fn delete(&self, owner: &Owner, id: &str, shape: Shape) -> Result<(), bool> {
        let mut g = self.lock();
        let pos = g
            .batches
            .iter()
            .position(|b| b.id == id && b.shape == shape && b.owner == owner.recorded())
            .ok_or(false)?;
        if g.batches[pos].life.phase() != Phase::Ended {
            return Err(true);
        }
        let b = g.batches.remove(pos);
        g.used = g.used.saturating_sub(b.bytes);
        let _ = fs::remove_dir_all(b.dir(&self.dir));
        Ok(())
    }

    fn read_request(&self, b: &Batch, i: usize) -> Result<(String, JsonValue), String> {
        let (off, len) = b.lines[i];
        let mut f = File::open(b.dir(&self.dir).join("requests.jsonl")).map_err(|e| io_err("requests.jsonl", e))?;
        f.seek(SeekFrom::Start(off)).map_err(|e| io_err("requests.jsonl", e))?;
        let mut buf = vec![0u8; len as usize];
        f.read_exact(&mut buf).map_err(|e| io_err("requests.jsonl", e))?;
        let v = std::str::from_utf8(&buf)
            .ok()
            .and_then(|t| parse_json(t.trim_end()).ok())
            .ok_or("requests.jsonl: a line does not parse")?;
        let url = v.get("url").and_then(JsonValue::as_str).unwrap_or(MESSAGES).to_string();
        Ok((url, v.get("body").cloned().unwrap_or(JsonValue::Null)))
    }

    /// The next request to run: the oldest open batch's first pending request whose model
    /// `may_run` lets run now. The request is started.
    fn next_job(&self, may_run: &dyn Fn(Option<&str>) -> bool) -> Option<Job> {
        let candidates: Vec<(String, usize, Shape)> = {
            let mut g = self.lock();
            g.batches
                .iter_mut()
                .filter_map(|b| b.life.next_pending().map(|i| (b.id.clone(), i, b.shape)))
                .collect()
        };
        for (id, i, shape) in candidates {
            let read = {
                let g = self.lock();
                let Some(b) = g.batches.iter().find(|b| b.id == id) else { continue };
                self.read_request(b, i)
            };
            let (url, body) = match read {
                Ok(r) => r,
                Err(e) => {
                    // a request that can not be read back ends errored
                    let mut g = self.lock();
                    let inner = &mut *g;
                    if let Some(b) = inner.batches.iter_mut().find(|b| b.id == id) {
                        if b.life.start(i).is_ok() && b.life.finish(i, Outcome::Errored).is_ok() {
                            self.record(b, &mut inner.used, i, ItemState::Errored, 500, &jq(&e));
                            self.ended(b);
                        }
                    }
                    continue;
                }
            };
            let model = body.get("model").and_then(JsonValue::as_str).map(str::to_string);
            if !may_run(model.as_deref()) {
                continue;
            }
            let mut g = self.lock();
            let Some(b) = g.batches.iter_mut().find(|b| b.id == id) else { continue };
            if b.life.start(i).is_err() {
                continue;
            }
            // a batch request is never streamed
            let mut body = body;
            if let JsonValue::Object(o) = &mut body {
                o.retain(|(k, _)| k != "stream");
            }
            return Some(Job { batch: id, index: i, shape, url, body: body.dump().into_bytes() });
        }
        None
    }

    fn finish_job(&self, job: &Job, end: JobEnd) {
        let mut g = self.lock();
        let inner = &mut *g;
        let Some(b) = inner.batches.iter_mut().find(|b| b.id == job.batch) else { return };
        match end {
            JobEnd::GiveBack => {
                if let Ok(s) = b.life.give_back(job.index) {
                    if s.terminal() {
                        self.record(b, &mut inner.used, job.index, s, 0, "null");
                    }
                }
            }
            JobEnd::Canceled => {
                if b.life.finish(job.index, Outcome::Canceled).is_ok() {
                    self.record(b, &mut inner.used, job.index, ItemState::Canceled, 0, "null");
                }
            }
            JobEnd::Answered { status, body } => {
                let how = if (200..300).contains(&status) { Outcome::Succeeded } else { Outcome::Errored };
                if let Ok(s) = b.life.finish(job.index, how) {
                    let text = String::from_utf8_lossy(&body);
                    let body = match parse_json(text.trim()) {
                        Ok(v) => v.dump(),
                        Err(_) => jq(text.trim()),
                    };
                    self.record(b, &mut inner.used, job.index, s, status, &body);
                }
            }
        }
        self.ended(b);
        drop(g);
        self.wake.notify_all();
    }

    /// Expires overdue batches, removes ended ones past their keep, and writes the output files
    /// of ended OpenAI-shape batches.
    fn sweep(&self, now: u64, files: Option<&FileStore>) {
        let mut g = self.lock();
        let inner = &mut *g;
        for b in inner.batches.iter_mut() {
            if b.life.phase() != Phase::Ended && now >= b.expires_at {
                for i in b.life.expire() {
                    self.record(b, &mut inner.used, i, ItemState::Expired, 0, "null");
                }
                self.ended(b);
            }
        }
        let keep = self.opts.keep_secs;
        let (gone, kept): (Vec<Batch>, Vec<Batch>) = std::mem::take(&mut inner.batches)
            .into_iter()
            .partition(|b| b.ended_at.is_some_and(|t| now >= t.saturating_add(keep)) && b.finalized);
        inner.batches = kept;
        for b in gone {
            inner.used = inner.used.saturating_sub(b.bytes);
            let _ = fs::remove_dir_all(b.dir(&self.dir));
        }
        let due: Vec<String> = inner
            .batches
            .iter()
            .filter(|b| b.life.phase() == Phase::Ended && !b.finalized)
            .map(|b| b.id.clone())
            .collect();
        drop(g);
        for id in due {
            self.finalize(&id, files);
        }
    }

    /// Writes an ended OpenAI-shape batch's output and error files into the Files API.
    fn finalize(&self, id: &str, files: Option<&FileStore>) {
        let (owner, path, custom_ids) = {
            let g = self.lock();
            let Some(b) = g.batches.iter().find(|b| b.id == id) else { return };
            (Owner::from_recorded(&b.owner), b.dir(&self.dir).join("results.jsonl"), b.custom_ids.clone())
        };
        let (mut out, mut err) = (String::new(), String::new());
        for_each_result(&path, |i, state, status, body| {
            let cid = custom_ids.get(i).map_or("", String::as_str);
            let rid = format!("batch_req_{}", &crate::synapse::recipe_cache::sha256_hex(format!("{id}:{i}").as_bytes())[..24]);
            let response = |b: &JsonValue| {
                format!("{{\"status_code\":{status},\"request_id\":{},\"body\":{}}}", jq(&rid), b.dump())
            };
            match state {
                ItemState::Succeeded => out.push_str(&format!(
                    "{{\"id\":{},\"custom_id\":{},\"response\":{},\"error\":null}}\n",
                    jq(&rid),
                    jq(cid),
                    response(body)
                )),
                _ => {
                    let (code, msg, resp) = match state {
                        ItemState::Canceled => ("batch_cancelled", "the batch was cancelled before this request ended".to_string(), "null".to_string()),
                        ItemState::Expired => ("batch_expired", "the batch expired before this request ran".to_string(), "null".to_string()),
                        _ => {
                            let m = body
                                .get("error")
                                .and_then(|e| e.get("message"))
                                .and_then(JsonValue::as_str)
                                .map_or_else(|| format!("the request failed with status {status}"), str::to_string);
                            ("request_failed", m, response(body))
                        }
                    };
                    err.push_str(&format!(
                        "{{\"id\":{},\"custom_id\":{},\"response\":{resp},\"error\":{{\"code\":\"{code}\",\"message\":{}}}}}\n",
                        jq(&rid),
                        jq(cid),
                        jq(&msg)
                    ));
                }
            }
        });
        let store = |name: &str, text: &str| -> Option<String> {
            if text.is_empty() {
                return None;
            }
            let fs = files?;
            match fs.create(&owner, name, Some("application/jsonl"), "batch_output", true, text.as_bytes()) {
                Ok(m) => Some(m.id),
                Err(e) => {
                    eprintln!("[server] batch {id}: writing {name}: {}", e.message());
                    None
                }
            }
        };
        let output = store(&format!("{id}_output.jsonl"), &out);
        let error = store(&format!("{id}_error.jsonl"), &err);
        let mut g = self.lock();
        if let Some(b) = g.batches.iter_mut().find(|b| b.id == id) {
            b.output_file_id = output;
            b.error_file_id = error;
            b.finalized = true;
            if let Err(e) = self.persist(b) {
                eprintln!("[server] batch {id}: {e}");
            }
        }
    }

    /// Waits for news (a new batch, a cancel, an ended request) or `d`.
    fn wait(&self, d: Duration) {
        let g = self.lock();
        let _ = self.wake.wait_timeout(g, d);
    }
}

/// Calls `f(index, state, status, body)` for every recorded result of `path`, in order.
fn for_each_result(path: &Path, mut f: impl FnMut(usize, ItemState, u16, &JsonValue)) {
    let Ok(file) = File::open(path) else { return };
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Ok(v) = parse_json(&line) else { continue };
        let i = v.get("i").and_then(JsonValue::as_u64);
        let st = v.get("state").and_then(JsonValue::as_str).and_then(ItemState::parse);
        let (Some(i), Some(st)) = (i, st) else { continue };
        let status = v.get("status").and_then(JsonValue::as_u64).unwrap_or(0) as u16;
        f(i as usize, st, status, v.get("body").unwrap_or(&JsonValue::Null));
    }
}

/// A Messages-shape result line.
fn messages_result(cid: &str, state: ItemState, status: u16, body: &JsonValue) -> String {
    let result = match state {
        ItemState::Succeeded => format!("{{\"type\":\"succeeded\",\"message\":{}}}", body.dump()),
        ItemState::Errored => {
            let err = if body.get("type").and_then(JsonValue::as_str) == Some("error") {
                body.dump()
            } else {
                let msg = body.as_str().map_or_else(|| format!("the request failed with status {status}"), str::to_string);
                anthropic::error_json(if status == 0 { 500 } else { status }, &msg)
            };
            format!("{{\"type\":\"errored\",\"error\":{err}}}")
        }
        ItemState::Canceled => "{\"type\":\"canceled\"}".to_string(),
        _ => "{\"type\":\"expired\"}".to_string(),
    };
    format!("{{\"custom_id\":{},\"result\":{result}}}\n", jq(cid))
}

// ---------------------------------------------------------------------------------------------
// The runner

thread_local! {
    /// The batch request this thread runs, if any.
    static HOOK: RefCell<Option<Arc<Hook>>> = const { RefCell::new(None) };
}

/// What the runner and the request it runs share.
#[derive(Default)]
struct Hook {
    /// The reply's cancel entry, once the request made it.
    entry: Mutex<Option<Arc<CancelEntry>>>,
    stopped: AtomicBool,
    /// The request found its model not resident and did not run.
    deferred: AtomicBool,
}

impl Hook {
    /// The stop of the server cut its reply: the next start of the server runs it again.
    fn ended_by_stop(&self) -> bool {
        self.entry.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|e| e.ended_by_stop())
    }

    fn stop(&self) {
        let e = self.entry.lock().unwrap_or_else(|e| e.into_inner());
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(e) = e.as_ref() {
            e.cancel();
        }
    }
}

/// The current thread runs a batch request.
pub(super) fn in_batch() -> bool {
    HOOK.with(|h| h.borrow().is_some())
}

/// A generation starts on this thread: counted unless it is a batch request's.
pub(super) fn note_generation(state: &AppState) {
    if let Some(b) = state.batches.as_ref().filter(|_| !in_batch()) {
        b.interactive.fetch_add(1, Ordering::SeqCst);
    }
}

/// A request on this thread enters the engine slot's `waiting` count; call it under the slot
/// lock. `true` when it is a batch request's, which the store counts apart until
/// [`left_waiting`].
pub(super) fn note_waiting(state: &AppState) -> bool {
    let Some(b) = state.batches.as_ref().filter(|_| in_batch()) else {
        return false;
    };
    b.own_waiting.fetch_add(1, Ordering::SeqCst);
    true
}

/// A batch request [`note_waiting`] counted leaves the `waiting` count (under the slot lock, on
/// any thread).
pub(super) fn left_waiting(state: &AppState) {
    if let Some(b) = state.batches.as_ref() {
        if b.own_waiting.load(Ordering::SeqCst) > 0 {
            b.own_waiting.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Of the engine slot's `waiting` requests, those that are a batch's own (read under the slot
/// lock).
pub(super) fn own_waiting(state: &AppState) -> u64 {
    state.batches.as_ref().map_or(0, |b| b.own_waiting.load(Ordering::SeqCst))
}

/// A batch request's reply was made: the runner can now cut it short.
pub(super) fn note_cancel(entry: &Arc<CancelEntry>) {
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
pub(super) fn defer() {
    HOOK.with(|h| {
        if let Some(hook) = h.borrow().as_ref() {
            hook.deferred.store(true, Ordering::SeqCst);
        }
    });
}

/// Starts the runner thread.
pub(super) fn spawn_runner(state: Arc<AppState>) {
    let _ = thread::Builder::new()
        .name("gaudium-batches".into())
        .spawn(move || {
            let Some(store) = state.batches.clone() else { return };
            while !crate::signals::term_requested() {
                if !step(&state, &store) {
                    store.wait(IDLE_POLL);
                }
            }
        });
}

/// One step of the runner: `false` when there was nothing to run.
pub(super) fn step(state: &Arc<AppState>, store: &BatchStore) -> bool {
    store.sweep(now_secs(), state.files.as_deref());
    let Some(job) = store.next_job(&|model| state.batch_may_run(model)) else {
        return false;
    };
    let end = run_job(state, store, &job);
    store.finish_job(&job, end);
    true
}

/// The handler's answer, from the bytes it wrote: `(status, body)`.
fn parse_response(raw: &[u8]) -> (u16, Vec<u8>) {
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
fn dispatch(state: &Arc<AppState>, job: &Job) -> (u16, Vec<u8>) {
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
        MESSAGES => super::handle_messages(state, &req, &mut conn),
        "/v1/chat/completions" => super::handle_chat_completions(state, &req, &mut conn),
        "/v1/completions" => super::handle_completions(state, &req, &mut conn, false),
        "/v1/responses" => super::handle_responses(state, &req, &mut conn),
        "/v1/embeddings" => super::embeddings::handle_embeddings(state, &req, &mut conn),
        other => return (400, jq(&format!("{other} is not an endpoint a batch may use")).into_bytes()),
    }
    let raw = std::mem::take(&mut *out.lock().unwrap_or_else(|e| e.into_inner()));
    parse_response(&raw)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stop {
    Cancel,
    Preempt,
}

fn run_job(state: &Arc<AppState>, store: &BatchStore, job: &Job) -> JobEnd {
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

// ---------------------------------------------------------------------------------------------
// HTTP

const OFF: &str = "batches are off on this server: start it with --batch-dir <dir>";

fn error(shape: Shape, stream: &mut Conn, status: u16, msg: &str) {
    match shape {
        Shape::Messages => write_json(stream, status, &anthropic::error_json(status, msg)),
        Shape::OpenAi => {
            let t = match status {
                401 => "authentication_error",
                404 => "not_found_error",
                s if s >= 500 => "server_error",
                _ => "invalid_request_error",
            };
            write_error(stream, status, t, msg)
        }
    }
}

/// The scheme and host the batch's links point at.
fn base_of(state: &AppState, req: &HttpRequest) -> String {
    match req.headers.get("host") {
        Some(h) if !h.is_empty() && !h.contains(['/', ' ', '"']) => {
            format!("{}://{h}", if state.tls.is_some() { "https" } else { "http" })
        }
        _ => String::new(),
    }
}

/// Serves `/v1/messages/batches...` and `/v1/batches...`.
pub(super) fn handle(state: &Arc<AppState>, req: &HttpRequest, stream: &mut Conn) {
    let (shape, rest) = match req.path.strip_prefix("/v1/messages/batches") {
        Some(r) => (Shape::Messages, r),
        None => (Shape::OpenAi, req.path.strip_prefix("/v1/batches").unwrap_or("")),
    };
    let Some(store) = state.batches.as_deref() else {
        return error(shape, stream, 400, OFF);
    };
    let Some(owner) = owner_of(state, req) else {
        return error(shape, stream, 401, "invalid or missing API key");
    };
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let base = base_of(state, req);
    match (req.method.as_str(), parts.as_slice()) {
        ("POST", []) => {
            let made = match shape {
                Shape::Messages => create_messages(store, &owner, req),
                Shape::OpenAi => create_openai(state, store, &owner, req),
            };
            match made {
                Ok(json) => write_json(stream, 200, &json),
                Err((status, msg)) => error(shape, stream, status, &msg),
            }
        }
        ("GET", []) => list(store, &owner, shape, req, &base, stream),
        ("GET", [id]) => {
            let mut g = store.lock();
            match BatchStore::find(&mut g, &owner, id, shape) {
                Some(b) => {
                    let json = b.json(&base);
                    drop(g);
                    write_json(stream, 200, &json)
                }
                None => {
                    drop(g);
                    error(shape, stream, 404, &format!("no batch {id:?}"))
                }
            }
        }
        ("GET", [id, "results"]) if shape == Shape::Messages => results(store, &owner, id, stream),
        ("POST", [id, "cancel"]) => match store.cancel(&owner, id, shape) {
            Some(json) => {
                let json = if base.is_empty() { json } else {
                    let mut g = store.lock();
                    BatchStore::find(&mut g, &owner, id, shape).map_or(json, |b| b.json(&base))
                };
                write_json(stream, 200, &json)
            }
            None => error(shape, stream, 404, &format!("no batch {id:?}")),
        },
        ("DELETE", [id]) if shape == Shape::Messages => match store.delete(&owner, id, shape) {
            Ok(()) => write_json(stream, 200, &format!("{{\"id\":{},\"type\":\"message_batch_deleted\"}}", jq(id))),
            Err(true) => error(shape, stream, 400, &format!("batch {id:?} has not ended: cancel it first, or wait for it to end")),
            Err(false) => error(shape, stream, 404, &format!("no batch {id:?}")),
        },
        _ => error(shape, stream, 404, &format!("unknown endpoint {} {}", req.method, req.path)),
    }
}

fn body_json(req: &HttpRequest) -> Result<JsonValue, (u16, String)> {
    let text = std::str::from_utf8(&req.body).map_err(|_| (400, "the body is not UTF-8".to_string()))?;
    parse_json(text).map_err(|e| (400, format!("the body is not JSON: {e:?}")))
}

fn check_custom_id(cid: &str, seen: &mut HashSet<String>, at: &str) -> Result<(), (u16, String)> {
    if cid.is_empty() || cid.len() > MAX_CUSTOM_ID || !cid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err((400, format!("{at}: custom_id must be 1 to {MAX_CUSTOM_ID} letters, digits, '_' or '-'")));
    }
    if !seen.insert(cid.to_string()) {
        return Err((400, format!("{at}: custom_id {cid:?} is used twice")));
    }
    Ok(())
}

fn check_body(body: &JsonValue, at: &str) -> Result<(), (u16, String)> {
    if !matches!(body, JsonValue::Object(_)) {
        return Err((400, format!("{at} must be an object")));
    }
    if body.get("stream") == Some(&JsonValue::Bool(true)) {
        return Err((400, format!("{at}: a batch request is not streamed (stream: true)")));
    }
    Ok(())
}

fn create_messages(store: &BatchStore, owner: &Owner, req: &HttpRequest) -> Result<String, (u16, String)> {
    let v = body_json(req)?;
    let Some(list) = v.get("requests").and_then(JsonValue::as_array) else {
        return Err((400, "requests: must be an array of {custom_id, params}".into()));
    };
    let mut seen = HashSet::new();
    let mut items = Vec::with_capacity(list.len());
    for (k, r) in list.iter().enumerate() {
        let at = format!("requests[{k}]");
        let cid = r.get("custom_id").and_then(JsonValue::as_str).unwrap_or("");
        check_custom_id(cid, &mut seen, &at)?;
        let params = r.get("params").cloned().unwrap_or(JsonValue::Null);
        check_body(&params, &format!("{at}.params"))?;
        items.push((cid.to_string(), MESSAGES.to_string(), params));
    }
    store.create(Shape::Messages, owner, MESSAGES, None, None, items)
}

fn create_openai(state: &AppState, store: &BatchStore, owner: &Owner, req: &HttpRequest) -> Result<String, (u16, String)> {
    let v = body_json(req)?;
    let Some(files) = state.files.as_deref() else {
        return Err((400, "a batch reads its requests from the Files API, which is off: start the server with --files-dir <dir>".into()));
    };
    let endpoint = v.get("endpoint").and_then(JsonValue::as_str).unwrap_or("");
    if !ENDPOINTS.contains(&endpoint) {
        return Err((400, format!("endpoint: must be one of {}", ENDPOINTS.join(", "))));
    }
    match v.get("completion_window").and_then(JsonValue::as_str) {
        Some("24h") => {}
        _ => return Err((400, "completion_window: must be \"24h\"".into())),
    }
    let metadata = match v.get("metadata") {
        None | Some(JsonValue::Null) => None,
        Some(m @ JsonValue::Object(o)) if o.len() <= 16 && o.iter().all(|(k, x)| k.len() <= 64 && x.as_str().is_some_and(|s| s.len() <= 512)) => Some(m.clone()),
        Some(_) => return Err((400, "metadata: at most 16 string values (keys up to 64, values up to 512 characters)".into())),
    };
    let Some(fid) = v.get("input_file_id").and_then(JsonValue::as_str) else {
        return Err((400, "input_file_id: must name an uploaded file".into()));
    };
    let content = match files.read_limited(owner, fid, store.opts.max_input_bytes) {
        Ok(Ok((_, bytes))) => bytes,
        Ok(Err(size)) => {
            return Err((413, format!("input file {fid} holds {size} bytes; a batch takes at most {} (--batch-max-mb)", store.opts.max_input_bytes)))
        }
        Err(e) => return Err((e.status(), e.message())),
    };
    let text = std::str::from_utf8(&content).map_err(|_| (400, format!("input file {fid} is not UTF-8")))?;
    let mut seen = HashSet::new();
    let mut items = Vec::new();
    for (k, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let at = format!("input file line {}", k + 1);
        let r = parse_json(line).map_err(|e| (400, format!("{at}: not JSON: {e:?}")))?;
        let cid = r.get("custom_id").and_then(JsonValue::as_str).unwrap_or("");
        check_custom_id(cid, &mut seen, &at)?;
        if r.get("method").and_then(JsonValue::as_str) != Some("POST") {
            return Err((400, format!("{at}: method must be \"POST\"")));
        }
        if r.get("url").and_then(JsonValue::as_str) != Some(endpoint) {
            return Err((400, format!("{at}: url must be the batch's endpoint {endpoint}")));
        }
        let body = r.get("body").cloned().unwrap_or(JsonValue::Null);
        check_body(&body, &format!("{at}: body"))?;
        items.push((cid.to_string(), endpoint.to_string(), body));
    }
    store.create(Shape::OpenAi, owner, endpoint, Some(fid.to_string()), metadata, items)
}

fn list(store: &BatchStore, owner: &Owner, shape: Shape, req: &HttpRequest, base: &str, stream: &mut Conn) {
    let q = |k: &str| req.query.get(k).map(String::as_str);
    let (max, default) = match shape {
        Shape::Messages => (1000, 20),
        Shape::OpenAi => (100, 20),
    };
    let limit = match q("limit").map(str::parse::<usize>) {
        None => default,
        Some(Ok(n)) if (1..=max).contains(&n) => n,
        _ => return error(shape, stream, 400, &format!("limit: must be 1 to {max}")),
    };
    let g = store.lock();
    // newest first
    let mine: Vec<&Batch> = g.batches.iter().rev().filter(|b| b.shape == shape && b.owner == owner.recorded()).collect();
    let pos = |id: &str| mine.iter().position(|b| b.id == id);
    let (from, to) = match (q("after_id").or(q("after")), q("before_id")) {
        (Some(a), _) => match pos(a) {
            Some(p) => (p + 1, (p + 1 + limit).min(mine.len())),
            None => return error(shape, stream, 400, &format!("no batch {a:?} to page after")),
        },
        (None, Some(b)) => match pos(b) {
            Some(p) => (p.saturating_sub(limit), p),
            None => return error(shape, stream, 400, &format!("no batch {b:?} to page before")),
        },
        (None, None) => (0, limit.min(mine.len())),
    };
    let page = &mine[from..to];
    let data: Vec<String> = page.iter().map(|b| b.json(base)).collect();
    let first = page.first().map_or("null".to_string(), |b| jq(&b.id));
    let last = page.last().map_or("null".to_string(), |b| jq(&b.id));
    let has_more = if q("before_id").is_some() && q("after_id").is_none() { from > 0 } else { to < mine.len() };
    drop(g);
    let json = match shape {
        Shape::Messages => format!("{{\"data\":[{}],\"has_more\":{has_more},\"first_id\":{first},\"last_id\":{last}}}", data.join(",")),
        Shape::OpenAi => format!(
            "{{\"object\":\"list\",\"data\":[{}],\"first_id\":{first},\"last_id\":{last},\"has_more\":{has_more}}}",
            data.join(",")
        ),
    };
    write_json(stream, 200, &json);
}

fn results(store: &BatchStore, owner: &Owner, id: &str, stream: &mut Conn) {
    let (path, ids) = {
        let mut g = store.lock();
        match BatchStore::find(&mut g, owner, id, Shape::Messages) {
            None => {
                drop(g);
                return error(Shape::Messages, stream, 404, &format!("no batch {id:?}"));
            }
            Some(b) if b.life.phase() != Phase::Ended => {
                drop(g);
                return error(Shape::Messages, stream, 400, &format!("batch {id:?} has not ended: its results come once it has"));
            }
            Some(b) => (b.dir(&store.dir).join("results.jsonl"), b.custom_ids.clone()),
        }
    };
    let mut out = Vec::new();
    for_each_result(&path, |i, state, status, body| {
        let cid = ids.get(i).map_or("", String::as_str);
        out.extend_from_slice(messages_result(cid, state, status, body).as_bytes());
    });
    write_response(stream, 200, "OK", "application/x-jsonl", &out);
}

/// The counts of the store's batches by phase, for the start line.
pub(super) fn summary(store: &BatchStore) -> String {
    let g = store.lock();
    let open = g.batches.iter().filter(|b| b.life.phase() != Phase::Ended).count();
    let c = g.batches.iter().fold(Counts::default(), |mut a, b| {
        a.pending += b.life.counts().pending;
        a
    });
    format!(
        "{} batches ({open} open, {} requests waiting), {} of {} bytes",
        g.batches.len(),
        c.pending,
        g.used,
        store.opts.quota_bytes
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-batches-{tag}-{}-{}", std::process::id(), now_secs()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn opts(dir: &Path) -> BatchOptions {
        BatchOptions { dir: Some(dir.to_path_buf()), ..BatchOptions::default() }
    }

    fn items(n: usize) -> Vec<(String, String, JsonValue)> {
        (0..n)
            .map(|i| (format!("r{i}"), MESSAGES.to_string(), parse_json(&format!("{{\"max_tokens\":{i},\"stream\":false}}")).unwrap()))
            .collect()
    }

    #[test]
    fn a_batch_survives_a_restart_and_reruns_what_was_running() {
        let dir = scratch("restart");
        let owner = Owner::everyone();
        let id = {
            let s = BatchStore::open(opts(&dir)).unwrap();
            let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(3)).unwrap();
            let id = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
            let j = s.next_job(&|_| true).unwrap();
            assert_eq!((j.index, j.body.as_slice()), (0, br#"{"max_tokens":0}"#.as_slice()));
            s.finish_job(&j, JobEnd::Answered { status: 200, body: b"{\"ok\":1}".to_vec() });
            // a second one runs when the server stops
            let j = s.next_job(&|_| true).unwrap();
            assert_eq!(j.index, 1);
            id
        };
        // a result line cut short by the stop is dropped
        let results = dir.join(&id).join("results.jsonl");
        let mut f = OpenOptions::new().append(true).open(&results).unwrap();
        f.write_all(b"{\"i\":1,\"state\":\"succ").unwrap();
        let s = BatchStore::open(opts(&dir)).unwrap();
        {
            let g = s.lock();
            let b = &g.batches[0];
            assert_eq!(b.life.counts().succeeded, 1);
            assert_eq!(b.life.counts().pending, 2);
            assert_eq!(b.custom_ids, vec!["r0", "r1", "r2"]);
        }
        let j = s.next_job(&|_| true).unwrap();
        assert_eq!(j.index, 1);
        s.finish_job(&j, JobEnd::Answered { status: 400, body: b"{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"no\"}}".to_vec() });
        // a request given back runs again
        let j = s.next_job(&|_| true).unwrap();
        s.finish_job(&j, JobEnd::GiveBack);
        let j = s.next_job(&|_| true).unwrap();
        assert_eq!(j.index, 2);
        s.finish_job(&j, JobEnd::Answered { status: 200, body: b"{\"ok\":3}".to_vec() });
        let g = s.lock();
        assert_eq!(g.batches[0].life.phase(), Phase::Ended);
        assert!(g.batches[0].ended_at.is_some());
        let mut lines = Vec::new();
        for_each_result(&results, |i, st, status, body| lines.push(messages_result(&format!("r{i}"), st, status, body)));
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(lines[1].contains("\"type\":\"errored\"") && lines[1].contains("invalid_request_error"), "{}", lines[1]);
        assert!(lines[2].contains("\"succeeded\",\"message\":{\"ok\":3}"), "{}", lines[2]);
        drop(g);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_and_expiry_end_pending_requests_and_the_store_is_bounded() {
        let dir = scratch("cancel");
        let owner = Owner::everyone();
        let s = BatchStore::open(opts(&dir)).unwrap();
        let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(3)).unwrap();
        let id = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
        // only a model that may run is taken
        assert!(s.next_job(&|_| false).is_none());
        let _running = s.next_job(&|_| true).unwrap();
        let c = parse_json(&s.cancel(&owner, &id, Shape::Messages).unwrap()).unwrap();
        assert_eq!(c.get("processing_status").and_then(JsonValue::as_str), Some("canceling"));
        assert!(s.cancel_requested(&id));
        // cancel is idempotent, and another owner sees nothing
        assert!(s.cancel(&owner, &id, Shape::Messages).is_some());
        assert!(s.cancel(&Owner::of_key("other"), &id, Shape::Messages).is_none());
        assert!(s.cancel(&owner, &id, Shape::OpenAi).is_none());
        assert_eq!(s.delete(&owner, &id, Shape::Messages), Err(true));
        // a restart while the canceled batch still ran a request ends that request canceled
        drop(s);
        let s = BatchStore::open(opts(&dir)).unwrap();
        assert_eq!(s.lock().batches[0].life.phase(), Phase::Ended);
        {
            let g = s.lock();
            let c = g.batches[0].life.counts();
            assert_eq!((c.canceled, c.pending, c.running), (3, 0, 0));
            assert_eq!(g.batches[0].status(), "ended");
        }
        // expiry
        let json = s.create(Shape::Messages, &owner, MESSAGES, None, None, items(2)).unwrap();
        let id2 = parse_json(&json).unwrap().get("id").unwrap().as_str().unwrap().to_string();
        s.sweep(now_secs() + EXPIRY_SECS + 1, None);
        {
            let g = s.lock();
            let b = g.batches.iter().find(|b| b.id == id2).unwrap();
            assert_eq!(b.life.counts().expired, 2);
        }
        // past the keep, an ended batch is removed
        s.sweep(now_secs() + EXPIRY_SECS + DEFAULT_KEEP_DAYS * 86_400 + 10, None);
        assert_eq!(s.count(), 0);
        assert_eq!(s.usage().0, 0);
        assert!(fs::read_dir(&dir).unwrap().next().is_none());
        // the bounds, refused with the numbers
        let small = BatchStore::open(BatchOptions { quota_bytes: 1500, max_requests: 4, max_input_bytes: 300, ..opts(&dir) }).unwrap();
        let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, items(5)).unwrap_err();
        assert!(e.0 == 413 && e.1.contains("at most 4"), "{e:?}");
        let big: Vec<_> = (0..3).map(|i| (format!("r{i}"), MESSAGES.to_string(), JsonValue::Str("x".repeat(200)))).collect();
        let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, big).unwrap_err();
        assert!(e.0 == 413 && e.1.contains("300 bytes"), "{e:?}");
        small.create(Shape::Messages, &owner, MESSAGES, None, None, items(1)).unwrap();
        let e = small.create(Shape::Messages, &owner, MESSAGES, None, None, items(1)).unwrap_err();
        assert!(e.0 == 413 && e.1.contains("of 1500 bytes"), "{e:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn handler_output_is_read_back_plain_or_chunked() {
        let (s, b) = parse_response(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\n\r\n{}");
        assert_eq!((s, b.as_slice()), (400, b"{}".as_slice()));
        let (s, b) = parse_response(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n");
        assert_eq!((s, b.as_slice()), (200, b"abcde".as_slice()));
        assert_eq!(parse_response(b"").0, 500);
        assert!(valid_id(&new_id(Shape::Messages)) && valid_id(&new_id(Shape::OpenAi)));
        assert!(!valid_id("msgbatch_../../etc") && !valid_id("x"));
    }
}

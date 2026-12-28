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


mod http;
mod record;
mod runner;
mod store;
#[cfg(test)]
mod tests;

pub use store::BatchStore;
pub(super) use http::{handle, summary};
pub(super) use runner::{
    defer, in_batch, left_waiting, note_cancel, note_generation, note_waiting, own_waiting,
    spawn_runner,
};
#[cfg(test)]
pub(super) use runner::step;

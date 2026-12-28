//! Batch record types, JSON/JSONL formatting, and atomic filesystem helpers.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    Messages,
    OpenAi,
}

impl Shape {
    pub(super) fn name(self) -> &'static str {
        match self {
            Shape::Messages => "messages",
            Shape::OpenAi => "openai",
        }
    }
}

pub(super) struct Batch {
    pub(super) id: String,
    pub(super) shape: Shape,
    pub(super) owner: String,
    pub(super) created_at: u64,
    pub(super) expires_at: u64,
    /// The OpenAI shape's endpoint (every request's url); `/v1/messages` for the other.
    pub(super) endpoint: String,
    pub(super) input_file_id: Option<String>,
    pub(super) metadata: Option<JsonValue>,
    pub(super) in_progress_at: Option<u64>,
    pub(super) cancel_at: Option<u64>,
    pub(super) ended_at: Option<u64>,
    pub(super) output_file_id: Option<String>,
    pub(super) error_file_id: Option<String>,
    /// The OpenAI shape's output files are written (or none are due).
    pub(super) finalized: bool,
    pub(super) life: Lifecycle,
    /// Each request's `(offset, length)` in `requests.jsonl`.
    pub(super) lines: Vec<(u64, u32)>,
    pub(super) custom_ids: Vec<String>,
    pub(super) bytes: u64,
}

impl Batch {
    pub(super) fn dir(&self, root: &Path) -> PathBuf {
        root.join(&self.id)
    }

    pub(super) fn meta_json(&self) -> String {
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
    pub(super) fn status(&self) -> &'static str {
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

    pub(super) fn json(&self, results_base: &str) -> String {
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
pub(super) fn result_line(i: usize, state: ItemState, status: u16, body: &str) -> String {
    format!("{{\"i\":{i},\"state\":\"{}\",\"status\":{status},\"body\":{body}}}\n", state.name())
}

/// A request the runner took.
pub(in crate::server) struct Job {
    pub(super) batch: String,
    pub(super) index: usize,
    pub(super) shape: Shape,
    pub(super) url: String,
    pub(super) body: Vec<u8>,
}

/// How a request the runner took came back.
pub(super) enum JobEnd {
    /// The handler answered.
    Answered { status: u16, body: Vec<u8> },
    /// The batch was canceled while it ran: the reply was cut short.
    Canceled,
    /// Not run to its end (an interactive request came, its model was not resident, the card is
    /// to be given back): it runs again later.
    GiveBack,
}


pub(super) fn io_err(what: &str, e: std::io::Error) -> String {
    format!("batch store: {what}: {e}")
}

pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp).map_err(|e| io_err("writing metadata", e))?;
    f.write_all(bytes).and_then(|()| f.sync_data()).map_err(|e| io_err("writing metadata", e))?;
    fs::rename(&tmp, path).map_err(|e| io_err("writing metadata", e))
}

pub(super) fn dir_bytes(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .map(|r| r.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum())
        .unwrap_or(0)
}

/// A new batch id: the shape's prefix and 24 hex digits.
pub(super) fn new_id(shape: Shape) -> String {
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
pub(super) fn valid_id(id: &str) -> bool {
    let hex = |s: &str| s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit());
    id.strip_prefix("msgbatch_").or_else(|| id.strip_prefix("batch_")).is_some_and(hex)
}


/// Calls `f(index, state, status, body)` for every recorded result of `path`, in order.
pub(super) fn for_each_result(path: &Path, mut f: impl FnMut(usize, ItemState, u16, &JsonValue)) {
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
pub(super) fn messages_result(cid: &str, state: ItemState, status: u16, body: &JsonValue) -> String {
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


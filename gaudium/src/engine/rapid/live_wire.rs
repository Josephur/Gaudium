//! Shared Unix-socket JSON wire protocol helpers for live Rapid sessions across runners.
use super::plan::Phase;
use crate::json::{parse_json, JsonValue};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Live controls and trials may override the workload count for one arm.
pub(super) fn request_samples(req: &JsonValue, default: usize) -> Result<usize, String> {
    match req.get("samples") {
        Some(v) => {
            let n = v.as_u64().ok_or("samples must be an integer")?;
            if !(2..=20).contains(&n) {
                return Err("samples must be in 2..=20".into());
            }
            Ok(n as usize)
        }
        None => Ok(default),
    }
}

/// Queue return code signalling a clean yield to a waiting higher-priority job.
pub(super) const QUEUE_YIELD: i32 = 75;
/// Maximum JSON request line accepted on the live Unix socket (64 KiB).
pub(super) const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// Bounded signature-dedup cache size so long sessions never leak memory.
pub(super) const MAX_SIGNATURES: usize = 4096;
/// Maximum seconds any single try arm may run before failing the session watchdog.
pub(super) const MAX_TRY_SECS: u64 = 150;
/// Periodic idle heartbeat refresh interval so telemetry stays inside watcher and queue limits.
pub(super) const IDLE_TELEMETRY_SECS: u64 = 5;
/// Relative control drift percentage above which a trial window is flagged unstable.
pub(super) const DRIFT_LIMIT_PCT: f64 = 3.0;
/// Minimum improvement over the current control that triggers an immediate paired control check.
pub(super) const LEADER_CHECK_PCT: f64 = 0.5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Gate {
    Ok,
    Yield,
}

pub(super) fn gate_from_code(op: &str, code: i32) -> Result<Gate, String> {
    match code {
        0 => Ok(Gate::Ok),
        QUEUE_YIELD => Ok(Gate::Yield),
        other => Err(format!("queue {op} returned exit {other}. Draining")),
    }
}

pub(super) struct SocketGuard {
    sock: PathBuf,
    ready: Option<PathBuf>,
}

impl SocketGuard {
    /// Bind a fresh Unix socket and take cleanup ownership only after `bind` succeeds.
    pub(super) fn bind(sock: &Path) -> Result<(UnixListener, Self), String> {
        let listener =
            UnixListener::bind(sock).map_err(|e| format!("bind {}: {e}", sock.display()))?;
        Ok((
            listener,
            Self {
                sock: sock.to_path_buf(),
                ready: None,
            },
        ))
    }

    pub(super) fn arm_ready(&mut self, ready: PathBuf) {
        self.ready = Some(ready);
    }
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        if let Some(ready) = &self.ready {
            let _ = fs::remove_file(ready);
        }
        let _ = fs::remove_file(&self.sock);
    }
}

#[derive(Default)]
pub(super) struct Signatures {
    map: BTreeMap<String, String>,
    order: VecDeque<String>,
}

impl Signatures {
    pub(super) fn get(&self, sig: &str) -> Option<&str> {
        self.map.get(sig).map(String::as_str)
    }

    pub(super) fn insert(&mut self, sig: String, id: String) {
        if self.map.contains_key(&sig) {
            return;
        }
        while self.order.len() >= MAX_SIGNATURES {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(sig.clone());
        self.map.insert(sig, id);
    }
}

pub(super) fn effective_rate(tries: u64, total_seconds: f64) -> f64 {
    if tries == 0 || total_seconds <= 0.0 || !total_seconds.is_finite() {
        return 0.0;
    }
    (tries as f64) * 3600.0 / total_seconds
}

pub(super) fn round2(v: f64) -> JsonValue {
    JsonValue::Float((v * 100.0).round() / 100.0)
}

pub(super) fn round3(v: f64) -> JsonValue {
    JsonValue::Float((v * 1000.0).round() / 1000.0)
}

pub(super) fn phase_str(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "prefill",
        Phase::Decode => "decode",
    }
}

pub(super) fn refused_json(
    cmd: &str,
    id: &str,
    status: &str,
    reason: &str,
    slots: Option<usize>,
) -> JsonValue {
    let mut fields = vec![
        ("ok".into(), JsonValue::Bool(false)),
        ("cmd".into(), JsonValue::Str(cmd.into())),
        ("id".into(), JsonValue::Str(id.into())),
        ("status".into(), JsonValue::Str(status.into())),
        ("exact".into(), JsonValue::Bool(false)),
        ("reason".into(), JsonValue::Str(reason.into())),
        ("session_alive".into(), JsonValue::Bool(true)),
    ];
    if let Some(s) = slots {
        fields.push(("code_slots_left".into(), JsonValue::Int(s as i64)));
    }
    JsonValue::Object(fields)
}

pub(super) fn sha384_hex(bytes: &[u8]) -> String {
    g2cf_proto::crypto::sha384(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub(super) fn write_atomic(path: &Path, body: &str) -> Result<String, String> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(sha384_hex(body.as_bytes()))
}

pub(super) fn append_ledger(ledger: &Path, entry: &JsonValue) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(ledger) {
        let _ = writeln!(f, "{}", entry.dump()).and_then(|()| f.flush());
    }
}

pub(super) fn parse_priority(obj: Option<&JsonValue>) -> Result<[i32; 6], String> {
    let Some(v) = obj else {
        return Ok([0; 6]);
    };
    let entries = v
        .as_object()
        .ok_or("priority must be a JSON object of feature weights")?;
    let names = ["matrix", "depth", "fanout", "bytes", "position", "locality"];
    let mut w = [0i32; 6];
    for (k, val) in entries {
        let idx = names
            .iter()
            .position(|&n| n == k)
            .ok_or_else(|| format!("unknown priority key {k:?}"))?;
        let n = val
            .as_i64()
            .ok_or_else(|| format!("priority {k} must be an integer"))?;
        if !(-1024..=1024).contains(&n) {
            return Err(format!("priority {k} must be in -1024..=1024"));
        }
        w[idx] = n as i32;
    }
    Ok(w)
}

pub(super) fn format_priority_change(weights: [i32; 6]) -> Option<String> {
    if !weights.iter().any(|&v| v != 0) {
        return None;
    }
    let names = ["matrix", "depth", "fanout", "bytes", "position", "locality"];
    let kv: Vec<String> = names
        .iter()
        .zip(weights)
        .filter(|(_, v)| *v != 0)
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    Some(format!("priority({})", kv.join(",")))
}

pub(super) fn read_line_json(stream: &mut UnixStream) -> Result<JsonValue, String> {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| format!("socket timeout: {e}"))?;
    let mut reader = BufReader::new(stream);
    let mut buf = Vec::new();
    let mut limited = (&mut reader).take(MAX_REQUEST_BYTES as u64 + 1);
    limited
        .read_until(b'\n', &mut buf)
        .map_err(|e| format!("socket read: {e}"))?;
    if buf.is_empty() {
        return Err("empty request".into());
    }
    if buf.len() > MAX_REQUEST_BYTES {
        return Err("request exceeds 64 KiB".into());
    }
    let text = std::str::from_utf8(&buf).map_err(|_| "request is not valid UTF-8")?;
    parse_json(text.trim()).map_err(|e| e.to_string())
}

pub(super) fn write_line_json(stream: &mut UnixStream, value: &JsonValue) {
    let mut line = value.dump();
    line.push('\n');
    let _ = stream
        .write_all(line.as_bytes())
        .and_then(|()| stream.flush());
}

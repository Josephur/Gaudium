//! Open-ended Unix-socket live Rapid session for real-time single-candidate screening.
use super::plan::{self, Phase, Trial};
use super::*;
use crate::json::{parse_json, JsonValue};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};

/// Queue return code signalling a clean yield to a waiting higher-priority job.
const QUEUE_YIELD: i32 = 75;
/// Maximum JSON request line accepted on the live Unix socket (64 KiB).
const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// Bounded signature-dedup cache size so long sessions never leak memory.
const MAX_SIGNATURES: usize = 4096;
/// Tiles filled per queue `begin..end` slice during a deep prefix fill (stays well under 180 s).
const PREFIX_FILL_SLICE_TILES: usize = 16;
/// Maximum seconds any single try arm may run before failing the session watchdog.
const MAX_TRY_SECS: u64 = 150;
/// Periodic idle heartbeat refresh interval so telemetry stays well inside watch.py (20 s) and queue (90 s) limits.
const IDLE_TELEMETRY_SECS: u64 = 5;
/// Relative control drift percentage above which a trial window is flagged unstable.
const DRIFT_LIMIT_PCT: f64 = 3.0;
/// Minimum improvement over the current control that triggers an immediate paired control check.
const LEADER_CHECK_PCT: f64 = 0.5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    Ok,
    Yield,
}

fn gate(s: &Session, op: &str) -> Result<Gate, String> {
    match s.gate_code(op)? {
        0 => Ok(Gate::Ok),
        QUEUE_YIELD => Ok(Gate::Yield),
        code => Err(format!("queue {op} returned exit {code}. Draining")),
    }
}

struct SocketGuard {
    sock: PathBuf,
    ready: Option<PathBuf>,
}

impl SocketGuard {
    /// Bind a fresh Unix socket and take cleanup ownership only after `bind` succeeds.
    fn bind(sock: &Path) -> Result<(UnixListener, Self), String> {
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

    fn arm_ready(&mut self, ready: PathBuf) {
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
struct Signatures {
    map: BTreeMap<String, String>,
    order: VecDeque<String>,
}

impl Signatures {
    fn get(&self, sig: &str) -> Option<&str> {
        self.map.get(sig).map(String::as_str)
    }

    fn insert(&mut self, sig: String, id: String) {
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

struct Workload {
    control: Trial,
    samples: usize,
    control_every: usize,
    prompt_label: String,
    expected_tokens: Vec<i32>,
    expected_bits: Vec<u32>,
    control_sig: String,
    control_med_ns: u128,
    control_compute_ns: u128,
    control_drift_pct: f64,
    since_control: usize,
    signatures: Signatures,
    graphs_tsv: PathBuf,
    kernels_tsv: PathBuf,
}

struct BudgetInfo {
    free_pages: usize,
    total_pages: usize,
    control_cmd_pages: usize,
    code_slots_left: usize,
    host_bytes: usize,
}

impl BudgetInfo {
    fn parse(raw: &str) -> Result<Self, String> {
        let mut parts = raw.split_whitespace();
        let next = |p: &mut std::str::SplitWhitespace<'_>| -> Result<usize, String> {
            p.next()
                .ok_or("incomplete budget reply")?
                .parse()
                .map_err(|_| "malformed budget counter".into())
        };
        Ok(Self {
            free_pages: next(&mut parts)?,
            total_pages: next(&mut parts)?,
            control_cmd_pages: next(&mut parts)?,
            code_slots_left: next(&mut parts)?,
            host_bytes: next(&mut parts)?,
        })
    }
}

struct ArmOutcome {
    status: String,
    exact: bool,
    warm_us: u128,
    med_ns: u128,
    compute_ns: u128,
    readout_ns: u128,
    graphs: usize,
    nodes: usize,
    moved: usize,
    binds: usize,
    signature: String,
    tokens: Vec<i32>,
    bits: Vec<u32>,
    trace: replay::Trace,
}

struct LiveState {
    started: Instant,
    load_us: u128,
    total_prefix_fill_us: u128,
    last_prefix_fill_us: u128,
    seq: u64,
    tries: u64,
    exact_tries: u64,
    controls: u64,
    workload_index: usize,
    workload: Option<Workload>,
    budget: BudgetInfo,
    ledger: PathBuf,
    model_dir: PathBuf,
    vocab_size: u64,
    formats: Vec<(&'static str, String)>,
}

impl LiveState {
    fn effective_tries_per_hour(&self) -> f64 {
        let elapsed_s = self.started.elapsed().as_secs_f64() + (self.load_us as f64 / 1e6);
        effective_rate(self.tries, elapsed_s)
    }

    fn append_ledger(&self, entry: &JsonValue) {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.ledger)
        {
            let _ = writeln!(f, "{}", entry.dump()).and_then(|()| f.flush());
        }
    }

    fn status_json(&self, s: &Session, state: &str) -> JsonValue {
        let mut fields = vec![
            ("ok".into(), JsonValue::Bool(true)),
            ("state".into(), JsonValue::Str(state.into())),
            ("load_s".into(), round3(self.load_us as f64 / 1e6)),
            (
                "prefix_fill_s".into(),
                round3(self.last_prefix_fill_us as f64 / 1e6),
            ),
            (
                "total_prefix_fill_s".into(),
                round3(self.total_prefix_fill_us as f64 / 1e6),
            ),
            (
                "uptime_s".into(),
                round3(self.started.elapsed().as_secs_f64()),
            ),
            ("tries".into(), JsonValue::Int(self.tries as i64)),
            (
                "exact_tries".into(),
                JsonValue::Int(self.exact_tries as i64),
            ),
            ("controls".into(), JsonValue::Int(self.controls as i64)),
            (
                "effective_tries_per_hour".into(),
                round2(self.effective_tries_per_hour()),
            ),
            (
                "code_slots_left".into(),
                JsonValue::Int(self.budget.code_slots_left as i64),
            ),
            (
                "control_cmd_pages".into(),
                JsonValue::Int(self.budget.control_cmd_pages as i64),
            ),
            (
                "free_cmd_pages".into(),
                JsonValue::Int(self.budget.free_pages as i64),
            ),
            (
                "total_cmd_pages".into(),
                JsonValue::Int(self.budget.total_pages as i64),
            ),
            (
                "host_pool_bytes".into(),
                JsonValue::Int(self.budget.host_bytes as i64),
            ),
            ("context".into(), JsonValue::Int(s.context as i64)),
            (
                "formats".into(),
                JsonValue::Object(
                    self.formats
                        .iter()
                        .map(|(k, v)| ((*k).to_owned(), JsonValue::Str(v.clone())))
                        .collect(),
                ),
            ),
            ("settings".into(), JsonValue::Str(s.settings.clone())),
        ];
        if let Some(w) = &self.workload {
            fields.push((
                "workload".into(),
                JsonValue::Object(vec![
                    (
                        "phase".into(),
                        JsonValue::Str(phase_str(w.control.phase).into()),
                    ),
                    ("prefix".into(), JsonValue::Int(w.control.prefix as i64)),
                    ("rows".into(), JsonValue::Int(w.control.rows as i64)),
                    ("tile".into(), JsonValue::Int(w.control.tile as i64)),
                    ("samples".into(), JsonValue::Int(w.samples as i64)),
                    (
                        "control_every".into(),
                        JsonValue::Int(w.control_every as i64),
                    ),
                    ("prompt".into(), JsonValue::Str(w.prompt_label.clone())),
                    (
                        "since_control".into(),
                        JsonValue::Int(w.since_control as i64),
                    ),
                    (
                        "control_ms".into(),
                        round3(w.control_med_ns as f64 / 1e6),
                    ),
                    (
                        "control_compute_ms".into(),
                        round3(w.control_compute_ns as f64 / 1e6),
                    ),
                    (
                        "control_drift_pct".into(),
                        round3(w.control_drift_pct),
                    ),
                    (
                        "graphs_tsv".into(),
                        JsonValue::Str(w.graphs_tsv.display().to_string()),
                    ),
                    (
                        "kernels_tsv".into(),
                        JsonValue::Str(w.kernels_tsv.display().to_string()),
                    ),
                ]),
            ));
        }
        JsonValue::Object(fields)
    }
}

fn effective_rate(tries: u64, total_seconds: f64) -> f64 {
    if tries == 0 || total_seconds <= 0.0 || !total_seconds.is_finite() {
        return 0.0;
    }
    (tries as f64) * 3600.0 / total_seconds
}

fn round2(v: f64) -> JsonValue {
    JsonValue::Float((v * 100.0).round() / 100.0)
}

fn round3(v: f64) -> JsonValue {
    JsonValue::Float((v * 1000.0).round() / 1000.0)
}

fn phase_str(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "prefill",
        Phase::Decode => "decode",
    }
}

fn refused_json(cmd: &str, id: &str, status: &str, reason: &str, slots: usize) -> JsonValue {
    JsonValue::Object(vec![
        ("ok".into(), JsonValue::Bool(false)),
        ("cmd".into(), JsonValue::Str(cmd.into())),
        ("id".into(), JsonValue::Str(id.into())),
        ("status".into(), JsonValue::Str(status.into())),
        ("exact".into(), JsonValue::Bool(false)),
        ("reason".into(), JsonValue::Str(reason.into())),
        ("session_alive".into(), JsonValue::Bool(true)),
        ("code_slots_left".into(), JsonValue::Int(slots as i64)),
    ])
}

fn write_atomic(path: &Path, body: &str) -> Result<String, String> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(hex(&g2cf_proto::crypto::sha384(body.as_bytes())))
}

fn opt_flag(v: Option<bool>) -> &'static str {
    match v {
        None => "-",
        Some(false) => "0",
        Some(true) => "1",
    }
}

fn parse_priority(obj: Option<&JsonValue>) -> Result<[i32; 6], String> {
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

fn build_control_line(req: &JsonValue) -> Result<(String, usize, usize, Option<String>), String> {
    let phase = req
        .get("phase")
        .and_then(JsonValue::as_str)
        .ok_or("workload requires phase: prefill or decode")?;
    if phase != "prefill" && phase != "decode" {
        return Err(format!("invalid phase {phase:?}"));
    }
    let prefix = req
        .get("prefix")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == "decode" { 1024 } else { 0 }) as usize;
    let rows = req
        .get("rows")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == "decode" { 1 } else { 1024 }) as usize;
    let tile = req
        .get("tile")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or_else(|| rows.min(MAX_ROWS));
    let chain = req.get("chain").and_then(JsonValue::as_bool);
    let time = req.get("time").and_then(JsonValue::as_bool);
    if phase == "decode" && chain.is_some() {
        return Err("decode workload does not accept chain".into());
    }
    let samples = req
        .get("samples")
        .and_then(JsonValue::as_u64)
        .unwrap_or(if phase == "decode" { 5 } else { 3 }) as usize;
    if !(2..=20).contains(&samples) {
        return Err("samples must be in 2..=20".into());
    }
    let control_every = req
        .get("control_every")
        .and_then(JsonValue::as_u64)
        .unwrap_or(5) as usize;
    if !(1..=20).contains(&control_every) {
        return Err("control_every must be in 1..=20".into());
    }
    let prompt_path = req
        .get("prompt_path")
        .and_then(JsonValue::as_str)
        .map(str::to_owned);
    let line = format!(
        "control\t{phase}\t{prefix}\t{rows}\t{tile}\t{}\t-\t{}\t0,0,0,0,0,0\t-\t-\t-",
        opt_flag(chain),
        opt_flag(time)
    );
    // Validate syntax immediately before touching card state.
    let _ = Trial::parse(&line)?;
    Ok((line, samples, control_every, prompt_path))
}

struct ParsedTry {
    id: String,
    change: String,
    staging_body: String,
    trial: Trial,
    expected_orders: usize,
    samples: usize,
    force: bool,
    force_control: bool,
}

fn parse_try_request(req: &JsonValue, w: &Workload) -> Result<ParsedTry, String> {
    let id = req
        .get("id")
        .and_then(JsonValue::as_str)
        .ok_or("try requires a short string id")?
        .to_owned();
    if id == "control" {
        return Err("id 'control' is reserved".into());
    }
    let control = &w.control;
    let phase = phase_str(control.phase);
    let tile = req
        .get("tile")
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .unwrap_or(control.tile);
    let inherit = control.inherit;
    let base_chain = inherit.map_or(Some(control.chain), |i| (!i.chain).then_some(control.chain));
    let base_time = inherit.map_or(Some(control.time), |i| (!i.time).then_some(control.time));
    let chain = match req.get("chain") {
        Some(v) => Some(v.as_bool().ok_or("chain must be true or false")?),
        None => base_chain,
    };
    let time = match req.get("time") {
        Some(v) => Some(v.as_bool().ok_or("time must be true or false")?),
        None => base_time,
    };
    let weights = parse_priority(req.get("priority"))?;
    let scores = weights
        .iter()
        .map(i32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let order_hash = match req.get("order_sha384") {
        Some(v) => Some(v.as_str().ok_or("order_sha384 must be a string")?.to_owned()),
        None => None,
    };
    let order_path = match req.get("order_path") {
        Some(v) => Some(v.as_str().ok_or("order_path must be a string")?.to_owned()),
        None => None,
    };
    if order_hash.is_some() != order_path.is_some() {
        return Err("provide both order_path and order_sha384".into());
    }
    let mut k_targets = Vec::new();
    let mut k_pins = Vec::new();
    let mut k_paths = Vec::new();
    if let Some(arr) = req.get("kernels") {
        let items = arr.as_array().ok_or("kernels must be a JSON array")?;
        if items.len() > 16 {
            return Err("at most 16 replacement kernels per candidate".into());
        }
        for item in items {
            let target = item
                .get("target")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs target")?;
            let pin = item
                .get("pin")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs pin")?;
            let path = item
                .get("path")
                .and_then(JsonValue::as_str)
                .ok_or("kernel entry needs path")?;
            k_targets.push(target.to_owned());
            k_pins.push(pin.to_owned());
            k_paths.push((target.to_owned(), path.to_owned()));
        }
    }
    let target_col = if k_targets.is_empty() {
        "-".to_owned()
    } else {
        k_targets.join(",")
    };
    let pin_col = if k_pins.is_empty() {
        "-".to_owned()
    } else {
        k_pins.join(",")
    };
    let order_col = order_hash.as_deref().unwrap_or("-");
    let plan_line = format!(
        "{id}\t{phase}\t{}\t{}\t{tile}\t{}\t-\t{}\t{scores}\t{target_col}\t{pin_col}\t{order_col}",
        control.prefix,
        control.rows,
        opt_flag(chain),
        opt_flag(time)
    );
    let trial = Trial::parse(&plan_line)?;
    let samples = match req.get("samples") {
        Some(v) => {
            let n = v.as_u64().ok_or("samples must be an integer")? as usize;
            if !(2..=20).contains(&n) {
                return Err("samples must be in 2..=20".into());
            }
            n
        }
        None => w.samples,
    };
    let force = req.get("force").and_then(JsonValue::as_bool).unwrap_or(false);
    let force_control = req
        .get("force_control")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let mut body = format!("{plan_line}\n");
    let mut expected_orders = 0usize;
    if let (Some(h), Some(p)) = (&order_hash, &order_path) {
        let raw = text(Path::new(p), 4 << 20)?;
        expected_orders = raw.lines().filter(|l| !l.trim().is_empty()).count();
        body.push_str(&format!("order\t{h}\t{p}\n"));
    }
    for (t, p) in &k_paths {
        body.push_str(&format!("kernel\t{t}\t{p}\n"));
    }
    let mut changes = Vec::new();
    if req.get("tile").is_some() {
        changes.push(format!("tile={tile}"));
    }
    if let Some(c) = req.get("chain").and_then(JsonValue::as_bool) {
        changes.push(format!("chain={}", u8::from(c)));
    }
    if let Some(tm) = req.get("time").and_then(JsonValue::as_bool) {
        changes.push(format!("time={}", u8::from(tm)));
    }
    if weights.iter().any(|&v| v != 0) {
        let names = ["matrix", "depth", "fanout", "bytes", "position", "locality"];
        let kv: Vec<String> = names
            .iter()
            .zip(weights)
            .filter(|(_, v)| *v != 0)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        changes.push(format!("priority({})", kv.join(",")));
    }
    if let Some(h) = &order_hash {
        changes.push(format!("order={}", &h[..h.len().min(12)]));
    }
    if !k_targets.is_empty() {
        changes.push(format!("kernel={}", k_targets.join("+")));
    }
    let change = if changes.is_empty() {
        "control-default".to_owned()
    } else {
        changes.join(" ")
    };
    Ok(ParsedTry {
        id,
        change,
        staging_body: body,
        trial,
        expected_orders,
        samples,
        force,
        force_control,
    })
}

fn run_arm(
    s: &Session,
    b: &mut replay::Cluster,
    t: &Trial,
    index: usize,
    samples: usize,
    expected: Option<&(Vec<i32>, Vec<u32>)>,
    known_sigs: Option<&Signatures>,
    control_sig: Option<&str>,
    expected_orders: usize,
    force: bool,
    prime: bool,
) -> Result<ArmOutcome, String> {
    let control = index == 0;
    let total_iters = if prime { 6 } else { samples };
    let setup = Instant::now();
    b.barrier(&format!("select {index} {}", t.id))?;
    let mut trace = replay::Trace::default();
    let mut timings = Vec::new();
    let mut readouts = Vec::new();
    let mut status = String::from("ok");
    let mut warm_us = 0u128;
    let mut signature = String::new();
    let mut out_tokens = Vec::new();
    let mut out_bits = Vec::new();
    for i in 0..=total_iters {
        if crate::signals::term_requested() || s.root.join("STOP").exists() {
            return Err("stop requested during live try".into());
        }
        if setup.elapsed().as_secs() > MAX_TRY_SECS {
            return Err(format!("live try watchdog exceeded {MAX_TRY_SECS} s"));
        }
        b.barrier("restore")?;
        let begun = Instant::now();
        let out = b.replay(t, s)?;
        let ns = begun.elapsed().as_nanos();
        if i == 0 {
            warm_us = setup.elapsed().as_micros();
        }
        let begun = Instant::now();
        let scores = b.scores()?;
        let fetch = begun.elapsed().as_nanos();
        for (rank, reply) in b.send("inspect")?.iter().enumerate() {
            let mut lines = reply.lines();
            let result = lines.next().ok_or("missing stage verdict")?;
            if result != "ok" {
                status = format!("{result}-rank-{rank}");
            }
            if i == 0 {
                trace.add(&mut lines)?;
            } else {
                let us = out.compute.get(rank).ok_or("missing compute duration")?;
                if !us.is_finite() || *us < 0.0 {
                    return Err("invalid stage duration".into());
                }
                trace.stages[rank].times.push((us * 1e3).round() as u64);
            }
        }
        let count = if t.phase == Phase::Decode { t.rows } else { 1 };
        if out.tokens.len() != count || scores.len() != b.vocab * count {
            return Err(format!(
                "incomplete last-stage output: got {} tokens and {} logits",
                out.tokens.len(),
                scores.len()
            ));
        }
        if i == 0 {
            signature = trace.signature();
            if status == "ok" {
                if !control && t.orders.is_some() && trace.hits.len() != expected_orders {
                    status = "unused-graph".into();
                } else if !control
                    && t.kernels
                        .iter()
                        .any(|k| !trace.targets.contains_key(&k.file))
                {
                    status = "unused-kernel".into();
                } else if trace.stages.iter().any(|x| x.graphs == 0 && x.binds == 0) {
                    status = "no-program".into();
                } else if control {
                    if let Some(csig) = control_sig {
                        if csig != signature {
                            return Err("control program changed after candidate".into());
                        }
                    }
                } else if !force {
                    if let Some(prev) = known_sigs.and_then(|k| k.get(&signature)) {
                        status = format!("duplicate-{prev}");
                    }
                }
            }
        } else {
            timings.push(ns);
            readouts.push(fetch);
        }
        if let Some(wrong) = group::verdict(&out.tokens, &scores, expected) {
            status = wrong.into();
        }
        if i == 0 {
            out_tokens = out.tokens;
            out_bits = scores.into_iter().map(f32::to_bits).collect();
        }
        if status != "ok" || (prime && i >= 3 && i % 3 == 0 && plan::steady(&timings)) {
            break;
        }
    }
    let compute_ns = trace
        .stages
        .first()
        .map(|st| {
            let v: Vec<u128> = st.times.iter().map(|&x| u128::from(x)).collect();
            plan::median_ns(&v)
        })
        .unwrap_or(0);
    let mut totals = [0usize; 4];
    for st in &trace.stages {
        totals[0] += st.graphs;
        totals[1] += st.nodes;
        totals[2] += st.moved;
        totals[3] += st.binds;
    }
    let exact = status == "ok" || status.starts_with("duplicate-");
    Ok(ArmOutcome {
        status,
        exact,
        warm_us,
        med_ns: plan::median_ns(&timings),
        compute_ns,
        readout_ns: plan::median_ns(&readouts),
        graphs: totals[0],
        nodes: totals[1],
        moved: totals[2],
        binds: totals[3],
        signature,
        tokens: out_tokens,
        bits: out_bits,
        trace,
    })
}

fn fetch_budget(b: &mut replay::Cluster, op: &str) -> Result<BudgetInfo, String> {
    let replies = b.send(op)?;
    let first = replies.first().ok_or("missing budget reply")?;
    BudgetInfo::parse(first)
}

fn handle_workload(
    s: &mut Session,
    b: &mut replay::Cluster,
    st: &mut LiveState,
    req: &JsonValue,
) -> Result<(JsonValue, bool), String> {
    let (line, samples, control_every, prompt_path) = match build_control_line(req) {
        Ok(v) => v,
        Err(e) => return Ok((refused_json("workload", "workload", "refused", &e, st.budget.code_slots_left), false)),
    };
    let control = Trial::parse(&line)?;
    if control.chain {
        if let Err(e) = &s.chain {
            return Ok((
                refused_json(
                    "workload",
                    "workload",
                    "refused",
                    &format!("cannot chain experts on this load: {e}"),
                    st.budget.code_slots_left,
                ),
                false,
            ));
        }
    }
    let prompt_label = if let Some(path_str) = prompt_path {
        let p = Path::new(&path_str);
        let tok = crate::tokenizer::Tokenizer::from_model_dir(&st.model_dir)
            .map_err(|e| e.to_string())?;
        let raw = match text(p, 16 << 20) {
            Ok(r) => r,
            Err(e) => {
                return Ok((
                    refused_json("workload", "workload", "refused", &e, st.budget.code_slots_left),
                    false,
                ));
            }
        };
        let encoded = tok.encode(&raw, false);
        if encoded.is_empty()
            || encoded
                .iter()
                .any(|&i| i < 0 || i as u64 >= st.vocab_size)
        {
            return Ok((
                refused_json(
                    "workload",
                    "workload",
                    "refused",
                    "empty prompt or out-of-vocabulary token",
                    st.budget.code_slots_left,
                ),
                false,
            ));
        }
        s.tokens = encoded;
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("custom")
            .to_owned()
    } else {
        "session".to_owned()
    };
    if let Err(e) = control.check_input(s.tokens.len(), s.context) {
        return Ok((
            refused_json("workload", "workload", "refused", &e, st.budget.code_slots_left),
            false,
        ));
    }
    let plan_path = s.root.join("live-control.plan");
    let pin = write_atomic(&plan_path, &format!("{line}\n"))?;
    if gate(s, "begin")? == Gate::Yield {
        return Ok((refused_json("workload", "workload", "yielding", "queue requested card", st.budget.code_slots_left), true));
    }
    b.barrier(&format!("live_workload {} {pin}", plan_path.display()))?;
    let fill_start = Instant::now();
    let mut yielded = false;
    let total_tiles = control.prefix.div_ceil(MAX_ROWS);
    let mut done_tiles = 0usize;
    for (i, block) in s.tokens[..control.prefix].chunks(MAX_ROWS).enumerate() {
        if crate::signals::term_requested() || s.root.join("STOP").exists() {
            let _ = gate(s, "end");
            return Err("stop requested during prefix fill".into());
        }
        b.tile(i * MAX_ROWS, block)?;
        done_tiles += 1;
        if done_tiles % PREFIX_FILL_SLICE_TILES == 0 && done_tiles < total_tiles {
            if gate(s, "end")? == Gate::Yield || gate(s, "check")? == Gate::Yield {
                yielded = true;
                break;
            }
            if gate(s, "begin")? == Gate::Yield {
                yielded = true;
                break;
            }
        }
    }
    if yielded {
        return Ok((
            refused_json("workload", "workload", "yielding", "queue requested card during prefix fill", st.budget.code_slots_left),
            true,
        ));
    }
    let fill_us = fill_start.elapsed().as_micros();
    st.last_prefix_fill_us = fill_us;
    st.total_prefix_fill_us = st.total_prefix_fill_us.saturating_add(fill_us);
    b.barrier("live_save")?;
    // Unscored warm-up + graph/kernel capture, then scored control baseline.
    let prime = run_arm(s, b, &control, 0, samples, None, None, None, 0, true, true)?;
    if !prime.exact {
        let _ = gate(s, "end");
        return Err(format!("control warm-up failed ({})", prime.status));
    }
    st.workload_index += 1;
    prime.trace.save(&s.root, st.workload_index)?;
    let graphs_tsv = s.root.join(format!("graphs-{:03}.tsv", st.workload_index));
    let kernels_tsv = s.root.join(format!("kernels-{:03}.tsv", st.workload_index));
    let reference = (prime.tokens, prime.bits);
    let scored = run_arm(
        s,
        b,
        &control,
        0,
        samples,
        Some(&reference),
        None,
        Some(&prime.signature),
        0,
        true,
        false,
    )?;
    if !scored.exact {
        let _ = gate(s, "end");
        return Err(format!("control baseline failed ({})", scored.status));
    }
    st.budget = fetch_budget(b, "live_mark_cmd")?;
    let yield_after = gate(s, "end")? == Gate::Yield;
    st.controls += 1;
    let mut signatures = Signatures::default();
    signatures.insert(prime.signature.clone(), "control".into());
    st.workload = Some(Workload {
        control,
        samples,
        control_every,
        prompt_label,
        expected_tokens: reference.0,
        expected_bits: reference.1,
        control_sig: prime.signature,
        control_med_ns: scored.med_ns,
        control_compute_ns: scored.compute_ns,
        control_drift_pct: 0.0,
        since_control: 0,
        signatures,
        graphs_tsv: graphs_tsv.clone(),
        kernels_tsv: kernels_tsv.clone(),
    });
    let mut reply = st.status_json(s, "ready");
    if let JsonValue::Object(ref mut map) = reply {
        map.push(("cmd".into(), JsonValue::Str("workload".into())));
        map.push(("yield_after".into(), JsonValue::Bool(yield_after)));
    }
    st.append_ledger(&reply);
    event(&format!(
        "live_workload\t{}\t{}\t{}\t{}\t{:.3}",
        st.workload_index,
        phase_str(st.workload.as_ref().unwrap().control.phase),
        st.workload.as_ref().unwrap().control.prefix,
        st.workload.as_ref().unwrap().control.rows,
        scored.med_ns as f64 / 1e6
    ));
    Ok((reply, yield_after))
}

fn handle_control(
    s: &Session,
    b: &mut replay::Cluster,
    st: &mut LiveState,
) -> Result<(JsonValue, bool), String> {
    let Some(w) = st.workload.as_mut() else {
        return Ok((
            refused_json("control", "control", "refused", "set a workload first", st.budget.code_slots_left),
            false,
        ));
    };
    if gate(s, "begin")? == Gate::Yield {
        return Ok((
            refused_json("control", "control", "yielding", "queue requested card", st.budget.code_slots_left),
            true,
        ));
    }
    let reference = (w.expected_tokens.clone(), w.expected_bits.clone());
    let arm = run_arm(
        s,
        b,
        &w.control,
        0,
        w.samples,
        Some(&reference),
        None,
        Some(&w.control_sig),
        0,
        true,
        false,
    )?;
    if !arm.exact {
        let _ = gate(s, "end");
        return Err(format!(
            "control check failed ({}): resident state may be corrupted",
            arm.status
        ));
    }
    let drift = plan::drift_pct(w.control_med_ns, arm.med_ns);
    w.control_med_ns = arm.med_ns;
    w.control_compute_ns = arm.compute_ns;
    w.control_drift_pct = drift;
    w.since_control = 0;
    st.controls += 1;
    st.budget = fetch_budget(b, "live_budget")?;
    let yield_after = gate(s, "end")? == Gate::Yield;
    let reply = JsonValue::Object(vec![
        ("ok".into(), JsonValue::Bool(true)),
        ("cmd".into(), JsonValue::Str("control".into())),
        ("exact".into(), JsonValue::Bool(true)),
        ("status".into(), JsonValue::Str("ok".into())),
        ("control_ms".into(), round3(arm.med_ns as f64 / 1e6)),
        (
            "control_compute_ms".into(),
            round3(arm.compute_ns as f64 / 1e6),
        ),
        ("drift_pct".into(), round3(drift)),
        ("unstable".into(), JsonValue::Bool(drift > DRIFT_LIMIT_PCT)),
        ("session_alive".into(), JsonValue::Bool(true)),
        ("yield_after".into(), JsonValue::Bool(yield_after)),
        (
            "code_slots_left".into(),
            JsonValue::Int(st.budget.code_slots_left as i64),
        ),
    ]);
    st.append_ledger(&reply);
    Ok((reply, yield_after))
}

fn handle_try(
    s: &Session,
    b: &mut replay::Cluster,
    st: &mut LiveState,
    req: &JsonValue,
) -> Result<(JsonValue, bool), String> {
    let Some(w) = st.workload.as_mut() else {
        let reply = refused_json("try", "try", "refused", "set a workload first", st.budget.code_slots_left);
        st.append_ledger(&reply);
        return Ok((reply, false));
    };
    let parsed = match parse_try_request(req, w) {
        Ok(p) => p,
        Err(e) => {
            let id = req.get("id").and_then(JsonValue::as_str).unwrap_or("try");
            let reply = refused_json("try", id, "refused", &e, st.budget.code_slots_left);
            st.append_ledger(&reply);
            return Ok((reply, false));
        }
    };
    if parsed.trial.chain {
        if let Err(e) = &s.chain {
            let reply = refused_json(
                "try",
                &parsed.id,
                "refused",
                &format!("cannot chain experts on this load: {e}"),
                st.budget.code_slots_left,
            );
            st.append_ledger(&reply);
            return Ok((reply, false));
        }
    }
    let req_path = s.root.join("live-try.req");
    let pin = write_atomic(&req_path, &parsed.staging_body)?;
    let prep_replies = b.send(&format!("live_prepare {} {pin}", req_path.display()))?;
    if let Some(msg) = prep_replies
        .iter()
        .find_map(|r| r.strip_prefix("refused\t"))
    {
        let status = if msg.starts_with("code-budget-full") {
            "code-budget-full"
        } else {
            "refused"
        };
        let reply = refused_json("try", &parsed.id, status, msg, st.budget.code_slots_left);
        st.append_ledger(&reply);
        return Ok((reply, false));
    }
    if gate(s, "begin")? == Gate::Yield {
        return Ok((
            refused_json("try", &parsed.id, "yielding", "queue requested card", st.budget.code_slots_left),
            true,
        ));
    }
    let wall_start = Instant::now();
    let reference = (w.expected_tokens.clone(), w.expected_bits.clone());
    let arm = run_arm(
        s,
        b,
        &parsed.trial,
        1,
        parsed.samples,
        Some(&reference),
        Some(&w.signatures),
        None,
        parsed.expected_orders,
        parsed.force,
        false,
    )?;
    st.seq += 1;
    st.tries += 1;
    let mut delta = 0.0;
    let mut compute_delta = 0.0;
    let mut control_verified_after_wrong = false;
    let mut ran_control = false;
    let mut drift = w.control_drift_pct;
    let mut unstable = false;
    if arm.status == "ok" {
        st.exact_tries += 1;
        w.signatures.insert(arm.signature.clone(), parsed.id.clone());
        delta = plan::delta_pct(w.control_med_ns, arm.med_ns);
        compute_delta = plan::delta_pct(w.control_compute_ns, arm.compute_ns);
        w.since_control += 1;
    }
    let need_control = parsed.force_control
        || w.since_control >= w.control_every
        || (arm.status == "ok" && (delta > LEADER_CHECK_PCT || compute_delta > LEADER_CHECK_PCT));
    let wrong_output = !arm.exact && !matches!(arm.status.as_str(), "unused-kernel" | "unused-graph" | "no-program");
    if wrong_output && !need_control {
        // Restore saved state and immediately verify control still reproduces bit-exact output.
        let check = run_arm(
            s,
            b,
            &w.control,
            0,
            1,
            Some(&reference),
            None,
            Some(&w.control_sig),
            0,
            true,
            false,
        )?;
        if !check.exact {
            let _ = gate(s, "end");
            return Err(format!(
                "control check after wrong candidate '{}' failed ({}): resident state corrupted",
                parsed.id, check.status
            ));
        }
        control_verified_after_wrong = true;
    }
    let mut paired_control_ns = w.control_med_ns;
    let mut paired_compute_ns = w.control_compute_ns;
    if need_control {
        let ctrl = run_arm(
            s,
            b,
            &w.control,
            0,
            w.samples,
            Some(&reference),
            None,
            Some(&w.control_sig),
            0,
            true,
            false,
        )?;
        if !ctrl.exact {
            let _ = gate(s, "end");
            return Err(format!(
                "periodic control check failed ({}): resident state corrupted",
                ctrl.status
            ));
        }
        if wrong_output {
            control_verified_after_wrong = true;
        }
        drift = plan::drift_pct(w.control_med_ns, ctrl.med_ns);
        unstable = drift > DRIFT_LIMIT_PCT;
        paired_control_ns = (w.control_med_ns + ctrl.med_ns) / 2;
        paired_compute_ns = (w.control_compute_ns + ctrl.compute_ns) / 2;
        if arm.status == "ok" {
            delta = plan::delta_pct(paired_control_ns, arm.med_ns);
            compute_delta = plan::delta_pct(paired_compute_ns, arm.compute_ns);
        }
        w.control_med_ns = ctrl.med_ns;
        w.control_compute_ns = ctrl.compute_ns;
        w.control_drift_pct = drift;
        w.since_control = 0;
        st.controls += 1;
        ran_control = true;
    }
    let w_phase = phase_str(w.control.phase);
    let w_prefix = w.control.prefix;
    let w_rows = w.control.rows;
    let w_ctrl_ms = w.control_med_ns;
    st.budget = fetch_budget(b, "live_budget")?;
    let yield_after = gate(s, "end")? == Gate::Yield;
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let reply = JsonValue::Object(vec![
        ("ok".into(), JsonValue::Bool(true)),
        ("cmd".into(), JsonValue::Str("try".into())),
        ("seq".into(), JsonValue::Int(st.seq as i64)),
        ("id".into(), JsonValue::Str(parsed.id.clone())),
        ("change".into(), JsonValue::Str(parsed.change.clone())),
        ("phase".into(), JsonValue::Str(w_phase.into())),
        ("prefix".into(), JsonValue::Int(w_prefix as i64)),
        ("rows".into(), JsonValue::Int(w_rows as i64)),
        ("status".into(), JsonValue::Str(arm.status.clone())),
        ("exact".into(), JsonValue::Bool(arm.exact)),
        ("med_ms".into(), round3(arm.med_ns as f64 / 1e6)),
        ("compute_ms".into(), round3(arm.compute_ns as f64 / 1e6)),
        ("warm_ms".into(), round3(arm.warm_us as f64 / 1e3)),
        ("readout_ms".into(), round3(arm.readout_ns as f64 / 1e6)),
        ("wall_ms".into(), round3(wall_ms)),
        (
            "control_ms".into(),
            round3(paired_control_ns as f64 / 1e6),
        ),
        (
            "control_compute_ms".into(),
            round3(paired_compute_ns as f64 / 1e6),
        ),
        ("delta_pct".into(), round3(delta)),
        ("compute_delta_pct".into(), round3(compute_delta)),
        ("control_checked".into(), JsonValue::Bool(ran_control)),
        (
            "control_verified_after_wrong".into(),
            JsonValue::Bool(control_verified_after_wrong),
        ),
        ("drift_pct".into(), round3(drift)),
        ("unstable".into(), JsonValue::Bool(unstable)),
        ("graphs".into(), JsonValue::Int(arm.graphs as i64)),
        ("nodes".into(), JsonValue::Int(arm.nodes as i64)),
        ("moved".into(), JsonValue::Int(arm.moved as i64)),
        ("binds".into(), JsonValue::Int(arm.binds as i64)),
        ("signature".into(), JsonValue::Str(arm.signature)),
        ("session_alive".into(), JsonValue::Bool(true)),
        ("yield_after".into(), JsonValue::Bool(yield_after)),
        (
            "code_slots_left".into(),
            JsonValue::Int(st.budget.code_slots_left as i64),
        ),
        (
            "effective_tries_per_hour".into(),
            round2(st.effective_tries_per_hour()),
        ),
    ]);
    st.append_ledger(&reply);
    event(&format!(
        "live_try\t{}\t{}\t{}\t{:.3}\t{:.3}\t{:.2}",
        st.seq,
        parsed.id,
        arm.status,
        arm.med_ns as f64 / 1e6,
        w_ctrl_ms as f64 / 1e6,
        delta
    ));
    Ok((reply, yield_after))
}

fn read_line_json(stream: &mut UnixStream) -> Result<JsonValue, String> {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| format!("socket timeout: {e}"))?;
    let mut reader = BufReader::new(stream);
    let mut buf = Vec::new();
    let mut line = String::new();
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
    line.push_str(std::str::from_utf8(&buf).map_err(|_| "request is not valid UTF-8")?);
    parse_json(line.trim()).map_err(|e| e.to_string())
}

fn write_line_json(stream: &mut UnixStream, value: &JsonValue) {
    let mut line = value.dump();
    line.push('\n');
    let _ = stream.write_all(line.as_bytes()).and_then(|()| stream.flush());
}

pub(super) fn run(args: &[String]) -> Result<(), String> {
    let [_, root, model, kernels, prompt, pci, sock, ledger, hook, coefficients] = args else {
        return Err("usage: rapid-stage live DIR MODEL KERNELS PROMPT PCI SOCK LEDGER QUEUE_HOOK H6".into());
    };
    if std::env::var("GAUDI_CARD_OWNER")
        .unwrap_or_default()
        .is_empty()
    {
        return Err("no queued grant. Use tools/rapid live start".into());
    }
    let (model_path, kernels_path) = (Path::new(model), Path::new(kernels));
    let spec = NemoChonkSpec::from_dir(model_path).map_err(|e| e.to_string())?;
    let reports = g2cf_exec::runtime::dag_report_preflight().is_ok();
    let rapid_formats = resolve_rapid_formats(
        &spec,
        Path::new(root),
        kernels_path,
        1,
        reports,
        true,
    )?;
    let (formats, settings) = (rapid_formats.formats, rapid_formats.settings);
    let spec = spec.with_scan(&formats, true)?;
    check_kernels(kernels_path)?;
    let mut s = Session::read(Path::new(root), Path::new(prompt), model_path, &spec)?;
    s.index = rapid_formats.index;
    s.bf16_join = rapid_formats.bf16_join;
    if s.rounds != 0 || s.cards != 1 {
        return Err("live mode requires rounds=0 and cards=1 in session file".into());
    }
    s.deadline = u64::MAX; // Rolling live lease controlled by queue hook (exit 75), TERM, and idle cutoff.
    s.queue = PathBuf::from(hook);
    if gate(&s, "check")? == Gate::Yield {
        event("closing\tyield");
        println!("RAPID\tclosed");
        return Ok(());
    }
    let pcis = parse_pci_list(pci)?;
    group::check_cards(1, &pcis.iter().map(|p| p.canonical()).collect::<Vec<_>>())?;
    let resolved = resolve_pci_cards(&pcis)?;
    let actual: Vec<String> = resolved.iter().map(|p| p.pci.canonical()).collect();
    let dram = resolved[0]
        .probe_hw()
        .map(|p| p.dram_size_bytes)
        .filter(|&x| x > 0)
        .ok_or("HBM probe failed")?;
    let budgets = vec![CardBudget::from_dram_bytes(
        resolved[0].pci.clone(),
        dram,
        false,
    )];
    let (expected, room) = preflight(&spec, &formats, &s, budgets)?;
    s.chain = room;
    let launch = LiveClusterLaunch {
        model_dir: model_path.into(),
        kernels_dir: kernels_path.into(),
        h6_bytes: read_limit(Path::new(coefficients), 16 << 20)?,
        raw_pcis: pci.clone(),
        max_ctx: s.context,
        lanes: 1,
        max_step_rows: STEP_ROWS,
        tile_rows: MAX_ROWS as u32,
        include_mtp: false,
        verify_transport: false,
        transport_kind: TransportKind::SingleCard,
        allow_network_firmware: false,
        tap_cfg: None,
        live_tag_prefix: std::env::var("GAUDI_LIVE_TAG").map_err(|_| "no group grant tag")?,
        kv_format: Some(s.kv),
        indexer_format: s.index,
        vision_max_patches: 0,
        settings,
        wide_profile: None,
    };
    let clock = Instant::now();
    let root_canon = s.root.canonicalize().map_err(|e| e.to_string())?;
    let (cluster, _) = s.attempt(|sess| {
        let r = root_canon.to_str().ok_or("non-UTF8 bundle path")?.to_owned();
        HANDED.set(Some((r, sess.reserve.unwrap_or(u64::MAX))));
        live_worker::spawn_with_readers(&launch, &spec, None, None, None)
    })?;
    let mut b = replay::Cluster::new(cluster, spec.vocab_size as usize);
    let sock_path = PathBuf::from(sock);
    let ready_path = s.root.join("ready.json");
    let result: Result<&'static str, String> = std::panic::catch_unwind(
        std::panic::AssertUnwindSafe(|| {
            s.settings = b.verify(&actual, &expected, clock)?;
            let load_us = clock.elapsed().as_micros();
            let budget = fetch_budget(&mut b, "live_budget")?;
            let (listener, mut guard) = SocketGuard::bind(&sock_path)?;
            fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))
                .map_err(|e| format!("chmod {}: {e}", sock_path.display()))?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("nonblocking {}: {e}", sock_path.display()))?;
            let mut st = LiveState {
                started: Instant::now(),
                load_us,
                total_prefix_fill_us: 0,
                last_prefix_fill_us: 0,
                seq: 0,
                tries: 0,
                exact_tries: 0,
                controls: 0,
                workload_index: 0,
                workload: None,
                budget,
                ledger: PathBuf::from(ledger),
                model_dir: model_path.to_path_buf(),
                vocab_size: spec.vocab_size as u64,
                formats: resolved_format_summary(
                    &formats,
                    spec.vocab_size,
                    s.kv,
                    spec.default_state_opts(s.context, 1)
                        .with_cache_formats(Some(s.kv), s.index)
                        .indexer_format,
                    s.bf16_join,
                ),
            };
            b.barrier("wait")?;
            let ready = st.status_json(&s, "ready");
            write_atomic(&ready_path, &format!("{}\n", ready.dump()))?;
            guard.arm_ready(ready_path.clone());
            st.append_ledger(&ready);
            event(&format!("live_ready\t{}", sock_path.display()));
            let mut last_activity = Instant::now();
            let mut last_check = Instant::now();
            let mut last_telemetry = Instant::now();
            loop {
                if crate::signals::term_requested() || s.root.join("STOP").exists() {
                    return Ok("stop");
                }
                if s.root.join("DONE").exists() {
                    return Ok("finish");
                }
                if last_activity.elapsed().as_secs() >= s.wait {
                    return Ok("idle");
                }
                if last_check.elapsed() >= Duration::from_secs(1) {
                    last_check = Instant::now();
                    if gate(&s, "check")? == Gate::Yield {
                        return Ok("yield");
                    }
                }
                if last_telemetry.elapsed() >= Duration::from_secs(IDLE_TELEMETRY_SECS) {
                    last_telemetry = Instant::now();
                    b.barrier("wait")?;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let req = match read_line_json(&mut stream) {
                            Ok(v) => v,
                            Err(e) => {
                                write_line_json(
                                    &mut stream,
                                    &refused_json("request", "request", "refused", &e, st.budget.code_slots_left),
                                );
                                continue;
                            }
                        };
                        let cmd = req.get("cmd").and_then(JsonValue::as_str).unwrap_or("");
                        match cmd {
                            "status" => {
                                let reply = st.status_json(&s, "ready");
                                write_line_json(&mut stream, &reply);
                            }
                            "stop" => {
                                let reply = JsonValue::Object(vec![
                                    ("ok".into(), JsonValue::Bool(true)),
                                    ("cmd".into(), JsonValue::Str("stop".into())),
                                    ("status".into(), JsonValue::Str("stopping".into())),
                                ]);
                                write_line_json(&mut stream, &reply);
                                return Ok("stop");
                            }
                            "workload" => {
                                last_activity = Instant::now();
                                let (reply, yield_after) =
                                    handle_workload(&mut s, &mut b, &mut st, &req)?;
                                write_line_json(&mut stream, &reply);
                                b.barrier("wait")?;
                                last_telemetry = Instant::now();
                                if yield_after {
                                    return Ok("yield");
                                }
                            }
                            "control" => {
                                last_activity = Instant::now();
                                let (reply, yield_after) = handle_control(&s, &mut b, &mut st)?;
                                write_line_json(&mut stream, &reply);
                                b.barrier("wait")?;
                                last_telemetry = Instant::now();
                                if yield_after {
                                    return Ok("yield");
                                }
                            }
                            "try" => {
                                last_activity = Instant::now();
                                let (reply, yield_after) =
                                    handle_try(&s, &mut b, &mut st, &req)?;
                                write_line_json(&mut stream, &reply);
                                b.barrier("wait")?;
                                last_telemetry = Instant::now();
                                if yield_after {
                                    return Ok("yield");
                                }
                            }
                            other => {
                                write_line_json(
                                    &mut stream,
                                    &refused_json(
                                        "request",
                                        "request",
                                        "refused",
                                        &format!("unknown live command {other:?}"),
                                        st.budget.code_slots_left,
                                    ),
                                );
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    Err(e) => return Err(format!("accept {}: {e}", sock_path.display())),
                }
            }
        }),
    )
    .unwrap_or_else(|_| Err("panic during live session".into()));
    let why = match &result {
        Ok(why) => *why,
        Err(_) if crate::signals::term_requested() || s.root.join("STOP").exists() => "stop",
        Err(_) => "error",
    };
    event(&format!("closing\t{why}"));
    if result.is_err() {
        b.cards.abort_rings();
    }
    let close = b.cards.close_all();
    match (result, close) {
        (Ok(_), Ok(())) => {
            println!("RAPID\tclosed");
            Ok(())
        }
        (Err(e), Ok(())) => {
            event("drained");
            Err(e)
        }
        (Err(e), Err(close)) => Err(format!("{e}. Drain also failed: {close}")),
        (Ok(_), Err(e)) => Err(format!("drain failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_workload_and_try_json_parsing() {
        let req = parse_json(
            r#"{"cmd":"workload","phase":"prefill","prefix":245760,"rows":1024,"samples":3,"control_every":5}"#,
        )
        .unwrap();
        let (line, samples, every, prompt) = build_control_line(&req).unwrap();
        assert_eq!((samples, every, prompt), (3, 5, None));
        let control = Trial::parse(&line).unwrap();
        assert_eq!((control.phase, control.prefix, control.rows, control.tile), (Phase::Prefill, 245_760, 1024, 1024));

        let bad_decode = parse_json(r#"{"cmd":"workload","phase":"decode","chain":true}"#).unwrap();
        assert!(build_control_line(&bad_decode).is_err());

        let w = Workload {
            control,
            samples: 3,
            control_every: 5,
            prompt_label: "stream".into(),
            expected_tokens: vec![1],
            expected_bits: vec![0],
            control_sig: "abc".into(),
            control_med_ns: 250_000_000,
            control_compute_ns: 248_000_000,
            control_drift_pct: 0.0,
            since_control: 0,
            signatures: Signatures::default(),
            graphs_tsv: PathBuf::from("graphs-001.tsv"),
            kernels_tsv: PathBuf::from("kernels-001.tsv"),
        };
        let try_req = parse_json(
            r#"{"cmd":"try","id":"cand-1","priority":{"matrix":128,"depth":1},"force":true}"#,
        )
        .unwrap();
        let parsed = parse_try_request(&try_req, &w).unwrap();
        assert_eq!(parsed.id, "cand-1");
        assert!(parsed.force);
        assert_eq!(parsed.trial.weights.0[0], 128);
        assert_eq!(parsed.trial.weights.0[1], 1);

        let reserved = parse_json(r#"{"cmd":"try","id":"control"}"#).unwrap();
        assert!(parse_try_request(&reserved, &w).is_err());
    }

    #[test]
    fn signature_cache_and_effective_rate_are_bounded() {
        let mut sigs = Signatures::default();
        for i in 0..(MAX_SIGNATURES + 25) {
            sigs.insert(format!("sig-{i}"), format!("id-{i}"));
        }
        assert_eq!(sigs.map.len(), MAX_SIGNATURES);
        assert!(sigs.get("sig-0").is_none());
        assert_eq!(
            sigs.get(&format!("sig-{}", MAX_SIGNATURES + 24)),
            Some(format!("id-{}", MAX_SIGNATURES + 24).as_str())
        );
        // 100 tries across 54s load + 100s prefix fill + 300s tries = 454s -> ~793 tries/hr.
        let rate = effective_rate(100, 54.0 + 100.0 + 300.0);
        assert!((rate - 792.95).abs() < 0.2);
        assert_eq!(effective_rate(0, 100.0), 0.0);
    }

    #[test]
    fn budget_parser_handles_valid_and_invalid_replies() {
        let b = BudgetInfo::parse("30000 32768 4000 1673 1048576").unwrap();
        assert_eq!(
            (
                b.free_pages,
                b.total_pages,
                b.control_cmd_pages,
                b.code_slots_left,
                b.host_bytes
            ),
            (30000, 32768, 4000, 1673, 1048576)
        );
        assert!(BudgetInfo::parse("30000 32768").is_err());
    }

    #[test]
    fn socket_guard_does_not_unlink_preexisting_path_on_bind_failure() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-rapid-sockguard-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("live.sock");
        let ready = dir.join("ready.json");
        fs::write(&sock, "keep-me").unwrap();
        assert!(SocketGuard::bind(&sock).is_err());
        assert_eq!(fs::read_to_string(&sock).unwrap(), "keep-me");
        fs::remove_file(&sock).unwrap();

        {
            let (_listener, mut guard) = SocketGuard::bind(&sock).unwrap();
            assert!(sock.exists());
            fs::write(&ready, "{}\n").unwrap();
            guard.arm_ready(ready.clone());
        }
        assert!(!sock.exists());
        assert!(!ready.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refused_json_tags_command_for_budget_and_local_refusals() {
        let rep = refused_json("try", "k1", "code-budget-full", "pool full", 0);
        assert_eq!(rep.get("ok").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(rep.get("cmd").and_then(JsonValue::as_str), Some("try"));
        assert_eq!(rep.get("id").and_then(JsonValue::as_str), Some("k1"));
        assert_eq!(rep.get("status").and_then(JsonValue::as_str), Some("code-budget-full"));
        assert_eq!(rep.get("code_slots_left").and_then(JsonValue::as_i64), Some(0));
    }
}

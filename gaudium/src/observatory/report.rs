//! An on-demand reduction over the public wire records. No card access,
//! reader state on the producer, per-layer runtime estimates or raw text.
use super::{valid_run, SCHEMA};
use crate::json::{parse_json, JsonValue as Value};
use std::{collections::BTreeMap, fmt::Write as _, io::Read};

pub(super) const REPORT: &str = "gaudium.observatory.report.v1";
const MAX_FRAMES: usize = 4096;
/// Widest step of any engine, with room.
const MAX_ROWS: u64 = 64;
const MAX_FILE: u64 = 32 << 20;
type Result<T> = std::result::Result<T, &'static str>;

fn text<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v.get(field)
        .and_then(Value::as_str)
        .ok_or("Missing capture label")
}

fn number(v: &Value, field: &str) -> Result<u64> {
    // Bound the window aggregates as well as rejecting fractional IDs.
    match v.get(field) {
        Some(Value::Int(n)) if (0..1 << 48).contains(n) => Ok(*n as u64),
        _ => Err("Invalid capture counter"),
    }
}

// Optional for captures taken before host phase timing. The remainder
// contains dispatch overhead, delivery and any unmeasured work or waits.
#[derive(Clone, Copy, Default)]
struct Host {
    prepare: u64,
    upload: u64,
    readout: u64,
}

impl Host {
    fn parse(v: &Value) -> Result<Self> {
        Ok(Self {
            prepare: number(v, "prepare_us")?,
            upload: number(v, "upload_us")?,
            readout: number(v, "readout_us")?,
        })
    }

    fn json(self, outside: Option<u64>) -> String {
        let rest = outside.and_then(|n| n.checked_sub(self.prepare + self.upload + self.readout));
        format!(
            r#"{{"prepare":{},"upload":{},"readout":{},"remaining":{}}}"#,
            self.prepare,
            self.upload,
            self.readout,
            optional(rest)
        )
    }
}

struct Step {
    id: u64,
    rows: u64,
    committed: u64,
    wall: u64,
    target: u64,
    draft: u64,
    read: u64,
    host: Option<Host>,
}

impl Step {
    fn outside(&self) -> Option<u64> {
        self.wall.checked_sub(self.target + self.draft)
    }
    fn json(&self) -> String {
        format!(
            r#"{{"step":{},"rows":{},"committed":{},"wall_us":{},"target_us":{},"draft_us":{},"outside_us":{},"host_us":{}}}"#,
            self.id,
            self.rows,
            self.committed,
            self.wall,
            self.target,
            self.draft,
            optional(self.outside()),
            optional(self.host.map(|h| h.json(self.outside())))
        )
    }
}

fn optional<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "null".to_owned(), |n| n.to_string())
}

fn ratio(n: u64, d: u64) -> String {
    if d == 0 {
        "null".into()
    } else {
        format!("{:.4}", n as f64 / d as f64)
    }
}

fn percentile(mut v: Vec<u64>, pct: usize) -> String {
    v.sort_unstable();
    optional((!v.is_empty()).then(|| v[(v.len() * pct).div_ceil(100) - 1]))
}

struct ExpertLayer {
    counts: Vec<u16>,
    previous: Option<(u64, Vec<u16>)>,
    reused: u64,
    comparisons: u64,
}

impl ExpertLayer {
    fn new(experts: usize) -> Self {
        Self {
            counts: vec![0; experts],
            previous: None,
            reused: 0,
            comparisons: 0,
        }
    }
    fn add(&mut self, step: u64, experts: usize, expected_k: Option<usize>, row: &[Value]) -> Result<usize> {
        if row.is_empty() || row.len() > experts || expected_k.is_some_and(|k| row.len() != k) {
            return Err("Invalid expert count");
        }
        let mut ids = Vec::with_capacity(row.len());
        for n in row {
            let id = match n {
                Value::Int(id) if *id >= 0 && (*id as usize) < experts => *id as u16,
                _ => return Err("Invalid expert ID"),
            };
            if ids.contains(&id) {
                return Err("Duplicate expert ID");
            }
            ids.push(id);
            self.counts[usize::from(id)] += 1;
        }
        if let Some((prev, before)) = &self.previous {
            if prev + 1 == step {
                self.reused += ids.iter().filter(|id| before.contains(id)).count() as u64;
                self.comparisons += ids.len() as u64;
            }
        }
        let k = ids.len();
        self.previous = Some((step, ids));
        Ok(k)
    }
}

#[derive(Default)]
struct Peaks {
    committed: u64,
    proposed: u64,
    nonfinite: u64,
    nonfinite_proposed: u64,
    peak: Option<(u16, u64, usize, usize)>,
}

impl Peaks {
    fn add(&mut self, step: &Step, sampled_rows: u64, layer: usize, row: &[Value]) -> Result<()> {
        if row.len() as u64 != sampled_rows {
            return Err("Invalid dense row count");
        }
        for (i, n) in row.iter().enumerate() {
            let Value::Int(0..=32767) = n else {
                return Err("Invalid BF16 magnitude");
            };
            let bits = n.as_u64().unwrap() as u16;
            if (i as u64) < step.committed {
                self.committed += 1;
                if bits >= 0x7f80 {
                    self.nonfinite += 1;
                } else if self.peak.is_none_or(|(v, ..)| bits > v) {
                    self.peak = Some((bits, step.id, layer, i));
                }
            } else {
                self.proposed += 1;
                self.nonfinite_proposed += u64::from(bits >= 0x7f80);
            }
        }
        Ok(())
    }
    fn json(&self) -> String {
        let peak = self.peak.map_or_else(
            || "null".to_owned(),
            |(bits, step, layer, row)| {
                let magnitude = f32::from_bits(u32::from(bits) << 16);
                format!(
                    r#"{{"step":{step},"layer":{layer},"row":{row},"magnitude":{magnitude:?}}}"#
                )
            },
        );
        format!(
            r#""activation":{{"channels":16,"committed_samples":{},"uncommitted_samples":{},"nonfinite_committed":{},"nonfinite_uncommitted":{},"largest_finite_committed":{peak}}}"#,
            self.committed, self.proposed, self.nonfinite, self.nonfinite_proposed
        )
    }
}

#[derive(Default)]
struct Run {
    model: String,
    precision: String,
    layers: u64,
    /// Which lane of how many it ran on, of a load with several.
    lane: Option<[u64; 2]>,
    routed: Option<bool>,
    experts: Option<usize>,
    top_k: Option<usize>,
    cells_steps: u64,
    prompt: u64,
    reused: u64,
    ttft: u64,
    prefill: bool,
    last: Option<u64>,
    elapsed: u64,
    dropped: u64,
    missing: u64,
    steps: Vec<Step>,
    status: BTreeMap<String, u64>,
    routes: BTreeMap<usize, ExpertLayer>,
    peaks: Peaks,
}

impl Run {
    fn add(&mut self, v: &Value, layer: Option<usize>) -> Result<()> {
        let model = text(v, "model")?;
        let precision = text(v, "precision")?;
        let sample = text(v, "sample")?;
        let layers = number(v, "layers")?;
        let prompt = number(v, "prompt")?;
        let ttft = number(v, "ttft_us")?;
        let elapsed = number(v, "elapsed_us")?;
        let id = number(v, "step")?;
        let dropped = number(v, "dropped")?;
        let reused = number(v, "reused")?;
        let lane = match v.get("lanes") {
            Some(_) => Some([number(v, "lane")?, number(v, "lanes")?]),
            None => None,
        };
        if text(v, "schema")? != SCHEMA
            || text(v, "backend")? != "direct"
            || number(v, "arc")? != 49
            || !matches!(precision, "FP8" | "FP8-WO-BF16" | "HYBRID-MOE-FP8" | "BF16" | "LBF16")
            || model.is_empty()
            || !(1..=64).contains(&layers)
            || layer.is_some_and(|n| n >= layers as usize)
            || lane.is_some_and(|[lane, lanes]| lane >= lanes)
            || prompt == 0
            || reused > prompt
            || elapsed < ttft
            || elapsed < self.elapsed
            || dropped < self.dropped
            || !matches!(
                sample,
                "prefill" | "ok" | "idle" | "late" | "busy" | "fault" | "invalid"
            )
            || text(v, "phase")? != if id == 0 { "prefill" } else { "decode" }
            || (id == 0) != (sample == "prefill")
        {
            return Err("Invalid Direct observation or layer");
        }
        if let Some(prev) = self.last {
            if id <= prev
                || model != self.model
                || precision != self.precision
                || layers != self.layers
                || lane != self.lane
                || prompt != self.prompt
                || ttft != self.ttft
            {
                return Err("Mixed or out-of-order observations");
            }
            self.missing += id - prev - 1;
        } else {
            self.model = model.into();
            self.precision = precision.into();
            self.layers = layers;
            self.lane = lane;
            self.prompt = prompt;
            self.ttft = ttft;
            self.prefill = id == 0;
        }
        self.last = Some(id);
        self.elapsed = elapsed;
        self.dropped = dropped;
        self.reused = reused;
        number(v, "position")?;
        number(v, "arc_ticks")?;
        let submit = |name| {
            let section = v.get(name).ok_or("Missing submission report")?;
            for key in [
                "runs",
                "doorbell_ns",
                "increments",
                "patched",
                "skipped",
                "passthrough",
            ] {
                number(section, key)?;
            }
            number(section, "submit_us")
        };
        let step = Step {
            id,
            rows: number(v, "rows")?,
            committed: number(v, "committed")?,
            wall: number(v, "wall_us")?,
            target: submit("target")?,
            draft: submit("draft")?,
            read: number(v, "sample_us")?,
            host: v.get("host").map(Host::parse).transpose()?,
        };
        // traces of before the frames named the kind are told apart by their samples
        let kind = match v.get("kind").map(|k| k.as_str()) {
            None => None,
            Some(Some("routed")) => Some(true),
            Some(Some("dense")) => Some(false),
            Some(_) => return Err("Unknown observation kind"),
        };
        if kind.is_some() && self.routed.is_some() && kind != self.routed {
            return Err("Mixed or out-of-order observations");
        }
        self.routed = kind.or(self.routed);
        let has_routes = v.get("routes").is_some();
        let has_peaks = v.get("bf16_peaks").is_some();
        let has_cells = v.get("cells").is_some();
        let routed = if sample == "ok" {
            let inferred = if has_routes {
                true
            } else if has_peaks {
                false
            } else {
                return Err("Inconsistent sample payload");
            };
            if let Some(prev) = self.routed {
                if prev != inferred {
                    return Err("Inconsistent sample payload");
                }
            } else {
                self.routed = Some(inferred);
            }
            if inferred && has_cells {
                return Err("Inconsistent sample payload");
            }
            inferred
        } else {
            if has_routes || has_peaks || has_cells {
                return Err("Inconsistent sample payload");
            }
            self.routed.unwrap_or(false)
        };
        if let Some(_) = v.get("experts") {
            let n = number(v, "experts")? as usize;
            if !(1..=4096).contains(&n) || !routed || self.experts.is_some_and(|e| e != n) {
                return Err("Invalid expert count");
            }
            self.experts = Some(n);
        }
        if step.committed == 0
            || step.wall > elapsed
            || (id == 0 && step.committed != 1)
            || id != 0
                && (step.committed > step.rows
                    || !(1..=MAX_ROWS).contains(&step.rows))
        {
            return Err("Invalid step bounds");
        }
        if id == 0 {
            return Ok(());
        }
        *self.status.entry(sample.into()).or_default() += 1;
        if sample == "ok" {
            if routed {
                let experts = self.experts.unwrap_or(256);
                let m = v
                    .get("routes")
                    .and_then(Value::as_array)
                    .filter(|m| m.len() == layers as usize)
                    .ok_or("Missing layer data")?;
                for (i, r) in m.iter().enumerate() {
                    let row = r.as_array().ok_or("Invalid observation row")?;
                    let k = self
                        .routes
                        .entry(i)
                        .or_insert_with(|| ExpertLayer::new(experts))
                        .add(id, experts, self.top_k, row)?;
                    self.top_k = Some(k);
                }
            }
            if has_peaks {
                if number(v, "channels")? != 16 {
                    return Err("Invalid sample width");
                }
                let sampled_rows = match v.get("sampled_rows") {
                    Some(_) => {
                        let sr = number(v, "sampled_rows")?;
                        if sr == 0 || sr > step.rows {
                            return Err("Invalid dense row count");
                        }
                        sr
                    }
                    None => step.rows,
                };
                let m = v
                    .get("bf16_peaks")
                    .and_then(Value::as_array)
                    .filter(|m| m.len() == layers as usize)
                    .ok_or("Missing layer data")?;
                for (i, r) in m.iter().enumerate() {
                    let row = r.as_array().ok_or("Invalid observation row")?;
                    if layer.is_none_or(|n| i == n) {
                        self.peaks.add(&step, sampled_rows, i, row)?;
                    } else {
                        Peaks::default().add(&step, sampled_rows, i, row)?;
                    }
                }
            }
            if let Some(cells) = v.get("cells") {
                let count = number(cells, "count")? as usize;
                let hidden = number(cells, "hidden")? as usize;
                let row = number(cells, "row")?;
                if !(1..=256).contains(&count)
                    || hidden < count
                    || hidden > 65536
                    || row >= step.committed
                    || text(cells, "encoding")? != "bf16-u8-v1"
                {
                    return Err("Invalid dense cells payload");
                }
                let raw = crate::base64::decode(text(cells, "data")?)
                    .ok_or("Invalid dense cells base64")?;
                if raw.len() != layers as usize * count {
                    return Err("Invalid dense cells length");
                }
                self.cells_steps += 1;
            }
        }
        self.steps.push(step);
        Ok(())
    }
}

impl Run {
    fn expert_json(&self, selected: Option<usize>) -> String {
        let (mut reused, mut comparisons) = (0, 0);
        let mut hot = vec![];
        let mut distinct = 0;
        for (&i, layer) in &self.routes {
            if selected.is_some_and(|n| n != i) {
                continue;
            }
            reused += layer.reused;
            comparisons += layer.comparisons;
            for (id, &hits) in layer.counts.iter().enumerate() {
                if hits != 0 {
                    distinct += 1;
                    hot.push((std::cmp::Reverse(hits), i, id));
                }
            }
        }
        hot.sort_unstable();
        let top = hot
            .iter()
            .take(8)
            .map(|(std::cmp::Reverse(n), i, id)| {
                format!(r#"{{"layer":{i},"expert":{id},"steps":{n}}}"#)
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut s = format!(
            r#""routing":{{"distinct_layer_experts":{distinct},"consecutive_slots":{comparisons},"reuse_fraction":{},"most_frequent":[{top}]"#,
            ratio(reused, comparisons)
        );
        if let Some(row) = selected.and_then(|l| self.routes.get(&l)) {
            write!(s, r#","counts_by_expert":{:?}"#, row.counts).unwrap();
        }
        s.push('}');
        s
    }

    fn json(mut self, id: &str, layer: Option<usize>) -> String {
        let decode = self.steps.len() as u64;
        let first = self.steps.first().map(|s| s.id);
        let total = |field: fn(&Step) -> u64| self.steps.iter().map(field).sum::<u64>();
        let (tokens, rows) = (total(|s| s.committed), total(|s| s.rows));
        let (wall, target, draft) = (total(|s| s.wall), total(|s| s.target), total(|s| s.draft));
        let outside: Option<u64> = self.steps.iter().map(Step::outside).sum();
        let host = self
            .steps
            .iter()
            .try_fold(Host::default(), |mut sum, step| {
                let h = step.host?;
                sum.prepare += h.prepare;
                sum.upload += h.upload;
                sum.readout += h.readout;
                Some(sum)
            })
            .filter(|_| decode != 0);
        let tps = ratio(tokens * 1_000_000, wall);
        let recorded_tps = if self.prefill && self.missing == 0 && self.dropped == 0 {
            ratio((tokens + 1) * 1_000_000, self.elapsed)
        } else {
            "null".into()
        };
        let distribution = |pct| percentile(self.steps.iter().map(|s| s.wall).collect(), pct);
        let p50 = distribution(50);
        let p95 = distribution(95);
        let sample_p50 = percentile(
            self.steps
                .iter()
                .filter_map(|s| (s.read > 0).then_some(s.read))
                .collect(),
            50,
        );
        let bucket = match outside {
            Some(other) if wall > 0 => {
                let winner = [
                    (target, "target_submit"),
                    (draft, "draft_submit"),
                    (other, "outside_submits"),
                ]
                .into_iter()
                .max_by_key(|e| e.0)
                .unwrap();
                format!(
                    r#"{{"name":"{}","wall_fraction":{}}}"#,
                    winner.1,
                    ratio(winner.0, wall)
                )
            }
            _ => "null".into(),
        };
        self.steps.sort_by_key(|s| std::cmp::Reverse(s.wall));
        let slow = self
            .steps
            .iter()
            .take(5)
            .map(Step::json)
            .collect::<Vec<_>>()
            .join(",");
        let status = self
            .status
            .iter()
            .map(|(k, v)| format!(r#""{k}":{v}"#))
            .collect::<Vec<_>>()
            .join(",");
        let routed = self
            .routed
            .unwrap_or_else(|| self.model == "Qwen4-35B-A3B");
        let sample = if routed {
            if self.peaks.committed + self.peaks.proposed > 0 {
                format!("{},{}", self.expert_json(layer), self.peaks.json())
            } else {
                self.expert_json(layer)
            }
        } else {
            self.peaks.json()
        };
        let mut model = String::new();
        crate::json::escape_json_into(&mut model, &self.model);
        let lane = self.lane.map_or_else(String::new, |[lane, lanes]| format!(r#""lane":{lane},"lanes":{lanes},"#));
        format!(
            concat!(
                r#"{{"run":"{}","model":"{}","backend":"direct","precision":"{}",{}"prompt":{},"reused":{},"ttft_us":{},"#,
                r#""prefill_in_window":{},"first_decode_step":{},"last_step":{},"decode_steps":{},"rows":{},"committed":{},"#,
                r#""coverage":{{"status":{{{}}},"missing_in_window":{},"dropped_in_run":{}}},"#,
                r#""decode_tok_s":{},"recorded_e2e_tok_s":{},"tokens_per_step":{},"#,
                r#""wall_p50_us":{},"wall_p95_us":{},"nic_read_p50_us":{},"#,
                r#""totals_us":{{"wall":{},"target_submit":{},"draft_submit":{},"outside_submits":{}}},"#,
                r#""host_us":{},"largest_bucket":{},"slowest":[{}],"layer_filter":{},{} }}"#
            ),
            id,
            model,
            self.precision,
            lane,
            self.prompt,
            self.reused,
            self.ttft,
            self.prefill,
            optional(first),
            optional(self.last),
            decode,
            rows,
            tokens,
            status,
            self.missing,
            self.dropped,
            tps,
            recorded_tps,
            ratio(tokens, decode),
            p50,
            p95,
            sample_p50,
            wall,
            target,
            draft,
            optional(outside),
            optional(host.map(|h| h.json(outside))),
            bucket,
            slow,
            optional(layer),
            sample
        )
    }
}

#[derive(Default)]
pub(super) struct Report {
    runs: BTreeMap<String, Run>,
    order: Vec<String>,
    frames: usize,
    layer: Option<usize>,
}

impl Report {
    pub(super) fn new(layer: Option<&str>) -> Result<Self> {
        let layer = layer
            .map(str::parse::<usize>)
            .transpose()
            .map_err(|_| "Invalid layer")?;
        if layer.is_some_and(|n| n >= 64) {
            return Err("Invalid layer");
        }
        Ok(Self {
            layer,
            ..Self::default()
        })
    }
    fn frame(&mut self, v: &Value) -> Result<()> {
        if self.frames >= MAX_FRAMES {
            return Err("Open at most 4096 frames at a time");
        }
        self.frames += 1;
        let id = text(v, "run")?;
        if !valid_run(id) {
            return Err("Invalid run identifier");
        }
        if !self.runs.contains_key(id) {
            self.order.push(id.into());
        }
        self.runs.entry(id.into()).or_default().add(v, self.layer)
    }
    pub(super) fn line(&mut self, line: &str) -> Result<()> {
        let v = parse_json(line).map_err(|_| "Invalid observation JSON")?;
        self.frame(&v)
    }
    fn load(&mut self, input: &str) -> Result<()> {
        if let Ok(v) = parse_json(input) {
            if v.get("frames").is_some() && text(&v, "schema")? != SCHEMA {
                return Err("Unexpected trace schema");
            }
            if let Some(frames) = v.get("frames").unwrap_or(&v).as_array() {
                for f in frames {
                    self.frame(f)?;
                }
            } else {
                self.frame(&v)?;
            }
        } else {
            for line in input.lines().filter(|s| !s.trim().is_empty()) {
                self.line(line)?;
            }
        }
        if self.frames == 0 {
            return Err("Empty capture");
        }
        Ok(())
    }
    pub(super) fn json(mut self, cursor: &str) -> String {
        let runs = self
            .order
            .iter()
            .map(|id| self.runs.remove(id).unwrap().json(id, self.layer))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"schema":"{REPORT}",{cursor}"clock":"host","arc":49,"physical_activity":null,"hbm_bytes":null,"runs":[{runs}]}}"#
        )
    }
}

/// Read a trace, JSON export or HTTP page without opening an accelerator.
pub fn report_file(args: &[String]) -> std::result::Result<String, String> {
    if !(1..=2).contains(&args.len()) {
        return Err("Use --observatory-report <file|-> [layer]".into());
    }
    let mut report = Report::new(args.get(1).map(String::as_str))?;
    let src: Box<dyn Read> = if args[0] == "-" {
        Box::new(std::io::stdin().lock())
    } else {
        Box::new(std::fs::File::open(&args[0]).map_err(|e| e.to_string())?)
    };
    let mut data = String::new();
    src.take(MAX_FILE + 1)
        .read_to_string(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() as u64 > MAX_FILE {
        return Err("Trace exceeds 32 MiB".into());
    }
    report.load(&data)?;
    Ok(report.json(""))
}

#[cfg(test)]
mod tests {
    use super::*;
    const REPLAY: &str = include_str!("../../../ui/observatory/replay.json");

    fn run(input: &str, layer: Option<&str>) -> Result<Value> {
        let mut r = Report::new(layer)?;
        r.load(input)?;
        Ok(parse_json(&r.json("")).unwrap())
    }

    #[test]
    fn browser_capture_is_also_an_agent_report() {
        let v = run(REPLAY, Some("20")).unwrap();
        assert_eq!(v.get("schema").unwrap().as_str(), Some(REPORT));
        let runs = v.get("runs").unwrap().as_array().unwrap();
        assert_eq!(runs.len(), 3);
        let moe = &runs[0];
        assert_eq!(number(moe, "decode_steps"), Ok(191));
        assert_eq!(number(moe, "committed"), Ok(191));
        assert_eq!(number(moe, "layer_filter"), Ok(20));
        let histogram = moe
            .get("routing")
            .unwrap()
            .get("counts_by_expert")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(histogram.len(), 256);
        assert_eq!(
            histogram.iter().map(|v| v.as_u64().unwrap()).sum::<u64>(),
            191 * 8
        );
        let spikes = &runs[2];
        let slowest = &spikes.get("slowest").unwrap().as_array().unwrap()[0];
        assert_eq!(number(slowest, "step"), Ok(107));
        assert_eq!(number(slowest, "outside_us"), Ok(48723));
        assert_eq!(spikes.get("host_us"), Some(&Value::Null));
        assert_eq!(moe.get("routing"), spikes.get("routing"));
        let dense = &runs[1];
        assert_eq!(number(dense, "decode_steps"), Ok(15));
        let a = dense.get("activation").unwrap();
        assert_eq!(number(a, "committed_samples"), Ok(191));
        assert_eq!(number(a, "uncommitted_samples"), Ok(49));
        assert_eq!(number(a, "nonfinite_committed"), Ok(0));
        assert_eq!(number(a, "nonfinite_uncommitted"), Ok(0));
        for r in runs {
            let t = r.get("totals_us").unwrap();
            assert_eq!(
                number(t, "wall").unwrap(),
                ["target_submit", "draft_submit", "outside_submits"]
                    .iter()
                    .map(|k| number(t, k).unwrap())
                    .sum::<u64>()
            );
            assert_eq!(
                text(r.get("largest_bucket").unwrap(), "name"),
                Ok("target_submit")
            );
            assert_eq!(r.get("slowest").unwrap().as_array().unwrap().len(), 5);
        }
        assert!(run(REPLAY, Some("40")).is_err());
    }

    #[test]
    fn a_run_names_the_lane_it_was_on() {
        let mut records = REPLAY.lines().skip(2).map(|l| l.trim_end_matches(','));
        let (a, b) = (records.next().unwrap(), records.next().unwrap());
        let on = |f: &str, lane: &str| f.replace("\"layers\":", &format!("{lane}\"layers\":"));
        let lane = "\"lane\":2,\"lanes\":4,";
        let v = run(&format!("{}\n{}\n", on(a, lane), on(b, lane)), None).unwrap();
        let r = &v.get("runs").unwrap().as_array().unwrap()[0];
        assert_eq!((number(r, "lane"), number(r, "lanes")), (Ok(2), Ok(4)));
        let v = run(&format!("{a}\n{b}\n"), None).unwrap();
        assert!(v.get("runs").unwrap().as_array().unwrap()[0].get("lane").is_none());
        // a run does not change its lane, which is one of the load's
        assert!(run(&format!("{}\n{b}\n", on(a, lane)), None).is_err());
        assert!(run(&on(a, "\"lane\":4,\"lanes\":4,"), None).is_err());
        assert!(run(&on(a, "\"lanes\":4,"), None).is_err());
    }

    #[test]
    fn cropped_window_skips_missing_pairs_and_never_projects_e2e() {
        let mut records = REPLAY.lines().skip(2).map(|l| l.trim_end_matches(','));
        let a = records.next().unwrap();
        let b = records.nth(1).unwrap();
        let v = run(&format!("{a}\n{b}\n"), None).unwrap();
        let r = &v.get("runs").unwrap().as_array().unwrap()[0];
        assert_eq!(
            number(r.get("coverage").unwrap(), "missing_in_window"),
            Ok(1)
        );
        assert_eq!(r.get("recorded_e2e_tok_s"), Some(&Value::Null));
        assert_eq!(
            r.get("routing").unwrap().get("reuse_fraction"),
            Some(&Value::Null)
        );
        assert!(run(&format!("{b}\n{a}"), None).is_err());
        assert!(run(&a.replace("\"arc\":49", "\"arc\":50"), None).is_err());
        assert!(run(&a.replace("\"step\":1,", "\"step\":-1,"), None).is_err());
        assert!(run(&a.replace("\"sample\":\"ok\"", "\"sample\":\"late\""), None).is_err());
        assert!(run(&a.replace("moe-replay", "some text"), None).is_err());
        assert!(run("[]", None).is_err());
        assert!(run("bogus", None).is_err());
    }

    #[test]
    fn report_distinguishes_absent_timing_and_unattributed_time() {
        let frame = REPLAY.lines().nth(2).unwrap().trim_end_matches(',');
        // A capture can predate the optional host fields.
        let mut parsed = parse_json(frame).unwrap();
        let Value::Object(fields) = &mut parsed else {
            unreachable!()
        };
        fields.retain(|(k, _)| k != "host");
        let a = run(&parsed.dump(), None).unwrap();
        let r = &a.get("runs").unwrap().as_array().unwrap()[0];
        assert_eq!(r.get("host_us"), Some(&Value::Null));
        let outside = number(r.get("totals_us").unwrap(), "outside_submits").unwrap();
        let v = Host {
            prepare: 2,
            upload: 3,
            readout: 5,
        };
        let h = parse_json(&v.json(Some(outside))).unwrap();
        assert_eq!(number(&h, "remaining"), Ok(outside - 10));
        assert_eq!(
            parse_json(&v.json(Some(8))).unwrap().get("remaining"),
            Some(&Value::Null)
        );
        assert!(Host::parse(&Value::Null).is_err());
    }

    #[test]
    fn valid_and_uncommitted_nonfinite_samples_remain_separate() {
        let mut p = Peaks::default();
        let s = Step {
            id: 42,
            rows: 4,
            committed: 2,
            wall: 2,
            target: 2,
            draft: 1,
            read: 0,
            host: None,
        };
        p.add(&s, 4, 3, &[0x3f80, 0x7fc0, 0x4000, 0x7f80].map(Value::Int))
            .unwrap();
        assert_eq!((p.nonfinite, p.nonfinite_proposed), (1, 1));
        assert_eq!(p.peak, Some((0x3f80, 42, 3, 0)));
        assert_eq!(s.outside(), None);
        assert_eq!(percentile(vec![], 95), "null");
        assert_eq!(percentile((1..=100).collect(), 95), "95");
    }

    /// A drafting step of a routed model runs 2, 4 or 8 rows, and the frames of any model name
    /// what they sample.
    #[test]
    fn the_kind_a_frame_names_holds_for_its_run_whatever_the_model_or_width() {
        let ok = REPLAY.lines().nth(2).unwrap().trim_end_matches(',');
        let of = |line: &str, edit: &[(&str, Value)], drop: &[&str]| {
            let mut v = parse_json(line).unwrap();
            let Value::Object(fields) = &mut v else { unreachable!() };
            fields.retain(|(k, _)| !drop.contains(&k.as_str()) && !edit.iter().any(|(e, _)| e == k));
            fields.extend(edit.iter().map(|(k, v)| (k.to_string(), v.clone())));
            v.dump()
        };
        let name = |s: &str| Value::Str(s.into());
        let kind = |k: &str| ("kind", name(k));
        for rows in [2, 4, 8] {
            let wide = [kind("routed"), ("rows", Value::Int(rows)), ("committed", Value::Int(2)), ("precision", name("HYBRID-MOE-FP8"))];
            let v = run(&of(ok, &wide, &[]), None).unwrap();
            let r = &v.get("runs").unwrap().as_array().unwrap()[0];
            assert_eq!((number(r, "rows"), number(r, "committed")), (Ok(rows as u64), Ok(2)));
        }
        assert!(run(&of(ok, &[("precision", name("FP8-WO-BF16"))], &[]), None).is_ok());
        assert!(run(&of(ok, &[("precision", name("FP8-WO"))], &[]), None).is_err());
        assert!(run(&of(ok, &[("rows", Value::Int(65))], &[]), None).is_err());
        assert!(run(&of(ok, &[kind("dense")], &[]), None).is_err(), "routes in a dense frame");
        assert!(run(&of(ok, &[kind("other")], &[]), None).is_err());
        // a run whose every sample is a gap still says what its model is
        let gap = |k: &str| of(ok, &[kind(k), ("sample", name("late")), ("model", name("any"))], &["routes"]);
        for (k, member) in [("routed", "routing"), ("dense", "activation")] {
            let v = run(&gap(k), None).unwrap();
            assert!(v.get("runs").unwrap().as_array().unwrap()[0].get(member).is_some(), "{k}");
        }
        let next = of(&gap("dense"), &[("step", Value::Int(2))], &[]);
        assert!(run(&format!("{}\n{next}", gap("routed")), None).is_err(), "one run is one kind");
        assert!(run(&format!("{}\n{next}", gap("dense")), None).is_ok());
    }

    #[test]
    fn report_accepts_any_dense_depth_and_leading_row_samples() {
        let peaks: Vec<&str> = vec!["[16256]"; 52];
        let frame = format!(
            concat!(
                r#"{{"schema":"{s}","run":"glimmer-1","step":1,"phase":"decode","backend":"direct","#,
                r#""model":"Muse-Glimmer-1.5-30B","precision":"BF16","layers":52,"position":896,"#,
                r#""rows":16,"committed":4,"prompt":896,"reused":0,"wall_us":33800,"elapsed_us":233800,"#,
                r#""ttft_us":200000,"target":{{"runs":28,"submit_us":28800,"doorbell_ns":500,"increments":28,"patched":0,"skipped":0,"passthrough":0}},"#,
                r#""draft":{{"runs":2,"submit_us":4800,"doorbell_ns":100,"increments":2,"patched":0,"skipped":0,"passthrough":0}},"#,
                r#""arc":49,"sample":"ok","sample_us":250,"arc_ticks":12500,"dropped":0,"#,
                r#""host":{{"prepare_us":15,"upload_us":10,"readout_us":19}},"#,
                r#""channels":16,"sampled_rows":1,"bf16_peaks":[{p}]}}"#
            ),
            s = SCHEMA,
            p = peaks.join(","),
        );
        let v = run(&frame, None).unwrap();
        let r = &v.get("runs").unwrap().as_array().unwrap()[0];
        assert_eq!(text(r, "model"), Ok("Muse-Glimmer-1.5-30B"));
        assert_eq!(number(r, "committed"), Ok(4));
        let a = r.get("activation").unwrap();
        assert_eq!(number(a, "committed_samples"), Ok(52));
        assert_eq!(number(a, "uncommitted_samples"), Ok(0));
        assert!(run(&frame, Some("51")).is_ok());
        assert!(run(&frame, Some("52")).is_err());

        let lbf16 = frame.replace(r#""precision":"BF16""#, r#""precision":"LBF16""#);
        let v = run(&lbf16, None).unwrap();
        let r = &v.get("runs").unwrap().as_array().unwrap()[0];
        assert_eq!(text(r, "precision"), Ok("LBF16"));
    }

    #[test]
    fn report_accepts_dense_cells_and_routed_with_peaks_and_custom_experts() {
        let dense_line = REPLAY
            .lines()
            .find(|l| l.contains("\"dense-replay\"") && l.contains("\"sample\":\"ok\""))
            .unwrap()
            .trim_end_matches(',');
        let raw_cells = vec![120u8; 64 * 256];
        let b64 = crate::base64::encode(&raw_cells);
        let with_cells = format!(
            r#"{},"cells":{{"count":256,"hidden":5120,"row":0,"encoding":"bf16-u8-v1","data":"{b64}"}}}}"#,
            dense_line.trim_end_matches('}')
        );
        assert!(run(&with_cells, None).is_ok());
        let bad_cells = format!(
            r#"{},"cells":{{"count":256,"hidden":5120,"row":0,"encoding":"bf16-u8-v1","data":"AAAA"}}}}"#,
            dense_line.trim_end_matches('}')
        );
        assert!(run(&bad_cells, None).is_err());

        let routed_line = REPLAY
            .lines()
            .find(|l| l.contains("\"moe-replay\"") && l.contains("\"sample\":\"ok\""))
            .unwrap()
            .trim_end_matches(',');
        let mut r = parse_json(routed_line).unwrap();
        let Value::Object(fields) = &mut r else { unreachable!() };
        fields.retain(|(k, _)| k != "routes" && k != "layers");
        fields.push(("layers".into(), Value::Int(2)));
        fields.push(("kind".into(), Value::Str("routed".into())));
        fields.push(("experts".into(), Value::Int(128)));
        fields.push((
            "routes".into(),
            Value::Array(vec![
                Value::Array([0, 10, 64, 127].map(Value::Int).to_vec()),
                Value::Array([1, 2, 3, 4].map(Value::Int).to_vec()),
            ]),
        ));
        fields.push(("channels".into(), Value::Int(16)));
        fields.push((
            "bf16_peaks".into(),
            Value::Array(vec![
                Value::Array(vec![Value::Int(0x3f80)]),
                Value::Array(vec![Value::Int(0x4000)]),
            ]),
        ));
        let out = run(&r.dump(), Some("0")).unwrap();
        let rr = &out.get("runs").unwrap().as_array().unwrap()[0];
        let hist = rr
            .get("routing")
            .unwrap()
            .get("counts_by_expert")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(hist.len(), 128);
        assert_eq!(hist[127].as_u64(), Some(1));
        assert!(rr.get("activation").is_some());

        // Unwatched steps emit sample="idle" without routes/peaks and still pass report parsing.
        let mut idle = parse_json(routed_line).unwrap();
        let Value::Object(fields) = &mut idle else { unreachable!() };
        fields.retain(|(k, _)| k != "routes" && k != "bf16_peaks" && k != "cells" && k != "sample");
        fields.push(("sample".into(), Value::Str("idle".into())));
        let out = run(&idle.dump(), Some("0")).unwrap();
        assert_eq!(out.get("runs").unwrap().as_array().unwrap().len(), 1);
    }
}

//! Mind reader (`--mind-reader <probes file>`): linear probes on the hidden state of every
//! generated token, computed on a NIC core.
//!
//! A probe is a row of signed bytes, as long as the hidden state. After each decode step a NIC
//! core turns the accepted rows of one layer's output into 12-bit fixed point and multiplies
//! them with every probe's row; the engine scales a product back (`unit`) and adds the probe's
//! `bias`. A value above zero reads as "yes" for what the probe was trained to tell apart.
//!
//! The probes file is made by `tools/nic_insight/train_probes.py` from hidden states captured
//! on the card (`--tap-capture`). It names the layer, and for every probe carries what it was
//! measured to be worth on prompts held out of the training: a probe is a trained guess about
//! the model's state, not a view into it, and the readout says how good a guess.
//!
//! Which rows of the weight buffer a probe is (`nc_row_off`, `nc_rows_bytes`), whether a step's
//! products fit the core's result area (`nc_count_fits`) and whether the step's buffer was still
//! that step's when the core had read it (`nc_fresh`) are the decision crate's.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use gaudium_base::threads::{self, JoinHandle};

use super::cores::CoreLink;
use super::insight::{InsightTap, Item, ProbeFrame};
use super::layout as fw;
use super::selftest::CORE_HZ;
use super::wire::ProbeSetup;
use crate::json::{parse_json, JsonValue};
use crate::decisions as v;

/// The format name a probes file carries.
pub const FORMAT: &str = "gaudium-probes-1";

/// What a probe was measured to be worth on held-out prompts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldOut {
    pub rows: u64,
    pub accuracy: f64,
    /// The accuracy of always guessing the commoner class.
    pub baseline: f64,
    pub auc: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    pub name: String,
    pub title: String,
    /// `"token"`: the value is about the token itself; `"next"`: about the token that follows.
    pub applies_to: String,
    pub what: String,
    pub unit: f64,
    pub bias: f64,
    pub weights: Vec<i8>,
    pub held_out: HeldOut,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProbeSet {
    pub model: String,
    pub layer: u64,
    pub hidden: u64,
    /// BF16 exponent base of the hidden states' fixed-point form.
    pub x_base: i32,
    /// Checkpoint/precision fingerprint recorded by calibration (`None` for older/hand-built files).
    pub fingerprint: Option<String>,
    pub probes: Vec<Probe>,
}

fn num(o: &JsonValue, key: &str) -> Result<f64, String> {
    o.get(key).and_then(JsonValue::as_f64).ok_or_else(|| format!("'{key}' must be a number"))
}

fn text(o: &JsonValue, key: &str) -> Result<String, String> {
    o.get(key).and_then(JsonValue::as_str).map(str::to_string).ok_or_else(|| format!("'{key}' must be a string"))
}

impl ProbeSet {
    /// Parses a probes file and checks it against what the firmware takes.
    pub fn parse(json: &str) -> Result<Self, String> {
        let val = parse_json(json).map_err(|e| format!("not JSON ({e})"))?;
        if val.get("format").and_then(JsonValue::as_str) != Some(FORMAT) {
            return Err(format!("not a probes file of format '{FORMAT}'"));
        }
        let (layer, hidden, x_base) = (num(&val, "layer")?, num(&val, "hidden")?, num(&val, "x_base")?);
        if hidden < 1.0 || hidden > fw::MAX_HIDDEN as f64 || hidden.fract() != 0.0 {
            return Err(format!("'hidden' is {hidden}: from 1 to {}", fw::MAX_HIDDEN));
        }
        if !(0.0..=255.0).contains(&x_base) || layer < 0.0 || layer.fract() != 0.0 || x_base.fract() != 0.0 {
            return Err("'layer' and 'x_base' must be whole numbers ('x_base' from 0 to 255)".into());
        }
        let list = val.get("probes").and_then(JsonValue::as_array).ok_or("'probes' must be an array")?;
        if list.is_empty() || list.len() as u64 > fw::MAX_PROBES {
            return Err(format!("{} probes: from 1 to {}", list.len(), fw::MAX_PROBES));
        }
        let mut probes = Vec::with_capacity(list.len());
        for p in list {
            let name = text(p, "name")?;
            let bytes = crate::base64::decode(&text(p, "weights")?)
                .ok_or_else(|| format!("probe '{name}': 'weights' is not base64"))?;
            if bytes.len() as f64 != hidden {
                return Err(format!("probe '{name}': {} weights, the hidden state has {hidden}", bytes.len()));
            }
            let (unit, bias) = (num(p, "unit")?, num(p, "bias")?);
            if !unit.is_finite() || !bias.is_finite() || unit <= 0.0 {
                return Err(format!("probe '{name}': 'unit' must be positive and 'bias' finite"));
            }
            let applies_to = text(p, "applies_to")?;
            if applies_to != "token" && applies_to != "next" {
                return Err(format!("probe '{name}': 'applies_to' is 'token' or 'next'"));
            }
            let h = p.get("held_out").ok_or_else(|| format!("probe '{name}': no 'held_out' results"))?;
            let rows = num(h, "rows")?;
            let (accuracy, baseline, auc) = (num(h, "accuracy")?, num(h, "baseline")?, num(h, "auc")?);
            // shown in /props as JSON numbers: an infinite or NaN value would make /props unreadable
            if !(rows.is_finite() && rows >= 0.0) || ![accuracy, baseline, auc].iter().all(|x| (0.0..=1.0).contains(x)) {
                return Err(format!("probe '{name}': 'held_out' needs 'rows' of at least 0 and 'accuracy', 'baseline' and 'auc' from 0 to 1"));
            }
            probes.push(Probe {
                title: text(p, "title").unwrap_or_else(|_| name.clone()),
                what: text(p, "what").unwrap_or_default(),
                name,
                applies_to,
                unit,
                bias,
                weights: bytes.iter().map(|&b| b as i8).collect(),
                held_out: HeldOut { rows: rows as u64, accuracy, baseline, auc },
            });
        }
        let fingerprint = val
            .get("calibration")
            .and_then(|c| c.get("fingerprint"))
            .or_else(|| val.get("fingerprint"))
            .and_then(JsonValue::as_str)
            .filter(|f| !f.is_empty())
            .map(str::to_string);
        Ok(Self { model: text(&val, "model").unwrap_or_default(), layer: layer as u64, hidden: hidden as u64, x_base: x_base as i32, fingerprint, probes })
    }

    /// The weight rows as the core's buffer holds them: probe after probe.
    pub fn weight_bytes(&self) -> Vec<u8> {
        self.probes.iter().flat_map(|p| p.weights.iter().map(|&w| w as u8)).collect()
    }

    /// Probe `p`'s value for a product the core returned.
    pub fn value(&self, p: usize, raw: i32) -> f32 {
        (f64::from(raw) * self.probes[p].unit + self.probes[p].bias) as f32
    }
}

/// The probes files this process has read, by path (a model's probes are read once, however
/// often its engine loads).
static LOADED: OnceLock<Mutex<HashMap<PathBuf, Arc<ProbeSet>>>> = OnceLock::new();

fn loaded_files() -> std::sync::MutexGuard<'static, HashMap<PathBuf, Arc<ProbeSet>>> {
    LOADED.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The file a calibration run captures its rows into (`<model_dir>-gaudium-pc/probes.capture`):
/// a load that is given this path in place of a probes file reads no probes, and writes the
/// committed rows of the calibration layer there instead.
pub const CAPTURE_NAME: &str = "probes.capture";
/// The name a failed calibration leaves in place of a probes file: the load runs without the
/// mind reader and says why ([`failure`]).
pub const FAILED_NAME: &str = "probes.failed";

/// Whether `path` is a calibration run's capture file.
pub fn capture_request(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n == CAPTURE_NAME)
}

/// Whether `path` names no probes yet: they are still to be calibrated, or being calibrated.
pub fn pending(path: &Path) -> bool {
    super::options::probes_auto(path) || capture_request(path)
}

static FAILURES: OnceLock<Mutex<HashMap<PathBuf, String>>> = OnceLock::new();

fn failures() -> std::sync::MutexGuard<'static, HashMap<PathBuf, String>> {
    FAILURES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Records why the calibration behind `marker` (a path named [`FAILED_NAME`]) gave no probes.
pub fn set_failure(marker: &Path, why: String) {
    failures().insert(marker.to_path_buf(), why);
}

/// Whether the calibration behind `marker` has failed in this process.
pub fn failure_recorded(marker: &Path) -> bool {
    failures().contains_key(marker)
}

/// Why `path` holds no probes, if it is a failed calibration's marker.
pub fn failure(path: &Path) -> Option<String> {
    if path.file_name().is_none_or(|n| n != FAILED_NAME) {
        return None;
    }
    Some(failures().get(path).cloned().unwrap_or_else(|| "the calibration of this model's probes failed".into()))
}

/// The calibrated probes files of this process, by model id (`None`: the model of `--generate`).
static CALIBRATED: OnceLock<Mutex<HashMap<Option<String>, PathBuf>>> = OnceLock::new();

/// Records that model `id`'s probes are the calibrated file `path`.
pub fn set_calibrated(id: Option<&str>, path: &Path) {
    CALIBRATED
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id.map(str::to_string), path.to_path_buf());
}

/// The probes model `id` runs with, if this process has read them: the file named for it, or
/// the one its calibration made.
pub fn of_model(id: Option<&str>) -> Option<Arc<ProbeSet>> {
    of_options(super::options::get(), id)
}

/// [`of_model`] by the process's own options, whichever features the last load was asked to
/// leave off.
pub fn of_configured(id: Option<&str>) -> Option<Arc<ProbeSet>> {
    of_options(super::options::configured(), id)
}

/// [`of_model`] when model `id`'s mind-reader switch on the model screen is on.
pub fn of_when_enabled(id: Option<&str>) -> Option<Arc<ProbeSet>> {
    let path = super::options::configured().probes_when_enabled(id)?;
    of_path(&path, id)
}

/// [`of_model`] evaluated against explicit options `o` (for per-model `/props`).
pub fn of_options(o: &super::options::Options, id: Option<&str>) -> Option<Arc<ProbeSet>> {
    let path = o.probes_for(id)?;
    of_path(&path, id)
}

fn of_path(path: &Path, id: Option<&str>) -> Option<Arc<ProbeSet>> {
    if !super::options::probes_auto(path) {
        return loaded(path);
    }
    let made = CALIBRATED.get()?.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&id.map(str::to_string)).cloned()?;
    loaded(&made)
}

/// Reads a probes file of `--mind-reader` (once per path and process).
pub fn load(path: &Path) -> Result<Arc<ProbeSet>, String> {
    if pending(path) {
        return Err(format!(
            "no file is named: `{} {}` makes a model's probes on a Direct-SCAL engine only; name a probes file for this one",
            super::options::PROBES_FLAG,
            super::options::PROBES_AUTO
        ));
    }
    if let Some(why) = failure(path) {
        return Err(why);
    }
    if let Some(s) = loaded_files().get(path) {
        return Ok(Arc::clone(s));
    }
    let json = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let set = Arc::new(ProbeSet::parse(&json).map_err(|e| format!("{}: {e}", path.display()))?);
    Ok(Arc::clone(loaded_files().entry(path.to_path_buf()).or_insert(set)))
}

/// Drops what this process read from `path`: the file there was replaced or moved, so the next
/// [`load`] reads it again. Sets already handed out are unchanged.
pub fn forget(path: &Path) {
    loaded_files().remove(path);
}

/// The probes of `path` if this process has read them (for what the server says a model has).
pub fn loaded(path: &Path) -> Option<Arc<ProbeSet>> {
    loaded_files().get(path).cloned()
}

/// One decode step's report, for one lane.
#[derive(Debug, Clone)]
pub struct StepJob {
    /// The tap of the request whose lane's rows these are: the readout goes to it, and to no
    /// other.
    pub tap: InsightTap,
    /// The step's launch number and the ring of buffers its loop writes in turn (`nc_fresh`).
    pub launch: u64,
    pub ring: u64,
    /// The step's number in its request (what the readout shows).
    pub step: u64,
    /// The layer's output rows of this step (the buffer its launch wrote), and the bytes from
    /// one row to the next.
    pub tap_addr: u64,
    pub stride: u64,
    pub rows: Vec<u32>,
    /// The reply token the first row is, and the reply tokens that came before this run.
    pub gen_from: u64,
    pub base: u64,
}

enum Job {
    Step(StepJob),
    Quit,
}

/// The mind reader of an engine: its thread and its probes.
pub struct MindReader {
    pub set: Arc<ProbeSet>,
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
}

impl MindReader {
    pub fn start(set: Arc<ProbeSet>, setup: ProbeSetup, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        super::cores::configure_at_start(&core, "the mind reader", |c| setup.configure(c))?;
        let (tx, rx) = channel();
        let s2 = Arc::clone(&set);
        let builder = std::thread::Builder::new()
            .name("gdm-probes".into());
        let thread = threads::spawn_on(builder, move || run(s2, setup, core, rx, launched))
            .map_err(|e| format!("start the probe thread: {e}"))?;
        Ok(Self { set, tx, thread: Some(thread) })
    }

    pub fn step(&self, job: StepJob) {
        let tap = job.tap.clone();
        tap.sent();
        if self.tx.send(Job::Step(job)).is_err() {
            tap.done();
        }
    }
}

impl Drop for MindReader {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Quit);
        if let Some(t) = self.thread.take() {
            let _ = threads::wait(t);
        }
    }
}

fn run(set: Arc<ProbeSet>, setup: ProbeSetup, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>) {
    // whether the core takes work, as its link said when this thread last held it
    let mut dead = false;
    while let Ok(job) = threads::recv(&rx) {
        let s = match job {
            Job::Quit => return,
            Job::Step(s) => s,
        };
        let t = &s.tap;
        // a step whose buffer's next writer is already launched is not worth the core's time
        if dead || !v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
            if !dead {
                t.note_stale(super::insight::Feature::Probes);
            }
            t.done();
            continue;
        }
        let Ok(mut c) = core.lock() else { return };
        // a core verified anew since the mind reader started is given its configuration again
        super::cores::configure_again(&mut c, "the mind reader", |c| setup.configure(c));
        dead = !c.may_work();
        if !dead {
            match setup.step(&mut c, s.tap_addr, s.stride, &s.rows) {
                Ok((raw, ack)) => {
                    if v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
                        let values = raw.iter().map(|row| row.iter().enumerate().map(|(p, &x)| set.value(p, x)).collect()).collect();
                        t.push(Item::Probes(ProbeFrame { step: s.step, base: s.base, gen_from: s.gen_from, values, core_us: (f64::from(ack.value) / CORE_HZ * 1e6) as f32 }));
                    } else {
                        t.note_stale(super::insight::Feature::Probes);
                    }
                }
                Err(_) => dead = !c.may_work(),
            }
        }
        t.done();
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod tests {
    use super::*;

    pub fn file(hidden: usize, n: usize) -> String {
        let b64 = |w: &[i8]| {
            const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let d: Vec<u8> = w.iter().map(|&x| x as u8).collect();
            let mut s = String::new();
            for c in d.chunks(3) {
                let v = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
                s.push(A[(v >> 18) as usize] as char);
                s.push(A[((v >> 12) & 63) as usize] as char);
                s.push(if c.len() > 1 { A[((v >> 6) & 63) as usize] as char } else { '=' });
                s.push(if c.len() > 2 { A[(v & 63) as usize] as char } else { '=' });
            }
            s
        };
        let probes: Vec<String> = (0..n)
            .map(|p| {
                let w: Vec<i8> = (0..hidden).map(|i| ((i * 7 + p * 13) % 255) as i32 as i8).map(|x| x.wrapping_sub(127)).collect();
                format!(
                    "{{\"name\":\"p{p}\",\"title\":\"Probe {p}\",\"applies_to\":\"{}\",\"what\":\"w\",\"unit\":0.5,\"bias\":-1.5,\"weights\":\"{}\",\"held_out\":{{\"rows\":100,\"accuracy\":0.9,\"baseline\":0.6,\"auc\":0.95}}}}",
                    if p == 0 { "next" } else { "token" },
                    b64(&w)
                )
            })
            .collect();
        format!("{{\"format\":\"{FORMAT}\",\"model\":\"m\",\"layer\":47,\"hidden\":{hidden},\"x_base\":128,\"probes\":[{}]}}", probes.join(","))
    }

    #[test]
    fn a_probes_file_is_read_back() {
        let s = ProbeSet::parse(&file(24, 3)).unwrap();
        assert_eq!((s.layer, s.hidden, s.x_base, s.probes.len()), (47, 24, 128, 3));
        assert_eq!(s.probes[0].applies_to, "next");
        assert_eq!(s.probes[1].weights.len(), 24);
        assert_eq!(s.probes[2].weights[0], ((26 % 255) as i32 as i8).wrapping_sub(127));
        assert_eq!(s.weight_bytes().len(), 72);
        assert_eq!(s.probes[0].held_out, HeldOut { rows: 100, accuracy: 0.9, baseline: 0.6, auc: 0.95 });
        // a product of 5 with unit 0.5 and bias -1.5
        assert_eq!(s.value(0, 5), 1.0);
    }

    #[test]
    fn files_the_firmware_cannot_take_are_refused() {
        let good = file(24, 2);
        assert!(ProbeSet::parse("[]").unwrap_err().contains("format"));
        assert!(ProbeSet::parse(&good.replace(FORMAT, "other")).unwrap_err().contains("format"));
        assert!(ProbeSet::parse(&good.replace("\"hidden\":24", "\"hidden\":25")).unwrap_err().contains("weights"));
        assert!(ProbeSet::parse(&good.replace("\"hidden\":24", "\"hidden\":9000")).unwrap_err().contains("hidden"));
        assert!(ProbeSet::parse(&good.replace("\"x_base\":128", "\"x_base\":300")).unwrap_err().contains("x_base"));
        assert!(ProbeSet::parse(&good.replace("\"unit\":0.5", "\"unit\":0")).unwrap_err().contains("unit"));
        assert!(ProbeSet::parse(&good.replace("\"applies_to\":\"next\"", "\"applies_to\":\"all\"")).unwrap_err().contains("applies_to"));
        assert!(ProbeSet::parse(&file(8, 17)).unwrap_err().contains("17 probes"));
        assert!(ProbeSet::parse(&good.replace(",\"held_out\":{\"rows\":100,\"accuracy\":0.9,\"baseline\":0.6,\"auc\":0.95}", "")).unwrap_err().contains("held_out"));
        // the held-out numbers go into /props as JSON numbers: a value JSON cannot carry is refused
        for (from, to) in [("\"accuracy\":0.9", "\"accuracy\":1e999"), ("\"auc\":0.95", "\"auc\":1.5"), ("\"baseline\":0.6", "\"baseline\":-0.1"), ("\"rows\":100", "\"rows\":-3")] {
            assert!(ProbeSet::parse(&good.replace(from, to)).unwrap_err().contains("held_out"), "{to}");
        }
    }
}

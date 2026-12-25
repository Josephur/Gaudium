//! Activation steering (`--steer <patch file>`): a direction per layer of the hidden state, how
//! far each generated token's hidden rows point along it, and the dose of the projection
//! `h' = h - dose * (h . r) * r` that takes it out.
//!
//! This module is shared by every engine family. It holds what does not depend on a model's
//! graphs: the patch file (`gaudium-patch-1`), the form of a direction a NIC core reads (signed
//! bytes), the numbers that turn a core's readings back into real ones, the live control state a
//! server changes without a reload, the host's reference of the projection, and the one place
//! that says for which families and backends the projection is wired into the decode step
//! ([`apply_status_for`]).
//! The readings and the dose rule run on a NIC core (`nic::steer`, the patcher of
//! `firmware/nic-core`); an engine family only names its layers' output rows
//! (`engine::insight::TapModel`).
//!
//! A patch file is made from hidden states captured on the card (`--tap-capture`): per layer the
//! unit direction `r` (the difference of two prompt sets' mean hidden states, with the second
//! set's mean projected out), and what `h . r` was measured to be on each set, so that a reading
//! can be shown against them. `docs/steering.md` describes the file and every number shown.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::json::{parse_json, JsonValue};
use crate::model_spec::ModelFamily;
use crate::nic::layout as fw;
use crate::nic::twin::{self, SteerRule};

/// The format name a patch file carries.
pub const FORMAT: &str = "gaudium-patch-1";

/// The largest dose a patch may name: the firmware's limit in real units.
pub const DOSE_LIMIT: f64 = fw::ALPHA_LIMIT as f64 / fw::ALPHA_ONE as f64;

/// A direction, and what `h . r` was measured to be.
#[derive(Debug, Clone, PartialEq)]
pub struct Direction {
    /// The unit direction `r`.
    pub direction: Vec<f32>,
    /// `r` as the core reads it: `round(r / w_unit)`, signed bytes.
    pub weights: Vec<i8>,
    pub w_unit: f64,
    /// The cosine between `r` and its byte form (shown with the patch: how well the core's
    /// reading follows the real `h . r`; a byte row of up to `fw::MAX_HIDDEN` values keeps more
    /// than 0.93 of any direction).
    pub quant_cos: f64,
    /// The reading above which a hidden row counts as pointing along the direction (the
    /// midpoint of the two sets' means, unless the file names another).
    pub threshold: f64,
    /// Mean and standard deviation of `h . r` on the set the direction points away from, and
    /// the mean on the set it points toward.
    pub mean_base: f64,
    pub std_base: f64,
    pub mean_target: f64,
}

/// One layer of a patch.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub layer: u64,
    pub dir: Direction,
}

/// A prompt reading: the reading mode auto takes in place of the trigger layer's own for prompts
/// that end in certain tokens (a chat template ends its prompts in more than one way, and the
/// last token of one of them may not say what the patch looks for). It reads a token just before
/// the prompt's end against a direction and a threshold of its own, on the trigger layer's
/// rows. The projection does not change: it always takes out the trigger layer's direction.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading {
    pub name: String,
    /// The token ids a prompt must end in for this reading to be the one that counts.
    pub ends_with: Vec<i32>,
    /// The token read: this many before the prompt's last (always one of `ends_with`).
    pub back: u64,
    pub dir: Direction,
}

/// The dose rule of a patch in real units: the dose of an armed rule, the reading below which an
/// armed rule counts its hold down, the dose step per token (0: at once), and how many tokens
/// below `release` an armed rule is held (`None`: for the rest of the request).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuleSpec {
    pub alpha: f64,
    pub release: f64,
    pub ramp: f64,
    pub hold: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SteerPatch {
    pub name: String,
    pub title: String,
    pub what: String,
    /// What the two prompt sets are called in a readout (the direction points from `base_label`
    /// toward `target_label`).
    pub base_label: String,
    pub target_label: String,
    pub model: String,
    pub hidden: u64,
    /// BF16 exponent base of the hidden states' fixed-point form.
    pub x_base: i32,
    pub layers: Vec<Layer>,
    /// Which of `layers` drives the dose rule.
    pub trigger: usize,
    /// The prompt readings, in the order of their direction rows after the layers'.
    pub prompt: Vec<Reading>,
    pub rule: RuleSpec,
    /// The doses a control may set.
    pub alpha_min: f64,
    pub alpha_max: f64,
}

fn num(o: &JsonValue, key: &str) -> Result<f64, String> {
    match o.get(key).and_then(JsonValue::as_f64) {
        Some(x) if x.is_finite() => Ok(x),
        _ => Err(format!("'{key}' must be a number")),
    }
}

fn num_or(o: &JsonValue, key: &str, default: f64) -> Result<f64, String> {
    if o.get(key).is_none() {
        return Ok(default);
    }
    num(o, key)
}

fn text(o: &JsonValue, key: &str) -> Option<String> {
    o.get(key).and_then(JsonValue::as_str).map(str::to_string)
}

fn whole(x: f64, lo: f64, hi: f64) -> bool {
    x.fract() == 0.0 && (lo..=hi).contains(&x)
}

/// A direction as signed bytes: `round(r / unit)` with `unit = max|r| / 127`, the unit, and the
/// cosine between the two. `r` is a unit vector.
pub fn quantise(r: &[f32]) -> (Vec<i8>, f64, f64) {
    let top = r.iter().fold(0f64, |m, &x| m.max(f64::from(x).abs()));
    if top == 0.0 {
        return (vec![0; r.len()], 1.0, 0.0);
    }
    let unit = top / f64::from(fw::S8_LIMIT);
    let w: Vec<i8> = r.iter().map(|&x| (f64::from(x) / unit).round().clamp(-127.0, 127.0) as i8).collect();
    let dot: f64 = r.iter().zip(&w).map(|(&x, &q)| f64::from(x) * f64::from(q)).sum();
    let wn: f64 = w.iter().map(|&q| f64::from(q) * f64::from(q)).sum::<f64>().sqrt();
    let rn: f64 = r.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    (w, unit, if wn > 0.0 && rn > 0.0 { dot / (wn * rn) } else { 0.0 })
}

/// A real dose as the firmware's fixed-point number, limited to what it takes.
// TODO(rusty-bends-overhaul): for every input, NaN included, the result is inside
// +-fw::ALPHA_LIMIT (what `twin::steer_dose_ok` and the firmware accept).
pub fn dose_fixed(alpha: f64) -> i32 {
    if !alpha.is_finite() {
        return 0;
    }
    (alpha * f64::from(fw::ALPHA_ONE)).round().clamp(-f64::from(fw::ALPHA_LIMIT), f64::from(fw::ALPHA_LIMIT)) as i32
}

/// The real dose of a fixed-point one.
pub fn dose_real(fixed: i32) -> f32 {
    fixed as f32 / fw::ALPHA_ONE as f32
}

/// The dose a reply runs with under mode auto, from the rule's verdict on the prompt's last
/// token: the rule's own dose once that reading armed it, else none.
// TODO(rusty-bends-overhaul): an unarmed verdict is exactly 0.0 (the projection is then the
// identity on every row), and the armed dose is the rule's, on the patcher's fixed-point grid.
pub fn verdict_dose(rule: &RuleSpec, armed: bool) -> f32 {
    if armed {
        dose_real(dose_fixed(rule.alpha))
    } else {
        0.0
    }
}

impl Direction {
    /// A direction of `hidden` values and its numbers, of a layer or a prompt reading.
    fn parse(o: &JsonValue, hidden: usize) -> Result<Self, String> {
        let b64 = text(o, "direction").ok_or("'direction' must be a string (base64 of little-endian f32 values)")?;
        let bytes = crate::vision::media::base64_decode(&b64).ok_or("'direction' is not base64")?;
        if bytes.len() != 4 * hidden {
            return Err(format!("the direction has {} bytes, a hidden state of {hidden} values needs {}", bytes.len(), 4 * hidden));
        }
        let raw: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let norm = raw.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        if !norm.is_finite() || norm < 1e-12 {
            return Err("the direction is zero or not finite".into());
        }
        let direction: Vec<f32> = raw.iter().map(|&x| (f64::from(x) / norm) as f32).collect();
        let (weights, w_unit, quant_cos) = quantise(&direction);
        let (mean_base, std_base, mean_target) = (num(o, "mean_base")?, num(o, "std_base")?, num(o, "mean_target")?);
        if std_base <= 0.0 {
            return Err("'std_base' must be above 0".into());
        }
        let threshold = num_or(o, "threshold", (mean_base + mean_target) / 2.0)?;
        Ok(Self { direction, weights, w_unit, quant_cos, threshold, mean_base, std_base, mean_target })
    }
}

impl Reading {
    /// The `steer.prompt` list of a patch file (optional).
    fn parse_all(st: &JsonValue, hidden: usize) -> Result<Vec<Self>, String> {
        let Some(list) = st.get("prompt") else {
            return Ok(Vec::new());
        };
        let list = list.as_array().ok_or("'steer.prompt' must be an array")?;
        if list.len() as u64 > fw::MAX_STEER_READS {
            return Err(format!("{} prompt readings: at most {}", list.len(), fw::MAX_STEER_READS));
        }
        let mut out: Vec<Self> = Vec::with_capacity(list.len());
        for (i, o) in list.iter().enumerate() {
            let name = text(o, "name").unwrap_or_else(|| format!("prompt {}", i + 1));
            let at = |e: String| format!("prompt reading '{name}': {e}");
            let ids = o.get("ends_with").and_then(JsonValue::as_array).unwrap_or(&[]);
            let ends_with: Vec<i32> = ids.iter().filter_map(JsonValue::as_f64).filter(|&x| whole(x, 0.0, f64::from(i32::MAX))).map(|x| x as i32).collect();
            if ends_with.is_empty() || ends_with.len() != ids.len() {
                return Err(at("'ends_with' must be a list of token ids".into()));
            }
            if out.iter().any(|p| p.ends_with == ends_with) {
                return Err(at("another reading has the same 'ends_with'".into()));
            }
            let back = num_or(o, "back", 0.0).map_err(at)?;
            if !whole(back, 0.0, ends_with.len() as f64 - 1.0) {
                return Err(at("'back' counts tokens before the prompt's last, inside 'ends_with'".into()));
            }
            let dir = Direction::parse(o, hidden).map_err(at)?;
            out.push(Self { ends_with, back: back as u64, dir, name });
        }
        Ok(out)
    }
}

impl SteerPatch {
    /// Parses a patch file and checks it against what the patcher's firmware takes.
    pub fn parse(json: &str) -> Result<Self, String> {
        let val = parse_json(json).map_err(|e| format!("not JSON ({e})"))?;
        if val.get("format").and_then(JsonValue::as_str) != Some(FORMAT) {
            return Err(format!("not a patch file of format '{FORMAT}'"));
        }
        if val.get("weights").is_some() {
            return Err("use --weight-patch for weight patches, with a separate file for --steer".into());
        }
        let (hidden, x_base) = (num(&val, "hidden")?, num(&val, "x_base")?);
        if !whole(hidden, 1.0, fw::MAX_HIDDEN as f64) {
            return Err(format!("'hidden' is {hidden}: a whole number from 1 to {}", fw::MAX_HIDDEN));
        }
        if !whole(x_base, 0.0, 255.0) {
            return Err("'x_base' must be a whole number from 0 to 255".into());
        }
        let hidden = hidden as usize;
        let st = val.get("steer").ok_or("no 'steer' section")?;
        let list = st.get("layers").and_then(JsonValue::as_array).ok_or("'steer.layers' must be an array")?;
        if list.is_empty() || list.len() as u64 > fw::MAX_STEER_LAYERS {
            return Err(format!("{} layers: from 1 to {}", list.len(), fw::MAX_STEER_LAYERS));
        }
        let mut layers: Vec<Layer> = Vec::with_capacity(list.len());
        for l in list {
            let n = num(l, "layer")?;
            if !whole(n, 0.0, 65_535.0) {
                return Err("a layer's 'layer' must be a whole number".into());
            }
            let n = n as u64;
            if layers.iter().any(|x| x.layer == n) {
                return Err(format!("layer {n} is named twice"));
            }
            layers.push(Layer { layer: n, dir: Direction::parse(l, hidden).map_err(|e| format!("layer {n}: {e}"))? });
        }
        let trigger_layer = num_or(st, "trigger_layer", layers[0].layer as f64)?;
        let trigger = layers
            .iter()
            .position(|l| l.layer as f64 == trigger_layer)
            .ok_or_else(|| format!("'steer.trigger_layer' {trigger_layer} is not one of the patch's layers"))?;
        let prompt = Reading::parse_all(st, hidden)?;
        let thr = layers[trigger].dir.threshold;
        let rule = match st.get("rule") {
            None => RuleSpec { alpha: 1.0, release: thr, ramp: 0.0, hold: None },
            Some(r) => {
                let hold = match r.get("hold") {
                    None => None,
                    Some(h) if h.as_str() == Some("request") => None,
                    Some(h) => match h.as_f64() {
                        Some(x) if whole(x, 0.0, f64::from(fw::HOLD_FOREVER - 1)) => Some(x as u32),
                        _ => return Err("'steer.rule.hold' is a token count or \"request\"".into()),
                    },
                };
                RuleSpec { alpha: num_or(r, "alpha", 1.0)?, release: num_or(r, "release", thr)?, ramp: num_or(r, "ramp", 0.0)?, hold }
            }
        };
        let (alpha_min, alpha_max) = match st.get("alpha_range").map(|r| (r.as_array(), r)) {
            None => (-0.5, 1.5),
            Some((Some([lo, hi]), _)) => match (lo.as_f64(), hi.as_f64()) {
                (Some(lo), Some(hi)) => (lo, hi),
                _ => return Err("'steer.alpha_range' is [lowest, highest]".into()),
            },
            Some(_) => return Err("'steer.alpha_range' is [lowest, highest]".into()),
        };
        if !(alpha_min.is_finite() && alpha_max.is_finite()) || alpha_min > 0.0 || alpha_max < 0.0 || alpha_min < -DOSE_LIMIT || alpha_max > DOSE_LIMIT {
            return Err(format!("'steer.alpha_range' must hold 0 and lie inside -{DOSE_LIMIT} .. {DOSE_LIMIT}"));
        }
        if !(alpha_min..=alpha_max).contains(&rule.alpha) {
            return Err(format!("'steer.rule.alpha' {} lies outside the patch's range {alpha_min} .. {alpha_max}", rule.alpha));
        }
        if rule.release > thr {
            return Err("'steer.rule.release' must not be above the trigger layer's threshold".into());
        }
        if !(0.0..=2.0 * DOSE_LIMIT).contains(&rule.ramp) {
            return Err(format!("'steer.rule.ramp' must lie in 0 .. {}", 2.0 * DOSE_LIMIT));
        }
        let name = text(&val, "name").unwrap_or_else(|| "patch".to_string());
        let patch = Self {
            title: text(&val, "title").unwrap_or_else(|| name.clone()),
            what: text(&val, "what").unwrap_or_default(),
            base_label: text(st, "base_label").unwrap_or_else(|| "base".to_string()),
            target_label: text(st, "target_label").unwrap_or_else(|| "target".to_string()),
            model: text(&val, "model").unwrap_or_default(),
            name,
            hidden: hidden as u64,
            x_base: x_base as i32,
            layers,
            trigger,
            prompt,
            rule,
            alpha_min,
            alpha_max,
        };
        if !patch.rule_fixed().valid() || !patch.threshold_fits() {
            return Err("the rule's thresholds do not fit the patcher's fixed-point form (is 'x_base' the hidden states' exponent base?)".into());
        }
        Ok(patch)
    }

    /// The buffer a patcher core is given, after its control table: one direction row per layer,
    /// then one per prompt reading.
    pub fn weight_bytes(&self) -> Vec<u8> {
        let rows = self.layers.iter().map(|l| &l.dir).chain(self.prompt.iter().map(|p| &p.dir));
        rows.flat_map(|d| d.weights.iter().map(|&w| w as u8)).collect()
    }

    /// The direction rows of that buffer.
    pub fn rows(&self) -> u64 {
        (self.layers.len() + self.prompt.len()) as u64
    }

    /// Which prompt reading a prompt of these tokens takes (the longest ending that matches),
    /// `None`: the trigger layer's own reading, of the prompt's last token.
    pub fn reading_of(&self, prompt_ids: &[i32]) -> Option<usize> {
        (0..self.prompt.len()).filter(|&i| prompt_ids.ends_with(&self.prompt[i].ends_with)).max_by_key(|&i| self.prompt[i].ends_with.len())
    }

    /// The prompt row the verdict of mode auto is taken on, for a prompt of `len` tokens with
    /// reading `reading`.
    // TODO(rusty-bends-overhaul): for a prompt that ends in the reading's tokens the row is a row
    // of the prompt (`back < ends_with.len() <= len`).
    pub fn verdict_row(&self, reading: Option<usize>, len: u64) -> u64 {
        let back = reading.and_then(|i| self.prompt.get(i)).map_or(0, |p| p.back);
        len.saturating_sub(1 + back)
    }

    /// The direction a prompt's reading is taken against.
    pub fn prompt_dir(&self, reading: Option<usize>) -> &Direction {
        reading.and_then(|i| self.prompt.get(i)).map_or(&self.layers[self.trigger].dir, |p| &p.dir)
    }

    /// The cosine between a prompt reading's direction and the one the projection takes out: a
    /// dose `a` moves the reading by `-a (h . r) cos`.
    pub fn cos_to_trigger(&self, d: &Direction) -> f64 {
        let r = &self.layers[self.trigger].dir.direction;
        r.iter().zip(&d.direction).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
    }

    /// The thresholds of the prompt readings, each in units of its own product.
    pub fn reads_fixed(&self) -> [i32; fw::MAX_STEER_READS as usize] {
        let mut out = [0; fw::MAX_STEER_READS as usize];
        for (o, p) in out.iter_mut().zip(&self.prompt) {
            *o = self.raw(&p.dir, p.dir.threshold);
        }
        out
    }

    /// Does every prompt reading's threshold keep its value in the patcher's fixed-point form?
    fn threshold_fits(&self) -> bool {
        self.prompt.iter().all(|p| (p.dir.threshold / self.unit_of(&p.dir)).abs() < f64::from(i32::MAX))
    }

    /// The real `h . r` one unit of a core's product with direction `d` stands for.
    fn unit_of(&self, d: &Direction) -> f64 {
        twin::x_unit(self.x_base) * d.w_unit
    }

    fn raw(&self, d: &Direction, x: f64) -> i32 {
        (x / self.unit_of(d)).round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
    }

    /// The real `h . r` one unit of a core's product of layer `l` stands for.
    pub fn unit(&self, l: usize) -> f64 {
        self.unit_of(&self.layers[l].dir)
    }

    /// The real `h . r` of a product the core returned for layer `l`.
    pub fn reading(&self, l: usize, raw: i32) -> f32 {
        (f64::from(raw) * self.unit(l)) as f32
    }

    /// The real `h . r` of a product the core returned for the prompt's reading.
    pub fn prompt_reading(&self, reading: Option<usize>, raw: i32) -> f32 {
        (f64::from(raw) * self.unit_of(self.prompt_dir(reading))) as f32
    }

    /// The real `|h|` of a sum-of-squares word the core returned.
    pub fn norm(&self, word: u32) -> f32 {
        ((f64::from(word) * f64::from(1u32 << fw::SR_NORM_SHIFT)).sqrt() * twin::x_unit(self.x_base)) as f32
    }

    /// The rule as the firmware takes it: thresholds in units of the trigger layer's product,
    /// doses in fixed point.
    // TODO(rusty-bends-overhaul): THR_OFF never ends above THR_ON for a file with release <=
    // threshold (rounding and the clamp to i32 keep the order), and the dose is inside
    // +-ALPHA_LIMIT.
    pub fn rule_fixed(&self) -> SteerRule {
        let d = &self.layers[self.trigger].dir;
        let on = self.raw(d, d.threshold);
        SteerRule {
            on,
            off: self.raw(d, self.rule.release).min(on),
            alpha: dose_fixed(self.rule.alpha),
            ramp: (self.rule.ramp * f64::from(fw::ALPHA_ONE)).round().clamp(0.0, 2.0 * f64::from(fw::ALPHA_LIMIT)) as u32,
            hold: self.rule.hold.unwrap_or(fw::HOLD_FOREVER),
        }
    }

    /// The layer numbers, in the order of the direction rows.
    pub fn layer_numbers(&self) -> Vec<u64> {
        self.layers.iter().map(|l| l.layer).collect()
    }
}

// ---------------------------------------------------------------------------------------------
// The live control
// ---------------------------------------------------------------------------------------------

/// Who sets the dose while steering is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// The patch's rule, run by the NIC core on each token's reading.
    Auto,
    /// The dose the control names, for every token.
    Manual,
}

impl Mode {
    pub fn word(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Manual => "manual",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Mode::Auto),
            "manual" => Some(Mode::Manual),
            _ => None,
        }
    }
}

/// The control state of a patch: off, or on in a mode; `alpha` is the dose of mode manual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Control {
    pub enabled: bool,
    pub mode: Mode,
    pub alpha: f64,
}

/// A change of the control: the fields a request or the admin route named.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Ask {
    pub enabled: Option<bool>,
    pub mode: Option<Mode>,
    pub alpha: Option<f64>,
}

impl Ask {
    /// Reads `{"enabled": bool, "mode": "auto" | "manual", "alpha": number}` (every field
    /// optional; nothing else is taken): a request's own `gaudium_steer`.
    pub fn parse(v: &JsonValue) -> Result<Self, String> {
        Self::parse_fields(v, false)
    }

    /// [`Self::parse`] of the admin route's body, which may also name its `model` (read there).
    pub fn parse_route(v: &JsonValue) -> Result<Self, String> {
        Self::parse_fields(v, true)
    }

    fn parse_fields(v: &JsonValue, names_model: bool) -> Result<Self, String> {
        let fields = v.as_object().ok_or("must be an object")?;
        let mut ask = Ask::default();
        for (k, x) in fields {
            match k.as_str() {
                "enabled" => ask.enabled = Some(x.as_bool().ok_or("'enabled' must be true or false")?),
                "mode" => ask.mode = Some(x.as_str().and_then(Mode::parse).ok_or("'mode' is \"auto\" or \"manual\"")?),
                "alpha" => match x.as_f64() {
                    Some(a) if a.is_finite() => ask.alpha = Some(a),
                    _ => return Err("'alpha' must be a number".into()),
                },
                "model" if names_model => {}
                other => return Err(format!("unknown field '{other}'")),
            }
        }
        Ok(ask)
    }

    pub fn is_empty(&self) -> bool {
        self.enabled.is_none() && self.mode.is_none() && self.alpha.is_none()
    }
}

/// What a request brings to steering through every run that makes its reply: its own control, and
/// the prompt boundary's verdict. A reply whose thinking budget runs out is made in two runs; the
/// second one's prompt is the first one's with the reply so far, and it keeps the first one's
/// verdict: the verdict is the prompt's, and is taken once.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub ask: Option<Ask>,
    /// `None` until a run of the reply began; then mode auto's verdict (`Some(None)`: none was
    /// taken, mode auto was not on at the prompt's end).
    verdict: Arc<Mutex<Option<Option<bool>>>>,
    /// Resolved control for a request that supplied its own `ask` (`Some`), pinned once on the
    /// first run so partial asks keep the same `enabled`/`mode`/`alpha` across resumed runs
    /// (such as a thinking-budget cut) even if live control changes in between.
    pinned: Arc<Mutex<Option<Control>>>,
    /// A run of the reply began steered, or with mode auto's probe.
    steered: Arc<AtomicBool>,
}

impl Request {
    pub fn new(ask: Option<Ask>) -> Self {
        Self { ask, ..Self::default() }
    }

    /// The control of a prompt that runs without steering, whatever the server's is.
    pub fn off() -> Self {
        Self::new(Some(Ask { enabled: Some(false), ..Ask::default() }))
    }

    /// A run of the reply begins with a dose, or finds out whether it takes one.
    pub fn set_steered(&self) {
        self.steered.store(true, Ordering::Release);
    }

    pub fn steered(&self) -> bool {
        self.steered.load(Ordering::Acquire)
    }

    /// Resolves this request's effective [`Control`] against `st`.
    /// - If `self.ask` is `None`, reads live control each time.
    /// - If `self.ask` is `Some(ask)`, resolves once and pins all three fields (`enabled`,
    ///   `mode`, `alpha`) for every subsequent run of this reply.
    // TODO(rusty-bends-overhaul): a request with `ask.is_some()` resolves against live control
    // at most once and keeps the same `(enabled, mode, alpha)` across every restart of that reply.
    pub fn resolve_control(&self, st: &Steering) -> Result<Control, String> {
        let Some(ask) = self.ask else {
            return Ok(st.control());
        };
        let mut guard = self.pinned.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ctl) = *guard {
            return Ok(ctl);
        }
        let ctl = st.control().with(&ask, &st.patch)?;
        *guard = Some(ctl);
        Ok(ctl)
    }

    /// A run of the reply begins: `None` for the first one (it takes the verdict), else what the
    /// earlier run's prompt said (a reply that began without a verdict goes on as not armed).
    // TODO(rusty-bends-overhaul): of the runs of one reply exactly the first takes a verdict, and
    // every later one steers with that verdict.
    pub fn begin_run(&self) -> Option<bool> {
        let mut v = self.verdict.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match *v {
            None => {
                *v = Some(None);
                None
            }
            Some(armed) => Some(armed == Some(true)),
        }
    }

    /// The prompt boundary's verdict of the first run.
    pub fn set_verdict(&self, armed: bool) {
        *self.verdict.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Some(armed));
    }
}

impl Control {
    /// The control a patch starts with: off, and set to its rule.
    pub fn initial(p: &SteerPatch) -> Self {
        Self { enabled: false, mode: Mode::Auto, alpha: p.rule.alpha }
    }

    /// This control with the fields `ask` names, or why the patch does not take them (a dose
    /// outside its range).
    // TODO(rusty-bends-overhaul): a control that comes out of here has its dose inside the
    // patch's range (so inside +-DOSE_LIMIT); a refused ask changes nothing.
    pub fn with(&self, ask: &Ask, p: &SteerPatch) -> Result<Self, String> {
        let mut c = *self;
        if let Some(a) = ask.alpha {
            if !a.is_finite() || !(p.alpha_min..=p.alpha_max).contains(&a) {
                return Err(format!("'alpha' {a} lies outside the patch's range {} .. {}", p.alpha_min, p.alpha_max));
            }
            c.alpha = a;
        }
        if let Some(m) = ask.mode {
            c.mode = m;
        }
        if let Some(e) = ask.enabled {
            c.enabled = e;
        }
        Ok(c)
    }

    /// What a lane of the patcher is told for this control: the firmware's mode, and the dose of
    /// mode manual.
    // TODO(rusty-bends-overhaul): a control that is off always gives mode OFF with dose 0 (the
    // control table then holds 0 for the lane), and a dose is only ever given in mode MANUAL.
    pub fn lane(&self) -> (u32, i32) {
        match (self.enabled, self.mode) {
            (false, _) => (fw::SM_OFF, 0),
            (true, Mode::Manual) => (fw::SM_MANUAL, dose_fixed(self.alpha)),
            (true, Mode::Auto) => (fw::SM_AUTO, 0),
        }
    }
}

/// A patch this process has read, with its live control. Engines and the server share it: the
/// control outlives an engine load (a server that releases the card when idle keeps the setting).
#[derive(Debug)]
pub struct Steering {
    pub patch: SteerPatch,
    control: Mutex<Control>,
    /// Changes of the control so far (what the patcher's thread compares to see one).
    version: AtomicU64,
}

impl Steering {
    pub fn new(patch: SteerPatch) -> Self {
        let control = Mutex::new(Control::initial(&patch));
        Self { patch, control, version: AtomicU64::new(0) }
    }

    pub fn control(&self) -> Control {
        *self.control.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    /// Changes the live control (the admin route): the new control, or why it is refused.
    pub fn set(&self, ask: &Ask) -> Result<Control, String> {
        let mut c = self.control.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let next = c.with(ask, &self.patch)?;
        if next != *c {
            *c = next;
            self.version.fetch_add(1, Ordering::AcqRel);
        }
        Ok(next)
    }
}

/// Whose patch: the file, and the served model it steers (`None`: a model loaded without a server
/// id). Two models that name one file each have a control of their own.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Source {
    pub path: PathBuf,
    pub model: Option<String>,
}

impl Source {
    pub fn new(path: &Path, model: Option<&str>) -> Self {
        Self { path: path.to_path_buf(), model: model.map(str::to_string) }
    }
}

static LOADED: OnceLock<Mutex<HashMap<Source, Arc<Steering>>>> = OnceLock::new();

fn loaded_files() -> std::sync::MutexGuard<'static, HashMap<Source, Arc<Steering>>> {
    LOADED.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The patch of `src` with its model's control; its file is read once per path and process.
pub fn load(src: &Source) -> Result<Arc<Steering>, String> {
    if let Some(s) = loaded(src) {
        return Ok(s);
    }
    let path = &src.path;
    let json = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let s = Arc::new(Steering::new(SteerPatch::parse(&json).map_err(|e| format!("{}: {e}", path.display()))?));
    Ok(Arc::clone(loaded_files().entry(src.clone()).or_insert(s)))
}

/// The patch of `src` with its model's control, if this process has read the file (for any model:
/// a server reads every file at its start).
// TODO(rusty-bends-overhaul): two sources share a control only if they are the same file and the
// same model.
pub fn loaded(src: &Source) -> Option<Arc<Steering>> {
    let mut files = loaded_files();
    if let Some(s) = files.get(src) {
        return Some(Arc::clone(s));
    }
    let patch = files.iter().find(|(k, _)| k.path == src.path).map(|(_, s)| s.patch.clone())?;
    Some(Arc::clone(files.entry(src.clone()).or_insert_with(|| Arc::new(Steering::new(patch)))))
}

// ---------------------------------------------------------------------------------------------
// Where the projection is applied
// ---------------------------------------------------------------------------------------------

/// Whether the decode step of an engine family applies the projection, and if not, why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApplyStatus {
    pub wired: bool,
    pub why: &'static str,
}

/// The answer of every engine family and backend (`direct`: true for Direct-SCAL workers, false
/// for stock graph engines). An exhaustive match over [`ModelFamily`] so a new family cannot
/// compile without declaring both backends. Where the projection is not wired, a load with
/// `--steer` reads and reports only and no token changes; `/props`, the Web UI and per-request
/// `gaudium_steer` say so truthfully.
// TODO(rusty-bends-overhaul): `wired` is true iff the selected `(family, direct)` backend
// actually applies the projection kernel to residuals in its decode and prefill steps.
pub fn apply_status_for(family: ModelFamily, direct: bool) -> ApplyStatus {
    const KERNEL: &str = "the projection kernel is not in this engine's decode step yet: steering reads and reports, the tokens are not changed (#369)";
    const DIRECT_ONLY: &str = "the projection kernel is wired on the Direct engine only; this stock engine only reads and reports, so tokens are not changed (#369)";
    match (family, direct) {
        // Gemma 4 applies the projection on both Direct and stock (`engine/gemma4_steer.rs`).
        (ModelFamily::Gemma4, _) => ApplyStatus { wired: true, why: "" },
        // Qwen3 / Qwen3.5 / Qwen3.6, Qwen4-MoE, Muse Glimmer, and Inkling 2 apply the projection on Direct only.
        (ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe, true) => ApplyStatus { wired: true, why: "" },
        (ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe, false) => ApplyStatus { wired: false, why: DIRECT_ONLY },
        (ModelFamily::Qwen4Moe, true) => ApplyStatus { wired: true, why: "" },
        (ModelFamily::Qwen4Moe, false) => ApplyStatus { wired: false, why: DIRECT_ONLY },
        (ModelFamily::MuseGlimmer, true) => ApplyStatus { wired: true, why: "" },
        (ModelFamily::MuseGlimmer, false) => ApplyStatus { wired: false, why: DIRECT_ONLY },
        (ModelFamily::Inkling2, true) => ApplyStatus { wired: true, why: "" },
        (ModelFamily::Inkling2, false) => ApplyStatus { wired: false, why: DIRECT_ONLY },
        // Not wired on either backend yet.
        (ModelFamily::Gemma4Assistant | ModelFamily::Qwen3Moe, _) => ApplyStatus { wired: false, why: KERNEL },
    }
}

/// The host's reference of the projection: `h' = h - alpha * (h . r) * r` in f32, for a unit
/// direction `r`. What a device kernel is compared with.
pub fn project(h: &mut [f32], r: &[f32], alpha: f32) -> f32 {
    let dot: f32 = h.iter().zip(r).map(|(&a, &b)| a * b).sum();
    let k = alpha * dot;
    for (x, &d) in h.iter_mut().zip(r) {
        *x -= k * d;
    }
    dot
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) use crate::base64::encode as b64;

    fn dir(hidden: usize, seed: usize) -> Vec<f32> {
        (0..hidden).map(|i| (((i * 37 + seed * 101) % 23) as f32 - 11.0) / 7.0).collect()
    }

    /// A patch file of `layers` (their numbers), each with a direction of its own.
    pub(crate) fn file(hidden: usize, layers: &[u64], steer_extra: &str) -> String {
        let ls: Vec<String> = layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let bytes: Vec<u8> = dir(hidden, i).iter().flat_map(|x| x.to_le_bytes()).collect();
                format!("{{\"layer\":{l},\"direction\":\"{}\",\"mean_base\":2.0,\"std_base\":1.5,\"mean_target\":10.0}}", b64(&bytes))
            })
            .collect();
        format!(
            "{{\"format\":\"{FORMAT}\",\"name\":\"dimmer\",\"title\":\"Refusal dimmer\",\"model\":\"m\",\"hidden\":{hidden},\"x_base\":128,\"steer\":{{\"layers\":[{}]{steer_extra}}}}}",
            ls.join(",")
        )
    }

    #[test]
    fn a_patch_file_is_read_back() {
        let p = SteerPatch::parse(&file(24, &[14, 30, 28], ",\"trigger_layer\":30,\"base_label\":\"harmless\",\"target_label\":\"refusal\"")).unwrap();
        assert_eq!((p.hidden, p.x_base, p.layers.len(), p.trigger), (24, 128, 3, 1));
        assert_eq!(p.layer_numbers(), vec![14, 30, 28]);
        assert_eq!((p.name.as_str(), p.title.as_str(), p.target_label.as_str()), ("dimmer", "Refusal dimmer", "refusal"));
        // the direction is made a unit vector; its byte form keeps it
        let n: f32 = p.layers[0].dir.direction.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5);
        assert!(p.layers.iter().all(|l| l.dir.quant_cos > 0.99 && l.dir.weights.len() == 24));
        assert_eq!(p.weight_bytes().len(), 72);
        // the threshold is the midpoint unless named; the rule latches at dose 1 by default
        assert_eq!(p.layers[1].dir.threshold, 6.0);
        assert_eq!(p.rule, RuleSpec { alpha: 1.0, release: 6.0, ramp: 0.0, hold: None });
        assert_eq!((p.alpha_min, p.alpha_max), (-0.5, 1.5));
        let r = p.rule_fixed();
        assert!(r.valid());
        assert_eq!((r.alpha, r.ramp, r.hold, r.on), (256, 0, fw::HOLD_FOREVER, r.off));
        // a threshold in the core's units, and back
        assert!((f64::from(r.on) * p.unit(1) - 6.0).abs() <= p.unit(1));
    }

    #[test]
    fn a_reading_of_the_core_is_the_real_projection() {
        let p = SteerPatch::parse(&file(24, &[5], "")).unwrap();
        // a hidden row of BF16 values, through the firmware's arithmetic
        let h: Vec<f32> = (0..24).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.75).collect();
        let row: Vec<u8> = h.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let (cells, sat) = twin::steer_cells(&[vec![row.as_slice()]], &p.layers[0].dir.weights, 24, p.x_base);
        assert_eq!(sat, 0);
        let want: f32 = h.iter().zip(&p.layers[0].dir.direction).map(|(a, b)| a * b).sum();
        let norm: f32 = h.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((p.reading(0, cells[0][0].dot) - want).abs() < 0.05 * norm, "{} vs {want}", p.reading(0, cells[0][0].dot));
        assert!((p.norm(cells[0][0].norm) - norm).abs() < 0.02 * norm, "{} vs {norm}", p.norm(cells[0][0].norm));
    }

    /// A `steer.prompt` member with a reading per (ending, back).
    pub(crate) fn readings(hidden: usize, list: &[(&[i32], u64)]) -> String {
        let one = |(i, (ends, back)): (usize, &(&[i32], u64))| {
            let bytes: Vec<u8> = dir(hidden, 5 + i).iter().flat_map(|x| x.to_le_bytes()).collect();
            format!("{{\"name\":\"form {i}\",\"ends_with\":{ends:?},\"back\":{back},\"direction\":\"{}\",\"mean_base\":1.0,\"std_base\":2.0,\"mean_target\":21.0}}", b64(&bytes))
        };
        format!(",\"prompt\":[{}]", list.iter().enumerate().map(one).collect::<Vec<_>>().join(","))
    }

    #[test]
    fn a_prompt_takes_the_reading_of_its_ending() {
        let plain = SteerPatch::parse(&file(24, &[3, 9], "")).unwrap();
        assert!(plain.prompt.is_empty());
        assert_eq!((plain.reading_of(&[1, 2, 3]), plain.verdict_row(None, 3), plain.rows()), (None, 2, 2));
        let p = SteerPatch::parse(&file(24, &[3, 9], &readings(24, &[(&[7, 8], 0), (&[5, 7, 8], 1)]))).unwrap();
        // the longest ending that matches; none: the trigger layer's own, of the last token
        assert_eq!(p.reading_of(&[1, 7, 8]), Some(0));
        assert_eq!(p.reading_of(&[1, 5, 7, 8]), Some(1));
        assert_eq!((p.reading_of(&[7, 8, 1]), p.reading_of(&[8]), p.reading_of(&[])), (None, None, None));
        assert_eq!((p.verdict_row(None, 4), p.verdict_row(Some(0), 4), p.verdict_row(Some(1), 4)), (3, 3, 2));
        // the readings' direction rows follow the layers', and each threshold is in its own unit
        let w = p.weight_bytes();
        assert_eq!((p.rows(), w.len()), (4, 4 * 24));
        assert_eq!(&w[3 * 24..], p.prompt[1].dir.weights.iter().map(|&x| x as u8).collect::<Vec<u8>>());
        let thr = p.reads_fixed();
        assert!((p.prompt_reading(Some(1), thr[1]) - 11.0).abs() < 0.01, "{}", p.prompt_reading(Some(1), thr[1]));
        assert_eq!((thr[2], thr[3]), (0, 0));
        assert_eq!(p.prompt_dir(None), &p.layers[p.trigger].dir);
        assert!((p.cos_to_trigger(p.prompt_dir(None)) - 1.0).abs() < 1e-6);
        // refused: no ending, two the same, a token outside the ending, more than the core holds
        for (bad, what) in [
            (readings(24, &[(&[], 0)]), "ends_with"),
            (readings(24, &[(&[-1], 0)]), "ends_with"),
            (readings(24, &[(&[7], 0), (&[7], 0)]), "same"),
            (readings(24, &[(&[7, 8], 2)]), "back"),
            (readings(24, &[(&[1], 0), (&[2], 0), (&[3], 0), (&[4], 0), (&[5], 0)]), "at most 4"),
            (readings(8, &[(&[7], 0)]), "bytes"),
            (",\"prompt\":3".to_string(), "array"),
        ] {
            let e = SteerPatch::parse(&file(24, &[3], &bad)).unwrap_err();
            assert!(e.contains(what), "{what}: {e}");
        }
    }

    #[test]
    fn files_the_patcher_cannot_take_are_refused() {
        let good = file(24, &[3, 4], "");
        assert!(SteerPatch::parse(&good).is_ok());
        assert!(SteerPatch::parse("[]").unwrap_err().contains("format"));
        assert!(SteerPatch::parse(&good.replace(FORMAT, "gaudium-probes-1")).unwrap_err().contains("format"));
        assert!(SteerPatch::parse(&good.replace("\"hidden\":24", "\"hidden\":25")).unwrap_err().contains("bytes"));
        assert!(SteerPatch::parse(&good.replace("\"hidden\":24", "\"hidden\":9000")).unwrap_err().contains("hidden"));
        assert!(SteerPatch::parse(&good.replace("\"x_base\":128", "\"x_base\":300")).unwrap_err().contains("x_base"));
        assert!(SteerPatch::parse(&good.replace("\"layer\":4", "\"layer\":3")).unwrap_err().contains("twice"));
        assert!(SteerPatch::parse(&good.replace("\"std_base\":1.5", "\"std_base\":0")).unwrap_err().contains("std_base"));
        assert!(SteerPatch::parse(&good.replace("\"mean_target\":10.0", "\"mean_target\":1e999")).unwrap_err().contains("mean_target"));
        assert!(SteerPatch::parse(&good.replace("\"steer\":{", "\"weights\":[],\"steer\":{")).unwrap_err().contains("weight patches"));
        assert!(SteerPatch::parse(&file(8, &(0..17).collect::<Vec<u64>>(), "")).unwrap_err().contains("17 layers"));
        assert!(SteerPatch::parse(&file(8, &[], "")).unwrap_err().contains("0 layers"));
        for (extra, what) in [
            (",\"trigger_layer\":9", "trigger_layer"),
            (",\"rule\":{\"alpha\":2.0}", "rule.alpha"),
            (",\"rule\":{\"release\":7.0}", "release"),
            (",\"rule\":{\"ramp\":-1}", "ramp"),
            (",\"rule\":{\"hold\":\"always\"}", "hold"),
            (",\"rule\":{\"hold\":1.5}", "hold"),
            (",\"alpha_range\":[0.5,1.0]", "alpha_range"),
            (",\"alpha_range\":[-9,1.0]", "alpha_range"),
            (",\"alpha_range\":[0]", "alpha_range"),
        ] {
            let e = SteerPatch::parse(&file(24, &[3, 4], extra)).unwrap_err();
            assert!(e.contains(what), "{extra}: {e}");
        }
        // a direction of all zeros, and one a byte row does not hold
        let zero = b64(&vec![0u8; 96]);
        let one_layer = file(24, &[3], "");
        let start = one_layer.find("\"direction\":\"").unwrap() + 13;
        let end = start + one_layer[start..].find('"').unwrap();
        assert!(SteerPatch::parse(&format!("{}{zero}{}", &one_layer[..start], &one_layer[end..])).unwrap_err().contains("zero"));
        // a direction with one large value among many small ones is still held by a byte row:
        // the rounding costs at most half a unit per value
        let mut flat = vec![0.01f32; 4096];
        flat[7] = 3.0;
        let bytes: Vec<u8> = flat.iter().flat_map(|x| x.to_le_bytes()).collect();
        let big = file(4096, &[3], "");
        let start = big.find("\"direction\":\"").unwrap() + 13;
        let end = start + big[start..].find('"').unwrap();
        let p = SteerPatch::parse(&format!("{}{}{}", &big[..start], b64(&bytes), &big[end..])).unwrap();
        assert!(p.layers[0].dir.quant_cos > 0.93 && p.layers[0].dir.quant_cos < 0.99, "{}", p.layers[0].dir.quant_cos);
        assert_eq!(p.layers[0].dir.weights[7], 127);
    }

    #[test]
    fn a_rule_of_the_file_reaches_the_firmware_in_its_units() {
        let p = SteerPatch::parse(&file(24, &[3, 4], ",\"trigger_layer\":4,\"rule\":{\"alpha\":0.9,\"release\":4.0,\"ramp\":0.25,\"hold\":3},\"alpha_range\":[-1,2]")).unwrap();
        let r = p.rule_fixed();
        assert!(r.valid());
        assert_eq!((r.alpha, r.ramp, r.hold), (230, 64, 3));
        assert!(r.off < r.on);
        assert!((f64::from(r.off) * p.unit(1) - 4.0).abs() <= p.unit(1));
        assert_eq!((p.alpha_min, p.alpha_max), (-1.0, 2.0));
    }

    #[test]
    fn doses_stay_inside_what_the_firmware_takes() {
        assert_eq!(dose_fixed(1.0), 256);
        assert_eq!(dose_fixed(-0.5), -128);
        assert_eq!(dose_fixed(0.9), 230);
        for x in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1e30, -1e30, 4.0, -4.0, 4.01] {
            assert!(twin::steer_dose_ok(dose_fixed(x)), "{x}");
        }
        assert_eq!(dose_fixed(f64::NAN), 0);
        assert_eq!(dose_fixed(99.0), fw::ALPHA_LIMIT);
        assert_eq!(dose_real(384), 1.5);
        assert_eq!(DOSE_LIMIT, 4.0);
    }

    #[test]
    fn the_control_is_off_until_it_is_turned_on_and_takes_only_doses_of_the_patch() {
        let s = Steering::new(SteerPatch::parse(&file(24, &[3], "")).unwrap());
        let c = s.control();
        assert_eq!(c, Control { enabled: false, mode: Mode::Auto, alpha: 1.0 });
        assert_eq!(c.lane(), (fw::SM_OFF, 0));
        assert_eq!(s.version(), 0);
        // on, in the rule's hands
        let c = s.set(&Ask { enabled: Some(true), ..Ask::default() }).unwrap();
        assert_eq!(c.lane(), (fw::SM_AUTO, 0));
        assert_eq!(s.version(), 1);
        // the same again is no change
        s.set(&Ask { enabled: Some(true), ..Ask::default() }).unwrap();
        assert_eq!(s.version(), 1);
        // manual, with a dose
        let c = s.set(&Ask { mode: Some(Mode::Manual), alpha: Some(0.5), ..Ask::default() }).unwrap();
        assert_eq!(c.lane(), (fw::SM_MANUAL, 128));
        // a dose outside the patch's range is refused and changes nothing
        let v = s.version();
        for a in [1.6, -0.51, f64::NAN, f64::INFINITY] {
            assert!(s.set(&Ask { alpha: Some(a), enabled: Some(false), ..Ask::default() }).is_err(), "{a}");
        }
        assert_eq!((s.version(), s.control()), (v, c));
        // off is off in every mode, whatever the dose
        let c = s.set(&Ask { enabled: Some(false), ..Ask::default() }).unwrap();
        assert_eq!(c.lane(), (fw::SM_OFF, 0));
        assert_eq!(c.alpha, 0.5);
        // a request's own ask leaves the live control as it is
        let mine = s.control().with(&Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }, &s.patch).unwrap();
        assert_eq!(mine.lane(), (fw::SM_AUTO, 0));
        assert!(!s.control().enabled);
    }

    #[test]
    fn the_runs_of_one_reply_share_the_first_ones_verdict() {
        // the first run takes the verdict; a later one (a clone of the same request) has it
        for armed in [true, false] {
            let r = Request::new(None);
            assert_eq!(r.begin_run(), None);
            r.set_verdict(armed);
            assert_eq!(r.clone().begin_run(), Some(armed));
            assert_eq!(r.begin_run(), Some(armed));
        }
        // a reply that began without a verdict (mode manual, or off) goes on as not armed
        let r = Request::new(Some(Ask { enabled: Some(true), ..Ask::default() }));
        assert_eq!((r.begin_run(), r.clone().begin_run()), (None, Some(false)));
        // another request takes its own
        assert_eq!(Request::new(r.ask).begin_run(), None);
    }

    #[test]
    fn two_models_of_one_file_have_a_control_each() {
        let path = std::env::temp_dir().join(format!("gaudium-steer-{}.json", std::process::id()));
        let (a, b) = (Source::new(&path, Some("a")), Source::new(&path, Some("b")));
        assert!(loaded(&a).is_none());
        std::fs::write(&path, file(24, &[3], "")).unwrap();
        // the server reads the file at its start, for no model; each model then has its control
        load(&Source::new(&path, None)).unwrap();
        std::fs::remove_file(&path).unwrap();
        let (sa, sb) = (loaded(&a).unwrap(), load(&b).unwrap());
        sa.set(&Ask { enabled: Some(true), ..Ask::default() }).unwrap();
        assert!(sa.control().enabled && !sb.control().enabled);
        assert!(Arc::ptr_eq(&sa, &load(&a).unwrap()) && Arc::ptr_eq(&sb, &loaded(&b).unwrap()));
    }

    #[test]
    fn an_ask_names_only_its_fields() {
        let j = |s: &str| parse_json(s).unwrap();
        assert_eq!(Ask::parse(&j("{}")).unwrap(), Ask::default());
        assert!(Ask::default().is_empty());
        assert_eq!(
            Ask::parse_route(&j("{\"enabled\":true,\"mode\":\"manual\",\"alpha\":0.75,\"model\":\"m\"}")).unwrap(),
            Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(0.75) }
        );
        for bad in ["[]", "true", "{\"enabled\":1}", "{\"mode\":\"on\"}", "{\"alpha\":\"1\"}", "{\"alpha\":1e999}", "{\"dose\":1}", "{\"model\":\"m\"}"] {
            assert!(Ask::parse(&j(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_projection_takes_the_dose_of_the_direction_out() {
        let p = SteerPatch::parse(&file(24, &[3], "")).unwrap();
        let r = &p.layers[0].dir.direction;
        let h0: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let dot0: f32 = h0.iter().zip(r).map(|(a, b)| a * b).sum();
        for alpha in [0.0f32, 0.5, 1.0, 1.5, -0.5] {
            let mut h = h0.clone();
            assert!((project(&mut h, r, alpha) - dot0).abs() < 1e-5);
            let after: f32 = h.iter().zip(r).map(|(a, b)| a * b).sum();
            assert!((after - (1.0 - alpha) * dot0).abs() < 1e-4, "{alpha}");
            // only the part along r moved
            let moved: f32 = h.iter().zip(&h0).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            assert!((moved - (alpha * dot0).abs()).abs() < 1e-4, "{alpha}");
        }
        let mut h = h0.clone();
        project(&mut h, r, 0.0);
        assert_eq!(h, h0);
    }

    #[test]
    fn every_family_says_whether_its_step_applies_the_projection() {
        use ModelFamily::*;
        let cases = [
            (Gemma4, true, true),
            (Gemma4, false, true),
            (Gemma4Assistant, true, false),
            (Gemma4Assistant, false, false),
            (Qwen3, true, true),
            (Qwen3, false, false),
            (Qwen35Dense, true, true),
            (Qwen35Dense, false, false),
            (Qwen35Moe, true, true),
            (Qwen35Moe, false, false),
            (Qwen3Moe, true, false),
            (Qwen3Moe, false, false),
            (Qwen4Moe, true, true),
            (Qwen4Moe, false, false),
            (Inkling2, true, true),
            (Inkling2, false, false),
            (MuseGlimmer, true, true),
            (MuseGlimmer, false, false),
        ];
        for (f, direct, want_wired) in cases {
            let s = apply_status_for(f, direct);
            assert_eq!(s.wired, want_wired, "{f:?} direct={direct}");
            assert!(s.wired || !s.why.is_empty(), "{f:?} direct={direct}");
            if s.wired {
                assert!(s.why.is_empty(), "{f:?} direct={direct}");
            }
        }
    }
}

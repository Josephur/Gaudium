//! The front options of the features built on the NIC cores, and of the capture of the step
//! tensors they read. All opt-in and off by default; taken before the mode, like
//! `--nic-firmware`.
//!
//! | option | meaning |
//! |---|---|
//! | `--context-radar` | a NIC core keeps a summary of every chunk of the context and scores each decode step's queries against them |
//! | `--draft-radar-width off\|shadow` | record radar observations at DSpine width decisions |
//! | `--context-radar-layer <l>` | the full-attention layer whose keys and queries the radar reads |
//! | `--mind-reader <probes file>` | a NIC core runs the file's linear probes on the hidden state of every generated token |
//! | `--tap-capture <dir>` | write the tapped step tensors of every decode step to `<dir>/taps.bin` (a tool for choosing layers and training probes; needs no firmware) |
//! | `--tap-capture-tensors <a,b,..>` | the step tensors to capture (`L<l>_out`: a layer's output rows; `L<l>_qb`: an attention layer's query block) |

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::verified as v;

pub const RADAR_FLAG: &str = "--context-radar";
pub const DRAFT_RADAR_WIDTH_FLAG: &str = "--draft-radar-width";
pub const RADAR_LAYER_FLAG: &str = "--context-radar-layer";
pub const PROBES_FLAG: &str = "--mind-reader";
pub const CAPTURE_FLAG: &str = "--tap-capture";
pub const CAPTURE_TENSORS_FLAG: &str = "--tap-capture-tensors";
pub const RECORDER_FLAG: &str = "--flight-recorder-nic";

/// The capture file of engine load `load` of this process (0 for the first): a process that
/// loads an engine again (a server after an idle release, or with another model) writes a new
/// file and leaves the earlier ones as they are.
pub fn capture_file_name(load: u64) -> String {
    match load {
        0 => "taps.bin".to_string(),
        n => format!("taps-{}.bin", n + 1),
    }
}

/// What the options asked for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    pub radar: bool,
    pub draft_radar_shadow: bool,
    pub radar_layer: Option<u64>,
    /// The probes file of the mind reader.
    pub probes_file: Option<PathBuf>,
    pub capture_dir: Option<PathBuf>,
    pub capture_tensors: Vec<String>,
    /// The circuit breaker's scan on a NIC core (`--circuit-breaker-nic`; set by `main` from the
    /// breaker's options).
    pub watchdog: bool,
    /// The flight recorder on a NIC core (`--flight-recorder-nic`): a feature of the device, not
    /// of a model's decode steps.
    pub recorder: bool,
}

impl Options {
    /// Does any option ask an engine to tap its decode steps?
    pub fn any(&self) -> bool {
        self.radar || self.probes_file.is_some() || self.capture_dir.is_some() || self.watchdog
    }
}

/// A step tensor a feature reads: a layer's output rows (the hidden state after the layer) or an
/// attention layer's query block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapKind {
    Hidden,
    Query,
}

/// The layer and kind of the step tensor `name` (`L<l>_out` or `L<l>_qb`).
pub fn parse_tensor(name: &str) -> Option<(u64, TapKind)> {
    let rest = name.strip_prefix('L')?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let layer: u64 = rest[..digits].parse().ok()?;
    match &rest[digits..] {
        "_out" => Some((layer, TapKind::Hidden)),
        "_qb" => Some((layer, TapKind::Query)),
        _ => None,
    }
}

/// The front options as they are taken (any order, before the mode).
#[derive(Default, Debug)]
pub struct FrontOptions {
    o: Options,
    layer_given: bool,
    tensors_given: bool,
}

impl FrontOptions {
    /// Takes one option (and its value) from `args[1..]`, and returns whether it took one.
    /// Later arguments are never looked at.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        let Some(name) = args.get(1).cloned() else {
            return Ok(false);
        };
        if name == RADAR_FLAG {
            self.o.radar = true;
            args.remove(1);
            return Ok(true);
        }
        if name == RECORDER_FLAG {
            self.o.recorder = true;
            args.remove(1);
            return Ok(true);
        }
        if ![DRAFT_RADAR_WIDTH_FLAG, RADAR_LAYER_FLAG, PROBES_FLAG, CAPTURE_FLAG, CAPTURE_TENSORS_FLAG].contains(&name.as_str()) {
            return Ok(false);
        }
        let value = match args.get(2) {
            Some(v) if !v.is_empty() && !v.starts_with("--") => v.clone(),
            _ => return Err(format!("{name} needs a value")),
        };
        match name.as_str() {
            DRAFT_RADAR_WIDTH_FLAG => {
                self.o.draft_radar_shadow = match value.as_str() {
                    "off" => false,
                    "shadow" => true,
                    _ => return Err(format!("{name} expects off or shadow, got '{value}'")),
                };
            }
            RADAR_LAYER_FLAG => {
                self.o.radar_layer = Some(
                    value
                        .parse()
                        .map_err(|_| format!("{RADAR_LAYER_FLAG} expects a layer number, got '{value}'"))?,
                );
                self.layer_given = true;
            }
            PROBES_FLAG => self.o.probes_file = Some(PathBuf::from(value)),
            CAPTURE_FLAG => self.o.capture_dir = Some(PathBuf::from(value)),
            _ => {
                for t in value.split(',') {
                    if parse_tensor(t).is_none() {
                        return Err(format!("{CAPTURE_TENSORS_FLAG}: '{t}' is not L<layer>_out or L<layer>_qb"));
                    }
                    if !self.o.capture_tensors.iter().any(|x| x == t) {
                        self.o.capture_tensors.push(t.to_string());
                    }
                }
                self.tensors_given = true;
            }
        }
        args.drain(1..3);
        Ok(true)
    }

    /// The options, or why they do not go together.
    pub fn finish(self) -> Result<Options, String> {
        if self.o.draft_radar_shadow && !self.o.radar {
            return Err(format!("{DRAFT_RADAR_WIDTH_FLAG} shadow needs {RADAR_FLAG}"));
        }
        if self.layer_given && !self.o.radar {
            return Err(format!("{RADAR_LAYER_FLAG} needs {RADAR_FLAG}"));
        }
        if self.tensors_given != self.o.capture_dir.is_some() {
            return Err(format!("{CAPTURE_FLAG} <dir> and {CAPTURE_TENSORS_FLAG} <list> go together"));
        }
        Ok(self.o)
    }
}

static OPTIONS: OnceLock<Options> = OnceLock::new();

/// Sets the options for every engine this process loads. Called once from `main`.
pub fn configure(o: Options) {
    let _ = OPTIONS.set(o);
}

/// The options of this process (all off unless `main` set them).
pub fn get() -> &'static Options {
    static NONE: OnceLock<Options> = OnceLock::new();
    OPTIONS.get().unwrap_or_else(|| NONE.get_or_init(Options::default))
}

static SEVERAL_MODELS: AtomicBool = AtomicBool::new(false);

/// Says that this process serves several models (a server with more than one). Called once by
/// the server before it loads any; a process that never calls it serves one model.
pub fn set_several_models(several: bool) {
    SEVERAL_MODELS.store(several, Ordering::Relaxed);
}

/// A feature asked for that a model is served without, and why: the server shows it in `/props`
/// and the Web UI, so that a feature is never silently absent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unavailable {
    /// The feature's flag (`--context-radar`, `--mind-reader`).
    pub flag: &'static str,
    pub why: String,
}

/// What the engine load running now left off (cleared by [`begin_load`]).
static LOAD_NOTES: Mutex<Vec<Unavailable>> = Mutex::new(Vec::new());

/// Starts the record of what one engine load leaves off. The server calls it before a load and
/// reads [`load_notes`] after it; loads of one process do not overlap.
pub fn begin_load() {
    LOAD_NOTES.lock().unwrap().clear();
}

/// What the last engine load left off.
pub fn load_notes() -> Vec<Unavailable> {
    LOAD_NOTES.lock().unwrap().clone()
}

/// The load's decision for one feature it was asked for (`verified::nc_feature_use`): `Ok(true)`
/// runs it, `Ok(false)` serves the model without it (noted for [`load_notes`]), `Err` fails the
/// load. `fit`: the answer of `nc_feature`; `shape_ok`: the model fits the feature; `why`: the
/// reason it cannot run, used when it does not.
pub fn decide(flag: &'static str, fit: v::NcFeature, shape_ok: bool, why: String) -> Result<bool, String> {
    match decide_with(SEVERAL_MODELS.load(Ordering::Relaxed), flag, fit, shape_ok, why) {
        Ok(Some(u)) => {
            eprintln!("[nic] {} is off for this model: {}", u.flag, u.why);
            LOAD_NOTES.lock().unwrap().push(u);
            Ok(false)
        }
        Ok(None) => Ok(true),
        Err(e) => Err(e),
    }
}

/// [`decide`] for a process that serves several models or one: `Ok(None)` runs the feature,
/// `Ok(Some(..))` leaves it off, `Err` fails the load.
fn decide_with(several: bool, flag: &'static str, fit: v::NcFeature, shape_ok: bool, why: String) -> Result<Option<Unavailable>, String> {
    let u = v::nc_feature_use(fit, shape_ok, several);
    if v::nc_use_runs(u) {
        Ok(None)
    } else if v::nc_use_off(u) {
        Ok(Some(Unavailable { flag, why }))
    } else {
        Err(why)
    }
}

/// For an engine that has no step taps: a feature asked for is off for its models on a server of
/// several models (and says so), and fails the load otherwise (`decide`); the capture, a tool,
/// always fails it.
pub fn untapped_engine(engine: &str) -> Result<(), String> {
    let o = get();
    if o.radar {
        decide(
            RADAR_FLAG,
            v::NcFeature::NfEngine,
            true,
            format!("{RADAR_FLAG} is not supported by the {engine} engine (it reads the Qwen3 engine's attention layers)"),
        )?;
    }
    if o.draft_radar_shadow {
        decide(
            DRAFT_RADAR_WIDTH_FLAG,
            v::NcFeature::NfEngine,
            true,
            format!("{DRAFT_RADAR_WIDTH_FLAG} shadow needs the Qwen3 DSpine verify loop, not the {engine} engine"),
        )?;
    }
    if o.probes_file.is_some() {
        decide(
            PROBES_FLAG,
            v::NcFeature::NfEngine,
            true,
            format!("{PROBES_FLAG} is not supported by the {engine} engine (it reads the Qwen3 engine's decode steps)"),
        )?;
    }
    if o.watchdog {
        let flag = crate::circuit_breaker::NIC_FLAG;
        decide(
            flag,
            v::NcFeature::NfEngine,
            true,
            format!("{flag} is not supported by the {engine} engine (it reads the Qwen3 engine's decode steps)"),
        )?;
    }
    if o.capture_dir.is_some() {
        return Err(format!("{CAPTURE_FLAG} is not supported by the {engine} engine"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_that_cannot_take_a_feature_is_served_without_it_only_beside_other_models() {
        use v::NcFeature::*;
        let d = |several, fit, shape_ok| decide_with(several, RADAR_FLAG, fit, shape_ok, "why".to_string());
        let off = Ok(Some(Unavailable { flag: RADAR_FLAG, why: "why".to_string() }));
        // it runs wherever it fits
        assert_eq!(d(false, NfOn, true), Ok(None));
        assert_eq!(d(true, NfOn, true), Ok(None));
        // a reason of the model: off beside other models, the load fails alone
        for (fit, shape_ok) in [(NfEngine, true), (NfLanes, true), (NfOn, false)] {
            assert_eq!(d(true, fit, shape_ok), off);
            assert_eq!(d(false, fit, shape_ok), Err("why".to_string()));
        }
        // cores that do not answer fail the load everywhere (today's choice, not a law)
        assert_eq!(d(true, NfNoCores, true), Err("why".to_string()));
        assert_eq!(d(false, NfNoCores, true), Err("why".to_string()));
    }

    #[test]
    fn every_engine_load_has_its_own_capture_file() {
        assert_eq!(capture_file_name(0), "taps.bin");
        assert_eq!(capture_file_name(1), "taps-2.bin");
        assert_eq!(capture_file_name(9), "taps-10.bin");
    }

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn take_all(mut a: Vec<String>) -> Result<(Options, Vec<String>), String> {
        let mut f = FrontOptions::default();
        while f.take_one(&mut a)? {}
        Ok((f.finish()?, a))
    }

    #[test]
    fn options_are_taken_before_the_mode_only() {
        let (o, rest) = take_all(v(&["gaudium", RADAR_FLAG, RADAR_LAYER_FLAG, "47", "--serve", RADAR_FLAG])).unwrap();
        assert!(o.radar && o.radar_layer == Some(47));
        assert_eq!(rest, v(&["gaudium", "--serve", RADAR_FLAG]));
        let (o, rest) = take_all(v(&["gaudium", "--generate", "--prompt", RADAR_FLAG])).unwrap();
        assert!(!o.any());
        assert_eq!(rest.len(), 4);
    }

    #[test]
    fn radar_width_shadow_requires_explicit_radar_in_either_flag_order() {
        for flags in [
            [RADAR_FLAG, DRAFT_RADAR_WIDTH_FLAG, "shadow"],
            [DRAFT_RADAR_WIDTH_FLAG, "shadow", RADAR_FLAG],
        ] {
            let mut args = v(&["gaudium"]);
            args.extend(v(&flags));
            args.extend(v(&["--serve"]));
            let (o, rest) = take_all(args).unwrap();
            assert!(o.radar && o.draft_radar_shadow);
            assert_eq!(rest, v(&["gaudium", "--serve"]));
        }
        let (off, _) = take_all(v(&["gaudium", DRAFT_RADAR_WIDTH_FLAG, "off"])).unwrap();
        assert_eq!(off, Options::default());
        assert!(take_all(v(&["gaudium", DRAFT_RADAR_WIDTH_FLAG, "shadow"])).is_err());
        assert!(take_all(v(&["gaudium", DRAFT_RADAR_WIDTH_FLAG, "--serve"])).is_err());
        assert!(take_all(v(&["gaudium", RADAR_FLAG, DRAFT_RADAR_WIDTH_FLAG, "on"])).is_err());
    }

    #[test]
    fn capture_names_its_tensors() {
        let (o, _) = take_all(v(&["gaudium", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, "L47_out,L35_qb,L47_out"])).unwrap();
        assert_eq!(o.capture_dir, Some(PathBuf::from("/x")));
        assert_eq!(o.capture_tensors, v(&["L47_out", "L35_qb"]));
        assert!(take_all(v(&["gaudium", CAPTURE_FLAG, "/x"])).is_err());
        assert!(take_all(v(&["gaudium", CAPTURE_TENSORS_FLAG, "L1_out"])).is_err());
        assert!(take_all(v(&["gaudium", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, "L1_kcache"])).is_err());
        assert!(take_all(v(&["gaudium", RADAR_LAYER_FLAG, "3"])).is_err());
        assert!(take_all(v(&["gaudium", RADAR_FLAG, RADAR_LAYER_FLAG, "x"])).is_err());
        assert!(take_all(v(&["gaudium", RADAR_LAYER_FLAG])).is_err());
    }

    #[test]
    fn the_mind_reader_names_its_probes_file() {
        let (o, rest) = take_all(v(&["gaudium", PROBES_FLAG, "/m/probes.json", "--serve"])).unwrap();
        assert_eq!(o.probes_file, Some(PathBuf::from("/m/probes.json")));
        assert!(o.any() && !o.radar);
        assert_eq!(rest, v(&["gaudium", "--serve"]));
        assert!(take_all(v(&["gaudium", PROBES_FLAG])).is_err());
        assert!(take_all(v(&["gaudium", PROBES_FLAG, "--serve"])).is_err());
    }

    #[test]
    fn the_recorder_is_a_device_feature() {
        let (o, rest) = take_all(v(&["gaudium", RECORDER_FLAG, "--serve"])).unwrap();
        assert!(o.recorder && !o.any());
        assert_eq!(rest, v(&["gaudium", "--serve"]));
    }

    #[test]
    fn tensor_names() {
        assert_eq!(parse_tensor("L47_out"), Some((47, TapKind::Hidden)));
        assert_eq!(parse_tensor("L3_qb"), Some((3, TapKind::Query)));
        assert_eq!(parse_tensor("L_out"), None);
        assert_eq!(parse_tensor("s0_L3_qb"), None);
        assert_eq!(parse_tensor("L3_P"), None);
    }
}

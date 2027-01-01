//! The front options of the features built on the NIC cores, and of the capture of the step
//! tensors they read. All opt-in and off by default; taken before the mode.
//!
//! | option | meaning |
//! |---|---|
//! | `--context-radar` | a NIC core keeps a summary of every chunk of the context and scores each decode step's queries against them |
//! | `--context-radar-layer <l>` | the full-attention layer (on a looped trunk: the application of a global layer) whose keys and queries the radar reads |
//! | `--mind-reader <probes file>` | a NIC core runs the file's linear probes on the hidden state of every generated token, for every model the file was made for; a Direct engine makes the probes of every other model itself |
//! | `--mind-reader <model id>=<probes file>` | the probes of one model (repeatable; before or beside the file for every model) |
//! | `--mind-reader` or `--mind-reader auto` / `on` | no file: a Direct engine makes the model's probes itself at its first load and keeps them beside the model (`<model id>=on` or `<model id>=auto` for one model; `off` or `<model id>=off` leaves it off) |
//! | `--steer <patch file>` | a NIC core reads how far every generated token's hidden rows point along the file's directions and runs its dose rule, for every model the file fits |
//! | `--steer <model id>=<patch file>` | the patch of one model (repeatable; before or beside the file for every model) |
//! | `--tap-capture <dir>` | write the tapped step tensors of every decode step to `<dir>/taps.bin` (a tool for choosing layers and training probes; needs no firmware) |
//! | `--tap-capture-tensors <a,b,..>` | the step tensors to capture (`L<l>_out`: a layer's output rows; `L<l>_qb`: an attention layer's query block; `A<a>_out` / `A<a>_qb`: the same of application `a` of a looped trunk). `steer_prompt` and `prompt_logits` name rows of the prompt instead ([`PromptCapture`]) |

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::decisions as v;

pub const OBSERVATORY_FLAG: &str = "--observatory";
pub const TRACE_FLAG: &str = "--observatory-trace";
pub const RADAR_FLAG: &str = "--context-radar";
pub const RADAR_LAYER_FLAG: &str = "--context-radar-layer";
pub const PROBES_FLAG: &str = "--mind-reader";
/// In place of a probes file: the engine makes the model's probes itself (a file of this very
/// name is given as `./auto`).
pub const PROBES_AUTO: &str = "auto";

/// Whether `path` asks for the model's own calibrated probes instead of naming a file.
pub fn probes_auto(path: &std::path::Path) -> bool {
    path.as_os_str() == PROBES_AUTO
}
/// In place of a probes file: turn the mind reader on (a file of this very name is given as
/// `./on`).
pub const PROBES_ON: &str = "on";

/// Whether `path` turns the mind reader on instead of naming a file.
pub fn probes_on(path: &std::path::Path) -> bool {
    path.as_os_str() == PROBES_ON
}
/// In place of a probes file: leave the mind reader off for this model (a file of this very
/// name is given as `./off`).
pub const PROBES_OFF: &str = "off";

/// Whether `path` leaves the mind reader off for a model instead of naming a file.
pub fn probes_off(path: &std::path::Path) -> bool {
    path.as_os_str() == PROBES_OFF
}
pub const CAPTURE_FLAG: &str = "--tap-capture";
pub const CAPTURE_TENSORS_FLAG: &str = "--tap-capture-tensors";
/// The tensors of `--tap-capture-tensors` that belong to a prompt and not to a decode step: the hidden
/// row steering mode auto reads of it, and the logits row of the reply's first token.
pub const STEER_PROMPT: &str = "steer_prompt";
pub const PROMPT_LOGITS: &str = "prompt_logits";
pub const STEER_FLAG: &str = "--steer";

/// The capture file of engine load `load` of this process (0 for the first): a process that
/// loads an engine again (a server after an idle release, or with another model) writes a new
/// file and leaves the earlier ones as they are.
pub fn capture_file_name(load: u64) -> String {
    match load {
        0 => "taps.bin".to_string(),
        n => format!("taps-{}.bin", n + 1),
    }
}

/// The rows of each prompt a server writes into the directory of `--tap-capture`. The host has them
/// anyway, so no engine taps a step for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCapture {
    pub dir: PathBuf,
    /// [`STEER_PROMPT`]
    pub steer: bool,
    /// [`PROMPT_LOGITS`]
    pub logits: bool,
}

/// What the options asked for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// Direct only. Keep this separate from the graph taps in any().
    pub observatory: bool,
    pub trace: Option<PathBuf>,
    pub radar: bool,
    pub radar_layer: Option<u64>,
    /// The probes file of the mind reader for every model no file of its own is named for.
    pub probes_file: Option<PathBuf>,
    /// The probes files named for one model each (`<model id>=<file>`).
    pub probes_by_model: Vec<(String, PathBuf)>,
    /// The steering patch for every model no file of its own is named for, and the files named
    /// for one model each (`<model id>=<file>`).
    pub steer_file: Option<PathBuf>,
    pub steer_by_model: Vec<(String, PathBuf)>,
    pub capture_dir: Option<PathBuf>,
    pub capture_tensors: Vec<String>,
    /// The prompt rows of the capture. `capture_dir` is unset where no step tensor is asked for.
    pub prompt_capture: Option<PromptCapture>,
}

impl Options {
    /// Does any option ask an engine to tap its decode steps?
    pub fn any(&self) -> bool {
        self.radar || self.asks_probes() || self.asks_steer() || self.capture_dir.is_some()
    }

    /// Whether steering was asked for, for some model.
    pub fn asks_steer(&self) -> bool {
        self.steer_file.is_some() || !self.steer_by_model.is_empty()
    }

    /// The steering patch of model `id` (as [`Options::probes_for`]).
    pub fn steer_for(&self, id: Option<&str>) -> Option<Source> {
        let own = id.and_then(|id| self.steer_by_model.iter().find(|(m, _)| m == id).map(|(_, p)| p));
        own.or(self.steer_file.as_ref()).map(|p| Source::new(p, id))
    }

    /// Whether the mind reader was asked for, for some model.
    pub fn asks_probes(&self) -> bool {
        self.probes_file.as_deref().is_some_and(|p| !probes_off(p))
            || self.probes_by_model.iter().any(|(_, p)| !probes_off(p))
    }

    /// Whether the mind reader starts turned off for model `id` (`--mind-reader <id>=off`,
    /// `--mind-reader off` without an override for `id`, or `<other>=on` switches without a shared
    /// file).
    pub fn probes_off_for(&self, id: &str) -> bool {
        match self.probes_by_model.iter().find(|(m, _)| m == id) {
            Some((_, p)) => probes_off(p),
            None => {
                self.probes_file.as_deref().is_some_and(probes_off)
                    || (self.probes_file.is_none()
                        && !self.probes_by_model.is_empty()
                        && self
                            .probes_by_model
                            .iter()
                            .all(|(_, p)| probes_on(p) || probes_off(p)))
            }
        }
    }

    fn shared_probes(&self, id: Option<&str>) -> Option<PathBuf> {
        let shared = self.probes_file.as_deref().filter(|p| !probes_off(p))?;
        let auto = probes_auto(shared) || probes_on(shared) || id.is_some_and(makes_own_probes);
        Some(if auto { PathBuf::from(PROBES_AUTO) } else { shared.to_path_buf() })
    }

    /// The probes file of model `id` (`None`: a model loaded without a server id, as by
    /// `--generate`): the one named for it (or `None` for `<id>=off`), else the one for every
    /// model, unless that one was made for another checkpoint and the model makes its own
    /// ([`set_own_probes`]).
    // TODO(proof #1217): a file named for a model is never replaced, `<id>=off` yields `None`,
    // and no model gets probes on a server that asked for none.
    pub fn probes_for(&self, id: Option<&str>) -> Option<PathBuf> {
        if let Some((_, named)) = id.and_then(|id| self.probes_by_model.iter().find(|(m, _)| m == id)) {
            if probes_off(named) {
                return None;
            }
            if probes_on(named) {
                return Some(self.shared_probes(id).unwrap_or_else(|| PathBuf::from(PROBES_AUTO)));
            }
            if probes_auto(named) {
                return Some(PathBuf::from(PROBES_AUTO));
            }
            return Some(named.clone());
        }
        self.shared_probes(id)
    }

    /// The probes model `id` runs when its mind-reader switch on the model screen is on.
    pub fn probes_when_enabled(&self, id: Option<&str>) -> Option<PathBuf> {
        if let Some(id_str) = id {
            if self.probes_off_for(id_str) {
                if !self.asks_probes() {
                    return None;
                }
                return Some(self.shared_probes(id).unwrap_or_else(|| PathBuf::from(PROBES_AUTO)));
            }
        }
        self.probes_for(id)
    }
}

static OWN_PROBES: Mutex<std::collections::BTreeSet<String>> = Mutex::new(std::collections::BTreeSet::new());

fn own_probes() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<String>> {
    OWN_PROBES.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Default)]
struct ApartState {
    probes: std::collections::BTreeMap<String, bool>,
    several_models: Option<bool>,
    notes: Vec<Unavailable>,
}

thread_local! {
    /// Per-thread planning state inside [`planned_apart`]: keeps speculative probe,
    /// several-model, and availability-note decisions off the running server's globals.
    static APART: std::cell::RefCell<Option<ApartState>> = const { std::cell::RefCell::new(None) };
    /// When set on the current thread by [`without_options`], [`get`] returns [`Options::default`],
    /// matching a standalone child process (such as `gaudium --fp8-calibrate`).
    static CLEAR_OPTIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Per-thread tap-disable state inside [`with_configured_for`], isolating startup and
    /// speculative per-alias planning from whichever model is currently resident on the card.
    static SCOPED_DISABLED: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` on this thread with all NIC front options cleared (`Options::default()`), matching
/// a standalone child process (such as `gaudium --fp8-calibrate`) that inherits none of the
/// serving process's `--observatory`, `--context-radar`, `--mind-reader`, `--steer`, or capture
/// options.
// TODO(proof #1217): scoped child planning sees default NIC options without mutating
// process-wide `OPTIONS` or `DISABLED`, and always restores prior state on return or unwind.
pub fn without_options<T>(f: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            CLEAR_OPTIONS.set(self.0);
        }
    }
    let _back = Back(CLEAR_OPTIONS.replace(true));
    f()
}

/// `plan` with what it says about probes, model count, and availability notes kept to itself: a
/// speculative plan that nobody loads, for the model screen or registration preflight, leaves the
/// running server's globals untouched.
// TODO(proof #1217): behind it, also behind a panic, every model has the probes it had
// before, `several_models()` equals its prior value, and global `LOAD_NOTES` is never mutated.
pub fn planned_apart<T>(plan: impl FnOnce() -> T) -> T {
    struct Back(Option<ApartState>);
    impl Drop for Back {
        fn drop(&mut self) {
            APART.set(self.0.take());
        }
    }
    let _back = Back(APART.replace(Some(ApartState::default())));
    plan()
}

fn makes_own_probes(id: &str) -> bool {
    APART.with_borrow(|a| a.as_ref().and_then(|a| a.probes.get(id).copied())).unwrap_or_else(|| own_probes().contains(id))
}

/// Says whether model `id` makes its own probes where one file is named for every model: the
/// server decides it from the checkpoint before it plans the model's memory. Returns whether
/// this changed for the server.
pub fn set_own_probes(id: &str, own: bool) -> bool {
    if APART.with_borrow_mut(|a| a.as_mut().map(|a| a.probes.insert(id.to_string(), own)).is_some()) {
        return false;
    }
    let mut ids = own_probes();
    if own { ids.insert(id.to_string()) } else { ids.remove(id) }
}

/// A step tensor a feature reads: a layer's output rows (the hidden state after the layer) or an
/// attention layer's query block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapKind {
    Hidden,
    Query,
}

/// The unit and kind of the step tensor `name`: `L<l>_out` or `L<l>_qb` (a layer of a plain
/// stack), `A<a>_out` or `A<a>_qb` (an application of a looped block). Which of the two a model
/// has is its tap description's (`engine::insight::TapModel::tensor_name`).
pub fn parse_tensor(name: &str) -> Option<(u64, TapKind)> {
    let rest = name.strip_prefix('L').or_else(|| name.strip_prefix('A'))?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let layer: u64 = rest[..digits].parse().ok()?;
    match &rest[digits..] {
        // (`_R_out`: the hyper-connection residual a Qwen4-MoE layer gives, its hidden row)
        "_out" | "_R_out" => Some((layer, TapKind::Hidden)),
        "_qb" => Some((layer, TapKind::Query)),
        _ => None,
    }
}

/// The front options as they are taken (any order, before the mode).
/// `<model id>=<file>`: the id and the file; `None` for a plain file (a path, which may hold
/// `=` after a `/`).
fn split_model(value: &str) -> Option<(&str, &str)> {
    let (id, file) = value.split_once('=')?;
    (!id.is_empty() && !id.contains('/') && !file.is_empty()).then_some((id, file))
}

#[derive(Default, Debug)]
pub struct FrontOptions {
    o: Options,
    layer_given: bool,
    tensors_given: bool,
    steer_prompt: bool,
    prompt_logits: bool,
}

impl FrontOptions {
    /// Whether the capture taken so far is of prompt rows alone, which asks nothing of an engine.
    // TODO(proof #1217): false as soon as one step tensor is named.
    pub fn captures_prompts_only(&self) -> bool {
        (self.steer_prompt || self.prompt_logits) && self.o.capture_tensors.is_empty()
    }

    /// Whether the options taken so far ask for at least one NIC-core tap (radar, observatory, or
    /// mind reader). `--mind-reader off` or `<id>=off` alone asks for none.
    pub fn asks_taps(&self) -> bool {
        self.o.radar || self.o.observatory || self.o.asks_probes()
    }

    /// Takes one option (and its value) from `args[1..]`, and returns whether it took one.
    /// Later arguments are never looked at.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        self.take_one_before(args, |_| false)
    }

    /// The caller owns command words. An optional probes file may not
    /// consume one. Required option values have no such ambiguity.
    pub fn take_one_before(
        &mut self,
        args: &mut Vec<String>,
        starts_command: impl Fn(&str) -> bool,
    ) -> Result<bool, String> {
        let Some(name) = args.get(1).cloned() else {
            return Ok(false);
        };
        if name == OBSERVATORY_FLAG {
            if self.o.observatory {
                return Err("choose one observatory mode".into());
            }
            self.o.observatory = true;
            args.remove(1);
            return Ok(true);
        }
        if name == RADAR_FLAG {
            self.o.radar = true;
            args.remove(1);
            return Ok(true);
        }
        if ![TRACE_FLAG, RADAR_LAYER_FLAG, PROBES_FLAG, STEER_FLAG, CAPTURE_FLAG, CAPTURE_TENSORS_FLAG].contains(&name.as_str()) {
            return Ok(false);
        }
        let value = match args.get(2) {
            Some(v) if !v.is_empty() && !v.starts_with("--")
                && !(name == PROBES_FLAG && starts_command(v)) => v.clone(),
            // the mind reader alone: every model's probes are its own calibration
            _ if name == PROBES_FLAG => {
                if self.o.probes_file.is_some() {
                    return Err(format!("{PROBES_FLAG}: one probes file for every model; name the others <model id>=<file>"));
                }
                self.o.probes_file = Some(PathBuf::from(PROBES_AUTO));
                args.remove(1);
                return Ok(true);
            }
            _ => return Err(format!("{name} needs a value")),
        };
        match name.as_str() {
            TRACE_FLAG => {
                if self.o.observatory {
                    return Err("choose one observatory mode and one output path".into());
                }
                self.o.trace = Some(PathBuf::from(value));
                self.o.observatory = true;
            }
            RADAR_LAYER_FLAG => {
                self.o.radar_layer = Some(
                    value
                        .parse()
                        .map_err(|_| format!("{RADAR_LAYER_FLAG} expects a layer number, got '{value}'"))?,
                );
                self.layer_given = true;
            }
            PROBES_FLAG => match split_model(&value) {
                Some((id, file)) => {
                    if self.o.probes_by_model.iter().any(|(m, _)| m == id) {
                        return Err(format!("{PROBES_FLAG}: probes for model '{id}' named twice"));
                    }
                    self.o.probes_by_model.push((id.to_string(), PathBuf::from(file)));
                }
                None if self.o.probes_file.is_some() => {
                    return Err(format!("{PROBES_FLAG}: one probes file for every model; name the others <model id>=<file>"))
                }
                None => self.o.probes_file = Some(PathBuf::from(value)),
            },
            STEER_FLAG => match split_model(&value) {
                Some((id, file)) => {
                    if self.o.steer_by_model.iter().any(|(m, _)| m == id) {
                        return Err(format!("{STEER_FLAG}: a patch for model '{id}' named twice"));
                    }
                    self.o.steer_by_model.push((id.to_string(), PathBuf::from(file)));
                }
                None if self.o.steer_file.is_some() => {
                    return Err(format!("{STEER_FLAG}: one patch file for every model; name the others <model id>=<file>"))
                }
                None => self.o.steer_file = Some(PathBuf::from(value)),
            },
            CAPTURE_FLAG => self.o.capture_dir = Some(PathBuf::from(value)),
            _ => {
                for t in value.split(',') {
                    match t {
                        STEER_PROMPT => self.steer_prompt = true,
                        PROMPT_LOGITS => self.prompt_logits = true,
                        _ => {}
                    }
                    if matches!(t, STEER_PROMPT | PROMPT_LOGITS) {
                        continue;
                    }
                    if parse_tensor(t).is_none() {
                        return Err(format!("{CAPTURE_TENSORS_FLAG}: '{t}' is not L<layer>_out, L<layer>_R_out, L<layer>_qb, A<application>_out, A<application>_qb, {STEER_PROMPT} or {PROMPT_LOGITS}"));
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
    // TODO(proof #1217): a capture directory is left to the step taps exactly when a step
    // tensor is named, and to the prompt rows exactly when one of theirs is.
    pub fn finish(mut self) -> Result<Options, String> {
        if self.layer_given && !self.o.radar {
            return Err(format!("{RADAR_LAYER_FLAG} needs {RADAR_FLAG}"));
        }
        if self.tensors_given != self.o.capture_dir.is_some() {
            return Err(format!("{CAPTURE_FLAG} <dir> and {CAPTURE_TENSORS_FLAG} <list> go together"));
        }
        if self.steer_prompt && !self.o.asks_steer() {
            return Err(format!("{CAPTURE_TENSORS_FLAG} {STEER_PROMPT} needs {STEER_FLAG}"));
        }
        if self.steer_prompt || self.prompt_logits {
            let only = self.captures_prompts_only();
            let dir = if only { self.o.capture_dir.take() } else { self.o.capture_dir.clone() };
            self.o.prompt_capture = dir.map(|dir| PromptCapture { dir, steer: self.steer_prompt, logits: self.prompt_logits });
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
pub fn configured() -> &'static Options {
    static NONE: OnceLock<Options> = OnceLock::new();
    OPTIONS.get().unwrap_or_else(|| NONE.get_or_init(Options::default))
}

// The server selects a subset only between owners, under card_op. Keep
// immutable references for readers and bound the cache to sixteen variants:
// bits 0..=2 disable radar/observatory/mind-reader; bit 3 marks an active model
// selection where mind-reader is enabled even if startup left `<id>=off`.
const ENABLE_OFF_PROBES: u8 = 8;
static DISABLED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn state_of(bits: u8) -> u8 {
    (bits & 7) | if bits & 4 == 0 { ENABLE_OFF_PROBES } else { 0 }
}

pub fn select_disabled(bits: u8) {
    DISABLED.store(state_of(bits), Ordering::Release);
}

/// The active disabled-tap mask for `id` when no explicit mask is passed: the last load's
/// selection, or the start option's `<id>=off` default before any load runs.
pub fn selected_disabled_for(id: &str) -> u8 {
    let state = DISABLED.load(Ordering::Acquire);
    if state != 0 {
        state & 7
    } else if configured().probes_off_for(id) {
        4
    } else {
        0
    }
}

fn subset(mut o: Options, state: u8) -> Options {
    if state & 1 != 0 { o.radar = false; o.radar_layer = None; }
    if state & 2 != 0 { o.observatory = false; }
    if state & 4 != 0 {
        o.probes_file = None;
        o.probes_by_model.clear();
    } else if state & ENABLE_OFF_PROBES != 0 && o.asks_probes() {
        let switches_only = o.probes_file.is_none()
            && !o.probes_by_model.is_empty()
            && o.probes_by_model.iter().all(|(_, p)| probes_on(p) || probes_off(p));
        for (_, p) in &mut o.probes_by_model {
            if probes_off(p) {
                *p = PathBuf::from(PROBES_ON);
            }
        }
        if switches_only || o.probes_file.as_deref().is_some_and(probes_off) {
            o.probes_file = Some(PathBuf::from(PROBES_ON));
        }
    }
    o
}

fn empty_options() -> &'static Options {
    static EMPTY: OnceLock<Options> = OnceLock::new();
    EMPTY.get_or_init(Options::default)
}

fn for_state(state: u8) -> &'static Options {
    static SETS: [OnceLock<Options>; 16] = [const { OnceLock::new() }; 16];
    SETS[(state & 15) as usize].get_or_init(|| subset(configured().clone(), state & 15))
}

/// The options for a model whose disabled-tap mask is `bits` (1 = radar, 2 = observatory,
/// 4 = mind reader).
pub fn for_disabled(bits: u8) -> &'static Options {
    if CLEAR_OPTIONS.get() {
        return empty_options();
    }
    for_state(state_of(bits))
}

/// Runs `f` on this thread with the process's configured options for model `id`:
/// [`configured`] with `id`'s startup mind-reader switch applied (`bits = 4` when `<id>=off`, else
/// `bits = 0`), without reading or mutating process-wide `DISABLED`.
pub fn with_configured_for<T>(id: &str, f: impl FnOnce() -> T) -> T {
    struct Back(Option<u8>);
    impl Drop for Back {
        fn drop(&mut self) {
            SCOPED_DISABLED.set(self.0);
        }
    }
    let state = if configured().probes_off_for(id) {
        Some(state_of(4))
    } else {
        Some(0)
    };
    let _back = Back(SCOPED_DISABLED.replace(state));
    f()
}

pub fn get() -> &'static Options {
    if CLEAR_OPTIONS.get() {
        return empty_options();
    }
    if let Some(state) = SCOPED_DISABLED.get() {
        return if state == 0 { configured() } else { for_state(state) };
    }
    let state = DISABLED.load(Ordering::Acquire);
    if state == 0 {
        return configured();
    }
    for_state(state)
}

#[test]
fn setup_only_removes_granted_taps() {
    let all = Options { radar: true, observatory: true, probes_file: Some("p".into()),
        probes_by_model: vec![("m".into(), "q".into())], ..Options::default() };
    for bits in 0..8 {
        let o = subset(all.clone(), bits);
        assert_eq!(o.radar, bits & 1 == 0);
        assert_eq!(o.observatory, bits & 2 == 0);
        assert_eq!(o.asks_probes(), bits & 4 == 0);
        assert_eq!(subset(Options::default(), bits), Options::default());
    }
}

static SEVERAL_MODELS: AtomicBool = AtomicBool::new(false);

/// Says that this process serves several models (a server with more than one). Called once by
/// the server before it loads any; a process that never calls it serves one model. Inside
/// [`planned_apart`], updates only the thread-local speculative state.
pub fn set_several_models(several: bool) {
    let scoped = APART.with_borrow_mut(|a| {
        let Some(state) = a.as_mut() else { return false };
        state.several_models = Some(several);
        true
    });
    if !scoped {
        SEVERAL_MODELS.store(several, Ordering::Relaxed);
    }
}

/// Whether this process serves several models (set by [`set_several_models`], or its scoped
/// value inside [`planned_apart`]).
pub fn several_models() -> bool {
    APART
        .with_borrow(|a| a.as_ref().and_then(|state| state.several_models))
        .unwrap_or_else(|| SEVERAL_MODELS.load(Ordering::Relaxed))
}

/// Records that the load running now serves its model without `flag`, which was asked for
/// (`engine::option_support`): the start log and `/props` say so.
pub fn note_off(flag: &'static str, why: String) {
    let _ = note(Ok(Some(Unavailable { flag, why })));
}

/// Leaves `flags`, which were asked for, off for the `model` of the load running now, all for the
/// same reason: beside other models one line of the log and `/props` name it, and a process that
/// serves this model alone ends the load with it.
pub fn leave_off(model: &str, flags: &[&'static str], why: &str) -> Result<(), String> {
    let off = left_off(several_models(), flags, why)?;
    let scoped = APART.with_borrow_mut(|a| {
        let Some(state) = a.as_mut() else { return false };
        for u in &off {
            if !state.notes.iter().any(|n| n.flag == u.flag) {
                state.notes.push(u.clone());
            }
        }
        true
    });
    if !scoped {
        let mut notes = LOAD_NOTES.lock().unwrap();
        let before = notes.len();
        for u in off {
            if !notes.iter().any(|n| n.flag == u.flag) {
                notes.push(u);
            }
        }
        if notes.len() > before {
            eprintln!("[nic] {model} is served without what was asked for: {why}");
        }
    }
    Ok(())
}

// TODO(proof #1217): a feature that was asked for runs, is noted as off, or ends the load.
fn left_off(several: bool, flags: &[&'static str], why: &str) -> Result<Vec<Unavailable>, String> {
    flags.iter().filter_map(|&flag| decide_with(several, flag, v::NcFeature::NfEngine, true, why.into()).transpose()).collect()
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

/// Records that `flag` was left off for this load with `why`, without failing a single-model load.
pub fn note_unavailable(flag: &'static str, why: String) {
    let _ = note(Ok(Some(Unavailable { flag, why })));
}

/// Whether `flag` already has an unavailable note recorded for the current load (or `planned_apart`).
pub fn has_load_note(flag: &str) -> bool {
    if let Some(found) = APART.with_borrow(|a| a.as_ref().map(|s| s.notes.iter().any(|n| n.flag == flag))) {
        return found;
    }
    LOAD_NOTES.lock().unwrap().iter().any(|n| n.flag == flag)
}

/// The load's decision for one feature it was asked for (`decisions::nc_feature_use`): `Ok(true)`
/// runs it, `Ok(false)` serves the model without it (noted for [`load_notes`]), `Err` fails the
/// load. `fit`: whether the firmware can run it; `shape_ok`: the model fits the feature; `why`: the
/// reason it cannot run, used when it does not.
pub fn decide(flag: &'static str, fit: v::NcFeature, shape_ok: bool, why: String) -> Result<bool, String> {
    note(decide_with(several_models(), flag, fit, shape_ok, why))
}

/// The load's decision for one feature an engine with step taps was asked for
/// (`decisions::it_use`): it runs where its core answers and the model's shape fits; otherwise
/// [`decide`]'s rule. `cores`: the feature's core answers; `shape_ok`: the model fits it.
pub fn decide_tapped(flag: &'static str, cores: bool, shape_ok: bool, why: String) -> Result<bool, String> {
    note(decide_tapped_with(several_models(), flag, cores, shape_ok, why))
}

fn decide_tapped_with(several: bool, flag: &'static str, cores: bool, shape_ok: bool, why: String) -> Result<Option<Unavailable>, String> {
    use_of(v::it_use(cores, shape_ok, several), flag, why)
}

fn note(d: Result<Option<Unavailable>, String>) -> Result<bool, String> {
    match d {
        Ok(Some(u)) => {
            let scoped = APART.with_borrow_mut(|a| {
                let Some(state) = a.as_mut() else { return false };
                if !state.notes.iter().any(|n| n.flag == u.flag) {
                    state.notes.push(u.clone());
                }
                true
            });
            if !scoped {
                // (a load may plan more than once; the first reason stands)
                let mut notes = LOAD_NOTES.lock().unwrap();
                if !notes.iter().any(|n| n.flag == u.flag) {
                    eprintln!("[nic] {} is off for this model: {}", u.flag, u.why);
                    notes.push(u);
                }
            }
            Ok(false)
        }
        Ok(None) => Ok(true),
        Err(e) => Err(e),
    }
}

fn use_of(u: v::NcFeatureUse, flag: &'static str, why: String) -> Result<Option<Unavailable>, String> {
    if v::nc_use_runs(u) {
        Ok(None)
    } else if v::nc_use_off(u) {
        Ok(Some(Unavailable { flag, why }))
    } else {
        Err(why)
    }
}

/// [`decide`] for a process that serves several models or one: `Ok(None)` runs the feature,
/// `Ok(Some(..))` leaves it off, `Err` fails the load.
fn decide_with(several: bool, flag: &'static str, fit: v::NcFeature, shape_ok: bool, why: String) -> Result<Option<Unavailable>, String> {
    use_of(v::nc_feature_use(fit, shape_ok, several), flag, why)
}

/// Refuses or disables NIC decode-step features (`--context-radar`, `--mind-reader`, `--steer`,
/// `--tap-capture`) for an engine that does not emit step taps.
///
/// Beside other models (`SEVERAL_MODELS == true`), non-capture flags record a load note and turn
/// off for this model; on a single-model process they fail the load cleanly. The observatory is
/// asked for server-wide and only watches, so it never fails a load: the note says it is off.
pub fn untapped_reason(engine: &str, why_suffix: &str) -> Result<(), String> {
    untapped_reason_with(get(), engine, why_suffix, |flag, why| {
        decide(flag, v::NcFeature::NfEngine, true, why)
    })?;
    if let Some(u) = observatory_off(get(), engine, why_suffix) {
        note_off(u.flag, u.why);
    }
    Ok(())
}

/// Same as [`untapped_reason`], except `--steer` is allowed because the engine applies
/// activation steering directly on its residual without step taps.
pub fn untapped_reason_allowing_steer(engine: &str, why_suffix: &str) -> Result<(), String> {
    let mut o = get().clone();
    o.steer_file = None;
    o.steer_by_model.clear();
    untapped_reason_with(&o, engine, why_suffix, |flag, why| {
        decide(flag, v::NcFeature::NfEngine, true, why)
    })?;
    if let Some(u) = observatory_off(get(), engine, why_suffix) {
        note_off(u.flag, u.why);
    }
    Ok(())
}

// TODO(proof #1217): an engine without step taps leaves a note exactly when the
// observatory was asked for.
fn observatory_off(o: &Options, engine: &str, why_suffix: &str) -> Option<Unavailable> {
    o.observatory.then(|| Unavailable {
        flag: OBSERVATORY_FLAG,
        why: format!("{OBSERVATORY_FLAG} is not supported by the {engine} engine: {why_suffix}"),
    })
}

pub fn untapped_reason_with(
    o: &Options,
    engine: &str,
    why_suffix: &str,
    mut on_feature: impl FnMut(&'static str, String) -> Result<bool, String>,
) -> Result<(), String> {
    if o.radar {
        on_feature(
            RADAR_FLAG,
            format!("{RADAR_FLAG} is not supported by the {engine} engine: {why_suffix}"),
        )?;
    }
    if o.asks_probes() {
        on_feature(
            PROBES_FLAG,
            format!("{PROBES_FLAG} is not supported by the {engine} engine: {why_suffix}"),
        )?;
    }
    if o.asks_steer() {
        on_feature(
            STEER_FLAG,
            format!("{STEER_FLAG} is not supported by the {engine} engine: {why_suffix}"),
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
    fn observatory_only_taps_direct() {
        let (o, rest) = take_all(v(&["gaudium", TRACE_FLAG, "out", "--generate"])).unwrap();
        assert!(o.observatory && !o.any());
        assert_eq!(rest, v(&["gaudium", "--generate"]));
        assert!(take_all(v(&["gaudium", TRACE_FLAG, "a", TRACE_FLAG, "b"])).is_err());
        assert!(take_all(v(&["gaudium", TRACE_FLAG, "--generate"])).is_err());
        assert!(take_all(v(&["gaudium", TRACE_FLAG, "a", OBSERVATORY_FLAG])).is_err());
        assert!(take_all(v(&["gaudium", OBSERVATORY_FLAG, TRACE_FLAG, "a"])).is_err());
        let (o, _) = take_all(v(&["gaudium", OBSERVATORY_FLAG, "--serve"])).unwrap();
        assert!(o.observatory && o.trace.is_none());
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
    fn a_capture_of_prompt_rows_asks_no_engine_for_step_taps() {
        let both = format!("{STEER_PROMPT},{PROMPT_LOGITS}");
        let (o, rest) = take_all(v(&["gaudium", STEER_FLAG, "/p", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, &both, "--serve"])).unwrap();
        assert_eq!(o.prompt_capture, Some(PromptCapture { dir: "/x".into(), steer: true, logits: true }));
        assert_eq!((o.capture_dir, o.capture_tensors, rest.len()), (None, vec![], 2));
        let (o, _) = take_all(v(&["gaudium", CAPTURE_TENSORS_FLAG, PROMPT_LOGITS, CAPTURE_FLAG, "/x"])).unwrap();
        assert!(!o.any() && o.prompt_capture.is_some_and(|c| c.logits && !c.steer));
        // beside a step tensor both parts have the directory
        let (o, _) = take_all(v(&["gaudium", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, "prompt_logits,L4_out"])).unwrap();
        assert_eq!((o.capture_dir, o.capture_tensors), (Some("/x".into()), v(&["L4_out"])));
        assert!(o.prompt_capture.is_some());
        let (o, _) = take_all(v(&["gaudium", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, "L4_out"])).unwrap();
        assert_eq!(o.prompt_capture, None);
        // the row of a steering reading needs a patch, and either name a directory
        assert!(take_all(v(&["gaudium", CAPTURE_FLAG, "/x", CAPTURE_TENSORS_FLAG, STEER_PROMPT])).unwrap_err().contains(STEER_FLAG));
        assert!(take_all(v(&["gaudium", CAPTURE_TENSORS_FLAG, PROMPT_LOGITS])).is_err());
    }

    #[test]
    fn the_mind_reader_names_its_probes_file() {
        let (o, rest) = take_all(v(&["gaudium", PROBES_FLAG, "/m/probes.json", "--serve"])).unwrap();
        assert_eq!(o.probes_file, Some(PathBuf::from("/m/probes.json")));
        assert!(o.any() && !o.radar);
        assert_eq!(rest, v(&["gaudium", "--serve"]));
    }

    #[test]
    fn the_mind_reader_without_a_file_calibrates_its_own_probes() {
        for args in [v(&["gaudium", PROBES_FLAG, "--serve"]), v(&["gaudium", PROBES_FLAG, PROBES_AUTO, "--serve"])] {
            let (o, rest) = take_all(args).unwrap();
            assert!(o.asks_probes() && o.any());
            assert!(o.probes_for(Some("a")).is_some_and(|p| probes_auto(&p)));
            assert_eq!(rest, v(&["gaudium", "--serve"]));
        }
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG])).unwrap();
        assert!(o.probes_for(None).is_some_and(|p| probes_auto(&p)));
        // one model calibrates, another has a file, a third has neither
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "a=auto", PROBES_FLAG, "b=/m/b.json"])).unwrap();
        assert!(o.probes_for(Some("a")).is_some_and(|p| probes_auto(&p)));
        assert!(o.probes_for(Some("b")).is_some_and(|p| !probes_auto(&p)));
        assert_eq!(o.probes_for(Some("c")), None);
        // a file of that name is a path
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "./auto"])).unwrap();
        assert!(o.probes_for(None).is_some_and(|p| !probes_auto(&p)));
        assert!(take_all(v(&["gaudium", PROBES_FLAG, "/x", PROBES_FLAG, "--serve"])).is_err());
    }

    #[test]
    fn a_model_the_shared_file_was_not_made_for_makes_its_own_probes() {
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "/m/p.json", PROBES_FLAG, "own-named=/m/n.json"])).unwrap();
        let auto = |id: &str| o.probes_for(Some(id)).is_some_and(|p| probes_auto(&p));
        for id in ["own-other", "own-named"] {
            assert!(set_own_probes(id, true) && !set_own_probes(id, true));
        }
        assert!(auto("own-other"));
        // a file named for the model stays, as do the models the file is for
        assert_eq!(o.probes_for(Some("own-named")), Some(PathBuf::from("/m/n.json")));
        assert_eq!(o.probes_for(Some("own-same")), Some(PathBuf::from("/m/p.json")));
        assert_eq!(o.probes_for(None), Some(PathBuf::from("/m/p.json")));
        assert_eq!(Options::default().probes_for(Some("own-other")), None, "the mind reader is off");
        for id in ["own-other", "own-named"] {
            assert!(set_own_probes(id, false));
        }
        assert!(!auto("own-other"));
        // a plan for the model screen reads what it said, and the server keeps what it had
        planned_apart(|| {
            assert!(!set_own_probes("own-other", true) && auto("own-other"));
            planned_apart(|| assert!(!auto("own-other")));
            assert!(auto("own-other"));
        });
        assert!(!auto("own-other"));
        let _ = std::panic::catch_unwind(|| planned_apart(|| { set_own_probes("own-other", true); panic!("a plan that ends") }));
        assert!(!auto("own-other") && set_own_probes("own-other", true) && set_own_probes("own-other", false));
    }

    #[test]
    fn every_model_may_have_probes_of_its_own() {
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "a=/m/a.json", PROBES_FLAG, "/m/all.json", PROBES_FLAG, "b=/m/b.json", "--serve"])).unwrap();
        assert!(o.asks_probes());
        assert_eq!(o.probes_for(Some("a")), Some(PathBuf::from("/m/a.json")));
        assert_eq!(o.probes_for(Some("b")), Some(PathBuf::from("/m/b.json")));
        assert_eq!(o.probes_for(Some("c")), Some(PathBuf::from("/m/all.json")));
        assert_eq!(o.probes_for(None), Some(PathBuf::from("/m/all.json")));
        // without a file for every model, another model has none
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "a=/m/a.json"])).unwrap();
        assert!(o.asks_probes() && o.any() && o.probes_file.is_none());
        assert_eq!(o.probes_for(Some("c")), None);
        // a path with '=' after a '/' is a path
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "/m/x=1.json"])).unwrap();
        assert_eq!(o.probes_file, Some(PathBuf::from("/m/x=1.json")));
        assert!(take_all(v(&["gaudium", PROBES_FLAG, "a=/x", PROBES_FLAG, "a=/y"])).is_err());
        assert!(take_all(v(&["gaudium", PROBES_FLAG, "/x", PROBES_FLAG, "/y"])).is_err());
    }

    #[test]
    fn steering_names_its_patch_file_for_every_model_or_for_one() {
        let (o, rest) = take_all(v(&["gaudium", STEER_FLAG, "/m/dimmer.json", "--serve"])).unwrap();
        assert_eq!(o.steer_file, Some(PathBuf::from("/m/dimmer.json")));
        assert!(o.any() && o.asks_steer() && !o.asks_probes());
        assert_eq!(rest, v(&["gaudium", "--serve"]));
        let (o, _) = take_all(v(&["gaudium", STEER_FLAG, "a=/m/a.json", STEER_FLAG, "/m/all.json", PROBES_FLAG, "/m/p.json"])).unwrap();
        assert_eq!(o.steer_for(Some("a")), Some(Source::new(std::path::Path::new("/m/a.json"), Some("a"))));
        assert_eq!(o.steer_for(Some("c")), Some(Source::new(std::path::Path::new("/m/all.json"), Some("c"))));
        assert_eq!(o.steer_for(None), Some(Source::new(std::path::Path::new("/m/all.json"), None)));
        assert_eq!(o.probes_for(Some("a")), Some(PathBuf::from("/m/p.json")));
        let (o, _) = take_all(v(&["gaudium", STEER_FLAG, "a=/m/a.json"])).unwrap();
        assert!(o.asks_steer() && o.steer_for(Some("c")).is_none());
        assert!(take_all(v(&["gaudium", STEER_FLAG])).is_err());
        assert!(take_all(v(&["gaudium", STEER_FLAG, "--serve"])).is_err());
        assert!(take_all(v(&["gaudium", STEER_FLAG, "a=/x", STEER_FLAG, "a=/y"])).is_err());
        assert!(take_all(v(&["gaudium", STEER_FLAG, "/x", STEER_FLAG, "/y"])).is_err());
    }

    #[test]
    fn a_tapped_engine_runs_a_feature_where_its_core_answers_and_the_model_fits() {
        let d = |several, cores, shape_ok| decide_tapped_with(several, RADAR_FLAG, cores, shape_ok, "why".to_string());
        let off = Ok(Some(Unavailable { flag: RADAR_FLAG, why: "why".to_string() }));
        assert_eq!(d(false, true, true), Ok(None));
        assert_eq!(d(true, true, true), Ok(None));
        assert_eq!(d(true, true, false), off);
        assert_eq!(d(false, true, false), Err("why".to_string()));
        assert_eq!(d(true, false, true), Err("why".to_string()));
        assert_eq!(d(false, false, true), Err("why".to_string()));
    }

    #[test]
    fn tensor_names() {
        assert_eq!(parse_tensor("L47_out"), Some((47, TapKind::Hidden)));
        assert_eq!(parse_tensor("L3_qb"), Some((3, TapKind::Query)));
        assert_eq!(parse_tensor("L_out"), None);
        assert_eq!(parse_tensor("s0_L3_qb"), None);
        assert_eq!(parse_tensor("L3_P"), None);
        // a Qwen4-MoE layer's hidden row is its hyper-connection residual
        assert_eq!(parse_tensor("L31_R_out"), Some((31, TapKind::Hidden)));
        assert_eq!(parse_tensor("L31_R_qb"), None);
        assert_eq!(parse_tensor("L_R_out"), None);
        // the applications of a looped trunk
        assert_eq!(parse_tensor("A35_qb"), Some((35, TapKind::Query)));
        assert_eq!(parse_tensor("A47_out"), Some((47, TapKind::Hidden)));
        assert_eq!(parse_tensor("s0_A3_qb"), None);
        assert_eq!(parse_tensor("A_out"), None);
    }

    #[test]
    fn an_engine_without_taps_says_that_the_observatory_is_off() {
        let (o, _) = take_all(v(&["gaudium", OBSERVATORY_FLAG, "--serve"])).unwrap();
        // it fails no load, alone or beside other models
        let load = untapped_reason_with(&o, "batch", "no taps", |flag, _| panic!("{flag} was decided"));
        assert!(load.is_ok());
        let u = observatory_off(&o, "batch", "no taps").unwrap();
        assert_eq!((u.flag, u.why.as_str()), (OBSERVATORY_FLAG, "--observatory is not supported by the batch engine: no taps"));
        assert_eq!(observatory_off(&Options::default(), "batch", "no taps"), None);
    }

    #[test]
    fn what_one_reason_leaves_off_is_noted_for_every_flag_or_ends_the_load() {
        let flags = [RADAR_FLAG, PROBES_FLAG, OBSERVATORY_FLAG];
        let noted = left_off(true, &flags, "no image").unwrap();
        assert_eq!(noted, flags.map(|flag| Unavailable { flag, why: "no image".into() }));
        assert_eq!(left_off(false, &flags[2..], "no image"), Err("no image".into()));
        assert_eq!((left_off(true, &[], "no image"), left_off(false, &[], "no image")), (Ok(vec![]), Ok(vec![])));
    }

    #[test]
    fn untapped_reason_refuses_solo_and_disables_beside_other_models() {
        let (o, _) = take_all(v(&["gaudium", RADAR_FLAG, PROBES_FLAG, "/m/probes.json", STEER_FLAG, "/m/patch.json"])).unwrap();
        let solo = untapped_reason_with(&o, "embedding", "no decode steps", |flag, why| {
            decide_with(false, flag, v::NcFeature::NfEngine, true, why).map(|u| u.is_none())
        });
        assert!(solo.is_err());

        let mut noted = Vec::new();
        let multi = untapped_reason_with(&o, "embedding", "no decode steps", |flag, why| {
            let res = decide_with(true, flag, v::NcFeature::NfEngine, true, why)?;
            if let Some(u) = res {
                noted.push(u.flag);
                Ok(false)
            } else {
                Ok(true)
            }
        });
        assert!(multi.is_ok());
        assert_eq!(
            noted,
            vec![RADAR_FLAG, PROBES_FLAG, STEER_FLAG]
        );

        let (cap_o, _) = take_all(v(&["gaudium", CAPTURE_FLAG, "/tmp/out", CAPTURE_TENSORS_FLAG, "L0_out"])).unwrap();
        let cap = untapped_reason_with(&cap_o, "embedding", "no decode steps", |_flag, _why| Ok(true));
        assert!(cap.is_err());
    }

    #[test]
    fn planned_apart_scopes_several_models_and_load_notes_across_return_and_panic() {
        let before = load_notes();
        planned_apart(|| {
            set_several_models(false);
            assert!(!several_models());
            planned_apart(|| {
                set_several_models(true);
                assert!(several_models());
                note_off("--speculative-flag", "speculative reason".into());
                leave_off("spec-model", &["--speculative-leave"], "speculative leave").unwrap();
            });
            assert!(!several_models());
            let panicked = std::panic::catch_unwind(|| {
                planned_apart(|| {
                    set_several_models(true);
                    note_off("--panic-flag", "panic reason".into());
                    assert!(several_models());
                    panic!("simulated speculative planner failure");
                });
            });
            assert!(panicked.is_err());
            assert!(!several_models());
        });
        assert_eq!(load_notes(), before);
    }

    #[test]
    fn without_options_scopes_get_to_default_across_return_and_panic() {
        assert!(!CLEAR_OPTIONS.get());
        without_options(|| {
            assert!(CLEAR_OPTIONS.get());
            assert_eq!(get(), &Options::default());
            let panicked = std::panic::catch_unwind(|| {
                without_options(|| {
                    assert_eq!(get(), &Options::default());
                    panic!("simulated calibration preflight panic");
                });
            });
            assert!(panicked.is_err());
            assert!(CLEAR_OPTIONS.get());
        });
        assert!(!CLEAR_OPTIONS.get());
    }

    #[test]
    fn probes_off_and_on_choose_per_model_and_follow_model_screen_toggles() {
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, PROBES_AUTO, PROBES_FLAG, "b=off", "--serve"])).unwrap();
        assert!(o.asks_probes());
        assert!(o.probes_for(Some("a")).is_some_and(|p| probes_auto(&p)));
        assert_eq!(o.probes_for(Some("b")), None);
        assert!(o.probes_when_enabled(Some("b")).is_some_and(|p| probes_auto(&p)));
        assert!(o.probes_off_for("b"));
        assert!(!o.probes_off_for("a"));
        // enabling `b` on the model screen (`disabled = 0`) turns its probes on; `disabled = 4` turns both off
        let enabled = subset(o.clone(), state_of(0));
        assert!(enabled.probes_for(Some("b")).is_some_and(|p| probes_auto(&p)));
        let disabled = subset(o.clone(), state_of(4));
        assert_eq!(disabled.probes_for(Some("a")), None);
        assert_eq!(disabled.probes_for(Some("b")), None);

        // shared file + `<id>=off` + `<id>=on`
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "/m/shared.json", PROBES_FLAG, "a=on", PROBES_FLAG, "b=off"])).unwrap();
        assert_eq!(o.probes_for(Some("a")), Some(PathBuf::from("/m/shared.json")));
        assert_eq!(o.probes_for(Some("b")), None);
        assert_eq!(o.probes_when_enabled(Some("b")), Some(PathBuf::from("/m/shared.json")));
        assert_eq!(subset(o, state_of(0)).probes_for(Some("b")), Some(PathBuf::from("/m/shared.json")));

        // global `off` + `<id>=on` (or `<id>=on` alone) calibrates only the chosen model until toggled on
        for args in [
            v(&["gaudium", PROBES_FLAG, "off", PROBES_FLAG, "a=on", "--serve"]),
            v(&["gaudium", PROBES_FLAG, "a=on", PROBES_FLAG, "b=off", "--serve"]),
            v(&["gaudium", PROBES_FLAG, "a=on", "--serve"]),
        ] {
            let (o, _) = take_all(args).unwrap();
            assert!(o.asks_probes());
            assert!(o.probes_for(Some("a")).is_some_and(|p| probes_auto(&p)));
            assert_eq!(o.probes_for(Some("b")), None);
            assert!(o.probes_off_for("b"));
            assert!(o.probes_when_enabled(Some("b")).is_some_and(|p| probes_auto(&p)));
            assert!(subset(o, state_of(0)).probes_for(Some("b")).is_some_and(|p| probes_auto(&p)));
        }

        // global `on` is an alias for automatic probes; `./on` and `./off` remain file paths
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "on", "--serve"])).unwrap();
        assert!(o.asks_probes() && o.probes_for(Some("a")).is_some_and(|p| probes_auto(&p)));
        let (o, _) = take_all(v(&["gaudium", PROBES_FLAG, "./on", PROBES_FLAG, "b=./off"])).unwrap();
        assert_eq!(o.probes_for(Some("a")), Some(PathBuf::from("./on")));
        assert_eq!(o.probes_for(Some("b")), Some(PathBuf::from("./off")));

        // `off` alone asks no NIC tap
        let mut f = FrontOptions::default();
        let mut args = v(&["gaudium", PROBES_FLAG, "b=off", "--serve"]);
        while f.take_one(&mut args).unwrap() {}
        assert!(!f.asks_taps());
        let o = f.finish().unwrap();
        assert!(!o.asks_probes());
        assert_eq!(o.probes_for(Some("b")), None);
        assert_eq!(o.probes_when_enabled(Some("b")), None);
        assert!(o.probes_off_for("b"));
        assert_eq!(subset(o, state_of(0)).probes_for(Some("b")), None);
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
    pub fn new(path: &std::path::Path, model: Option<&str>) -> Self {
        Self { path: path.to_path_buf(), model: model.map(str::to_string) }
    }

}

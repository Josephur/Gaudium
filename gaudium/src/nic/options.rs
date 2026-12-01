//! The front options of the features built on the NIC cores, and of the capture of the step
//! tensors they read. All opt-in and off by default; taken before the mode, like
//! `--nic-firmware`.
//!
//! | option | meaning |
//! |---|---|
//! | `--context-radar` | a NIC core keeps a summary of every chunk of the context and scores each decode step's queries against them |
//! | `--context-radar-layer <l>` | the full-attention layer whose keys and queries the radar reads |
//! | `--tap-capture <dir>` | write the tapped step tensors of every decode step to `<dir>/taps.bin` (a tool for choosing layers and training probes; needs no firmware) |
//! | `--tap-capture-tensors <a,b,..>` | the step tensors to capture (`L<l>_out`: a layer's output rows; `L<l>_qb`: an attention layer's query block) |

use std::path::PathBuf;
use std::sync::OnceLock;

pub const RADAR_FLAG: &str = "--context-radar";
pub const RADAR_LAYER_FLAG: &str = "--context-radar-layer";
pub const CAPTURE_FLAG: &str = "--tap-capture";
pub const CAPTURE_TENSORS_FLAG: &str = "--tap-capture-tensors";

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
    pub radar_layer: Option<u64>,
    pub capture_dir: Option<PathBuf>,
    pub capture_tensors: Vec<String>,
}

impl Options {
    /// Does any option ask an engine to tap its decode steps?
    pub fn any(&self) -> bool {
        self.radar || self.capture_dir.is_some()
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
        if ![RADAR_LAYER_FLAG, CAPTURE_FLAG, CAPTURE_TENSORS_FLAG].contains(&name.as_str()) {
            return Ok(false);
        }
        let value = match args.get(2) {
            Some(v) if !v.is_empty() && !v.starts_with("--") => v.clone(),
            _ => return Err(format!("{name} needs a value")),
        };
        match name.as_str() {
            RADAR_LAYER_FLAG => {
                self.o.radar_layer = Some(
                    value
                        .parse()
                        .map_err(|_| format!("{RADAR_LAYER_FLAG} expects a layer number, got '{value}'"))?,
                );
                self.layer_given = true;
            }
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

/// For an engine that has no step taps: fails its load when an option asks for them, so that a
/// feature is never silently absent.
pub fn refuse_for(engine: &str) -> Result<(), String> {
    let o = get();
    if o.radar {
        return Err(format!("{RADAR_FLAG} is not supported by the {engine} engine (it reads the Qwen3 engine's attention layers)"));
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
    fn tensor_names() {
        assert_eq!(parse_tensor("L47_out"), Some((47, TapKind::Hidden)));
        assert_eq!(parse_tensor("L3_qb"), Some((3, TapKind::Query)));
        assert_eq!(parse_tensor("L_out"), None);
        assert_eq!(parse_tensor("s0_L3_qb"), None);
        assert_eq!(parse_tensor("L3_P"), None);
    }
}

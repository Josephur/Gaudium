//! `--prefix-park-gb`, `--prefix-park-rows`, `--prefix-park-copy`: prefix parking, off by default.
//!
//! With `--prefix-park-gb <GiB>` an engine keeps a few prompts' prefill rows in device memory
//! beside its one served lane (`engine/park_tier.rs`), so that a conversation another one pushed
//! off the lane comes back with a device copy, not from host memory. The value is a ceiling:
//! parking is planned last and takes what the rest of the plan leaves, down to nothing, so it
//! never costs a token of context.
//!
//! The options are taken from the front of the command line, before the mode, like
//! `--no-comm-layer`: every mode works with them, and no later argument is ever taken for one.

use std::sync::OnceLock;

pub const FLAG_GB: &str = "--prefix-park-gb";
pub const FLAG_ROWS: &str = "--prefix-park-rows";
pub const FLAG_COPY: &str = "--prefix-park-copy";

/// Rows of a prompt one parking slot holds, when `--prefix-park-rows` is not given.
pub const DEFAULT_ROWS: u64 = 4096;
const MAX_GB: f64 = 64.0;
const MAX_ROWS: u64 = 1 << 20;

/// How a parked prefix is copied on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CopyPath {
    /// Ordinary device-to-device copies of the runtime.
    #[default]
    D2d,
    /// The card's idle network DMA engines (`synapse/net_edma.rs`); needs `--no-comm-layer`,
    /// and falls back to [`CopyPath::D2d`] wherever it may not be used.
    Edma,
}

impl CopyPath {
    pub fn name(self) -> &'static str {
        match self {
            Self::D2d => "d2d",
            Self::Edma => "edma",
        }
    }
}

/// What the options ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Device bytes parking may take at most.
    pub bytes: u64,
    /// Rows of a prompt one slot holds.
    pub rows: u64,
    pub copy: CopyPath,
}

/// The front options as they are taken (any order, before the mode).
#[derive(Default, Debug)]
pub struct FrontOptions {
    bytes: Option<u64>,
    rows: Option<u64>,
    copy: Option<CopyPath>,
}

impl FrontOptions {
    /// Takes one parking option and its value from `args[1..]` (right after the program name),
    /// and returns whether it took one. Later arguments are never looked at.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        let Some(name) = args.get(1).cloned() else {
            return Ok(false);
        };
        if name != FLAG_GB && name != FLAG_ROWS && name != FLAG_COPY {
            return Ok(false);
        }
        let Some(value) = args.get(2).cloned() else {
            return Err(format!("{name} needs a value"));
        };
        match name.as_str() {
            FLAG_GB => {
                let gb: f64 = value
                    .parse()
                    .map_err(|_| format!("{FLAG_GB} expects GiB, got '{value}'"))?;
                if !(gb.is_finite() && gb > 0.0 && gb <= MAX_GB) {
                    return Err(format!("{FLAG_GB} {value}: more than 0, at most {MAX_GB}"));
                }
                self.bytes = Some((gb * (1u64 << 30) as f64) as u64);
            }
            FLAG_ROWS => {
                let rows: u64 = value
                    .parse()
                    .map_err(|_| format!("{FLAG_ROWS} expects a number of rows, got '{value}'"))?;
                if rows == 0 || rows > MAX_ROWS {
                    return Err(format!("{FLAG_ROWS} {rows}: from 1 to {MAX_ROWS}"));
                }
                self.rows = Some(rows);
            }
            _ => {
                self.copy = Some(match value.as_str() {
                    "d2d" => CopyPath::D2d,
                    "edma" => CopyPath::Edma,
                    _ => return Err(format!("{FLAG_COPY} expects d2d or edma, got '{value}'")),
                });
            }
        }
        args.drain(1..3);
        Ok(true)
    }

    /// The configuration, or `None` when parking was not asked for. A knob without the size is
    /// refused.
    pub fn finish(self) -> Result<Option<Config>, String> {
        match self.bytes {
            None if self.rows.is_some() || self.copy.is_some() => {
                Err(format!("{FLAG_ROWS} and {FLAG_COPY} need {FLAG_GB} <GiB>"))
            }
            None => Ok(None),
            Some(bytes) => Ok(Some(Config {
                bytes,
                rows: self.rows.unwrap_or(DEFAULT_ROWS),
                copy: self.copy.unwrap_or_default(),
            })),
        }
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Turns parking on for every engine this process loads that can use it. Called once from
/// `main`.
pub fn configure(cfg: Config) {
    eprintln!(
        "[gaudium] prefix parking on ({FLAG_GB}): up to {:.2} GiB of device memory, slots of {} rows, copies by {}",
        cfg.bytes as f64 / (1u64 << 30) as f64,
        cfg.rows,
        cfg.copy.name()
    );
    let _ = CONFIG.set(cfg);
}

/// What `main` configured (`None`: parking is off).
pub fn config() -> Option<Config> {
    CONFIG.get().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn take_all(args: &mut Vec<String>) -> Result<Option<Config>, String> {
        let mut f = FrontOptions::default();
        while f.take_one(args)? {}
        f.finish()
    }

    #[test]
    fn options_are_taken_from_the_front_in_any_order() {
        let mut a = v(&["gaudium", FLAG_COPY, "edma", FLAG_GB, "2.5", FLAG_ROWS, "2048", "--serve", FLAG_GB, "9"]);
        let c = take_all(&mut a).unwrap().unwrap();
        assert_eq!(c.bytes, (2.5 * (1u64 << 30) as f64) as u64);
        assert_eq!((c.rows, c.copy), (2048, CopyPath::Edma));
        // a later argument that reads like the option stays where it is
        assert_eq!(a, v(&["gaudium", "--serve", FLAG_GB, "9"]));
    }

    #[test]
    fn off_by_default_with_defaults_when_on() {
        assert_eq!(take_all(&mut v(&["gaudium", "--serve"])).unwrap(), None);
        let c = take_all(&mut v(&["gaudium", FLAG_GB, "1"])).unwrap().unwrap();
        assert_eq!((c.bytes, c.rows, c.copy), (1 << 30, DEFAULT_ROWS, CopyPath::D2d));
    }

    #[test]
    fn bad_values_are_refused() {
        for bad in [
            &["gaudium", FLAG_GB][..],
            &["gaudium", FLAG_GB, "0"],
            &["gaudium", FLAG_GB, "-1"],
            &["gaudium", FLAG_GB, "65"],
            &["gaudium", FLAG_GB, "nan"],
            &["gaudium", FLAG_GB, "1", FLAG_ROWS, "0"],
            &["gaudium", FLAG_GB, "1", FLAG_COPY, "nic"],
            &["gaudium", FLAG_ROWS, "4096"],
            &["gaudium", FLAG_COPY, "edma"],
        ] {
            assert!(take_all(&mut v(bad)).is_err(), "{bad:?}");
        }
    }
}

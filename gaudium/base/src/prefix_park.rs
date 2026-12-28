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

pub mod plan;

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

/// The front options as they are taken (any order, before the mode). `--prefix-park-gb` and
/// `--prefix-park-rows` take a plain value, for every model, or `<model id>=<value>` for one
/// (given again for another); a model's own value wins over the plain one.
#[derive(Default, Debug)]
pub struct FrontOptions {
    bytes: Option<u64>,
    rows: Option<u64>,
    copy: Option<CopyPath>,
    bytes_by: Vec<(String, u64)>,
    rows_by: Vec<(String, u64)>,
}

/// `value` or `<model id>=<value>`.
fn split_model(value: &str) -> (Option<&str>, &str) {
    match value.split_once('=') {
        Some((id, v)) => (Some(id), v),
        None => (None, value),
    }
}

fn set_for(by: &mut Vec<(String, u64)>, id: &str, n: u64) {
    match by.iter_mut().find(|(m, _)| m == id) {
        Some(slot) => slot.1 = n,
        None => by.push((id.to_string(), n)),
    }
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
        let (id, raw) = split_model(&value);
        if id.is_some_and(str::is_empty) || (id.is_some() && name == FLAG_COPY) {
            return Err(format!("{name} {value}: expected <value> or <model id>=<value>"));
        }
        match name.as_str() {
            FLAG_GB => {
                let gb: f64 = raw
                    .parse()
                    .map_err(|_| format!("{FLAG_GB} expects GiB or <model id>=<GiB>, got '{value}'"))?;
                let Some(bytes) = plan::admit_gib(gb) else {
                    return Err(format!("{FLAG_GB} {value}: more than 0, at most {MAX_GB}"));
                };
                match id {
                    Some(id) => set_for(&mut self.bytes_by, id, bytes),
                    None => self.bytes = Some(bytes),
                }
            }
            FLAG_ROWS => {
                let rows: u64 = raw.parse().map_err(|_| {
                    format!("{FLAG_ROWS} expects a number of rows or <model id>=<rows>, got '{value}'")
                })?;
                if !plan::admit_rows(rows) {
                    return Err(format!("{FLAG_ROWS} {value}: from 1 to {MAX_ROWS}"));
                }
                match id {
                    Some(id) => set_for(&mut self.rows_by, id, rows),
                    None => self.rows = Some(rows),
                }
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

    /// The configuration, or `None` when parking was not asked for. A knob without a size for
    /// the same models is refused.
    pub fn finish(self) -> Result<Option<Options>, String> {
        if self.bytes.is_none() && self.bytes_by.is_empty() {
            if self.rows.is_some() || self.copy.is_some() || !self.rows_by.is_empty() {
                return Err(format!("{FLAG_ROWS} and {FLAG_COPY} need {FLAG_GB} <GiB>"));
            }
            return Ok(None);
        }
        let copy = self.copy.unwrap_or_default();
        let plain_rows = self.rows.unwrap_or(DEFAULT_ROWS);
        let mut by_model = Vec::new();
        for (id, bytes) in &self.bytes_by {
            let rows = self.rows_by.iter().find(|(m, _)| m == id).map_or(plain_rows, |&(_, r)| r);
            by_model.push((id.clone(), Config { bytes: *bytes, rows, copy }));
        }
        for (id, rows) in &self.rows_by {
            if by_model.iter().any(|(m, _)| m == id) {
                continue;
            }
            let bytes = self
                .bytes
                .ok_or_else(|| format!("{FLAG_ROWS} {id}={rows} needs {FLAG_GB} <GiB> or {FLAG_GB} {id}=<GiB>"))?;
            by_model.push((id.clone(), Config { bytes, rows: *rows, copy }));
        }
        Ok(Some(Options {
            plain: self.bytes.map(|bytes| Config { bytes, rows: plain_rows, copy }),
            by_model,
        }))
    }
}

/// What the options ask for, per model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// For every model without one of its own (`None`: those do not park).
    pub plain: Option<Config>,
    pub by_model: Vec<(String, Config)>,
}

impl Options {
    /// What model `id` is asked to park (`None` for `id`: a model loaded without a server id,
    /// as by `--generate`): its own value, else the plain one.
    pub fn for_model(&self, id: Option<&str>) -> Option<Config> {
        id.and_then(|id| self.by_model.iter().find(|(m, _)| m == id).map(|&(_, c)| c))
            .or(self.plain)
    }
}

static OPTIONS: OnceLock<Options> = OnceLock::new();

/// Turns parking on for the engines this process loads that can use it. Called once from
/// `main`.
pub fn configure(opts: Options) {
    // TODO(rusty-bends-overhaul): no prompt is parked in a slot whose life is stepped otherwise than the proved one.
    #[cfg(feature = "rattle")]
    if let Err(e) = plan::proved() {
        eprintln!("FAIL: {FLAG_GB}: {e}");
        std::process::exit(2);
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    if let Some(c) = opts.plain {
        eprintln!(
            "[gaudium] prefix parking on ({FLAG_GB}): up to {:.2} GiB of device memory, slots of {} rows, copies by {}",
            gib(c.bytes),
            c.rows,
            c.copy.name()
        );
    }
    for (id, c) in &opts.by_model {
        eprintln!(
            "[gaudium] prefix parking for {id}: up to {:.2} GiB of device memory, slots of {} rows",
            gib(c.bytes),
            c.rows
        );
    }
    let _ = OPTIONS.set(opts);
}

/// What `main` configured for model `id` (`None`: parking is off for it). An engine reads the
/// value its configuration was given (`EngineConfig::park`), which this fills.
pub fn config_for(id: Option<&str>) -> Option<Config> {
    OPTIONS.get().and_then(|o| o.for_model(id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn take_opts(args: &mut Vec<String>) -> Result<Option<Options>, String> {
        let mut f = FrontOptions::default();
        while f.take_one(args)? {}
        f.finish()
    }

    fn take_all(args: &mut Vec<String>) -> Result<Option<Config>, String> {
        Ok(take_opts(args)?.and_then(|o| o.for_model(None)))
    }

    #[test]
    fn a_model_takes_its_own_size_and_rows_and_else_the_plain_ones() {
        let mut a = v(&[
            "gaudium", FLAG_GB, "2.7", FLAG_ROWS, "2048", FLAG_GB, "big=15", FLAG_ROWS, "big=114688",
            FLAG_ROWS, "wide=131072", FLAG_GB, "solo=4", "--serve",
        ]);
        let o = take_opts(&mut a).unwrap().unwrap();
        assert_eq!(a, v(&["gaudium", "--serve"]));
        let gib = |g: f64| (g * (1u64 << 30) as f64) as u64;
        let at = |id| o.for_model(id).map(|c| (c.bytes, c.rows));
        assert_eq!(at(None), Some((gib(2.7), 2048)));
        assert_eq!(at(Some("other")), Some((gib(2.7), 2048)));
        assert_eq!(at(Some("big")), Some((gib(15.0), 114_688)));
        assert_eq!(at(Some("wide")), Some((gib(2.7), 131_072)));
        assert_eq!(at(Some("solo")), Some((gib(4.0), 2048)));
        // a size for one model only: the others do not park
        let o = take_opts(&mut v(&["gaudium", FLAG_GB, "m=3"])).unwrap().unwrap();
        assert_eq!(o.for_model(Some("m")).map(|c| (c.bytes, c.rows)), Some((3 << 30, DEFAULT_ROWS)));
        assert_eq!((o.for_model(Some("n")), o.for_model(None)), (None, None));
        // the last value given for a model wins
        let o = take_opts(&mut v(&["gaudium", FLAG_GB, "m=3", FLAG_GB, "m=5"])).unwrap().unwrap();
        assert_eq!(o.for_model(Some("m")).map(|c| c.bytes), Some(5 << 30));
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
            &["gaudium", FLAG_GB, "=1"],
            &["gaudium", FLAG_GB, "m="],
            &["gaudium", FLAG_GB, "m=0"],
            &["gaudium", FLAG_GB, "1", FLAG_ROWS, "m=0"],
            &["gaudium", FLAG_GB, "1", FLAG_COPY, "m=edma"],
            &["gaudium", FLAG_GB, "m=1", FLAG_ROWS, "n=4096"],
        ] {
            assert!(take_all(&mut v(bad)).is_err(), "{bad:?}");
        }
    }
}

//! Per-checkpoint options. Mode switches never implicitly grant access to a data source.
use super::adapter::{Adapter, MAX_RANK};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    time::Duration,
};

pub(crate) const MIB: usize = 1 << 20;
pub(crate) const MAX_GOALS: usize = 32;
pub(crate) const MAX_MODELS: usize = 16; // optimizer, active, rollback, staged, evaluation, snapshots and codec scratch
pub(crate) const MAX_FILE: usize = 128 * MIB;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Modes {
    pub passive: bool,
    pub idle: bool,
    pub autonomous: bool,
    pub disabled: bool,
}

impl Modes {
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut m = Self::default();
        match s {
            "disabled" => m.disabled = true,
            "paused" => (),
            _ => {
                for name in s.split(',') {
                    let bit =
                        match name {
                            "passive" => &mut m.passive,
                            "idle" => &mut m.idle,
                            "autonomous" => &mut m.autonomous,
                            _ => return Err(
                                "DFusion modes are passive,idle,autonomous or paused or disabled"
                                    .into(),
                            ),
                        };
                    if std::mem::replace(bit, true) {
                        return Err(format!("duplicate DFusion mode {name}"));
                    }
                }
            }
        }
        Ok(m)
    }
    pub(crate) fn bits(self) -> u8 {
        self.passive as u8
            | (self.idle as u8) << 1
            | (self.autonomous as u8) << 2
            | (self.disabled as u8) << 3
    }
    pub(crate) fn from_bits(n: u8) -> Self {
        Self {
            passive: n & 1 != 0,
            idle: n & 2 != 0,
            autonomous: n & 4 != 0,
            disabled: n & 8 != 0,
        }
    }
    pub fn name(self) -> String {
        if self.disabled {
            return "disabled".into();
        }
        let mut names = Vec::new();
        if self.passive {
            names.push("passive");
        }
        if self.idle {
            names.push("idle");
        }
        if self.autonomous {
            names.push("autonomous");
        }
        if names.is_empty() {
            "paused".into()
        } else {
            names.join(",")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    Synthetic,
    Assistant,
    Prompts,
    Both,
}
impl Source {
    pub(crate) fn responses(self) -> bool {
        matches!(self, Self::Both | Self::Assistant)
    }
    pub(crate) fn prompts(self) -> bool {
        matches!(self, Self::Both | Self::Prompts)
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Assistant => "assistant",
            Self::Prompts => "prompts",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Growth {
    Fixed,
    Conservative,
    Auto,
    Aggressive,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Promotion {
    Automatic,
    Manual,
    Restart,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Discovery {
    Off,
    Suggest,
    Auto,
}
impl Discovery {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "off" => Ok(Self::Off),
            "suggest" => Ok(Self::Suggest),
            "auto" => Ok(Self::Auto),
            _ => Err("DFusion discovery expects off, suggest or auto".into()),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Suggest => "suggest",
            Self::Auto => "auto",
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Lock {
    First,
    Fixed,
    Open,
    Frozen,
}
impl Lock {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Fixed => "fixed",
            Self::Open => "open",
            Self::Frozen => "frozen",
        }
    }
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        match s {
            "first" => Ok(Self::First),
            "fixed" => Ok(Self::Fixed),
            "open" => Ok(Self::Open),
            "frozen" => Ok(Self::Frozen),
            _ => Err("DFusion lock must be first, fixed, open or frozen".into()),
        }
    }
}

/// Who named the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The command line.
    Start,
    /// The model registry of a server, in a line an earlier start took.
    Kept,
    /// The change of the model registry that this start tries.
    New,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub file: PathBuf,
    pub model: Option<String>,
    pub(crate) origin: Origin,
    /// Why no file is attached although one is named.
    pub(crate) off: Option<String>,
    pub modes: Modes,
    pub(crate) goals: BTreeMap<String, f64>,
    pub(crate) source: Source,
    pub(crate) growth: Growth,
    pub(crate) promotion: Promotion,
    pub(crate) discovery: Discovery,
    pub(crate) shrink: bool,
    pub(crate) lock: Option<Lock>,
    pub(crate) ram: usize,
    pub(crate) hbm: usize,
    pub(crate) max_size: usize,
    pub(crate) max_parameters: usize,
    pub(crate) min_speedup: f64,
    pub(crate) discovery_min: u64,
    pub(crate) rank: usize,
    pub(crate) max_rank: usize,
    pub(crate) overhead: f64,
    pub(crate) idle_after: Duration,
    pub(crate) auto_after: Duration,
    pub(crate) auto_time: Option<Duration>,
    pub(crate) sensor: Option<super::power::Sensor>,
    pub(crate) power: Option<f64>,
    pub(crate) energy: Option<f64>,
    pub(crate) explicit_goals: bool,
    pub(crate) explicit_rank: bool,
    pub(crate) window: Option<(u8, u8)>,
    pub(crate) interval: u64,
    pub(crate) lessons: Option<PathBuf>,
    pub(crate) exams: Option<PathBuf>,
    pub(crate) lr: f32,
    pub(crate) width: Option<u64>,
    // The admitted verifier can run target-only steps on unknown seed suffixes.
    pub(crate) seed_can_skip: bool,
}

fn amount(s: &str, allow_zero: bool) -> Result<usize, String> {
    let (n, unit) = ["KiB", "MiB", "GiB", "B"]
        .iter()
        .zip([1024, MIB, 1024 * MIB, 1])
        .find_map(|(suffix, scale)| s.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((s, 1));
    n.parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .filter(|n| allow_zero || *n > 0)
        .ok_or_else(|| format!("invalid DFusion size '{s}' (use e.g. 64MiB)"))
}
fn duration(s: &str) -> Result<Duration, String> {
    let (n, unit) = [("s", 1), ("m", 60), ("h", 3600)]
        .into_iter()
        .find_map(|(suffix, scale)| s.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((s, 1));
    n.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .filter(|n| *n <= 366 * 86400)
        .map(Duration::from_secs)
        .ok_or_else(|| format!("invalid DFusion duration '{s}'"))
}
fn fraction(s: &str) -> Result<f64, String> {
    s.strip_suffix('%')
        .unwrap_or(s)
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite() && *x > 0.0 && *x <= 100.)
        .map(|v| v / 100.)
        .filter(|v| *v > 0.)
        .ok_or_else(|| format!("expected a positive percentage up to 100%, got '{s}'"))
}
pub(crate) fn label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 48
        && s.split('.').all(|t| {
            !t.is_empty()
                && t.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        })
}
// The metrics map also stores aggregate language counts under seen.<language>.
pub(crate) fn goal_label(s: &str) -> bool {
    label(s) && !s.starts_with("seen.")
}
pub(crate) fn thresholds(s: &str) -> Result<BTreeMap<String, f64>, String> {
    let mut out = BTreeMap::new();
    for part in s.split(',') {
        let (name, value) = if s.contains('=') {
            part.split_once('=')
                .ok_or("expected name=percentage for each DFusion category")?
        } else {
            ("all", part)
        };
        if !goal_label(name)
            || out.len() >= MAX_GOALS
            || out.insert(name.to_owned(), fraction(value)?).is_some()
        {
            return Err(format!(
                "invalid or duplicate DFusion category '{name}' (maximum {MAX_GOALS}, seen.* is reserved)"
            ));
        }
    }
    if out.len() > 1 && out.contains_key("all") {
        return Err("use either one global threshold or individual DFusion categories".into());
    }
    Ok(out)
}

#[derive(Default)]
pub struct Arguments {
    seen: BTreeSet<String>,
    values: Vec<(String, String)>,
}
impl Arguments {
    pub fn set(&mut self, flag: &str, value: String) -> Result<(), String> {
        if !self.seen.insert(flag.to_owned()) {
            return Err(format!("duplicate {flag}"));
        }
        if value.is_empty() {
            return Err(format!("empty value for {flag}"));
        }
        self.values.push((flag.to_owned(), value));
        Ok(())
    }
    pub fn finish(self) -> Result<Option<Options>, String> {
        if self.values.is_empty() {
            return Ok(None);
        }
        let mut o = Options {
            file: PathBuf::new(),
            model: None,
            origin: Origin::Start,
            off: None,
            modes: Modes {
                idle: true,
                ..Default::default()
            },
            goals: thresholds("50%")?,
            source: Source::Assistant,
            growth: Growth::Auto,
            promotion: Promotion::Automatic,
            discovery: Discovery::Off,
            shrink: true,
            lock: None,
            ram: 64 * MIB,
            hbm: 0,
            max_size: 16 * MIB,
            max_parameters: usize::MAX,
            min_speedup: 1.05,
            discovery_min: 5,
            rank: 8,
            max_rank: 32,
            overhead: 0.01,
            idle_after: Duration::from_secs(30),
            // Leave time for lessons before the standalone server's default
            // five-minute idle park. The learner never extends a card lease.
            auto_after: Duration::from_secs(120),
            auto_time: None,
            window: None,
            sensor: None,
            power: None,
            energy: None,
            explicit_goals: self.seen.contains("--dfusion-threshold"),
            explicit_rank: self.seen.contains("--dfusion-rank"),
            interval: 4096,
            lessons: None,
            exams: None,
            lr: 0.003,
            width: None,
            seed_can_skip: false,
        };
        for (flag, v) in self.values {
            let err = || format!("invalid {flag} '{v}'");
            match flag.as_str() {
                "--dfusion-file" => o.file = PathBuf::from(&v),
                "--dfusion-model" => o.model = Some(v.clone()),
                "--dfusion-modes" => o.modes = Modes::parse(&v)?,
                "--dfusion-threshold" => o.goals = thresholds(&v)?,
                "--dfusion-ram" => o.ram = amount(&v, false)?,
                "--dfusion-hbm" => o.hbm = amount(&v, true)?,
                "--dfusion-max-size" => o.max_size = amount(&v, false)?,
                "--dfusion-overhead" => o.overhead = fraction(&v)?,
                "--dfusion-max-params" => {
                    let (n, scale) = [("K", 1000usize), ("M", 1_000_000), ("B", 1_000_000_000)]
                        .into_iter()
                        .find_map(|(suffix, scale)| v.strip_suffix(suffix).map(|n| (n, scale)))
                        .unwrap_or((&v, 1));
                    o.max_parameters = n
                        .parse::<usize>()
                        .ok()
                        .and_then(|n| n.checked_mul(scale))
                        .ok_or_else(err)?;
                }
                "--dfusion-min-speedup" => o.min_speedup = v.parse().map_err(|_| err())?,
                "--dfusion-discovery-min" => o.discovery_min = v.parse().map_err(|_| err())?,
                "--dfusion-idle-after" => o.idle_after = duration(&v)?,
                "--dfusion-autonomous-after" => o.auto_after = duration(&v)?,
                "--dfusion-time" => o.auto_time = Some(duration(&v)?),
                "--dfusion-sensor" => o.sensor = Some(super::power::Sensor::parse(&v)?),
                "--dfusion-energy" | "--dfusion-power" => {
                    let power = flag == "--dfusion-power";
                    let suffix = if power { "W" } else { "Wh" };
                    let n = v
                        .strip_suffix(suffix)
                        .unwrap_or(&v)
                        .parse::<f64>()
                        .map_err(|_| err())?;
                    if !n.is_finite() || n <= 0. {
                        return Err(err());
                    }
                    if power {
                        o.power = Some(n)
                    } else {
                        o.energy = Some(n)
                    }
                }
                "--dfusion-window" => {
                    let (a, b) = v.split_once('-').ok_or_else(err)?;
                    let (a, b) = (
                        a.parse::<u8>().map_err(|_| err())?,
                        b.parse::<u8>().map_err(|_| err())?,
                    );
                    if a >= 24 || b > 24 || a == b {
                        return Err(err());
                    }
                    o.window = Some((a, b))
                }
                "--dfusion-interval" => o.interval = v.parse().map_err(|_| err())?,
                "--dfusion-rank" => o.rank = v.parse().map_err(|_| err())?,
                "--dfusion-max-rank" => o.max_rank = v.parse().map_err(|_| err())?,
                "--dfusion-lr" => o.lr = v.parse().map_err(|_| err())?,
                "--dfusion-prompts" => o.lessons = Some(PathBuf::from(&v)),
                "--dfusion-eval" => o.exams = Some(PathBuf::from(&v)),
                "--dfusion-source" => {
                    o.source = match v.as_str() {
                        "synthetic" => Source::Synthetic,
                        "assistant" => Source::Assistant,
                        "prompts" => Source::Prompts,
                        "both" => Source::Both,
                        _ => return Err(err()),
                    }
                }
                "--dfusion-lock" => o.lock = Some(Lock::parse(&v)?),
                "--dfusion-growth" => {
                    o.growth = match v.as_str() {
                        "fixed" => Growth::Fixed,
                        "conservative" => Growth::Conservative,
                        "auto" => Growth::Auto,
                        "aggressive" => Growth::Aggressive,
                        _ => return Err(err()),
                    }
                }
                "--dfusion-shrink" => {
                    o.shrink = match v.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err(err()),
                    }
                }
                "--dfusion-discovery" => o.discovery = Discovery::parse(&v)?,
                "--dfusion-promote" => {
                    o.promotion = match v.as_str() {
                        "auto" => Promotion::Automatic,
                        "manual" => Promotion::Manual,
                        "restart" => Promotion::Restart,
                        _ => return Err(err()),
                    }
                }
                _ => return Err(format!("unknown DFusion option {flag}")),
            }
        }
        if o.file.file_name().is_none() {
            return Err("DFusion options require --dfusion-file PATH".into());
        }
        if !o.explicit_rank {
            o.rank = o.rank.min(o.max_rank);
        }
        if o.rank == 0 || o.rank > o.max_rank || o.max_rank > MAX_RANK {
            return Err(format!(
                "DFusion requires 1 <= rank <= max-rank <= {MAX_RANK}"
            ));
        }
        if !(1..=10_000_000).contains(&o.interval) || !o.lr.is_finite() || o.lr <= 0. || o.lr > 1. {
            return Err(
                "DFusion needs an interval of 1..10000000 tokens and 0 < learning rate <= 1".into(),
            );
        }
        if !o.min_speedup.is_finite()
            || o.min_speedup < 1.
            || o.max_parameters == 0
            || o.discovery_min == 0
        {
            return Err(
                "DFusion needs a speedup ratio >= 1 and positive parameter and discovery limits"
                    .into(),
            );
        }
        if o.overhead > 0.04 {
            return Err("DFusion overhead must be at most 4%".into());
        }
        if o.auto_time == Some(Duration::ZERO) || o.lessons.is_some() && o.lessons == o.exams {
            return Err(
                "DFusion needs a positive time budget and distinct training and evaluation files"
                    .into(),
            );
        }
        if o.sensor.is_none() && (o.power.is_some() || o.energy.is_some()) {
            return Err(
                "DFusion power and energy budgets require --dfusion-sensor mW:PATH or uW:PATH"
                    .into(),
            );
        }
        if o.max_size > MAX_FILE {
            return Err("DFusion head size limit is 128MiB".into());
        }
        Ok(Some(o))
    }
}
impl Options {
    /// The effective rank ceiling respects all configured caps at once.
    /// Only a default starting rank can be reduced. A checkpoint that does
    /// not fit is rejected by its own admission check, never truncated.
    // TODO(rusty-bends-overhaul): admission bounds every shape through the
    // effective ceiling, including the portable suffix table and live copies.
    pub(crate) fn capacity(&mut self, kind: super::Backend) -> Result<usize, String> {
        let min_rank = if self.explicit_rank { self.rank } else { 1 };
        for rank in (min_rank..=self.max_rank).rev() {
            let (count, bytes) = kind.portable_bytes(rank)?;
            if count <= self.max_parameters && bytes <= self.max_size {
                match self.available(rank, kind.extra()) {
                    Ok(room) => {
                        self.max_rank = rank;
                        self.rank = self.rank.min(rank);
                        return Ok(room);
                    }
                    Err(e) if rank == min_rank => return Err(e),
                    _ => (),
                }
            }
        }
        let (count, bytes) = kind.portable_bytes(min_rank)?;
        Err(format!("DFusion rank {min_rank} needs at least {count} trainable parameters and {bytes} exported bytes"))
    }
    pub fn set_width(&mut self, widths: &[u64]) -> Result<(), String> {
        self.width = Some(widths.iter().copied().min().unwrap_or(7));
        if !(1..=31).contains(&self.width.unwrap()) {
            return Err("invalid DFusion evaluation width".into());
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): reserve space for every concurrently live model and bounded codec before budgeting examples.
    pub(crate) fn available(&self, rank: usize, extra: usize) -> Result<usize, String> {
        let model = Adapter::bytes_for(rank)?
            .checked_add(extra)
            .ok_or("DFusion model size overflow")?;
        let fixed = model
            .checked_mul(MAX_MODELS)
            .and_then(|n| n.checked_add(2 * MIB))
            .ok_or("DFusion reservation overflow")?;
        self.ram
            .checked_sub(fixed)
            .filter(|&v| v >= 64 * 1024)
            .ok_or_else(|| {
                format!("DFusion needs more host RAM (model and worker reserve {fixed} bytes)")
            })
    }
    pub(crate) fn in_window(&self, hour: u8) -> bool {
        self.window.is_none_or(|(a, b)| {
            if a < b {
                (a..b).contains(&hour)
            } else {
                hour >= a || hour < b
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn opts(v: &[(&str, &str)]) -> Result<Options, String> {
        let mut args = Arguments::default();
        args.set("--dfusion-file", "somewhere".into())?;
        for &(f, s) in v {
            args.set(f, s.into())?;
        }
        args.finish().map(Option::unwrap)
    }
    #[test]
    fn smallest_limit_wins_without_truncating_an_explicit_rank() {
        use super::super::model::{Backend, Model};
        for kind in [Backend::DSpine, Backend::DFlash2, Backend::Seed] {
            let (params, bytes) = kind.portable_bytes(3).unwrap();
            let head = Model::new(kind, 3).unwrap();
            assert_eq!((params, bytes), (head.adapter.parameters(), head.size()));
            let mut o = opts(&[("--dfusion-max-params", "4K")]).unwrap();
            o.max_size = bytes;
            assert!(o.capacity(kind).is_ok());
            assert_eq!((o.rank, o.max_rank), (3, 3));
            o.max_size -= 1;
            assert!(o.capacity(kind).is_ok());
            assert_eq!((o.rank, o.max_rank), (2, 2));
            let mut fixed = opts(&[("--dfusion-rank", "3")]).unwrap();
            fixed.max_parameters = params - 1;
            assert!(fixed.capacity(kind).is_err());
            let mut small = opts(&[]).unwrap();
            small.ram =
                (Adapter::bytes_for(4).unwrap() + kind.extra()) * MAX_MODELS + 2 * MIB + 64 * 1024;
            assert_eq!(small.capacity(kind).unwrap(), 64 * 1024);
            assert_eq!((small.rank, small.max_rank), (4, 4));
        }
    }
    #[test]
    fn combined_modes_and_caps() {
        let o = opts(&[
            ("--dfusion-modes", "idle,autonomous,passive"),
            ("--dfusion-threshold", "code=80%,prose=35"),
            ("--dfusion-window", "23-6"),
            ("--dfusion-ram", "128MiB"),
        ])
        .unwrap();
        assert_eq!(o.modes.name(), "passive,idle,autonomous");
        assert_eq!(o.goals["code"], 0.8);
        assert!(o.in_window(1) && o.in_window(23) && !o.in_window(6));
        assert_eq!(o.ram, 128 * MIB);
        assert!(o.available(8, usize::MAX).is_err());
        assert!(o.explicit_goals && !o.explicit_rank);
        assert_eq!(opts(&[("--dfusion-max-rank", "2")]).unwrap().rank, 2);
        assert!(opts(&[("--dfusion-max-rank", "2"), ("--dfusion-rank", "4")]).is_err());
        let energy = opts(&[
            ("--dfusion-sensor", "mW:sensor"),
            ("--dfusion-energy", "20Wh"),
            ("--dfusion-power", "225W"),
        ])
        .unwrap();
        assert_eq!((energy.energy, energy.power), (Some(20.), Some(225.)));
        assert!(opts(&[("--dfusion-power", "30W")]).is_err());
        for v in [
            "",
            "idle,idle",
            "paused,passive",
            "disabled,autonomous",
            "idle,",
        ] {
            assert!(Modes::parse(v).is_err())
        }
        for v in [
            "NaN",
            "-1",
            "101",
            "code=80,code=90",
            "=0",
            "all=80,foo=60",
            "prose=99,b",
        ] {
            assert!(thresholds(v).is_err(), "{v}")
        }
        for (f, s) in [
            ("--dfusion-ram", "18446744073709551615GiB"),
            ("--dfusion-window", "25-13"),
            ("--dfusion-time", "0m"),
            ("--dfusion-rank", "0"),
            ("--dfusion-min-speedup", "NaN"),
            ("--dfusion-min-speedup", "0.99"),
            ("--dfusion-discovery-min", "0"),
            ("--dfusion-max-params", "0"),
            ("--dfusion-max-params", "18446744073709551615M"),
            ("--dfusion-lr", "NaN"),
            ("--dfusion-overhead", "5%"),
            ("--dfusion-overhead", "5e-324%"),
        ] {
            assert!(opts(&[(f, s)]).is_err(), "{f}")
        }
    }
}

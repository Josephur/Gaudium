//! Private atomic checkpoints. The journal contains weights and aggregate numbers only.
//! Portable exports carry just the selected inference head and the binding to its base.
use super::{
    config::{self, Lock, Options, Source, MAX_FILE, MAX_GOALS},
    curriculum::LabelCheck,
    model::{Backend, Model},
};
use crate::synapse::recipe_cache::Sha256;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

const MAGIC: &[u8; 8] = b"DFUSION\x01";
// Magic, export and backend tags, vocabulary, binding, vector length and checksum.
pub(crate) const EXPORT_OVERHEAD: usize = 8 + 1 + 1 + 4 + 32 + 8 + 32;
pub(crate) const EMPTY: u8 = 0;
pub(crate) const SETTLED: u8 = 1;
pub(crate) const LIMITED: u8 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub kind: Backend,
    pub vocab: u32,
    pub digest: [u8; 32],
}
impl Binding {
    pub(crate) fn new(
        model: &Path,
        draft: Option<&Path>,
        kind: Backend,
        vocab: u32,
        precision: &str,
    ) -> Result<Self, String> {
        let mut h = Sha256::new();
        h.update_str("DFusion head v1");
        h.update_str(kind.id());
        h.update_u64(vocab as u64);
        h.update_str(precision);
        for (i, dir) in std::iter::once(model).chain(draft).enumerate() {
            h.update_u64(i as u64);
            fingerprint(dir, &mut h, i == 0)
                .map_err(|e| format!("DFusion fingerprint {}: {e}", dir.display()))?;
        }
        Ok(Self {
            kind,
            vocab,
            digest: h.finalize(),
        })
    }
}

/// The files in `dir` that say how a target's text becomes tokens.
pub(super) fn tokenizer_files(dir: &Path) -> std::io::Result<Vec<String>> {
    use crate::tokenizer::{tiktoken, tokenizer_file_of_dir, TokenizerFile};
    // Keep the v1 digest unchanged for ordinary tokenizer.json models.
    // A rank table also depends on its selected special-token dictionary.
    match tokenizer_file_of_dir(dir) {
        Some(TokenizerFile::Json(path)) => Ok(vec![path
            .strip_prefix(dir)
            .map_err(std::io::Error::other)?
            .to_string_lossy()
            .into_owned()]),
        Some(TokenizerFile::Tiktoken(_)) => {
            let dictionary = tiktoken::config_of_dir(dir).map(|(name, _)| name.into());
            Ok(std::iter::once(tiktoken::TIKTOKEN_FILE.into()).chain(dictionary).collect())
        }
        None => Err(std::io::Error::other("no tokenizer for the target model")),
    }
}

// A portable, bounded identity check. Read configs and tokenizer in full, the
// shard manifest and representative ranges of every shard. Not an integrity
// proof for the model files themselves. Moving a model leaves its ID intact.
pub(super) fn fingerprint(dir: &Path, h: &mut Sha256, target: bool) -> std::io::Result<()> {
    let mut files = vec!["config.json".to_owned()];
    if target {
        files.extend(tokenizer_files(dir)?);
    }
    let mut shards = Vec::new();
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.ends_with(".safetensors") || s.ends_with(".safetensors.index.json") {
            shards.push(s.to_owned())
        }
    }
    if !shards.iter().any(|s| s.ends_with(".safetensors")) {
        return Err(std::io::Error::other("no weight shards"));
    }
    shards.sort();
    let mut block = vec![0u8; 65536];
    for name in files.into_iter().chain(shards) {
        let mut f = File::open(dir.join(&name))?;
        let len = f.metadata()?.len();
        h.update_str(&name);
        h.update_u64(len);
        if name.ends_with(".safetensors") && len > 4 * block.len() as u64 {
            for offset in [0, len / 3, len / 3 * 2, len - block.len() as u64] {
                f.seek(SeekFrom::Start(offset))?;
                f.read_exact(&mut block)?;
                h.update(&block);
            }
        } else {
            loop {
                let n = f.read(&mut block)?;
                if n == 0 {
                    break;
                }
                h.update(&block[..n]);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub trained: u64,
    pub accepted: u64,
    pub proposed: u64,
    pub requests: u64,
    pub validation: Option<f64>,
    pub speed: Option<f64>,
    pub bypass: bool,
    pub candidate: Option<f64>,
    pub candidate_speed: Option<f64>,
    pub labels: LabelCheck,
}
impl Stats {
    pub fn observe(&mut self, accepted: u64, proposed: u64) {
        self.accepted = self.accepted.saturating_add(accepted);
        self.proposed = self.proposed.saturating_add(proposed);
        self.requests = self.requests.saturating_add(1);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct State {
    pub binding: Binding,
    pub learner: Arc<Model>,
    pub active: Option<Arc<Model>>,
    pub pending: Option<Arc<Model>>,
    pub backup: Option<Arc<Model>>,
    pub rollback: bool,
    pub readonly: bool,
    pub lock: Lock,
    pub steps: u64,
    pub learned: u64,
    pub misses: u64,
    pub lessons: u64,
    pub evaluated: u64,
    pub promotions: u64,
    pub auto_rollbacks: u64,
    // Mutually exclusive counts. Goal counters can overlap across tasks.
    pub labelled: u64,
    pub detected: u64,
    pub unassigned: u64,
    pub trials: u64,
    pub stalled: u64,
    pub streak: u64,
    pub high_rank: usize,
    pub status: u8,
    pub shrinking: bool,
    pub metrics: BTreeMap<String, Stats>,
    pub goals_id: [u8; 32],
    pub goals: BTreeMap<String, f64>,
    pub initial_rank: usize,
}
impl State {
    pub fn new(binding: Binding, rank: usize) -> Result<Self, String> {
        let learner = Model::new(binding.kind, rank)?;
        Ok(Self::with_learner(binding, learner))
    }
    fn with_learner(binding: Binding, learner: Model) -> Self {
        let rank = learner.adapter.rank();
        Self {
            binding,
            learner: Arc::new(learner),
            active: None,
            pending: None,
            backup: None,
            rollback: false,
            readonly: false,
            lock: Lock::First,
            steps: 0,
            learned: 0,
            misses: 0,
            lessons: 0,
            evaluated: 0,
            promotions: 0,
            auto_rollbacks: 0,
            labelled: 0,
            detected: 0,
            unassigned: 0,
            trials: 0,
            stalled: 0,
            streak: 0,
            high_rank: rank,
            status: EMPTY,
            shrinking: false,
            metrics: BTreeMap::new(),
            goals_id: [0; 32],
            goals: BTreeMap::new(),
            initial_rank: rank,
        }
    }
    pub fn phase(&self) -> &'static str {
        if self.lock == Lock::Frozen {
            "frozen"
        } else if self.pending.is_some() {
            "staged"
        } else if self.status == SETTLED {
            "settled"
        } else if self.status == LIMITED {
            "limited"
        } else if self.shrinking {
            "shrinking"
        } else {
            "learning"
        }
    }
    /// Keep the same definition for live and offline inspection. Inference
    /// exports intentionally carry no training goals or aggregate results.
    pub fn goals_json(&self) -> String {
        let number = |x: Option<f64>| x.map_or("null".into(), |n| format!("{n:.6}"));
        self.goals
            .iter()
            .map(|(k, target)| {
                let d = self.metrics.get(k).copied().unwrap_or_default();
                let observed = (d.proposed != 0).then(|| d.accepted as f64 / d.proposed as f64);
                let check = d.labels;
                let labels = check.source.map_or_else(
                    || "null".to_owned(),
                    |source| {
                        format!(
                            r#"{{"source":"{}","matched":{},"other":{},"unassigned":{}}}"#,
                            source.name(),
                            check.matched,
                            check.other,
                            check.unassigned
                        )
                    },
                );
                format!(
                    concat!(
                        r#"{{"category":{},"target":{},"observed":{},"trained":{},"#,
                        r#""accepted":{},"proposed":{},"validated":{},"speedup":{},"#,
                        r#""candidate":{},"candidate_speedup":{},"bypass":{},"label_check":{}}}"#
                    ),
                    crate::json::quote_json(k),
                    target,
                    number(observed),
                    d.trained,
                    d.accepted,
                    d.proposed,
                    number(d.validation),
                    number(d.speed),
                    number(d.candidate),
                    number(d.candidate_speed),
                    d.bypass,
                    labels
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
    pub fn promote(&mut self) -> Result<(), String> {
        if self.readonly || self.lock == Lock::Frozen {
            return Err("DFusion weights are frozen".into());
        }
        let next = self
            .pending
            .take()
            .ok_or("no validated DFusion candidate")?;
        if self.lock == Lock::Fixed
            && self
                .active
                .as_ref()
                .is_some_and(|m| m.adapter.rank() != next.adapter.rank())
        {
            self.pending = Some(next);
            return Err("DFusion rank is locked".into());
        }
        if self.lock == Lock::First {
            self.lock = Lock::Fixed;
        }
        self.learner = next.clone();
        self.backup = self.active.replace(next);
        for data in self.metrics.values_mut() {
            if let Some(rate) = data.candidate.take() {
                data.validation = Some(rate);
                data.speed = data.candidate_speed.take();
                data.bypass = data.speed.is_some_and(|v| v < 1.);
            }
        }
        self.rollback = true;
        self.promotions = self.promotions.saturating_add(1);
        Ok(())
    }
    // TODO(rusty-bends-overhaul): neither automatic nor requested rollback
    // can change a locked head's rank or consume an ineligible backup.
    pub fn rollback_changes_locked_rank(&self) -> bool {
        self.lock == Lock::Fixed
            && self
                .active
                .as_ref()
                .zip(self.backup.as_ref())
                .is_some_and(|(now, old)| now.adapter.rank() != old.adapter.rank())
    }
    pub fn rollback(&mut self, rank: usize) -> Result<(), String> {
        if self.readonly || self.lock == Lock::Frozen {
            return Err("DFusion weights are frozen".into());
        }
        if !self.rollback {
            return Err("no previous DFusion checkpoint".into());
        }
        if self.rollback_changes_locked_rank() {
            return Err("the previous DFusion head has a different rank. Open the rank lock before rolling back".into());
        }
        self.active = self.backup.take();
        self.rollback = false;
        self.pending = None;
        self.learner = match &self.active {
            Some(m) => m.clone(),
            None => Arc::new(Model::new(self.binding.kind, rank)?),
        };
        self.reset_validation();
        Ok(())
    }
    pub fn reset_validation(&mut self) {
        self.status = EMPTY;
        self.stalled = 0;
        self.streak = 0;
        self.shrinking = false;
        self.high_rank = self.learner.adapter.rank();
        for s in self.metrics.values_mut() {
            s.bypass = false;
            s.speed = None;
            s.validation = None;
            s.candidate = None;
            s.candidate_speed = None;
            s.labels = LabelCheck::default();
        }
    }
    pub fn check(&self, b: &Binding, o: &Options) -> Result<(), String> {
        if self.binding != *b {
            return Err("DFusion checkpoint belongs to a different model, tokenizer, backend, precision or drafter".into());
        }
        if o.explicit_rank && !self.readonly && o.rank != self.initial_rank {
            return Err(format!(
                "DFusion checkpoint was created at rank {}. Omit --dfusion-rank to resume",
                self.initial_rank
            ));
        }
        for m in std::iter::once(self.learner.as_ref()).chain(
            [&self.active, &self.pending, &self.backup]
                .into_iter()
                .flatten()
                .map(AsRef::as_ref),
        ) {
            m.fits(o)?;
        }
        Ok(())
    }
    fn encode(&self, export: bool) -> Result<Vec<u8>, String> {
        let mut w = Writer(Vec::new());
        w.0.extend(MAGIC);
        w.u8(export as u8);
        w.u8(self.binding.kind as u8);
        w.u32(self.binding.vocab);
        w.0.extend(self.binding.digest);
        if export {
            self.active
                .as_ref()
                .ok_or("no deployed DFusion head to export")?
                .write(&mut w, false);
        } else {
            self.learner.write(&mut w, true);
            for item in [&self.active, &self.pending, &self.backup] {
                w.u8(item.is_some() as u8);
                if let Some(m) = item {
                    m.write(&mut w, true)
                }
            }
            w.u8(self.rollback as u8);
            w.u8(self.shrinking as u8);
            w.u8(self.status);
            w.u8(self.lock as u8);
            for n in [
                self.steps,
                self.learned,
                self.misses,
                self.lessons,
                self.evaluated,
                self.promotions,
                self.trials,
                self.stalled,
                self.streak,
                self.high_rank as u64,
            ] {
                w.u64(n)
            }
            w.0.extend(self.goals_id);
            if self.metrics.len() > MAX_GOALS + 32 {
                return Err("DFusion statistics overflow".into());
            }
            w.u8(self.metrics.len() as u8);
            for (name, s) in &self.metrics {
                w.bytes(name.as_bytes());
                for n in [s.trained, s.accepted, s.proposed, s.requests] {
                    w.u64(n)
                }
                for v in [s.validation, s.speed, s.candidate, s.candidate_speed] {
                    w.u64(v.unwrap_or(-1.).to_bits())
                }
                w.u8(s.bypass as u8);
            }
            w.u8(self.initial_rank as u8);
            if self.goals.len() > MAX_GOALS {
                return Err("DFusion threshold overflow".into());
            }
            w.u8(self.goals.len() as u8);
            for (key, threshold) in &self.goals {
                w.bytes(key.as_bytes());
                w.u64(threshold.to_bits())
            }
            w.u64(self.auto_rollbacks);
            w.u64(self.labelled);
            w.u64(self.detected);
            w.u64(self.unassigned);
            // Optional extension in the sorted metric order. Checkpoints
            // written before the first label audit have no extension.
            if self.metrics.values().any(|d| d.labels.source.is_some()) {
                w.u8(1);
                for data in self.metrics.values() {
                    let check = data.labels;
                    w.u8(match check.source {
                        None => 0,
                        Some(Source::Assistant) => 1,
                        Some(Source::Prompts) => 2,
                        Some(Source::Both) => 3,
                        Some(Source::Synthetic) => 4,
                    });
                    if check.source.is_some() {
                        w.u32(check.matched);
                        w.u32(check.other);
                        w.u32(check.unassigned);
                    }
                }
            }
        }
        let mut hash = Sha256::new();
        hash.update(&w.0);
        w.0.extend(hash.finalize());
        if w.0.len() > MAX_FILE {
            return Err("DFusion checkpoint too large".into());
        }
        Ok(w.0)
    }
    fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 80 || bytes.len() > MAX_FILE {
            return Err("bad DFusion file size".into());
        }
        let (body, digest) = bytes.split_at(bytes.len() - 32);
        let mut hash = Sha256::new();
        hash.update(body);
        if hash.finalize() != digest {
            return Err("DFusion checksum mismatch".into());
        }
        let mut r = Reader(body);
        if r.take(MAGIC.len())? != MAGIC {
            return Err("unknown DFusion version".into());
        }
        let readonly = r.flag()?;
        let kind = Backend::read(r.u8()?)?;
        let vocab = r.u32()?;
        if !(2..=i32::MAX as u32).contains(&vocab) {
            return Err("bad DFusion vocabulary".into());
        }
        let binding = Binding {
            kind,
            vocab,
            digest: r.array()?,
        };
        let start = r.0;
        let learner = Model::read(&mut r, kind, vocab, !readonly)?;
        let learner_bytes = &start[..start.len() - r.0.len()];
        let mut s = State::with_learner(binding, learner);
        s.readonly = readonly;
        if readonly {
            s.active = Some(s.learner.clone());
            s.lock = Lock::Frozen;
        } else {
            for m in [&mut s.active, &mut s.pending, &mut s.backup] {
                if r.flag()? {
                    // A settled learner and its deployed revision usually
                    // share all weights and optimizer history. Restore the
                    // same copy-on-write sharing after a restart.
                    *m = if r.0.starts_with(learner_bytes) {
                        r.take(learner_bytes.len())?;
                        Some(s.learner.clone())
                    } else {
                        Some(Arc::new(Model::read(&mut r, kind, vocab, true)?))
                    };
                }
            }
            s.rollback = r.flag()?;
            s.shrinking = r.flag()?;
            s.status = r.u8()?;
            s.lock = match r.u8()? {
                0 => Lock::First,
                1 => Lock::Fixed,
                2 => Lock::Open,
                3 => Lock::Frozen,
                _ => return Err("invalid DFusion lock state".into()),
            };
            s.steps = r.u64()?;
            s.learned = r.u64()?;
            s.misses = r.u64()?;
            s.lessons = r.u64()?;
            s.evaluated = r.u64()?;
            s.promotions = r.u64()?;
            s.trials = r.u64()?;
            s.stalled = r.u64()?;
            s.streak = r.u64()?;
            s.high_rank = usize::try_from(r.u64()?).map_err(|_| "invalid DFusion rank")?;
            if !(1..=super::adapter::MAX_RANK).contains(&s.high_rank) {
                return Err("invalid DFusion rank history".into());
            }
            s.goals_id = r.array()?;
            let count = r.u8()? as usize;
            if count > MAX_GOALS + 32
                || s.status > LIMITED
                || s.evaluated > s.steps
                || s.learned > s.steps
                || s.misses > s.steps
                || s.backup.is_some() && !s.rollback
            {
                return Err("inconsistent DFusion progress".into());
            }
            for _ in 0..count {
                let name =
                    std::str::from_utf8(r.bytes()?).map_err(|_| "invalid DFusion category")?;
                if !config::label(name) {
                    return Err("bad DFusion statistics label".into());
                }
                let stat = Stats {
                    trained: r.u64()?,
                    accepted: r.u64()?,
                    proposed: r.u64()?,
                    requests: r.u64()?,
                    validation: r.metric(1.)?,
                    speed: r.metric(f64::MAX)?,
                    candidate: r.metric(1.)?,
                    candidate_speed: r.metric(f64::MAX)?,
                    bypass: r.flag()?,
                    labels: LabelCheck::default(),
                };
                if stat.accepted > stat.proposed
                    || s.metrics.insert(name.to_owned(), stat).is_some()
                {
                    return Err("bad DFusion counters".into());
                }
            }
            // Earliest v1 files ended after the counters.
            if !r.0.is_empty() {
                s.initial_rank = r.u8()? as usize;
                let count = r.u8()? as usize;
                if !(1..=super::adapter::MAX_RANK).contains(&s.initial_rank) || count > MAX_GOALS {
                    return Err("invalid DFusion initial rank or goal count".into());
                }
                for _ in 0..count {
                    let key = std::str::from_utf8(r.bytes()?).map_err(|_| "bad DFusion goal")?;
                    let value = r
                        .metric(1.)?
                        .filter(|&n| n > 0.)
                        .ok_or("bad DFusion threshold")?;
                    if !config::goal_label(key)
                        || (key == "all" && count != 1)
                        || s.goals.insert(key.to_owned(), value).is_some()
                    {
                        return Err("bad DFusion goal label".into());
                    }
                }
                if !r.0.is_empty() {
                    s.auto_rollbacks = r.u64()?;
                    if s.auto_rollbacks > s.promotions {
                        return Err("invalid DFusion rollback count".into());
                    }
                    s.labelled = r.u64()?;
                    s.detected = r.u64()?;
                    s.unassigned = r.u64()?;
                }
                if !r.0.is_empty() {
                    if r.u8()? != 1 {
                        return Err("unknown DFusion label check version".into());
                    }
                    for data in s.metrics.values_mut() {
                        let source = match r.u8()? {
                            0 => continue,
                            1 => Source::Assistant,
                            2 => Source::Prompts,
                            3 => Source::Both,
                            4 => Source::Synthetic,
                            _ => return Err("invalid DFusion label source".into()),
                        };
                        let check = LabelCheck {
                            source: Some(source),
                            matched: r.u32()?,
                            other: r.u32()?,
                            unassigned: r.u32()?,
                        };
                        let n = u64::from(check.matched)
                            + u64::from(check.other)
                            + u64::from(check.unassigned);
                        if !(1..=512).contains(&n) {
                            return Err("invalid DFusion label check counts".into());
                        }
                        data.labels = check;
                    }
                }
            }
        }
        if !r.0.is_empty() {
            return Err("trailing DFusion data".into());
        }
        Ok(s)
    }
}

pub(crate) struct Writer(Vec<u8>);
impl Writer {
    fn u8(&mut self, n: u8) {
        self.0.push(n)
    }
    pub(crate) fn u32(&mut self, n: u32) {
        self.0.extend(n.to_le_bytes())
    }
    fn u64(&mut self, n: u64) {
        self.0.extend(n.to_le_bytes())
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.extend(b)
    }
}
pub(crate) struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (b, left) = self
            .0
            .split_at_checked(n)
            .ok_or("truncated DFusion checkpoint")?;
        self.0 = left;
        Ok(b)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N)?
            .try_into()
            .map_err(|_| "DFusion field length".into())
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn flag(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid DFusion flag".into()),
        }
    }
    pub(crate) fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "DFusion length overflow")?;
        self.take(n)
    }
    fn metric(&mut self, max: f64) -> Result<Option<f64>, String> {
        let f = f64::from_bits(self.u64()?);
        if f == -1.0 {
            Ok(None)
        } else if f.is_finite() && (0.0..=max).contains(&f) {
            Ok(Some(f))
        } else {
            Err("invalid DFusion metric".into())
        }
    }
}

/// Keep a stable side-file locked across atomic replacement of the data file.
pub(crate) struct Store {
    path: PathBuf,
    lock: File,
}

impl Drop for Store {
    // TODO(rusty-bends-overhaul): a checkpoint is locked exactly as long as its store lives.
    fn drop(&mut self) {
        // The lock belongs to the open file, which a process started by another thread shares
        // until it runs its program: closing ours would leave the checkpoint locked until then.
        let _ = self.lock.unlock();
    }
}

fn private() -> OpenOptions {
    let mut o = OpenOptions::new();
    o.write(true);
    #[cfg(unix)]
    o.mode(0o600);
    o
}
fn suffix(p: &Path, extra: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(extra);
    s.into()
}
fn parent(p: &Path) -> &Path {
    p.parent()
        .filter(|v| !v.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(super) fn read_file(path: &Path, max: usize) -> Result<Option<State>, String> {
    let max = max.min(MAX_FILE);
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() && m.len() <= max as u64 => (),
        Ok(_) => return Err("expected a regular DFusion file within the memory budget".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    }
    let mut bytes = Vec::new();
    let mut f = File::open(path)
        .map_err(|e| e.to_string())?
        .take(max as u64 + 1);
    f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() > max {
        return Err("DFusion file grew during read".into());
    }
    State::decode(&bytes).map(Some)
}

fn persist(path: &Path, bytes: &[u8], exclusive: bool) -> Result<(), String> {
    let tmp = suffix(
        path,
        &format!(
            ".tmp.{}.{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ),
    );
    let mut f = private()
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("DFusion create temporary checkpoint: {e}"))?;
    let result = (|| -> std::io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        if exclusive {
            fs::hard_link(&tmp, path)?;
            fs::remove_file(&tmp)?;
        } else {
            fs::rename(&tmp, path)?;
        }
        #[cfg(unix)]
        File::open(parent(path))?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result.map_err(|e| format!("DFusion write {}: {e}", path.display()))
}

impl Store {
    pub fn open(o: &Options, binding: Binding) -> Result<(Option<Self>, State), String> {
        let path = &o.file;
        let limit = (o.ram / 2).min(MAX_FILE);
        if let Some(state) = read_file(path, limit)?.filter(|s| s.readonly) {
            state.check(&binding, o)?;
            if o.lock.is_some_and(|l| l != Lock::Frozen) {
                return Err("an inference-only DFusion export cannot be unlocked".into());
            }
            return Ok((None, state));
        }
        let lock = suffix(path, ".lock");
        if fs::symlink_metadata(&lock).is_ok_and(|s| !s.is_file()) {
            return Err("invalid DFusion lock file".into());
        }
        let file = private()
            .create(true)
            .truncate(false)
            .open(lock)
            .map_err(|e| format!("DFusion lock: {e}"))?;
        file.try_lock()
            .map_err(|e| format!("cannot lock DFusion checkpoint (another writer?): {e}"))?;
        let this = Self {
            path: path.clone(),
            lock: file,
        };
        let state = match read_file(path, limit)? {
            Some(s) => {
                s.check(&binding, o)?;
                if s.readonly {
                    return Err("DFusion file changed while opening".into());
                }
                s
            }
            None => {
                let mut s = State::new(binding, o.rank)?;
                s.goals = o.goals.clone();
                s.learner.fits(o)?;
                persist(path, &s.encode(false)?, true)?;
                s
            }
        };
        Ok((Some(this), state))
    }
    pub fn save(&self, state: &State) -> Result<(), String> {
        if state.readonly {
            return Err("inference-only DFusion checkpoint".into());
        }
        persist(&self.path, &state.encode(false)?, false)
    }
}
pub fn export(source: &Path, destination: &Path) -> Result<(), String> {
    let s = read_file(source, MAX_FILE)?.ok_or("missing DFusion checkpoint")?;
    let bytes = s.encode(true)?;
    persist(destination, &bytes, true)
}
pub fn inspect(path: &Path) -> Result<String, String> {
    let s = read_file(path, MAX_FILE)?.ok_or("missing DFusion checkpoint")?;
    Ok(format!(
        concat!(
            r#"{{"backend":"{}","inference_only":{},"lock":"{}","rank":{},"#,
            r#""steps":{},"learned":{},"misses":{},"lessons":{},"active":{},"#,
            r#""pending":{},"rollback":{},"promotions":{},"auto_rollbacks":{},"#,
            r#""phase":"{}","active_rank":{},"pending_rank":{},"trials":{},"#,
            r#""head_bytes":{},"trainable_parameters":{},"goals":[{}]}}"#
        ),
        s.binding.kind.id(),
        s.readonly,
        s.lock.name(),
        s.learner.adapter.rank(),
        s.steps,
        s.learned,
        s.misses,
        s.lessons,
        s.active.is_some(),
        s.pending.is_some(),
        s.rollback,
        s.promotions,
        s.auto_rollbacks,
        s.phase(),
        s.active.as_ref().map_or(0, |m| m.adapter.rank()),
        s.pending.as_ref().map_or(0, |m| m.adapter.rank()),
        s.trials,
        s.learner.size(),
        s.learner.adapter.parameters(),
        s.goals_json()
    ))
}

#[cfg(test)]
mod tests {
    use super::super::config::Arguments;
    use super::*;
    pub(crate) fn binding() -> Binding {
        Binding {
            kind: Backend::DSpine,
            vocab: 200,
            digest: [31; 32],
        }
    }
    #[test]
    fn saved_lock_stops_a_different_shape_and_freeze_stops_all_updates() {
        let mut s = State::new(binding(), 8).unwrap();
        s.pending = Some(s.learner.clone());
        s.promote().unwrap();
        let mut s = State::decode(&s.encode(false).unwrap()).unwrap();
        assert_eq!(s.lock, Lock::Fixed);
        s.pending = Some(Arc::new(Model::new(Backend::DSpine, 16).unwrap()));
        assert!(s.promote().is_err());
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
        s.lock = Lock::Open;
        s.promote().unwrap();
        s.lock = Lock::Fixed;
        let mut s = State::decode(&s.encode(false).unwrap()).unwrap();
        assert!(s.rollback_changes_locked_rank());
        assert!(s.rollback(16).is_err());
        assert!(s.rollback);
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 16);
        assert_eq!(s.backup.as_ref().unwrap().adapter.rank(), 8);
        s.lock = Lock::Open;
        s.rollback(8).unwrap();
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
        s.lock = Lock::Frozen;
        s.pending = s.active.clone();
        assert!(s.promote().is_err());
    }
    #[test]
    fn block_corrections_survive_resume_and_export_without_changing_backend() {
        use super::super::model::{Example, History, Row};
        let mut s = State::new(
            Binding {
                kind: Backend::DFlash2,
                ..binding()
            },
            4,
        )
        .unwrap();
        let mut history = History::default();
        for id in 1..=8 {
            history.push(id);
        }
        let mut row = Row {
            len: 1,
            ..Row::default()
        };
        row.ids[0] = 17;
        let ex = Example {
            history,
            row,
            target: 19,
            position: 2,
            group: 0,
        };
        for _ in 0..24 {
            Arc::make_mut(&mut s.learner).learn(&ex, 0.003).unwrap();
        }
        s.pending = Some(s.learner.clone());
        s.promote().unwrap();
        let full = s.encode(false).unwrap();
        let mut resumed = State::decode(&full).unwrap();
        let exported = State::decode(&s.encode(true).unwrap()).unwrap();
        assert!(exported.readonly && !resumed.readonly);
        assert!(!exported.learner.adapter.has_optimizer());
        assert!(resumed.learner.adapter.has_optimizer());
        assert!(Arc::ptr_eq(
            &resumed.learner,
            resumed.active.as_ref().unwrap()
        ));
        for state in [&resumed, &exported] {
            assert_eq!(state.binding.kind, Backend::DFlash2);
            assert_eq!(
                state
                    .active
                    .as_ref()
                    .unwrap()
                    .refine(history, 2, 17)
                    .unwrap(),
                19
            );
        }
        for state in [&mut resumed, &mut s] {
            Arc::make_mut(&mut state.learner).learn(&ex, 0.003).unwrap();
        }
        assert_eq!(resumed.encode(false).unwrap(), s.encode(false).unwrap());
    }
    #[test]
    fn full_state_and_inference_only_are_distinct() {
        let mut s = State::new(binding(), 8).unwrap();
        s.pending = Some(s.learner.clone());
        s.promote().unwrap();
        s.metrics.insert(
            "code".into(),
            Stats {
                proposed: 7,
                accepted: 5,
                validation: Some(0.7),
                labels: LabelCheck {
                    source: Some(Source::Both),
                    matched: 2,
                    other: 1,
                    unassigned: 1,
                },
                ..Stats::default()
            },
        );
        s.auto_rollbacks = 1;
        s.labelled = 5;
        s.detected = 2;
        s.unassigned = 11;
        s.steps = 117;
        s.evaluated = 33;
        s.lessons = 3;
        let bytes = s.encode(false).unwrap();
        assert_eq!(State::decode(&bytes).unwrap().encode(false).unwrap(), bytes);
        let small = s.encode(true).unwrap();
        assert!(small.len() < bytes.len());
        assert_eq!(small.len(), s.learner.size());
        let loaded = State::decode(&small).unwrap();
        assert!(loaded.readonly && loaded.metrics.is_empty() && loaded.steps == 0);
        assert_eq!(
            (
                loaded.auto_rollbacks,
                loaded.labelled,
                loaded.detected,
                loaded.unassigned
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(small, loaded.encode(true).unwrap());
        for n in [0, 1, 9, 50, 70, bytes.len() / 2, bytes.len() - 1] {
            assert!(State::decode(&bytes[..n]).is_err());
        }
        let mut bad = bytes;
        bad[60] ^= 1;
        assert!(State::decode(&bad).is_err());
    }
    /// A process started by another thread shares the lock's open file until it runs its program.
    /// A closed checkpoint must not stay locked for that long.
    #[test]
    fn a_copy_of_the_lock_in_a_child_process_does_not_outlive_the_store() {
        let dir = std::env::temp_dir().join(format!("gaudium-dfusion-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let mut a = Arguments::default();
        a.set("--dfusion-file", dir.join("learned.gdf").to_string_lossy().into()).unwrap();
        let o = a.finish().unwrap().unwrap();
        let (store, _) = Store::open(&o, binding()).unwrap();
        let store = store.unwrap();
        let inherited = store.lock.try_clone().unwrap();
        assert!(Store::open(&o, binding()).is_err(), "one writer at a time");
        drop(store);
        let again = Store::open(&o, binding()).expect("the lock ends with its store");
        assert!(Store::open(&o, binding()).is_err(), "the new writer holds it");
        drop((inherited, again));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn atomic_private_exclusive_and_reject_mismatch() {
        let path = std::env::temp_dir().join(format!(
            "dfusion-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut a = Arguments::default();
        a.set("--dfusion-file", path.to_string_lossy().into())
            .unwrap();
        let o = a.finish().unwrap().unwrap();
        let (file, mut state) = Store::open(&o, binding()).unwrap();
        assert!(Store::open(&o, binding()).is_err());
        state.steps = 27;
        state.pending = Some(state.learner.clone());
        state.promote().unwrap();
        file.as_ref().unwrap().save(&state).unwrap();
        drop(file);
        let mut b = binding();
        b.digest[0] = 1;
        assert!(Store::open(&o, b).is_err());
        let (f, loaded) = Store::open(&o, binding()).unwrap();
        assert_eq!(loaded.steps, 27);
        drop(f);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        }
        let out = suffix(&path, ".head");
        export(&path, &out).unwrap();
        assert!(export(&path, &out).is_err());
        assert!(inspect(&out).unwrap().contains("\"inference_only\":true"));
        for p in [out, suffix(&path, ".lock"), path] {
            fs::remove_file(p).unwrap()
        }
    }
}

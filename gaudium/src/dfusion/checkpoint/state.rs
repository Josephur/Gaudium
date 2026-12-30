//! The state a DFusion checkpoint holds, and how it is written and read.

use super::{
    wire::{Reader, Writer},
    Binding, Needs, Stats, EMPTY, LIMITED, MAGIC, MAGIC_NEEDS, SETTLED,
};
use crate::dfusion::{
    config::{self, Lock, Options, Source, MAX_FILE, MAX_GOALS},
    curriculum::LabelCheck,
    model::{Backend, Model},
};
use crate::synapse::recipe_cache::Sha256;
use std::{collections::BTreeMap, sync::Arc};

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
        if !self.binding.fits(b) {
            return Err(match (&self.binding.needs, &b.needs) {
                (Some(own), Some(load)) if own != load => format!(
                    "This DFusion draft was made for {}, and the model is set to {}",
                    own.beside(Some(load)), load.beside(Some(own))
                ),
                _ => "DFusion checkpoint belongs to a different model, tokenizer, backend, precision or drafter".into(),
            });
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
    pub(super) fn encode(&self, export: bool) -> Result<Vec<u8>, String> {
        let mut w = Writer(Vec::new());
        let needs = self.binding.needs.as_ref().filter(|n| n.writable());
        w.0.extend(if needs.is_some() { MAGIC_NEEDS } else { MAGIC });
        w.u8(export as u8);
        w.u8(self.binding.kind as u8);
        w.u32(self.binding.vocab);
        w.0.extend(self.binding.digest);
        if let Some(needs) = needs {
            needs.write(&mut w);
        }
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
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, String> {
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
        let magic = r.take(MAGIC.len())?;
        let has_needs = magic == MAGIC_NEEDS;
        if !has_needs && magic != MAGIC {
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
            needs: if has_needs { Some(Needs::read(&mut r)?) } else { None },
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
            if !(1..=crate::dfusion::adapter::MAX_RANK).contains(&s.high_rank) {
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
                if !(1..=crate::dfusion::adapter::MAX_RANK).contains(&s.initial_rank) || count > MAX_GOALS {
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

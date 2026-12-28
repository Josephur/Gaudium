//! Compare checkpoints on the same labelled continuations, outside serving.
//! A trial holds only aggregate timings between cases. Cancellation discards
//! the incomplete case, including any K=0 tokens it generated.
use super::{
    checkpoint::{State, EMPTY, LIMITED, SETTLED},
    config::{Growth, Lock, Options, Promotion, Source},
    curriculum::{Curriculum, LabelCheck},
    model::{Backend, History, Model},
    stream::Tap,
};
use crate::{
    engine::{GenEngine, GenParams, GenReport},
    tokenizer::{format_qwen3_chat, Tokenizer},
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

const OUTPUT: u64 = 96;
const REASONING_OUTPUT: u64 = 256;
const MIN_PROPOSALS: u64 = 64;
const MARGIN: f64 = 0.005;

/// Background lessons and exams must use the same protocol as a chat
/// request. In particular the Qwen4 tokenizer must keep user prose separate
/// from control segments, and Muse uses its own recipient markers.
pub(super) enum PromptFormat {
    Default,
    Qwen4,
    Mistral(Option<crate::tokenizer::tekken::TekkenMeta>),
    Template {
        template: Box<crate::server::OneTurnTemplate>,
        exam_tokens: u64,
    },
}

impl PromptFormat {
    pub(super) fn for_model(
        dir: &std::path::Path,
        family: crate::model_spec::ModelFamily,
    ) -> Result<Self, String> {
        use crate::model_spec::ModelFamily;
        let text = crate::model_text::ModelText::open(dir)?;
        if text.uses_tekken_protocol() {
            return Ok(Self::Mistral(text.tekken_meta().transpose()?));
        }
        if !matches!(family, ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer) {
            return Ok(Self::Default);
        }
        if text.uses_qwen4_protocol() {
            return Ok(Self::Qwen4);
        }
        Ok(
            crate::server::OneTurnTemplate::load(&text)?.map_or(Self::Default, |template| {
                Self::Template {
                    template: Box::new(template),
                    exam_tokens: OUTPUT,
                }
            }),
        )
    }

    pub(super) fn encode(&self, tok: &Tokenizer, text: &str) -> Result<Vec<i32>, String> {
        match self {
            Self::Qwen4 => crate::model_text::encode_qwen4_one_turn(tok, text, None, false),
            Self::Mistral(meta) => {
                crate::model_text::encode_mistral_one_turn(tok, text, None, Some("low"), meta.as_ref())
            }
            Self::Template { template, .. } => {
                let prompt = template.render_effort(text, None, Some(template.brief_effort()))?;
                Ok(tok.encode(&prompt, true))
            }
            Self::Default if tok.token_id("<|im_start|>").is_some() => {
                Ok(tok.encode(&format_qwen3_chat(text, None, false), true))
            }
            Self::Default => Ok(tok.encode(text, false)),
        }
    }

    // TODO(rusty-bends-overhaul): a longer response must fit the same
    // prompt reserve as a foreground request. The original 96-token
    // request still goes through each engine's ordinary length checks.
    pub(super) fn output_for(&self, prompt_len: u64, max_ctx: u64) -> u64 {
        if !matches!(self, Self::Template { template, .. } if template.brief_effort() != "none") {
            return OUTPUT;
        }
        crate::core::budget::advertised_served_ctx(max_ctx)
            .saturating_sub(prompt_len)
            .clamp(OUTPUT, REASONING_OUTPUT)
    }

    /// Some chat templates require a reasoning preamble. On the original
    /// 96-token budget entire cases could end before the visible answer.
    /// Use a common allowance across the exam, including on small owners.
    pub(super) fn plan_exam(
        &mut self,
        tok: &Tokenizer,
        course: &Curriculum,
        max_ctx: u64,
    ) -> Result<(), String> {
        let mut limit = self.output_for(0, max_ctx);
        for prompt in &course.exams {
            if limit == OUTPUT {
                break;
            }
            let count = self.encode(tok, &prompt.text)?.len() as u64;
            limit = limit.min(self.output_for(count, max_ctx));
        }
        if let Self::Template { exam_tokens, .. } = self {
            *exam_tokens = limit;
        }
        Ok(())
    }

    fn exam_tokens(&self) -> u64 {
        match self {
            Self::Template { exam_tokens, .. } => *exam_tokens,
            _ => OUTPUT,
        }
    }

    /// Effort and response length affect the exam. Preserve the signatures of
    /// templates that already supported switching reasoning off.
    pub(super) fn suite_id(&self, base: [u8; 32]) -> [u8; 32] {
        if let Self::Template {
            template,
            exam_tokens,
        } = self
        {
            let effort = template.brief_effort();
            if effort != "none" {
                let mut hash = crate::synapse::recipe_cache::Sha256::new();
                hash.update(&base);
                hash.update_str(effort);
                if *exam_tokens != OUTPUT {
                    hash.update_u64(*exam_tokens);
                }
                return hash.finalize();
            }
        }
        base
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Score {
    proposed: u64,
    accepted: u64,
    wall: f64,
    decode: f64,
}
impl Score {
    fn add(&mut self, r: &GenReport, wall: f64) {
        self.proposed += r.drafted;
        self.accepted += r.draft_accepted;
        self.wall += wall;
        self.decode += r.decode_ms;
    }
    fn rate(self) -> f64 {
        self.accepted as f64 / self.proposed.max(1) as f64
    }
    fn valid(self) -> bool {
        self.accepted <= self.proposed
            && self.wall > 0.
            && self.wall.is_finite()
            && self.decode > 0.
            && self.decode.is_finite()
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Comparison {
    plain: Score,
    current: Score,
    candidate: Score,
    previous: Score,
}

/// The first promotion can revert to the original drafter or a cold seed.
enum Previous {
    Target,
    Draft(Option<Arc<Model>>),
}

pub(crate) struct Trial {
    pub step: u64,
    pub index: usize,
    seed: bool,
    current: Option<Arc<Model>>,
    previous: Option<Previous>,
    pub candidate: Arc<Model>,
    totals: Vec<Comparison>,
    labels: Vec<LabelCheck>,
    targets: Vec<f64>,
}
impl Trial {
    pub fn new(s: &State, c: &Curriculum, promotion: Promotion) -> Self {
        let previous = s.active.as_ref().and_then(|_| {
            if !s.rollback || promotion != Promotion::Automatic || s.rollback_changes_locked_rank()
            {
                return None;
            }
            match &s.backup {
                None if s.binding.kind == Backend::Seed => Some(Previous::Target),
                other => Some(Previous::Draft(other.clone())),
            }
        });
        Self {
            previous,
            step: s.steps,
            index: 0,
            seed: s.binding.kind == Backend::Seed,
            current: s.active.clone(),
            candidate: s.learner.clone(),
            totals: vec![Comparison::default(); c.groups.len()],
            labels: vec![LabelCheck::default(); c.groups.len()],
            targets: c
                .groups
                .iter()
                .map(|(key, goal)| *s.goals.get(key).unwrap_or(goal))
                .collect(),
        }
    }
    /// Run exactly one case on the resident engine. The two speculative
    /// executions alternate order to spread warmup effects between them.
    pub fn case(
        &mut self,
        eng: &mut dyn GenEngine,
        tok: &Tokenizer,
        format: &PromptFormat,
        c: &Curriculum,
        width: u64,
        source: Source,
        cancel: &AtomicBool,
    ) -> Result<bool, String> {
        let case = &c.exams[self.index];
        let prompt = format.encode(tok, &case.text)?;
        let max_new = format.exam_tokens();
        if prompt.is_empty() || prompt.len() as u64 + max_new + width + 1 > eng.max_ctx() {
            return Err("DFusion evaluation prompt does not fit the resident context".into());
        }
        let mut call =
            |plain: bool, model: Option<Arc<Model>>| -> Result<Option<(GenReport, f64)>, String> {
                if cancel.load(Ordering::Acquire) {
                    return Ok(None);
                }
                let p = GenParams {
                    max_new,
                    cache_prompt: false,
                    non_speculative: plain,
                    spec_k: (!plain).then_some(width),
                    force_draft_k: (!plain).then_some(width),
                    extra_eos_ids: tok.token_id("<|im_end|>").into_iter().collect(),
                    dfusion: model.map(|m| Tap::new(Some(m), None, 0, History::default())),
                    ..GenParams::default()
                };
                let start = Instant::now();
                let r = eng.generate_cancellable(&prompt, &p, Some(cancel), &mut |_| {})?;
                let wall = start.elapsed().as_secs_f64() * 1000.;
                if r.stopped_by_cancel || cancel.load(Ordering::Acquire) {
                    return Ok(None);
                }
                if plain && r.drafted != 0
                    || r.draft_accepted > r.drafted
                    || r.drafted > r.launches.saturating_mul(width)
                {
                    return Err("DFusion evaluation width or verifier counters disagree".into());
                }
                Ok(Some((r, wall)))
            };
        let Some((k0, k0_ms)) = call(true, None)? else {
            return Ok(false);
        };
        let mut runs = [None, None, None];
        let n = if matches!(self.previous, Some(Previous::Draft(_))) {
            3
        } else {
            2
        };
        // Rotate the order on each case. Do not tally a partial case if
        // foreground work interrupted any of its runs.
        for i in 0..n {
            let slot = (self.index + i) % n;
            let model = match slot {
                0 if self.seed && self.current.is_none() => continue,
                0 => self.current.clone(),
                1 => Some(self.candidate.clone()),
                _ => match &self.previous {
                    Some(Previous::Draft(m)) => m.clone(),
                    _ => unreachable!(),
                },
            };
            let Some((r, ms)) = call(false, model)? else {
                return Ok(false);
            };
            // TODO(rusty-bends-overhaul): no score may influence routing,
            // promotion or rollback unless all continuations equal K=0.
            if r.generated_tokens != k0.generated_tokens {
                return Err("DFusion validation failed token identity against K=0".into());
            }
            runs[slot] = Some((r, ms));
        }
        // Keep the label check outside the measured runs. Only the target
        // reply is classified, once, after all executions have agreed.
        if c.groups[0].0 != "all" {
            let labels = c.automatic_labels(tok, &prompt, &k0.generated_tokens, source);
            self.labels[case.group as usize].record(source, labels, case.group);
        }
        let stats = &mut self.totals[case.group as usize];
        stats.plain.add(&k0, k0_ms);
        for (run, score) in runs.iter().zip([
            &mut stats.current,
            &mut stats.candidate,
            &mut stats.previous,
        ]) {
            if let Some((r, ms)) = run {
                score.add(r, *ms);
            } else {
                score.add(&k0, k0_ms);
            }
        }
        self.index += 1;
        Ok(self.index == c.exams.len())
    }

    /// A rollback must protect each category and win by at least 5% across
    /// the suite. For a cold seed there is no prior acceptance floor. The
    /// target must instead beat the deployed model in every category.
    fn should_revert(&self, o: &Options) -> bool {
        let Some(previous) = &self.previous else {
            return false;
        };
        let mut wall = [0.; 2];
        let mut decode = [0.; 2];
        for (goal, t) in self.targets.iter().zip(&self.totals) {
            let (prev, now) = (t.previous, t.current);
            if !prev.valid()
                || prev.wall > now.wall * (1. + o.overhead)
                || prev.decode > now.decode * (1. + o.overhead)
            {
                return false;
            }
            match previous {
                Previous::Target if prev.wall >= now.wall || prev.decode >= now.decode => {
                    return false
                }
                Previous::Draft(_)
                    if prev.proposed < MIN_PROPOSALS
                        || (now.rate() >= *goal && prev.rate() < *goal)
                        || prev.rate() + MARGIN < now.rate().min(*goal)
                        || prev.wall > t.plain.wall =>
                {
                    return false
                }
                _ => (),
            }
            wall[0] += prev.wall;
            wall[1] += now.wall;
            decode[0] += prev.decode;
            decode[1] += now.decode;
        }
        wall[0] * 1.05 <= wall[1] && decode[0] < decode[1]
    }

    /// Score each category separately. Traffic volume can never vote down a
    /// user's less frequent goal. The target's extra token is excluded from α.
    pub fn finish(self, s: &mut State, c: &Curriculum, o: &Options) -> Result<(), String> {
        if s.steps != self.step || s.readonly || s.lock == Lock::Frozen || s.pending.is_some() {
            return Err("stale or frozen DFusion trial".into());
        }
        let may_abstain = self.seed && o.seed_can_skip;
        for t in &self.totals {
            if !t.plain.valid()
                || !t.current.valid()
                || !t.candidate.valid()
                || (!may_abstain
                    && (t.candidate.proposed < MIN_PROPOSALS
                        || (!(self.seed && self.current.is_none())
                            && t.current.proposed < MIN_PROPOSALS)))
            {
                return Err(format!("insufficient DFusion validation data (need {MIN_PROPOSALS} proposals per category and positive timings)"));
            }
        }
        for ((name, _), check) in c.groups.iter().zip(&self.labels) {
            s.metrics.entry(name.clone()).or_default().labels = *check;
        }
        let mut safe = true;
        let mut covered = true;
        let mut gain = 0.;
        let mut current_met = true;
        let mut next_met = true;
        let mut cost = [0.; 3];
        let mut baseline = [0.; 3];
        for (((name, _), goal), t) in c.groups.iter().zip(&self.targets).zip(&self.totals) {
            let data = s.metrics.entry(name.clone()).or_default();
            // An unfamiliar suffix can legitimately produce no seed proposals.
            // Keep the last reliable floor. A sparse exam cannot justify a
            // promotion, more rank, or a declaration that the goal was met.
            let enough = t.candidate.proposed >= MIN_PROPOSALS;
            covered &= enough;
            let measured = t.current.proposed >= MIN_PROPOSALS;
            let cold = may_abstain && self.current.is_none();
            if measured || self.current.is_none() {
                data.validation = (!cold).then(|| t.current.rate());
            }
            let old = data.validation.unwrap_or(0.);
            let new = t.candidate.rate();
            let (old_speed, new_speed) = (
                t.plain.wall / t.current.wall,
                t.plain.wall / t.candidate.wall,
            );
            current_met &= measured && old >= *goal && old_speed >= 1.;
            next_met &= enough && new >= *goal && new_speed >= 1.;
            data.speed = (!cold).then_some(old_speed);
            data.bypass = old_speed < 1.;
            data.candidate = enough.then_some(new);
            // Wall time covers the entire exam, including plain steps. A
            // timing with no acceptance score identifies a sparse trial.
            data.candidate_speed = Some(new_speed);
            gain += new.min(*goal) - old.min(*goal);
            // A protected category must remain above its floor, and no
            // category can pay a large latency penalty for another one.
            safe &= (old < *goal || new >= *goal)
                && new + MARGIN >= old.min(*goal)
                && t.candidate.wall <= t.current.wall * (1. + o.overhead)
                && t.candidate.decode <= t.current.decode * (1. + o.overhead);
            for (i, q) in [t.plain, t.current, t.candidate].iter().enumerate() {
                cost[i] += q.wall;
                baseline[i] += q.decode;
            }
        }
        let smaller = self
            .current
            .as_ref()
            .is_some_and(|m| self.candidate.adapter.rank() < m.adapter.rank());
        let faster = cost[2] * 1.05 <= cost[1] && baseline[2] <= baseline[1];
        let worthwhile = faster
            || (gain > MARGIN || smaller && gain >= -MARGIN)
                && cost[2] <= cost[1] * (1. + o.overhead)
                && baseline[2] <= baseline[1] * (1. + o.overhead);
        // Growing the live model pays for itself only with measured
        // throughput. A higher match rate by itself cannot justify growth.
        let larger = self
            .current
            .as_ref()
            .is_some_and(|m| self.candidate.adapter.rank() > m.adapter.rank());
        let passes = covered
            && safe
            && worthwhile
            && (!larger || faster)
            && cost[2] * o.min_speedup <= cost[0]
            && baseline[2] < baseline[0];
        let shrinking = s.shrinking;
        s.shrinking = false;
        s.evaluated = s.steps;
        s.trials = s.trials.saturating_add(1);
        if !passes && o.promotion == Promotion::Automatic && self.should_revert(o) {
            let rank = self
                .current
                .as_ref()
                .ok_or("missing DFusion active head")?
                .adapter
                .rank();
            s.rollback(rank)?;
            s.auto_rollbacks = s.auto_rollbacks.saturating_add(1);
            for (((name, _), t), check) in c.groups.iter().zip(&self.totals).zip(&self.labels) {
                let data = s.metrics.entry(name.clone()).or_default();
                data.labels = *check;
                data.validation = (t.previous.proposed != 0).then(|| t.previous.rate());
                data.speed = Some(t.plain.wall / t.previous.wall);
            }
            return Ok(());
        }
        if passes {
            s.pending = Some(self.candidate);
            s.stalled = 0;
            if o.promotion != Promotion::Automatic {
                return Ok(());
            }
            s.promote()?;
        } else {
            s.stalled = s.stalled.saturating_add(1);
            // Failed shape experiments never displace the best weights.
            if let Some(best) = &s.active {
                if shrinking {
                    s.learner = best.clone();
                }
            }
        }
        let met = if passes { next_met } else { current_met };
        s.streak = if met { s.streak.saturating_add(1) } else { 0 };
        if shrinking && !passes {
            s.status = if met { SETTLED } else { LIMITED };
        } else if s.streak >= 2 {
            if !shrink(s, o)? {
                s.status = SETTLED;
            }
        } else if !met
            && s.stalled >= patience(o.growth)
            && (!covered || (!grow(s, o)? && !shrink(s, o)?))
        {
            s.status = LIMITED;
        }
        if s.status != EMPTY {
            if let Some(best) = s.active.as_ref() {
                s.learner = best.clone();
            }
        }
        Ok(())
    }
}
fn patience(growth: Growth) -> u64 {
    match growth {
        Growth::Conservative => 4,
        Growth::Auto | Growth::Fixed => 3,
        Growth::Aggressive => 2,
    }
}
fn resizable(s: &State, o: &Options) -> bool {
    !s.readonly && matches!(s.lock, Lock::Open | Lock::First) && o.growth != Growth::Fixed
}
fn grow(s: &mut State, o: &Options) -> Result<bool, String> {
    if !resizable(s, o) {
        return Ok(false);
    }
    let rank = s.learner.adapter.rank();
    let next = (s.high_rank.max(rank) * 2).min(o.max_rank);
    if next <= s.high_rank.max(rank) || o.available(next, s.binding.kind.extra()).is_err() {
        return Ok(false);
    }
    // TODO(rusty-bends-overhaul): a successful resize fits both the persistent
    // head ceiling and the peak training reservation before it becomes live.
    let mut next_model = (*s.learner).clone();
    next_model.adapter.resize(next)?;
    if next_model.fits(o).is_err() {
        return Ok(false);
    }
    s.learner = Arc::new(next_model);
    s.high_rank = next;
    s.stalled = 0;
    s.status = EMPTY;
    Ok(true)
}
fn shrink(s: &mut State, o: &Options) -> Result<bool, String> {
    if !resizable(s, o) || !o.shrink {
        return Ok(false);
    }
    let Some(best) = s.active.as_ref() else {
        return Ok(false);
    };
    let rank = best.adapter.rank();
    if rank <= 1 {
        return Ok(false);
    }
    let mut next = (**best).clone();
    next.adapter.resize((rank / 2).max(1))?;
    s.learner = Arc::new(next);
    s.shrinking = true;
    s.stalled = 0;
    s.streak = 0;
    s.status = EMPTY;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_exams_select_a_supported_effort_and_invalidate_default_effort_scores() {
        use crate::model_spec::ModelFamily;
        let dir = std::env::temp_dir().join(format!("gaudium-brief-exam-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chat_template.jinja");
        std::fs::write(
            &path,
            "{% set level = reasoning_effort | default('high', true) %}\
             {% if level not in ['low', 'high'] %}{{ raise_exception('unknown level') }}{% endif %}\
             {{ level }}:{{ messages[0].content }}",
        )
        .unwrap();
        let mut format = PromptFormat::for_model(&dir, ModelFamily::MuseGlimmer).unwrap();
        let PromptFormat::Template { template: t, .. } = &format else {
            panic!("missing recipient template")
        };
        assert_eq!(t.render("Hi", None, true).unwrap(), "high:Hi");
        assert_eq!(
            t.render_effort("Hi", None, Some(t.brief_effort())).unwrap(),
            "low:Hi"
        );
        let base = [1; 32];
        assert_ne!(format.suite_id(base), base);
        assert_ne!(format.suite_id(base), format.suite_id([2; 32]));
        let previous = format.suite_id(base);
        let tok = crate::tokenizer::test_tokenizer(&[]);
        let (_, _, course) = setup();
        let longest = course
            .exams
            .iter()
            .map(|p| format.encode(&tok, &p.text).unwrap().len() as u64)
            .max()
            .unwrap();
        let reserved = crate::core::budget::engine_ctx_reserve();
        assert_eq!(format.output_for(u64::MAX, 1), OUTPUT);
        format.plan_exam(&tok, &course, 4096).unwrap();
        assert_eq!(format.exam_tokens(), REASONING_OUTPUT);
        let longer = format.suite_id(base);
        assert_ne!(longer, previous);
        format.plan_exam(&tok, &course, 1_048_576).unwrap();
        assert_eq!(format.suite_id(base), longer);
        format
            .plan_exam(&tok, &course, longest + reserved + 144)
            .unwrap();
        assert_eq!(format.exam_tokens(), 144);
        assert_ne!(format.suite_id(base), longer);
        format
            .plan_exam(&tok, &course, longest + reserved + OUTPUT)
            .unwrap();
        assert_eq!(format.suite_id(base), previous);
        std::fs::write(&path, "{{ enable_thinking }}:{{ messages[0].content }}").unwrap();
        let off = PromptFormat::for_model(&dir, ModelFamily::MuseGlimmer).unwrap();
        assert_eq!(off.suite_id(base), base);
        assert_eq!(off.output_for(1, 4096), OUTPUT);
        assert_eq!(PromptFormat::Qwen4.output_for(1, 4096), OUTPUT);
        assert_eq!(PromptFormat::Qwen4.suite_id(base), base);
        std::fs::remove_dir_all(dir).unwrap();
    }
    use crate::dfusion::{checkpoint::Binding, Arguments};
    fn setup() -> (State, Options, Curriculum) {
        let mut a = Arguments::default();
        a.set("--dfusion-file", "sample".into()).unwrap();
        a.set("--dfusion-threshold", "code=80,prose=30".into())
            .unwrap();
        let o = a.finish().unwrap().unwrap();
        let c = Curriculum::new(&o).unwrap();
        let s = State::new(
            Binding {
                kind: Backend::DSpine,
                vocab: 256,
                digest: [1; 32],
                needs: None,
            },
            8,
        )
        .unwrap();
        (s, o, c)
    }
    fn score(n: u64, ms: f64) -> Score {
        Score {
            proposed: 100,
            accepted: n,
            wall: ms,
            decode: ms * 0.9,
        }
    }
    fn run(s: &mut State, o: &Options, c: &Curriculum, old: [u64; 2], new: [u64; 2], ms: f64) {
        s.steps += o.interval;
        let mut t = Trial::new(s, c, o.promotion);
        for i in 0..2 {
            t.totals[i] = Comparison {
                plain: score(0, 40.),
                current: score(old[i], 20.),
                candidate: score(new[i], ms),
                previous: score(old[i], 20.),
            };
        }
        t.finish(s, c, o).unwrap();
    }
    #[test]
    fn sparse_seed_trials_continue_without_inventing_a_score_or_growing() {
        let (mut s, mut o, c) = setup();
        s.binding.kind = Backend::Seed;
        o.seed_can_skip = true;
        assert_ne!(Curriculum::new(&o).unwrap().signature, c.signature);
        s.learner = Arc::new(Model::new(Backend::Seed, 8).unwrap());
        let plain = Score {
            proposed: 0,
            ..score(0, 20.)
        };
        for _ in 0..patience(o.growth) {
            s.steps += o.interval;
            let mut t = Trial::new(&s, &c, o.promotion);
            t.totals.fill(Comparison {
                plain,
                current: plain,
                candidate: score(90, 10.),
                ..Comparison::default()
            });
            t.totals[1].candidate = Score {
                proposed: 7,
                ..score(7, 8.)
            };
            t.finish(&mut s, &c, &o).unwrap();
            assert_eq!(s.steps, s.evaluated);
            assert_eq!(s.metrics["code"].candidate, Some(0.9));
            assert_eq!(s.metrics["code"].validation, None);
            assert_eq!(s.metrics["code"].speed, None);
            assert_eq!(s.metrics["prose"].candidate, None);
            assert_eq!(s.metrics["prose"].candidate_speed, Some(2.5));
            assert_eq!(s.learner.adapter.rank(), 8);
            assert!(s.active.is_none() && s.pending.is_none());
        }
        assert_eq!(s.status, LIMITED);
    }

    #[test]
    fn rare_seed_matches_preserve_an_existing_floor_without_blocking_recovery() {
        let (mut s, mut o, c) = setup();
        s.binding.kind = Backend::Seed;
        o.seed_can_skip = true;
        assert_ne!(Curriculum::new(&o).unwrap().signature, c.signature);
        s.learner = Arc::new(Model::new(Backend::Seed, 8).unwrap());
        s.active = Some(s.learner.clone());
        s.metrics.entry("code".into()).or_default().validation = Some(0.9);
        for next in [79, 85] {
            s.steps += o.interval;
            let mut t = Trial::new(&s, &c, o.promotion);
            t.totals.fill(Comparison {
                plain: score(0, 20.),
                current: Score {
                    proposed: 0,
                    ..score(0, 20.)
                },
                candidate: score(next, 10.),
                ..Comparison::default()
            });
            t.finish(&mut s, &c, &o).unwrap();
            if next < 80 {
                assert_eq!(s.metrics["code"].validation, Some(0.9));
                assert_eq!(s.promotions, 0);
            }
        }
        assert_eq!(s.promotions, 1);
        assert_eq!(s.metrics["code"].validation, Some(0.85));
    }

    #[test]
    fn meeting_one_goal_does_not_buy_a_regression_in_another() {
        let (mut s, o, c) = setup();
        run(&mut s, &o, &c, [81, 10], [79, 45], 15.);
        assert!(s.active.is_none());
        run(&mut s, &o, &c, [81, 10], [82, 40], 22.);
        assert!(s.active.is_none());
        run(&mut s, &o, &c, [81, 10], [82, 40], 19.);
        assert!(s.active.is_some());
        assert_eq!(s.lock, Lock::Fixed);
        assert_eq!(s.metrics["prose"].validation, Some(0.4));
        assert_eq!(s.status, EMPTY);
        run(&mut s, &o, &c, [82, 40], [81, 37], 21.);
        assert_eq!(s.status, SETTLED);
    }
    #[test]
    fn automatic_rollback_requires_a_remeasured_winner_and_preserves_protected_goals() {
        let (mut s, o, c) = setup();
        run(&mut s, &o, &c, [81, 10], [82, 40], 19.);
        assert!(s.active.is_some() && s.rollback);
        for (promotion, rate, time, restored) in [
            (Promotion::Manual, 81, 15., false),
            (Promotion::Restart, 81, 15., false),
            (Promotion::Automatic, 79, 15., false),
            (Promotion::Automatic, 81, 19.8, false),
            (Promotion::Automatic, 81, 15., true),
        ] {
            let mut state = s.clone();
            let mut opts = o.clone();
            opts.promotion = promotion;
            let mut t = Trial::new(&state, &c, promotion);
            for group in &mut t.totals {
                *group = Comparison {
                    plain: score(0, 40.),
                    current: score(82, 20.),
                    candidate: score(30, 21.),
                    previous: score(rate, time),
                };
            }
            t.finish(&mut state, &c, &opts).unwrap();
            assert_eq!(state.active.is_none(), restored);
            assert_eq!(state.auto_rollbacks, u64::from(restored));
            assert_eq!(state.rollback, !restored);
            if restored {
                assert_eq!(state.metrics["code"].validation, Some(0.81));
                assert_eq!(state.metrics["prose"].candidate, None);
            }
        }
    }
    #[test]
    fn rollback_respects_the_shape_lock_and_the_cold_seed() {
        let (mut s, o, c) = setup();
        s.binding.kind = Backend::Seed;
        let head = Arc::new(Model::new(Backend::Seed, 8).unwrap());
        s.pending = Some(head);
        s.promote().unwrap();
        s.backup = Some(Arc::new(Model::new(Backend::Seed, 4).unwrap()));
        assert!(Trial::new(&s, &c, o.promotion).previous.is_none());
        s.backup = None;
        let mut t = Trial::new(&s, &c, o.promotion);
        assert!(matches!(t.previous, Some(Previous::Target)));
        for group in &mut t.totals {
            *group = Comparison {
                plain: score(0, 10.),
                previous: Score {
                    proposed: 0,
                    ..score(0, 10.)
                },
                current: score(5, 12.),
                candidate: score(8, 12.),
            };
        }
        t.totals[0].current = score(50, 9.);
        assert!(!t.should_revert(&o));
        t.totals[0].current = score(5, 12.);
        t.finish(&mut s, &c, &o).unwrap();
        assert!(s.active.is_none());
        assert_eq!(s.auto_rollbacks, 1);
        assert_eq!(s.metrics["code"].validation, None);
    }
    #[test]
    fn growth_is_bounded_and_reversible() {
        let (mut s, mut o, c) = setup();
        o.max_rank = 16;
        for _ in 0..6 {
            run(&mut s, &o, &c, [90, 1], [89, 0], 23.)
        }
        assert_eq!(s.learner.adapter.rank(), 16);
        assert_eq!(s.status, LIMITED);
        let (mut s, o, c) = setup();
        s.lock = Lock::Open;
        run(&mut s, &o, &c, [81, 10], [82, 40], 19.);
        run(&mut s, &o, &c, [82, 40], [82, 40], 20.);
        assert!(s.shrinking);
        assert_eq!(s.learner.adapter.rank(), 4);
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
        run(&mut s, &o, &c, [82, 40], [55, 32], 18.);
        assert_eq!(s.learner.adapter.rank(), 8);
        assert_eq!(s.status, SETTLED);
    }
    #[test]
    fn growing_a_live_head_needs_more_than_higher_acceptance() {
        let (mut s, mut o, c) = setup();
        s.lock = Lock::Open;
        run(&mut s, &o, &c, [73, 12], [82, 20], 19.);
        assert!(grow(&mut s, &o).unwrap());
        run(&mut s, &o, &c, [82, 20], [84, 30], 20.);
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
        o.min_speedup = 3.;
        run(&mut s, &o, &c, [82, 20], [84, 30], 18.);
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 8);
        o.min_speedup = 1.05;
        run(&mut s, &o, &c, [82, 20], [84, 30], 18.);
        assert_eq!(s.active.as_ref().unwrap().adapter.rank(), 16);
    }
    #[test]
    fn staged_validation_never_relabels_the_incumbent() {
        let (mut s, mut o, c) = setup();
        o.promotion = Promotion::Manual;
        run(&mut s, &o, &c, [76, 12], [82, 40], 19.);
        assert!(s.pending.is_some() && s.active.is_none());
        assert_eq!(s.metrics["prose"].validation, Some(0.12));
        assert_eq!(s.metrics["prose"].candidate, Some(0.4));
        s.promote().unwrap();
        assert_eq!(s.metrics["prose"].validation, Some(0.4));
    }
    #[test]
    fn cap_and_freeze_are_applied_before_growth() {
        let (mut s, mut o, _) = setup();
        o.max_size = s.learner.size();
        assert!(!grow(&mut s, &o).unwrap());
        o.max_size *= 4;
        o.max_parameters = s.learner.adapter.parameters();
        assert!(!grow(&mut s, &o).unwrap());
        o.max_parameters *= 4;
        s.lock = Lock::Fixed;
        assert!(!grow(&mut s, &o).unwrap());
        s.lock = Lock::Frozen;
        assert!(!grow(&mut s, &o).unwrap());
        s.lock = Lock::Open;
        assert!(grow(&mut s, &o).unwrap());
        assert_eq!(s.learner.adapter.rank(), 16);
    }
}

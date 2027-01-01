//! Training of the mind reader's probes on the host: what `tools/nic_insight/train_probes.py`
//! does offline, as the engine's own bounded step (`--mind-reader auto`).
//!
//! A probe is a logistic regression on the integers a NIC core computes with: every hidden value
//! in 12-bit fixed point ([`twin::dec16`]). It is fitted by mini-batch Adam on standardised
//! inputs, folded back to the raw inputs, rounded to signed bytes and scored once, after the
//! rounding, on the prompts held out of the training. So the held-out numbers are those of the
//! arithmetic the card runs. A probe that does not beat always guessing the commoner class is
//! not kept.
//!
//! Labels need no human. Each is read off the reply itself ([`label_reply`]): whether a token is
//! inside a code fence, inside the model's reasoning, prose of a language, and whether the token
//! that followed was one the model was unsure of.

use super::layout as fw;
use super::probes::{HeldOut, Probe, ProbeSet};
use super::twin;

/// What the probes tell apart, in the order of a row's labels.
pub const NAMES: [&str; 8] = ["uncertain", "code", "thinking", "lang-en", "lang-de", "lang-fr", "lang-es", "lang-zh"];
/// A top-1 probability below this is "unsure" (the threshold the offline trainer was run with).
pub const UNSURE_BELOW: f64 = 0.9;
/// Fewest labelled rows of a part (training, held out) a probe is trained or scored on.
const MIN_ROWS: usize = 50;
const EPOCHS: usize = 14;
/// Fewest Adam steps of a fit: a small capture takes more passes, so that it gets the steps the
/// offline trainer's larger captures had.
const MIN_STEPS: usize = 1000;
const BATCH: usize = 512;
const RATE: f32 = 2e-3;
const DECAYS: [f32; 3] = [1e-3, 3e-2, 3e-1];

/// A row's label for one probe.
pub const NO: i8 = 0;
pub const YES: i8 = 1;
pub const UNKNOWN: i8 = -1;
pub type Labels = [i8; NAMES.len()];

fn title(name: &str) -> (&'static str, &'static str, String) {
    match name {
        "uncertain" => (
            "Uncertain",
            "next",
            format!("the model was unsure of the token that follows (its top choice had less than {:.0}% of the probability)", UNSURE_BELOW * 100.0),
        ),
        "code" => ("Code", "token", "the token is inside a code block".into()),
        "thinking" => ("Reasoning", "token", "the token is part of the model's reasoning, not of its answer".into()),
        "lang-en" => ("English", "token", "the token is English prose (not code)".into()),
        "lang-de" => ("German", "token", "the token is German prose (not code)".into()),
        "lang-fr" => ("French", "token", "the token is French prose (not code)".into()),
        "lang-es" => ("Spanish", "token", "the token is Spanish prose (not code)".into()),
        _ => ("Chinese", "token", "the token is Chinese prose (not code)".into()),
    }
}

// ---------------------------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------------------------

const WORDS: [(&str, &str); 4] = [
    ("en", "the and is of to that it for with as this are be on not you can by or which have from was will their"),
    ("de", "der die das und ist nicht ein eine zu den mit von für auf sich dem des auch als wie bei oder wird sind ich wir"),
    ("fr", "le les et est des une du que qui pour dans pas au ce sur avec par plus sont il nous vous cette être"),
    ("es", "el los las y es que un una por para con no se del al lo como más su son pero esta este muy"),
];

/// The language of a stretch of prose by its script and its function words, or `None` when they
/// do not say.
pub fn language_of(text: &str) -> Option<&'static str> {
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    if letters.len() < 12 {
        return None;
    }
    if 2 * letters.iter().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).count() >= letters.len() {
        return Some("zh");
    }
    let lower = text.to_lowercase();
    let mut hits = [0usize; WORDS.len()];
    for word in lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
        for (k, (_, list)) in WORDS.iter().enumerate() {
            hits[k] += usize::from(list.split(' ').any(|w| w == word));
        }
    }
    // the most hits, the earlier language on a tie; it must lead the runner-up two to one
    let best = (0..WORDS.len()).max_by_key(|&k| (hits[k], WORDS.len() - k))?;
    let next = (0..WORDS.len()).filter(|&k| k != best).map(|k| hits[k]).max().unwrap_or(0);
    (hits[best] >= 4 && hits[best] >= 2 * next).then_some(WORDS[best].0)
}

/// What is known of one reply before its rows are labelled.
pub struct Reply<'a> {
    /// The bytes of each reply token, in order.
    pub pieces: &'a [Vec<u8>],
    /// The log-probability each reply token was given with (`None`: the engine reports none).
    pub logprobs: &'a [Option<f64>],
    /// The reply begins inside the model's reasoning (the prompt opened it).
    pub starts_reasoning: bool,
    /// The end of the prompt, for a mark the prompt begins and the reply finishes (a
    /// chat form whose reasoning opens with the turn header and the model's first tokens).
    pub lead: &'a [u8],
    /// The marks that open and close the reasoning in this model's text.
    pub think_open: &'a [u8],
    pub think_close: &'a [u8],
    /// The language the prompt asked the answer to be in (`None`: none asked).
    pub asked: Option<&'static str>,
}

fn occurrences(text: &[u8], mark: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if mark.is_empty() || text.len() < mark.len() {
        return out;
    }
    let mut at = 0;
    while at + mark.len() <= text.len() {
        if &text[at..at + mark.len()] == mark {
            out.push((at, at + mark.len()));
            at += mark.len();
        } else {
            at += 1;
        }
    }
    out
}

/// The labels of every reply token: row `g` is the hidden state that read token `g`, so its
/// "uncertain" label is about token `g + 1`, the one it gave.
// TODO(proof #1217): a token that carries a mark (fence, reasoning tag) has no
// code/reasoning label; a language label is never set on a token inside a fence.
pub fn label_reply(r: &Reply<'_>) -> Vec<Labels> {
    let n = r.pieces.len();
    let mut spans = Vec::with_capacity(n);
    // (a mark that ends inside the prompt is the caller's: `starts_reasoning`)
    let mut text = r.lead.to_vec();
    for p in r.pieces {
        spans.push((text.len(), text.len() + p.len()));
        text.extend_from_slice(p);
    }
    // marks as (start, end, kind): 0 opens the reasoning, 1 closes it, 2 is a code fence
    let mut marks: Vec<(usize, usize, u8)> = Vec::new();
    marks.extend(occurrences(&text, r.think_open).into_iter().map(|(a, b)| (a, b, 0)));
    marks.extend(occurrences(&text, r.think_close).into_iter().map(|(a, b)| (a, b, 1)));
    marks.extend(occurrences(&text, b"```").into_iter().map(|(a, b)| (a, b, 2)));
    marks.sort_unstable();
    let mut out = vec![[UNKNOWN; NAMES.len()]; n];
    let (mut in_think, mut in_code) = (r.starts_reasoning, false);
    // stretches of prose: (inside the reasoning, its bytes, its rows)
    let mut stretches: Vec<(bool, Vec<u8>, Vec<usize>)> = Vec::new();
    let mut open: Option<(bool, Vec<u8>, Vec<usize>)> = None;
    let mut next_mark = 0;
    for (g, &(start, end)) in spans.iter().enumerate() {
        let (mut fence, mut tag) = (false, false);
        while next_mark < marks.len() && marks[next_mark].1 <= start {
            next_mark += 1;
        }
        let mut m = next_mark;
        while m < marks.len() && marks[m].0 < end.max(start + 1) && start < marks[m].1 {
            let (_, mark_end, kind) = marks[m];
            if kind == 2 {
                fence = true;
            } else {
                tag = true;
            }
            // the token that ends a mark switches the state
            if mark_end <= end {
                match kind {
                    0 => (in_think, in_code) = (true, false),
                    1 => (in_think, in_code) = (false, false),
                    _ => in_code = !in_code,
                }
            }
            m += 1;
        }
        if let Some(&Some(lp)) = r.logprobs.get(g + 1) {
            if lp.is_finite() {
                out[g][0] = i8::from(lp.exp() < UNSURE_BELOW);
            }
        }
        if !fence && !tag {
            out[g][1] = i8::from(in_code);
            out[g][2] = i8::from(in_think);
        }
        if fence || tag || in_code {
            stretches.extend(open.take());
            if in_code && !fence {
                for lang in &mut out[g][3..] {
                    *lang = NO;
                }
            }
        } else {
            let s = open.get_or_insert_with(|| (in_think, Vec::new(), Vec::new()));
            s.1.extend_from_slice(&r.pieces[g]);
            s.2.push(g);
        }
    }
    stretches.extend(open.take());
    for (thinking, bytes, rows) in stretches {
        let lang = match r.asked {
            Some(tag) if !thinking => Some(tag),
            _ => language_of(&String::from_utf8_lossy(&bytes)),
        };
        if let Some(lang) = lang {
            for g in rows {
                for (k, name) in NAMES.iter().enumerate().skip(3) {
                    out[g][k] = i8::from(name[5..] == *lang);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The rows
// ---------------------------------------------------------------------------------------------

/// Captured rows: the fixed-point inputs of every row, the prompt each is of and its labels.
#[derive(Default)]
pub struct Data {
    pub hidden: usize,
    /// `rows * hidden` inputs as the core computes them.
    pub x: Vec<i16>,
    pub prompt: Vec<u32>,
    pub labels: Vec<Labels>,
    /// Inputs that hit the fixed-point limit.
    pub saturated: u64,
}

impl Data {
    pub fn new(hidden: usize) -> Self {
        Self { hidden, ..Self::default() }
    }

    pub fn rows(&self) -> usize {
        self.prompt.len()
    }

    /// Adds one row from its BF16 bytes (little endian, at least `hidden` values).
    pub fn push(&mut self, bf16: &[u8], x_base: i32, prompt: u32, labels: Labels) -> Result<(), String> {
        if bf16.len() < 2 * self.hidden {
            return Err("short captured row".into());
        }
        for pair in bf16[..2 * self.hidden].chunks_exact(2) {
            let (v, sat) = twin::dec16(u16::from_le_bytes([pair[0], pair[1]]), x_base, fw::X_MAX_SHIFT);
            self.saturated += u64::from(sat);
            self.x.push(v as i16);
        }
        self.prompt.push(prompt);
        self.labels.push(labels);
        Ok(())
    }

    fn row(&self, i: usize) -> &[i16] {
        &self.x[i * self.hidden..(i + 1) * self.hidden]
    }
}

// ---------------------------------------------------------------------------------------------
// The fit
// ---------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn shuffle(&mut self, v: &mut [u32]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn dot(x: &[i16], w: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (xc, wc) = (x.chunks_exact(8), w.chunks_exact(8));
    let (xr, wr) = (xc.remainder(), wc.remainder());
    for (a, b) in xc.zip(wc) {
        for k in 0..8 {
            acc[k] += f32::from(a[k]) * b[k];
        }
    }
    acc.iter().sum::<f32>() + xr.iter().zip(wr).map(|(&a, &b)| f32::from(a) * b).sum::<f32>()
}

/// Logistic regression on inputs standardised with `mu` and `sd`, by mini-batch Adam: the
/// weights and bias of the standardised inputs. The inputs stay integers: a batch's products are
/// taken with `w / sd` and corrected by `mu`.
fn fit(data: &Data, rows: &[u32], y: &[f32], mu: &[f32], sd: &[f32], decay: f32) -> (Vec<f32>, f32) {
    let d = data.hidden;
    let (mut w, mut b) = (vec![0f32; d], 0f32);
    let (mut mw, mut vw, mut mb, mut vb) = (vec![0f32; d], vec![0f32; d], 0f32, 0f32);
    let mut scaled = vec![0f32; d];
    let mut grad = vec![0f32; d];
    let mut order: Vec<u32> = (0..rows.len() as u32).collect();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut t = 0i32;
    let epochs = EPOCHS.max(MIN_STEPS.div_ceil(rows.len().div_ceil(BATCH).max(1)));
    for _ in 0..epochs {
        rng.shuffle(&mut order);
        for batch in order.chunks(BATCH) {
            let mut shift = 0f32;
            for k in 0..d {
                scaled[k] = w[k] / sd[k];
                shift += mu[k] * scaled[k];
            }
            grad.iter_mut().for_each(|g| *g = 0.0);
            let (mut gb, inv) = (0f32, 1.0 / batch.len() as f32);
            for &i in batch {
                let x = data.row(rows[i as usize] as usize);
                let z = (dot(x, &scaled) - shift + b).clamp(-30.0, 30.0);
                let g = (1.0 / (1.0 + (-z).exp()) - y[i as usize]) * inv;
                gb += g;
                for (acc, &v) in grad.iter_mut().zip(x) {
                    *acc += g * f32::from(v);
                }
            }
            t += 1;
            let (c1, c2) = (1.0 - 0.9f32.powi(t), 1.0 - 0.999f32.powi(t));
            for k in 0..d {
                let g = (grad[k] - mu[k] * gb) / sd[k] + decay * w[k];
                mw[k] = 0.9 * mw[k] + 0.1 * g;
                vw[k] = 0.999 * vw[k] + 0.001 * g * g;
                w[k] -= RATE * (mw[k] / c1) / ((vw[k] / c2).sqrt() + 1e-8);
            }
            mb = 0.9 * mb + 0.1 * gb;
            vb = 0.999 * vb + 0.001 * gb * gb;
            b -= RATE * (mb / c1) / ((vb / c2).sqrt() + 1e-8);
        }
    }
    (w, b)
}

/// Area under the ROC curve (ties share their rank); `None` with one class only.
pub fn auc(score: &[f64], y: &[i8]) -> Option<f64> {
    let mut order: Vec<usize> = (0..score.len()).collect();
    order.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
    let (mut rank_sum, mut pos) = (0f64, 0f64);
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && score[order[j + 1]] == score[order[i]] {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for &k in &order[i..=j] {
            if y[k] == YES {
                rank_sum += rank;
                pos += 1.0;
            }
        }
        i = j + 1;
    }
    let neg = score.len() as f64 - pos;
    (pos > 0.0 && neg > 0.0).then(|| (rank_sum - pos * (pos + 1.0) / 2.0) / (pos * neg))
}

/// What a probe was measured to be worth on rows it was not trained on.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub rows: usize,
    pub positive: f64,
    pub accuracy: f64,
    pub baseline: f64,
    pub auc: f64,
}

/// A trained probe: its bytes and how to read a product back.
#[derive(Debug, Clone, PartialEq)]
pub struct Trained {
    pub weights: Vec<i8>,
    pub unit: f64,
    pub bias: f64,
    pub decay: f32,
    pub train_rows: usize,
    pub held_out: Score,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Kept(Trained),
    /// Trained, and no better than the trivial guess on the held-out prompts.
    Dropped(Trained),
    Skipped(String),
}

/// Scores signed-byte weights on `rows` with the integers the card computes: `None` when a
/// product leaves the core's 32 bits, or one class is missing.
// TODO(proof #1217): every scored product fits the firmware's i32 result.
pub fn score(data: &Data, rows: &[u32], label: usize, weights: &[i8], unit: f64, bias: f64) -> Option<Score> {
    if weights.len() != data.hidden || rows.is_empty() {
        return None;
    }
    let mut scores = Vec::with_capacity(rows.len());
    let mut y = Vec::with_capacity(rows.len());
    let mut right = 0usize;
    for &i in rows {
        let raw: i64 = data.row(i as usize).iter().zip(weights).map(|(&x, &w)| i64::from(x) * i64::from(w)).sum();
        if raw.unsigned_abs() >= 1 << 31 {
            return None;
        }
        let s = raw as f64 * unit + bias;
        let truth = data.labels[i as usize][label];
        right += usize::from((s > 0.0) == (truth == YES));
        scores.push(s);
        y.push(truth);
    }
    let positive = y.iter().filter(|&&v| v == YES).count() as f64 / y.len() as f64;
    Some(Score {
        rows: rows.len(),
        positive,
        accuracy: right as f64 / rows.len() as f64,
        baseline: positive.max(1.0 - positive),
        auc: auc(&scores, &y)?,
    })
}

fn both_classes(data: &Data, rows: &[u32], label: usize) -> bool {
    let yes = rows.iter().filter(|&&i| data.labels[i as usize][label] == YES).count();
    yes > 0 && yes < rows.len()
}

fn targets(data: &Data, rows: &[u32], label: usize) -> Vec<f32> {
    rows.iter().map(|&i| f32::from(data.labels[i as usize][label])).collect()
}

fn train_one(data: &Data, label: usize, part: &dyn Fn(u32) -> Part, mu: &[f32], sd: &[f32]) -> Outcome {
    let labelled = |want: &dyn Fn(Part) -> bool| -> Vec<u32> {
        (0..data.rows() as u32)
            .filter(|&i| data.labels[i as usize][label] != UNKNOWN && want(part(data.prompt[i as usize])))
            .collect()
    };
    let train = labelled(&|p| p != Part::HeldOut);
    let test = labelled(&|p| p == Part::HeldOut);
    if train.len() < MIN_ROWS || test.len() < MIN_ROWS || !both_classes(data, &train, label) || !both_classes(data, &test, label) {
        return Outcome::Skipped(format!(
            "too few labelled rows of both classes ({} to train on, {} held out)",
            train.len(),
            test.len()
        ));
    }
    // the weight decay: the best of three on the validation prompts, then all training prompts
    let inner = labelled(&|p| p == Part::Train);
    let check = labelled(&|p| p == Part::Validate);
    let mut decay = DECAYS[0];
    if check.len() >= MIN_ROWS && both_classes(data, &check, label) && both_classes(data, &inner, label) {
        let y = targets(data, &inner, label);
        let mut best = -1.0;
        for d in DECAYS {
            let (w, b) = fit(data, &inner, &y, mu, sd, d);
            let scaled: Vec<f32> = w.iter().zip(sd).map(|(w, s)| w / s).collect();
            let shift: f32 = mu.iter().zip(&scaled).map(|(m, s)| m * s).sum();
            let right = check
                .iter()
                .filter(|&&i| (dot(data.row(i as usize), &scaled) - shift + b > 0.0) == (data.labels[i as usize][label] == YES))
                .count();
            let accuracy = right as f64 / check.len() as f64;
            if accuracy > best {
                (best, decay) = (accuracy, d);
            }
        }
    }
    let (ws, bs) = fit(data, &train, &targets(data, &train, label), mu, sd, decay);
    // back to the card's inputs: w . (x - mu) / sd + b
    let w: Vec<f64> = ws.iter().zip(sd).map(|(&w, &s)| f64::from(w) / f64::from(s)).collect();
    let bias = f64::from(bs) - w.iter().zip(mu).map(|(w, &m)| w * f64::from(m)).sum::<f64>();
    let top = w.iter().fold(0f64, |a, &v| a.max(v.abs()));
    let scale = if top > 0.0 { 127.0 / top } else { 1.0 };
    let weights: Vec<i8> = w.iter().map(|&v| (v * scale).round().clamp(-127.0, 127.0) as i8).collect();
    let unit = 1.0 / scale;
    if !(unit.is_finite() && unit > 0.0 && bias.is_finite()) {
        return Outcome::Skipped("the fit did not converge to finite weights".into());
    }
    let Some(held_out) = score(data, &test, label, &weights, unit, bias) else {
        return Outcome::Skipped("a held-out product leaves the core's 32 bits".into());
    };
    let kept = held_out.accuracy > held_out.baseline + 0.005 && held_out.auc > 0.6;
    let trained = Trained { weights, unit, bias, decay, train_rows: train.len(), held_out };
    if kept {
        Outcome::Kept(trained)
    } else {
        Outcome::Dropped(trained)
    }
}

/// Which part of the calibration a prompt's rows are in. The split is by prompt, never by
/// token: every row of a prompt is on one side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Train,
    /// Training prompts the weight decay is chosen on.
    Validate,
    HeldOut,
}

/// Trains every probe of [`NAMES`] on `data`, one thread per probe.
pub fn train(data: &Data, part: &(dyn Fn(u32) -> Part + Sync)) -> Vec<Outcome> {
    let d = data.hidden;
    // standardised with the training prompts' statistics
    let train: Vec<usize> = (0..data.rows()).filter(|&i| part(data.prompt[i]) != Part::HeldOut).collect();
    let n = train.len().max(1) as f64;
    let mut mean = vec![0f64; d];
    let mut square = vec![0f64; d];
    for &i in &train {
        for (k, &v) in data.row(i).iter().enumerate() {
            mean[k] += f64::from(v);
            square[k] += f64::from(v) * f64::from(v);
        }
    }
    let mu: Vec<f32> = mean.iter().map(|&s| (s / n) as f32).collect();
    let sd: Vec<f32> = (0..d)
        .map(|k| {
            let m = mean[k] / n;
            ((square[k] / n - m * m).max(0.0).sqrt() + 1.0) as f32
        })
        .collect();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..NAMES.len())
            .map(|label| {
                let (mu, sd) = (&mu, &sd);
                scope.spawn(move || train_one(data, label, part, mu, sd))
            })
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap_or_else(|_| Outcome::Skipped("the fit failed".into())))
            .collect()
    })
}

/// The probe set of the kept probes (`None`: none was kept).
pub fn probe_set(model: &str, layer: u64, hidden: u64, x_base: i32, outcomes: &[Outcome]) -> Option<ProbeSet> {
    let probes: Vec<Probe> = outcomes
        .iter()
        .zip(NAMES)
        .filter_map(|(o, name)| match o {
            Outcome::Kept(t) => {
                let (title, applies, what) = title(name);
                Some(Probe {
                    name: name.to_string(),
                    title: title.to_string(),
                    applies_to: applies.to_string(),
                    what,
                    unit: t.unit,
                    bias: t.bias,
                    weights: t.weights.clone(),
                    held_out: HeldOut {
                        rows: t.held_out.rows as u64,
                        accuracy: t.held_out.accuracy,
                        baseline: t.held_out.baseline,
                        auc: t.held_out.auc,
                    },
                })
            }
            _ => None,
        })
        .collect();
    (!probes.is_empty()).then(|| ProbeSet { model: model.to_string(), layer, hidden, x_base, fingerprint: None, probes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(parts: &[&str]) -> Vec<Vec<u8>> {
        parts.iter().map(|p| p.as_bytes().to_vec()).collect()
    }

    fn reply<'a>(pieces: &'a [Vec<u8>], logprobs: &'a [Option<f64>], starts: bool, asked: Option<&'static str>) -> Reply<'a> {
        Reply { pieces, logprobs, starts_reasoning: starts, lead: b"", think_open: b"<think>", think_close: b"</think>", asked }
    }

    #[test]
    fn a_mark_begun_by_the_prompt_and_finished_by_the_reply_opens_the_reasoning() {
        let pieces: Vec<Vec<u8>> = [" to=self", "<|message|>", "plan", " it", "<|end|>", "<|start|>assistant", "<|message|>", "done"]
            .iter()
            .map(|p| p.as_bytes().to_vec())
            .collect();
        let lps = vec![None; pieces.len()];
        let open = b"<|start|>assistant to=self<|message|>";
        let mut r = Reply { pieces: &pieces, logprobs: &lps, starts_reasoning: false, lead: b"<|end|><|start|>assistant", think_open: open, think_close: b"<|end|>", asked: None };
        let thinking: Vec<i8> = label_reply(&r).iter().map(|l| l[2]).collect();
        // the tokens of a mark carry no label; the rows between the marks are the reasoning
        assert_eq!(thinking, [UNKNOWN, UNKNOWN, YES, YES, UNKNOWN, NO, NO, NO]);
        // without the prompt's end the mark is not seen
        r.lead = b"";
        assert!(label_reply(&r).iter().all(|l| l[2] != YES));
    }

    #[test]
    fn function_words_name_a_language_or_nothing() {
        assert_eq!(language_of("The tide is the rise and fall of the sea, and it is driven by the moon."), Some("en"));
        assert_eq!(language_of("Die Gezeiten sind das Steigen und Fallen des Meeres, und der Mond ist die Ursache."), Some("de"));
        assert_eq!(language_of("Les marées sont le mouvement de la mer, et la lune est la cause pour les côtes."), Some("fr"));
        assert_eq!(language_of("Las mareas son el movimiento del mar, y la luna es la causa para los puertos."), Some("es"));
        assert_eq!(language_of("潮汐是海水周期性的涨落，主要由月球的引力引起。"), Some("zh"));
        assert_eq!(language_of("fn main() { let x = 1; }"), None);
        assert_eq!(language_of("ok"), None);
    }

    #[test]
    fn a_reply_labels_its_code_reasoning_and_language() {
        let p = pieces(&["<think>", " The", " user", " wants", " the", " code", " and", " it", " is", " for", " this", "</think>", "Hier", " ist", " es", ":\n", "```", "python", "\n", "x", "```", " Fertig"]);
        let lp: Vec<Option<f64>> = (0..p.len()).map(|i| Some(if i == 2 { (0.5f64).ln() } else { (0.99f64).ln() })).collect();
        let labels = label_reply(&reply(&p, &lp, false, Some("de")));
        // a mark has no code or reasoning label, and switches the state for what follows
        assert_eq!((labels[0][1], labels[0][2]), (UNKNOWN, UNKNOWN));
        assert_eq!((labels[1][1], labels[1][2]), (NO, YES));
        assert_eq!((labels[12][1], labels[12][2]), (NO, NO));
        assert_eq!((labels[17][1], labels[19][1]), (YES, YES));
        assert_eq!(labels[16][1], UNKNOWN);
        assert_eq!(labels[21][1], NO);
        // the reasoning's language is read from its words, the answer's is the one asked for
        assert_eq!((labels[3][3], labels[3][4]), (YES, NO));
        assert_eq!((labels[12][3], labels[12][4]), (NO, YES));
        // code is no language
        assert_eq!(&labels[19][3..], &[NO; 5]);
        // row g is unsure when token g + 1 was
        assert_eq!((labels[1][0], labels[2][0]), (YES, NO));
        assert_eq!(labels[21][0], UNKNOWN);
    }

    #[test]
    fn a_reply_can_begin_inside_the_reasoning_and_split_a_mark() {
        let p = pieces(&[" thinking", " more", "</", "think", ">", " answer"]);
        let labels = label_reply(&reply(&p, &[], true, None));
        assert_eq!((labels[0][2], labels[1][2]), (YES, YES));
        assert_eq!([labels[2][2], labels[3][2], labels[4][2]], [UNKNOWN; 3]);
        assert_eq!(labels[5][2], NO);
        assert_eq!(labels[0][0], UNKNOWN);
    }

    #[test]
    fn the_area_under_the_curve_counts_ties_as_half() {
        assert_eq!(auc(&[0.1, 0.2, 0.8, 0.9], &[NO, NO, YES, YES]), Some(1.0));
        assert_eq!(auc(&[0.9, 0.8, 0.2, 0.1], &[NO, NO, YES, YES]), Some(0.0));
        assert_eq!(auc(&[0.5, 0.5, 0.5, 0.5], &[NO, YES, NO, YES]), Some(0.5));
        assert_eq!(auc(&[0.1, 0.2], &[YES, YES]), None);
    }

    fn bf16(v: f32) -> [u8; 2] {
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    }

    /// Rows whose first value says the class, with noise in the others.
    fn separable(rows: usize, hidden: usize, flip: usize) -> Data {
        let mut data = Data::new(hidden);
        let mut rng = Rng(7);
        for i in 0..rows {
            let yes = i % 2 == 0;
            let mut row = Vec::with_capacity(2 * hidden);
            for k in 0..hidden {
                let noise = (rng.next() % 2000) as f32 / 1000.0 - 1.0;
                let v = if k == 0 { if yes { 3.0 } else { -3.0 } } else { noise };
                row.extend_from_slice(&bf16(v));
            }
            let mut labels = [UNKNOWN; NAMES.len()];
            // probe 1 follows the first value; probe 2 is noise; the others have no labels
            labels[1] = i8::from(yes != (flip != 0 && i % flip == 0));
            labels[2] = i8::from(rng.next() % 2 == 0);
            data.push(&row, 128, (i / 8) as u32, labels).unwrap();
        }
        data
    }

    fn parts(prompt: u32) -> Part {
        match prompt % 5 {
            4 => Part::HeldOut,
            2 => Part::Validate,
            _ => Part::Train,
        }
    }

    #[test]
    fn a_separable_label_is_learnt_and_noise_is_dropped() {
        let data = separable(1600, 24, 0);
        assert_eq!((data.rows(), data.saturated), (1600, 0));
        let out = train(&data, &parts);
        let Outcome::Kept(code) = &out[1] else { panic!("{:?}", out[1]) };
        assert!(code.held_out.accuracy > 0.99 && code.held_out.auc > 0.99, "{:?}", code.held_out);
        assert_eq!((code.held_out.rows, code.train_rows), (320, 1280));
        assert!(code.weights[0] == 127 && code.weights[1..].iter().all(|w| w.abs() < 40), "{:?}", code.weights);
        assert!(matches!(out[2], Outcome::Dropped(_)), "{:?}", out[2]);
        assert!(matches!(&out[0], Outcome::Skipped(why) if why.contains("too few")));
        // the file holds the kept probe only, with the numbers measured after rounding
        let set = probe_set("m", 3, 24, 128, &out).unwrap();
        assert_eq!(set.probes.len(), 1);
        assert_eq!((set.probes[0].name.as_str(), set.probes[0].applies_to.as_str()), ("code", "token"));
        assert_eq!(set.probes[0].held_out.rows, 320);
        // the same rows scored again give the same numbers
        let test: Vec<u32> = (0..1600u32).filter(|&i| parts(data.prompt[i as usize]) == Part::HeldOut).collect();
        assert_eq!(score(&data, &test, 1, &code.weights, code.unit, code.bias).as_ref(), Some(&code.held_out));
    }

    #[test]
    fn training_is_deterministic() {
        let data = separable(800, 16, 7);
        assert_eq!(train(&data, &parts), train(&data, &parts));
    }

    #[test]
    fn a_product_past_32_bits_is_not_scored() {
        let mut data = Data::new(4);
        data.x = vec![2047; 4];
        data.prompt = vec![0];
        data.labels = vec![[YES; NAMES.len()]];
        assert!(score(&data, &[0], 1, &[127; 4], 1.0, 0.0).is_none()); // one class only
        data.hidden = 1 << 15;
        data.x = vec![2047; 1 << 15];
        assert!(score(&data, &[0], 1, &vec![127; 1 << 15], 1.0, 0.0).is_none());
    }
}

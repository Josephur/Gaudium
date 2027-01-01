//! Reads what a run printed: its tokens, its identity report and close calls.

use std::collections::BTreeMap;

use crate::decisions::{vs_fork_outcome, VsIdentity};

use super::manifest::Expect;

// ============================================================================
// What a child printed
// ============================================================================

/// A run's identity report against its K=0 reference.
#[derive(Debug, Clone, PartialEq)]
pub enum IdentityLine {
    Identical,
    LengthDiffers,
    /// First divergence at a generated index. A greedy run's margin trace replays the run's
    /// whole stream on the K=0 loop: `traces` = every position where K=0 would have chosen
    /// otherwise, `(index, K=0 token's logit, the run's token's logit)`; `replayed` = the replay
    /// reached the end of the stream.
    Diverged {
        index: usize,
        traces: Vec<(usize, f64, f64)>,
        replayed: bool,
    },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunReport {
    pub tokens: Option<Vec<i32>>,
    pub identity: Option<IdentityLine>,
    pub tokens_per_launch: Option<f64>,
    /// `(accepted, drafted)` drafts.
    pub drafts: Option<(u64, u64)>,
}

/// The runs of one child keyed by `(request, sampler setting)`, and its after-request tokens in
/// setting order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChildReport {
    pub runs: BTreeMap<(usize, usize), RunReport>,
    pub after: Vec<Vec<i32>>,
}

fn parse_token_list(s: &str) -> Option<Vec<i32>> {
    let inner = s.trim().strip_prefix('[')?.strip_suffix(']')?;
    inner
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i32>().ok())
        .collect()
}

/// The number after `key` in `line` (up to the next space, `|`, `)`, `;`, `,` or `:`).
fn number_after(line: &str, key: &str) -> Option<f64> {
    let rest = &line[line.find(key)? + key.len()..];
    let end = rest
        .find(|c: char| matches!(c, ' ' | '|' | ')' | ';' | ',' | ':'))
        .unwrap_or(rest.len());
    rest[..end].trim().parse().ok()
}

/// Parses the stderr of a `gaudium --generate --compare-k0 --dump-tokens` child: a run starts
/// at its `[gaudium] request <i>:` line (the n-th line of request i is its sampler setting n).
pub fn parse_child_stderr(text: &str) -> ChildReport {
    let mut rep = ChildReport::default();
    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cur: Option<(usize, usize)> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("[gaudium] request ") {
            let idx = rest
                .split(':')
                .next()
                .and_then(|n| n.trim().parse::<usize>().ok());
            if let Some(i) = idx {
                let n = seen.entry(i).or_insert(0);
                cur = Some((i, *n));
                *n += 1;
                rep.runs.entry((i, *n - 1)).or_default();
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("AFTER TOKENS: ") {
            if let Some(t) = parse_token_list(rest) {
                rep.after.push(t);
            }
            continue;
        }
        let Some(run) = cur.and_then(|k| rep.runs.get_mut(&k)) else {
            continue;
        };
        if let Some(rest) = line.strip_prefix("TOKENS: ") {
            run.tokens = parse_token_list(rest);
        } else if line.starts_with("[gaudium] IDENTITY vs K=0") {
            run.identity = if line.contains("): identical,") {
                Some(IdentityLine::Identical)
            } else if line.contains("LENGTH DIFFERS") {
                Some(IdentityLine::LengthDiffers)
            } else {
                number_after(line, "FIRST DIVERGENCE at generated index ").map(|i| {
                    IdentityLine::Diverged {
                        index: i as usize,
                        traces: Vec::new(),
                        replayed: false,
                    }
                })
            };
        } else if line.starts_with("[gaudium] FORK TRACE done:") {
            if let Some(IdentityLine::Diverged { replayed, .. }) = run.identity.as_mut() {
                *replayed = true;
            }
        } else if line.starts_with("[gaudium] FORK TRACE at generated index ") {
            let at = number_after(line, "FORK TRACE at generated index ").map(|i| i as usize);
            let k0 = number_after(line, " logit ");
            let ours = line
                .find(" vs the run's token ")
                .and_then(|p| number_after(&line[p..], " logit "));
            if let (Some(IdentityLine::Diverged { traces, .. }), Some(a), Some(b), Some(at)) =
                (run.identity.as_mut(), k0, ours, at)
            {
                traces.push((at, a, b));
            }
        } else if line.starts_with("[gaudium] method: ") {
            run.tokens_per_launch = number_after(line, "tokens/launch: ");
            if let Some(p) = line.find("drafts accepted: ") {
                let rest = &line[p + "drafts accepted: ".len()..];
                let frac = rest.split_whitespace().next().unwrap_or("");
                if let Some((a, d)) = frac.split_once('/') {
                    if let (Ok(a), Ok(d)) = (a.parse(), d.parse()) {
                        run.drafts = Some((a, d));
                    }
                }
            }
        }
    }
    rep
}

/// One unit in the last place of a BF16 value of magnitude `x` (8 significant bits).
pub fn bf16_ulp(x: f64) -> f64 {
    let a = x.abs();
    if !a.is_finite() || a < f64::from(f32::MIN_POSITIVE) {
        return f64::from(f32::MIN_POSITIVE);
    }
    (2.0f64).powi(a.log2().floor() as i32 - 7)
}

/// Two logits a margin trace printed are a tie: at most one BF16 unit in the last place apart
/// (both printed rounded to 4 decimals, hence the tolerance of that rounding).
pub fn near_tie(k0: f64, ours: f64) -> bool {
    (k0 - ours).abs() <= bf16_ulp(k0.abs().max(ours.abs())) + 1e-4
}

/// The outcome of one run. A diverged run's outcome is the verified `vs_fork_outcome`
/// (`gaudium/decisions/src/vision_suite.rs`) of three facts read off its margin trace: the replay of the
/// run's whole stream completed, the first divergence is among the traced positions, and every
/// traced position where K=0 would have chosen otherwise (the first fork and every later one)
/// is a tie.
pub fn classify(identity: Option<&IdentityLine>) -> VsIdentity {
    match identity {
        None => VsIdentity::VsMissing,
        Some(IdentityLine::Identical) => VsIdentity::VsSame,
        Some(IdentityLine::LengthDiffers) => VsIdentity::VsFork,
        Some(IdentityLine::Diverged {
            index,
            traces,
            replayed,
        }) => vs_fork_outcome(
            *replayed,
            traces.iter().any(|t| t.0 == *index),
            traces.iter().all(|t| near_tie(t.1, t.2)),
        ),
    }
}

/// The answer holds one accepted word of every group (case-insensitive substring).
pub fn answer_ok(answer: &str, expect: &Expect) -> bool {
    let a = answer.to_lowercase();
    expect
        .iter()
        .all(|g| g.iter().any(|w| a.contains(&w.to_lowercase())))
}

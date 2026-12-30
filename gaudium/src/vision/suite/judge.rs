//! Judges the report of one run of the vision suite.

use crate::decisions::{vs_identity_ok, vs_row_ok, VsIdentity};

use super::manifest::{Method, Suite};
use super::parse::{answer_ok, classify, ChildReport, IdentityLine};

// ============================================================================
// Verdict of one row
// ============================================================================

/// Backend-specific command shape and judging rules for one vision-suite row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowPlan {
    /// Whether the child command includes `--compare-k0` (false on Qwen4 Direct K=0,
    /// whose CLI admits `--compare-k0` only alongside drafting or DFusion).
    pub compare_k0: bool,
    /// When `Some(idx)`, the trailing text-after-images check is emitted as an extra
    /// `--also-prompt-file` at request index `idx` instead of `--after-prompt-file`
    /// (used for Qwen4 Direct, whose CLI rejects `--after-prompt-file`).
    pub after_request_index: Option<usize>,
    /// Whether the child backend accepts `--cache-dir`.
    pub supports_cache_dir: bool,
    /// Parser-verified opt-in fork status for the row's method (computed from real `--generate`
    /// option flags when available so flag-shaped values like `--system --tree` cannot relax
    /// exact identity judging). `None` falls back to [`Method::opt_in`].
    pub opt_in_forks: Option<bool>,
}

impl Default for RowPlan {
    fn default() -> Self {
        Self {
            compare_k0: true,
            after_request_index: None,
            supports_cache_dir: true,
            opt_in_forks: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RowResult {
    pub model: String,
    pub method: String,
    /// Child process exit status (`None`: it was not started or did not exit normally).
    pub exit: Option<i32>,
    pub identity_ok: bool,
    /// Runs and how many passed identity, with a note per failure.
    pub identity: (usize, usize),
    pub forks: Vec<String>,
    pub semantic: (usize, usize),
    pub wrong_answers: Vec<String>,
    pub after_ok: bool,
    pub drafts: (u64, u64),
    pub tokens_per_launch: Vec<f64>,
    pub pass: bool,
    pub seconds: f64,
}

/// Judges one child's report under the default row plan (`--compare-k0` and `--after-prompt-file`).
/// `decode` turns token ids into text (the model's tokenizer).
pub fn judge(
    suite: &Suite,
    method: &Method,
    rep: &ChildReport,
    decode: &dyn Fn(&[i32]) -> String,
) -> RowResult {
    judge_with_plan(suite, method, rep, RowPlan::default(), decode)
}

/// Judges one child's report under a backend-specific [`RowPlan`].
pub fn judge_with_plan(
    suite: &Suite,
    method: &Method,
    rep: &ChildReport,
    plan: RowPlan,
    decode: &dyn Fn(&[i32]) -> String,
) -> RowResult {
    let ns = suite.samplings.len();
    let mut ident = (0usize, 0usize);
    let mut identity_ok = true;
    let mut forks = Vec::new();
    let mut sem = (0usize, 0usize);
    let mut wrong = Vec::new();
    let mut drafts = (0u64, 0u64);
    let mut tpl = Vec::new();
    let opt_in = plan.opt_in_forks.unwrap_or_else(|| method.opt_in());
    let mut check_identity = |label: &str, r: usize, s: usize| {
        let run = rep.runs.get(&(r, s));
        let outcome = classify(run.and_then(|x| x.identity.as_ref()));
        let ok = vs_identity_ok(outcome, opt_in);
        ident.1 += 1;
        if ok {
            ident.0 += 1;
        }
        identity_ok &= ok;
        match (outcome, run.and_then(|x| x.identity.as_ref())) {
            (VsIdentity::VsSame, _) => {}
            (o, Some(IdentityLine::Diverged { index, traces, replayed })) => {
                forks.push(format!(
                    "{label} / sampling {s}: fork at token {index}; {} traced position(s){}{} ({})",
                    traces.len(),
                    traces
                        .iter()
                        .map(|(p, a, b)| format!(", token {p}: K=0 logit {a:.4} vs {b:.4}"))
                        .collect::<String>(),
                    if *replayed { "" } else { "; the replay did not complete" },
                    match o {
                        VsIdentity::VsTracedTie => "traced tie",
                        _ => "not a traced tie",
                    }
                ))
            }
            (_, Some(IdentityLine::LengthDiffers)) => {
                forks.push(format!("{label} / sampling {s}: length differs from K=0"))
            }
            _ => forks.push(format!("{label} / sampling {s}: no identity report")),
        }
    };
    for r in 0..suite.n_requests() {
        let (label, exp) = match r {
            0 => ("text".to_string(), &suite.text_expect),
            _ => (suite.cases[r - 1].name.clone(), &suite.cases[r - 1].expect),
        };
        for s in 0..ns {
            let run = rep.runs.get(&(r, s));
            if plan.compare_k0 {
                check_identity(&label, r, s);
            }
            sem.1 += 1;
            match run.and_then(|x| x.tokens.as_deref()) {
                Some(t) => {
                    let answer = decode(t);
                    if answer_ok(&answer, exp) {
                        sem.0 += 1;
                    } else {
                        wrong.push(format!(
                            "{label} / sampling {s}: {}",
                            answer.trim().replace('\n', " ")
                        ));
                    }
                }
                None => wrong.push(format!("{label} / sampling {s}: no tokens")),
            }
            if let Some(x) = run {
                if let Some((a, d)) = x.drafts {
                    drafts.0 += a;
                    drafts.1 += d;
                }
                if let Some(t) = x.tokens_per_launch {
                    tpl.push(t);
                }
            }
        }
    }
    // the text request after the images: under every setting, the fresh engine's tokens
    let after_ok = match plan.after_request_index {
        Some(after_idx) => {
            if plan.compare_k0 {
                for s in 0..ns {
                    check_identity("text after image", after_idx, s);
                }
            }
            (0..ns).all(|s| {
                match (
                    rep.runs.get(&(0, s)).and_then(|x| x.tokens.as_ref()),
                    rep.runs.get(&(after_idx, s)).and_then(|x| x.tokens.as_ref()),
                ) {
                    (Some(before), Some(after)) => before == after,
                    _ => false,
                }
            })
        }
        None => {
            rep.after.len() == ns
                && (0..ns).all(|s| {
                    rep.runs
                        .get(&(0, s))
                        .and_then(|x| x.tokens.as_ref())
                        .is_some_and(|t| *t == rep.after[s])
                })
        }
    };
    let semantic_ok = sem.0 == sem.1;
    RowResult {
        model: String::new(),
        method: method.name.clone(),
        exit: None,
        identity_ok,
        identity: ident,
        forks,
        semantic: sem,
        wrong_answers: wrong,
        after_ok,
        drafts,
        tokens_per_launch: tpl,
        pass: vs_row_ok(identity_ok, semantic_ok, after_ok),
        seconds: 0.0,
    }
}

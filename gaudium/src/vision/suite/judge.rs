use crate::verified::{vs_identity_ok, vs_row_ok, VsIdentity};

use super::manifest::{Method, Suite};
use super::parse::{answer_ok, classify, ChildReport, IdentityLine};

// ============================================================================
// Verdict of one row
// ============================================================================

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

/// Judges one child's report. `decode` turns token ids into text (the model's tokenizer).
pub fn judge(
    suite: &Suite,
    method: &Method,
    rep: &ChildReport,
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
    for r in 0..suite.n_requests() {
        let (label, exp) = match r {
            0 => ("text".to_string(), &suite.text_expect),
            _ => (suite.cases[r - 1].name.clone(), &suite.cases[r - 1].expect),
        };
        for s in 0..ns {
            let run = rep.runs.get(&(r, s));
            let outcome = classify(run.and_then(|x| x.identity.as_ref()));
            let ok = vs_identity_ok(outcome, method.opt_in());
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
    let after_ok = rep.after.len() == ns
        && (0..ns).all(|s| {
            rep.runs
                .get(&(0, s))
                .and_then(|x| x.tokens.as_ref())
                .is_some_and(|t| *t == rep.after[s])
        });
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

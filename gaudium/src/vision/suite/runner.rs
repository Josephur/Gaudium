use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::engine::direct_target::{DirectTarget, FAMILIES};
use crate::engine::option_support::DirectEngine;
use crate::json::quote_json;
use crate::verified::{vs_row_verdict, vs_suite_ok};

use super::judge::{judge_with_plan, RowPlan, RowResult};
use super::manifest::{Method, ModelRow, Suite};
use super::parse::parse_child_stderr;
use super::SETTLE;

// ============================================================================
// Running the rows
// ============================================================================

/// Options of `gaudium --vision-suite`.
#[derive(Debug, Clone, Default)]
pub struct SuiteOptions {
    pub suite: PathBuf,
    /// Directory relative model paths and `{models}` are resolved in.
    pub models_dir: Option<PathBuf>,
    pub kernels: Option<PathBuf>,
    /// Optional Direct H6 coefficient file forwarded to each child (`GAUDIUM_H6` is also inherited).
    pub h6: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    /// Where prompts, child logs and `report.json` go.
    pub out_dir: PathBuf,
    /// Rows to run: `<model>` or `<model>/<method>` (empty: all).
    pub only: Vec<String>,
    /// Options added to every child (after the suite's own).
    pub extra: Vec<String>,
    /// Shared CLI `--generate` option parser used to inspect row options without duplicating
    /// flag/value arity rules (populated by the binary CLI).
    pub parse_generate_flags: Option<fn(&[String]) -> Result<Vec<String>, String>>,
    /// Shared CLI complete-command validator run on every assembled `--generate ...` child
    /// command line before creating `--out` or spawning children (populated by the binary CLI).
    pub validate_child_command: Option<fn(&[String]) -> Result<Vec<String>, String>>,
}

pub(super) fn selected(only: &[String], model: &str, method: &str) -> bool {
    only.is_empty()
        || only
            .iter()
            .any(|o| o == model || *o == format!("{model}/{method}"))
}

/// Resolved child command and backend plan for one runnable vision-suite row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildCommand {
    pub model_path: PathBuf,
    pub engine: Option<DirectEngine>,
    pub plan: RowPlan,
    pub args: Vec<String>,
}

fn detect_row_engine(
    model_path: &Path,
    row: &ModelRow,
    parsed_flags: &[String],
) -> Result<Option<DirectEngine>, String> {
    if model_path.exists() {
        let text = crate::model_text::ModelText::open(model_path)?;
        let target = DirectTarget::checkpoint(&text)?;
        return Ok(Some(target.engine));
    }
    for target in FAMILIES {
        if parsed_flags.iter().any(|a| a == target.flag) {
            return Ok(Some(target.engine));
        }
    }
    if row.model.to_ascii_lowercase().starts_with("qwen4") {
        return Ok(Some(DirectEngine::Qwen4));
    }
    Ok(None)
}

fn plan_for_engine(
    engine: Option<DirectEngine>,
    suite: &Suite,
    parsed_flags: &[String],
) -> Result<RowPlan, String> {
    if engine == Some(DirectEngine::Qwen4) {
        if parsed_flags.iter().any(|a| a == "--q4-direct-nic") {
            return Err(
                "Direct Qwen4 vision rows do not accept --q4-direct-nic (diagnostic NIC profile is BF16 text-only at 4096 context and unsupported with images or standalone DFlash2 verification)".into(),
            );
        }
        let verify = parsed_flags
            .iter()
            .any(|a| a == "--spec" || a == "--dfusion-file");
        return Ok(RowPlan {
            compare_k0: verify,
            after_request_index: Some(suite.n_requests()),
            supports_cache_dir: false,
            opt_in_forks: None,
        });
    }
    Ok(RowPlan::default())
}

/// Builds the backend-aware child command and judging plan for one runnable row.
pub fn child_command(
    suite: &Suite,
    opts: &SuiteOptions,
    row: &ModelRow,
    method: &Method,
    row_dir: &Path,
) -> Result<ChildCommand, String> {
    let models = opts.models_dir.as_ref().map(|p| p.display().to_string());
    let subst = |a: &String| -> Result<String, String> {
        match (&models, a.contains("{models}")) {
            (_, false) => Ok(a.clone()),
            (Some(m), true) => Ok(a.replace("{models}", m)),
            (None, true) => Err(format!("'{a}' needs --models <dir>")),
        }
    };
    let model = if Path::new(&row.model).is_absolute() {
        row.model.clone()
    } else {
        match &models {
            Some(m) => Path::new(m).join(&row.model).display().to_string(),
            None => return Err(format!("model '{}' is relative: give --models <dir>", row.model)),
        }
    };
    let mut row_extra = Vec::new();
    for x in suite.args.iter().chain(&row.args).chain(&method.args) {
        row_extra.push(subst(x)?);
    }
    row_extra.extend(opts.extra.iter().cloned());
    let parsed_flags = match opts.parse_generate_flags {
        Some(parse) => parse(&row_extra)?,
        None => method.args.clone(),
    };
    let model_path = PathBuf::from(&model);
    let engine = detect_row_engine(&model_path, row, &parsed_flags)?;
    let mut plan = plan_for_engine(engine, suite, &parsed_flags)?;
    if let Some(parse) = opts.parse_generate_flags {
        let method_args: Vec<String> = method
            .args
            .iter()
            .map(&subst)
            .collect::<Result<_, _>>()?;
        let method_flags = parse(&method_args)?;
        plan.opt_in_forks = Some(method.opt_in_with_flags(&method_flags));
    }

    if let Some(parse) = opts.parse_generate_flags {
        let family_count = FAMILIES
            .iter()
            .filter(|t| parsed_flags.iter().any(|f| f == t.flag))
            .count();
        if family_count > 1 || (opts.h6.is_some() && family_count > 0) {
            return Err("select only one Direct backend and H6 file for this checkpoint".into());
        }
        if family_count > 0 {
            let mut probe = row_extra.clone();
            probe.extend(["--h6".into(), "probe".into()]);
            if parse(&probe).is_err_and(|e| e.contains("duplicate --h6")) {
                return Err("select only one Direct backend and H6 file for this checkpoint".into());
            }
        }
        if parsed_flags.iter().any(|f| f == "--model") {
            return Err("duplicate --model: vision-suite sets --model per row".into());
        }
        if opts.kernels.is_some() && parsed_flags.iter().any(|f| f == "--kernels") {
            return Err("duplicate --kernels: given both to --vision-suite and in row/forwarded options".into());
        }
        if plan.supports_cache_dir
            && opts.cache_dir.is_some()
            && parsed_flags.iter().any(|f| f == "--cache-dir")
        {
            return Err("duplicate --cache-dir: given both to --vision-suite and in row/forwarded options".into());
        }
        if plan.after_request_index.is_none()
            && parsed_flags.iter().any(|f| f == "--after-ids-file")
        {
            return Err("give --after-ids-file or --after-prompt-file, not both".into());
        }
    }

    let mut a = vec!["--generate".to_string(), "--model".into(), model];
    if let Some(k) = &opts.kernels {
        a.extend(["--kernels".into(), k.display().to_string()]);
    }
    if let Some(h6) = &opts.h6 {
        a.extend(["--h6".into(), h6.display().to_string()]);
    }
    if plan.supports_cache_dir {
        if let Some(c) = &opts.cache_dir {
            a.extend(["--cache-dir".into(), c.display().to_string()]);
        }
    }
    a.extend(row_extra);
    let text = row_dir.join("text.txt");
    a.extend(["--prompt-file".into(), text.display().to_string()]);
    for (i, c) in suite.cases.iter().enumerate() {
        let p = row_dir.join(format!("case{i}-{}.txt", c.name));
        a.extend(["--also-prompt-file".into(), p.display().to_string()]);
        for img in &c.images {
            let img = row.image(img);
            a.extend(["--image".into(), suite.image_path(img).display().to_string()]);
        }
    }
    if plan.after_request_index.is_some() {
        a.extend(["--also-prompt-file".into(), text.display().to_string()]);
    } else {
        a.extend(["--after-prompt-file".into(), text.display().to_string()]);
    }
    if plan.compare_k0 {
        a.push("--compare-k0".into());
    }
    a.push("--dump-tokens".into());
    for s in &suite.samplings {
        a.extend(["--sampling".into(), s.clone()]);
    }
    // Validate the full assembled child command line (suite flags, manifest args,
    // forwarded args, and manifest samplings together, including whole-line requirements
    // like `--dfusion-file`, `--force-tokens-file` for `--score-rows`, and `--spec`)
    // before creating `--out` or spawning any child.
    if let Some(validate) = opts.validate_child_command {
        validate(&a)?;
    } else if let Some(parse) = opts.parse_generate_flags {
        parse(&a[1..])?;
    }
    Ok(ChildCommand {
        model_path,
        engine,
        plan,
        args: a,
    })
}

/// The child's command line for one row (prompt files already written to `row_dir`).
pub fn child_args(
    suite: &Suite,
    opts: &SuiteOptions,
    row: &ModelRow,
    method: &Method,
    row_dir: &Path,
) -> Result<Vec<String>, String> {
    child_command(suite, opts, row, method, row_dir).map(|cmd| cmd.args)
}

/// Forward supported Direct front options (NIC taps and steering) to each child row.
pub(super) fn row_runtime(
    taps: &crate::nic::options::Options,
    model: &str,
    engine: Option<DirectEngine>,
) -> Result<Vec<String>, String> {
    use crate::nic;
    let probes = taps.probes_for(Some(model));
    let steer = taps.steer_for(Some(model)).map(|s| s.path);
    if engine == Some(DirectEngine::Qwen4)
        && (taps.radar || taps.observatory || probes.is_some() || steer.is_some())
    {
        return Err(
            "Direct Qwen4 vision rows do not support NIC taps or steering (--q4-direct-nic is BF16 text-only at 4096 context and unsupported with images or standalone DFlash2 verification)".into(),
        );
    }
    let mut args = Vec::new();
    if taps.radar {
        args.push(nic::options::RADAR_FLAG.into());
        if let Some(layer) = taps.radar_layer {
            args.extend([nic::options::RADAR_LAYER_FLAG.into(), layer.to_string()]);
        }
    }
    for (flag, path) in [
        (nic::options::PROBES_FLAG, probes),
        (nic::options::STEER_FLAG, steer),
    ] {
        if let Some(path) = path {
            args.extend([flag.into(), path.display().to_string()]);
        }
    }
    Ok(args)
}

/// Sends SIGTERM (a stop between synced launches; never SIGKILL, which could leave launches
/// queued on the card).
#[allow(unsafe_code)]
fn term_child(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;
    // SAFETY: plain syscall on our own child's pid.
    unsafe {
        kill(pid as i32, SIGTERM);
    }
}

/// Runs one child to its exit; returns its exit code (`None` when it ended by a signal).
fn run_child(exe: &Path, args: &[String], row_dir: &Path) -> Result<Option<i32>, String> {
    let out = std::fs::File::create(row_dir.join("stdout.txt"))
        .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
    let err = std::fs::File::create(row_dir.join("stderr.txt"))
        .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
    std::fs::write(row_dir.join("command.txt"), args.join("\n") + "\n")
        .map_err(|e| format!("write command: {e}"))?;
    let mut cmd = Command::new(exe);
    // Undo the parent's patches in reverse order. Each child validates
    // its own images and composes each requested override exactly once.
    crate::mme::start::restore_for_child(&mut cmd);
    crate::nic::start::restore_for_child(&mut cmd);
    let mut child = cmd
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .map_err(|e| format!("start {}: {e}", exe.display()))?;
    let mut forwarded = false;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return Ok(st.code()),
            Ok(None) => {}
            Err(e) => return Err(format!("wait for the row's process: {e}")),
        }
        if crate::signals::term_requested() && !forwarded {
            term_child(child.id());
            forwarded = true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn row_json(r: &RowResult) -> String {
    let list = |v: &[String]| -> String {
        let items: Vec<String> = v.iter().map(|s| quote_json(s)).collect();
        format!("[{}]", items.join(","))
    };
    format!(
        "{{\"model\":{},\"method\":{},\"pass\":{},\"exit\":{},\"identity_ok\":{},\"identity\":[{},{}],\"forks\":{},\"semantic\":[{},{}],\"wrong_answers\":{},\"after_ok\":{},\"drafts\":[{},{}],\"tokens_per_launch\":[{}],\"seconds\":{:.1}}}",
        quote_json(&r.model),
        quote_json(&r.method),
        r.pass,
        r.exit.map_or("null".to_string(), |c| c.to_string()),
        r.identity_ok,
        r.identity.0,
        r.identity.1,
        list(&r.forks),
        r.semantic.0,
        r.semantic.1,
        list(&r.wrong_answers),
        r.after_ok,
        r.drafts.0,
        r.drafts.1,
        r.tokens_per_launch
            .iter()
            .map(|t| format!("{t:.3}"))
            .collect::<Vec<_>>()
            .join(","),
        r.seconds
    )
}

/// One line of the result table.
pub fn table_line(r: &RowResult) -> String {
    let acc = if r.drafts.1 > 0 {
        format!("{:.1}%", 100.0 * r.drafts.0 as f64 / r.drafts.1 as f64)
    } else {
        "-".into()
    };
    let tpl = if r.tokens_per_launch.is_empty() {
        "-".into()
    } else {
        format!(
            "{:.2}",
            r.tokens_per_launch.iter().sum::<f64>() / r.tokens_per_launch.len() as f64
        )
    };
    let ident = if r.identity.1 > 0 {
        format!("{}/{}", r.identity.0, r.identity.1)
    } else {
        "-".into()
    };
    format!(
        "{:<22} {:<10} {:>7} {:>7} {:>5} {:>7} {:>6} {:>6.0}s  {}",
        r.model,
        r.method,
        ident,
        format!("{}/{}", r.semantic.0, r.semantic.1),
        if r.after_ok { "ok" } else { "FAIL" },
        acc,
        tpl,
        r.seconds,
        if r.pass { "PASS" } else { "FAIL" }
    )
}

/// Runs the selected rows one after another and prints the result table. Returns whether
/// every runnable row passed.
pub fn run(opts: &SuiteOptions) -> Result<bool, String> {
    let suite = Suite::load(&opts.suite)?;
    for c in &suite.cases {
        for img in &c.images {
            for row in &suite.models {
                let p = suite.image_path(row.image(img));
                if !p.is_file() {
                    return Err(format!("case '{}': no image file {}", c.name, p.display()));
                }
            }
        }
    }
    let matched: Vec<(&ModelRow, &Method)> = suite
        .models
        .iter()
        .flat_map(|m| m.methods.iter().map(move |k| (m, k)))
        .filter(|(m, k)| selected(&opts.only, &m.name, &k.name))
        .collect();
    if matched.is_empty() {
        return Err("no row of the suite file matches --only".into());
    }
    let (deferred, rows): (Vec<_>, Vec<_>) =
        matched.into_iter().partition(|(_, k)| k.is_deferred());
    if rows.is_empty() {
        let details: Vec<String> = deferred
            .iter()
            .map(|(m, k)| {
                format!(
                    "{}/{}: {}",
                    m.name,
                    k.name,
                    k.deferred.as_deref().unwrap_or("deferred")
                )
            })
            .collect();
        return Err(format!(
            "every selected vision-suite row is deferred on Direct: {}",
            details.join("; ")
        ));
    }
    // Validate every runnable row's command and Direct front options before creating `--out`
    // or starting any child process.
    let taps = crate::nic::options::get();
    let mut planned = Vec::with_capacity(rows.len());
    for &(row, method) in &rows {
        let row_dir = opts.out_dir.join(format!("{}--{}", row.name, method.name));
        let mut cmd = child_command(&suite, opts, row, method, &row_dir)?;
        let front = row_runtime(taps, &row.name, cmd.engine)?;
        cmd.args.splice(0..0, front);
        planned.push((row, method, row_dir, cmd));
    }
    let exe = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
    std::fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("create {}: {e}", opts.out_dir.display()))?;
    crate::signals::install();
    eprintln!(
        "[vision-suite] {} runnable row(s) ({} deferred), {} image case(s) + a text request, {} sampler setting(s); logs in {}",
        planned.len(),
        deferred.len(),
        suite.cases.len(),
        suite.samplings.len(),
        opts.out_dir.display()
    );
    for (row, method) in &deferred {
        eprintln!(
            "[vision-suite] DEFERRED: {} / {}: {}",
            row.name,
            method.name,
            method.deferred.as_deref().unwrap_or("")
        );
    }
    let mut results: Vec<RowResult> = Vec::new();
    for (i, (row, method, row_dir, cmd)) in planned.iter().enumerate() {
        if crate::signals::term_requested() {
            eprintln!("[vision-suite] stop requested: the remaining rows are not run");
            break;
        }
        if i > 0 {
            std::thread::sleep(SETTLE);
        }
        std::fs::create_dir_all(row_dir)
            .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
        std::fs::write(row_dir.join("text.txt"), &suite.text_prompt)
            .map_err(|e| format!("write prompt: {e}"))?;
        for (ci, c) in suite.cases.iter().enumerate() {
            std::fs::write(row_dir.join(format!("case{ci}-{}.txt", c.name)), &c.prompt)
                .map_err(|e| format!("write prompt: {e}"))?;
        }
        eprintln!(
            "[vision-suite] {}/{}: {} / {} ...",
            i + 1,
            planned.len(),
            row.name,
            method.name
        );
        let t0 = Instant::now();
        let exit = run_child(&exe, &cmd.args, row_dir)?;
        let stderr = std::fs::read_to_string(row_dir.join("stderr.txt")).unwrap_or_default();
        let rep = parse_child_stderr(&stderr);
        // the model's own tokenizer for the answers
        let tok = crate::model_text::ModelText::open(&cmd.model_path).and_then(|t| t.tokenizer());
        let decode = |ids: &[i32]| -> String {
            match &tok {
                Ok(t) => t.decode(ids, true),
                Err(_) => String::new(),
            }
        };
        let mut r = judge_with_plan(&suite, method, &rep, cmd.plan, &decode);
        r.model = row.name.clone();
        r.exit = exit;
        r.seconds = t0.elapsed().as_secs_f64();
        r.pass = vs_row_verdict(r.pass, exit == Some(0));
        if exit != Some(0) {
            let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
            r.forks.push(format!(
                "the row's process ended with {}: {}",
                exit.map_or("a signal".to_string(), |c| format!("exit code {c}")),
                tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
            ));
        }
        if let Err(e) = &tok {
            r.wrong_answers.push(format!("no tokenizer to read the answers: {e}"));
        }
        eprintln!("[vision-suite]   {}", table_line(&r));
        results.push(r);
    }
    let all = vs_suite_ok(
        planned.len() as u64,
        results.len() as u64,
        results.iter().all(|r| r.pass),
    );
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "{:<22} {:<10} {:>7} {:>7} {:>5} {:>7} {:>6} {:>7}  result",
        "model", "method", "ident", "answer", "after", "accept", "tok/l", "time"
    );
    for r in &results {
        let _ = writeln!(out, "{}", table_line(r));
        for f in &r.forks {
            let _ = writeln!(out, "    identity: {f}");
        }
        for w in &r.wrong_answers {
            let _ = writeln!(out, "    answer: {w}");
        }
    }
    for (row, method) in &deferred {
        let _ = writeln!(
            out,
            "{:<22} {:<10} {:>7} {:>7} {:>5} {:>7} {:>6} {:>7}  DEFERRED ({})",
            row.name,
            method.name,
            "-",
            "-",
            "-",
            "-",
            "-",
            "-",
            method.deferred.as_deref().unwrap_or("")
        );
    }
    let _ = writeln!(
        out,
        "vision suite: {}{}",
        if all { "PASS" } else { "FAIL" },
        if deferred.is_empty() {
            String::new()
        } else {
            format!(" ({} deferred)", deferred.len())
        }
    );
    let deferred_json: Vec<String> = deferred
        .iter()
        .map(|(row, method)| {
            format!(
                "{{\"model\":{},\"method\":{},\"reason\":{}}}",
                quote_json(&row.name),
                quote_json(&method.name),
                quote_json(method.deferred.as_deref().unwrap_or(""))
            )
        })
        .collect();
    let report = format!(
        "{{\"suite\":{},\"pass\":{},\"rows\":[{}],\"deferred\":[{}]}}\n",
        quote_json(&opts.suite.display().to_string()),
        all,
        results.iter().map(row_json).collect::<Vec<_>>().join(","),
        deferred_json.join(",")
    );
    std::fs::write(opts.out_dir.join("report.json"), report)
        .map_err(|e| format!("write report.json: {e}"))?;
    Ok(all)
}

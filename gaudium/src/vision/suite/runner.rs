use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::json::quote_json;
use crate::verified::{vs_row_verdict, vs_suite_ok};

use super::judge::{judge, RowResult};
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
    pub cache_dir: Option<PathBuf>,
    /// Where prompts, child logs and `report.json` go.
    pub out_dir: PathBuf,
    /// Rows to run: `<model>` or `<model>/<method>` (empty: all).
    pub only: Vec<String>,
    /// Options added to every child (after the suite's own).
    pub extra: Vec<String>,
    /// Compile every row's recipes into the recipe cache (`--build-cache` children, which never
    /// open the card) instead of running the rows.
    pub build_cache: bool,
}

pub(super) fn selected(only: &[String], model: &str, method: &str) -> bool {
    only.is_empty()
        || only
            .iter()
            .any(|o| o == model || *o == format!("{model}/{method}"))
}

/// The child's command line for one row (prompt files already written to `row_dir`).
pub fn child_args(
    suite: &Suite,
    opts: &SuiteOptions,
    row: &ModelRow,
    method: &Method,
    row_dir: &Path,
) -> Result<Vec<String>, String> {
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
    let mut a = vec!["--generate".to_string(), "--model".into(), model];
    if let Some(k) = &opts.kernels {
        a.extend(["--kernels".into(), k.display().to_string()]);
    }
    if let Some(c) = &opts.cache_dir {
        a.extend(["--cache-dir".into(), c.display().to_string()]);
    }
    for x in suite.args.iter().chain(&row.args).chain(&method.args) {
        a.push(subst(x)?);
    }
    a.extend(opts.extra.iter().cloned());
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
    a.extend(["--after-prompt-file".into(), text.display().to_string()]);
    a.extend(["--compare-k0".into(), "--dump-tokens".into()]);
    for s in &suite.samplings {
        a.extend(["--sampling".into(), s.clone()]);
    }
    Ok(a)
}

/// Restage the parent's checked copies in each process. Inheriting the
/// composed SCAL environment alone would skip authentication and leave
/// recipe selection unaware of the active engines.
// TODO(rusty-bends-overhaul): Reapply a selected cluster only once per
// child. A cached recipe and its later live run use the same graph options.
pub(super) fn row_runtime(
    nic: Option<&Path>,
    mme: Option<(&Path, bool)>,
    taps: &crate::nic::options::Options,
    model: &str,
    row: usize,
    wait_us: u64,
    live: bool,
) -> Result<Vec<String>, String> {
    use crate::{mme, nic, synapse};
    let mut args = Vec::new();
    let image = |dir: &Path, name: &str| {
        dir.join(format!("{name}.bin"))
            .into_os_string()
            .into_string()
            .map_err(|_| "vision-suite firmware path is not UTF-8".to_string())
    };
    if let Some(dir) = nic {
        args.push(synapse::comm_layer::FLAG.into());
        args.extend([
            nic::start::FLAG.into(),
            image(dir, nic::layout::IMAGE_NAME)?,
        ]);
    }
    if let Some((dir, buckets)) = mme {
        args.extend([
            mme::start::FLAG.into(),
            image(dir, mme::layout::IMAGE_NAME)?,
        ]);
        if buckets {
            args.push("--mme-buckets-v2".into());
        }
    }
    if live && wait_us != 0 {
        args.extend([synapse::wait_poll::FLAG.into(), wait_us.to_string()]);
    }
    if live && taps.recorder {
        args.push(nic::options::RECORDER_FLAG.into());
    }
    if taps.radar {
        args.push(nic::options::RADAR_FLAG.into());
        if let Some(layer) = taps.radar_layer {
            args.extend([nic::options::RADAR_LAYER_FLAG.into(), layer.to_string()]);
        }
    }
    for (flag, path) in [
        (nic::options::PROBES_FLAG, taps.probes_for(Some(model))),
        (
            nic::options::STEER_FLAG,
            taps.steer_for(Some(model)).map(|s| s.path),
        ),
    ] {
        if let Some(path) = path {
            args.extend([flag.into(), path.display().to_string()]);
        }
    }
    if let Some(dir) = &taps.capture_dir {
        let path = dir.join(format!("row-{row}"));
        args.extend([
            nic::options::CAPTURE_FLAG.into(),
            path.display().to_string(),
            nic::options::CAPTURE_TENSORS_FLAG.into(),
            taps.capture_tensors.join(","),
        ]);
    }
    Ok(args)
}

/// Sends SIGTERM (a stop between synced launches; never SIGKILL, which could leave launches
/// queued on the card).
#[allow(unsafe_code)]
fn term_child(pid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;
    // SAFETY: plain syscall on our own child's pid.
    unsafe {
        kill(pid as i32, SIGTERM);
    }
}

pub(crate) fn child_command(exe: &Path, args: &[String]) -> Command {
    let mut cmd = Command::new(exe);
    // Undo the parent's patches in reverse order. Each child validates
    // its own images and composes each requested override exactly once.
    crate::mme::start::restore_for_child(&mut cmd);
    crate::nic::start::restore_for_child(&mut cmd);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    cmd.envs(crate::engine::direct_load::packing::child_env());
    cmd.args(args);
    cmd
}

/// Runs one child to its exit; returns its exit code (`None` when it ended by a signal).
fn run_child(exe: &Path, args: &[String], row_dir: &Path) -> Result<Option<i32>, String> {
    let out = std::fs::File::create(row_dir.join("stdout.txt"))
        .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
    let err = std::fs::File::create(row_dir.join("stderr.txt"))
        .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
    std::fs::write(row_dir.join("command.txt"), args.join("\n") + "\n")
        .map_err(|e| format!("write command: {e}"))?;
    let mut cmd = child_command(exe, args);
    let mut child = cmd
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
    format!(
        "{:<22} {:<10} {:>7} {:>7} {:>5} {:>7} {:>6} {:>6.0}s  {}",
        r.model,
        r.method,
        format!("{}/{}", r.identity.0, r.identity.1),
        format!("{}/{}", r.semantic.0, r.semantic.1),
        if r.after_ok { "ok" } else { "FAIL" },
        acc,
        tpl,
        r.seconds,
        if r.pass { "PASS" } else { "FAIL" }
    )
}

/// Runs the selected rows one after another and prints the result table. Returns whether
/// every row passed.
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
    let exe = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
    std::fs::create_dir_all(&opts.out_dir)
        .map_err(|e| format!("create {}: {e}", opts.out_dir.display()))?;
    crate::signals::install();
    let rows: Vec<(&ModelRow, &Method)> = suite
        .models
        .iter()
        .flat_map(|m| m.methods.iter().map(move |k| (m, k)))
        .filter(|(m, k)| selected(&opts.only, &m.name, &k.name))
        .collect();
    if rows.is_empty() {
        return Err("no row of the suite file matches --only".into());
    }
    eprintln!(
        "[vision-suite] {} row(s), {} image case(s) + a text request, {} sampler setting(s); logs in {}",
        rows.len(),
        suite.cases.len(),
        suite.samplings.len(),
        opts.out_dir.display()
    );
    let mut results: Vec<RowResult> = Vec::new();
    for (i, (row, method)) in rows.iter().enumerate() {
        if crate::signals::term_requested() {
            eprintln!("[vision-suite] stop requested: the remaining rows are not run");
            break;
        }
        if i > 0 {
            std::thread::sleep(SETTLE);
        }
        let row_dir = opts.out_dir.join(format!("{}--{}", row.name, method.name));
        std::fs::create_dir_all(&row_dir)
            .map_err(|e| format!("create {}: {e}", row_dir.display()))?;
        std::fs::write(row_dir.join("text.txt"), &suite.text_prompt)
            .map_err(|e| format!("write prompt: {e}"))?;
        for (ci, c) in suite.cases.iter().enumerate() {
            std::fs::write(row_dir.join(format!("case{ci}-{}.txt", c.name)), &c.prompt)
                .map_err(|e| format!("write prompt: {e}"))?;
        }
        let mut args = child_args(&suite, opts, row, method, &row_dir)?;
        // `child_args` puts the model after `--generate --model`; taken before any option is
        // put in front of the mode
        let model_path = args[2].clone();
        let front = row_runtime(
            crate::nic::start::started().map(|s| s.dir.as_path()),
            crate::mme::start::started().map(|s| (s.dir.as_path(), s.buckets_requested)),
            crate::nic::options::get(),
            &row.name,
            i + 1,
            crate::synapse::wait_poll::budget_us(),
            !opts.build_cache,
        )?;
        if opts.build_cache {
            args[0] = "--build-cache".into();
        } else {
            // `--flight-recorder` given to the suite: each row's process records to its own file
            let fr = crate::synapse::flight_recorder::child_options(&row_dir.join("flight-recorder.bin"));
            args.splice(0..0, fr);
            // `--circuit-breaker` given to the suite: each row's process watches its requests
            args.splice(0..0, crate::circuit_breaker::child_options());
        }
        args.splice(0..0, front);
        eprintln!("[vision-suite] {}/{}: {} / {} ...", i + 1, rows.len(), row.name, method.name);
        let t0 = Instant::now();
        let exit = run_child(&exe, &args, &row_dir)?;
        if opts.build_cache {
            let ok = exit == Some(0);
            eprintln!(
                "[vision-suite]   build-cache {} in {:.0}s{}",
                if ok { "done" } else { "FAILED" },
                t0.elapsed().as_secs_f64(),
                if ok {
                    String::new()
                } else {
                    format!(" (see {})", row_dir.join("stderr.txt").display())
                }
            );
            if !ok {
                return Ok(false);
            }
            continue;
        }
        let stderr = std::fs::read_to_string(row_dir.join("stderr.txt")).unwrap_or_default();
        let rep = parse_child_stderr(&stderr);
        // the model's own tokenizer for the answers
        let tok = crate::model_text::ModelText::open(Path::new(&model_path))
            .and_then(|t| t.tokenizer());
        let decode = |ids: &[i32]| -> String {
            match &tok {
                Ok(t) => t.decode(ids, true),
                Err(_) => String::new(),
            }
        };
        let mut r = judge(&suite, method, &rep, &decode);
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
    if opts.build_cache {
        return Ok(!crate::signals::term_requested());
    }
    let all = vs_suite_ok(
        rows.len() as u64,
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
    let _ = writeln!(
        out,
        "vision suite: {}",
        if all { "PASS" } else { "FAIL" }
    );
    let report = format!(
        "{{\"suite\":{},\"pass\":{},\"rows\":[{}]}}\n",
        quote_json(&opts.suite.display().to_string()),
        all,
        results.iter().map(row_json).collect::<Vec<_>>().join(",")
    );
    std::fs::write(opts.out_dir.join("report.json"), report)
        .map_err(|e| format!("write report.json: {e}"))?;
    Ok(all)
}

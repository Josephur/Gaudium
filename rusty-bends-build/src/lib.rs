//! rusty-bends-build v1: compile-time Bend 2 proof gate, AST/token law lock,
//! Bend version-pin checker, and pure Rust ADT/match OUT_DIR emitter.
//!
//! Add this crate under '[build-dependencies]' (never '[dependencies]') so nothing
//! proof-related ever links into your final binary:
//!
//! // build.rs
//! fn main() {
//!     rusty_bends_build::verify_and_emit("verified");
//! }

pub mod coverage;
pub mod diagnostics;
pub mod emit;
pub mod explain;
pub mod law_test;
pub mod lock;
pub mod mutate;

pub use diagnostics::DiagnosticsMode;
pub use lock::LockUpdateMode;
pub use mutate::MutateMode;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use diagnostics::Diagnostic;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictMode {
    /// Run --verdict when Lean (~/.elan/bin/lean or PATH) or $BENDTT is available; skip gracefully with a cargo:warning otherwise.
    Auto,
    /// Always run --verdict and fail the build if Lean / $BENDTT is missing (recommended for strict CI).
    Require,
    /// Never run --verdict; verify with 'bend <file> --check-only' only.
    Off,
}

impl VerdictMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "require" | "strict" | "1" | "true" | "on" => Self::Require,
            "off" | "0" | "false" | "skip" => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// `RUSTY_BENDS_MAX_UNCHECKED`: how many new `# unchecked:` markers a build accepts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UncheckedLimit {
    /// Unset or empty: no limit.
    Unlimited,
    /// Fail with `[E_UNCHECKED_LIMIT]` when more than this many new markers appear.
    Max(usize),
    /// Set to something that is not a whole number: no limit, and the build warns.
    Invalid(String),
}

impl UncheckedLimit {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            None | Some("") => Self::Unlimited,
            Some(v) => v
                .parse::<usize>()
                .map(Self::Max)
                .unwrap_or_else(|_| Self::Invalid(v.to_string())),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub verified_dir: PathBuf,
    pub bend_bin: String,
    pub check_flag: String,
    pub verdict_flag: String,
    pub verdict_mode: VerdictMode,
    pub lock_file: PathBuf,
    pub pin_file: PathBuf,
    pub pinned_version: Option<String>,
    pub out_dir: PathBuf,
    pub allow_lock_update: bool,
    pub lock_update: LockUpdateMode,
    pub emit_rust: bool,
    pub mutate_mode: MutateMode,
    pub list_laws: bool,
    /// `RUSTY_BENDS_LIST_PANICS=1`: print every checked-growth panic site as
    /// `function: op at file:line` (Issue #13).
    pub list_panics: bool,
    /// `RUSTY_BENDS_LIST_COVERAGE=1`: print which emitted functions each law covers,
    /// which emitted functions no law reaches, and which laws name only uncalled functions.
    pub list_coverage: bool,
    /// Optional crate root (`CARGO_MANIFEST_DIR`) scanned under `list_coverage` for `src/`,
    /// `tests/`, and `benches/` call-site checks.
    pub crate_root: Option<PathBuf>,
    /// `RUSTY_BENDS_NO_CACHE=1`: bypass the incremental build cache in `OUT_DIR`
    /// and re-run verification and code generation.
    pub no_cache: bool,
    /// `RUSTY_BENDS_UPDATE_LAWS` is set to a non-empty value (even one that updates
    /// nothing), recorded so `forbid_update` can refuse it.
    pub update_requested: bool,
    /// `RUSTY_BENDS_FORBID_UPDATE=1`: fail with `[E_LAW_UPDATE_FORBIDDEN]` whenever a lock
    /// update is requested, so CI can never seal or re-accept laws on its own.
    pub forbid_update: bool,
    /// `RUSTY_BENDS_MAX_UNCHECKED=N`: cap on `# unchecked:` markers not yet in the lock.
    pub max_unchecked: UncheckedLimit,
    /// `RUSTY_BENDS_DIAGNOSTICS=json`: also write every error and warning to
    /// `OUT_DIR/rusty-bends-diagnostics.jsonl` (see [`diagnostics`]).
    pub diagnostics: DiagnosticsMode,
}

impl Default for Config {
    fn default() -> Self {
        let verdict_mode = env::var("BEND_VERDICT")
            .map(|v| VerdictMode::parse(&v))
            .unwrap_or(VerdictMode::Auto);
        let mutate_mode = env::var("RUSTY_BENDS_MUTATE")
            .map(|v| MutateMode::parse(&v))
            .unwrap_or(MutateMode::NewOnly);
        let env_flag = |name: &str| {
            env::var(name)
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
                .unwrap_or(false)
        };
        let list_laws = env_flag("RUSTY_BENDS_LIST_LAWS");
        let list_panics = env_flag("RUSTY_BENDS_LIST_PANICS");
        let list_coverage = env_flag("RUSTY_BENDS_LIST_COVERAGE");
        let no_cache = env_flag("RUSTY_BENDS_NO_CACHE");
        let crate_root = env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
        let update_laws_raw = env::var("RUSTY_BENDS_UPDATE_LAWS").ok();
        let update_requested = update_laws_raw
            .as_deref()
            .is_some_and(|v| !v.trim().is_empty());
        let lock_update = update_laws_raw
            .as_deref()
            .map(LockUpdateMode::parse)
            .unwrap_or(LockUpdateMode::None);
        let forbid_update = env_flag("RUSTY_BENDS_FORBID_UPDATE");
        let max_unchecked =
            UncheckedLimit::parse(env::var("RUSTY_BENDS_MAX_UNCHECKED").ok().as_deref());
        let allow_lock_update = lock_update == LockUpdateMode::All;
        let diagnostics = env::var("RUSTY_BENDS_DIAGNOSTICS")
            .map(|v| DiagnosticsMode::parse(&v))
            .unwrap_or_default();
        Self {
            verified_dir: PathBuf::from("verified"),
            bend_bin: resolve_bend_bin(
                env::var("BEND_BIN").ok(),
                env::var_os("PATH"),
                env::var_os("HOME").map(PathBuf::from),
            ),
            check_flag: env::var("BEND_CHECK_FLAG").unwrap_or_else(|_| "--check-only".to_string()),
            verdict_flag: env::var("BEND_VERDICT_FLAG").unwrap_or_else(|_| "--verdict".to_string()),
            verdict_mode,
            lock_file: PathBuf::from("rusty-bends.lock"),
            pin_file: PathBuf::from("bend.pin"),
            pinned_version: env::var("BEND_PIN_VERSION")
                .ok()
                .filter(|v| !v.trim().is_empty()),
            out_dir: PathBuf::from(env::var("OUT_DIR").unwrap_or_else(|_| "target".to_string())),
            allow_lock_update,
            lock_update,
            emit_rust: true,
            mutate_mode,
            list_laws,
            list_panics,
            list_coverage,
            crate_root,
            no_cache,
            update_requested,
            forbid_update,
            max_unchecked,
            diagnostics,
        }
    }
}

impl Config {
    fn effective_lock_update(&self) -> LockUpdateMode {
        if self.allow_lock_update && self.lock_update == LockUpdateMode::None {
            LockUpdateMode::All
        } else {
            self.lock_update.clone()
        }
    }
}

/// Shared Bend 2 Nat arithmetic, order, and division lemma library (`nat_lemmas.bend`).
/// Every definition is a `q=0` proof/type helper and is completely erased before Rust codegen.
pub const NAT_LEMMAS_BEND: &str = include_str!("../lemmas/nat_lemmas.bend");

/// Compile-time hash of this `rusty-bends-build` crate's sources (`build.rs`, `Cargo.toml`,
/// `src/`, `lemmas/`), baked into `OUT_DIR` cache stamps so updating the build crate
/// invalidates stale generated Rust and mutation caches automatically.
pub const BUILDER_HASH: &str = env!("RUSTY_BENDS_BUILD_HASH");

/// Writes the bundled `nat_lemmas.bend` into `dir` (typically `"verified"`), creating
/// the directory if needed. Only writes when the file is missing or differs, keeping
/// mtime stable for Cargo incremental rebuilds.
pub fn write_nat_lemmas(dir: impl AsRef<Path>) -> Result<PathBuf, String> {
    write_nat_lemmas_unexplained(dir.as_ref()).map_err(|e| explain::with_explain(&e))
}

fn write_nat_lemmas_unexplained(dir: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(dir).map_err(|e| {
        format!(
            "[E_NAT_LEMMAS_WRITE] Failed to create '{}': {e}",
            dir.display()
        )
    })?;
    let dest = dir.join("nat_lemmas.bend");
    let unchanged = fs::read_to_string(&dest)
        .map(|existing| existing == NAT_LEMMAS_BEND)
        .unwrap_or(false);
    if !unchanged {
        fs::write(&dest, NAT_LEMMAS_BEND).map_err(|e| {
            format!(
                "[E_NAT_LEMMAS_WRITE] Failed to write '{}': {e}",
                dest.display()
            )
        })?;
    }
    Ok(dest)
}

/// Primary build.rs entry point: checks bend.pin, enforces token-canonical law lock,
/// runs real 'bend <file> --check-only' (plus '--verdict' when Lean/$BENDTT is available),
/// and emits pure Rust into OUT_DIR/verified.rs.
pub fn verify_and_emit(dir: impl AsRef<Path>) {
    let cfg = Config {
        verified_dir: dir.as_ref().to_path_buf(),
        emit_rust: true,
        ..Default::default()
    };
    run_or_fail(&cfg);
}

/// Check-only build.rs entry point (verifies proofs & locks without emitting verified.rs).
pub fn verify_dir(dir: impl AsRef<Path>) {
    let cfg = Config {
        verified_dir: dir.as_ref().to_path_buf(),
        emit_rust: false,
        ..Default::default()
    };
    run_or_fail(&cfg);
}

/// Contents written to `OUT_DIR/verified.rs` when verification fails, so the
/// crate that includes it stops at compile time.
const BLOCKED_VERIFIED_RS: &str =
    "compile_error!(\"RustyBends verification failed — fix Bend 2 proofs or lock violations.\");\n";

/// Marks a failed build: drops the build cache stamp (so reverting to a passing
/// state re-verifies instead of serving the blocked file) and, when emitting Rust,
/// replaces `verified.rs` with a `compile_error!`.
fn block_failed_build(cfg: &Config) {
    let _ = fs::remove_file(cfg.out_dir.join("rusty-bends.cache"));
    if cfg.emit_rust {
        let _ = fs::create_dir_all(&cfg.out_dir);
        let _ = fs::write(cfg.out_dir.join("verified.rs"), BLOCKED_VERIFIED_RS);
    }
}

fn run_or_fail(cfg: &Config) {
    if let Err(err) = run(cfg) {
        block_failed_build(cfg);
        for line in err.lines() {
            println!("cargo:error={line}");
        }
        std::process::exit(1);
    }
}

/// Every environment variable that changes what a build checks or prints; each one is
/// declared with `cargo:rerun-if-env-changed` so Cargo reruns the build script when it changes.
const RERUN_ENV_VARS: &[&str] = &[
    "RUSTY_BENDS_UPDATE_LAWS",
    "RUSTY_BENDS_MUTATE",
    "RUSTY_BENDS_LIST_LAWS",
    "RUSTY_BENDS_LIST_PANICS",
    "RUSTY_BENDS_LIST_COVERAGE",
    "RUSTY_BENDS_NO_CACHE",
    "RUSTY_BENDS_FORBID_UPDATE",
    "RUSTY_BENDS_MAX_UNCHECKED",
    "RUSTY_BENDS_DIAGNOSTICS",
    "BEND_BIN",
    "BEND_PIN_VERSION",
    "BEND_CHECK_FLAG",
    "BEND_VERDICT_FLAG",
    "BEND_VERDICT",
    "BENDTT",
];

/// Runs the whole build check for `cfg`. Every error ends with an
/// `explain: rusty-bends-laws --explain E_X` line for each error code it reports.
pub fn run(cfg: &Config) -> Result<Option<PathBuf>, String> {
    run_unexplained(cfg).map_err(|e| explain::with_explain(&e))
}

fn run_unexplained(cfg: &Config) -> Result<Option<PathBuf>, String> {
    collect_diagnostics(cfg, || run_with_bend_cli(cfg))
}

/// Runs `body` under the `RUSTY_BENDS_DIAGNOSTICS` collector of `cfg`.
fn collect_diagnostics<T>(
    cfg: &Config,
    body: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    diagnostics::collect(
        cfg.diagnostics,
        &cfg.out_dir,
        cfg.crate_root.as_deref(),
        body,
    )
}

fn run_with_bend_cli(cfg: &Config) -> Result<Option<PathBuf>, String> {
    println!("cargo:rerun-if-changed={}", cfg.verified_dir.display());
    println!("cargo:rerun-if-changed={}", cfg.lock_file.display());
    println!("cargo:rerun-if-changed={}", cfg.pin_file.display());
    for var in RERUN_ENV_VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }

    // Verify Bend CLI version pin if bend.pin or BEND_PIN_VERSION is configured,
    // and capture the active Bend version so upgrades invalidate the build cache.
    let bend_version = if let Some(expected_pin) = read_active_pin(cfg)? {
        let actual_ver = query_bend_version(&cfg.bend_bin)?;
        verify_bend_version_str(&expected_pin, &actual_ver)?;
        Some(actual_ver)
    } else {
        query_bend_version(&cfg.bend_bin).ok()
    };

    run_pipeline(
        cfg,
        bend_version.as_deref(),
        has_verdict_runtime(),
        |file, has_laws| verify_with_bend_cli(cfg, file, has_laws),
    )
}

/// Reads an active version pin from BEND_PIN_VERSION or non-comment lines in bend.pin.
pub fn read_active_pin(cfg: &Config) -> Result<Option<String>, String> {
    if let Some(ref v) = cfg.pinned_version {
        return Ok(Some(v.trim().to_string()));
    }
    if !cfg.pin_file.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&cfg.pin_file).map_err(|e| e.to_string())?;
    for line in text.lines() {
        let clean = line.split('#').next().unwrap_or("").trim();
        if !clean.is_empty() {
            return Ok(Some(clean.to_string()));
        }
    }
    Ok(None)
}

/// Picks the 'bend' executable: '$BEND_BIN' when set, else 'bend' if it is on 'PATH', else
/// '~/.bend/bin/bend' (the default Bend 2 install location, often missing from the PATH of
/// non-interactive Cargo shells) when it exists, else plain 'bend'.
pub fn resolve_bend_bin(
    bend_bin_env: Option<String>,
    path: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> String {
    if let Some(bin) = bend_bin_env.filter(|v| !v.trim().is_empty()) {
        return bin;
    }
    let on_path = path
        .map(|p| env::split_paths(&p).any(|dir| dir.join("bend").is_file()))
        .unwrap_or(false);
    if !on_path {
        if let Some(home) = home {
            let installed = home.join(".bend").join("bin").join("bend");
            if installed.is_file() {
                return installed.to_string_lossy().into_owned();
            }
        }
    }
    "bend".to_string()
}

/// Checks whether the installed 'bend version' string satisfies the pinned prefix.
///
/// The pin must appear on version boundaries: `2.0.4` matches `bend 2.0.4` and
/// `2.0.4-rc1`, but not `2.0.40` or `12.0.4`. A pin ending in `.` (such as `2.0.`)
/// or naming fewer components (such as `2.0`) matches every release under it.
pub fn verify_bend_version_str(expected_pin: &str, actual_output: &str) -> Result<(), String> {
    let trimmed_pin = expected_pin.trim();
    if trimmed_pin.is_empty() || version_pin_matches(trimmed_pin, actual_output) {
        return Ok(());
    }
    Err(format!(
        "[E_BEND_VERSION_MISMATCH] Pinned Bend version '{trimmed_pin}' does not match installed '{}'.\nHint: Install the pinned Bend 2 release or update bend.pin / BEND_PIN_VERSION.",
        actual_output.trim()
    ))
}

fn version_pin_matches(pin: &str, actual_output: &str) -> bool {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '.';
    let mut from = 0;
    while let Some(off) = actual_output[from..].find(pin) {
        let start = from + off;
        let end = start + pin.len();
        let before_ok = actual_output[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = pin.ends_with('.')
            || actual_output[end..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        from = start + pin.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Asks the Bend CLI for its version. Bend 2 (2.0.40+) only accepts the 'version'
/// subcommand ('--version' is rejected as an unknown option), so try that first and fall
/// back to '--version' for older releases.
fn query_bend_version(bend_bin: &str) -> Result<String, String> {
    let mut failures = Vec::new();
    for arg in ["version", "--version"] {
        let output = Command::new(bend_bin).arg(arg).output().map_err(|e| {
            format!("[E_BEND_MISSING] Failed to run '{bend_bin} {arg}': {e}\nHint: Install Bend 2 (~/.bend/bin) or set BEND_BIN=/path/to/bend")
        })?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let text = format!("{stdout}{stderr}");
        if output.status.success() {
            return Ok(text);
        }
        failures.push(format!("'{bend_bin} {arg}': {}", text.trim()));
    }
    Err(format!(
        "[E_BEND_VERSION_QUERY] Could not read the Bend version:\n{}\nHint: Set BEND_BIN to a working Bend 2 binary or remove the bend.pin / BEND_PIN_VERSION pin.",
        failures.join("\n")
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerdictApplied {
    Ran,
    Skipped,
    Off,
}

impl VerdictApplied {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ran => "ran",
            Self::Skipped => "skipped",
            Self::Off => "off",
        }
    }
}

fn expected_verdict_applied(cfg: &Config, verdict_runtime_available: bool) -> VerdictApplied {
    if cfg.verdict_mode == VerdictMode::Off || cfg.verdict_flag.trim().is_empty() {
        VerdictApplied::Off
    } else if cfg.verdict_mode == VerdictMode::Auto && !verdict_runtime_available {
        VerdictApplied::Skipped
    } else {
        VerdictApplied::Ran
    }
}

fn sanitize_cache_field(s: &str) -> String {
    s.replace(['\r', '\n'], " ").trim().to_string()
}

fn format_cargo_warning_lines(msg: &str) -> Vec<String> {
    msg.lines()
        .map(|line| format!("cargo:warning={line}"))
        .collect()
}

fn emit_cargo_warning(msg: &str) {
    for line in format_cargo_warning_lines(msg) {
        println!("{line}");
    }
}

fn format_cache_stamp(
    cfg: &Config,
    files_hash: &str,
    builder_hash: &str,
    verdict: VerdictApplied,
    bend_version: &str,
) -> String {
    format!(
        "v4\nhash={files_hash}\nbuilder={}\nverdict={}\nbend_bin={}\nbend_version={}\ncheck_flag={}\nverdict_flag={}\n",
        sanitize_cache_field(builder_hash),
        verdict.as_str(),
        sanitize_cache_field(&cfg.bend_bin),
        sanitize_cache_field(bend_version),
        sanitize_cache_field(&cfg.check_flag),
        sanitize_cache_field(&cfg.verdict_flag),
    )
}

/// `[E_LAW_UPDATE_FORBIDDEN]`: `RUSTY_BENDS_FORBID_UPDATE` refuses any requested lock update.
fn check_update_forbidden(cfg: &Config, effective: &LockUpdateMode) -> Result<(), String> {
    if !cfg.forbid_update || (!cfg.update_requested && *effective == LockUpdateMode::None) {
        return Ok(());
    }
    Err("[E_LAW_UPDATE_FORBIDDEN] RUSTY_BENDS_UPDATE_LAWS is set, but RUSTY_BENDS_FORBID_UPDATE=1 forbids this build from sealing, re-accepting, removing, or rewording laws in the lock. Nothing was written.\nHint: unset RUSTY_BENDS_UPDATE_LAWS here. Update rusty-bends.lock locally (RUSTY_BENDS_UPDATE_LAWS=<name> cargo check), commit it, and have a human review the lock diff.".to_string())
}

fn unchecked_limit_warning(limit: &UncheckedLimit) -> Option<String> {
    match limit {
        UncheckedLimit::Invalid(raw) => Some(format!(
            "RustyBends: RUSTY_BENDS_MAX_UNCHECKED='{raw}' is not a whole number; no limit on new '# unchecked:' markers is applied. Set it to 0 or a positive count."
        )),
        UncheckedLimit::Unlimited | UncheckedLimit::Max(_) => None,
    }
}

/// `[E_UNCHECKED_LIMIT]`: more new `# unchecked:` markers than `RUSTY_BENDS_MAX_UNCHECKED`
/// allows. Markers already recorded in the lock on disk are grandfathered.
fn check_unchecked_limit(
    cfg: &Config,
    report: &lock::LockCheckReport,
    bend_files: &[PathBuf],
) -> Result<(), String> {
    let UncheckedLimit::Max(limit) = cfg.max_unchecked else {
        return Ok(());
    };
    let fresh = lock::new_unchecked_markers(report);
    if fresh.len() <= limit {
        return Ok(());
    }
    let mut sites: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for file in bend_files {
        let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
        for (name, line) in lock::unchecked_marker_lines(&text) {
            sites
                .entry(name)
                .or_insert_with(|| format!("{}:{line}", file.display()));
        }
    }
    let listing = fresh
        .iter()
        .map(|name| match sites.get(name) {
            Some(site) => format!("  {name} at {site}"),
            None => format!("  {name}"),
        })
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "[E_UNCHECKED_LIMIT] {} new '# unchecked:' marker(s), but RUSTY_BENDS_MAX_UNCHECKED={limit} allows {limit}:\n{listing}\nHint: each marker exempts a law from the mutation check. Rewrite the law in a mutation-checkable form and drop the marker, or have a human accept it locally (RUSTY_BENDS_UPDATE_LAWS=<name>, or =comments for a law that is already locked) and review the rusty-bends.lock diff. Markers already recorded in the lock do not count.",
        fresh.len()
    ))
}

fn is_bend_cli_invocation_error(err: &str) -> bool {
    err.starts_with("[E_BEND_MISSING]")
        || is_missing_lean_error(err)
        || err.contains("unknown option")
        || err.contains("see bend --help")
}

/// Core pipeline with pluggable 'bend' runner for deterministic unit testing.
pub fn run_with_checker<F>(cfg: &Config, mut checker: F) -> Result<Option<PathBuf>, String>
where
    F: FnMut(&Path, bool) -> Result<(), String>,
{
    let runtime_ok = has_verdict_runtime();
    let expected = expected_verdict_applied(cfg, runtime_ok);
    run_pipeline(cfg, Some(""), runtime_ok, |file, has_laws| {
        checker(file, has_laws)?;
        Ok(expected)
    })
    .map_err(|e| explain::with_explain(&e))
}

fn run_pipeline<F>(
    cfg: &Config,
    bend_version: Option<&str>,
    verdict_runtime_available: bool,
    checker: F,
) -> Result<Option<PathBuf>, String>
where
    F: FnMut(&Path, bool) -> Result<VerdictApplied, String>,
{
    run_pipeline_with_builder(
        cfg,
        bend_version,
        BUILDER_HASH,
        verdict_runtime_available,
        checker,
    )
}

fn run_pipeline_with_builder<F>(
    cfg: &Config,
    bend_version: Option<&str>,
    builder_hash: &str,
    verdict_runtime_available: bool,
    checker: F,
) -> Result<Option<PathBuf>, String>
where
    F: FnMut(&Path, bool) -> Result<VerdictApplied, String>,
{
    collect_diagnostics(cfg, || {
        pipeline_steps(
            cfg,
            bend_version,
            builder_hash,
            verdict_runtime_available,
            checker,
        )
    })
}

fn pipeline_steps<F>(
    cfg: &Config,
    bend_version: Option<&str>,
    builder_hash: &str,
    verdict_runtime_available: bool,
    mut checker: F,
) -> Result<Option<PathBuf>, String>
where
    F: FnMut(&Path, bool) -> Result<VerdictApplied, String>,
{
    // RUSTY_BENDS_FORBID_UPDATE refuses before the lock is read, cached, or written.
    let effective_lock_mode = cfg.effective_lock_update();
    check_update_forbidden(cfg, &effective_lock_mode)?;
    if let Some(warning) = unchecked_limit_warning(&cfg.max_unchecked) {
        emit_cargo_warning(&warning);
        diagnostics::warn(Diagnostic::warning(
            diagnostics::W_UNCHECKED_LIMIT_INVALID,
            &warning,
        ));
    }

    if !cfg.verified_dir.exists() {
        return Err(format!(
            "[E_NO_VERIFIED_DIR] Directory '{}' does not exist. Create verified/ with .bend files.",
            cfg.verified_dir.display()
        ));
    }

    let mut bend_files = Vec::new();
    collect_bend_files(&cfg.verified_dir, &mut bend_files)?;
    bend_files.sort();
    diagnostics::set_sources(&bend_files);

    if bend_files.is_empty() {
        return Err(format!(
            "[E_NO_BEND_FILES] No .bend files found under '{}'.",
            cfg.verified_dir.display()
        ));
    }

    // Imports must stay inside verified/: the lock, the checker, and the emitter must
    // all read the same files.
    for file in &bend_files {
        let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
        check_import_paths(file, &text, &cfg.verified_dir)?;
    }

    // Every .bend file and directory under verified/ is a build input, on cache hits too.
    for line in rerun_if_changed_lines(&cfg.verified_dir, &bend_files) {
        println!("{line}");
    }

    // Record which laws were already locked before this build for failure diagnostics.
    let pre_locked_laws = lock::read_locked_law_names(&cfg.lock_file);

    // 1. Check AST/token-canonical LAWS lock (defer writing until Bend & mutation checks pass)
    let lock_report =
        lock::check_law_lock_with_mode(&cfg.lock_file, &bend_files, &effective_lock_mode)?;
    let law_count = lock_report.current.len();

    // New `# unchecked:` markers are counted against the lock on disk on every build,
    // before the cache check, so a cached pass never outlives a tighter limit.
    check_unchecked_limit(cfg, &lock_report, &bend_files)?;

    for w in &lock_report.warnings {
        emit_cargo_warning(w);
    }
    if effective_lock_mode != LockUpdateMode::None && !lock_report.needs_write {
        emit_cargo_warning("RustyBends lock: no lock changes to write");
    }
    if cfg.list_laws {
        let listing = lock::format_law_list(&lock_report.current);
        emit_cargo_warning(&listing);
    }

    // 2. Check incremental build cache (file contents, builder hash, verdict mode/status, flags, and bend version)
    fs::create_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;
    let cache_file = cfg.out_dir.join("rusty-bends.cache");
    let verified_rs = cfg.out_dir.join("verified.rs");
    let combined_hash = hash_files(&bend_files)?;
    let expected_verdict = expected_verdict_applied(cfg, verdict_runtime_available);
    let expected_stamp = bend_version
        .map(|ver| format_cache_stamp(cfg, &combined_hash, builder_hash, expected_verdict, ver));

    let cache_hit = !cfg.no_cache
        && expected_stamp.as_ref().is_some_and(|stamp| {
            fs::read_to_string(&cache_file)
                .map(|s| s == *stamp)
                .unwrap_or(false)
        });
    if cache_hit
        && (!cfg.emit_rust || verified_rs_is_usable(&verified_rs))
        && !lock_report.needs_write
        && lock_report.new_names.is_empty()
        && cfg.mutate_mode == MutateMode::NewOnly
        && !cfg.list_panics
        && !cfg.list_coverage
    {
        if expected_verdict == VerdictApplied::Skipped && diagnostics::is_active() {
            // The cached build skipped --verdict; its warnings belong in this run's file too.
            for file in &bend_files {
                let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
                if file_has_laws(file, &text) {
                    diagnostics::warn(
                        Diagnostic::warning(
                            diagnostics::W_VERDICT_SKIPPED,
                            &verdict_skipped_no_lean_message(file),
                        )
                        .with_file(file),
                    );
                }
            }
        }
        return Ok(if cfg.emit_rust {
            Some(verified_rs)
        } else {
            None
        });
    }

    // 3. Pre-read all sources and run real Bend 2 checker (--check-only, plus --verdict when laws are present)
    let mut file_sources: Vec<(&PathBuf, String)> = Vec::with_capacity(bend_files.len());
    let mut combined_source = String::new();
    let mut declared_names: std::collections::BTreeMap<String, (&'static str, PathBuf)> =
        std::collections::BTreeMap::new();
    for file in &bend_files {
        let text = fs::read_to_string(file).map_err(|e| e.to_string())?;
        if let Some(bad) = find_unchecked_defs(&text).first() {
            diagnostics::note_error(
                Diagnostic::detail("E_UNCHECKED_DEF")
                    .with_file(file)
                    .with_line(bad.line)
                    .with_function(&bad.name),
            );
            return Err(format!(
                "[E_UNCHECKED_DEF] {}:{}: def '{}' is {} — Bend trusts its type without checking its code, so it cannot be part of a verified build.\nHint: move it out of '{}' or give it a checked body.",
                file.display(),
                bad.line,
                bad.name,
                bad.kind,
                cfg.verified_dir.display()
            ));
        }
        record_top_level_names(file, &text, &mut declared_names)?;
        combined_source.push_str(&emit::resolve_import_aliases(&text));
        combined_source.push('\n');
        file_sources.push((file, text));
    }

    let mut saw_verdict_skipped = false;
    for (file, text) in &file_sources {
        let has_laws = file_has_laws(file, text);

        match checker(file, has_laws) {
            Ok(VerdictApplied::Skipped) => {
                saw_verdict_skipped = true;
            }
            Ok(VerdictApplied::Ran | VerdictApplied::Off) => {}
            Err(err) => {
                note_checker_error(file, text, &err);
                if !is_bend_cli_invocation_error(&err) {
                    let file_laws = law_test::parse_laws(text);
                    if !file_laws.is_empty() {
                        let target_names = match law_test::extract_failed_def_name(&err) {
                            Some(failed) if file_laws.iter().any(|l| l.name == failed) => {
                                vec![failed]
                            }
                            _ => file_laws.iter().map(|l| l.name.clone()).collect(),
                        };
                        if let Ok(outcomes) = law_test::evaluate_laws_for_counterexamples(
                            &combined_source,
                            &target_names,
                            &cfg.out_dir,
                        ) {
                            note_counterexamples(&outcomes);
                            let diagnosis = law_test::format_counterexample_diagnosis(
                                &outcomes,
                                &pre_locked_laws,
                            );
                            if !diagnosis.is_empty() {
                                return Err(format!("{diagnosis}\n\n{err}"));
                            }
                        }
                    }
                }
                return Err(err);
            }
        }
    }
    let applied_verdict =
        if cfg.verdict_mode == VerdictMode::Off || cfg.verdict_flag.trim().is_empty() {
            VerdictApplied::Off
        } else if saw_verdict_skipped {
            VerdictApplied::Skipped
        } else {
            VerdictApplied::Ran
        };

    // 4. Mutation-check every unlocked/new law before sealing (and report all locked laws under RUSTY_BENDS_MUTATE=all)
    let mut_summary = mutate::run_mutation_checks_with_cache(
        &combined_source,
        &lock_report,
        cfg.mutate_mode,
        &cfg.out_dir,
        !cfg.no_cache,
    )?;
    for w in &mut_summary.warnings {
        emit_cargo_warning(w);
    }

    // 5. Persist rusty-bends.lock only after Bend proofs and mutation checks succeed
    if lock_report.needs_write {
        lock::write_law_lock(&cfg.lock_file, &lock_report)?;
        for note in lock::format_lock_update_notes(&lock_report.update_summary) {
            emit_cargo_warning(&note);
        }
    }

    // 6. Erase q=0 parts and emit pure Rust (ADTs + match + defs) into OUT_DIR/verified.rs
    let summary = if cfg.emit_rust || cfg.list_panics {
        Some(emit::emit_verified_rust(&combined_source, law_count)?)
    } else {
        None
    };
    if let (true, Some(summary)) = (cfg.list_panics, summary.as_ref()) {
        let files: Vec<(&Path, &str)> = file_sources
            .iter()
            .map(|(f, t)| (f.as_path(), t.as_str()))
            .collect();
        for line in format_panic_sites(&summary.panic_sites, &files) {
            emit_cargo_warning(&line);
        }
    }
    if cfg.list_coverage {
        let cov = coverage::analyze_coverage(&combined_source, cfg.crate_root.as_deref())?;
        for line in coverage::format_coverage_report(&cov) {
            emit_cargo_warning(&line);
        }
    }
    let emitted_path = match summary {
        Some(summary) if cfg.emit_rust => {
            fs::write(&verified_rs, summary.rust_source).map_err(|e| e.to_string())?;
            Some(verified_rs)
        }
        _ => None,
    };

    // 7. Persist passing build cache stamp (skip if Bend version could not be read so stale runs never hit)
    if let Some(ver) = bend_version {
        let stamp = format_cache_stamp(cfg, &combined_hash, builder_hash, applied_verdict, ver);
        fs::write(&cache_file, stamp).map_err(|e| e.to_string())?;
    }
    Ok(emitted_path)
}

fn verify_with_bend_cli(
    cfg: &Config,
    file: &Path,
    has_laws: bool,
) -> Result<VerdictApplied, String> {
    run_bend_step(&cfg.bend_bin, &cfg.check_flag, file)?;
    if cfg.verdict_mode == VerdictMode::Off || cfg.verdict_flag.trim().is_empty() {
        return Ok(VerdictApplied::Off);
    }
    if !has_laws && cfg.verdict_mode != VerdictMode::Require {
        return Ok(expected_verdict_applied(cfg, has_verdict_runtime()));
    }

    match cfg.verdict_mode {
        VerdictMode::Off => Ok(VerdictApplied::Off),
        VerdictMode::Require => {
            run_bend_step(&cfg.bend_bin, &cfg.verdict_flag, file)?;
            Ok(VerdictApplied::Ran)
        }
        VerdictMode::Auto => {
            if !has_verdict_runtime() {
                let msg = verdict_skipped_no_lean_message(file);
                println!("cargo:warning={msg}");
                diagnostics::warn(
                    Diagnostic::warning(diagnostics::W_VERDICT_SKIPPED, &msg).with_file(file),
                );
                return Ok(VerdictApplied::Skipped);
            }
            match run_bend_step(&cfg.bend_bin, &cfg.verdict_flag, file) {
                Ok(()) => Ok(VerdictApplied::Ran),
                Err(err) if is_missing_lean_error(&err) => {
                    let msg = format!(
                        "RustyBends: {} passed --check-only; skipping optional --verdict (Lean kernel unavailable). Set BEND_VERDICT=require to enforce.",
                        file.display()
                    );
                    println!("cargo:warning={msg}");
                    diagnostics::warn(
                        Diagnostic::warning(diagnostics::W_VERDICT_SKIPPED, &msg).with_file(file),
                    );
                    Ok(VerdictApplied::Skipped)
                }
                Err(err) => Err(err),
            }
        }
    }
}

/// Warning printed when `--verdict` is skipped because no Lean runtime was found.
fn verdict_skipped_no_lean_message(file: &Path) -> String {
    format!(
        "RustyBends: {} passed --check-only; skipping optional --verdict Lean cross-check (install Lean/elan or set BEND_VERDICT=require in CI).",
        file.display()
    )
}

/// Whether `file` needs `--verdict`: it is `LAWS.bend`, declares a `law`, or proves
/// an equality lemma.
fn file_has_laws(file: &Path, text: &str) -> bool {
    let is_laws_file = file
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.eq_ignore_ascii_case("LAWS.bend"))
        .unwrap_or(false);
    is_laws_file || !lock::extract_laws_from_source(text).is_empty() || has_equality_lemma(text)
}

/// Structured parts of a failed `bend` run on `file`: the file, and the law or def
/// Bend names in its `Location:` line.
fn note_checker_error(file: &Path, text: &str, err: &str) {
    let Some(code) = diagnostics::code_of(err) else {
        return;
    };
    let mut detail = Diagnostic::detail(code).with_file(file);
    if let Some(failed) = law_test::extract_failed_def_name(err) {
        detail = if lock::extract_laws_from_source(text)
            .iter()
            .any(|l| l.name == failed)
        {
            detail.with_law(&failed)
        } else {
            detail.with_function(&failed)
        };
    }
    diagnostics::note_error(detail);
}

/// One `E_LAW_FALSE` detail per counterexample, in the order
/// [`law_test::format_counterexample_diagnosis`] prints them.
fn note_counterexamples(outcomes: &[law_test::LawEvalOutcome]) {
    for outcome in outcomes {
        if let law_test::LawEvalOutcome::Counterexample(ce) = outcome {
            diagnostics::note_error(
                Diagnostic::detail("E_LAW_FALSE")
                    .with_law(&ce.law_name)
                    .with_counterexample(diagnostics::CounterexampleInfo {
                        binds: ce.bindings.clone(),
                        lhs: ce.lhs_val.clone(),
                        rhs: ce.rhs_val.clone(),
                        lhs_expr: ce.lhs_display.clone(),
                        rhs_expr: ce.rhs_display.clone(),
                    }),
            );
        }
    }
}

fn has_verdict_runtime() -> bool {
    if env::var("BENDTT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .is_some()
    {
        return true;
    }
    if let Ok(home) = env::var("HOME") {
        let elan_lean = PathBuf::from(home).join(".elan").join("bin").join("lean");
        if elan_lean.exists() {
            return true;
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            if dir.join("lean").exists() || dir.join("lean.exe").exists() {
                return true;
            }
        }
    }
    false
}

pub fn is_missing_lean_error(err: &str) -> bool {
    err.contains("BendTT infrastructure")
        || err.contains("Executable not found in $PATH: \"lean\"")
        || err.contains("--verdict needs Lean")
}

fn run_bend_step(bend_bin: &str, flag: &str, file: &Path) -> Result<(), String> {
    let mut cmd = Command::new(bend_bin);
    cmd.arg(file).arg(flag);

    // Ensure ~/.elan/bin is visible to child 'bend --verdict' processes even under non-interactive Cargo shells.
    if let Ok(home) = env::var("HOME") {
        let elan_bin = PathBuf::from(home).join(".elan").join("bin");
        if elan_bin.is_dir() {
            let current_path = env::var_os("PATH").unwrap_or_default();
            let mut dirs: Vec<PathBuf> = vec![elan_bin];
            dirs.extend(env::split_paths(&current_path));
            if let Ok(joined) = env::join_paths(dirs) {
                cmd.env("PATH", joined);
            }
        }
    }

    let output = cmd.output().map_err(|e| {
        format!(
            "[E_BEND_MISSING] Failed to run '{bend_bin} {} {flag}': {e}\nHint: Install Bend 2 (~/.bend/bin) or set BEND_BIN=/path/to/bend",
            file.display()
        )
    })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!(
            "[E_BEND_CHECK_FAILED] '{bend_bin} {} {flag}' failed:\n{stdout}{stderr}",
            file.display()
        ));
    }
    check_bend_verdict_text(bend_bin, flag, file, &stdout, &stderr)
}

/// Bend's verdict line, printed on stdout when every def outside Base checks.
const BEND_PASS: &str = "ALL PROOFS CHECK";
/// Bend's verdict line on failure (printed on stderr).
const BEND_FAIL: &str = "SOME PROOFS FAIL";

/// Accepts a successful `bend --check-only` / `--verdict` run only when its output
/// carries the passing verdict line and no failing one, so a zero exit status alone
/// (a wrapper script, a changed CLI) never counts as a proof.
fn check_bend_verdict_text(
    bend_bin: &str,
    flag: &str,
    file: &Path,
    stdout: &str,
    stderr: &str,
) -> Result<(), String> {
    let has_line = |text: &str, line: &str| text.lines().any(|l| l.trim() == line);
    if has_line(stdout, BEND_FAIL) || has_line(stderr, BEND_FAIL) {
        return Err(format!(
            "[E_BEND_CHECK_FAILED] '{bend_bin} {} {flag}' reported '{BEND_FAIL}' despite exiting 0:\n{stdout}{stderr}",
            file.display()
        ));
    }
    if !has_line(stdout, BEND_PASS) {
        return Err(format!(
            "[E_BEND_NO_VERDICT] '{bend_bin} {} {flag}' exited 0 but did not print '{BEND_PASS}':\n{stdout}{stderr}\nHint: point BEND_BIN at a real Bend 2 binary and keep BEND_CHECK_FLAG / BEND_VERDICT_FLAG at --check-only / --verdict.",
            file.display()
        ));
    }
    Ok(())
}

/// One definition in `verified/` that Bend takes on trust instead of checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncheckedDef {
    pub name: String,
    pub line: usize,
    pub kind: &'static str,
}

/// Finds `@unsafe` defs, `def f?(..)` (Bend's shorthand for `@unsafe`), and foreign
/// defs whose body is `import "file.c"` / `import "file.js"`. Bend reads only the
/// type of these, never their code, so they cannot back a verified build.
pub fn find_unchecked_defs(source: &str) -> Vec<UncheckedDef> {
    let lines: Vec<&str> = source.lines().collect();
    let mut found = Vec::new();
    let def_name = |rest: &str| -> String {
        rest.trim_start()
            .split(|c: char| c == '(' || c == ':' || c == '?' || c.is_whitespace())
            .next()
            .unwrap_or("")
            .to_string()
    };
    let mut pending_unsafe: Option<usize> = None;
    for (idx, raw) in lines.iter().enumerate() {
        let code = emit::strip_comment(raw);
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        let at_top = !raw.starts_with([' ', '\t']);
        if !at_top {
            continue;
        }
        let mut rest = trimmed;
        let mut unsafe_line = pending_unsafe.take();
        if let Some(after) = rest.strip_prefix('@') {
            let after = after.trim_start();
            if let Some(tail) = after.strip_prefix("unsafe") {
                if tail.is_empty() || tail.starts_with(char::is_whitespace) {
                    unsafe_line = Some(idx + 1);
                    rest = tail.trim_start();
                    if rest.is_empty() {
                        pending_unsafe = unsafe_line;
                        continue;
                    }
                }
            }
        }
        let Some(after_def) = rest.strip_prefix("def") else {
            continue;
        };
        if !after_def.starts_with(char::is_whitespace) {
            continue;
        }
        let name = def_name(after_def);
        if let Some(line) = unsafe_line {
            found.push(UncheckedDef {
                name: name.clone(),
                line,
                kind: "@unsafe",
            });
            continue;
        }
        let head = after_def.trim_start();
        if head[name.len()..].trim_start().starts_with('?') {
            found.push(UncheckedDef {
                name,
                line: idx + 1,
                kind: "unsafe '?' def",
            });
            continue;
        }
        // Foreign body: the first code after the header's ':' is `import "..."`.
        let mut depth = 0i32;
        let mut header_end: Option<(usize, usize)> = None;
        'scan: for (li, l) in lines.iter().enumerate().skip(idx) {
            for (bi, ch) in emit::strip_comment(l).char_indices() {
                match ch {
                    '(' | '[' | '{' => depth += 1,
                    ')' | ']' | '}' => depth -= 1,
                    ':' if depth == 0 => {
                        header_end = Some((li, bi + 1));
                        break 'scan;
                    }
                    _ => {}
                }
            }
        }
        let Some((hl, hc)) = header_end else {
            continue;
        };
        let after_header = emit::strip_comment(lines[hl])[hc..].trim();
        let body_start = if after_header.is_empty() {
            lines
                .iter()
                .skip(hl + 1)
                .map(|l| emit::strip_comment(l).trim())
                .find(|l| !l.is_empty())
                .unwrap_or("")
        } else {
            after_header
        };
        if body_start.starts_with("import \"") || body_start.starts_with("import\"") {
            found.push(UncheckedDef {
                name,
                line: idx + 1,
                kind: "foreign",
            });
        }
    }
    found
}

/// True when `source` holds a def that proves an equality (`-> {lhs == rhs : T}`):
/// a lemma that `--verdict` must cross-check even if the file declares no `law`.
pub fn has_equality_lemma(source: &str) -> bool {
    let lines: Vec<&str> = source.lines().collect();
    for (idx, raw) in lines.iter().enumerate() {
        if !raw.starts_with("def ") {
            continue;
        }
        let mut header = String::new();
        for l in lines.iter().skip(idx).take(8) {
            header.push_str(emit::strip_comment(l));
            header.push(' ');
            if l.trim_end().ends_with(':') && header.contains("->") {
                break;
            }
        }
        if let Some((_, ret)) = header.split_once("->") {
            let ret = ret.trim_start();
            if ret.starts_with('{') && ret.contains("==") {
                return true;
            }
        }
    }
    false
}

/// Locates `def <name>` in `files`: returns `(file index, header line, end line exclusive)`.
fn locate_def(name: &str, files: &[(&Path, &str)]) -> Option<(usize, usize, usize)> {
    for (fi, (_, text)) in files.iter().enumerate() {
        let lines: Vec<&str> = text.lines().collect();
        for (li, raw) in lines.iter().enumerate() {
            let Some(rest) = raw.strip_prefix("def ") else {
                continue;
            };
            let def_name = rest
                .trim_start()
                .split(|c: char| c == '(' || c == ':' || c.is_whitespace())
                .next()
                .unwrap_or("");
            if def_name != name {
                continue;
            }
            let mut end = li + 1;
            while end < lines.len() {
                let trimmed = emit::strip_comment(lines[end]).trim();
                if !trimmed.is_empty() && emit::is_top_level_start(lines[end], trimmed) {
                    break;
                }
                end += 1;
            }
            return Some((fi, li, end));
        }
    }
    None
}

/// Number of places in `line` where the Bend source of a checked-growth `op` appears.
/// `line` has its comment stripped and import aliases resolved.
fn op_occurrences(line: &str, op: &str) -> usize {
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
    let count_calls = |callee: &str| {
        let needle = format!("{callee}(");
        line.match_indices(&needle)
            .filter(|(i, _)| *i == 0 || !is_ident(line.as_bytes()[*i - 1]))
            .count()
    };
    match op {
        "Nat.add" => {
            let bytes = line.as_bytes();
            // Successor literals in expressions: `1n+x`.
            let succ_lit = (1..bytes.len()).filter(|&i| is_succ_plus(bytes, i)).count();
            count_calls("Nat.add") + nat_infix_count(line, b'+') + succ_lit
        }
        "Nat.mul" => count_calls("Nat.mul") + nat_infix_count(line, b'*'),
        "Nat.succ" => count_calls("Nat.succ"),
        other => other.strip_prefix("call ").map(count_calls).unwrap_or(0),
    }
}

/// `bytes[i]` is the `+` of a successor literal such as `1n+x`.
fn is_succ_plus(bytes: &[u8], i: usize) -> bool {
    bytes[i] == b'+' && i >= 2 && bytes[i - 1] == b'n' && bytes[i - 2].is_ascii_digit()
}

/// Counts infix `op` (`+` or `*`) inside annotated groups `( .. : Nat)`, with or without
/// spaces around the operator. Fixed-width groups such as `(a + b : U32)` wrap instead
/// of panicking and are not counted.
fn nat_infix_count(line: &str, op: u8) -> usize {
    let bytes = line.as_bytes();
    let mut count = 0;
    for i in 0..bytes.len() {
        if bytes[i] != op
            || (op == b'+' && is_succ_plus(bytes, i))
            || bytes.get(i + 1) == Some(&op)
            || (i > 0 && bytes[i - 1] == op)
        {
            continue;
        }
        // Enclosing '(' .. ')' of this operator.
        let mut depth = 0i32;
        let mut open = None;
        for j in (0..i).rev() {
            match bytes[j] {
                b')' | b']' | b'}' => depth += 1,
                b'(' | b'[' | b'{' if depth > 0 => depth -= 1,
                b'(' => {
                    open = Some(j);
                    break;
                }
                b'[' | b'{' => break,
                _ => {}
            }
        }
        let Some(open) = open else {
            continue;
        };
        let mut depth = 0i32;
        let mut close = None;
        for (j, &c) in bytes.iter().enumerate().skip(i + 1) {
            match c {
                b'(' | b'[' | b'{' => depth += 1,
                b')' if depth == 0 => {
                    close = Some(j);
                    break;
                }
                b')' | b']' | b'}' => depth -= 1,
                _ => {}
            }
        }
        let Some(close) = close else {
            continue;
        };
        let inner = &line[open + 1..close];
        let mut depth = 0i32;
        let mut colon = None;
        for (j, c) in inner.char_indices() {
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                ':' if depth == 0 => colon = Some(j),
                _ => {}
            }
        }
        if colon.is_some_and(|c| inner[c + 1..].trim() == "Nat") {
            count += 1;
        }
    }
    count
}

/// The part of a body line that holds expressions: the arm body of `case PAT: expr`
/// (the pattern holds `1n+p` binders, not additions), the scrutinee of `match e:`,
/// or the whole line.
fn expression_part(code: &str) -> &str {
    let t = code.trim_start();
    if let Some(rest) = t.strip_prefix("case ") {
        let mut depth = 0i32;
        for (j, c) in rest.char_indices() {
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                ':' if depth == 0 => return &rest[j + 1..],
                _ => {}
            }
        }
        return "";
    }
    t
}

/// Formats checked-growth panic sites as `RustyBends panic [function]: op at file:line`, plus a
/// one-line summary. Source lines are matched by op kind in source order; an op that cannot
/// be matched to a body line is reported at the `def` header line.
pub fn format_panic_sites(sites: &[emit::PanicSite], files: &[(&Path, &str)]) -> Vec<String> {
    use std::collections::BTreeMap;
    let mut grouped: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for site in sites {
        *grouped
            .entry((site.function.as_str(), site.op.as_str()))
            .or_default() += 1;
    }

    let mut located: Vec<(String, usize, String, String)> = Vec::new();
    for ((function, op), count) in grouped {
        let Some((fi, header, end)) = locate_def(function, files) else {
            for _ in 0..count {
                located.push((String::from("?"), 0, function.to_string(), op.to_string()));
            }
            continue;
        };
        let path = files[fi].0.display().to_string();
        // Alias resolution keeps one output line per input line, so line numbers hold.
        let resolved = emit::resolve_import_aliases(files[fi].1);
        let lines: Vec<&str> = resolved.lines().collect();
        let mut candidates = Vec::new();
        for (li, raw) in lines.iter().enumerate().take(end).skip(header + 1) {
            let code = expression_part(emit::strip_comment(raw));
            for _ in 0..op_occurrences(code, op) {
                candidates.push(li + 1);
            }
        }
        for k in 0..count {
            let line_no = candidates.get(k).copied().unwrap_or(header + 1);
            located.push((path.clone(), line_no, function.to_string(), op.to_string()));
        }
    }
    located.sort();

    let functions: std::collections::BTreeSet<&str> =
        sites.iter().map(|s| s.function.as_str()).collect();
    let mut out: Vec<String> = located
        .iter()
        .map(|(path, line, function, op)| {
            format!("RustyBends panic [{function}]: {op} at {path}:{line}")
        })
        .collect();
    if sites.is_empty() {
        out.push("RustyBends panics: no checked-growth panic sites in emitted Rust".to_string());
    } else {
        out.push(format!(
            "RustyBends panics: {} checked-growth panic site(s) in {} function(s); mark a def '# {}' to return Option (None on overflow) instead of panicking",
            sites.len(),
            functions.len(),
            emit::TOTAL_MARKER
        ));
    }
    out
}

pub fn collect_bend_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            collect_bend_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("bend") {
            out.push(path);
        }
    }
    Ok(())
}

/// Rejects `import` lines in `file` that read anything outside `verified_dir`: a
/// `../` path, an absolute path, a symlink out, or a BendHub (`0x<hash>/`,
/// `name@version/`) import. Only `import Base` and `.bend` files under
/// `verified_dir` are allowed, so `rusty-bends.lock`, `bend --check-only`, and the
/// emitted Rust all see the same code.
pub fn check_import_paths(file: &Path, text: &str, verified_dir: &Path) -> Result<(), String> {
    let root = fs::canonicalize(verified_dir).map_err(|e| {
        format!(
            "[E_NO_VERIFIED_DIR] Cannot resolve '{}': {e}",
            verified_dir.display()
        )
    })?;
    let base_dir = file.parent().unwrap_or(Path::new("."));
    for (idx, raw) in text.lines().enumerate() {
        if raw.starts_with([' ', '\t']) {
            continue;
        }
        let code = emit::strip_comment(raw).trim();
        let Some(rest) = code.strip_prefix("import") else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let target = rest.split_whitespace().next().unwrap_or("");
        if target == "Base" {
            continue;
        }
        let fail = |why: &str| {
            diagnostics::note_error(
                Diagnostic::detail("E_IMPORT_OUTSIDE_VERIFIED")
                    .with_file(file)
                    .with_line(idx + 1),
            );
            Err(format!(
                "[E_IMPORT_OUTSIDE_VERIFIED] {}:{}: 'import {target}' {why}.\nHint: copy the file into '{}' and import it by a path inside that directory.",
                file.display(),
                idx + 1,
                verified_dir.display()
            ))
        };
        if !target.ends_with(".bend") {
            return fail("is not a .bend file under the verified directory");
        }
        let resolved = match fs::canonicalize(base_dir.join(target)) {
            Ok(p) => p,
            Err(_) => return fail("does not name an existing file"),
        };
        if !resolved.starts_with(&root) {
            return fail("resolves outside the verified directory");
        }
    }
    Ok(())
}

/// Records each top-level `def`, `type`, and `law` name of `file`, failing with
/// `[E_NAME_COLLISION]` when another file already declared the same name. Bend gives
/// every file its own namespace, but RustyBends emits one flat Rust module, so a
/// repeated name would silently replace (or, for a law, erase) the other one. A law
/// and its proof def share a name only within one file.
fn record_top_level_names(
    file: &Path,
    text: &str,
    seen: &mut std::collections::BTreeMap<String, (&'static str, PathBuf)>,
) -> Result<(), String> {
    let mut own: std::collections::BTreeMap<String, &'static str> =
        std::collections::BTreeMap::new();
    for raw in text.lines() {
        if raw.starts_with([' ', '\t']) {
            continue;
        }
        let code = emit::strip_comment(raw).trim();
        let (kind, rest) = if let Some(r) = code.strip_prefix("def") {
            ("def", r)
        } else if let Some(r) = code.strip_prefix("type") {
            ("type", r)
        } else if let Some(r) = code.strip_prefix("law") {
            ("law", r)
        } else {
            continue;
        };
        if !rest.starts_with(char::is_whitespace) {
            continue;
        }
        let name = rest
            .trim_start()
            .split(|c: char| c == '(' || c == ':' || c == '<' || c == '?' || c.is_whitespace())
            .next()
            .unwrap_or("");
        if !name.is_empty() {
            own.entry(name.to_string()).or_insert(kind);
        }
    }
    for (name, kind) in own {
        if let Some((other_kind, other_file)) = seen.get(&name) {
            diagnostics::note_error(Diagnostic::detail("E_NAME_COLLISION").with_file(file));
            return Err(format!(
                "[E_NAME_COLLISION] '{name}' is declared in both {} ({other_kind}) and {} ({kind}).\nHint: RustyBends emits all of verified/ into one Rust module; rename one of them.",
                other_file.display(),
                file.display()
            ));
        }
        seen.insert(name, (kind, file.to_path_buf()));
    }
    Ok(())
}

/// `cargo:rerun-if-changed` lines for `verified_dir`, each subdirectory under it
/// (so added or removed files are noticed), and every collected `.bend` file.
fn rerun_if_changed_lines(verified_dir: &Path, bend_files: &[PathBuf]) -> Vec<String> {
    let mut dirs = std::collections::BTreeSet::new();
    for file in bend_files {
        let mut dir = file.parent();
        while let Some(d) = dir {
            if !d.starts_with(verified_dir) || d == verified_dir {
                break;
            }
            dirs.insert(d.to_path_buf());
            dir = d.parent();
        }
    }
    let mut lines = vec![format!("cargo:rerun-if-changed={}", verified_dir.display())];
    lines.extend(
        dirs.iter()
            .map(|d| format!("cargo:rerun-if-changed={}", d.display())),
    );
    lines.extend(
        bend_files
            .iter()
            .map(|f| format!("cargo:rerun-if-changed={}", f.display())),
    );
    lines
}

/// A cached `verified.rs` is reusable only if it exists and is not the blocked
/// `compile_error!` file a failed build leaves behind.
fn verified_rs_is_usable(path: &Path) -> bool {
    fs::read_to_string(path).is_ok_and(|text| text != BLOCKED_VERIFIED_RS)
}

fn hash_files(files: &[PathBuf]) -> Result<String, String> {
    let mut buf = b"rb-cache-v2\0".to_vec();
    for f in files {
        buf.extend_from_slice(f.to_string_lossy().as_bytes());
        buf.push(0);
        buf.extend_from_slice(&fs::read(f).map_err(|e| e.to_string())?);
        buf.push(0);
    }
    Ok(lock::fnv1a_hex(&buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_workspace(name: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = env::temp_dir().join(format!("rusty_bends_v1_{name}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("verified")).unwrap();
        fs::create_dir_all(dir.join("out")).unwrap();
        dir
    }

    fn make_cfg(root: &Path) -> Config {
        Config {
            verified_dir: root.join("verified"),
            bend_bin: "bend".to_string(),
            check_flag: "--check-only".to_string(),
            verdict_flag: "--verdict".to_string(),
            verdict_mode: VerdictMode::Auto,
            lock_file: root.join("rusty-bends.lock"),
            pin_file: root.join("bend.pin"),
            pinned_version: None,
            out_dir: root.join("out"),
            allow_lock_update: false,
            lock_update: LockUpdateMode::None,
            emit_rust: true,
            mutate_mode: MutateMode::NewOnly,
            list_laws: false,
            list_panics: false,
            list_coverage: false,
            crate_root: Some(root.to_path_buf()),
            no_cache: false,
            update_requested: false,
            forbid_update: false,
            max_unchecked: UncheckedLimit::Unlimited,
            diagnostics: DiagnosticsMode::Off,
        }
    }

    /// A checkable law and an existential law that needs an `# unchecked:` marker.
    const AREA_SRC: &str = r#"import Base

def area(+w: Nat, +h: Nat) -> Nat:
  Nat.mul(w, h)

# promise: a two by three plot has area six
law fits_area_limit:
  {area(2n, 3n) == 6n : Nat}

# promise: some width reaches area twelve at height three
# unchecked: the witness is proved by Bend, not sampled
law area_reaches_twelve:
  exs w: Nat
  {area(w, 3n) == 12n : Nat}
"#;

    /// A second existential law, added after the lock was sealed.
    const EXTRA_LAW_SRC: &str = r#"
# promise: some width reaches area eight at height two
# unchecked: the witness is proved by Bend, not sampled
law area_reaches_eight:
  exs d: Nat
  {area(d, 2n) == 8n : Nat}
"#;

    #[test]
    fn rerun_directives_cover_the_ci_limit_variables() {
        for var in ["RUSTY_BENDS_FORBID_UPDATE", "RUSTY_BENDS_MAX_UNCHECKED"] {
            assert!(RERUN_ENV_VARS.contains(&var), "{var} missing");
        }
    }

    #[test]
    fn forbid_update_refuses_any_lock_update_and_is_inert_alone() {
        let root = temp_workspace("forbid_update");
        let core = root.join("verified/core.bend");
        fs::write(&core, AREA_SRC).unwrap();

        // Alone, the flag changes nothing.
        let mut cfg = make_cfg(&root);
        cfg.forbid_update = true;
        run_with_checker(&cfg, |_, _| Ok(())).expect("forbid alone passes");
        let sealed = fs::read_to_string(&cfg.lock_file).unwrap();

        // Any requested update fails before writing, whatever its mode.
        fs::write(&core, format!("{AREA_SRC}{EXTRA_LAW_SRC}")).unwrap();
        let requests = [
            (LockUpdateMode::All, true),
            (LockUpdateMode::CommentsOnly, true),
            (
                LockUpdateMode::Named(["area_reaches_eight".to_string()].into()),
                true,
            ),
            // RUSTY_BENDS_UPDATE_LAWS=0 updates nothing, but is still set.
            (LockUpdateMode::None, true),
            // A caller that sets the mode directly without the env var.
            (LockUpdateMode::All, false),
        ];
        for (mode, requested) in requests {
            let mut upd = make_cfg(&root);
            upd.forbid_update = true;
            upd.lock_update = mode.clone();
            upd.update_requested = requested;
            let err = run_with_checker(&upd, |_, _| Ok(())).expect_err("update must be refused");
            assert!(
                err.starts_with("[E_LAW_UPDATE_FORBIDDEN]"),
                "{mode:?}: {err}"
            );
            assert!(err.contains("RUSTY_BENDS_UPDATE_LAWS"), "{err}");
            assert!(err.contains("RUSTY_BENDS_FORBID_UPDATE"), "{err}");
            assert!(err.contains("review"), "{err}");
            assert_eq!(fs::read_to_string(&cfg.lock_file).unwrap(), sealed);
        }

        // The legacy allow_lock_update switch is refused too.
        let mut legacy = make_cfg(&root);
        legacy.forbid_update = true;
        legacy.allow_lock_update = true;
        let err = run_with_checker(&legacy, |_, _| Ok(())).expect_err("legacy update refused");
        assert!(err.contains("E_LAW_UPDATE_FORBIDDEN"), "{err}");

        // Without the flag the same update goes through.
        let mut ok = make_cfg(&root);
        ok.lock_update = LockUpdateMode::Named(["area_reaches_eight".to_string()].into());
        ok.update_requested = true;
        run_with_checker(&ok, |_, _| Ok(())).expect("update allowed without forbid");
        assert!(fs::read_to_string(&cfg.lock_file)
            .unwrap()
            .contains("area_reaches_eight"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn unchecked_limit_counts_only_markers_missing_from_the_lock() {
        let root = temp_workspace("unchecked_limit");
        let core = root.join("verified/core.bend");
        fs::write(&core, AREA_SRC).unwrap();
        let with_limit = |limit: usize| {
            let mut cfg = make_cfg(&root);
            cfg.max_unchecked = UncheckedLimit::Max(limit);
            cfg
        };

        // Before any lock exists, every marker is new.
        let err = run_with_checker(&with_limit(0), |_, _| Ok(())).expect_err("unlocked marker");
        assert!(err.starts_with("[E_UNCHECKED_LIMIT]"), "{err}");
        assert!(err.contains("area_reaches_twelve"), "{err}");

        // Seal the lock; its marker is now grandfathered under a limit of 0.
        run_with_checker(&make_cfg(&root), |_, _| Ok(())).expect("seal");
        assert!(fs::read_to_string(root.join("rusty-bends.lock"))
            .unwrap()
            .contains("# unchecked area_reaches_twelve:"));
        run_with_checker(&with_limit(0), |_, _| Ok(())).expect("grandfathered marker passes");

        // Rewording a recorded marker's reason keeps it grandfathered.
        let reworded = AREA_SRC.replace(
            "# unchecked: the witness is proved by Bend, not sampled",
            "# unchecked: Bend proves the witness; sampling cannot find it",
        );
        fs::write(&core, &reworded).unwrap();
        run_with_checker(&with_limit(0), |_, _| Ok(())).expect("reworded marker passes");

        // One new law with a marker: limit 0 fails and names it at file:line, limit 1 passes.
        let grown = format!("{reworded}{EXTRA_LAW_SRC}");
        fs::write(&core, &grown).unwrap();
        let marker_line = grown
            .lines()
            .enumerate()
            .filter(|(_, l)| l.starts_with("# unchecked:"))
            .map(|(i, _)| i + 1)
            .last()
            .unwrap();
        let err = run_with_checker(&with_limit(0), |_, _| Ok(())).expect_err("new marker fails");
        assert!(err.starts_with("[E_UNCHECKED_LIMIT] 1 new"), "{err}");
        assert!(err.contains("RUSTY_BENDS_MAX_UNCHECKED=0"), "{err}");
        assert!(
            err.contains(&format!(
                "area_reaches_eight at {}:{marker_line}",
                core.display()
            )),
            "{err}"
        );
        assert!(!err.contains("area_reaches_twelve"), "grandfathered: {err}");
        run_with_checker(&with_limit(1), |_, _| Ok(())).expect("one new marker within limit");

        // Requesting a lock update in the same build does not launder the marker: the
        // count is taken against the lock on disk, before anything is written.
        let mut laundering = with_limit(0);
        laundering.allow_lock_update = true;
        let err = run_with_checker(&laundering, |_, _| Ok(())).expect_err("no laundering");
        assert!(err.contains("area_reaches_eight"), "{err}");
        assert!(!fs::read_to_string(root.join("rusty-bends.lock"))
            .unwrap()
            .contains("area_reaches_eight"));

        // A locked law that gains a marker counts as new.
        let gained = grown.replace(
            "# promise: a two by three plot has area six\n",
            "# promise: a two by three plot has area six\n# unchecked: added later\n",
        );
        fs::write(&core, &gained).unwrap();
        let err = run_with_checker(&with_limit(1), |_, _| Ok(())).expect_err("gained marker");
        assert!(err.starts_with("[E_UNCHECKED_LIMIT] 2 new"), "{err}");
        assert!(err.contains("fits_area_limit at"), "{err}");
        assert!(err.contains("area_reaches_eight at"), "{err}");

        // An unparsable limit applies no limit.
        let mut invalid = make_cfg(&root);
        invalid.max_unchecked = UncheckedLimit::parse(Some("none"));
        run_with_checker(&invalid, |_, _| Ok(())).expect("unparsable limit is no limit");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn diagnostics_json_records_ci_limit_errors_and_invalid_limit_warning() {
        let root = temp_workspace("diag_ci_limits");
        fs::write(root.join("verified/core.bend"), AREA_SRC).unwrap();

        let mut invalid = make_cfg(&root);
        invalid.diagnostics = DiagnosticsMode::Json;
        invalid.max_unchecked = UncheckedLimit::parse(Some("two"));
        // Twice: the second run is a cache hit and must still record the warning.
        for _ in 0..2 {
            run_with_checker(&invalid, |_, _| Ok(())).expect("an invalid limit is no limit");
            let warned = read_diagnostics(&invalid)
                .iter()
                .filter(|r| field(r, "code") == Some(diagnostics::W_UNCHECKED_LIMIT_INVALID))
                .inspect(|r| assert_eq!(field(r, "severity"), Some("warning")))
                .count();
            assert_eq!(warned, 1);
        }

        let mut forbidden = make_cfg(&root);
        forbidden.diagnostics = DiagnosticsMode::Json;
        forbidden.forbid_update = true;
        forbidden.update_requested = true;
        run_with_checker(&forbidden, |_, _| Ok(())).expect_err("update is forbidden");
        let records = read_diagnostics(&forbidden);
        assert_eq!(records.len(), 1, "{records:?}");
        assert_eq!(field(&records[0], "code"), Some("E_LAW_UPDATE_FORBIDDEN"));

        // A fresh workspace: the marker is not in any lock yet.
        let limit_root = temp_workspace("diag_unchecked_limit");
        fs::write(limit_root.join("verified/core.bend"), AREA_SRC).unwrap();
        let mut limited = make_cfg(&limit_root);
        limited.diagnostics = DiagnosticsMode::Json;
        limited.max_unchecked = UncheckedLimit::Max(0);
        run_with_checker(&limited, |_, _| Ok(())).expect_err("one new marker exceeds 0");
        let records = read_diagnostics(&limited);
        assert_eq!(records.len(), 1, "{records:?}");
        assert_eq!(field(&records[0], "code"), Some("E_UNCHECKED_LIMIT"));
        assert!(field(&records[0], "message")
            .unwrap()
            .contains("RUSTY_BENDS_MAX_UNCHECKED=0"));

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&limit_root);
    }

    #[test]
    fn unchecked_limit_parses_and_warns_on_garbage() {
        assert_eq!(UncheckedLimit::parse(None), UncheckedLimit::Unlimited);
        assert_eq!(UncheckedLimit::parse(Some("  ")), UncheckedLimit::Unlimited);
        assert_eq!(UncheckedLimit::parse(Some(" 0 ")), UncheckedLimit::Max(0));
        assert_eq!(UncheckedLimit::parse(Some("3")), UncheckedLimit::Max(3));
        for raw in ["-1", "two", "1.5"] {
            let limit = UncheckedLimit::parse(Some(raw));
            assert_eq!(limit, UncheckedLimit::Invalid(raw.to_string()));
            let warning = unchecked_limit_warning(&limit).expect("warns");
            assert!(warning.contains(&format!("RUSTY_BENDS_MAX_UNCHECKED='{raw}'")));
            assert!(warning.contains("no limit"), "{warning}");
        }
        assert!(unchecked_limit_warning(&UncheckedLimit::Max(0)).is_none());
        assert!(unchecked_limit_warning(&UncheckedLimit::Unlimited).is_none());
    }

    #[test]
    fn tightening_the_unchecked_limit_misses_the_cache() {
        let root = temp_workspace("unchecked_limit_cache");
        let core = root.join("verified/core.bend");
        fs::write(&core, AREA_SRC).unwrap();
        run_with_checker(&make_cfg(&root), |_, _| Ok(())).expect("seal");

        // The locked, checkable law gains a marker: still a locked law, so the
        // source-hash cache can serve the next build.
        fs::write(
            &core,
            AREA_SRC.replace(
                "# promise: a two by three plot has area six\n",
                "# promise: a two by three plot has area six\n# unchecked: added later\n",
            ),
        )
        .unwrap();
        let mut calls = 0usize;
        run_with_checker(&make_cfg(&root), |_, _| {
            calls += 1;
            Ok(())
        })
        .expect("no limit passes");
        assert_eq!(calls, 1);

        let mut loose = make_cfg(&root);
        loose.max_unchecked = UncheckedLimit::Max(1);
        run_with_checker(&loose, |_, _| {
            calls += 1;
            Ok(())
        })
        .expect("within limit");
        assert_eq!(calls, 1, "a limit that is met keeps the cache hit");

        let mut strict = make_cfg(&root);
        strict.max_unchecked = UncheckedLimit::Max(0);
        let err = run_with_checker(&strict, |_, _| {
            calls += 1;
            Ok(())
        })
        .expect_err("a cached pass must not outlive a tighter limit");
        assert!(err.contains("E_UNCHECKED_LIMIT"), "{err}");
        assert!(err.contains("fits_area_limit"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    const FALSE_LAW_SRC: &str = r#"import Base

def double(+n: Nat) -> Nat:
  Nat.add(n, 1n)

# promise: doubling a number adds it to itself
law double_is_sum:
  for +n: Nat
  {double(n) == Nat.add(n, n) : Nat}

def double_is_sum(n):
  {==}
"#;

    const FALSE_LAW_BEND_ERR: &str = "[E_BEND_CHECK_FAILED] 'bend verified/core.bend --check-only' failed:\n\u{2717} double_is_sum\nLocation: double_is_sum\n\"mismatch\"\tC:\\x\n";

    fn read_diagnostics(cfg: &Config) -> Vec<diagnostics::json_test::Json> {
        let text = fs::read_to_string(cfg.out_dir.join(diagnostics::DIAGNOSTICS_FILE))
            .expect("diagnostics file written");
        text.lines()
            .map(|line| {
                diagnostics::json_test::parse(line)
                    .unwrap_or_else(|e| panic!("invalid JSON line ({e}): {line}"))
            })
            .collect()
    }

    fn field<'a>(record: &'a diagnostics::json_test::Json, key: &str) -> Option<&'a str> {
        record.get(key).and_then(|v| v.str())
    }

    #[test]
    fn diagnostics_json_reports_false_law_with_counterexample() {
        use diagnostics::json_test::Json;
        let root = temp_workspace("diag_false_law");
        fs::write(root.join("verified/core.bend"), FALSE_LAW_SRC).unwrap();
        let mut cfg = make_cfg(&root);
        cfg.diagnostics = DiagnosticsMode::Json;

        let err = run_with_checker(&cfg, |_, _| Err(FALSE_LAW_BEND_ERR.to_string()))
            .expect_err("false law must fail");
        assert!(
            err.starts_with("[E_LAW_FALSE] law double_is_sum is FALSE"),
            "{err}"
        );

        let records = read_diagnostics(&cfg);
        assert_eq!(records.len(), 2, "{records:?}");
        let law_false = &records[0];
        assert_eq!(law_false.get("version"), Some(&Json::Num(1.0)));
        assert_eq!(field(law_false, "severity"), Some("error"));
        assert_eq!(field(law_false, "code"), Some("E_LAW_FALSE"));
        assert_eq!(field(law_false, "law"), Some("double_is_sum"));
        assert_eq!(field(law_false, "file"), Some("verified/core.bend"));
        assert_eq!(law_false.get("line"), Some(&Json::Num(7.0)));
        let message = field(law_false, "message").unwrap();
        assert!(err.starts_with(message), "message must be the printed text");
        assert!(message.contains("\n  lhs double("), "{message}");

        let ce = law_false.get("counterexample").expect("counterexample");
        let Some(Json::Arr(binds)) = ce.get("binds") else {
            panic!("binds: {ce:?}");
        };
        assert_eq!(binds.len(), 1, "{binds:?}");
        assert_eq!(field(&binds[0], "name"), Some("n"));
        let n: u64 = field(&binds[0], "value").unwrap().parse().unwrap();
        let (lhs, rhs) = (field(ce, "lhs").unwrap(), field(ce, "rhs").unwrap());
        assert_eq!(lhs, (n + 1).to_string());
        assert_eq!(rhs, (n + n).to_string());
        assert!(field(ce, "lhs_expr").unwrap().starts_with("double("));
        assert!(field(ce, "rhs_expr").unwrap().starts_with("Nat.add("));

        // The Bend error itself, with its quote, tab, backslash and non-ASCII intact.
        let bend = &records[1];
        assert_eq!(field(bend, "code"), Some("E_BEND_CHECK_FAILED"));
        assert_eq!(field(bend, "law"), Some("double_is_sum"));
        assert_eq!(field(bend, "file"), Some("verified/core.bend"));
        assert_eq!(field(bend, "message"), Some(FALSE_LAW_BEND_ERR.trim_end()));
        // The printed text adds `explain:` lines after the blocks; JSON messages omit them.
        assert!(err.contains(FALSE_LAW_BEND_ERR.trim_end()), "{err}");
        assert!(err.ends_with("--explain E_BEND_CHECK_FAILED"), "{err}");

        // With diagnostics off the error text is identical and no file is written.
        let off_root = temp_workspace("diag_false_law_off");
        fs::write(off_root.join("verified/core.bend"), FALSE_LAW_SRC).unwrap();
        let off_cfg = make_cfg(&off_root);
        let off_err = run_with_checker(&off_cfg, |_, _| Err(FALSE_LAW_BEND_ERR.to_string()))
            .expect_err("false law must fail");
        assert_eq!(
            off_err,
            err.replace(&*root.to_string_lossy(), &off_root.to_string_lossy())
        );
        assert!(!off_cfg.out_dir.join(diagnostics::DIAGNOSTICS_FILE).exists());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&off_root);
    }

    #[test]
    fn diagnostics_json_is_empty_on_clean_build_and_never_stale() {
        let root = temp_workspace("diag_clean");
        let core = root.join("verified/core.bend");
        let good = "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: inc(2n) returns 3n\nlaw inc_two:\n  inc(2n) == 3n\n\nproof inc_two:\n  refl\n";
        fs::write(&core, good).unwrap();
        let mut cfg = make_cfg(&root);
        cfg.diagnostics = DiagnosticsMode::Json;
        // Without Lean, Auto would rightly record W_VERDICT_SKIPPED; keep this build warning-free.
        cfg.verdict_mode = VerdictMode::Off;
        let diag_file = cfg.out_dir.join(diagnostics::DIAGNOSTICS_FILE);

        run_with_checker(&cfg, |_, _| Ok(())).expect("clean build");
        assert_eq!(fs::read_to_string(&diag_file).unwrap(), "");

        // A failure fills the file; the next clean (cached-hash) build empties it again.
        fs::write(
            &core,
            good.replace("refl\n", "refl\n\ndef bad?(n: Nat) -> Nat:\n  n\n"),
        )
        .unwrap();
        run_with_checker(&cfg, |_, _| Ok(())).expect_err("unchecked def fails");
        let records = read_diagnostics(&cfg);
        assert_eq!(records.len(), 1, "{records:?}");
        assert_eq!(field(&records[0], "code"), Some("E_UNCHECKED_DEF"));
        assert_eq!(field(&records[0], "function"), Some("bad"));
        assert_eq!(field(&records[0], "file"), Some("verified/core.bend"));
        assert_eq!(
            records[0].get("line"),
            Some(&diagnostics::json_test::Json::Num(11.0))
        );

        fs::write(&core, good).unwrap();
        run_with_checker(&cfg, |_, _| Ok(())).expect("clean again");
        assert_eq!(fs::read_to_string(&diag_file).unwrap(), "");
        let mut calls = 0;
        run_with_checker(&cfg, |_, _| {
            calls += 1;
            Ok(())
        })
        .expect("cache hit");
        assert_eq!(calls, 0, "expected a cache hit");
        assert_eq!(fs::read_to_string(&diag_file).unwrap(), "");

        // Env unset (mode off): nothing is written, and an old file is left alone.
        let off_root = temp_workspace("diag_clean_off");
        fs::write(off_root.join("verified/core.bend"), good).unwrap();
        let off_cfg = make_cfg(&off_root);
        run_with_checker(&off_cfg, |_, _| Ok(())).expect("clean build");
        assert!(!off_cfg.out_dir.join(diagnostics::DIAGNOSTICS_FILE).exists());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&off_root);
    }

    #[test]
    fn diagnostics_json_records_warnings_including_on_cache_hits() {
        let root = temp_workspace("diag_warnings");
        let core = root.join("verified/core.bend");
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: inc(2n) returns 3n\nlaw inc_two:\n  inc(2n) == 3n\n\nproof inc_two:\n  refl\n",
        )
        .unwrap();
        let mut cfg = make_cfg(&root);
        run_with_checker(&cfg, |_, _| Ok(())).expect("seal the law");
        // Drop the promise of the now-locked law: a warning, not an error.
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\nlaw inc_two:\n  inc(2n) == 3n\n\nproof inc_two:\n  refl\n",
        )
        .unwrap();
        cfg.diagnostics = DiagnosticsMode::Json;
        cfg.verdict_mode = VerdictMode::Auto;
        let mut calls = 0;
        for _ in 0..2 {
            run_pipeline(&cfg, Some("bend 2.0.40"), false, |_, _| {
                calls += 1;
                Ok(VerdictApplied::Skipped)
            })
            .expect("warnings do not fail the build");
        }
        assert_eq!(calls, 1, "second run must hit the cache");
        let records = read_diagnostics(&cfg);
        let codes: Vec<_> = records.iter().map(|r| field(r, "code")).collect();
        assert_eq!(
            codes,
            vec![
                Some(diagnostics::W_LAW_PROMISE_REMOVED),
                Some(diagnostics::W_VERDICT_SKIPPED)
            ],
            "{records:?}"
        );
        assert_eq!(field(&records[0], "severity"), Some("warning"));
        assert_eq!(field(&records[0], "law"), Some("inc_two"));
        assert_eq!(field(&records[0], "file"), Some("verified/core.bend"));
        assert_eq!(
            records[0].get("line"),
            Some(&diagnostics::json_test::Json::Num(4.0))
        );
        assert!(field(&records[0], "message")
            .unwrap()
            .starts_with("RustyBends [law inc_two]: promise removed"));
        assert_eq!(field(&records[1], "file"), Some("verified/core.bend"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verify_and_emit_generates_adt_rust_and_caches() {
        let root = temp_workspace("emit_adt_cache");
        fs::write(
            root.join("verified/core.bend"),
            "type Status:\n  Open\n  Closed\n\ndef close(+s: Status) -> Status:\n  match s:\n    case Status.Open => Status.Closed\n    case Status.Closed => Status.Closed\n\n# promise: closing any status yields Closed\nlaw close_always_closed(for +s: Status):\n  close(s) == Status.Closed\n\nproof close_always_closed:\n  match s:\n    case Status.Open => refl\n    case Status.Closed => refl\n",
        )
        .unwrap();

        let cfg = make_cfg(&root);
        let mut calls = 0usize;
        let out_rs = run_with_checker(&cfg, |_file, has_laws| {
            assert!(has_laws, "file with law should trigger --verdict");
            calls += 1;
            Ok(())
        })
        .expect("first run succeeded")
        .expect("emitted verified.rs");

        assert_eq!(calls, 1);
        let emitted = fs::read_to_string(&out_rs).unwrap();
        let (runtime_part, tests_part) = emitted
            .split_once("#[cfg(test)]")
            .expect("expected generated #[cfg(test)] law module");
        assert!(runtime_part.contains("pub enum Status"));
        assert!(runtime_part.contains("Status::Open => Status::Closed,"));
        assert!(!runtime_part.contains("law close_always_closed"));
        assert!(tests_part.contains("fn law_close_always_closed()"));

        // Second run with unchanged files hits cache (0 checker invocations)
        run_with_checker(&cfg, |_file, _has_laws| {
            calls += 1;
            Ok(())
        })
        .expect("cached run succeeded");
        assert_eq!(calls, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lock_blocks_weakened_law_and_approves_non_vacuous_human_update() {
        let root = temp_workspace("lock_tamper");
        let core = root.join("verified/core.bend");
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: inc(2n) returns 3n\nlaw inc_two:\n  inc(2n) == 3n\n\nproof inc_two:\n  refl\n",
        )
        .unwrap();

        let cfg = make_cfg(&root);
        run_with_checker(&cfg, |_, _| Ok(())).expect("initial lock creation");
        let original_lock = fs::read_to_string(&cfg.lock_file).unwrap();

        // Tampering with a locked law to a vacuous tautology must fail with E_LAW_LOCK_TAMPERED
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: tautology\nlaw inc_two:\n  3n == 3n\n\nproof inc_two:\n  refl\n",
        )
        .unwrap();

        let err = run_with_checker(&cfg, |_, _| Ok(())).expect_err("must fail on tampered law");
        assert!(err.contains("E_LAW_LOCK_TAMPERED"));
        assert_eq!(
            err.lines().last(),
            Some("  explain: rusty-bends-laws --explain E_LAW_LOCK_TAMPERED"),
            "{err}"
        );

        // Even with RUSTY_BENDS_UPDATE_LAWS=1, sealing a vacuous law is blocked with E_LAW_VACUOUS
        // and the existing lock file must remain untouched.
        let mut approved_cfg = make_cfg(&root);
        approved_cfg.allow_lock_update = true;
        let vacuous_err =
            run_with_checker(&approved_cfg, |_, _| Ok(())).expect_err("vacuous update blocked");
        assert!(vacuous_err.contains("E_LAW_VACUOUS"));
        assert_eq!(
            vacuous_err.lines().last(),
            Some("  explain: rusty-bends-laws --explain E_LAW_VACUOUS"),
            "{vacuous_err}"
        );
        assert_eq!(vacuous_err.matches("explain:").count(), 1, "{vacuous_err}");
        assert_eq!(fs::read_to_string(&cfg.lock_file).unwrap(), original_lock);

        // Updating to a non-vacuous law with RUSTY_BENDS_UPDATE_LAWS=1 succeeds and updates the lock.
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: inc(3n) returns 4n\nlaw inc_two:\n  inc(3n) == 4n\n\nproof inc_two:\n  refl\n",
        )
        .unwrap();
        run_with_checker(&approved_cfg, |_, _| Ok(()))
            .expect("approved non-vacuous update succeeds");
        assert_ne!(fs::read_to_string(&cfg.lock_file).unwrap(), original_lock);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bend_version_pin_detects_mismatch() {
        assert!(verify_bend_version_str("0.2.38", "bend 0.2.38 (commit abc123)").is_ok());
        let err = verify_bend_version_str("0.2.38", "bend 0.3.0").unwrap_err();
        assert!(err.contains("E_BEND_VERSION_MISMATCH"));
    }

    #[test]
    fn imports_that_leave_the_verified_directory_are_rejected() {
        let root = temp_workspace("import_escape");
        let rules = "import Base\n\ndef limit() -> Nat:\n  10n\n";
        fs::write(root.join("verified/rules.bend"), rules).unwrap();
        fs::write(root.join("fake_rules.bend"), rules.replace("10n", "99n")).unwrap();
        fs::create_dir_all(root.join("verified/sub")).unwrap();
        fs::write(
            root.join("verified/sub/more.bend"),
            rules.replace("limit", "more_limit"),
        )
        .unwrap();
        let core = root.join("verified/core.bend");
        let body = "\ndef within(n: Nat) -> Bool:\n  Nat.is_le(n, R.limit())\n";

        // Inside verified/ (same directory or a subdirectory): accepted.
        let ok = format!("import Base\nimport rules.bend as R\nimport sub/more.bend as M\n{body}");
        fs::write(&core, &ok).unwrap();
        check_import_paths(&core, &ok, &root.join("verified")).unwrap();

        // Differential: the reference checker accepts the escaping import, which is why
        // the gate must refuse it itself.
        let escaping = format!("import Base\nimport ../fake_rules.bend as R\n{body}");
        fs::write(&core, &escaping).unwrap();
        let bend = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        if let Ok(out) = Command::new(&bend).arg(&core).arg("--check-only").output() {
            assert!(out.status.success(), "reference accepts ../ imports");
        }
        let cfg = make_cfg(&root);
        let err = run_with_checker(&cfg, |_, _| Ok(())).unwrap_err();
        assert!(err.contains("E_IMPORT_OUTSIDE_VERIFIED"), "{err}");
        assert!(err.contains("../fake_rules.bend"), "{err}");

        for bad in [
            "import /etc/fake.bend as R",
            "import 0xabcdef/lib.bend as R",
            "import missing.bend as R",
        ] {
            let src = format!("import Base\n{bad}\n{body}");
            let err = check_import_paths(&core, &src, &root.join("verified")).unwrap_err();
            assert!(err.contains("E_IMPORT_OUTSIDE_VERIFIED"), "{bad}: {err}");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn names_declared_in_two_files_are_rejected() {
        let root = temp_workspace("name_collision");
        fs::write(
            root.join("verified/a.bend"),
            "import Base\n\ndef step(n: Nat) -> Nat:\n  Nat.add(n, 1n)\n",
        )
        .unwrap();
        fs::write(
            root.join("verified/b.bend"),
            "import Base\n\ndef inc(n: Nat) -> Nat:\n  Nat.add(n, 1n)\n\n# promise: inc adds one\nlaw step:\n  for n: Nat\n  {inc(n) == Nat.add(n, 1n) : Nat}\n\ndef step(n):\n  {==}\n",
        )
        .unwrap();
        let cfg = make_cfg(&root);
        let err = run_with_checker(&cfg, |_, _| Ok(())).unwrap_err();
        assert!(err.contains("E_NAME_COLLISION"), "{err}");
        assert!(err.contains("'step'"), "{err}");

        // A law and its proof def in one file share a name legitimately.
        fs::remove_file(root.join("verified/a.bend")).unwrap();
        run_with_checker(&cfg, |_, _| Ok(())).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rerun_directives_cover_every_bend_file_and_subdirectory() {
        let root = Path::new("/w/verified");
        let files = vec![
            root.join("core.bend"),
            root.join("rules/a.bend"),
            root.join("rules/deep/b.bend"),
        ];
        assert_eq!(
            rerun_if_changed_lines(root, &files),
            vec![
                "cargo:rerun-if-changed=/w/verified",
                "cargo:rerun-if-changed=/w/verified/rules",
                "cargo:rerun-if-changed=/w/verified/rules/deep",
                "cargo:rerun-if-changed=/w/verified/core.bend",
                "cargo:rerun-if-changed=/w/verified/rules/a.bend",
                "cargo:rerun-if-changed=/w/verified/rules/deep/b.bend",
            ]
        );
    }

    #[test]
    fn failed_build_never_leaves_a_cached_compile_error() {
        let root = temp_workspace("poisoned_cache");
        fs::write(
            root.join("verified/core.bend"),
            "import Base\n\ndef inc(n: Nat) -> Nat:\n  Nat.add(n, 1n)\n",
        )
        .unwrap();
        let cfg = make_cfg(&root);
        let verified_rs = run_with_checker(&cfg, |_, _| Ok(())).unwrap().unwrap();
        let good = fs::read_to_string(&verified_rs).unwrap();
        let cache_file = cfg.out_dir.join("rusty-bends.cache");
        let stamp = fs::read_to_string(&cache_file).unwrap();

        // A failing build blocks verified.rs and drops the cache stamp.
        block_failed_build(&cfg);
        assert_eq!(
            fs::read_to_string(&verified_rs).unwrap(),
            BLOCKED_VERIFIED_RS
        );
        assert!(!cache_file.exists());

        // Reverting to the passing state re-verifies and restores verified.rs.
        let mut checked = 0;
        run_with_checker(&cfg, |_, _| {
            checked += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(checked, 1, "no cache stamp: must re-verify");
        assert_eq!(fs::read_to_string(&verified_rs).unwrap(), good);

        // Even with a stale matching stamp, a blocked verified.rs is never served.
        fs::write(&cache_file, &stamp).unwrap();
        fs::write(&verified_rs, BLOCKED_VERIFIED_RS).unwrap();
        run_with_checker(&cfg, |_, _| Ok(())).unwrap();
        assert_eq!(fs::read_to_string(&verified_rs).unwrap(), good);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bend_version_pin_matches_on_version_boundaries() {
        // Exact and prefix pins.
        assert!(verify_bend_version_str("2.0.4", "bend 2.0.4\n").is_ok());
        assert!(verify_bend_version_str("2.0.4", "bend 2.0.4-rc1").is_ok());
        assert!(verify_bend_version_str("2.0.", "bend 2.0.40").is_ok());
        assert!(verify_bend_version_str("2.0", "bend 2.0.40").is_ok());
        assert!(verify_bend_version_str("bend 2.0.40", "bend 2.0.40").is_ok());
        // Substrings that cross a version boundary do not match.
        assert!(verify_bend_version_str("2.0.4", "bend 2.0.40").is_err());
        assert!(verify_bend_version_str("2.0.4", "bend 12.0.4").is_err());
        assert!(verify_bend_version_str("2.0", "bend 2.01.1").is_err());
        assert!(verify_bend_version_str("0.4", "bend 2.0.4").is_err());
        // A later boundary-respecting occurrence still matches.
        assert!(verify_bend_version_str("2.0.4", "bend 2.0.40 (compat 2.0.4)").is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn bend_step_requires_passing_verdict_text_not_only_exit_status() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp_workspace("verdict_text");
        let file = root.join("verified/core.bend");
        fs::write(&file, "import Base\n").unwrap();
        let script = |name: &str, body: &str| {
            let p = root.join(name);
            fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p.to_string_lossy().into_owned()
        };
        let silent = script("bend_silent", "exit 0");
        let err = run_bend_step(&silent, "--check-only", &file).unwrap_err();
        assert!(err.contains("E_BEND_NO_VERDICT"), "{err}");

        let lying = script(
            "bend_lying",
            "echo 'ALL PROOFS CHECK'; echo 'SOME PROOFS FAIL' >&2; exit 0",
        );
        let err = run_bend_step(&lying, "--check-only", &file).unwrap_err();
        assert!(err.contains("E_BEND_CHECK_FAILED"), "{err}");

        let passing = script("bend_pass", "echo 'ALL PROOFS CHECK'; exit 0");
        run_bend_step(&passing, "--check-only", &file).unwrap();

        let failing = script("bend_fail", "echo 'SOME PROOFS FAIL' >&2; exit 1");
        let err = run_bend_step(&failing, "--check-only", &file).unwrap_err();
        assert!(err.contains("E_BEND_CHECK_FAILED"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    const UNCHECKED_DEFS_SRC: &str = r#"import Base

@unsafe
def spin(n: Nat) -> Nat:
  spin(n)

@unsafe def spin_inline(n: Nat) -> Nat:
  spin_inline(n)

def loose?(n: Nat) -> Nat:
  loose(n)

def show_line(s: String) -> IO(Unit):
  import "./effs/show.js"

def show_inline(s: String) -> IO(Unit): import "./effs/show.c"

def plain(n: Nat) -> Nat:
  # import "not a body"
  Nat.add(n, 1n)
"#;

    #[test]
    fn finds_unsafe_and_foreign_defs_but_not_checked_ones() {
        let found: Vec<(String, &str)> = find_unchecked_defs(UNCHECKED_DEFS_SRC)
            .into_iter()
            .map(|d| (d.name, d.kind))
            .collect();
        assert_eq!(
            found,
            vec![
                ("spin".to_string(), "@unsafe"),
                ("spin_inline".to_string(), "@unsafe"),
                ("loose".to_string(), "unsafe '?' def"),
                ("show_line".to_string(), "foreign"),
                ("show_inline".to_string(), "foreign"),
            ]
        );
        assert!(find_unchecked_defs(NAT_LEMMAS_BEND).is_empty());

        // Differential: the reference checker refuses an @unsafe def too.
        let root = temp_workspace("unchecked_ref");
        let file = root.join("verified/core.bend");
        let src = "import Base\n\n@unsafe\ndef spin(n: Nat) -> Nat:\n  spin(n)\n";
        fs::write(&file, src).unwrap();
        let bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        if let Ok(out) = Command::new(&bend_bin)
            .arg(&file)
            .arg("--check-only")
            .output()
        {
            assert!(!out.status.success(), "reference must reject @unsafe");
        }
        assert_eq!(find_unchecked_defs(src).len(), 1);

        // The gate rejects it before trusting any checker result.
        let cfg = make_cfg(&root);
        let err = run_with_checker(&cfg, |_, _| Ok(())).unwrap_err();
        assert!(err.contains("E_UNCHECKED_DEF"), "{err}");
        assert!(err.contains("'spin'"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lemma_only_files_request_the_verdict_cross_check() {
        assert!(has_equality_lemma(NAT_LEMMAS_BEND));
        assert!(has_equality_lemma(
            "import Base\n\ndef zero_add(n: Nat) -> {Nat.add(0n, n) == n : Nat}:\n  {==}\n"
        ));
        assert!(has_equality_lemma(
            "import Base\n\ndef zero_add(\n  n: Nat\n) -> {Nat.add(0n, n) == n : Nat}:\n  {==}\n"
        ));
        assert!(!has_equality_lemma(
            "import Base\n\ndef inc(n: Nat) -> Nat:\n  Nat.add(n, 1n)\n"
        ));

        let root = temp_workspace("lemma_verdict");
        fs::write(
            root.join("verified/lemmas.bend"),
            "import Base\n\ndef zero_add(n: Nat) -> {Nat.add(0n, n) == n : Nat}:\n  {==}\n",
        )
        .unwrap();
        fs::write(
            root.join("verified/plain.bend"),
            "import Base\n\ndef inc(n: Nat) -> Nat:\n  Nat.add(n, 1n)\n",
        )
        .unwrap();
        let cfg = make_cfg(&root);
        let mut seen = Vec::new();
        run_with_checker(&cfg, |file, needs_verdict| {
            seen.push((
                file.file_name().unwrap().to_string_lossy().into_owned(),
                needs_verdict,
            ));
            Ok(())
        })
        .unwrap();
        seen.sort();
        assert_eq!(
            seen,
            vec![
                ("lemmas.bend".to_string(), true),
                ("plain.bend".to_string(), false)
            ]
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bend_bin_resolution_prefers_env_then_path_then_home_install() {
        let root = temp_workspace("bend_bin_resolve");
        let home = root.join("home");
        let path_dir = root.join("pathdir");
        fs::create_dir_all(home.join(".bend/bin")).unwrap();
        fs::create_dir_all(&path_dir).unwrap();
        let installed = home.join(".bend/bin/bend");
        fs::write(&installed, "").unwrap();
        let empty_path = Some(env::join_paths([&path_dir]).unwrap());

        // Explicit BEND_BIN always wins.
        assert_eq!(
            resolve_bend_bin(
                Some("/opt/bend".into()),
                empty_path.clone(),
                Some(home.clone())
            ),
            "/opt/bend"
        );
        // Not on PATH -> fall back to ~/.bend/bin/bend.
        assert_eq!(
            resolve_bend_bin(None, empty_path.clone(), Some(home.clone())),
            installed.to_string_lossy()
        );
        // Blank BEND_BIN is treated as unset.
        assert_eq!(
            resolve_bend_bin(Some("  ".into()), empty_path.clone(), Some(home.clone())),
            installed.to_string_lossy()
        );
        // On PATH -> keep plain 'bend'.
        fs::write(path_dir.join("bend"), "").unwrap();
        assert_eq!(
            resolve_bend_bin(None, empty_path, Some(home.clone())),
            "bend"
        );
        // Nothing installed anywhere -> plain 'bend' (fails later with E_BEND_MISSING).
        assert_eq!(
            resolve_bend_bin(None, None, Some(root.join("nohome"))),
            "bend"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn bend_version_query_uses_subcommand_and_falls_back() {
        use std::os::unix::fs::PermissionsExt;
        let root = temp_workspace("bend_version_query");
        let script = |name: &str, body: &str| {
            let p = root.join(name);
            fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p.to_string_lossy().into_owned()
        };
        // Bend 2.0.40: 'version' works, '--version' is an unknown option.
        let new_bend = script(
            "bend_new",
            r#"if [ "$1" = version ]; then echo "bend 2.0.40"; else echo "bend: unknown option $1" >&2; exit 1; fi"#,
        );
        let v = query_bend_version(&new_bend).unwrap();
        assert!(v.contains("2.0.40"));
        assert!(verify_bend_version_str("2.0.40", &v).is_ok());

        // Older releases: only '--version' works.
        let old_bend = script(
            "bend_old",
            r#"if [ "$1" = --version ]; then echo "bend 0.2.38"; else exit 2; fi"#,
        );
        assert!(query_bend_version(&old_bend).unwrap().contains("0.2.38"));

        // Neither works: report the failure instead of matching the pin against error text.
        let broken = script("bend_broken", "echo boom >&2; exit 1");
        let err = query_bend_version(&broken).unwrap_err();
        assert!(err.contains("E_BEND_VERSION_QUERY"));
        assert!(err.contains("boom"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn verdict_mode_parsing_and_missing_lean_detection() {
        assert_eq!(VerdictMode::parse("auto"), VerdictMode::Auto);
        assert_eq!(VerdictMode::parse("require"), VerdictMode::Require);
        assert_eq!(VerdictMode::parse("off"), VerdictMode::Off);
        assert!(is_missing_lean_error(
            "Error: BendTT infrastructure: --verdict needs Lean v4.34.0"
        ));
        assert!(!is_missing_lean_error("SOME PROOFS FAIL"));
    }

    #[test]
    fn failed_law_distinguishes_false_law_counterexample_from_incomplete_proof() {
        let root = temp_workspace("issue7_diag");
        let core = root.join("verified/core.bend");
        let mut cfg = make_cfg(&root);
        cfg.bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        cfg.verdict_mode = VerdictMode::Off;

        // 1. Valid locked release_conserves_total first
        let valid_src = r#"import Base

type Ledger is Data:
  Ledger{a: Nat, f: Nat}

def ledger_total(+p: Ledger) -> Nat:
  match p:
    case Ledger{a, f}:
      Nat.add(a, f)

def ledger_release_if(+a: Nat, +f: Nat, +rel: Nat, ok: Bool) -> Ledger:
  match ok:
    case True{}:
      Ledger{Nat.sub(a, rel), Nat.add(f, rel)}
    case False{}:
      Ledger{a, f}

def ledger_release(+p: Ledger, +rel: Nat) -> Ledger:
  match p:
    case Ledger{+a, f}:
      ledger_release_if(a, f, rel, Nat.is_le(rel, a))

# promise: releasing from a ledger conserves its total
law release_conserves_total:
  for +a: Nat
  for +f: Nat
  for +rel: Nat
  {ledger_total(ledger_release(Ledger{a, f}, rel)) == Nat.add(a, f) : Nat}
"#;
        // Seed the lock as if the law was previously sealed, then break the function (False{} drops sub, adding rel unconditionally).
        fs::write(&core, valid_src).unwrap();
        let _ = lock::enforce_law_lock(&cfg.lock_file, std::slice::from_ref(&core), false).unwrap();

        let broken_src = r#"import Base

type Ledger is Data:
  Ledger{a: Nat, f: Nat}

def ledger_total(+p: Ledger) -> Nat:
  match p:
    case Ledger{a, f}:
      Nat.add(a, f)

def ledger_release_if(+a: Nat, +f: Nat, +rel: Nat, ok: Bool) -> Ledger:
  match ok:
    case True{}:
      Ledger{Nat.sub(a, rel), Nat.add(f, rel)}
    case False{}:
      Ledger{a, Nat.add(f, rel)}

def ledger_release(+p: Ledger, +rel: Nat) -> Ledger:
  match p:
    case Ledger{+a, f}:
      ledger_release_if(a, f, rel, Nat.is_le(rel, a))

# promise: releasing from a ledger conserves its total
law release_conserves_total:
  for +a: Nat
  for +f: Nat
  for +rel: Nat
  {ledger_total(ledger_release(Ledger{a, f}, rel)) == Nat.add(a, f) : Nat}

def release_conserves_total(a, f, rel):
  {==}
"#;
        fs::write(&core, broken_src).unwrap();
        let err_false = run(&cfg).expect_err("broken function must fail build");
        assert!(
            err_false.contains("[E_LAW_FALSE] law release_conserves_total is FALSE for this code (evaluated with emitted Rust)"),
            "expected counterexample header, got:\n{err_false}"
        );
        assert!(err_false.contains("lhs ledger_total(ledger_release(Ledger{"));
        assert!(err_false.contains("rhs Nat.add("));
        assert!(err_false.contains("stop: the law is locked"));
        assert!(
            err_false
                .lines()
                .any(|l| l == "  explain: rusty-bends-laws --explain E_LAW_FALSE"),
            "{err_false}"
        );

        // 2. True law with an incomplete proof -> no counterexample found, reports proof failure.
        let root2 = temp_workspace("issue7_proof_only");
        let core2 = root2.join("verified/core.bend");
        let mut cfg2 = make_cfg(&root2);
        cfg2.bend_bin = cfg.bend_bin.clone();
        cfg2.verdict_mode = VerdictMode::Off;

        let incomplete_proof_src = r#"import Base

def deposit(+bal: Nat, +amt: Nat) -> Nat:
  Nat.add(bal, amt)

# promise: depositing zero leaves balance unchanged
law deposit_zero:
  for +bal: Nat
  {deposit(bal, 0n) == bal : Nat}

def deposit_zero(bal):
  match bal:
    case 0n:
      {==}
    case 1n+p:
      {==}
"#;
        fs::write(&core2, incomplete_proof_src).unwrap();
        let err_proof = run(&cfg2).expect_err("incomplete proof must fail build");
        assert!(
            err_proof.contains("law deposit_zero: no counterexample up to"),
            "expected no-counterexample line, got:\n{err_proof}"
        );
        assert!(err_proof.contains("evaluated with emitted Rust"));
        assert!(err_proof.contains("the law may be true; the proof is what failed"));
        assert!(err_proof.contains("SOME PROOFS FAIL"));

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&root2);
    }

    #[test]
    fn new_law_requires_promise_and_wording_change_preserves_lock() {
        let root = temp_workspace("issue8_promise");
        let core = root.join("verified/core.bend");
        let cfg = make_cfg(&root);

        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\nlaw inc_two:\n  inc(2n) == 3n\n",
        )
        .unwrap();
        let err = run_with_checker(&cfg, |_, _| Ok(())).expect_err("must require # promise:");
        assert!(err.contains("E_LAW_NO_PROMISE"), "got: {err}");
        assert!(!cfg.lock_file.exists(), "lock must not be written on error");

        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: inc adds one to two\nlaw inc_two:\n  inc(2n) == 3n\n",
        )
        .unwrap();
        run_with_checker(&cfg, |_, _| Ok(())).expect("law with # promise: passes");

        // Editing only the promise wording must not trigger E_LAW_LOCK_TAMPERED
        fs::write(
            &core,
            "def inc(+n: Nat) -> Nat:\n  n + 1n\n\n# promise: incrementing two always returns three\n# harm: off-by-one increment bug\nlaw inc_two:\n  inc(2n) == 3n\n",
        )
        .unwrap();
        run_with_checker(&cfg, |_, _| Ok(()))
            .expect("promise wording edit must pass without E_LAW_LOCK_TAMPERED");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn issue9_recursive_chain_and_base_list_laws_verify_and_run_generated_rust_tests() {
        let root = temp_workspace("issue9_recursive");
        let chain_file = root.join("verified/chain.bend");
        let list_file = root.join("verified/lists.bend");

        fs::write(
            &chain_file,
            r#"import Base

type Chain is Data:
  ChainEnd{}
  ChainLink{has_limit: Bool, limit: Nat, in_use: Nat, rest: Chain}

def chain_step(+so_far: Nat, has_limit: Bool, limit: Nat, in_use: Nat) -> Nat:
  match has_limit:
    case True{}:
      Nat.min(so_far, Nat.sub(limit, in_use))
    case False{}:
      so_far

def chain_available(c: Chain, +so_far: Nat) -> Nat:
  match c:
    case ChainEnd{}:
      so_far
    case ChainLink{h, l, u, rest}:
      chain_available(rest, chain_step(so_far, h, l, u))

# promise: zero starting host capacity stays zero along any cgroup chain
law chain_available_zero:
  for c: Chain
  {chain_available(c, 0n) == 0n : Nat}

def chain_available_zero(c):
  match c:
    case ChainEnd{}:
      {==}
    case ChainLink{h, l, u, rest}:
      match h:
        case True{}:
          chain_available_zero(rest)
        case False{}:
          chain_available_zero(rest)
"#,
        )
        .unwrap();

        fs::write(
            &list_file,
            r#"import Base

def sum_list(xs: List<&2, Nat>) -> Nat:
  match xs:
    case Nil{}:
      0n
    case Con{h, t}:
      Nat.add(h, sum_list(t))

def list_cat(xs: List<&2, Nat>, ys: List<&2, Nat>) -> List<&2, Nat>:
  match xs:
    case Nil{}:
      ys
    case Con{h, t}:
      Con{h, list_cat(t, ys)}

def add_assoc(a: Nat, b: Nat, c: Nat) -> {Nat.add(a, Nat.add(b, c)) == Nat.add(Nat.add(a, b), c) : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+ap:
      %add_assoc(ap, b, c) : {1n+Nat.add(ap, Nat.add(b, c)) == 1n+_ : Nat}
      {==}

# promise: summing two concatenated lists equals the sum of their individual sums
law sum_list_cat:
  for +xs: List<&2, Nat>
  for +ys: List<&2, Nat>
  {sum_list(list_cat(xs, ys)) == Nat.add(sum_list(xs), sum_list(ys)) : Nat}

def sum_list_cat(xs, ys):
  match xs:
    case Nil{}:
      {==}
    case Con{+h, +t}:
      %Equal.sym(Nat, sum_list(list_cat(t, ys)), Nat.add(sum_list(t), sum_list(ys)), sum_list_cat(t, ys)) : {Nat.add(h, _) == Nat.add(Nat.add(h, sum_list(t)), sum_list(ys)) : Nat}
      add_assoc(h, sum_list(t), sum_list(ys))
"#,
        )
        .unwrap();

        let mut cfg = make_cfg(&root);
        cfg.bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        cfg.verdict_mode = if has_verdict_runtime() {
            VerdictMode::Require
        } else {
            VerdictMode::Off
        };

        let out_rs = run(&cfg)
            .expect("recursive Chain and Base List laws must pass bend, mutation check, and emit")
            .expect("expected emitted verified.rs");
        let emitted = fs::read_to_string(&out_rs).unwrap();
        assert!(emitted.contains("ChainLink(bool, u64, u64, Box<Chain>),"));
        assert!(emitted.contains("pub enum List<T>"));
        assert!(emitted.contains("fn law_chain_available_zero()"));
        assert!(emitted.contains("fn law_sum_list_cat()"));

        let bin_path = root.join("out/test_bin");
        let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let compile = Command::new(&rustc)
            .args(["--edition", "2021", "--test", "-D", "warnings", "-o"])
            .arg(&bin_path)
            .arg(&out_rs)
            .output()
            .expect("rustc --test must execute");
        assert!(
            compile.status.success(),
            "rustc --test failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run_tests = Command::new(&bin_path)
            .output()
            .expect("generated law test binary must run");
        assert!(
            run_tests.status.success(),
            "generated law tests failed:\n{}{}",
            String::from_utf8_lossy(&run_tests.stdout),
            String::from_utf8_lossy(&run_tests.stderr)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn issue10_sibling_import_aliases_verify_mutate_and_compile_end_to_end() {
        let root = temp_workspace("issue10_imports");
        let base_rules = root.join("verified/base_rules.bend");
        let uses = root.join("verified/uses.bend");

        fs::write(
            &base_rules,
            r#"import Base

type Status is Data:
  Open{}
  Closed{}

def within_limit(pos: Nat, limit: Nat) -> Bool:
  Nat.is_le(pos, limit)
"#,
        )
        .unwrap();

        fs::write(
            &uses,
            r#"import Base
import base_rules.bend as B

def within_both(+pos: Nat, a: Nat, b: Nat) -> Bool:
  Bool.and(B.within_limit(pos, a), Nat.is_le(pos, b))

def open_or(s: B.Status, flag: Bool) -> Bool:
  match s:
    case B.Open{}: True{}
    case B.Closed{}: flag

def diag_aux(a: Bool) -> {Bool.and(a, a) == a : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

# promise: checking both limits when they are equal matches within_limit
law within_both_diag:
  for +pos: Nat
  for +a: Nat
  {within_both(pos, a, a) == B.within_limit(pos, a) : Bool}

def within_both_diag(pos, a):
  diag_aux(B.within_limit(pos, a))

# promise: an open status always permits the action regardless of fallback flag
law open_or_open:
  for flag: Bool
  {open_or(B.Open{}, flag) == True{} : Bool}

def open_or_open(flag):
  {==}
"#,
        )
        .unwrap();

        let mut cfg = make_cfg(&root);
        cfg.bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        cfg.verdict_mode = if has_verdict_runtime() {
            VerdictMode::Require
        } else {
            VerdictMode::Off
        };

        let out_rs = run(&cfg)
            .expect("sibling import aliases must pass bend, mutation check, lock, and emit")
            .expect("expected emitted verified.rs");
        let emitted = fs::read_to_string(&out_rs).unwrap();
        assert!(!emitted.contains("B::"), "emitted leaked B::\n{emitted}");
        assert!(emitted.contains("within_limit(pos, a)"), "got:\n{emitted}");
        assert!(emitted.contains("pub enum Status"), "got:\n{emitted}");

        let bin_path = root.join("out/test_bin");
        let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let compile = Command::new(&rustc)
            .args(["--edition", "2021", "--test", "-D", "warnings", "-o"])
            .arg(&bin_path)
            .arg(&out_rs)
            .output()
            .expect("rustc --test must execute");
        assert!(
            compile.status.success(),
            "rustc --test failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run_tests = Command::new(&bin_path)
            .output()
            .expect("generated law test binary must run");
        assert!(
            run_tests.status.success(),
            "generated law tests failed:\n{}{}",
            String::from_utf8_lossy(&run_tests.stdout),
            String::from_utf8_lossy(&run_tests.stderr)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn nat_lemmas_bend_checks_with_bend_verdict_and_erases_completely() {
        let root = temp_workspace("issue11_lemmas_only");
        let lemma_path = write_nat_lemmas(root.join("verified"))
            .expect("write_nat_lemmas should create nat_lemmas.bend");
        assert!(lemma_path.ends_with("verified/nat_lemmas.bend"));
        assert_eq!(fs::read_to_string(&lemma_path).unwrap(), NAT_LEMMAS_BEND);

        // Idempotent second write preserves content.
        let lemma_path_2 =
            write_nat_lemmas(root.join("verified")).expect("idempotent write_nat_lemmas");
        assert_eq!(lemma_path_2, lemma_path);

        let erased =
            emit::emit_verified_rust(NAT_LEMMAS_BEND, 0).expect("nat_lemmas.bend must emit");
        assert_eq!(erased.types_emitted, 0);
        assert_eq!(erased.defs_emitted, 0);

        let bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        if Path::new(&bend_bin).is_file() || env::var("BEND_BIN").is_ok() {
            run_bend_step(&bend_bin, "--check-only", &lemma_path)
                .expect("nat_lemmas.bend must pass bend --check-only");
            if has_verdict_runtime() {
                run_bend_step(&bend_bin, "--verdict", &lemma_path)
                    .expect("nat_lemmas.bend must pass bend --verdict");
            }
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn chunk_split_laws_verified_with_bundled_nat_lemmas() {
        let root = temp_workspace("issue11_chunk_split");
        let _ = write_nat_lemmas(root.join("verified"))
            .expect("write_nat_lemmas should populate verified/");
        let chunks_file = root.join("verified/chunks.bend");
        fs::write(
            &chunks_file,
            r#"import Base
import nat_lemmas.bend as L

def chunk_of(t: Nat, per: Nat) -> Nat:
  Nat.div(t, 1n+per)

def slot_of(t: Nat, per: Nat) -> Nat:
  Nat.mod(t, 1n+per)

def index_of(chunk: Nat, slot: Nat, per: Nat) -> Nat:
  Nat.add(slot, Nat.mul(chunk, 1n+per))

# promise: every index maps to a slot strictly below the chunk size
law slot_below_size:
  for t: Nat
  for per: Nat
  {Nat.is_lt(slot_of(t, per), 1n+per) == True{} : Bool}

def slot_below_size(t, per):
  L.nat_mod_lt(t, per)

# promise: splitting an index into chunk and slot reconstructs the original index
law split_reconstructs_index:
  for t: Nat
  for per: Nat
  {index_of(chunk_of(t, per), slot_of(t, per), per) == t : Nat}

def split_reconstructs_index(t, per):
  L.nat_div_mod(t, per)

# promise: every index below chunks * chunk size maps to a chunk strictly below chunks
law chunk_in_bounds:
  for t: Nat
  for chunks: Nat
  for per: Nat
  for h: {Nat.is_lt(t, Nat.mul(chunks, 1n+per)) == True{} : Bool}
  {Nat.is_lt(chunk_of(t, per), chunks) == True{} : Bool}

def chunk_in_bounds(t, chunks, per, h):
  L.nat_div_lt_of_lt_mul(t, chunks, per, h)
"#,
        )
        .unwrap();

        let mut cfg = make_cfg(&root);
        cfg.bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        cfg.verdict_mode = if has_verdict_runtime() {
            VerdictMode::Require
        } else {
            VerdictMode::Off
        };

        let out_rs = run(&cfg)
            .expect("chunk split laws using nat_lemmas.bend must pass bend, mutation check, lock, and emit")
            .expect("expected emitted verified.rs");
        let emitted = fs::read_to_string(&out_rs).unwrap();
        assert!(emitted.contains("pub fn chunk_of("), "got:\n{emitted}");
        assert!(emitted.contains("pub fn slot_of("), "got:\n{emitted}");
        assert!(emitted.contains("pub fn index_of("), "got:\n{emitted}");
        assert!(
            !emitted.contains("nat_mod_lt"),
            "emitted leaked proof helper:\n{emitted}"
        );
        assert!(
            !emitted.contains("nat_div_mod"),
            "emitted leaked proof helper:\n{emitted}"
        );
        assert!(
            !emitted.contains("bool_pick_type"),
            "emitted leaked type helper:\n{emitted}"
        );
        assert!(
            !emitted.contains("L::"),
            "emitted leaked alias L:::\n{emitted}"
        );

        let bin_path = root.join("out/test_bin");
        let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let compile = Command::new(&rustc)
            .args(["--edition", "2021", "--test", "-D", "warnings", "-o"])
            .arg(&bin_path)
            .arg(&out_rs)
            .output()
            .expect("rustc --test must execute");
        assert!(
            compile.status.success(),
            "rustc --test failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run_tests = Command::new(&bin_path)
            .output()
            .expect("generated law test binary must run");
        assert!(
            run_tests.status.success(),
            "generated law tests failed:\n{}{}",
            String::from_utf8_lossy(&run_tests.stdout),
            String::from_utf8_lossy(&run_tests.stderr)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn euclidean_division_lemmas_verify_with_verdict_and_run_rust_tests() {
        let root = temp_workspace("issue22_euclidean");
        let _ = write_nat_lemmas(root.join("verified"))
            .expect("write_nat_lemmas should populate verified/");
        let grid_file = root.join("verified/grid.bend");
        fs::write(
            &grid_file,
            r#"import Base
import nat_lemmas.bend as L

def slot_of(+i: Nat) -> Nat:
  Nat.mod(i, 4n)

def row_of(+i: Nat) -> Nat:
  Nat.div(i, 4n)

def make_index(+q: Nat, +r: Nat) -> Nat:
  Nat.add(Nat.mul(q, 4n), r)

# promise: the slot of row q and slot r (r < 4) is r
law slot_of_split:
  for +q: Nat
  for +r: Nat
  for h: {Nat.is_lt(r, 4n) == True{} : Bool}
  {slot_of(make_index(q, r)) == r : Nat}

def slot_of_split(q, r, h):
  L.nat_mod_split(q, r, 3n, h)

# promise: the row of row q and slot r (r < 4) is q
law row_of_split:
  for q: Nat
  for r: Nat
  for h: {Nat.is_lt(r, 4n) == True{} : Bool}
  {row_of(make_index(q, r)) == q : Nat}

def row_of_split(q, r, h):
  L.nat_div_split(q, r, 3n, h)

# promise: an index below four keeps its value as its slot
law slot_of_small:
  for a: Nat
  for h: {Nat.is_lt(a, 4n) == True{} : Bool}
  {slot_of(a) == a : Nat}

def slot_of_small(a, h):
  L.nat_mod_small(a, 3n, h)

# promise: an index below four has row zero
law row_of_small:
  for a: Nat
  for h: {Nat.is_lt(a, 4n) == True{} : Bool}
  {row_of(a) == 0n : Nat}

def row_of_small(a, h):
  L.nat_div_small(a, 3n, h)

# promise: two indices with the same row and slot are equal
law eq_of_row_and_slot:
  for a: Nat
  for c: Nat
  for hq: {row_of(a) == row_of(c) : Nat}
  for hr: {slot_of(a) == slot_of(c) : Nat}
  {a == c : Nat}

def eq_of_row_and_slot(a, c, hq, hr):
  L.nat_eq_of_div_mod(a, c, 3n, hq, hr)

# promise: row q below n with slot r below 4 stays below n * 4
law split_in_bounds:
  for q: Nat
  for r: Nat
  for n: Nat
  for hq: {Nat.is_lt(q, n) == True{} : Bool}
  for hr: {Nat.is_lt(r, 4n) == True{} : Bool}
  {Nat.is_lt(make_index(q, r), Nat.mul(n, 4n)) == True{} : Bool}

def split_in_bounds(q, r, n, hq, hr):
  L.nat_split_lt(q, r, n, 3n, hq, hr)

# promise: multiples of four have slot zero
law aligned_slot_zero:
  for q: Nat
  {slot_of(Nat.mul(q, 4n)) == 0n : Nat}

def aligned_slot_zero(q):
  L.nat_mod_mul(q, 3n)

# promise: dividing a multiple of four recovers the row
law aligned_row:
  for q: Nat
  {row_of(Nat.mul(q, 4n)) == q : Nat}

def aligned_row(q):
  L.nat_div_mul(q, 3n)

# promise: the aligned-down index never exceeds the original index
law align_down_le:
  for a: Nat
  {Nat.is_le(Nat.mul(row_of(a), 4n), a) == True{} : Bool}

def align_down_le(a):
  L.nat_align_down_le(a, 3n)
"#,
        )
        .unwrap();

        let mut cfg = make_cfg(&root);
        cfg.bend_bin = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        cfg.verdict_mode = if has_verdict_runtime() {
            VerdictMode::Require
        } else {
            VerdictMode::Off
        };

        let out_rs = run(&cfg)
            .expect("Euclidean division laws must pass bend, verdict, mutation check, and emit")
            .expect("expected emitted verified.rs");
        let emitted = fs::read_to_string(&out_rs).unwrap();
        assert!(emitted.contains("pub fn slot_of("), "got:\n{emitted}");
        assert!(emitted.contains("pub fn row_of("), "got:\n{emitted}");
        assert!(emitted.contains("pub fn make_index("), "got:\n{emitted}");
        for leaked in [
            "nat_mod_split",
            "nat_div_split",
            "nat_split_unique_q",
            "nat_split_unique_r",
            "nat_eq_of_div_mod",
            "nat_align_down_le",
        ] {
            assert!(
                !emitted.contains(leaked),
                "emitted leaked proof helper {leaked}:\n{emitted}"
            );
        }

        let bin_path = root.join("out/test_bin");
        let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let compile = Command::new(&rustc)
            .args(["--edition", "2021", "--test", "-D", "warnings", "-o"])
            .arg(&bin_path)
            .arg(&out_rs)
            .output()
            .expect("rustc --test must execute");
        assert!(
            compile.status.success(),
            "rustc --test failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run_tests = Command::new(&bin_path)
            .output()
            .expect("generated law test binary must run");
        assert!(
            run_tests.status.success(),
            "generated law tests failed:\n{}{}",
            String::from_utf8_lossy(&run_tests.stdout),
            String::from_utf8_lossy(&run_tests.stderr)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_rejects_verdict_require_after_off_or_skipped_build_and_tracks_flags() {
        let root = temp_workspace("issue18_cache");
        let _ = write_nat_lemmas(root.join("verified")).unwrap();
        let ledger = root.join("verified/ledger.bend");
        fs::write(
            &ledger,
            r#"import Base
import nat_lemmas.bend as L

def total_items(+a: Nat, +b: Nat) -> Nat:
  Nat.add(a, b)

def bump(+n: Nat) -> Nat:
  1n+n

# promise: the total never drops below the first delivery
law total_covers_first:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(a, total_items(a, b)) == True{} : Bool}

def total_covers_first(a, b):
  L.nat_add_le_r(a, b)

# promise: a write always changes the stamp
law bump_changes:
  for +m: Nat
  {Nat.is_eq(m, bump(m)) == False{} : Bool}

def bump_changes(m):
  match m:
    case 0n:
      {==}
    case 1n+mp:
      bump_changes(mp)
"#,
        )
        .unwrap();

        let real_bend = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );

        // 1. Failing --verdict invocation (unknown flag) fails directly without misleading proof note.
        let mut bad_req = make_cfg(&root);
        bad_req.bend_bin = real_bend.clone();
        bad_req.verdict_mode = VerdictMode::Require;
        bad_req.verdict_flag = "--no-such-flag".to_string();
        let err1 = run(&bad_req).expect_err("unknown verdict flag must fail");
        assert!(err1.contains("unknown option --no-such-flag"), "{err1}");
        assert!(
            !err1.contains("the proof is what failed"),
            "CLI error must not misdiagnose proof failure:\n{err1}"
        );

        // 2. BEND_VERDICT=off succeeds and records verdict=off in cache.
        let mut off_cfg = make_cfg(&root);
        off_cfg.bend_bin = real_bend.clone();
        off_cfg.verdict_mode = VerdictMode::Off;
        run(&off_cfg).expect("off build passes");
        let cache_off = fs::read_to_string(root.join("out/rusty-bends.cache")).unwrap();
        assert!(cache_off.contains("verdict=off\n"), "{cache_off}");

        // 3. Subsequent BEND_VERDICT=require with bad flag must NOT hit cache.
        let err2 = run(&bad_req).expect_err("require build after off build must miss cache");
        assert!(err2.contains("unknown option --no-such-flag"), "{err2}");

        // 4. Skipped Auto verdict (no Lean runtime) followed by Require must also miss cache.
        let mut auto_cfg = make_cfg(&root);
        auto_cfg.verdict_mode = VerdictMode::Auto;
        let mut calls = 0usize;
        run_pipeline(&auto_cfg, Some("bend 2.0.40"), false, |_file, _has_laws| {
            calls += 1;
            Ok(VerdictApplied::Skipped)
        })
        .expect("auto skipped build passes");
        assert_eq!(calls, 2);
        let cache_skip = fs::read_to_string(root.join("out/rusty-bends.cache")).unwrap();
        assert!(cache_skip.contains("verdict=skipped\n"), "{cache_skip}");

        let mut req_cfg = make_cfg(&root);
        req_cfg.verdict_mode = VerdictMode::Require;
        run_pipeline(&req_cfg, Some("bend 2.0.40"), true, |_file, _has_laws| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .expect("require build runs checker");
        assert_eq!(calls, 4, "require after skipped must miss cache");

        // Repeating Require with identical config hits cache.
        run_pipeline(&req_cfg, Some("bend 2.0.40"), true, |_file, _has_laws| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .expect("matching require build hits cache");
        assert_eq!(calls, 4);

        // 5. Changing flags, bend_bin, bend_version, or no_cache misses cache.
        let mut diff_check = req_cfg.clone();
        diff_check.check_flag = "--check-only-alt".to_string();
        run_pipeline(&diff_check, Some("bend 2.0.40"), true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .unwrap();
        assert_eq!(calls, 6);

        let mut diff_verdict_flag = req_cfg.clone();
        diff_verdict_flag.verdict_flag = "--verdict-alt".to_string();
        run_pipeline(&diff_verdict_flag, Some("bend 2.0.40"), true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .unwrap();
        assert_eq!(calls, 8);

        let mut diff_bin = req_cfg.clone();
        diff_bin.bend_bin = "/opt/bend".to_string();
        run_pipeline(&diff_bin, Some("bend 2.0.40"), true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .unwrap();
        assert_eq!(calls, 10);

        run_pipeline(&diff_bin, Some("bend 2.0.41"), true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .unwrap();
        assert_eq!(calls, 12);

        let mut no_cache_cfg = diff_bin.clone();
        no_cache_cfg.no_cache = true;
        run_pipeline(&no_cache_cfg, Some("bend 2.0.41"), true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .unwrap();
        assert_eq!(calls, 14);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn selective_lock_update_blocks_vacuous_named_law_without_touching_lock() {
        let root = temp_workspace("issue17_e2e");
        let core = root.join("verified/core.bend");
        fs::write(
            &core,
            "import Base\n\ndef inc(+n: Nat) -> Nat:\n  Nat.add(n, 1n)\n\n# promise: zero increments to one\nlaw inc_zero:\n  {inc(0n) == 1n : Nat}\n",
        )
        .unwrap();

        let cfg = make_cfg(&root);
        run_with_checker(&cfg, |_, _| Ok(())).expect("initial lock creation");
        let original_lock = fs::read_to_string(&cfg.lock_file).unwrap();

        fs::write(
            &core,
            "import Base\n\ndef inc(+n: Nat) -> Nat:\n  Nat.add(n, 1n)\n\n# promise: zero increments to one\nlaw inc_zero:\n  {inc(0n) == 1n : Nat}\n\n# promise: vacuous identity\nlaw inc_refl:\n  for +n: Nat\n  {inc(n) == inc(n) : Nat}\n",
        )
        .unwrap();

        let mut seal_vacuous = make_cfg(&root);
        seal_vacuous.lock_update = LockUpdateMode::parse("inc_refl");
        let err = run_with_checker(&seal_vacuous, |_, _| Ok(()))
            .expect_err("vacuous named law must fail before lock write");
        assert!(err.contains("E_LAW_VACUOUS"), "{err}");
        assert_eq!(fs::read_to_string(&cfg.lock_file).unwrap(), original_lock);

        // Replace vacuous law with two valid new laws and seal only one by name.
        fs::write(
            &core,
            "import Base\n\ndef inc(+n: Nat) -> Nat:\n  Nat.add(n, 1n)\n\n# promise: zero increments to one\nlaw inc_zero:\n  {inc(0n) == 1n : Nat}\n\n# promise: one increments to two\nlaw inc_one:\n  {inc(1n) == 2n : Nat}\n\n# promise: two increments to three\nlaw inc_two:\n  {inc(2n) == 3n : Nat}\n",
        )
        .unwrap();
        let mut seal_one = make_cfg(&root);
        seal_one.lock_update = LockUpdateMode::parse("inc_one");
        run_with_checker(&seal_one, |_, _| Ok(())).expect("named seal of inc_one succeeds");
        let lock_after = fs::read_to_string(&cfg.lock_file).unwrap();
        assert!(lock_after.contains("inc_zero"));
        assert!(lock_after.contains("inc_one"));
        assert!(!lock_after.contains("inc_two"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn list_coverage_runs_through_pipeline_and_bypasses_warm_cache() {
        let root = temp_workspace("issue21_pipeline");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("verified/ledger.bend"),
            r#"import Base

def order_fits(+used: Nat, +want: Nat, +cap: Nat) -> Bool:
  Nat.is_le(want, Nat.sub(cap, used))

def order_fits_spec(+used: Nat, +want: Nat, +cap: Nat) -> Bool:
  Nat.is_le(Nat.add(used, want), cap)

def round_up(+x: Nat, +step: Nat) -> Nat:
  Nat.mul(Nat.div(Nat.add(x, Nat.sub(step, 1n)), step), step)

# promise: an empty order always fits
law order_fits_empty:
  for +cap: Nat
  {order_fits_spec(0n, 0n, cap) == True{} : Bool}
"#,
        )
        .unwrap();
        fs::write(
            root.join("src/main.rs"),
            "fn main() { let _ = (verified::order_fits(3, 4, 10), verified::round_up(5, 4)); }\n",
        )
        .unwrap();

        let cfg = make_cfg(&root);
        let mut calls = 0usize;
        run_with_checker(&cfg, |_, _| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 1);

        // With list_coverage = true, the build bypasses warm cache and runs coverage listing.
        let mut cov_cfg = make_cfg(&root);
        cov_cfg.list_coverage = true;
        run_with_checker(&cov_cfg, |_, _| {
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn multiline_warning_formats_one_cargo_warning_per_line() {
        let lines = format_cargo_warning_lines(
            "[E_MUTANT_BUILD] Law 'foo': 1 of 2 mutants did not compile\nFirst failing mutant: f: x -> Y\nrustc: error[E0308]: mismatched types",
        );
        assert_eq!(
            lines,
            vec![
                "cargo:warning=[E_MUTANT_BUILD] Law 'foo': 1 of 2 mutants did not compile",
                "cargo:warning=First failing mutant: f: x -> Y",
                "cargo:warning=rustc: error[E0308]: mismatched types",
            ]
        );
        for line in &lines {
            assert!(!line.contains('\n'));
        }
    }

    #[test]
    fn cache_invalidates_when_builder_hash_changes() {
        assert_eq!(BUILDER_HASH.len(), 32, "BUILDER_HASH={BUILDER_HASH}");
        assert!(
            BUILDER_HASH.chars().all(|c| c.is_ascii_hexdigit()),
            "BUILDER_HASH={BUILDER_HASH}"
        );

        let root = temp_workspace("issue24_builder_hash");
        fs::write(
            root.join("verified/core.bend"),
            "import Base\n\ndef add_one(+n: Nat) -> Nat:\n  Nat.add(n, 1n)\n\n# promise: zero increments to one\nlaw add_one_zero:\n  {add_one(0n) == 1n : Nat}\n",
        )
        .unwrap();

        let cfg = make_cfg(&root);
        let mut calls = 0usize;
        let out_rs =
            run_pipeline_with_builder(&cfg, Some("bend 2.0.40"), "builder_a", true, |_, _| {
                calls += 1;
                Ok(VerdictApplied::Ran)
            })
            .expect("first build with builder_a succeeds")
            .expect("verified.rs emitted");
        assert_eq!(calls, 1);
        let cache_a = fs::read_to_string(root.join("out/rusty-bends.cache")).unwrap();
        assert!(cache_a.starts_with("v4\n"), "{cache_a}");
        assert!(cache_a.contains("builder=builder_a\n"), "{cache_a}");

        // Repeating with identical builder hash hits cache.
        run_pipeline_with_builder(&cfg, Some("bend 2.0.40"), "builder_a", true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .expect("second build with builder_a hits cache");
        assert_eq!(calls, 1);

        // Switching builder hash invalidates the warm stamp and regenerates verified.rs.
        fs::write(&out_rs, "// stale-verified\n").unwrap();
        run_pipeline_with_builder(&cfg, Some("bend 2.0.40"), "builder_b", true, |_, _| {
            calls += 1;
            Ok(VerdictApplied::Ran)
        })
        .expect("build with builder_b misses cache and regenerates");
        assert_eq!(calls, 2);
        let emitted_b = fs::read_to_string(&out_rs).unwrap();
        assert!(
            !emitted_b.contains("stale-verified"),
            "expected regenerated verified.rs, got:\n{emitted_b}"
        );
        let cache_b = fs::read_to_string(root.join("out/rusty-bends.cache")).unwrap();
        assert!(cache_b.contains("builder=builder_b\n"), "{cache_b}");

        let _ = fs::remove_dir_all(&root);
    }

    fn copy_dir_recursive(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).unwrap();
        for entry in fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let src_path = entry.path();
            let dst_path = dst.join(entry.file_name());
            if src_path.is_dir() {
                copy_dir_recursive(&src_path, &dst_path);
            } else if src_path.is_file() {
                fs::copy(&src_path, &dst_path).unwrap();
            }
        }
    }

    fn find_app_out_file(build_dir: &Path, file_name: &str) -> PathBuf {
        let mut matches = Vec::new();
        for entry in fs::read_dir(build_dir).unwrap() {
            let path = entry.unwrap().path();
            let is_app = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("app-"));
            if is_app {
                let candidate = path.join("out").join(file_name);
                if candidate.is_file() {
                    matches.push(candidate);
                }
            }
        }
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one {file_name} under {}, got {matches:?}",
            build_dir.display()
        );
        matches.pop().unwrap()
    }

    #[test]
    fn cargo_rebuild_invalidates_cache_when_rusty_bends_build_changes() {
        let root = temp_workspace("issue24_cargo_rebuild");
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let rb = root.join("rb");
        fs::create_dir_all(&rb).unwrap();
        fs::copy(manifest.join("Cargo.toml"), rb.join("Cargo.toml")).unwrap();
        fs::copy(manifest.join("build.rs"), rb.join("build.rs")).unwrap();
        copy_dir_recursive(&manifest.join("src"), &rb.join("src"));
        copy_dir_recursive(&manifest.join("lemmas"), &rb.join("lemmas"));

        let app = root.join("app");
        fs::create_dir_all(app.join("verified")).unwrap();
        fs::create_dir_all(app.join("src")).unwrap();
        fs::write(
            app.join("Cargo.toml"),
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n\n[build-dependencies]\nrusty-bends-build = { path = \"../rb\" }\n",
        )
        .unwrap();
        fs::write(
            app.join("build.rs"),
            "fn main() {\n    rusty_bends_build::write_nat_lemmas(\"verified\").unwrap();\n    rusty_bends_build::verify_and_emit(\"verified\");\n}\n",
        )
        .unwrap();
        fs::write(
            app.join("verified/ledger.bend"),
            r#"import Base
import nat_lemmas.bend as L

# Items held after two deliveries arrive.
def total_items(+a: Nat, +b: Nat) -> Nat:
  Nat.add(a, b)

# promise: the total never drops below the first delivery
law total_covers_first:
  for +a: Nat
  for +b: Nat
  {Nat.is_le(a, total_items(a, b)) == True{} : Bool}

def total_covers_first(a, b):
  L.nat_add_le_r(a, b)
"#,
        )
        .unwrap();
        fs::write(
            app.join("src/main.rs"),
            "mod verified {\n    include!(concat!(env!(\"OUT_DIR\"), \"/verified.rs\"));\n}\n\nfn main() {\n    println!(\"{}\", verified::total_items(2, 3));\n}\n",
        )
        .unwrap();

        let cargo_bin = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let real_bend = resolve_bend_bin(
            env::var("BEND_BIN").ok(),
            env::var_os("PATH"),
            env::var_os("HOME").map(PathBuf::from),
        );
        let run_cargo = || {
            let out = Command::new(&cargo_bin)
                .current_dir(&app)
                .args(["check", "--offline"])
                .env("CARGO_TARGET_DIR", app.join("target"))
                .env_remove("RUSTY_BENDS_NO_CACHE")
                .env_remove("RUSTY_BENDS_UPDATE_LAWS")
                .env_remove("RUSTY_BENDS_MUTATE")
                .env("BEND_VERDICT", "off")
                .env("BEND_BIN", &real_bend)
                .output()
                .expect("failed to invoke cargo check");
            assert!(
                out.status.success(),
                "cargo check --offline failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        };

        run_cargo();
        let build_out_dir = app.join("target/debug/build");
        let verified_path = find_app_out_file(&build_out_dir, "verified.rs");
        let cache_path = find_app_out_file(&build_out_dir, "rusty-bends.cache");
        let before_rs = fs::read_to_string(&verified_path).unwrap();
        let before_first_line = before_rs.lines().next().unwrap_or("");
        assert!(
            before_first_line.starts_with("// @generated by rusty-bends-build v1")
                && !before_first_line.contains("NEW-EMITTER"),
            "unexpected initial header: {before_first_line}"
        );
        let cache_before = fs::read_to_string(&cache_path).unwrap();

        // Update only `rb/src/emit.rs`; the app's `.bend` files stay untouched.
        let emit_path = rb.join("src/emit.rs");
        let emit_src = fs::read_to_string(&emit_path).unwrap();
        let patched_emit = emit_src.replacen(
            "// @generated by rusty-bends-build v1 (Verified Core -> Pure Rust)",
            "// @generated by rusty-bends-build v1 (Verified Core -> Pure Rust) NEW-EMITTER",
            1,
        );
        assert_ne!(patched_emit, emit_src, "expected header literal in emit.rs");
        fs::write(&emit_path, patched_emit).unwrap();

        run_cargo();
        let after_rs = fs::read_to_string(&verified_path).unwrap();
        let after_first_line = after_rs.lines().next().unwrap_or("");
        assert!(
            after_first_line.contains("NEW-EMITTER"),
            "expected regenerated verified.rs after rb change, still got: {after_first_line}"
        );
        let cache_after = fs::read_to_string(&cache_path).unwrap();
        assert_ne!(
            cache_after, cache_before,
            "cache stamp must update with new builder hash"
        );

        let _ = fs::remove_dir_all(&root);
    }
}

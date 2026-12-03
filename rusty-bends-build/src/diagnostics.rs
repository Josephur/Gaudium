//! Machine-readable build diagnostics (`RUSTY_BENDS_DIAGNOSTICS=json`).
//!
//! With the variable unset nothing here does anything: every recording call is a
//! no-op and the human-readable output is unchanged. With `json`, one build run
//! collects every error and RustyBends warning and writes them to
//! `$OUT_DIR/rusty-bends-diagnostics.jsonl`, one JSON object per line.
//!
//! Errors still travel up the pipeline as formatted strings. The site that builds
//! one may also call [`note_error`] with the structured parts it knows (law, file,
//! counterexample, ...). When the run ends, the final error string is split into
//! one diagnostic per `[E_CODE]` block, and each block takes the fields of the next
//! noted detail with the same code, in order. The `message` is always the full
//! human text, exactly as printed.
//!
//! Schema version 1. Fields may be added in later versions but are never renamed or
//! removed. `version`, `severity`, `code` and `message` are always present; any
//! other field is left out when unknown.

use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};

/// Name of the diagnostics file written into `OUT_DIR`.
pub const DIAGNOSTICS_FILE: &str = "rusty-bends-diagnostics.jsonl";

/// Version of the JSON schema written in every record's `version` field.
pub const SCHEMA_VERSION: u32 = 1;

/// Code for an error whose text carries no `[E_...]` code (an I/O error, say).
pub const UNCLASSIFIED_CODE: &str = "E_UNCLASSIFIED";

/// `--verdict` was skipped because no Lean kernel is available.
pub const W_VERDICT_SKIPPED: &str = "W_VERDICT_SKIPPED";
/// A locked law has no `# promise:` comment.
pub const W_LAW_PROMISE_MISSING: &str = "W_LAW_PROMISE_MISSING";
/// A locked law's `# promise:` comment was removed.
pub const W_LAW_PROMISE_REMOVED: &str = "W_LAW_PROMISE_REMOVED";
/// A locked law's `# promise:` wording changed (its lock hash did not).
pub const W_LAW_PROMISE_CHANGED: &str = "W_LAW_PROMISE_CHANGED";
/// A locked law gained a `# promise:` comment.
pub const W_LAW_PROMISE_ADDED: &str = "W_LAW_PROMISE_ADDED";
/// A new law that cannot be mutation-checked was accepted by its `# unchecked:` marker.
pub const W_LAW_UNCHECKED_ACCEPTED: &str = "W_LAW_UNCHECKED_ACCEPTED";
/// A law carries an `# unchecked:` marker although it is mutation-checkable.
pub const W_UNCHECKED_MARKER_UNNEEDED: &str = "W_UNCHECKED_MARKER_UNNEEDED";
/// `RUSTY_BENDS_MAX_UNCHECKED` is not a whole number, so no limit applies.
pub const W_UNCHECKED_LIMIT_INVALID: &str = "W_UNCHECKED_LIMIT_INVALID";

/// Whether a build writes machine-readable diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiagnosticsMode {
    /// No diagnostics file (default).
    #[default]
    Off,
    /// Write `$OUT_DIR/rusty-bends-diagnostics.jsonl`.
    Json,
}

impl DiagnosticsMode {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" | "jsonl" => Self::Json,
            _ => Self::Off,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

/// Concrete inputs on which a law's two sides disagree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterexampleInfo {
    /// `(variable, value)` pairs, in the law's `for` order.
    pub binds: Vec<(String, String)>,
    /// Value of the left-hand side.
    pub lhs: String,
    /// Value of the right-hand side.
    pub rhs: String,
    /// Left-hand side expression with the values substituted.
    pub lhs_expr: String,
    /// Right-hand side expression with the values substituted.
    pub rhs_expr: String,
}

/// One diagnostic record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: String,
    pub message: String,
    pub file: Option<PathBuf>,
    /// 1-based line number in `file`.
    pub line: Option<usize>,
    pub law: Option<String>,
    pub function: Option<String>,
    pub counterexample: Option<CounterexampleInfo>,
}

impl Diagnostic {
    fn new(severity: Severity, code: &str, message: &str) -> Self {
        Self {
            severity,
            code: code.to_string(),
            message: message.to_string(),
            file: None,
            line: None,
            law: None,
            function: None,
            counterexample: None,
        }
    }

    pub fn warning(code: &str, message: &str) -> Self {
        Self::new(Severity::Warning, code, message)
    }

    pub fn error(code: &str, message: &str) -> Self {
        Self::new(Severity::Error, code, message)
    }

    /// Structured parts of an error whose text is returned up the pipeline; see
    /// [`note_error`].
    pub fn detail(code: &str) -> Self {
        Self::new(Severity::Error, code, "")
    }

    pub fn with_file(mut self, file: &Path) -> Self {
        self.file = Some(file.to_path_buf());
        self
    }

    pub fn with_line(mut self, line: usize) -> Self {
        self.line = Some(line);
        self
    }

    pub fn with_law(mut self, law: &str) -> Self {
        self.law = Some(law.to_string());
        self
    }

    pub fn with_function(mut self, function: &str) -> Self {
        self.function = Some(function.to_string());
        self
    }

    pub fn with_counterexample(mut self, ce: CounterexampleInfo) -> Self {
        self.counterexample = Some(ce);
        self
    }

    /// One JSON object (no trailing newline). `file` is written relative to
    /// `crate_root` when it lies under it.
    pub fn to_json(&self, crate_root: Option<&Path>) -> String {
        let mut out = format!(
            "{{\"version\":{SCHEMA_VERSION},\"severity\":{},\"code\":{},\"message\":{}",
            json_string(self.severity.as_str()),
            json_string(&self.code),
            json_string(&self.message)
        );
        if let Some(file) = &self.file {
            let shown = crate_root
                .and_then(|root| file.strip_prefix(root).ok())
                .unwrap_or(file);
            out.push_str(",\"file\":");
            out.push_str(&json_string(&shown.to_string_lossy()));
        }
        if let Some(line) = self.line {
            out.push_str(&format!(",\"line\":{line}"));
        }
        if let Some(law) = &self.law {
            out.push_str(",\"law\":");
            out.push_str(&json_string(law));
        }
        if let Some(function) = &self.function {
            out.push_str(",\"function\":");
            out.push_str(&json_string(function));
        }
        if let Some(ce) = &self.counterexample {
            let binds: Vec<String> = ce
                .binds
                .iter()
                .map(|(name, value)| {
                    format!(
                        "{{\"name\":{},\"value\":{}}}",
                        json_string(name),
                        json_string(value)
                    )
                })
                .collect();
            out.push_str(&format!(
                ",\"counterexample\":{{\"binds\":[{}],\"lhs\":{},\"rhs\":{},\"lhs_expr\":{},\"rhs_expr\":{}}}",
                binds.join(","),
                json_string(&ce.lhs),
                json_string(&ce.rhs),
                json_string(&ce.lhs_expr),
                json_string(&ce.rhs_expr)
            ));
        }
        out.push('}');
        out
    }
}

/// `s` as a JSON string literal: quotes, backslashes and control characters are
/// escaped; everything else (non-ASCII included) passes through as UTF-8.
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Default)]
struct Sink {
    depth: usize,
    warnings: Vec<Diagnostic>,
    error_details: Vec<Diagnostic>,
    sources: Vec<PathBuf>,
}

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

fn with_sink(f: impl FnOnce(&mut Sink)) {
    SINK.with(|cell| {
        if let Some(sink) = cell.borrow_mut().as_mut() {
            f(sink);
        }
    });
}

/// True while a `json` diagnostics run is collecting on this thread.
pub fn is_active() -> bool {
    SINK.with(|cell| cell.borrow().is_some())
}

/// Records a RustyBends warning (already printed as text by the caller).
pub fn warn(diagnostic: Diagnostic) {
    with_sink(|sink| sink.warnings.push(diagnostic));
}

/// Records the structured parts of an error that is about to be returned as text.
/// The first `[code]` block of the final error that has not taken a detail yet
/// takes this one's fields.
pub fn note_error(detail: Diagnostic) {
    with_sink(|sink| sink.error_details.push(detail));
}

/// The `.bend` files of this run, used to find the line of a `law` or `def`
/// that a diagnostic names without one.
pub fn set_sources(files: &[PathBuf]) {
    with_sink(|sink| sink.sources = files.to_vec());
}

/// The `[E_CODE]` at the start of `text`, if any.
pub fn code_of(text: &str) -> Option<&str> {
    let rest = text.strip_prefix('[')?;
    let end = rest.find(']')?;
    let code = &rest[..end];
    let valid = code.len() > 2
        && code.starts_with("E_")
        && code
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    valid.then_some(code)
}

/// Splits a final error string into one `(code, message)` per `[E_CODE]` block.
/// Text before the first block belongs to the first block's message; text with no
/// code at all becomes one [`UNCLASSIFIED_CODE`] block.
pub fn split_error_blocks(err: &str) -> Vec<(String, String)> {
    let mut blocks: Vec<(String, Vec<&str>)> = Vec::new();
    let mut preface: Vec<&str> = Vec::new();
    for line in err.lines() {
        if let Some(code) = code_of(line) {
            let mut lines = std::mem::take(&mut preface);
            lines.push(line);
            blocks.push((code.to_string(), lines));
        } else if let Some((_, lines)) = blocks.last_mut() {
            lines.push(line);
        } else {
            preface.push(line);
        }
    }
    if blocks.is_empty() {
        return vec![(UNCLASSIFIED_CODE.to_string(), err.trim_end().to_string())];
    }
    blocks
        .into_iter()
        .map(|(code, lines)| (code, lines.join("\n").trim().to_string()))
        .collect()
}

/// 1-based line of the top-level `law <name>` (or `def <name>`) declaration.
fn find_declaration(text: &str, keyword: &str, name: &str) -> Option<usize> {
    text.lines().enumerate().find_map(|(idx, raw)| {
        let rest = raw.strip_prefix(keyword)?;
        if !rest.starts_with(char::is_whitespace) {
            return None;
        }
        let found = rest
            .trim_start()
            .split(|c: char| c == '(' || c == ':' || c == '<' || c.is_whitespace())
            .next()?;
        (found == name).then_some(idx + 1)
    })
}

/// Fills in `file` / `line` of a diagnostic that names a law or function but not
/// where it is declared.
fn locate(diagnostic: &mut Diagnostic, sources: &[PathBuf]) {
    if diagnostic.line.is_some() {
        return;
    }
    let target = match (&diagnostic.law, &diagnostic.function) {
        (Some(law), _) => ("law", law.clone()),
        (None, Some(function)) => ("def", function.clone()),
        (None, None) => return,
    };
    let candidates: Vec<PathBuf> = match &diagnostic.file {
        Some(file) => vec![file.clone()],
        None => sources.to_vec(),
    };
    for file in candidates {
        let Ok(text) = fs::read_to_string(&file) else {
            continue;
        };
        if let Some(line) = find_declaration(&text, target.0, &target.1) {
            diagnostic.file = Some(file);
            diagnostic.line = Some(line);
            return;
        }
    }
}

/// Builds the final diagnostic list: warnings in the order they were printed,
/// then one error per `[E_CODE]` block of `err`, enriched by the noted details.
fn assemble(sink: Sink, err: Option<&str>) -> Vec<Diagnostic> {
    let Sink {
        warnings,
        mut error_details,
        sources,
        ..
    } = sink;
    let mut out = warnings;
    if let Some(err) = err {
        for (code, message) in split_error_blocks(err) {
            let mut diagnostic = match error_details.iter().position(|d| d.code == code) {
                Some(idx) => error_details.remove(idx),
                None => Diagnostic::detail(&code),
            };
            diagnostic.severity = Severity::Error;
            diagnostic.message = message;
            out.push(diagnostic);
        }
    }
    for diagnostic in &mut out {
        locate(diagnostic, &sources);
    }
    out
}

/// Renders `diagnostics` as JSON Lines (empty string when there are none).
pub fn render_jsonl(diagnostics: &[Diagnostic], crate_root: Option<&Path>) -> String {
    diagnostics
        .iter()
        .map(|d| format!("{}\n", d.to_json(crate_root)))
        .collect()
}

/// Clears the sink when the outermost collecting call ends, even on panic.
struct SinkGuard;

impl Drop for SinkGuard {
    fn drop(&mut self) {
        SINK.with(|cell| {
            let mut slot = cell.borrow_mut();
            if let Some(sink) = slot.as_mut() {
                sink.depth = sink.depth.saturating_sub(1);
                if sink.depth == 0 {
                    *slot = None;
                }
            }
        });
    }
}

/// Runs `body`, and with `mode == Json` writes every diagnostic it produced to
/// `out_dir/rusty-bends-diagnostics.jsonl` (rewritten each run, empty when clean)
/// and prints its absolute path as a `cargo:warning`. Nested calls collect into the
/// outermost one.
pub fn collect<T>(
    mode: DiagnosticsMode,
    out_dir: &Path,
    crate_root: Option<&Path>,
    body: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    if mode == DiagnosticsMode::Off {
        return body();
    }
    let outermost = SINK.with(|cell| {
        let mut slot = cell.borrow_mut();
        let sink = slot.get_or_insert_with(Sink::default);
        sink.depth += 1;
        sink.depth == 1
    });
    let guard = SinkGuard;
    let result = body();
    if outermost {
        // Taking the sink resets its depth to 0, so the guard below clears it.
        let sink = SINK.with(|cell| cell.borrow_mut().as_mut().map(std::mem::take));
        if let Some(sink) = sink {
            let diagnostics = assemble(sink, result.as_ref().err().map(String::as_str));
            write_file(out_dir, crate_root, &diagnostics);
        }
    }
    drop(guard);
    result
}

fn write_file(out_dir: &Path, crate_root: Option<&Path>, diagnostics: &[Diagnostic]) {
    let path = out_dir.join(DIAGNOSTICS_FILE);
    let shown = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&path, render_jsonl(diagnostics, crate_root)));
    match written {
        Ok(()) => println!("cargo:warning=RustyBends diagnostics: {}", shown.display()),
        Err(e) => println!(
            "cargo:warning=RustyBends diagnostics: failed to write {}: {e}",
            shown.display()
        ),
    }
}

#[cfg(test)]
pub(crate) mod json_test {
    //! A minimal JSON parser for asserting on diagnostics output in tests.

    use std::collections::BTreeMap;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(BTreeMap<String, Json>),
    }

    impl Json {
        pub fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Obj(map) => map.get(key),
                _ => None,
            }
        }

        pub fn str(&self) -> Option<&str> {
            match self {
                Json::Str(s) => Some(s),
                _ => None,
            }
        }
    }

    pub fn parse(text: &str) -> Result<Json, String> {
        let chars: Vec<char> = text.chars().collect();
        let mut pos = 0;
        let value = parse_value(&chars, &mut pos)?;
        skip_ws(&chars, &mut pos);
        if pos != chars.len() {
            return Err(format!("trailing input at {pos}"));
        }
        Ok(value)
    }

    fn skip_ws(c: &[char], pos: &mut usize) {
        while *pos < c.len() && matches!(c[*pos], ' ' | '\t' | '\n' | '\r') {
            *pos += 1;
        }
    }

    fn expect(c: &[char], pos: &mut usize, want: char) -> Result<(), String> {
        if c.get(*pos) == Some(&want) {
            *pos += 1;
            Ok(())
        } else {
            Err(format!("expected '{want}' at {pos}"))
        }
    }

    fn parse_value(c: &[char], pos: &mut usize) -> Result<Json, String> {
        skip_ws(c, pos);
        match c.get(*pos) {
            Some('{') => {
                *pos += 1;
                let mut map = BTreeMap::new();
                skip_ws(c, pos);
                if c.get(*pos) == Some(&'}') {
                    *pos += 1;
                    return Ok(Json::Obj(map));
                }
                loop {
                    skip_ws(c, pos);
                    let key = parse_string(c, pos)?;
                    skip_ws(c, pos);
                    expect(c, pos, ':')?;
                    let value = parse_value(c, pos)?;
                    if map.insert(key.clone(), value).is_some() {
                        return Err(format!("duplicate key {key}"));
                    }
                    skip_ws(c, pos);
                    match c.get(*pos) {
                        Some(',') => *pos += 1,
                        Some('}') => {
                            *pos += 1;
                            return Ok(Json::Obj(map));
                        }
                        _ => return Err(format!("bad object at {pos}")),
                    }
                }
            }
            Some('[') => {
                *pos += 1;
                let mut items = Vec::new();
                skip_ws(c, pos);
                if c.get(*pos) == Some(&']') {
                    *pos += 1;
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(parse_value(c, pos)?);
                    skip_ws(c, pos);
                    match c.get(*pos) {
                        Some(',') => *pos += 1,
                        Some(']') => {
                            *pos += 1;
                            return Ok(Json::Arr(items));
                        }
                        _ => return Err(format!("bad array at {pos}")),
                    }
                }
            }
            Some('"') => parse_string(c, pos).map(Json::Str),
            Some('t') if c[*pos..].starts_with(&['t', 'r', 'u', 'e']) => {
                *pos += 4;
                Ok(Json::Bool(true))
            }
            Some('f') if c[*pos..].starts_with(&['f', 'a', 'l', 's', 'e']) => {
                *pos += 5;
                Ok(Json::Bool(false))
            }
            Some('n') if c[*pos..].starts_with(&['n', 'u', 'l', 'l']) => {
                *pos += 4;
                Ok(Json::Null)
            }
            Some(ch) if *ch == '-' || ch.is_ascii_digit() => {
                let start = *pos;
                while *pos < c.len() && matches!(c[*pos], '-' | '+' | '.' | 'e' | 'E' | '0'..='9') {
                    *pos += 1;
                }
                let s: String = c[start..*pos].iter().collect();
                s.parse().map(Json::Num).map_err(|e| format!("{s}: {e}"))
            }
            _ => Err(format!("unexpected input at {pos}")),
        }
    }

    fn parse_string(c: &[char], pos: &mut usize) -> Result<String, String> {
        expect(c, pos, '"')?;
        let mut out = String::new();
        loop {
            let ch = *c.get(*pos).ok_or("unterminated string")?;
            *pos += 1;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = *c.get(*pos).ok_or("bad escape")?;
                    *pos += 1;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{08}'),
                        'f' => out.push('\u{0c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let hex: String =
                                c.get(*pos..*pos + 4).ok_or("bad \\u")?.iter().collect();
                            *pos += 4;
                            let n = u32::from_str_radix(&hex, 16).map_err(|e| e.to_string())?;
                            out.push(char::from_u32(n).ok_or("bad code point")?);
                        }
                        other => return Err(format!("bad escape \\{other}")),
                    }
                }
                c if (c as u32) < 0x20 => return Err("raw control char in string".to_string()),
                c => out.push(c),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::json_test::{parse, Json};
    use super::*;

    #[test]
    fn json_string_escapes_quotes_backslashes_and_control_chars() {
        assert_eq!(json_string("plain"), "\"plain\"");
        assert_eq!(json_string("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_string("C:\\dir"), "\"C:\\\\dir\"");
        assert_eq!(json_string("l1\nl2\r\tx"), "\"l1\\nl2\\r\\tx\"");
        assert_eq!(json_string("\u{08}\u{0c}"), "\"\\b\\f\"");
        assert_eq!(json_string("\u{1b}[31m\u{0}"), "\"\\u001b[31m\\u0000\"");
        assert_eq!(json_string("\u{1f}"), "\"\\u001f\"");
        // Non-ASCII passes through as UTF-8, including characters JSON allows raw.
        assert_eq!(json_string("— ✗ λ 🦀"), "\"— ✗ λ 🦀\"");
        assert_eq!(json_string("\u{7f}"), "\"\u{7f}\"");
        for s in [
            "a\"b\\c\n\u{1}\u{1f} — 🦀",
            "",
            "\\\\\"\"",
            "[E_LAW_FALSE] law x is FALSE",
        ] {
            assert_eq!(
                parse(&json_string(s)).unwrap(),
                Json::Str(s.to_string()),
                "{s:?}"
            );
        }
    }

    #[test]
    fn diagnostic_json_omits_unknown_fields_and_relativizes_file() {
        let bare = Diagnostic::error("E_NO_BEND_FILES", "none found");
        assert_eq!(
            bare.to_json(None),
            "{\"version\":1,\"severity\":\"error\",\"code\":\"E_NO_BEND_FILES\",\"message\":\"none found\"}"
        );
        let root = Path::new("/work/app");
        let full = Diagnostic::warning(W_VERDICT_SKIPPED, "skipped")
            .with_file(&root.join("verified/x.bend"))
            .with_line(12)
            .with_law("l")
            .with_function("f")
            .with_counterexample(CounterexampleInfo {
                binds: vec![("a".to_string(), "3".to_string())],
                lhs: "4".to_string(),
                rhs: "5".to_string(),
                lhs_expr: "f(3)".to_string(),
                rhs_expr: "5".to_string(),
            });
        assert_eq!(
            full.to_json(Some(root)),
            "{\"version\":1,\"severity\":\"warning\",\"code\":\"W_VERDICT_SKIPPED\",\"message\":\"skipped\",\"file\":\"verified/x.bend\",\"line\":12,\"law\":\"l\",\"function\":\"f\",\"counterexample\":{\"binds\":[{\"name\":\"a\",\"value\":\"3\"}],\"lhs\":\"4\",\"rhs\":\"5\",\"lhs_expr\":\"f(3)\",\"rhs_expr\":\"5\"}}"
        );
        // A file outside the crate root stays as given.
        let outside = Diagnostic::error("E_X", "m").with_file(Path::new("/elsewhere/y.bend"));
        assert!(outside
            .to_json(Some(root))
            .contains("\"file\":\"/elsewhere/y.bend\""));
    }

    #[test]
    fn split_error_blocks_keeps_full_text_per_code() {
        let err = "law a: no counterexample up to 3 (5 cases checked)\n\n[E_BEND_CHECK_FAILED] 'bend x --check-only' failed:\nout\n[E_LAW_FALSE] law b is FALSE\n  x = 1\n\n";
        let blocks = split_error_blocks(err);
        assert_eq!(
            blocks,
            vec![
                (
                    "E_BEND_CHECK_FAILED".to_string(),
                    "law a: no counterexample up to 3 (5 cases checked)\n\n[E_BEND_CHECK_FAILED] 'bend x --check-only' failed:\nout".to_string()
                ),
                (
                    "E_LAW_FALSE".to_string(),
                    "[E_LAW_FALSE] law b is FALSE\n  x = 1".to_string()
                ),
            ]
        );
        assert_eq!(
            split_error_blocks("No such file or directory (os error 2)"),
            vec![(
                UNCLASSIFIED_CODE.to_string(),
                "No such file or directory (os error 2)".to_string()
            )]
        );
        assert_eq!(code_of("[E_X1] m"), Some("E_X1"));
        assert_eq!(code_of("[e_lower] m"), None);
        assert_eq!(code_of("[W_X] m"), None);
        assert_eq!(code_of("x [E_X] m"), None);
    }

    #[test]
    fn collect_is_inert_when_off_and_nests_when_on() {
        let dir = std::env::temp_dir().join(format!(
            "rb_diag_unit_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let off: Result<(), String> = collect(DiagnosticsMode::Off, &dir, None, || {
            assert!(!is_active());
            warn(Diagnostic::warning("W_X", "ignored"));
            Err("[E_X] boom".to_string())
        });
        assert!(off.is_err());
        assert!(!dir.join(DIAGNOSTICS_FILE).exists());

        let on: Result<(), String> = collect(DiagnosticsMode::Json, &dir, None, || {
            warn(Diagnostic::warning("W_X", "outer"));
            collect(DiagnosticsMode::Json, &dir, None, || {
                note_error(Diagnostic::detail("E_Y").with_law("second"));
                note_error(Diagnostic::detail("E_Y").with_law("first"));
                Ok(())
            })?;
            Err("[E_Y] one\n\n[E_Y] two".to_string())
        });
        assert!(on.is_err());
        assert!(
            !is_active(),
            "sink must be cleared after the outermost call"
        );
        let text = fs::read_to_string(dir.join(DIAGNOSTICS_FILE)).unwrap();
        let records: Vec<Json> = text.lines().map(|l| parse(l).unwrap()).collect();
        assert_eq!(records.len(), 3, "{text}");
        assert_eq!(records[0].get("code").and_then(Json::str), Some("W_X"));
        assert_eq!(
            records[1].get("message").and_then(Json::str),
            Some("[E_Y] one")
        );
        assert_eq!(records[1].get("law").and_then(Json::str), Some("second"));
        assert_eq!(records[2].get("law").and_then(Json::str), Some("first"));
        let _ = fs::remove_dir_all(&dir);
    }
}

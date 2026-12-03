//! Long-form explanations of the bracketed `[E_...]` error codes the build reports,
//! shown by `rusty-bends-laws --explain <CODE>` (like `rustc --explain`).
//!
//! Each entry says what the error means, the usual fix, and, where one exists, the
//! tempting shortcut that only hides the problem. Coding agents tend to do what error
//! text tells them, so the "Do not" sections matter as much as the fixes.
//!
//! Every code the crate emits must have an entry here; a test scans the crate's own
//! sources and fails `cargo test` when one is missing.

/// Prefix of the line [`with_explain`] appends to an error message.
pub const EXPLAIN_LINE_PREFIX: &str = "  explain: rusty-bends-laws --explain ";

macro_rules! explanations {
    ($( $code:literal : $summary:literal => $body:literal )*) => {
        const CODES: &[&str] = &[$($code),*];
        const ENTRIES: &[(&str, &str, &str)] = &[
            $(($code, $summary, concat!($code, ": ", $summary, "\n\n", $body))),*
        ];
    };
}

explanations! {
"E_LAW_VACUOUS": "a new law does not catch broken code, or never reaches its conclusion" =>
"What it means:
  Before a new law is sealed, RustyBends breaks the functions it depends on
  (mutants) and evaluates the law on sampled inputs. Either no broken version
  made the law fail (it caught 0 mutants), or no sampled input satisfied the
  law's hypotheses, so its conclusion was never checked.

Usual fix:
  - 0 mutants caught: make the law say something the code could get wrong.
    Quantify over inputs and compare against an independent statement:
      # weak:   {inc(2n) == inc(2n) : Nat}
      law inc_adds_one:
        for n: Nat
        {inc(n) == Nat.add(n, 1n) : Nat}
  - Never reaches its conclusion: check that the hypotheses can hold together
    (a law assuming something impossible proves nothing). Only if they hold
    just for inputs outside the sampled pool, add '# unchecked: <specific why>'
    above 'law <name>:' and say so to a human reviewer.

Do not:
  - Add '# unchecked:' to silence this. It does not apply to the 0-caught form,
    and on contradictory hypotheses it hides a law that proves nothing.
  - Delete the law, or weaken it further. RUSTY_BENDS_UPDATE_LAWS does not
    bypass this check either.
"

"E_LAW_UNCHECKED": "a new law is in a form the mutation checker cannot evaluate" =>
"What it means:
  A new law uses a form RustyBends cannot evaluate on concrete inputs ('exs',
  a 'where' refinement, a goal without '==', or a clause it cannot parse), so
  nobody can confirm it catches broken code.

Usual fix:
  Rewrite it in a supported form: 'for x: T' binders, optional
  '{a == b : T} ->' hypotheses, and an equality goal '{lhs == rhs : T}'.
  A comparison becomes an equality on Bool:
    law cap_respected:
      for n: Nat
      {Nat.is_le(clamp(n), 10n) == True{} : Bool}
  If it truly cannot be evaluated, add '# unchecked: <specific why>' directly
  above 'law <name>:'. It is stored in rusty-bends.lock and shown in the law
  listing, so a human reviewer sees the exemption.

Do not:
  - Add '# unchecked:' with a vague reason when the law could be rewritten.
  - Replace the law with a weaker evaluable one that promises less, or
    delete it.
"

"E_LAW_FALSE": "a law is false for the current code: concrete inputs give lhs != rhs" =>
"What it means:
  Bend could not check a proof, so RustyBends evaluated the law with the
  emitted Rust and found inputs where the two sides differ. The message shows
  the inputs and both values. The code and the law disagree.

Usual fix:
  - Usually the function is wrong: fix it so the law holds for those inputs,
    then for all inputs.
  - If the law is unlocked and the specification really changed, revise the
    law and its '# promise:' together.
  - If the law is locked, the message says 'stop: the law is locked'. A locked
    law is an agreed guarantee: fix the code, or ask a human whether the
    guarantee should change.

Do not:
  - Edit the law to match whatever the code returns.
  - Add a hypothesis that excludes the counterexample, or special-case the
    reported inputs in the function.
  - Delete the law, or move the function out of verified/.
"

"E_LAW_LOCK_TAMPERED": "a locked law was modified or deleted" =>
"What it means:
  rusty-bends.lock records a hash of every accepted law. A locked law's
  statement no longer matches its hash (it was edited, weakened, renamed or
  deleted), or a lock line is malformed. Comments, whitespace and import
  aliases do not count; only the law itself does.

Usual fix:
  1. Look at the change: git diff verified/ rusty-bends.lock
  2. Restore the original law statement (or the lock line).
  3. If the guarantee really must change, that is a human decision. A human
     runs 'RUSTY_BENDS_UPDATE_LAWS=<name> cargo check' for just that law and
     reviews the diff of rusty-bends.lock before committing it.

Do not:
  - Run RUSTY_BENDS_UPDATE_LAWS=1 (or =<name>) yourself to re-seal the law.
    That approves the weaker law without review.
  - Hand-edit hashes in rusty-bends.lock, or delete the lock file.
  - Rename the law, or move its code out of verified/, to dodge the lock.
"

"E_LAW_NO_PROMISE": "a new law has no '# promise:' comment above it" =>
"What it means:
  Every new law needs a plain-English '# promise:' line directly above
  'law <name>:', so reviewers can read what it guarantees without reading
  Bend. The text is stored in rusty-bends.lock and shown in the law listing.

Usual fix:
  Add one accurate sentence (and optionally a '# harm:' line) with no blank
  line between it and the law:
    # promise: a deposit never lowers the balance
    # harm: customer funds could silently shrink
    law deposit_monotone:
      ...

Do not:
  - Write a vague or untrue promise ('works', 'law holds', 'TODO'). The promise
    is what a human approves; it must say exactly what the law states.
"

"E_LAW_DUPLICATE": "two laws share a name" =>
"What it means:
  Two 'law' declarations (in one file or across verified/) have the same name.
  rusty-bends.lock keys laws by name, so the second would silently shadow the
  first.

Usual fix:
  Give the new law a different, descriptive name. If one copy is an
  accidental duplicate of the other, keep the one that matches the lock.

Do not:
  - Delete or rename the copy that is already in rusty-bends.lock; that trips
    E_LAW_LOCK_TAMPERED and drops a sealed guarantee.
"

"E_LAW_NOT_FOUND": "RUSTY_BENDS_UPDATE_LAWS names a law that does not exist" =>
"What it means:
  RUSTY_BENDS_UPDATE_LAWS=<name>[,<name>...] named a law that is neither in
  verified/ nor in rusty-bends.lock.

Usual fix:
  Check the spelling against the law listing ('rusty-bends-laws [dir]'). Names
  are exact and comma-separated, with no 'law' prefix.

Do not:
  - Switch to RUSTY_BENDS_UPDATE_LAWS=1 to get past it. That re-seals every
    law, not just the one you meant.
"

"E_LAW_UPDATE_FORBIDDEN": "RUSTY_BENDS_UPDATE_LAWS is set in a build that forbids lock updates" =>
"What it means:
  RUSTY_BENDS_UPDATE_LAWS was set in a build with RUSTY_BENDS_FORBID_UPDATE=1
  (usually CI). That build may not seal new laws, re-accept edited ones,
  remove deleted ones, or reword lock comments. It stopped before reading or
  writing rusty-bends.lock.

Usual fix:
  Unset RUSTY_BENDS_UPDATE_LAWS in that environment. Update the lock on a
  developer machine (RUSTY_BENDS_UPDATE_LAWS=<name> cargo check, or =comments),
  commit rusty-bends.lock, and have a human review its diff.

Do not:
  - Remove RUSTY_BENDS_FORBID_UPDATE from CI to get past it.
  - Run the update in a CI step and commit its output without review.
"

"E_UNCHECKED_LIMIT": "more new '# unchecked:' markers than RUSTY_BENDS_MAX_UNCHECKED allows" =>
"What it means:
  More laws carry a new '# unchecked:' marker than RUSTY_BENDS_MAX_UNCHECKED
  allows. A marker is new unless rusty-bends.lock already records it for the
  same, unchanged law statement: a new law with a marker, a locked law that
  gained one, or a re-accepted law whose statement changed. Each marker
  exempts its law from the mutation check, so the build cannot show the law
  catches broken code.

Usual fix:
  Rewrite the law in a form the mutation checker can evaluate ('for' binders,
  '==' goals) and drop the marker. If it truly cannot be evaluated, have a
  human accept it locally (RUSTY_BENDS_UPDATE_LAWS=<name> for a new law,
  =comments for a locked one) and review the rusty-bends.lock diff. Once the
  lock records the marker, it no longer counts.

Do not:
  - Raise or unset RUSTY_BENDS_MAX_UNCHECKED to get past it.
  - Weaken the law so it no longer needs checking.
"

"E_BEND_CHECK_FAILED": "bend --check-only or --verdict rejected a file" =>
"What it means:
  The real Bend 2 checker failed on a .bend file: a type error, a proof that
  does not check, a failed Lean '--verdict' cross-check, or 'SOME PROOFS FAIL'
  in its output. If the message starts with 'no counterexample up to ...', the
  law is probably true and the proof is what failed.

Usual fix:
  - Read Bend's own message below the code; it names the def and the goal.
  - Fix the type error or complete the proof. BEND_GUIDE.md covers the
    supported syntax; nat_lemmas.bend has ready-made Nat lemmas.
  - Under BEND_VERDICT=require, a missing Lean install fails here too:
    install Lean (elan) so '--verdict' can run.

Do not:
  - Set BEND_VERDICT=off, or change BEND_BIN / BEND_CHECK_FLAG /
    BEND_VERDICT_FLAG, to skip the check.
  - Mark the def '@unsafe' or 'def f?(...)' (rejected by E_UNCHECKED_DEF).
  - Weaken or delete the law so its proof becomes trivial.
"

"E_BEND_NO_VERDICT": "bend exited 0 but did not print 'ALL PROOFS CHECK'" =>
"What it means:
  A zero exit status alone never counts as a proof. The 'bend' run succeeded
  but its output lacked the 'ALL PROOFS CHECK' verdict line, so the binary or
  the flags are not the real Bend 2 checker.

Usual fix:
  Point BEND_BIN at a real Bend 2 binary (or unset it to use ~/.bend/bin/bend)
  and leave BEND_CHECK_FLAG / BEND_VERDICT_FLAG at --check-only / --verdict.

Do not:
  - Use a wrapper script or stub that prints 'ALL PROOFS CHECK'. That turns
    off every proof in the build.
"

"E_BEND_MISSING": "the bend binary could not be run" =>
"What it means:
  RustyBends could not start 'bend' (not installed, not executable, or BEND_BIN
  points to a missing file).

Usual fix:
  Install Bend 2 (2.0.40 or later) to ~/.bend/bin, put 'bend' on PATH, or set
  BEND_BIN=/path/to/bend. Then rebuild.
"

"E_BEND_VERSION_MISMATCH": "the installed Bend does not match bend.pin" =>
"What it means:
  bend.pin (or BEND_PIN_VERSION) names a Bend version, and 'bend version'
  reports a different one. Proofs are only trusted against the pinned checker.

Usual fix:
  Install the pinned Bend 2 release. If the project means to upgrade, change
  bend.pin in its own commit, rebuild everything, and have it reviewed.

Do not:
  - Edit bend.pin or set BEND_PIN_VERSION to whatever happens to be installed
    just to make this build pass.
"

"E_BEND_VERSION_QUERY": "a Bend version pin is set but 'bend version' failed" =>
"What it means:
  A version pin is active, and neither 'bend version' nor 'bend --version'
  succeeded, so the installed version could not be compared with the pin.

Usual fix:
  Set BEND_BIN to a working Bend 2 binary and check that 'bend version' runs
  in the same environment Cargo uses.

Do not:
  - Remove bend.pin / BEND_PIN_VERSION to get past a broken install. Dropping
    the pin is a project decision, not a fix.
"

"E_UNCHECKED_DEF": "a def in verified/ is trusted by Bend without being checked" =>
"What it means:
  A def is '@unsafe', uses the 'def f?(...)' shorthand, or has a foreign body
  ('import \"file.c\"'). Bend reads only its type, never its code, so it cannot
  be part of a verified build.

Usual fix:
  Give it an ordinary checked body. If it is genuinely I/O or platform code,
  implement it in the Rust shell instead and keep only pure logic in
  verified/; no law may then claim anything about it.

Do not:
  - Keep a law about the function while moving its real code out of verified/.
    The law would then cover code that does not ship.
"

"E_IMPORT_OUTSIDE_VERIFIED": "a .bend file imports something outside verified/" =>
"What it means:
  An 'import' reads a '../' path, an absolute path, a symlink out of the
  directory, a non-.bend file, a missing file, or a BendHub package. The lock,
  the checker and the emitter must all see the same files, so only
  'import Base' and .bend files inside verified/ are allowed.

Usual fix:
  Copy the file into verified/ and import it by a path inside it:
    import shared.bend as S

Do not:
  - Replace the import with an '@unsafe' or foreign stub of the same function.
"

"E_NAME_COLLISION": "two files or two types declare the same name" =>
"What it means:
  Bend gives each file its own namespace, but RustyBends emits all of
  verified/ into one Rust module. Two top-level defs, types or laws in
  different files, or two constructors of different types, share a name, so
  one would replace the other.

Usual fix:
  Rename one of them (and its uses). Prefer renaming a def, type or
  constructor over a law.

Do not:
  - Rename or delete a law that is already in rusty-bends.lock; that trips
    E_LAW_LOCK_TAMPERED. Rename the def or type instead.
"

"E_EMIT_UNSUPPORTED_PATTERN": "a match pattern the Rust emitter cannot translate" =>
"What it means:
  A 'case' pattern is outside what the emitter supports: a nested Nat pattern
  other than successor sugar, a Nat literal beyond u64, or a constructor
  pattern with an invalid head.

Usual fix:
  Use the supported forms and nest a second match for anything deeper:
    match n:
      case 0n:
        ...
      case 1n+p:
        ...
  Constructor patterns are 'Ctor{a, b}'. If Bend accepts the form and you
  believe the emitter should too, open an issue with a minimal reproducer.

Do not:
  - Move the function out of verified/ into hand-written Rust to avoid the
    emitter. Its laws would then no longer cover the code that ships.
"

"E_EMIT_UNSUPPORTED": "an expression the Rust emitter cannot translate as written" =>
"What it means:
  The emitter met a construct it cannot turn into Rust in this position. The
  message names it. Today this is a bitwise or shift operator ('.&.', '.|.',
  '.^.', '<<', '>>') without a fixed-width type.

Usual fix:
  Add the fixed-width annotation the message suggests:
    def low_bits(x: U32) -> U32:
      (x .&. 255 : U32)

Do not:
  - Move the function out of verified/ to avoid the emitter.
"

"E_EMIT_SYNTAX": "a def header or type variant the emitter cannot parse" =>
"What it means:
  A def header or a type variant is malformed for the emitter: a missing ':'
  or '(', an unclosed '(' or variant, or a parameter without a name.

Usual fix:
  Follow the header form 'def name(x: T, y: U) -> R:' and variant form
  'Ctor{field: T}', and compare with BEND_GUIDE.md. Bend's own checker usually
  reports the same problem with more detail.
"

"E_EMIT_EMPTY_BODY": "a runtime def has no body" =>
"What it means:
  A def that is not an erased proof or type helper has no body lines, so there
  is nothing to emit.

Usual fix:
  Write the body on the lines below the header, indented under it. A body
  that is not indented, or a stray blank header, is the usual cause.
"

"E_MUTANT_BUILD": "generated mutants did not compile (a RustyBends bug)" =>
"What it means:
  The mutation checker produced mutants of a law's functions that rustc
  rejected, so the law could not be mutation-checked. This is a bug in
  RustyBends, not in the law. It fails the build for new laws and is a
  warning for locked laws.

Usual fix:
  Open an issue with a minimal .bend reproducer (neutral names) and the full
  message, including the first failing mutant and the rustc error. Until it
  is fixed, restating the function differently may avoid the bad mutant.

Do not:
  - Weaken, delete, or '# unchecked:' the law to make the error go away.
"

"E_NO_VERIFIED_DIR": "the verified directory does not exist" =>
"What it means:
  The directory passed to verify_and_emit / verify_dir (or to rusty-bends-laws)
  does not exist or cannot be resolved. Relative paths are resolved from the
  crate root, where build.rs runs.

Usual fix:
  Create the directory (usually 'verified/' next to Cargo.toml) with your .bend
  files, or pass the correct path.
"

"E_NO_BEND_FILES": "the verified directory contains no .bend files" =>
"What it means:
  The verified directory exists but has no .bend files under it, so there is
  nothing to check or emit.

Usual fix:
  Add the .bend files (or fix the path given to verify_and_emit /
  rusty-bends-laws).

Do not:
  - Remove the rusty_bends_build call from build.rs, or add a placeholder file
    while the real logic lives elsewhere.
"

"E_NAT_LEMMAS_WRITE": "write_nat_lemmas could not write nat_lemmas.bend" =>
"What it means:
  rusty_bends_build::write_nat_lemmas could not create the target directory or
  write nat_lemmas.bend into it (permissions, a read-only checkout, or a bad
  path).

Usual fix:
  Make the directory writable, or commit nat_lemmas.bend
  (rusty_bends_build::NAT_LEMMAS_BEND) into verified/ yourself and drop the
  write_nat_lemmas call.
"
}

/// Normalizes `code` to the `E_UPPER_CASE` form: surrounding brackets and
/// whitespace are ignored and letters are uppercased.
fn normalize(code: &str) -> String {
    code.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim()
        .to_ascii_uppercase()
}

fn entry(code: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    let wanted = normalize(code);
    ENTRIES.iter().find(|(c, _, _)| *c == wanted)
}

/// The long explanation of `code` (`E_LAW_VACUOUS`, `[e_law_vacuous]`, ...), or
/// `None` when the code is unknown.
pub fn explain(code: &str) -> Option<&'static str> {
    entry(code).map(|(_, _, text)| *text)
}

/// The one-line meaning of `code`, or `None` when the code is unknown.
pub fn summary(code: &str) -> Option<&'static str> {
    entry(code).map(|(_, summary, _)| *summary)
}

/// Every documented error code, in the order `--explain` lists them.
pub fn codes() -> &'static [&'static str] {
    CODES
}

/// The bracketed `[E_...]` codes in `text`, in order of first appearance, without
/// repeats. Codes need not be documented.
pub fn bracketed_codes(text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("[E_") {
        let after = &rest[start + 1..];
        let len = after
            .find(|c: char| !(c.is_ascii_uppercase() || c == '_'))
            .unwrap_or(after.len());
        let code = &after[..len];
        if after[len..].starts_with(']') && code.len() > 2 && !found.iter().any(|f| f == code) {
            found.push(code.to_string());
        }
        rest = after;
    }
    found
}

/// Appends `  explain: rusty-bends-laws --explain E_X` to `msg` once for each
/// documented code it reports, unless that line is already there. Existing text is
/// kept as is, apart from trailing newlines.
pub fn with_explain(msg: &str) -> String {
    let missing: Vec<String> = bracketed_codes(msg)
        .into_iter()
        .filter(|code| explain(code).is_some())
        .map(|code| format!("{EXPLAIN_LINE_PREFIX}{code}"))
        .filter(|line| !msg.lines().any(|l| l == line))
        .collect();
    if missing.is_empty() {
        return msg.to_string();
    }
    let mut out = msg.trim_end_matches(['\n', '\r']).to_string();
    for line in missing {
        out.push('\n');
        out.push_str(&line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every source file of this crate that can report an error code. `explain.rs`
    /// itself is left out: it names every code by design.
    const SOURCES: &[(&str, &str)] = &[
        ("lib.rs", include_str!("lib.rs")),
        ("lock.rs", include_str!("lock.rs")),
        ("emit.rs", include_str!("emit.rs")),
        ("mutate.rs", include_str!("mutate.rs")),
        ("law_test.rs", include_str!("law_test.rs")),
        ("coverage.rs", include_str!("coverage.rs")),
        (
            "bin/rusty-bends-laws.rs",
            include_str!("bin/rusty-bends-laws.rs"),
        ),
    ];

    #[test]
    fn every_emitted_error_code_has_an_explanation() {
        let mut emitted = Vec::new();
        for (file, text) in SOURCES {
            for code in bracketed_codes(text) {
                assert!(
                    explain(&code).is_some(),
                    "{file} reports [{code}] but explain.rs has no entry for it; add one"
                );
                if !emitted.contains(&code) {
                    emitted.push(code);
                }
            }
        }
        for code in codes() {
            assert!(
                emitted.iter().any(|e| e == code),
                "explain.rs documents {code}, which no source file reports; remove the entry"
            );
        }
    }

    #[test]
    fn entries_are_complete_and_tight() {
        assert_eq!(CODES.len(), ENTRIES.len());
        for (code, summary, text) in ENTRIES {
            assert!(code.starts_with("E_"), "{code}");
            assert!(!summary.is_empty() && !summary.contains('\n'), "{code}");
            assert!(text.starts_with(&format!("{code}: {summary}\n")), "{code}");
            assert!(text.contains("What it means:"), "{code}");
            assert!(text.contains("Usual fix:"), "{code}");
            let lines = text.lines().count();
            assert!((8..=32).contains(&lines), "{code} has {lines} lines");
            assert_eq!(
                CODES.iter().filter(|c| *c == code).count(),
                1,
                "{code} is listed twice"
            );
        }
    }

    #[test]
    fn explain_accepts_brackets_and_any_case() {
        let plain = explain("E_LAW_VACUOUS").expect("known code");
        assert_eq!(explain("[E_LAW_VACUOUS]"), Some(plain));
        assert_eq!(explain("e_law_vacuous"), Some(plain));
        assert_eq!(explain(" [e_Law_Vacuous] "), Some(plain));
        assert!(plain.contains("Do not:"));
        assert_eq!(explain("E_NOPE"), None);
        assert_eq!(explain(""), None);
        assert!(summary("E_LAW_FALSE").is_some());
    }

    #[test]
    fn with_explain_appends_one_line_per_distinct_code() {
        let msg = "[E_LAW_FALSE] law a is FALSE\n  x = 1\n\n[E_LAW_FALSE] law b is FALSE\n\n[E_BEND_CHECK_FAILED] 'bend f --check-only' failed:\nout\n";
        let out = with_explain(msg);
        assert!(out.starts_with(msg.trim_end()));
        let tail: Vec<&str> = out.lines().rev().take(2).collect();
        assert_eq!(
            tail,
            vec![
                "  explain: rusty-bends-laws --explain E_BEND_CHECK_FAILED",
                "  explain: rusty-bends-laws --explain E_LAW_FALSE",
            ]
        );
        assert_eq!(out.matches("--explain E_LAW_FALSE").count(), 1);
        // Idempotent, and untouched when no documented code is present.
        assert_eq!(with_explain(&out), out);
        assert_eq!(with_explain("plain failure"), "plain failure");
        assert_eq!(
            with_explain("rustc: error[E0308]: mismatched types"),
            "rustc: error[E0308]: mismatched types"
        );
    }
}

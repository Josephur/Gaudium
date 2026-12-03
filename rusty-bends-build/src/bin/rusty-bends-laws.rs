use std::env;
use std::path::{Path, PathBuf};
use std::process;

fn infer_crate_root(verified_dir: &Path) -> Option<PathBuf> {
    let parent = match verified_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    if rusty_bends_build::coverage::has_rust_source_dirs(&parent) {
        Some(parent)
    } else {
        None
    }
}

/// `--explain [CODE]`: the long explanation of one error code, or every code with
/// its one-line meaning when `code` is `None`.
fn explain_cli(code: Option<&str>) -> Result<Vec<String>, (i32, String)> {
    use rusty_bends_build::explain;
    let list = || {
        explain::codes()
            .iter()
            .map(|c| format!("{c:<28} {}", explain::summary(c).unwrap_or("")))
            .collect::<Vec<_>>()
    };
    match code {
        None => Ok(list()),
        Some(code) => match explain::explain(code) {
            Some(text) => Ok(text.lines().map(ToOwned::to_owned).collect()),
            None => {
                let mut msg = vec![format!("unknown error code '{code}'. Known codes:")];
                msg.extend(list().into_iter().map(|l| format!("  {l}")));
                Err((2, msg.join("\n")))
            }
        },
    }
}

fn run_cli(args: &[String]) -> Result<Vec<String>, (i32, String)> {
    run_cli_unexplained(args)
        .map_err(|(code, msg)| (code, rusty_bends_build::explain::with_explain(&msg)))
}

fn run_cli_unexplained(args: &[String]) -> Result<Vec<String>, (i32, String)> {
    let mut coverage_mode = false;
    let mut no_rust_scan = false;
    let mut crate_root: Option<PathBuf> = None;
    let mut dir_arg: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                return Ok(vec![
                    "Usage: rusty-bends-laws [--coverage [--crate-root DIR | --no-rust-scan]] [VERIFIED_DIR]".to_string(),
                    "       rusty-bends-laws --explain [CODE]".to_string(),
                    "Lists every Bend 2 law as '<name>: <promise>', or with --coverage lists".to_string(),
                    "which emitted functions each law reaches and which laws name only uncalled functions.".to_string(),
                    "--explain CODE prints what a build error code (such as E_LAW_VACUOUS) means,".to_string(),
                    "how to fix it, and which shortcuts only hide it; --explain alone lists every code.".to_string(),
                ]);
            }
            "--explain" => return explain_cli(args.get(i + 1).map(String::as_str)),
            _ if arg.starts_with("--explain=") => {
                return explain_cli(Some(&arg["--explain=".len()..]));
            }
            "--coverage" => coverage_mode = true,
            "--no-rust-scan" => no_rust_scan = true,
            "--crate-root" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err((2, "Missing argument for --crate-root".to_string()));
                };
                crate_root = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--crate-root=") => {
                let val = &arg["--crate-root=".len()..];
                crate_root = Some(PathBuf::from(val));
            }
            _ if arg.starts_with('-') => {
                return Err((2, format!("Unknown option '{arg}' (see --help)")));
            }
            _ => {
                if dir_arg.is_some() {
                    return Err((2, format!("Unexpected extra argument '{arg}'")));
                }
                dir_arg = Some(PathBuf::from(arg));
            }
        }
        i += 1;
    }

    let dir = dir_arg.unwrap_or_else(|| PathBuf::from("verified"));
    if !dir.exists() {
        return Err((
            1,
            format!(
                "[E_NO_VERIFIED_DIR] Directory '{}' does not exist.",
                dir.display()
            ),
        ));
    }

    let mut files = Vec::new();
    if let Err(err) = rusty_bends_build::collect_bend_files(&dir, &mut files) {
        return Err((1, format!("Failed to scan '{}': {err}", dir.display())));
    }
    files.sort();
    if files.is_empty() {
        return Err((
            1,
            format!(
                "[E_NO_BEND_FILES] No .bend files found under '{}'.",
                dir.display()
            ),
        ));
    }

    if coverage_mode {
        let root_opt = if no_rust_scan {
            None
        } else if crate_root.is_some() {
            crate_root
        } else {
            infer_crate_root(&dir)
        };
        let report = rusty_bends_build::coverage::analyze_coverage_dir(&dir, root_opt.as_deref())
            .map_err(|err| (1, format!("Failed to analyze coverage: {err}")))?;
        return Ok(rusty_bends_build::coverage::format_coverage_report(&report));
    }

    let laws = rusty_bends_build::lock::extract_canonical_laws(&files)
        .map_err(|err| (1, format!("Failed to extract laws: {err}")))?;
    let listing = rusty_bends_build::lock::format_law_list(&laws);
    if listing.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(listing.lines().map(ToOwned::to_owned).collect())
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match run_cli(&args) {
        Ok(lines) => {
            for line in lines {
                println!("{line}");
            }
        }
        Err((code, msg)) => {
            eprintln!("{msg}");
            process::exit(code);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static BSEQ: AtomicUsize = AtomicUsize::new(0);

    fn tmp_dir(tag: &str) -> PathBuf {
        let n = BSEQ.fetch_add(1, Ordering::SeqCst);
        let dir = env::temp_dir().join(format!("rb_laws_bin_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("verified")).unwrap();
        fs::create_dir_all(dir.join("src")).unwrap();
        dir
    }

    #[test]
    fn cli_coverage_flag_infers_crate_root_and_supports_no_rust_scan() {
        let root = tmp_dir("cov_cli");
        fs::write(
            root.join("verified/ledger.bend"),
            r#"import Base

def order_fits(+used: Nat, +want: Nat, +cap: Nat) -> Bool:
  Nat.is_le(want, Nat.sub(cap, used))

def order_fits_spec(+used: Nat, +want: Nat, +cap: Nat) -> Bool:
  Nat.is_le(Nat.add(used, want), cap)

# promise: an empty order always fits
law order_fits_empty:
  for +cap: Nat
  {order_fits_spec(0n, 0n, cap) == True{} : Bool}
"#,
        )
        .unwrap();
        fs::write(
            root.join("src/main.rs"),
            "fn main() { let _ = verified::order_fits(3, 4, 10); }\n",
        )
        .unwrap();

        let verified_str = root.join("verified").to_string_lossy().into_owned();

        // Default listing mode unchanged.
        let list_out = run_cli(std::slice::from_ref(&verified_str)).unwrap();
        assert_eq!(
            list_out,
            vec!["order_fits_empty: an empty order always fits"]
        );

        // --coverage infers `root` from `root/verified` because `root/src` exists.
        let cov_out = run_cli(&["--coverage".to_string(), verified_str.clone()]).unwrap();
        assert!(
            cov_out
                .iter()
                .any(|l| l.contains("uncovered functions]: order_fits")),
            "{cov_out:?}"
        );
        assert!(
            cov_out
                .iter()
                .any(|l| l.contains("[law order_fits_empty]: names only functions not mentioned in Rust sources: order_fits_spec")),
            "{cov_out:?}"
        );

        // --no-rust-scan omits Rust call-site scanning.
        let no_rust = run_cli(&[
            "--coverage".to_string(),
            "--no-rust-scan".to_string(),
            verified_str,
        ])
        .unwrap();
        assert!(!no_rust.iter().any(|l| l.contains("rust=")), "{no_rust:?}");

        let _ = fs::remove_dir_all(&root);
    }

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn cli_explain_prints_known_codes_in_any_spelling() {
        let plain = run_cli(&args(&["--explain", "E_LAW_VACUOUS"])).unwrap();
        assert!(plain[0].starts_with("E_LAW_VACUOUS: "), "{plain:?}");
        assert!(plain.iter().any(|l| l == "What it means:"), "{plain:?}");
        assert!(plain.iter().any(|l| l == "Do not:"), "{plain:?}");
        assert_eq!(
            run_cli(&args(&["--explain", "[E_LAW_VACUOUS]"])).unwrap(),
            plain
        );
        assert_eq!(
            run_cli(&args(&["--explain", "e_law_vacuous"])).unwrap(),
            plain
        );
        assert_eq!(
            run_cli(&args(&["--explain=[e_law_vacuous]"])).unwrap(),
            plain
        );
    }

    #[test]
    fn cli_explain_rejects_unknown_codes_and_lists_known_ones() {
        let (code, msg) = run_cli(&args(&["--explain", "E_NOT_A_CODE"])).unwrap_err();
        assert_eq!(code, 2);
        assert!(msg.contains("unknown error code 'E_NOT_A_CODE'"), "{msg}");
        assert!(msg.contains("E_LAW_LOCK_TAMPERED"), "{msg}");

        let listing = run_cli(&args(&["--explain"])).unwrap();
        assert_eq!(listing.len(), rusty_bends_build::explain::codes().len());
        assert!(
            listing
                .iter()
                .any(|l| l.starts_with("E_LAW_FALSE ") && l.contains("lhs != rhs")),
            "{listing:?}"
        );

        let help = run_cli(&args(&["--help"])).unwrap();
        assert!(help.iter().any(|l| l.contains("--explain")), "{help:?}");
    }

    #[test]
    fn cli_errors_end_with_an_explain_line() {
        let missing = env::temp_dir().join(format!("rb_laws_bin_missing_{}", std::process::id()));
        let (code, msg) = run_cli(&[missing.to_string_lossy().into_owned()]).unwrap_err();
        assert_eq!(code, 1);
        assert!(msg.starts_with("[E_NO_VERIFIED_DIR] Directory '"), "{msg}");
        assert_eq!(
            msg.lines().last(),
            Some("  explain: rusty-bends-laws --explain E_NO_VERIFIED_DIR")
        );
    }
}

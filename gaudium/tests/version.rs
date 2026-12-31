//! `gaudium --version` names the crate version, which is the version a release tag must carry.

#[path = "support/bin_path.rs"]
mod bin_path;

use gaudium_base::process::Command;

fn version_output(flag: &str) -> String {
    let out = Command::new(bin_path::gaudium())
        .arg(flag)
        .output()
        .expect("gaudium runs");
    assert!(out.status.success(), "gaudium {flag} failed: {:?}", out.status);
    String::from_utf8(out.stdout).expect("the version line is UTF-8")
}

#[test]
fn version_flag_prints_the_crate_version() {
    let want = format!("gaudium {}", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let line = version_output(flag);
        let line = line.trim_end();
        // a release build adds " (<commit>)" after the version
        assert!(
            line == want || line.starts_with(&format!("{want} (")),
            "`gaudium {flag}` printed {line:?}, expected {want:?}"
        );
        assert_eq!(line.lines().count(), 1, "one line only: {line:?}");
    }
}

#[test]
fn every_version_surface_reflects_build_commit() {
    let plain = env!("CARGO_PKG_VERSION");
    let expected_bin = match option_env!("GAUDIUM_BUILD_COMMIT").map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => format!("gaudium {plain} ({c})"),
        None => format!("gaudium {plain}"),
    };
    for flag in ["--version", "-V"] {
        assert_eq!(version_output(flag).trim_end(), expected_bin);
    }
    // Setting the commit once at startup populates `gaudium::version()` used by `--version`,
    // `/props`, `/gaudium/engine`, and `/ui/version.json`; later calls do not overwrite it.
    gaudium::set_build_commit(Some(" deadbeef1234\n"));
    assert_eq!(gaudium::version(), format!("{plain} (deadbeef1234)"));
    gaudium::set_build_commit(Some("other"));
    assert_eq!(gaudium::version(), format!("{plain} (deadbeef1234)"));
}

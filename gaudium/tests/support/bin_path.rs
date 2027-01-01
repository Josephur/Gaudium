//! Locates built engine and Rapid binaries for integration tests (#1298).
//!
//! Under Cargo, `option_env!("CARGO_BIN_EXE_...")` supplies the binary path built for the test
//! run. Outside Cargo (for example under an OpenRattle test runner), callers can point at each
//! binary via `GAUDIUM_TEST_BIN_GAUDIUM`, `GAUDIUM_TEST_BIN_RAPID_FAMILY`, or
//! `GAUDIUM_TEST_BIN_RAPID_STAGE`.

use std::path::PathBuf;

#[allow(dead_code)]
pub fn gaudium() -> PathBuf {
    resolve(
        "GAUDIUM_TEST_BIN_GAUDIUM",
        option_env!("CARGO_BIN_EXE_gaudium"),
        "gaudium",
    )
}

#[allow(dead_code)]
pub fn rapid_family() -> PathBuf {
    resolve(
        "GAUDIUM_TEST_BIN_RAPID_FAMILY",
        option_env!("CARGO_BIN_EXE_rapid-family"),
        "rapid-family",
    )
}

#[allow(dead_code)]
pub fn rapid_stage() -> PathBuf {
    resolve(
        "GAUDIUM_TEST_BIN_RAPID_STAGE",
        option_env!("CARGO_BIN_EXE_rapid-stage"),
        "rapid-stage",
    )
}

fn resolve(override_env: &str, cargo_bin: Option<&'static str>, name: &str) -> PathBuf {
    if let Some(path) = std::env::var_os(override_env).filter(|v| !v.is_empty()) {
        return PathBuf::from(path);
    }
    if let Some(path) = cargo_bin {
        return PathBuf::from(path);
    }
    panic!("cannot locate `{name}` binary: set {override_env} or run through Cargo");
}

//! The scheduler configuration for loads on the vendor's own firmware images, where nothing names one.
//!
//! The SDK compares the file with its own copy before it opens the card and refuses any other one, so what is written
//! here decides nothing: it only spares a person the search for a file that the program could write itself.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::engine::shared::private_dir::PrivateDir;
use std::ffi::OsString;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::sync::OnceLock;

const NAMED: &str = "SCAL_CFG_OVERRIDE_PATH";
/// With any of these a person or a profile has chosen, and nothing is added.
const CHOSEN: [&str; 4] = [NAMED, "HABANA_SCAL_BIN_PATH", "HABANA_SCAL_DEBUG_BIN_PATH", "GAUDIUM_DIRECT_STOCK_CONFIG"];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static WRITTEN: OnceLock<PrivateDir> = OnceLock::new();

// TODO(rusty-bends-overhaul): a configuration or an image folder that is set, even to nothing, is never replaced.
fn chosen(get: impl Fn(&str) -> Option<OsString>) -> bool {
    CHOSEN.into_iter().any(|name| get(name).is_some())
}

/// Names the configuration of the stock images for this process and its workers, unless one is chosen. Call it once,
/// for a command that opens the card, while the process has one thread.
pub fn supply() -> Result<(), String> {
    if chosen(|name| std::env::var_os(name)) {
        return Ok(());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let because = |e: String| format!("write the scheduler configuration: {e}. Or name the file in {NAMED}");
        let dir = PrivateDir::new("gaudium-scal-").map_err(|e| because(e.to_string()))?;
        let file = dir.path().join("stock-sram.json");
        std::fs::write(&file, g2cf_exec::runtime::stock_sram_override(false))
            .map_err(|e| because(format!("{}: {e}", file.display())))?;
        // SAFETY: the caller has one thread and no vendor library is loaded yet.
        unsafe { gaudium_base::environment::install(&[(NAMED, file.as_os_str())])? };
        WRITTEN.set(dir).map_err(|_| because("done twice".into()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chosen_configuration_is_never_replaced() {
        assert!(!chosen(|_| None));
        for name in CHOSEN {
            for value in ["", "x"] {
                assert!(chosen(|asked| (asked == name).then(|| value.into())), "{name}");
            }
        }
    }

    /// In a process of its own, because the names hold for the whole process. The SDK reads the file and compares it
    /// before it looks for the vendor's libraries, and this ends there on a machine without them. No card is opened.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn the_sdk_takes_the_file_that_is_written() {
        const ALONE: &str = "GAUDIUM_TEST_STOCK_CONFIG";
        if std::env::var_os(ALONE).is_none() {
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            run.args(["--exact", std::thread::current().name().unwrap()]).env(ALONE, "1").env("LD_LIBRARY_PATH", "/nonexistent");
            for name in CHOSEN {
                run.env_remove(name);
            }
            let run = run.output().unwrap();
            assert!(run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{run:?}");
            return;
        }
        let refused = || g2cf_exec::runtime::stock_sram_preflight().err().map(|e| e.to_string()).unwrap_or_default();
        assert!(refused().contains(NAMED));
        supply().unwrap();
        let file = std::path::PathBuf::from(std::env::var_os(NAMED).unwrap());
        assert_eq!(std::fs::read(&file).unwrap(), g2cf_exec::runtime::stock_sram_override(false));
        let after = refused();
        assert!(!after.contains(NAMED) && !after.contains("SCAL override"), "{after}");
        // another file is told from it, so the line above says something
        std::fs::write(&file, "[]").unwrap();
        assert!(refused().contains("unrecognized SCAL override"));
    }
}

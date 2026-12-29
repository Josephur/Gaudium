//! The `--q4-nic-profile` command: stage, check or probe a private firmware profile
//! (`engine::shared::nic_profile` holds the checks every family opens a session through).

pub(crate) use crate::engine::shared::nic_profile::*;
use super::multi::batch::Firmware;
use crate::engine::shared::nic_profile::{probe, Profile, Result};
use crate::synapse::scal_fw::STOCK_DIR;
use std::path::Path;

pub fn nic_profile(args: &[String]) -> std::result::Result<(), String> {
    fn run(args: &[String]) -> Result<()> {
        match args {
            [op, mme, nic, dest] if op == "stage" => {
                let p = Profile::verify(Path::new(mme), Path::new(nic), false)?;
                p.plan.stage(Path::new(dest), Path::new(STOCK_DIR))?;
                eprintln!(
                    "[gaudium] staged private {:?} MME and {:?} NIC profile",
                    p.mme, p.nic
                );
            }
            [op, dest] if op == "preflight" => {
                let root = Path::new(dest);
                let p = Profile::from_dir(root)?;
                p.active(root)?;
                eprintln!(
                    "[gaudium] verified {:?} MME and {:?} NIC deployment offline",
                    p.mme, p.nic
                );
            }
            [op] if op == "preflight-lanes" => check_lanes(super::multi::batch::firmware()?, preflight_worker)?,
            [op, mme] if op == "preflight-own" && ["stock", "reports"].contains(&mme.as_str()) => {
                crate::engine::first_scales::check_own_images(mme == "reports")?
            }
            [op, dest, h6] if op == "probe" => probe(Path::new(dest), Path::new(h6))?,
            _ => return Err("see --help for --q4-nic-profile stage, preflight, preflight-lanes, preflight-own or probe".into()),
        }
        Ok(())
    }
    run(args).map_err(|e| e.to_string())
}

/// Refuses the firmware several lanes would open the card with, if their open would refuse it. The
/// environment only names a staged profile: `check` reads it. The other two were checked when they
/// were chosen.
// TODO(rusty-bends-overhaul): no staged profile passes unless `check` read and accepted it.
fn check_lanes(firmware: Firmware, check: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    match firmware {
        Firmware::Staged(root) => check(&root).map_err(|e| {
            format!(
                "several Qwen4 lanes need --q4-direct-nic <profile directory>: the inherited {} is refused: {e}",
                root.display()
            )
            .into()
        }),
        Firmware::Reports | Firmware::Compact => Ok(()),
    }
}

#[cfg(test)]
#[path = "nic_profile_tests.rs"]
mod tests;

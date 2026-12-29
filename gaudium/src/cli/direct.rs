//! Parse coefficient overrides in one place. Only parsed option names reach
//! this module. A prompt, system message or file name cannot select a backend.
use gaudium::engine::direct_target::{DirectTarget, FAMILIES};
use gaudium::engine::option_support::DirectEngine;
use gaudium::server::ModelSpecEntry;
use std::path::{Path, PathBuf};

use super::arguments::Arguments;
use super::options::DirectFront;

#[derive(Default)]
pub(super) struct DirectArgs {
    common: Option<PathBuf>,
    pub h6: [Option<PathBuf>; FAMILIES.len()],
    pub ids: [Vec<String>; FAMILIES.len()],
}

pub(super) struct Selection {
    pub target: DirectTarget,
    pub h6: PathBuf,
}

pub const RETIRED_STEP: &str =
    "--q4-step-prefill has been retired. Use Qwen4 Direct generation or serving";

impl Selection {
    pub fn check(&self, detected: DirectTarget) -> Result<(), String> {
        if detected != self.target {
            return Err(format!(
                "{} conflicts with the checkpoint. Its Direct selector is {}",
                self.target.flag, detected.flag
            ));
        }
        Ok(())
    }
}

impl DirectArgs {
    /// Reads the option `options` stands at, if it is one of these. An alias is one occurrence
    /// per model, as every option that names one.
    pub fn read(&mut self, options: &mut Arguments, flag: &str, serve: bool) -> Result<bool, String> {
        let alias = FAMILIES.iter().any(|t| flag == t.alias);
        let taken = self.parse(flag, serve, || if alias { options.alias() } else { options.value() })?;
        if taken {
            options.finish_option()?;
        }
        Ok(taken)
    }

    pub fn parse(
        &mut self,
        flag: &str,
        serve: bool,
        value: impl FnOnce() -> Result<String, String>,
    ) -> Result<bool, String> {
        let slot = if flag == "--h6" {
            &mut self.common
        } else if let Some(i) = FAMILIES.iter().position(|t| flag == t.flag) {
            &mut self.h6[i]
        } else if let Some(i) = FAMILIES.iter().position(|t| serve && flag == t.alias) {
            self.ids[i].push(value()?);
            return Ok(true);
        } else {
            return Ok(false);
        };
        let path = value()?;
        if path.is_empty() {
            return Err(format!("{flag} requires an H6 file"));
        }
        if slot.replace(path.into()).is_some() {
            return Err(format!("duplicate {flag}"));
        }
        Ok(true)
    }

    /// Check explicit deployments before reading any input files. A flag name
    /// in a prompt, an alias, or a file name cannot affect this decision.
    pub fn check_front(&self, front: &DirectFront, q4_profile: bool, stock_profile: bool) {
        if self.ids.iter().all(Vec::is_empty) {
            for (target, file) in FAMILIES.into_iter().zip(&self.h6) {
                if file.is_some() {
                    check_controls(target.engine, front, q4_profile, stock_profile);
                }
            }
        }
    }

    /// Check explicit server selectors before reading checkpoints or installing global options.
    /// Only routes that actually open a standalone server (`--q3-direct` without DFusion on at
    /// most one model, `--q4-direct` with a diagnostic plan on one model, or bare `--q4-direct`
    /// without `--model`) run the standalone front guard; selectors that produce routed aliases
    /// check only single-model tap profiles here and defer routed option validation to
    /// `run_routed_server`.
    // TODO(rusty-bends-overhaul): pre-open server front checks match the actual standalone vs
    // routed target of `DirectArgs::serve` for both `serve` and `--serve`.
    pub fn check_serve_front(
        &self,
        front: &DirectFront,
        model_count: usize,
        standalone_q3: bool,
        diagnostic_q4: bool,
        q4_profile: bool,
        stock_profile: bool,
    ) -> Result<(), String> {
        if !self.ids.iter().all(Vec::is_empty) {
            return Ok(());
        }
        if model_count == 1 && self.h6.iter().filter(|h| h.is_some()).count() > 1 {
            return Err("select one Direct backend per model".into());
        }
        for (target, file) in FAMILIES.into_iter().zip(&self.h6) {
            if file.is_none() {
                continue;
            }
            let standalone = match target.engine {
                DirectEngine::Qwen3 => standalone_q3 && model_count <= 1,
                DirectEngine::Qwen4 => model_count == 0 || (model_count == 1 && diagnostic_q4),
                _ => false,
            };
            if standalone {
                check_controls(target.engine, front, q4_profile, stock_profile);
            } else if model_count <= 1 {
                check_tap_profile(target.engine, front, q4_profile, stock_profile);
            }
        }
        Ok(())
    }

    pub fn has_override(&self) -> bool {
        self.h6.iter().any(Option::is_some)
    }

    pub fn configured(&self) -> bool {
        self.common.is_some() || self.has_override() || self.ids.iter().any(|ids| !ids.is_empty())
    }

    fn default_h6(&self) -> Option<PathBuf> {
        self.common.clone().or_else(|| {
            std::env::var_os("GAUDIUM_H6")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
        })
    }

    pub fn check_single(&self) -> Result<(), String> {
        let explicit = self.h6.iter().filter(|h6| h6.is_some()).count();
        if explicit > 1 || (explicit == 1 && self.common.is_some()) {
            return Err("select only one Direct backend and H6 file for this checkpoint".into());
        }
        Ok(())
    }

    pub fn single(
        &self,
        detect: impl FnOnce() -> Result<DirectTarget, String>,
    ) -> Result<Selection, String> {
        self.check_single()?;
        if let Some(selected) = FAMILIES
            .into_iter()
            .zip(&self.h6)
            .find_map(|(target, h6)| {
                h6.as_ref().map(|path| Selection {
                    target,
                    h6: path.clone(),
                })
            })
        {
            return Ok(selected);
        }
        let target = detect()?;
        let h6 = self.default_h6().ok_or_else(|| missing(target))?;
        Ok(Selection { target, h6 })
    }

    /// Fill in every unassigned text alias. Preserve the two standalone
    /// diagnostic entry points when the caller explicitly selected one.
    pub fn serve(
        &mut self,
        models: &[ModelSpecEntry],
        standalone_q3: bool,
        diagnostic_q4: bool,
    ) -> Result<(), String> {
        let common = self.default_h6();
        let single = models.len() == 1
            && self.ids.iter().all(Vec::is_empty)
            && !models[0].dir.join("model_index.json").is_file();
        if single {
            let mut paths = self
                .h6
                .iter()
                .enumerate()
                .filter(|(_, path)| path.is_some());
            if let Some((i, _)) = paths.next() {
                if paths.next().is_some() {
                    return Err("select one Direct backend per model".into());
                }
                if standalone_q3 && FAMILIES[i].engine == DirectEngine::Qwen3 {
                    return Ok(());
                }
                self.ids[i].push(models[0].id.clone());
            }
        }
        gaudium::server::complete_direct_selection(models, &mut self.ids)?;
        for (i, target) in FAMILIES.into_iter().enumerate() {
            if self.ids[i].is_empty() {
                if self.h6[i].is_some() {
                    return Err(format!("{} has no matching text alias", target.flag));
                }
            } else if self.h6[i].is_none() {
                self.h6[i] = Some(common.clone().ok_or_else(|| missing(target))?);
            }
            if single && diagnostic_q4 && target.engine == DirectEngine::Qwen4 {
                self.ids[i].clear();
            }
        }
        Ok(())
    }

    /// Refuses a routed start whose H6 file or kernels no owner could load, once [`Self::serve`]
    /// has resolved the flags and `GAUDIUM_H6` and before any global option takes effect. The mock
    /// engine loads neither, so there any H6 file does. A standalone server has no alias here: it
    /// checks its files behind its own options. Loaders join file names onto `kernels`, so an empty
    /// path is the working directory. It is not rewritten: to the images of a start it means the host.
    // TODO(rusty-bends-overhaul): no routed start with an H6 file its owner would refuse, or
    // without a kernel directory, reaches global setup, registry state or a calibration.
    pub fn check_files(&self, kernels: &Path, mock: bool) -> Result<(), String> {
        let mut routed = FAMILIES
            .iter()
            .zip(&self.h6)
            .zip(&self.ids)
            .filter(|(_, ids)| !ids.is_empty())
            .filter_map(|((target, file), _)| Some((target.alias, file.as_deref()?)))
            .peekable();
        let no_kernels = routed.peek().is_some() && !mock && !kernels.join(".").is_dir();
        let wrong: Vec<_> = routed
            .find_map(|(flag, file)| Some(format!("{flag} needs an H6 file: {} is {}", file.display(), wrong_h6(file, mock)?)))
            .into_iter()
            .chain(no_kernels.then(|| format!("--kernels {} is not a directory", kernels.display())))
            .collect();
        if wrong.is_empty() { Ok(()) } else { Err(wrong.join(". ")) }
    }
}

/// What is wrong with an H6 file, if anything.
fn wrong_h6(file: &Path, mock: bool) -> Option<String> {
    if !file.is_file() {
        return Some("not a file".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if !mock {
        return gaudium::engine::direct_load::check_h6(file).err();
    }
    let _ = mock;
    None
}

/// Explicit and inferred standalone loads have identical tap requirements. The parsed front
/// decides them, so a refusal comes before any global option takes effect.
pub fn check_controls(engine: DirectEngine, front: &DirectFront, q4_profile: bool, stock_profile: bool) {
    use DirectEngine::*;
    if !front.standalone() || (front.steers() && !matches!(engine, Qwen3 | Gemma4 | MuseGlimmer)) {
        eprintln!("FAIL: Direct requires --generate first or --serve first without global runtime options except supported Direct controls");
        std::process::exit(2);
    }
    check_tap_profile(engine, front, q4_profile, stock_profile);
}

/// Single-model Direct loads with NIC taps require the engine's parsed profile flag before
/// global setup or model loading.
pub fn check_tap_profile(engine: DirectEngine, front: &DirectFront, q4_profile: bool, stock_profile: bool) {
    if front.taps() {
        let (profile, flag) = if engine == DirectEngine::Qwen4 {
            (q4_profile, "--q4-direct-nic")
        } else {
            (stock_profile, "--direct-nic")
        };
        if !profile {
            eprintln!("FAIL: Direct NIC taps require {flag} <dir>");
            std::process::exit(2);
        }
    }
}

fn missing(target: DirectTarget) -> String {
    format!(
        "Direct needs an H6 file. Set GAUDIUM_H6 or pass --h6 FILE ({} FILE is also accepted)",
        target.flag
    )
}

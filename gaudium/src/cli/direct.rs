//! Parse coefficient overrides in one place. Only parsed option names reach
//! this module. A prompt, system message or file name cannot select a backend.
use gaudium::engine::direct_target::{DirectTarget, FAMILIES};
use gaudium::engine::option_support::DirectEngine;
use gaudium::server::ModelSpecEntry;
use std::path::PathBuf;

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
pub const RETIRED_BUILD_CACHE: &str =
    "--build-cache has been retired: Direct engines compile no Synapse recipes. Run --generate, --serve, --embed or --vision-suite directly with --h6 FILE (or GAUDIUM_H6), or inspect checkpoints offline with --inspect-model";
pub const RETIRED_BUILD_CACHE_CHUNKS: &str =
    "--build-cache-chunks has been retired: Direct engines compile no Synapse recipes. Run --generate directly with --h6 FILE (or GAUDIUM_H6)";
pub const RETIRED_BUILD_CACHE_ONLY: &str =
    "--build-cache-only has been retired: Direct serving compiles no Synapse recipes. Start --serve directly with --h6 FILE (or GAUDIUM_H6)";
pub const RETIRED_PREPARE_RECIPES: &str =
    "--prepare-recipes has been retired: Direct serving compiles no deferred Synapse decode recipes. Omit --prepare-recipes";
pub const RETIRED_TRIM_CACHE: &str =
    "--trim-cache has been retired: Direct engines compile no Synapse recipe cache. Remove any obsolete *.recipe files manually if an old cache directory remains";
pub const RETIRED_CACHE_TRIM: &str =
    "--cache-max-gb, --cache-keep-days and --cache-trim-every have been retired: Direct serving compiles no Synapse recipe cache. Omit them";
pub const RETIRED_CHECK_PLACEMENT: &str =
    "--check-placement has been retired: Direct engines compile no Synapse graph recipes. Direct memory layout is validated automatically before opening the card";
pub const RETIRED_MME_BUCKETS_V2: &str =
    "--mme-buckets-v2 has been retired: Qwen4 runs on Direct without Wave MME bucket graphs. Pass --h6 FILE or set GAUDIUM_H6";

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
    pub fn check_front(&self, allowed: bool, q4_profile: bool, stock_profile: bool) {
        if self.ids.iter().all(Vec::is_empty) {
            for (target, file) in FAMILIES.into_iter().zip(&self.h6) {
                if file.is_some() {
                    check_controls(target.engine, allowed, q4_profile, stock_profile);
                }
            }
        }
    }

    pub fn has_override(&self) -> bool {
        self.h6.iter().any(Option::is_some)
    }

    pub fn configured(&self) -> bool {
        self.common.is_some() || self.has_override() || self.ids.iter().any(|ids| !ids.is_empty())
    }

    /// If the caller passed an explicit family selector, return its engine (or an error when
    /// conflicting Direct selectors were combined).
    pub fn explicit_engine(&self) -> Result<Option<DirectEngine>, String> {
        let mut explicit = FAMILIES
            .into_iter()
            .zip(&self.h6)
            .filter_map(|(target, h6)| h6.as_ref().map(|_| target.engine));
        let Some(first) = explicit.next() else {
            return Ok(None);
        };
        if explicit.next().is_some() || self.common.is_some() {
            return Err(
                "select only one Direct backend and H6 file for this checkpoint".into(),
            );
        }
        Ok(Some(first))
    }

    fn default_h6(&self) -> Option<PathBuf> {
        self.common.clone().or_else(|| {
            std::env::var_os("GAUDIUM_H6")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
        })
    }

    pub fn single(
        &self,
        detect: impl FnOnce() -> Result<DirectTarget, String>,
    ) -> Result<Selection, String> {
        let mut explicit = FAMILIES
            .into_iter()
            .zip(&self.h6)
            .filter_map(|(target, h6)| {
                h6.as_ref().map(|path| Selection {
                    target,
                    h6: path.clone(),
                })
            });
        if let Some(selected) = explicit.next() {
            if explicit.next().is_some() || self.common.is_some() {
                return Err(
                    "select only one Direct backend and H6 file for this checkpoint".into(),
                );
            }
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
}

/// Explicit and inferred standalone loads have identical tap requirements.
pub fn check_controls(engine: DirectEngine, allowed: bool, q4_profile: bool, stock_profile: bool) {
    use DirectEngine::*;
    let taps = gaudium::nic::options::get();
    if !allowed || (taps.asks_steer() && !matches!(engine, Qwen3 | Gemma4 | MuseGlimmer)) {
        eprintln!("FAIL: Direct requires --generate first or --serve first without global runtime options except supported Direct controls");
        std::process::exit(2);
    }
    if taps.radar || taps.asks_probes() || taps.observatory {
        let (profile, flag) = if engine == Qwen4 {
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

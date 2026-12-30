//! The options that choose and set a Direct engine (`--<family>-direct`, coefficients).
//!
//! Parse coefficient overrides in one place. Only parsed option names reach
//! this module. A prompt, system message or file name cannot select a backend.
use gaudium::engine::direct_target::{default_h6, h6_file, missing_h6_message as missing, DirectTarget, FAMILIES};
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
pub const RETIRED_REQUEST_RESET: &str =
    "--request-reset has been retired: a Direct engine clears the state a request starts from by itself. Omit it";
pub const RETIRED_PREFILL: &str =
    "--prefill has been retired: a Direct engine chooses its prompt tiles by itself, and tools/rapid times other programs for them (docs/rapid.md). Omit it";
pub const RETIRED_PREFILL_WARM: &str =
    "--prefill-warm has been retired: a Direct engine compiles no prefill recipes. Omit it";
pub const RETIRED_VDEC_SPLIT: &str =
    "--vdec-split has been retired: the built-in decoder keeps its buffers in host memory and reserves no HBM. Omit --vdec-split";

pub const RETIRED_NIC_FIRMWARE: &str =
    "--nic-firmware has been retired. Check an image on the card with --nic-selftest <image>. For --context-radar, --mind-reader and --observatory stage a profile and pass --direct-nic <dir> (--q4-direct-nic <dir> for Qwen4); --steer needs no firmware";
pub const RETIRED_MME_FIRMWARE: &str =
    "--mme-firmware has been retired: no engine loads that image. Set SCAL_CFG_OVERRIDE_PATH / HABANA_SCAL_BIN_PATH or GAUDIUM_DIRECT_ROUTED_PROFILE for routed-expert MME images, --q4-direct-nic <dir> for Qwen4 readers, and --direct-nic <dir> for stock-MME readers (see docs/g2cfirm.md)";
pub const RETIRED_FLIGHT_RECORDER: &str =
    "--flight-recorder and its settings have been retired: tools/rapid measures the steps of a Direct engine (docs/rapid.md). Omit them; tools/flight_recorder.py still reads existing files";
pub const RETIRED_HPU_SMOKE: &str =
    "--hpu-smoke has been retired: --doctor --on-card <kernel folder> calculates on the card without a model, and --doctor alone checks the host";
pub const RETIRED_MME_SELFTEST: &str =
    "--mme-selftest has been retired with the image it checked: no engine loads that image. Check the card with --doctor --on-card <kernel folder>";
pub const RETIRED_PROBE_COPY: &str =
    "--probe-copy has been retired: it timed a copy path that no engine uses. The load of a model reports the rates of its own copies";
pub const RETIRED_PROBE_PARK_COPY: &str =
    "--probe-park-copy has been retired: it timed a copy path that no engine uses. A server with --prefix-park-gb reports the rates of its own copies";

/// The former command took its image from `--nic-firmware`.
pub(super) const NIC_SELFTEST_NEEDS_ITS_IMAGE: &str =
    "--nic-selftest needs the image to check: --nic-selftest <image>. The command reads the file itself, so leave --nic-firmware out";

/// Commands that are gone, with what is there in their place.
pub(super) const RETIRED_COMMANDS: [(&str, &str); 4] = [
    ("--hpu-smoke", RETIRED_HPU_SMOKE),
    ("--mme-selftest", RETIRED_MME_SELFTEST),
    ("--probe-copy", RETIRED_PROBE_COPY),
    ("--probe-park-copy", RETIRED_PROBE_PARK_COPY),
];

/// `flag`: `--circuit-breaker` or the one of its settings that was given.
pub fn retired_breaker(flag: &str, mode: &str) -> String {
    let loops = match mode {
        "--serve" => " A server also ends a reply that repeats itself: --loop-guard is on by default, and --loop-guard 8,128 is as strict as the breaker was.",
        "--generate" => " A reply that repeats itself ends at --max-new.",
        _ => "",
    };
    format!("{flag} has been retired: the logits of every request are checked for NaN and infinity without it.{loops} Omit --circuit-breaker and its settings")
}

pub const DIRECT_PREFIX_PARK_SERVE_ONLY: &str =
    "--prefix-park-gb, --prefix-park-rows and --prefix-park-copy apply to --serve only; for --generate use --prompt-store or --prefix-cache";
pub const DIRECT_NO_COMM_LAYER_NOTICE: &str =
    "--no-comm-layer has no effect: the Direct engines do not start that layer";
pub const DIRECT_BUSY_WAIT_NOTICE: &str =
    "--busy-wait has no effect: the Direct engines do not wait through the vendor's runtime";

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
    /// also take weight edits here, which `run_routed_server` validates per alias.
    // TODO(proof #1217): pre-open server front checks match the actual standalone vs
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
            } else {
                check_routed_controls(target.engine, front, model_count, q4_profile, stock_profile);
            }
        }
        Ok(())
    }

    /// Refuse global options that no Direct family takes where the checkpoint is going to name
    /// the one owner. Its name is not needed for that, so none of them has taken effect. Only
    /// `--generate` asks here: `run` and a server know the owner before their options take effect.
    // TODO(proof #1217): an inferred standalone owner never starts behind a global
    // option it does not take, and such an option creates or changes nothing first.
    pub fn check_inferred_front(&self, front: &DirectFront) {
        if !self.has_override() && self.ids.iter().all(Vec::is_empty) && !front.standalone() {
            refuse_front(front);
        }
    }

    pub fn has_override(&self) -> bool {
        self.h6.iter().any(Option::is_some)
    }

    pub fn configured(&self) -> bool {
        self.common.is_some() || self.has_override() || self.ids.iter().any(|ids| !ids.is_empty())
    }

    pub fn default_h6(&self) -> Option<PathBuf> {
        self.common.clone().or_else(default_h6)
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
            return Ok(Selection { h6: h6_file(selected.h6)?, ..selected });
        }
        let target = detect()?;
        let h6 = self.default_h6().ok_or_else(|| missing(target))?;
        Ok(Selection { target, h6: h6_file(h6)? })
    }

    /// Fill in every unassigned text alias. Preserve the two standalone
    /// diagnostic entry points when the caller explicitly selected one.
    pub fn serve(
        &mut self,
        models: &[ModelSpecEntry],
        standalone_q3: bool,
        diagnostic_q4: bool,
    ) -> Result<(), String> {
        for file in self.h6.iter_mut().chain([&mut self.common]).flatten() {
            *file = h6_file(std::mem::take(file))?;
        }
        let common = self.default_h6().map(h6_file).transpose()?;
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
    // TODO(proof #1217): no routed start with an H6 file its owner would refuse, or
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
/// decides them, so an explicit selector is refused before any global option takes effect.
pub fn check_controls(engine: DirectEngine, front: &DirectFront, q4_profile: bool, stock_profile: bool) {
    if !front.standalone() {
        refuse_front(front);
    }
    check_steering(engine, front);
    check_tap_profile(engine, front, q4_profile, stock_profile);
}

/// The same for a routed server. It checks weight edits for each alias itself, and with several
/// models steering as well. Every other option a Direct owner does not take is refused here.
pub fn check_routed_controls(
    engine: DirectEngine,
    front: &DirectFront,
    model_count: usize,
    q4_profile: bool,
    stock_profile: bool,
) {
    if model_count <= 1 {
        check_tap_profile(engine, front, q4_profile, stock_profile);
    }
    if !front.routed() {
        refuse_front(front);
    }
    if model_count <= 1 {
        check_steering(engine, front);
    }
}

/// The same for an alias that the registry is still to bring. How many models that makes is not known
/// here, so steering and weight edits wait for the restored aliases. `alone`: the command line names no
/// other model that could be the one with the tap profile.
// TODO(proof #1217): no managed start is refused for a global option that a routed server
// takes, and one that no Direct owner takes is refused before it has an effect.
pub fn check_restored_controls(
    engine: DirectEngine,
    front: &DirectFront,
    alone: bool,
    q4_profile: bool,
    stock_profile: bool,
) {
    if alone {
        check_tap_profile(engine, front, q4_profile, stock_profile);
    }
    if !front.routed() {
        refuse_front(front);
    }
}

/// Refuses `--steer` for a sole Direct model whose engine does not wire steering according to
/// [`gaudium::steer::apply_status_for_direct`] (the same source of truth used by multi-model
/// servers and `/props`).
pub(super) fn check_steering(engine: DirectEngine, front: &DirectFront) {
    if !front.steers() {
        return;
    }
    let status = gaudium::steer::apply_status_for_direct(engine);
    if !status.wired {
        eprintln!(
            "FAIL: {} is not supported on {}: {}",
            gaudium::nic::options::STEER_FLAG,
            engine.label(),
            status.why
        );
        std::process::exit(2);
    }
}

/// One shared lookup for non-retired global front options refused by Direct engines, used by both
/// one-model and multi-model starts as well as early mode checks. `serve`: whether the command is
/// `--serve` or `serve` (which accepts prefix parking). Retired global options (including
/// mode-specific `--circuit-breaker` retirement) are checked before this by [`refuse_front_for`].
// TODO(proof #1217): one-model and multi-model Direct starts refuse the same front
// options with the same message before reading checkpoints or opening a card.
pub(super) fn front_refusal(front: &DirectFront, serve: bool) -> Option<&'static str> {
    if !serve && front.has_park() {
        return Some(DIRECT_PREFIX_PARK_SERVE_ONLY);
    }
    None
}

/// Refuses retired global options and any front option in [`front_refusal`] before mode setup or
/// checkpoint reads.
pub(super) fn refuse_front_for(front: &DirectFront, mode: &str) {
    front.refuse_retired(mode);
    if let Some(e) = front_refusal(front, mode == "--serve") {
        eprintln!("FAIL: {e}");
        std::process::exit(2);
    }
}

fn refuse_front(front: &DirectFront) -> ! {
    refuse_front_for(front, if front.is_serve_first() { "--serve" } else { "--generate" });
    eprintln!("FAIL: Direct requires --generate first or --serve first without global runtime options except supported Direct controls (NIC taps, --tap-capture, --steer on supported Direct models, --prompt-store, --prefix-park-gb on --serve, and --load-threads)");
    std::process::exit(2);
}

/// Single-model Direct loads with NIC taps require the engine's parsed profile flag before
/// global setup or model loading.
pub fn check_tap_profile(engine: DirectEngine, front: &DirectFront, q4_profile: bool, stock_profile: bool) {
    if front.taps() {
        let (profile, needs) = if engine == DirectEngine::Qwen4 {
            (q4_profile, "--q4-direct-nic <dir> and --q4-direct-plan token")
        } else {
            (stock_profile, "--direct-nic <dir>")
        };
        if !profile {
            eprintln!("FAIL: Direct NIC taps require {needs}; or leave out --context-radar, --mind-reader and --observatory");
            std::process::exit(2);
        }
    }
}

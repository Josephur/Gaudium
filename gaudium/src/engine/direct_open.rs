//! Shared standalone Direct-SCAL opening primitive used by both [`super::load_engine`] and the
//! standalone CLI modes (`--generate`, `--embed`, `--fp8-calibrate`).
//!
//! Every standalone load resolves the checkpoint's [`DirectTarget`], validates the H6 deployment,
//! NIC profile, options, deferred paths (#783/#784/#785) and family specializations, and then runs
//! the admission of the owner that would load it: the same function the owner runs when it loads.
//! Only then does it start a first-load scale calibration, make an edited-weight view or ask for a
//! card. Its offline memory plan is the owner's own plan, and the cards and draft widths it is
//! given are the ones it runs or it is refused.

use super::direct_target::{default_h6, missing_h6_message, DirectTarget};
use super::fp8_graph::{MeasuresScales, WeightPrecision};
use super::option_support::{check_direct_load, DirectEngine};
use super::qwen3::spec::SpecMethod;
use super::{
    check_bucket_target, check_rope_scaling, EmbedOpts, EmbedReport, EngineConfig, GenEngine,
    GenParams, GenReport, LaneFeed,
};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::model_text::ModelText;
use crate::weight_patch::view::View as WeightPatchView;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// Family-specific standalone Direct execution choices. Every specialization is validated against
/// the resolved checkpoint family so nothing is silently dropped.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DirectSpecializations {
    /// `--g4-direct-check`: run the Gemma 4 Direct layer/greedy self-check instead of returning a
    /// live `GenEngine`.
    pub gemma4_check: bool,
    /// `--mg-dflash2 <dir>`: explicit Muse Glimmer DFlash2 assistant checkpoint directory.
    pub muse_dflash2: Option<PathBuf>,
    /// `--q4-direct-g2r1` / `--q4-direct-plan`: Qwen4 Direct reader and schedule options.
    /// `None` resolves the default schedule (`Options::TOKEN` unless a diagnostic flag is set).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub qwen4_options: Option<super::qwen4::direct::Options>,
    /// `--q4-save-readout <file>`: export one token-program request for V5 comparison.
    pub qwen4_save_readout: Option<PathBuf>,
}

/// Typed request to validate, plan, or open a standalone Direct-SCAL engine, diagnostic self-check,
/// or FP8 activation-scale collector.
#[derive(Debug, Clone)]
pub struct DirectLoad {
    /// Explicit H6 coefficient file. When `None`, reads `GAUDIUM_H6` and fails closed if absent.
    pub h6: Option<PathBuf>,
    /// Optional explicit family assertion (for example from `--q3-direct` or `--g4-direct`).
    /// Conflicts with checkpoint metadata fail closed before opening any card.
    pub expected_target: Option<DirectTarget>,
    /// Optional staged NIC profile directory (`--direct-nic`, `--q3-direct-nic`, `--q4-direct-nic`).
    pub nic: Option<PathBuf>,
    /// Family-specific standalone specializations.
    pub specializations: DirectSpecializations,
    /// Whether live opens may run automatic first-load FP8 activation scale calibration
    /// (`first_scales::ensure`) when a supported FP8 load lacks a table. Defaults to `true`.
    pub ensure_first_scales: bool,
    /// The `gaudium` program of this build, which runs the workers and the calibration of a load in
    /// processes of their own. A program that links this library names it here or with
    /// `GAUDIUM_CHILD_PROGRAM`: started again as a worker, it would run its own `main`. Gaudium's
    /// own command line runs its children itself and names none.
    pub child_program: Option<PathBuf>,
}

impl Default for DirectLoad {
    fn default() -> Self {
        Self {
            h6: None,
            expected_target: None,
            nic: None,
            specializations: DirectSpecializations::default(),
            ensure_first_scales: true,
            child_program: None,
        }
    }
}

impl DirectLoad {
    /// Creates a Direct load request with an explicit H6 coefficient file.
    pub fn with_h6(h6: impl Into<PathBuf>) -> Self {
        Self {
            h6: Some(h6.into()),
            ..Self::default()
        }
    }

    pub fn with_expected_target(mut self, target: DirectTarget) -> Self {
        self.expected_target = Some(target);
        self
    }

    pub fn with_nic(mut self, nic: Option<PathBuf>) -> Self {
        self.nic = nic;
        self
    }

    pub fn with_gemma4_check(mut self, check: bool) -> Self {
        self.specializations.gemma4_check = check;
        self
    }

    pub fn with_muse_dflash2(mut self, dir: Option<PathBuf>) -> Self {
        self.specializations.muse_dflash2 = dir;
        self
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn with_qwen4_options(mut self, options: Option<super::qwen4::direct::Options>) -> Self {
        self.specializations.qwen4_options = options;
        self
    }

    pub fn with_qwen4_save_readout(mut self, readout: Option<PathBuf>) -> Self {
        self.specializations.qwen4_save_readout = readout;
        self
    }

    pub fn with_ensure_first_scales(mut self, ensure: bool) -> Self {
        self.ensure_first_scales = ensure;
        self
    }

    /// Names the `gaudium` program that runs this load's workers and calibration
    /// ([`Self::child_program`]). One process starts its children from one program.
    pub fn with_child_program(mut self, program: Option<PathBuf>) -> Self {
        self.child_program = program;
        self
    }

    /// Hardware-free preflight for a live standalone Direct engine or diagnostic check. It runs the
    /// admission of the owner that would load `cfg`, and asks a named child program for its
    /// contract when the load starts children. Does not trigger scale calibration, create temporary
    /// edited-weight views, or open any card.
    // TODO(rusty-bends-overhaul): every missing H6, deferred path, option conflict, unsupported
    // specialization and refusal of the load's owner fails here, before any calibration or device
    // acquisition starts.
    pub fn preflight(&self, cfg: &EngineConfig) -> Result<DirectPlan, String> {
        self.preflight_inner(cfg, false)
    }

    /// Pure, hardware-free preflight for opening an FP8 activation-scale collector.
    pub fn preflight_calibrator(&self, cfg: &EngineConfig) -> Result<DirectPlan, String> {
        self.preflight_inner(cfg, true)
    }

    /// Rejects an invalid prompt count for `--g4-direct-check` before [`Self::prepare`]
    /// creates an edited weight view or calibrates activation scales.
    pub fn check_prompt_count(&self, prompt_count: usize) -> Result<(), String> {
        if self.specializations.gemma4_check && prompt_count != 1 {
            return Err("--g4-direct-check runs one prompt".into());
        }
        Ok(())
    }

    /// Runs preflight, resolves cached automatic mind-reader probes, ensures first-load FP8
    /// activation scales when configured, and materializes any edited-weight view.
    pub fn prepare(&self, cfg: &EngineConfig) -> Result<PreparedDirect, String> {
        self.preflight(cfg)?.prepare()
    }

    /// Opens a standalone Direct [`GenEngine`] through the shared preflight and preparation path.
    pub fn open(&self, cfg: &EngineConfig) -> Result<Box<dyn GenEngine>, String> {
        self.prepare(cfg)?.open()
    }

    /// Opens an FP8 activation-scale collector for a supported Direct family (`--fp8-calibrate`).
    pub fn open_calibrator(&self, cfg: &EngineConfig) -> Result<Box<dyn MeasuresScales>, String> {
        let plan = self.preflight_calibrator(cfg)?;
        plan.open_calibrator()
    }

    fn preflight_inner(&self, cfg: &EngineConfig, calibrating: bool) -> Result<DirectPlan, String> {
        if let Some(program) = &self.child_program {
            crate::child_program::set(program)?;
        }
        let text = ModelText::open(&cfg.model_dir)?;
        if text.gguf().is_some() {
            return Err(
                "Direct GGUF loading is pending (#783). Use a supported checkpoint directory"
                    .into(),
            );
        }
        let spec = text.spec()?;
        let detected = DirectTarget::from_spec(&text, &spec)?;
        if let Some(expected) = self.expected_target {
            if expected != detected {
                return Err(format!(
                    "{} conflicts with the checkpoint. Its Direct selector is {}",
                    expected.flag, detected.flag
                ));
            }
        }
        let h6 = self
            .h6
            .clone()
            .or_else(default_h6)
            .ok_or_else(|| missing_h6_message(detected))?;
        if h6.as_os_str().is_empty() {
            return Err(missing_h6_message(detected));
        }
        if cfg.lanes == 0 {
            return Err("Direct requires at least one lane".into());
        }
        if cfg.kv_calibrate {
            return Err(
                "Direct K/V scale calibration and reload are pending (#785). No scale table was written"
                    .into(),
            );
        }
        if cfg.q4_step_prefill {
            return Err(
                "--q4-step-prefill has been retired. Use Qwen4 Direct generation or serving".into(),
            );
        }
        if !cfg.live_patches.is_empty() {
            return Err(
                "--allow-runtime-patch requires --serve; standalone Direct loads take --weight-patch only"
                    .into(),
            );
        }
        let embeddings = check_embedding_settings(cfg, &spec)?;
        if calibrating {
            return self.preflight_calibration(cfg, spec, detected, h6);
        }

        let engine = detected.load_kind(embeddings, self.specializations.gemma4_check)?;
        if matches!(engine, DirectEngine::Qwen3 | DirectEngine::Qwen4)
            && cfg
                .spec
                .as_ref()
                .is_some_and(|s| matches!(s.method, SpecMethod::Mtp { .. }))
        {
            return Err(
                "Direct checkpoint MTP for Qwen is pending (#784). Use ordinary decoding or a supported external drafter"
                    .into(),
            );
        }
        check_options(cfg, &spec, engine)?;
        super::option_support::check_direct_nic(engine, self.nic.is_some())?;
        self.check_specializations(cfg, engine)?;
        if let Some(patch) = &cfg.weight_patch {
            if cfg.fp8_calibrate {
                return Err("--weight-patch cannot be used for calibration".into());
            }
            if engine == DirectEngine::NemoChonk {
                return Err("--weight-patch is not supported on Direct NemoChonk".into());
            }
            crate::weight_patch::view::check(&cfg.model_dir, patch)?;
        }
        if cfg.fp8_calibrate {
            if !detected.measures_scales() || engine == DirectEngine::Gemma4Check {
                return Err(format!(
                    "{} has no FP8 activation scale collector",
                    engine.label()
                ));
            }
            if engine == DirectEngine::Gemma4 {
                return Err(
                    "Gemma 4 FP8 calibration uses DirectLoad::open_calibrator (or --fp8-calibrate)"
                        .into(),
                );
            }
        }

        let plan = DirectPlan {
            spec,
            target: detected,
            engine,
            h6,
            nic: self.nic.clone(),
            cfg: self.resolved(cfg, engine)?,
            specializations: self.specializations.clone(),
            ensure_first_scales: self.ensure_first_scales,
            calibrating: false,
        };
        plan.admit()?;
        plan.check_paths()?;
        Ok(plan)
    }

    fn preflight_calibration(
        &self,
        cfg: &EngineConfig,
        spec: ModelSpec,
        detected: DirectTarget,
        h6: PathBuf,
    ) -> Result<DirectPlan, String> {
        if !detected.measures_scales() {
            return Err(format!(
                "{} has no FP8 activation scale collector",
                detected.engine.label()
            ));
        }
        if cfg.lanes != 1 {
            return Err("FP8 activation scale calibration requires one lane".into());
        }
        if self.specializations.gemma4_check {
            return Err("--g4-direct-check cannot be combined with FP8 calibration".into());
        }
        if self.specializations.muse_dflash2.is_some() {
            return Err("--mg-dflash2 cannot be combined with FP8 calibration".into());
        }
        if self.specializations.qwen4_save_readout.is_some() {
            return Err("--q4-save-readout cannot be combined with FP8 calibration".into());
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if self.specializations.qwen4_options.is_some() && detected.engine != DirectEngine::Qwen4 {
            return Err("--q4-direct-g2r1 and --q4-direct-plan require Qwen4 Direct".into());
        }
        if cfg.weight_patch.is_some() {
            return Err("--weight-patch cannot be used for calibration".into());
        }
        if cfg.spec.is_some() {
            return Err("FP8 activation scale calibration runs without a drafter".into());
        }
        if self.nic.is_some() {
            return Err(
                "FP8 activation scale calibration has no readers, so it takes no staged NIC profile"
                    .into(),
            );
        }
        let mut cal_check = cfg.clone();
        cal_check.fp8_calibrate = true;
        check_options(&cal_check, &spec, detected.engine)?;
        let mut cal_cfg = self.resolved(cfg, detected.engine)?;
        cal_cfg.precision = WeightPrecision::Bf16;
        cal_cfg.fp8_calibrate = true;
        let plan = DirectPlan {
            spec,
            target: detected,
            engine: detected.engine,
            h6,
            nic: None,
            cfg: cal_cfg,
            specializations: self.specializations.clone(),
            ensure_first_scales: false,
            calibrating: true,
        };
        plan.admit_calibrator()?;
        plan.check_paths()?;
        Ok(plan)
    }

    fn check_specializations(&self, cfg: &EngineConfig, engine: DirectEngine) -> Result<(), String> {
        if self.specializations.muse_dflash2.is_some() && engine != DirectEngine::MuseGlimmer {
            return Err("--mg-dflash2 requires --mg-direct".into());
        }
        if engine != DirectEngine::Qwen4 {
            if cfg.q4_save_prefill.is_some() || cfg.q4_resume_prefill.is_some() {
                return Err("prefill snapshots require Qwen4 Direct".into());
            }
            if self.specializations.qwen4_save_readout.is_some() {
                return Err("--q4-save-readout requires Qwen4 Direct".into());
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if self.specializations.qwen4_options.is_some() {
                return Err("--q4-direct-g2r1 and --q4-direct-plan require --q4-direct".into());
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if super::qwen4::direct::prefill_commit_asked()? {
                return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires a Qwen4 Direct model".into());
            }
        } else if cfg.lanes > 1 {
            let diag_opts = {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    self.specializations
                        .qwen4_options
                        .is_some_and(|o| o != super::qwen4::direct::Options::TOKEN)
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    false
                }
            };
            if !cfg.step.profile.is_empty() {
                return Err("Direct Qwen4 --profile-steps requires one lane".into());
            }
            if diag_opts
                || self.specializations.qwen4_save_readout.is_some()
                || cfg.q4_save_prefill.is_some()
                || cfg.q4_resume_prefill.is_some()
            {
                return Err(
                    "Direct Qwen4 diagnostic options, prefill snapshots and readout captures require one lane"
                        .into(),
                );
            }
        }
        Ok(())
    }

    /// `cfg` as the owner of the load is given it: with the probes file of `--mind-reader auto`
    /// (an owner never sees the literal `auto`), and with the drafter a specialization names.
    // TODO(rusty-bends-overhaul): the configuration that is admitted is the one that is planned and opened.
    fn resolved(&self, cfg: &EngineConfig, engine: DirectEngine) -> Result<EngineConfig, String> {
        let mut cfg = cfg.clone();
        if cfg
            .probes_file
            .as_deref()
            .is_some_and(crate::nic::options::probes_auto)
        {
            cfg.probes_file = super::insight::calibrate::cached(
                None,
                &cfg,
                "they are calibrated by `gaudium --serve` when it loads the model",
            )
            .probes_file;
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let (DirectEngine::MuseGlimmer, Some(draft_dir)) =
            (engine, &self.specializations.muse_dflash2)
        {
            cfg = super::muse_glimmer::direct::with_assistant(&cfg, draft_dir)?;
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = engine;
        Ok(cfg)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const NO_CALIBRATOR: &str = "Direct FP8 calibration supports Qwen3, Qwen4, Gemma 4 and Muse Glimmer";

/// Validated standalone Direct load plan produced by [`DirectLoad::preflight`] or
/// [`DirectLoad::preflight_calibrator`]. All fields are immutable so callers cannot mutate
/// placement, precision, or option settings after admission.
// TODO(rusty-bends-overhaul): a DirectPlan is constructed only by preflight / preflight_calibrator
// and cannot be mutated before prepare() or open().
#[derive(Debug, Clone)]
pub struct DirectPlan {
    spec: ModelSpec,
    target: DirectTarget,
    engine: DirectEngine,
    h6: PathBuf,
    nic: Option<PathBuf>,
    cfg: EngineConfig,
    specializations: DirectSpecializations,
    ensure_first_scales: bool,
    calibrating: bool,
}

impl DirectPlan {
    /// Resolved checkpoint model specification.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Resolved checkpoint-level Direct target family.
    pub fn target(&self) -> DirectTarget {
        self.target
    }

    /// Resolved Direct engine variant (including embedding and self-check modes).
    pub fn engine(&self) -> DirectEngine {
        self.engine
    }

    /// Validated H6 coefficient file path.
    pub fn h6(&self) -> &std::path::Path {
        &self.h6
    }

    /// Optional validated staged NIC profile directory.
    pub fn nic(&self) -> Option<&std::path::Path> {
        self.nic.as_deref()
    }

    /// Resolved [`EngineConfig`] as admitted by the target Direct owner.
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// Validated per-family Direct specializations attached to this plan.
    pub fn specializations(&self) -> &DirectSpecializations {
        &self.specializations
    }

    /// Whether [`Self::prepare`] will ensure first-load FP8 activation scales when needed.
    pub fn ensures_first_scales(&self) -> bool {
        self.ensure_first_scales
    }
}

/// Validates embedding mode, pooling, and batch size against the resolved checkpoint before owner
/// admission or calibration. Returns whether the load embeds texts.
// TODO(rusty-bends-overhaul): non-embedding loads never accept pooling or non-default embed_batch,
// and non-dense-Qwen3 checkpoints never enter embedding mode.
fn check_embedding_settings(cfg: &EngineConfig, spec: &ModelSpec) -> Result<bool, String> {
    let embeddings = spec.is_embedding || cfg.embed_mode;
    if embeddings && (spec.family != ModelFamily::Qwen3 || spec.is_moe()) {
        return Err(format!(
            "Direct embeddings require a dense Qwen3 checkpoint, got {:?}",
            spec.family
        ));
    }
    if !embeddings && cfg.embed_pooling.is_some() {
        return Err("--pooling requires an embedding model (or --embeddings)".into());
    }
    // (a batch of texts means nothing to a load that embeds none; its size is checked by the owner)
    if !embeddings && ![0, super::embed::DEFAULT_EMBED_BATCH].contains(&cfg.embed_batch) {
        return Err("--embed-batch requires an embedding model (or --embeddings)".into());
    }
    Ok(embeddings)
}

/// The options every load of a checkpoint is checked for, a calibration as well, before its owner's own
/// admission.
fn check_options(cfg: &EngineConfig, spec: &ModelSpec, engine: DirectEngine) -> Result<(), String> {
    check_bucket_target(cfg, spec)?;
    if cfg.ple_tier.is_some()
        && spec
            .qwen4
            .as_ref()
            .is_none_or(|q| q.ple_layer_ids.is_empty())
    {
        return Err("--ple-tier requires a Qwen4 model with per-layer embeddings".into());
    }
    if cfg.indexer_kv_dtype.is_some() && engine != DirectEngine::NemoChonk {
        return Err("--indexer-cache is supported on NemoChonk Direct models only".into());
    }
    if cfg.draft_beside.is_some() && engine != DirectEngine::Gemma4 {
        return Err("--draft-beside is supported on Direct Gemma 4 only".into());
    }
    check_rope_scaling(cfg, spec)?;
    check_direct_load(cfg, engine)
}

impl DirectPlan {
    /// What the load reads and keeps on disk is there. Asked last, so that a wrong option is told
    /// before a file that is missing.
    fn check_paths(&self) -> Result<(), String> {
        if let Some(store) = &self.cfg.prompt_store {
            crate::prompt_store::Store::check_dir(store)?;
        }
        if let Some(nic) = self.nic.as_ref().filter(|nic| !nic.is_absolute() || !nic.is_dir()) {
            return Err(format!(
                "Direct NIC profile must be an existing absolute directory: {}",
                nic.display()
            ));
        }
        super::direct_target::check_h6_file(&self.h6)
    }

    /// Effective Qwen4 Direct options for this plan (explicit override or default schedule).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn resolved_qwen4_options(&self) -> Result<super::qwen4::direct::Options, String> {
        use super::qwen4::direct::Options;
        if let Some(options) = self.specializations.qwen4_options {
            return Ok(options);
        }
        let diagnostic = Options::TOKEN.diagnostic(
            &self.cfg,
            self.specializations.qwen4_save_readout.is_some(),
            self.cfg.q4_resume_prefill.is_some(),
            self.nic.is_some(),
        );
        Options::choose(None, None, diagnostic.is_some())
    }

    /// Computes the offline HBM reservation (bytes) for this Direct plan without opening any card.
    pub fn serving_bytes(&self) -> Result<u64, String> {
        self.serving_bytes_inner(None)
    }

    /// Like [`Self::serving_bytes`], sizing Inkling 2 and multi-card NemoChonk stages against
    /// an explicit per-card DRAM capacity instead of probing the local card.
    pub fn serving_bytes_for_dram(&self, card_dram_bytes: u64) -> Result<u64, String> {
        self.serving_bytes_inner(Some(card_dram_bytes))
    }

    /// The staged NIC profile directory whose image this load's worker/owner opens, resolving
    /// routed families (`Inkling2`, `NemoChonk`, routed `Qwen3`) through `routed_nic_root()`.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn effective_nic(&self) -> Option<PathBuf> {
        match self.engine {
            DirectEngine::Gemma4Check => None,
            DirectEngine::Inkling2 => {
                super::inkling2::direct::worker::own_profile(self.nic.as_deref())
            }
            DirectEngine::Qwen3 if self.spec.is_moe() => {
                self.nic.as_deref().and_then(|_| super::direct_owner::routed_nic_root())
            }
            DirectEngine::NemoChonk => {
                self.nic.as_deref().and_then(|_| super::direct_owner::routed_nic_root())
            }
            _ => self.nic.clone(),
        }
    }

    // TODO(rusty-bends-overhaul): the bytes a plan tells are those of the plan its owner allocates:
    // each arm is the owner's own planner, given the configuration and options the open gives it.
    fn serving_bytes_inner(&self, card_dram_bytes: Option<u64>) -> Result<u64, String> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = card_dram_bytes;
            Err("Direct memory planning requires Linux x86-64".into())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let nic = self.nic.is_some();
            let effective = self.effective_nic();
            // (the owner of a load of edited weights reads them from a folder and knows of no patch)
            let cfg = &self.owner_config();
            super::insight::direct::profile::with_profile(effective.as_deref(), || match self.engine {
                DirectEngine::Qwen3 if cfg.lanes > 1 => {
                    super::qwen3::direct::serving_lanes(cfg, nic).map(|(b, _)| b)
                }
                DirectEngine::Qwen3 | DirectEngine::Qwen3Embed => {
                    super::qwen3::direct::serving_bytes(cfg, nic)
                }
                DirectEngine::Qwen4 if cfg.lanes > 1 => {
                    super::qwen4::direct::batch_worker::serving_bytes(cfg, nic)
                }
                DirectEngine::Qwen4 => super::qwen4::direct::serving_bytes(
                    cfg,
                    self.resolved_qwen4_options()?,
                    self.specializations.qwen4_save_readout.as_deref(),
                    nic,
                ),
                DirectEngine::MuseGlimmer if cfg.lanes > 1 => {
                    super::muse_glimmer::direct::serving_lanes(cfg, nic).map(|(b, _)| b)
                }
                DirectEngine::MuseGlimmer => super::muse_glimmer::direct::serving_bytes_for(cfg, nic),
                DirectEngine::Gemma4 if cfg.lanes > 1 => {
                    super::gemma4::direct::serving_lanes(cfg, nic).map(|(b, _)| b)
                }
                DirectEngine::Gemma4 => super::gemma4::direct::serving_bytes(cfg, nic),
                // (the self-check plans without a profile: `gemma4::direct::check`)
                DirectEngine::Gemma4Check => super::gemma4::direct::serving_bytes(cfg, false),
                DirectEngine::Inkling2 => {
                    use super::inkling2::direct::worker;
                    let nic = worker::own_profile(self.nic.as_deref()).is_some();
                    match card_dram_bytes {
                        Some(dram) => worker::serving_bytes_for_dram(cfg, nic, dram),
                        None => worker::serving_bytes(cfg, nic),
                    }
                }
                DirectEngine::NemoChonk => {
                    use super::nemochonk::cards::{pci::parse_pci_list, placement::CardBudget};
                    use super::nemochonk::runtime::engine as nc;
                    let budgets = card_dram_bytes
                        .map(|dram| -> Result<Vec<CardBudget>, String> {
                            let list = nc::resolve_cards_list(cfg.cards.as_deref())?;
                            Ok(parse_pci_list(&list)?
                                .into_iter()
                                .map(|pci| CardBudget::from_dram_bytes(pci, dram, false))
                                .collect())
                        })
                        .transpose()?;
                    let placed =
                        nc::place_load(cfg, self.nic.as_deref(), nc::model_label(cfg), false, budgets)?;
                    Ok(placed.card_bytes())
                }
            })
        }
    }

    /// The configuration the owner of this load is given: the plan's, without the weight patch, which
    /// [`Self::prepare`] turns into a folder of edited weights that the owner reads like any other.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn owner_config(&self) -> EngineConfig {
        EngineConfig {
            weight_patch: None,
            ..self.cfg.clone()
        }
    }

    /// Whether the load runs in a worker process of its own, which a launcher can show one card.
    /// The others open the card in this process.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn in_worker(&self) -> bool {
        match self.engine {
            DirectEngine::Gemma4 | DirectEngine::Inkling2 | DirectEngine::NemoChonk => true,
            DirectEngine::Gemma4Check | DirectEngine::Qwen3Embed => false,
            DirectEngine::Qwen3 | DirectEngine::Qwen4 | DirectEngine::MuseGlimmer => {
                self.cfg.lanes > 1
            }
        }
    }

    /// Refuses cards this load would not open. NemoChonk places itself on the cards it is given
    /// (`nemochonk::runtime::engine::place_load`). Every other model runs whole on one card: a
    /// worker is shown the one card named (`multi_card::seat::program`), and a load in this process
    /// opens the process's own card. `in_worker`: whether the load runs in a worker of its own.
    // TODO(rusty-bends-overhaul): a card named for a load is the card it opens, or the load is refused.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn check_cards(&self, in_worker: bool) -> Result<(), String> {
        use super::direct_hbm::{check_in_process_placement, check_single_worker_placement};
        if self.engine == DirectEngine::NemoChonk || self.cfg.cards.is_none() {
            return Ok(());
        }
        if !in_worker {
            return check_in_process_placement(&self.cfg);
        }
        check_single_worker_placement(&self.cfg)?;
        // (the worker is shown its card by the launcher of this process)
        super::multi_card::seat::served(self.cfg.cards.as_deref()).map(drop)
    }

    /// Runs the admission of the owner that would load this plan: the function that owner runs
    /// itself when it loads, so nothing is refused after a calibration or a card grant that is not
    /// refused here. Then refuses a load that starts children from a program that does not run them.
    /// Reads the checkpoint's description; no card is opened and nothing is started but the question
    /// to a named child program.
    // TODO(rusty-bends-overhaul): no calibration and no worker starts for a load its owner refuses.
    pub(crate) fn admit(&self) -> Result<(), String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.check_cards(self.in_worker())?;
            // TODO(rusty-bends-overhaul): a load is admitted without its table only if `prepare` makes that table first.
            let to_make = (self.ensure_first_scales && self.target.measures_scales())
                .then(|| super::first_scales::table_to_make(&self.cfg))
                .flatten();
            let measures = to_make.is_some();
            super::fp8_pack::with_tables_to_come(to_make, || self.admit_owner())?;
            if measures || self.in_worker() {
                crate::child_program::check()?;
            }
        }
        Ok(())
    }

    /// Runs the admission of the load that measures activation scales for this plan. Every one of them
    /// opens the card in this process.
    // TODO(rusty-bends-overhaul): a calibration that is admitted measures the checkpoint, context and card it was asked for.
    fn admit_calibrator(&self) -> Result<(), String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.check_cards(false)?;
            let cfg = &self.cfg;
            match self.engine {
                DirectEngine::Qwen3 => super::qwen3::direct::admit_load(cfg, false)?,
                DirectEngine::Qwen4 => super::qwen4::direct::admit_load(
                    cfg,
                    self.calibrator_qwen4_options(),
                    None,
                    false,
                )?,
                DirectEngine::MuseGlimmer => {
                    super::muse_glimmer::direct::admit_load(cfg, false)?
                }
                DirectEngine::Gemma4 => super::gemma4::direct::admit_calibration(cfg)?,
                _ => return Err(NO_CALIBRATOR.into()),
            }
        }
        Ok(())
    }

    /// The Qwen4 options a calibration runs: those named, or the default schedule.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn calibrator_qwen4_options(&self) -> super::qwen4::direct::Options {
        self.specializations
            .qwen4_options
            .unwrap_or(super::qwen4::direct::Options::TOKEN)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn admit_owner(&self) -> Result<(), String> {
        let nic = self.nic.is_some();
        let effective = self.effective_nic();
        let cfg = &self.owner_config();
        super::insight::direct::profile::with_profile(effective.as_deref(), || match self.engine {
            DirectEngine::Qwen3 if cfg.lanes > 1 => {
                super::qwen3::direct::batch_worker::admit_load(cfg, nic)
            }
            DirectEngine::Qwen3 | DirectEngine::Qwen3Embed => {
                super::qwen3::direct::admit_load(cfg, nic)
            }
            DirectEngine::Qwen4 if cfg.lanes > 1 => {
                super::qwen4::direct::batch_worker::admit_load(cfg, nic)
            }
            DirectEngine::Qwen4 => super::qwen4::direct::admit_load(
                cfg,
                self.resolved_qwen4_options()?,
                self.specializations.qwen4_save_readout.as_deref(),
                nic,
            ),
            DirectEngine::MuseGlimmer => {
                super::muse_glimmer::direct::admit_load(cfg, nic)
            }
            DirectEngine::Gemma4 => super::gemma4::direct::admit_load(cfg, nic),
            DirectEngine::Gemma4Check => super::gemma4::direct::admit_load(cfg, false),
            DirectEngine::Inkling2 => {
                use super::inkling2::direct::worker;
                worker::admit_load(cfg, worker::own_profile(self.nic.as_deref()).is_some())
            }
            DirectEngine::NemoChonk => {
                use super::nemochonk::runtime::{drafter::DEFAULT_MTP_DEPTH, engine as nc};
                // TODO(rusty-bends-overhaul): a start that names draft widths runs exactly those, or does not start.
                if let Some(asked) = cfg.spec.as_ref().map(|s| &s.draft_k).filter(|ks| !ks.is_empty()) {
                    if asked.as_slice() != [DEFAULT_MTP_DEPTH as u64] {
                        return Err(format!(
                            "NemoChonk Direct drafts {DEFAULT_MTP_DEPTH} tokens a step with its MTP block: --draft-k {asked:?} is not a width it runs. Leave it out"
                        ));
                    }
                }
                nc::admit_load(cfg).map(drop)
            }
        })
    }

    /// Transitions a validated [`DirectPlan`] into [`PreparedDirect`]: ensures first-load FP8
    /// activation scales when configured, and materializes any edited-weight view.
    pub fn prepare(self) -> Result<PreparedDirect, String> {
        if self.calibrating {
            return Err(
                "calibration plans open through DirectLoad::open_calibrator, not DirectPlan::prepare"
                    .into(),
            );
        }
        let cfg = self.cfg.clone();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if self.ensure_first_scales
            && self.target.measures_scales()
            && super::first_scales::needed(&cfg)
        {
            // Minutes of card time follow; re-check owner admission before calibration starts.
            self.admit()?;
            self.check_room_to_measure()?;
            super::first_scales::ensure_for(&cfg, &self.h6, self.nic.as_deref(), false, || self.check_images_here())?;
        }
        let (cfg, view) = if self.engine != DirectEngine::NemoChonk {
            crate::weight_patch::view::direct(&cfg, &Default::default(), None)?
        } else {
            (cfg, None)
        };
        Ok(PreparedDirect {
            plan: self,
            cfg,
            view,
        })
    }

    /// Refuses the firmware images this process was started on, if the open of this load in this process
    /// would refuse them, by the checks of that open. A worker of its own is started on the images that the
    /// measurement gets, which `first_scales::check_images` checks.
    // TODO(rusty-bends-overhaul): no scale is measured for a load that its open refuses for the images.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn check_images_here(&self) -> Result<(), String> {
        use super::first_scales;
        if self.in_worker() {
            return Ok(());
        }
        let spec = super::model_spec(&self.cfg.model_dir)?;
        let nic = self.nic.as_deref();
        // (the checks load the runtime library, and this process then waits for the measurement)
        crate::signals::kept(|| match self.engine {
            DirectEngine::Qwen4 if nic.is_none() => self.resolved_qwen4_options()?.check_images(),
            _ => first_scales::check_images_here(spec.is_moe(), nic),
        })
        .map_err(|why| first_scales::load_refused(&self.cfg, &spec, nic, &why))
    }

    /// Refuses a load that is larger than its card, or whose scales cannot be measured there, by the
    /// checks a server start makes. The kept prompt positions of the plan have given way by then.
    // TODO(rusty-bends-overhaul): no scale is measured for a load that the card does not hold.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn check_room_to_measure(&self) -> Result<(), String> {
        use super::{direct_hbm, first_scales, fp8_pack};
        let cfg = &self.cfg;
        let (what, usable) = (cfg.model_dir.display().to_string(), direct_hbm::limit_for(cfg)?);
        let tables = first_scales::table_to_make(cfg);
        // (the load itself says how many prompt positions it keeps)
        let bytes = super::quietly(|| fp8_pack::with_tables_to_come(tables, || self.serving_bytes()))?;
        direct_hbm::check_plan(&what, bytes, Some(usable))?;
        let card = direct_hbm::card_dram_for(direct_hbm::placement_of(cfg))?;
        first_scales::check_calibration_plan(cfg, &what, card).map_err(direct_hbm::Refusal::text)
    }

    fn open_calibrator(self) -> Result<Box<dyn MeasuresScales>, String> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Err("Direct requires Linux x86-64".into())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let h6 = self.h6.as_path();
            // (a start hands its worker's profile to the process that measures, as its environment)
            let nic = super::first_scales::own_nic_profile();
            match self.engine {
                DirectEngine::MuseGlimmer => Ok(Box::new(super::muse_glimmer::direct::load(
                    &self.cfg,
                    h6,
                    nic.as_deref(),
                )?)),
                DirectEngine::Gemma4 => super::gemma4::direct::calibrate(&self.cfg, h6, nic.as_deref()),
                DirectEngine::Qwen4 => {
                    let options = self.calibrator_qwen4_options();
                    Ok(Box::new(super::qwen4::direct::load_calibrator(&self.cfg, h6, options, nic)?))
                }
                DirectEngine::Qwen3 => Ok(Box::new(super::qwen3::direct::load(
                    &self.cfg,
                    h6,
                    nic.as_deref(),
                    false,
                )?)),
                _ => Err(NO_CALIBRATOR.into()),
            }
        }
    }
}

/// Prepared standalone Direct load holding any materialized edited-weight view until the opened
/// engine takes ownership of it (or drops cleanly on error).
pub struct PreparedDirect {
    plan: DirectPlan,
    cfg: EngineConfig,
    view: Option<WeightPatchView>,
}

/// Outcome of [`PreparedDirect::open_or_check`].
pub enum DirectOpened {
    Engine(Box<dyn GenEngine>),
    Checked,
}

impl PreparedDirect {
    /// The resolved [`EngineConfig`] (with edited `model_dir` when a weight patch was materialized).
    pub fn config(&self) -> &EngineConfig {
        &self.cfg
    }

    /// The validated [`DirectPlan`].
    pub fn plan(&self) -> &DirectPlan {
        &self.plan
    }

    /// Whether an edited-weight view folder is currently held for this load.
    pub fn has_edited_view(&self) -> bool {
        self.view.is_some()
    }

    /// Opens a live [`GenEngine`]. Refuses [`DirectEngine::Gemma4Check`]; callers running the
    /// diagnostic self-check use [`Self::open_or_check`].
    pub fn open(self) -> Result<Box<dyn GenEngine>, String> {
        if self.plan.engine == DirectEngine::Gemma4Check {
            return Err(
                "--g4-direct-check runs a diagnostic self-check instead of returning a live engine; use PreparedDirect::open_or_check"
                    .into(),
            );
        }
        let Self { plan, cfg, view } = self;
        let engine = open_live_engine(&plan, &cfg)?;
        Ok(attach_view(engine, view))
    }

    /// Opens a live [`GenEngine`], or executes `--g4-direct-check` while keeping any edited-weight
    /// view alive for the duration of the check.
    pub fn open_or_check(
        self,
        prompts: &[Vec<i32>],
        max_new: u64,
    ) -> Result<DirectOpened, String> {
        if self.plan.engine == DirectEngine::Gemma4Check {
            if prompts.len() != 1 {
                return Err("--g4-direct-check runs one prompt".into());
            }
            let Self { plan, cfg, view } = self;
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            {
                let _ = (plan, cfg, view, max_new);
                return Err("Direct requires Linux x86-64".into());
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            {
                // Keep `_view` alive until `check` completes and closes its device session.
                let _view = view;
                super::gemma4::direct::check(&cfg, &plan.h6, &prompts[0], max_new)?;
                return Ok(DirectOpened::Checked);
            }
        }
        self.open().map(DirectOpened::Engine)
    }
}

fn open_live_engine(plan: &DirectPlan, cfg: &EngineConfig) -> Result<Box<dyn GenEngine>, String> {
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (plan, cfg);
        Err("Direct requires Linux x86-64".into())
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let h6 = plan.h6.as_path();
        let nic = plan.nic.as_deref();
        let effective = plan.effective_nic();
        super::insight::direct::profile::with_profile(effective.as_deref(), || match plan.engine {
            DirectEngine::Gemma4Check => Err(
                "--g4-direct-check runs a diagnostic self-check instead of returning a live engine"
                    .into(),
            ),
            DirectEngine::Inkling2 => super::inkling2::direct::worker::load(cfg, h6, nic),
            DirectEngine::Gemma4 => super::gemma4::direct::load(cfg, h6, nic),
            DirectEngine::MuseGlimmer => {
                // (a drafter the plan was given by name is in its configuration: `DirectLoad::resolved`)
                if cfg.lanes > 1 {
                    super::muse_glimmer::direct::descriptor(cfg)?;
                    super::muse_glimmer::direct::worker::start_with_grant(cfg, h6, nic, None)
                } else {
                    super::muse_glimmer::direct::load(cfg, h6, nic)
                }
            }
            DirectEngine::Qwen3 => {
                if cfg.lanes > 1 {
                    super::qwen3::direct::batch_worker::start_with_grant(cfg, h6, nic, None)
                } else {
                    super::qwen3::direct::load(cfg, h6, nic, cfg.vision_max_patches > 0)
                }
            }
            DirectEngine::Qwen3Embed => {
                super::qwen3::direct::load(cfg, h6, nic, cfg.vision_max_patches > 0)
            }
            DirectEngine::NemoChonk => {
                super::nemochonk::runtime::engine::open_live_with_nic(cfg, h6, None, nic)
            }
            DirectEngine::Qwen4 => {
                if cfg.lanes > 1 {
                    super::qwen4::direct::batch_worker::start_with_grant(cfg, h6, nic, None)
                } else {
                    let options = plan.resolved_qwen4_options()?;
                    super::qwen4::direct::load_with_profile(
                        cfg,
                        h6,
                        None,
                        options,
                        plan.specializations.qwen4_save_readout.as_deref(),
                        nic,
                    )
                }
            }
        })
    }
}

/// Keeps a materialized edited-weight [`WeightPatchView`] alive for the entire lifetime of a
/// standalone [`GenEngine`] (including teardown and any worker restarts), without wrapping
/// unedited engines or adding any per-token indirection.
// TODO(rusty-bends-overhaul): `engine` is declared before `_view`, so Rust always drains and drops
// the engine before removing the temporary edited-weights directory.
struct EditedEngine {
    engine: Box<dyn GenEngine>,
    _view: WeightPatchView,
}

fn attach_view(engine: Box<dyn GenEngine>, view: Option<WeightPatchView>) -> Box<dyn GenEngine> {
    match view {
        None => engine,
        Some(view) => Box::new(EditedEngine {
            engine,
            _view: view,
        }),
    }
}

impl GenEngine for EditedEngine {
    fn media_device_id(&self) -> Option<u32> {
        self.engine.media_device_id()
    }
    fn patch_weights(
        &mut self,
        selection: &crate::weight_patch::Selection,
    ) -> Result<(), crate::weight_patch::LiveError> {
        self.engine.patch_weights(selection)
    }
    fn spec(&self) -> &ModelSpec {
        self.engine.spec()
    }
    fn max_ctx(&self) -> u64 {
        self.engine.max_ctx()
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.engine.hbm_bytes()
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.engine
            .generate_cancellable(prompt_ids, params, cancel, on_token)
    }
    fn generate_with_cancel(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: super::GenerationCancel<'_>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.engine
            .generate_with_cancel(prompt_ids, params, cancel, on_token)
    }
    fn read_ahead(
        &mut self,
        last: &[i32],
        ids: &[i32],
        steer: Option<crate::steer::Request>,
        cancel: &AtomicBool,
    ) -> Result<Option<GenReport>, String> {
        self.engine.read_ahead(last, ids, steer, cancel)
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        self.engine.live_profile()
    }
    fn is_embedding(&self) -> bool {
        self.engine.is_embedding()
    }
    fn embed_batch(
        &mut self,
        inputs: &[Vec<i32>],
        opts: &EmbedOpts,
        cancel: Option<&AtomicBool>,
    ) -> Result<EmbedReport, String> {
        self.engine.embed_batch(inputs, opts, cancel)
    }
    fn set_embed_images(
        &mut self,
        images: Vec<Vec<crate::vision::PreparedImage>>,
    ) -> Result<(), String> {
        self.engine.set_embed_images(images)
    }
    fn spec_info(&self) -> Option<super::shared::spec::SpecInfo> {
        self.engine.spec_info()
    }
    fn last_reset_ms(&self) -> f64 {
        self.engine.last_reset_ms()
    }
    fn is_poisoned(&self) -> bool {
        self.engine.is_poisoned()
    }
    fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
        self.engine.teardown_status()
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.engine.vision_spec()
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        self.engine.set_request_images(images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        self.engine.last_vision_report()
    }
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        self.engine.read_vision_embeddings()
    }
    fn release_vision_embeddings(&mut self) {
        self.engine.release_vision_embeddings()
    }
    fn audio_budget(&self) -> Option<super::gemma4::audio::AudioBudget> {
        self.engine.audio_budget()
    }
    fn set_request_audio(
        &mut self,
        clips: Vec<crate::audio::ClipFeatures>,
    ) -> Result<(), String> {
        self.engine.set_request_audio(clips)
    }
    fn read_audio_embeddings(&mut self) -> Result<Vec<u8>, String> {
        self.engine.read_audio_embeddings()
    }
    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        self.engine.set_speculative(on)
    }
    fn fp8_calibration(&self) -> Option<super::fp8_graph::ActCalibrator> {
        self.engine.fp8_calibration()
    }
    fn kv_measure(&mut self, rows: u64) -> Result<(), String> {
        self.engine.kv_measure(rows)
    }
    fn kv_calibration(&self) -> Option<crate::core::kv_cache::KvCalibration> {
        self.engine.kv_calibration()
    }
    fn prefix_stats(&self) -> Option<super::shared::prefix_cache::PrefixStats> {
        self.engine.prefix_stats()
    }
    fn steer_patch(&self) -> Option<Arc<crate::steer::Steering>> {
        self.engine.steer_patch()
    }
    fn idle_work(&mut self, waiting: &dyn Fn() -> u64) {
        self.engine.idle_work(waiting)
    }
    fn before_release(&mut self) {
        self.engine.before_release()
    }
    fn host_tier_facts(&self) -> Option<super::shared::tier_report::TierFacts> {
        self.engine.host_tier_facts()
    }
    fn weight_parts(&self) -> Vec<(&'static str, String)> {
        self.engine.weight_parts()
    }
    fn reads_together(&self) -> Option<usize> {
        self.engine.reads_together()
    }
    fn lanes(&self) -> usize {
        self.engine.lanes()
    }
    fn vision_shares_decode_rope(&self) -> bool {
        self.engine.vision_shares_decode_rope()
    }
    fn lanes_keep_media(&self) -> bool {
        self.engine.lanes_keep_media()
    }
    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        self.engine.serve_lanes(feed)
    }
}

#[cfg(test)]
#[path = "direct_open_tests.rs"]
mod tests;

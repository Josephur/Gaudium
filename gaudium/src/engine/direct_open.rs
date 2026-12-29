//! Shared standalone Direct-SCAL opening primitive used by both [`super::load_engine`] and the
//! standalone CLI modes (`--generate`, `--embed`, `--fp8-calibrate`).
//!
//! Every standalone load resolves the checkpoint's [`DirectTarget`], validates the H6 deployment,
//! NIC profile, options, precision/capability constraints, deferred paths (#783/#784/#785), and
//! family specializations before triggering first-load scale calibration, edited-weight views, or
//! any card acquisition.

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
use crate::verified::KvDtype;
use crate::weight_patch::view::View as WeightPatchView;
use std::path::{Path, PathBuf};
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
}

impl Default for DirectLoad {
    fn default() -> Self {
        Self {
            h6: None,
            expected_target: None,
            nic: None,
            specializations: DirectSpecializations::default(),
            ensure_first_scales: true,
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

    /// Pure, hardware-free preflight for a live standalone Direct engine or diagnostic check.
    /// Does not trigger scale calibration, create temporary edited-weight views, or open any card.
    // TODO(rusty-bends-overhaul): every missing H6, deferred path, option conflict, or unsupported
    // specialization fails here before any calibration or device acquisition starts.
    pub fn preflight(&self, cfg: &EngineConfig) -> Result<DirectPlan, String> {
        self.preflight_inner(cfg, false)
    }

    /// Pure, hardware-free preflight for opening an FP8 activation-scale collector.
    pub fn preflight_calibrator(&self, cfg: &EngineConfig) -> Result<DirectPlan, String> {
        self.preflight_inner(cfg, true)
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
        check_h6_file(&h6)?;
        if let Some(nic) = &self.nic {
            if !nic.is_absolute() || !nic.is_dir() {
                return Err(format!(
                    "Direct NIC profile must be an existing absolute directory: {}",
                    nic.display()
                ));
            }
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
        if calibrating {
            return self.preflight_calibration(cfg, spec, detected, h6);
        }

        let embeddings = spec.is_embedding || cfg.embed_mode;
        if embeddings && (spec.family != ModelFamily::Qwen3 || spec.is_moe()) {
            return Err(format!(
                "Direct embeddings require a dense Qwen3 checkpoint, got {:?}",
                spec.family
            ));
        }
        let engine = detected.load_kind(embeddings, self.specializations.gemma4_check)?;
        if !embeddings && cfg.embed_pooling.is_some() {
            return Err("--pooling requires an embedding model (or --embeddings)".into());
        }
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
        check_bucket_target(cfg, &spec)?;
        if (std::env::var_os("GAUDIUM_Q4_CAPTURE_W12").is_some()
            || std::env::var_os("GAUDIUM_Q4_CAPTURE_HOT").is_some())
            && spec.family != ModelFamily::Qwen4Moe
        {
            return Err("Direct capture requires Qwen4-35B-A3B".into());
        }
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
        check_rope_scaling(cfg, &spec)?;
        check_direct_load(cfg, engine)?;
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

        let mut resolved_cfg = cfg.clone();
        self.check_family_capabilities(&mut resolved_cfg, &spec, engine)?;

        Ok(DirectPlan {
            spec,
            target: detected,
            engine,
            h6,
            nic: self.nic.clone(),
            cfg: resolved_cfg,
            specializations: self.specializations.clone(),
            ensure_first_scales: self.ensure_first_scales,
        })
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
        check_direct_load(cfg, detected.engine)?;
        let mut cal_cfg = cfg.clone();
        cal_cfg.precision = WeightPrecision::Bf16;
        cal_cfg.fp8_calibrate = true;
        Ok(DirectPlan {
            spec,
            target: detected,
            engine: detected.engine,
            h6,
            nic: None,
            cfg: cal_cfg,
            specializations: self.specializations.clone(),
            ensure_first_scales: false,
        })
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

    fn check_family_capabilities(
        &self,
        cfg: &mut EngineConfig,
        spec: &ModelSpec,
        engine: DirectEngine,
    ) -> Result<(), String> {
        match engine {
            DirectEngine::Qwen3Embed => {
                if cfg.lanes != 1 {
                    return Err("Direct embeddings do not support several lanes yet".into());
                }
                if cfg.spec.is_some() {
                    return Err("an embedding model generates nothing, so it takes no drafter".into());
                }
                if !matches!(cfg.kv_dtype, KvDtype::KvBf16) {
                    return Err("Direct embeddings do not support FP8 K/V yet".into());
                }
                if cfg.kv_fp8_values == Some(true) {
                    return Err("Direct embeddings do not support FP8 K/V values".into());
                }
                if cfg.steer_file.is_some() {
                    return Err("Direct embeddings do not support activation steering yet".into());
                }
                if cfg.precision.dense_fp8(spec.fp8_quantized).is_none() {
                    return Err(
                        "Direct embeddings support BF16 and FP8 weights only".into(),
                    );
                }
            }
            DirectEngine::Qwen3 => {
                if cfg.precision.dense_fp8(spec.fp8_quantized).is_none() {
                    return Err("Direct Qwen3 supports BF16 and FP8 weights".into());
                }
                if !matches!(cfg.kv_dtype, KvDtype::KvBf16 | KvDtype::KvFp8) {
                    return Err("Direct Qwen3 supports BF16 or FP8 K/V only".into());
                }
                if let Some(sc) = &cfg.spec {
                    if !matches!(
                        sc.method,
                        SpecMethod::DSpine { .. }
                            | SpecMethod::DFlash2 { .. }
                            | SpecMethod::DFusion
                    ) {
                        return Err(
                            "Direct Qwen3 supports DSpine, DFlash2, or a DFusion seed".into(),
                        );
                    }
                }
            }
            DirectEngine::Qwen4 => {
                if cfg.precision == WeightPrecision::Lbf16 {
                    return Err(
                        "--precision lbf16 is currently only wired for Direct Muse Glimmer".into(),
                    );
                }
                if let Some(sc) = &cfg.spec {
                    if !matches!(sc.method, SpecMethod::DFlash2 { .. } | SpecMethod::DFusion) {
                        return Err("Direct Qwen4 supports DFlash2 or a DFusion seed".into());
                    }
                }
            }
            DirectEngine::MuseGlimmer => {
                if cfg.max_ctx > 1_048_576 {
                    return Err("Direct Muse Glimmer supports --max-ctx up to 1048576".into());
                }
                if let Some(sc) = &cfg.spec {
                    if !matches!(sc.method, SpecMethod::DFlash2 { .. } | SpecMethod::DFusion) {
                        return Err(
                            "Direct Muse Glimmer accepts --mg-dflash2 for the assistant or --dfusion-file for a seed"
                                .into(),
                        );
                    }
                }
                if let Some(draft_dir) = &self.specializations.muse_dflash2 {
                    if !draft_dir.is_dir() {
                        return Err(format!(
                            "DFlash2 drafter directory {} does not exist",
                            draft_dir.display()
                        ));
                    }
                    match &cfg.spec {
                        None => {
                            cfg.spec = Some(super::shared::spec::SpecConfig {
                                method: SpecMethod::DFlash2 {
                                    draft_model: draft_dir.clone(),
                                },
                                draft_k: vec![15],
                            });
                        }
                        Some(sc) => match &sc.method {
                            SpecMethod::DFlash2 { draft_model } if draft_model == draft_dir => {}
                            SpecMethod::DFlash2 { .. } => {
                                return Err(
                                    "the DFlash2 drafter directory differs from the engine configuration"
                                        .into(),
                                );
                            }
                            SpecMethod::DFusion => {
                                return Err(
                                    "a DFusion seed engine loads no drafter checkpoint".into(),
                                );
                            }
                            _ => {
                                return Err(
                                    "Direct Muse Glimmer accepts --mg-dflash2 for the assistant or --dfusion-file for a seed"
                                        .into(),
                                );
                            }
                        },
                    }
                }
            }
            DirectEngine::Gemma4 | DirectEngine::Gemma4Check => {
                crate::core::kv_cache::check_engine_setting_taken(
                    true,
                    false,
                    cfg.kv_dtype,
                    "Gemma 4 Direct",
                )?;
                crate::core::kv_cache::check_values(cfg.kv_fp8_values, "Gemma 4 Direct")?;
            }
            DirectEngine::Inkling2 => {
                crate::core::kv_cache::check_engine_setting_taken(
                    true,
                    false,
                    cfg.kv_dtype,
                    "Inkling 2 Direct",
                )?;
                crate::core::kv_cache::check_values(cfg.kv_fp8_values, "Inkling 2 Direct")?;
            }
            DirectEngine::NemoChonk => {
                super::nemochonk::runtime::engine::resolve_kv_format(
                    cfg.kv_dtype,
                    cfg.kv_fp8_values == Some(true),
                )?;
                super::nemochonk::runtime::engine::resolve_indexer_format(cfg.indexer_kv_dtype)?;
                if let Some(sc) = &cfg.spec {
                    if !matches!(sc.method, SpecMethod::Mtp { .. }) {
                        return Err(
                            "NemoChonk Direct takes --draft-model <id>=mtp or <id>=off".into(),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// Validated standalone Direct load plan produced by [`DirectLoad::preflight`].
#[derive(Debug, Clone)]
pub struct DirectPlan {
    pub spec: ModelSpec,
    pub target: DirectTarget,
    pub engine: DirectEngine,
    pub h6: PathBuf,
    pub nic: Option<PathBuf>,
    pub cfg: EngineConfig,
    pub specializations: DirectSpecializations,
    pub ensure_first_scales: bool,
}

impl DirectPlan {
    /// Effective Qwen4 Direct options for this plan (explicit override or default schedule).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn resolved_qwen4_options(&self) -> Result<super::qwen4::direct::Options, String> {
        if let Some(options) = self.specializations.qwen4_options {
            return Ok(options);
        }
        let diagnostic = self.specializations.qwen4_save_readout.is_some()
            || self.cfg.q4_save_prefill.is_some()
            || self.cfg.q4_resume_prefill.is_some()
            || !self.cfg.step.profile.is_empty()
            || self.nic.is_some();
        super::qwen4::direct::Options::choose(None, None, diagnostic)
    }

    /// Computes the offline HBM reservation (bytes) for this Direct plan without opening any card.
    pub fn serving_bytes(&self) -> Result<u64, String> {
        self.serving_bytes_inner(None)
    }

    /// Like [`Self::serving_bytes`], sizing multi-card NemoChonk stages against an explicit
    /// per-card HBM capacity (`card_dram_bytes`, e.g. `96 << 30` for HL-225) instead of probing
    /// host sysfs PCI topology.
    pub fn serving_bytes_for_dram(&self, card_dram_bytes: u64) -> Result<u64, String> {
        self.serving_bytes_inner(Some(card_dram_bytes))
    }

    fn serving_bytes_inner(&self, card_dram_bytes: Option<u64>) -> Result<u64, String> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = card_dram_bytes;
            Err("Direct memory planning requires Linux x86-64".into())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let nic = self.nic.is_some();
            match self.engine {
                DirectEngine::Qwen3 => {
                    if self.cfg.lanes > 1 {
                        super::qwen3::direct::serving_lanes(&self.cfg, nic).map(|(b, _)| b)
                    } else {
                        super::qwen3::direct::serving_bytes(&self.cfg, nic)
                    }
                }
                DirectEngine::Qwen3Embed => super::qwen3::direct::serving_bytes(&self.cfg, nic),
                DirectEngine::Qwen4 => {
                    if self.cfg.lanes > 1 {
                        super::qwen4::direct::batch_worker::serving_lanes(&self.cfg, &self.spec, nic)
                            .map(|(b, _)| b)
                    } else {
                        let options = self.resolved_qwen4_options()?;
                        let mut spec = self.spec.clone();
                        spec.moe_routed = true;
                        let diagnostic = options != super::qwen4::direct::Options::TOKEN
                            || self.specializations.qwen4_save_readout.is_some()
                            || self.cfg.q4_save_prefill.is_some()
                            || self.cfg.q4_resume_prefill.is_some()
                            || !self.cfg.step.profile.is_empty()
                            || nic;
                        if diagnostic {
                            options.serving_bytes(
                                &spec,
                                self.cfg.prefix_slots,
                                self.cfg.probes_file.as_deref(),
                                nic,
                            )
                        } else {
                            super::qwen4::direct::resolve_formats(&self.cfg, &mut spec)?;
                            options.verifier_bytes(&spec, &self.cfg, nic)
                        }
                    }
                }
                DirectEngine::MuseGlimmer => {
                    if self.cfg.lanes > 1 {
                        super::muse_glimmer::direct::serving_lanes(&self.cfg, nic).map(|(b, _)| b)
                    } else {
                        super::muse_glimmer::direct::serving_bytes_for(&self.cfg, nic)
                    }
                }
                DirectEngine::Gemma4 | DirectEngine::Gemma4Check => {
                    if self.cfg.lanes > 1 {
                        super::gemma4::direct::serving_lanes(&self.cfg, nic).map(|(b, _)| b)
                    } else {
                        super::gemma4::direct::serving_bytes(&self.cfg, nic)
                    }
                }
                DirectEngine::Inkling2 => {
                    super::inkling2::direct::worker::serving_bytes(&self.cfg, nic)
                }
                DirectEngine::NemoChonk => self.nemochonk_serving_bytes(card_dram_bytes),
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn nemochonk_serving_bytes(&self, card_dram_bytes: Option<u64>) -> Result<u64, String> {
        use super::nemochonk::cards::placement::CardBudget;
        use super::nemochonk::runtime::{drafter::DrafterKind, engine as nc_engine};
        use super::nemochonk::spec::NemoChonkSpec;

        let pci_list = nc_engine::resolve_cards_list(self.cfg.cards.as_deref())?;
        let nc_spec = NemoChonkSpec::from_dir(&self.cfg.model_dir).map_err(|e| e.to_string())?;
        let (formats, _settings) = nc_engine::admitted_formats(&self.cfg, &nc_spec)?;
        let nc_spec = nc_spec.with_scan(&formats, true)?;
        let kv_format = nc_engine::resolve_kv_format(
            self.cfg.kv_dtype,
            self.cfg.kv_fp8_values == Some(true),
        )?;
        let indexer_format = nc_engine::resolve_indexer_format(self.cfg.indexer_kv_dtype)?;
        let drafter = match self.cfg.spec.as_ref().map(|s| &s.method) {
            Some(SpecMethod::Mtp { .. }) => DrafterKind::BuiltInMtp {
                depth: super::nemochonk::runtime::drafter::DEFAULT_MTP_DEPTH,
            },
            _ => DrafterKind::None,
        };
        let pcis = super::nemochonk::cards::pci::parse_pci_list(&pci_list)?;
        let cards = pcis.len();
        let explicit_budgets = card_dram_bytes.map(|dram| {
            pcis.into_iter()
                .map(|pci| CardBudget::from_dram_bytes(pci, dram, false))
                .collect()
        });
        let policy = nc_engine::resolve_prefill_tile_policy()?;
        let slot_h = nc_engine::prefill_slot_h()?;
        let tile_rows = nc_engine::resolve_arena_tile_rows_for_spec(
            policy,
            &nc_spec,
            cards,
            self.cfg.max_ctx,
            self.cfg.lanes as usize,
            slot_h,
        )?;
        let plan = nc_engine::plan_from_spec_with_formats_and_slot_h(
            &nc_spec,
            &pci_list,
            self.cfg.max_ctx,
            self.cfg.lanes as usize,
            tile_rows,
            slot_h,
            self.cfg.vision_max_patches > 0,
            drafter,
            Some(kv_format),
            indexer_format,
            &self.cfg.nemochonk_transport,
            explicit_budgets,
        )?;
        Ok(plan
            .placement
            .stages
            .iter()
            .map(|s| s.total_hbm_bytes)
            .max()
            .unwrap_or(0))
    }

    /// Transitions a validated [`DirectPlan`] into [`PreparedDirect`]: resolves automatic cached
    /// mind-reader probes, ensures first-load FP8 activation scales when configured, and
    /// materializes any edited-weight view.
    pub fn prepare(self) -> Result<PreparedDirect, String> {
        let mut cfg = self.cfg.clone();
        // Resolve `--mind-reader auto` to a cached probes file (if present) so Direct engines
        // never see the literal `"auto"` path on standalone loads.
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
        if self.ensure_first_scales && self.target.measures_scales() {
            super::first_scales::ensure(&cfg, &self.h6, false)?;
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

    fn open_calibrator(self) -> Result<Box<dyn MeasuresScales>, String> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Err("Direct requires Linux x86-64".into())
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let h6 = self.h6.as_path();
            match self.engine {
                DirectEngine::MuseGlimmer => {
                    Ok(Box::new(super::muse_glimmer::direct::load(&self.cfg, h6, None)?))
                }
                DirectEngine::Gemma4 => super::gemma4::direct::calibrate(&self.cfg, h6),
                DirectEngine::Qwen4 => {
                    let options = self
                        .specializations
                        .qwen4_options
                        .unwrap_or(super::qwen4::direct::Options::TOKEN);
                    Ok(Box::new(super::qwen4::direct::load_with_options(
                        &self.cfg, h6, None, options,
                    )?))
                }
                DirectEngine::Qwen3 => Ok(Box::new(super::qwen3::direct::load(
                    &self.cfg, h6, None, false,
                )?)),
                _ => Err(
                    "Direct FP8 calibration supports Qwen3, Qwen4, Gemma 4 and Muse Glimmer".into(),
                ),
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
        match plan.engine {
            DirectEngine::Gemma4Check => Err(
                "--g4-direct-check runs a diagnostic self-check instead of returning a live engine"
                    .into(),
            ),
            DirectEngine::Inkling2 => super::inkling2::direct::worker::load(cfg, h6, nic),
            DirectEngine::Gemma4 => super::gemma4::direct::load(cfg, h6, nic),
            DirectEngine::MuseGlimmer => {
                if cfg.lanes > 1 {
                    super::muse_glimmer::direct::descriptor(cfg)?;
                    super::muse_glimmer::direct::worker::start_with_grant(cfg, h6, nic, None)
                } else {
                    match plan.specializations.muse_dflash2.as_deref() {
                        Some(dir) => super::muse_glimmer::direct::load_spec(cfg, h6, dir, nic),
                        None => super::muse_glimmer::direct::load(cfg, h6, nic),
                    }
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
        }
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
    fn decode_recipes(&self) -> Vec<super::DecodeRecipe> {
        self.engine.decode_recipes()
    }
    fn prepare_decode_recipe(
        &self,
        job: &super::DecodeRecipe,
    ) -> Result<super::PreparedDecodeRecipe, String> {
        self.engine.prepare_decode_recipe(job)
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

/// Validates that `path` is not empty and exists as a regular file, for callers sharing H6 checks.
fn check_h6_file(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!(
            "Direct needs an H6 file: {} does not exist",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "direct_open_tests.rs"]
mod tests;

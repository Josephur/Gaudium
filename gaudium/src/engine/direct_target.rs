//! Checkpoint-level Direct routing. Resolve this once before calibration or
//! device acquisition. Aliases may share a target while keeping separate options.
use super::option_support::DirectEngine;
use crate::model_spec::ModelFamily;
use crate::model_text::ModelText;
use std::path::{Path, PathBuf};

/// Common H6 coefficient path configured in the environment (`GAUDIUM_H6`), when non-empty. For `auto` it is the file
/// of [`h6_file`]. If that finds none, it stays `auto`, and the load says why.
pub fn default_h6() -> Option<PathBuf> {
    std::env::var_os("GAUDIUM_H6")
        .filter(|p| !p.is_empty())
        .map(|p| h6_file(PathBuf::from(&p)).unwrap_or_else(|_| p.into()))
}

/// The H6 file that `path` means: itself, or for `auto` the table of the vendor's library on this machine.
pub fn h6_file(path: PathBuf) -> Result<PathBuf, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return super::direct_h6::resolve(path);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    Ok(path)
}

/// Validates that `path` exists as a regular file before calibration or device acquisition.
pub fn check_h6_file(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!(
            "Direct needs an H6 file: {} does not exist",
            path.display()
        ));
    }
    Ok(())
}

/// Shared refusal diagnostic when no H6 file was supplied for a Direct load.
pub fn missing_h6_message(target: DirectTarget) -> String {
    format!(
        "Direct needs an H6 file. Set GAUDIUM_H6 or pass --h6 FILE ({} FILE is also accepted). \
         --h6 auto takes the table from the vendor's library on this machine",
        target.flag
    )
}

#[derive(Debug, Clone, Copy)]
pub struct DirectTarget {
    /// The representative used by the routed server for this group of models.
    pub family: ModelFamily,
    pub engine: DirectEngine,
    pub flag: &'static str,
    pub alias: &'static str,
    /// Family-owned drafting facts shared by loaded workers and pre-load server planning.
    pub drafting: super::shared::spec::DirectDrafting,
}

impl PartialEq for DirectTarget {
    fn eq(&self, other: &Self) -> bool {
        self.family == other.family && self.engine == other.engine
    }
}

impl Eq for DirectTarget {}

macro_rules! target {
    ($family:ident, $engine:ident, $flag:literal, $alias:literal, $drafting:expr) => {
        DirectTarget {
            family: ModelFamily::$family,
            engine: DirectEngine::$engine,
            flag: $flag,
            alias: $alias,
            drafting: $drafting,
        }
    };
}

/// Order of the server's per-family deployment and owner arrays.
pub const FAMILIES: [DirectTarget; 6] = [
    target!(
        Qwen35Dense,
        Qwen3,
        "--q3-direct",
        "--q3-direct-model",
        super::qwen3::DIRECT_DRAFTING
    ),
    target!(
        Qwen4Moe,
        Qwen4,
        "--q4-direct",
        "--q4-direct-model",
        super::qwen4::DIRECT_DRAFTING
    ),
    target!(
        MuseGlimmer,
        MuseGlimmer,
        "--mg-direct",
        "--mg-direct-model",
        super::muse_glimmer::DIRECT_DRAFTING
    ),
    target!(
        Gemma4,
        Gemma4,
        "--g4-direct",
        "--g4-direct-model",
        super::gemma4::spec::DIRECT_DRAFTING
    ),
    target!(
        Inkling2,
        Inkling2,
        "--ik2-direct",
        "--ik2-direct-model",
        super::inkling2::DIRECT_DRAFTING
    ),
    target!(
        NemoChonk,
        NemoChonk,
        "--nemochonk-direct",
        "--nemochonk-direct-model",
        super::nemochonk::runtime::drafter::DIRECT_DRAFTING
    ),
];

/// Refuses weights no Direct engine reads, from the checkpoint's description alone. The geometry of
/// such a file is that of its BF16 release, so nothing else notices before the weights are uploaded.
// TODO(proof #1217): no checkpoint with AutoRound or GPTQ weights, or with a declared format
// no engine reads, reaches a device open.
pub(crate) fn check_weights(spec: &crate::model_spec::ModelSpec) -> Result<(), String> {
    if let Some(format) = &spec.unread_weights {
        return Err(format!(
            "this checkpoint declares {format} weights, which no engine reads. Use a BF16 or FP8 checkpoint of this model"
        ));
    }
    let Some(quantized) = &spec.autoround else { return Ok(()) };
    let format = if quantized.quant_method == "gptq" { "GPTQ" } else { "AutoRound" };
    Err(format!(
        "Direct does not load {format} weights yet (#1036). Use a BF16 or FP8 checkpoint of this model"
    ))
}

/// Refusal message for GGUF checkpoints that Direct does not load yet.
pub(crate) const GGUF_PENDING: &str =
    "Direct GGUF loading is pending (#783). Use a supported checkpoint directory";

impl DirectTarget {
    pub fn for_model(family: ModelFamily) -> Result<Self, String> {
        use ModelFamily::*;
        let owner = match family {
            Qwen3 | Qwen3Moe | Qwen35Dense | Qwen35Moe => Qwen35Dense,
            Qwen4Moe | MuseGlimmer | Gemma4 | Inkling2 | NemoChonk => family,
            Gemma4Assistant => {
                return Err("Gemma 4 Assistant is a drafter, not a standalone checkpoint".into())
            }
        };
        FAMILIES
            .into_iter()
            .find(|t| t.family == owner)
            .ok_or_else(|| format!("no Direct owner for {family:?}"))
    }

    /// Single authoritative GGUF admission rule: a GGUF passes only when it carries unambiguous
    /// dense Qwen3 / Qwen3-VL embedding metadata (`gguf::qwen3::is_embedding_gguf`), OR when the
    /// user explicitly requested embedding mode (`explicit_embed`) on a dense Qwen3 / Qwen3-VL GGUF.
    // TODO(proof #1217): every GGUF checkpoint outside admitted dense Qwen3 embeddings
    // fails closed with `#783` before a card is opened.
    pub(crate) fn gguf_admitted(g: &crate::gguf::Gguf, explicit_embed: bool) -> bool {
        crate::gguf::qwen3::is_embedding_gguf(g)
            || (explicit_embed && crate::gguf::qwen3::is_family(g))
    }

    /// Rejects GGUF files outside [`Self::gguf_admitted`] before `ModelText::spec()` runs, so
    /// unknown or deferred GGUF architectures always return `#783`.
    pub(crate) fn check_gguf_head_for(text: &ModelText, explicit_embed: bool) -> Result<(), String> {
        if let Some(g) = text.gguf() {
            if !Self::gguf_admitted(g, explicit_embed) {
                return Err(GGUF_PENDING.into());
            }
        }
        Ok(())
    }

    /// Whether a GGUF checkpoint is supported on Direct for `explicit_embed`.
    pub(crate) fn gguf_supported(
        text: &ModelText,
        spec: &crate::model_spec::ModelSpec,
        explicit_embed: bool,
    ) -> bool {
        text.gguf()
            .is_some_and(|g| Self::gguf_admitted(g, explicit_embed))
            && spec.family == ModelFamily::Qwen3
            && !spec.is_moe()
            && (spec.is_embedding || explicit_embed)
    }

    pub fn checkpoint(text: &ModelText) -> Result<Self, String> {
        Self::checkpoint_for(text, false)
    }

    pub fn checkpoint_for(text: &ModelText, explicit_embed: bool) -> Result<Self, String> {
        Self::check_gguf_head_for(text, explicit_embed)?;
        Self::from_spec_for(text, &text.spec()?, explicit_embed)
    }

    pub fn from_spec(
        text: &ModelText,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<Self, String> {
        Self::from_spec_for(text, spec, false)
    }

    pub fn from_spec_for(
        text: &ModelText,
        spec: &crate::model_spec::ModelSpec,
        explicit_embed: bool,
    ) -> Result<Self, String> {
        if let Some(g) = text.gguf() {
            if !Self::gguf_supported(text, spec, explicit_embed) {
                return Err(GGUF_PENDING.into());
            }
            crate::gguf::qwen3::validate_tensors(g, spec)?;
        }
        check_weights(spec)?;
        Self::for_model(spec.family)
    }

    /// The standalone collector and the automatic first load use the same
    /// activation-table support. Other families keep their own scale policy.
    pub fn measures_scales(self) -> bool {
        use DirectEngine::*;
        matches!(self.engine, Qwen3 | Qwen4 | Gemma4 | MuseGlimmer)
    }

    pub fn load_kind(self, embeddings: bool, check: bool) -> Result<DirectEngine, String> {
        use DirectEngine::*;
        match (self.engine, embeddings, check) {
            (engine, false, false) => Ok(engine),
            (Qwen3, true, false) => Ok(Qwen3Embed),
            (Gemma4, false, true) => Ok(Gemma4Check),
            (_, _, true) => Err("--g4-direct-check requires Gemma 4 generation".into()),
            _ => Err("Direct embeddings require a Qwen3 embedding checkpoint".into()),
        }
    }

    /// Resolves planned draft widths and sampling support for an unloaded Direct model of
    /// `family` and `lanes` lanes from the family's own drafting description.
    pub fn planned_drafting(
        family: ModelFamily,
        kind: &str,
        lanes: usize,
        beside: Option<&Path>,
        ks: &mut Vec<u64>,
    ) -> bool {
        Self::for_model(family).is_ok_and(|target| target.drafting.apply(kind, lanes, beside, ks))
    }

    /// The most drafts a prompt lookup of this process puts in a step beside drafter `kind` (0: none).
    pub fn lookup_drafts(family: ModelFamily, kind: &str) -> u64 {
        Self::for_model(family).ok().and_then(|t| t.drafting.lookup).map_or(0, |most| most(kind))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_spec::ModelSpec;
    use DirectEngine as E;
    use ModelFamily::*;

    /// Card opens cannot run in a host suite. Check the publication at each real Direct
    /// owner boundary, with one row for every family the server can route to.
    #[test]
    fn every_direct_family_publishes_hbm_before_it_can_serve() {
        type Publication = (&'static str, &'static str, &'static str, &'static str);
        let owners: [(E, &[Publication]); FAMILIES.len()] = [
            (E::Qwen3, &[
                (
                    include_str!("qwen3/direct/runtime.rs"),
                    "let mut s = match",
                    "super::engine::publish(&report, &live)",
                    "s.install_h6",
                ),
                (
                    include_str!("qwen3/direct/engine.rs"),
                    "pub(super) fn publish",
                    "report.publish_live(live)",
                    "pub fn load(",
                ),
                (
                    include_str!("direct_worker/dspine.rs"),
                    "let worker = spawn(cfg, model",
                    "expected.publish_live(&worker.live)",
                    "Ok(Box::new(worker))",
                ),
            ]),
            (E::Qwen4, &[
                (
                    include_str!("qwen4/direct/decode.rs"),
                    r#"live.set_phase("loading", "preparing Direct-SCAL programs")"#,
                    "mem_report.publish_live(&live)",
                    "session.hbm_max_alloc()",
                ),
                (
                    include_str!("qwen4/direct/decode/speculative.rs"),
                    "setup.report.log_plan()",
                    "setup.report.publish_live(&live)",
                    "session.install_h6",
                ),
                (
                    include_str!("qwen4/direct/multi/live/lanes.rs"),
                    r#"live.set_phase("loading", "opening Direct-SCAL lanes")"#,
                    "setup.report.publish_live(&live)",
                    "open_compact_session(",
                ),
            ]),
            (E::MuseGlimmer, &[
                (
                    include_str!("muse_glimmer/direct/engine.rs"),
                    "mem_report.log_plan()",
                    "mem_report.publish_live(&live)",
                    r#"live.set_phase("idle", "ready")"#,
                ),
                (
                    include_str!("muse_glimmer/direct/batch.rs"),
                    "let (report, _) = report_of(&planned",
                    "Owner::open(model_dir, lanes, &report, parent)",
                    "let session = match profile",
                ),
            ]),
            (E::Gemma4, &[
                (
                    include_str!("gemma4/direct/worker.rs"),
                    "let files = adm.files(cfg)?",
                    "Owner::open(&cfg.model_dir, cfg.lanes.max(1) as u32, &adm.report, parent)",
                    "let plan = adm.taps.take()",
                ),
            ]),
            (E::Inkling2, &[
                (
                    include_str!("inkling2/direct/runtime.rs"),
                    "let (report, _) = model.plan.mem_report",
                    "Owner::open(&o.model_dir, u32::try_from(o.lanes).map_err(s)?, &report, o.parent)",
                    "let lease = &owner.lease",
                ),
            ]),
            (E::NemoChonk, &[
                (
                    include_str!("nemochonk/cards/direct_stage/live_worker.rs"),
                    "LiveReporter::for_active_device",
                    "DirectStageBackend::open_stage(",
                    "serve_card_worker_with(",
                ),
                (
                    include_str!("nemochonk/cards/direct_stage/backend/open.rs"),
                    "let (mut session, has_compact_mme, session_config)",
                    "report.publish_live(&live)",
                    "let init_res",
                ),
            ]),
        ];
        let publishes_before = |(source, start, report, end): Publication| {
            source.split_once(start).and_then(|(_, rest)| rest.split_once(end))
                .is_some_and(|(opening, _)| opening.contains(report))
        };
        for (target, (engine, paths)) in FAMILIES.into_iter().zip(owners) {
            assert_eq!(target.engine, engine, "Direct HBM publication table");
            assert!(!paths.is_empty(), "{engine:?} has no HBM publication boundary");
            for &path in paths {
                assert!(publishes_before(path), "{engine:?} stopped reporting at {}", path.2);
            }
        }
        assert!(publishes_before((
            include_str!("direct_owner.rs"),
            r#"live.set_phase("loading", "opening Direct batch")"#,
            "report.publish_live(&live)",
            "Ok(Self {",
        )), "shared batch owner stopped publishing its HBM report");
    }

    #[test]
    fn every_text_family_has_one_owner_and_a_matching_legacy_selector() {
        for (models, engine, flag) in [
            (
                &[Qwen3, Qwen3Moe, Qwen35Dense, Qwen35Moe][..],
                E::Qwen3,
                "--q3-direct",
            ),
            (&[Qwen4Moe], E::Qwen4, "--q4-direct"),
            (&[Gemma4], E::Gemma4, "--g4-direct"),
            (&[Inkling2], E::Inkling2, "--ik2-direct"),
            (&[MuseGlimmer], E::MuseGlimmer, "--mg-direct"),
            (&[NemoChonk], E::NemoChonk, "--nemochonk-direct"),
        ] {
            for &model in models {
                let t = DirectTarget::for_model(model).unwrap();
                assert_eq!(t.flag, flag);
                assert_eq!(t.measures_scales(), !matches!(engine, E::Inkling2 | E::NemoChonk));
                assert_eq!(t.alias, format!("{flag}-model"));
                assert_eq!(t.load_kind(false, false), Ok(engine));
                assert_eq!(
                    t.load_kind(true, false).ok(),
                    (engine == E::Qwen3).then_some(E::Qwen3Embed)
                );
                assert_eq!(
                    t.load_kind(false, true).ok(),
                    (engine == E::Gemma4).then_some(E::Gemma4Check)
                );
                assert!(t.load_kind(true, true).is_err());
            }
        }
        assert!(DirectTarget::for_model(Gemma4Assistant).is_err());
    }

    /// The size of the checkpoint is one Direct runs, so only its weights can refuse it.
    #[test]
    fn autoround_and_gptq_weights_are_refused_by_their_description() {
        let dir = std::env::temp_dir().join(format!("gaudium-direct-weights-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let block_fp8 = crate::engine::moe::tests::QWEN36_MOE_CONFIG;
        let target = |config: &str| {
            std::fs::write(dir.join("config.json"), config).unwrap();
            DirectTarget::checkpoint(&ModelText::open(&dir).unwrap())
        };
        assert_eq!(target(block_fp8).unwrap().engine, E::Qwen3);
        for (method, name) in [("auto-round", "AutoRound"), ("autoround", "AutoRound"), ("GPTQ", "GPTQ")] {
            let config = block_fp8.replacen(r#""quant_method": "fp8""#, &format!(r#""quant_method": "{method}", "bits": 4"#), 1);
            assert_ne!(config, block_fp8);
            let refusal = target(&config).unwrap_err();
            assert!(refusal.contains(&format!("{name} weights")) && refusal.contains("BF16 or FP8"), "{refusal}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `config`, and `declared` as its `quantization_config`.
    fn declaring(config: &str, declared: &str) -> ModelSpec {
        let mut config = config.trim_start().strip_prefix('{').unwrap().to_owned();
        if let Some(at) = config.find(r#""quantization_config""#) {
            let end = at + config[at..].find('}').unwrap() + 1;
            config.replace_range(at..end, r#""before": 0"#);
        }
        ModelSpec::from_config_json(&format!(r#"{{"quantization_config": {declared}, {config}"#)).unwrap()
    }

    const FP8: &str = r#"{"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]}"#;
    const FLOAT_CODES: &str = r#"{"config_groups": {"FP8_BLOCK": {"format": "float-quantized", "weights": {"num_bits": 8, "type": "float"}}},
        "format": "float-quantized", "quant_method": "compressed-tensors", "quantization_status": "compressed"}"#;
    const QWEN3_8B: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288,
        "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936}"#;
    const GEMMA4: &str = r#"{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "text_config": {"model_type": "gemma4_text",
        "hidden_size": 2560, "intermediate_size": 10240, "num_hidden_layers": 42, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 256, "vocab_size": 262144}}"#;

    fn accepted(config: &str, declared: &str, family: ModelFamily, fp8: bool) {
        let spec = declaring(config, declared);
        assert_eq!((spec.family, spec.fp8_quantized, &spec.unread_weights), (family, fp8, &None), "{declared}");
        check_weights(&spec).unwrap();
    }

    // The declarations of the published checkpoints Direct loads.
    #[test]
    fn the_fp8_file_of_dense_qwen3_is_read() {
        accepted(QWEN3_8B, FP8, Qwen3, true);
    }

    #[test]
    fn the_fp8_file_of_qwen38_is_read() {
        accepted(crate::vision::test_util::QWEN38_27B_CONFIG, FP8, Qwen35Dense, true);
    }

    #[test]
    fn the_fp8_files_of_qwen36_and_holo4_are_read() {
        for declared in [FP8, FLOAT_CODES] {
            accepted(crate::engine::moe::tests::QWEN36_MOE_CONFIG, declared, Qwen35Moe, true);
        }
    }

    #[test]
    fn the_fp8_file_of_qwen4_is_read_without_a_code_format() {
        let declared = r#"{"quant_method": "fp8", "weight_per_tensor": false, "activation_scheme": "dynamic", "weight_block_size": [128, 128]}"#;
        accepted(include_str!("../../tests/data/qwen4-moe.json"), declared, Qwen4Moe, true);
    }

    #[test]
    fn the_fp8_file_of_glimmer_is_read() {
        accepted(&crate::engine::muse_glimmer::tests::glimmer_15_config(), FLOAT_CODES, MuseGlimmer, true);
    }

    #[test]
    fn the_fp8_file_of_gemma4_is_read() {
        accepted(GEMMA4, FLOAT_CODES, Gemma4, true);
    }

    #[test]
    fn the_nvfp4_codes_of_inkling2_are_its_own() {
        let config = crate::engine::inkling2::vision::tests::CONFIG;
        accepted(config, r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#, Inkling2, false);
        for declared in [r#"{"quant_method": "modelopt", "quant_algo": "INT4_AWQ"}"#, FP8] {
            assert!(check_weights(&declaring(config, declared)).is_err(), "{declared}");
        }
    }

    #[test]
    fn nemochonk_declares_its_codes_in_its_own_file() {
        let spec = ModelSpec::from_config_json(crate::model_spec::nemochonk::tests::NANO_PARAMS).unwrap();
        assert_eq!((spec.family, &spec.unread_weights), (NemoChonk, &None));
        check_weights(&spec).unwrap();
    }

    #[test]
    fn a_checkpoint_without_a_declaration_has_plain_weights() {
        for declared in ["null", r#""none""#] {
            accepted(QWEN3_8B, declared, Qwen3, false);
        }
    }

    #[test]
    fn weights_no_engine_reads_are_refused_by_their_name() {
        for (declared, name) in [
            (r#"{"quant_method": "awq", "bits": 4}"#, "awq"),
            (r#"{"quant_method": "BitsAndBytes", "load_in_4bit": true}"#, "bitsandbytes"),
            (r#"{"quant_method": "modelopt", "quant_algo": "NVFP4"}"#, "modelopt"),
            (r#"{"quant_method": "something-new"}"#, "something-new"),
            (r#"{"quant_method": "fp8", "fmt": "e5m2"}"#, "fp8 (e5m2)"),
            (r#"{"quant_method": "compressed-tensors", "format": "pack-quantized"}"#, "compressed-tensors (pack-quantized)"),
            (r#"{"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}"#, "compressed-tensors (nvfp4-pack-quantized)"),
            (r#"{"quant_method": "compressed-tensors"}"#, "compressed-tensors (no format)"),
            (r#"{"load_in_4bit": true}"#, "no quant_method"),
        ] {
            for config in [QWEN3_8B, crate::engine::moe::tests::QWEN36_MOE_CONFIG, GEMMA4] {
                let spec = declaring(config, declared);
                assert!(!spec.fp8_quantized, "{declared}");
                let refusal = check_weights(&spec).unwrap_err();
                assert!(refusal.contains(name) && refusal.contains("BF16 or FP8"), "{refusal}");
            }
        }
    }
}

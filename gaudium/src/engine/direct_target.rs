//! Checkpoint-level Direct routing. Resolve this once before calibration or
//! device acquisition. Aliases may share a target while keeping separate options.
use super::option_support::DirectEngine;
use crate::model_spec::ModelFamily;
use crate::model_text::ModelText;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectTarget {
    /// The representative used by the routed server for this group of models.
    pub family: ModelFamily,
    pub engine: DirectEngine,
    pub flag: &'static str,
    pub alias: &'static str,
}

macro_rules! target {
    ($family:ident, $engine:ident, $flag:literal, $alias:literal) => {
        DirectTarget {
            family: ModelFamily::$family,
            engine: DirectEngine::$engine,
            flag: $flag,
            alias: $alias,
        }
    };
}

/// Order of the server's per-family deployment and owner arrays.
pub const FAMILIES: [DirectTarget; 6] = [
    target!(Qwen35Dense, Qwen3, "--q3-direct", "--q3-direct-model"),
    target!(Qwen4Moe, Qwen4, "--q4-direct", "--q4-direct-model"),
    target!(MuseGlimmer, MuseGlimmer, "--mg-direct", "--mg-direct-model"),
    target!(Gemma4, Gemma4, "--g4-direct", "--g4-direct-model"),
    target!(Inkling2, Inkling2, "--ik2-direct", "--ik2-direct-model"),
    target!(NemoChonk, NemoChonk, "--nemochonk-direct", "--nemochonk-direct-model"),
];

/// Refuses weights no Direct engine reads, from the checkpoint's description alone. The geometry of
/// such a file is that of its BF16 release, so nothing else notices before the weights are uploaded.
// TODO(rusty-bends-overhaul): no checkpoint with AutoRound or GPTQ weights reaches a device open.
pub(crate) fn check_weights(spec: &crate::model_spec::ModelSpec) -> Result<(), String> {
    let Some(quantized) = &spec.autoround else { return Ok(()) };
    let format = if quantized.quant_method == "gptq" { "GPTQ" } else { "AutoRound" };
    Err(format!(
        "Direct does not load {format} weights yet (#1036). Use a BF16 or FP8 checkpoint of this model"
    ))
}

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

    pub fn checkpoint(text: &ModelText) -> Result<Self, String> {
        Self::from_spec(text, &text.spec()?)
    }

    pub fn from_spec(
        text: &ModelText,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<Self, String> {
        if text.gguf().is_some() {
            return Err(
                "Direct GGUF loading is pending (#783). Use a supported checkpoint directory"
                    .into(),
            );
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use DirectEngine as E;
    use ModelFamily::*;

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
}

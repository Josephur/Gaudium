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
    /// Family-owned drafting facts shared by loaded workers and pre-load server planning.
    pub drafting: super::shared::spec::DirectDrafting,
}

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
        ks: &mut Vec<u64>,
    ) -> bool {
        Self::for_model(family).is_ok_and(|target| target.drafting.apply(kind, lanes, ks))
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
}

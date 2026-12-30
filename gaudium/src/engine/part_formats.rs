//! The number format of each part of a model that an option of its own names: one name a part, for every family.
//!
//! `--precision` speaks for all matrices of the layers. The options here name one part of them and win over it:
//! `--experts`, `--dense`, `--recurrent`, `--attention`, `--latent` and, of a drafter with experts,
//! `--draft-experts`. A family that stores or runs a part together with others takes the word that agrees with
//! theirs and refuses any other: nothing follows an option but the part it names.
use crate::engine::fp8_graph::WeightPrecision;
use crate::model_spec::{ModelFamily, ModelSpec};

/// The format of one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartFormat {
    Bf16,
    Fp8,
    /// The low-bit format the checkpoint stores.
    File,
}

impl PartFormat {
    pub const fn word(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::File => "file",
        }
    }
}

/// The parts an option named (`None`: nobody did, `--precision` or the checkpoint speaks for it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartFormats {
    /// The routed experts.
    pub experts: Option<PartFormat>,
    /// The dense feed-forward blocks and the shared experts.
    pub dense: Option<PartFormat>,
    /// The wide products of the recurrent mixers.
    pub recurrent: Option<PartFormat>,
    /// The projections of the attention.
    pub attention: Option<PartFormat>,
    /// The projections into and out of the experts' latent space.
    pub latent: Option<PartFormat>,
    /// The routed experts of a drafter.
    pub draft_experts: Option<PartFormat>,
}

/// What a load runs its single parts in, as the model screen offers them. All empty for a family whose engine
/// has one format for the matrices of its layers: `--precision` is the choice there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadedParts {
    pub formats: PartFormats,
    /// The own layers of a drafter whose output layer has a format of its own (`--draft-fp8`).
    pub draft_layers: Option<PartFormat>,
}

/// The parts of [`LoadedParts`]: the key of each on the model screen, and its name there.
pub const SCREEN: [(&str, &str); 7] = [
    ("experts", "Experts"),
    ("dense", "Dense blocks and shared experts"),
    ("recurrent", "Recurrent mixers"),
    ("attention", "Attention"),
    ("latent", "Projections of the experts"),
    ("draftExperts", "Drafter: experts"),
    ("draftLayers", "Drafter: layers"),
];

impl LoadedParts {
    /// The format of each part, in the order of [`SCREEN`].
    pub const fn all(self) -> [Option<PartFormat>; 7] {
        let PartFormats { experts, dense, recurrent, attention, latent, draft_experts } = self.formats;
        [experts, dense, recurrent, attention, latent, draft_experts, self.draft_layers]
    }

    // TODO(proof #1217): `Self::of(p.all()) == p`, so a click on one part changes that part alone.
    pub const fn of(all: [Option<PartFormat>; 7]) -> Self {
        let [experts, dense, recurrent, attention, latent, draft_experts, draft_layers] = all;
        Self { formats: PartFormats { experts, dense, recurrent, attention, latent, draft_experts }, draft_layers }
    }

    /// These parts with part `i` of [`SCREEN`] in `format`.
    pub const fn with(self, i: usize, format: PartFormat) -> Self {
        let mut all = self.all();
        all[i] = Some(format);
        Self::of(all)
    }

    /// The parts of the drafter follow a drafter: none is named without one.
    pub const fn without_drafter(self) -> Self {
        let mut all = self.all();
        (all[5], all[6]) = (None, None);
        Self::of(all)
    }
}

/// The options, in the order of [`PartFormats::named`].
pub const OPTIONS: [&str; 6] = ["--experts", "--dense", "--recurrent", "--attention", "--latent", "--draft-experts"];

impl PartFormats {
    /// Reads `word` as the format of the part `option` names.
    // TODO(proof #1217): an option sets its own part and no other.
    pub fn set(&mut self, option: &str, word: &str) -> Result<(), String> {
        let experts = matches!(option, "--experts" | "--draft-experts");
        let format = match word.trim() {
            "bf16" => PartFormat::Bf16,
            "fp8" => PartFormat::Fp8,
            "file" if experts => PartFormat::File,
            other => {
                let words = if experts { "bf16, fp8 or file (as the checkpoint stores them)" } else { "bf16 or fp8" };
                return Err(format!("{option} is {words}, not {other:?}"));
            }
        };
        *match option {
            "--experts" => &mut self.experts,
            "--dense" => &mut self.dense,
            "--recurrent" => &mut self.recurrent,
            "--attention" => &mut self.attention,
            "--latent" => &mut self.latent,
            "--draft-experts" => &mut self.draft_experts,
            _ => return Err(format!("{option} names no part of a model")),
        } = Some(format);
        Ok(())
    }

    /// The parts that were named, with the option of each.
    pub fn named(self) -> impl Iterator<Item = (&'static str, PartFormat)> {
        let Self { experts, dense, recurrent, attention, latent, draft_experts } = self;
        OPTIONS.into_iter().zip([experts, dense, recurrent, attention, latent, draft_experts]).filter_map(|(o, f)| Some((o, f?)))
    }

    /// `--precision` with these parts, for a family whose engine runs its matrices in one format and its
    /// experts in another at most (all but NemoChonk, which has a format for each part).
    // TODO(proof #1217): the result runs every named part in its format, or the load is refused.
    pub fn with(self, asked: WeightPrecision, spec: &ModelSpec) -> Result<WeightPrecision, String> {
        use PartFormat::{Bf16, File, Fp8};
        if self == Self::default() {
            return Ok(asked);
        }
        let whole = asked.of_checkpoint(spec);
        if let Some(format) = self.draft_experts {
            return Err(format!("--draft-experts {}: only a NemoChonk drafter has routed experts", format.word()));
        }
        if self.latent.is_some() {
            return Err("--latent: only the experts of NemoChonk have a latent space".into());
        }
        if self.recurrent.is_some() && spec.n_linear_layers() == 0 {
            return Err("--recurrent: this model has no recurrent layers".into());
        }
        if self.experts.is_some() && !spec.is_moe() {
            return Err("--experts: this model routes no experts".into());
        }
        if whole == WeightPrecision::Lbf16 {
            return Err("--precision lbf16 packs every matrix of the layers: leave the options of single parts out".into());
        }
        // (the layers' own matrices have one format)
        let mut layers: Option<(&str, PartFormat)> = None;
        let own = Self { experts: None, ..self };
        for (option, format) in own.named() {
            match layers {
                Some((first, other)) if other != format => {
                    return Err(format!("{first} {} and {option} {}: this model's layers run in one format so far (#447)", other.word(), format.word()));
                }
                _ => layers = Some((option, format)),
            }
        }
        // whether the layers and the experts are in FP8 with `--precision` alone
        let (dense, experts) = match whole {
            WeightPrecision::Fp8 | WeightPrecision::Fp8All => (true, spec.is_moe()),
            WeightPrecision::HybridMoeFp8 => (false, true),
            _ => (false, false),
        };
        if let Some((option, format)) = layers.filter(|(_, f)| (*f == Fp8) != dense) {
            let parts = usize::from(self.dense.is_some()) + usize::from(self.attention.is_some()) + usize::from(self.recurrent.is_some());
            let all = 2 + usize::from(spec.n_linear_layers() > 0);
            if parts != all {
                return Err(format!("{option} {}: this model's layers run in one format so far (#447): name it with --precision", format.word()));
            }
        }
        let dense = layers.map_or(dense, |(_, f)| f == Fp8);
        let stored_low = spec.family == ModelFamily::Inkling2;
        let experts = match self.experts {
            None => experts,
            Some(Fp8) => true,
            Some(File) if stored_low => false,
            Some(Bf16) if !stored_low => false,
            Some(File) => return Err("--experts file: this checkpoint stores its experts as its other matrices, in BF16 or FP8: write one of them".into()),
            Some(Bf16) => return Err("--experts bf16: this model runs its experts in the low-bit format of the file (--experts file) or in FP8".into()),
        };
        match (dense, experts) {
            (false, false) => Ok(WeightPrecision::Bf16),
            (false, true) => Ok(WeightPrecision::HybridMoeFp8),
            (true, false) if spec.is_moe() => Err("FP8 layers beside experts in another format are not built yet (#447)".into()),
            (true, _) => Ok(WeightPrecision::Fp8All.form(spec.family)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use WeightPrecision as P;

    fn parts(all: &[(&str, &str)]) -> PartFormats {
        let mut p = PartFormats::default();
        all.iter().for_each(|(option, word)| p.set(option, word).unwrap());
        p
    }

    #[test]
    fn a_click_on_a_part_changes_that_part_alone() {
        let start = LoadedParts::of([Some(PartFormat::Bf16); 7]);
        for i in 0..SCREEN.len() {
            let next = start.with(i, PartFormat::Fp8);
            let moved: Vec<usize> = (0..SCREEN.len()).filter(|&k| next.all()[k] != start.all()[k]).collect();
            assert_eq!((moved, LoadedParts::of(next.all())), (vec![i], next));
        }
        let alone = start.without_drafter();
        assert_eq!((alone.formats.draft_experts, alone.draft_layers, alone.formats.latent), (None, None, Some(PartFormat::Bf16)));
        assert_eq!(LoadedParts::default().all(), [None; 7]);
    }

    #[test]
    fn an_option_names_its_own_part_alone() {
        for option in OPTIONS {
            for word in ["bf16", "fp8"] {
                let named: Vec<_> = parts(&[(option, word)]).named().map(|(o, f)| (o, f.word())).collect();
                assert_eq!(named, [(option, word)]);
            }
            assert!(PartFormats::default().set(option, "auto").unwrap_err().contains(option));
            assert_eq!(PartFormats::default().set(option, "file").is_ok(), option.ends_with("experts"));
        }
        assert!(PartFormats::default().set("--precision", "fp8").is_err());
    }

    #[test]
    fn the_parts_of_a_family_with_one_or_two_formats_agree_or_are_refused() {
        let spec = |family, experts: bool, linear: bool| ModelSpec {
            family,
            n_experts: 8 * u64::from(experts),
            layer_types: vec![if linear { "linear_attention" } else { "full_attention" }.into()],
            fp8_quantized: false,
            ..crate::engine::qwen4::tests::spec_35b()
        };
        let mg = spec(ModelFamily::MuseGlimmer, false, false);
        let q36 = spec(ModelFamily::Qwen35Moe, true, true);
        let q4 = spec(ModelFamily::Qwen4Moe, true, true);
        let ik = spec(ModelFamily::Inkling2, true, false);
        let of = |spec: &ModelSpec, p, all: &[(&str, &str)]| parts(all).with(p, spec);
        for p in [P::Auto, P::Bf16, P::Fp8, P::Fp8All, P::HybridMoeFp8, P::Lbf16] {
            assert_eq!([&mg, &q36, &q4, &ik].map(|s| of(s, p, &[])), [(); 4].map(|_| Ok(p)), "nothing named changes nothing");
        }
        // the experts have an option of their own, and it says what `hybrid-moe-fp8` says
        for spec in [&q4, &ik] {
            assert_eq!(of(spec, P::Auto, &[("--experts", "fp8")]), Ok(P::HybridMoeFp8));
            assert_eq!(of(spec, P::Bf16, &[("--experts", "fp8")]), Ok(P::HybridMoeFp8));
        }
        assert_eq!(of(&q4, P::HybridMoeFp8, &[("--experts", "bf16")]), Ok(P::Bf16));
        assert_eq!(of(&ik, P::HybridMoeFp8, &[("--experts", "file")]), Ok(P::Bf16));
        assert!(of(&q4, P::Auto, &[("--experts", "file")]).is_err() && of(&ik, P::Auto, &[("--experts", "bf16")]).is_err());
        assert_eq!(of(&q36, P::Fp8, &[("--experts", "fp8"), ("--dense", "fp8")]), Ok(P::Fp8));
        assert!(of(&q36, P::Fp8, &[("--experts", "bf16")]).unwrap_err().contains("#447"));
        // a part of the layers alone is refused, all of them together are `--precision`
        assert!(of(&mg, P::Bf16, &[("--dense", "fp8")]).unwrap_err().contains("--precision"));
        assert!(of(&mg, P::Fp8, &[("--attention", "bf16")]).unwrap_err().contains("--precision"));
        assert_eq!(of(&mg, P::Fp8, &[("--attention", "fp8")]), Ok(P::Fp8));
        assert_eq!(of(&mg, P::Bf16, &[("--attention", "fp8"), ("--dense", "fp8")]), Ok(P::Fp8));
        assert!(of(&mg, P::Bf16, &[("--attention", "fp8"), ("--dense", "bf16")]).unwrap_err().contains("one format"));
        // parts the model has not
        for (option, spec) in [("--experts", &mg), ("--recurrent", &mg), ("--latent", &q4), ("--draft-experts", &q4)] {
            assert!(of(spec, P::Fp8, &[(option, "fp8")]).unwrap_err().contains(option), "{option}");
        }
        assert!(of(&mg, P::Lbf16, &[("--dense", "bf16")]).unwrap_err().contains("lbf16"));
    }
}

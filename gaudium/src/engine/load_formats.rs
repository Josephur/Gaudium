//! Which formats each model family loads on the Direct engine, in one place: what the model screen
//! offers, and what it greys out with a reason.
//!
//! Every format some engine of this program runs is named here for every family, by exhaustive matches: a
//! new format or a new family does not compile without an answer. An answer is about the family's code
//! alone. Whether one load of it is possible (its files are there, it fits the card) is decided by the
//! checks a server start runs, and those have the last word: `server::formats` asks them for every choice
//! it offers, and its test holds this table to them, both ways.
use crate::core::kv_cache::KvDtype;
use crate::engine::{fp8_graph::WeightPrecision, qwen3::spec::SpecMethod, EngineConfig};
use crate::model_spec::{ModelFamily, ModelSpec};

/// Whether a family's Direct engine runs a format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    Built,
    /// It could run and nobody has built it: the issue that asks for it (0: none), and what is missing.
    NotYet(u32, &'static str),
    /// It does not apply to the model, and why.
    Never(&'static str),
}
use Support::{Built, Never, NotYet};

/// The issue that lists every format every family should have.
const ALL_FORMATS: u32 = 447;
const INKLING: u32 = 425;
const GEMMA: u32 = 424;
/// The most lanes of a Qwen3.6 that routes experts.
// TODO(rusty-bends-overhaul): the limit of its engine's admission.
pub(crate) const ROUTED_LANES: u64 = 8;

/// What the answers depend on besides the family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub family: ModelFamily,
    /// The model routes experts.
    pub experts: bool,
    pub lanes: u64,
    /// The load embeds texts and writes none.
    pub embeds: bool,
}

impl Shape {
    pub fn of(spec: &ModelSpec, lanes: u64, embeds: bool) -> Self {
        Self { family: spec.family, experts: spec.is_moe(), lanes, embeds: embeds || spec.is_embedding }
    }
}

/// The formats of the weights. `LowBit`: a checkpoint in 2 to 8 bits (GGUF, AutoRound), run as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    Bf16,
    Fp8,
    Fp8Experts,
    Lbf16,
    LowBit,
}

impl Weights {
    pub const ALL: [Self; 5] = [Self::Bf16, Self::Fp8, Self::Fp8Experts, Self::Lbf16, Self::LowBit];

    /// The format a load of `precision`, in its family's name ([`WeightPrecision::form`]), runs; `None`:
    /// the checkpoint decides.
    pub fn of(precision: WeightPrecision) -> Option<Self> {
        match precision {
            WeightPrecision::Auto => None,
            WeightPrecision::Bf16 => Some(Self::Bf16),
            WeightPrecision::Fp8 | WeightPrecision::Fp8All => Some(Self::Fp8),
            WeightPrecision::HybridMoeFp8 => Some(Self::Fp8Experts),
            WeightPrecision::Lbf16 => Some(Self::Lbf16),
        }
    }

    /// The `--precision` that asks for it. A low-bit checkpoint is another model on disk.
    pub fn precision(self) -> Option<WeightPrecision> {
        match self {
            Self::Bf16 => Some(WeightPrecision::Bf16),
            Self::Fp8 => Some(WeightPrecision::Fp8All),
            Self::Fp8Experts => Some(WeightPrecision::HybridMoeFp8),
            Self::Lbf16 => Some(WeightPrecision::Lbf16),
            Self::LowBit => None,
        }
    }

    /// The name on the page. (`--precision fp8` is the family's own FP8 form; here it is every matrix.)
    pub fn word(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            _ => self.precision().map_or("low-bit", WeightPrecision::flag_name),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Fp8 => "FP8",
            Self::Fp8Experts => "FP8 experts",
            Self::Lbf16 => "LBF16",
            Self::LowBit => "Low-bit file",
        }
    }

    /// What of the model the format covers.
    pub fn covers(self, shape: &Shape) -> &'static str {
        let native = shape.family == ModelFamily::Inkling2;
        match self {
            Self::Bf16 if native => "every matrix but the experts, which keep the low-bit format of the file",
            Self::Bf16 => "every matrix in BF16",
            Self::Fp8 if shape.experts => "the matrices of the layers and the experts in FP8; embedding, output layer and norms stay BF16",
            Self::Fp8 => "the matrices of the layers in FP8; embedding, output layer and norms stay BF16",
            Self::Fp8Experts => "only the experts in FP8, everything else in BF16: the usual FP8 of this model",
            Self::Lbf16 => "BF16 packed without loss, about a quarter smaller",
            Self::LowBit => "2 to 8 bits, as a GGUF or AutoRound file has them",
        }
    }
}

/// The formats of the cache: of its keys, and of its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cache {
    Bf16,
    Bf16Fp8,
    Fp8,
    Fp8Int4,
}

impl Cache {
    pub const ALL: [Self; 4] = [Self::Bf16, Self::Bf16Fp8, Self::Fp8, Self::Fp8Int4];

    pub fn of(dtype: KvDtype, fp8_values: bool) -> Self {
        match dtype {
            KvDtype::KvBf16 if fp8_values => Self::Bf16Fp8,
            KvDtype::KvBf16 => Self::Bf16,
            KvDtype::KvFp8 => Self::Fp8,
            KvDtype::KvK8v4 => Self::Fp8Int4,
        }
    }

    /// The `--kv-cache` that asks for it.
    pub fn word(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf16Fp8 => "bf16-fp8",
            Self::Fp8 => "fp8",
            Self::Fp8Int4 => "k8v4",
        }
    }

    pub fn keys(self) -> &'static str {
        match self {
            Self::Bf16 | Self::Bf16Fp8 => "bf16",
            Self::Fp8 | Self::Fp8Int4 => "fp8",
        }
    }

    pub fn values(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Bf16Fp8 | Self::Fp8 => "fp8",
            Self::Fp8Int4 => "int4",
        }
    }
}

/// The kinds of drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    DFlash2,
    DSpine,
    /// A drafter of single tokens: the model's own MTP head, or the checkpoint made for its size.
    Mtp,
}

impl Kind {
    pub const ALL: [Self; 3] = [Self::DFlash2, Self::DSpine, Self::Mtp];

    /// The kind of `method`; `None`: no choice of the model screen (a DFusion draft has a place of its own there).
    pub fn of(method: &SpecMethod) -> Option<Self> {
        match method {
            SpecMethod::DFlash2 { .. } => Some(Self::DFlash2),
            SpecMethod::DSpine { .. } => Some(Self::DSpine),
            SpecMethod::Mtp { .. } | SpecMethod::Assistant { .. } => Some(Self::Mtp),
            SpecMethod::DFusion | SpecMethod::Oracle { .. } | SpecMethod::OracleTree { .. } | SpecMethod::LayerSkip { .. } => None,
        }
    }

    /// The name the server gives it.
    pub fn word(self) -> &'static str {
        match self {
            Self::DFlash2 => "dflash2",
            Self::DSpine => "dspine",
            Self::Mtp => "mtp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DFlash2 => "DFlash2",
            Self::DSpine => "DSpine",
            Self::Mtp => "MTP",
        }
    }
}

// TODO(rusty-bends-overhaul): `Built` exactly where the family's admission takes the format.
pub fn weights(shape: &Shape, format: Weights) -> Support {
    use ModelFamily::*;
    match (format, shape.family) {
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
        (Weights::LowBit, Inkling2) => Never("This model's file is read as it is: its experts are low-bit already."),
        (Weights::LowBit, _) => NotYet(0, "Files in 2 to 8 bits (GGUF, AutoRound) run on the old engine only."),
        (Weights::Bf16 | Weights::Fp8, Qwen35Moe) if shape.lanes > ROUTED_LANES => NotYet(ALL_FORMATS, "This model runs on 1 to 8 slots only so far."),
        (Weights::Bf16, _) => Built,
        (Weights::Fp8, Inkling2) => NotYet(INKLING, "Only the experts can be FP8 so far, not the other matrices."),
        (Weights::Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe | MuseGlimmer | Gemma4) => Built,
        (Weights::Fp8Experts, _) if !shape.experts => Never("This model has no experts."),
        (Weights::Fp8Experts, Qwen4Moe | Inkling2) => Built,
        (Weights::Fp8Experts, _) => NotYet(ALL_FORMATS, "Here the experts are FP8 only together with the other matrices."),
        (Weights::Lbf16, MuseGlimmer) if shape.lanes <= 1 => Built,
        (Weights::Lbf16, MuseGlimmer) => NotYet(ALL_FORMATS, "Lossless packed weights run on one slot only so far."),
        (Weights::Lbf16, _) => NotYet(ALL_FORMATS, "Lossless packed weights run on Muse Glimmer only so far."),
    }
}

/// `weights`: those of the same load.
// TODO(rusty-bends-overhaul): as above.
pub fn cache(shape: &Shape, format: Cache, weights: Weights) -> Support {
    use ModelFamily::*;
    match (format, shape.family) {
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
        (Cache::Bf16, _) | (Cache::Bf16Fp8, Qwen4Moe) => Built,
        (Cache::Fp8Int4, _) => NotYet(ALL_FORMATS, "INT4 values beside FP8 keys run on the old engine only."),
        (Cache::Bf16Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | MuseGlimmer) if weights == Weights::Fp8 => Built,
        (Cache::Bf16Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | MuseGlimmer) => NotYet(ALL_FORMATS, "FP8 values beside BF16 keys need FP8 weights so far."),
        (Cache::Bf16Fp8, Gemma4) => NotYet(GEMMA, "Here the values are FP8 only together with the keys."),
        (Cache::Bf16Fp8, Inkling2) => NotYet(INKLING, "This model keeps its values in BF16 so far."),
        (Cache::Fp8, Qwen3 | Qwen35Dense) if shape.embeds => NotYet(ALL_FORMATS, "Embeddings keep BF16 keys so far."),
        (Cache::Fp8, Qwen3 | Qwen35Dense | Gemma4) => Built,
        (Cache::Fp8, Inkling2) => NotYet(INKLING, "This model keeps its keys in BF16 so far."),
        (Cache::Fp8, Qwen35Moe | Qwen4Moe | MuseGlimmer) => NotYet(ALL_FORMATS, "This model keeps its keys in BF16 so far."),
    }
}

/// The output layer in FP8 (`--lm-head fp8`).
// TODO(rusty-bends-overhaul): as above.
pub fn fp8_head(_: &Shape) -> Support {
    NotYet(ALL_FORMATS, "The output layer runs in FP8 on the old engine only.")
}

/// Whether the family drafts with a `kind` of drafter. `own`: the checkpoint has an MTP head.
// TODO(rusty-bends-overhaul): as above.
pub fn drafter(shape: &Shape, kind: Kind, own: bool) -> Support {
    use ModelFamily::*;
    if shape.embeds {
        return Never("An embedding model writes no text, so there is nothing to draft.");
    }
    match (kind, shape.family) {
        (Kind::DFlash2, Qwen35Moe) if shape.lanes > ROUTED_LANES => NotYet(ALL_FORMATS, "This model drafts on 1 to 8 slots only so far."),
        (Kind::DFlash2, Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe | MuseGlimmer) => Built,
        (Kind::DFlash2, Gemma4) if shape.lanes <= 1 => Built,
        (Kind::DFlash2, Gemma4) => NotYet(GEMMA, "On several slots Gemma 4 drafts with the drafter made for its size only so far."),
        (Kind::DSpine, Qwen3 | Qwen35Dense) => Built,
        (Kind::Mtp, Gemma4 | Inkling2) => Built,
        (Kind::Mtp, Qwen35Dense | Qwen35Moe | Qwen4Moe) if own => NotYet(ALL_FORMATS, "The file has an MTP head; it runs on the old engine only."),
        (Kind::Mtp, _) => Never("This model's file has no MTP head."),
        (Kind::DFlash2, Inkling2) => NotYet(INKLING, "This model drafts with its own MTP head only so far."),
        (Kind::DSpine, Qwen35Moe | Qwen4Moe | MuseGlimmer | Gemma4 | Inkling2) => NotYet(ALL_FORMATS, "DSpine drafters run with Qwen3 and Qwen3.8 only so far."),
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
    }
}

/// Whether the drafter's weights can be asked for in FP8 (`fp8`) or BF16. `None`: the engine settles the
/// format from the model's and the drafter's files, and [`Loaded::draft_fp8`] says to which.
// TODO(rusty-bends-overhaul): as above.
pub fn draft_format(shape: &Shape, kind: Kind, fp8: bool) -> Option<Support> {
    use ModelFamily::*;
    match (kind, shape.family) {
        (Kind::DSpine, Qwen3 | Qwen35Dense) => None,
        (_, MuseGlimmer) | (Kind::DFlash2, Qwen3 | Qwen35Dense | Qwen35Moe) | (Kind::Mtp, Gemma4) => Some(Built),
        _ if !fp8 => Some(Built),
        (_, Inkling2) => Some(NotYet(INKLING, "This model's drafter runs in BF16 so far.")),
        _ => Some(NotYet(ALL_FORMATS, "This model's drafter runs in BF16 so far.")),
    }
}

/// A family without a Direct engine.
const fn no_direct() -> Support {
    NotYet(568, "This model runs on the old engine only.")
}

/// The formats a Direct load of one configuration runs, read from the description its own admission makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loaded {
    pub weights: Weights,
    pub cache: Cache,
    pub drafter: Option<Kind>,
    /// The drafter's weights are FP8 (`None`: no drafter).
    pub draft_fp8: Option<bool>,
}

/// [`Loaded`] of a load of `cfg`, whose settings are those its owner gets; an error is the refusal of that
/// owner. Reads the checkpoint's description and the tables of scales, never a weight, and needs no card.
// TODO(rusty-bends-overhaul): the formats named here are those the worker of the load is told.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn loaded(cfg: &EngineConfig) -> Result<Loaded, String> {
    use crate::engine::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    let drafter = cfg.spec.as_ref().and_then(|s| Kind::of(&s.method));
    let mut draft_fp8 = drafter.map(|_| false);
    match spec.family {
        ModelFamily::Qwen4Moe => {
            spec.moe_routed = true;
            qwen4::direct::resolve_formats(cfg, &mut spec)?;
        }
        ModelFamily::MuseGlimmer => {
            spec = muse_glimmer::direct::descriptor(cfg)?;
            draft_fp8 = drafter.map(|_| muse_glimmer::direct::drafter_fp8(cfg, spec.fp8_weights));
        }
        ModelFamily::Gemma4 => {
            spec = gemma4::direct::admitted_spec(cfg)?;
            draft_fp8 = drafter.map(|_| cfg.step.draft_fp8 == Some(true));
        }
        ModelFamily::Inkling2 => spec.fp8_moe_experts = inkling2::direct::worker::admitted_fp8_experts(cfg)?,
        _ => {
            let own;
            (spec, own) = qwen3::direct::admitted_formats(cfg)?;
            draft_fp8 = drafter.map(|_| own);
        }
    }
    let weights = Weights::of(WeightPrecision::resolved(&spec)).unwrap_or(Weights::Bf16);
    Ok(Loaded { weights, cache: Cache::of(spec.kv_dtype, crate::engine::fp8_values(&spec)), drafter, draft_fp8 })
}

/// The combinations a card run is recorded for: the family, whether it routes experts, the formats, and
/// whether the run had one slot (1), several (2) or there are runs of both (3). Built says that the code is
/// there; this says that somebody saw it answer on a card. The page notes the difference and greys nothing
/// out for it. A line is added with the run that proves it.
#[rustfmt::skip]
const RECORDED: [(ModelFamily, bool, Weights, Cache, Option<Kind>, Option<bool>, u8); 30] = {
    use {Cache as C, Kind::*, ModelFamily::*, Weights as W};
    const FP8: Option<bool> = Some(true);
    const BF16: Option<bool> = Some(false);
    [
        // every request feature over HTTP, version 12
        (MuseGlimmer, false, W::Fp8, C::Bf16Fp8, Some(DFlash2), FP8, 3),
        (MuseGlimmer, false, W::Lbf16, C::Bf16, Some(DFlash2), BF16, 1),
        (Qwen4Moe, true, W::Fp8Experts, C::Bf16, Some(DFlash2), BF16, 3),
        (Qwen35Dense, false, W::Fp8, C::Bf16Fp8, Some(DSpine), FP8, 3),
        // (its drafter has no table of FP8 scales, so it ran in BF16)
        (Qwen3, false, W::Fp8, C::Bf16Fp8, Some(DSpine), BF16, 3),
        (Qwen35Moe, true, W::Fp8, C::Bf16, Some(DFlash2), BF16, 1),
        (Qwen35Moe, true, W::Fp8, C::Bf16, None, None, 2),
        (Gemma4, false, W::Fp8, C::Bf16, Some(Mtp), BF16, 3),
        (Inkling2, true, W::Fp8Experts, C::Bf16, Some(Mtp), BF16, 3),
        // docs/measurements, #495 and the notes of version 13
        (MuseGlimmer, false, W::Fp8, C::Bf16, Some(DFlash2), FP8, 1),
        (MuseGlimmer, false, W::Bf16, C::Bf16, Some(DFlash2), BF16, 1),
        (Qwen35Dense, false, W::Fp8, C::Fp8, Some(DSpine), FP8, 1),
        (Qwen35Dense, false, W::Fp8, C::Bf16, Some(DSpine), FP8, 1),
        (Qwen35Dense, false, W::Bf16, C::Bf16, Some(DSpine), BF16, 1),
        (Qwen3, false, W::Bf16, C::Bf16, Some(DSpine), BF16, 1),
        (Qwen35Moe, true, W::Fp8, C::Bf16Fp8, Some(DFlash2), BF16, 3),
        (Qwen4Moe, true, W::Bf16, C::Bf16, Some(DFlash2), BF16, 3),
        (Qwen4Moe, true, W::Bf16, C::Bf16, None, None, 3),
        (Gemma4, false, W::Bf16, C::Bf16, Some(Mtp), BF16, 1),
        (Gemma4, false, W::Bf16, C::Bf16, None, None, 3),
        (Gemma4, false, W::Fp8, C::Bf16, None, None, 3),
        (Inkling2, true, W::Bf16, C::Bf16, Some(Mtp), BF16, 1),
        // the task bar of Qwen4 and the FP8 drafters, #447 and #561
        (Qwen4Moe, true, W::Fp8Experts, C::Bf16, None, None, 2),
        (Qwen4Moe, true, W::Fp8, C::Bf16, None, None, 2),
        (Qwen4Moe, true, W::Fp8, C::Bf16, Some(DFlash2), BF16, 1),
        (Qwen35Dense, false, W::Bf16, C::Bf16, Some(DFlash2), BF16, 1),
        (Qwen35Dense, false, W::Bf16, C::Bf16, Some(DFlash2), FP8, 1),
        (Gemma4, false, W::Bf16, C::Bf16, Some(Mtp), FP8, 1),
        (MuseGlimmer, false, W::Fp8, C::Bf16Fp8, None, None, 2),
        (Qwen35Dense, false, W::Fp8, C::Bf16, None, None, 1),
    ]
};

/// Whether a card run of this combination is recorded ([`RECORDED`]).
pub fn ran_on_card(shape: &Shape, l: &Loaded) -> bool {
    let slots = if shape.lanes > 1 { 2 } else { 1 };
    RECORDED.iter().any(|(family, experts, weights, cache, kind, fp8, seen)| {
        (*family, *experts, *weights, *cache, *kind, *fp8) == (shape.family, shape.experts, l.weights, l.cache, l.drafter, l.draft_fp8) && seen & slots != 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recorded_run_is_of_formats_the_table_has() {
        for (i, (family, experts, w, c, kind, fp8, seen)) in RECORDED.into_iter().enumerate() {
            for lanes in [1, 4].into_iter().filter(|n| seen & if *n > 1 { 2 } else { 1 } != 0) {
                let shape = Shape { family, experts, lanes, embeds: false };
                let mut all = vec![weights(&shape, w), cache(&shape, c, w)];
                all.extend(kind.map(|k| drafter(&shape, k, true)));
                all.extend(kind.zip(fp8).and_then(|(k, fp8)| draft_format(&shape, k, fp8)));
                assert!(all.iter().all(|s| *s == Built), "line {i}: {all:?}");
                assert!(ran_on_card(&shape, &Loaded { weights: w, cache: c, drafter: kind, draft_fp8: fp8 }));
            }
        }
    }

    #[test]
    fn every_setting_of_the_engines_has_a_place_in_the_table() {
        use crate::core::kv_cache::parse_kv_cache;
        for w in Weights::ALL {
            assert_eq!(w.precision().and_then(Weights::of).unwrap_or(Weights::LowBit), w);
            let same = |p: WeightPrecision| p.form(ModelFamily::MuseGlimmer);
            assert_eq!(w.precision().map(same), WeightPrecision::parse(w.word()).map(same));
        }
        assert_eq!(Weights::of(WeightPrecision::Auto), None);
        for c in Cache::ALL {
            let (dtype, values) = parse_kv_cache(c.word()).unwrap();
            assert_eq!(Cache::of(dtype, values == Some(true)), c);
        }
        let pairs: std::collections::BTreeSet<_> = Cache::ALL.iter().map(|c| (c.keys(), c.values())).collect();
        assert_eq!(pairs.len(), Cache::ALL.len(), "keys and values name the cache");
    }

    /// A reason is a sentence of its own for the owner: short, and without a flag or a word of the code.
    #[test]
    fn every_refusal_says_why_in_plain_words() {
        let of = |f: ModelFamily, experts, lanes, embeds| Shape { family: f, experts, lanes, embeds };
        for family in crate::engine::option_support::FAMILIES {
            for shape in [of(family, false, 1, false), of(family, true, 1, false), of(family, false, 4, false), of(family, false, 1, true)] {
                let mut all: Vec<Support> = Weights::ALL.iter().map(|&w| weights(&shape, w)).collect();
                all.extend(Cache::ALL.iter().flat_map(|&c| Weights::ALL.map(|w| cache(&shape, c, w))));
                all.extend(Kind::ALL.iter().flat_map(|&k| [drafter(&shape, k, false), drafter(&shape, k, true)]));
                all.extend(Kind::ALL.iter().flat_map(|&k| [false, true].map(|fp8| draft_format(&shape, k, fp8))).flatten());
                all.push(fp8_head(&shape));
                for answer in all {
                    if let NotYet(_, why) | Never(why) = answer {
                        assert!(why.ends_with('.') && why.len() < 90 && !why.contains("--"), "{why}");
                    }
                }
            }
        }
    }
}

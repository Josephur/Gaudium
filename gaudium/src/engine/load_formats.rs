//! Which formats each model family loads on the Direct engine, in one place: what the model screen
//! offers, and what it greys out with a reason.
//!
//! Every format some engine of this program runs is named here for every family, by exhaustive matches: a
//! new format or a new family does not compile without an answer. An answer is about the family's code
//! alone. Whether one load of it is possible (its files are there, it fits the card) is decided by the
//! checks a server start runs, and those have the last word: `server::formats` asks them for every choice
//! it offers, and its test holds this table to them, both ways.
use crate::core::kv_cache::KvDtype;
use crate::engine::part_formats::LoadedParts;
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
// TODO(proof #1217): the limit of its engine's admission.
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
        let native = matches!(shape.family, ModelFamily::Inkling2 | ModelFamily::NemoChonk);
        let nemochonk = shape.family == ModelFamily::NemoChonk;
        match self {
            Self::Bf16 if native => "every matrix but the experts, which keep the low-bit format of the file",
            Self::Bf16 => "every matrix in BF16",
            Self::Fp8 if nemochonk => "the experts, the dense blocks, the shared experts and the two wide products of each recurrent mixer in FP8; attention, the other projections, embedding, output layer and norms stay BF16",
            Self::Fp8Experts if nemochonk => "the experts in FP8, everything else in BF16",
            Self::Fp8 if shape.experts => "the matrices of the layers and the experts in FP8; embedding and norms stay BF16, the output layer has a format of its own",
            Self::Fp8 => "the matrices of the layers in FP8; embedding and norms stay BF16, the output layer has a format of its own",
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

// TODO(proof #1217): `Built` exactly where the family's admission takes the format.
pub fn weights(shape: &Shape, format: Weights) -> Support {
    use ModelFamily::*;
    match (format, shape.family) {
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
        (Weights::LowBit, Inkling2 | NemoChonk) => Never("This model's file is read as it is: its experts are low-bit already."),
        (Weights::LowBit, _) => NotYet(0, "Files in 2 to 8 bits (GGUF, AutoRound) are not supported yet."),
        (Weights::Bf16 | Weights::Fp8, Qwen35Moe) if shape.lanes > ROUTED_LANES => NotYet(ALL_FORMATS, "This model runs on 1 to 8 slots only so far."),
        (Weights::Bf16, _) => Built,
        (Weights::Fp8, Inkling2) => NotYet(INKLING, "Only the experts can be FP8 so far, not the other matrices."),
        (Weights::Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe | MuseGlimmer | Gemma4 | NemoChonk) => Built,
        (Weights::Fp8Experts, _) if !shape.experts => Never("This model has no experts."),
        (Weights::Fp8Experts, Qwen4Moe | Inkling2 | NemoChonk) => Built,
        (Weights::Fp8Experts, _) => NotYet(ALL_FORMATS, "Here the experts are FP8 only together with the other matrices."),
        (Weights::Lbf16, MuseGlimmer) if shape.lanes <= 1 => Built,
        (Weights::Lbf16, MuseGlimmer) => NotYet(ALL_FORMATS, "Lossless packed weights run on one slot only so far."),
        (Weights::Lbf16, _) => NotYet(ALL_FORMATS, "Lossless packed weights run on Muse Glimmer only so far."),
    }
}

/// `weights`: those of the same load.
// TODO(proof #1217): as above.
pub fn cache(shape: &Shape, format: Cache, weights: Weights) -> Support {
    use ModelFamily::*;
    match (format, shape.family) {
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
        (Cache::Bf16, _) | (Cache::Bf16Fp8, Qwen4Moe) => Built,
        (Cache::Fp8Int4, _) => NotYet(ALL_FORMATS, "INT4 values beside FP8 keys are not supported yet."),
        (Cache::Bf16Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | MuseGlimmer) if weights == Weights::Fp8 => Built,
        (Cache::Bf16Fp8, Qwen3 | Qwen35Dense | Qwen35Moe | MuseGlimmer) => NotYet(ALL_FORMATS, "FP8 values beside BF16 keys need FP8 weights so far."),
        (Cache::Bf16Fp8, Gemma4) => NotYet(GEMMA, "Here the values are FP8 only together with the keys."),
        (Cache::Bf16Fp8, NemoChonk) => NotYet(ALL_FORMATS, "Here the values are FP8 only together with the keys."),
        (Cache::Bf16Fp8, Inkling2) => NotYet(INKLING, "This model keeps its values in BF16 so far."),
        (Cache::Fp8, Qwen3 | Qwen35Dense) if shape.embeds => NotYet(ALL_FORMATS, "Embeddings keep BF16 keys so far."),
        (Cache::Fp8, Qwen3 | Qwen35Dense | Gemma4 | NemoChonk) => Built,
        (Cache::Fp8, Inkling2) => NotYet(INKLING, "This model keeps its keys in BF16 so far."),
        (Cache::Fp8, Qwen35Moe | Qwen4Moe | MuseGlimmer) => NotYet(ALL_FORMATS, "This model keeps its keys in BF16 so far."),
    }
}

/// The output layer in FP8 (`--lm-head fp8`).
// TODO(proof #1217): as above.
pub fn fp8_head(shape: &Shape) -> Support {
    use ModelFamily::*;
    match shape.family {
        _ if shape.embeds => Never("An embedding model has no output layer for predicting tokens."),
        Qwen3 | Qwen35Dense | Qwen35Moe | NemoChonk => Built,
        _ => NotYet(ALL_FORMATS, "The output layer of this model does not run in FP8 yet."),
    }
}

/// Whether the family drafts with a `kind` of drafter. `own`: the checkpoint has an MTP head.
// TODO(proof #1217): as above.
pub fn drafter(shape: &Shape, kind: Kind, own: bool) -> Support {
    use ModelFamily::*;
    if shape.embeds {
        return Never("An embedding model writes no text, so there is nothing to draft.");
    }
    match (kind, shape.family) {
        (Kind::DFlash2, Qwen35Moe) if shape.lanes > ROUTED_LANES => NotYet(ALL_FORMATS, "This model drafts on 1 to 8 slots only so far."),
        (Kind::DFlash2 | Kind::DSpine, NemoChonk) => NotYet(ALL_FORMATS, "Direct NemoChonk drafts with its own MTP head only."),
        (Kind::DFlash2, Qwen3 | Qwen35Dense | Qwen35Moe | Qwen4Moe | MuseGlimmer) => Built,
        (Kind::DFlash2, Gemma4) if shape.lanes <= 1 => Built,
        (Kind::DFlash2, Gemma4) => NotYet(GEMMA, "On several slots Gemma 4 drafts with the drafter made for its size only so far."),
        (Kind::DSpine, Qwen3 | Qwen35Dense) => Built,
        (Kind::Mtp, NemoChonk) if !own => Never("This checkpoint has no MTP head."),
        (Kind::Mtp, Gemma4 | Inkling2 | NemoChonk) => Built,
        (Kind::Mtp, Qwen35Dense | Qwen35Moe | Qwen4Moe) if own => NotYet(ALL_FORMATS, "The file has an MTP head; drafting with it is not supported yet."),
        (Kind::Mtp, _) => Never("This model's file has no MTP head."),
        (Kind::DFlash2, Inkling2) => NotYet(INKLING, "This model drafts with its own MTP head only so far."),
        (Kind::DSpine, Qwen35Moe | Qwen4Moe | MuseGlimmer | Gemma4 | Inkling2) => NotYet(ALL_FORMATS, "DSpine drafters run with Qwen3 and Qwen3.8 only so far."),
        (_, Qwen3Moe | Gemma4Assistant) => no_direct(),
    }
}

/// Whether the drafter's weights run in FP8 (`fp8`) or BF16 beside `weights`. `None`: the engine settles the
/// format with the experts', and [`Loaded::draft_fp8`] says to which.
// TODO(proof #1217): as above.
pub fn draft_format(shape: &Shape, kind: Kind, fp8: bool, weights: Weights) -> Option<Support> {
    use ModelFamily::*;
    match (kind, shape.family) {
        // (the head it scores with: its layers have settings of their own)
        (Kind::Mtp, NemoChonk) => Some(Built),
        (Kind::DSpine, Qwen3 | Qwen35Dense) if fp8 && weights != Weights::Fp8 => Some(NotYet(ALL_FORMATS, "This drafter runs in FP8 only beside FP8 weights so far.")),
        (Kind::DSpine, Qwen35Dense) if !fp8 && weights == Weights::Fp8 => Some(NotYet(ALL_FORMATS, "Beside FP8 weights this drafter runs in FP8 only so far.")),
        (Kind::DSpine, Qwen3 | Qwen35Dense) => Some(Built),
        (_, MuseGlimmer) | (Kind::DFlash2, Qwen3 | Qwen35Dense | Qwen35Moe) | (Kind::Mtp, Gemma4) => Some(Built),
        _ if !fp8 => Some(Built),
        (_, Inkling2) => Some(NotYet(INKLING, "This model's drafter runs in BF16 so far.")),
        _ => Some(NotYet(ALL_FORMATS, "This model's drafter runs in BF16 so far.")),
    }
}

/// A family without a Direct engine.
const fn no_direct() -> Support {
    NotYet(568, "This model is not supported yet.")
}

/// The formats a Direct load of one configuration runs, read from the description its own admission makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loaded {
    pub head_fp8: bool,
    pub weights: Weights,
    pub cache: Cache,
    pub drafter: Option<Kind>,
    /// The drafter's weights are FP8 (`None`: no drafter).
    pub draft_fp8: Option<bool>,
    pub parts: LoadedParts,
}

/// [`Loaded`] of a load of `cfg`, whose settings are those its owner gets; an error is the refusal of that
/// owner. Needs no card. Tagged Qwen3 scales also check the checkpoint's shard headers and samples.
// TODO(proof #1217): the formats named here are those the worker of the load is told.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn loaded(cfg: &EngineConfig) -> Result<Loaded, String> {
    use crate::engine::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    let drafter = cfg.spec.as_ref().and_then(|s| Kind::of(&s.method));
    let mut draft_fp8 = drafter.map(|_| false);
    let mut own_weights = None;
    let mut own_head = None;
    let mut parts = LoadedParts::default();
    match spec.family {
        ModelFamily::Qwen4Moe => {
            spec.moe_routed = true;
            qwen4::direct::resolve_formats(cfg, &mut spec)?;
        }
        ModelFamily::MuseGlimmer => {
            spec = muse_glimmer::direct::descriptor(cfg)?;
            draft_fp8 = drafter.map(|_| muse_glimmer::direct::drafter_fp8(cfg));
        }
        ModelFamily::Gemma4 => {
            spec = gemma4::direct::admitted_spec(cfg)?;
            draft_fp8 = drafter.map(|_| cfg.step.draft_fp8 == Some(true));
        }
        ModelFamily::Inkling2 => spec.fp8_moe_experts = inkling2::direct::worker::admitted_fp8_experts(cfg)?,
        ModelFamily::NemoChonk => {
            // Native MXFP4 routed experts + BF16 dense/attention/GDP projections, unless the load
            // asks for FP8: the engine's own admission says what it runs, or refuses.
            use crate::engine::nemochonk::{runtime::engine::admitted_formats, spec::NemoChonkSpec};
            spec.moe_routed = true;
            let nc = NemoChonkSpec::from_dir(&cfg.model_dir).map_err(|e| e.to_string())?;
            if cfg.spec.as_ref().is_some_and(|s| !matches!(s.method, SpecMethod::Mtp { .. }) || nc.mtp.is_none()) {
                return Err("NemoChonk Direct requires the checkpoint's own MTP head to draft".into());
            }
            let (formats, _) = admitted_formats(cfg, &nc)?;
            (spec.fp8_weights, spec.fp8_moe_experts) = formats.spec_flags();
            own_weights = Some(nemochonk_weights(&formats));
            parts = formats.single_parts(drafter.is_some());
            own_head = Some(formats.target_head == crate::engine::nemochonk::experts::weights::DensePrecision::Fp8);
            draft_fp8 = drafter.map(|_| formats.draft_head.has_fp8_head() || formats.draft_head.groups.is_some());
            // Attention K/V is BF16 (default) or opt-in FP8, the indexer's keys FP8 (default) or BF16.
            let kv_fmt = crate::engine::nemochonk::runtime::engine::resolve_kv_format(
                cfg.kv_dtype,
                cfg.kv_fp8_values == Some(true),
            )?;
            let idx_fmt = crate::engine::nemochonk::runtime::engine::resolve_indexer_format(
                cfg.indexer_kv_dtype,
            )?;
            spec.kv_dtype = match kv_fmt {
                crate::engine::nemochonk::spec::KvCacheFormat::Bf16 => KvDtype::KvBf16,
                crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
                | crate::engine::nemochonk::spec::KvCacheFormat::Fp8Group128Ue8m0 => KvDtype::KvFp8,
            };
            if let Some(idx) = idx_fmt {
                spec.indexer_kv_dtype = Some(match idx {
                    crate::engine::nemochonk::spec::IndexerCacheFormat::Bf16 => KvDtype::KvBf16,
                    crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128 => KvDtype::KvFp8,
                });
            }
        }
        _ => {
            let own;
            (spec, own) = qwen3::direct::admitted_formats(cfg)?;
            draft_fp8 = drafter.map(|_| own);
        }
    }
    let weights = own_weights.unwrap_or_else(|| Weights::of(WeightPrecision::resolved(&spec)).unwrap_or(Weights::Bf16));
    Ok(Loaded { parts, head_fp8: own_head.unwrap_or(spec.lm_head.is_fp8()), weights, cache: Cache::of(spec.kv_dtype, crate::engine::fp8_values(&spec)), drafter, draft_fp8 })
}

/// What the table calls a Direct NemoChonk load of `formats`: its word of `--precision`, and a mix
/// of parts that no word names by the experts' word.
// TODO(proof #1217): the word names no part in FP8 that the load runs in BF16.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn nemochonk_weights(formats: &crate::engine::nemochonk::cards::stage_loader::StageFormats) -> Weights {
    match formats.precision() {
        Some(word) => Weights::of(word).unwrap_or(Weights::Bf16),
        None if formats.v2_experts => Weights::Fp8Experts,
        None => Weights::Bf16,
    }
}

/// The parts that the word `w` of `--precision` speaks for, beside the drafter's parts of `now`; `now` itself for a
/// family without parts of their own.
// TODO(proof #1217): the word of these parts is `w` ([`word_of`]).
pub(crate) fn parts_of(w: Weights, now: LoadedParts) -> LoadedParts {
    use crate::engine::part_formats::PartFormat::{Bf16, File, Fp8};
    if now.formats.experts.is_none() {
        return now;
    }
    let [.., draft_experts, draft_layers] = now.all();
    let (experts, rest) = match w {
        Weights::Fp8 => (Fp8, Fp8),
        Weights::Fp8Experts => (Fp8, Bf16),
        _ => (File, Bf16),
    };
    LoadedParts::of([Some(experts), Some(rest), Some(rest), Some(Bf16), Some(Bf16), draft_experts, draft_layers])
}

/// What the table calls a load with these parts: [`nemochonk_weights`] of it. `None`: a family without parts of their own.
pub(crate) fn word_of(parts: &LoadedParts) -> Option<Weights> {
    let fp8 = |i: usize| parts.all()[i] == Some(crate::engine::part_formats::PartFormat::Fp8);
    parts.formats.experts?;
    Some(match (fp8(0), fp8(1) && fp8(2)) {
        (true, true) => Weights::Fp8,
        (true, false) => Weights::Fp8Experts,
        _ => Weights::Bf16,
    })
}

/// A family, whether it routes experts, formats, a drafter with its format, and the slots.
type Record = (ModelFamily, bool, Weights, Cache, Option<Kind>, Option<bool>, u8);

/// The combinations a card run is recorded for: the family, whether it routes experts, the formats, and
/// whether the run had one slot (1), several (2) or there are runs of both (3). Built says that the code is
/// there; this says that somebody saw it answer on a card. The page notes the difference and greys nothing
/// out for it. A line is added with the run that proves it.
#[rustfmt::skip]
const RECORDED: [Record; 42] = {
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
        // the task bars of the dense models, the scales measured at the first start, #447
        (MuseGlimmer, false, W::Bf16, C::Bf16, None, None, 2),
        (Qwen35Dense, false, W::Bf16, C::Bf16, None, None, 2),
        (Qwen35Dense, false, W::Fp8, C::Bf16Fp8, None, None, 3),
        (Qwen3, false, W::Fp8, C::Bf16Fp8, None, None, 3),
        (Qwen4Moe, true, W::Fp8Experts, C::Bf16Fp8, None, None, 2),
        (Qwen35Moe, true, W::Fp8, C::Bf16, Some(DFlash2), FP8, 1),
        // docs/measurements/qwen3-head-max
        (Qwen3, false, W::Fp8, C::Bf16Fp8, Some(DSpine), FP8, 1),
        // docs/measurements/fp8-tasks
        (Qwen3, false, W::Bf16, C::Bf16, None, None, 2),
        (Qwen35Moe, true, W::Bf16, C::Bf16, None, None, 2),
        (Qwen35Moe, true, W::Bf16, C::Bf16, Some(DFlash2), BF16, 1),
        (Inkling2, true, W::Bf16, C::Bf16, None, None, 3),
        (Inkling2, true, W::Fp8Experts, C::Bf16, None, None, 3),
    ]
};

/// The same with the output layer in FP8 (`--lm-head fp8`), #721.
#[rustfmt::skip]
const RECORDED_FP8_HEAD: [Record; 5] = {
    use {Cache as C, Kind::*, ModelFamily::*, Weights as W};
    [
        (Qwen35Dense, false, W::Fp8, C::Bf16Fp8, Some(DSpine), Some(true), 1),
        (Qwen35Dense, false, W::Fp8, C::Bf16Fp8, Some(DFlash2), Some(false), 3),
        (Qwen3, false, W::Fp8, C::Bf16Fp8, Some(DSpine), Some(false), 3),
        // docs/measurements/qwen3-head-max
        (Qwen3, false, W::Fp8, C::Bf16Fp8, Some(DSpine), Some(true), 1),
        (Qwen35Moe, true, W::Fp8, C::Bf16, Some(DFlash2), Some(false), 3),
    ]
};

/// The load that the worker of `cfg` reads from the words its parent sends it at a start.
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn told(cfg: &EngineConfig) -> Result<EngineConfig, String> {
    use crate::engine::{direct_worker, gemma4, muse_glimmer, qwen3};
    match crate::engine::model_spec(&cfg.model_dir)?.family {
        ModelFamily::MuseGlimmer => muse_glimmer::direct::worker::told(cfg),
        ModelFamily::Gemma4 => gemma4::direct::worker::told(cfg),
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe if cfg.lanes > 1 => qwen3::direct::batch_worker::told(cfg),
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => direct_worker::told(cfg),
        other => Err(format!("no test of the worker of {other:?}")),
    }
}

/// Whether a card run of this combination is recorded ([`RECORDED`], [`RECORDED_FP8_HEAD`]).
pub fn ran_on_card(shape: &Shape, l: &Loaded) -> bool {
    let slots = if shape.lanes > 1 { 2 } else { 1 };
    let recorded: &[Record] = if l.head_fp8 { &RECORDED_FP8_HEAD } else { &RECORDED };
    recorded.iter().any(|(family, experts, weights, cache, kind, fp8, seen)| {
        (*family, *experts, *weights, *cache, *kind, *fp8) == (shape.family, shape.experts, l.weights, l.cache, l.drafter, l.draft_fp8) && seen & slots != 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_card_evidence_depends_on_the_drafter_output_layer_and_slots() {
        let mut shape = Shape { family: ModelFamily::Qwen35Dense, experts: false, lanes: 1, embeds: false };
        let spine = Loaded { parts: LoadedParts::default(), head_fp8: true, weights: Weights::Fp8, cache: Cache::Bf16Fp8, drafter: Some(Kind::DSpine), draft_fp8: Some(true) };
        assert!(ran_on_card(&shape, &spine));
        shape.lanes = 4;
        assert!(!ran_on_card(&shape, &spine));
        assert!(ran_on_card(&shape, &Loaded { head_fp8: false, ..spine }));
        assert!(ran_on_card(&shape, &Loaded { drafter: Some(Kind::DFlash2), draft_fp8: Some(false), ..spine }));
    }

    /// The loads of docs/measurements/qwen3-head-max, one slot each.
    #[test]
    fn the_loads_run_at_the_longest_prompt_are_recorded() {
        for (family, cache, kind, draft) in [
            (ModelFamily::Qwen35Dense, Cache::Bf16Fp8, Kind::DSpine, true),
            (ModelFamily::Qwen35Moe, Cache::Bf16, Kind::DFlash2, false),
            (ModelFamily::Qwen3, Cache::Bf16Fp8, Kind::DSpine, true),
            (ModelFamily::Qwen3, Cache::Bf16Fp8, Kind::DSpine, false),
        ] {
            let shape = Shape { family, experts: family == ModelFamily::Qwen35Moe, lanes: 1, embeds: false };
            for head_fp8 in [false, true] {
                let load = Loaded { parts: LoadedParts::default(), head_fp8, weights: Weights::Fp8, cache, drafter: Some(kind), draft_fp8: Some(draft) };
                assert!(ran_on_card(&shape, &load), "{family:?}, output layer in FP8: {head_fp8}, drafter in FP8: {draft}");
            }
        }
    }

    #[test]
    fn a_recorded_run_is_of_formats_the_table_has() {
        let all = RECORDED.into_iter().map(|r| (false, r)).chain(RECORDED_FP8_HEAD.into_iter().map(|r| (true, r)));
        for (i, (head_fp8, (family, experts, w, c, kind, fp8, seen))) in all.enumerate() {
            for lanes in [1, 4].into_iter().filter(|n| seen & if *n > 1 { 2 } else { 1 } != 0) {
                let shape = Shape { family, experts, lanes, embeds: false };
                let mut all = vec![weights(&shape, w), cache(&shape, c, w)];
                all.extend(kind.map(|k| drafter(&shape, k, true)));
                all.extend(kind.zip(fp8).and_then(|(k, fp8)| draft_format(&shape, k, fp8, w)));
                assert!(all.iter().all(|s| *s == Built), "line {i}: {all:?}");
                assert!(ran_on_card(&shape, &Loaded { parts: LoadedParts::default(), head_fp8, weights: w, cache: c, drafter: kind, draft_fp8: fp8 }));
            }
        }
        // a run with one output layer says nothing of the other
        let shape = Shape { family: ModelFamily::MuseGlimmer, experts: false, lanes: 1, embeds: false };
        let muse = |head_fp8| Loaded { parts: LoadedParts::default(), head_fp8, weights: Weights::Fp8, cache: Cache::Bf16Fp8, drafter: Some(Kind::DFlash2), draft_fp8: Some(true) };
        assert!(ran_on_card(&shape, &muse(false)) && !ran_on_card(&shape, &muse(true)));
    }

    /// A Direct NemoChonk load is called by the word of `--precision` it runs, and its formats are
    /// built in the table: the word never names more parts in FP8 than the load has.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_nemochonk_load_is_called_by_the_word_it_runs() {
        use crate::engine::nemochonk::cards::stage_loader::{FormatSettings, StageFormats};
        use crate::engine::nemochonk::spec::tests::flash_spec_for_tests;
        use WeightPrecision as P;
        let spec = flash_spec_for_tests();
        let shape = Shape { family: ModelFamily::NemoChonk, experts: true, lanes: 1, embeds: false };
        for (word, called) in [(P::Auto, Weights::Bf16), (P::Bf16, Weights::Bf16), (P::HybridMoeFp8, Weights::Fp8Experts), (P::Fp8, Weights::Fp8), (P::Fp8All, Weights::Fp8)] {
            let (formats, _) = StageFormats::of_load(&spec, word, FormatSettings::default()).unwrap();
            assert_eq!(nemochonk_weights(&formats), called, "{word:?}");
            assert_eq!(weights(&shape, called), Built, "{word:?}");
            // no word names the head the model's own drafter scores with: it is BF16 until its option does
            assert!(!formats.draft_head.has_fp8_head());
            assert_eq!([false, true].map(|fp8| draft_format(&shape, Kind::Mtp, fp8, called)), [Some(Built); 2]);
        }
        // every mix of parts has the word the model screen works out from the parts alone
        use crate::engine::nemochonk::experts::weights::DensePrecision as D;
        for bits in 0..128u32 {
            let on = |i: u32| bits >> i & 1 == 1;
            let of = |i| if on(i) { D::Fp8 } else { D::Bf16 };
            let mix = StageFormats {
                v2_experts: on(0), dense: of(1), recurrent_mixers: of(2), attention_mixers: of(3), moe_latent: of(4),
                mtp_v2_experts: on(5), drafter_layers: of(6), ..StageFormats::BF16
            };
            let parts = mix.single_parts(true);
            assert_eq!(word_of(&parts), Some(nemochonk_weights(&mix)), "{mix:?}");
            assert_eq!(parts.all().map(|p| p == Some(crate::engine::part_formats::PartFormat::Fp8)), [0, 1, 2, 3, 4, 5, 6].map(on));
            for w in [Weights::Bf16, Weights::Fp8, Weights::Fp8Experts] {
                assert_eq!(word_of(&parts_of(w, parts)), Some(w));
            }
        }
        assert!(StageFormats::of_load(&spec, P::Lbf16, FormatSettings::default()).is_err());
        assert_ne!(weights(&shape, Weights::Lbf16), Built);
        // A mix that only the parts' settings reach: the dense blocks alone say nothing of the experts,
        // and the experts with the dense blocks are not the whole of `fp8` (the recurrent mixers are BF16).
        let mix = |change: fn(&mut FormatSettings)| {
            let mut s = FormatSettings::default();
            change(&mut s);
            StageFormats::of_load(&spec, P::Auto, s).unwrap().0
        };
        assert_eq!(nemochonk_weights(&mix(|s| s.dense = Some("fp8".into()))), Weights::Bf16);
        assert_eq!(
            nemochonk_weights(&mix(|s| {
                s.fp8 = Some("1".into());
                s.dense = Some("fp8".into());
            })),
            Weights::Fp8Experts
        );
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

    /// Every model family.
    const FAMILIES: [ModelFamily; 10] = [
        ModelFamily::Qwen3,
        ModelFamily::Qwen3Moe,
        ModelFamily::Qwen35Dense,
        ModelFamily::Qwen35Moe,
        ModelFamily::Qwen4Moe,
        ModelFamily::Gemma4,
        ModelFamily::Gemma4Assistant,
        ModelFamily::Inkling2,
        ModelFamily::MuseGlimmer,
        ModelFamily::NemoChonk,
    ];

    #[test]
    fn families_are_complete() {
        // an exhaustive match: adding a family fails to compile here until it is listed
        for f in FAMILIES {
            match f {
                ModelFamily::Qwen3
                | ModelFamily::Qwen3Moe
                | ModelFamily::Qwen35Dense
                | ModelFamily::Qwen35Moe
                | ModelFamily::Qwen4Moe
                | ModelFamily::Gemma4
                | ModelFamily::Gemma4Assistant
                | ModelFamily::Inkling2
                | ModelFamily::MuseGlimmer
                | ModelFamily::NemoChonk => {}
            }
        }
        let distinct: std::collections::HashSet<String> = FAMILIES.iter().map(|f| format!("{f:?}")).collect();
        assert_eq!(distinct.len(), FAMILIES.len());
    }

    /// A reason is a sentence of its own for the owner: short, and without a flag or a word of the code.
    #[test]
    fn every_refusal_says_why_in_plain_words() {
        let of = |f: ModelFamily, experts, lanes, embeds| Shape { family: f, experts, lanes, embeds };
        for family in FAMILIES {
            for shape in [of(family, false, 1, false), of(family, true, 1, false), of(family, false, 4, false), of(family, false, 1, true)] {
                let mut all: Vec<Support> = Weights::ALL.iter().map(|&w| weights(&shape, w)).collect();
                all.extend(Cache::ALL.iter().flat_map(|&c| Weights::ALL.map(|w| cache(&shape, c, w))));
                all.extend(Kind::ALL.iter().flat_map(|&k| [drafter(&shape, k, false), drafter(&shape, k, true)]));
                all.extend(Kind::ALL.iter().flat_map(|&k| [false, true].into_iter().flat_map(move |fp8| Weights::ALL.map(|w| draft_format(&shape, k, fp8, w)))).flatten());
                all.push(fp8_head(&shape));
                for answer in all {
                    if let NotYet(_, why) | Never(why) = answer {
                        assert!(why.ends_with('.') && why.len() < 90 && !why.contains("--"), "{why}");
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn nemochonk_cache_formats_support_bf16_and_fp8_and_refuse_mixed_or_int4() {
        let shape = Shape {
            family: ModelFamily::NemoChonk,
            experts: true,
            lanes: 4,
            embeds: false,
        };
        assert_eq!(weights(&shape, Weights::Fp8Experts), Built);
        assert_eq!(drafter(&shape, Kind::Mtp, true), Built);
        assert_ne!(drafter(&shape, Kind::Mtp, false), Built);
        for kind in [Kind::DFlash2, Kind::DSpine] {
            assert_ne!(drafter(&shape, kind, true), Built);
        }
        assert_eq!(cache(&shape, Cache::Bf16, Weights::Bf16), Built);
        assert_eq!(cache(&shape, Cache::Fp8, Weights::Bf16), Built);
        assert!(matches!(cache(&shape, Cache::Bf16Fp8, Weights::Bf16), NotYet(..)));
        assert!(matches!(cache(&shape, Cache::Fp8Int4, Weights::Bf16), NotYet(..)));

        let dir = std::env::temp_dir().join(format!(
            "gaudium-load-formats-nc-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, make_index_json, FLASH_PARAMS};
        let index = make_index_json(&flash_spec_for_tests().all_tensors(), None);
        std::fs::write(dir.join("params.json"), FLASH_PARAMS).unwrap();
        std::fs::write(dir.join("consolidated.safetensors.index.json"), index).unwrap();

        let base = EngineConfig::new(dir.clone(), std::path::PathBuf::from("/tmp"));
        // Default: BF16 attention KV cache.
        let l_def = loaded(&base).unwrap();
        assert_eq!(l_def.weights, Weights::Bf16);
        assert_eq!(l_def.cache, Cache::Bf16);

        // Opt-in FP8 KV + FP8 Indexer resolves cleanly to Cache::Fp8.
        let mut fp8 = base.clone();
        fp8.kv_dtype = KvDtype::KvFp8;
        fp8.indexer_kv_dtype = Some(KvDtype::KvFp8);
        let l_fp8 = loaded(&fp8).unwrap();
        assert_eq!(l_fp8.cache, Cache::Fp8);

        // `--precision` chooses the weights only: the caches stay what they were asked to be.
        for (word, weights) in
            [(WeightPrecision::Fp8, Weights::Fp8), (WeightPrecision::HybridMoeFp8, Weights::Fp8Experts)]
        {
            for (cfg, cache) in [(&base, Cache::Bf16), (&fp8, Cache::Fp8)] {
                let l = loaded(&EngineConfig { precision: word, ..cfg.clone() }).unwrap();
                assert_eq!((l.weights, l.cache), (weights, cache), "{word:?}");
            }
        }

        // Opt-in BF16 Indexer with BF16 KV resolves cleanly to Cache::Bf16.
        let mut idx_bf16 = base.clone();
        idx_bf16.indexer_kv_dtype = Some(KvDtype::KvBf16);
        assert_eq!(loaded(&idx_bf16).unwrap().cache, Cache::Bf16);

        // Mixed BF16 keys + FP8 values, INT4 values, and invalid indexer dtype refuse pre-open.
        let mut mixed = base.clone();
        mixed.kv_fp8_values = Some(true);
        assert!(loaded(&mixed).is_err());

        let mut k8v4 = base.clone();
        k8v4.kv_dtype = KvDtype::KvK8v4;
        assert!(loaded(&k8v4).is_err());

        let mut bad_idx = base;
        bad_idx.indexer_kv_dtype = Some(KvDtype::KvK8v4);
        assert!(loaded(&bad_idx).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}

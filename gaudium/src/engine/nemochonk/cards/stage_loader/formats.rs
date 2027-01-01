//! The formats of one NemoChonk load and the rule its stages are cut by, settled once before a
//! card is opened.
//!
//! The parent's placement, every card worker's arena plan, the upload and the programs of a stage all
//! read the one [`StageFormats`] of the load. It holds what was named, and the format of the file or BF16 for
//! every part that was not: no count of cards or slots, context, firmware or free memory changes a format.

use crate::engine::draft_shortlist::{
    draft_shortlist_config, named_head, DraftShortlistConfig, DRAFT_SHORTLIST_ENV, DRAFT_SHORTLIST_FULL_FP8_ENV,
};
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::part_formats::{LoadedParts, PartFormat, PartFormats};
use crate::engine::step_opts::DraftHead;
use crate::engine::nemochonk::experts::weights::{
    DenseFfnWeightsPlan, DensePrecision, HeadWeightsPlan, MoeWeightsPlan,
};
use crate::engine::nemochonk::experts::wide::V2WidePlan;
use crate::engine::nemochonk::spec::{FfnSpec, IndexerCacheFormat, KvCacheFormat, MixerSpec, NemoChonkSpec};
use super::compact;
use super::plan::{GdpWeightsPlan, MtpWeightsPlan, SparseMqaWeightsPlan, StageArenaPlan};

/// `1`: the FP8 mode. The routed experts run as V2 FP8-143 rows, unless their own setting says
/// otherwise. The target's head and the drafter's stay BF16.
pub const FP8_MODE_ENV: &str = "GAUDIUM_NEMO_FP8";
/// `1`: every large product of the target's blocks in FP8: what [`FP8_MODE_ENV`] moves, the dense
/// blocks with the shared experts, the recurrent and the attention mixers, and the experts' latent
/// projections, unless the part's own setting says otherwise. The router, the decay, beta and index
/// projections, norms, embeddings, the drafter's layers and both heads stay BF16/FP32.
pub const FULL_FP8_ENV: &str = "GAUDIUM_NEMO_FULL_FP8";
/// `0` or `1`: the routed experts as V2 FP8-143 rows. Without it [`FP8_MODE_ENV`] and
/// [`FULL_FP8_ENV`] decide.
pub const MOE_V2_ENV: &str = "GAUDIUM_NEMO_MOE_V2";
pub(crate) const BF16_JOIN_ENV: &str = "GAUDIUM_NEMO_BF16_JOIN";
/// `bf16` or `fp8`: the dense feed-forward blocks and the shared expert of each expert block.
/// Without it FP8 under [`FULL_FP8_ENV`] and BF16 otherwise, also in the FP8 mode.
pub const DENSE_ENV: &str = "GAUDIUM_NEMO_DENSE";

/// `bf16` or `fp8`: the wide products of each recurrent mixer, `wqkv`, `wo_gate` and `wo`. Without
/// it FP8 under [`FULL_FP8_ENV`] and BF16 otherwise, also in the FP8 mode.
pub const MIXERS_ENV: &str = "GAUDIUM_NEMO_MIXERS";
/// `bf16` or `fp8`: the projections `wq`, `wk`, `wv` and `wo` of each attention mixer. Without it FP8 under
/// [`FULL_FP8_ENV`] and BF16 otherwise.
pub const ATTENTION_ENV: &str = "GAUDIUM_NEMO_ATTENTION";
/// `bf16` or `fp8`: `down_proj` and `up_proj` of each expert block. Without it as [`ATTENTION_ENV`].
pub const LATENT_ENV: &str = "GAUDIUM_NEMO_LATENT";
/// Block numbers, separated by commas, whose mixer stays BF16 in a load that has it in FP8: a
/// recurrent mixer under [`MIXERS_ENV`]`=fp8`, any mixer under [`FULL_FP8_ENV`]`=1`.
pub const MIXERS_BF16_ENV: &str = "GAUDIUM_NEMO_MIXERS_BF16";
/// `bf16` or `fp8`: the built-in MTP drafter's own trunk linear projections (`mtp.linear`,
/// drafter attention `wq`/`wk`/`wv`/`wo`, and drafter MoE `down_proj`/`up_proj`/`shared_w1`/`shared_w2`).
/// Defaults to `bf16` across every preset (including [`FULL_FP8_ENV`]`=1`); opt in explicitly with
/// `GAUDIUM_NEMO_DRAFTER_LAYERS=fp8` (100% K=0 token-exact because the target verifies every draft).
pub const DRAFTER_LAYERS_ENV: &str = "GAUDIUM_NEMO_DRAFTER_LAYERS";
/// `bf16` or `fp8`: the Stage N-1 target LM head (`output.weight`). Defaults to `bf16` across
/// every preset (including [`FULL_FP8_ENV`]`=1`) to keep BF16 target-head parity intact; opt in
/// explicitly with `GAUDIUM_NEMO_TARGET_HEAD=fp8` (~2x lower Stage 3 LM head HBM read traffic).
pub const TARGET_HEAD_ENV: &str = "GAUDIUM_NEMO_TARGET_HEAD";
/// `0` or `1`: run the built-in MTP drafter's routed MoE experts through the V2 FP8-143
/// living-row path (`v2_mxfp4_deq_fp8` + FP8-143 MME) instead of BF16/file-format. Defaults to
/// `0` across every preset (including [`FP8_MODE_ENV`]`=1` and [`FULL_FP8_ENV`]`=1`); opt in
/// explicitly with `GAUDIUM_NEMO_MTP_MOE_V2=1` (100% K=0 token-exact because the target verifies
/// every draft).
pub const MTP_MOE_V2_ENV: &str = "GAUDIUM_NEMO_MTP_MOE_V2";

/// `blocks`, `reads`, `decode` or `decode-k0`: what the cut of a model into stages evens out between the
/// cards ([`StageBalance`]). `blocks` without it.
pub const STAGE_BALANCE_ENV: &str = "GAUDIUM_NEMO_STAGE_BALANCE";

pub const LBF16_HEAD: &str = "GAUDIUM_NEMO_LBF16_HEAD";
pub const LBF16_DRAFTER: &str = "GAUDIUM_NEMO_LBF16_DRAFTER";
pub const LBF16_TRUNK: &str = "GAUDIUM_NEMO_LBF16_TRUNK";

/// What the cut of a model into the stages of a pipeline evens out between the cards. Every cut
/// holds each stage in its card's memory; the rule only chooses among those.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageBalance {
    /// The blocks, by the cost table of their kinds, with the target's head as part of a block:
    /// the cut every load had before the rule could be chosen.
    #[default]
    Blocks,
    /// The time each card is busy in a decode cycle: the blocks' share of the verifying step, the
    /// target's head, and on the last card the drafts of the drafter that is staged there.
    Decode,
    /// As [`Self::Decode`] for a load that writes without drafts: steps of one row, no drafts.
    DecodeK0,
    /// The bytes each card reads from HBM in a decode cycle whose blocks are in FP8
    /// ([`fullfp8_block_decode_reads`](crate::engine::nemochonk::spec::fullfp8_block_decode_reads)).
    FullFp8,
    /// Fixed matrix reads in one target step and one draft pass.
    Reads,
}

/// The settings a load's formats are resolved from, as text. An empty value counts as not set.
#[derive(Clone, Copy, Debug, Default)]
pub struct FormatVars<'a> {
    pub fp8: Option<&'a str>,
    pub full_fp8: Option<&'a str>,
    pub moe_v2: Option<&'a str>,
    pub mtp_moe_v2: Option<&'a str>,
    pub dense: Option<&'a str>,
    pub mixers: Option<&'a str>,
    pub mixers_bf16: Option<&'a str>,
    pub drafter_layers: Option<&'a str>,
    pub target_head: Option<&'a str>,
    pub draft_head: Option<&'a str>,
    pub draft_full_fp8: Option<&'a str>,
    pub stage_balance: Option<&'a str>,
    pub lbf16_head: Option<&'a str>,
    pub lbf16_drafter: Option<&'a str>,
    pub lbf16_trunk: Option<&'a str>,
    pub v2_compact: Option<&'a str>,
    pub attention: Option<&'a str>,
    pub latent: Option<&'a str>,
}

/// The settings of one load as text, owned: what the parent resolved the load's formats from. It
/// sends them to every card worker, which resolves the same formats from them again, whatever its
/// own environment says. An empty or blank value counts as not set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FormatSettings {
    pub fp8: Option<String>,
    pub full_fp8: Option<String>,
    pub moe_v2: Option<String>,
    pub mtp_moe_v2: Option<String>,
    pub dense: Option<String>,
    pub mixers: Option<String>,
    pub mixers_bf16: Option<String>,
    pub drafter_layers: Option<String>,
    pub target_head: Option<String>,
    pub draft_head: Option<String>,
    pub draft_full_fp8: Option<String>,
    pub stage_balance: Option<String>,
    pub lbf16_head: Option<String>,
    pub lbf16_drafter: Option<String>,
    pub lbf16_trunk: Option<String>,
    pub v2_compact: Option<String>,
    pub attention: Option<String>,
    pub latent: Option<String>,
}

impl FormatSettings {
    /// The variables of the settings, in the order of [`Self::fields`].
    pub const NAMES: [&'static str; 18] = [
        FP8_MODE_ENV,
        FULL_FP8_ENV,
        MOE_V2_ENV,
        MTP_MOE_V2_ENV,
        DENSE_ENV,
        MIXERS_ENV,
        MIXERS_BF16_ENV,
        DRAFTER_LAYERS_ENV,
        TARGET_HEAD_ENV,
        DRAFT_SHORTLIST_ENV,
        DRAFT_SHORTLIST_FULL_FP8_ENV,
        STAGE_BALANCE_ENV,
        LBF16_HEAD,
        LBF16_DRAFTER,
        LBF16_TRUNK,
        compact::ENV,
        ATTENTION_ENV,
        LATENT_ENV,
    ];

    /// The settings of this process's environment.
    pub fn from_env() -> Self {
        Self::from_fields(Self::NAMES.map(|name| {
            std::env::var_os(name)
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        }))
    }

    // TODO(proof #1217): `from_fields(s.fields().map(String::from)) == s` for every `s`
    // this type makes, so a worker has the settings its parent sent.
    pub fn from_fields(fields: [String; 18]) -> Self {
        let [
            fp8, full_fp8, moe_v2, mtp_moe_v2, dense, mixers, mixers_bf16, drafter_layers, target_head,
            draft_head, draft_full_fp8, stage_balance, lbf16_head, lbf16_drafter, lbf16_trunk, v2_compact, attention, latent,
        ] = fields.map(|v| Some(v.trim().to_owned()).filter(|v| !v.is_empty()));
        Self {
            fp8, full_fp8, moe_v2, mtp_moe_v2, dense, mixers, mixers_bf16, drafter_layers, target_head,
            draft_head, draft_full_fp8, stage_balance, lbf16_head, lbf16_drafter, lbf16_trunk, v2_compact, attention, latent,
        }
    }

    /// The values in the order of [`Self::NAMES`], empty where nothing is set.
    pub fn fields(&self) -> [&str; 18] {
        let Self {
            fp8, full_fp8, moe_v2, mtp_moe_v2, dense, mixers, mixers_bf16, drafter_layers, target_head,
            draft_head, draft_full_fp8, stage_balance, lbf16_head, lbf16_drafter, lbf16_trunk, v2_compact, attention, latent,
        } = self;
        [
            fp8, full_fp8, moe_v2, mtp_moe_v2, dense, mixers, mixers_bf16, drafter_layers, target_head,
            draft_head, draft_full_fp8, stage_balance, lbf16_head, lbf16_drafter, lbf16_trunk, v2_compact, attention, latent,
        ]
        .map(|v| v.as_deref().unwrap_or(""))
    }

    pub fn vars(&self) -> FormatVars<'_> {
        FormatVars {
            fp8: self.fp8.as_deref(),
            full_fp8: self.full_fp8.as_deref(),
            moe_v2: self.moe_v2.as_deref(),
            mtp_moe_v2: self.mtp_moe_v2.as_deref(),
            dense: self.dense.as_deref(),
            mixers: self.mixers.as_deref(),
            mixers_bf16: self.mixers_bf16.as_deref(),
            drafter_layers: self.drafter_layers.as_deref(),
            target_head: self.target_head.as_deref(),
            draft_head: self.draft_head.as_deref(),
            draft_full_fp8: self.draft_full_fp8.as_deref(),
            stage_balance: self.stage_balance.as_deref(),
            lbf16_head: self.lbf16_head.as_deref(),
            lbf16_drafter: self.lbf16_drafter.as_deref(),
            lbf16_trunk: self.lbf16_trunk.as_deref(),
            v2_compact: self.v2_compact.as_deref(),
            attention: self.attention.as_deref(),
            latent: self.latent.as_deref(),
        }
    }

    /// These settings with what `--precision` asks of the parts that have no setting of their own:
    /// `hybrid-moe-fp8` the FP8 mode, `fp8` and `fp8-all` the mode, the dense blocks with the
    /// shared experts, and the recurrent mixers' wide products.
    pub fn with_precision(mut self, precision: WeightPrecision) -> Result<Self, String> {
        let (mode, rest) = match precision {
            WeightPrecision::Auto | WeightPrecision::Bf16 => (false, false),
            WeightPrecision::HybridMoeFp8 => (true, false),
            WeightPrecision::Fp8 | WeightPrecision::Fp8All => (true, true),
            WeightPrecision::Lbf16 => {
                return Err("--precision lbf16: use the NemoChonk per-part LBF16 settings with BF16 execution".into());
            }
        };
        if mode && self.fp8.is_none() && self.moe_v2.is_none() {
            self.fp8 = Some("1".into());
        }
        if rest {
            self.dense.get_or_insert_with(|| "fp8".into());
            self.mixers.get_or_insert_with(|| "fp8".into());
        }
        Ok(self)
    }
}

impl FormatSettings {
    /// These settings with the drafter's head in the format that `--draft-head` names. A variable that
    /// names another one of the `vocab` rows is refused, however it is spelled.
    // The head that was named is the one the workers are told, and two settings are
    // refused exactly when they mean different heads.
    pub fn with_draft_head(mut self, head: Option<DraftHead>, vocab: u64) -> Result<Self, String> {
        let Some(head) = head else { return Ok(self) };
        let word = match head {
            DraftHead::Bf16 => "0",
            DraftHead::Fp8 => "full-fp8",
            DraftHead::Fp8Groups => "groups",
        };
        if let Some(other) = self.draft_head.as_deref() {
            if named_head(other, vocab as usize)? != Some(head) {
                return Err(format!("--draft-head {} and {DRAFT_SHORTLIST_ENV}={other} name two formats of the drafter's head: leave one out", head.word()));
            }
        }
        self.draft_head = Some(word.into());
        Ok(self)
    }

    /// These settings with what the options of `cfg` name one by one: the parts, the target's head and the
    /// drafter with its head of `vocab` rows. A variable that names another format of the same part is refused,
    /// however it is spelled.
    // Every format an option names is the one the workers are told.
    pub fn with_options(self, o: &NamedParts, vocab: u64) -> Result<Self, String> {
        let mut own = self.with_draft_head(o.draft_head, vocab)?;
        let word = |f: PartFormat| f.word();
        // (the checkpoint stores its experts in four bits: `file`)
        let experts = |option: &str, f: Option<PartFormat>| match f {
            Some(PartFormat::Bf16) => Err(format!("{option} bf16: these experts are stored in four bits: {option} file, or fp8")),
            Some(PartFormat::File) => Ok(Some("0")),
            Some(PartFormat::Fp8) => Ok(Some("1")),
            None => Ok(None),
        };
        let p = o.parts;
        for (option, name, slot, named) in [
            ("--experts", MOE_V2_ENV, &mut own.moe_v2, experts("--experts", p.experts)?),
            ("--dense", DENSE_ENV, &mut own.dense, p.dense.map(word)),
            ("--recurrent", MIXERS_ENV, &mut own.mixers, p.recurrent.map(word)),
            ("--attention", ATTENTION_ENV, &mut own.attention, p.attention.map(word)),
            ("--latent", LATENT_ENV, &mut own.latent, p.latent.map(word)),
            ("--draft-experts", MTP_MOE_V2_ENV, &mut own.mtp_moe_v2, experts("--draft-experts", p.draft_experts)?),
            ("--lm-head", TARGET_HEAD_ENV, &mut own.target_head, o.target_head_fp8.map(|fp8| if fp8 { "fp8" } else { "bf16" })),
            ("--draft-fp8", DRAFTER_LAYERS_ENV, &mut own.drafter_layers, o.draft_fp8.map(|fp8| if fp8 { "fp8" } else { "bf16" })),
        ] {
            let Some(named) = named else { continue };
            if let Some(other) = slot.as_deref() {
                let same = match name {
                    MOE_V2_ENV | MTP_MOE_V2_ENV => switch(name, Some(other))? == switch(name, Some(named))?,
                    _ => precision(name, Some(other), DensePrecision::Bf16)? == precision(name, Some(named), DensePrecision::Bf16)?,
                };
                if !same {
                    return Err(format!("{option} and {name}={other} name two formats of one part: leave one out"));
                }
            }
            *slot = Some(named.into());
        }
        Ok(own)
    }
}

/// What the options of a load name one part at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NamedParts {
    pub parts: PartFormats,
    /// `--lm-head`: the output layer.
    pub target_head_fp8: Option<bool>,
    /// `--draft-fp8`: the drafter's own layers.
    pub draft_fp8: Option<bool>,
    /// `--draft-head`: the head the drafter scores with.
    pub draft_head: Option<DraftHead>,
}

/// The longest context a load with wide prompt tiles was measured at.
pub(crate) const WIDE_TILES_MEASURED_CTX: u64 = 262_144;

/// What [`StageFormats::wide_tiles_measured`] asks of a load beyond its formats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MeasuredLoad {
    /// The context of the load, in positions.
    pub max_ctx: u64,
    /// The load saves prompt checkpoints on tile boundaries: to a prompt store, or in memory.
    pub checkpoints: bool,
}

/// The formats of the attention and the index caches.
pub(crate) type Caches = (KvCacheFormat, IndexerCacheFormat);

/// Whether joined experts beside an FP8 part were compared in a load like this one: NemoChonk Nano on one card
/// with one slot and its own `drafter`, BF16 K/V and FP8 index keys in the caches of both. Every other load of
/// mixed weights, also one without a drafter, keeps the programs and the order it had.
// TODO(proof #1217): false for any other count of cards or slots, any other cache format, any other geometry and no drafter.
pub(crate) fn mixed_join_measured(spec: &NemoChonkSpec, cards: usize, lanes: usize, trunk: Caches, drafter: Option<Caches>) -> bool {
    const CACHES: Caches = (KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128);
    let moe = &spec.moe;
    let sizes = [spec.dim, moe.expert_latent_dim, moe.expert_hidden_dim, moe.num_experts, moe.num_experts_per_tok];
    let experts = spec.blocks.iter().filter(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_)))).count();
    (cards, lanes) == (1, 1) && (sizes, experts) == ([3072, 768, 4096, 512, 10], 28) && trunk == CACHES && drafter == Some(CACHES)
}

impl StageArenaPlan {
    /// [`mixed_join_measured`] of the load this stage belongs to.
    pub(crate) fn mixed_join_measured(&self, spec: &NemoChonkSpec) -> bool {
        let s = &self.lane_state;
        let drafter = self.mtp.is_some().then_some((s.mtp_kv_format, s.mtp_indexer_format));
        mixed_join_measured(spec, self.world_size, self.lanes, (s.kv_format, s.indexer_format), drafter)
    }
}

/// What a load runs in which format. The experts' router, the recurrent mixers' decay and beta, the
/// index projections, norms and embeddings are BF16 or FP32 in every load; the drafter's layers and
/// the target's head unless they are asked for by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageFormats {
    /// The FP8 mode was asked for ([`FP8_MODE_ENV`]).
    pub fp8_mode: bool,
    /// All of the target's blocks were asked for in FP8 ([`FULL_FP8_ENV`]).
    pub full_fp8: bool,
    pub lbf16_head: bool,
    pub lbf16_drafter: bool,
    pub lbf16_trunk: bool,
    pub(crate) raw_ffn: super::super::lossless::policy::Selection,
    /// The routed experts run as V2 FP8-143 rows; else in the low-bit format of the file.
    pub v2_experts: bool,
    /// Whether V2 blocks take the bytes their living rows need, and the cut that uses the rest.
    pub(crate) v2_compact: compact::Mode,
    /// Built-in MTP drafter routed experts run as V2 FP8-143 rows (`GAUDIUM_NEMO_MTP_MOE_V2=1`).
    pub mtp_v2_experts: bool,
    /// The dense feed-forward blocks and the shared expert of each expert block.
    pub dense: DensePrecision,
    /// `wqkv`, `wo_gate` and `wo` of the recurrent mixers, apart from the blocks in `mixers_bf16`.
    pub recurrent_mixers: DensePrecision,
    /// `wq`, `wk`, `wv` and `wo` of the attention mixers, apart from the blocks in `mixers_bf16`.
    pub attention_mixers: DensePrecision,
    /// `down_proj` and `up_proj` of the expert blocks.
    pub moe_latent: DensePrecision,
    /// Bit `b`: block `b` keeps a BF16 mixer although mixers of its kind are FP8.
    pub mixers_bf16: u128,
    /// Built-in MTP drafter layer linear projections (`mtp.linear`, attention `wq/wk/wv/wo`, MoE `down/up/shared`).
    pub drafter_layers: DensePrecision,
    /// Target LM head (`output.weight`) on rank `N - 1`.
    pub target_head: DensePrecision,
    /// The head the drafter scores with.
    pub draft_head: DraftShortlistConfig,
    /// What the cut into stages evens out. Not a format, but settled with them: the parent and
    /// every card worker must come to the same cut.
    pub balance: StageBalance,
}

/// `bf16` or `fp8` of a setting; `usual` without it. Any other value is refused.
fn precision(name: &str, raw: Option<&str>, usual: DensePrecision) -> Result<DensePrecision, String> {
    match raw.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(usual),
        Some(v) if v.eq_ignore_ascii_case("bf16") => Ok(DensePrecision::Bf16),
        Some(v) if v.eq_ignore_ascii_case("fp8") => Ok(DensePrecision::Fp8),
        Some(v) => Err(format!("{name} is bf16 or fp8, not {v:?}")),
    }
}

/// `0` or `1` (`false`, `true`) of a setting. Any other value is refused: it would be ignored.
fn switch(name: &str, raw: Option<&str>) -> Result<Option<bool>, String> {
    match raw.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => Ok(Some(true)),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => Ok(Some(false)),
        Some(v) => Err(format!("{name} is 0 or 1, not {v:?}")),
    }
}

impl StageFormats {
    /// The load nobody asked anything of.
    pub const BF16: Self = Self {
        fp8_mode: false,
        full_fp8: false,
        lbf16_head: false,
        lbf16_drafter: false,
        lbf16_trunk: false,
        raw_ffn: super::super::lossless::policy::Selection { ffn: [0; 2], speed: false },
        v2_experts: false,
        v2_compact: compact::Mode::Off,
        mtp_v2_experts: false,
        dense: DensePrecision::Bf16,
        recurrent_mixers: DensePrecision::Bf16,
        attention_mixers: DensePrecision::Bf16,
        moe_latent: DensePrecision::Bf16,
        mixers_bf16: 0,
        drafter_layers: DensePrecision::Bf16,
        target_head: DensePrecision::Bf16,
        draft_head: DraftShortlistConfig::disabled(),
        balance: StageBalance::Blocks,
    };

    /// Whether the wide prompt tiles of one card were measured with a load like this one: V2 FP8
    /// experts beside BF16 mixers and BF16 K/V (`kv_bf16`), outside the exact tile path, a context
    /// of at most [`WIDE_TILES_MEASURED_CTX`], and no checkpoints on tile boundaries (their rows
    /// are counted in tiles of 1,024). Any other load keeps the common command area and its tiles
    /// of 1,024 rows until it is measured.
    // TODO(proof #1217): false for a load all in BF16, with FP8 mixers or FP8 K/V, with a
    // longer context, or with checkpoint saves.
    pub(crate) fn wide_tiles_measured(&self, kv_bf16: bool, load: MeasuredLoad) -> bool {
        load.max_ctx <= WIDE_TILES_MEASURED_CTX && self.wide_formats(kv_bf16, load.checkpoints)
    }

    /// Format and checkpoint requirements shared by the single and multi-lane plans.
    /// The caller checks the context budget for its own tile geometry.
    pub(crate) fn wide_formats(&self, kv_bf16: bool, checkpoints: bool) -> bool {
        self.v2_experts
            && kv_bf16
            && !checkpoints
            && [self.recurrent_mixers, self.attention_mixers] == [DensePrecision::Bf16; 2]
            && !self.checked_tiles(4_096)
    }

    /// Whether `spec` has four-card Flash geometry `(5632, 52, 36)` and `self` matches the
    /// measured static V2 FP8 hybrid weight formats (requiring a full FP8 draft head when
    /// `require_fp8_draft_head` is true, or also accepting the default disabled draft head for
    /// non-MTP Rapid preflight when false). Never alters formats.
    // TODO(proof #1217): rejects non-Flash geometry, routed compact MME, lossless packing,
    // FP8 dense/mixer/target-head overrides, and unmeasured draft-head modes.
    pub(crate) fn flash_v2_hybrid_measured(
        &self,
        spec: &NemoChonkSpec,
        require_fp8_draft_head: bool,
    ) -> bool {
        if (spec.dim, spec.num_blocks, spec.num_moe_blocks()) != (5632, 52, 36) {
            return false;
        }
        let actual = Self { fp8_mode: false, ..*self };
        let matches = |head: Option<DraftHead>| {
            FormatSettings {
                moe_v2: Some("1".into()),
                ..FormatSettings::default()
            }
            .with_draft_head(head, spec.vocab_size)
            .and_then(|s| Self::resolve(spec, s.vars()))
            .is_ok_and(|want| actual == want)
        };
        matches(Some(DraftHead::Fp8)) || (!require_fp8_draft_head && matches(None))
    }

    pub(crate) fn checked_tiles(&self, rows: u32) -> bool {
        self.lbf16_trunk || self.balance == StageBalance::Reads || (rows > 1024 && self.runs_bf16())
    }

    /// Every product of the load runs in BF16, whatever its weights are stored as.
    // TODO(proof #1217): true only if no field asks for a product or an expert in FP8.
    pub(crate) fn runs_bf16(&self) -> bool {
        const BF16: DensePrecision = DensePrecision::Bf16;
        !self.fp8_mode
            && !self.full_fp8
            && !self.v2_experts
            && !self.mtp_v2_experts
            && self.draft_head == DraftShortlistConfig::disabled()
            && [self.dense, self.recurrent_mixers, self.attention_mixers, self.moe_latent, self.drafter_layers, self.target_head] == [BF16; 6]
    }

    // TODO(proof #1217): the extended widths admit only the exact BF16 pipeline and a matching storage manifest.
    pub(crate) fn check_exact(&self, rows: u32) -> Result<(), String> {
        // (a load with FP8 products has wide tiles of its own and never takes the checked path)
        if self.balance != StageBalance::Reads && (rows <= 1024 || !self.runs_bf16()) {
            return Ok(());
        }
        if (rows > 1024 && !matches!(rows, 2048 | 4096)) || !self.exact_weights() {
            return Err("extended prefill and read balance require pure BF16 or all three LBF16 groups".into());
        }
        Ok(())
    }

    // TODO(proof #1217): a joined exact schedule admits only BF16 arithmetic and matching lossless storage groups.
    pub(crate) fn exact_weights(&self) -> bool {
        self.runs_bf16() && self.lbf16_head == self.lbf16_drafter && self.lbf16_head == self.lbf16_trunk
    }

    /// Whether these are formats in which the writing program with the file's experts inside was compared with the
    /// separate programs beside an FP8 part, in a load that [`mixed_join_measured`] says yes to (`measured`): one
    /// of the program's own parts in FP8, or only parts of the drafter, whose layers and experts are in programs of
    /// their own. Two FP8 parts of the target, a list of mixers kept in BF16, an FP8 draft head and packed weights
    /// were not compared. A load all in BF16 is not of this kind: [`Self::exact_weights`] answers for it.
    // TODO(proof #1217): true only if the operands of the joined program have formats it was compared in together,
    // in a measured load.
    pub(crate) fn joins_beside_fp8(&self, measured: bool) -> bool {
        const BF16: DensePrecision = DensePrecision::Bf16;
        let packed = self.lbf16_head || self.lbf16_drafter || self.lbf16_trunk;
        let target = [self.dense, self.recurrent_mixers, self.attention_mixers, self.moe_latent, self.target_head];
        let one = target.iter().filter(|&&part| part != BF16).count() <= 1 && self.mixers_bf16 == 0;
        let others = Self {
            dense: BF16,
            recurrent_mixers: BF16,
            attention_mixers: BF16,
            moe_latent: BF16,
            target_head: BF16,
            drafter_layers: BF16,
            mtp_v2_experts: false,
            ..*self
        };
        measured && !packed && one && !self.runs_bf16() && others.runs_bf16()
    }

    /// The formats of a load of `spec` under `vars`. A part's own setting wins over the mode.
    // TODO(proof #1217): a format that was asked for is in the result or the load is refused;
    // without any setting the result is `BF16`.
    pub fn resolve(spec: &NemoChonkSpec, vars: FormatVars<'_>) -> Result<Self, String> {
        let fp8_mode = switch(FP8_MODE_ENV, vars.fp8)?.unwrap_or(false);
        let full_fp8 = switch(FULL_FP8_ENV, vars.full_fp8)?.unwrap_or(false);
        let v2_compact = compact::parse(vars.v2_compact)?;
        let packed_v2 = v2_compact != compact::Mode::Off;
        let moe_v2 = switch(MOE_V2_ENV, vars.moe_v2)?;
        let v2_experts = moe_v2.unwrap_or(fp8_mode || full_fp8);
        if packed_v2 && !v2_experts {
            return Err(format!("{} lays out experts in FP8, and these are in the format of the file: name them with --precision hybrid-moe-fp8 or {MOE_V2_ENV}=1", compact::ENV));
        }
        let usual = if full_fp8 { DensePrecision::Fp8 } else { DensePrecision::Bf16 };
        let mut formats = Self {
            fp8_mode,
            full_fp8,
            v2_experts,
            v2_compact,
            dense: precision(DENSE_ENV, vars.dense, usual)?,
            recurrent_mixers: precision(MIXERS_ENV, vars.mixers, usual)?,
            attention_mixers: precision(ATTENTION_ENV, vars.attention, usual)?,
            moe_latent: precision(LATENT_ENV, vars.latent, usual)?,
            // (no mode moves these: they are asked for by name)
            mtp_v2_experts: switch(MTP_MOE_V2_ENV, vars.mtp_moe_v2)?.unwrap_or(false),
            drafter_layers: precision(DRAFTER_LAYERS_ENV, vars.drafter_layers, DensePrecision::Bf16)?,
            target_head: precision(TARGET_HEAD_ENV, vars.target_head, DensePrecision::Bf16)?,
            ..Self::BF16
        };
        formats.mixers_bf16 = formats.kept_bf16(spec, vars.mixers_bf16)?;
        formats.check_widths(spec)?;
        let vocab = spec.vocab_size as usize;
        let head = vars.draft_head.map(str::trim).filter(|v| !v.is_empty());
        let draft_head = match head {
            Some(_) => draft_shortlist_config(spec.dim, vocab, head, vars.draft_full_fp8)?,
            None => DraftShortlistConfig::disabled(),
        };
        let balance = match vars.stage_balance.map(str::trim).filter(|v| !v.is_empty()) {
            None => StageBalance::Blocks,
            Some(v) if v.eq_ignore_ascii_case("blocks") || v.eq_ignore_ascii_case("default") => StageBalance::Blocks,
            Some(v) if v.eq_ignore_ascii_case("decode") => StageBalance::Decode,
            Some(v) if v.eq_ignore_ascii_case("decode-k0") => StageBalance::DecodeK0,
            Some(v) if v.eq_ignore_ascii_case("fullfp8") => StageBalance::FullFp8,
            Some(v) if v.eq_ignore_ascii_case("reads") => StageBalance::Reads,
            Some(v) => return Err(format!("{STAGE_BALANCE_ENV} is blocks, reads, decode, decode-k0 or fullfp8, not {v:?}")),
        };
        if packed_v2 && balance != StageBalance::Blocks {
            return Err(format!("{} and {STAGE_BALANCE_ENV} both choose the cut into stages; set one of them", compact::ENV));
        }
        (formats.draft_head, formats.balance) = (draft_head, balance);
        let packed = |name, value: Option<&str>| match value.map(str::trim) {
            None | Some("" | "0") => Ok(false),
            Some("1") => Ok(true),
            _ if name == LBF16_TRUNK => Err(format!("{name} must be 0, 1 or speed")),
            _ => Err(format!("{name} must be 0 or 1")),
        };
        let lbf16_head = packed(LBF16_HEAD, vars.lbf16_head)?;
        let lbf16_drafter = packed(LBF16_DRAFTER, vars.lbf16_drafter)?;
        let speed = vars.lbf16_trunk.map(str::trim) == Some("speed");
        let lbf16_trunk = speed || packed(LBF16_TRUNK, vars.lbf16_trunk)?;
        if balance == StageBalance::Reads && (lbf16_head != lbf16_drafter || lbf16_trunk != lbf16_head) {
            return Err("read balance requires pure BF16 or all three LBF16 groups".into());
        }
        if (lbf16_head || lbf16_drafter || lbf16_trunk || balance == StageBalance::Reads)
            && (switch(DRAFT_SHORTLIST_FULL_FP8_ENV, vars.draft_full_fp8)?.unwrap_or(false) || !formats.runs_bf16())
        {
            return Err("NemoChonk LBF16 requires BF16 execution and the full BF16 draft head".into());
        }
        if lbf16_drafter && spec.mtp_weights.is_none() {
            return Err(format!("{LBF16_DRAFTER}=1 requires MTP weights"));
        }
        formats.raw_ffn = if lbf16_trunk { super::super::lossless::trunk::raw_ffn(spec, speed)? } else { Default::default() };
        Ok(Self { lbf16_head, lbf16_drafter, lbf16_trunk, ..formats })
    }

    /// The blocks of [`MIXERS_BF16_ENV`]. Each has a mixer that would be FP8 without the list, and
    /// [`MIXERS_ENV`]`=fp8` alone leaves at least one recurrent mixer in FP8.
    // TODO(proof #1217): every bit of the result is a block of `spec` below 128 whose kind of
    // mixer is FP8 in `self`.
    fn kept_bf16(&self, spec: &NemoChonkSpec, raw: Option<&str>) -> Result<u128, String> {
        let list = raw.map(str::trim).filter(|v| !v.is_empty());
        let (recurrent, attention) = (self.recurrent_mixers == DensePrecision::Fp8, self.attention_mixers == DensePrecision::Fp8);
        if !recurrent && !attention {
            return match list {
                Some(v) => Err(format!("{MIXERS_BF16_ENV}={v} needs {MIXERS_ENV}=fp8 or {FULL_FP8_ENV}=1")),
                None => Ok(0),
            };
        }
        if spec.blocks.len() > 128 {
            return Err(format!("FP8 mixers take models of up to 128 blocks, not {}", spec.blocks.len()));
        }
        let fp8 = |b: usize| {
            spec.blocks.get(b).is_some_and(|blk| if matches!(blk.mixer, MixerSpec::Gdp(_)) { recurrent } else { attention })
        };
        let mut kept = 0u128;
        for item in list.into_iter().flat_map(|v| v.split(',')) {
            let block: usize = item.trim().parse().map_err(|_| format!("{MIXERS_BF16_ENV}: {item:?} is no block number"))?;
            if !fp8(block) {
                let kind = if attention { "FP8" } else { "recurrent" };
                return Err(format!("{MIXERS_BF16_ENV}: block {block} has no {kind} mixer"));
            }
            kept |= 1 << block;
        }
        if (0..spec.blocks.len()).all(|b| !fp8(b) || kept & (1 << b) != 0) {
            let kind = if attention { "" } else { "recurrent " };
            return Err(format!("{MIXERS_BF16_ENV} leaves no {kind}mixer in FP8"));
        }
        Ok(kept)
    }

    /// Refuses a model with a width the FP8 products of these formats do not take. The plans know
    /// which those are.
    fn check_widths(&self, spec: &NemoChonkSpec) -> Result<(), String> {
        const FP8: DensePrecision = DensePrecision::Fp8;
        for block in &spec.blocks {
            match &block.mixer {
                MixerSpec::Gdp(_) if self.recurrent_for(block.block_idx) == FP8 => drop(GdpWeightsPlan::from_block_with_precision(spec, block, FP8)?),
                MixerSpec::SparseMqa(_) if self.attention_for(block.block_idx) == FP8 => {
                    drop(SparseMqaWeightsPlan::from_trunk_block_with_precision(spec, block, FP8)?);
                }
                _ => {}
            }
            match &block.ffn {
                Some(FfnSpec::Dense(_)) if self.dense == FP8 => drop(DenseFfnWeightsPlan::from_block_with_precision(spec, block, FP8)?),
                Some(FfnSpec::ShortcutMoe(_)) if self.dense == FP8 || self.moe_latent == FP8 => {
                    drop(MoeWeightsPlan::from_block_with_precisions(spec, block, self.dense, self.moe_latent)?);
                }
                _ => {}
            }
        }
        if self.drafter_layers == FP8 && spec.mtp_weights.is_some() {
            drop(MtpWeightsPlan::with_formats(spec, DraftShortlistConfig::disabled(), FP8)?);
        }
        if self.target_head == FP8 {
            drop(HeadWeightsPlan::from_spec_with_precision(spec, FP8)?);
        }
        if self.mtp_v2_experts {
            Self::check_mtp_v2(spec).map_err(|e| format!("{MTP_MOE_V2_ENV}=1: {e}"))?;
        }
        Ok(())
    }

    /// Refuses a model whose built-in drafter has no experts, or experts of a size the V2 rows do
    /// not take.
    // TODO(proof #1217): a load that passes has drafter layers with experts whose plan fits
    // `V2WidePlan` and the SRAM banks at any number of living rows.
    fn check_mtp_v2(spec: &NemoChonkSpec) -> Result<(), String> {
        if !spec.mtp.as_ref().is_some_and(|m| m.is_moe) {
            return Err("the checkpoint has no drafter with experts".into());
        }
        if !spec.mtp_weights.as_ref().is_some_and(|w| !w.layers.is_empty()) {
            return Err("the checkpoint has no weights of drafter layers".into());
        }
        Self::check_v2_geometry(spec)
    }

    fn check_v2_geometry(spec: &NemoChonkSpec) -> Result<(), String> {
        let moe = &spec.moe;
        let sizes = [moe.expert_latent_dim, moe.expert_hidden_dim, moe.num_experts, moe.num_experts_per_tok];
        let [lat, exp, e, k] = sizes.map(|v| u32::try_from(v).ok());
        let (Some(lat), Some(exp), Some(e), Some(k)) = (lat, exp, e, k) else {
            return Err(format!("expert sizes {sizes:?} are not 32-bit numbers"));
        };
        V2WidePlan::derive(lat, exp, exp, e, k, 1, true).map(drop).map_err(|e| e.to_string())
    }

    /// The word of `--precision` this load is: `bf16`, `hybrid-moe-fp8` (the experts alone in FP8)
    /// or `fp8` (at least the experts, the dense blocks with the shared experts and the recurrent
    /// mixers). `None` for a mix that only the parts' own settings reach.
    pub const fn precision(&self) -> Option<WeightPrecision> {
        const fn fp8(p: DensePrecision) -> bool {
            matches!(p, DensePrecision::Fp8)
        }
        let more = fp8(self.attention_mixers) || fp8(self.moe_latent) || fp8(self.drafter_layers) || fp8(self.target_head);
        match (self.v2_experts, fp8(self.dense), fp8(self.recurrent_mixers)) {
            (false, false, false) if !more && !self.mtp_v2_experts => Some(WeightPrecision::Bf16),
            (true, false, false) if !more => Some(WeightPrecision::HybridMoeFp8),
            (true, true, true) => Some(WeightPrecision::Fp8),
            _ => None,
        }
    }

    /// The format of each part that an option names on its own. `drafts`: the load has its drafter.
    // TODO(proof #1217): a part is told as FP8 exactly when its products run in FP8.
    pub const fn single_parts(&self, drafts: bool) -> LoadedParts {
        const fn of(p: DensePrecision) -> Option<PartFormat> {
            Some(if matches!(p, DensePrecision::Fp8) { PartFormat::Fp8 } else { PartFormat::Bf16 })
        }
        const fn experts(fp8: bool) -> Option<PartFormat> {
            Some(if fp8 { PartFormat::Fp8 } else { PartFormat::File })
        }
        let all = LoadedParts {
            formats: PartFormats {
                experts: experts(self.v2_experts),
                dense: of(self.dense),
                recurrent: of(self.recurrent_mixers),
                attention: of(self.attention_mixers),
                latent: of(self.moe_latent),
                draft_experts: experts(self.mtp_v2_experts),
            },
            draft_layers: of(self.drafter_layers),
        };
        if drafts { all } else { all.without_drafter() }
    }

    /// What a description of the model says of this load in its two words for weights: the dense
    /// blocks with the shared experts are FP8, and the routed experts are.
    pub const fn spec_flags(&self) -> (bool, bool) {
        (matches!(self.dense, DensePrecision::Fp8), self.v2_experts)
    }

    /// Whether `cards` and `lanes` may use the measured V2 stage schedule and prefill chaining
    /// (`ChainPolishBurst` / `PolishBurst`) when the load already runs hybrid V2 FP8 experts.
    /// Does not choose or change any weight, KV or head format.
    // TODO(proof #1217): order and chaining eligibility never alters weight, KV or head formats.
    pub(crate) fn native_order_layout(spec: &NemoChonkSpec, cards: usize, lanes: u64) -> bool {
        ((cards == 1 && lanes == 1) || (cards == 4 && lanes >= 1))
            && spec.blocks.iter().any(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
            && Self::check_v2_geometry(spec).is_ok()
    }

    /// Whether the exact experts of the writing steps go into the stage program. `drafting`: the cards
    /// and lanes of a load with a drafter. Its verified rows were compared on one card with one lane only.
    // TODO(proof #1217): the joined experts of one to eight rows give the scores of the separate ones bit for bit.
    pub(crate) fn bf16_join(self, requested: Option<&str>, automatic: bool, drafting: Option<(usize, usize)>) -> Result<bool, String> {
        let compared = matches!(drafting, None | Some((1, 1)));
        match (requested, drafting) {
            (Some("1"), Some((cards, lanes))) if !compared => return Err(format!(
                "{BF16_JOIN_ENV}=1 with a drafter needs one card and one lane, not {cards} and {lanes}. Disable the drafter or set {BF16_JOIN_ENV}=0"
            )),
            _ => {}
        }
        match requested {
            Some("1") if self.v2_experts => Err(format!("{BF16_JOIN_ENV}=1 requires file experts ({MOE_V2_ENV}=0)")),
            Some("1") => Ok(true),
            Some("0") => Ok(false),
            None => Ok(automatic && compared && self.exact_weights() && !self.lbf16_trunk),
            Some(other) => Err(format!("{BF16_JOIN_ENV} is 0 or 1, not {other:?}")),
        }
    }

    /// [`Self::bf16_join`] of a load that names no setting, or the join beside an FP8 part in a `measured` one.
    // TODO(proof #1217): a mixed load that was not measured keeps its separate programs.
    pub(crate) fn auto_join(self, automatic: bool, drafting: Option<(usize, usize)>, measured: bool) -> Result<bool, String> {
        Ok(self.bf16_join(None, automatic, drafting)? || (automatic && self.joins_beside_fp8(measured)))
    }

    /// The formats of a load that `--precision` and `settings` ask for, with the settings every
    /// card worker resolves them from again. `auto` is the load its settings alone ask for.
    // TODO(proof #1217): a load asked for by a word of `--precision` runs that word or is
    // refused here, before a card is opened; `auto` without settings is `BF16`.
    pub fn of_load(spec: &NemoChonkSpec, precision: WeightPrecision, settings: FormatSettings) -> Result<(Self, FormatSettings), String> {
        Self::of_named(spec, precision, settings, &NamedParts::default())
    }

    /// [`Self::of_load`] with the parts that options name: each wins over the word for all of them, and the
    /// word is held against the other parts only.
    // A part an option names runs in that format whatever `precision` says, every other
    // part as without the option, and a variable that says the same as an option changes nothing.
    pub fn of_named(spec: &NemoChonkSpec, precision: WeightPrecision, settings: FormatSettings, named: &NamedParts) -> Result<(Self, FormatSettings), String> {
        let settings = settings.with_options(named, spec.vocab_size)?.with_precision(precision)?;
        let formats = Self::resolve(spec, settings.vars())?;
        let asked = match precision {
            WeightPrecision::Auto => None,
            WeightPrecision::Fp8All => Some(WeightPrecision::Fp8),
            word => Some(word),
        };
        match asked {
            Some(word) if formats.but_for(named, word).precision() != Some(word) => Err(format!(
                "--precision {}: with this process's GAUDIUM_NEMO_* settings the load would run {} instead; drop the setting that contradicts it or leave --precision out",
                precision.flag_name(),
                formats.describe(spec.vocab_size),
            )),
            _ => Ok((formats, settings)),
        }
    }

    /// These formats with every named part in the format that `word` alone gives it.
    fn but_for(mut self, named: &NamedParts, word: WeightPrecision) -> Self {
        let (experts, rest) = (word != WeightPrecision::Bf16, if word == WeightPrecision::Fp8 { DensePrecision::Fp8 } else { DensePrecision::Bf16 });
        let p = named.parts;
        if p.experts.is_some() {
            self.v2_experts = experts;
        }
        if p.draft_experts.is_some() {
            self.mtp_v2_experts = false;
        }
        for (is_named, part, usual) in [
            (p.dense.is_some(), &mut self.dense, rest),
            (p.recurrent.is_some(), &mut self.recurrent_mixers, rest),
            (p.attention.is_some(), &mut self.attention_mixers, DensePrecision::Bf16),
            (p.latent.is_some(), &mut self.moe_latent, DensePrecision::Bf16),
            (named.target_head_fp8.is_some(), &mut self.target_head, DensePrecision::Bf16),
            (named.draft_fp8.is_some(), &mut self.drafter_layers, DensePrecision::Bf16),
        ] {
            if is_named {
                *part = usual;
            }
        }
        self
    }

    const fn mixer_of(&self, kind: DensePrecision, block: usize) -> DensePrecision {
        match kind {
            DensePrecision::Fp8 if block < 128 && self.mixers_bf16 & (1 << block) == 0 => DensePrecision::Fp8,
            _ => DensePrecision::Bf16,
        }
    }

    /// The format of the wide products of block `block`, if it has a recurrent mixer.
    pub const fn recurrent_for(&self, block: usize) -> DensePrecision {
        self.mixer_of(self.recurrent_mixers, block)
    }

    /// The format of the products of block `block`, if it has an attention mixer.
    pub const fn attention_for(&self, block: usize) -> DensePrecision {
        self.mixer_of(self.attention_mixers, block)
    }

    /// [`Self::resolve`] of this process's environment. The card workers of a load inherit it from the
    /// parent, so they come to the parent's formats.
    pub fn from_env(spec: &NemoChonkSpec) -> Result<Self, String> {
        Self::resolve(spec, FormatSettings::from_env().vars())
    }

    /// Refuses a stage with expert blocks whose session cannot run the V2 experts that were asked
    /// for, instead of quietly running them in the format of the file.
    // TODO(proof #1217): a stage that opens runs its experts in the format of `self`.
    pub fn require_v2(&self, rank: usize, expert_blocks: usize, session_runs_v2: bool) -> Result<(), String> {
        if self.v2_experts && expert_blocks > 0 && !session_runs_v2 {
            let asked = match (self.fp8_mode, self.full_fp8) {
                (true, _) => FP8_MODE_ENV,
                (_, true) => FULL_FP8_ENV,
                _ => MOE_V2_ENV,
            };
            return Err(format!(
                "{asked}=1: stage {rank} cannot run its {expert_blocks} expert blocks as V2 FP8 rows without the reports firmware"
            ));
        }
        Ok(())
    }

    /// Every part of the model with the format this load runs it in: what the load's record, the
    /// server's description of the model and its slots all say.
    pub fn parts(&self, vocab: u64) -> [(&'static str, String); 10] {
        let word = |p: DensePrecision| match p {
            DensePrecision::Bf16 => "bf16",
            DensePrecision::Fp8 => "fp8",
        };
        let head = &self.draft_head;
        let draft_head = if head.groups.is_some() {
            "fp8-groups".to_owned()
        } else if head.resident_fp8_vocab == 0 {
            "bf16".to_owned()
        } else if head.shortlist_vocab as u64 == vocab {
            "fp8".to_owned()
        } else {
            format!("fp8-shortlist-{}", head.shortlist_vocab)
        };
        // (blocks kept in BF16 are of either kind once both kinds are FP8)
        let mixers = |p: DensePrecision| match self.mixers_bf16.count_ones() {
            kept if kept > 0 && p == DensePrecision::Fp8 => format!("{}-but-{kept}-blocks", word(p)),
            _ => word(p).to_owned(),
        };
        let packed = |stored: bool, name: &str, runs: &str| if stored { name } else { runs }.to_owned();
        [
            ("experts", if self.v2_experts { "fp8-v2" } else { "file" }.to_owned()),
            ("dense+shared", packed(self.lbf16_trunk, "lbf16-4e-v7+bf16", word(self.dense))),
            ("draft-head", packed(self.lbf16_head, "lbf16-4e-v7", &draft_head)),
            ("recurrent", packed(self.lbf16_trunk, if self.raw_ffn.speed { "lbf16-4e-v7+bf16" } else { "lbf16-4e-v7" }, &mixers(self.recurrent_mixers))),
            ("attention", packed(self.lbf16_trunk, "lbf16-4e-v7+bf16", &mixers(self.attention_mixers))),
            ("latent", packed(self.lbf16_trunk, "lbf16-4e-v7+bf16", word(self.moe_latent))),
            ("router", "bf16".to_owned()),
            ("target-head", packed(self.lbf16_head, "lbf16-4e-v7", word(self.target_head))),
            ("drafter-layers", packed(self.lbf16_drafter, "lbf16-4e-v7+bf16", word(self.drafter_layers))),
            ("drafter-experts", if self.mtp_v2_experts { "fp8-v2" } else { "file" }.to_owned()),
        ]
    }

    /// One line for the load's record: every part with its format, and the rule of the cut when it
    /// is not the usual one.
    pub fn describe(&self, vocab: u64) -> String {
        let parts: Vec<String> = self.parts(vocab).iter().map(|(name, word)| format!("{name}={word}")).collect();
        let cut = match self.balance {
            StageBalance::Blocks => "",
            StageBalance::Decode => " stages=decode",
            StageBalance::DecodeK0 => " stages=decode-k0",
            StageBalance::FullFp8 => " stages=fullfp8",
            StageBalance::Reads => " stages=reads",
        };
        let packed = match self.v2_compact {
            compact::Mode::Off => "",
            compact::Mode::Capacity => " v2-hbm=compact",
            compact::Mode::Speed => " v2-hbm=speed",
            compact::Mode::DecodeSpeed => " v2-hbm=decode-speed",
        };
        format!("{}{cut}{packed}", parts.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};

    fn vars<'a>(fp8: Option<&'a str>, moe_v2: Option<&'a str>, dense: Option<&'a str>, draft_head: Option<&'a str>) -> FormatVars<'a> {
        FormatVars { fp8, moe_v2, dense, draft_head, ..FormatVars::default() }
    }

    #[test]
    fn raw_settings_resolve_literally_and_fp8_mode_moves_the_experts_only() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            let vocab = spec.vocab_size as usize;
            assert_eq!(StageFormats::resolve(&spec, FormatVars::default()).unwrap(), StageFormats::BF16);
            // The drafter's head is the one that was named, beside any experts.
            for (head, word) in [(DraftHead::Bf16, "bf16"), (DraftHead::Fp8, "fp8"), (DraftHead::Fp8Groups, "fp8-groups")] {
                for precision in [WeightPrecision::Auto, WeightPrecision::Bf16, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8] {
                    let settings = FormatSettings::default().with_draft_head(Some(head), spec.vocab_size).unwrap();
                    let (f, sent) = StageFormats::of_load(&spec, precision, settings).unwrap();
                    assert!(f.parts(spec.vocab_size).contains(&("draft-head", word.into())), "{precision:?} {word}");
                    assert_eq!(f.draft_head.has_full_fp8(vocab), head == DraftHead::Fp8);
                    assert_eq!(StageFormats::resolve(&spec, FormatSettings::from_fields(sent.fields().map(String::from)).vars()), Ok(f));
                }
            }
            let named = FormatSettings { draft_head: Some("groups".into()), ..FormatSettings::default() };
            assert_eq!(named.clone().with_draft_head(None, spec.vocab_size), Ok(named.clone()));
            // Every spelling of the variable agrees with the option that means the same head, and with no other.
            let (all, half) = (vocab.to_string(), (vocab / 2).to_string());
            let spellings: [(&str, Option<DraftHead>); 15] = [
                ("0", Some(DraftHead::Bf16)), ("off", Some(DraftHead::Bf16)), ("OFF", Some(DraftHead::Bf16)), ("none", Some(DraftHead::Bf16)),
                ("full", Some(DraftHead::Bf16)), ("false", Some(DraftHead::Bf16)), (" 0 ", Some(DraftHead::Bf16)),
                ("fp8", Some(DraftHead::Fp8)), ("full-fp8", Some(DraftHead::Fp8)), ("Full_FP8", Some(DraftHead::Fp8)), (&all, Some(DraftHead::Fp8)),
                ("groups", Some(DraftHead::Fp8Groups)), ("GROUPS", Some(DraftHead::Fp8Groups)), (" groups ", Some(DraftHead::Fp8Groups)),
                // (a short list of some rows is none of the three)
                (&half, None),
            ];
            for (raw, means) in spellings {
                let set = FormatSettings { draft_head: Some(raw.into()), ..FormatSettings::default() };
                for head in [DraftHead::Bf16, DraftHead::Fp8, DraftHead::Fp8Groups] {
                    let both = set.clone().with_draft_head(Some(head), spec.vocab_size);
                    if means == Some(head) {
                        let alone = FormatSettings::default().with_draft_head(Some(head), spec.vocab_size);
                        assert_eq!(both, alone, "{raw:?} {head:?}");
                        let resolved = |s: &FormatSettings| StageFormats::resolve(&spec, s.vars());
                        assert_eq!(resolved(&set), resolved(&both.unwrap()), "{raw:?} {head:?}");
                    } else {
                        assert!(both.unwrap_err().contains("two formats"), "{raw:?} {head:?}");
                    }
                }
            }
            let unknown = FormatSettings { draft_head: Some("fp9".into()), ..FormatSettings::default() };
            assert!(unknown.with_draft_head(Some(DraftHead::Bf16), spec.vocab_size).unwrap_err().contains("fp9"));
            // Empty values count as not set, also in the mode's own setting.
            let empty = FormatVars {
                fp8: Some(""), full_fp8: Some(" "), moe_v2: Some(" "), mtp_moe_v2: Some(" "), dense: Some(""), mixers: Some(""), mixers_bf16: Some(" "), drafter_layers: Some(" "), target_head: Some(""), draft_head: Some(""), draft_full_fp8: Some(""),
                stage_balance: Some(""),
                ..Default::default()
            };
            assert_eq!(StageFormats::resolve(&spec, empty).unwrap(), StageFormats::BF16);
            assert_eq!(StageFormats::resolve(&spec, vars(Some("0"), None, None, None)).unwrap(), StageFormats::BF16);

            let mode = StageFormats::resolve(&spec, vars(Some("1"), None, None, None)).unwrap();
            assert!(mode.fp8_mode && !mode.full_fp8 && mode.v2_experts);
            assert_eq!([mode.dense, mode.recurrent_mixers, mode.attention_mixers, mode.moe_latent], [DensePrecision::Bf16; 4]);
            assert_eq!(mode.draft_head, DraftShortlistConfig::disabled());

            // The experts' own setting alone is the load of the earlier runs: nothing else moves.
            let experts = StageFormats::resolve(&spec, vars(None, Some("1"), None, None)).unwrap();
            assert_eq!(experts, StageFormats { v2_experts: true, ..StageFormats::BF16 });
        }
    }

    #[test]
    fn joined_bf16_is_automatic_for_exact_experts_only() {
        let exact = StageFormats::BF16;
        for drafting in [None, Some((1, 1))] {
            assert!(exact.bf16_join(None, true, drafting).unwrap());
            assert!(!exact.bf16_join(None, false, drafting).unwrap());
            assert!(!exact.bf16_join(Some("0"), true, drafting).unwrap());
            assert!(exact.bf16_join(Some("1"), false, drafting).unwrap());
            assert!(!StageFormats { v2_experts: true, ..exact }.bf16_join(None, true, drafting).unwrap());
        }
    }

    /// The loads with an FP8 part whose joined experts were compared, and those next to them that were not.
    fn mixed_loads(spec: &NemoChonkSpec) -> [Vec<StageFormats>; 2] {
        const FP8: Option<&str> = Some("fp8");
        let none = FormatVars::default();
        let recurrent = spec.blocks.iter().position(|b| matches!(b.mixer, MixerSpec::Gdp(_))).unwrap().to_string();
        let compared = [
            FormatVars { mtp_moe_v2: Some("1"), ..none },
            FormatVars { drafter_layers: FP8, ..none },
            FormatVars { target_head: FP8, ..none },
            FormatVars { attention: FP8, ..none },
            FormatVars { latent: FP8, ..none },
            FormatVars { dense: FP8, ..none },
            FormatVars { mixers: FP8, ..none },
            FormatVars { mtp_moe_v2: Some("1"), drafter_layers: FP8, target_head: FP8, ..none },
        ];
        let others = [
            FormatVars { attention: FP8, latent: FP8, ..none },
            FormatVars { dense: FP8, mixers: FP8, ..none },
            FormatVars { target_head: FP8, dense: FP8, ..none },
            FormatVars { mixers: FP8, mixers_bf16: Some(&recurrent), ..none },
            FormatVars { draft_head: Some("full-fp8"), ..none },
            FormatVars { draft_head: Some("groups"), ..none },
            FormatVars { fp8: Some("1"), moe_v2: Some("0"), ..none },
            FormatVars { full_fp8: Some("1"), moe_v2: Some("0"), ..none },
        ];
        let resolve = |vars: &[FormatVars]| vars.iter().map(|&v| StageFormats::resolve(spec, v).unwrap()).collect();
        [resolve(&compared), resolve(&others)]
    }

    /// An FP8 part leaves the file's experts joined only where the joined program was compared with it, and only
    /// in a measured load. 0 and 1 mean what they meant.
    #[test]
    fn file_experts_join_beside_the_fp8_parts_they_were_compared_with() {
        let [compared, others] = mixed_loads(&nano_spec_for_tests());
        for (all, joined) in [(compared, true), (others, false)] {
            for formats in all {
                assert!(!formats.exact_weights() && !formats.runs_bf16(), "{formats:?}");
                assert_eq!(formats.joins_beside_fp8(true), joined, "{formats:?}");
                assert!(!formats.joins_beside_fp8(false), "{formats:?}");
                for drafting in [None, Some((1, 1))] {
                    assert_eq!(formats.auto_join(true, drafting, true), Ok(joined), "{formats:?}");
                    assert_eq!(formats.auto_join(true, drafting, false), Ok(false), "{formats:?}");
                    assert_eq!(formats.auto_join(false, drafting, true), Ok(false), "{formats:?}");
                    // (the settings ask nothing new: as before for every load of mixed weights)
                    assert_eq!(formats.bf16_join(None, true, drafting), Ok(false), "{formats:?}");
                    assert_eq!(formats.bf16_join(Some("0"), true, drafting), Ok(false), "{formats:?}");
                    assert_eq!(formats.bf16_join(Some("1"), false, drafting), Ok(true), "{formats:?}");
                }
                assert!(formats.bf16_join(Some("1"), true, Some((4, 1))).is_err(), "{formats:?}");
            }
        }
        // Pure BF16 joins as before, measured or not. FP8 experts and packed weights beside an FP8 part never do.
        for measured in [false, true] {
            assert!(!StageFormats::BF16.joins_beside_fp8(measured));
            for drafting in [None, Some((1, 1))] {
                assert_eq!(StageFormats::BF16.auto_join(true, drafting, measured), Ok(true));
            }
            assert_eq!(StageFormats::BF16.auto_join(true, Some((1, 2)), measured), Ok(false));
            let packed = StageFormats { lbf16_head: true, lbf16_drafter: true, lbf16_trunk: true, ..StageFormats::BF16 };
            for never in [
                StageFormats { v2_experts: true, ..StageFormats::BF16 },
                packed,
                StageFormats { mtp_v2_experts: true, ..packed },
                StageFormats { target_head: DensePrecision::Fp8, ..packed },
            ] {
                assert!(!never.joins_beside_fp8(measured) && !never.auto_join(true, None, measured).unwrap(), "{never:?}");
            }
        }
    }

    /// The new join holds for Nano on one card with one slot, BF16 K/V and FP8 index keys, in the drafter too.
    #[test]
    fn only_the_measured_load_joins_beside_an_fp8_part() {
        use crate::engine::nemochonk::spec::tests::flash_spec_for_tests;
        const BF16: KvCacheFormat = KvCacheFormat::Bf16;
        const KV8: KvCacheFormat = KvCacheFormat::Fp8Group128F32Scale;
        const INDEX: IndexerCacheFormat = IndexerCacheFormat::Fp8Group128;
        let (nano, flash) = (nano_spec_for_tests(), flash_spec_for_tests());
        let usual = (BF16, INDEX);
        assert!(mixed_join_measured(&nano, 1, 1, usual, Some(usual)) && !mixed_join_measured(&nano, 1, 1, usual, None));
        for (cards, lanes) in [(1, 2), (1, 4), (2, 1), (4, 1), (0, 1), (1, 0)] {
            for drafter in [None, Some(usual)] {
                assert!(!mixed_join_measured(&nano, cards, lanes, usual, drafter), "{cards} {lanes}");
            }
        }
        for other in [(KV8, INDEX), (KvCacheFormat::Fp8Group128Ue8m0, INDEX), (BF16, IndexerCacheFormat::Bf16), (KV8, IndexerCacheFormat::Bf16)] {
            assert!(!mixed_join_measured(&nano, 1, 1, other, None), "{other:?}");
            assert!(!mixed_join_measured(&nano, 1, 1, other, Some(other)), "{other:?}");
            assert!(!mixed_join_measured(&nano, 1, 1, usual, Some(other)), "the drafter's {other:?}");
            assert!(!mixed_join_measured(&nano, 1, 1, other, Some(usual)), "{other:?}");
        }
        for (cards, lanes) in [(1, 1), (4, 1), (4, 4)] {
            assert!(!mixed_join_measured(&flash, cards, lanes, usual, None));
            assert!(!mixed_join_measured(&flash, cards, lanes, usual, Some(usual)));
        }
        let mut other = nano.clone();
        other.moe.expert_hidden_dim /= 2;
        assert!(!mixed_join_measured(&other, 1, 1, usual, Some(usual)));
    }

    #[test]
    fn joined_bf16_with_a_drafter_stays_on_one_card_and_one_lane() {
        let (exact, nano) = (StageFormats::BF16, nano_spec_for_tests());
        assert!(StageFormats::native_order_layout(&nano, 1, 1));
        for (cards, lanes) in [(1, 2), (1, 4), (2, 1), (4, 1), (4, 2)] {
            // Four cards can use the measured order. Automatic BF16 joining also requires one card at open.
            let native = StageFormats::native_order_layout(&nano, cards, lanes as u64);
            assert_eq!(native, cards == 4);
            let automatic = cards == 1 && native;
            assert!(!automatic && !exact.bf16_join(None, automatic, None).unwrap());
            assert!(!exact.bf16_join(None, true, Some((cards, lanes))).unwrap());
            assert!(!exact.bf16_join(Some("0"), true, Some((cards, lanes))).unwrap());
            let refused = exact.bf16_join(Some("1"), false, Some((cards, lanes))).unwrap_err();
            assert!(refused.contains("one card and one lane") && refused.contains("=0"), "{refused}");
        }
    }

    #[test]
    fn only_the_order_of_programs_depends_on_cards_and_lanes() {
        let flash = flash_spec_for_tests();
        for lanes in [1, 2, 3, 5, 8, 16] {
            assert!(StageFormats::native_order_layout(&flash, 4, lanes), "4 cards, {lanes} lanes");
        }
        assert!(!StageFormats::native_order_layout(&flash, 4, 0));
        assert!(!StageFormats::native_order_layout(&flash, 2, 4));
        assert!(!StageFormats::native_order_layout(&flash, 1, 2));
        let mut invalid = nano_spec_for_tests();
        assert!(StageFormats::native_order_layout(&invalid, 1, 1));
        invalid.moe.expert_hidden_dim = u64::MAX;
        assert!(!StageFormats::native_order_layout(&invalid, 1, 1));
    }

    #[test]
    fn alias_formats_round_trip_to_the_worker_without_mutating_other_loads() {
        use crate::engine::fp8_graph::WeightPrecision as P;
        use crate::engine::nemochonk::runtime::engine::admitted_formats;
        use crate::engine::EngineConfig;
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            let defaults = StageFormats::from_env(&spec).unwrap();
            for precision in [P::Bf16, P::HybridMoeFp8, P::Fp8, P::Bf16] {
                cfg.precision = precision;
                let (f, settings) = admitted_formats(&cfg, &spec).unwrap();
                assert_eq!(f.v2_experts, precision != P::Bf16);
                assert_eq!(f.dense == DensePrecision::Fp8, precision == P::Fp8);
                let sent = FormatSettings::from_fields(settings.fields().map(String::from));
                assert_eq!(StageFormats::resolve(&spec, sent.vars()).unwrap(), f);
                assert_eq!(StageFormats::from_env(&spec).unwrap(), defaults);
                assert_eq!(f.require_v2(0, 1, false).is_err(), f.v2_experts);
            }
            cfg.precision = P::Lbf16;
            assert!(admitted_formats(&cfg, &spec).is_err());
            cfg.precision = P::Bf16;
            let changes: [fn(&mut EngineConfig); 7] = [
                |c| c.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8Amax,
                |c| c.fp8_calibrate = true,
                |c| c.fp8_act = Some("scales".into()),
                |c| c.fp8_cache = Some("cache".into()),
                |c| c.kv_calibrate = true,
                |c| c.kv_scales = Some("scales".into()),
                |c| c.step.draft_fp8 = Some(true),
            ];
            for change in changes {
                let mut bad = cfg.clone();
                change(&mut bad);
                assert!(admitted_formats(&bad, &spec).is_err());
            }
        }
    }

    #[test]
    fn a_parts_own_setting_wins_over_the_mode() {
        let spec = flash_spec_for_tests();
        let vocab = spec.vocab_size as usize;
        let kept = StageFormats::resolve(&spec, vars(Some("1"), Some("0"), Some("bf16"), Some("0"))).unwrap();
        assert_eq!(kept, StageFormats { fp8_mode: true, ..StageFormats::BF16 });
        let grouped = StageFormats::resolve(&spec, vars(Some("1"), None, None, Some("groups"))).unwrap();
        assert!(grouped.draft_head.groups.is_some() && grouped.draft_head.resident_fp8_vocab == 0);
        let short = StageFormats::resolve(&spec, vars(Some("true"), None, None, Some("65536"))).unwrap();
        assert_eq!(short.draft_head.shortlist_vocab, 65_536);
        let dense = StageFormats::resolve(&spec, vars(None, None, Some("FP8"), None)).unwrap();
        assert_eq!(dense, StageFormats { dense: DensePrecision::Fp8, ..StageFormats::BF16 });
        let all = StageFormats::resolve(&spec, vars(Some("1"), None, Some("fp8"), Some("full-fp8"))).unwrap();
        assert!(all.v2_experts && all.dense == DensePrecision::Fp8 && all.draft_head.has_full_fp8(vocab));
        assert_eq!(
            all.describe(spec.vocab_size),
            "experts=fp8-v2 dense+shared=fp8 draft-head=fp8 recurrent=bf16 attention=bf16 latent=bf16 router=bf16 target-head=bf16 drafter-layers=bf16 drafter-experts=file"
        );
        assert!(StageFormats::BF16.describe(spec.vocab_size).starts_with("experts=file dense+shared=bf16 draft-head=bf16 "));
        assert!(short.describe(spec.vocab_size).contains("draft-head=fp8-shortlist-65536 "));
        assert!(grouped.describe(spec.vocab_size).contains("draft-head=fp8-groups "));
    }

    /// `--precision` is a word for a whole load: it runs as that word or it is refused, and
    /// without it (`auto`) the load is the one its settings ask for.
    #[test]
    fn a_word_of_precision_is_the_load_or_a_refusal() {
        use WeightPrecision as P;
        let spec = flash_spec_for_tests();
        let none = FormatSettings::default;
        let load = |p, s: FormatSettings| StageFormats::of_load(&spec, p, s).map(|(f, _)| f);
        // No word and `bf16` are the load nobody asked anything of.
        assert_eq!(load(P::Auto, none()), Ok(StageFormats::BF16));
        assert_eq!(load(P::Bf16, none()), Ok(StageFormats::BF16));
        assert_eq!(StageFormats::BF16.precision(), Some(P::Bf16));
        // The experts alone: the FP8 mode.
        let experts = load(P::HybridMoeFp8, none()).unwrap();
        assert_eq!(experts, StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), ..FormatVars::default() }).unwrap());
        assert_eq!(experts.precision(), Some(P::HybridMoeFp8));
        // `fp8`, and `fp8-all` as its other name: every part that has an FP8 form.
        let all = FormatVars { fp8: Some("1"), dense: Some("fp8"), mixers: Some("fp8"), ..FormatVars::default() };
        for word in [P::Fp8, P::Fp8All] {
            let fp8 = load(word, none()).unwrap();
            assert_eq!(fp8, StageFormats::resolve(&spec, all).unwrap());
            assert_eq!(fp8.precision(), Some(P::Fp8));
            assert!(fp8.v2_experts && fp8.dense == DensePrecision::Fp8 && fp8.recurrent_mixers == DensePrecision::Fp8 && !fp8.draft_head.has_fp8_head());
        }
        assert!(load(P::Lbf16, none()).unwrap_err().contains("lbf16"));

        // A part's own setting that stays inside the word is kept ...
        let set = |change: fn(&mut FormatSettings)| {
            let mut s = FormatSettings::default();
            change(&mut s);
            s
        };
        let kept = spec.blocks.iter().find(|b| matches!(b.mixer, MixerSpec::Gdp(_))).unwrap().block_idx;
        let mut some_bf16 = FormatSettings::default();
        some_bf16.mixers_bf16 = Some(kept.to_string());
        assert_eq!(load(P::Fp8, some_bf16).unwrap().recurrent_for(kept), DensePrecision::Bf16);
        assert_eq!(load(P::Bf16, set(|s| s.draft_head = Some("full-fp8".into()))).unwrap().precision(), Some(P::Bf16));
        assert_eq!(load(P::Fp8, set(|s| s.draft_head = Some("0".into()))).unwrap().draft_head, DraftShortlistConfig::disabled());
        assert_eq!(load(P::HybridMoeFp8, set(|s| s.moe_v2 = Some("1".into()))).unwrap().draft_head, DraftShortlistConfig::disabled());
        assert_eq!(load(P::Fp8, set(|s| s.stage_balance = Some("decode".into()))).unwrap().balance, StageBalance::Decode);
        // ... and one that contradicts the word refuses the load. Nothing is run in another format.
        for (word, change) in [
            (P::Bf16, (|s| s.fp8 = Some("1".into())) as fn(&mut FormatSettings)),
            (P::Bf16, |s| s.moe_v2 = Some("1".into())),
            (P::Bf16, |s| s.dense = Some("fp8".into())),
            (P::Bf16, |s| s.mixers = Some("fp8".into())),
            (P::Bf16, |s| s.full_fp8 = Some("1".into())),
            (P::HybridMoeFp8, |s| s.full_fp8 = Some("1".into())),
            (P::HybridMoeFp8, |s| s.fp8 = Some("0".into())),
            (P::HybridMoeFp8, |s| s.dense = Some("fp8".into())),
            (P::HybridMoeFp8, |s| s.mixers = Some("fp8".into())),
            (P::Fp8, |s| s.moe_v2 = Some("0".into())),
            (P::Fp8, |s| s.fp8 = Some("0".into())),
            (P::Fp8, |s| s.dense = Some("bf16".into())),
            (P::Fp8All, |s| s.mixers = Some("bf16".into())),
        ] {
            let err = load(word, set(change)).unwrap_err();
            assert!(err.contains(&format!("--precision {}", word.flag_name())) && err.contains("instead"), "{err}");
        }
        // The full preset is an `fp8` load too, with more of the model in FP8 than the word asks for.
        let full = load(P::Fp8, set(|s| s.full_fp8 = Some("1".into()))).unwrap();
        assert_eq!((full.precision(), full.attention_mixers, full.moe_latent), (Some(P::Fp8), DensePrecision::Fp8, DensePrecision::Fp8));
        // Attention and latent projections in FP8 are never called BF16.
        let hidden = |s: &mut FormatSettings| {
            s.full_fp8 = Some("1".into());
            (s.moe_v2, s.dense, s.mixers) = (Some("0".into()), Some("bf16".into()), Some("bf16".into()));
        };
        assert_eq!(load(P::Auto, set(hidden)).unwrap().precision(), None);
        assert!(load(P::Bf16, set(hidden)).is_err());
        // Without a word the settings alone decide, also a mix that no word names.
        let mix = load(P::Auto, set(|s| s.dense = Some("fp8".into()))).unwrap();
        assert_eq!((mix.dense, mix.precision()), (DensePrecision::Fp8, None));
        // A width the FP8 products do not take is refused under the word too.
        let mut odd = flash_spec_for_tests();
        odd.hidden_dim += 128;
        assert!(StageFormats::of_load(&odd, P::Fp8, none()).is_err());
        assert_eq!(StageFormats::of_load(&odd, P::Bf16, none()).unwrap().0, StageFormats::BF16);
    }

    /// Every option moves its own part of the load and no other, beside any `--precision`, and names a part
    /// against no variable.
    #[test]
    fn an_option_of_a_part_moves_that_part_alone() {
        let spec = flash_spec_for_tests();
        let named = |all: &[(&str, &str)]| {
            let mut o = NamedParts::default();
            for (option, word) in all {
                match *option {
                    "--lm-head" => o.target_head_fp8 = Some(*word == "fp8"),
                    "--draft-fp8" => o.draft_fp8 = Some(*word == "fp8"),
                    _ => o.parts.set(option, word).unwrap(),
                }
            }
            o
        };
        let load = |p, all: &[(&str, &str)]| {
            StageFormats::of_named(&spec, p, FormatSettings::default(), &named(all)).map(|(f, _)| f.parts(spec.vocab_size))
        };
        for (option, low, places) in [
            ("--experts", "file", 1), ("--dense", "bf16", 1), ("--recurrent", "bf16", 1), ("--attention", "bf16", 1),
            ("--latent", "bf16", 1), ("--draft-experts", "file", 1), ("--lm-head", "bf16", 1), ("--draft-fp8", "bf16", 1),
        ] {
            let (none, off, on) = (load(WeightPrecision::Auto, &[]).unwrap(), load(WeightPrecision::Auto, &[(option, low)]).unwrap(), load(WeightPrecision::Auto, &[(option, "fp8")]).unwrap());
            assert_eq!(none, off, "{option}: the default by its name");
            let moved: Vec<_> = none.iter().zip(&on).filter(|(a, b)| a != b).collect();
            assert_eq!(moved.len(), places, "{option}: {moved:?}");
        }
        // an option wins over the word for all of them
        let all = load(WeightPrecision::Fp8, &[]).unwrap();
        for (option, low) in [("--experts", "file"), ("--dense", "bf16"), ("--recurrent", "bf16")] {
            let but = load(WeightPrecision::Fp8, &[(option, low)]).unwrap();
            assert_eq!(all.iter().zip(&but).filter(|(a, b)| a != b).count(), 1, "{option}: {but:?}");
        }
        assert!(load(WeightPrecision::Auto, &[("--experts", "bf16")]).unwrap_err().contains("--experts file"));
        let env = FormatSettings { attention: Some("bf16".into()), ..FormatSettings::default() };
        assert!(env.with_options(&named(&[("--attention", "fp8")]), spec.vocab_size).unwrap_err().contains("two formats"));
        // (every spelling of a variable agrees with the option that means the same, and with no other)
        for (raw, fp8) in [("1", true), ("true", true), ("TRUE", true), ("0", false), ("false", false)] {
            for (word, same) in [("fp8", fp8), ("file", !fp8)] {
                let set = FormatSettings { moe_v2: Some(raw.into()), mtp_moe_v2: Some(raw.into()), ..FormatSettings::default() };
                let both = set.with_options(&named(&[("--experts", word), ("--draft-experts", word)]), spec.vocab_size);
                assert_eq!(both.is_ok(), same, "{raw} {word}: {both:?}");
            }
        }
        for (raw, word, same) in [("FP8", "fp8", true), ("BF16", "bf16", true), ("Fp8", "bf16", false)] {
            let set = FormatSettings { dense: Some(raw.into()), ..FormatSettings::default() };
            assert_eq!(set.with_options(&named(&[("--dense", word)]), spec.vocab_size).is_ok(), same, "{raw} {word}");
            let set = FormatSettings { target_head: Some(raw.into()), ..FormatSettings::default() };
            assert_eq!(set.with_options(&named(&[("--lm-head", word)]), spec.vocab_size).is_ok(), same, "{raw} {word}");
        }
    }

    /// Beside any `--precision`, a variable that says what an option says changes nothing, and one that says
    /// another format of that part is refused (#1350).
    #[test]
    fn a_variable_that_repeats_an_option_changes_nothing() {
        use WeightPrecision as P;
        let spec = flash_spec_for_tests();
        let set = |name: &str, value: &str| {
            FormatSettings::from_fields(FormatSettings::NAMES.map(|n| if n == name { value.to_owned() } else { String::new() }))
        };
        for (option, name, low, high) in [
            ("--experts", MOE_V2_ENV, "0", "1"), ("--draft-experts", MTP_MOE_V2_ENV, "0", "1"),
            ("--dense", DENSE_ENV, "bf16", "fp8"), ("--recurrent", MIXERS_ENV, "bf16", "fp8"),
            ("--attention", ATTENTION_ENV, "bf16", "fp8"), ("--latent", LATENT_ENV, "bf16", "fp8"),
            ("--lm-head", TARGET_HEAD_ENV, "bf16", "fp8"), ("--draft-fp8", DRAFTER_LAYERS_ENV, "bf16", "fp8"),
        ] {
            for fp8 in [false, true] {
                let mut named = NamedParts::default();
                match option {
                    "--lm-head" => named.target_head_fp8 = Some(fp8),
                    "--draft-fp8" => named.draft_fp8 = Some(fp8),
                    "--experts" | "--draft-experts" => named.parts.set(option, if fp8 { "fp8" } else { "file" }).unwrap(),
                    _ => named.parts.set(option, if fp8 { "fp8" } else { "bf16" }).unwrap(),
                }
                let (same, other) = if fp8 { (high, low) } else { (low, high) };
                for word in [P::Auto, P::Bf16, P::HybridMoeFp8, P::Fp8, P::Fp8All] {
                    let load = |s| StageFormats::of_named(&spec, word, s, &named);
                    let alone = load(FormatSettings::default());
                    assert!(alone.is_ok(), "{option} {fp8} {word:?}: {alone:?}");
                    assert_eq!(load(set(name, same)), alone, "{option} {fp8} {word:?}");
                    assert!(load(set(name, other)).unwrap_err().contains("two formats"), "{option} {fp8} {word:?}");
                }
            }
        }
        // a part nobody named is still held against the word for all of them
        let mut named = NamedParts::default();
        named.parts.set("--dense", "bf16").unwrap();
        assert!(StageFormats::of_named(&spec, P::Fp8, set(MIXERS_ENV, "bf16"), &named).unwrap_err().contains("--precision fp8"));
        assert!(StageFormats::of_named(&spec, P::Bf16, set(MOE_V2_ENV, "1"), &named).unwrap_err().contains("--precision bf16"));
        // a setting that needs FP8 in a part finds it in the option
        let recurrent = spec.blocks.iter().position(|b| matches!(b.mixer, MixerSpec::Gdp(_))).unwrap();
        let mut named = NamedParts::default();
        named.parts.set("--recurrent", "fp8").unwrap();
        let kept = StageFormats::of_named(&spec, P::Auto, set(MIXERS_BF16_ENV, &recurrent.to_string()), &named).unwrap().0;
        assert_eq!((kept.recurrent_mixers, kept.mixers_bf16), (DensePrecision::Fp8, 1 << recurrent));
    }

    /// The settings a worker gets are those its parent resolved from, field by field.
    #[test]
    fn the_settings_reach_a_worker_as_they_were() {
        let spec = flash_spec_for_tests();
        let kept = spec.blocks.iter().find(|b| matches!(b.mixer, MixerSpec::Gdp(_))).unwrap().block_idx.to_string();
        let mut asked = FormatSettings::default();
        asked.mixers_bf16 = Some(format!(" {kept} "));
        asked.stage_balance = Some("decode".into());
        let (formats, sent) = StageFormats::of_load(
            &spec,
            WeightPrecision::Fp8,
            FormatSettings::from_fields(asked.fields().map(String::from)),
        )
        .unwrap();
        assert_eq!(
            sent.fields(),
            ["1", "", "", "", "fp8", "fp8", kept.as_str(), "", "", "", "", "decode", "", "", "", "", "", ""]
        );
        let got = FormatSettings::from_fields(sent.fields().map(String::from));
        assert_eq!(got, sent);
        assert_eq!(StageFormats::resolve(&spec, got.vars()), Ok(formats));
        assert_eq!(FormatSettings::from_fields(Default::default()), FormatSettings::default());
        assert_eq!(FormatSettings::NAMES.len(), FormatSettings::default().fields().len());
        // The parts of the record are the line of the record.
        let line: Vec<String> = formats.parts(spec.vocab_size).iter().map(|(n, w)| format!("{n}={w}")).collect();
        assert_eq!(formats.describe(spec.vocab_size), format!("{} stages=decode", line.join(" ")));
        assert!(line.contains(&"recurrent=fp8-but-1-blocks".to_owned()) && line.contains(&"experts=fp8-v2".to_owned()));
    }

    #[test]
    fn a_setting_nobody_would_honour_is_refused() {
        let spec = flash_spec_for_tests();
        for bad in ["yes", "2", "fp8", "on"] {
            assert!(StageFormats::resolve(&spec, vars(Some(bad), None, None, None)).unwrap_err().contains(FP8_MODE_ENV), "{bad}");
            assert!(StageFormats::resolve(&spec, vars(None, Some(bad), None, None)).unwrap_err().contains(MOE_V2_ENV), "{bad}");
            assert!(StageFormats::resolve(&spec, FormatVars { full_fp8: Some(bad), ..FormatVars::default() }).unwrap_err().contains(FULL_FP8_ENV), "{bad}");
        }
        for bad in ["1", "fp8_143", "int8"] {
            assert!(StageFormats::resolve(&spec, vars(None, None, Some(bad), None)).unwrap_err().contains(DENSE_ENV), "{bad}");
            assert!(
                StageFormats::resolve(&spec, FormatVars { drafter_layers: Some(bad), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(DRAFTER_LAYERS_ENV),
                "{bad}"
            );
            assert!(
                StageFormats::resolve(&spec, FormatVars { target_head: Some(bad), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(TARGET_HEAD_ENV),
                "{bad}"
            );
        }
        assert!(StageFormats::resolve(&spec, vars(Some("1"), None, None, Some("12345"))).is_err());
        // The rule of the cut: four names, the usual one without a setting.
        let cut = |raw| {
            StageFormats::resolve(
                &spec,
                FormatVars {
                    stage_balance: raw,
                    ..FormatVars::default()
                },
            )
            .map(|f| f.balance)
        };
        assert_eq!(
            (cut(None), cut(Some(" ")), cut(Some("blocks"))),
            (
                Ok(StageBalance::Blocks),
                Ok(StageBalance::Blocks),
                Ok(StageBalance::Blocks)
            )
        );
        assert_eq!(
            (cut(Some("decode")), cut(Some("Decode-K0"))),
            (Ok(StageBalance::Decode), Ok(StageBalance::DecodeK0))
        );
        assert_eq!(cut(Some("reads")), Ok(StageBalance::Reads));
        for vars in [
            FormatVars {
                stage_balance: Some("reads"),
                fp8: Some("1"),
                ..Default::default()
            },
            FormatVars {
                stage_balance: Some("reads"),
                lbf16_head: Some("1"),
                ..Default::default()
            },
        ] {
            assert!(StageFormats::resolve(&spec, vars).is_err());
        }
        assert!(StageFormats::BF16.check_exact(3072).is_err());
        // (a load with FP8 products keeps wide tiles of its own; only the read cut asks for the checked path)
        let v2 = StageFormats { v2_experts: true, ..StageFormats::BF16 };
        assert!(v2.check_exact(2048).is_ok() && !v2.checked_tiles(2048));
        assert!(StageFormats { balance: StageBalance::Reads, ..v2 }.check_exact(2048).is_err());
        // The wide tiles were measured with V2 experts beside BF16 mixers and BF16 K/V, and nowhere else.
        let load = MeasuredLoad { max_ctx: 262_144, checkpoints: false };
        assert!(v2.wide_tiles_measured(true, load) && !v2.wide_tiles_measured(false, load) && !StageFormats::BF16.wide_tiles_measured(true, load));
        // A longer context than the longest measured one, or checkpoint saves: as before.
        assert!(v2.wide_tiles_measured(true, MeasuredLoad { max_ctx: 8_192, ..load }));
        assert!(!v2.wide_tiles_measured(true, MeasuredLoad { max_ctx: 262_145, ..load }));
        assert!(!v2.wide_tiles_measured(true, MeasuredLoad { max_ctx: 1_048_576, ..load }));
        assert!(!v2.wide_tiles_measured(true, MeasuredLoad { checkpoints: true, ..load }));
        for other in [
            StageFormats { recurrent_mixers: DensePrecision::Fp8, ..v2 },
            StageFormats { attention_mixers: DensePrecision::Fp8, ..v2 },
            StageFormats { lbf16_trunk: true, ..v2 },
            StageFormats { balance: StageBalance::Reads, ..v2 },
        ] {
            assert!(!other.wide_tiles_measured(true, load));
        }
        assert_eq!((cut(Some("default")), cut(Some("FullFp8"))), (Ok(StageBalance::Blocks), Ok(StageBalance::FullFp8)));
        for bad in ["1", "0", "fp8", "bf16", "full-fp8", "auto"] {
            assert!(cut(Some(bad)).unwrap_err().contains(STAGE_BALANCE_ENV), "{bad}");
        }
        let decode = StageFormats { balance: StageBalance::Decode, ..StageFormats::BF16 };
        assert_eq!(decode.describe(spec.vocab_size), format!("{} stages=decode", StageFormats::BF16.describe(spec.vocab_size)));

        // A width the FP8 products do not take is refused, never run in BF16 instead.
        let mut odd = flash_spec_for_tests();
        odd.hidden_dim += 128;
        assert!(StageFormats::resolve(&odd, vars(None, None, Some("fp8"), None)).unwrap_err().contains("divisible by 256"));
        assert_eq!(StageFormats::resolve(&odd, vars(None, None, Some("bf16"), None)).unwrap(), StageFormats::BF16);
        // The same for the drafter's head.
        let mut ragged = flash_spec_for_tests();
        ragged.vocab_size += 1;
        assert!(StageFormats::resolve(&ragged, vars(Some("1"), None, None, Some("full-fp8"))).is_err());
        assert!(StageFormats::resolve(&ragged, vars(Some("1"), None, None, Some("0"))).unwrap().draft_head == DraftShortlistConfig::disabled());
    }

    #[test]
    fn compact_v2_is_asked_for_by_name_and_never_beside_another_cut() {
        let spec = flash_spec_for_tests();
        let of = |vars: FormatVars<'_>| StageFormats::resolve(&spec, vars);
        for (word, mode) in [("1", compact::Mode::Capacity), ("speed", compact::Mode::Speed), ("decode-speed", compact::Mode::DecodeSpeed)] {
            // (it lays out FP8 experts and asks for none)
            let err = of(FormatVars { v2_compact: Some(word), ..FormatVars::default() }).unwrap_err();
            assert!(err.contains(compact::ENV) && err.contains("--precision hybrid-moe-fp8"), "{err}");
            let got = of(FormatVars { v2_compact: Some(word), moe_v2: Some("1"), ..FormatVars::default() }).unwrap();
            assert_eq!(got, StageFormats { v2_experts: true, v2_compact: mode, ..StageFormats::BF16 });
            assert!(got.describe(spec.vocab_size).contains(" v2-hbm="));
            assert!(got.require_v2(0, 1, false).unwrap_err().starts_with(MOE_V2_ENV));
            for clash in [
                FormatVars { moe_v2: Some("0"), ..FormatVars::default() },
                FormatVars { stage_balance: Some("decode"), moe_v2: Some("1"), ..FormatVars::default() },
                FormatVars { lbf16_trunk: Some("1"), ..FormatVars::default() },
            ] {
                assert!(of(FormatVars { v2_compact: Some(word), ..clash }).is_err());
            }
        }
        for off in [None, Some(""), Some("0")] {
            assert_eq!(of(FormatVars { v2_compact: off, ..FormatVars::default() }), Ok(StageFormats::BF16));
        }
        assert!(of(FormatVars { v2_compact: Some("2"), ..FormatVars::default() }).unwrap_err().contains(compact::ENV));
        // A word for a load without V2 experts refuses it.
        let settings = FormatSettings { v2_compact: Some("1".into()), ..FormatSettings::default() };
        assert!(StageFormats::of_load(&spec, WeightPrecision::Bf16, settings).is_err());
    }

    #[test]
    fn asked_v2_experts_are_run_or_the_stage_is_refused() {
        let spec = flash_spec_for_tests();
        let mode = StageFormats::resolve(&spec, vars(Some("1"), None, None, None)).unwrap();
        let own = StageFormats::resolve(&spec, vars(None, Some("1"), None, None)).unwrap();
        assert!(mode.require_v2(2, 10, true).is_ok() && own.require_v2(2, 10, true).is_ok());
        assert!(mode.require_v2(2, 10, false).unwrap_err().starts_with("GAUDIUM_NEMO_FP8=1: stage 2 "));
        assert!(own.require_v2(0, 9, false).unwrap_err().starts_with("GAUDIUM_NEMO_MOE_V2=1: stage 0 "));
        // A stage without expert blocks has nothing to run in V2, and a BF16 load asks for none.
        assert!(mode.require_v2(1, 0, false).is_ok());
        assert!(StageFormats::BF16.require_v2(1, 10, false).is_ok());
    }
    #[test]
    fn fp8_mixers_are_asked_for_by_name_and_a_block_may_stay_bf16() {
        let spec = flash_spec_for_tests();
        fn of(spec: &NemoChonkSpec, mixers: Option<&str>, mixers_bf16: Option<&str>) -> Result<StageFormats, String> {
            StageFormats::resolve(spec, FormatVars { mixers, mixers_bf16, ..FormatVars::default() })
        }
        let of = |mixers, mixers_bf16| of(&spec, mixers, mixers_bf16);
        let recurrent: Vec<usize> = spec.blocks.iter().filter(|b| matches!(b.mixer, MixerSpec::Gdp(_))).map(|b| b.block_idx).collect();
        let other: Vec<usize> = spec.blocks.iter().filter(|b| !matches!(b.mixer, MixerSpec::Gdp(_))).map(|b| b.block_idx).collect();
        assert_eq!((recurrent.len(), other.len()), (40, 12));
        // Not part of the FP8 mode: the mode alone leaves every mixer BF16.
        let mode = StageFormats::resolve(&spec, FormatVars { fp8: Some("1"), ..FormatVars::default() }).unwrap();
        assert!(spec.blocks.iter().all(|b| mode.recurrent_for(b.block_idx) == DensePrecision::Bf16));
        let all = of(Some("fp8"), None).unwrap();
        assert!(recurrent.iter().all(|&b| all.recurrent_for(b) == DensePrecision::Fp8));
        assert!(all.describe(spec.vocab_size).contains("recurrent=fp8 attention=bf16"));
        assert_eq!(StageFormats { recurrent_mixers: DensePrecision::Bf16, ..all }, StageFormats::BF16);
        // Blocks kept in BF16, by number.
        let list = format!("{}, {}", recurrent[0], recurrent[39]);
        let some = of(Some("fp8"), Some(&list)).unwrap();
        for &b in &recurrent {
            let kept = b == recurrent[0] || b == recurrent[39];
            assert_eq!(some.recurrent_for(b) == DensePrecision::Bf16, kept, "block {b}");
        }
        assert!(some.describe(spec.vocab_size).contains("recurrent=fp8-but-2-blocks "));
        // Refused: a list nobody would honour, a block without such a mixer, a list of them all.
        assert!(of(None, Some(&list)).unwrap_err().contains("needs GAUDIUM_NEMO_MIXERS=fp8"));
        assert!(of(Some("bf16"), Some(&list)).is_err());
        let attention = other[0].to_string();
        assert!(of(Some("fp8"), Some(&attention)).unwrap_err().contains("no recurrent mixer"));
        assert!(of(Some("fp8"), Some("1000")).is_err());
        assert!(of(Some("fp8"), Some("x")).unwrap_err().contains("no block number"));
        assert!(of(Some("half"), None).unwrap_err().starts_with("GAUDIUM_NEMO_MIXERS is bf16 or fp8"));
        let every = recurrent.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(",");
        assert!(of(Some("fp8"), Some(&every)).unwrap_err().contains("leaves no recurrent mixer"));
        // A width the FP8 kernels cannot take is refused with the load, not found on the card.
        let mut odd = spec.clone();
        odd.dim += 128;
        assert!(StageFormats::resolve(&odd, FormatVars { mixers: Some("fp8"), ..FormatVars::default() }).is_err());
    }

    #[test]
    fn full_fp8_moves_every_large_product_of_the_blocks_and_a_parts_own_setting_wins() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            let vocab = spec.vocab_size as usize;
            let of = |vars: FormatVars<'_>| StageFormats::resolve(&spec, FormatVars { full_fp8: Some("1"), ..vars });
            assert_eq!(of(FormatVars::default()).unwrap().draft_head, DraftShortlistConfig::disabled());
            let full = of(FormatVars { draft_head: Some("full-fp8"), ..FormatVars::default() }).unwrap();
            assert!(full.full_fp8 && !full.fp8_mode && full.v2_experts && full.draft_head.has_full_fp8(vocab));
            assert_eq!([full.dense, full.recurrent_mixers, full.attention_mixers, full.moe_latent], [DensePrecision::Fp8; 4]);
            assert_eq!(full.mixers_bf16, 0);
            assert_eq!(
                full.describe(spec.vocab_size),
                "experts=fp8-v2 dense+shared=fp8 draft-head=fp8 recurrent=fp8 attention=fp8 latent=fp8 router=bf16 target-head=bf16 drafter-layers=bf16 drafter-experts=file"
            );
            // A part's own setting wins.
            let own = of(FormatVars { moe_v2: Some("0"), dense: Some("bf16"), mixers: Some("bf16"), draft_head: Some("0"), ..FormatVars::default() }).unwrap();
            assert_eq!(own, StageFormats { full_fp8: true, attention_mixers: DensePrecision::Fp8, moe_latent: DensePrecision::Fp8, ..StageFormats::BF16 });

            // Blocks kept in BF16, of either kind.
            let kind = |gdp: bool| spec.blocks.iter().filter(move |b| matches!(b.mixer, MixerSpec::Gdp(_)) == gdp).map(|b| b.block_idx);
            let (r, a) = (kind(true).next().unwrap(), kind(false).last().unwrap());
            let some = of(FormatVars { mixers_bf16: Some(&format!("{r}, {a}")), ..FormatVars::default() }).unwrap();
            assert!(kind(true).all(|b| (some.recurrent_for(b) == DensePrecision::Bf16) == (b == r)));
            assert!(kind(false).all(|b| (some.attention_for(b) == DensePrecision::Bf16) == (b == a)));
            assert!(some.describe(spec.vocab_size).contains(" recurrent=fp8-but-2-blocks attention=fp8-but-2-blocks "));
            assert!(some.require_v2(1, 5, false).unwrap_err().starts_with("GAUDIUM_NEMO_FULL_FP8=1: stage 1 "));
            // ... but none whose mixer is BF16 already, and not all of them.
            let bf16_recurrent = FormatVars { mixers: Some("bf16"), mixers_bf16: Some(&r.to_string()), ..FormatVars::default() };
            assert!(of(bf16_recurrent).unwrap_err().contains("has no FP8 mixer"));
            for bad in ["abc", "0,,2", "128", "-1", &spec.blocks.len().to_string()] {
                assert!(of(FormatVars { mixers_bf16: Some(bad), ..FormatVars::default() }).unwrap_err().contains(MIXERS_BF16_ENV), "{bad}");
            }
            let every = (0..spec.blocks.len()).map(|b| b.to_string()).collect::<Vec<_>>().join(",");
            assert!(of(FormatVars { mixers_bf16: Some(&every), ..FormatVars::default() }).unwrap_err().contains("leaves no mixer in FP8"));
        }
        let mut odd = flash_spec_for_tests();
        odd.dim += 128;
        assert!(StageFormats::resolve(&odd, FormatVars { full_fp8: Some("1"), ..FormatVars::default() }).is_err());
    }

    #[test]
    fn stage3_target_head_and_drafter_layers_are_opt_in_and_fail_closed_on_odd_widths() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            // Explicit opt-in works standalone and combined with `GAUDIUM_NEMO_FULL_FP8=1`.
            let dl_only = StageFormats::resolve(
                &spec,
                FormatVars { drafter_layers: Some("fp8"), ..FormatVars::default() },
            )
            .unwrap();
            assert_eq!(
                dl_only,
                StageFormats { drafter_layers: DensePrecision::Fp8, ..StageFormats::BF16 }
            );
            assert!(dl_only.describe(spec.vocab_size).ends_with("target-head=bf16 drafter-layers=fp8 drafter-experts=file"));

            let th_only = StageFormats::resolve(
                &spec,
                FormatVars { target_head: Some("FP8"), ..FormatVars::default() },
            )
            .unwrap();
            assert_eq!(
                th_only,
                StageFormats { target_head: DensePrecision::Fp8, ..StageFormats::BF16 }
            );
            assert!(th_only.describe(spec.vocab_size).ends_with("target-head=fp8 drafter-layers=bf16 drafter-experts=file"));

            // Precedence: FULL_FP8=1 alone keeps both BF16; explicit settings turn either/both on or off.
            let full_all = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("full-fp8"),
                    drafter_layers: Some("fp8"),
                    target_head: Some("fp8"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            assert_eq!(full_all.drafter_layers, DensePrecision::Fp8);
            assert_eq!(full_all.target_head, DensePrecision::Fp8);
            assert_eq!(
                full_all.describe(spec.vocab_size),
                "experts=fp8-v2 dense+shared=fp8 draft-head=fp8 recurrent=fp8 attention=fp8 latent=fp8 router=bf16 target-head=fp8 drafter-layers=fp8 drafter-experts=file"
            );

            // Fail-closed width checks for incompatible target_head / drafter_layers geometries.
            let mut odd_vocab = spec.clone();
            odd_vocab.vocab_size += 64;
            assert!(
                StageFormats::resolve(
                    &odd_vocab,
                    FormatVars { target_head: Some("fp8"), ..FormatVars::default() }
                )
                .is_err()
            );
            let mut odd_dim = spec.clone();
            odd_dim.dim += 128;
            assert!(
                StageFormats::resolve(
                    &odd_dim,
                    FormatVars { drafter_layers: Some("fp8"), ..FormatVars::default() }
                )
                .is_err()
            );
            assert!(
                StageFormats::resolve(
                    &odd_dim,
                    FormatVars { target_head: Some("fp8"), ..FormatVars::default() }
                )
                .is_err()
            );
        }
    }

    #[test]
    fn mtp_moe_v2_is_opt_in_and_fails_closed_on_invalid_or_non_moe_specs() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            // Default OFF across BF16, FP8, FULL_FP8, MOE_V2, and DRAFTER_LAYERS=fp8.
            for preset in [
                FormatVars::default(),
                FormatVars { fp8: Some("1"), ..FormatVars::default() },
                FormatVars { full_fp8: Some("1"), ..FormatVars::default() },
                FormatVars { moe_v2: Some("1"), ..FormatVars::default() },
                FormatVars { drafter_layers: Some("fp8"), ..FormatVars::default() },
                FormatVars { mtp_moe_v2: Some("0"), ..FormatVars::default() },
                FormatVars { mtp_moe_v2: Some("false"), ..FormatVars::default() },
            ] {
                let f = StageFormats::resolve(&spec, preset).unwrap();
                assert!(!f.mtp_v2_experts);
                assert!(f.describe(spec.vocab_size).ends_with(" drafter-experts=file"));
            }

            // Explicit opt-in works standalone and combined with full_fp8 + drafter_layers + target_head.
            let solo = StageFormats::resolve(
                &spec,
                FormatVars { mtp_moe_v2: Some("1"), ..FormatVars::default() },
            )
            .unwrap();
            assert_eq!(solo, StageFormats { mtp_v2_experts: true, ..StageFormats::BF16 });
            assert!(solo.describe(spec.vocab_size).ends_with("drafter-layers=bf16 drafter-experts=fp8-v2"));

            let combo = StageFormats::resolve(
                &spec,
                FormatVars {
                    full_fp8: Some("1"),
                    draft_head: Some("full-fp8"),
                    drafter_layers: Some("fp8"),
                    target_head: Some("fp8"),
                    mtp_moe_v2: Some("true"),
                    ..FormatVars::default()
                },
            )
            .unwrap();
            assert!(combo.mtp_v2_experts && combo.v2_experts && combo.full_fp8);
            assert_eq!(
                combo.describe(spec.vocab_size),
                "experts=fp8-v2 dense+shared=fp8 draft-head=fp8 recurrent=fp8 attention=fp8 latent=fp8 router=bf16 target-head=fp8 drafter-layers=fp8 drafter-experts=fp8-v2"
            );

            // Fail-closed on invalid switch values.
            for bad in ["yes", "2", "fp8", "on"] {
                let err = StageFormats::resolve(
                    &spec,
                    FormatVars { mtp_moe_v2: Some(bad), ..FormatVars::default() },
                )
                .unwrap_err();
                assert!(err.contains(MTP_MOE_V2_ENV), "{bad}: {err}");
            }

            // Fail-closed when checkpoint lacks MTP MoE or has non-V2-aligned geometry.
            let mut no_mtp = spec.clone();
            no_mtp.mtp = None;
            assert!(
                StageFormats::resolve(&no_mtp, FormatVars { mtp_moe_v2: Some("1"), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(MTP_MOE_V2_ENV)
            );
            let mut non_moe = spec.clone();
            non_moe.mtp.as_mut().unwrap().is_moe = false;
            assert!(
                StageFormats::resolve(&non_moe, FormatVars { mtp_moe_v2: Some("1"), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(MTP_MOE_V2_ENV)
            );
            let mut no_weights = spec.clone();
            no_weights.mtp_weights = None;
            assert!(
                StageFormats::resolve(&no_weights, FormatVars { mtp_moe_v2: Some("1"), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(MTP_MOE_V2_ENV)
            );
            let mut odd_exp = spec.clone();
            odd_exp.moe.expert_hidden_dim += 128;
            assert!(
                StageFormats::resolve(&odd_exp, FormatVars { mtp_moe_v2: Some("1"), ..FormatVars::default() })
                    .unwrap_err()
                    .contains(MTP_MOE_V2_ENV)
            );
        }
    }
}

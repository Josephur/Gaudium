//! Formats and bytes of what a lane keeps from step to step: recurrent state and caches.

use super::{cadd, checked_product, cmul, NemoChonkSpec, SpecError, FP8_CACHE_GROUP_SIZE};
use super::block::MixerSpec;
use super::tensor::TensorDtype;

/// Storage format of a Sparse MQA layer's key/value cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvCacheFormat {
    /// Unquantized BF16 `[K (head_dim), V (head_dim)]`: `2 * n_kv_heads * head_dim * 2` B/tok
    /// (1,024 B/tok for `n_kv_heads=1, head_dim=256`).
    Bf16,
    /// FP8 E4M3 K and V with one FP32 power-of-two scale per 128 values (matching the published
    /// `fp8_ds_mla` layout): `2 * n_kv_heads * (head_dim + (head_dim / 128) * 4)` B/tok
    /// (528 B/tok for `n_kv_heads=1, head_dim=256`).
    Fp8Group128F32Scale,
    /// FP8 E4M3 K and V with one compact UE8M0 byte per 128 values:
    /// `2 * n_kv_heads * (head_dim + head_dim / 128)` B/tok (516 B/tok).
    Fp8Group128Ue8m0,
}

impl KvCacheFormat {
    /// Short CLI/logging label for this KV cache storage format.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8Group128F32Scale => "fp8",
            Self::Fp8Group128Ue8m0 => "fp8-ue8m0",
        }
    }

    /// Exact bytes stored per cached token for one Sparse MQA layer.
    // TODO(rusty-bends-overhaul): prove kv_bytes_per_token matches SparseMQA cache stride and
    // is divisible by 4 for all valid (n_kv_heads, head_dim) with head_dim % 128 == 0.
    pub fn bytes_per_token(self, n_kv_heads: u64, head_dim: u64) -> Result<u64, SpecError> {
        let kv_width = cmul(2, cmul(n_kv_heads, head_dim, "kv_heads*head_dim")?, "2*kv")?;
        match self {
            Self::Bf16 => cmul(kv_width, 2, "bf16 kv bytes/tok"),
            Self::Fp8Group128F32Scale => {
                if head_dim % FP8_CACHE_GROUP_SIZE != 0 {
                    return Err(SpecError(format!(
                        "FP8 group-128 KV cache requires head_dim ({head_dim}) divisible by {FP8_CACHE_GROUP_SIZE}"
                    )));
                }
                let groups = kv_width / FP8_CACHE_GROUP_SIZE;
                let scale_bytes = cmul(groups, 4, "fp8 kv f32 scales/tok")?;
                cadd(kv_width, scale_bytes, "fp8 kv f32 bytes/tok")
            }
            Self::Fp8Group128Ue8m0 => {
                if head_dim % FP8_CACHE_GROUP_SIZE != 0 {
                    return Err(SpecError(format!(
                        "FP8 group-128 KV cache requires head_dim ({head_dim}) divisible by {FP8_CACHE_GROUP_SIZE}"
                    )));
                }
                let groups = kv_width / FP8_CACHE_GROUP_SIZE;
                cadd(kv_width, groups, "fp8 kv ue8m0 bytes/tok")
            }
        }
    }
}

/// Storage format of a DSA lightning indexer's single-head key cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexerCacheFormat {
    /// Unquantized BF16: `head_dim * 2` B/tok (256 B/tok for `head_dim=128`).
    Bf16,
    /// FP8 E4M3 with one 4-byte scale slot per 128 elements:
    /// `head_dim + (head_dim / 128) * 4` B/tok (132 B/tok for `head_dim=128`).
    Fp8Group128,
}

impl IndexerCacheFormat {
    /// Short CLI/logging label for this indexer key cache storage format.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8Group128 => "fp8",
        }
    }

    /// Exact bytes stored per cached token for one indexer key cache.
    // TODO(rusty-bends-overhaul): prove indexer_bytes_per_token matches indexer cache stride.
    pub fn bytes_per_token(self, index_head_dim: u64) -> Result<u64, SpecError> {
        match self {
            Self::Bf16 => cmul(index_head_dim, 2, "bf16 indexer bytes/tok"),
            Self::Fp8Group128 => {
                if index_head_dim % FP8_CACHE_GROUP_SIZE != 0 {
                    return Err(SpecError(format!(
                        "FP8 indexer cache requires index_head_dim ({index_head_dim}) divisible by {FP8_CACHE_GROUP_SIZE}"
                    )));
                }
                let groups = index_head_dim / FP8_CACHE_GROUP_SIZE;
                let scale_bytes = cmul(groups, 4, "fp8 indexer scales/tok")?;
                cadd(index_head_dim, scale_bytes, "fp8 indexer bytes/tok")
            }
        }
    }
}

/// Options governing per-block and total state memory budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatePlanOpts {
    /// Maximum cached sequence positions per lane (up to `max_position_embeddings`).
    pub context_len: u64,
    /// Number of concurrent serving lanes (`>= 1`).
    pub lanes: u64,
    /// Extra causal-convolution rollback slots per lane for speculative verification (0 when K=0).
    pub spec_extra_conv_slots: u64,
    /// Extra GDP recurrent-state snapshot slots per lane for speculative verification (0 when K=0).
    pub spec_extra_recurrent_slots: u64,
    pub kv_format: KvCacheFormat,
    pub indexer_format: IndexerCacheFormat,
    pub mtp_kv_format: KvCacheFormat,
    pub mtp_indexer_format: IndexerCacheFormat,
    pub recurrent_dtype: TensorDtype,
    pub conv_dtype: TensorDtype,
    pub include_mtp: bool,
}

impl StatePlanOpts {
    /// Applies explicit attention K/V and/or indexer key format overrides consistently to both
    /// trunk Sparse MQA blocks and built-in MTP layers (`None` preserves the checkpoint defaults
    /// from [`NemoChonkSpec::default_state_opts`]: exact BF16 attention K/V + FP8 indexer keys).
    // TODO(rusty-bends-overhaul): prove trunk and MTP cache formats agree across PlacementRequest,
    // StageArenaPlan, LaneStatePlan, and DsaGeometry for every explicit override while keeping
    // None/BF16 defaults untouched.
    pub const fn with_cache_formats(
        mut self,
        kv_format: Option<KvCacheFormat>,
        indexer_format: Option<IndexerCacheFormat>,
    ) -> Self {
        if let Some(kv) = kv_format {
            self.kv_format = kv;
            self.mtp_kv_format = kv;
        }
        if let Some(idx) = indexer_format {
            self.indexer_format = idx;
            self.mtp_indexer_format = idx;
        }
        self
    }
}

/// Mutable state bytes required by one trunk block or one MTP layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockStateBytes {
    /// GDP recurrent state `[n_v_heads, v_head_dim, qk_head_dim]` (times `1 + spec_extra_recurrent_slots`) per lane.
    pub recurrent_bytes_per_lane: u64,
    /// GDP causal convolution state `[conv_dim, conv_kernel_size - 1 + spec_extra_conv_slots]` per lane.
    pub conv_bytes_per_lane: u64,
    /// Sparse MQA KV cache bytes per single token (0 for GDP blocks).
    pub kv_bytes_per_token: u64,
    /// Sparse MQA KV cache bytes per lane for `context_len` tokens.
    pub kv_bytes_per_lane: u64,
    /// DSA indexer key cache bytes per single token (0 when block has no indexer).
    pub indexer_bytes_per_token: u64,
    /// DSA indexer key cache bytes per lane for `context_len` tokens.
    pub indexer_bytes_per_lane: u64,
}

impl BlockStateBytes {
    pub fn total_bytes_per_lane(&self) -> Result<u64, SpecError> {
        let g = cadd(
            self.recurrent_bytes_per_lane,
            self.conv_bytes_per_lane,
            "block gdp state bytes/lane",
        )?;
        let a = cadd(
            self.kv_bytes_per_lane,
            self.indexer_bytes_per_lane,
            "block attn state bytes/lane",
        )?;
        cadd(g, a, "block total state bytes/lane")
    }

    pub fn total_bytes(&self, lanes: u64) -> Result<u64, SpecError> {
        cmul(self.total_bytes_per_lane()?, lanes, "block state bytes all lanes")
    }
}

/// Aggregate mutable state bytes across all trunk blocks, MTP layers, and lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStateBytes {
    pub lanes: u64,
    pub context_len: u64,
    pub per_block: Vec<BlockStateBytes>,
    pub mtp_per_layer: Vec<BlockStateBytes>,
    pub trunk_recurrent_total: u64,
    pub trunk_conv_total: u64,
    pub trunk_kv_total: u64,
    pub trunk_indexer_total: u64,
    pub mtp_kv_total: u64,
    pub mtp_indexer_total: u64,
    pub grand_total: u64,
}

impl NemoChonkSpec {
    /// Inter-card activation transfer bytes for `tokens` tokens crossing a pipeline border
    /// (`tokens * num_residuals * dim * dtype.elem_bytes()`).
    pub fn residual_border_bytes(
        &self,
        tokens: u64,
        dtype: TensorDtype,
    ) -> Result<u64, SpecError> {
        let per_tok = self.wide_residual.stream_bytes_per_token(self.dim, dtype)?;
        cmul(tokens, per_tok, "residual border transfer bytes")
    }

    /// Default state budgeting options: BF16 attention K/V + FP8 search (indexer) keys when
    /// enabled in `params.json` (both remain selectable via [`StatePlanOpts`]).
    pub fn default_state_opts(&self, context_len: u64, lanes: u64) -> StatePlanOpts {
        let kv_format = KvCacheFormat::Bf16;
        let indexer_format = if self.dsa.fp8_indexer {
            IndexerCacheFormat::Fp8Group128
        } else {
            IndexerCacheFormat::Bf16
        };
        let (mtp_kv_format, mtp_indexer_format) = match &self.mtp {
            Some(m) => (
                KvCacheFormat::Bf16,
                if m.dsa.fp8_indexer {
                    IndexerCacheFormat::Fp8Group128
                } else {
                    IndexerCacheFormat::Bf16
                },
            ),
            None => (KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128),
        };
        StatePlanOpts {
            context_len,
            lanes,
            spec_extra_conv_slots: 0,
            spec_extra_recurrent_slots: 0,
            kv_format,
            indexer_format,
            mtp_kv_format,
            mtp_indexer_format,
            recurrent_dtype: TensorDtype::F32,
            conv_dtype: TensorDtype::Bf16,
            include_mtp: self.mtp.is_some(),
        }
    }

    /// Computes exact mutable state byte requirements for one trunk block under `opts`.
    // TODO(rusty-bends-overhaul): prove block_state_bytes covers every byte touched by GDP
    // conv/recurrence and SparseMQA KV/indexer caches across `lanes` and `context_len`.
    pub fn block_state_bytes(
        &self,
        block_idx: usize,
        opts: StatePlanOpts,
    ) -> Result<BlockStateBytes, SpecError> {
        if opts.lanes == 0 {
            return Err(SpecError("state plan requires lanes >= 1".into()));
        }
        if opts.context_len > self.max_position_embeddings {
            return Err(SpecError(format!(
                "requested context_len {} exceeds max_position_embeddings {}",
                opts.context_len, self.max_position_embeddings
            )));
        }
        let block = self.blocks.get(block_idx).ok_or_else(|| {
            SpecError(format!(
                "block_idx {block_idx} out of range (num_blocks = {})",
                self.blocks.len()
            ))
        })?;
        match &block.mixer {
            MixerSpec::Gdp(_) => {
                let rec_elems = checked_product(
                    &[self.gdp.n_v_heads, self.gdp.v_head_dim, self.gdp.qk_head_dim],
                    "gdp recurrent state elems",
                )?;
                let rec_slots = cadd(1, opts.spec_extra_recurrent_slots, "gdp recurrent slots")?;
                let rec_bytes = cmul(
                    cmul(rec_elems, rec_slots, "gdp recurrent total elems")?,
                    opts.recurrent_dtype.elem_bytes(),
                    "gdp recurrent bytes/lane",
                )?;

                let conv_len = cadd(
                    self.gdp.conv_state_len(),
                    opts.spec_extra_conv_slots,
                    "gdp conv state len",
                )?;
                let conv_elems = cmul(self.gdp.conv_dim()?, conv_len, "gdp conv state elems")?;
                let conv_bytes = cmul(
                    conv_elems,
                    opts.conv_dtype.elem_bytes(),
                    "gdp conv bytes/lane",
                )?;
                Ok(BlockStateBytes {
                    recurrent_bytes_per_lane: rec_bytes,
                    conv_bytes_per_lane: conv_bytes,
                    kv_bytes_per_token: 0,
                    kv_bytes_per_lane: 0,
                    indexer_bytes_per_token: 0,
                    indexer_bytes_per_lane: 0,
                })
            }
            MixerSpec::SparseMqa(mqa) => {
                let kv_per_tok = opts.kv_format.bytes_per_token(self.n_kv_heads, self.head_dim)?;
                let kv_per_lane = cmul(kv_per_tok, opts.context_len, "kv bytes/lane")?;
                let (idx_per_tok, idx_per_lane) = if mqa.indexer.is_some() {
                    let b = opts.indexer_format.bytes_per_token(self.dsa.head_dim)?;
                    (b, cmul(b, opts.context_len, "indexer bytes/lane")?)
                } else {
                    (0, 0)
                };
                Ok(BlockStateBytes {
                    recurrent_bytes_per_lane: 0,
                    conv_bytes_per_lane: 0,
                    kv_bytes_per_token: kv_per_tok,
                    kv_bytes_per_lane: kv_per_lane,
                    indexer_bytes_per_token: idx_per_tok,
                    indexer_bytes_per_lane: idx_per_lane,
                })
            }
        }
    }

    /// Computes exact mutable state byte requirements for all trunk blocks (and MTP if enabled).
    pub fn state_plan(&self, opts: StatePlanOpts) -> Result<ModelStateBytes, SpecError> {
        if opts.lanes == 0 {
            return Err(SpecError("state plan requires lanes >= 1".into()));
        }
        if opts.context_len > self.max_position_embeddings {
            return Err(SpecError(format!(
                "requested context_len {} exceeds max_position_embeddings {}",
                opts.context_len, self.max_position_embeddings
            )));
        }
        let mut per_block = Vec::with_capacity(self.blocks.len());
        let mut trunk_recurrent_total = 0u64;
        let mut trunk_conv_total = 0u64;
        let mut trunk_kv_total = 0u64;
        let mut trunk_indexer_total = 0u64;

        for idx in 0..self.blocks.len() {
            let b = self.block_state_bytes(idx, opts)?;
            trunk_recurrent_total = cadd(
                trunk_recurrent_total,
                cmul(b.recurrent_bytes_per_lane, opts.lanes, "recurrent total")?,
                "trunk recurrent sum",
            )?;
            trunk_conv_total = cadd(
                trunk_conv_total,
                cmul(b.conv_bytes_per_lane, opts.lanes, "conv total")?,
                "trunk conv sum",
            )?;
            trunk_kv_total = cadd(
                trunk_kv_total,
                cmul(b.kv_bytes_per_lane, opts.lanes, "kv total")?,
                "trunk kv sum",
            )?;
            trunk_indexer_total = cadd(
                trunk_indexer_total,
                cmul(b.indexer_bytes_per_lane, opts.lanes, "indexer total")?,
                "trunk indexer sum",
            )?;
            per_block.push(b);
        }

        let mut mtp_per_layer = Vec::new();
        let mut mtp_kv_total = 0u64;
        let mut mtp_indexer_total = 0u64;
        if opts.include_mtp {
            if let Some(mtp) = &self.mtp {
                let kv_per_tok = opts
                    .mtp_kv_format
                    .bytes_per_token(self.n_kv_heads, self.head_dim)?;
                let kv_per_lane = cmul(kv_per_tok, opts.context_len, "mtp kv bytes/lane")?;
                let idx_per_tok = opts
                    .mtp_indexer_format
                    .bytes_per_token(mtp.dsa.head_dim)?;
                let idx_per_lane = cmul(idx_per_tok, opts.context_len, "mtp indexer bytes/lane")?;
                let layer_state = BlockStateBytes {
                    recurrent_bytes_per_lane: 0,
                    conv_bytes_per_lane: 0,
                    kv_bytes_per_token: kv_per_tok,
                    kv_bytes_per_lane: kv_per_lane,
                    indexer_bytes_per_token: idx_per_tok,
                    indexer_bytes_per_lane: idx_per_lane,
                };
                for _ in 0..mtp.n_layers {
                    mtp_kv_total = cadd(
                        mtp_kv_total,
                        cmul(kv_per_lane, opts.lanes, "mtp kv all lanes")?,
                        "mtp kv sum",
                    )?;
                    mtp_indexer_total = cadd(
                        mtp_indexer_total,
                        cmul(idx_per_lane, opts.lanes, "mtp indexer all lanes")?,
                        "mtp indexer sum",
                    )?;
                    mtp_per_layer.push(layer_state);
                }
            }
        }

        let grand_total = [
            trunk_recurrent_total,
            trunk_conv_total,
            trunk_kv_total,
            trunk_indexer_total,
            mtp_kv_total,
            mtp_indexer_total,
        ]
        .into_iter()
        .try_fold(0u64, |acc, x| cadd(acc, x, "state plan grand total"))?;

        Ok(ModelStateBytes {
            lanes: opts.lanes,
            context_len: opts.context_len,
            per_block,
            mtp_per_layer,
            trunk_recurrent_total,
            trunk_conv_total,
            trunk_kv_total,
            trunk_indexer_total,
            mtp_kv_total,
            mtp_indexer_total,
            grand_total,
        })
    }
}

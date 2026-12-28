//! One decoder block: its kind, its tensors, and what it reads and writes.

use super::{cadd, SpecError};
use super::config::DsaSharing;
use super::index::IndexInfo;
use super::residual::BlockResidualFlow;
use super::tensor::{LinearWeightSpec, RoutedExpertsSpec, TensorSpec};

/// High-level kind of one decoder block (one mixer plus zero or one FFN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    /// `M` alone: Gated DeltaProduct mixer, no FFN.
    GdpOnly,
    /// `M-`: Gated DeltaProduct mixer followed by a dense clamped squared-ReLU FFN.
    GdpDense,
    /// `ME`: Gated DeltaProduct mixer paired with a shortcut latent MoE (stored on the same
    /// checkpoint layer index as the mixer).
    GdpShortcutMoe,
    /// `*` alone: Sparse MQA mixer, no FFN.
    SparseMqaOnly,
    /// `*-`: Sparse MQA mixer followed by a dense clamped squared-ReLU FFN.
    SparseMqaDense,
    /// `*E`: Sparse MQA mixer paired with a shortcut latent MoE (stored on the same checkpoint
    /// layer index as the mixer).
    SparseMqaShortcutMoe,
}

impl BlockKind {
    pub const fn is_gdp(self) -> bool {
        matches!(self, Self::GdpOnly | Self::GdpDense | Self::GdpShortcutMoe)
    }

    pub const fn is_sparse_mqa(self) -> bool {
        matches!(
            self,
            Self::SparseMqaOnly | Self::SparseMqaDense | Self::SparseMqaShortcutMoe
        )
    }

    pub const fn has_dense_ffn(self) -> bool {
        matches!(self, Self::GdpDense | Self::SparseMqaDense)
    }

    pub const fn has_moe(self) -> bool {
        matches!(self, Self::GdpShortcutMoe | Self::SparseMqaShortcutMoe)
    }
}

/// Tensors of one Gated DeltaProduct (GDP) mixer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdpBlockTensors {
    pub wq: LinearWeightSpec,
    pub wk: LinearWeightSpec,
    pub wv: LinearWeightSpec,
    pub wo_gate: LinearWeightSpec,
    pub wo: LinearWeightSpec,
    pub w_decay: LinearWeightSpec,
    pub w_beta: LinearWeightSpec,
    pub q_conv1d: TensorSpec,
    pub k_conv1d: TensorSpec,
    pub v_conv1d: TensorSpec,
    pub decay_a_log: TensorSpec,
    pub decay_dt_bias: TensorSpec,
    pub o_norm: TensorSpec,
}

impl GdpBlockTensors {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        let mut t = 0u64;
        for w in [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo_gate,
            &self.wo,
            &self.w_decay,
            &self.w_beta,
        ] {
            t = cadd(t, w.bytes()?, "gdp linear bytes")?;
        }
        for s in [
            &self.q_conv1d,
            &self.k_conv1d,
            &self.v_conv1d,
            &self.decay_a_log,
            &self.decay_dt_bias,
            &self.o_norm,
        ] {
            t = cadd(t, s.bytes()?, "gdp param bytes")?;
        }
        Ok(t)
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        for w in [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo_gate,
            &self.wo,
            &self.w_decay,
            &self.w_beta,
        ] {
            w.push_tensors(out);
        }
        out.push(self.q_conv1d.clone());
        out.push(self.k_conv1d.clone());
        out.push(self.v_conv1d.clone());
        out.push(self.decay_a_log.clone());
        out.push(self.decay_dt_bias.clone());
        out.push(self.o_norm.clone());
    }
}

/// Tensors of one DSA lightning indexer (present on `SparseMqa` blocks with `sharing == Full` and
/// on MTP layers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexerTensors {
    pub q_input_norm_weight: TensorSpec,
    pub q_input_norm_bias: TensorSpec,
    pub wq_b: LinearWeightSpec,
    pub wk: LinearWeightSpec,
    pub weights_proj: LinearWeightSpec,
    pub k_norm_weight: TensorSpec,
    pub k_norm_bias: TensorSpec,
}

impl IndexerTensors {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        let mut t = 0u64;
        for s in [
            &self.q_input_norm_weight,
            &self.q_input_norm_bias,
            &self.k_norm_weight,
            &self.k_norm_bias,
        ] {
            t = cadd(t, s.bytes()?, "indexer norm bytes")?;
        }
        for w in [&self.wq_b, &self.wk, &self.weights_proj] {
            t = cadd(t, w.bytes()?, "indexer linear bytes")?;
        }
        Ok(t)
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.q_input_norm_weight.clone());
        out.push(self.q_input_norm_bias.clone());
        self.wq_b.push_tensors(out);
        self.wk.push_tensors(out);
        self.weights_proj.push_tensors(out);
        out.push(self.k_norm_weight.clone());
        out.push(self.k_norm_bias.clone());
    }
}

/// Tensors and indexer ownership of one Sparse MQA (`*`) mixer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseMqaBlockTensors {
    pub wq: LinearWeightSpec,
    pub wk: LinearWeightSpec,
    pub wv: LinearWeightSpec,
    pub wo: LinearWeightSpec,
    pub sharing: DsaSharing,
    /// Block index whose indexer supplies top-k token indices (`self.block_idx` when `Full`).
    pub indexer_source_block: usize,
    pub indexer: Option<IndexerTensors>,
}

impl SparseMqaBlockTensors {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        let mut t = 0u64;
        for w in [&self.wq, &self.wk, &self.wv, &self.wo] {
            t = cadd(t, w.bytes()?, "sparse mqa linear bytes")?;
        }
        if let Some(idx) = &self.indexer {
            t = cadd(t, idx.bytes()?, "sparse mqa indexer bytes")?;
        }
        Ok(t)
    }

    pub(super) fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        for w in [&self.wq, &self.wk, &self.wv, &self.wo] {
            w.push_tensors(out);
        }
        if let Some(idx) = &self.indexer {
            idx.push_tensors(out);
        }
    }
}

/// Mixer variant of one decoder block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MixerSpec {
    Gdp(GdpBlockTensors),
    SparseMqa(SparseMqaBlockTensors),
}

impl MixerSpec {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        match self {
            Self::Gdp(g) => g.bytes(),
            Self::SparseMqa(s) => s.bytes(),
        }
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        match self {
            Self::Gdp(g) => g.push_tensors(out),
            Self::SparseMqa(s) => s.push_tensors(out),
        }
    }
}

/// Tensors of one dense clamped squared-ReLU FFN (`-`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseFfnTensors {
    pub w1: LinearWeightSpec,
    pub w2: LinearWeightSpec,
}

impl DenseFfnTensors {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        cadd(self.w1.bytes()?, self.w2.bytes()?, "dense ffn bytes")
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        self.w1.push_tensors(out);
        self.w2.push_tensors(out);
    }
}

/// Tensors of one latent MoE FFN (`E` in trunk or MTP layer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeBlockTensors {
    pub gate: LinearWeightSpec,
    pub router_biases: TensorSpec,
    pub routed_expert_down_proj: LinearWeightSpec,
    pub routed_expert_norm: TensorSpec,
    pub routed_expert_up_proj: LinearWeightSpec,
    pub shared_w1: LinearWeightSpec,
    pub shared_w2: LinearWeightSpec,
    pub experts: RoutedExpertsSpec,
}

impl MoeBlockTensors {
    /// Bytes for the non-routed MoE tensors (router, latent down/norm/up, shared expert).
    pub fn dense_bytes(&self) -> Result<u64, SpecError> {
        let mut t = 0u64;
        for w in [
            &self.gate,
            &self.routed_expert_down_proj,
            &self.routed_expert_up_proj,
            &self.shared_w1,
            &self.shared_w2,
        ] {
            t = cadd(t, w.bytes()?, "moe dense linear bytes")?;
        }
        t = cadd(t, self.router_biases.bytes()?, "moe router_biases bytes")?;
        cadd(t, self.routed_expert_norm.bytes()?, "moe latent norm bytes")
    }

    /// Total bytes including all `num_experts` packed MXFP4 routed experts.
    pub fn total_bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.dense_bytes()?,
            self.experts.total_bytes()?,
            "moe total bytes",
        )
    }

    pub(super) fn push_non_expert_tensors(&self, out: &mut Vec<TensorSpec>) {
        self.gate.push_tensors(out);
        out.push(self.router_biases.clone());
        self.routed_expert_down_proj.push_tensors(out);
        out.push(self.routed_expert_norm.clone());
        self.routed_expert_up_proj.push_tensors(out);
        self.shared_w1.push_tensors(out);
        self.shared_w2.push_tensors(out);
    }
}

/// Optional FFN variant of one decoder block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfnSpec {
    Dense(DenseFfnTensors),
    ShortcutMoe(MoeBlockTensors),
}

impl FfnSpec {
    pub fn dense_bytes(&self) -> Result<u64, SpecError> {
        match self {
            Self::Dense(d) => d.bytes(),
            Self::ShortcutMoe(m) => m.dense_bytes(),
        }
    }

    pub fn routed_expert_bytes(&self) -> Result<u64, SpecError> {
        match self {
            Self::Dense(_) => Ok(0),
            Self::ShortcutMoe(m) => m.experts.total_bytes(),
        }
    }

    pub fn total_bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.dense_bytes()?,
            self.routed_expert_bytes()?,
            "ffn total bytes",
        )
    }
}

/// Complete specification of one trunk decoder block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSpec {
    /// Logical decoder block index (`0..num_blocks`: `0..40` on Nano, `0..52` on Flash).
    pub block_idx: usize,
    /// Sublayer index in `hybrid_layer_pattern` for this block's mixer (`M` or `*`).
    pub mixer_sublayer_idx: usize,
    /// Sublayer index in `hybrid_layer_pattern` for this block's FFN (`-` or `E`), if present.
    pub ffn_sublayer_idx: Option<usize>,
    /// Checkpoint `layers.{N}` prefix index holding the mixer tensors (`== mixer_sublayer_idx`).
    pub mixer_ckpt_layer: usize,
    /// Checkpoint `layers.{N}` prefix index holding the FFN tensors:
    /// `Some(mixer_sublayer_idx + 1)` for dense `-`, `Some(mixer_sublayer_idx)` for shortcut MoE
    /// `E`, and `None` for mixer-only blocks.
    pub ffn_ckpt_layer: Option<usize>,
    pub kind: BlockKind,
    pub mixer: MixerSpec,
    pub ffn: Option<FfnSpec>,
    pub residual: BlockResidualFlow,
}

impl BlockSpec {
    /// Bytes of all non-routed-expert tensors in this block (mixer + dense/shared FFN + norms +
    /// residual logits + router + FP8 scales).
    pub fn dense_weight_bytes(&self) -> Result<u64, SpecError> {
        let m = self.mixer.bytes()?;
        let r = self.residual.bytes()?;
        let f = match &self.ffn {
            Some(ffn) => ffn.dense_bytes()?,
            None => 0,
        };
        cadd(cadd(m, r, "block mixer + residual")?, f, "block dense bytes")
    }

    /// Bytes of packed MXFP4 routed experts in this block (0 if non-MoE).
    pub fn routed_expert_bytes(&self) -> Result<u64, SpecError> {
        match &self.ffn {
            Some(ffn) => ffn.routed_expert_bytes(),
            None => Ok(0),
        }
    }

    /// Total checkpoint weight bytes for this block (used directly for multi-card placement).
    pub fn weight_bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.dense_weight_bytes()?,
            self.routed_expert_bytes()?,
            "block total weight bytes",
        )
    }

    /// Enumerates every checkpoint tensor belonging to this block (including all routed experts).
    pub fn all_tensors(&self, index: Option<&IndexInfo>) -> Vec<TensorSpec> {
        let (mut out, experts) = self.group();
        out.extend(experts.into_iter().flat_map(|e| e.tensor_specs(index)));
        out
    }

    /// The tensors of this block; its routed experts, which come after them, are not listed.
    pub(super) fn group(&self) -> TensorGroup<'_> {
        let mut out = Vec::new();
        self.residual.push_tensors(&mut out);
        self.mixer.push_tensors(&mut out);
        let experts = match &self.ffn {
            Some(FfnSpec::Dense(d)) => {
                d.push_tensors(&mut out);
                None
            }
            Some(FfnSpec::ShortcutMoe(m)) => {
                m.push_non_expert_tensors(&mut out);
                Some(&m.experts)
            }
            None => None,
        };
        (out, experts)
    }
}

/// Tensors of a checkpoint that follow each other, and the routed experts behind them.
pub(super) type TensorGroup<'a> = (Vec<TensorSpec>, Option<&'a RoutedExpertsSpec>);

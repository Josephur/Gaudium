//! The tensors of the indexer and of the experts of one block.

use super::{SpecError, MXFP4_BLOCK_SIZE};
use super::block::{IndexerTensors, MoeBlockTensors};
use super::config::{DsaConfig, MoeConfig, QuantizationConfig};
use super::index::IndexInfo;
use super::tensor::{LinearWeightSpec, RoutedExpertsSpec, TensorDtype, TensorSpec, WeightFormat};

pub(super) fn build_indexer_tensors(
    prefix: &str,
    dim: u64,
    dsa_q_dim: u64,
    dsa: &DsaConfig,
    wq_b_scaled: bool,
    quant: Option<&QuantizationConfig>,
    index: Option<&IndexInfo>,
) -> Result<IndexerTensors, SpecError> {
    Ok(IndexerTensors {
        q_input_norm_weight: TensorSpec::new(
            format!("{prefix}.q_input_norm.weight"),
            TensorDtype::Bf16,
            vec![dim],
            index,
        ),
        q_input_norm_bias: TensorSpec::new(
            format!("{prefix}.q_input_norm.bias"),
            TensorDtype::Bf16,
            vec![dim],
            index,
        ),
        wq_b: LinearWeightSpec::maybe_fp8_scaled(
            &format!("{prefix}.wq_b"),
            dsa_q_dim,
            dim,
            wq_b_scaled,
            quant,
            index,
        )?,
        wk: LinearWeightSpec::bf16(&format!("{prefix}.wk"), dsa.head_dim, dim, index),
        weights_proj: LinearWeightSpec::bf16(
            &format!("{prefix}.weights_proj"),
            dsa.n_heads,
            dim,
            index,
        ),
        k_norm_weight: TensorSpec::new(
            format!("{prefix}.k_norm.weight"),
            TensorDtype::Bf16,
            vec![dsa.head_dim],
            index,
        ),
        k_norm_bias: TensorSpec::new(
            format!("{prefix}.k_norm.bias"),
            TensorDtype::Bf16,
            vec![dsa.head_dim],
            index,
        ),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_moe_tensors(
    prefix: &str,
    dim: u64,
    shared_hidden_dim: u64,
    moe: &MoeConfig,
    shared_scaled: bool,
    latent_scaled: bool,
    quant: Option<&QuantizationConfig>,
    index: Option<&IndexInfo>,
) -> Result<MoeBlockTensors, SpecError> {
    Ok(MoeBlockTensors {
        gate: LinearWeightSpec::bf16(&format!("{prefix}.gate"), moe.num_experts, dim, index),
        router_biases: TensorSpec::new(
            format!("{prefix}.router_biases"),
            TensorDtype::F32,
            vec![moe.num_experts],
            index,
        ),
        routed_expert_down_proj: LinearWeightSpec::maybe_fp8_scaled(
            &format!("{prefix}.routed_expert_down_proj"),
            moe.expert_latent_dim,
            dim,
            latent_scaled,
            quant,
            index,
        )?,
        routed_expert_norm: TensorSpec::new(
            format!("{prefix}.routed_expert_norm.weight"),
            TensorDtype::Bf16,
            vec![moe.expert_latent_dim],
            index,
        ),
        routed_expert_up_proj: LinearWeightSpec::maybe_fp8_scaled(
            &format!("{prefix}.routed_expert_up_proj"),
            dim,
            moe.expert_latent_dim,
            latent_scaled,
            quant,
            index,
        )?,
        shared_w1: LinearWeightSpec::maybe_fp8_scaled(
            &format!("{prefix}.shared_experts.w1"),
            shared_hidden_dim,
            dim,
            shared_scaled,
            quant,
            index,
        )?,
        shared_w2: LinearWeightSpec::maybe_fp8_scaled(
            &format!("{prefix}.shared_experts.w2"),
            dim,
            shared_hidden_dim,
            shared_scaled,
            quant,
            index,
        )?,
        experts: RoutedExpertsSpec {
            prefix: format!("{prefix}.experts"),
            num_experts: moe.num_experts,
            latent_dim: moe.expert_latent_dim,
            expert_hidden_dim: moe.expert_hidden_dim,
            format: WeightFormat::Mxfp4 {
                block_size: MXFP4_BLOCK_SIZE,
            },
        },
    })
}

//! HBM weight layout, byte accounting, and streaming safetensors loader for NemoChonk
//! expert blocks (`E`), dense FFN blocks (`-`), single-stream MTP MoE layers, wide-residual
//! parameters, embeddings, and final readout + LM head.
//!
//! Every size is derived from [`NemoChonkSpec`]; no model dimensions are hardcoded.
//! MXFP4 routed expert codes (`4.0` bits/weight) and UE8M0 scales (`0.25` bits/weight)
//! stay packed in HBM (`4.25` bits/weight, identical to checkpoint bytes).
//! Dense FFN and shared-expert matrices support both BF16 (`2 B/wt`) and Gaudi 2 `fp8_143`
//! (`1 B/wt` + `2 B/row` exact power-of-two BF16 scales derived from checkpoint `qscale_weight`
//! when present, with zero clipping on `FP8_MAX = 240.0`).

use std::collections::BTreeMap;
use std::sync::Arc;

use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};

use crate::engine::direct_load;
use crate::engine::nemochonk::spec::{
    BlockResidualFlow, BlockSpec, DenseFfnTensors, FfnSpec, LinearWeightSpec, MoeBlockTensors,
    MtpLayerTensors, NemoChonkSpec, ResidualConsumer, ResidualReadRef, ResidualWriteRef,
    TensorSpec,
};
use crate::engine::w4::{
    pack_mxfp4_expert_into, pack_mxfp4_live_w1_into, pack_mxfp4_live_w2_tile_into,
    pack_mxfp4_tile_codes, pack_mxfp4_tile_scales, pack_mxfp4_v2_fp8_expert, round_d_exp_live,
    scan_mxfp4_live_expert, v2_w2_chunks_shift, LiveExpertScan, NibbleOrder, V2Fp8ExpertPacked,
    W4Format, W4TiledExtents, V2_MAX_RELU2_DIM, V2_W2_TAIL_PAIRS,
};
use crate::fp8::{
    bf16_to_f32, f32_to_bf16_rne, f32_to_e4m3, pow2_ceil, weight_scale_quotient, FP8_MAX,
    MIN_WEIGHT_SCALE,
};
use crate::safetensors::SafetensorsStore;

pub(crate) mod census;
mod enqueue;
mod layout;
mod other_plans;
mod plans;
mod upload;
mod upload_v2;
mod v2_plan;
#[cfg(test)]
mod tests;

pub use layout::{pack_bf16_rows_fp8_into, pack_bf16_to_fp8_with_qscale, DensePrecision, SpanSlice};
pub(crate) use layout::{aligned_cl, LayoutCursor};
pub use other_plans::{
    dense_keys, DenseFfnWeightSpans, DenseFfnWeightsPlan, HeadWeightSpans, HeadWeightsPlan,
    MtpMoeWeightSpans, MtpMoeWeightsPlan,
};
pub use plans::{
    moe_keys, LiveExpertSpans, MoeLiveScan, MoeLiveWeightsPlan, MoeWeightSpans, MoeWeightsPlan,
};
pub use v2_plan::{V2Fp8MtpWeightsPlan, V2Fp8WeightSpans, V2Fp8WeightsPlan, V2Matrices, V2UploadStats};
pub use upload::{
    scan_moe_live_weights, scan_mtp_moe_live_weights, upload_moe_block_weights,
    upload_moe_block_weights_checked, upload_moe_block_weights_live,
};
pub(crate) use upload::{
    upload_bf16_tensor, upload_f32_vector, upload_linear_bf16, upload_linear_fp8,
    upload_tensor_raw, widen_bf16_to_f32_bytes,
};
pub use upload_v2::{
    upload_moe_block_weights_v2, upload_mtp_moe_weights, upload_mtp_moe_weights_checked,
    upload_mtp_moe_weights_v2,
};
pub(crate) use upload_v2::upload_mxfp4_pool;
pub use enqueue::{upload_dense_ffn_weights, upload_head_weights};
#[allow(unused_imports)]
pub(crate) use enqueue::{enqueue_bf16_tensor, enqueue_linear_fp8, enqueue_mxfp4_pool};
pub(crate) use enqueue::{
    enqueue_dense_ffn_weights, enqueue_f32_vector, enqueue_head_weights, enqueue_linear_bf16,
    enqueue_moe_block_weights, enqueue_mtp_moe_weights, enqueue_tensor_raw,
};

pub(crate) use upload::{scan_moe_live_weights_with_pool, scan_mtp_with_threads};
pub(crate) use upload_v2::upload_mtp_v2_with_threads;
pub(crate) use upload_v2::{
    check_v2_post_scan_host_budget, enqueue_moe_block_weights_v2_with_pool,
    v2_post_scan_host_scratch_bytes, v2_stream_host_scratch_bytes, V2BatchLimiter,
};

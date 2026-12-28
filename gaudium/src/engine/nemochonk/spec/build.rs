//! Puts the description together from `params.json` and the index.

use super::{cmul, NemoChonkSpec, SpecError};
use super::block::{
    BlockKind, BlockSpec, DenseFfnTensors, FfnSpec, GdpBlockTensors, MixerSpec,
    SparseMqaBlockTensors,
};
use super::build_tensors::{build_indexer_tensors, build_moe_tensors};
use super::config::DsaSharing;
use super::drafter_vision::{MtpLayerTensors, MtpWeightsSpec, VisionLayerTensors, VisionWeightsSpec};
use super::index::{count_and_validate_index, discover_scale_presence, IndexInfo};
use super::params::{ParsedParams, RawFfn, RawMixer};
use super::residual::{
    BlockResidualFlow, ResidualConsumer, ResidualProducer, ResidualReadRef, ResidualStage,
    ResidualWriteRef,
};
use super::tensor::{LinearWeightSpec, TensorDtype, TensorSpec};

pub(super) fn build_spec(parsed: ParsedParams, index: Option<&IndexInfo>) -> Result<NemoChonkSpec, SpecError> {
    let ParsedParams {
        dim,
        n_sublayers,
        head_dim,
        hidden_dim,
        n_heads,
        n_kv_heads,
        rope_theta,
        norm_eps,
        vocab_size,
        max_position_embeddings,
        squared_relu_tanh_clamp_scale,
        unemb_logits_in_fp32,
        hybrid_layer_pattern,
        gdp,
        dsa,
        moe,
        wide_residual,
        quantization,
        vision,
        mtp,
        raw_blocks,
    } = parsed;
    let scale_presence = discover_scale_presence(&raw_blocks, mtp.as_ref(), quantization.as_ref(), index)?;

    // Build top-level tensors.
    let num_res = wide_residual.num_residuals;
    let tok_embeddings = TensorSpec::new(
        "tok_embeddings.weight",
        TensorDtype::Bf16,
        vec![vocab_size, dim],
        index,
    );
    let final_readout = ResidualReadRef {
        read_logit: TensorSpec::new(
            "wide_residual_readout.read_logit",
            TensorDtype::Bf16,
            vec![num_res],
            index,
        ),
        norm_weight: TensorSpec::new("norm.weight", TensorDtype::Bf16, vec![dim], index),
        source: ResidualStage::FinalOutput,
        consumer: ResidualConsumer::FinalReadout,
    };
    let output = TensorSpec::new(
        "output.weight",
        TensorDtype::Bf16,
        vec![vocab_size, dim],
        index,
    );

    // Build decoder blocks.
    let q_attn_dim = cmul(n_heads, head_dim, "n_heads * head_dim")?;
    let kv_attn_dim = cmul(n_kv_heads, head_dim, "n_kv_heads * head_dim")?;
    let dsa_q_dim = dsa.q_dim()?;
    let gdp_q_dim = gdp.q_dim()?;
    let gdp_k_dim = gdp.k_dim()?;
    let gdp_v_dim = gdp.v_dim()?;
    let gdp_out_dim = gdp.output_dim()?;
    let gdp_beta_dim = gdp.beta_dim()?;
    let shared_hidden_dim = moe.shared_hidden_dim()?;

    let mut blocks = Vec::with_capacity(raw_blocks.len());
    for rb in &raw_blocks {
        let m = rb.mixer_sublayer_idx;
        let mixer_prefix = format!("layers.{m}");
        let has_ffn = rb.ffn != RawFfn::None;
        let mixer_write_stage = if has_ffn {
            ResidualStage::PostMixer
        } else {
            ResidualStage::BlockOutput
        };

        let mut reads = vec![ResidualReadRef {
            read_logit: TensorSpec::new(
                format!("{mixer_prefix}.attention_connection.reader.read_logit"),
                TensorDtype::Bf16,
                vec![num_res],
                index,
            ),
            norm_weight: TensorSpec::new(
                format!("{mixer_prefix}.attention_norm.weight"),
                TensorDtype::Bf16,
                vec![dim],
                index,
            ),
            source: ResidualStage::BlockInput,
            consumer: ResidualConsumer::Mixer,
        }];
        let mut writes = vec![ResidualWriteRef {
            write_logit: TensorSpec::new(
                format!("{mixer_prefix}.attention_connection.writer.write_logit"),
                TensorDtype::Bf16,
                vec![num_res],
                index,
            ),
            retention_logit: TensorSpec::new(
                format!("{mixer_prefix}.attention_connection.writer.discount.retention_logit"),
                TensorDtype::Bf16,
                vec![num_res],
                index,
            ),
            max_forget: wide_residual.max_forget,
            producer: ResidualProducer::Mixer,
            stage_out: mixer_write_stage,
        }];

        let mixer = match rb.mixer {
            RawMixer::Gdp => MixerSpec::Gdp(GdpBlockTensors {
                wq: LinearWeightSpec::maybe_fp8_scaled(
                    &format!("{mixer_prefix}.attention.wq"),
                    gdp_q_dim,
                    dim,
                    scale_presence.gdp,
                    quantization.as_ref(),
                    index,
                )?,
                wk: LinearWeightSpec::maybe_fp8_scaled(
                    &format!("{mixer_prefix}.attention.wk"),
                    gdp_k_dim,
                    dim,
                    scale_presence.gdp,
                    quantization.as_ref(),
                    index,
                )?,
                wv: LinearWeightSpec::maybe_fp8_scaled(
                    &format!("{mixer_prefix}.attention.wv"),
                    gdp_v_dim,
                    dim,
                    scale_presence.gdp,
                    quantization.as_ref(),
                    index,
                )?,
                wo_gate: LinearWeightSpec::maybe_fp8_scaled(
                    &format!("{mixer_prefix}.attention.wo_gate"),
                    gdp_out_dim,
                    dim,
                    scale_presence.gdp,
                    quantization.as_ref(),
                    index,
                )?,
                wo: LinearWeightSpec::maybe_fp8_scaled(
                    &format!("{mixer_prefix}.attention.wo"),
                    dim,
                    gdp_out_dim,
                    scale_presence.gdp,
                    quantization.as_ref(),
                    index,
                )?,
                w_decay: LinearWeightSpec::bf16(
                    &format!("{mixer_prefix}.attention.w_decay"),
                    gdp.n_v_heads,
                    dim,
                    index,
                ),
                w_beta: LinearWeightSpec::bf16(
                    &format!("{mixer_prefix}.attention.w_beta"),
                    gdp_beta_dim,
                    dim,
                    index,
                ),
                q_conv1d: TensorSpec::new(
                    format!("{mixer_prefix}.attention.q_conv1d.weight"),
                    TensorDtype::Bf16,
                    vec![gdp_q_dim, gdp.conv_kernel_size],
                    index,
                ),
                k_conv1d: TensorSpec::new(
                    format!("{mixer_prefix}.attention.k_conv1d.weight"),
                    TensorDtype::Bf16,
                    vec![gdp_k_dim, gdp.conv_kernel_size],
                    index,
                ),
                v_conv1d: TensorSpec::new(
                    format!("{mixer_prefix}.attention.v_conv1d.weight"),
                    TensorDtype::Bf16,
                    vec![gdp_v_dim, gdp.conv_kernel_size],
                    index,
                ),
                decay_a_log: TensorSpec::new(
                    format!("{mixer_prefix}.attention.decay.A_log"),
                    TensorDtype::Bf16,
                    vec![gdp.n_v_heads],
                    index,
                ),
                decay_dt_bias: TensorSpec::new(
                    format!("{mixer_prefix}.attention.decay.dt_bias"),
                    TensorDtype::Bf16,
                    vec![gdp.n_v_heads],
                    index,
                ),
                o_norm: TensorSpec::new(
                    format!("{mixer_prefix}.attention.o_norm.weight"),
                    TensorDtype::Bf16,
                    vec![gdp_out_dim],
                    index,
                ),
            }),
            RawMixer::SparseMqa => {
                let indexer = if rb.dsa_sharing == DsaSharing::Full {
                    Some(build_indexer_tensors(
                        &format!("{mixer_prefix}.attention.indexer"),
                        dim,
                        dsa_q_dim,
                        &dsa,
                        scale_presence.indexer_q,
                        quantization.as_ref(),
                        index,
                    )?)
                } else {
                    None
                };
                MixerSpec::SparseMqa(SparseMqaBlockTensors {
                    wq: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{mixer_prefix}.attention.wq"),
                        q_attn_dim,
                        dim,
                        scale_presence.sparse_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wk: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{mixer_prefix}.attention.wk"),
                        kv_attn_dim,
                        dim,
                        scale_presence.sparse_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wv: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{mixer_prefix}.attention.wv"),
                        kv_attn_dim,
                        dim,
                        scale_presence.sparse_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wo: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{mixer_prefix}.attention.wo"),
                        dim,
                        q_attn_dim,
                        scale_presence.sparse_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    sharing: rb.dsa_sharing,
                    indexer_source_block: rb
                        .indexer_source_block
                        .expect("sparse mqa has indexer source"),
                    indexer,
                })
            }
        };

        let (ffn_ckpt_layer, ffn) = match rb.ffn {
            RawFfn::None => (None, None),
            RawFfn::Dense => {
                let f = rb.ffn_sublayer_idx.expect("dense ffn sublayer idx");
                let ffn_prefix = format!("layers.{f}");
                reads.push(ResidualReadRef {
                    read_logit: TensorSpec::new(
                        format!("{ffn_prefix}.ffn_connection.reader.read_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    norm_weight: TensorSpec::new(
                        format!("{ffn_prefix}.ffn_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ),
                    source: ResidualStage::PostMixer,
                    consumer: ResidualConsumer::DenseFfn,
                });
                writes.push(ResidualWriteRef {
                    write_logit: TensorSpec::new(
                        format!("{ffn_prefix}.ffn_connection.writer.write_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    retention_logit: TensorSpec::new(
                        format!("{ffn_prefix}.ffn_connection.writer.discount.retention_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    max_forget: wide_residual.max_forget,
                    producer: ResidualProducer::DenseFfn,
                    stage_out: ResidualStage::BlockOutput,
                });
                let dense = DenseFfnTensors {
                    w1: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{ffn_prefix}.ffn.ffn.w1"),
                        hidden_dim,
                        dim,
                        scale_presence.dense_ffn,
                        quantization.as_ref(),
                        index,
                    )?,
                    w2: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{ffn_prefix}.ffn.ffn.w2"),
                        dim,
                        hidden_dim,
                        scale_presence.dense_ffn,
                        quantization.as_ref(),
                        index,
                    )?,
                };
                (Some(f), Some(FfnSpec::Dense(dense)))
            }
            RawFfn::ShortcutMoe => {
                // Shortcut MoE tensors live under the SAME checkpoint layer index as the mixer.
                // Read order: ShortcutRoutedMoe reads BlockInput (parallel with Mixer); SharedExpert
                // reads PostMixer (after Mixer writes).
                reads.push(ResidualReadRef {
                    read_logit: TensorSpec::new(
                        format!("{mixer_prefix}.shortcut_moe_reader.read_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    norm_weight: TensorSpec::new(
                        format!("{mixer_prefix}.shortcut_moe_pre_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ),
                    source: ResidualStage::BlockInput,
                    consumer: ResidualConsumer::ShortcutRoutedMoe,
                });
                reads.push(ResidualReadRef {
                    read_logit: TensorSpec::new(
                        format!("{mixer_prefix}.ffn_connection.reader.read_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    norm_weight: TensorSpec::new(
                        format!("{mixer_prefix}.ffn_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ),
                    source: ResidualStage::PostMixer,
                    consumer: ResidualConsumer::SharedExpert,
                });
                writes.push(ResidualWriteRef {
                    write_logit: TensorSpec::new(
                        format!("{mixer_prefix}.ffn_connection.writer.write_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    retention_logit: TensorSpec::new(
                        format!("{mixer_prefix}.ffn_connection.writer.discount.retention_logit"),
                        TensorDtype::Bf16,
                        vec![num_res],
                        index,
                    ),
                    max_forget: wide_residual.max_forget,
                    producer: ResidualProducer::CombinedMoe,
                    stage_out: ResidualStage::BlockOutput,
                });
                let moe_tensors = build_moe_tensors(
                    &mixer_prefix,
                    dim,
                    shared_hidden_dim,
                    &moe,
                    scale_presence.shared_experts,
                    scale_presence.latent_moe_proj,
                    quantization.as_ref(),
                    index,
                )?;
                (Some(m), Some(FfnSpec::ShortcutMoe(moe_tensors)))
            }
        };

        let kind = match (rb.mixer, rb.ffn) {
            (RawMixer::Gdp, RawFfn::None) => BlockKind::GdpOnly,
            (RawMixer::Gdp, RawFfn::Dense) => BlockKind::GdpDense,
            (RawMixer::Gdp, RawFfn::ShortcutMoe) => BlockKind::GdpShortcutMoe,
            (RawMixer::SparseMqa, RawFfn::None) => BlockKind::SparseMqaOnly,
            (RawMixer::SparseMqa, RawFfn::Dense) => BlockKind::SparseMqaDense,
            (RawMixer::SparseMqa, RawFfn::ShortcutMoe) => BlockKind::SparseMqaShortcutMoe,
        };

        blocks.push(BlockSpec {
            block_idx: rb.block_idx,
            mixer_sublayer_idx: rb.mixer_sublayer_idx,
            ffn_sublayer_idx: rb.ffn_sublayer_idx,
            mixer_ckpt_layer: m,
            ffn_ckpt_layer,
            kind,
            mixer,
            ffn,
            residual: BlockResidualFlow { reads, writes },
        });
    }

    // Build MTP catalog if configured.
    let mtp_weights = match &mtp {
        None => None,
        Some(mcfg) => {
            let mut layers = Vec::with_capacity(mcfg.n_layers as usize);
            let mtp_dsa_q_dim = mcfg.dsa.q_dim()?;
            for li in 0..(mcfg.n_layers as usize) {
                let p = format!("mtp_layers.{li}");
                let indexer = build_indexer_tensors(
                    &format!("{p}.attention.indexer"),
                    dim,
                    mtp_dsa_q_dim,
                    &mcfg.dsa,
                    scale_presence.mtp_indexer_q,
                    quantization.as_ref(),
                    index,
                )?;
                let attention = SparseMqaBlockTensors {
                    wq: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{p}.attention.wq"),
                        q_attn_dim,
                        dim,
                        scale_presence.mtp_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wk: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{p}.attention.wk"),
                        kv_attn_dim,
                        dim,
                        scale_presence.mtp_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wv: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{p}.attention.wv"),
                        kv_attn_dim,
                        dim,
                        scale_presence.mtp_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    wo: LinearWeightSpec::maybe_fp8_scaled(
                        &format!("{p}.attention.wo"),
                        dim,
                        q_attn_dim,
                        scale_presence.mtp_attn,
                        quantization.as_ref(),
                        index,
                    )?,
                    sharing: DsaSharing::Full,
                    indexer_source_block: li,
                    indexer: Some(indexer),
                };
                let shortcut_moe_pre_norm = if mcfg.shortcut_moe {
                    Some(TensorSpec::new(
                        format!("{p}.shortcut_moe_pre_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ))
                } else {
                    None
                };
                let moe_t = build_moe_tensors(
                    &p,
                    dim,
                    shared_hidden_dim,
                    &moe,
                    scale_presence.mtp_shared_experts,
                    scale_presence.latent_moe_proj,
                    quantization.as_ref(),
                    index,
                )?;
                layers.push(MtpLayerTensors {
                    layer_idx: li,
                    attention_norm: TensorSpec::new(
                        format!("{p}.attention_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ),
                    attention,
                    ffn_norm: TensorSpec::new(
                        format!("{p}.ffn_norm.weight"),
                        TensorDtype::Bf16,
                        vec![dim],
                        index,
                    ),
                    shortcut_moe_pre_norm,
                    moe: moe_t,
                });
            }
            Some(MtpWeightsSpec {
                norm_e: TensorSpec::new("mtp_norm_e.weight", TensorDtype::Bf16, vec![dim], index),
                norm_h: TensorSpec::new("mtp_norm_h.weight", TensorDtype::Bf16, vec![dim], index),
                linear: LinearWeightSpec::maybe_fp8_scaled(
                    "mtp_linear",
                    dim,
                    cmul(2, dim, "mtp_linear in_features")?,
                    scale_presence.mtp_linear,
                    quantization.as_ref(),
                    index,
                )?,
                layers,
                norm: TensorSpec::new("mtp_norm.weight", TensorDtype::Bf16, vec![dim], index),
            })
        }
    };

    // Build Vision catalog if configured.
    let vision_weights = match &vision {
        None => None,
        Some(vc) => {
            let mut layers = Vec::with_capacity(vc.num_hidden_layers as usize);
            let vh = vc.hidden_size;
            let vi = vc.intermediate_size;
            for li in 0..(vc.num_hidden_layers as usize) {
                let p = format!("vision_encoder.transformer.layers.{li}");
                layers.push(VisionLayerTensors {
                    layer_idx: li,
                    attention_norm: TensorSpec::new(
                        format!("{p}.attention_norm.weight"),
                        TensorDtype::Bf16,
                        vec![vh],
                        index,
                    ),
                    wq: TensorSpec::new(
                        format!("{p}.attention.wq.weight"),
                        TensorDtype::Bf16,
                        vec![vh, vh],
                        index,
                    ),
                    wk: TensorSpec::new(
                        format!("{p}.attention.wk.weight"),
                        TensorDtype::Bf16,
                        vec![vh, vh],
                        index,
                    ),
                    wv: TensorSpec::new(
                        format!("{p}.attention.wv.weight"),
                        TensorDtype::Bf16,
                        vec![vh, vh],
                        index,
                    ),
                    wo: TensorSpec::new(
                        format!("{p}.attention.wo.weight"),
                        TensorDtype::Bf16,
                        vec![vh, vh],
                        index,
                    ),
                    ffn_norm: TensorSpec::new(
                        format!("{p}.ffn_norm.weight"),
                        TensorDtype::Bf16,
                        vec![vh],
                        index,
                    ),
                    w1: TensorSpec::new(
                        format!("{p}.feed_forward.w1.weight"),
                        TensorDtype::Bf16,
                        vec![vi, vh],
                        index,
                    ),
                    w2: TensorSpec::new(
                        format!("{p}.feed_forward.w2.weight"),
                        TensorDtype::Bf16,
                        vec![vh, vi],
                        index,
                    ),
                    w3: TensorSpec::new(
                        format!("{p}.feed_forward.w3.weight"),
                        TensorDtype::Bf16,
                        vec![vi, vh],
                        index,
                    ),
                });
            }
            Some(VisionWeightsSpec {
                patch_conv: TensorSpec::new(
                    "vision_encoder.patch_conv.weight",
                    TensorDtype::Bf16,
                    vec![vh, vc.num_channels, vc.patch_size, vc.patch_size],
                    index,
                ),
                ln_pre: TensorSpec::new(
                    "vision_encoder.ln_pre.weight",
                    TensorDtype::Bf16,
                    vec![vh],
                    index,
                ),
                layers,
                pre_mm_projector_norm: TensorSpec::new(
                    "pre_mm_projector_norm.weight",
                    TensorDtype::Bf16,
                    vec![vh],
                    index,
                ),
                patch_merger: TensorSpec::new(
                    "patch_merger.merging_layer.weight",
                    TensorDtype::Bf16,
                    vec![vh, vc.merge_in_dim()?],
                    index,
                ),
                adapter_w_in: TensorSpec::new(
                    "vision_language_adapter.w_in.weight",
                    TensorDtype::Bf16,
                    vec![dim, vh],
                    index,
                ),
                adapter_w_out: TensorSpec::new(
                    "vision_language_adapter.w_out.weight",
                    TensorDtype::Bf16,
                    vec![dim, dim],
                    index,
                ),
            })
        }
    };

    let num_blocks = blocks.len();
    let mut spec = NemoChonkSpec {
        dim,
        n_sublayers,
        num_blocks,
        head_dim,
        hidden_dim,
        n_heads,
        n_kv_heads,
        rope_theta,
        norm_eps,
        vocab_size,
        max_position_embeddings,
        squared_relu_tanh_clamp_scale,
        unemb_logits_in_fp32,
        hybrid_layer_pattern,
        gdp,
        dsa,
        moe,
        wide_residual,
        quantization,
        scale_presence,
        vision,
        mtp,
        tok_embeddings,
        final_readout,
        output,
        blocks,
        mtp_weights,
        vision_weights,
        index_total_size: index.and_then(|i| i.total_size),
        shards: index.map(|i| i.shards.clone()).unwrap_or_default(),
        total_tensor_count: 0,
        lossless_sizes: Default::default(),
        checkpoint_dir: None,
        v2_census: None,
        weight_shards: index.map(|i| i.weight_map.clone()).unwrap_or_default(),
    };

    // Count tensors (and validate exact correspondence when a safetensors index was supplied).
    let expected_tensors = count_and_validate_index(&spec, index)?;
    spec.total_tensor_count = expected_tensors;

    Ok(spec)
}

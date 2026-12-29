//! The Qwen3, Qwen3.5 and Qwen3.8 family: the step graphs its Direct engine (`qwen3/direct`) lowers, their
//! tensors and shapes, and the packing of its checkpoints.
//!
//! - The graphs are descriptions only: `T` rows over one attention layer or one gated DeltaNet layer, the
//!   readout, and a whole step. The Direct engine binds kernels and addresses to them; nothing here opens a card.
//! - Channel lane orders (`W_v`, `qn_w`, `kn_w`, `conv_w`, `norm_w`) are the verified `lane128` / `lane256`.
//! - The byte accounting of a load goes through `core::hbm` in five categories.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::engine::direct_gdn;
use crate::engine::packer::WeightPacker;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::graph::GraphBuilder as NeutralGraph;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, TensorId};
use crate::synapse::ops::u32_params;

pub mod prefill;
pub use crate::engine::shared::prefix_cache;
// prefix reuse from host memory: what is copied between the device and the store, and when
#[path = "host_tier.rs"]
pub mod host_tier;
// prefix parking: displaced prompts kept in device memory beside the one lane
#[path = "park_tier.rs"]
pub mod park_tier;
// [kv8] FP8 K/V caches of the trunk's attention
#[path = "kv8.rs"]
pub mod kv8;

pub use crate::engine::shared::kv::KV_CHUNK;

pub(crate) use crate::engine::shared::direct_context::{direct_context_pages, direct_context_supported, DIRECT_COMPACT_PAGES, DIRECT_LONG_CTX, DIRECT_REACH};

/// Maximum prefill tile width pre-planned into the activation scratch arena.
pub const MAX_PREFILL_TILE: u64 = prefill::TILE_MAX;

pub use crate::engine::shared::config::Qwen3Config;
pub use crate::engine::shared::gen_params::Qwen3GenParams;
pub use crate::engine::shared::moe_cache_tier::MoeCacheTier;

pub use crate::engine::shared::fork_record::ForkRecord;

// step taps: what the features on the NIC cores and the capture read of a decode step
#[path = "qwen3_insight.rs"]
mod ins_rt;

/// The step-tap description of a model this engine serves (`engine::insight::TapModel`): what
/// the features on the NIC cores and the capture read of its decode steps.
pub fn tap_model(spec: &ModelSpec, kv_dtype: crate::core::kv_cache::KvDtype) -> crate::engine::insight::TapModel {
    ins_rt::tap_model(spec, kv_dtype)
}
#[path = "spec.rs"]
pub mod spec;

/// Draft width verified when several Direct Qwen3 lanes share a step.
pub(crate) const DIRECT_LANE_WIDTH: u64 = 7;

/// Family-owned Direct drafting facts shared between loaded workers and pre-load server planning.
pub(crate) const DIRECT_DRAFTING: crate::engine::shared::spec::DirectDrafting =
    crate::engine::shared::spec::DirectDrafting {
        samples: true,
        multi_lane_width: Some(DIRECT_LANE_WIDTH),
        fixed_widths: &[],
        beside_widths: None,
    };

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct;
#[cfg(all(feature = "rapid-family", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use direct::rapid;
/// The weight store of a load: the checkpoint directory's safetensors, or a GGUF model's tensors
/// under the checkpoint names (`gguf::qwen35::open_store`). Check an explicitly requested MTP
/// head before any device time, including when the config still declares a removed head.
pub(crate) fn open_weights(
    model: &std::path::Path,
    sc: Option<&spec::SpecConfig>,
    verbose: bool,
) -> Result<SafetensorsStore, String> {
    if !crate::gguf::looks_like_gguf(model) {
        let store = SafetensorsStore::open(model).map_err(|e| format!("open safetensors: {e}"))?;
        if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. })) {
            spec::mtp::check_head(|name| store.find(name).is_some())?;
        }
        return Ok(store);
    }
    let g = crate::gguf::Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?;
    if crate::gguf::qwen3::is_family(&g) {
        drop(g);
        if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. })) {
            return Err(format!(
                "--spec mtp: {} is a dense qwen3 GGUF with no MTP block",
                model.display()
            ));
        }
        return crate::gguf::qwen3::open_store(model, verbose);
    }
    drop(g);
    let (store, head) = crate::gguf::qwen35::open_store(model, verbose)?;
    if sc.is_some_and(|sc| matches!(sc.method, spec::SpecMethod::Mtp { .. }))
        && !crate::verified::qgm_has_head(head)
    {
        return Err(format!(
            "--spec mtp: {} carries no MTP block and no matching mtp*.gguf file lies beside it",
            model.display()
        ));
    }
    Ok(store)
}

// ============================================================================
// Pure Graph Builders (host-testable without HPU hardware)
// ============================================================================

/// Helper: plain `Qwen3RMSNorm` (`!norm_plus1`) or zero-centered (`norm_plus1`) using Synapse built-ins.
fn add_rmsnorm(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    w_name: &str,
    y_name: &str,
    t: u64,
) -> TensorId {
    let hid = spec.hidden;
    let eps = spec.rms_eps as f32;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let y_persist = !gb.fp8_weights() || spec.is_moe() || y_name == "h_final";
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let ir = gb.add_intermediate(format!("{y_name}_ir"), SynDataType::Float, &[1, t]);
    if spec.norm_plus1 {
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, w, y, ir, eps, true);
    } else {
        let ones = gb.get_or_add_persistent_tensor("norm_ones", SynDataType::Bf16, &[hid]);
        let yn = gb.add_intermediate(format!("{y_name}_n"), SynDataType::Bf16, &[hid, t]);
        gb.op_rms_norm_bf16(format!("{y_name}_norm"), x, ones, yn, ir, eps, false);
        let w2 = gb.add_intermediate(format!("{y_name}_w2"), SynDataType::Bf16, &[hid, 1]);
        gb.op_reshape(format!("{y_name}_wrs"), w, w2);
        gb.op_mult_bf16(format!("{y_name}_wmul"), yn, w2, y);
    }
    y
}

/// Helper: fused residual add + RMSNorm (`gaudium_fused_add_norm`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_fused_add_norm(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
) -> (TensorId, TensorId) {
    add_fused_add_norm_as(gb, spec, a, b, w_name, sum_name, y_name, t, true, true)
}

#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_as(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    a: TensorId,
    b: TensorId,
    w_name: &str,
    sum_name: &str,
    y_name: &str,
    t: u64,
    sum_persist: bool,
    y_persist: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y = if y_persist {
        gb.add_persistent_tensor(y_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(y_name, SynDataType::Bf16, &[hid, t])
    };
    let params = if spec.norm_plus1 {
        u32_params(&[t as u32])
    } else {
        u32_params(&[t as u32, 1u32])
    };
    gb.add_node(
        "gaudium_fused_add_norm",
        format!("{sum_name}_an"),
        &[a, b, w],
        &[sum, y],
        &params,
    );
    (sum, y)
}

/// Plans `gaudium_fused_add_norm_fp8` (unfused, 2-output FP8-only, or 3-output BF16+FP8).
pub(crate) fn plan_fp8_add_norm(
    gb: &NeutralGraph,
    spec: &ModelSpec,
    fused_anorm: bool,
    consumer_fp8: bool,
    needs_bf16_y: bool,
) -> crate::verified::Fp8AddNormPlan {
    crate::verified::fp8_add_norm_plan(
        gb.fp8_weights(),
        consumer_fp8,
        needs_bf16_y,
        fused_anorm && !spec.is_moe(),
        spec.norm_plus1,
        true,
        spec.hidden,
        256,
        6144,
    )
}

/// Whether the graph + model support `gaudium_gdn_post_fp8` (default 27B GDN shape, SiLU gate, FP8).
pub(crate) fn can_fuse_gdn_post_fp8(
    gb: &NeutralGraph,
    spec: &ModelSpec,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 =
        spfx == wpfx && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_gdn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        spec.family == ModelFamily::Qwen35Dense && !spec.is_moe(),
        spec.gdn_k_heads,
        spec.gdn_v_heads,
        spec.gdn_k_dim,
        spec.gdn_v_dim,
        16,
        48,
        128,
        128,
        2,
    )
}

/// Whether the graph + model support `gaudium_attn_post_f32_fp8` (default 27B attention shape, FP8).
pub(crate) fn can_fuse_attn_post_fp8(
    gb: &NeutralGraph,
    spec: &ModelSpec,
    slot_count: usize,
    spfx: &str,
    wpfx: &str,
) -> bool {
    let consumer_fp8 = slot_count == 1
        && spfx == wpfx
        && super::fp8_graph::is_fp8_matrix(&format!("{wpfx}W_o"));
    crate::verified::fp8_attn_post_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        !spec.is_moe(),
        spec.head_dim,
        spec.n_kv_heads,
        spec.n_heads,
        256,
        4,
        24,
    )
}

/// Fused residual add + RMSNorm + FP8 activation cast.
/// When `write_y` is true, writes both BF16 `y_site` (for BF16 consumers such as `W_ba`) and
/// FP8 `{y_site}_xq`, returning `(sum, y)`. When false, writes only `(sum, {y_site}_xq)` and
/// returns `(sum, y_xq)`.
#[allow(clippy::too_many_arguments)]
fn add_fused_add_norm_fp8(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    res: TensorId,
    w_name: &str,
    sum_name: &str,
    y_site: &str,
    t: u64,
    sum_persist: bool,
    write_y: bool,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let w = gb.get_or_add_persistent_tensor(w_name, SynDataType::Bf16, &[hid]);
    let cs = gb.get_or_add_persistent_tensor(format!("{y_site}_cs"), SynDataType::Float, &[1]);
    let sum = if sum_persist {
        gb.add_persistent_tensor(sum_name, SynDataType::Bf16, &[hid, t])
    } else {
        gb.add_intermediate(sum_name, SynDataType::Bf16, &[hid, t])
    };
    let y_xq = gb.add_intermediate(format!("{y_site}_xq"), SynDataType::Fp8_143, &[hid, t]);
    let params = u32_params(&[t as u32]);
    if write_y {
        let y = gb.add_intermediate(y_site, SynDataType::Bf16, &[hid, t]);
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y, y_xq],
            &params,
        );
        (sum, y)
    } else {
        gb.add_node(
            "gaudium_fused_add_norm_fp8",
            format!("{sum_name}_an"),
            &[x, res, w, cs],
            &[sum, y_xq],
            &params,
        );
        (sum, y_xq)
    }
}

pub(crate) use crate::engine::shared::wave_graph::{add_linear_bf16, add_linear_bf16_interm};

/// Shared post-attention residual + norm + SwiGLU MLP + tail residual (+ optional fused next norm).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_post_and_mlp(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    attn: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let keep_moe = spec.is_moe();
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let h2_consumer_fp8 = super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_gate"))
        && super::fp8_graph::is_fp8_matrix(&format!("{lpfx}W_up"));
    let h2_plan = plan_fp8_add_norm(gb, spec, fused_anorm, h2_consumer_fp8, spec.is_moe());

    let (x2, h2) = if crate::verified::fp8_anorm_is_fused(h2_plan) {
        add_fused_add_norm_fp8(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            false,
            crate::verified::fp8_anorm_writes_y(h2_plan),
        )
    } else if fused_anorm {
        add_fused_add_norm_as(
            gb,
            spec,
            x,
            attn,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}x2"),
            &format!("{lpfx}h2"),
            t,
            keep_moe,
            keep_moe || keep_cal,
        )
    } else {
        let x2 = if keep_moe {
            gb.add_persistent_tensor(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        } else {
            gb.add_intermediate(format!("{lpfx}x2"), SynDataType::Bf16, &[hid, t])
        };
        gb.op_add_bf16(format!("{lpfx}x2_add"), x, attn, x2);
        let h2 = add_rmsnorm(
            gb,
            spec,
            x2,
            &format!("{lpfx}w_post"),
            &format!("{lpfx}h2"),
            t,
        );
        (x2, h2)
    };
    gb.set_fp8_weights(fp8);

    append_mlp_body(gb, spec, x2, h2, lpfx, t, fused_anorm, wnext_norm)
}

/// SwiGLU MLP (dense or MoE) + tail residual (+ optional fused next norm), starting from `(x2, h2)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_mlp_body(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x2: TensorId,
    h2: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let inter = spec.intermediate;
    // [moe hook] router + dense-masked wide MLP + layer tail replace the dense SwiGLU MLP
    if spec.is_moe() {
        return crate::engine::moe::append_moe_mlp(
            gb,
            spec,
            x2,
            h2,
            lpfx,
            t,
            fused_anorm,
            wnext_norm,
        );
    }

    // the next layer's norm below is in the precision of its own reader
    let fp8 = gb.fp8_weights();
    gb.set_fp8_weights(fp8 && !spec.mlp_in_bf16(lpfx));
    let keep_cal = !gb.fp8_weights();
    let gate = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_gate"),
        hid,
        inter,
        t,
        &format!("{lpfx}gate"),
    );
    let up = add_linear_bf16_interm(
        gb,
        h2,
        &format!("{lpfx}W_up"),
        hid,
        inter,
        t,
        &format!("{lpfx}up"),
    );
    let act = gb.add_intermediate(format!("{lpfx}act"), SynDataType::Bf16, &[inter, t]);
    gb.op_silu_bf16(format!("{lpfx}silu"), gate, act);
    let m = if keep_cal {
        gb.add_persistent_tensor(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    } else {
        gb.add_intermediate(format!("{lpfx}m"), SynDataType::Bf16, &[inter, t])
    };
    gb.op_mult_bf16(format!("{lpfx}mul"), act, up, m);

    let mo = add_linear_bf16_interm(
        gb,
        m,
        &format!("{lpfx}W_down"),
        inter,
        hid,
        t,
        &format!("{lpfx}mo"),
    );
    gb.set_fp8_weights(fp8);
    // DeepStack: the rows of an image are added to the layer's result, so they join its last addend
    let mo = match gb.take_deep_rows() {
        Some(name) => {
            let rows = gb.add_persistent_tensor(name, SynDataType::Bf16, &[hid, t]);
            let sum = gb.add_intermediate(format!("{lpfx}mo_deep"), SynDataType::Bf16, &[hid, t]);
            gb.op_add_bf16(format!("{lpfx}deep_add"), mo, rows, sum);
            sum
        }
        None => mo,
    };

    if let Some((next_w, next_h)) = wnext_norm {
        let (next_consumer_fp8, next_needs_bf16_y) =
            match super::fp8_graph::split_layer_name(next_h) {
                Some((Some(l), "h")) => {
                    if spec.is_full_attention_layer(l) {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qg"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_k"))
                                && super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_v")),
                            false,
                        )
                    } else {
                        (
                            super::fp8_graph::is_fp8_matrix(&format!("L{l}_W_qkvz")),
                            true,
                        )
                    }
                }
                _ => (false, true),
            };
        let next_plan =
            plan_fp8_add_norm(gb, spec, fused_anorm, next_consumer_fp8, next_needs_bf16_y);
        if crate::verified::fp8_anorm_is_fused(next_plan) {
            let (out, h_next) = add_fused_add_norm_fp8(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                crate::verified::fp8_anorm_writes_y(next_plan),
            );
            return (out, Some(h_next));
        }
    }

    if fused_anorm {
        if let Some((next_w, next_h)) = wnext_norm {
            // `out` stays persistent for step taps (`L<l>_out`) and drafter taps; `h_final` stays
            // persistent for MTP chain consumers (`mtp::build_chain_step_graph_kd`, `head_scratch`),
            // while intermediate layers' `h_next` can be compiler-placed in FP8.
            let (out, h_next) = add_fused_add_norm_as(
                gb,
                spec,
                x2,
                mo,
                next_w,
                &format!("{lpfx}out"),
                next_h,
                t,
                true,
                keep_cal || next_h == "h_final",
            );
            return (out, Some(h_next));
        }
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x2, mo, out);
    (out, None)
}

/// Appends one full-attention layer (`DH = 128` plain Qwen3 OR `DH = 256` gated Qwen3.5/3.8).
#[allow(clippy::too_many_arguments)]
fn append_attn_layer(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    lpfx: &str,
    t: u64,
    nch: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let dh = spec.head_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qg, k, v) = append_attn_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_attn_core(gb, spec, qg, k, v, cursor, rope_c, rope_s, lpfx, lpfx, t, nch);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        nh * dh,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the q / K / V projections
/// of a full-attention layer over `t` rows: `(qg {qg_dim, t}, k {kv_dim, t}, v {kv_dim, t})`.
pub(crate) fn append_attn_proj(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId, TensorId) {
    let hid = spec.hidden;
    let qg_dim = spec.qg_dim();
    let kvd = spec.kv_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qg = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qg"),
        hid,
        qg_dim,
        t,
        &format!("{lpfx}qg"),
    );
    let k = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_k"),
        hid,
        kvd,
        t,
        &format!("{lpfx}k"),
    );
    let v = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_v"),
        hid,
        kvd,
        t,
        &format!("{lpfx}v"),
    );
    (qg, k, v)
}

/// The attention core of a full-attention layer over `t` rows at `cursor`: q / K / V preparation
/// (K and V written into the cache), the chunked scores over `nch` chunks, softmax, PV, the
/// combine of the chunk partials and the output gate -> `core {nh * dh, t}`. `wpfx` names the
/// layer's weights; `spfx` the core's own tensors and nodes (the cache among them): the layer's
/// prefix for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_attn_core(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    cursor: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    nch: u64,
) -> TensorId {
    let slot = AttnSlot {
        qg,
        k,
        v,
        cursor,
        rope_c,
        rope_s,
        spfx: spfx.to_string(),
        t,
    };
    append_attn_core_slots(gb, spec, &[slot], wpfx, nch)
        .pop()
        .expect("one slot")
}

/// One slot of [`append_attn_core_slots`]: its rows' projections, its cursor, its decoder RoPE
/// tables, the prefix of its tensors (its lane's caches among them) and its row count.
pub(crate) struct AttnSlot {
    pub qg: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub cursor: TensorId,
    pub rope_c: TensorId,
    pub rope_s: TensorId,
    pub spfx: String,
    pub t: u64,
}

/// The attention cores of several slots of one layer, each on its own rows, cursor and caches
/// (the kernels of [`append_attn_core`]), emitted stage by stage across the slots (every slot's
/// prep, then every slot's scores, softmax, PV, combine and gate) so that one slot's matrix
/// stage can run beside another's vector stage. One slot is [`append_attn_core`]'s graph.
/// Returns each slot's `core {nh * dh, t}`.
pub(crate) fn append_attn_core_slots(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    slots: &[AttnSlot],
    wpfx: &str,
    nch: u64,
) -> Vec<TensorId> {
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let gq = nh / nkv;
    let b = nkv * nch;

    let g_aprep = if dh == 128 {
        "gaudium_attn128_prep"
    } else {
        "gaudium_attn_prep"
    };
    let g_acomb = if dh == 128 {
        "gaudium_attn128_combine"
    } else {
        "gaudium_attn_combine"
    };
    let g_apost = if dh == 128 {
        "gaudium_attn128_post"
    } else {
        "gaudium_attn_post_f32"
    };

    let qn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}qn_w"), SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor(format!("{wpfx}kn_w"), SynDataType::Float, &[dh]);
    // [kv8] the cache dtype of this layer (q block, caches and P) and its scale table (the
    // layer's, shared by every slot)
    let kv = kv8::AttnKv::of(gb, spec, wpfx);
    let g_acomb = kv.combine_guid(g_acomb);
    let mut st: Vec<(TensorId, TensorId, TensorId, Option<TensorId>)> =
        Vec::with_capacity(slots.len());
    for sl in slots {
        let (spfx, r) = (&sl.spfx, gq * sl.t);
        let qb = gb.add_persistent_tensor(format!("{spfx}qb"), kv.dt, &[dh, r, b]);
        let kcache =
            gb.add_persistent_tensor(format!("{spfx}kcache"), kv.dt, &[dh, KV_CHUNK, b]);
        let vcache = gb.add_persistent_tensor(
            format!("{spfx}vcache"),
            kv.v_dt,
            &[kv.v_dim0(dh), KV_CHUNK, b],
        );
        // The prep kernel writes the rows of this step; the earlier rows are the context. The
        // graph compiler takes the buffer of a persistent tensor a node writes as free until
        // that node runs, and would place the scores and probabilities of an earlier layer
        // there (the intermediates declared below): the caches are kept tensors, so the graph
        // compiles with that reuse off (`gc_reuse_off`).
        gb.mark_kept(kcache);
        gb.mark_kept(vcache);
        let vscale = if kv.is_k8v4() {
            let vs = gb.add_persistent_tensor(
                format!("{spfx}vscale"),
                SynDataType::Bf16,
                &[kv.v_scale_dim0(dh), KV_CHUNK, b],
            );
            gb.mark_kept(vs);
            Some(vs)
        } else {
            None
        };
        let prep_params = u32_params(&[0u32]); // coff = 0
        let mut prep_outs = vec![qb, kcache, vcache];
        if let Some(vs) = vscale {
            prep_outs.push(vs);
        }
        gb.add_node(
            g_aprep,
            format!("{spfx}attn_prep"),
            &kv.inputs(&[sl.qg, sl.k, sl.v, qn_w, kn_w, sl.rope_c, sl.rope_s, sl.cursor]),
            &prep_outs,
            &prep_params,
        );
        st.push((qb, kcache, vcache, vscale));
    }

    // Split long contexts into chunk groups so MME (qk/pv) of one group overlaps TPC (softmax)
    // of another, and run the fastexp + pipelined softmax build (bit-identical EXPD).
    // Opt-in half-width core (`GAUDIUM_VERIFY_S16=1`, BF16 caches only via `kv_half_core_taken`):
    // BF16 scores + 128-lane EXP16 with interleaved P (no vnat on vcache).
    let s16_asked = std::env::var("GAUDIUM_VERIFY_S16").is_ok_and(|v| v == "1");
    let s16 = crate::verified::kv_half_core_taken(s16_asked, kv8::cache_dtype(spec, wpfx));
    let sdt = if s16 {
        SynDataType::Bf16
    } else {
        SynDataType::Float
    };
    let mut q_src_s: Vec<TensorId> = Vec::with_capacity(slots.len());
    for (sl, &(qb, _, _, _)) in slots.iter().zip(&st) {
        if s16 {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qs = gb.add_intermediate(format!("{spfx}qs16"), SynDataType::Bf16, &[dh, r, b]);
            gb.add_node("gaudium_attn_qs16", format!("{spfx}qs16"), &[qb], &[qs], &[]);
            q_src_s.push(qs);
        } else {
            q_src_s.push(qb);
        }
    }
    const ATTN_CORE_GROUPS: u64 = 16;
    const ATTN_CORE_MIN_SPLIT_NCH: u64 = 4;
    let max_groups = if nch < ATTN_CORE_MIN_SPLIT_NCH {
        1
    } else {
        ATTN_CORE_GROUPS
    };
    let gsz = prefill::chunk_groups(nch, max_groups);
    let mut cores = Vec::with_capacity(slots.len());
    if gsz.len() <= 1 {
        let mut scores_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, _, _)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let scores = gb.add_intermediate(format!("{spfx}scores"), sdt, &[KV_CHUNK, r, b]);
            gb.op_batch_gemm(format!("{spfx}qk"), qsrc, kcache, scores, false, true);
            scores_s.push(scores);
        }

        let mut pm_s = Vec::with_capacity(slots.len());
        for (sl, &scores) in slots.iter().zip(&scores_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let pm = gb.add_intermediate(format!("{spfx}P"), kv.p_dt, &[KV_CHUNK, r, b]);
            let stats =
                gb.add_intermediate(format!("{spfx}stats"), SynDataType::Float, &[64, 2, r, b]);
            if s16 {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32]);
                gb.add_node(
                    "gaudium_attn_softmax16",
                    format!("{spfx}softmax"),
                    &[scores, sl.cursor],
                    &[pm, stats],
                    &sm_params,
                );
            } else {
                let sm_params = u32_params(&[sl.t as u32, nch as u32, 0u32, 0u32, 1u32, 0u32]);
                gb.add_node(
                    "gaudium_attn_softmax_chunk",
                    format!("{spfx}softmax"),
                    &kv.inputs(&[scores, sl.cursor]),
                    &[pm, stats],
                    &sm_params,
                );
            }
            pm_s.push((pm, stats));
        }

        let mut part_s = Vec::with_capacity(slots.len());
        for ((sl, &(_, _, vcache, vscale)), &(pm, _)) in slots.iter().zip(&st).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let v_for_pv = if let Some(vs) = vscale {
                let vtmp =
                    gb.add_intermediate(format!("{spfx}v4dq"), SynDataType::Bf16, &[dh, KV_CHUNK, b]);
                gb.add_node(
                    "gaudium_attn_v4dq",
                    format!("{spfx}v4dq"),
                    &[vcache, vs],
                    &[vtmp],
                    &[],
                );
                vtmp
            } else {
                vcache
            };
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            gb.op_batch_gemm(format!("{spfx}pv"), pm, v_for_pv, ao_part, false, false);
            part_s.push(ao_part);
        }

        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &ao_part), &(_, stats)) in slots.iter().zip(&part_s).zip(&pm_s) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }

        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    } else {
        let mut ao_s = Vec::with_capacity(slots.len());
        for ((sl, &qsrc), &(_, kcache, vcache, vscale)) in slots.iter().zip(&q_src_s).zip(&st) {
            let (spfx, r) = (&sl.spfx, gq * sl.t);
            let qv = prefill::group_views(gb, qsrc, &format!("{spfx}qb"), kv.dt, dh, r, nkv, &gsz);
            let kvw = prefill::group_views(
                gb,
                kcache,
                &format!("{spfx}kc"),
                kv.dt,
                dh,
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vv = prefill::group_views(
                gb,
                vcache,
                &format!("{spfx}vc"),
                kv.v_dt,
                kv.v_dim0(dh),
                KV_CHUNK,
                nkv,
                &gsz,
            );
            let vsv = vscale.map(|vs| {
                prefill::group_views(
                    gb,
                    vs,
                    &format!("{spfx}vs"),
                    SynDataType::Bf16,
                    kv.v_scale_dim0(dh),
                    KV_CHUNK,
                    nkv,
                    &gsz,
                )
            });
            let mut aops = Vec::with_capacity(gsz.len());
            let mut sts = Vec::with_capacity(gsz.len());
            for (g, &n) in gsz.iter().enumerate() {
                let gp = format!("{spfx}g{g}_");
                let bg = nkv * n;
                let base_u64 = crate::verified::attn_group_token_base(
                    nch,
                    max_groups,
                    g as u64,
                    KV_CHUNK,
                );
                let base = u32::try_from(base_u64)
                    .expect("attn_group_token_base exceeds u32::MAX");
                let sc = gb.add_intermediate(format!("{gp}scores"), sdt, &[KV_CHUNK, r, bg]);
                gb.op_batch_gemm(format!("{gp}qk"), qv[g], kvw[g], sc, false, true);
                let pg = gb.add_intermediate(format!("{gp}P"), kv.p_dt, &[KV_CHUNK, r, bg]);
                let stg = gb.add_intermediate(
                    format!("{gp}stats"),
                    SynDataType::Float,
                    &[64, 2, r, bg],
                );
                if s16 {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, base, 1u32]);
                    gb.add_node(
                        "gaudium_attn_softmax16",
                        format!("{gp}softmax"),
                        &[sc, sl.cursor],
                        &[pg, stg],
                        &sm_params,
                    );
                } else {
                    let sm_params = u32_params(&[sl.t as u32, n as u32, 0u32, 0u32, 1u32, base]);
                    gb.add_node(
                        "gaudium_attn_softmax_chunk",
                        format!("{gp}softmax"),
                        &kv.inputs(&[sc, sl.cursor]),
                        &[pg, stg],
                        &sm_params,
                    );
                }
                let v_for_pv = if let Some(ref sv) = vsv {
                    let vtmp = gb.add_intermediate(
                        format!("{gp}v4dq"),
                        SynDataType::Bf16,
                        &[dh, KV_CHUNK, bg],
                    );
                    gb.add_node(
                        "gaudium_attn_v4dq",
                        format!("{gp}v4dq"),
                        &[vv[g], sv[g]],
                        &[vtmp],
                        &[],
                    );
                    vtmp
                } else {
                    vv[g]
                };
                let ag = gb.add_intermediate(
                    format!("{gp}ao_part"),
                    SynDataType::Float,
                    &[dh, r, bg],
                );
                gb.op_batch_gemm(format!("{gp}pv"), pg, v_for_pv, ag, false, false);
                aops.push(ag);
                sts.push(stg);
            }
            let ao_part =
                gb.add_intermediate(format!("{spfx}ao_part"), SynDataType::Float, &[dh, r, b]);
            let stats = gb.add_intermediate(
                format!("{spfx}stats"),
                SynDataType::Float,
                &[64, 2, r, b],
            );
            gb.op_concat(format!("{spfx}ao_cat"), &aops, ao_part, 2);
            gb.op_concat(format!("{spfx}st_cat"), &sts, stats, 3);
            let ao = gb.add_intermediate(format!("{spfx}ao"), SynDataType::Float, &[dh, r, nkv]);
            let comb_params = u32_params(&[nch as u32, 1u32]);
            gb.add_node(
                g_acomb,
                format!("{spfx}combine"),
                &[ao_part, stats],
                &[ao],
                &comb_params,
            );
            ao_s.push(ao);
        }
        for (sl, &ao) in slots.iter().zip(&ao_s) {
            let spfx = &sl.spfx;
            if can_fuse_attn_post_fp8(gb, spec, slots.len(), spfx, wpfx) {
                let cs = gb.get_or_add_persistent_tensor(
                    format!("{wpfx}core_cs"),
                    SynDataType::Float,
                    &[1],
                );
                let core_xq = gb.add_intermediate(
                    format!("{spfx}core_xq"),
                    SynDataType::Fp8_143,
                    &[nh * dh, sl.t],
                );
                gb.add_node(
                    "gaudium_attn_post_f32_fp8",
                    format!("{spfx}attn_post"),
                    &[ao, sl.qg, cs],
                    &[core_xq],
                    &[],
                );
                cores.push(core_xq);
            } else {
                let core = if gb.fp8_weights() {
                    gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[nh * dh, sl.t])
                } else {
                    gb.add_persistent_tensor(
                        format!("{spfx}core"),
                        SynDataType::Bf16,
                        &[nh * dh, sl.t],
                    )
                };
                gb.add_node(g_apost, format!("{spfx}attn_post"), &[ao, sl.qg], &[core], &[]);
                cores.push(core);
            }
        }
    }
    cores
}

/// Appends one Gated DeltaNet (`linear_attention`) layer (`Qwen3.5/3.8`).
#[allow(clippy::too_many_arguments)]
fn append_linear_layer(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    gb.set_fp8_weights(spec.fp8_weights); // [fp8 hook]
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_gdn_core(gb, spec, qkvz, ba, slot, lpfx, lpfx, t);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{lpfx}attn"),
    );

    append_post_and_mlp(gb, spec, x, attn, lpfx, t, fused_anorm, wnext_norm)
}

/// The input norm (unless fused into the previous layer: `h_pre`) and the input projections of a
/// Gated DeltaNet layer over `t` rows: `(qkvz {qkvz_dim, t}, ba {ba_dim, t})`.
pub(crate) fn append_linear_proj(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    lpfx: &str,
    t: u64,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let qkvz_dim = spec.gdn_qkvz_dim();
    let ba_dim = spec.gdn_ba_dim();
    let h = match h_pre {
        Some(h_in) => h_in,
        None => add_rmsnorm(gb, spec, x, &format!("{lpfx}w_in"), &format!("{lpfx}h"), t),
    };

    let qkvz = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_qkvz"),
        hid,
        qkvz_dim,
        t,
        &format!("{lpfx}qkvz"),
    );
    let ba = add_linear_bf16_interm(
        gb,
        h,
        &format!("{lpfx}W_ba"),
        hid,
        ba_dim,
        t,
        &format!("{lpfx}ba"),
    );
    (qkvz, ba)
}

/// The plain DeltaNet state transition, before the output norm and gate. Keeping the
/// unnormalised rows lets a K=0 slot join the replay slots for their common projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_recurrence(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    if spec.chunk_slots > 0 {
        return direct_gdn::graph::layer(gb, spec, [qkvz, ba, slot], None, wpfx, spfx, t);
    }
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in = gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, 1]);
    let cs_out = gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let cs_ckpt =
        gb.add_persistent_tensor(format!("{spfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, 1]);

    let q = gb.add_persistent_tensor(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
    let k = gb.add_persistent_tensor(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
    let v = gb.add_persistent_tensor(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
    let zero_flag = u32_params(&[0u32]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{spfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &zero_flag,
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_persistent_tensor(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
    let beta = gb.add_persistent_tensor(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{spfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in =
        gb.add_persistent_tensor(format!("{spfx}S_in"), SynDataType::Float, &[64, 256, hv, 1]);
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let s_ckpt = gb.add_persistent_tensor(
        format!("{spfx}S_ckpt"),
        SynDataType::Float,
        &[64, 256, hv, 1],
    );
    let o = gb.add_persistent_tensor(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
    gb.add_node(
        "gaudium_gdn_f32",
        format!("{spfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &zero_flag,
    );
    o
}

/// The recurrence of a Gated DeltaNet layer over `t` rows: the causal conv (its state `cs_in` ->
/// `cs_out`), the gates, the gated delta rule (state `S_in` -> `S_out`, both read and written at
/// checkpoint slot `slot`) and the gated norm -> `core {hv * dl, t}`. `wpfx` names the layer's
/// weights; `spfx` the core's own tensors and nodes (the states among them): the layer's prefix
/// for one stream, one prefix per lane in a batched step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_core(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    if spec.chunk_slots > 0 && t == 1 {
        let cursor = gb.get_or_add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
        let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
        direct_gdn::graph::one(gb, spec, [qkvz, ba, slot, cursor], None, spec.chunk_slots, wpfx, spfx, None, core);
        return core;
    }
    let o = append_gdn_recurrence(gb, spec, qkvz, ba, slot, wpfx, spfx, t);
    let zero_flag = u32_params(&[0u32]);
    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    if can_fuse_gdn_post_fp8(gb, spec, spfx, wpfx) {
        let cs = gb.get_or_add_persistent_tensor(
            format!("{wpfx}core_cs"),
            SynDataType::Float,
            &[1],
        );
        let core_xq =
            gb.add_intermediate(format!("{spfx}core_xq"), SynDataType::Fp8_143, &[hv * dl, t]);
        gb.add_node(
            "gaudium_gdn_post_fp8",
            format!("{spfx}gdn_post"),
            &[o, qkvz, norm_w, cs],
            &[core_xq],
            &zero_flag,
        );
        return core_xq;
    }
    let core = gb.add_persistent_tensor(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
    gb.add_node(
        "gaudium_gdn_post",
        format!("{spfx}gdn_post"),
        &[o, qkvz, norm_w],
        &[core],
        &zero_flag,
    );
    core
}

/// Builds the embedding gather graph `g_qwen_embed_T{t}`: `ids {T}` -> `x0 {HID, T}`.
pub fn build_embed_graph(spec: &ModelSpec, t: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_embed_T{t}"));
    let table =
        gb.add_persistent_tensor("embed_table", SynDataType::Bf16, &[spec.hidden, spec.vocab]);
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let x0 = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x0, 1);
    gb
}

/// Builds the generic single-layer full-attention prefill graph `g_qwen_attn_T{t}_C{nch}`.
pub fn build_prefill_attn_layer_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_attn_T{t}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let _ = append_attn_layer(
        &mut gb, spec, x_in, None, cursor, rope_c, rope_s, "L_", t, nch, false, None,
    );
    gb
}

/// Builds the generic single-layer Gated DeltaNet prefill graph `g_qwen_lin_T{t}`.
pub fn build_prefill_linear_layer_graph(
    spec: &ModelSpec,
    t: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("g_qwen_lin_T{t}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let x_in = gb.add_persistent_tensor("x_in", SynDataType::Bf16, &[spec.hidden, t]);
    // `[state slot 0, valid rows]`: the conv prep and the recurrence stop at the valid rows, so a
    // tile padded past the prompt's end leaves the states as its prompt rows do
    let slot = gb.get_or_add_persistent_tensor("pf_rows", SynDataType::Int32, &[2]);
    let _ = append_linear_layer(&mut gb, spec, x_in, None, slot, "L_", t, false, None);
    gb
}

/// Neutral monolithic `n_layers`-deep decode step graph `g_qwen_step_C{nch}` (`T = 1`).
pub(crate) fn build_decode_step_graph_ir(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> NeutralGraph {
    build_decode_step_graph_as_ir(spec, lmax, nch, elf_hashes, false)
}

/// Builds the monolithic `n_layers`-deep decode step graph `g_qwen_step_C{nch}` (`T = 1`)
/// supporting both pure full-attention (`Qwen3-8B`) and hybrid GDN + attention (`Qwen3.8-27B`).
pub fn build_decode_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_decode_step_graph_as_ir(spec, lmax, nch, elf_hashes, false).into()
}

fn build_decode_step_graph_as_ir(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> NeutralGraph {
    let mut gb = NeutralGraph::new(if sampled {
        format!("g_qwen_sstep_C{nch}")
    } else {
        format!("g_qwen_step_C{nch}")
    });
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[1]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let slot = if spec.n_linear_layers() > 0 {
        Some(gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]))
    } else {
        None
    };

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, 1]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let next_w_owned;
        let next_h_owned;
        let wnext = if l + 1 < n_layers {
            next_w_owned = format!("L{}_w_in", l + 1);
            next_h_owned = format!("L{}_h", l + 1);
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        } else {
            next_w_owned = "w_final".to_string();
            next_h_owned = "h_final".to_string();
            Some((next_w_owned.as_str(), next_h_owned.as_str()))
        };

        let (out_x, next_h) = if spec.is_full_attention_layer(l) {
            append_attn_layer(
                &mut gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, 1, nch, true, wnext,
            )
        } else {
            append_linear_layer(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("zero_slot allocated"),
                &lpfx,
                1,
                true,
                wnext,
            )
        };
        x = out_x;
        h_pre = next_h;
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, 1, "logits", true);
    if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, 1, &at, "tokens");
        return gb;
    }
    let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, 1]);
    gb.op_argmax_bf16("argmax", logits, tokens, 0);
    gb
}

/// The itemised device memory of a load of `max_ctx` positions with one lane and no drafter, and its total,
/// with FP8 weights where `spec` has them.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn hbm_plan_report(spec: &ModelSpec, max_ctx: u64) -> Result<(crate::engine::mem_report::MemReport, u64), String> {
    let report = direct::plain_report(spec, max_ctx)?;
    let total = report.total_bytes();
    Ok((report, total))
}

pub(crate) use crate::engine::shared::wave_names::is_weight_or_table;

#[cfg(test)]
pub(crate) fn is_kv_tensor(name: &str) -> bool {
    name.ends_with("_kcache") || name.ends_with("_vcache") || name.ends_with("_vscale")
}

pub(crate) fn is_generic_layer_weight(name: &str) -> bool {
    // [moe/fp8 hook] the generic per-layer names of the extra layer weights
    if name
        .strip_prefix("L_")
        .is_some_and(crate::engine::moe::is_ext_layer_weight)
    {
        return true;
    }
    matches!(
        name,
        "L_w_in"
            | "L_w_post"
            | "L_W_qg"
            | "L_W_k"
            | "L_W_v"
            | "L_qn_w"
            | "L_kn_w"
            | "L_W_qkvz"
            | "L_W_ba"
            | "L_conv_w"
            | "L_conv_b"
            | "L_A_log"
            | "L_dt_bias"
            | "L_norm_w"
            | "L_W_o"
            | "L_W_gate"
            | "L_W_up"
            | "L_W_down"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen3_8b_spec() -> ModelSpec {
        let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    fn qwen38_27b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn qwen3_8b_graphs_build_and_fingerprint_deterministically() {
        let spec = qwen3_8b_spec();
        spec.validate().unwrap();
        let elfs = vec![("GAUDIUM_A128PREP_G8Q4_ELF".into(), "deadbeef".into())];

        let emb = build_embed_graph(&spec, 16);
        let pf = build_prefill_attn_layer_graph(&spec, 16, 4096, 1, &elfs);
        let step1 = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let step2 = build_decode_step_graph(&spec, 4096, 1, &elfs);

        assert_eq!(step1.fingerprint("1.24.2"), step2.fingerprint("1.24.2"));
        assert_ne!(pf.fingerprint("1.24.2"), step1.fingerprint("1.24.2"));
        assert_eq!(emb.persistent_tensor_specs().len(), 3);

        let kv_count = step1
            .persistent_tensor_specs()
            .iter()
            .filter(|t| is_kv_tensor(&t.0))
            .count();
        assert_eq!(kv_count, 72); // 36 layers * (kcache + vcache)
    }

    #[test]
    fn qwen38_27b_hybrid_graphs_cover_48_gdn_and_16_attn_layers() {
        let spec = qwen38_27b_spec();
        spec.validate().unwrap();
        assert_eq!(spec.n_full_attention_layers(), 16);
        assert_eq!(spec.n_linear_layers(), 48);

        let elfs = vec![("GAUDIUM_GDNS_ELF".into(), "cafebabe".into())];
        let pf_lin = build_prefill_linear_layer_graph(&spec, 32, &elfs);
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_in"));
        assert!(pf_lin
            .persistent_tensor_specs()
            .iter()
            .any(|t| t.0 == "L_S_out"));

        let step = build_decode_step_graph(&spec, 4096, 1, &elfs);
        let specs = step.persistent_tensor_specs();
        let kv_count = specs.iter().filter(|t| is_kv_tensor(&t.0)).count();
        let gdn_s_in = specs.iter().filter(|t| t.0.ends_with("_S_in")).count();
        let gdn_cs_in = specs.iter().filter(|t| t.0.ends_with("_cs_in")).count();
        assert_eq!(kv_count, 32); // 16 full-attention layers * 2
        assert_eq!(gdn_s_in, 48); // 48 linear-attention layers
        assert_eq!(gdn_cs_in, 48);
    }

    #[test]
    fn fp8_fused_kernel_eligibility_pins_current_shapes() {
        use crate::verified::Fp8AddNormPlan;

        let mut gb_fp8 = GraphBuilder::new("test_fp8");
        gb_fp8.set_fp8_weights(true);
        let gb_bf16 = GraphBuilder::new("test_bf16");

        let spec27 = qwen38_27b_spec();
        let spec8 = qwen3_8b_spec();

        // Fused add-norm + FP8 cast plan: 2-output vs 3-output vs unfused.
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormOnly {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, true, true),
            Fp8AddNormPlan::Fp8AnormBoth {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, true, false, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec27, false, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_bf16, &spec27, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &spec8, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {} // norm_plus1 == false
        );

        let mut unaligned = spec27.clone();
        unaligned.hidden = 5120 + 64;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &unaligned, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut too_wide = spec27.clone();
        too_wide.hidden = 6400;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &too_wide, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        let mut moe = spec27.clone();
        moe.n_experts = 128;
        assert_eq!(
            plan_fp8_add_norm(&gb_fp8, &moe, true, true, false),
            Fp8AddNormPlan::Fp8AnormNone {}
        );

        // Fused GDN post + FP8 cast: accepts 27B dense Qwen3.5 FP8 on L<l>_, rejects M_/mismatch/BF16.
        assert!(can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "S0_L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec27, "M_", "M_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_bf16, &spec27, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &spec8, "L0_", "L0_"));
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &moe, "L0_", "L0_"));

        let mut bad_gdn_v = spec27.clone();
        bad_gdn_v.gdn_v_heads = 32;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_v, "L0_", "L0_"));

        let mut bad_gdn_kdim = spec27.clone();
        bad_gdn_kdim.gdn_k_dim = 64;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &bad_gdn_kdim, "L0_", "L0_"));

        let mut odd_gdn_v = spec27.clone();
        odd_gdn_v.gdn_v_heads = 47;
        assert!(!can_fuse_gdn_post_fp8(&gb_fp8, &odd_gdn_v, "L0_", "L0_"));

        // Fused attention post + FP8 cast: accepts 27B single-slot L<l>_ FP8, rejects M_/multi-slot/BF16.
        assert!(can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "M_", "M_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 2, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 0, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec27, 1, "S0_L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_bf16, &spec27, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &spec8, 1, "L3_", "L3_"));
        assert!(!can_fuse_attn_post_fp8(&gb_fp8, &moe, 1, "L3_", "L3_"));
    }
}

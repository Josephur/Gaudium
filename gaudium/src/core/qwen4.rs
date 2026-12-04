//! Safe Rust Shell wrappers around the verified Qwen4-MoE, general MoE shared-expert,
//! host-backed N-gram PLE, Qwen Sparse Attention (QSA), and DFlash2 bounds (`verified/qwen4.bend`).

use crate::verified::{
    q4_attn_group, q4_dflash2_heads_valid, q4_dflash2_proj_dim, q4_dflash2_tap_in_bounds,
    q4_hc_dims_valid, q4_hc_fold_exact, q4_hc_stream_dim,
    q4_moe_device_inter, q4_moe_shared_valid, q4_moe_wide_inter, q4_mtp_draft_vocab_ok,
    q4_mtp_drafts_fit, q4_mtp_gate_width, q4_mtp_layers_ok, q4_mtp_slack_rows, q4_ple_bounds_ok,
    q4_ple_conv_state_len, q4_ple_dims_valid, q4_ple_in_shard, q4_ple_layer_id_valid,
    q4_ple_layer_idx, q4_ple_shard_of, q4_qsa_complete_groups, q4_qsa_dims_valid, q4_qsa_proj_dim,
    q4_qsa_gather_slots, q4_qsa_tail_len, q4_qsa_use_sparse, q4_vision_rope_hi,
};

/// Validated hyper-connection stream width (`hc_count * hidden`).
pub fn validate_q4_hc(hc_count: u64, hc_lowrank: u64, hidden: u64) -> Result<u64, String> {
    if !q4_hc_dims_valid(hc_count, hc_lowrank, hidden) {
        return Err(format!(
            "invalid Qwen4 hyper-connection dims: hc_count={hc_count}, hc_lowrank={hc_lowrank}, hidden={hidden}"
        ));
    }
    if !q4_hc_fold_exact(hc_count) {
        return Err(format!(
            "unsupported Qwen4 hc_count={hc_count}: the packer folds 1/hc_count into BF16 weights, which is exact only for a power of two (at most 64)"
        ));
    }
    q4_hc_stream_dim(hc_count, hidden)
        .ok_or_else(|| format!("Qwen4 hyper-connection stream width overflow: {hc_count} * {hidden}"))
}

/// Validates Qwen4 PLE n-gram & dilated-conv geometry and returns the rolling conv state length.
pub fn validate_q4_ple(
    ple_embed_dim: u64,
    ngram_size: u64,
    heads_per_ngram: u64,
    conv_k: u64,
) -> Result<u64, String> {
    let ok = q4_ple_dims_valid(ple_embed_dim, ngram_size, heads_per_ngram, conv_k).unwrap_or(false);
    if !ok {
        return Err(format!(
            "invalid Qwen4 PLE dims: ple_embed_dim={ple_embed_dim}, ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, conv_k={conv_k}"
        ));
    }
    q4_ple_conv_state_len(conv_k, ngram_size).ok_or_else(|| {
        format!("Qwen4 PLE conv state length overflow: ({conv_k}-1) * {ngram_size}")
    })
}

/// Verified shard index and within-shard row offset for a flat n-gram row index.
pub fn resolve_q4_ple_shard(row: u64, split_parts: u64, shard_rows: u64) -> Result<(u64, u64), String> {
    if !q4_ple_bounds_ok(row, split_parts, shard_rows) {
        return Err(format!(
            "PLE n-gram row {row} out of shard bounds (split_parts={split_parts}, shard_rows={shard_rows})"
        ));
    }
    Ok((q4_ple_shard_of(row, shard_rows), q4_ple_in_shard(row, shard_rows)))
}

/// Validated 1-based PLE layer ID converted to a 0-based decoder layer index (`< n_layers`).
pub fn validate_q4_ple_layer_id(ple_id: u64, n_layers: u64) -> Result<usize, String> {
    if !q4_ple_layer_id_valid(ple_id, n_layers) {
        return Err(format!(
            "invalid Qwen4 ple_layer_id={ple_id} for model with {n_layers} layers (must be in 1..={n_layers})"
        ));
    }
    Ok(q4_ple_layer_idx(ple_id) as usize)
}

/// Verified QSA gather buffer slot count (`align_up(4 * nblk + 4, 128)`).
pub fn qsa_gather_slots_checked(nblk: u64) -> Option<u64> {
    q4_qsa_gather_slots(nblk)
}

/// Validates Qwen Sparse Attention (QSA) indexer dimensions.
pub fn validate_q4_qsa(
    n_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary_dim: u64,
    budget: u64,
    compress_ratio: u64,
) -> Result<(), String> {
    if !q4_qsa_dims_valid(n_heads, kv_heads, head_dim, rotary_dim, budget, compress_ratio) {
        return Err(format!(
            "invalid Qwen4 QSA dims: n_heads={n_heads}, kv_heads={kv_heads}, head_dim={head_dim}, rotary_dim={rotary_dim}, budget={budget}, compress_ratio={compress_ratio}"
        ));
    }
    Ok(())
}

/// Verified QSA compression partition: `(complete_groups, tail_len)`.
pub fn qsa_partition(valid_tokens: u64, compress_ratio: u64) -> (u64, u64) {
    (
        q4_qsa_complete_groups(valid_tokens, compress_ratio),
        q4_qsa_tail_len(valid_tokens, compress_ratio),
    )
}

/// Returns `true` iff the visible causal prefix exceeds the QSA token budget and requires sparse pruning.
pub fn qsa_use_sparse(valid_tokens: u64, budget: u64) -> bool {
    q4_qsa_use_sparse(valid_tokens, budget)
}

/// Validates independent MoE shared-expert intermediate width (`0` = no shared expert, else multiple of 128).
pub fn validate_moe_shared(shared_inter: u64) -> Result<(), String> {
    if !q4_moe_shared_valid(shared_inter) {
        return Err(format!(
            "invalid MoE shared_expert_intermediate_size={shared_inter} (must be 0 or a multiple of 128)"
        ));
    }
    Ok(())
}

/// Verified wide MoE MLP channel count (`n_experts * moe_inter + shared_inter`).
pub fn moe_wide_inter_checked(n_experts: u64, moe_inter: u64, shared_inter: u64) -> Option<u64> {
    q4_moe_wide_inter(n_experts, moe_inter, shared_inter)
}

/// Verified device dense-GEMM MLP channel count (`shared_inter` when routed, else wide).
pub fn moe_device_inter_checked(
    routed: bool,
    n_experts: u64,
    moe_inter: u64,
    shared_inter: u64,
) -> Option<u64> {
    q4_moe_device_inter(routed, n_experts, moe_inter, shared_inter)
}

/// Validates DFlash2 drafter attention head geometry (`16Q/2KV/128D`, `32Q/8KV/128D`, etc.).
pub fn validate_dflash2_heads(n_heads: u64, n_kv_heads: u64, head_dim: u64) -> Result<(), String> {
    if !q4_dflash2_heads_valid(n_heads, n_kv_heads, head_dim) {
        return Err(format!(
            "unsupported DFlash2 head geometry: n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
        ));
    }
    Ok(())
}

/// Verified width of a DFlash2 drafter projection over `heads` heads of `head_dim` channels
/// (`None` on overflow).
pub fn dflash2_proj_dim(heads: u64, head_dim: u64) -> Option<u64> {
    q4_dflash2_proj_dim(heads, head_dim)
}

/// Verified count of query heads sharing one KV head (the trunk, the MTP head and the DFlash2
/// drafter).
pub fn attn_group(n_heads: u64, n_kv_heads: u64) -> u64 {
    q4_attn_group(n_heads, n_kv_heads)
}

/// Verified width of the QSA indexer's joint query/key projection (`None` on overflow).
pub fn qsa_proj_dim(n_heads: u64, kv_heads: u64, head_dim: u64) -> Option<u64> {
    q4_qsa_proj_dim(n_heads, kv_heads, head_dim)
}

/// Validates every DFlash2 target layer tap index is strictly below `n_layers`.
pub fn validate_dflash2_taps(taps: &[u64], n_layers: u64) -> Result<(), String> {
    if taps.is_empty() {
        return Err("DFlash2 target_layer_ids must not be empty".to_owned());
    }
    for &id in taps {
        if !q4_dflash2_tap_in_bounds(id, n_layers) {
            return Err(format!(
                "DFlash2 target_layer_id {id} out of range for target with {n_layers} layers"
            ));
        }
    }
    Ok(())
}

/// Validates a Qwen4 checkpoint's MTP layer count against the engine's supported cap.
pub fn validate_q4_mtp_layers(mtp_layers: u64, max_layers: u64) -> Result<(), String> {
    if !q4_mtp_layers_ok(mtp_layers, max_layers) {
        return Err(format!(
            "Qwen4Engine --spec mtp: checkpoint has {mtp_layers} MTP layer(s); supported range is 1..={max_layers}"
        ));
    }
    Ok(())
}

/// Validates an MTP draft chain length `kd` against the engine cap and fresh-window capacity.
pub fn validate_q4_mtp_drafts(kd: u64, max_drafts: u64, fresh_slots: u64) -> Result<(), String> {
    if !q4_mtp_drafts_fit(kd, max_drafts, fresh_slots) {
        return Err(format!(
            "Qwen4Engine --spec mtp: draft count {kd} does not fit engine cap {max_drafts} and fresh window {fresh_slots}"
        ));
    }
    Ok(())
}

/// Verified position slack rows past `max_ctx` needed by an MTP step of at most `k_max` drafts.
pub fn q4_mtp_slack_rows_checked(k_max: u64) -> Option<u64> {
    q4_mtp_slack_rows(k_max)
}

/// Validates an MTP draft-vocabulary size (`0` = full `lm_head`, or a 128-aligned subset <= `vocab`).
pub fn validate_q4_mtp_draft_vocab(nvd: u64, vocab: u64) -> Result<(), String> {
    if !q4_mtp_draft_vocab_ok(nvd, vocab) {
        return Err(format!(
            "--draft-vocab {nvd}: must be 0 or a multiple of 128 at most the vocabulary ({vocab})"
        ));
    }
    Ok(())
}

/// Verified verify-width selection for the opt-in MTP gate on Qwen4-MoE DFlash2.
pub fn q4_mtp_gate_width_checked(agree: bool, narrow_k: u64, wide_k: u64) -> u64 {
    q4_mtp_gate_width(agree, narrow_k, wide_k)
}

/// Exclusive upper row of the slot-indexed RoPE tables (`rope_c` / `rope_s`) rewritten for a Qwen4
/// vision request (`verified::q4_vision_rope_hi`: covers `prompt_len + max_new + margin`, capped
/// at `lmax`, refusing `u64` overflow).
pub fn q4_vision_rope_hi_checked(
    prompt_len: u64,
    max_new: u64,
    margin: u64,
    lmax: u64,
) -> Option<u64> {
    q4_vision_rope_hi(prompt_len, max_new, margin, lmax)
}

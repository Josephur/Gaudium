//! Direct-SCAL engine for the NemoChonk (Mistral 5) hybrid architecture.
//!
//! One codebase handles both single-card (`N = 1`, e.g. Nano) and multi-card pipeline
//! (`N > 1`, e.g. Flash across 4 HL-225 cards) execution. All model dimensions, block
//! patterns, head counts, expert shapes, and residual-stream widths come from
//! [`spec::NemoChonkSpec`]; no model size is hardcoded here.
//!
//! Module ownership across the NemoChonk team:
//! - `spec`, `reference`, `vision` (N1): geometry, tensor catalog, residual contract, state accounting, CPU ref, Pixtral Direct vision
//! - `block` (N4): shared block-kind interface (`plan_bytes`, programs, state, step, wide tile)
//! - `experts` (N2): MXFP4 weights & experts, routing, dense blocks, residual streams, head
//! - `recurrent`, `sparse` (N3): gated recurrence (GDP), sparse attention with indexer, 1M context
//! - `cards`, `runtime` (N4): PCI addressing, N-card placement, workers, transport, scheduler, drafter

pub mod block;
pub mod cards;
pub mod experts;
pub mod recurrent;
pub mod reference;
pub mod runtime;
pub mod sparse;
pub use crate::model_spec::nemochonk as spec;
pub mod state;
pub mod vision;

use crate::engine::insight::{self as tapl, TapModel, Unit};
use crate::engine::mem_report::MemReport;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::verified::HbmCat;

/// Step-tap geometry for NemoChonk (Mistral 5): every trunk block exposes `L{b}_out` (hidden
/// width `dim` BF16) and every Sparse MQA block exposes its query/key caches (`L{b}_qb` /
/// `L{b}_kcache`).
pub fn tap_model(spec: &ModelSpec) -> Result<TapModel, String> {
    if spec.family != ModelFamily::NemoChonk {
        return Err(format!("expected NemoChonk ModelSpec, got {:?}", spec.family));
    }
    let units = spec.n_layers;
    let attention: Vec<u64> = (0..units as usize)
        .filter(|&l| spec.is_full_attention_layer(l))
        .map(|l| l as u64)
        .collect();
    let nkv = spec.n_kv_heads.max(1);
    Ok(TapModel {
        family: "NemoChonk",
        unit: Unit::Layer,
        units,
        hidden: spec.hidden,
        hidden_stride: crate::verified::nc_bf16_row(spec.hidden),
        hidden_bf16: true,
        default_radar_unit: tapl::default_radar_unit(units, &attention),
        attention_units: attention,
        nkv,
        gq: (spec.n_heads / nkv).max(1),
        dh: spec.head_dim,
        query_order: tapl::QueryOrder::HeadGroupRows,
        kv_dtype: spec.kv_dtype,
        kv_chunk: 128,
        watchdog_unit: units.saturating_sub(1),
        hidden_name: |l| format!("L{l}_out"),
        query_name: |l| format!("L{l}_qb"),
        kcache_name: |l| format!("L{l}_kcache"),
        kstep_name: None,
    })
}

/// Builds an itemised [`MemReport`] summed across all stages of a validated [`cards::placement::PlacementPlan`].
pub fn hbm_plan_report_of_placement(plan: &cards::placement::PlacementPlan) -> (MemReport, u64) {
    report_with_readers(plan, 0)
}

pub(crate) fn report_with_readers(plan: &cards::placement::PlacementPlan, readers: u64) -> (MemReport, u64) {
    let mut report = MemReport::new();
    let weights: u64 = plan.stages.iter().map(|s| s.weights_bytes).sum();
    let kv: u64 = plan.stages.iter().map(|s| s.kv_cache_bytes).sum();
    let state: u64 = plan.stages.iter().map(|s| s.state_bytes).sum();
    let scratch: u64 = plan.stages.iter().map(|s| s.scratch_bytes).sum();
    let other: u64 = plan
        .stages
        .iter()
        .map(|s| s.activation_bytes + s.route_bytes + s.session_reserve_bytes)
        .sum();
    report.add(HbmCat::CatWeights, "target-weights", "embeddings, trunk blocks, head & MTP", weights);
    if kv > 0 {
        report.add(HbmCat::CatKv, "kv-target", "sparse MQA KV & indexer caches", kv);
    }
    if state > 0 {
        report.add(HbmCat::CatCheckpoints, "gdp-state", "GDP recurrent & causal conv states", state);
    }
    if scratch > 0 {
        report.add(HbmCat::CatScratch, "prefill-scratch", "step & tile working scratch", scratch);
    }
    if readers > 0 {
        report.add(HbmCat::CatOther, "direct-insight", "reader workspace on the owning stage", readers);
    }
    let other = other - readers;
    if other > 0 {
        report.add(HbmCat::CatOther, "session", "border spans, routes & SCAL reserves", other);
    }
    let total = report.total_bytes();
    (report, total)
}

/// Itemised Direct-SCAL HBM plan report derived from a NemoChonk [`ModelSpec`] at `max_ctx`
/// positions and `lanes` lanes (single-card or multi-card aggregate).
pub fn hbm_plan_report(
    spec: &ModelSpec,
    max_ctx: u64,
    lanes: u64,
) -> Result<(MemReport, u64), String> {
    if spec.family != ModelFamily::NemoChonk {
        return Err(format!("expected NemoChonk ModelSpec, got {:?}", spec.family));
    }
    let align128 = |n: u64| n.next_multiple_of(128);
    let d = spec.hidden;
    let lanes = lanes.max(1);
    let ctx = max_ctx.max(128);
    let n_attn = spec.n_full_attention_layers() as u64;
    let n_gdp = spec.n_layers.saturating_sub(n_attn);

    let mut report = MemReport::new();
    let embed = align128(spec.vocab * d * 2);
    report.add(HbmCat::CatWeights, "target-embed", "tok_embeddings", embed);
    if !spec.tie_word_embeddings {
        report.add(HbmCat::CatWeights, "target-lm-head", "output lm_head", align128(spec.vocab * d * 2));
    }
    let attn_w = align128(n_attn * (2 * spec.n_heads * spec.head_dim + 2 * spec.n_kv_heads * spec.head_dim) * d * 2);
    if attn_w > 0 {
        report.add(HbmCat::CatWeights, "target-attn", "sparse MQA & indexer projections", attn_w);
    }
    let ffn_w = align128(spec.n_layers * 2 * spec.intermediate * d * 2);
    if ffn_w > 0 {
        report.add(HbmCat::CatWeights, "target-mlp", "GDP, dense FFN & MoE weights", ffn_w);
    }
    let kv_per_tok = 2 * spec.n_kv_heads * spec.head_dim * 2 + 256;
    let kv = align128(n_attn * lanes * ctx * kv_per_tok);
    if kv > 0 {
        report.add(HbmCat::CatKv, "kv-target", "sparse MQA KV & indexer caches", kv);
    }
    let gdp_state = align128(n_gdp * lanes * 24 * 128 * 64 * 4);
    if gdp_state > 0 {
        report.add(HbmCat::CatCheckpoints, "gdp-state", "GDP recurrent & conv states", gdp_state);
    }
    let scratch = align128(64 * d * 12);
    report.add(HbmCat::CatScratch, "prefill-scratch", "step & tile workspace", scratch);
    report.add(
        HbmCat::CatOther,
        "session",
        "border spans & SCAL session reserves",
        cards::placement::DEFAULT_SESSION_RESERVE_BYTES,
    );
    let total = report.total_bytes();
    Ok((report, total))
}

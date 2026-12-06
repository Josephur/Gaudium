//! Byte model of the Qwen4-MoE recipes for the live record's `profile` block.
//!
//! Rebuilds the pure graph descriptions (no compile, no device) and charges their nodes with
//! `live_profile::Traffic`. The reporter caches each result by key, so a model is built once per
//! step recipe and once per prefill tile width.

use super::graphs::{
    build_q4_decode_step_graph, build_q4_embed_graph, build_q4_hc_expand_graph,
    build_q4_hc_mean_graph, build_q4_prefill_gdn_layer_graph, build_q4_prefill_ple_graph,
    build_q4_prefill_qsa_layer_graph, build_q4_spec_dflash2_step_graph,
};
use super::mtp::{build_q4_mtp_ctx_graph, build_q4_spec_mtp_step_graph_with};
use super::{classify, BufKind};
use crate::engine::qwen3::spec::dflash2::{self, DFlash2Cfg};
use crate::engine::qwen3::KV_CHUNK;
use crate::live_profile::{Kind, Traffic, TrafficRules};
use crate::model_spec::ModelSpec;
use crate::synapse::graph::GraphBuilder;

/// The data kind of a tensor, by where the engine plans it. The per-layer prefill recipes name a
/// layer's tensors generically (`L_<suffix>`, bound to every layer): they are classed as layer
/// 0's tensor of the same suffix.
fn kind(name: &str) -> Kind {
    let generic = name.strip_prefix("L_").map(|sfx| format!("L0_{sfx}"));
    match classify(generic.as_deref().unwrap_or(name)) {
        BufKind::Weight => Kind::Weight,
        BufKind::Kv => Kind::Kv,
        BufKind::Pair { .. } | BufKind::Ckpt => Kind::State,
        BufKind::Scratch => Kind::Act,
    }
}

fn rules(spec: &ModelSpec, rows: u64, nch: u64) -> TrafficRules {
    TrafficRules {
        rows,
        kv_positions: KV_CHUNK * nch,
        experts_per_row: if spec.moe_routed {
            spec.experts_per_tok
        } else {
            0
        },
    }
}

fn traffic(spec: &ModelSpec, gb: &GraphBuilder, rows: u64, nch: u64) -> Traffic {
    Traffic::from_graph_kinds(gb, rules(spec, rows, nch), &kind)
}

/// Key of a decode launch of `rows` rows: the `K = 0` step or a speculative step's width.
pub(super) fn step_key(rows: u64, speculative: bool) -> u64 {
    (rows << 1) | u64::from(speculative)
}

/// Key of a prefill tile of `t` rows whose attention runs over `nch` cache chunks, with or
/// without the drafter's taps and context pass.
pub(super) fn tile_key(t: u64, nch: u64, drafter: bool) -> u64 {
    (nch << 24) | (t << 1) | u64::from(drafter)
}

/// One `K = 0` decode launch.
pub(super) fn step(spec: &ModelSpec, lmax: u64, nch: u64) -> Traffic {
    traffic(spec, &build_q4_decode_step_graph(spec, lmax, nch, &[]), 1, nch)
}

/// One speculative step: the verify of `rows` rows and the DFlash2 drafter section.
pub(super) fn spec_step(spec: &ModelSpec, dc: &DFlash2Cfg, rows: u64, lmax: u64, nch: u64) -> Traffic {
    let gb = build_q4_spec_dflash2_step_graph(spec, dc, lmax, nch, rows, dc.block, &[]);
    traffic(spec, &gb, rows, nch)
}

/// One speculative step with the native MTP head: the verify of `rows` rows, catch-up, and
/// `kd - 1` recursive drafts.
pub(super) fn spec_mtp_step(
    spec: &ModelSpec,
    rows: u64,
    kd: u64,
    nvd: u64,
    lmax: u64,
    nch: u64,
) -> Traffic {
    let gb = build_q4_spec_mtp_step_graph_with(spec, lmax, nch, rows, kd, kd + 1, nvd, false, &[]);
    traffic(spec, &gb, rows, nch)
}

/// The launches of one prefill tile of `t` rows: embed, stream expand, one per layer, one per
/// PLE layer, and with a drafter either the DFlash2 taps + context pass or the MTP context pass.
pub(super) fn tile_launches(
    spec: &ModelSpec,
    ple_layers: &[usize],
    dc: Option<&DFlash2Cfg>,
    mtp: bool,
) -> u64 {
    let drafter = dc.map_or(u64::from(mtp), |d| d.taps.len() as u64 + 1);
    2 + spec.n_layers + ple_layers.len() as u64 + drafter
}

/// The launches of one prefill tile of `t` rows together ([`tile_launches`]).
pub(super) fn prefill_tile(
    spec: &ModelSpec,
    ple_layers: &[usize],
    t: u64,
    lmax: u64,
    nch: u64,
    dc: Option<&DFlash2Cfg>,
    mtp: bool,
) -> Traffic {
    let n_full = (0..spec.n_layers as usize)
        .filter(|&l| spec.is_full_attention_layer(l))
        .count() as f64;
    let n_lin = spec.n_layers as f64 - n_full;
    let mut total = traffic(spec, &build_q4_embed_graph(spec, t), t, nch);
    total.add(&traffic(spec, &build_q4_hc_expand_graph(spec, t), t, nch), 1.0);
    total.add(&traffic(spec, &build_q4_prefill_gdn_layer_graph(spec, t, &[]), t, nch), n_lin);
    total.add(
        &traffic(spec, &build_q4_prefill_qsa_layer_graph(spec, t, lmax, nch, &[]), t, nch),
        n_full,
    );
    if !ple_layers.is_empty() {
        let gb = build_q4_prefill_ple_graph(spec, t, &[]);
        total.add(&traffic(spec, &gb, t, nch), ple_layers.len() as f64);
    }
    if let Some(dc) = dc {
        total.add(&traffic(spec, &build_q4_hc_mean_graph(spec, t), t, nch), dc.taps.len() as f64);
        let gb = dflash2::build_ctx_graph(spec, dc, t, lmax, &[]);
        total.add(&traffic(spec, &gb, t, nch), 1.0);
    } else if mtp {
        let gb = build_q4_mtp_ctx_graph(spec, t, lmax, nch, &[]);
        total.add(&traffic(spec, &gb, t, nch), 1.0);
    }
    total
}

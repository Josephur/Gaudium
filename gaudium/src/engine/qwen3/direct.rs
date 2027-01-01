//! Synchronous Direct target and speculative programs for the dense engine.
// A contiguous prefix allows one of the two proposal heads to use a
// shorter read of the same weight bank. The target vocabulary never shrinks.
const DRAFT_PREFIX: u32 = 98_304;

mod abi;
pub mod batch;
pub mod batch_worker;
mod clear;
mod commands;
mod layout;
mod product;
mod reuse;
mod stream;
type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;
mod catalog;
mod confidence;
mod drafter;
pub(in crate::engine) use crate::engine::shared::image_rows as image;
mod nic;
pub(crate) mod sampler;
mod step;
use super::{ModelSpec, KV_CHUNK};
#[cfg(test)]
use crate::engine::qwen3::spec::dspine::DSpineCfg;
use crate::engine::qwen3::spec;
pub(crate) use drafter::Drafter;
use crate::graph::GraphBuilder;
// The 27B checkpoint's native RoPE limit. Each attention page is four
// 4,096-row KV heads. The draft is a sliding-window model.
use super::{
    direct_context_pages as whole_pages, direct_context_supported as supported_context, DIRECT_LONG_CTX as LONG,
    DIRECT_REACH as REACH,
};
const RING: u64 = 10_496;
/// The positions behind a proposal the drafter reads, and its ring holds. A drafter trained
/// without a window looks back this far too; the target itself always reads its whole context.
const LOOK_BACK: u64 = 8192;

/// Whether a load of `m` keeps BF16 keys and FP8 values: with FP8 weights, unless BF16 values are
/// asked for, where the attention has kernels for its heads.
// TODO(proof #1217): true exactly when the layout of the load has `Numbers::Values8`.
pub(crate) fn fp8_values(m: &ModelSpec) -> bool {
    use crate::{model_spec::ModelFamily, decisions::KvDtype};
    matches!(m.family, ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe)
        && m.fp8_weights
        && !m.bf16_values
        && m.kv_dtype == KvDtype::KvBf16
        && step::pages::takes_values8(m)
}

/// The positions the programs of a served context `n` are built for: one K/V page at 4,096,
/// the long programs above it, at least the native positions and above them the context itself.
fn program_context(n: u64) -> u64 {
    if n <= KV_CHUNK {
        KV_CHUNK
    } else {
        n.max(LONG)
    }
}

/// [`Drafter::plan`] of a DSpine configuration.
#[cfg(test)]
fn plan_context(dc: &mut DSpineCfg, n: u64) -> std::result::Result<(), String> {
    let mut d = Drafter::DSpine(dc.clone());
    d.plan(n)?;
    if let Drafter::DSpine(planned) = d {
        *dc = planned;
    }
    Ok(())
}

/// The programs' context of a drafter planned for at most the native positions.
#[cfg(test)]
fn context(dc: &DSpineCfg) -> u64 {
    if dc.ring == RING {
        LONG
    } else {
        KV_CHUNK
    }
}

#[cfg(test)]
fn graphs(s: &ModelSpec, dc: &DSpineCfg) -> Vec<(u32, GraphBuilder)> {
    graphs_at(s, dc, context(dc))
}

/// The programs of a DSpine planned for programs of `ctx` positions (`program_context`).
#[cfg(test)]
fn graphs_at(s: &ModelSpec, dc: &DSpineCfg, ctx: u64) -> Vec<(u32, GraphBuilder)> {
    drafter_graphs(s, &Drafter::DSpine(dc.clone()), ctx)
}

/// The programs of a drafter planned for programs of `ctx` positions (`program_context`).
fn drafter_graphs(s: &ModelSpec, dc: &Drafter, ctx: u64) -> Vec<(u32, GraphBuilder)> {
    build_graphs(s, ctx, Some(dc))
}

// TODO(proof #1217): a seed program set is the DSpine target with
// every drafter node, weight and cache removed, and nothing else changed.
/// The programs of a DFusion seed verifier. The host supplies each chain,
/// so the decode, verify and prompt graphs are the target's alone. Both
/// verify widths shape the layout: a tapped layer output stays 16 rows.
fn seed_graphs(s: &ModelSpec, ctx: u64) -> Vec<(u32, GraphBuilder)> {
    build_graphs(s, ctx, None)
}

/// The programs of a load that embeds texts: prompt tiles that end at the normed last layer. The
/// 512-row tile is there at every context, since a tile of packed texts reads no kept key. `deep`:
/// layers behind which the tiles add rows of the model's images ([`deep_rows`]).
fn embed_graphs(s: &ModelSpec, ctx: u64, deep: usize) -> Vec<(u32, GraphBuilder)> {
    let s = &emitted(s);
    [64, 128, 256, 512].map(|t| (t, tile_with(s, ctx, None, t.into(), deep))).into()
}

/// What a tile adds behind layer `layer`: a row for every image token (`VisionSpec::deepstack`), and
/// zeros in every other row.
fn deep_rows(layer: usize) -> String {
    format!("deep{layer}")
}

// TODO(proof #1217): the graphs never depend on the K/V precision: the layout sizes FP8
// caches and the lowering stores and reads them.
fn build_graphs(s: &ModelSpec, ctx: u64, dc: Option<&Drafter>) -> Vec<(u32, GraphBuilder)> {
    let s = &emitted(s);
    // Select the replay nodes by their registered kind. Each ELF is
    // authenticated separately against the Direct catalog before use.
    let hs = [(spec::replay::GDNR_ELF.to_string(), String::new())];
    let mut graphs = vec![(1, super::build_decode_step_graph(s, ctx, 1, &hs))];
    for w in [8, 16] {
        // (every verify width runs in the 16 slots of the convolution's rows)
        let g = match dc {
            Some(d) if w > d.rows() => continue,
            Some(d) => d.step(s, ctx, w.into(), 16, &hs),
            None => spec::build_spec_step_graph(s, ctx, 1, w.into(), 16, None, &hs),
        };
        graphs.push((w, g));
    }
    for t in [64, 128, 256] {
        graphs.push((t, prompt_tile(s, ctx, dc, t.into())));
    }
    // (a 512-row BF16 tile exists only as two halves of its row-wise steps)
    if ctx >= LONG && (s.fp8_weights || step::row_split()) {
        graphs.push((512, prompt_tile(s, ctx, dc, 512)));
    }
    graphs
}

/// The model as its graphs are emitted and its weights are packed: with BF16 K/V, whatever the
/// load keeps (`Layout::kv8`), with routed experts as one node, and with the recurrent state per chunk.
fn emitted(s: &ModelSpec) -> ModelSpec {
    let moe = s.is_moe();
    let recurs = s.n_full_attention_layers() < s.n_layers as usize;
    // (two slots: a step with drafts may be taken back into the chunk before the one it ends in)
    let chunk_slots = if recurs { 2 } else { 0 };
    ModelSpec { kv_dtype: crate::decisions::KvDtype::KvBf16, moe_routed: moe, direct_experts: moe, chunk_slots, ..s.clone() }
}

fn prompt_tile(s: &ModelSpec, ctx: u64, dc: Option<&Drafter>, rows: u64) -> GraphBuilder {
    tile_with(s, ctx, dc, rows, 0)
}

fn tile_with(s: &ModelSpec, ctx: u64, dc: Option<&Drafter>, rows: u64, deep: usize) -> GraphBuilder {
    use crate::graph::DataType::{Bf16, Float, Int32};

    let mut g = GraphBuilder::new("direct_prompt".to_owned());
    let table = g.add_persistent_tensor("embed_table", Bf16, &[s.hidden, s.vocab]);
    let ids = g.add_persistent_tensor("ids", Int32, &[rows]);
    let cursor = g.add_persistent_tensor("cursor", Int32, &[1]);
    let c = g.add_persistent_tensor("rope_c", Float, &[128, ctx]);
    let r = g.add_persistent_tensor("rope_s", Float, &[128, ctx]);
    let slot = g.add_persistent_tensor("pf_rows", Int32, &[2]);
    let mut x = g.add_persistent_tensor("x0", Bf16, &[s.hidden, rows]);
    g.op_gather_bf16("embed", table, ids, x, 1);
    let mut norm = None;
    let mut taps = Vec::new();
    for l in 0..s.n_layers as usize {
        let lp = format!("L{l}_");
        let (wn, hn) = if l + 1 == s.n_layers as usize {
            ("w_final".to_string(), "h_final".to_string())
        } else {
            (format!("L{}_w_in", l + 1), format!("L{}_h", l + 1))
        };
        let next = Some((wn.as_str(), hn.as_str()));
        g.set_deep_rows((l < deep).then(|| deep_rows(l)));
        (x, norm) = if s.is_full_attention_layer(l) {
            super::append_attn_layer(&mut g, s, x, norm, cursor, c, r, &lp, rows, 1, true, next)
        } else {
            super::append_linear_layer(&mut g, s, x, norm, slot, &lp, rows, true, next)
        };
        taps.push(x);
    }
    // A seed has no drafter context: the tile ends at the target's last layer.
    let Some(dc) = dc else { return g };
    let hs = dc.taps().iter().map(|&l| taps[l]).collect::<Vec<_>>();
    let depth = g.add_persistent_tensor("sp_depth", Int32, &[rows]);
    let fix = g.add_persistent_tensor("df_nofix", Int32, &[2]);
    let rc = g.add_persistent_tensor("rope128_c", Float, &[128, ctx + 256]);
    let rs = g.add_persistent_tensor("rope128_s", Float, &[128, ctx + 256]);
    dc.context(&mut g, &hs, rows, cursor, depth, fix, [rc, rs], ctx);
    g
}
use crate::engine::direct_fp8::CastShape;

mod engine;
mod geometry;
mod halves;
mod rotate;
#[cfg(feature = "rapid-family")]
pub(crate) use runtime::rapid;
mod runtime;
mod sides;
pub(crate) const LANE_KEPT: u64 = batch::KEPT;
pub(crate) use engine::serving_lanes;
pub use engine::{load, seed_width, serving_bytes};
pub(crate) use engine::{admit_load, admitted_formats, qualify as qualify_target};
#[cfg(test)]
pub(crate) use engine::loaded_spec_info_for_test;
use engine::{Ask, Event, Load, Prepared, Request};
mod readout;
pub(crate) use engine::{
    label,
    descriptor, kept_config, with_commands, load_with_transport, park_told, plain_descriptor, plain_report, request_widths, seed_descriptor,
    seed_request_widths, serving_plans,
};
pub use nic::nic_profile;
pub(crate) use nic::{plan as plan_taps, preflight};
pub(crate) use readout::Readout;
#[cfg(test)]
mod tests;

//! Synchronous Direct target and speculative programs for the dense engine.
// A contiguous prefix allows one of the two proposal heads to use a
// shorter read of the same weight bank. The target vocabulary never shrinks.
const DRAFT_PREFIX: u32 = 98_304;

mod abi;
pub mod batch;
pub mod batch_worker;
mod checkpoint;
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
mod image;
mod nic;
pub(crate) mod sampler;
mod step;
use super::{ModelSpec, KV_CHUNK};
use crate::engine::qwen3::spec::{self, dspine::DSpineCfg};
use crate::synapse::graph::GraphBuilder;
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

/// The positions the programs of a served context `n` are built for: one K/V page at 4,096,
/// the long programs above it, at least the native positions and above them the context itself.
fn program_context(n: u64) -> u64 {
    if n <= KV_CHUNK {
        KV_CHUNK
    } else {
        n.max(LONG)
    }
}

// TODO(rusty-bends-overhaul): a ring retains the draft window, three
// 512-row prefix marks, a pending prompt tile and the softmax guard.
/// Plan the drafter of a served context `n` for its programs (any whole number of pages: the
/// memory plan decides whether it fits, the load whether paged attention reaches it).
fn plan_context(dc: &mut DSpineCfg, n: u64) -> std::result::Result<(), String> {
    if !whole_pages(n) {
        return Err(format!("unsupported Direct Qwen3.8 context {n}: a multiple of {KV_CHUNK}"));
    }
    let n = program_context(n);
    let long = n > KV_CHUNK;
    dc.window = dc.window.min(LOOK_BACK);
    dc.plan_context(n, if long { 3 * 512 + 512 } else { 16 }, true);
    if (long && (dc.window != LOOK_BACK || dc.ring != RING)) || (!long && dc.ring != 0) {
        return Err("incompatible Direct DSpine window".into());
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

/// The programs of a drafter planned for programs of `ctx` positions (`program_context`).
fn graphs_at(s: &ModelSpec, dc: &DSpineCfg, ctx: u64) -> Vec<(u32, GraphBuilder)> {
    build_graphs(s, ctx, Some(dc))
}

// TODO(rusty-bends-overhaul): a seed program set is the DSpine target with
// every drafter node, weight and cache removed, and nothing else changed.
/// The programs of a DFusion seed verifier. The host supplies each chain,
/// so the decode, verify and prompt graphs are the target's alone. Both
/// verify widths shape the layout: a tapped layer output stays 16 rows.
fn seed_graphs(s: &ModelSpec, ctx: u64) -> Vec<(u32, GraphBuilder)> {
    build_graphs(s, ctx, None)
}

// TODO(rusty-bends-overhaul): the graphs never depend on the K/V precision: the layout sizes FP8
// caches and the lowering stores and reads them.
fn build_graphs(s: &ModelSpec, ctx: u64, dc: Option<&DSpineCfg>) -> Vec<(u32, GraphBuilder)> {
    let s = &emitted(s);
    // Select the replay nodes by their registered kind. Each ELF is
    // authenticated separately against the Direct catalog before use.
    let hs = [(spec::replay::GDNR_ELF.to_string(), String::new())];
    let mut graphs = vec![(1, super::build_decode_step_graph(s, ctx, 1, &hs))];
    for w in [8, 16] {
        graphs.push((
            w,
            spec::build_spec_step_graph(s, ctx, 1, w.into(), 16, dc, &hs),
        ));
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
/// load keeps (`Layout::kv8`).
fn emitted(s: &ModelSpec) -> ModelSpec {
    ModelSpec { kv_dtype: crate::verified::KvDtype::KvBf16, ..s.clone() }
}

fn prompt_tile(s: &ModelSpec, ctx: u64, dc: Option<&DSpineCfg>, rows: u64) -> GraphBuilder {
    use crate::synapse::ffi::SynDataType::{Bf16, Float, Int32};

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
        (x, norm) = if s.is_full_attention_layer(l) {
            super::append_attn_layer(&mut g, s, x, norm, cursor, c, r, &lp, rows, 1, true, next)
        } else {
            super::append_linear_layer(&mut g, s, x, norm, slot, &lp, rows, true, next)
        };
        taps.push(x);
    }
    // A seed has no drafter context: the tile ends at the target's last layer.
    let Some(dc) = dc else { return g };
    let hs = dc.taps.iter().map(|&l| taps[l]).collect::<Vec<_>>();
    let depth = g.add_persistent_tensor("sp_depth", Int32, &[rows]);
    let fix = g.add_persistent_tensor("df_nofix", Int32, &[2]);
    let rc = g.add_persistent_tensor("rope128_c", Float, &[128, ctx + 256]);
    let rs = g.add_persistent_tensor("rope128_s", Float, &[128, ctx + 256]);
    spec::dspine::append_ctx_pass(&mut g, dc, &hs, rows, cursor, depth, fix, rc, rs, ctx);
    g
}
const LANES: [u32; 5] = [4096, 2048, 1024, 512, 256];
const TPC_ENGINES: u32 = 24;

// TODO(rusty-bends-overhaul): the cast's complete vectors exactly cover the input.
/// How the site cast walks `{k, rows}`: as `vectors` dense rows of `lanes` elements, a box of
/// `box_rows` of them per TPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CastShape {
    pub lanes: u32,
    pub vectors: u32,
    pub box_rows: u32,
}

/// The widest cast vector that divides `k`. The cast scale is one value, so any division of
/// the activation into equal vectors gives the same codes.
fn cast_shape(rows: u32, k: u32) -> Result<CastShape> {
    let lanes = LANES
        .into_iter()
        .find(|&l| k != 0 && k.is_multiple_of(l))
        .ok_or_else(|| format!("activation width {k} is not a positive multiple of 256"))?;
    let vectors = (k / lanes)
        .checked_mul(rows)
        .filter(|&v| v != 0)
        .ok_or_else(|| format!("cast of {rows} rows of {k} is empty or too large"))?;
    Ok(CastShape {
        lanes,
        vectors,
        box_rows: vectors.div_ceil(TPC_ENGINES),
    })
}

mod engine;
mod geometry;
mod runtime;
pub use engine::{load, seed_width, serving_bytes};
pub(crate) use engine::qualify as qualify_target;
use engine::{Event, Load, Prepared, Request};
mod readout;
pub(crate) use engine::{
    label,
    descriptor, kept_config, load_with_transport, park_told, plain_descriptor, request_widths, seed_descriptor,
    seed_request_widths, serving_plans,
};
pub use nic::nic_profile;
pub(crate) use nic::{plan as plan_taps, preflight};
pub(crate) use readout::Readout;
#[cfg(test)]
mod tests;

//! Mixture-of-experts MLP block of the Qwen3.5 MoE family on Gaudi 2, in its dense-masked form.
//!
//! For the post-attention-normed rows `h`:
//!
//! ```text
//! router   top-K of W_r h, weights renormalised over the K
//! routed   r = sum over the row's experts e of w_e * W_down_e (silu(W_gate_e h) * (W_up_e h))
//! shared   s = W_down_s (silu(W_gate_s h) * (W_up_s h))
//! out      r + sigmoid(w_sg . h) * s
//! ```
//!
//! Dense-masked execution: a layer's `NE` routed experts and its shared expert are stored as ONE
//! wide MLP of `(NE + 1) * EF` channels (block `e < NE` = routed expert `e`, block `NE` = the
//! shared expert). The gate and up GEMMs compute every block for every row on the MME;
//! `gaudium_moe_route` picks each row's experts and writes one weight table;
//! `gaudium_moe_act` writes `silu(g) * u * w` for the selected blocks (the shared block's weight
//! is `sigmoid` of the shared gate) and exact zeros elsewhere; the down GEMM is then the
//! reference's weighted sum over the experts, accumulated once by the MME. No host is in the loop
//! and the cost does not depend on which experts the rows select, so the same nodes serve one
//! decode row and a whole prefill tile.
//!
//! The wide matrices go through the common linear builder, so they are FP8 GEMMs when the graph
//! runs FP8 weights (`engine/fp8_graph.rs`); the router and the shared gate stay BF16.
//!
//! Routed execution (`ModelSpec::moe_routed`): the device MLP of a layer is the shared expert
//! alone; the routed experts are stored as two stacked BF16 tensors per layer and run through the
//! vendor expert-select node, which reads only the experts the device-written routing table
//! names. Three rules of that form live here:
//! - **Row groups.** A pass of a decode step with more than [`MOE_GROUP_ROWS`] rows runs one
//!   node per group of rows (views of the rows and of the routing tables in, a concat out): the
//!   node's result for a row depends on the node's row count above that size (measured on Gaudi 2
//!   with the legacy engine: a 9-row node left the `K = 0` stream, 8 + 1 rows did not), and the
//!   speculative verify must reproduce the one-row step bit for bit.
//! - **Shared expert views.** Every node of a graph that reads the same stacked tensor shares one
//!   set of per-expert views (the verify rows, the MTP catch-up and each MTP draft pass read
//!   the same experts).
//! - **Prefill.** The per-layer prefill recipes stop after the gated shared expert; the routed
//!   experts and the layer tail of a tile run in one generic recipe
//!   ([`build_prefill_routed_graph`]) that does not depend on the layer kind or on the KV chunk
//!   count, at a small set of padded row counts ([`routed_prefill_rows`]).
//! - **Slots.** With `--moe-cache-mb` (`ModelSpec::moe_slots`, `engine/moe_slots.rs`) a spilled
//!   layer's stacked tensors hold only its slots: each decode pass reads them through a slot gate
//!   that maps the router's ids to slots (and waits for the host when an expert has none), and the
//!   prefill reads the slots and a staging tensor of the experts in no slot.

use std::collections::BTreeMap;

use crate::engine::fp8_graph::is_fp8_aux_suffix;
use crate::engine::qwen3::{add_fused_add_norm, add_linear_bf16, add_linear_bf16_interm};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::graph::{ops::u32_params, DataType as SynDataType, GraphBuilder as NeutralGraph, TensorId};
use crate::synapse::graph::GraphBuilder;

/// Kernel ELFs of the Qwen3.5 MoE shape (`DH=256, NKV=2, GQ=8, HK=16, HV=32`) plus the router and
/// the routed activation.
pub(crate) const QWEN35_MOE_ELFS: &[&str] = &[
    "GAUDIUM_APREP_G2Q8_ELF",
    "GAUDIUM_APOSTF_G2Q8_ELF",
    "GAUDIUM_ACOMB_ELF",
    "GAUDIUM_ASOFTC_ELF",
    "GAUDIUM_ANORM_ELF",
    "GAUDIUM_PREPS_K16R2_ELF",
    "GAUDIUM_PREPSD_K16R2_ELF",
    "GAUDIUM_GATE_ELF",
    "GAUDIUM_GDNS_ELF",
    "GAUDIUM_POST_K16R2_ELF",
    "GAUDIUM_POSTD_K16R2_ELF",
    "GAUDIUM_MOEROUTESG_ELF",
    "GAUDIUM_MOEACT_ELF",
];

/// The MoE shape the built kernels cover: the hybrid attention shape above, at most 512 experts
/// (the router kernel reads a row's logits as up to 8 vectors of 64), at most 12 experts per row,
/// and an expert width that is a multiple of the 128-channel activation block.
///
/// The dense-masked activation kernel gives the shared expert one block of the expert width, so
/// the shared expert must be exactly as wide as a routed one.
pub(crate) fn supported_shape(spec: &ModelSpec) -> bool {
    matches!(spec.family, ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe)
        && spec.is_moe()
        && spec.shared_expert_intermediate == spec.moe_intermediate
        && spec.head_dim == 256
        && spec.n_kv_heads == 2
        && spec.n_heads == 16
        && spec.gdn_k_heads == 16
        && spec.gdn_v_heads == 32
        && spec.n_experts.is_multiple_of(128)
        && spec.n_experts <= 512
        && (1..=12).contains(&spec.experts_per_tok)
        && spec.moe_intermediate > 0
        && spec.moe_intermediate.is_multiple_of(128)
}

/// Width of a layer's wide MLP: every routed expert block plus the shared expert's block
/// (`verified/qwen4.bend`: `q4_moe_wide_inter`).
///
/// Panics when the width overflows `u64`: `ModelSpec::validate` bounds the checkpoint's sizes
/// long before that.
pub fn wide_inter(spec: &ModelSpec) -> u64 {
    crate::core::qwen4::moe_wide_inter_checked(
        spec.n_experts,
        spec.moe_intermediate,
        spec.shared_expert_intermediate,
    )
    .expect("MoE wide MLP width overflows u64")
}

/// Width of the MLP a layer's dense GEMMs run on the device: the wide MLP (dense-masked form) or
/// the shared expert's block alone (routed form) (`verified/qwen4.bend`: `q4_moe_device_inter`).
pub fn device_inter(spec: &ModelSpec) -> u64 {
    crate::core::qwen4::moe_device_inter_checked(
        spec.moe_routed,
        spec.n_experts,
        spec.moe_intermediate,
        spec.shared_expert_intermediate,
    )
    .expect("MoE device MLP width overflows u64")
}

/// Name suffix of the activation that feeds the down GEMM: `m` (the masked wide product) or `ms`
/// (routed form: the gated shared expert's product). Distinct names keep the two FP8 cast sites
/// apart in one calibration table.
pub fn down_site(spec: &ModelSpec) -> &'static str {
    if spec.moe_routed {
        "ms"
    } else {
        "m"
    }
}

/// Layer weight suffixes (the part after `L<l>_`) that this module and the FP8 builder add to a
/// layer: the router, the shared-expert gate, the routed form's stacked expert tensors,
/// per-channel weight scales and site cast scales.
pub(crate) fn is_ext_layer_weight(suffix: &str) -> bool {
    matches!(
        suffix,
        "W_router" | "W_sgate" | "EW12" | "EW3" | "EW12_scale" | "EW3_scale" | "EW_int_sa"
            | "ESLOT" | "EGATE" | "EQ12" | "ES12" | "EQ3" | "ES3"
            | "AQ12" | "AS12" | "AZ12" | "AQ3" | "AS3" | "AZ3"
            | "HW12" | "HW3" | "HSTATE"
    )
        || is_fp8_aux_suffix(suffix)
        || crate::engine::qwen3::kv8::is_kv8_suffix(suffix) // [kv8] the FP8 K/V scale tables
}

/// `ns_MoeKernel::ParamsV4` of the vendor `moe` node (SynapseAI 1.24 `perf_lib_layer_params.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct MoeParamsV4 {
    activation: u32,
    experts_min: u32,
    experts_max: u32,
    flags: u32,
    block_size: u32,
    total_experts: u32,
    chunk_size: u32,
}
const _: () = assert!(std::mem::size_of::<MoeParamsV4>() == 28);
const MOE_ACTIVATION_MODE_SILU: u32 = 3;
const MOE_FLAGS_FUSED_GEMM: u32 = 1 << 0;
const MOE_FLAGS_PERMUTED_WEIGHTS: u32 = 1 << 1;
const MOE_FLAGS_CALC_AMAX: u32 = 1 << 2;

/// Most rows one expert-select node carries in a decode-step pass (see the module docs).
pub const MOE_GROUP_ROWS: u64 = 8;
/// Preferred chunk size for Qwen4-MoE prefill `moe_bf16` / `moe_hf8` passes (validated through
/// `verified::q4_moe_chunk_size` so `chunk <= rows` and `ceil(rows / chunk) <= max_ratio`).
pub const Q4_MOE_PREFILL_CHUNK: u64 = 64;
/// Upper bound on `ceil(rows / chunk_size)` per expert for Qwen4-MoE vendor MoE chunking.
pub const Q4_MOE_MAX_CHUNKS_PER_EXPERT: u64 = 32;

/// The `ne` experts of one stacked persistent tensor `{d0, d1, ne}` as per-expert views
/// `{d0, d1}`: a split along the expert axis and a reshape each (workspace intermediates the
/// graph compiler resolves to views of the stacked tensor: a launch binds one tensor per layer
/// and kind, not one per expert). The views are created once per graph and stacked tensor.
fn stacked_views(
    gb: &mut NeutralGraph,
    lpfx: &str,
    key: &str,
    d0: u64,
    d1: u64,
    ne: u64,
) -> Vec<TensorId> {
    stacked_views_typed(gb, lpfx, key, SynDataType::Bf16, d0, d1, ne)
}

/// Typed version of [`stacked_views`] for persistent 3-D stacked expert tensors `{d0, d1, ne}`.
fn stacked_views_typed(
    gb: &mut NeutralGraph,
    lpfx: &str,
    key: &str,
    dt: SynDataType,
    d0: u64,
    d1: u64,
    ne: u64,
) -> Vec<TensorId> {
    if ne == 0 {
        return Vec::new();
    }
    if let Some(v0) = gb.find_tensor(&format!("{lpfx}{key}_v0")) {
        let mut views = vec![v0];
        for e in 1..ne {
            views.push(
                gb.find_tensor(&format!("{lpfx}{key}_v{e}"))
                    .expect("expert views are created together"),
            );
        }
        return views;
    }
    let st = gb.get_or_add_persistent_tensor(format!("{lpfx}{key}"), dt, &[d0, d1, ne]);
    views_of_typed(gb, st, lpfx, key, dt, d0, d1, ne)
}

/// Per-expert 1-D views `{d0}` of a persistent 2-D stacked scale tensor `{d0, ne}`.
fn stacked_views_1d_typed(
    gb: &mut NeutralGraph,
    lpfx: &str,
    key: &str,
    dt: SynDataType,
    d0: u64,
    ne: u64,
) -> Vec<TensorId> {
    if ne == 0 {
        return Vec::new();
    }
    if let Some(v0) = gb.find_tensor(&format!("{lpfx}{key}_v0")) {
        let mut views = vec![v0];
        for e in 1..ne {
            views.push(
                gb.find_tensor(&format!("{lpfx}{key}_v{e}"))
                    .expect("expert scale views are created together"),
            );
        }
        return views;
    }
    let st = gb.get_or_add_persistent_tensor(format!("{lpfx}{key}"), dt, &[d0, ne]);
    let parts: Vec<TensorId> = (0..ne)
        .map(|e| gb.add_intermediate(format!("{lpfx}{key}_p{e}"), dt, &[d0, 1]))
        .collect();
    gb.op_split(format!("{lpfx}{key}_split"), st, &parts, 1);
    parts
        .iter()
        .enumerate()
        .map(|(e, &p)| {
            let v = gb.add_intermediate(format!("{lpfx}{key}_v{e}"), dt, &[d0]);
            gb.op_reshape(format!("{lpfx}{key}_rs{e}"), p, v);
            v
        })
        .collect()
}

/// The `ne` matrices `{d0, d1}` of the stacked tensor `st {d0, d1, ne}`, as views (names start
/// with `<lpfx><key>`).
fn views_of(gb: &mut NeutralGraph, st: TensorId, lpfx: &str, key: &str, d0: u64, d1: u64, ne: u64) -> Vec<TensorId> {
    views_of_typed(gb, st, lpfx, key, SynDataType::Bf16, d0, d1, ne)
}

fn views_of_typed(
    gb: &mut NeutralGraph,
    st: TensorId,
    lpfx: &str,
    key: &str,
    dt: SynDataType,
    d0: u64,
    d1: u64,
    ne: u64,
) -> Vec<TensorId> {
    let parts: Vec<TensorId> = (0..ne)
        .map(|e| gb.add_intermediate(format!("{lpfx}{key}_p{e}"), dt, &[d0, d1, 1]))
        .collect();
    gb.op_split(format!("{lpfx}{key}_split"), st, &parts, 2);
    parts
        .iter()
        .enumerate()
        .map(|(e, &p)| {
            let v = gb.add_intermediate(format!("{lpfx}{key}_v{e}"), dt, &[d0, d1]);
            gb.op_reshape(format!("{lpfx}{key}_rs{e}"), p, v);
            v
        })
        .collect()
}

/// Lanes of the slot gate's flag vector at the start of a layer's gate block (`EGATE`); the
/// expert ids follow it.
pub const GATE_FLAG_LANES: u64 = 64;
/// Name of the host-written control vector every slot gate reads (`[0]` = release).
pub const GATE_CTL: &str = "moe_gate_ctl";
/// Name prefix of the prefill's staging tensors (`MS_EW12`, `MS_EW3`): the experts of a spilled
/// layer that are in no slot, for one layer pass.
pub const STAGE_PFX: &str = "MS_";

/// i32 elements of one layer's gate block: the flag vector, then room for the expert ids of the
/// widest pass.
pub fn gate_block_elems(spec: &ModelSpec) -> u64 {
    GATE_FLAG_LANES + spec.moe_slots.gate_ids
}

/// Trunk layer of a weight prefix `L<l>_` (`None` for the generic prefill prefix `L_` and the MTP
/// head's `M_`).
pub fn trunk_layer(wpfx: &str) -> Option<usize> {
    wpfx.strip_prefix('L')?.strip_suffix('_')?.parse().ok()
}

/// The slot gate of a spilled layer's pass of `t` rows (`gaudium_moe_slot_gate`): the router's
/// expert ids `rid` in, the slot of every assignment out (and the layer's gate block `<wpfx>EGATE`
/// written for the host). The layer's table `<wpfx>ESLOT` names each expert's slot.
fn append_slot_gate(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    rid: TensorId,
    wpfx: &str,
    apfx: &str,
    t: u64,
    slots: u64,
) -> TensorId {
    let ek = spec.experts_per_tok;
    let ms = spec.moe_slots;
    // the pass's ids fit the gate block and its experts the slots (`ms_pass_fits_block`,
    // `ms_need_covers_pass`, `ms_plan_slots_cover_need`)
    assert!(
        crate::verified::ms_pass_ok(t, ms.rows),
        "slot gate of {t} rows: the slot plan holds passes of at most {} rows",
        ms.rows
    );
    let table =
        gb.get_or_add_persistent_tensor(format!("{wpfx}ESLOT"), SynDataType::Int32, &[spec.n_experts]);
    let ctl = gb.get_or_add_persistent_tensor(GATE_CTL, SynDataType::Int32, &[GATE_FLAG_LANES]);
    let blk = gb.add_persistent_tensor(
        format!("{wpfx}EGATE"),
        SynDataType::Int32,
        &[gate_block_elems(spec)],
    );
    // the host reads the gate block while the step runs: the graph compiler must not lend its
    // memory to intermediates of earlier nodes (persistent-output reuse) before the gate writes it
    gb.set_noreuse(true);
    let sid = gb.add_intermediate(format!("{apfx}sid"), SynDataType::Int32, &[ek, t]);
    gb.add_node(
        "gaudium_moe_slot_gate",
        format!("{apfx}sgate"),
        &[rid, table, ctl],
        &[sid, blk],
        &u32_params(&[slots as u32]),
    );
    sid
}

/// The routed experts of one pass of a packed layer (`engine/moe_pack.rs`): the experts the `t`
/// rows route to (`rid {K, t}`; `cid` = where each one's codes are, the slot gate's indices or
/// `rid` again) are numbered, each expanded once from the layer's codes and
/// scales into BF16 scratch matrices. Returns the rows' entry numbers and the scratch matrices
/// (all `EW12` entries, then all `EW3` entries).
fn append_expand(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    (rid, cid): (TensorId, TensorId),
    wpfx: &str,
    apfx: &str,
    t: u64,
    slots: u64,
) -> (TensorId, Vec<TensorId>) {
    use crate::engine::moe_pack::{MAX_PASS_IDS, PACKED_KEYS};
    let (hid, ef, ek) = (spec.hidden, spec.moe_intermediate, spec.experts_per_tok);
    // the numbering kernel's table holds the pass's assignments (`mp_pass_within_table`)
    assert!(
        crate::verified::mp_pass_ok(ek, t, MAX_PASS_IDS) == Some(true),
        "a packed pass of {t} rows of {ek} experts: the numbering kernel takes {MAX_PASS_IDS} assignments"
    );
    let u = crate::verified::mp_entries(ek, t).expect("checked above");
    let sid = gb.add_intermediate(format!("{apfx}xsid"), SynDataType::Int32, &[ek, t]);
    let src = gb.add_intermediate(format!("{apfx}xsrc"), SynDataType::Int32, &[u]);
    let who = gb.add_intermediate(format!("{apfx}xwho"), SynDataType::Int32, &[u]);
    gb.add_node("gaudium_moe_pack_ids", format!("{apfx}xids"), &[rid, cid], &[sid, src, who], &[]);
    let mut experts = Vec::new();
    for ((key, codes, scales), (d0, d1)) in PACKED_KEYS.into_iter().zip([(hid, 2 * ef), (ef, hid)]) {
        let (c, s) = packed_pair(gb, spec, wpfx, codes, scales, d0, d1, slots);
        let w = gb.add_intermediate(format!("{apfx}x{key}"), SynDataType::Bf16, &[d0, d1, u]);
        gb.add_node("gaudium_moe_expand", format!("{apfx}x{key}_exp"), &[c, s, src, who], &[w], &[]);
        experts.extend(views_of(gb, w, apfx, &format!("x{key}"), d0, d1, u));
    }
    (sid, experts)
}

/// The routed experts of one pass of a packed layer with hot slots (`engine/moe_pack.rs`): the
/// router's ids `rid {K, t}` become slots of the layer's `hot` BF16 experts, and the experts of
/// the pass in no slot are expanded into slots it gives up. Returns the slot of every assignment
/// and the slots as matrices (all `EW12` entries, then all `EW3` entries).
fn append_hot(gb: &mut NeutralGraph, spec: &ModelSpec, rid: TensorId, wpfx: &str, apfx: &str, t: u64) -> (TensorId, Vec<TensorId>) {
    use crate::engine::moe_pack::{HOT_STATE_ELEMS, MAX_PASS_IDS, PACKED_KEYS};
    let (hid, ef, ek, s) = (spec.hidden, spec.moe_intermediate, spec.experts_per_tok, spec.moe_slots.hot);
    // the slots hold the experts of one pass (`mp_hot_holds_pass`) and the kernel's table its
    // assignments (`mp_pass_within_table`)
    assert!(
        crate::verified::ms_pass_ok(t, spec.moe_slots.hot_rows),
        "hot experts of {t} rows: the slots hold passes of at most {} rows",
        spec.moe_slots.hot_rows
    );
    assert!(
        crate::verified::mp_pass_ok(ek, t, MAX_PASS_IDS) == Some(true),
        "a hot pass of {t} rows of {ek} experts: the kernel takes {MAX_PASS_IDS} assignments"
    );
    let u = crate::verified::mp_entries(ek, t).expect("checked above");
    let state = gb.get_or_add_persistent_tensor(format!("{wpfx}HSTATE"), SynDataType::Int32, &[HOT_STATE_ELEMS]);
    gb.mark_kept(state);
    let sid = gb.add_intermediate(format!("{apfx}hsid"), SynDataType::Int32, &[ek, t]);
    let src = gb.add_intermediate(format!("{apfx}hsrc"), SynDataType::Int32, &[u]);
    let dst = gb.add_intermediate(format!("{apfx}hdst"), SynDataType::Int32, &[u]);
    gb.add_node(
        "gaudium_moe_hot",
        format!("{apfx}hot"),
        &[rid],
        &[sid, src, dst, state],
        &u32_params(&[s as u32]),
    );
    let mut experts = Vec::new();
    for ((key, codes, scales), (d0, d1)) in PACKED_KEYS.into_iter().zip([(hid, 2 * ef), (ef, hid)]) {
        let (c, sc) = packed_pair(gb, spec, wpfx, codes, scales, d0, d1, spec.n_experts);
        let hkey = key.replace("EW", "HW");
        let w = gb.get_or_add_persistent_tensor(format!("{wpfx}{hkey}"), SynDataType::Bf16, &[d0, d1, s]);
        gb.mark_kept(w);
        gb.add_node("gaudium_moe_expandd", format!("{apfx}h{key}_exp"), &[c, sc, src, dst], &[w], &[]);
        experts.extend(views_of(gb, w, apfx, &format!("h{key}"), d0, d1, s));
    }
    (sid, experts)
}

/// The persistent codes (`{d0, d1, slots}`) and scales (every expert's) of one packed stacked
/// matrix.
#[allow(clippy::too_many_arguments)]
fn packed_pair(gb: &mut NeutralGraph, spec: &ModelSpec, wpfx: &str, codes: &str, scales: &str, d0: u64, d1: u64, slots: u64) -> (TensorId, TensorId) {
    use crate::verified::mp_blocks;
    let ne = spec.n_experts;
    let c = gb.get_or_add_persistent_tensor(format!("{wpfx}{codes}"), SynDataType::Uint8, &[d0, d1, slots]);
    let s = gb.get_or_add_persistent_tensor(
        format!("{wpfx}{scales}"),
        SynDataType::Bf16,
        &[mp_blocks(d0), mp_blocks(d1), ne],
    );
    (c, s)
}

/// Persistent packed codes, BF16 group scales, and U8 zero-points of one mixed-precision
/// AutoRound stacked expert matrix (`engine/moe_autoround.rs`).
#[allow(clippy::too_many_arguments)]
fn ar_packed_triplet(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    wpfx: &str,
    codes: &str,
    scales: &str,
    zeros: &str,
    d0: u64,
    d1: u64,
    mat: crate::engine::moe_autoround::ArMatSpec,
) -> (TensorId, TensorId, TensorId) {
    let ne = spec.n_experts;
    let packed_d0 = crate::verified::ar_packed_row_bytes(d0, mat.bits)
        .expect("autoround packed row bytes checked by ArPlan");
    let ng = crate::verified::ar_groups_per_row(d0, mat.group_size);
    let c = gb.get_or_add_persistent_tensor(
        format!("{wpfx}{codes}"),
        SynDataType::Uint8,
        &[packed_d0, d1, ne],
    );
    let s = gb.get_or_add_persistent_tensor(
        format!("{wpfx}{scales}"),
        SynDataType::Bf16,
        &[ng, d1, ne],
    );
    let z = gb.get_or_add_persistent_tensor(
        format!("{wpfx}{zeros}"),
        SynDataType::Uint8,
        &[ng, d1, ne],
    );
    (c, s, z)
}

/// Routed experts of one pass of an AutoRound mixed-bit layer (`engine/moe_autoround.rs`):
/// numbers the unique experts selected by the `t` rows (`gaudium_moe_pack_ids`) and expands each
/// once from its 2/3/4-bit packed codes, BF16 group scales, and U8 zero points into BF16 scratch
/// matrices via `gaudium_moe_ar_expand`.
#[allow(clippy::too_many_arguments)]
fn append_ar_expand(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    (rid, cid): (TensorId, TensorId),
    wpfx: &str,
    apfx: &str,
    t: u64,
    mats: (crate::engine::moe_autoround::ArMatSpec, crate::engine::moe_autoround::ArMatSpec),
) -> (TensorId, Vec<TensorId>) {
    use crate::engine::moe_autoround::AR_KEYS;
    use crate::engine::moe_pack::MAX_PASS_IDS;
    let (hid, ef, ek) = (spec.hidden, spec.moe_intermediate, spec.experts_per_tok);
    assert!(
        crate::verified::mp_pass_ok(ek, t, MAX_PASS_IDS) == Some(true),
        "an AutoRound pass of {t} rows of {ek} experts: the numbering kernel takes {MAX_PASS_IDS} assignments"
    );
    let u = crate::verified::mp_entries(ek, t).expect("checked above");
    let sid = gb.add_intermediate(format!("{apfx}xsid"), SynDataType::Int32, &[ek, t]);
    let src = gb.add_intermediate(format!("{apfx}xsrc"), SynDataType::Int32, &[u]);
    let who = gb.add_intermediate(format!("{apfx}xwho"), SynDataType::Int32, &[u]);
    gb.add_node("gaudium_moe_pack_ids", format!("{apfx}xids"), &[rid, cid], &[sid, src, who], &[]);
    let mut experts = Vec::new();
    for (((key, codes, scales, zeros), (d0, d1)), mat) in AR_KEYS
        .into_iter()
        .zip([(hid, 2 * ef), (ef, hid)])
        .zip([mats.0, mats.1])
    {
        let (c, s, z) = ar_packed_triplet(gb, spec, wpfx, codes, scales, zeros, d0, d1, mat);
        let w = gb.add_intermediate(format!("{apfx}x{key}"), SynDataType::Bf16, &[d0, d1, u]);
        gb.add_node(
            "gaudium_moe_ar_expand",
            format!("{apfx}x{key}_arexp"),
            &[c, s, z, src, who],
            &[w],
            &u32_params(&[mat.bits as u32, mat.group_size as u32]),
        );
        experts.extend(views_of(gb, w, apfx, &format!("x{key}"), d0, d1, u));
    }
    (sid, experts)
}

/// Routed experts of one pass of an AutoRound mixed-bit layer with hot BF16 expert slots
/// (`gaudium_moe_hot` -> `gaudium_moe_ar_expandd`).
#[allow(clippy::too_many_arguments)]
fn append_ar_hot(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    rid: TensorId,
    wpfx: &str,
    apfx: &str,
    t: u64,
    mats: (crate::engine::moe_autoround::ArMatSpec, crate::engine::moe_autoround::ArMatSpec),
    s: u64,
    hot_rows: u64,
) -> (TensorId, Vec<TensorId>) {
    use crate::engine::moe_autoround::AR_KEYS;
    use crate::engine::moe_pack::{HOT_STATE_ELEMS, MAX_PASS_IDS};
    let (hid, ef, ek) = (spec.hidden, spec.moe_intermediate, spec.experts_per_tok);
    assert!(
        crate::verified::ms_pass_ok(t, hot_rows),
        "AutoRound hot experts of {t} rows: the slots hold passes of at most {hot_rows} rows"
    );
    assert!(
        crate::verified::mp_pass_ok(ek, t, MAX_PASS_IDS) == Some(true),
        "an AutoRound hot pass of {t} rows of {ek} experts: the kernel takes {MAX_PASS_IDS} assignments"
    );
    let u = crate::verified::mp_entries(ek, t).expect("checked above");
    let state =
        gb.get_or_add_persistent_tensor(format!("{wpfx}HSTATE"), SynDataType::Int32, &[HOT_STATE_ELEMS]);
    gb.mark_kept(state);
    let sid = gb.add_intermediate(format!("{apfx}hsid"), SynDataType::Int32, &[ek, t]);
    let src = gb.add_intermediate(format!("{apfx}hsrc"), SynDataType::Int32, &[u]);
    let dst = gb.add_intermediate(format!("{apfx}hdst"), SynDataType::Int32, &[u]);
    gb.add_node(
        "gaudium_moe_hot",
        format!("{apfx}hot"),
        &[rid],
        &[sid, src, dst, state],
        &u32_params(&[s as u32]),
    );
    let mut experts = Vec::new();
    for (((key, codes, scales, zeros), (d0, d1)), mat) in AR_KEYS
        .into_iter()
        .zip([(hid, 2 * ef), (ef, hid)])
        .zip([mats.0, mats.1])
    {
        let (c, sc, z) = ar_packed_triplet(gb, spec, wpfx, codes, scales, zeros, d0, d1, mat);
        let hkey = key.replace("EW", "HW");
        let w = gb.get_or_add_persistent_tensor(format!("{wpfx}{hkey}"), SynDataType::Bf16, &[d0, d1, s]);
        gb.mark_kept(w);
        gb.add_node(
            "gaudium_moe_ar_expandd",
            format!("{apfx}h{key}_arexp"),
            &[c, sc, z, src, dst],
            &[w],
            &u32_params(&[mat.bits as u32, mat.group_size as u32]),
        );
        experts.extend(views_of(gb, w, apfx, &format!("h{key}"), d0, d1, s));
    }
    (sid, experts)
}

/// Whole-layer prefill expansion of one mixed-precision AutoRound layer `(m12, m3)`: expands all
/// `NE` experts from their 2/3/4-bit packed codes, BF16 group scales, and U8 zero points into the
/// shared BF16 staging tensors `MS_EW12` and `MS_EW3`.
pub fn build_expand_all_ar_graph(
    spec: &ModelSpec,
    mats: (crate::engine::moe_autoround::ArMatSpec, crate::engine::moe_autoround::ArMatSpec),
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    use crate::engine::moe_autoround::AR_KEYS;
    use crate::engine::moe_pack::SRC_ALL;
    let (m12, m3) = mats;
    let ne = spec.n_experts;
    let mut gb = GraphBuilder::new(format!(
        "g_moe_arx_E{ne}_b{}g{}_b{}g{}",
        m12.bits, m12.group_size, m3.bits, m3.group_size
    ));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let (hid, ef) = (spec.hidden, spec.moe_intermediate);
    let who = gb.add_persistent_tensor(SRC_ALL, SynDataType::Int32, &[ne]);
    for (((key, codes, scales, zeros), (d0, d1)), mat) in AR_KEYS
        .into_iter()
        .zip([(hid, 2 * ef), (ef, hid)])
        .zip([m12, m3])
    {
        let (c, s, z) = ar_packed_triplet(&mut gb, spec, "L_", codes, scales, zeros, d0, d1, mat);
        let w = gb.add_persistent_tensor(format!("{STAGE_PFX}{key}"), SynDataType::Bf16, &[d0, d1, ne]);
        gb.add_node(
            "gaudium_moe_ar_expand",
            format!("x{key}_arexp"),
            &[c, s, z, who, who],
            &[w],
            &u32_params(&[mat.bits as u32, mat.group_size as u32]),
        );
    }
    gb
}

/// The prefill's whole-layer expansion of a packed layer: every expert of the layer from its
/// codes and scales into the staging tensors, which the layer's routed-experts recipe then reads
/// as its stacked tensors. `slots`: the form of a layer of packed slots, whose codes are part in
/// its slots and part in the code staging tensors, where its prefill table `rx_ptab` says
/// (`engine/moe_slots.rs`).
pub fn build_expand_all_graph(spec: &ModelSpec, slots: Option<(u64, u64)>, elf_hashes: &[(String, String)]) -> GraphBuilder {
    use crate::engine::moe_pack::{stage_count, PACKED_KEYS, SRC_ALL};
    let mut gb = GraphBuilder::new(match slots {
        None => format!("g_moe_xall_E{}", stage_count(spec)),
        Some((s, x)) => format!("g_moe_xall_E{}_S{s}_X{x}", stage_count(spec)),
    });
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let (hid, ef, ne) = (spec.hidden, spec.moe_intermediate, spec.n_experts);
    let who = gb.add_persistent_tensor(SRC_ALL, SynDataType::Int32, &[ne]);
    let src = match slots {
        None => who,
        Some(_) => gb.add_persistent_tensor("rx_ptab", SynDataType::Int32, &[ne]),
    };
    for ((key, codes, scales), (d0, d1)) in PACKED_KEYS.into_iter().zip([(hid, 2 * ef), (ef, hid)]) {
        let (c, s) = packed_pair(&mut gb, spec, "L_", codes, scales, d0, d1, slots.map_or(ne, |(s, _)| s));
        let w = gb.add_persistent_tensor(format!("{STAGE_PFX}{key}"), SynDataType::Bf16, &[d0, d1, stage_count(spec)]);
        let mut inputs = vec![c, s, src, who];
        if let Some((_, x)) = slots {
            inputs.push(gb.add_persistent_tensor(format!("{STAGE_PFX}{codes}"), SynDataType::Uint8, &[d0, d1, x]));
        }
        let guid = if slots.is_some() { "gaudium_moe_expand2" } else { "gaudium_moe_expand" };
        gb.add_node(guid, format!("x{key}_exp"), &inputs, &[w], &[]);
    }
    gb
}

/// Appends the routed experts of `t` rows: `r {H, t} = sum_k w_k expert_k(h2)` per row, from the
/// stacked BF16 expert tensors `<wpfx>EW12` / `<wpfx>EW3` (EW12 = per expert the gate rows then
/// the up rows, `[NE][2 EF][H]`; EW3 = `[NE][H][EF]`) and the routing tables `rid` (ids) and
/// `rwb` (weights). `group_rows` > 0 runs one node per group of at most that many rows.
/// Node and intermediate names start with `apfx`; `r` is the caller's output tensor.
///
/// A spilled trunk layer (`ModelSpec::moe_slots`) holds only its slots in the stacked tensors:
/// a decode pass reads them through its slot gate. The generic prefill recipe (`wpfx == "L_"`)
/// of a spilled layer (`stage` true) reads the slots and then the staging tensors, at the indices
/// the host wrote into `rid` (`engine/moe_slots.rs`).
#[allow(clippy::too_many_arguments)]
fn append_routed_experts(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rwb: TensorId,
    r: TensorId,
    wpfx: &str,
    apfx: &str,
    t: u64,
    group_rows: u64,
    stage: bool,
) {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let ms = spec.moe_slots;
    // a packed or AutoRound layer's pass expands the experts its rows route to, each row group its own
    let ar_mats = trunk_layer(wpfx)
        .and_then(|l| spec.autoround_plan.as_ref().and_then(|p| p.layer(l)));
    let ar_hot = spec.autoround_plan.as_ref().map_or((0, 0), |p| (p.hot, p.hot_rows));
    let packed = ar_mats.is_none()
        && trunk_layer(wpfx).is_some_and(|l| crate::engine::moe_pack::is_packed(spec, l as u64));
    let layer_slots = trunk_layer(wpfx).map(|l| ms.layer_slots(l as u64, spec.n_layers, ne));
    let (sl, staged) = match (stage, ms.spill(ne)) {
        (true, Some((s, x))) => (s, x),
        (true, None) => panic!("a staged prefill recipe for a model whose experts all fit"),
        (false, _) => (layer_slots.unwrap_or(ne), 0),
    };
    // where each assignment's expert is: its slot, or its own place in a layer that holds all
    let cid = if ar_mats.is_none() && layer_slots.is_some_and(|s| s < ne) {
        append_slot_gate(gb, spec, rid, wpfx, apfx, t, sl)
    } else {
        rid
    };
    let who = rid;
    let mut rid = cid;
    let mut experts = Vec::new();
    // hot slots hold the experts of the whole pass: every row group reads them
    let hot = (packed && ms.hot > 0) || (ar_mats.is_some() && ar_hot.0 > 0);
    if let Some(mats) = ar_mats {
        if ar_hot.0 > 0 {
            (rid, experts) = append_ar_hot(gb, spec, who, wpfx, apfx, t, mats, ar_hot.0, ar_hot.1);
        }
    } else if hot {
        (rid, experts) = append_hot(gb, spec, who, wpfx, apfx, t);
    }
    let per_group_expand = (packed || ar_mats.is_some()) && !hot;
    if !per_group_expand && !hot {
        experts.extend(stacked_views(gb, wpfx, "EW12", hid, 2 * ef, sl));
        experts.extend(stacked_views(gb, STAGE_PFX, "EW12", hid, 2 * ef, staged));
        experts.extend(stacked_views(gb, wpfx, "EW3", ef, hid, sl));
        experts.extend(stacked_views(gb, STAGE_PFX, "EW3", ef, hid, staged));
    }
    // one expert-select node over `rows` rows
    let node = |gb: &mut NeutralGraph, pfx: &str, (h, ids, who, w, out): (TensorId, TensorId, TensorId, TensorId, TensorId), rows: u64| {
        let (ids, own) = if per_group_expand {
            if let Some(mats) = ar_mats {
                append_ar_expand(gb, spec, (who, ids), wpfx, pfx, rows, mats)
            } else {
                append_expand(gb, spec, (who, ids), wpfx, pfx, rows, sl)
            }
        } else {
            (ids, Vec::new())
        };
        let ex = if per_group_expand { &own } else { &experts };
        let n_exp = (ex.len() / 2) as u64;
        let chunk_size = if spec.family == ModelFamily::Qwen4Moe && !per_group_expand && !stage {
            crate::verified::q4_moe_chunk_size(
                rows,
                n_exp,
                Q4_MOE_PREFILL_CHUNK,
                Q4_MOE_MAX_CHUNKS_PER_EXPERT,
            ) as u32
        } else {
            0
        };
        let mp = MoeParamsV4 {
            activation: MOE_ACTIVATION_MODE_SILU,
            experts_min: 0,
            experts_max: n_exp as u32 - 1,
            flags: MOE_FLAGS_FUSED_GEMM | MOE_FLAGS_PERMUTED_WEIGHTS,
            total_experts: if chunk_size > 0 { n_exp as u32 } else { 0 },
            chunk_size,
            ..MoeParamsV4::default()
        };
        let mut inputs = vec![h, ids, w];
        inputs.extend_from_slice(ex);
        gb.add_node("moe_bf16", format!("{pfx}moe"), &inputs, &[out], crate::synapse::ops::as_param_bytes(&mp));
    };
    if group_rows == 0 || t <= group_rows {
        node(gb, apfx, (h2, rid, who, rwb, r), t);
        return;
    }
    let ng = t.div_ceil(group_rows);
    let rows_of = |g: u64| group_rows.min(t - g * group_rows);
    let part = |gb: &mut NeutralGraph, what: &str, dt: SynDataType, d0: u64| -> Vec<TensorId> {
        (0..ng)
            .map(|g| gb.add_intermediate(format!("{apfx}mg{g}_{what}"), dt, &[d0, rows_of(g)]))
            .collect()
    };
    let hp = part(gb, "h", SynDataType::Bf16, hid);
    let ip = part(gb, "i", SynDataType::Int32, ek);
    // the expert ids beside the slot indices, where they differ
    let ep = if per_group_expand && who != rid {
        let ep = part(gb, "e", SynDataType::Int32, ek);
        gb.op_split(format!("{apfx}mg_es"), who, &ep, 1);
        ep
    } else {
        ip.clone()
    };
    let wp = part(gb, "w", SynDataType::Bf16, ek);
    let rp = part(gb, "r", SynDataType::Bf16, hid);
    gb.op_split(format!("{apfx}mg_hs"), h2, &hp, 1);
    gb.op_split(format!("{apfx}mg_is"), rid, &ip, 1);
    gb.op_split(format!("{apfx}mg_ws"), rwb, &wp, 1);
    for g in 0..ng as usize {
        node(gb, &format!("{apfx}mg{g}_"), (hp[g], ip[g], ep[g], wp[g], rp[g]), rows_of(g as u64));
    }
    gb.op_concat(format!("{apfx}mg_cat"), &rp, r, 1);
}

/// Row counts the routed-experts prefill recipe is built for: a tile of `tile_len` rows runs at
/// the smallest listed count that holds it (the rows past the tile are computed, their contents are undefined),
/// so a new prompt-tail length never compiles a new expert-select recipe.
pub fn routed_prefill_rows(tile_len: u64, prefill_tile: u64) -> u64 {
    let mut t = MOE_GROUP_ROWS;
    while t < tile_len {
        t *= 2;
    }
    t.min(prefill_tile.max(tile_len))
}

/// Generic names (`L_<suffix>`) of the per-layer prefill tensors the routed-experts recipe reads
/// from the layer recipe that ran before it, with the names it binds them under.
pub(crate) const ROUTED_PREFILL_INPUTS: [(&str, &str); 5] = [
    ("rx_h2", "L_h2"),
    ("rx_rid", "L_rid"),
    ("rx_rwb", "L_rwb"),
    ("rx_x2", "L_x2"),
    ("rx_mo", "L_mo"),
];

/// Builds the routed-experts prefill recipe `g_moe_rx_T{t}` of one layer and tile: the routed
/// experts of `t` rows (one node: prefill rows are the same rows in every run of a request) and
/// the layer tail `L_out = x2 + (mo + r)`. Inputs are the layer recipe's post-attention residual
/// `x2`, its normed rows `h2`, the routing tables and the gated shared expert's output `mo`.
/// `stage`: the form of a spilled layer (`g_moe_rxs_T{t}_S{slots}_X{stage}`), whose `rx_rid`
/// holds slot and staging indices instead of expert ids.
pub fn build_prefill_routed_graph(spec: &ModelSpec, t: u64, stage: bool) -> GraphBuilder {
    let mut gb = GraphBuilder::new(if let (true, Some((s, x))) = (stage, spec.moe_slots.spill(spec.n_experts)) {
        format!("g_moe_rxs_T{t}_S{s}_X{x}")
    } else {
        format!("g_moe_rx_T{t}")
    });
    let hid = spec.hidden;
    let ek = spec.experts_per_tok;
    let h2 = gb.add_persistent_tensor("rx_h2", SynDataType::Bf16, &[hid, t]);
    let rid = gb.add_persistent_tensor("rx_rid", SynDataType::Int32, &[ek, t]);
    let rwb = gb.add_persistent_tensor("rx_rwb", SynDataType::Bf16, &[ek, t]);
    let x2 = gb.add_persistent_tensor("rx_x2", SynDataType::Bf16, &[hid, t]);
    let mo = gb.add_persistent_tensor("rx_mo", SynDataType::Bf16, &[hid, t]);
    let r = gb.add_intermediate("rx_r", SynDataType::Bf16, &[hid, t]);
    append_routed_experts(&mut gb, spec, h2, rid, rwb, r, "L_", "rx_", t, 0, stage);
    let sr = gb.add_intermediate("rx_sr", SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16("rx_sr_add", mo, r, sr);
    let out = gb.add_persistent_tensor("L_out", SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16("rx_out_add", x2, sr, out);
    gb
}

/// Name of the routed-experts recipe of a spilled layer's super-tile prefill (see
/// [`build_prefill_routed_all_graph`]).
pub fn prefill_routed_all_name(spec: &ModelSpec, t: u64) -> Option<String> {
    spec.moe_slots
        .spill(spec.n_experts)
        .map(|(s, x)| format!("g_moe_rxa_T{t}_S{s}_X{x}"))
}

/// The routed experts and layer tail of one tile of a spilled layer when every expert in no slot
/// is staged (`engine/moe_rt.rs`, super-tile prefill): the tile's expert ids are turned into slot
/// or staging indices on the card through the layer's prefill table `rx_ptab` (i32 `{E}`, every
/// expert named: its slot, or `S + j` for the `j`-th staged expert) by the slot gate kernel with
/// `S + X` views, so no routing is read back to the host. The table names every expert, so the
/// gate never waits; its block `rx_pblk` is written and never read.
pub fn build_prefill_routed_all_graph(spec: &ModelSpec, t: u64, elf_hashes: &[(String, String)]) -> GraphBuilder {
    let name = prefill_routed_all_name(spec, t).expect("a super-tile prefill recipe for a model whose experts all fit");
    let (s, x) = spec.moe_slots.spill(spec.n_experts).expect("checked above");
    let mut gb = GraphBuilder::new(name);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let hid = spec.hidden;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let h2 = gb.add_persistent_tensor("rx_h2", SynDataType::Bf16, &[hid, t]);
    let rid = gb.add_persistent_tensor("rx_rid", SynDataType::Int32, &[ek, t]);
    let rwb = gb.add_persistent_tensor("rx_rwb", SynDataType::Bf16, &[ek, t]);
    let x2 = gb.add_persistent_tensor("rx_x2", SynDataType::Bf16, &[hid, t]);
    let mo = gb.add_persistent_tensor("rx_mo", SynDataType::Bf16, &[hid, t]);
    let table = gb.add_persistent_tensor("rx_ptab", SynDataType::Int32, &[spec.n_experts]);
    let ctl = gb.get_or_add_persistent_tensor(GATE_CTL, SynDataType::Int32, &[GATE_FLAG_LANES]);
    let blk = gb.add_persistent_tensor("rx_pblk", SynDataType::Int32, &[prefill_table_block_elems(spec, t)]);
    let sid = gb.add_intermediate("rx_sid", SynDataType::Int32, &[ek, t]);
    gb.add_node(
        "gaudium_moe_slot_gate",
        "rx_ptrans",
        &[rid, table, ctl],
        &[sid, blk],
        &u32_params(&[(s + x) as u32]),
    );
    let mut experts = stacked_views(&mut gb, "L_", "EW12", hid, 2 * ef, s);
    experts.extend(stacked_views(&mut gb, STAGE_PFX, "EW12", hid, 2 * ef, x));
    experts.extend(stacked_views(&mut gb, "L_", "EW3", ef, hid, s));
    experts.extend(stacked_views(&mut gb, STAGE_PFX, "EW3", ef, hid, x));
    let mp = MoeParamsV4 {
        activation: MOE_ACTIVATION_MODE_SILU,
        experts_min: 0,
        experts_max: (s + x) as u32 - 1,
        flags: MOE_FLAGS_FUSED_GEMM | MOE_FLAGS_PERMUTED_WEIGHTS,
        ..MoeParamsV4::default()
    };
    let r = gb.add_intermediate("rx_r", SynDataType::Bf16, &[hid, t]);
    let mut inputs = vec![h2, sid, rwb];
    inputs.extend_from_slice(&experts);
    gb.add_node("moe_bf16", "rx_moe", &inputs, &[r], crate::synapse::ops::as_param_bytes(&mp));
    let sr = gb.add_intermediate("rx_sr", SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16("rx_sr_add", mo, r, sr);
    let out = gb.add_persistent_tensor("L_out", SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16("rx_out_add", x2, sr, out);
    gb
}

/// i32 elements of the translation block of a super-tile prefill tile of `t` rows: the flag
/// vector and room for the tile's ids, in whole 64-lane vectors (what the slot gate writes).
/// (`ms_gate_ids` of the tile's assignments: `ms_gate_ids_covers`, `ms_gate_ids_whole`).
pub fn prefill_table_block_elems(spec: &ModelSpec, t: u64) -> u64 {
    let ids = crate::verified::ms_need(spec.experts_per_tok, t)
        .and_then(crate::verified::ms_gate_ids)
        .expect("a prefill tile's expert ids overflow");
    GATE_FLAG_LANES + ids
}

/// Binds layer `l`'s extra weights (see [`is_ext_layer_weight`]) under their generic per-layer
/// prefill names: `L<l>_<suffix>` -> `L_<suffix>`.
pub(crate) fn bind_ext_layer_weights(
    weights_addr: &BTreeMap<String, u64>,
    l: usize,
    pool: &mut BTreeMap<String, u64>,
) {
    let pfx = format!("L{l}_");
    // every key of layer l sorts inside [pfx, "L<l>`"): '`' is the byte after '_'
    let end = format!("L{l}`");
    let bounds = (
        std::ops::Bound::Included(pfx.as_str()),
        std::ops::Bound::Excluded(end.as_str()),
    );
    for (name, &addr) in weights_addr.range::<str, _>(bounds) {
        let suffix = &name[pfx.len()..];
        if is_ext_layer_weight(suffix) {
            pool.insert(format!("L_{suffix}"), addr);
        }
    }
}

/// Appends the MoE MLP of one layer after the post-attention norm (`x2` = the residual, `h2` =
/// its normed rows) and the layer tail: the residual add, fused with the next layer's input norm
/// when the caller asks for it. Returns `(layer output, next layer's normed input)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_moe_mlp(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x2: TensorId,
    h2: TensorId,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    append_moe_mlp_as(gb, spec, x2, h2, lpfx, lpfx, t, fused_anorm, wnext_norm)
}

/// [`append_moe_mlp`] with the layer's weights named `<wpfx><weight>` and every tensor and node
/// the pass creates named `<lpfx><name>`: several passes of one graph may run the same layer
/// (the MTP head's catch-up rows and its draft passes).
///
/// Routed form: the generic per-layer prefill recipes (`wpfx == "L_"`) end with the gated shared
/// expert's output `<lpfx>mo` and return it; [`build_prefill_routed_graph`] is the rest of the
/// layer. Every other graph is a decode-step pass and groups its rows ([`MOE_GROUP_ROWS`]).
/// Appends the MoE sublayer (`W_gate`/`W_up` + `W_router`/`W_sgate` -> `gaudium_moe_route` ->
/// `gaudium_moe_act` -> `W_down`, plus routed `moe_bf16` experts when `spec.moe_routed && include_routed`)
/// without adding a residual connection. Returns the MoE sublayer output `{hidden, t}`.
///
/// Used directly by both [`append_moe_mlp_as`] (1-stream residual) and `engine::qwen4` (4-stream
/// hyper-connection residual via `gaudium_hc_combine`).
/// Native FP8 routed experts (`moe_hf8`) with per-output-channel FP8 weights and static
/// per-expert intermediate dequantization scales (`EW_int_sa {1, NE}`).
///
/// Reuses the FP8 input cast `<site>_xq` / `<site>_sa` already emitted for `W_gate`/`W_up` via
/// [`crate::engine::fp8_graph::resolve_fp8_input`]. Static per-expert intermediate scaling
/// guarantees token-independent numerics (zero diff bits across `T=1, 4, 8, 256` measured on
/// Gaudi 2 SynapseAI 1.24).
#[allow(clippy::too_many_arguments)]
fn append_routed_experts_fp8(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rwb: TensorId,
    r_out: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    group_rows: u64,
) {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;

    let (h2_xq, h2_sa) = crate::engine::fp8_graph::resolve_fp8_input(gb, h2, hid, t);
    let w12 = stacked_views_typed(gb, wpfx, "EW12", SynDataType::Fp8_143, hid, 2 * ef, ne);
    let w3 = stacked_views_typed(gb, wpfx, "EW3", SynDataType::Fp8_143, ef, hid, ne);
    let s_int = stacked_views_1d_typed(gb, wpfx, "EW_int_sa", SynDataType::Float, 1, ne);
    let s12 = stacked_views_1d_typed(gb, wpfx, "EW12_scale", SynDataType::Float, 2 * ef, ne);
    let s3 = stacked_views_1d_typed(gb, wpfx, "EW3_scale", SynDataType::Float, hid, ne);

    let _cap = crate::verified::q4_moe_group_cap(t, group_rows);
    let n_groups = crate::verified::q4_moe_group_count(t, group_rows)
        .expect("q4_moe_group_count overflow");
    debug_assert_eq!(
        crate::verified::q4_moe_group_start(n_groups, t, group_rows),
        Some(t)
    );
    let sizes: Vec<u64> = (0..n_groups)
        .map(|i| {
            crate::verified::q4_moe_group_len(i, t, group_rows)
                .expect("q4_moe_group_len overflow")
        })
        .collect();
    let (xs, rids, rwbs, outs) = if n_groups == 1 {
        (vec![h2_xq], vec![rid], vec![rwb], vec![r_out])
    } else {
        let mk = |gb: &mut NeutralGraph, tag: &str, dt: SynDataType, d0: u64| -> Vec<TensorId> {
            sizes
                .iter()
                .enumerate()
                .map(|(i, &len)| gb.add_intermediate(format!("{lpfx}{tag}_g{i}"), dt, &[d0, len]))
                .collect()
        };
        let xs = mk(gb, "rx_xq", SynDataType::Fp8_143, hid);
        let rids = mk(gb, "rx_rid", SynDataType::Int32, ek);
        let rwbs = mk(gb, "rx_rwb", SynDataType::Bf16, ek);
        let outs = mk(gb, "rx_o", SynDataType::Bf16, hid);
        gb.op_split(format!("{lpfx}rx_xq_sp"), h2_xq, &xs, 1);
        gb.op_split(format!("{lpfx}rx_rid_sp"), rid, &rids, 1);
        gb.op_split(format!("{lpfx}rx_rwb_sp"), rwb, &rwbs, 1);
        (xs, rids, rwbs, outs)
    };
    let chunk_size = if spec.family == ModelFamily::Qwen4Moe {
        crate::verified::q4_moe_chunk_size(
            t,
            ne,
            Q4_MOE_PREFILL_CHUNK,
            Q4_MOE_MAX_CHUNKS_PER_EXPERT,
        ) as u32
    } else {
        0
    };
    let mp = MoeParamsV4 {
        activation: MOE_ACTIVATION_MODE_SILU,
        experts_min: 0,
        experts_max: (ne - 1) as u32,
        flags: MOE_FLAGS_FUSED_GEMM | MOE_FLAGS_PERMUTED_WEIGHTS,
        total_experts: if chunk_size > 0 { ne as u32 } else { 0 },
        chunk_size,
        ..Default::default()
    };
    for i in 0..n_groups as usize {
        let mut inputs = Vec::with_capacity(4 + 5 * ne as usize);
        inputs.push(xs[i]);
        inputs.push(rids[i]);
        inputs.push(rwbs[i]);
        inputs.extend_from_slice(&w12);
        inputs.extend_from_slice(&w3);
        inputs.push(h2_sa);
        inputs.extend_from_slice(&s_int);
        inputs.extend_from_slice(&s12);
        inputs.extend_from_slice(&s3);
        let pfx = if n_groups == 1 {
            lpfx.to_string()
        } else {
            format!("{lpfx}g{i}_")
        };
        gb.add_node(
            "moe_hf8",
            format!("{pfx}moe"),
            &inputs,
            &[outs[i]],
            crate::synapse::ops::as_param_bytes(&mp),
        );
    }
    if n_groups > 1 {
        gb.op_concat(format!("{lpfx}rx_cat"), &outs, r_out, 1);
    }
}

/// BF16 routed experts (`moe_bf16`) with `MOE_FLAGS_CALC_AMAX` for FP8 calibration prefill:
/// emits a second persistent output `<lpfx>eamax {NE}` (`Float`) holding the per-expert
/// intermediate activation absolute maxima `max(|silu(W1 x) * W2 x|)`.
#[allow(clippy::too_many_arguments)]
fn append_routed_experts_amax(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rwb: TensorId,
    r_out: TensorId,
    wpfx: &str,
    lpfx: &str,
) {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ef = spec.moe_intermediate;
    let mut experts = stacked_views(gb, wpfx, "EW12", hid, 2 * ef, ne);
    experts.extend(stacked_views(gb, wpfx, "EW3", ef, hid, ne));
    let mut inputs = Vec::with_capacity(3 + experts.len());
    inputs.push(h2);
    inputs.push(rid);
    inputs.push(rwb);
    inputs.extend_from_slice(&experts);
    let amax = gb.add_persistent_tensor(format!("{lpfx}eamax"), SynDataType::Float, &[ne]);
    let mp = MoeParamsV4 {
        activation: MOE_ACTIVATION_MODE_SILU,
        experts_min: 0,
        experts_max: (ne - 1) as u32,
        flags: MOE_FLAGS_FUSED_GEMM | MOE_FLAGS_PERMUTED_WEIGHTS | MOE_FLAGS_CALC_AMAX,
        ..Default::default()
    };
    gb.add_node(
        "moe_bf16",
        format!("{lpfx}moe"),
        &inputs,
        &[r_out, amax],
        crate::synapse::ops::as_param_bytes(&mp),
    );
}

/// Maximum batch rows for direct 24-TPC indexed routed-MoE matvec (covers K=0 decode and
/// speculative verify widths; wider prefill tiles use the MME `moe_bf16` / `moe_hf8` node).
pub const Q4_TPC_MOE_MAX_ROWS: u64 = 32;
/// Maximum `hidden` / `moe_intermediate` width staged in static VLM by `moe_idx_gaudi2.c` (`32 * 128`).
pub const Q4_TPC_MOE_VLM_CAP: u64 = 4096;
/// Maximum experts-per-token `K` accepted by the `gaudium_moe_idx_*` glue.
pub const Q4_TPC_MOE_MAX_K: u64 = 12;

/// Direct 24-TPC indexed routed-MoE pass (`gaudium_moe_idx_gu[_fp8]` -> `gaudium_moe_idx_dn[_fp8]`
/// -> `gaudium_moe_idx_sum`) reading only the `K` selected experts from the stacked `EW12` / `EW3`
/// tensors in place and fusing the shared-expert residual add `mo + r -> sr`.
#[allow(clippy::too_many_arguments)]
fn append_tpc_indexed_experts(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    mo: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    fp8: bool,
) {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let act = gb.add_intermediate(format!("{lpfx}idx_act"), SynDataType::Float, &[ef, ek, t]);
    let yp = gb.add_intermediate(format!("{lpfx}idx_yp"), SynDataType::Float, &[hid, ek, t]);
    if fp8 {
        let ew12 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW12"),
            SynDataType::Fp8_143,
            &[hid, 2 * ef, ne],
        );
        let s12 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW12_scale"),
            SynDataType::Float,
            &[2 * ef, ne],
        );
        let ew3 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW3"),
            SynDataType::Fp8_143,
            &[ef, hid, ne],
        );
        let s3 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW3_scale"),
            SynDataType::Float,
            &[hid, ne],
        );
        gb.add_node(
            "gaudium_moe_idx_gu_fp8",
            format!("{lpfx}moe_idx_gu"),
            &[h2, rid, ew12, s12],
            &[act],
            &[],
        );
        gb.add_node(
            "gaudium_moe_idx_dn_fp8",
            format!("{lpfx}moe_idx_dn"),
            &[act, rid, ew3, s3],
            &[yp],
            &[],
        );
    } else {
        let ew12 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW12"),
            SynDataType::Bf16,
            &[hid, 2 * ef, ne],
        );
        let ew3 = gb.get_or_add_persistent_tensor(
            format!("{wpfx}EW3"),
            SynDataType::Bf16,
            &[ef, hid, ne],
        );
        gb.add_node(
            "gaudium_moe_idx_gu",
            format!("{lpfx}moe_idx_gu"),
            &[h2, rid, ew12],
            &[act],
            &[],
        );
        gb.add_node(
            "gaudium_moe_idx_dn",
            format!("{lpfx}moe_idx_dn"),
            &[act, rid, ew3],
            &[yp],
            &[],
        );
    }
    gb.add_node(
        "gaudium_moe_idx_sum",
        format!("{lpfx}moe_idx_sum"),
        &[yp, rw, mo],
        &[sr],
        &[],
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_moe_sublayer(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    include_routed: bool,
    routed_group: u64,
    intermediates: bool,
) -> TensorId {
    append_moe_sublayer_with(
        gb,
        spec,
        h2,
        wpfx,
        lpfx,
        t,
        include_routed,
        routed_group,
        intermediates,
        crate::verified::Q4MoeMode::Q4MoeBf16,
        false,
        None,
    )
}

/// [`append_moe_sublayer`] with explicit verified routed-expert mode (`Q4MoeBf16`,
/// `Q4MoeBf16Amax`, or `Q4MoeHf8Static`), `keep_cal` (keeps `{lpfx}ms` / `{lpfx}m` persistent
/// for FP8 activation calibration), and optional `layer_node_start` (enabling Wave MME dense
/// MME ordering barriers when `gb.mme_wave()` is active).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_moe_sublayer_with(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    include_routed: bool,
    routed_group: u64,
    intermediates: bool,
    moe_mode: crate::verified::Q4MoeMode,
    keep_cal: bool,
    layer_node_start: Option<usize>,
) -> TensorId {
    append_moe_sublayer_inner(
        gb,
        spec,
        h2,
        wpfx,
        lpfx,
        t,
        include_routed,
        routed_group,
        intermediates,
        moe_mode,
        keep_cal,
        layer_node_start,
        None,
    )
}

/// Direct-SCAL wide prompt routed MoE sublayer, with the experts in the format `moe_mode` names.
/// `grouped` is the checked geometry and width; Synapse's own eligibility
/// (`WAVE_BF16_MAX_T = 64`) stays as it is.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_moe_sublayer_direct_grouped(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    wpfx: &str,
    lpfx: &str,
    grouped: crate::engine::mme_moe::DirectGrouped,
    routed_group: u64,
    moe_mode: crate::verified::Q4MoeMode,
    layer_node_start: Option<usize>,
) -> TensorId {
    append_moe_sublayer_inner(
        gb,
        spec,
        h2,
        wpfx,
        lpfx,
        grouped.rows(),
        true,
        routed_group,
        true,
        moe_mode,
        false,
        layer_node_start,
        Some(grouped),
    )
}

#[allow(clippy::too_many_arguments)]
fn append_moe_sublayer_inner(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    h2: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    include_routed: bool,
    routed_group: u64,
    intermediates: bool,
    moe_mode: crate::verified::Q4MoeMode,
    keep_cal: bool,
    layer_node_start: Option<usize>,
    direct_grouped: Option<crate::engine::mme_moe::DirectGrouped>,
) -> TensorId {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let routed = spec.moe_routed;
    let inter = device_inter(spec);
    let use_interm = intermediates && include_routed;
    let lin = |gb: &mut NeutralGraph, x: TensorId, w: &str, k: u64, n: u64, name: &str| {
        if use_interm {
            add_linear_bf16_interm(gb, x, w, k, n, t, name)
        } else {
            add_linear_bf16(gb, x, w, k, n, t, name)
        }
    };
    let buf = |gb: &mut NeutralGraph, name: String, dt: SynDataType, dims: &[u64]| {
        if use_interm {
            gb.add_intermediate(name, dt, dims)
        } else {
            gb.add_persistent_tensor(name, dt, dims)
        }
    };

    let consumer_fp8 = wpfx == lpfx
        && gb.fp8_matrix(&format!("{wpfx}W_gate"))
        && gb.fp8_matrix(&format!("{wpfx}W_up"))
        && gb.fp8_matrix(&format!("{wpfx}W_down"));
    let fuse_moe_act_fp8 = crate::engine::fp8_graph::fp8_moe_act_eligible(
        gb.fp8_weights(),
        consumer_fp8,
        !keep_cal && use_interm,
        ef,
        inter,
        256,
    );

    let (gate, up) = if fuse_moe_act_fp8 {
        (
            crate::engine::fp8_graph::add_linear_fp8_raw_interm(
                gb,
                h2,
                &format!("{wpfx}W_gate"),
                hid,
                inter,
                t,
                &format!("{lpfx}gate"),
            ),
            crate::engine::fp8_graph::add_linear_fp8_raw_interm(
                gb,
                h2,
                &format!("{wpfx}W_up"),
                hid,
                inter,
                t,
                &format!("{lpfx}up"),
            ),
        )
    } else {
        (
            lin(gb, h2, &format!("{wpfx}W_gate"), hid, inter, &format!("{lpfx}gate")),
            lin(gb, h2, &format!("{wpfx}W_up"), hid, inter, &format!("{lpfx}up")),
        )
    };

    // Router and shared-expert gate logits from the unquantised rows. The router's stay in f32 until
    // the experts are picked: rounded to the model dtype, scores that differ become equal, and the
    // choice between them falls to the lower number.
    // TODO(rusty-bends-overhaul): no rounding stands between the router's sums and the choice.
    let rl = {
        let w = gb.get_or_add_persistent_tensor(format!("{wpfx}W_router"), SynDataType::Bf16, &[hid, ne]);
        let y = buf(gb, format!("{lpfx}rlogit"), SynDataType::Float, &[ne, t]);
        gb.op_gemm(format!("{lpfx}rlogit_gemm"), h2, w, y, false, true);
        y
    };
    let sgl = lin(gb, h2, &format!("{wpfx}W_sgate"), hid, 1, &format!("{lpfx}sgl"));
    let rid = buf(gb, format!("{lpfx}rid"), SynDataType::Int32, &[ek, t]);
    let rw = buf(gb, format!("{lpfx}rw"), SynDataType::Float, &[ek, t]);
    let rwd = buf(gb, format!("{lpfx}rwd"), SynDataType::Bf16, &[ne, t]);
    let rw2 = buf(gb, format!("{lpfx}rw2"), SynDataType::Float, &[ne / 2 + 64, 2, t]);
    let rwb = buf(gb, format!("{lpfx}rwb"), SynDataType::Bf16, &[ek, t]);
    let route_flags = u32_params(&[if routed { 1u32 } else { 0u32 }]);
    gb.add_node(
        "gaudium_moe_route",
        format!("{lpfx}route"),
        &[rl, sgl],
        &[rid, rw, rwd, rw2, rwb],
        &route_flags,
    );

    // m = silu(g) * u * w per selected block, zeros elsewhere. Dense-masked: block 0 = expert 0.
    // Routed: the one block is the shared expert, whose weight is table slot NE (the shared gate).
    // When `fuse_moe_act_fp8` is active, pre-folded `W_gate_eff` / `W_up_eff` scales and the static
    // `{down_site}_cs` FP8 cast are fused directly into `gaudium_moe_act_fp8` -> `{down_site}_xq`.
    let first_block = if routed { ne as u32 } else { 0u32 };
    let m = if fuse_moe_act_fp8 {
        let sg = gb.get_or_add_persistent_tensor(
            format!("{wpfx}W_gate_eff"),
            SynDataType::Float,
            &[inter],
        );
        let su = gb.get_or_add_persistent_tensor(
            format!("{wpfx}W_up_eff"),
            SynDataType::Float,
            &[inter],
        );
        let ms_cs = gb.get_or_add_persistent_tensor(
            format!("{lpfx}{}_cs", down_site(spec)),
            SynDataType::Float,
            &[1],
        );
        let ms_xq = gb.add_intermediate(
            format!("{lpfx}{}_xq", down_site(spec)),
            SynDataType::Fp8_143,
            &[inter, t],
        );
        gb.add_node(
            "gaudium_moe_act_fp8",
            format!("{lpfx}moe_act"),
            &[gate, up, rw2, sg, su, ms_cs],
            &[ms_xq],
            &u32_params(&[ef as u32, first_block]),
        );
        ms_xq
    } else {
        let m = if keep_cal {
            gb.add_persistent_tensor(
                format!("{lpfx}{}", down_site(spec)),
                SynDataType::Bf16,
                &[inter, t],
            )
        } else {
            buf(
                gb,
                format!("{lpfx}{}", down_site(spec)),
                SynDataType::Bf16,
                &[inter, t],
            )
        };
        gb.add_node(
            "gaudium_moe_act",
            format!("{lpfx}moe_act"),
            &[gate, up, rw2],
            &[m],
            &u32_params(&[ef as u32, first_block]),
        );
        m
    };

    if routed && include_routed {
        let fp8_routed = crate::verified::q4_moe_is_hf8(moe_mode);
        let align = if fp8_routed { 256 } else { 128 };
        let all_resident = spec.moe_slots.spill(ne).is_none()
            && !trunk_layer(wpfx).is_some_and(|l| {
                crate::engine::moe_pack::is_packed(spec, l as u64)
                    || spec
                        .autoround_plan
                        .as_ref()
                        .is_some_and(|p| p.layer(l).is_some())
            });
        let use_tpc_idx = spec.family == ModelFamily::Qwen4Moe
            && crate::verified::q4_use_tpc_indexed_moe(
                routed,
                all_resident,
                keep_cal,
                t,
                Q4_TPC_MOE_MAX_ROWS,
                hid,
                ef,
                ek,
                Q4_TPC_MOE_MAX_K,
                ne,
                align,
                Q4_TPC_MOE_VLM_CAP,
            );
        let use_mme_wave_bf16 = gb.mme_wave()
            && !fp8_routed
            && wpfx.starts_with('L')
            && crate::engine::mme_moe::mme_wave_bf16_eligible(spec, true, keep_cal, t);
        let use_mme_wave_fp8 = gb.mme_wave()
            && fp8_routed
            && wpfx.starts_with('L')
            && crate::engine::mme_moe::mme_wave_fp8_eligible(spec, true, keep_cal, t);
        assert!(
            direct_grouped.is_none() || (!keep_cal && wpfx.starts_with('L')),
            "a direct grouped MoE requires a plain trunk layer"
        );
        let fp8_wave = match direct_grouped {
            Some(grouped) => fp8_routed.then(|| grouped.geometry()),
            None if use_mme_wave_fp8 => crate::engine::mme_moe::wave_geometry(ek, t, ne),
            None => None,
        };
        if let Some(geom) = fp8_wave.filter(|_| gb.fp8_matrix(&format!("{wpfx}W_down"))) {
            // Silicon A/B proved deferring FP8 `W_down` (`fp8_gemm_bf16`) after `last_w3` saves
            // 0.21-0.36 ms/step across K=0..7 by unblocking Wave 0 `W12` behind `moe_act_fp8`,
            // whereas BF16 `W_down` in `hybrid-moe-fp8` / BF16 already overlaps `mw_plan` +
            // `mw_gather` and regresses +0.01-0.09 ms when deferred.
            let sr = buf(gb, format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hid, t]);
            let meta_idx = trunk_layer(wpfx).unwrap_or(0) as u64;
            let dense_mme_before = layer_node_start
                .map(|start| gb.mme_nodes_since(start))
                .unwrap_or_default();
            let emit_w_down =
                |gb: &mut NeutralGraph, last_w3: &[crate::synapse::graph::NodeId]| -> TensorId {
                    let wd_start = gb.node_count();
                    let mo = lin(gb, m, &format!("{wpfx}W_down"), inter, hid, &format!("{lpfx}mo"));
                    let wd_mme = gb.mme_nodes_since(wd_start);
                    gb.add_dependencies(last_w3, &wd_mme);
                    mo
                };
            crate::engine::mme_moe::append_wave_moe_fp8_deferred(
                gb,
                spec,
                h2,
                rid,
                rw,
                sr,
                wpfx,
                lpfx,
                t,
                geom,
                meta_idx,
                &dense_mme_before,
                emit_w_down,
            );
            return sr;
        }
        let mo = lin(gb, m, &format!("{wpfx}W_down"), inter, hid, &format!("{lpfx}mo"));
        if spec.direct_experts {
            return crate::engine::direct_experts::append(gb, spec, h2, rid, rw, mo, wpfx, lpfx, t);
        }
        if let Some(grouped) = direct_grouped.filter(|_| !fp8_routed) {
            let sr = buf(gb, format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hid, t]);
            let meta_idx = trunk_layer(wpfx).unwrap_or(0) as u64;
            let dense_mme_before = layer_node_start
                .map(|start| gb.mme_nodes_since(start))
                .unwrap_or_default();
            crate::engine::mme_moe::append_wave_moe_bf16_direct_grouped(
                gb,
                spec,
                h2,
                rid,
                rw,
                mo,
                sr,
                wpfx,
                lpfx,
                meta_idx,
                &dense_mme_before,
                grouped,
            );
            return sr;
        }
        if use_mme_wave_bf16 || fp8_wave.is_some() {
            let sr = buf(gb, format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hid, t]);
            let meta_idx = trunk_layer(wpfx).unwrap_or(0) as u64;
            let dense_mme_before = layer_node_start
                .map(|start| gb.mme_nodes_since(start))
                .unwrap_or_default();
            if let Some(geom) = fp8_wave {
                crate::engine::mme_moe::append_wave_moe_fp8(
                    gb,
                    spec,
                    h2,
                    rid,
                    rw,
                    mo,
                    sr,
                    wpfx,
                    lpfx,
                    t,
                    geom,
                    meta_idx,
                    &dense_mme_before,
                );
            } else {
                crate::engine::mme_moe::append_wave_moe_bf16(
                    gb,
                    spec,
                    h2,
                    rid,
                    rw,
                    mo,
                    sr,
                    wpfx,
                    lpfx,
                    t,
                    meta_idx,
                    &dense_mme_before,
                );
            }
            return sr;
        }
        if use_tpc_idx {
            let sr = buf(gb, format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hid, t]);
            append_tpc_indexed_experts(gb, spec, h2, rid, rw, mo, sr, wpfx, lpfx, t, fp8_routed);
            return sr;
        }
        let r = buf(gb, format!("{lpfx}mlp_r"), SynDataType::Bf16, &[hid, t]);
        match moe_mode {
            crate::verified::Q4MoeMode::Q4MoeHf8Static => {
                append_routed_experts_fp8(gb, spec, h2, rid, rwb, r, wpfx, lpfx, t, routed_group);
            }
            crate::verified::Q4MoeMode::Q4MoeBf16Amax => {
                append_routed_experts_amax(gb, spec, h2, rid, rwb, r, wpfx, lpfx);
            }
            crate::verified::Q4MoeMode::Q4MoeBf16 => {
                append_routed_experts(gb, spec, h2, rid, rwb, r, wpfx, lpfx, t, routed_group, false);
            }
        }
        let sr = buf(gb, format!("{lpfx}mlp_sr"), SynDataType::Bf16, &[hid, t]);
        gb.op_add_bf16(format!("{lpfx}mlp_sr_add"), mo, r, sr);
        return sr;
    }

    lin(gb, m, &format!("{wpfx}W_down"), inter, hid, &format!("{lpfx}mo"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_moe_mlp_as(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x2: TensorId,
    h2: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    fused_anorm: bool,
    wnext_norm: Option<(&str, &str)>,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let routed = spec.moe_routed;
    let include_routed = !routed || wpfx != "L_";
    let mo = append_moe_sublayer(gb, spec, h2, wpfx, lpfx, t, include_routed, MOE_GROUP_ROWS, false);

    if routed && wpfx == "L_" {
        // generic per-layer prefill recipe: the routed experts and the tail run in the
        // routed-experts recipe of the tile (module docs)
        return (mo, None);
    }

    if fused_anorm {
        if let Some((next_w, next_h)) = wnext_norm {
            let (out, h_next) =
                add_fused_add_norm(gb, spec, x2, mo, next_w, &format!("{lpfx}out"), next_h, t);
            return (out, Some(h_next));
        }
    }
    let out = gb.add_persistent_tensor(format!("{lpfx}out"), SynDataType::Bf16, &[hid, t]);
    gb.op_add_bf16(format!("{lpfx}out_add"), x2, mo, out);
    (out, None)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::qwen3::{
        build_decode_step_graph, build_prefill_attn_layer_graph, build_prefill_linear_layer_graph,
    };
    use crate::synapse::graph::GraphBuilder;

    pub(crate) const QWEN36_MOE_CONFIG: &str = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
          }
        }"#;

    pub(crate) fn qwen36_moe_spec() -> ModelSpec {
        ModelSpec::from_config_json(QWEN36_MOE_CONFIG).unwrap()
    }

    #[test]
    fn moe_shape_is_supported_and_wide_mlp_is_257_blocks() {
        let spec = qwen36_moe_spec();
        spec.validate().unwrap();
        assert!(supported_shape(&spec));
        assert_eq!(wide_inter(&spec), 131_584);
        assert_eq!(spec.n_full_attention_layers(), 10);
        assert_eq!(spec.n_linear_layers(), 30);
        assert_eq!(spec.gdn_qkv_dim(), 8192);
        assert_eq!(spec.gdn_qkvz_dim(), 12288);
        assert_eq!(spec.qg_dim(), 8192);
        assert_eq!(spec.eos_token_ids, vec![248_044]);
    }

    #[test]
    fn bf16_and_fp8_moe_step_graphs_differ_only_by_fp8_tensors() {
        let mut spec = qwen36_moe_spec();
        let elfs = vec![("GAUDIUM_MOEACT_ELF".to_string(), "abcd".to_string())];
        let bf = build_decode_step_graph(&spec, 4096, 1, &elfs);
        spec.fp8_weights = true;
        let f8 = build_decode_step_graph(&spec, 4096, 1, &elfs);
        assert_ne!(bf.fingerprint("1.24.2"), f8.fingerprint("1.24.2"));

        let bfs = bf.persistent_tensor_specs();
        let f8s = f8.persistent_tensor_specs();
        let get = |v: &[(String, SynDataType, Vec<u64>, u64)], n: &str| {
            v.iter().find(|s| s.0 == n).cloned()
        };
        // wide MLP weights: bf16 vs fp8 codes, HF [out, in] layout as {K, N}
        let wg_bf = get(&bfs, "L0_W_gate").unwrap();
        let wg_f8 = get(&f8s, "L0_W_gate").unwrap();
        assert_eq!(wg_bf.2, vec![2048, 131_584]);
        assert_eq!(wg_bf.1, SynDataType::Bf16);
        assert_eq!(wg_f8.1, SynDataType::Fp8_143);
        assert_eq!(wg_bf.3, 2 * wg_f8.3);
        let wd = get(&f8s, "L0_W_down").unwrap();
        assert_eq!(wd.2, vec![131_584, 2048]);
        // router + shared gate stay bf16 in both
        for specs in [&bfs, &f8s] {
            assert_eq!(
                get(specs, "L0_W_router").unwrap().1,
                SynDataType::Bf16,
                "router dtype"
            );
            assert_eq!(get(specs, "L0_W_router").unwrap().2, vec![2048, 256]);
            assert_eq!(get(specs, "L0_W_sgate").unwrap().2, vec![2048, 1]);
            assert_eq!(get(specs, "L0_rw2").unwrap().2, vec![192, 2, 1]);
            assert_eq!(get(specs, "L0_rid").unwrap().2, vec![8, 1]);
            assert_eq!(get(specs, "L0_m").unwrap().2, vec![131_584, 1]);
        }
        // every FP8 graph tensor that is not in the BF16 graph is a cast, a cast scale or a weight scale
        let bf_names: std::collections::BTreeSet<&str> = bfs.iter().map(|s| s.0.as_str()).collect();
        let mut sites = 0usize;
        for s in &f8s {
            if bf_names.contains(s.0.as_str()) {
                continue;
            }
            let (_, suffix) = crate::engine::fp8_graph::split_layer_name(&s.0).unwrap();
            assert!(
                suffix.ends_with("_xq") || is_fp8_aux_suffix(suffix),
                "unexpected FP8-only tensor {}",
                s.0
            );
            if suffix.ends_with("_cs") {
                sites += 1;
            }
        }
        // 4 GEMM input sites per layer: h, core, h2, m
        assert_eq!(sites, 4 * 40);
        // W_ba, the lm head and the embedding are never quantised
        assert_eq!(get(&f8s, "L0_W_ba").unwrap().1, SynDataType::Bf16);
        assert_eq!(get(&f8s, "W_lm").unwrap().1, SynDataType::Bf16);
        assert!(get(&f8s, "L0_W_ba_scale").is_none());
        assert!(get(&f8s, "h_final_cs").is_none());
    }

    #[test]
    fn routed_form_keeps_the_shared_expert_dense_and_stacks_the_experts() {
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        spec.fp8_weights = true;
        assert_eq!(device_inter(&spec), 512);
        assert_eq!(down_site(&spec), "ms");
        let elfs: Vec<(String, String)> = Vec::new();
        let lin = build_prefill_linear_layer_graph(&spec, 4, &elfs);
        let specs = lin.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        // shared expert: an FP8 MLP of one block; its product is the `ms` cast site
        assert_eq!(get("L_W_gate").unwrap().2, vec![2048, 512]);
        assert_eq!(get("L_W_gate").unwrap().1, SynDataType::Fp8_143);
        assert_eq!(get("L_W_down").unwrap().2, vec![512, 2048]);
        assert_eq!(get("L_ms").unwrap().2, vec![512, 4]);
        assert!(get("L_ms_cs").is_some());
        assert!(get("L_m").is_none());
        // the layer recipe stops after the gated shared expert: no experts, no layer output
        assert!(get("L_EW12").is_none() && get("L_out").is_none() && get("L_mlp_r").is_none());
        for (_, src) in ROUTED_PREFILL_INPUTS {
            assert!(
                get(src).is_some(),
                "layer recipe must leave {src} for the experts recipe"
            );
        }
        // Dead single-consumer activations and FP8 casts are compiler-placed intermediates.
        assert!(lin.declared_intermediate_bytes() > 0);
        let att = build_prefill_attn_layer_graph(&spec, 4, 8192, 2, &elfs);
        let anames: Vec<String> = att
            .persistent_tensor_specs()
            .into_iter()
            .map(|s| s.0)
            .collect();
        assert!(!anames.iter().any(|n| n == "L_EW12" || n == "L_out"));

        // the routed-experts recipe: stacked BF16 experts (never quantised), the tail, 7 bindings
        let rx = build_prefill_routed_graph(&spec, 4, false);
        let rspecs = rx.persistent_tensor_specs();
        let rget = |n: &str| rspecs.iter().find(|s| s.0 == n).cloned();
        let ew12 = rget("L_EW12").unwrap();
        assert_eq!(
            (ew12.1, ew12.2.clone()),
            (SynDataType::Bf16, vec![2048, 1024, 256])
        );
        assert_eq!(rget("L_EW3").unwrap().2, vec![512, 2048, 256]);
        assert!(rget("L_EW12_scale").is_none());
        assert_eq!(rget("L_out").unwrap().2, vec![2048, 4]);
        assert_eq!(rget("rx_rid").unwrap().2, vec![8, 4]);
        assert_eq!(rspecs.len(), 8);
        assert!(is_ext_layer_weight("EW12") && is_ext_layer_weight("EW3"));
        // the per-expert views and the two sums are workspace intermediates, not launch bindings
        assert!(rget("L_EW12_v0").is_none());
        assert_eq!(
            rx.declared_intermediate_bytes(),
            2 * 256 * (2048 * 1024 * 2 + 512 * 2048 * 2) + 2 * 2048 * 4 * 2
        );
        // one recipe whatever the layer kind or chunk count; another per padded row count
        assert_eq!(
            rx.fingerprint("1.24.2"),
            build_prefill_routed_graph(&spec, 4, false).fingerprint("1.24.2")
        );
        assert_ne!(
            rx.fingerprint("1.24.2"),
            build_prefill_routed_graph(&spec, 8, false).fingerprint("1.24.2")
        );
        let dense = {
            let mut d = qwen36_moe_spec();
            d.fp8_weights = true;
            build_prefill_linear_layer_graph(&d, 4, &elfs)
        };
        assert_ne!(dense.fingerprint("1.24.2"), lin.fingerprint("1.24.2"));
        assert!(dense
            .persistent_tensor_specs()
            .iter()
            .any(|s| s.0 == "L_out"));
    }

    #[test]
    fn routed_prefill_rows_are_a_small_padded_set() {
        assert_eq!(routed_prefill_rows(1, 256), 8);
        assert_eq!(routed_prefill_rows(8, 256), 8);
        assert_eq!(routed_prefill_rows(9, 256), 16);
        assert_eq!(routed_prefill_rows(46, 256), 64);
        assert_eq!(routed_prefill_rows(129, 256), 256);
        assert_eq!(routed_prefill_rows(256, 256), 256);
        // a tile length that is not a power of two caps the set
        assert_eq!(routed_prefill_rows(150, 200), 200);
        assert_eq!(routed_prefill_rows(200, 200), 200);
        let set: std::collections::BTreeSet<u64> =
            (1..=256).map(|t| routed_prefill_rows(t, 256)).collect();
        assert_eq!(
            set.into_iter().collect::<Vec<_>>(),
            vec![8, 16, 32, 64, 128, 256]
        );
        for t in 1..=256u64 {
            assert!(routed_prefill_rows(t, 256) >= t);
        }
    }

    #[test]
    fn routed_step_groups_rows_and_shares_the_expert_views() {
        use crate::engine::qwen3::spec::build_spec_step_graph;
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        let count = |gb: &GraphBuilder, guid: &str, pfx: &str| {
            gb.node_io_views()
                .iter()
                .filter(|n| n.guid == guid && n.name.starts_with(pfx))
                .count()
        };
        // 8 verify rows: one node per layer; 9 rows: 8 + 1; 16 rows: 8 + 8
        for (t, groups) in [(1u64, 1usize), (8, 1), (9, 2), (16, 2), (17, 3)] {
            let gb = build_spec_step_graph(&spec, 4096, 1, t, t, None, &[]);
            assert_eq!(count(&gb, "moe_bf16", "L0_"), groups, "T={t}");
            assert_eq!(count(&gb, "moe_bf16", "L"), groups * 40, "T={t}");
            // one split per stacked tensor and layer whatever the group count
            assert_eq!(count(&gb, "split", "L0_EW"), 2, "T={t}");
            let views = gb.node_io_views();
            let nodes: Vec<_> = views
                .iter()
                .filter(|n| n.guid == "moe_bf16" && n.name.starts_with("L0_"))
                .collect();
            let rows: u64 = nodes.iter().map(|n| n.inputs[0].dims[1]).sum();
            assert_eq!(rows, t);
            for n in &nodes {
                assert!(n.inputs[0].dims[1] <= MOE_GROUP_ROWS);
                assert_eq!(n.inputs.len(), 3 + 2 * 256);
                // every group of the layer reads the same expert views
                assert_eq!(n.inputs[3].id, nodes[0].inputs[3].id);
                assert_eq!(n.inputs[514].id, nodes[0].inputs[514].id);
            }
        }
        // the one-row step keeps the graph (and so the cached recipe) of the ungrouped builder
        let k0 = build_decode_step_graph(&spec, 4096, 1, &[]);
        assert_eq!(count(&k0, "moe_bf16", "L"), 40);
        assert_eq!(count(&k0, "split", "L"), 80);
    }

    #[test]
    fn moe_mtp_head_runs_its_own_experts_in_every_pass() {
        use crate::engine::qwen3::spec::mtp;
        let dims = |gb: &GraphBuilder, n: &str| {
            gb.persistent_tensor_specs()
                .iter()
                .find(|t| t.0 == n)
                .map(|t| (t.1, t.2.clone()))
        };
        let count = |gb: &GraphBuilder, guid: &str, pfx: &str| {
            gb.node_io_views()
                .iter()
                .filter(|n| n.guid == guid && n.name.starts_with(pfx))
                .count()
        };
        // dense-masked form, FP8 trunk: the head's wide MLP stays BF16
        let mut spec = qwen36_moe_spec();
        spec.fp8_weights = true;
        assert!(mtp::Mtp::new(&spec, 4, 0, None).is_ok());
        assert_eq!(mtp::mtp_elfs(&spec)[0], "GAUDIUM_APREPF_G2Q8_ELF");
        let g = mtp::build_chain_step_graph(&spec, 4096, 1, 5, 5, 0, &[]);
        assert_eq!(
            dims(&g, "M_W_gate"),
            Some((SynDataType::Bf16, vec![2048, 131_584]))
        );
        assert_eq!(dims(&g, "L0_W_gate").unwrap().0, SynDataType::Fp8_143);
        assert_eq!(dims(&g, "M_W_router").unwrap().1, vec![2048, 256]);
        assert_eq!(dims(&g, "M_rid").unwrap().1, vec![8, 5]);
        assert_eq!(dims(&g, "d2_rid").unwrap().1, vec![8, 1]);
        assert_eq!(dims(&g, "d4_m").unwrap().1, vec![131_584, 1]);
        assert!(dims(&g, "d5_m").is_none() && dims(&g, "d2_act").is_none());
        assert_eq!(dims(&g, "next_ids").unwrap().1, vec![5]);
        for w in ["M_W_router", "M_W_sgate", "M_EW12", "M_EW3", "M_W_gate"] {
            assert!(mtp::is_mtp_weight(w), "{w}");
        }
        for a in ["M_rid", "M_rw2", "M_m", "d2_ms", "M_mlp_r"] {
            assert!(!mtp::is_mtp_weight(a), "{a}");
        }

        // routed form: catch-up node (5 rows) + 3 one-row draft passes on ONE set of views
        spec.moe_routed = true;
        let g = mtp::build_chain_step_graph(&spec, 4096, 1, 5, 5, 0, &[]);
        assert_eq!(dims(&g, "M_W_gate").unwrap().1, vec![2048, 512]);
        assert_eq!(dims(&g, "M_EW12").unwrap().1, vec![2048, 1024, 256]);
        assert_eq!(count(&g, "moe_bf16", "M_"), 1);
        assert_eq!(count(&g, "moe_bf16", "d"), 3);
        assert_eq!(count(&g, "split", "M_EW"), 2);
        assert_eq!(dims(&g, "d3_mlp_r").unwrap().1, vec![2048, 1]);
        // a step's draft count is chosen apart from its verify rows (several verify widths)
        let wide = mtp::build_chain_step_graph_kd(&spec, 4096, 1, 3, 6, 7, 0, &[], false, &Default::default());
        assert_eq!(dims(&wide, "tokens").unwrap().1, vec![1, 3]);
        assert_eq!(dims(&wide, "M_rid").unwrap().1, vec![8, 3]);
        assert_eq!(dims(&wide, "next_ids").unwrap().1, vec![7]);
        assert!(dims(&wide, "d6_tok").is_some() && dims(&wide, "d7_tok").is_none());
        let fixed = mtp::build_chain_step_graph_kd(&spec, 4096, 1, 3, 2, 7, 0, &[], false, &Default::default());
        assert_ne!(wide.fingerprint("x"), fixed.fingerprint("x"));
        assert_eq!(
            fixed.fingerprint("x"),
            mtp::build_chain_step_graph(&spec, 4096, 1, 3, 7, 0, &[]).fingerprint("x")
        );
        // the first block of a request and the prompt's MTP rows
        let first = mtp::build_first_graph(&spec, 4096, 1, 6, 0, None, &[]);
        assert_eq!(dims(&first, "mtp_first_ids").unwrap().1, vec![7]);
        assert_eq!(count(&first, "moe_bf16", ""), 6);
        let ctx = mtp::build_ctx_graph(&spec, 256, 4096, 1, &[]);
        assert_eq!(count(&ctx, "moe_bf16", ""), 0);
    }

    #[test]
    fn prefill_layer_graphs_name_ext_weights_generically() {
        let mut spec = qwen36_moe_spec();
        spec.fp8_weights = true;
        let elfs: Vec<(String, String)> = Vec::new();
        let lin = build_prefill_linear_layer_graph(&spec, 16, &elfs);
        let att = build_prefill_attn_layer_graph(&spec, 16, 4096, 1, &elfs);
        for gb in [&lin, &att] {
            let names: Vec<String> = gb
                .persistent_tensor_specs()
                .into_iter()
                .map(|s| s.0)
                .collect();
            for n in [
                "L_W_router",
                "L_W_sgate",
                "L_W_gate_scale",
                "L_W_down_scale",
                "L_h_cs",
                "L_h2_sa",
                "L_m_cs",
                "L_core_cs",
            ] {
                assert!(names.iter().any(|x| x == n), "missing {n}");
            }
            assert!(
                gb.all_tensor_specs().iter().any(|s| s.0 == "L_h2_xq"),
                "missing intermediate L_h2_xq"
            );
        }

        let mut weights = BTreeMap::new();
        for (i, n) in [
            "L1_W_router",
            "L1_W_sgate",
            "L1_W_gate_scale",
            "L1_h2_cs",
            "L1_h2_sa",
            "L1_W_gate",
            "L10_W_router",
            "L1_w_in",
        ]
        .iter()
        .enumerate()
        {
            weights.insert((*n).to_string(), 1000 + i as u64);
        }
        let mut pool = BTreeMap::new();
        bind_ext_layer_weights(&weights, 1, &mut pool);
        assert_eq!(pool.get("L_W_router"), Some(&1000));
        assert_eq!(pool.get("L_W_sgate"), Some(&1001));
        assert_eq!(pool.get("L_W_gate_scale"), Some(&1002));
        assert_eq!(pool.get("L_h2_cs"), Some(&1003));
        assert_eq!(pool.get("L_h2_sa"), Some(&1004));
        // plain weights are bound by the engine's own suffix lists; layer 10 is another layer
        assert_eq!(pool.len(), 5);
    }

    #[test]
    fn spilled_layers_gate_their_ids_and_stage_their_prefill() {
        use crate::engine::qwen3::spec::build_spec_step_graph;
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        let (e12, e3) = crate::engine::moe_slots::expert_bytes(&spec);
        let per_layer = 256 * (e12 + e3);
        // a cap 2.5 layers' worth short of the experts: the 40 layers give up 17 slots each (one
        // layer's worth of them comes back as the staging tensors)
        let budget = 40 * per_layer - 5 * per_layer / 2;
        let p = crate::engine::moe_slots::SlotPlan::new(&spec, budget, u64::MAX, 5).unwrap();
        assert_eq!(p.plan, crate::verified::MsPlan::MsSpill(40, 239));
        assert!(p.device_bytes() <= budget && p.host_bytes() == 40 * per_layer);
        // what the load allocates: every layer's slots and the staging tensors, within the cap
        let ms0 = p.moe_slots();
        let (s, x) = ms0.spill(256).unwrap();
        let slots: u64 = (0..40).map(|l| ms0.layer_slots(l, 40, 256)).sum();
        assert_eq!((s, x), (239, 17));
        assert!((slots + x) * (e12 + e3) <= budget);
        spec.moe_slots = p.moe_slots();
        assert_eq!(spec.moe_slots.gate_ids, 64);
        let count = |gb: &GraphBuilder, guid: &str| {
            gb.node_io_views().iter().filter(|n| n.guid == guid).count()
        };
        let gb = build_spec_step_graph(&spec, 4096, 1, 5, 5, None, &[]);
        assert_eq!(count(&gb, "gaudium_moe_slot_gate"), 40);
        let specs = gb.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(get("L7_EW12").unwrap().2, vec![2048, 1024, 239]);
        assert_eq!(get("L7_EW3").unwrap().2, vec![512, 2048, 239]);
        assert_eq!(get("L7_ESLOT").unwrap().2, vec![256]);
        assert_eq!(get("L7_EGATE").unwrap().2, vec![128]);
        assert_eq!(get(GATE_CTL).unwrap().2, vec![64]);
        // the expert-select node reads the slots at the gate's indices
        let views = gb.node_io_views();
        let node = views
            .iter()
            .find(|n| n.guid == "moe_bf16" && n.name.starts_with("L7_"))
            .unwrap();
        assert_eq!(node.inputs.len(), 3 + 2 * 239);
        let gate = views
            .iter()
            .find(|n| n.guid == "gaudium_moe_slot_gate" && n.name.starts_with("L7_"))
            .unwrap();
        assert_eq!(node.inputs[1].id, gate.outputs[0].id);
        // the MTP head's own experts are never spilled
        assert_eq!(count(&gb, "moe_bf16"), 40);
        // prefill of a spilled layer: the slots, then the staged experts
        let rx = build_prefill_routed_graph(&spec, 8, true);
        assert!(rx.recipe_name().contains("_S239_X17"));
        let rs = rx.persistent_tensor_specs();
        let rget = |n: &str| rs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(rget("L_EW12").unwrap().2, vec![2048, 1024, 239]);
        assert_eq!(rget("MS_EW12").unwrap().2, vec![2048, 1024, 17]);
        assert_eq!(rget("MS_EW3").unwrap().2, vec![512, 2048, 17]);
        let rv = rx.node_io_views();
        let n = rv.iter().find(|n| n.guid == "moe_bf16").unwrap();
        assert_eq!(n.inputs.len(), 3 + 2 * 256);
        // super-tile prefill of a spilled layer: the tile's ids turned into slot or staging
        // indices on the card through the layer's prefill table, then the slots and the staging
        let ra = build_prefill_routed_all_graph(&spec, 256, &[]);
        // the gate kernel's hash is in its recipe key
        let elf = [("GAUDIUM_MOESGATE_ELF".to_string(), "00ff".to_string())];
        assert_ne!(
            ra.fingerprint("drv"),
            build_prefill_routed_all_graph(&spec, 256, &elf).fingerprint("drv")
        );
        assert_eq!(ra.recipe_name(), "g_moe_rxa_T256_S239_X17");
        let ras = ra.persistent_tensor_specs();
        let aget = |n: &str| ras.iter().find(|s| s.0 == n).cloned();
        assert_eq!(aget("rx_ptab").unwrap().2, vec![256]);
        assert_eq!(aget("rx_pblk").unwrap().2, vec![64 + 8 * 256]);
        assert_eq!(aget("L_EW12").unwrap().2, vec![2048, 1024, 239]);
        assert_eq!(aget("MS_EW3").unwrap().2, vec![512, 2048, 17]);
        let rav = ra.node_io_views();
        let tr = rav.iter().find(|n| n.guid == "gaudium_moe_slot_gate").unwrap();
        let mo = rav.iter().find(|n| n.guid == "moe_bf16").unwrap();
        assert_eq!(mo.inputs.len(), 3 + 2 * 256);
        assert_eq!(mo.inputs[1].id, tr.outputs[0].id);
        assert_eq!(prefill_table_block_elems(&spec, 5), 64 + 64);
        // a cap that holds every expert spills nothing
        let all = crate::engine::moe_slots::SlotPlan::new(&spec, 40 * per_layer, 0, 5).unwrap();
        assert_eq!(all.plan, crate::verified::MsPlan::MsAll);
        // host memory for 20 layers only: 20 layers give up 34 slots each
        let half = crate::engine::moe_slots::SlotPlan::new(&spec, budget, 20 * per_layer, 5).unwrap();
        assert_eq!(half.plan, crate::verified::MsPlan::MsSpill(20, 222));
        assert_eq!(half.spilled_layers(), (20..40).collect::<Vec<_>>());
        // too little host memory for the spill: refused with the numbers, and with the cap this
        // host memory allows and the host memory this cap needs
        let e = crate::engine::moe_slots::SlotPlan::new(&spec, budget, per_layer, 5).unwrap_err();
        assert!(e.contains("the smallest cap is") && e.contains("--moe-cache-mb "), "{e}");
        assert!(e.contains("This cap needs") && e.contains("--moe-cache-host-mb "), "{e}");
        let mib = |s: &str, flag: &str| -> u64 {
            let at = s.find(flag).unwrap() + flag.len();
            s[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
        };
        let cap = mib(&e, "--moe-cache-mb ") << 20;
        let host = mib(&e, "--moe-cache-host-mb ") << 20;
        assert!(crate::engine::moe_slots::SlotPlan::new(&spec, cap, per_layer, 5).is_ok());
        assert!(crate::engine::moe_slots::SlotPlan::new(&spec, cap - (1 << 20), per_layer, 5).is_err());
        assert!(crate::engine::moe_slots::SlotPlan::new(&spec, budget, host, 5).is_ok());
        assert!(crate::engine::moe_slots::SlotPlan::new(&spec, budget, host - per_layer, 5).is_err());
        // a cap no host memory can make work says so
        let e = crate::engine::moe_slots::SlotPlan::new(&spec, per_layer, u64::MAX / 2, 5).unwrap_err();
        assert!(e.contains("No host memory makes this cap work"), "{e}");
    }

    #[test]
    fn packed_layers_expand_the_experts_of_a_pass_and_the_prefill_whole() {
        use crate::engine::qwen3::spec::build_spec_step_graph;
        use crate::verified::MpPlan;
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        spec.moe_slots.pack = MpPlan::MpPacked(2);
        let count = |gb: &GraphBuilder, guid: &str| {
            gb.node_io_views().iter().filter(|n| n.guid == guid).count()
        };
        // a verify pass of 5 rows: the last two layers number and expand their experts
        let gb = build_spec_step_graph(&spec, 4096, 1, 5, 5, None, &[]);
        assert_eq!(count(&gb, "gaudium_moe_pack_ids"), 2);
        assert_eq!(count(&gb, "gaudium_moe_expand"), 4);
        assert_eq!(count(&gb, "moe_bf16"), 40);
        let specs = gb.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(get("L38_EQ12").unwrap().2, vec![2048, 1024, 256]);
        assert_eq!(get("L38_ES12").unwrap().2, vec![16, 8, 256]);
        assert_eq!(get("L39_EQ3").unwrap().2, vec![512, 2048, 256]);
        assert_eq!(get("L39_ES3").unwrap().2, vec![4, 16, 256]);
        assert!(get("L38_EW12").is_none() && get("L37_EQ12").is_none());
        assert_eq!(get("L37_EW12").unwrap().2, vec![2048, 1024, 256]);
        // its bytes are what the plan counts for a layer
        let bytes: u64 = specs.iter().filter(|s| s.0.starts_with("L39_E")).map(|s| s.3).sum();
        assert_eq!(bytes, 256 * ((3 << 20) + 384));
        let views = gb.node_io_views();
        let node = views
            .iter()
            .find(|n| n.guid == "moe_bf16" && n.name.starts_with("L38_"))
            .unwrap();
        let ids = views
            .iter()
            .find(|n| n.guid == "gaudium_moe_pack_ids" && n.name.starts_with("L38_"))
            .unwrap();
        // one entry per assignment; the node reads the entries the numbering names
        assert_eq!(node.inputs.len(), 3 + 2 * 8 * 5);
        assert_eq!(node.inputs[1].id, ids.outputs[0].id);
        for e in views.iter().filter(|n| n.guid == "gaudium_moe_expand" && n.name.starts_with("L38_")) {
            assert_eq!(e.inputs[2].id, ids.outputs[1].id);
        }
        // a wide pass numbers each row group on its own
        let wide = build_spec_step_graph(&spec, 4096, 1, 12, 12, None, &[]);
        assert_eq!(count(&wide, "gaudium_moe_pack_ids"), 4);
        // the prefill: the whole layer into the staging tensors, the routed recipe unchanged
        let xa = build_expand_all_graph(&spec, None, &[]);
        // the expansion kernel's hash is in its recipe key
        let elf = [("GAUDIUM_MOEEXPAND_ELF".to_string(), "00ff".to_string())];
        assert_ne!(xa.fingerprint("drv"), build_expand_all_graph(&spec, None, &elf).fingerprint("drv"));
        let xs = xa.persistent_tensor_specs();
        let xget = |n: &str| xs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(xget("MS_EW12").unwrap().2, vec![2048, 1024, 256]);
        assert_eq!(xget("MS_EW3").unwrap().2, vec![512, 2048, 256]);
        assert_eq!(xget("L_EQ12").unwrap().2, vec![2048, 1024, 256]);
        assert_eq!(xget(crate::engine::moe_pack::SRC_ALL).unwrap().2, vec![256]);
        let plain = {
            let mut s = spec.clone();
            s.moe_slots = Default::default();
            build_prefill_routed_graph(&s, 256, false)
        };
        let same = build_prefill_routed_graph(&spec, 256, false);
        assert_eq!(same.recipe_name(), plain.recipe_name());
        assert_eq!(same.persistent_tensor_specs(), plain.persistent_tensor_specs());
    }

    #[test]
    fn hot_slots_serve_every_row_group_of_a_pass() {
        use crate::engine::qwen3::spec::build_spec_step_graph;
        use crate::verified::MpPlan;
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        spec.moe_slots.pack = MpPlan::MpPacked(2);
        (spec.moe_slots.hot, spec.moe_slots.hot_rows) = (100, 12);
        // 12 rows: two row groups, one slot table pass of the layer
        let gb = build_spec_step_graph(&spec, 4096, 1, 12, 12, None, &[]);
        let views = gb.node_io_views();
        let l38 = |guid: &str| {
            views
                .iter()
                .filter(|n| n.guid == guid && n.name.starts_with("L38_"))
                .cloned()
                .collect::<Vec<_>>()
        };
        let (hot, exp, sel) = (l38("gaudium_moe_hot"), l38("gaudium_moe_expandd"), l38("moe_bf16"));
        assert_eq!((hot.len(), exp.len(), sel.len()), (1, 2, 2));
        assert!(l38("gaudium_moe_pack_ids").is_empty() && l38("gaudium_moe_expand").is_empty());
        let specs = gb.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(get("L38_HW12").unwrap().2, vec![2048, 1024, 100]);
        assert_eq!(get("L38_HW3").unwrap().2, vec![512, 2048, 100]);
        assert_eq!(get("L38_HSTATE").unwrap().2, vec![crate::engine::moe_pack::HOT_STATE_ELEMS]);
        assert_eq!(get("L38_EQ12").unwrap().2, vec![2048, 1024, 256]);
        assert!(get("L38_EW12").is_none() && get("L37_HW12").is_none() && get("L37_EW12").is_some());
        for e in &exp {
            assert_eq!((e.inputs[2].id, e.inputs[3].id), (hot[0].outputs[1].id, hot[0].outputs[2].id));
        }
        let splits = l38("split");
        for n in &sel {
            // the slots are the node's experts, its ids are slots
            assert_eq!(n.inputs.len(), 3 + 2 * 100);
            let part = splits.iter().find(|s| s.outputs.iter().any(|o| o.id == n.inputs[1].id)).unwrap();
            assert_eq!(part.inputs[0].id, hot[0].outputs[0].id);
        }
        assert!(gb.persistent_reuse_off());
    }

    #[test]
    fn packed_slots_gate_number_and_expand_the_experts_of_a_pass() {
        use crate::engine::qwen3::spec::build_spec_step_graph;
        use crate::verified::{MpPlan, MsPlan};
        let mut spec = qwen36_moe_spec();
        spec.moe_routed = true;
        let cb = crate::engine::moe_pack::code_bytes(&spec).unwrap();
        assert_eq!(cb, (2 << 20, 1 << 20));
        // half of the codes on the card
        let p = crate::engine::moe_slots::SlotPlan::sized(&spec, cb, 40 * 128 * (cb.0 + cb.1), u64::MAX, 12).unwrap();
        let (s, x) = p.moe_slots().spill(256).unwrap();
        assert!(matches!(p.plan, MsPlan::MsSpill(40, _)) && s + x == 256);
        spec.moe_slots = p.moe_slots();
        spec.moe_slots.pack = MpPlan::MpPacked(40);
        let gb = build_spec_step_graph(&spec, 4096, 1, 12, 12, None, &[]);
        let views = gb.node_io_views();
        let l7 = |guid: &str| {
            views
                .iter()
                .filter(|n| n.guid == guid && n.name.starts_with("L7_"))
                .cloned()
                .collect::<Vec<_>>()
        };
        let specs = gb.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        // codes by slot, scales by expert, no BF16 store and no all-experts codes
        assert_eq!(get("L7_EQ12").unwrap().2, vec![2048, 1024, s]);
        assert_eq!(get("L7_EQ3").unwrap().2, vec![512, 2048, s]);
        assert_eq!(get("L7_ES12").unwrap().2, vec![16, 8, 256]);
        assert_eq!(get("L7_ES3").unwrap().2, vec![4, 16, 256]);
        assert!(get("L7_EW12").is_none());
        // one gate of the pass; each row group (8 + 4 rows) numbers its ids, with the gate's
        // indices beside them
        let (gates, ids, exp, sel) = (
            l7("gaudium_moe_slot_gate"),
            l7("gaudium_moe_pack_ids"),
            l7("gaudium_moe_expand"),
            l7("moe_bf16"),
        );
        assert_eq!((gates.len(), ids.len(), exp.len(), sel.len()), (1, 2, 4, 2));
        let splits = l7("split");
        let part_of = |id| splits.iter().find(|n| n.outputs.iter().any(|o| o.id == id)).unwrap().inputs[0].id;
        for (n, e) in ids.iter().zip(&sel) {
            assert_ne!(n.inputs[0].id, n.inputs[1].id);
            assert_eq!(part_of(n.inputs[1].id), gates[0].outputs[0].id);
            assert_eq!(part_of(n.inputs[0].id), gates[0].inputs[0].id);
            assert_eq!(e.inputs[1].id, n.outputs[0].id);
            // both expansions of the group read its codes' places and its experts' scales
            let of = exp.iter().filter(|e| e.inputs[2].id == n.outputs[1].id && e.inputs[3].id == n.outputs[2].id);
            assert_eq!(of.count(), 2);
        }
        // the prefill: slots and staged codes expanded together, by expert
        let xa = build_expand_all_graph(&spec, Some((s, x)), &[]);
        assert_eq!(xa.recipe_name(), format!("g_moe_xall_E256_S{s}_X{x}"));
        let xs = xa.persistent_tensor_specs();
        let xget = |n: &str| xs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(xget("L_EQ12").unwrap().2, vec![2048, 1024, s]);
        assert_eq!(xget("MS_EQ12").unwrap().2, vec![2048, 1024, x]);
        assert_eq!(xget("MS_EQ3").unwrap().2, vec![512, 2048, x]);
        assert_eq!(xget("MS_EW12").unwrap().2, vec![2048, 1024, 256]);
        assert_eq!(xget("rx_ptab").unwrap().2, vec![256]);
        for n in xa.node_io_views().iter().filter(|n| n.guid == "gaudium_moe_expand2") {
            assert_eq!(n.inputs.len(), 5);
        }
        // and the routed recipe of a layer that holds every expert
        let rx = build_prefill_routed_graph(&spec, 256, false);
        assert_eq!(rx.persistent_tensor_specs().iter().find(|s| s.0 == "L_EW12").unwrap().2, vec![2048, 1024, 256]);
    }

    #[test]
    fn q4_moe_chunk_size_pins_current_tuning() {
        use crate::verified::q4_moe_chunk_size;
        // Today's preferred 64-row prefill chunk on Qwen4-35B-A3B (T=2048, NE=256, max_ratio=32).
        assert_eq!(q4_moe_chunk_size(2048, 256, Q4_MOE_PREFILL_CHUNK, Q4_MOE_MAX_CHUNKS_PER_EXPERT), 64);
        assert_eq!(q4_moe_chunk_size(64, 256, Q4_MOE_PREFILL_CHUNK, Q4_MOE_MAX_CHUNKS_PER_EXPERT), 64);
        // Unaligned chunk, chunk > tile, and ratio > max_ratio fall back to 0 (vendor default).
        assert_eq!(q4_moe_chunk_size(2048, 256, 65, Q4_MOE_MAX_CHUNKS_PER_EXPERT), 0);
        assert_eq!(q4_moe_chunk_size(32, 256, Q4_MOE_PREFILL_CHUNK, Q4_MOE_MAX_CHUNKS_PER_EXPERT), 0);
        assert_eq!(q4_moe_chunk_size(2049, 256, Q4_MOE_PREFILL_CHUNK, Q4_MOE_MAX_CHUNKS_PER_EXPERT), 0);
    }

    #[test]
    fn autoround_mixed_bit_decode_hot_and_prefill_expand_graphs() {
        let cfg = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "quantization_config": {
            "quant_method": "auto-round",
            "bits": 3,
            "group_size": 64,
            "sym": true,
            "extra_config": {
              "layers.0": {"bits": 4, "group_size": 64},
              "layers.1.mlp.experts.gate_proj": {"bits": 2, "group_size": 32},
              "layers.1.mlp.experts.up_proj": {"bits": 2, "group_size": 32},
              "layers.3": {"bits": 16}
            }
          },
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(cfg).unwrap();
        assert!(!spec.fp8_quantized);
        spec.moe_routed = true;
        let plan = crate::engine::moe_autoround::ArPlan::build(&spec, 0, 1, false)
            .unwrap()
            .unwrap();
        assert_eq!(plan.ar_layer_count(), 3);
        assert!(plan.layer(3).is_none());
        spec.autoround_plan = Some(plan.clone());

        let gb = build_decode_step_graph(&spec, 4096, 1, &[]);
        let specs = gb.persistent_tensor_specs();
        let get = |n: &str| specs.iter().find(|s| s.0 == n).cloned();
        // L0: 4-bit g64 -> EW12 packed_d0=1024, ng=32; EW3 packed_d0=256, ng=8
        assert_eq!(get("L0_AQ12").unwrap().2, vec![1024, 1024, 256]);
        assert_eq!(get("L0_AS12").unwrap().2, vec![32, 1024, 256]);
        assert_eq!(get("L0_AZ12").unwrap().2, vec![32, 1024, 256]);
        assert_eq!(get("L0_AQ3").unwrap().2, vec![256, 2048, 256]);
        // L1: EW12 2-bit g32 -> packed_d0=512, ng=64; EW3 3-bit g64 -> packed_d0=192, ng=8
        assert_eq!(get("L1_AQ12").unwrap().2, vec![512, 1024, 256]);
        assert_eq!(get("L1_AS12").unwrap().2, vec![64, 1024, 256]);
        assert_eq!(get("L1_AQ3").unwrap().2, vec![192, 2048, 256]);
        assert_eq!(get("L1_AS3").unwrap().2, vec![8, 2048, 256]);
        // L2: 3-bit g64 -> EW12 packed_d0=768, ng=32
        assert_eq!(get("L2_AQ12").unwrap().2, vec![768, 1024, 256]);
        // L3: BF16 fallback
        assert_eq!(get("L3_EW12").unwrap().2, vec![2048, 1024, 256]);
        assert!(get("L3_AQ12").is_none());

        let views = gb.node_io_views();
        assert_eq!(
            views.iter().filter(|n| n.guid == "gaudium_moe_ar_expand").count(),
            6
        );
        assert_eq!(
            views.iter().filter(|n| n.guid == "gaudium_moe_pack_ids").count(),
            3
        );

        // Hot-slot mode under a 6 GiB budget
        let hot_plan = crate::engine::moe_autoround::ArPlan::build(&spec, 6u64 << 30, 1, true)
            .unwrap()
            .unwrap();
        assert!(hot_plan.hot > 0);
        spec.autoround_plan = Some(hot_plan.clone());
        let hgb = build_decode_step_graph(&spec, 4096, 1, &[]);
        let hviews = hgb.node_io_views();
        assert_eq!(
            hviews.iter().filter(|n| n.guid == "gaudium_moe_hot").count(),
            3
        );
        assert_eq!(
            hviews
                .iter()
                .filter(|n| n.guid == "gaudium_moe_ar_expandd")
                .count(),
            6
        );
        let hspecs = hgb.persistent_tensor_specs();
        let hget = |n: &str| hspecs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(
            hget("L1_HW12").unwrap().2,
            vec![2048, 1024, hot_plan.hot]
        );
        assert_eq!(
            hget("L1_HSTATE").unwrap().2,
            vec![crate::engine::moe_pack::HOT_STATE_ELEMS]
        );

        // Prefill whole-layer expansion graph
        let pair = plan.layer(1).unwrap();
        let xa = build_expand_all_ar_graph(&spec, pair, &[]);
        assert_eq!(xa.recipe_name(), "g_moe_arx_E256_b2g32_b3g64");
        let xspecs = xa.persistent_tensor_specs();
        let xget = |n: &str| xspecs.iter().find(|s| s.0 == n).cloned();
        assert_eq!(xget("L_AQ12").unwrap().2, vec![512, 1024, 256]);
        assert_eq!(xget("L_AQ3").unwrap().2, vec![192, 2048, 256]);
        assert_eq!(xget("MS_EW12").unwrap().2, vec![2048, 1024, 256]);
        assert_eq!(xget("MS_EW3").unwrap().2, vec![512, 2048, 256]);
        assert_eq!(xget(crate::engine::moe_pack::SRC_ALL).unwrap().2, vec![256]);
        let elf = [("GAUDIUM_MOEAR2EXP_ELF".to_string(), "beef".to_string())];
        assert_ne!(
            xa.fingerprint("drv"),
            build_expand_all_ar_graph(&spec, pair, &elf).fingerprint("drv")
        );
    }
}

//! MTP (multi-token prediction) drafter on the card: the target checkpoint's own MTP head drafts
//! the next tokens from the hidden rows a step has just verified.
//!
//! The head (`mtp.*` tensors of the target checkpoint, hybrid Qwen3.5 / 3.8 only) is one fusion
//! plus one full-attention layer with its own K/V cache over the whole sequence:
//!
//! ```text
//! row at position p:  x = W_fc_e . norm_e(embed(token[p + 1])) + W_fc_h . norm_h(h_final[p])
//!                     -> MTP layer (attends to its own rows <= p) -> mtp norm -> lm_head
//!                     -> argmax = a guess for token[p + 2]
//! ```
//!
//! What the card runs:
//! - **prefill** (`g_mtp_ctx_T*_C*`, one launch per prompt tile): the MTP layer's K/V rows of the
//!   prompt positions, from the trunk's last residual of the tile and the tile's tokens shifted
//!   by one;
//! - **first block** (`g_mtp_first_*`, once per request): the row of the last prompt position
//!   (its next token is the prefill's token) and the first drafts;
//! - **every step** (appended to the step recipe after the accept): the *catch-up* rows of the
//!   positions the step verified (ids = the verify argmaxes, `h` = the verify's `h_final` rows),
//!   written in place into the MTP cache, then `K - 1` recursive drafts. Draft 1 is the catch-up
//!   argmax of the accepted row; draft `i >= 2` feeds the previous draft's token and the previous
//!   pass's layer output back in at position `cursor_out + i - 2`.
//!
//! The catch-up rows past the accepted one hold wrong context, exactly like the trunk's rejected
//! verify rows: the next step's catch-up overwrites them before any row may attend to them (the
//! mask is by position). The recursive drafts must not overwrite the cache rows the next step
//! still reads as history, so they run the *fresh-window* attention builds: the cache is read
//! below `cursor_out` only and the drafts' own K/V rows live in a 256-slot window that each pass
//! copies forward. A draft therefore costs the same at any context length.
//!
//! The drafter only proposes: the verify decides every token, so nothing here affects exactness.
//!
//! Vision: the row of position `p` embeds the token at `p + 1`, and where that token is an
//! image token the fusion must read the image's own embedding row, never the embedding of the
//! image-pad token. A prompt tile with such rows runs the context pass in its image form
//! (`g_mtp_ctxi_*`, [`build_ctx_graph_image`]): its embedding rows `mc_e` are an input. The
//! trunk's own embed recipe gathers them (the same gather the text form runs inside its recipe)
//! and the tower's rows are copied over the image slots shifted by one
//! (`PromptLayout::overlaps_shifted`, the verified `vis_run_*` arithmetic). Tiles without such
//! rows, and every text-only request, launch the text form as before. The first block and every
//! step embed generated tokens only. Positions are RoPE positions of the trunk (`cursor`
//! based), never cache slots.

use std::borrow::Cow;

use super::super::*;
use super::dspine::{cat_slot_cols, packed_rows, split_slot_cols, StepSlot};
use super::SpecRuntime;
use crate::tree::TreeShape;

/// A fine-tune can retain the base model's MTP layer count while shipping only the
/// target. Check the fusion, norms and attention common to both expert layouts.
/// The packer still checks each tensor's shape and dtype.
// TODO(rusty-bends-overhaul): an absent MTP fusion or layer cannot be used as a drafter.
pub(crate) fn check_head(has: impl Fn(&str) -> bool) -> Result<(), String> {
    for name in [
        "mtp.fc.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.norm.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
    ] {
        if !has(name) {
            return Err(format!("--spec mtp: the checkpoint has no MTP head tensor '{name}'"));
        }
    }
    Ok(())
}

/// An index can rule out a head without opening shards. For a positive answer,
/// verify the actual headers with the same reader as the load, without copying weights.
// TODO(rusty-bends-overhaul): an index alone cannot establish that the MTP tensors are present.
pub(crate) fn check_checkpoint(dir: &std::path::Path) -> Result<(), String> {
    let index = dir.join("model.safetensors.index.json");
    match std::fs::read(&index) {
        Ok(bytes) => {
            let root = crate::json::parse_json_bytes(&bytes).map_err(|e| e.to_string())?;
            let map = root.get("weight_map").ok_or("missing safetensors weight_map")?;
            check_head(|name| map.get(name).and_then(|v| v.as_str()).is_some())?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("{}: {e}", index.display())),
    }
    let store = SafetensorsStore::open(dir).map_err(|e| format!("--spec mtp: {e}"))?;
    check_head(|name| store.find(name).is_some())
}

/// Kernel ELFs the MTP passes need beyond the trunk's and the verify's.
pub const MTP_ELFS: &[&str] = &[
    "GAUDIUM_APREPF_ELF",
    "GAUDIUM_ASOFTF_ELF",
    "GAUDIUM_ACOMBF_ELF",
    "GAUDIUM_SEL_ELF",
    "GAUDIUM_NEXTIDS_ELF",
];

/// [`MTP_ELFS`] for the target's attention shape: the fresh-window attention front end is built
/// per `(KV heads, query heads per KV head)` shape, and the MoE family's is `g2q8`.
pub fn mtp_elfs(spec: &ModelSpec) -> Vec<&'static str> {
    MTP_ELFS
        .iter()
        .map(|&e| {
            if e == "GAUDIUM_APREPF_ELF" && spec.n_kv_heads == 2 && spec.n_heads == 16 {
                "GAUDIUM_APREPF_G2Q8_ELF"
            } else {
                e
            }
        })
        .collect()
}

/// Kernel ELFs of the tree candidates (top-4 readouts, candidate table, verify ids).
pub const MTP_TREE_ELFS: &[&str] = &[
    "GAUDIUM_MTOPK1_ELF",
    "GAUDIUM_MTOPK2_ELF",
    "GAUDIUM_TREECAND_ELF",
    "GAUDIUM_TREEIDS_ELF",
];

/// Slots of the drafts' fresh window (the window softmax walks 256-slot blocks).
const NF: u64 = 256;
/// Candidates per drafted depth (the top-k kernels' build) and candidate-table columns.
const KT: u64 = 4;
const CM: u64 = 16;
/// Most drafts one step may chain (candidate-table columns `1..CM`).
pub const MTP_MAX_DRAFTS: u64 = CM - 1;

/// Weight / table names of the MTP head (bound from this module's weight arena).
pub fn is_mtp_weight(name: &str) -> bool {
    matches!(
        name,
        "mtp_w_e"
            | "mtp_w_h"
            | "mtp_w_norm"
            | "mtp_W_fc_e"
            | "mtp_W_fc_h"
            | "mtp_fpos"
            | "mtp_fz_k"
            | "mtp_fz_v"
            | "mtp_W_lmd"
            | "mtp_dv_ids"
    ) || name.strip_prefix("M_").is_some_and(|s| {
        matches!(
            s,
            "w_in"
                | "w_post"
                | "W_qg"
                | "W_k"
                | "W_v"
                | "qn_w"
                | "kn_w"
                | "W_o"
                | "W_gate"
                | "W_up"
                | "W_down"
        ) || crate::engine::moe::is_ext_layer_weight(s)
            && !s.ends_with("_cs")
            && !s.ends_with("_sa")
    })
}

/// The MTP layer's K/V cache (zeroed per request with the other drafter caches).
pub fn is_mtp_kv(name: &str) -> bool {
    matches!(name, "M_kcache" | "M_vcache")
}

/// Tensors of this module's graphs that are bound to buffers owned by the engine.
fn is_external(name: &str) -> bool {
    matches!(name, "mtp_ctx_x" | "ctx_cursor" | "mtp_h0")
}

/// Moves this module's weights and caches out of the scratch plan the generic pass put them in.
pub fn reclassify(
    weights: &mut BTreeMap<String, u64>,
    kv: &mut BTreeMap<String, u64>,
    act: &mut BTreeMap<String, u64>,
) {
    let names: Vec<String> = act.keys().cloned().collect();
    for name in names {
        if is_mtp_weight(&name) {
            let b = act.remove(&name).unwrap();
            let e = weights.entry(name).or_insert(0);
            *e = (*e).max(b);
        } else if is_mtp_kv(&name) {
            let b = act.remove(&name).unwrap();
            let e = kv.entry(name).or_insert(0);
            *e = (*e).max(b);
        } else if is_external(&name) {
            act.remove(&name);
        }
    }
}

// ============================================================================
// Graph passes
// ============================================================================

/// The BF16 readout matrix as the packer names it (the checkpoint's `lm_head`, or the tied
/// embedding table): the host source of a draft vocabulary's rows, whatever the device holds.
fn lm_weight(spec: &ModelSpec) -> &'static str {
    if spec.tie_word_embeddings {
        "embed_table"
    } else {
        "W_lm"
    }
}

/// Appends the readout of MTP rows `hn {H, T}`. `nvd > 0` reads only `nvd` rows of the
/// `lm_head` (a copy, `mtp_W_lmd`, of the rows [`draft_vocab_ids`]): drafts are guesses, so a
/// token outside the subset only costs an acceptance. Readout indices map back to token ids
/// through the table `mtp_dv_ids` ([`dv_map`]). `nvd == 0` reads every row of the load's own
/// readout matrix (`engine/lm_head.rs`: its FP8 codes when the head runs FP8).
fn add_draft_readout(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    hn: TensorId,
    nvd: u64,
    t: u64,
    y_name: &str,
) -> TensorId {
    if nvd > 0 {
        add_linear_bf16(gb, hn, "mtp_W_lmd", spec.hidden, nvd, t, y_name)
    } else {
        crate::engine::lm_head::add_lm_head(gb, spec, hn, t, y_name, true)
    }
}

pub use crate::engine::shared::drafts::draft_vocab::draft_vocab_ids;
pub(crate) use crate::engine::shared::drafts::draft_vocab::DV_TAIL;

/// Draft-vocabulary indices `li` (`dims`) -> token ids, as the persistent tensor `name`.
fn dv_map(gb: &mut GraphBuilder, li: TensorId, dims: &[u64], name: &str, nvd: u64) -> TensorId {
    let n: u64 = dims.iter().product();
    let tab = gb.get_or_add_persistent_tensor("mtp_dv_ids", SynDataType::Int32, &[1, nvd]);
    let flat = gb.add_intermediate(format!("{name}_flat"), SynDataType::Int32, &[n]);
    gb.op_reshape(format!("{name}_rs"), li, flat);
    let o2 = gb.add_intermediate(format!("{name}_o2"), SynDataType::Int32, &[1, n]);
    gb.add_node(
        "gather_fwd_i32",
        format!("{name}_dvmap"),
        &[tab, flat],
        &[o2],
        crate::synapse::ops::as_param_bytes(&crate::synapse::ops::GatherParams { axis: 1 }),
    );
    let out = gb.add_persistent_tensor(name, SynDataType::Int32, dims);
    gb.op_reshape(format!("{name}_rs_out"), o2, out);
    out
}

/// Argmax of `{V', t}` logits as token ids `{1, t}` named `name`.
fn append_argmax(
    gb: &mut GraphBuilder,
    logits: TensorId,
    name: &str,
    t: u64,
    nvd: u64,
) -> TensorId {
    if nvd == 0 {
        let tok = gb.add_persistent_tensor(name, SynDataType::Int32, &[1, t]);
        gb.op_argmax_bf16(format!("{name}_argmax"), logits, tok, 0);
        return tok;
    }
    let li = gb.add_persistent_tensor(format!("{name}_li"), SynDataType::Int32, &[1, t]);
    gb.op_argmax_bf16(format!("{name}_argmax"), logits, li, 0);
    dv_map(gb, li, &[1, t], name, nvd)
}

/// The MTP fusion over `t` rows: `x = W_fc_e . norm_e(e) + W_fc_h . norm_h(h)` and the MTP
/// layer's input norm of `x` (one fused node). `e` = embedding rows of the rows' next tokens.
fn append_fuse(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    e: TensorId,
    h: TensorId,
    ap: &str,
    t: u64,
) -> (TensorId, TensorId) {
    let hid = spec.hidden;
    let en = add_rmsnorm(gb, spec, e, "mtp_w_e", &format!("{ap}en"), t);
    let hn = add_rmsnorm(gb, spec, h, "mtp_w_h", &format!("{ap}hn"), t);
    let fe = add_linear_bf16(gb, en, "mtp_W_fc_e", hid, hid, t, &format!("{ap}fe"));
    let fh = add_linear_bf16(gb, hn, "mtp_W_fc_h", hid, hid, t, &format!("{ap}fh"));
    add_fused_add_norm(
        gb,
        spec,
        fe,
        fh,
        "M_w_in",
        &format!("{ap}x"),
        &format!("{ap}h"),
        t,
    )
}

/// Rows `t` of the MTP head written in place into the MTP cache at `cursor .. cursor + t`
/// (prefix `M_`): returns `(layer output, argmax tokens {1, t}, logits {V, t})`.
#[allow(clippy::too_many_arguments)]
fn append_inplace_rows(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    ids: TensorId,
    h_rows: TensorId,
    cursor: TensorId,
    t: u64,
    nch: u64,
    lmax: u64,
    nvd: u64,
) -> (TensorId, TensorId, TensorId) {
    let hid = spec.hidden;
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let e = gb.add_persistent_tensor("M_e", SynDataType::Bf16, &[hid, t]);
    gb.op_gather_bf16("M_embed", table, ids, e, 1);
    let (x, h64) = append_fuse(gb, spec, e, h_rows, "M_", t);
    let (out, hn) = append_attn_layer(
        gb,
        spec,
        x,
        Some(h64),
        cursor,
        rope_c,
        rope_s,
        "M_",
        t,
        nch,
        true,
        Some(("mtp_w_norm", "M_hfin")),
    );
    let hn = hn.expect("fused MTP norm");
    let logits = add_draft_readout(gb, spec, hn, nvd, t, "M_logits");
    let tok = append_argmax(gb, logits, "M_tok", t, nvd);
    (out, tok, logits)
}

/// Where a recursive draft sits: its position is `pos_cursor + pos_off`, the MTP cache is valid
/// below `pos_cursor + big_off`, and its K/V row goes to window slot `slot`.
struct DraftAt {
    kf_in: TensorId,
    vf_in: TensorId,
    pos_cursor: TensorId,
    pos_off: u32,
    big_off: u32,
    slot: u32,
}

struct DraftOut {
    out: TensorId,
    tok: TensorId,
    logits: TensorId,
    kf: TensorId,
    vf: TensorId,
}

/// The rest of a recursive draft after its attention, over `t` rows: the MTP layer's MLP and the
/// MTP norm: `(layer output, normed output)`.
fn append_draft_mlp(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    ap: &str,
    x: TensorId,
    attn: TensorId,
    t: u64,
) -> (TensorId, TensorId) {
    let (hid, inter) = (spec.hidden, spec.intermediate);
    let n = |s: &str| format!("{ap}{s}");
    // residual + norm + SwiGLU MLP + residual, fused with the MTP output norm
    let (x2, h2) = add_fused_add_norm(gb, spec, x, attn, "M_w_post", &n("x2"), &n("h2"), t);
    if spec.is_moe() {
        // a MoE target's MTP layer is a MoE layer too: the head's experts under this pass's names
        let (out, hn) = crate::engine::moe::append_moe_mlp_as(
            gb,
            spec,
            x2,
            h2,
            "M_",
            ap,
            t,
            true,
            Some(("mtp_w_norm", &n("hfin"))),
        );
        (out, hn.expect("fused MTP norm"))
    } else {
        let gate = add_linear_bf16(gb, h2, "M_W_gate", hid, inter, t, &n("gate"));
        let up = add_linear_bf16(gb, h2, "M_W_up", hid, inter, t, &n("up"));
        let act = gb.add_persistent_tensor(n("act"), SynDataType::Bf16, &[inter, t]);
        gb.op_silu_bf16(n("silu"), gate, act);
        let m = gb.add_persistent_tensor(n("m"), SynDataType::Bf16, &[inter, t]);
        gb.op_mult_bf16(n("mul"), act, up, m);
        let mo = add_linear_bf16(gb, m, "M_W_down", inter, hid, t, &n("mo"));
        add_fused_add_norm(gb, spec, x2, mo, "mtp_w_norm", &n("out"), &n("hfin"), t)
    }
}

/// One recursive draft (one row): fusion of `ids` and `h_in`, the MTP layer with the fresh-window
/// attention (cache below the step's new cursor + the window of this step's earlier drafts), the
/// MTP norm, `lm_head`, argmax.
#[allow(clippy::too_many_arguments)]
fn append_draft_pass(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    ap: &str,
    ids: TensorId,
    h_in: TensorId,
    at: &DraftAt,
    nch: u64,
    lmax: u64,
    nvd: u64,
) -> DraftOut {
    let hid = spec.hidden;
    let nh = spec.n_heads;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let r = nh / nkv;
    let b = nkv * nch;
    let n = |s: &str| format!("{ap}{s}");

    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let zero = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let fpos = gb.get_or_add_persistent_tensor("mtp_fpos", SynDataType::Int32, &[NF]);

    let e = gb.add_persistent_tensor(n("e"), SynDataType::Bf16, &[hid, 1]);
    gb.op_gather_bf16(n("embed"), table, ids, e, 1);
    let (x, h) = append_fuse(gb, spec, e, h_in, ap, 1);

    let qg = add_linear_bf16(gb, h, "M_W_qg", hid, spec.qg_dim(), 1, &n("qg"));
    let k = add_linear_bf16(gb, h, "M_W_k", hid, spec.kv_dim(), 1, &n("k"));
    let v = add_linear_bf16(gb, h, "M_W_v", hid, spec.kv_dim(), 1, &n("v"));
    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    let kbig = gb.get_or_add_persistent_tensor("M_kcache", SynDataType::Bf16, &[dh, KV_CHUNK, b]);
    let vbig = gb.get_or_add_persistent_tensor("M_vcache", SynDataType::Bf16, &[dh, KV_CHUNK, b]);

    let qb = gb.add_persistent_tensor(n("qb"), SynDataType::Bf16, &[dh, r, b]);
    let qb_f = gb.add_persistent_tensor(n("qb_f"), SynDataType::Bf16, &[dh, r, nkv]);
    let kf = gb.add_persistent_tensor(n("kf"), SynDataType::Bf16, &[dh, NF, nkv]);
    let vf = gb.add_persistent_tensor(n("vf"), SynDataType::Bf16, &[dh, NF, nkv]);
    // fresh-window build: params = position offset, window slot, chunk length of the cache
    gb.add_node(
        "gaudium_attn_prep",
        n("attn_prep"),
        &[
            qg,
            k,
            v,
            qn_w,
            kn_w,
            rope_c,
            rope_s,
            at.pos_cursor,
            at.kf_in,
            at.vf_in,
        ],
        &[qb, qb_f, kf, vf],
        &u32_params(&[at.pos_off, at.slot, KV_CHUNK as u32]),
    );

    // the cache below the new cursor (mode 1: no row of this pass is in it)
    let scores = gb.add_persistent_tensor(n("scores"), SynDataType::Float, &[KV_CHUNK, r, b]);
    gb.op_batch_gemm(n("qk"), qb, kbig, scores, false, true);
    let pm = gb.add_persistent_tensor(n("P"), SynDataType::Bf16, &[KV_CHUNK, r, b]);
    let stats = gb.add_persistent_tensor(n("stats"), SynDataType::Float, &[64, 2, r, b]);
    gb.add_node(
        "gaudium_attn_softmax_chunk",
        n("softmax"),
        &[scores, at.pos_cursor],
        &[pm, stats],
        &u32_params(&[1, nch as u32, at.big_off, 1]),
    );
    let ao_part = gb.add_persistent_tensor(n("ao_part"), SynDataType::Float, &[dh, r, b]);
    gb.op_batch_gemm(n("pv"), pm, vbig, ao_part, false, false);

    // the window: slot j is valid for the draft in slot s iff j <= s (table = slot index, query
    // position = the slot, read through a zero cursor)
    let sf = gb.add_persistent_tensor(n("scores_f"), SynDataType::Float, &[NF, r, nkv]);
    gb.op_batch_gemm(n("qk_f"), qb_f, kf, sf, false, true);
    let pf = gb.add_persistent_tensor(n("P_f"), SynDataType::Bf16, &[NF, r, nkv]);
    let stf = gb.add_persistent_tensor(n("stats_f"), SynDataType::Float, &[64, 2, r, nkv]);
    gb.add_node(
        "gaudium_attn_softmax_fresh",
        n("softmax_f"),
        &[sf, fpos, zero],
        &[pf, stf],
        &u32_params(&[1, at.slot]),
    );
    let aof = gb.add_persistent_tensor(n("ao_f"), SynDataType::Float, &[dh, r, nkv]);
    gb.op_batch_gemm(n("pv_f"), pf, vf, aof, false, false);

    let ao = gb.add_persistent_tensor(n("ao"), SynDataType::Float, &[dh, r, nkv]);
    gb.add_node(
        "gaudium_attn_combine",
        n("combine"),
        &[ao_part, stats, aof, stf],
        &[ao],
        &u32_params(&[nch as u32]),
    );
    let core = gb.add_persistent_tensor(n("core"), SynDataType::Bf16, &[nh * dh, 1]);
    gb.add_node(
        "gaudium_attn_post_f32",
        n("attn_post"),
        &[ao, qg],
        &[core],
        &[],
    );
    let attn = add_linear_bf16(gb, core, "M_W_o", nh * dh, hid, 1, &n("attn"));

    let (out, hn) = append_draft_mlp(gb, spec, ap, x, attn, 1);

    let logits = add_draft_readout(gb, spec, hn, nvd, 1, &n("logits"));
    let tok = append_argmax(gb, logits, &n("tok"), 1, nvd);
    DraftOut {
        out,
        tok,
        logits,
        kf,
        vf,
    }
}

/// The MTP section of a batched step (`slots` lanes side by side, `h_final` = the verify rows'
/// final norm over every slot's rows, slot by slot): what [`append_mtp`] does per slot, with the
/// fusion, the projections, the MLP and the readout run once over every slot's rows, so each
/// weight of the head and the readout is read once per pass whatever the slots.
///
/// The catch-up rows of every slot are projected and written into the slot's lane cache, but
/// only the slot's accepted row goes on past the attention core (the next step reads nothing
/// else of them): draft 1 is that row's argmax, and the recursive passes continue from it.
/// `{slot}next_ids {kd + 1}` = `[tokens[a], draft 1 .. draft kd]`.
#[allow(clippy::too_many_arguments)]
pub fn append_step_drafter_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    kd: u64,
    nvd: u64,
    h_final: TensorId,
    slots: &[StepSlot],
    nch: u64,
    lmax: u64,
    per_lane_rope: bool,
) {
    let (hid, nh, nkv, dh) = (spec.hidden, spec.n_heads, spec.n_kv_heads, spec.head_dim);
    let ts: Vec<u64> = slots.iter().map(|s| s.t).collect();
    let ones = vec![1u64; slots.len()];
    let b = packed_rows(&ones);
    let rows = packed_rows(&ts);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let shared_rope = (!per_lane_rope).then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]),
            gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]),
        )
    });
    let slot_rope: Vec<(TensorId, TensorId)> = slots
        .iter()
        .map(|sl| {
            shared_rope.unwrap_or_else(|| {
                (
                    gb.get_or_add_persistent_tensor(
                        format!("{}rope_c", sl.pfx),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                    gb.get_or_add_persistent_tensor(
                        format!("{}rope_s", sl.pfx),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                )
            })
        })
        .collect();
    let zero = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);

    // the catch-up rows: every slot's verify tokens and hidden rows
    let c_ids: Vec<TensorId> = slots
        .iter()
        .map(|sl| {
            let p = &sl.pfx;
            let ids = gb.add_persistent_tensor(format!("{p}mtp_c_ids"), SynDataType::Int32, &[sl.t]);
            gb.add_node(
                "gaudium_sel",
                format!("{p}mtp_c_ids_sel"),
                &[sl.tokens, zero],
                &[ids],
                &[],
            );
            ids
        })
        .collect();
    let all_ids = cat_slot_cols(gb, &c_ids, SynDataType::Int32, &[rows], 0, "mtp_c_ids_all");
    let e = gb.add_persistent_tensor("M_e", SynDataType::Bf16, &[hid, rows]);
    gb.op_gather_bf16("M_embed", table, all_ids, e, 1);
    let (x, h64) = append_fuse(gb, spec, e, h_final, "M_", rows);
    let (qg, k, v) = append_attn_proj(gb, spec, x, Some(h64), "M_", rows);
    let split = |gb: &mut GraphBuilder, x: TensorId, d: u64, what: &str| {
        split_slot_cols(
            gb,
            x,
            SynDataType::Bf16,
            d,
            &ts,
            &format!("M_{what}_split"),
            |j| format!("{}M_{what}", slots[j].pfx),
        )
    };
    let qgs = split(gb, qg, spec.qg_dim(), "qg");
    let ks = split(gb, k, spec.kv_dim(), "k");
    let vs = split(gb, v, spec.kv_dim(), "v");
    let attn_slots: Vec<AttnSlot> = slots
        .iter()
        .enumerate()
        .map(|(j, sl)| AttnSlot {
            qg: qgs[j],
            k: ks[j],
            v: vs[j],
            cursor: sl.cursor,
            rope_c: slot_rope[j].0,
            rope_s: slot_rope[j].1,
            spfx: format!("{}M_", sl.pfx),
            t: sl.t,
        })
        .collect();
    let cores = append_attn_core_slots(gb, spec, &attn_slots, "M_", nch);

    // the accepted row of every slot: its attention core and its fused input
    let xs = split(gb, x, hid, "x");
    let pick = |gb: &mut GraphBuilder, cols: &[TensorId], d: u64, what: &str| {
        let picked: Vec<TensorId> = slots
            .iter()
            .zip(cols)
            .map(|(sl, &c)| {
                let name = format!("{}M_{what}_a", sl.pfx);
                let o = gb.add_persistent_tensor(name.as_str(), SynDataType::Bf16, &[d, 1]);
                gb.op_gather_bf16(format!("{name}_pick"), c, sl.a_out, o, 1);
                o
            })
            .collect();
        cat_slot_cols(
            gb,
            &picked,
            SynDataType::Bf16,
            &[d, b],
            1,
            &format!("M_{what}_a_all"),
        )
    };
    let core = pick(gb, &cores, nh * dh, "core");
    let x = pick(gb, &xs, hid, "x");
    let attn = add_linear_bf16(gb, core, "M_W_o", nh * dh, hid, b, "M_attn");
    let (mut out, hn) = append_post_and_mlp(
        gb,
        spec,
        x,
        attn,
        "M_",
        b,
        true,
        Some(("mtp_w_norm", "M_hfin")),
    );
    let readout = |gb: &mut GraphBuilder, hn: TensorId, ap: &str| {
        let logits = add_draft_readout(gb, spec, hn, nvd, b, &format!("{ap}logits"));
        let tok = append_argmax(gb, logits, &format!("{ap}tok"), b, nvd);
        let flat = gb.add_intermediate(format!("{ap}draft_ids"), SynDataType::Int32, &[b]);
        gb.op_reshape(format!("{ap}draft_ids_rs"), tok, flat);
        flat
    };
    // every draft's token, per slot (`drafts[d][slot]`)
    let mut drafts = vec![readout(gb, hn.expect("fused MTP norm"), "M_")];

    // the recursive drafts: one row per slot, the fresh-window attention per slot
    let fpos = gb.get_or_add_persistent_tensor("mtp_fpos", SynDataType::Int32, &[NF]);
    let zk = gb.get_or_add_persistent_tensor("mtp_fz_k", SynDataType::Bf16, &[dh, NF, nkv]);
    let zv = gb.get_or_add_persistent_tensor("mtp_fz_v", SynDataType::Bf16, &[dh, NF, nkv]);
    let mut win = vec![(zk, zv); slots.len()];
    for d in 2..=kd {
        let ap = format!("d{d}_");
        let e = gb.add_persistent_tensor(format!("{ap}e"), SynDataType::Bf16, &[hid, b]);
        let last = *drafts.last().expect("the draft before");
        gb.op_gather_bf16(format!("{ap}embed"), table, last, e, 1);
        let (x, h) = append_fuse(gb, spec, e, out, &ap, b);
        let proj = |gb: &mut GraphBuilder, what: &str, d: u64| {
            let p = add_linear_bf16(
                gb,
                h,
                &format!("M_W_{what}"),
                hid,
                d,
                b,
                &format!("{ap}{what}"),
            );
            split_slot_cols(
                gb,
                p,
                SynDataType::Bf16,
                d,
                &ones,
                &format!("{ap}{what}_split"),
                |j| format!("{}{ap}{what}", slots[j].pfx),
            )
        };
        let qgs = proj(gb, "qg", spec.qg_dim());
        let ks = proj(gb, "k", spec.kv_dim());
        let vs = proj(gb, "v", spec.kv_dim());
        let rows: Vec<DraftRow> = slots
            .iter()
            .enumerate()
            .map(|(j, sl)| DraftRow {
                qg: qgs[j],
                k: ks[j],
                v: vs[j],
                rope_c: slot_rope[j].0,
                rope_s: slot_rope[j].1,
                kf_in: win[j].0,
                vf_in: win[j].1,
                pos_cursor: sl.cursor_out,
                pfx: sl.pfx.clone(),
            })
            .collect();
        let slot = (d - 2) as u32;
        let o = append_draft_attn_slots(gb, spec, &ap, &rows, slot, zero, fpos, nch);
        let cores: Vec<TensorId> = o.iter().map(|r| r.0).collect();
        win = o.iter().map(|r| (r.1, r.2)).collect();
        let core = cat_slot_cols(
            gb,
            &cores,
            SynDataType::Bf16,
            &[nh * dh, b],
            1,
            &format!("{ap}core_all"),
        );
        let attn = add_linear_bf16(gb, core, "M_W_o", nh * dh, hid, b, &format!("{ap}attn"));
        let hn;
        (out, hn) = append_draft_mlp(gb, spec, &ap, x, attn, b);
        drafts.push(readout(gb, hn, &ap));
    }

    // the next step's ids per slot
    let cols: Vec<Vec<TensorId>> = drafts
        .iter()
        .enumerate()
        .map(|(d, &all)| {
            if slots.len() == 1 {
                return vec![all];
            }
            let parts: Vec<TensorId> = slots
                .iter()
                .map(|sl| {
                    gb.add_intermediate(format!("{}draft{}", sl.pfx, d + 1), SynDataType::Int32, &[1])
                })
                .collect();
            gb.op_split(format!("draft{}_split", d + 1), all, &parts, 0);
            parts
        })
        .collect();
    for (j, sl) in slots.iter().enumerate() {
        let p = &sl.pfx;
        let first = gb.add_intermediate(format!("{p}mtp_next0"), SynDataType::Int32, &[1]);
        gb.add_node(
            "gaudium_sel",
            format!("{p}mtp_next0_sel"),
            &[sl.tokens, sl.a_out],
            &[first],
            &[],
        );
        let mut ids = vec![first];
        ids.extend(cols.iter().map(|c| c[j]));
        let next = gb.add_persistent_tensor(format!("{p}next_ids"), SynDataType::Int32, &[kd + 1]);
        gb.op_concat(format!("{p}mtp_next_ids"), &ids, next, 0);
    }
}

/// One slot's row of a recursive draft pass over several lanes: its projections, the window so
/// far, its position tensor and the prefix of its tensors (its lane's cache among them).
struct DraftRow {
    qg: TensorId,
    k: TensorId,
    v: TensorId,
    rope_c: TensorId,
    rope_s: TensorId,
    kf_in: TensorId,
    vf_in: TensorId,
    pos_cursor: TensorId,
    pfx: String,
}

/// The fresh-window attention of one recursive draft per slot ([`append_draft_pass`]'s, stage by
/// stage across the slots): the draft in window slot `slot` at `pos_cursor + slot`. Per slot:
/// the attention core and the window with the draft's row.
#[allow(clippy::too_many_arguments)]
fn append_draft_attn_slots(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    ap: &str,
    rows: &[DraftRow],
    slot: u32,
    zero: TensorId,
    fpos: TensorId,
    nch: u64,
) -> Vec<(TensorId, TensorId, TensorId)> {
    let (nh, nkv, dh) = (spec.n_heads, spec.n_kv_heads, spec.head_dim);
    let r = nh / nkv;
    let b = nkv * nch;
    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    let n = |row: &DraftRow, s: &str| format!("{}{ap}{s}", row.pfx);
    let mut st = Vec::with_capacity(rows.len());
    for row in rows {
        let cache = |gb: &mut GraphBuilder, c: &str| {
            gb.get_or_add_persistent_tensor(
                format!("{}M_{c}", row.pfx),
                SynDataType::Bf16,
                &[dh, KV_CHUNK, b],
            )
        };
        let (kbig, vbig) = (cache(gb, "kcache"), cache(gb, "vcache"));
        let qb = gb.add_persistent_tensor(n(row, "qb"), SynDataType::Bf16, &[dh, r, b]);
        let qb_f = gb.add_persistent_tensor(n(row, "qb_f"), SynDataType::Bf16, &[dh, r, nkv]);
        let kf = gb.add_persistent_tensor(n(row, "kf"), SynDataType::Bf16, &[dh, NF, nkv]);
        let vf = gb.add_persistent_tensor(n(row, "vf"), SynDataType::Bf16, &[dh, NF, nkv]);
        gb.add_node(
            "gaudium_attn_prep",
            n(row, "attn_prep"),
            &[
                row.qg,
                row.k,
                row.v,
                qn_w,
                kn_w,
                row.rope_c,
                row.rope_s,
                row.pos_cursor,
                row.kf_in,
                row.vf_in,
            ],
            &[qb, qb_f, kf, vf],
            &u32_params(&[slot, slot, KV_CHUNK as u32]),
        );
        st.push((qb, qb_f, kf, vf, kbig, vbig));
    }
    // the cache below the new cursor, and the window of this step's earlier drafts
    let mut scores = Vec::with_capacity(rows.len());
    for (row, &(qb, qb_f, kf, _, kbig, _)) in rows.iter().zip(&st) {
        let sc = gb.add_persistent_tensor(n(row, "scores"), SynDataType::Float, &[KV_CHUNK, r, b]);
        gb.op_batch_gemm(n(row, "qk"), qb, kbig, sc, false, true);
        let sf = gb.add_persistent_tensor(n(row, "scores_f"), SynDataType::Float, &[NF, r, nkv]);
        gb.op_batch_gemm(n(row, "qk_f"), qb_f, kf, sf, false, true);
        scores.push((sc, sf));
    }
    let mut probs = Vec::with_capacity(rows.len());
    for (row, &(sc, sf)) in rows.iter().zip(&scores) {
        let pm = gb.add_persistent_tensor(n(row, "P"), SynDataType::Bf16, &[KV_CHUNK, r, b]);
        let stats = gb.add_persistent_tensor(n(row, "stats"), SynDataType::Float, &[64, 2, r, b]);
        gb.add_node(
            "gaudium_attn_softmax_chunk",
            n(row, "softmax"),
            &[sc, row.pos_cursor],
            &[pm, stats],
            &u32_params(&[1, nch as u32, 0, 1]),
        );
        let pf = gb.add_persistent_tensor(n(row, "P_f"), SynDataType::Bf16, &[NF, r, nkv]);
        let stf = gb.add_persistent_tensor(n(row, "stats_f"), SynDataType::Float, &[64, 2, r, nkv]);
        gb.add_node(
            "gaudium_attn_softmax_fresh",
            n(row, "softmax_f"),
            &[sf, fpos, zero],
            &[pf, stf],
            &u32_params(&[1, slot]),
        );
        probs.push((pm, stats, pf, stf));
    }
    let mut parts = Vec::with_capacity(rows.len());
    for ((row, &(_, _, _, vf, _, vbig)), &(pm, _, pf, _)) in rows.iter().zip(&st).zip(&probs) {
        let ao_part = gb.add_persistent_tensor(n(row, "ao_part"), SynDataType::Float, &[dh, r, b]);
        gb.op_batch_gemm(n(row, "pv"), pm, vbig, ao_part, false, false);
        let aof = gb.add_persistent_tensor(n(row, "ao_f"), SynDataType::Float, &[dh, r, nkv]);
        gb.op_batch_gemm(n(row, "pv_f"), pf, vf, aof, false, false);
        parts.push((ao_part, aof));
    }
    rows.iter()
        .zip(&st)
        .zip(&probs)
        .zip(&parts)
        .map(
            |(((row, &(_, _, kf, vf, _, _)), &(_, stats, _, stf)), &(ao_part, aof))| {
                let ao =
                    gb.add_persistent_tensor(n(row, "ao"), SynDataType::Float, &[dh, r, nkv]);
                gb.add_node(
                    "gaudium_attn_combine",
                    n(row, "combine"),
                    &[ao_part, stats, aof, stf],
                    &[ao],
                    &u32_params(&[nch as u32]),
                );
                let core =
                    gb.add_persistent_tensor(n(row, "core"), SynDataType::Bf16, &[nh * dh, 1]);
                gb.add_node(
                    "gaudium_attn_post_f32",
                    n(row, "attn_post"),
                    &[ao, row.qg],
                    &[core],
                    &[],
                );
                (core, kf, vf)
            },
        )
        .collect()
}

/// Inputs of the MTP section of a recipe.
pub struct MtpIn {
    /// In-place rows (the catch-up of a step, or the single row of the first block).
    pub t: u64,
    /// Drafts produced (the next step's spine): draft 1 from the in-place rows, the rest recursive.
    pub kd: u64,
    pub nch: u64,
    pub lmax: u64,
    /// Rows of the draft readout (0 = the full `lm_head`).
    pub nvd: u64,
    /// `{t}` next tokens of the in-place rows, `{HID, t}` their `h_final` rows.
    pub ids: TensorId,
    pub h_rows: TensorId,
    /// `{1}`: the in-place row the drafts continue from (the accepted row).
    pub sel: TensorId,
    /// Position of in-place row 0.
    pub cursor: TensorId,
    /// Position tensor the recursive drafts count from, and their offsets: draft `i` sits at
    /// `draft_cursor + draft_off + i - 2`; the cache is valid below `draft_cursor + draft_off`.
    pub draft_cursor: TensorId,
    pub draft_off: u32,
}

/// What the MTP section produced: the in-place argmaxes / logits and the recursive drafts.
pub struct MtpOut {
    pub c_tok: TensorId,
    pub c_logits: TensorId,
    pub d_toks: Vec<TensorId>,
    pub d_logits: Vec<TensorId>,
}

/// Appends the in-place rows and the `kd - 1` recursive drafts.
pub fn append_mtp(gb: &mut GraphBuilder, spec: &ModelSpec, i: &MtpIn) -> MtpOut {
    let hid = spec.hidden;
    let (c_out, c_tok, c_logits) = append_inplace_rows(
        gb, spec, i.ids, i.h_rows, i.cursor, i.t, i.nch, i.lmax, i.nvd,
    );
    let zero = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let dh = spec.head_dim;
    let nkv = spec.n_kv_heads;
    let mut prev_k = gb.get_or_add_persistent_tensor("mtp_fz_k", SynDataType::Bf16, &[dh, NF, nkv]);
    let mut prev_v = gb.get_or_add_persistent_tensor("mtp_fz_v", SynDataType::Bf16, &[dh, NF, nkv]);
    let mut prev_out = c_out;
    let mut prev_tok = c_tok;
    let mut d_toks = Vec::new();
    let mut d_logits = Vec::new();
    for d in 2..=i.kd {
        let ap = format!("d{d}_");
        let ids = gb.add_persistent_tensor(format!("{ap}ids"), SynDataType::Int32, &[1]);
        let h_in = if d == 2 {
            gb.add_node(
                "gaudium_sel",
                format!("{ap}pick_id"),
                &[prev_tok, i.sel],
                &[ids],
                &[],
            );
            let h = gb.add_persistent_tensor(format!("{ap}h_in"), SynDataType::Bf16, &[hid, 1]);
            gb.op_gather_bf16(format!("{ap}pick_h"), prev_out, i.sel, h, 1);
            h
        } else {
            gb.add_node(
                "gaudium_sel",
                format!("{ap}pick_id"),
                &[prev_tok, zero],
                &[ids],
                &[],
            );
            prev_out
        };
        let at = DraftAt {
            kf_in: prev_k,
            vf_in: prev_v,
            pos_cursor: i.draft_cursor,
            pos_off: i.draft_off + (d as u32 - 2),
            big_off: i.draft_off,
            slot: d as u32 - 2,
        };
        let o = append_draft_pass(gb, spec, &ap, ids, h_in, &at, i.nch, i.lmax, i.nvd);
        prev_k = o.kf;
        prev_v = o.vf;
        prev_out = o.out;
        prev_tok = o.tok;
        d_toks.push(o.tok);
        d_logits.push(o.logits);
    }
    MtpOut {
        c_tok,
        c_logits,
        d_toks,
        d_logits,
    }
}

/// The next step's ids `{kd + 1}` of a chain: `[tokens[a], draft 1 .. draft kd]`.
pub fn append_chain_next_ids(
    gb: &mut GraphBuilder,
    tokens: TensorId,
    a: TensorId,
    m: &MtpOut,
    kd: u64,
    out_name: &str,
) -> TensorId {
    let rec = match m.d_toks.len() {
        0 => m.c_tok,
        1 => m.d_toks[0],
        n => {
            let rec = gb.add_persistent_tensor("mtp_drafts", SynDataType::Int32, &[1, n as u64]);
            gb.op_concat("mtp_drafts_cat", &m.d_toks, rec, 1);
            rec
        }
    };
    let next = gb.add_persistent_tensor(out_name, SynDataType::Int32, &[kd + 1]);
    gb.add_node(
        "gaudium_next_ids",
        "mtp_next_ids",
        &[tokens, a, m.c_tok, rec],
        &[next],
        &[],
    );
    next
}

/// Top-4 candidates (ids, softmax probabilities) per row of `{V, t}` logits.
fn append_topk(
    gb: &mut GraphBuilder,
    logits: TensorId,
    name: &str,
    t: u64,
    nvd: u64,
) -> (TensorId, TensorId) {
    let ch = (48 / t).max(1);
    let pv = gb.add_persistent_tensor(format!("{name}_pv"), SynDataType::Float, &[64, KT, ch, t]);
    let pi = gb.add_persistent_tensor(format!("{name}_pi"), SynDataType::Int32, &[64, KT, ch, t]);
    let ps = gb.add_persistent_tensor(format!("{name}_ps"), SynDataType::Float, &[64, ch, t]);
    gb.add_node(
        "gaudium_mtp_topk1",
        format!("{name}_topk1"),
        &[logits],
        &[pv, pi, ps],
        &[],
    );
    let ids_name = if nvd > 0 {
        format!("{name}_lids")
    } else {
        format!("{name}_ids")
    };
    let ids = gb.add_persistent_tensor(ids_name, SynDataType::Int32, &[KT, t]);
    let vals = gb.add_persistent_tensor(format!("{name}_vals"), SynDataType::Float, &[KT, t]);
    let probs = gb.add_persistent_tensor(format!("{name}_probs"), SynDataType::Float, &[KT, t]);
    gb.add_node(
        "gaudium_mtp_topk2",
        format!("{name}_topk2"),
        &[pv, pi, ps],
        &[ids, vals, probs],
        &[],
    );
    if nvd > 0 {
        let mapped = dv_map(gb, ids, &[KT, t], &format!("{name}_ids"), nvd);
        return (mapped, probs);
    }
    (ids, probs)
}

/// The next step's ids `{N}` of a tree shape: the spine is the drafts, a rank-`r` leaf at depth
/// `j` the `(r + 1)`-th candidate of the readout that produced spine draft `j`.
#[allow(clippy::too_many_arguments)]
pub fn append_tree_next_ids(
    gb: &mut GraphBuilder,
    tokens: TensorId,
    a: TensorId,
    dep: TensorId,
    m: &MtpOut,
    t_c: u64,
    kd: u64,
    depth_tab: TensorId,
    rank_tab: TensorId,
    n_nodes: u64,
    nvd: u64,
    out_name: &str,
) -> TensorId {
    let (c_top, c_prob) = append_topk(gb, m.c_logits, "mtp_ctop", t_c, nvd);
    let (d_tok, d_top, d_prob) = match m.d_toks.len() {
        0 => (m.c_tok, c_top, c_prob),
        n => {
            let mut tops = Vec::new();
            let mut probs = Vec::new();
            for (j, &lg) in m.d_logits.iter().enumerate() {
                let (ids, pr) = append_topk(gb, lg, &format!("mtp_dtop{}", j + 2), 1, nvd);
                tops.push(ids);
                probs.push(pr);
            }
            if n == 1 {
                (m.d_toks[0], tops[0], probs[0])
            } else {
                let n = n as u64;
                let tok = gb.add_persistent_tensor("mtp_drafts", SynDataType::Int32, &[1, n]);
                gb.op_concat("mtp_drafts_cat", &m.d_toks, tok, 1);
                let top = gb.add_persistent_tensor("mtp_dtop", SynDataType::Int32, &[KT, n]);
                gb.op_concat("mtp_dtop_cat", &tops, top, 1);
                let prob = gb.add_persistent_tensor("mtp_dprob", SynDataType::Float, &[KT, n]);
                gb.op_concat("mtp_dprob_cat", &probs, prob, 1);
                (tok, top, prob)
            }
        }
    };
    let cand = gb.add_persistent_tensor("mtp_cand", SynDataType::Int32, &[KT, CM]);
    let cprob = gb.add_persistent_tensor("mtp_cprob", SynDataType::Float, &[KT, CM]);
    gb.add_node(
        "gaudium_tree_cand",
        "mtp_tree_cand",
        &[tokens, a, dep, m.c_tok, c_top, d_tok, d_top, c_prob, d_prob],
        &[cand, cprob],
        &u32_params(&[kd as u32]),
    );
    let next = gb.add_persistent_tensor(out_name, SynDataType::Int32, &[n_nodes]);
    gb.add_node(
        "gaudium_tree_ids",
        "mtp_tree_ids",
        &[cand, depth_tab, rank_tab],
        &[next],
        &[],
    );
    next
}

/// A chain step with the MTP drafter: the verify / accept of `t` rows (the proven chain graph,
/// unchanged), the catch-up of those rows, `t - 2` recursive drafts, the next ids. The 1-row
/// fallback step near the end of the context only hands its token on.
pub fn build_chain_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    nvd: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_chain_step_graph_as(spec, lmax, nch, t, ns, nvd, elf_hashes, false)
}

/// [`build_chain_step_graph`], or (`sampled`) the chain step of a sampled request: the verify
/// rows sample on the card at their own positions (`g_spec_mtps_*`), the catch-up rows are fed
/// those sampled tokens, and the drafts stay the head's greedy guesses.
#[allow(clippy::too_many_arguments)]
pub fn build_chain_step_graph_as(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    nvd: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    build_chain_step_graph_kd(
        spec,
        lmax,
        nch,
        t,
        t.saturating_sub(1),
        ns,
        nvd,
        elf_hashes,
        sampled,
        &super::lookup::LookupOpts::default(),
    )
}

/// [`build_chain_step_graph_as`] with the drafts for the next step (`kd`) chosen apart from this
/// step's verify rows: a runtime with several verify widths drafts its widest block in every
/// step, so the width of the next step can be chosen when that step is enqueued (recipes
/// `g_spec_mtp*_T{t}_D{kd}_C{nch}`). `kd == t - 1` is the fixed-width step. `lookup`: prompt-lookup
/// rows after the drafts.
#[allow(clippy::too_many_arguments)]
pub fn build_chain_step_graph_kd(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    kd: u64,
    ns: u64,
    nvd: u64,
    elf_hashes: &[(String, String)],
    sampled: bool,
    lookup: &super::lookup::LookupOpts,
) -> GraphBuilder {
    let mut gb = super::build_spec_step_graph_as(spec, lmax, nch, t, ns, None, elf_hashes, sampled);
    let fam = if sampled { "mtps" } else { "mtp" };
    gb.set_recipe_name(if t > 1 && kd != t - 1 {
        format!("g_spec_{fam}_T{t}_D{kd}_C{nch}")
    } else {
        format!("g_spec_{fam}_T{t}_C{nch}")
    });
    let tokens = gb.get_or_add_persistent_tensor("tokens", SynDataType::Int32, &[1, t]);
    let a_out = gb.get_or_add_persistent_tensor("a_out", SynDataType::Int32, &[1]);
    if t == 1 {
        let next = gb.add_persistent_tensor("next_ids", SynDataType::Int32, &[1]);
        gb.add_node(
            "gaudium_sel",
            "mtp_next_ids",
            &[tokens, a_out],
            &[next],
            &[],
        );
        return gb;
    }
    let cursor = gb.get_or_add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let cursor_out = gb.get_or_add_persistent_tensor("cursor_out", SynDataType::Int32, &[1]);
    let h_final = gb.get_or_add_persistent_tensor("h_final", SynDataType::Bf16, &[spec.hidden, t]);
    let zero = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let c_ids = gb.add_persistent_tensor("mtp_c_ids", SynDataType::Int32, &[t]);
    gb.add_node(
        "gaudium_sel",
        "mtp_c_ids_sel",
        &[tokens, zero],
        &[c_ids],
        &[],
    );
    let m = append_mtp(
        &mut gb,
        spec,
        &MtpIn {
            t,
            kd,
            nch,
            lmax,
            nvd,
            ids: c_ids,
            h_rows: h_final,
            sel: a_out,
            cursor,
            draft_cursor: cursor_out,
            draft_off: 0,
        },
    );
    let tail = lookup.tail(kd + 1);
    let next_name = if tail.is_some() {
        super::dspine::LOOKUP_CHAIN
    } else {
        "next_ids"
    };
    append_chain_next_ids(&mut gb, tokens, a_out, &m, kd, next_name);
    if let Some(lt) = tail {
        let ids = gb.get_or_add_persistent_tensor("ids", SynDataType::Int32, &[t]);
        super::dspine::append_lookup_tail(&mut gb, &lt, ids, cursor, a_out, lmax, false);
    }
    gb
}

/// MTP K/V rows of a prefill tile: `mtp_ctx_x` = the trunk's last residual of the tile,
/// `mtp_ctx_ids` = the tile's tokens shifted by one, `ctx_cursor` = the tile's first position.
pub fn build_ctx_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    ctx_graph(spec, t, lmax, nch, elf_hashes, false)
}

/// [`build_ctx_graph`] for a tile with image rows: the embedding rows `mc_e` (the tile's tokens
/// shifted by one, image slots holding the image's own embeddings) are an input, filled before
/// the launch; everything after them is the text form's.
pub fn build_ctx_graph_image(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    ctx_graph(spec, t, lmax, nch, elf_hashes, true)
}

fn ctx_graph(
    spec: &ModelSpec,
    t: u64,
    lmax: u64,
    nch: u64,
    elf_hashes: &[(String, String)],
    image: bool,
) -> GraphBuilder {
    let form = if image { "ctxi" } else { "ctx" };
    let mut gb = GraphBuilder::new(format!("g_mtp_{form}_T{t}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let hid = spec.hidden;
    let nkv = spec.n_kv_heads;
    let dh = spec.head_dim;
    let r = (spec.n_heads / nkv) * t;
    // (the text form's tensors and nodes in the order its recipe key was first built with)
    let x_in = gb.add_persistent_tensor("mtp_ctx_x", SynDataType::Bf16, &[hid, t]);
    let ids = (!image).then(|| gb.add_persistent_tensor("mtp_ctx_ids", SynDataType::Int32, &[t]));
    let cursor = gb.add_persistent_tensor("ctx_cursor", SynDataType::Int32, &[1]);
    let table = (!image).then(|| {
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab])
    });
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    let h = add_rmsnorm(&mut gb, spec, x_in, "w_final", "mc_hf", t);
    let e = gb.add_persistent_tensor("mc_e", SynDataType::Bf16, &[hid, t]);
    if let (Some(table), Some(ids)) = (table, ids) {
        gb.op_gather_bf16("mc_embed", table, ids, e, 1);
    }
    let (_x, h64) = append_fuse(&mut gb, spec, e, h, "mc_", t);
    let qg = add_linear_bf16(&mut gb, h64, "M_W_qg", hid, spec.qg_dim(), t, "mc_qg");
    let k = add_linear_bf16(&mut gb, h64, "M_W_k", hid, spec.kv_dim(), t, "mc_k");
    let v = add_linear_bf16(&mut gb, h64, "M_W_v", hid, spec.kv_dim(), t, "mc_v");
    let qn_w = gb.get_or_add_persistent_tensor("M_qn_w", SynDataType::Float, &[dh]);
    let kn_w = gb.get_or_add_persistent_tensor("M_kn_w", SynDataType::Float, &[dh]);
    // only K / V are kept: one q block (never read) beside the cache of `nch` chunks
    let qb = gb.add_persistent_tensor("mc_qb", SynDataType::Bf16, &[dh, r, nkv]);
    let kc = gb.add_persistent_tensor("M_kcache", SynDataType::Bf16, &[dh, KV_CHUNK, nkv * nch]);
    let vc = gb.add_persistent_tensor("M_vcache", SynDataType::Bf16, &[dh, KV_CHUNK, nkv * nch]);
    // the prep writes these rows; the earlier rows are context (`GraphBuilder::mark_kept`)
    gb.mark_kept(kc);
    gb.mark_kept(vc);
    gb.add_node(
        "gaudium_attn_prep",
        "mc_attn_prep",
        &[qg, k, v, qn_w, kn_w, rope_c, rope_s, cursor],
        &[qb, kc, vc],
        &u32_params(&[0u32]),
    );
    gb
}

/// The first block of a request: the MTP row of the last prompt position `mtp_cur0` (next token
/// `mtp_tok0` = the prefill's token, `mtp_h0` = the prefill head's `h_final`), the recursive
/// drafts, and the first step's ids in `mtp_first_ids`.
pub fn build_first_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    kd: u64,
    nvd: u64,
    tree: Option<&TreeShape>,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let tag = tree.map_or_else(|| format!("K{kd}"), super::tree_step::shape_key);
    let mut gb = GraphBuilder::new(format!("g_mtp_first_{tag}_C{nch}"));
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let tok0 = gb.add_persistent_tensor("mtp_tok0", SynDataType::Int32, &[1, 1]);
    let cur0 = gb.add_persistent_tensor("mtp_cur0", SynDataType::Int32, &[1]);
    let h0 = gb.add_persistent_tensor("mtp_h0", SynDataType::Bf16, &[spec.hidden, 1]);
    let zero = gb.get_or_add_persistent_tensor("zero_slot", SynDataType::Int32, &[1]);
    let ids0 = gb.add_persistent_tensor("mtp_ids0", SynDataType::Int32, &[1]);
    gb.add_node("gaudium_sel", "mtp_ids0_sel", &[tok0, zero], &[ids0], &[]);
    let m = append_mtp(
        &mut gb,
        spec,
        &MtpIn {
            t: 1,
            kd,
            nch,
            lmax,
            nvd,
            ids: ids0,
            h_rows: h0,
            sel: zero,
            cursor: cur0,
            draft_cursor: cur0,
            draft_off: 1,
        },
    );
    match tree {
        None => {
            append_chain_next_ids(&mut gb, tok0, zero, &m, kd, "mtp_first_ids");
        }
        Some(shape) => {
            let n = shape.n_nodes() as u64;
            let key = super::tree_step::shape_key(shape);
            let depth = gb.get_or_add_persistent_tensor(
                format!("trt_{key}_depth"),
                SynDataType::Int32,
                &[n],
            );
            let rank = gb.get_or_add_persistent_tensor(
                format!("trt_{key}_rank"),
                SynDataType::Int32,
                &[n],
            );
            append_tree_next_ids(
                &mut gb,
                tok0,
                zero,
                zero,
                &m,
                1,
                kd,
                depth,
                rank,
                n,
                nvd,
                "mtp_first_ids",
            );
        }
    }
    gb
}

// ============================================================================
// Loaded drafter
// ============================================================================

/// The MTP head of a loaded engine: its own recipes and bindings.
pub struct Mtp {
    /// Drafts per step (the chain width, or the tree's spine).
    pub kd: u64,
    /// Rows of the draft readout (0 = the full `lm_head`).
    pub nvd: u64,
    /// Prompt-lookup rows after the drafts of a chain step.
    pub lookup: super::lookup::LookupOpts,
    tree: Option<TreeShape>,
    /// Ids of the first step (`kd + 1`, or the tree's nodes).
    n_first: usize,
    ctx: HashMap<(u64, u64), CompiledRecipe>,
    /// Image form of the context pass (tiles with image rows), compiled on first use.
    ctxi: HashMap<(u64, u64), CompiledRecipe>,
    first: HashMap<u64, CompiledRecipe>,
    pool: BTreeMap<String, u64>,
}

impl Mtp {
    /// Drafts of a step whose key asks for `key_kd`: with lookup rows every step drafts the
    /// block the load admitted (`ds_chain_block`), whatever rows it verifies.
    pub fn step_drafts(&self, key_kd: u64) -> u64 {
        if self.lookup.rows > 0 {
            self.kd
        } else {
            key_kd
        }
    }

    /// Checks that the target can carry the MTP passes (the checkpoint itself is checked when
    /// its tensors are packed).
    pub fn new(
        spec: &ModelSpec,
        kd: u64,
        nvd: u64,
        tree: Option<&TreeShape>,
    ) -> Result<Self, String> {
        if !nvd.is_multiple_of(128) || nvd > spec.vocab {
            return Err(format!(
                "--draft-vocab {nvd}: a multiple of 128, at most the vocabulary ({})",
                spec.vocab
            ));
        }
        let moe_ok =
            spec.family == ModelFamily::Qwen35Moe && crate::engine::moe::supported_shape(spec);
        if !(spec.family == ModelFamily::Qwen35Dense || moe_ok) || spec.head_dim != 256 {
            return Err(format!(
                "--spec mtp: the MTP drafter needs a hybrid Qwen3.5 / 3.8 target (dense or mixture-of-experts) with 256-channel attention heads (family {:?}, head_dim {})",
                spec.family, spec.head_dim
            ));
        }
        if spec.n_linear_layers() == 0 {
            return Err("--spec mtp: target without linear-attention layers".into());
        }
        if kd == 0 || kd > MTP_MAX_DRAFTS {
            return Err(format!(
                "--spec mtp: 1..={MTP_MAX_DRAFTS} drafts per step (got {kd})"
            ));
        }
        Ok(Self {
            kd,
            nvd,
            lookup: super::lookup::LookupOpts::default(),
            tree: tree.cloned(),
            n_first: tree.map_or(kd as usize + 1, |s| s.n_nodes()),
            ctx: HashMap::new(),
            ctxi: HashMap::new(),
            first: HashMap::new(),
            pool: BTreeMap::new(),
        })
    }

    /// [lanes] Names of the pool entries a lane owns: its K/V cache.
    pub fn lane_pool_names(&self) -> Vec<String> {
        self.pool.keys().filter(|n| is_mtp_kv(n)).cloned().collect()
    }

    /// [lanes] Exchanges the lane-owned pool entries with `lane`.
    pub fn swap_lane(&mut self, lane: &mut super::dspine::DSpineLane) {
        for (name, addr) in lane.pool.iter_mut() {
            if let Some(a) = self.pool.get_mut(name) {
                std::mem::swap(a, addr);
            }
        }
    }

    /// [lanes] Keeps `rope_c` / `rope_s` in the MTP pool matching the active lane's `weights_addr`.
    pub fn sync_rope(&mut self, weights: &BTreeMap<String, u64>) {
        if let Some(&a) = weights.get("rope_c") {
            self.pool.insert("rope_c".to_string(), a);
        }
        if let Some(&a) = weights.get("rope_s") {
            self.pool.insert("rope_s".to_string(), a);
        }
    }

    /// Graphs whose persistent tensors size this module's device plan.
    pub fn sizing_graphs(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        max_chunks: u64,
        prefill_tile: u64,
        elf_hashes: &[(String, String)],
    ) -> Vec<GraphBuilder> {
        vec![
            build_ctx_graph(spec, prefill_tile, lmax, max_chunks, elf_hashes),
            build_first_graph(
                spec,
                lmax,
                max_chunks,
                self.kd,
                self.nvd,
                self.tree.as_ref(),
                elf_hashes,
            ),
        ]
    }

    pub(super) fn needs_first_graph(&self, nch: u64) -> bool {
        !self.first.contains_key(&nch)
    }

    pub(super) fn first_graph(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        nch: u64,
        elf_hashes: &[(String, String)],
    ) -> GraphBuilder {
        build_first_graph(spec, lmax, nch, self.kd, self.nvd, self.tree.as_ref(), elf_hashes)
    }

    /// The head's own recipes of KV chunk count `nch` that a request compiles on first use
    /// (device-less pre-compilation): the prompt-tile rows and the first block, and with image
    /// input (`image`) the image form of the prompt-tile rows.
    pub fn lazy_graphs(
        &self,
        spec: &ModelSpec,
        lmax: u64,
        prefill_tile: u64,
        nch: u64,
        image: bool,
        elf_hashes: &[(String, String)],
    ) -> Vec<GraphBuilder> {
        let mut v = vec![
            build_ctx_graph(spec, prefill_tile, lmax, nch, elf_hashes),
            self.first_graph(spec, lmax, nch, elf_hashes),
        ];
        if image {
            v.push(build_ctx_graph_image(spec, prefill_tile, lmax, nch, elf_hashes));
        }
        v
    }

    /// Compiles the recipes whose workspace must be known before the allocation seal.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_eager(
        &mut self,
        spec: &ModelSpec,
        lmax: u64,
        prefill_tile: u64,
        elf_hashes: &[(String, String)],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<u64, String> {
        let first = build_first_graph(
            spec,
            lmax,
            1,
            self.kd,
            self.nvd,
            self.tree.as_ref(),
            elf_hashes,
        )
        .compile(Arc::clone(api), cache, driver_version)
        .map_err(|e| format!("compile mtp first block: {e}"))?;
        let ctx = build_ctx_graph(spec, prefill_tile, lmax, 1, elf_hashes)
            .compile(Arc::clone(api), cache, driver_version)
            .map_err(|e| format!("compile mtp ctx T={prefill_tile}: {e}"))?;
        if verbose {
            for r in [&first, &ctx] {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0)
                );
            }
        }
        let ws = first.ws_size.max(ctx.ws_size);
        self.first.insert(1, first);
        self.ctx.insert((prefill_tile, 1), ctx);
        Ok(ws)
    }

    /// Device bytes of one MTP weight / table.
    fn pack<'a>(
        name: &str,
        nvd: u64,
        spec: &ModelSpec,
        packer: &WeightPacker<'a>,
        layer: &WeightPacker<'a>,
    ) -> Result<Cow<'a, [u8]>, String> {
        let store = packer.store();
        // borrowed from the mapping, or produced on read (a GGUF head)
        let raw = |tensor: &str, shape: &[u64]| -> Result<Cow<'a, [u8]>, String> {
            let meta = store
                .get(tensor)
                .map_err(|e| format!("the checkpoint has no MTP head tensor '{tensor}': {e}"))?;
            if meta.dtype != "BF16" || meta.shape != shape {
                return Err(format!(
                    "MTP tensor '{tensor}': dtype {} shape {:?}, expected BF16 {shape:?}",
                    meta.dtype, meta.shape
                ));
            }
            store
                .tensor_data(tensor)
                .map_err(|e| format!("read '{tensor}': {e}"))
        };
        let hid = spec.hidden;
        match name {
            "mtp_w_e" => raw("mtp.pre_fc_norm_embedding.weight", &[hid]),
            "mtp_w_h" => raw("mtp.pre_fc_norm_hidden.weight", &[hid]),
            "mtp_w_norm" => raw("mtp.norm.weight", &[hid]),
            "mtp_W_fc_e" | "mtp_W_fc_h" => {
                // fc.weight [HID, 2 HID] = [W_e | W_h] per output row
                let src = raw("mtp.fc.weight", &[hid, 2 * hid])?;
                let half = (hid as usize) * 2;
                let off = if name == "mtp_W_fc_e" { 0 } else { half };
                let mut dst = Vec::with_capacity((hid as usize) * half);
                for row in src.chunks_exact(2 * half) {
                    dst.extend_from_slice(&row[off..off + half]);
                }
                Ok(Cow::Owned(dst))
            }
            "mtp_W_lmd" => {
                // the lm_head rows of the draft vocabulary, in table order
                let full = packer.pack_weight(lm_weight(spec))?;
                let row = (hid * 2) as usize;
                let mut dst = Vec::with_capacity(nvd as usize * row);
                for id in draft_vocab_ids(spec, nvd) {
                    let o = id as usize * row;
                    dst.extend_from_slice(&full[o..o + row]);
                }
                Ok(Cow::Owned(dst))
            }
            "mtp_dv_ids" => Ok(Cow::Owned(
                draft_vocab_ids(spec, nvd)
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect(),
            )),
            "mtp_fpos" => Ok(Cow::Owned(
                (0..NF as i32).flat_map(|i| i.to_le_bytes()).collect(),
            )),
            "mtp_fz_k" | "mtp_fz_v" => Ok(Cow::Owned(vec![
                0u8;
                (spec.head_dim * NF * spec.n_kv_heads * 2)
                    as usize
            ])),
            _ => {
                let what = name
                    .strip_prefix("M_")
                    .ok_or_else(|| format!("unknown MTP weight '{name}'"))?;
                layer.pack_weight(&format!("L0_{what}"))
            }
        }
    }

    /// After the seal: uploads the MTP head and binds its eager recipes.
    /// `pool` = every address an MTP recipe may bind (target weights + this module's buffers).
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        packer: &WeightPacker<'_>,
        stage: &mut PinnedBuf,
        weight_specs: &BTreeMap<String, u64>,
        addr: &BTreeMap<String, u64>,
        pool: BTreeMap<String, u64>,
        verbose: bool,
    ) -> Result<(), String> {
        let t0 = Instant::now();
        // the MTP layer is one full-attention layer stored as `mtp.layers.0.*`
        let mut lspec = spec.clone();
        lspec.text_prefix = "mtp.".into();
        lspec.layer_types = vec!["full_attention".into()];
        // The head runs in BF16 in every graph (its matrices are not `L<l>_*` names, so an FP8
        // trunk leaves them alone): a block-FP8 checkpoint's head matrices are dequantised here.
        lspec.fp8_weights = false;
        lspec.fp8_moe_experts = false;
        // [kv8] and its own cache is BF16 whatever the trunk's is (`kv_layer_dtype`): its V
        // projection keeps the BF16 row order
        lspec.kv_dtype = crate::engine::qwen3::kv8::cache_dtype(spec, "M_");
        let ext =
            crate::engine::fp8_pack::ExtPacker::new(packer.store(), &lspec, BTreeMap::new(), None);
        let mut layer = WeightPacker::new(packer.store(), &lspec);
        layer.ext = Some(&ext);
        let mut uploaded = 0u64;
        for (name, &bytes) in weight_specs {
            if !is_mtp_weight(name) {
                continue;
            }
            let data = Self::pack(name, self.nvd, spec, packer, &layer)?;
            if data.len() as u64 != bytes {
                return Err(format!(
                    "MTP weight '{name}' packed size {} != graph tensor size {bytes}",
                    data.len()
                ));
            }
            dev.upload_h2d_chunked(&data, addr[name], stage)
                .map_err(|e| format!("upload MTP weight '{name}': {e}"))?;
            uploaded += bytes;
        }
        if verbose {
            eprintln!(
                "[gaudium] mtp: uploaded {:.2} GiB MTP head (tensors mtp.* of the target checkpoint) in {:.2}s",
                uploaded as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        self.pool = pool;
        for r in self
            .first
            .values_mut()
            .chain(self.ctx.values_mut())
            .chain(self.ctxi.values_mut())
        {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
        }
        Ok(())
    }
}

/// After the trunk layers of a prefill tile: the MTP layer's K/V rows of the tile.
pub(super) fn prefill_tile(eng: &mut Qwen3Engine, pos: u64, tile_len: u64) -> Result<(), String> {
    let nch = chunks_for(pos + tile_len, eng.max_chunks);
    let x_final = if (eng.spec.n_layers as usize).is_multiple_of(2) {
        eng.pf_x0
    } else {
        eng.pf_x1
    };
    // Rows whose next token is an image token: `(emb_row, first_slot, count)` of the image's own
    // embedding rows (row r embeds token r + 1). Works for both card-vision (D2D) and host-vision (H2D).
    let image_runs: Vec<(usize, usize, usize)> = match eng.last_prompt_layout() {
        Some(layout) if eng.vision.is_some() => layout
            .overlaps_shifted(pos as usize, (pos + tile_len) as usize, 1)
            .collect(),
        _ => Vec::new(),
    };
    if eng.verbose && !image_runs.is_empty() {
        let rows: usize = image_runs.iter().map(|r| r.2).sum();
        eprintln!(
            "[gaudium] mtp: prefill tile at row {pos} ({tile_len} rows): {rows} rows embed image tokens (image form of the context pass)"
        );
    }
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        stage_io,
        pf_cursor,
        embed_recipes,
        vision,
        ..
    } = eng;
    let rt: &mut SpecRuntime = specdec.as_mut().expect("spec runtime");
    let SpecRuntime {
        mtp,
        prompt,
        elf_hashes,
        lmax,
        ..
    } = rt;
    let m = mtp.as_mut().expect("mtp drafter");
    let image = !image_runs.is_empty();
    let recipes = if image { &mut m.ctxi } else { &mut m.ctx };
    if let std::collections::hash_map::Entry::Vacant(slot) = recipes.entry((tile_len, nch)) {
        let form = if image { "ctxi" } else { "ctx" };
        let gb = if image {
            build_ctx_graph_image(spec, tile_len, *lmax, nch, elf_hashes)
        } else {
            build_ctx_graph(spec, tile_len, *lmax, nch, elf_hashes)
        };
        let mut r = gb
            .compile(Arc::clone(dev.api()), cache, driver_version)
            .map_err(|e| format!("compile mtp {form} T={tile_len} C={nch}: {e}"))?;
        r.bind_shared_workspace(dev)
            .map_err(|e| format!("bind mtp {form} T={tile_len} C={nch} ws: {e}"))?;
        slot.insert(r);
    }
    // the rows' next tokens; the last prompt position has none yet (the first block redoes it)
    let n = tile_len as usize;
    let buf = stage_io.as_mut_slice();
    for i in 0..n {
        let id = prompt.get(pos as usize + i + 1).copied().unwrap_or(0);
        buf[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
    }
    dev.copy_h2d_pinned_sync(stage_io, n * 4, m.pool["mtp_ctx_ids"])
        .map_err(|e| format!("mtp ctx ids H2D: {e}"))?;
    if image {
        // the rows' embeddings: the trunk's embed recipe of this tile length (the gather the
        // text form runs inside its recipe), then the image slots' own rows over the pad rows
        let mc_e = m.pool["mc_e"];
        let emb_recipe = embed_recipes
            .get(&tile_len)
            .ok_or_else(|| format!("mtp ctxi: no embed recipe of {tile_len} rows"))?;
        let mut emb_pool = BTreeMap::new();
        emb_pool.insert("embed_table".to_string(), m.pool["embed_table"]);
        emb_pool.insert("ids".to_string(), m.pool["mtp_ctx_ids"]);
        emb_pool.insert("x0".to_string(), mc_e);
        let emb_bind = select_exact_bindings(emb_recipe, &emb_pool)?;
        emb_recipe
            .launch_checked(dev, &emb_bind)
            .map_err(|e| format!("launch mtp ctxi embed T={tile_len}: {e}"))?;
        if let Some(tower) = vision.as_mut() {
            tower.splice_tile_runs(dev, &image_runs, pos as usize, 1, mc_e)?;
        }
    }
    let r = if image {
        &m.ctxi[&(tile_len, nch)]
    } else {
        &m.ctx[&(tile_len, nch)]
    };
    let mut pool = m.pool.clone();
    pool.insert("mtp_ctx_x".into(), x_final);
    pool.insert("ctx_cursor".into(), *pf_cursor);
    let exact = select_exact_bindings(r, &pool)?;
    r.launch_checked(dev, &exact)
        .map_err(|e| format!("launch mtp ctx T={tile_len} C={nch}: {e}"))
}

/// The first step's ids: `[first_tok, drafts ..]` (a tree: its nodes), drafted from the last
/// prompt position `prompt_len - 1`. Returns `blk` ids (padded).
pub(super) fn first_block(
    eng: &mut Qwen3Engine,
    first_tok: i32,
    prompt_len: u64,
    blk: usize,
) -> Result<Vec<i32>, String> {
    let mut ids = vec![first_tok; blk.max(1)];
    for v in ids.iter_mut().skip(1) {
        *v = 0;
    }
    let Some(&h0) = eng.head_scratch.get("h_final") else {
        return Ok(ids);
    };
    if prompt_len < 2 {
        // a one-token prompt ran the step recipe, not the prefill head: no hidden row to draft from
        return Ok(ids);
    }
    let nch = chunks_for(prompt_len, eng.max_chunks);
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        stage_io,
        ..
    } = eng;
    let rt: &mut SpecRuntime = specdec.as_mut().expect("spec runtime");
    let SpecRuntime {
        mtp,
        elf_hashes,
        lmax,
        ..
    } = rt;
    let m = mtp.as_mut().expect("mtp drafter");
    if m.needs_first_graph(nch) {
        let mut r = m.first_graph(spec, *lmax, nch, elf_hashes)
            .compile(Arc::clone(dev.api()), cache, driver_version)
            .map_err(|e| format!("compile mtp first block C={nch}: {e}"))?;
        r.bind_shared_workspace(dev)
            .map_err(|e| format!("bind mtp first block C={nch} ws: {e}"))?;
        m.first.insert(nch, r);
    }
    let buf = stage_io.as_mut_slice();
    buf[0..4].copy_from_slice(&first_tok.to_le_bytes());
    buf[64..68].copy_from_slice(&((prompt_len - 1) as i32).to_le_bytes());
    dev.copy_h2d_pinned_batch_sync(
        stage_io,
        &[(0, 4, m.pool["mtp_tok0"]), (64, 4, m.pool["mtp_cur0"])],
    )
    .map_err(|e| format!("mtp first block H2D: {e}"))?;
    let r = &m.first[&nch];
    let mut pool = m.pool.clone();
    pool.insert("mtp_h0".into(), h0);
    let exact = select_exact_bindings(r, &pool)?;
    r.launch_checked(dev, &exact)
        .map_err(|e| format!("launch mtp first block: {e}"))?;
    unsafe { dev.sync_stream(dev.compute_stream()) }
        .map_err(|e| format!("sync mtp first block: {e}"))?;
    let n = m.n_first.min(ids.len());
    dev.copy_d2h_pinned_sync(m.pool["mtp_first_ids"], stage_io, n * 4)
        .map_err(|e| format!("mtp first block D2H: {e}"))?;
    for (dst, &c) in ids
        .iter_mut()
        .zip(stage_io.as_slice()[..n * 4].as_chunks::<4>().0)
    {
        *dst = i32::from_le_bytes(c);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target_27b() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 64,
            "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn checkpoint_fixtures_split_fusion_per_output_row_and_number_fresh_positions() {
        use crate::engine::checkpoint_fixtures::{bf16s, write_head};
        use crate::engine::test_dir::TestDir;

        let dir = TestDir::new("fusion");
        write_head(&dir, None);
        let store = SafetensorsStore::open(&*dir).unwrap();
        let mut spec = target_27b();
        spec.hidden = 2;
        let packer = WeightPacker::new(&store, &spec);
        let pack = |name| Mtp::pack(name, 0, &spec, &packer, &packer).unwrap();
        // Two output rows [1 2 | 3 4] and [5 6 | 7 8].
        assert_eq!(&*pack("mtp_W_fc_e"), bf16s(&[1, 2, 5, 6]));
        assert_eq!(&*pack("mtp_W_fc_h"), bf16s(&[3, 4, 7, 8]));
        let positions: Vec<_> = (0..256i32).flat_map(i32::to_le_bytes).collect();
        assert_eq!(&*pack("mtp_fpos"), positions);
    }

    fn dims(gb: &GraphBuilder, n: &str) -> Option<Vec<u64>> {
        gb.persistent_tensor_specs()
            .iter()
            .find(|t| t.0 == n)
            .map(|t| t.2.clone())
    }

    #[test]
    fn names_are_classified_for_the_device_plan() {
        for w in [
            "M_W_qg",
            "M_w_in",
            "M_qn_w",
            "mtp_W_fc_e",
            "mtp_fpos",
            "mtp_fz_v",
        ] {
            assert!(is_mtp_weight(w), "{w}");
        }
        for a in ["M_qg", "M_out", "M_kcache", "d2_kf", "mtp_c_ids", "M_hfin"] {
            assert!(!is_mtp_weight(a), "{a}");
        }
        assert!(is_mtp_kv("M_kcache") && is_mtp_kv("M_vcache") && !is_mtp_kv("M_qb"));
        let mut w = BTreeMap::new();
        let mut kv = BTreeMap::new();
        let mut act: BTreeMap<String, u64> = [
            ("M_W_k", 10u64),
            ("M_kcache", 20),
            ("M_qg", 30),
            ("mtp_ctx_x", 40),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        reclassify(&mut w, &mut kv, &mut act);
        assert_eq!(w.get("M_W_k"), Some(&10));
        assert_eq!(kv.get("M_kcache"), Some(&20));
        assert_eq!(act.keys().cloned().collect::<Vec<_>>(), vec!["M_qg"]);
    }

    #[test]
    fn chain_step_keeps_the_verify_and_adds_catch_up_and_drafts() {
        let spec = target_27b();
        let gb = build_chain_step_graph(&spec, 8192, 2, 5, 5, 0, &[]);
        // the verify part is the chain graph: same tensors, same dims
        assert_eq!(dims(&gb, "tokens"), Some(vec![1, 5]));
        assert_eq!(dims(&gb, "L0_S_ckpt"), Some(vec![64, 256, 48, 5]));
        // catch-up over the 5 verified rows, in place in the MTP cache
        assert_eq!(dims(&gb, "M_kcache"), Some(vec![256, 4096, 8]));
        assert_eq!(dims(&gb, "M_tok"), Some(vec![1, 5]));
        // drafts 2..4 run on the fresh window; draft 5 does not exist (K = 4)
        assert_eq!(dims(&gb, "d2_kf"), Some(vec![256, 256, 4]));
        assert_eq!(dims(&gb, "d4_tok"), Some(vec![1, 1]));
        assert!(dims(&gb, "d5_tok").is_none());
        assert_eq!(dims(&gb, "next_ids"), Some(vec![5]));
        assert_eq!(dims(&gb, "mtp_drafts"), Some(vec![1, 3]));
        // the 1-row fallback hands its token on and drafts nothing
        let g1 = build_chain_step_graph(&spec, 8192, 2, 1, 5, 0, &[]);
        assert_eq!(dims(&g1, "next_ids"), Some(vec![1]));
        assert!(dims(&g1, "M_tok").is_none());
        // K = 1 and K = 2 need no concat
        let g2 = build_chain_step_graph(&spec, 4096, 1, 2, 5, 0, &[]);
        assert!(dims(&g2, "mtp_drafts").is_none() && dims(&g2, "d2_tok").is_none());
        assert_eq!(dims(&g2, "next_ids"), Some(vec![2]));
    }

    #[test]
    fn image_form_takes_its_embedding_rows_as_input() {
        let spec = target_27b();
        let text = build_ctx_graph(&spec, 512, 16384, 4, &[]);
        let image = build_ctx_graph_image(&spec, 512, 16384, 4, &[]);
        assert_eq!(text.recipe_name(), "g_mtp_ctx_T512_C4");
        assert_eq!(image.recipe_name(), "g_mtp_ctxi_T512_C4");
        // the image form neither gathers nor binds the ids or the table
        assert_eq!(dims(&text, "mtp_ctx_ids"), Some(vec![512]));
        assert!(dims(&image, "mtp_ctx_ids").is_none() && dims(&image, "embed_table").is_none());
        // its embedding rows are the trunk's embed recipe's output shape, and everything else
        // (names and dims, so the same planned buffers) is the text form's
        let emb = crate::engine::qwen3::build_embed_graph(&spec, 512);
        assert_eq!(dims(&image, "mc_e"), dims(&emb, "x0"));
        let names = |g: &GraphBuilder| -> Vec<(String, Vec<u64>)> {
            g.persistent_tensor_specs()
                .into_iter()
                .filter(|t| t.0 != "mtp_ctx_ids" && t.0 != "embed_table")
                .map(|t| (t.0, t.2))
                .collect()
        };
        let (mut a, mut b) = (names(&text), names(&image));
        a.sort();
        b.sort();
        assert_eq!(a, b);
    }

    #[test]
    fn context_and_first_block_share_the_cache_and_the_head_weights() {
        let spec = target_27b();
        let ctx = build_ctx_graph(&spec, 256, 16384, 4, &[]);
        assert_eq!(dims(&ctx, "M_kcache"), Some(vec![256, 4096, 16]));
        // one q block whatever the chunk count
        assert_eq!(dims(&ctx, "mc_qb"), Some(vec![256, 6 * 256, 4]));
        let first = build_first_graph(&spec, 16384, 1, 4, 0, None, &[]);
        assert_eq!(dims(&first, "mtp_first_ids"), Some(vec![5]));
        assert_eq!(dims(&first, "M_tok"), Some(vec![1, 1]));
        assert_eq!(dims(&first, "mtp_h0"), Some(vec![5120, 1]));
        for g in [&ctx, &first] {
            assert_eq!(dims(g, "M_W_qg"), Some(vec![5120, 12288]));
            assert_eq!(dims(g, "mtp_W_fc_h"), Some(vec![5120, 5120]));
        }
    }

    #[test]
    fn refuses_targets_without_an_mtp_layer_shape() {
        let cfg = r#"{"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288,
          "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
          "head_dim": 128, "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
          "tie_word_embeddings": false}"#;
        let dense = ModelSpec::from_config_json(cfg).unwrap();
        assert!(Mtp::new(&dense, 4, 0, None).is_err());
        let spec = target_27b();
        assert!(Mtp::new(&spec, 4, 0, None).is_ok());
        assert!(Mtp::new(&spec, 0, 0, None).is_err());
        assert!(Mtp::new(&spec, 4, 100, None).is_err());
        // a draft vocabulary shrinks the MTP readouts only: the verify keeps the full head
        let g = build_chain_step_graph(&spec, 4096, 1, 5, 5, 98304, &[]);
        assert_eq!(dims(&g, "mtp_W_lmd"), Some(vec![5120, 98304]));
        assert_eq!(dims(&g, "M_logits"), Some(vec![98304, 5]));
        assert_eq!(dims(&g, "d2_logits"), Some(vec![98304, 1]));
        assert_eq!(dims(&g, "mtp_dv_ids"), Some(vec![1, 98304]));
        assert_eq!(dims(&g, "M_tok_li"), Some(vec![1, 5]));
        assert_eq!(dims(&g, "M_tok"), Some(vec![1, 5]));
        // the subset: the lowest ids, then the control-token block at the lowest EOS id
        let mut s2 = spec.clone();
        s2.eos_token_ids = vec![248046, 248044];
        let ids = draft_vocab_ids(&s2, 98304);
        assert_eq!(ids.len(), 98304);
        assert_eq!(ids[98304 - 129], 98304 - 129);
        assert_eq!(ids[98304 - 128], 248044);
        assert_eq!(ids[98304 - 126], 248046);
        s2.eos_token_ids = vec![7];
        assert_eq!(draft_vocab_ids(&s2, 256), (0..256).collect::<Vec<i32>>());
        assert_eq!(dims(&g, "logits"), Some(vec![248320, 5]));
        assert!(Mtp::new(&spec, MTP_MAX_DRAFTS + 1, 0, None).is_err());
    }

    #[test]
    fn lookup_rows_follow_the_drafts_of_a_chain_step() {
        let spec = target_27b();
        let lookup = super::super::lookup::LookupOpts { rows: 11, cap: 16 };
        // the same four drafts, whatever rows the step verifies
        for (t, s) in [(5, false), (16, false), (16, true)] {
            let gb = build_chain_step_graph_kd(&spec, 4096, 1, t, 4, 16, 0, &[], s, &lookup);
            let specs = gb.persistent_tensor_specs();

            let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
            assert_eq!(dims(super::super::dspine::LOOKUP_CHAIN), Some(vec![5]));
            assert_eq!(dims("next_ids"), Some(vec![16]));
            assert_eq!(dims(super::super::dspine::LOOKUP_HIST_OUT), Some(vec![4096]));
            let tail = gb
                .node_io_views()
                .iter()
                .filter(|n| n.guid == "gaudium_pld_tailx")
                .count();
            assert_eq!(tail, 1);
            assert!(!gb.node_io_views().iter().any(|n| n.guid == "gaudium_pld_tail"));
        }
        // a 1-row step drafts nothing
        let one = build_chain_step_graph_kd(&spec, 4096, 1, 1, 4, 16, 0, &[], false, &lookup);
        assert!(one.node_io_views().iter().all(|n| n.guid != "gaudium_pld_tailx"));
        let plain = build_chain_step_graph_kd(&spec, 4096, 1, 5, 4, 16, 0, &[], false, &Default::default());
        assert!(plain.persistent_tensor_specs().iter().all(|t| t.0 != super::super::dspine::LOOKUP_CHAIN));
    }

    #[test]
    fn fp8_chain_step_preserves_persistent_h_final_for_mtp() {
        let mut spec = target_27b();
        spec.fp8_weights = true;

        let gb = build_chain_step_graph_kd(
            &spec,
            4096,
            1,
            5,
            4,
            5,
            0,
            &[],
            false,
            &Default::default(),
        );
        let h_final_specs: Vec<_> = gb
            .persistent_tensor_specs()
            .into_iter()
            .filter(|t| t.0 == "h_final")
            .collect();
        assert_eq!(h_final_specs.len(), 1);
        assert_eq!(h_final_specs[0].2, vec![spec.hidden, 5]);

        let views = gb.node_io_views();
        let prod_ids: Vec<usize> = views
            .iter()
            .flat_map(|n| n.outputs.iter())
            .filter(|t| t.name == "h_final" && t.persistent)
            .map(|t| t.id)
            .collect();
        let mtp_cons_ids: Vec<usize> = views
            .iter()
            .filter(|n| n.name.starts_with("M_") || n.name.starts_with("mtp_"))
            .flat_map(|n| n.inputs.iter())
            .filter(|t| t.name == "h_final" && t.persistent)
            .map(|t| t.id)
            .collect();
        assert_eq!(prod_ids.len(), 1, "trunk must produce one persistent h_final");
        assert!(
            !mtp_cons_ids.is_empty(),
            "MTP chain must consume persistent h_final"
        );
        assert!(
            mtp_cons_ids.iter().all(|&id| id == prod_ids[0]),
            "MTP chain must read the same persistent h_final tensor produced by the trunk"
        );

        let dec = crate::engine::qwen3::build_decode_step_graph(&spec, 4096, 1, &[]);
        assert_eq!(dims(&dec, "h_final"), Some(vec![spec.hidden, 1]));

        // MTP head matrices (`M_*`) are always BF16 even when the trunk runs FP8:
        // verify on both the chain-step graph and the first-draft graph that no FP8
        // tensor enters any non-FP8 GEMM and no `M_*_cs`/`M_*_sa` scale tensor exists.
        let first = build_first_graph(&spec, 4096, 1, 4, 0, None, &[]);
        for (label, g) in [("chain_step", &gb), ("first", &first)] {
            for (name, _, _, _) in g.persistent_tensor_specs() {
                assert!(
                    !(name.starts_with("M_") && (name.ends_with("_cs") || name.ends_with("_sa"))),
                    "{label}: unexpected FP8 scale tensor on BF16 MTP head: {name}"
                );
            }
            for node in g.node_io_views() {
                if node.guid == "gemm" {
                    for inp in &node.inputs {
                        assert_ne!(
                            g.tensor_dtype(TensorId(inp.id)),
                            SynDataType::Fp8_143,
                            "{label}: FP8 tensor {} fed into BF16 GEMM {}",
                            inp.name,
                            node.name
                        );
                    }
                }
                if node.name.starts_with("M_") {
                    for out in &node.outputs {
                        assert_ne!(
                            g.tensor_dtype(TensorId(out.id)),
                            SynDataType::Fp8_143,
                            "{label}: MTP node {} unexpectedly produced FP8 tensor {}",
                            node.name,
                            out.name
                        );
                    }
                }
            }
        }
    }
}

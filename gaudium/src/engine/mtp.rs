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
//! Every step appends ([`append_step_drafter_slots`]) the *catch-up* rows of the positions the
//! step verified (ids = the verify argmaxes, `h` = the verify's `h_final` rows), written in place
//! into the MTP cache, then `K - 1` recursive drafts. Draft 1 is the catch-up argmax of the
//! accepted row; draft `i >= 2` feeds the previous draft's token and the previous pass's layer
//! output back in at position `cursor_out + i - 2`.
//!
//! The catch-up rows past the accepted one hold wrong context, exactly like the trunk's rejected
//! verify rows: the next step's catch-up overwrites them before any row may attend to them (the
//! mask is by position). The recursive drafts must not overwrite the cache rows the next step
//! still reads as history, so they run the *fresh-window* attention builds: the cache is read
//! below `cursor_out` only and the drafts' own K/V rows live in a 256-slot window that each pass
//! copies forward. A draft therefore costs the same at any context length.
//!
//! The drafter only proposes: the verify decides every token, so nothing here affects exactness.

use std::borrow::Cow;

use super::super::*;
use super::dspine::{cat_slot_cols, packed_rows, split_slot_cols, StepSlot};

/// A fine-tune can retain the base model's MTP layer count while shipping only the
/// target. Check the fusion, norms and attention common to both expert layouts.
/// The packer still checks each tensor's shape and dtype.
// TODO(proof #1217): an absent MTP fusion or layer cannot be used as a drafter.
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
// TODO(proof #1217): an index alone cannot establish that the MTP tensors are present.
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

/// Slots of the drafts' fresh window (the window softmax walks 256-slot blocks).
const NF: u64 = 256;
const CM: u64 = 16;
/// Most drafts one step may chain (candidate-table columns `1..CM`).
pub const MTP_MAX_DRAFTS: u64 = CM - 1;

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

/// The MTP section of a batched step (`slots` lanes side by side, `h_final` = the verify rows'
/// final norm over every slot's rows, slot by slot): the catch-up rows and drafts of each slot, with the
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

/// The fresh-window attention of one recursive draft per slot (stage by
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

// ============================================================================
// The head of a checkpoint
// ============================================================================

/// Checks that the target can carry the MTP passes, with `kd` drafts and a draft readout of `nvd` rows
/// (0: the full `lm_head`). The checkpoint itself is checked when its tensors are packed.
pub fn check_target(spec: &ModelSpec, kd: u64, nvd: u64) -> Result<(), String> {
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
    Ok(())
}

/// Device bytes of one MTP weight or table. `packer` reads the target's checkpoint, `layer` its MTP layer
/// as a one-layer model.
pub fn pack<'a>(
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
    fn refuses_targets_without_an_mtp_layer_shape() {
        let cfg = r#"{"model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288,
          "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
          "head_dim": 128, "vocab_size": 151936, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
          "tie_word_embeddings": false}"#;
        let dense = ModelSpec::from_config_json(cfg).unwrap();
        assert!(check_target(&dense, 4, 0).is_err());
        let spec = target_27b();
        assert!(check_target(&spec, 4, 0).is_ok());
        assert!(check_target(&spec, 0, 0).is_err());
        assert!(check_target(&spec, 4, 100).is_err());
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
        assert!(check_target(&spec, MTP_MAX_DRAFTS + 1, 0).is_err());
    }
}

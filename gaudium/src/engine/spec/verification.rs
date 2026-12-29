//! Verification: the graphs of a verify step and their preparation when the engine loads.

use super::*;

/// Gated DeltaNet layer over `t` verify rows with per-row state checkpoints: the recurrent and
/// conv states are read from slot `slot[0]` of `{.., ns}` rings and one checkpoint per row is
/// written to `S_ckpt` / `cs_ckpt` (flags: per-row checkpoints, final `S_out` / `cs_out` skipped).
#[allow(clippy::too_many_arguments)]
pub(super) fn append_linear_layer_ckpt(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    x: TensorId,
    h_pre: Option<TensorId>,
    slot: TensorId,
    lpfx: &str,
    t: u64,
    ns: u64,
    wnext_norm: Option<(&str, &str)>,
    fast_rows: bool,
) -> (TensorId, Option<TensorId>) {
    let hid = spec.hidden;
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let (qkvz, ba) = append_linear_proj(gb, spec, x, h_pre, lpfx, t);
    let core = append_gdn_ckpt_core(gb, spec, qkvz, ba, slot, lpfx, lpfx, t, ns, fast_rows);
    let attn = add_linear_bf16_interm(
        gb,
        core,
        &format!("{lpfx}W_o"),
        hv * dl,
        hid,
        t,
        &format!("{lpfx}attn"),
    );
    super::super::append_post_and_mlp(gb, spec, x, attn, lpfx, t, true, wnext_norm)
}

/// The recurrence of a Gated DeltaNet layer over `t` verify rows that keeps one state checkpoint
/// per row: it starts from slot `slot` of the state rings `S_in` / `cs_in` (`ns` slots) and
/// writes the state after every row into `S_ckpt` / `cs_ckpt` -> `core {hv * dl, t}`. `wpfx`
/// names the layer's weights, `spfx` the core's own tensors and nodes (one prefix per lane in a
/// batched step).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_ckpt_core(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slot: TensorId,
    wpfx: &str,
    spfx: &str,
    t: u64,
    ns: u64,
    fast_rows: bool,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();

    let conv_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), SynDataType::Float, &[qkv, 4]);
    let conv_b =
        gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), SynDataType::Float, &[qkv]);
    let cs_in = gb.add_persistent_tensor(format!("{spfx}cs_in"), SynDataType::Float, &[qkv, 3, ns]);
    let cs_out = gb.add_persistent_tensor(format!("{spfx}cs_out"), SynDataType::Float, &[qkv, 3]);
    let cs_ckpt =
        gb.add_persistent_tensor(format!("{spfx}cs_ckpt"), SynDataType::Float, &[qkv, 3, t]);
    let q = gb.add_intermediate(format!("{spfx}q"), SynDataType::Float, &[dl, hv, t]);
    let k = gb.add_intermediate(format!("{spfx}k"), SynDataType::Float, &[dl, hv, t]);
    let v = gb.add_intermediate(format!("{spfx}v"), SynDataType::Float, &[dl, hv, t]);
    gb.add_node(
        "gaudium_gdn_prep",
        format!("{spfx}gdn_prep"),
        &[qkvz, conv_w, cs_in, conv_b, slot],
        &[q, k, v, cs_out, cs_ckpt],
        &u32_params(&[2 | 16]),
    );

    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), SynDataType::Float, &[hvp]);
    let dt_bias =
        gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), SynDataType::Float, &[hvp]);
    let eg = gb.add_intermediate(format!("{spfx}eg"), SynDataType::Float, &[hvp, t]);
    let beta = gb.add_intermediate(format!("{spfx}beta"), SynDataType::Float, &[hvp, t]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{spfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );

    let s_in = gb.add_persistent_tensor(
        format!("{spfx}S_in"),
        SynDataType::Float,
        &[64, 256, hv, ns],
    );
    let s_out =
        gb.add_persistent_tensor(format!("{spfx}S_out"), SynDataType::Float, &[64, 256, hv]);
    let s_ckpt = gb.add_persistent_tensor(
        format!("{spfx}S_ckpt"),
        SynDataType::Float,
        &[64, 256, hv, t],
    );
    let o = gb.add_intermediate(format!("{spfx}o"), SynDataType::Float, &[dl, hv, t]);
    // [step] the same rows through the kernel build with vector-loaded gate scalars when the
    // step family carries it (bit-identical outputs)
    let gdn_guid = if fast_rows {
        "gaudium_gdn_f32v"
    } else {
        "gaudium_gdn_f32"
    };
    gb.add_node(
        gdn_guid,
        format!("{spfx}gdn"),
        &[s_in, q, k, v, eg, beta, slot],
        &[o, s_out, s_ckpt],
        &u32_params(&[1 | 16]),
    );

    let norm_w =
        gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), SynDataType::Float, &[dl]);
    if super::super::can_fuse_gdn_post_fp8(gb, spec, spfx, wpfx) {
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
            &u32_params(&[0u32]),
        );
        return core_xq;
    }
    let core = gb.add_intermediate(format!("{spfx}core"), SynDataType::Bf16, &[hv * dl, t]);
    gb.add_node(
        "gaudium_gdn_post",
        format!("{spfx}gdn_post"),
        &[o, qkvz, norm_w],
        &[core],
        &u32_params(&[0u32]),
    );
    core
}

/// [lanes] The checkpoint-form DeltaNet core of several slots side by side (`widths[j]` rows of
/// slot `j`, in slot order, in `qkvz` / `ba`): the same kernels as [`append_gdn_ckpt_core`] on
/// each slot's rows, emitted stage by stage across the slots so that no slot's stage waits on
/// its own previous one: every slot's conv prep, then the gate of every row at once, every
/// slot's recurrence, then the output norm and gate of every row at once (the gate and the
/// post kernel compute each row on its own). `slots[j]` = slot `j`'s ring slot to read,
/// `spfx[j]` its tensors' prefix (which also names its lane's state buffers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_gdn_ckpt_slots(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    qkvz: TensorId,
    ba: TensorId,
    slots: &[TensorId],
    wpfx: &str,
    spfx: &[String],
    widths: &[u64],
    ns: u64,
    fast_rows: bool,
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let qkv = spec.gdn_qkv_dim();
    let hvp = spec.gdn_hvp();
    let rows = dspine::packed_rows(widths);
    let f32t = SynDataType::Float;
    let split = |gb: &mut NeutralGraph, x: TensorId, dims: &[u64], axis: usize, name: &str| -> Vec<TensorId> {
        let parts: Vec<TensorId> = widths
            .iter()
            .enumerate()
            .map(|(j, &w)| {
                let mut d = dims.to_vec();
                d[axis] = w;
                gb.add_intermediate(format!("{}{name}", spfx[j]), f32t, &d)
            })
            .collect();
        gb.op_split(format!("{wpfx}{name}_split"), x, &parts, axis as u32);
        parts
    };
    let qkvzs: Vec<TensorId> = {
        let parts: Vec<TensorId> = widths
            .iter()
            .enumerate()
            .map(|(j, &w)| gb.add_intermediate(format!("{}qkvz", spfx[j]), SynDataType::Bf16, &[spec.gdn_qkvz_dim(), w]))
            .collect();
        gb.op_split(format!("{wpfx}qkvz_split"), qkvz, &parts, 1);
        parts
    };

    // 1. every slot's conv prep (its own conv state ring)
    let conv_w = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_w"), f32t, &[qkv, 4]);
    let conv_b = gb.get_or_add_persistent_tensor(format!("{wpfx}conv_b"), f32t, &[qkv]);
    let mut qkv_s = Vec::with_capacity(widths.len());
    for (j, &t) in widths.iter().enumerate() {
        let sp = &spfx[j];
        let cs_in = gb.add_persistent_tensor(format!("{sp}cs_in"), f32t, &[qkv, 3, ns]);
        let cs_out = gb.add_persistent_tensor(format!("{sp}cs_out"), f32t, &[qkv, 3]);
        let cs_ckpt = gb.add_persistent_tensor(format!("{sp}cs_ckpt"), f32t, &[qkv, 3, t]);
        let q = gb.add_persistent_tensor(format!("{sp}q"), f32t, &[dl, hv, t]);
        let k = gb.add_persistent_tensor(format!("{sp}k"), f32t, &[dl, hv, t]);
        let v = gb.add_persistent_tensor(format!("{sp}v"), f32t, &[dl, hv, t]);
        gb.add_node(
            "gaudium_gdn_prep",
            format!("{sp}gdn_prep"),
            &[qkvzs[j], conv_w, cs_in, conv_b, slots[j]],
            &[q, k, v, cs_out, cs_ckpt],
            &u32_params(&[2 | 16]),
        );
        qkv_s.push((q, k, v));
    }

    // 2. the gate of every row
    let a_log = gb.get_or_add_persistent_tensor(format!("{wpfx}A_log"), f32t, &[hvp]);
    let dt_bias = gb.get_or_add_persistent_tensor(format!("{wpfx}dt_bias"), f32t, &[hvp]);
    let eg = gb.add_persistent_tensor(format!("{wpfx}eg"), f32t, &[hvp, rows]);
    let beta = gb.add_persistent_tensor(format!("{wpfx}beta"), f32t, &[hvp, rows]);
    gb.add_node(
        "gaudium_gdn_gate",
        format!("{wpfx}gdn_gate"),
        &[ba, a_log, dt_bias],
        &[eg, beta],
        &[],
    );
    let egs = split(gb, eg, &[hvp, rows], 1, "eg");
    let betas = split(gb, beta, &[hvp, rows], 1, "beta");

    // 3. every slot's recurrence (its own state ring, one checkpoint per row)
    let gdn_guid = if fast_rows {
        "gaudium_gdn_f32v"
    } else {
        "gaudium_gdn_f32"
    };
    let mut os = Vec::with_capacity(widths.len());
    for (j, &t) in widths.iter().enumerate() {
        let sp = &spfx[j];
        let (q, k, v) = qkv_s[j];
        let s_in = gb.add_persistent_tensor(format!("{sp}S_in"), f32t, &[64, 256, hv, ns]);
        let s_out = gb.add_persistent_tensor(format!("{sp}S_out"), f32t, &[64, 256, hv]);
        let s_ckpt = gb.add_persistent_tensor(format!("{sp}S_ckpt"), f32t, &[64, 256, hv, t]);
        let o = gb.add_persistent_tensor(format!("{sp}o"), f32t, &[dl, hv, t]);
        gb.add_node(
            gdn_guid,
            format!("{sp}gdn"),
            &[s_in, q, k, v, egs[j], betas[j], slots[j]],
            &[o, s_out, s_ckpt],
            &u32_params(&[1 | 16]),
        );
        os.push(o);
    }

    // 4. the output norm and gate of every row
    append_gdn_post_groups(gb, spec, &os, qkvz, wpfx, widths)
}

/// Rows one call of the DeltaNet output norm covers in the batched steps: the kernel's build for
/// decode and verify rows takes at most this many (more rows get the prefill build, which
/// switches its function tables row by row). A slot is never split across calls, so a call stays
/// within this limit only while every slot's rows fit under it: a slot holds at most
/// [`SPEC_MAX_ROWS`] rows, hence the two are kept equal.
pub(crate) const GDN_POST_ROWS: u64 = SPEC_MAX_ROWS;

/// [lanes] Consecutive slots of `widths[j]` rows each, grouped into the calls of the output norm
/// (the verified rule: which slot opens a new call, and the rows of the call it lands in).
pub(crate) fn post_call_groups(widths: &[u64], limit: u64) -> Vec<std::ops::Range<usize>> {
    let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
    let mut start = 0usize;
    let mut acc = 0u64;
    for (j, &w) in widths.iter().enumerate() {
        // (before the first slot there is no call to close)
        if j > 0 && crate::verified::ln_post_call_opens(acc, w, limit) {
            groups.push(start..j);
            start = j;
        }
        acc = crate::verified::ln_post_call_rows(acc, w, limit);
    }
    groups.push(start..widths.len());
    groups
}

/// [lanes] The output norm and gate of every slot's rows (`os[j]` = slot `j`'s recurrence
/// output, `widths[j]` rows; `qkvz` = every slot's projection rows in slot order): consecutive
/// slots are grouped into calls of at most [`GDN_POST_ROWS`] rows (each row is normed on its own)
/// -> `core {hv * dl, rows}`.
pub(crate) fn append_gdn_post_groups(
    gb: &mut NeutralGraph,
    spec: &ModelSpec,
    os: &[TensorId],
    qkvz: TensorId,
    wpfx: &str,
    widths: &[u64],
) -> TensorId {
    let hv = spec.gdn_v_heads;
    let dl = spec.gdn_v_dim;
    let f32t = SynDataType::Float;
    let rows = dspine::packed_rows(widths);
    let groups = post_call_groups(widths, GDN_POST_ROWS);
    let norm_w = gb.get_or_add_persistent_tensor(format!("{wpfx}norm_w"), f32t, &[dl]);
    let core = gb.add_persistent_tensor(format!("{wpfx}core"), SynDataType::Bf16, &[hv * dl, rows]);
    if groups.len() == 1 {
        let o_all = gb.add_intermediate(format!("{wpfx}o_all"), f32t, &[dl, hv, rows]);
        gb.op_concat(format!("{wpfx}o_cat"), os, o_all, 2);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{wpfx}gdn_post"),
            &[o_all, qkvz, norm_w],
            &[core],
            &u32_params(&[0u32]),
        );
        return core;
    }
    let g_rows: Vec<u64> = groups
        .iter()
        .map(|g| dspine::packed_rows(&widths[g.clone()]))
        .collect();
    let qkvz_dim = spec.gdn_qkvz_dim();
    let zs: Vec<TensorId> = g_rows
        .iter()
        .enumerate()
        .map(|(i, &r)| gb.add_intermediate(format!("{wpfx}qkvz_g{i}"), SynDataType::Bf16, &[qkvz_dim, r]))
        .collect();
    gb.op_split(format!("{wpfx}qkvz_gsplit"), qkvz, &zs, 1);
    let mut cores = Vec::with_capacity(groups.len());
    for (i, g) in groups.iter().enumerate() {
        let r = g_rows[i];
        let o_g = gb.add_intermediate(format!("{wpfx}o_g{i}"), f32t, &[dl, hv, r]);
        gb.op_concat(format!("{wpfx}o_g{i}_cat"), &os[g.clone()], o_g, 2);
        let c = gb.add_intermediate(format!("{wpfx}core_g{i}"), SynDataType::Bf16, &[hv * dl, r]);
        gb.add_node(
            "gaudium_gdn_post",
            format!("{wpfx}gdn_post_g{i}"),
            &[o_g, zs[i], norm_w],
            &[c],
            &u32_params(&[0u32]),
        );
        cores.push(c);
    }
    gb.op_concat(format!("{wpfx}core_cat"), &cores, core, 1);
    core
}

/// Neutral speculative step graph for `t` verify rows over `nch` KV chunks.
pub(crate) fn build_spec_step_graph_ir(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
) -> NeutralGraph {
    build_spec_step_graph_as_ir(spec, lmax, nch, t, ns, drafter, elf_hashes, false)
}

/// Builds the speculative step graph for `t` verify rows over `nch` KV chunks.
///
/// `ns` = slots of the DeltaNet state rings (the widest step's rows), `drafter` = the device
/// drafter appended after the accept (None: verify + accept only, the host supplies `ids`).
pub fn build_spec_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    build_spec_step_graph_as_ir(spec, lmax, nch, t, ns, drafter, elf_hashes, false).into()
}

/// [`build_spec_step_graph`], or (`sampled`) the step of a sampled request: every verify row
/// samples on the card at its own sequence index (row `i` -> index `cursor + i + 1`), and a
/// DSpine drafter walks coupled to that noise. `elf_hashes` must then include the sampler
/// kernels (and the coupled walk's).
#[allow(clippy::too_many_arguments)]
pub fn build_spec_step_graph_as(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    build_spec_step_graph_as_ir(spec, lmax, nch, t, ns, drafter, elf_hashes, sampled).into()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_spec_step_graph_as_ir(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> NeutralGraph {
    let kind = if drafter.is_some() { "ds" } else { "vf" };
    let fam = if sampled { "s" } else { "" };
    // [step] the replay form of the DeltaNet verify rows is a family of its own (other kernel,
    // other state buffers): its recipes carry an `r` in the name
    let gdn_replay = replay::enabled(elf_hashes);
    // [step] and so are the MME verify rows (`m`), the opt-in form that may leave K=0
    let gdn_mme = vmme::enabled(elf_hashes);
    let fam = if gdn_mme {
        format!("{fam}m")
    } else if gdn_replay {
        format!("{fam}r")
    } else {
        fam.to_string()
    };
    let mut vm_layers: Vec<vmme::VmLayer> = Vec::new();
    // [step] checkpoint form with the vector-scalar row kernel (same family name: same graph
    // but for the kernel, which the fingerprint records)
    let gdn_fast = elf_hashes.iter().any(|(k, _)| k == GDNV_ELF);
    let mut gb = NeutralGraph::new(format!("g_spec_{kind}{fam}_T{t}_C{nch}"));
    // The checkpointing DeltaNet layer builder below does not go through the K=0 layer builders
    // that select the weight precision, so select it for the whole step graph here.
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }

    let table = gb.get_or_add_persistent_tensor(
        "embed_table",
        SynDataType::Bf16,
        &[spec.hidden, spec.vocab],
    );
    let ids = gb.add_persistent_tensor("ids", SynDataType::Int32, &[t]);
    let cursor = gb.add_persistent_tensor("cursor", SynDataType::Int32, &[1]);
    let rope_c = gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]);
    let rope_s = gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]);
    // [gate] a gated step (greedy family of a DSpine drafter with `gate`): `a_in` = [the state
    // slot, the valid rows, ..] (`dspine::GATE_WORDS`), and the recurrent kernels skip the rows
    // past the valid ones
    let gate = !sampled && drafter.is_some_and(|d| d.gate.is_some());
    let slot = if spec.n_linear_layers() > 0 {
        Some(gb.add_persistent_tensor(
            "a_in",
            SynDataType::Int32,
            &[if gate { dspine::GATE_WORDS } else { 1 }],
        ))
    } else {
        None
    };

    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[spec.hidden, t]);
    gb.op_gather_bf16("embed", table, ids, x, 1);

    let mut h_pre: Option<TensorId> = None;
    let mut layer_out: Vec<TensorId> = Vec::with_capacity(spec.n_layers as usize);
    let n_layers = spec.n_layers as usize;
    for l in 0..n_layers {
        let lpfx = format!("L{l}_");
        let (next_w, next_h) = if l + 1 < n_layers {
            (format!("L{}_w_in", l + 1), format!("L{}_h", l + 1))
        } else {
            ("w_final".to_string(), "h_final".to_string())
        };
        let wnext = Some((next_w.as_str(), next_h.as_str()));
        let (out_x, next_hid) = if spec.is_full_attention_layer(l) {
            append_attn_layer(
                &mut gb, spec, x, h_pre, cursor, rope_c, rope_s, &lpfx, t, nch, true, wnext,
            )
        } else if gdn_mme {
            vmme::append_linear_layer_vmme(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                &lpfx,
                t,
                ns,
                wnext,
                &mut vm_layers,
            )
        } else if gdn_replay {
            replay::append_linear_layer_replay(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                cursor,
                &lpfx,
                t,
                ns,
                wnext,
            )
        } else {
            append_linear_layer_ckpt(
                &mut gb,
                spec,
                x,
                h_pre,
                slot.expect("a_in declared for hybrid models"),
                &lpfx,
                t,
                ns,
                wnext,
                gdn_fast,
            )
        };
        x = out_x;
        h_pre = next_hid;
        layer_out.push(out_x);
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, t, "logits", true);
    let tokens = if sampled {
        let at = crate::engine::sampler::SamplerAt {
            base: cursor,
            off: 1,
            role: 0,
        };
        crate::engine::sampler::append_sampler(&mut gb, logits, spec.vocab, t, &at, "tokens")
    } else {
        let tokens = gb.add_persistent_tensor("tokens", SynDataType::Int32, &[1, t]);
        gb.op_argmax_bf16("argmax", logits, tokens, 0);
        tokens
    };

    // chain tables: parent[t] = t - 1, depth[t] = t (bound to the shared iota buffers)
    let parent = gb.get_or_add_persistent_tensor("sp_parent", SynDataType::Int32, &[t]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", SynDataType::Int32, &[t]);
    // [gate] the accept of a gated step takes no draft from a row that was not computed, and
    // its accepted row goes to the drafter's walk, which writes `a_out` = [it, the valid rows]
    let a_out = gb.add_persistent_tensor(
        if gate { dspine::GATE_ACCEPTED } else { "a_out" },
        SynDataType::Int32,
        &[1],
    );
    let cursor_out = gb.add_persistent_tensor("cursor_out", SynDataType::Int32, &[1]);
    let emitted = gb.add_persistent_tensor("emitted", SynDataType::Int32, &[t]);
    let fix_out = gb.add_persistent_tensor("fix_out", SynDataType::Int32, &[2]);
    if gate {
        let a_in = slot.expect("a gated step is a hybrid model's");
        gb.add_node(
            "gaudium_accept_tn",
            "accept",
            &[ids, tokens, cursor, parent, depth, a_in],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
    } else {
        gb.add_node(
            "gaudium_accept_t",
            "accept",
            &[ids, tokens, cursor, parent, depth],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
    }
    // [step] MME verify rows: the step's one state update per DeltaNet layer
    if gdn_mme {
        vmme::append_commits(&mut gb, spec, &vm_layers, a_out, t);
    }

    if let Some(dc) = drafter {
        let taps: Vec<TensorId> = dc.taps.iter().map(|&l| layer_out[l]).collect();
        dspine::append_step_drafter(
            &mut gb, spec, dc, &taps, t, cursor, depth, tokens, a_out, cursor_out, lmax, sampled,
        );
        if let Some(lt) = dc.lookup_tail(gate) {
            dspine::append_lookup_tail(&mut gb, &lt, ids, cursor, a_out, lmax, gate);
        }
    }
    gb
}

/// The step graph of a runtime's device drafter: DFlash2 extends the verify-only graph itself
/// (`dflash2_step::build_step_graph`); every other case is [`build_spec_step_graph`].
#[allow(clippy::too_many_arguments)]
pub(super) fn build_step_graph_for(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    t: u64,
    ns: u64,
    drafter: Option<&dspine::DSpineCfg>,
    dflash2: Option<&dflash2::DFlash2Cfg>,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    match dflash2 {
        Some(dc) => dflash2_step::build_step_graph_as(spec, dc, lmax, nch, t, ns, elf_hashes, sampled),
        None => build_spec_step_graph_as(spec, lmax, nch, t, ns, drafter, elf_hashes, sampled),
    }
}

// ============================================================================
// Runtime
// ============================================================================

impl SpecRuntime {
    /// Phase 1 (device open, nothing allocated): validates the configuration, builds the sizing
    /// graphs, compiles the step recipes of the first KV chunk, and records exact byte needs.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen3) fn prepare(
        cfg: &SpecConfig,
        spec: &ModelSpec,
        kenv: &KernelEnv,
        trunk_elf_hashes: &[(String, String)],
        max_ctx: u64,
        max_chunks: u64,
        prefill_tile: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
        sampler_on: bool,
        compile_all: bool,
        opts: &crate::engine::step_opts::StepOpts,
        streams: u64,
    ) -> Result<Self, String> {
        if cfg.draft_k.is_empty() {
            return Err("--draft-k needs at least one width".into());
        }
        let mut widths: Vec<u64> = Vec::new();
        for &k in &cfg.draft_k {
            if k == 0 || k + 1 > SPEC_MAX_ROWS {
                return Err(format!(
                    "--draft-k {k}: a speculative step verifies 1..={} drafts",
                    SPEC_MAX_ROWS - 1
                ));
            }
            if !widths.contains(&(k + 1)) {
                widths.push(k + 1);
            }
        }
        widths.sort_unstable_by(|a, b| b.cmp(a));
        widths.push(1);
        let t_max = widths[0];
        // [area] `--draft-full-rows R`: only steps of up to R rows run at every chunk count of
        // the context; a wider one runs while its rows x chunks stay within R x the context's
        // chunks, so the attention buffers of the verify rows (rows x context positions per
        // layer) are planned for R rows at the full context instead of the widest step's.
        // (a limit at or above the widest listed step is no limit)
        let full_rows = opts.draft_full_rows.unwrap_or(t_max).min(t_max);
        if full_rows == 0 {
            return Err("--draft-full-rows 0: at least one row".into());
        }
        let row_area = crate::verified::ds_verify_area(full_rows, max_chunks);
        // the chunk counts a step of `t` rows runs at end at the largest one with recipes
        let rows_chunks = |t: u64| {
            crate::core::chunks::recipe_chunks_within(
                crate::verified::ds_area_chunks(t, row_area, max_chunks),
                max_chunks,
            )
        };
        // (a listed width that fits no chunk count under the limit is never launched: a short
        // context, where one command line serves several models, is not a refused load)
        if verbose {
            for &t in widths
                .iter()
                .filter(|&&t| rows_chunks(t) == 0)
            {
                eprintln!(
                    "[gaudium] spec: --draft-full-rows {full_rows}: a step of {t} rows runs at no chunk count of this context ({max_chunks} chunks) and is left out"
                );
            }
        }
        if full_rows < t_max && !matches!(cfg.method, SpecMethod::DSpine { .. }) {
            return Err("--draft-full-rows: only the DSpine chain steps take a row limit by context length".into());
        }

        let mut extra: Vec<&str> = SPEC_VERIFY_ELFS.to_vec();
        let mut df2: Option<dflash2::DFlash2> = None;
        let drafter = match &cfg.method {
            SpecMethod::DFusion | SpecMethod::Oracle { .. } => None,
            SpecMethod::DFlash2 { draft_model } => {
                let mut d = dflash2::DFlash2::open(draft_model, spec)?;
                d.cfg.nvd = opts.draft_rows(spec.vocab, mtp::DV_TAIL)?;
                if verbose && d.cfg.nvd > 0 {
                    eprintln!(
                        "[gaudium] dflash2 drafter: draft vocabulary {} of {} rows",
                        d.cfg.nvd, spec.vocab
                    );
                }
                d.cfg.lookup = lookup::LookupOpts::of(opts, d.cfg.block)?;
                if !crate::verified::ds_width_in_step(t_max, d.cfg.block, d.cfg.lookup.rows) {
                    return Err(format!(
                        "--draft-k {}: the DFlash2 checkpoint drafts {} tokens per block{}",
                        t_max - 1,
                        d.cfg.block - 1,
                        if d.cfg.lookup.rows > 0 {
                            format!(" and {} lookup rows follow", d.cfg.lookup.rows)
                        } else {
                            String::new()
                        }
                    ));
                }
                // context caches: rings of the sliding window when the ring kernels are there
                let have_ring = dflash2::DFLASH2_RING_ELFS
                    .iter()
                    .all(|e| kenv.present_elfs.contains_key(*e))
                    && kenv.step_glue_hash().is_some()
                    && kenv.kernels_dir.join(crate::kernels::SPEC_GLUE).is_file();
                if opts.draft_ring == Some(true) && !have_ring {
                    return Err(format!(
                        "--draft-ring 1: the ring kernels ({}) or the glue libraries {} and {} are missing from the kernels directory",
                        dflash2::DFLASH2_RING_ELFS.join(", "),
                        crate::kernels::STEP_GLUE,
                        crate::kernels::SPEC_GLUE
                    ));
                }
                d.cfg.plan_context(
                    max_ctx,
                    prefill_tile.max(t_max),
                    opts.draft_ring.unwrap_or(have_ring),
                );
                if verbose && d.cfg.ring > 0 {
                    eprintln!(
                        "[gaudium] dflash2 drafter: context rings of {} rows (window {}) instead of {} rows per cache",
                        d.cfg.ring, d.cfg.window, max_ctx
                    );
                }
                extra.extend_from_slice(dflash2::DFLASH2_ELFS);
                // the head geometry's and the causal block's own kernels (after the context plan:
                // the causal ring kernel goes with a ring)
                extra.extend(d.cfg.extra_elfs());
                if d.cfg.lookup.rows > 0 {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                }
                if d.cfg.ring > 0 {
                    extra.extend_from_slice(dflash2::DFLASH2_RING_ELFS);
                }
                df2 = Some(d);
                None
            }
            SpecMethod::DSpine { draft_model } => {
                let mut d = dspine::DSpine::open(draft_model, spec)?;
                let how = d.configure(spec, draft_model, opts)?;
                // context caches: rings of the sliding window when the ring kernels are there
                let have_ring = dspine::DSPINE_RING_ELFS
                    .iter()
                    .all(|e| kenv.present_elfs.contains_key(*e))
                    && kenv.step_glue_hash().is_some();
                if opts.draft_ring == Some(true) && !have_ring {
                    return Err(format!(
                        "--draft-ring 1: the ring kernels ({}) or the step glue library {} are missing from the kernels directory",
                        dspine::DSPINE_RING_ELFS.join(", "),
                        crate::kernels::STEP_GLUE
                    ));
                }
                d.cfg.plan_context(
                    max_ctx,
                    prefill_tile.max(t_max),
                    opts.draft_ring.unwrap_or(have_ring),
                );
                if verbose {
                    eprintln!("[gaudium] dspine drafter: {how}");
                    if d.cfg.ring > 0 {
                        eprintln!(
                            "[gaudium] dspine drafter: context rings of {} rows (window {}) instead of {} rows per cache",
                            d.cfg.ring, d.cfg.window, max_ctx
                        );
                    }
                }
                if !crate::verified::ds_width_in_step(t_max, d.cfg.block, d.cfg.lookup) {
                    return Err(format!(
                        "--draft-k {}: the DSpine checkpoint drafts {} tokens per block{}",
                        t_max - 1,
                        d.cfg.block - 1,
                        if d.cfg.lookup > 0 {
                            format!(" and {} lookup rows follow", d.cfg.lookup)
                        } else {
                            String::new()
                        }
                    ));
                }
                extra.extend_from_slice(dspine::DSPINE_ELFS);
                if d.cfg.lookup_x() {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                } else if d.cfg.lookup > 0 {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUP_ELFS);
                }
                if d.cfg.ring > 0 {
                    extra.extend_from_slice(dspine::DSPINE_RING_ELFS);
                }
                Some(d)
            }
            // --- mtptree ---
            SpecMethod::Mtp { tree, .. } => {
                if tree.is_some() && cfg.draft_k.len() != 1 {
                    return Err("--spec mtp --tree: one tree shape per engine".into());
                }
                if tree.is_some() && opts.draft_lookup.is_some_and(|l| l > 0) {
                    return Err("--draft-lookup: a draft tree's steps carry no lookup rows".into());
                }
                extra.extend(mtp::mtp_elfs(spec));
                if opts.draft_lookup.is_some_and(|l| l > 0) {
                    extra.extend_from_slice(dspine::DSPINE_LOOKUPX_ELFS);
                }
                if tree.is_some() {
                    extra.extend_from_slice(mtp::MTP_TREE_ELFS);
                }
                None
            }
            SpecMethod::OracleTree { .. } => None,
            SpecMethod::Assistant { .. } => {
                return Err(
                    "--spec assistant is the Gemma 4 family's drafter; this model family drafts with dspine, dflash2, mtp or layerskip"
                        .into(),
                )
            }
            SpecMethod::LayerSkip { .. } => {
                extra.extend_from_slice(layer_skip::LAYER_SKIP_ELFS);
                None
            }
        };
        let tree = tree_step::TreeRt::new(&cfg.method, spec)?;
        if tree.is_some() {
            extra.retain(|e| !SPEC_VERIFY_ELFS.contains(e));
            extra.extend(tree_step::tree_elfs(spec));
        }
        let mtp = match &cfg.method {
            SpecMethod::Mtp {
                tree: shape,
                draft_vocab,
                ..
            } => {
                // (the lookup rows are the last of the widest step's)
                let rows = opts.draft_lookup.unwrap_or(0);
                let block = crate::verified::ds_chain_block(t_max, rows);
                if !(crate::verified::ds_step_rows_fit(block, rows, t_max)
                    && crate::verified::ds_width_in_step(t_max, block, rows))
                {
                    return Err(format!(
                        "--draft-k {}: the widest step must have a draft beside its {rows} lookup rows",
                        t_max.saturating_sub(1)
                    ));
                }
                let mut m = mtp::Mtp::new(
                    spec,
                    shape.as_ref().map_or(block.saturating_sub(1), |s| s.spine() as u64),
                    *draft_vocab,
                    shape.as_ref(),
                )?;
                m.lookup = lookup::LookupOpts::of(opts, block)?;
                Some(m)
            }
            _ => None,
        };
        // [step] DeltaNet verify rows without per-row state checkpoints (chain steps only: a
        // draft tree keeps the checkpoint form). The replay kernel and its glue join the kernel
        // list of the step families, which is what selects the form in the graph builder.
        let gdn_replay = opts.gdn_verify == crate::engine::step_opts::GdnVerify::Replay
            && spec.n_linear_layers() > 0
            && tree.is_none();
        if gdn_replay {
            extra.push(replay::GDNR_ELF);
        }
        let gdn_mme = opts.gdn_verify == crate::engine::step_opts::GdnVerify::Mme
            && spec.n_linear_layers() > 0
            && tree.is_none();
        if gdn_mme {
            extra.extend_from_slice(&[vmme::VREC_ELF, vmme::VCOMMIT_ELF, vmme::RELAY_ELF]);
        }
        // checkpoint form: the vector-scalar row kernel when it is installed (or demanded)
        let have_fast = kenv.present_elfs.contains_key(GDNV_ELF) && kenv.step_glue_hash().is_some();
        let gdn_fast = spec.n_linear_layers() > 0
            && tree.is_none()
            && !gdn_replay
            && !gdn_mme
            && opts.gdn_fast_rows.unwrap_or(have_fast);
        if gdn_fast {
            extra.push(GDNV_ELF);
        }
        // [gate] gated verify rows: the recurrent kernels of the checkpoint form take the valid
        // rows beside the state slot
        let gate_on = drafter.as_ref().is_some_and(|d| d.cfg.gate.is_some());
        if gate_on {
            if spec.n_linear_layers() == 0 || gdn_replay || gdn_mme {
                return Err(
                    "--draft-gate: needs a hybrid model with checkpointed verify rows (not --gdn-verify replay / mme)"
                        .into(),
                );
            }
            extra.extend_from_slice(dspine::DSPINE_GATE_ELFS);
            if drafter.as_ref().is_some_and(|d| d.cfg.lookup_x()) {
                extra.push(dspine::DSPINE_LOOKUPX_GATE_ELF);
            }
        }
        // the `x` lookup kernels are the step glue library's too
        let lookup_chain = df2.as_ref().is_some_and(|d| d.cfg.lookup.rows > 0)
            || mtp.as_ref().is_some_and(|m| m.lookup.rows > 0);
        let lookup_x = lookup_chain || drafter.as_ref().is_some_and(|d| d.cfg.lookup_x());
        let keeps_history = lookup_chain || drafter.as_ref().is_some_and(|d| d.cfg.lookup > 0);
        let mut elf_hashes = trunk_elf_hashes.to_vec();
        let df2_ring = df2.as_ref().is_some_and(|d| d.cfg.ring > 0);
        let ring_ctx = df2_ring || drafter.as_ref().is_some_and(|d| d.cfg.ring > 0);
        if gdn_replay || gdn_fast || ring_ctx || gate_on || lookup_x {
            elf_hashes.push(kenv.step_glue_hash().ok_or_else(|| {
                format!(
                    "--gdn-verify replay / --gdn-fast-rows 1 / --draft-ring 1 / --draft-gate / --draft-lookup-match: the step glue library {} is missing from the kernels directory",
                    crate::kernels::STEP_GLUE
                )
            })??);
        }
        if df2_ring {
            elf_hashes.push(kenv.glue_hash(crate::kernels::SPEC_GLUE)?);
        }
        for (k, h) in kenv.fingerprint_hashes(&extra)? {
            if !elf_hashes.iter().any(|(n, _)| *n == k) {
                elf_hashes.push((k, h));
            }
        }

        // [lanes] the DFlash2 drafter over several lanes' blocks: its own convolution kernel
        let mut lane_elf_hashes = Vec::new();
        if streams > 1 && df2.is_some() {
            if !kenv.kernels_dir.join(crate::kernels::SPEC_GLUE).is_file() {
                return Err(format!(
                    "--parallel with a DFlash2 drafter: the speculation glue library {} is missing from the kernels directory",
                    crate::kernels::SPEC_GLUE
                ));
            }
            if !df2_ring {
                lane_elf_hashes.push(kenv.glue_hash(crate::kernels::SPEC_GLUE)?);
            }
            lane_elf_hashes.extend(
                kenv.fingerprint_hashes(dflash2::DFLASH2_LANE_ELFS)?
                    .into_iter()
                    .filter(|(k, _)| dflash2::DFLASH2_LANE_ELFS.contains(&k.as_str())),
            );
        }

        // The sampled step family: chain steps of a device drafter, when the engine carries the
        // on-card sampler. DSpine's sampled recipes walk coupled to the sampler's noise, so they
        // also need that kernel.
        let need_cwalk = drafter.is_some();
        let have_cwalk = kenv
            .present_elfs
            .contains_key(crate::engine::sampler::CWALK_ELF);
        let is_layerskip = matches!(cfg.method, SpecMethod::LayerSkip { .. });
        if is_layerskip && spec.n_linear_layers() > 0 && (gdn_replay || gdn_mme) {
            return Err(
                "--spec layerskip: needs checkpointed DeltaNet verify rows (not --gdn-verify replay / mme)"
                    .into(),
            );
        }
        let sampled_steps = sampler_on
            && tree.is_none()
            && (drafter.is_some() || df2.is_some() || mtp.is_some() || is_layerskip)
            && (!need_cwalk || have_cwalk);
        if verbose && sampler_on && need_cwalk && !have_cwalk {
            eprintln!(
                "[gaudium] spec: kernel {} is missing: sampled requests run non-speculatively",
                crate::engine::sampler::CWALK_ELF
            );
        }
        let mut samp_elf_hashes = elf_hashes.clone();
        if sampled_steps {
            let mut more: Vec<&str> = crate::engine::sampler::SAMPLER_ELFS.to_vec();
            if need_cwalk {
                more.push(crate::engine::sampler::CWALK_ELF);
            }
            for (k, h) in kenv.fingerprint_hashes(&more)? {
                if !samp_elf_hashes.iter().any(|(n, _)| *n == k) {
                    samp_elf_hashes.push((k, h));
                }
            }
        }

        let dcfg = drafter.as_ref().map(|d| &d.cfg);
        let df2cfg = df2.as_ref().map(|d| &d.cfg);
        let ns = t_max;
        let mut rt = Self {
            cfg: cfg.clone(),
            widths,
            ns,
            lmax: max_ctx,
            elf_hashes,
            drafter: None,
            dflash2: None,
            layer_skip: None,
            steps: HashMap::new(),
            pending_steps: HashMap::new(),
            ssteps: HashMap::new(),
            pending_ssteps: HashMap::new(),
            sampled_steps,
            samp_elf_hashes,
            lane_elf_hashes,
            weight_specs: BTreeMap::new(),
            bound_head: crate::engine::lm_head::BoundHead::default(),
            kv_specs: BTreeMap::new(),
            act_specs: BTreeMap::new(),
            shared_specs: BTreeMap::new(),
            addr: BTreeMap::new(),
            tap_names: Vec::new(),
            tap_lens: ins_rt::CoreRead::new(),
            kv_addr: Vec::new(),
            max_ws: 0,
            request_idx: 0,
            verbose,
            last_stats: SpecStats::default(),
            mtp,
            tree,
            prompt: Vec::new(),
            history: Vec::new(),
            gdn_replay,
            vmconv: None,
            width_cost: [TreeCost::default(), TreeCost::default()],
            row_area,
        };
        if gdn_mme {
            let r = vmme::build_conv_graph(spec, &rt.elf_hashes)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile the DeltaNet state conversion: {e}"))?;
            rt.max_ws = rt.max_ws.max(r.ws_size);
            rt.vmconv = Some(vmme::VmConv {
                recipe: r,
                launches: None,
            });
            if verbose {
                eprintln!(
                    "[gaudium] spec: DeltaNet verify rows on the MME (opt-in: streams may leave K=0 at near-ties of the logits)"
                );
            }
        }
        if gdn_replay {
            for (name, bytes) in replay::buffer_specs(spec, ns) {
                rt.act_specs.insert(name, bytes);
            }
            if verbose {
                eprintln!(
                    "[gaudium] spec: DeltaNet verify rows in the replay form (no per-row state checkpoints)"
                );
            }
        }
        if gdn_fast && verbose {
            eprintln!(
                "[gaudium] spec: DeltaNet verify rows with vector-loaded gate scalars (gaudium_gdn_f32v)"
            );
        }

        let ls_schedule = match &cfg.method {
            SpecMethod::LayerSkip { schedule } => Some(schedule.clone()),
            _ => None,
        };
        let mut ls_rt: Option<layer_skip::LayerSkipRt> = if let Some(ref sched) = ls_schedule {
            let (ls, ws) = layer_skip::LayerSkipRt::prepare(
                spec,
                sched,
                t_max,
                &rt.widths,
                max_ctx,
                max_chunks,
                compile_all,
                rt.sampled_steps,
                &rt.elf_hashes,
                &rt.samp_elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
            Some(ls)
        } else {
            None
        };
        rt.layer_skip = ls_rt.take();
        if let Some(ref ls) = rt.layer_skip {
            let ls_cfg = ls.cfg.clone();
            let ls_blk = ls.blk;
            let ls_ns = ls.ns;
            let ls_hashes = rt.elf_hashes.clone();
            let ls_shashes = rt.samp_elf_hashes.clone();
            rt.absorb_specs(&layer_skip::build_d0_graph(
                spec, &ls_cfg, max_ctx, max_chunks, ls_blk, ls_ns, &ls_hashes, false,
            ));
            if ls_blk > 2 {
                rt.absorb_specs(&layer_skip::build_ds_graph(
                    spec, &ls_cfg, max_ctx, max_chunks, &ls_hashes, false,
                ));
            }
            if rt.sampled_steps {
                rt.absorb_specs(&layer_skip::build_d0_graph(
                    spec, &ls_cfg, max_ctx, max_chunks, ls_blk, ls_ns, &ls_shashes, true,
                ));
                if ls_blk > 2 {
                    rt.absorb_specs(&layer_skip::build_ds_graph(
                        spec, &ls_cfg, max_ctx, max_chunks, &ls_shashes, true,
                    ));
                }
            }
        }
        if let Some(ls) = rt.layer_skip.take() {
            ls.register_specs(spec, &mut rt.weight_specs, &mut rt.act_specs);
            rt.layer_skip = Some(ls);
        }

        // Exact byte needs from the widest graphs (every dimension grows with T and nch).
        // [area] With a row limit by context length the widest step does not run at the last
        // chunk count: every listed width is sized at the largest chunk count it runs at (a
        // buffer's size is the largest any of them needs, `absorb_specs`).
        let sized: Vec<(u64, u64)> = if full_rows < t_max {
            rt.widths
                .iter()
                .map(|&t| (t, rows_chunks(t)))
                .filter(|&(_, nch)| nch > 0)
                .collect()
        } else {
            vec![(t_max, max_chunks)]
        };
        for &(t, nch) in &sized {
            let sizing = rt.family_step_graph(spec, nch, t, dcfg, df2cfg, false);
            rt.absorb_specs(&sizing);
            // The sampled family binds the same buffers; what it adds (the coupled walk's row
            // scales) is planned from its own widest graph.
            if rt.sampled_steps {
                rt.absorb_specs(&rt.family_step_graph(spec, nch, t, dcfg, df2cfg, true));
            }
        }
        if verbose && full_rows < t_max {
            eprintln!(
                "[gaudium] spec: verify rows by context length (rows up to tokens): {}",
                sized
                    .iter()
                    .map(|(t, nch)| format!("{t} up to {}", nch * KV_CHUNK))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        if let Some(d) = &df2 {
            rt.absorb_specs(&dflash2::build_ctx_graph(
                spec,
                &d.cfg,
                prefill_tile,
                max_ctx,
                &rt.elf_hashes,
            ));
            rt.absorb_specs(&dflash2::build_block0_graph(
                spec,
                &d.cfg,
                max_ctx,
                &rt.elf_hashes,
            ));
            for i in 0..d.cfg.taps.len() {
                rt.act_specs
                    .insert(format!("df_tap{i}"), spec.hidden * prefill_tile * 2);
            }
        }
        // --- mtptree: the MTP head's own graphs, the tree tables, the path-move pair ---
        if let Some(m) = &rt.mtp {
            for g in m.sizing_graphs(spec, max_ctx, max_chunks, prefill_tile, &rt.elf_hashes) {
                rt.absorb_specs(&g);
            }
            mtp::reclassify(&mut rt.weight_specs, &mut rt.kv_specs, &mut rt.act_specs);
        }
        if rt.tree.is_some() {
            if let Some(g) = rt.own_step_graph(spec, max_chunks, 1, false) {
                rt.absorb_specs(&g);
            }
            tree_step::reclassify(&mut rt.weight_specs, &mut rt.act_specs);
            for name in ["sp_fix0", "sp_fix1"] {
                rt.act_specs.insert(name.into(), 2 * tree_step::FIXN * 4);
            }
        }
        if let Some(d) = &drafter {
            rt.absorb_specs(&dspine::build_ctx_graph(
                spec,
                &d.cfg,
                prefill_tile,
                max_ctx,
                &rt.elf_hashes,
            ));
            rt.absorb_specs(&dspine::build_block0_graph(
                spec,
                &d.cfg,
                max_ctx,
                &rt.elf_hashes,
                false,
            ));
            for i in 0..d.cfg.taps.len() {
                rt.act_specs
                    .insert(format!("df_tap{i}"), spec.hidden * prefill_tile * 2);
            }
        }
        // step-parity pairs, the chain tables, and the host-written first block
        let blk = drafter.as_ref().map_or(t_max, |d| d.cfg.step_ids()).max(t_max);
        let blk = df2.as_ref().map_or(blk, |d| d.cfg.step_ids().max(blk));
        for name in ["sp_ids0", "sp_ids1"] {
            rt.act_specs.insert(name.into(), blk * 4);
        }
        // prompt-lookup rows: the request's token history, one buffer per step parity
        if keeps_history {
            for name in ["sp_hist0", "sp_hist1"] {
                rt.act_specs.insert(name.into(), max_ctx * 4);
            }
        }
        for name in ["sp_a0", "sp_a1", "sp_cur0", "sp_cur1"] {
            rt.act_specs.insert(name.into(), 4);
        }
        // [gate] `a_in` / `a_out` = [state slot, valid rows, trusted rows, lookup rows]
        if gate_on {
            for name in ["sp_a0", "sp_a1"] {
                rt.act_specs.insert(name.into(), dspine::GATE_WORDS * 4);
            }
        }
        for name in ["sp_emit0", "sp_emit1"] {
            rt.act_specs.insert(name.into(), SPEC_MAX_ROWS * 4);
        }
        let iota = prefill_tile.max(SPEC_MAX_ROWS).max(blk);
        rt.weight_specs.insert("sp_parent".into(), iota * 4);
        rt.weight_specs.insert("sp_depth".into(), iota * 4);

        // Step recipes: decided by the verified core (`step_chunk_eager`). A small context
        // loads every chunk count here; a large context loads only the first chunk (hot for
        // short prompts) and the top chunk (to measure the largest workspace before the HBM
        // seal), leaving intermediate chunks on disk for first use (`ensure_step_as`). Each
        // deserialized 64-layer step recipe plus its prepared launches occupies ~11 MiB of
        // host RAM, so keeping 2..top-1 on disk avoids multi-GiB host-RAM overhead at startup
        // (`--build-cache` still compiles all of them to disk via `compile_all`).
        let t_steps = Instant::now();
        let (mut hits, mut built, mut left) = (0u64, 0u64, 0u64);
        // `(rows, chunk count, sampled family)`: the greedy steps, then the sampled ones.
        let families: &[bool] = if rt.sampled_steps {
            &[false, true]
        } else {
            &[false]
        };
        let step_keys = rt.step_keys();
        // [area] a chain step's key is its rows: the chunk counts it runs at
        let chain_keys = rt.tree.is_none() && rt.mtp.is_none();
        let top_chunks = |t: u64| {
            if chain_keys {
                rows_chunks(t)
            } else {
                max_chunks
            }
        };
        let mut jobs: Vec<(u64, u64, bool)> = Vec::new();
        for &sampled in families {
            for &t in &step_keys {
                let top = top_chunks(t);
                let small_all = top == max_chunks;
                for nch in crate::core::chunks::recipe_chunk_counts(max_chunks) {
                    if nch > top {
                        break;
                    }
                    if crate::verified::step_chunk_eager(nch, top, compile_all, small_all) {
                        jobs.push((t, nch, sampled));
                    } else {
                        left += 1;
                    }
                }
            }
        }
        // Cached recipes first, on several threads (the chain graphs are plain data; the MTP and
        // tree graphs are described by the runtime itself and are taken one by one).
        let chain = rt.tree.is_none() && rt.mtp.is_none();
        let mut cached: Vec<Option<CompiledRecipe>> = if chain {
            let (hashes, samp_hashes) = (&rt.elf_hashes, &rt.samp_elf_hashes);
            crate::synapse::graph::load_cached_parallel(
                jobs.len(),
                crate::synapse::graph::recipe_load_threads(),
                api,
                cache,
                driver_version,
                |i| {
                    let (t, nch, sampled) = jobs[i];
                    build_step_graph_for(
                        spec,
                        max_ctx,
                        nch,
                        t,
                        ns,
                        dcfg,
                        df2cfg,
                        if sampled { samp_hashes } else { hashes },
                        sampled,
                    )
                },
            )
            .into_iter()
            .zip(&jobs)
            .map(|(r, &(t, nch, _))| r.map_err(|e| format!("load spec step T={t} C={nch}: {e}")))
            .collect::<Result<_, String>>()?
        } else {
            jobs.iter().map(|_| None).collect()
        };
        for (i, &(t, nch, sampled)) in jobs.iter().enumerate() {
            let t0 = Instant::now();
            let r = match cached[i].take() {
                Some(r) => r,
                None => {
                    let gb = rt.family_step_graph(spec, nch, t, dcfg, df2cfg, sampled);
                    gb.compile(Arc::clone(api), cache, driver_version)
                        .map_err(|e| format!("compile spec step T={t} C={nch}: {e}"))?
                }
            };
            if r.from_cache {
                hits += 1;
            } else {
                built += 1;
            }
            if verbose && (!r.from_cache || nch == 1 || nch == top_chunks(t)) {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
            if crate::verified::step_chunk_eager(nch, top_chunks(t), false, top_chunks(t) == max_chunks) {
                rt.max_ws = rt.max_ws.max(r.ws_size);
                if sampled {
                    rt.pending_ssteps.insert((t, nch), r);
                } else {
                    rt.pending_steps.insert((t, nch), r);
                }
            }
        }
        if verbose {
            eprintln!(
                "[gaudium] spec step recipes ({} families x {} step shapes x {} chunk counts): {hits} from the cache, {built} compiled, {left} left for first use ({:.2}s)",
                families.len(),
                step_keys.len(),
                crate::core::chunks::recipe_chunk_counts(max_chunks).len(),
                t_steps.elapsed().as_secs_f64()
            );
        }
        let mut drafter = drafter;
        if let Some(d) = &mut drafter {
            let ws = d.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
                rt.sampled_steps.then_some(rt.samp_elf_hashes.as_slice()),
            )?;
            rt.max_ws = rt.max_ws.max(ws);
        }
        rt.drafter = drafter;
        // [share] the verify rows' scores and probabilities leave the step arena for the
        // prefill scratch region. Whether a load may share is the verified core's
        // (`ds_share_allowed`): one stream, and steps whose shared buffers hold nothing between
        // launches, which is shown for the chain steps of a DSpine drafter.
        if opts.draft_share_scratch == Some(true) {
            let chain = rt.drafter.is_some() && rt.tree.is_none() && rt.mtp.is_none();
            if !crate::verified::ds_share_allowed(streams, chain) {
                return Err(if chain {
                    "--draft-share-scratch: one stream only (a lane may prefill while another decodes)"
                } else {
                    "--draft-share-scratch: only the DSpine chain steps share the prefill scratch"
                }
                .into());
            }
            let names: Vec<String> = rt
                .act_specs
                .keys()
                .filter(|n| is_step_transient(n))
                .cloned()
                .collect();
            for n in names {
                if let Some(b) = rt.act_specs.remove(&n) {
                    rt.shared_specs.insert(n, b);
                }
            }
            if verbose {
                eprintln!(
                    "[gaudium] spec: {} verify buffers ({:.2} GiB: attention scores and probabilities) share the prefill scratch region",
                    rt.shared_specs.len(),
                    rt.shared_bytes() as f64 / (1u64 << 30) as f64
                );
            }
        }
        if let Some(d) = &mut df2 {
            let ws = d.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
        }
        rt.dflash2 = df2;
        // --- mtptree ---
        if let Some(mut m) = rt.mtp.take() {
            let ws = m.compile_eager(
                spec,
                max_ctx,
                prefill_tile,
                &rt.elf_hashes,
                api,
                cache,
                driver_version,
                verbose,
            )?;
            rt.max_ws = rt.max_ws.max(ws);
            rt.mtp = Some(m);
        }
        Ok(rt)
    }
}

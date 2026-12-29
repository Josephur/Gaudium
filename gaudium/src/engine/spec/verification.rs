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
#[cfg(test)]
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


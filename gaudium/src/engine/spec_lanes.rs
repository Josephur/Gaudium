//! Batched speculative steps of the lanes (`--parallel N` with a DSpine, DFlash2 or MTP drafter).
//!
//! This is a child module of `engine::qwen3::spec` (declared there with `#[path]`).
//!
//! One launch of `g_spec_{ds|df2|mtp}{fam}_B{b}_T{t}_C{nch}` does, for `b` lanes in slots `0..b`, what
//! `b` single-stream steps of `t = K + 1` rows do:
//! - **verify**: the trunk (norms, projections, MLPs, readout GEMM) runs once over all `b * t`
//!   rows, so each weight is read once for every lane; per slot, on its own rows, the attention
//!   core over the slot's lane cache at the slot's cursor and the DeltaNet recurrence from
//!   checkpoint slot `a_in` of the lane's state ring, one checkpoint per row into the other ring;
//! - **accept**: per slot, the longest draft prefix that equals the verify tokens;
//! - **draft**: per slot, the drafter's context update for the slot's verified rows (into the
//!   lane's own context caches) and its next block.
//!
//! Every slot runs exactly the nodes of the single-stream step on its own rows (same shapes, same
//! kernels): its tokens are the verify argmax (or sampled) chain of its own request, so each
//! stream equals its single-stream `K = 0` stream whatever the drafts are.
//!
//! In a DSpine pair with one plain request the last slot has just one row. It shares the
//! projections with the verify rows but keeps the plain step's own state transition. Only
//! the first slot feeds the accept node and the drafter.

use super::*;
use crate::engine::qwen3::lanes_rt::slot_pfx;

/// The drafter of the batched speculative steps.
#[derive(Debug, Clone)]
pub enum LaneDraft {
    DSpine(dspine::DSpineCfg),
    DFlash2(dflash2::DFlash2Cfg),
    /// The target's own MTP head: `kd` drafts per step, read out over `nvd` rows of the `lm_head`
    /// (0 = all).
    Mtp { kd: u64, nvd: u64 },
}

impl LaneDraft {
    /// The recipe names' word for it, and the method label's.
    pub fn tag(&self) -> &'static str {
        match self {
            Self::DSpine(_) => "ds",
            Self::DFlash2(_) => "df2",
            Self::Mtp { .. } => "mtp",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::DSpine(_) => "dspine",
            Self::DFlash2(_) => "dflash2",
            Self::Mtp { .. } => "mtp",
        }
    }

    /// Target layers whose output rows its context reads.
    fn taps(&self) -> &[usize] {
        match self {
            Self::DSpine(dc) => &dc.taps,
            Self::DFlash2(dc) => &dc.taps,
            Self::Mtp { .. } => &[],
        }
    }
}

/// Name of a batched speculative step recipe of drafter `tag` and slots of `ts` rows (widest first; `r`: the
/// replay form of the DeltaNet verify rows): `..._B3_T8_C1` when every slot has the same rows,
/// `..._B3_T16x1_8x2_C1` otherwise.
pub fn batched_spec_name(tag: &str, ts: &[u64], nch: u64, sampled: bool, replay: bool) -> String {
    let b = ts.len();
    let mut runs: Vec<(u64, usize)> = Vec::new();
    for &t in ts {
        match runs.last_mut() {
            Some((r, n)) if *r == t => *n += 1,
            _ => runs.push((t, 1)),
        }
    }
    let rows = if runs.len() == 1 {
        runs[0].0.to_string()
    } else {
        runs.iter()
            .map(|(t, n)| format!("{t}x{n}"))
            .collect::<Vec<_>>()
            .join("_")
    };
    format!(
        "g_spec_{tag}{}{}_B{b}_T{rows}_C{nch}",
        if sampled { "s" } else { "" },
        if replay { "r" } else { "" }
    )
}

/// The slots' column groups of `x {d, sum ts}` (`ts[j]` columns of slot `j`) as tensors
/// `{d, ts[j]}` (intermediates).
fn split_groups(
    gb: &mut GraphBuilder,
    x: TensorId,
    dt: SynDataType,
    d: u64,
    ts: &[u64],
    name: &str,
) -> Vec<TensorId> {
    let parts: Vec<TensorId> = ts
        .iter()
        .enumerate()
        .map(|(j, &t)| gb.add_intermediate(format!("{name}_g{j}"), dt, &[d, t]))
        .collect();
    gb.op_split(format!("{name}_split"), x, &parts, 1);
    parts
}

/// The batched speculative step over `nch` KV chunks of one slot per entry of `ts` (`ts[j]` =
/// the verify rows of slot `j`, widest first) with the drafter `draft` (`ns` = rows of the DeltaNet
/// state rings and update buffers, at least every slot's). `elf_hashes` must include the
/// drafter's kernels (and the sampler's for `sampled`); they also select the form of the
/// DeltaNet verify rows (checkpoint or replay).
#[allow(clippy::too_many_arguments)]
pub fn build_batched_spec_step_graph(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    ts: &[u64],
    ns: u64,
    draft: &LaneDraft,
    elf_hashes: &[(String, String)],
    sampled: bool,
) -> GraphBuilder {
    build_batched_spec_step_graph_with_rope(
        spec, lmax, nch, ts, ns, draft, elf_hashes, sampled, false,
    )
}

/// Like [`build_batched_spec_step_graph`], with optional per-slot decoder RoPE tables (`s{j}_rope_c`
/// / `s{j}_rope_s`) when `per_lane_rope` is true so concurrent vision lanes keep distinct M-RoPE rows.
#[allow(clippy::too_many_arguments)]
pub fn build_batched_spec_step_graph_with_rope(
    spec: &ModelSpec,
    lmax: u64,
    nch: u64,
    ts: &[u64],
    ns: u64,
    draft: &LaneDraft,
    elf_hashes: &[(String, String)],
    sampled: bool,
    per_lane_rope: bool,
) -> GraphBuilder {
    let gdn_fast = elf_hashes.iter().any(|(k, _)| k == GDNV_ELF);
    // the replay form of the DeltaNet verify rows (no per-row state checkpoints) when the step
    // family carries its kernel, as in the single-stream steps
    let gdn_replay = replay::enabled(elf_hashes);
    let mut gb = GraphBuilder::new(batched_spec_name(draft.tag(), ts, nch, sampled, gdn_replay));
    gb.set_fp8_weights(spec.fp8_weights);
    for (k, h) in elf_hashes {
        gb.record_kernel_elf_hash(k, h);
    }
    let b = ts.len() as u64;
    // TODO(rusty-bends-overhaul): only slot 0 in [verify rows, 1] owns speculative state.
    let paired = matches!(draft, LaneDraft::DSpine(_))
        && gdn_replay
        && matches!(ts, [verify, 1] if *verify > 1);
    let speculative = if paired { 1 } else { b };
    let t_max = ts.iter().copied().max().unwrap_or(1);
    let hid = spec.hidden;
    let rows = dspine::packed_rows(ts);
    let table =
        gb.get_or_add_persistent_tensor("embed_table", SynDataType::Bf16, &[hid, spec.vocab]);
    let shared_rope = (!per_lane_rope).then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_c", SynDataType::Float, &[128, lmax]),
            gb.get_or_add_persistent_tensor("rope_s", SynDataType::Float, &[128, lmax]),
        )
    });
    let slot_rope: Vec<(TensorId, TensorId)> = (0..b as usize)
        .map(|j| {
            let pfx = slot_pfx(j as u64);
            shared_rope.unwrap_or_else(|| {
                (
                    gb.get_or_add_persistent_tensor(
                        format!("{pfx}rope_c"),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                    gb.get_or_add_persistent_tensor(
                        format!("{pfx}rope_s"),
                        SynDataType::Float,
                        &[128, lmax],
                    ),
                )
            })
        })
        .collect();
    // per slot: its ids, cursor and ring slot (the lane's step buffers of this parity)
    let ids: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("{}ids", slot_pfx(j)), SynDataType::Int32, &[ts[j as usize]]))
        .collect();
    let cursors: Vec<TensorId> = (0..b)
        .map(|j| {
            gb.add_persistent_tensor(format!("{}cursor", slot_pfx(j)), SynDataType::Int32, &[1])
        })
        .collect();
    let a_in: Vec<TensorId> = (0..speculative)
        .map(|j| gb.add_persistent_tensor(format!("{}a_in", slot_pfx(j)), SynDataType::Int32, &[1]))
        .collect();
    // replay form: per slot, its lane's first-step cursor (the first step replays nothing)
    let rp_first: Vec<TensorId> = if gdn_replay {
        (0..speculative)
            .map(|j| gb.add_persistent_tensor(format!("{}rp_first", slot_pfx(j)), SynDataType::Int32, &[1]))
            .collect()
    } else {
        Vec::new()
    };
    let all_ids = gb.add_intermediate("ids_all", SynDataType::Int32, &[rows]);
    gb.op_concat("ids_cat", &ids, all_ids, 0);
    let mut x = gb.add_persistent_tensor("x0", SynDataType::Bf16, &[hid, rows]);
    gb.op_gather_bf16("embed", table, all_ids, x, 1);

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
        let attn = if spec.is_full_attention_layer(l) {
            let (nh, dh) = (spec.n_heads, spec.head_dim);
            let (qg, k, v) = append_attn_proj(&mut gb, spec, x, h_pre, &lpfx, rows);
            let qgs = split_groups(&mut gb, qg, SynDataType::Bf16, spec.qg_dim(), ts, &format!("{lpfx}qg"));
            let ks = split_groups(&mut gb, k, SynDataType::Bf16, spec.kv_dim(), ts, &format!("{lpfx}k"));
            let vs = split_groups(&mut gb, v, SynDataType::Bf16, spec.kv_dim(), ts, &format!("{lpfx}v"));
            // every slot on its own rows, cursor and caches, stage by stage across the slots
            let slots: Vec<AttnSlot> = (0..b as usize)
                .map(|j| AttnSlot {
                    qg: qgs[j],
                    k: ks[j],
                    v: vs[j],
                    cursor: cursors[j],
                    rope_c: slot_rope[j].0,
                    rope_s: slot_rope[j].1,
                    spfx: format!("{}{lpfx}", slot_pfx(j as u64)),
                    t: ts[j],
                })
                .collect();
            let cores = append_attn_core_slots(&mut gb, spec, &slots, &lpfx, nch);
            let core = gb.add_intermediate(format!("{lpfx}core"), SynDataType::Bf16, &[nh * dh, rows]);
            gb.op_concat(format!("{lpfx}core_cat"), &cores, core, 1);
            add_linear_bf16(&mut gb, core, &format!("{lpfx}W_o"), nh * dh, hid, rows, &format!("{lpfx}attn"))
        } else {
            let (hv, dl) = (spec.gdn_v_heads, spec.gdn_v_dim);
            let (qkvz, ba) = append_linear_proj(&mut gb, spec, x, h_pre, &lpfx, rows);
            let spfx: Vec<String> = (0..b).map(|j| format!("{}{lpfx}", slot_pfx(j))).collect();
            let widths = ts.to_vec();
            let core = if gdn_replay {
                replay::append_gdn_replay_slots(
                    &mut gb, spec, qkvz, ba, &a_in, &cursors, &rp_first, &lpfx, &spfx, &widths, ns,
                )
            } else {
                append_gdn_ckpt_slots(
                    &mut gb, spec, qkvz, ba, &a_in, &lpfx, &spfx, &widths, ns, gdn_fast,
                )
            };
            add_linear_bf16(&mut gb, core, &format!("{lpfx}W_o"), hv * dl, hid, rows, &format!("{lpfx}attn"))
        };
        let (out_x, next) = append_post_and_mlp(
            &mut gb,
            spec,
            x,
            attn,
            &lpfx,
            rows,
            true,
            Some((next_w.as_str(), next_h.as_str())),
        );
        x = out_x;
        h_pre = next;
        layer_out.push(out_x);
    }

    let h_final = h_pre.expect("fused final norm produced by last layer");
    let logits = crate::engine::lm_head::add_lm_head(&mut gb, spec, h_final, rows, "logits", true);
    // per slot: its verify tokens
    let tokens: Vec<TensorId> = if sampled {
        let cols = split_groups(&mut gb, logits, SynDataType::Bf16, spec.vocab, ts, "logits");
        (0..b as usize)
            .map(|j| {
                let sp = slot_pfx(j as u64);
                let at = crate::engine::sampler::SamplerAt {
                    base: cursors[j],
                    off: 1,
                    role: 0,
                };
                crate::engine::sampler::append_sampler_as(
                    &mut gb,
                    cols[j],
                    spec.vocab,
                    ts[j],
                    &at,
                    &format!("{sp}tokens"),
                    &format!("{sp}samp_f"),
                    &format!("{sp}samp_i"),
                    None,
                )
            })
            .collect()
    } else {
        let all = gb.add_intermediate("tokens_all", SynDataType::Int32, &[1, rows]);
        gb.op_argmax_bf16("argmax", logits, all, 0);
        let parts: Vec<TensorId> = (0..b)
            .map(|j| {
                gb.add_persistent_tensor(format!("{}tokens", slot_pfx(j)), SynDataType::Int32, &[1, ts[j as usize]])
            })
            .collect();
        gb.op_split("tokens_split", all, &parts, 1);
        parts
    };

    // the chain tables, at the widest slot's rows (a narrower slot's kernels read their first rows)
    let parent = gb.get_or_add_persistent_tensor("sp_parent", SynDataType::Int32, &[t_max]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", SynDataType::Int32, &[t_max]);
    let mut draft_slots = Vec::with_capacity(speculative as usize);
    for j in 0..speculative as usize {
        let sp = slot_pfx(j as u64);
        let a_out = gb.add_persistent_tensor(format!("{sp}a_out"), SynDataType::Int32, &[1]);
        let cursor_out = gb.add_persistent_tensor(format!("{sp}cursor_out"), SynDataType::Int32, &[1]);
        let emitted = gb.add_persistent_tensor(format!("{sp}emitted"), SynDataType::Int32, &[ts[j]]);
        let fix_out = gb.add_persistent_tensor(format!("{sp}fix_out"), SynDataType::Int32, &[2]);
        gb.add_node(
            "gaudium_accept_t",
            format!("{sp}accept"),
            &[ids[j], tokens[j], cursors[j], parent, depth],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
        draft_slots.push(dspine::StepSlot {
            samp: (format!("{sp}samp_f"), format!("{sp}samp_i")),
            pfx: sp,
            t: ts[j],
            cursor: cursors[j],
            tokens: tokens[j],
            a_out,
            cursor_out,
        });
    }
    // the drafter over every slot at once: its context pass over all verify rows and the next
    // blocks side by side (each drafter weight read once per step); per slot only its context
    // caches, its block attention and its walk
    let taps: Vec<TensorId> = draft.taps().iter().enumerate().map(|(i, &l)| {
        if paired {
            split_groups(&mut gb, layer_out[l], SynDataType::Bf16, hid, ts, &format!("pair_tap_{i}"))[0]
        } else {
            layer_out[l]
        }
    }).collect();
    match draft {
        LaneDraft::DSpine(dc) => dspine::append_step_drafter_slots(
            &mut gb, "", spec, dc, &taps, &draft_slots, depth, lmax, sampled,
        ),
        LaneDraft::DFlash2(dc) => {
            dflash2::append_step_drafter_slots(&mut gb, spec, dc, &taps, &draft_slots, depth, lmax)
        }
        &LaneDraft::Mtp { kd, nvd } => mtp::append_step_drafter_slots(
            &mut gb,
            spec,
            kd,
            nvd,
            h_final,
            &draft_slots,
            nch,
            lmax,
            per_lane_rope,
        ),
    }
    gb
}

/// What the batched speculative steps of a loaded engine are built from (cloneable, so recipes
/// can be described on several threads).
#[derive(Debug, Clone)]
pub struct SpecLaneGraph {
    pub lmax: u64,
    /// Rows of the DeltaNet state rings and update buffers: at least `wide`.
    pub ns: u64,
    /// Verify rows of a lane at its narrow width (every lane may step at it).
    pub narrow: u64,
    /// Verify rows of a lane at its wide width (`narrow` when lanes have one width).
    pub wide: u64,
    pub draft: LaneDraft,
    pub per_lane_rope: bool,
    pub hashes: Vec<(String, String)>,
    pub samp_hashes: Vec<(String, String)>,
}

impl SpecLaneGraph {
    /// The step of slots of `ts` rows (widest first).
    pub fn build(&self, spec: &ModelSpec, ts: &[u64], nch: u64, sampled: bool) -> GraphBuilder {
        let hashes = if sampled {
            &self.samp_hashes
        } else {
            &self.hashes
        };
        build_batched_spec_step_graph_with_rope(
            spec,
            self.lmax,
            nch,
            ts,
            self.ns,
            &self.draft,
            hashes,
            sampled,
            self.per_lane_rope,
        )
    }

    /// The slot rows of every step of `b` slots: `k` wide slots, then `b - k` narrow ones.
    pub fn slot_rows(&self, b: u64) -> Vec<Vec<u64>> {
        if self.wide == self.narrow {
            return vec![vec![self.narrow; b as usize]];
        }
        (0..=b)
            .map(|k| {
                let mut ts = vec![self.wide; k as usize];
                ts.resize(b as usize, self.narrow);
                ts
            })
            .collect()
    }
}

/// A tensor of a batched speculative step bound to the lane in one of its slots: `(slot, the
/// lane's own name of the buffer)`. Beside the K=0 step's (caches, states, cursor, sampler
/// parameters): the step buffers that alternate by parity, the drafter's context caches and
/// its context bound.
pub fn spec_slot_bound(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('s')?;
    let sep = rest.find('_')?;
    let j: usize = rest[..sep].parse().ok()?;
    let own = &rest[sep + 1..];
    let lane_owned = matches!(
        own,
        "cursor"
            | "samp_f"
            | "samp_i"
            | "rope_c"
            | "rope_s"
            | "ids"
            | "next_ids"
            | "cursor_out"
            | "a_in"
            | "a_out"
            | "emitted"
            | "df_nofix"
    ) || is_kv_tensor(own)
        || own.ends_with("_S_in")
        || own.ends_with("_S_ckpt")
        || own.ends_with("_cs_in")
        || own.ends_with("_cs_ckpt")
        || own == "rp_first"
        || replay::is_parity_name(own);
    lane_owned.then_some((j, own))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target_27b() -> ModelSpec {
        ModelSpec::from_config_json(
            r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
              "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap()
    }

    #[test]
    fn lane_step_byte_model_reads_the_weights_once_and_every_slots_caches_and_state() {
        use crate::engine::qwen3_traffic::{decode_step, lane_step, spec_graph};
        use crate::live_profile::{Kind, Phase, Traffic};
        let w = |t: &Traffic| t.by_kind(Kind::Weight as usize);
        let kv = |t: &Traffic| t.by_kind(Kind::Kv as usize);
        let st = |t: &Traffic| t.by_kind(Kind::State as usize);
        let near = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * b.abs().max(1.0);
        let mut spec = target_27b();
        spec.fp8_weights = true;
        let dc = dspine::DSpineCfg::from_json(dspine::tests::CFG_27B).unwrap();
        let draft = LaneDraft::DSpine(dc.clone());
        let lmax = 16384;
        for nch in [1u64, 4] {
            // K = 0: one slot is the single stream's step; a second slot adds its own cache
            // reads and state, not a second pass over the weights
            let solo = decode_step(&spec, lmax, nch);
            let k0 = |b: u64| {
                let gb = crate::engine::qwen3::lanes_rt::build_batched_step_graph(
                    &spec, lmax, nch, b, &[], false,
                );
                lane_step(&spec, &gb, &vec![1; b as usize], nch)
            };
            let (one, two) = (k0(1), k0(2));
            assert!(near(one.total(), solo.total(), 0.001), "{} vs {}", one.total(), solo.total());
            assert!(near(w(&two), w(&one), 0.001), "weights once per launch");
            assert!(near(kv(&two), 2.0 * kv(&one), 0.001) && near(st(&two), 2.0 * st(&one), 0.001));
            // every node of a slot is charged to its phase: nothing lands in `other`
            assert!(two.by_phase(Phase::Other as usize) < 0.001 * two.total());
            assert!(two.by_phase(Phase::Readout as usize) > 0.0);

            // speculative: likewise, and the drafter section stays in `drafts`
            let gb_solo = build_spec_step_graph(&spec, lmax, nch, 8, 16, Some(&dc), &[]);
            let solo = spec_graph(&spec, &gb_solo, 8, nch);
            let sp = |ts: &[u64]| {
                let gb = build_batched_spec_step_graph(&spec, lmax, nch, ts, 16, &draft, &[], false);
                lane_step(&spec, &gb, ts, nch)
            };
            let (one, two) = (sp(&[8]), sp(&[8, 8]));
            assert!(near(w(&one), w(&solo), 0.001) && near(kv(&one), kv(&solo), 0.001));
            assert!(near(st(&one), st(&solo), 0.001));
            assert!(w(&two) < 1.01 * w(&one), "weights once per launch");
            assert!(near(kv(&two), 2.0 * kv(&one), 0.01) && near(st(&two), 2.0 * st(&one), 0.01));
            assert!(two.by_phase(Phase::Draft as usize) >= one.by_phase(Phase::Draft as usize));
            assert!(one.by_phase(Phase::Draft as usize) > 0.0);
            assert!(two.by_phase(Phase::Other as usize) < 0.001 * two.total());
            // a wider slot writes more checkpoint state than a narrow one
            assert!(st(&sp(&[16, 8])) > st(&two));
        }
    }

    #[test]
    fn dspine_and_plain_slots_keep_separate_state_and_only_verify_drafts_in_slot_zero() {
        let mut spec = target_27b();
        spec.fp8_weights = true;
        let dc = dspine::DSpineCfg::from_json(dspine::tests::CFG_27B).unwrap();
        let draft = LaneDraft::DSpine(dc);
        let hashes = [(replay::GDNR_ELF.to_owned(), "r".to_owned())];
        for width in [8, 16] {
            for sampled in [false, true] {
                let g = build_batched_spec_step_graph_with_rope(
                    &spec, 8192, 1, &[width, 1], 16, &draft, &hashes, sampled, true,
                );
                let views = g.node_io_views();
                let count = |op: &str| views.iter().filter(|n| n.guid == op).count();
                assert_eq!(count("gaudium_gdn_f32r"), 48);
                assert_eq!(count("gaudium_gdn_f32"), 48);
                assert_eq!(count("gaudium_accept_t"), 1);
                assert_eq!(count("gaudium_ds_score"), 1);
                assert_eq!(count("gaudium_samp_bmax"), if sampled { 2 } else { 0 });
                let specs = g.persistent_tensor_specs();
                let dims = |name: &str| specs.iter().find(|t| t.0 == name).map(|t| t.2.clone());
                assert_eq!(dims("logits"), Some(vec![spec.vocab, width + 1]));
                assert_eq!(dims("s1_tokens"), Some(vec![1, 1]));
                assert_eq!(dims("s0_emitted"), Some(vec![width]));
                assert_eq!(dims("s1_emitted"), None);
                assert_eq!(dims("s0_L0_S_base"), Some(vec![64, 256, 48]));
                assert_eq!(dims("s1_L0_S_out"), Some(vec![64, 256, 48]));
                assert_eq!(dims("s1_L0_S_base"), None);
                assert_eq!(dims("s1_a_in"), None);
                assert_eq!(dims("s1_df_ids_blk"), None);
                assert_eq!(dims("s1_L0_cs_in"), Some(vec![spec.gdn_qkv_dim(), 3, 1]));
                assert_eq!(dims("s0_L0_cs_in"), Some(vec![spec.gdn_qkv_dim(), 3, 16]));
                assert!(dims("s1_rope_c").is_some() && dims("s0_rope_c").is_some());
                assert_eq!(dims("s1_samp_i").is_some(), sampled);
            }
        }
    }

    #[test]
    fn batched_spec_step_gives_each_slot_its_verify_accept_and_drafter() {
        let spec = target_27b();
        let dc = dspine::DSpineCfg::from_json(dspine::tests::CFG_27B).unwrap();
        let draft = LaneDraft::DSpine(dc.clone());
        let g = build_batched_spec_step_graph(&spec, 16384, 1, &[8, 8, 8], 16, &draft, &[], false);
        assert_eq!(g.recipe_name(), "g_spec_ds_B3_T8_C1");
        let solo = build_spec_step_graph(&spec, 16384, 1, 8, 16, Some(&dc), &[]);
        let views = g.node_io_views();
        let solo_views = solo.node_io_views();
        let count = |v: &[crate::synapse::graph::NodeIoView<'_>], guid: &str| {
            v.iter().filter(|n| n.guid == guid).count()
        };
        // every per-row kernel of the solo step, three times; the trunk GEMMs once
        for guid in [
            "gaudium_accept_t", "gaudium_attn_prep", "gaudium_gdn_f32", "gaudium_ds_score",
            "gaudium_df_next", "gaudium_df_attn_prep", "gaudium_ds_codes", "gaudium_ds_msg",
            "gaudium_ds_finish", "gaudium_ds_base", "gaudium_df_walk", "gaudium_df_ids",
        ] {
            assert_eq!(count(&views, guid), 3 * count(&solo_views, guid), "{guid}");
        }
        assert_eq!(count(&views, "argmax_fwd_bf16"), 1);
        // the DeltaNet gate and output norm compute each row on its own: once for all slots
        for guid in ["gaudium_gdn_gate", "gaudium_gdn_post"] {
            assert_eq!(count(&views, guid), count(&solo_views, guid), "{guid}");
        }
        assert_eq!(count(&views, "gaudium_gdn_prep"), 3 * count(&solo_views, "gaudium_gdn_prep"));
        // the drafter's weights are read as often as in the solo step: once per launch for all
        // three slots (its context pass, its block projections, MLPs, bridge and readout)
        let readers = |v: &[crate::synapse::graph::NodeIoView<'_>], w: &str| {
            v.iter().filter(|n| n.inputs.iter().any(|t| t.name == w)).count()
        };
        let drafter_weights: Vec<String> = solo
            .persistent_tensor_specs()
            .into_iter()
            .map(|s| s.0)
            .filter(|n| dspine::is_drafter_weight(n) && (n.contains("_W_") || n.starts_with("ds_W") || n.starts_with("ds_R") || n == "ds_PW"))
            .collect();
        assert!(drafter_weights.len() >= 5 * 7, "{drafter_weights:?}");
        for w in &drafter_weights {
            assert_eq!(readers(&views, w), readers(&solo_views, w), "{w}");
        }
        // and so is the draft readout
        assert_eq!(count(&views, "gaudium_df_topk1"), count(&solo_views, "gaudium_df_topk1"));
        let specs = g.persistent_tensor_specs();
        let all = g.all_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        let all_dims = |n: &str| all.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        assert_eq!(all_dims("L3_qg"), Some(vec![spec.qg_dim(), 24]));
        for j in 0..3 {
            assert_eq!(dims(&format!("s{j}_ids")), Some(vec![8]));
            assert_eq!(dims(&format!("s{j}_next_ids")), Some(vec![dc.block]));
            assert_eq!(dims(&format!("s{j}_L0_S_in")), Some(vec![64, 256, 48, 16]));
            assert!(dims(&format!("s{j}_D0_kcache")).is_some());
            assert_eq!(spec_slot_bound(&format!("s{j}_D0_kcache")), Some((j, "D0_kcache")));
            assert_eq!(spec_slot_bound(&format!("s{j}_emitted")), Some((j, "emitted")));
        }
        assert_eq!(spec_slot_bound("s1_blk_scores"), None);
        // the output norm in calls of at most 32 rows: 8 slots of 8 rows are two calls a layer
        let g8 = build_batched_spec_step_graph(&spec, 16384, 1, &[8; 8], 16, &draft, &[], false);
        assert_eq!(count(&g8.node_io_views(), "gaudium_gdn_post"), 2 * 48);
        for n in g8.node_io_views().iter().filter(|n| n.guid == "gaudium_gdn_post") {
            assert_eq!(n.inputs[0].dims[2], 32, "{}", n.name);
        }
        // the replay form: per slot its lane's single states, update buffers and first cursor
        let rp: Vec<(String, String)> = vec![
            ("GAUDIUM_ACCEPTT_ELF".into(), "00".into()),
            (super::replay::GDNR_ELF.into(), "11".into()),
        ];
        let r = build_batched_spec_step_graph(&spec, 16384, 1, &[8, 8, 8], 16, &draft, &rp, false);
        assert_eq!(r.recipe_name(), "g_spec_dsr_B3_T8_C1");
        let rspecs = r.persistent_tensor_specs();
        let rdims = |n: &str| rspecs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        for j in 0..3 {
            assert_eq!(rdims(&format!("s{j}_L0_S_in")), Some(vec![64, 256, 48]));
            assert_eq!(rdims(&format!("s{j}_L0_S_base")), Some(vec![64, 256, 48]));
            assert_eq!(rdims(&format!("s{j}_L0_rpk_in")), Some(vec![128, 48, 16]));
            assert_eq!(rdims(&format!("s{j}_L0_rpd_out")), Some(vec![64, 8, 48, 8]));
            assert_eq!(rdims(&format!("s{j}_rp_first")), Some(vec![1]));
            for n in ["L0_S_base", "L0_rpk_in", "L0_rpk_out", "L0_rpd_in", "L0_rpd_out", "L0_rpg_in", "L0_rpg_out", "rp_first"] {
                assert_eq!(spec_slot_bound(&format!("s{j}_{n}")), Some((j, n)), "{n}");
            }
        }
        assert!(!rspecs.iter().any(|s| s.0.ends_with("_S_ckpt")));
        let rviews = r.node_io_views();
        assert_eq!(count(&rviews, "gaudium_gdn_f32r"), 3 * 48);
        assert_eq!(count(&rviews, "gaudium_gdn_post"), 48);
        // slots of their own widths: the trunk over every slot's rows, each slot on its own
        let m = build_batched_spec_step_graph(&spec, 16384, 1, &[16, 8, 8], 16, &draft, &rp, false);
        assert_eq!(m.recipe_name(), "g_spec_dsr_B3_T16x1_8x2_C1");
        let mspecs = m.persistent_tensor_specs();
        let mall = m.all_tensor_specs();
        let mdims = |n: &str| mspecs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        let mall_dims = |n: &str| mall.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        assert_eq!(mall_dims("L3_qg"), Some(vec![spec.qg_dim(), 32]));
        assert_eq!(mdims("s0_ids"), Some(vec![16]));
        assert_eq!(mdims("s1_ids"), Some(vec![8]));
        assert_eq!(mdims("s0_emitted"), Some(vec![16]));
        assert_eq!(mdims("s2_emitted"), Some(vec![8]));
        assert_eq!(mdims("s0_L0_rpd_out"), Some(vec![64, 8, 48, 16]));
        assert_eq!(mdims("s1_L0_rpd_out"), Some(vec![64, 8, 48, 8]));
        assert_eq!(mdims("sp_depth"), Some(vec![16]));
        // the output norm: 16 + 8 + 8 rows in one call
        assert_eq!(count(&m.node_io_views(), "gaudium_gdn_post"), 48);
        assert_eq!(batched_spec_name("ds", &[16, 16, 8], 2, true, false), "g_spec_dss_B3_T16x2_8x1_C2");
        let lg = SpecLaneGraph {
            lmax: 16384,
            ns: 16,
            narrow: 8,
            wide: 16,
            draft: draft.clone(),
            per_lane_rope: false,
            hashes: Vec::new(),
            samp_hashes: Vec::new(),
        };
        assert_eq!(lg.slot_rows(2), vec![vec![8, 8], vec![16, 8], vec![16, 16]]);
        let one = SpecLaneGraph { wide: 8, ns: 8, ..lg.clone() };
        assert_eq!(one.slot_rows(3), vec![vec![8, 8, 8]]);
        // the drafter's weights are the solo step's names
        for (name, ..) in &specs {
            if dspine::is_drafter_weight(name) && !name.ends_with("df_nofix") {
                assert!(solo.find_persistent_tensor(name).is_some(), "{name}");
            }
        }
    }

    #[test]
    fn batched_dflash2_step_reads_each_weight_once_and_drafts_per_slot() {
        let spec = target_27b();
        let mut dc = dflash2::DFlash2Cfg::from_json(dflash2::tests::CFG_27B).unwrap();
        dc.plan_context(262_144, 512, true);
        let draft = LaneDraft::DFlash2(dc.clone());
        let g = build_batched_spec_step_graph(&spec, 262_144, 1, &[8, 8, 8], 8, &draft, &[], false);
        assert_eq!(g.recipe_name(), "g_spec_df2_B3_T8_C1");
        let solo = dflash2::build_step_graph(&spec, &dc, 262_144, 1, 8, 8, &[]);
        let views = g.node_io_views();
        let solo_views = solo.node_io_views();
        let count = |v: &[crate::synapse::graph::NodeIoView<'_>], guid: &str| {
            v.iter().filter(|n| n.guid == guid).count()
        };
        // every per-slot kernel of the solo step, three times
        for guid in [
            "gaudium_accept_t", "gaudium_attn_prep", "gaudium_df_attn_prep", "gaudium_df_softr",
            "gaudium_ds_ctxr", "gaudium_df_post", "gaudium_df_score", "gaudium_df_walk",
            "gaudium_df_ids", "gaudium_df_next",
        ] {
            assert!(count(&solo_views, guid) > 0, "{guid}");
            assert_eq!(count(&views, guid), 3 * count(&solo_views, guid), "{guid}");
        }
        // the convolutions run once over the blocks side by side, each block from its own first
        // row; the top-16 and the argmax once over every row
        assert_eq!(count(&views, "gaudium_df_conv"), 0);
        assert_eq!(count(&views, "gaudium_df_convb"), count(&solo_views, "gaudium_df_conv"));
        for guid in ["gaudium_df_topk1", "gaudium_df_topk2", "argmax_fwd_bf16"] {
            assert_eq!(count(&views, guid), count(&solo_views, guid), "{guid}");
        }
        // each drafter weight is read as often as in the solo step
        let readers = |v: &[crate::synapse::graph::NodeIoView<'_>], w: &str| {
            v.iter().filter(|n| n.inputs.iter().any(|t| t.name == w)).count()
        };
        let mut weights = 0;
        for (n, ..) in solo.persistent_tensor_specs() {
            if dflash2::is_drafter_weight(&n) && (n.contains("_W_") || n.starts_with("df_W")) {
                assert_eq!(readers(&views, &n), readers(&solo_views, &n), "{n}");
                weights += 1;
            }
        }
        assert_eq!(weights, 2 + 9 * dc.nl);
        // the slots' own buffers, bound to their lanes
        let specs = g.persistent_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        for j in 0..3 {
            assert_eq!(dims(&format!("s{j}_next_ids")), Some(vec![8]));
            assert_eq!(dims(&format!("s{j}_D0_kcache")), Some(vec![128, dc.ring, 8]));
            assert_eq!(dims(&format!("s{j}_df_nofix")), Some(vec![2]));
            for own in ["D4_vcache", "df_nofix", "ids", "next_ids"] {
                assert_eq!(spec_slot_bound(&format!("s{j}_{own}")), Some((j, own)));
            }
        }
        let all = g.all_tensor_specs();
        let all_dims = |n: &str| all.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        assert_eq!(all_dims("D0_acoef"), Some(vec![1280, 24]));
        assert!(dims("D0_acoef").is_none());
        assert!(dims("D0_kcache").is_none());
    }

    #[test]
    fn the_packed_rows_of_several_slots_are_all_their_rows() {
        assert_eq!(dspine::packed_rows(&[16, 8, 8]), 32);
        assert_eq!(dspine::packed_rows(&[8]), 8);
        assert_eq!(dspine::packed_rows(&[]), 0);
    }

    #[test]
    fn batched_moe_steps_run_the_experts_once_over_every_slots_rows() {
        let mut spec = crate::engine::moe::tests::qwen36_moe_spec();
        use crate::engine::{lanes_supported, MoeLanes};
        use crate::verified::LaneDrafter;
        let on = MoeLanes {
            asked: true,
            routed: true,
            cached: false,
            cache_batches: true,
            ..MoeLanes::default()
        };
        // K=0 and batched drafters (MTP / DFlash2) get lanes on MoE; DSpine and Other do not.
        for d in [LaneDrafter::LdNone, LaneDrafter::LdBatched] {
            assert!(lanes_supported(&spec, on, d), "{d:?}");
            assert!(
                lanes_supported(&spec, MoeLanes { routed: false, ..on }, d),
                "dense-masked {d:?}"
            );
            assert!(
                lanes_supported(
                    &spec,
                    MoeLanes { cached: true, cache_batches: true, ..on },
                    d
                ),
                "on-card Packed/Hot cache {d:?}"
            );
        }
        for d in [LaneDrafter::LdDSpine, LaneDrafter::LdOther] {
            assert!(!lanes_supported(&spec, on, d), "{d:?}");
            assert!(lanes_supported(&target_27b(), MoeLanes::default(), d));
        }
        for m in [
            MoeLanes { asked: false, ..on },
            MoeLanes { cached: true, cache_batches: false, ..on },
        ] {
            assert!(!lanes_supported(&spec, m, LaneDrafter::LdNone), "{m:?}");
            assert!(!lanes_supported(&spec, m, LaneDrafter::LdBatched), "{m:?}");
        }
        for routed in [false, true] {
            spec.moe_routed = routed;
            let draft = LaneDraft::Mtp { kd: 3, nvd: 98304 };
            let step = |ts: &[u64]| build_batched_spec_step_graph(&spec, 8192, 2, ts, 8, &draft, &[], false);
            let (one, two) = (step(&[4]), step(&[4, 4]));
            let mut written = std::collections::BTreeSet::new();
            for n in two.node_io_views() {
                for o in &n.outputs {
                    let kept = o.name.ends_with("_kcache") || o.name.ends_with("_vcache");
                    assert!(written.insert(o.name.to_string()) || kept, "{} (routed {routed})", o.name);
                }
            }
            // a layer's experts are read as often as in the one-lane step
            let readers = |g: &GraphBuilder, w: &str| {
                g.node_io_views()
                    .iter()
                    .filter(|n| n.inputs.iter().any(|t| t.name == w))
                    .count()
            };
            let mut weights = 0;
            for (n, ..) in one.persistent_tensor_specs() {
                if n.starts_with("L3_W_") || n.starts_with("M_W_") {
                    assert_eq!(readers(&two, &n), readers(&one, &n), "{n} (routed {routed})");
                    weights += 1;
                }
            }
            assert!(weights > 8, "{weights}");
        }
    }

    #[test]
    fn batched_mtp_step_reads_each_weight_once_and_drafts_per_slot() {
        let spec = target_27b();
        let draft = LaneDraft::Mtp { kd: 4, nvd: 0 };
        let g = build_batched_spec_step_graph(&spec, 16384, 2, &[5, 5, 5], 8, &draft, &[], false);
        assert_eq!(g.recipe_name(), "g_spec_mtp_B3_T5_C2");
        // (the graph compiler refuses two tensors of one name)
        for (b, nvd) in [(1, 0), (3, 0), (1, 32768), (3, 32768)] {
            let draft = LaneDraft::Mtp { kd: 4, nvd };
            let g = build_batched_spec_step_graph(&spec, 16384, 2, &vec![5; b], 8, &draft, &[], true);
            let mut written = std::collections::BTreeSet::new();
            for n in g.node_io_views() {
                for o in &n.outputs {
                    let kept = o.name.ends_with("_kcache") || o.name.ends_with("_vcache");
                    assert!(written.insert(o.name.to_string()) || kept, "{} ({b} slots)", o.name);
                }
            }
        }
        let solo = mtp::build_chain_step_graph(&spec, 16384, 2, 5, 8, 0, &[]);
        let (views, solo_views) = (g.node_io_views(), solo.node_io_views());
        let count = |v: &[crate::synapse::graph::NodeIoView<'_>], guid: &str| {
            v.iter().filter(|n| n.guid == guid).count()
        };
        // each slot's accept, trunk and head attention (the catch-up's and every recursive draft's)
        for guid in [
            "gaudium_accept_t", "gaudium_attn_prep", "gaudium_attn_softmax_chunk",
            "gaudium_attn_softmax_fresh", "gaudium_attn_combine", "gaudium_attn_post_f32",
        ] {
            assert!(count(&solo_views, guid) > 0, "{guid}");
            assert_eq!(count(&views, guid), 3 * count(&solo_views, guid), "{guid}");
        }
        assert_eq!(count(&views, "argmax_fwd_bf16"), count(&solo_views, "argmax_fwd_bf16"));
        // each matrix of the head, the readout and the trunk is read as often as in the solo step
        let readers = |v: &[crate::synapse::graph::NodeIoView<'_>], w: &str| {
            v.iter().filter(|n| n.inputs.iter().any(|t| t.name == w)).count()
        };
        let mut weights = 0;
        for (n, ..) in solo.persistent_tensor_specs() {
            if n.starts_with("M_W_") || n.starts_with("mtp_W_") || n == "W_lm" || n.starts_with("L3_W_") {
                assert_eq!(readers(&views, &n), readers(&solo_views, &n), "{n}");
                weights += 1;
            }
        }
        assert_eq!(weights, 7 + 2 + 1 + 7);
        // the slots' own buffers, bound to their lanes
        let specs = g.persistent_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        for j in 0..3 {
            assert_eq!(dims(&format!("s{j}_next_ids")), Some(vec![5]));
            assert_eq!(dims(&format!("s{j}_M_kcache")), Some(vec![256, KV_CHUNK, 8]));
            for own in ["M_kcache", "M_vcache", "ids", "next_ids"] {
                assert_eq!(spec_slot_bound(&format!("s{j}_{own}")), Some((j, own)));
            }
        }
        assert!(dims("M_kcache").is_none());
        // past the catch-up's projections and attention the head runs one row per slot
        assert_eq!(dims("M_logits"), Some(vec![248_320, 3]));
        assert_eq!(dims("d4_logits"), Some(vec![248_320, 3]));
    }

    #[test]
    fn batched_moe_spec_steps_support_packed_and_hot_tiers() {
        use crate::model_spec::MoeSlots;
        use crate::verified::MpPlan;

        let mut base = crate::engine::moe::tests::qwen36_moe_spec();
        base.moe_routed = true;
        base.fp8_weights = true;

        let mut dc = dflash2::DFlash2Cfg::from_json(
            r#"{
              "architectures": ["DFlash2DraftModel"], "is_causal": false,
              "dflash_config": {
                "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070,
                "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [4, 14, 24, 34]
              },
              "head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144,
              "layer_types": ["sliding_attention", "sliding_attention"],
              "num_attention_heads": 16, "num_hidden_layers": 2, "num_key_value_heads": 2,
              "num_target_layers": 40, "rms_norm_eps": 1e-06,
              "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
              "sliding_window": 2048, "tie_word_embeddings": false, "use_sliding_window": true,
              "vocab_size": 248320
            }"#,
        )
        .unwrap();
        dc.plan_context(8192, 512, true);

        for (label, pack, hot, hot_rows) in [
            ("packed", MpPlan::MpPacked(base.n_layers), 0u64, 0u64),
            ("hot", MpPlan::MpPacked(base.n_layers), 64u64, 16u64),
        ] {
            let mut spec = base.clone();
            spec.moe_slots = MoeSlots {
                pack,
                hot,
                hot_rows,
                ..Default::default()
            };
            for (dname, draft, ts) in [
                ("mtp", LaneDraft::Mtp { kd: 3, nvd: 98304 }, vec![4u64, 4]),
                ("dflash2", LaneDraft::DFlash2(dc.clone()), vec![8u64, 8]),
            ] {
                let g = build_batched_spec_step_graph(&spec, 8192, 2, &ts, 8, &draft, &[], false);
                let solo = match &draft {
                    LaneDraft::Mtp { kd, nvd } => {
                        mtp::build_chain_step_graph(&spec, 8192, 2, kd + 1, 8, *nvd, &[])
                    }
                    LaneDraft::DFlash2(c) => {
                        dflash2::build_step_graph(&spec, c, 8192, 2, ts[0], 8, &[])
                    }
                    LaneDraft::DSpine(_) => unreachable!(),
                };
                let mut written = std::collections::BTreeSet::new();
                for n in g.node_io_views() {
                    for o in &n.outputs {
                        let kept = o.name.ends_with("_kcache")
                            || o.name.ends_with("_vcache")
                            || o.name.ends_with("_HSTATE");
                        assert!(
                            written.insert(o.name.to_string()) || kept,
                            "{label}/{dname}: duplicate write {}",
                            o.name
                        );
                    }
                }
                let specs = g.persistent_tensor_specs();
                let mut saw_eq = false;
                let mut saw_hw = false;
                for (name, ..) in &specs {
                    if name.starts_with("L39_EQ") || name.starts_with("L39_ES") {
                        saw_eq = true;
                        assert!(crate::engine::qwen3::is_weight_or_table(name));
                    }
                    if name.starts_with("L39_HW") || name == "L39_HSTATE" {
                        saw_hw = true;
                        assert!(crate::engine::qwen3::is_weight_or_table(name));
                    }
                }
                assert!(saw_eq, "{label}/{dname}");
                assert_eq!(saw_hw, hot > 0, "{label}/{dname}");
                let readers = |gb: &GraphBuilder, w: &str| {
                    gb.node_io_views()
                        .iter()
                        .filter(|n| n.inputs.iter().any(|t| t.name == w))
                        .count()
                };
                let ng = ts.iter().sum::<u64>().div_ceil(crate::engine::moe::MOE_GROUP_ROWS) as usize;
                for (name, ..) in solo.persistent_tensor_specs() {
                    if name.starts_with("L39_EQ") || name.starts_with("L39_ES") {
                        // Hot tier runs append_hot once across all row groups; plain Packed runs
                        // append_expand once per MOE_GROUP_ROWS=8 group.
                        let want = if hot > 0 { 1 } else { ng } * readers(&solo, &name);
                        assert_eq!(readers(&g, &name), want, "{label}/{dname} {name}");
                    } else if name.starts_with("L39_HW") || name.starts_with("L3_W_") {
                        assert_eq!(readers(&g, &name), readers(&solo, &name), "{label}/{dname} {name}");
                    }
                }
            }
        }
    }

    #[test]
    fn mtp_batched_step_with_per_lane_rope_binds_slot_rope_tables() {
        let spec = target_27b();
        let draft = LaneDraft::Mtp { kd: 4, nvd: 0 };
        let g = build_batched_spec_step_graph_with_rope(
            &spec,
            16384,
            2,
            &[5, 5],
            8,
            &draft,
            &[],
            false,
            true,
        );
        let specs = g.persistent_tensor_specs();
        let dims = |n: &str| specs.iter().find(|s| s.0 == n).map(|s| s.2.clone());
        assert!(dims("rope_c").is_none(), "shared rope_c must not be used");
        assert!(dims("rope_s").is_none(), "shared rope_s must not be used");
        for j in 0..2 {
            assert_eq!(dims(&format!("s{j}_rope_c")), Some(vec![128, 16384]));
            assert_eq!(dims(&format!("s{j}_rope_s")), Some(vec![128, 16384]));
            assert_eq!(spec_slot_bound(&format!("s{j}_rope_c")), Some((j, "rope_c")));
            assert_eq!(spec_slot_bound(&format!("s{j}_rope_s")), Some((j, "rope_s")));
        }
        let views = g.node_io_views();
        let trunk_prep0 = views
            .iter()
            .find(|n| n.name == "s0_L3_attn_prep")
            .expect("trunk attn prep node");
        assert!(trunk_prep0.inputs.iter().any(|t| t.name == "s0_rope_c"));
        let trunk_prep1 = views
            .iter()
            .find(|n| n.name == "s1_L3_attn_prep")
            .expect("trunk attn prep node");
        assert!(trunk_prep1.inputs.iter().any(|t| t.name == "s1_rope_c"));
        let mtp_prep1 = views
            .iter()
            .find(|n| n.name == "s1_M_attn_prep")
            .expect("mtp catchup attn prep node");
        assert!(mtp_prep1.inputs.iter().any(|t| t.name == "s1_rope_c"));
        let mtp_draft1 = views
            .iter()
            .find(|n| n.name == "s1_d2_attn_prep")
            .expect("mtp draft attn prep node");
        assert!(mtp_draft1.inputs.iter().any(|t| t.name == "s1_rope_c"));
    }
}

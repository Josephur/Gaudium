//! Several lanes of a dense Qwen3 model (BF16), whose sizes come from the checkpoint ([`Dims`]):
//! the standalone JSONL command (`--q3-direct-batch`) and `--serve --parallel N`.
//!
//! The lanes run inside a one-lane load without a drafter (`runtime::run`). Its prompt programs
//! read every lane's prompt, on its own caches as the staging (`direct_lanes`), and its weights
//! serve the lanes' decode steps, whose programs and buffers are here.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::abi::{space, Program, Sig, Texts};
use super::product::keeps_rows;
use super::catalog::{
    made::{ADD_NORMP_PIN, ATTN128_COMBINEX_PIN, ATTN128_POST_PIN, ATTN128_PREP_PIN},
    ADD_NORM_PIN, ATTN_COMBINEX_PIN, ATTN_POST_F32_PIN, ATTN_PREP_PIN, ATTN_SOFTMAX_CHUNKX_PIN,
    DIRECT_DF_EMBED_PIN, DIRECT_DF_MUL_PIN, DIRECT_SILU_PIN, GA_ARGMAX_PIN, GA_RMSNORM_PIN,
    GDN_F32S_PIN, GDN_GATE_PIN, GDN_POSTD_PIN, GDN_PREPSD_PIN,
};
use super::{layout::Layout, runtime::{self, Runner}};
use crate::engine::{
    direct_batch_pick::{HostRows, Lane},
    direct_batch_worker::{BatchLaneAdmit, BatchLaneStepResult, LaneServer, Reply},
    direct_lanes::{copy_pages, LaneEngine, LaneLoop, LaneStage, StagePairs, Stride},
    direct_load,
    direct_owner::LaneViews,
    lane_reuse::Kept,
    qwen3::prefix_cache::{ImageId, PrefixStats},
    rope::{positions_id, Positions, RopePlan, RopeRows},
    EngineConfig, GenParams,
};
use crate::model_spec::ModelSpec;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    runtime::dag::CommandFootprint,
    tpc::{Element::*, Operand::{Input, Output}},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use crate::dfusion::BatchTeacher;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

// The recurrence of the 27B, the only one of the family whose kernels are built.
const QKVZ_DIM: u32 = 16384;
const QKV_DIM: u32 = 10240;
const BA_DIM: u32 = 128;
const GDN_OUT: u32 = 6144;
const GDN_HV: u32 = 48;
const GDN_HVP: u32 = 64;
const GDN_DL: u32 = 128;
const KV_CHUNK: u32 = 4096;
/// The most calls of one program.
const CALLS: usize = 96;
/// The most others one call can wait for.
const WAITS: usize = 64;
/// The slots of the kernels whose sizes follow the pages in view.
const ATTENTION: std::ops::Range<usize> = 10..13;

/// The sizes of the model the lanes run, from its checkpoint.
#[derive(Clone, Debug, PartialEq)]
struct Dims {
    hidden: u32,
    inter: u32,
    vocab: u32,
    /// Whether each layer has attention (the others are recurrences).
    full: Vec<bool>,
    kv_heads: u32,
    /// Query heads of each K/V head.
    queries: u32,
    /// Channels of one head.
    head: u32,
    /// The query projection has a gate of the same width beside it.
    gated: bool,
    /// The kernels of the norms take the weight less one.
    plus1: bool,
    eps: u32,
}

impl Dims {
    // TODO(rusty-bends-overhaul): a model that passes has a kernel for every launch below: its
    // heads, gate and recurrence are those the kernels were built for.
    fn of(m: &ModelSpec) -> std::result::Result<Self, String> {
        let full: Vec<bool> = (0..m.n_layers).map(|l| m.is_full_attention_layer(l as usize)).collect();
        if m.is_embedding {
            return Err("an embedding model generates nothing, so it has no lanes".into());
        }
        let measured = super::commands::measured(m);
        if !(measured || super::catalog::made::built(m)) || m.attn_gate != measured || m.norm_plus1 != measured || (!measured && full.contains(&false)) {
            return Err(format!(
                "the Direct batch engine has no kernels for a model of {} channels with {} query and {} key heads of {}",
                m.hidden, m.n_heads, m.n_kv_heads, m.head_dim
            ));
        }
        let n = |v: u64| u32::try_from(v).map_err(|_| format!("a model size of {v}"));
        Ok(Self {
            hidden: n(m.hidden)?,
            inter: n(m.intermediate)?,
            vocab: n(m.vocab)?,
            full,
            kv_heads: n(m.n_kv_heads)?,
            queries: n(m.n_heads / m.n_kv_heads)?,
            head: n(m.head_dim)?,
            gated: m.attn_gate,
            plus1: m.norm_plus1,
            eps: (m.rms_eps as f32).to_bits(),
        })
    }
    fn layers(&self) -> usize {
        self.full.len()
    }
    /// Channels of a row of a K or V cache.
    fn kv(&self) -> u32 {
        self.kv_heads * self.head
    }
    /// Channels of a row of every query head.
    fn core(&self) -> u32 {
        self.kv() * self.queries
    }
    /// Channels of the query projection.
    fn qg(&self) -> u32 {
        self.core() * if self.gated { 2 } else { 1 }
    }
}

fn bf(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

fn bf16_gemm(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    if keeps_rows(k, n) {
        let g = Gemm::bf16_long_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n))?;
        let g = if m <= 16 { g.with_repeated_nk(32768).unwrap_or(g) } else { g };
        Ok(Operation::Gemm(g))
    } else {
        Ok(Operation::Gemm(Gemm::bf16(m, k, n, bf(a, k), bf(b, n), bf(c, n))?))
    }
}

/// The page counts the attention is built for: 1, 2, 4 and so on, and the whole context of a lane.
fn page_counts(all: u32) -> Vec<u32> {
    std::iter::successors(Some(1), |n| Some(n * 2)).take_while(|n| *n < all).chain([all]).collect()
}

/// The first of the built page counts (ascending) that holds the position of every lane.
// TODO(rusty-bends-overhaul): no lane's position lies past the pages its step attends to.
fn view_of(built: impl IntoIterator<Item = u32>, cursors: &[i32]) -> Option<usize> {
    let last = u32::try_from(cursors.iter().copied().max()?.max(0)).ok()?;
    built.into_iter().position(|pages| last / KV_CHUNK < pages)
}

/// One call of a layer: a product with its three matrices, or a kernel with its tensors.
enum Work {
    #[cfg_attr(not(test), allow(dead_code))]
    Product(Operation, [Span; 3]),
    Kernel(usize, Vec<g2cf_exec::tpc::Tensor>),
}

/// The calls of a layer in order, in groups of products and the kernels that read them. The last
/// group reads the results of all the others.
type Groups = Vec<Vec<Work>>;

/// The calls of each program of a layer, from the products and the kernels of its groups. A
/// program that writes a part of what one of its calls reads has to write all of it.
// TODO(rusty-bends-overhaul): the programs hold every call once and in order; no call waits for
// more than `WAITS` others, and none reads a buffer its own program writes in part.
fn lengths(groups: &[(usize, usize)]) -> Vec<usize> {
    let all: usize = groups.iter().map(|(p, k)| p + k).sum();
    if all <= CALLS && groups.iter().all(|(p, _)| *p <= WAITS) {
        return vec![all];
    }
    let (last, lanes) = groups.split_last().expect("a layer has calls");
    let (mut out, mut calls) = (vec![], 0);
    for &(products, kernels) in lanes {
        if products > WAITS {
            // the kernels read the products of the programs before theirs
            let mut left = products;
            while left > 0 {
                let n = left.min(CALLS - calls);
                left -= n;
                out.push(calls + n);
                calls = 0;
            }
            calls = kernels;
        } else {
            if calls + products + kernels > CALLS {
                out.push(calls);
                calls = 0;
            }
            calls += products + kernels;
        }
    }
    out.extend([calls, last.0 + last.1]);
    out.retain(|n| *n > 0);
    out
}

/// The calls of each program of a layer.
fn split(groups: &Groups) -> Vec<Vec<&Work>> {
    let sizes: Vec<_> = groups
        .iter()
        .map(|g| {
            let products = g.iter().filter(|w| matches!(w, Work::Product(..))).count();
            (products, g.len() - products)
        })
        .collect();
    let mut calls = groups.iter().flatten();
    lengths(&sizes).into_iter().map(|n| calls.by_ref().take(n).collect()).collect()
}

/// The programs of a layer, in order. Within a program every call waits only for those
/// whose results it reads, so independent products and kernels overlap.
fn programs(session: &mut DagSession, bound: &super::abi::Bound<'_>, groups: &Groups) -> Result<Vec<PreparedDag>> {
    split(groups)
        .into_iter()
        .map(|part| {
            let program = session.prepare_tiled_windows(|b| {
                let nodes = part
                    .iter()
                    .map(|w| {
                        let op = match w {
                            Work::Product(op, _) => op.clone(),
                            Work::Kernel(slot, args) => Operation::Tpc(bound.launch(b, *slot, args)?),
                        };
                        Ok(Node { op, after: vec![] })
                    })
                    .collect::<Result<Vec<_>>>()?;
                b.with_tiled_dependencies(nodes)
            })?;
            session.verify_program(&program)?;
            Ok(program)
        })
        .collect()
}

/// The calls of layer `l`: `parity` picks the banks of a recurrence, `slots` and `pages` the pages
/// in view.
fn layer_calls(layout: &Q3BatchLayout, kernels: &[Program], l: usize, parity: usize, slots: &[usize; 14], pages: u32) -> Result<Groups> {
    let d = &layout.dims;
    let ly = &layout.layers[l];
    let b_u = layout.lanes;
    let (x_in, x_mid, x_out) = (layout.x_buf[l & 1], layout.x_buf[2], layout.x_buf[(l + 1) & 1]);
    let (h_in, h_mid, h_out) = (layout.h_buf[l & 1], layout.h_buf[2], layout.h_buf[(l + 1) & 1]);
    let mut groups = Groups::new();
    let mut work = Vec::new();
    let kernel = |at: usize, spans: &[Span]| -> Result<Work> { Ok(Work::Kernel(slots[at], kernels[slots[at]].args(spans)?)) };
    let product = |k: u32, n: u32, a: Span, b: Span, c: Span| -> Result<Work> { Ok(Work::Product(bf16_gemm(b_u, k, n, a, b, c)?, [a, b, c])) };
    // The row of a lane in a buffer of one row of `width` BF16 values per lane.
    let row = |s: Span, lane: usize, width: u32| s.subspan(lane as u64 * u64::from(width) * 2, u64::from(width) * 2);

    if ly.is_full {
        work.push(product(d.hidden, d.qg(), h_in, ly.w_qg, layout.qg_buf)?);
        work.push(product(d.hidden, d.kv(), h_in, ly.w_k, layout.k_proj_buf)?);
        work.push(product(d.hidden, d.kv(), h_in, ly.w_v, layout.v_proj_buf)?);
        let heads = u64::from(d.kv_heads * pages);
        let (head, queries, keys) = (u64::from(d.head), u64::from(d.queries), u64::from(KV_CHUNK));
        let (q_step, kv_step) = (head * queries * 2, head * keys * 2);
        let (s_step, p_step, pv_step) = (keys * queries * 4, keys * queries * 2, head * queries * 4);
        let stat_step = 64 * 2 * queries * 4;
        // The pages in view, the first of every buffer of a lane.
        let view = |s: Span, step: u64| s.subspan(0, heads * step);
        for lane in 0..b_u as usize {
            work.push(kernel(10, &[
                row(layout.qg_buf, lane, d.qg())?, row(layout.k_proj_buf, lane, d.kv())?, row(layout.v_proj_buf, lane, d.kv())?,
                ly.qn_w, ly.kn_w, layout.ropes[lane][0], layout.ropes[lane][1], layout.cursors[lane],
                view(layout.attn_qb[lane], q_step)?, view(ly.k_cache[lane], kv_step)?, view(ly.v_cache[lane], kv_step)?,
            ])?);
        }
        groups.push(std::mem::take(&mut work));
        for lane in 0..b_u as usize {
            for h in 0..heads {
                let (q, k) = (layout.attn_qb[lane].subspan(h * q_step, q_step)?, ly.k_cache[lane].subspan(h * kv_step, kv_step)?);
                let c = layout.attn_scores[lane].subspan(h * s_step, s_step)?;
                work.push(Work::Product(Operation::Fp32(Fp32Gemm::new(
                    d.queries, d.head, KV_CHUNK, BLayout::Nk, bf(q, d.head), bf(k, d.head),
                    Fp32Matrix::new(c.address(), c.bytes(), KV_CHUNK),
                )?), [q, k, c]));
            }
            work.push(kernel(11, &[
                view(layout.attn_scores[lane], s_step)?, layout.cursors[lane],
                view(layout.attn_probs[lane], p_step)?, view(layout.attn_stats[lane], stat_step)?,
            ])?);
            groups.push(std::mem::take(&mut work));
        }
        for lane in 0..b_u as usize {
            for h in 0..heads {
                let (p, v) = (layout.attn_probs[lane].subspan(h * p_step, p_step)?, ly.v_cache[lane].subspan(h * kv_step, kv_step)?);
                let c = layout.attn_pv[lane].subspan(h * pv_step, pv_step)?;
                work.push(Work::Product(Operation::Fp32(Fp32Gemm::new(
                    d.queries, KV_CHUNK, d.head, BLayout::Kn, bf(p, KV_CHUNK), bf(v, d.head),
                    Fp32Matrix::new(c.address(), c.bytes(), d.head),
                )?), [p, v, c]));
            }
            work.push(kernel(12, &[view(layout.attn_pv[lane], pv_step)?, view(layout.attn_stats[lane], stat_step)?, layout.attn_out[lane]])?);
            work.push(kernel(13, &[layout.attn_out[lane], row(layout.qg_buf, lane, d.qg())?, row(layout.o_in_buf, lane, d.core())?])?);
            groups.push(std::mem::take(&mut work));
        }
    } else {
        let (from, to) = (parity & 1, (parity & 1) ^ 1);
        work.push(product(d.hidden, QKVZ_DIM, h_in, ly.w_qkvz, layout.qkvz_buf)?);
        work.push(product(d.hidden, BA_DIM, h_in, ly.w_ba, layout.ba_buf)?);
        groups.push(std::mem::take(&mut work));
        for lane in 0..b_u as usize {
            let qkvz = row(layout.qkvz_buf, lane, QKVZ_DIM)?;
            work.push(kernel(6, &[
                qkvz.subspan(0, u64::from(QKV_DIM) * 2)?, ly.conv_w, ly.cs_bank[from][lane], ly.conv_b, layout.zero_slot,
                layout.gdn_q[lane], layout.gdn_k[lane], layout.gdn_v[lane], ly.cs_bank[to][lane], layout.gdn_cs_ckpt[lane],
            ])?);
            work.push(kernel(7, &[row(layout.ba_buf, lane, BA_DIM)?, ly.a_log, ly.dt_bias, layout.gdn_eg[lane], layout.gdn_beta[lane]])?);
            work.push(kernel(8, &[
                ly.s_bank[from][lane], layout.gdn_q[lane], layout.gdn_k[lane], layout.gdn_v[lane],
                layout.gdn_eg[lane], layout.gdn_beta[lane], layout.zero_slot,
                layout.gdn_y[lane], ly.s_bank[to][lane], layout.gdn_s_ckpt[lane],
            ])?);
            work.push(kernel(9, &[layout.gdn_y[lane], qkvz, ly.norm_w, row(layout.o_in_buf, lane, d.core())?])?);
            groups.push(std::mem::take(&mut work));
        }
    }

    // Output projection, norm, feed-forward block, norm.
    let next = layout.layers.get(l + 1).map_or(layout.w_final, |n| n.w_in);
    work.push(product(d.core(), d.hidden, layout.o_in_buf, ly.w_o, layout.delta_buf[0])?);
    work.push(kernel(2, &[x_in, layout.delta_buf[0], ly.w_post, x_mid, h_mid])?);
    work.push(product(d.hidden, d.inter, h_mid, ly.w_gate, layout.gate_buf)?);
    work.push(product(d.hidden, d.inter, h_mid, ly.w_up, layout.up_buf)?);
    work.push(kernel(3, &[layout.gate_buf, layout.silu_buf])?);
    work.push(kernel(4, &[layout.silu_buf, layout.up_buf, layout.mlp_mid_buf])?);
    work.push(product(d.inter, d.hidden, layout.mlp_mid_buf, ly.w_down, layout.delta_buf[1])?);
    work.push(kernel(2, &[x_mid, layout.delta_buf[1], next, x_out, h_out])?);
    groups.push(work);
    Ok(groups)
}

/// Load the kernels of a step: their slots for each of the page counts.
fn load_kernels(texts: &mut Texts, d: &Dims, lanes: u32, max_ctx: u32, counts: &[u32], dir: &Path) -> Result<Vec<[usize; 14]>> {
    // (no launch names the slot of a kernel the model has none of)
    let mut slots = [usize::MAX; 14];
    let mut paged = Vec::with_capacity(counts.len());
    for &pages in counts {
        for (i, p) in q3_batch_programs(d, lanes, max_ctx, pages).into_iter().enumerate() {
            if let Some(p) = p.filter(|_| slots[i] == usize::MAX || ATTENTION.contains(&i)) {
                slots[i] = texts.load(p, dir)?;
            }
        }
        paged.push(slots);
    }
    Ok(paged)
}

fn leak_slice<T>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

/// The kernels of a step in `slots` order, each at the sizes of one step. The recurrence has none
/// in a model of attention alone.
/// The attention kernels take the first `nch` pages of a lane's cache.
fn q3_batch_programs(d: &Dims, lanes: u32, max_ctx: u32, nch: u32) -> Vec<Option<Program>> {
    let nkv_ch = d.kv_heads * nch;
    let flat_inter = d.inter * lanes;
    let tiles_inter = flat_inter / 128;
    let b_tile = lanes.div_ceil(24);
    let inter_tile = tiles_inter.div_ceil(24);

    let mk = |file: &'static str,
              pin_hash: [u8; 48],
              sp: g2cf_exec::tpc::IndexSpace,
              scalars: Vec<u32>,
              ops: Vec<g2cf_exec::tpc::Operand>,
              dims: Vec<&'static [u32]>|
     -> Program {
        let ops_s = leak_slice(ops);
        let dims_s = leak_slice(dims);
        let scal_s = leak_slice(scalars);
        fn ok_validate(
            _: &[g2cf_exec::tpc::Tensor],
            _: &[u32],
            _: &g2cf_exec::tpc::IndexSpace,
        ) -> std::result::Result<(), g2cf_exec::packets::PacketError> {
            Ok(())
        }
        let sig: &'static Sig = Box::leak(Box::new(Sig {
            ops: ops_s,
            dims: dims_s,
            space: sp,
            scalars: scal_s,
        }));
        Program {
            file,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: pin_hash,
                operands: sig.ops,
                scalar_words: sig.scalars.len(),
                validate: ok_validate,
            },
            sig,
        }
    };

    // The attention kernels of the two widths of heads, and their steps over the TPCs.
    let wide = d.head == 256;
    let (prep, prep_pin, prep_steps) = if wide { ("attn_prep_gaudi2.o", ATTN_PREP_PIN, 28) } else { ("attn128_prep_g8q4_gaudi2.o", ATTN128_PREP_PIN, 40) };
    let (fold, fold_pin, fold_box) = if wide { ("attn_combinex_gaudi2.o", ATTN_COMBINEX_PIN, 1) } else { ("attn128_combinex_gaudi2.o", ATTN128_COMBINEX_PIN, 2) };
    let (post, post_pin, post_steps) = if wide { ("attn_post_f32_gaudi2.o", ATTN_POST_F32_PIN, 24) } else { ("attn128_post_g8q4_gaudi2.o", ATTN128_POST_PIN, 32) };
    let (add_norm, add_norm_pin) = if d.plus1 { ("add_norm_gaudi2.o", ADD_NORM_PIN) } else { ("add_normp_gaudi2.o", ADD_NORMP_PIN) };
    let recurrent = d.full.contains(&false);

    vec![
        // 0: embed
        Some(mk("direct_df_embed_gaudi2.o", DIRECT_DF_EMBED_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(I32), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, d.vocab]), leak_slice(vec![lanes]), leak_slice(vec![d.hidden, lanes])])),
        // 1: rmsnorm
        Some(mk("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![d.eps],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden]), leak_slice(vec![d.hidden, lanes])])),
        // 2: add_norm
        Some(mk(add_norm, add_norm_pin, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![lanes],
           vec![Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden]), leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden, lanes])])),
        // 3: silu
        Some(mk("direct_silu_gaudi2.o", DIRECT_SILU_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])])),
        // 4: mul
        Some(mk("direct_df_mul_gaudi2.o", DIRECT_DF_MUL_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])])),
        // 5: argmax
        Some(mk("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(I32)],
           vec![leak_slice(vec![d.vocab, lanes]), leak_slice(vec![1, lanes])])),
        // 6: gdn_prep
        recurrent.then(|| mk("gdn_prepsd_gaudi2.o", GDN_PREPSD_PIN, space([80,1,1,1,1], [4,1,1,1,1]), vec![1, 0],
           vec![Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(F32), Output(F32), Output(F32), Output(F32), Output(F32)],
           vec![&[QKV_DIM,1], &[QKV_DIM,4], &[QKV_DIM,3,1], &[QKV_DIM], &[1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[QKV_DIM,3], &[QKV_DIM,3,1]])),
        // 7: gdn_gate
        recurrent.then(|| mk("gdn_gate_gaudi2.o", GDN_GATE_PIN, space([1,1,1,1,1], [1,1,1,1,1]), vec![1],
           vec![Input(Bf16), Input(F32), Input(F32), Output(F32), Output(F32)],
           vec![&[BA_DIM,1], &[GDN_HVP], &[GDN_HVP], &[GDN_HVP,1], &[GDN_HVP,1]])),
        // 8: gdn_f32s
        recurrent.then(|| mk("gdn_f32s_gaudi2.o", GDN_F32S_PIN, space([48,1,1,1,1], [2,1,1,1,1]), vec![1, 0],
           vec![Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Output(F32), Output(F32), Output(F32)],
           vec![&[64,256,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_DL,GDN_HV,1], &[GDN_HVP,1], &[GDN_HVP,1], &[1], &[GDN_DL,GDN_HV,1], &[64,256,GDN_HV], &[64,256,GDN_HV,1]])),
        // 9: gdn_post
        recurrent.then(|| mk("gdn_postd_gaudi2.o", GDN_POSTD_PIN, space([48,1,1,1,1], [2,1,1,1,1]), vec![1, 0],
           vec![Input(F32), Input(Bf16), Input(F32), Output(Bf16)],
           vec![&[GDN_DL,GDN_HV,1], &[QKVZ_DIM,1], &[GDN_DL], &[GDN_OUT,1]])),
        // 10: attn_prep
        Some(mk(prep, prep_pin, space([prep_steps,1,1,1,1], [2,1,1,1,1]), vec![1, 0, nch, KV_CHUNK],
           vec![Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.qg(),1]), leak_slice(vec![d.kv(),1]), leak_slice(vec![d.kv(),1]), leak_slice(vec![d.head]), leak_slice(vec![d.head]), leak_slice(vec![128, max_ctx]), leak_slice(vec![128, max_ctx]), &[1], leak_slice(vec![d.head, d.queries, nkv_ch]), leak_slice(vec![d.head, KV_CHUNK, nkv_ch]), leak_slice(vec![d.head, KV_CHUNK, nkv_ch])])),
        // 11: attn_softmax
        Some(mk("attn_softmax_chunkx_gaudi2.o", ATTN_SOFTMAX_CHUNKX_PIN, space([d.queries, nkv_ch, 1, 1, 1], [1, nkv_ch, 1, 1, 1]), vec![1, nch, KV_CHUNK, 0, 0, 0],
           vec![Input(F32), Input(I32), Output(Bf16), Output(F32)],
           vec![leak_slice(vec![KV_CHUNK, d.queries, nkv_ch]), &[1], leak_slice(vec![KV_CHUNK, d.queries, nkv_ch]), leak_slice(vec![64, 2, d.queries, nkv_ch])])),
        // 12: attn_combine
        Some(mk(fold, fold_pin, space([d.queries, d.kv_heads, 1, 1, 1], [1, fold_box, 1, 1, 1]), vec![nch],
           vec![Input(F32), Input(F32), Output(F32)],
           vec![leak_slice(vec![d.head, d.queries, nkv_ch]), leak_slice(vec![64, 2, d.queries, nkv_ch]), leak_slice(vec![d.head, d.queries, d.kv_heads])])),
        // 13: attn_post
        Some(mk(post, post_pin, space([post_steps,1,1,1,1], [post_steps.div_ceil(24),1,1,1,1]), vec![1],
           vec![Input(F32), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.head, d.queries, d.kv_heads]), leak_slice(vec![d.qg(), 1]), leak_slice(vec![d.core(), 1])])),
    ]
}

struct Q3LayerSpans {
    is_full: bool,
    w_in: Span,
    w_post: Span,
    w_qkvz: Span,
    w_ba: Span,
    conv_w: Span,
    conv_b: Span,
    a_log: Span,
    dt_bias: Span,
    norm_w: Span,
    w_qg: Span,
    w_k: Span,
    w_v: Span,
    qn_w: Span,
    kn_w: Span,
    w_o: Span,
    w_gate: Span,
    w_up: Span,
    w_down: Span,
    s_bank: [Vec<Span>; 2],
    cs_bank: [Vec<Span>; 2],
    /// The state of a prompt whose rows are not in the staging: a step moves on every lane's own.
    spare: [Vec<Span>; 2],
    k_cache: Vec<Span>,
    v_cache: Vec<Span>,
    /// The state behind each kept position of the lanes, a lane's one after another.
    kept: [Vec<Span>; 2],
}

struct Q3BatchLayout {
    dims: Dims,
    #[cfg(test)]
    base: u64,
    lanes: u32,
    max_ctx: u32,
    kv_bytes: u64,
    state_bytes: u64,
    total_bytes: u64,
    /// Row 0 of each lane's caches: a step writes it over in a lane without output.
    spared: Vec<Span>,
    embed_table: Span,
    w_final: Span,
    w_lm: Span,
    /// The cosine and sine tables each lane reads: the load's own, or, where requests of a load take
    /// either of two forms of positions, one of the lane's.
    ropes: Vec<[Span; 2]>,
    zero_slot: Span,
    layers: Vec<Q3LayerSpans>,
    tok_ids: Span,
    cursors: Vec<Span>,
    x_buf: [Span; 3],
    h_buf: [Span; 3],
    delta_buf: [Span; 2],
    qkvz_buf: Span,
    ba_buf: Span,
    qg_buf: Span,
    k_proj_buf: Span,
    v_proj_buf: Span,
    o_in_buf: Span,
    gate_buf: Span,
    up_buf: Span,
    silu_buf: Span,
    mlp_mid_buf: Span,
    logits_out: Span,
    argmax_out: Span,
    gdn_q: Vec<Span>,
    gdn_k: Vec<Span>,
    gdn_v: Vec<Span>,
    gdn_eg: Vec<Span>,
    gdn_beta: Vec<Span>,
    gdn_y: Vec<Span>,
    gdn_s_ckpt: Vec<Span>,
    gdn_cs_ckpt: Vec<Span>,
    attn_qb: Vec<Span>,
    attn_scores: Vec<Span>,
    attn_probs: Vec<Span>,
    attn_stats: Vec<Span>,
    attn_pv: Vec<Span>,
    attn_out: Vec<Span>,
}

impl Q3BatchLayout {

    /// The lanes' own buffers at `base`, beside the load of `one` in `slab`: its weights are theirs.
    /// `tables`: every lane has rotary tables of its own. `kept`: positions a lane keeps a state of.
    // TODO(rusty-bends-overhaul): every weight a step of the lanes reads is a whole weight of the
    // load, and every row of a rotary table inside its table.
    fn build(d: &Dims, base: u64, capacity: u64, lanes: u32, max_ctx: u32, tables: bool, kept: u64, one: &Layout, slab: Span) -> Result<Self> {
        if !(1..=64).contains(&lanes) || u64::from(max_ctx) != one.context() {
            return Err(format!("{lanes} lanes of {max_ctx} positions on a load of {}", one.context()).into());
        }
        let nch = max_ctx / KV_CHUNK;
        let b = u64::from(lanes);
        let h = u64::from(d.hidden);
        let inter = u64::from(d.inter);
        let v = u64::from(d.vocab);
        let nkv_ch = u64::from(d.kv_heads * nch);
        let rows = 128 * 4 * u64::from(max_ctx);
        let field = |name: &str, bytes: u64| -> Result<Span> {
            let f = one.fields.get(name).ok_or_else(|| format!("the load has no weight {name}"))?;
            let table = name.starts_with("rope_");
            if f.offset + f.bytes > one.weight_bytes || f.bytes < bytes || (!table && f.bytes != bytes) {
                return Err(format!("weight {name} holds {} bytes, a lane reads {bytes}", f.bytes).into());
            }
            Ok(slab.subspan(f.offset, bytes)?)
        };

        struct Alloc {
            ar: Arena,
            base: u64,
            used: u64,
        }
        impl Alloc {
            fn take(&mut self, bytes: u64) -> Result<Span> {
                let sp = self.ar.persistent(bytes, CACHE_LINE)?;
                self.used = self.used.max((sp.address() - self.base) + sp.bytes());
                Ok(sp)
            }
        }
        let mut al = Alloc {
            ar: Arena::hbm(base, capacity)?,
            base,
            used: 0,
        };

        let embed_table = field("embed_table", v * h * 2)?;
        let w_final = field("w_final", h * 2)?;
        let w_lm = field("W_lm", v * h * 2)?;
        let zero_slot = al.take(CACHE_LINE)?.subspan(0, 4)?;
        let empty = zero_slot;

        let mut layers = Vec::with_capacity(d.layers());
        for l in 0..d.layers() {
            let full = d.full[l];
            let weight = |name: &str, bytes: u64| field(&format!("L{l}_{name}"), bytes);
            let w_in = weight("w_in", h * 2)?;
            let w_post = weight("w_post", h * 2)?;
            let (w_qkvz, w_ba, conv_w, conv_b, a_log, dt_bias, norm_w, w_qg, w_k, w_v, qn_w, kn_w) =
                if full {
                    (
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                        weight("W_qg", u64::from(d.qg()) * h * 2)?,
                        weight("W_k", u64::from(d.kv()) * h * 2)?,
                        weight("W_v", u64::from(d.kv()) * h * 2)?,
                        weight("qn_w", u64::from(d.head) * 4)?,
                        weight("kn_w", u64::from(d.head) * 4)?,
                    )
                } else {
                    (
                        weight("W_qkvz", u64::from(QKVZ_DIM) * h * 2)?,
                        weight("W_ba", u64::from(BA_DIM) * h * 2)?,
                        weight("conv_w", u64::from(QKV_DIM) * 4 * 4)?,
                        weight("conv_b", u64::from(QKV_DIM) * 4)?,
                        weight("A_log", u64::from(GDN_HVP) * 4)?,
                        weight("dt_bias", u64::from(GDN_HVP) * 4)?,
                        weight("norm_w", u64::from(GDN_DL) * 4)?,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                    )
                };
            let w_o = weight("W_o", h * u64::from(d.core()) * 2)?;
            let w_gate = weight("W_gate", inter * h * 2)?;
            let w_up = weight("W_up", inter * h * 2)?;
            let w_down = weight("W_down", h * inter * 2)?;
            layers.push(Q3LayerSpans {
                is_full: full,
                w_in,
                w_post,
                w_qkvz,
                w_ba,
                conv_w,
                conv_b,
                a_log,
                dt_bias,
                norm_w,
                w_qg,
                w_k,
                w_v,
                qn_w,
                kn_w,
                w_o,
                w_gate,
                w_up,
                w_down,
                s_bank: [Vec::new(), Vec::new()],
                cs_bank: [Vec::new(), Vec::new()],
                spare: [Vec::new(), Vec::new()],
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                kept: [Vec::new(), Vec::new()],
            });
        }

        // Each kind of a lane one after another, in the order the load holds its layers, so that they
        // move as few transfers.
        let kv0 = al.used;
        let s_bytes = 64u64 * 256 * u64::from(GDN_HV) * 4;
        let cs_bytes = u64::from(QKV_DIM) * 3 * 4;
        let kv_lane_bytes = u64::from(d.head) * u64::from(KV_CHUNK) * nkv_ch * 2;
        let order = |suffix: &str| -> Vec<usize> {
            let mut at: Vec<_> = (0..d.layers()).filter_map(|l| Some((one.fields.get(&staged(l, suffix))?.offset, l))).collect();
            at.sort_unstable();
            at.into_iter().map(|(_, l)| l).collect()
        };
        for _ in 0..lanes {
            for l in order("kcache") {
                layers[l].k_cache.push(al.take(kv_lane_bytes)?);
            }
            for l in order("vcache") {
                layers[l].v_cache.push(al.take(kv_lane_bytes)?);
            }
        }
        let kv_bytes = al.used - kv0;
        let recurrent = order("s.0");
        if recurrent.len() != d.full.iter().filter(|f| !**f).count() {
            return Err("the load holds other recurrences than its checkpoint".into());
        }
        // Two banks and the spare one a lane, then the kept positions.
        for bank in 0..4 {
            for _ in 0..if bank == 3 { b * kept } else { b } {
                for (kind, bytes) in [s_bytes, cs_bytes].into_iter().enumerate() {
                    for &l in &recurrent {
                        let ly = &mut layers[l];
                        let to = match (bank, kind) {
                            (3, _) => &mut ly.kept[kind],
                            (2, _) => &mut ly.spare[kind],
                            (_, 0) => &mut ly.s_bank[bank],
                            _ => &mut ly.cs_bank[bank],
                        };
                        to.push(al.take(bytes)?);
                    }
                }
            }
        }
        let state_bytes = al.used - kv0 - kv_bytes;
        let full = d.full.iter().filter(|f| **f).count() as u64;
        let spared = (0..lanes).map(|_| al.take(2 * full * u64::from(d.kv()) * 2)).collect::<Result<Vec<_>>>()?;
        let mut ropes = Vec::with_capacity(lanes as usize);
        for _ in 0..lanes {
            ropes.push(if tables { [al.take(rows)?, al.take(rows)?] } else { [field("rope_c", rows)?, field("rope_s", rows)?] });
        }

        let tok_ids = al.take(b * 4)?;
        let mut cursors = Vec::with_capacity(lanes as usize);
        for _ in 0..lanes {
            cursors.push(al.take(4)?);
        }
        let x_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let h_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let delta_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?];
        let qkvz_buf = al.take(b * u64::from(QKVZ_DIM) * 2)?;
        let ba_buf = al.take(b * u64::from(BA_DIM) * 2)?;
        let qg_buf = al.take(b * u64::from(d.qg()) * 2)?;
        let k_proj_buf = al.take(b * u64::from(d.kv()) * 2)?;
        let v_proj_buf = al.take(b * u64::from(d.kv()) * 2)?;
        let o_in_buf = al.take(b * u64::from(d.core()) * 2)?;
        let gate_buf = al.take(b * inter * 2)?;
        let up_buf = al.take(b * inter * 2)?;
        let silu_buf = al.take(b * inter * 2)?;
        let mlp_mid_buf = al.take(b * inter * 2)?;
        let logits_out = al.take(b * v * 2)?;
        let argmax_out = al.take(b * 4)?;

        let mut take_vec = |bytes: u64| -> Result<Vec<Span>> {
            let mut v = Vec::with_capacity(lanes as usize);
            for _ in 0..lanes {
                v.push(al.take(bytes)?);
            }
            Ok(v)
        };
        let gdn_q = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_k = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_v = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_eg = take_vec(u64::from(GDN_HVP) * 4)?;
        let gdn_beta = take_vec(u64::from(GDN_HVP) * 4)?;
        let gdn_y = take_vec(u64::from(GDN_DL * GDN_HV) * 4)?;
        let gdn_s_ckpt = take_vec(s_bytes)?;
        let gdn_cs_ckpt = take_vec(cs_bytes)?;
        let attn_qb = take_vec(u64::from(d.head * d.queries) * nkv_ch * 2)?;
        let attn_scores = take_vec(u64::from(KV_CHUNK * d.queries) * nkv_ch * 4)?;
        let attn_probs = take_vec(u64::from(KV_CHUNK * d.queries) * nkv_ch * 2)?;
        let attn_stats = take_vec(64 * 2 * u64::from(d.queries) * nkv_ch * 4)?;
        let attn_pv = take_vec(u64::from(d.head * d.queries) * nkv_ch * 4)?;
        let attn_out = take_vec(u64::from(d.head * d.queries * d.kv_heads) * 4)?;

        Ok(Self {
            dims: d.clone(),
            #[cfg(test)]
            base,
            lanes,
            max_ctx,
            kv_bytes,
            state_bytes,
            total_bytes: al.used,
            spared,
            embed_table,
            w_final,
            w_lm,
            ropes,
            zero_slot,
            layers,
            tok_ids,
            cursors,
            x_buf,
            h_buf,
            delta_buf,
            qkvz_buf,
            ba_buf,
            qg_buf,
            k_proj_buf,
            v_proj_buf,
            o_in_buf,
            gate_buf,
            up_buf,
            silu_buf,
            mlp_mid_buf,
            logits_out,
            argmax_out,
            gdn_q,
            gdn_k,
            gdn_v,
            gdn_eg,
            gdn_beta,
            gdn_y,
            gdn_s_ckpt,
            gdn_cs_ckpt,
            attn_qb,
            attn_scores,
            attn_probs,
            attn_stats,
            attn_pv,
            attn_out,
        })
    }
}

/// A field of the one-lane layout the lanes copy: a K/V cache (`kcache`, `vcache`), or a bank of a
/// recurrence (`s.0`, `s.1`, `cs.0`, `cs.1`).
fn staged(layer: usize, suffix: &str) -> String {
    if suffix.ends_with("cache") { format!("L{layer}_{suffix}") } else { format!("#L{layer}.{suffix}") }
}

/// The form a landing copy has among those of a recurrent state: after the two parked ones, out of
/// the staging's bank `from` into the bank `to` the next step of the lanes reads.
fn landing(from: bool, to: usize) -> usize {
    2 + 2 * usize::from(from) + (to & 1)
}

impl Q3BatchLayout {
    /// What moves between the load's own caches in `slab` and lane `lane`'s in `own`.
    // TODO(rusty-bends-overhaul): the chunks hold every row of the lane's caches once, and a state
    // moves between a bank of the staging and the lane's spare or the bank its next step reads.
    fn stage_pairs(&self, one: &Layout, slab: Span, own: Span, lane: usize) -> Result<StagePairs> {
        let field = |l: usize, suffix: &str| -> Result<Span> {
            let f = one.fields.get(&staged(l, suffix)).ok_or("a staged buffer is not in the load")?;
            Ok(slab.subspan(f.offset, f.bytes)?)
        };
        let row = u64::from(self.dims.kv()) * 2;
        let (all, chunk) = (u64::from(self.max_ctx), chunk_rows(one));
        let mut order: Vec<usize> = (0..self.layers.len()).collect();
        order.sort_by_key(|&l| if self.layers[l].is_full { self.layers[l].k_cache[lane] } else { self.layers[l].s_bank[0][lane] }.address());
        let (full, recurrent): (Vec<usize>, Vec<usize>) = order.into_iter().partition(|&l| self.layers[l].is_full);
        let mut out = StagePairs { within: Some([slab, own]), ..StagePairs::default() };
        for c in 0..all.div_ceil(chunk) {
            let (at, n) = (c * chunk * row, chunk.min(all - c * chunk) * row);
            let mut pairs = Vec::with_capacity(2 * full.len());
            for (suffix, cache) in [("kcache", 0), ("vcache", 1)] {
                for &l in &full {
                    let own = if cache == 0 { &self.layers[l].k_cache } else { &self.layers[l].v_cache }[lane];
                    pairs.push((field(l, suffix)?.subspan(at, n)?, own.subspan(at, n)?));
                }
            }
            out.chunks.push(pairs);
        }
        // Row 0 is a run of each head's first page.
        let head = u64::from(self.dims.head) * 2;
        let mut at = 0;
        for suffix in ["kcache", "vcache"] {
            // (the same head of evenly spaced caches moves as one transfer)
            for h in 0..u64::from(self.dims.kv_heads) {
                for &l in &full {
                    out.spared.push((field(l, suffix)?.subspan(h * u64::from(KV_CHUNK) * head, head)?, self.spared[lane].subspan(at, head)?));
                    at += head;
                }
            }
        }
        if !recurrent.is_empty() {
            let state = |from: usize, to: &dyn Fn(&Q3LayerSpans, usize) -> Span| -> Result<Vec<(Span, Span)>> {
                let mut pairs = Vec::with_capacity(2 * recurrent.len());
                for (kind, name) in ["s", "cs"].into_iter().enumerate() {
                    for &l in &recurrent {
                        // (behind the rows a prompt tile hands on, the load's field has room for the
                        // checkpoints of a verify step)
                        let own = to(&self.layers[l], kind);
                        pairs.push((field(l, &format!("{name}.{from}"))?.subspan(0, own.bytes())?, own));
                    }
                }
                Ok(pairs)
            };
            let bank = |to: usize| move |ly: &Q3LayerSpans, kind: usize| if kind == 0 { ly.s_bank[to][lane] } else { ly.cs_bank[to][lane] };
            for from in 0..2 {
                let parked = state(from, &|ly, kind| ly.spare[kind][lane])?;
                out.save.push(parked.clone());
                out.load.push(parked);
            }
            for from in 0..2 {
                for to in 0..2 {
                    debug_assert_eq!(out.save.len(), landing(from == 1, to));
                    out.save.push(state(from, &bank(to))?);
                }
            }
        }
        Ok(out)
    }

    /// The staging's state in bank 0, where a kept position has it, and the place of each.
    // TODO(rusty-bends-overhaul): the places are disjoint, and each holds the state of every
    // recurrence once.
    fn kept_pairs(&self, one: &Layout, slab: Span) -> Result<Vec<Vec<(Span, Span)>>> {
        let mut order: Vec<usize> = (0..self.layers.len()).filter(|&l| !self.layers[l].kept[0].is_empty()).collect();
        order.sort_by_key(|&l| self.layers[l].kept[0][0].address());
        let slots = order.first().map_or(0, |&l| self.layers[l].kept[0].len());
        (0..slots)
            .map(|slot| {
                let mut pairs = Vec::with_capacity(2 * order.len());
                for (kind, name) in ["s.0", "cs.0"].into_iter().enumerate() {
                    for &l in &order {
                        let f = one.fields.get(&staged(l, name)).ok_or("a staged buffer is not in the load")?;
                        let place = self.layers[l].kept[kind][slot];
                        pairs.push((slab.subspan(f.offset, place.bytes())?, place));
                    }
                }
                Ok(pairs)
            })
            .collect()
    }
}

/// Positions a lane keeps between requests where each has a state (as one lane does), if there is
/// room for them.
pub(super) const KEPT: u64 = super::reuse::slots(true);

/// The rows of a chunk of the staged caches: a group of pages of the load's paged attention, or its
/// one page.
fn chunk_rows(one: &Layout) -> u64 {
    one.kv_rows().min(super::step::pages::GROUP_ROWS)
}

/// Where a load is placed to plan its lanes without a card.
const PLAN_BASE: u64 = 0x1001_6000_8000_0000;
/// The end of the addresses a load can have, 1 TiB.
const PLAN_END: u64 = 0x1001_6100_0000_0000;

/// The lanes of a load, beside its weights, caches and prompt programs.
#[derive(Clone)]
pub(super) struct Plan {
    dims: Dims,
    lanes: u32,
    max_ctx: u32,
    tables: bool,
    /// Positions a lane keeps.
    kept: u64,
    /// The page counts their attention has programs for: the whole context and the first of the
    /// shorter ones ([`page_counts`]).
    views: Vec<u32>,
    /// HBM of the K/V caches, the recurrent states and the workspace of the steps (with the lanes'
    /// rotary tables).
    pub bytes: [u64; 3],
    pub commands: CommandFootprint,
}

impl Plan {
    /// The lanes `cfg` asks for beside the load `one` of the same context (`None`: it has one), and
    /// the same plan with fewer shorter views of the attention, down to none.
    pub(super) fn of(cfg: &EngineConfig, model: &ModelSpec, one: &Layout) -> Result<Vec<Self>> {
        if cfg.lanes <= 1 {
            return Ok(vec![]);
        }
        if one.kv8() || one.fp8 || !one.seed {
            return Err("several lanes run BF16 weights and BF16 K/V without a drafter".into());
        }
        let dims = Dims::of(model)?;
        let (lanes, max_ctx) = (u32::try_from(cfg.lanes)?, u32::try_from(cfg.max_ctx)?);
        let tables = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?.two_forms(cfg.max_ctx);
        let slab = Arena::hbm(PLAN_BASE, one.bytes)?.backing();
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let kept = cfg.prefix_slots.min(KEPT);
        let layout = Q3BatchLayout::build(&dims, base, PLAN_END.saturating_sub(base), lanes, max_ctx, tables, kept, one, slab)
            .map_err(|e| format!("they take more than 1 TiB of HBM ({e})"))?;
        let total = layout.total_bytes.next_multiple_of(4096);
        let bytes = [layout.kv_bytes, layout.state_bytes, total - layout.kv_bytes - layout.state_bytes];
        let own = Arena::hbm(base, total)?.backing();
        let kept_copies = layout.kept_pairs(one, slab)?.iter().map(|p| copy_pages(p, Some([slab, own]))).sum::<Result<usize>>()?;
        let copies = lanes as usize * layout.stage_pairs(one, slab, own, 0)?.pages()? + 2 * kept_copies;
        let mut texts = Texts::new();
        texts.unread = true;
        let counts = page_counts(max_ctx / KV_CHUNK);
        let paged = load_kernels(&mut texts, &dims, lanes, max_ctx, &counts, Path::new(""))?;
        let layer = |full: bool, parity: usize, slots: &[usize; 14], pages: u32| -> Result<usize> {
            // (the layers of a kind have the same calls)
            let Some(l) = dims.full.iter().position(|f| *f == full) else { return Ok(0) };
            let groups = layer_calls(&layout, &texts.programs, l, parity, slots, pages)?;
            Ok(dims.full.iter().filter(|f| **f == full).count() * command_pages(split(&groups).iter().flatten().copied()))
        };
        // the embedding, the readout and the recurrent layers of both parities
        let ends = 4 * 3 + bf16_gemm(lanes, dims.hidden, dims.vocab, layout.h_buf[0], layout.w_lm, layout.logits_out).map(|op| tiles(&op))?;
        let fixed = ends + layer(false, 0, &paged[0], 0)? + layer(false, 1, &paged[0], 0)?;
        let views: Vec<usize> = counts.iter().zip(&paged).map(|(&pages, slots)| layer(true, 0, slots, pages)).collect::<Result<_>>()?;
        let (whole, shorter) = views.split_last().ok_or("a lane without a page")?;
        let texts: std::collections::BTreeSet<_> = texts.programs.iter().map(|p| p.spec.text_sha384).collect();
        Ok((0..counts.len())
            .rev()
            .map(|n| Self {
                dims: dims.clone(),
                lanes,
                max_ctx,
                tables,
                kept,
                views: counts[..n].iter().chain(counts.last()).copied().collect(),
                bytes,
                commands: CommandFootprint {
                    command_pages: copies + (fixed + whole + shorter[..n].iter().sum::<usize>()).div_ceil(SHARE),
                    kernel_windows: texts.len(),
                },
            })
            .collect())
    }

    pub(super) fn total(&self) -> u64 {
        self.bytes.iter().sum()
    }

    /// Loads the kernels of the lanes' steps beside the load's own.
    pub(super) fn kernels(&self, texts: &mut Texts, dir: &Path) -> Result<Vec<[usize; 14]>> {
        load_kernels(texts, &self.dims, self.lanes, self.max_ctx, &self.views, dir)
    }
}

/// The calls whose command pages one page holds. The card took a 15th to a 24th of the pages
/// [`command_pages`] counts (4 lanes of the 27B at 16,384 positions, 4 of the 8B at 4,096 and 2 at
/// 40,960). A load whose programs take more than is billed fails with the pages it lacked.
const SHARE: usize = 12;

/// The command pages of `calls` if no two of them shared one: a page per tile of a product, two for a
/// kernel, and one for the waits of each.
fn command_pages<'a>(calls: impl Iterator<Item = &'a Work>) -> usize {
    calls.map(|w| match w {
        Work::Product(op, _) => tiles(op) + 1,
        Work::Kernel(..) => 3,
    }).sum()
}

fn tiles(op: &Operation) -> usize {
    match op {
        Operation::Gemm(g) => g.tile_count() as usize,
        Operation::Fp32(g) => g.tile_count() as usize,
        _ => 1,
    }
}

/// The prepared lanes of a load.
pub(super) struct Lanes {
    hbm: ResidentBuffer,
    layout: Q3BatchLayout,
    embed: PreparedDag,
    /// The programs of the recurrent layers, of either parity (none of a layer with attention).
    layers: Vec<[Vec<PreparedDag>; 2]>,
    /// The programs of the layers with attention over the first pages of every lane, with the
    /// number of pages, ascending.
    views: Vec<(u32, Vec<Vec<PreparedDag>>)>,
    readout: PreparedDag,
    stage: LaneStage,
    kept: Kept,
}

impl Lanes {
    /// Prepares the programs of `plan` beside the load `one` in `slab`. `slots`: what
    /// [`Plan::kernels`] loaded.
    pub(super) fn prepare(
        plan: &Plan,
        session: &mut DagSession,
        bound: &super::abi::Bound<'_>,
        slots: &[[usize; 14]],
        one: &Layout,
        slab: Span,
    ) -> Result<Self> {
        let (d, kernels) = (&plan.dims, bound.programs);
        let before = session.free_command_pages();
        let hbm = session.alloc_hbm_aligned(plan.total(), 4096)?;
        let layout = Q3BatchLayout::build(d, hbm.address(), hbm.bytes(), plan.lanes, plan.max_ctx, plan.tables, plan.kept, one, slab)?;
        let first = slots.first().ok_or("lanes without kernels")?;
        let launch = |b: &g2cf_exec::runtime::dag::DagBinder<'_>, at: usize, spans: &[Span], after: Vec<usize>| -> Result<Node> {
            Ok(Node { op: Operation::Tpc(bound.launch(b, first[at], &kernels[first[at]].args(spans)?)?), after })
        };
        let embed = session
            .prepare(|b| {
                Ok(vec![
                    launch(b, 0, &[layout.embed_table, layout.tok_ids, layout.x_buf[0]], vec![])?,
                    launch(b, 1, &[layout.x_buf[0], layout.layers[0].w_in, layout.h_buf[0]], vec![0])?,
                ])
            })
            .map_err(|e| format!("lane embedding: {e}"))?;
        let mut build = |l: usize, parity: usize, slots: &[usize; 14], pages: u32| -> Result<Vec<PreparedDag>> {
            direct_load::check_stop()?;
            programs(session, bound, &layer_calls(&layout, kernels, l, parity, slots, pages)?)
                .map_err(|e| format!("lane layer {l} parity {parity} over {pages} pages: {e}").into())
        };
        let mut layers = Vec::with_capacity(d.layers());
        for (l, full) in d.full.iter().enumerate() {
            layers.push(if *full { [vec![], vec![]] } else { [build(l, 0, first, 0)?, build(l, 1, first, 0)?] });
        }
        let mut views = Vec::new();
        for (&pages, slots) in plan.views.iter().zip(slots) {
            let of = |(l, full): (usize, &bool)| if *full { build(l, 0, slots, pages) } else { Ok(vec![]) };
            views.push((pages, d.full.iter().enumerate().map(of).collect::<Result<Vec<_>>>()?));
        }
        let readout = session
            .prepare(|b| {
                let head = bf16_gemm(layout.lanes, d.hidden, d.vocab, layout.h_buf[d.layers() & 1], layout.w_lm, layout.logits_out)?;
                Ok(vec![Node { op: head, after: vec![] }, launch(b, 5, &[layout.logits_out, layout.argmax_out], vec![0])?])
            })
            .map_err(|e| format!("lane readout: {e}"))?;
        let steps = before - session.free_command_pages();
        let own = hbm.span();
        let stage = LaneStage::prepare(session, plan.lanes as usize, chunk_rows(one) as usize, |lane| layout.stage_pairs(one, slab, own, lane), &layout.kept_pairs(one, slab)?)?;
        let recurrence: u64 = layout.layers.iter().filter(|l| !l.is_full).map(|l| l.spare[0][0].bytes() + l.spare[1][0].bytes()).sum();
        let kept = Kept::of(super::reuse::kept_rows(one.tall()) as u64, plan.kept, recurrence);
        eprintln!(
            "[q3-batch] {} lanes of {} positions beside the prompt programs: {:.2} GiB of K/V, {} kept prompt positions a lane ({:.2} GiB each), attention over {:?} pages, {} command pages of {} billed ({steps} of the steps)",
            plan.lanes,
            plan.max_ctx,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            kept.slots,
            kept.state as f64 / (1u64 << 30) as f64,
            plan.views,
            before - session.free_command_pages(),
            plan.commands.command_pages,
        );
        Ok(Self { hbm, layout, embed, layers, views, readout, stage, kept })
    }
}

/// A lane's request: where its prompt stands and the form of its positions.
#[derive(Clone, Copy, Default)]
struct Reading {
    /// The bank of the load's recurrent state its next tile reads.
    odd: bool,
    positions: Positions,
    /// The rows of the rotary tables its launches read.
    need: u64,
    /// Where the load left the normed row of the last token read.
    row: u64,
    /// The state behind the last tile is one every prompt that starts like this one reaches there.
    whole: bool,
}

struct Engine<'r, 'a> {
    runner: &'r mut Runner<'a>,
    lanes: Lanes,
    model: &'r ModelSpec,
    rope: &'r RopePlan,
    eos: Vec<u32>,
    views: LaneViews,
    /// The bank the next step of the lanes reads.
    parity: usize,
    reading: Vec<Reading>,
    /// What each lane's own rotary tables hold (none: the lanes read the load's).
    tables: Vec<RopeRows>,
}

/// The open lanes of a load, as its worker and the batch command serve them.
pub(super) struct Server<'r, 'a> {
    engine: Engine<'r, 'a>,
    lanes: LaneLoop,
    ledger: [u64; 5],
}

impl<'r, 'a> Server<'r, 'a> {
    /// `runner`: the loaded target, its weights uploaded.
    pub(super) fn new(runner: &'r mut Runner<'a>, lanes: Lanes, model: &'r ModelSpec, rope: &'r RopePlan, ledger: [u64; 5]) -> Result<Self> {
        let n = lanes.layout.lanes;
        let own = lanes.layout.ropes[0][0].address() >= lanes.hbm.address();
        let mut engine = Engine {
            runner,
            model,
            rope,
            eos: model.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect(),
            views: LaneViews::new(n),
            parity: 0,
            reading: vec![Reading::default(); n as usize],
            tables: vec![],
            lanes,
        };
        engine.upload(engine.lanes.layout.zero_slot, &[0; 4])?;
        // An idle lane moves on whatever its state holds.
        for l in 0..engine.lanes.layout.layers.len() {
            for lane in 0..n as usize {
                let ly = &engine.lanes.layout.layers[l];
                let banks: Vec<Span> = [&ly.s_bank[0], &ly.cs_bank[0]].into_iter().filter_map(|b| b.get(lane).copied()).collect();
                for span in banks {
                    direct_load::check_stop()?;
                    engine.upload(span, &vec![0; span.bytes() as usize])?;
                }
            }
        }
        if own {
            let rows = engine.lanes.layout.max_ctx;
            for lane in 0..n as usize {
                engine.positions(lane, Positions::Native, 0..rows as usize)?;
            }
            engine.tables = vec![RopeRows::loaded(rows.into()); n as usize];
        }
        let lanes = LaneLoop::new(&engine);
        Ok(Self { engine, lanes, ledger })
    }
}

impl LaneServer for Server<'_, '_> {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.lanes.prefix_stats()
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
        self.lanes.step(&mut self.engine, admits, cancels, host).map_err(|e| e.to_string())
    }
}

impl Engine<'_, '_> {
    fn upload(&mut self, to: Span, bytes: &[u8]) -> Result<()> {
        self.runner.lease.before_program()?;
        let hbm = self.lanes.hbm;
        Ok(self.runner.s.upload_range(hbm, to.address() - hbm.address(), bytes)?)
    }

    fn download(&mut self, from: Span) -> Result<Vec<u8>> {
        let hbm = self.lanes.hbm;
        self.runner.s.audit_sobs()?;
        Ok(self.runner.s.download_range(hbm, from.address() - hbm.address(), from.bytes())?)
    }

    /// Writes `rows` of lane `lane`'s own rotary tables.
    fn positions(&mut self, lane: usize, form: Positions, rows: std::ops::Range<usize>) -> Result<()> {
        let hbm = self.lanes.hbm;
        let at = self.lanes.layout.ropes[lane].map(|t| t.address() - hbm.address());
        let tables = runtime::Tables { buffer: hbm, at, limit: self.lanes.layout.max_ctx.into() };
        Ok(tables.write(self.runner.s, self.runner.lease, self.model, self.rope.rope(form), None, None, rows)?)
    }
}

impl LaneEngine for Engine<'_, '_> {
    fn lanes(&self) -> usize {
        self.lanes.layout.lanes as usize
    }

    fn max_ctx(&self) -> usize {
        self.lanes.layout.max_ctx as usize
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn method(&self) -> &'static str {
        "q3-direct-batch"
    }

    fn vocab(&self) -> [usize; 2] {
        [self.lanes.layout.dims.vocab as usize; 2]
    }

    fn draw_at(&self, row: usize) -> usize {
        row + 1
    }

    fn tile_rows(&self) -> Option<usize> {
        Some(self.runner.layout.prompt_rows.min(if self.runner.layout.tall() { 512 } else { 256 }) as usize)
    }

    fn tiled_rows(&self, len: usize) -> usize {
        len
    }

    /// A request runs in the positions, and up to the end of the context, that one lane gives it.
    // TODO(rusty-bends-overhaul): a lane's steps read rows of its own request's form alone.
    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        let prompt = request.prompt.len() as u64;
        let (form, ctx) = self.rope.choose(prompt, request.params.max_new, self.lanes.layout.max_ctx.into());
        let budget = crate::core::budget::SequenceBudget::admit(prompt, Some(request.params.max_new), ctx);
        request.params.max_new = budget.map_or(ctx.saturating_sub(prompt).min(request.params.max_new), |b| b.max_new()).max(1);
        let need = runtime::rope_need(prompt, request.params.max_new, &[]).min(self.lanes.layout.max_ctx.into());
        self.reading[lane] = Reading { positions: form, need, ..Reading::default() };
        if let Some(mut held) = self.tables.get(lane).cloned() {
            held.update(form, None, need as usize, |r| self.positions(lane, form, r).map_err(|e| e.to_string()))?;
            self.tables[lane] = held;
        }
        Ok(())
    }

    /// Reads the tile one lane would read next.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
        self.runner.lease.before_program()?;
        let at = self.reading[lane];
        let fresh = self.lanes.stage.stage(self.runner.s, lane, base, usize::from(at.odd))?;
        self.runner.install_positions(self.model, self.rope, at.positions, None, None, at.need)?;
        if fresh {
            self.runner.reset()?;
        }
        let read = self.runner.read_tile(prompt, base, at.odd, stride)?;
        self.lanes.stage.read(lane, read.end, usize::from(read.odd))?;
        self.reading[lane] = Reading { odd: read.odd, row: read.row, whole: read.whole, ..at };
        Ok(read.end)
    }

    fn kept(&self) -> Option<Kept> {
        Some(self.lanes.kept)
    }

    fn marks(&self, lane: usize) -> Vec<ImageId> {
        positions_id(self.reading[lane].positions).into_iter().collect()
    }

    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        // (nothing is cleared: the state another lane left there goes back to it first, and all that
        // the next tile reads comes in)
        self.runner.lease.before_program()?;
        self.lanes.stage.resume(self.runner.s, lane, from, rows, slot)?;
        self.views.cached(self.runner.live, lane, rows);
        Ok(())
    }

    fn state_is_whole(&self, lane: usize) -> bool {
        self.reading[lane].whole
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.runner.lease.before_program()?;
        self.lanes.stage.keep(self.runner.s, slot)
    }

    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.runner.lease.before_program()?;
        self.lanes.stage.stopped(self.runner.s, lane)
    }

    /// Lands the prompt in the lane's own caches, its state in the bank the next step reads, and
    /// computes the logits of its last row.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        self.runner.lease.before_program()?;
        let Reading { odd, row, .. } = self.reading[lane];
        self.lanes.stage.done(self.runner.s, lane, rows, landing(odd, self.parity))?;
        let bytes = self.runner.layout.hidden_row();
        let last = self.runner.s.download_range(self.runner.slab, row, bytes)?;
        let to = self.lanes.layout.h_buf[self.lanes.layout.dims.layers() & 1].subspan(lane as u64 * bytes, bytes)?;
        self.upload(to, &last)?;
        self.runner.s.run_streamed(&self.lanes.readout)?;
        Ok(())
    }

    fn prompt_dropped(&mut self, lane: usize) {
        self.lanes.stage.dropped(lane);
    }

    /// A lane without output writes row 0, which keeps the pages in view few: the staging puts that
    /// row back when it takes the lane's rows.
    // TODO(rusty-bends-overhaul): the row a lane without output writes is read by nobody before it
    // is put back.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        let b = self.lanes.layout.lanes as usize;
        if [tok_ids.len(), cursors.len(), parked.len()] != [b; 3] {
            return Err("a step of other lanes".into());
        }
        let at: Vec<i32> = cursors.iter().map(|&row| row.max(0)).collect();
        let ids: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.upload(self.lanes.layout.tok_ids, &ids)?;
        for (lane, row) in at.iter().enumerate() {
            self.upload(self.lanes.layout.cursors[lane], &row.to_le_bytes())?;
        }
        let s = &mut *self.runner.s;
        s.run_streamed(&self.lanes.embed)?;
        let view = view_of(self.lanes.views.iter().map(|v| v.0), &at).ok_or("a lane past its context")?;
        for (l, full) in self.lanes.layout.dims.full.iter().enumerate() {
            let programs = if *full { &self.lanes.views[view].1[l] } else { &self.lanes.layers[l][self.parity] };
            for dag in programs {
                s.run_streamed(dag)?;
            }
        }
        self.parity ^= 1;
        if need_logits {
            s.run_streamed(&self.lanes.readout)?;
        }
        Ok(())
    }

    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let raw = self.download(self.lanes.layout.argmax_out)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        self.download(self.lanes.layout.logits_out)
    }

    fn lane_admitted(&mut self, lane: usize, prompt_len: usize) {
        self.views.admit(self.runner.live, lane, prompt_len);
    }

    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: std::time::Duration) {
        self.views.advanced(self.runner.live, lane, pos, elapsed);
    }

    fn lane_retired(&mut self, lane: usize) {
        self.views.retire(lane);
    }

    fn lanes_stepped(&mut self) {
        self.views.completed(self.runner.live);
    }

    fn lanes_cleared(&mut self) {
        self.views.clear(self.runner.live);
    }
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    crate::signals::run_direct_command(|| run_guarded(args))
}

fn run_guarded(args: &[String]) -> std::result::Result<(), String> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut lanes: u32 = 16;
    let mut max_ctx: u32 = 4096;
    let mut max_new: u64 = 128;
    let mut temperature: f32 = 0.0;
    let mut top_k: u64 = 0;
    let mut top_p: f32 = 1.0;
    let mut seed: u64 = 42;
    let mut stop_on_eos = true;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> std::result::Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--model" => model_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--h6" => h6_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--prompts" => prompts_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" => out_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--lanes" | "--parallel" => lanes = next(&mut i, a)?.parse().map_err(|e| format!("bad lanes: {e}"))?,
            "--max-ctx" => max_ctx = next(&mut i, a)?.parse().map_err(|e| format!("bad max-ctx: {e}"))?,
            "--max-new" => max_new = next(&mut i, a)?.parse().map_err(|e| format!("bad max-new: {e}"))?,
            "--temperature" => temperature = next(&mut i, a)?.parse().map_err(|e| format!("bad temperature: {e}"))?,
            "--top-k" => top_k = next(&mut i, a)?.parse().map_err(|e| format!("bad top-k: {e}"))?,
            "--top-p" => top_p = next(&mut i, a)?.parse().map_err(|e| format!("bad top-p: {e}"))?,
            "--seed" => seed = next(&mut i, a)?.parse().map_err(|e| format!("bad seed: {e}"))?,
            "--no-eos" => stop_on_eos = false,
            flag if flag.starts_with("--dfusion-") => df_args.set(flag, next(&mut i, flag)?)?,
            _ => return Err(format!("unknown --q3-direct-batch option: {a}")),
        }
        i += 1;
    }
    let model_dir = model_dir.ok_or("--q3-direct-batch requires --model <dir>")?;
    let kernels_dir = kernels_dir.ok_or("--q3-direct-batch requires --kernels <dir>")?;
    let h6_path = h6_path.ok_or("--q3-direct-batch requires --h6 <path>")?;

    let d = Dims::of(&crate::engine::model_spec(&model_dir)?)?;
    let mut reqs: Vec<(String, Vec<i32>, u64)> = Vec::new();
    if let Some(ref p) = prompts_path {
        let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            reqs.push(crate::engine::direct_owner::command::prompt(
                &line, idx, max_new, d.vocab as u64, u64::from(max_ctx), None,
            )?);
        }
    } else {
        for r in 0..lanes as usize {
            reqs.push((format!("bench_{r}"), vec![785, 6722, 315, 9625, 374], max_new));
        }
    }

    let mut cfg = EngineConfig::new(model_dir, kernels_dir);
    cfg.max_ctx = u64::from(max_ctx);
    cfg.lanes = u64::from(lanes);
    let teacher = BatchTeacher::open(df_args, &cfg, None)?;
    let mut reqs = Some(reqs);
    super::engine::serve_lanes(&cfg, &h6_path, None, &mut |srv| {
        let reqs = reqs.take().ok_or("the lanes are served once")?;
        let mut replies = crate::engine::direct_owner::command::Replies::new(
            lanes as usize, teacher.as_ref(), out_path.as_deref(),
        )?;
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let b = lanes as usize;
        let mut queue = reqs.into_iter().enumerate();
        let mut completed = 0usize;
        let mut total_prompt = 0u64;
        let mut total_gen = 0u64;
        let mut steps = 0u64;
        let t0 = Instant::now();

        loop {
            if crate::signals::term_requested() {
                return Err("stop requested during Direct batch".into());
            }
            let mut admits = Vec::new();
            for lane in 0..b {
                if replies.vacant(lane) {
                    if let Some((idx, (id, prompt, mn))) = queue.next() {
                        let params = GenParams {
                            max_new: mn, temperature, top_k, top_p, stop_on_eos,
                            seed: seed ^ ((idx as u64) << 16),
                            ..GenParams::default()
                        };
                        replies.assign(lane, id, &prompt)?;
                        admits.push(BatchLaneAdmit { lane, prompt, params });
                    }
                }
            }
            if replies.empty() {
                break;
            }
            let res = srv.step_lanes(admits, &[], HostRows::default())?;
            steps += 1;
            for (lane, rep) in res.dones {
                replies.complete(lane, &rep)?;
                completed += 1;
                total_prompt += rep.prompt_tokens as u64;
                total_gen += rep.generated_tokens.len() as u64;
            }
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_tps = total_gen as f64 / (wall_ms / 1000.0).max(1e-6);
        let tot_tps = (total_prompt + total_gen) as f64 / (wall_ms / 1000.0).max(1e-6);
        eprintln!(
            "[q3-batch] DONE: completed={completed} steps={steps} ({:.2} ms/step) prompt_tok={total_prompt} gen_tok={total_gen} wall={wall_ms:.1}ms gen_tps={gen_tps:.1} tok/s total_tps={tot_tps:.1} tok/s",
            wall_ms / steps.max(1) as f64
        );
        drop(foreground);
        if let Some(t) = &teacher {
            t.finish_steps(|first| {
                let admits = first.into_iter()
                    .map(|(prompt, params)| BatchLaneAdmit { lane: 0, prompt, params })
                    .collect();
                srv.step_lanes(admits, &[], HostRows::default()).map(|s| s.dones)
            })?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::direct::{engine::{lanes_config, Proposals}, runtime, tests::{model, model_8b}};

    fn config(lanes: u32, ctx: u32) -> EngineConfig {
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        (cfg.lanes, cfg.max_ctx, cfg.direct_tall) = (lanes.into(), ctx.into(), Some(false));
        cfg
    }

    /// The one-lane load of `ctx` positions that lanes share, with its slab.
    fn shared(spec: &ModelSpec, ctx: u32) -> (Layout, Span) {
        let one = Proposals::Plain.layout_observed(spec, ctx.into(), false, false, false).unwrap().1;
        let slab = Arena::hbm(PLAN_BASE, one.bytes).unwrap().backing();
        (one, slab)
    }

    fn built(spec: &ModelSpec, lanes: u32, ctx: u32, tables: bool) -> (Q3BatchLayout, Layout, Span) {
        let (one, slab) = shared(spec, ctx);
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let l = Q3BatchLayout::build(&Dims::of(spec).unwrap(), base, PLAN_END - base, lanes, ctx, tables, KEPT, &one, slab).unwrap();
        (l, one, slab)
    }

    #[test]
    fn q3_batch_gemm_shapes_build_cleanly() {
        for spec in [model(false).0, model_8b().0] {
            let d = &Dims::of(&spec).unwrap();
            for b in [1u32, 8, 16, 32, 64] {
                let l = built(&spec, b, 4096, false).0;
                let (first, attn) = (&l.layers[0], &l.layers[3]);
                if d.full.contains(&false) {
                    bf16_gemm(b, d.hidden, QKVZ_DIM, l.h_buf[0], first.w_qkvz, l.qkvz_buf).unwrap();
                    bf16_gemm(b, d.hidden, BA_DIM, l.h_buf[0], first.w_ba, l.ba_buf).unwrap();
                }
                bf16_gemm(b, d.hidden, d.qg(), l.h_buf[0], attn.w_qg, l.qg_buf).unwrap();
                bf16_gemm(b, d.hidden, d.kv(), l.h_buf[0], attn.w_k, l.k_proj_buf).unwrap();
                bf16_gemm(b, d.core(), d.hidden, l.o_in_buf, first.w_o, l.delta_buf[0]).unwrap();
                bf16_gemm(b, d.hidden, d.inter, l.h_buf[0], first.w_gate, l.gate_buf).unwrap();
                bf16_gemm(b, d.inter, d.hidden, l.mlp_mid_buf, first.w_down, l.delta_buf[0]).unwrap();
                bf16_gemm(b, d.hidden, d.vocab, l.h_buf[0], l.w_lm, l.logits_out).unwrap();
            }
        }
    }

    /// The sizes the 27B's lanes were written with, and the kernels of both models: those of the
    /// 8B carry the contracts its one-lane programs launch.
    #[test]
    fn the_lanes_take_their_sizes_from_the_checkpoint() {
        let d = Dims::of(&model(false).0).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers()), (5120, 17_408, 248_320, 64));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (1024, GDN_OUT, 12_288, 256, 6));
        assert!(d.plus1 && d.gated && d.eps == 1e-6f32.to_bits() );
        assert!((0..64).all(|l| d.full[l] == ((l + 1) % 4 == 0)));
        assert!(q3_batch_programs(&d, 16, 8192, 2).iter().all(Option::is_some));
        let embeds = ModelSpec { is_embedding: true, ..model_8b().0 };
        assert!(Dims::of(&embeds).unwrap_err().contains("no lanes"));
        let d = Dims::of(&model_8b().0).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers()), (4096, 12_288, 151_936, 36));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (1024, 4096, 4096, 128, 4));
        assert!(!d.plus1 && !d.gated && d.full.iter().all(|f| *f));
        for (lanes, ctx, nch) in [(1, 4096, 1), (16, 8192, 2), (64, 40_960, 10), (64, 40_960, 4), (2, 131_072, 32), (2, 131_072, 16)] {
            let programs = q3_batch_programs(&d, lanes, ctx, nch);
            assert!(programs[6..10].iter().all(Option::is_none) && programs.iter().flatten().count() == 10);
            for p in programs.iter().flatten() {
                let s = &p.sig.space;
                let boxes: u32 = (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
                assert!((1..=24).contains(&boxes), "{} at {lanes} lanes: {boxes} boxes", p.file);
            }
            // TODO(rusty-bends-overhaul): a launch of the lane engine is one the catalog allows.
            let mut guids = vec![
                (0, "gather_fwd_bf16", vec![1]),
                (2, "gaudium_fused_add_norm", vec![lanes, 1]),
                (12, "gaudium_attn128_combine", vec![nch, 1]),
                (13, "gaudium_attn128_post", vec![]),
            ];
            // (a long prompt's rows go to their page in a program of their own on one lane)
            if ctx == KV_CHUNK {
                guids.push((10, "gaudium_attn128_prep", vec![0]));
            }
            for (at, guid, params) in guids {
                let p = programs[at].as_ref().unwrap();
                let args: Vec<_> = p.sig.ops.iter().copied().zip(p.sig.dims.iter().copied()).collect();
                let made = crate::engine::qwen3::direct::catalog::made::made(guid, &params, &args).unwrap().unwrap_or_else(|| panic!("{guid} at {lanes} lanes"));
                assert_eq!((made.file, made.spec.text_sha384, made.sig.scalars), (p.file, p.spec.text_sha384, p.sig.scalars), "{guid}");
            }
        }
    }

    /// What the program builder refuses: a call that waits for more than 64 others, and one that
    /// reads a buffer its own program writes in part.
    #[test]
    fn every_program_writes_what_its_calls_read_together() {
        let both = [model(false).0, model_8b().0];
        for (spec, lanes, ctx) in [(0, 4, 4096), (0, 4, 16_384), (0, 64, 4096), (0, 2, 262_144), (0, 4, 65_536), (1, 4, 4096), (1, 2, 40_960), (1, 2, 131_072), (1, 64, 8192)].map(|(m, l, c)| (&both[m], l, c)) {
            let d = &Dims::of(spec).unwrap();
            let layout = built(spec, lanes, ctx, false).0;
            let mut texts = Texts::new();
            texts.unread = true;
            let counts = page_counts(ctx / KV_CHUNK);
            let paged = load_kernels(&mut texts, d, lanes, ctx, &counts, Path::new("")).unwrap();
            for (l, (&pages, slots)) in [0, 3].iter().flat_map(|l| counts.iter().zip(&paged).map(move |c| (*l, c))) {
                let groups = layer_calls(&layout, &texts.programs, l, 0, slots, pages).unwrap();
                let programs = split(&groups);
                assert_eq!(programs.iter().map(Vec::len).sum::<usize>(), groups.iter().map(Vec::len).sum::<usize>());
                for calls in programs {
                    assert!(calls.len() <= CALLS, "{lanes} lanes of {ctx}: {}", calls.len());
                    let mut written: Vec<Span> = Vec::new();
                    for call in calls {
                        let (reads, writes): (Vec<Span>, Vec<Span>) = match call {
                            Work::Product(_, [a, b, c]) => (vec![*a, *b], vec![*c]),
                            Work::Kernel(slot, args) => {
                                let views = texts.programs[*slot].sig.ops.iter().zip(args);
                                let (w, r): (Vec<_>, Vec<_>) = views.partition(|(op, _)| matches!(op, Output(_)));
                                (r.iter().map(|x| x.1.buffer).collect(), w.iter().map(|x| x.1.buffer).collect())
                            }
                        };
                        let mut waits = 0;
                        for r in reads {
                            let from: Vec<_> = written.iter().filter(|w| w.overlaps(r)).collect();
                            waits += from.len();
                            let bytes: u64 = from.iter().map(|w| (w.address() + w.bytes()).min(r.address() + r.bytes()) - w.address().max(r.address())).sum();
                            assert!(from.is_empty() || bytes == r.bytes(), "{lanes} lanes of {ctx}, layer {l} over {pages} pages: a read of {} bytes finds {bytes}", r.bytes());
                        }
                        assert!(waits <= WAITS, "{lanes} lanes of {ctx}, layer {l} over {pages} pages: {waits} waits");
                        assert!(writes.iter().all(|w| written.iter().all(|x| !x.overlaps(*w))), "a second write");
                        written.extend(writes);
                    }
                }
            }
        }
        assert_eq!(lengths(&[(3, 4), (8, 1), (8, 1), (4, 4)]), [33]);
        assert_eq!(lengths(&[(3, 2), (80, 1), (80, 1), (80, 2), (80, 2), (4, 4)]), [85, 81, 81, 82, 2, 8]);
        assert_eq!(lengths(&[(3, 1), (256, 1), (256, 2), (4, 4)]), [96, 96, 68, 96, 96, 65, 2, 8]);
    }

    #[test]
    fn a_step_sees_the_pages_of_its_longest_lane() {
        assert_eq!((page_counts(1), page_counts(4), page_counts(10)), (vec![1], vec![1, 2, 4], vec![1, 2, 4, 8, 10]));
        let at = |cursors: &[i32]| view_of(page_counts(10), cursors);
        assert_eq!((at(&[-1, 0]), at(&[4095, -1]), at(&[4096, 7]), at(&[7, 8192])), (Some(0), Some(0), Some(1), Some(2)));
        assert_eq!((at(&[32_767]), at(&[32_768, 0]), at(&[40_959]), at(&[40_960])), (Some(3), Some(4), Some(4), None));
        // a view left out for want of command pages: the next longer one serves
        assert_eq!(view_of([1, 10], &[5000]), Some(1));
        assert_eq!(view_of([1], &[]), None);
    }

    /// The lanes are billed for no fewer command pages than their programs took on the card, and the
    /// plan of a load holds their caches beside the ones prompts are read in.
    #[test]
    fn the_bill_of_the_lanes_covers_what_the_card_took() {
        let (wide, narrow) = (model(false).0, model_8b().0);
        for (spec, lanes, ctx, took) in [(&narrow, 4, 4096, 571), (&narrow, 2, 40_960, 2911), (&wide, 4, 16_384, 1426)] {
            let cfg = config(lanes, ctx);
            let (one, _) = shared(spec, ctx);
            let plans = Plan::of(&cfg, spec, &one).unwrap();
            let p = &plans[0];
            assert!((took..2 * took).contains(&p.commands.command_pages), "{lanes} x {ctx}: {:?}", p.commands);
            assert_eq!(plans.len(), page_counts(ctx / KV_CHUNK).len());
            assert!(plans.windows(2).all(|w| w[1].views.len() + 1 == w[0].views.len() && w[1].commands.command_pages < w[0].commands.command_pages));
            assert!(plans.iter().all(|p| p.views.last() == Some(&(ctx / KV_CHUNK))));
            let row = 4 * u64::from(p.dims.kv()) * p.dims.full.iter().filter(|f| **f).count() as u64;
            assert_eq!(p.bytes[0], u64::from(lanes) * u64::from(ctx) * row);
            assert!((p.bytes[1] > 0) == p.dims.full.contains(&false));
            let report = runtime::plans(&cfg, spec, &Proposals::Plain, false, Some(false)).unwrap();
            assert_eq!(report.len(), 1);
            let alone = runtime::plans(&config(1, ctx), spec, &Proposals::Plain, false, Some(false)).unwrap();
            let (with, without) = (report[0].totals(), alone.last().unwrap().totals());
            assert_eq!([0, 1, 2].map(|i| with[i] - without[i]), [0, p.bytes[0], p.bytes[1]]);
        }
        assert!(Plan::of(&config(1, 4096), &narrow, &shared(&narrow, 4096).0).unwrap().is_empty());
    }

    /// A lane's caches and the staging hold a row in the same place, every row moves once, and the
    /// recurrent state lands in the bank the next step reads.
    #[test]
    fn the_staging_holds_a_lane_as_the_lane_does() {
        for (spec, ctx) in [(model(false).0, 8192), (model(false).0, 36_864), (model_8b().0, 4096), (model_8b().0, 131_072)] {
            let (l, one, slab) = built(&spec, 3, ctx, false);
            let own = Arena::hbm(l.base, l.total_bytes.next_multiple_of(4096)).unwrap().backing();
            let mut lanes: Vec<(u64, u64)> = Vec::new();
            for lane in 0..3 {
                let p = l.stage_pairs(&one, slab, own, lane).unwrap();
                let sizes: std::collections::BTreeSet<_> = p.save.iter().chain(&p.load).chain(&p.chunks).flatten().filter(|(a, b)| a.bytes() != b.bytes()).map(|(a, b)| (a.bytes(), b.bytes())).collect();
                assert!(sizes.is_empty(), "{ctx}: {sizes:?}");
                assert!(p.pages().unwrap() > 0);
                for (n, ly) in l.layers.iter().enumerate().filter(|(_, ly)| ly.is_full) {
                    for (name, own) in [("kcache", ly.k_cache[lane]), ("vcache", ly.v_cache[lane])] {
                        let f = &one.fields[&staged(n, name)];
                        let parts: Vec<_> = p.chunks.iter().flatten().filter(|(_, b)| b.overlaps(own)).collect();
                        let mut at = 0;
                        for (a, b) in parts {
                            assert_eq!((a.address() - slab.address() - f.offset, b.address() - own.address()), (at, at));
                            at += a.bytes();
                        }
                        assert_eq!((at, at <= f.bytes), (own.bytes(), true));
                    }
                }
                // Row 0 of every head of every cache has a place of its own.
                let row = 4 * u64::from(l.dims.kv()) * l.layers.iter().filter(|ly| ly.is_full).count() as u64;
                assert_eq!((p.spared.iter().map(|s| s.1.bytes()).sum::<u64>(), l.spared[lane].bytes()), (row, row));
                for (a, b) in &p.spared {
                    let (from, _) = p.chunks[0].iter().find(|(c, _)| c.overlaps(*a)).unwrap();
                    let page = u64::from(KV_CHUNK) * a.bytes();
                    assert!((a.address() - from.address()).is_multiple_of(page) && a.address() - from.address() < page * u64::from(l.dims.kv_heads));
                    assert!(l.spared[lane].overlaps(*b));
                }
                let recurrent = l.layers.iter().any(|ly| !ly.is_full);
                assert_eq!((p.save.len(), p.load.len()), if recurrent { (6, 2) } else { (0, 0) });
                if recurrent {
                    for from in [false, true] {
                        assert_eq!(p.save[usize::from(from)], p.load[usize::from(from)]);
                        for to in 0..2 {
                            for (a, b) in &p.save[landing(from, to)] {
                                let name = format!(".{}", usize::from(from));
                                assert!(one.fields.iter().any(|(k, f)| k.ends_with(&name) && slab.address() + f.offset == a.address()));
                                assert!(l.layers.iter().any(|ly| !ly.is_full && (ly.s_bank[to][lane] == *b || ly.cs_bank[to][lane] == *b)));
                            }
                        }
                    }
                }
                lanes.extend(p.save.iter().take(1).chain(&p.chunks).flatten().chain(&p.spared).map(|(_, b)| (b.address(), b.bytes())));
            }
            let kept = l.kept_pairs(&one, slab).unwrap();
            let recurrent = l.layers.iter().filter(|ly| !ly.is_full).count();
            assert_eq!(kept.len() as u64, if recurrent > 0 { 3 * KEPT } else { 0 });
            assert!(kept.iter().all(|p| p.len() == 2 * recurrent && p.iter().all(|(a, b)| a.bytes() == b.bytes())));
            lanes.extend(kept.iter().flatten().map(|(_, b)| (b.address(), b.bytes())));
            lanes.sort_unstable();
            assert!(lanes.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "two lanes share a byte");
        }
    }

    /// Lanes past the model's own positions have a table each, as a request there takes the extended
    /// form while another keeps the model's own; else all read the load's.
    #[test]
    fn lanes_of_two_forms_have_rotary_tables_of_their_own() {
        let spec = model_8b().0;
        let rope = RopePlan::new(&spec.rope_facts(), Default::default()).unwrap();
        for (ctx, two) in [(40_960, false), (65_536, true)] {
            assert_eq!(rope.two_forms(ctx.into()), two);
            let (l, one, slab) = built(&spec, 2, ctx, two);
            let shared = ["rope_c", "rope_s"].map(|n| slab.address() + one.fields[n].offset);
            for r in &l.ropes {
                assert!(r.iter().all(|t| t.bytes() == 512 * u64::from(ctx)));
                assert_eq!(r.map(|t| t.address()) == shared, !two);
            }
            assert_eq!(l.ropes[0] == l.ropes[1], !two);
        }
    }

    #[test]
    fn a_context_without_room_is_refused_with_the_one_that_fits() {
        let asked = EngineConfig { prefix_slots: 1, ..config(4, 40_960) };
        // 1 GiB, and one more for every 4,096 positions of a lane; the tiles and every kept position
        // take 1 GiB
        let plan = |c: &EngineConfig| Ok((1 + c.prefix_slots + c.lanes * c.max_ctx / 4096 + u64::from(c.direct_tall == Some(true))) << 30);
        let kept = |card: u64| lanes_config(&asked, card << 30, plan);
        for (card, tall, slots) in [(45, true, 3), (43, true, 1), (42, false, 1), (41, false, 0)] {
            let c = kept(card).unwrap();
            assert_eq!((c.max_ctx, c.direct_tall, c.prefix_slots), (40_960, Some(tall), slots), "{card}");
        }
        let c = lanes_config(&EngineConfig { prefix_slots: 0, ..asked.clone() }, 42 << 30, plan).unwrap();
        assert_eq!((c.direct_tall, c.prefix_slots), (Some(true), 0));
        let e = kept(30).unwrap_err();
        for part in ["4 lanes of 40960 positions", "41.00 GiB", "take 30.00", "is 28672 positions a lane (114688 in total)"] {
            assert!(e.contains(part), "{part}: {e}");
        }
        assert!(kept(4).unwrap_err().contains("no context fits"));
        let e = lanes_config(&asked, u64::MAX, |c| if c.max_ctx > 8192 { Err("no command pages".into()) } else { plan(c) }).unwrap_err();
        assert!(e.contains("no command pages") && e.contains("8192 positions a lane"), "{e}");
    }
}

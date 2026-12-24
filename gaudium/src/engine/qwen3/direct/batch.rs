//! Several lanes of a dense Qwen3 model (BF16 or FP8 weights over BF16 K/V), whose sizes come from
//! the checkpoint ([`Dims`]):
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
use super::{image::Images, layout::Layout, runtime::{self, Runner}, step::{contract, Library, Ready}};
use crate::engine::{
    direct_batch_pick::{HostRows, Lane},
    direct_batch_worker::{BatchLaneAdmit, LaneServer, Reply, Stepped},
    direct_files::{Contents, Files},
    direct_host::{self, Copies, HostSide, LaneRows, SavedRows},
    direct_image::ImageLimits,
    direct_lanes::{copy_pages, LaneEngine, LaneKeep, LaneLoop, LaneStage, Refused, StagePairs, Stride},
    direct_fp8::{self, CastShape},
    direct_load,
    direct_owner::LaneViews,
    direct_trace::run_one,
    direct_vit::qwen_vl::QwenVision,
    insight::{direct::{lanes::{LaneEvent, LaneTaps, StepPlanes}, observer::Model, Blocks, DirectPlan, TapSource, VerifiedArcs, View}, TapModel},
    lane_media::{Fault, LaneImages, LaneInputs},
    lane_reuse::{Kept, Shelves},
    qwen3::prefix_cache::{ImageId, PrefixStats},
    rope::{positions_id, Positions, RopePlan, RopeRows},
    EngineConfig, GenParams,
};
use crate::model_spec::ModelSpec;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    runtime::dag::CommandFootprint,
    tpc::{Element::*, IndexSpace, Operand::{Input, Output}, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use crate::dfusion::BatchTeacher;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
const ATTENTION: Range<usize> = 10..13;
/// The slots of the kernels an FP8 load has beside those: the scales behind a product of each width
/// ([`Dims::scaled`]), the gated product, the norm that also gives FP8, and the ends of an
/// attention and of a recurrence that give FP8 alone.
const SCALES: Range<usize> = 14..18;
const GATED: usize = 18;
const NORM8: usize = 19;
const POST8: usize = 20;
const GDN_POST8: usize = 21;
const STEER: usize = 22;
const SLOTS: usize = 23;
/// Where each kernel of a step was loaded (`usize::MAX`: the model has none).
type Slots = [usize; SLOTS];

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
    /// The weights are FP8 but those the activation table keeps in BF16 ([`Quant`]).
    fp8: bool,
}

impl Dims {
    // TODO(rusty-bends-overhaul): a model that passes has a kernel for every launch below: its
    // heads, gate and recurrence are those the kernels were built for.
    fn of(m: &ModelSpec) -> std::result::Result<Self, String> {
        let full: Vec<bool> = (0..m.n_layers).map(|l| m.is_full_attention_layer(l as usize)).collect();
        if m.is_embedding {
            return Err("an embedding model generates nothing, so it has no lanes".into());
        }
        if m.is_moe() {
            return Err("the Direct batch engine has no programs for routed experts yet".into());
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
            fp8: m.fp8_weights,
        })
    }
    fn layers(&self) -> usize {
        self.full.len()
    }
    /// Channels of a row of a K or V cache.
    fn kv(&self) -> u32 {
        self.kv_heads * self.head
    }
    /// How a lane's keys lie in every chunk of its cache, and its queries in a block that is not
    /// repeated: each head has a block of its own.
    fn attention_blocks(&self) -> [Blocks; 2] {
        [self.kv_heads, self.kv_heads * self.queries].map(|n| Blocks { count: n.into(), row: u64::from(self.head) * 2 })
    }
    /// Channels of a row of every query head.
    fn core(&self) -> u32 {
        self.kv() * self.queries
    }
    /// Channels of the query projection.
    fn qg(&self) -> u32 {
        self.core() * if self.gated { 2 } else { 1 }
    }
    /// The widths of the FP8 products whose results are scaled by a kernel of their own.
    fn scaled(&self) -> [Option<u32>; 4] {
        [Some(self.qg()), Some(self.kv()), Some(self.hidden), self.full.contains(&false).then_some(QKVZ_DIM)]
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

/// The product that makes the logits of `m` rows. That of more than 16 has more tiles than one
/// publication of a program tells apart, so its program is one of windows.
fn readout(d: &Dims, m: u32, [rows, weight, logits]: [Span; 3]) -> Result<Operation> {
    bf16_gemm(m, d.hidden, d.vocab, rows, weight, logits)
}

/// The FP8 product of `m` rows, before its scales: the walk one lane's row takes, at every width.
// TODO(rusty-bends-overhaul): a row's result does not depend on the rows beside it.
fn fp8_gemm(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    let one_row = |rows| rows <= 16 || k < 4096 || n < 2048 || !n.is_multiple_of(512);
    let g = if one_row(m) {
        direct_fp8::product(m, k, n, a, b, c)?
    } else {
        Gemm::fp8_143_long_nk(m, k, n, direct_fp8::fp8(a, k), direct_fp8::fp8(b, k), bf(c, n))?
    };
    Ok(Operation::Gemm(g))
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
    Kernel(usize, Vec<Tensor>),
    /// The cast of BF16 rows into FP8 codes, its vectors' width and its steps.
    Cast(u32, IndexSpace, [Tensor; 3]),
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
fn programs(session: &mut DagSession, kernels: &Ready<'_>, groups: &Groups) -> Result<Vec<PreparedDag>> {
    split(groups)
        .into_iter()
        .map(|part| {
            let program = session.prepare_tiled_windows(|b| {
                let nodes = part
                    .iter()
                    .map(|w| {
                        let op = match w {
                            Work::Product(op, _) => op.clone(),
                            Work::Kernel(slot, args) => Operation::Tpc(kernels.texts.launch(b, *slot, args)?),
                            Work::Cast(width, space, io) => kernels.cast(b, *width, *space, io)?,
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
fn layer_calls(layout: &Q3BatchLayout, kernels: &[Program], l: usize, parity: usize, slots: &Slots, pages: u32) -> Result<Groups> {
    let d = &layout.dims;
    let ly = &layout.layers[l];
    let b_u = layout.lanes;
    let (x_in, x_mid, x_out) = (layout.rows_into(l), layout.x_buf[2], layout.rows_into(l + 1));
    let (h_in, h_mid, h_out) = (layout.h_buf[l & 1], layout.h_buf[2], layout.h_buf[(l + 1) & 1]);
    let mut groups = Groups::new();
    let mut work = Vec::new();
    let kernel = |at: usize, spans: &[Span]| -> Result<Work> { Ok(Work::Kernel(slots[at], kernels[slots[at]].args(spans)?)) };
    let product = |k: u32, n: u32, a: Span, b: Span, c: Span| -> Result<Work> { Ok(Work::Product(bf16_gemm(b_u, k, n, a, b, c)?, [a, b, c])) };
    let q = &ly.quant;
    // A projection of rows, or of their FP8 codes where its weight is FP8 (it has scales).
    let dense = |work: &mut Vec<Work>, [k, n]: [u32; 2], a: [Span; 2], w: Span, scales: Option<Span>, raw: Span, out: Span| -> Result<()> {
        let Some(scales) = scales else {
            work.push(product(k, n, a[0], w, out)?);
            return Ok(());
        };
        let slot = d.scaled().iter().position(|s| *s == Some(n)).ok_or("a scaled product of another width")?;
        // (a buffer is as wide as the widest product that takes it)
        let raw = raw.subspan(0, u64::from(b_u) * u64::from(n) * 2)?;
        work.push(Work::Product(fp8_gemm(b_u, k, n, a[1], w, raw)?, [a[1], w, raw]));
        work.push(kernel(SCALES.start + slot, &[raw, scales, out])?);
        Ok(())
    };
    let cast = |k: u32, x: Span, site: Site, y: Span| -> Result<Work> {
        let shape = CastShape::of(b_u, k)?;
        let dims = shape.dims();
        Ok(Work::Cast(shape.lanes, shape.space(), [Tensor::dense(x, &dims)?, Tensor::dense(site.table.ok_or("a cast without its table")?, &dims[..1])?, Tensor::dense(y, &dims)?]))
    };
    // The sum and its norm, which gives FP8 too where the next products read it; as on one lane, in
    // the kernel itself or by a cast of its own.
    let norm = |work: &mut Vec<Work>, [x, delta, w, y, h]: [Span; 5], site: Option<Site>, h8: Span| -> Result<()> {
        match site {
            Some(site) if d.plus1 => work.push(kernel(NORM8, &[x, delta, w, site.scale, y, h, h8])?),
            site => {
                work.push(kernel(2, &[x, delta, w, y, h])?);
                if let Some(site) = site {
                    work.push(cast(d.hidden, h, site, h8)?);
                }
            }
        }
        Ok(())
    };
    let (h8_in, h8_mid, h8_out) = (layout.h8_buf[l & 1], layout.h8_buf[2], layout.h8_buf[(l + 1) & 1]);
    if let Some(site) = q.h.filter(|_| l == 0) {
        work.push(cast(d.hidden, h_in, site, h8_in)?);
    }
    // The row of a lane in a buffer of one row of `width` BF16 values per lane.
    let row = |s: Span, lane: usize, width: u32| s.subspan(lane as u64 * u64::from(width) * 2, u64::from(width) * 2);
    let row8 = |s: Span, lane: usize, width: u32| s.subspan(lane as u64 * u64::from(width), u64::from(width));

    if ly.is_full {
        dense(&mut work, [d.hidden, d.qg()], [h_in, h8_in], ly.w_qg, q.qg, layout.raw[0], layout.qg_buf)?;
        dense(&mut work, [d.hidden, d.kv()], [h_in, h8_in], ly.w_k, q.k, layout.raw[1], layout.k_proj_buf)?;
        dense(&mut work, [d.hidden, d.kv()], [h_in, h8_in], ly.w_v, q.v, layout.raw[2], layout.v_proj_buf)?;
        let heads = u64::from(d.kv_heads * pages);
        let (head, queries, keys) = (u64::from(d.head), u64::from(d.queries), u64::from(KV_CHUNK));
        let (q_step, kv_step) = (head * queries * 2, head * keys * 2);
        let (s_step, p_step, pv_step) = (keys * queries * 4, keys * queries * 2, head * queries * 4);
        let stat_step = 64 * 2 * queries * 4;
        // The pages in view, the first of every buffer of a lane.
        let view = |s: Span, step: u64| s.subspan(0, heads * step);
        let queries_of = layout.queries_of(l);
        for lane in 0..b_u as usize {
            work.push(kernel(10, &[
                row(layout.qg_buf, lane, d.qg())?, row(layout.k_proj_buf, lane, d.kv())?, row(layout.v_proj_buf, lane, d.kv())?,
                ly.qn_w, ly.kn_w, layout.ropes[lane][0], layout.ropes[lane][1], layout.cursors[lane],
                view(queries_of[lane], q_step)?, view(ly.k_cache[lane], kv_step)?, view(ly.v_cache[lane], kv_step)?,
            ])?);
        }
        groups.push(std::mem::take(&mut work));
        for lane in 0..b_u as usize {
            for h in 0..heads {
                let (q, k) = (queries_of[lane].subspan(h * q_step, q_step)?, ly.k_cache[lane].subspan(h * kv_step, kv_step)?);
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
            let qg = row(layout.qg_buf, lane, d.qg())?;
            work.push(match q.core.filter(|_| slots[POST8] != usize::MAX) {
                Some(site) => kernel(POST8, &[layout.attn_out[lane], qg, site.scale, row8(layout.o_in8, lane, d.core())?])?,
                None => kernel(13, &[layout.attn_out[lane], qg, row(layout.o_in_buf, lane, d.core())?])?,
            });
            groups.push(std::mem::take(&mut work));
        }
    } else {
        let (from, to) = (parity & 1, (parity & 1) ^ 1);
        dense(&mut work, [d.hidden, QKVZ_DIM], [h_in, h8_in], ly.w_qkvz, q.qkvz, layout.raw[0], layout.qkvz_buf)?;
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
            work.push(match q.core {
                Some(site) => kernel(GDN_POST8, &[layout.gdn_y[lane], qkvz, ly.norm_w, site.scale, row8(layout.o_in8, lane, d.core())?])?,
                None => kernel(9, &[layout.gdn_y[lane], qkvz, ly.norm_w, row(layout.o_in_buf, lane, d.core())?])?,
            });
            groups.push(std::mem::take(&mut work));
        }
    }

    // Output projection, norm, feed-forward block, norm.
    let next = layout.layers.get(l + 1);
    if let Some(site) = q.core.filter(|_| ly.is_full && slots[POST8] == usize::MAX) {
        work.push(cast(d.core(), layout.o_in_buf, site, layout.o_in8)?);
    }
    dense(&mut work, [d.core(), d.hidden], [layout.o_in_buf, layout.o_in8], ly.w_o, q.o, layout.raw[3], layout.delta_buf[0])?;
    norm(&mut work, [x_in, layout.delta_buf[0], ly.w_post, x_mid, h_mid], q.h2, h8_mid)?;
    if let (Some(gate), Some(up), Some(site)) = (q.gate, q.up, q.m) {
        work.push(Work::Product(fp8_gemm(b_u, d.hidden, d.inter, h8_mid, ly.w_gate, layout.gate_buf)?, [h8_mid, ly.w_gate, layout.gate_buf]));
        work.push(Work::Product(fp8_gemm(b_u, d.hidden, d.inter, h8_mid, ly.w_up, layout.up_buf)?, [h8_mid, ly.w_up, layout.up_buf]));
        work.push(kernel(GATED, &[layout.gate_buf, layout.up_buf, gate, up, site.table.ok_or("a feed-forward block without its cast")?, layout.m8])?);
    } else {
        work.push(product(d.hidden, d.inter, h_mid, ly.w_gate, layout.gate_buf)?);
        work.push(product(d.hidden, d.inter, h_mid, ly.w_up, layout.up_buf)?);
        work.push(kernel(3, &[layout.gate_buf, layout.silu_buf])?);
        work.push(kernel(4, &[layout.silu_buf, layout.up_buf, layout.mlp_mid_buf])?);
    }
    dense(&mut work, [d.inter, d.hidden], [layout.mlp_mid_buf, layout.m8], ly.w_down, q.down, layout.raw[4], layout.delta_buf[1])?;
    if let Some(st) = layout.steer.filter(|st| st.layer == l) {
        // Strict-SSA 3-call steering hook:
        // Call 1 computes unsteered residual into st.pre_buf, discarding norm into st.discard_h.
        // Call 2 applies per-lane gaudium_steer(pre_buf, r, doses -> post_buf).
        // Call 3 re-runs the exact same norm on (post_buf, zeros) -> (x_out, real h_out, [real h8_out]).
        let next_w = next.map_or(layout.w_final, |n| n.w_in);
        norm(&mut work, [x_mid, layout.delta_buf[1], next_w, st.pre_buf, st.discard_h], None, st.discard_h8)?;
        work.push(kernel(STEER, &[st.pre_buf, st.spans.r, st.spans.doses, st.post_buf])?);
        norm(&mut work, [st.post_buf, st.zeros, next_w, x_out, h_out], next.and_then(|n| n.quant.h), h8_out)?;
    } else {
        norm(&mut work, [x_mid, layout.delta_buf[1], next.map_or(layout.w_final, |n| n.w_in), x_out, h_out], next.and_then(|n| n.quant.h), h8_out)?;
    }
    groups.push(work);
    Ok(groups)
}

/// Load the kernels of a step: their slots for each of the page counts.
fn load_kernels(texts: &mut Texts, d: &Dims, lanes: u32, max_ctx: u32, counts: &[u32], steer: bool, dir: &Path) -> Result<Vec<Slots>> {
    // (no launch names the slot of a kernel the model has none of)
    let mut slots = [usize::MAX; SLOTS];
    let mut paged = Vec::with_capacity(counts.len());
    for &pages in counts {
        for (i, p) in q3_batch_programs(d, lanes, max_ctx, pages).into_iter().chain(fp8_programs(d, lanes)?).enumerate() {
            if let Some(p) = p.filter(|_| slots[i] == usize::MAX || ATTENTION.contains(&i)) {
                slots[i] = texts.load(p, dir)?;
            }
        }
        if steer && slots[STEER] == usize::MAX {
            let p = contract(
                "gaudium_steer",
                &[lanes],
                &[
                    (Input(Bf16), &[d.hidden, lanes]),
                    (Input(F32), &[d.hidden]),
                    (Input(F32), &[crate::engine::direct_steer::DOSE_ELEMS as u32, lanes]),
                    (Output(Bf16), &[d.hidden, lanes]),
                ],
            )?;
            slots[STEER] = texts.load(p, dir)?;
        }
        paged.push(slots);
    }
    Ok(paged)
}

/// The kernels an FP8 load has beside those of [`q3_batch_programs`], in the order of their slots:
/// the ones its one-lane programs launch, at the rows of a step.
fn fp8_programs(d: &Dims, lanes: u32) -> Result<Vec<Option<Program>>> {
    if !d.fp8 {
        return Ok(vec![]);
    }
    let t = lanes;
    let mut out = Vec::with_capacity(STEER - SCALES.start);
    for width in d.scaled() {
        let of = |n: u32| contract("scale", &[], &[(Input(Bf16), &[n, t]), (Input(Bf16), &[n]), (Output(Bf16), &[n, t])]);
        out.push(width.map(of).transpose()?);
    }
    let (n, table) = (d.inter, CastShape::of(t, d.inter)?.lanes);
    out.push(Some(contract("direct_scaled_swiglu", &[], &[
        (Input(Bf16), &[n, t]), (Input(Bf16), &[n, t]), (Input(Bf16), &[n]), (Input(Bf16), &[n]), (Input(Bf16), &[table]), (Output(Fp8_143), &[n, t]),
    ])?));
    let row: &[u32] = &[d.hidden, t];
    out.push(d.plus1.then(|| contract("gaudium_fused_add_norm_fp8", &[t], &[
        (Input(Bf16), row), (Input(Bf16), row), (Input(Bf16), &[d.hidden]), (Input(F32), &[1]), (Output(Bf16), row), (Output(Bf16), row), (Output(Fp8_143), row),
    ])).transpose()?);
    // (heads of 128 channels have their result cast by a call of its own)
    out.push((d.head == 256).then(|| contract("gaudium_attn_post_f32_fp8", &[], &[
        (Input(F32), &[d.head, d.queries, d.kv_heads]), (Input(Bf16), &[d.qg(), 1]), (Input(F32), &[1]), (Output(Fp8_143), &[d.core(), 1]),
    ])).transpose()?);
    out.push(d.full.contains(&false).then(|| contract("gaudium_gdn_post_fp8", &[0], &[
        (Input(F32), &[GDN_DL, GDN_HV, 1]), (Input(Bf16), &[QKVZ_DIM, 1]), (Input(F32), &[GDN_DL]), (Input(F32), &[1]), (Output(Fp8_143), &[GDN_OUT, 1]),
    ])).transpose()?);
    Ok(out)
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

/// Where rows become FP8: the scale, and the vector of it where a cast or the feed-forward block
/// reads one (a norm or an attention output that gives FP8 itself reads the scale).
#[derive(Clone, Copy)]
struct Site {
    scale: Span,
    table: Option<Span>,
}

/// The FP8 parts of a layer: the scales of each weight that is FP8, and the sites of the rows its
/// products read.
#[derive(Clone, Copy, Default)]
struct Quant {
    qg: Option<Span>,
    k: Option<Span>,
    v: Option<Span>,
    qkvz: Option<Span>,
    o: Option<Span>,
    gate: Option<Span>,
    up: Option<Span>,
    down: Option<Span>,
    h: Option<Site>,
    core: Option<Site>,
    h2: Option<Site>,
    m: Option<Site>,
}

struct Q3LayerSpans {
    quant: Quant,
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
    /// The state behind each kept position of the lanes, a lane's one after another, and then one of
    /// each shelf.
    kept: [Vec<Span>; 2],
    /// The K and V caches of each shelf ([`LaneKeep`]).
    shelves: Vec<[Span; 2]>,
}

/// The layers whose rows the lanes' readers take after a step: the queries of one with attention, and
/// the output of one, or of every layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Tapped {
    queries: Option<usize>,
    output: Option<usize>,
    all: bool,
}

impl Tapped {
    pub(super) fn of(plan: Option<&DirectPlan>) -> Self {
        let layer = |unit: Option<u64>| unit.and_then(|u| usize::try_from(u).ok());
        plan.map_or_else(Self::default, |p| Self { queries: layer(p.radar_unit()), output: layer(p.probe_unit()), all: p.observes() })
    }

    /// The layers of `layers` whose output stays.
    fn outputs(&self, layers: usize) -> Option<Range<usize>> {
        if self.all { Some(0..layers) } else { self.output.map(|l| l..l + 1) }
    }
}

/// Per-lane activation steering buffers inside a multi-lane Qwen3 layout (`None` when `--steer` is off).
#[derive(Clone, Copy)]
struct Q3BatchSteer {
    layer: usize,
    spans: crate::engine::direct_steer::SteerSpans,
    zeros: Span,
    pre_buf: Span,
    post_buf: Span,
    discard_h: Span,
    discard_h8: Span,
}

struct Q3BatchLayout {
    dims: Dims,
    #[cfg(test)]
    base: u64,
    lanes: u32,
    max_ctx: u32,
    kv_bytes: u64,
    state_bytes: u64,
    /// The shelves: their count, the rows of one and the bytes of all, with their states.
    shelves: [u64; 3],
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
    /// FP8 codes: of the normed rows, of what the output projection and the last one of a layer read;
    /// and the products before their scales (none of a BF16 load).
    h8_buf: [Span; 3],
    o_in8: Span,
    m8: Span,
    raw: [Span; 5],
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
    /// What the readers take ([`Tapped`]), in buffers of their own: the lanes' query blocks of a layer,
    /// and the output rows of some, layer after layer. (Of a steered layer the readers take the rows in
    /// [`Q3BatchSteer::pre_buf`].)
    tap_q: Option<(usize, Vec<Span>)>,
    tap_x: Option<(Range<usize>, Span)>,
    steer: Option<Q3BatchSteer>,
    steer_bytes: u64,
}

impl Q3BatchLayout {
    /// The rows layer `l` reads, which the one before it left.
    // TODO(rusty-bends-overhaul): no program of a step writes over the rows a reader takes behind it
    // once their layer has written them.
    fn rows_into(&self, l: usize) -> Span {
        l.checked_sub(1).and_then(|before| self.left(before)).unwrap_or(self.x_buf[l & 1])
    }

    /// Where layer `l` leaves its output, if that stays.
    fn left(&self, l: usize) -> Option<Span> {
        let (layers, rows) = self.tap_x.as_ref().filter(|(layers, _)| layers.contains(&l))?;
        let each = rows.bytes() / layers.len() as u64;
        rows.subspan((l - layers.start) as u64 * each, each).ok()
    }

    /// The lanes' query blocks of attention layer `l`.
    fn queries_of(&self, l: usize) -> &[Span] {
        match &self.tap_q {
            Some((at, blocks)) if *at == l => blocks,
            _ => &self.attn_qb,
        }
    }

    /// The output rows of layer `unit` a step leaves, one of each lane: of a steered layer the rows
    /// before the steering, as on one lane.
    fn kept_rows(&self, unit: u64) -> Option<Span> {
        let l = usize::try_from(unit).ok()?;
        self.steer.filter(|st| st.layer == l).map(|st| st.pre_buf).or_else(|| self.left(l))
    }

    /// The queries of each lane in layer `unit` a step leaves. (A block repeats them for every page of
    /// the keys.)
    fn kept_queries(&self, unit: u64) -> Option<Vec<Span>> {
        let (_, blocks) = self.tap_q.as_ref().filter(|(at, _)| *at as u64 == unit)?;
        let [_, own] = self.dims.attention_blocks();
        blocks.iter().map(|q| q.subspan(0, own.count * own.row).ok()).collect()
    }

    /// The lanes' own buffers at `base`, beside the load of `one` in `slab`: its weights are theirs.
    /// `tables`: every lane has rotary tables of its own. `kept`: positions a lane keeps a state of.
    // TODO(rusty-bends-overhaul): every weight a step of the lanes reads is a whole weight of the
    // load, and every row of a rotary table inside its table.
    fn build(d: &Dims, base: u64, capacity: u64, lanes: u32, max_ctx: u32, tables: bool, keep: LaneKeep, tapped: Tapped, one: &Layout, slab: Span) -> Result<Self> {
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
            // The scales of a weight that is FP8: one code a value in place of two bytes.
            let scales = |name: &str, n: u32| -> Result<Option<Span>> {
                let table = direct_fp8::table_name(&format!("L{l}_{name}"));
                one.fields.contains_key(&table).then(|| field(&table, u64::from(n) * 2)).transpose()
            };
            let weight = |name: &str, bytes: u64| {
                let name = format!("L{l}_{name}");
                let eight = one.fields.contains_key(&direct_fp8::table_name(&name));
                field(&name, if eight { bytes / 2 } else { bytes })
            };
            let site = |name: &str, k: u32| -> Result<Option<Site>> {
                let scale = format!("L{l}_{name}_cs");
                let table = direct_fp8::cast_name(&scale);
                if !one.fields.contains_key(&scale) {
                    return Ok(None);
                }
                let wide = 2 * u64::from(CastShape::of(lanes, k)?.lanes);
                let table = one.fields.contains_key(&table).then(|| field(&table, wide)).transpose()?;
                Ok(Some(Site { scale: field(&scale, 4)?, table }))
            };
            let quant = Quant {
                qg: scales("W_qg", d.qg())?,
                k: scales("W_k", d.kv())?,
                v: scales("W_v", d.kv())?,
                qkvz: scales("W_qkvz", QKVZ_DIM)?,
                o: scales("W_o", d.hidden)?,
                gate: scales("W_gate", d.inter)?,
                up: scales("W_up", d.inter)?,
                down: scales("W_down", d.hidden)?,
                h: site("h", d.hidden)?,
                core: site("core", d.core())?,
                h2: site("h2", d.hidden)?,
                m: site("m", d.inter)?,
            };
            // TODO(rusty-bends-overhaul): a product reads codes exactly where its weight is FP8.
            let front = if full { [quant.qg, quant.k, quant.v].map(|t| t.is_some()) } else { [quant.qkvz.is_some(); 3] };
            if front != [quant.h.is_some(); 3]
                || quant.o.is_some() != quant.core.is_some()
                || [quant.gate, quant.up].map(|t| t.is_some()) != [quant.h2.is_some(); 2]
                || [quant.m.is_some(), quant.down.is_some()] != [quant.gate.is_some(); 2]
            {
                return Err(format!("layer {l} has a mix of formats the lanes have no step for").into());
            }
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
                quant,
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
                shelves: Vec::new(),
            });
        }

        // Each kind of a lane one after another, in the order the load holds its layers, so that they
        // move as few transfers.
        let kv0 = al.used;
        let s_bytes = 64u64 * 256 * u64::from(GDN_HV) * 4;
        let cs_bytes = u64::from(QKV_DIM) * 3 * 4;
        let [keys, queries] = d.attention_blocks();
        let kv_lane_bytes = u64::from(nch) * keys.count * u64::from(KV_CHUNK) * keys.row;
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
            for _ in 0..if bank == 3 { b * keep.slots } else { b } {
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
        // Each shelf like a lane: its caches by kind, then its one position.
        let shelf0 = al.used;
        for _ in 0..keep.shelves {
            let bytes = u64::from(d.kv()) * keep.rows * 2;
            let (keys, values) = (order("kcache"), order("vcache"));
            let k = keys.iter().map(|_| al.take(bytes)).collect::<Result<Vec<_>>>()?;
            for l in values {
                let at = keys.iter().position(|&k| k == l).ok_or("a layer without its cache")?;
                let v = al.take(bytes)?;
                layers[l].shelves.push([k[at], v]);
            }
            for (kind, bytes) in [s_bytes, cs_bytes].into_iter().enumerate() {
                for &l in &recurrent {
                    layers[l].kept[kind].push(al.take(bytes)?);
                }
            }
        }
        let shelves = [keep.shelves, keep.rows, al.used - shelf0];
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
        // (a BF16 load has none of these)
        let mut eight = |bytes: u64| if d.fp8 { al.take(b * bytes) } else { Ok(empty) };
        let h8_buf = [eight(h)?, eight(h)?, eight(h)?];
        let (o_in8, m8) = (eight(d.core().into())?, eight(inter)?);
        let raw = [eight(2 * u64::from(d.qg().max(if d.full.contains(&false) { QKVZ_DIM } else { 0 })))?, eight(2 * u64::from(d.kv()))?, eight(2 * u64::from(d.kv()))?, eight(2 * h)?, eight(2 * h)?];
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
        let attn_qb = take_vec(u64::from(nch) * queries.count * queries.row)?;
        let attn_scores = take_vec(u64::from(KV_CHUNK * d.queries) * nkv_ch * 4)?;
        let attn_probs = take_vec(u64::from(KV_CHUNK * d.queries) * nkv_ch * 2)?;
        let attn_stats = take_vec(64 * 2 * u64::from(d.queries) * nkv_ch * 4)?;
        let attn_pv = take_vec(u64::from(d.head * d.queries) * nkv_ch * 4)?;
        let attn_out = take_vec(u64::from(d.head * d.queries * d.kv_heads) * 4)?;
        if tapped.queries.is_some_and(|l| d.full.get(l) != Some(&true)) || tapped.output.is_some_and(|l| l >= d.layers()) {
            return Err(format!("the lanes have no rows for the readers of {tapped:?}").into());
        }
        let tap_q = tapped.queries.map(|l| Ok::<_, Error>((l, take_vec(attn_qb[0].bytes())?))).transpose()?;
        // (a steered layer has the rows its one reader takes already)
        let stays = tapped.outputs(d.layers()).filter(|of| one.steer_layer.is_none_or(|l| *of != (l..l + 1)));
        let tap_x = stays.map(|of| Ok::<_, Error>((of.clone(), al.take(of.len() as u64 * b * h * 2)?))).transpose()?;

        let steer0 = al.used;
        let steer = if let Some(layer) = one.steer_layer {
            let r = al.take((h * 4).next_multiple_of(CACHE_LINE))?;
            let doses = al.take((crate::engine::direct_steer::DOSE_CELL_BYTES * b).next_multiple_of(CACHE_LINE))?;
            let zeros = al.take(b * h * 2)?;
            let pre_buf = al.take(b * h * 2)?;
            let post_buf = al.take(b * h * 2)?;
            let discard_h = al.take(b * h * 2)?;
            let discard_h8 = if d.fp8 { al.take(b * h)? } else { empty };
            Some(Q3BatchSteer {
                layer,
                spans: crate::engine::direct_steer::SteerSpans {
                    r,
                    doses,
                    out: None,
                    prefill_dose: None,
                    lanes,
                },
                zeros,
                pre_buf,
                post_buf,
                discard_h,
                discard_h8,
            })
        } else {
            None
        };
        let steer_bytes = al.used - steer0;

        Ok(Self {
            dims: d.clone(),
            #[cfg(test)]
            base,
            lanes,
            max_ctx,
            kv_bytes,
            state_bytes,
            shelves,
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
            h8_buf,
            o_in8,
            m8,
            raw,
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
            tap_q,
            tap_x,
            steer,
            steer_bytes,
        })
    }
}

/// Where the lanes' readers find the rows of a step, which all lanes take together, one row each.
struct StepRows<'a> {
    hbm: ResidentBuffer,
    layout: &'a Q3BatchLayout,
    /// The load's own buffers, where every prompt is read, and the model they are of.
    one: (ResidentBuffer, &'a Layout),
    model: &'a TapModel,
}

type Place<T = View> = std::result::Result<T, String>;

impl TapSource for StepRows<'_> {
    fn widths(&self) -> Vec<u32> {
        vec![]
    }

    fn hidden(&self, unit: u64, lane: usize, _: u32, _: bool) -> Place {
        Err(format!("lane {lane} runs layer {unit} with the others alone"))
    }

    fn query(&self, unit: u64, lane: usize, rows: u32, odd: bool) -> Place {
        self.hidden(unit, lane, rows, odd)
    }

    fn keys(&self, unit: u64, lane: usize) -> Place {
        let keys = usize::try_from(unit).ok().and_then(|l| self.layout.layers.get(l)?.k_cache.get(lane).copied());
        Ok((self.hbm, keys.ok_or_else(|| format!("lane {lane} has no keys of layer {unit}"))?))
    }

    fn attention_blocks(&self, _: u64) -> Place<[Blocks; 2]> {
        let own = self.layout.dims.attention_blocks();
        if own != self.one.1.attention_blocks() {
            return Err("a lane keeps its keys in another order than the load its prompts are read in".into());
        }
        Ok(own)
    }

    fn staged_keys(&self, unit: u64) -> Place<Option<View>> {
        super::nic::keys_of(self.one.1, self.one.0, self.model, unit).map(Some)
    }

    fn shared(&self) -> Vec<u32> {
        vec![1]
    }

    fn hidden_of_all(&self, unit: u64, _: u32) -> Place {
        Ok((self.hbm, self.layout.kept_rows(unit).ok_or_else(|| format!("the output of layer {unit} is not kept"))?))
    }

    fn query_of_all(&self, unit: u64, _: u32) -> Place<Vec<View>> {
        let blocks = self.layout.kept_queries(unit).ok_or_else(|| format!("the queries of layer {unit} are not kept"))?;
        Ok(blocks.into_iter().map(|q| (self.hbm, q)).collect())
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
    /// What moves between the load's own caches in `slab` and lane `lane`'s in `own`: of a shelf, which
    /// the places behind the lanes are, the rows it has and no state.
    // TODO(rusty-bends-overhaul): the chunks hold every row of the lane's caches once, and a state
    // moves between a bank of the staging and the lane's spare or the bank its next step reads.
    fn stage_pairs(&self, one: &Layout, slab: Span, own: Span, lane: usize) -> Result<StagePairs> {
        let field = |l: usize, suffix: &str| -> Result<Span> {
            let f = one.fields.get(&staged(l, suffix)).ok_or("a staged buffer is not in the load")?;
            Ok(slab.subspan(f.offset, f.bytes)?)
        };
        let row = u64::from(self.dims.kv()) * 2;
        let shelf = lane.checked_sub(self.lanes as usize);
        if shelf.is_some_and(|s| s as u64 >= self.shelves[0]) {
            return Err("a place outside the layout".into());
        }
        let (all, chunk) = (if shelf.is_some() { self.shelves[1] } else { self.max_ctx.into() }, chunk_rows(one));
        let cache = |l: usize, kind: usize| match shelf {
            Some(s) => self.layers[l].shelves[s][kind],
            None => [&self.layers[l].k_cache, &self.layers[l].v_cache][kind][lane],
        };
        let mut order: Vec<usize> = (0..self.layers.len()).collect();
        order.sort_by_key(|&l| if self.layers[l].is_full { cache(l, 0) } else { self.layers[l].s_bank[0][shelf.map_or(lane, |_| 0)] }.address());
        let (full, recurrent): (Vec<usize>, Vec<usize>) = order.into_iter().partition(|&l| self.layers[l].is_full);
        let mut out = StagePairs { within: Some([slab, own]), ..StagePairs::default() };
        for c in 0..all.div_ceil(chunk) {
            let (at, n) = (c * chunk * row, chunk.min(all - c * chunk) * row);
            let mut pairs = Vec::with_capacity(2 * full.len());
            for (suffix, kind) in [("kcache", 0), ("vcache", 1)] {
                for &l in &full {
                    pairs.push((field(l, suffix)?.subspan(at, n)?, cache(l, kind).subspan(at, n)?));
                }
            }
            out.chunks.push(pairs);
        }
        // (no step writes to a shelf, so its row 0 stays with the others)
        if shelf.is_some() {
            return Ok(out);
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

    /// Where lane `lane`'s kept prompts lie: its own caches, but for the row 0 that the other lanes'
    /// steps write over, and the state of each of its `slots` positions. Both by layer number, as one
    /// lane names them (`reuse::saved_rows`).
    // TODO(rusty-bends-overhaul): row 0 is named where `stage_pairs` keeps it, head for head.
    fn lane_rows(&self, lane: usize, slots: usize) -> Result<LaneRows> {
        let (heads, head) = (u64::from(self.dims.kv_heads), u64::from(self.dims.head) * 2);
        let full: Vec<&Q3LayerSpans> = self.layers.iter().filter(|l| l.is_full).collect();
        let mut stored: Vec<u64> = full.iter().map(|l| l.k_cache[lane].address()).collect();
        stored.sort_unstable();
        // (`stage_pairs` keeps the rows cache kind after kind, head after head, layer after layer as
        // their caches lie)
        let n = full.len() as u64;
        let mut first = Vec::new();
        for kind in 0..2 {
            for layer in &full {
                let l = stored.binary_search(&layer.k_cache[lane].address()).map_err(|_| "a layer without its cache")? as u64;
                for h in 0..heads {
                    first.push(self.spared[lane].subspan(((kind * heads + h) * n + l) * head, head)?);
                }
            }
        }
        let caches = full.iter().map(|l| l.k_cache[lane]).chain(full.iter().map(|l| l.v_cache[lane])).collect();
        let block = crate::verified::kv_vperm_rows(crate::verified::KvDtype::KvBf16);
        let rows = vec![SavedRows { caches, chunk_rows: KV_CHUNK.into(), heads, row_bytes: head, block }];
        let recurrent: Vec<&Q3LayerSpans> = self.layers.iter().filter(|l| !l.kept[0].is_empty()).collect();
        let state = |slot: usize| -> Vec<Span> {
            let all = (0..2).flat_map(|kind| recurrent.iter().map(move |l| l.kept[kind][lane * slots + slot]));
            let all: Vec<Span> = all.collect();
            // (a model without a recurrence has no state to keep: a word that never changes stands for it)
            if all.is_empty() { vec![self.zero_slot] } else { all }
        };
        Ok(LaneRows { rows, first, slots: (0..slots).map(state).collect() })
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
    /// What the lanes keep of their prompts.
    keep: LaneKeep,
    tapped: Tapped,
    /// The page counts their attention has programs for: the whole context and the first of the
    /// shorter ones ([`page_counts`]).
    views: Vec<u32>,
    /// HBM of the K/V caches, the recurrent states, the workspace of the steps (with the lanes'
    /// rotary tables) and the shelves.
    pub bytes: [u64; 4],
    /// Steering buffers inside the lane arena (0 when `--steer` is off).
    pub steer_bytes: u64,
    steer: bool,
    pub commands: CommandFootprint,
}

impl Plan {
    /// The lanes `cfg` asks for beside the load `one` of the same context (`None`: it has one), and
    /// the same plan with fewer shorter views of the attention, down to none. `tapped`: what their
    /// readers take.
    pub(super) fn of(cfg: &EngineConfig, model: &ModelSpec, one: &Layout, tapped: Tapped) -> Result<Vec<Self>> {
        if cfg.lanes <= 1 {
            return Ok(vec![]);
        }
        if one.kv8() || !one.seed {
            return Err("several lanes run over BF16 K/V without a drafter".into());
        }
        let dims = Dims::of(model)?;
        let (lanes, max_ctx) = (u32::try_from(cfg.lanes)?, u32::try_from(cfg.max_ctx)?);
        // (images give the rows of a prompt positions of its own)
        let tables = cfg.vision_max_patches > 0 || RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?.two_forms(cfg.max_ctx);
        let slab = Arena::hbm(PLAN_BASE, one.bytes)?.backing();
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let mut keep = LaneKeep::of(cfg, chunk_rows(one));
        keep.slots = keep.slots.min(KEPT);
        let layout = Q3BatchLayout::build(&dims, base, PLAN_END.saturating_sub(base), lanes, max_ctx, tables, keep, tapped, one, slab)
            .map_err(|e| format!("they take more than 1 TiB of HBM ({e})"))?;
        let total = layout.total_bytes.next_multiple_of(4096);
        let shelves = layout.shelves[2];
        let steer_bytes = layout.steer_bytes;
        let bytes = [
            layout.kv_bytes,
            layout.state_bytes,
            total - layout.kv_bytes - layout.state_bytes - shelves - steer_bytes,
            shelves,
        ];
        let own = Arena::hbm(base, total)?.backing();
        let kept_copies = layout.kept_pairs(one, slab)?.iter().map(|p| copy_pages(p, Some([slab, own]))).sum::<Result<usize>>()?;
        let mut copies = lanes as usize * layout.stage_pairs(one, slab, own, 0)?.pages()? + 2 * kept_copies;
        if keep.shelves > 0 {
            copies += keep.shelves as usize * layout.stage_pairs(one, slab, own, lanes as usize)?.pages()?;
        }
        let mut texts = Texts::new();
        texts.unread = true;
        let counts = page_counts(max_ctx / KV_CHUNK);
        let steer = one.steer_layer.is_some();
        let paged = load_kernels(&mut texts, &dims, lanes, max_ctx, &counts, steer, Path::new(""))?;
        let layer = |full: bool, parity: usize, slots: &Slots, pages: u32| -> Result<usize> {
            // (unsteered layers of a kind have the same calls; a steered trigger layer adds 2 TPC calls)
            let count = dims.full.iter().filter(|f| **f == full).count();
            if count == 0 {
                return Ok(0);
            }
            let mut sum = 0usize;
            if let Some(l) = dims.full.iter().enumerate().position(|(i, f)| *f == full && one.steer_layer != Some(i)) {
                let groups = layer_calls(&layout, &texts.programs, l, parity, slots, pages)?;
                let plain = count - usize::from(one.steer_layer.is_some_and(|sl| dims.full[sl] == full));
                sum += plain * command_pages(split(&groups).iter().flatten().copied());
            }
            if let Some(sl) = one.steer_layer.filter(|&sl| dims.full[sl] == full) {
                let groups = layer_calls(&layout, &texts.programs, sl, parity, slots, pages)?;
                sum += command_pages(split(&groups).iter().flatten().copied());
            }
            Ok(sum)
        };
        // the embedding, the readout and the recurrent layers of both parities
        let ends = 4 * 3 + tiles(&readout(&dims, lanes, [layout.h_buf[0], layout.w_lm, layout.logits_out])?);
        let fixed = ends + layer(false, 0, &paged[0], 0)? + layer(false, 1, &paged[0], 0)?;
        let views: Vec<usize> = counts.iter().zip(&paged).map(|(&pages, slots)| layer(true, 0, slots, pages)).collect::<Result<_>>()?;
        let (whole, shorter) = views.split_last().ok_or("a lane without a page")?;
        let texts: std::collections::BTreeSet<_> = texts.programs.iter().map(|p| p.spec.text_sha384).collect();
        let windows = texts.len() + if dims.fp8 { casts(&dims, lanes)?.len() } else { 0 };
        Ok((0..counts.len())
            .rev()
            .map(|n| Self {
                dims: dims.clone(),
                lanes,
                max_ctx,
                tables,
                keep,
                tapped,
                views: counts[..n].iter().chain(counts.last()).copied().collect(),
                bytes,
                steer_bytes,
                steer,
                commands: CommandFootprint {
                    command_pages: copies + (fixed + whole + shorter[..n].iter().sum::<usize>()).div_ceil(SHARE),
                    kernel_windows: windows,
                },
            })
            .collect())
    }

    pub(super) fn total(&self) -> u64 {
        self.bytes.iter().sum::<u64>() + self.steer_bytes
    }

    /// Loads the kernels of the lanes' steps beside the load's own.
    pub(super) fn kernels(&self, lib: &mut Library, dir: &Path) -> Result<Vec<Slots>> {
        if self.dims.fp8 {
            for width in casts(&self.dims, self.lanes)? {
                lib.cast(width)?;
            }
        }
        load_kernels(&mut lib.texts, &self.dims, self.lanes, self.max_ctx, &self.views, self.steer, dir)
    }
}

/// The vector widths of the casts of an FP8 step.
fn casts(d: &Dims, lanes: u32) -> Result<std::collections::BTreeSet<u32>> {
    [d.hidden, d.core()].into_iter().map(|k| Ok(CastShape::of(lanes, k)?.lanes)).collect()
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
        Work::Kernel(..) | Work::Cast(..) => 3,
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
        ready: &Ready<'_>,
        slots: &[Slots],
        one: &Layout,
        slab: Span,
        clear: &super::clear::Reset,
    ) -> Result<Self> {
        let (d, bound) = (&plan.dims, &ready.texts);
        let kernels = bound.programs;
        let before = session.free_command_pages();
        let hbm = session.alloc_hbm_aligned(plan.total(), 4096)?;
        // A step reads the pages its longest lane fills, of the shorter ones too.
        // TODO(rusty-bends-overhaul): no program reads a byte of the lanes that neither this nor a step wrote.
        clear.zero(session, [hbm.span()])?;
        let layout = Q3BatchLayout::build(d, hbm.address(), hbm.bytes(), plan.lanes, plan.max_ctx, plan.tables, plan.keep, plan.tapped, one, slab)?;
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
        let mut build = |l: usize, parity: usize, slots: &Slots, pages: u32| -> Result<Vec<PreparedDag>> {
            direct_load::check_stop()?;
            programs(session, ready, &layer_calls(&layout, kernels, l, parity, slots, pages)?)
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
            .prepare_tiled_windows(|b| {
                let head = readout(d, layout.lanes, [layout.h_buf[d.layers() & 1], layout.w_lm, layout.logits_out])?;
                Ok(vec![Node { op: head, after: vec![] }, launch(b, 5, &[layout.logits_out, layout.argmax_out], vec![0])?])
            })
            .map_err(|e| format!("lane readout: {e}"))?;
        let steps = before - session.free_command_pages();
        let own = hbm.span();
        let stage = LaneStage::prepare(session, plan.lanes as usize, plan.keep.shelves as usize, chunk_rows(one) as usize, |lane| layout.stage_pairs(one, slab, own, lane), &layout.kept_pairs(one, slab)?)?;
        let recurrence: u64 = layout.layers.iter().filter(|l| !l.is_full).map(|l| l.spare[0][0].bytes() + l.spare[1][0].bytes()).sum();
        let kept = Kept::of(super::reuse::kept_rows(one.tall()) as u64, plan.keep.slots, recurrence, stage.chunk_rows());
        eprintln!(
            "[q3-batch] {} lanes of {} positions beside the prompt programs: {:.2} GiB of K/V, {} kept prompt positions a lane ({:.2} GiB each), {} shelves of {} rows ({:.2} GiB), attention over {:?} pages, {} command pages of {} billed ({steps} of the steps)",
            plan.lanes,
            plan.max_ctx,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            kept.slots,
            kept.state as f64 / (1u64 << 30) as f64,
            layout.shelves[0],
            layout.shelves[1],
            layout.shelves[2] as f64 / (1u64 << 30) as f64,
            plan.views,
            before - session.free_command_pages(),
            plan.commands.command_pages,
        );
        Ok(Self { hbm, layout, embed, layers, views, readout, stage, kept })
    }

    /// Starts the readers of `plan` beside the load `one` of `checkpoint`, before the first program.
    pub(super) fn readers(&self, plan: DirectPlan, one: (ResidentBuffer, &Layout), checkpoint: &Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Place<LaneTaps> {
        let (model, d) = (plan.model().clone(), &self.layout.dims);
        let watched = Model::dense(checkpoint, if d.fp8 { "FP8" } else { "BF16" }, d.layers(), model.hidden_stride);
        LaneTaps::bind(plan, &StepRows { hbm: self.hbm, layout: &self.layout, one, model: &model }, watched, session, arcs)
    }
}

/// A lane's request: where its prompt stands and the form of its positions.
#[derive(Clone, Copy, Default)]
struct Reading {
    /// The bank of the load's recurrent state its next tile reads.
    odd: bool,
    positions: Positions,
    /// Which request of the load it is, from 1.
    request: u64,
    /// Where the load left the normed row of the last token read.
    row: u64,
    /// The state behind the last tile is one every prompt that starts like this one reaches there.
    whole: bool,
}

/// The most rows one turn of a prompt reads: two 512-row tiles.
const TURN: usize = 1024;

/// The images of the lanes.
pub(super) struct Pictures<'r> {
    images: LaneImages,
    /// The encoder on the card (`None`: it is on the host).
    card: Option<&'r QwenVision>,
    /// The places of each lane's images in its prompt, with the rows encoded so far (`None`: its request
    /// has no images).
    placed: Vec<Option<Images>>,
}

impl<'r> Pictures<'r> {
    pub(super) fn new(cfg: &EngineConfig, spec: &VisionSpec, inputs: LaneInputs<PreparedImage>, card: Option<&'r QwenVision>) -> Self {
        let images = LaneImages { spec: spec.clone(), limits: ImageLimits::new("Qwen3", cfg, Some(spec)), inputs };
        Self { images, card, placed: (0..cfg.lanes).map(|_| None).collect() }
    }

    /// The request of lane `lane` with this `prompt` begins, inside `limits` ([`Images::plan`]), with
    /// the images the lane was brought.
    // TODO(rusty-bends-overhaul): a request without images leaves none of an earlier one in place.
    fn begin(&mut self, lane: usize, prompt: &[u32], limits: [u64; 2]) -> Result<()> {
        self.placed[lane] = None;
        let (spec, mut placed) = (&self.images.spec, None);
        self.images.inputs.begin(lane, |images| -> Result<_> {
            if images.is_empty() {
                return Ok(vec![]);
            }
            let all = Images::waiting(spec, prompt, images.iter().map(|im| &**im), limits)?;
            let runs = all.layout.spans.iter().map(|s| (s.start, s.len)).collect();
            placed = Some(all);
            Ok(runs)
        })?;
        self.placed[lane] = placed;
        self.fill(lane)
    }

    /// See [`LaneInputs::prepare`].
    fn prepare(&mut self, lane: usize, at: Range<usize>, card: impl FnMut(&[Arc<PreparedImage>]) -> std::result::Result<Vec<Vec<u16>>, Fault>) -> Result<bool> {
        let ends = self.images.inputs.prepare(lane, at, card).map_err(Fault::of_lane)?;
        self.fill(lane)?;
        Ok(ends)
    }

    /// Puts what is encoded of lane `lane`'s images in its places.
    fn fill(&mut self, lane: usize) -> Result<()> {
        let Some(all) = &mut self.placed[lane] else { return Ok(()) };
        for (i, (_, _, rows)) in self.images.inputs.lane(lane).placed().enumerate() {
            rows.map_or(Ok(()), |rows| all.fill(i, rows)).map_err(|e| Refused(e.to_string()))?;
        }
        Ok(())
    }

    fn report(&self, lane: usize) -> Option<VisionReport> {
        let rope_delta = self.placed.get(lane)?.as_ref().map_or(0, |v| v.layout.delta);
        self.images.inputs.lane(lane).report().map(|r| VisionReport { rope_delta, ..r })
    }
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
    /// The requests that began so far.
    requests: u64,
    /// (`None`: the load takes text alone.)
    pictures: Option<Pictures<'r>>,
    /// The lane whose rows the last tile left in the staging.
    staged: Option<usize>,
    /// What reads the steps beside the lanes.
    taps: Option<&'r mut LaneTaps>,
    /// Optional per-lane activation steering (`--steer`; `None` when steering is not configured:
    /// zero allocations, zero per-admission writes, and zero per-step diagnostic checks on the off path).
    steer: Option<(
        crate::engine::direct_steer::SteerRuntime,
        crate::engine::direct_steer::LaneSteerState,
    )>,
}

/// The open lanes of a load, as its worker and the batch command serve them.
pub(super) struct Server<'r, 'a> {
    engine: Engine<'r, 'a>,
    lanes: LaneLoop,
    ledger: [u64; 5],
}

impl<'r, 'a> Server<'r, 'a> {
    /// `runner`: the loaded target, its weights uploaded.
    pub(super) fn new(runner: &'r mut Runner<'a>, lanes: Lanes, load: &'r super::engine::Load, pictures: Option<Pictures<'r>>, taps: Option<&'r mut LaneTaps>, ledger: [u64; 5]) -> Result<Self> {
        let (model, rope) = (&load.model, &load.rope);
        let n = lanes.layout.lanes;
        let own = lanes.layout.ropes[0][0].address() >= lanes.hbm.address();
        if pictures.is_some() && !own {
            return Err("lanes that take images need rotary tables of their own".into());
        }
        let mut engine = Engine {
            runner,
            model,
            rope,
            eos: model.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect(),
            views: LaneViews::new(n),
            parity: 0,
            reading: vec![Reading::default(); n as usize],
            tables: vec![],
            requests: 0,
            pictures,
            staged: None,
            taps,
            steer: None,
            lanes,
        };
        engine.upload(engine.lanes.layout.zero_slot, &[0; 4])?;
        if let (Some(st), Some(plan_base)) = (engine.lanes.layout.steer, load.steer.as_ref()) {
            engine.upload(st.zeros, &vec![0u8; st.zeros.bytes() as usize])?;
            let plan = crate::engine::direct_steer::SteerPlan {
                lanes: n,
                max_rows: n,
                ..plan_base.clone()
            };
            let hbm = engine.lanes.hbm;
            let rt = crate::engine::direct_steer::SteerRuntime::new(engine.runner.s, hbm, plan, st.spans)?;
            eprintln!(
                "[q3-batch] steering ready: patch='{}' layer={} lanes={}",
                rt.plan.steering.patch.name, rt.plan.layer, n
            );
            engine.steer = Some((rt, crate::engine::direct_steer::LaneSteerState::new(n as usize)));
        }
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
        let hosts = engine.host_sides()?;
        let of = || engine.contents();
        let files = Files::open(load.cfg.prompt_store.as_ref(), hosts.as_deref(), of, super::reuse::EVERY, |store, of| {
            super::reuse::stores(load, engine.runner.layout, store, of)
        })?;
        let lanes = LaneLoop::new(&engine).with_host(hosts).with_files(files);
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

    fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.lanes.prefix_stats_of(lane)
    }

    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        self.engine.pictures.as_ref().map(|p| (&p.images.spec, p.images.limits))
    }

    fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        if let Some(p) = &mut self.engine.pictures {
            p.images.inputs.bring(lane, images);
        }
    }

    fn vision_report(&mut self) -> Option<VisionReport> {
        self.vision_report_of(0)
    }

    fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
        self.engine.pictures.as_ref()?.report(lane)
    }

    fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    fn steer_digest(&self) -> Option<[u64; 2]> {
        self.engine.steer.as_ref().map(|(rt, _)| rt.plan.digest)
    }

    fn check_healthy(&self) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next(lane, dose)
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next_start(lane, crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row })
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((rt, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        let _ = rt.update_dose(self.engine.runner.s, lane, dose)?;
        // Always call `note_live_dose` even on 0 -> 0 (e.g. Auto -> Off mid-probe) so any active
        // Phase-1 auto probe is cancelled cleanly; taint only if the applied dose actually changed.
        if st.note_live_dose(lane, rt.current_dose(lane)) {
            self.lanes.steer_taint(lane);
        }
        Ok(())
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        self.lanes.idle(&mut self.engine, stop).map_err(|e| e.to_string())
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Stepped {
        self.engine.check_steer_fault()?;
        let res = self.lanes.step(&mut self.engine, admits, cancels, host)?;
        self.engine.check_steer_fault()?;
        Ok(res)
    }
}

impl Engine<'_, '_> {
    fn check_steer_fault(&self) -> Result<()> {
        if let Some((_, st)) = &self.steer {
            st.check_fault("Qwen3 batch")?;
        }
        Ok(())
    }

    /// What a file holds of a lane's prompt.
    fn contents(&self) -> Result<Contents> {
        let layout = &self.lanes.layout;
        let LaneRows { rows, mut slots, .. } = layout.lane_rows(0, 1)?;
        let state = if layout.layers.iter().all(|l| l.is_full) { vec![] } else { slots.swap_remove(0) };
        Ok(Contents { rows, group: super::reuse::GROUP, state, drafter: vec![] })
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`).
    fn host_sides(&mut self) -> Result<Option<Vec<HostSide>>> {
        let Lanes { layout, kept, hbm, .. } = &self.lanes;
        if kept.slots == 0 {
            return Ok(None);
        }
        let rows = (0..layout.lanes as usize).map(|lane| layout.lane_rows(lane, kept.slots as usize)).collect::<Result<Vec<_>>>()?;
        let lease = self.runner.lease;
        HostSide::open_lanes(self.runner.s, &rows, kept.tile, vec![*hbm], &|| lease.before_program().map_err(|e| e.to_string()))
    }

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

    /// Writes `rows` of lane `lane`'s own rotary tables: the positions of its request.
    fn positions(&mut self, lane: usize, form: Positions, rows: Range<usize>) -> Result<()> {
        let hbm = self.lanes.hbm;
        let at = self.lanes.layout.ropes[lane].map(|t| t.address() - hbm.address());
        let tables = runtime::Tables { buffer: hbm, at, limit: self.lanes.layout.max_ctx.into() };
        let images = self.pictures.as_ref().and_then(|p| p.placed[lane].as_ref());
        let sections = self.sections();
        Ok(tables.write(self.runner.s, self.runner.lease, self.model, self.rope.rope(form), sections, images, rows)?)
    }

    /// How the positions of images divide a head (`None`: the load takes none).
    fn sections(&self) -> Option<[u64; 3]> {
        self.pictures.as_ref().map(|p| p.images.spec.mrope_section)
    }

    /// Reads the next tile of the lane whose images the runner has.
    // TODO(rusty-bends-overhaul): every row of the rotary tables the tile reads, its padding with it,
    // is one the request has there.
    fn read_turn(&mut self, at: Reading, prompt: &[u32], base: usize, stride: Stride) -> Result<runtime::ReadTile> {
        let sections = self.sections();
        self.runner.install_rows(self.model, self.rope, at.positions, sections, at.request, base..base + TURN)?;
        let read = self.runner.read_tile(prompt, base, at.odd, stride)?;
        if read.end > base + TURN {
            return Err(format!("a turn from row {base} read to {}", read.end).into());
        }
        Ok(read)
    }

    /// Makes row `row` of the lane's own rotary tables the one its request has there. Nothing runs
    /// that reads them.
    // TODO(rusty-bends-overhaul): a lane's step reads a row of its own request alone: of its form, and
    // of its images from the first of them on.
    fn own_row(&mut self, lane: usize, row: usize) -> Result<()> {
        let Some(mut held) = self.tables.get_mut(lane).map(std::mem::take) else { return Ok(()) };
        let Reading { request, positions: form, .. } = self.reading[lane];
        let placed = self.pictures.as_ref().and_then(|p| p.placed[lane].as_ref());
        let first = placed.and_then(|v| v.layout.first_image_slot());
        let done = held.update_of(request, form, first, row..row + 1, |r| self.positions(lane, form, r).map_err(|e| e.to_string()));
        self.tables[lane] = held;
        done?;
        Ok(())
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
    // TODO(rusty-bends-overhaul): pictures are validated before taking the steering dose so a
    // refused request leaves neither dose, mark nor queued next dose behind.
    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        self.check_steer_fault()?;
        let prompt = request.prompt.len() as u64;
        let (form, ctx) = self.rope.choose(prompt, request.params.max_new, self.lanes.layout.max_ctx.into());
        let budget = crate::core::budget::SequenceBudget::admit(prompt, Some(request.params.max_new), ctx);
        request.params.max_new = budget.map_or(ctx.saturating_sub(prompt).min(request.params.max_new), |b| b.max_new()).max(1);
        self.requests += 1;
        self.reading[lane] = Reading { positions: form, request: self.requests, ..Reading::default() };
        if let Some(p) = &mut self.pictures {
            let limits = [self.lanes.layout.dims.vocab.into(), self.lanes.layout.max_ctx.into()];
            if let Err(e) = p.begin(lane, &request.prompt, limits) {
                if let Some((_, st)) = &mut self.steer {
                    st.clear_pending(lane);
                }
                return Err(Refused(e.to_string()).into());
            }
        }
        if let Some((rt, st)) = &mut self.steer {
            let has_media = self.pictures.as_ref().is_some_and(|p| p.placed[lane].is_some());
            match st.take_next_start(lane) {
                crate::engine::direct_steer::SteerStart::Fixed(dose) => {
                    // TODO(rusty-bends-overhaul): a failed H2D dose upload is a fatal device fault, never
                    // a soft client Refused, so the worker session terminates before admitting more work.
                    let mark = rt.begin_request(self.runner.s, lane, dose, has_media).map_err(|e| {
                        st.record_fault(e.clone());
                        e
                    })?;
                    st.set_started(lane, rt.current_dose(lane), mark);
                }
                crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                    let _ = rt.begin_request(self.runner.s, lane, 0.0, has_media).map_err(|e| {
                        st.record_fault(e.clone());
                        e
                    })?;
                    st.set_auto_probe(lane, reading, verdict_row);
                }
            }
        }
        Ok(())
    }

    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let Some(p) = &mut self.pictures else { return Ok(false) };
        let (session, lease, card) = (&mut *self.runner.s, self.runner.lease, p.card);
        p.prepare(lane, from..from + TURN, |images| {
            lease.before_program().map_err(|e| Fault::Device(e.to_string()))?;
            card.ok_or_else(|| Fault::Device("no encoder on the card".into()))?.first(session, images)
        })
    }

    fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        self.pictures.as_mut().is_some_and(|p| p.images.inputs.waits(lane, up_to))
    }

    /// Reads the tile one lane would read next.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
        self.check_steer_fault()?;
        self.runner.lease.before_program()?;
        if let Some((rt, _)) = &self.steer {
            self.runner.prepare_steer_prefill(rt.current_dose(lane))?;
        }
        let at = self.reading[lane];
        let fresh = self.lanes.stage.stage(self.runner.s, lane, base, usize::from(at.odd))?;
        if fresh {
            self.runner.reset()?;
        } else if self.staged != Some(lane) {
            self.runner.rows_replaced();
        }
        self.staged = Some(lane);
        // (the runner has the lane's images while it reads)
        self.runner.images = self.pictures.as_mut().and_then(|p| p.placed[lane].take());
        let read = self.read_turn(at, prompt, base, stride);
        let images = self.runner.images.take();
        if let Some(p) = &mut self.pictures {
            p.placed[lane] = images;
        }
        let read = read?;
        self.lanes.stage.read(lane, read.end, usize::from(read.odd))?;
        self.reading[lane] = Reading { odd: read.odd, row: read.row, whole: read.whole, ..at };
        Ok(read.end)
    }

    fn kept(&self) -> Option<Kept> {
        Some(self.lanes.kept)
    }

    /// The form of the request's positions, then any fixed steering mark, then its images.
    fn marks(&self, lane: usize) -> Vec<ImageId> {
        let placed = self.pictures.as_ref().and_then(|p| p.placed[lane].as_ref());
        let form = positions_id(self.reading[lane].positions);
        let steer = self.steer.as_ref().and_then(|(_, st)| st.mark(lane));
        form.into_iter()
            .chain(steer)
            .chain(placed.into_iter().flat_map(|v| v.ids.iter().copied()))
            .collect()
    }

    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        // (nothing is cleared: the state another lane left there goes back to it first, and all that
        // the next tile reads comes in)
        self.runner.lease.before_program()?;
        self.lanes.stage.resume(self.runner.s, lane, from, rows, slot, 0)?;
        self.runner.rows_replaced();
        self.staged = Some(lane);
        self.views.cached(self.runner.live, lane, rows);
        Ok(())
    }

    fn shelves(&self) -> Shelves {
        let Lanes { layout, stage, .. } = &self.lanes;
        let caches = 2 * layout.dims.full.iter().filter(|f| **f).count() as u64;
        Shelves { count: stage.places() - layout.lanes as usize, rows: layout.shelves[1], row_bytes: 2 * u64::from(layout.dims.kv()) * caches }
    }

    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        self.runner.lease.before_program()?;
        self.lanes.stage.park(self.runner.s, lane, shelf, rows, state)?;
        // (the staging holds no lane's rows now)
        self.runner.rows_replaced();
        self.staged = None;
        Ok(())
    }

    fn state_is_whole(&self, lane: usize) -> bool {
        self.reading[lane].whole
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        self.runner.lease.before_program()?;
        self.lanes.stage.keep(self.runner.s, slot)
    }

    fn copies(&mut self, work: Copies) -> Result<()> {
        let lease = self.runner.lease;
        direct_host::with_copies(self.runner.s, &[self.lanes.hbm], &|| lease.before_program().map_err(|e| e.to_string()), work)
    }

    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.check_steer_fault()?;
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
        run_one(self.runner.s, &self.lanes.readout)
    }

    fn prompt_dropped(&mut self, lane: usize) {
        self.lanes.stage.dropped(lane);
    }

    /// A lane without output writes row 0, which keeps the pages in view few: the staging puts that
    /// row back when it takes the lane's rows.
    // TODO(rusty-bends-overhaul): the row a lane without output writes is read by nobody before it
    // is put back.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        self.check_steer_fault()?;
        let b = self.lanes.layout.lanes as usize;
        if [tok_ids.len(), cursors.len(), parked.len()] != [b; 3] {
            return Err("a step of other lanes".into());
        }
        let at: Vec<i32> = cursors.iter().map(|&row| row.max(0)).collect();
        for (lane, &row) in at.iter().enumerate().filter(|(_, row)| **row > 0) {
            self.own_row(lane, row as usize)?;
        }
        let ids: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.upload(self.lanes.layout.tok_ids, &ids)?;
        for (lane, row) in at.iter().enumerate() {
            self.upload(self.lanes.layout.cursors[lane], &row.to_le_bytes())?;
        }
        let s = &mut *self.runner.s;
        run_one(s, &self.lanes.embed)?;
        let view = view_of(self.lanes.views.iter().map(|v| v.0), &at).ok_or("a lane past its context")?;
        for (l, full) in self.lanes.layout.dims.full.iter().enumerate() {
            let programs = if *full { &self.lanes.views[view].1[l] } else { &self.lanes.layers[l][self.parity] };
            for dag in programs {
                run_one(s, dag)?;
            }
        }
        self.parity ^= 1;
        if need_logits {
            run_one(s, &self.lanes.readout)?;
        }
        if self.steer.as_ref().is_some_and(|(_, st)| st.should_verify()) {
            if let Some(st_layout) = self.lanes.layout.steer {
                let raw = self.download(st_layout.pre_buf)?;
                let out = self.download(st_layout.post_buf)?;
                let hid = self.lanes.layout.dims.hidden as usize;
                let (rt, st) = self.steer.as_mut().unwrap();
                let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
                let doses: Vec<f32> = (0..b).map(|lane| rt.current_dose(lane)).collect();
                crate::engine::direct_steer::verify_rows_exact("q3-batch", &raw, &out, hid, dir, &doses)?;
                st.bump_verified();
            }
        }
        Ok(())
    }

    fn tell(&mut self, event: LaneEvent<'_>) {
        if let Some(taps) = &mut self.taps {
            taps.told(self.runner.s, event, StepPlanes::Shared(1));
        }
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

    fn lane_drafted(&mut self, drafts: usize) {
        self.views.drafted(drafts);
    }

    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        self.views.advanced(self.runner.live, lane, pos, elapsed);
    }

    fn lane_retired(&mut self, lane: usize) {
        self.views.retire(lane);
        if let Some((rt, st)) = &mut self.steer {
            let s = &mut *self.runner.s;
            st.retire_lane(lane, || rt.retire_lane(s, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.images.inputs.forget(lane);
        }
    }

    fn lane_fault(&self) -> Result<()> {
        self.check_steer_fault().map_err(Into::into)
    }

    fn auto_probe_row(&self, lane: usize) -> Option<usize> {
        self.steer.as_ref().and_then(|(_, st)| st.auto_probe_row(lane))
    }

    fn resolve_auto_verdict(&mut self, lane: usize, _from_tile: Option<(usize, usize)>) -> Result<bool> {
        let Some((reading, vrow)) = self.steer.as_mut().and_then(|(_, st)| st.take_auto_probe(lane)) else {
            return Ok(false);
        };
        let row = self.runner.read_steer_tile_row(vrow)?;
        let (rt, st) = self.steer.as_mut().ok_or("Qwen3 batch steering runtime missing")?;
        let (verdict, mark) = rt.eval_auto_verdict(self.runner.s, lane, reading, &row).map_err(|e| {
            st.record_fault(e.clone());
            e
        })?;
        if verdict.armed && verdict.dose != 0.0 {
            st.set_started(lane, rt.current_dose(lane), mark);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn lanes_stepped(&mut self) {
        self.views.completed(self.runner.live);
    }

    fn lanes_cleared(&mut self) {
        self.views.clear(self.runner.live);
        if let Some((rt, st)) = &mut self.steer {
            let s = &mut *self.runner.s;
            st.reset_all(|lane| rt.retire_lane(s, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.images.inputs.clear();
        }
    }
}

impl Drop for Engine<'_, '_> {
    fn drop(&mut self) {
        if let Some((_, st)) = self.steer.as_ref().filter(|(_, st)| st.verified_steps() > 0) {
            eprintln!(
                "[q3-batch] GAUDIUM_STEER_VERIFY: {} batched steps verified with 0 mismatches across {} lanes",
                st.verified_steps(),
                self.lanes.layout.lanes,
            );
        }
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
    let mut precision = crate::engine::fp8_graph::WeightPrecision::Auto;
    let (mut fp8_act, mut fp8_cache) = (None, None);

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
            "--precision" => precision = crate::engine::fp8_graph::WeightPrecision::parse(&next(&mut i, a)?).ok_or("--precision takes auto, bf16 or fp8")?,
            "--fp8-act" => fp8_act = Some(PathBuf::from(next(&mut i, a)?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next(&mut i, a)?)),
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
    (cfg.precision, cfg.fp8_act, cfg.fp8_cache) = (precision, fp8_act, fp8_cache);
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
                srv.step_lanes(admits, &[], HostRows::default()).map(|s| s.dones).map_err(String::from)
            })?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        insight::direct::Lanes as Of,
        lane_media::LaneEncoder,
        qwen3::{direct::{engine::{lanes_config, Proposals}, runtime, tests::{model, model_8b}}, tap_model},
    };
    use g2cf_exec::packets::dag::Dag;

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

    const KEEP: LaneKeep = LaneKeep { slots: KEPT, shelves: 2, rows: 4096 };

    fn built(spec: &ModelSpec, lanes: u32, ctx: u32, tables: bool) -> (Q3BatchLayout, Layout, Span) {
        built_for(spec, lanes, ctx, tables, Tapped::default())
    }

    fn built_for(spec: &ModelSpec, lanes: u32, ctx: u32, tables: bool, tapped: Tapped) -> (Q3BatchLayout, Layout, Span) {
        let (one, slab) = shared(spec, ctx);
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let l = Q3BatchLayout::build(&Dims::of(spec).unwrap(), base, PLAN_END - base, lanes, ctx, tables, KEEP, tapped, &one, slab).unwrap();
        (l, one, slab)
    }

    /// The plan of the readers of `lanes` lanes.
    fn readers(spec: &ModelSpec, lanes: u32, ctx: u32) -> DirectPlan {
        let n = lanes.into();
        DirectPlan::planned_lanes(tap_model(spec, spec.kv_dtype), ctx.into(), Of { count: n, rows: n }, true, true, false).unwrap()
    }

    /// The buffers a call reads and the ones it writes.
    fn ends(texts: &Texts, call: &Work) -> [Vec<Span>; 2] {
        match call {
            Work::Product(_, [a, b, c]) => [vec![*a, *b], vec![*c]],
            Work::Kernel(slot, args) => {
                let views = texts.programs[*slot].sig.ops.iter().zip(args);
                let (w, r): (Vec<_>, Vec<_>) = views.partition(|(op, _)| matches!(op, Output(_)));
                [r, w].map(|v| v.iter().map(|x| x.1.buffer).collect())
            }
            Work::Cast(_, _, [x, table, y]) => [vec![x.buffer, table.buffer], vec![y.buffer]],
        }
    }

    /// The readers of the lanes take what one layer of a step leaves in buffers of their own, which no
    /// other call of the step writes; without readers the lanes have none.
    #[test]
    fn the_rows_of_the_lanes_are_where_their_readers_look() {
        for (spec, lanes, ctx) in [(model(false).0, 4, 16_384), (model(true).0, 2, 4096), (model_8b().0, 3, 8192), (model_8b().0, 64, 4096)] {
            let (d, plan) = (Dims::of(&spec).unwrap(), readers(&spec, lanes, ctx));
            let (radar, probe) = (plan.radar_unit().unwrap(), plan.probe_unit().unwrap());
            let (query_row, hidden_row) = plan.row_bytes();
            let l = built_for(&spec, lanes, ctx, false, Tapped::of(Some(&plan))).0;
            let bare = built(&spec, lanes, ctx, false).0;
            let (rows, queries) = (l.kept_rows(probe).unwrap(), l.kept_queries(radar).unwrap());
            assert_eq!((rows.bytes(), queries.len()), (u64::from(lanes) * hidden_row, lanes as usize));
            assert!(queries.iter().all(|q| q.bytes() == query_row));
            plan.check_keys(&l.layers[radar as usize].k_cache).unwrap();
            assert!(bare.kept_rows(probe).is_none() && bare.kept_queries(radar).is_none() && l.kept_rows(probe + 1).is_none());
            let own = rows.bytes() + l.queries_of(radar as usize).iter().map(|q| q.bytes()).sum::<u64>();
            assert_eq!(l.total_bytes - bare.total_bytes, own);
            let mut texts = Texts::new();
            texts.unread = true;
            let counts = page_counts(ctx / KV_CHUNK);
            let paged = load_kernels(&mut texts, &d, lanes, ctx, &counts, false, Path::new("")).unwrap();
            for (&pages, slots) in counts.iter().zip(&paged) {
                let mut users = [vec![], vec![], vec![], vec![]];
                for at in 0..d.layers() {
                    for call in layer_calls(&l, &texts.programs, at, 0, slots, pages).unwrap().iter().flatten() {
                        let [r, w] = ends(&texts, call);
                        let hits = |of: &[Span], s: &[Span]| of.iter().any(|a| s.iter().any(|b| a.overlaps(*b)));
                        let kept = [(&w, &[rows][..]), (&r, &[rows]), (&w, &queries), (&r, &queries)];
                        kept.iter().zip(&mut users).filter(|((of, s), _)| hits(of, s)).for_each(|(_, u)| u.push(at as u64));
                    }
                }
                users.iter_mut().for_each(Vec::dedup);
                assert_eq!(users, [vec![probe], vec![probe + 1], vec![radar], vec![radar]], "{lanes} lanes of {ctx} over {pages} pages");
            }
        }
        // no rows of a layer without attention, or of none
        let (one, slab) = shared(&model(false).0, 4096);
        let (d, base) = (Dims::of(&model(false).0).unwrap(), PLAN_BASE + one.bytes.next_multiple_of(1 << 30));
        for tapped in [Tapped { queries: Some(0), ..Tapped::default() }, Tapped { output: Some(64), ..Tapped::default() }] {
            let refused = Q3BatchLayout::build(&d, base, PLAN_END - base, 2, 4096, false, KEEP, tapped, &one, slab).err().unwrap();
            assert!(refused.to_string().contains("no rows for the readers"), "{refused}");
        }
    }

    #[test]
    fn a_watched_load_keeps_the_rows_of_every_layer() {
        for (spec, lanes, ctx) in [(model(false).0, 4, 16_384), (model(true).0, 2, 4096), (model_8b().0, 3, 8192)] {
            let d = Dims::of(&spec).unwrap();
            let l = built_for(&spec, lanes, ctx, false, Tapped { all: true, ..Tapped::default() }).0;
            let rows: Vec<Span> = (0..d.layers() as u64).map(|unit| l.kept_rows(unit).unwrap()).collect();
            let each = u64::from(lanes * d.hidden) * 2;
            // (one behind the other: a row of all of them is one transfer)
            assert!(rows.iter().all(|r| r.bytes() == each) && rows.windows(2).all(|r| r[0].address() + each == r[1].address()));
            assert!(l.kept_rows(d.layers() as u64).is_none());
            assert_eq!(l.total_bytes - built(&spec, lanes, ctx, false).0.total_bytes, each * d.layers() as u64);
            let mut texts = Texts::new();
            texts.unread = true;
            let counts = page_counts(ctx / KV_CHUNK);
            let paged = load_kernels(&mut texts, &d, lanes, ctx, &counts, false, Path::new("")).unwrap();
            let (&pages, slots) = counts.iter().zip(&paged).last().unwrap();
            for at in 0..d.layers() {
                let mut users = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
                for call in layer_calls(&l, &texts.programs, at, 0, slots, pages).unwrap().iter().flatten() {
                    for (of, users) in ends(&texts, call).iter().zip(&mut users) {
                        users.extend((0..rows.len()).filter(|&i| of.iter().any(|s| s.overlaps(rows[i]))));
                    }
                }
                let [read, written] = users.map(|u| u.into_iter().collect::<Vec<_>>());
                assert_eq!((read, written), (at.checked_sub(1).into_iter().collect(), vec![at]), "layer {at} of {lanes} lanes");
            }
        }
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
        assert!(Dims::of(&super::super::tests::model_35b(false)).unwrap_err().contains("routed experts"));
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

    /// The lanes of an FP8 load read codes wherever the weight is FP8, through the kernels its
    /// one-lane step launches, at every number of lanes.
    #[test]
    fn fp8_lanes_take_the_contracts_of_one_lane() {
        for spec in [model(true).0, ModelSpec { fp8_weights: true, bf16_sites: [0, 35].map(|l| format!("L{l}_h2")).into(), ..model_8b().0 }] {
            let d = &Dims::of(&spec).unwrap();
            for lanes in [1, 2, 3, 7, 8, 13, 16, 17, 64] {
                for p in fp8_programs(d, lanes).unwrap().iter().flatten() {
                    let s = &p.sig.space;
                    let boxes: u32 = (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
                    assert!((1..=24).contains(&boxes), "{} at {lanes} lanes: {boxes} boxes", p.file);
                }
            }
            let (l, one, slab) = built(&spec, 5, 4096, false);
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, d, 5, 4096, &[1], false, Path::new("")).unwrap();
            for at in 0..d.layers() {
                let q = l.layers[at].quant;
                assert_eq!((q.h.is_some(), q.o.is_some(), q.gate.is_some()), (true, true, !spec.mlp_in_bf16(&format!("L{at}_"))));
                let weights = slab.address()..slab.address() + one.weight_bytes;
                let (mut codes, mut plain) = (0, 0);
                for w in layer_calls(&l, &texts.programs, at, 0, &slots[0], 1).unwrap().iter().flatten() {
                    // (of the products, those of a weight; the others are the attention's)
                    if let Work::Product(Operation::Gemm(_), [a, b, c]) = w {
                        assert!(weights.contains(&b.address()));
                        let eight = [l.h8_buf[0], l.h8_buf[1], l.h8_buf[2], l.o_in8, l.m8].contains(a);
                        // a row times a result's columns is the weight, in codes of one byte or values of two
                        assert_eq!(a.bytes() / 5 * (c.bytes() / 10), b.bytes());
                        if eight { codes += 1 } else { plain += 1 }
                    }
                }
                let front = if d.full[at] { [3, 0] } else { [1, 1] };
                let block = if spec.mlp_in_bf16(&format!("L{at}_")) { [0, 3] } else { [3, 0] };
                assert_eq!([codes, plain], [front[0] + block[0] + 1, front[1] + block[1]], "layer {at}");
            }
        }
        // one lane more than a wider walk begins at takes the walk of one row
        let big = Arena::hbm(PLAN_BASE, 1 << 30).unwrap().backing();
        for m in [1, 16, 17, 64] {
            fp8_gemm(m, 4096, 12_288, big.subspan(0, u64::from(m) * 4096).unwrap(), big.subspan(1 << 20, 4096 * 12_288).unwrap(), big.subspan(1 << 28, u64::from(m) * 24_576).unwrap()).unwrap();
        }
    }

    /// The logits of as many lanes as a load takes fit the program that makes them.
    #[test]
    fn a_program_holds_the_readout_of_every_number_of_lanes() {
        let big = Arena::hbm(PLAN_BASE, 8 << 30).unwrap().backing();
        for (spec, most) in [(model(false).0, 243), (model_8b().0, 149)] {
            let d = &Dims::of(&spec).unwrap();
            for m in 1..=64 {
                let [rows, logits] = [d.hidden, d.vocab].map(|n| u64::from(m) * u64::from(n) * 2);
                let weight = u64::from(d.hidden) * u64::from(d.vocab) * 2;
                let at = |from: u64, bytes| big.subspan(from << 30, bytes).unwrap();
                let op = readout(d, m, [at(0, rows), at(1, weight), at(6, logits)]).unwrap();
                assert!(if m <= 16 { tiles(&op) < 10 } else { tiles(&op) == most }, "{m} lanes: {} tiles", tiles(&op));
                let pages = Dag::tiled_window_pages(&[Node { op, after: vec![] }], &[], 128);
                assert!(pages.as_ref().is_ok_and(|n| *n <= 24), "{m} lanes: {pages:?}");
            }
        }
    }

    /// What the program builder refuses: a call that waits for more than 64 others, and one that
    /// reads a buffer its own program writes in part.
    #[test]
    fn every_program_writes_what_its_calls_read_together() {
        // (the third: FP8 weights, but the feed-forward blocks of the two layers looked at in one model)
        let mixed = ModelSpec { fp8_weights: true, bf16_sites: ["L3_h2".into()].into(), ..model_8b().0 };
        let both = [model(false).0, model_8b().0, model(true).0, mixed];
        for (spec, lanes, ctx) in [(2, 4, 4096), (2, 3, 16_384), (2, 64, 4096), (3, 4, 4096), (3, 2, 131_072), (3, 64, 8192), (0, 4, 4096), (0, 4, 16_384), (0, 64, 4096), (0, 2, 262_144), (0, 4, 65_536), (1, 4, 4096), (1, 2, 40_960), (1, 2, 131_072), (1, 64, 8192)].map(|(m, l, c)| (&both[m], l, c)) {
            let d = &Dims::of(spec).unwrap();
            let layout = built(spec, lanes, ctx, false).0;
            let mut texts = Texts::new();
            texts.unread = true;
            let counts = page_counts(ctx / KV_CHUNK);
            let paged = load_kernels(&mut texts, d, lanes, ctx, &counts, false, Path::new("")).unwrap();
            for (l, (&pages, slots)) in [0, 3].iter().flat_map(|l| counts.iter().zip(&paged).map(move |c| (*l, c))) {
                let groups = layer_calls(&layout, &texts.programs, l, 0, slots, pages).unwrap();
                let programs = split(&groups);
                assert_eq!(programs.iter().map(Vec::len).sum::<usize>(), groups.iter().map(Vec::len).sum::<usize>());
                for calls in programs {
                    assert!(calls.len() <= CALLS, "{lanes} lanes of {ctx}: {}", calls.len());
                    let mut written: Vec<Span> = Vec::new();
                    for call in calls {
                        let [reads, writes] = ends(&texts, call);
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
            let plans = Plan::of(&cfg, spec, &one, Tapped::default()).unwrap();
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
            // Shelves are billed on top, in memory and in command pages, and change nothing else.
            let told = |rows| EngineConfig { park_told: Some((2, rows)), prefix_slots: 1, ..cfg.clone() };
            let bare = &Plan::of(&EngineConfig { prefix_slots: 1, ..cfg.clone() }, spec, &one, Tapped::default()).unwrap()[0];
            let shelved = &Plan::of(&told(1000), spec, &one, Tapped::default()).unwrap()[0];
            assert_eq!((shelved.bytes[0], shelved.bytes[1]), (bare.bytes[0], bare.bytes[1]));
            assert!(shelved.bytes[3] >= 2 * shelved.keep.rows * row);
            let pages = shelved.commands.command_pages - bare.commands.command_pages;
            assert!((1..=64).contains(&pages), "{lanes} x {ctx}: two shelves of {} rows take {pages} pages", shelved.keep.rows);
            let parked = runtime::plans(&told(1000), spec, &Proposals::Plain, false, Some(false)).unwrap();
            assert_eq!(parked[0].part_bytes("kv-park"), shelved.bytes[3]);
            // So are the lanes' readers, with the rows kept for them (a plan ends on a whole page).
            let taps = readers(spec, lanes, ctx);
            let [with, without] = [Some(&taps), None].map(|t| runtime::lanes_plan(&cfg, spec, &one, None, t).unwrap().total_bytes());
            let tapped = &Plan::of(&cfg, spec, &one, Tapped::of(Some(&taps))).unwrap()[0];
            assert!((0..4096).contains(&(with - without - (taps.hbm_bytes() + tapped.total() - p.total()))));
            assert!(tapped.total() > p.total() && tapped.commands.command_pages == p.commands.command_pages);
        }
        assert!(Plan::of(&config(1, 4096), &narrow, &shared(&narrow, 4096).0, Tapped::default()).unwrap().is_empty());
        // the worker is told the shelves the lanes were settled with
        let told = EngineConfig { park_told: Some((3, 65_536)), ..config(2, 65_536) };
        assert_eq!(super::super::park_told(&told, false).unwrap(), (3, 65_536));
        assert_eq!(super::super::park_told(&config(2, 65_536), false).unwrap(), (0, 0));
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
                // Host memory takes that row from there, and the others from the caches.
                let slots = l.kept_pairs(&one, slab).unwrap().len() / 3;
                assert_eq!(slots as u64, if l.layers.iter().any(|ly| !ly.is_full) { KEPT } else { 0 });
                let rows = l.lane_rows(lane, slots.max(1)).unwrap();
                let (saved, heads) = (rows.layout(1024).unwrap().rows, p.spared.len());
                let first = saved.tile_ranges(0).unwrap();
                assert_eq!((first.len(), saved.tiles()), (2 * heads, u64::from(ctx) / 1024));
                for two in first.chunks(2) {
                    let head = two[0].1;
                    let (a, _) = p.spared.iter().find(|(_, b)| (b.address(), b.bytes()) == two[0]).unwrap();
                    let (c, own) = p.chunks[0].iter().find(|(c, _)| c.overlaps(*a)).unwrap();
                    assert_eq!(two[1], (own.address() + a.address() - c.address() + head, 1023 * head));
                }
                assert!(saved.tile_ranges(1).unwrap().iter().all(|r| !(l.spared[lane].address()..l.spared[lane].address() + row).contains(&r.0)));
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
            assert_eq!(kept.len() as u64, if recurrent > 0 { KEEP.places(3) } else { 0 });
            // The shelves have a lane's caches up to their own end, in the same places of the staging.
            for shelf in 3..5 {
                let (p, lane) = (l.stage_pairs(&one, slab, own, shelf).unwrap(), l.stage_pairs(&one, slab, own, 0).unwrap());
                assert_eq!((p.chunks.len(), p.save.len(), p.load.len(), p.spared.len()), (1, 0, 0, 0));
                assert!(p.pages().unwrap() > 0);
                for ((a, b), (c, _)) in p.chunks[0].iter().zip(&lane.chunks[0]) {
                    assert_eq!((a.address(), a.bytes()), (c.address(), b.bytes()));
                }
                let row = 4 * u64::from(l.dims.kv()) * l.layers.iter().filter(|ly| ly.is_full).count() as u64;
                assert_eq!(p.chunks[0].iter().map(|(_, b)| b.bytes()).sum::<u64>(), KEEP.rows * row);
                lanes.extend(p.chunks[0].iter().map(|(_, b)| (b.address(), b.bytes())));
            }
            assert!(l.stage_pairs(&one, slab, own, 5).is_err());
            for lane in (0..3).filter(|_| recurrent > 0) {
                let places = l.lane_rows(lane, KEPT as usize).unwrap().slots;
                for (own, pairs) in places.iter().zip(&kept[lane * KEPT as usize..]) {
                    assert!(own.len() == pairs.len() && pairs.iter().all(|(_, b)| own.contains(b)));
                }
            }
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

    /// Lanes that read images have rotary tables of their own and run the load's encoder. The plan
    /// bills both, and the programs of the lanes fit beside it.
    #[test]
    fn lanes_that_read_images_are_planned_with_their_encoder() {
        use crate::verified::VisDevice::VisHost;
        let spec = model(false).0;
        let vs = crate::vision::test_util::qwen38_vision_spec();
        for (lanes, ctx) in [(4, 16_384), (2, 131_072)] {
            let (one, _) = shared(&spec, ctx);
            let images = EngineConfig { vision_max_patches: 4096, ..config(lanes, ctx) };
            let plan = |cfg: &EngineConfig, vs| runtime::lanes_plan(cfg, &spec, &one, vs, None).unwrap();
            let text = plan(&config(lanes, ctx), None);
            assert_eq!(plan(&images, None).totals(), text.totals(), "a load that takes text alone");
            let card = plan(&images, Some(&vs));
            let host = plan(&EngineConfig { vision_device: VisHost, ..images.clone() }, Some(&vs));
            let tables = u64::from(lanes) * u64::from(ctx) * 1024;
            for (seen, encoder) in [(&card, true), (&host, false)] {
                assert_eq!(seen.part_bytes("lanes"), text.part_bytes("lanes") + tables, "{lanes} x {ctx}");
                assert_eq!([seen.part_bytes("vision tower") > 0, seen.part_bytes("vision workspace") > 0], [encoder; 2]);
            }
            assert_eq!(card.totals()[0] - host.totals()[0], card.part_bytes("vision tower"));
            assert_eq!([1, 2].map(|i| card.totals()[i]), [1, 2].map(|i| text.totals()[i]));
        }
    }

    /// A lane's images are encoded just before the tiles that hold them, and none stays in place for
    /// a request without images.
    #[test]
    fn a_lanes_images_come_in_before_the_tiles_that_hold_them() {
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let image = |v| crate::engine::direct_image::tests::image(&vs, (2, 3), v);
        let row = vs.out_hidden as usize;
        let mut prompt = vec![7; 2200];
        for at in [2, 1500] {
            prompt[at..at + 6].fill(vs.image_token_id as u32);
        }
        let limits = [vs.image_token_id as u64 + 1, 4096];
        let text = vec![7; 2200];
        // (what an image became says which one it was)
        let encode = |own: &mut Pictures, at| own.prepare(1, at, |im| Ok(vec![vec![im[0].pixels[0]; 6 * row]])).unwrap();
        let value = |own: &Pictures, pos| {
            let all = own.placed[1].as_ref().unwrap();
            let put = all.overlap(pos, 8, 4096).unwrap();
            all.part(&put[0], 0).ok().map(|b| (b.len() / all.row_bytes(), b[0]))
        };
        let cfg = EngineConfig { vision_max_patches: 4096, ..config(2, 4096) };
        let mut own = Pictures::new(&cfg, &vs, LaneInputs::new(2, LaneEncoder::Card), None);
        own.images.inputs.bring(1, vec![image(1), image(2)]);
        own.begin(1, &prompt, limits).unwrap();
        assert_eq!((value(&own, 0), value(&own, 1496)), (None, None));
        assert!(encode(&mut own, 0..TURN) && !encode(&mut own, 0..TURN));
        assert_eq!((value(&own, 0), value(&own, 1496)), (Some((6, 1)), None));
        assert!(encode(&mut own, TURN..2 * TURN) && !encode(&mut own, 0..4096));
        assert_eq!(value(&own, 1496), Some((4, 2)));
        let report = own.report(1).unwrap();
        assert_eq!((report.images, report.reused_images, report.image_tokens), (2, 0, 12));
        assert_eq!(report.rope_delta, own.placed[1].as_ref().unwrap().layout.delta);
        assert!(own.placed[0].is_none() && own.report(0).is_none(), "the other lane has none of them");
        // the next turn of the conversation brings them again; a text request has none
        own.images.inputs.bring(1, vec![image(1), image(2)]);
        own.begin(1, &prompt, limits).unwrap();
        assert_eq!((value(&own, 0), value(&own, 1496)), (Some((6, 1)), Some((4, 2))));
        assert!(!encode(&mut own, 0..4096) && own.report(1).unwrap().reused_images == 2);
        own.begin(1, &text, limits).unwrap();
        assert!(own.placed[1].is_none() && own.report(1).is_none() && !encode(&mut own, 0..4096));
        // images without their places in the prompt end the request and leave nothing
        own.images.inputs.bring(1, vec![image(1)]);
        assert!(own.begin(1, &prompt, limits).is_err());
        assert!(own.placed[1].is_none() && own.report(1).is_none());
        // a request that is refused leaves the lane what the next one needs
        own.images.inputs.bring(1, vec![image(1), image(2)]);
        own.begin(1, &prompt, limits).unwrap();
        assert_eq!(value(&own, 1496), Some((4, 2)));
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
        // (the readers of the lanes are planned from the probes file)
        let read = |c: &EngineConfig| c.probes_file.as_ref().map_or(Err("no probes".into()), |_| plan(c));
        assert!(lanes_config(&EngineConfig { probes_file: Some("p".into()), ..asked.clone() }, 45 << 30, read).unwrap().probes_file.is_some());
        // A worker, which is told the positions and the shelves alone, settles what its parent did.
        let shelved = |c: &EngineConfig| Ok(plan(c)? + (c.park_told.unwrap_or_default().0 << 30));
        for (card, shelves) in [(48, 3), (60, 8), (45, 0), (42, 0)] {
            let park = Some(crate::prefix_park::Config { bytes: 8 << 30, rows: 8192, copy: Default::default() });
            let parent = lanes_config(&EngineConfig { park, ..asked.clone() }, card << 30, shelved).unwrap();
            assert_eq!(parent.park_told.unwrap_or_default().0, shelves, "{card}");
            let told = EngineConfig { prefix_slots: parent.prefix_slots, park_told: Some(parent.park_told.unwrap_or_default()), ..config(4, 40_960) };
            let worker = lanes_config(&told, card << 30, shelved).unwrap();
            let of = |c: &EngineConfig| (c.direct_tall, LaneKeep::of(c, KV_CHUNK.into()), shelved(c).unwrap());
            assert_eq!(of(&worker), of(&parent), "{card}");
        }
        let e = kept(30).unwrap_err();
        for part in ["4 lanes of 40960 positions", "41.00 GiB", "take 30.00", "is 28672 positions a lane (114688 in total)"] {
            assert!(e.contains(part), "{part}: {e}");
        }
        assert!(kept(4).unwrap_err().contains("no context fits"));
        let e = lanes_config(&asked, u64::MAX, |c| if c.max_ctx > 8192 { Err("no command pages".into()) } else { plan(c) }).unwrap_err();
        assert!(e.contains("no command pages") && e.contains("8192 positions a lane"), "{e}");
        // An option no smaller load would cure is refused with its own reason; one of room says so.
        let of = |why: &str| lanes_config(&asked, u64::MAX, |_| Err(why.into())).unwrap_err();
        assert_eq!(of("--context-radar needs a profile"), "--context-radar needs a profile");
        let full = crate::engine::direct_hbm::no_room("no command pages");
        assert!(of(&full).starts_with("4 lanes of 40960 positions do not fit: no command pages"));
    }

    /// Multi-lane Qwen3 steering keeps strict SSA (single writer per span, disjoint outputs),
    /// adds zero HBM/pages/windows when off, and bills `steer-workspace` cleanly when on.
    #[test]
    fn steered_q3_lanes_preserve_strict_ssa_and_bill_buffers_on_bf16_and_fp8() {
        // (with a reader of the steered layer, whose rows need no place of their own, or with every layer watched)
        for (spec, lanes, ctx, sl, all) in [
            (model(false).0, 4u32, 4096u32, 3usize, false),
            (model(true).0, 4, 4096, 3, true),
            (model_8b().0, 4, 4096, 12, true),
            (ModelSpec { fp8_weights: true, ..model_8b().0 }, 4, 4096, 12, false),
        ] {
            let d = &Dims::of(&spec).unwrap();
            let one_plain = Proposals::Plain.layout_observed_steered(&spec, ctx.into(), false, false, false, None).unwrap().1;
            let one_steer = Proposals::Plain.layout_observed_steered(&spec, ctx.into(), false, false, false, Some(sl)).unwrap().1;
            let cfg = config(lanes, ctx);
            let tapped = Tapped { queries: None, output: Some(sl), all };
            let p_plain = &Plan::of(&cfg, &spec, &one_plain, Tapped::default()).unwrap()[0];
            let p_steer = &Plan::of(&cfg, &spec, &one_steer, tapped).unwrap()[0];
            let bare = Plan::of(&cfg, &spec, &one_steer, Tapped::default()).unwrap()[0].total();
            assert_eq!(p_steer.total() > bare, all);
            assert_eq!(p_plain.steer_bytes, 0);
            assert!(p_steer.steer_bytes > 0);
            assert_eq!(p_plain.bytes[0], p_steer.bytes[0]);
            assert_eq!(p_plain.bytes[1], p_steer.bytes[1]);
            assert_eq!(p_steer.commands.kernel_windows, p_plain.commands.kernel_windows + 1);
            assert!(p_steer.commands.command_pages >= p_plain.commands.command_pages);

            // Verify strict SSA at the steered layer: every output span written once, disjoint from inputs.
            let slab = Arena::hbm(PLAN_BASE, one_steer.bytes).unwrap().backing();
            let base = PLAN_BASE + one_steer.bytes.next_multiple_of(1 << 30);
            let layout = Q3BatchLayout::build(d, base, PLAN_END - base, lanes, ctx, false, KEEP, tapped, &one_steer, slab).unwrap();
            let steer = layout.steer.unwrap();
            let kept = [sl, sl + 1].map(|l| layout.kept_rows(l as u64));
            assert_eq!((steer.layer, kept, kept[1].is_some()), (sl, [Some(steer.pre_buf), layout.left(sl + 1)], all));
            let mut texts = Texts::new();
            texts.unread = true;
            let counts = page_counts(ctx / KV_CHUNK);
            let paged = load_kernels(&mut texts, d, lanes, ctx, &counts, true, Path::new("")).unwrap();
            let groups = layer_calls(&layout, &texts.programs, sl, 0, &paged[0], 1).unwrap();
            let mut saw_steer = false;
            for calls in split(&groups) {
                let mut written: Vec<Span> = Vec::new();
                for call in calls {
                    let (reads, writes): (Vec<Span>, Vec<Span>) = match call {
                        Work::Product(_, [a, b, c]) => (vec![*a, *b], vec![*c]),
                        Work::Kernel(slot, args) => {
                            if texts.programs[*slot].file == crate::engine::direct_steer::STEER_KERNEL.file {
                                saw_steer = true;
                            }
                            let views = texts.programs[*slot].sig.ops.iter().zip(args);
                            let (w, r): (Vec<_>, Vec<_>) = views.partition(|(op, _)| matches!(op, Output(_)));
                            (r.iter().map(|x| x.1.buffer).collect(), w.iter().map(|x| x.1.buffer).collect())
                        }
                        Work::Cast(_, _, [x, table, y]) => (vec![x.buffer, table.buffer], vec![y.buffer]),
                    };
                    for r in reads {
                        let from: Vec<_> = written.iter().filter(|w| w.overlaps(r)).collect();
                        let bytes: u64 = from.iter().map(|w| (w.address() + w.bytes()).min(r.address() + r.bytes()) - w.address().max(r.address())).sum();
                        assert!(from.is_empty() || bytes == r.bytes());
                    }
                    assert!(writes.iter().all(|w| written.iter().all(|x| !x.overlaps(*w))), "duplicate write in steered layer {sl}");
                    written.extend(writes);
                }
            }
            assert!(saw_steer, "expected gaudium_steer call in layer {sl}");
            // The next layer reads the steered rows, and nothing behind the steering writes over what the readers take.
            assert_ne!(layout.rows_into(sl + 1), steer.pre_buf);
            let next = layer_calls(&layout, &texts.programs, sl + 1, 0, &paged[0], 1).unwrap();
            for call in next.iter().flatten() {
                let writes: Vec<Span> = match call {
                    Work::Product(_, [_, _, c]) => vec![*c],
                    Work::Kernel(slot, args) => texts.programs[*slot].sig.ops.iter().zip(args).filter(|(op, _)| matches!(op, Output(_))).map(|x| x.1.buffer).collect(),
                    Work::Cast(_, _, [_, _, y]) => vec![y.buffer],
                };
                assert!(writes.iter().all(|w| !w.overlaps(steer.pre_buf)));
            }
        }
    }
}

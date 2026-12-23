//! Generalized continuous-batching Direct-SCAL engine for the dense Qwen3 models (BF16), whose
//! sizes come from the checkpoint ([`Dims`]).
//! Supports any `lanes in 1..=64` (subject to 96 GiB HBM fit) at 4,096 positions and up,
//! greedy + parallel host temperature/top-k/top-p sampling, standalone JSONL CLI
//! (`--q3-direct-batch`), and `--serve --parallel N` HTTP multi-lane serving.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::abi::{space, Program, Sig, Texts};
use super::product::keeps_rows;
use super::catalog::{
    made::{ADD_NORMP_PIN, ATTN128_COMBINEX_PIN, ATTN128_POST_PIN, ATTN128_PREP_PIN},
    ADD_NORM_PIN, ATTN_COMBINEX_PIN, ATTN_POST_F32_PIN, ATTN_PREP_PIN, ATTN_SOFTMAX_CHUNKX_PIN,
    DIRECT_DF_EMBED_PIN, DIRECT_DF_MUL_PIN, DIRECT_SILU_PIN, GA_ARGMAX_PIN, GA_RMSNORM_PIN,
    GDN_F32S_PIN, GDN_GATE_PIN, GDN_POSTD_PIN, GDN_PREPSD_PIN,
};
use crate::engine::direct_load;
use crate::engine::packer::WeightPacker;
use crate::engine::{EngineConfig, GenParams};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, Element::*, Operand::{Input, Output}, H6_BYTES, H6_VERSION},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use crate::dfusion::BatchTeacher;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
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
    /// The longest context of a lane: the positions the checkpoint states, whose rotary table every
    /// lane shares.
    reach: u32,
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
            reach: n(m.stated_ctx.unwrap_or(262_144).min(262_144))? / KV_CHUNK * KV_CHUNK,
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

fn transpose_bf16(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut dst = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        for c in 0..cols {
            let si = (r * cols + c) * 2;
            let di = (c * rows + r) * 2;
            dst[di] = src[si];
            dst[di + 1] = src[si + 1];
        }
    }
    dst
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn add_one_bf16(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len());
    for pair in src.chunks_exact(2) {
        let v = bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])) + 1.0;
        dst.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    dst
}

/// How the lanes read prompts, for the load log.
fn prompt_note(lanes: u32) -> String {
    format!(
        "[q3-batch] prompts are read one token per step with {lanes} lanes, no faster than a reply is written: \
         10,000 prompt tokens take as long as 10,000 reply tokens. One lane (--parallel 1) reads them in tiles of up to 512"
    )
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
                ly.qn_w, ly.kn_w, layout.rope_c, layout.rope_s, layout.cursors[lane],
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
    k_cache: Vec<Span>,
    v_cache: Vec<Span>,
}

struct Q3BatchLayout {
    dims: Dims,
    base: u64,
    lanes: u32,
    max_ctx: u32,
    weight_bytes: u64,
    kv_bytes: u64,
    scratch_bytes: u64,
    total_bytes: u64,
    embed_table: Span,
    w_final: Span,
    w_lm: Span,
    rope_c: Span,
    rope_s: Span,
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
    fn offset(&self, s: Span) -> u64 {
        s.address() - self.base
    }

    fn required_hbm_bytes(d: &Dims, lanes: u32, max_ctx: u32) -> Result<u64> {
        let dummy = Self::build(d, 0x1001_6000_8000_0000, 256 << 30, lanes, max_ctx)?;
        Ok(dummy.total_bytes.next_multiple_of(4096))
    }

    fn build(d: &Dims, base: u64, capacity: u64, lanes: u32, max_ctx: u32) -> Result<Self> {
        if !(1..=64).contains(&lanes) {
            return Err(format!("q3 batch lanes must be 1..=64, got {lanes}").into());
        }
        // TODO(rusty-bends-overhaul): no lane has a position past those the model's own rotary
        // table states.
        if !(KV_CHUNK..=d.reach).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("several lanes of this model take a context of 4096..={} each (a multiple of 4096), got {max_ctx}", d.reach).into());
        }
        let nch = max_ctx / KV_CHUNK;
        let b = u64::from(lanes);
        let h = u64::from(d.hidden);
        let inter = u64::from(d.inter);
        let v = u64::from(d.vocab);
        let nkv_ch = u64::from(d.kv_heads * nch);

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

        let w0 = al.used;
        let embed_table = al.take(v * h * 2)?;
        let w_final = al.take(h * 2)?;
        let w_lm = al.take(v * h * 2)?;
        let rope_c = al.take(128 * u64::from(max_ctx) * 4)?;
        let rope_s = al.take(128 * u64::from(max_ctx) * 4)?;
        let zero_slot = al.take(4)?;
        let empty = zero_slot;

        let mut layers = Vec::with_capacity(d.layers());
        for l in 0..d.layers() {
            let full = d.full[l];
            let w_in = al.take(h * 2)?;
            let w_post = al.take(h * 2)?;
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
                        al.take(u64::from(d.qg()) * h * 2)?,
                        al.take(u64::from(d.kv()) * h * 2)?,
                        al.take(u64::from(d.kv()) * h * 2)?,
                        al.take(u64::from(d.head) * 4)?,
                        al.take(u64::from(d.head) * 4)?,
                    )
                } else {
                    (
                        al.take(u64::from(QKVZ_DIM) * h * 2)?,
                        al.take(u64::from(BA_DIM) * h * 2)?,
                        al.take(u64::from(QKV_DIM) * 4 * 4)?,
                        al.take(u64::from(QKV_DIM) * 4)?,
                        al.take(u64::from(GDN_HVP) * 4)?,
                        al.take(u64::from(GDN_HVP) * 4)?,
                        al.take(u64::from(GDN_DL) * 4)?,
                        empty,
                        empty,
                        empty,
                        empty,
                        empty,
                    )
                };
            let w_o = al.take(h * u64::from(d.core()) * 2)?;
            let w_gate = al.take(inter * h * 2)?;
            let w_up = al.take(inter * h * 2)?;
            let w_down = al.take(h * inter * 2)?;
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
                k_cache: Vec::new(),
                v_cache: Vec::new(),
            });
        }
        let weight_bytes = al.used - w0;

        let kv0 = al.used;
        let s_bytes = 64u64 * 256 * u64::from(GDN_HV) * 4;
        let cs_bytes = u64::from(QKV_DIM) * 3 * 4;
        let kv_lane_bytes = u64::from(d.head) * u64::from(KV_CHUNK) * nkv_ch * 2;
        for ly in &mut layers {
            if ly.is_full {
                for _ in 0..lanes {
                    ly.k_cache.push(al.take(kv_lane_bytes)?);
                    ly.v_cache.push(al.take(kv_lane_bytes)?);
                }
            } else {
                for bank in 0..2 {
                    for _ in 0..lanes {
                        ly.s_bank[bank].push(al.take(s_bytes)?);
                        ly.cs_bank[bank].push(al.take(cs_bytes)?);
                    }
                }
            }
        }
        let kv_bytes = al.used - kv0;

        let sc0 = al.used;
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
        let scratch_bytes = al.used - sc0;

        Ok(Self {
            dims: d.clone(),
            base,
            lanes,
            max_ctx,
            weight_bytes,
            kv_bytes,
            scratch_bytes,
            total_bytes: al.used,
            embed_table,
            w_final,
            w_lm,
            rope_c,
            rope_s,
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

pub fn serving_bytes_batch(spec: &ModelSpec, lanes: u32, max_ctx: u32) -> std::result::Result<u64, String> {
    let req = Q3BatchLayout::required_hbm_bytes(&Dims::of(spec)?, lanes, max_ctx).map_err(|e| e.to_string())?;
    crate::engine::direct_owner::stock_total(req)
}

pub(crate) fn plan_report_batch(
    spec: &ModelSpec,
    lanes: u32,
    max_ctx: u32,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    let d = Dims::of(spec)?;
    let req = Q3BatchLayout::required_hbm_bytes(&d, lanes, max_ctx).map_err(|e| e.to_string())?;
    let layout = Q3BatchLayout::build(&d, 0x1001_6000_8000_0000, req, lanes, max_ctx)
        .map_err(|e| e.to_string())?;
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        "qwen3 bf16 weights",
        layout.weight_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatKv,
        "kv-gdn-batch",
        "batched kv and gdn states",
        layout.kv_bytes,
    );
    mem_report.add(
        crate::verified::HbmCat::CatScratch,
        "direct-batch-scratch",
        "batched activations",
        layout.scratch_bytes,
    );
    let accounted = mem_report.total_bytes();
    if layout.total_bytes > accounted {
        mem_report.add(
            crate::verified::HbmCat::CatOther,
            "layout",
            "alignment pad",
            layout.total_bytes - accounted,
        );
    }
    crate::engine::direct_owner::stock_report(mem_report, req)
}

pub struct Q3BatchEngine {
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    hbm: ResidentBuffer,
    layout: Q3BatchLayout,
    embed_dag: PreparedDag,
    /// The programs of the recurrent layers, of either parity (none of a layer with attention).
    layer_dags: Vec<[Vec<PreparedDag>; 2]>,
    /// The programs of the layers with attention over the first pages of every lane, with the
    /// number of pages, ascending.
    views: Vec<(u32, Vec<Vec<PreparedDag>>)>,
    readout_dag: PreparedDag,
    parity: usize,
    pub eos_ids: Vec<u32>,
    zero_s: Vec<u8>,
    zero_cs: Vec<u8>,
}

impl Q3BatchEngine {
    pub fn open(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
    ) -> Result<Self> {
        Self::open_with_parent(model_dir, kernels_dir, h6_path, lanes, max_ctx, None)
    }

    fn open_with_parent(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
        parent: Option<u32>,
    ) -> Result<Self> {
        let spec = crate::engine::model_spec(model_dir)?;
        let d = &Dims::of(&spec)?;
        let eos_ids: Vec<u32> = spec.eos_token_ids.iter().filter_map(|&x| u32::try_from(x).ok()).collect();

        let mut h6_bytes = Vec::new();
        File::open(h6_path)?.read_to_end(&mut h6_bytes)?;
        if h6_bytes.len() as u64 != H6_BYTES {
            return Err(format!("H6 file {} has {} bytes, expected {H6_BYTES}", h6_path.display(), h6_bytes.len()).into());
        }
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;

        let mut texts = Texts::new();
        let counts = page_counts(max_ctx / KV_CHUNK);
        let paged = load_kernels(&mut texts, d, lanes, max_ctx, &counts, kernels_dir)?;
        let slots = paged[0];

        let req_bytes = Q3BatchLayout::required_hbm_bytes(d, lanes, max_ctx)?;
        let (report, _) = plan_report_batch(&spec, lanes, max_ctx)?;
        let owner = crate::engine::direct_owner::Owner::open(model_dir, lanes, &report, parent)?;
        let cfg = crate::engine::direct_owner::stock_config(req_bytes)?;
        let mut session = DagSession::open_stock_sram(cfg)?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        session.install_h6(&coeffs)?;
        let hbm = session.alloc_hbm_aligned(req_bytes, 4096)?;
        let layout = Q3BatchLayout::build(d, hbm.address(), hbm.bytes(), lanes, max_ctx)?;
        eprintln!(
            "[q3-batch] layout ready: lanes={lanes} max_ctx={max_ctx} HBM={:.2} GiB (weights={:.2} GiB, kv+gdn={:.2} GiB, scratch={:.1} MiB)",
            layout.total_bytes as f64 / (1u64 << 30) as f64,
            layout.weight_bytes as f64 / (1u64 << 30) as f64,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            layout.scratch_bytes as f64 / (1u64 << 20) as f64,
        );

        let bound = texts.stage_packed(&mut session)?;

        let embed_dag = (|| -> Result<PreparedDag> { session.prepare(|b| {
            let a0 = texts.programs[slots[0]].args(&[layout.embed_table, layout.tok_ids, layout.x_buf[0]])?;
            let a1 = texts.programs[slots[1]].args(&[layout.x_buf[0], layout.layers[0].w_in, layout.h_buf[0]])?;
            Ok(vec![
                Node { op: Operation::Tpc(bound.launch(b, slots[0], &a0)?), after: vec![] },
                Node { op: Operation::Tpc(bound.launch(b, slots[1], &a1)?), after: vec![0] },
            ])
        }).map_err(|e| format!("embed_dag: {e}").into()) })()?;

        let mut layer_dags = Vec::with_capacity(d.layers());
        for l in 0..d.layers() {
            direct_load::check_stop()?;
            let mut build = |parity: usize| -> Result<Vec<PreparedDag>> {
                if d.full[l] {
                    return Ok(vec![]);
                }
                programs(&mut session, &bound, &layer_calls(&layout, &texts.programs, l, parity, &slots, 0)?).map_err(|e| format!("layer {l} p{parity}: {e}").into())
            };
            layer_dags.push([build(0)?, build(1)?]);
        }
        // The whole context first: a load needs it. The shorter views are for speed, so one is left
        // out where the command pages would run short.
        let mut views: Vec<(u32, Vec<Vec<PreparedDag>>)> = Vec::new();
        let mut whole = 0;
        for (&pages, slots) in counts.iter().zip(&paged).rev().take(1).chain(counts.iter().zip(&paged).take(counts.len() - 1)) {
            let free = session.free_command_pages();
            if whole > 0 && free < whole + d.layers() {
                break;
            }
            let layers = (0..d.layers())
                .map(|l| {
                    direct_load::check_stop()?;
                    if !d.full[l] {
                        return Ok(vec![]);
                    }
                    programs(&mut session, &bound, &layer_calls(&layout, &texts.programs, l, 0, slots, pages)?).map_err(|e| format!("layer {l} over {pages} pages: {e}").into())
                })
                .collect::<Result<Vec<_>>>()?;
            whole = whole.max(free - session.free_command_pages());
            views.push((pages, layers));
        }
        views.rotate_left(1);

        let readout_dag = session.prepare(|b| {
            let n_lm = bf16_gemm(layout.lanes, d.hidden, d.vocab, layout.h_buf[d.layers() & 1], layout.w_lm, layout.logits_out)?;
            let a_am = texts.programs[slots[5]].args(&[layout.logits_out, layout.argmax_out])?;
            Ok(vec![
                Node { op: n_lm, after: vec![] },
                Node { op: Operation::Tpc(bound.launch(b, slots[5], &a_am)?), after: vec![0] },
            ])
        }).map_err(|e| format!("readout_dag: {e}"))?;

        eprintln!(
            "[q3-batch] {}-layer DAGs ready, attention over {:?} pages (free_pages={})",
            d.layers(),
            views.iter().map(|v| v.0).collect::<Vec<_>>(),
            session.free_command_pages()
        );

        let mut uploaded = owner.live.weight_upload();
        let t_up = Instant::now();
        let store = SafetensorsStore::open(model_dir)?;
        let packer = WeightPacker::new(&store, &spec);
        let (rc, rs) = packer.build_rope_tables(max_ctx as usize);
        direct_load::upload(&mut session, hbm, layout.offset(layout.rope_c), &rc)?;
        direct_load::upload(&mut session, hbm, layout.offset(layout.rope_s), &rs)?;
        session.upload_range(hbm, layout.offset(layout.zero_slot), &[0u8; 4])?;
        let mut upload = |name: &str, sp: Span| -> Result<()> {
            owner.lease.before_program()?;
            let data = packer.pack_weight(name)?;
            if data.len() as u64 != sp.bytes() {
                return Err(format!("weight {name} size mismatch: packed {} vs span {}", data.len(), sp.bytes()).into());
            }
            let sent = if name == "L0_w_in" && d.plus1 {
                add_one_bf16(&data).into()
            } else if name.ends_with("_W_ba") {
                transpose_bf16(&data, BA_DIM as usize, d.hidden as usize).into()
            } else {
                data
            };
            direct_load::upload(&mut session, hbm, layout.offset(sp), &sent)?;
            uploaded.completed(sent.len());
            Ok(())
        };
        upload("embed_table", layout.embed_table)?;
        upload("w_final", layout.w_final)?;
        upload("W_lm", layout.w_lm)?;

        for (l, ly) in layout.layers.iter().enumerate() {
            let pfx = format!("L{l}_");
            upload(&format!("{pfx}w_in"), ly.w_in)?;
            upload(&format!("{pfx}w_post"), ly.w_post)?;
            if ly.is_full {
                upload(&format!("{pfx}W_qg"), ly.w_qg)?;
                upload(&format!("{pfx}W_k"), ly.w_k)?;
                upload(&format!("{pfx}W_v"), ly.w_v)?;
                upload(&format!("{pfx}qn_w"), ly.qn_w)?;
                upload(&format!("{pfx}kn_w"), ly.kn_w)?;
            } else {
                upload(&format!("{pfx}W_qkvz"), ly.w_qkvz)?;
                upload(&format!("{pfx}W_ba"), ly.w_ba)?;
                upload(&format!("{pfx}conv_w"), ly.conv_w)?;
                upload(&format!("{pfx}conv_b"), ly.conv_b)?;
                upload(&format!("{pfx}A_log"), ly.a_log)?;
                upload(&format!("{pfx}dt_bias"), ly.dt_bias)?;
                upload(&format!("{pfx}norm_w"), ly.norm_w)?;
            }
            upload(&format!("{pfx}W_o"), ly.w_o)?;
            upload(&format!("{pfx}W_gate"), ly.w_gate)?;
            upload(&format!("{pfx}W_up"), ly.w_up)?;
            upload(&format!("{pfx}W_down"), ly.w_down)?;
        }
        eprintln!("[q3-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());
        eprintln!("{}", prompt_note(lanes));

        let zero_s = vec![0u8; (64u64 * 256 * u64::from(GDN_HV) * 4) as usize];
        let zero_cs = vec![0u8; (u64::from(QKV_DIM) * 3 * 4) as usize];

        owner.live.set_phase("idle", "ready");
        let mut eng = Self {
            session,
            owner,
            hbm,
            layout,
            embed_dag,
            layer_dags,
            views,
            readout_dag,
            parity: 0,
            eos_ids,
            zero_s,
            zero_cs,
        };
        for lane in 0..lanes as usize {
            direct_load::check_stop()?;
            eng.reset_lane(lane)?;
        }
        Ok(eng)
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        let p = self.parity & 1;
        for ly in &self.layout.layers {
            if !ly.is_full {
                self.session
                    .upload_range(self.hbm, self.layout.offset(ly.s_bank[p][lane]), &self.zero_s)?;
                self.session
                    .upload_range(self.hbm, self.layout.offset(ly.cs_bank[p][lane]), &self.zero_cs)?;
            }
        }
        Ok(())
    }

    pub fn step_batch(&mut self, tok_ids: &[u32], cursors: &[i32], need_logits: bool) -> Result<()> {
        self.owner.lease.before_program()?;
        let b = self.layout.lanes as usize;
        assert_eq!(tok_ids.len(), b);
        assert_eq!(cursors.len(), b);
        let mut id_bytes = Vec::with_capacity(b * 4);
        for &t in tok_ids {
            id_bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(self.layout.tok_ids), &id_bytes)?;
        for (i, &c) in cursors.iter().enumerate() {
            let v = c.max(0).to_le_bytes();
            self.session
                .upload_range(self.hbm, self.layout.offset(self.layout.cursors[i]), &v)?;
        }
        self.session.run_streamed(&self.embed_dag)?;
        let p = self.parity & 1;
        let view = view_of(self.views.iter().map(|v| v.0), cursors).ok_or("a lane past its context")?;
        for (l, full) in self.layout.dims.full.iter().enumerate() {
            let programs = if *full { &self.views[view].1[l] } else { &self.layer_dags[l][p] };
            for dag in programs {
                self.session.run_streamed(dag)?;
            }
        }
        self.parity ^= 1;
        if need_logits {
            self.session.run_streamed(&self.readout_dag)?;
        }
        Ok(())
    }

    pub fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let b = self.layout.lanes as usize;
        let raw = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.argmax_out),
            (b * 4) as u64,
        )?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
    }

    pub fn sample_batch_per_lane(&mut self, specs: &[Q3SampleSpec]) -> Result<Vec<(usize, u32)>> {
        self.draw_rows(specs)
    }

    fn batch_logits(&mut self) -> Result<Vec<u8>> {
        Ok(self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.logits_out),
            u64::from(self.layout.lanes) * u64::from(self.layout.dims.vocab) * 2,
        )?)
    }

    fn draw_rows(&mut self, specs: &[impl crate::engine::direct_sampling::Row]) -> Result<Vec<(usize, u32)>> {
        let v = self.layout.dims.vocab as usize;
        let raw = self.batch_logits()?;
        Ok(crate::engine::direct_sampling::sample(&raw, v, v, specs)?)
    }

    pub fn hbm_ledger(&self) -> [u64; 5] {
        self.owner.ledger
    }

    pub fn close(mut self) -> Result<()> {
        let _ = self.session.release(self.embed_dag);
        for [d0, d1] in self.layer_dags.drain(..) {
            for d in d0 { let _ = self.session.release(d); }
            for d in d1 { let _ = self.session.release(d); }
        }
        let _ = self.session.release(self.readout_dag);
        self.session.close()?;
        Ok(())
    }
}

pub use crate::engine::direct_sampling::SampleSpec as Q3SampleSpec;

pub use crate::engine::direct_batch_worker::{
    BatchLaneAdmit as Q3LaneAdmit, BatchLaneStepResult as Q3LaneStepResult,
};

type ServerLane = crate::engine::direct_batch_pick::Lane<u32>;

pub struct Q3BatchLaneServer {
    engine: Q3BatchEngine,
    slots: Vec<Option<ServerLane>>,
    eos_ids: Vec<u32>,
    ledger: [u64; 5],
}

impl Q3BatchLaneServer {
    pub fn open(cfg: &EngineConfig, h6: &Path, lanes: u32) -> std::result::Result<Self, String> {
        Self::open_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn open_with_parent(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        let engine = Q3BatchEngine::open_with_parent(&cfg.model_dir, &cfg.kernels_dir, h6, lanes, cfg.max_ctx as u32, parent)
            .map_err(|e| e.to_string())?;
        let eos_ids = engine.eos_ids.clone();
        let ledger = engine.hbm_ledger();
        let slots = (0..lanes as usize).map(|_| None).collect();
        Ok(Self {
            engine,
            slots,
            eos_ids,
            ledger,
        })
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    pub fn clear_all(&mut self) {
        self.engine.owner.clear();
        for s in &mut self.slots {
            *s = None;
        }
    }

    pub fn step_lanes(
        &mut self,
        admits: Vec<Q3LaneAdmit>,
        cancels: &[usize],
    ) -> Result<Q3LaneStepResult> {
        self.step_with_host(admits, cancels, Default::default())
    }

    pub(crate) fn step_with_host(
        &mut self,
        admits: Vec<Q3LaneAdmit>,
        cancels: &[usize],
        mut host: crate::engine::direct_batch_pick::HostRows<'_>,
    ) -> Result<Q3LaneStepResult> {
        let b = self.slots.len();
        let max_ctx = self.engine.layout.max_ctx as usize;
        let mut dones = Vec::new();
        for &lane in cancels {
            if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                self.engine.owner.retire(lane);
                dones.push((lane, st.finish("q3-direct-batch", false, true)));
            }
        }
        for admit in admits {
            if admit.lane < b {
                self.engine.owner.admit(admit.lane, admit.prompt.len());
                self.engine.reset_lane(admit.lane)?;
                let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
                self.slots[admit.lane] = Some(ServerLane::new(prompt, admit.params, ()));
            }
        }

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut picks = crate::engine::direct_batch_pick::Picks::default();
        let mut producing = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.launches += 1;
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing.push(i);
                }
            }
        }
        if producing.is_empty() && cursors.iter().all(|&c| c < 0) {
            self.engine.owner.completed();
            return Ok(Q3LaneStepResult { tokens: Vec::new(), dones });
        }
        for i in producing {
            let st = self.slots[i].as_ref().unwrap();
            picks.add(i, st, st.pos + 1, &host)?;
        }

        let need_logits = !picks.greedy.is_empty() || picks.needs_rows();
        self.engine.step_batch(&tok_ids, &cursors, need_logits)?;

        let mut picked = vec![0i32; b];
        if !picks.greedy.is_empty() {
            let am = self.engine.argmax_batch()?;
            for &i in &picks.greedy {
                picked[i] = am[i] as i32;
            }
        }
        if picks.needs_rows() {
            let raw = self.engine.batch_logits()?;
            let vocab = self.engine.layout.dims.vocab as usize;
            for lane in picks.resolve(&raw, vocab, vocab, &mut host, &mut picked)? {
                let st = self.slots[lane].take().ok_or("inactive host lane")?;
                self.engine.owner.retire(lane);
                dones.push((lane, st.finish("q3-direct-batch", false, true)));
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = slot {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                self.engine.owner.advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gi = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gi)) {
                        *forced
                    } else {
                        picked[i]
                    };
                    if st.first_tok_at.is_none() {
                        st.first_tok_at = Some(now);
                    }
                    st.generated.push(tok);
                    tokens.push((i, tok));
                    let is_eos = st.params.stop_on_eos
                        && (self.eos_ids.contains(&(tok as u32))
                            || st.params.extra_eos_ids.contains(&tok));
                    if is_eos {
                        finished = Some((true, false));
                    } else if st.generated.len() as u64 >= st.params.max_new || st.pos >= max_ctx {
                        finished = Some((false, false));
                    }
                }
            }
            if let Some((eos, cancelled)) = finished {
                let st = slot.take().unwrap();
                self.engine.owner.retire(i);
                dones.push((i, st.finish("q3-direct-batch", eos, cancelled)));
            }
        }
        self.engine.owner.completed();
        Ok(Q3LaneStepResult { tokens, dones })
    }

    pub fn close(self) -> Result<()> {
        self.engine.close()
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
    let mut srv = Q3BatchLaneServer::open(&cfg, &h6_path, lanes)?;
    let run = (|| -> std::result::Result<(), String> {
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
                        admits.push(Q3LaneAdmit { lane, prompt, params });
                    }
                }
            }
            if replies.empty() {
                break;
            }
            let res = srv.step_lanes(admits, &[]).map_err(|e| e.to_string())?;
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
                    .map(|(prompt, params)| Q3LaneAdmit { lane: 0, prompt, params })
                    .collect();
                srv.step_lanes(admits, &[]).map(|s| s.dones).map_err(|e| e.to_string())
            })?;
        }
        Ok(())
    })();
    crate::engine::direct_owner::finish_command(run, srv.close())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::direct::tests::{model, model_8b};

    #[test]
    fn q3_batch_gemm_shapes_build_cleanly() {
        for spec in [model(false).0, model_8b().0] {
            let d = &Dims::of(&spec).unwrap();
            for b in [1u32, 8, 16, 32, 64] {
                let l = Q3BatchLayout::build(d, 0x1001_6000_8000_0000, 128 << 30, b, 4096).unwrap();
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
        assert!(d.plus1 && d.gated && d.eps == 1e-6f32.to_bits() && d.reach == 262_144);
        assert!((0..64).all(|l| d.full[l] == ((l + 1) % 4 == 0)));
        assert!(q3_batch_programs(&d, 16, 8192, 2).iter().all(Option::is_some));
        let embeds = ModelSpec { is_embedding: true, ..model_8b().0 };
        assert!(Dims::of(&embeds).unwrap_err().contains("no lanes"));
        let d = Dims::of(&model_8b().0).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers()), (4096, 12_288, 151_936, 36));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (1024, 4096, 4096, 128, 4));
        assert!(!d.plus1 && !d.gated && d.reach == 40_960 && d.full.iter().all(|f| *f));
        for (lanes, ctx, nch) in [(1, 4096, 1), (16, 8192, 2), (64, 40_960, 10), (64, 40_960, 4)] {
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
        for (spec, lanes, ctx) in [(0, 4, 4096), (0, 4, 16_384), (0, 64, 4096), (0, 2, 262_144), (1, 4, 4096), (1, 2, 40_960), (1, 64, 8192)].map(|(m, l, c)| (&both[m], l, c)) {
            let d = &Dims::of(spec).unwrap();
            let layout = Q3BatchLayout::build(d, 0x1001_6000_8000_0000, 128 << 30, lanes, ctx).unwrap();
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

    #[test]
    fn q3_batch_layouts_fit_in_96gb_hbm() {
        let (wide, narrow) = (model(false).0, model_8b().0);
        let sizes = [(8, 4096), (16, 4096), (32, 4096), (64, 4096), (16, 8192), (32, 8192)];
        for (spec, (lanes, ctx)) in sizes.iter().map(|s| (&wide, *s)).chain(sizes.iter().map(|s| (&narrow, *s))).chain([(&narrow, (8, 40_960))]) {
            let req = Q3BatchLayout::required_hbm_bytes(&Dims::of(spec).unwrap(), lanes, ctx).unwrap();
            let (report, total) = plan_report_batch(spec, lanes, ctx).unwrap();
            assert_eq!(total, serving_bytes_batch(spec, lanes, ctx).unwrap());
            assert!(report.matches_plan(total));
            assert_eq!(total, req + crate::engine::direct_owner::STOCK_RESERVE);
            assert!(report.totals()[3] > 0);
            assert!(
                req < (92u64 << 30),
                "lanes={lanes} ctx={ctx} needs {:.2} GiB",
                req as f64 / (1u64 << 30) as f64
            );
        }
        let e = serving_bytes_batch(&narrow, 2, 45_056).unwrap_err();
        assert!(e.contains("40960") && e.contains("45056"), "{e}");
    }
}

//! Generalized continuous-batching Direct-SCAL engine for Muse Glimmer 1.5 30B (BF16 or FP8 dense weights).
//! Supports ANY lane count `B in 1..=64` and per-lane contexts from 512 tokens (multiples of 512):
//! up to `MAX_BF16_K` (8,192) keys every full-attention layer runs one `Q K^T`, softmax and `P V`
//! product (100% FP32 scores); above it the full-attention layers run the shared paged attention
//! of `engine::direct_pages::row_pipe` (the single-lane form, see [`lane_context`]).
//! Greedy + temperature/top-k/top-p sampling and continuous batching (interleaved per-lane
//! prompt + decode rows) for high-throughput DSpine trajectory generation.
use super::{
    abi::{space, Program, Sig, Texts},
    catalog::{
        Fp8Slots, Slots, MG_ARGMAX_PIN, MG_ATTN_GATE_BATCH_FP8_PIN,
        MG_ATTN_GATE_BATCH_PIN, MG_ATTN_PREP_BATCH_PIN, MG_EMBED_PIN,
        MG_LOGIT_SOFTCAP_PIN, MG_POST_NORM_ADD_PIN, MG_RMSNORM_FP8_PIN, MG_RMSNORM_PIN,
        MG_SOFTMAX_BATCH_PIN, MG_SWIGLU_FP8_PIN, MG_SWIGLU_PIN,
    },
    is_full_layer, kernels_dir,
    layout::{Drafter, ModelLayout, PF_PAGE, PF_PAGES},
    product::Dense,
    runtime::{
        attn_prep_vp_nope_args, build_rope_tables_len, load_fp8_files, load_h6, place_sram,
        prepare_prefill_dags, require_bf16, run_prefill_tile, upload_all_weights, upload_chunked,
        upload_padded_vocab, zero_spans, PrefillDags, ZERO_TILE,
    },
    Result, ATTN_SCALE, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX, N_KV_HEADS,
    N_LAYERS, OUT_MULT, POST_NORM_EPS, PREFILL_ROWS, QK_SCALE, Q_DIM, RMS_EPS, SLIDING_WINDOW,
    SOFTCAP, SWA_RING, VOCAB, VOCAB_PAD,
};
use crate::engine::fp8_onescale::Fp8Files;
use crate::{
    core::lanes::LaneTable,
    dfusion::BatchTeacher,
    engine::{
        lane_slices::{Slice, SliceDriver, SlicedLanes, Turn},
        direct_pages::row_pipe::{self, RowMask, RowPageKernels, RowPageTexts, RowPipeline, RowUnit},
        direct_load::check_stop,
        direct_trace,
        fp8_graph::WeightPrecision,
        fp8_onescale::sidx,
    },
    model_spec::ModelSpec,
    safetensors::SafetensorsStore,
    tokenizer::Tokenizer,
};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Coefficients,
        Element::{self, Bf16, Fp8_143, F32, I32},
        Operand::{Input, Output},
        H6_VERSION,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, MAX_BF16_K};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

/// How a batched layout attends and stores its lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaneAttn {
    /// One `Q K^T`, softmax and `P V` product over every key of the lane. The values product
    /// reduces over the whole context, which the BF16 matrix descriptor caps at `MAX_BF16_K`.
    /// Prompts are read one row per step.
    Single,
    /// Every lane keeps one lane's cache layout (paired V, 16,384-key chunks, the sliding-window
    /// rings) and attends with the shared paged attention (`direct_pages::row_pipe`): units of
    /// one 4,096-key page (or the ring) x one KV head x the lane's 16 query rows, folded per
    /// chunk, as one lane runs it. Prompts are read by the one-lane 512-row prefill.
    Paged { chunks: u32 },
}

/// Lanes the paged layout was measured with. Its decode step launches one prep and one gate per
/// lane, which more short lanes multiply; the single-shot programs take them all at once.
const PAGED_SHORT_LANES: u32 = 16;

/// Whether lanes of at most `MAX_BF16_K` tokens take the paged layout too. Its decode step costs
/// more than the single-shot one, but it reads prompts in 512-row tiles, where the single-shot
/// layout reads one row per step. `GAUDIUM_MG_LANE_PAGES` = `1` or `0` states it.
pub(crate) fn short_lanes_paged(lanes: u32) -> bool {
    short_lanes_paged_with(lanes, std::env::var("GAUDIUM_MG_LANE_PAGES").ok().as_deref())
}

fn short_lanes_paged_with(lanes: u32, stated: Option<&str>) -> bool {
    match stated {
        Some("1") => true,
        Some("0") => false,
        _ => lanes <= PAGED_SHORT_LANES,
    }
}

/// Lanes whose units one paged chunk program holds: four lanes x four pages x two KV heads is the
/// 32 units of the single-lane four-chunk decode program, whose size the card runs.
const LANES_PER_CHUNK_PROGRAM: u32 = 4;

/// How `lanes` batched lanes of `ctx` tokens each attend, or why they cannot. The context is a
/// multiple of 512; up to `MAX_BF16_K` keys more than `PAGED_SHORT_LANES` lanes run the
/// single-shot programs (`short_lanes_paged`); otherwise the paged programs hold
/// `ceil(ctx / KV_CHUNK)` chunks per lane, and all lanes together at most `MAX_CHUNKS` chunk
/// programs per layer (the chunks of one 1M lane), so the command programs stay within what one lane prepares. HBM fit is the plan's (`plan_report_batch`).
// TODO(rusty-bends-overhaul): a lane context is a positive multiple of 512; Single holds at most
// MAX_BF16_K keys; Paged holds ctx <= chunks * KV_CHUNK <= MAX_CTX keys with lanes * chunks <= MAX_CHUNKS.
pub(crate) fn lane_context(lanes: u32, ctx: u64) -> std::result::Result<LaneAttn, String> {
    lane_context_with(lanes, ctx, short_lanes_paged(lanes))
}

/// [`lane_context`] with the choice for short lanes given (`pages`: they are paged as well).
// TODO(rusty-bends-overhaul): `pages` changes only the attention of a context <= MAX_BF16_K, never
// whether a context is accepted.
pub(crate) fn lane_context_with(lanes: u32, ctx: u64, pages: bool) -> std::result::Result<LaneAttn, String> {
    let chunks = ctx.div_ceil(u64::from(KV_CHUNK));
    let total = u64::from(lanes) * chunks;
    if !(1..=64).contains(&lanes) {
        return Err(format!("Muse Glimmer batched lanes number 1..=64, got {lanes}"));
    }
    if ctx < 512 || !ctx.is_multiple_of(512) {
        return Err(format!("a Muse Glimmer batched lane holds a multiple of 512 tokens, got {ctx}"));
    }
    if ctx <= u64::from(MAX_BF16_K) && !pages {
        return Ok(LaneAttn::Single);
    }
    if ctx > u64::from(MAX_CTX) || total > u64::from(MAX_CHUNKS) {
        return Err(format!(
            "Muse Glimmer batched lanes above {MAX_BF16_K} tokens are paged in {KV_CHUNK}-token chunks, \
             at most {MAX_CHUNKS} chunks over all lanes (up to {MAX_CTX} tokens per lane): \
             {lanes} lanes x {ctx} tokens need {lanes} x {chunks} = {total} chunks"
        ));
    }
    Ok(LaneAttn::Paged { chunks: chunks as u32 })
}

const RMS_EPS_BITS: u32 = RMS_EPS.to_bits();
const POST_NORM_EPS_BITS: u32 = POST_NORM_EPS.to_bits();
const QK_SCALE_BITS: u32 = QK_SCALE.to_bits();
const ATTN_SCALE_BITS: u32 = ATTN_SCALE.to_bits();
const OUT_MULT_BITS: u32 = OUT_MULT.to_bits();
const SOFTCAP_BITS: u32 = SOFTCAP.to_bits();

fn bf(b: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(b.address(), b.bytes(), pitch)
}

fn dense_nk_op(fp8: bool, m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    let ops = Dense::proj(fp8, m, k, n).products([a, b, c])?;
    let [op] = ops.try_into().map_err(|_| "dense projection requires one operation")?;
    Ok(op)
}

fn step_for(total: u32) -> u32 {
    total.div_ceil(24).max(1)
}

fn grid2d_box(dim0: u32, lanes: u32) -> [u32; 5] {
    if lanes <= 12 {
        [dim0.div_ceil(24 / lanes).max(1), 1, 1, 1, 1]
    } else {
        [dim0, step_for(lanes), 1, 1, 1]
    }
}

fn validate_batch_tpc_outputs<const N_OUT: usize>(
    args: &[g2cf_exec::tpc::Tensor],
    _scalars: &[u32],
    space: &g2cf_exec::tpc::IndexSpace,
) -> std::result::Result<(), g2cf_exec::packets::PacketError> {
    if args.is_empty() || args.len() > 16 || N_OUT == 0 || N_OUT > args.len() {
        return Err(g2cf_exec::packets::PacketError::Job);
    }
    let mut boxes = 1u32;
    for i in 0..5 {
        if space.box_size[i] == 0 || space.box_size[i] > space.grid[i] {
            return Err(g2cf_exec::packets::PacketError::Job);
        }
        boxes = boxes
            .checked_mul(space.grid[i].div_ceil(space.box_size[i]))
            .ok_or(g2cf_exec::packets::PacketError::Job)?;
    }
    if boxes == 0 || boxes > 24 {
        return Err(g2cf_exec::packets::PacketError::Job);
    }
    let first_out = args.len() - N_OUT;
    for (i, v) in args.iter().enumerate() {
        if !v.buffer.address().is_multiple_of(CACHE_LINE) || v.buffer.bytes() == 0 {
            return Err(g2cf_exec::packets::PacketError::Job);
        }
        if args[..i].iter().enumerate().any(|(j, t)| {
            (i >= first_out || j >= first_out) && v.buffer.overlaps(t.buffer)
        }) {
            return Err(g2cf_exec::packets::PacketError::Job);
        }
    }
    Ok(())
}

fn checked_args(prog: Program, views: &[Span]) -> Result<Vec<g2cf_exec::tpc::Tensor>> {
    let args = prog.args(views)?;
    prog.sig
        .validate(&args, prog.sig.scalars, &prog.sig.space)
        .map_err(|_| {
            format!(
                "ABI validation failed for {}: {:?}, expected {:?}",
                prog.file,
                views.iter().map(|v| v.bytes()).collect::<Vec<_>>(),
                prog.sig.dims
            )
        })?;
    Ok(args)
}

fn dyn_prog(
    file: &'static str,
    hash: [u8; 48],
    sp: g2cf_exec::tpc::IndexSpace,
    scalars: Vec<u32>,
    entries: Vec<(g2cf_exec::tpc::Operand, Vec<u32>)>,
) -> Program {
    let n_out = entries.iter().filter(|(op, _)| matches!(op, Output(_))).count();
    debug_assert!(entries[entries.len() - n_out..]
        .iter()
        .all(|(op, _)| matches!(op, Output(_))));
    let validate = match n_out {
        1 => validate_batch_tpc_outputs::<1>,
        3 => validate_batch_tpc_outputs::<3>,
        _ => panic!("unsupported batch TPC output count {n_out}"),
    };
    let ops: &'static [g2cf_exec::tpc::Operand] = Box::leak(entries.iter().map(|(op, _)| *op).collect::<Vec<_>>().into_boxed_slice());
    let dims_vec: Vec<&'static [u32]> = entries
        .into_iter()
        .map(|(_, d)| &*Box::leak(d.into_boxed_slice()))
        .collect();
    let dims: &'static [&'static [u32]] = Box::leak(dims_vec.into_boxed_slice());
    let sc: &'static [u32] = Box::leak(scalars.into_boxed_slice());
    let sig: &'static Sig = Box::leak(Box::new(Sig { ops, dims, space: sp, scalars: sc }));
    Program {
        file,
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: hash,
            operands: sig.ops,
            scalar_words: sig.scalars.len(),
            validate,
        },
        sig,
    }
}

fn batch_fp8_programs(lanes: u32) -> [Program; 4] {
    let sb = step_for(lanes);
    [
        // 0: norm_in_fp8
        dyn_prog(
            "mg_rmsnorm_fp8_gaudi2.o", MG_RMSNORM_FP8_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, sidx::ATTN_IN],
            vec![
                (Input(Bf16), vec![HIDDEN, lanes]),
                (Input(Bf16), vec![HIDDEN]),
                (Input(F32), vec![64]),
                (Output(Fp8_143), vec![HIDDEN, lanes]),
            ],
        ),
        // 1: norm_mlp_fp8
        dyn_prog(
            "mg_rmsnorm_fp8_gaudi2.o", MG_RMSNORM_FP8_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, sidx::MLP_IN],
            vec![
                (Input(Bf16), vec![HIDDEN, lanes]),
                (Input(Bf16), vec![HIDDEN]),
                (Input(F32), vec![64]),
                (Output(Fp8_143), vec![HIDDEN, lanes]),
            ],
        ),
        // 2: attn_gate_batch_fp8
        dyn_prog(
            "mg_attn_gate_batch_fp8_gaudi2.o", MG_ATTN_GATE_BATCH_FP8_PIN,
            space([16, lanes, 1, 1, 1], grid2d_box(16, lanes)),
            vec![sidx::ATTN_GATE, sidx::AO],
            vec![
                (Input(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Input(F32), vec![64]),
                (Output(Fp8_143), vec![Q_DIM, lanes]),
            ],
        ),
        // 3: swiglu_fp8
        dyn_prog(
            "mg_swiglu_fp8_gaudi2.o", MG_SWIGLU_FP8_PIN,
            space([INTER / 256, lanes, 1, 1, 1], grid2d_box(INTER / 256, lanes)),
            vec![sidx::MLP_GATE, sidx::ACT],
            vec![
                (Input(Bf16), vec![INTER, lanes]),
                (Input(Bf16), vec![INTER, lanes]),
                (Input(F32), vec![64]),
                (Output(Fp8_143), vec![INTER, lanes]),
            ],
        ),
    ]
}

fn batch_programs(lanes: u32, max_ctx: u32) -> [Program; 12] {
    let sb = step_for(lanes);
    let ssm = step_for(32 * lanes);
    [
        dyn_prog(
            "mg_embed_gaudi2.o", MG_EMBED_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS],
            vec![(Input(Bf16), vec![HIDDEN, VOCAB_PAD]), (Input(I32), vec![lanes]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_rmsnorm_gaudi2.o", MG_RMSNORM_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, 1],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_rmsnorm_gaudi2.o", MG_RMSNORM_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, 0],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_post_norm_add_gaudi2.o", MG_POST_NORM_ADD_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![POST_NORM_EPS_BITS],
            vec![(Input(Bf16), vec![HIDDEN, lanes]), (Input(Bf16), vec![HIDDEN]), (Input(Bf16), vec![HIDDEN, lanes]), (Output(Bf16), vec![HIDDEN, lanes])],
        ),
        dyn_prog(
            "mg_attn_prep_batch_gaudi2.o", MG_ATTN_PREP_BATCH_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, QK_SCALE_BITS, 1, SWA_RING],
            vec![
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Input(Bf16), vec![2 * KV_DIM, lanes]),
                (Input(I32), vec![lanes]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Output(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, SWA_RING, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, SWA_RING, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_attn_prep_batch_gaudi2.o", MG_ATTN_PREP_BATCH_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![RMS_EPS_BITS, QK_SCALE_BITS, 0, 0],
            vec![
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Input(Bf16), vec![2 * KV_DIM, lanes]),
                (Input(I32), vec![lanes]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Input(Bf16), vec![HEAD_DIM, max_ctx]),
                (Output(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, max_ctx, N_KV_HEADS, lanes]),
                (Output(Bf16), vec![HEAD_DIM, max_ctx, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_softmax_batch_gaudi2.o", MG_SOFTMAX_BATCH_PIN,
            space([32 * lanes, 1, 1, 1, 1], [ssm, 1, 1, 1, 1]),
            vec![SLIDING_WINDOW, ATTN_SCALE_BITS, SWA_RING],
            vec![
                (Input(F32), vec![SWA_RING, 16, N_KV_HEADS, lanes]),
                (Input(I32), vec![lanes]),
                (Output(Bf16), vec![SWA_RING, 16, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_softmax_batch_gaudi2.o", MG_SOFTMAX_BATCH_PIN,
            space([32 * lanes, 1, 1, 1, 1], [ssm, 1, 1, 1, 1]),
            vec![0, ATTN_SCALE_BITS, 0],
            vec![
                (Input(F32), vec![max_ctx, 16, N_KV_HEADS, lanes]),
                (Input(I32), vec![lanes]),
                (Output(Bf16), vec![max_ctx, 16, N_KV_HEADS, lanes]),
            ],
        ),
        dyn_prog(
            "mg_attn_gate_batch_gaudi2.o", MG_ATTN_GATE_BATCH_PIN,
            space([32, lanes, 1, 1, 1], [32, sb, 1, 1, 1]),
            vec![],
            vec![
                (Input(Bf16), vec![HEAD_DIM, 16, N_KV_HEADS, lanes]),
                (Input(Bf16), vec![Q_DIM, lanes]),
                (Output(Bf16), vec![Q_DIM, lanes]),
            ],
        ),
        dyn_prog(
            "mg_swiglu_bf16_gaudi2.o", MG_SWIGLU_PIN,
            space([INTER / 128, lanes, 1, 1, 1], [INTER / 128, sb, 1, 1, 1]),
            vec![],
            vec![(Input(Bf16), vec![INTER, lanes]), (Input(Bf16), vec![INTER, lanes]), (Output(Bf16), vec![INTER, lanes])],
        ),
        dyn_prog(
            "mg_logit_softcap_gaudi2.o", MG_LOGIT_SOFTCAP_PIN,
            space([VOCAB_PAD / 256, lanes, 1, 1, 1], [VOCAB_PAD / 256, sb, 1, 1, 1]),
            vec![OUT_MULT_BITS, SOFTCAP_BITS, VOCAB as u32],
            vec![(Input(Bf16), vec![VOCAB_PAD, lanes]), (Output(Bf16), vec![VOCAB_PAD, lanes])],
        ),
        dyn_prog(
            "mg_argmax_gaudi2.o", MG_ARGMAX_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            vec![VOCAB as u32],
            vec![(Input(Bf16), vec![VOCAB_PAD, lanes]), (Output(I32), vec![1, lanes])],
        ),
    ]
}

type BatchLayerSpans = super::layout::LayerSpans<Option<Span>>;

/// Query heads per KV head: the rows one lane brings to a paged unit.
const ROWS_Q: u32 = 16;
/// Units of one lane in one chunk: four pages x two KV heads.
const LANE_UNITS: u64 = PF_PAGES as u64 * N_KV_HEADS as u64;
/// F32 bytes of one unit's `[256, 16]` partial output and `[64, 2, 16]` statistics.
const PART_UNIT: u64 = 256 * ROWS_Q as u64 * 4;
const STATS_UNIT: u64 = 64 * 2 * ROWS_Q as u64 * 4;
/// F32 bytes of one `(lane, KV head)` group's `[128, 16]` output and `[64, 2, 16]` statistics.
const OUT_GROUP: u64 = HEAD_DIM as u64 * ROWS_Q as u64 * 4;
const STATS_GROUP: u64 = STATS_UNIT;

/// Scratch of the paged full-attention layers (HBM; the score and weight slots live in SRAM).
#[derive(Clone, Copy)]
struct PagedScratch {
    chunks: u32,
    /// `[32, B]` I32: word 0 of line `b` is lane `b`'s cursor (0 for an idle lane).
    lane_lines: Span,
    /// `[256, 16, 8 B]` F32 unnormalised page outputs and `[64, 2, 16, 8 B]` statistics; the
    /// lanes `l0..l0 + n` of one chunk program own units `8 l0..8 (l0 + n)`, page-major
    /// (`page * 2n + 2 (lane - l0) + head`), the order `combine_vp_acc` folds.
    part: Span,
    stats: Span,
    /// `[128, 16, 2 B]` running output and `[64, 2, 16, 2 B]` statistics of the chunk fold,
    /// group `g = 2 lane + head` (the paired-V half `combine_vp*` takes is `g & 1`).
    ao_acc: Span,
    stats_acc: Span,
    /// `[128, 16, 2 B]` F32 normalised output, read by the per-lane gates.
    out: Span,
}

impl PagedScratch {
    fn line(&self, lane: u32) -> Result<Span> {
        Ok(self.lane_lines.subspan(u64::from(lane) * CACHE_LINE, 4)?)
    }

    // TODO(rusty-bends-overhaul): units of distinct (page, lane, head) are disjoint and lie inside
    // their chunk program's group views, which lie inside `part` / `stats`.
    fn unit(&self, l0: u32, n: u32, page: u32, lane: u32, head: u32) -> Result<(Span, Span)> {
        if lane < l0 || lane >= l0 + n || page >= PF_PAGES as u32 || head >= N_KV_HEADS {
            return Err("paged unit outside its chunk program".into());
        }
        let idx = LANE_UNITS * u64::from(l0)
            + u64::from(page) * u64::from(N_KV_HEADS * n)
            + u64::from(N_KV_HEADS * (lane - l0) + head);
        Ok((
            self.part.subspan(idx * PART_UNIT, PART_UNIT)?,
            self.stats.subspan(idx * STATS_UNIT, STATS_UNIT)?,
        ))
    }

    /// `[part, stats, ao_acc, stats_acc]` views of lanes `l0..l0 + n` for `combine_vp_acc`.
    fn group(&self, l0: u32, n: u32) -> Result<[Span; 4]> {
        let (u0, un) = (LANE_UNITS * u64::from(l0), LANE_UNITS * u64::from(n));
        let (g0, gn) = (u64::from(N_KV_HEADS * l0), u64::from(N_KV_HEADS * n));
        Ok([
            self.part.subspan(u0 * PART_UNIT, un * PART_UNIT)?,
            self.stats.subspan(u0 * STATS_UNIT, un * STATS_UNIT)?,
            self.ao_acc.subspan(g0 * OUT_GROUP, gn * OUT_GROUP)?,
            self.stats_acc.subspan(g0 * STATS_GROUP, gn * STATS_GROUP)?,
        ])
    }

    /// `[part, stats, out]` views of a sliding-window program over lanes `l0..l0 + n`: unit
    /// `2 (lane - l0) + head` of page 0, and the lanes' outputs, for `combine_vp`.
    // TODO(rusty-bends-overhaul): ring groups of distinct lanes are disjoint and lie in their scratch.
    fn ring_group(&self, l0: u32, n: u32) -> Result<[Span; 3]> {
        let (u0, un) = (LANE_UNITS * u64::from(l0), u64::from(N_KV_HEADS * n));
        let (g0, gn) = (u64::from(N_KV_HEADS * l0), u64::from(N_KV_HEADS * n));
        Ok([
            self.part.subspan(u0 * PART_UNIT, un * PART_UNIT)?,
            self.stats.subspan(u0 * STATS_UNIT, un * STATS_UNIT)?,
            self.out.subspan(g0 * OUT_GROUP, gn * OUT_GROUP)?,
        ])
    }

    /// Lane `lane`'s `[128, 16, 2]` F32 attention output.
    fn lane_out(&self, lane: u32) -> Result<Span> {
        let bytes = u64::from(N_KV_HEADS) * OUT_GROUP;
        Ok(self.out.subspan(u64::from(lane) * bytes, bytes)?)
    }
}

/// The span of one-lane ring `ring` (a part of `m`'s ring block) inside `block`, a ring block
/// laid out as `m`'s.
// TODO(rusty-bends-overhaul): a ring keeps its offset and size from the one-lane block to `block`,
// and lies inside `block`.
fn ring_in(m: &ModelLayout, block: Span, ring: Span) -> Result<Span> {
    let rings = m.rings[0];
    if ring.address() < rings.address() || ring.address() + ring.bytes() > rings.address() + rings.bytes() {
        return Err("a sliding-window cache outside the one-lane ring block".into());
    }
    Ok(block.subspan(ring.address() - rings.address(), ring.bytes())?)
}

/// Lane groups `(l0, n)` of the paged chunk programs.
fn lane_groups(lanes: u32) -> impl Iterator<Item = (u32, u32)> {
    groups_of(lanes, LANES_PER_CHUNK_PROGRAM)
}

/// Lanes whose ring units one sliding-window program holds: 16 lanes x two KV heads, the 32
/// units of a chunk program.
const LANES_PER_RING_PROGRAM: u32 = 16;

/// Lane groups `(l0, n)` of `per` lanes each.
fn groups_of(lanes: u32, per: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..lanes).step_by(per as usize).map(move |l0| (l0, per.min(lanes - l0)))
}

/// `[32, B]` lane lines of one step: word 0 of line `b` is lane `b`'s cursor. A lane that does
/// not decode (`-1`) is parked at `parked[b]`: the row it writes there is one no later read
/// sees (the next row of its prompt, which its next tile writes first, or row 0 of a free lane),
/// and its own rows stay finite.
// TODO(rusty-bends-overhaul): line b holds cursors[b] when >= 0, else parked[b]; no other word is set.
fn lane_lines(cursors: &[i32], parked: &[u32]) -> Vec<u8> {
    let mut out = vec![0u8; cursors.len() * CACHE_LINE as usize];
    for (b, &c) in cursors.iter().enumerate() {
        let at = b * CACHE_LINE as usize;
        let line = if c >= 0 { c } else { parked.get(b).map_or(0, |&p| p as i32) };
        out[at..at + 4].copy_from_slice(&line.to_le_bytes());
    }
    out
}

/// Chunks a paged step runs: those holding key 0..=cursor of the farthest active lane.
// TODO(rusty-bends-overhaul): 1 <= result <= chunks, and every active lane's keys lie in the chunks run.
fn step_chunks(cursors: &[i32], max_ctx: u32, chunks: u32) -> Result<u32> {
    if cursors.iter().any(|&c| c >= max_ctx as i32 || c < -1) {
        return Err(format!("batched cursor outside 0..{max_ctx}").into());
    }
    let end = cursors.iter().map(|&c| c + 1).max().unwrap_or(0).max(1) as u32;
    let n = end.div_ceil(KV_CHUNK);
    if n > chunks {
        return Err("batched step reaches beyond the paged K/V cache".into());
    }
    Ok(n)
}

/// Full-attention scratch of one batched layout.
#[derive(Clone, Copy)]
enum FullScratch {
    /// `[ctx, 16, 2, B]` F32 scores and BF16 weights of the single-shot product.
    Single { scores: Span, probs: Span },
    Paged(PagedScratch),
}

#[derive(Clone, Copy)]
struct BatchFp8Scratch {
    nrm_a: Span,
    nrm_b: Span,
    ao_flat: Span,
    mlp_act: Span,
}

#[derive(Clone)]
pub(super) struct BatchLayout {
    pub(super) base: u64,
    pub(super) lanes: u32,
    pub(super) max_ctx: u32,
    pub(super) attn: LaneAttn,
    pub(super) total_bytes: u64,
    pub(super) weight_bytes: u64,
    pub(super) kv_bytes: u64,
    pub(super) scratch_bytes: u64,
    /// A paged layout's one-lane layout, first in its HBM: the weights and RoPE tables every lane
    /// shares, the staging caches the one-lane prompt programs read and write for one lane at a
    /// time, and their scratch (`staging_bytes` and `prefill_bytes` of it).
    model: Option<ModelLayout>,
    /// A paged layout's sliding-window caches: per lane one block laid out as the one-lane
    /// layout's ring block (its layers' `k_cache` / `v_cache` name lane 0's).
    lane_rings: Option<Span>,
    pub(super) staging_bytes: u64,
    pub(super) prefill_bytes: u64,
    embed_tokens: Span,
    lm_head: Span,
    final_norm: Span,
    rope_cos: Span,
    rope_sin: Span,
    layers: Vec<BatchLayerSpans>,
    tok_ids: Span,
    cursors: Span,
    res: [Span; 3],
    nrm_a: Span,
    nrm_b: Span,
    q_buf: Span,
    kv_buf: Span,
    gate_buf: Span,
    q_grouped: Span,
    scores_swa: Span,
    probs_swa: Span,
    full: FullScratch,
    ao_grouped: Span,
    ao_flat: Span,
    o_buf: Span,
    mlp_gate: Span,
    mlp_up: Span,
    mlp_act: Span,
    mlp_down: Span,
    logits_raw: Span,
    logits_out: Span,
    argmax_out: Span,
    fp8: Option<BatchFp8Scratch>,
}

impl BatchLayout {
    #[allow(dead_code)]
    pub(super) fn required_hbm_bytes(lanes: u32, max_ctx: u32) -> Result<u64> {
        Self::required_hbm_bytes_mode(lanes, max_ctx, false)
    }

    pub(super) fn required_hbm_bytes_mode(lanes: u32, max_ctx: u32, fp8: bool) -> Result<u64> {
        let dummy = Self::build_mode(0x1001_6000_8000_0000, 256 << 30, lanes, max_ctx, fp8)?;
        Ok(dummy.total_bytes.next_multiple_of(4096))
    }

    #[allow(dead_code)]
    pub(super) fn build(base: u64, capacity: u64, lanes: u32, max_ctx: u32) -> Result<Self> {
        Self::build_mode(base, capacity, lanes, max_ctx, false)
    }

    pub(super) fn build_mode(
        base: u64,
        capacity: u64,
        lanes: u32,
        max_ctx: u32,
        fp8: bool,
    ) -> Result<Self> {
        Self::build_attn(base, capacity, lanes, max_ctx, fp8, lane_context(lanes, u64::from(max_ctx))?)
    }

    /// [`Self::build_mode`] with the attention `lane_context` chose given.
    fn build_attn(
        base: u64,
        capacity: u64,
        lanes: u32,
        max_ctx: u32,
        fp8: bool,
        attn: LaneAttn,
    ) -> Result<Self> {
        struct Alloc { ar: Arena, base: u64, used: u64 }
        impl Alloc {
            fn take(&mut self, bytes: u64) -> Result<Span> {
                let sp = self.ar.persistent(bytes, CACHE_LINE)?;
                self.used = self.used.max((sp.address() - self.base) + sp.bytes());
                Ok(sp)
            }
        }
        let mut al = Alloc { ar: Arena::hbm(base, capacity)?, base, used: 0 };
        // TODO(rusty-bends-overhaul): a paged layout's one-lane layout is built at `base` and the
        // batched spans follow it, so the two never overlap.
        let model = match attn {
            LaneAttn::Paged { .. } => {
                let m = ModelLayout::build_for_ctx(base, capacity, Drafter::Absent, fp8, None, max_ctx)?;
                al.take(m.total_bytes)?;
                Some(m)
            }
            LaneAttn::Single => None,
        };
        let b = u64::from(lanes);
        let h = u64::from(HIDDEN);
        let q = u64::from(Q_DIM);
        let kv = u64::from(KV_DIM);
        let inter = u64::from(INTER);
        let vpad = u64::from(VOCAB_PAD);
        let dh = u64::from(HEAD_DIM);
        let nkv = u64::from(N_KV_HEADS);
        let ctx = u64::from(max_ctx);
        // Keys a lane's full-attention cache holds: the context, or whole chunks when paged.
        let full_keys = match attn {
            LaneAttn::Single => ctx,
            LaneAttn::Paged { chunks } => u64::from(chunks) * u64::from(KV_CHUNK),
        };
        let ring = u64::from(SWA_RING);
        // TODO(rusty-bends-overhaul): dense weight span bytes = elems * (1 if fp8 else 2);
        // FP8 span matches Fp8Matrix(pitch = K bytes) for [N, K] projections.
        let dense = |elems: u64| if fp8 { elems } else { elems * 2 };

        // 1. Weights + RoPE (a paged layout's are its one-lane layout's)
        let w0 = al.used;
        let mut lw = Vec::with_capacity(N_LAYERS);
        let (embed_tokens, lm_head, final_norm, rope_cos, rope_sin) = match &model {
            Some(m) => {
                for ls in &m.layers {
                    lw.push((
                        ls.in_norm, ls.post_attn_norm, ls.pre_ff_norm, ls.post_ff_norm, ls.q_proj,
                        ls.kv_proj, ls.gate_proj, ls.o_proj, ls.mlp_gate, ls.mlp_up, ls.mlp_down,
                        fp8.then_some(ls.scale),
                    ));
                }
                (m.embed_tokens, m.lm_head, m.final_norm, m.rope_cos, m.rope_sin)
            }
            None => (
                al.take(vpad * h * 2)?,
                al.take(vpad * h * 2)?,
                al.take(h * 2)?,
                al.take(ctx * dh * 2)?,
                al.take(ctx * dh * 2)?,
            ),
        };
        for _ in 0..if model.is_some() { 0 } else { N_LAYERS } {
            lw.push((
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(h * 2)?,
                al.take(dense(q * h))?,
                al.take(dense(2 * kv * h))?,
                al.take(dense(q * h))?,
                al.take(dense(h * q))?,
                al.take(dense(inter * h))?,
                al.take(dense(inter * h))?,
                al.take(dense(h * inter))?,
                if fp8 { Some(al.take(256)?) } else { None },
            ));
        }
        let weight_bytes = model.as_ref().map_or(al.used - w0, |m| m.weight_bytes);

        // 2. Per-lane KV caches (a paged lane's are its one-lane layout's: rings of K
        // `[128, ring, 2]` and paired V `[256, ring]`, K `[128, 16384, 2, chunks]` and paired V)
        let kv0 = al.used;
        // A paged lane's rings are one block, laid out as the one-lane layout's: one copy stages them.
        let lane_rings = match &model {
            Some(m) => Some(al.take(b * m.rings[0].bytes())?),
            None => None,
        };
        let mut layers = Vec::with_capacity(N_LAYERS);
        for (l, w) in lw.into_iter().enumerate() {
            // TODO(rusty-bends-overhaul): a paged lane's K [128, 16384, 2, chunks] and paired V
            // [256, 4096, 4 chunks] have the bytes of b * 2 * full_keys * 128 BF16 each.
            let (k_cache, v_cache) = match (&model, lane_rings) {
                (Some(m), Some(block)) if !is_full_layer(l) => {
                    let st = &m.layers[l];
                    (ring_in(m, block, st.k_cache)?, ring_in(m, block, st.v_cache)?)
                }
                _ => {
                    let kv_len = if is_full_layer(l) { full_keys } else { ring };
                    (al.take(b * nkv * kv_len * dh * 2)?, al.take(b * nkv * kv_len * dh * 2)?)
                }
            };
            layers.push(BatchLayerSpans {
                in_norm: w.0,
                post_attn_norm: w.1,
                pre_ff_norm: w.2,
                post_ff_norm: w.3,
                q_proj: w.4,
                kv_proj: w.5,
                gate_proj: w.6,
                o_proj: w.7,
                mlp_gate: w.8,
                mlp_up: w.9,
                mlp_down: w.10,
                scale: w.11,
                k_cache,
                v_cache,
            });
        }
        let kv_bytes = al.used - kv0;

        // 3. Scratch
        let sc0 = al.used;
        let tok_ids = al.take(b * 4)?;
        let cursors = al.take(b * 4)?;
        let res = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let nrm_a = al.take(b * h * 2)?;
        let nrm_b = al.take(b * h * 2)?;
        let q_buf = al.take(b * q * 2)?;
        let kv_buf = al.take(b * 2 * kv * 2)?;
        let gate_buf = al.take(b * q * 2)?;
        let q_grouped = al.take(b * nkv * 16 * dh * 2)?;
        let scores_swa = al.take(b * nkv * 16 * ring * 4)?;
        let probs_swa = al.take(b * nkv * 16 * ring * 2)?;
        let full = match attn {
            LaneAttn::Single => FullScratch::Single {
                scores: al.take(b * nkv * 16 * ctx * 4)?,
                probs: al.take(b * nkv * 16 * ctx * 2)?,
            },
            LaneAttn::Paged { chunks } => FullScratch::Paged(PagedScratch {
                chunks,
                lane_lines: al.take(b * CACHE_LINE)?,
                part: al.take(b * LANE_UNITS * PART_UNIT)?,
                stats: al.take(b * LANE_UNITS * STATS_UNIT)?,
                ao_acc: al.take(b * nkv * OUT_GROUP)?,
                stats_acc: al.take(b * nkv * STATS_GROUP)?,
                out: al.take(b * nkv * OUT_GROUP)?,
            }),
        };
        let ao_grouped = al.take(b * nkv * 16 * dh * 2)?;
        let ao_flat = al.take(b * q * 2)?;
        let o_buf = al.take(b * h * 2)?;
        let mlp_gate = al.take(b * inter * 2)?;
        let mlp_up = al.take(b * inter * 2)?;
        let mlp_act = al.take(b * inter * 2)?;
        let mlp_down = al.take(b * h * 2)?;
        let logits_raw = al.take(b * vpad * 2)?;
        let logits_out = al.take(b * vpad * 2)?;
        let argmax_out = al.take(b * 4)?;
        let fp8_scratch = if fp8 {
            Some(BatchFp8Scratch {
                nrm_a: al.take(b * h)?,
                nrm_b: al.take(b * h)?,
                ao_flat: al.take(b * q)?,
                mlp_act: al.take(b * inter)?,
            })
        } else {
            None
        };
        let scratch_bytes = al.used - sc0;
        let (staging_bytes, prefill_bytes) = model.as_ref().map_or((0, 0), |m| {
            (m.kv_bytes, m.total_bytes - m.weight_bytes - m.kv_bytes)
        });

        Ok(Self {
            base,
            lanes,
            max_ctx,
            attn,
            total_bytes: al.used.next_multiple_of(4096),
            weight_bytes,
            kv_bytes,
            scratch_bytes,
            model,
            lane_rings,
            staging_bytes,
            prefill_bytes,
            embed_tokens,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            layers,
            tok_ids,
            cursors,
            res,
            nrm_a,
            nrm_b,
            q_buf,
            kv_buf,
            gate_buf,
            q_grouped,
            scores_swa,
            probs_swa,
            full,
            ao_grouped,
            ao_flat,
            o_buf,
            mlp_gate,
            mlp_up,
            mlp_act,
            mlp_down,
            logits_raw,
            logits_out,
            argmax_out,
            fp8: fp8_scratch,
        })
    }

    fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        (
            self.res[(2 * layer) % 3],
            self.res[(2 * layer + 1) % 3],
            self.res[(2 * layer + 2) % 3],
        )
    }

    fn final_residual(&self) -> Span {
        self.res[(2 * (N_LAYERS - 1) + 2) % 3]
    }

    fn offset(&self, sp: Span) -> u64 {
        sp.address() - self.base
    }

    fn paged(&self) -> Option<&PagedScratch> {
        match &self.full {
            FullScratch::Paged(p) => Some(p),
            FullScratch::Single { .. } => None,
        }
    }

    /// Lane `lane`'s full-attention `(K, V)` cache of layer `layer`.
    fn lane_cache(&self, layer: usize, lane: u32) -> Result<(Span, Span)> {
        if let (Some(m), Some(block), false) = (&self.model, self.lane_rings, is_full_layer(layer)) {
            let rb = m.rings[0].bytes();
            if lane >= self.lanes {
                return Err("a ring of a lane outside the batch".into());
            }
            let own = block.subspan(u64::from(lane) * rb, rb)?;
            let st = &m.layers[layer];
            return Ok((ring_in(m, own, st.k_cache)?, ring_in(m, own, st.v_cache)?));
        }
        let ls = &self.layers[layer];
        let bytes = ls.k_cache.bytes() / u64::from(self.lanes);
        let at = u64::from(lane) * bytes;
        Ok((ls.k_cache.subspan(at, bytes)?, ls.v_cache.subspan(at, bytes)?))
    }

    /// `[128, 4096]` K page `page` of chunk `chunk`, KV head `head`, in a paged lane cache.
    fn k_page(&self, layer: usize, lane: u32, chunk: u32, head: u32, page: u32) -> Result<Span> {
        let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
        let head_bytes = u64::from(KV_CHUNK) * u64::from(HEAD_DIM) * 2;
        let at = (u64::from(chunk) * u64::from(N_KV_HEADS) + u64::from(head)) * head_bytes
            + u64::from(page) * page_bytes;
        Ok(self.lane_cache(layer, lane)?.0.subspan(at, page_bytes)?)
    }

    /// `[256, 4096]` paired V page `page` of chunk `chunk` in a paged lane cache.
    fn v_page(&self, layer: usize, lane: u32, chunk: u32, page: u32) -> Result<Span> {
        let page_bytes = u64::from(PF_PAGE) * 2 * u64::from(HEAD_DIM) * 2;
        let at = (u64::from(chunk) * PF_PAGES as u64 + u64::from(page)) * page_bytes;
        Ok(self.lane_cache(layer, lane)?.1.subspan(at, page_bytes)?)
    }

    /// Views of lane `lane`'s one-row prep in layer `l` of a paged layout: its Q and KV columns,
    /// its line, its grouped query rows and its K and V caches.
    // TODO(rusty-bends-overhaul): a lane's prep views are its own column, line, query rows and
    // caches, disjoint from every other lane's.
    fn prep_views(&self, l: usize, lane: u32) -> Result<[Span; 6]> {
        let pg = self.paged().ok_or("paged program on a single-shot layout")?;
        let q_lane = u64::from(HEAD_DIM) * u64::from(ROWS_Q) * u64::from(N_KV_HEADS) * 2;
        let (k, v) = self.lane_cache(l, lane)?;
        Ok([
            Self::column(self.q_buf, lane, Q_DIM, 2)?,
            Self::column(self.kv_buf, lane, 2 * KV_DIM, 2)?,
            pg.line(lane)?,
            self.q_grouped.subspan(u64::from(lane) * q_lane, q_lane)?,
            k,
            v,
        ])
    }

    /// Views of lane `lane`'s one-row gate in layer `l` of a paged layout: its F32 attention
    /// output, its gate column (the layer scale for FP8) and its o_proj input column.
    fn gate_views(&self, l: usize, lane: u32) -> Result<Vec<Span>> {
        let pg = self.paged().ok_or("paged program on a single-shot layout")?;
        let gate_col = Self::column(self.gate_buf, lane, Q_DIM, 2)?;
        Ok(match (self.fp8, self.layers[l].scale) {
            (Some(f), Some(sc)) => vec![pg.lane_out(lane)?, gate_col, sc, Self::column(f.ao_flat, lane, Q_DIM, 1)?],
            (None, None) => vec![pg.lane_out(lane)?, gate_col, Self::column(self.ao_flat, lane, Q_DIM, 2)?],
            _ => return Err("batch precision and scale layout disagree".into()),
        })
    }

    /// `[128, SWA_RING]` K of KV head `head` in lane `lane`'s ring of sliding-window layer `layer`.
    fn k_ring_head(&self, layer: usize, lane: u32, head: u32) -> Result<Span> {
        let head_bytes = u64::from(SWA_RING) * u64::from(HEAD_DIM) * 2;
        Ok(self.lane_cache(layer, lane)?.0.subspan(u64::from(head) * head_bytes, head_bytes)?)
    }

    /// Pairs `(staging, lane)` of caches a staging copy moves between the one-lane staging caches
    /// and lane `lane`: the block of every sliding-window ring, whole (`chunk = None`), or the
    /// 16,384-key chunk `chunk` of every full-attention layer. A copy of `rows` prompt rows takes the rings and the
    /// chunks `0..ceil(rows / 16384)`.
    // TODO(rusty-bends-overhaul): each pair has equal sizes, its staging side lies in the one-lane
    // layout's caches and its lane side in lane `lane`'s, and the pairs of the rings and of chunks
    // 0..n cover rows 0..n * 16384 of every cache.
    fn stage_pairs(&self, lane: u32, chunk: Option<u32>) -> Result<Vec<(Span, Span)>> {
        let m = self.model.as_ref().ok_or("a single-shot layout stages no lane")?;
        let mut pairs = Vec::new();
        for l in 0..N_LAYERS {
            let (k, v) = self.lane_cache(l, lane)?;
            let st = &m.layers[l];
            match (is_full_layer(l), chunk) {
                (true, Some(c)) => {
                    let bytes = st.k_chunk(c as usize)?.bytes();
                    let at = u64::from(c) * bytes;
                    pairs.push((st.k_chunk(c as usize)?, k.subspan(at, bytes)?));
                    pairs.push((st.v_chunk(c as usize)?, v.subspan(at, bytes)?));
                }
                _ => {}
            }
        }
        if chunk.is_none() {
            let rb = m.rings[0].bytes();
            let block = self.lane_rings.ok_or("a paged layout without its ring blocks")?;
            pairs.push((m.rings[0], block.subspan(u64::from(lane) * rb, rb)?));
        }
        if pairs.iter().any(|(a, b)| a.bytes() != b.bytes()) {
            return Err("a staging copy changes size".into());
        }
        Ok(pairs)
    }

    /// Every lane cache of the layout, once each.
    fn kv_spans(&self) -> Vec<Span> {
        let paged = self.lane_rings.is_some();
        let caches = self.layers.iter().enumerate().filter(|&(l, _)| !paged || is_full_layer(l));
        caches.flat_map(|(_, ls)| [ls.k_cache, ls.v_cache]).chain(self.lane_rings).collect()
    }

    /// Lane `lane`'s column of a `[width, B]` buffer of `elem` bytes.
    fn column(span: Span, lane: u32, width: u32, elem: u64) -> Result<Span> {
        let bytes = u64::from(width) * elem;
        Ok(span.subspan(u64::from(lane) * bytes, bytes)?)
    }
}

/// The command pool's state, for a refusal at load: a set of lanes whose programs do not fit
/// beside one another says how far it got.
fn pool_note(session: &DagSession) -> String {
    let fp = session.command_footprint();
    format!(
        " (command pages: {} in use, {} free of {}; {} kernel windows)",
        fp.command_pages,
        session.free_command_pages(),
        session.total_command_pages(),
        fp.kernel_windows,
    )
}

/// Programs of one layer: one program, or for a paged full-attention layer the pre-attention
/// program, the chunk programs `chunks[c][group]` a step runs while lanes reach chunk `c`, and
/// the program from the chunk fold's normalisation on.
enum LayerDags {
    Whole(PreparedDag),
    /// A sliding-window layer of a paged layout: its lane groups' ring programs, run in order.
    Ring(Vec<PreparedDag>),
    Paged { pre: PreparedDag, chunks: Vec<Vec<PreparedDag>>, post: PreparedDag },
}

/// Largest single staging copy, and copies per program (as prefix parking runs them).
const STAGE_COPY: u64 = 32 << 20;
const STAGE_COPIES_PER_PROGRAM: usize = 32;

/// Copy programs between the staging caches and one lane, one way: the rings, then one set per
/// 16,384-key chunk. Rows `0..r` take the rings and chunks `0..ceil(r / 16384)`.
struct StageCopies {
    rings: Vec<PreparedDag>,
    chunks: Vec<Vec<PreparedDag>>,
}

impl StageCopies {
    fn programs(&self, rows: usize) -> Vec<&PreparedDag> {
        let n = rows.div_ceil(KV_CHUNK as usize).min(self.chunks.len());
        self.rings.iter().chain(self.chunks[..n].iter().flatten()).collect()
    }

    fn release(self, session: &mut DagSession) {
        for d in self.rings.into_iter().chain(self.chunks.into_iter().flatten()) {
            let _ = session.release(d);
        }
    }
}

/// `(src, dst)` pieces of at most [`STAGE_COPY`] bytes, `save`: staging to lane, else back.
// TODO(rusty-bends-overhaul): the pieces of a pair tile it exactly, in order, src and dst alike.
fn stage_pieces(pairs: &[(Span, Span)], save: bool) -> Result<Vec<(Span, Span)>> {
    let mut out = Vec::new();
    for &(staging, lane) in pairs {
        let (from, to) = if save { (staging, lane) } else { (lane, staging) };
        let mut off = 0;
        while off < from.bytes() {
            let n = (from.bytes() - off).min(STAGE_COPY);
            out.push((from.subspan(off, n)?, to.subspan(off, n)?));
            off += n;
        }
    }
    Ok(out)
}

fn stage_programs(session: &mut DagSession, pairs: &[(Span, Span)], save: bool) -> Result<Vec<PreparedDag>> {
    stage_pieces(pairs, save)?
        .chunks(STAGE_COPIES_PER_PROGRAM)
        .map(|batch| {
            let nodes = batch
                .iter()
                .map(|&(a, b)| {
                    let op = EdmaTransfer::linear(a, b, u32::try_from(a.bytes())?, Element::U32)?;
                    Ok(Node { op: Operation::Edma(op), after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            let program = session
                .prepare(|_| Ok(nodes))
                .map_err(|e| format!("staging copy prep: {e}{}", pool_note(session)))?;
            session.verify_program(&program)?;
            Ok(program)
        })
        .collect()
}

/// A paged engine's prompt reading: the one-lane 512-row prompt programs on the staging caches,
/// and per lane the copies into (`save`) and out of (`load`) its own caches.
struct LanePrompts {
    dags: PrefillDags,
    save: Vec<StageCopies>,
    load: Vec<StageCopies>,
    staging: Staging,
}

/// The lane whose prompt rows `0..rows` the staging caches hold.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Staging(Option<(usize, usize)>);

/// The copies that stage a lane: lane `save.0`'s rows `0..save.1` out of the staging caches into
/// that lane's own, then lane `load.0`'s rows `0..load.1` in.
#[derive(Debug, Default, PartialEq, Eq)]
struct StageMoves {
    save: Option<(usize, usize)>,
    load: Option<(usize, usize)>,
}

impl Staging {
    /// The staging caches are to hold lane `lane`'s rows `0..rows` for its next tile.
    // TODO(rusty-bends-overhaul): after `stage(lane, rows)` the staging caches hold exactly lane
    // `lane`'s rows 0..rows, and every lane whose held rows they lost has them in its own caches.
    fn stage(&mut self, lane: usize, rows: usize) -> std::result::Result<StageMoves, String> {
        match self.0 {
            Some((held, r)) if held == lane => {
                if r != rows {
                    return Err(format!("lane {lane} resumes its prompt at row {rows}, staged at {r}"));
                }
                Ok(StageMoves::default())
            }
            held => {
                self.0 = Some((lane, rows));
                Ok(StageMoves { save: held, load: (rows > 0).then_some((lane, rows)) })
            }
        }
    }

    /// A tile of lane `lane` read its rows up to `rows`.
    fn read(&mut self, lane: usize, rows: usize) -> std::result::Result<(), String> {
        match self.0 {
            Some((held, r)) if held == lane && r < rows => {
                self.0 = Some((lane, rows));
                Ok(())
            }
            other => Err(format!("lane {lane} read a tile to row {rows}, staged {other:?}")),
        }
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: the copy into its own caches.
    fn done(&mut self, lane: usize, rows: usize) -> std::result::Result<(usize, usize), String> {
        if self.0 != Some((lane, rows)) {
            return Err(format!("lane {lane} ends its prompt at row {rows}, staged {:?}", self.0));
        }
        self.0 = None;
        Ok((lane, rows))
    }

    /// Lane `lane`'s prompt was cancelled: the staging caches hold nothing to keep.
    fn dropped(&mut self, lane: usize) {
        if self.0.is_some_and(|(held, _)| held == lane) {
            self.0 = None;
        }
    }
}

pub struct BatchEngine {
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    hbm: ResidentBuffer,
    layout: BatchLayout,
    embed_dag: PreparedDag,
    layer_dags: Vec<LayerDags>,
    readout_dag: PreparedDag,
    eos_ids: Vec<u32>,
    prompts: Option<LanePrompts>,
}

fn push(nodes: &mut Vec<Node>, op: Operation, after: Vec<usize>) -> usize {
    let id = nodes.len();
    nodes.push(Node { op, after });
    id
}

/// What the layer programs of one batched engine are built from.
struct Build<'a, 'k> {
    texts: &'a Texts,
    bound: &'a super::abi::Bound<'k>,
    slots: [usize; 12],
    fp8_slots: Option<[usize; 4]>,
    /// A paged layout's one-lane programs: its per-lane preps and gates (and its prompt programs).
    single: Option<Slots>,
    layout: &'a BatchLayout,
}

impl Build<'_, '_> {
    fn tpc(&self, b: &DagBinder<'_>, slot: usize, views: &[Span]) -> Result<Operation> {
        let args = checked_args(self.texts.programs[slot], views)?;
        Ok(Operation::Tpc(self.bound.launch(b, slot, &args)?))
    }

    fn fp8(&self) -> bool {
        self.layout.fp8.is_some()
    }

    /// Input norm and the Q, KV and gate projections of layer `l`: `[norm, q, kv, gate]`.
    fn pre(&self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, l: usize) -> Result<[usize; 4]> {
        let layout = self.layout;
        let ls = &layout.layers[l];
        let (inp, _, _) = layout.layer_io(l);
        let lanes = layout.lanes;
        let nrm_a_in = layout.fp8.map_or(layout.nrm_a, |f| f.nrm_a);
        let n_norm = if let (Some(fs), Some(sc)) = (self.fp8_slots, ls.scale) {
            push(nodes, self.tpc(b, fs[0], &[inp, ls.in_norm, sc, nrm_a_in])?, vec![])
        } else {
            push(nodes, self.tpc(b, self.slots[1], &[inp, ls.in_norm, layout.nrm_a])?, vec![])
        };
        let fp8 = self.fp8();
        let n_q = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, Q_DIM, nrm_a_in, ls.q_proj, layout.q_buf)?, vec![n_norm]);
        let n_kv = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, 512, nrm_a_in, ls.kv_proj, layout.kv_buf)?, vec![n_norm]);
        let n_gate = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, Q_DIM, nrm_a_in, ls.gate_proj, layout.gate_buf)?, vec![n_norm]);
        Ok([n_norm, n_q, n_kv, n_gate])
    }

    /// After the gated attention rows (node `n_agate`): o_proj, post-attention norm, MLP and
    /// post-MLP norm of layer `l`.
    fn post(&self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, l: usize, n_agate: usize) -> Result<()> {
        let layout = self.layout;
        let ls = &layout.layers[l];
        let (inp, mid, out) = layout.layer_io(l);
        let (lanes, fp8) = (layout.lanes, self.fp8());
        let nrm_b_in = layout.fp8.map_or(layout.nrm_b, |f| f.nrm_b);
        let ao_in = layout.fp8.map_or(layout.ao_flat, |f| f.ao_flat);
        let act_in = layout.fp8.map_or(layout.mlp_act, |f| f.mlp_act);
        let n_o = push(nodes, dense_nk_op(fp8, lanes, Q_DIM, HIDDEN, ao_in, ls.o_proj, layout.o_buf)?, vec![n_agate]);
        let n_pa = push(nodes, self.tpc(b, self.slots[3], &[layout.o_buf, ls.post_attn_norm, inp, mid])?, vec![n_o]);
        let n_ffn = if let (Some(fs), Some(sc)) = (self.fp8_slots, ls.scale) {
            push(nodes, self.tpc(b, fs[1], &[mid, ls.pre_ff_norm, sc, nrm_b_in])?, vec![n_pa])
        } else {
            push(nodes, self.tpc(b, self.slots[1], &[mid, ls.pre_ff_norm, layout.nrm_b])?, vec![n_pa])
        };
        let n_mg = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, INTER, nrm_b_in, ls.mlp_gate, layout.mlp_gate)?, vec![n_ffn]);
        let n_mu = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, INTER, nrm_b_in, ls.mlp_up, layout.mlp_up)?, vec![n_ffn]);
        let n_swi = if let (Some(fs), Some(sc)) = (self.fp8_slots, ls.scale) {
            push(nodes, self.tpc(b, fs[3], &[layout.mlp_gate, layout.mlp_up, sc, act_in])?, vec![n_mg, n_mu])
        } else {
            push(nodes, self.tpc(b, self.slots[9], &[layout.mlp_gate, layout.mlp_up, layout.mlp_act])?, vec![n_mg, n_mu])
        };
        let n_md = push(nodes, dense_nk_op(fp8, lanes, INTER, HIDDEN, act_in, ls.mlp_down, layout.mlp_down)?, vec![n_swi]);
        push(nodes, self.tpc(b, self.slots[3], &[layout.mlp_down, ls.post_ff_norm, mid, out])?, vec![n_md]);
        Ok(())
    }

    /// The whole program of a sliding-window layer, or of a full-attention layer whose lanes
    /// hold at most `MAX_BF16_K` keys: one `Q K^T`, softmax and `P V` per lane and KV head.
    fn whole(&self, b: &DagBinder<'_>, l: usize) -> Result<Vec<Node>> {
        let layout = self.layout;
        let ls = &layout.layers[l];
        let lanes = layout.lanes;
        let full = is_full_layer(l);
        let (scores, probs, prep_slot, sm_slot, kv_len) = match (full, layout.full) {
            (true, FullScratch::Single { scores, probs }) => (scores, probs, self.slots[5], self.slots[7], layout.max_ctx),
            (false, _) => (layout.scores_swa, layout.probs_swa, self.slots[4], self.slots[6], SWA_RING),
            (true, FullScratch::Paged(_)) => return Err("a paged layer has no single program".into()),
        };
        let mut nodes: Vec<Node> = Vec::with_capacity(16 + (lanes as usize) * 4);
        let [_, n_q, n_kv, n_gate] = self.pre(b, &mut nodes, l)?;
        let n_prep = push(&mut nodes, self.tpc(b, prep_slot, &[
            layout.q_buf, layout.kv_buf, layout.cursors, layout.rope_cos, layout.rope_sin,
            layout.q_grouped, ls.k_cache, ls.v_cache,
        ])?, vec![n_q, n_kv]);

        // Per-lane x per-KV-head MME Q@K^T (100% FP32 scores)
        let q_unit = 16u64 * u64::from(HEAD_DIM) * 2;
        let k_unit = u64::from(kv_len) * u64::from(HEAD_DIM) * 2;
        let sc_unit = 16u64 * u64::from(kv_len) * 4;
        let pr_unit = 16u64 * u64::from(kv_len) * 2;
        let n_heads = u64::from(lanes) * u64::from(N_KV_HEADS);
        // 2-wide MME pipeline (keeps both MME engines saturated while keeping node fan-in <= 3)
        let mut qk_tail = [None::<usize>; 2];
        for h_idx in 0..n_heads {
            let q_h = layout.q_grouped.subspan(h_idx * q_unit, q_unit)?;
            let k_h = ls.k_cache.subspan(h_idx * k_unit, k_unit)?;
            let sc_h = scores.subspan(h_idx * sc_unit, sc_unit)?;
            let g = Fp32Gemm::new(
                16, HEAD_DIM, kv_len, BLayout::Nk,
                bf(q_h, HEAD_DIM), bf(k_h, HEAD_DIM),
                Fp32Matrix::new(sc_h.address(), sc_h.bytes(), kv_len),
            )?;
            let g = g.with_tall_rows().unwrap_or(g);
            let dep = qk_tail[(h_idx & 1) as usize].unwrap_or(n_prep);
            qk_tail[(h_idx & 1) as usize] = Some(push(&mut nodes, Operation::Fp32(g), vec![dep]));
        }
        let qk_deps: Vec<usize> = qk_tail.into_iter().flatten().collect();

        // Single fused batched softmax across all B * 32 rows
        let n_sm = push(&mut nodes, self.tpc(b, sm_slot, &[scores, layout.cursors, probs])?, qk_deps);

        // Per-lane x per-KV-head MME P@V (2-wide pipeline)
        let mut pv_tail = [None::<usize>; 2];
        for h_idx in 0..n_heads {
            let pr_h = probs.subspan(h_idx * pr_unit, pr_unit)?;
            let v_h = ls.v_cache.subspan(h_idx * k_unit, k_unit)?;
            let ao_h = layout.ao_grouped.subspan(h_idx * q_unit, q_unit)?;
            let g = Gemm::bf16(
                16, kv_len, HEAD_DIM,
                bf(pr_h, kv_len), bf(v_h, HEAD_DIM), bf(ao_h, HEAD_DIM),
            )?;
            let dep = pv_tail[(h_idx & 1) as usize].unwrap_or(n_sm);
            pv_tail[(h_idx & 1) as usize] = Some(push(&mut nodes, Operation::Gemm(g), vec![dep]));
        }
        let mut pv_deps: Vec<usize> = pv_tail.into_iter().flatten().collect();
        pv_deps.push(n_gate);

        let n_agate = if let (Some(fs), Some(sc)) = (self.fp8_slots, ls.scale) {
            let ao_in = layout.fp8.map_or(layout.ao_flat, |f| f.ao_flat);
            push(&mut nodes, self.tpc(b, fs[2], &[layout.ao_grouped, layout.gate_buf, sc, ao_in])?, pv_deps)
        } else {
            push(&mut nodes, self.tpc(b, self.slots[8], &[layout.ao_grouped, layout.gate_buf, layout.ao_flat])?, pv_deps)
        };
        self.post(b, &mut nodes, l, n_agate)?;
        Ok(nodes)
    }

    /// Norm, projections and each lane's one-row paired-KV prep of layer `l` of a paged layout
    /// (the one-lane programs: RoPE into the ring of a sliding-window layer, NoPE into the
    /// chunks of a full layer), each lane into its own caches at its own line.
    fn paged_pre(&self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, l: usize) -> Result<()> {
        let layout = self.layout;
        let single = self.single.ok_or("a paged layout without its one-lane programs")?;
        let model = layout.model.as_ref().ok_or("a paged layout without its one-lane layout")?;
        let [_, n_q, n_kv, _] = self.pre(b, nodes, l)?;
        for lane in 0..layout.lanes {
            let [q_col, kv_col, line, q_out, k, v] = layout.prep_views(l, lane)?;
            let op = if is_full_layer(l) {
                let slot = single.attn_prep_vp_nope_t1;
                let args = attn_prep_vp_nope_args(
                    self.texts.programs[slot], 1, &[HEAD_DIM, ROWS_Q, N_KV_HEADS], model,
                    q_col, kv_col, line, q_out, k, v,
                )?;
                Operation::Tpc(self.bound.launch(b, slot, &args)?)
            } else {
                self.tpc(b, single.attn_prep_vp_rope_t1, &[
                    q_col, kv_col, line, layout.rope_cos, layout.rope_sin, q_out, k, v,
                ])?
            };
            push(nodes, op, vec![n_q, n_kv]);
        }
        Ok(())
    }

    /// Each lane's one-row gate over its F32 attention output (the one-lane program), then
    /// o_proj, norms and MLP as in [`Self::post`]. `after`: the node the gates wait for.
    fn paged_gates_post(&self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, l: usize, after: Option<usize>) -> Result<()> {
        let layout = self.layout;
        let single = self.single.ok_or("a paged layout without its one-lane programs")?;
        let slot = match (layout.fp8, single.fp8) {
            (Some(_), Some(f8)) => f8.attn_gate_f32_pages,
            (None, _) => single.attn_gate_f32,
            (Some(_), None) => return Err("an FP8 batch without its FP8 one-lane gate".into()),
        };
        let mut prev = after;
        for lane in 0..layout.lanes {
            let views = layout.gate_views(l, lane)?;
            prev = Some(push(nodes, self.tpc(b, slot, &views)?, prev.into_iter().collect()));
        }
        self.post(b, nodes, l, prev.ok_or("a batched layout without lanes")?)
    }

    /// Program `gi` of sliding-window layer `l` of a paged layout: the ring units of lane group
    /// `groups[gi]` (16 lanes x two KV heads, `RowMask::Ring` as one lane's decode step) and their
    /// `combine_vp`; the first program also holds the projections and preps, the last the gates
    /// and the MLP.
    fn ring(
        &self,
        b: &DagBinder<'_>,
        rk: &RowPageKernels<'_>,
        slots: &RowSlots,
        l: usize,
        gi: usize,
        groups: &[(u32, u32)],
    ) -> Result<Vec<Node>> {
        let layout = self.layout;
        let pg = layout.paged().ok_or("paged program on a single-shot layout")?;
        let mut nodes = Vec::new();
        let mut marks = Vec::new();
        if gi == 0 {
            marks.push((0, format!("layer {l} projections")));
            self.paged_pre(b, &mut nodes, l)?;
        }
        let (l0, n) = groups[gi];
        marks.push((nodes.len(), format!("layer {l} ring units of lanes {l0}..{}", l0 + n)));
        let q_head = u64::from(HEAD_DIM) * u64::from(ROWS_Q) * 2;
        let mut pipe = RowPipeline::new(rk, ROWS_Q, HEAD_DIM, slots.scores, slots.probs)?;
        for lane in l0..l0 + n {
            let (_, v) = layout.lane_cache(l, lane)?;
            for head in 0..N_KV_HEADS {
                let (partial, stats) = pg.unit(l0, n, 0, lane, head)?;
                pipe.unit(b, &mut nodes, &RowUnit {
                    queries: layout.q_grouped.subspan(u64::from(N_KV_HEADS * lane + head) * q_head, q_head)?,
                    keys: layout.k_ring_head(l, lane, head)?,
                    key_rows: SWA_RING,
                    values_pair: v,
                    partial,
                    stats,
                    mask: RowMask::Ring {
                        cursor: pg.line(lane)?,
                        block_t: 1,
                        t0: 0,
                        window: SLIDING_WINDOW,
                        ring: SWA_RING,
                    },
                }, None, None)?;
            }
        }
        pipe.finish(&mut nodes);
        let [part, stats, out] = pg.ring_group(l0, n)?;
        let n_comb = push(&mut nodes, row_pipe::combine_vp(b, rk, ROWS_Q, N_KV_HEADS * n, 1, part, stats, out)?, vec![]);
        if gi + 1 == groups.len() {
            marks.push((nodes.len(), format!("layer {l} gates and MLP")));
            self.paged_gates_post(b, &mut nodes, l, Some(n_comb))?;
        }
        let what = format!("mg batch layer {l} ring program {gi}");
        direct_trace::edges(b, nodes, &slots.reuse(), &marks, &what)
    }

    /// Chunk `chunk` of a paged full layer for lanes `l0..l0 + n`: every `(page, lane, KV head)`
    /// unit through the shared `RowPipeline`, then one `combine_vp_acc` fold into the running output.
    #[allow(clippy::too_many_arguments)]
    fn paged_chunk(
        &self,
        b: &DagBinder<'_>,
        rk: &RowPageKernels<'_>,
        slots: &RowSlots,
        l: usize,
        chunk: u32,
        (l0, n): (u32, u32),
    ) -> Result<Vec<Node>> {
        let layout = self.layout;
        let pg = layout.paged().ok_or("paged program on a single-shot layout")?;
        let q_head = u64::from(HEAD_DIM) * u64::from(ROWS_Q) * 2;
        let mut pipe = RowPipeline::new(rk, ROWS_Q, HEAD_DIM, slots.scores, slots.probs)?;
        let mut nodes = Vec::with_capacity(3 * (LANE_UNITS * u64::from(n)) as usize + 1);
        for page in 0..PF_PAGES as u32 {
            for lane in l0..l0 + n {
                for head in 0..N_KV_HEADS {
                    let (partial, stats) = pg.unit(l0, n, page, lane, head)?;
                    pipe.unit(b, &mut nodes, &RowUnit {
                        queries: layout.q_grouped.subspan(u64::from(N_KV_HEADS * lane + head) * q_head, q_head)?,
                        keys: layout.k_page(l, lane, chunk, head, page)?,
                        key_rows: PF_PAGE,
                        values_pair: layout.v_page(l, lane, chunk, page)?,
                        partial,
                        stats,
                        mask: RowMask::Causal {
                            cursor: pg.line(lane)?,
                            block_t: 1,
                            coff: 0,
                            pbase: chunk * KV_CHUNK + page * PF_PAGE,
                        },
                    }, None, None)?;
                }
            }
        }
        pipe.finish(&mut nodes);
        let [part, stats, acc, stats_acc] = pg.group(l0, n)?;
        nodes.push(Node {
            op: row_pipe::combine_vp_acc(
                b, rk, ROWS_Q, N_KV_HEADS * n, PF_PAGES as u32, chunk == 0, part, stats, acc, stats_acc,
            )?,
            after: vec![],
        });
        let what = format!("mg batch layer {l} chunk {chunk} lanes {l0}..{}", l0 + n);
        direct_trace::edges(b, nodes, &slots.reuse(), &[], &what)
    }

    /// From the chunk fold on: normalise every lane's output, then gate each lane, o_proj, norms
    /// and MLP ([`Self::paged_gates_post`]).
    fn paged_post(&self, b: &DagBinder<'_>, rk: &RowPageKernels<'_>, l: usize) -> Result<Vec<Node>> {
        let layout = self.layout;
        let pg = layout.paged().ok_or("paged program on a single-shot layout")?;
        let mut nodes = Vec::with_capacity(12 + layout.lanes as usize);
        let fin = push(&mut nodes, row_pipe::combine_finish(
            b, rk, ROWS_Q, N_KV_HEADS * layout.lanes, pg.ao_acc, pg.stats_acc, pg.out,
        )?, vec![]);
        self.paged_gates_post(b, &mut nodes, l, Some(fin))?;
        Ok(nodes)
    }
}

/// SRAM ping-pong slots of the shared paged pipeline: two `[4096, 16]` BF16 score and two
/// weight slots, at the start of the one-lane SRAM pool (no prompt program runs beside a step).
struct RowSlots {
    scores: [Span; 2],
    probs: [Span; 2],
}

impl RowSlots {
    // TODO(rusty-bends-overhaul): the four slots are disjoint and inside the SRAM buffer.
    fn carve(sram: Span) -> Result<Self> {
        let slot = u64::from(PF_PAGE) * u64::from(ROWS_Q) * 2;
        let at = |i: u64| sram.subspan(i * slot, slot);
        Ok(Self { scores: [at(0)?, at(1)?], probs: [at(2)?, at(3)?] })
    }

    fn reuse(&self) -> Vec<Span> {
        vec![self.scores[0], self.scores[1], self.probs[0], self.probs[1]]
    }
}

impl BatchEngine {
    pub fn open(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
    ) -> Result<Self> {
        Self::open_with_parent(model_dir, kernels_dir, h6_path, lanes, max_ctx, None, None)
    }

    pub(super) fn open_mode(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
        fp8: Option<&Fp8Files>,
    ) -> Result<Self> {
        Self::open_with_parent(model_dir, kernels_dir, h6_path, lanes, max_ctx, fp8, None)
    }

    fn open_with_parent(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
        fp8: Option<&Fp8Files>,
        parent: Option<u32>,
    ) -> Result<Self> {
        let attn = lane_context(lanes, u64::from(max_ctx))?;
        let spec: ModelSpec = crate::engine::model_spec(model_dir)?;
        let eos_ids: Vec<u32> = spec.eos_token_ids.iter().filter_map(|&v| u32::try_from(v).ok()).collect();
        let h6_bytes = load_h6(h6_path)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;
        let fp8_mode = fp8.is_some();

        let mut texts = Texts::new();
        let progs = batch_programs(lanes, max_ctx);
        let mut slots = [0usize; 12];
        for (i, p) in progs.into_iter().enumerate() {
            slots[i] = texts.load(p, kernels_dir)?;
        }
        let fp8_slots = if fp8_mode {
            let fp_progs = batch_fp8_programs(lanes);
            let mut s = [0usize; 4];
            for (i, p) in fp_progs.into_iter().enumerate() {
                s[i] = texts.load(p, kernels_dir)?;
            }
            Some(s)
        } else {
            None
        };
        // A paged layout runs the one-lane programs for its per-lane attention and its prompts.
        let (single, row_texts) = match attn {
            LaneAttn::Paged { .. } => {
                let mut single = Slots::load_all(&mut texts, kernels_dir)?;
                if fp8_mode {
                    single.fp8 = Some(Fp8Slots::load_all(&mut texts, kernels_dir)?);
                }
                (Some(single), Some(RowPageTexts::load(kernels_dir)?))
            }
            LaneAttn::Single => (None, None),
        };

        let req_hbm = BatchLayout::required_hbm_bytes_mode(lanes, max_ctx, fp8_mode)?;
        let (report, _) = plan_report_batch_mode(lanes, max_ctx, fp8_mode)?;
        let owner = crate::engine::direct_owner::Owner::open(model_dir, lanes, &report, parent)?;
        let cfg = crate::engine::direct_owner::stock_config(req_hbm)?;
        let mut session = DagSession::open_stock_sram(cfg)?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        crate::engine::direct_trace::configure_sob_audit(&mut session)?;
        session.install_h6(&coeffs)?;
        let hbm = session.alloc_hbm_aligned(req_hbm, 4096)?;
        let mut layout = BatchLayout::build_mode(hbm.address(), hbm.bytes(), lanes, max_ctx, fp8_mode)?;
        eprintln!(
            "[mg-batch] layout ready: precision={} lanes={} max_ctx={} attention={} HBM={:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, staging={:.2} GiB, scratch={:.1} MiB, prompt scratch={:.1} MiB)",
            if fp8_mode { "fp8" } else { "bf16" },
            lanes,
            max_ctx,
            match attn {
                LaneAttn::Single => "single".to_owned(),
                LaneAttn::Paged { chunks } => format!("paged({chunks} chunks of {KV_CHUNK}, prompts in {PREFILL_ROWS}-row tiles)"),
            },
            layout.total_bytes as f64 / (1u64 << 30) as f64,
            layout.weight_bytes as f64 / (1u64 << 30) as f64,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            layout.staging_bytes as f64 / (1u64 << 30) as f64,
            layout.scratch_bytes as f64 / (1u64 << 20) as f64,
            layout.prefill_bytes as f64 / (1u64 << 20) as f64,
        );
        // Paged pages and rings are read whole: unwritten keys past a cursor are masked, but
        // their values still meet a zero weight, so they must hold finite bytes (`0 * NaN`). The
        // one-lane SRAM pool takes the prompt programs' operands; its start holds the zero tile
        // first, then the step's score and weight slots.
        let lanes_kv = layout.kv_spans();
        let row_slots = match layout.model.as_mut() {
            Some(model) => {
                let sram = place_sram(&mut session, model)?;
                if sram.span().bytes() < ZERO_TILE {
                    return Err("the one-lane SRAM pool is smaller than the zero tile".into());
                }
                let staging = model.layers.iter().flat_map(|ls| [ls.k_cache, ls.v_cache]);
                zero_spans(&mut session, sram, staging.chain(lanes_kv.iter().copied()).collect::<Vec<_>>())?;
                Some(RowSlots::carve(sram.span())?)
            }
            None => None,
        };

        texts.pack_windows(&[])?;
        let bound = texts.stage_packed(&mut session)?;
        let row_kernels = match &row_texts {
            Some(t) => Some(t.stage(&mut session)?),
            None => None,
        };

        let embed_dag = session.prepare(|b| {
            let args = checked_args(texts.programs[slots[0]], &[layout.embed_tokens, layout.tok_ids, layout.res[0]])?;
            Ok(vec![Node { op: Operation::Tpc(bound.launch(b, slots[0], &args)?), after: vec![] }])
        })?;

        let build = Build { texts: &texts, bound: &bound, slots, fp8_slots, single, layout: &layout };
        let mut layer_dags = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            check_stop()?;
            let paged = match (&row_kernels, &row_slots, layout.attn) {
                (Some(rk), Some(rs), LaneAttn::Paged { chunks }) => Some((rk, rs, chunks)),
                _ => None,
            };
            let dags = match paged {
                None => LayerDags::Whole(
                    session
                        .prepare_tiled_windows_reusing(&[], |b| build.whole(b, l))
                        .map_err(|e| format!("batch layer {l} prep: {e}{}", pool_note(&session)))?,
                ),
                Some((rk, rs, _)) if !is_full_layer(l) => {
                    let groups: Vec<_> = groups_of(lanes, LANES_PER_RING_PROGRAM).collect();
                    let mut programs = Vec::with_capacity(groups.len());
                    for gi in 0..groups.len() {
                        programs.push(
                            session
                                .prepare_tiled_windows_reusing(&rs.reuse(), |b| build.ring(b, rk, rs, l, gi, &groups))
                                .map_err(|e| format!("batch layer {l} ring program {gi} prep: {e}{}", pool_note(&session)))?,
                        );
                    }
                    LayerDags::Ring(programs)
                }
                Some((rk, rs, chunks)) => {
                    let pre = session
                        .prepare_tiled_windows_reusing(&[], |b| {
                            let mut nodes = Vec::with_capacity(4 + lanes as usize);
                            build.paged_pre(b, &mut nodes, l)?;
                            Ok(nodes)
                        })
                        .map_err(|e| format!("batch layer {l} pre-attention prep: {e}{}", pool_note(&session)))?;
                    let mut per_chunk = Vec::with_capacity(chunks as usize);
                    for c in 0..chunks {
                        let mut groups = Vec::new();
                        for group in lane_groups(lanes) {
                            groups.push(
                                session
                                    .prepare_tiled_windows_reusing(&rs.reuse(), |b| build.paged_chunk(b, rk, rs, l, c, group))
                                    .map_err(|e| format!("batch layer {l} chunk {c} prep: {e}{}", pool_note(&session)))?,
                            );
                        }
                        per_chunk.push(groups);
                    }
                    let post = session
                        .prepare_tiled_windows_reusing(&[], |b| build.paged_post(b, rk, l))
                        .map_err(|e| format!("batch layer {l} post-attention prep: {e}{}", pool_note(&session)))?;
                    LayerDags::Paged { pre, chunks: per_chunk, post }
                }
            };
            layer_dags.push(dags);
        }

        let readout_dag = session.prepare_tiled_windows_reusing(&[], |b| {
            let n_fn = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[2],
                    &checked_args(texts.programs[slots[2]], &[layout.final_residual(), layout.final_norm, layout.nrm_a])?,
                )?),
                after: vec![],
            };
            let n_lm = Node {
                op: dense_nk_op(false, lanes, HIDDEN, VOCAB_PAD, layout.nrm_a, layout.lm_head, layout.logits_raw)?,
                after: vec![0],
            };
            let n_cap = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[10],
                    &checked_args(texts.programs[slots[10]], &[layout.logits_raw, layout.logits_out])?,
                )?),
                after: vec![1],
            };
            let n_arg = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[11],
                    &checked_args(texts.programs[slots[11]], &[layout.logits_out, layout.argmax_out])?,
                )?),
                after: vec![2],
            };
            Ok(vec![n_fn, n_lm, n_cap, n_arg])
        }).map_err(|e| format!("batch readout prep: {e}{}", pool_note(&session)))?;

        // A paged engine reads prompts with the one-lane prompt programs on the staging caches.
        let prompts = match (&layout.model, single, &row_kernels) {
            (Some(model), Some(single), Some(rk)) => {
                let dags = prepare_prefill_dags(&mut session, &bound, rk, single, &texts, model)
                    .map_err(|e| format!("batch prompt programs prep: {e}{}", pool_note(&session)))?;
                let LaneAttn::Paged { chunks } = layout.attn else {
                    return Err("prompt programs on a single-shot layout".into());
                };
                let (mut save, mut load) = (Vec::new(), Vec::new());
                for lane in 0..lanes {
                    let rings = layout.stage_pairs(lane, None)?;
                    let per_chunk = (0..chunks)
                        .map(|c| layout.stage_pairs(lane, Some(c)))
                        .collect::<Result<Vec<_>>>()?;
                    for (way, is_save) in [(&mut save, true), (&mut load, false)] {
                        way.push(StageCopies {
                            rings: stage_programs(&mut session, &rings, is_save)?,
                            chunks: per_chunk
                                .iter()
                                .map(|pairs| stage_programs(&mut session, pairs, is_save))
                                .collect::<Result<Vec<_>>>()?,
                        });
                    }
                }
                Some(LanePrompts { dags, save, load, staging: Staging::default() })
            }
            _ => None,
        };

        let fp = session.command_footprint();
        eprintln!(
            "[mg-batch] 52-layer DAGs ready (cmd_pages={}, free_pages={}, kernels={})",
            fp.command_pages,
            session.free_command_pages(),
            fp.kernel_windows
        );

        // Upload weights: a paged layout's are its one-lane layout's, as one lane uploads them.
        let t_up = Instant::now();
        let store = SafetensorsStore::open(model_dir)?;
        if let Some(model) = &layout.model {
            upload_all_weights(&mut session, hbm, model, &store, &spec, fp8, &owner.live)?;
        } else {
            let mut uploaded = owner.live.weight_upload();
            let p = &spec.text_prefix;
            let base = layout.base;
            let h = u64::from(HIDDEN);
            let v = VOCAB as u64;

            upload_padded_vocab(&mut session, hbm, base, layout.embed_tokens, require_bf16(&store, &format!("{p}embed_tokens.weight"), &[v, h])?)?;
            upload_padded_vocab(&mut session, hbm, base, layout.lm_head, require_bf16(&store, "lm_head.weight", &[v, h])?)?;
            upload_chunked(&mut session, hbm, base, layout.final_norm, require_bf16(&store, &format!("{p}norm.weight"), &[h])?)?;
            let (cos_b, sin_b) = build_rope_tables_len(max_ctx);
            upload_chunked(&mut session, hbm, base, layout.rope_cos, &cos_b)?;
            upload_chunked(&mut session, hbm, base, layout.rope_sin, &sin_b)?;
            uploaded.completed((v * h * 4 + h * 2) as usize);
            for l in 0..N_LAYERS {
                owner.lease.before_program()?;
                let lp = format!("{p}layers.{l}.");
                let ls = &layout.layers[l];
                let scales = match (fp8, ls.scale) {
                    (Some(files), Some(scale)) => Some((files, scale)),
                    (None, None) => None,
                    _ => return Err("batch precision and scale layout disagree".into()),
                };
                super::runtime::upload_layer(&mut session, hbm, base, &store, l, &lp, ls, scales, false)?;
                for span in [ls.in_norm, ls.post_attn_norm, ls.pre_ff_norm, ls.post_ff_norm,
                             ls.q_proj, ls.kv_proj, ls.gate_proj, ls.o_proj, ls.mlp_gate, ls.mlp_up, ls.mlp_down] {
                    uploaded.completed(span.bytes() as usize);
                }
            }
        }
        eprintln!("[mg-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());

        owner.live.set_phase("idle", "ready");
        Ok(Self {
            session,
            owner,
            hbm,
            layout,
            embed_dag,
            layer_dags,
            readout_dag,
            eos_ids,
            prompts,
        })
    }

    pub fn step_batch(&mut self, tok_ids: &[u32], cursors: &[i32], need_logits: bool) -> Result<()> {
        self.step_parked(tok_ids, cursors, &[], need_logits)
    }

    /// One step of the lanes with a cursor; a lane at `-1` is parked at `parked[lane]` (0 when
    /// absent): see [`lane_lines`].
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        self.owner.lease.before_program()?;
        let b = self.layout.lanes as usize;
        if tok_ids.len() != b || cursors.len() != b {
            return Err("batch tok_ids/cursors length mismatch".into());
        }
        if parked.iter().any(|&p| p >= self.layout.max_ctx) {
            return Err("a parked lane line outside the lane".into());
        }
        let mut id_bytes = vec![0u8; b * 4];
        let mut cur_bytes = vec![0u8; b * 4];
        for i in 0..b {
            id_bytes[i * 4..(i + 1) * 4].copy_from_slice(&(tok_ids[i] as i32).to_le_bytes());
            cur_bytes[i * 4..(i + 1) * 4].copy_from_slice(&cursors[i].to_le_bytes());
        }
        let chunks = match self.layout.paged() {
            Some(pg) => Some((step_chunks(cursors, self.layout.max_ctx, pg.chunks)?, pg.lane_lines)),
            None => None,
        };
        self.session.upload_range(self.hbm, self.layout.offset(self.layout.tok_ids), &id_bytes)?;
        self.session.upload_range(self.hbm, self.layout.offset(self.layout.cursors), &cur_bytes)?;
        if let Some((_, lines)) = chunks {
            self.session.upload_range(self.hbm, self.layout.offset(lines), &lane_lines(cursors, parked))?;
        }
        self.session.run_streamed(&self.embed_dag)?;
        for dags in &self.layer_dags {
            match dags {
                LayerDags::Whole(dag) => {
                    self.session.run_streamed(dag)?;
                }
                LayerDags::Ring(programs) => {
                    for dag in programs {
                        self.session.run_streamed(dag)?;
                    }
                }
                LayerDags::Paged { pre, chunks: programs, post } => {
                    let run = chunks.map_or(0, |(n, _)| n) as usize;
                    self.session.run_streamed(pre)?;
                    for group in &programs[..run] {
                        for dag in group {
                            self.session.run_streamed(dag)?;
                        }
                    }
                    self.session.run_streamed(post)?;
                }
            }
        }
        if need_logits {
            self.session.run_streamed(&self.readout_dag)?;
        }
        Ok(())
    }

    pub fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        self.session.audit_sobs()?;
        let b = self.layout.lanes as usize;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.argmax_out),
            (b * 4) as u64,
        )?;
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            out.push(i32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]) as u32);
        }
        Ok(out)
    }

    pub fn sample_batch(
        &mut self,
        lanes_to_sample: &[(usize, u64)],
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Vec<(usize, u32)>> {
        let specs: Vec<_> = lanes_to_sample.iter().map(|&(lane, seed)| {
            LaneSampleSpec { lane, temperature, top_k, top_p, seed }
        }).collect();
        self.sample_batch_per_lane(&specs)
    }

    pub fn close(mut self) -> Result<()> {
        let _ = self.session.release(self.embed_dag);
        for d in self.layer_dags.drain(..) {
            match d {
                LayerDags::Whole(d) => {
                    let _ = self.session.release(d);
                }
                LayerDags::Ring(programs) => {
                    for d in programs {
                        let _ = self.session.release(d);
                    }
                }
                LayerDags::Paged { pre, chunks, post } => {
                    for d in std::iter::once(pre).chain(chunks.into_iter().flatten()).chain([post]) {
                        let _ = self.session.release(d);
                    }
                }
            }
        }
        let _ = self.session.release(self.readout_dag);
        if let Some(p) = self.prompts.take() {
            p.dags.release(&mut self.session);
            for c in p.save.into_iter().chain(p.load) {
                c.release(&mut self.session);
            }
        }
        self.session.close()?;
        Ok(())
    }

    /// Does this engine read prompts in tiles (a paged layout)?
    fn tiles_prompts(&self) -> bool {
        self.prompts.is_some()
    }

    /// One 512-row tile of lane `lane`'s prompt at row `base`: `rows` are its prompt rows from
    /// `base` on (the first 512, the rest of the tile padded). The staging caches first take the
    /// lane's rows `0..base`, saving another lane's rows to that lane.
    fn prompt_tile(&mut self, lane: usize, rows: &[u32], base: usize) -> Result<()> {
        let p = self.prompts.as_mut().ok_or("a single-shot engine reads no tile")?;
        let moves = p.staging.stage(lane, base)?;
        let mut programs: Vec<&PreparedDag> = Vec::new();
        if let Some((held, r)) = moves.save {
            programs.extend(p.save[held].programs(r));
        }
        if let Some((l, r)) = moves.load {
            programs.extend(p.load[l].programs(r));
        }
        if !programs.is_empty() {
            self.session.run_sequence(&programs)?;
        }
        let model = self.layout.model.as_ref().ok_or("a single-shot layout reads no tile")?;
        let mut tokens = [0u32; PREFILL_ROWS as usize];
        let n = rows.len().min(PREFILL_ROWS as usize);
        tokens[..n].copy_from_slice(&rows[..n]);
        run_prefill_tile(&mut self.session, self.hbm, model, &p.dags, &tokens, base as u32, &[])?;
        p.staging.read(lane, base + n)?;
        Ok(())
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: copy them into its own caches.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        let p = self.prompts.as_mut().ok_or("a single-shot engine stages no lane")?;
        let (lane, rows) = p.staging.done(lane, rows)?;
        let programs = p.save[lane].programs(rows);
        self.session.run_sequence(&programs)?;
        Ok(())
    }

    /// Lane `lane`'s prompt was cancelled: the staging caches hold nothing to keep.
    fn prompt_dropped(&mut self, lane: usize) {
        if let Some(p) = self.prompts.as_mut() {
            p.staging.dropped(lane);
        }
    }
}

pub use crate::engine::direct_sampling::SampleSpec as LaneSampleSpec;

pub fn serving_bytes_batch(lanes: u32, max_ctx: u32) -> std::result::Result<u64, String> {
    serving_bytes_batch_mode(lanes, max_ctx, false)
}

pub fn serving_bytes_batch_mode(
    lanes: u32,
    max_ctx: u32,
    fp8: bool,
) -> std::result::Result<u64, String> {
    let req = BatchLayout::required_hbm_bytes_mode(lanes, max_ctx, fp8).map_err(|e| e.to_string())?;
    crate::engine::direct_owner::stock_total(req)
}

#[allow(dead_code)]
pub(crate) fn plan_report_batch(
    lanes: u32,
    max_ctx: u32,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    plan_report_batch_mode(lanes, max_ctx, false)
}

pub(crate) fn plan_report_batch_mode(
    lanes: u32,
    max_ctx: u32,
    fp8: bool,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    let req = BatchLayout::required_hbm_bytes_mode(lanes, max_ctx, fp8).map_err(|e| e.to_string())?;
    let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, max_ctx, fp8)
        .map_err(|e| e.to_string())?;
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        match (fp8, layout.model.is_some()) {
            (true, false) => "fp8 dense projections, bf16 embeddings / lm_head / norms",
            (false, false) => "bf16 weights",
            (true, true) => "fp8 dense projections, bf16 embeddings / lm_head / norms, RoPE tables",
            (false, true) => "bf16 weights, RoPE tables",
        },
        layout.weight_bytes,
    );
    let (kv_what, scratch_what) = match layout.attn {
        LaneAttn::Single => ("batched kv caches", "batched activations"),
        LaneAttn::Paged { .. } => (
            "batched kv caches (full layers paged in 16,384-key chunks per lane)",
            "batched activations and paged attention partials",
        ),
    };
    mem_report.add(crate::verified::HbmCat::CatKv, "kv-batch", kv_what, layout.kv_bytes);
    mem_report.add(crate::verified::HbmCat::CatScratch, "direct-batch-scratch", scratch_what, layout.scratch_bytes);
    if layout.model.is_some() {
        mem_report.add(
            crate::verified::HbmCat::CatKv,
            "kv-prompt-staging",
            "one lane's caches, which the 512-row prompt tiles read and write",
            layout.staging_bytes,
        );
        mem_report.add(
            crate::verified::HbmCat::CatScratch,
            "prompt-scratch",
            "the one-lane prompt and step scratch the prompt tiles run on",
            layout.prefill_bytes,
        );
    }
    let accounted = mem_report.total_bytes();
    if layout.total_bytes > accounted {
        mem_report.add(crate::verified::HbmCat::CatOther, "layout", "alignment pad", layout.total_bytes - accounted);
    }
    crate::engine::direct_owner::stock_report(mem_report, req)
}

impl BatchEngine {
    pub fn sample_batch_per_lane(&mut self, specs: &[LaneSampleSpec]) -> Result<Vec<(usize, u32)>> {
        self.draw_rows(specs)
    }

    fn draw_rows(&mut self, specs: &[impl crate::engine::direct_sampling::Row]) -> Result<Vec<(usize, u32)>> {
        let raw = self.logit_rows()?;
        Ok(crate::engine::direct_sampling::sample(&raw, VOCAB_PAD as usize, VOCAB, specs)?)
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        self.session.audit_sobs()?;
        Ok(self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.logits_out),
            u64::from(self.layout.lanes) * u64::from(VOCAB_PAD) * 2,
        )?)
    }

    pub fn hbm_ledger(&self) -> [u64; 5] {
        self.owner.ledger
    }
}

pub use crate::engine::direct_batch_worker::{
    BatchLaneAdmit as DirectLaneAdmit, BatchLaneStepResult as DirectLaneStepResult,
};

type ServerLane = crate::engine::direct_batch_pick::Lane<u32>;

/// Rows of a lane's prompt the tiled prompt programs read: all but the last, which the batched
/// step reads (so its pick is an ordinary one). The tiles start at row 0, every 512 rows: they
/// depend on the prompt's length only, never on the other lanes.
// TODO(rusty-bends-overhaul): tiled_rows(len) < len, and a tile at base b < tiled_rows(len) is a
// multiple of 512 with b + 512 <= the lane's context whenever len < that context (a multiple of 512).
fn tiled_rows(prompt_len: usize) -> usize {
    prompt_len.saturating_sub(1)
}

/// Tiles left of a prompt with `rows` tiled rows of which `done` are read.
fn tiles_left(rows: usize, done: usize) -> u64 {
    rows.saturating_sub(done).div_ceil(PREFILL_ROWS as usize) as u64
}

/// A lane whose prompt the tiled prompt programs read: rows `0..done` of its `rows` are read.
struct Prefilling {
    lane: ServerLane,
    rows: usize,
    done: usize,
}

/// The lanes of a paged engine: whose prompts are read, and the shared slice schedule that gives
/// the card to one prompt tile or one step of the decoding lanes at a time.
struct Tiles {
    drv: SliceDriver,
    table: LaneTable,
    pre: Vec<Option<Prefilling>>,
}

impl Tiles {
    fn new(lanes: usize) -> Self {
        Self { drv: SliceDriver::new(lanes), table: LaneTable::new(lanes), pre: (0..lanes).map(|_| None).collect() }
    }

    /// Where each lane's step row goes when it does not decode: a prompt's next row.
    fn parked(&self) -> Vec<u32> {
        self.pre.iter().map(|p| p.as_ref().map_or(0, |p| p.done as u32)).collect()
    }
}

/// What the lane loop asks of a batched engine: the card's [`BatchEngine`], or a host model in
/// tests.
trait LaneEngine {
    fn lanes(&self) -> usize;
    fn max_ctx(&self) -> usize;
    fn eos_ids(&self) -> &[u32];
    fn fp8(&self) -> bool;
    /// Does this engine read prompts in tiles (a paged layout)?
    fn tiles_prompts(&self) -> bool;
    fn prompt_tile(&mut self, lane: usize, rows: &[u32], base: usize) -> Result<()>;
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()>;
    fn prompt_dropped(&mut self, lane: usize);
    /// One batched step: lane `b` reads `tok_ids[b]` at row `cursors[b]` (`-1`: the lane writes
    /// its row at `parked[b]` and its output is ignored).
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()>;
    fn argmax_batch(&mut self) -> Result<Vec<u32>>;
    fn logit_rows(&mut self) -> Result<Vec<u8>>;
    /// Progress reports (the live record of each lane).
    fn lane_admitted(&mut self, lane: usize, prompt_len: usize);
    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: std::time::Duration);
    fn lane_retired(&mut self, lane: usize);
    fn lanes_stepped(&mut self);
    fn lanes_cleared(&mut self);
}

impl LaneEngine for BatchEngine {
    fn lanes(&self) -> usize {
        self.layout.lanes as usize
    }
    fn max_ctx(&self) -> usize {
        self.layout.max_ctx as usize
    }
    fn eos_ids(&self) -> &[u32] {
        &self.eos_ids
    }
    fn fp8(&self) -> bool {
        self.layout.fp8.is_some()
    }
    fn tiles_prompts(&self) -> bool {
        BatchEngine::tiles_prompts(self)
    }
    fn prompt_tile(&mut self, lane: usize, rows: &[u32], base: usize) -> Result<()> {
        BatchEngine::prompt_tile(self, lane, rows, base)
    }
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        BatchEngine::prompt_done(self, lane, rows)
    }
    fn prompt_dropped(&mut self, lane: usize) {
        BatchEngine::prompt_dropped(self, lane);
    }
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        BatchEngine::step_parked(self, tok_ids, cursors, parked, need_logits)
    }
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        BatchEngine::argmax_batch(self)
    }
    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        BatchEngine::logit_rows(self)
    }
    fn lane_admitted(&mut self, lane: usize, prompt_len: usize) {
        self.owner.admit(lane, prompt_len);
    }
    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: std::time::Duration) {
        self.owner.advanced(lane, pos, elapsed);
    }
    fn lane_retired(&mut self, lane: usize) {
        self.owner.retire(lane);
    }
    fn lanes_stepped(&mut self) {
        self.owner.completed();
    }
    fn lanes_cleared(&mut self) {
        self.owner.clear();
    }
}

/// The card side of the slice driver: the engine and the lane states.
struct LaneCard<'a, E> {
    engine: &'a mut E,
    table: &'a mut LaneTable,
}

impl<E: LaneEngine> SlicedLanes for LaneCard<'_, E> {
    type Pre = Prefilling;
    type Ready = ();
    type Run = ServerLane;

    fn lane_table(&self) -> &LaneTable {
        self.table
    }

    fn lane_table_mut(&mut self) -> &mut LaneTable {
        self.table
    }

    fn tiles_left(pre: &Prefilling) -> u64 {
        tiles_left(pre.rows, pre.done)
    }

    fn prefill_slice(&mut self, lane: usize, pre: &mut Prefilling) -> std::result::Result<Slice<()>, String> {
        let base = pre.done;
        let rows = &pre.lane.prompt[base..pre.rows];
        self.engine.prompt_tile(lane, rows, base).map_err(|e| format!("lane {lane} prompt tile at {base}: {e}"))?;
        pre.done = (base + PREFILL_ROWS as usize).min(pre.rows);
        self.engine.lane_advanced(lane, pre.done, pre.lane.started.elapsed());
        if pre.done < pre.rows {
            return Ok(Slice::More);
        }
        self.engine.prompt_done(lane, pre.rows).map_err(|e| format!("lane {lane} prompt copy: {e}"))?;
        Ok(Slice::Ready(()))
    }

    fn finish_prefill(&mut self, _lane: usize, pre: Prefilling, (): ()) -> std::result::Result<Option<ServerLane>, String> {
        let mut run = pre.lane;
        run.pos = pre.rows;
        Ok(Some(run))
    }

    fn fail_prefill(&mut self, _lane: usize, _pre: Prefilling, err: String) -> std::result::Result<Option<ServerLane>, String> {
        // (a failed prompt program leaves the card in no known state: the session ends)
        Err(err)
    }

    fn drain_prefill(&mut self) -> std::result::Result<(), String> {
        // (every tile runs to completion inside its slice)
        Ok(())
    }

    fn run_done(_run: &ServerLane) -> bool {
        false
    }
}

/// The lane loop of one batched engine, shared by the server and `--mg-direct-batch`: requests
/// enter free lanes; a single-shot engine feeds each prompt one row per step, a paged engine
/// reads it in tiles between the decoding lanes' steps.
struct LaneLoop {
    slots: Vec<Option<ServerLane>>,
    tiles: Option<Tiles>,
    eos_ids: Vec<u32>,
    method: &'static str,
    /// Batched steps run and prompt tiles read.
    steps: u64,
    tiles_read: u64,
}

impl LaneLoop {
    fn new(engine: &impl LaneEngine) -> Self {
        let b = engine.lanes();
        Self {
            slots: (0..b).map(|_| None).collect(),
            tiles: engine.tiles_prompts().then(|| Tiles::new(b)),
            eos_ids: engine.eos_ids().to_vec(),
            method: if engine.fp8() { "direct-batch-fp8" } else { "direct-batch" },
            steps: 0,
            tiles_read: 0,
        }
    }

    fn clear(&mut self, engine: &mut impl LaneEngine) {
        engine.lanes_cleared();
        for s in &mut self.slots {
            *s = None;
        }
        if let Some(t) = &mut self.tiles {
            for lane in 0..t.pre.len() {
                if t.pre[lane].take().is_some() {
                    engine.prompt_dropped(lane);
                }
            }
            *t = Tiles::new(self.slots.len());
        }
    }

    /// Lanes that hold a request.
    #[cfg(test)]
    fn busy(&self) -> usize {
        let pre = self.tiles.as_ref().map_or(0, |t| t.pre.iter().flatten().count());
        self.slots.iter().flatten().count() + pre
    }

    // TODO(rusty-bends-overhaul): a lane holds at most one request, decoding (in `slots`) or
    // having its prompt read (in `tiles.pre`), and the lane table agrees with which.
    fn step<E: LaneEngine>(
        &mut self,
        engine: &mut E,
        admits: Vec<DirectLaneAdmit>,
        cancels: &[usize],
        mut host: crate::engine::direct_batch_pick::HostRows<'_>,
    ) -> Result<DirectLaneStepResult> {
        let method = self.method;
        let b = self.slots.len();
        let max_ctx = engine.max_ctx();
        let mut dones = Vec::new();
        let lanes_err = |e: crate::core::lanes::LaneError| format!("lanes: {e}");

        for &lane in cancels {
            if let Some(st) = self.slots.get_mut(lane).and_then(|s| s.take()) {
                engine.lane_retired(lane);
                if let Some(t) = &mut self.tiles {
                    t.table.finish(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                }
                dones.push((lane, st.finish(method, false, true)));
            } else if let Some(t) = &mut self.tiles {
                if let Some(p) = t.pre.get_mut(lane).and_then(Option::take) {
                    // (every tile ran to completion: nothing of it is in flight)
                    t.drv.settle(&mut LaneCard { engine, table: &mut t.table }, None, &t.pre)?;
                    engine.prompt_dropped(lane);
                    engine.lane_retired(lane);
                    t.table.fail(lane).map_err(lanes_err)?;
                    t.table.release(lane).map_err(lanes_err)?;
                    dones.push((lane, p.lane.finish(method, false, true)));
                }
            }
        }
        for admit in admits {
            if admit.lane >= b || self.slots[admit.lane].is_some()
                || self.tiles.as_ref().is_some_and(|t| t.pre[admit.lane].is_some())
            {
                return Err(format!("batched admission to busy or missing lane {}", admit.lane).into());
            }
            engine.lane_admitted(admit.lane, admit.prompt.len());
            let prompt: Vec<u32> = admit.prompt.into_iter().map(|t| t as u32).collect();
            let st = ServerLane::new(prompt, admit.params, ());
            match &mut self.tiles {
                None => self.slots[admit.lane] = Some(st),
                Some(t) => {
                    t.drv.settle(&mut LaneCard { engine, table: &mut t.table }, None, &t.pre)?;
                    t.table.admit(admit.lane, false).map_err(lanes_err)?;
                    let rows = tiled_rows(st.prompt.len());
                    if rows == 0 {
                        t.table.prefilled(admit.lane).map_err(lanes_err)?;
                        self.slots[admit.lane] = Some(st);
                    } else {
                        t.pre[admit.lane] = Some(Prefilling { lane: st, rows, done: 0 });
                        t.drv.admitted(admit.lane);
                    }
                }
            }
        }

        // A paged engine gives this call to one prompt tile or to one step of the decoding lanes.
        let mut parked = Vec::new();
        if let Some(t) = &mut self.tiles {
            let decoding = self.slots.iter().any(Option::is_some);
            let mut card = LaneCard { engine, table: &mut t.table };
            match t.drv.turn(&mut card, &t.pre, decoding, false)? {
                Turn::Idle => {
                    engine.lanes_stepped();
                    return Ok(DirectLaneStepResult { tokens: Vec::new(), dones });
                }
                Turn::Prefill(lane) => {
                    t.drv.prefill(&mut card, &mut self.slots, &mut t.pre, lane)?;
                    self.tiles_read += 1;
                    engine.lanes_stepped();
                    return Ok(DirectLaneStepResult { tokens: Vec::new(), dones });
                }
                Turn::Decode => parked = t.parked(),
            }
        }
        let t_step = Instant::now();

        let mut tok_ids = vec![0u32; b];
        let mut cursors = vec![-1i32; b];
        let mut picks = crate::engine::direct_batch_pick::Picks::default();
        let mut producing_lanes = Vec::new();

        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(st) = slot {
                cursors[i] = st.pos as i32;
                st.launches += 1;
                if st.pos < st.prompt.len() {
                    tok_ids[i] = st.prompt[st.pos];
                    if st.pos + 1 == st.prompt.len() {
                        producing_lanes.push(i);
                    }
                } else {
                    tok_ids[i] = *st.generated.last().unwrap() as u32;
                    producing_lanes.push(i);
                }
            }
        }

        if producing_lanes.is_empty() && cursors.iter().all(|&c| c < 0) {
            engine.lanes_stepped();
            return Ok(DirectLaneStepResult {
                tokens: Vec::new(),
                dones,
            });
        }

        for i in producing_lanes {
            let st = self.slots[i].as_ref().unwrap();
            picks.add(i, st, st.pos, &host)?;
        }

        let need_logits = !picks.greedy.is_empty() || picks.needs_rows();
        engine.step_parked(&tok_ids, &cursors, &parked, need_logits)?;
        self.steps += 1;
        let mut picked = vec![0i32; b];
        if !picks.greedy.is_empty() {
            let argmax = engine.argmax_batch()?;
            for &i in &picks.greedy {
                picked[i] = argmax[i] as i32;
            }
        }
        let mut ended = Vec::new();
        if picks.needs_rows() {
            let raw = engine.logit_rows()?;
            let stride = VOCAB_PAD as usize;
            for lane in picks.resolve(&raw, stride, VOCAB, &mut host, &mut picked)? {
                let st = self.slots[lane].take().ok_or("inactive host lane")?;
                engine.lane_retired(lane);
                ended.push(lane);
                dones.push((lane, st.finish(method, false, true)));
            }
        }

        let now = Instant::now();
        let mut tokens = Vec::new();
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let mut finished: Option<(bool, bool)> = None;
            if let Some(st) = slot {
                let produced = st.pos + 1 >= st.prompt.len();
                st.pos += 1;
                engine.lane_advanced(i, st.pos, now.duration_since(st.started));
                if produced {
                    let gen_idx = st.generated.len();
                    let tok = if let Some(forced) = st.params.force_tokens.as_ref().and_then(|f| f.get(gen_idx)) {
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
                engine.lane_retired(i);
                ended.push(i);
                dones.push((i, st.finish(method, eos, cancelled)));
            }
        }
        if let Some(t) = &mut self.tiles {
            t.drv.step_ended(t_step);
            for lane in ended {
                t.table.finish(lane).map_err(lanes_err)?;
                t.table.release(lane).map_err(lanes_err)?;
            }
        }

        engine.lanes_stepped();
        Ok(DirectLaneStepResult { tokens, dones })
    }
}

pub struct BatchLaneServer {
    engine: BatchEngine,
    lanes: LaneLoop,
    ledger: [u64; 5],
}

impl BatchLaneServer {
    pub fn load(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
    ) -> std::result::Result<Self, String> {
        Self::load_with_parent(cfg, h6, lanes, None)
    }

    pub(crate) fn load_with_parent(
        cfg: &crate::engine::EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> std::result::Result<Self, String> {
        let mut check_cfg = cfg.clone();
        check_cfg.lanes = u64::from(lanes);
        let spec = super::descriptor(&check_cfg)?;
        let fp8 = load_fp8_files(&check_cfg, &spec)?;
        let kernels_dir = kernels_dir(&cfg.kernels_dir);
        let engine = BatchEngine::open_with_parent(
            &cfg.model_dir,
            &kernels_dir,
            h6,
            lanes,
            cfg.max_ctx as u32,
            fp8.as_ref(),
            parent,
        )
        .map_err(|e| e.to_string())?;
        let ledger = engine.hbm_ledger();
        let lanes = LaneLoop::new(&engine);
        Ok(Self { engine, lanes, ledger })
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    pub fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    pub fn step_lanes(
        &mut self,
        admits: Vec<DirectLaneAdmit>,
        cancels: &[usize],
    ) -> Result<DirectLaneStepResult> {
        self.step_with_host(admits, cancels, Default::default())
    }

    pub(crate) fn step_with_host(
        &mut self,
        admits: Vec<DirectLaneAdmit>,
        cancels: &[usize],
        host: crate::engine::direct_batch_pick::HostRows<'_>,
    ) -> Result<DirectLaneStepResult> {
        self.lanes.step(&mut self.engine, admits, cancels, host)
    }

    pub fn close(self) -> Result<()> {
        self.engine.close()
    }
}

#[derive(Clone)]
pub struct BatchPrompt {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub max_new: usize,
}

impl BatchPrompt {
    // TODO(rusty-bends-overhaul): every admitted ID names a real embedding,
    // and the prompt leaves room for the first generated token.
    fn validate(&self, max_ctx: usize) -> Result<()> {
        if self.max_new == 0
            || self.prompt_ids.is_empty()
            || self.prompt_ids.len() >= max_ctx
            || self.prompt_ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err("invalid Muse Glimmer batch prompt length, token ID or reply limit".into());
        }
        Ok(())
    }
}

pub struct BatchResult {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub stopped_by_eos: bool,
}

pub struct BatchStats {
    pub completed: usize,
    pub total_prompt_tokens: u64,
    pub total_gen_tokens: u64,
    /// Batched decode steps.
    pub steps: u64,
    /// Prompt tiles read between them (a paged engine).
    pub prompt_tiles: u64,
    pub wall_ms: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn run_continuous_batch(
    engine: &mut BatchEngine,
    prompts: Vec<BatchPrompt>,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    stop_on_eos: bool,
    on_done: impl FnMut(&BatchResult) -> Result<()>,
) -> Result<BatchStats> {
    let params = crate::engine::GenParams {
        temperature, top_k: top_k as u64, top_p, min_p: 0., seed, stop_on_eos,
        ..Default::default()
    };
    run_with_params(engine, prompts, &params, on_done)
}

fn run_with_params<E: LaneEngine>(
    engine: &mut E,
    prompts: Vec<BatchPrompt>,
    params: &crate::engine::GenParams,
    mut on_done: impl FnMut(&BatchResult) -> Result<()>,
) -> Result<BatchStats> {
    let b = engine.lanes();
    let max_ctx = engine.max_ctx();
    let mut lanes = LaneLoop::new(engine);
    let mut queue = prompts
        .into_iter()
        .enumerate()
        .filter(|(_, p)| !p.prompt_ids.is_empty() && p.prompt_ids.len() < max_ctx);
    // (the ID and prompt of the request each lane holds)
    let mut held: Vec<Option<(String, Vec<u32>)>> = (0..b).map(|_| None).collect();
    let mut completed = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_gen_tokens = 0u64;
    let t0 = Instant::now();

    loop {
        if crate::signals::term_requested() {
            lanes.clear(engine);
            return Err("stop requested during Direct batch".into());
        }
        let mut admits = Vec::new();
        for (lane, h) in held.iter_mut().enumerate() {
            if h.is_none() {
                if let Some((req_idx, prompt)) = queue.next() {
                    admits.push(DirectLaneAdmit {
                        lane,
                        prompt: prompt.prompt_ids.iter().map(|&t| t as i32).collect(),
                        // JSONL streams follow input order even when a lane is reused.
                        params: crate::engine::GenParams {
                            seed: params.seed ^ ((req_idx as u64) << 16),
                            max_new: prompt.max_new as u64,
                            ..params.clone()
                        },
                    });
                    *h = Some((prompt.id, prompt.prompt_ids));
                }
            }
        }
        if held.iter().all(Option::is_none) {
            break;
        }
        let step = lanes.step(engine, admits, &[], Default::default())?;
        for (lane, report) in step.dones {
            let (id, prompt_ids) = held[lane].take().ok_or("a finished lane held no request")?;
            total_prompt_tokens += prompt_ids.len() as u64;
            total_gen_tokens += report.generated_tokens.len() as u64;
            completed += 1;
            on_done(&BatchResult {
                id,
                prompt_ids,
                generated_ids: report.generated_tokens.iter().map(|&t| t as u32).collect(),
                stopped_by_eos: report.stopped_by_eos,
            })?;
        }
    }

    Ok(BatchStats {
        completed,
        total_prompt_tokens,
        total_gen_tokens,
        steps: lanes.steps,
        prompt_tiles: lanes.tiles_read,
        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn parse_ids_file(path: &Path) -> Result<Vec<u32>> {
    let txt = std::fs::read_to_string(path)?;
    let mut ids = Vec::new();
    for tok in txt.split(|c: char| c == ',' || c.is_whitespace()) {
        let s = tok.trim();
        if !s.is_empty() {
            ids.push(s.parse::<u32>()?);
        }
    }
    Ok(ids)
}


/// CLI entrypoint for `gaudium --mg-direct-batch ...` (zero Synapse).
pub fn run_cli(args: &[String]) -> Result<()> {
    let mut df_args = crate::dfusion::Arguments::default();
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: PathBuf = kernels_dir("".as_ref());
    let mut h6_path: Option<PathBuf> = None;
    let mut lanes: u32 = 32;
    let mut max_ctx: u32 = 4096;
    let mut max_new: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 1.0;
    let mut top_k: usize = 0;
    let mut seed: u64 = 42;
    let mut stop_on_eos = true;
    let mut prompts_jsonl: Option<PathBuf> = None;
    let mut prompt_ids_file: Option<PathBuf> = None;
    let mut repeat_prompts: usize = 0;
    let mut out_jsonl: Option<PathBuf> = None;
    let mut precision = WeightPrecision::Auto;
    let mut fp8_act: Option<PathBuf> = None;
    let mut fp8_cache: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let next = |i: &mut usize, flag: &str| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}").into())
        };
        match args[i].as_str() {
            "--model" => model_dir = Some(PathBuf::from(next(&mut i, "--model")?)),
            "--kernels" => kernels_dir = PathBuf::from(next(&mut i, "--kernels")?),
            "--h6" | "--mg-direct" => h6_path = Some(PathBuf::from(next(&mut i, "--h6")?)),
            "--lanes" => lanes = next(&mut i, "--lanes")?.parse()?,
            "--max-ctx" => max_ctx = next(&mut i, "--max-ctx")?.parse()?,
            "--max-new" => max_new = next(&mut i, "--max-new")?.parse()?,
            "--temperature" => temperature = next(&mut i, "--temperature")?.parse()?,
            "--top-p" => top_p = next(&mut i, "--top-p")?.parse()?,
            "--top-k" => top_k = next(&mut i, "--top-k")?.parse()?,
            "--seed" => seed = next(&mut i, "--seed")?.parse()?,
            "--no-eos" => stop_on_eos = false,
            "--prompts-jsonl" => prompts_jsonl = Some(PathBuf::from(next(&mut i, "--prompts-jsonl")?)),
            "--prompt-ids-file" => prompt_ids_file = Some(PathBuf::from(next(&mut i, "--prompt-ids-file")?)),
            "--repeat-prompts" => repeat_prompts = next(&mut i, "--repeat-prompts")?.parse()?,
            "--out-jsonl" => out_jsonl = Some(PathBuf::from(next(&mut i, "--out-jsonl")?)),
            "--precision" => {
                let v = next(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&v)
                    .ok_or_else(|| format!("unknown --precision value: {v}"))?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next(&mut i, "--fp8-cache")?)),
            flag if flag.starts_with("--dfusion-") => df_args.set(flag, next(&mut i, flag)?)?,
            other => {
                if h6_path.is_none() && !other.starts_with('-') {
                    h6_path = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unknown --mg-direct-batch flag: {other}").into());
                }
            }
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or("--mg-direct-batch requires --model <dir>")?;
    let h6_path = h6_path.ok_or("--mg-direct-batch requires --h6 <path> (or trailing H6 path)")?;
    let tok = std::sync::Arc::new(Tokenizer::from_model_dir(&model_dir)?);

    let mut prompts: Vec<BatchPrompt> = Vec::new();
    if let Some(path) = &prompt_ids_file {
        let ids = parse_ids_file(path)?;
        let count = if repeat_prompts > 0 { repeat_prompts } else { lanes as usize };
        for idx in 0..count {
            prompts.push(BatchPrompt {
                id: format!("req_{idx}"),
                prompt_ids: ids.clone(),
                max_new,
            });
        }
    } else if let Some(path) = &prompts_jsonl {
        let f = File::open(path)?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (id, ids, limit) = crate::engine::direct_owner::command::prompt(
                trimmed, idx, max_new as u64, VOCAB as u64, u64::from(max_ctx), Some(&tok),
            )?;
            prompts.push(BatchPrompt {
                id,
                prompt_ids: ids.into_iter().map(|v| v as u32).collect(),
                max_new: usize::try_from(limit)?,
            });
        }
    } else {
        return Err("--mg-direct-batch requires --prompts-jsonl <path> or --prompt-ids-file <path>".into());
    }

    for prompt in &prompts {
        prompt.validate(max_ctx as usize)?;
    }
    let mut cfg = crate::engine::EngineConfig::new(model_dir.clone(), kernels_dir.clone());
    cfg.max_ctx = u64::from(max_ctx);
    cfg.lanes = u64::from(lanes);
    cfg.precision = precision;
    cfg.fp8_act = fp8_act;
    cfg.fp8_cache = fp8_cache;
    let spec = super::descriptor(&cfg)?;
    let fp8 = load_fp8_files(&cfg, &spec)?;
    let teacher = BatchTeacher::open(df_args, &cfg, Some(tok.clone()))?;
    let mut engine = BatchEngine::open_mode(&model_dir, &kernels_dir, &h6_path, lanes, max_ctx, fp8.as_ref())?;
    let run = (|| -> Result<()> {
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let mut writer = match &out_jsonl {
            Some(p) => Some(BufWriter::new(BatchTeacher::output(teacher.as_ref(), p)?)),
            None => None,
        };

        let stats = run_continuous_batch(
            &mut engine,
            prompts,
            temperature,
            top_k,
            top_p,
            seed,
            stop_on_eos,
            |res| {
                let gen_i32: Vec<i32> = res.generated_ids.iter().map(|&v| v as i32).collect();
                if let Some(t) = &teacher {
                    let prompt = t.prompt(&res.prompt_ids, |v| v as i32);
                    t.observe(&prompt, &gen_i32);
                }
                let text = tok.decode(&gen_i32, false);
                if let Some(w) = writer.as_mut() {
                    writeln!(
                        w,
                        "{{\"id\":{},\"prompt_ids\":{:?},\"generated_ids\":{:?},\"text\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"stopped_by_eos\":{}}}",
                        crate::json::quote_json(&res.id),
                        res.prompt_ids,
                        res.generated_ids,
                        crate::json::quote_json(&text),
                        res.prompt_ids.len(),
                        res.generated_ids.len(),
                        res.stopped_by_eos,
                    )?;
                    w.flush()?;
                }
                Ok(())
            },
        )?;

        let total_tok = stats.total_prompt_tokens + stats.total_gen_tokens;
        let turns = stats.steps + stats.prompt_tiles;
        let ms_per_step = if turns > 0 { stats.wall_ms / turns as f64 } else { 0.0 };
        let gen_tok_s = if stats.wall_ms > 0.0 { stats.total_gen_tokens as f64 / (stats.wall_ms * 1e-3) } else { 0.0 };
        let total_tok_s = if stats.wall_ms > 0.0 { total_tok as f64 / (stats.wall_ms * 1e-3) } else { 0.0 };
        eprintln!(
            "[mg-batch] DONE lanes={} max_ctx={} completed={} steps={} prompt_tiles={} ({:.2} ms/turn) | prompt_tok={} gen_tok={} wall={:.1}ms | gen={:.1} tok/s total={:.1} tok/s",
            lanes, max_ctx, stats.completed, stats.steps, stats.prompt_tiles, ms_per_step,
            stats.total_prompt_tokens, stats.total_gen_tokens, stats.wall_ms, gen_tok_s, total_tok_s,
        );
        drop(foreground);
        if let Some(t) = &teacher {
            t.finish(|ids, params| {
                let prompt = BatchPrompt {
                    id: String::new(),
                    prompt_ids: ids.into_iter().map(|id| id as u32).collect(),
                    max_new: params.max_new as usize,
                };
                let mut report = None;
                run_with_params(
                    &mut engine,
                    vec![prompt],
                    &params,
                    |r| {
                        report = Some(crate::engine::GenReport {
                            generated_tokens: r.generated_ids.iter().map(|&t| t as i32).collect(),
                            stopped_by_eos: r.stopped_by_eos,
                            ..Default::default()
                        });
                        Ok(())
                    },
                ).map_err(|e| e.to_string())?;
                report.ok_or_else(|| "missing Direct batch lesson report".to_owned())
            })?;
        }
        Ok(())
    })();
    crate::engine::direct_owner::finish_command(run.map_err(|e| e.to_string()), engine.close())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_prompts_exclude_padding_ids_and_leave_reply_room() {
        let mut prompt = BatchPrompt { id: String::new(), prompt_ids: vec![VOCAB as u32 - 1], max_new: 1 };
        assert!(prompt.validate(2).is_ok());
        assert!(prompt.validate(1).is_err());
        prompt.prompt_ids[0] = VOCAB as u32;
        assert!(prompt.validate(2).is_err());
        prompt.prompt_ids.clear();
        assert!(prompt.validate(2).is_err());
    }

    #[test]
    fn batch_layouts_fit_in_96gb_hbm_for_4k_and_8k() {
        for (lanes, ctx) in [(1, 4096), (16, 4096), (32, 4096), (32, 8192), (64, 4096), (64, 8192)] {
            let req_bf16 = BatchLayout::required_hbm_bytes(lanes, ctx).unwrap();
            let (report_bf16, total_bf16) = plan_report_batch(lanes, ctx).unwrap();
            assert_eq!(total_bf16, serving_bytes_batch(lanes, ctx).unwrap());
            assert!(report_bf16.matches_plan(total_bf16));
            assert_eq!(total_bf16, req_bf16 + crate::engine::direct_owner::STOCK_RESERVE);
            assert!(report_bf16.totals()[3] > 0);
            assert!(
                req_bf16 < 70 * (1u64 << 30),
                "BF16 lanes={lanes} ctx={ctx} exceeded 70 GiB: {:.2} GiB",
                req_bf16 as f64 / (1u64 << 30) as f64
            );

            let req_fp8 = BatchLayout::required_hbm_bytes_mode(lanes, ctx, true).unwrap();
            let (report_fp8, total_fp8) = plan_report_batch_mode(lanes, ctx, true).unwrap();
            assert_eq!(total_fp8, serving_bytes_batch_mode(lanes, ctx, true).unwrap());
            assert!(report_fp8.matches_plan(total_fp8));
            assert_eq!(total_fp8, req_fp8 + crate::engine::direct_owner::STOCK_RESERVE);
            assert!(report_fp8.totals()[3] > 0);
            // FP8 dense projections halve the 52-layer weights (~23+ GiB saved).
            assert!(
                total_fp8 + (23 << 30) < total_bf16,
                "FP8 lanes={lanes} ctx={ctx} should save >23 GiB ({total_fp8} vs {total_bf16})"
            );
        }
    }

    #[test]
    fn batch_dense_and_attention_gemms_build_cleanly() {
        for lanes in [1u32, 16, 32, 64] {
            let mut ar = Arena::hbm(0x1001_6000_8000_0000, 16 << 30).unwrap();
            for (k, n) in [
                (HIDDEN, Q_DIM),
                (HIDDEN, 512),
                (Q_DIM, HIDDEN),
                (HIDDEN, INTER),
                (INTER, HIDDEN),
                (HIDDEN, VOCAB_PAD),
            ] {
                let a = ar.persistent(u64::from(lanes) * u64::from(k) * 2, CACHE_LINE).unwrap();
                let b = ar.persistent(u64::from(n) * u64::from(k) * 2, CACHE_LINE).unwrap();
                let c = ar.persistent(u64::from(lanes) * u64::from(n) * 2, CACHE_LINE).unwrap();
                let op = dense_nk_op(false, lanes, k, n, a, b, c).unwrap_or_else(|e| panic!("BF16 B={lanes} {k}x{n}: {e}"));
                assert!(matches!(op, Operation::Gemm(_)));
            }
            for (k, n) in [
                (HIDDEN, Q_DIM),
                (HIDDEN, 512),
                (Q_DIM, HIDDEN),
                (HIDDEN, INTER),
                (INTER, HIDDEN),
            ] {
                let a = ar.persistent(u64::from(lanes) * u64::from(k), CACHE_LINE).unwrap();
                let b = ar.persistent(u64::from(n) * u64::from(k), CACHE_LINE).unwrap();
                let c = ar.persistent(u64::from(lanes) * u64::from(n) * 2, CACHE_LINE).unwrap();
                let op = dense_nk_op(true, lanes, k, n, a, b, c).unwrap_or_else(|e| panic!("FP8 B={lanes} {k}x{n}: {e}"));
                assert!(matches!(op, Operation::Gemm(_)));
            }
        }
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 16 << 30).unwrap();
        for kv_len in [SWA_RING, 4096, 8192] {
            let q = ar.persistent(16 * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let k = ar.persistent(u64::from(kv_len) * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let sc = ar.persistent(16 * u64::from(kv_len) * 4, CACHE_LINE).unwrap();
            let pr = ar.persistent(16 * u64::from(kv_len) * 2, CACHE_LINE).unwrap();
            let v = ar.persistent(u64::from(kv_len) * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let ao = ar.persistent(16 * u64::from(HEAD_DIM) * 2, CACHE_LINE).unwrap();
            let g_qk = Fp32Gemm::new(
                16, HEAD_DIM, kv_len, BLayout::Nk,
                bf(q, HEAD_DIM), bf(k, HEAD_DIM),
                Fp32Matrix::new(sc.address(), sc.bytes(), kv_len),
            ).unwrap();
            assert!(g_qk.tile_count() <= 64);
            let g_pv = Gemm::bf16(
                16, kv_len, HEAD_DIM,
                bf(pr, kv_len), bf(v, HEAD_DIM), bf(ao, HEAD_DIM),
            ).unwrap();
            assert!(g_pv.tile_count() <= 64);
        }
    }

    #[test]
    fn batch_fp8_graph_shapes_and_abi_validate_cleanly() {
        for lanes in [1u32, 2, 4, 8, 12, 16, 24, 32, 64] {
            for max_ctx in [512u32, 4096, 8192] {
                let req = BatchLayout::required_hbm_bytes_mode(lanes, max_ctx, true).unwrap();
                let layout = BatchLayout::build_attn(0x1001_6000_8000_0000, req, lanes, max_ctx, true, LaneAttn::Single).unwrap();
                let f8 = layout.fp8.expect("FP8 scratch must be allocated");
                let progs = batch_programs(lanes, max_ctx);
                let fp8_progs = batch_fp8_programs(lanes);

                // Embed and readout programs
                checked_args(progs[0], &[layout.embed_tokens, layout.tok_ids, layout.res[0]]).unwrap();
                checked_args(progs[2], &[layout.final_residual(), layout.final_norm, layout.nrm_a]).unwrap();
                dense_nk_op(false, lanes, HIDDEN, VOCAB_PAD, layout.nrm_a, layout.lm_head, layout.logits_raw).unwrap();
                checked_args(progs[10], &[layout.logits_raw, layout.logits_out]).unwrap();
                checked_args(progs[11], &[layout.logits_out, layout.argmax_out]).unwrap();

                // Check one SWA layer (0) and one full-attention layer (3)
                for l in [0usize, 3] {
                    let ls = &layout.layers[l];
                    let sc = ls.scale.expect("FP8 layer scale must be allocated");
                    let (inp, mid, out) = layout.layer_io(l);
                    checked_args(fp8_progs[0], &[inp, ls.in_norm, sc, f8.nrm_a]).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, Q_DIM, f8.nrm_a, ls.q_proj, layout.q_buf).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, 512, f8.nrm_a, ls.kv_proj, layout.kv_buf).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, Q_DIM, f8.nrm_a, ls.gate_proj, layout.gate_buf).unwrap();

                    let (scores, probs, prep, sm) = if is_full_layer(l) {
                        let FullScratch::Single { scores, probs } = layout.full else {
                            panic!("{lanes} lanes x {max_ctx} must use the single-shot programs");
                        };
                        (scores, probs, progs[5], progs[7])
                    } else {
                        (layout.scores_swa, layout.probs_swa, progs[4], progs[6])
                    };
                    checked_args(prep, &[
                        layout.q_buf, layout.kv_buf, layout.cursors, layout.rope_cos, layout.rope_sin,
                        layout.q_grouped, ls.k_cache, ls.v_cache,
                    ]).unwrap();
                    checked_args(sm, &[scores, layout.cursors, probs]).unwrap();
                    checked_args(fp8_progs[2], &[layout.ao_grouped, layout.gate_buf, sc, f8.ao_flat]).unwrap();
                    dense_nk_op(true, lanes, Q_DIM, HIDDEN, f8.ao_flat, ls.o_proj, layout.o_buf).unwrap();
                    checked_args(progs[3], &[layout.o_buf, ls.post_attn_norm, inp, mid]).unwrap();

                    checked_args(fp8_progs[1], &[mid, ls.pre_ff_norm, sc, f8.nrm_b]).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, INTER, f8.nrm_b, ls.mlp_gate, layout.mlp_gate).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, INTER, f8.nrm_b, ls.mlp_up, layout.mlp_up).unwrap();
                    checked_args(fp8_progs[3], &[layout.mlp_gate, layout.mlp_up, sc, f8.mlp_act]).unwrap();
                    dense_nk_op(true, lanes, INTER, HIDDEN, f8.mlp_act, ls.mlp_down, layout.mlp_down).unwrap();
                    checked_args(progs[3], &[layout.mlp_down, ls.post_ff_norm, mid, out]).unwrap();
                }

                // Negative ABI checks: wrong output size (BF16 buffer for FP8 output) and output aliasing
                assert!(checked_args(fp8_progs[2], &[layout.ao_grouped, layout.gate_buf, layout.layers[0].scale.unwrap(), layout.ao_flat]).is_err());
                assert!(checked_args(fp8_progs[0], &[layout.res[0], layout.layers[0].in_norm, layout.layers[0].scale.unwrap(), layout.res[0]]).is_err());
            }
        }
    }

    #[test]
    fn lane_context_keeps_short_lanes_single_and_pages_long_ones() {
        use LaneAttn::*;
        for (lanes, ctx, want) in [
            (2, 512, Some(Single)),
            (64, 8192, Some(Single)),
            (2, 8704, Some(Paged { chunks: 1 })),
            (4, 32_768, Some(Paged { chunks: 2 })),
            (2, 131_072, Some(Paged { chunks: 8 })),
            (64, 16_384, Some(Paged { chunks: 1 })),
            (4, 262_144, Some(Paged { chunks: 16 })),
            (1, 1_048_576, Some(Paged { chunks: 64 })),
            (2, 524_288, Some(Paged { chunks: 32 })),
            (2, 524_800, None),
            (4, 1_048_576, None),
            (2, 1_049_088, None),
            (2, 8193, None),
            (2, 0, None),
            (0, 4096, None),
            (65, 4096, None),
        ] {
            assert_eq!(lane_context_with(lanes, ctx, false).ok(), want, "{lanes} x {ctx}");
            // Paging short lanes changes their attention only, never what is accepted.
            let paged = want.map(|w| match w {
                Single => Paged { chunks: 1 },
                p => p,
            });
            assert_eq!(lane_context_with(lanes, ctx, true).ok(), paged, "paged {lanes} x {ctx}");
        }
        let e = lane_context_with(4, 1_048_576, false).unwrap_err();
        assert!(e.contains("4 x 64 = 256 chunks"), "{e}");
    }

    #[test]
    fn short_lanes_are_paged_up_to_the_measured_lane_count() {
        for (lanes, stated, want) in [
            (2, None, true),
            (16, None, true),
            (17, None, false),
            (64, None, false),
            (4, Some("0"), false),
            (64, Some("1"), true),
            (4, Some(""), true),
        ] {
            assert_eq!(short_lanes_paged_with(lanes, stated), want, "{lanes} lanes, {stated:?}");
        }
    }

    #[test]
    fn paged_layouts_fit_and_size_their_caches_by_chunk() {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for (lanes, ctx) in [(4u32, 32_768u32), (2, 131_072), (2, 8704), (16, 65_536)] {
            let LaneAttn::Paged { chunks } = lane_context(lanes, u64::from(ctx)).unwrap() else { panic!() };
            for fp8 in [false, true] {
                let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, fp8).unwrap();
                let (report, total) = plan_report_batch_mode(lanes, ctx, fp8).unwrap();
                assert_eq!(total, serving_bytes_batch_mode(lanes, ctx, fp8).unwrap());
                assert!(report.matches_plan(total));
                assert!(total < 90 * (1u64 << 30), "{lanes} x {ctx} fp8={fp8}: {:.2} GiB", gib(total));
                let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, fp8).unwrap();
                // 13 full layers: K and paired V of whole chunks; 39 rings: K and V of SWA_RING keys.
                let keys = u64::from(chunks) * u64::from(KV_CHUNK);
                let per_key = 2 * u64::from(N_KV_HEADS) * u64::from(HEAD_DIM) * 2;
                let want = u64::from(lanes) * per_key * (13 * keys + 39 * u64::from(SWA_RING));
                assert_eq!(layout.kv_bytes, want);
                assert!(layout.paged().is_some());
                // The staging caches are one lane's, and the plan names them and the prompt scratch.
                let m = layout.model.as_ref().unwrap();
                assert_eq!(layout.staging_bytes, want / u64::from(lanes));
                assert_eq!(m.kv_bytes, layout.staging_bytes);
                assert!(m.kv_chunks == chunks && layout.weight_bytes == m.weight_bytes);
                assert_eq!(report.part_bytes("kv-prompt-staging"), layout.staging_bytes);
                assert_eq!(report.part_bytes("prompt-scratch"), layout.prefill_bytes);
                eprintln!(
                    "{lanes} x {ctx} fp8={fp8}: total {:.2} GiB (lane kv {:.2}, staging {:.2}, prompt scratch {:.2})",
                    gib(total), gib(layout.kv_bytes), gib(layout.staging_bytes), gib(layout.prefill_bytes),
                );
            }
        }
        // The single-shot layouts keep their scratch (and size) of earlier releases.
        let l = BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single).unwrap();
        assert!(matches!(l.full, FullScratch::Single { .. }));
    }

    #[test]
    fn paged_spans_partition_caches_and_scratch() {
        let (lanes, ctx) = (6u32, 40_960u32);
        let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, false).unwrap();
        let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, false).unwrap();
        let pg = *layout.paged().unwrap();
        assert_eq!(pg.chunks, 3);
        let disjoint = |spans: &[Span]| {
            for (i, a) in spans.iter().enumerate() {
                assert!(spans[..i].iter().all(|b| !a.overlaps(*b)), "span {i} overlaps");
            }
        };
        let inside = |outer: Span, s: Span| {
            assert!(s.address() >= outer.address() && s.address() + s.bytes() <= outer.address() + outer.bytes());
        };
        // K and V pages of every (lane, chunk, head, page) are disjoint and fill the lane caches.
        let l = 3;
        let (mut ks, mut vs) = (Vec::new(), Vec::new());
        for lane in 0..lanes {
            let (k, v) = layout.lane_cache(l, lane).unwrap();
            for c in 0..pg.chunks {
                for page in 0..PF_PAGES as u32 {
                    let vp = layout.v_page(l, lane, c, page).unwrap();
                    inside(v, vp);
                    vs.push(vp);
                    for head in 0..N_KV_HEADS {
                        let kp = layout.k_page(l, lane, c, head, page).unwrap();
                        inside(k, kp);
                        ks.push(kp);
                    }
                }
            }
        }
        disjoint(&ks);
        disjoint(&vs);
        let total = |v: &[Span]| v.iter().map(|s| s.bytes()).sum::<u64>();
        assert_eq!(total(&ks), layout.layers[l].k_cache.bytes());
        assert_eq!(total(&vs), layout.layers[l].v_cache.bytes());
        assert!(layout.k_page(l, 0, pg.chunks, 0, 0).is_err() && layout.v_page(l, lanes - 1, pg.chunks, 0).is_err());
        // Units of a chunk program lie in its group views; groups are disjoint and cover the scratch.
        let groups: Vec<_> = lane_groups(lanes).collect();
        assert_eq!(groups, vec![(0, 4), (4, 2)]);
        let (mut parts, mut stats, mut views) = (Vec::new(), Vec::new(), Vec::new());
        for &(l0, n) in &groups {
            let [gp, gs, acc, sacc] = pg.group(l0, n).unwrap();
            assert_eq!(gp.bytes(), u64::from(n) * LANE_UNITS * PART_UNIT);
            assert_eq!(acc.bytes(), u64::from(2 * n) * OUT_GROUP);
            views.extend([gp, gs, acc, sacc]);
            for page in 0..PF_PAGES as u32 {
                for lane in l0..l0 + n {
                    for head in 0..N_KV_HEADS {
                        let (p, s) = pg.unit(l0, n, page, lane, head).unwrap();
                        inside(gp, p);
                        inside(gs, s);
                        parts.push(p);
                        stats.push(s);
                    }
                }
            }
            assert!(pg.unit(l0, n, 0, l0 + n, 0).is_err());
        }
        disjoint(&parts);
        disjoint(&stats);
        disjoint(&views);
        assert_eq!(total(&parts), pg.part.bytes());
        assert_eq!(total(&stats), pg.stats.bytes());
        // Lane lines and outputs are one cache line / one [128, 16, 2] block per lane.
        let lines: Vec<_> = (0..lanes).map(|b| pg.line(b).unwrap()).collect();
        assert!(lines.iter().all(|s| s.address().is_multiple_of(CACHE_LINE) && s.bytes() == 4));
        disjoint(&lines);
        let outs: Vec<_> = (0..lanes).map(|b| pg.lane_out(b).unwrap()).collect();
        disjoint(&outs);
        assert_eq!(total(&outs), pg.out.bytes());
    }

    #[test]
    fn step_lines_and_chunks_follow_the_farthest_active_lane() {
        let lines = lane_lines(&[5, -1, 16_384], &[]);
        assert_eq!(lines.len(), 3 * CACHE_LINE as usize);
        let word = |lines: &[u8], b: usize| i32::from_le_bytes(lines[b * 128..b * 128 + 4].try_into().unwrap());
        assert_eq!((word(&lines, 0), word(&lines, 1), word(&lines, 2)), (5, 0, 16_384));
        assert!(lines.iter().enumerate().all(|(i, &v)| i % 128 < 4 || v == 0));
        // A lane reading its prompt is parked at its next prompt row; a decoding lane ignores it.
        let lines = lane_lines(&[5, -1, -1], &[700, 1024, 0]);
        assert_eq!((word(&lines, 0), word(&lines, 1), word(&lines, 2)), (5, 1024, 0));
        assert_eq!(step_chunks(&[5, -1, 16_383], 32_768, 2).unwrap(), 1);
        assert_eq!(step_chunks(&[5, -1, 16_384], 32_768, 2).unwrap(), 2);
        assert_eq!(step_chunks(&[-1, -1], 32_768, 2).unwrap(), 1);
        assert_eq!(step_chunks(&[32_767], 32_768, 2).unwrap(), 2);
        assert!(step_chunks(&[32_768], 32_768, 2).is_err());
        assert!(step_chunks(&[-2], 32_768, 2).is_err());
        // A context that is not a whole number of chunks still stays inside its last chunk.
        assert_eq!(step_chunks(&[8703], 8704, 1).unwrap(), 1);
    }

    #[test]
    fn paged_lanes_run_the_one_lane_preps_and_gates_on_their_own_views() {
        use super::super::catalog::{attn_gate_f32_fp8_t1, attn_gate_f32_t1, attn_prep_vp_nope_t1, attn_prep_vp_rope_t1};
        let inside = |outer: Span, s: Span| {
            assert!(s.address() >= outer.address() && s.address() + s.bytes() <= outer.address() + outer.bytes());
        };
        for (lanes, ctx) in [(4u32, 32_768u32), (2, 131_072), (5, 16_896), (20, 16_384)] {
            for fp8 in [false, true] {
                let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, fp8).unwrap();
                let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, fp8).unwrap();
                let m = layout.model.as_ref().unwrap();
                let pg = layout.paged().unwrap();
                for l in [0usize, 3, 50, 51] {
                    let mut seen: Vec<Span> = Vec::new();
                    for lane in 0..lanes {
                        let views = layout.prep_views(l, lane).unwrap();
                        let [q, kv, line, q_out, k, v] = views;
                        if is_full_layer(l) {
                            attn_prep_vp_nope_args(
                                attn_prep_vp_nope_t1(), 1, &[HEAD_DIM, ROWS_Q, N_KV_HEADS], m, q, kv, line, q_out, k, v,
                            )
                            .unwrap_or_else(|e| panic!("nope prep {lanes}x{ctx} lane {lane}: {e}"));
                        } else {
                            checked_args(attn_prep_vp_rope_t1(), &[q, kv, line, layout.rope_cos, layout.rope_sin, q_out, k, v])
                                .unwrap_or_else(|e| panic!("rope prep {lanes}x{ctx} lane {lane}: {e}"));
                            // A ring's two K heads split the lane's ring K.
                            let (h0, h1) = (layout.k_ring_head(l, lane, 0).unwrap(), layout.k_ring_head(l, lane, 1).unwrap());
                            inside(k, h0);
                            inside(k, h1);
                            assert!(!h0.overlaps(h1) && h0.bytes() + h1.bytes() == k.bytes());
                        }
                        let gate = if fp8 { attn_gate_f32_fp8_t1() } else { attn_gate_f32_t1() };
                        checked_args(gate, &layout.gate_views(l, lane).unwrap())
                            .unwrap_or_else(|e| panic!("gate {lanes}x{ctx} fp8={fp8} lane {lane}: {e}"));
                        // Every lane's written views are its own.
                        for s in [q_out, k, v] {
                            assert!(seen.iter().all(|o| !o.overlaps(s)), "lane {lane} shares a view");
                            seen.push(s);
                        }
                    }
                }
                // Ring programs of 16 lanes take their units and outputs inside their group views.
                let groups: Vec<_> = groups_of(lanes, LANES_PER_RING_PROGRAM).collect();
                assert_eq!(groups.iter().map(|g| g.1).sum::<u32>(), lanes);
                let mut views = Vec::new();
                for &(l0, n) in &groups {
                    let [part, stats, out] = pg.ring_group(l0, n).unwrap();
                    for lane in l0..l0 + n {
                        for head in 0..N_KV_HEADS {
                            let (p, s) = pg.unit(l0, n, 0, lane, head).unwrap();
                            inside(part, p);
                            inside(stats, s);
                        }
                        inside(out, pg.lane_out(lane).unwrap());
                    }
                    views.extend([part, stats, out]);
                }
                assert!(views.iter().enumerate().all(|(i, a)| views[..i].iter().all(|b| !a.overlaps(*b))));
            }
        }
        // One unit's products, as row_pipe builds them: 16 rows x a 4,096-key page.
        let mut ar = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
        let mut take = |b: u64| ar.persistent(b, CACHE_LINE).unwrap();
        let (q, k, sc, v, part) = (
            take(16 * 128 * 2),
            take(4096 * 128 * 2),
            take(16 * 4096 * 2),
            take(4096 * 256 * 2),
            take(PART_UNIT),
        );
        Gemm::bf16_nk(16, HEAD_DIM, PF_PAGE, bf(q, HEAD_DIM), bf(k, HEAD_DIM), bf(sc, PF_PAGE)).unwrap();
        Fp32Gemm::new(16, PF_PAGE, 256, BLayout::Kn, bf(sc, PF_PAGE), bf(v, 256),
            Fp32Matrix::new(part.address(), part.bytes(), 256)).unwrap();
        let slots = RowSlots::carve(take(ZERO_TILE)).unwrap();
        let r = slots.reuse();
        assert!(r.iter().enumerate().all(|(i, a)| r[..i].iter().all(|b| !a.overlaps(*b))));
        assert!(r.iter().all(|s| s.bytes() == 16 * 4096 * 2));
    }

    #[test]
    fn host_sampler_is_deterministic_and_respects_topk() {
        let mut raw = vec![0u8; VOCAB * 2];
        let set = |buf: &mut [u8], idx: usize, val: f32| {
            let b = crate::engine::muse_glimmer::direct::runtime::f32_to_bf16_bits(val).to_le_bytes();
            buf[idx * 2] = b[0];
            buf[idx * 2 + 1] = b[1];
        };
        for i in 0..VOCAB {
            set(&mut raw, i, -10.0);
        }
        set(&mut raw, 42, 10.0);
        set(&mut raw, 99, 9.5);
        set(&mut raw, 100, 1.0);
        let specs = [LaneSampleSpec { lane: 0, temperature: 0.7, top_k: 2, top_p: 0.95, seed: 12345 }];
        let draw = || crate::engine::direct_sampling::sample(&raw, VOCAB, VOCAB, &specs).unwrap()[0].1;
        let (a, b) = (draw(), draw());
        assert_eq!(a, b);
        assert!(a == 42 || a == 99, "got {a}");
    }

    #[test]
    fn paged_layouts_put_the_one_lane_layout_first_and_stage_whole_caches() {
        let (lanes, ctx) = (3u32, 40_960u32);
        let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, false).unwrap();
        let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, false).unwrap();
        let m = layout.model.as_ref().unwrap();
        let chunks = layout.paged().unwrap().chunks;
        assert_eq!((m.base, m.kv_chunks, chunks), (layout.base, 3, 3));
        // Everything the batch adds lies past the one-lane layout.
        let model_end = m.base + m.total_bytes;
        let batch_spans = layout
            .layers
            .iter()
            .flat_map(|ls| [ls.k_cache, ls.v_cache])
            .chain([layout.tok_ids, layout.cursors, layout.q_buf, layout.kv_buf, layout.logits_out, layout.argmax_out]);
        for s in batch_spans {
            assert!(s.address() >= model_end, "a batch span inside the one-lane layout");
        }
        assert!(layout.base + layout.total_bytes >= model_end);
        // Every lane's caches are its own and together fill the planned K/V bytes.
        let mut all: Vec<Span> = Vec::new();
        for l in 0..N_LAYERS {
            for lane in 0..lanes {
                let (k, v) = layout.lane_cache(l, lane).unwrap();
                all.extend([k, v]);
            }
        }
        assert!(all.iter().enumerate().all(|(i, a)| all[..i].iter().all(|b| !a.overlaps(*b))));
        assert_eq!(all.iter().map(|s| s.bytes()).sum::<u64>(), layout.kv_bytes);
        assert_eq!(layout.kv_spans().iter().map(|s| s.bytes()).sum::<u64>(), layout.kv_bytes);
        assert!(layout.lane_cache(0, lanes).is_err() && layout.lane_cache(3, lanes).is_err());
        // Staging pairs: equal sizes, staging side in the one-lane caches, lane side in the lane's.
        let mut lane_sides = Vec::new();
        for lane in 0..lanes {
            let rings = layout.stage_pairs(lane, None).unwrap();
            assert_eq!(rings.len(), 1, "a lane's rings are one block, as the one-lane layout's");
            assert_eq!(rings[0].0, m.rings[0]);
            let ring_bytes = rings[0].1.bytes();
            assert_eq!(ring_bytes, m.rings[0].bytes());
            // Each ring sits at the offset of its one-lane twin in the lane's block.
            for (l, ls) in m.layers.iter().enumerate().filter(|&(l, _)| !is_full_layer(l)) {
                let (k, v) = layout.lane_cache(l, lane).unwrap();
                assert_eq!(k.address() - rings[0].1.address(), ls.k_cache.address() - m.rings[0].address());
                assert_eq!(v.address() - rings[0].1.address(), ls.v_cache.address() - m.rings[0].address());
                assert_eq!((k.bytes(), v.bytes()), (ls.k_cache.bytes(), ls.v_cache.bytes()));
            }
            let mut full_bytes = 0;
            for c in 0..chunks {
                let pairs = layout.stage_pairs(lane, Some(c)).unwrap();
                assert_eq!(pairs.len(), 2 * 13);
                full_bytes += pairs.iter().map(|p| p.0.bytes()).sum::<u64>();
                lane_sides.extend(pairs.iter().map(|p| p.1));
            }
            assert_eq!(ring_bytes + full_bytes, m.kv_bytes, "the copies of every chunk cover the caches");
            assert!(layout.stage_pairs(lane, Some(chunks)).is_err());
            // Every chunk pair joins a full layer's staging chunk and the same chunk of the lane's.
            for c in 0..chunks {
                let pairs = layout.stage_pairs(lane, Some(c)).unwrap();
                for (i, l) in (0..N_LAYERS).filter(|&l| is_full_layer(l)).enumerate() {
                    let (k, v) = layout.lane_cache(l, lane).unwrap();
                    let st = &m.layers[l];
                    assert_eq!(pairs[2 * i].0, st.k_chunk(c as usize).unwrap());
                    assert_eq!(pairs[2 * i + 1].0, st.v_chunk(c as usize).unwrap());
                    assert_eq!(pairs[2 * i].1.address() - k.address(), st.k_chunk(c as usize).unwrap().address() - st.k_cache.address());
                    assert_eq!(pairs[2 * i + 1].1.address() - v.address(), st.v_chunk(c as usize).unwrap().address() - st.v_cache.address());
                }
            }
            lane_sides.extend(rings.iter().map(|p| p.1));
        }
        assert!(lane_sides.iter().enumerate().all(|(i, a)| lane_sides[..i].iter().all(|b| !a.overlaps(*b))));
        // Pieces tile each pair in order, at most STAGE_COPY each, either way.
        let pairs = layout.stage_pairs(1, Some(2)).unwrap();
        for save in [true, false] {
            let pieces = stage_pieces(&pairs, save).unwrap();
            assert!(pieces.iter().all(|(a, b)| a.bytes() == b.bytes() && a.bytes() <= STAGE_COPY));
            let mut it = pieces.iter();
            for &(st, ln) in &pairs {
                let (from, to) = if save { (st, ln) } else { (ln, st) };
                let mut off = 0;
                while off < from.bytes() {
                    let (a, b) = it.next().unwrap();
                    assert_eq!((a.address(), b.address()), (from.address() + off, to.address() + off));
                    off += a.bytes();
                }
                assert_eq!(off, from.bytes());
            }
            assert!(it.next().is_none());
            assert!(pieces.len().div_ceil(STAGE_COPIES_PER_PROGRAM) <= 1, "a chunk copies in one program");
        }
        let single = BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single).unwrap();
        assert!(single.stage_pairs(0, None).is_err());
    }

    #[test]
    fn staging_holds_one_lane_and_saves_it_before_another() {
        let mut st = Staging::default();
        // A fresh lane loads nothing; a later tile of it moves nothing.
        assert_eq!(st.stage(0, 0).unwrap(), StageMoves::default());
        st.read(0, 512).unwrap();
        assert_eq!(st.stage(0, 512).unwrap(), StageMoves::default());
        assert!(st.stage(0, 1024).is_err(), "a lane resumes where its rows end");
        st.read(0, 1024).unwrap();
        // Another lane saves lane 0's rows first, then loads its own.
        assert_eq!(st.stage(1, 512).unwrap(), StageMoves { save: Some((0, 1024)), load: Some((1, 512)) });
        assert!(st.read(0, 1536).is_err(), "only the staged lane reads a tile");
        assert!(st.read(1, 512).is_err(), "a tile moves its lane forward");
        st.read(1, 1000).unwrap();
        assert!(st.done(0, 1024).is_err());
        assert_eq!(st.done(1, 1000).unwrap(), (1, 1000));
        assert_eq!(st, Staging::default());
        // Back to lane 0: nothing held to save, its rows to load.
        assert_eq!(st.stage(0, 1024).unwrap(), StageMoves { save: None, load: Some((0, 1024)) });
        // A cancelled lane drops what it held; another lane's drop changes nothing.
        st.dropped(1);
        assert_eq!(st, Staging(Some((0, 1024))));
        st.dropped(0);
        assert_eq!(st.stage(2, 0).unwrap(), StageMoves::default());
    }

    #[test]
    fn prompt_tiles_depend_on_the_prompt_length_only() {
        for len in [1usize, 2, 511, 512, 513, 1024, 1025, 32_767, 131_071] {
            let rows = tiled_rows(len);
            assert!(rows < len);
            let bases: Vec<usize> = (0..rows).step_by(PREFILL_ROWS as usize).collect();
            assert_eq!(bases.len() as u64, tiles_left(rows, 0));
            for (i, &b) in bases.iter().enumerate() {
                assert!(b.is_multiple_of(PREFILL_ROWS as usize));
                assert_eq!(tiles_left(rows, b), (bases.len() - i) as u64);
                // A prompt that fits a 512-multiple context leaves each tile inside it.
                let ctx = (len + 1).next_multiple_of(PREFILL_ROWS as usize);
                assert!(b + PREFILL_ROWS as usize <= ctx);
            }
            assert_eq!(tiles_left(rows, rows), 0);
        }
    }

    /// A host model of a batched card: each lane's cache rows hold the token written there; a
    /// read of a row that was never written, or that a parked step overwrote, is caught. A
    /// lane's pick hashes the rows it reads, so it depends on its own cache only.
    struct MockCard {
        lanes: usize,
        max_ctx: usize,
        tiles: bool,
        caches: Vec<Vec<u32>>,
        staging: Vec<u32>,
        staged: Staging,
        picks: Vec<u32>,
        /// What ran, in order: `T(lane)` a prompt tile, `S` a step.
        log: Vec<char>,
        tiles_of: Vec<usize>,
        moves: usize,
        step_no: u32,
        /// How long a step and a tile take (zero: as fast as the host runs them).
        pace: std::time::Duration,
    }

    const UNWRITTEN: u32 = u32::MAX;
    const PARKED: u32 = 0xDEAD_0000;
    const PAD: u32 = 0xFFFF_0000;

    impl MockCard {
        fn new(lanes: usize, max_ctx: usize, tiles: bool) -> Self {
            Self {
                lanes,
                max_ctx,
                tiles,
                caches: vec![vec![UNWRITTEN; max_ctx]; lanes],
                staging: vec![UNWRITTEN; max_ctx],
                staged: Staging::default(),
                picks: vec![0; lanes],
                log: Vec::new(),
                tiles_of: vec![0; lanes],
                moves: 0,
                step_no: 0,
                pace: std::time::Duration::ZERO,
            }
        }

        /// Rows a copy of `rows` moves: whole 16,384-key chunks.
        fn copied(&self, rows: usize) -> usize {
            (rows.div_ceil(KV_CHUNK as usize) * KV_CHUNK as usize).min(self.max_ctx)
        }

        fn read(rows: &[u32]) -> u32 {
            assert!(rows.iter().all(|&r| r != UNWRITTEN && r & 0xFFFF_0000 != PARKED), "a read met an unwritten or parked row");
            let h = rows.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &r| (h ^ u64::from(r)).wrapping_mul(0x100_0000_01b3));
            10 + (h % 1000) as u32
        }
    }

    impl LaneEngine for MockCard {
        fn lanes(&self) -> usize {
            self.lanes
        }
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn eos_ids(&self) -> &[u32] {
            &[1]
        }
        fn fp8(&self) -> bool {
            false
        }
        fn tiles_prompts(&self) -> bool {
            self.tiles
        }
        fn prompt_tile(&mut self, lane: usize, rows: &[u32], base: usize) -> Result<()> {
            let moves = self.staged.stage(lane, base)?;
            if let Some((held, r)) = moves.save {
                let n = self.copied(r);
                self.caches[held][..n].copy_from_slice(&self.staging[..n]);
                self.moves += 1;
            }
            if let Some((l, r)) = moves.load {
                let n = self.copied(r);
                self.staging[..n].copy_from_slice(&self.caches[l][..n]);
                self.moves += 1;
            }
            let tile = PREFILL_ROWS as usize;
            assert!(base + tile <= self.max_ctx, "a tile past the context");
            let n = rows.len().min(tile);
            for i in 0..tile {
                self.staging[base + i] = if i < n { rows[i] } else { PAD };
            }
            // (causal: the tile's rows read every row up to them, all written by now)
            Self::read(&self.staging[..base + tile]);
            std::thread::sleep(self.pace);
            self.staged.read(lane, base + n)?;
            self.log.push('T');
            self.tiles_of[lane] += 1;
            Ok(())
        }
        fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
            let (l, r) = self.staged.done(lane, rows)?;
            let n = self.copied(r);
            self.caches[l][..n].copy_from_slice(&self.staging[..n]);
            Ok(())
        }
        fn prompt_dropped(&mut self, lane: usize) {
            self.staged.dropped(lane);
        }
        fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], _need_logits: bool) -> Result<()> {
            self.step_no += 1;
            for b in 0..self.lanes {
                if cursors[b] >= 0 {
                    let c = cursors[b] as usize;
                    self.caches[b][c] = tok_ids[b];
                    self.picks[b] = Self::read(&self.caches[b][..=c]);
                } else {
                    let p = parked.get(b).map_or(0, |&p| p as usize);
                    self.caches[b][p] = PARKED | (self.step_no & 0xFFFF);
                }
            }
            std::thread::sleep(self.pace);
            self.log.push('S');
            Ok(())
        }
        fn argmax_batch(&mut self) -> Result<Vec<u32>> {
            Ok(self.picks.clone())
        }
        fn logit_rows(&mut self) -> Result<Vec<u8>> {
            Err("the host card has no logits".into())
        }
        fn lane_admitted(&mut self, _lane: usize, _prompt_len: usize) {}
        fn lane_advanced(&mut self, _lane: usize, _pos: usize, _elapsed: std::time::Duration) {}
        fn lane_retired(&mut self, _lane: usize) {}
        fn lanes_stepped(&mut self) {}
        fn lanes_cleared(&mut self) {}
    }

    fn prompt_of(len: usize, salt: u32) -> Vec<u32> {
        (0..len as u32).map(|i| 2 + (i * 7 + salt * 13) % 5000).collect()
    }

    fn batch_of(prompts: &[(usize, u32, usize)]) -> Vec<BatchPrompt> {
        prompts
            .iter()
            .enumerate()
            .map(|(i, &(len, salt, max_new))| BatchPrompt { id: format!("r{i}"), prompt_ids: prompt_of(len, salt), max_new })
            .collect()
    }

    fn replies(card: &mut MockCard, prompts: Vec<BatchPrompt>) -> Vec<(String, Vec<u32>)> {
        let params = crate::engine::GenParams { stop_on_eos: true, ..Default::default() };
        let mut out = Vec::new();
        let stats = run_with_params(card, prompts, &params, |r| {
            out.push((r.id.clone(), r.generated_ids.clone()));
            Ok(())
        })
        .unwrap();
        assert_eq!(stats.completed, out.len());
        out.sort();
        out
    }

    #[test]
    fn a_tiled_lane_replies_as_the_same_request_alone() {
        // Prompts of one row, one tile, a tile and a row, several tiles, two chunks; more requests
        // than lanes, so lanes are reused, and two long prompts that take turns on the staging caches.
        let reqs = [(1, 1, 6), (512, 2, 9), (513, 3, 4), (1500, 4, 12), (20_000, 5, 5), (18_000, 6, 7), (7, 7, 3), (2048, 8, 8)];
        let ctx = 40_960;
        let mut batched = MockCard::new(3, ctx, true);
        let together = replies(&mut batched, batch_of(&reqs));
        assert_eq!(together.len(), reqs.len());
        assert!(batched.moves > 0, "two prompts took turns on the staging caches");
        for (i, &r) in reqs.iter().enumerate() {
            let mut alone = MockCard::new(1, ctx, true);
            let mut one = batch_of(&[r]);
            one[0].id = format!("r{i}");
            assert_eq!(replies(&mut alone, one), vec![together[i].clone()], "request {i}");
            assert_eq!(together[i].1.len(), r.2, "request {i} replies in full");
        }
        // A single-shot engine (prompts one row per step) gives the same replies.
        let mut single = MockCard::new(3, ctx, false);
        assert_eq!(replies(&mut single, batch_of(&reqs)), together);
        assert!(single.log.iter().all(|&c| c == 'S'));
    }

    fn admit(lane: usize, len: usize, salt: u32, max_new: u64) -> DirectLaneAdmit {
        DirectLaneAdmit {
            lane,
            prompt: prompt_of(len, salt).into_iter().map(|t| t as i32).collect(),
            params: crate::engine::GenParams { max_new, stop_on_eos: true, ..Default::default() },
        }
    }

    #[test]
    fn decoding_lanes_wait_at_most_one_tile_and_a_cancelled_prompt_frees_its_lane() {
        let mut card = MockCard::new(2, 16_384, true);
        card.pace = std::time::Duration::from_millis(2);
        let mut lanes = LaneLoop::new(&card);
        // Lane 0 decodes; lane 1 is given an 8,000-row prompt (16 tiles).
        let mut tokens0 = Vec::new();
        let r = lanes.step(&mut card, vec![admit(0, 1, 1, 200)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let mut tiles_seen = 0;
        let mut since_step = 0;
        let mut worst = 0;
        let r = lanes.step(&mut card, vec![admit(1, 8000, 2, 50)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        for _ in 0..200 {
            if tiles_seen == 4 {
                break;
            }
            let before = card.log.len();
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            assert!(r.dones.is_empty());
            tokens0.extend(r.tokens);
            match card.log[before..] {
                ['T'] => {
                    tiles_seen += 1;
                    since_step += 1;
                    worst = worst.max(since_step);
                }
                ['S'] => since_step = 0,
                ref other => panic!("one turn ran {other:?}"),
            }
        }
        // (a tile always leaves the decoding lanes owed a step: never two tiles in a row)
        assert!(tiles_seen == 4 && worst == 1, "{tiles_seen} tiles, {worst} in a row");
        card.pace = std::time::Duration::ZERO;
        assert_eq!(lanes.busy(), 2);
        // Cancel lane 1 mid-prompt: it ends cancelled with no reply, the staging caches drop it.
        assert!(card.staged.0.is_some_and(|(l, _)| l == 1));
        let r = lanes.step(&mut card, vec![], &[1], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let (lane, report) = r.dones.into_iter().next().unwrap();
        assert!(lane == 1 && report.stopped_by_cancel && report.generated_tokens.is_empty());
        assert_eq!(card.staged, Staging::default());
        assert_eq!(lanes.busy(), 1);
        assert!(lanes.tiles.as_ref().unwrap().pre.iter().all(Option::is_none));
        // The lane takes a new request, which replies as it would alone.
        let r = lanes.step(&mut card, vec![admit(1, 1200, 3, 6)], &[], Default::default()).unwrap();
        tokens0.extend(r.tokens);
        let mut reply = Vec::new();
        while reply.len() < 6 {
            let r = lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
            reply.extend(r.tokens.iter().filter(|t| t.0 == 1).map(|t| t.1));
            tokens0.extend(r.tokens.into_iter().filter(|t| t.0 == 0));
            if let Some((_, d)) = r.dones.iter().find(|d| d.0 == 1) {
                assert_eq!(d.generated_tokens, reply);
            }
        }
        let mut alone = MockCard::new(1, 16_384, true);
        let want = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1200, 3), max_new: 6 }]);
        assert_eq!(reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), want[0].1);
        // Lane 0 kept decoding throughout, as it would alone.
        let mut alone = MockCard::new(1, 16_384, true);
        let want0 = replies(&mut alone, vec![BatchPrompt { id: "x".into(), prompt_ids: prompt_of(1, 1), max_new: tokens0.len() }]);
        assert_eq!(tokens0.iter().map(|t| t.1 as u32).collect::<Vec<_>>(), want0[0].1);
        // Cancelling a prompt that does not hold the staging caches leaves them to their lane.
        lanes.step(&mut card, vec![], &[0], Default::default()).unwrap();
        lanes.step(&mut card, vec![admit(0, 3000, 4, 5), admit(1, 2000, 5, 5)], &[], Default::default()).unwrap();
        while card.staged.0.is_none() {
            lanes.step(&mut card, vec![], &[], Default::default()).unwrap();
        }
        let (held, _) = card.staged.0.unwrap();
        let other = 1 - held;
        let r = lanes.step(&mut card, vec![], &[other], Default::default()).unwrap();
        assert!(r.dones.iter().any(|d| d.0 == other && d.1.stopped_by_cancel));
        assert!(card.staged.0.is_some_and(|(l, _)| l == held));
        // Clearing every lane leaves nothing staged or held.
        lanes.clear(&mut card);
        assert_eq!((lanes.busy(), card.staged), (0, Staging::default()));
        lanes.step(&mut card, vec![admit(0, 600, 6, 2), admit(1, 600, 6, 2)], &[], Default::default()).unwrap();
    }

    #[test]
    fn a_lane_admitted_while_busy_is_refused() {
        let mut card = MockCard::new(2, 4096, true);
        let mut lanes = LaneLoop::new(&card);
        lanes.step(&mut card, vec![admit(0, 900, 1, 5)], &[], Default::default()).unwrap();
        assert!(lanes.step(&mut card, vec![admit(0, 10, 2, 5)], &[], Default::default()).is_err());
        let mut card = MockCard::new(2, 4096, true);
        let mut lanes = LaneLoop::new(&card);
        assert!(lanes.step(&mut card, vec![admit(2, 10, 2, 5)], &[], Default::default()).is_err());
    }
}

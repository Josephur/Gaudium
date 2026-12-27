//! Generalized continuous-batching Direct-SCAL engine for Muse Glimmer 1.5 30B (BF16, LBF16 or FP8 dense weights).
//! Supports ANY lane count `B in 1..=64` and per-lane contexts from 512 tokens (multiples of 512):
//! Single-shot lanes use at most `MAX_BF16_K` (8,192) keys. Packed weights, drafting and long
//! contexts always use the shared paged attention of `engine::direct_pages::row_pipe`.
//! Greedy + temperature/top-k/top-p sampling and continuous batching (interleaved per-lane
//! prompt + decode rows) for high-throughput DSpine trajectory generation.
use crate::engine::direct_abi::leak_slice;
use crate::engine::direct_windows::Stager;
use super::super::vision::card::CardVision;
use super::{
    abi::{space, Program, Sig, Texts},
    catalog::{
        Fp8Slots, Slots, MG_ATTN_GATE_BATCH_FP8_PIN, MG_ATTN_GATE_BATCH_PIN,
        MG_ATTN_PREP_BATCH_PIN, MG_EMBED_PIN,
        MG_LOGIT_SOFTCAP_PIN, MG_POST_NORM_ADD_PIN, MG_RMSNORM_FP8_PIN, MG_RMSNORM_PIN,
        MG_SOFTMAX_BATCH_PIN, MG_SWIGLU_FP8_PIN, MG_SWIGLU_PIN,
    },
    engine::{add_taps, add_vision, image_spec, vision_tower, Early, Vision},
    is_full_layer, kernels_dir,
    joint::{self, tap_views, Drafts, JointLayout, JointPlan, Making, Wide, MAX_JOINT_LANES},
    layout::{Drafter, Formats, Kept as Planes, ModelLayout, Numbers, Retain, PF_PAGE, PF_PAGES},
    product::Dense,
    runtime::{
        attn_prep_vp_nope_args, attn_prep_vp_rope_views, load_fp8_files, load_h6, place_sram,
        Lbf16Source, PackedStep, prepare_prefill_dags_with, run_prefill_tile, upload_all_weights, upload_layer,
        upload_shared, zero_spans, head_norm, Readout, PrefillDags, Tapping, ZERO_TILE,
    },
    prompt, spec, taps, Result, ATTN_SCALE, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX, N_KV_HEADS,
    N_LAYERS, OUT_MULT, POST_NORM_EPS, PREFILL_ROWS, QK_SCALE, Q_DIM, RMS_EPS, ROWS, SLIDING_WINDOW,
    SOFTCAP, SWA_RING, TAP_LAYERS, VOCAB, VOCAB_PAD,
};
use crate::engine::fp8_onescale::Fp8Files;
use crate::{
    dfusion::BatchTeacher,
    engine::{direct_batch_pick::Lane, direct_close::release_and_close, direct_image::{image_ids, image_runs, ImageLimits}, direct_lanes::{pool_note, run_with_params, Ask, LaneEngine, LaneKeep, LaneLoop, LaneProgress, LaneStage, Refused, StagePairs, Stride, Verified}, direct_files::{self, Files}, direct_host::{self, Copies, HostSide}, direct_pages::row_pipe::{self, RowMask, RowPageKernels, RowPageTexts, RowPipeline, RowUnit}, direct_load::{check_stop, packing::load_threads, Card, WeightFiles}, direct_owner::load_failed, direct_prefix::slot_bytes, direct_refusal::{settled, Ended, Held}, direct_row_list, direct_select::SelectTexts, direct_state::{FileKey, PromptState}, direct_steer::{self, SteerKernel, SteerPlan, SteerRuntime, SteerSpans, SteerText, DOSE_CELL_BYTES}, direct_trace::{self, run_one}, direct_vit::{DirectVit, Tower}, lane_media::{EncoderThread, Fault, LaneEncoder, LaneImages, LaneInputs}, lane_reuse::{Kept, Shelves}, fp8_onescale::sidx, insight::direct::{lanes::{LaneEvent, LaneTaps, StepPlanes}, stock, DirectPlan, VerifiedArcs}, EngineConfig},
    model_spec::ModelSpec,
    safetensors::SafetensorsStore,
    tokenizer::Tokenizer,
    vision::{PreparedImage, VisionSpec},
};
use crate::engine::shared::prefix_cache::{ImageId, PrefixStats};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Coefficients,
        Element::{Bf16, Fp8_143, F32, I32},
        Operand::{Input, Output},
        H6_VERSION,
    },
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm, MAX_BF16_K};
use std::{
    io::{BufWriter, Write},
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

/// What a load of several lanes is planned from: by the process that admits it, and by its worker.
#[derive(Clone)]
pub(crate) struct LaneLoad {
    lanes: u32,
    max_ctx: u32,
    formats: Formats,
    no_cache: bool,
    /// What the lanes keep of their prompts.
    kept: LaneKeep,
    /// The lanes take images; the encoder is this one on the card (`None`: it is on the host).
    images: Option<Option<Tower>>,
    /// Optional activation steering target layer (`None` when `--steer` is off).
    steer_layer: Option<usize>,
    /// The drafter of the lanes.
    drafter: Drafter,
    /// The planes the layout keeps for the readers of a step, and the HBM those allocate behind it
    /// (`None`: nothing reads a step).
    read: Option<(Retain, u64)>,
}

impl LaneLoad {
    /// `profile`: whether the load is given a staged NIC profile.
    pub(crate) fn of(cfg: &EngineConfig, profile: bool) -> std::result::Result<Self, String> {
        let steer_layer = super::engine::steer_plan_of(cfg)?.map(|s| s.layer);
        let load = Self { steer_layer, ..Self::shape(cfg, super::engine::formats_of(cfg)?)? };
        let taps = load.taps(cfg, profile)?;
        load.read_by(taps.as_ref())
    }

    /// The lanes, their drafter and their images, which decide how they attend ([`Self::attn`]).
    pub(super) fn shape(cfg: &EngineConfig, formats: Formats) -> std::result::Result<Self, String> {
        let images = if cfg.vision_max_patches > 0 { Some(vision_tower(cfg)?) } else { None };
        let (mode, _) = super::engine::mode_of(cfg)?;
        let drafter = super::engine::drafter_of(cfg, mode);
        Ok(Self { images, drafter, no_cache: cfg.no_cache, ..Self::text(cfg.lanes as u32, cfg.max_ctx as u32, formats, LaneKeep::of(cfg, KV_CHUNK.into())) })
    }

    fn text(lanes: u32, max_ctx: u32, formats: impl Into<Formats>, kept: LaneKeep) -> Self {
        Self { lanes, max_ctx, formats: formats.into(), no_cache: false, kept, images: None, steer_layer: None, drafter: Drafter::Absent, read: None }
    }

    /// What reads the lanes' steps, with the probes `cfg` names.
    pub(super) fn taps(&self, cfg: &EngineConfig, profile: bool) -> std::result::Result<Option<DirectPlan>, String> {
        let each = if self.drafter.present() { ROWS } else { 1 };
        taps::plan_lanes(cfg.kv_dtype, self.max_ctx.into(), self.lanes.into(), each.into(), self.key_rows()?, cfg.probes_file.as_deref(), profile)
    }

    fn read_by(self, taps: Option<&DirectPlan>) -> std::result::Result<Self, String> {
        let read = taps.map(|plan| Ok::<_, String>((taps::retain(plan), taps::workspace_bytes(Some(plan))?))).transpose()?;
        Ok(Self { read, ..self })
    }

    /// The rows of a run of keys of one KV head in a lane's full-attention caches.
    // TODO(rusty-bends-overhaul): a lane's keys are whole runs of so many rows, head after head.
    fn key_rows(&self) -> std::result::Result<u64, String> {
        Ok(match self.attn()? {
            LaneAttn::Single => self.max_ctx.into(),
            LaneAttn::Paged { .. } => KV_CHUNK.into(),
        })
    }

    /// HBM of the readers.
    fn read_bytes(&self) -> u64 {
        self.read.map_or(0, |(_, bytes)| bytes)
    }

    /// How the lanes attend. Images come in with the prompt tiles, which paged lanes alone have, and so do
    /// the prompt's rows for a drafter.
    // TODO(rusty-bends-overhaul): packed projections, images, drafting and FP8 caches require the paged programs.
    pub(crate) fn attn(&self) -> std::result::Result<LaneAttn, String> {
        if self.drafter.present() && self.lanes > MAX_JOINT_LANES {
            return Err(format!("at most {MAX_JOINT_LANES} Muse Glimmer lanes draft together, got {}: serve fewer lanes, or no drafter", self.lanes));
        }
        lane_context_with(self.lanes, self.max_ctx.into(), self.formats.weights.is_lbf16() || self.formats.cache.values8() || self.images.is_some() || self.drafter.present() || short_lanes_paged(self.lanes))
    }

    fn layout(&self, base: u64, capacity: u64) -> Result<BatchLayout> {
        let layout = BatchLayout::build_attn(base, capacity, self.lanes, self.max_ctx, self.formats, self.attn()?, self.steer_layer, self.drafter)?;
        match self.read {
            Some((retain, _)) => layout.tapped(retain)?,
            None => layout,
        }
        .drafting(self.read.map(|r| r.0))?
        .keeping(self.kept)
    }

    /// Whether the planned lanes hold FP8 values.
    #[cfg(test)]
    pub(super) fn plans_values8(&self) -> bool {
        self.planned().unwrap().model.is_some_and(|m| m.cache.values8())
    }

    /// The layout at an address no card has given it yet.
    fn planned(&self) -> Result<BatchLayout> {
        self.layout(0x1001_6000_8000_0000, 256 << 30)
    }

    /// Weights and scratch of the encoder, which it allocates behind the layout (`None`: it is not on
    /// the card).
    fn encoder(&self) -> Result<Option<[u64; 2]>> {
        self.images.iter().flatten().next().map(DirectVit::hbm_split).transpose()
    }

    /// HBM the load reserves.
    pub(crate) fn bytes(&self) -> std::result::Result<u64, String> {
        Ok(self.report()?.1)
    }

    /// That HBM by part.
    // TODO(rusty-bends-overhaul): the parts add up to the total, and the encoder adds what it takes
    // and changes no other part.
    pub(crate) fn report(&self) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
        report_of(&self.planned().map_err(|e| e.to_string())?, self.encoder().map_err(|e| e.to_string())?, self.read_bytes())
    }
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

pub(super) fn dyn_prog(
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
        2 => validate_batch_tpc_outputs::<2>,
        3 => validate_batch_tpc_outputs::<3>,
        _ => panic!("unsupported batch TPC output count {n_out}"),
    };
    let ops: &'static [g2cf_exec::tpc::Operand] = leak_slice(entries.iter().map(|(op, _)| *op).collect::<Vec<_>>());
    let dims_vec: Vec<&'static [u32]> = entries
        .into_iter()
        .map(|(_, d)| leak_slice(d))
        .collect();
    let dims: &'static [&'static [u32]] = leak_slice(dims_vec);
    let sc: &'static [u32] = leak_slice(scalars);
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
            vec![sidx::MLP_GATE, sidx::ACT, 0],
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
    let (list_operands, list_scalars) = direct_row_list::operands(VOCAB_PAD, lanes);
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
            space([INTER / 256, lanes, 1, 1, 1], [INTER / 256, sb, 1, 1, 1]),
            vec![0],
            vec![(Input(Bf16), vec![INTER, lanes]), (Input(Bf16), vec![INTER, lanes]), (Output(Bf16), vec![INTER, lanes])],
        ),
        dyn_prog(
            "mg_logit_softcap_gaudi2.o", MG_LOGIT_SOFTCAP_PIN,
            space([VOCAB_PAD / 256, lanes, 1, 1, 1], [VOCAB_PAD / 256, sb, 1, 1, 1]),
            vec![OUT_MULT_BITS, SOFTCAP_BITS, VOCAB as u32, 0],
            vec![(Input(Bf16), vec![VOCAB_PAD, lanes]), (Output(Bf16), vec![VOCAB_PAD, lanes])],
        ),
        dyn_prog(
            direct_row_list::FILE, direct_row_list::ROW_LIST_PIN,
            space([lanes, 1, 1, 1, 1], [sb, 1, 1, 1, 1]),
            list_scalars,
            list_operands,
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
    /// The rings behind each kept prompt position of the lanes, a lane's one after another, and then
    /// one of each shelf ([`Self::keeping`]).
    kept: Vec<Span>,
    /// The K and V chunks of the full-attention layers of each shelf ([`LaneKeep`]).
    shelves: Vec<Vec<(Span, Span)>>,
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
    head_input: Option<Span>,
    logits_raw: Span,
    logits_out: Span,
    /// The list of the best scores of each lane's row.
    lists: Span,
    fp8: Option<BatchFp8Scratch>,
    /// Optional activation steering (`(trigger_layer, spans, batch_steer_out)`).
    steer: Option<(usize, SteerSpans, Span)>,
    steer_weight_bytes: u64,
    steer_scratch_bytes: u64,
    /// The planes a step leaves whole for its readers: the rows of all lanes, one behind the other.
    planes: Option<Planes>,
    pub(super) plane_bytes: u64,
    /// Of lanes that draft: each lane's drafter rings, one lane behind the other as in `lane_rings`, and
    /// where the rows of their drafted steps lie.
    draft: Option<(Span, JointLayout)>,
    pub(super) draft_scratch_bytes: u64,
}

impl BatchLayout {
    /// Actual row operands for the offline packed program encoder.
    #[cfg(test)]
    pub(super) fn packed_rows(base: u64, lanes: u32, joint: bool) -> Result<([Span; 4], [Span; 7])> {
        let formats = Formats { weights: super::layout::WeightMode::Lbf16, ..Formats::BF16 };
        let drafter = if joint { Drafter::Fp8 } else { Drafter::Absent };
        let load = LaneLoad { drafter, ..LaneLoad::text(lanes, KV_CHUNK, formats, LaneKeep::default()) };
        let l = load.layout(base, 96 << 30)?;
        if let Some((_, j)) = &l.draft {
            let r = &j.all.block;
            Ok(([r.nrm_a, r.q_buf, r.kv_buf, r.gate_buf],
                [r.ao_flat, r.o_buf, r.nrm_b, r.mlp_gate, r.mlp_up, r.mlp_act, r.mlp_down]))
        } else {
            Ok(([l.nrm_a, l.q_buf, l.kv_buf, l.gate_buf],
                [l.ao_flat, l.o_buf, l.nrm_b, l.mlp_gate, l.mlp_up, l.mlp_act, l.mlp_down]))
        }
    }

    #[allow(dead_code)]
    pub(super) fn required_hbm_bytes(lanes: u32, max_ctx: u32) -> Result<u64> {
        Self::required_hbm_bytes_mode(lanes, max_ctx, Formats::BF16)
    }

    pub(super) fn required_hbm_bytes_mode(lanes: u32, max_ctx: u32, formats: impl Into<Formats>) -> Result<u64> {
        let dummy = Self::build_mode(0x1001_6000_8000_0000, 256 << 30, lanes, max_ctx, formats)?;
        Ok(dummy.total_bytes.next_multiple_of(4096))
    }

    /// The layout with the kept prompt positions and the shelves of `keep` behind everything else:
    /// what a prompt goes on from is the rows of a lane's paged caches, which later rows never write
    /// over, and a copy of its rings, which they do. A shelf has both for one prompt. A single-shot
    /// layout reads no tiles and keeps none.
    // TODO(rusty-bends-overhaul): the places are disjoint, past every other span of the layout, and
    // each holds a lane's ring block or whole chunks of its paged caches.
    fn keeping(mut self, keep: LaneKeep) -> Result<Self> {
        let Some(m) = self.model.as_ref().filter(|_| keep.slots > 0) else { return Ok(self) };
        // One chunk of K and of V of every full layer, in the order of the shelves. A chunk that cannot be
        // read ends the list, and is the refusal once the sizes before it have had theirs.
        let (mut chunk_bytes, mut unread) = (Vec::new(), None);
        'layers: for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
            let layer = &m.layers[l];
            for chunk in [layer.k_chunk(0), layer.v_chunk(0)] {
                match chunk {
                    Ok(chunk) => chunk_bytes.push(chunk.bytes()),
                    Err(e) => {
                        unread = Some(e);
                        break 'layers;
                    }
                }
            }
        }
        let plan = keep.retention(self.lanes.into(), slot_bytes(&m.rings), KV_CHUNK.into(), &chunk_bytes)?;
        let held = (0..chunk_bytes.len()).map(|cache| plan.cache_bytes(cache)).collect::<std::result::Result<Vec<u64>, _>>()?;
        if let Some(e) = unread {
            return Err(e);
        }
        let sizes: Vec<(u64, u64)> = held.chunks_exact(2).map(|kv| (kv[0], kv[1])).collect();
        let bytes = plan.packed_bytes()?;
        let all = Arena::hbm(self.base + self.total_bytes, bytes)?.backing();
        let mut at = 0;
        let mut take = |bytes: u64| -> Result<Span> {
            at += bytes;
            Ok(all.subspan(at - bytes, bytes)?)
        };
        self.kept = plan.states(&mut take)?;
        self.shelves = (0..keep.shelves)
            .map(|_| sizes.iter().map(|&(k, v)| Ok((take(k)?, take(v)?))).collect())
            .collect::<Result<_>>()?;
        self.total_bytes = (self.total_bytes + bytes).next_multiple_of(4096);
        Ok(self)
    }

    /// The layout with the planes `retain` names behind it, which its steps then write instead of the
    /// ones every layer shares. (Called before [`Self::keeping`].)
    // TODO(rusty-bends-overhaul): every other span of the layout stays where it is without them.
    fn tapped(mut self, retain: Retain) -> Result<Self> {
        let b = u64::from(self.lanes);
        let mut arena = Arena::hbm(self.base + self.total_bytes, 64 << 30)?;
        let mut end = self.base + self.total_bytes;
        let bytes = [b * u64::from(HIDDEN) * 2, self.q_grouped.bytes()];
        self.planes = Some(Planes::take(retain, bytes, |bytes| {
            let span = arena.persistent(bytes, CACHE_LINE)?;
            end = end.max(span.address() + span.bytes());
            Ok(span)
        })?);
        let total = (end - self.base).next_multiple_of(4096);
        self.plane_bytes = total - self.total_bytes;
        self.total_bytes = total;
        Ok(self)
    }

    /// The layout with the drafter's rings and the drafted steps of every lane behind it, where its one-lane
    /// layout has a drafter. `retain`: the planes such a step leaves whole too. (Called behind
    /// [`Self::tapped`] and before [`Self::keeping`].)
    // TODO(rusty-bends-overhaul): every other span of the layout stays where it is without them.
    fn drafting(mut self, retain: Option<Retain>) -> Result<Self> {
        let Some(m) = self.model.as_ref().filter(|m| m.draft.present) else { return Ok(self) };
        let (first, each) = (self.base + self.total_bytes, m.rings[1].bytes());
        let (mut arena, mut end) = (Arena::hbm(first, 64 << 30)?, first);
        let mut take = |bytes: u64| -> Result<Span> {
            let span = arena.persistent(bytes, CACHE_LINE)?;
            end = end.max(span.address() + span.bytes());
            Ok(span)
        };
        let all = take(u64::from(self.lanes) * each)?;
        let rings = (0..u64::from(self.lanes)).map(|lane| Ok(all.subspan(lane * each, each)?)).collect::<Result<Vec<_>>>()?;
        let joint = JointLayout::build(m, self.lanes, take, |l, lane| self.lane_cache(l, lane), &rings, retain)?;
        self.draft_scratch_bytes = (end - first).next_multiple_of(4096) - all.bytes();
        self.total_bytes += self.draft_scratch_bytes + all.bytes();
        self.draft = Some((all, joint));
        Ok(self)
    }

    /// Bytes of the drafter's rings of all lanes.
    fn draft_ring_bytes(&self) -> u64 {
        self.draft.as_ref().map_or(0, |(rings, _)| rings.bytes())
    }

    /// A place of a kept position as the rings it holds: the target's, and the drafter's behind them.
    fn rings_in(&self, place: Span) -> Result<Vec<Span>> {
        let mut at = 0;
        let rings = self.model.iter().flat_map(|m| &m.rings).map(|r| {
            at += r.bytes();
            Ok(place.subspan(at - r.bytes(), r.bytes())?)
        });
        rings.collect()
    }

    /// The name of the weights' format.
    pub(super) fn precision(&self) -> &'static str {
        self.model.as_ref().map_or(if self.fp8.is_some() { "FP8" } else { "BF16" }, ModelLayout::precision)
    }

    fn method(&self, drafting: bool) -> &'static str {
        let packed = self.model.as_ref().is_some_and(|m| m.lbf16.is_some());
        match (packed, self.fp8.is_some(), drafting) {
            (true, _, true) => "direct-batch-lbf16-dflash2",
            (true, _, false) => "direct-batch-lbf16",
            (_, true, true) => "direct-batch-fp8-dflash2",
            (_, true, false) => "direct-batch-fp8",
            (_, _, true) => "direct-batch-dflash2",
            (_, _, false) => "direct-batch",
        }
    }

    /// The planes that a step of `each` rows a lane leaves.
    fn planes_of(&self, each: u32) -> Option<Planes> {
        match (&self.draft, each) {
            (_, 1) => self.planes,
            (Some((_, joint)), ROWS) => joint.all.block.kept,
            _ => None,
        }
    }

    /// The layout of the drafted steps lane `lane` takes alone (none where it takes those of all lanes).
    pub(super) fn own(&self, lane: usize) -> Option<&ModelLayout> {
        self.draft.as_ref().filter(|_| self.steer.is_none()).and_then(|(_, joint)| joint.own.get(lane))
    }

    /// Whether the lanes draft.
    pub(super) fn drafts(&self) -> bool {
        self.draft.is_some()
    }

    /// The output rows of layer `unit`, `each` of every lane, if such a step leaves them.
    pub(super) fn kept_rows(&self, unit: usize, each: u32) -> Option<Span> {
        self.planes_of(each).and_then(|p| p.output(unit))
    }

    /// Each lane's query block of layer `unit`, if a step of `each` rows a lane leaves them.
    // TODO(rusty-bends-overhaul): block `b` is the one lane `b`'s attention reads.
    pub(super) fn kept_queries(&self, unit: usize, each: u32) -> Result<Option<Vec<Span>>> {
        let Some(all) = self.planes_of(each).and_then(|p| p.query(unit)) else { return Ok(None) };
        let each = all.bytes() / u64::from(self.lanes);
        let of = (0..u64::from(self.lanes)).map(|lane| Ok(all.subspan(lane * each, each)?));
        of.collect::<Result<_>>().map(Some)
    }

    /// Where layer `l` writes its grouped queries: a kept block, or the one the other layers share.
    fn queries(&self, l: usize) -> Span {
        self.planes.and_then(|p| p.query(l)).unwrap_or(self.q_grouped)
    }

    /// The layout of the load's one-lane programs, which read every prompt in tiles.
    pub(super) fn staging(&self) -> Option<&ModelLayout> {
        self.model.as_ref()
    }

    /// Kept positions of a lane.
    fn slots(&self) -> usize {
        (self.kept.len() - self.shelves.len()) / self.lanes as usize
    }

    /// Bytes of the shelves: their chunks and their rings.
    fn shelf_bytes(&self) -> u64 {
        let rings = slot_bytes(&self.kept[self.kept.len() - self.shelves.len()..]);
        rings + self.shelves.iter().flatten().map(|(k, v)| k.bytes() + v.bytes()).sum::<u64>()
    }

    /// What the prompts leave, at the caches `of` names, one pair a full-attention layer (`None`: the layout
    /// stages no prompt).
    fn state_at(&self, of: impl Iterator<Item = Result<(Span, Span)>>, rings: bool) -> Result<Option<PromptState>> {
        let Some(m) = &self.model else { return Ok(None) };
        let (k, v): (Vec<Span>, Vec<Span>) = of.collect::<Result<Vec<_>>>()?.into_iter().unzip();
        prompt::state(m).at(&[k, v].concat(), if rings { &m.rings } else { &[] }).map(Some)
    }

    /// Each lane's state, its own full-attention caches among it, and the places of its kept positions.
    fn lane_states(&self) -> Result<Vec<(PromptState, Vec<Span>)>> {
        let slots = self.slots();
        let mut out = Vec::new();
        for lane in 0..self.lanes {
            let caches = (0..N_LAYERS).filter(|&l| is_full_layer(l)).map(|l| self.lane_cache(l, lane));
            let Some(state) = self.state_at(caches, true)? else { return Ok(Vec::new()) };
            out.push((state, self.kept.iter().skip(lane as usize * slots).take(slots).copied().collect()));
        }
        Ok(out)
    }

    /// The staging's rings and their place, of each kept position.
    fn kept_pairs(&self) -> Result<Vec<Vec<(Span, Span)>>> {
        let Some(m) = &self.model else { return Ok(Vec::new()) };
        self.kept.iter().map(|&place| Ok(m.rings.iter().copied().zip(self.rings_in(place)?).collect())).collect()
    }

    #[allow(dead_code)]
    pub(super) fn build(base: u64, capacity: u64, lanes: u32, max_ctx: u32) -> Result<Self> {
        Self::build_mode(base, capacity, lanes, max_ctx, Formats::BF16)
    }

    pub(super) fn build_mode(
        base: u64,
        capacity: u64,
        lanes: u32,
        max_ctx: u32,
        formats: impl Into<Formats>,
    ) -> Result<Self> {
        Self::build_mode_steer(base, capacity, lanes, max_ctx, formats, None)
    }

    pub(super) fn build_mode_steer(
        base: u64,
        capacity: u64,
        lanes: u32,
        max_ctx: u32,
        formats: impl Into<Formats>,
        steer_layer: Option<usize>,
    ) -> Result<Self> {
        let load = LaneLoad::text(lanes, max_ctx, formats, LaneKeep::default());
        Self::build_attn(base, capacity, lanes, max_ctx, load.formats, load.attn()?, steer_layer, Drafter::Absent)
    }

    /// [`Self::build_mode`] with the attention `lane_context` chose given.
    #[allow(clippy::too_many_arguments)]
    fn build_attn(
        base: u64,
        capacity: u64,
        lanes: u32,
        max_ctx: u32,
        formats: impl Into<Formats>,
        attn: LaneAttn,
        steer_layer: Option<usize>,
        drafter: Drafter,
    ) -> Result<Self> {
        struct Alloc { ar: Arena, base: u64, used: u64 }
        impl Alloc {
            fn take(&mut self, bytes: u64) -> Result<Span> {
                let sp = self.ar.persistent(bytes, CACHE_LINE)?;
                self.used = self.used.max((sp.address() - self.base) + sp.bytes());
                Ok(sp)
            }
        }
        let formats = formats.into();
        let fp8 = formats.fp8();
        let mut al = Alloc { ar: Arena::hbm(base, capacity)?, base, used: 0 };
        // TODO(rusty-bends-overhaul): a paged layout's one-lane layout is built at `base` and the
        // batched spans follow it, so the two never overlap.
        let model = match attn {
            LaneAttn::Paged { .. } => {
                let m = ModelLayout::build_for_ctx_steer(base, capacity, drafter, formats, None, max_ctx, steer_layer)?;
                al.take(m.total_bytes)?;
                Some(m)
            }
            // TODO(rusty-bends-overhaul): a single-shot program has only BF16 cache operands.
            LaneAttn::Single if formats.weights.is_lbf16() => return Err("LBF16 requires paged attention".into()),
            LaneAttn::Single if formats.cache.values8() => return Err("FP8 caches require paged attention".into()),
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
                al.take(vpad * h * if formats.head_fp8 { 1 } else { 2 })?,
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
            // [256, 4096, 4 chunks] have the bytes of b * 2 * full_keys * 128 elements each, both
            // in the format of the one-lane layout, whose programs write and copy it.
            let (k_cache, v_cache) = match (&model, lane_rings) {
                (Some(m), Some(block)) if !is_full_layer(l) => {
                    let st = &m.layers[l];
                    (ring_in(m, block, st.k_cache)?, ring_in(m, block, st.v_cache)?)
                }
                _ => {
                    let kv_len = if is_full_layer(l) { full_keys } else { ring };
                    let k_bytes = model.as_ref().map_or(nkv * kv_len * dh * 2, |m| m.layers[l].k_cache.bytes());
                    let v_bytes = model.as_ref().map_or(k_bytes, |m| m.layers[l].v_cache.bytes());
                    (al.take(b * k_bytes)?, al.take(b * v_bytes)?)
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
                cache: model.as_ref().map_or(Numbers::Bf16, |m| m.cache),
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
        // TODO(rusty-bends-overhaul): each lane writes exactly its grouped Q column in the key width.
        let q_grouped = al.take(b * nkv * 16 * dh * model.as_ref().map_or(2, |m| m.cache.query().bytes()))?;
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
        // TODO(rusty-bends-overhaul): one FP8 activation per hidden column per lane, BF16 logits in both modes.
        let head_input = formats.head_fp8.then(|| al.take(b * h)).transpose()?;
        let logits_raw = al.take(b * vpad * 2)?;
        let logits_out = al.take(b * vpad * 2)?;
        let lists = al.take(b * direct_row_list::LIST_BYTES)?;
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
        // 4. Optional activation steering (`--steer`), laid out after everything else so
        //    unsteered layouts are byte-for-byte identical.
        // TODO(rusty-bends-overhaul): steered spans are disjoint from every other span, cache-line
        // aligned, and `steer_weight_bytes + steer_scratch_bytes` equals the exact delta over an
        // unsteered layout (up to 4 KiB page rounding).
        let (steer, steer_weight_bytes, steer_scratch_bytes) = match steer_layer {
            None => (None, 0, 0),
            Some(sl) => {
                if sl >= N_LAYERS {
                    return Err(format!("steering layer {sl} >= {N_LAYERS}").into());
                }
                let (r, prefill_dose, sw_bytes, base_sc_bytes) = match &model {
                    Some(m) => {
                        let ms = m.steer.as_ref().ok_or("paged steering layout missing one-lane steer")?;
                        (ms.spans.r, Some(ms.spans.doses), m.steer_weight_bytes, m.steer_scratch_bytes)
                    }
                    None => {
                        let sw0 = al.used;
                        let r = al.take((h * 4).next_multiple_of(CACHE_LINE))?;
                        (r, None, al.used - sw0, 0)
                    }
                };
                let ss0 = al.used;
                let doses = al.take((b * DOSE_CELL_BYTES).next_multiple_of(CACHE_LINE))?;
                let steer_out = al.take((b * h * 2).next_multiple_of(CACHE_LINE))?;
                let ss_added = al.used - ss0;
                let spans = SteerSpans {
                    r,
                    doses,
                    out: Some(steer_out),
                    prefill_dose,
                    lanes,
                };
                (Some((sl, spans, steer_out)), sw_bytes, base_sc_bytes + ss_added)
            }
        };
        let (staging_bytes, prefill_bytes) = model.as_ref().map_or((0, 0), |m| {
            (
                m.kv_bytes,
                m.total_bytes - m.weight_bytes - m.kv_bytes - m.draft_bytes - m.steer_weight_bytes - m.steer_scratch_bytes,
            )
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
            kept: Vec::new(),
            shelves: Vec::new(),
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
            head_input,
            logits_raw,
            logits_out,
            lists,
            fp8: fp8_scratch,
            steer,
            steer_weight_bytes,
            steer_scratch_bytes,
            planes: None,
            plane_bytes: 0,
            draft: None,
            draft_scratch_bytes: 0,
        })
    }

    fn residual(&self, idx: usize) -> Span {
        Planes::residual(&self.planes, idx, self.res)
    }

    fn layer_io(&self, layer: usize) -> (Span, Span, Span) {
        let inp = match self.steer {
            Some((sl, _, steer_out)) if layer == sl + 1 => steer_out,
            _ => self.residual(2 * layer),
        };
        (inp, self.residual(2 * layer + 1), self.residual(2 * layer + 2))
    }

    fn final_residual(&self) -> Span {
        match self.steer {
            Some((sl, _, steer_out)) if sl + 1 == N_LAYERS => steer_out,
            _ => self.residual(2 * (N_LAYERS - 1) + 2),
        }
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
    pub(super) fn lane_cache(&self, layer: usize, lane: u32) -> Result<(Span, Span)> {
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
        let own = |all: Span| {
            let bytes = all.bytes() / u64::from(self.lanes);
            all.subspan(u64::from(lane) * bytes, bytes)
        };
        Ok((own(ls.k_cache)?, own(ls.v_cache)?))
    }

    /// `[128, 4096]` K page `page` of chunk `chunk`, KV head `head`, in a paged lane cache.
    fn k_page(&self, layer: usize, lane: u32, chunk: u32, head: u32, page: u32) -> Result<Span> {
        // TODO(rusty-bends-overhaul): staged and permanent pages have identical head and page strides.
        let m = self.model.as_ref().ok_or("K pages of a single-shot layout")?;
        let page_bytes = m.pages.stage_k_page(0, 0)?.bytes();
        let head_bytes = page_bytes * PF_PAGES as u64;
        let at = (u64::from(chunk) * u64::from(N_KV_HEADS) + u64::from(head)) * head_bytes
            + u64::from(page) * page_bytes;
        Ok(self.lane_cache(layer, lane)?.0.subspan(at, page_bytes)?)
    }

    /// `[256, 4096]` paired V page `page` of chunk `chunk` in a paged lane cache.
    fn v_page(&self, layer: usize, lane: u32, chunk: u32, page: u32) -> Result<Span> {
        let m = self.model.as_ref().ok_or("V pages of a single-shot layout")?;
        let page_bytes = m.pages.stage_v_page(0)?.bytes();
        let at = (u64::from(chunk) * PF_PAGES as u64 + u64::from(page)) * page_bytes;
        Ok(self.lane_cache(layer, lane)?.1.subspan(at, page_bytes)?)
    }

    /// Views of lane `lane`'s one-row prep in layer `l` of a paged layout: its Q and KV columns,
    /// its line, its grouped query rows and its K and V caches.
    // TODO(rusty-bends-overhaul): a lane's prep views are its own column, line, query rows and
    // caches, disjoint from every other lane's.
    fn prep_views(&self, l: usize, lane: u32) -> Result<[Span; 6]> {
        let pg = self.paged().ok_or("paged program on a single-shot layout")?;
        let q_lane = self.q_grouped.bytes() / u64::from(self.lanes);
        let (k, v) = self.lane_cache(l, lane)?;
        Ok([
            Self::column(self.q_buf, lane, Q_DIM, 2)?,
            Self::column(self.kv_buf, lane, 2 * KV_DIM, 2)?,
            pg.line(lane)?,
            self.queries(l).subspan(u64::from(lane) * q_lane, q_lane)?,
            k,
            v,
        ])
    }

    // TODO(rusty-bends-overhaul): each lane has one contiguous query group per KV head.
    fn query_head_bytes(&self) -> u64 {
        self.q_grouped.bytes() / u64::from(self.lanes * N_KV_HEADS)
    }

    /// Views of lane `lane`'s one-row gate in layer `l` of a paged layout: its F32 attention
    /// output, its gate column (the layer scale for FP8) and its o_proj input column.
    fn gate_views(&self, l: usize, lane: u32) -> Result<Vec<Span>> {
        let pg = self.paged().ok_or("paged program on a single-shot layout")?;
        let gate_col = Self::column(self.gate_buf, lane, Q_DIM, 2)?;
        Ok(match (self.fp8, self.layers[l].scale) {
            (Some(f), Some(sc)) => vec![pg.lane_out(lane)?, gate_col, sc, Self::column(f.ao_flat, lane, Q_DIM, 1)?],
            (None, None) => {
                let m = self.model.as_ref().ok_or("paged gate without scale layout")?;
                // TODO(rusty-bends-overhaul): only FP8 values need a scale input before the BF16 gate output.
                let out = Self::column(self.ao_flat, lane, Q_DIM, 2)?;
                if m.cache.values8() {
                    vec![pg.lane_out(lane)?, gate_col, m.layers[l].scale, out]
                } else {
                    vec![pg.lane_out(lane)?, gate_col, out]
                }
            }
            _ => return Err("batch precision and scale layout disagree".into()),
        })
    }

    /// `[128, SWA_RING]` K of KV head `head` in lane `lane`'s ring of sliding-window layer `layer`.
    fn k_ring_head(&self, layer: usize, lane: u32, head: u32) -> Result<Span> {
        // TODO(rusty-bends-overhaul): a lane ring contains one equal contiguous block per KV head.
        let ring = self.lane_cache(layer, lane)?.0;
        let head_bytes = ring.bytes() / u64::from(N_KV_HEADS);
        Ok(ring.subspan(u64::from(head) * head_bytes, head_bytes)?)
    }

    /// The K and V cache of full-attention layer `l` in `place`: a lane, or a shelf behind them.
    fn place_cache(&self, l: usize, place: u32) -> Result<(Span, Span)> {
        let Some(shelf) = place.checked_sub(self.lanes) else { return self.lane_cache(l, place) };
        let nth = (0..l).filter(|&l| is_full_layer(l)).count();
        Ok(*self.shelves.get(shelf as usize).and_then(|s| s.get(nth)).ok_or("a place outside the layout")?)
    }

    /// Pairs `(staging, lane)` of caches a staging copy moves between the one-lane staging caches
    /// and lane `lane` (a shelf behind the lanes has the chunks only): the block of every sliding-window ring, whole (`chunk = None`), or the
    /// 16,384-key chunk `chunk` of every full-attention layer. A copy of `rows` prompt rows takes the rings and the
    /// chunks `0..ceil(rows / 16384)`.
    // TODO(rusty-bends-overhaul): each pair has equal sizes, its staging side lies in the one-lane
    // layout's caches and its lane side in lane `lane`'s, and the pairs of the rings and of chunks
    // 0..n cover rows 0..n * 16384 of every cache.
    fn stage_pairs(&self, lane: u32, chunk: Option<u32>) -> Result<Vec<(Span, Span)>> {
        let m = self.model.as_ref().ok_or("a single-shot layout stages no lane")?;
        let mut pairs = Vec::new();
        if let Some(c) = chunk {
            for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
                let ((k, v), st) = (self.place_cache(l, lane)?, &m.layers[l]);
                for (chunk, own) in [(st.k_chunk(c as usize)?, k), (st.v_chunk(c as usize)?, v)] {
                    pairs.push((chunk, own.subspan(u64::from(c) * chunk.bytes(), chunk.bytes())?));
                }
            }
        }
        if chunk.is_none() {
            let rb = m.rings[0].bytes();
            let block = self.lane_rings.ok_or("a paged layout without its ring blocks")?;
            pairs.push((m.rings[0], block.subspan(u64::from(lane) * rb, rb)?));
            if let Some((all, _)) = &self.draft {
                let rb = m.rings[1].bytes();
                pairs.push((m.rings[1], all.subspan(u64::from(lane) * rb, rb)?));
            }
        }
        if pairs.iter().any(|(a, b)| a.bytes() != b.bytes()) {
            return Err("a staging copy changes size".into());
        }
        Ok(pairs)
    }

    /// Every lane cache of the layout, once each, and the drafter's rings of the lanes and of the staging.
    fn kv_spans(&self) -> Vec<Span> {
        let paged = self.lane_rings.is_some();
        let caches = self.layers.iter().enumerate().filter(|&(l, _)| !paged || is_full_layer(l));
        let drafter = self.draft.iter().flat_map(|(all, _)| [*all, self.model.as_ref().map_or(*all, |m| m.rings[1])]);
        caches.flat_map(|(_, ls)| [ls.k_cache, ls.v_cache]).chain(self.lane_rings).chain(drafter).collect()
    }

    /// Lane `lane`'s column of a `[width, B]` buffer of `elem` bytes.
    fn column(span: Span, lane: u32, width: u32, elem: u64) -> Result<Span> {
        let bytes = u64::from(width) * elem;
        Ok(span.subspan(u64::from(lane) * bytes, bytes)?)
    }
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

impl LayerDags {
    /// Every program, to be released.
    fn all(self) -> impl Iterator<Item = PreparedDag> {
        let (one, ring, chunks, post) = match self {
            Self::Whole(d) => (Some(d), vec![], vec![], None),
            Self::Ring(ring) => (None, ring, vec![], None),
            Self::Paged { pre, chunks, post } => (Some(pre), vec![], chunks, Some(post)),
        };
        one.into_iter().chain(ring).chain(chunks.into_iter().flatten()).chain(post)
    }
}

/// A paged engine's prompt reading: the one-lane 512-row prompt programs on the staging caches,
/// and the copies between those and each lane's own caches.
struct LanePrompts {
    dags: PrefillDags,
    stage: LaneStage,
    kept: Kept,
}

pub struct BatchEngine {
    /// The readers of the lanes' steps, when the load asked for any. (First: they let go of the card's
    /// memory before the session does.)
    taps: Option<LaneTaps>,
    /// Deferred tap binding executed after `open_images` so optional observatory copy/gather
    /// programs never take command pages away from the vision tower.
    pending_taps: Option<(DirectPlan, VerifiedArcs)>,
    session: DagSession,
    owner: crate::engine::direct_owner::Owner,
    hbm: ResidentBuffer,
    layout: BatchLayout,
    embed_dag: PreparedDag,
    layer_dags: Vec<LayerDags>,
    readout_dag: PreparedDag,
    eos_ids: Vec<u32>,
    prompts: Option<LanePrompts>,
    /// Optional per-lane activation steering runtime and host state (`--steer`; `None` on the off
    /// path so steering adds zero allocations and zero per-step work when disabled).
    steer: Option<(SteerRuntime, direct_steer::LaneSteerState)>,
    /// The image input (`None`: the lanes read text alone).
    pictures: Option<Pictures>,
    /// The drafted steps (`None`: the lanes do not draft).
    drafts: Option<Drafts>,
}

fn push(nodes: &mut Vec<Node>, op: Operation, after: Vec<usize>) -> usize {
    let id = nodes.len();
    nodes.push(Node { op, after });
    id
}

/// What the layer programs of one batched engine are built from.
struct Build<'a, 'k> {
    packed: Option<PackedStep<'a>>,
    texts: &'a Texts,
    bound: &'a super::abi::Bound<'k>,
    slots: [usize; 12],
    fp8_slots: Option<[usize; 4]>,
    /// A paged layout's one-lane programs: its per-lane preps and gates (and its prompt programs).
    single: Option<Slots>,
    layout: &'a BatchLayout,
    steer: Option<&'a SteerKernel<'k>>,
    /// The copy of a row of each lane, of lanes that draft.
    copy: Option<usize>,
}

impl Build<'_, '_> {
    fn tpc(&self, b: &DagBinder<'_>, slot: usize, views: &[Span]) -> Result<Operation> {
        let args = checked_args(self.texts.programs[slot], views)?;
        Ok(Operation::Tpc(self.bound.launch(b, slot, &args)?))
    }

    fn fp8(&self) -> bool {
        self.layout.fp8.is_some()
    }

    /// Input norm and the Q, KV and gate projections of layer `l`. Return the attention prep and gate dependencies.
    fn pre(&self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, l: usize) -> Result<(Vec<usize>, usize)> {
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
        if let Some(step) = self.packed {
            let deps = step.bind(b, l).pre(nodes, lanes, nrm_a_in, [layout.q_buf, layout.kv_buf, layout.gate_buf], &[n_norm])?;
            return Ok((deps, nodes.len() - 1));
        }
        let fp8 = self.fp8();
        let n_q = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, Q_DIM, nrm_a_in, ls.q_proj, layout.q_buf)?, vec![n_norm]);
        let n_kv = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, 512, nrm_a_in, ls.kv_proj, layout.kv_buf)?, vec![n_norm]);
        let n_gate = push(nodes, dense_nk_op(fp8, lanes, HIDDEN, Q_DIM, nrm_a_in, ls.gate_proj, layout.gate_buf)?, vec![n_norm]);
        Ok((vec![n_q, n_kv], n_gate))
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
        let after = if let Some(step) = self.packed {
            let residual = self.tpc(b, self.slots[3], &[layout.o_buf, ls.post_attn_norm, inp, mid])?;
            let norm = self.tpc(b, self.slots[1], &[mid, ls.pre_ff_norm, layout.nrm_b])?;
            let swi = self.tpc(b, self.slots[9], &[layout.mlp_gate, layout.mlp_up, layout.mlp_act])?;
            step.bind(b, l).post(nodes, lanes,
                [ao_in, layout.o_buf, nrm_b_in, layout.mlp_gate, layout.mlp_up, act_in, layout.mlp_down],
                &[n_agate], [residual, norm], swi)?
        } else {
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
            vec![n_md]
        };
        let mut done = push(nodes, self.tpc(b, self.slots[3], &[layout.mlp_down, ls.post_ff_norm, mid, out])?, after);
        let mut rows = out;
        if let (Some(sk), Some((sl, spans, steer_out))) = (self.steer, layout.steer) {
            if sl == l {
                done = push(
                    nodes,
                    sk.launch(b, [out, spans.r, spans.doses, steer_out], HIDDEN, 1, lanes)?,
                    vec![done],
                );
                rows = steer_out;
            }
        }
        // (what the drafter reads of the lanes' rows)
        if let (Some(copy), Some((_, joint)), Some(tap)) = (self.copy, &layout.draft, TAP_LAYERS.iter().position(|&t| t == l)) {
            push(nodes, self.tpc(b, copy, &tap_views(joint.step_taps, tap, rows)?)?, vec![done]);
        }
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
        let (deps, n_gate) = self.pre(b, &mut nodes, l)?;
        let n_prep = push(&mut nodes, self.tpc(b, prep_slot, &[
            layout.q_buf, layout.kv_buf, layout.cursors, layout.rope_cos, layout.rope_sin,
            layout.queries(l), ls.k_cache, ls.v_cache,
        ])?, deps);

        // Per-lane x per-KV-head MME Q@K^T (100% FP32 scores)
        let q_unit = 16u64 * u64::from(HEAD_DIM) * 2;
        let k_unit = u64::from(kv_len) * u64::from(HEAD_DIM) * 2;
        let sc_unit = 16u64 * u64::from(kv_len) * 4;
        let pr_unit = 16u64 * u64::from(kv_len) * 2;
        let n_heads = u64::from(lanes) * u64::from(N_KV_HEADS);
        // 2-wide MME pipeline (keeps both MME engines saturated while keeping node fan-in <= 3)
        let mut qk_tail = [None::<usize>; 2];
        for h_idx in 0..n_heads {
            let q_h = layout.queries(l).subspan(h_idx * q_unit, q_unit)?;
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
        let (deps, _) = self.pre(b, nodes, l)?;
        for lane in 0..layout.lanes {
            let [q_col, kv_col, line, q_out, k, v] = layout.prep_views(l, lane)?;
            let op = if is_full_layer(l) {
                let slot = single.attn_prep_vp_nope_t1;
                let args = attn_prep_vp_nope_args(
                    self.texts.programs[slot], 1, &[HEAD_DIM, ROWS_Q, N_KV_HEADS], model,
                    q_col, kv_col, line, model.layers[l].scale, q_out, k, v,
                )?;
                Operation::Tpc(self.bound.launch(b, slot, &args)?)
            } else {
                self.tpc(b, single.attn_prep_vp_rope_t1, &attn_prep_vp_rope_views(
                    model.cache.values8(), [q_col, kv_col, line, layout.rope_cos, layout.rope_sin], model.layers[l].scale, None, [q_out, k, v],
                ))?
            };
            push(nodes, op, deps.clone());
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
    /// `combine_vp`. Packed projections run separately. Otherwise the first program also holds
    /// the projections and preps, the last the gates and the MLP.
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
        if gi == 0 && self.packed.is_none() {
            marks.push((0, format!("layer {l} projections")));
            self.paged_pre(b, &mut nodes, l)?;
        }
        let (l0, n) = groups[gi];
        marks.push((nodes.len(), format!("layer {l} ring units of lanes {l0}..{}", l0 + n)));
        let q_head = layout.query_head_bytes();
        let mut pipe = RowPipeline::new(rk, ROWS_Q, HEAD_DIM, slots.scores, slots.probs)?;
        for lane in l0..l0 + n {
            let (_, v) = layout.lane_cache(l, lane)?;
            for head in 0..N_KV_HEADS {
                let (partial, stats) = pg.unit(l0, n, 0, lane, head)?;
                pipe.unit(b, &mut nodes, &RowUnit {
                    queries: layout.queries(l).subspan(u64::from(N_KV_HEADS * lane + head) * q_head, q_head)?,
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
                    block: None,
                }, None, None)?;
            }
        }
        pipe.finish(&mut nodes);
        let [part, stats, out] = pg.ring_group(l0, n)?;
        let n_comb = push(&mut nodes, row_pipe::combine_vp(b, rk, ROWS_Q, N_KV_HEADS * n, 1, part, stats, out)?, vec![]);
        if gi + 1 == groups.len() && self.packed.is_none() {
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
        let q_head = layout.query_head_bytes();
        let mut pipe = RowPipeline::new(rk, ROWS_Q, HEAD_DIM, slots.scores, slots.probs)?;
        let mut nodes = Vec::with_capacity(3 * (LANE_UNITS * u64::from(n)) as usize + 1);
        for page in 0..PF_PAGES as u32 {
            for lane in l0..l0 + n {
                for head in 0..N_KV_HEADS {
                    let (partial, stats) = pg.unit(l0, n, page, lane, head)?;
                    pipe.unit(b, &mut nodes, &RowUnit {
                        queries: layout.queries(l).subspan(u64::from(N_KV_HEADS * lane + head) * q_head, q_head)?,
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
                        block: None,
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
        Self::open_mode(model_dir, kernels_dir, h6_path, lanes, max_ctx, Formats::BF16, None, None)
    }

    pub(super) fn open_mode(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        lanes: u32,
        max_ctx: u32,
        formats: Formats,
        fp8: Option<&Fp8Files>,
        readout: Option<Readout>,
    ) -> Result<Self> {
        let load = LaneLoad::text(lanes, max_ctx, formats, LaneKeep::default());
        Self::open_with_parent(model_dir, &WeightFiles::open(model_dir, [])?, kernels_dir, h6_path, &load, fp8, readout, None, None, Tapping::none(), None, |_| Ok(()), &Ended::default())
    }

    /// The card with the lanes of `load`, which has room for its encoder ([`Self::open_images`]).
    /// `tapping`: the readers of its steps and the staged profile it opens through (the lease is this
    /// load's own). `draft_dir`: the checkpoint of the lanes' drafter. `rest` loads what else the load
    /// needs; the steps a lane takes alone come behind it, in the command pages it leaves. `ended`: how
    /// the session of a load that failed on the way ended.
    #[allow(clippy::too_many_arguments)]
    fn open_with_parent(
        model_dir: &Path,
        files: &WeightFiles,
        kernels_dir: &Path,
        h6_path: &Path,
        load: &LaneLoad,
        fp8: Option<&Fp8Files>,
        readout: Option<Readout>,
        parent: Option<u32>,
        steer: Option<SteerPlan>,
        tapping: Tapping<'_>,
        draft_dir: Option<&Path>,
        rest: impl FnOnce(&mut Self) -> Result<()>,
        ended: &Ended,
    ) -> Result<Self> {
        let (&LaneLoad { lanes, max_ctx, kept, .. }, attn) = (load, load.attn()?);
        let spec: ModelSpec = crate::engine::model_spec(model_dir)?;
        let eos_ids: Vec<u32> = spec.eos_token_ids.iter().filter_map(|&v| u32::try_from(v).ok()).collect();
        let h6_bytes = load_h6(h6_path)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;
        let fp8_mode = fp8.is_some();

        let mut texts = Texts::new();
        let scale = readout.as_ref().and_then(|r| r.scale);
        if load.formats.head_fp8 != scale.is_some() {
            return Err("missing or unexpected FP8 target head".into());
        }
        let mut progs = batch_programs(lanes, max_ctx);
        if scale.is_some() {
            progs[2] = joint::over(super::catalog::dg_rmsnorm_both_rows(), lanes);
        }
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
                let mut single = Slots::load_all(&mut texts, kernels_dir, load.formats)?;
                single.head_scale = scale;
                if fp8_mode || load.drafter.fp8() {
                    single.fp8 = Some(Fp8Slots::load_all(&mut texts, kernels_dir)?);
                }
                (Some(single), Some(RowPageTexts::load(kernels_dir)?))
            }
            LaneAttn::Single => (None, None),
        };

        let drafter = match (draft_dir, load.drafter.present(), single) {
            (Some(dir), true, Some(one)) => Some((dir, Wide::load(&mut texts, kernels_dir, one, lanes)?, SelectTexts::load(kernels_dir)?, spec::read_draft_logit_scale(dir)?)),
            (None, false, _) => None,
            _ => return Err("the lanes were planned for another drafter".into()),
        };

        if load.formats.fp8() != fp8_mode {
            return Err("the lanes were planned for another weight format".into());
        }
        if load.steer_layer != steer.as_ref().map(|s| s.layer) {
            return Err("the lanes were planned for another steering layer".into());
        }
        let Tapping { plan: reads, profile, .. } = tapping;
        if reads.is_some() != load.read.is_some() {
            return Err("the lanes were planned for other readers".into());
        }
        let steer_text = if steer.is_some() {
            Some(SteerText::load(kernels_dir)?)
        } else {
            None
        };
        let (planned, encoder) = (load.planned()?, load.encoder()?);
        let req_hbm = planned.total_bytes;
        let (report, _) = report_of(&planned, encoder, load.read_bytes())?;
        let packed = load.formats.weights.is_lbf16().then(||
            Lbf16Source::open(kernels_dir, &files.model, model_dir, &spec, load.no_cache)).transpose()?;
        let owner = crate::engine::direct_owner::Owner::open(model_dir, lanes, &report, parent)?;
        let cfg = crate::engine::direct_owner::stock_config(req_hbm + encoder.iter().flatten().sum::<u64>() + load.read_bytes())?;
        let arcs = VerifiedArcs::default();
        let session = match profile {
            Some(root) => stock::open(root, cfg.hbm_bytes, &[stock::whole_arena(false)?], &owner.lease, &arcs)?,
            None => crate::engine::direct_hbm::on_its_card(DagSession::open_stock_sram(cfg)?)?,
        };
        let mut session = Held::new(session, ended);
        files.unchanged()?;
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        crate::engine::direct_trace::configure_sob_audit(&mut session)?;
        session.install_h6(&coeffs)?;
        let hbm = session.alloc_hbm_aligned(req_hbm, 4096)?;
        let mut layout = load.layout(hbm.address(), hbm.bytes())?;
        if layout.total_bytes > hbm.bytes() {
            return Err("the lanes' layout is larger than its plan".into());
        }
        eprintln!(
            "[mg-batch] layout ready: precision={} lanes={} max_ctx={} attention={} HBM={:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, staging={:.2} GiB, {} kept positions={:.2} GiB, {} shelves of {} rows={:.2} GiB, scratch={:.1} MiB, prompt scratch={:.1} MiB)",
            layout.precision(),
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
            layout.slots() * lanes as usize,
            (slot_bytes(&layout.kept[..layout.slots() * lanes as usize])) as f64 / (1u64 << 30) as f64,
            layout.shelves.len(),
            kept.rows,
            layout.shelf_bytes() as f64 / (1u64 << 30) as f64,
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
                if let Some((_, joint)) = &mut layout.draft {
                    joint.place(model, sram.span())?;
                }
                Some(RowSlots::carve(sram.span())?)
            }
            // (a step of these lanes takes its products over their whole context)
            None => {
                let sram = session.alloc_sram_aligned(ZERO_TILE, 128)?;
                zero_spans(&mut session, sram, lanes_kv.iter().copied())?;
                None
            }
        };

        let windows = texts.windows()?;
        let mut stager = Stager::new(&windows);
        let bound = texts.stage(|text, k| stager.stage(&mut session, text, k))?;
        let row_kernels = match &row_texts {
            Some(t) => Some(t.stage(&mut session)?.with_cache(load.formats.cache)),
            None => None,
        };
        let steer_kernel = match &steer_text {
            Some(t) => Some(t.stage(&mut session)?),
            None => None,
        };
        let select_kernels = drafter.as_ref().map(|d| d.2.stage(&mut session)).transpose()?;

        let embed_dag = session.prepare(|b| {
            let args = checked_args(texts.programs[slots[0]], &[layout.embed_tokens, layout.tok_ids, layout.res[0]])?;
            Ok(vec![Node { op: Operation::Tpc(bound.launch(b, slots[0], &args)?), after: vec![] }])
        })?;

        // The streamed descriptors need the uploaded tile handles, including exact escape counts.
        let mut readout = readout;
        let (packed_ctx, mut lm_kb) = if let Some(source) = &packed {
            let model = layout.model.as_ref().ok_or("LBF16 requires the paged layout")?;
            let card = Card { session: &mut session, buffers: &[hbm], lease: Some(&owner.lease), live: &owner.live };
            let (ctx, kb) = source.upload(card, model, model_dir, &spec, readout.take())?;
            (Some(ctx), kb)
        } else {
            (None, None)
        };
        let banks = layout.model.as_ref().map(|m| m.decode_banks(packed_ctx.is_some())).transpose()?.flatten();
        let step = packed_ctx.as_ref().zip(banks.as_ref()).map(|(ctx, (banks, outs))| PackedStep::new(ctx, banks, *outs));
        let reuse = banks.as_ref().map(|(banks, _)| banks.reuse_spans());
        let reuse = reuse.as_ref().map_or(&[][..], |r| &r[..]);
        let build = Build { packed: step, texts: &texts, bound: &bound, slots, fp8_slots, single, layout: &layout, steer: steer_kernel.as_ref(), copy: drafter.as_ref().map(|d| d.1.copy) };
        let mut layer_dags = Vec::with_capacity(N_LAYERS);
        for l in 0..N_LAYERS {
            check_stop()?;
            let paged = match (&row_kernels, &row_slots, layout.attn) {
                (Some(rk), Some(rs), LaneAttn::Paged { chunks }) => Some((rk, rs, chunks)),
                _ => None,
            };
            // TODO(rusty-bends-overhaul): joins read all tile producers and only reuse the two checked banks.
            let edges = |b: &DagBinder<'_>, nodes| {
                if step.is_some() { direct_trace::edges(b, nodes, reuse, &[], "batch LBF16 projections") } else { Ok(nodes) }
            };
            let pre = |session: &mut DagSession| session.prepare_tiled_windows_reusing(reuse, |b| {
                let mut nodes = Vec::with_capacity(4 + lanes as usize);
                build.paged_pre(b, &mut nodes, l)?;
                edges(b, nodes)
            }).map_err(|e| format!("batch layer {l} pre-attention prep: {e}{}", pool_note(session)));
            let dags = match paged {
                None => LayerDags::Whole(
                    session
                        .prepare_tiled_windows_reusing(&[], |b| build.whole(b, l))
                        .map_err(|e| format!("batch layer {l} prep: {e}{}", pool_note(&session)))?,
                ),
                Some((rk, rs, _)) if !is_full_layer(l) => {
                    let groups: Vec<_> = groups_of(lanes, LANES_PER_RING_PROGRAM).collect();
                    let mut programs = Vec::with_capacity(groups.len());
                    // TODO(rusty-bends-overhaul): packed pre, attention and post drain in order.
                    // Only the attention programs reuse the bank addresses as row slots.
                    if step.is_some() {
                        programs.push(pre(&mut session)?);
                    }
                    for gi in 0..groups.len() {
                        programs.push(
                            session
                                .prepare_tiled_windows_reusing(&rs.reuse(), |b| build.ring(b, rk, rs, l, gi, &groups))
                                .map_err(|e| format!("batch layer {l} ring program {gi} prep: {e}{}", pool_note(&session)))?,
                        );
                    }
                    if step.is_some() {
                        programs.push(session.prepare_tiled_windows_reusing(reuse, |b| {
                            let mut nodes = Vec::new();
                            build.paged_gates_post(b, &mut nodes, l, None)?;
                            edges(b, nodes)
                        }).map_err(|e| format!("batch layer {l} ring post: {e}{}", pool_note(&session)))?);
                    }
                    LayerDags::Ring(programs)
                }
                Some((rk, rs, chunks)) => {
                    let pre = pre(&mut session)?;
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
                        .prepare_tiled_windows_reusing(reuse, |b| edges(b, build.paged_post(b, rk, l)?))
                        .map_err(|e| format!("batch layer {l} post-attention prep: {e}{}", pool_note(&session)))?;
                    LayerDags::Paged { pre, chunks: per_chunk, post }
                }
            };
            layer_dags.push(dags);
        }

        let readout_dag = session.prepare_tiled_windows_reusing(&[], |b| {
            let (n_fn, input, mult) = head_norm(bound.binder(b), slots[2],
                [layout.final_residual(), layout.final_norm, layout.nrm_a], layout.head_input, scale)?;
            let n_lm = Node {
                op: dense_nk_op(scale.is_some(), lanes, HIDDEN, VOCAB_PAD, input, layout.lm_head, layout.logits_raw)?,
                after: vec![0],
            };
            let n_cap = Node {
                op: bound.binder(b)(slots[10], &[layout.logits_raw, layout.logits_out],
                    &[mult.to_bits(), SOFTCAP_BITS, VOCAB as u32, 0])?,
                after: vec![1],
            };
            let n_list = Node {
                op: Operation::Tpc(bound.launch(
                    b,
                    slots[11],
                    &checked_args(texts.programs[slots[11]], &[layout.logits_out, layout.lists])?,
                )?),
                after: vec![2],
            };
            Ok(vec![n_fn, n_lm, n_cap, n_list])
        }).map_err(|e| format!("batch readout prep: {e}{}", pool_note(&session)))?;

        // A paged engine reads prompts with the one-lane prompt programs on the staging caches.
        let prompts = match (&layout.model, single, &row_kernels) {
            (Some(model), Some(single), Some(rk)) => {
                let pf_steer = steer_kernel
                    .as_ref()
                    .zip(model.steer.as_ref())
                    .map(|(sk, ms)| (sk, ms.layer, &ms.spans));
                let dags = prepare_prefill_dags_with(&mut session, &bound, rk, single, &texts, model, pf_steer, packed_ctx.as_ref())
                    .map_err(|e| format!("batch prompt programs prep: {e}{}", pool_note(&session)))?;
                let LaneAttn::Paged { chunks } = layout.attn else {
                    return Err("prompt programs on a single-shot layout".into());
                };
                let stage = LaneStage::prepare(&mut session, lanes as usize, (layout.shelves.len(), 1), KV_CHUNK as usize, |lane| {
                    if lane >= lanes as usize {
                        let chunks = (0..(kept.rows as u32).div_ceil(KV_CHUNK)).map(|c| layout.stage_pairs(lane as u32, Some(c))).collect::<Result<_>>()?;
                        return Ok(StagePairs { chunks, ..StagePairs::default() });
                    }
                    let rings = layout.stage_pairs(lane as u32, None)?;
                    let chunks = (0..chunks).map(|c| layout.stage_pairs(lane as u32, Some(c))).collect::<Result<_>>()?;
                    Ok(StagePairs { save: vec![rings.clone()], load: vec![rings], chunks, ..StagePairs::default() })
                }, &layout.kept_pairs()?)?;
                // (a prompt is read in the same 512-row tiles from any of their ends)
                let kept = Kept::of(u64::from(PREFILL_ROWS), layout.slots() as u64, slot_bytes(&model.rings), stage.chunk_rows());
                Some(LanePrompts { dags, stage, kept })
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

        // Defer tap binding until after `open_images` so optional observatory copy/gather DAGs
        // never take command pages away from the vision tower. NIC auth completed in `stock::open`.
        let pending_taps = reads.map(|plan| (plan, arcs));

        // Upload weights: a paged layout's are its one-lane layout's, as one lane uploads them.
        if packed_ctx.is_none() {
            let t_up = Instant::now();
            let store = &files.model;
            let card = Card { session: &mut session, buffers: &[hbm], lease: Some(&owner.lease), live: &owner.live };
            if let Some(model) = &layout.model {
                lm_kb = upload_all_weights(card, model, store, &spec, fp8, readout)?;
            } else {
                fp8.inspect(|files| files.label());
                let p = &spec.text_prefix;
                card.load(|link| {
                    link.pool(|pool| {
                        upload_shared(pool, store, p, [layout.embed_tokens, layout.lm_head, layout.final_norm, layout.rope_cos, layout.rope_sin], None, readout)?;
                        for (l, ls) in layout.layers.iter().enumerate().take(N_LAYERS) {
                            let scales = match (fp8, ls.scale) {
                                (Some(files), Some(scale)) => Some((files, scale)),
                                (None, None) => None,
                                _ => return Err("batch precision and scale layout disagree".into()),
                            };
                            upload_layer(pool, store, l, &format!("{p}layers.{l}."), ls, scales, false, None)?;
                        }
                        Ok(())
                    })
                })?;
            }
            eprintln!("[mg-batch] weights uploaded in {:.2}s", t_up.elapsed().as_secs_f64());
        }
        // (the drafter's programs hold the scale of its readout, which its weights decide)
        let mut shared = 0;
        let drafts = match (&drafter, &layout, single, &row_kernels, &select_kernels) {
            (Some((_, wide, _, scale)), BatchLayout { draft: Some((_, joint)), model: Some(model), .. }, Some(one), Some(rk), Some(select)) => {
                owner.live.set_phase("loading", "uploading DFlash2 drafter weights");
                spec::upload_draft_weights(&mut session, hbm, model, files.drafters.first().ok_or("the drafter's file was not opened")?)?;
                let pages = layout.paged().ok_or("a paged layout without its lines")?;
                let lines = (0..lanes).map(|lane| pages.line(lane)).collect::<Result<Vec<_>>>()?;
                let steer = steer_kernel.as_ref().zip(layout.steer.as_ref()).map(|(k, (layer, spans, _))| (k, *layer, spans));
                let making = Making { packed: packed_ctx.as_ref(), bound: &bound, rows: rk, select, texts: &texts, one, wide: *wide, steer };
                let before = session.free_command_pages();
                let plan = JointPlan::prepare(&mut session, &making, joint, &lines, spec::DraftHead { scale: *scale, lm_kb })
                    .map_err(|e| format!("drafted lanes prep: {e}{}", pool_note(&session)))?;
                shared = before.saturating_sub(session.free_command_pages());
                let prompt = spec::prepare_prompt_context(&mut session, &bound, one, &texts, model, [model.prefill.taps_cat, model.prefill.cursors[0]], "lanes prompt context")?;
                let fp = session.command_footprint();
                eprintln!("[mg-batch] drafted steps ready (cmd_pages={}, free_pages={}, kernels={})", fp.command_pages, session.free_command_pages(), fp.kernel_windows);
                Some(Drafts::new(plan, prompt, lanes as usize))
            }
            (None, ..) => None,
            _ => return Err("lanes that draft without their programs".into()),
        };
        let steer_rt = match (steer, layout.steer) {
            (Some(plan), Some((_, spans, _))) => {
                let rt = SteerRuntime::new(&mut session, hbm, plan, spans)?;
                eprintln!(
                    "[mg-batch] steering ready: patch='{}' layer={} lanes={} prefill_cell={}",
                    rt.plan.steering.patch.name,
                    rt.plan.layer,
                    lanes,
                    rt.spans.prefill_dose.is_some(),
                );
                Some((rt, direct_steer::LaneSteerState::new(lanes as usize)))
            }
            _ => None,
        };

        let mut engine = Self {
            taps: None,
            pending_taps,
            session: session.hand_over(),
            owner,
            hbm,
            layout,
            embed_dag,
            layer_dags,
            readout_dag,
            eos_ids,
            prompts,
            steer: steer_rt,
            pictures: None,
            drafts,
        };
        let done = (|| -> Result<()> {
            rest(&mut engine)?;
            if let (Some((_, wide, _, scale)), Some(d), Some((_, joint)), Some(one), Some(rk), Some(select)) =
                (&drafter, &mut engine.drafts, &engine.layout.draft, single, &row_kernels, &select_kernels)
            {
                engine.owner.lease.before_program()?;
                let steer = steer_kernel.as_ref().zip(engine.layout.steer.as_ref()).map(|(k, (layer, spans, _))| (k, *layer, spans));
                let making = Making { packed: packed_ctx.as_ref(), bound: &bound, rows: rk, select, texts: &texts, one, wide: *wide, steer };
                let free = engine.session.free_command_pages();
                d.open_own(&mut engine.session, &making, joint, spec::DraftHead { scale: *scale, lm_kb }, shared)
                    .map_err(|e| format!("the lanes' own drafted steps: {e}{}", pool_note(&engine.session)))?;
                let left = engine.session.free_command_pages();
                eprintln!("[mg-batch] own drafted steps ready ({} command pages, {left} free)", free.saturating_sub(left));
            }
            Ok(())
        })();
        if let Err(e) = done {
            return Err(engine.ends(e).into());
        }
        if packed_ctx.is_some() {
            // TODO(rusty-bends-overhaul): all mandatory and retained optional programs are resident.
            // The SDK excludes code windows and their alignment from the command region.
            let fp = engine.session.command_footprint();
            eprintln!("[mg-batch] LBF16 resident cmd_pages={} free_pages={} kernels={} shared_bytes={}",
                fp.command_pages, engine.session.free_command_pages(), fp.kernel_windows, engine.session.shared_bytes());
        }
        engine.owner.live.set_phase("idle", "ready");
        Ok(engine)
    }

    /// Binds deferred multi-lane Direct taps after optional vision encoder loading.
    fn bind_taps(&mut self, model_dir: &Path) -> Result<()> {
        if let Some((plan, arcs)) = self.pending_taps.take() {
            self.owner.lease.before_program()?;
            let before = self.session.free_command_pages();
            self.taps = Some(taps::bind_lanes(plan, &self.layout, self.hbm, &mut self.session, &arcs, model_dir)?);
            let free = self.session.free_command_pages();
            eprintln!("[mg-batch] readers ready ({} command pages, {free} free)", before.saturating_sub(free));
        }
        Ok(())
    }

    /// Loads the encoder of a load that takes images, as `vision` describes them.
    fn open_images(&mut self, cfg: &EngineConfig, model: &SafetensorsStore, load: &LaneLoad, (vision, early): (VisionSpec, Early), kernels_dir: &Path) -> Result<()> {
        if self.prompts.is_none() {
            return Err("lanes that take images read their prompts in tiles".into());
        }
        self.owner.lease.before_program()?;
        let before = self.session.free_command_pages();
        let encoder = Vision::load(&mut self.session, kernels_dir, model, early, &self.owner.live)?;
        let free = self.session.free_command_pages();
        eprintln!("[mg-batch] picture encoder ready ({} command pages, {free} free)", before.saturating_sub(free));
        self.pictures = Some(Pictures::new(cfg, load.lanes as usize, vision, encoder)?);
        Ok(())
    }

    pub fn step_batch(&mut self, tok_ids: &[u32], cursors: &[i32], need_logits: bool) -> Result<()> {
        self.step_parked(tok_ids, cursors, &[], need_logits)
    }

    fn check_steer_fault(&self) -> Result<()> {
        if let Some((_, st)) = &self.steer {
            st.check_fault("Muse Glimmer")?;
        }
        Ok(())
    }

    /// One step of the lanes with a cursor; a lane at `-1` is parked at `parked[lane]` (0 when
    /// absent): see [`lane_lines`].
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        self.check_steer_fault()?;
        self.owner.lease.before_program()?;
        let from = Instant::now();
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
        run_one(&mut self.session, &self.embed_dag)?;
        let verify_steer = self.steer.as_ref().is_some_and(|(_, st)| st.should_verify());
        for (l, dags) in self.layer_dags.iter().enumerate() {
            match dags {
                LayerDags::Whole(dag) => {
                    run_one(&mut self.session, dag)?;
                }
                LayerDags::Ring(programs) => {
                    for dag in programs {
                        run_one(&mut self.session, dag)?;
                    }
                }
                LayerDags::Paged { pre, chunks: programs, post } => {
                    let run = chunks.map_or(0, |(n, _)| n) as usize;
                    run_one(&mut self.session, pre)?;
                    for group in &programs[..run] {
                        for dag in group {
                            run_one(&mut self.session, dag)?;
                        }
                    }
                    run_one(&mut self.session, post)?;
                }
            }
            if verify_steer {
                if let (Some((rt, st)), Some((sl, _, steer_out))) = (&mut self.steer, self.layout.steer) {
                    if l == sl {
                        let (_, _, raw_out) = self.layout.layer_io(l);
                        let row_bytes = u64::from(HIDDEN) * 2;
                        let total_bytes = row_bytes * u64::from(self.layout.lanes);
                        let raw_bytes = self.session.download_range(self.hbm, self.layout.offset(raw_out), total_bytes)?;
                        let got_bytes = self.session.download_range(self.hbm, self.layout.offset(steer_out), total_bytes)?;
                        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
                        let doses: Vec<f32> = (0..b).map(|lane| rt.current_dose(lane)).collect();
                        direct_steer::verify_rows_exact("mg-batch", &raw_bytes, &got_bytes, HIDDEN as usize, dir, &doses)?;
                        st.bump_verified();
                    }
                }
            }
        }
        if need_logits {
            run_one(&mut self.session, &self.readout_dag)?;
        }
        if let Some(d) = &mut self.drafts {
            d.stepped(&mut self.session, from.elapsed().as_secs_f64() * 1e3)?;
        }
        Ok(())
    }

    /// The card's memory, and what the drafted steps of the lanes are made of.
    fn drafting(&mut self) -> Result<(joint::Card<'_>, &mut Drafts, &JointLayout)> {
        let (Some(d), Some((_, l))) = (&mut self.drafts, &self.layout.draft) else { return Err("lanes without a drafter".into()) };
        Ok((joint::Card { session: &mut self.session, hbm: self.hbm, base: self.layout.base }, d, l))
    }

    /// `GAUDIUM_STEER_VERIFY`: every row of the last drafted step was steered by its lane's dose.
    fn verify_steer_round(&mut self) -> Result<()> {
        if !self.steer.as_ref().is_some_and(|(_, st)| st.should_verify()) {
            return Ok(());
        }
        let (mut card, _, l) = self.drafting()?;
        let (_, raw, steered) = l.all.block.steer.ok_or("a steered load without the rows of its drafted steps")?;
        let (raw, got) = (card.get(raw)?, card.get(steered)?);
        let (rt, st) = self.steer.as_mut().ok_or("no steering")?;
        let doses: Vec<f32> = (0..self.layout.lanes as usize).flat_map(|lane| [rt.current_dose(lane); ROWS as usize]).collect();
        let patch = &rt.plan.steering.patch;
        direct_steer::verify_rows_exact("mg-batch drafted", &raw, &got, HIDDEN as usize, &patch.layers[patch.trigger].dir.direction, &doses)?;
        st.bump_verified();
        Ok(())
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

    /// The error of a load that ends with `why` on this open card, which is closed.
    fn ends(mut self, why: impl std::fmt::Display) -> String {
        let why = settled(why.to_string(), &mut self.session);
        load_failed(why, self.close())
    }

    pub fn close(mut self) -> Result<()> {
        if let Some((_, st)) = self.steer.as_ref().filter(|(_, st)| st.verified_steps() > 0) {
            eprintln!(
                "[mg-batch] GAUDIUM_STEER_VERIFY: {} batched steps verified with 0 mismatches across {} lanes",
                st.verified_steps(), self.layout.lanes
            );
        }
        let read = self.taps.take().map_or(Ok(()), LaneTaps::close);
        let prompts = self.prompts.into_iter().flat_map(|p| p.dags.all().chain(p.stage.all()));
        let vision = self.pictures.and_then(|p| p.card).into_iter().flat_map(CardVision::all);
        let programs = std::iter::once(self.embed_dag)
            .chain(self.layer_dags.into_iter().flat_map(LayerDags::all))
            .chain([self.readout_dag])
            .chain(prompts)
            .chain(self.drafts.into_iter().flat_map(Drafts::all))
            .chain(vision);
        release_and_close([read], self.session, programs, DagSession::release, DagSession::close)
    }

    /// One 512-row tile of lane `lane`'s prompt at row `base`: `rows` are its prompt rows from
    /// `base` on (the first 512, the rest of the tile padded), the encoder's where it holds images. The
    /// staging caches first take the lane's rows `0..base`, saving another lane's rows to that lane.
    fn prompt_tile(&mut self, lane: usize, rows: &[u32], base: usize) -> Result<usize> {
        self.check_steer_fault()?;
        let p = self.prompts.as_mut().ok_or("a single-shot engine reads no tile")?;
        p.stage.stage(&mut self.session, lane, base, 0)?;
        if let Some((rt, _)) = &mut self.steer {
            rt.prepare_prefill(&mut self.session, lane)?;
        }
        let model = self.layout.model.as_ref().ok_or("a single-shot layout reads no tile")?;
        let mut tokens = [0u32; PREFILL_ROWS as usize];
        let n = rows.len().min(PREFILL_ROWS as usize);
        tokens[..n].copy_from_slice(&rows[..n]);
        let embeds = match &self.pictures {
            Some(all) => all.images.inputs.lane(lane).rows_in(base..base + n, HIDDEN as usize)?,
            None => Vec::new(),
        };
        run_prefill_tile(&mut self.session, self.hbm, model, &p.dags, &tokens, base as u32, &embeds)?;
        if let Some(d) = &self.drafts {
            d.tile(&mut self.session)?;
        }
        p.stage.read(lane, base + n, 0)?;
        Ok(base + n)
    }

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> std::result::Result<(), String> {
        self.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.steer else {
            return Ok(());
        };
        st.set_next(lane, dose)
    }

    fn set_steer_auto_next(
        &mut self,
        lane: usize,
        reading: Option<usize>,
        verdict_row: usize,
    ) -> std::result::Result<(), String> {
        self.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.steer else {
            return Ok(());
        };
        st.set_next_start(lane, direct_steer::SteerStart::Auto { reading, verdict_row })
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> std::result::Result<bool, String> {
        self.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((rt, st)) = &mut self.steer else {
            return Ok(false);
        };
        let _ = rt.update_dose(&mut self.session, lane, dose)?;
        // Always call `note_live_dose` even on 0 -> 0 (e.g. Auto -> Off mid-probe) so any active
        // Phase-1 auto probe is cancelled cleanly; returns true only when active dose changed.
        Ok(st.note_live_dose(lane, rt.current_dose(lane)))
    }

    /// Lane `lane`'s prompt rows `0..rows` are all read: copy them into its own caches.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        let p = self.prompts.as_mut().ok_or("a single-shot engine stages no lane")?;
        p.stage.done(&mut self.session, lane, rows, 0)
    }

    /// Lane `lane`'s prompt was cancelled: the staging caches hold nothing to keep.
    fn prompt_dropped(&mut self, lane: usize) {
        if let Some(p) = self.prompts.as_mut() {
            p.stage.dropped(lane);
        }
    }

    /// Lane `lane`'s prompt goes on at row `rows`: the staging takes the rows before it out of lane
    /// `from`'s caches, and the rings kept in `slot`.
    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        self.owner.lease.before_program()?;
        let p = self.prompts.as_mut().ok_or("a single-shot engine keeps no rows")?;
        p.stage.resume(&mut self.session, lane, from, rows, slot, 0)?;
        self.owner.cached(lane, rows);
        Ok(())
    }

    /// Keeps the rings behind the rows read last in `slot`.
    fn keep(&mut self, slot: usize) -> Result<()> {
        self.owner.lease.before_program()?;
        let p = self.prompts.as_ref().ok_or("a single-shot engine keeps no rows")?;
        p.stage.keep(&mut self.session, slot)
    }

    /// Copies the first `rows` rows of lane `lane` to the place `shelf`, and the rings between the
    /// slots `state`.
    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        self.owner.lease.before_program()?;
        let p = self.prompts.as_mut().ok_or("a single-shot engine keeps no rows")?;
        p.stage.park(&mut self.session, lane, shelf, rows, state)
    }

    fn shelves(&self) -> Shelves {
        let (Some(p), Some(first)) = (&self.prompts, self.layout.shelves.first()) else { return Shelves::default() };
        let shelf = self.layout.state_at(first.iter().map(|&pair| Ok(pair)), false).ok().flatten();
        shelf.map_or_else(Shelves::default, |s| s.shelves(p.stage.places() - self.layout.lanes as usize))
    }

    /// Host memory behind the lanes' kept prompts (`--cache-ram`), and their files (`--prompt-store`).
    fn saved(&mut self, store: Option<&crate::prompt_store::Config>, key: &FileKey) -> Result<(Option<Vec<HostSide>>, Option<Files>)> {
        let lanes = if self.prompts.is_some() { self.layout.lane_states()? } else { Vec::new() };
        let lease = &self.owner.lease;
        PromptState::open_lanes(&mut self.session, &lanes, &[self.hbm], store, key, &|| lease.before_program().map_err(|e| e.to_string()))
    }

    /// Lane `lane`'s prompt was cancelled: its rows go to its own caches (`true`: the staging still
    /// holds the rings behind them).
    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.owner.lease.before_program()?;
        let p = self.prompts.as_mut().ok_or("a single-shot engine stages no lane")?;
        p.stage.stopped(&mut self.session, lane)
    }
}

pub use crate::engine::direct_sampling::SampleSpec as LaneSampleSpec;

#[cfg(test)]
pub(super) fn serving_bytes_batch(lanes: u32, max_ctx: u32) -> std::result::Result<u64, String> {
    serving_bytes_batch_mode(lanes, max_ctx, false, LaneKeep::default())
}

/// `kept`: what the lanes keep of their prompts.
#[cfg(test)]
pub(super) fn serving_bytes_batch_mode(lanes: u32, max_ctx: u32, formats: impl Into<Formats>, kept: LaneKeep) -> std::result::Result<u64, String> {
    LaneLoad::text(lanes, max_ctx, formats, kept).bytes()
}

#[cfg(test)]
fn plan_report_batch(lanes: u32, max_ctx: u32) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    plan_report_batch_mode(lanes, max_ctx, false, LaneKeep::default())
}

#[cfg(test)]
fn plan_report_batch_mode(
    lanes: u32,
    max_ctx: u32,
    formats: impl Into<Formats>,
    kept: LaneKeep,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    LaneLoad::text(lanes, max_ctx, formats, kept).report()
}

#[cfg(test)]
fn plan_report_batch_steer(
    lanes: u32,
    max_ctx: u32,
    formats: impl Into<Formats>,
    kept: LaneKeep,
    steer_layer: Option<usize>,
) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    LaneLoad { steer_layer, ..LaneLoad::text(lanes, max_ctx, formats, kept) }.report()
}

/// `encoder`: the weights and the scratch of the vision encoder on the card behind `layout`; `readers`:
/// the HBM of what reads the steps.
fn report_of(layout: &BatchLayout, encoder: Option<[u64; 2]>, readers: u64) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
    let mut mem_report = crate::engine::mem_report::MemReport::new();
    mem_report.add(
        crate::verified::HbmCat::CatWeights,
        "target-weights",
        &format!("{} dense projections, {} lm_head, BF16 embeddings / norms / RoPE tables",
            layout.precision(), if layout.head_input.is_some() { "FP8" } else { "BF16" }),
        layout.weight_bytes,
    );
    let values8 = layout.model.as_ref().is_some_and(|m| m.cache.values8());
    let (kv_what, scratch_what) = match layout.attn {
        LaneAttn::Single => ("batched kv caches (bf16)", "batched activations"),
        LaneAttn::Paged { .. } => (
            if layout.model.as_ref().is_some_and(|m| m.cache == Numbers::Fp8) {
                "batched kv caches (fp8 keys, fp8 values; full layers paged in 16,384-key chunks per lane)"
            } else if values8 {
                "batched kv caches (bf16 keys, fp8 values; full layers paged in 16,384-key chunks per lane)"
            } else {
                "batched kv caches (bf16; full layers paged in 16,384-key chunks per lane)"
            },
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
    if let Some(m) = layout.model.as_ref().filter(|m| m.draft_bytes > 0) {
        super::engine::add_drafter(&mut mem_report, m);
        mem_report.add(crate::verified::HbmCat::CatKv, "kv-drafter", "the drafter's rings of each lane", layout.draft_ring_bytes());
        mem_report.add(crate::verified::HbmCat::CatScratch, "drafted-steps", "the rows of a drafted step of all lanes", layout.draft_scratch_bytes);
    }
    if !layout.kept.is_empty() {
        mem_report.add(
            crate::verified::HbmCat::CatKv,
            super::engine::PREFIX_PART,
            "sliding-window caches at kept prompt positions",
            slot_bytes(&layout.kept) - slot_bytes(&layout.kept[layout.slots() * layout.lanes as usize..]),
        );
    }
    if !layout.shelves.is_empty() {
        mem_report.add(
            crate::verified::HbmCat::CatKv,
            "kv-park",
            "prompts parked beside the lanes (--prefix-park-gb)",
            layout.shelf_bytes(),
        );
    }
    if layout.steer_weight_bytes > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatWeights,
            "steer-direction",
            "activation steering direction vector (--steer)",
            layout.steer_weight_bytes,
        );
    }
    if layout.steer_scratch_bytes > 0 {
        mem_report.add(
            crate::verified::HbmCat::CatScratch,
            "steer-workspace",
            "activation steering dose cells and residual buffers (--steer)",
            layout.steer_scratch_bytes,
        );
    }
    add_taps(&mut mem_report, layout.plane_bytes, readers);
    let accounted = mem_report.total_bytes() - readers;
    if layout.total_bytes > accounted {
        mem_report.add(crate::verified::HbmCat::CatOther, "layout", "alignment pad", layout.total_bytes - accounted);
    }
    if let Some(split) = encoder {
        add_vision(&mut mem_report, split);
    }
    crate::engine::shared::session_size::stock_report(mem_report, layout.total_bytes + encoder.iter().flatten().sum::<u64>() + readers)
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

pub use crate::engine::direct_lanes::{BatchPrompt, BatchResult, BatchStats};
pub use crate::engine::direct_batch_worker::{
    BatchLaneAdmit as DirectLaneAdmit, BatchLaneStepResult as DirectLaneStepResult,
};

/// Rows of a lane's prompt the tiled prompt programs read: all but the last, which the batched
/// step reads (so its pick is an ordinary one). The tiles start at row 0, every 512 rows: they
/// depend on the prompt's length only, never on the other lanes.
// TODO(rusty-bends-overhaul): tiled_rows(len) < len, and a tile at base b < tiled_rows(len) is a
// multiple of 512 with b + 512 <= the lane's context whenever len < that context (a multiple of 512).
fn tiled_rows(prompt_len: usize) -> usize {
    prompt_len.saturating_sub(1)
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
    fn method(&self) -> &'static str {
        self.layout.method(false)
    }
    fn method_of(&self, params: &crate::engine::GenParams) -> &'static str {
        self.layout.method(self.drafts.is_some() && joint::widths(params).is_ok_and(|w| !w.is_empty()))
    }
    fn drafts(&self) -> bool {
        self.drafts.is_some()
    }
    fn apart(&mut self, at: &[(usize, usize)]) -> bool {
        self.drafting().is_ok_and(|(_, d, l)| d.round(l, at))
    }
    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        self.check_steer_fault()?;
        let mut at = parked.to_vec();
        for ask in asks {
            *at.get_mut(ask.lane).ok_or("a lane outside the load")? = u32::try_from(ask.pos)?;
        }
        if self.drafting().is_ok_and(|(_, d, l)| d.fits(l, asks, &at)) {
            self.owner.lease.before_program()?;
            let (mut card, d, l) = self.drafting()?;
            let out = d.verify(&mut card, l, asks, &at)?;
            self.verify_steer_round()?;
            return Ok(out);
        }
        // (a lane that waits at the end of its context leaves a drafted step no room)
        let (mut ids, mut cursors) = (vec![0; at.len()], vec![-1; at.len()]);
        for ask in asks {
            (ids[ask.lane], cursors[ask.lane]) = (u32::try_from(ask.last)?, i32::try_from(ask.pos)?);
        }
        BatchEngine::step_parked(self, &ids, &cursors, parked, true)?;
        let (lists, logits) = (self.row_lists()?.ok_or("a step without its lists")?, self.layout.logits_out);
        let (mut card, d, _) = self.drafting()?;
        d.alone(&mut card, asks, lists, logits)
    }
    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        let (mut card, d, _) = self.drafting()?;
        let row = d.row(lane, row)?;
        card.get(row)
    }
    fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
        self.drafting()?.1.list(lane, row).map(Some)
    }
    fn verify_done(&mut self, lane: usize, picked: &[i32], _left: usize, _params: &crate::engine::GenParams) -> Result<()> {
        self.drafting()?.1.done(lane, picked.len())
    }
    fn unread(&self, lane: usize, row: usize) -> bool {
        self.drafts.as_ref().is_some_and(|d| d.unread(lane, row))
    }
    fn vocab(&self) -> [usize; 2] {
        [VOCAB_PAD as usize, VOCAB]
    }
    fn tile_rows(&self) -> Option<usize> {
        self.prompts.is_some().then_some(PREFILL_ROWS as usize)
    }
    fn tiled_rows(&self, len: usize) -> usize {
        tiled_rows(len)
    }
    // TODO(rusty-bends-overhaul): pictures are validated before taking the steering dose so a
    // refused request leaves neither dose, mark nor queued next dose behind.
    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        self.check_steer_fault()?;
        let widths = if self.drafts.is_some() { joint::widths(&request.params) } else { Ok(Vec::new()) };
        let begun = widths.and_then(|w| self.pictures.as_mut().map_or(Ok(()), |p| p.begin(lane, &request.prompt)).map(|()| w));
        let widths = match begun {
            Ok(widths) => widths,
            Err(e) => {
                if let Some((_, st)) = &mut self.steer {
                    st.clear_pending(lane);
                }
                return Err(Refused(e).into());
            }
        };
        if let Some(d) = &mut self.drafts {
            d.begins(lane, &widths);
        }
        if let Some((rt, st)) = &mut self.steer {
            match st.take_next_start(lane) {
                direct_steer::SteerStart::Fixed(dose) => {
                    let mark = rt.begin_request(&mut self.session, lane, dose, false)?;
                    st.set_started(lane, rt.current_dose(lane), mark);
                }
                direct_steer::SteerStart::Auto { reading, verdict_row } => {
                    let _ = rt.begin_request(&mut self.session, lane, 0.0, false)?;
                    st.set_auto_probe(lane, reading, verdict_row);
                }
            }
        }
        Ok(())
    }
    fn marks(&self, lane: usize) -> Vec<ImageId> {
        let mut out: Vec<ImageId> = self.steer.as_ref().and_then(|(_, st)| st.mark(lane)).into_iter().collect();
        if let Some(p) = &self.pictures {
            out.extend_from_slice(&p.marks[lane]);
        }
        out
    }
    fn prepare_rows(&mut self, lane: usize, from: usize) -> Result<bool> {
        let Some(Pictures { images, card, .. }) = &mut self.pictures else { return Ok(false) };
        let (session, lease) = (&mut self.session, &self.owner.lease);
        let run = |wanted: &[std::sync::Arc<PreparedImage>]| {
            lease.before_program().map_err(|e| Fault::Device(e.to_string()))?;
            card.as_ref().ok_or_else(|| Fault::Device("no encoder on the card".into()))?.first(session, wanted)
        };
        images.inputs.prepare(lane, from..from + PREFILL_ROWS as usize, run).map_err(Fault::of_lane)
    }
    fn waits(&mut self, lane: usize, up_to: std::time::Duration) -> bool {
        self.pictures.as_mut().is_some_and(|p| p.images.inputs.waits(lane, up_to))
    }
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, _stride: Stride, _keep: Option<usize>) -> Result<usize> {
        BatchEngine::prompt_tile(self, lane, &prompt[base..], base)
    }
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
        BatchEngine::prompt_done(self, lane, rows)
    }
    fn prompt_dropped(&mut self, lane: usize) {
        BatchEngine::prompt_dropped(self, lane);
    }
    fn kept(&self) -> Option<Kept> {
        self.prompts.as_ref().map(|p| p.kept)
    }
    fn resume(&mut self, lane: usize, from: usize, rows: usize, slot: usize) -> Result<()> {
        BatchEngine::resume(self, lane, from, rows, slot)
    }
    fn keep(&mut self, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        BatchEngine::keep(self, slot)
    }
    fn shelves(&self) -> Shelves {
        BatchEngine::shelves(self)
    }
    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        BatchEngine::park(self, lane, shelf, rows, state)
    }
    fn copies(&mut self, work: Copies) -> Result<()> {
        let lease = &self.owner.lease;
        direct_host::with_copies(&mut self.session, &[self.hbm], &|| lease.before_program().map_err(|e| e.to_string()), work)
    }
    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.check_steer_fault()?;
        BatchEngine::prompt_stopped(self, lane)
    }
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        BatchEngine::step_parked(self, tok_ids, cursors, parked, need_logits)
    }
    fn names_largest(&self) -> bool {
        false
    }
    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        self.session.audit_sobs()?;
        let lists = self.layout.lists;
        Ok(Some(self.session.download_range(self.hbm, self.layout.offset(lists), lists.bytes())?))
    }
    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        BatchEngine::logit_rows(self)
    }
    fn tell(&mut self, event: LaneEvent<'_>) {
        if let Some(taps) = &mut self.taps {
            let of = self.drafts.as_ref().map_or(StepPlanes::Shared(1), Drafts::planes);
            taps.told(&mut self.session, event, of);
        }
    }
    fn progress(&mut self) -> LaneProgress<'_> {
        self.owner.progress()
    }
    fn lane_retired(&mut self, lane: usize) {
        if let Some(d) = &mut self.drafts {
            d.retired(lane);
        }
        if let Some((rt, st)) = &mut self.steer {
            let session = &mut self.session;
            st.retire_lane(lane, || rt.retire_lane(session, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.images.inputs.forget(lane);
            if let Some(m) = p.marks.get_mut(lane) {
                m.clear();
            }
        }
    }
    fn lane_fault(&self) -> Result<()> {
        self.check_steer_fault().map_err(Into::into)
    }
    fn auto_probe_row(&self, lane: usize) -> Option<usize> {
        self.steer.as_ref().and_then(|(_, st)| st.auto_probe_row(lane))
    }
    fn resolve_auto_verdict(
        &mut self,
        lane: usize,
        from_tile: Option<(usize, usize)>,
    ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
        let Some((reading, vrow)) = self.steer.as_mut().and_then(|(_, st)| st.take_auto_probe(lane)) else {
            return Ok(None);
        };
        let row_bytes = u64::from(HIDDEN) * 2;
        let off = match from_tile {
            Some((base, _)) => {
                let pf_out = self
                    .layout
                    .model
                    .as_ref()
                    .and_then(|m| m.prefill.steer)
                    .ok_or("Muse Glimmer batch prefill steer buffer missing")?
                    .1;
                self.layout.offset(pf_out) + ((vrow - base) as u64) * row_bytes
            }
            None => {
                let (_, _, steer_out) = self
                    .layout
                    .steer
                    .ok_or("Muse Glimmer batch steer output buffer missing")?;
                self.layout.offset(steer_out) + (lane as u64) * row_bytes
            }
        };
        self.session.audit_sobs()?;
        let raw = self.session.download_range(self.hbm, off, row_bytes)?;
        let (rt, st) = self.steer.as_mut().ok_or("Muse Glimmer batch steering runtime missing")?;
        let (verdict, mark) = rt.eval_auto_verdict(&mut self.session, lane, reading, &raw)?;
        if verdict.armed && verdict.dose != 0.0 {
            st.set_started(lane, rt.current_dose(lane), mark);
        }
        Ok(Some(verdict))
    }
    fn lanes_cleared(&mut self) {
        self.owner.clear();
        if let Some((rt, st)) = &mut self.steer {
            let session = &mut self.session;
            st.reset_all(|lane| rt.retire_lane(session, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.images.inputs.clear();
            for m in &mut p.marks {
                m.clear();
            }
        }
    }
}

/// The images of the lanes.
struct Pictures {
    images: LaneImages,
    /// The encoder on the card (`None`: it is on the host).
    card: Option<CardVision>,
    /// The images of each lane's request as the table of kept prompts compares them.
    marks: Vec<Vec<ImageId>>,
}

impl Pictures {
    fn new(cfg: &EngineConfig, lanes: usize, spec: VisionSpec, encoder: Vision) -> std::result::Result<Self, String> {
        let (card, at) = match encoder {
            Vision::Card(card) => (Some(card), LaneEncoder::Card),
            Vision::Host(host) => (None, LaneEncoder::Host(EncoderThread::start(lanes, move |img, stop| host.encode(img, stop))?)),
        };
        Ok(Self::at(cfg, lanes, spec, card, at))
    }

    fn at(cfg: &EngineConfig, lanes: usize, spec: VisionSpec, card: Option<CardVision>, at: LaneEncoder<PreparedImage>) -> Self {
        let limits = ImageLimits::new("Muse Glimmer", cfg, Some(&spec));
        Self { images: LaneImages::new(spec, limits, LaneInputs::new(lanes, at)), card, marks: vec![Vec::new(); lanes] }
    }

    /// The request of lane `lane` with this `prompt` begins, with the images the lane was brought. A
    /// step reads the last row of a prompt by its token, so that is none of an image.
    // TODO(rusty-bends-overhaul): every row of an image is read by a prompt tile, and a request without
    // images leaves none of an earlier one in place.
    fn begin(&mut self, lane: usize, prompt: &[u32]) -> std::result::Result<(), String> {
        let (pads, marks) = (self.images.spec.pads(), &mut self.marks[lane]);
        marks.clear();
        self.images.inputs.begin(lane, prompt, |images| {
            if images.is_empty() {
                return Ok(Vec::new());
            }
            let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            let runs = image_runs(&ids, |t| pads.contains(&t), images)?;
            if runs.last().is_some_and(|&(first, n)| first + n > tiled_rows(prompt.len())) {
                return Err("the prompt ends inside an image".into());
            }
            *marks = image_ids(images, &runs);
            Ok(runs)
        })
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
        let files = load_fp8_files(&check_cfg, &spec)?;
        let steer = super::engine::steer_plan_of(&check_cfg)?;
        let kernels_dir = kernels_dir(&cfg.kernels_dir);
        let profile = crate::engine::direct_owner::staged_profile();
        let load = LaneLoad::of(&check_cfg, profile.is_some())?;
        let (_, draft_dir) = super::engine::mode_of(&check_cfg)?;
        let tapping = Tapping { plan: load.taps(&check_cfg, profile.is_some())?, capture: None, profile: profile.as_deref(), lease: None };
        // (ahead of the grant, as every refusal)
        let vision = image_spec(&check_cfg, &spec)
            .map(|vs| Early::load(&cfg.model_dir, load.images.as_ref().and_then(Option::as_ref)).map(|early| (vs, early)))
            .transpose()
            .map_err(|e| e.to_string())?;
        // (an encoder on the host is loaded by then and no longer in what the host has left)
        // TODO(rusty-bends-overhaul): whatever a load of several lanes takes of the host is weighed at once.
        crate::engine::direct_load::host::check(
            &super::runtime::host_steps(files.as_ref(), spec.fp8_quantized, load.drafter, load.formats, load_threads()),
            vision.as_ref().map(|(vs, _)| LaneImages::stage(&check_cfg, vs)),
        )?;
        let fp8 = files.as_ref().filter(|_| spec.fp8_weights);
        let readout = Readout::prepare(&cfg.model_dir, &spec, load.drafter, files.as_ref()).map_err(|e| e.to_string())?;
        let files = WeightFiles::open(&cfg.model_dir, draft_dir.as_deref())?;
        let rest = |engine: &mut BatchEngine| {
            if let Some(vision) = vision {
                engine.open_images(&check_cfg, &files.model, &load, vision, &kernels_dir)?;
            }
            engine.bind_taps(&cfg.model_dir)
        };
        let ended = Ended::default();
        let mut engine = BatchEngine::open_with_parent(&cfg.model_dir, &files, &kernels_dir, h6, &load, fp8, readout, parent, steer, tapping, draft_dir.as_deref(), rest, &ended).map_err(|e| ended.told(e.to_string()))?;
        let ledger = engine.hbm_ledger();
        let formats = [direct_files::weights(&check_cfg, spec.fp8_weights), format!("{:?}", load.drafter)];
        let key = prompt::key(&kernels_dir, &cfg.model_dir, draft_dir.as_deref(), &formats, load.formats.cache);
        let (hosts, files) = match engine.saved(cfg.prompt_store.as_ref(), &key) {
            Ok(both) => both,
            Err(e) => return Err(engine.ends(e)),
        };
        let lanes = LaneLoop::new(&engine).with_host(hosts).with_files(files);
        Ok(Self { engine, lanes, ledger })
    }

    /// While no lane has work: saves what host memory lacks of their prompts, until `stop`.
    pub(crate) fn save_idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        self.engine.check_steer_fault()?;
        self.lanes.idle(&mut self.engine, stop)
    }

    pub(crate) fn steer_digest(&self) -> Option<[u64; 2]> {
        self.engine.steer.as_ref().map(|(rt, _)| rt.plan.digest)
    }

    pub(crate) fn check_healthy(&self) -> std::result::Result<(), String> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }

    pub(crate) fn prefix_stats(&self) -> Option<PrefixStats> {
        self.lanes.prefix_stats()
    }

    pub(crate) fn prefix_stats_of(&self, lane: usize) -> Option<PrefixStats> {
        self.lanes.prefix_stats_of(lane)
    }

    /// The image input (`None`: this load reads text alone).
    pub(super) fn images(&self) -> Option<&LaneImages> {
        self.engine.pictures.as_ref().map(|p| &p.images)
    }

    /// The images of the request that lane `lane` admits next.
    pub(super) fn bring_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
        if let Some(p) = &mut self.engine.pictures {
            p.images.inputs.bring(lane, images);
        }
    }

    pub fn clear_all(&mut self) {
        self.lanes.clear(&mut self.engine);
    }

    pub(crate) fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> std::result::Result<(), String> {
        self.engine.set_steer_dose_next(lane, dose)
    }

    pub(crate) fn set_steer_auto_next(
        &mut self,
        lane: usize,
        reading: Option<usize>,
        verdict_row: usize,
    ) -> std::result::Result<(), String> {
        self.engine.set_steer_auto_next(lane, reading, verdict_row)
    }

    pub(crate) fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> std::result::Result<(), String> {
        if self.engine.set_steer_dose_live(lane, dose)? {
            self.lanes.steer_taint(lane);
        }
        Ok(())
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
        self.engine.check_steer_fault()?;
        let res = self.lanes.step(&mut self.engine, admits, cancels, host)?;
        self.engine.check_steer_fault()?;
        Ok(res)
    }

    pub fn close(self) -> Result<()> {
        self.engine.close()
    }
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
    use crate::engine::direct_owner::command::batch::Batch;
    let mut prompt_ids_file: Option<PathBuf> = None;
    let mut repeat_prompts = 0usize;
    let mut kv = None;
    let mut assistant = None;
    let mut draft_fp8 = None;
    let mut no_cache = false;
    let mut head = crate::engine::lm_head::LmHeadPrecision::Bf16;
    let mut batch = Batch::new("mg", 32, 256);
    batch.kernels = Some(kernels_dir("".as_ref()));
    let mut batch = batch.parse(args, |b, flag, value| {
        match flag {
            "--draft-model" => {
                if assistant.replace(PathBuf::from(value()?)).is_some() {
                    return Err("--draft-model is given twice".into());
                }
            }
            "--draft-fp8" => draft_fp8 = Some(match value()?.as_str() {
                "0" => false,
                "1" => true,
                _ => return Err("--draft-fp8 takes 0 or 1".into()),
            }),
            "--no-cache" => no_cache = true,
            "--mg-direct" => b.h6 = Some(value()?.into()),
            "--prompts-jsonl" => b.prompts = Some(value()?.into()),
            "--out-jsonl" => b.out = Some(value()?.into()),
            "--prompt-ids-file" => prompt_ids_file = Some(value()?.into()),
            "--repeat-prompts" => repeat_prompts = value()?.parse().map_err(|e| format!("bad repeat-prompts: {e}"))?,
            "--lm-head" => head = crate::engine::lm_head::LmHeadPrecision::parse(&value()?)
                .filter(|p| !matches!(p, crate::engine::lm_head::LmHeadPrecision::Fp8Amax))
                .ok_or("--lm-head takes bf16 or fp8")?,
            "--kv-cache" => kv = Some(crate::core::kv_cache::parse_kv_cache(&value()?).ok_or("--kv-cache takes bf16, bf16-fp8 or fp8")?),
            other if b.h6.is_none() && !other.starts_with('-') => b.h6 = Some(other.into()),
            _ => return Err(b.unknown(flag)),
        }
        Ok(())
    })?;
    let df_args = batch.dfusion.take().unwrap_or_default();
    let (mut cfg, h6_path) = batch.config()?;
    crate::engine::direct_hbm::check_in_process_placement(&cfg)?;
    cfg.lm_head = head;
    cfg.no_cache = no_cache;
    if let Some(draft_model) = assistant {
        use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
        cfg.spec = Some(SpecConfig { method: SpecMethod::DFlash2 { draft_model }, draft_k: vec![super::fusion::WIDTH] });
        cfg.step.draft_fp8 = draft_fp8;
    } else if draft_fp8.is_some() {
        return Err("--draft-fp8 needs --draft-model".into());
    }
    if let Some((dtype, values)) = kv {
        (cfg.kv_dtype, cfg.kv_fp8_values) = (dtype, values);
    }
    let (model_dir, kernels_dir) = (&cfg.model_dir, &cfg.kernels_dir);
    let (lanes, max_ctx, max_new) = (batch.lanes, u32::try_from(cfg.max_ctx)?, usize::try_from(batch.params.max_new)?);
    let crate::engine::GenParams { temperature, top_k, top_p, seed, stop_on_eos, .. } = batch.params;
    let top_k = usize::try_from(top_k)?;
    let tok = std::sync::Arc::new(Tokenizer::from_model_dir(model_dir)?);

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
    } else if batch.prompts.is_some() {
        for (id, ids, limit) in batch.read(VOCAB as u64, Some(&tok))? {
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
    crate::nic::options::untapped_reason("Muse Glimmer Direct batch", "this command serves no request that could show them")?;
    let spec = super::descriptor(&cfg)?;
    let formats = super::engine::batch_formats_of(&cfg)?;
    let files = load_fp8_files(&cfg, &spec)?;
    let teacher = BatchTeacher::open(df_args, &cfg, Some(tok.clone()))?;
    let (mode, draft_dir) = super::engine::mode_of(&cfg)?;
    let drafter = super::engine::drafter_of(&cfg, mode);
    let load = LaneLoad { drafter, no_cache, ..LaneLoad::text(lanes, max_ctx, formats, LaneKeep::default()) };
    crate::engine::direct_load::host::check(&super::runtime::host_steps(files.as_ref(), spec.fp8_quantized, drafter, formats, load_threads()), [])?;
    let fp8 = files.as_ref().filter(|_| spec.fp8_weights);
    let readout = Readout::prepare(model_dir, &spec, drafter, files.as_ref())?;
    let weights = WeightFiles::open(model_dir, draft_dir.as_deref())?;
    let ended = Ended::default();
    let mut engine = BatchEngine::open_with_parent(model_dir, &weights, kernels_dir, h6_path, &load, fp8, readout,
        None, None, Tapping::none(), draft_dir.as_deref(), |_| Ok(()), &ended)
        .map_err(|e| ended.told(e.to_string()))?;
    let run = (|| -> Result<()> {
        let foreground = teacher.as_ref().map(BatchTeacher::foreground);
        let mut writer = match &batch.out {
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
    use crate::engine::draft_rows::{Rows, BLOCK};
    use crate::engine::direct_lanes::{stage_pieces, tiles_left, STAGE_COPIES_PER_PROGRAM, STAGE_COPY};

    /// Where the readers of a step look: the output row and the query block of each lane lie one behind
    /// the other in planes that no other layer and no kept prompt writes, the keys are each lane's own,
    /// and the rest of the layout is the one of a load nobody reads.
    #[test]
    fn the_rows_of_several_lanes_are_where_their_readers_look() {
        use crate::engine::insight::direct::Lanes;
        use crate::engine::insight::TapModel;
        let keep = LaneKeep { slots: 1, ..LaneKeep::default() };
        for (lanes, ctx, fp8, steer_layer) in [(2, 32_768, false, None), (4, 262_144, true, None), (3, 40_960, false, Some(26)), (24, 8192, true, None)] {
            let plain = LaneLoad { steer_layer, ..LaneLoad::text(lanes, ctx, fp8, keep) };
            let paged = matches!(plain.attn().unwrap(), LaneAttn::Paged { .. });
            let (n, model) = (u64::from(lanes), TapModel { kv_chunk: plain.key_rows().unwrap(), ..taps::model() });
            let plan = DirectPlan::planned_lanes(model, ctx.into(), Lanes { count: n, rows: n }, true, true, false).unwrap();
            let load = plain.clone().read_by(Some(&plan)).unwrap();
            let (bare, l) = (plain.planned().unwrap(), load.planned().unwrap());
            let (radar, probe) = (plan.radar_unit().unwrap() as usize, plan.probe_unit().unwrap() as usize);
            let (query_row, hidden_row) = plan.row_bytes();

            // the planes come behind every other span but the kept prompts', and each layer has its own
            assert_eq!((bare.res, bare.q_grouped, bare.lists, bare.layers[51].k_cache), (l.res, l.q_grouped, l.lists, l.layers[51].k_cache));
            assert_eq!((l.total_bytes - bare.total_bytes, bare.plane_bytes), (l.plane_bytes, 0));
            let mut planes: Vec<Span> = (0..N_LAYERS).map(|i| l.kept_rows(i, 1).unwrap()).chain([l.queries(radar)]).collect();
            assert!(planes[..N_LAYERS].iter().all(|p| p.bytes() == n * hidden_row));
            planes.extend(&l.kept);
            planes.sort_by_key(|p| p.address());
            assert!(planes.windows(2).all(|w| w[0].address() + w[0].bytes() <= w[1].address()));
            assert!(planes[0].address() >= l.lists.address() + l.lists.bytes());
            assert!(bare.kept_rows(probe, 1).is_none() && bare.kept_queries(radar, 1).unwrap().is_none());

            // a layer reads the rows the one before it left, or what steering made of them
            for i in 0..N_LAYERS {
                let (inp, mid, out) = l.layer_io(i);
                assert_eq!((out, mid), (l.kept_rows(i, 1).unwrap(), bare.layer_io(i).1));
                let steered = steer_layer.is_some_and(|s| s + 1 == i);
                assert!(i == 0 || steered || inp == l.kept_rows(i - 1, 1).unwrap());
                assert!(!steered || inp == l.steer.unwrap().2);
            }
            assert_eq!(l.final_residual(), l.kept_rows(N_LAYERS - 1, 1).unwrap());

            // lane `b`'s queries are the ones its attention reads, and its keys the ones it wrote
            let blocks = l.kept_queries(radar, 1).unwrap().unwrap();
            assert!(blocks.len() == lanes as usize && blocks.iter().all(|q| q.bytes() == query_row));
            assert_eq!((l.queries(radar - 1), l.queries(radar + 4)), (l.q_grouped, l.q_grouped));
            for lane in 0..if paged { lanes } else { 0 } {
                assert_eq!(l.prep_views(radar, lane).unwrap()[3], blocks[lane as usize]);
            }
            let mut keys: Vec<Span> = (0..lanes as usize).map(|lane| taps::lane_keys(&l, radar as u64, lane).unwrap()).collect();
            assert_eq!(l.staging().is_some(), paged);
            keys.extend(l.staging().map(|one| taps::keys_span(one, radar as u64, ctx.into()).unwrap()));
            plan.check_keys(&keys).unwrap();
            assert!(taps::lane_keys(&l, radar as u64 - 1, 0).is_err() && taps::lane_keys(&l, N_LAYERS as u64, 0).is_err());

            // the plan a parent admits is the worker's: the planes and the readers' memory, and nothing else
            let (report, total) = load.report().unwrap();
            let readers = taps::workspace_bytes(Some(&plan)).unwrap();
            assert!(report.matches_plan(total) && readers > 0);
            assert_eq!(total, plain.bytes().unwrap() + l.plane_bytes + readers);
            assert_eq!((report.part_bytes("tap-planes"), report.part_bytes("nic-taps")), (l.plane_bytes, readers));
        }
    }

    /// Every number of lanes that drafts has room for all displays, and a step a lane takes alone leaves
    /// its rows in that lane's part of the planes of a step of all.
    #[test]
    fn lanes_that_draft_are_read_in_shared_steps_and_in_their_own() {
        use crate::engine::insight::{direct::Lanes, TapModel};
        for (lanes, ctx) in [(2u32, 65_536u32), (8, 65_536), (12, 32_768), (MAX_JOINT_LANES, 16_384)] {
            let plain = LaneLoad { drafter: Drafter::Fp8, ..LaneLoad::text(lanes, ctx, true, LaneKeep::default()) };
            let (n, each) = (u64::from(lanes), u64::from(ROWS));
            let model = TapModel { kv_chunk: plain.key_rows().unwrap(), ..taps::model() };
            let plan = DirectPlan::planned_lanes(model, ctx.into(), Lanes { count: n, rows: n * each }, true, true, true).unwrap();
            let load = plain.clone().read_by(Some(&plan)).unwrap();
            let l = load.planned().unwrap();
            assert!(load.report().unwrap().0.matches_plan(load.bytes().unwrap()));
            let (radar, probe) = (plan.radar_unit().unwrap(), plan.probe_unit().unwrap());
            let (all, queries) = (l.kept_rows(probe as usize, ROWS).unwrap(), l.kept_queries(radar as usize, ROWS).unwrap().unwrap());
            for lane in 0..lanes as usize {
                let one = l.own(lane).unwrap();
                let own = taps::hidden_span(one, probe, ROWS).unwrap();
                assert_eq!((own.address(), own.bytes() * n), (all.address() + lane as u64 * own.bytes(), all.bytes()));
                assert_eq!(taps::query_span(one, radar, ROWS).unwrap(), queries[lane]);
            }
            assert!(l.own(lanes as usize).is_none());
            // (a steered step has a dose for each lane: it is one of all)
            assert!(LaneLoad { steer_layer: Some(26), ..plain.clone() }.planned().unwrap().own(0).is_none());
            // a drafted step leaves every layer's rows where they are read, a steered layer's before its steering
            for steer_layer in [None, Some(26), Some(probe as usize), Some(N_LAYERS - 1)] {
                let l = LaneLoad { steer_layer, ..load.clone() }.planned().unwrap();
                let joint = &l.draft.as_ref().unwrap().1;
                for i in 0..N_LAYERS {
                    let (inp, _, out) = joint.all.block.layer_io(i);
                    assert_eq!(out, l.kept_rows(i, ROWS).unwrap(), "layer {i} of a step steered at {steer_layer:?}");
                    let steered = steer_layer.filter(|s| s + 1 == i).map(|_| joint.all.block.steer.unwrap().2);
                    assert!(i == 0 || inp == steered.unwrap_or_else(|| l.kept_rows(i - 1, ROWS).unwrap()));
                    for (lane, one) in joint.lanes.iter().enumerate() {
                        let part = one.block.layer_io(i).2;
                        assert_eq!((part.address(), part.bytes() * n), (out.address() + lane as u64 * part.bytes(), out.bytes()));
                    }
                }
            }
        }
        // (nor are there any where a lane's chunks are staged)
        let long = LaneLoad { drafter: Drafter::Fp8, ..LaneLoad::text(2, 344_064, true, LaneKeep::default()) }.planned().unwrap();
        assert!(long.drafts() && long.own(0).is_none());
    }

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
            assert_eq!(total_bf16, req_bf16 + crate::engine::shared::session_size::STOCK_RESERVE);
            assert!(report_bf16.totals()[3] > 0);
            assert!(
                req_bf16 < 70 * (1u64 << 30),
                "BF16 lanes={lanes} ctx={ctx} exceeded 70 GiB: {:.2} GiB",
                req_bf16 as f64 / (1u64 << 30) as f64
            );

            // Compare weight bytes with identical attention and cache layouts.
            let formats = Formats { cache: Numbers::Bf16, ..Formats::from(true) };
            let req_fp8 = BatchLayout::required_hbm_bytes_mode(lanes, ctx, formats).unwrap();
            let (report_fp8, total_fp8) = plan_report_batch_mode(lanes, ctx, formats, LaneKeep::default()).unwrap();
            assert_eq!(total_fp8, serving_bytes_batch_mode(lanes, ctx, formats, LaneKeep::default()).unwrap());
            assert!(report_fp8.matches_plan(total_fp8));
            assert_eq!(total_fp8, req_fp8 + crate::engine::shared::session_size::STOCK_RESERVE);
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
    fn fp8_output_fits_single_paged_and_joint_lane_programs() {
        for lanes in [1, 2, 16, 32, 64] {
            for cache in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8] {
                for fp8 in [false, true] {
                    let formats = Formats { cache, head_fp8: true, ..Formats::from(fp8) };
                    let load = LaneLoad::text(lanes, 4096, formats, LaneKeep::default());
                    let l = load.planned().unwrap();
                    let a = l.head_input.unwrap();
                    assert_eq!(a.bytes(), u64::from(lanes * HIDDEN));
                    let p = joint::over(super::super::catalog::dg_rmsnorm_both_rows(), lanes);
                    checked_args(p, &[l.final_residual(), l.final_norm, l.nrm_a, a]).unwrap();
                    dense_nk_op(true, lanes, HIDDEN, VOCAB_PAD, a, l.lm_head, l.logits_raw).unwrap();
                    if lanes <= MAX_JOINT_LANES {
                        let d = LaneLoad { drafter: Drafter::Fp8, ..load }.planned().unwrap();
                        let j = &d.draft.as_ref().unwrap().1;
                        assert_eq!(j.all.block.head_input.unwrap().bytes(), u64::from(lanes * ROWS * HIDDEN));
                        assert_eq!(j.all.lm_head, j.all.draft.lm_head);
                    }
                }
            }
        }
    }

    #[test]
    fn batch_fp8_graph_shapes_and_abi_validate_cleanly() {
        for lanes in [1u32, 2, 4, 8, 12, 16, 24, 32, 64] {
            for max_ctx in [512u32, 4096, 8192] {
                let formats = Formats { cache: Numbers::Bf16, ..Formats::from(true) };
                let req = BatchLayout::required_hbm_bytes_mode(lanes, max_ctx, formats).unwrap();
                let layout = BatchLayout::build_attn(0x1001_6000_8000_0000, req, lanes, max_ctx, formats, LaneAttn::Single, None, Drafter::Absent).unwrap();
                let f8 = layout.fp8.expect("FP8 scratch must be allocated");
                let progs = batch_programs(lanes, max_ctx);
                let fp8_progs = batch_fp8_programs(lanes);

                // Embed and readout programs
                checked_args(progs[0], &[layout.embed_tokens, layout.tok_ids, layout.res[0]]).unwrap();
                checked_args(progs[2], &[layout.final_residual(), layout.final_norm, layout.nrm_a]).unwrap();
                dense_nk_op(false, lanes, HIDDEN, VOCAB_PAD, layout.nrm_a, layout.lm_head, layout.logits_raw).unwrap();
                checked_args(progs[10], &[layout.logits_raw, layout.logits_out]).unwrap();
                checked_args(progs[11], &[layout.logits_out, layout.lists]).unwrap();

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
    fn the_batch_command_takes_the_values_of_its_lanes() {
        let run = |word: &str| run_cli(&["--kv-cache".to_string(), word.into()]).unwrap_err().to_string();
        assert!(run("bf16").contains("requires --model") && run("bf16-fp8").contains("requires --model"));
        assert!(run("bf32").contains("--kv-cache takes bf16, bf16-fp8 or fp8"));
        for cache in [Numbers::Values8, Numbers::Fp8] {
            let formats = Formats { cache, ..Formats::BF16 };
            let build = BatchLayout::build_attn(0x1001_6000_8000_0000, 128 << 30, 32, 4096, formats, LaneAttn::Single, None, Drafter::Absent);
            assert!(build.is_err());
        }
        // the plan of the lanes names what they hold
        let named = |lanes, ctx, values8| {
            let load = LaneLoad::text(lanes, ctx, Formats::resolve(super::super::layout::WeightMode::Fp8, Some(values8)), LaneKeep::default());
            let kv = load.report().unwrap().0.log_lines().into_iter().find(|line| line.contains("kv-batch")).unwrap();
            (kv.contains("fp8 values"), kv.contains("bf16"))
        };
        assert_eq!([named(2, 65_536, true), named(2, 65_536, false), named(32, 4096, false)], [(true, true), (false, true), (false, true)]);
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
                let (report, total) = plan_report_batch_mode(lanes, ctx, fp8, LaneKeep::default()).unwrap();
                assert_eq!(total, serving_bytes_batch_mode(lanes, ctx, fp8, LaneKeep::default()).unwrap());
                assert!(report.matches_plan(total));
                assert!(total < 90 * (1u64 << 30), "{lanes} x {ctx} fp8={fp8}: {:.2} GiB", gib(total));
                let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, fp8).unwrap();
                // 13 full layers: K and paired V of whole chunks; 39 rings: K and V of SWA_RING keys.
                let keys = u64::from(chunks) * u64::from(KV_CHUNK);
                let per_key = u64::from(N_KV_HEADS) * u64::from(HEAD_DIM) * if fp8 { 2 + 1 } else { 2 + 2 };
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
        let l = BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single, None, Drafter::Absent).unwrap();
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
            use super::super::layout::WeightMode;
            for (weights, cache) in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8].into_iter()
                .flat_map(|c| [WeightMode::Bf16, WeightMode::Fp8, WeightMode::Lbf16].map(|w| (w, c))) {
                let fp8 = weights.is_fp8();
                let formats = Formats { cache, weights, head_fp8: false };
                let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, formats).unwrap();
                let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, formats).unwrap();
                let m = layout.model.as_ref().unwrap();
                let pg = layout.paged().unwrap();
                assert_eq!(layout.kv_bytes, u64::from(lanes) * m.kv_bytes);
                let last = layout.k_page(3, lanes - 1, pg.chunks - 1, 1, 3).unwrap();
                assert_eq!(last.bytes(), m.pages.stage_k_page(1, 3).unwrap().bytes());
                assert_eq!(last.address() + last.bytes(), layout.layers[3].k_cache.address() + layout.layers[3].k_cache.bytes());
                for l in [0usize, 3, 50, 51] {
                    let mut seen: Vec<Span> = Vec::new();
                    for lane in 0..lanes {
                        let views = layout.prep_views(l, lane).unwrap();
                        let [q, kv, line, q_out, k, v] = views;
                        if is_full_layer(l) {
                            attn_prep_vp_nope_args(
                                attn_prep_vp_nope_t1(m.cache), 1, &[HEAD_DIM, ROWS_Q, N_KV_HEADS], m, q, kv, line, m.layers[l].scale, q_out, k, v,
                            )
                            .unwrap_or_else(|e| panic!("nope prep {lanes}x{ctx} lane {lane}: {e}"));
                        } else {
                            checked_args(attn_prep_vp_rope_t1(m.cache), &attn_prep_vp_rope_views(
                                m.cache.values8(), [q, kv, line, layout.rope_cos, layout.rope_sin], m.layers[l].scale, None, [q_out, k, v],
                            ))
                                .unwrap_or_else(|e| panic!("rope prep {lanes}x{ctx} lane {lane}: {e}"));
                            // A ring's two K heads split the lane's ring K.
                            let (h0, h1) = (layout.k_ring_head(l, lane, 0).unwrap(), layout.k_ring_head(l, lane, 1).unwrap());
                            inside(k, h0);
                            inside(k, h1);
                            assert!(!h0.overlaps(h1) && h0.bytes() + h1.bytes() == k.bytes());
                        }
                        let gate = match (fp8, cache.values8()) {
                            (true, _) => attn_gate_f32_fp8_t1(),
                            (false, true) => super::super::catalog::attn_gate_f32_v8(),
                            _ => attn_gate_f32_t1(),
                        };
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
        check_prompt_staging(Formats::BF16);
        for cache in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8] {
            check_prompt_staging(Formats { weights: super::super::layout::WeightMode::Lbf16, cache, head_fp8: false });
        }
    }

    fn check_prompt_staging(formats: Formats) {
        let (lanes, ctx) = (3u32, 40_960u32);
        let req = BatchLayout::required_hbm_bytes_mode(lanes, ctx, formats).unwrap();
        let layout = BatchLayout::build_mode(0x1001_6000_8000_0000, req, lanes, ctx, formats).unwrap();
        let m = layout.model.as_ref().unwrap();
        let chunks = layout.paged().unwrap().chunks;
        assert_eq!((m.base, m.kv_chunks, chunks), (layout.base, 3, 3));
        // Everything the batch adds lies past the one-lane layout.
        let model_end = m.base + m.total_bytes;
        let batch_spans = layout
            .layers
            .iter()
            .flat_map(|ls| [ls.k_cache, ls.v_cache])
            .chain([layout.tok_ids, layout.cursors, layout.q_buf, layout.kv_buf, layout.logits_out, layout.lists]);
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
        let single = BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single, None, Drafter::Absent).unwrap();
        assert!(single.stage_pairs(0, None).is_err());
    }

    #[test]
    fn kept_positions_have_places_behind_the_lanes_own_layout() {
        for fp8 in [false, true] {
            let (lanes, ctx) = (3u32, 40_960u32);
            let four = LaneKeep { slots: 4, ..LaneKeep::default() };
            let planned = |kept| LaneLoad::text(lanes, ctx, fp8, kept).planned().unwrap();
            let (bare, kept) = (planned(LaneKeep::default()), planned(four));
            let rings = kept.model.as_ref().unwrap().rings[0];
            let pairs = kept.kept_pairs().unwrap();
            assert_eq!((pairs.len(), bare.kept_pairs().unwrap().len()), (12, 0));
            for (i, p) in pairs.iter().enumerate() {
                assert!(p.len() == 1 && p[0].0 == rings && p[0].1.bytes() == rings.bytes());
                assert_eq!(p[0].1.address(), bare.base + bare.total_bytes + i as u64 * rings.bytes());
            }
            // Host memory saves each lane's own rows and positions.
            for (lane, (of, slots)) in kept.lane_states().unwrap().iter().enumerate() {
                let own = &of.lane_rows(slots).unwrap();
                let rows = own.layout(512).unwrap();
                assert_eq!((rows.rows.tiles(), rows.slots.len()), (u64::from(ctx.next_multiple_of(KV_CHUNK)) / 512, 4));
                for (slot, place) in rows.slots.iter().enumerate() {
                    let b = pairs[lane * 4 + slot][0].1;
                    assert_eq!(place[..], [(b.address(), b.bytes())]);
                }
                let caches = (0..N_LAYERS).filter(|&l| is_full_layer(l)).map(|l| kept.lane_cache(l, lane as u32).unwrap()).flat_map(|(k, v)| [k, v]);
                let all: u64 = (0..rows.rows.tiles()).flat_map(|t| rows.rows.tile_ranges(t).unwrap()).map(|r| r.1).sum();
                assert_eq!(all, caches.map(|c| c.bytes()).sum::<u64>());
                of.contents_of(of.lane_rows(slots).unwrap()).unwrap().check_lane(own, 512, of.every).unwrap();
            }
            // The lanes' own spans are where they are without them, and the report names the rest.
            assert_eq!(bare.kv_spans(), kept.kv_spans());
            assert_eq!(kept.total_bytes, (bare.total_bytes + 12 * rings.bytes()).next_multiple_of(4096));
            let (report, total) = plan_report_batch_mode(lanes, ctx, fp8, four).unwrap();
            assert_eq!((report.total_bytes(), report.part_bytes(super::super::engine::PREFIX_PART)), (total, 12 * rings.bytes()));
            assert_eq!(total, serving_bytes_batch_mode(lanes, ctx, fp8, four).unwrap());

            // Shelves lie behind them all: whole chunks of the paged caches and one position each.
            let with = LaneKeep { shelves: 2, rows: 2 * u64::from(KV_CHUNK), ..four };
            let shelved = planned(with);
            assert_eq!((shelved.slots(), shelved.kept.len()), (4, 14));
            assert_eq!(shelved.kept[..12], kept.kept[..]);
            assert_eq!(shelved.lane_states().unwrap()[2].1.len(), 4);
            let mut own: Vec<Span> = shelved.kept.clone();
            for shelf in lanes..lanes + 2 {
                for c in 0..2 {
                    let (there, here) = (shelved.stage_pairs(shelf, Some(c)).unwrap(), shelved.stage_pairs(0, Some(c)).unwrap());
                    assert!(there.iter().zip(&here).all(|(a, b)| a.0 == b.0) && there.len() == here.len());
                    own.extend(there.iter().map(|p| p.1));
                }
                assert!(shelved.stage_pairs(shelf, Some(2)).is_err());
            }
            assert!(shelved.stage_pairs(lanes + 2, Some(0)).is_err());
            own.sort_by_key(|s| s.address());
            assert!(own.windows(2).all(|w| w[0].address() + w[0].bytes() == w[1].address()));
            assert_eq!(own[0].address(), bare.base + bare.total_bytes);
            let (report, total) = plan_report_batch_mode(lanes, ctx, fp8, with).unwrap();
            assert_eq!((report.total_bytes(), report.part_bytes("kv-park")), (total, shelved.shelf_bytes()));
            assert_eq!(shelved.total_bytes, (kept.total_bytes + shelved.shelf_bytes()).next_multiple_of(4096));
        }
        let single = BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single, None, Drafter::Absent).unwrap();
        let bytes = single.total_bytes;
        let single = single.keeping(LaneKeep { slots: 4, ..LaneKeep::default() }).unwrap();
        assert_eq!((single.total_bytes, single.kept.len()), (bytes, 0));
    }

    /// What the lanes keep, as the load laid it out before its sizes had one owner (befd9c99a): the rings of
    /// every kept position, lane after lane and then the shelves', and behind them each shelf's K and V
    /// chunks, layer after layer, by offset and size from the end of the lanes' own layout on. Any other
    /// order, gap or size fails.
    #[test]
    fn the_kept_places_of_the_lanes_are_those_of_the_recorded_layouts() {
        use crate::engine::direct_lanes::retention_mark;
        let keep = |slots, shelves, rows| LaneKeep { slots, shelves, rows };
        let chunk = u64::from(KV_CHUNK);
        let cases = [
            ("BF16", 3u32, 40_960u32, false, Drafter::Absent, keep(4, 0, 0)),
            ("BF16 shelves", 3, 40_960, false, Drafter::Absent, keep(4, 2, 2 * chunk)),
            ("FP8 values", 3, 40_960, true, Drafter::Absent, keep(4, 2, 2 * chunk)),
            ("FP8 one row more", 2, 32_768, true, Drafter::Absent, keep(1, 3, chunk + 1)),
            ("BF16 one row less", 2, 32_768, false, Drafter::Absent, keep(2, 1, chunk - 1)),
            ("FP8 drafting", 2, 32_768, true, Drafter::Fp8, keep(2, 1, chunk)),
            ("BF16 drafting", 4, 65_536, false, Drafter::Bf16, keep(1, 2, 3 * chunk)),
        ];
        let mut found = vec![];
        for (name, lanes, ctx, fp8, drafter, kept) in cases {
            let load = |kept| LaneLoad { drafter, ..LaneLoad::text(lanes, ctx, fp8, kept) }.planned().unwrap();
            let (bare, l) = (load(LaneKeep::default()), load(kept));
            let first = bare.base + bare.total_bytes;
            let places: Vec<(u64, u64)> = l.kept.iter().chain(l.shelves.iter().flatten().flat_map(|(k, v)| [k, v])).map(|s| (s.address() - first, s.bytes())).collect();
            // without gaps, in this order
            let mut at = 0;
            for &(offset, bytes) in &places {
                assert_eq!(offset, at, "{name}");
                at += bytes;
            }
            assert_eq!(l.total_bytes, (bare.total_bytes + at).next_multiple_of(4096), "{name}");
            found.push((name, l.kept.len(), l.shelves.iter().map(Vec::len).sum::<usize>(), at, l.shelf_bytes(), retention_mark(places)));
        }
        let recorded: Vec<(&str, usize, usize, u64, u64, u64)> = vec![
            ("BF16", 12, 0, 1_226_833_920, 0, 1_249_127_090_513_632_842),
            ("BF16 shelves", 14, 26, 2_303_721_472, 1_076_887_552, 2_941_343_801_960_006_804),
            ("FP8 values", 14, 26, 1_727_791_104, 807_665_664, 1_209_385_474_598_663_634),
            ("FP8 one row more", 5, 39, 1_364_852_736, 1_211_498_496, 18_354_571_483_595_143_243),
            ("BF16 one row less", 5, 13, 729_284_608, 320_339_968, 6_553_820_156_506_314_651),
            ("FP8 drafting", 5, 13, 809_107_456, 292_683_776, 722_698_750_924_094_403),
            ("BF16 drafting", 6, 26, 2_236_612_608, 1_617_952_768, 3_311_250_150_157_293_209),
        ];
        assert_eq!(found, recorded);
    }

    /// Lanes that keep no position keep nothing, whatever else is asked, and neither does a single-shot layout;
    /// sizes that do not fit are refused before any place is taken.
    #[test]
    fn nothing_is_kept_without_positions_and_sizes_that_do_not_fit_are_refused() {
        let planned = |kept| LaneLoad::text(3, 40_960, true, kept).planned();
        let bare = planned(LaneKeep::default()).unwrap();
        let off = planned(LaneKeep { slots: 0, shelves: 2, rows: 8192 }).unwrap();
        assert_eq!((off.total_bytes, off.kept.len(), off.shelves.len()), (bare.total_bytes, 0, 0));
        let single = || BatchLayout::build_attn(0x1001_6000_8000_0000, 64 << 30, 4, 8192, false, LaneAttn::Single, None, Drafter::Absent).unwrap();
        let kept = single().keeping(LaneKeep { slots: u64::MAX, shelves: 2, rows: u64::MAX }).unwrap();
        assert_eq!((kept.total_bytes, kept.kept.len(), kept.shelves.len()), (single().total_bytes, 0, 0));
        const SIZES: &str = "Direct lane prefix retention exceeds the addressable size";
        for kept in [LaneKeep { slots: u64::MAX, shelves: 0, rows: 0 }, LaneKeep { slots: u64::MAX / 3, shelves: 1, rows: 4096 }, LaneKeep { slots: 1 << 50, shelves: 0, rows: 0 }, LaneKeep { slots: 1, shelves: 1, rows: u64::MAX }, LaneKeep { slots: 1, shelves: 1 << 40, rows: 1 << 40 }] {
            assert_eq!(planned(kept).err().map(|e| e.to_string()).as_deref(), Some(SIZES), "{kept:?}");
        }
        // a load that is sized and has no room in the card's memory is the allocator's to refuse
        let far = planned(LaneKeep { slots: 1 << 28, shelves: 0, rows: 0 }).err().map(|e| e.to_string());
        assert_eq!(far.as_deref(), Some("unrecognized SRAM size or invalid HBM allocation"));
    }

    /// The rows of a drafted step of several lanes: behind every other span, each lane's a part of its own
    /// of the buffers of all, with its own caches and rings; and kept positions hold both rings.
    #[test]
    fn drafting_lanes_have_rows_and_rings_of_their_own() {
        let one = LaneKeep { slots: 2, ..LaneKeep::default() };
        for (lanes, ctx, fp8, drafter) in
            [(2u32, 32_768u32, true, Drafter::Fp8), (4, 65_536, false, Drafter::Bf16), (8, 16_384, true, Drafter::Bf16), (16, 8192, true, Drafter::Fp8)]
        {
            let plain = LaneLoad::text(lanes, ctx, fp8, LaneKeep::default());
            let load = LaneLoad { drafter, ..plain.clone() };
            let (mut l, kept) = (load.planned().unwrap(), LaneLoad { kept: one, ..load.clone() }.planned().unwrap());
            assert!(l.drafts() && !plain.planned().unwrap().drafts());
            let ((report, total), n) = (load.report().unwrap(), u64::from(lanes));
            assert!(report.matches_plan(total) && total == load.bytes().unwrap());
            let (own_rings, scratch) = (l.draft_ring_bytes(), l.draft_scratch_bytes);
            assert_eq!([report.part_bytes("kv-drafter"), report.part_bytes("drafted-steps")], [own_rings, scratch]);

            let m = l.model.clone().unwrap();
            assert_eq!((m.rings.len(), own_rings), (2, n * m.rings[1].bytes()));
            let first = l.base + l.total_bytes - own_rings - scratch;
            let (rings, joint) = l.draft.as_mut().unwrap();
            assert_eq!(rings.address(), first.next_multiple_of(CACHE_LINE));
            // the buffers of all lanes are disjoint, and a lane's rows are part `i` of each
            let mut whole: Vec<Span> = joint.all.block_rows().iter().map(|s| **s).collect();
            for (i, lane) in joint.lanes.iter_mut().enumerate() {
                for (part, all) in lane.block_rows().into_iter().zip(&whole) {
                    assert_eq!((part.address(), part.bytes() * n), (all.address() + i as u64 * part.bytes(), all.bytes()));
                }
            }
            whole.extend([*rings, joint.step_taps, joint.tables]);
            whole.extend(joint.outs());
            let blocks = vec![Rows::chain([7; BLOCK]); lanes as usize];
            let at: Vec<u32> = (0..lanes).map(|i| 100 * i + 3).collect();
            let ((words, step), (asks, draft)) = (joint.step_words(&at, &blocks), joint.draft_words(&at, &vec![9; lanes as usize]));
            assert_eq!((words.bytes(), asks.bytes()), (step.len() as u64, draft.len() as u64));
            whole.extend([words, asks]);
            assert!(whole.iter().enumerate().all(|(i, a)| a.address() >= first && whole[..i].iter().all(|b| !a.overlaps(*b))));
            // each word is where the lane's programs read it
            let word = |from: Span, bytes: &[u8], s: Span| {
                let at = (s.address() - from.address()) as usize;
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            };
            for (i, lane) in joint.lanes.iter().enumerate() {
                assert_eq!((word(words, &step, lane.block.cursor), word(asks, &draft, lane.draft.cursor)), (at[i], at[i]));
                let (from, table) = ((lane.block.rows.address() - words.address()) as usize, blocks[i].table());
                assert_eq!(step[from..from + table.len()], table[..]);
                let from = (lane.draft.ids.address() - asks.address()) as usize;
                assert_eq!(draft[from..from + 64], super::super::spec::asked(9)[..]);
                let from = i * 64;
                assert_eq!((step[from..from + 4].to_vec(), draft[from..from + 64].to_vec()), (7u32.to_le_bytes().to_vec(), super::super::spec::asked(9).to_vec()));
            }
            assert_eq!((joint.all.block.tok_ids.address(), joint.all.draft.ids.address()), (words.address(), asks.address()));
            // rows of a step stay inside the caches
            let end = joint.all.max_kv_tokens();
            assert!(joint.fits([0, end - ROWS].into_iter()) && !joint.fits([0, end - ROWS + 1].into_iter()));

            // the caches are the lanes' own, and the drafter's rings part `i` of theirs
            let (rings, joint) = l.draft.as_ref().unwrap();
            for (i, lane) in joint.lanes.iter().enumerate().chain(joint.own.iter().enumerate()) {
                for (at, s) in lane.layers.iter().enumerate() {
                    assert_eq!((s.k_cache, s.v_cache), l.lane_cache(at, i as u32).unwrap());
                }
                let own = rings.subspan(i as u64 * m.rings[1].bytes(), m.rings[1].bytes()).unwrap();
                let caches: Vec<Span> = lane.draft.layers.iter().flat_map(|l| [l.k_cache, l.v_cache]).collect();
                assert!(caches.iter().all(|c| c.address() >= own.address() && c.address() + c.bytes() <= own.address() + own.bytes()));
                let staged = l.stage_pairs(i as u32, None).unwrap();
                assert_eq!((staged.len(), staged[1]), (2, (m.rings[1], own)));
            }

            // a lane's own step differs from the one-lane layout's in the caches alone
            for x in &joint.own {
                let (mut x, mut one) = (x.clone(), m.clone());
                assert!(x.block_rows().iter().map(|s| **s).eq(one.block_rows().iter().map(|s| **s)));
                assert_eq!((x.block.tok_ids, x.draft.ids, x.block.logits_out), (one.block.tok_ids, one.draft.ids, one.block.logits_out));
            }

            // a kept position holds both rings
            let each = m.rings[0].bytes() + m.rings[1].bytes();
            let pairs = kept.kept_pairs().unwrap();
            assert_eq!(pairs.len() as u64, 2 * n);
            assert!(pairs.iter().all(|p| p.len() == 2 && p.iter().map(|x| x.1.bytes()).sum::<u64>() == each));
            let lanes = kept.lane_states().unwrap();
            assert!(lanes.iter().all(|(of, slots)| of.lane_rows(slots).unwrap().layout(512).unwrap().slots.iter().all(|s| s.len() == 2)));
            // and fills the file of one lane with this drafter: the target's ring, then the drafter's
            let (first, slots) = &lanes[0];
            let of = first.contents_of(first.lane_rows(slots).unwrap()).unwrap();
            assert_eq!([&of.state, &of.drafter].map(|p| p.iter().map(|s| s.bytes()).sum::<u64>()), [m.rings[0].bytes(), m.rings[1].bytes()]);
            for (lane, slots) in &lanes {
                of.check_lane(&lane.lane_rows(slots).unwrap(), 512, lane.every).unwrap();
            }
        }
        // more lanes than one product takes the rows of
        let many = LaneLoad { drafter: Drafter::Fp8, ..LaneLoad::text(MAX_JOINT_LANES + 1, 4096, true, LaneKeep::default()) };
        assert!(many.attn().unwrap_err().contains("draft together") && many.planned().is_err() && many.bytes().is_err());
    }

    /// Images add the encoder to the plan and nothing else, and are read by lanes with prompt tiles.
    #[test]
    fn lanes_that_take_images_are_planned_with_their_encoder() {
        use crate::engine::muse_glimmer::vision::card::tower;
        let one = LaneKeep { slots: 1, ..LaneKeep::default() };
        for (lanes, ctx, fp8, patches) in [(4u32, 65_536u32, false, 8192u64), (2, 131_072, true, 1024), (16, 4096, false, 256), (24, 4096, true, 256)] {
            let formats = Formats { cache: Numbers::Bf16, ..Formats::from(fp8) };
            let text = LaneLoad::text(lanes, ctx, formats, one);
            let load = |images| LaneLoad { images: Some(images), ..text.clone() };
            let (card, host) = (load(Some(tower(patches).unwrap())), load(None));
            assert!(matches!(card.attn().unwrap(), LaneAttn::Paged { .. }), "{lanes} x {ctx}");
            let (planned, split) = (card.planned().unwrap(), card.encoder().unwrap().unwrap());
            assert_eq!(planned.total_bytes, host.planned().unwrap().total_bytes);
            assert_eq!(host.encoder().unwrap(), None);
            let ((with, total), (without, bare)) = (card.report().unwrap(), host.report().unwrap());
            assert_eq!((card.bytes().unwrap(), host.bytes().unwrap()), (total, bare));
            assert_eq!(total, bare + split.iter().sum::<u64>());
            assert_eq!([with.part_bytes("vision-weights"), with.part_bytes("vision-scratch")], split);
            assert_eq!([without.part_bytes("vision-weights"), without.part_bytes("vision-scratch")], [0, 0]);
            assert!(with.matches_plan(total) && without.matches_plan(bare));
            // (more short lanes than the paged layout was measured with read text row by row)
            assert_eq!(matches!(text.attn().unwrap(), LaneAttn::Single), lanes > PAGED_SHORT_LANES);
            if lanes <= PAGED_SHORT_LANES {
                assert_eq!(text.bytes().unwrap(), bare);
            }
        }
    }

    /// The images of a lane's request, found in its prompt.
    #[test]
    fn a_lanes_images_are_placed_when_its_request_begins() {
        use crate::engine::direct_image::tests::image;
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        (cfg.max_ctx, cfg.vision_max_patches, cfg.vision_max_tokens) = (4096, 1024, 0);
        let pad = vs.pads()[0] as u32;
        let mut p = Pictures::at(&cfg, 2, vs.clone(), None, LaneEncoder::Card);
        let (small, large) = (image(&vs, (1, 3), 1), image(&vs, (2, 2), 2));
        let prompt = [&[7u32][..], &[pad; 3], &[8, 9], &[pad; 4], &[5]].concat();
        p.images.inputs.bring(1, vec![small.clone(), large.clone()]);
        p.begin(1, &prompt).unwrap();
        let runs = |p: &Pictures, lane: usize| p.images.inputs.lane(lane).placed().map(|(run, ..)| run).collect::<Vec<_>>();
        assert_eq!((runs(&p, 1), runs(&p, 0)), (vec![(1, 3), (6, 4)], vec![]));
        assert_eq!(p.marks[1].iter().map(|m| (m.start, m.len)).collect::<Vec<_>>(), [(1, 3), (6, 4)]);
        assert!(p.marks[1][0].pixels != p.marks[1][1].pixels && p.marks[0].is_empty());
        // the last token of a prompt is read by a step, which takes no rows of an image
        p.images.inputs.bring(1, vec![small.clone(), large.clone()]);
        assert!(p.begin(1, &prompt[..prompt.len() - 1]).unwrap_err().contains("ends inside an image"));
        assert!(p.marks[1].is_empty() && runs(&p, 1).is_empty());
        // one image too many, and one without rows in the prompt
        p.images.inputs.bring(1, vec![small.clone()]);
        assert!(p.begin(1, &prompt).is_err());
        p.images.inputs.bring(1, vec![small]);
        assert!(p.begin(1, &[1, 2, 3]).is_err());
        // a request without images behind them all: a placeholder's token is then a token like any other
        p.begin(1, &prompt).unwrap();
        assert!(p.marks[1].is_empty() && runs(&p, 1).is_empty());
    }

    #[test]
    fn steered_batch_plans_itemise_buffers_for_single_and_paged_and_leave_unsteered_unchanged() {
        for (lanes, ctx, attn) in [
            (2u32, 32_768u32, LaneAttn::Paged { chunks: 2 }),
            (4, 16_384, LaneAttn::Paged { chunks: 1 }),
            (20, 4096, LaneAttn::Single),
        ] {
            assert_eq!(lane_context(lanes, u64::from(ctx)).unwrap(), attn);
            for fp8 in [false, true] {
                let keep = LaneKeep { slots: if matches!(attn, LaneAttn::Paged { .. }) { 2 } else { 0 }, ..LaneKeep::default() };
                let mut formats = Formats::from(fp8);
                if attn == LaneAttn::Single {
                    formats.cache = Numbers::Bf16;
                }
                let (plain, plain_total) = plan_report_batch_steer(lanes, ctx, formats, keep, None).unwrap();
                let load_steer = LaneLoad { steer_layer: Some(26), ..LaneLoad::text(lanes, ctx, formats, keep) };
                let (steered, steered_total) = load_steer.report().unwrap();
                assert!(plain.matches_plan(plain_total));
                assert!(steered.matches_plan(steered_total));
                assert_eq!(plain.part_bytes("steer-direction"), 0);
                assert_eq!(plain.part_bytes("steer-workspace"), 0);
                assert!(steered.part_bytes("steer-direction") > 0);
                assert!(steered.part_bytes("steer-workspace") > 0);
                let delta = steered_total - plain_total;
                let expected = steered.part_bytes("steer-direction") + steered.part_bytes("steer-workspace");
                assert!(delta.abs_diff(expected) <= 4096, "lanes={lanes} ctx={ctx} fp8={fp8}: delta={delta} expected={expected}");
                assert_eq!(steered_total, load_steer.bytes().unwrap());

                // Verify layout routing: layer 27 reads steer_out, other layers read res ring.
                let layout = load_steer.planned().unwrap();
                let (sl, spans, steer_out) = layout.steer.expect("steer spans allocated");
                assert_eq!(sl, 26);
                assert_eq!(spans.lanes, lanes);
                assert_eq!(spans.prefill_dose.is_some(), matches!(attn, LaneAttn::Paged { .. }));
                assert_eq!(layout.layer_io(27).0, steer_out);
                assert_ne!(layout.layer_io(26).2, steer_out);
                assert_eq!(layout.final_residual(), layout.res[(2 * (N_LAYERS - 1) + 2) % 3]);

                // Trigger on last layer routes final_residual from steer_out.
                let last = LaneLoad { steer_layer: Some(N_LAYERS - 1), ..LaneLoad::text(lanes, ctx, formats, keep) }.planned().unwrap();
                assert_eq!(last.final_residual(), last.steer.unwrap().2);
            }
        }
        // LaneLoad with BOTH images (card tower) AND steering bills both encoder and steering.
        let tower = crate::engine::muse_glimmer::vision::card::tower(1024).unwrap();
        let plain_img = LaneLoad { images: Some(Some(tower.clone())), ..LaneLoad::text(2, 16_384, true, LaneKeep::default()) };
        let steer_img = LaneLoad { steer_layer: Some(26), ..plain_img.clone() };
        let (r_plain, t_plain) = plain_img.report().unwrap();
        let (r_steer, t_steer) = steer_img.report().unwrap();
        assert!(r_plain.matches_plan(t_plain) && r_steer.matches_plan(t_steer));
        assert!(r_steer.part_bytes("steer-direction") > 0 && r_steer.part_bytes("steer-workspace") > 0);
        assert!(t_steer > t_plain);
    }

    #[test]
    fn prompt_tiles_depend_on_the_prompt_length_only() {
        for len in [1usize, 2, 511, 512, 513, 1024, 1025, 32_767, 131_071] {
            let rows = tiled_rows(len);
            assert!(rows < len);
            let bases: Vec<usize> = (0..rows).step_by(PREFILL_ROWS as usize).collect();
            assert_eq!(bases.len() as u64, tiles_left(rows, 0, 512));
            for (i, &b) in bases.iter().enumerate() {
                assert!(b.is_multiple_of(PREFILL_ROWS as usize));
                assert_eq!(tiles_left(rows, b, 512), (bases.len() - i) as u64);
                // A prompt that fits a 512-multiple context leaves each tile inside it.
                let ctx = (len + 1).next_multiple_of(PREFILL_ROWS as usize);
                assert!(b + PREFILL_ROWS as usize <= ctx);
            }
            assert_eq!(tiles_left(rows, rows, 512), 0);
        }
    }

    #[test]
    fn packed_lane_layouts_share_only_the_inactive_prompt_workspace() {
        use super::super::{layout::WeightMode, runtime::{bind_sram, sram_bytes}};
        for (lanes, ctx) in [(1, MAX_CTX), (2, 131072), (3, 16896), (4, 32768), (8, 8192), (16, 4096)] {
            for cache in [Numbers::Bf16, Numbers::Values8, Numbers::Fp8] {
                for head_fp8 in [false, true] {
                    for drafter in [Drafter::Absent, Drafter::Bf16, Drafter::Fp8] {
                        let formats = Formats { weights: WeightMode::Lbf16, cache, head_fp8 };
                        let load = LaneLoad { drafter, ..LaneLoad::text(lanes, ctx, formats, LaneKeep::default()) };
                        let mut l = load.planned().unwrap();
                        assert_eq!(l.precision(), "LBF16");
                        assert_eq!(l.method(false), "direct-batch-lbf16");
                        if drafter.present() {
                            assert_eq!(l.method(true), "direct-batch-lbf16-dflash2");
                        }
                        let (report, total) = load.report().unwrap();
                        assert_eq!(total, l.total_bytes + crate::engine::shared::session_size::STOCK_RESERVE);
                        assert!(report.matches_plan(total));
                        assert_eq!(report.part_bytes("target-weights"), l.weight_bytes);
                        let m = l.model.as_mut().unwrap();
                        assert_eq!(l.kv_bytes, u64::from(lanes) * m.kv_bytes);
                        assert_eq!(l.staging_bytes, m.kv_bytes);
                        assert_eq!(l.weight_bytes, m.weight_bytes);
                        let bytes = sram_bytes(m);
                        assert_eq!(bytes, 50_069_504);
                        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing().subspan(0, bytes).unwrap();
                        bind_sram(m, sram).unwrap();
                        assert!(m.decode_banks(false).is_err());
                        let (banks, outs) = m.decode_banks(true).unwrap().unwrap();
                        assert!(banks.is_sram());
                        assert_eq!(outs, m.lbf16.unwrap().pf_tile_out);
                        if lanes == 4 && drafter == Drafter::Absent && !head_fp8 {
                            eprintln!("packed {lanes}x{ctx} {cache:?} total={total} weights={} kv={} staging={} batch={} prompt={}",
                                l.weight_bytes, l.kv_bytes, l.staging_bytes, l.scratch_bytes, l.prefill_bytes);
                        }
                        let Some((_, joint)) = &mut l.draft else { assert!(!drafter.present()); continue };
                        joint.place(m, sram).unwrap();
                        let mut live = banks.banks().to_vec();
                        live.extend(joint.all.pages.decode_scores);
                        live.extend(joint.all.pages.decode_probs);
                        live.extend(outs);
                        for layout in joint.own.iter().chain([&joint.all]) {
                            assert_eq!(layout.lbf16.unwrap().sram_banks, banks.banks());
                        }
                        for lane in &joint.lanes {
                            live.extend([lane.pages.decode_swa_part[0], lane.pages.decode_swa_stats[0]]);
                        }
                        assert!(live.iter().enumerate().all(|(i, a)| live[..i].iter().all(|b| !a.overlaps(*b))));
                        for i in 0..lanes {
                            for layer in [0, 3, 51] {
                                let ls = &l.draft.as_ref().unwrap().1.lanes[i as usize].layers[layer];
                                assert_eq!((ls.k_cache, ls.v_cache), l.lane_cache(layer, i).unwrap());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_lanes_require_pages_and_the_requested_drafter() {
        use crate::engine::fp8_graph::WeightPrecision;
        for lanes in [1, 2, 16, 32, 64] {
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.lanes = lanes;
            cfg.max_ctx = 4096;
            cfg.precision = WeightPrecision::Lbf16;
            cfg.no_cache = true;
            let load = LaneLoad::of(&cfg, false).unwrap();
            assert!(load.no_cache && load.formats.weights.is_lbf16());
            assert_eq!(load.attn().unwrap(), LaneAttn::Paged { chunks: 1 });
            assert!(BatchLayout::build_attn(0x1001_6000_8000_0000, 96 << 30, lanes as u32,
                4096, load.formats, LaneAttn::Single, None, Drafter::Absent).is_err());
        }
        let cli = |v: &str| run_cli(&["--model", "missing", "--h6", "missing", "--lanes", "2",
            "--precision", "lbf16", "--draft-fp8", v].map(String::from)).unwrap_err().to_string();
        assert!(cli("2").contains("takes 0 or 1"));
        assert!(cli("1").contains("needs --draft-model"));
    }
}

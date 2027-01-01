//! Several lanes of a Qwen3 model (BF16 or FP8 weights, BF16 or FP8 K/V), whose sizes come from
//! the checkpoint ([`Dims`]), dense or with routed experts ([`experts`]):
//! the standalone JSONL command (`--q3-direct-batch`) and `--serve --parallel N`.
//!
//! The lanes run inside a one-lane load (`runtime::run`). Its prompt programs read every lane's
//! prompt, on its own caches as the staging (`direct_lanes`), and its weights serve the lanes'
//! decode steps, whose programs and buffers are here. With a drafter the lanes also have steps that
//! verify the drafts of all of them, and [`drafts`] runs the load's drafter for each.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::engine::direct_abi::leak_slice;
use super::abi::{space, Program, Sig, Texts};
use super::product::keeps_rows;
use super::catalog::{
    made::{ADD_NORMP_PIN, ATTN128_POST_PIN},
    ADD_NORM_PIN, ATTN_POST_F32_PIN,
    DIRECT_DF_EMBED_PIN, DIRECT_DF_MUL_PIN, DIRECT_SILU_PIN, GA_ARGMAX_PIN, GA_RMSNORM_PIN,
};
use super::{image::Pictures, layout::Layout, runtime::{self, Runner}, step::{contract, experts::{place, Routes, Taken, Taking, Waiting, Words}, Call, Compiled, Library, Ready, Section}};
use crate::engine::direct_gdn::graph::{GDN_ONE, GDN_ONE_FP8};
use crate::engine::{
    direct_batch_pick::{HostRows, Lane},
    direct_batch_worker::{request_widths, BatchLaneAdmit, LaneServer, Reply, Stepped},
    direct_close::all,
    direct_files::{Contents, Files},
    direct_lane_drafts::{self, LINE},
    direct_row_list::{self, Lister},
    direct_host::{self, Copies, HostSide, LaneRows, SavedRows},
    direct_image::ImageLimits,
    direct_dense,
    direct_lanes::{copy_pages, LaneEngine, LaneKeep, LaneLoop, LanePace, LaneProgress, LaneStage, Refused, StagePairs, Stride, Verified, Way, Ask},
    direct_fp8::{self, CastShape},
    direct_load,
    direct_owner::LaneViews,
    direct_prefix::release,
    direct_pages::joint::{self, Attend, Slots as Places, Step},
    direct_trace::{run_drafter, run_one, run_reported},
    direct_vit::qwen_vl::QwenVision,
    insight::{direct::{lanes::{LaneEvent, LaneTaps, StepPlanes}, observer::Model, Blocks, DirectPlan, TapSource, VerifiedArcs, View}, TapModel},
    lane_reuse::{Kept, Shelves},
    qwen3::prefix_cache::{ImageId, PrefixStats},
    rope::{positions_id, Positions, RopePlan, RopeRows},
    EngineConfig, GenParams,
};
use crate::model_spec::ModelSpec;
use crate::graph::GraphBuilder;
use crate::vision::{PreparedImage, VisionReport, VisionSpec};
mod drafts;
mod experts;
pub(super) use experts::lanes as passes;
use drafts::{Drafts, Ends, Go, EACH};
/// The most lanes that draft together.
pub(super) const MOST_DRAFTING: u64 = drafts::MOST;

/// The most rows of a lane in a step of the load `cfg`.
pub(super) fn rows_of(cfg: &EngineConfig) -> u64 {
    if cfg.spec.is_some() { EACH.into() } else { 1 }
}

use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::Operation,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    runtime::dag::CommandFootprint,
    tpc::{Element::*, Operand::{self, Input, Output}, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use crate::engine::direct_owner::command::batch::Batch;
use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

/// Channels of the gate's projection, places of a value head's constants, channels of a head and the
/// key heads of a recurrence: the same for every one that kernels are built for.
const BA_DIM: u32 = 128;
const GDN_HVP: u32 = 64;
const GDN_DL: u32 = 128;
const GDN_HK: u32 = 16;
const KV_CHUNK: u32 = 4096;
/// Positions of a chunk of the recurrence.
const CHUNK: usize = crate::engine::direct_gdn::CHUNK as usize;
/// The most calls of one program. The SDK takes 4,096, and its search for what each waits for grows
/// with their square.
const CALLS: usize = 1024;
/// The most others one call can wait for.
#[cfg(test)]
const WAITS: usize = 64;
/// The pairs of places the scores and probabilities of a step's attention take in turn.
const PLACES: u64 = 2;
/// The most rows one launch of a recurrence's gate or of its output norm takes: the norm keeps a value of
/// each in local memory.
const JOINT_ROWS: u32 = 32;
/// The slot of the kernel behind an attention.
const POST: usize = 10;
/// The slots of the kernels an FP8 load has beside those: the scales behind a product of each width
/// ([`Dims::scaled`]), the gated product, the norm that also gives FP8, and the ends of an
/// attention and of a recurrence that give FP8 alone.
const SCALES: Range<usize> = 11..15;
const GATED: usize = 15;
const NORM8: usize = 16;
const POST8: usize = 17;
const GDN_POST8: usize = 18;
const STEER: usize = 19;
/// The router's choice and the gated product of the shared expert, of a model that routes experts.
const ROUTE: usize = 20;
const SHARED: usize = 21;
/// The recurrent layer of a lane's one row in one launch, with a BF16 and with an FP8 output.
const GDN_ROW: usize = 22;
const GDN_ROW8: usize = 23;
const HEAD_SCALE: usize = 24;
const SLOTS: usize = 25;
/// The most calls the SDK takes in one program.
const MAX_CALLS: usize = 4096;
/// Command pages a load of several lanes keeps free beside the steps that take what is left ([`Lanes::fill`]).
const SPARE_PAGES: usize = 1024;

/// The fewest pages a step of a lane alone has in view, where the context has that many.
const ALONE_FROM: u32 = 4;
/// How many times as many pages as the next shorter one a view may have where lanes that draft share whole
/// steps.
const MOST_OVER: u32 = 8;
/// Where each kernel of a step was loaded (`usize::MAX`: the model has none).
type Slots = [usize; SLOTS];

/// The sizes of a recurrence.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Recurrence {
    /// Channels of its projection, of the part its convolution runs over, and of its result.
    qkvz: u32,
    qkv: u32,
    out: u32,
    /// Value heads.
    heads: u32,
}

impl Recurrence {
    /// The one of `m` (of a model whose every layer has attention: sizes no program reads).
    // TODO(proof #1217): one that passes has 48 or 32 value heads, for which kernels are built.
    fn of(m: &ModelSpec) -> std::result::Result<Self, String> {
        let sizes = [m.gdn_k_heads, m.gdn_v_heads, m.gdn_k_dim, m.gdn_v_dim];
        let heads = match sizes {
            _ if m.n_full_attention_layers() == m.n_layers as usize => 48,
            [16, heads @ (48 | 32), 128, 128] => heads as u32,
            _ => return Err(format!("the Direct batch engine has no kernels for a recurrence of {sizes:?} key and value heads and channels")),
        };
        let (qk, out) = (2 * GDN_HK * GDN_DL, heads * GDN_DL);
        Ok(Self { qkvz: qk + 2 * out, qkv: qk + out, out, heads })
    }
    /// Bytes of the state in front of a chunk of positions, and of the rows of one that its state has yet to
    /// take in (`direct_gdn`): a layer has two of each, for even and for odd chunks.
    fn state(self) -> u64 {
        4 * 128 * 128 * u64::from(self.heads)
    }
    fn pending(self) -> [u64; 2] {
        [4 * 64 * 256 * u64::from(GDN_HK), 4 * 64 * 192 * u64::from(self.heads)]
    }
    /// Bytes of the rows its convolution goes on from.
    fn conv(self) -> u64 {
        4 * 3 * u64::from(self.qkv)
    }
}

/// The sizes of the model the lanes run, from its checkpoint.
#[derive(Clone, Debug, PartialEq)]
struct Dims {
    hidden: u32,
    /// Channels of the feed-forward block, or of the shared expert.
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
    /// The output layer is FP8 too (`--lm-head fp8`).
    fp8_head: bool,
    recurrence: Recurrence,
    /// Every layer routes experts beside its feed-forward block, which is then the shared one.
    experts: bool,
    /// One program holds a whole step, so each layer has buffers of its own.
    whole: bool,
}

impl Dims {
    // TODO(proof #1217): a model that passes has a kernel for every launch below: its
    // heads, gate and recurrence are those the kernels were built for.
    fn of(m: &ModelSpec) -> std::result::Result<Self, String> {
        let full: Vec<bool> = (0..m.n_layers).map(|l| m.is_full_attention_layer(l as usize)).collect();
        if m.is_embedding {
            return Err("an embedding model generates nothing, so it has no lanes".into());
        }
        let measured = super::commands::measured(m);
        // (the gate, the norms and the recurrence of the two larger models, and none of them in the third)
        let gated = measured || m.is_moe();
        if !(measured || super::catalog::made::built(m)) || m.attn_gate != gated || m.norm_plus1 != gated || full.contains(&false) != gated {
            return Err(format!(
                "the Direct batch engine has no kernels for a model of {} channels with {} query and {} key heads of {}",
                m.hidden, m.n_heads, m.n_kv_heads, m.head_dim
            ));
        }
        let n = |v: u64| u32::try_from(v).map_err(|_| format!("a model size of {v}"));
        Ok(Self {
            hidden: n(m.hidden)?,
            inter: n(if m.is_moe() { m.shared_expert_intermediate } else { m.intermediate })?,
            vocab: n(m.vocab)?,
            full,
            kv_heads: n(m.n_kv_heads)?,
            queries: n(m.n_heads / m.n_kv_heads)?,
            head: n(m.head_dim)?,
            gated: m.attn_gate,
            plus1: m.norm_plus1,
            eps: (m.rms_eps as f32).to_bits(),
            fp8: m.fp8_weights,
            fp8_head: m.lm_head.is_fp8(),
            recurrence: Recurrence::of(m)?,
            experts: m.is_moe(),
            whole: m.is_moe(),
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
    /// The widths of the FP8 products whose results are scaled by a kernel of their own.
    fn scaled(&self) -> [Option<u32>; 4] {
        [Some(self.qg()), Some(self.kv()), Some(self.hidden), self.full.contains(&false).then_some(self.recurrence.qkvz)]
    }
    /// Whether the kernels behind the norms and at the end of an attention of 256 channels a head give FP8
    /// codes themselves, as they do on one lane of a model without experts. (That at the end of a recurrence
    /// does with experts too.)
    fn fused(&self) -> bool {
        !self.experts
    }
}

fn bf(s: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), pitch)
}

/// `g` of `m` rows with the columns of its result walked as one lane's row walks them.
// TODO(proof #1217): this changes only the order of a result's columns, never a sum.
fn repeated(m: u32, g: Gemm) -> Gemm {
    if m <= 16 { g.with_repeated_nk(32768).unwrap_or(g) } else { g }
}

fn bf16_gemm(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    if keeps_rows(k, n) {
        let g = Gemm::bf16_long_nk(m, k, n, bf(a, k), bf(b, k), bf(c, n))?;
        Ok(Operation::Gemm(repeated(m, g)))
    } else {
        Ok(Operation::Gemm(Gemm::bf16(m, k, n, bf(a, k), bf(b, n), bf(c, n))?))
    }
}

/// The product that makes the logits of `m` rows. That of more than 16 has more tiles than one
/// publication of a program tells apart, so its program is one of windows.
fn readout(d: &Dims, m: u32, [rows, weight, logits]: [Span; 3]) -> Result<Operation> {
    if d.fp8_head {
        fp8_gemm(m, d.hidden, d.vocab, rows, weight, logits)
    } else {
        bf16_gemm(m, d.hidden, d.vocab, rows, weight, logits)
    }
}

/// The FP8 product of `m` rows, before its scales: the walk one lane's row takes, at every width.
// TODO(proof #1217): a row's result does not depend on the rows beside it.
fn fp8_gemm(m: u32, k: u32, n: u32, a: Span, b: Span, c: Span) -> Result<Operation> {
    let one_row = |rows| rows <= 16 || k < 4096 || n < 2048 || !n.is_multiple_of(512);
    let g = if one_row(m) {
        direct_fp8::product(m, k, n, a, b, c)?
    } else {
        Gemm::fp8_143_long_nk(m, k, n, direct_fp8::fp8(a, k), direct_fp8::fp8(b, k), bf(c, n))?
    };
    Ok(Operation::Gemm(repeated(m, g)))
}

/// The page counts the attention is built for: 1, 2, 4 and so on, and the whole context of a lane.
fn page_counts(all: u32) -> Vec<u32> {
    std::iter::successors(Some(1), |n| Some(n * 2)).take_while(|n| *n < all).chain([all]).collect()
}

/// The first of the built page counts (ascending) that holds the position of every lane.
// TODO(proof #1217): no lane's position lies past the pages its step attends to.
fn view_of(built: impl IntoIterator<Item = u32>, cursors: &[i32]) -> Option<usize> {
    let last = u32::try_from(cursors.iter().copied().max()?.max(0)).ok()?;
    built.into_iter().position(|pages| last / KV_CHUNK < pages)
}

/// The lane with output, if it is the only one.
fn only(cursors: &[i32]) -> Option<usize> {
    let mut live = cursors.iter().enumerate().filter(|(_, row)| **row >= 0).map(|(lane, _)| lane);
    live.next().filter(|_| live.next().is_none())
}

/// The programs of a layer whose lanes each have `lane` calls between `front` of all of them and
/// `back`: how many lanes each program takes, and whether the last one also has the calls behind
/// them, which read the results of every lane together. The front goes with the first lanes.
// TODO(proof #1217): the programs hold every lane once and in order, no more calls than
// `CALLS`, and none reads a buffer its own program writes in part.
fn lengths(front: usize, [lanes, lane]: [usize; 2], back: usize) -> (Vec<usize>, bool) {
    if front + lanes * lane + back <= CALLS {
        return (vec![lanes], true);
    }
    let each = (CALLS / lane.max(1)).max(1);
    let first = (CALLS.saturating_sub(front) / lane.max(1)).min(lanes);
    let mut out = vec![first];
    let mut left = lanes - first;
    while left > 0 {
        let n = left.min(each);
        out.push(n);
        left -= n;
    }
    (out, false)
}

/// How many of `lanes` lanes with `each` rows share a launch of a recurrence's gate and of its output norm:
/// all, or each has its own. Their rows lie one after another and no row reads another, so the values are
/// the same; but the next launch waits for the end of this one, and each loads its tables of functions.
// TODO(proof #1217): the launches hold the rows of every lane once, and none more than `JOINT_ROWS`
// of several lanes.
fn at_once(lanes: u32, each: u32) -> u32 {
    if lanes * each <= JOINT_ROWS { lanes } else { 1 }
}

/// Where the kernels of a step are: read from their objects as the plan names them, or among those
/// the load has staged.
trait Kernels {
    fn slot(&mut self, p: Program) -> Result<usize>;
    fn at(&self, slot: usize) -> Program;
    /// Where the passes of routed experts find their words and kernels.
    fn words(&mut self) -> Result<Box<dyn Words + '_>> {
        Err("no words of routed experts here".into())
    }
}
/// A library before it is staged, and what it gave the passes of the steps.
struct Loads<'a>(&'a mut Library, &'a Path, &'a mut Taken);
impl Kernels for Loads<'_> {
    fn slot(&mut self, p: Program) -> Result<usize> {
        Reads(&mut self.0.texts, self.1).slot(p)
    }
    fn at(&self, slot: usize) -> Program {
        self.0.texts.programs[slot]
    }
    fn words(&mut self) -> Result<Box<dyn Words + '_>> {
        Ok(Box::new(Taking(self.0, self.1, self.2)))
    }
}
/// The texts of a load before it stages them, and where their objects are.
struct Reads<'a>(&'a mut Texts, &'a Path);
impl Kernels for Reads<'_> {
    fn slot(&mut self, p: Program) -> Result<usize> {
        // (a made contract is another one of the same launch each time)
        match find(&self.0.programs, &p) {
            Some(slot) => Ok(slot),
            None => self.0.load(p, self.1),
        }
    }
    fn at(&self, slot: usize) -> Program {
        self.0.programs[slot]
    }
}
/// The staged programs, and what the passes of the steps were given before.
struct Staged<'a>(&'a [Program], &'a Taken);
impl Kernels for Staged<'_> {
    fn slot(&mut self, p: Program) -> Result<usize> {
        find(self.0, &p).ok_or_else(|| format!("no staged kernel {} {:?} {:?}", p.file, p.sig.scalars, p.sig.dims).into())
    }
    fn at(&self, slot: usize) -> Program {
        self.0[slot]
    }
    fn words(&mut self) -> Result<Box<dyn Words + '_>> {
        Ok(Box::new(self.1))
    }
}
/// The place of the program that runs the text of `p` over the same operands and steps.
// TODO(proof #1217): two programs that compare equal here run the same launch.
fn find(all: &[Program], p: &Program) -> Option<usize> {
    all.iter().position(|q| {
        q.spec.text_sha384 == p.spec.text_sha384 && q.sig.ops == p.sig.ops && q.sig.dims == p.sig.dims && q.sig.scalars == p.sig.scalars && q.sig.space == p.sig.space
    })
}

/// A launch by its contract.
fn launch(kernels: &mut dyn Kernels, guid: &str, params: &[u32], args: &[(Operand, Vec<u32>, Span)]) -> Result<Call> {
    let own: Vec<_> = args.iter().map(|(kind, dims, _)| (*kind, &dims[..])).collect();
    let p = contract(guid, params, &own)?;
    let slot = kernels.slot(p)?;
    Ok(Call::Kernel(slot, p.args(&args.iter().map(|a| a.2).collect::<Vec<_>>())?))
}

/// The programs of layer `l`: `parity` picks the banks of a recurrence, `pages` the pages of the
/// caches in view.
fn layer_calls(layout: &Q3BatchLayout, kernels: &mut dyn Kernels, l: usize, parity: usize, slots: &Slots, pages: u32) -> Result<Vec<Section>> {
    let (mut parts, passes) = layer_parts(layout, kernels, l, parity, slots, pages)?;
    if !passes.is_empty() {
        place(passes, &mut parts, &mut *kernels.words()?)?;
    }
    Ok(parts)
}

/// Whether the steps of `layout` make the scores of their rows in the program of their last layer: whole ones
/// that verify drafts, whose scores are always read. (One of more than 16 rows is a program of windows.)
// TODO(proof #1217): a step whose scores are read makes them once, behind its last layer.
fn scores_inside(layout: &Q3BatchLayout) -> bool {
    layout.dims.whole && layout.each > 1 && layout.rows() <= 16
}

/// The programs of a whole step, but for its readout if that is [a program of its own](scores_inside): one, or
/// as few as take its calls with every layer in one of them.
// TODO(proof #1217): no program has more calls than the SDK takes, and together they hold every
// call of the step once, in order.
fn step_calls(layout: &Q3BatchLayout, kernels: &mut dyn Kernels, parity: usize, slots: &Slots, pages: u32) -> Result<Vec<Section>> {
    let mut out = vec![embedding(layout, kernels, slots)?];
    let mut passes = vec![];
    for l in 0..layout.dims.layers() {
        let (parts, of_layer) = layer_parts(layout, kernels, l, parity, slots, pages)?;
        let [layer] = <[Section; 1]>::try_from(parts).map_err(|_| "a layer of a whole step in more than one program")?;
        if out[out.len() - 1].len() + layer.len() > MAX_CALLS {
            out.push(Section::new(format!("lanes step L{l} P{pages}"), vec![], vec![], vec![]));
        }
        let at = out.len() - 1;
        passes.extend(of_layer.into_iter().map(|p| p.moved(at, out[at].len())));
        out[at].append(layer);
    }
    if scores_inside(layout) {
        let end = ending(layout, kernels, slots)?;
        if out[out.len() - 1].len() + end.len() > MAX_CALLS {
            out.push(end);
        } else {
            let at = out.len() - 1;
            out[at].append(end);
        }
    }
    place(passes, &mut out, &mut *kernels.words()?)?;
    Ok(out)
}

/// The rows of the lanes' tokens and their first norm.
fn embedding(layout: &Q3BatchLayout, kernels: &dyn Kernels, slots: &Slots) -> Result<Section> {
    let kernel = |at: usize, spans: &[Span]| -> Result<Call> { Ok(Call::Kernel(slots[at], kernels.at(slots[at]).args(spans)?)) };
    let own = layout.at(0);
    let calls = vec![kernel(0, &[layout.embed_table, layout.tok_ids, own.x_buf[0]])?, kernel(1, &[own.x_buf[0], layout.layers[0].w_in, own.h_buf[0]])?];
    Ok(Section::new(format!("lanes embed {pages}", pages = layout.rows()), calls, vec![], vec![]))
}

/// The same static cast for layer projections and the optional output layer.
fn cast_rows(rows: u32, k: u32, x: Span, table: Span, y: Span) -> Result<Call> {
    let shape = CastShape::of(rows, k)?;
    let dims = shape.dims();
    Ok(Call::Cast(shape.lanes, shape.space(), [
        Tensor::dense(x, &dims)?, Tensor::dense(table, &dims[..1])?, Tensor::dense(y, &dims)?,
    ]))
}

/// The scores of a step's rows and the best token of each.
// TODO(proof #1217): every output row is scaled once before either argmax or host sampling.
fn ending(layout: &Q3BatchLayout, kernels: &dyn Kernels, slots: &Slots) -> Result<Section> {
    let head = Call::Project(layout.head_product()?);
    let pick = Call::Kernel(slots[5], kernels.at(slots[5]).args(&[layout.logits_out, layout.argmax_out])?);
    let calls = if let Some([cast, scale]) = layout.head_tables {
        let input = cast_rows(layout.rows(), layout.dims.hidden, layout.last(), cast, layout.head_codes)?;
        let slot = slots[HEAD_SCALE];
        let scale = Call::Kernel(slot, kernels.at(slot).args(&[layout.head_raw, scale, layout.logits_out])?);
        vec![input, head, scale, pick]
    } else {
        vec![head, pick]
    };
    Ok(Section::new("lanes readout".into(), calls, vec![], vec![]))
}

/// [`layer_calls`] with the places of its passes of routed experts yet to fill.
fn layer_parts(layout: &Q3BatchLayout, kernels: &mut dyn Kernels, l: usize, parity: usize, slots: &Slots, pages: u32) -> Result<(Vec<Section>, Vec<Waiting>)> {
    let d = &layout.dims;
    let ly = &layout.layers[l];
    let (each, b_u) = (layout.each, layout.rows());
    let (own, behind) = (layout.at(l), layout.at(l + 1));
    let (x_in, x_mid, x_out) = (layout.rows_into(l), own.x_buf[2], layout.rows_into(l + 1));
    let (h_in, h_mid, h_out) = (own.h_buf[l & 1], own.h_buf[2], behind.h_buf[(l + 1) & 1]);
    let mut work = Vec::new();
    let known: Vec<Option<Program>> = slots.iter().map(|&at| (at != usize::MAX).then(|| kernels.at(at))).collect();
    let kernel = |at: usize, spans: &[Span]| -> Result<Call> { Ok(Call::Kernel(slots[at], known[at].ok_or("a kernel the model has none of")?.args(spans)?)) };
    let product = |k: u32, n: u32, a: Span, b: Span, c: Span| -> Result<Call> { Ok(Call::Project(bf16_gemm(b_u, k, n, a, b, c)?)) };
    let q = &ly.quant;
    // A projection of rows, or of their FP8 codes where its weight is FP8 (it has scales).
    let dense = |work: &mut Vec<Call>, [k, n]: [u32; 2], a: [Span; 2], w: Span, scales: Option<Span>, raw: Span, out: Span| -> Result<()> {
        let Some(scales) = scales else {
            work.push(product(k, n, a[0], w, out)?);
            return Ok(());
        };
        let slot = d.scaled().iter().position(|s| *s == Some(n)).ok_or("a scaled product of another width")?;
        // (a buffer is as wide as the widest product that takes it)
        let raw = raw.subspan(0, u64::from(b_u) * u64::from(n) * 2)?;
        work.push(Call::Project(fp8_gemm(b_u, k, n, a[1], w, raw)?));
        work.push(kernel(SCALES.start + slot, &[raw, scales, out])?);
        Ok(())
    };
    let cast = |k: u32, x: Span, site: Site, y: Span| -> Result<Call> {
        cast_rows(b_u, k, x, site.table.ok_or("a cast without its table")?, y)
    };
    // The sum and its norm, which gives FP8 too where the next products read it; as on one lane, in
    // the kernel itself or by a cast of its own.
    let norm = |work: &mut Vec<Call>, [x, delta, w, y, h]: [Span; 5], site: Option<Site>, h8: Span| -> Result<()> {
        match site {
            Some(site) if slots[NORM8] != usize::MAX => work.push(kernel(NORM8, &[x, delta, w, site.scale, y, h, h8])?),
            site => {
                work.push(kernel(2, &[x, delta, w, y, h])?);
                if let Some(site) = site {
                    work.push(cast(d.hidden, h, site, h8)?);
                }
            }
        }
        Ok(())
    };
    let (h8_in, h8_mid, h8_out) = (own.h8_buf[l & 1], own.h8_buf[2], behind.h8_buf[(l + 1) & 1]);
    if let Some(site) = q.h.filter(|_| l == 0) {
        work.push(cast(d.hidden, h_in, site, h8_in)?);
    }
    // The rows of a lane in a buffer of rows of `width` BF16 values, those of a lane together.
    let of_lane = |s: Span, lane: usize, bytes: u32| s.subspan(lane as u64 * u64::from(each * bytes), u64::from(each * bytes));
    let row = |s: Span, lane: usize, width: u32| of_lane(s, lane, width * 2);
    let row8 = |s: Span, lane: usize, width: u32| of_lane(s, lane, width);

    // The output projection, its norm, the feed-forward block and its norm.
    let back = |work: &mut Vec<Call>, passes: &mut Vec<Waiting>, section: usize| -> Result<()> {
        let next = layout.layers.get(l + 1);
        if let Some(site) = q.core.filter(|_| slots[if ly.is_full { POST8 } else if each == 1 { GDN_ROW8 } else { GDN_POST8 }] == usize::MAX) {
            work.push(cast(d.core(), own.o_in_buf, site, own.o_in8)?);
        }
        dense(work, [d.core(), d.hidden], [own.o_in_buf, own.o_in8], ly.w_o, q.o, own.raw[3], own.delta_buf[0])?;
        norm(work, [x_in, own.delta_buf[0], ly.w_post, x_mid, h_mid], q.h2, h8_mid)?;
        // (what the closing norm adds)
        let mut delta = own.delta_buf[1];
        let kept_rid = layout.kept_routes(l as u64);
        if let (Some(e), Some(w)) = (&own.experts, &ly.experts) {
            let rid = kept_rid.unwrap_or(e.ids);
            // The shared expert, its gate from the router's kernel, and then the routed ones, which add it.
            dense(work, [d.hidden, d.inter], [h_mid, h8_mid], ly.w_gate, q.gate, e.raw[0], own.gate_buf)?;
            dense(work, [d.hidden, d.inter], [h_mid, h8_mid], ly.w_up, q.up, e.raw[1], own.up_buf)?;
            let scores = direct_dense::router_scores(b_u, d.hidden, experts::BANK, [h_mid, w.router, e.logits]);
            work.extend(scores.map_err(|e| format!("router of layer {l}: {e:?}"))?.into_iter().map(Call::Project));
            work.push(product(d.hidden, 1, h_mid, w.shared, e.shared)?);
            work.push(kernel(ROUTE, &[e.logits, e.shared, rid, e.weights, e.dense, e.table, e.short])?);
            work.push(kernel(SHARED, &[own.gate_buf, own.up_buf, e.table, own.mlp_mid_buf])?);
            if let Some(site) = q.m {
                work.push(cast(d.inter, own.mlp_mid_buf, site, own.m8)?);
            }
        } else if let (Some(gate), Some(up), Some(site)) = (q.gate, q.up, q.m) {
            work.push(Call::Project(fp8_gemm(b_u, d.hidden, d.inter, h8_mid, ly.w_gate, own.gate_buf)?));
            work.push(Call::Project(fp8_gemm(b_u, d.hidden, d.inter, h8_mid, ly.w_up, own.up_buf)?));
            work.push(kernel(GATED, &[own.gate_buf, own.up_buf, gate, up, site.table.ok_or("a feed-forward block without its cast")?, own.m8])?);
        } else {
            work.push(product(d.hidden, d.inter, h_mid, ly.w_gate, own.gate_buf)?);
            work.push(product(d.hidden, d.inter, h_mid, ly.w_up, own.up_buf)?);
            work.push(kernel(3, &[own.gate_buf, own.silu_buf])?);
            work.push(kernel(4, &[own.silu_buf, own.up_buf, own.mlp_mid_buf])?);
        }
        dense(work, [d.inter, d.hidden], [own.mlp_mid_buf, own.m8], ly.w_down, q.down, own.raw[4], delta)?;
        if let (Some(e), Some(w)) = (&own.experts, &ly.experts) {
            let (pass, mut layer) = e.routed(b_u, w, h_mid, delta)?;
            layer.rid = kept_rid.unwrap_or(e.ids);
            passes.push(Waiting::behind(work, section, pass, layer));
            delta = e.sum;
        }
        let (next_w, next_h) = (next.map_or(layout.w_final, |n| n.w_in), next.and_then(|n| n.quant.h));
        if let Some(st) = layout.steer.filter(|st| st.layer == l) {
            // The sum of the unsteered layer into `pre_buf`, its norm unread; the steering of each lane by its
            // own dose; then the same norm of the steered rows and a zero.
            norm(work, [x_mid, delta, next_w, st.pre_buf, st.discard_h], None, st.discard_h8)?;
            work.push(kernel(STEER, &[st.pre_buf, st.spans.r, st.spans.doses, st.post_buf])?);
            return norm(work, [st.post_buf, st.zeros, next_w, x_out, h_out], next_h, h8_out);
        }
        norm(work, [x_mid, delta, next_w, x_out, h_out], next_h, h8_out)
    };

    if ly.is_full {
        dense(&mut work, [d.hidden, d.qg()], [h_in, h8_in], ly.w_qg, q.qg, own.raw[0], own.qg_buf)?;
        dense(&mut work, [d.hidden, d.kv()], [h_in, h8_in], ly.w_k, q.k, own.raw[1], own.k_proj_buf)?;
        dense(&mut work, [d.hidden, d.kv()], [h_in, h8_in], ly.w_v, q.v, own.raw[2], own.v_proj_buf)?;
        let a = layout.attend;
        for lane in 0..layout.lanes as usize {
            work.push(layout.front(kernels, l, lane)?);
        }
        for (lane, row) in layout.kept_queries(l as u64).into_iter().flatten().enumerate() {
            let x = a.watch(each, a.joint(each), own.attn_qb[lane], row)?;
            work.push(launch(kernels, x.guid, &x.params, &x.args)?);
        }
        let (mut after, mut passes) = (vec![], vec![]);
        back(&mut after, &mut passes, 0)?;
        let one = a.reply_steps(each, pages.into()) + 1;
        // (a program that routes experts rewrites nothing, so each product has a place of its own, and what
        // is behind the lanes is in the same program)
        let own_places = !own.attn_cells.is_empty();
        let (takes, joined) = if d.experts { (vec![layout.lanes as usize], true) } else { lengths(work.len(), [layout.lanes as usize, one], after.len()) };
        let mut places = Places::cut(layout.places, a.unit_bytes(each, KV_CHUNK), if own_places { 0 } else { PLACES })?;
        let reuse: Vec<Span> = places.places().collect();
        let mut out = vec![];
        let mut calls = std::mem::take(&mut work);
        let mut lane = 0;
        let name = |i: usize| format!("lanes T{each} L{l} P{pages} {i}");
        let last = takes.len() - 1;
        for (i, n) in takes.into_iter().enumerate() {
            let mut edges = vec![];
            // (behind the products of every lane, for which the matrix engines else wait)
            let (mut folds, mut ends) = (vec![], vec![]);
            for _ in 0..n {
                let x = layout.reply(l, lane, pages)?;
                if let Some(cells) = own.attn_cells.get(lane) {
                    places = Places::new(cells[..pages as usize * a.products(each) as usize].to_vec());
                }
                for step in a.reply(each, pages * KV_CHUNK, &x, &mut places, calls.len(), &mut edges)? {
                    calls.push(match step {
                        Step::Product(op) => Call::Project(op),
                        Step::Launch(x) => launch(kernels, x.guid, &x.params, &x.args)?,
                    });
                }
                // (the last one adds up the pages, and no edge names it)
                folds.extend(calls.pop());
                let qg = row(own.qg_buf, lane, d.qg())?;
                ends.push(match q.core.filter(|_| slots[POST8] != usize::MAX) {
                    Some(site) => kernel(POST8, &[own.attn_out[lane], qg, site.scale, row8(own.o_in8, lane, d.core())?])?,
                    None => kernel(POST, &[own.attn_out[lane], qg, row(own.o_in_buf, lane, d.core())?])?,
                });
                lane += 1;
            }
            calls.extend(folds.into_iter().chain(ends));
            if joined && i == last {
                passes = std::mem::take(&mut passes).into_iter().map(|p| p.moved(i, calls.len())).collect();
                calls.append(&mut after);
            }
            out.push(Section::new(name(i), std::mem::take(&mut calls), edges, reuse.clone()));
            // (a program starts when the one before it is done)
            places.restart();
        }
        if !after.is_empty() {
            out.push(Section::new(name(out.len()), after, vec![], vec![]));
        }
        return Ok((out, passes));
    }
    let (r, from, to) = (d.recurrence, parity & 1, (parity & 1) ^ 1);
    dense(&mut work, [d.hidden, r.qkvz], [h_in, h8_in], ly.w_qkvz, q.qkvz, own.raw[0], own.qkvz_buf)?;
    work.push(product(d.hidden, BA_DIM, h_in, ly.w_ba, own.ba_buf)?);
    // (launches run one after another, so each kind goes over the lanes before the next one: the cores keep its code)
    let n = at_once(layout.lanes, each);
    let of_lanes = |s: Span, lane: u32, bytes: u32| s.subspan(u64::from(lane) * u64::from(each * bytes), u64::from(n) * u64::from(each * bytes));
    let groups = || (0..layout.lanes).step_by(n as usize);
    // (of a load that drafts a bank has the convolution's rows behind every row of a step, of which
    // the lane's word names the last one it kept)
    let conv = |lane: usize| -> Result<[Span; 3]> {
        Ok(match layout.kept_rows_of(lane) {
            Some(slot) => [slot, own.gdn_cs_ckpt[lane], ly.cs_bank[to][lane].subspan(0, u64::from(each) * r.conv())?],
            None => [layout.zero_slot, ly.cs_bank[to][lane], own.gdn_cs_ckpt[lane]],
        })
    };
    if each == 1 {
        for lane in 0..layout.lanes as usize {
            let (qkvz, [slot, last, after]) = (row(own.qkvz_buf, lane, r.qkvz)?, conv(lane)?);
            // (what a step without drafts leaves behind its row is what one that drafts leaves behind its first)
            let kept = if layout.kept_rows_of(lane).is_some() { after } else { last };
            let mut args = vec![qkvz, ly.conv_w, ly.cs_bank[from][lane], slot, row(own.ba_buf, lane, BA_DIM)?, ly.a_log, ly.dt_bias, qkvz, ly.norm_w, layout.cursors[lane]];
            let state = [kept, ly.chunks[0][lane], ly.chunks[1][lane], ly.chunks[2][lane]];
            work.push(match q.core.filter(|_| slots[GDN_ROW8] != usize::MAX) {
                Some(site) => {
                    args.push(site.scale);
                    kernel(GDN_ROW8, &[&args[..], &state, &[row8(own.o_in8, lane, d.core())?]].concat())?
                }
                None => kernel(GDN_ROW, &[&args[..], &state, &[row(own.o_in_buf, lane, d.core())?]].concat())?,
            });
        }
        let mut passes = vec![];
        back(&mut work, &mut passes, 0)?;
        return Ok((vec![Section::new(format!("lanes T{each} L{l} {parity}"), work, vec![], vec![])], passes));
    }
    for lane in 0..layout.lanes as usize {
        let [slot, last, after] = conv(lane)?;
        work.push(kernel(6, &[
            row(own.qkvz_buf, lane, r.qkvz)?, ly.conv_w, ly.cs_bank[from][lane], ly.conv_b, slot,
            own.gdn_q[lane], own.gdn_k[lane], own.gdn_v[lane], last, after,
        ])?);
    }
    for lane in groups() {
        let [eg, beta] = [own.gdn_eg, own.gdn_beta].map(|s| of_lanes(s, lane, GDN_HVP * 4));
        work.push(kernel(7, &[of_lanes(own.ba_buf, lane, BA_DIM * 2)?, ly.a_log, ly.dt_bias, eg?, beta?])?);
    }
    for lane in 0..layout.lanes as usize {
        work.push(kernel(8, &[
            own.gdn_q[lane], own.gdn_k[lane], own.gdn_v[lane], of_lane(own.gdn_eg, lane, GDN_HVP * 4)?, of_lane(own.gdn_beta, lane, GDN_HVP * 4)?,
            layout.cursors[lane], layout.zero_slot,
            ly.chunks[0][lane], ly.chunks[1][lane], ly.chunks[2][lane], of_lane(own.gdn_y, lane, r.out * 4)?,
        ])?);
    }
    for lane in groups() {
        let (y, qkvz) = (of_lanes(own.gdn_y, lane, r.out * 4)?, of_lanes(own.qkvz_buf, lane, r.qkvz * 2)?);
        work.push(match q.core {
            Some(site) if slots[GDN_POST8] != usize::MAX => kernel(GDN_POST8, &[y, qkvz, ly.norm_w, site.scale, of_lanes(own.o_in8, lane, d.core())?])?,
            _ => kernel(9, &[y, qkvz, ly.norm_w, of_lanes(own.o_in_buf, lane, d.core() * 2)?])?,
        });
    }
    let mut passes = vec![];
    back(&mut work, &mut passes, 0)?;
    Ok((vec![Section::new(format!("lanes T{each} L{l} {parity}"), work, vec![], vec![])], passes))
}
/// Loads the kernels of a step but those of the attention between its two ends, which
/// [`layer_calls`] names.
/// `form`: the rows of a lane in the step, and whether the load drafts.
fn load_kernels(texts: &mut Texts, d: &Dims, lanes: u32, form: (u32, bool), steer: bool, dir: &Path) -> Result<Slots> {
    let rows = lanes * form.0;
    // (no launch names the slot of a kernel the model has none of)
    let mut slots = [usize::MAX; SLOTS];
    for (i, p) in q3_batch_programs(d, lanes, form)?.into_iter().chain(fp8_programs(d, lanes, form.0)?).enumerate() {
        if let Some(p) = p {
            slots[i] = texts.load(p, dir)?;
        }
    }
    if steer {
        let p = contract(
            "gaudium_steer",
            &[lanes],
            &[
                (Input(Bf16), &[d.hidden, rows]),
                (Input(F32), &[d.hidden]),
                (Input(F32), &[crate::engine::direct_steer::DOSE_ELEMS as u32, lanes]),
                (Output(Bf16), &[d.hidden, rows]),
            ],
        )?;
        slots[STEER] = texts.load(p, dir)?;
    }
    if d.fp8_head {
        slots[HEAD_SCALE] = texts.load(scale_program(d.vocab, rows)?, dir)?;
    }
    if form.0 == 1 && d.full.contains(&false) {
        slots[GDN_ROW] = texts.load(row_program(d, form.1, false)?, dir)?;
        if d.fp8 {
            slots[GDN_ROW8] = texts.load(row_program(d, form.1, true)?, dir)?;
        }
    }
    if d.experts {
        let [route, shared] = experts::programs(d, rows)?;
        (slots[ROUTE], slots[SHARED]) = (texts.load(route, dir)?, texts.load(shared, dir)?);
    }
    Ok(slots)
}

/// The recurrent layer of one row between its projections and its output, which is `fp8` or BF16. `drafts`: the
/// load drafts, so the convolution's rows are a bank of them.
fn row_program(d: &Dims, drafts: bool, fp8: bool) -> Result<Program> {
    let (g, ring, state) = (d.recurrence, if drafts { EACH } else { 1 }, [[GDN_DL, 128], [64, 256], [64, 192]]);
    let [s, k, p] = [(state[0], g.heads), (state[1], GDN_HK), (state[2], g.heads)].map(|([a, b], heads)| [a, b, heads, 2]);
    let mut ops: Vec<(Operand, &[u32])> = vec![];
    let (qkvz, conv_w, bank, kept, out) = ([g.qkvz, 1], [g.qkv, 4], [g.qkv, 3, ring], [g.qkv, 3], [g.out, 1]);
    ops.extend([(Input(Bf16), &qkvz[..]), (Input(F32), &conv_w), (Input(F32), &bank), (Input(I32), &[1]), (Input(Bf16), &[BA_DIM, 1])]);
    ops.extend([(Input(F32), &[GDN_HVP][..]), (Input(F32), &[GDN_HVP]), (Input(Bf16), &qkvz), (Input(F32), &[GDN_DL]), (Input(I32), &[1])]);
    ops.extend(fp8.then_some((Input(F32), &[1][..])));
    ops.extend([(Output(F32), &kept[..]), (Output(F32), &s), (Output(F32), &k), (Output(F32), &p), (Output(if fp8 { Fp8_143 } else { Bf16 }), &out)]);
    contract(if fp8 { GDN_ONE_FP8 } else { GDN_ONE }, &[], &ops)
}

fn scale_program(n: u32, t: u32) -> Result<Program> {
    contract("scale", &[], &[(Input(Bf16), &[n, t]), (Input(Bf16), &[n]), (Output(Bf16), &[n, t])])
}

/// The kernels an FP8 load has beside those of [`q3_batch_programs`], in the order of their slots:
/// the ones its one-lane programs launch, at the rows of a step of `each` rows a lane.
fn fp8_programs(d: &Dims, lanes: u32, each: u32) -> Result<Vec<Option<Program>>> {
    if !d.fp8 {
        return Ok(vec![]);
    }
    let t = lanes * each;
    let mut out = Vec::with_capacity(STEER - SCALES.start);
    for width in d.scaled() {
        let of = |n: u32| scale_program(n, t);
        out.push(width.map(of).transpose()?);
    }
    let (n, table) = (d.inter, CastShape::of(t, d.inter)?.lanes);
    out.push((!d.experts).then(|| contract("direct_scaled_swiglu", &[], &[
        (Input(Bf16), &[n, t]), (Input(Bf16), &[n, t]), (Input(Bf16), &[n]), (Input(Bf16), &[n]), (Input(Bf16), &[table]), (Output(Fp8_143), &[n, t]),
    ])).transpose()?);
    let row: &[u32] = &[d.hidden, t];
    out.push((d.plus1 && d.fused()).then(|| contract("gaudium_fused_add_norm_fp8", &[t], &[
        (Input(Bf16), row), (Input(Bf16), row), (Input(Bf16), &[d.hidden]), (Input(F32), &[1]), (Output(Bf16), row), (Output(Bf16), row), (Output(Fp8_143), row),
    ])).transpose()?);
    // (heads of 128 channels have their result cast by a call of its own)
    out.push((d.head == 256 && d.fused()).then(|| contract("gaudium_attn_post_f32_fp8", &[], &[
        (Input(F32), &[d.head, d.queries * each, d.kv_heads]), (Input(Bf16), &[d.qg(), each]), (Input(F32), &[1]), (Output(Fp8_143), &[d.core(), each]),
    ])).transpose()?);
    let (g, joint) = (d.recurrence, at_once(lanes, each) * each);
    out.push((each > 1 && d.full.contains(&false)).then(|| contract("gaudium_gdn_post_fp8", &[0], &[
        (Input(F32), &[GDN_DL, g.heads, joint]), (Input(Bf16), &[g.qkvz, joint]), (Input(F32), &[GDN_DL]), (Input(F32), &[1]), (Output(Fp8_143), &[g.out, joint]),
    ])).transpose()?);
    Ok(out)
}

/// The kernels of a step in `slots` order, each at the sizes of a step of `each` rows a lane. The recurrence has none
/// in a model of attention alone.
fn q3_batch_programs(d: &Dims, lanes: u32, (each, drafts): (u32, bool)) -> Result<Vec<Option<Program>>> {
    let g = d.recurrence;
    let head: &[u32] = &[GDN_DL, g.heads, each];
    // (the convolution's rows: behind the last row, or behind every row, of which the lane's word picks one)
    let (flags, ring) = if drafts { (18, EACH) } else { (0, 1) };
    // (the rows of a launch of the gate and of the output norm)
    let joint = at_once(lanes, each) * each;
    let unit = lanes;
    let lanes = lanes * each;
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

    let (post, post_pin, post_steps) = if d.head == 256 { ("attn_post_f32_gaudi2.o", ATTN_POST_F32_PIN, 24) } else { ("attn128_post_g8q4_gaudi2.o", ATTN128_POST_PIN, 32) };
    let (add_norm, add_norm_pin) = if d.plus1 { ("add_norm_gaudi2.o", ADD_NORM_PIN) } else { ("add_normp_gaudi2.o", ADD_NORMP_PIN) };
    // (a step of one row a lane takes a recurrent layer in one launch, [`row_program`])
    let recurrent = lanes > unit && d.full.contains(&false);

    Ok(vec![
        // 0: embed
        Some(mk("direct_df_embed_gaudi2.o", DIRECT_DF_EMBED_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(I32), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, d.vocab]), leak_slice(vec![lanes]), leak_slice(vec![d.hidden, lanes])])),
        // 1: rmsnorm
        Some(mk("ga_rmsnorm_gaudi2.o", GA_RMSNORM_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![d.eps],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden]), leak_slice(vec![d.hidden, lanes])])),
        // 2: add_norm
        // (a box for every core, as a step of fewer rows than cores has it. The kernel leaves points past the rows alone)
        Some(mk(add_norm, add_norm_pin, space([lanes.max(24),1,1,1,1], [b_tile,1,1,1,1]), vec![lanes],
           vec![Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16), Output(Bf16)],
           vec![leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden]), leak_slice(vec![d.hidden, lanes]), leak_slice(vec![d.hidden, lanes])])),
        // 3: silu
        (!d.experts).then(|| mk("direct_silu_gaudi2.o", DIRECT_SILU_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])])),
        // 4: mul
        (!d.experts).then(|| mk("direct_df_mul_gaudi2.o", DIRECT_DF_MUL_PIN, space([tiles_inter,1,1,1,1], [inter_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Input(Bf16), Output(Bf16)],
           vec![leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter]), leak_slice(vec![flat_inter])])),
        // 5: argmax
        Some(mk("ga_argmax_gaudi2.o", GA_ARGMAX_PIN, space([lanes,1,1,1,1], [b_tile,1,1,1,1]), vec![],
           vec![Input(Bf16), Output(I32)],
           vec![leak_slice(vec![d.vocab, lanes]), leak_slice(vec![1, lanes])])),
        // 6: gdn_prep
        recurrent.then(|| contract("gaudium_gdn_prep", &[flags], &[
            (Input(Bf16), &[g.qkvz, each]), (Input(F32), &[g.qkv, 4]), (Input(F32), &[g.qkv, 3, ring]), (Input(F32), &[g.qkv]), (Input(I32), &[1]),
            (Output(F32), head), (Output(F32), head), (Output(F32), head), (Output(F32), &[g.qkv, 3]), (Output(F32), &[g.qkv, 3, each]),
        ])).transpose()?,
        // 7: gdn_gate
        recurrent.then(|| contract("gaudium_gdn_gate", &[], &[
            (Input(Bf16), &[BA_DIM, joint]), (Input(F32), &[GDN_HVP]), (Input(F32), &[GDN_HVP]), (Output(F32), &[GDN_HVP, joint]), (Output(F32), &[GDN_HVP, joint]),
        ])).transpose()?,
        // 8: the recurrence, on the state of each chunk
        recurrent.then(|| contract("gaudium_gdn_grid", &[], &[
            (Input(F32), head), (Input(F32), head), (Input(F32), head), (Input(F32), &[GDN_HVP, each]), (Input(F32), &[GDN_HVP, each]), (Input(I32), &[1]), (Input(I32), &[1]),
            (Output(F32), &[GDN_DL, 128, g.heads, 2]), (Output(F32), &[64, 256, GDN_HK, 2]), (Output(F32), &[64, 192, g.heads, 2]), (Output(F32), head),
        ])).transpose()?,
        // 9: gdn_post
        recurrent.then(|| contract("gaudium_gdn_post", &[0], &[
            (Input(F32), &[GDN_DL, g.heads, joint]), (Input(Bf16), &[g.qkvz, joint]), (Input(F32), &[GDN_DL]), (Output(Bf16), &[g.out, joint]),
        ])).transpose()?,
        // 10: attn_post
        Some(if each > 1 || d.experts {
            let guid = if d.head == 256 { "gaudium_attn_post_f32" } else { "gaudium_attn128_post" };
            contract(guid, &[], &[(Input(F32), &[d.head, d.queries * each, d.kv_heads]), (Input(Bf16), &[d.qg(), each]), (Output(Bf16), &[d.core(), each])])?
        } else {
            mk(post, post_pin, space([post_steps,1,1,1,1], [post_steps.div_ceil(24),1,1,1,1]), vec![1],
               vec![Input(F32), Input(Bf16), Output(Bf16)],
               vec![leak_slice(vec![d.head, d.queries, d.kv_heads]), leak_slice(vec![d.qg(), 1]), leak_slice(vec![d.core(), 1])])
        }),
    ])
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

#[derive(Clone)]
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
    experts: Option<experts::Weights>,
    /// The scales of FP8 keys and queries.
    scales: Option<Span>,
    /// The states in front of an even and an odd chunk of a lane, the keys and the rows of one that
    /// its state has yet to take in: a step finds each by its position.
    chunks: [Vec<Span>; 3],
    /// The convolution's rows, which a step reads in one bank and leaves in the other.
    cs_bank: [Vec<Span>; 2],
    /// The state of a prompt whose rows are not in the staging: a step moves on every lane's own.
    /// It ends with a chunk, so one state and the convolution's rows are all of it.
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

impl Q3BatchSteer {
    /// The steering of a step of `lane` alone: by the lane's own dose, in its rows of the shared buffers, where
    /// the readers of the layer look for them.
    // TODO(proof #1217): a step of one lane reads no other lane's dose, and writes none of its rows.
    fn alone(self, lane: usize) -> Result<Self> {
        let all = u64::from(self.spans.lanes);
        let row = |s: Span| s.subspan(s.bytes() / all * lane as u64, s.bytes() / all);
        Ok(Self {
            layer: self.layer,
            spans: crate::engine::direct_steer::SteerSpans { doses: self.spans.lane_dose(lane)?, lanes: 1, ..self.spans },
            zeros: row(self.zeros)?,
            pre_buf: row(self.pre_buf)?,
            post_buf: row(self.post_buf)?,
            discard_h: row(self.discard_h)?,
            // (a BF16 load has none: codes take half the bytes of its rows)
            discard_h8: if 2 * self.discard_h8.bytes() == self.discard_h.bytes() { row(self.discard_h8)? } else { self.discard_h8 },
        })
    }
}

#[derive(Clone)]
struct Q3BatchLayout {
    dims: Dims,
    /// The attention of the load over its caches, which the lanes' steps take as they are.
    attend: Attend,
    /// SRAM for the scores and probabilities of a step, which holds nothing between two programs.
    places: Span,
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
    head_tables: Option<[Span; 2]>,
    /// The cosine and sine tables each lane reads: the load's own, or, where requests of a load take
    /// either of two forms of positions, one of the lane's.
    ropes: Vec<[Span; 2]>,
    zero_slot: Span,
    layers: Vec<Q3LayerSpans>,
    /// The words of a step: every lane's position, a line each, and then its `slots`.
    words: Span,
    cursors: Vec<Span>,
    /// The buffers of its one-row steps.
    work: Work,
    /// Those of each layer, and of what follows the last one, where a program holds a whole step
    /// (none: all layers take [`Self::work`]'s). Nothing in them outlives a step and its readout.
    // TODO(proof #1217): a program writes no byte twice, so one of a whole step has buffers for
    // each layer.
    layered: Vec<Work>,
    /// Their memory.
    area: Span,
    /// The words that say whose routes a lane takes ([`experts::lines`]).
    lines: Option<Span>,
    /// Of a load that drafts: what its lanes have for that. (In [`Drafting::wide`] none again.)
    drafting: Option<Box<Drafting>>,
    /// Of such a load, for each lane: which row of the last step its recurrences go on behind.
    slots: Vec<Span>,
    steer_bytes: u64,
}

/// What the lanes of a load that drafts have beside those of one that does not.
#[derive(Clone)]
struct Drafting {
    /// The same lanes with the buffers of the steps that verify drafts: of all of them, or of one after the
    /// other where the steps are whole ([`Q3BatchLayout::rounds`]).
    wide: Q3BatchLayout,
    seats: drafts::Seats,
    /// The bytes of `wide`'s buffers and the seats (what steers in them apart).
    bytes: u64,
}

/// The buffers the steps of the lanes work in, `each` rows of every lane.
#[derive(Clone)]
struct Work {
    each: u32,
    tok_ids: Span,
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
    experts: Option<experts::Rows>,
    head_codes: Span,
    head_raw: Span,
    logits_out: Span,
    argmax_out: Span,
    /// The lists of the rows' best scores, where a request asks for them ([`Lister`]).
    lists_out: Span,
    gdn_q: Vec<Span>,
    gdn_k: Vec<Span>,
    gdn_v: Vec<Span>,
    /// The gates and the answers of a recurrence, the rows of a lane behind those of the one before.
    gdn_eg: Span,
    gdn_beta: Span,
    gdn_y: Span,
    gdn_cs_ckpt: Vec<Span>,
    attn_qb: Vec<Span>,
    attn_stats: Vec<Span>,
    attn_pv: Vec<Span>,
    attn_out: Vec<Span>,
    /// The scores and probabilities of every product of a lane, of a model that routes experts (the others
    /// have them in [`Q3BatchLayout::places`]).
    attn_cells: Vec<Vec<[Span; 2]>>,
    /// What the readers take ([`Tapped`]), and the drafter, in buffers of their own: the rows of each lane
    /// for the queries of a layer ([`Attend::watch`]), and the output rows of some layers. (Of a steered layer the
    /// readers take the rows in [`Q3BatchSteer::pre_buf`].)
    tap_q: Option<(usize, Vec<Span>)>,
    tap_x: Vec<(usize, Span)>,
    /// Per-layer routed expert IDs (`[ROUTES, lanes * each]` i32) retained for split/drafted steps
    /// when the observatory is enabled (`tapped.all && !d.whole`). Empty when observatory is off.
    tap_r: Vec<(usize, Span)>,
    steer: Option<Q3BatchSteer>,
}

/// (the calls of a step name its buffers and the lanes' in one breath)
impl std::ops::Deref for Q3BatchLayout {
    type Target = Work;
    fn deref(&self) -> &Work {
        &self.work
    }
}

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

/// Which buffers a [`Work`] has: those of a layer with attention, of one with a recurrence, and what a
/// step starts and ends with.
#[derive(Clone, Copy)]
struct Holds {
    attends: bool,
    recurs: bool,
    ends: bool,
}

impl Holds {
    const ALL: Self = Self { attends: true, recurs: true, ends: true };
    /// Of a whole step: the ends of it, and layer `l` of `full` (behind the last one: the rows it leaves).
    const ENDS: Self = Self { attends: false, recurs: false, ends: true };
    fn layer(full: &[bool], l: usize) -> Self {
        let of = |kind: bool| full.get(l) == Some(&kind);
        Self { attends: of(true), recurs: of(false), ends: false }
    }
}

impl Q3BatchLayout {
    /// The buffers of layer `l`, or, behind the last one, of the readout.
    fn at(&self, l: usize) -> &Work {
        self.layered.get(l).unwrap_or(&self.work)
    }

    /// The normed rows the readout reads.
    fn last(&self) -> Span {
        let layers = self.dims.layers();
        self.at(layers).h_buf[layers & 1]
    }

    fn head_product(&self) -> Result<Operation> {
        let (input, raw) = if self.dims.fp8_head { (self.head_codes, self.head_raw) } else { (self.last(), self.logits_out) };
        readout(&self.dims, self.rows(), [input, self.w_lm, raw])
    }

    /// The layout of a step of `lane` alone: over the lane's own caches, states and rows for readers, with
    /// its tokens and its picks in the first rows of theirs, and what its calls keep for each other in the
    /// memory of the shared steps, which never run beside it. It is one whole step, of a lane that drafts too.
    // TODO(proof #1217): a step of one lane writes no byte another lane reads later.
    fn alone(&self, lane: usize) -> Result<Self> {
        let (d, all) = (&self.dims, u64::from(self.lanes));
        let row = |s: Span| s.subspan(s.bytes() / all * lane as u64, s.bytes() / all);
        let mut own = self.clone();
        (own.lanes, own.spared, own.drafting, own.steer_bytes, own.dims.whole) = (1, vec![], None, 0, true);
        own.slots = self.slots.get(lane).copied().into_iter().collect();
        for ly in &mut own.layers {
            let of = |all: &Vec<Span>| all.get(lane).copied().into_iter().collect::<Vec<_>>();
            (ly.k_cache, ly.v_cache) = (of(&ly.k_cache), of(&ly.v_cache));
            (ly.chunks, ly.cs_bank) = (ly.chunks.each_ref().map(of), ly.cs_bank.each_ref().map(of));
            (ly.spare, ly.kept, ly.shelves) = (Default::default(), Default::default(), vec![]);
        }
        own.ropes = vec![self.ropes[lane]];
        own.cursors = vec![self.cursors[lane]];
        own.lines = self.lines.map(|all| experts::first_lines(all, self.each)).transpose()?;
        own.work.steer = self.steer.map(|st| st.alone(lane)).transpose()?;
        own.work.tok_ids = self.tok_ids.subspan(0, 4 * u64::from(self.each))?;
        own.work.argmax_out = self.argmax_out.subspan(0, 4 * u64::from(self.each))?;
        own.work.logits_out = row(self.logits_out)?;
        if d.fp8_head {
            own.work.head_codes = row(self.head_codes)?;
            own.work.head_raw = row(self.head_raw)?;
        }
        own.work.tap_q = self.tap_q.as_ref().map(|(l, blocks)| (*l, vec![blocks[lane]]));
        own.work.tap_x = self.tap_x.iter().map(|(l, rows)| Ok((*l, row(*rows)?))).collect::<Result<_>>()?;
        own.work.tap_r = vec![];
        let mut al = Alloc { ar: Arena::hbm(self.area.address(), self.area.bytes())?, base: self.area.address(), used: 0 };
        own.layered = Work::layers(&mut al, d, [1, self.each, self.max_ctx / KV_CHUNK], self.attend, own.lines, self.zero_slot)?;
        Ok(own)
    }

    /// The rows layer `l` reads, which the one before it left.
    // TODO(proof #1217): no program of a step writes over the rows a reader takes behind it
    // once their layer has written them.
    fn rows_into(&self, l: usize) -> Span {
        l.checked_sub(1).and_then(|before| self.left(before)).unwrap_or(self.at(l).x_buf[l & 1])
    }

    /// Where layer `l` leaves its output, if that stays.
    fn left(&self, l: usize) -> Option<Span> {
        self.tap_x.iter().find(|(of, _)| *of == l).map(|(_, rows)| *rows)
    }

    /// The lanes with the buffers of a step of `rows` rows each.
    fn of_rows(&self, rows: u32) -> std::result::Result<&Self, String> {
        self.forms().find(|l| l.each == rows).ok_or_else(|| format!("no step of {rows} rows a lane"))
    }

    /// The lanes with the buffers of each kind of step: of one row, and of [`EACH`] where they draft.
    fn forms(&self) -> impl Iterator<Item = &Self> {
        [Some(self), self.drafting.as_ref().map(|d| &d.wide)].into_iter().flatten()
    }

    /// By layer, where a step of `rows` rows that a lane takes alone leaves its routes: the same place for
    /// every lane, and not that of a step of all lanes (none: the load routes no experts).
    // TODO(proof #1217): the readers of a step take the routes from where that step left them, one
    // of a lane alone or of all lanes.
    fn routes_alone(&self, rows: u32) -> std::result::Result<Vec<Span>, String> {
        let own = self.of_rows(rows)?.alone(0).map_err(|e| e.to_string())?;
        let layers = if self.dims.experts { self.dims.layers() as u64 } else { 0 };
        (0..layers).map(|l| own.kept_routes(l).ok_or_else(|| format!("missing routes of layer {l} of a lane alone"))).collect()
    }

    /// Whether one step verifies the drafts of all lanes. (Where a program holds a whole step, each lane
    /// verifies its own in a step of its own.)
    fn rounds(&self) -> bool {
        self.drafting.is_some() && !self.dims.whole
    }

    /// The rows of a step of all lanes.
    fn rows(&self) -> u32 {
        self.lanes * self.each
    }

    /// The word of lane `lane` that names the row its recurrences go on behind (`None`: they go on behind
    /// the only one).
    fn kept_rows_of(&self, lane: usize) -> Option<Span> {
        self.slots.get(lane).copied()
    }

    /// The output rows of layer `unit` a step leaves, those of each lane together: of a steered layer the rows
    /// before the steering, as on one lane.
    fn kept_rows(&self, unit: u64) -> Option<Span> {
        let l = usize::try_from(unit).ok()?;
        self.steer.filter(|st| st.layer == l).map(|st| st.pre_buf).or_else(|| self.left(l))
    }

    /// The row each lane's step leaves for the queries of layer `unit`, laid out like one of its key cache.
    fn kept_queries(&self, unit: u64) -> Option<Vec<Span>> {
        self.tap_q.as_ref().filter(|(at, _)| *at as u64 == unit).map(|(_, rows)| rows.clone())
    }

    /// The router's selected expert IDs (`[ROUTES, rows]` i32) left by layer `unit` of a whole
    /// step (`layered`) or a split/drafted step with the observatory on (`tap_r`).
    fn kept_routes(&self, unit: u64) -> Option<Span> {
        let l = usize::try_from(unit).ok().filter(|&l| l < self.dims.layers())?;
        self.layered
            .get(l)
            .and_then(|w| w.experts.as_ref())
            .map(|e| e.ids)
            .or_else(|| self.tap_r.iter().find(|(at, _)| *at == l).map(|(_, s)| *s))
    }

    /// How a lane's keys and the queries kept for the radar lie: every head of a row side by side.
    fn attention_blocks(&self) -> [Blocks; 2] {
        [Blocks { count: 1, row: self.attend.key_row() }; 2]
    }

    /// The lanes' own buffers at `base`, beside the load of `one` in `slab`: its weights are theirs.
    /// `tables`: every lane has rotary tables of its own. `kept`: positions a lane keeps a state of.
    // TODO(proof #1217): every weight a step of the lanes reads is a whole weight of the
    // load, and every row of a rotary table inside its table.
    fn build(d: &Dims, base: u64, capacity: u64, lanes: u32, max_ctx: u32, tables: bool, keep: LaneKeep, tapped: Tapped, draft: Option<&Ends>, one: &Layout, slab: Span, places: Span) -> Result<Self> {
        if !(1..=64).contains(&lanes) || u64::from(max_ctx) != one.context() {
            return Err(format!("{lanes} lanes of {max_ctx} positions on a load of {}", one.context()).into());
        }
        let nch = max_ctx / KV_CHUNK;
        let b = u64::from(lanes);
        let h = u64::from(d.hidden);
        let inter = u64::from(d.inter);
        let v = u64::from(d.vocab);
        let attend = one.attend();
        if (attend.heads.kv, attend.heads.queries, attend.heads.width) != (d.kv_heads.into(), d.queries.into(), d.head.into()) || attend.single != d.experts {
            return Err("the lanes take another attention than their load".into());
        }
        let rows = 128 * 4 * u64::from(max_ctx);
        let field = |name: &str, bytes: u64| -> Result<Span> {
            let f = one.fields.get(name).ok_or_else(|| format!("the load has no weight {name}"))?;
            let table = name.starts_with("rope_");
            if f.offset + f.bytes > one.weight_bytes || f.bytes < bytes || (!table && f.bytes != bytes) {
                return Err(format!("weight {name} holds {} bytes, a lane reads {bytes}", f.bytes).into());
            }
            Ok(slab.subspan(f.offset, bytes)?)
        };

        let mut al = Alloc {
            ar: Arena::hbm(base, capacity)?,
            base,
            used: 0,
        };

        let embed_table = field("embed_table", v * h * 2)?;
        let w_final = field("w_final", h * 2)?;
        use crate::engine::lm_head;
        // TODO(proof #1217): the lanes use the single owner's exact head, cast and channel table.
        let (w_lm, head_tables) = if d.fp8_head {
            let width = CastShape::of(1, d.hidden)?.lanes;
            (field(lm_head::FP8_NAME, v * h)?, Some([
                field(&direct_fp8::cast_name(lm_head::CAST_CS), 2 * u64::from(width))?,
                field(&direct_fp8::table_name(lm_head::FP8_NAME), v * 2)?,
            ]))
        } else {
            (field(lm_head::BF16_NAME, v * h * 2)?, None)
        };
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
                qkvz: scales("W_qkvz", d.recurrence.qkvz)?,
                o: scales("W_o", d.hidden)?,
                gate: scales("W_gate", d.inter)?,
                up: scales("W_up", d.inter)?,
                down: scales("W_down", d.hidden)?,
                h: site("h", d.hidden)?,
                core: site("core", d.core())?,
                h2: site("h2", d.hidden)?,
                m: site(if d.experts { "ms" } else { "m" }, d.inter)?,
            };
            // TODO(proof #1217): a product reads codes exactly where its weight is FP8.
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
                        weight("W_qkvz", u64::from(d.recurrence.qkvz) * h * 2)?,
                        weight("W_ba", u64::from(BA_DIM) * h * 2)?,
                        weight("conv_w", u64::from(d.recurrence.qkv) * 4 * 4)?,
                        weight("conv_b", u64::from(d.recurrence.qkv) * 4)?,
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
            let experts = d.experts.then(|| experts::Weights::of(d.fp8, |name, bytes| field(&format!("L{l}_{name}"), bytes))).transpose()?;
            layers.push(Q3LayerSpans {
                quant,
                experts,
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
                scales: (full && attend.numbers == joint::Numbers::Fp8).then(|| field(&format!("L{l}_{}", crate::engine::qwen3::kv8::KV8_SUFFIX), super::layout::KV8_TABLE)).transpose()?,
                chunks: [Vec::new(), Vec::new(), Vec::new()],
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
        let [key_row, value_row] = [attend.key_row(), attend.value_row()];
        let order = |suffix: &str| -> Vec<usize> {
            let mut at: Vec<_> = (0..d.layers()).filter_map(|l| Some((one.fields.get(&staged(l, suffix))?.offset, l))).collect();
            at.sort_unstable();
            at.into_iter().map(|(_, l)| l).collect()
        };
        for _ in 0..lanes {
            for l in order("kcache") {
                layers[l].k_cache.push(al.take(u64::from(max_ctx) * key_row)?);
            }
            for l in order("vcache") {
                layers[l].v_cache.push(al.take(u64::from(max_ctx) * value_row)?);
            }
        }
        let kv_bytes = al.used - kv0;
        let recurrent = order("gs");
        if recurrent.len() != d.full.iter().filter(|f| !**f).count() {
            return Err("the load holds other recurrences than its checkpoint".into());
        }
        // Kind by kind the lanes' own state, a paused prompt's and those of the kept positions.
        let (state, [keys, values], conv) = (d.recurrence.state(), d.recurrence.pending(), d.recurrence.conv());
        let bank = conv * draft.map_or(1, |_| EACH.into());
        for _ in 0..lanes {
            for (kind, bytes) in [2 * state, 2 * keys, 2 * values, bank, bank].into_iter().enumerate() {
                for &l in &recurrent {
                    let ly = &mut layers[l];
                    let to = if kind < 3 { &mut ly.chunks[kind] } else { &mut ly.cs_bank[kind - 3] };
                    to.push(al.take(bytes)?);
                }
            }
        }
        for n in 0..b * (1 + keep.slots) {
            for (kind, bytes) in [state, conv].into_iter().enumerate() {
                for &l in &recurrent {
                    let ly = &mut layers[l];
                    let to = if n < b { &mut ly.spare[kind] } else { &mut ly.kept[kind] };
                    to.push(al.take(bytes)?);
                }
            }
        }
        let state_bytes = al.used - kv0 - kv_bytes;
        // Each shelf like a lane: its caches by kind, then its one position.
        let shelf0 = al.used;
        for _ in 0..keep.shelves {
            let (keys, values) = (order("kcache"), order("vcache"));
            let k = keys.iter().map(|_| al.take(key_row * keep.rows)).collect::<Result<Vec<_>>>()?;
            for l in values {
                let at = keys.iter().position(|&k| k == l).ok_or("a layer without its cache")?;
                let v = al.take(value_row * keep.rows)?;
                layers[l].shelves.push([k[at], v]);
            }
            for (kind, bytes) in [state, conv].into_iter().enumerate() {
                for &l in &recurrent {
                    layers[l].kept[kind].push(al.take(bytes)?);
                }
            }
        }
        let shelves = [keep.shelves, keep.rows, al.used - shelf0];
        let full = d.full.iter().filter(|f| **f).count() as u64;
        let spared = (0..lanes).map(|_| al.take(full * (key_row + value_row))).collect::<Result<Vec<_>>>()?;
        let mut ropes = Vec::with_capacity(lanes as usize);
        for _ in 0..lanes {
            ropes.push(if tables { [al.take(rows)?, al.take(rows)?] } else { [field("rope_c", rows)?, field("rope_s", rows)?] });
        }

        // (a line a word, one behind the other: a step's are one transfer)
        let words = al.take(b * LINE as u64 * if draft.is_some() { 2 } else { 1 })?;
        let word = |i: u32| words.subspan(u64::from(i) * LINE as u64, 4);
        let cursors = (0..lanes).map(word).collect::<std::result::Result<Vec<_>, _>>()?;
        let slots = (0..if draft.is_some() { lanes } else { 0 }).map(|i| word(lanes + i)).collect::<std::result::Result<Vec<_>, _>>()?;
        let lines = d.experts.then(|| experts::lines_of(lanes * if draft.is_some() { EACH } else { 1 }, |bytes| al.take(bytes))).transpose()?;
        let steer0 = al.used;
        let steer = one.steer_layer.map(|_| -> Result<_> {
            let r = al.take((h * 4).next_multiple_of(CACHE_LINE))?;
            let doses = al.take((crate::engine::direct_steer::DOSE_CELL_BYTES * b).next_multiple_of(CACHE_LINE))?;
            Ok(crate::engine::direct_steer::SteerSpans { r, doses, out: None, prefill_dose: None, lanes })
        }).transpose()?;
        let mut steer_bytes = al.used - steer0;
        let holds = if d.whole { Holds::ENDS } else { Holds::ALL };
        let work = |al: &mut Alloc, each: u32, more: &[usize]| Work::of(al, d, [lanes, each, nch], attend, holds, lines, tapped, more, one.steer_layer.zip(steer), empty);
        let (own, more) = work(&mut al, 1, &[])?;
        steer_bytes += more;
        let area = al.used.next_multiple_of(CACHE_LINE);
        let layered = if d.whole { Work::layers(&mut al, d, [lanes, 1, nch], attend, lines, empty)? } else { vec![] };
        if d.whole && draft.is_some() {
            // (a lane's own drafted step has its rows in the same memory, which may have to be larger for it)
            // TODO(proof #1217): the memory holds every kind of step that works in it.
            let mut own = Alloc { ar: Arena::hbm(base + area, capacity.saturating_sub(area))?, base: base + area, used: 0 };
            Work::layers(&mut own, d, [1, EACH, nch], attend, lines, empty)?;
            if let more @ 1.. = own.used.saturating_sub(al.used - area) {
                al.take(more)?;
            }
        }
        let mut area = if layered.is_empty() { empty } else { al.ar.backing().subspan(area, al.used - area)? };
        let (wide0, steers) = (al.used, steer_bytes);
        let wide = match draft {
            Some(ends) => {
                let (work, more) = work(&mut al, EACH, &ends.taps)?;
                steer_bytes += more;
                let seats = drafts::Seats::take(ends, lanes, |bytes| al.take(bytes))?;
                if !d.whole && d.experts {
                    // (one lane's rows of every layer: its own steps hold a whole step each)
                    let from = al.used;
                    Work::layers(&mut al, d, [1, EACH, nch], attend, lines, empty)?;
                    area = al.ar.backing().subspan(from, al.used - from)?;
                }
                Some((work, seats))
            }
            None => None,
        };
        let bytes = al.used - wide0 - (steer_bytes - steers);
        let mut out = Self {
            dims: d.clone(),
            attend,
            places,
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
            head_tables,
            ropes,
            zero_slot,
            layers,
            words,
            cursors,
            work: own,
            layered,
            area,
            lines,
            drafting: None,
            slots,
            steer_bytes,
        };
        if let Some((work, seats)) = wide {
            out.drafting = Some(Box::new(Drafting { wide: Self { work, layered: vec![], ..out.clone() }, seats, bytes }));
        }
        Ok(out)
    }
}

impl Work {
    /// Those of every layer of a step of `each` rows for each of `lanes`, and of what follows the last one.
    fn layers(al: &mut Alloc, d: &Dims, [lanes, each, nch]: [u32; 3], attend: Attend, lines: Option<Span>, empty: Span) -> Result<Vec<Self>> {
        (0..=d.layers()).map(|l| Ok(Self::of(al, d, [lanes, each, nch], attend, Holds::layer(&d.full, l), lines, Tapped::default(), &[], None, empty)?.0)).collect()
    }

    /// Takes the buffers of a step of `lanes` lanes with `each` rows and `nch` pages: with rows for the
    /// readers of `tapped` and the outputs of the layers `more`. Returns the bytes of those for the
    /// steering of a layer too.
    #[allow(clippy::too_many_arguments)]
    fn of(al: &mut Alloc, d: &Dims, [lanes, each, nch]: [u32; 3], attend: Attend, holds: Holds, lines: Option<Span>, tapped: Tapped, more: &[usize], steer: Option<(usize, crate::engine::direct_steer::SteerSpans)>, empty: Span) -> Result<(Self, u64)> {
        let (b, h, inter, v) = (u64::from(lanes * each), u64::from(d.hidden), u64::from(d.inter), u64::from(d.vocab));
        let tok_ids = if holds.ends { al.take(b * 4)? } else { empty };
        let x_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let h_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?, al.take(b * h * 2)?];
        let delta_buf = [al.take(b * h * 2)?, al.take(b * h * 2)?];
        let qkvz_buf = al.take(b * u64::from(d.recurrence.qkvz) * 2)?;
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
        let raw = [eight(2 * u64::from(d.qg().max(if d.full.contains(&false) { d.recurrence.qkvz } else { 0 })))?, eight(2 * u64::from(d.kv()))?, eight(2 * u64::from(d.kv()))?, eight(2 * h)?, eight(2 * h)?];
        let experts = d.experts.then(|| experts::Rows::take(d, lanes * each, lines.ok_or("routed lanes without their lines")?, |bytes| al.take(bytes))).transpose()?;
        // (one FP8 code an element of each row, and one raw BF16 score a token)
        let mut scratch = |width: u64, element: u64| match crate::decisions::row_scratch(b, width, element, holds.ends && d.fp8_head) {
            Some(0) => Ok(empty),
            Some(bytes) => al.take(bytes),
            None => Err(format!("no scratch for {b} rows of {width} elements of the output layer").into()),
        };
        let [head_codes, head_raw] = [scratch(h, 1)?, scratch(v, 2)?];
        let [logits_out, argmax_out] = if holds.ends { [al.take(b * v * 2)?, al.take(b * 4)?] } else { [empty; 2] };

        let mut rows = |channels: u32| if holds.recurs { al.take(b * u64::from(channels) * 4) } else { Ok(empty) };
        let [gdn_eg, gdn_beta, gdn_y] = [rows(GDN_HVP)?, rows(GDN_HVP)?, rows(d.recurrence.out)?];
        let mut take_of = |held: bool, bytes: u64| (0..if held { lanes } else { 0 }).map(|_| al.take(bytes)).collect::<Result<Vec<Span>>>();
        let mut take_vec = |bytes: u64| take_of(holds.recurs, bytes);
        let r = d.recurrence;
        let gdn_q = take_vec(u64::from(each * r.out) * 4)?;
        let gdn_k = take_vec(u64::from(each * r.out) * 4)?;
        let gdn_v = take_vec(u64::from(each * r.out) * 4)?;
        let gdn_cs_ckpt = take_vec(r.conv())?;
        let [query, partial, stats] = attend.page_bytes(each);
        let mut take_vec = |bytes: u64| take_of(holds.attends, bytes);
        let attn_qb = take_vec(query)?;
        let attn_stats = take_vec(stats * u64::from(nch))?;
        let attn_pv = take_vec(partial * u64::from(nch))?;
        let attn_out = take_vec(u64::from(each * d.head * d.queries * d.kv_heads) * 4)?;
        let [scores, probs] = attend.unit_bytes(each, KV_CHUNK);
        let attn_cells = if d.experts {
            let units = u64::from(nch) * attend.products(each);
            let of = |all: &Span| (0..units).map(|i| Ok([all.subspan(i * (scores + probs), scores)?, all.subspan(i * (scores + probs) + scores, probs)?])).collect::<Result<Vec<_>>>();
            take_vec(units * (scores + probs))?.iter().map(of).collect::<Result<_>>()?
        } else {
            vec![]
        };
        if tapped.queries.is_some_and(|l| d.full.get(l) != Some(&true)) || tapped.output.is_some_and(|l| l >= d.layers()) {
            return Err(format!("the lanes have no rows for the readers of {tapped:?}").into());
        }
        let tap_q = tapped.queries.map(|l| Ok::<_, Error>((l, take_of(true, u64::from(each) * attend.key_row())?))).transpose()?;
        // (a steered layer has the rows its readers take already)
        let steered = |l: usize| steer.is_some_and(|(at, _)| at == l);
        let stays = tapped.outputs(d.layers()).filter(|of| of.len() > 1 || !of.clone().any(steered)).unwrap_or(0..0);
        let mut tap_x = Vec::new();
        if !stays.is_empty() {
            let rows = al.take(stays.len() as u64 * b * h * 2)?;
            for (i, l) in stays.clone().enumerate() {
                tap_x.push((l, rows.subspan(i as u64 * b * h * 2, b * h * 2)?));
            }
        }
        for &l in more.iter().filter(|l| !stays.contains(l) && !steered(**l)) {
            tap_x.push((l, al.take(b * h * 2)?));
        }
        // Split/drafted routed steps reuse one `experts.ids` buffer across layers; keep per-layer
        // route IDs only when the observatory is on (`tapped.all`) and layers lack `layered`
        // (`!d.whole`). Whole steps already retain per-layer `layered[l].experts.ids`.
        // TODO(proof #1217): `tap_r` allocates 0 bytes when `!tapped.all` or `d.whole`,
        // is accounted in `Q3BatchLayout::total_bytes` / `Drafting::bytes`, and never overlaps scratch.
        let mut tap_r = Vec::new();
        if d.experts && !d.whole && tapped.all {
            let logical = b * u64::from(experts::ROUTES) * 4;
            let stride = logical.next_multiple_of(CACHE_LINE);
            let rows = al.take(d.layers() as u64 * stride)?;
            for l in 0..d.layers() {
                tap_r.push((l, rows.subspan(l as u64 * stride, logical)?));
            }
        }

        let steer0 = al.used;
        let steer = steer.map(|(layer, spans)| Ok::<_, Error>(Q3BatchSteer {
            layer,
            spans,
            zeros: al.take(b * h * 2)?,
            pre_buf: al.take(b * h * 2)?,
            post_buf: al.take(b * h * 2)?,
            discard_h: al.take(b * h * 2)?,
            discard_h8: if d.fp8 { al.take(b * h)? } else { empty },
        })).transpose()?;
        let steers = al.used - steer0;
        let lists_out = if holds.ends { al.take(b * direct_row_list::LIST_BYTES)? } else { empty };
        let work = Self {
            each,
            tok_ids,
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
            experts,
            head_codes,
            head_raw,
            logits_out,
            argmax_out,
            lists_out,
            gdn_q,
            gdn_k,
            gdn_v,
            gdn_eg,
            gdn_beta,
            gdn_y,
            gdn_cs_ckpt,
            attn_qb,
            attn_stats,
            attn_pv,
            attn_out,
            attn_cells,
            tap_q,
            tap_x,
            tap_r,
            steer,
        };
        Ok((work, steers))
    }
}

/// Where the lanes' readers find the rows of a step, which all lanes take together, one row each or
/// [`EACH`], or one lane alone.
struct StepRows<'a> {
    hbm: ResidentBuffer,
    layout: &'a Q3BatchLayout,
    /// The load's own buffers, where every prompt is read, and the model they are of.
    one: (ResidentBuffer, &'a Layout),
    model: &'a TapModel,
    /// The rows of each kind of step a lane takes alone, and by layer where it leaves its routes, the same
    /// place for every lane (none: the load routes no experts).
    alone: Vec<(u32, Vec<Span>)>,
}

impl<'a> StepRows<'a> {
    /// `alone`: the rows of the steps a lane may take alone.
    fn of(hbm: ResidentBuffer, layout: &'a Q3BatchLayout, one: (ResidentBuffer, &'a Layout), model: &'a TapModel, alone: &[u32]) -> Place<Self> {
        let alone = alone.iter().map(|&rows| Ok((rows, layout.routes_alone(rows)?))).collect::<Place<_>>()?;
        Ok(Self { hbm, layout, one, model, alone })
    }

    /// The buffers of a step of `rows` rows that a lane takes alone (`None`: it takes none).
    fn own(&self, rows: u32) -> Option<&Q3BatchLayout> {
        self.alone.iter().find(|x| x.0 == rows).and_then(|_| self.layout.of_rows(rows).ok())
    }
}

type Place<T = View> = std::result::Result<T, String>;

impl TapSource for StepRows<'_> {
    fn widths(&self) -> Vec<u32> {
        self.alone.iter().map(|x| x.0).collect()
    }

    fn hidden(&self, unit: u64, lane: usize, width: u32, _: bool) -> Place {
        if let Some(of) = self.own(width) {
            let all = of.kept_rows(unit).ok_or_else(|| format!("the output of layer {unit} is not kept"))?;
            let lanes = u64::from(self.layout.lanes);
            let row = all.bytes() / lanes;
            let span = all.subspan(lane as u64 * row, row).map_err(|e| e.to_string())?;
            return Ok((self.hbm, span));
        }
        Err(format!("lane {lane} runs layer {unit} with the others alone"))
    }

    fn query(&self, unit: u64, lane: usize, rows: u32, odd: bool) -> Place {
        if let Some(of) = self.own(rows) {
            let blocks = of.kept_queries(unit).ok_or_else(|| format!("the queries of layer {unit} are not kept"))?;
            let span = *blocks.get(lane).ok_or_else(|| format!("lane {lane} has no queries of layer {unit}"))?;
            return Ok((self.hbm, span));
        }
        self.hidden(unit, lane, rows, odd)
    }

    fn keys(&self, unit: u64, lane: usize) -> Place {
        let keys = usize::try_from(unit).ok().and_then(|l| self.layout.layers.get(l)?.k_cache.get(lane).copied());
        Ok((self.hbm, keys.ok_or_else(|| format!("lane {lane} has no keys of layer {unit}"))?))
    }

    fn attention_blocks(&self, _: u64) -> Place<[Blocks; 2]> {
        let own = self.layout.attention_blocks();
        if own != self.one.1.attention_blocks() {
            return Err("a lane keeps its keys in another order than the load its prompts are read in".into());
        }
        Ok(own)
    }

    fn staged_keys(&self, unit: u64) -> Place<Option<View>> {
        super::nic::keys_of(self.one.1, self.one.0, self.model, unit).map(Some)
    }

    fn shared(&self) -> Vec<u32> {
        if self.layout.rounds() { vec![1, EACH] } else { vec![1] }
    }

    fn hidden_of_all(&self, unit: u64, rows: u32) -> Place {
        Ok((self.hbm, self.layout.of_rows(rows)?.kept_rows(unit).ok_or_else(|| format!("the output of layer {unit} is not kept"))?))
    }

    fn query_of_all(&self, unit: u64, rows: u32) -> Place<Vec<View>> {
        let blocks = self.layout.of_rows(rows)?.kept_queries(unit).ok_or_else(|| format!("the queries of layer {unit} are not kept"))?;
        Ok(blocks.into_iter().map(|q| (self.hbm, q)).collect())
    }

    fn routes(&self, unit: u64, _lane: usize, width: u32, _odd: bool) -> Place<Option<View>> {
        let of = self.alone.iter().find(|x| x.0 == width);
        Ok(of.and_then(|(_, layers)| layers.get(unit as usize)).map(|&s| (self.hbm, s)))
    }

    fn routes_of_all(&self, unit: u64, rows: u32) -> Place<Option<View>> {
        if self.layout.dims.experts {
            return Ok(self.layout.of_rows(rows)?.kept_routes(unit).map(|s| (self.hbm, s)));
        }
        Ok(None)
    }
}

/// A field of the one-lane layout the lanes copy: a K/V cache (`kcache`, `vcache`), or a bank of a
/// recurrence (`s.0`, `s.1`, `cs.0`, `cs.1`).
fn staged(layer: usize, suffix: &str) -> String {
    if suffix.ends_with("cache") || matches!(suffix, "gs" | "gk" | "gd") { format!("L{layer}_{suffix}") } else { format!("#L{layer}.{suffix}") }
}

/// The form of the staging's state behind row `rows`: the bank of the convolution's rows, and the
/// half that has the state of the chunk the next row lies in.
// TODO(proof #1217): the half is the one the staging's last tile left the state in.
fn parked(odd: bool, rows: usize) -> usize {
    usize::from(odd) + 2 * (rows / CHUNK % 2)
}

/// The form a landing copy has among those of a recurrent state: after the [`parked`] ones, each into
/// the bank `to` that the next step of the lanes reads.
fn landing(from: usize, to: usize) -> usize {
    4 + 2 * from + (to & 1)
}

impl Q3BatchLayout {
    /// The front end of lane `lane`'s attention in layer `l`: its queries, and its row of the caches.
    fn front(&self, kernels: &mut dyn Kernels, l: usize, lane: usize) -> Result<Call> {
        let (d, a, ly, own) = (&self.dims, self.attend, &self.layers[l], self.at(l));
        let each = self.each;
        let row = |s: Span, width: u32| -> Result<Span> { Ok(s.subspan(lane as u64 * u64::from(each * width) * 2, u64::from(each * width) * 2)?) };
        let (j, n) = (u32::try_from(a.joint(each))?, a.numbers);
        let (turns, cache) = (vec![128, self.max_ctx], vec![d.kv(), self.max_ctx]);
        let mut args = vec![
            (Input(Bf16), vec![d.qg(), each], row(own.qg_buf, d.qg())?),
            (Input(Bf16), vec![d.kv(), each], row(own.k_proj_buf, d.kv())?),
            (Input(Bf16), vec![d.kv(), each], row(own.v_proj_buf, d.kv())?),
            (Input(F32), vec![d.head], ly.qn_w),
            (Input(F32), vec![d.head], ly.kn_w),
            (Input(F32), turns.clone(), self.ropes[lane][0]),
            (Input(F32), turns, self.ropes[lane][1]),
            (Input(I32), vec![1], self.cursors[lane]),
        ];
        args.extend(ly.scales.map(|s| (Input(F32), vec![32], s)));
        args.extend([
            (Output(n.query()), vec![j * d.head, d.kv_heads * d.queries * each], own.attn_qb[lane]),
            (Output(n.key()), cache.clone(), ly.k_cache[lane]),
            (Output(n.value()), cache, ly.v_cache[lane]),
        ]);
        launch(kernels, "gaudium_attn_rows", &[d.queries, j, n.form()], &args)
    }

    /// Where lane `lane`'s attention in layer `l` over the first `pages` pages works.
    fn reply(&self, l: usize, lane: usize, pages: u32) -> Result<joint::Layer> {
        let [_, partial, stats] = self.attend.page_bytes(self.each);
        let (n, own) = (u64::from(pages), self.at(l));
        Ok(joint::Layer {
            cursor: self.cursors[lane],
            keys: self.layers[l].k_cache[lane],
            values: self.layers[l].v_cache[lane],
            query: own.attn_qb[lane],
            partial: own.attn_pv[lane].subspan(0, n * partial)?,
            stats: own.attn_stats[lane].subspan(0, n * stats)?,
            answer: own.attn_out[lane],
        })
    }

    /// What moves between the load's own caches in `slab` and lane `lane`'s in `own`: of a shelf, which
    /// the places behind the lanes are, the rows it has and no state.
    // TODO(proof #1217): the chunks hold every row of the lane's caches once, and a state
    // moves between a bank of the staging and the lane's spare or the bank its next step reads.
    fn stage_pairs(&self, one: &Layout, slab: Span, own: Span, lane: usize) -> Result<StagePairs> {
        let field = |l: usize, suffix: &str| -> Result<Span> {
            let f = one.fields.get(&staged(l, suffix)).ok_or("a staged buffer is not in the load")?;
            Ok(slab.subspan(f.offset, f.bytes)?)
        };
        let rows = [self.attend.key_row(), self.attend.value_row()];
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
        order.sort_by_key(|&l| if self.layers[l].is_full { cache(l, 0) } else { self.layers[l].chunks[0][shelf.map_or(lane, |_| 0)] }.address());
        let (full, recurrent): (Vec<usize>, Vec<usize>) = order.into_iter().partition(|&l| self.layers[l].is_full);
        let mut out = StagePairs { within: Some([slab, own]), ..StagePairs::default() };
        for c in 0..all.div_ceil(chunk) {
            let (at, n) = (c * chunk, chunk.min(all - c * chunk));
            let mut pairs = Vec::with_capacity(2 * full.len());
            for (kind, (suffix, row)) in ["kcache", "vcache"].into_iter().zip(rows).enumerate() {
                for &l in &full {
                    pairs.push((field(l, suffix)?.subspan(at * row, n * row)?, cache(l, kind).subspan(at * row, n * row)?));
                }
            }
            out.chunks.push(pairs);
        }
        // (no step writes to a shelf, so its row 0 stays with the others)
        if shelf.is_some() {
            return Ok(out);
        }
        // Row 0 of each cache.
        let mut at = 0;
        for (suffix, row) in ["kcache", "vcache"].into_iter().zip(rows) {
            for &l in &full {
                out.spared.push((field(l, suffix)?.subspan(0, row)?, self.spared[lane].subspan(at, row)?));
                at += row;
            }
        }
        if !recurrent.is_empty() {
            // The parts of a state in form `from`: that of its chunk, the convolution's rows and,
            // where a step goes on within the chunk, the rows of it that are read.
            let state = |from: usize, to: &dyn Fn(&Q3LayerSpans) -> Result<Vec<Span>>| -> Result<Vec<(Span, Span)>> {
                let (bank, half) = (from % 2, from as u64 / 2);
                let owns = recurrent.iter().map(|&l| to(&self.layers[l])).collect::<Result<Vec<_>>>()?;
                let mut pairs = Vec::with_capacity(4 * recurrent.len());
                for (kind, name) in ["gs", ["cs.0", "cs.1"][bank], "gk", "gd"].into_iter().enumerate() {
                    for (&l, own) in recurrent.iter().zip(&owns) {
                        let Some(&own) = own.get(kind) else { continue };
                        // (behind the convolution's rows the load has room for a verify step's)
                        let at = if kind == 1 { 0 } else { half * own.bytes() };
                        pairs.push((field(l, name)?.subspan(at, own.bytes())?, own));
                    }
                }
                Ok(pairs)
            };
            let forms = (0..4).map(|from| state(from, &|ly| Ok(vec![ly.spare[0][lane], ly.spare[1][lane]]))).collect::<Result<Vec<_>>>()?;
            out.load = forms.clone();
            out.save = forms;
            for from in 0..4 {
                for to in 0..2 {
                    debug_assert_eq!(out.save.len(), landing(from, to));
                    let half = from as u64 / 2;
                    let of = |s: Span| -> Result<Span> { Ok(s.subspan(half * (s.bytes() / 2), s.bytes() / 2)?) };
                    out.save.push(state(from, &|ly| Ok(vec![of(ly.chunks[0][lane])?, ly.cs_bank[to][lane].subspan(0, self.dims.recurrence.conv())?, of(ly.chunks[1][lane])?, of(ly.chunks[2][lane])?]))?);
                }
            }
        }
        Ok(out)
    }

    /// Where lane `lane`'s kept prompts lie: its own caches, but for the row 0 that the other lanes'
    /// steps write over, and the state of each of its `slots` positions. Both by layer number, as one
    /// lane names them (`reuse::saved_rows`).
    // TODO(proof #1217): row 0 is named where `stage_pairs` keeps it, cache for cache.
    fn lane_rows(&self, lane: usize, slots: usize) -> Result<LaneRows> {
        use crate::decisions::{kv_vperm_rows, KvDtype};
        let full: Vec<&Q3LayerSpans> = self.layers.iter().filter(|l| l.is_full).collect();
        let mut stored: Vec<u64> = full.iter().map(|l| l.k_cache[lane].address()).collect();
        stored.sort_unstable();
        // (`stage_pairs` keeps the rows cache kind after kind, layer after layer as their caches lie)
        let (n, values) = (full.len() as u64, if self.attend.numbers == joint::Numbers::Bf16 { KvDtype::KvBf16 } else { KvDtype::KvFp8 });
        let [key, value] = [self.attend.key_row(), self.attend.value_row()];
        let mut first = Vec::with_capacity(2 * full.len());
        for (base, row) in [(0, key), (n * key, value)] {
            for layer in &full {
                let l = stored.binary_search(&layer.k_cache[lane].address()).map_err(|_| "a layer without its cache")? as u64;
                first.push(self.spared[lane].subspan(base + l * row, row)?);
            }
        }
        let saved = |caches: Vec<Span>, row_bytes: u64, format: KvDtype| SavedRows { caches, chunk_rows: KV_CHUNK.into(), heads: 1, row_bytes, block: kv_vperm_rows(format) };
        let rows = vec![
            saved(full.iter().map(|l| l.k_cache[lane]).collect(), key, KvDtype::KvBf16),
            saved(full.iter().map(|l| l.v_cache[lane]).collect(), value, values),
        ];
        let recurrent: Vec<&Q3LayerSpans> = self.layers.iter().filter(|l| !l.kept[0].is_empty()).collect();
        let state = |slot: usize| -> Vec<Span> {
            let all = (0..2).flat_map(|kind| recurrent.iter().map(move |l| l.kept[kind][lane * slots + slot]));
            let all: Vec<Span> = all.collect();
            // (a model without a recurrence has no state to keep: a word that never changes stands for it)
            if all.is_empty() { vec![self.zero_slot] } else { all }
        };
        Ok(LaneRows { rows, first, slots: (0..slots).map(state).collect() })
    }

    /// What a file holds of a lane's prompt.
    fn contents(&self) -> Result<Contents> {
        let LaneRows { rows, mut slots, .. } = self.lane_rows(0, 1)?;
        let state = if self.layers.iter().all(|l| l.is_full) { vec![] } else { slots.swap_remove(0) };
        Ok(Contents { rows, group: super::reuse::GROUP, state, drafter: vec![] })
    }

    /// The staging's state in form 0, where a kept position has it, and the place of each.
    // TODO(proof #1217): the places are disjoint, and each holds the state of every
    // recurrence once.
    fn kept_pairs(&self, one: &Layout, slab: Span) -> Result<Vec<Vec<(Span, Span)>>> {
        let mut order: Vec<usize> = (0..self.layers.len()).filter(|&l| !self.layers[l].kept[0].is_empty()).collect();
        order.sort_by_key(|&l| self.layers[l].kept[0][0].address());
        let slots = order.first().map_or(0, |&l| self.layers[l].kept[0].len());
        (0..slots)
            .map(|slot| {
                let mut pairs = Vec::with_capacity(2 * order.len());
                for (kind, name) in ["gs", "cs.0"].into_iter().enumerate() {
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
/// SRAM for the scores and probabilities of a step of the lanes of up to `each` rows, where a plan has it.
fn plan_places(a: Attend, each: u32) -> Result<Span> {
    Ok(Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing().subspan(0, places_bytes(a, each))?)
}
/// Its bytes.
fn places_bytes(a: Attend, each: u32) -> u64 {
    PLACES * a.unit_bytes(each, KV_CHUNK).iter().sum::<u64>()
}
/// Route words for a plan's programs, at the end of those addresses.
const PLAN_WORDS: u64 = 64 << 20;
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
    /// Those that a lane which is the only one with output has steps of its own for (none: it takes the
    /// shared ones).
    alone: Vec<u32>,
    /// The rows and page counts of the steps such a lane gets where the load leaves command pages, the most
    /// wanted first.
    more: Vec<[u32; 2]>,
    /// The page counts of the steps in which each lane verifies its own drafts, that every lane is sure to
    /// have: the whole context, where the lanes take turns (none: one step verifies the drafts of all).
    turns: Vec<u32>,
    /// Of a load that drafts: what its drafter reads, and the page counts of the steps that verify the
    /// drafts of all lanes (none: they take [turns](Self::turns)).
    drafts: Option<Verifies>,
    /// HBM of the K/V caches, the recurrent states, the workspace of the steps (with the lanes'
    /// rotary tables) and the shelves.
    pub bytes: [u64; 4],
    /// Steering buffers inside the lane arena (0 when `--steer` is off).
    pub steer_bytes: u64,
    steer: bool,
    /// Whether the steering kernel's text is among those `commands` has windows for.
    steers: bool,
    pub commands: CommandFootprint,
    /// HBM the card sets aside for more commands than the common ones, for lanes that route experts.
    pub wide: u64,
    /// The buffers of the steps where a plan has them, for the kernels their programs name.
    drawn: std::sync::Arc<Q3BatchLayout>,
}

/// The part of a [`Plan`] for the steps that verify drafts.
#[derive(Clone)]
struct Verifies {
    ends: Ends,
    views: Vec<u32>,
    /// HBM of the drafter's rows and of the buffers of those steps.
    bytes: u64,
}

/// What [`Plan::kernels`] loaded for the steps.
pub(super) struct Loaded {
    /// Of one row a lane, and of [`EACH`].
    plain: Slots,
    wide: Option<Slots>,
    /// Of a lane alone, of one row and of [`EACH`].
    alone: [Slots; 2],
    /// The route words and kernels of the passes of routed experts.
    words: Taken,
}

impl Plan {
    /// The lanes `cfg` asks for beside the load `one` of the same context (`None`: it has one), and
    /// the same plan with fewer shorter views of the attention, down to none (those of the steps
    /// without drafts go first). `tapped`: what their readers take. `gs`: the graphs of the load, for
    /// its drafter.
    // TODO(proof #1217): a load with a drafter has lanes that draft, or is refused.
    pub(super) fn of(cfg: &EngineConfig, model: &ModelSpec, one: &Layout, gs: &[(u32, GraphBuilder)], tapped: Tapped) -> Result<Vec<Self>> {
        if cfg.lanes <= 1 {
            return Ok(vec![]);
        }
        let graph = if one.seed { None } else { Some(drafting_step(gs)?) };
        if graph.is_some() && cfg.lanes > drafts::MOST {
            return Err(format!("{} lanes with a drafter: up to {} draft together", cfg.lanes, drafts::MOST).into());
        }
        let ends = graph.map(|g| Ends::of(g, one)).transpose()?;
        let dims = Dims::of(model)?;
        if dims.experts && ends.is_some() {
            experts::lanes(cfg.lanes)?;
        }
        let split = Self::with(cfg, model, Dims { whole: false, ..dims.clone() }, one, graph, ends.clone(), tapped)?;
        // (programs of whole steps hold the recurrences once for every number of pages)
        // One step for the drafts of all lanes is in many programs, and slower than a step of each lane's own
        // that is whole: lanes that can have those take turns, and share whole steps of one row.
        let whole = if dims.whole && (ends.is_none() || dims.experts) { Self::with(cfg, model, dims, one, graph, ends, tapped)? } else { vec![] };
        Ok(whole.into_iter().chain(split).collect())
    }

    /// The plans of steps in programs of one form.
    fn with(cfg: &EngineConfig, model: &ModelSpec, dims: Dims, one: &Layout, graph: Option<&GraphBuilder>, ends: Option<Ends>, tapped: Tapped) -> Result<Vec<Self>> {
        let widest = if ends.is_some() { EACH } else { 1 };
        let (lanes, max_ctx) = (u32::try_from(cfg.lanes)?, u32::try_from(cfg.max_ctx)?);
        // (images give the rows of a prompt positions of its own)
        let tables = cfg.vision_max_patches > 0 || RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?.two_forms(cfg.max_ctx);
        let slab = Arena::hbm(PLAN_BASE, one.bytes)?.backing();
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let mut keep = LaneKeep::of(cfg, chunk_rows(one));
        keep.slots = keep.slots.min(KEPT);
        let layout = Q3BatchLayout::build(&dims, base, PLAN_END.saturating_sub(base), lanes, max_ctx, tables, keep, tapped, ends.as_ref(), one, slab, plan_places(one.attend(), widest)?)
            .map_err(|e| format!("they take more than 1 TiB of HBM ({e})"))?;
        let total = layout.total_bytes.next_multiple_of(4096);
        let shelves = layout.shelves[2];
        let steer_bytes = layout.steer_bytes;
        let draft_bytes = layout.drafting.as_ref().map_or(0, |d| d.bytes);
        let bytes = [
            layout.kv_bytes,
            layout.state_bytes,
            total - layout.kv_bytes - layout.state_bytes - shelves - steer_bytes - draft_bytes,
            shelves,
        ];
        let hbm = Arena::hbm(base, total)?.backing();
        let kept_copies = layout.kept_pairs(one, slab)?.iter().map(|p| copy_pages(p, Some([slab, hbm]))).sum::<Result<usize>>()?;
        let mut copies = lanes as usize * layout.stage_pairs(one, slab, hbm, 0)?.pages()? + 2 * kept_copies;
        if keep.shelves > 0 {
            copies += keep.shelves as usize * layout.stage_pairs(one, slab, hbm, lanes as usize)?.pages()?;
        }
        let mut lib = Library::unread();
        // (words for the programs of every offer, which no load has together)
        lib.route_into(Routes::new(Arena::hbm(PLAN_END - PLAN_WORDS, PLAN_WORDS)?.backing()));
        let mut taken = Taken::default();
        let counts = page_counts(max_ctx / KV_CHUNK);
        let steered = one.steer_layer;
        // The pages of a step's programs beside those of its attention, and those over each page count.
        let mut step = |layout: &Q3BatchLayout, counts: &[u32], steers: bool| -> Result<(usize, Vec<usize>)> {
            let slots = load_kernels(&mut lib.texts, &dims, layout.lanes, (layout.each, ends.is_some()), steers, Path::new(""))?;
            let kernels = &mut Loads(&mut lib, Path::new(""), &mut taken);
            // the embedding, the readout and the lists of its rows
            let apart = |op: Operation| if scores_inside(layout) { 0 } else { 4 + tiles(&op) };
            let ends = 2 * 4 + apart(layout.head_product()?) + 2 * usize::from(dims.fp8_head && !scores_inside(layout));
            if layout.dims.whole {
                let mut of = |parity: usize, pages: u32| Ok::<_, Error>(step_calls(layout, kernels, parity, &slots, pages)?.iter().map(command_pages).sum::<usize>());
                return Ok((ends, counts.iter().map(|&pages| Ok(of(0, pages)? + of(1, pages)?)).collect::<Result<_>>()?));
            }
            let mut layer = |full: bool, parity: usize, pages: u32| -> Result<usize> {
                // (the layers of a kind have the same calls, but the steered one and the one the radar reads)
                let of = |l: &usize| dims.full[*l] == full;
                let own: std::collections::BTreeSet<usize> = steered.into_iter().chain(tapped.queries).filter(of).collect();
                let plain = (0..dims.full.len()).filter(|l| of(l) && !own.contains(l));
                let mut sum = 0;
                for (l, count) in plain.clone().next().map(|l| (l, plain.count())).into_iter().chain(own.iter().map(|&l| (l, 1))) {
                    sum += count * layer_calls(layout, kernels, l, parity, &slots, pages)?.iter().map(command_pages).sum::<usize>();
                }
                Ok(sum)
            };
            // and the recurrent layers of both parities
            let fixed = ends + layer(false, 0, 0)? + layer(false, 1, 0)?;
            Ok((fixed, counts.iter().map(|&pages| layer(true, 0, pages)).collect::<Result<_>>()?))
        };
        let (mut fixed, views) = step(&layout, &counts, steered.is_some())?;
        let verify = layout.drafting.as_ref().filter(|_| layout.rounds()).map(|d| step(&d.wide, &counts, steered.is_some())).transpose()?;
        // The steps of a lane alone, by view: whole ones, whose rows lie in the memory of the shared ones.
        let own = if ends.is_some() { &[] } else { alone_counts(&dims, &counts) };
        let (mut lone, mut heads) = (vec![0; own.len()], 0);
        for lane in 0..if own.is_empty() { 0 } else { lanes as usize } {
            let (ends, views) = step(&layout.alone(lane)?, own, steered.is_some())?;
            heads += ends;
            lone.iter_mut().zip(views).for_each(|(sum, n)| *sum += n);
        }
        // Those of a load that drafts take what it leaves ([`Lanes::fill`]): here their kernels count.
        let mut later = if ends.is_some() && dims.experts { drafted_alone(&counts) } else { vec![] };
        // TODO(proof #1217): lanes without a step for the drafts of all have each one of its own over
        // the whole context, in the bill of the load.
        let turns = if ends.is_some() && !layout.rounds() { vec![later.remove(0)[1]] } else { vec![] };
        if let Some(d) = layout.drafting.as_ref().filter(|_| !later.is_empty()) {
            for lane in 0..lanes as usize {
                for of in [&layout, &d.wide] {
                    let views: Vec<u32> = later.iter().filter(|x| x[0] == of.each).map(|x| x[1]).collect();
                    step(&of.alone(lane)?, &views, steered.is_some())?;
                }
                if !turns.is_empty() {
                    let (ends, views) = step(&d.wide.alone(lane)?, &turns, steered.is_some())?;
                    fixed += ends + views.iter().sum::<usize>();
                }
            }
        }
        if let (Some(g), Some(ends), Some(d)) = (graph, &ends, &layout.drafting) {
            // (the lanes' drafters have the same calls)
            let (parts, heads) = drafts::lower(g, one, slab, &d.wide, &d.seats, &ends.taps, 0, &mut lib, Path::new(""))?;
            let calls = parts.iter().chain(&heads).map(|p| command_pages(p) + p.tiles() as usize).sum::<usize>();
            let ring = d.seats.ring_pairs(one, slab, 0)?;
            fixed += lanes as usize * (calls + 2 * copy_pages(&ring, Some([slab, hbm]))? + super::clear::Reset::pages(ring.iter().map(|p| p.1)));
        }
        let (whole, shorter) = views.split_last().ok_or("a lane without a page")?;
        let texts: std::collections::BTreeSet<_> = lib.texts.programs.iter().map(|p| p.spec.text_sha384).collect();
        // (and the text that lists rows)
        let windows = 1 + texts.len() + taken.files() + if dims.fp8 { casts(&dims, &[lanes, if own.is_empty() { lanes } else { 1 }])?.len() } else { 0 };
        let steers = texts.contains(&crate::engine::direct_steer::STEER_KERNEL.pin);
        let drawn = std::sync::Arc::new(layout);
        let few = |n: usize| -> Vec<u32> { counts[..n].iter().chain(counts.last()).copied().collect() };
        let some = |at: &[usize]| -> Vec<u32> { at.iter().map(|&i| counts[i]).chain(counts.last().copied()).collect() };
        let sum = |n: usize, views: &[usize]| views[..n].iter().chain(views.last()).sum::<usize>();
        // (how many of the shorter views each kind of step has)
        let most = shorter.len();
        let first = |n: usize| (0..n).collect::<Vec<_>>();
        let offers: Vec<(Vec<usize>, usize)> = match &verify {
            Some(_) => (0..=most).rev().map(|n| (first(n), most)).chain((0..most).rev().map(|n| (vec![], n))).collect(),
            None if turns.is_empty() => (0..=most).rev().map(|n| (first(n), 0)).collect(),
            // (each lane's own drafted steps take many pages: the views that save the least time go first)
            None => {
                let long: Vec<usize> = first(most).into_iter().filter(|&i| counts[i] >= ALONE_FROM).collect();
                // TODO(proof #1217): in whole steps a lane reads at most MOST_OVER times the pages it
                // fills; a load without room for those views shares split steps, which take fewer pages.
                let close = |at: &Vec<usize>| some(at).windows(2).all(|w| w[1] <= MOST_OVER * w[0]) && some(at)[0] <= ALONE_FROM.max(counts[0]);
                std::iter::once(first(most)).chain((0..=long.len()).rev().map(|n| long[..n].to_vec())).filter(close).map(|at| (at, 0)).collect()
            }
        };
        // Every shared view with all steps of a lane alone, without the second, with the shortest and every
        // other one, with the two ends and with none, and then fewer shared views. (Most chats of a lone user
        // are short, and one longer view up costs little where views are short.)
        let (all, end) = (0..own.len(), own.len().saturating_sub(1));
        let every_other = all.clone().filter(|i| *i == 0 || (end - i) % 2 == 0).collect();
        let most = all.clone().filter(|i| *i != 1 || own.len() < 4).collect();
        let mut owns: Vec<Vec<usize>> = vec![all.clone().collect(), most, every_other, all.filter(|i| *i == 0 || *i == end).collect(), vec![]];
        owns.dedup();
        let offers = owns.into_iter().map(|own| (offers[0].clone(), own)).chain(offers[1..].iter().map(|o| (o.clone(), vec![])));
        Ok(offers
            .map(|((n, m), at)| Self {
                dims: dims.clone(),
                lanes,
                max_ctx,
                tables,
                keep,
                tapped,
                views: some(&n),
                alone: at.iter().map(|&i| own[i]).collect(),
                more: if ends.is_some() { later.clone() } else { more_alone(own, &at).into_iter().map(|pages| [1, pages]).collect() },
                turns: turns.clone(),
                drafts: ends.clone().map(|ends| Verifies { ends, views: if verify.is_some() { few(m) } else { vec![] }, bytes: draft_bytes }),
                bytes,
                steer_bytes,
                steer: steered.is_some(),
                steers,
                commands: CommandFootprint {
                    command_pages: copies + fixed + whole + n.iter().map(|&i| shorter[i]).sum::<usize>() + verify.as_ref().map_or(0, |(fixed, views)| fixed + sum(m, views)) + if at.is_empty() { 0 } else { heads + at.iter().map(|&i| lone[i]).sum::<usize>() },
                    kernel_windows: windows,
                },
                wide: if dims.experts { crate::engine::direct_owner::wide_commands(lanes as usize) } else { 0 },
                drawn: drawn.clone(),
            })
            .collect())
    }

    /// The steps a load does without for want of command pages, and what serves in their place. `alone`: the
    /// page counts of the steps a lane alone has.
    fn left_out(&self, alone: &[u32]) -> Vec<String> {
        let counts = page_counts(self.max_ctx / KV_CHUNK);
        let gaps = |want: &[u32], has: &[u32], of: &str| -> Vec<String> {
            let mut from = 0;
            want.iter()
                .filter_map(|&pages| {
                    let first = std::mem::replace(&mut from, pages) * KV_CHUNK + 1;
                    let wider = has.iter().find(|&&h| h > pages)?;
                    (!has.contains(&pages)).then(|| format!("{of} over {pages} pages ({first} to {} positions take the longer step over {wider})", pages * KV_CHUNK))
                })
                .collect()
        };
        let own = alone_counts(&self.dims, &counts);
        let mut out = gaps(&counts, &self.views, "all lanes");
        if alone.is_empty() && !own.is_empty() {
            out.push("a lane alone (it takes the longer steps of all lanes)".into());
        }
        out.extend(gaps(own, alone, "a lane alone"));
        out
    }

    /// What the load that holds them bills for their programs.
    pub(super) fn bill(&self) -> super::commands::LaneBill {
        super::commands::LaneBill { commands: self.commands, steers: self.steers }
    }

    /// HBM of what the lanes have for the drafts of all of them (0: they have none).
    pub(super) fn draft_bytes(&self) -> u64 {
        self.drafts.as_ref().map_or(0, |d| d.bytes)
    }

    /// Whether a lane that is the only one with output has steps of its own, or may get some.
    fn lone(&self) -> bool {
        !(self.alone.is_empty() && self.more.is_empty() && self.turns.is_empty())
    }

    /// Whether each lane verifies its drafts in a step of its own, and all share whole ones.
    pub(super) fn takes_turns(&self) -> bool {
        !self.turns.is_empty()
    }

    /// The most rows a lane has in a step.
    fn widest(&self) -> u32 {
        if self.drafts.is_some() { EACH } else { 1 }
    }

    pub(super) fn total(&self) -> u64 {
        self.bytes.iter().sum::<u64>() + self.steer_bytes + self.draft_bytes()
    }

    /// The buffers of the lanes in `hbm`, beside the load `one` in `slab`.
    fn placed(&self, hbm: Span, one: &Layout, slab: Span, places: Span) -> Result<Q3BatchLayout> {
        let ends = self.drafts.as_ref().map(|d| &d.ends);
        Q3BatchLayout::build(&self.dims, hbm.address(), hbm.bytes(), self.lanes, self.max_ctx, self.tables, self.keep, self.tapped, ends, one, slab, places)
    }

    /// Loads the kernels of the lanes' steps beside the load's own.
    /// `draft`: the step of the load that holds its drafter. The programs lowered for them have the
    /// addresses of the plan and never run.
    pub(super) fn kernels(&self, lib: &mut Library, dir: &Path, draft: Option<&GraphBuilder>, one: &Layout) -> Result<Loaded> {
        if self.dims.fp8 {
            for width in casts(&self.dims, &[self.lanes, if self.alone.is_empty() { self.lanes } else { 1 }])? {
                lib.cast(width)?;
            }
        }
        let mut words = Taken::default();
        let mut step = |lib: &mut Library, layout: &Q3BatchLayout, views: &[u32], steer: bool| -> Result<Slots> {
            let slots = load_kernels(&mut lib.texts, &self.dims, layout.lanes, (layout.each, self.drafts.is_some()), steer, dir)?;
            // (a program has words of its own kind of descriptors)
            for (&pages, parity) in views.iter().flat_map(|pages| [(pages, 0), (pages, 1)]).filter(|_| self.dims.experts) {
                let kernels = &mut Loads(lib, dir, &mut words);
                if layout.dims.whole {
                    step_calls(layout, kernels, parity, &slots, pages)?;
                } else {
                    (0..self.dims.layers()).try_for_each(|l| layer_calls(layout, kernels, l, parity, &slots, pages).map(drop))?;
                }
            }
            // (a load that routes experts has read those of every layer just now)
            for l in self.dims.full.iter().position(|full| *full).into_iter().chain(self.tapped.queries).filter(|_| !self.dims.experts) {
                for &pages in views {
                    layer_calls(layout, &mut Reads(&mut lib.texts, dir), l, 0, &slots, pages)?;
                }
            }
            Ok(slots)
        };
        let plain = step(lib, &self.drawn, &self.views, self.steer)?;
        let mut alone = [plain; 2];
        for lane in 0..if self.lone() { self.lanes as usize } else { 0 } {
            for (of, slots) in self.drawn.forms().zip(&mut alone) {
                let own = if of.each == 1 { &self.alone } else { &self.turns }.iter();
                let views: Vec<u32> = own.chain(self.more.iter().filter(|x| x[0] == of.each).map(|x| &x[1])).copied().collect();
                *slots = step(lib, &of.alone(lane)?, &views, self.steer)?;
            }
        }
        let (Some(of), Some(d)) = (&self.drafts, &self.drawn.drafting) else { return Ok(Loaded { plain, wide: None, alone, words }) };
        let wide = self.drawn.rounds().then(|| step(lib, &d.wide, &of.views, self.steer)).transpose()?;
        let slab = Arena::hbm(PLAN_BASE, one.bytes)?.backing();
        drafts::lower(draft.ok_or("lanes without the graph of their drafter")?, one, slab, &d.wide, &d.seats, &of.ends.taps, 0, lib, dir)?;
        Ok(Loaded { plain, wide, alone, words })
    }
}

/// The page counts of `counts` over which a lane alone has steps of its own. (One or two pages more in
/// view take less time than a program of their own is worth.)
fn alone_counts<'a>(d: &Dims, counts: &'a [u32]) -> &'a [u32] {
    let first = counts.iter().position(|&pages| pages >= ALONE_FROM).unwrap_or(counts.len().saturating_sub(1));
    &counts[if d.whole { first } else { counts.len() }..]
}

/// The rows and page counts of those steps for lanes over `counts` pages, in the order to prepare them: first
/// both over the whole context, which every position can take, then both over the counts that save the most.
// TODO(proof #1217): the first two are over the whole context, and none is listed twice.
fn drafted_alone(counts: &[u32]) -> Vec<[u32; 2]> {
    let all = counts.last().copied().unwrap_or(1);
    let own: Vec<u32> = counts.iter().copied().filter(|&n| n >= ALONE_FROM && n < all).chain([all]).collect();
    crate::engine::direct_spare::saving_order(&own).into_iter().flat_map(|n| [[EACH, n], [1, n]]).collect()
}

/// The steps of a lane alone that wait for command pages: those of `own` that are not `built` (none are:
/// the lanes have none), and then those over three quarters of each count, the longest first.
fn more_alone(own: &[u32], built: &[usize]) -> Vec<u32> {
    let left = own.iter().enumerate().filter(|(i, _)| !built.contains(i)).map(|(_, &pages)| pages);
    let between = own.windows(2).map(|w| w[1] / 4 * 3).filter(|pages| pages.is_multiple_of(4) && !own.contains(pages));
    if built.is_empty() { vec![] } else { left.chain(between.rev()).collect() }
}

/// The step of the load's graphs that holds the drafter behind [`EACH`] rows.
pub(super) fn drafting_step(gs: &[(u32, GraphBuilder)]) -> Result<&GraphBuilder> {
    Ok(&gs.iter().find(|(t, _)| *t == EACH).ok_or("a drafter without a step of its rows")?.1)
}

/// The vector widths of the casts of FP8 steps of these numbers of lanes.
fn casts(d: &Dims, lanes: &[u32]) -> Result<std::collections::BTreeSet<u32>> {
    let widths = [d.hidden, d.core()].into_iter().chain(d.experts.then_some(d.inter));
    widths.flat_map(|k| lanes.iter().map(move |&n| Ok(CastShape::of(n, k)?.lanes))).collect()
}

/// The command pages a program of the lanes is billed for: four, and one for every four of its calls.
/// The SDK takes 0.6 to 1.0 of them (`the_programs_of_the_lanes_bind_and_fit_their_bill`). Those
/// of a program with routed products follow those, their descriptors and the tiles of the others: the SDK takes 0.7 to 1.0
/// of them (`the_sdk_takes_the_steps_of_routed_lanes`). A load whose programs take more than
/// is billed fails with the pages it lacked.
// TODO(proof #1217): no program takes more pages than its bill.
fn command_pages(p: &Section) -> usize {
    // A layer has one routed product. In steps of a few rows its launches have a box for every core, which takes
    // more pages. With FP8 weights, whose layers all convert rows, the bill had room for them.
    // TODO(proof #1217): no program of BF16 layers with routed products converts rows.
    let a_layer = if p.converts() { 17 } else { 19 };
    match p.routed() as usize {
        0 => 4 + p.len().div_ceil(4),
        routed => 4 + (a_layer * p.routed_products()).div_ceil(10) + (3 * p.tiles() as usize).div_ceil(8) + routed.div_ceil(11),
    }
}

fn tiles(op: &Operation) -> usize {
    match op {
        Operation::Gemm(g) => g.tile_count() as usize,
        Operation::Fp32(g) => g.tile_count() as usize,
        _ => 1,
    }
}

/// The programs of one kind of step: of all lanes, or of one alone.
struct Steps {
    /// Those of the steps, but for a readout of its own.
    parts: Vec<Compiled>,
    /// By the pages of every lane its attention has in view, ascending: the programs of a step, in order,
    /// for either bank of the recurrences.
    // TODO(proof #1217): the programs of a step hold the embedding and every layer once, in order.
    steps: Vec<(u32, [Vec<usize>; 2])>,
    /// The readout, unless [the steps hold it](scores_inside).
    readout: Option<Compiled>,
}

impl Steps {
    /// `slots`: where the kernels of steps of `layout` were loaded; `views`: the page counts.
    fn prepare(session: &mut DagSession, ready: &Ready<'_>, (slots, words): (&Slots, &Taken), layout: &Q3BatchLayout, views: &[u32]) -> Result<Self> {
        let d = &layout.dims;
        let kernels = &mut Staged(ready.texts.programs, words);
        let (mut parts, mut steps) = (Vec::<Compiled>::new(), Vec::with_capacity(views.len()));
        let mut build = |parts: &mut Vec<Compiled>, made: Result<Vec<Section>>, what: &dyn Fn() -> String| -> Result<Range<usize>> {
            direct_load::check_stop()?;
            let from = parts.len();
            let of = |made: Vec<Section>| made.iter().map(|p| p.build(session, ready)).collect::<Result<Vec<_>>>();
            parts.extend(made.and_then(of).map_err(|e| format!("{}: {e}", what()))?);
            Ok(from..parts.len())
        };
        if d.whole {
            // (the longest first, while there is the most room to prepare them in)
            for &pages in views.iter().rev() {
                let mut of = |parity: usize| -> Result<Vec<usize>> {
                    Ok(build(&mut parts, step_calls(layout, kernels, parity, slots, pages), &|| format!("step of {} lanes over {pages} pages, parity {parity}", layout.lanes))?.collect())
                };
                steps.push((pages, [of(0)?, of(1)?]));
            }
            steps.reverse();
        } else {
            let start = embedding(layout, kernels, slots).map(|p| vec![p]);
            build(&mut parts, start, &|| "lane embedding".into())?;
            let mut of = |l: usize, parity: usize, pages: u32| build(&mut parts, layer_calls(layout, kernels, l, parity, slots, pages), &|| format!("lane layer {l} parity {parity} over {pages} pages"));
            let mut layers = Vec::with_capacity(d.layers());
            for (l, full) in d.full.iter().enumerate() {
                layers.push(if *full { [0..0, 0..0] } else { [of(l, 0, 0)?, of(l, 1, 0)?] });
            }
            for &pages in views {
                let mut both = [vec![0], vec![0]];
                for (l, full) in d.full.iter().enumerate() {
                    let layer = if *full { let all = of(l, 0, pages)?; [all.clone(), all] } else { layers[l].clone() };
                    both.iter_mut().zip(layer).for_each(|(step, layer)| step.extend(layer));
                }
                steps.push((pages, both));
            }
        }
        let end = (!scores_inside(layout)).then(|| ending(layout, kernels, slots)).transpose()?;
        let readout = end.map(|end| end.build(session, ready)).transpose().map_err(|e| format!("lane readout: {e}"))?;
        Ok(Self { parts, steps, readout })
    }

    /// Adds the whole step over `pages`, or returns `false` without room for it and leaves all as it was.
    fn spare(&mut self, session: &mut DagSession, ready: &Ready<'_>, (slots, words): (&Slots, &Taken), layout: &Q3BatchLayout, pages: u32) -> Result<bool> {
        let kernels = &mut Staged(ready.texts.programs, words);
        let from = self.parts.len();
        let mut both = [vec![], vec![]];
        for (parity, step) in both.iter_mut().enumerate() {
            for p in step_calls(layout, kernels, parity, slots, pages)? {
                direct_load::check_stop()?;
                let Some(made) = p.spare(session, ready)? else {
                    release(session, self.parts.drain(from..).map(|c| c.program))?;
                    return Ok(false);
                };
                step.push(self.parts.len());
                self.parts.push(made);
            }
        }
        let at = self.steps.partition_point(|v| v.0 < pages);
        self.steps.insert(at, (pages, both));
        Ok(true)
    }

    /// Releases the step over `pages`, which was the last one [`Self::spare`] added.
    fn give_back(&mut self, session: &mut DagSession, pages: u32) -> Result<()> {
        let at = self.steps.iter().position(|v| v.0 == pages).ok_or("no such step")?;
        let (_, both) = self.steps.remove(at);
        let from = both.iter().flatten().copied().min().ok_or("an empty step")?;
        if self.steps.iter().flat_map(|(_, both)| both).flatten().any(|&part| part >= from) {
            return Err("a step in use was given back".into());
        }
        release(session, self.parts.drain(from..).map(|c| c.program))
    }

    /// Runs the step for lanes whose last rows are at `last` (lanes without output may be left out: what
    /// they write is read by nobody), with its logits if they are `wanted`.
    fn run(&self, s: &mut DagSession, parity: usize, last: &[i32], wanted: bool) -> Result<()> {
        let view = view_of(self.steps.iter().map(|v| v.0), last).ok_or("a lane past its context")?;
        let step = self.steps[view].1[parity].iter().map(|&at| &self.parts[at]);
        run(s, &step.chain(self.readout.as_ref().filter(|_| wanted)).collect::<Vec<_>>())
    }
}

/// Runs the programs of a step, one streamed behind the other. Those of an owner that routes experts say
/// which descriptors they completed.
fn run(s: &mut DagSession, programs: &[&Compiled]) -> Result<()> {
    let seq: Vec<_> = programs.iter().map(|p| &p.program).collect();
    let reports = run_reported(s, &seq, true, "Qwen3 lanes step")?;
    if s.has_compact_mme() {
        programs.iter().zip(&reports).try_for_each(|(p, report)| p.check(report))?;
    }
    Ok(())
}

/// The prepared lanes of a load.
pub(super) struct Lanes {
    hbm: ResidentBuffer,
    layout: Q3BatchLayout,
    steps: Steps,
    /// By rows (one, or [`EACH`]) and lane: its steps while no other has output (none, or none over its
    /// pages: it takes the shared ones).
    alone: [Vec<Steps>; 2],
    /// Of a load that drafts: the steps that verify the drafts of all lanes (none: they take turns), and the
    /// drafter.
    drafting: Option<(Option<Steps>, Drafts)>,
    stage: LaneStage,
    kept: Kept,
    /// What lists the rows of a step of one row a lane, and of one that verifies drafts.
    lister: Lister,
}

impl Lanes {
    /// Prepares the programs of `plan` beside the load `one` in `slab`. `slots`: what
    /// [`Plan::kernels`] loaded. `draft`: the step of the load that holds its drafter.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        plan: &Plan,
        session: &mut DagSession,
        ready: &Ready<'_>,
        loaded: &Loaded,
        draft: Option<&GraphBuilder>,
        one: &Layout,
        slab: Span,
        sram: Option<Span>,
        clear: &super::clear::Reset,
        kernels_dir: &Path,
    ) -> Result<Self> {
        let d = &plan.dims;
        let before = session.free_command_pages();
        let hbm = session.alloc_hbm_aligned(plan.total(), 4096)?;
        // A step reads the pages its longest lane fills, of the shorter ones too.
        // TODO(proof #1217): no program reads a byte of the lanes that neither this nor a step wrote.
        clear.zero(session, [hbm.span()])?;
        // (the SRAM of the prompts' tiles, which never run beside a step, or some of the steps' own)
        let need = places_bytes(one.attend(), plan.widest());
        let places = match sram.filter(|s| s.bytes() >= need) {
            // (lanes that route experts have theirs in HBM)
            _ if d.experts => hbm.span().subspan(0, need)?,
            Some(area) => area.subspan(0, need)?,
            None => session.alloc_sram_aligned(need, 128)?.span(),
        };
        let layout = plan.placed(hbm.span(), one, slab, places)?;
        let steps = Steps::prepare(session, ready, (&loaded.plain, &loaded.words), &layout, &plan.views)?;
        let mut alone = [vec![], vec![]];
        for ((of, slots), own) in layout.forms().zip(&loaded.alone).zip(&mut alone).filter(|_| plan.lone()) {
            let views = if of.each == 1 { &plan.alone } else { &plan.turns };
            for lane in 0..plan.lanes as usize {
                own.push(Steps::prepare(session, ready, (slots, &loaded.words), &of.alone(lane)?, views).map_err(|e| format!("lane {lane} alone: {e}"))?);
            }
        }
        let drafting = match (&plan.drafts, &layout.drafting, &loaded.wide, draft) {
            (Some(of), Some(d), wide, Some(g)) if wide.is_some() == layout.rounds() => {
                let steps = wide.as_ref().map(|slots| Steps::prepare(session, ready, (slots, &loaded.words), &d.wide, &of.views)).transpose().map_err(|e| format!("steps of {EACH} rows: {e}"))?;
                Some((steps, Drafts::prepare(g, one, d, &of.ends.taps, [slab, hbm.span()], session, ready, clear)?))
            }
            (None, None, None, _) => None,
            _ => return Err("lanes with a part of a drafter".into()),
        };
        let rows = [Some(&layout), layout.drafting.as_ref().map(|d| &d.wide)].into_iter().flatten().map(|l| (hbm, l.logits_out, l.lists_out));
        let lister = Lister::build(session, kernels_dir, d.vocab, &rows.collect::<Vec<_>>())?;
        let pages = before - session.free_command_pages();
        let own = hbm.span();
        let stage = LaneStage::prepare(session, plan.lanes as usize, (plan.keep.shelves as usize, 1), chunk_rows(one) as usize, |lane| layout.stage_pairs(one, slab, own, lane), &layout.kept_pairs(one, slab)?)?;
        let recurrence: u64 = layout.layers.iter().filter(|l| !l.is_full).map(|l| l.spare[0][0].bytes() + l.spare[1][0].bytes()).sum();
        let kept = Kept::of(super::reuse::kept_rows(one.tall()) as u64, plan.keep.slots, recurrence, stage.chunk_rows());
        eprintln!(
            "[q3-batch] {} lanes of {} positions beside the prompt programs: {:.2} GiB of K/V, {} kept prompt positions a lane ({:.2} GiB each), {} shelves of {} rows ({:.2} GiB), attention over {:?} pages (of a lane alone over {:?}), {} command pages of {} billed ({pages} of the steps, {} programs in one)",
            plan.lanes,
            plan.max_ctx,
            layout.kv_bytes as f64 / (1u64 << 30) as f64,
            kept.slots,
            kept.state as f64 / (1u64 << 30) as f64,
            layout.shelves[0],
            layout.shelves[1],
            layout.shelves[2] as f64 / (1u64 << 30) as f64,
            plan.views,
            plan.alone,
            before - session.free_command_pages(),
            plan.commands.command_pages,
            steps.steps[0].1[0].len() + 1,
        );
        if let Some(of) = &plan.drafts {
            let how = if plan.turns.is_empty() { format!("over {:?} pages", of.views) } else { "in steps of each lane's own".into() };
            eprintln!("[q3-batch] the lanes draft {} tokens each a step, verified {how}: {:.2} GiB for the drafter's rows and those steps", EACH - 1, of.bytes as f64 / (1u64 << 30) as f64);
        }
        Ok(Self { hbm, layout, steps, alone, drafting, stage, kept, lister })
    }

    /// Gives every lane more steps of its own in the command pages a load leaves once all else is prepared.
    /// Returns the pages they take, and says which steps the lanes have and do without.
    // TODO(proof #1217): a page count has its step on every lane or on none, and a load keeps
    // [`SPARE_PAGES`] beside them.
    pub(super) fn fill(&mut self, plan: &Plan, session: &mut DagSession, ready: &Ready<'_>, loaded: &Loaded) -> Result<usize> {
        let before = session.free_command_pages();
        for &[rows, pages] in &plan.more {
            let from = session.free_command_pages();
            let (of, form) = (self.layout.of_rows(rows)?, usize::from(rows > 1));
            let alone = &mut self.alone[form];
            let mut made = 0;
            for (lane, steps) in alone.iter_mut().enumerate() {
                if !steps.spare(session, ready, (&loaded.alone[form], &loaded.words), &of.alone(lane)?, pages)? {
                    break;
                }
                made = lane + 1;
            }
            if made < alone.len() || session.free_command_pages() < SPARE_PAGES {
                all(alone[..made].iter_mut().map(|steps| steps.give_back(session, pages)))?;
                if session.free_command_pages() != from {
                    return Err("a step without room kept command pages".into());
                }
            }
        }
        let taken = before - session.free_command_pages();
        let [has, drafted] = self.alone.each_ref().map(|own| own.first().map_or(vec![], |steps| steps.steps.iter().map(|v| v.0).collect::<Vec<u32>>()));
        if taken > 0 {
            eprintln!("[q3-batch] {taken} spare command pages hold more steps of a lane alone, now over {has:?} pages, {} left", session.free_command_pages());
        }
        if plan.drafts.is_some() && plan.lone() {
            eprintln!("[q3-batch] drafts of a lane alone are verified over {drafted:?} pages of its own (none: in the steps of all lanes)");
        }
        let missing = plan.left_out(&has);
        if !missing.is_empty() {
            eprintln!("[q3-batch] steps left out for want of command pages: {}", missing.join("; "));
        }
        Ok(taken)
    }

    /// Whether lane `lane` has a step of `rows` rows of its own with row `last` in view.
    fn has_alone(&self, rows: u32, lane: usize, last: i32) -> bool {
        let own = self.alone[usize::from(rows > 1)].get(lane);
        own.is_some_and(|own| view_of(own.steps.iter().map(|v| v.0), &[last]).is_some())
    }

    /// The rows of the step of its own that lane `lane` can take at `pos`: [`EACH`] if it `drafts`, else
    /// one, and what there is if not both are (`None`: neither).
    // TODO(proof #1217): every row of it is a position of the context.
    fn turn(&self, lane: usize, pos: usize, drafts: bool) -> Option<u32> {
        let has = |rows: u32| pos + rows as usize <= self.layout.max_ctx as usize && self.has_alone(rows, lane, (pos + rows as usize - 1) as i32);
        (if drafts { [EACH, 1] } else { [1, EACH] }).into_iter().find(|&rows| has(rows))
    }

    /// Starts the readers of `plan` beside the load `one` of `checkpoint`, before the first program.
    pub(super) fn readers(&self, plan: DirectPlan, one: (ResidentBuffer, &Layout), checkpoint: &Path, session: &mut DagSession, arcs: &VerifiedArcs) -> Place<LaneTaps> {
        let (model, d) = (plan.model().clone(), &self.layout.dims);
        let precision = if d.fp8 { "FP8" } else { "BF16" };
        let watched = if d.experts {
            Model::routed_with_peaks(
                checkpoint,
                precision,
                d.layers(),
                experts::BANK as usize,
                experts::ROUTES as usize,
                model.hidden_stride,
            )
        } else {
            Model::dense(checkpoint, precision, d.layers(), model.hidden_stride)
        };
        // (of a load that drafts these steps are made last: a kind it has no room for is never read)
        let alone: Vec<u32> = self.layout.forms().zip(&self.alone).filter(|(_, own)| !own.is_empty()).map(|(of, _)| of.each).collect();
        let rows = StepRows::of(self.hbm, &self.layout, one, &model, &alone)?;
        LaneTaps::bind(plan, &rows, watched, session, arcs)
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
    /// Which lanes had output in the last step, as the experts' lines say (`None`: not written yet).
    lined: Option<Vec<bool>>,
    /// The lanes the last readout made scores for, and those of them whose are not finite.
    read: Vec<usize>,
    unread: Vec<usize>,
    /// The lane whose pick is in the first place, after a step of its own.
    first: Option<usize>,
    /// Which planes the last step left its rows in.
    planes: StepPlanes,
    /// (`None`: the load takes text alone.)
    pictures: Option<Pictures>,
    /// The encoder of their images on the card (`None`: it is on the host).
    card: Option<&'r QwenVision>,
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
    /// Shared host-side committed-row reader for per-token steering readouts (`None` when `--steer` is off).
    host_rows: Option<crate::engine::insight::direct::host_rows::HostRows>,
    /// Per-token steering readout state (`None` when `--steer` is off).
    steer_readout: Option<crate::engine::direct_steer::SteerReadout>,
    /// The drafting of a load that drafts (`None`: it has no drafter).
    drafts: Option<LaneDrafts>,
}

/// How the lanes of a load draft, and what its drafter is to go on from.
struct LaneDrafts {
    method: &'static str,
    /// The draft counts the load verifies.
    widths: Vec<u64>,
    lanes: Vec<OwnDrafts>,
    /// The clock of the steps of several lanes, and of those of a lane alone; and which one runs.
    pace: [LanePace; 2],
    lone: bool,
    way: Way,
    /// The last step verified the drafts of all lanes.
    round: bool,
    /// The lane whose context rows the staging holds and its own do not yet.
    ring: Option<usize>,
    /// Whose rows those of each lane are.
    rings: direct_lane_drafts::Rings,
    /// The position of every lane in the last drafted step, and the milliseconds it took, until they are
    /// told with those of the drafts behind it.
    at: Vec<usize>,
    ms: Option<f64>,
    /// The lanes whose drafters run next.
    going: Vec<Go>,
}

/// One lane of [`LaneDrafts`].
#[derive(Default)]
struct OwnDrafts {
    of: direct_lane_drafts::Drafting,
    /// The drafts behind token `.1` at row `.0`.
    ready: Option<(usize, u32, Vec<u32>)>,
    /// The row of its last step that its recurrences go on behind.
    kept: u32,
    /// The end of its prompt and of its reply, which say what part of the vocabulary it is written in.
    prompt: Vec<u32>,
    reply: Vec<i32>,
}

impl OwnDrafts {
    fn wrote(&mut self, tokens: &[i32]) {
        self.reply.extend_from_slice(tokens);
        let over = self.reply.len().saturating_sub(32);
        self.reply.drain(..over);
    }
}

/// A line for each lane: the row of its last step that its recurrences go on behind. Behind the next step of
/// the lane, one of all lanes or of the `only` one, that is its first row.
// TODO(proof #1217): the row a lane kept is told to the next step of that lane, whichever lanes
// step before it.
fn kept_words(lanes: &mut [OwnDrafts], only: Option<usize>, words: &mut Vec<u8>) {
    for (lane, own) in lanes.iter_mut().enumerate() {
        direct_lane_drafts::line(words, own.kept);
        if only.is_none_or(|of| of == lane) {
            own.kept = 0;
        }
    }
}

impl LaneDrafts {
    fn new(method: &'static str, lanes: usize) -> Self {
        Self {
            method,
            widths: vec![u64::from(EACH) - 1],
            lanes: (0..lanes).map(|_| OwnDrafts::default()).collect(),
            pace: LanePace::pair(lanes),
            lone: false,
            way: Way::Step,
            round: false,
            ring: None,
            rings: direct_lane_drafts::Rings::new(lanes),
            at: vec![0; lanes],
            ms: None,
            going: vec![],
        }
    }

    /// Lane `lane`'s drafter goes on from `last` at row `pos` (`behind`: its row of the last step, if that
    /// was a drafted one), if it has room there.
    // TODO(proof #1217): every row of a block is a position of the load.
    fn goes(&self, lane: usize, last: u32, pos: usize, behind: Option<u32>, reach: usize, special: u32) -> Option<Go> {
        let own = &self.lanes[lane];
        (pos <= reach).then(|| Go {
            lane,
            context: behind.is_some(),
            row: behind.unwrap_or(0),
            last,
            pos: pos as u32,
            short: runtime::use_shortlist(&own.prompt, &own.reply, special) && runtime::use_shortlist(&[last], &[], special),
        })
    }
}

/// The open lanes of a load, as its worker and the batch command serve them.
pub(super) struct Server<'r, 'a> {
    engine: Engine<'r, 'a>,
    lanes: LaneLoop,
    ledger: [u64; 5],
}

impl<'r, 'a> Server<'r, 'a> {
    /// `runner`: the loaded target, its weights uploaded.
    pub(super) fn new(runner: &'r mut Runner<'a>, lanes: Lanes, load: &'r super::engine::Load, pictures: Option<Pictures>, card: Option<&'r QwenVision>, taps: Option<&'r mut LaneTaps>, ledger: [u64; 5]) -> Result<Self> {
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
            lined: None,
            read: vec![],
            unread: vec![],
            first: None,
            planes: StepPlanes::Shared(1),
            pictures,
            card,
            staged: None,
            taps,
            steer: None,
            host_rows: None,
            steer_readout: None,
            drafts: match (&lanes.drafting, load.proposals.drafter()) {
                (Some(_), Some(d)) => Some(LaneDrafts::new(d.method(), n as usize)),
                (None, _) => None,
                _ => return Err("lanes with drafts and no drafter".into()),
            },
            lanes,
        };
        engine.upload(engine.lanes.layout.zero_slot, &[0; 4])?;
        if let (Some(st), Some(plan_base)) = (engine.lanes.layout.steer, load.steer.as_ref()) {
            for zeros in [Some(st), engine.lanes.layout.drafting.as_ref().and_then(|d| d.wide.steer)].into_iter().flatten().map(|st| st.zeros).collect::<Vec<_>>() {
                engine.upload(zeros, &vec![0u8; zeros.bytes() as usize])?;
            }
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
            let tap_m = super::nic::described(model);
            let alone: Vec<u32> = engine
                .lanes
                .layout
                .forms()
                .zip(&engine.lanes.alone)
                .filter(|(_, own)| !own.is_empty())
                .map(|(of, _)| of.each)
                .collect();
            let rows = StepRows::of(
                engine.lanes.hbm,
                &engine.lanes.layout,
                (engine.runner.slab, engine.runner.layout),
                &tap_m,
                &alone,
            )?;
            engine.host_rows = crate::engine::insight::direct::host_rows::HostRows::bind_for_consumers(
                &rows,
                n as usize,
                tap_m.hidden * 2,
                tap_m.hidden_stride,
                None,
                Some(&rt.plan),
            )?;
            engine.steer_readout = Some(crate::engine::direct_steer::SteerReadout::new(&rt.plan, n as usize));
            engine.steer = Some((rt, crate::engine::direct_steer::LaneSteerState::new(n as usize)));
        }
        // An idle lane moves on whatever its state holds.
        for l in 0..engine.lanes.layout.layers.len() {
            for lane in 0..n as usize {
                let ly = &engine.lanes.layout.layers[l];
                let banks: Vec<Span> = ly.chunks.iter().chain([&ly.cs_bank[0]]).filter_map(|b| b.get(lane).copied()).collect();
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

    fn set_steer_dose_next(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next(lane, dose)?;
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.set_next(lane, mode, dose);
        }
        Ok(())
    }

    fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((_, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        st.set_next_start(lane, crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row })?;
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.set_next(lane, crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED, 0.0);
        }
        Ok(())
    }

    fn set_steer_dose_live(&mut self, lane: usize, dose: f32, mode: u8) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        let Some((rt, st)) = &mut self.engine.steer else {
            return Ok(());
        };
        let _ = rt.update_dose(self.engine.runner.s, lane, dose)?;
        // Always call `note_live_dose` even on 0 -> 0 (e.g. Auto -> Off mid-probe) so any active
        // Phase-1 auto probe is cancelled cleanly; taint only if the applied dose actually changed.
        if st.note_live_dose(lane, rt.current_dose(lane)) {
            self.lanes.steer_taint(lane);
            if let Some(d) = &mut self.engine.drafts {
                d.rings.mixes(lane);
            }
        }
        if let Some(ro) = self.engine.steer_readout.as_mut() {
            ro.note_live(lane, mode, rt.current_dose(lane));
        }
        Ok(())
    }

    fn idle(&mut self, stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        self.engine.check_steer_fault().map_err(|e| e.to_string())?;
        self.lanes.idle(&mut self.engine, stop).map_err(|e| e.to_string())
    }

    fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], host: HostRows<'_>) -> Stepped {
        self.engine.check_steer_fault()?;
        let runner = &mut *self.engine.runner;
        runner.counters.before_step(runner.s)?;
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
        self.lanes.layout.contents()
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
    // TODO(proof #1217): every row of the rotary tables the tile reads, its padding with it,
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

    /// Makes the rows `rows` of the lane's own rotary tables those its request has there. Nothing runs
    /// that reads them.
    // TODO(proof #1217): a lane's step reads a row of its own request alone: of its form, and
    // of its images from the first of them on.
    fn own_rows(&mut self, lane: usize, rows: Range<usize>) -> Result<()> {
        let Some(mut held) = self.tables.get_mut(lane).map(std::mem::take) else { return Ok(()) };
        let Reading { request, positions: form, .. } = self.reading[lane];
        let placed = self.pictures.as_ref().and_then(|p| p.placed[lane].as_ref());
        let first = placed.and_then(|v| v.layout.first_image_slot());
        let done = held.update_of(request, form, first, rows, |r| self.positions(lane, form, r).map_err(|e| e.to_string()));
        self.tables[lane] = held;
        done?;
        Ok(())
    }

    /// The context rows the last prompt tiles left in the staging go to their lane.
    // TODO(proof #1217): no lane's context rows are written over before they are its own.
    fn save_ring(&mut self) -> Result<()> {
        let Some(lane) = self.drafts.as_mut().and_then(|d| d.ring.take()) else { return Ok(()) };
        self.move_ring(lane, true)
    }

    /// Moves the context rows of lane `lane` out of the staging (`out`) or into it, in a load that drafts.
    fn move_ring(&mut self, lane: usize, out: bool) -> Result<()> {
        let Some((_, drafts)) = &self.lanes.drafting else { return Ok(()) };
        self.runner.lease.before_program()?;
        drafts.move_ring(self.runner.s, lane, out)
    }

    /// The words of the next step: the position of every lane, and the row its recurrences go on behind.
    /// `only`: the lane whose step it is, if not all take it.
    fn put_words(&mut self, at: &[i32], only: Option<usize>) -> Result<()> {
        let mut words = vec![];
        at.iter().for_each(|&row| direct_lane_drafts::line(&mut words, row as u32));
        if let Some(d) = &mut self.drafts {
            kept_words(&mut d.lanes, only, &mut words);
        }
        if words.len() as u64 != self.lanes.layout.words.bytes() {
            return Err("words of other lanes".into());
        }
        self.upload(self.lanes.layout.words, &words)
    }

    /// Says to the passes of experts which rows have output.
    // TODO(proof #1217): the lines on the card are those of the step that runs next, of its rows.
    fn line(&mut self, live: Vec<bool>) -> Result<()> {
        if let Some(to) = self.lanes.layout.lines.filter(|_| self.lined.as_ref() != Some(&live)) {
            self.lined = None;
            let words = experts::lines(&live);
            self.upload(to.subspan(0, words.len() as u64)?, &words)?;
            self.lined = Some(live);
        }
        Ok(())
    }

    /// The step of one lane over its own row; returns its milliseconds. The others have taken theirs, or are
    /// about to (`more`), or have no output and hold nothing a step carries on: a prompt that is being read has
    /// its rows and state in the staging or in the lane's spare bank.
    // TODO(proof #1217): no lane with output, or with a prompt that is read, loses a row or a
    // state to a step of another lane alone.
    fn step_alone(&mut self, lane: usize, token: u32, cursor: i32, need_logits: bool, more: bool) -> Result<f64> {
        if cursor > 0 {
            self.own_rows(lane, cursor as usize..cursor as usize + 1)?;
        }
        let from = Instant::now();
        self.upload(self.lanes.layout.tok_ids.subspan(0, 4)?, &token.to_le_bytes())?;
        if self.drafts.is_some() {
            // (with the row its recurrences go on behind)
            let at: Vec<i32> = (0..self.lanes.layout.lanes as usize).map(|l| if l == lane { cursor } else { 0 }).collect();
            self.put_words(&at, Some(lane))?;
        } else {
            self.upload(self.lanes.layout.cursors[lane], &cursor.to_le_bytes())?;
        }
        self.line(vec![true])?;
        self.lanes.alone[0][lane].run(self.runner.s, self.parity, &[cursor], need_logits)?;
        self.stepped(more);
        (self.read, self.first) = (vec![lane], Some(lane));
        self.planes = StepPlanes::Own { width: 1, odd: false };
        if let Some(d) = &mut self.drafts {
            d.round = false;
            d.lanes[lane].wrote(&[token as i32]);
        }
        let ms = from.elapsed().as_secs_f64() * 1e3;
        self.verify_steering(1, Some(lane))?;
        Ok(ms)
    }

    /// A step ran. The next one reads the bank it wrote, unless `more` lanes have yet to step from the one it
    /// read.
    // TODO(proof #1217): the bank changes once for every step of all lanes with output, so each
    // reads the state its own last step left.
    fn stepped(&mut self, more: bool) {
        self.parity ^= usize::from(!more);
    }

    /// Whether the steered rows of the last step, `each` a lane, are what the host computes, if asked: of all
    /// lanes, or of the one that stepped `alone`.
    fn verify_steering(&mut self, each: u32, alone: Option<usize>) -> Result<()> {
        if !self.steer.as_ref().is_some_and(|(_, st)| st.should_verify()) {
            return Ok(());
        }
        let Some(all) = self.lanes.layout.of_rows(each)?.steer else { return Ok(()) };
        let layout = alone.map_or(Ok(all), |lane| all.alone(lane))?;
        let raw = self.download(layout.pre_buf)?;
        let out = self.download(layout.post_buf)?;
        let hid = self.lanes.layout.dims.hidden as usize;
        let lanes = self.lanes.layout.lanes as usize;
        let (rt, st) = self.steer.as_mut().ok_or("no steering")?;
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        let doses: Vec<f32> = alone.map_or(0..lanes, |lane| lane..lane + 1).flat_map(|lane| vec![rt.current_dose(lane); each as usize]).collect();
        crate::engine::direct_steer::verify_rows_exact("q3-batch", &raw, &out, hid, dir, &doses)?;
        st.bump_verified();
        Ok(())
    }

    /// Whether a step that verifies the drafts of all lanes has room for lanes at `at`.
    // TODO(proof #1217): every row of such a step, also of a lane that waits, is a position of
    // the context.
    fn fits_round(&self, mut at: impl Iterator<Item = usize>) -> bool {
        self.lanes.drafting.is_some() && at.all(|pos| pos + EACH as usize <= self.lanes.layout.max_ctx as usize)
    }

    /// The last row a drafter may start its block at.
    fn draft_reach(&self) -> usize {
        (self.lanes.layout.max_ctx as usize).saturating_sub(self.runner.layout.geom.draft_rows.max(EACH) as usize)
    }

    /// Runs the drafter of every lane of `going`.
    fn draft(&mut self, going: &[Go]) -> Result<()> {
        if going.is_empty() {
            return Ok(());
        }
        let (Some((_, drafts)), Some(d)) = (&self.lanes.drafting, &mut self.drafts) else { return Err("this load drafts nothing".into()) };
        self.runner.lease.before_program()?;
        for go in going {
            if go.context {
                // (all rows of the step it goes on behind, the first of them `row` in front of its last)
                d.rings.wrote(go.lane, (go.pos - 1 - go.row + EACH) as usize);
            }
            if d.rings.cleans(go.lane) {
                drafts.clear_ring(self.runner.s, go.lane)?;
            }
        }
        let out = drafts.run(self.runner.s, self.lanes.hbm, going, self.lanes.layout.dims.vocab)?;
        for (go, ids) in going.iter().zip(out) {
            d.lanes[go.lane].ready = Some((go.pos as usize, go.last, ids));
        }
        Ok(())
    }

    /// One step that verifies the drafts of every lane that asks. One that waits writes its rows from
    /// `parked` on. `more`: the one that asks takes a step of its own, and other lanes theirs behind it.
    fn verify_all(&mut self, asks: &[Ask<'_>], parked: &[u32], more: bool) -> Result<Vec<Verified>> {
        self.check_steer_fault()?;
        // TODO(proof #1217): what was unreadable in an earlier step says nothing of the rows of this one.
        self.unread.clear();
        // (a row whose pick is token 0 is read before that token is used, in `pick_alone`)
        let (from, each) = (Instant::now(), EACH as usize);
        let (reach, special) = (self.draft_reach(), self.runner.first_special);
        let d = self.drafts.as_ref().ok_or("lanes without a drafter")?;
        let wants = |ask: &&Ask<'_>| d.lanes[ask.lane].of.shared(ask.left).is_some();
        let has = |ask: &&Ask<'_>| d.lanes[ask.lane].ready.as_ref().is_some_and(|r| (r.0, r.1 as i32) == (ask.pos, ask.last));
        let first: Vec<Go> = asks.iter().filter(|a| wants(a) && !has(a)).filter_map(|a| d.goes(a.lane, a.last as u32, a.pos, None, reach, special)).collect();
        self.draft(&first)?;
        let mut at: Vec<i32> = parked.iter().map(|&row| row as i32).collect();
        let mut ids = vec![0u32; at.len() * each];
        let mut ends = vec![];
        let mut inputs = vec![];
        let d = self.drafts.as_mut().ok_or("lanes without a drafter")?;
        for ask in asks {
            let own = &mut d.lanes[ask.lane];
            let ready = own.ready.take().filter(|r| (r.0, r.1 as i32) == (ask.pos, ask.last));
            let k = own.of.shared(ask.left).filter(|_| ready.is_some()).unwrap_or(0) as usize;
            let mut input = vec![u32::try_from(ask.last)?];
            input.extend(ready.iter().flat_map(|r| &r.2).take(k));
            let rows = &mut ids[ask.lane * each..][..each];
            rows.fill(input[0]);
            rows[..input.len()].copy_from_slice(&input);
            at[ask.lane] = i32::try_from(ask.pos)?;
            ends.push(at[ask.lane] + EACH as i32 - 1);
            d.rings.steps(ask.lane, ask.pos, ask.last);
            let input: Vec<i32> = input.into_iter().map(|t| t as i32).collect();
            ask.preview(&input)?;
            inputs.push(input);
        }
        for ask in asks {
            self.own_rows(ask.lane, ask.pos..ask.pos + each)?;
        }
        // The only lane with output takes its own step, with its tokens and picks in the first rows.
        // TODO(proof #1217): the tokens and picks of a lane are those of the step that ran.
        let alone = match asks { [a] => Some(a.lane).filter(|&lane| self.lanes.has_alone(EACH, lane, ends[0])), _ => None };
        // (the rows of a lane that waits are read no more)
        self.line(if alone.is_some() { vec![true; each] } else { (0..at.len() * each).map(|row| asks.iter().any(|a| a.lane == row / each)).collect() })?;
        self.runner.lease.before_program()?;
        let ids = alone.map_or(&ids[..], |lane| &ids[lane * each..][..each]);
        let raw: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        let wide = self.lanes.layout.of_rows(EACH)?;
        let (tok_ids, argmax) = (wide.tok_ids.subspan(0, raw.len() as u64)?, wide.argmax_out);
        self.upload(tok_ids, &raw)?;
        self.put_words(&at, alone)?;
        let steps = match alone {
            Some(lane) => Some(&self.lanes.alone[1][lane]),
            None => self.lanes.drafting.as_ref().filter(|_| !more).and_then(|d| d.0.as_ref()),
        };
        steps.ok_or("lanes without a drafted step")?.run(self.runner.s, self.parity, &ends, true)?;
        self.stepped(more);
        self.planes = if alone.is_some() { StepPlanes::Own { width: EACH, odd: false } } else { StepPlanes::Shared(EACH) };
        self.verify_steering(EACH, alone)?;
        let raw = self.download(argmax)?;
        let picks: Vec<i32> = raw.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        let ms = from.elapsed().as_secs_f64() * 1e3;
        let d = self.drafts.as_mut().ok_or("lanes without a drafter")?;
        // (in turns a lane's own clock counts it)
        (d.round, d.ms) = (true, (d.way != Way::Own).then_some(ms));
        d.at = at.iter().map(|&row| row as usize).collect();
        Ok(asks.iter().zip(inputs).map(|(ask, input)| {
            d.lanes[ask.lane].of.stepped(input.len() as u32 - 1, ms);
            Verified { greedy: picks[if alone.is_some() { 0 } else { ask.lane * each }..][..input.len()].to_vec(), input }
        }).collect())
    }

    /// The step of its own that the first of `asks` takes, when the lanes take turns: one that verifies its
    /// drafts, or one of its last row. The others ask again, each behind the one before it.
    fn verify_turn(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        let (ask, more) = (asks.first().ok_or("a turn of no lane")?, asks.len() > 1);
        let d = self.drafts.as_mut().ok_or("lanes without a drafter")?;
        if self.lanes.turn(ask.lane, ask.pos, d.lanes[ask.lane].of.drafts()).ok_or("a lane without a step of its own")? > 1 {
            return self.verify_all(&asks[..1], parked, more);
        }
        d.rings.steps(ask.lane, ask.pos, ask.last);
        let ms = self.step_alone(ask.lane, u32::try_from(ask.last)?, i32::try_from(ask.pos)?, true, more)?;
        let picks = self.argmax_batch()?;
        if let Some(d) = &mut self.drafts {
            d.pace[usize::from(d.lone)].took(ask.lane, Some(ms), 1);
        }
        Ok(vec![Verified { input: vec![ask.last], greedy: vec![picks[ask.lane] as i32] }])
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

    fn method_of(&self, params: &GenParams) -> &'static str {
        let drafted = self.drafts.as_ref().filter(|d| request_widths(&d.widths, params).is_ok_and(|w| !w.is_empty()));
        drafted.map_or(self.method(), |d| d.method)
    }

    fn drafts(&self) -> bool {
        self.drafts.is_some()
    }

    fn apart(&mut self, at: &[(usize, usize)]) -> bool {
        let fits = self.fits_round(at.iter().map(|x| x.1));
        let lone = matches!(at, [(lane, pos)] if self.lanes.has_alone(EACH, *lane, (pos + EACH as usize - 1) as i32));
        let Some(d) = &mut self.drafts else { return false };
        // (steps of a lane alone are timed apart from those of all lanes, and run where these would)
        let drafts = at.iter().any(|x| d.lanes[x.0].of.drafts());
        let round = fits && drafts && (lone || self.lanes.layout.rounds());
        let own = drafts && at.len() > 1 && at.iter().all(|&(lane, pos)| self.lanes.turn(lane, pos, d.lanes[lane].of.drafts()).is_some());
        d.lone = lone;
        LanePace::share(&mut d.pace);
        d.way = d.pace[usize::from(lone)].way(at.iter().map(|x| x.0), own, round);
        d.way != Way::Step
    }

    fn verify(&mut self, asks: &[Ask<'_>], parked: &[u32]) -> Result<Vec<Verified>> {
        let lanes = self.lanes();
        if parked.len() != lanes || asks.iter().any(|a| a.lane >= lanes) {
            return Err("a verify step of other lanes".into());
        }
        self.lanes.lister.stale();
        if self.drafts.as_ref().is_some_and(|d| d.way == Way::Own) {
            return self.verify_turn(asks, parked);
        }
        // (a lane that waits near the end of its context leaves the others no room for a drafted step)
        let waits = (0..lanes).filter(|lane| asks.iter().all(|a| a.lane != *lane)).map(|lane| parked[lane] as usize);
        if self.fits_round(asks.iter().map(|a| a.pos).chain(waits)) {
            return self.verify_all(asks, parked, false);
        }
        let (mut ids, mut cursors) = (vec![0; lanes], vec![-1; lanes]);
        for ask in asks {
            (ids[ask.lane], cursors[ask.lane]) = (u32::try_from(ask.last)?, i32::try_from(ask.pos)?);
        }
        self.step_parked(&ids, &cursors, parked, true)?;
        let picks = self.argmax_batch()?;
        Ok(asks.iter().map(|ask| Verified { input: vec![ask.last], greedy: vec![picks[ask.lane] as i32] }).collect())
    }

    fn verified_row(&mut self, lane: usize, row: usize) -> Result<Vec<u8>> {
        let each = if self.drafts.as_ref().is_some_and(|d| d.round) { EACH } else { 1 };
        if lane >= self.lanes() || row >= each as usize {
            return Err("a row of another lane".into());
        }
        let bytes = u64::from(self.lanes.layout.dims.vocab) * 2;
        let of = self.lanes.layout.of_rows(each)?.logits_out.subspan((lane as u64 * u64::from(each) + row as u64) * bytes, bytes)?;
        self.download(of)
    }

    fn verified_list(&mut self, lane: usize, row: usize) -> Result<Option<Vec<u8>>> {
        let round = self.drafts.as_ref().is_some_and(|d| d.round);
        let each = if round { EACH } else { 1 };
        if lane >= self.lanes() || row >= each as usize {
            return Err("a list of another lane".into());
        }
        let each = each as usize;
        self.lanes.lister.row(self.runner.s, self.runner.lease, usize::from(round), lane * each + row, each).map(Some)
    }

    // TODO(proof #1217): a lane's recurrences and its drafter go on behind the row of the step that
    // chose its last token.
    fn verify_done(&mut self, lane: usize, picked: &[i32], left: usize, _params: &GenParams) -> Result<()> {
        let (reach, special) = (self.draft_reach(), self.runner.first_special);
        let d = self.drafts.as_mut().ok_or("this load drafts nothing")?;
        if !d.round {
            return Ok(());
        }
        let (own, turn) = (&mut d.lanes[lane], d.way == Way::Own);
        let accepted = u32::try_from(picked.len().checked_sub(1).ok_or("a step without a token")?)?;
        own.kept = accepted;
        own.wrote(picked);
        d.rings.chose(lane, picked);
        if own.of.shared(left).is_some() {
            let (last, pos) = (*picked.last().ok_or("a step without a token")?, d.at[lane] + picked.len());
            let go = d.goes(lane, u32::try_from(last)?, pos, Some(accepted), reach, special);
            d.going.extend(go);
        }
        if turn {
            // (what a turn takes includes the drafts of the next one)
            let (from, going) = (Instant::now(), std::mem::take(&mut d.going));
            self.draft(&going)?;
            let d = self.drafts.as_mut().ok_or("this load drafts nothing")?;
            d.lanes[lane].of.took(from.elapsed().as_secs_f64() * 1e3);
        }
        let d = self.drafts.as_mut().ok_or("this load drafts nothing")?;
        d.lanes[lane].of.done(lane, picked.len(), !turn, &mut d.pace[usize::from(d.lone)])?;
        // (what a request's drafts bring is the same alone and among others)
        d.pace[usize::from(!d.lone)].took(lane, None, picked.len());
        Ok(())
    }

    fn round_done(&mut self) -> Result<()> {
        let from = Instant::now();
        let Some(d) = &mut self.drafts else { return Ok(()) };
        let going = std::mem::take(&mut d.going);
        self.draft(&going)?;
        if let Some((d, ms)) = self.drafts.as_mut().and_then(|d| d.ms.take().map(|ms| (d, ms))) {
            d.pace[usize::from(d.lone)].round(ms + from.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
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
    // TODO(proof #1217): pictures are validated before taking the steering dose so a
    // refused request leaves neither dose, mark nor queued next dose behind.
    fn lane_starts(&mut self, lane: usize, request: &mut Lane<u32>) -> Result<()> {
        self.check_steer_fault()?;
        let prompt = request.prompt.len() as u64;
        let (form, ctx) = self.rope.choose(prompt, request.params.max_new, self.lanes.layout.max_ctx.into());
        let budget = crate::core::budget::SequenceBudget::admit(prompt, Some(request.params.max_new), ctx);
        request.params.max_new = budget.map_or(ctx.saturating_sub(prompt).min(request.params.max_new), |b| b.max_new()).max(1);
        if let Some(d) = &mut self.drafts {
            // (drafts take the draws of a reply without them)
            (request.params.coupled, request.params.draft_trunc) = (true, true);
            let widths = match request_widths(&d.widths, &request.params) {
                Ok(widths) => widths,
                Err(e) => {
                    if let Some((_, st)) = &mut self.steer {
                        st.clear_pending(lane);
                    }
                    if let Some(ro) = self.steer_readout.as_mut() {
                        ro.end(lane);
                    }
                    return Err(Refused(e).into());
                }
            };
            let tail = request.prompt.len().saturating_sub(96);
            d.lanes[lane] = OwnDrafts { of: direct_lane_drafts::Drafting::of(&widths), prompt: request.prompt[tail..].to_vec(), ..OwnDrafts::default() };
            d.pace.iter_mut().for_each(|p| p.begins(lane, &widths));
            // (nor does it get drafts made for the request before it)
            d.going.retain(|go| go.lane != lane);
            d.rings.begins(lane, request.prompt.iter().map(|&t| t as i32));
        }
        self.requests += 1;
        self.reading[lane] = Reading { positions: form, request: self.requests, ..Reading::default() };
        if let Some(p) = &mut self.pictures {
            let limits = [self.lanes.layout.dims.vocab.into(), self.lanes.layout.max_ctx.into()];
            if let Err(e) = p.begin(lane, &request.prompt, limits) {
                if let Some((_, st)) = &mut self.steer {
                    st.clear_pending(lane);
                }
                if let Some(ro) = self.steer_readout.as_mut() {
                    ro.end(lane);
                }
                return Err(Refused(e.to_string()).into());
            }
        }
        if let Some((rt, st)) = &mut self.steer {
            let has_media = self.pictures.as_ref().is_some_and(|p| p.placed[lane].is_some());
            match st.take_next_start(lane) {
                crate::engine::direct_steer::SteerStart::Fixed(dose) => {
                    // TODO(proof #1217): a failed H2D dose upload is a fatal device fault, never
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
        p.encode(lane, from..from + TURN, &mut *self.runner.s, self.runner.lease, self.card, None)
    }

    fn waits(&mut self, lane: usize, up_to: Duration) -> bool {
        self.pictures.as_mut().is_some_and(|p| p.images.inputs.waits(lane, up_to))
    }

    /// Reads the tile one lane would read next.
    // TODO(proof #1217): a state leaves the staging, and comes there, in its own half only.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
        self.check_steer_fault()?;
        self.runner.lease.before_program()?;
        if let Some((rt, _)) = &self.steer {
            self.runner.prepare_steer_prefill(rt.current_dose(lane))?;
        }
        let at = self.reading[lane];
        let moved = self.staged != Some(lane);
        if moved {
            self.runner.settle(false)?;
            self.save_ring()?;
        }
        let fresh = self.lanes.stage.stage(self.runner.s, lane, base, parked(at.odd, base))?;
        if fresh {
            self.runner.reset()?;
        } else if moved {
            self.move_ring(lane, false)?;
        }
        self.staged = Some(lane);
        if let Some(d) = &mut self.drafts {
            d.ring = Some(lane);
        }
        // (the runner has the lane's images while it reads)
        self.runner.images = self.pictures.as_mut().and_then(|p| p.placed[lane].take());
        let read = self.read_turn(at, prompt, base, stride);
        let images = self.runner.images.take();
        if let Some(p) = &mut self.pictures {
            p.placed[lane] = images;
        }
        let read = read?;
        self.lanes.stage.read(lane, read.end, parked(read.odd, read.end))?;
        if let Some(d) = &mut self.drafts {
            d.rings.reads(lane, base, read.filled);
        }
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
        self.runner.settle(false)?;
        self.save_ring()?;
        self.runner.lease.before_program()?;
        self.lanes.stage.resume(self.runner.s, lane, from, rows, slot, 0)?;
        let marks = self.marks(lane);
        if let (Some(d), Some((_, drafts))) = (&mut self.drafts, &self.lanes.drafting) {
            // (without its own context its first drafts are the worse for it, and no token)
            let from = if d.rings.takes(lane, from, rows, &marks) { from } else { drafts.clear_ring(self.runner.s, lane)?; lane };
            d.ring = Some(lane);
            self.move_ring(from, false)?;
        }
        self.staged = Some(lane);
        self.views.cached(self.runner.live, lane, rows);
        Ok(())
    }

    fn shelves(&self) -> Shelves {
        let Lanes { layout, stage, .. } = &self.lanes;
        let caches = layout.dims.full.iter().filter(|f| **f).count() as u64;
        let row = layout.attend.key_row() + layout.attend.value_row();
        Shelves { count: stage.places() - layout.lanes as usize, rows: layout.shelves[1], row_bytes: row * caches }
    }

    fn park(&mut self, lane: usize, shelf: usize, rows: usize, state: Option<[usize; 2]>) -> Result<()> {
        self.runner.settle(false)?;
        self.runner.lease.before_program()?;
        self.lanes.stage.park(self.runner.s, lane, shelf, rows, state)?;
        // (the staging holds no lane's rows now)
        self.staged = None;
        Ok(())
    }

    fn state_is_whole(&self, lane: usize) -> bool {
        self.reading[lane].whole
    }

    fn keep(&mut self, slot: usize) -> Result<()> {
        self.check_steer_fault()?;
        self.runner.settle(false)?;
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
        self.runner.settle(false)?;
        self.save_ring()?;
        self.runner.lease.before_program()?;
        let Reading { odd, row, .. } = self.reading[lane];
        self.lanes.stage.done(self.runner.s, lane, rows, landing(parked(odd, rows), self.parity))?;
        let bytes = self.runner.layout.hidden_row();
        let last = self.runner.s.download_range(self.runner.slab, row, bytes)?;
        let to = self.lanes.layout.last().subspan(lane as u64 * bytes, bytes)?;
        self.upload(to, &last)?;
        let marks = self.marks(lane);
        if let Some(d) = &mut self.drafts {
            d.rings.read(lane, rows, marks);
        }
        (self.read, self.first) = (vec![lane], None);
        run(self.runner.s, &[self.lanes.steps.readout.as_ref().ok_or("the lanes' steps hold their readout")?])
    }

    fn prompt_dropped(&mut self, lane: usize) {
        self.lanes.stage.dropped(lane);
        if let Some(d) = self.drafts.as_mut().filter(|d| d.ring == Some(lane)) {
            d.ring = None;
        }
    }

    /// A lane without output writes row 0, which keeps the pages in view few: the staging puts that
    /// row back when it takes the lane's rows.
    // TODO(proof #1217): the row a lane without output writes is read by nobody before it
    // is put back.
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()> {
        self.check_steer_fault()?;
        let b = self.lanes.layout.lanes as usize;
        if [tok_ids.len(), cursors.len(), parked.len()] != [b; 3] {
            return Err("a step of other lanes".into());
        }
        if let Some(d) = &mut self.drafts {
            for (lane, &row) in cursors.iter().enumerate().filter(|(_, row)| **row >= 0) {
                d.rings.steps(lane, row as usize, tok_ids[lane] as i32);
            }
        }
        if let Some(lane) = only(cursors).filter(|&lane| self.lanes.has_alone(1, lane, cursors[lane])) {
            let ms = self.step_alone(lane, tok_ids[lane], cursors[lane], need_logits, false)?;
            if let Some(d) = &mut self.drafts {
                d.pace[usize::from(d.lone)].shared(ms);
            }
            return Ok(());
        }
        let at: Vec<i32> = cursors.iter().map(|&row| row.max(0)).collect();
        for (lane, &row) in at.iter().enumerate().filter(|(_, row)| **row > 0) {
            self.own_rows(lane, row as usize..row as usize + 1)?;
        }
        let from = Instant::now();
        let ids: Vec<u8> = tok_ids.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.upload(self.lanes.layout.tok_ids, &ids)?;
        self.put_words(&at, None)?;
        // TODO(proof #1217): a lane without output takes the routes of one with some, and every
        // other lane its own.
        self.line(cursors.iter().map(|&row| row >= 0).collect())?;
        let s = &mut *self.runner.s;
        self.lanes.steps.run(s, self.parity, &at, need_logits)?;
        self.parity ^= 1;
        (self.read, self.first) = ((0..b).filter(|&lane| cursors[lane] >= 0).collect(), None);
        self.planes = StepPlanes::Shared(1);
        if let Some(d) = &mut self.drafts {
            d.round = false;
            d.pace[usize::from(d.lone)].shared(from.elapsed().as_secs_f64() * 1e3);
            for (lane, _) in cursors.iter().enumerate().filter(|x| *x.1 >= 0) {
                d.lanes[lane].wrote(&[tok_ids[lane] as i32]);
            }
        }
        self.verify_steering(1, None)
    }

    fn tell(&mut self, event: LaneEvent<'_>) {
        if let Some(taps) = &mut self.taps {
            taps.told(self.runner.s, event, self.planes);
        }
        if let (Some(ro), Some(rows), Some((_, st))) = (
            self.steer_readout.as_mut(),
            self.host_rows.as_mut(),
            self.steer.as_ref(),
        ) {
            ro.told(self.runner.s, rows, event, self.planes, st.active_doses());
        }
    }

    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        let raw = self.download(self.lanes.layout.argmax_out)?;
        let mut picks: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        if let Some(lane) = self.first {
            picks[lane] = picks[0];
        }
        // (the kernel returns token 0 when any score in the row is non-finite)
        self.unread.clear();
        for lane in std::mem::take(&mut self.read).into_iter().filter(|&lane| picks[lane] == 0) {
            let row = self.lanes.layout.logits_out;
            let each = row.bytes() / picks.len() as u64;
            if !crate::logit_row::finite_bytes(&self.download(row.subspan(lane as u64 * each, each)?)?) {
                self.unread.push(lane);
            }
        }
        Ok(picks)
    }

    fn unread(&self, lane: usize, _row: usize) -> bool {
        self.unread.contains(&lane)
    }

    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        self.lanes.lister.all(self.runner.s, self.runner.lease, 0).map(Some)
    }

    fn logit_rows(&mut self) -> Result<Vec<u8>> {
        self.download(self.lanes.layout.logits_out)
    }

    fn progress(&mut self) -> LaneProgress<'_> {
        (&mut self.views, self.runner.live)
    }

    fn lane_retired(&mut self, lane: usize) {
        if let Some((rt, st)) = &mut self.steer {
            let s = &mut *self.runner.s;
            st.retire_lane(lane, || rt.retire_lane(s, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.ended(lane);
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
        _from_tile: Option<(usize, usize)>,
    ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
        let Some((reading, vrow)) = self.steer.as_mut().and_then(|(_, st)| st.take_auto_probe(lane)) else {
            return Ok(None);
        };
        let row = self.runner.read_steer_tile_row(vrow)?;
        let (rt, st) = self.steer.as_mut().ok_or("Qwen3 batch steering runtime missing")?;
        let (verdict, mark) = rt.eval_auto_verdict(self.runner.s, lane, reading, &row).map_err(|e| {
            st.record_fault(e.clone());
            e
        })?;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_prompt_verdict(lane, &verdict);
        }
        if verdict.armed && verdict.dose != 0.0 {
            st.set_started(lane, rt.current_dose(lane), mark);
        }
        Ok(Some(verdict))
    }

    fn lanes_cleared(&mut self) {
        self.views.clear(self.runner.live);
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.clear_all();
        }
        if let Some((rt, st)) = &mut self.steer {
            let s = &mut *self.runner.s;
            st.reset_all(|lane| rt.retire_lane(s, lane));
        }
        if let Some(p) = &mut self.pictures {
            p.cleared();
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

fn batch_config(args: &[String]) -> std::result::Result<(Batch, EngineConfig), String> {
    let mut kv = None;
    let mut head = None;
    let batch = Batch::new("q3", 16, 128).parse(args, |b, flag, value| {
        if flag == "--lm-head" {
            head = Some(crate::engine::lm_head::LmHeadPrecision::parse(&value()?).ok_or("--lm-head takes bf16 or fp8")?);
            return Ok(());
        }
        if flag != "--kv-cache" {
            return Err(b.unknown(flag));
        }
        kv = Some(crate::core::kv_cache::parse_kv_cache(&value()?).ok_or("--kv-cache takes bf16, bf16-fp8 or fp8")?);
        Ok(())
    })?;
    let (mut cfg, _) = batch.config()?;
    if let Some(head) = head { cfg.lm_head = head; }
    if let Some((dtype, values)) = kv {
        (cfg.kv_dtype, cfg.kv_fp8_values) = (dtype, values);
    }
    Ok((batch, cfg))
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    crate::signals::run_direct_command(|| {
        let (batch, cfg) = batch_config(args)?;
        let d = Dims::of(&crate::engine::model_spec(&cfg.model_dir)?)?;
        let requests = batch.tokens(d.vocab as u64, &[785, 6722, 315, 9625, 374])?;
        batch.run(&cfg, requests, |o, serve| super::engine::serve_lanes(o.cfg, o.h6, o.parent, serve))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        insight::direct::Lanes as Of,
        lane_media::{LaneEncoder, LaneInputs},
        qwen3::{direct::{drafter::Drafter, engine::{lanes_config, Proposals}, runtime, tests::{dflash2_27b, dflash2_35b, model, model_35b, model_8b}}},
    };
    use g2cf_exec::packets::dag::Dag;
    use g2cf_exec::runtime::dag::{MAX_COMPACT_SHARED_BYTES, MAX_COMPACT_WIDE_SHARED_BYTES};

    #[test]
    fn batch_preserves_explicit_cache_formats_and_the_implicit_value_default() {
        use crate::core::kv_cache::KvDtype::{KvBf16, KvFp8};
        let parse = |extra: &[&str]| {
            let args = ["--model", "m", "--kernels", "k", "--h6", "h", "--precision", "fp8"];
            let args = args.iter().chain(extra).map(|s| s.to_string()).collect::<Vec<_>>();
            batch_config(&args).map(|(_, cfg)| (cfg.kv_dtype, cfg.kv_fp8_values))
        };
        assert_eq!(parse(&[]).unwrap(), (KvBf16, None));
        assert_eq!(parse(&["--kv-cache", "bf16"]).unwrap(), (KvBf16, Some(false)));
        assert_eq!(parse(&["--kv-cache", "bf16-fp8"]).unwrap(), (KvBf16, Some(true)));
        assert_eq!(parse(&["--kv-cache", "fp8"]).unwrap(), (KvFp8, None));
        assert!(parse(&["--kv-cache"]).is_err());
        assert!(parse(&["--kv-cache", "other"]).is_err());
    }

    fn config(lanes: u32, ctx: u32) -> EngineConfig {
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        (cfg.lanes, cfg.max_ctx, cfg.direct_tall) = (lanes.into(), ctx.into(), Some(false));
        cfg
    }

    /// The one-lane load of `ctx` positions that lanes share, with its slab.
    fn shared(spec: &ModelSpec, ctx: u32) -> (Layout, Span) {
        let one = Proposals::Plain.layout_observed(spec, ctx.into(), false, false, false, None).unwrap().1;
        let slab = Arena::hbm(PLAN_BASE, one.bytes).unwrap().backing();
        (one, slab)
    }

    /// The same with a drafter of `source`, and the graphs of its steps.
    fn shared_by(source: &Proposals, spec: &ModelSpec, ctx: u32) -> (Vec<(u32, GraphBuilder)>, Layout, Span) {
        let (gs, one) = source.layout_observed(spec, ctx.into(), false, false, false, None).unwrap();
        let slab = Arena::hbm(PLAN_BASE, one.bytes).unwrap().backing();
        (gs, one, slab)
    }

    /// [`shared_by`] with the steering of a layer.
    fn steered_by(source: &Proposals, spec: &ModelSpec, ctx: u32, layer: usize) -> (Vec<(u32, GraphBuilder)>, Layout, Span) {
        let (gs, one) = source.layout_observed_steered(spec, ctx.into(), false, false, false, None, Some(layer)).unwrap();
        let slab = Arena::hbm(PLAN_BASE, one.bytes).unwrap().backing();
        (gs, one, slab)
    }

    /// The loads that draft: each model with each of its drafters.
    fn drafting_loads(ctx: u32) -> Vec<(&'static str, ModelSpec, Proposals)> {
        let of = |mut block: Drafter| {
            block.plan(ctx.into()).unwrap();
            Proposals::Drafter { draft: "d".into(), block }
        };
        let (big8, d8) = model(true);
        let (small, ds) = model_8b();
        vec![
            ("27B FP8, DSpine", big8.clone(), of(Drafter::DSpine(d8))),
            ("27B FP8, DFlash2", big8, of(dflash2_27b(ctx.into()))),
            ("27B BF16, DSpine", model(false).0, of(Drafter::DSpine(model(false).1))),
            ("8B BF16, DSpine", small, of(Drafter::DSpine(ds))),
        ]
    }

    /// A drafter reads of a step the rows, the words and the context of its own lane, and what the lanes
    /// have for it is nobody else's.
    #[test]
    fn the_drafter_of_a_lane_reads_and_writes_its_own() {
        for (name, spec, source) in drafting_loads(8192) {
            let (gs, one, slab) = shared_by(&source, &spec, 8192);
            let g = drafting_step(&gs).unwrap();
            let ends_ = Ends::of(g, &one).unwrap();
            assert_eq!(ends_.taps, source.drafter().unwrap().taps(), "{name}");
            let lanes = 3u32;
            let plan = &Plan::of(&config(lanes, 8192), &spec, &one, &gs, Tapped::default()).unwrap()[0];
            let layout = &plan.drawn;
            let dl = layout.drafting.as_ref().unwrap();
            assert_eq!((layout.each, dl.wide.each, plan.widest(), plan.draft_bytes()), (1, EACH, EACH, dl.bytes));
            // the steps of one row have the buffers of a load without a drafter
            assert!(dl.bytes > 0 && plan.total() >= dl.bytes + layout.kv_bytes);
            let of = |s: &Span| (s.address(), s.bytes());
            let inside = |a: (u64, u64), b: (u64, u64)| b.0 <= a.0 && a.0 + a.1 <= b.0 + b.1;
            let load = of(&slab);
            // what the staging holds of a prompt that is half read, and what no step changes
            let field = |f: &crate::engine::qwen3::direct::layout::Field| (load.0 + f.offset, f.bytes);
            let store = Arena::hbm(layout.base, layout.total_bytes.next_multiple_of(4096)).unwrap().backing();
            let staging = layout.stage_pairs(&one, slab, store, 0).unwrap();
            let mut read: Vec<(u64, u64)> = staging.chunks.iter().chain(&staging.save).chain(&staging.load).flatten().map(|(a, _)| of(a)).collect();
            read.push((load.0, one.weight_bytes));
            read.extend(dl.seats.ring_pairs(&one, slab, 0).unwrap().iter().map(|(a, _)| of(a)));
            read.extend(one.fields.iter().filter(|(name, _)| name.starts_with("rope") || name.starts_with("sp_")).map(|(_, f)| field(f)));
            let mut held: Vec<Vec<(u64, u64)>> = vec![];
            for lane in 0..lanes as usize {
                let mut lib = Library::unread();
                let (parts, heads) = drafts::lower(g, &one, slab, &dl.wide, &dl.seats, &ends_.taps, lane, &mut lib, Path::new("")).unwrap();
                let (mut own, mut scratch): (Vec<(u64, u64)>, usize) = (vec![], 0);
                for call in parts.iter().chain(&heads).flat_map(|p| p.parts().0) {
                    let [_, writes] = ends(&lib.texts, call);
                    scratch += writes.iter().filter(|w| inside(**w, load)).count();
                    assert!(writes.iter().all(|w| read.iter().all(|r| !meet(*w, *r))), "{name}: the drafter of lane {lane} writes over a prompt that is being read");
                    own.extend(ends(&lib.texts, call).into_iter().flatten().filter(|s| !inside(*s, load)));
                }
                assert!(scratch > 0, "{name}: no scratch was looked at");
                own.extend(dl.seats.ring_pairs(&one, slab, lane).unwrap().iter().map(|(_, own)| of(own)));
                own.sort_unstable();
                own.dedup();
                let row = u64::from(layout.dims.hidden) * 2 * u64::from(EACH);
                for &l in &ends_.taps {
                    let all = of(&dl.wide.kept_rows(l as u64).unwrap());
                    let mine = (all.0 + lane as u64 * row, row);
                    assert!(own.iter().any(|s| meet(*s, mine)) && own.iter().all(|s| !meet(*s, all) || inside(*s, mine)), "{name}: layer {l} of lane {lane}");
                }
                held.push(own);
            }
            for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                assert!(held[a].iter().all(|x| held[b].iter().all(|y| !meet(*x, *y))), "{name}: lanes {a} and {b} share a byte");
            }
        }
    }

    /// What a row of a ring on the card was computed from: the request that ran it and, if its token stayed,
    /// all tokens up to it.
    #[derive(Clone, Debug)]
    struct Told {
        request: u32,
        at: usize,
        behind: Option<Vec<i32>>,
    }

    /// The rings of two lanes and of the staging as the engine moves them, which asks
    /// [`direct_lane_drafts::Rings`] before each move, or takes the ring of any lane it goes on from.
    struct RingCard {
        ring: usize,
        window: usize,
        own: Vec<Vec<Option<Told>>>,
        staging: Vec<Option<Told>>,
        asks: bool,
        rings: direct_lane_drafts::Rings,
        request: u32,
        tokens: Vec<Vec<i32>>,
        /// Rows a drafter saw that came from another request's tokens.
        foreign: usize,
    }

    impl RingCard {
        fn new(d: &Drafter, asks: bool) -> Self {
            let ring = d.ring() as usize;
            assert!(ring > d.window() as usize + 512, "a ring keeps its window behind a whole tile");
            Self { ring, window: d.window() as usize, own: vec![vec![None; ring]; 2], staging: vec![None; ring], asks, rings: direct_lane_drafts::Rings::new(2), request: 0, tokens: vec![vec![]; 2], foreign: 0 }
        }

        /// Lane `lane` reads `prompt` behind `rows` rows from place `from` (2: a shelf), up to `stop`.
        fn prompt(&mut self, lane: usize, prompt: &[i32], from: usize, rows: usize, stop: usize) {
            self.request += 1;
            self.rings.begins(lane, prompt.iter().copied());
            if rows == 0 {
                self.staging.fill(None);
            } else {
                let takes = self.rings.takes(lane, from, rows, &[]);
                if self.asks && !takes {
                    self.staging.fill(None);
                } else if from < 2 {
                    self.staging = self.own[from].clone();
                }
            }
            self.tokens[lane] = prompt.to_vec();
            let mut at = rows;
            while at < stop {
                let end = (at + 512).min(prompt.len());
                let filled = at + (end - at).next_multiple_of(64);
                // (a tile whose rows the ring would lose before the prompt ends leaves none)
                for row in if end > prompt.len().saturating_sub(self.ring) { at..filled } else { 0..0 } {
                    self.staging[row % self.ring] = Some(Told { request: self.request, at: row, behind: (row < end).then(|| prompt[..=row].to_vec()) });
                }
                self.rings.reads(lane, at, filled);
                at = end;
            }
            self.own[lane] = self.staging.clone();
            if stop == prompt.len() {
                self.rings.read(lane, stop, vec![]);
                self.drafts(lane);
            }
        }

        /// A step of one row, of which the drafter gets nothing.
        fn step(&mut self, lane: usize, token: i32) {
            self.rings.steps(lane, self.tokens[lane].len(), token);
            self.tokens[lane].push(token);
        }

        /// A step that verifies drafts behind `last` and keeps those of `kept`.
        fn round(&mut self, lane: usize, last: i32, kept: &[i32]) {
            let at = self.tokens[lane].len();
            self.rings.steps(lane, at, last);
            self.tokens[lane].push(last);
            self.tokens[lane].extend_from_slice(kept);
            self.rings.chose(lane, &[kept, &[last + 1]].concat());
            self.rings.wrote(lane, at + EACH as usize);
            let tokens = &self.tokens[lane];
            for row in at..at + EACH as usize {
                self.own[lane][row % self.ring] = Some(Told { request: self.request, at: row, behind: tokens.get(..=row).map(<[i32]>::to_vec) });
            }
            self.drafts(lane);
        }

        /// The drafter of `lane` reads the window behind its last row.
        fn drafts(&mut self, lane: usize) {
            if self.rings.cleans(lane) && self.asks {
                self.own[lane].fill(None);
            }
            let tokens = &self.tokens[lane];
            let seen = (tokens.len().saturating_sub(self.window)..tokens.len()).filter_map(|row| self.own[lane][row % self.ring].as_ref());
            self.foreign += seen.filter(|t| t.request != self.request && t.behind.as_ref().is_none_or(|b| tokens.get(..=t.at) != Some(&b[..]))).count();
        }
    }

    /// No drafter reads a row computed from the tokens of an earlier request, whichever way the first rows of
    /// a prompt came to its lane. With the ring of any lane it goes on from, it did.
    #[test]
    fn the_drafter_of_a_resumed_prompt_reads_no_row_of_another_request() {
        let text = |seed: i32, n: usize| -> Vec<i32> { (0..n as i32).map(|i| (i * 31 + seed * 7919) % 50_000).collect() };
        let join = |a: &[i32], b: Vec<i32>| [a, &b[..]].concat();
        type Case = (&'static str, fn(&mut RingCard, &dyn Fn(i32, usize) -> Vec<i32>, &dyn Fn(&[i32], Vec<i32>) -> Vec<i32>));
        let cases: [Case; 7] = [
            // (rows from memory and from a file land in the lane itself, which the start then names)
            ("memory or disk", |c, text, _| {
                c.prompt(0, &text(1, 6000), 0, 0, 6000);
                (0..20).for_each(|i| c.round(0, i, &[7, 8]));
                let b = text(2, 5001);
                c.prompt(0, &b, 0, 5000, b.len());
            }),
            ("memory, of the same opening", |c, text, join| {
                let open = text(1, 1024);
                c.prompt(0, &join(&open, text(2, 4000)), 0, 0, 5024);
                let b = join(&open, text(3, 4100));
                c.prompt(0, &b, 0, 5120, b.len());
            }),
            ("a shelf", |c, text, _| {
                c.prompt(1, &text(1, 3000), 0, 0, 3000);
                let b = text(2, 5001);
                c.prompt(0, &b, 2, 4608, b.len());
            }),
            ("an edited prompt in the same lane", |c, text, join| {
                let open = text(1, 4096);
                c.prompt(0, &join(&open, text(2, 3000)), 0, 0, 7096);
                let b = join(&open, text(3, 100));
                c.prompt(0, &b, 0, 4096, b.len());
            }),
            ("the opening of another lane's prompt", |c, text, join| {
                let open = text(1, 4096);
                c.prompt(1, &join(&open, text(2, 4500)), 0, 0, 8596);
                (0..30).for_each(|i| c.round(1, i, &[]));
                let b = join(&open, text(3, 700));
                c.prompt(0, &b, 1, 4096, b.len());
            }),
            ("a prompt that was cancelled", |c, text, join| {
                let open = text(1, 4096);
                c.prompt(0, &join(&open, text(2, 4700)), 0, 0, 8796);
                // (its last rows were not read: those of the request before lie there still)
                c.prompt(0, &join(&open, text(3, 6000)), 0, 4096, 4608);
                let b = join(&join(&open, text(3, 512)), text(4, 90));
                c.prompt(0, &b, 0, 4608, b.len());
            }),
            ("rows without drafts behind an old reply", |c, text, join| {
                c.prompt(0, &text(1, 4097), 0, 0, 4097);
                (0..58).for_each(|i| c.round(0, i, &[]));
                // (refused drafts of the reply lie behind what the next prompt writes)
                let b = join(&c.tokens[0].clone(), text(3, 2));
                c.prompt(0, &b, 0, 4096, b.len());
                (0..70).for_each(|i| c.step(0, 900 + i));
                c.round(0, 9, &[1, 2, 3]);
            }),
        ];
        // (a window longer than a case's prompt has none of it to show: each shows its fault with one drafter)
        let mut shown = [0; 7];
        for (name, _, source) in drafting_loads(32_768) {
            let d = source.drafter().unwrap();
            for ((what, run), shown) in cases.iter().zip(&mut shown) {
                let [mut now, mut before] = [true, false].map(|asks| RingCard::new(d, asks));
                run(&mut now, &text, &join);
                run(&mut before, &text, &join);
                assert_eq!(now.foreign, 0, "{name}, {what}: rows of another request");
                *shown += before.foreign;
            }
            // A chat that goes on keeps the context of its drafter.
            let mut c = RingCard::new(d, true);
            let a = text(1, 5000);
            c.prompt(0, &a, 0, 0, a.len());
            (0..100).for_each(|i| c.round(0, i, &[3, 4]));
            let b = join(&c.tokens[0].clone(), text(2, 30));
            c.prompt(0, &b, 0, 5120, b.len());
            let window = c.window.min(b.len());
            let held = (b.len() - window..b.len()).filter(|row| c.own[0][row % c.ring].is_some()).count();
            assert_eq!((c.foreign, held), (0, window), "{name}: a chat that goes on");
        }
        for ((what, _), shown) in cases.iter().zip(shown) {
            assert!(shown > 0, "{what}: this case shows nothing");
        }
    }

    /// A ring whose rows are of two doses of the steering is no other request's, though no mark is left on
    /// it: not when the dose changed while the prompt was read, nor in the reply, nor when it went back.
    #[test]
    fn a_ring_of_a_changed_dose_is_not_taken() {
        let prompt: Vec<i32> = (0..3000).collect();
        let dose = ImageId { start: 0, len: 1, rows: 1, cols: 1, pixels: [3, 0] };
        let longer = |r: &mut direct_lane_drafts::Rings, lane: usize| r.begins(lane, prompt.iter().copied().chain([7; 40]));
        // (tiles of the prompt, the changes in front of each and behind the last, and the marks it ends with)
        let run = |changes: [usize; 3], marks: Vec<ImageId>| {
            let mut r = direct_lane_drafts::Rings::new(2);
            r.begins(0, prompt.iter().copied());
            for (base, n) in [(0, changes[0]), (1536, changes[1])] {
                (0..n).for_each(|_| r.mixes(0));
                r.reads(0, base, base + 1536);
            }
            r.read(0, 3000, marks);
            (0..changes[2]).for_each(|_| r.mixes(0));
            r.steps(0, 3000, 7);
            r.wrote(0, 3008);
            r
        };
        // the prompt read under one dose is taken under that one alone
        let mut same = run([0; 3], vec![dose]);
        longer(&mut same, 1);
        assert!(!same.takes(1, 0, 2560, &[]) && same.takes(1, 0, 2560, &[dose]));
        let mut bare = run([0; 3], vec![]);
        longer(&mut bare, 1);
        assert!(bare.takes(1, 0, 2560, &[]));
        for changes in [[0, 1, 0], [0, 2, 0], [1, 1, 0], [0, 0, 1], [0, 0, 2]] {
            for lane in [0, 1] {
                let mut r = run(changes, vec![]);
                longer(&mut r, lane);
                assert!(!r.takes(lane, 0, 2560, &[]), "{changes:?} into lane {lane}");
                // the next request writes the lane's ring anew
                r.reads(lane, 2560, 3072);
                r.read(lane, 3040, vec![]);
                r.begins(1 - lane, prompt.iter().copied().chain([7; 60]));
                assert!(r.takes(1 - lane, lane, 3000, &[]), "{changes:?} behind lane {lane}");
            }
        }
    }

    /// Pictures of the same size have the same tokens: a ring of others is not taken, nor one of a request
    /// that is gone.
    #[test]
    fn a_ring_is_taken_for_the_same_pictures_alone() {
        let image = |start: u64, id: u64| ImageId { start, len: 64, rows: 8, cols: 8, pixels: [id, 0] };
        let prompt: Vec<i32> = (0..900).collect();
        let mut r = direct_lane_drafts::Rings::new(2);
        let read = |r: &mut direct_lane_drafts::Rings, marks: Vec<_>| {
            r.begins(0, prompt.iter().copied());
            r.reads(0, 0, 1024);
            r.read(0, 900, marks);
            r.begins(1, prompt.iter().copied());
        };
        read(&mut r, vec![image(100, 1)]);
        assert!(!r.takes(1, 0, 512, &[image(100, 2)]) && !r.takes(1, 0, 512, &[]));
        assert!(r.takes(1, 0, 512, &[image(100, 1)]));
        // a ring in work has no owner to name
        assert!(!r.takes(0, 1, 512, &[image(100, 1)]));
        r.reads(1, 512, 1024);
        assert!(!r.takes(0, 1, 512, &[image(100, 1)]));
        // a new load knows of none
        assert!(!direct_lane_drafts::Rings::new(2).takes(0, 1, 512, &[]));
    }

    /// More lanes than a step has rows for are refused with a drafter, and every offer keeps a view of
    /// the whole context for both kinds of step.
    #[test]
    fn lanes_that_draft_are_planned_with_the_steps_that_verify() {
        let (_, spec, source) = drafting_loads(16_384).remove(3);
        let (gs, one, _) = shared_by(&source, &spec, 16_384);
        let plans = |lanes| Plan::of(&config(lanes, 16_384), &spec, &one, &gs, Tapped::default());
        assert!(plans(9).err().unwrap().to_string().contains("up to 8 draft together"));
        let offers = plans(4).unwrap();
        let views = |p: &Plan| (p.views.clone(), p.drafts.as_ref().unwrap().views.clone());
        assert_eq!(offers.iter().map(views).collect::<Vec<_>>(), [
            (vec![1, 2, 4], vec![1, 2, 4]), (vec![1, 4], vec![1, 2, 4]), (vec![4], vec![1, 2, 4]), (vec![4], vec![1, 4]), (vec![4], vec![4]),
        ]);
        assert!(offers.windows(2).all(|w| w[1].commands.command_pages < w[0].commands.command_pages));
        // the load of its lanes without a drafter is smaller by what the drafts take
        let bare = shared(&spec, 16_384).0;
        let plain = &Plan::of(&config(4, 16_384), &spec, &bare, &[], Tapped::default()).unwrap()[0];
        assert_eq!((plain.draft_bytes(), plain.widest()), (0, 1));
        assert_eq!(plain.bytes[0], offers[0].bytes[0]);
        // (a plan ends on a whole page, and the drafts' part does not)
        let [with, without] = [offers[0].total(), plain.total() + offers[0].draft_bytes()];
        assert!(with + 4096 > without, "{with} bytes, {without} apart");
    }

    /// The SDK takes the steps that verify the drafts of the lanes and every lane's drafter, within the bill.
    #[test]
    fn the_sdk_takes_the_programs_of_lanes_that_draft() -> Result<()> {
        std::thread::scope(|all| {
            let runs: Vec<_> = drafting_loads(8192).into_iter().map(|(name, spec, source)| {
                all.spawn(move || exact_with(name, &spec, &source, None, 2, 8192, None).map_err(|e| format!("{name}: {e}")))
            }).collect();
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    const KEEP: LaneKeep = LaneKeep { slots: KEPT, shelves: 2, rows: 4096 };

    fn built(spec: &ModelSpec, lanes: u32, ctx: u32, tables: bool) -> (Q3BatchLayout, Layout, Span) {
        built_for(spec, lanes, ctx, tables, Tapped::default())
    }

    fn built_for(spec: &ModelSpec, lanes: u32, ctx: u32, tables: bool, tapped: Tapped) -> (Q3BatchLayout, Layout, Span) {
        let (one, slab) = shared(spec, ctx);
        let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
        let l = Q3BatchLayout::build(&Dims::of(spec).unwrap(), base, PLAN_END - base, lanes, ctx, tables, KEEP, tapped, None, &one, slab, plan_places(one.attend(), 1).unwrap()).unwrap();
        (l, one, slab)
    }

    /// The plan of the readers of `lanes` lanes.
    fn readers(spec: &ModelSpec, lanes: u32, ctx: u32) -> DirectPlan {
        let n = lanes.into();
        DirectPlan::planned_lanes(super::super::nic::described(spec), ctx.into(), Of { count: n, rows: n }, true, true, false).unwrap()
    }

    /// The address and bytes of the buffers a call reads, and of the ones it writes. (A pass of routed
    /// experts the SDK looks at with the rest of its program.)
    fn ends(texts: &Texts, call: &Call) -> [Vec<(u64, u64)>; 2] {
        if matches!(call, Call::Expert(..)) {
            return Default::default();
        }
        super::super::step::ends(texts, call).unwrap().map(|v| v.into_iter().map(|r| (r.start, r.end - r.start)).collect())
    }

    /// Whether two buffers share a byte.
    fn meet(a: (u64, u64), b: (u64, u64)) -> bool {
        a.0 < b.0 + b.1 && b.0 < a.0 + a.1
    }

    /// The readers of the lanes take what one layer of a step leaves in buffers of their own, which no
    /// other call of the step writes; without readers the lanes have none.
    #[test]
    fn the_rows_of_the_lanes_are_where_their_readers_look() {
        for (spec, lanes, ctx) in [(model(false).0, 4, 16_384), (model(true).0, 2, 4096), (model_8b().0, 3, 8192), (model_8b().0, 64, 4096), (kv8(model(false).0), 4, 16_384), (kv8(model_8b().0), 3, 8192)] {
            let (d, plan) = (Dims::of(&spec).unwrap(), readers(&spec, lanes, ctx));
            let (radar, probe) = (plan.radar_unit().unwrap(), plan.probe_unit().unwrap());
            let (query_row, hidden_row) = plan.row_bytes();
            let l = built_for(&spec, lanes, ctx, false, Tapped::of(Some(&plan))).0;
            let bare = built(&spec, lanes, ctx, false).0;
            let (rows, queries) = (l.kept_rows(probe).unwrap(), l.kept_queries(radar).unwrap());
            assert_eq!((rows.bytes(), queries.len()), (u64::from(lanes) * hidden_row, lanes as usize));
            assert!(queries.iter().all(|q| q.bytes() == query_row));
            plan.check_keys(&l.layers[radar as usize].k_cache).unwrap();
            plan.reads(l.attention_blocks()).unwrap();
            assert!(bare.kept_rows(probe).is_none() && bare.kept_queries(radar).is_none() && l.kept_rows(probe + 1).is_none());
            assert_eq!(l.total_bytes - bare.total_bytes, rows.bytes() + u64::from(lanes) * query_row);
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, &d, lanes, (1, false), false, Path::new("")).unwrap();
            let of = |s: &[Span]| s.iter().map(|s| (s.address(), s.bytes())).collect::<Vec<_>>();
            let (rows, queries) = (of(&[rows]), of(&queries));
            for pages in page_counts(ctx / KV_CHUNK) {
                let mut users = [vec![], vec![], vec![], vec![]];
                for at in 0..d.layers() {
                    let parts = layer_calls(&l, &mut Reads(&mut texts, Path::new("")), at, 0, &slots, pages).unwrap();
                    if at as u64 == radar {
                        // Each display gets the row of its own lane: the lane whose keys a call writes is the one
                        // whose queries the radar's row comes from.
                        let of = |s: &Span| (s.address(), s.bytes());
                        let all: Vec<_> = parts.iter().flat_map(|p| p.parts().0).map(|c| ends(&texts, c)).collect();
                        for (lane, row) in queries.iter().enumerate() {
                            let made = |x: &(u64, u64)| all.iter().find(|[_, w]| w.contains(x)).unwrap();
                            let [from, _] = made(row);
                            assert_eq!(from.len(), 1, "a row of one lane");
                            assert!(made(&from[0])[1].contains(&of(&l.layers[at].k_cache[lane])), "lane {lane} of {lanes} shows another lane's row");
                        }
                    }
                    for part in parts.iter().filter(|_| at as u64 == radar) {
                        written_once(&l, &texts, part, &format!("{lanes} lanes of {ctx}, the watched layer over {pages} pages"));
                    }
                    for call in parts.iter().flat_map(|p| p.parts().0) {
                        let [r, w] = ends(&texts, call);
                        let hits = |of: &[(u64, u64)], s: &[(u64, u64)]| of.iter().any(|a| s.iter().any(|b| meet(*a, *b)));
                        let kept = [(&w, &rows), (&r, &rows), (&w, &queries), (&r, &queries)];
                        kept.iter().zip(&mut users).filter(|((of, s), _)| hits(of, s)).for_each(|(_, u)| u.push(at as u64));
                    }
                }
                users.iter_mut().for_each(Vec::dedup);
                assert_eq!(users, [vec![probe], vec![probe + 1], vec![radar], vec![]], "{lanes} lanes of {ctx} over {pages} pages");
            }
        }
        // no rows of a layer without attention, or of none
        let (one, slab) = shared(&model(false).0, 4096);
        let (d, base) = (Dims::of(&model(false).0).unwrap(), PLAN_BASE + one.bytes.next_multiple_of(1 << 30));
        for tapped in [Tapped { queries: Some(0), ..Tapped::default() }, Tapped { output: Some(64), ..Tapped::default() }] {
            let refused = Q3BatchLayout::build(&d, base, PLAN_END - base, 2, 4096, false, KEEP, tapped, None, &one, slab, plan_places(one.attend(), 1).unwrap()).err().unwrap();
            assert!(refused.to_string().contains("no rows for the readers"), "{refused}");
        }
    }

    #[test]
    fn a_watched_load_keeps_the_rows_of_every_layer() {
        // (the last one with the radar's rows too)
        for (spec, lanes, ctx, radar) in [(model(false).0, 4, 16_384, false), (model(true).0, 2, 4096, false), (model_8b().0, 3, 8192, false), (kv8(model(false).0), 2, 8192, true)] {
            let d = Dims::of(&spec).unwrap();
            let radar = radar.then(|| readers(&spec, lanes, ctx)).map(|p| (p.radar_unit().unwrap(), p.row_bytes().0));
            let l = built_for(&spec, lanes, ctx, false, Tapped { all: true, queries: radar.map(|r| r.0 as usize), ..Tapped::default() }).0;
            let rows: Vec<Span> = (0..d.layers() as u64).map(|unit| l.kept_rows(unit).unwrap()).collect();
            let each = u64::from(lanes * d.hidden) * 2;
            // (one behind the other: a row of all of them is one transfer)
            assert!(rows.iter().all(|r| r.bytes() == each) && rows.windows(2).all(|r| r[0].address() + each == r[1].address()));
            assert!(l.kept_rows(d.layers() as u64).is_none());
            let queries = radar.map_or(vec![], |(unit, _)| l.kept_queries(unit).unwrap());
            assert!(queries.iter().all(|q| rows.iter().all(|r| !r.overlaps(*q))));
            assert_eq!(l.total_bytes - built(&spec, lanes, ctx, false).0.total_bytes, each * d.layers() as u64 + radar.map_or(0, |r| u64::from(lanes) * r.1));
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, &d, lanes, (1, false), false, Path::new("")).unwrap();
            for at in 0..d.layers() {
                let mut users = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
                let parts = layer_calls(&l, &mut Reads(&mut texts, Path::new("")), at, 0, &slots, ctx / KV_CHUNK).unwrap();
                for call in parts.iter().flat_map(|p| p.parts().0) {
                    for (of, users) in ends(&texts, call).iter().zip(&mut users) {
                        users.extend((0..rows.len()).filter(|&i| of.iter().any(|s| meet(*s, (rows[i].address(), rows[i].bytes())))));
                    }
                }
                let [read, written] = users.map(|u| u.into_iter().collect::<Vec<_>>());
                assert_eq!((read, written), (at.checked_sub(1).into_iter().collect(), vec![at]), "layer {at} of {lanes} lanes");
            }
        }
    }

    #[test]
    fn routed_qwen36_lanes_expose_per_layer_routes_for_shared_and_alone_steps() {
        for fp8 in [false, true] {
            let spec = model_35b(fp8);
            let d = Dims::of(&spec).unwrap();
            assert!(d.experts && d.whole);
            for lanes in [2u32, 4, 8] {
                let (l, _, _) = built_for(&spec, lanes, 4096, false, Tapped { all: true, ..Tapped::default() });
                let backing = Arena::hbm(l.base, l.total_bytes.next_multiple_of(4096)).unwrap().backing();
                let shared_bytes = u64::from(lanes * experts::ROUTES) * 4;
                let alone_bytes = u64::from(experts::ROUTES) * 4;
                let mut shared_spans = Vec::with_capacity(d.layers());
                let mut alone0_spans = Vec::with_capacity(d.layers());
                let own0 = l.alone(0).unwrap();
                for unit in 0..d.layers() as u64 {
                    let s = l.kept_routes(unit).unwrap();
                    assert_eq!(s.bytes(), shared_bytes);
                    assert!(s.address().is_multiple_of(CACHE_LINE));
                    assert!(backing.contains(s));
                    assert!(shared_spans.iter().all(|prev: &Span| !prev.overlaps(s)));
                    shared_spans.push(s);

                    let a0 = own0.kept_routes(unit).unwrap();
                    assert_eq!(a0.bytes(), alone_bytes);
                    assert!(a0.address().is_multiple_of(CACHE_LINE));
                    assert!(backing.contains(a0));
                    // 128-byte aligned copy span for Gaudi 2 eDMA fits cleanly inside backing HBM.
                    let off = a0.address() - backing.address();
                    assert!(backing.subspan(off, CACHE_LINE).is_ok());
                    assert!(alone0_spans.iter().all(|prev: &Span| !prev.overlaps(a0)));
                    alone0_spans.push(a0);
                }
                assert!(l.kept_routes(d.layers() as u64).is_none());
                // Every lane's alone step writes the same per-layer route addresses in `area`, and
                // its kept output row matches the lane's slice of `l.kept_rows(unit)`.
                let row_bytes = u64::from(d.hidden) * 2;
                for lane in 0..lanes as usize {
                    let own = l.alone(lane).unwrap();
                    for unit in 0..d.layers() as u64 {
                        assert_eq!(own.kept_routes(unit), Some(alone0_spans[unit as usize]));
                        let expected_hidden = l.kept_rows(unit).unwrap().subspan(lane as u64 * row_bytes, row_bytes).unwrap();
                        assert_eq!(own.kept_rows(unit), Some(expected_hidden));
                    }
                }
            }
        }
    }

    /// Split routed Qwen3.6 layouts (`dims.whole == false`, used by split fallback and drafting
    /// plans) allocate `tap_r` in the memory plan ONLY when `--observatory` is on (`tapped.all`),
    /// route both `ROUTE` output and the routed-expert pass through the same `rid` span, never
    /// overlap scratch, leave programs bit-for-bit identical when observatory is off, and slice
    /// only row `lane * each + 0` (never unaccepted/padding rows `1..each`).
    #[test]
    fn routed_qwen36_split_steps_keep_per_layer_routes_only_with_observatory() {
        use crate::engine::insight::direct::observer::gather::extract_lane_routes;
        for fp8 in [false, true] {
            let spec = model_35b(fp8);
            let d = Dims { whole: false, ..Dims::of(&spec).unwrap() };
            let (one, slab) = shared(&spec, 4096);
            let base = PLAN_BASE + one.bytes.next_multiple_of(1 << 30);
            let places = plan_places(one.attend(), 1).unwrap();
            for lanes in [2u32, 4, 8] {
                let off_tap = Tapped::default();
                let on_tap = Tapped { all: true, ..Tapped::default() };
                let l_off = Q3BatchLayout::build(&d, base, PLAN_END - base, lanes, 4096, false, KEEP, off_tap, None, &one, slab, places).unwrap();
                let l_on = Q3BatchLayout::build(&d, base, PLAN_END - base, lanes, 4096, false, KEEP, on_tap, None, &one, slab, places).unwrap();
                // 0 bytes and no `tap_r` when observatory is off; exact memory-plan accounting when on.
                assert!(l_off.layered.is_empty() && l_off.tap_r.is_empty());
                assert!((0..d.layers() as u64).all(|u| l_off.kept_routes(u).is_none()));
                let logical = u64::from(lanes * experts::ROUTES) * 4;
                let stride = logical.next_multiple_of(CACHE_LINE);
                let kept_x_bytes = u64::from(lanes * d.hidden) * 2;
                assert_eq!(
                    l_on.total_bytes - l_off.total_bytes,
                    d.layers() as u64 * (kept_x_bytes + stride),
                    "fp8={fp8} lanes={lanes}: tap_x + tap_r accounted in total_bytes"
                );
                // `Plan::of` split offer includes `tap_r` in its planned bytes before allocation and
                // has `alone.is_empty()` (no single-lane alone steps on split/drafting plans).
                let offers_off = Plan::of(&config(lanes, 4096), &spec, &one, &[], off_tap).unwrap();
                let offers_on = Plan::of(&config(lanes, 4096), &spec, &one, &[], on_tap).unwrap();
                let split_off = offers_off.iter().find(|p| !p.dims.whole).unwrap();
                let split_on = offers_on.iter().find(|p| !p.dims.whole).unwrap();
                assert!(split_off.alone.is_empty() && split_on.alone.is_empty());
                assert_eq!(split_off.total(), split_off.drawn.total_bytes.next_multiple_of(4096));
                assert_eq!(split_on.total(), split_on.drawn.total_bytes.next_multiple_of(4096));
                assert_eq!(
                    split_on.drawn.total_bytes - split_off.drawn.total_bytes,
                    d.layers() as u64 * (kept_x_bytes + stride),
                );
                assert_eq!(split_on.commands.command_pages, split_off.commands.command_pages);

                // Alignment, spacing, backing bounds, and non-overlap with scratch & tap_x.
                let backing = Arena::hbm(l_on.base, l_on.total_bytes.next_multiple_of(4096)).unwrap().backing();
                let e_on = l_on.work.experts.as_ref().unwrap();
                let scratch_spans = [e_on.ids, e_on.weights, e_on.dense, e_on.table, e_on.short, e_on.logits, e_on.shared, e_on.sum, e_on.lines];
                let mut prev: Option<Span> = None;
                for unit in 0..d.layers() as u64 {
                    let s = l_on.kept_routes(unit).unwrap();
                    assert_eq!(s.bytes(), logical);
                    assert!(s.address().is_multiple_of(CACHE_LINE));
                    assert!(backing.contains(s));
                    assert!(backing.subspan(s.address() - backing.address(), stride).is_ok());
                    if let Some(p) = prev {
                        assert_eq!(s.address(), p.address() + stride, "evenly spaced for single-page eDMA");
                    }
                    prev = Some(s);
                    assert!(scratch_spans.iter().all(|sc| !sc.overlaps(s)));
                    assert!(l_on.tap_x.iter().all(|(_, tx)| !tx.overlaps(s)));
                }
                assert!(l_on.kept_routes(d.layers() as u64).is_none());

                // Both `ROUTE` output and the routed-expert pass read/write the exact same `rid`.
                let mut lib_on = Library::unread();
                let mut lib_off = Library::unread();
                route_into(&mut lib_on);
                route_into(&mut lib_off);
                let Loaded { plain: slots_on, words: words_on, .. } = split_on.kernels(&mut lib_on, Path::new(""), None, &one).unwrap();
                let Loaded { plain: slots_off, words: words_off, .. } = split_off.kernels(&mut lib_off, Path::new(""), None, &one).unwrap();
                let e_off = l_off.work.experts.as_ref().unwrap();
                for l in 0..d.layers() {
                    let parts_on = layer_calls(&l_on, &mut Staged(&lib_on.texts.programs, &words_on), l, 0, &slots_on, 1).unwrap();
                    let expected_on = l_on.kept_routes(l as u64).unwrap();
                    let route_out_on = parts_on.iter().flat_map(|p| p.parts().0).find_map(|c| match c {
                        Call::Kernel(slot, args) if *slot == slots_on[ROUTE] => Some(args[2].buffer),
                        _ => None,
                    }).unwrap();
                    assert_eq!(route_out_on, expected_on, "layer {l}: ROUTE output must match kept_routes");
                    let expert_reads_on = parts_on.iter().flat_map(|p| p.parts().0).any(|c| match c {
                        Call::Expert(_, args, _) => args.iter().any(|t| t.buffer == expected_on),
                        _ => false,
                    });
                    assert!(expert_reads_on, "layer {l}: expert pass must read same kept_routes rid");

                    // With observatory off, ROUTE and expert pass both use `work.experts.ids`.
                    let parts_off = layer_calls(&l_off, &mut Staged(&lib_off.texts.programs, &words_off), l, 0, &slots_off, 1).unwrap();
                    let route_out_off = parts_off.iter().flat_map(|p| p.parts().0).find_map(|c| match c {
                        Call::Kernel(slot, args) if *slot == slots_off[ROUTE] => Some(args[2].buffer),
                        _ => None,
                    }).unwrap();
                    assert_eq!(route_out_off, e_off.ids);
                    let expert_reads_off = parts_off.iter().flat_map(|p| p.parts().0).any(|c| match c {
                        Call::Expert(_, args, _) => args.iter().any(|t| t.buffer == e_off.ids),
                        _ => false,
                    });
                    assert!(expert_reads_off);
                }

                // Multi-row drafted layout (`lane * EACH + row`): `extract_lane_routes` reads ONLY
                // row 0 of each lane (`lane * EACH`), ignoring unaccepted/padding rows `1..EACH`.
                let row_bytes = (experts::ROUTES as usize) * 4;
                let each = EACH as usize;
                let layer_stride = (lanes as usize * each * row_bytes).next_multiple_of(CACHE_LINE as usize);
                let mut buf = vec![0u8; d.layers() * layer_stride];
                for l in 0..d.layers() {
                    for lane in 0..lanes as usize {
                        for r in 0..each {
                            let base_off = l * layer_stride + (lane * each + r) * row_bytes;
                            for k in 0..experts::ROUTES as usize {
                                let val: u32 = if r == 0 {
                                    ((l * 13 + lane * 17 + k) % 256) as u32
                                } else {
                                    0xDEAD_BEEF
                                };
                                buf[base_off + k * 4..base_off + (k + 1) * 4].copy_from_slice(&val.to_le_bytes());
                            }
                        }
                    }
                }
                for lane in 0..lanes as usize {
                    let got = extract_lane_routes(&buf, d.layers(), lanes as usize, EACH, lane, row_bytes, layer_stride).unwrap();
                    assert_eq!(got.len(), d.layers() * row_bytes);
                    for l in 0..d.layers() {
                        for k in 0..experts::ROUTES as usize {
                            let at = l * row_bytes + k * 4;
                            let id = u32::from_le_bytes(got[at..at + 4].try_into().unwrap());
                            assert_eq!(id, ((l * 13 + lane * 17 + k) % 256) as u32);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q3_batch_gemm_shapes_build_cleanly() {
        for spec in [model(false).0, model_8b().0, model_35b(false)] {
            let d = &Dims::of(&spec).unwrap();
            for b in [1u32, 8, 16, 32, 64].into_iter().filter(|&b| !d.experts || b <= 8) {
                let l = built(&spec, b, 4096, false).0;
                let (first, attn) = (&l.layers[0], &l.layers[3]);
                if d.full.contains(&false) {
                    bf16_gemm(b, d.hidden, d.recurrence.qkvz, l.at(0).h_buf[0], first.w_qkvz, l.at(0).qkvz_buf).unwrap();
                    bf16_gemm(b, d.hidden, BA_DIM, l.at(0).h_buf[0], first.w_ba, l.at(0).ba_buf).unwrap();
                }
                bf16_gemm(b, d.hidden, d.qg(), l.at(0).h_buf[0], attn.w_qg, l.at(0).qg_buf).unwrap();
                bf16_gemm(b, d.hidden, d.kv(), l.at(0).h_buf[0], attn.w_k, l.at(0).k_proj_buf).unwrap();
                bf16_gemm(b, d.core(), d.hidden, l.at(0).o_in_buf, first.w_o, l.at(0).delta_buf[0]).unwrap();
                bf16_gemm(b, d.hidden, d.inter, l.at(0).h_buf[0], first.w_gate, l.at(0).gate_buf).unwrap();
                bf16_gemm(b, d.inter, d.hidden, l.at(0).mlp_mid_buf, first.w_down, l.at(0).delta_buf[0]).unwrap();
                bf16_gemm(b, d.hidden, d.vocab, l.at(0).h_buf[0], l.w_lm, l.logits_out).unwrap();
            }
        }
    }

    /// The sizes the 27B's lanes were written with, and the kernels of both models: those of the
    /// 8B carry the contracts its one-lane programs launch.
    #[test]
    fn the_lanes_take_their_sizes_from_the_checkpoint() {
        let d = Dims::of(&model(false).0).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers()), (5120, 17_408, 248_320, 64));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (1024, 6144, 12_288, 256, 6));
        assert!(d.plus1 && d.gated && d.eps == 1e-6f32.to_bits() );
        assert!((0..64).all(|l| d.full[l] == ((l + 1) % 4 == 0)));
        // (a step of one row a lane has the four launches of a recurrent layer in one, `row_program`)
        let none = |each| q3_batch_programs(&d, 16 * each, (each, each > 1)).unwrap().iter().enumerate().filter(|(_, p)| p.is_none()).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!((none(1), none(8)), (vec![6, 7, 8, 9], vec![]));
        let embeds = ModelSpec { is_embedding: true, ..model_8b().0 };
        assert!(Dims::of(&embeds).unwrap_err().contains("no lanes"));
        assert_eq!(d.recurrence, Recurrence { qkvz: 16_384, qkv: 10_240, out: 6144, heads: 48 });
        let d = Dims::of(&model_35b(false)).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers(), d.experts), (2048, 512, 248_320, 40, true));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (512, 4096, 8192, 256, 8));
        assert_eq!(d.recurrence, Recurrence { qkvz: 12_288, qkv: 8192, out: 4096, heads: 32 });
        assert!(d.plus1 && d.gated && (0..40).all(|l| d.full[l] == ((l + 1) % 4 == 0)));
        let d = Dims::of(&model_8b().0).unwrap();
        assert_eq!((d.hidden, d.inter, d.vocab, d.layers()), (4096, 12_288, 151_936, 36));
        assert_eq!((d.kv(), d.core(), d.qg(), d.head, d.queries), (1024, 4096, 4096, 128, 4));
        assert!(!d.plus1 && !d.gated && d.full.iter().all(|f| *f));
        for lanes in [1, 2, 16, 64] {
            let programs = q3_batch_programs(&d, lanes, (1, false)).unwrap();
            assert!(programs[6..10].iter().all(Option::is_none) && programs.iter().flatten().count() == 7);
            for p in programs.iter().flatten() {
                let s = &p.sig.space;
                let boxes: u32 = (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
                assert!((1..=24).contains(&boxes), "{} at {lanes} lanes: {boxes} boxes", p.file);
            }
            // TODO(proof #1217): a launch of the lane engine is one the catalog allows.
            for (at, guid, params) in [(0, "gather_fwd_bf16", vec![1]), (2, "gaudium_fused_add_norm", vec![lanes, 1]), (POST, "gaudium_attn128_post", vec![])] {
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
                for p in fp8_programs(d, lanes, 1).unwrap().iter().flatten() {
                    let s = &p.sig.space;
                    let boxes: u32 = (0..5).map(|i| s.grid[i].div_ceil(s.box_size[i])).product();
                    assert!((1..=24).contains(&boxes), "{} at {lanes} lanes: {boxes} boxes", p.file);
                }
            }
            let (l, one, slab) = built(&spec, 5, 4096, false);
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, d, 5, (1, false), false, Path::new("")).unwrap();
            for at in 0..d.layers() {
                let q = l.layers[at].quant;
                assert_eq!((q.h.is_some(), q.o.is_some(), q.gate.is_some()), (true, true, !spec.mlp_in_bf16(&format!("L{at}_"))));
                let weights = slab.address()..slab.address() + one.weight_bytes;
                let (mut codes, mut plain) = (0, 0);
                for w in layer_calls(&l, &mut Reads(&mut texts, Path::new("")), at, 0, &slots, 1).unwrap().iter().flat_map(|p| p.parts().0) {
                    // (of the products, those of a weight; the others are the attention's)
                    if let Call::Project(Operation::Gemm(g)) = w {
                        let [a, b, c] = g.matrix_spans();
                        if !weights.contains(&b.0) {
                            continue;
                        }
                        let eight = [l.h8_buf[0], l.h8_buf[1], l.h8_buf[2], l.o_in8, l.m8].iter().any(|s| s.address() == a.0);
                        // a row times a result's columns is the weight, in codes of one byte or values of two
                        assert_eq!(a.1 / 5 * (c.1 / 10), b.1);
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
                let pages = Dag::tiled_window_pages(&[g2cf_exec::packets::dag::Node { op, after: vec![] }], &[], 128);
                assert!(pages.as_ref().is_ok_and(|n| *n <= 24), "{m} lanes: {pages:?}");
            }
        }
    }

    /// Every call of a program reads what one other wrote as a whole, or nothing its program writes, waits
    /// for few enough others, and writes where no other does.
    fn written_once(layout: &Q3BatchLayout, texts: &Texts, part: &Section, what: &str) {
        let of = |s: &Span| (s.address(), s.bytes());
        let (calls, edges, reuse) = part.parts();
        assert!(calls.len() <= CALLS, "{what}: {}", calls.len());
        assert!(edges.iter().all(|(a, b)| a < b && *b < calls.len()));
        // (the order of what rewrites a place is `joint`'s, and tested there)
        let kept = |x: &(u64, u64)| !reuse.iter().any(|p| meet(of(p), *x));
        let mut written: Vec<(u64, u64)> = Vec::new();
        for call in calls {
            let [reads, writes] = ends(texts, call);
            let mut waits = 0;
            // (the parts of an answer, whose products follow each other)
            let summed = |r: &(u64, u64)| layout.attn_pv.iter().chain(&layout.attn_stats).any(|p| meet(of(p), *r));
            for r in reads.into_iter().filter(kept) {
                let from: Vec<_> = written.iter().filter(|w| meet(**w, r)).collect();
                waits += if summed(&r) { 0 } else { from.len() };
                let bytes: u64 = from.iter().map(|w| (w.0 + w.1).min(r.0 + r.1) - w.0.max(r.0)).sum();
                assert!(from.is_empty() || bytes == r.1, "{what}: a read of {} bytes finds {bytes}", r.1);
            }
            assert!(waits <= WAITS, "{what}: {waits} waits");
            for w in writes.into_iter().filter(kept) {
                assert!(!written.iter().any(|x| meet(*x, w)), "a second write");
                written.push(w);
            }
        }
    }

    /// The gate and the output norm of a drafted step take up to `JOINT_ROWS` rows of all lanes in one launch. In a
    /// step of one row a lane, a launch takes the whole recurrent layer of a lane, and those of all lanes write each
    /// row of the output once. No launch reads what it writes.
    #[test]
    fn a_lanes_one_row_takes_its_recurrent_layer_in_one_launch() {
        assert_eq!([(1, 1), (4, 1), (32, 1), (33, 1), (1, 8), (4, 8), (5, 8), (8, 8)].map(|(lanes, each)| at_once(lanes, each)), [1, 4, 32, 1, 1, 4, 1, 1]);
        for (eight, lanes) in [false, true].into_iter().flat_map(|e| [1, 2, 3, 4, 8, 32, 33].map(|n| (e, n))) {
            let spec = model(eight).0;
            let d = &Dims::of(&spec).unwrap();
            let layout = built(&spec, lanes, 4096, false).0;
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, d, lanes, (1, false), false, Path::new("")).unwrap();
            let l = d.full.iter().position(|full| !full).unwrap();
            for parity in 0..2 {
                let parts = layer_calls(&layout, &mut Reads(&mut texts, Path::new("")), l, parity, &slots, 1).unwrap();
                let calls = || parts.iter().flat_map(|p| p.parts().0);
                assert!(calls().all(|c| { let [reads, writes] = ends(&texts, c); !reads.iter().any(|r| writes.iter().any(|w| meet(*r, *w))) }));
                let of: Vec<_> = calls().filter(|c| matches!(c, Call::Kernel(slot, _) if texts.programs[*slot].file.starts_with("gdn_"))).collect();
                assert_eq!(of.len(), lanes as usize);
                let mut wrote: Vec<_> = of.iter().flat_map(|c| ends(&texts, c)[1].clone()).collect();
                wrote.sort_unstable();
                assert!(wrote.windows(2).all(|w| !meet(w[0], w[1])), "a state or a row written twice");
                let out = if eight { layout.o_in8 } else { layout.o_in_buf };
                let rows: u64 = wrote.iter().filter(|w| meet(**w, (out.address(), out.bytes()))).map(|w| w.1).sum();
                assert_eq!(rows, out.bytes());
                for bank in &layout.layers[l].cs_bank[(parity ^ 1) as usize & 1] {
                    assert!(wrote.contains(&(bank.address(), bank.bytes())), "a lane's convolution keeps its rows");
                }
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
            let slots = load_kernels(&mut texts, d, lanes, (1, false), false, Path::new("")).unwrap();
            for (l, &pages) in [0, 3].iter().flat_map(|l| counts.iter().map(move |c| (*l, c))) {
                let parts = layer_calls(&layout, &mut Reads(&mut texts, Path::new("")), l, 0, &slots, pages).unwrap();
                // (one launch a lane for a recurrent layer)
                let own = if d.full[l] { (layout.attend.reply_steps(1, pages.into()) + 2) * lanes as usize } else { lanes as usize };
                let all: usize = parts.iter().map(Section::len).sum();
                assert!(all >= own && all - own < 24, "{all} calls of {lanes} lanes over {pages} pages");
                for part in &parts {
                    written_once(&layout, &texts, part, &format!("{lanes} lanes of {ctx}, layer {l} over {pages} pages"));
                }
            }
        }
        assert_eq!(lengths(10, [8, 100], 14), (vec![8], true));
        assert_eq!(lengths(10, [11, 100], 14), (vec![10, 1], false));
        assert_eq!(lengths(70, [64, 98], 11), (vec![9, 10, 10, 10, 10, 10, 5], false));
        assert_eq!(lengths(6, [2, 770], 11), (vec![1, 1], false));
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
        assert_eq!([&[-1, 7, -1][..], &[0], &[3, 0], &[-1, -1], &[]].map(only), [Some(1), Some(0), None, None, None]);
    }

    /// Lanes that route experts are offered whole steps first: with those of a lane alone, over all views or
    /// some of them, then with fewer shared views, and last the steps in many programs.
    #[test]
    fn lanes_that_route_experts_are_offered_whole_steps_first() {
        let spec = model_35b(true);
        let plans = |lanes, ctx| Plan::of(&config(lanes, ctx), &spec, &shared(&spec, ctx).0, &[], Tapped::default());
        let short = plans(2, 65_536).unwrap();
        let told: Vec<_> = short.iter().map(|p| (p.dims.whole, p.views.len(), p.alone.len())).collect();
        assert_eq!(told, [(true, 5, 3), (true, 5, 2), (true, 5, 0), (true, 4, 0), (true, 3, 0), (true, 2, 0), (true, 1, 0), (false, 5, 0), (false, 4, 0), (false, 3, 0), (false, 2, 0), (false, 1, 0)]);
        assert!(short[..7].windows(2).chain(short[7..].windows(2)).all(|w| w[1].commands.command_pages < w[0].commands.command_pages));
        assert!(short.iter().all(|p| p.views.last() == Some(&16) && p.alone.last().is_none_or(|&l| l == 16) && p.wide == 0));
        let long = plans(4, 262_144).unwrap();
        assert_eq!([0, 1, 2, 3, 4].map(|i| &long[i].alone[..]), [&[4, 8, 16, 32, 64][..], &[4, 16, 32, 64], &[4, 16, 64], &[4, 64], &[]]);
        // the load line says what is missing and who takes a longer step for it
        assert_eq!([0, 1].map(|i| long[i].left_out(&long[i].alone)), [vec![], vec!["a lane alone over 8 pages (16385 to 32768 positions take the longer step over 16)".to_owned()]]);
        assert_eq!((long[3].left_out(&long[3].alone).len(), long[4].left_out(&[])), (3, vec!["a lane alone (it takes the longer steps of all lanes)".to_owned()]));
        // what command pages are left go to the missing ones first, then to those between two others
        assert_eq!([0, 1, 3, 4].map(|i| long[i].more.clone()), [&[48, 24, 12][..], &[8, 48, 24, 12], &[8, 16, 32, 48, 24, 12], &[]].map(|n| n.iter().map(|&n| [1, n]).collect::<Vec<_>>()));
        assert!(short[3].left_out(&[])[0].starts_with("all lanes over 8 pages (16385 to 32768 positions"));
        assert!((0..=65).all(|n| passes(n).is_ok() == (1..=8).contains(&n)) && passes(9).unwrap_err().ends_with("runs 1 to 8 lanes, not 9"));
        let lines = experts::lines(&[true, false, false, true]);
        let word = |lane: usize, i: usize| u32::from_le_bytes(lines[128 * lane + 4 * i..][..4].try_into().unwrap());
        assert_eq!((lines.len(), [0, 1, 2, 3].map(|l| word(l, 1)), word(1, 0)), (512, [0, 1, 4, 0], 0));
    }

    /// Route words for the programs of a host test, where no plan has any memory.
    fn route_into(lib: &mut Library) -> Span {
        let words = Arena::hbm(PLAN_END - (1 << 30), crate::engine::direct_experts::routes::ROUTE_ARENA).unwrap().backing();
        lib.route_into(Routes::new(words));
        words
    }

    /// A call as a lane's step and that of one lane both have it, whose rotary tables go to the model's full
    /// context and whose caches lie as its layout has them.
    fn beside_one_lane(s: &String) -> String {
        match s.split_once(" [[") {
            _ if s.starts_with("direct_rows_") => "the slot words".into(),
            _ if s.starts_with("gdn_prepg") => "the convolution".into(),
            _ if s.starts_with("gdn_one") => "the recurrent layer".into(),
            Some((launch, _)) if s.starts_with("attn_rows") => launch.into(),
            _ => s.clone(),
        }
    }

    /// A step of one lane of the model that routes experts is, call for call, the step its one-lane
    /// programs run: the same kernels over the same sizes and the same walks of the products. The
    /// differences are the publisher of the slot words, which reads whose routes a lane takes, and the
    /// convolution, which names its sides here and takes both as one operand there.
    #[test]
    fn a_lane_with_routed_experts_runs_the_calls_of_one_lane() {
        use crate::engine::qwen3::direct::{layout::Views, step, tests::load_35b};
        let ctx = 2 * KV_CHUNK;
        for fp8 in [false, true] {
            let (gs, l) = load_35b(fp8, ctx.into(), false).unwrap();
            let slab = Arena::hbm(PLAN_BASE, l.bytes).unwrap().backing();
            let mut lib = Library::unread();
            let g = &gs.iter().find(|g| g.0 == 1).unwrap().1;
            let view = Views { whole: Some(step::pages::Reach::pages(1).unwrap()), ..l.bind(slab, 1, false).unwrap() };
            let parts = step::lower(g, view, &mut lib, Path::new(""), false).unwrap();
            let want: Vec<String> = parts.iter().flat_map(|p| p.told(&lib)).collect();

            let layout = built(&model_35b(fp8), 1, ctx, false).0;
            let mut lib = Library::unread();
            route_into(&mut lib);
            let slots = load_kernels(&mut lib.texts, &layout.dims, 1, (1, false), false, Path::new("")).unwrap();
            let steps = step_calls(&layout, &mut Loads(&mut lib, Path::new(""), &mut Taken::default()), 0, &slots, 1).unwrap();
            let got: Vec<String> = steps.iter().flat_map(|p| p.told(&lib)).collect();
            // (the first program of one lane also reads the scores, and the last calls are the readout's)
            let want: Vec<String> = want.iter().map(beside_one_lane).take(got.len()).collect();
            let got: Vec<String> = got.iter().map(beside_one_lane).collect();
            let other = want.iter().zip(&got).enumerate().find(|(_, (a, b))| a != b);
            assert!(other.is_none(), "fp8={fp8}: {other:?}");
            assert!(got.len() > 40 * 18);
        }
    }

    /// A lane alone that drafts gets both steps over its whole context first, and then both over each count
    /// that saves the most. (Drafted ones ahead of the others were tried on 2 lanes: up to 1 % less time a
    /// token with drafts and 16 to 18 % more without, against one lane.)
    #[test]
    fn a_lane_alone_that_drafts_gets_steps_of_both_kinds_in_turn() {
        let of = |counts: &[u32]| drafted_alone(counts).into_iter().map(|[rows, pages]| (rows, pages)).collect::<Vec<_>>();
        assert_eq!(of(&[1, 2, 4, 8, 16, 32]), [(8, 32), (1, 32), (8, 8), (1, 8), (8, 16), (1, 16), (8, 4), (1, 4)]);
        assert_eq!(of(&[1, 2, 4, 8, 16]), [(8, 16), (1, 16), (8, 4), (1, 4), (8, 8), (1, 8)]);
        // a short context has the step over all of it alone
        assert_eq!(of(&[1, 2]), [(8, 2), (1, 2)]);
    }

    /// Whole steps of routed lanes route every lane's experts once, write no byte twice or behind a call
    /// that read it, and are no longer than the SDK takes. One of a lane alone writes to what is its own
    /// and to the memory that nothing outlives a step in.
    #[test]
    fn whole_steps_of_routed_lanes_write_what_is_theirs() {
        for (fp8, lanes, ctx) in [(false, 2, 4096), (true, 4, 16_384), (true, 4, 262_144), (false, 8, 8192), (true, 3, 8192), (true, 5, 8192), (false, 7, 4096)] {
            let spec = model_35b(fp8);
            let (one, slab) = shared(&spec, ctx);
            let readers = readers(&spec, lanes, ctx);
            let plan = &Plan::of(&config(lanes, ctx), &spec, &one, &[], Tapped::of(Some(&readers))).unwrap()[0];
            let mut lib = Library::unread();
            route_into(&mut lib);
            let Loaded { plain, alone: [alone, _], words, .. } = plan.kernels(&mut lib, Path::new(""), None, &one).unwrap();
            // (a session has its words anywhere in the addresses of the plan, also where that has an expert's matrices)
            let mut near = Library::unread();
            let bank = &one.fields["L0_EW12"];
            let words_at = slab.subspan(bank.offset, bank.bytes).unwrap().subspan(0, crate::engine::direct_experts::routes::ROUTE_ARENA).unwrap();
            near.route_into(Routes::new(words_at));
            plan.kernels(&mut near, Path::new(""), None, &one).unwrap();
            assert_eq!(near.texts.programs.len(), lib.texts.programs.len());
            let layout = &plan.drawn;
            let whole = |layout: &Q3BatchLayout, slots: &Slots, parity: usize, pages: u32| {
                let steps = step_calls(layout, &mut Staged(&lib.texts.programs, &words), parity, slots, pages).unwrap();
                assert_eq!(steps.iter().map(Section::routed).sum::<u32>(), 40 * 16 * layout.lanes, "{pages} pages");
                // (a drafter like this would be refused)
                assert!(drafts::names_no_routes(steps.iter()).is_err() && drafts::names_no_routes(steps.iter().filter(|p| p.routed() == 0)).is_ok());
                let sizes: Vec<usize> = steps.iter().map(Section::len).collect();
                assert!(sizes.iter().all(|&n| n <= MAX_CALLS) && sizes.windows(2).all(|w| w[0] + w[1] > MAX_CALLS), "{lanes} lanes over {pages} pages: {sizes:?}");
                steps
            };
            let ran = |of: &Section| of.parts().0.iter().map(|c| ends(&lib.texts, c)).collect::<Vec<_>>();
            // (the state of a chunk and the convolution's rows aside, which a step moves on)
            let held: Vec<(u64, u64)> = layout.layers.iter().flat_map(|l| l.chunks.iter().flatten()).map(|s| (s.address(), s.bytes())).collect();
            for (&pages, parity) in plan.views.iter().flat_map(|p| [(p, 0), (p, 1)]) {
                let mut seen: std::collections::BTreeMap<u64, u64> = Default::default();
                for [reads, writes] in whole(layout, &plain, parity, pages).iter().flat_map(ran) {
                    for w in writes.iter().filter(|w| held.iter().all(|h| !meet(*h, **w))) {
                        let before = seen.range(..w.0 + w.1).next_back();
                        assert!(before.is_none_or(|(at, n)| at + n <= w.0), "a second write, or one behind a read: parity {parity}, {pages} pages");
                    }
                    for (at, n) in reads.into_iter().chain(writes) {
                        let n = n.max(seen.get(&at).copied().unwrap_or(0));
                        seen.insert(at, n);
                    }
                }
            }
            let range = |s: Span| (s.address(), s.bytes());
            let inside = |a: (u64, u64), b: &(u64, u64)| b.0 <= a.0 && a.0 + a.1 <= b.0 + b.1;
            let (radar, probe) = (readers.radar_unit().unwrap(), readers.probe_unit().unwrap());
            for lane in 0..lanes as usize {
                let own = layout.alone(lane).unwrap();
                let (scores, all) = (own.logits_out, layout.logits_out);
                assert_eq!((scores.address() - all.address(), scores.bytes() * u64::from(lanes)), (lane as u64 * scores.bytes(), all.bytes()));
                // (the readers find a lone lane's rows where they look for them)
                let row = u64::from(layout.dims.hidden) * 2;
                assert_eq!(own.kept_queries(radar), Some(vec![layout.kept_queries(radar).unwrap()[lane]]));
                assert_eq!(own.kept_rows(probe).unwrap(), layout.kept_rows(probe).unwrap().subspan(lane as u64 * row, row).unwrap());
                let mut mine = vec![range(layout.area), range(scores), range(own.argmax_out), range(own.kept_rows(probe).unwrap()), range(own.kept_queries(radar).unwrap()[0])];
                for ly in &layout.layers {
                    mine.extend([&ly.k_cache, &ly.v_cache].into_iter().chain(&ly.chunks).chain(&ly.cs_bank).filter_map(|all| all.get(lane)).map(|s| range(*s)));
                }
                for (&pages, parity) in plan.alone.iter().chain(plan.more.iter().map(|x| &x[1])).flat_map(|p| [(p, 0), (p, 1)]) {
                    let mut steps = whole(&own, &alone, parity, pages);
                    steps.push(ending(&own, &Staged(&lib.texts.programs, &words), &alone).unwrap());
                    for w in steps.iter().flat_map(ran).flat_map(|[_, w]| w) {
                        assert!(mine.iter().any(|m| inside(w, m)), "lane {lane} alone writes past its own memory");
                    }
                }
            }
        }
    }

    /// The mixture with its DFlash2 drafter.
    fn drafting_35b(ctx: u32) -> Proposals {
        Proposals::Drafter { draft: "d".into(), block: dflash2_35b(ctx.into()) }
    }

    /// A lane of a steered load that steps alone, over one row or its drafts, is steered once, by its own dose
    /// and from and to its own rows, where the displays and its drafter look for them. A load without a drafter
    /// has such steps too.
    #[test]
    fn a_steered_lane_alone_steps_by_its_own_dose() {
        std::thread::scope(|s| for (fp8, lanes, ctx, at, drafts) in [(true, 2, 8192, 20, true), (false, 3, 8192, 20, true), (true, 4, 16_384, 23, true), (true, 7, 4096, 39, true), (true, 4, 16_384, 20, false)] { s.spawn(move || {
            let spec = model_35b(fp8);
            let (gs, one, _) = steered_by(&if drafts { drafting_35b(ctx) } else { Proposals::Plain }, &spec, ctx, at);
            let plan = &Plan::of(&config(lanes, ctx), &spec, &one, if drafts { &gs } else { &[] }, Tapped { output: Some(at), ..Tapped::default() }).unwrap()[0];
            assert!(plan.dims.whole && plan.lone() && plan.takes_turns() == drafts);
            let mut lib = Library::unread();
            route_into(&mut lib);
            let Loaded { plain, words, alone, .. } = plan.kernels(&mut lib, Path::new(""), drafts.then(|| drafting_step(&gs).unwrap()), &one).unwrap();
            let steers = |steps: &[Section]| -> Vec<Vec<Span>> {
                let of = |c: &Call| match c { Call::Kernel(slot, args) if lib.texts.programs[*slot].file == crate::engine::direct_steer::STEER_KERNEL.file => Some(args.iter().map(|a| a.buffer).collect()), _ => None };
                steps.iter().flat_map(|p| p.parts().0).filter_map(of).collect()
            };
            let (pages, range) = (ctx / KV_CHUNK, |s: Span| (s.address(), s.bytes()));
            let all = plan.drawn.steer.unwrap();
            let shared = step_calls(&plan.drawn, &mut Staged(&lib.texts.programs, &words), 0, &plain, pages).unwrap();
            assert_eq!(steers(&shared), [vec![all.pre_buf, all.spans.r, all.spans.doses, all.post_buf]]);
            for (form, layout) in plan.drawn.forms().enumerate() {
                let of = layout.steer.unwrap();
                let row = u64::from(layout.each * layout.dims.hidden) * 2;
                for lane in 0..lanes as usize {
                    let part = |s: Span| s.subspan(lane as u64 * row, row).unwrap();
                    let own = layout.alone(lane).unwrap();
                    let st = own.steer.unwrap();
                    assert_eq!(own.kept_rows(at as u64), Some(part(of.pre_buf)), "where the readers look");
                    for parity in [0, 1] {
                        let steps = step_calls(&own, &mut Staged(&lib.texts.programs, &words), parity, &alone[form], pages).unwrap();
                        assert_eq!(steers(&steps), [vec![part(of.pre_buf), of.spans.r, all.spans.lane_dose(lane).unwrap(), part(of.post_buf)]], "lane {lane}, {} rows", layout.each);
                        // each buffer of the steering is written once, and none of another lane's
                        let buffers = [of.zeros, of.pre_buf, of.post_buf, of.discard_h, of.discard_h8].map(range);
                        let wrote: Vec<_> = steps.iter().flat_map(|p| p.parts().0).flat_map(|c| ends(&lib.texts, c)[1].clone()).filter(|w| buffers[..if fp8 { 5 } else { 4 }].iter().any(|b| meet(*b, *w))).collect();
                        let mut want = vec![range(st.pre_buf), range(st.discard_h), range(st.post_buf)];
                        if fp8 && wrote.len() > 3 { want.push(range(st.discard_h8)); }
                        let sorted = |mut v: Vec<(u64, u64)>| { v.sort(); v };
                        assert_eq!(sorted(wrote), sorted(want), "lane {lane}, {} rows", layout.each);
                    }
                }
            }
        }); });
    }

    /// Before a lane's own step the others keep the row they go on behind, for theirs.
    #[test]
    fn a_step_of_one_lane_leaves_the_others_the_row_they_kept() {
        let mut lanes: Vec<OwnDrafts> = [3, 5, 7].map(|kept| OwnDrafts { kept, ..OwnDrafts::default() }).into();
        let mut told = |only| {
            let mut words = vec![];
            kept_words(&mut lanes, only, &mut words);
            assert_eq!(words.len(), 3 * direct_lane_drafts::LINE);
            words.chunks(direct_lane_drafts::LINE).map(|w| w[0]).collect::<Vec<_>>()
        };
        assert_eq!(told(Some(0)), [3, 5, 7]);
        assert_eq!(told(Some(2)), [0, 5, 7]);
        assert_eq!(told(None), [0, 5, 0]);
        assert_eq!(told(None), [0; 3]);
    }

    /// Routed lanes with a drafter share the whole steps of a load without one, and each verifies its drafts
    /// in a step of its own over the whole context, which is billed. Behind those offers come the ones with a
    /// step for the drafts of all lanes. A steered load has the same offers and takes the same one.
    #[test]
    fn lanes_that_draft_share_the_steps_of_lanes_that_do_not() {
        // (what each load takes: turns or the split form, and its shared views)
        let loads: [(bool, u32, u32, bool, &[u32]); 10] = [
            (true, 2, 262_144, true, &[1, 2, 4, 8, 16, 32, 64]), (true, 4, 262_144, true, &[4, 8, 16, 64]),
            (true, 8, 262_144, false, &[1, 2, 4, 8, 16, 64]), (true, 8, 131_072, true, &[4, 8, 16, 32]),
            (true, 8, 65_536, true, &[4, 8, 16]), (true, 4, 65_536, true, &[1, 2, 4, 8, 16]),
            (false, 2, 262_144, true, &[1, 2, 4, 8, 16, 32, 64]), (true, 8, 8192, true, &[1, 2]),
            (false, 4, 65_536, true, &[1, 2, 4, 8, 16]), (false, 6, 16_384, true, &[1, 2, 4]),
        ];
        std::thread::scope(|s| for (fp8, lanes, ctx, turns, views) in loads { s.spawn(move || {
            let (spec, source) = (model_35b(fp8), drafting_35b(ctx));
            let (gs, one, _) = shared_by(&source, &spec, ctx);
            let offers = Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::default()).unwrap();
            let bare = shared(&spec, ctx).0;
            let plain = &Plan::of(&config(lanes, ctx), &spec, &bare, &[], Tapped::default()).unwrap()[0];
            let all = ctx / KV_CHUNK;
            let whole = offers.iter().take_while(|p| p.dims.whole).count();
            let told: Vec<_> = offers.iter().map(|p| (p.dims.whole, p.views.clone(), p.commands.command_pages, (p.total() - p.bytes[0]) >> 20)).collect();
            eprintln!("fp8={fp8}, {lanes} lanes of {ctx}: {told:?}");
            assert!(whole > 0 && whole < offers.len() && offers[whole..].iter().all(|p| !p.dims.whole && p.turns.is_empty()));
            assert_eq!((&offers[0].views, offers[0].turns.clone(), offers[0].more[0]), (&plain.views, vec![all], [1, all]));
            for of in [&offers[..whole], &offers[whole..]] {
                assert!(of.windows(2).all(|w| w[1].commands.command_pages < w[0].commands.command_pages), "fewer pages from offer to offer");
            }
            for p in &offers[..whole] {
                assert!(!p.drawn.rounds() && p.lone() && p.views.last() == Some(&all) && p.drafts.as_ref().unwrap().views.is_empty());
                assert!(p.views.len() == plain.views.len() || p.views.iter().all(|&n| n >= ALONE_FROM.min(all)), "the shortest views go first");
                assert!(p.views[0] <= ALONE_FROM && p.views.windows(2).all(|w| w[1] <= 8 * w[0]), "{:?}: a short chat reads the whole context", p.views);
            }
            // what a load takes: turns wherever their views fit, at the least cost to the prompts, and else split
            // steps (with the room for commands that the server's profile gives several lanes)
            let wide = MAX_COMPACT_WIDE_SHARED_BYTES - MAX_COMPACT_SHARED_BYTES;
            for shown in [false, true].into_iter().filter(|shown| !shown || (lanes, ctx) == (4, 262_144)) {
                let taps = shown.then(|| readers(&spec, lanes, ctx));
                let plans = Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::of(taps.as_ref())).unwrap();
                let (choice, plan) = runtime::lanes_beside(&spec, &one, false, None, taps.as_ref(), plans.into_iter().map(|p| Plan { wide, ..p }).collect()).unwrap();
                eprintln!("fp8={fp8}, {lanes} lanes of {ctx}, displays {shown}: turns {}, {:?}, {} pages billed, {} in all", plan.takes_turns(), plan.views, plan.commands.command_pages, choice.plan.shared_bytes() / 4096);
                assert_eq!((plan.takes_turns(), &plan.views[..]), (turns, views), "fp8={fp8}, {lanes} lanes of {ctx}, displays {shown}");
            }
            // (and one that steers has the same offers, for a few pages more, and takes the same one)
            let (gs, one, _) = steered_by(&source, &spec, ctx, 20);
            let steered = Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::default()).unwrap();
            let form = |p: &Plan| (p.dims.whole, p.views.clone(), p.turns.clone(), p.more.clone(), p.alone.clone());
            assert!(steered.iter().map(form).eq(offers.iter().map(form)));
            let more: Vec<usize> = steered.iter().zip(&offers).map(|(s, p)| s.commands.command_pages - p.commands.command_pages).collect();
            let (choice, plan) = runtime::lanes_beside(&spec, &one, false, None, None, steered.into_iter().map(|p| Plan { wide, ..p }).collect()).unwrap();
            eprintln!("fp8={fp8}, {lanes} lanes of {ctx}, steered: turns {}, {:?}, {more:?} pages more, {} billed, {} in all", plan.takes_turns(), plan.views, plan.commands.command_pages, choice.plan.shared_bytes() / 4096);
            assert_eq!((plan.takes_turns(), &plan.views[..]), (turns, views), "fp8={fp8}, {lanes} lanes of {ctx}, steered");
            // (nor do they take the memory of a step for the drafts of all lanes)
            assert!(offers[0].total() < offers[whole].total());
            // a lane's own drafted step has room in the memory of the shared ones
            let need = |of: &Q3BatchLayout| { let own = of.alone(0).unwrap(); own.layered.len() };
            offers[0].drawn.forms().for_each(|of| assert_eq!(need(of), offers[0].dims.layers() + 1));
        }); });
    }

    /// Every number of lanes from one to the limit has programs for its shared steps, for its drafts and for
    /// each lane alone, in both weight formats; any other is refused with the limit. None panics.
    #[test]
    fn every_number_of_routed_lanes_has_programs_or_is_refused() {
        let ctx = 4096;
        std::thread::scope(|s| for fp8 in [false, true] { s.spawn(move || {
            let (spec, source) = (model_35b(fp8), drafting_35b(ctx));
            let (gs, one, _) = shared_by(&source, &spec, ctx);
            let bare = shared(&spec, ctx).0;
            for lanes in 0..=9 {
                let what = format!("fp8={fp8}, {lanes} lanes");
                if !(1..=8).contains(&lanes) {
                    assert!(passes(lanes).unwrap_err().ends_with(&format!("runs 1 to 8 lanes, not {lanes}")), "{what}");
                    continue;
                }
                let lanes = lanes as u32;
                let (with, without) = (Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::default()), Plan::of(&config(lanes, ctx), &spec, &bare, &[], Tapped::default()));
                let (with, without) = (with.unwrap(), without.unwrap());
                assert!(lanes == 1 || with[0].lone() && without[0].lone(), "{what}: a lane alone has steps of its own");
                for (plan, one, drafts) in with.iter().map(|p| (p, &one, true)).chain(without.iter().map(|p| (p, &bare, false))) {
                    let mut lib = Library::unread();
                    route_into(&mut lib);
                    let g = drafts.then(|| drafting_step(&gs).unwrap());
                    let Loaded { plain, wide, words, alone } = plan.kernels(&mut lib, Path::new(""), g, one).unwrap_or_else(|e| panic!("{what}, drafts {drafts}: {e}"));
                    let staged = &mut Staged(&lib.texts.programs, &words);
                    let mut routed = |layout: &Q3BatchLayout, slots: &Slots| -> u32 {
                        let of_layer = |l| layer_calls(layout, staged, l, 0, slots, 1).unwrap_or_else(|e| panic!("{what}, layer {l}: {e}"));
                        (0..plan.dims.layers()).flat_map(of_layer).map(|p| p.routed()).sum()
                    };
                    let words_of = |rows: u32| 40 * experts::pass(rows).route_words() as u32;
                    if plan.dims.whole {
                        assert_eq!(step_calls(&plan.drawn, &mut Staged(&lib.texts.programs, &words), 1, &plain, 1).unwrap().iter().map(Section::routed).sum::<u32>(), words_of(lanes), "{what}");
                    } else {
                        assert_eq!(routed(&plan.drawn, &plain), words_of(lanes), "{what}");
                    }
                    if let Some(wide) = &wide {
                        assert_eq!(routed(&plan.drawn.drafting.as_ref().unwrap().wide, wide), words_of(EACH * lanes), "{what}, their drafts");
                    }
                    for (form, layout) in plan.drawn.forms().enumerate().filter(|_| plan.dims.whole && plan.lone()) {
                        let own = layout.alone(lanes as usize - 1).unwrap();
                        let steps = step_calls(&own, &mut Staged(&lib.texts.programs, &words), 0, &alone[form], 1).unwrap();
                        assert_eq!(steps.iter().map(Section::routed).sum::<u32>(), words_of(layout.each), "{what}, the last one alone");
                    }
                }
            }
        }); });
    }

    /// Steps that verify the drafts of routed lanes route each of their rows in every layer, by a line of its
    /// own, and their plan has every view for them. A lane alone has whole steps of one row and of its drafts,
    /// which go on behind the row it kept and write to what is its own and to the memory that nothing outlives
    /// a step in.
    #[test]
    fn routed_lanes_verify_their_drafts_in_one_pass() {
        for (fp8, lanes, ctx) in [(true, 2, 262_144), (true, 4, 16_384), (false, 8, 8192), (true, 3, 8192), (true, 6, 8192), (false, 7, 4096)] {
            let (spec, source) = (model_35b(fp8), drafting_35b(ctx));
            let (gs, one, _) = shared_by(&source, &spec, ctx);
            let plans = |lanes| Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::default());
            assert!(plans(9).err().unwrap().to_string().contains("9 lanes with a drafter: up to 8"));
            let offers = plans(lanes).unwrap();
            let split = offers.iter().position(|p| !p.dims.whole).unwrap();
            assert!(offers[split..].iter().all(|p| !p.dims.whole && p.alone.is_empty() && p.drafts.as_ref().unwrap().views.last() == Some(&(ctx / KV_CHUNK))));
            for plan in [&offers[split], &offers[0]] {
            let mut lib = Library::unread();
            route_into(&mut lib);
            let Loaded { plain, wide, words, alone } = plan.kernels(&mut lib, Path::new(""), Some(drafting_step(&gs).unwrap()), &one).unwrap();
            let dl = plan.drawn.drafting.as_ref().unwrap();
            let layers = |layout: &Q3BatchLayout, slots: &Slots| -> Vec<Section> {
                (0..plan.dims.layers()).flat_map(|l| layer_calls(layout, &mut Staged(&lib.texts.programs, &words), l, 0, slots, 1).unwrap()).collect()
            };
            assert_eq!(wide.is_some(), plan.turns.is_empty());
            for (layout, slots) in wide.iter().flat_map(|wide| [(&*plan.drawn, &plain), (&dl.wide, wide)]) {
                assert_eq!(layers(layout, slots).iter().filter(|p| p.routed() > 0).count(), 40, "a pass a layer");
                let e = layout.work.experts.as_ref().unwrap();
                assert_eq!((e.lines.address(), e.lines.bytes()), (plan.drawn.lines.unwrap().address(), 128 * u64::from(layout.rows())));
                assert_eq!(e.sum.bytes(), 4096 * u64::from(layout.rows()));
            }
            let range = |s: Span| (s.address(), s.bytes());
            let inside = |a: (u64, u64), b: &(u64, u64)| b.0 <= a.0 && a.0 + a.1 <= b.0 + b.1;
            let own_steps: Vec<[u32; 2]> = plan.turns.iter().map(|&n| [EACH, n]).chain(plan.more.iter().copied()).collect();
            assert_eq!(own_steps[..2], [[EACH, ctx / KV_CHUNK], [1, ctx / KV_CHUNK]]);
            for (form, layout) in plan.drawn.forms().enumerate() {
                assert_eq!((form, layout.each), (usize::from(layout.each > 1), [1, EACH][form]));
                for lane in 0..lanes as usize {
                    let own = layout.alone(lane).unwrap();
                    assert_eq!((own.rows(), own.kept_rows_of(0), own.cursors[0]), (layout.each, plan.drawn.kept_rows_of(lane), plan.drawn.cursors[lane]));
                    let mut mine = vec![range(layout.area), range(own.logits_out), range(own.argmax_out)];
                    assert_eq!(own.logits_out.address(), layout.logits_out.address() + lane as u64 * own.logits_out.bytes());
                    for &l in plan.drafts.iter().flat_map(|d| &d.ends.taps).filter(|_| form == 1) {
                        // (its drafter finds the rows where a step of all lanes leaves them)
                        let (all, rows) = (layout.kept_rows(l as u64).unwrap(), own.kept_rows(l as u64).unwrap());
                        assert_eq!(rows, all.subspan(lane as u64 * rows.bytes(), all.bytes() / u64::from(lanes)).unwrap());
                        mine.push(range(rows));
                    }
                    for ly in &layout.layers {
                        mine.extend([&ly.k_cache, &ly.v_cache].into_iter().chain(&ly.chunks).chain(&ly.cs_bank).filter_map(|all| all.get(lane)).map(|s| range(*s)));
                    }
                    for ([_, pages], parity) in own_steps.iter().filter(|x| x[0] == layout.each).flat_map(|x| [(*x, 0), (*x, 1)]) {
                        let staged = &mut Staged(&lib.texts.programs, &words);
                        let mut steps = step_calls(&own, staged, parity, &alone[form], pages).unwrap();
                        assert_eq!(steps.iter().filter(|p| p.routed() > 0).count(), steps.len());
                        if !scores_inside(&own) {
                            steps.push(ending(&own, staged, &alone[form]).unwrap());
                        }
                        assert_eq!(steps.iter().flat_map(|p| p.parts().0).flat_map(|c| ends(&lib.texts, c)[1].clone()).filter(|w| *w == range(own.argmax_out)).count(), 1, "the best tokens once");
                        for w in steps.iter().flat_map(|p| p.parts().0).flat_map(|c| ends(&lib.texts, c)[1].clone()) {
                            assert!(mine.iter().any(|m| inside(w, m)), "lane {lane} alone, {} rows, writes past its own memory", layout.each);
                        }
                    }
                }
            }
            }
        }
    }

    /// With the observatory on, the readers of a lane's own step, of one row or of its drafts, find the
    /// routes where that step writes them, which is not where a step of all lanes leaves those of its drafts.
    #[test]
    fn the_readers_of_a_drafted_step_alone_find_its_own_routes() {
        let (lanes, ctx) = (2, 8192);
        let (spec, source) = (model_35b(true), drafting_35b(ctx));
        let (gs, one, _) = shared_by(&source, &spec, ctx);
        let tapped = Tapped { all: true, ..Tapped::default() };
        let offers = Plan::of(&config(lanes, ctx), &spec, &one, &gs, tapped).unwrap();
        for plan in [&offers[0], offers.iter().find(|p| !p.dims.whole).unwrap()] {
        let mut lib = Library::unread();
        route_into(&mut lib);
        let Loaded { words, alone, .. } = plan.kernels(&mut lib, Path::new(""), Some(drafting_step(&gs).unwrap()), &one).unwrap();
        let layers = plan.dims.layers();
        for (form, layout) in plan.drawn.forms().enumerate() {
            let told = plan.drawn.routes_alone(layout.each).unwrap();
            assert_eq!(told.len(), layers);
            // (whole steps have the same memory, one behind the other; no step of all lanes verifies drafts there)
            let shared = |l: usize| layout.kept_routes(l as u64);
            assert!((0..layers).all(|l| if plan.dims.whole { shared(l).is_some() == (form == 0) } else { !shared(l).unwrap().overlaps(told[l]) }), "the routes of a step of all lanes");
            for lane in 0..lanes as usize {
                let steps = step_calls(&layout.alone(lane).unwrap(), &mut Staged(&lib.texts.programs, &words), 0, &alone[form], ctx / KV_CHUNK).unwrap();
                let written: Vec<Span> = steps.iter().flat_map(|p| p.parts().0).filter_map(|c| match c {
                    Call::Kernel(slot, args) if *slot == alone[form][ROUTE] => Some(args[2].buffer),
                    _ => None,
                }).collect();
                assert_eq!(written, told, "lane {lane}, {} rows", layout.each);
            }
        }
        assert!(plan.drawn.routes_alone(3).is_err());
        }
    }

    /// The step that verifies the drafts of a lane alone is, call for call, the one of one lane, its scores in
    /// the same program. That one also counts the accepted drafts on the card.
    #[test]
    fn a_lone_lane_verifies_its_drafts_with_the_calls_of_one_lane() {
        use crate::engine::qwen3::direct::{layout::Views, step};
        let ctx = 16_384;
        for fp8 in [false, true] {
            let (spec, source) = (model_35b(fp8), drafting_35b(ctx));
            let (gs, one, slab) = shared_by(&source, &spec, ctx);
            let g = drafting_step(&gs).unwrap();
            let mut lib = Library::unread();
            let view = Views { whole: Some(step::pages::Reach::pages(4).unwrap()), ..one.bind(slab, EACH, false).unwrap() };
            let mut want = step::lower(g, view, &mut lib, Path::new(""), false).unwrap()[0].told(&lib);
            assert!(want.pop().unwrap().starts_with("accept_t"));
            let plan = &Plan::of(&config(2, ctx), &spec, &one, &gs, Tapped::default()).unwrap()[0];
            let mut lib = Library::unread();
            route_into(&mut lib);
            let Loaded { alone, words, .. } = plan.kernels(&mut lib, Path::new(""), Some(g), &one).unwrap();
            let own = plan.drawn.of_rows(EACH).unwrap().alone(1).unwrap();
            let steps = step_calls(&own, &mut Staged(&lib.texts.programs, &words), 0, &alone[1], 4).unwrap();
            assert!(steps.len() == 1 && scores_inside(&own) && !scores_inside(&plan.drawn.alone(1).unwrap()));
            let got: Vec<String> = steps[0].told(&lib).iter().map(beside_one_lane).collect();
            let want: Vec<String> = want.iter().map(beside_one_lane).collect();
            let other = want.iter().zip(&got).enumerate().find(|(_, (a, b))| a != b);
            assert!(other.is_none() && want.len() == got.len(), "fp8={fp8}: {other:?}, {} and {} calls", want.len(), got.len());
        }
    }

    /// The SDK takes every program of the routed lanes that draft, for both kinds of step, within the bill.
    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_sdk_takes_the_steps_of_routed_lanes_that_draft() {
        use super::super::step::host::Host;
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        let dir = Path::new(&dir);
        std::thread::scope(|s| {
            // (FP8 weights with FP8 values, and with BF16 ones; without and with rows for the readers; the layer that is steered)
            let steered = [(true, false, true, 2, 262_144, 20), (true, true, true, 2, 262_144, 20), (true, false, true, 4, 65_536, 20), (true, true, true, 4, 65_536, 23), (false, true, false, 3, 16_384, 20)];
            let plain = [(true, false, false, 2, 262_144), (true, true, true, 2, 262_144), (true, false, true, 4, 262_144), (true, true, true, 4, 65_536), (true, false, false, 8, 131_072), (true, true, true, 8, 65_536), (true, true, true, 8, 8192), (false, true, true, 4, 65_536), (true, false, true, 3, 65_536), (true, true, true, 5, 16_384), (false, true, false, 6, 16_384), (true, false, false, 7, 32_768)];
            for (fp8, bf16, shown, lanes, ctx, layer) in plain.map(|(a, b, c, d, e)| (a, b, c, d, e, None)).into_iter().chain(steered.map(|(a, b, c, d, e, l)| (a, b, c, d, e, Some(l)))) {
                s.spawn(move || {
                    let (spec, source) = (ModelSpec { bf16_values: bf16, ..model_35b(fp8) }, drafting_35b(ctx));
                    let (gs, one, slab) = layer.map_or_else(|| shared_by(&source, &spec, ctx), |l| steered_by(&source, &spec, ctx, l));
                    let g = drafting_step(&gs).unwrap();
                    let taps = shown.then(|| readers(&spec, lanes, ctx));
                    let offers = Plan::of(&config(lanes, ctx), &spec, &one, &gs, Tapped::of(taps.as_ref())).unwrap();
                    for plan in [&offers[0], offers.iter().find(|p| !p.dims.whole).unwrap()] {
                    let mut lib = Library::new();
                    let arena = |at: u64, bytes| Arena::hbm(PLAN_END - (at << 20), bytes).unwrap().backing();
                    let slab = Arena::hbm(slab.address() + (5 << 20), slab.bytes()).unwrap().backing();
                    let tables = Arena::hbm((slab.address() + slab.bytes()).next_multiple_of(256 << 20), 512 << 10).unwrap().backing();
                    let routes = Arena::hbm(tables.address() + tables.bytes(), crate::engine::direct_experts::routes::ROUTE_ARENA).unwrap().backing();
                    let own = Arena::hbm(routes.address() + routes.bytes(), plan.total()).unwrap().backing();
                    lib.route_into(Routes::new(routes));
                    let Loaded { plain, wide, words, alone } = plan.kernels(&mut lib, dir, Some(g), &one).unwrap();
                    let places = own.subspan(0, places_bytes(one.attend(), plan.widest())).unwrap();
                    let all = &plan.placed(own, &one, slab, places).unwrap();
                    let (dl, of) = (all.drafting.as_ref().unwrap(), plan.drafts.as_ref().unwrap());
                    let mut drafter = vec![];
                    for lane in 0..lanes as usize {
                        let (parts, heads) = drafts::lower(g, &one, slab, &dl.wide, &dl.seats, &of.ends.taps, lane, &mut lib, dir).unwrap();
                        drafter.extend(parts.into_iter().chain(heads));
                    }
                    let commands = Arena::hbm(PLAN_BASE - (3 << 28), 224 << 20).unwrap().backing();
                    let host = Host::new(&lib, &[slab, own, routes], arena(512, 1024 * g2cf_exec::tpc::KERNEL_BYTES), commands).unwrap();
                    // (the steps of a lane alone take what command pages the load leaves: no more than the formula says)
                    let mut told = [0; 3];
                    let mut over = vec![];
                    let own_steps: Vec<[u32; 2]> = plan.turns.iter().map(|&n| [EACH, n]).chain(plan.more.iter().copied()).collect();
                    for (lane, &[rows, pages]) in (0..lanes as usize).flat_map(|lane| own_steps.iter().map(move |x| (lane, x))) {
                        let of = all.of_rows(rows).unwrap().alone(lane).unwrap();
                        let mut sum = [0; 2];
                        for parity in [0, 1] {
                            for part in step_calls(&of, &mut Staged(&lib.texts.programs, &words), parity, &alone[usize::from(rows > 1)], pages).unwrap() {
                                let what = format!("fp8={fp8}, {lanes} lanes of {ctx}, lane {lane} alone, {rows} rows over {pages} pages, {} calls", part.len());
                                let nodes = host.check(&part).unwrap_or_else(|e| panic!("{what}: edges: {e}"));
                                assert!(nodes.iter().map(|n| n.after.len()).max().unwrap() <= WAITS, "{what}");
                                sum[0] += host.encoded(&nodes, tables).unwrap_or_else(|e| panic!("{what}: {e}"));
                                sum[1] += command_pages(&part);
                            }
                        }
                        if lane == 0 { eprintln!("fp8={fp8}, {lanes} lanes of {ctx}, steered {layer:?}, a lane alone, {rows} rows over {pages} pages: {sum:?} command pages, formula"); }
                        if sum[0] > sum[1] { over.push(format!("lane {lane}, {rows} rows over {pages}: {sum:?}")); }
                        if plan.turns.contains(&pages) && rows > 1 { told[1] += sum[0]; }
                    }
                    assert!(over.is_empty(), "fp8={fp8}, bf16 values {bf16}, {lanes} lanes of {ctx}: {over:#?}");
                    let mut take = |kind: usize, what: String, part: &Section| {
                        let nodes = host.check(part).unwrap_or_else(|e| panic!("{what}: edges: {e}"));
                        let most = nodes.iter().map(|n| n.after.len()).max().unwrap();
                        assert!(most <= WAITS, "{what}: {most} waits");
                        let taken = host.encoded(&nodes, tables).unwrap_or_else(|e| panic!("{what}: {e}"));
                        if part.routed() > 0 { assert!(taken <= command_pages(part), "{what}: {taken} pages of {}", command_pages(part)); }
                        told[kind] += taken;
                    };
                    drafter.iter().for_each(|p| take(2, "the drafters".into(), p));
                    for (&pages, parity) in plan.views.iter().filter(|_| plan.dims.whole).flat_map(|p| [(p, 0), (p, 1)]) {
                        for part in step_calls(all, &mut Staged(&lib.texts.programs, &words), parity, &plain, pages).unwrap() {
                            take(0, format!("fp8={fp8}, {lanes} lanes of {ctx}, a whole step over {pages} pages, {} calls", part.len()), &part);
                        }
                    }
                    for (kind, layout, slots, views) in wide.iter().flat_map(|wide| [(0, all, &plain, &plan.views), (1, &dl.wide, wide, &of.views)]) {
                        for (l, full) in plan.dims.full.iter().enumerate() {
                            for (&pages, parity) in views[..if *full { views.len() } else { 1 }].iter().flat_map(|p| [(p, 0), (p, 1)]).filter(|x| !*full || x.1 == 0) {
                                for part in layer_calls(layout, &mut Staged(&lib.texts.programs, &words), l, parity, slots, pages).unwrap() {
                                    take(kind, format!("fp8={fp8}, {lanes} lanes of {ctx}, T{} L{l} P{pages}, {} calls", layout.each, part.len()), &part);
                                }
                            }
                        }
                    }
                    let (took, billed) = (told.iter().sum::<usize>(), plan.commands.command_pages);
                    eprintln!("fp8={fp8}, {lanes} lanes of {ctx}, BF16 values {bf16}, readers {shown}, whole={}: {told:?} command pages of the steps, those that verify and the drafters, {billed} billed; {:.2} GiB for the drafts", plan.dims.whole, plan.draft_bytes() as f64 / (1u64 << 30) as f64);
                    assert!(took <= billed, "{took} pages of {billed}");
                    }
                });
            }
        });
    }

    /// The SDK takes every program of a step of routed lanes, over every view and for a lane alone, within
    /// the bill.
    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_sdk_takes_the_steps_of_routed_lanes() {
        use super::super::step::host::Host;
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        let loads = [(true, false, 2, 262_144), (true, true, 2, 262_144), (true, false, 4, 262_144), (false, true, 4, 65_536), (false, true, 2, 262_144), (true, false, 8, 16_384), (true, true, 8, 16_384), (true, true, 3, 65_536), (false, true, 3, 16_384), (true, false, 5, 16_384), (false, true, 6, 16_384), (true, true, 7, 16_384)];
        std::thread::scope(|s| {
            for (fp8, bf16, lanes, ctx) in loads {
                let dir = Path::new(&dir);
                s.spawn(move || {
                    let spec = ModelSpec { bf16_values: bf16, ..model_35b(fp8) };
                    let (one, slab) = shared(&spec, ctx);
                    let taps = bf16.then(|| readers(&spec, lanes, ctx));
                    let plan = &Plan::of(&config(lanes, ctx), &spec, &one, &[], Tapped::of(taps.as_ref())).unwrap()[0];
                    let mut lib = Library::new();
                    let arena = |at: u64, bytes| Arena::hbm(PLAN_END - (at << 20), bytes).unwrap().backing();
                    // (the buffers of a load as a session gives them out, close together and not where the plan
                    // has them: a call that names memory outside them is refused here)
                    let slab = Arena::hbm(slab.address() + (5 << 20), slab.bytes()).unwrap().backing();
                    // (its run tables and route words in one window of 256 MiB)
                    let tables = Arena::hbm((slab.address() + slab.bytes()).next_multiple_of(256 << 20), 512 << 10).unwrap().backing();
                    let routes = Arena::hbm(tables.address() + tables.bytes(), crate::engine::direct_experts::routes::ROUTE_ARENA).unwrap().backing();
                    let own = Arena::hbm(routes.address() + routes.bytes(), plan.total()).unwrap().backing();
                    lib.route_into(Routes::new(routes));
                    let Loaded { plain, alone: [alone, _], words, .. } = plan.kernels(&mut lib, dir, None, &one).unwrap();
                    let places = own.subspan(0, places_bytes(one.attend(), plan.widest())).unwrap();
                    let all = &plan.placed(own, &one, slab, places).unwrap();
                    // (commands lie in window 5 of the scheduler, below everything else)
                    let commands = Arena::hbm(PLAN_BASE - (3 << 28), 224 << 20).unwrap().backing();
                    let host = Host::new(&lib, &[slab, own, routes], arena(512, 1024 * g2cf_exec::tpc::KERNEL_BYTES), commands).unwrap();
                    let own: Vec<_> = (0..lanes as usize).map(|lane| all.alone(lane).unwrap()).collect();
                    let mut over: Vec<String> = vec![];
                    let steps = plan.views.iter().map(|v| (all, &plain, v)).chain(own.iter().flat_map(|own| plan.alone.iter().chain(plan.more.iter().map(|x| &x[1])).map(move |v| (own, v))).map(|(own, v)| (own, &alone, v)));
                    for ((layout, slots, &pages), parity) in steps.flat_map(|s| [(s, 0), (s, 1)]) {
                        for part in step_calls(layout, &mut Staged(&lib.texts.programs, &words), parity, slots, pages).unwrap() {
                            let what = format!("fp8={fp8}, {lanes} lanes of {ctx}, {} rows over {pages} pages, parity {parity}, {} calls", layout.lanes, part.len());
                            let nodes = host.check(&part).unwrap_or_else(|e| panic!("{what}: edges: {e}"));
                            let most = nodes.iter().map(|n| n.after.len()).max().unwrap();
                            let taken = host.encoded(&nodes, tables).unwrap_or_else(|e| panic!("{what}: {e}"));
                            let billed = command_pages(&part);
                            eprintln!("{what}, {} tiles, {} routed: at most {most} waits, {taken} command pages of {billed}", part.tiles(), part.routed());
                            assert!(most <= WAITS, "{what}: {most} waits");
                            if taken > billed { over.push(format!("{what}: {taken} pages of {billed}")); }
                        }
                    }
                    assert!(over.is_empty(), "{over:#?}");
                });
            }
        });
    }

    /// The lanes read the output layer, its cast and its scales where the owner of the load keeps them,
    /// and every row of a step has codes and unscaled scores of its own.
    #[test]
    fn an_fp8_output_layer_binds_on_several_lanes() -> Result<()> {
        for spec in [model(true).0, model_35b(true)] {
            let spec = ModelSpec { lm_head: crate::engine::lm_head::LmHeadPrecision::Fp8, ..spec };
            let (lanes, ctx) = (3, 8192);
            let (one, slab) = shared(&spec, ctx);
            let plan = &Plan::of(&config(lanes, ctx), &spec, &one, &[], Tapped::default())?[0];
            let layout = &plan.drawn;
            let own = Arena::hbm(layout.base, layout.total_bytes.next_multiple_of(4096))?.backing();
            let mut lib = Library::unread();
            let Loaded { plain, words, .. } = plan.kernels(&mut lib, Path::new(""), None, &one)?;
            let check = |l: &Q3BatchLayout, slots: &Slots, lib: &Library| -> Result<()> {
                assert_eq!(l.w_lm.bytes(), spec.hidden * spec.vocab);
                assert_eq!(l.head_codes.bytes(), u64::from(l.rows()) * spec.hidden);
                assert_eq!(l.head_raw.bytes(), l.logits_out.bytes());
                let part = ending(l, &Staged(&lib.texts.programs, &words), slots)?;
                let [nodes, pages] = super::super::step::host::exact(lib, &[part], &[slab, own, layout.places])?;
                eprintln!("{} rows of {} channels: {pages} pages", l.rows(), spec.hidden);
                assert_eq!(nodes, 4);
                Ok(())
            };
            check(layout, &plain, &lib)?;
            if spec.is_moe() {
                let slots = load_kernels(&mut lib.texts, &layout.dims, 1, (1, false), false, Path::new(""))?;
                for lane in 0..lanes {
                    check(&layout.alone(lane as usize)?, &slots, &lib)?;
                }
            }
        }
        Ok(())
    }

    /// The SDK takes every program of a few loads of lanes, lowered without kernel objects: it finds a
    /// writer before each read and no byte written twice, and it needs no more pages than the lanes
    /// are billed for.
    #[test]
    fn the_sdk_takes_the_programs_of_the_lanes() -> Result<()> {
        let small = |fp8: bool| ModelSpec { fp8_weights: fp8, ..model_8b().0 };
        every_load(None, vec![
            ("8B BF16", small(false), 2, 8192), ("8B FP8, FP8 K/V", kv8(small(true)), 4, 16_384),
            ("27B BF16", model(false).0, 2, 8192), ("27B FP8", model(true).0, 2, 16_384), ("27B FP8, FP8 K/V", kv8(model(true).0), 2, 16_384),
            ("8B FP8, BF16 values", wide(small(true)), 2, 8192), ("27B FP8, BF16 values", wide(model(true).0), 2, 16_384),
        ])
    }

    /// The same of more loads and longer contexts, with the kernels as built.
    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn the_programs_of_the_lanes_bind_and_fit_their_bill() -> Result<()> {
        let small = |fp8: bool| ModelSpec { fp8_weights: fp8, ..model_8b().0 };
        every_load(Some(Path::new(&std::env::var("GAUDIUM_KERNELS")?)), vec![
            ("8B BF16", small(false), 4, 4096), ("8B BF16", small(false), 2, 40_960), ("8B FP8", small(true), 4, 40_960),
            ("8B FP8, FP8 K/V", kv8(small(true)), 4, 131_072), ("8B FP8", small(true), 16, 32_768), ("27B BF16", model(false).0, 4, 16_384),
            ("27B FP8", model(true).0, 2, 131_072), ("27B FP8, FP8 K/V", kv8(model(true).0), 4, 65_536), ("8B BF16", small(false), 64, 8192), ("27B BF16", model(false).0, 64, 4096), ("27B FP8", model(true).0, 48, 8192),
        ])
    }

    fn wide(m: ModelSpec) -> ModelSpec {
        ModelSpec { bf16_values: true, ..m }
    }

    fn kv8(m: ModelSpec) -> ModelSpec {
        ModelSpec { kv_dtype: crate::decisions::KvDtype::KvFp8, ..m }
    }

    fn every_load(dir: Option<&Path>, loads: Vec<(&str, ModelSpec, u32, u32)>) -> Result<()> {
        std::thread::scope(|all| {
            let runs: Vec<_> = loads.into_iter().map(|(name, spec, lanes, ctx)| {
                all.spawn(move || -> std::result::Result<(), String> { exact(name, &spec, lanes, ctx, dir).map_err(|e| format!("{name}, {lanes} x {ctx}: {e}")) })
            }).collect();
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    fn exact(name: &str, spec: &ModelSpec, lanes: u32, ctx: u32, dir: Option<&Path>) -> Result<()> {
        exact_with(name, spec, &Proposals::Plain, None, lanes, ctx, dir)
    }

    /// `steered`: the layer that is.
    fn exact_with(name: &str, spec: &ModelSpec, source: &Proposals, steered: Option<usize>, lanes: u32, ctx: u32, dir: Option<&Path>) -> Result<()> {
        let cfg = config(lanes, ctx);
        let (gs, one, slab) = steered.map_or_else(|| shared_by(source, spec, ctx), |l| steered_by(source, spec, ctx, l));
        // (with the rows for the readers, whose programs are the longest)
        let plans = Plan::of(&cfg, spec, &one, &gs, Tapped::of(Some(&readers(spec, lanes, ctx))))?;
        let (all, few) = (&plans[0], plans.last().ok_or("no plan")?);
        let layout = &all.drawn;
        let own = Arena::hbm(layout.base, layout.total_bytes.next_multiple_of(4096))?.backing();
        let mut lib = if dir.is_some() { Library::new() } else { Library::unread() };
        let draft = source.drafter().map(|_| drafting_step(&gs)).transpose()?;
        let Loaded { plain: slots, wide: wide_slots, words, .. } = all.kernels(&mut lib, dir.unwrap_or(Path::new("")), draft, &one)?;
        let d = &all.dims;
        // (the drafters, then the programs of either kind of step that no view has, and of each view)
        let mut fixed = 0;
        if let (Some(g), Some(of), Some(dl)) = (draft, &all.drafts, &layout.drafting) {
            for lane in 0..lanes as usize {
                let (mut parts, heads) = drafts::lower(g, &one, slab, &dl.wide, &dl.seats, &of.ends.taps, lane, &mut lib, dir.unwrap_or(Path::new("")))?;
                parts.extend(heads);
                fixed += super::super::step::host::exact(&lib, &parts, &[slab, own, layout.places])?[1];
                fixed += 2 * copy_pages(&dl.seats.ring_pairs(&one, slab, lane)?, Some([slab, own]))?;
            }
        }
        let mut wide_sizes = vec![];
        if let (Some(of), Some(dl), Some(slots)) = (&all.drafts, &layout.drafting, &wide_slots) {
            for &pages in std::iter::once(&0).chain(&of.views) {
                let mut parts = vec![];
                for (l, _) in d.full.iter().enumerate().filter(|x| *x.1 == (pages > 0)) {
                    for parity in 0..if pages > 0 { 1 } else { 2 } {
                        parts.extend(layer_calls(&dl.wide, &mut Staged(&lib.texts.programs, &words), l, parity, slots, pages)?);
                    }
                }
                let took = if parts.is_empty() { 0 } else { super::super::step::host::exact(&lib, &parts, &[slab, own, layout.places])?[1] };
                wide_sizes.push((pages, took));
            }
            eprintln!("{name}: {lanes} lanes of {ctx}, steps of {EACH} rows {wide_sizes:?}, the drafters {fixed} command pages");
        }
        let mut sizes = vec![];
        for &pages in std::iter::once(&0).chain(&all.views) {
            let mut parts = vec![];
            for (l, full) in d.full.iter().enumerate() {
                if *full == (pages > 0) {
                    for parity in 0..if *full { 1 } else { 2 } {
                        parts.extend(layer_calls(layout, &mut Staged(&lib.texts.programs, &words), l, parity, &slots, pages)?);
                    }
                }
            }
            if !parts.is_empty() {
                let counted: usize = parts.iter().map(command_pages).sum();
                let start = Instant::now();
                let [nodes, pages_] = super::super::step::host::exact(&lib, &parts, &[slab, own, layout.places])?;
                eprintln!("{name}: {lanes} lanes over {pages} pages: {} programs, {nodes} nodes, {pages_} command pages, {counted} counted, {:.1} s", parts.len(), start.elapsed().as_secs_f64());
                sizes.push((pages, pages_));
            }
        }
        for plan in [all, few] {
            let of = |sizes: &[(u32, usize)], views: &[u32]| sizes.iter().filter(|(n, _)| *n == 0 || views.contains(n)).map(|s| s.1).sum::<usize>();
            let took = fixed + of(&sizes, &plan.views) + plan.drafts.as_ref().map_or(0, |d| of(&wide_sizes, &d.views));
            eprintln!("{name}: {lanes} lanes of {ctx} in {:?}: {took} pages, billed {}", plan.views, plan.commands.command_pages);
            assert!(took <= plan.commands.command_pages, "{name}, {lanes} x {ctx}, {:?}: {took} of {}", plan.views, plan.commands.command_pages);
        }
        Ok(())
    }

    /// The lanes are billed for no fewer command pages than the SDK takes for their programs, and the
    /// plan of a load holds their caches beside the ones prompts are read in.
    #[test]
    fn the_bill_of_the_lanes_covers_what_the_sdk_takes() {
        let (wide, narrow) = (model(false).0, model_8b().0);
        for (spec, lanes, ctx, took) in [(&narrow, 4, 4096, 324), (&narrow, 2, 40_960, 2124), (&wide, 4, 16_384, 1505)] {
            let cfg = config(lanes, ctx);
            let (one, _) = shared(spec, ctx);
            let plans = Plan::of(&cfg, spec, &one, &[], Tapped::default()).unwrap();
            let p = &plans[0];
            assert!((took..2 * took).contains(&p.commands.command_pages), "{lanes} x {ctx}: {:?}", p.commands);
            assert_eq!(plans.len(), page_counts(ctx / KV_CHUNK).len());
            assert!(plans.windows(2).all(|w| w[1].views.len() + 1 == w[0].views.len() && w[1].commands.command_pages < w[0].commands.command_pages));
            assert!(plans.iter().all(|p| p.views.last() == Some(&(ctx / KV_CHUNK))));
            let row = (one.attend().key_row() + one.attend().value_row()) * p.dims.full.iter().filter(|f| **f).count() as u64;
            assert_eq!(p.bytes[0], u64::from(lanes) * u64::from(ctx) * row);
            assert!((p.bytes[1] > 0) == p.dims.full.contains(&false));
            let report = runtime::plans(&cfg, spec, &Proposals::Plain, false, Some(false)).unwrap();
            assert_eq!(report.len(), 1);
            let alone = runtime::plans(&config(1, ctx), spec, &Proposals::Plain, false, Some(false)).unwrap();
            let (with, without) = (report[0].report.totals(), alone.last().unwrap().report.totals());
            assert_eq!([0, 1, 2].map(|i| with[i] - without[i]), [0, p.bytes[0], p.bytes[1]]);
            // Shelves are billed on top, in memory and in command pages, and change nothing else.
            let told = |rows| EngineConfig { park_told: Some((2, rows)), prefix_slots: 1, ..cfg.clone() };
            let bare = &Plan::of(&EngineConfig { prefix_slots: 1, ..cfg.clone() }, spec, &one, &[], Tapped::default()).unwrap()[0];
            let shelved = &Plan::of(&told(1000), spec, &one, &[], Tapped::default()).unwrap()[0];
            assert_eq!((shelved.bytes[0], shelved.bytes[1]), (bare.bytes[0], bare.bytes[1]));
            assert!(shelved.bytes[3] >= 2 * shelved.keep.rows * row);
            let pages = shelved.commands.command_pages - bare.commands.command_pages;
            assert!((1..=64).contains(&pages), "{lanes} x {ctx}: two shelves of {} rows take {pages} pages", shelved.keep.rows);
            let parked = runtime::plans(&told(1000), spec, &Proposals::Plain, false, Some(false)).unwrap();
            assert_eq!(parked[0].report.part_bytes("kv-park"), shelved.bytes[3]);
            // So are the lanes' readers, with the rows kept for them (a plan ends on a whole page).
            let taps = readers(spec, lanes, ctx);
            // (the programs that write the radar's rows can take a larger command memory)
            let [with, without] = [Some(&taps), None].map(|t| {
                let r = runtime::lanes_plan(&cfg, spec, &one, &[], None, t).unwrap().report;
                r.total_bytes() - r.part_bytes("SCAL command memory")
            });
            let tapped = &Plan::of(&cfg, spec, &one, &[], Tapped::of(Some(&taps))).unwrap()[0];
            assert!((0..4096).contains(&(with - without - (taps.hbm_bytes() + tapped.total() - p.total()))));
            let (of, bare) = (tapped.commands, p.commands);
            assert!(tapped.total() > p.total() && (bare.command_pages..bare.command_pages + 64).contains(&of.command_pages));
            assert_eq!(of.kernel_windows, bare.kernel_windows + 1, "the kernel of the radar's row");
        }
        assert!(Plan::of(&config(1, 4096), &narrow, &shared(&narrow, 4096).0, &[], Tapped::default()).unwrap().is_empty());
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
                // Row 0 of every cache has a place of its own.
                let row = (l.attend.key_row() + l.attend.value_row()) * l.layers.iter().filter(|ly| ly.is_full).count() as u64;
                assert_eq!((p.spared.iter().map(|s| s.1.bytes()).sum::<u64>(), l.spared[lane].bytes()), (row, row));
                for (a, b) in &p.spared {
                    let (from, _) = p.chunks[0].iter().find(|(c, _)| c.overlaps(*a)).unwrap();
                    assert_eq!(a.address(), from.address());
                    assert!(l.spared[lane].overlaps(*b));
                }
                // Host memory takes that row from there, and the others from the caches.
                let slots = l.kept_pairs(&one, slab).unwrap().len() / 3;
                assert_eq!(slots as u64, if l.layers.iter().any(|ly| !ly.is_full) { KEPT } else { 0 });
                let rows = l.lane_rows(lane, slots.max(1)).unwrap();
                l.contents().unwrap().check_lane(&rows, super::super::reuse::kept_rows(one.tall()) as u64, super::super::reuse::EVERY).unwrap();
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
                assert_eq!((p.save.len(), p.load.len()), if recurrent { (12, 4) } else { (0, 0) });
                if recurrent {
                    for (odd, rows) in [(false, 128), (true, 0), (false, 64), (true, 77)] {
                        let from = parked(odd, rows);
                        assert_eq!(p.save[from], p.load[from]);
                        // the state behind a whole chunk, or with the rows read of the next one
                        for (form, kinds) in [(from, 2), (landing(from, 0), 4), (landing(from, 1), 4)] {
                            let layers = l.layers.iter().filter(|ly| !ly.is_full).count();
                            assert_eq!(p.save[form].len(), kinds * layers);
                            for (n, ly) in l.layers.iter().enumerate().filter(|(_, ly)| !ly.is_full) {
                                let half = |s: Span| s.subspan(rows as u64 / 64 % 2 * (s.bytes() / 2), s.bytes() / 2).unwrap();
                                let load = |name: &str| { let f = &one.fields[&staged(n, name)]; slab.subspan(f.offset, f.bytes).unwrap() };
                                let conv = if form < 4 { ly.spare[1][lane] } else { ly.cs_bank[form % 2][lane] };
                                let mut want = vec![(load(["cs.0", "cs.1"][usize::from(odd)]).subspan(0, l.dims.recurrence.conv()).unwrap(), conv)];
                                if form < 4 {
                                    want.push((half(load("gs")), ly.spare[0][lane]));
                                } else {
                                    want.extend(["gs", "gk", "gd"].iter().zip(&ly.chunks).map(|(name, own)| (half(load(name)), half(own[lane]))));
                                }
                                assert!(want.iter().all(|w| p.save[form].contains(w)), "layer {n}, form {form}");
                            }
                        }
                    }
                }
                lanes.extend(p.save.iter().skip(4).flatten().map(|(_, b)| (b.address(), b.bytes())).collect::<std::collections::BTreeSet<_>>());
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
        use crate::decisions::VisDevice::VisHost;
        let spec = model(false).0;
        let vs = crate::vision::test_util::qwen38_vision_spec();
        for (lanes, ctx) in [(4, 16_384), (2, 131_072)] {
            let (one, _) = shared(&spec, ctx);
            let images = EngineConfig { vision_max_patches: 4096, ..config(lanes, ctx) };
            let plan = |cfg: &EngineConfig, vs| runtime::lanes_plan(cfg, &spec, &one, &[], vs, None).unwrap().report;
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
        let mut own = Pictures::new("Qwen3", &cfg, &vs, LaneInputs::new(2, LaneEncoder::Card));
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
            let park = Some(crate::prefix_park::Config { bytes: 8 << 30, rows: 8192 });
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
        // (what is missing is that of the smallest context, not of the one asked for)
        let e = kept(4).unwrap_err();
        assert!(e.contains("no context fits") && e.contains("at the smallest, 4096 positions, they need 5.00 GiB, 1.00 more"), "{e}");
        let e = lanes_config(&asked, u64::MAX, |c| if c.max_ctx > 8192 { Err("no command pages".into()) } else { plan(c) }).unwrap_err();
        assert!(e.contains("no command pages") && e.contains("8192 positions a lane"), "{e}");
        // An option no smaller load would cure is refused with its own reason; one of room says so.
        let of = |why: &str| lanes_config(&asked, u64::MAX, |_| Err(why.into())).unwrap_err();
        assert_eq!(of("--context-radar needs a profile"), "--context-radar needs a profile");
        let full = crate::engine::direct_hbm::no_room("no command pages");
        assert!(of(&full).starts_with("4 lanes of 40960 positions do not fit: no command pages"));
    }

    /// The long loads that the lanes' steering is billed for: measured and counted ones, over BF16 and
    /// FP8 K/V, with and without a drafter.
    fn steered_loads() -> Vec<(&'static str, ModelSpec, Proposals, u32)> {
        let spine = |of: (ModelSpec, crate::engine::qwen3::spec::dspine::DSpineCfg), ctx: u32| {
            let mut block = Drafter::DSpine(of.1);
            block.plan(ctx.into()).unwrap();
            Proposals::Drafter { draft: "d".into(), block }
        };
        let small = |fp8| ModelSpec { fp8_weights: fp8, ..model_8b().0 };
        vec![
            ("27B FP8, FP8 K/V", kv8(model(true).0), Proposals::Plain, 65_536),
            ("27B FP8, FP8 K/V, DSpine", kv8(model(true).0), spine(model(true), 65_536), 65_536),
            ("27B FP8, FP8 K/V, DSpine", kv8(model(true).0), spine(model(true), 131_072), 131_072),
            ("27B BF16, FP8 K/V", kv8(model(false).0), Proposals::Plain, 65_536),
            ("27B FP8, DSpine", model(true).0, spine(model(true), 65_536), 65_536),
            ("27B BF16", model(false).0, Proposals::Plain, 65_536),
            ("8B FP8, FP8 K/V", kv8(small(true)), Proposals::Plain, 65_536),
            ("8B BF16", small(false), Proposals::Plain, 65_536),
        ]
    }

    /// A steered load of two lanes, planned as a load plans it, has the pages of both its own steering
    /// launches and the lanes', and one window for the kernel they share.
    #[test]
    fn two_steered_lanes_share_one_steering_window_with_their_load() {
        std::thread::scope(|all| {
            for (name, spec, source, ctx) in steered_loads() {
                all.spawn(move || {
                    let planned = |layer: Option<usize>| {
                        let (gs, one, _) = layer.map_or_else(|| shared_by(&source, &spec, ctx), |l| steered_by(&source, &spec, ctx, l));
                        let plans = Plan::of(&config(2, ctx), &spec, &one, &gs, Tapped::default()).unwrap();
                        runtime::lanes_beside(&spec, &one, false, None, None, plans).unwrap()
                    };
                    let ((off, bare), (on, steered)) = (planned(None), planned(Some(20)));
                    assert_eq!((bare.bill().steers, steered.bill().steers), (false, true), "{name}");
                    let [off_w, on_w, bare_w, steered_w] = [off.plan.footprint(), on.plan.footprint(), bare.commands, steered.commands].map(|f| f.kernel_windows);
                    eprintln!("{name}, 2 lanes of {ctx}: windows {off_w} ({bare_w} the lanes'), steered {on_w} ({steered_w}); pages {} ({}), steered {} ({})", off.billed, bare.commands.command_pages, on.billed, steered.commands.command_pages);
                    // Either bill has the window of the kernel, and their sum has it once.
                    assert_eq!((steered_w, on_w), (bare_w + 1, off_w + 1), "{name}");
                    // (with the same optional programs; the pages of the lanes are rounded up from the calls of
                    // each program, and may have had room for two more)
                    assert_eq!((on.forms, on.coverage, &steered.views, &steered.turns), (off.forms, off.coverage, &bare.views, &bare.turns), "{name}");
                    let lanes = steered.commands.command_pages - bare.commands.command_pages;
                    let own = on.billed - off.billed - lanes;
                    assert!(own > 0, "{name}: {lanes} pages of the lanes' steering, {own} of the load's");
                    if super::super::commands::measured_load(&spec) {
                        assert_eq!(own, super::super::commands::STEER_PAGES, "{name}");
                    }
                });
            }
        });
    }

    /// With the kernels as built: the programs of such a load and of its lanes, in one library as a load
    /// stages them, have one steering text and no more windows than are billed, and the SDK takes the lanes'
    /// within their pages.
    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn two_steered_lanes_and_their_load_fit_the_windows_billed() {
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        let dir = Path::new(&dir);
        std::thread::scope(|all| {
            for (name, spec, source, ctx) in steered_loads() {
                all.spawn(move || {
                    let (gs, one, _) = steered_by(&source, &spec, ctx, 20);
                    let plans = Plan::of(&config(2, ctx), &spec, &one, &gs, Tapped::default()).unwrap();
                    let (choice, lanes) = runtime::lanes_beside(&spec, &one, false, None, None, plans).unwrap();
                    let mut lib = super::super::tests::staged(&gs, &one, [false, true], choice, dir).unwrap();
                    let alone = lib.window_kernels().unwrap().len();
                    let draft = source.drafter().map(|_| drafting_step(&gs).unwrap());
                    lanes.kernels(&mut lib, dir, draft, &one).unwrap();
                    let (windows, billed) = (lib.window_kernels().unwrap(), choice.plan.footprint().kernel_windows);
                    eprintln!("{name}, 2 steered lanes of {ctx}: {} of {billed} windows, {alone} without the lanes", windows.len());
                    assert!(windows.len() <= billed, "{name}: {billed} billed for {windows:#?}");
                    let steers = windows.iter().flatten().filter(|n| *n == crate::engine::direct_steer::STEER_KERNEL.file).count();
                    assert_eq!(steers, 1, "{name}: {windows:#?}");
                    exact_with(name, &spec, &source, Some(20), 2, ctx, Some(dir)).unwrap();
                });
            }
        });
    }

    /// Multi-lane Qwen3 steering keeps strict SSA (single writer per span, disjoint outputs),
    /// adds zero HBM/pages/windows when off, and bills `steer-workspace` cleanly when on.
    #[test]
    fn steered_q3_lanes_preserve_strict_ssa_and_bill_buffers_on_bf16_and_fp8() {
        // (`radar`: the layer whose queries the radar takes, here the steered one or none; `all`: with every layer watched)
        for (spec, lanes, ctx, sl, radar, all) in [
            (model(false).0, 4u32, 4096u32, 3usize, None, false),
            (model(true).0, 4, 4096, 3, None, true),
            (model_8b().0, 4, 4096, 12, None, true),
            (ModelSpec { fp8_weights: true, ..model_8b().0 }, 4, 4096, 12, None, false),
            (model(false).0, 4, 4096, 3, Some(3), false),
            (kv8(model_8b().0), 4, 8192, 12, Some(12), false),
        ] {
            let d = &Dims::of(&spec).unwrap();
            let one_plain = Proposals::Plain.layout_observed_steered(&spec, ctx.into(), false, false, false, None, None).unwrap().1;
            let one_steer = Proposals::Plain.layout_observed_steered(&spec, ctx.into(), false, false, false, None, Some(sl)).unwrap().1;
            let cfg = config(lanes, ctx);
            // (with a reader of the steered layer, whose rows need no place of their own)
            let tapped = Tapped { queries: radar, output: Some(sl), all };
            let p_plain = &Plan::of(&cfg, &spec, &one_plain, &[], Tapped::default()).unwrap()[0];
            let p_steer = &Plan::of(&cfg, &spec, &one_steer, &[], tapped).unwrap()[0];
            let bare = Plan::of(&cfg, &spec, &one_steer, &[], Tapped::default()).unwrap()[0].total();
            assert_eq!(p_steer.total() > bare, all || radar.is_some());
            assert_eq!(p_plain.steer_bytes, 0);
            assert!(p_steer.steer_bytes > 0);
            assert_eq!(p_plain.bytes[0], p_steer.bytes[0]);
            assert_eq!(p_plain.bytes[1], p_steer.bytes[1]);
            assert_eq!(p_steer.commands.kernel_windows, p_plain.commands.kernel_windows + 1 + usize::from(radar.is_some()));
            assert!(p_steer.commands.command_pages >= p_plain.commands.command_pages);

            // Verify strict SSA at the steered layer: every output span written once, disjoint from inputs.
            let slab = Arena::hbm(PLAN_BASE, one_steer.bytes).unwrap().backing();
            let base = PLAN_BASE + one_steer.bytes.next_multiple_of(1 << 30);
            let layout = Q3BatchLayout::build(d, base, PLAN_END - base, lanes, ctx, false, KEEP, tapped, None, &one_steer, slab, plan_places(one_steer.attend(), 1).unwrap()).unwrap();
            let steer = layout.steer.unwrap();
            let kept = [sl, sl + 1].map(|l| layout.kept_rows(l as u64));
            assert_eq!((steer.layer, kept, kept[1].is_some()), (sl, [Some(steer.pre_buf), layout.left(sl + 1)], all));
            let mut texts = Texts::new();
            texts.unread = true;
            let slots = load_kernels(&mut texts, d, lanes, (1, false), true, Path::new("")).unwrap();
            let parts = layer_calls(&layout, &mut Reads(&mut texts, Path::new("")), sl, 0, &slots, 1).unwrap();
            for part in &parts {
                written_once(&layout, &texts, part, &format!("steered layer {sl}"));
            }
            let steers = |c: &Call| matches!(c, Call::Kernel(slot, _) if texts.programs[*slot].file == crate::engine::direct_steer::STEER_KERNEL.file);
            let saw_steer = parts.iter().flat_map(|p| p.parts().0).any(steers);
            assert!(saw_steer, "expected gaudium_steer call in layer {sl}");
            // The next layer reads the steered rows, and nothing behind the steering writes over what the readers take.
            assert_ne!(layout.rows_into(sl + 1), steer.pre_buf);
            let next = layer_calls(&layout, &mut Reads(&mut texts, Path::new("")), sl + 1, 0, &slots, 1).unwrap();
            let pre = (steer.pre_buf.address(), steer.pre_buf.bytes());
            for call in next.iter().flat_map(|p| p.parts().0) {
                assert!(ends(&texts, call)[1].iter().all(|w| !meet(*w, pre)));
            }
        }
    }
}

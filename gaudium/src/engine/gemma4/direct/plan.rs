//! Geometry and HBM layout of a Gemma 4 Direct load, derived from the checkpoint's
//! description ([`G4Dims`]) and the requested context. Nothing here names a model size:
//! every extent follows from `config.json`, the prompt tile and the matrix engine's walks.
//!
//! The layout is built twice from the same code: without a device (at [`PLAN_BASE`]) for the
//! memory plan the parent checks before it asks for the card, and at the session's arena for
//! the programs. A context that does not fit is refused with its byte count.
use super::block::{self, Block, BlockDraft};
use crate::core::kv_cache::KV8_TABLE_LEN;
use crate::engine::{direct_lanes::LaneKeep, direct_pages::joint::Slots, direct_row_list::LIST_BYTES};
use crate::engine::gemma4::{G4Dims, G4_CHUNK};
use crate::engine::insight::direct::Blocks;
use crate::model_spec::ModelSpec;
use g2cf_exec::arena::{Arena, Span};

/// Rows of a prompt tile.
pub(crate) const TILE: u32 = 512;
/// Keys of one global-attention chunk (the family's cache bucket: one score row block per chunk).
pub(crate) const CHUNK: u32 = G4_CHUNK as u32;
/// Alignment of every buffer (one cache line).
pub(crate) const LINE: u64 = 128;
/// A user-HBM address for building the layout without a device.
pub(crate) const PLAN_BASE: u64 = 0x1001_6000_8000_0000;
/// Lanes of one row of softmax statistics (`{64, 2}` f32: max and sum).
pub(super) const STATS_ROW: u64 = 64 * 2 * 4;

/// A width as the matrix engine carries it: the packed walks (`Gemm::bf16_long_nk`,
/// `Gemm::bf16_panel_nk`) take K and N in multiples of 128. A width between two is carried with
/// zero padding: zero weight columns and zero activation channels add nothing.
// TODO(proof #1217): pad(w) >= w, pad(w) - w < 128 and pad(w) % 128 == 0.
pub(crate) fn pad(w: u64) -> u64 {
    w.next_multiple_of(128)
}

/// The hidden width a load carries, in elements.
pub(crate) fn padded_hidden(d: &G4Dims) -> u64 {
    pad(d.hid)
}

/// A device matrix `[n][k]` (the checkpoint's `[out][in]` order) at padded extents, in bf16 or as
/// FP8 codes with one scale.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat {
    pub(crate) span: Span,
    /// Rows on the device (output channels, padded).
    pub(crate) n: u32,
    /// Columns on the device (input channels, padded).
    pub(crate) k: u32,
    /// Rows and columns in the checkpoint.
    pub(crate) src: [u32; 2],
    pub(crate) fp8: bool,
}

impl Mat {
    /// Bytes of an element of the matrix, and of the rows it multiplies.
    pub(crate) fn el(&self) -> u64 {
        if self.fp8 { 1 } else { 2 }
    }
}

/// The weights of one decoder layer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerWeights {
    pub(crate) w_in: Span,
    pub(crate) w_pa: Span,
    pub(crate) w_post: Span,
    pub(crate) w_pf: Span,
    /// The layer scalar repeated over the padded hidden width (bf16), for the channel scale.
    pub(crate) ls: Span,
    /// The scale table (f32 `[64]`, `fp8_onescale::layer_table`) of a layer with an FP8 matrix.
    pub(crate) scales: Option<Span>,
    /// The K/V scale table (f32 `[32]`, `core::kv_cache::Kv8Layer`) of a global layer whose caches
    /// hold FP8: its own q multiplier with the K and V multipliers of the cache it attends.
    pub(crate) kv8: Option<Span>,
    pub(crate) q: Mat,
    pub(crate) k: Option<Mat>,
    pub(crate) v: Option<Mat>,
    pub(crate) qn: Span,
    pub(crate) kn: Option<Span>,
    pub(crate) o: Mat,
    pub(crate) gate: Mat,
    pub(crate) up: Mat,
    pub(crate) down: Mat,
    /// Per-layer input: gate, projection and its norm.
    pub(crate) ple: Option<(Mat, Mat, Span)>,
}

/// What the per-layer inputs of a pass are made from (the E sizes).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PerLayer {
    /// Every token's own rows bf16 `[vocab][layers ple]`.
    pub(crate) table: Span,
    /// The projection of the pass input `[layers ple][hid]` and the norm of each layer's block.
    pub(crate) proj: Mat,
    pub(crate) norm: Span,
    /// The projection's rows bf16 `[TILE][layers ple]`, in use inside one program.
    pub(crate) rows: Span,
}

/// How a prompt ends on a model whose last layers have no keys of their own: its tiles stop in
/// front of them, and its last row alone runs them with a step's programs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tail {
    /// The first layer the tiles leave out.
    pub(crate) from: usize,
    /// By layer, the last row's place in the tile's per-layer inputs (i32 `[layers]`).
    pub(crate) sel: Span,
}

/// The keys and values a layer writes: a ring `[kv][ring][dh]` (sliding) or a chunk-major
/// cache `[chunk][kv][CHUNK][dh]` (global).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerKv {
    pub(crate) k: Span,
    pub(crate) v: Span,
}

/// Rows of a plain decode step (one lane). A step that verifies `k` drafts runs `k` more.
pub(crate) const STEP_ROWS: u32 = 1;
/// The most rows a step verifies: their choices share one cache line.
pub(crate) const MAX_ROWS: u32 = 32;
/// The most lanes a load serves: those of the worker's control mask.
pub(crate) const MAX_LANES: u32 = 64;

/// What a load runs beside plain text steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Extra {
    /// The image embedder's sizes, on a load that takes images.
    pub(crate) soft: Option<Soft>,
    pub(crate) draft: Option<Draft>,
    /// A published block drafter, alone or beside `draft`.
    pub(crate) block: Option<BlockDraft>,
    /// The tokens no readout may pick: first id and count of each run ([`runs`]).
    pub(crate) suppress: Vec<[u32; 2]>,
    /// Activation steering (`--steer`, `engine/direct_steer.rs`).
    pub(crate) steer: Option<crate::engine::direct_steer::SteerPlan>,
    /// The rows of a step's layers lie [`side_by_side`]: the observatory of several lanes copies them.
    pub(crate) watched: bool,
}

/// Steering buffers planned inside a Gemma 4 Direct layout.
#[derive(Clone, Copy, Debug)]
pub(crate) struct G4SteerLayout {
    pub(crate) layer: usize,
    pub(crate) spans: crate::engine::direct_steer::SteerSpans,
    /// Projected residual for a decode/verify step (fed into `step[layer + 1].x[0]`).
    pub(crate) step_out: Span,
    /// Unused second output of fused `resnorm` at `layer` in a decode/verify step.
    pub(crate) step_unread: Span,
    /// Pre-projection residual for each of the two prompt tiles (`tile[0]`, `tile[1]`).
    pub(crate) tile_x: [Span; 2],
    /// Unused second output of fused `resnorm` at `layer` in each prompt tile.
    pub(crate) tile_unread: [Span; 2],
}

/// Sorted token ids as runs of neighbours `[first, count]`; ids past the vocabulary have no logit.
// TODO(proof #1217): the runs hold each id below `vocab` once and nothing else.
pub(crate) fn runs(ids: &[u32], vocab: u64) -> Result<Vec<[u32; 2]>, String> {
    let mut out: Vec<[u32; 2]> = Vec::new();
    for &id in ids.iter().filter(|&&id| u64::from(id) < vocab) {
        match out.last_mut() {
            Some([first, n]) if *first + *n == id && *n < super::kernels::BAN_MAX => *n += 1,
            Some([first, n]) if id < *first + *n => return Err("suppressed token ids out of order".into()),
            _ => out.push([id, 1]),
        }
    }
    if out.len() > super::kernels::BAN_RUNS {
        return Err(format!("Gemma 4 Direct masks up to {} runs of suppressed tokens, not {}", super::kernels::BAN_RUNS, out.len()));
    }
    Ok(out)
}

/// The drafter of a load: a small decoder that attends the target's keys, one token a pass.
#[derive(Clone, Debug)]
pub(crate) struct Draft {
    /// Its dims; none of its layers has keys of its own.
    pub(crate) d: G4Dims,
    /// The most tokens a step drafts.
    pub(crate) k: u32,
}

/// The sliding-window attention buffers of one pass: query block, scores, weights, partial
/// output, statistics and the combined output, for `gq rows` query rows of each kv head.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ring {
    /// Query block bf16 `{dh, gq rows, nkv}` (a global layer's in the format of its cache).
    pub(crate) qb: Span,
    /// Scores f32 and weights bf16 `{ring, gq rows, nkv}`.
    pub(crate) scores: Span,
    pub(crate) probs: Span,
    /// Partial output f32 `{dh, gq rows, nkv}`, statistics f32 `{64, 2, gq rows, nkv}`.
    pub(crate) part: Span,
    pub(crate) stats: Span,
}

/// The buffers that carry one pass from layer to layer: a prompt tile has its own, so two tiles
/// can be in flight at different layers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flow {
    /// Residual stream `[TILE][hp]`: the pass input and a tile's layer outputs (`x[0]`), and the
    /// attention residual (`x[1]`). A step uses the leading rows.
    pub(crate) x: [Span; 2],
    /// Gathered embedding rows `[TILE][hp]`.
    pub(crate) emb: Span,
    /// Token ids `[TILE]` i32 and the pass's first position (word 0).
    pub(crate) ids: Span,
    pub(crate) cursor: Span,
    /// On a load that takes images: by row, how many positions after its own it attends in the
    /// sliding layers (`[TILE]` i32; the rest of its image, 0 for text).
    pub(crate) ext: Option<Span>,
    /// The per-layer inputs of the pass's rows bf16 `[layers][rows][ple]`.
    pub(crate) ple: Option<Span>,
}

/// The rows of one layer's per-layer input block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PleActs {
    /// The residual stream behind the MLP (`[rows][hp]`), and its norm, which nothing reads.
    pub(crate) x: Span,
    pub(crate) y: Span,
    /// Gate and gated input (`[rows][ple]`), and their projection (`[rows][hp]`).
    pub(crate) gate: Span,
    pub(crate) m: Span,
    pub(crate) o: Span,
}

/// The sizes of the image embedder a load holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Soft {
    /// Soft tokens of the largest image.
    pub(crate) budget: u32,
    /// Values of one input row of the embedder's dense product. None behind a vision tower, whose
    /// rows go straight to the projection.
    pub(crate) values: Option<u32>,
    /// The width of the projection's rows.
    pub(crate) hid: u32,
    /// Samples of a clip's soft token, on a load that takes audio without an encoder in front.
    pub(crate) samples: Option<u32>,
}

impl Soft {
    /// Rows the embedder's products run (a height the matrix engine takes whole).
    pub(crate) fn rows(&self) -> u32 {
        self.budget.next_multiple_of(256)
    }
}

/// The first product of an embedder without a tower: its matrix `[hid][values]`, the normed input
/// rows bf16 `[rows][values]` and their product f32 `[rows][hid]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dense {
    pub(crate) w: Mat,
    pub(crate) x: Span,
    pub(crate) sum: Span,
}

/// The image embedder's matrices and the rows between them. A clip's rows go through the same
/// buffers of the last product, with a matrix of their own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Embedder {
    pub(crate) size: Soft,
    pub(crate) dense: Option<Dense>,
    /// The projection to the decoder's width.
    pub(crate) proj: Mat,
    pub(crate) audio: Option<Mat>,
    /// Normed rows bf16 `[rows][proj.k]` and the soft tokens bf16 `[rows][proj.n]`.
    pub(crate) n: Span,
    pub(crate) out: Span,
}

/// The buffers one layer writes during a pass of `rows` rows, at the widest layer kind's
/// widths. A narrower layer uses the leading bytes of each.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Acts {
    /// The pass these buffers belong to.
    pub(crate) flow: Flow,
    /// The residual stream before and after the layer (`[rows][hp]`): one buffer in a tile, a
    /// buffer per layer in a step, whose rows the step taps read until the next step.
    pub(crate) x: [Span; 2],
    /// Query block of a global layer, as [`Ring::qb`]: shared in a tile, the layer's own in a step.
    pub(crate) gqb: Span,
    /// Norms of the layer's input (written by the layer before) and of the attention residual,
    /// the A operands of the projections
    /// (`[rows][hp]`, zero beyond `hid`).
    pub(crate) h: Span,
    /// Where such a norm goes as FP8: `h` too, but a tile whose layers read both formats has rows of
    /// their own for it. (A program may only write a buffer again whole, and FP8 rows are half as long.)
    pub(crate) h8: Span,
    pub(crate) h2: Span,
    /// Projections (`[rows][pad(nh dh)]`, `[rows][pad(nkv dh)]`).
    pub(crate) q: Span,
    pub(crate) k: Span,
    pub(crate) v: Span,
    /// Attention core, the A operand of `W_o` (`[rows][nh dh]`).
    pub(crate) core: Span,
    /// `W_o core` (`[rows][hp]`).
    pub(crate) o: Span,
    /// MLP gate, up, product (`[rows][inter]`) and `W_down m` (`[rows][hp]`).
    pub(crate) gate: Span,
    pub(crate) up: Span,
    pub(crate) m: Span,
    pub(crate) mo: Span,
    pub(crate) ple: Option<PleActs>,
    pub(crate) ring: Ring,
}

/// The global-attention buffers of a pass, shared by every global layer: each chunk's
/// attention and the combine run in programs of their own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Glob {
    /// One chunk's scores ([`score_el`]) and weights ([`global_el`]) `{CHUNK, gq rows, nkv}`, twice: while the kernels
    /// weigh one chunk the matrix engine scores the next.
    pub(crate) scores: [Span; 2],
    pub(crate) probs: [Span; 2],
    /// One chunk's FP8 values in halves of 256 channels `{256, CHUNK, dh / 256, nkv}`, for a tile's
    /// products over either pair of score buffers.
    pub(crate) values: Option<[Span; 2]>,
    /// The places in SRAM of a tile's [`UNIT`]s, scores and weights each, which the units take in turn.
    pub(crate) units: Option<[[Span; 2]; 2]>,
    /// Every chunk's partial output f32 `{dh, gq rows, nkv chunks}` (of a tile over FP8 values
    /// `{256, gq rows, dh / 256, nkv chunks}`) and statistics `{64, 2, gq rows, nkv chunks}`,
    /// chunk-major.
    pub(crate) part: Span,
    pub(crate) stats: Span,
}

/// Bytes of a plan by category, the memory report's lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bytes {
    pub(crate) weights: u64,
    pub(crate) draft: u64,
    pub(crate) rope: u64,
    pub(crate) steer_weights: u64,
    pub(crate) kv_global: u64,
    pub(crate) kv_ring: u64,
    pub(crate) acts: u64,
    pub(crate) steer_scratch: u64,
    pub(crate) attn: u64,
    pub(crate) io: u64,
}

impl Bytes {
    pub(crate) fn total(&self) -> u64 {
        self.weights
            + self.draft
            + self.rope
            + self.steer_weights
            + self.kv_global
            + self.kv_ring
            + self.acts
            + self.steer_scratch
            + self.attn
            + self.io
    }
}

/// A decoder: its weights, the caches its layers write and read, and the tables and
/// global-attention buffers its passes use.
#[derive(Clone, Debug)]
pub(crate) struct Decoder {
    pub(crate) d: G4Dims,
    pub(crate) ctx: u32,
    /// Padded hidden width.
    pub(crate) hp: u32,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) w_final: Span,
    /// Keys and values of the layers that own them.
    pub(crate) kv: Vec<Option<LayerKv>>,
    /// The keys and values each layer attends: its own, or those of the layer it shares.
    pub(crate) seen: Vec<LayerKv>,
    /// RoPE `(cos, sin)` f32 `[ctx][128 rv]`: global layers, then sliding layers.
    pub(crate) rope_g: (Span, Span),
    pub(crate) rope_s: (Span, Span),
    /// Global attention, sized for a tile; a step uses the leading rows of each chunk.
    pub(crate) glob: Glob,
}

impl Decoder {
    /// Chunks of the global caches.
    pub(crate) fn chunks(&self) -> u32 {
        self.ctx / CHUNK
    }
}

/// The drafter's weights and buffers.
#[derive(Clone, Debug)]
pub(crate) struct Drafter {
    pub(crate) dec: Decoder,
    pub(crate) k: u32,
    /// `[hid][2 target hid]` in front of its layers, `[target hid][hid]` behind them, and its
    /// own token table, the readout.
    pub(crate) pre: Mat,
    pub(crate) post: Mat,
    pub(crate) table: Mat,
    /// Each pass's input: the token's scaled embedding, then the state the pass before it (or the
    /// target) left, `[k][2][target hp]`.
    pub(crate) cat: Span,
    /// One row's buffers, by layer.
    pub(crate) acts: Vec<Acts>,
    /// The final norm of a pass.
    pub(crate) y: Span,
    /// Token ids i32, a cache line each: the last chosen token, then the drafts.
    pub(crate) tok: Span,
    /// The target's choice behind each verified row i32, in one array behind the tokens.
    pub(crate) out: Span,
    /// The verified row whose state starts the next drafts (word 0), among the `state_rows` of
    /// `states`: those of the last step, or of every lane's.
    pub(crate) sel: Span,
    pub(crate) states: Span,
    pub(crate) state_rows: u32,
}

impl Drafter {
    /// The line of draft `i` (0: the token the drafts follow).
    pub(crate) fn token(&self, i: u32) -> Result<Span, String> {
        self.tok.subspan(u64::from(i) * LINE, LINE).map_err(|e| format!("draft token {i}: {e}"))
    }

    /// Line `i` of lane `lane`, of the tokens of `lanes`.
    pub(crate) fn token_of(&self, i: u32, lane: u32, lanes: u32) -> Result<Span, String> {
        self.token(lane * (self.tok.bytes() / LINE) as u32 / lanes + i)
    }

    /// The lines of the first `n` tokens, whose first words are the tokens.
    pub(crate) fn tokens(&self, n: u32) -> Result<Span, String> {
        self.tok.subspan(0, u64::from(n) * LINE).map_err(|e| format!("{n} draft tokens: {e}"))
    }

    /// The target's choices of a step of `n` rows.
    pub(crate) fn picks(&self, n: u32) -> Result<Span, String> {
        self.out.subspan(0, u64::from(n) * 4).map_err(|e| format!("{n} choices: {e}"))
    }

    /// The input rows of pass `i`, one a lane.
    pub(crate) fn inputs(&self, i: u32) -> Result<Span, String> {
        let all = self.cat.bytes() / u64::from(self.k);
        self.cat.subspan(u64::from(i) * all, all).map_err(|e| format!("draft input {i}: {e}"))
    }

    /// The input of pass `i` in a pass of one row: the token's half and the state's half.
    #[cfg(test)]
    pub(crate) fn input(&self, i: u32) -> Result<[Span; 2], String> {
        self.input_of(i, 0, 1)
    }

    /// Those halves in row `lane` of `lanes`.
    pub(crate) fn input_of(&self, i: u32, lane: u32, lanes: u32) -> Result<[Span; 2], String> {
        let all = self.inputs(i)?;
        let half = all.bytes() / (2 * u64::from(lanes));
        let part = |n: u32| all.subspan(u64::from(n) * half, half).map_err(|e| format!("draft input {i} of lane {lane}: {e}"));
        Ok([part(2 * lane)?, part(2 * lane + 1)?])
    }
}

/// Every device buffer of one load: the target decoder and what its passes run on.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub(crate) dec: Decoder,
    /// Token embeddings `[vocab][hp]`: the gather table and the tied readout.
    pub(crate) embed: Mat,
    /// `sqrt(hid)` repeated over `hp` (bf16).
    pub(crate) embed_scale: Span,
    pub(crate) ple: Option<PerLayer>,
    pub(crate) tail: Option<Tail>,
    /// Every sliding ring: the state later rows overwrite.
    pub(crate) rings: Span,
    /// The buffers of the two prompt tiles in flight, each shared by its tile's layers (one
    /// program per layer).
    pub(crate) tile: [Acts; 2],
    /// The rows a step holds: one, or the token and the drafts it verifies.
    pub(crate) rows: u32,
    /// The buffers of each layer in a decode step (several layers per program), on the first
    /// tile's flow.
    pub(crate) step: Vec<Acts>,
    /// The readout's row of a tile (word 0). A one-row readout's argmax lands in word 0 of the
    /// first flow's ids, where a plain step reads its token.
    pub(crate) sel: Span,
    /// The image embedder of a load that takes images.
    pub(crate) soft: Option<Embedder>,
    pub(crate) draft: Option<Drafter>,
    /// The block drafter of a load that has one.
    pub(crate) block: Option<Block>,
    /// The readout: the final norm of a step's rows (`[rows][hp]`, a tile's selected row in the
    /// first), logits and capped logits `[rows][vocab]`.
    pub(crate) fin: Span,
    pub(crate) logits: Span,
    pub(crate) capped: Span,
    /// The lists of the capped rows' best scores ([`Lister`](crate::engine::direct_row_list::Lister)).
    pub(crate) lists: Span,
    /// [`Extra::suppress`].
    pub(crate) suppress: Vec<[u32; 2]>,
    /// Steering direction, dose cell and residual workspace when `--steer` is configured.
    pub(crate) steer: Option<G4SteerLayout>,
    /// [`Extra::watched`].
    pub(crate) watched: bool,
    pub(crate) bytes: Bytes,
    pub(crate) base: u64,
    pub(crate) end: u64,
}

impl std::ops::Deref for Layout {
    type Target = Decoder;

    fn deref(&self) -> &Decoder {
        &self.dec
    }
}

/// The layers a prompt tile runs: those that write keys. The ones behind them only read keys, so a
/// prompt needs them for the row whose logits it ends with, and for no other.
// TODO(proof #1217): every layer whose keys a later pass reads is below the count.
pub(crate) fn prompt_layers(d: &G4Dims) -> usize {
    d.first_shared.min(d.n_layers)
}

/// Derives the family's dims for a Direct load (row norm everywhere, rings that hold a window
/// and a prompt tile).
pub(crate) fn dims(spec: &ModelSpec) -> Result<G4Dims, String> {
    G4Dims::from_spec(spec, u64::from(TILE))
}

/// A context a load may request: a positive multiple of [`CHUNK`] up to the model's limit.
// TODO(proof #1217): an admitted context is a multiple of CHUNK in CHUNK..=limit.
pub(crate) fn check_context(ctx: u64, limit: u64) -> Result<u32, String> {
    if ctx == 0 || !ctx.is_multiple_of(u64::from(CHUNK)) || ctx > limit || ctx > u64::from(u32::MAX) {
        return Err(format!(
            "Gemma 4 Direct context {ctx}: a multiple of {CHUNK} up to the model's {limit} positions"
        ));
    }
    Ok(ctx as u32)
}

/// Every context a load of a model with `limit` positions may request.
#[cfg(test)]
pub(crate) fn contexts(limit: u64) -> impl Iterator<Item = u32> {
    (1..=limit / u64::from(CHUNK)).map(|n| (n * u64::from(CHUNK)) as u32)
}

/// Bytes of an element of the global layers' queries, keys, values and weights. The sliding rings
/// stay bf16: they are small, and prompt reuse copies them whole.
pub(crate) fn global_el(d: &G4Dims) -> u64 {
    if d.kv8 { 1 } else { 2 }
}

/// How a global layer's keys lie in every chunk of its cache, and its queries in a step: each head has a
/// block of its own.
pub(crate) fn global_blocks(d: &G4Dims) -> [Blocks; 2] {
    let (nkv, dh) = d.heads(true);
    [nkv, d.nh].map(|count| Blocks { count, row: dh * global_el(d) })
}

/// Bytes of one of the global layers' attention scores: f32, or bf16 behind FP8 queries and keys.
pub(crate) fn score_el(d: &G4Dims) -> u64 {
    if d.kv8 { 2 } else { 4 }
}

/// Scores (f32) and weights (bf16) of a unit: the rows of a tile in one query head, against one chunk.
const UNIT: [u64; 2] = [TILE as u64 * CHUNK as u64 * 4, TILE as u64 * CHUNK as u64 * 2];

pub(super) struct Bump {
    arena: Arena,
    base: u64,
}

impl Bump {
    pub(super) fn take(&mut self, bytes: u64) -> Result<Span, String> {
        self.arena
            .persistent(bytes.max(1).next_multiple_of(LINE), LINE)
            // (the span it plans in is larger than the card)
            .map_err(|e| crate::engine::direct_hbm::no_room(format!("Gemma 4 Direct layout: {e}")))
    }

    fn used(&self) -> u64 {
        self.arena.backing().bytes() - self.arena.remaining()
    }
}

fn u32w(x: u64, what: &str) -> Result<u32, String> {
    u32::try_from(x).map_err(|_| format!("Gemma 4 Direct {what} {x} exceeds 32 bits"))
}

/// The keys and values of one sequence.
struct Caches {
    /// Every sliding ring, in one allocation: prompt reuse copies them with one transfer.
    rings: Span,
    /// By layer: what it writes, and what it attends.
    kv: Vec<Option<LayerKv>>,
    seen: Vec<LayerKv>,
    /// Bytes of the global layers' caches.
    global: u64,
}

/// What a layer reads that attends the keys of layer `l`.
fn keys_of(kv: &[Option<LayerKv>], l: Option<usize>) -> Result<LayerKv, String> {
    Ok(l.and_then(|l| kv.get(l).copied().flatten()).ok_or("Gemma 4 Direct: a layer without keys to read")?)
}

/// `more`: bytes at the end of the rings' allocation for the rings of a block drafter.
// TODO(proof #1217): the rings of the layers that own one, and `more`, tile their span, once each.
fn caches(a: &mut Bump, d: &G4Dims, ctx: u32, more: u64) -> Result<Caches, String> {
    let bytes = |l: usize| {
        let glob = d.is_global(l);
        let (nkv, dh) = d.heads(glob);
        nkv * if glob { u64::from(ctx) * global_el(d) } else { d.ring * 2 } * dh
    };
    let own = |glob: bool| (0..d.n_layers).filter(move |&l| !d.is_shared(l) && d.is_global(l) == glob);
    let rings = a.take(own(false).map(|l| 2 * bytes(l)).sum::<u64>() + more)?;
    let mut kv = vec![None; d.n_layers];
    for (i, l) in own(false).enumerate() {
        let (each, i) = (bytes(l), i as u64);
        let part = |n: u64| rings.subspan(n * each, each).map_err(|e| format!("Gemma 4 Direct rings: {e}"));
        kv[l] = Some(LayerKv { k: part(2 * i)?, v: part(2 * i + 1)? });
    }
    let mut global = 0;
    for l in own(true) {
        let (k, v) = (a.take(bytes(l))?, a.take(bytes(l))?);
        global += k.bytes() + v.bytes();
        kv[l] = Some(LayerKv { k, v });
    }
    let seen = (0..d.n_layers).map(|l| keys_of(&kv, Some(d.kv_source(l)))).collect::<Result<_, _>>()?;
    Ok(Caches { rings, kv, seen, global })
}

/// The buffers one layer writes in a pass of `rows` rows (see [`Acts`]).
fn acts(a: &mut Bump, d: &G4Dims, rows: u32, hp: u64, flow: Flow, x: [Span; 2], gqb: Span, total: &mut u64) -> Result<Acts, String> {
    let r = u64::from(rows);
    let bf = 2u64;
    let (s_nkv, s_dh) = d.heads(false);
    let (g_nkv, g_dh) = d.heads(true);
    let q_w = d.nh * s_dh.max(g_dh);
    let kv_w = (s_nkv * s_dh).max(g_nkv * g_dh);
    let inter = (0..d.n_layers).map(|l| d.layer_inter(l)).max().unwrap_or(0);
    let rows_s = (d.nh / s_nkv) * r;
    let mut take = |b: u64| -> Result<Span, String> {
        let s = a.take(b)?;
        *total += s.bytes();
        Ok(s)
    };
    let h = take(r * hp * bf)?;
    Ok(Acts {
        flow,
        x,
        gqb,
        h,
        h8: h,
        h2: take(r * hp * bf)?,
        q: take(r * pad(q_w) * bf)?,
        k: take(r * pad(kv_w) * bf)?,
        v: take(r * pad(kv_w) * bf)?,
        core: take(r * q_w * bf)?,
        o: take(r * hp * bf)?,
        gate: take(r * pad(inter) * bf)?,
        up: take(r * pad(inter) * bf)?,
        m: take(r * pad(inter) * bf)?,
        mo: take(r * hp * bf)?,
        ple: (d.ple > 0)
            .then(|| Ok::<_, String>(PleActs { x: take(r * hp * bf)?, y: take(r * hp * bf)?, gate: take(r * d.ple * bf)?, m: take(r * d.ple * bf)?, o: take(r * hp * bf)? }))
            .transpose()?,
        ring: Ring {
            qb: take(s_dh * rows_s * s_nkv * bf)?,
            scores: take(d.ring * rows_s * s_nkv * 4)?,
            probs: take(d.ring * rows_s * s_nkv * bf)?,
            part: take(s_dh * rows_s * s_nkv * 4)?,
            stats: take(STATS_ROW * rows_s * s_nkv)?,
        },
    })
}

impl Layout {
    /// SRAM in which a tile's global attention keeps its scores and weights: none over FP8 keys and values.
    pub(crate) fn unit_bytes(d: &G4Dims) -> u64 {
        if d.kv8 { 0 } else { Slots::bytes(UNIT, 2).expect("places of a unit") }
    }

    /// The layout with `area` ([`Self::unit_bytes`]) for those.
    pub(crate) fn with_units(mut self, area: Span) -> Result<Self, String> {
        let places = Slots::cut(area, UNIT, 2).map_err(|e| e.to_string())?;
        self.dec.glob.units = Some([0, 1].map(|i| [places.span(i, 0), places.span(i, 1)]));
        Ok(self)
    }

    /// The bytes a load of `ctx` positions takes (a layout built at [`PLAN_BASE`]).
    pub(crate) fn plan(d: &G4Dims, ctx: u32, extra: &Extra) -> Result<Self, String> {
        Self::build(d, ctx, extra, PLAN_BASE, u64::MAX)
    }

    /// Lays out every buffer from `base`. `room` bounds the arena (a device allocation).
    pub(crate) fn build(d: &G4Dims, ctx: u32, extra: &Extra, base: u64, room: u64) -> Result<Self, String> {
        let Extra { soft, draft, block, suppress, steer, watched } = extra;
        let soft = *soft;
        let drafts = [draft.as_ref().map(|x| x.k), block.as_ref().map(|x| x.k)];
        let rows = drafts.into_iter().flatten().max().unwrap_or(0) + STEP_ROWS;
        if rows > MAX_ROWS {
            return Err(format!("Gemma 4 Direct verifies up to {} drafts a step, not {}", MAX_ROWS - 1, rows - 1));
        }
        if !ctx.is_multiple_of(CHUNK) || ctx == 0 {
            return Err(format!("Gemma 4 Direct context {ctx} is not a multiple of {CHUNK}"));
        }
        // The arena is sized by a first pass with a large aperture, then used as is.
        let room = room.min(256 << 30);
        let arena = Arena::hbm(base, room).map_err(|e| format!("Gemma 4 Direct arena: {e}"))?;
        let mut a = Bump { arena, base };
        let mut bytes = Bytes::default();
        let bf = 2u64;
        let hid = d.hid;
        let hp = padded_hidden(d);
        let stored = |a: &mut Bump, n: u64, k: u64, fp8: bool, w: &mut u64| -> Result<Mat, String> {
            let (np, kp) = (pad(n), pad(k));
            let span = a.take(np * kp * if fp8 { 1 } else { bf })?;
            *w += span.bytes();
            Ok(Mat { span, n: u32w(np, "matrix rows")?, k: u32w(kp, "matrix columns")?, src: [n as u32, k as u32], fp8 })
        };
        let mat = |a: &mut Bump, n: u64, k: u64, w: &mut u64| stored(a, n, k, false, w);
        let vec = |a: &mut Bump, b: u64, w: &mut u64| -> Result<Span, String> {
            let s = a.take(b)?;
            *w += s.bytes();
            Ok(s)
        };
        let mut w = 0u64;
        // The table is both the gather source and the readout's B: rows padded to `hp`.
        let embed = {
            let span = a.take(d.vocab * hp * bf)?;
            w += span.bytes();
            Mat { span, n: u32w(d.vocab, "vocabulary")?, k: u32w(hp, "hidden width")?, src: [d.vocab as u32, hid as u32], fp8: false }
        };
        let embed_scale = vec(&mut a, hp * bf, &mut w)?;
        let w_final = vec(&mut a, hid * bf, &mut w)?;
        let ple = if d.ple > 0 {
            let pw = d.n_layers as u64 * d.ple;
            let table = vec(&mut a, d.vocab * pw * bf, &mut w)?;
            let proj = mat(&mut a, pw, hid, &mut w)?;
            let norm = vec(&mut a, d.ple * bf, &mut w)?;
            Some((table, proj, norm))
        } else {
            None
        };
        let decoder = |a: &mut Bump, d: &G4Dims, w: &mut u64| -> Result<Vec<LayerWeights>, String> {
            let (hid, hp) = (d.hid, padded_hidden(d));
            let mut layers = Vec::with_capacity(d.n_layers);
            for l in 0..d.n_layers {
                let glob = d.is_global(l);
                let shared = d.is_shared(l);
                let (nkv, dh) = d.heads(glob);
                let inter = d.layer_inter(l);
                let w_in = vec(a, hid * bf, w)?;
                let w_pa = vec(a, hid * bf, w)?;
                let w_post = vec(a, hid * bf, w)?;
                let w_pf = vec(a, hid * bf, w)?;
                let ls = vec(a, hp * bf, w)?;
                let dense = |a: &mut Bump, what: &str, n: u64, k: u64, w: &mut u64| stored(a, n, k, d.fp8_matrix(l, what), w);
                let codes = ["W_qg", "W_o", "W_gate"].iter().any(|what| d.fp8_matrix(l, what));
                let scales = codes.then(|| vec(a, 64 * 4, w)).transpose()?;
                let kv8 = (glob && d.kv8).then(|| vec(a, KV8_TABLE_LEN * 4, w)).transpose()?;
                let q = dense(a, "W_qg", d.nh * dh, hid, w)?;
                let qn = vec(a, dh * 4, w)?;
                let (k, kn, v) = if shared {
                    (None, None, None)
                } else {
                    let k = dense(a, "W_k", nkv * dh, hid, w)?;
                    let kn = vec(a, dh * 4, w)?;
                    let v = if glob && d.keqv { None } else { Some(dense(a, "W_v", nkv * dh, hid, w)?) };
                    (Some(k), Some(kn), v)
                };
                let o = dense(a, "W_o", hid, d.nh * dh, w)?;
                let gate = dense(a, "W_gate", inter, hid, w)?;
                let up = dense(a, "W_up", inter, hid, w)?;
                let down = dense(a, "W_down", hid, inter, w)?;
                let ple = if d.ple > 0 {
                    let pg = mat(a, d.ple, hid, w)?;
                    let pp = mat(a, hid, d.ple, w)?;
                    let pl = vec(a, hid * bf, w)?;
                    Some((pg, pp, pl))
                } else {
                    None
                };
                layers.push(LayerWeights { w_in, w_pa, w_post, w_pf, ls, scales, kv8, q, k, v, qn, kn, o, gate, up, down, ple });
            }
            Ok(layers)
        };
        let layers = decoder(&mut a, d, &mut w)?;
        // TODO(proof #1217): an embedder's rows hold the largest image, and its output rows
        // are as wide as the decoder's.
        let soft_w = match soft {
            Some(z) if z.budget > 0 && z.budget <= TILE => {
                let n = u64::from(z.hid);
                let mut whole = |k: u32| Ok::<_, String>(Mat { span: vec(&mut a, n * u64::from(k) * bf, &mut w)?, n: z.hid, k, src: [z.hid, k], fp8: false });
                let dense = z.values.map(&mut whole).transpose()?;
                let proj = mat(&mut a, hid, n, &mut w)?;
                let audio = z.samples.map(|s| mat(&mut a, hid, u64::from(s), &mut w)).transpose()?;
                if let Some(m) = audio.filter(|m| m.k > proj.k) {
                    return Err(format!("Gemma 4 Direct projects audio rows of up to {} values, not {}", proj.k, m.k));
                }
                Some((z, dense, proj, audio))
            }
            Some(z) => return Err(format!("Gemma 4 Direct takes images of 1 to {TILE} soft tokens, not {}", z.budget)),
            None => None,
        };
        // The drafter's weights: its layers read the target's keys, so the head shapes are the target's.
        let mut dw = 0u64;
        let drafter = draft
            .as_ref()
            .map(|x| -> Result<_, String> {
                if hp != hid {
                    return Err(format!("Gemma 4 Direct drafts at a hidden width in multiples of 128, not {hid}"));
                }
                let (n, w) = (x.d.hid, &mut dw);
                let table = mat(&mut a, x.d.vocab, n, w)?;
                let pre = mat(&mut a, n, 2 * hid, w)?;
                let post = mat(&mut a, hid, n, w)?;
                let w_final = vec(&mut a, n * bf, w)?;
                Ok((x, table, pre, post, w_final, decoder(&mut a, &x.d, w)?))
            })
            .transpose()?;
        let block = block
            .as_ref()
            .map(|x| {
                if hp != hid {
                    return Err(format!("Gemma 4 Direct drafts at a hidden width in multiples of 128, not {hid}"));
                }
                Ok((x, block::Weights::build(&mut a, x, d, ctx, &mut dw)?))
            })
            .transpose()?;
        bytes.draft = dw;
        bytes.weights = w;

        let lpos = u64::from(ctx);
        let rope_w = |pairs: u64| 128 * pairs.div_ceil(128) * 4 * lpos;
        let mut r = 0u64;
        let rope_g = (vec(&mut a, rope_w(d.g_pairs), &mut r)?, vec(&mut a, rope_w(d.g_pairs), &mut r)?);
        let rope_s = (vec(&mut a, rope_w(d.s_pairs), &mut r)?, vec(&mut a, rope_w(d.s_pairs), &mut r)?);
        bytes.rope = r;

        // Steering direction sits before caches so state clearing never zeroes it.
        let steer_r = if let Some(sp) = steer {
            let mut sw = 0u64;
            let r_span = vec(&mut a, sp.bytes(false).direction, &mut sw)?;
            bytes.steer_weights = sw;
            Some(r_span)
        } else {
            None
        };

        let chunks = lpos / u64::from(CHUNK);
        let Caches { rings, kv, seen, global } = caches(&mut a, d, ctx, block.as_ref().map_or(0, |x| x.0.rings()))?;
        bytes.kv_ring = rings.bytes();
        bytes.kv_global = global;
        let keys = |l: Option<usize>| keys_of(&kv, l);

        // Activations: shared by the layers of a tile, one set per layer in a step.
        let t = u64::from(TILE);
        let mut ab = 0u64;
        let mut io = 0u64;
        let pw = d.n_layers as u64 * d.ple;
        let ple = ple.map(|(table, proj, norm)| Ok::<_, String>(PerLayer { table, proj, norm, rows: vec(&mut a, t * pw * bf, &mut ab)? })).transpose()?;
        let mut flow = || -> Result<Flow, String> {
            Ok(Flow {
                x: [vec(&mut a, t * hp * bf, &mut ab)?, vec(&mut a, t * hp * bf, &mut ab)?],
                emb: vec(&mut a, t * hp * bf, &mut ab)?,
                ids: vec(&mut a, t * 4, &mut io)?,
                cursor: vec(&mut a, LINE, &mut io)?,
                ext: soft.map(|_| vec(&mut a, t * 4, &mut io)).transpose()?,
                ple: ple.map(|_| vec(&mut a, t * pw * bf, &mut ab)).transpose()?,
            })
        };
        let flows = [flow()?, flow()?];
        let (g_nkv, g_dh) = d.heads(true);
        let [_, asked] = global_blocks(d);
        let gqb = |rows: u64| asked.count * rows * asked.row;
        let q = vec(&mut a, gqb(t), &mut ab)?;
        // TODO(proof #1217): two writes of one tile buffer in a program have one length.
        let inputs = (0..d.n_layers).filter(|&l| d.fp8_matrix(l, "W_qg")).count();
        let mixed = inputs > 0 && inputs < d.n_layers;
        let mut tile = |f: Flow| -> Result<Acts, String> {
            let t = acts(&mut a, d, TILE, hp, f, [f.x[0]; 2], q, &mut ab)?;
            if !mixed {
                return Ok(t);
            }
            let h8 = a.take(u64::from(TILE) * hp)?;
            ab += h8.bytes();
            Ok(Acts { h8, ..t })
        };
        let tile = [tile(flows[0])?, tile(flows[1])?];
        let mut step: Vec<Acts> = Vec::with_capacity(d.n_layers);
        let s = u64::from(rows);
        // A step runs on the first tile's flow. What a tile and the step programs behind it hold at
        // once is the step's own.
        // TODO(proof #1217): behind a prompt tile, no step program from the tail's first
        // layer on writes a byte the tile's selection still reads.
        let mut on = flows[0];
        on.ple = ple.map(|_| vec(&mut a, s * pw * bf, &mut ab)).transpose()?;
        let from = prompt_layers(d);
        let tail = if from < d.n_layers {
            on.cursor = vec(&mut a, LINE, &mut io)?;
            Some(Tail { from, sel: vec(&mut a, d.n_layers as u64 * 4, &mut io)? })
        } else {
            None
        };
        // Steering scratch for the 1-lane / staging layout (1 dose cell and projected/pre-projection
        // residuals) allocated before step so `step[steer.layer + 1].x[0]` binds directly to `step_out`.
        // Multi-lane rounds allocate their own per-lane dose cells in `LaneLayout::build`.
        // TODO(proof #1217): the staging/single `Layout` always binds exactly 1 dose slot
        // regardless of `sp.lanes` so 1-row staging steps never observe multi-lane dose slot counts.
        let steer_layout = match (steer, steer_r) {
            (Some(sp), Some(r_span)) => {
                let mut ss = 0u64;
                let doses = vec(&mut a, crate::engine::direct_steer::DOSE_CELL_BYTES.next_multiple_of(LINE), &mut ss)?;
                let step_out = vec(&mut a, s * hp * bf, &mut ss)?;
                let step_unread = vec(&mut a, s * hp * bf, &mut ss)?;
                let tile_x = [vec(&mut a, t * hp * bf, &mut ss)?, vec(&mut a, t * hp * bf, &mut ss)?];
                let tile_unread = [vec(&mut a, t * hp * bf, &mut ss)?, vec(&mut a, t * hp * bf, &mut ss)?];
                bytes.steer_scratch = ss;
                Some(G4SteerLayout {
                    layer: sp.layer,
                    spans: crate::engine::direct_steer::SteerSpans { r: r_span, doses, out: None, prefill_dose: None, lanes: 1 },
                    step_out,
                    step_unread,
                    tile_x,
                    tile_unread,
                })
            }
            _ => None,
        };
        let outs = watched.then(|| side_by_side(d.n_layers, s * hp * bf, |bytes| vec(&mut a, bytes, &mut ab))).transpose()?;
        for l in 0..d.n_layers {
            let input = if l == 0 {
                flows[0].x[0]
            } else if let Some(st) = steer_layout.as_ref().filter(|st| st.layer + 1 == l) {
                st.step_out
            } else {
                step[l - 1].x[1]
            };
            let out = match &outs {
                Some(outs) => outs[l],
                None => vec(&mut a, s * hp * bf, &mut ab)?,
            };
            let q = if d.is_global(l) { vec(&mut a, gqb(s), &mut ab)? } else { q };
            step.push(acts(&mut a, d, rows, hp, on, [input, out], q, &mut ab)?);
        }
        let soft = soft_w
            .map(|(size, dense, proj, audio)| -> Result<Embedder, String> {
                let r = u64::from(size.rows());
                let mut rows = |w: u32, el: u64| vec(&mut a, r * u64::from(w) * el, &mut ab);
                let dense = dense.map(|w| Ok::<_, String>(Dense { w, x: rows(w.k, bf)?, sum: rows(size.hid, 4)? })).transpose()?;
                Ok(Embedder { size, dense, proj, audio, n: rows(proj.k, bf)?, out: rows(proj.n, bf)? })
            })
            .transpose()?;
        // A draft pass runs alone, one row on the step's flow, with buffers by layer.
        let mut draft_acts = Vec::new();
        if let Some((x, ..)) = &drafter {
            let n = padded_hidden(&x.d);
            for _ in 0..x.d.n_layers {
                let input = draft_acts.last().map_or(flows[0].x[0], |p: &Acts| p.x[1]);
                let out = vec(&mut a, n * bf, &mut ab)?;
                draft_acts.push(acts(&mut a, &x.d, STEP_ROWS, n, on, [input, out], q, &mut ab)?);
            }
        }
        bytes.acts = ab;

        // Global attention: a tile's query rows against one chunk, every chunk's partials.
        let rows_g = (d.nh / g_nkv) * t;
        let mut sb = 0u64;
        let chunk_b = u64::from(CHUNK) * rows_g * g_nkv;
        let glob = Glob {
            scores: [vec(&mut a, chunk_b * score_el(d), &mut sb)?, vec(&mut a, chunk_b * score_el(d), &mut sb)?],
            probs: [vec(&mut a, chunk_b * global_el(d), &mut sb)?, vec(&mut a, chunk_b * global_el(d), &mut sb)?],
            units: None,
            values: d.kv8.then(|| {
                let mut one = || vec(&mut a, u64::from(CHUNK) * g_dh * g_nkv, &mut sb);
                Ok::<_, String>([one()?, one()?])
            }).transpose()?,
            part: vec(&mut a, g_dh * rows_g * g_nkv * chunks * 4, &mut sb)?,
            stats: vec(&mut a, STATS_ROW * rows_g * g_nkv * chunks, &mut sb)?,
        };
        bytes.attn = sb;

        let sel = vec(&mut a, LINE, &mut io)?;
        let fin = vec(&mut a, s * hp * bf, &mut io)?;
        let logits = vec(&mut a, s * d.vocab * bf, &mut io)?;
        let capped = vec(&mut a, s * d.vocab * bf, &mut io)?;
        let draft = drafter
            .map(|(x, table, pre, post, w_final, layers)| -> Result<Drafter, String> {
                let seen = (0..x.d.n_layers).map(|l| keys(if x.d.is_global(l) { d.src_g } else { d.src_s })).collect::<Result<Vec<_>, _>>()?;
                let n = padded_hidden(&x.d);
                let dec = Decoder { d: x.d.clone(), ctx, hp: u32w(n, "drafter width")?, layers, w_final, kv: vec![None; x.d.n_layers], seen, rope_g, rope_s, glob };
                Ok(Drafter {
                    dec,
                    k: x.k,
                    pre,
                    post,
                    table,
                    cat: vec(&mut a, u64::from(x.k) * 2 * hp * bf, &mut io)?,
                    acts: draft_acts,
                    y: vec(&mut a, n * bf, &mut io)?,
                    tok: vec(&mut a, s * LINE, &mut io)?,
                    out: vec(&mut a, LINE, &mut io)?,
                    sel: vec(&mut a, LINE, &mut io)?,
                    states: fin,
                    state_rows: u32w(s, "a step")?,
                })
            })
            .transpose()?;
        let lists = vec(&mut a, s * LIST_BYTES, &mut io)?;
        let block = block
            .map(|(x, w)| {
                let kv = x.kv(rings, rings.bytes() - x.rings())?;
                Block::build(&mut a, x, w, rope_s, kv, &mut bytes.acts, &mut io)
            })
            .transpose()?;
        bytes.io = io;

        let used = a.used();
        debug_assert_eq!(used, bytes.total());
        let dec = Decoder { d: d.clone(), ctx, hp: u32w(hp, "hidden width")?, layers, w_final, kv, seen, rope_g, rope_s, glob };
        Ok(Self {
            dec,
            embed,
            embed_scale,
            ple,
            tail,
            rings,
            tile,
            rows,
            step,
            sel,
            soft,
            draft,
            block,
            fin,
            logits,
            capped,
            lists,
            suppress: suppress.clone(),
            steer: steer_layout,
            watched: *watched,
            bytes,
            base: a.base,
            end: a.base + used,
        })
    }

    /// Bytes of the whole layout.
    pub(crate) fn total(&self) -> u64 {
        self.end - self.base
    }

    /// Offset of `s` inside the layout (for uploads to the session's buffer).
    pub(crate) fn offset(&self, s: Span) -> u64 {
        s.address() - self.base
    }
}

/// One lane of a load that serves several.
#[derive(Clone, Debug)]
pub(crate) struct Seat {
    /// The one-lane layout over the lane's own caches, for the steps the lane takes alone: with a
    /// drafter their states go to rows of its own. Its position, its tokens and the state its drafts
    /// start from lie in lines of its own too, so the passes of its drafter also serve a step that all
    /// lanes share.
    pub(crate) own: Layout,
    pub(crate) rings: Span,
}

/// A step of as many rows of every lane.
#[derive(Clone, Debug)]
pub(crate) struct Round {
    /// Rows of a lane.
    pub(crate) each: u32,
    /// The one-lane layout with the step's buffers in the places of its own. With more than a row of a
    /// lane it reads the tokens of all lanes' drafters.
    pub(crate) step: Layout,
    /// By lane and layer, the lane's rows of the step's attention buffers. Behind the attention a
    /// step's rows run together, on the step's own.
    pub(crate) acts: Vec<Vec<Acts>>,
    /// The same for the layers of the drafter ([`Layout::draft`] of the step), whose passes have a row
    /// of every lane. Empty without one.
    pub(crate) drafting: Vec<Vec<Acts>>,
    /// The choice behind each row i32, lane after lane.
    pub(crate) picks: Span,
}

/// Bytes of the lanes by category.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneBytes {
    pub(crate) kv_global: u64,
    pub(crate) kv_ring: u64,
    /// The rings at kept prompt positions.
    pub(crate) kept: u64,
    /// The shelves: whole chunks of the global caches, and the rings at one position each.
    pub(crate) park: u64,
    /// Per-lane dose cells and projected residual workspace when `--steer` is configured.
    pub(crate) steer_scratch: u64,
    /// The step's buffers, up to a whole page.
    pub(crate) work: u64,
}

impl LaneBytes {
    pub(crate) fn total(&self) -> u64 {
        self.kv_global + self.kv_ring + self.kept + self.park + self.steer_scratch + self.work
    }
}

/// Multi-lane activation steering dose cells (`plain` 1 row/lane, optional `drafted` `each` rows/lane).
#[derive(Clone, Copy, Debug)]
pub(crate) struct G4LaneSteer {
    pub(crate) plain_doses: Span,
    pub(crate) drafted_doses: Option<Span>,
    pub(crate) lanes: u32,
    pub(crate) each: u32,
}

/// What the lanes of a load hold beside its one-lane layout, whose prompt programs read every
/// lane's prompt: caches of their own, and the buffers of a step with a row for each.
#[derive(Clone, Debug)]
pub(crate) struct LaneLayout {
    /// The step of one row a lane, and with a drafter the one that verifies the drafts of every lane.
    pub(crate) plain: Round,
    pub(crate) drafted: Option<Round>,
    pub(crate) seats: Vec<Seat>,
    /// Each lane's position (word 0 of a line of its own).
    #[cfg(test)]
    pub(crate) cursors: Span,
    /// What the host writes for a step of one row a lane: the tokens, then the positions.
    pub(crate) inputs: Span,
    /// What it writes for a drafted one, a line each: the lanes' positions, the states their drafts
    /// start from, and `each` tokens of every lane. And what it reads: those tokens and the choices.
    pub(crate) drafts: Option<[Span; 2]>,
    /// Per-lane steering dose cells when `--steer` is configured (`None` when off: 0 bytes).
    pub(crate) steer: Option<G4LaneSteer>,
    /// The rings of the kept positions, lane after lane, then those of each shelf.
    pub(crate) kept: Vec<Span>,
    /// The first chunks of the global caches ([`super::reuse::rows`]) of each parked prompt.
    pub(crate) shelves: Vec<Vec<Span>>,
    pub(crate) bytes: LaneBytes,
    pub(crate) base: u64,
}

impl LaneLayout {
    /// The bytes `lanes` lanes that keep `kept` take beside `one`.
    pub(crate) fn plan(one: &Layout, lanes: u32, kept: LaneKeep) -> Result<Self, String> {
        Self::build(one, lanes, kept, PLAN_BASE, u64::MAX)
    }

    /// Lays the lanes out from `base` on, in an allocation of `room` bytes.
    // TODO(proof #1217): no byte of a lane's caches, attention rows, cursor or kept rings is
    // another lane's or a shelf's, and a shelf has whole chunks of every global cache.
    pub(crate) fn build(one: &Layout, lanes: u32, kept: LaneKeep, base: u64, room: u64) -> Result<Self, String> {
        // TODO(proof #1217): an admitted load has 1 to MAX_LANES lanes.
        if lanes == 0 || lanes > MAX_LANES {
            return Err(format!("Gemma 4 Direct runs up to {MAX_LANES} lanes, not {lanes}"));
        }
        if one.block.is_some() {
            return Err("Gemma 4 Direct runs a block drafter on one lane".into());
        }
        let (d, n, bf) = (&one.d, u64::from(lanes), 2u64);
        let hp = u64::from(one.hp);
        let arena = Arena::hbm(base, room.min(256 << 30)).map_err(|e| format!("Gemma 4 Direct lanes: {e}"))?;
        let mut a = Bump { arena, base };
        let mut bytes = LaneBytes::default();
        let own = (0..lanes).map(|_| caches(&mut a, d, one.ctx, 0)).collect::<Result<Vec<_>, _>>()?;
        bytes.kv_ring = own.iter().map(|c| c.rings.bytes()).sum();
        bytes.kv_global = own.iter().map(|c| c.global).sum();
        let of = super::reuse::rows(one);
        // (one chunk of every global cache, which only a load with shelves has to have)
        let chunk_bytes: Vec<u64> = if kept.shelves > 0 { of.caches.iter().map(|c| c.bytes() / of.chunks).collect() } else { Vec::new() };
        let plan = kept.retention(n, one.rings.bytes(), of.chunk_rows, &chunk_bytes)?;
        let mut cache = |c: usize| a.take(plan.cache_bytes(c)?);
        let shelves = (0..kept.shelves).map(|_| (0..chunk_bytes.len()).map(&mut cache).collect()).collect::<Result<Vec<Vec<_>>, _>>()?;
        let kept = plan.states(|bytes| a.take(bytes))?;
        let (positions, parked) = kept.split_at(plan.lane_places);
        bytes.kept = positions.iter().map(|s| s.bytes()).sum();
        bytes.park = shelves.iter().flatten().chain(parked).map(|s| s.bytes()).sum();
        // (the host writes the tokens and the cursors at once, and the cursors with what follows them)
        let ids = a.take(n * 4)?;
        let cursors = a.take(n * LINE)?;
        // A lane's own steps leave their choices in the line right behind its tokens, so the host reads
        // both at once and nothing else. That is the first token line of the next lane: every step has the
        // token lines it reads written before it.
        // TODO(proof #1217): no step reads a token line that the host or a draft pass has not
        // written since the last step of any lane.
        let tokens = n * u64::from(one.rows) * LINE;
        let drafter = one.draft.as_ref().map(|dr| -> Result<_, String> {
            let (sel, lines, out) = (a.take(n * LINE)?, a.take(tokens + LINE)?, a.take(n * u64::from(one.rows) * 4)?);
            Ok((dr, [sel, lines.subspan(0, tokens).map_err(|e| e.to_string())?, lines, out]))
        }).transpose()?;
        let across = |from: Span, to: Span| {
            let at = from.address() - base;
            a.arena.backing().subspan(at, to.address() + to.bytes() - from.address()).map_err(|e| format!("Gemma 4 Direct lanes: {e}"))
        };
        let inputs = across(ids, cursors)?;
        let drafts = drafter.map(|(_, [_, tok, _, out])| Ok::<_, String>([across(cursors, tok)?, across(tok, out)?])).transpose()?;
        // The states a drafter goes on from: those of each lane's own steps, which a drafted step of all
        // lanes writes too, then those of the steps of one row a lane. (Without one no step reads them
        // again.)
        let state = hp * bf;
        let each = if one.draft.is_some() { u64::from(one.rows) } else { 0 };
        let states = a.take((n * each + n) * state)?;
        let rows_of = |from: u64, rows: u64| states.subspan(from * state, rows * state).map_err(|e| format!("Gemma 4 Direct lane states: {e}"));
        // (the images of a prompt are the tiles' alone)
        let flow = Flow { ext: None, ids, cursor: cursors, ..one.tile[0].flow };
        let picks = a.take(n * 4)?;
        let mut steer_scratch = 0u64;
        let lane_steer = if one.steer.is_some() {
            let s0 = a.used();
            let plain_doses = a.take((n * crate::engine::direct_steer::DOSE_CELL_BYTES).next_multiple_of(LINE))?;
            let drafted_doses = (each > 0)
                .then(|| a.take((n * each * crate::engine::direct_steer::DOSE_CELL_BYTES).next_multiple_of(LINE)))
                .transpose()?;
            steer_scratch += a.used() - s0;
            Some(G4LaneSteer { plain_doses, drafted_doses, lanes, each: one.rows })
        } else {
            None
        };
        let plain = round(
            &mut a,
            one,
            lanes,
            STEP_ROWS,
            flow,
            rows_of(n * each, n)?,
            picks,
            None,
            lane_steer.map(|s| s.plain_doses),
            &mut steer_scratch,
        )?;
        let drafted = drafter
            .map(|(dr, [sel, tok, _, out])| {
                let state_rows = u32::try_from(n * each + n).map_err(|_| "too many lane states")?;
                let all = Drafter { tok, out, sel, states, state_rows, ..dr.clone() };
                round(
                    &mut a,
                    one,
                    lanes,
                    one.rows,
                    flow,
                    rows_of(0, n * each)?,
                    out,
                    Some(all),
                    lane_steer.and_then(|s| s.drafted_doses),
                    &mut steer_scratch,
                )
            })
            .transpose()?;
        let total = a.used().next_multiple_of(4096);
        bytes.steer_scratch = steer_scratch;
        bytes.work = total - bytes.kv_ring - bytes.kv_global - bytes.kept - bytes.park - bytes.steer_scratch;
        if total > room {
            return Err(format!("Gemma 4 Direct lanes of {total} bytes in {room}"));
        }
        let seats = own.into_iter().enumerate().map(|(i, c)| -> Result<Seat, String> {
            let line = cursors.subspan(i as u64 * LINE, LINE).map_err(|e| format!("lane {i} cursor: {e}"))?;
            let of = |a: &Acts| Acts { flow: Flow { cursor: line, ..a.flow }, ..*a };
            let fin = if each > 0 { rows_of(i as u64 * each, each)? } else { one.fin };
            let part = |s: Span, each: u64| s.subspan(i as u64 * each, each).map_err(|e| format!("lane {i} drafts: {e}"));
            let draft = drafter.map(|(dr, [sel, tok, lines, _])| -> Result<Drafter, String> {
                let reads = |x: usize| keys_of(&c.kv, if dr.dec.d.is_global(x) { d.src_g } else { d.src_s });
                let seen = (0..dr.dec.d.n_layers).map(reads).collect::<Result<_, _>>()?;
                let state_rows = u32::try_from(n * each + n).map_err(|_| "too many lane states")?;
                let acts = dr.acts.iter().map(of).collect();
                let (sel, tok) = (part(sel, LINE)?, part(tok, u64::from(one.rows) * LINE)?);
                let out = lines.subspan(tok.address() + tok.bytes() - lines.address(), LINE).map_err(|e| format!("lane {i} choices: {e}"))?;
                Ok(Drafter { dec: Decoder { seen, ..dr.dec.clone() }, acts, tok, out, sel, states, state_rows, ..dr.clone() })
            }).transpose()?;
            let dec = Decoder { kv: c.kv, seen: c.seen, ..one.dec.clone() };
            // A lane's own `alone` step broadcasts lane `i`'s single 256B cell across all 1..=one.rows rows.
            let seat_steer = match (one.steer, lane_steer) {
                (Some(st1), Some(ls)) => {
                    let cell = ls
                        .plain_doses
                        .subspan(i as u64 * crate::engine::direct_steer::DOSE_CELL_BYTES, crate::engine::direct_steer::DOSE_CELL_BYTES)
                        .map_err(|e| format!("lane {i} steer dose: {e}"))?;
                    Some(G4SteerLayout {
                        spans: crate::engine::direct_steer::SteerSpans { doses: cell, lanes: 1, ..st1.spans },
                        ..st1
                    })
                }
                _ => None,
            };
            Ok(Seat { own: Layout { dec, fin, draft, steer: seat_steer, step: one.step.iter().map(of).collect(), ..one.clone() }, rings: c.rings })
        });
        let seats = seats.collect::<Result<_, _>>()?;
        Ok(Self { plain, drafted, seats, #[cfg(test)] cursors, inputs, drafts, steer: lane_steer, kept, shelves, bytes, base })
    }
}

/// The output rows of `layers` layers, `bytes` each, one behind the other: a row of all of them is one
/// transfer for a reader.
// TODO(proof #1217): each layer has rows of its own, in the order of the layers.
fn side_by_side(layers: usize, bytes: u64, take: impl FnOnce(u64) -> Result<Span, String>) -> Result<Vec<Span>, String> {
    let all = take(layers as u64 * bytes)?;
    (0..layers as u64).map(|l| all.subspan(l * bytes, bytes).map_err(|e| format!("the rows of layer {l}: {e}"))).collect()
}

/// The buffers of a step of `each` rows of every lane, whose tokens and positions are those of `flow`
/// (or the drafter's tokens), beside its states `fin` and its choices.
// TODO(proof #1217): rows `lane * each..(lane + 1) * each` of a step are that lane's, in every
// buffer of it.
#[allow(clippy::too_many_arguments)]
fn round(
    a: &mut Bump,
    one: &Layout,
    lanes: u32,
    each: u32,
    flow: Flow,
    fin: Span,
    picks: Span,
    mut draft: Option<Drafter>,
    round_doses: Option<Span>,
    steer_scratch: &mut u64,
) -> Result<Round, String> {
    let (d, rows, hp, bf) = (&one.d, lanes * each, u64::from(one.hp), 2u64);
    if rows > TILE {
        return Err(format!("Gemma 4 Direct steps have up to {TILE} rows, not {rows}"));
    }
    let n = u64::from(rows);
    let flow = Flow { ple: flow.ple.map(|_| a.take(n * d.n_layers as u64 * d.ple * bf)).transpose()?, ..flow };
    // TODO(proof #1217): when `--steer` is configured on multi-lane Gemma 4, each round
    // gets its own strict-SSA `step_out` / `step_unread` buffers and layer `sl + 1` binds `step_out`
    // directly while `step[sl].x[1]` preserves the unsteered residual.
    let round_steer = match (one.steer, round_doses) {
        (Some(st1), Some(doses)) => {
            let s0 = a.used();
            let step_out = a.take(n * hp * bf)?;
            let step_unread = a.take(n * hp * bf)?;
            *steer_scratch += a.used() - s0;
            Some(G4SteerLayout {
                layer: st1.layer,
                spans: crate::engine::direct_steer::SteerSpans {
                    r: st1.spans.r,
                    doses,
                    out: None,
                    prefill_dose: None,
                    lanes: rows,
                },
                step_out,
                step_unread,
                tile_x: st1.tile_x,
                tile_unread: st1.tile_unread,
            })
        }
        _ => None,
    };
    let (nkv, dh) = d.heads(true);
    let mut step: Vec<Acts> = Vec::with_capacity(d.n_layers);
    let outs = one.watched.then(|| side_by_side(d.n_layers, n * hp * bf, |bytes| a.take(bytes))).transpose()?;
    for l in 0..d.n_layers {
        let input = if let Some(st) = round_steer.as_ref().filter(|st| st.layer + 1 == l) {
            st.step_out
        } else {
            step.last().map_or(flow.x[0], |p| p.x[1])
        };
        let out = match &outs {
            Some(outs) => outs[l],
            None => a.take(n * hp * bf)?,
        };
        let q = if d.is_global(l) { a.take(dh * (d.nh / nkv) * n * nkv * global_el(d))? } else { one.tile[0].gqb };
        step.push(acts(a, d, rows, hp, flow, [input, out], q, &mut 0)?);
    }
    if let Some(dr) = &mut draft {
        // (its passes run before the step, on buffers of their own)
        let (d, n, hid) = (&dr.dec.d, u64::from(lanes), u64::from(dr.dec.hp));
        let (nkv, dh) = d.heads(true);
        let flow = Flow { ple: None, ..flow };
        dr.cat = a.take(u64::from(dr.k) * n * 2 * hp * bf)?;
        dr.y = a.take(n * hid * bf)?;
        dr.acts.clear();
        for l in 0..d.n_layers {
            let input = dr.acts.last().map_or(flow.x[0], |p| p.x[1]);
            let out = a.take(n * hid * bf)?;
            let q = if d.is_global(l) { a.take(dh * (d.nh / nkv) * n * nkv * global_el(d))? } else { one.tile[0].gqb };
            dr.acts.push(acts(a, d, lanes, hid, flow, [input, out], q, &mut 0)?);
        }
    }
    let step = Layout { rows, fin, logits: a.take(n * d.vocab * bf)?, capped: a.take(n * d.vocab * bf)?, lists: a.take(n * LIST_BYTES)?, step, draft, steer: round_steer, ..one.clone() };
    let of = |dec: &Decoder, step: &[Acts], each: u32| -> Result<Vec<Vec<Acts>>, String> {
        let lane = |lane: u32| {
            let line = flow.cursor.subspan(u64::from(lane) * LINE, LINE).map_err(|e| format!("lane {lane} cursor: {e}"))?;
            step.iter().enumerate().map(|(l, x)| lane_acts(&dec.d, &dec.layers[l], l, x, [lane, lanes, each].map(u64::from), line)).collect()
        };
        (0..lanes).map(lane).collect()
    };
    let acts = of(&one.dec, &step.step, each)?;
    let drafting = step.draft.as_ref().map_or(Ok(vec![]), |dr| of(&dr.dec, &dr.acts, STEP_ROWS))?;
    Ok(Round { each, step, acts, drafting, picks })
}

/// The `rows` rows of `lane` of `lanes` of the buffers `a` a step's attention in layer `l` reads and
/// writes, as those of a pass of those rows whose first position is in `cursor`.
fn lane_acts(d: &G4Dims, w: &LayerWeights, l: usize, a: &Acts, [lane, lanes, rows]: [u64; 3], cursor: Span) -> Result<Acts, String> {
    let of = |s: Span, each: u64| s.subspan(lane * each, each).map_err(|e| format!("layer {l}, lane {lane}: {e}"));
    let share = |s: Span| of(s, s.bytes() / lanes);
    let row = |s: Span, m: Option<Mat>| m.map_or(Ok(s), |m| of(s, rows * u64::from(m.n) * 2));
    let glob = d.is_global(l);
    Ok(Acts {
        flow: Flow { cursor, ..a.flow },
        gqb: if glob { share(a.gqb)? } else { a.gqb },
        q: row(a.q, Some(w.q))?,
        k: row(a.k, w.k)?,
        v: row(a.v, w.v)?,
        core: of(a.core, rows * u64::from(w.o.k) * w.o.el())?,
        ring: Ring { qb: share(a.ring.qb)?, scores: share(a.ring.scores)?, probs: share(a.ring.probs)?, part: share(a.ring.part)?, stats: share(a.ring.stats)? },
        ..*a
    })
}

/// The load's whole HBM need: the layout and the session's own reserve.
pub(crate) fn session_bytes(layout_bytes: u64) -> u64 {
    layout_bytes.next_multiple_of(4096) + crate::engine::shared::session_size::STOCK_RESERVE
}

/// Refuses a plan that does not fit `usable` bytes, with the numbers.
// TODO(proof #1217): an admitted load's session bytes never exceed `usable`.
pub(crate) fn check_fit(layout: &Layout, usable: u64) -> Result<u64, String> {
    let need = session_bytes(layout.total());
    crate::core::hbm::check_hbm_fit(need, usable).map_err(|_| {
        let b = layout.bytes;
        crate::engine::direct_hbm::no_room(format!(
            "Gemma 4 Direct at {} positions needs {need} bytes of HBM (weights {}, RoPE {}, steer {}, global K/V {}, \
             sliding rings {}, activations {}, attention {}, I/O {}, session {}), {usable} usable: {} short",
            layout.ctx,
            b.weights,
            b.rope,
            b.steer_weights + b.steer_scratch,
            b.kv_global,
            b.kv_ring,
            b.acts,
            b.attn,
            b.io,
            need - layout.total(),
            need - usable
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppressed_ids_become_runs_below_the_vocabulary() {
        assert_eq!(runs(&[258_882, 258_883], 262_144), Ok(vec![[258_882, 2]]));
        assert_eq!(runs(&[1, 3, 4, 5, 9, 700], 9), Ok(vec![[1, 1], [3, 3]]));
        assert_eq!(runs(&[], 9), Ok(vec![]));
        assert!(runs(&[4, 3], 9).is_err());
        assert!(runs(&(0..40).step_by(2).collect::<Vec<_>>(), 100).is_err(), "too many runs");
        let long: Vec<u32> = (0..super::super::kernels::BAN_MAX + 5).collect();
        assert_eq!(runs(&long, 262_144), Ok(vec![[0, super::super::kernels::BAN_MAX], [super::super::kernels::BAN_MAX, 5]]));
    }
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    const GIB: u64 = 1 << 30;

    fn sizes() -> Vec<(&'static str, G4Dims, u64)> {
        vec![
            ("E2B", dims(&e2b()).unwrap(), 131_072),
            ("E4B", dims(&e4b()).unwrap(), 131_072),
            ("12B", dims(&b12()).unwrap(), 262_144),
            ("31B", dims(&b31()).unwrap(), 262_144),
        ]
    }

    /// A load that drafts four tokens with the size's own drafter.
    fn drafting(d: &G4Dims) -> Extra {
        let own = Draft { d: super::super::draft::tests::assist(d).decoder_dims(d), k: 4 };
        Extra { draft: Some(own), ..Default::default() }
    }

    fn spans(l: &Layout) -> Vec<Span> {
        let mut v = vec![l.embed.span, l.embed_scale, l.w_final, l.rope_g.0, l.rope_g.1, l.rope_s.0, l.rope_s.1];
        let own = l.draft.iter();
        v.extend(own.clone().flat_map(|d| [d.pre.span, d.post.span, d.table.span, d.dec.w_final, d.cat, d.y, d.tok, d.out, d.sel]));
        v.extend(own.clone().flat_map(|d| d.acts.iter().map(|a| a.x[1])));
        if let Some(x) = l.ple {
            v.extend([x.table, x.proj.span, x.norm, x.rows]);
        }
        if let Some(x) = l.tail {
            v.extend([x.sel, l.step[0].flow.cursor]);
        }
        v.extend(l.step[0].flow.ple);
        for w in l.layers.iter().chain(own.clone().flat_map(|d| &d.dec.layers)) {
            v.extend([w.w_in, w.w_pa, w.w_post, w.w_pf, w.ls, w.q.span, w.qn, w.o.span, w.gate.span, w.up.span, w.down.span]);
            v.extend(w.k.map(|m| m.span));
            v.extend(w.v.map(|m| m.span));
            v.extend(w.kn);
            v.extend(w.scales);
            if let Some((g, p, n)) = w.ple {
                v.extend([g.span, p.span, n]);
            }
        }
        for kv in l.kv.iter().flatten() {
            v.extend([kv.k, kv.v]);
        }
        for a in &l.tile {
            v.extend(a.flow.x);
            v.extend([a.flow.emb, a.flow.ids, a.flow.cursor]);
            v.extend(a.flow.ple);
        }
        for a in l.tile.iter().chain(&l.step).chain(own.flat_map(|d| &d.acts)) {
            v.extend((a.h8 != a.h).then_some(a.h8));
            v.extend([a.h, a.h2, a.q, a.k, a.v, a.core, a.o, a.gate, a.up, a.m, a.mo]);
            v.extend(a.ple.iter().flat_map(|x| [x.x, x.y, x.gate, x.m, x.o]));
            let r = a.ring;
            v.extend([r.qb, r.scores, r.probs, r.part, r.stats]);
        }
        v.extend(l.step.iter().map(|a| a.x[1]));
        v.push(l.tile[0].gqb);
        v.extend(l.step.iter().enumerate().filter(|&(i, _)| l.d.is_global(i)).map(|(_, a)| a.gqb));
        let g = l.glob;
        v.extend([g.scores[0], g.scores[1], g.probs[0], g.probs[1], g.part, g.stats]);
        v.extend(g.values.iter().flatten());
        v.extend([l.sel, l.fin, l.logits, l.capped, l.lists]);
        v.extend(l.block.iter().flat_map(Block::spans));
        v
    }

    /// The buffers of the lanes' steps, which their recorded programs name. A change here needs a card again.
    /// Only a load whose lanes the observatory watches has others, and it takes no more memory. (What is
    /// digested is the printed layout: a field that is new or has another name changes it too, and no address.)
    #[test]
    fn lanes_that_nobody_watches_keep_their_addresses() {
        let digest = |spec: &ModelSpec, fp8, watched| {
            let d = G4Dims { fp8, ..dims(spec).unwrap() };
            let one = Layout::plan(&d, 8192, &Extra { watched, ..drafting(&d) }).unwrap();
            let l = LaneLayout::build(&one, 4, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
            let step = |r: &Round| format!("{:?}", (&r.step.step, &r.acts, &r.drafting, [r.step.fin, r.step.logits, r.step.capped, r.picks]));
            let all: String = [&l.plain, l.drafted.as_ref().unwrap()].map(step).concat();
            (crate::synapse::recipe_cache::sha256_hex(all.as_bytes())[..16].to_string(), one.end, l.bytes)
        };
        let kept = [(e4b(), false), (b12(), true), (b31(), false)].map(|(spec, fp8)| {
            let [plain, seen] = [false, true].map(|watched| digest(&spec, fp8, watched));
            assert!(plain.0 != seen.0 && (plain.1, plain.2) == (seen.1, seen.2));
            plain.0
        });
        assert_eq!(kept, ["d73e2f92e3ce9833", "a8e30a78fec0d1ed", "83ad6a1d37154c18"]);
    }

    #[test]
    fn every_context_of_every_size_is_laid_out_without_overlap() {
        let plain = sizes().into_iter().map(|(name, d, limit)| (name, d, limit, Extra::default()));
        let drafting = [("E4B drafting", e4b(), 131_072), ("12B drafting", b12(), 262_144), ("31B drafting", b31(), 262_144)].map(|(name, spec, limit)| {
            let d = dims(&spec).unwrap();
            let extra = drafting(&d);
            (name, d, limit, extra)
        });
        let codes = ("12B FP8", G4Dims { fp8: true, ..dims(&b12()).unwrap() }, 262_144, Extra::default());
        for (name, d, limit, extra) in plain.chain(drafting).chain([codes]) {
            let mut last = 0;
            let n = contexts(limit).count() as u64;
            assert_eq!(n, limit / u64::from(CHUNK), "{name}");
            for ctx in contexts(limit) {
                let l = Layout::plan(&d, ctx, &extra).unwrap_or_else(|e| panic!("{name} {ctx}: {e}"));
                assert_eq!(l.total(), l.bytes.total(), "{name} {ctx}");
                assert!(l.total() > last, "{name} {ctx}: the plan grows with the context");
                last = l.total();
                // Probe every context only on a stride: the overlap scan is quadratic.
                if ctx % (16 * CHUNK) == 0 || ctx == CHUNK {
                    let mut s = spans(&l);
                    s.sort_by_key(|s| s.address());
                    for p in s.windows(2) {
                        assert!(p[0].address() + p[0].bytes() <= p[1].address(), "{name} {ctx}: overlap");
                    }
                    for x in &s {
                        assert_eq!(x.address() % LINE, 0, "{name} {ctx}: alignment");
                        assert!(x.address() + x.bytes() <= l.end);
                    }
                }
            }
        }
    }

    #[test]
    fn caches_hold_every_position_of_the_context_and_rings_a_window_and_a_tile() {
        for (name, d, limit) in sizes() {
            assert!(d.ring >= d.window + u64::from(TILE) - 1, "{name}");
            for ctx in [CHUNK, limit as u32] {
                let l = Layout::plan(&d, ctx, &Extra::default()).unwrap();
                let mut global = 0;
                let mut ring = 0;
                for (i, kv) in l.kv.iter().enumerate() {
                    assert_eq!(kv.is_some(), !d.is_shared(i), "{name} layer {i}");
                    let Some(kv) = kv else { continue };
                    let glob = d.is_global(i);
                    let (nkv, dh) = d.heads(glob);
                    let rows = if glob { u64::from(ctx) } else { d.ring };
                    assert_eq!(kv.k.bytes(), (nkv * rows * dh * 2).next_multiple_of(LINE), "{name} {i}");
                    assert_eq!(kv.v.bytes(), kv.k.bytes());
                    if glob { global += 2 * kv.k.bytes() } else { ring += 2 * kv.k.bytes() }
                }
                assert_eq!(global, l.bytes.kv_global);
                assert_eq!(ring, l.bytes.kv_ring);
            }
        }
    }

    #[test]
    fn every_size_runs_at_its_own_width() {
        for (name, d, _) in sizes() {
            let l = Layout::plan(&d, CHUNK, &Extra::default()).unwrap();
            assert_eq!(u64::from(l.hp), d.hid, "{name}");
            for w in &l.layers {
                for m in [&w.q, &w.o, &w.gate, &w.up, &w.down].into_iter().chain(&w.k).chain(&w.v) {
                    assert_eq!([m.n, m.k], m.src, "{name}");
                }
            }
        }
        assert_eq!((pad(1), pad(128), pad(3841)), (128, 128, 3968));
    }

    #[test]
    fn a_kept_group_takes_its_bf16_bytes_and_no_others() {
        for (name, d, _) in sizes() {
            let plan = |sites: &[&str]| Layout::plan(&G4Dims { fp8: true, bf16_sites: sites.iter().map(|s| s.to_string()).collect(), ..d.clone() }, CHUNK, &Extra::default()).unwrap();
            let (all, some) = (plan(&[]), plan(&["L0_h", "L1_core", "L2_h2"]));
            let codes = |w: &LayerWeights| [w.q.fp8, w.o.fp8, w.gate.fp8, w.up.fp8, w.down.fp8];
            assert_eq!(codes(&some.layers[0]), [false, true, true, true, true], "{name}");
            assert_eq!(codes(&some.layers[1]), [true, false, true, true, true], "{name}");
            assert_eq!(codes(&some.layers[2]), [true, true, false, false, false], "{name}");
            assert!(some.layers[0].k.into_iter().chain(some.layers[0].v).all(|m| !m.fp8) && codes(&some.layers[3]) == [true; 5], "{name}");
            let bytes = |m: &Mat| u64::from(m.n) * u64::from(m.k);
            let (a, b, c) = (&some.layers[0], &some.layers[1], &some.layers[2]);
            let more: u64 = [a.q, b.o, c.gate, c.up, c.down].iter().chain(&a.k).chain(&a.v).map(bytes).sum();
            assert_eq!(some.bytes.weights, all.bytes.weights + more, "{name}");
            let whole = plan(&["L0_h", "L0_core", "L0_h2"]);
            assert!(whole.layers[0].scales.is_none() && whole.layers[1].scales.is_some(), "{name}: a layer without codes needs no table");
        }
    }

    #[test]
    fn an_fp8_load_halves_its_dense_matrices_and_nothing_else() {
        for (name, d, _) in sizes() {
            let bf16 = Layout::plan(&d, CHUNK, &Extra::default()).unwrap();
            let fp8 = Layout::plan(&G4Dims { fp8: true, ..d.clone() }, CHUNK, &Extra::default()).unwrap();
            let dense: u64 = bf16.layers.iter().flat_map(|w| [w.q, w.o, w.gate, w.up, w.down].into_iter().chain(w.k).chain(w.v)).map(|m| m.span.bytes()).sum();
            let tables = d.n_layers as u64 * 256;
            assert_eq!(fp8.bytes.weights, bf16.bytes.weights - dense / 2 + tables, "{name}");
            assert_eq!(fp8.total() - fp8.bytes.weights, bf16.total() - bf16.bytes.weights, "{name}");
            assert!(!fp8.embed.fp8 && fp8.layers.iter().all(|w| w.q.fp8 && w.scales.is_some()));
            assert!(bf16.layers.iter().all(|w| !w.q.fp8 && w.scales.is_none()));
        }
    }

    #[test]
    fn the_largest_contexts_of_12b_and_31b_fit_a_card_and_a_small_budget_is_refused() {
        // HL-225: 96 GiB of HBM, about 1 GiB taken by the driver at start (measured 95.06 GiB free).
        let usable = crate::core::hbm::usable_hbm_bytes(96 * GIB, GIB, 0);
        for (name, d, limit) in sizes() {
            let l = Layout::plan(&d, limit as u32, &Extra::default()).unwrap();
            check_fit(&l, usable).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        // Drafting at the largest context leaves room for kept prompts, a copy of the rings each.
        for (spec, kept) in [(b12(), 103), (b31(), 6)] {
            let d = dims(&spec).unwrap();
            let l = Layout::plan(&d, 262_144, &drafting(&d)).unwrap();
            assert_eq!((usable - session_bytes(l.total())) / l.bytes.kv_ring, kept, "{} layers", d.n_layers);
        }
        let l = Layout::plan(&dims(&b31()).unwrap(), 262_144, &Extra::default()).unwrap();
        let e = check_fit(&l, 40 * GIB).unwrap_err();
        assert!(e.contains("needs") && e.contains("short") && e.contains(&format!("{}", 40 * GIB)), "{e}");
    }

    #[test]
    fn a_context_is_a_multiple_of_the_chunk_up_to_the_limit() {
        assert_eq!(check_context(4096, 262_144), Ok(4096));
        assert_eq!(check_context(262_144, 262_144), Ok(262_144));
        assert!(check_context(0, 262_144).is_err());
        assert!(check_context(4097, 262_144).is_err());
        assert!(check_context(266_240, 262_144).is_err());
    }
}

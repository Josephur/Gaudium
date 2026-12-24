//! Geometry and HBM layout of a Gemma 4 Direct load, derived from the checkpoint's
//! description ([`G4Dims`]) and the requested context. Nothing here names a model size:
//! every extent follows from `config.json`, the prompt tile and the matrix engine's walks.
//!
//! The layout is built twice from the same code: without a device (at [`PLAN_BASE`]) for the
//! memory plan the parent checks before it asks for the card, and at the session's arena for
//! the programs. A context that does not fit is refused with its byte count.
use crate::core::kv_cache::KV8_TABLE_LEN;
use crate::engine::gemma4::{G4Dims, G4NormMode, G4_CHUNK};
use crate::model_spec::ModelSpec;
use g2cf_exec::arena::{Arena, Span};

/// Rows of a prompt tile.
pub(crate) const TILE: u32 = 512;
/// Keys of one global-attention chunk (the family's cache bucket: one score row block per chunk).
pub(crate) const CHUNK: u32 = G4_CHUNK as u32;
/// Alignment of every buffer (one cache line).
const LINE: u64 = 128;
/// A user-HBM address for building the layout without a device.
pub(crate) const PLAN_BASE: u64 = 0x1001_6000_8000_0000;
/// Lanes of one row of softmax statistics (`{64, 2}` f32: max and sum).
const STATS_ROW: u64 = 64 * 2 * 4;

/// A width as the matrix engine carries it: the packed walks (`Gemm::bf16_long_nk`,
/// `Gemm::bf16_panel_nk`) take K and N in multiples of 128. A width between two is carried with
/// zero padding: zero weight columns and zero activation channels add nothing.
// TODO(rusty-bends-overhaul): pad(w) >= w, pad(w) - w < 128 and pad(w) % 128 == 0.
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
    /// The scale table (f32 `[64]`, `fp8_onescale::layer_table`) of a layer with FP8 matrices.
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

/// What a load runs beside plain text steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Extra {
    /// The image embedder's sizes, on a load that takes images.
    pub(crate) soft: Option<Soft>,
    pub(crate) draft: Option<Draft>,
    /// The tokens no readout may pick: first id and count of each run ([`runs`]).
    pub(crate) suppress: Vec<[u32; 2]>,
}

/// Sorted token ids as runs of neighbours `[first, count]`; ids past the vocabulary have no logit.
// TODO(rusty-bends-overhaul): the runs hold each id below `vocab` once and nothing else.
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
    pub(crate) kv_global: u64,
    pub(crate) kv_ring: u64,
    pub(crate) acts: u64,
    pub(crate) attn: u64,
    pub(crate) io: u64,
}

impl Bytes {
    pub(crate) fn total(&self) -> u64 {
        self.weights + self.draft + self.rope + self.kv_global + self.kv_ring + self.acts + self.attn + self.io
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
    /// Token ids i32, a cache line each: the last chosen token, then the drafts. The line after
    /// them holds the target's choice behind each verified row, in one array.
    pub(crate) tok: Span,
    /// The verified row whose state starts the next drafts (word 0).
    pub(crate) sel: Span,
}

impl Drafter {
    /// The line of draft `i` (0: the token the drafts follow).
    pub(crate) fn token(&self, i: u32) -> Result<Span, String> {
        self.tok.subspan(u64::from(i) * LINE, LINE).map_err(|e| format!("draft token {i}: {e}"))
    }

    /// The lines of the first `n` tokens, whose first words are the tokens.
    pub(crate) fn tokens(&self, n: u32) -> Result<Span, String> {
        self.tok.subspan(0, u64::from(n) * LINE).map_err(|e| format!("{n} draft tokens: {e}"))
    }

    /// The target's choices of a step of `n` rows.
    pub(crate) fn picks(&self, n: u32) -> Result<Span, String> {
        self.tok.subspan(u64::from(self.k + 1) * LINE, u64::from(n) * 4).map_err(|e| format!("{n} choices: {e}"))
    }

    /// The input of pass `i`: the token's half and the state's half.
    pub(crate) fn input(&self, i: u32) -> Result<[Span; 2], String> {
        let half = self.cat.bytes() / (2 * u64::from(self.k));
        let part = |n: u64| self.cat.subspan(n * half, half).map_err(|e| format!("draft input {i}: {e}"));
        Ok([part(2 * u64::from(i))?, part(2 * u64::from(i) + 1)?])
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
    /// The readout: the final norm of a step's rows (`[rows][hp]`, a tile's selected row in the
    /// first), logits and capped logits `[rows][vocab]`.
    pub(crate) fin: Span,
    pub(crate) logits: Span,
    pub(crate) capped: Span,
    /// [`Extra::suppress`].
    pub(crate) suppress: Vec<[u32; 2]>,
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
// TODO(rusty-bends-overhaul): every layer whose keys a later pass reads is below the count.
pub(crate) fn prompt_layers(d: &G4Dims) -> usize {
    d.first_shared.min(d.n_layers)
}

/// Derives the family's dims for a Direct load (row norm everywhere, rings that hold a window
/// and a prompt tile).
pub(crate) fn dims(spec: &ModelSpec) -> Result<G4Dims, String> {
    G4Dims::from_spec(spec, u64::from(TILE), G4NormMode::Row)
}

/// A context a load may request: a positive multiple of [`CHUNK`] up to the model's limit.
// TODO(rusty-bends-overhaul): an admitted context is a multiple of CHUNK in CHUNK..=limit.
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

/// Bytes of one of the global layers' attention scores: f32, or bf16 behind FP8 queries and keys.
pub(crate) fn score_el(d: &G4Dims) -> u64 {
    if d.kv8 { 2 } else { 4 }
}

struct Bump {
    arena: Arena,
    base: u64,
}

impl Bump {
    fn take(&mut self, bytes: u64) -> Result<Span, String> {
        self.arena
            .persistent(bytes.max(1).next_multiple_of(LINE), LINE)
            .map_err(|e| format!("Gemma 4 Direct layout: {e}"))
    }

    fn used(&self) -> u64 {
        self.arena.backing().bytes() - self.arena.remaining()
    }
}

fn u32w(x: u64, what: &str) -> Result<u32, String> {
    u32::try_from(x).map_err(|_| format!("Gemma 4 Direct {what} {x} exceeds 32 bits"))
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
    Ok(Acts {
        flow,
        x,
        gqb,
        h: take(r * hp * bf)?,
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
    /// The bytes a load of `ctx` positions takes (a layout built at [`PLAN_BASE`]).
    pub(crate) fn plan(d: &G4Dims, ctx: u32, extra: &Extra) -> Result<Self, String> {
        Self::build(d, ctx, extra, PLAN_BASE, u64::MAX)
    }

    /// Lays out every buffer from `base`. `room` bounds the arena (a device allocation).
    pub(crate) fn build(d: &G4Dims, ctx: u32, extra: &Extra, base: u64, room: u64) -> Result<Self, String> {
        let Extra { soft, draft, suppress } = extra;
        let soft = *soft;
        let rows = draft.as_ref().map_or(0, |x| x.k) + STEP_ROWS;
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
            let dense = |a: &mut Bump, n: u64, k: u64, w: &mut u64| stored(a, n, k, d.fp8, w);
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
                let scales = d.fp8.then(|| vec(a, 64 * 4, w)).transpose()?;
                let kv8 = (glob && d.kv8).then(|| vec(a, KV8_TABLE_LEN * 4, w)).transpose()?;
                let q = dense(a, d.nh * dh, hid, w)?;
                let qn = vec(a, dh * 4, w)?;
                let (k, kn, v) = if shared {
                    (None, None, None)
                } else {
                    let k = dense(a, nkv * dh, hid, w)?;
                    let kn = vec(a, dh * 4, w)?;
                    let v = if glob && d.keqv { None } else { Some(dense(a, nkv * dh, hid, w)?) };
                    (Some(k), Some(kn), v)
                };
                let o = dense(a, hid, d.nh * dh, w)?;
                let gate = dense(a, inter, hid, w)?;
                let up = dense(a, inter, hid, w)?;
                let down = dense(a, hid, inter, w)?;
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
        // TODO(rusty-bends-overhaul): an embedder's rows hold the largest image, and its output rows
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
        bytes.draft = dw;
        bytes.weights = w;

        let lpos = u64::from(ctx);
        let rope_w = |pairs: u64| 128 * pairs.div_ceil(128) * 4 * lpos;
        let mut r = 0u64;
        let rope_g = (vec(&mut a, rope_w(d.g_pairs), &mut r)?, vec(&mut a, rope_w(d.g_pairs), &mut r)?);
        let rope_s = (vec(&mut a, rope_w(d.s_pairs), &mut r)?, vec(&mut a, rope_w(d.s_pairs), &mut r)?);
        bytes.rope = r;

        let chunks = lpos / u64::from(CHUNK);
        // The rings lie in one allocation: prompt reuse copies them with one transfer.
        // TODO(rusty-bends-overhaul): the rings of the layers that own one tile this span, once each.
        let cache = |l: usize| {
            let glob = d.is_global(l);
            let (nkv, dh) = d.heads(glob);
            nkv * if glob { chunks * u64::from(CHUNK) * global_el(d) } else { d.ring * bf } * dh
        };
        let own = |glob: bool| (0..d.n_layers).filter(move |&l| !d.is_shared(l) && d.is_global(l) == glob);
        let rings = a.take(own(false).map(|l| 2 * cache(l)).sum())?;
        bytes.kv_ring = rings.bytes();
        let mut kv = vec![None; d.n_layers];
        for (i, l) in own(false).enumerate() {
            let (each, i) = (cache(l), i as u64);
            let part = |n: u64| rings.subspan(n * each, each).map_err(|e| format!("Gemma 4 Direct rings: {e}"));
            kv[l] = Some(LayerKv { k: part(2 * i)?, v: part(2 * i + 1)? });
        }
        for l in own(true) {
            let (k, v) = (a.take(cache(l))?, a.take(cache(l))?);
            bytes.kv_global += k.bytes() + v.bytes();
            kv[l] = Some(LayerKv { k, v });
        }
        let keys = |l: Option<usize>| l.and_then(|l| kv.get(l).copied().flatten()).ok_or("Gemma 4 Direct: a layer without keys to read");
        let seen = (0..d.n_layers).map(|l| keys(Some(d.kv_source(l)))).collect::<Result<Vec<_>, _>>()?;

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
        let gqb = |rows: u64| g_dh * (d.nh / g_nkv) * rows * g_nkv * global_el(d);
        let q = vec(&mut a, gqb(t), &mut ab)?;
        let mut tile = |f: Flow| acts(&mut a, d, TILE, hp, f, [f.x[0]; 2], q, &mut ab);
        let tile = [tile(flows[0])?, tile(flows[1])?];
        let mut step: Vec<Acts> = Vec::with_capacity(d.n_layers);
        let s = u64::from(rows);
        // A step runs on the first tile's flow. What a tile and the step programs behind it hold at
        // once is the step's own.
        // TODO(rusty-bends-overhaul): behind a prompt tile, no step program from the tail's first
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
        for l in 0..d.n_layers {
            let input = step.last().map_or(flows[0].x[0], |p| p.x[1]);
            let out = vec(&mut a, s * hp * bf, &mut ab)?;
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
                    tok: vec(&mut a, (s + 1) * LINE, &mut io)?,
                    sel: vec(&mut a, LINE, &mut io)?,
                })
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
            fin,
            logits,
            capped,
            suppress: suppress.clone(),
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

/// The load's whole HBM need: the layout and the session's own reserve.
pub(crate) fn session_bytes(layout_bytes: u64) -> u64 {
    layout_bytes.next_multiple_of(4096) + crate::engine::direct_owner::STOCK_RESERVE
}

/// Refuses a plan that does not fit `usable` bytes, with the numbers.
// TODO(rusty-bends-overhaul): an admitted load's session bytes never exceed `usable`.
pub(crate) fn check_fit(layout: &Layout, usable: u64) -> Result<u64, String> {
    let need = session_bytes(layout.total());
    crate::core::hbm::check_hbm_fit(need, usable).map_err(|_| {
        let b = layout.bytes;
        format!(
            "Gemma 4 Direct at {} positions needs {need} bytes of HBM (weights {}, RoPE {}, global K/V {}, \
             sliding rings {}, activations {}, attention {}, I/O {}, session {}), {usable} usable: {} short",
            layout.ctx,
            b.weights,
            b.rope,
            b.kv_global,
            b.kv_ring,
            b.acts,
            b.attn,
            b.io,
            need - layout.total(),
            need - usable
        )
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
        v.extend(own.clone().flat_map(|d| [d.pre.span, d.post.span, d.table.span, d.dec.w_final, d.cat, d.y, d.tok, d.sel]));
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
        v.extend([l.sel, l.fin, l.logits, l.capped]);
        v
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

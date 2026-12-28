//! Geometry and HBM layout of an on-card vision encoder.
use super::kernels::{BOUNDS, LANES, MAX_WIDTH, PAIR_LANES};
use super::{Error, Result};
use crate::engine::direct_graph::Take;
use g2cf_exec::arena::{Arena, Span};

/// Query rows of one score block (one panel: a buffer that is written again is written whole), and the
/// blocks in flight (matrix and vector engines work on different ones).
const SCORE_ROWS: u32 = super::PANEL_ROWS;
pub(super) const SCORE_SLOTS: usize = 3;
/// The attention product takes at most this many keys (`PreNorm` and `Sandwich`).
const MAX_SLOTS: u32 = 8192;
/// Extended key cap for [`Form::PreRmsSwiGlu`] (`vit_softmax_wide` streams past 8,192 keys,
/// covering 1,540 x 1,540 px @ patch 14 = 12,100 patches -> 12,288 slots).
const MAX_SLOTS_WIDE: u32 = 16384;
/// Slots of one run come in steps of a row loop, which takes at least two of them and covers a
/// product of up to 4,096 keys whole. Past that they come in steps of a score block.
const LOOP_STEP: u32 = 512;
pub(super) const LOOP_KEYS: u32 = 4096;
/// Outputs of a dense product step.
const OUTPUT_STEP: u32 = super::PANEL_OUTPUTS;
/// Rows of a panel come in steps of this many.
const PANEL_STEP: u32 = 256;
/// Two vectors, what the gated activation takes at once.
const GATED_STEP: u32 = 256;
const PLAN_BASE: u64 = 0x1001_6000_8000_0000;

/// What the layers of a tower are made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// A LayerNorm in front of the attention and of the MLP, and one behind the last layer
    /// ([`Tower::last_norm`]). Every projection has a bias, scores are scaled by `1 / sqrt(head_dim)`,
    /// the MLP is `down(gelu(up(x)))`.
    PreNorm,
    /// An RMS norm in front of and behind both. Queries, keys and values are normed per head, the
    /// first two with a weight, and scores are not scaled. The MLP is `down(gelu(gate(x)) up(x))`.
    /// No projection has a bias, and no norm follows the last layer.
    Sandwich,
    /// Pre-RMSNorm in front of attention and MLP (and behind the last layer when `last_norm` is
    /// set, e.g. `pre_mm_projector_norm`), no projection biases, attention scores scaled by
    /// `1 / sqrt(head_dim)`, and SwiGLU MLP `down(silu(gate(x)) * up(x))` (Mistral/Pixtral
    /// vision tower, supporting up to 16,384 slots via `vit_softmax_wide`).
    PreRmsSwiGlu,
}

/// A vision tower: a stack of transformer layers with rotary attention, then dense steps on the
/// merged patches.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tower {
    pub(crate) form: Form,
    pub(crate) width: u32,
    pub(crate) heads: u32,
    pub(crate) head_dim: u32,
    /// Equal parts of a head that rotate on their own, element `i` of a part's first half with
    /// element `i` of its second.
    pub(crate) turns: u32,
    pub(crate) mlp: u32,
    /// For every layer: whether a patch attends to its whole image, or to its window only.
    pub(crate) whole: Vec<bool>,
    pub(crate) eps: f32,
    /// Whether a norm follows the last layer of a [`Form::PreNorm`] tower.
    pub(crate) last_norm: bool,
    /// Rows in front of an image's patches that take part in the attention and are none of its patches
    /// (a class row).
    pub(crate) lead: u32,
    /// The tanh form of GELU (otherwise the exact one).
    pub(crate) gelu_tanh: bool,
    /// Every projection of a [`Form::Sandwich`] layer holds its input and its output inside bounds the
    /// checkpoint gives.
    pub(crate) clips: bool,
    /// Patches a run holds.
    pub(crate) slots: u32,
    /// Patches merged into one token.
    pub(crate) merge: u32,
    /// Widths of the dense steps behind the merge: inputs, then the outputs of every step. Empty:
    /// a run ends with the merged rows, on the host.
    pub(crate) adapter: Vec<u32>,
    /// The tanh form of GELU behind those steps.
    pub(crate) adapter_tanh: bool,
    /// How many of the steps are followed by the activation.
    pub(crate) activations: usize,
    /// Layers whose rows leave the encoder too, as the residual stream behind them, each through
    /// dense steps with weights of their own.
    pub(crate) taps: Vec<usize>,
}

impl Tower {
    /// The rows that images of `sizes` patches have in a run.
    pub(super) fn rows_of(&self, sizes: &[usize]) -> Result<Vec<usize>> {
        let rows = |&n: &usize| if n == 0 { Err("an image without patches".into()) } else { Ok(n + self.lead as usize) };
        sizes.iter().map(rows).collect()
    }

    /// The slots a run needs for images of up to `patches` rows ([`Self::lead`] among them). `merge` is
    /// the patches of a row of the adapter, 1 without one.
    // TODO(rusty-bends-overhaul): for patches <= MAX_SLOTS the result holds them and is a multiple of
    // the encoder's step; loops have at least two steps, their merged rows fill panels, and more keys
    // than a loop takes come in whole score blocks.
    pub(crate) fn slots_for(patches: u64, merge: u32) -> u32 {
        let step = LOOP_STEP.max(PANEL_STEP * merge);
        let step = if patches > u64::from(LOOP_KEYS) { step.next_multiple_of(SCORE_ROWS) } else { step };
        patches.next_multiple_of(u64::from(step)).clamp(u64::from(2 * LOOP_STEP), u64::from(MAX_SLOTS)) as u32
    }

    /// Like [`Self::slots_for`], up to [`MAX_SLOTS_WIDE`] for [`Form::PreRmsSwiGlu`] (e.g.
    /// 1,540 x 1,540 px = 12,100 patches -> 12,288 slots).
    // TODO(rusty-bends-overhaul): for patches <= MAX_SLOTS_WIDE the result holds them and is a
    // multiple of the encoder's step and SCORE_ROWS past LOOP_KEYS.
    pub(crate) fn slots_for_wide(patches: u64, merge: u32) -> u32 {
        let step = LOOP_STEP.max(PANEL_STEP * merge);
        let step = if patches > u64::from(LOOP_KEYS) { step.next_multiple_of(SCORE_ROWS) } else { step };
        patches.next_multiple_of(u64::from(step)).clamp(u64::from(2 * LOOP_STEP), u64::from(MAX_SLOTS_WIDE)) as u32
    }

    /// Whether one wide run ([`Form::PreRmsSwiGlu`]) holds an image of `patches`.
    pub(crate) fn check_patches_wide(patches: u64) -> std::result::Result<(), String> {
        if patches <= u64::from(MAX_SLOTS_WIDE) {
            return Ok(());
        }
        Err(format!(
            "the wide on-card vision encoder takes images of up to {MAX_SLOTS_WIDE} patches, not {patches}"
        ))
    }

    /// The encoder for every number of slots it has programs for, the smallest first and itself
    /// last. A run takes the first that holds its patches.
    // TODO(rusty-bends-overhaul): the slots grow, end with the tower's own, and each passes `check`.
    pub(super) fn sizes(&self) -> Vec<Self> {
        let mut list: Vec<u32> = std::iter::successors(Some(2 * LOOP_STEP), |&n| Some(2 * n))
            .take_while(|&n| n < self.slots)
            .collect();
        if self.form == Form::PreRmsSwiGlu {
            // Intermediate score-block buckets cut quadratic attention work on common 1 MP (~5,184p -> 6,144)
            // and 2 MP (~10,000p -> 10,240) images without bloating the command pool.
            let step = SCORE_ROWS.max(PANEL_STEP * self.merge);
            for mid in [6144u32, 10240u32] {
                if mid < self.slots && mid.is_multiple_of(step) && !list.contains(&mid) {
                    list.push(mid);
                }
            }
            list.sort_unstable();
        }
        list.push(self.slots);
        list.into_iter().map(|slots| Self { slots, ..self.clone() }).collect()
    }

    /// Whether one run holds an image of `patches`.
    pub(crate) fn check_patches(patches: u64) -> std::result::Result<(), String> {
        if patches <= u64::from(MAX_SLOTS) {
            return Ok(());
        }
        Err(format!(
            "the on-card vision encoder takes images of up to {MAX_SLOTS} patches, not {patches}; a host encoder (--model-vision <id>=host:<patches>) takes larger ones"
        ))
    }

    /// Its layers and its patch slots: what the command budget of a load depends on.
    pub(crate) fn extent(&self) -> (usize, usize) {
        (self.layers() + self.adapter_sets(), self.slots as usize)
    }

    /// Whether the rows behind the last layer leave through a norm.
    pub(super) fn closes(&self) -> bool {
        matches!(self.form, Form::PreNorm | Form::PreRmsSwiGlu) && self.last_norm
    }

    /// Query rows of one score block.
    pub(super) fn score_rows(&self) -> u32 {
        if self.whole_heads() { self.slots } else { SCORE_ROWS }
    }

    /// Whether one product takes a head's scores, and one its result: a loop over every slot.
    pub(super) fn whole_heads(&self) -> bool {
        self.slots <= LOOP_KEYS
    }

    pub(super) fn layers(&self) -> usize {
        self.whole.len()
    }

    /// The MLP's inner width as stored: padded with zero channels to a product step.
    pub(super) fn inner(&self) -> u32 {
        self.mlp.next_multiple_of(GATED_STEP)
    }

    pub(crate) fn tokens(&self) -> u32 {
        self.slots / self.merge
    }

    /// Sets of adapter weights beside the one the programs read; none where one set is all there is.
    pub(super) fn adapter_sets(&self) -> usize {
        if self.taps.is_empty() { 0 } else { self.taps.len() + 1 }
    }

    pub(super) fn adapter_step(&self, i: usize) -> [u32; 2] {
        [self.adapter[i], self.adapter[i + 1]]
    }

    // TODO(rusty-bends-overhaul): an admitted tower's products and kernels all pass their own
    // geometry checks.
    fn check(&self) -> Result<()> {
        let steps = self.adapter.len();
        let max_slots = if self.form == Form::PreRmsSwiGlu { MAX_SLOTS_WIDE } else { MAX_SLOTS };
        let ok = self.width.is_multiple_of(LANES)
            && (LANES..=MAX_WIDTH).contains(&self.width)
            && (1..=64).contains(&self.heads)
            && self.head_dim > 0
            && self.head_dim <= LANES
            && self.turns > 0
            && self.head_dim.is_multiple_of(2 * self.turns)
            && self.mlp > 0
            && !self.whole.is_empty()
            && self.eps > 0.0
            && self.taps.is_sorted_by(|a, b| a < b)
            && self.taps.last().is_none_or(|&l| l + 1 < self.layers() && steps > 0 && self.form == Form::PreNorm)
            && self.slots.is_multiple_of(if self.whole_heads() { LOOP_STEP } else { SCORE_ROWS })
            && (2 * LOOP_STEP..=max_slots).contains(&self.slots)
            && self.merge > 0
            // (the merged rows of an image are its rows' over `merge`, rounded down)
            && self.lead < self.merge.max(2)
            // the gated GELU activation has the tanh form alone (PreRmsSwiGlu uses SiLU)
            && (self.form != Form::Sandwich || self.gelu_tanh)
            && (self.form == Form::Sandwich || !self.clips)
            && (steps == 0
                || steps >= 2
                    && self.slots.is_multiple_of(self.merge * PANEL_STEP)
                    && self.activations < steps
                    && self.adapter[..steps - 1].iter().all(|&k| k.is_multiple_of(LANES))
                    && self.adapter[1..].iter().all(|&n| n.is_multiple_of(OUTPUT_STEP)));
        if ok { Ok(()) } else { Err(Error::from("this vision tower has no on-card layout")) }
    }
}

/// A weight, and what the kernel behind its product takes with it: the bias, or the weight of the
/// norm behind the projection ([`Form::Sandwich`]).
type Dense = (Span, Span);

/// What the MLP's activation takes beside the product of `up`.
#[derive(Clone, Copy)]
pub(super) enum Activation {
    /// The bias of `up`.
    Bias(Span),
    /// The weight of the gate, whose product goes through the activation and multiplies `up`'s.
    Gate(Span),
}

/// The weights of one layer, in one block. Every layer's block has the same shape, so one
/// program serves them all: it reads the copy in [`Layout::live`].
#[derive(Clone)]
pub(super) struct LayerSpans {
    pub(super) block: Span,
    pub(super) qkv: [Dense; 3],
    pub(super) out: Dense,
    /// A norm's weight, and its bias where the form has one.
    pub(super) norm2: Vec<Span>,
    pub(super) up: Span,
    pub(super) act: Activation,
    pub(super) down: Dense,
    /// The norm behind the layer: the next layer's first, or the tower's last.
    pub(super) next: Vec<Span>,
    /// The table of bounds of a tower with [`Tower::clips`], by the pairs of [`super::load::Bounds`].
    pub(super) bounds: Option<Span>,
}

/// One set of the adapter's weights, in one block.
#[derive(Clone)]
pub(super) struct AdapterSet {
    pub(super) block: Span,
    pub(super) steps: Vec<Dense>,
}

impl AdapterSet {
    // TODO(rusty-bends-overhaul): every set has its steps at the same offsets of its block.
    fn take(p: &mut Take, t: &Tower) -> Result<Self> {
        let at = p.used;
        let steps = (0..t.adapter.len().saturating_sub(1)).map(|i| t.adapter_step(i)).map(|[k, n]| dense(p, k, n)).collect::<Result<_>>()?;
        // (a tower without adapter has no block: the whole region stands for it)
        let block = if p.used > at { p.from.subspan(at, p.used - at)? } else { p.from };
        Ok(Self { block, steps })
    }
}

pub(super) struct AdapterStep {
    pub(super) weight: Span,
    pub(super) bias: Span,
    pub(super) out: Span,
    pub(super) active: Span,
}

/// The buffers of the row-wise parts of a layer: the projections in front of the attention and
/// everything behind it.
pub(super) struct Rows {
    pub(super) n: u32,
    /// Normed rows of the attention and the MLP: `n` rows of what BF16 holds of each value, then `n`
    /// of what it leaves. The inputs `joined` and `active` of the other products have the same form.
    pub(super) h: Span,
    pub(super) h2: Span,
    pub(super) turn: Span,
    pub(super) no_turn: Span,
    /// The products of those rows, f32 like `attended`, `up`, `gate` and `down`: one for each half.
    pub(super) flat: [Span; 3],
    pub(super) heads: [Span; 3],
    pub(super) mixed: Span,
    pub(super) joined: Span,
    pub(super) attended: Span,
    pub(super) up: Span,
    /// The gate's product, where the MLP has one.
    pub(super) gate: Option<Span>,
    pub(super) active: Span,
    pub(super) down: Span,
    /// The residual stream in front of the layer, behind its attention and behind the layer, f32.
    pub(super) stream: [Span; 3],
    /// The next layer's normed rows.
    pub(super) next_h: Span,
}

/// Every buffer of the encoder.
pub(super) struct Layout {
    pub(super) layers: Vec<LayerSpans>,
    /// The first layer's first norm.
    pub(super) first_norm: Vec<Span>,
    /// The bounds of the rows behind it.
    pub(super) first_bounds: Option<Span>,
    pub(super) adapter: Vec<AdapterStep>,
    /// The weights the adapter's programs read, and those copied there: behind the last layer, then
    /// behind each of [`Tower::taps`]. Without taps there is only the first.
    pub(super) adapter_live: AdapterSet,
    pub(super) adapter_sets: Vec<AdapterSet>,
    pub(super) zero_bias: Span,
    pub(super) no_turn: Span,
    /// Rows as uploaded and the residual stream, f32.
    pub(super) input: Span,
    pub(super) stream: Span,
    pub(super) turn: Span,
    /// The weights and key ranges the layer program reads, copied in before each layer.
    pub(super) live: LayerSpans,
    pub(super) ranges: Span,
    pub(super) whole: Span,
    pub(super) windows: Span,
    /// Normed rows as [`Rows::h`], queries and keys of [`PAIR_LANES`] and values of [`LANES`] a head in
    /// BF16, and attention results in f32.
    pub(super) h: Span,
    pub(super) heads: [Span; 3],
    pub(super) mixed: Span,
    /// What the row-wise parts work on.
    pub(super) rows: Rows,
    pub(super) scores: [Span; SCORE_SLOTS],
    pub(super) weights: [Span; SCORE_SLOTS],
    /// The adapter's input.
    pub(super) merged: Option<Span>,
}

/// The weights of an encoder, in the order its load uploads them.
struct Held {
    layers: Vec<LayerSpans>,
    first_norm: Vec<Span>,
    first_bounds: Option<Span>,
    adapter: AdapterSet,
    sets: Vec<AdapterSet>,
    zero_bias: Span,
}

fn norm(p: &mut Take, t: &Tower) -> Result<Vec<Span>> {
    (0..if matches!(t.form, Form::Sandwich | Form::PreRmsSwiGlu) { 1 } else { 2 }).map(|_| p.take(t.width, 1, 4)).collect()
}

fn bounds(p: &mut Take, t: &Tower) -> Result<Option<Span>> {
    t.clips.then(|| p.take(BOUNDS, 1, 4)).transpose()
}

fn dense(p: &mut Take, k: u32, n: u32) -> Result<Dense> {
    Ok((p.take(k, n, 2)?, p.take(n, 1, 4)?))
}

impl LayerSpans {
    fn take(p: &mut Take, t: &Tower) -> Result<Self> {
        let (at, c, wide, inner) = (p.used, t.width, t.heads * LANES, t.inner());
        let sandwich = t.form == Form::Sandwich;
        let gated = matches!(t.form, Form::Sandwich | Form::PreRmsSwiGlu);
        // one weight serves the norm of every head
        let heads = |p: &mut Take| -> Result<Dense> { Ok((p.take(c, wide, 2)?, p.take(if sandwich { LANES } else { wide }, 1, 4)?)) };
        let mut l = Self {
            block: p.from,
            qkv: [heads(p)?, heads(p)?, heads(p)?],
            out: dense(p, wide, c)?,
            norm2: norm(p, t)?,
            up: p.take(c, inner, 2)?,
            act: if gated { Activation::Gate(p.take(c, inner, 2)?) } else { Activation::Bias(p.take(inner, 1, 4)?) },
            down: dense(p, inner, c)?,
            next: norm(p, t)?,
            bounds: bounds(p, t)?,
        };
        l.block = p.from.subspan(at, p.used - at)?;
        Ok(l)
    }
}

impl Held {
    fn take(p: &mut Take, t: &Tower) -> Result<Self> {
        Ok(Self {
            layers: (0..t.layers()).map(|_| LayerSpans::take(p, t)).collect::<Result<_>>()?,
            first_norm: norm(p, t)?,
            first_bounds: bounds(p, t)?,
            adapter: AdapterSet::take(p, t)?,
            sets: (0..t.adapter_sets()).map(|_| AdapterSet::take(p, t)).collect::<Result<_>>()?,
            zero_bias: p.take(t.width, 1, 4)?,
        })
    }
}

/// Where an encoder keeps the rows its first layer reads and the copy of the weights of the layer at
/// work, the two largest things it holds beside its weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Hold {
    /// Beside its weights.
    #[default]
    Own,
    /// In front of its scratch, in the workspace it borrows. The rows no picture fills are written again
    /// for every run, so this costs time and is for loads that need the bytes.
    Lent,
}

/// What the host writes for a run and what every layer's weights are copied to, for the programs of
/// every size.
struct Shared {
    slots: u32,
    input: Span,
    /// `turn`, `no_turn`, `ranges`, `whole` and `windows` of [`Layout`].
    rows: [Span; 5],
    merged: Option<Span>,
    live: LayerSpans,
}

impl Shared {
    /// Takes them from `p`, what `hold` lends from `work` (`None`: from what follows in `p`). Returns them
    /// with the bytes beside the weights, and where the scratch goes on.
    // TODO(rusty-bends-overhaul): only `input` and `live` ever lie in `work`: every run writes the first
    // whole before a program reads it, and the card writes the second before each layer.
    fn take(mut p: Take, work: Option<Span>, t: &Tower, hold: Hold) -> Result<(Self, u64, Take, u64)> {
        let (c, n, at) = (t.width, t.slots, p.used);
        let input = |p: &mut Take| p.take(c, n, 4);
        let own = if hold == Hold::Own { Some(input(&mut p)?) } else { None };
        let rows = [p.take(LANES, n, 4)?, p.take(LANES, n, 4)?, p.take(2, n, 4)?, p.take(2, n, 4)?, p.take(2, n, 4)?];
        let merged = t.adapter.first().map(|&k| p.take(k, t.tokens(), 2)).transpose()?;
        let own = own.map(|input| Ok::<_, Error>((input, LayerSpans::take(&mut p, t)?))).transpose()?;
        let bytes = p.used - at;
        let mut p = work.map_or(p, |from| Take { from, used: 0 });
        let from = p.used;
        let (input, live) = match own {
            Some(own) => own,
            None => (input(&mut p)?, LayerSpans::take(&mut p, t)?),
        };
        Ok((Self { slots: n, input, rows, merged, live }, bytes, p, from))
    }
}

impl Layout {
    /// The bytes of the weights, and of everything.
    pub(super) fn bytes(t: &Tower) -> Result<(u64, u64)> {
        let arena = Arena::hbm(PLAN_BASE, 64 << 30)?;
        let (_, [weights, inputs, work]) = Self::place(arena.backing(), None, t, Hold::Own)?;
        Ok((weights, (weights + inputs + work).next_multiple_of(4096)))
    }

    /// The bytes of the weights, of what the sizes share beside them, and of the largest scratch with what
    /// `hold` puts in front of it.
    pub(super) fn parts(t: &Tower, hold: Hold) -> Result<[u64; 3]> {
        Ok(Self::place(Arena::hbm(PLAN_BASE, 64 << 30)?.backing(), None, t, hold)?.1)
    }

    /// The buffers of every one of [`Tower::sizes`]. They share the weights and all the host
    /// writes to, and take their scratch from the same bytes: one of them runs at a time. The scratch lies
    /// in `work`, or behind the rest.
    pub(super) fn build(from: Span, work: Option<Span>, t: &Tower, hold: Hold) -> Result<Vec<Self>> {
        if work.is_some_and(|w| w.overlaps(from)) {
            return Err("a vision encoder that works on its own weights".into());
        }
        Ok(Self::place(from, work, t, hold)?.0)
    }

    /// The buffers the attention's program writes more than once.
    pub(super) fn slots(&self) -> Vec<Span> {
        self.scores.iter().chain(&self.weights).copied().collect()
    }

    fn place(from: Span, work: Option<Span>, t: &Tower, hold: Hold) -> Result<(Vec<Self>, [u64; 3])> {
        t.check()?;
        let mut p = Take { from, used: 0 };
        let held = Held::take(&mut p, t)?;
        let weights = p.used;
        let (shared, inputs, mut p, start) = Shared::take(p, work, t, hold)?;
        let (from, mut used) = (p.used, 0);
        let mut sizes = Vec::new();
        for t in &t.sizes() {
            p.used = from;
            sizes.push(Self::loops(&mut p, t, &held, &shared)?);
            used = used.max(p.used - start);
        }
        Ok((sizes, [weights, inputs, used]))
    }

    /// The scratch of one of [`Tower::sizes`], beside what they share. The three programs of a layer
    /// run one after another, so what only one of them needs lies on what only another does.
    // TODO(rusty-bends-overhaul): the scratch lies behind every shared byte, the first `slots` rows of
    // a shared buffer are the size's own rows, and no two buffers one program touches overlap.
    fn loops(p: &mut Take, t: &Tower, held: &Held, shared: &Shared) -> Result<Self> {
        let (c, n, wide, inner) = (t.width, t.slots, t.heads * LANES, t.inner());
        let first = |s: Span| -> Result<Span> { Ok(s.subspan(0, s.bytes() / u64::from(shared.slots) * u64::from(n))?) };
        let [turn, no_turn, ranges, whole, windows] = shared.rows;
        let (turn, no_turn) = (first(turn)?, first(no_turn)?);
        let (stream, h, mixed) = (p.take(c, n, 4)?, p.take(c, 2 * n, 2)?, p.take(wide, n, 4)?);
        let scratch = p.used;
        // in front of the attention and in it
        let pairs = t.heads * PAIR_LANES;
        let heads = [p.take(pairs, n, 2)?, p.take(pairs, n, 2)?, p.take(wide, n, 2)?];
        let front = p.used;
        let flat = [p.take(wide, 2 * n, 4)?, p.take(wide, 2 * n, 4)?, p.take(wide, 2 * n, 4)?];
        let mut end = std::mem::replace(&mut p.used, front);
        let score = t.score_rows();
        let scores = [p.take(n, score, 4)?, p.take(n, score, 4)?, p.take(n, score, 4)?];
        let weights = [p.take(n, score, 2)?, p.take(n, score, 2)?, p.take(n, score, 2)?];
        end = end.max(std::mem::replace(&mut p.used, scratch));
        // behind it
        let rows = Rows {
            n,
            h,
            h2: p.take(c, 2 * n, 2)?,
            turn,
            no_turn,
            flat,
            heads,
            mixed,
            joined: p.take(wide, 2 * n, 2)?,
            attended: p.take(c, 2 * n, 4)?,
            up: p.take(inner, 2 * n, 4)?,
            gate: matches!(t.form, Form::Sandwich | Form::PreRmsSwiGlu)
                .then(|| p.take(inner, 2 * n, 4))
                .transpose()?,
            active: p.take(inner, 2 * n, 2)?,
            down: p.take(c, 2 * n, 4)?,
            stream: [stream, p.take(c, n, 4)?, stream],
            next_h: h,
        };
        end = end.max(std::mem::replace(&mut p.used, scratch));
        // behind the last layer
        let steps = held.adapter.steps.iter().enumerate().map(|(i, &(weight, bias))| {
            let [_, outputs] = t.adapter_step(i);
            Ok(AdapterStep { weight, bias, out: p.take(outputs, t.tokens(), 4)?, active: p.take(outputs, t.tokens(), 2)? })
        });
        let adapter = steps.collect::<Result<_>>()?;
        p.used = end.max(p.used);
        Ok(Self {
            layers: held.layers.clone(),
            first_norm: held.first_norm.clone(),
            first_bounds: held.first_bounds,
            adapter,
            adapter_live: held.adapter.clone(),
            adapter_sets: held.sets.clone(),
            zero_bias: held.zero_bias,
            no_turn,
            input: first(shared.input)?,
            stream,
            turn,
            live: shared.live.clone(),
            ranges: first(ranges)?,
            whole: first(whole)?,
            windows: first(windows)?,
            h,
            heads,
            mixed,
            rows,
            scores,
            weights,
            merged: shared.merged.map(first).transpose()?,
        })
    }
}

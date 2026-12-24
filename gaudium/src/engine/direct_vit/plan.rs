//! Geometry and HBM layout of an on-card vision encoder.
use super::kernels::{BOUNDS, LANES, MAX_WIDTH};
use super::{Error, Result, PANEL_INPUTS, PANEL_ROWS};
use crate::engine::direct_graph::Take;
use g2cf_exec::arena::{Arena, Span};

/// Query rows of one score block, and the blocks in flight (matrix and vector engines work on
/// different ones).
const SCORE_ROWS: u32 = 2048;
pub(super) const SCORE_SLOTS: usize = 3;
/// Rows one program works on when a layer runs in blocks of rows ([`Tower::routed`]).
pub(super) const BLOCK_ROWS: u32 = 1024;
/// Slots of one run come in steps of this many; the attention product takes at most 8,192 keys.
const SLOT_STEP: u32 = 4096;
const MAX_SLOTS: u32 = 8192;
/// The same of an encoder on row loops: one takes 512 rows a step and at least two of them, and
/// covers a product of up to 4,096 keys whole.
const LOOP_STEP: u32 = 512;
const LOOP_KEYS: u32 = 4096;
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
    /// A LayerNorm in front of the attention and of the MLP, and one behind the last layer. Every
    /// projection has a bias, scores are scaled by `1 / sqrt(head_dim)`, the MLP is
    /// `down(gelu(up(x)))`.
    PreNorm,
    /// An RMS norm in front of and behind both. Queries, keys and values are normed per head, the
    /// first two with a weight, and scores are not scaled. The MLP is `down(gelu(gate(x)) up(x))`.
    /// No projection has a bias, and no norm follows the last layer.
    Sandwich,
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
    /// For a session with routed matrix-engine firmware. It takes no hardware loops over rows and
    /// holds fewer commands: there every 64 rows and 128 outputs are a command, and programs over one
    /// block of rows and one head serve the whole layer. Any other session runs the products as loops
    /// over whole panels of rows, their weights stored `[outputs, inputs]`.
    pub(crate) routed: bool,
}

impl Tower {
    /// The slots a run needs for images of up to `patches`. `merge` is the patches of a row of the
    /// adapter, 1 without one.
    // TODO(rusty-bends-overhaul): for patches <= MAX_SLOTS the result holds them and is a multiple of
    // the encoder's step; loops have at least two steps, and their merged rows fill panels.
    pub(crate) fn slots_for(patches: u64, merge: u32, routed: bool) -> u32 {
        let (step, least) = if routed { (SLOT_STEP, SLOT_STEP) } else { (LOOP_STEP.max(PANEL_STEP * merge), 2 * LOOP_STEP) };
        patches.next_multiple_of(u64::from(step)).clamp(u64::from(least), u64::from(MAX_SLOTS)) as u32
    }

    /// The encoder for every number of slots it has programs for, the smallest first and itself
    /// last. A run takes the first that holds its patches.
    // TODO(rusty-bends-overhaul): the slots grow, end with the tower's own, and each passes `check`.
    pub(super) fn sizes(&self) -> Vec<Self> {
        let small = if self.routed { self.slots } else { 2 * LOOP_STEP };
        let steps = std::iter::successors(Some(small), |&n| Some(2 * n)).take_while(|&n| n < self.slots);
        steps.chain([self.slots]).map(|slots| Self { slots, ..self.clone() }).collect()
    }

    /// Whether a product of `k` inputs and `n` outputs runs as a panel, over a weight stored
    /// `[n, k]`. Otherwise the weight is stored `[k, n]`.
    pub(super) fn is_panel(&self, k: u32, n: u32) -> bool {
        !self.routed || k >= PANEL_INPUTS && n.is_multiple_of(OUTPUT_STEP)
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

    /// Its layers, its patch slots and whether it is [`Self::routed`]: what the command budget of a
    /// load depends on.
    pub(crate) fn extent(&self) -> (usize, usize, bool) {
        (self.layers() + self.adapter_sets(), self.slots as usize, self.routed)
    }

    /// Query rows of one score block. Without tiled windows a program holds three smaller blocks, so
    /// the matrix and vector engines still work on different ones.
    pub(super) fn score_rows(&self) -> u32 {
        match self.routed {
            true => SCORE_ROWS / 2,
            _ if self.whole_heads() => self.slots,
            _ => SCORE_ROWS,
        }
    }

    /// Whether one product takes a head's scores, and one its result: a loop over every slot, whose
    /// sums stay in f32 until the heads are joined.
    pub(super) fn whole_heads(&self) -> bool {
        !self.routed && self.slots <= LOOP_KEYS
    }

    /// Bytes of one value of the attention's result ([`Layout::mixed`]).
    pub(super) fn mixed_bytes(&self) -> u64 {
        if self.whole_heads() { 4 } else { 2 }
    }

    pub(super) fn layers(&self) -> usize {
        self.whole.len()
    }

    /// The MLP's inner width as stored: padded with zero channels to a product step.
    pub(super) fn inner(&self) -> u32 {
        self.mlp.next_multiple_of(if self.routed { OUTPUT_STEP } else { GATED_STEP })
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
            && match self.routed {
                false => self.slots.is_multiple_of(LOOP_STEP) && (2 * LOOP_STEP..=MAX_SLOTS).contains(&self.slots),
                true => self.slots.is_multiple_of(SLOT_STEP) && (SLOT_STEP..=MAX_SLOTS).contains(&self.slots) && self.slots.is_multiple_of(BLOCK_ROWS),
            }
            && self.merge > 0
            // the gated activation has the tanh form alone
            && (self.form == Form::PreNorm || self.gelu_tanh)
            && (self.form == Form::Sandwich || !self.clips)
            && (steps == 0
                || steps >= 2
                    && self.slots.is_multiple_of(self.merge * if self.routed { PANEL_ROWS } else { PANEL_STEP })
                    && self.activations < steps
                    && self.adapter[..steps - 1].iter().all(|&k| (!self.routed || k >= PANEL_INPUTS) && k.is_multiple_of(LANES))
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
    /// Normed rows of the attention and the MLP, BF16.
    pub(super) h: Span,
    pub(super) h2: Span,
    pub(super) turn: Span,
    pub(super) no_turn: Span,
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
    pub(super) zero_rows: Span,
    pub(super) turn: Span,
    /// The weights and key ranges the layer program reads, copied in before each layer.
    pub(super) live: LayerSpans,
    pub(super) ranges: Span,
    pub(super) whole: Span,
    pub(super) windows: Span,
    /// Normed rows, queries, keys, values and attention results of every slot, BF16; the results
    /// of [`Tower::whole_heads`] in f32.
    pub(super) h: Span,
    pub(super) heads: [Span; 3],
    pub(super) mixed: Span,
    /// What the row-wise programs work on: one block of rows of a [`Tower::routed`] encoder, or
    /// every slot, over the spans above.
    pub(super) rows: Rows,
    /// Queries, keys, values and result of the head at work, of a [`Tower::routed`] encoder.
    pub(super) head: Option<[Span; 4]>,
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
    (0..if t.form == Form::Sandwich { 1 } else { 2 }).map(|_| p.take(t.width, 1, 4)).collect()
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
        // one weight serves the norm of every head
        let heads = |p: &mut Take| -> Result<Dense> { Ok((p.take(c, wide, 2)?, p.take(if sandwich { LANES } else { wide }, 1, 4)?)) };
        let mut l = Self {
            block: p.from,
            qkv: [heads(p)?, heads(p)?, heads(p)?],
            out: dense(p, wide, c)?,
            norm2: norm(p, t)?,
            up: p.take(c, inner, 2)?,
            act: if sandwich { Activation::Gate(p.take(c, inner, 2)?) } else { Activation::Bias(p.take(inner, 1, 4)?) },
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

/// What the host writes for a run and what every layer's weights are copied to, for the programs of
/// every size.
struct Shared {
    slots: u32,
    /// `input`, `turn`, `no_turn`, `zero_rows`, `ranges`, `whole` and `windows` of [`Layout`].
    rows: [Span; 7],
    merged: Option<Span>,
    live: LayerSpans,
}

impl Shared {
    fn take(p: &mut Take, t: &Tower) -> Result<Self> {
        let (c, n) = (t.width, t.slots);
        Ok(Self {
            slots: n,
            rows: [p.take(c, n, 4)?, p.take(LANES, n, 4)?, p.take(LANES, n, 4)?, p.take(c, n, 2)?, p.take(2, n, 4)?, p.take(2, n, 4)?, p.take(2, n, 4)?],
            merged: t.adapter.first().map(|&k| p.take(k, t.tokens(), 2)).transpose()?,
            live: LayerSpans::take(p, t)?,
        })
    }
}

impl Layout {
    /// The bytes of the weights, and of everything.
    pub(super) fn bytes(t: &Tower) -> Result<(u64, u64)> {
        let arena = Arena::hbm(PLAN_BASE, 64 << 30)?;
        let (_, weights, total) = Self::place(arena.backing(), t)?;
        Ok((weights, total.next_multiple_of(4096)))
    }

    /// The buffers of every one of [`Tower::sizes`]. They share the weights and all the host
    /// writes to, and take their scratch from the same bytes: one of them runs at a time.
    pub(super) fn build(from: Span, t: &Tower) -> Result<Vec<Self>> {
        Ok(Self::place(from, t)?.0)
    }

    /// The buffers a layer program writes more than once.
    pub(super) fn slots(&self) -> Vec<Span> {
        self.scores.iter().chain(&self.weights).chain([&self.h, &self.stream]).copied().collect()
    }

    fn place(from: Span, t: &Tower) -> Result<(Vec<Self>, u64, u64)> {
        t.check()?;
        let mut p = Take { from, used: 0 };
        let held = Held::take(&mut p, t)?;
        let weights = p.used;
        if t.routed {
            let layout = Self::tiles(&mut p, t, held)?;
            return Ok((vec![layout], weights, p.used));
        }
        let shared = Shared::take(&mut p, t)?;
        let (from, mut used) = (p.used, 0);
        let mut sizes = Vec::new();
        for t in &t.sizes() {
            p.used = from;
            sizes.push(Self::loops(&mut p, t, &held, &shared)?);
            used = used.max(p.used);
        }
        Ok((sizes, weights, used))
    }

    /// The scratch of one of [`Tower::sizes`], beside what they share.
    // TODO(rusty-bends-overhaul): the scratch lies behind every shared byte, and the first `slots`
    // rows of a shared buffer are the size's own rows.
    fn loops(p: &mut Take, t: &Tower, held: &Held, shared: &Shared) -> Result<Self> {
        let (c, n, wide, inner) = (t.width, t.slots, t.heads * LANES, t.inner());
        let first = |s: Span| -> Result<Span> { Ok(s.subspan(0, s.bytes() / u64::from(shared.slots) * u64::from(n))?) };
        let steps = held.adapter.steps.iter().enumerate().map(|(i, &(weight, bias))| {
            let [_, outputs] = t.adapter_step(i);
            Ok(AdapterStep { weight, bias, out: p.take(outputs, t.tokens(), 2)?, active: p.take(outputs, t.tokens(), 2)? })
        });
        let adapter = steps.collect::<Result<_>>()?;
        let three = |p: &mut Take, width: u32, rows: u32| -> Result<[Span; 3]> {
            Ok([p.take(width, rows, 2)?, p.take(width, rows, 2)?, p.take(width, rows, 2)?])
        };
        let score = t.score_rows();
        let [input, turn, no_turn, zero_rows, ranges, whole, windows] = shared.rows;
        let (turn, no_turn) = (first(turn)?, first(no_turn)?);
        let (stream, h, mixed) = (p.take(c, n, 4)?, p.take(c, n, 2)?, p.take(wide, n, t.mixed_bytes())?);
        let heads = three(p, wide, n)?;
        let rows = Rows {
            n,
            h,
            h2: p.take(c, n, 2)?,
            turn,
            no_turn,
            flat: three(p, wide, n)?,
            heads,
            mixed,
            joined: p.take(wide, n, 2)?,
            attended: p.take(c, n, 2)?,
            up: p.take(inner, n, 2)?,
            gate: (t.form == Form::Sandwich).then(|| p.take(inner, n, 2)).transpose()?,
            active: p.take(inner, n, 2)?,
            down: p.take(c, n, 2)?,
            stream: [stream, p.take(c, n, 4)?, stream],
            next_h: h,
        };
        Ok(Self {
            layers: held.layers.clone(),
            first_norm: held.first_norm.clone(),
            first_bounds: held.first_bounds,
            adapter,
            adapter_live: held.adapter.clone(),
            adapter_sets: held.sets.clone(),
            zero_bias: held.zero_bias,
            no_turn,
            input: first(input)?,
            stream,
            zero_rows: first(zero_rows)?,
            turn,
            live: shared.live.clone(),
            ranges: first(ranges)?,
            whole: first(whole)?,
            windows: first(windows)?,
            h,
            heads,
            mixed,
            rows,
            head: None,
            scores: [p.take(n, score, 4)?, p.take(n, score, 4)?, p.take(n, score, 4)?],
            weights: three(p, n, score)?,
            merged: shared.merged.map(first).transpose()?,
        })
    }

    /// The scratch of a [`Tower::routed`] encoder: whole buffers, and one block of rows of each.
    fn tiles(p: &mut Take, t: &Tower, held: Held) -> Result<Self> {
        let (c, n, block, wide, inner) = (t.width, t.slots, BLOCK_ROWS, t.heads * LANES, t.inner());
        let no_turn = p.take(LANES, n, 4)?;
        let mut adapter = Vec::new();
        for (i, (weight, bias)) in held.adapter.steps.iter().copied().enumerate() {
            let [_, n] = t.adapter_step(i);
            adapter.push(AdapterStep { weight, bias, out: p.take(n, t.tokens(), 2)?, active: p.take(n, t.tokens(), 2)? });
        }
        let three = |p: &mut Take, width: u32, rows: u32| -> Result<[Span; 3]> {
            Ok([p.take(width, rows, 2)?, p.take(width, rows, 2)?, p.take(width, rows, 2)?])
        };
        let score = t.score_rows();
        let input = p.take(c, n, 4)?;
        let stream = p.take(c, n, 4)?;
        let turn = p.take(LANES, n, 4)?;
        let h = p.take(c, n, 2)?;
        let heads = three(p, wide, n)?;
        let mixed = p.take(wide, n, 2)?;
        let rows = Rows {
            n: block,
            h: p.take(c, block, 2)?,
            h2: p.take(c, block, 2)?,
            turn: p.take(LANES, block, 4)?,
            no_turn: no_turn.subspan(0, u64::from(LANES * block) * 4)?,
            flat: three(p, wide, block)?,
            heads: three(p, wide, block)?,
            mixed: p.take(wide, block, 2)?,
            joined: p.take(wide, block, 2)?,
            attended: p.take(c, block, 2)?,
            up: p.take(inner, block, 2)?,
            gate: (t.form == Form::Sandwich).then(|| p.take(inner, block, 2)).transpose()?,
            active: p.take(inner, block, 2)?,
            down: p.take(c, block, 2)?,
            stream: [p.take(c, block, 4)?, p.take(c, block, 4)?, p.take(c, block, 4)?],
            next_h: p.take(c, block, 2)?,
        };
        let head = Some([p.take(LANES, n, 2)?, p.take(LANES, n, 2)?, p.take(LANES, n, 2)?, p.take(LANES, n, 2)?]);
        Ok(Self {
            layers: held.layers,
            first_norm: held.first_norm,
            first_bounds: held.first_bounds,
            adapter,
            adapter_live: held.adapter,
            adapter_sets: held.sets,
            zero_bias: held.zero_bias,
            no_turn,
            input,
            stream,
            zero_rows: p.take(c, n, 2)?,
            turn,
            live: LayerSpans::take(p, t)?,
            ranges: p.take(2, n, 4)?,
            whole: p.take(2, n, 4)?,
            windows: p.take(2, n, 4)?,
            h,
            heads,
            mixed,
            rows,
            head,
            scores: [p.take(n, score, 4)?, p.take(n, score, 4)?, p.take(n, score, 4)?],
            weights: three(p, n, score)?,
            merged: t.adapter.first().map(|&k| p.take(k, t.tokens(), 2)).transpose()?,
        })
    }
}

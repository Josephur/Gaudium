//! Geometry and HBM layout of an on-card vision encoder.
use super::kernels::{LANES, MAX_WIDTH};
use super::{Error, Result, PANEL_INPUTS, PANEL_ROWS};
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
/// Outputs of a dense product step.
const OUTPUT_STEP: u32 = super::PANEL_OUTPUTS;
const PLAN_BASE: u64 = 0x1001_6000_8000_0000;

/// A vision tower: a stack of pre-norm transformer layers with rotary attention and a two-layer
/// MLP, then dense steps on the merged patches.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tower {
    pub(crate) width: u32,
    pub(crate) heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) mlp: u32,
    /// For every layer: whether a patch attends to its whole image, or to its window only.
    pub(crate) whole: Vec<bool>,
    pub(crate) eps: f32,
    /// The tanh form of GELU (otherwise the exact one).
    pub(crate) gelu_tanh: bool,
    /// Patches a run holds.
    pub(crate) slots: u32,
    /// Patches merged into one token.
    pub(crate) merge: u32,
    /// Widths of the dense steps behind the merge: inputs, then the outputs of every step.
    pub(crate) adapter: Vec<u32>,
    /// The tanh form of GELU behind those steps.
    pub(crate) adapter_tanh: bool,
    /// How many of the steps are followed by the activation.
    pub(crate) activations: usize,
    /// For a session with routed matrix-engine firmware. It takes no tiled windows and holds fewer
    /// commands, so programs over one block of rows and one head serve the whole layer.
    pub(crate) routed: bool,
}

impl Tower {
    /// The slots a run needs for images of up to `patches`.
    pub(crate) fn slots_for(patches: u64) -> u32 {
        patches.next_multiple_of(u64::from(SLOT_STEP)).clamp(u64::from(SLOT_STEP), u64::from(MAX_SLOTS)) as u32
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

    /// Its layers and patch slots: what the command budget of a load depends on.
    pub(crate) fn extent(&self) -> [usize; 2] {
        [self.layers(), self.slots as usize]
    }

    /// Query rows of one score block. Without tiled windows a program holds three smaller blocks, so
    /// the matrix and vector engines still work on different ones.
    pub(super) fn score_rows(&self) -> u32 {
        if self.routed { SCORE_ROWS / 2 } else { SCORE_ROWS }
    }

    pub(super) fn layers(&self) -> usize {
        self.whole.len()
    }

    /// The MLP's inner width as stored: padded with zero channels to a product step.
    pub(super) fn inner(&self) -> u32 {
        self.mlp.next_multiple_of(OUTPUT_STEP)
    }

    pub(crate) fn tokens(&self) -> u32 {
        self.slots / self.merge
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
            && self.head_dim.is_multiple_of(2)
            && self.mlp > 0
            && !self.whole.is_empty()
            && self.eps > 0.0
            && self.slots.is_multiple_of(SLOT_STEP)
            && (SLOT_STEP..=MAX_SLOTS).contains(&self.slots)
            && self.merge > 0
            && self.slots.is_multiple_of(self.merge * PANEL_ROWS)
            && self.slots.is_multiple_of(BLOCK_ROWS)
            && steps >= 2
            && self.activations < steps
            && self.adapter[..steps - 1].iter().all(|&k| k >= PANEL_INPUTS && k.is_multiple_of(LANES))
            && self.adapter[1..].iter().all(|&n| n.is_multiple_of(OUTPUT_STEP));
        if ok { Ok(()) } else { Err(Error::from("this vision tower has no on-card layout")) }
    }
}

/// A weight with its bias.
type Dense = (Span, Span);

/// The weights of one layer, in one block. Every layer's block has the same shape, so one
/// program serves them all: it reads the copy in [`Layout::live`].
pub(super) struct LayerSpans {
    pub(super) block: Span,
    pub(super) qkv: [Dense; 3],
    pub(super) out: Dense,
    pub(super) norm2: [Span; 2],
    pub(super) up: Dense,
    pub(super) down: Dense,
    /// The norm behind the layer: the next layer's first, or the tower's last.
    pub(super) next: [Span; 2],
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
    pub(super) first_norm: [Span; 2],
    pub(super) adapter: Vec<AdapterStep>,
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
    /// Normed rows, queries, keys, values and attention results of every slot, BF16.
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
    pub(super) merged: Span,
}

struct Take {
    from: Span,
    used: u64,
}

impl Take {
    // TODO(rusty-bends-overhaul): spans handed out are disjoint, line-aligned and inside `from`.
    fn take(&mut self, elements: u32, rows: u32, el: u64) -> Result<Span> {
        let bytes = u64::from(elements) * u64::from(rows) * el;
        let span = self.from.subspan(self.used, bytes)?;
        self.used = (self.used + bytes).next_multiple_of(128);
        Ok(span)
    }
}

impl Layout {
    /// The bytes of the weights, and of everything.
    pub(super) fn bytes(t: &Tower) -> Result<(u64, u64)> {
        let arena = Arena::hbm(PLAN_BASE, 64 << 30)?;
        let (_, weights, total) = Self::place(arena.backing(), t)?;
        Ok((weights, total.next_multiple_of(4096)))
    }

    pub(super) fn build(from: Span, t: &Tower) -> Result<Self> {
        Ok(Self::place(from, t)?.0)
    }

    /// The buffers a layer program writes more than once.
    pub(super) fn slots(&self) -> Vec<Span> {
        self.scores.iter().chain(&self.weights).chain([&self.h, &self.stream]).copied().collect()
    }

    fn place(from: Span, t: &Tower) -> Result<(Self, u64, u64)> {
        t.check()?;
        let mut p = Take { from, used: 0 };
        let (c, n, wide, inner) = (t.width, t.slots, t.heads * LANES, t.inner());
        let norm = |p: &mut Take| -> Result<[Span; 2]> { Ok([p.take(c, 1, 4)?, p.take(c, 1, 4)?]) };
        let dense = |p: &mut Take, k: u32, n: u32| -> Result<Dense> { Ok((p.take(k, n, 2)?, p.take(n, 1, 4)?)) };
        let layer = |p: &mut Take| -> Result<LayerSpans> {
            let at = p.used;
            let mut l = LayerSpans {
                block: from,
                qkv: [dense(p, c, wide)?, dense(p, c, wide)?, dense(p, c, wide)?],
                out: dense(p, wide, c)?,
                norm2: norm(p)?,
                up: dense(p, c, inner)?,
                down: dense(p, inner, c)?,
                next: norm(p)?,
            };
            l.block = from.subspan(at, p.used - at)?;
            Ok(l)
        };
        let layers = (0..t.layers()).map(|_| layer(&mut p)).collect::<Result<Vec<_>>>()?;
        let first_norm = norm(&mut p)?;
        let mut held = Vec::new();
        for i in 0..t.adapter.len() - 1 {
            let [k, n] = t.adapter_step(i);
            held.push(dense(&mut p, k, n)?);
        }
        let zero_bias = p.take(c, 1, 4)?;
        let no_turn = p.take(LANES, n, 4)?;
        let weights = p.used;
        let mut adapter = Vec::new();
        for (i, (weight, bias)) in held.into_iter().enumerate() {
            let [_, n] = t.adapter_step(i);
            adapter.push(AdapterStep { weight, bias, out: p.take(n, t.tokens(), 2)?, active: p.take(n, t.tokens(), 2)? });
        }
        let block = if t.routed { BLOCK_ROWS } else { n };
        // one block of `whole`, or `whole` itself
        let part = |p: &mut Take, whole: Span, width: u32, el: u64| if t.routed { p.take(width, block, el) } else { Ok(whole) };
        let three = |p: &mut Take, width: u32, rows: u32| -> Result<[Span; 3]> {
            Ok([p.take(width, rows, 2)?, p.take(width, rows, 2)?, p.take(width, rows, 2)?])
        };
        let score = t.score_rows();
        let input = p.take(c, n, 4)?;
        let stream = p.take(c, n, 4)?;
        let turn = p.take(LANES, n, 4)?;
        let h = p.take(c, n, 2)?;
        let heads = three(&mut p, wide, n)?;
        let mixed = p.take(wide, n, 2)?;
        let rows = Rows {
            n: block,
            h: part(&mut p, h, c, 2)?,
            h2: p.take(c, block, 2)?,
            turn: part(&mut p, turn, LANES, 4)?,
            no_turn: no_turn.subspan(0, u64::from(LANES * block) * 4)?,
            flat: three(&mut p, wide, block)?,
            heads: if t.routed { three(&mut p, wide, block)? } else { heads },
            mixed: part(&mut p, mixed, wide, 2)?,
            joined: p.take(wide, block, 2)?,
            attended: p.take(c, block, 2)?,
            up: p.take(inner, block, 2)?,
            active: p.take(inner, block, 2)?,
            down: p.take(c, block, 2)?,
            stream: [part(&mut p, stream, c, 4)?, p.take(c, block, 4)?, part(&mut p, stream, c, 4)?],
            next_h: part(&mut p, h, c, 2)?,
        };
        let head = if t.routed { Some([p.take(LANES, n, 2)?, p.take(LANES, n, 2)?, p.take(LANES, n, 2)?, p.take(LANES, n, 2)?]) } else { None };
        let layout = Self {
            layers,
            first_norm,
            adapter,
            zero_bias,
            no_turn,
            input,
            stream,
            zero_rows: p.take(c, n, 2)?,
            turn,
            live: layer(&mut p)?,
            ranges: p.take(2, n, 4)?,
            whole: p.take(2, n, 4)?,
            windows: p.take(2, n, 4)?,
            h,
            heads,
            mixed,
            rows,
            head,
            scores: [p.take(n, score, 4)?, p.take(n, score, 4)?, p.take(n, score, 4)?],
            weights: three(&mut p, n, score)?,
            merged: p.take(t.adapter[0], t.tokens(), 2)?,
        };
        Ok((layout, weights, p.used))
    }
}

//! The shared on-card vision encoder of the Direct engines.
//!
//! A family describes its tower as a [`Tower`] (the form of its layers, widths, layer count,
//! attention scope of each layer, activation) and keeps what differs between families on the host: patch and position
//! embedding, the merge of neighbouring patches and the rows' final norm. The transformer
//! layers and the adapter behind the merge run on the card.
//!
//! The same programs over a fixed number of patch slots run every layer: a copy brings each
//! layer's weights to where they read them, because a program per layer would not fit the command
//! memory. A session with routed matrix-engine firmware has less of it, and there the programs
//! work on one block of rows or one head at a time, with copies in between. A run may hold several images:
//! every row attends to one contiguous key range (its image, or its window of the image), so
//! images in one run never see each other. The residual stream stays in f32, scores are f32.
mod kernels;
mod load;
mod plan;
pub(crate) mod qwen_vl;
pub(crate) mod rows;

pub(crate) use load::{AdapterWeights, Bounds, LayerWeights, Norm, Projection, SandwichWeights};
pub(crate) use plan::{Form, Tower};

use crate::engine::direct_abi::{TableKernels, TableTexts};
use crate::engine::direct_dense;
use crate::engine::direct_graph::{copies, prepare, rows_of, rows_space, space, Bind, Graph, Mode, CORES};
pub(crate) use crate::engine::direct_graph::{Error, Result};
use crate::engine::direct_load::{self, check_stop};
use crate::engine::direct_trace::run_marked;
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use load::{PAIR_ATTENDED, PAIR_DOWN, PAIR_GATE, PAIR_JOINED};
use kernels::{BOUNDS, GELU, HEADS, HELD_KEYS, HELD_SOFTMAX, JOIN, LANES, RESIDUAL, SOFTMAX, WIDE_JOIN};
use plan::{Activation, AdapterSet, Layout, Rows, BLOCK_ROWS, SCORE_SLOTS};
use std::path::Path;

/// Rows of one dense product of up to 2,048 outputs, and of the tallest panel for a reduction of
/// 4,096 inputs or more.
const PRODUCT_ROWS: u32 = 2048;
const PANEL_ROWS: u32 = 1024;
const PANEL_INPUTS: u32 = 4096;
/// Outputs of a panel come in steps of this many.
const PANEL_OUTPUTS: u32 = 512;

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

/// `c [m, n] = a [m, k] x w`, in as many products as the rows need. [`Tower::is_panel`] names
/// the weight's layout.
fn project(g: &mut Graph, t: &Tower, [m, k, n]: [u32; 3], a: Span, w: Span, c: Span) -> Result<()> {
    let panel = t.is_panel(k, n);
    // One step of a program holds at most 127 tiles, of 64 rows by 256 outputs without a panel.
    let step = if panel { PANEL_ROWS } else { PRODUCT_ROWS / n.div_ceil(2048).next_power_of_two() };
    for at in (0..m).step_by(step as usize) {
        let rows = step.min(m - at);
        let (a, c) = (rows_of(a, k, 2, at, rows)?, rows_of(c, n, 2, at, rows)?);
        let op = if !t.routed {
            direct_dense::bf16_nk(rows, k, n, [a, w, c])?
        } else if panel {
            Gemm::bf16_panel_nk(rows, k, n, bf(a, k), bf(w, k), bf(c, n))?
        } else {
            Gemm::bf16(rows, k, n, bf(a, k), bf(w, n), bf(c, n))?
        };
        g.push(Operation::Gemm(op), &[a, w], &[c]);
    }
    Ok(())
}

/// How a session takes the encoder's programs.
fn mode(tower: &Tower) -> Mode {
    if tower.routed { Mode::Cut } else { Mode::Windows }
}

/// The key range each patch slot attends to.
struct Ranges(Vec<[i32; 2]>);

impl Ranges {
    fn new(slots: u32) -> Self {
        Self(Vec::with_capacity(slots as usize))
    }

    /// The next `len` rows attend to each other.
    fn push(&mut self, len: usize) {
        let lo = self.0.len() as i32;
        self.0.extend(std::iter::repeat_n([lo, lo + len as i32], len));
    }

    /// The bytes of the whole table; an unused slot attends to the first key.
    // TODO(rusty-bends-overhaul): every row's range is non-empty and inside 0..slots.
    fn bytes(mut self, slots: u32) -> Result<Vec<u8>> {
        if self.0.len() > slots as usize {
            return Err("vision run holds more patches than its slots".into());
        }
        self.0.resize(slots as usize, [0, 1]);
        Ok(self.0.iter().flatten().flat_map(|v| v.to_le_bytes()).collect())
    }
}

/// The patches of one image (or one frame group) in the order the layers see them.
pub(crate) struct Patches {
    /// `[n, width]` rows entering the first layer.
    pub(crate) rows: Vec<f32>,
    /// `[n, head_dim / 2]`: angle cosines and sines of every rotation pair.
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
    /// Lengths of the consecutive windows; they add up to `n`.
    pub(crate) windows: Vec<usize>,
}

/// Programs that run over one block of rows or one head after the other.
struct Stage<P = PreparedDag> {
    /// Copy `i` brings the results of piece `i - 1` home and piece `i` in. Empty when the programs
    /// work on the whole.
    moves: Vec<P>,
    run: Vec<P>,
    pieces: usize,
    /// A piece is a block of rows: blocks without patches are left out.
    by_rows: bool,
}

impl<P> Stage<P> {
    /// Its programs in order, for `patches` used slots.
    // TODO(rusty-bends-overhaul): every piece that holds a patch runs once, behind its copy in and
    // in front of its copy out.
    fn sequence(&self, patches: usize) -> Vec<&P> {
        let pieces = if self.by_rows { patches.div_ceil(BLOCK_ROWS as usize).min(self.pieces) } else { self.pieces };
        let mut out = Vec::new();
        for i in 0..pieces {
            out.extend(self.moves.get(i));
            out.extend(&self.run);
        }
        out.extend(self.moves.get(pieces));
        out
    }

    fn programs(self) -> impl Iterator<Item = P> {
        self.moves.into_iter().chain(self.run)
    }
}

/// The programs for one number of patch slots.
struct Size {
    tower: Tower,
    layout: Layout,
    start: Vec<PreparedDag>,
    layer: Vec<Stage>,
    adapter: Vec<PreparedDag>,
}

/// An encoder resident on the card.
pub(crate) struct DirectVit {
    tower: Tower,
    /// For every one of [`Tower::sizes`].
    sizes: Vec<Size>,
    buffer: ResidentBuffer,
    /// Brings layer `i`'s weights and key ranges to the layer programs of every size.
    fetch: Vec<PreparedDag>,
    /// Brings set `i` of the adapter's weights to its programs, where a tower has several.
    fetch_set: Vec<PreparedDag>,
}

impl DirectVit {
    /// The HBM this encoder takes from the session's data arena.
    pub(crate) fn hbm_bytes(tower: &Tower) -> Result<u64> {
        Ok(Layout::bytes(tower)?.1)
    }

    /// Weights and scratch of [`Self::hbm_bytes`], for the memory report.
    pub(crate) fn hbm_split(tower: &Tower) -> Result<[u64; 2]> {
        let (weights, total) = Layout::bytes(tower)?;
        Ok([weights, total - weights])
    }

    /// Allocate the encoder and prepare its programs, with the kernels in `kernels_dir`. The weights
    /// follow in [`Self::load`].
    pub(crate) fn open(session: &mut DagSession, kernels_dir: &Path, tower: Tower) -> Result<Self> {
        if session.has_compact_mme() != tower.routed {
            return Err("the vision tower was planned for other matrix-engine firmware".into());
        }
        let texts = TableTexts::load(kernels::table(&tower), kernels_dir)?;
        let mode = mode(&tower);
        let buffer = session.alloc_hbm_aligned(Self::hbm_bytes(&tower)?, 4096)?;
        let layouts = Layout::build(buffer.span(), &tower)?;
        let kernels = texts.stage(session)?;
        let whole = layouts.last().ok_or("a vision tower without a size")?;
        let mut fetch = Vec::with_capacity(tower.layers());
        for (from, &all) in whole.layers.iter().zip(&tower.whole) {
            let mut nodes = copies(from.block, whole.live.block)?;
            nodes.extend(copies(if all { whole.whole } else { whole.windows }, whole.ranges)?);
            check_stop()?;
            fetch.push(session.prepare(|_| Ok(nodes))?);
        }
        let mut fetch_set = Vec::with_capacity(whole.adapter_sets.len());
        for set in &whole.adapter_sets {
            let nodes = copies(set.block, whole.adapter_live.block)?;
            fetch_set.push(session.prepare(|_| Ok(nodes))?);
        }
        let mut sizes = Vec::with_capacity(layouts.len());
        for (tower, layout) in tower.sizes().into_iter().zip(layouts) {
            let start = prepare(session, &kernels, mode, &[], |b, g| {
                // The first layer's norm of the rows as uploaded, copied into the residual stream.
                first_rows(b, g, &tower, &layout)
            })?;
            let layer = stages(session, mode, &kernels, &tower, &layout)?;
            let adapter = match layout.merged {
                Some(merged) => prepare(session, &kernels, mode, &[], |b, g| adapter(b, g, &tower, &layout, merged))?,
                None => vec![],
            };
            sizes.push(Size { tower, layout, start, layer, adapter });
        }
        Ok(Self { tower, sizes, buffer, fetch, fetch_set })
    }

    /// The buffers of the largest size, which hold those the sizes share.
    fn layout(&self) -> &Layout {
        &self.sizes[self.sizes.len() - 1].layout
    }

    /// The smallest size with `patches` slots.
    fn size(&self, patches: usize) -> Result<&Size> {
        self.sizes.iter().find(|s| patches <= s.tower.slots as usize).ok_or_else(|| "vision run holds more patches than its slots".into())
    }

    fn put(&self, session: &mut DagSession, to: Span, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > to.bytes() {
            return Err("vision upload is larger than its buffer".into());
        }
        direct_load::upload(session, self.buffer, to.address() - self.buffer.address(), bytes)
    }

    fn get(&self, session: &mut DagSession, from: Span) -> Result<Vec<u16>> {
        let raw = session.download_range(self.buffer, from.address() - self.buffer.address(), from.bytes())?;
        Ok(raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect())
    }

    fn put_norm(&self, session: &mut DagSession, to: &[Span], norm: &Norm) -> Result<()> {
        if (to.len() == 1) != norm.bias.is_empty() {
            return Err("vision norm does not match its layer form".into());
        }
        [&norm.weight, &norm.bias].into_iter().zip(to).try_for_each(|(v, &to)| self.put(session, to, &load::lane_bytes(v, self.tower.width)?))
    }

    /// Upload every weight. `layer` returns the checkpoint's layer `i`; `last_norm` is the norm
    /// behind the last layer of a [`Form::PreNorm`] tower.
    pub(crate) fn load(
        &self,
        session: &mut DagSession,
        mut layer: impl FnMut(usize) -> std::result::Result<LayerWeights, String>,
        last_norm: Option<&Norm>,
        adapter: &[AdapterWeights],
    ) -> Result<()> {
        let (t, layout) = (&self.tower, self.layout());
        let mut before = &layout.first_norm;
        // the table in front of the layer at work, and what it holds of the layer before
        let (mut table, mut held) = (layout.first_bounds, None);
        for (i, to) in layout.layers.iter().enumerate() {
            check_stop()?;
            let w = layer(i)?;
            if w.sandwich.is_some() != (t.form == Form::Sandwich) {
                return Err("vision layer weights do not match their form".into());
            }
            self.put_norm(session, before, &w.norm1)?;
            before = &to.next;
            let bounds = w.sandwich.as_ref().and_then(|s| s.bounds);
            if bounds.is_some() != t.clips {
                return Err("vision layer weights do not match their tower's bounds".into());
            }
            if let Some(table) = std::mem::replace(&mut table, to.bounds) {
                self.put(session, table, &load::bounds_table(held.as_ref(), bounds.as_ref())?)?;
            }
            held = bounds;
            self.put_norm(session, &to.norm2, &w.norm2)?;
            let ones = vec![1f32; t.head_dim as usize];
            for (j, ((span, beside), p)) in to.qkv.iter().zip(&w.qkv).enumerate() {
                self.put(session, *span, &load::to_heads(p, t)?)?;
                let bytes = match &w.sandwich {
                    Some(s) => load::head_norm([&s.query, &s.key, &ones][j], t)?,
                    None => load::head_bias(&p.bias, t)?,
                };
                self.put(session, *beside, &bytes)?;
            }
            self.put(session, to.out.0, &load::from_heads(&w.out, t)?)?;
            self.put(session, to.up, &load::stored(&w.up, t, [t.width, t.inner()])?)?;
            self.put(session, to.down.0, &load::stored(&w.down, t, [t.inner(), t.width])?)?;
            let [out, down] = w.sandwich.as_ref().map_or([&w.out.bias, &w.down.bias], |s| [&s.attended, &s.down]);
            self.put(session, to.out.1, &load::lane_bytes(out, t.width)?)?;
            self.put(session, to.down.1, &load::lane_bytes(down, t.width)?)?;
            match (to.act, &w.sandwich) {
                (Activation::Bias(to), _) => self.put(session, to, &load::lane_bytes(&w.up.bias, t.inner())?)?,
                (Activation::Gate(to), Some(s)) => self.put(session, to, &load::stored(&s.gate, t, [t.width, t.inner()])?)?,
                (Activation::Gate(_), None) => return Err("a gated vision layer without its gate".into()),
            }
        }
        if let Some(table) = table {
            self.put(session, table, &load::bounds_table(held.as_ref(), None)?)?;
        }
        match last_norm {
            Some(norm) => self.put_norm(session, before, norm)?,
            // the last layer's rows leave from the residual stream
            None if t.form == Form::Sandwich => before.iter().try_for_each(|&to| self.put(session, to, &vec![0u8; to.bytes() as usize]))?,
            None => return Err("this vision tower ends with a norm".into()),
        }
        self.put_adapter(session, layout.adapter_sets.first().unwrap_or(&layout.adapter_live), adapter)?;
        for zero in [layout.zero_rows, layout.zero_bias, layout.input].into_iter().chain(layout.merged) {
            self.put(session, zero, &vec![0u8; zero.bytes() as usize])?;
        }
        // Values are not rotated: cosine 1, sine 0.
        let mut one = vec![1f32; LANES as usize / 2];
        one.resize(LANES as usize, 0.0);
        let row: Vec<u8> = one.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(session, layout.no_turn, &row.repeat(t.slots as usize))?;
        self.put(session, layout.turn, &row.repeat(t.slots as usize))
    }

    fn put_adapter(&self, session: &mut DagSession, to: &AdapterSet, adapter: &[AdapterWeights]) -> Result<()> {
        if adapter.len() != to.steps.len() {
            return Err("vision adapter does not match its description".into());
        }
        for (i, (w, &(weight, bias))) in adapter.iter().zip(&to.steps).enumerate() {
            let [k, n] = self.tower.adapter_step(i);
            self.put(session, weight, &load::stored(&w.projection, &self.tower, [k, n])?)?;
            self.put(session, bias, &load::lane_bytes(&w.projection.bias, n)?)?;
        }
        Ok(())
    }

    /// Upload the dense steps behind tap `tap` of [`Tower::taps`].
    pub(crate) fn load_tap(&self, session: &mut DagSession, tap: usize, adapter: &[AdapterWeights]) -> Result<()> {
        let set = self.layout().adapter_sets.get(tap + 1).ok_or("this vision tower has no such tap")?;
        self.put_adapter(session, set, adapter)
    }

    /// Whether one run holds an image of `patches`.
    pub(crate) fn fits(&self, patches: usize) -> bool {
        (1..=self.tower.slots as usize).contains(&patches)
    }

    /// Encode images of `sizes` patches in as few runs as they need. `patches` gives an image's
    /// rows, `merge` turns the last layer's into the adapter's input. Returns every image's adapter
    /// rows (the merged ones of a tower without adapter), or `None` when `stop` asked to end before
    /// a run.
    pub(crate) fn run(
        &self,
        session: &mut DagSession,
        sizes: &[usize],
        patches: impl FnMut(usize) -> Patches,
        merge: impl Fn(usize, &[u16]) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<u16>>>> {
        let mut out = self.run_tapped(session, sizes, patches, |i, _, rows| merge(i, rows), stop)?;
        Ok(out.as_mut().map(|all| all.swap_remove(0)))
    }

    /// [`Self::run`] with the rows of every tap: a list of images behind the last layer, then one
    /// behind each of [`Tower::taps`]. `merge` also gets the list's number.
    pub(crate) fn run_tapped(
        &self,
        session: &mut DagSession,
        sizes: &[usize],
        mut patches: impl FnMut(usize) -> Patches,
        merge: impl Fn(usize, usize, &[u16]) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<Vec<u16>>>>> {
        let mut done = vec![Vec::with_capacity(sizes.len()); 1 + self.tower.taps.len()];
        for run in runs(sizes, self.tower.slots as usize)? {
            let held: Vec<Patches> = run.clone().map(&mut patches).collect();
            // A cancelled front leaves rows unfinished: they must not be used.
            if stop() {
                return Ok(None);
            }
            for (set, rows) in self.encode(session, &held)?.into_iter().enumerate() {
                let merged = run.clone().zip(&rows).map(|(i, rows)| merge(i, set, rows));
                let Some(&outputs) = self.tower.adapter.last() else {
                    done[set].extend(merged);
                    continue;
                };
                let out = self.adapt(session, set, &merged.flatten().collect::<Vec<u16>>())?;
                let mut at = 0;
                for i in run.clone() {
                    let len = sizes[i] / self.tower.merge as usize * outputs as usize;
                    done[set].push(out.get(at..at + len).ok_or("vision run returned too few rows")?.to_vec());
                    at += len;
                }
            }
        }
        Ok(Some(done))
    }

    /// Release the programs, before the session closes.
    pub(crate) fn release(self, session: &mut DagSession) {
        let sizes = self.sizes.into_iter().flat_map(|s| s.layer.into_iter().flat_map(Stage::programs).chain(s.start).chain(s.adapter));
        for program in self.fetch.into_iter().chain(self.fetch_set).chain(sizes) {
            let _ = session.release(program);
        }
    }

    /// Run the layers on up to [`Tower::slots`] patches of one or more images. Returns every
    /// image's `[n, width]` BF16 rows behind the last norm, or behind the last layer of a tower
    /// that has none, in the order they came in; then the same of every tap.
    // TODO(rusty-bends-overhaul): every layer runs once, in order, and a tap's rows are read behind
    // its layer and in front of the next.
    fn encode(&self, session: &mut DagSession, images: &[Patches]) -> Result<Vec<Vec<Vec<u16>>>> {
        let counts = self.enter(session, images)?;
        let total = counts.iter().sum();
        let (mut out, mut from) = (vec![vec![]], 0);
        for &tap in &self.tower.taps {
            self.layers(session, total, from..tap + 1)?;
            from = tap + 1;
            out.push(self.leave(session, &counts, true)?);
        }
        self.layers(session, total, from..self.tower.layers())?;
        out[0] = self.leave(session, &counts, false)?;
        Ok(out)
    }

    /// Uploads what the first layer reads. Returns the images' patches.
    // TODO(rusty-bends-overhaul): image i's rows occupy the slots behind those of images 0..i
    // and its ranges name only those slots.
    fn enter(&self, session: &mut DagSession, images: &[Patches]) -> Result<Vec<usize>> {
        let size = self.size(images.iter().map(|p| p.windows.iter().sum::<usize>()).sum())?;
        let (t, layout) = (&size.tower, &size.layout);
        let (width, pairs) = (t.width as usize, t.head_dim as usize / 2);
        let mut counts = Vec::with_capacity(images.len());
        let (mut whole, mut windows) = (Ranges::new(t.slots), Ranges::new(t.slots));
        for p in images {
            let n = p.rows.len() / width;
            if n == 0
                || p.rows.len() != n * width
                || p.cos.len() != n * pairs
                || p.sin.len() != n * pairs
                || p.windows.contains(&0)
                || p.windows.iter().sum::<usize>() != n
            {
                return Err("image patches do not match the vision tower".into());
            }
            counts.push(n);
            whole.push(n);
            p.windows.iter().for_each(|&len| windows.push(len));
        }
        let whole = whole.bytes(t.slots)?;
        let windows = windows.bytes(t.slots)?;
        let mut at = 0;
        for (p, &n) in images.iter().zip(&counts) {
            let [input, turn] = [(layout.input, t.width), (layout.turn, LANES)].map(|(s, w)| rows_of(s, w, 4, at, n as u32));
            self.put(session, input?, &rows::to_lanes(&p.rows, width))?;
            let mut pairs_of = vec![0u8; n * LANES as usize * 4];
            rows::par_rows(&mut pairs_of, LANES as usize * 4, |i, to| {
                let mut row = [0f32; LANES as usize];
                row[..LANES as usize / 2].fill(1.0);
                row[..pairs].copy_from_slice(&p.cos[i * pairs..][..pairs]);
                row[LANES as usize / 2..][..pairs].copy_from_slice(&p.sin[i * pairs..][..pairs]);
                to.as_chunks_mut::<4>().0.iter_mut().zip(row).for_each(|(to, v)| *to = v.to_le_bytes());
            });
            self.put(session, turn?, &pairs_of)?;
            at += n as u32;
        }
        self.put(session, layout.whole, &whole)?;
        self.put(session, layout.windows, &windows)?;
        Ok(counts)
    }

    /// Runs the layers of `range` on the `patches` rows that [`Self::enter`] uploaded.
    fn layers(&self, session: &mut DagSession, patches: usize, range: std::ops::Range<usize>) -> Result<()> {
        let size = self.size(patches)?;
        let layer: Vec<&PreparedDag> = size.layer.iter().flat_map(|s| s.sequence(patches)).collect();
        let start = if range.start == 0 { &size.start[..] } else { &[] };
        let layers = self.fetch[range].iter().flat_map(|fetch| std::iter::once(fetch).chain(layer.iter().copied()));
        let programs: Vec<&PreparedDag> = start.iter().chain(layers).collect();
        // Row loops do without a wait on the host after every window of a program.
        run_marked(session, &programs, !size.tower.routed, "vision layers")
    }

    /// The rows behind the last layer, for images of `counts` patches. `raw`: the residual stream
    /// behind the layer that ran last, without a norm.
    fn leave(&self, session: &mut DagSession, counts: &[usize], raw: bool) -> Result<Vec<Vec<u16>>> {
        let total = counts.iter().sum();
        let size = self.size(total)?;
        let (t, layout, used) = (&size.tower, &size.layout, u32::try_from(total)?);
        let width = t.width as usize;
        let out = match t.form {
            Form::PreNorm if !raw => self.get(session, rows_of(layout.h, t.width, 2, 0, used)?)?,
            _ => {
                let raw = self.get(session, rows_of(layout.stream, t.width, 4, 0, used)?)?;
                rows::from_lanes(&raw, width)
            }
        };
        let mut at = 0;
        Ok(counts
            .iter()
            .map(|n| {
                let rows = out[at..at + n * width].to_vec();
                at += n * width;
                rows
            })
            .collect())
    }

    /// Run the adapter with set `set` of its weights on up to a run's merged rows `[n, inputs]`
    /// (BF16). Returns `[n, outputs]` without the last projection's bias.
    fn adapt(&self, session: &mut DagSession, set: usize, merged: &[u16]) -> Result<Vec<u16>> {
        let &[inputs, ..] = self.tower.adapter.as_slice() else {
            return Err("this vision tower has no adapter".into());
        };
        let inputs = inputs as usize;
        let n = merged.len() / inputs;
        let size = self.size(n * self.tower.merge as usize)?;
        let (t, layout) = (&size.tower, &size.layout);
        let to = layout.merged.ok_or("this vision tower has no adapter")?;
        if n == 0 || merged.len() != n * inputs || n > t.tokens() as usize {
            return Err("merged patches do not match the vision adapter".into());
        }
        let bytes: Vec<u8> = merged.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(session, to, &bytes)?;
        session.run_sequence(&self.fetch_set.get(set).into_iter().chain(&size.adapter).collect::<Vec<_>>())?;
        let last = t.adapter.len() - 2;
        self.get(session, rows_of(layout.adapter[last].out, t.adapter[last + 1], 2, 0, n as u32)?)
    }
}

/// Consecutive images that fit one run of `slots` patches together.
// TODO(rusty-bends-overhaul): the ranges cover every image once, in order, and no run exceeds
// `slots`.
fn runs(sizes: &[usize], slots: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let mut used = 0;
    for (i, &n) in sizes.iter().enumerate() {
        if n == 0 || n > slots {
            return Err(format!("an image of {n} patches does not fit a vision run of {slots}").into());
        }
        match out.last_mut() {
            Some(run) if used + n <= slots => run.end = i + 1,
            _ => {
                out.push(i..i + 1);
                used = 0;
            }
        }
        used += n;
    }
    Ok(out)
}

/// The copy between the `heads` parts of `[LANES, blocks * n, heads]` that hold the `n` rows of
/// block `i`, and a dense `[LANES, n, heads]`.
fn block_of(whole: Span, block: Span, [n, slots, heads, i]: [u32; 4], out: bool) -> Result<Node> {
    let [width, pitch] = [n, slots].map(|rows| rows * LANES * 2);
    let at = u64::from(i * width);
    let whole = whole.subspan(at, whole.bytes() - at)?;
    let (from, to, pitches) = if out { (block, whole, [width, pitch]) } else { (whole, block, [pitch, width]) };
    Ok(Node { op: Operation::Edma(EdmaTransfer::pitched(from, to, heads, width, pitches, Element::Bf16)?), after: vec![] })
}

/// The copies around `pieces` runs of the same programs: `i` holds the results of piece `i - 1`
/// and what piece `i` reads.
fn moves(
    session: &mut DagSession,
    pieces: u32,
    bring: impl Fn(u32) -> Result<Vec<Node>>,
    take: impl Fn(u32) -> Result<Vec<Node>>,
) -> Result<Vec<PreparedDag>> {
    (0..=pieces)
        .map(|i| {
            let mut nodes = if i > 0 { take(i - 1)? } else { vec![] };
            if i < pieces {
                nodes.extend(bring(i)?);
            }
            session.prepare(|_| Ok(nodes))
        })
        .collect()
}

/// The programs of a layer behind its weights' copy.
fn stages(session: &mut DagSession, mode: Mode, k: &TableKernels<'_>, t: &Tower, l: &Layout) -> Result<Vec<Stage>> {
    let Some(head) = l.head else {
        let run = prepare(session, k, mode, &l.slots(), |b, g| whole_layer(b, g, t, l))?;
        return Ok(vec![Stage { moves: vec![], run, pieces: 1, by_rows: false }]);
    };
    let (r, blocks) = (&l.rows, t.slots / l.rows.n);
    let block = |whole: Span, part: Span, width: u32, el: u64, i: u32, out: bool| {
        let whole = rows_of(whole, width, el, i * r.n, r.n)?;
        if out { copies(part, whole) } else { copies(whole, part) }
    };
    let split = |whole: Span, part: Span, i: u32, out: bool| block_of(whole, part, [r.n, t.slots, t.heads, i], out);
    let front = Stage {
        moves: moves(
            session,
            blocks,
            |i| Ok([block(l.h, r.h, t.width, 2, i, false)?, block(l.turn, r.turn, LANES, 4, i, false)?].concat()),
            |i| l.heads.iter().zip(r.heads).map(|(&whole, part)| split(whole, part, i, true)).collect(),
        )?,
        run: prepare(session, k, mode, &[], |b, g| project_rows(b, g, t, l))?,
        pieces: blocks as usize,
        by_rows: true,
    };
    let of = |s: Span, h: u32| rows_of(s, LANES, 2, h * t.slots, t.slots);
    let heads = Stage {
        moves: moves(
            session,
            t.heads,
            |h| Ok([copies(of(l.heads[0], h)?, head[0])?, copies(of(l.heads[1], h)?, head[1])?, copies(of(l.heads[2], h)?, head[2])?].concat()),
            |h| copies(head[3], of(l.mixed, h)?),
        )?,
        run: prepare(session, k, mode, &[], |b, g| attend(b, g, t, l, head, &mut 0))?,
        pieces: t.heads as usize,
        by_rows: false,
    };
    let back = Stage {
        moves: moves(
            session,
            blocks,
            |i| {
                let mut nodes = block(l.stream, r.stream[0], t.width, 4, i, false)?;
                nodes.push(split(l.mixed, r.mixed, i, false)?);
                Ok(nodes)
            },
            |i| Ok([block(l.stream, r.stream[2], t.width, 4, i, true)?, block(l.h, r.next_h, t.width, 2, i, true)?].concat()),
        )?,
        run: prepare(session, k, mode, &[], |b, g| finish_rows(b, g, t, l))?,
        pieces: blocks as usize,
        by_rows: true,
    };
    Ok(vec![front, heads, back])
}

/// The bounds a launch holds values inside: the table, and the first pair the kernel reads there. None
/// of a tower without them.
#[derive(Clone, Copy)]
struct Clip(Option<Span>, u32);

impl Clip {
    /// What goes behind a kernel's other inputs.
    fn views(self) -> Option<(Span, &'static [u32])> {
        self.0.map(|table| (table, &[BOUNDS][..]))
    }

    fn scalars(self, plain: &[u32]) -> Vec<u32> {
        plain.iter().copied().chain(self.0.map(|_| self.1)).collect()
    }
}

/// The first layer's norm of the rows as uploaded, which go on into the residual stream.
fn first_rows(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    residual(b, g, t, t.slots, l.input, l.zero_rows, l.zero_bias, &l.first_norm, [l.stream, l.h], Clip(l.first_bounds, PAIR_DOWN))
}

/// The end of a sublayer: its output `y` joins the residual stream `x`, and the normed rows the next
/// one reads. `beside` is the bias of `y` or the weight of its norm. `clip` names the bounds of both.
#[allow(clippy::too_many_arguments)]
fn residual(
    b: &Bind<'_, '_>,
    g: &mut Graph,
    t: &Tower,
    n: u32,
    x: Span,
    y: Span,
    beside: Span,
    norm: &[Span],
    [xo, h]: [Span; 2],
    clip: Clip,
) -> Result<()> {
    let c = t.width;
    let (rows, row) = ([c, n], [c]);
    let mut views: Vec<(Span, &[u32])> = vec![(x, &rows), (y, &rows), (beside, &row)];
    views.extend(norm.iter().map(|&s| (s, &row[..])));
    views.extend(clip.views());
    let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
    views.extend([(xo, &rows[..]), (h, &rows[..])]);
    let op = b.launch(RESIDUAL, &views, &clip.scalars(&[t.eps.to_bits()]), rows_space(n))?;
    g.push(op, &reads, &[xo, h]);
    Ok(())
}

fn gelu(
    b: &Bind<'_, '_>,
    g: &mut Graph,
    tanh: bool,
    [f, n]: [u32; 2],
    [y, bias, out]: [Span; 3],
) -> Result<()> {
    let op = b.launch(GELU,
        &[(y, &[f, n]), (bias, &[f]), (out, &[f, n])],
        &[u32::from(tanh)],
        space([f / LANES, n], [f / LANES, n.div_ceil(CORES)]),
    )?;
    g.push(op, &[y, bias], &[out]);
    Ok(())
}

/// The live layer over every slot in one program.
fn whole_layer(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    project_rows(b, g, t, l)?;
    let mut unit = 0;
    for h in 0..t.heads {
        let of = |s: Span, el: u64| rows_of(s, LANES, el, h * t.slots, t.slots);
        attend(b, g, t, l, [of(l.heads[0], 2)?, of(l.heads[1], 2)?, of(l.heads[2], 2)?, of(l.mixed, t.mixed_bytes())?], &mut unit)?;
    }
    finish_rows(b, g, t, l)
}

/// Queries, keys and values of the live layer from its normed rows.
fn project_rows(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    let r: &Rows = &l.rows;
    let (n, wide) = (r.n, t.heads * LANES);
    let elements = t.head_dim as f32;
    for (j, (weight, beside)) in l.live.qkv.iter().enumerate() {
        project(g, t, [n, t.width, wide], r.h, *weight, r.flat[j])?;
        let turn = if j == 2 { r.no_turn } else { r.turn };
        // The softmax keeps the keys of 128 rows in the lane order of its weights.
        let rows = u32::from(j == 2);
        let (width, scalars) = match t.form {
            Form::PreNorm => (wide, vec![if j == 0 { elements.sqrt().recip() } else { 1f32 }.to_bits(), rows]),
            Form::Sandwich => (LANES, vec![elements.recip().to_bits(), t.eps.to_bits(), rows]),
        };
        let clip = Clip(l.live.bounds, j as u32);
        let (flat, own, turns, split) = ([wide, n], [width], [LANES, n], [LANES, n, t.heads]);
        let mut views: Vec<(Span, &[u32])> = vec![(r.flat[j], &flat), (*beside, &own), (turn, &turns)];
        views.extend(clip.views());
        let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
        views.push((r.heads[j], &split));
        let op = b.launch(HEADS, &views, &clip.scalars(&scalars), rows_space(n))?;
        g.push(op, &reads, &[r.heads[j]]);
    }
    Ok(())
}

/// The kernel that turns a tower's scores into weights.
fn softmax(t: &Tower) -> usize {
    if !t.routed && t.slots <= HELD_KEYS { HELD_SOFTMAX } else { SOFTMAX }
}

/// The attention of one head: its queries, keys, values and result over every slot. `unit` counts
/// the score blocks, which take the score slots in turn.
fn attend(
    b: &Bind<'_, '_>,
    g: &mut Graph,
    t: &Tower,
    l: &Layout,
    [q, keys, values, out]: [Span; 4],
    unit: &mut usize,
) -> Result<()> {
    let n = t.slots;
    let block = t.score_rows();
    for at in (0..n).step_by(block as usize) {
        let rows = block.min(n - at);
        let slot = *unit % SCORE_SLOTS;
        *unit += 1;
        let scores = rows_of(l.scores[slot], n, 4, 0, rows)?;
        let weights = rows_of(l.weights[slot], n, 2, 0, rows)?;
        let (q, out) = (rows_of(q, LANES, 2, at, rows)?, rows_of(out, LANES, t.mixed_bytes(), at, rows)?);
        let range = rows_of(l.ranges, 2, 4, at, rows)?;
        if !t.routed {
            for op in direct_dense::f32_rows(rows, LANES, n, BLayout::Nk, [q, keys, scores])? {
                g.push(op, &[q, keys], &[scores]);
            }
        } else {
            let to = Fp32Matrix::new(scores.address(), scores.bytes(), n);
            let op = Fp32Gemm::new(rows, LANES, n, BLayout::Nk, bf(q, LANES), bf(keys, LANES), to)?;
            g.push(Operation::Fp32(op), &[q, keys], &[scores]);
        }
        let op = b.launch(softmax(t), &[(scores, &[n, rows]), (range, &[2, rows]), (weights, &[n, rows])], &[], rows_space(rows))?;
        g.push(op, &[scores, range], &[weights]);
        weigh(g, t, rows, weights, values, out)?;
    }
    Ok(())
}

/// `out [rows, LANES] = weights [rows, n] x values [n, LANES]` over the `n` slots: one loop into f32,
/// or 2,048 rows a product.
fn weigh(g: &mut Graph, t: &Tower, rows: u32, weights: Span, values: Span, out: Span) -> Result<()> {
    let n = t.slots;
    if t.whole_heads() {
        let to = Fp32Matrix::new(out.address(), out.bytes(), LANES);
        let op = Fp32Gemm::new(rows, n, LANES, BLayout::Kn, bf(weights, n), bf(values, LANES), to)?;
        g.push(Operation::Fp32(op.with_split_loop(false).ok_or("no loop for the vision tower's heads")?), &[weights, values], &[out]);
        return Ok(());
    }
    for at in (0..rows).step_by(PRODUCT_ROWS as usize) {
        let some = PRODUCT_ROWS.min(rows - at);
        let (weights, out) = (rows_of(weights, n, 2, at, some)?, rows_of(out, LANES, 2, at, some)?);
        let op = Gemm::bf16(some, n, LANES, bf(weights, n), bf(values, LANES), bf(out, LANES))?;
        g.push(Operation::Gemm(op), &[weights, values], &[out]);
    }
    Ok(())
}

/// The live layer behind its attention: from the residual stream to the next layer's, and to its
/// normed rows.
fn finish_rows(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    let (w, r) = (&l.live, &l.rows);
    let (n, wide, inner) = (r.n, t.heads * LANES, t.inner());
    let join = if t.whole_heads() { WIDE_JOIN } else { JOIN };
    let clip = |pair| Clip(w.bounds, pair);
    let (split, flat) = ([LANES, n, t.heads], [wide, n]);
    let mut views: Vec<(Span, &[u32])> = vec![(r.mixed, &split)];
    views.extend(clip(PAIR_JOINED).views());
    let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
    views.push((r.joined, &flat));
    let op = b.launch(join, &views, &clip(PAIR_JOINED).scalars(&[]), rows_space(n))?;
    g.push(op, &reads, &[r.joined]);
    project(g, t, [n, wide, t.width], r.joined, w.out.0, r.attended)?;
    residual(b, g, t, n, r.stream[0], r.attended, w.out.1, &w.norm2, [r.stream[1], r.h2], clip(PAIR_ATTENDED))?;
    project(g, t, [n, t.width, inner], r.h2, w.up, r.up)?;
    match (w.act, r.gate) {
        (Activation::Bias(bias), _) => gelu(b, g, t.gelu_tanh, [inner, n], [r.up, bias, r.active])?,
        (Activation::Gate(weight), Some(gate)) => {
            project(g, t, [n, t.width, inner], r.h2, weight, gate)?;
            let rows = [inner, n];
            let mut views: Vec<(Span, &[u32])> = vec![(gate, &rows), (r.up, &rows)];
            views.extend(clip(PAIR_GATE).views());
            let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
            views.push((r.active, &rows));
            let op = b.launch(GELU, &views, &clip(PAIR_GATE).scalars(&[]), space([inner / 256, n], [inner / 256, n.div_ceil(CORES)]))?;
            g.push(op, &reads, &[r.active]);
        }
        (Activation::Gate(_), None) => return Err("a gated vision layer without its buffer".into()),
    }
    project(g, t, [n, inner, t.width], r.active, w.down.0, r.down)?;
    // Without blocks this rewrites `h` and the first stream: every reader ran before this node.
    residual(b, g, t, n, r.stream[1], r.down, w.down.1, &w.next, [r.stream[2], r.next_h], clip(PAIR_DOWN))
}

fn adapter(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout, merged: Span) -> Result<()> {
    let mut from = merged;
    for (i, step) in l.adapter.iter().enumerate() {
        let [inputs, outputs] = t.adapter_step(i);
        project(g, t, [t.tokens(), inputs, outputs], from, step.weight, step.out)?;
        if i < t.activations {
            gelu(b, g, t.adapter_tanh, [outputs, t.tokens()], [step.out, step.bias, step.active])?;
            from = step.active;
        } else {
            from = step.out;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod card_tests;
#[cfg(test)]
mod tests;

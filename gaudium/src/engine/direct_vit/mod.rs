//! The shared on-card vision encoder of the Direct engines.
//!
//! A family describes its tower as a [`Tower`] (the form of its layers, widths, layer count,
//! attention scope of each layer, activation) and keeps what differs between families on the host: patch and position
//! embedding, the merge of neighbouring patches and the rows' final norm. The transformer
//! layers and the adapter behind the merge run on the card.
//!
//! The same programs over a fixed number of patch slots run every layer: a copy brings each
//! layer's weights to where they read them, because a program per layer would not fit the command
//! memory. A run may hold several images:
//! every row attends to one contiguous key range (its image, or its window of the image), so
//! images in one run never see each other. Each starts at a slot from where the sums over its keys
//! group as they do in a run of its own ([`IMAGE_STEP`]), so its rows are the same bits whatever it
//! shares a run with.
//!
//! The matrix engine takes BF16, everything between its products stays in f32: a product's inputs go in
//! as two rows each, what BF16 holds of the values and what it leaves, and its f32 results are added
//! up by the kernel behind it. Attention weights and values alone are one rounded part, since a
//! head's result is their weighted mean.
mod kernels;
mod load;
mod plan;
pub(crate) mod qwen_vl;
pub(crate) mod room;
pub(crate) mod rows;

pub(crate) use load::{AdapterWeights, Bounds, LayerWeights, Norm, Projection, SandwichWeights};
pub(crate) use plan::{Form, Hold, Tower};

use crate::engine::direct_abi::TableTexts;
use crate::engine::direct_dense;
use crate::engine::direct_graph::{copies, prepare, rows_of, rows_space, space, Bind, Graph, CORES};
pub(crate) use crate::engine::direct_graph::{Error, Result};
use crate::engine::direct_load::{self, check_stop};
use crate::engine::direct_trace::{run_drained, run_marked};
use g2cf_exec::{
    arena::Span,
    packets::dag::Operation,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};
use load::{PAIR_ATTENDED, PAIR_DOWN, PAIR_GATE, PAIR_JOINED};
use kernels::{ADAPTER_ACT, BOUNDS, GELU, HEADS, JOIN, LANES, PAIR_LANES, RESIDUAL, SOFTMAX};
use plan::{Activation, AdapterSet, Layout, Rows, SCORE_SLOTS};
use crate::vision::PreparedImage;
use std::{path::Path, sync::Arc};

/// Rows of the tallest panel of a dense product.
const PANEL_ROWS: u32 = 1024;
/// Outputs of a panel come in steps of this many.
const PANEL_OUTPUTS: u32 = 512;

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

/// `c [m, n] = a [m, k] x w` in f32, in as many products as the rows need, over a weight stored
/// `[n, k]`.
fn project(g: &mut Graph, [m, k, n]: [u32; 3], a: Span, w: Span, c: Span) -> Result<()> {
    for at in (0..m).step_by(PANEL_ROWS as usize) {
        let rows = PANEL_ROWS.min(m - at);
        let (a, c) = (rows_of(a, k, 2, at, rows)?, rows_of(c, n, 4, at, rows)?);
        g.push(Operation::Fp32(direct_dense::f32_nk(rows, k, n, [a, w, c])?), &[a, w], &[c]);
    }
    Ok(())
}

/// An image starts at a multiple of this many slots. The softmax adds the keys of a row up in blocks of
/// 128 slots, and the matrix engine in an order that repeats inside those.
const IMAGE_STEP: usize = 128;

/// The slots that images of `sizes` patches have in one run.
// TODO(rusty-bends-overhaul): they follow each other in order without overlap, each from a multiple of
// `IMAGE_STEP` on.
fn places(sizes: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut end = 0usize;
    let mut place = |n: &usize| {
        let at = end.next_multiple_of(IMAGE_STEP);
        end = at + n;
        at..end
    };
    sizes.iter().map(&mut place).collect()
}

/// The slots of a run on programs for `slots` that no image of `places` fills.
// TODO(rusty-bends-overhaul): they and the images' slots are 0..slots, each slot once.
fn gaps(places: &[std::ops::Range<usize>], slots: usize) -> Vec<std::ops::Range<usize>> {
    let ends = std::iter::once(0).chain(places.iter().map(|p| p.end));
    let starts = places.iter().map(|p| p.start).chain([slots]);
    ends.zip(starts).filter(|(from, to)| from < to).map(|(from, to)| from..to).collect()
}

/// The slots of a run up to the last patch of its last image.
fn used(places: &[std::ops::Range<usize>]) -> usize {
    places.last().map_or(0, |p| p.end)
}

/// The key range each patch slot attends to.
struct Ranges(Vec<[i32; 2]>);

impl Ranges {
    fn new(slots: u32) -> Self {
        Self(Vec::with_capacity(slots as usize))
    }

    /// The next rows are those from slot `at` on; the ones skipped attend to the first key.
    fn skip_to(&mut self, at: usize) {
        debug_assert!(at >= self.0.len());
        self.0.resize(at, [0, 1]);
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
    /// `[n, width]` rows entering the first layer, the ones of [`Tower::lead`] first.
    pub(crate) rows: Vec<f32>,
    /// `[n, head_dim / 2]`: angle cosines and sines of every rotation pair.
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
    /// Lengths of the consecutive windows; they add up to `n`.
    pub(crate) windows: Vec<usize>,
}

/// [`Patches`] as the card reads them.
struct Ready {
    /// F32 rows in lane order.
    input: Vec<u8>,
    /// [`LANES`] values a row: the cosines, then the sines.
    turn: Vec<u8>,
    windows: Vec<usize>,
}

impl Ready {
    fn new(t: &Tower, p: &Patches) -> Result<Self> {
        let (width, pairs) = (t.width as usize, t.head_dim as usize / 2);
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
        let mut turn = vec![0u8; n * LANES as usize * 4];
        rows::par_rows(&mut turn, LANES as usize * 4, |i, to| {
            let mut row = [0f32; LANES as usize];
            row[..LANES as usize / 2].fill(1.0);
            row[..pairs].copy_from_slice(&p.cos[i * pairs..][..pairs]);
            row[LANES as usize / 2..][..pairs].copy_from_slice(&p.sin[i * pairs..][..pairs]);
            to.as_chunks_mut::<4>().0.iter_mut().zip(row).for_each(|(to, v)| *to = v.to_le_bytes());
        });
        Ok(Self { input: rows::to_lanes(&p.rows, width), turn, windows: p.windows.clone() })
    }

    /// Its rows.
    fn len(&self) -> usize {
        self.windows.iter().sum()
    }
}

/// The programs for one number of patch slots.
struct Size {
    tower: Tower,
    layout: Layout,
    start: PreparedDag,
    /// A layer in front of its attention, that, and behind it.
    layer: [PreparedDag; 3],
    adapter: Option<PreparedDag>,
}

/// The workspace of a model's steps, lent to an encoder ([`room`]): a buffer or a part of one.
#[derive(Clone, Copy)]
pub(crate) struct Workspace {
    pub(crate) buffer: ResidentBuffer,
    pub(crate) span: Span,
    pub(crate) hold: Hold,
}

/// An encoder resident on the card.
pub(crate) struct DirectVit {
    tower: Tower,
    /// For every one of [`Tower::sizes`].
    sizes: Vec<Size>,
    buffer: ResidentBuffer,
    /// The workspace of the model's steps, where the layers work in it.
    borrowed: Option<Workspace>,
    /// Brings layer `i`'s weights and key ranges to the layer programs of every size.
    fetch: Vec<PreparedDag>,
    /// Brings set `i` of the adapter's weights to its programs, where a tower has several.
    fetch_set: Vec<PreparedDag>,
}

impl DirectVit {
    /// Authenticate an optional image tower before acquiring a device.
    pub(crate) fn preflight(tower: &Tower, kernels: &Path) -> Result<()> {
        TableTexts::load(kernels::table(tower), kernels).map(drop)
    }

    /// The HBM this encoder takes from the session's data arena.
    pub(crate) fn hbm_bytes(tower: &Tower) -> Result<u64> {
        Ok(Layout::bytes(tower)?.1)
    }

    /// Weights and scratch of [`Self::hbm_bytes`], for the memory report.
    pub(crate) fn hbm_split(tower: &Tower) -> Result<[u64; 2]> {
        let (weights, total) = Layout::bytes(tower)?;
        Ok([weights, total - weights])
    }

    /// [`Self::hbm_split`] of an encoder that borrows its workspace: what it holds itself, and what it
    /// works in.
    pub(crate) fn hbm_parts(tower: &Tower, hold: Hold) -> Result<[u64; 3]> {
        let [weights, inputs, work] = Layout::parts(tower, hold)?;
        Ok([weights, (weights + inputs).next_multiple_of(4096) - weights, work])
    }

    /// Allocate the encoder and prepare its programs, with the kernels in `kernels_dir`. The weights
    /// follow in [`Self::load`].
    pub(crate) fn open(session: &mut DagSession, kernels_dir: &Path, tower: Tower) -> Result<Self> {
        Self::open_in(session, kernels_dir, tower, None)
    }

    /// [`Self::open`] of an encoder whose layers work in `borrowed`, the workspace of the model's steps.
    // TODO(rusty-bends-overhaul): no weight lies in `borrowed`, and whatever a run reads there was written
    // in that run, under the same loan.
    pub(crate) fn open_in(session: &mut DagSession, kernels_dir: &Path, tower: Tower, borrowed: Option<Workspace>) -> Result<Self> {
        if borrowed.is_some_and(|w| !w.buffer.span().contains(w.span)) {
            return Err("the workspace lent to a vision encoder lies outside its buffer".into());
        }
        let texts = TableTexts::load(kernels::table(&tower), kernels_dir)?;
        let hold = borrowed.map_or(Hold::Own, |w| w.hold);
        let [weights, inputs, _] = Self::hbm_parts(&tower, hold)?;
        let bytes = if borrowed.is_some() { weights + inputs } else { Self::hbm_bytes(&tower)? };
        let buffer = session.alloc_hbm_aligned(bytes, 4096)?;
        let layouts = Layout::build(buffer.span(), borrowed.map(|w| w.span), &tower, hold)?;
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
            let start = prepare(session, &kernels, &[], |b, g| {
                // The first layer's norm of the rows as uploaded, copied into the residual stream.
                first_rows(b, g, &tower, &layout)
            })?;
            let layer = [
                prepare(session, &kernels, &[], |b, g| project_rows(b, g, &tower, &layout))?,
                prepare(session, &kernels, &layout.slots(), |b, g| attention(b, g, &tower, &layout))?,
                prepare(session, &kernels, &[layout.stream], |b, g| finish_rows(b, g, &tower, &layout))?,
            ];
            let adapter = match layout.merged {
                Some(merged) => Some(prepare(session, &kernels, &[], |b, g| adapter(b, g, &tower, &layout, merged))?),
                None => None,
            };
            sizes.push(Size { tower, layout, start, layer, adapter });
        }
        Ok(Self { tower, sizes, buffer, borrowed, fetch, fetch_set })
    }

    /// The buffers of the largest size, which hold those the sizes share.
    fn layout(&self) -> &Layout {
        &self.sizes[self.sizes.len() - 1].layout
    }

    /// The smallest size with `patches` slots.
    fn size(&self, patches: usize) -> Result<&Size> {
        self.sizes.iter().find(|s| patches <= s.tower.slots as usize).ok_or_else(|| "vision run holds more patches than its slots".into())
    }

    /// Whether `s` lies in the workspace the encoder borrows.
    fn lent(&self, s: Span) -> bool {
        self.borrowed.is_some_and(|w| w.span.contains(s))
    }

    /// The buffer `s` is a part of.
    fn buffer_of(&self, s: Span) -> ResidentBuffer {
        self.borrowed.filter(|_| self.lent(s)).map_or(self.buffer, |w| w.buffer)
    }

    fn put(&self, session: &mut DagSession, to: Span, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > to.bytes() {
            return Err("vision upload is larger than its buffer".into());
        }
        let buffer = self.buffer_of(to);
        direct_load::upload(session, buffer, to.address() - buffer.address(), bytes)
    }

    #[cfg(test)]
    fn get(&self, session: &mut DagSession, from: Span) -> Result<Vec<u16>> {
        Ok(self.read(session, from, &[0..from.bytes() as usize / 2], u16::from_le_bytes)?.concat())
    }

    /// The values of `from`, `N` bytes each, that lie in each of `parts`.
    fn read<T, const N: usize>(&self, session: &mut DagSession, from: Span, parts: &[std::ops::Range<usize>], of: impl Fn([u8; N]) -> T) -> Result<Vec<Vec<T>>> {
        let buffer = self.buffer_of(from);
        let mut picked = rows::Picked::new(parts);
        session.consume_range(buffer, from.address() - buffer.address(), from.bytes(), |piece| {
            picked.take(piece, &of);
            Ok(())
        })?;
        picked.finish().ok_or_else(|| "vision rows past the end of their buffer".into())
    }

    fn put_norm(&self, session: &mut DagSession, to: &[Span], norm: &Norm) -> Result<()> {
        if (to.len() == 1) != norm.bias.is_empty() {
            return Err("vision norm does not match its layer form".into());
        }
        [&norm.weight, &norm.bias].into_iter().zip(to).try_for_each(|(v, &to)| self.put(session, to, &load::lane_bytes(v, self.tower.width)?))
    }

    /// Upload every weight. `layer` returns the checkpoint's layer `i`; `last_norm` is the norm
    /// behind the last layer of a tower that has one ([`Tower::last_norm`]).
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
            if w.gate.is_some() != (t.form == Form::PreRmsSwiGlu) {
                return Err("vision layer gate weight does not match its form".into());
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
            self.put(session, to.up, &load::stored(&w.up, [t.width, t.inner()])?)?;
            self.put(session, to.down.0, &load::stored(&w.down, [t.inner(), t.width])?)?;
            let [out, down] = w.sandwich.as_ref().map_or([&w.out.bias, &w.down.bias], |s| [&s.attended, &s.down]);
            self.put(session, to.out.1, &load::lane_bytes(out, t.width)?)?;
            self.put(session, to.down.1, &load::lane_bytes(down, t.width)?)?;
            match (to.act, &w.sandwich, &w.gate) {
                (Activation::Bias(to), _, _) => self.put(session, to, &load::lane_bytes(&w.up.bias, t.inner())?)?,
                (Activation::Gate(to), Some(s), None) => self.put(session, to, &load::stored(&s.gate, [t.width, t.inner()])?)?,
                (Activation::Gate(to), None, Some(g)) => self.put(session, to, &load::stored(g, [t.width, t.inner()])?)?,
                (Activation::Gate(_), _, _) => return Err("a gated vision layer without its gate".into()),
            }
        }
        if let Some(table) = table {
            self.put(session, table, &load::bounds_table(held.as_ref(), None)?)?;
        }
        match last_norm {
            Some(norm) if t.closes() => self.put_norm(session, before, norm)?,
            // the last layer's rows leave from the residual stream
            None if !t.closes() => before.iter().try_for_each(|&to| self.put(session, to, &vec![0u8; to.bytes() as usize]))?,
            Some(_) => return Err("this vision tower ends without a norm".into()),
            None => return Err("this vision tower ends with a norm".into()),
        }
        self.put_adapter(session, layout.adapter_sets.first().unwrap_or(&layout.adapter_live), adapter)?;
        // (rows in a borrowed workspace are cleared for every run: [`Self::enter`])
        let input = Some(layout.input).filter(|&s| !self.lent(s));
        for zero in [layout.zero_bias].into_iter().chain(input).chain(layout.merged) {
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
            self.put(session, weight, &load::stored(&w.projection, [k, n])?)?;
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
        self.tower.rows_of(&[patches]).is_ok_and(|rows| rows[0] <= self.tower.slots as usize)
    }

    /// The runs that take images of `sizes` patches: consecutive ones share one where that takes fewer
    /// slots.
    pub(crate) fn runs(&self, sizes: &[usize]) -> Result<Vec<std::ops::Range<usize>>> {
        let sizes = self.tower.rows_of(sizes)?;
        let slots: Vec<usize> = self.sizes.iter().map(|s| s.tower.slots as usize).collect();
        runs(&sizes, &slots, plan::LOOP_KEYS as usize)
    }

    /// The first of `images`, as many as share its run ([`Self::runs`]).
    pub(crate) fn first_run<'i>(&self, images: &'i [Arc<PreparedImage>]) -> Result<Vec<&'i PreparedImage>> {
        let sizes: Vec<usize> = images.iter().map(|im| im.n_patches()).collect();
        let run = self.runs(&sizes)?.first().map_or(0, |run| run.end);
        Ok(images[..run].iter().map(|im| &**im).collect())
    }

    /// Encode images of `sizes` patches, several to a run ([`Self::runs`]). `patches` gives an image's
    /// rows, `merge` turns the last layer's, [`Tower::lead`] among them, into the adapter's input. Returns
    /// every image's adapter rows, or `None` when `stop` asked to end before a run.
    pub(crate) fn run(
        &self,
        session: &mut DagSession,
        sizes: &[usize],
        patches: impl Fn(usize) -> Patches + Sync,
        merge: impl Fn(usize, &[u16]) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let mut out = self.run_tapped(session, None, sizes, patches, |i, _, rows| merge(i, &rows), stop)?;
        Ok(out.as_mut().map(|all| all.swap_remove(0)))
    }

    /// [`Self::run`] of a tower without adapter: every image's merged rows.
    pub(crate) fn run_merged(
        &self,
        session: &mut DagSession,
        sizes: &[usize],
        patches: impl Fn(usize) -> Patches + Sync,
        merge: impl Fn(usize, &[u16]) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<u16>>>> {
        let mut done = Vec::with_capacity(sizes.len());
        let all = self.each_run(session, None, sizes, patches, stop, |_, _, run, rows| {
            done.extend(run.zip(rows).map(|(i, rows)| merge(i, &rows)));
            Ok(())
        })?;
        Ok(all.then_some(done))
    }

    /// [`Self::run`] with the rows of every tap: a list of images behind the last layer, then one
    /// behind each of [`Tower::taps`]. `merge` also gets the list's number.
    pub(crate) fn run_tapped(
        &self,
        session: &mut DagSession,
        loan: Option<&room::Loan<'_>>,
        sizes: &[usize],
        patches: impl Fn(usize) -> Patches + Sync,
        merge: impl Fn(usize, usize, Vec<u16>) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<Vec<f32>>>>> {
        let mut done = vec![Vec::with_capacity(sizes.len()); 1 + self.tower.taps.len()];
        let all = self.each_run(session, loan, sizes, patches, stop, |session, set, run, rows| {
            let tokens: Vec<usize> = run.clone().map(|i| sizes[i] / self.tower.merge as usize).collect();
            let merged: Vec<Vec<u16>> = run.zip(rows).map(|(i, rows)| merge(i, set, rows)).collect();
            done[set].extend(self.adapt(session, set, &merged, &tokens)?);
            Ok(())
        })?;
        Ok(all.then_some(done))
    }

    /// Runs the layers over all images and gives `take` the images of a run and their rows, for the last
    /// layer (0) and for every tap. Returns whether no `stop` ended it before.
    // TODO(rusty-bends-overhaul): `take` gets every image once for the last layer and once for each tap.
    fn each_run(
        &self,
        session: &mut DagSession,
        loan: Option<&room::Loan<'_>>,
        sizes: &[usize],
        patches: impl Fn(usize) -> Patches + Sync,
        stop: &dyn Fn() -> bool,
        mut take: impl FnMut(&mut DagSession, usize, std::ops::Range<usize>, Vec<Vec<u16>>) -> Result<()>,
    ) -> Result<bool> {
        room::may_run(self.borrowed.is_some(), loan)?;
        let runs = self.runs(sizes)?;
        let tower = &self.tower;
        // (an error of a thread crosses to this one as its text)
        let ready = |run: &std::ops::Range<usize>| run.clone().map(|i| Ready::new(tower, &patches(i)).map_err(|e| e.to_string())).collect::<std::result::Result<Vec<_>, _>>();
        ahead(&runs, ready, |run, held| {
            // A cancelled front leaves rows unfinished: they must not be used.
            if stop() {
                return Ok(false);
            }
            for (set, rows) in self.encode(session, &held?)?.into_iter().enumerate() {
                take(session, set, run.clone(), rows)?;
            }
            Ok(true)
        })
    }

    /// Release the programs, before the session closes.
    pub(crate) fn release(self, session: &mut DagSession) {
        let sizes = self.sizes.into_iter().flat_map(|s| [s.start].into_iter().chain(s.layer).chain(s.adapter));
        for program in self.fetch.into_iter().chain(self.fetch_set).chain(sizes) {
            let _ = session.release(program);
        }
    }

    /// Run the layers on up to [`Tower::slots`] patches of one or more images. Returns every
    /// image's `[n, width]` BF16 rows behind the last norm, or behind the last layer of a tower
    /// that has none, in the order they came in; then the same of every tap.
    // TODO(rusty-bends-overhaul): every layer runs once, in order, and a tap's rows are read behind
    // its layer and in front of the next.
    fn encode(&self, session: &mut DagSession, images: &[Ready]) -> Result<Vec<Vec<Vec<u16>>>> {
        let places = self.enter(session, images)?;
        let (mut out, mut from) = (vec![vec![]], 0);
        for &tap in &self.tower.taps {
            self.layers(session, used(&places), from..tap + 1)?;
            from = tap + 1;
            out.push(self.leave(session, &places, true)?);
        }
        self.layers(session, used(&places), from..self.tower.layers())?;
        out[0] = self.leave(session, &places, false)?;
        Ok(out)
    }

    /// Uploads what the first layer reads. Returns the images' slots.
    // TODO(rusty-bends-overhaul): image i's rows occupy its own slots ([`places`]) and its ranges name
    // only those.
    fn enter(&self, session: &mut DagSession, images: &[Ready]) -> Result<Vec<std::ops::Range<usize>>> {
        let places = places(&images.iter().map(Ready::len).collect::<Vec<_>>());
        let size = self.size(used(&places))?;
        let (t, layout) = (&size.tower, &size.layout);
        let (mut whole, mut windows) = (Ranges::new(t.slots), Ranges::new(t.slots));
        for (p, place) in images.iter().zip(&places) {
            whole.skip_to(place.start);
            windows.skip_to(place.start);
            whole.push(place.len());
            p.windows.iter().for_each(|&len| windows.push(len));
        }
        let whole = whole.bytes(t.slots)?;
        let windows = windows.bytes(t.slots)?;
        for (p, place) in images.iter().zip(&places) {
            let (at, n) = (place.start as u32, place.len() as u32);
            self.put(session, rows_of(layout.input, t.width, 4, at, n)?, &p.input)?;
            self.put(session, rows_of(layout.turn, LANES, 4, at, n)?, &p.turn)?;
        }
        // What a step left in the other rows of a borrowed workspace would reach the pictures: a weight of
        // zero times a value that is not finite is none.
        if self.lent(layout.input) {
            for gap in gaps(&places, t.slots as usize) {
                let to = rows_of(layout.input, t.width, 4, gap.start as u32, gap.len() as u32)?;
                self.put(session, to, &vec![0u8; to.bytes() as usize])?;
            }
        }
        self.put(session, layout.whole, &whole)?;
        self.put(session, layout.windows, &windows)?;
        Ok(places)
    }

    /// Runs the layers of `range` on the first `used` slots, which [`Self::enter`] uploaded.
    fn layers(&self, session: &mut DagSession, used: usize, range: std::ops::Range<usize>) -> Result<()> {
        let size = self.size(used)?;
        let start = (range.start == 0).then_some(&size.start);
        let layers = self.fetch[range].iter().flat_map(|fetch| std::iter::once(fetch).chain(&size.layer));
        let programs: Vec<&PreparedDag> = start.into_iter().chain(layers).collect();
        // Row loops do without a wait on the host after every window of a program.
        run_marked(session, &programs, true, "vision layers")
    }

    /// The rows behind the last layer, for the images in `places`. `raw`: the residual stream
    /// behind the layer that ran last, without a norm.
    fn leave(&self, session: &mut DagSession, places: &[std::ops::Range<usize>], raw: bool) -> Result<Vec<Vec<u16>>> {
        let size = self.size(used(places))?;
        let (t, layout, used) = (&size.tower, &size.layout, u32::try_from(used(places))?);
        let width = t.width as usize;
        let parts = |each: usize| -> Vec<_> { places.iter().map(|p| p.start * width * each..p.end * width * each).collect() };
        if matches!(t.form, Form::PreNorm | Form::PreRmsSwiGlu) && !raw && t.last_norm {
            return self.read(session, rows_of(layout.h, t.width, 2, 0, used)?, &parts(1), u16::from_le_bytes);
        }
        let all = self.read(session, rows_of(layout.stream, t.width, 4, 0, used)?, &parts(2), u16::from_le_bytes)?;
        Ok(all.iter().map(|raw| rows::from_lanes(raw, width)).collect())
    }

    /// Run the adapter with set `set` of its weights on the merged rows `[tokens, inputs]` (BF16) of the
    /// images of a run. Returns each one's `[tokens, outputs]` without the last projection's bias.
    // TODO(rusty-bends-overhaul): image i's rows come from its own merged rows alone.
    fn adapt(&self, session: &mut DagSession, set: usize, merged: &[Vec<u16>], tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        let (&[inputs, ..], &[.., outputs]) = (self.tower.adapter.as_slice(), self.tower.adapter.as_slice()) else {
            return Err("this vision tower has no adapter".into());
        };
        let n = tokens.iter().sum::<usize>();
        // (rows for tokens: what leads an image takes part in no token)
        let size = self.size(n * self.tower.merge as usize)?;
        let (t, layout) = (&size.tower, &size.layout);
        let to = layout.merged.ok_or("this vision tower has no adapter")?;
        if n == 0 || n > t.tokens() as usize || !merged.iter().map(Vec::len).eq(tokens.iter().map(|n| n * inputs as usize)) {
            return Err("merged patches do not match the vision adapter".into());
        }
        self.put(session, to, &rows::bytes(merged))?;
        run_drained(session, &self.fetch_set.get(set).into_iter().chain(&size.adapter).collect::<Vec<_>>())?;
        let last = t.adapter.len() - 2;
        let mut end = 0;
        let mut part = |n: &usize| {
            let at = end;
            end += n * outputs as usize;
            at..end
        };
        let parts: Vec<_> = tokens.iter().map(&mut part).collect();
        self.read(session, rows_of(layout.adapter[last].out, outputs, 4, 0, n as u32)?, &parts, f32::from_le_bytes)
    }

    /// Times every phase of one single-image encode (unstreamed per-part breakdown plus normal
    /// streamed end-to-end time) for performance analysis.
    #[cfg(test)]
    pub(crate) fn profile_one(
        &self,
        session: &mut DagSession,
        patches: &Patches,
        merge: impl Fn(&[u16]) -> Vec<u16>,
    ) -> Result<EncodeProfile> {
        use std::time::Instant;
        let n = patches.windows.iter().sum::<usize>();
        let size = self.size(n)?;
        let slots = size.tower.slots;

        let t_enter = Instant::now();
        let ready = [Ready::new(&self.tower, patches)?];
        let places = self.enter(session, &ready)?;
        let enter_ms = t_enter.elapsed().as_secs_f64() * 1e3;

        // First measure normal streamed layer pass (exact production path).
        let t_stream = Instant::now();
        self.layers(session, used(&places), 0..self.tower.layers())?;
        let layers_streamed_ms = t_stream.elapsed().as_secs_f64() * 1e3;

        // Then time each sub-program isolated across all layers (re-running from `enter`).
        let _ = self.enter(session, &ready)?;
        let t_s = Instant::now();
        run_drained(session, &[&size.start])?;
        let start_ms = t_s.elapsed().as_secs_f64() * 1e3;
        let (mut fetch_ms, mut proj_ms, mut attn_ms, mut finish_ms) = (0.0, 0.0, 0.0, 0.0);
        for fetch in &self.fetch {
            let t0 = Instant::now();
            run_drained(session, &[fetch])?;
            fetch_ms += t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            run_drained(session, &[&size.layer[0]])?;
            proj_ms += t1.elapsed().as_secs_f64() * 1e3;

            let t2 = Instant::now();
            run_drained(session, &[&size.layer[1]])?;
            attn_ms += t2.elapsed().as_secs_f64() * 1e3;

            let t3 = Instant::now();
            run_drained(session, &[&size.layer[2]])?;
            finish_ms += t3.elapsed().as_secs_f64() * 1e3;
        }

        let t_leave = Instant::now();
        let rows = self.leave(session, &places, false)?;
        let leave_ms = t_leave.elapsed().as_secs_f64() * 1e3;

        let t_merge = Instant::now();
        let merged = [merge(&rows[0])];
        let merge_ms = t_merge.elapsed().as_secs_f64() * 1e3;

        let t_adapt = Instant::now();
        let _ = self.adapt(session, 0, &merged, &[n / self.tower.merge as usize])?;
        let adapt_ms = t_adapt.elapsed().as_secs_f64() * 1e3;

        Ok(EncodeProfile {
            patches: n,
            slots,
            enter_ms,
            layers_streamed_ms,
            start_ms,
            fetch_ms,
            proj_ms,
            attn_ms,
            finish_ms,
            leave_ms,
            merge_ms,
            adapt_ms,
        })
    }
}

/// Per-phase millisecond breakdown of one vision run (`DirectVit::profile_one`).
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct EncodeProfile {
    pub(crate) patches: usize,
    pub(crate) slots: u32,
    pub(crate) enter_ms: f64,
    pub(crate) layers_streamed_ms: f64,
    pub(crate) start_ms: f64,
    pub(crate) fetch_ms: f64,
    pub(crate) proj_ms: f64,
    pub(crate) attn_ms: f64,
    pub(crate) finish_ms: f64,
    pub(crate) leave_ms: f64,
    pub(crate) merge_ms: f64,
    pub(crate) adapt_ms: f64,
}

/// Gives `run` every item of `items` in order, with what `make` makes of it. While `run` has one, a thread
/// of its own makes the next. Returns whether no `run` returned `false`, which ends it.
// TODO(rusty-bends-overhaul): `run` gets each item once, in order, with the product of that item.
fn ahead<I: Sync, M: Send>(items: &[I], make: impl Fn(&I) -> M + Sync, mut run: impl FnMut(&I, M) -> Result<bool>) -> Result<bool> {
    let make = &make;
    std::thread::scope(|s| {
        let mut made = items.first().map(make);
        for (i, item) in items.iter().enumerate() {
            let next = items.get(i + 1).map(|next| s.spawn(move || make(next)));
            let of = made.take().ok_or("a vision run without its rows")?;
            if !run(item, of)? {
                return Ok(false);
            }
            made = next.map(|next| next.join().map_err(|_| "preparing the rows of a vision run failed")).transpose()?;
        }
        Ok(true)
    })
}

/// The runs for images of `sizes` patches, on programs for `slots` patches, the smallest first. A run's
/// time goes with its programs' slots (27 layers take 29 ms with 1,024 and 120 ms with 4,096), so these
/// are the runs with the fewest slots in all, short ones among equals. Images share one of at most
/// `shared` slots.
// TODO(rusty-bends-overhaul): the runs cover every image once, in order, and each fits its programs. An
// image that fits `shared` slots never runs on programs for more, which cut the attention in another way.
fn runs(sizes: &[usize], slots: &[usize], shared: usize) -> Result<Vec<std::ops::Range<usize>>> {
    let largest = slots.last().copied().unwrap_or(0);
    if let Some(n) = sizes.iter().find(|n| !(1..=largest).contains(*n)) {
        return Err(format!("an image of {n} patches does not fit a vision run of {largest}").into());
    }
    let time = |n: usize| n * (n + (1 << 16));
    // the least time for the images up to each, and where the last run of it starts
    let mut least = vec![(0, 0)];
    for end in 1..=sizes.len() {
        let mut best = (usize::MAX, 0);
        for start in (0..end).rev() {
            let used = used(&places(&sizes[start..end]));
            let Some(&n) = slots.iter().find(|&&n| used <= n).filter(|&&n| n <= shared || end - start == 1) else { break };
            best = best.min((least[start].0 + time(n), usize::MAX - start));
        }
        least.push((best.0, usize::MAX - best.1));
    }
    let mut out = Vec::new();
    let mut end = sizes.len();
    while end > 0 {
        let start = least[end].1;
        out.push(start..end);
        end = start;
    }
    out.reverse();
    Ok(out)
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
    residual(b, g, t, 0, l.input, l.zero_bias, l.zero_bias, &l.first_norm, [l.stream, l.h], Clip(l.first_bounds, PAIR_DOWN))
}

/// The end of a sublayer: its output `y` joins the residual stream `x`, and the normed rows the next
/// one reads. `beside` is the bias of `y` or the weight of its norm. `clip` names the bounds of both.
/// `parts`: the rows of each half of `y`, or 0 where one row stands for all.
#[allow(clippy::too_many_arguments)]
fn residual(
    b: &Bind<'_, '_>,
    g: &mut Graph,
    t: &Tower,
    parts: u32,
    x: Span,
    y: Span,
    beside: Span,
    norm: &[Span],
    [xo, h]: [Span; 2],
    clip: Clip,
) -> Result<()> {
    let (c, n) = (t.width, t.slots);
    let (rows, halves, row) = ([c, n], [c, 2 * n], [c]);
    let mut views: Vec<(Span, &[u32])> = vec![(x, &rows), (y, if parts == 0 { &row } else { &halves })];
    if t.form != Form::PreRmsSwiGlu {
        views.push((beside, &row));
    }
    views.extend(norm.iter().map(|&s| (s, &row[..])));
    views.extend(clip.views());
    let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
    views.extend([(xo, &rows[..]), (h, &halves[..])]);
    let op = b.launch(RESIDUAL, &views, &clip.scalars(&[t.eps.to_bits(), parts]), rows_space(n))?;
    g.push(op, &reads, &[xo, h]);
    Ok(())
}

/// The activation behind a dense step, on `n` rows, or on the sums of the two halves of `2 n`.
fn gelu(
    b: &Bind<'_, '_>,
    g: &mut Graph,
    tanh: bool,
    [f, n]: [u32; 2],
    halves: bool,
    [y, bias, out]: [Span; 3],
) -> Result<()> {
    let all = if halves { 2 * n } else { n };
    let op = b.launch(GELU,
        &[(y, &[f, all]), (bias, &[f]), (out, &[f, all])],
        &[if halves { n } else { 0 }, u32::from(tanh)],
        space([f / LANES, n], [f / LANES, n.div_ceil(CORES)]),
    )?;
    g.push(op, &[y, bias], &[out]);
    Ok(())
}

/// The live layer's attention over every slot.
fn attention(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    let mut unit = 0;
    for h in 0..t.heads {
        let of = |s: Span, lanes: u32, el: u64| rows_of(s, lanes, el, h * t.slots, t.slots);
        attend(b, g, t, l, [of(l.heads[0], PAIR_LANES, 2)?, of(l.heads[1], PAIR_LANES, 2)?, of(l.heads[2], LANES, 2)?, of(l.mixed, LANES, 4)?], &mut unit)?;
    }
    Ok(())
}

/// Queries, keys and values of the live layer from its normed rows.
fn project_rows(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    let r: &Rows = &l.rows;
    let (n, wide) = (r.n, t.heads * LANES);
    let elements = t.head_dim as f32;
    for (j, (weight, beside)) in l.live.qkv.iter().enumerate() {
        project(g, [2 * n, t.width, wide], r.h, *weight, r.flat[j])?;
        let turn = if j == 2 { r.no_turn } else { r.turn };
        // (the softmax keeps the keys of 128 rows in the lane order of its weights, and so do the values)
        let part = j as u32;
        let (width, scalars) = match t.form {
            Form::PreNorm | Form::PreRmsSwiGlu => (wide, vec![if j == 0 { elements.sqrt().recip() } else { 1f32 }.to_bits(), part]),
            Form::Sandwich => (LANES, vec![elements.recip().to_bits(), t.eps.to_bits(), part]),
        };
        let clip = Clip(l.live.bounds, part);
        let (flat, own, turns, split) = ([wide, 2 * n], [width], [LANES, n], [if j == 2 { LANES } else { PAIR_LANES }, n, t.heads]);
        let mut views: Vec<(Span, &[u32])> = vec![(r.flat[j], &flat), (*beside, &own), (turn, &turns)];
        views.extend(clip.views());
        let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
        views.push((r.heads[j], &split));
        let op = b.launch(HEADS, &views, &clip.scalars(&scalars), rows_space(n))?;
        g.push(op, &reads, &[r.heads[j]]);
    }
    Ok(())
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
        let (q, out) = (rows_of(q, PAIR_LANES, 2, at, rows)?, rows_of(out, LANES, 4, at, rows)?);
        let range = rows_of(l.ranges, 2, 4, at, rows)?;
        score(g, t, rows, q, keys, scores)?;
        let op = b.launch(SOFTMAX, &[(scores, &[n, rows]), (range, &[2, rows]), (weights, &[n, rows])], &[], rows_space(rows))?;
        g.push(op, &[scores, range], &[weights]);
        weigh(g, t, rows, weights, values, out)?;
    }
    Ok(())
}

/// `scores [rows, n] = q [rows, PAIR_LANES] x keys` in f32: one loop, or panels where a head has more
/// keys than a loop takes.
fn score(g: &mut Graph, t: &Tower, rows: u32, q: Span, keys: Span, scores: Span) -> Result<()> {
    if !t.whole_heads() {
        return project(g, [rows, PAIR_LANES, t.slots], q, keys, scores);
    }
    for op in direct_dense::f32_rows(rows, PAIR_LANES, t.slots, BLayout::Nk, [q, keys, scores])? {
        g.push(op, &[q, keys], &[scores]);
    }
    Ok(())
}

/// `out [rows, LANES] = weights [rows, n] x values [n, LANES]` over the `n` slots, in f32: one loop,
/// or 512 rows a tile where a head has more keys than a loop takes. A tile sums over every key.
fn weigh(g: &mut Graph, t: &Tower, rows: u32, weights: Span, values: Span, out: Span) -> Result<()> {
    let n = t.slots;
    let to = Fp32Matrix::new(out.address(), out.bytes(), LANES);
    let op = Fp32Gemm::new(rows, n, LANES, BLayout::Kn, bf(weights, n), bf(values, LANES), to)?;
    let op = if t.whole_heads() { op.with_split_loop(false) } else { op.with_split_rows() };
    g.push(Operation::Fp32(op.ok_or("no product for the vision tower's heads")?), &[weights, values], &[out]);
    Ok(())
}

/// The live layer behind its attention: from the residual stream to the next layer's, and to its
/// normed rows.
fn finish_rows(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout) -> Result<()> {
    let (w, r) = (&l.live, &l.rows);
    let (n, wide, inner) = (r.n, t.heads * LANES, t.inner());
    let clip = |pair| Clip(w.bounds, pair);
    let (split, flat) = ([LANES, n, t.heads], [wide, 2 * n]);
    let mut views: Vec<(Span, &[u32])> = vec![(r.mixed, &split)];
    views.extend(clip(PAIR_JOINED).views());
    let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
    views.push((r.joined, &flat));
    let op = b.launch(JOIN, &views, &clip(PAIR_JOINED).scalars(&[]), rows_space(n))?;
    g.push(op, &reads, &[r.joined]);
    project(g, [2 * n, wide, t.width], r.joined, w.out.0, r.attended)?;
    residual(b, g, t, n, r.stream[0], r.attended, w.out.1, &w.norm2, [r.stream[1], r.h2], clip(PAIR_ATTENDED))?;
    project(g, [2 * n, t.width, inner], r.h2, w.up, r.up)?;
    match (w.act, r.gate) {
        (Activation::Bias(bias), _) => gelu(b, g, t.gelu_tanh, [inner, n], true, [r.up, bias, r.active])?,
        (Activation::Gate(weight), Some(gate)) => {
            project(g, [2 * n, t.width, inner], r.h2, weight, gate)?;
            let rows = [inner, 2 * n];
            let mut views: Vec<(Span, &[u32])> = vec![(gate, &rows), (r.up, &rows)];
            views.extend(clip(PAIR_GATE).views());
            let reads: Vec<Span> = views.iter().map(|v| v.0).collect();
            views.push((r.active, &rows));
            let op = b.launch(GELU, &views, &clip(PAIR_GATE).scalars(&[]), space([inner / LANES, n], [inner / LANES, n.div_ceil(CORES)]))?;
            g.push(op, &reads, &[r.active]);
        }
        (Activation::Gate(_), None) => return Err("a gated vision layer without its buffer".into()),
    }
    project(g, [2 * n, inner, t.width], r.active, w.down.0, r.down)?;
    // This rewrites the first stream: its reader ran before this node.
    residual(b, g, t, n, r.stream[1], r.down, w.down.1, &w.next, [r.stream[2], r.next_h], clip(PAIR_DOWN))
}

fn adapter(b: &Bind<'_, '_>, g: &mut Graph, t: &Tower, l: &Layout, merged: Span) -> Result<()> {
    let mut from = merged;
    let last_step = l.adapter.len().saturating_sub(1);
    let act_start = last_step.saturating_sub(t.activations);
    for (i, step) in l.adapter.iter().enumerate() {
        let [inputs, outputs] = t.adapter_step(i);
        project(g, [t.tokens(), inputs, outputs], from, step.weight, step.out)?;
        if t.form == Form::PreRmsSwiGlu {
            if i < last_step {
                let mode: u32 = if i < act_start {
                    0
                } else if t.adapter_tanh {
                    1
                } else {
                    2
                };
                let op = b.launch(
                    ADAPTER_ACT,
                    &[
                        (step.out, &[outputs, t.tokens()]),
                        (step.bias, &[outputs]),
                        (step.active, &[outputs, t.tokens()]),
                    ],
                    &[0, mode],
                    space([outputs / LANES, t.tokens()], [outputs / LANES, t.tokens().div_ceil(CORES)]),
                )?;
                g.push(op, &[step.out, step.bias], &[step.active]);
                from = step.active;
            } else {
                from = step.out;
            }
        } else if i < t.activations {
            gelu(b, g, t.adapter_tanh, [outputs, t.tokens()], false, [step.out, step.bias, step.active])?;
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

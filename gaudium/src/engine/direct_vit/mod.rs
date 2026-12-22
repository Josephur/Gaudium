//! The shared on-card vision encoder of the Direct engines.
//!
//! A family describes its tower as a [`Tower`] (widths, layer count, attention scope of each
//! layer, activation) and keeps what differs between families on the host: patch and position
//! embedding, the merge of neighbouring patches and the rows' final norm. The transformer
//! layers and the adapter behind the merge run on the card.
//!
//! One program over a fixed number of patch slots runs every layer: a copy brings each layer's
//! weights to where it reads them, because a program per layer would not fit the command memory. A run may hold several images:
//! every row attends to one contiguous key range (its image, or its window of the image), so
//! images in one run never see each other. The residual stream stays in f32, scores are f32.
mod kernels;
mod load;
mod plan;
pub(crate) mod qwen_vl;

pub(crate) use load::{AdapterWeights, LayerWeights, Norm, Projection};
pub(crate) use plan::Tower;

use crate::engine::direct_abi::{TableKernels, TableTexts};
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use kernels::{rows_space, space, CORES, GELU, HEADS, JOIN, KERNELS, LANES, RESIDUAL, SOFTMAX};
use plan::{Layout, SCORE_ROWS, SCORE_SLOTS};
use std::path::Path;

pub(crate) type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

/// Rows of one dense product of up to 2,048 outputs, and of the tallest panel for a reduction of
/// 4,096 inputs or more.
const PRODUCT_ROWS: u32 = 2048;
const PANEL_ROWS: u32 = 1024;
const PANEL_INPUTS: u32 = 4096;
/// Bytes of one copy operation.
const COPY_BYTES: u64 = 8 << 20;
/// Outputs of a panel come in steps of this many.
const PANEL_OUTPUTS: u32 = 512;

/// Whether a product of `k` inputs and `n` outputs runs as a panel, over a weight stored `[n, k]`.
/// Otherwise the weight is stored `[k, n]`.
fn is_panel(k: u32, n: u32) -> bool {
    k >= PANEL_INPUTS && n.is_multiple_of(PANEL_OUTPUTS)
}

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

/// The rows `at .. at + rows` of a dense matrix of `width` elements of `el` bytes a row.
fn rows_of(s: Span, width: u32, el: u64, at: u32, rows: u32) -> Result<Span> {
    let row = u64::from(width) * el;
    Ok(s.subspan(u64::from(at) * row, u64::from(rows) * row)?)
}

/// A program's operations with the edges their data needs. The score slots are written again
/// and again: a write waits for every earlier access to its bytes, a read for the last writes.
#[derive(Default)]
struct Graph {
    nodes: Vec<Node>,
    seen: Vec<(usize, Span, bool)>,
}

impl Graph {
    // TODO(rusty-bends-overhaul): two accesses to one byte of which one is a write are ordered
    // by a path of edges.
    fn push(&mut self, op: Operation, reads: &[Span], writes: &[Span]) {
        let id = self.nodes.len();
        let mut after: Vec<usize> = Vec::new();
        for &(node, span, wrote) in self.seen.iter().rev() {
            let hit = writes.iter().any(|w| w.overlaps(span))
                || wrote && reads.iter().any(|r| r.overlaps(span));
            if hit && !after.contains(&node) && !after.iter().any(|&a| self.reaches(a, node)) {
                after.push(node);
            }
        }
        self.nodes.push(Node { op, after });
        self.seen.extend(reads.iter().map(|&s| (id, s, false)));
        self.seen.extend(writes.iter().map(|&s| (id, s, true)));
    }

    /// Whether `to` is an ancestor of `from`.
    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut open = vec![from];
        while let Some(at) = open.pop() {
            if at == to {
                return true;
            }
            open.extend(self.nodes[at].after.iter().copied().filter(|&p| p >= to));
        }
        false
    }

    /// `c [m, n] = a [m, k] x w`, in as many products as the rows need. [`is_panel`] names the
    /// weight's layout.
    fn project(&mut self, [m, k, n]: [u32; 3], a: Span, w: Span, c: Span) -> Result<()> {
        let panel = is_panel(k, n);
        // One step of a program holds at most 127 tiles, of 64 rows by 256 outputs without a panel.
        let step = if panel { PANEL_ROWS } else { PRODUCT_ROWS / n.div_ceil(2048).next_power_of_two() };
        for at in (0..m).step_by(step as usize) {
            let rows = step.min(m - at);
            let (a, c) = (rows_of(a, k, 2, at, rows)?, rows_of(c, n, 2, at, rows)?);
            let op = if panel {
                let g = Gemm::bf16_panel_nk(rows, k, n, bf(a, k), bf(w, k), bf(c, n))?;
                g.with_panel_walk(512, n, false).unwrap_or(g)
            } else {
                Gemm::bf16(rows, k, n, bf(a, k), bf(w, n), bf(c, n))?
            };
            self.push(Operation::Gemm(op), &[a, w], &[c]);
        }
        Ok(())
    }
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

/// An encoder resident on the card.
pub(crate) struct DirectVit {
    tower: Tower,
    layout: Layout,
    buffer: ResidentBuffer,
    start: PreparedDag,
    /// Brings layer `i`'s weights and key ranges to the layer program.
    fetch: Vec<PreparedDag>,
    layer: PreparedDag,
    adapter: PreparedDag,
}

/// The kernel files, authenticated. They outlive the session's programs only while those are
/// prepared.
pub(crate) struct VitTexts(TableTexts);

impl VitTexts {
    pub(crate) fn load(dir: &Path) -> Result<Self> {
        TableTexts::load(&KERNELS, dir).map(Self)
    }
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

    /// Allocate the encoder and prepare its programs. The weights follow in [`Self::load`].
    pub(crate) fn open(session: &mut DagSession, texts: &VitTexts, tower: Tower) -> Result<Self> {
        let buffer = session.alloc_hbm_aligned(Self::hbm_bytes(&tower)?, 4096)?;
        let layout = Layout::build(buffer.span(), &tower)?;
        let kernels = texts.0.stage(session)?;
        let start = prepare(session, &[], |b, g| {
            // The first layer's norm of the rows as uploaded, copied into the residual stream.
            residual(b, g, &kernels, &tower, layout.input, layout.zero_rows, layout.zero_bias, layout.first_norm, [layout.stream[0], layout.h])
        })?;
        let mut fetch = Vec::with_capacity(tower.layers());
        for (from, &whole) in layout.layers.iter().zip(&tower.whole) {
            let mut nodes = copies(from.block, layout.live.block)?;
            nodes.extend(copies(if whole { layout.whole } else { layout.windows }, layout.ranges)?);
            fetch.push(session.prepare(|_| Ok(nodes))?);
        }
        let layer = prepare(session, &layout.slots(), |b, g| layer(b, g, &kernels, &tower, &layout))?;
        let adapter = prepare(session, &[], |b, g| adapter(b, g, &kernels, &tower, &layout))?;
        Ok(Self { tower, layout, buffer, start, fetch, layer, adapter })
    }

    fn put(&self, session: &mut DagSession, to: Span, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > to.bytes() {
            return Err("vision upload is larger than its buffer".into());
        }
        let offset = to.address() - self.buffer.address();
        for (i, part) in bytes.chunks(32 << 20).enumerate() {
            session.upload_range(self.buffer, offset + ((i as u64) << 25), part)?;
        }
        Ok(())
    }

    fn get(&self, session: &mut DagSession, from: Span) -> Result<Vec<u16>> {
        let raw = session.download_range(self.buffer, from.address() - self.buffer.address(), from.bytes())?;
        Ok(raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect())
    }

    fn put_norm(&self, session: &mut DagSession, to: [Span; 2], norm: &Norm) -> Result<()> {
        self.put(session, to[0], &load::lane_bytes(&norm.weight, self.tower.width)?)?;
        self.put(session, to[1], &load::lane_bytes(&norm.bias, self.tower.width)?)
    }

    /// Upload every weight. `layer` returns the checkpoint's layer `i`.
    pub(crate) fn load(
        &self,
        session: &mut DagSession,
        mut layer: impl FnMut(usize) -> std::result::Result<LayerWeights, String>,
        last_norm: &Norm,
        adapter: &[AdapterWeights],
    ) -> Result<()> {
        let t = &self.tower;
        let mut before = self.layout.first_norm;
        for (i, to) in self.layout.layers.iter().enumerate() {
            let w = layer(i)?;
            self.put_norm(session, before, &w.norm1)?;
            before = to.next;
            self.put_norm(session, to.norm2, &w.norm2)?;
            for ((span, bias), p) in to.qkv.iter().zip(&w.qkv) {
                self.put(session, *span, &load::to_heads(p, t)?)?;
                self.put(session, *bias, &load::head_bias(&p.bias, t)?)?;
            }
            self.put(session, to.out.0, &load::from_heads(&w.out, t)?)?;
            self.put(session, to.out.1, &load::lane_bytes(&w.out.bias, t.width)?)?;
            self.put(session, to.up.0, &load::stored(&w.up, t.width, t.inner())?)?;
            self.put(session, to.up.1, &load::lane_bytes(&w.up.bias, t.inner())?)?;
            self.put(session, to.down.0, &load::stored(&w.down, t.inner(), t.width)?)?;
            self.put(session, to.down.1, &load::lane_bytes(&w.down.bias, t.width)?)?;
        }
        self.put_norm(session, before, last_norm)?;
        if adapter.len() + 1 != t.adapter.len() {
            return Err("vision adapter does not match its description".into());
        }
        for (i, w) in adapter.iter().enumerate() {
            let [k, n] = t.adapter_step(i);
            self.put(session, self.layout.adapter[i].weight, &load::stored(&w.projection, k, n)?)?;
            self.put(session, self.layout.adapter[i].bias, &load::lane_bytes(&w.projection.bias, n)?)?;
        }
        for zero in [self.layout.zero_rows, self.layout.zero_bias, self.layout.input, self.layout.merged] {
            self.put(session, zero, &vec![0u8; zero.bytes() as usize])?;
        }
        // Values are not rotated: cosine 1, sine 0.
        let mut one = vec![1f32; LANES as usize / 2];
        one.resize(LANES as usize, 0.0);
        let row: Vec<u8> = one.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(session, self.layout.no_turn, &row.repeat(t.slots as usize))?;
        self.put(session, self.layout.turn, &row.repeat(t.slots as usize))
    }

    /// Whether one run holds an image of `patches`.
    pub(crate) fn fits(&self, patches: usize) -> bool {
        (1..=self.tower.slots as usize).contains(&patches)
    }

    /// Encode images of `sizes` patches in as few runs as they need. `patches` gives an image's
    /// rows, `merge` turns the last layer's into the adapter's input. Returns every image's adapter
    /// rows, or `None` when `stop` asked to end before a run.
    pub(crate) fn run(
        &self,
        session: &mut DagSession,
        sizes: &[usize],
        mut patches: impl FnMut(usize) -> Patches,
        merge: impl Fn(usize, &[u16]) -> Vec<u16>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<Vec<u16>>>> {
        let outputs = self.tower.adapter[self.tower.adapter.len() - 1] as usize;
        let mut done = Vec::with_capacity(sizes.len());
        for run in runs(sizes, self.tower.slots as usize)? {
            let held: Vec<Patches> = run.clone().map(&mut patches).collect();
            // A cancelled front leaves rows unfinished: they must not be used.
            if stop() {
                return Ok(None);
            }
            let rows = self.encode(session, &held)?;
            let merged: Vec<u16> = run.clone().zip(&rows).flat_map(|(i, rows)| merge(i, rows)).collect();
            let out = self.adapt(session, &merged)?;
            let mut at = 0;
            for i in run {
                let len = sizes[i] / self.tower.merge as usize * outputs;
                done.push(out.get(at..at + len).ok_or("vision run returned too few rows")?.to_vec());
                at += len;
            }
        }
        Ok(Some(done))
    }

    /// Release the programs, before the session closes.
    pub(crate) fn release(self, session: &mut DagSession) {
        for program in self.fetch.into_iter().chain([self.start, self.layer, self.adapter]) {
            let _ = session.release(program);
        }
    }

    /// Run the layers on up to [`Tower::slots`] patches of one or more images. Returns every
    /// image's `[n, width]` BF16 rows behind the last norm, in the order they came in.
    // TODO(rusty-bends-overhaul): image i's rows occupy the slots behind those of images 0..i
    // and its ranges name only those slots.
    fn encode(&self, session: &mut DagSession, images: &[Patches]) -> Result<Vec<Vec<u16>>> {
        let t = &self.tower;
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
        let total: usize = counts.iter().sum();
        let whole = whole.bytes(t.slots)?;
        let windows = windows.bytes(t.slots)?;
        let mut rows = Vec::with_capacity(total * width * 4);
        let mut turn = Vec::with_capacity(total * LANES as usize * 4);
        for p in images {
            for (row, (cos, sin)) in p.rows.chunks_exact(width).zip(p.cos.chunks_exact(pairs).zip(p.sin.chunks_exact(pairs))) {
                load::push_lanes(&mut rows, row);
                for (v, rest) in [(cos, 1f32), (sin, 0f32)] {
                    let padded = v.iter().copied().chain(std::iter::repeat(rest)).take(LANES as usize / 2);
                    turn.extend(padded.flat_map(|x| x.to_le_bytes()));
                }
            }
        }
        self.put(session, self.layout.input, &rows)?;
        self.put(session, self.layout.turn, &turn)?;
        self.put(session, self.layout.whole, &whole)?;
        self.put(session, self.layout.windows, &windows)?;
        let layers = self.fetch.iter().flat_map(|fetch| [fetch, &self.layer]);
        let programs: Vec<&PreparedDag> = std::iter::once(&self.start).chain(layers).collect();
        session.run_sequence(&programs)?;
        let out = self.get(session, rows_of(self.layout.h, t.width, 2, 0, u32::try_from(total)?)?)?;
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

    /// Run the adapter on up to a run's merged rows `[n, inputs]` (BF16). Returns `[n, outputs]`
    /// without the last projection's bias.
    fn adapt(&self, session: &mut DagSession, merged: &[u16]) -> Result<Vec<u16>> {
        let t = &self.tower;
        let inputs = t.adapter[0] as usize;
        let n = merged.len() / inputs;
        if n == 0 || merged.len() != n * inputs || n > t.tokens() as usize {
            return Err("merged patches do not match the vision adapter".into());
        }
        let bytes: Vec<u8> = merged.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(session, self.layout.merged, &bytes)?;
        session.run(&self.adapter)?;
        let last = t.adapter.len() - 2;
        self.get(session, rows_of(self.layout.adapter[last].out, t.adapter[last + 1], 2, 0, n as u32)?)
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

/// The operations that copy `from` to `to`.
// TODO(rusty-bends-overhaul): the pieces cover `from` exactly once, at the same offsets in `to`.
fn copies(from: Span, to: Span) -> Result<Vec<Node>> {
    if from.bytes() != to.bytes() {
        return Err("vision copy between buffers of different size".into());
    }
    (0..from.bytes())
        .step_by(COPY_BYTES as usize)
        .map(|at| {
            let len = COPY_BYTES.min(from.bytes() - at);
            let op = EdmaTransfer::linear(from.subspan(at, len)?, to.subspan(at, len)?, u32::try_from(len)?, Element::Bf16)?;
            Ok(Node { op: Operation::Edma(op), after: vec![] })
        })
        .collect()
}

fn prepare(
    session: &mut DagSession,
    reuse: &[Span],
    build: impl FnOnce(&DagBinder<'_>, &mut Graph) -> Result<()>,
) -> Result<PreparedDag> {
    Ok(session.prepare_tiled_windows_reusing(reuse, |b| {
        let mut g = Graph::default();
        build(b, &mut g).map_err(|e| e.to_string())?;
        b.with_tiled_reuse(g.nodes, reuse)
    })?)
}

#[allow(clippy::too_many_arguments)]
fn residual(
    b: &DagBinder<'_>,
    g: &mut Graph,
    k: &TableKernels<'_>,
    t: &Tower,
    x: Span,
    y: Span,
    bias: Span,
    norm: [Span; 2],
    [xo, h]: [Span; 2],
) -> Result<()> {
    let (c, n) = (t.width, t.slots);
    let op = k.launch(
        b,
        RESIDUAL,
        &[(x, &[c, n]), (y, &[c, n]), (bias, &[c]), (norm[0], &[c]), (norm[1], &[c]), (xo, &[c, n]), (h, &[c, n])],
        &[t.eps.to_bits()],
        rows_space(n),
    )?;
    g.push(Operation::Tpc(op), &[x, y, bias, norm[0], norm[1]], &[xo, h]);
    Ok(())
}

fn gelu(
    b: &DagBinder<'_>,
    g: &mut Graph,
    k: &TableKernels<'_>,
    tanh: bool,
    [f, n]: [u32; 2],
    [y, bias, out]: [Span; 3],
) -> Result<()> {
    let op = k.launch(
        b,
        GELU,
        &[(y, &[f, n]), (bias, &[f]), (out, &[f, n])],
        &[u32::from(tanh)],
        space([f / LANES, n], [f / LANES, n.div_ceil(CORES)]),
    )?;
    g.push(Operation::Tpc(op), &[y, bias], &[out]);
    Ok(())
}

/// The layer whose weights are live: from the normed rows `h` and the residual stream to the
/// next layer's.
fn layer(b: &DagBinder<'_>, g: &mut Graph, k: &TableKernels<'_>, t: &Tower, l: &Layout) -> Result<()> {
    let w = &l.live;
    let (n, wide) = (t.slots, t.heads * LANES);
    let scale = (t.head_dim as f32).sqrt().recip();
    for (j, (weight, bias)) in w.qkv.iter().enumerate() {
        g.project([n, t.width, wide], l.h, *weight, l.flat[j])?;
        let turn = if j == 2 { l.no_turn } else { l.turn };
        let by = if j == 0 { scale } else { 1f32 };
        let op = k.launch(
            b,
            HEADS,
            &[(l.flat[j], &[wide, n]), (*bias, &[wide]), (turn, &[LANES, n]), (l.heads[j], &[LANES, n, t.heads])],
            &[by.to_bits(), u32::from(j == 2)],
            rows_space(n),
        )?;
        g.push(Operation::Tpc(op), &[l.flat[j], *bias, turn], &[l.heads[j]]);
    }
    let mut unit = 0;
    for h in 0..t.heads {
        let head = |s: Span| rows_of(s, LANES, 2, h * n, n);
        let (q, keys, values, out) = (head(l.heads[0])?, head(l.heads[1])?, head(l.heads[2])?, head(l.mixed)?);
        for at in (0..n).step_by(SCORE_ROWS as usize) {
            let rows = SCORE_ROWS.min(n - at);
            let slot = unit % SCORE_SLOTS;
            unit += 1;
            let scores = rows_of(l.scores[slot], n, 4, 0, rows)?;
            let weights = rows_of(l.weights[slot], n, 2, 0, rows)?;
            let (q, out) = (rows_of(q, LANES, 2, at, rows)?, rows_of(out, LANES, 2, at, rows)?);
            let range = rows_of(l.ranges, 2, 4, at, rows)?;
            let to = Fp32Matrix::new(scores.address(), scores.bytes(), n);
            let op = Fp32Gemm::new(rows, LANES, n, BLayout::Nk, bf(q, LANES), bf(keys, LANES), to)?;
            g.push(Operation::Fp32(op), &[q, keys], &[scores]);
            let op = k.launch(b, SOFTMAX, &[(scores, &[n, rows]), (range, &[2, rows]), (weights, &[n, rows])], &[], rows_space(rows))?;
            g.push(Operation::Tpc(op), &[scores, range], &[weights]);
            let op = Gemm::bf16(rows, n, LANES, bf(weights, n), bf(values, LANES), bf(out, LANES))?;
            g.push(Operation::Gemm(op), &[weights, values], &[out]);
        }
    }
    let op = k.launch(b, JOIN, &[(l.mixed, &[LANES, n, t.heads]), (l.joined, &[wide, n])], &[], rows_space(n))?;
    g.push(Operation::Tpc(op), &[l.mixed], &[l.joined]);
    g.project([n, wide, t.width], l.joined, w.out.0, l.attended)?;
    residual(b, g, k, t, l.stream[0], l.attended, w.out.1, w.norm2, [l.stream[1], l.h2])?;
    let inner = t.inner();
    g.project([n, t.width, inner], l.h2, w.up.0, l.up)?;
    gelu(b, g, k, t.gelu_tanh, [inner, n], [l.up, w.up.1, l.active])?;
    g.project([n, inner, t.width], l.active, w.down.0, l.down)?;
    // `h` and the first stream are rewritten: every reader of them ran before this node.
    residual(b, g, k, t, l.stream[1], l.down, w.down.1, w.next, [l.stream[0], l.h])
}

fn adapter(b: &DagBinder<'_>, g: &mut Graph, k: &TableKernels<'_>, t: &Tower, l: &Layout) -> Result<()> {
    let mut from = l.merged;
    for (i, step) in l.adapter.iter().enumerate() {
        let [inputs, outputs] = t.adapter_step(i);
        g.project([t.tokens(), inputs, outputs], from, step.weight, step.out)?;
        if i < t.activations {
            gelu(b, g, k, t.adapter_tanh, [outputs, t.tokens()], [step.out, step.bias, step.active])?;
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

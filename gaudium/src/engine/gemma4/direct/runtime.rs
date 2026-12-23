//! A Gemma 4 load on Direct-SCAL: the session, the weights in their padded layout, the prepared
//! programs, and the passes a request runs (prompt tiles, decode steps, the readout).
//!
//! The session belongs to the thread that opened it. Every exit path drains it through
//! [`Resident::close`].
use super::kernels::{Bind, Kernels, KERNELS};
use super::plan::{self, Acts, Layout, Mat, CHUNK, STEP_ROWS, TILE};
use super::reuse::Kept;
use super::program::{chunk_blocks, groups, units, width_for, widths, Emit, Prog, Unit, RUN};
use crate::engine::direct_abi::TableTexts;
use crate::engine::direct_load::{load_h6, upload_chunked, zero_spans, ZERO_TILE};
use crate::engine::gemma4::G4Dims;
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::engine::mem_report::MemReport;
use crate::engine::qwen4::direct::device::Lease;
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::live_report::LiveReporter;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use std::path::Path;
use std::time::Instant;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Host staging for a padded matrix (whole padded rows per copy).
const STAGE: usize = 64 << 20;
/// Layers the checkpoint is read ahead of the upload.
const READ_AHEAD: usize = 3;

/// The memory report of a layout: the categories the ledger and the dashboard show, then the
/// session's own reserve. Beside the layout: `kept`, what the load keeps of earlier prompts, and
/// `taps` bytes of the step taps' readers.
// TODO(rusty-bends-overhaul): the report's total is the page-rounded layout, the kept prompts and
// the session reserve, the bytes the load allocates.
pub(crate) fn report(l: &Layout, kept: &Kept, taps: u64) -> std::result::Result<(MemReport, u64), String> {
    use crate::verified::HbmCat::*;
    let b = l.bytes;
    let mut r = MemReport::new();
    r.add(CatWeights, "target weights", "padded BF16 matrices and norms", b.weights);
    r.add(CatWeights, "RoPE tables", "global and sliding", b.rope);
    r.add(CatKv, "target KV", "global caches", b.kv_global);
    r.add(CatKv, "target KV", "sliding rings", b.kv_ring);
    if kept.slots > 0 {
        r.add(CatKv, "kv-prefix", "sliding rings at kept prompt positions", kept.slots_bytes);
    }
    if kept.park.is_some() {
        r.add(CatKv, "kv-park", "prompts parked beside the held one (--prefix-park-gb)", kept.park_bytes());
    }
    if taps > 0 {
        r.add(CatScratch, "nic-taps", "radar and probe readers", taps);
    }
    r.add(CatScratch, "step workspace", "activations", b.acts);
    r.add(CatScratch, "step workspace", "global attention", b.attn);
    r.add(CatScratch, "step workspace", "ids and readout", b.io);
    crate::engine::direct_owner::stock_report(r, l.total().next_multiple_of(4096) + kept.bytes() + taps)
}

/// The memory plan of a load of `ctx` positions that keeps no earlier prompt, refused with its numbers when it does not fit
/// `card` bytes.
pub(crate) fn plan_for(d: &G4Dims, ctx: u32, card: Option<u64>) -> std::result::Result<(Layout, MemReport, u64), String> {
    let l = Layout::plan(d, ctx)?;
    let (r, total) = report(&l, &Kept::default(), 0)?;
    if let Some(card) = card {
        plan::check_fit(&l, card)?;
    }
    Ok((l, r, total))
}

/// Every program of a load (`P`: a prepared program, or what the host check made of one).
struct Programs<P = PreparedDag> {
    /// The chunk counts a step has programs for, and by count the step's programs in order (the
    /// last one ends with the readout).
    widths: Vec<u32>,
    step: Vec<Vec<P>>,
    /// A prompt tile alone, by unit, on the first tile's buffers.
    tile: Vec<P>,
    /// Two tiles: `pairs[i]` runs unit `i + 1` of the first beside unit `i` of the second. The
    /// first tile's unit 0 runs before them and `last`, the second tile's last unit, after.
    pairs: Vec<P>,
    last: P,
    /// What runs between a global layer's two units, for either tile.
    between: [Between<P>; 2],
    /// The readout of a tile's row, for either tile.
    readout: [P; 2],
}

/// A tile's programs between the front and the tail of a global layer.
struct Between<P> {
    /// By global layer, then by block of [`RUN`] chunks from chunk 1, the block's first one, two,
    /// and so on chunks.
    runs: Vec<Vec<Vec<P>>>,
    /// By chunk count, the merge of all chunks.
    merge: Vec<P>,
}

impl<P> Between<P> {
    /// The programs over `nch` chunks of global layer `g` (chunk 0 ran with the layer's front).
    fn seq(&self, g: usize, nch: usize) -> Result<Vec<&P>> {
        let missing = || format!("no programs for {nch} chunks of global layer {g}");
        let blocks = self.runs.get(g).ok_or_else(missing)?;
        let mut v = Vec::new();
        for (block, len) in chunk_blocks(nch as u32) {
            v.push(blocks.get(block).and_then(|x| x.get(len - 1)).ok_or_else(missing)?);
        }
        v.push(nch.checked_sub(1).and_then(|i| self.merge.get(i)).ok_or_else(missing)?);
        Ok(v)
    }

    fn all(self) -> impl Iterator<Item = P> {
        self.runs.into_iter().flatten().flatten().chain(self.merge)
    }
}

impl<P> Programs<P> {
    fn all(self) -> Vec<P> {
        let mut v: Vec<P> = self.step.into_iter().flatten().collect();
        v.extend(self.tile);
        v.extend(self.pairs);
        v.push(self.last);
        v.extend(self.between.into_iter().flat_map(Between::all));
        v.extend(self.readout);
        v
    }

    /// The programs of one tile, or of two consecutive ones, over the first `nch` chunks each.
    fn prompt(&self, units: &[Unit], nch: &[usize]) -> Result<Vec<&P>> {
        // The programs after unit `i` of tile `slot`, before its next unit.
        let after = |slot: usize, i: usize| -> Result<Vec<&P>> {
            match units[i] {
                Unit::Front { global, .. } => self.between[slot].seq(global, nch[slot]),
                _ => Ok(vec![]),
            }
        };
        let mut seq = Vec::new();
        match nch.len() {
            1 => {
                for (i, p) in self.tile.iter().enumerate() {
                    seq.push(p);
                    seq.extend(after(0, i)?);
                }
            }
            2 => {
                seq.push(self.tile.first().ok_or("a load without layers")?);
                seq.extend(after(0, 0)?);
                for (i, p) in self.pairs.iter().enumerate() {
                    seq.push(p);
                    seq.extend(after(0, i + 1)?);
                    seq.extend(after(1, i)?);
                }
                seq.push(&self.last);
            }
            n => return Err(format!("{n} prompt tiles at once").into()),
        }
        Ok(seq)
    }
}

fn prepare(s: &mut DagSession, e: &Emit<'_>, what: &str, f: impl FnOnce(&mut Prog, Bind<'_, '_>) -> Result<()>) -> Result<PreparedDag> {
    prepare_named(s, e, what, f, None)
}

/// [`prepare`], and the name of each operation into `labels` when given.
fn prepare_named(s: &mut DagSession, e: &Emit<'_>, what: &str, f: impl FnOnce(&mut Prog, Bind<'_, '_>) -> Result<()>, labels: Option<&mut Vec<String>>) -> Result<PreparedDag> {
    let reuse = e.reuse();
    s.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut p = Prog::default();
        f(&mut p, Bind::Card(b))?;
        if let Some(l) = labels {
            *l = p.labels();
        }
        p.finish(Bind::Card(b), &reuse, what)
    })
    .map_err(|err| format!("prepare {what}: {err}").into())
}

/// Makes one program from what emits its operations.
type Prep<'a, P> = dyn FnMut(&str, &mut dyn FnMut(&mut Prog, Bind<'_, '_>) -> Result<()>) -> Result<P> + 'a;

fn build_programs<P>(e: &Emit<'_>, phase: &dyn Fn(&str), prep: &mut Prep<'_, P>) -> Result<Programs<P>> {
    let l = e.l;
    let d = &l.d;
    let n = STEP_ROWS;
    let layers = groups(d);
    let widths = widths(l.chunks());
    phase("preparing Gemma 4 Direct step programs");
    let mut step = Vec::with_capacity(widths.len());
    for &nch in &widths {
        let mut v = Vec::with_capacity(layers.len());
        for g in &layers {
            v.push(prep(&format!("step layers {g:?} over {nch} chunks"), &mut |p, b| {
                if g.start == 0 {
                    e.embed(p, b, 0, &l.step[0], n)?;
                }
                for w in g.clone() {
                    let a = &l.step[w];
                    e.pre(p, b, w, a, n)?;
                    if d.is_global(w) {
                        e.chunks(p, b, w, a, n, 0, nch)?;
                        e.merge(p, b, a, n, nch)?;
                    } else {
                        e.ring(p, b, w, a, n)?;
                    }
                    e.post(p, b, w, a, l.step.get(w + 1).map_or(l.fin, |x| x.h), n)?;
                }
                if g.end == d.n_layers {
                    e.readout(p, b)?;
                }
                Ok(())
            })?);
        }
        step.push(v);
    }
    let chunks = l.chunks();
    phase("preparing Gemma 4 Direct prompt programs");
    let t = TILE;
    let [a0, a1] = &l.tile;
    let units = units(d);
    let mut tile = Vec::with_capacity(units.len());
    for &u in &units {
        tile.push(prep(&format!("tile {u:?}"), &mut |p, b| e.unit(p, b, u, a0))?);
    }
    let mut pairs = Vec::with_capacity(units.len());
    for w in units.windows(2) {
        pairs.push(prep(&format!("tiles {:?} and {:?}", w[1], w[0]), &mut |p, b| {
            e.unit(p, b, w[1], a0)?;
            p.beside();
            e.unit(p, b, w[0], a1)
        })?);
    }
    let end = *units.last().ok_or("a model without layers")?;
    let last = prep(&format!("second tile {end:?}"), &mut |p, b| e.unit(p, b, end, a1))?;
    let mut between = |a: &Acts| -> Result<Between<P>> {
        let mut runs = Vec::new();
        for g in (0..d.n_layers).filter(|&x| d.is_global(x)) {
            let mut blocks = Vec::new();
            for first in (1..chunks).step_by(RUN as usize) {
                let lens = 1..=RUN.min(chunks - first);
                blocks.push(lens.map(|len| prep(&format!("tile layer {g} chunks {first}+{len}"), &mut |p, b| e.chunk_run(p, b, g, a, t, first, len))).collect::<Result<Vec<_>>>()?);
            }
            runs.push(blocks);
        }
        let merge = (1..=chunks).map(|nch| prep(&format!("tile merge {nch}"), &mut |p, b| e.merge(p, b, a, t, nch))).collect::<Result<Vec<_>>>()?;
        Ok(Between { runs, merge })
    };
    let between = [between(a0)?, between(a1)?];
    let mut readout = |a: &Acts| {
        prep("readout", &mut |p, b| {
            e.select(p, b, a)?;
            e.readout(p, b)
        })
    };
    let readout = [readout(a0)?, readout(a1)?];
    Ok(Programs { widths, step, tile, pairs, last, between, readout })
}

/// Copies a checkpoint matrix `[n][k]` into its padded device matrix, zero beyond the source.
// TODO(rusty-bends-overhaul): every padded row holds the source row then zeros, the rows past
// the source are zero, and each copy stays inside the matrix's span.
fn put_mat(s: &mut DagSession, hbm: ResidentBuffer, base: u64, m: Mat, raw: &[u8]) -> Result<()> {
    let [n, k] = m.src.map(|x| x as usize);
    let (np, kp) = (m.n as usize, m.k as usize);
    if raw.len() != n * k * 2 || n > np || k > kp {
        return Err(format!("matrix of {} bytes for {n}x{k} into {np}x{kp}", raw.len()).into());
    }
    let dst = m.span.subspan(0, (np * kp * 2) as u64)?;
    if (n, k) == (np, kp) {
        return upload_chunked(s, hbm, base, dst, raw);
    }
    let row = kp * 2;
    let rows = (STAGE / row).max(1);
    let mut buf = vec![0u8; rows * row];
    let at = dst.address() - base;
    for r0 in (0..np).step_by(rows) {
        let rn = rows.min(np - r0);
        let out = &mut buf[..rn * row];
        padded_rows(out, raw, r0, n, k, kp);
        s.upload_range(hbm, at + (r0 * row) as u64, out)?;
    }
    Ok(())
}

/// Device rows `r0..` of a matrix padded to `kp` columns, filling `out` (whole rows): source
/// row `r` of `k` bf16 columns, then zeros; rows at or past `n` are zero.
fn padded_rows(out: &mut [u8], raw: &[u8], r0: usize, n: usize, k: usize, kp: usize) {
    let row = kp * 2;
    out.fill(0);
    for (i, dst) in out.chunks_mut(row).enumerate() {
        let r = r0 + i;
        if r < n {
            dst[..k * 2].copy_from_slice(&raw[r * k * 2..(r + 1) * k * 2]);
        }
    }
}

/// Copies `bytes` to the start of `span`.
fn put(s: &mut DagSession, hbm: ResidentBuffer, base: u64, span: Span, bytes: &[u8]) -> Result<()> {
    if bytes.len() as u64 > span.bytes() {
        return Err(format!("{} bytes into a {}-byte span", bytes.len(), span.bytes()).into());
    }
    upload_chunked(s, hbm, base, span.subspan(0, bytes.len() as u64)?, bytes)
}

/// A bf16 scalar repeated over `width` channels.
fn spread(scalar: &[u8], width: u32) -> Result<Vec<u8>> {
    let [lo, hi] = <[u8; 2]>::try_from(scalar).map_err(|_| "a scalar weight is not one bf16 value")?;
    Ok([lo, hi].repeat(width as usize))
}

fn load_weights(s: &mut DagSession, hbm: ResidentBuffer, l: &Layout, pk: &Gemma4Packer<'_>, live: &LiveReporter, lease: &Lease) -> Result<()> {
    let base = l.base;
    let w = |name: &str| pk.pack_weight(name).map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    // Matrices go through a padded host copy, page by page: a checkpoint that is not in the page
    // cache would be read at the pace of single faults. The next layers are read meanwhile.
    let ahead = |i: usize| {
        if i < l.layers.len() {
            for x in ["W_qg", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"] {
                pk.read_ahead(&format!("L{i}_{x}"));
            }
        }
    };
    pk.read_ahead("embed_table");
    (0..READ_AHEAD).for_each(ahead);
    put_mat(s, hbm, base, l.embed, &w("embed_table")?)?;
    put(s, hbm, base, l.embed_scale, &spread(&w("embed_scale")?, l.hp)?)?;
    put(s, hbm, base, l.w_final, &w("w_final")?)?;
    let n = l.layers.len();
    for (i, lw) in l.layers.iter().enumerate() {
        lease.verify()?;
        live.set_phase("loading", format!("uploading Gemma 4 Direct layer {} of {n}", i + 1));
        ahead(i + READ_AHEAD);
        let name = |x: &str| format!("L{i}_{x}");
        for (span, x) in [(lw.w_in, "w_in"), (lw.w_pa, "w_pa"), (lw.w_post, "w_post"), (lw.w_pf, "w_pf"), (lw.qn, "qn_w")] {
            put(s, hbm, base, span, &w(&name(x))?)?;
        }
        put(s, hbm, base, lw.ls, &spread(&w(&name("ls"))?, l.hp)?)?;
        if let Some(kn) = lw.kn {
            put(s, hbm, base, kn, &w(&name("kn_w"))?)?;
        }
        let mut mats = vec![(lw.q, "W_qg"), (lw.o, "W_o"), (lw.gate, "W_gate"), (lw.up, "W_up"), (lw.down, "W_down")];
        mats.extend(lw.k.map(|m| (m, "W_k")));
        mats.extend(lw.v.map(|m| (m, "W_v")));
        for (m, x) in mats {
            put_mat(s, hbm, base, m, &w(&name(x))?).map_err(|e| format!("{}: {e}", name(x)))?;
        }
    }
    live.set_phase("loading", "uploading Gemma 4 Direct RoPE tables");
    let ctx = l.ctx as usize;
    let (c, sn) = pk.global_rope_tables(ctx);
    put(s, hbm, base, l.rope_g.0, &c)?;
    put(s, hbm, base, l.rope_g.1, &sn)?;
    let (c, sn) = pk.sliding_rope_tables(ctx);
    put(s, hbm, base, l.rope_s.0, &c)?;
    put(s, hbm, base, l.rope_s.1, &sn)?;
    Ok(())
}

/// The first byte after the weights and tables: caches, workspace and I/O follow.
fn state_start(l: &Layout) -> Result<u64> {
    l.kv.iter().flatten().map(|kv| kv.k.address().min(kv.v.address())).min().ok_or_else(|| "a layout without caches".into())
}

/// A resident Gemma 4 load.
pub(crate) struct Resident {
    pub(super) session: DagSession,
    hbm: ResidentBuffer,
    pub(crate) layout: Layout,
    progs: Option<Programs>,
    taps: Option<Taps>,
    /// Command pages after preparation, and those left free.
    pub(crate) pages: (usize, usize),
}

/// How a load runs its step taps: the staged NIC profile it opens through, and the plan to bind.
pub(crate) struct Tapping<'a> {
    pub(super) profile: &'a Path,
    pub(super) plan: Option<DirectPlan>,
}

/// Timing of one prompt.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Prefill {
    pub(crate) tiles: u32,
    pub(crate) ms: f64,
}

impl Resident {
    /// Opens the session, uploads the weights and prepares every program. `live` reports the
    /// load; the caller already holds the card's grant. `beside`: HBM the caller takes from the
    /// session behind the layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(spec: &ModelSpec, d: &G4Dims, model_dir: &Path, kernels_dir: &Path, h6: &Path, ctx: u32, beside: u64, tapping: Option<Tapping<'_>>, live: &LiveReporter, lease: &Lease) -> Result<Self> {
        let h6_bytes = load_h6(h6)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;
        let texts = TableTexts::load(&KERNELS, kernels_dir)?;
        let store = SafetensorsStore::open(model_dir).map_err(|e| format!("open checkpoint: {e}"))?;
        let planned = Layout::plan(d, ctx)?;
        let arena = planned.total().next_multiple_of(4096);
        let config = crate::engine::direct_owner::stock_config(arena.checked_add(beside).ok_or("HBM size overflow")?)?;
        live.set_phase("loading", "opening Gemma 4 Direct");
        let arcs = VerifiedArcs::default();
        let mut session = match &tapping {
            Some(t) => stock::open(t.profile, config.hbm_bytes, &[stock::whole_arena()?], lease, &arcs)?,
            None => DagSession::open_stock_sram(config)?,
        };
        let opened = (|| -> Result<(ResidentBuffer, Layout, Programs, (usize, usize), Option<Taps>)> {
            lease.verify()?;
            if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
                let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
            }
            crate::engine::direct_trace::configure_sob_audit(&mut session)?;
            session.install_h6(&coeffs)?;
            let hbm = session.alloc_hbm_aligned(arena, 4096)?;
            let layout = Layout::build(d, ctx, hbm.address(), hbm.bytes())?;
            if layout.total() != planned.total() {
                return Err(format!("Gemma 4 Direct layout of {} bytes differs from its plan of {}", layout.total(), planned.total()).into());
            }
            // Programs first: a layout or binding error surfaces before the weights move.
            let staged = texts.stage(&mut session)?;
            let kernels = Kernels::card(staged);
            let emit = Emit { k: &kernels, l: &layout, cap: d.softcap };
            let t1 = Instant::now();
            let phase = |what: &str| live.set_phase("loading", what);
            let progs = build_programs(&emit, &phase, &mut |what, f| prepare(&mut session, &emit, what, f))?;
            let fp = session.command_footprint();
            let pages = (fp.command_pages, session.free_command_pages());
            eprintln!(
                "[g4-direct] programs ready in {:.1} s: ctx {ctx}, chunks {}, cmd_pages {}, free_pages {}, kernel_windows {}",
                t1.elapsed().as_secs_f64(),
                layout.chunks(),
                pages.0,
                pages.1,
                fp.kernel_windows
            );
            let taps = match tapping.and_then(|t| t.plan) {
                Some(plan) => {
                    lease.before_program()?;
                    let name = model_dir.file_name().map_or_else(|| "Gemma 4".into(), |n| n.to_string_lossy());
                    Some(super::taps::bind(plan, &layout, hbm, &name, &mut session, &arcs)?)
                }
                None => None,
            };
            let pk = Gemma4Packer::new(&store, spec, d);
            let t0 = Instant::now();
            load_weights(&mut session, hbm, &layout, &pk, live, lease)?;
            live.set_phase("loading", "clearing Gemma 4 Direct caches");
            let sram = session.alloc_sram_aligned(ZERO_TILE, 128)?;
            let from = state_start(&layout)?;
            let state = hbm.span().subspan(from - layout.base, layout.end - from)?;
            lease.before_program()?;
            zero_spans(&mut session, sram, [state])?;
            eprintln!(
                "[g4-direct] weights {} B, RoPE {} B uploaded and {} B of state cleared in {:.1} s",
                layout.bytes.weights,
                layout.bytes.rope,
                state.bytes(),
                t0.elapsed().as_secs_f64()
            );
            Ok((hbm, layout, progs, pages, taps))
        })();
        match opened {
            Ok((hbm, layout, progs, pages, taps)) => Ok(Self { session, hbm, layout, progs: Some(progs), taps, pages }),
            Err(e) => {
                if let Err(c) = session.close() {
                    return Err(format!("{e} (close: {c})").into());
                }
                Err(e)
            }
        }
    }

    fn put_words(&mut self, span: Span, words: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let at = self.layout.offset(span);
        if bytes.len() as u64 > span.bytes() {
            return Err("words beyond their buffer".into());
        }
        self.session.upload_range(self.hbm, at, &bytes)?;
        Ok(())
    }

    /// Writes the token the next step embeds.
    pub(crate) fn set_token(&mut self, id: u32) -> Result<()> {
        self.put_words(self.layout.tile[0].flow.ids, &[id])
    }

    /// The token the last readout chose.
    pub(crate) fn token(&mut self) -> Result<u32> {
        let at = self.layout.offset(self.layout.tile[0].flow.ids);
        let b = self.session.download_range(self.hbm, at, 4)?;
        Ok(u32::from_le_bytes(b[..4].try_into()?))
    }

    /// The soft-capped logits of the last readout, bf16.
    pub(crate) fn logits(&mut self) -> Result<Vec<u8>> {
        let at = self.layout.offset(self.layout.capped);
        Ok(self.session.download_range(self.hbm, at, self.layout.d.vocab * 2)?)
    }

    /// Bytes of `span` as the card holds them.
    pub(crate) fn read(&mut self, span: Span, bytes: u64) -> Result<Vec<u8>> {
        let at = self.layout.offset(span);
        Ok(self.session.download_range(self.hbm, at, bytes)?)
    }

    /// Runs a prompt from position 0 and its readout: the first token is then in `ids[0]`. Tiles
    /// run two at a time where `paired`.
    pub(crate) fn prefill(&mut self, ids: &[u32], paired: bool, lease: &Lease) -> Result<Prefill> {
        let t0 = Instant::now();
        let mut at = 0;
        while at < ids.len().max(1) {
            at = self.prompt_tiles(ids, at, paired, lease)?;
        }
        Ok(Prefill { tiles: ids.len().div_ceil(TILE as usize) as u32, ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// One submission of a prompt: the tile at row `at`, or two tiles where `paired` and more than
    /// one is left. The one that ends the prompt runs its readout. Returns the rows done.
    // TODO(rusty-bends-overhaul): the tiles cover every prompt position once, in order, and the
    // readout takes the last one's row from the buffers its tile used.
    pub(crate) fn prompt_tiles(&mut self, ids: &[u32], at: usize, paired: bool, lease: &Lease) -> Result<usize> {
        let (n, tile) = (ids.len(), TILE as usize);
        if at >= n || n as u64 > u64::from(self.layout.ctx) {
            return Err(format!("row {at} of a {n}-token prompt in a {}-position load", self.layout.ctx).into());
        }
        let both = paired && n - at > tile;
        let mut nch = Vec::with_capacity(2);
        let mut done = at;
        for (slot, rows) in ids[at..].chunks(tile).take(if both { 2 } else { 1 }).enumerate() {
            let flow = self.layout.tile[slot].flow;
            let mut words = rows.to_vec();
            words.resize(tile, 0);
            self.put_words(flow.ids, &words)?;
            self.put_words(flow.cursor, &[done as u32])?;
            nch.push(done / CHUNK as usize + 1);
            done += rows.len();
            self.put_words(self.layout.sel, &[rows.len() as u32 - 1])?;
        }
        lease.before_program()?;
        let units = units(&self.layout.d);
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let mut seq = pr.prompt(&units, &nch)?;
        if done == n {
            seq.push(&pr.readout[nch.len() - 1]);
        }
        crate::engine::direct_trace::run_marked(session, &seq, true, "Gemma 4 prompt")?;
        Ok(done)
    }

    /// One decode step of the token in `ids[0]` at `pos`: the next token lands in `ids[0]` and
    /// its logits in the readout buffers.
    pub(crate) fn step(&mut self, pos: u32, lease: &Lease) -> Result<()> {
        if pos >= self.layout.ctx {
            return Err(format!("decode position {pos} beyond the {}-position load", self.layout.ctx).into());
        }
        if let Some(taps) = &self.taps {
            taps.rewrite();
        }
        self.put_words(self.layout.tile[0].flow.cursor, &[pos])?;
        lease.before_program()?;
        let Self { session, progs, taps, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let i = width_for(&pr.widths, pos).ok_or("a step past the widest programs")?;
        let seq: Vec<&PreparedDag> = pr.step[i].iter().collect();
        let Some(taps) = taps else {
            crate::engine::direct_trace::run_marked(session, &seq, true, "Gemma 4 step")?;
            return Ok(());
        };
        // The readouts of the step before are published meanwhile, from copies of its rows.
        taps.beside(|| crate::engine::direct_trace::run_marked(session, &seq, true, "Gemma 4 step"))??;
        let step = Step { lane: 0, pos: pos as usize, width: STEP_ROWS, committed: STEP_ROWS as usize, odd: false };
        Ok(taps.step(session, step)?)
    }

    /// A request starts on a prompt of `prompt` rows; `tap` receives its readouts, if it asked.
    pub(crate) fn tap_begin(&mut self, tap: Option<InsightTap>, prompt: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            // The key summaries are made anew: kept rows may have come back from a parking slot.
            taps.begin(0, tap, 0)?;
            taps.run(prompt);
        }
        Ok(())
    }

    /// The prompt is in the caches, `reused` rows of it from an earlier one, and its first reply
    /// token is chosen.
    pub(crate) fn tap_prefilled(&mut self, prompt: usize, reused: u64) {
        if let Some(taps) = &mut self.taps {
            taps.prefilled(prompt, reused);
        }
    }

    /// The request ended, however it ended: its last readouts are published.
    pub(crate) fn tap_end(&mut self) -> Result<()> {
        Ok(self.taps.as_mut().map_or(Ok(()), Taps::end)?)
    }

    /// Programs for a check, built on this load's buffers with one more staging of the kernels.
    pub(crate) fn probes(&mut self, kernels_dir: &Path, builders: Vec<(String, Builder<'_>)>) -> Result<Vec<(PreparedDag, Vec<String>)>> {
        let texts = TableTexts::load(&KERNELS, kernels_dir)?;
        let staged = texts.stage(&mut self.session)?;
        let kernels = Kernels::card(staged);
        let emit = Emit { k: &kernels, l: &self.layout, cap: self.layout.d.softcap };
        let mut out = Vec::with_capacity(builders.len());
        for (what, f) in builders {
            let mut labels = Vec::new();
            match prepare_named(&mut self.session, &emit, &what, |p, b| f(&emit, p, b), Some(&mut labels)) {
                Ok(d) => out.push((d, labels)),
                Err(e) => {
                    for (d, _) in out {
                        let _ = self.session.release(d);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Runs prepared probe programs, then the load's chunk and merge programs named by index.
    pub(crate) fn run_probe(&mut self, seq: &[Probe<'_>], lease: &Lease) -> Result<()> {
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let v = seq.iter().map(|p| p.resolve(pr)).collect::<Result<Vec<_>>>()?;
        session.run_sequence(&v)?;
        Ok(())
    }

    /// Runs one probe program once with queue markers: its engine coverage and dispatches.
    pub(crate) fn trace(&mut self, p: &Probe<'_>, lease: &Lease) -> Result<(crate::engine::direct_trace::Split, Vec<crate::engine::direct_trace::Step>)> {
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        crate::engine::direct_trace::capture(session, p.resolve(pr)?)
    }

    /// Writes the pass inputs of a probe: token ids, the first position, the readout row.
    pub(crate) fn inputs(&mut self, ids: &[u32], cursor: u32) -> Result<()> {
        let mut words = ids.to_vec();
        words.resize(TILE as usize, 0);
        self.put_words(self.layout.tile[0].flow.ids, &words)?;
        self.put_words(self.layout.tile[0].flow.cursor, &[cursor])
    }

    pub(crate) fn release(&mut self, p: PreparedDag) -> Result<()> {
        Ok(self.session.release(p)?)
    }

    /// Releases every program and drains and closes the session.
    pub(crate) fn close(mut self) -> Result<()> {
        // The readers settle before a program or the session is released.
        let taps = self.taps.take().map_or(Ok(()), |t| t.close(None));
        if let Some(p) = self.progs.take() {
            for d in p.all() {
                let _ = self.session.release(d);
            }
        }
        self.session.close()?;
        Ok(taps?)
    }
}

/// Builds every program of a `ctx`-position load on the host, at a stand-in device address, as a
/// session would before preparing it: each launch passes its kernel's contract and the SDK's
/// binding, and each program the SDK's dataflow check. `files` are the table's kernel files, in
/// table order; `extra` are more programs to build the same way. Returns the operations of all.
#[cfg(test)]
pub(crate) fn host_check(d: &G4Dims, ctx: u32, files: &[Vec<u8>], extra: Vec<(String, Builder<'_>)>) -> Result<usize> {
    const BASE: u64 = 0x1001_6000_0000_0000;
    let window = g2cf_exec::tpc::KERNEL_BYTES;
    let arena = Layout::plan(d, ctx)?.total().next_multiple_of(4096);
    let layout = Layout::build(d, ctx, BASE, arena)?;
    let data = [g2cf_exec::arena::Arena::hbm(BASE, arena)?.backing()];
    let text = g2cf_exec::arena::Arena::hbm((BASE + arena).next_multiple_of(window), window)?.backing();
    let kernels = Kernels::host(files, &data, text)?;
    let emit = Emit { k: &kernels, l: &layout, cap: d.softcap };
    let reuse = emit.reuse();
    let host = |what: &str, f: &mut dyn FnMut(&mut Prog, Bind<'_, '_>) -> Result<()>| -> Result<usize> {
        let mut p = Prog::default();
        f(&mut p, Bind::Host(&data))?;
        Ok(p.finish(Bind::Host(&data), &reuse, what)?.len())
    };
    let mut ops: usize = build_programs(&emit, &|_| {}, &mut |what, f| host(what, f))?.all().into_iter().sum();
    for (what, f) in extra {
        let mut f = Some(f);
        ops += host(&what, &mut |p, b| (f.take().ok_or("a check program built twice")?)(&emit, p, b))?;
    }
    Ok(ops)
}

/// Emits one check program.
pub(crate) type Builder<'f> = Box<dyn FnOnce(&Emit<'_>, &mut Prog, Bind<'_, '_>) -> Result<()> + 'f>;

/// One program of a probe sequence.
pub(crate) enum Probe<'a> {
    Own(&'a PreparedDag),
    /// The merge of so many chunks of the first tile.
    TileMerge(usize),
    /// Unit `i` of the first tile alone, and of the first tile beside unit `i - 1` of the second.
    Unit(usize),
    Pair(usize),
    /// `len` chunks from chunk 1 of the first tile's first global layer.
    Run(usize),
    /// Program `part` of a step over the narrowest width (the last one ends with the readout).
    Step(usize),
}

impl Probe<'_> {
    fn resolve<'p>(&'p self, pr: &'p Programs<PreparedDag>) -> Result<&'p PreparedDag> {
        Ok(match *self {
            Probe::Own(d) => d,
            Probe::TileMerge(nch) => nch.checked_sub(1).and_then(|i| pr.between[0].merge.get(i)).ok_or_else(|| format!("no merge program for {nch} chunks"))?,
            Probe::Unit(i) => pr.tile.get(i).ok_or_else(|| format!("no tile unit {i}"))?,
            Probe::Pair(i) => i.checked_sub(1).and_then(|i| pr.pairs.get(i)).ok_or_else(|| format!("no tile pair {i}"))?,
            Probe::Run(len) => (|| pr.between[0].runs.first()?.first()?.get(len.checked_sub(1)?))().ok_or_else(|| format!("no run of {len} chunks"))?,
            Probe::Step(part) => pr.step[0].get(part).ok_or_else(|| format!("no step program {part}"))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gemma4::tests::{b12, b31};

    /// Every program binds and passes the dataflow check, with the kernel files of
    /// `GAUDIUM_KERNELS` (skipped when they are not there: kernels are built on the SDK host).
    #[test]
    fn every_program_of_a_load_binds_and_passes_the_dataflow_check() {
        let Some(dir) = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from) else {
            eprintln!("skipped: GAUDIUM_KERNELS names no kernel directory");
            return;
        };
        let files: Vec<Vec<u8>> = KERNELS.iter().map(|k| std::fs::read(dir.join(k.file)).unwrap_or_default()).collect();
        if files.iter().any(Vec::is_empty) {
            eprintln!("skipped: {} lacks a kernel of the table", dir.display());
            return;
        }
        for (spec, ctx) in [(b12(), 4096), (b12(), 12288), (b31(), 8192)] {
            let d = plan::dims(&spec).unwrap();
            let (sl, gl) = ((0..d.n_layers).find(|&l| !d.is_global(l)).unwrap(), (0..d.n_layers).find(|&l| d.is_global(l)).unwrap());
            let ops = host_check(&d, ctx, &files, super::super::check::probes(sl, gl)).unwrap_or_else(|e| panic!("{} layers at {ctx}: {e}", d.n_layers));
            assert!(ops > 0);
        }
    }

    #[test]
    fn the_report_holds_the_layout_and_the_session_reserve() {
        for (spec, ctx) in [(b12(), 4096), (b12(), 262_144), (b31(), 262_144)] {
            let d = plan::dims(&spec).unwrap();
            let (l, r, total) = plan_for(&d, ctx, None).unwrap();
            assert_eq!(total, plan::session_bytes(l.total()));
            assert!(r.matches_plan(total));
            assert_eq!(r.totals().iter().sum::<u64>(), total);
        }
    }

    #[test]
    fn a_context_the_card_does_not_hold_is_refused_with_its_bytes() {
        let d = plan::dims(&b31()).unwrap();
        let e = plan_for(&d, 262_144, Some(40 << 30)).err().unwrap();
        assert!(e.contains("needs") && e.contains("short"), "{e}");
    }

    #[test]
    fn padded_matrices_carry_the_source_rows_then_zeros() {
        let (n, k, kp) = (3usize, 2usize, 4usize);
        let raw: Vec<u8> = (1..=(n * k * 2) as u8).collect();
        let mut out = vec![0xffu8; 2 * kp * 2];
        // Rows 2 and 3: the last source row, then a padding row.
        padded_rows(&mut out, &raw, 2, n, k, kp);
        assert_eq!(&out[..4], &raw[8..12]);
        assert!(out[4..].iter().all(|&b| b == 0));
        padded_rows(&mut out, &raw, 0, n, k, kp);
        assert_eq!((&out[..4], &out[8..12]), (&raw[..4], &raw[4..8]));
        assert!(out[4..8].iter().chain(&out[12..]).all(|&b| b == 0));
    }

    #[test]
    fn a_scalar_spreads_over_the_padded_width() {
        assert_eq!(spread(&[1, 2], 3).unwrap(), vec![1, 2, 1, 2, 1, 2]);
        assert!(spread(&[1, 2, 3], 3).is_err());
    }
}

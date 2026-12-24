//! The audio encoder of Gemma 4 E2B and E4B on the card: from a clip's log-mel frames to its soft
//! tokens, in three kinds of program. The first makes the encoder's rows (two convolution stages and
//! a projection), one runs a layer, over weights a copy brought to where it reads them, and the last
//! projects the rows to the decoder's width.
//!
//! A row depends on the rows before it alone, so the programs run a whole number of rows and the
//! ones behind the clip are left unread. A layer is the reference's:
//!
//! ```text
//! x1 = x + 0.5 norm(W2 silu(W1 norm(x)))                feed-forward
//! x2 = x1 + norm(W attn(norm(x1)))                      each frame and the ones of its band
//! x3 = x2 + W silu(norm(dwconv(glu(W norm(x2)))))       a causal convolution over time
//! x' = norm(x3 + 0.5 norm(W2' silu(W1' norm(x3))))
//! ```
//!
//! Every projection holds its input and output inside bounds of the checkpoint. The kernels on both
//! sides of a projection do that, from a table of a layer's bounds ([`PAIRS`]). The factor 0.5 is in
//! the norms' weights. Values are rounded where the reference rounds them.
use crate::engine::direct_abi::{pin, TableKernel, TableTexts};
use crate::engine::direct_dense;
use crate::engine::direct_graph::{copies, exact, prepare, rows_of, rows_space, space, Bind, Graph, Mode, Result, Take, CORES};
use crate::engine::direct_load::{self, check_stop};
use crate::engine::direct_trace::run_marked;
use crate::engine::gemma4::audio::graphs::{key_scale, LAYER_WEIGHTS};
use crate::engine::gemma4::audio::run::pack_weight;
use crate::engine::gemma4::audio::{G4aDims, G4aKind};
use crate::fp8::bf16_to_f32;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Arena, Span},
    packets::{dag::Operation, PacketError},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{
        Element::{Bf16, F32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::BLayout;
use std::path::Path;

/// Rows a run is built for beside the longest clip's, the smallest first.
const SHORT: [u32; 4] = [128, 256, 384, 512];
/// Rows of the longest clip come in steps of this many, up to the tallest panel of the matrix engine.
const STEP: u32 = 256;
const MAX_ROWS: u32 = 1024;
/// Values of a vector, and the channels of the first convolution stage and of a head.
const LANES: u32 = 128;
/// Taps of a convolution stage.
const TAPS: u32 = 9;
/// Values of a layer's table of bounds: a low and a high one for each of [`PAIRS`].
const BOUNDS: u32 = 64;

/// What a layer's kernels hold their values inside, in the order the kernels read them: the output
/// or the input of a projection, or nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Out(&'static str),
    In(&'static str),
    Free,
}
use Held::{Free, In, Out};

/// Each kernel reads its pairs from the place its constant names.
const PAIRS: [Held; 21] = [
    Out("q"), Out("k"), Out("v"), In("post"),
    Out("post"), In("ls"),
    Out("ls"), Free,
    Free, In("le"),
    Out("le"), In("f2a"),
    Out("f2a"), In("f2b"),
    Out("f2b"), Free,
    Out("f1a"), In("f1b"),
    // the queries, keys and values read the same rows
    Out("f1b"), In("q"),
    In("f1a"),
];
const HEADS: u32 = 0;
const ATTENDED: u32 = 4;
const GATED: u32 = 6;
const CONVOLVED: u32 = 8;
const MIXED: u32 = 10;
/// Of the second feed-forward block, then of the first: behind its first product and its second.
const FEEDS: [[u32; 2]; 2] = [[16, 18], [12, 14]];
const ENTERED: u32 = 20;

const NORM: usize = 0;
const PLAIN_NORM: usize = 1;
const ACT: usize = 2;
const SUBLAYER: usize = 3;
const BARE_SUBLAYER: usize = 4;
const ATTENTION: usize = 5;
const CONVOLUTION: usize = 6;
const SUBSAMPLE: usize = 7;
const TAPS_OF: usize = 8;
const CLOSE_STAGE: usize = 9;
const CLOSE: usize = 10;

static KERNELS: [TableKernel; 11] = [
    TableKernel {
        file: "ga_rmsnorm_clip_gaudi2.o",
        pin: pin("2df8e566a04c8e6c77225b2ccfec02bc9087213dd1f366edd3ec961881b0d19b57eb03834a1349e5d8a7a3cb1d8dbb66"),
        operands: &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 2,
        validate: norm,
    },
    TableKernel {
        file: "ga_rmsnorm_gaudi2.o",
        pin: pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: plain_norm,
    },
    TableKernel {
        file: "ga_act_clip_gaudi2.o",
        pin: pin("b30102fc040dc30b6a6aafd487b512353f317ac6bb3448811ae25fe77cb9f7c1afdcdbfe61c86c07cb4bb2eb397c3d02"),
        operands: &[Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 2,
        validate: act,
    },
    TableKernel {
        file: "ga_resnorm_clip_gaudi2.o",
        pin: pin("4e1368e2be377a402e05f7b64c039d5d658cebb53e5785e8b3f716e8691e4acbc47d8cb809bdaa8023676c6423912c6f"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Output(Bf16), Output(Bf16)],
        scalars: 2,
        validate: sublayer,
    },
    TableKernel {
        file: "ga_resnorm_bare_clip_gaudi2.o",
        pin: pin("d747f682eda3cf100ccc1d3b68cb0e0cd4b806fbbe2358ed45023dd64b30755770e111a0ee90acfef63925fbd0d27f35"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Output(Bf16), Output(Bf16)],
        scalars: 2,
        validate: bare_sublayer,
    },
    TableKernel {
        file: "ga_relattn_clip_gaudi2.o",
        pin: pin("47516dcb634e3a73c03e9889841ca12b66429cd2f2c8dac7308afb048d6683e8dc85622da4482e792048728bd0c36b45"),
        operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 3,
        validate: attention,
    },
    TableKernel {
        file: "ga_dwconv_gaudi2.o",
        pin: pin("da0cdfce289398ef4c43ddf4738b78e41c5529097ac9510ffba6bccd505cb90f8493245c2ae452c6f3126340d3788b6e"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 0,
        validate: convolution,
    },
    TableKernel {
        file: "ga_subsample_gaudi2.o",
        pin: pin("13bd78f588e56fb7cb5b29d0a2513cbe6e748884130aab4a17f05f7a7a3c9512b02911ec8d4bf0955b75af5b49032071"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: subsample,
    },
    TableKernel {
        file: "ga_subsample_taps_gaudi2.o",
        pin: pin("e41203928372a42cb24ef2c00c5c927cd929bfefb4a53fb659b214e00d5c4f5ce8530b7681b1543deb39ece40eb61bfe"),
        operands: &[Input(Bf16), Output(Bf16)],
        scalars: 0,
        validate: taps_of,
    },
    TableKernel {
        file: "ga_lnrelu_pad_gaudi2.o",
        pin: pin("cd9d779e06bfbb93e2f5ea36b011f0df0a0c04bccd796754bb9df27b9f679535dcb434dbd18ed9ae94f2445a45a31583"),
        operands: &[Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: close_stage,
    },
    TableKernel {
        file: "ga_biasnorm_gaudi2.o",
        pin: pin("13de651c0d5d6d4768928497cbb90b19c5a0d98a03aed8563e176196bdf95e34b61fac1e6f21a40be64715c0d17d60d1"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: close,
    },
];

type Contract = std::result::Result<(), PacketError>;

fn check(pass: bool) -> Contract {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

/// Rows of whole vectors that fit the kernels' local memory.
fn row(c: u32) -> bool {
    c.is_multiple_of(LANES) && (LANES..=6144).contains(&c)
}

/// The size of operand `i`.
fn size(t: &[Tensor], i: usize) -> std::result::Result<[u32; 2], PacketError> {
    t.get(i).map(|t| [t.size[0], t.size[1]]).ok_or(PacketError::Job)
}

/// Whether the `pairs` a kernel reads from pair `at` are inside its table.
// TODO(rusty-bends-overhaul): a kernel reads floats 2 at .. 2 (at + pairs), all below BOUNDS.
fn pairs(at: Option<&u32>, pairs: u32) -> bool {
    at.is_some_and(|&at| at.checked_add(pairs).is_some_and(|end| end <= BOUNDS / 2))
}

// TODO(rusty-bends-overhaul): each kernel below touches the rows of its own index space alone, but for
// the bands ga_relattn (rows t - W + 1 ..= t) and ga_dwconv (t - KW + 1 ..= t) read, both from row 0 on.
fn norm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 0)?;
    check(row(c) && s.len() == 2 && pairs(s.get(1), 1))?;
    exact(t, &[(Bf16, &[c, n]), (Bf16, &[c]), (F32, &[BOUNDS]), (Bf16, &[c, n])], 1, [n, 1], sp)
}

fn plain_norm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 0)?;
    check(row(c) && s.len() == 1)?;
    exact(t, &[(Bf16, &[c, n]), (Bf16, &[c]), (Bf16, &[c, n])], 1, [n, 1], sp)
}

/// The activation of `[C]` channels, or of `[2 C]` whose second half gates the first.
fn act(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 2)?;
    check(row(c) && s.len() == 2 && s[0] <= 1 && pairs(s.get(1), 2))?;
    exact(t, &[(Bf16, &[c << s[0], n]), (F32, &[BOUNDS]), (Bf16, &[c, n])], 1, [c / LANES, n], sp)
}

fn sublayer(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 0)?;
    check(row(c) && s.len() == 2 && pairs(s.get(1), 2))?;
    let (rows, one) = ([c, n], [c]);
    exact(t, &[(Bf16, &rows), (Bf16, &one), (Bf16, &rows), (Bf16, &one), (F32, &[BOUNDS]), (Bf16, &rows), (Bf16, &rows)], 2, [n, 1], sp)
}

fn bare_sublayer(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 0)?;
    check(row(c) && s.len() == 2 && pairs(s.get(1), 2))?;
    let rows = [c, n];
    exact(t, &[(Bf16, &rows), (Bf16, &rows), (Bf16, &[c]), (F32, &[BOUNDS]), (Bf16, &rows), (Bf16, &rows)], 2, [n, 1], sp)
}

fn attention(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let ([c, n], [_, band]) = (size(t, 0)?, size(t, 3)?);
    check(row(c) && (1..=16).contains(&band) && s.len() == 3 && pairs(s.get(2), 4))?;
    let rows = [c, n];
    exact(t, &[(Bf16, &rows), (Bf16, &rows), (Bf16, &rows), (F32, &[c, band]), (F32, &[LANES]), (F32, &[BOUNDS]), (Bf16, &rows)], 1, [c / LANES, n], sp)
}

fn convolution(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let ([c, n], [_, taps]) = (size(t, 0)?, size(t, 1)?);
    check(row(c) && s.is_empty())?;
    exact(t, &[(Bf16, &[c, n]), (Bf16, &[c, taps]), (Bf16, &[c, n])], 1, [c / LANES, n], sp)
}

/// Both axes of a convolution stage are halved, rounded up.
fn subsample(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [f, n] = size(t, 0)?;
    check(s.len() == 1)?;
    let half = [f.div_ceil(2), n.div_ceil(2)];
    exact(t, &[(Bf16, &[f, n]), (F32, &[LANES, TAPS]), (F32, &[LANES]), (Bf16, &[LANES, half[0], half[1]])], 1, half, sp)
}

fn taps_of(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [_, f, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(s.is_empty())?;
    let half = [f.div_ceil(2), n.div_ceil(2)];
    exact(t, &[(Bf16, &[LANES, f, n]), (Bf16, &[LANES * TAPS, half[0], half[1]])], 1, half, sp)
}

/// Rows narrower than a vector lie closer than the lines they are written in: a core writes whole lines
/// alone.
fn close_stage(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 2)?;
    check((2..=LANES).contains(&c) && c.is_multiple_of(2) && s.len() == 1 && (sp.box_size[0] * c).is_multiple_of(LANES))?;
    exact(t, &[(Bf16, &[LANES, n]), (F32, &[LANES]), (Bf16, &[c, n])], 1, [n, 1], sp)
}

fn close(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Contract {
    let [c, n] = size(t, 0)?;
    check(row(c) && c <= 3072 && s.len() == 1)?;
    exact(t, &[(F32, &[c, n]), (F32, &[c]), (Bf16, &[c, n])], 1, [n, 1], sp)
}

/// An audio encoder for clips of up to `rows` soft tokens, its last rows padded to `out` values.
#[derive(Clone, Debug)]
pub(crate) struct AudioTower {
    d: G4aDims,
    rows: u32,
    out: u32,
}

fn word(n: u64) -> std::result::Result<u32, String> {
    u32::try_from(n).map_err(|_| "Gemma 4 audio encoder sizes past 32 bits".to_string())
}

impl AudioTower {
    /// The encoder of `d` for clips of up to `clip` soft tokens in front of a decoder whose rows are
    /// `out` values wide.
    // TODO(rusty-bends-overhaul): an admitted encoder's rows hold the longest clip, and its products
    // and kernels pass their own geometry checks.
    pub(super) fn new(d: G4aDims, clip: u64, out: u32) -> std::result::Result<Self, String> {
        d.validate()?;
        let vectors = |n: u64| n.is_multiple_of(u64::from(LANES));
        let ok = d.kind == G4aKind::Encoder && d.c0 == u64::from(LANES) && vectors(d.in_width()) && vectors(out.into()) && u64::from(out) >= d.dec_hid && d.out <= 3072 && d.hid <= 1536;
        if !ok {
            return Err(format!("no on-card layout for an audio encoder of width {} with stages of {} and {} channels", d.hid, d.c0, d.c1));
        }
        if clip == 0 || clip > u64::from(MAX_ROWS) {
            return Err(format!("the on-card audio encoder takes clips of up to {MAX_ROWS} soft tokens, not {clip} (--audio-max-tokens)"));
        }
        Ok(Self { d, rows: word(clip)?.next_multiple_of(STEP), out })
    }

    /// The rows of its programs, the smallest first.
    // TODO(rusty-bends-overhaul): they grow, and the last holds the longest clip.
    fn sizes(&self) -> Vec<u32> {
        SHORT.into_iter().filter(|&n| n < self.rows).chain([self.rows]).collect()
    }

    /// Values of one soft token's log-mel frames.
    fn frame(&self) -> u32 {
        4 * self.d.mel as u32
    }

    fn width(&self) -> u32 {
        self.d.hid as u32
    }

    /// The HBM of the weights, and of everything else.
    pub(super) fn hbm_split(&self) -> Result<[u64; 2]> {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 64 << 30)?;
        let (_, weights, total) = Layout::place(arena.backing(), self)?;
        Ok([weights, total.next_multiple_of(4096) - weights])
    }

    /// Bytes of a weight of a layer.
    fn weight(&self, kind: &str) -> (u32, u32, u64) {
        let (d, h) = (&self.d, self.width());
        match kind {
            "f1a_W" | "f2a_W" | "f1b_W" | "f2b_W" => (h, 4 * h, 2),
            "q_W" | "k_W" | "v_W" | "post_W" | "le_W" => (h, h, 2),
            "ls_W" => (h, 2 * h, 2),
            "rel" => (h, d.band as u32, 4),
            "qs" => (LANES, 1, 4),
            "dw_W" => (h, d.kw as u32, 2),
            _ => (h, 1, 2),
        }
    }
}

/// The weights of a layer in one block, by [`LAYER_WEIGHTS`], and the table of its bounds.
#[derive(Clone)]
struct Layer {
    block: Span,
    weights: Vec<Span>,
    bounds: Span,
}

impl Layer {
    fn take(p: &mut Take, t: &AudioTower) -> Result<Self> {
        let at = p.used;
        let weights = LAYER_WEIGHTS.iter().map(|kind| t.weight(kind)).map(|(k, n, el)| p.take(k, n, el)).collect::<Result<_>>()?;
        let bounds = p.take(BOUNDS, 1, 4)?;
        Ok(Self { block: p.from.subspan(at, p.used - at)?, weights, bounds })
    }

    fn of(&self, kind: &str) -> Span {
        self.weights[LAYER_WEIGHTS.iter().position(|k| *k == kind).unwrap_or_else(|| unreachable!("audio weight {kind}"))]
    }
}

/// The weights in front of the layers and behind them.
#[derive(Clone, Copy)]
struct Ends {
    /// The first stage's taps and the weights of both stages' norms, f32.
    taps: Span,
    norms: [Span; 2],
    /// The second stage, padded to a vector of outputs, and the projection behind it.
    stage: Span,
    enter: Span,
    /// The projection behind the layers with its bias (f32), and the decoder's.
    leave: Span,
    bias: Span,
    project: Span,
}

/// Every buffer of one size of the encoder.
struct Layout {
    rows: u32,
    ends: Ends,
    layers: Vec<Layer>,
    /// The layer the program reads.
    live: Layer,
    /// Log-mel frames as uploaded, BF16.
    mel: Span,
    stages: [Span; 2],
    taps: Span,
    dense: Span,
    /// The layer's rows, before and behind it, and in front of each of its sublayers.
    x: Span,
    residual: [Span; 4],
    h: [Span; 4],
    /// The feed-forward blocks: behind the first product, the activation and the second product.
    feed: [[Span; 3]; 2],
    qkv: [Span; 3],
    attended: Span,
    post: Span,
    gated: [Span; 2],
    convolved: [Span; 3],
    mixed: Span,
    sum: Span,
    normed: Span,
    soft: Span,
}

impl Layout {
    /// The buffers of every size, the bytes of the weights and of everything. The sizes share the
    /// weights, the live layer and the frames, and take the rest from the same bytes: one runs at a
    /// time.
    // TODO(rusty-bends-overhaul): no two buffers of one size overlap, and the scratch of every size lies
    // behind all shared bytes.
    fn place(from: Span, t: &AudioTower) -> Result<(Vec<Self>, u64, u64)> {
        let mut p = Take { from, used: 0 };
        let (d, c) = (&t.d, t.width());
        let ends = Ends {
            taps: p.take(LANES, TAPS, 4)?,
            norms: [p.take(LANES, 1, 4)?, p.take(LANES, 1, 4)?],
            stage: p.take(LANES * TAPS, LANES, 2)?,
            enter: p.take(d.in_width() as u32, c, 2)?,
            leave: p.take(c, d.out as u32, 2)?,
            bias: p.take(d.out as u32, 1, 4)?,
            project: p.take(d.out as u32, t.out, 2)?,
        };
        let layers = (0..d.layers).map(|_| Layer::take(&mut p, t)).collect::<Result<Vec<_>>>()?;
        let weights = p.used;
        let live = Layer::take(&mut p, t)?;
        let mel = p.take(t.frame(), t.rows, 2)?;
        let (front, mut used) = (p.used, 0);
        let mut sizes = Vec::new();
        for n in t.sizes() {
            p.used = front;
            let p = &mut p;
            let rows = |p: &mut Take, width: u32| p.take(width, n, 2);
            let four = |p: &mut Take| -> Result<[Span; 4]> { Ok([rows(p, c)?, rows(p, c)?, rows(p, c)?, rows(p, c)?]) };
            let feed = |p: &mut Take| -> Result<[Span; 3]> { Ok([rows(p, 4 * c)?, rows(p, 4 * c)?, rows(p, c)?]) };
            let f = [d.f0 as u32, d.f1 as u32];
            sizes.push(Self {
                rows: n,
                ends,
                layers: layers.clone(),
                live: live.clone(),
                mel: rows_of(mel, t.frame(), 2, 0, n)?,
                stages: [p.take(LANES * f[0], 2 * n, 2)?, rows(p, d.in_width() as u32)?],
                taps: p.take(LANES * TAPS, f[1] * n, 2)?,
                dense: p.take(LANES, f[1] * n, 2)?,
                x: rows(p, c)?,
                residual: four(p)?,
                h: four(p)?,
                feed: [feed(p)?, feed(p)?],
                qkv: [rows(p, c)?, rows(p, c)?, rows(p, c)?],
                attended: rows(p, c)?,
                post: rows(p, c)?,
                gated: [rows(p, 2 * c)?, rows(p, c)?],
                convolved: [rows(p, c)?, rows(p, c)?, rows(p, c)?],
                mixed: rows(p, c)?,
                sum: p.take(d.out as u32, n, 4)?,
                normed: rows(p, d.out as u32)?,
                soft: rows(p, t.out)?,
            });
            used = used.max(p.used);
        }
        Ok((sizes, weights, used))
    }
}

/// `c [m, n] = a [m, k] w^T`, up to [`MAX_ROWS`] rows a product: whole steps of a panel's height, then
/// what is left.
// TODO(rusty-bends-overhaul): the products cover each of the `m` rows once.
fn product(g: &mut Graph, [m, k, n]: [u32; 3], a: Span, w: Span, c: Span) -> Result<()> {
    let mut end = 0;
    while end < m {
        let (at, left) = (end, m - end);
        let rows = if left < STEP { left } else { MAX_ROWS.min(left / STEP * STEP) };
        end += rows;
        let (a, c) = (rows_of(a, k, 2, at, rows)?, rows_of(c, n, 2, at, rows)?);
        g.push(Operation::Gemm(direct_dense::bf16_nk(rows, k, n, [a, w, c])?), &[a, w], &[c]);
    }
    Ok(())
}

/// Launches a kernel whose last `outputs` views are written.
fn launch(b: &Bind<'_, '_>, g: &mut Graph, kernel: usize, views: &[(Span, &[u32])], outputs: usize, scalars: &[u32], sp: IndexSpace) -> Result<()> {
    let op = b.launch(kernel, views, scalars, sp)?;
    let (reads, writes) = views.split_at(views.len() - outputs);
    g.push(op, &reads.iter().map(|v| v.0).collect::<Vec<_>>(), &writes.iter().map(|v| v.0).collect::<Vec<_>>());
    Ok(())
}

/// The vectors of `n` rows of `c` channels.
fn vectors(c: u32, n: u32) -> IndexSpace {
    space([c / LANES, n], [c / LANES, n.div_ceil(CORES)])
}

/// The rows that enter the first layer, from the log-mel frames.
fn enter(b: &Bind<'_, '_>, g: &mut Graph, t: &AudioTower, l: &Layout) -> Result<()> {
    let (d, n, eps) = (&t.d, l.rows, t.d.eps.to_bits());
    let (mel, f0, f1, c1) = (d.mel as u32, d.f0 as u32, d.f1 as u32, d.c1 as u32);
    let e = &l.ends;
    let halves = |f: u32, n: u32| space([f, n], [f, n.div_ceil(CORES)]);
    let first = [LANES, f0, 2 * n];
    launch(b, g, SUBSAMPLE, &[(l.mel, &[mel, 4 * n]), (e.taps, &[LANES, TAPS]), (e.norms[0], &[LANES]), (l.stages[0], &first)], 1, &[eps], halves(f0, 2 * n))?;
    launch(b, g, TAPS_OF, &[(l.stages[0], &first), (l.taps, &[LANES * TAPS, f1, n])], 1, &[], halves(f1, n))?;
    let places = f1 * n;
    product(g, [places, LANES * TAPS, LANES], l.taps, e.stage, l.dense)?;
    // the places of whole rows go to one core
    let sp = space([places, 1], [f1 * n.div_ceil(CORES), 1]);
    launch(b, g, CLOSE_STAGE, &[(l.dense, &[LANES, places]), (e.norms[1], &[LANES]), (l.stages[1], &[c1, places])], 1, &[eps], sp)?;
    product(g, [n, d.in_width() as u32, t.width()], l.stages[1], e.enter, l.x)
}

/// The live layer, from its rows to the next one's in the same buffer.
fn layer(b: &Bind<'_, '_>, g: &mut Graph, t: &AudioTower, l: &Layout) -> Result<()> {
    let (d, w, n, c, eps) = (&t.d, &l.live, l.rows, t.width(), t.d.eps.to_bits());
    let (rows, wide, one, table) = ([c, n], [4 * c, n], [c], (w.bounds, &[BOUNDS][..]));
    launch(b, g, NORM, &[(l.x, &rows), (w.of("f1_pre_w"), &one), table, (l.h[0], &rows)], 1, &[eps, ENTERED], rows_space(n))?;
    // `y` joins the residual `x` through its norm; the sum and the next sublayer's normed rows
    let end = |g: &mut Graph, y: Span, gain: &str, x: Span, next: &str, out: [Span; 2], pair: u32| {
        let views = [(y, &rows[..]), (w.of(gain), &one), (x, &rows), (w.of(next), &one), table, (out[0], &rows), (out[1], &rows)];
        launch(b, g, SUBLAYER, &views, 2, &[eps, pair], rows_space(n))
    };
    let feed = |g: &mut Graph, i: usize, h: Span| -> Result<Span> {
        let ([up, active, down], [first, second]) = (l.feed[i], [["f1a_W", "f1b_W"], ["f2a_W", "f2b_W"]][i].into());
        product(g, [n, c, 4 * c], h, w.of(first), up)?;
        launch(b, g, ACT, &[(up, &wide), table, (active, &wide)], 1, &[0, FEEDS[i][0]], vectors(4 * c, n))?;
        product(g, [n, 4 * c, c], active, w.of(second), down)?;
        Ok(down)
    };
    let y = feed(g, 0, l.h[0])?;
    end(g, y, "f1_post_w", l.x, "npre_w", [l.residual[0], l.h[1]], FEEDS[0][1])?;
    for (to, kind) in l.qkv.iter().zip(["q_W", "k_W", "v_W"]) {
        product(g, [n, c, c], l.h[1], w.of(kind), *to)?;
    }
    let views = [(l.qkv[0], &rows[..]), (l.qkv[1], &rows), (l.qkv[2], &rows), (w.of("rel"), &[c, d.band as u32]), (w.of("qs"), &[LANES]), table, (l.attended, &rows)];
    launch(b, g, ATTENTION, &views, 1, &[d.cap.to_bits(), key_scale().to_bits(), HEADS], vectors(c, n))?;
    product(g, [n, c, c], l.attended, w.of("post_W"), l.post)?;
    end(g, l.post, "npost_w", l.residual[0], "lpre_w", [l.residual[1], l.h[2]], ATTENDED)?;
    product(g, [n, c, 2 * c], l.h[2], w.of("ls_W"), l.gated[0])?;
    launch(b, g, ACT, &[(l.gated[0], &[2 * c, n]), table, (l.gated[1], &rows)], 1, &[1, GATED], vectors(c, n))?;
    launch(b, g, CONVOLUTION, &[(l.gated[1], &rows), (w.of("dw_W"), &[c, d.kw as u32]), (l.convolved[0], &rows)], 1, &[], vectors(c, n))?;
    launch(b, g, PLAIN_NORM, &[(l.convolved[0], &rows), (w.of("cn_w"), &one), (l.convolved[1], &rows)], 1, &[eps], rows_space(n))?;
    launch(b, g, ACT, &[(l.convolved[1], &rows), table, (l.convolved[2], &rows)], 1, &[0, CONVOLVED], vectors(c, n))?;
    product(g, [n, c, c], l.convolved[2], w.of("le_W"), l.mixed)?;
    let views = [(l.mixed, &rows[..]), (l.residual[1], &rows), (w.of("f2_pre_w"), &one), table, (l.residual[2], &rows), (l.h[3], &rows)];
    launch(b, g, BARE_SUBLAYER, &views, 2, &[eps, MIXED], rows_space(n))?;
    let y = feed(g, 1, l.h[3])?;
    // every reader of the layer's own rows ran before this
    end(g, y, "f2_post_w", l.residual[2], "nout_w", [l.residual[3], l.x], FEEDS[1][1])
}

/// The soft tokens, from the last layer's rows.
fn leave(b: &Bind<'_, '_>, g: &mut Graph, t: &AudioTower, l: &Layout) -> Result<()> {
    let (n, k, e) = (l.rows, t.d.out as u32, &l.ends);
    for op in direct_dense::f32_rows(n, t.width(), k, BLayout::Nk, [l.x, e.leave, l.sum])? {
        g.push(op, &[l.x, e.leave], &[l.sum]);
    }
    launch(b, g, CLOSE, &[(l.sum, &[k, n]), (e.bias, &[k]), (l.normed, &[k, n])], 1, &[t.d.eps.to_bits()], rows_space(n))?;
    product(g, [n, k, t.out], l.normed, e.project, l.soft)
}

/// The table of bounds of layer `i`.
// TODO(rusty-bends-overhaul): pair p of the table is PAIRS[p]'s range, and a value with none stays as it is.
fn bounds_table(range: impl Fn(&str, bool) -> std::result::Result<[f32; 2], String>) -> std::result::Result<Vec<u8>, String> {
    let entered = range("q", true)?;
    if ["k", "v"].iter().any(|p| range(p, true) != Ok(entered)) {
        return Err("the audio encoder bounds the inputs of its queries, keys and values differently".into());
    }
    let mut table = vec![[0f32; 2]; BOUNDS as usize / 2];
    for (to, held) in table.iter_mut().zip(PAIRS) {
        *to = match held {
            Out(p) => range(p, false)?,
            In(p) => range(p, true)?,
            Free => [f32::NEG_INFINITY, f32::INFINITY],
        };
        if !(to[0] <= 0.0 && to[1] >= 0.0) {
            return Err(format!("the audio encoder holds {held:?} inside {to:?}, which leaves out zero"));
        }
    }
    Ok(table.iter().flatten().flat_map(|v| v.to_le_bytes()).collect())
}

struct Size {
    layout: Layout,
    /// The programs in front of the layers, of a layer and behind them.
    programs: [Vec<PreparedDag>; 3],
}

/// An encoder resident on the card.
pub(crate) struct DirectAudio {
    tower: AudioTower,
    sizes: Vec<Size>,
    /// Brings layer `i`'s weights to the layer programs.
    fetch: Vec<PreparedDag>,
    buffer: ResidentBuffer,
}

impl DirectAudio {
    /// Allocates the encoder and prepares its programs. The weights follow in [`Self::load`].
    pub(super) fn open(session: &mut DagSession, kernels_dir: &Path, tower: AudioTower) -> Result<Self> {
        let texts = TableTexts::load(&KERNELS, kernels_dir)?;
        let buffer = session.alloc_hbm_aligned(tower.hbm_split()?.iter().sum(), 4096)?;
        let (layouts, ..) = Layout::place(buffer.span(), &tower)?;
        let kernels = texts.stage(session)?;
        let mut fetch = Vec::new();
        for from in &layouts[0].layers {
            let nodes = copies(from.block, layouts[0].live.block)?;
            fetch.push(session.prepare(|_| Ok(nodes))?);
        }
        let mut sizes = Vec::new();
        for l in layouts {
            check_stop()?;
            let programs = [
                prepare(session, &kernels, Mode::Windows, &[], |b, g| enter(b, g, &tower, &l))?,
                prepare(session, &kernels, Mode::Windows, &[l.x], |b, g| layer(b, g, &tower, &l))?,
                prepare(session, &kernels, Mode::Windows, &[], |b, g| leave(b, g, &tower, &l))?,
            ];
            sizes.push(Size { layout: l, programs });
        }
        Ok(Self { tower, sizes, fetch, buffer })
    }

    fn put(&self, session: &mut DagSession, to: Span, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != to.bytes() {
            return Err(format!("an audio encoder upload of {} bytes for a buffer of {}", bytes.len(), to.bytes()).into());
        }
        direct_load::upload(session, self.buffer, to.address() - self.buffer.address(), bytes)
    }

    /// Uploads the checkpoint's encoder.
    pub(super) fn load(&self, session: &mut DagSession, store: &SafetensorsStore) -> Result<()> {
        let d = &self.tower.d;
        let l = &self.sizes[0].layout;
        for (i, layer) in l.layers.iter().enumerate() {
            check_stop()?;
            for (kind, &to) in LAYER_WEIGHTS.iter().zip(&layer.weights) {
                self.put(session, to, &pack_weight(store, d, &format!("A{i}_{kind}"))?)?;
            }
            let bound = |p: &str, end: &str| -> std::result::Result<f32, String> {
                let v = pack_weight(store, d, &format!("A{i}_{p}_{end}"))?;
                Ok(bf16_to_f32(u16::from_le_bytes([v[0], v[1]])))
            };
            let range = |p: &str, input: bool| match (d.clipped, input) {
                (false, _) => Ok([f32::NEG_INFINITY, f32::INFINITY]),
                (true, true) => Ok([bound(p, "imin")?, bound(p, "imax")?]),
                (true, false) => Ok([bound(p, "omin")?, bound(p, "omax")?]),
            };
            self.put(session, layer.bounds, &bounds_table(range).map_err(|e| format!("layer {i}: {e}"))?)?;
        }
        let e = &l.ends;
        for (to, name) in [(e.norms[0], "A_c0_g"), (e.norms[1], "A_c1_g"), (e.enter, "A_inproj_W"), (e.leave, "A_out_W"), (e.bias, "A_out_b")] {
            self.put(session, to, &pack_weight(store, d, name)?)?;
        }
        self.put(session, e.taps, &taps_of_channels(&pack_weight(store, d, "A_c0_W")?))?;
        // outputs a product makes beside the ones it is for are zero
        for (to, name) in [(e.stage, "A_c1_W"), (e.project, "A_proj_W")] {
            let mut bytes = pack_weight(store, d, name)?;
            bytes.resize(to.bytes() as usize, 0);
            self.put(session, to, &bytes)?;
        }
        Ok(())
    }

    /// The soft tokens of a clip's log-mel frames `[4 rows][mel]` (BF16), padded to the decoder's rows.
    // TODO(rusty-bends-overhaul): the frames behind the clip are zero, and rows 0 .. rows of the result
    // depend on the clip's frames alone.
    pub(super) fn run(&self, session: &mut DagSession, frames: &[u16]) -> Result<Vec<u16>> {
        let width = self.tower.frame() as usize;
        let rows = frames.len() / width;
        let size = self.sizes.iter().find(|s| rows <= s.layout.rows as usize).filter(|_| rows > 0 && frames.len() == rows * width);
        self.run_at(session, size.ok_or_else(|| format!("an audio clip of {} values for an encoder of {} rows of {width}", frames.len(), self.tower.rows))?, frames)
    }

    /// [`Self::run`] on the programs of `size`, which hold the clip.
    fn run_at(&self, session: &mut DagSession, size: &Size, frames: &[u16]) -> Result<Vec<u16>> {
        let rows = frames.len() / self.tower.frame() as usize;
        let Size { layout: l, programs: [enter, layer, leave] } = size;
        let mut bytes: Vec<u8> = frames.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes.resize(l.mel.bytes() as usize, 0);
        self.put(session, l.mel, &bytes)?;
        let layers = self.fetch.iter().flat_map(|fetch| std::iter::once(fetch).chain(layer));
        let programs: Vec<&PreparedDag> = enter.iter().chain(layers).chain(leave).collect();
        run_marked(session, &programs, true, "audio layers")?;
        let soft = rows_of(l.soft, self.tower.out, 2, 0, rows as u32)?;
        let raw = session.download_range(self.buffer, soft.address() - self.buffer.address(), soft.bytes())?;
        Ok(raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect())
    }

    /// Releases the programs, before the session closes.
    pub(super) fn release(self, session: &mut DagSession) {
        for program in self.sizes.into_iter().flat_map(|s| s.programs).flatten().chain(self.fetch) {
            let _ = session.release(program);
        }
    }
}

/// The first stage's weights `[channel][tap]` (BF16) as the kernel reads them: f32, a column of
/// channels a tap, in the lane order of a converted vector.
fn taps_of_channels(w: &[u8]) -> Vec<u8> {
    let at = |c: usize, i: usize| f32::from_bits(u32::from(u16::from_le_bytes([w[2 * (c * TAPS as usize + i)], w[2 * (c * TAPS as usize + i) + 1]])) << 16);
    let lanes = LANES as usize;
    // lane l of a column's first half is channel 2 l, of its second half channel 2 l + 1
    let channel = |l: usize| l % (lanes / 2) * 2 + l / (lanes / 2);
    (0..TAPS as usize).flat_map(|i| (0..lanes).map(move |l| (channel(l), i))).flat_map(|(c, i)| at(c, i).to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_audio::tests::frames;
    use crate::engine::direct_graph::tests::{told, Launches};
    use crate::engine::gemma4::audio::tests::E4B_AUDIO;
    use crate::fp8::f32_to_bf16_rne;
    use std::cell::RefCell;

    fn tower(clip: u64) -> AudioTower {
        AudioTower::new(frames(750).dims, clip, 2560).unwrap()
    }

    fn layouts(t: &AudioTower) -> Vec<Layout> {
        let arena = Arena::hbm(0x1001_6000_8000_0000, t.hbm_split().unwrap().iter().sum()).unwrap();
        Layout::place(arena.backing(), t).unwrap().0
    }

    /// Every launch meets its kernel's contract, at every size, and every product the matrix engine's.
    #[test]
    fn an_encoder_has_its_programs() {
        let t = tower(750);
        assert_eq!(t.sizes(), [128, 256, 384, 512, 768]);
        for l in layouts(&t) {
            let count = |build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>| {
                let all = Launches { table: &KERNELS, all: RefCell::default() };
                let mut g = Graph::default();
                build(&Bind::Host(&all), &mut g).unwrap_or_else(|e| panic!("{} rows: {e}", l.rows));
                let tiles = |n: &g2cf_exec::packets::dag::Node| match &n.op {
                    Operation::Gemm(g) => g.tile_count(),
                    Operation::Fp32(g) => g.tile_count(),
                    _ => 0,
                };
                let launches = all.all.borrow().len();
                (launches, g.nodes.iter().map(tiles).sum::<u32>(), g.nodes.iter().skip(1).filter(|n| n.after.is_empty()).count())
            };
            let (front, body, back) = (count(&|b, g| enter(b, g, &t, &l)), count(&|b, g| layer(b, g, &t, &l)), count(&|b, g| leave(b, g, &t, &l)));
            eprintln!("{} rows: {front:?} {body:?} {back:?}", l.rows);
            // all but a program's first operation wait for another
            assert_eq!([(front.0, front.2), (body.0, body.2), (back.0, back.2)], [(3, 0), (12, 0), (1, 0)]);
        }
        let [weights, scratch] = t.hbm_split().unwrap();
        eprintln!("weights {weights} scratch {scratch}");
        assert!(weights < 700 << 20 && scratch < 300 << 20, "{weights} {scratch}");
    }

    /// The programs of the encoder that was qualified on the card, for the longest clip. A change here
    /// needs that again.
    #[test]
    fn the_qualified_encoder_keeps_its_programs() {
        let t = tower(750);
        let of = |l: &Layout| {
            let one = |what: &str, build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>| told(&KERNELS, Mode::Windows, what, build);
            one("enter", &|b, g| enter(b, g, &t, l)) + &one("layer", &|b, g| layer(b, g, &t, l)) + &one("leave", &|b, g| leave(b, g, &t, l))
        };
        let all: String = layouts(&t).iter().map(of).collect();
        assert_eq!(&crate::synapse::recipe_cache::sha256_hex(all.as_bytes())[..16], "09373c62ef6f23bd");
    }

    /// The bytes of a size's buffers are its own but for the live layer and the weights.
    #[test]
    fn the_buffers_of_a_size_do_not_overlap() {
        for l in layouts(&tower(300)) {
            let mut all = vec![l.mel, l.taps, l.dense, l.x, l.attended, l.post, l.mixed, l.sum, l.normed, l.soft, l.live.block];
            all.extend(l.stages.iter().chain(&l.residual).chain(&l.h).chain(l.feed.as_flattened()).chain(&l.qkv).chain(&l.gated).chain(&l.convolved));
            all.extend(l.layers.iter().map(|x| x.block));
            let e = l.ends;
            all.extend([e.taps, e.norms[0], e.norms[1], e.stage, e.enter, e.leave, e.bias, e.project]);
            for (i, a) in all.iter().enumerate() {
                assert!(a.address().is_multiple_of(128) && all[..i].iter().all(|b| !a.overlaps(*b)), "{i}");
            }
            for layer in l.layers.iter().chain([&l.live]) {
                let offset = |s: Span| s.address() - layer.block.address();
                assert_eq!(layer.weights.len(), LAYER_WEIGHTS.len());
                assert_eq!((offset(layer.bounds), offset(layer.of("post_W"))), (offset_of(&l.live, l.live.bounds), offset_of(&l.live, l.live.of("post_W"))));
            }
        }
    }

    fn offset_of(layer: &Layer, s: Span) -> u64 {
        s.address() - layer.block.address()
    }

    #[test]
    fn encoders_without_a_layout_are_refused_with_the_reason() {
        let dims = |from: &str, to: &str| G4aDims::from_config_json(&E4B_AUDIO.replace(from, to), 128).unwrap();
        let d = dims("", "");
        assert!(AudioTower::new(d, 0, 2560).is_err());
        assert!(AudioTower::new(d, 1024, 2560).is_ok());
        assert!(AudioTower::new(d, 1025, 2560).unwrap_err().contains("1025 (--audio-max-tokens)"));
        for bad in [AudioTower::new(d, 750, 2432), AudioTower::new(d, 750, 2600), AudioTower::new(G4aDims { out: 3200, ..d }, 750, 2560)] {
            assert!(bad.unwrap_err().contains("no on-card layout"));
        }
    }

    /// Every kernel reads the bounds of the projections it stands between.
    #[test]
    fn the_table_holds_each_projections_bounds() {
        const NAMES: [&str; 10] = ["f1a", "f1b", "q", "k", "v", "post", "ls", "le", "f2a", "f2b"];
        // every bound its own number
        let own = |p: &str, input: bool| {
            let p = if input && ["k", "v"].contains(&p) { "q" } else { p };
            let v = 1.0 + NAMES.iter().position(|n| *n == p).unwrap() as f32 + if input { 0.5 } else { 0.0 };
            [-v, v]
        };
        let table = bounds_table(|p, input| Ok(own(p, input))).unwrap();
        let read: Vec<f32> = table.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        assert_eq!(read.len(), 64);
        let pairs = |at: u32, n: usize| -> Vec<[f32; 2]> { read.as_chunks::<2>().0[at as usize..][..n].to_vec() };
        let (i, o, free) = (|p| own(p, true), |p| own(p, false), [f32::NEG_INFINITY, f32::INFINITY]);
        assert_eq!(pairs(HEADS, 4), [o("q"), o("k"), o("v"), i("post")]);
        assert_eq!(pairs(ATTENDED, 2), [o("post"), i("ls")]);
        assert_eq!(pairs(GATED, 2), [o("ls"), free]);
        assert_eq!(pairs(CONVOLVED, 2), [free, i("le")]);
        assert_eq!(pairs(MIXED, 2), [o("le"), i("f2a")]);
        assert_eq!([pairs(FEEDS[0][0], 2), pairs(FEEDS[0][1], 2)], [[o("f1a"), i("f1b")], [o("f1b"), i("q")]]);
        assert_eq!([pairs(FEEDS[1][0], 2), pairs(FEEDS[1][1], 2)], [[o("f2a"), i("f2b")], [o("f2b"), free]]);
        assert_eq!(pairs(ENTERED, 1), [i("f1a")]);
        let e = bounds_table(|p, input| Ok(if input && p == "v" { [-9.0, 9.0] } else { own(p, input) })).unwrap_err();
        assert!(e.contains("queries, keys and values"), "{e}");
        assert!(bounds_table(|_, _| Ok([1.0, 2.0])).unwrap_err().contains("zero"));
        assert!(bounds_table(|_, _| Ok(free)).is_ok());
    }

    #[test]
    fn the_first_stages_taps_lie_in_lane_order() {
        let w: Vec<u8> = (0..128).flat_map(|c| (0..9).map(move |i| f32_to_bf16_rne((c * 2 + i % 2) as f32))).flat_map(u16::to_le_bytes).collect();
        let got: Vec<f32> = taps_of_channels(&w).as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        assert_eq!(got.len(), 9 * 128);
        for i in 0..9 {
            for l in 0..64 {
                let of = |c: usize| (c * 2 + i % 2) as f32;
                assert_eq!((got[i * 128 + l], got[i * 128 + 64 + l]), (of(2 * l), of(2 * l + 1)));
            }
        }
    }
    /// The encoder on the card against the rows of `tests/data/audio/make_encoder_refs.py`. Needs
    /// `GAUDIUM_G4A_MODEL`, `GAUDIUM_G4A_REFS` (a directory of clips `<name>.wav`, those with a
    /// reference beside it in `<name>.bf16`), `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_audio_matches_a_reference() {
        use crate::engine::direct_vit::card_tests::{cosines, path, with_room};
        use crate::engine::gemma4::audio::{audio_model, clip_from_wav};
        use std::time::Instant;
        let (model, refs, kernels) = (path("GAUDIUM_G4A_MODEL"), path("GAUDIUM_G4A_REFS"), path("GAUDIUM_KERNELS"));
        let (d, budget) = audio_model(&model, 750).unwrap().unwrap();
        let n = u32::try_from(d.dec_hid).unwrap().next_multiple_of(128);
        let tower = AudioTower::new(d, budget.clip_tokens, n).unwrap();
        let store = SafetensorsStore::open(&model).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(&refs).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "wav")).collect();
        files.sort();
        assert!(!files.is_empty(), "no clip");
        let mut lowest = 1f64;
        with_room(&model, tower.hbm_split().unwrap().iter().sum(), false, |session, live| {
            let before = session.free_command_pages();
            let encoder = DirectAudio::open(session, &kernels, tower).unwrap();
            eprintln!("{} command pages", before - session.free_command_pages());
            encoder.load(session, &store).unwrap();
            live.set_phase("prefill", "encoding audio clips");
            for file in &files {
                let wav = std::fs::read(file).unwrap();
                let ms = |t0: Instant| t0.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let features = clip_from_wav(&d, &budget, &wav).unwrap();
                let mel = ms(t0);
                let mut frames: Vec<u16> = features.mel.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                frames.resize(features.tokens * d.row_values() as usize, 0);
                let mut took = vec![];
                let mut rows = vec![];
                for i in 0..6 {
                    let t0 = Instant::now();
                    let again = encoder.run(session, &frames).unwrap();
                    took.push(format!("{:.2}", ms(t0)));
                    assert!(i == 0 || rows == again, "two runs of one clip differ");
                    rows = again;
                }
                eprintln!("{}: {} soft tokens, log-mel on the host {mel:.2} ms, the encoder {} ms", file.display(), features.tokens, took.join(" "));
                // the programs of every size give the same rows
                for size in encoder.sizes.iter().filter(|s| features.tokens <= s.layout.rows as usize) {
                    let mut best = f64::MAX;
                    let mut again = vec![];
                    for _ in 0..4 {
                        let t0 = Instant::now();
                        again = encoder.run_at(session, size, &frames).unwrap();
                        best = best.min(ms(t0));
                    }
                    let c = cosines(&again, &rows, n as usize);
                    eprintln!("   on the programs of {} rows: {best:.2} ms, cosine lowest {:.6}, same bits {}", size.layout.rows, c[1], again == rows);
                    lowest = lowest.min(c[0]);
                }
                let bytes = |rows: &[u16]| rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
                std::fs::write(file.with_extension("got"), bytes(&rows)).unwrap();
                let Ok(want) = std::fs::read(file.with_extension("bf16")) else { continue };
                let want: Vec<u16> = want.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
                let c = cosines(&rows, &want, n as usize);
                eprintln!("   cosine mean {:.6} lowest {:.6}", c[0], c[1]);
                if c[0] < 0.99 {
                    // the rows in front of every layer and behind the last, to see where they part
                    std::fs::write(file.with_extension("stages"), bytes(&encoder.stages(session, &frames))).unwrap();
                }
                lowest = lowest.min(c[0]);
            }
            encoder.release(session);
        });
        assert!(lowest > 0.99, "{lowest}");
    }

    impl DirectAudio {
        /// The rows in front of the first layer and behind each layer, one program at a time.
        fn stages(&self, session: &mut DagSession, frames: &[u16]) -> Vec<u16> {
            self.run(session, frames).unwrap();
            let rows = frames.len() / self.tower.frame() as usize;
            let s = self.sizes.iter().find(|s| rows <= s.layout.rows as usize).unwrap();
            let x = rows_of(s.layout.x, self.tower.width(), 2, 0, rows as u32).unwrap();
            let mut out = Vec::new();
            let mut read = |session: &mut DagSession, programs: &[&PreparedDag]| {
                run_marked(session, programs, true, "audio stage").unwrap();
                let raw = session.download_range(self.buffer, x.address() - self.buffer.address(), x.bytes()).unwrap();
                out.extend(raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)));
            };
            read(session, &s.programs[0].iter().collect::<Vec<_>>());
            for fetch in &self.fetch {
                read(session, &std::iter::once(fetch).chain(&s.programs[1]).collect::<Vec<_>>());
            }
            out
        }
    }
}

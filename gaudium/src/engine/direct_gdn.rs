//! The gated DeltaNet recurrence of a prompt tile, shared by the Direct model families, with its
//! products by the matrix engines.
//!
//! `kernels/tpc/gdn_grid.h` defines the arithmetic: positions are cut into chunks of 64 from
//! position 0 on, and every sum is a chain in a stated order. The vector cores compute whole steps
//! of up to 64 rows that way (`gdn_grid_gaudi2.c`). Here the matrix engines take the sums over
//! channels, in the FP32 type that adds in that order, and the vector cores what depends on the row
//! before (`gdn_chunks_gaudi2.c`). Both leave the same bits, so a prompt may be read in tiles of any
//! size.
use crate::engine::{
    direct_abi::{pin, Pinned},
    direct_graph::{exact, rows_space, Result, Take},
};
use g2cf_exec::{
    arena::Span,
    packets::{dag::Operation, PacketError},
    tpc::{
        Element::{F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};

pub(crate) mod graph;

/// Rows of the narrowest tile whose products the matrix engines take. Such tiles hold whole pairs of
/// chunks, so each starts in the slot of an even one.
pub(crate) const WIDE: u64 = 128;
/// Rows from which on a tile is never padded.
pub(crate) const FULL: u64 = 512;
/// Positions of a chunk.
pub(crate) const CHUNK: u32 = 64;
/// Channels of a head.
const N: u32 = 128;

/// One operation of a tile.
pub(crate) enum Step {
    Product(Operation),
    /// A kernel, its operands and scalars.
    Kernel(Pinned, Vec<Tensor>, Vec<u32>),
}

/// The recurrence of one tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    /// Heads of k and q.
    heads: u32,
    /// Value heads of each: the state is one of these.
    repeat: u32,
    chunks: u32,
    /// Every chunk has scratch of its own ([`Self::apart`]).
    apart: bool,
}

/// What a tile reads and writes. `HV` = value heads, `n` = chunks, all FP32, the widths of a row first.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    /// The k rows of a chunk, then its q rows, for each value head: `{128, 128, HV, n}`.
    pub kq: Span,
    /// The same for each key head: `{128, 128, HK, n}`.
    pub of_key: Span,
    /// The k rows alone: `{128, 64, HK, n}`.
    pub k: Span,
    /// `{128, 64, HV, n}`.
    pub v: Span,
    /// The gates g and beta, `{64, 64 n}`, a lane per value head.
    pub eg: Span,
    pub beta: Span,
    /// The state in front of the tile and the one behind it: `{128, 128, HV}`.
    pub from: Span,
    pub to: Span,
    /// `{128, HV, 64 n}`.
    pub o: Span,
    /// Where a tile whose last rows are padding leaves its unfinished chunk (`None`: it is full).
    pub end: Option<End>,
}

/// The end of a prompt inside a tile. The rows of the unfinished chunk go where the steps of up to 64
/// rows look for them, and `Layer::to` gets the state in front of that chunk.
#[derive(Clone, Copy, Debug)]
pub(crate) struct End {
    /// Two words. The second: how many rows are the prompt's, 0: all.
    pub slot: Span,
    /// The pending rows of an even and an odd chunk: `{64, 256, HK, 2}` and `{64, 192, HV, 2}`.
    pub keys: Span,
    pub rows: Span,
}

/// What a tile keeps for itself.
struct Work {
    /// C, then R, of each key head: `{64, 128, HK, n}`.
    cr: Span,
    /// Their products with E: `{64, 64, HV, n}`.
    wc: Span,
    wr: Span,
    /// The last row of E times k: `{128, 64, HV, n}`.
    ek: Span,
    /// beta with a lane per row: `{64, HV, n}`.
    beta: Span,
    /// A, then B: `{128, 128, HV, n}`.
    ab: Span,
    d: Span,
    y: Span,
    /// Z of one chunk, and the states between two chunks: `{128, 128, HV}`, one or [`Tile::sets`] of
    /// them behind each other.
    z: Span,
    states: Span,
}

impl Tile {
    /// A tile of `rows` rows whose position is a multiple of 64.
    // TODO(rusty-bends-overhaul): whole chunks, and every stack of products is one the matrix
    // engines take: at most 256 members, or a multiple of 8 up to 1,024.
    pub(crate) fn new(heads: u32, repeat: u32, rows: u32) -> Result<Self> {
        let chunks = rows / CHUNK;
        let stack = heads * repeat * chunks;
        if !rows.is_multiple_of(CHUNK) || !matches!(repeat, 2 | 3) || !heads.is_multiple_of(8) || !(1..=1024).contains(&stack) {
            return Err(format!("no recurrence of {rows} rows with {heads} x {repeat} heads").into());
        }
        Ok(Self { heads, repeat, chunks, apart: false })
    }

    /// The same tile with scratch of its own for every chunk, for a program that writes no byte twice.
    pub(crate) fn apart(self) -> Self {
        Self { apart: true, ..self }
    }

    /// How many Z, and how many states between two chunks, a tile keeps.
    const fn sets(self) -> [u32; 2] {
        // (a tile of one chunk has no state in between, and a part is never empty)
        if self.apart { [self.chunks, if self.chunks > 2 { self.chunks - 1 } else { 1 }] } else { [1, 2] }
    }

    const fn values(self) -> u32 {
        self.heads * self.repeat
    }

    /// Bytes a tile keeps for itself while its program runs.
    pub(crate) fn work_bytes(self) -> u64 {
        let (heads, values, n) = (u64::from(self.heads), u64::from(self.values()), u64::from(self.chunks));
        let half = 4 * 128 * 64;
        // (cr, wc and wr are half as wide)
        let sets = self.sets();
        n * (heads * half + values * (half / 2 * 2 + half + 4 * 64 + 2 * half + 2 * half)) + (sets[0] + sets[1]) as u64 * values * 2 * half
    }

    fn work(self, all: Span) -> Result<Work> {
        let (heads, values, n) = (self.heads, self.values(), self.chunks);
        let mut t = Take { from: all, used: 0 };
        let mut take = |width: u32, rows: u32| t.take(width, rows, 4);
        Ok(Work {
            cr: take(CHUNK, 2 * CHUNK * heads * n)?,
            wc: take(CHUNK, CHUNK * values * n)?,
            wr: take(CHUNK, CHUNK * values * n)?,
            ek: take(N, CHUNK * values * n)?,
            beta: take(CHUNK, values * n)?,
            ab: take(N, 2 * CHUNK * values * n)?,
            d: take(N, CHUNK * values * n)?,
            y: take(N, CHUNK * values * n)?,
            z: take(N, N * values * self.sets()[0])?,
            states: take(N, N * values * self.sets()[1])?,
        })
    }

    /// The operations of a tile, in order. `work`: [`Self::work_bytes`] of its own. No other byte is
    /// written twice than those of [`Self::rewritten`], so one program may hold several tiles.
    // TODO(rusty-bends-overhaul): every operation reads what the definition states and what an
    // earlier one wrote: chunk j the state behind chunk j - 1, and no state is written while a
    // chunk still reads it.
    pub(crate) fn lower(self, t: &Layer, work: Span) -> Result<Vec<Step>> {
        let (heads, values, n) = (self.heads, self.values(), self.chunks);
        let w = self.work(work)?;
        // chunk j of a stack
        let at = |s: Span, j: u32| s.subspan(s.bytes() / u64::from(n) * u64::from(j), s.bytes() / u64::from(n));
        let one = 4 * u64::from(N * N * values);
        let [zs, between] = self.sets();
        let z = |j: u32| w.z.subspan(one * u64::from(j % zs), one);
        // the state behind chunk j
        let behind = |j: u32| w.states.subspan(one * u64::from(j % between), one);
        let mut out = vec![product(heads * n, [N, N, CHUNK], false, BLayout::Nk, [t.of_key, t.k, w.cr])?];
        let views: &[(Span, &[u32])] = &[
            (t.eg, &[64, CHUNK * n]),
            (t.beta, &[64, CHUNK * n]),
            (w.cr, &[CHUNK, 2 * CHUNK, heads, n]),
            (t.of_key, &[N, 2 * CHUNK, heads, n]),
            (w.wc, &[CHUNK, CHUNK, values, n]),
            (w.wr, &[CHUNK, CHUNK, values, n]),
            (w.ek, &[N, CHUNK, values, n]),
            (w.beta, &[CHUNK, values, n]),
        ];
        out.push(launch(if self.repeat == 2 { &COEF_PAIRS } else { &COEF }, views, vec![heads], heads * n)?);
        for j in 0..n {
            let from = if j == 0 { t.from } else { behind(j - 1)? };
            let to = if j + 1 == n { t.to } else { behind(j)? };
            let z = z(j)?;
            let (kq, wc, ek, beta, v) = (at(t.kq, j)?, at(w.wc, j)?, at(w.ek, j)?, at(w.beta, j)?, at(t.v, j)?);
            let (ab, d) = (at(w.ab, j)?, at(w.d, j)?);
            out.push(product(values, [N; 3], false, BLayout::Kn, [kq, from, ab])?);
            let views: &[(Span, &[u32])] = &[
                (wc, &[CHUNK, CHUNK, values]),
                (ab, &[N, 2 * CHUNK, values]),
                (v, &[N, CHUNK, values]),
                (beta, &[CHUNK, values]),
                (d, &[N, CHUNK, values]),
            ];
            out.push(launch(&ROWS, views, vec![], values / 2)?);
            out.push(product(values, [N, CHUNK, N], true, BLayout::Kn, [ek, d, z])?);
            let state: &[u32] = &[N, N, values];
            out.push(match t.end.filter(|_| j + 1 == n) {
                None => launch(&NEXT, &[(from, state), (wc, &[CHUNK, CHUNK, values]), (z, state), (to, state)], vec![], 4 * values)?,
                Some(end) => {
                    if !self.apart || n < 2 {
                        return Err("a padded tile keeps the state behind every chunk".into());
                    }
                    let views: &[(Span, &[u32])] = &[
                        (t.from, state),
                        (w.states, &[N, N, values, n - 1]),
                        (wc, &[CHUNK, CHUNK, values]),
                        (z, state),
                        (t.k, &[N, CHUNK, heads, n]),
                        (w.d, &[N, CHUNK, values, n]),
                        (t.eg, &[64, CHUNK * n]),
                        (end.slot, &[2]),
                        (to, state),
                        (end.keys, &[CHUNK, 256, heads, 2]),
                        (end.rows, &[CHUNK, 192, values, 2]),
                    ];
                    launch(&LAST, views, vec![n, self.repeat], 4 * values)?
                }
            });
        }
        out.push(product(values * n, [CHUNK, CHUNK, N], false, BLayout::Kn, [w.wr, w.d, w.y])?);
        let views: &[(Span, &[u32])] = &[
            (w.wc, &[CHUNK, CHUNK, values, n]),
            (w.ab, &[N, 2 * CHUNK, values, n]),
            (w.y, &[N, CHUNK, values, n]),
            (t.o, &[N, values, CHUNK * n]),
        ];
        out.push(launch(&OUT, views, vec![values], values * n)?);
        Ok(out)
    }

    /// The bytes of `work` that a tile may write more than once, unless its chunks are [`Self::apart`].
    pub(crate) fn rewritten(self, work: Span) -> Result<Span> {
        let w = self.work(work)?;
        Ok(work.subspan(w.z.address() - work.address(), work.address() + work.bytes() - w.z.address())?)
    }
}

/// `c = a b` for a stack of `count` matrices, each element a chain in the order of K.
fn product(count: u32, shape: [u32; 3], transposed: bool, layout: BLayout, [a, b, c]: [Span; 3]) -> Result<Step> {
    let [m, k, n] = shape;
    let view = |s: Span, stride: u32| Fp32Matrix::new(s.address(), s.bytes(), stride);
    let stride = if layout == BLayout::Kn { n } else { k };
    let make = if transposed { DenseF32Batch::transposed_a } else { DenseF32Batch::new };
    let op = make(count, shape, layout, view(a, if transposed { m } else { k }), view(b, stride), view(c, n))?;
    Ok(Step::Product(Operation::DenseF32(op.strict())))
}

/// `points` index points of a kernel, split over the cores.
fn launch(kernel: &Kernel, views: &[(Span, &[u32])], scalars: Vec<u32>, points: u32) -> Result<Step> {
    let space = rows_space(points);
    let tensors = views.iter().map(|&(s, d)| Tensor::dense(s, d)).collect::<std::result::Result<Vec<_>, _>>()?;
    let spec = KernelSpec { text_sha384: kernel.pin, operands: kernel.operands, scalar_words: scalars.len(), validate: kernel.validate };
    (spec.validate)(&tensors, &scalars, &space).map_err(|e| format!("{}: {e}", kernel.file))?;
    Ok(Step::Kernel(Pinned { file: kernel.file, spec, scalars: &[], space }, tensors, scalars))
}

/// A kernel text and the contract of its launches, which take their size from their operands.
struct Kernel {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Checked,
}

const COEF: Kernel = Kernel {
    file: "gdn_coef_gaudi2.o",
    pin: pin("c1bc54e28fb3f724b4c70583784a3fd39971f0ac14f981cd5caa19105955f003c9037a501bd5f8ff0abcdab122c76829"),
    operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Output(F32), Output(F32), Output(F32), Output(F32)],
    validate: |t, s, sp| coef(3, t, s, sp),
};
/// [`COEF`] for two value heads a key head.
const COEF_PAIRS: Kernel = Kernel {
    file: "gdn_coef_k16r2_gaudi2.o",
    pin: pin("38d89176907678d5865b925c131c85f8300ad2be7f773829497602052aa1985bb5b8d0740a4c46fc4d42aedca16608ef"),
    validate: |t, s, sp| coef(2, t, s, sp),
    ..COEF
};
const ROWS: Kernel = Kernel {
    file: "gdn_rows_gaudi2.o",
    pin: pin("b6550fd2b97ec15893139f5aa17e6d6ffc6a24555d943959c90ec6317861e323a503b9e41bce6c9ee569313c25ed028d"),
    operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: rows,
};
const NEXT: Kernel = Kernel {
    file: "gdn_next_gaudi2.o",
    pin: pin("807a67b56a5d4ed1af266cc05c8d82e620bebf8f2d07cf15de352b68d4346f9036667e6fb37e963c8da1503525ff6ebe"),
    operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: next,
};
/// [`NEXT`] of a tile's last chunk where the prompt may end in any of them.
const LAST: Kernel = Kernel {
    file: "gdn_last_gaudi2.o",
    pin: pin("ebefaa8b6a2dcaf1e7035079d3173484751ccb4c6e69b70f4c4f7a0bf369c73af12cde22c549f356134386b390ad05f7"),
    operands: &[
        Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Output(F32), Output(F32), Output(F32),
    ],
    validate: last,
};
const OUT: Kernel = Kernel {
    file: "gdn_out_gaudi2.o",
    pin: pin("bae98107fef84ac3e6f521a7a6cf0fb2954c8307e03f24116facbd0fc2c3019bfaf82053df5f415a2efa0ffb78f8e84f"),
    operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
    validate: out,
};

/// Whether `file` is a kernel of a tile's recurrence.
pub(crate) fn is_kernel(file: &str) -> bool {
    [COEF, COEF_PAIRS, ROWS, NEXT, LAST, OUT].iter().any(|k| k.file == file)
}

type Checked = std::result::Result<(), PacketError>;

/// The size of operand `i`.
fn size(t: &[Tensor], i: usize) -> std::result::Result<[u32; 5], PacketError> {
    Ok(t.get(i).ok_or(PacketError::Job)?.size)
}

// TODO(rusty-bends-overhaul): point i is key head i mod HK of chunk i / HK. It reads those rows of eg,
// beta, cr and kq and writes its value heads' rows of the outputs, each once.
fn coef(repeat: u32, t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_, _, heads, n, _] = size(t, 2)?;
    let values = heads * repeat;
    if s != [heads] || values > 64 {
        return Err(PacketError::Job);
    }
    let gate = [64, CHUNK * n];
    let half = [CHUNK, CHUNK, values, n];
    let dims: &[(_, &[u32])] = &[
        (F32, &gate),
        (F32, &gate),
        (F32, &[CHUNK, 2 * CHUNK, heads, n]),
        (F32, &[N, 2 * CHUNK, heads, n]),
        (F32, &half),
        (F32, &half),
        (F32, &[N, CHUNK, values, n]),
        (F32, &[CHUNK, values, n]),
    ];
    exact(t, dims, 4, [heads * n, 1], sp)
}

// TODO(rusty-bends-overhaul): point i is the value heads 2 i and 2 i + 1 of a chunk and writes their
// 64 rows of d once.
fn rows(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_, _, values, ..] = size(t, 0)?;
    if !s.is_empty() || !values.is_multiple_of(2) {
        return Err(PacketError::Job);
    }
    let dims: &[(_, &[u32])] =
        &[(F32, &[CHUNK, CHUNK, values]), (F32, &[N, 2 * CHUNK, values]), (F32, &[N, CHUNK, values]), (F32, &[CHUNK, values]), (F32, &[N, CHUNK, values])];
    exact(t, dims, 1, [values / 2, 1], sp)
}

// TODO(rusty-bends-overhaul): point i writes 32 rows of one value head's state once.
fn next(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_, _, values, ..] = size(t, 0)?;
    let state = [N, N, values];
    if !s.is_empty() {
        return Err(PacketError::Job);
    }
    exact(t, &[(F32, &state), (F32, &[CHUNK, CHUNK, values]), (F32, &state), (F32, &state)], 1, [4 * values, 1], sp)
}

// TODO(rusty-bends-overhaul): point i writes 32 rows of one value head's state once, and of the slot of
// the chunk the prompt ends in a quarter of that head's pending rows, or nothing when it ends with it.
fn last(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [[_, _, values, ..], [_, _, heads, n, _]] = [size(t, 0)?, size(t, 4)?];
    if n < 2 || !matches!(s, [chunks, repeat] if *chunks == n && heads.checked_mul(*repeat) == Some(values)) || values > 64 {
        return Err(PacketError::Job);
    }
    let state = [N, N, values];
    let dims: &[(_, &[u32])] = &[
        (F32, &state),
        (F32, &[N, N, values, n - 1]),
        (F32, &[CHUNK, CHUNK, values]),
        (F32, &state),
        (F32, &[N, CHUNK, heads, n]),
        (F32, &[N, CHUNK, values, n]),
        (F32, &[64, CHUNK * n]),
        (I32, &[2]),
        (F32, &state),
        (F32, &[CHUNK, 256, heads, 2]),
        (F32, &[CHUNK, 192, values, 2]),
    ];
    exact(t, dims, 8, [4 * values, 1], sp)
}

// TODO(rusty-bends-overhaul): point i is value head i mod HV of chunk i / HV and writes its 64 rows of
// o once.
fn out(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Checked {
    let [_, _, values, n, _] = size(t, 0)?;
    if s != [values] {
        return Err(PacketError::Job);
    }
    let dims: &[(_, &[u32])] =
        &[(F32, &[CHUNK, CHUNK, values, n]), (F32, &[N, 2 * CHUNK, values, n]), (F32, &[N, CHUNK, values, n]), (F32, &[N, values, CHUNK * n])];
    exact(t, dims, 1, [values * n, 1], sp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        direct_load::upload,
        direct_vit::card_tests::{path, time, with_room},
    };
    use g2cf_exec::{
        arena::Arena,
        kernel::Kernel as Object,
        packets::dag::Node,
        runtime::dag::{DagSession, PreparedDag},
        tpc::{Authenticated, Cache},
    };
    use std::{collections::BTreeMap, path::Path};

    const TILES: [(u32, u32, u32); 8] = [(16, 2, 64), (16, 2, 128), (16, 2, 256), (16, 2, 512), (16, 3, 64), (16, 3, 128), (16, 3, 256), (16, 3, 512)];

    /// The buffers of a tile.
    fn layer(t: Tile, all: &mut Take, from: Span) -> Result<Layer> {
        let (heads, values, n) = (t.heads, t.values(), t.chunks);
        let mut take = |width: u32, rows: u32| all.take(width, rows, 4);
        Ok(Layer {
            kq: take(N, 2 * CHUNK * values * n)?,
            of_key: take(N, 2 * CHUNK * heads * n)?,
            k: take(N, CHUNK * heads * n)?,
            v: take(N, CHUNK * values * n)?,
            eg: take(64, CHUNK * n)?,
            beta: take(64, CHUNK * n)?,
            from,
            to: take(N, N * values)?,
            o: take(N, values * CHUNK * n)?,
            end: None,
        })
    }

    /// The places for the rows of a chunk that a prompt ends in.
    fn end(t: Tile, all: &mut Take) -> End {
        let mut take = |width: u32, rows: u32| all.take(width, rows, 4).unwrap();
        End { slot: take(2, 1), keys: take(CHUNK, 512 * t.heads), rows: take(CHUNK, 384 * t.values()) }
    }

    fn room(bytes: u64) -> Take {
        Take { from: Arena::hbm(0x1001_6000_8000_0000, bytes.next_multiple_of(4096)).unwrap().backing(), used: 0 }
    }

    /// The bytes an operation reads, and those it writes.
    fn uses(step: &Step) -> [Vec<Span>; 2] {
        match step {
            Step::Product(Operation::DenseF32(m)) => {
                let [a, b, c] = m.matrix_spans().map(|(at, bytes)| {
                    let base = at & !0xFFF;
                    let page = Arena::hbm(base, (at - base + bytes).next_multiple_of(4096)).unwrap().backing();
                    page.subspan(at - base, bytes).unwrap()
                });
                [vec![a, b], vec![c]]
            }
            Step::Product(_) => panic!("another product"),
            Step::Kernel(p, args, _) => {
                let part = |out: bool| args.iter().zip(p.spec.operands).filter(|(_, o)| matches!(o, Output(_)) == out).map(|(t, _)| t.buffer).collect();
                [part(false), part(true)]
            }
        }
    }

    /// A tile takes exactly the bytes it states, each part of its own, and every launch passes its
    /// contract. An operation reads what the tile was given or what one operation before it wrote,
    /// and only scratch that says so is written again, whole.
    #[test]
    fn the_operations_of_a_tile_fit_their_kernels_and_read_what_was_written() {
        let forms = [(false, false), (true, false), (true, true)];
        for (t, (apart, padded)) in TILES.iter().flat_map(|&(h, r, rows)| forms.map(|a| (Tile::new(h, r, rows).unwrap(), a))) {
            let t = if apart { t.apart() } else { t };
            let mut all = room(1 << 30);
            let from = all.take(N, N * t.values(), 4).unwrap();
            let mut l = layer(t, &mut all, from).unwrap();
            l.end = padded.then(|| end(t, &mut all));
            let work = all.from.subspan(all.used, t.work_bytes()).unwrap();
            if padded && t.chunks < 2 {
                assert!(t.lower(&l, work).is_err(), "a padded tile of one chunk");
                continue;
            }
            assert!(!padded || Tile { apart: false, ..t }.lower(&l, work).is_err(), "a padded tile without its states");
            let w = t.work(work).unwrap();
            assert_eq!(w.states.address() + w.states.bytes(), work.address() + work.bytes(), "{t:?}");
            assert!(t.work(work.subspan(0, work.bytes() - 128).unwrap()).is_err());
            let steps = t.lower(&l, work).unwrap();
            assert_eq!(steps.len() as u32, 4 * t.chunks + 4);
            let again = t.rewritten(work).unwrap();
            let given: Vec<Span> = [l.kq, l.of_key, l.k, l.v, l.eg, l.beta, l.from].into_iter().chain(l.end.map(|e| e.slot)).collect();
            let mut met: Vec<(Span, bool)> = Vec::new();
            for (i, step) in steps.iter().enumerate() {
                let [reads, writes] = uses(step);
                for r in reads {
                    // (a stack that was written chunk by chunk is read whole)
                    let written: u64 = {
                        let mut parts: Vec<Span> = met.iter().filter(|(s, wrote)| *wrote && r.contains(*s)).map(|m| m.0).collect();
                        parts.sort_by_key(|s| s.address());
                        parts.dedup();
                        parts.iter().map(|s| s.bytes()).sum()
                    };
                    let part = met.iter().any(|(s, wrote)| *wrote && s.contains(r));
                    assert!(given.contains(&r) || given.iter().any(|g| g.contains(r)) || part || written == r.bytes(), "{t:?}: {i} reads what nothing wrote");
                    met.push((r, false));
                }
                for out in writes {
                    let old: Vec<_> = met.iter().filter(|(s, _)| s.overlaps(out)).collect();
                    assert!(old.is_empty() || !apart && again.contains(out) && old.iter().all(|(s, _)| *s == out), "{t:?}: {i} writes over what is in use");
                    met.push((out, true));
                }
            }
            // what the tile leaves is written
            let left = l.end.map(|e| [e.keys, e.rows]);
            assert!([l.to, l.o].iter().chain(left.iter().flatten()).all(|out| met.contains(&(*out, true))));
        }
        for (heads, repeat, rows) in [(16, 2, 0), (16, 2, 96), (16, 4, 64), (4, 2, 64), (16, 2, 64 * 33)] {
            assert!(Tile::new(heads, repeat, rows).is_err(), "{heads} {repeat} {rows}");
        }
    }

    /// The vector cores' form of the same tile over q, k, v `{128, HV, T}`, both gates and the state
    /// in front: the state behind and the result.
    fn vector_form(repeat: u32, rows: u32, s: &[Span; 8]) -> Step {
        const WIDE: Kernel = Kernel {
            file: "gdn_grid_wide_gaudi2.o",
            pin: pin("2994fa16afc8efcf81a2fad547fb43e8b223bf37602ef0da19727d62b428a2bad5d98beb242f2f30fe9107e781411cc2"),
            operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Output(F32), Output(F32)],
            validate: |_, _, _| Ok(()),
        };
        const WIDE_PAIRS: Kernel = Kernel {
            file: "gdn_grid_wide_k16r2_gaudi2.o",
            pin: pin("aef73216eda58cbcf55404869b6696cb9992e2f7e3a6ed3fe2a3eb3e16c0001344c9545053bd8101b6af237844c97da3"),
            ..WIDE
        };
        let values = 16 * repeat;
        let (row, state, gate) = ([N, values, rows], [N, N, values], [64, rows]);
        let dims: [&[u32]; 8] = [&row, &row, &row, &gate, &gate, &state, &state, &row];
        let views: Vec<(Span, &[u32])> = s.iter().copied().zip(dims).collect();
        launch(if repeat == 2 { &WIDE_PAIRS } else { &WIDE }, &views, vec![rows], 16).unwrap()
    }

    /// The form that replies are computed with, over the same rows in steps of `per_step`: it keeps the
    /// two states, the keys and the pending rows (`kept`) in place. Position 0 is the first row, and the
    /// state in front lies in the first of the two.
    fn decode_form(repeat: u32, rows: u32, per_step: u32, s: &[Span; 8], kept: [Span; 3], cursors: Span) -> Vec<Step> {
        const ONE: Kernel = Kernel {
            file: "gdn_grid_k16r2_gaudi2.o",
            pin: pin("971c6de2b6b561564e679dc9b4e9ae593ee2313fd0a68b546dd873c2ecba78d4af7eb0e0ab77dc841e7ecd8b2dc856f5"),
            operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32), Input(I32), Output(F32), Output(F32), Output(F32), Output(F32)],
            validate: |_, _, _| Ok(()),
        };
        const TILE: Kernel = Kernel {
            file: "gdn_grid_tile_k16r2_gaudi2.o",
            pin: pin("e412c142e4a75f8267c617898c46a80be7710f65e35017a2538d110ff840f47a92728b519c81e290aee4b1d441d785c0"),
            ..ONE
        };
        const ONE_OF_ANY: Kernel = Kernel {
            file: "gdn_grid_gaudi2.o",
            pin: pin("965128eee38207fc12fcdf152fa005d554ad064345d0f93081c2e2d25c8aba6d18708647063c21a49572d155b3a227d6"),
            ..ONE
        };
        const TILE_OF_ANY: Kernel = Kernel {
            file: "gdn_grid_tile_gaudi2.o",
            pin: pin("280fed7be531dfb001942a4e72339a6f865ec7474a3518a57998d0bb7e30419815cbb46de504bdff5e90fbceb232859f"),
            ..ONE
        };
        let [one, tile] = if repeat == 2 { [&ONE, &TILE] } else { [&ONE_OF_ANY, &TILE_OF_ANY] };
        let values = 16 * repeat;
        let [state, keys, pending] = kept;
        (0..rows / per_step)
            .map(|i| {
                let part = |s: Span| s.subspan(s.bytes() / u64::from(rows / per_step) * u64::from(i), s.bytes() / u64::from(rows / per_step)).unwrap();
                let row: &[u32] = &[N, values, per_step];
                let gate: &[u32] = &[64, per_step];
                // (the word behind the last position is 0: no row is padding)
                let word = |at: u32| cursors.subspan(u64::from(at) * 128, 4).unwrap();
                let views: [(Span, &[u32]); 11] = [
                    (part(s[0]), row),
                    (part(s[1]), row),
                    (part(s[2]), row),
                    (part(s[3]), gate),
                    (part(s[4]), gate),
                    (word(i * per_step), &[1]),
                    (word(rows), &[1]),
                    (state, &[N, N, values, 2]),
                    (keys, &[CHUNK, 256, 16, 2]),
                    (pending, &[CHUNK, 192, values, 2]),
                    (part(s[7]), row),
                ];
                launch(if per_step > 16 { tile } else { one }, &views, vec![per_step], 16).unwrap()
            })
            .collect()
    }

    /// One program of `steps`, with the kernels of `dir`. `chained`: each waits for the one before.
    fn program(session: &mut DagSession, dir: &Path, steps: &[Step], reuse: &[Span], chained: bool) -> PreparedDag {
        let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
            .iter()
            .filter_map(|s| if let Step::Kernel(p, ..) = s { Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap()))) } else { None })
            .collect();
        let texts: BTreeMap<&str, Authenticated<'_>> =
            files.iter().map(|(&file, (p, bytes))| (file, p.spec.authenticate(Object::elf(bytes, ".text").unwrap()).unwrap())).collect();
        let staged: BTreeMap<&str, _> = texts.iter().map(|(&file, k)| (file, session.stage_kernel(k).unwrap())).collect();
        session
            .prepare_tiled_windows_reusing(reuse, |b| {
                let nodes = steps.iter().enumerate().map(|(i, step)| {
                    let op = match step {
                        Step::Product(op) => op.clone(),
                        Step::Kernel(p, args, scalars) => Operation::Tpc(b.tpc_launch(staged[p.file], &texts[p.file], args, scalars, p.space, Cache::Prefetch)?),
                    };
                    Ok(Node { op, after: if chained { i.checked_sub(1).into_iter().collect() } else { vec![] } })
                });
                b.with_tiled_reuse(nodes.collect::<Result<Vec<_>>>()?, reuse)
            })
            .unwrap()
    }

    /// How the state and the result of another form differ from the matrix form's, by key head.
    fn differences(what: &str, ours: &[Vec<u32>; 2], theirs: &[Vec<u32>; 2]) -> Vec<String> {
        let mut out = Vec::new();
        for (part, x, y) in [("state", &ours[0], &theirs[0]), ("result", &ours[1], &theirs[1])] {
            assert_eq!(x.len(), y.len());
            let values = ours[0].len() >> 14;
            let head = |i: usize| if part == "state" { i >> 14 } else { (i >> 7) % values };
            let mut heads: BTreeMap<usize, (usize, usize, String)> = BTreeMap::new();
            for (i, (&a, &b)) in x.iter().zip(y).enumerate().filter(|(_, (a, b))| a != b) {
                let of = heads.entry(head(i)).or_insert_with(|| (0, 0, format!("element {i}: {a:#010x} {b:#010x}")));
                of.0 += 1;
                of.1 += usize::from((a | b) << 1 != 0);
            }
            eprintln!("{} {what}: {part}, {} numbers", if heads.is_empty() { "SAME BITS" } else { "DIFFERENT" }, x.len());
            out.extend(heads.iter().map(|(h, (all, more, first))| format!("{what}: {part} of value head {h}: {all} differ, {more} in more than a zero's sign; {first}")));
        }
        out.iter().for_each(|w| eprintln!("  {w}"));
        out
    }

    struct Draw(u64);

    impl Draw {
        fn next(&mut self, mid: f32, span: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            mid + span * ((self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0)
        }

        fn many(&mut self, count: u32, mid: f32, span: f32) -> Vec<f32> {
            (0..count).map(|_| self.next(mid, span)).collect()
        }
    }

    /// What the rows of one tile of two chunks hold, as the card test lays them out.
    struct Rows {
        /// `{128, 128, 16, 2}`: the k rows of a chunk and key head, then its q rows.
        of_key: Vec<f32>,
        /// `{128, 64, 32, 2}`.
        v: Vec<f32>,
        /// `{64, 128}`.
        eg: Vec<f32>,
        beta: Vec<f32>,
        /// `{128, 128, 32}`.
        state: Vec<f32>,
    }

    /// Factors of a chain, multiples of 2^-74, whose products lie on either side of the smallest normal
    /// number, 2^-126 = 2^22 2^-148, or next to it.
    fn edge(i: u32) -> f32 {
        const PARTS: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 2047.0, 2048.0, 2049.0, 4095.0, 4194303.0, 4194304.0, 4194305.0, 16777215.0, (1u64 << 50) as f32, (1u64 << 63) as f32,
            16777215.0 * (1u64 << 50) as f32, 16777216.0 * (1u64 << 50) as f32,
        ];
        PARTS[(i % 16) as usize] * 2f32.powi(-74) * [1.0, -1.0][(i / 16 % 2) as usize]
    }

    /// `x` as the kernels round what becomes a factor of a chain.
    fn on_grid(x: f32) -> f32 {
        const C: f32 = 3.0 / (1u64 << 51) as f32;
        (x + C) - C
    }

    /// Rows that take every chain of the definition past the smallest normal number. In the first
    /// chunk, key heads 0 to 6 have one product of two [`edge`] values in each B, A, C, R, Y, X and Z,
    /// in this order, and leave it in the result or the state. The even value heads hold just that; the
    /// odd one of B adds a second product of a few 2^-148 against the first. The other heads hold dense
    /// chains of that size, as does all of the second chunk.
    fn edge_rows() -> Rows {
        let mut draw = Draw(1);
        // a number of `mid` exponent, give or take `by`, of either sign
        let mut small = |mid: i32, by: f32| {
            let e = (mid + draw.next(0.0, by + 0.99) as i32) as f32;
            let m = draw.next(1.5, 0.4999);
            if draw.next(0.0, 1.0) < 0.0 { -m * e.exp2() } else { m * e.exp2() }
        };
        let (n, rows) = (128usize, 128usize);
        let mut r = Rows { of_key: vec![0.0; n * 128 * 16 * 2], v: vec![0.0; n * 64 * 32 * 2], eg: vec![1.0; 64 * rows], beta: vec![1.0; 64 * rows], state: vec![0.0; n * n * 32] };
        for chunk in 0..2 {
            for kh in 0..16 {
                if chunk == 0 && kh < 7 {
                    continue;
                }
                // products of two numbers near 2^-63, with rows of v below the grid or on it
                let own = if kh < 12 { -118 } else { -63 };
                let at = (chunk * 16 + kh) * 128 * n;
                r.of_key[at..at + 128 * n].iter_mut().for_each(|x| *x = on_grid(small(-63, 6.0)));
                for h in [2 * kh, 2 * kh + 1] {
                    let at = (chunk * 32 + h) * 64 * n;
                    r.v[at..at + 64 * n].iter_mut().for_each(|x| *x = small(own, 6.0));
                    if chunk == 0 {
                        r.state[h * n * n..(h + 1) * n * n].iter_mut().for_each(|x| *x = on_grid(small(-63, 6.0)));
                    }
                    for t in 64 * chunk..64 * (chunk + 1) {
                        r.eg[64 * t + h] = 1.0 - small(-7, 5.0).abs();
                        r.beta[64 * t + h] = 0.5 + small(-9, 6.0);
                    }
                }
            }
        }
        // the first chunk's k and q rows of a key head
        let k = |kh: usize, t: usize, c: usize| (kh * 128 + t) * n + c;
        let q = |kh: usize, t: usize, c: usize| (kh * 128 + 64 + t) * n + c;
        let (state, v) = (|kh: usize, c: usize, i: usize| (2 * kh * n + c) * n + i, |kh: usize, t: usize, i: usize| (2 * kh * 64 + t) * n + i);
        for t in 0..64usize {
            let f = edge(t as u32);
            // (what makes d of a row its o)
            for kh in [1, 2, 5] {
                r.of_key[k(kh, t, 64 + t)] = 1.0;
                r.of_key[q(kh, t, 64 + t)] = 1.0;
            }
            // B: o = q S0
            r.of_key[q(0, t, 0)] = f;
            r.of_key[q(0, t, 1)] = 2f32.powi(-74);
            // A: d = -k S0, a channel per row
            r.of_key[k(1, t, t)] = f;
            // C and R: a row's product with the row whose d is 2^20 in this column
            r.of_key[k(2, t, 0)] = f;
            r.of_key[q(3, t, 0)] = f;
            if t < 32 {
                r.of_key[k(3, t, 0)] = f;
                // Y and X: the product of a row's R or C with d of one row
                r.of_key[k(4, t, t)] = 1.0;
                r.of_key[k(5, t, t)] = 1.0;
            } else {
                r.of_key[k(5, t, t - 32)] = f;
            }
            r.of_key[q(4, t, t % 32)] = f;
            // Z: k d, a channel per row
            r.of_key[k(6, t, t)] = f;
            for i in 0..n {
                let g = edge(i as u32 + 32 * (i as u32 / 32 % 2));
                r.state[state(1, t, i)] = g;
                if t < 32 {
                    let one = if i % 32 == t { 2f32.powi(20) } else { 0.0 };
                    r.v[v(2, t, i)] = one;
                    r.v[v(3, t, i)] = one;
                    r.v[v(4, t, i)] = g;
                    r.v[v(5, t, i)] = g;
                }
                r.v[v(6, t, i)] = g;
            }
        }
        for i in 0..n {
            r.state[state(0, 0, i)] = edge(i as u32);
            // B of head 1: a product near 2^-126, then one of 2^-148 to 2^-141 against it
            let sign = if i / 16 % 2 == 0 { 1.0 } else { -1.0 };
            r.state[n * n + i] = sign * [2048.0, 2049.0][i / 8 % 2] * 2f32.powi(-74);
            r.state[n * n + n + i] = -sign * [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 64.0, 128.0][i % 8] * 2f32.powi(-74);
        }
        r
    }

    /// Both forms of the recurrence over the same rows, bit for bit, and the time of each: tiles of
    /// 128 to 512 rows on their own and four of the widest in one program. Needs the card,
    /// `GAUDIUM_KERNELS`, `GAUDIUM_H6` and `GAUDIUM_MODEL` (for the dashboard's record alone).
    #[test]
    #[ignore = "needs the card"]
    fn card_both_forms_of_the_recurrence_leave_the_same_bits() {
        let dir = path("GAUDIUM_KERNELS");
        with_room(&path("GAUDIUM_MODEL"), 3 << 30, true, |session, live| {
            live.set_phase("prefill", "comparing the forms of the recurrence");
            let buffer = session.alloc_hbm_aligned((3 << 30) - (1 << 20), 4096).unwrap();
            let get = |session: &mut DagSession, s: Span| -> Vec<u32> {
                let raw = session.download_range(buffer, s.address() - buffer.address(), s.bytes()).unwrap();
                raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
            };
            let mut wrong = Vec::new();
            // (the first tile holds rows at the edge of the normal range)
            for (i, (heads, repeat, rows, tiles)) in
                [(16, 2, 128, 1), (16, 2, 128, 1), (16, 2, 256, 1), (16, 2, 512, 1), (16, 2, 512, 4), (16, 3, 128, 1), (16, 3, 512, 1), (16, 3, 512, 4)].into_iter().enumerate()
            {
                let planted = (i == 0).then(edge_rows);
                let t = Tile::new(heads, repeat, rows).unwrap();
                let values = t.values() as usize;
                let mut all = Take { from: buffer.span(), used: 0 };
                let mut draw = Draw(u64::from(rows + tiles + repeat));
                let put = |session: &mut DagSession, s: Span, v: &[f32]| {
                    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    assert_eq!(bytes.len() as u64, s.bytes());
                    upload(session, buffer, s.address() - buffer.address(), &bytes).unwrap();
                };
                let first = all.take(N, N * t.values(), 4).unwrap();
                let state = planted.as_ref().map_or_else(|| draw.many(N * N * t.values(), 0.0, 0.2), |p| p.state.clone());
                put(session, first, &state);
                let (mut from, mut from2) = (first, first);
                let (mut own, mut other) = (Vec::new(), Vec::new());
                for _ in 0..tiles {
                    let l = layer(t, &mut all, from).unwrap();
                    let work = all.from.subspan(all.used, t.work_bytes()).unwrap();
                    all.used += t.work_bytes();
                    // the k rows of a chunk and key head, then its q rows
                    let of_key = planted.as_ref().map_or_else(|| draw.many(N * 2 * CHUNK * heads * t.chunks, 0.0, 0.15), |p| p.of_key.clone());
                    let part = (N * CHUNK) as usize;
                    let (mut k, mut kq) = (Vec::new(), Vec::new());
                    for chunk in of_key.chunks_exact(2 * part * heads as usize) {
                        for head in chunk.chunks_exact(2 * part) {
                            k.extend_from_slice(&head[..part]);
                            (0..repeat).for_each(|_| kq.extend_from_slice(head));
                        }
                    }
                    let (v, eg, beta) = match &planted {
                        Some(p) => (p.v.clone(), p.eg.clone(), p.beta.clone()),
                        None => (
                            draw.many(N * CHUNK * t.values() * t.chunks, 0.0, 1.5),
                            // (one head forgets at once: its products of gates fall below the normal range)
                            (0..64 * rows).map(|i| if i % 64 == 1 { draw.next(0.1, 0.08) } else { draw.next(0.9, 0.0999) }).collect(),
                            draw.many(64 * rows, 0.45, 0.45),
                        ),
                    };
                    for (s, v) in [(l.kq, &kq), (l.of_key, &of_key), (l.k, &k), (l.v, &v), (l.eg, &eg), (l.beta, &beta)] {
                        put(session, s, v);
                    }
                    // the same rows as the vector cores take them: {128, HV, T}
                    let by_row = |stack: &[f32], rows_of: usize, first: usize| -> Vec<f32> {
                        let mut out = Vec::with_capacity(rows as usize * values * N as usize);
                        for r in 0..rows as usize {
                            for h in 0..values {
                                let at = (((r / 64) * values + h) * rows_of + first + r % 64) * N as usize;
                                out.extend_from_slice(&stack[at..at + N as usize]);
                            }
                        }
                        out
                    };
                    let mut rowwise = |session: &mut DagSession, stack: &[f32]| {
                        let s = all.take(N, t.values() * rows, 4).unwrap();
                        put(session, s, stack);
                        s
                    };
                    let q2 = rowwise(session, &by_row(&kq, 128, 64));
                    let k2 = rowwise(session, &by_row(&kq, 128, 0));
                    let v2 = rowwise(session, &by_row(&v, 64, 0));
                    let (to2, o2) = (all.take(N, N * t.values(), 4).unwrap(), all.take(N, t.values() * rows, 4).unwrap());
                    other.push([q2, k2, v2, l.eg, l.beta, from2, to2, o2]);
                    (from, from2) = (l.to, to2);
                    own.push((l, work));
                }
                let again: Vec<Span> = own.iter().map(|(_, work)| t.rewritten(*work).unwrap()).collect();
                let steps: Vec<Step> = own.iter().flat_map(|(l, work)| t.lower(l, *work).unwrap()).collect();
                let a = program(session, &dir, &steps, &again, false);
                let steps: Vec<Step> = other.iter().map(|s| vector_form(repeat, rows, s)).collect();
                let b = program(session, &dir, &steps, &[], false);
                let what = format!("{heads} x {repeat} heads, {tiles} x {rows} rows");
                eprintln!("{what}: {:?} completions, {} of the vector form", a.window_increments(), b.increments());
                eprintln!("{:?}", session.run(&a).unwrap());
                time(session, &format!("{what}, matrix form"), true, &|i| vec![&a; i]);
                time(session, &format!("{what}, matrix form, a wait at every window"), false, &|i| vec![&a; i]);
                time(session, &format!("{what}, vector form"), true, &|i| vec![&b; i]);
                for (i, ((l, _), o)) in own.iter().zip(&other).enumerate() {
                    let ours = [get(session, l.to), get(session, l.o)];
                    if !ours.iter().all(|x| x.iter().any(|&v| v != 0) && x.iter().all(|&v| f32::from_bits(v).is_finite())) {
                        wrong.push(format!("{what}, tile {i}: only zeros, or infinite"));
                    }
                    let theirs = [get(session, o[6]), get(session, o[7])];
                    wrong.extend(differences(&format!("{what}, tile {i}, vector form"), &ours, &theirs));
                    // the steps of a reply, over the same rows
                    for per_step in [1, 2, 4, 8, 16, 64] {
                        if rows != 128 {
                            break;
                        }
                        let kept = [(N, 2 * N * t.values()), (CHUNK, 2 * 256 * 16), (CHUNK, 2 * 192 * t.values())].map(|(w, n)| all.take(w, n, 4).unwrap());
                        let (cursors, result) = (all.take(32, rows + 1, 4).unwrap(), all.take(N, t.values() * rows, 4).unwrap());
                        put(session, kept[0], &[&state[..], &vec![1e3; state.len()]].concat());
                        put(session, kept[1], &vec![1e3; 64 * 2 * 256 * 16]);
                        put(session, kept[2], &vec![1e3; 64 * 2 * 192 * values]);
                        put(session, cursors, &(0..32 * (rows + 1)).map(|i| f32::from_bits(if i % 32 == 0 { i / 32 % rows } else { 0 })).collect::<Vec<_>>());
                        let steps = decode_form(repeat, rows, per_step, &[o[0], o[1], o[2], o[3], o[4], o[5], o[6], result], kept, cursors);
                        let again = buffer.span().subspan(kept[0].address() - buffer.address(), cursors.address() - kept[0].address()).unwrap();
                        let c = program(session, &dir, &steps, &[again], true);
                        session.run(&c).unwrap();
                        session.release(c).unwrap();
                        // (chunk 2 would read the first of the two states)
                        let theirs = [get(session, kept[0].subspan(0, l.to.bytes()).unwrap()), get(session, result)];
                        wrong.extend(differences(&format!("{what}, tile {i}, {per_step} rows a step"), &ours, &theirs));
                    }
                }
                session.release(a).unwrap();
                session.release(b).unwrap();
            }
            assert!(wrong.is_empty(), "{wrong:#?}");
        });
    }
}

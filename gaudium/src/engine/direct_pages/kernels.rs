//! The TPC kernels of paged prompt attention: pinned texts, their contracts and launches.
//!
//! The kernels take their geometry from the tensors and scalars of each launch, so one
//! pinned text serves every model family. Each contract below states what the reviewed
//! text touches for a given launch; a launch that breaks it is refused before staging.
use super::Error;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel as Elf,
    packets::PacketError,
    runtime::dag::{DagBinder, DagSession, StagedKernel},
    tpc::{
        Authenticated, Cache, Element,
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Launch,
        Operand::{self, Input, Output},
        Tensor,
    },
};
use std::path::Path;

/// One of the shared kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageKernel {
    /// Keys of a cache block copied into the row order of an interleaved value cache.
    Stage = 0,
    /// Scores to unnormalised weights, in place, keys as rows.
    Exp = 1,
    /// Partial value products added to the running sums.
    Fold = 2,
    /// Running sums to the normalised output, one row per query row.
    Finish = 3,
    /// Scores `[rows, keys]` to dense narrow weights `[live, keys]` and row sums `[live, boxes]`.
    ExpOut = 4,
}

const COUNT: usize = 5;

struct Def {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    scalars: usize,
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>,
}

use crate::engine::direct_abi::pin;

const DEFS: [Def; COUNT] = [
    Def {
        file: "attn_cols_stage_gaudi2.o",
        pin: pin("37ad85df2796b20494985b536065cea16d6f5337b2b503adc080fc67e672045b67a122707ea7605d9b8d17c91b8cb035"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16), Output(I32)],
        scalars: 0,
        validate: stage_contract,
    },
    Def {
        file: "attn_cols_exp_gaudi2.o",
        pin: pin("6679db9e862bd152d6b000a5119509fabd110681543bf0d16e741008b2f81aa053150d87212006b5fd2075be1a2d8f86"),
        operands: &[Input(I32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 8,
        validate: exp_contract,
    },
    Def {
        file: "attn_cols_fold_gaudi2.o",
        pin: pin("4444b6689ffa97bdc84e4182f0863309a2f2e6f1cb838b85e52992445178f1678c4bf63f11d14d9211d09bedb1692d9d"),
        operands: &[Input(F32), Output(F32)],
        scalars: 1,
        validate: fold_contract,
    },
    Def {
        file: "attn_cols_finish_gaudi2.o",
        pin: pin("6dda4341972adb9fce7ba8a8580734a7a12f369e81b401310f583e795a6b25d68ac4e45b7be50395504e33b41f649c63"),
        operands: &[Input(F32), Output(F32)],
        scalars: 0,
        validate: finish_contract,
    },
    Def {
        file: "attn_cols_exp_out_gaudi2.o",
        pin: pin("b9fbd2593fea397c364dc01ba70c94c742046a7ee9f7924b75f432e97cde1037f600c889806bde9f95d6ca80d4e1c373"),
        operands: &[Input(I32), Input(I32), Input(Bf16), Output(Bf16), Output(F32)],
        scalars: 8,
        validate: exp_out_contract,
    },
];

/// The dimensions of a dense view of exactly `rank` used dimensions, or `None`.
fn dims(t: &Tensor, el: Element, rank: usize) -> Option<[u32; 5]> {
    let d = t.size;
    let used = &d[..rank];
    let bytes = used.iter().try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)))?;
    (d[rank..].iter().all(|&s| s == 1)
        && t.buffer.address().is_multiple_of(CACHE_LINE)
        && bytes == t.buffer.bytes()
        && Tensor::dense(t.buffer, used).ok() == Some(*t))
    .then_some(d)
}

/// The index space covers exactly `grid` from its origin.
fn covers(space: &IndexSpace, grid: [u32; 5]) -> bool {
    space.base == [0; 5] && space.grid == grid
}

fn disjoint(a: &Tensor, b: &Tensor) -> bool {
    !a.buffer.overlaps(b.buffer)
}

fn ok(pass: bool) -> Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

// TODO(rusty-bends-overhaul): prove that the pinned stage text reads k and org, and writes
// ks and orgs, only inside these dense views for every launch this contract admits.
fn stage_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [k, org, ks, orgs] = t else { return Err(PacketError::Job) };
    let (Some(kd), Some(od), Some(sd), Some(pd)) =
        (dims(k, Bf16, 3), dims(org, I32, 1), dims(ks, Bf16, 3), dims(orgs, I32, 1))
    else {
        return Err(PacketError::Job);
    };
    ok(scalars.is_empty()
        && kd == sd
        && kd[0].is_multiple_of(128)
        && kd[1].is_multiple_of(128)
        && od[0] == 64
        && pd[0] == 64
        && covers(space, [kd[1] / 128, kd[2], 1, 1, 1])
        && disjoint(k, ks)
        && disjoint(org, orgs)
        && disjoint(k, orgs)
        && disjoint(org, ks)
        && disjoint(ks, orgs))
}

/// Scalar words of [`PageKernel::Exp`], in the order of the kernel's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpArgs {
    /// Rows per token block (a power of two): row `r` is token `r % block` of it.
    pub(crate) block: u32,
    /// The block's first token in the tile.
    pub(crate) first_token: u32,
    /// The program's key (or ring slot) in row 0 of the scores.
    pub(crate) key_offset: u32,
    /// 0 = causal only; `W` = a row also sees no key older than `W - 1` positions.
    pub(crate) window: u32,
    /// 0 = keys in position order; `N` = the key's row is its ring slot, position mod `N`.
    pub(crate) ring: u32,
    /// Rows of the tile.
    pub(crate) tile: u32,
    /// Keys interleaved within 128-key blocks, as [`PageKernel::Stage`] writes them.
    pub(crate) interleaved: bool,
}

impl ExpArgs {
    /// The scalar words of a launch whose boxes take `box_keys` keys each.
    pub(crate) fn words(self, box_keys: u32) -> [u32; 8] {
        [
            self.block,
            self.first_token,
            self.key_offset,
            self.window,
            self.ring,
            self.tile,
            u32::from(self.interleaved),
            box_keys,
        ]
    }
}

/// Keys per box of an exp launch over `keys` keys: at most one box per core, and a
/// multiple of eight keys, so that a box takes every 128-key block eight keys at a time.
// TODO(rusty-bends-overhaul): exp_box(k) > 0, exp_box(k) % 8 == 0 and sum_rows(k) <= CORES.
pub(crate) const fn exp_box(keys: u32) -> u32 {
    box_edge(keys, CORES).next_multiple_of(8)
}

/// Rows of row sums an exp launch over `keys` keys writes: one per box.
pub(crate) const fn sum_rows(keys: u32) -> u32 {
    keys.div_ceil(exp_box(keys))
}

/// TPC cores a launch may spread over.
pub(crate) const CORES: u32 = 24;

fn exp_common(rows: u32, live: u32, keys: u32, sum_rows_dim: u32, scalars: &[u32], space: &IndexSpace) -> Result<bool, PacketError> {
    let &[block, first_token, key_offset, window, ring, tile, interleaved, box_keys] = scalars else {
        return Err(PacketError::Job);
    };
    let end = key_offset.checked_add(keys).ok_or(PacketError::Job)?;
    Ok(rows.is_multiple_of(128)
        && rows <= 16384
        && live != 0
        && live.is_multiple_of(128)
        && live <= rows
        && box_keys != 0
        && space.box_size == [box_keys, 1, 1, 1, 1]
        && sum_rows_dim == keys.div_ceil(box_keys)
        && block.is_power_of_two()
        && block <= live
        && first_token.is_multiple_of(block)
        && first_token < tile
        && (1..=16384).contains(&tile)
        && interleaved <= 1
        && (interleaved == 0 || (key_offset.is_multiple_of(128) && keys.is_multiple_of(128)))
        && end <= 1 << 30
        // the kernel compares 16-bit lane tokens against d + window
        && window <= 16384
        && (ring == 0 || (ring.is_multiple_of(128) && end <= ring && tile <= ring && window <= ring))
        && covers(space, [keys, 1, 1, 1, 1]))
}

// TODO(rusty-bends-overhaul): prove that the pinned exp text reads word 0 of cursor and
// origin, rewrites exactly the rows of s inside its index space (whole 128-lane vectors of
// a row count that is a multiple of 128) and writes sums row `first key / box_keys` of each
// box, for every launch this contract admits; that the boxes of an admitted launch write
// every row of sums exactly once; and that its 16-bit lane arithmetic cannot wrap.
fn exp_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [cursor, origin, s, sums] = t else { return Err(PacketError::Job) };
    let (Some(_), Some(_), Some(sd), Some(ud)) =
        (dims(cursor, I32, 1), dims(origin, I32, 1), dims(s, Bf16, 2), dims(sums, F32, 2))
    else {
        return Err(PacketError::Job);
    };
    ok(sd[0] == ud[0]
        && exp_common(sd[0], ud[0], sd[1], ud[1], scalars, space)?
        && disjoint(cursor, s)
        && disjoint(origin, s)
        && disjoint(cursor, sums)
        && disjoint(origin, sums)
        && disjoint(s, sums))
}

// TODO(rusty-bends-overhaul): prove that attn_cols_exp_out reads only rows 0..live <= rows
// from s and writes dense p ([live, keys]) and sums ([live, boxes]) inside their dense views.
fn exp_out_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [cursor, origin, s, p, sums] = t else { return Err(PacketError::Job) };
    let (Some(_), Some(_), Some(sd), Some(pd), Some(ud)) =
        (dims(cursor, I32, 1), dims(origin, I32, 1), dims(s, Bf16, 2), dims(p, Bf16, 2), dims(sums, F32, 2))
    else {
        return Err(PacketError::Job);
    };
    ok(pd[1] == sd[1]
        && pd[0] == ud[0]
        && exp_common(sd[0], pd[0], sd[1], ud[1], scalars, space)?
        && disjoint(cursor, p)
        && disjoint(origin, p)
        && disjoint(s, p)
        && disjoint(cursor, sums)
        && disjoint(origin, sums)
        && disjoint(s, sums)
        && disjoint(p, sums))
}

// TODO(rusty-bends-overhaul): prove that the pinned fold text reads part and rewrites acc
// only inside these dense views (256-row main loop plus 128-row tail) for every admitted launch.
fn fold_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [part, acc] = t else { return Err(PacketError::Job) };
    let (Some(pd), Some(ad)) = (dims(part, F32, 4), dims(acc, F32, 3)) else {
        return Err(PacketError::Job);
    };
    ok(matches!(scalars, [0 | 1])
        && pd[..3] == ad[..3]
        && ad[0] != 0
        && ad[0].is_multiple_of(128)
        && covers(space, [ad[1], ad[2], 1, 1, 1])
        && disjoint(part, acc))
}

// TODO(rusty-bends-overhaul): prove that the pinned finish text reads acc (D channels, then
// at least one row of row sums) and writes out only inside these dense views.
fn finish_contract(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let [acc, out] = t else { return Err(PacketError::Job) };
    let (Some(ad), Some(od)) = (dims(acc, F32, 3), dims(out, F32, 3)) else {
        return Err(PacketError::Job);
    };
    ok(scalars.is_empty()
        && od[0] != 0
        && od[0].is_multiple_of(128)
        && ad[1] > od[0]
        && od[1] == ad[0]
        && od[2] == ad[2]
        && ad[0].is_multiple_of(128)
        && covers(space, [ad[0] / 64, ad[2], 1, 1, 1])
        && disjoint(acc, out))
}

/// The kernel files, read from one directory.
pub(crate) struct PageTexts {
    files: [Vec<u8>; COUNT],
}

impl PageTexts {
    pub(crate) fn load(dir: &Path) -> Result<Self, Error> {
        let mut files: [Vec<u8>; COUNT] = Default::default();
        for (def, slot) in DEFS.iter().zip(&mut files) {
            let bytes = std::fs::read(dir.join(def.file)).map_err(|e| format!("load {}: {e}", def.file))?;
            if bytes.is_empty() || bytes.len() > 2 << 20 {
                return Err(format!("invalid kernel size of {}", def.file).into());
            }
            *slot = bytes;
        }
        let texts = Self { files };
        for i in 0..COUNT {
            texts.authenticate(i)?;
        }
        Ok(texts)
    }

    fn authenticate(&self, i: usize) -> Result<Authenticated<'_>, Error> {
        let def = &DEFS[i];
        KernelSpec {
            text_sha384: def.pin,
            operands: def.operands,
            scalar_words: def.scalars,
            validate: def.validate,
        }
        .authenticate(Elf::elf(&self.files[i], ".text")?)
        .map_err(|e| format!("authenticate {}: {e}", def.file).into())
    }

    /// Upload the kernels to the card.
    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<PageKernels<'_>, Error> {
        let mut code = Vec::with_capacity(COUNT);
        let mut handles = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            let k = self.authenticate(i)?;
            handles.push(session.stage_kernel(&k)?);
            code.push(k);
        }
        Ok(PageKernels { code, handles })
    }
}

/// The staged kernels of one session.
pub(crate) struct PageKernels<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
}

/// An index space over `grid` from its origin, in boxes of `bx`.
pub(crate) fn space(grid: [u32; 2], bx: [u32; 2]) -> IndexSpace {
    IndexSpace {
        base: [0; 5],
        grid: [grid[0], grid[1], 1, 1, 1],
        box_size: [bx[0], bx[1], 1, 1, 1],
        first_tpc: 0,
    }
}

/// The smallest box edge that splits `n` items among at most `parts` boxes.
pub(crate) const fn box_edge(n: u32, parts: u32) -> u32 {
    let edge = n.div_ceil(if parts == 0 { 1 } else { parts });
    if edge == 0 { 1 } else { edge }
}

impl PageKernels<'_> {
    /// Bind one launch. `views` are the kernel's tensors in order, each a span with its
    /// dense dimensions.
    pub(crate) fn launch(
        &self,
        b: &DagBinder<'_>,
        kernel: PageKernel,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch, Error> {
        let i = kernel as usize;
        let tensors = views
            .iter()
            .map(|&(span, dims)| Tensor::dense(span, dims))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: {e}", DEFS[i].file))?;
        b.tpc_launch(self.handles[i], &self.code[i], &tensors, scalars, space, Cache::Prefetch)
            .map_err(|e| format!("bind {}: {e}", DEFS[i].file).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(address: u64, el: Element, dims: &[u32]) -> Tensor {
        let bytes = dims.iter().fold(el.bytes(), |p, &d| p * u64::from(d));
        let arena = g2cf_exec::arena::Arena::hbm(address, bytes.next_multiple_of(4096)).unwrap();
        Tensor::dense(arena.backing().subspan(0, bytes).unwrap(), dims).unwrap()
    }

    const A: u64 = 0x1001_6000_8000_0000;
    const B: u64 = A + (1 << 30);
    const C: u64 = A + (2 << 30);
    const D: u64 = A + (3 << 30);

    fn exp(rows: u32, keys: u32, args: ExpArgs, grid: u32) -> Result<(), PacketError> {
        exp_contract(
            &[view(A, I32, &[8]), view(B, I32, &[64]), view(C, Bf16, &[rows, keys]), view(D, F32, &[rows, sum_rows(keys)])],
            &args.words(exp_box(keys)),
            &space([grid, 1], [exp_box(grid), 1]),
        )
    }

    const PAGE: ExpArgs =
        ExpArgs { block: 64, first_token: 128, key_offset: 4096, window: 0, ring: 0, tile: 512, interleaved: true };
    const RING: ExpArgs =
        ExpArgs { block: 64, first_token: 0, key_offset: 0, window: 2048, ring: 2560, tile: 512, interleaved: true };

    #[test]
    fn exp_contract_admits_page_and_ring_launches() {
        assert_eq!(exp(1024, 4096, PAGE, 4096), Ok(()));
        assert_eq!(exp(1024, 2560, RING, 2560), Ok(()));
    }

    #[test]
    fn exp_contract_refuses_what_the_text_cannot_bound() {
        // rows that are not whole vectors, an index space that is not the keys
        assert!(exp(1056, 4096, PAGE, 4096).is_err());
        assert!(exp(1024, 4096, PAGE, 4095).is_err());
        assert!(exp(1024, 4096, PAGE, 4097).is_err());
        // a block that is not a power of two, a first token outside the tile
        assert!(exp(1024, 4096, ExpArgs { block: 48, ..PAGE }, 4096).is_err());
        assert!(exp(1024, 4096, ExpArgs { first_token: 512, ..PAGE }, 4096).is_err());
        // interleaved keys that do not start on a 128-key block; ring slots beyond the ring
        assert!(exp(1024, 4096, ExpArgs { key_offset: 64, ..PAGE }, 4096).is_err());
        assert!(exp(1024, 2560, ExpArgs { key_offset: 128, ..RING }, 2560).is_err());
        assert!(exp(1024, 2560, ExpArgs { window: 4096, ..RING }, 2560).is_err());
        // the scores may not hold a cursor
        let s = view(C, Bf16, &[1024, 4096]);
        let inside = view(C, I32, &[8]);
        let sums = view(D, F32, &[1024, 24]);
        let sp = space([4096, 1], [171, 1]);
        assert!(exp_contract(&[inside, view(B, I32, &[64]), s, sums], &PAGE.words(171), &sp).is_err());
        // one row of sums a box: boxes of another size than the scalar says, or a row too few
        let (cursor, origin) = (view(A, I32, &[8]), view(B, I32, &[64]));
        assert_eq!(exp_contract(&[cursor, origin, s, sums], &PAGE.words(171), &sp), Ok(()));
        // split-output narrow live rows (exp_out: s [512, K] -> dense p [live, K] + sums [live, NB])
        let narrow = ExpArgs { block: 1, first_token: 0, tile: 1, ..PAGE };
        let e_base = D + 0x0400_0000;
        let s512 = view(C, Bf16, &[512, 4096]);
        assert_eq!(exp_out_contract(&[cursor, origin, s512, view(D, Bf16, &[128, 4096]), view(e_base, F32, &[128, 24])], &narrow.words(171), &sp), Ok(()));
        assert_eq!(exp_out_contract(&[cursor, origin, s512, view(D, Bf16, &[256, 4096]), view(e_base, F32, &[256, 24])], &narrow.words(171), &sp), Ok(()));
        assert!(exp_out_contract(&[cursor, origin, s512, view(D, Bf16, &[640, 4096]), view(e_base, F32, &[640, 24])], &narrow.words(171), &sp).is_err());
        assert!(exp_out_contract(&[cursor, origin, s512, view(C, Bf16, &[128, 4096]), view(e_base, F32, &[128, 24])], &narrow.words(171), &sp).is_err());
        assert!(exp_contract(&[cursor, origin, s, sums], &PAGE.words(172), &sp).is_err());
        assert!(exp_contract(&[cursor, origin, s, view(D, F32, &[1024, 23])], &PAGE.words(171), &sp).is_err());
        assert!(exp_contract(&[cursor, origin, s, view(C, F32, &[1024, 24])], &PAGE.words(171), &sp).is_err());
    }

    #[test]
    fn every_sum_row_has_exactly_one_box() {
        for keys in [8u32, 100, 128, 2048, 2560, 4096, 8192, 16384] {
            let (edge, rows) = (exp_box(keys), sum_rows(keys));
            assert!(rows <= CORES && (rows - 1) * edge < keys && rows * edge >= keys, "{keys}");
            assert!(edge != 0 && edge % 8 == 0, "{keys}");
        }
    }

    #[test]
    fn stage_contract_needs_whole_blocks_and_separate_copies() {
        let k = view(A, Bf16, &[128, 2560, 2]);
        let ks = view(B, Bf16, &[128, 2560, 2]);
        let org = view(C, I32, &[64]);
        let orgs = view(D, I32, &[64]);
        let sp = space([20, 2], [2, 1]);
        assert_eq!(stage_contract(&[k, org, ks, orgs], &[], &sp), Ok(()));
        assert!(stage_contract(&[k, org, k, orgs], &[], &sp).is_err());
        assert!(stage_contract(&[k, org, ks, org], &[], &sp).is_err());
        assert!(stage_contract(&[k, org, ks, orgs], &[], &space([21, 2], [2, 1])).is_err());
        assert!(stage_contract(&[k, org, ks, orgs], &[1], &sp).is_err());
        let odd = view(A, Bf16, &[128, 2496, 2]);
        assert!(stage_contract(&[odd, org, view(B, Bf16, &[128, 2496, 2]), orgs], &[], &space([19, 2], [2, 1])).is_err());
    }

    #[test]
    fn fold_and_finish_contracts_tie_the_sums_to_their_views() {
        let part = view(A, F32, &[1024, 152, 16, 4]);
        let acc = view(B, F32, &[1024, 152, 16]);
        let sp = space([152, 16], [51, 2]);
        assert_eq!(fold_contract(&[part, acc], &[1], &sp), Ok(()));
        assert_eq!(fold_contract(&[part, acc], &[0], &sp), Ok(()));
        // 128-row fold tail (T=1 decode)
        let part128 = view(A, F32, &[128, 152, 2, 4]);
        let acc128 = view(B, F32, &[128, 152, 2]);
        assert_eq!(fold_contract(&[part128, acc128], &[1], &space([152, 2], [13, 1])), Ok(()));
        assert!(fold_contract(&[part, acc], &[2], &sp).is_err());
        assert!(fold_contract(&[part, acc], &[1], &space([128, 16], [43, 2])).is_err());
        assert!(fold_contract(&[view(A, F32, &[1024, 152, 8, 4]), acc], &[1], &sp).is_err());

        let out = view(C, F32, &[128, 1024, 16]);
        let sp = space([16, 16], [11, 1]);
        assert_eq!(finish_contract(&[acc, out], &[], &sp), Ok(()));
        assert!(finish_contract(&[acc, view(C, F32, &[129, 1024, 16])], &[], &sp).is_err());
        // no row of sums left
        assert!(finish_contract(&[view(B, F32, &[1024, 128, 16]), out], &[], &sp).is_err());
        assert!(finish_contract(&[acc, out], &[], &space([16, 8], [11, 1])).is_err());
        assert!(finish_contract(&[acc, acc], &[], &sp).is_err());
    }

    #[test]
    fn box_edges_keep_a_launch_within_the_cores() {
        for n in [1u32, 20, 129, 2560, 4096, 16384] {
            let edge = box_edge(n, CORES);
            assert!(n.div_ceil(edge) <= CORES, "{n}");
        }
    }
}

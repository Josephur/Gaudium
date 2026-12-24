//! The TPC kernels of the on-card vision encoder: pinned texts and the contract of every launch.
//!
//! The kernels take their geometry from the tensors of each launch, so one text serves every
//! tower. Each contract states what the reviewed text touches for a given launch.
use super::plan::{Form, Tower};
use crate::engine::direct_abi::{pin, TableKernel};
use crate::engine::direct_graph::exact;
#[cfg(test)]
use crate::engine::direct_graph::{rows_space, space, CORES};
use crate::engine::gemma4::direct::kernels::GATED_GELU;
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element,
        Element::{Bf16, F32, I32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};

/// Channels a head owns in the projections: a bf16 vector.
pub(super) const LANES: u32 = 128;
/// Widest residual stream `vit_residual` holds in its local memory.
pub(super) const MAX_WIDTH: u32 = 2560;

pub(super) const HEADS: usize = 0;
pub(super) const SOFTMAX: usize = 1;
pub(super) const JOIN: usize = 2;
pub(super) const RESIDUAL: usize = 3;
pub(super) const GELU: usize = 4;
/// The softmax for up to [`HELD_KEYS`] keys, of the layer forms whose table has it.
pub(super) const HELD_SOFTMAX: usize = 5;
/// The join of f32 results.
pub(super) const WIDE_JOIN: usize = 6;
/// Keys of a row whose exponentials fit the local memory of `vit_softmax_held`.
pub(super) const HELD_KEYS: u32 = 4096;

/// Values of a layer's table of bounds, pairs of a low and a high one ([`Tower::clips`]).
pub(super) const BOUNDS: u32 = 64;

/// The kernels of a tower's layers. All tables name the same step in the same place.
pub(super) fn table(t: &Tower) -> &'static [TableKernel] {
    match (t.form, t.clips) {
        (Form::PreNorm, _) => &KERNELS,
        (Form::Sandwich, false) => &SANDWICH,
        (Form::Sandwich, true) => &CLIPPED,
    }
}

const SOFTMAX_KERNEL: TableKernel = TableKernel {
    file: "vit_softmax_gaudi2.o",
    pin: pin("3c83eb6bc05b6e06a5d46018b123fb8e5ef23e461ee98fef849eaf4275d1b0ed7c2316e24ffe65d4e35f646408ff71a9"),
    operands: &[Input(F32), Input(I32), Output(Bf16)],
    scalars: 0,
    validate: softmax,
};

const JOIN_KERNEL: TableKernel = TableKernel {
    file: "vit_join_gaudi2.o",
    pin: pin("9262cc393c683f469a01c7fbfd17a102fc4b8c678784240d1d4f89673b4d06589660720792b235ba1c4b7015e6a07f92"),
    operands: &[Input(Bf16), Output(Bf16)],
    scalars: 0,
    validate: join,
};

const HELD_SOFTMAX_KERNEL: TableKernel = TableKernel {
    file: "vit_softmax_held_gaudi2.o",
    pin: pin("4bab1f4838659683eb812d1a2139df719842ab81284074998e916f3dccfec28275e131ad044892f696943ec9d723082c"),
    validate: held_softmax,
    ..SOFTMAX_KERNEL
};

const WIDE_JOIN_KERNEL: TableKernel = TableKernel {
    file: "vit_join_wide_gaudi2.o",
    pin: pin("36239fbe3cc55d2cf7275284a4cc523ce8dfe72aa228a511fb73ac6006396307467c192c4a8c2b257e059236317d8b1b"),
    operands: &[Input(F32), Output(Bf16)],
    validate: join_wide,
    ..JOIN_KERNEL
};

static SANDWICH: [TableKernel; 7] = [
    TableKernel {
        file: "vit_normheads_gaudi2.o",
        pin: pin("d871be9016be401046f7b50806d1be25c069805d653bbdfd136203a650689cd3fb648ec85bc5d36a68087bbed4d2d519"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
        scalars: 3,
        validate: normheads,
    },
    SOFTMAX_KERNEL,
    JOIN_KERNEL,
    TableKernel {
        file: "vit_sandwich_gaudi2.o",
        pin: pin("886a01933ad65d2c90dcf906600298bd3e1073b2b77381418b56fd920172676260e1e977856b7c48ae04075c0d607e05"),
        operands: &[Input(F32), Input(Bf16), Input(F32), Input(F32), Output(F32), Output(Bf16)],
        scalars: 1,
        validate: sandwich,
    },
    GATED_GELU,
    HELD_SOFTMAX_KERNEL,
    WIDE_JOIN_KERNEL,
];

/// [`SANDWICH`] of a tower with bounds. Every kernel that touches a projection's input or output reads
/// the layer's table behind its other inputs, and takes the first pair it wants as its last scalar.
static CLIPPED: [TableKernel; 7] = [
    TableKernel {
        file: "vit_normheads_clip_gaudi2.o",
        pin: pin("f3b053666177c0c3c47821204497ba83331a775208b85f8e345ac9dc7a72a7bee85acaa16a3d8418880dd98c2b00da6c"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: |t, s, sp| clipped(normheads, 3, 1, t, s, sp),
    },
    SOFTMAX_KERNEL,
    TableKernel {
        file: "vit_join_clip_gaudi2.o",
        pin: pin("ac3b38b7f133428a3010a67345c244b0f509e03c0efd77284ee21dea806795a42ad2ccdc91adcef696ce7ef0a79f7ffe"),
        operands: &[Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: |t, s, sp| clipped(join, 1, 1, t, s, sp),
    },
    TableKernel {
        file: "vit_sandwich_clip_gaudi2.o",
        pin: pin("2bc200c361e3a8fd4da41e54cde0d8b78b72026138a9cde7f47fa032d53a7cfa069caa94772d6144bb9aa660f7f00a10"),
        operands: &[Input(F32), Input(Bf16), Input(F32), Input(F32), Input(F32), Output(F32), Output(Bf16)],
        scalars: 2,
        validate: |t, s, sp| clipped(sandwich, 4, 2, t, s, sp),
    },
    TableKernel {
        file: "ga_gelu_clip_gaudi2.o",
        pin: pin("8946c6f30cc366db2ce44242a450e4e2a35d7fe5274de1685ff3d230d8bfe4caae8b0aa43940430d969ef112601f9bf6"),
        operands: &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: |t, s, sp| clipped(GATED_GELU.validate, 2, 3, t, s, sp),
    },
    HELD_SOFTMAX_KERNEL,
    TableKernel {
        file: "vit_join_wide_clip_gaudi2.o",
        pin: pin("8e150b8b723eeec8a13544f483ce15230d2541ba59b613885aadbf111436c315748aefef1b2ff7a8e7997936a073c503"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: |t, s, sp| clipped(join_wide, 1, 1, t, s, sp),
    },
];

static KERNELS: [TableKernel; 7] = [
    TableKernel {
        file: "vit_heads_gaudi2.o",
        pin: pin("b3d124c0e88b97c56e3e02037f850789b8d2a8ef47f35dd7a9e67450db00444b50a3eaea42cd1929e91fe4100585ef0b"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
        scalars: 2,
        validate: heads,
    },
    SOFTMAX_KERNEL,
    JOIN_KERNEL,
    TableKernel {
        file: "vit_residual_gaudi2.o",
        pin: pin("dc6548a867e9a65eeb0e91edea56992096750cc74b10ea3a024a7d9bfd00705f19a9ea492750430525527178557fd567"),
        operands: &[
            Input(F32),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Output(F32),
            Output(Bf16),
        ],
        scalars: 1,
        validate: residual,
    },
    TableKernel {
        file: "vit_gelu_gaudi2.o",
        pin: pin("dbf1df50932da6c5d12b107edb2c3e7c10d6f99ad2884c0f5cdcb7a1d1be68cd4044637fb589e3bbcf30eeaafa5538c1"),
        operands: &[Input(Bf16), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: gelu,
    },
    HELD_SOFTMAX_KERNEL,
    WIDE_JOIN_KERNEL,
];

fn lanes(n: u32) -> bool {
    n > 0 && n.is_multiple_of(LANES)
}

fn check(pass: bool) -> Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

// TODO(rusty-bends-overhaul): vit_heads reads y {128 H, N}, b {128 H}, cs {128, N} and writes every
// row of o {128, N, H} once; with rows = 1 the row map is a permutation of every 128 rows.
fn heads(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    check(s.len() == 2)?;
    split(t, s[1], |h| LANES * h, sp)
}

// TODO(rusty-bends-overhaul): vit_normheads touches what vit_heads does, with a weight w {128}.
fn normheads(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    check(s.len() == 3)?;
    split(t, s[2], |_| LANES, sp)
}

/// A projection split into heads; `beside` gives the width of its second operand.
fn split(t: &[Tensor], rows: u32, beside: impl Fn(u32) -> u32, sp: &IndexSpace) -> Result<(), PacketError> {
    let o = t.get(3).ok_or(PacketError::Job)?;
    let [_, n, h, ..] = o.size;
    check(lanes(n) && (1..=64).contains(&h) && rows <= 1)?;
    exact(
        t,
        &[(Bf16, &[LANES * h, n]), (F32, &[beside(h)]), (F32, &[LANES, n]), (Bf16, &[LANES, n, h])],
        1,
        [n, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): vit_softmax writes every lane of p {K, R}; it reads s {K, R} only
// inside each row's range, which the host keeps inside 0..K (`Ranges::push`).
fn softmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [k, r, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(k) && s.is_empty())?;
    exact(t, &[(F32, &[k, r]), (I32, &[2, r]), (Bf16, &[k, r])], 1, [r, 1], sp)
}

// TODO(rusty-bends-overhaul): vit_softmax_held touches what vit_softmax does and holds the
// exponentials of one row of K <= HELD_KEYS keys in its local memory (64 vectors).
fn held_softmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    check(t.first().is_some_and(|t| t.size[0] <= HELD_KEYS))?;
    softmax(t, s, sp)
}

// TODO(rusty-bends-overhaul): vit_join copies every vector of a {128, N, H} once.
fn join(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    join_of(Bf16, t, s, sp)
}

// TODO(rusty-bends-overhaul): vit_join_wide reads every pair of vectors of a {128, N, H} once and
// writes one vector of o for it.
fn join_wide(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    join_of(F32, t, s, sp)
}

fn join_of(from: Element, t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [_, n, h, ..] = t.first().ok_or(PacketError::Job)?.size;
    check((1..=64).contains(&h) && s.is_empty())?;
    exact(t, &[(from, &[LANES, n, h]), (Bf16, &[LANES * h, n])], 1, [n, 1], sp)
}

// TODO(rusty-bends-overhaul): vit_residual holds one row of C <= MAX_WIDTH channels in its local
// memory (40 vectors) and touches only its row of x, y, xo, h and the C-wide weights.
fn residual(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [c, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(c) && c <= MAX_WIDTH && s.len() == 1)?;
    exact(
        t,
        &[
            (F32, &[c, n]),
            (Bf16, &[c, n]),
            (F32, &[c]),
            (F32, &[c]),
            (F32, &[c]),
            (F32, &[c, n]),
            (Bf16, &[c, n]),
        ],
        2,
        [n, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): vit_sandwich touches what vit_residual does, with two C-wide weights.
fn sandwich(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [c, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(c) && c <= MAX_WIDTH && s.len() == 1)?;
    exact(t, &[(F32, &[c, n]), (Bf16, &[c, n]), (F32, &[c]), (F32, &[c]), (F32, &[c, n]), (Bf16, &[c, n])], 2, [n, 1], sp)
}

type Contract = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>;

/// The contract of a kernel's form with bounds: the plain one's without the table at operand `at` and
/// the last scalar, the first of the `pairs` it reads there.
// TODO(rusty-bends-overhaul): the kernel reads floats 2 first .. 2 (first + pairs) of the table, all
// below BOUNDS, and no output overlaps the table.
fn clipped(plain: Contract, at: usize, pairs: u32, t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let (&first, rest) = s.split_last().ok_or(PacketError::Job)?;
    let table = *t.get(at).ok_or(PacketError::Job)?;
    let others: Vec<Tensor> = t.iter().enumerate().filter(|&(i, _)| i != at).map(|(_, t)| *t).collect();
    check(table.buffer.address().is_multiple_of(CACHE_LINE)
        && Tensor::dense(table.buffer, &[BOUNDS]).ok() == Some(table)
        && first.checked_add(pairs).is_some_and(|end| end <= BOUNDS / 2)
        && t[at + 1..].iter().all(|o| !o.buffer.overlaps(table.buffer)))?;
    plain(&others, rest, sp)
}

// TODO(rusty-bends-overhaul): vit_gelu maps every vector of y {F, N} once.
fn gelu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [f, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(f) && s.len() == 1 && s[0] <= 1)?;
    exact(t, &[(Bf16, &[f, n]), (F32, &[f]), (Bf16, &[f, n])], 1, [f / LANES, n], sp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn view(slot: u64, el: Element, dims: &[u32]) -> Tensor {
        let bytes = dims.iter().fold(el.bytes(), |p, &d| p * u64::from(d));
        let arena = Arena::hbm(0x1001_6000_8000_0000 + (slot << 28), bytes.next_multiple_of(4096)).unwrap();
        Tensor::dense(arena.backing().subspan(0, bytes).unwrap(), dims).unwrap()
    }

    #[test]
    fn contracts_admit_the_encoder_launches_and_refuse_broken_ones() {
        let sp = rows_space(4096);
        let (y, b, cs, o) = (view(0, Bf16, &[2048, 4096]), view(1, F32, &[2048]), view(2, F32, &[128, 4096]), view(3, Bf16, &[128, 4096, 16]));
        assert_eq!(heads(&[y, b, cs, o], &[0, 1], &sp), Ok(()));
        assert!(heads(&[y, b, cs, o], &[0, 2], &sp).is_err());
        assert!(heads(&[y, b, cs, view(3, Bf16, &[128, 4096, 8])], &[0, 1], &sp).is_err());
        assert!(heads(&[y, b, cs, view(0, Bf16, &[128, 4096, 16])], &[0, 1], &sp).is_err());
        assert!(heads(&[y, b, cs, o], &[0, 1], &rows_space(4095)).is_err());

        let (s, r, p) = (view(0, F32, &[4096, 2048]), view(1, I32, &[2, 2048]), view(2, Bf16, &[4096, 2048]));
        assert_eq!(softmax(&[s, r, p], &[], &rows_space(2048)), Ok(()));
        assert!(softmax(&[s, view(1, I32, &[2, 1024]), p], &[], &rows_space(2048)).is_err());
        assert_eq!(held_softmax(&[s, r, p], &[], &rows_space(2048)), Ok(()));
        let more = [view(0, F32, &[4224, 2048]), r, view(2, Bf16, &[4224, 2048])];
        assert_eq!(softmax(&more, &[], &rows_space(2048)), Ok(()));
        assert!(held_softmax(&more, &[], &rows_space(2048)).is_err());
        assert!(softmax(&[view(0, F32, &[4000, 2048]), r, view(2, Bf16, &[4000, 2048])], &[], &rows_space(2048)).is_err());

        let (x, y, w) = (view(0, F32, &[1536, 4096]), view(1, Bf16, &[1536, 4096]), view(2, F32, &[1536]));
        let (xo, h) = (view(3, F32, &[1536, 4096]), view(4, Bf16, &[1536, 4096]));
        assert_eq!(residual(&[x, y, w, w, w, xo, h], &[0], &sp), Ok(()));
        // written in place, or wider than the kernel's local memory
        assert!(residual(&[x, y, w, w, w, x, h], &[0], &sp).is_err());
        let (x, y, w) = (view(0, F32, &[2688, 64]), view(1, Bf16, &[2688, 64]), view(2, F32, &[2688]));
        let (xo, h) = (view(3, F32, &[2688, 64]), view(4, Bf16, &[2688, 64]));
        assert!(residual(&[x, y, w, w, w, xo, h], &[0], &rows_space(64)).is_err());

        let (y, b, o) = (view(0, Bf16, &[9216, 4096]), view(1, F32, &[9216]), view(2, Bf16, &[9216, 4096]));
        let sp = space([72, 4096], [72, 171]);
        assert_eq!(gelu(&[y, b, o], &[1], &sp), Ok(()));
        assert!(gelu(&[y, b, y], &[1], &sp).is_err());
    }

    #[test]
    fn a_launch_uses_at_most_every_core_once() {
        for rows in [1, 23, 24, 25, 1024, 2048, 4096, 8192] {
            let sp = rows_space(rows);
            assert!(sp.grid[0].div_ceil(sp.box_size[0]) <= CORES, "{rows}");
        }
    }
}

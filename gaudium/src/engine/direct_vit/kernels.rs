//! The TPC kernels of the on-card vision encoder: pinned texts and the contract of every launch.
//!
//! The kernels take their geometry from the tensors of each launch, so one text serves every
//! tower. Each contract states what the reviewed text touches for a given launch.
use super::plan::{Form, Tower};
use crate::engine::direct_abi::{pin, TableKernel};
use crate::engine::direct_graph::exact;
#[cfg(test)]
use crate::engine::direct_graph::{rows_space, space, CORES};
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
/// Lanes of a head's row of queries or keys: three terms of the product of two values in two parts.
pub(super) const PAIR_LANES: u32 = 3 * LANES;
/// Widest residual stream `vit_residual` holds in its local memory.
pub(super) const MAX_WIDTH: u32 = 2560;

pub(super) const HEADS: usize = 0;
pub(super) const SOFTMAX: usize = 1;
pub(super) const JOIN: usize = 2;
pub(super) const RESIDUAL: usize = 3;
pub(super) const GELU: usize = 4;
/// Most keys of a row whose exponentials `vit_softmax` holds in its local memory.
const MAX_KEYS: u32 = 8192;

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
    pin: pin("f7e3fba133c8195facffeb01523a51a0b4637786722579ed4bfa50f24651f6fce5f42088f01f953da10ac46cbce4636e"),
    operands: &[Input(F32), Input(I32), Output(Bf16)],
    scalars: 0,
    validate: softmax,
};

const JOIN_KERNEL: TableKernel = TableKernel {
    file: "vit_join_gaudi2.o",
    pin: pin("5e2944e3e913afa2e85a313a38bfe515cb1f8709b1d429d00805e864b40d28cb9be2e90377420fd933fd96882c6853a8"),
    operands: &[Input(F32), Output(Bf16)],
    scalars: 0,
    validate: join,
};

static SANDWICH: [TableKernel; 5] = [
    TableKernel {
        file: "vit_normheads_gaudi2.o",
        pin: pin("e2cd14b83be59be5e7c0b3a57ec50f6a876573b81f66406a8525bdb0b99638166f98d798e15ab644be94dbb62c1d5421"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 3,
        validate: normheads,
    },
    SOFTMAX_KERNEL,
    JOIN_KERNEL,
    TableKernel {
        file: "vit_sandwich_gaudi2.o",
        pin: pin("5852c6e6775fe765f20c2f5e4ae21a7016310970147b387ee6989b7c86e2697e85dc78eb540aa176ccae2c024d84b608"),
        operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Output(F32), Output(Bf16)],
        scalars: 2,
        validate: sandwich,
    },
    TableKernel {
        file: "vit_gated_gelu_gaudi2.o",
        pin: pin("d9971be510bfdc6f5f52624bbdabb2a5079293cbc36f4d92da004a7e5f5743374afce9b72b43b4f91e2632ec04204d7b"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 0,
        validate: gated_gelu,
    },
];

/// [`SANDWICH`] of a tower with bounds. Every kernel that touches a projection's input or output reads
/// the layer's table behind its other inputs, and takes the first pair it wants as its last scalar.
static CLIPPED: [TableKernel; 5] = [
    TableKernel {
        file: "vit_normheads_clip_gaudi2.o",
        pin: pin("031cfead7f525602fd276e9e4bacded014d3d33167dae6dbb71fa3ab653a0dc2f135d515048f2e89ea3defa5c2310446"),
        operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 4,
        validate: |t, s, sp| clipped(normheads, 3, 1, t, s, sp),
    },
    SOFTMAX_KERNEL,
    TableKernel {
        file: "vit_join_clip_gaudi2.o",
        pin: pin("b63584a78a0a6af80e828499295c17b531067ad8d8a02bd515d2010a6ea5daf4d5af3bc83405034fd6ce71d9fbc2b6d1"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: |t, s, sp| clipped(join, 1, 1, t, s, sp),
    },
    TableKernel {
        file: "vit_sandwich_clip_gaudi2.o",
        pin: pin("91d13f1e6dd4583845fe50b7eb98b42265d6958d1d18e323329acf1de98890563f4897c957d1acdd05008e9b7b9ff06c"),
        operands: &[Input(F32), Input(F32), Input(F32), Input(F32), Input(F32), Output(F32), Output(Bf16)],
        scalars: 3,
        validate: |t, s, sp| clipped(sandwich, 4, 2, t, s, sp),
    },
    TableKernel {
        file: "vit_gated_gelu_clip_gaudi2.o",
        pin: pin("85ef2e635507d05ea7784dd0ed40d5bcaa602fdc18ca9295d2f46217aef662ddb7427df5cdbb9c6ec2a4192050537e01"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 1,
        validate: |t, s, sp| clipped(gated_gelu, 2, 3, t, s, sp),
    },
];

static KERNELS: [TableKernel; 5] = [
    TableKernel {
        file: "vit_heads_gaudi2.o",
        pin: pin("e05e3f3ea12b15262ec294ec65009f47c99e7b2cd2557f766e79b69b9839344447f560eac96629eb5e22a908fa30e95a"),
        operands: &[Input(F32), Input(F32), Input(F32), Output(Bf16)],
        scalars: 2,
        validate: heads,
    },
    SOFTMAX_KERNEL,
    JOIN_KERNEL,
    TableKernel {
        file: "vit_residual_gaudi2.o",
        pin: pin("542c57fb4168c989e6ea997f31084b5c185c09d2e5b18097860a95e6d996a727bf451f6cff2a0527b50fe57706b5c8d1"),
        operands: &[
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Output(F32),
            Output(Bf16),
        ],
        scalars: 2,
        validate: residual,
    },
    TableKernel {
        file: "vit_gelu_gaudi2.o",
        pin: pin("694806c4ed80791e8e1766951617d047fea55cfb3b7befe2ba00e5bd440c0423471a0bfa3c85a18e2ff110e95b51ac6b"),
        operands: &[Input(F32), Input(F32), Output(Bf16)],
        scalars: 2,
        validate: gelu,
    },
];

fn lanes(n: u32) -> bool {
    n > 0 && n.is_multiple_of(LANES)
}

fn check(pass: bool) -> Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

// TODO(rusty-bends-overhaul): vit_heads reads y {128 H, 2 N}, b {128 H}, cs {128, N} and writes every
// row of o once, {384, N, H} for queries (part 0) and keys (1) and {128, N, H} for values (2), whose
// row map is a permutation of every 128 rows.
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
fn split(t: &[Tensor], part: u32, beside: impl Fn(u32) -> u32, sp: &IndexSpace) -> Result<(), PacketError> {
    let [_, n, h, ..] = t.get(3).ok_or(PacketError::Job)?.size;
    check(lanes(n) && (1..=64).contains(&h) && part <= 2)?;
    let own = if part == 2 { LANES } else { PAIR_LANES };
    exact(
        t,
        &[(F32, &[LANES * h, 2 * n]), (F32, &[beside(h)]), (F32, &[LANES, n]), (Bf16, &[own, n, h])],
        1,
        [n, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): vit_softmax writes every lane of p {K, R}; it reads s {K, R} only
// inside each row's range, which the host keeps inside 0..K (`Ranges::push`), and holds the
// exponentials of one row of K <= MAX_KEYS keys in its local memory (128 vectors).
fn softmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [k, r, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(k) && k <= MAX_KEYS && s.is_empty())?;
    exact(t, &[(F32, &[k, r]), (I32, &[2, r]), (Bf16, &[k, r])], 1, [r, 1], sp)
}

// TODO(rusty-bends-overhaul): vit_join reads every pair of vectors of a {128, N, H} once and writes
// one vector of each half of o {128 H, 2 N} for it.
fn join(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [_, n, h, ..] = t.first().ok_or(PacketError::Job)?.size;
    check((1..=64).contains(&h) && s.is_empty())?;
    exact(t, &[(F32, &[LANES, n, h]), (Bf16, &[LANES * h, 2 * n])], 1, [n, 1], sp)
}

// TODO(rusty-bends-overhaul): vit_residual holds one row of C <= MAX_WIDTH channels in its local
// memory (40 vectors) and touches only its row of x, xo and the C-wide weights, and its two of h and
// y (with rows = 0 the only one of y).
fn residual(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    stream(t, s, 3, sp)
}

// TODO(rusty-bends-overhaul): vit_sandwich touches what vit_residual does, with two C-wide weights.
fn sandwich(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    stream(t, s, 2, sp)
}

/// The end of a sublayer, with `weights` rows of one value a channel.
fn stream(t: &[Tensor], s: &[u32], weights: usize, sp: &IndexSpace) -> Result<(), PacketError> {
    let [c, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(c) && c <= MAX_WIDTH && s.len() == 2 && (s[1] == 0 || s[1] == n))?;
    let (row, rows, parts) = ([c], [c, n], [c, 2 * n]);
    let mut dims: Vec<(Element, &[u32])> = vec![(F32, &rows), (F32, if s[1] == 0 { &row } else { &parts })];
    dims.extend((0..weights).map(|_| (F32, &row[..])));
    dims.extend([(F32, &rows[..]), (Bf16, &parts[..])]);
    exact(t, &dims, 2, [n, 1], sp)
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

// TODO(rusty-bends-overhaul): vit_gelu maps every vector of a row of y {F, N} once, or with rows = N the
// sum of rows n and N + n of y {F, 2 N} to those two rows of o.
fn gelu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [f, all, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(f) && s.len() == 2 && s[1] <= 1 && (s[0] == 0 || 2 * u64::from(s[0]) == u64::from(all)))?;
    let n = if s[0] == 0 { all } else { s[0] };
    exact(t, &[(F32, &[f, all]), (F32, &[f]), (Bf16, &[f, all])], 1, [f / LANES, n], sp)
}

// TODO(rusty-bends-overhaul): vit_gated_gelu maps the sums of rows n and N + n of g and u {F, 2 N} to
// those two rows of o.
fn gated_gelu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> Result<(), PacketError> {
    let [f, all, ..] = t.first().ok_or(PacketError::Job)?.size;
    check(lanes(f) && all.is_multiple_of(2) && s.is_empty())?;
    exact(t, &[(F32, &[f, all]), (F32, &[f, all]), (Bf16, &[f, all])], 1, [f / LANES, all / 2], sp)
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
        let (y, b, cs, o) = (view(0, F32, &[2048, 8192]), view(1, F32, &[2048]), view(2, F32, &[128, 4096]), view(4, Bf16, &[128, 4096, 16]));
        let pairs = view(4, Bf16, &[384, 4096, 16]);
        assert_eq!(heads(&[y, b, cs, o], &[0, 2], &sp), Ok(()));
        assert_eq!([0, 1].map(|part| heads(&[y, b, cs, pairs], &[0, part], &sp)), [Ok(()); 2]);
        assert!(heads(&[y, b, cs, o], &[0, 1], &sp).is_err() && heads(&[y, b, cs, pairs], &[0, 2], &sp).is_err());
        assert!(heads(&[y, b, cs, o], &[0, 3], &sp).is_err());
        assert!(heads(&[y, b, cs, view(4, Bf16, &[128, 4096, 8])], &[0, 2], &sp).is_err());
        assert!(heads(&[y, b, cs, view(0, Bf16, &[128, 4096, 16])], &[0, 2], &sp).is_err());
        assert!(heads(&[y, b, cs, o], &[0, 2], &rows_space(4095)).is_err());

        let (s, r, p) = (view(0, F32, &[4096, 2048]), view(1, I32, &[2, 2048]), view(2, Bf16, &[4096, 2048]));
        assert_eq!(softmax(&[s, r, p], &[], &rows_space(2048)), Ok(()));
        assert!(softmax(&[s, view(1, I32, &[2, 1024]), p], &[], &rows_space(2048)).is_err());
        let keys = |k| softmax(&[view(0, F32, &[k, 1024]), view(1, I32, &[2, 1024]), view(2, Bf16, &[k, 1024])], &[], &rows_space(1024));
        assert_eq!(keys(8192), Ok(()));
        assert!(keys(8320).is_err());
        assert!(softmax(&[view(0, F32, &[4000, 2048]), r, view(2, Bf16, &[4000, 2048])], &[], &rows_space(2048)).is_err());

        let (x, y, w) = (view(0, F32, &[1536, 4096]), view(1, F32, &[1536, 8192]), view(2, F32, &[1536]));
        let (xo, h) = (view(3, F32, &[1536, 4096]), view(4, Bf16, &[1536, 8192]));
        assert_eq!(residual(&[x, y, w, w, w, xo, h], &[0, 4096], &sp), Ok(()));
        // one row in front of the first layer, for all
        assert_eq!(residual(&[x, w, w, w, w, xo, h], &[0, 0], &sp), Ok(()));
        assert!(residual(&[x, y, w, w, w, xo, h], &[0, 0], &sp).is_err() && residual(&[x, w, w, w, w, xo, h], &[0, 4096], &sp).is_err());
        // written in place, or wider than the kernel's local memory
        assert!(residual(&[x, y, w, w, w, x, h], &[0, 4096], &sp).is_err());
        let (x, y, w) = (view(0, F32, &[2688, 64]), view(1, F32, &[2688, 128]), view(2, F32, &[2688]));
        let (xo, h) = (view(3, F32, &[2688, 64]), view(4, Bf16, &[2688, 128]));
        assert!(residual(&[x, y, w, w, w, xo, h], &[0, 64], &rows_space(64)).is_err());

        let (y, b, o) = (view(0, F32, &[9216, 4096]), view(1, F32, &[9216]), view(2, Bf16, &[9216, 4096]));
        let sp = space([72, 4096], [72, 171]);
        assert_eq!(gelu(&[y, b, o], &[0, 1], &sp), Ok(()));
        assert_eq!(gelu(&[y, b, o], &[2048, 1], &space([72, 2048], [72, 86])), Ok(()));
        assert!(gelu(&[y, b, o], &[2048, 1], &sp).is_err() && gelu(&[y, b, o], &[4096, 1], &sp).is_err());
        assert!(gelu(&[y, b, view(0, Bf16, &[9216, 4096])], &[0, 1], &sp).is_err());
    }

    #[test]
    fn a_launch_uses_at_most_every_core_once() {
        for rows in [1, 23, 24, 25, 1024, 2048, 4096, 8192] {
            let sp = rows_space(rows);
            assert!(sp.grid[0].div_ceil(sp.box_size[0]) <= CORES, "{rows}");
        }
    }
}

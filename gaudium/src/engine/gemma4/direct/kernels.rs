//! The TPC kernels of Gemma 4 on Direct-SCAL: the family's attention, norm and readout kernels
//! (the ones its graph path launches) and the shared Direct gather, scale and add kernels.
//!
//! Each kernel takes its geometry from the views and scalars of a launch, so one text serves
//! every layer kind and every size. Each contract below states what the reviewed text touches
//! for a launch; a launch that breaks it is refused before staging. The attention front end's
//! rows may be strided; every other view is dense, because a program's dataflow check admits a
//! read only of bytes written through the same view or through dense ones (the row norm writes
//! whole padded rows for that: `ga_rmsnorm_pad`).
use crate::engine::direct_abi::{pin, TableKernel, TableKernels};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{dag::Operation, PacketError},
    runtime::dag::DagBinder,
    tpc::{
        Authenticated, Cache, Element,
        Element::{Bf16, F32, I32},
        IndexSpace,
        Operand::{Input, Output},
        Tensor,
    },
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// TPC cores of a Gaudi 2.
const CORES: u32 = 24;

/// The f32 bits of the family's norm epsilon (1e-6).
pub(crate) const EPS_BITS: u32 = 0x3586_37bd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum K {
    Norm = 0,
    Prep,
    PrepK,
    /// The query-only front end of shared-key layers (the E sizes, not run yet).
    #[allow(dead_code)]
    QPrep,
    SoftRing,
    SoftChunk,
    Comb4,
    Comb8,
    Post,
    Gelu,
    SoftCap,
    Argmax,
    ChScale,
    Add,
    Embed,
}

pub(crate) static KERNELS: [TableKernel; 15] = [
    TableKernel {
        file: "ga_rmsnorm_pad_gaudi2.o",
        pin: pin("a3499d86549c1ecbaf9136e69ec95641af0abba5af6f2644252d9128a894c1bd403f025125127c14b9204f8d54b15091"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: norm,
    },
    TableKernel {
        file: "ga_prep_gaudi2.o",
        pin: pin("fac7940c8236aa7c146b98ced671e63028a919346811e4b7fe2bca8b3d0e9e552b939639e1c71ed0571371dd864bc7bb"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Output(Bf16),
            Output(Bf16),
            Output(Bf16),
        ],
        scalars: 9,
        validate: prep,
    },
    TableKernel {
        file: "ga_prepk_gaudi2.o",
        pin: pin("f63804105bf73e1a675d2866a8ee688dc7c3359c60948fe946a0879abc6b02ea5bb27f78443ad0b3066eb3e1ecabcc2a"),
        operands: &[
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(F32),
            Input(I32),
            Output(Bf16),
            Output(Bf16),
            Output(Bf16),
        ],
        scalars: 9,
        validate: prepk,
    },
    TableKernel {
        file: "ga_qprep_gaudi2.o",
        pin: pin("69d15a6937a724f25342ffad597b01435bd0fed419cf7a169423863037a2dfb064a9fbca951980c974f80874d7c5945f"),
        operands: &[Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16)],
        scalars: 8,
        validate: qprep,
    },
    TableKernel {
        file: "ga_softmax_ring_gaudi2.o",
        pin: pin("8a2f7277b46ebcfadcf02bb8f3d55364cbb2b3a18eab349071397dafe1ad932f4b43812a2d1df342e4ba4478711b92e0"),
        operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 4,
        validate: soft_ring,
    },
    TableKernel {
        file: "attn_softmax_chunk_gaudi2.o",
        pin: pin("757bdccc2915e5ce5a9eb62d74866682e8c505fc75c2ddbe06841edbdd50e68343bf9d2347be6c5956b99d9bd635f179"),
        operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
        scalars: 5,
        validate: soft_chunk,
    },
    TableKernel {
        file: "ga_combine4_gaudi2.o",
        pin: pin("42f0dffd8dbc99883bffc3f2d45185a1bfd6b3a738d9261fe1c9ae990d6a7af145fae8155ecb41059d3069ae927932d0"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: comb4,
    },
    TableKernel {
        file: "ga_combine8_gaudi2.o",
        pin: pin("560ae4b401de78223082a44f0b1bfb348b6c8628e9e01d8158080b5e31d09ae8504c72565c6b636b619fdfe25bbd9759"),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: comb8,
    },
    TableKernel {
        file: "ga_post_gaudi2.o",
        pin: pin("720fd33845753e872da55eeb485830b30c3be3d962ca78c893eaee10b259c5a401eaf4631721a7e9d26e03f56ea11ada"),
        operands: &[Input(F32), Output(Bf16)],
        scalars: 3,
        validate: post,
    },
    TableKernel {
        file: "ga_gelu_gaudi2.o",
        pin: pin("a9348c01694ad09c107b4ed3f5c16123460689108316269078dbf7cee22ed1cc55b276b8818e1f785d39c35cbe6353cf"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 0,
        validate: gelu,
    },
    TableKernel {
        file: "ga_softcap_gaudi2.o",
        pin: pin("3f9bf5a7c3af81636e2568fcf8c9eed92928ba5478ee9b88fee14a4b92c98256a04fb0b5d5001d9ce8d3f08f8c590991"),
        operands: &[Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: softcap,
    },
    TableKernel {
        file: "ga_argmax_gaudi2.o",
        pin: pin("4239fad17da1f63faa088212d7c8e70e0821a12220f489f53ea5de0197f3f788383791373426793d715f7f9e71870ac7"),
        operands: &[Input(Bf16), Output(I32)],
        scalars: 0,
        validate: argmax,
    },
    TableKernel {
        file: "direct_chscale_gaudi2.o",
        pin: pin("a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 1,
        validate: chscale,
    },
    TableKernel {
        file: "direct_df_add_gaudi2.o",
        pin: pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d"),
        operands: &[Input(Bf16), Input(Bf16), Output(Bf16)],
        scalars: 0,
        validate: add,
    },
    TableKernel {
        file: "direct_df_embed_gaudi2.o",
        pin: pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f"),
        operands: &[Input(Bf16), Input(I32), Output(Bf16)],
        scalars: 0,
        validate: embed,
    },
];

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

/// A dense view of `dims` (innermost first) at the start of `s`, exactly as long as it.
pub(crate) fn dense(s: Span, el: Element, dims: &[u32]) -> Result<Tensor> {
    let bytes = dims.iter().try_fold(el.bytes(), |p, &d| p.checked_mul(u64::from(d))).ok_or("view size overflow")?;
    Ok(Tensor::dense(s.subspan(0, bytes)?, dims)?)
}

/// `rows` rows of `c` elements, `pitch` elements apart, at the start of `s`.
pub(crate) fn rows(s: Span, el: Element, c: u32, rows: u32, pitch: u32) -> Result<Tensor> {
    if pitch < c || rows == 0 || c == 0 {
        return Err(format!("row view {c} x {rows} with pitch {pitch}").into());
    }
    if pitch == c || rows == 1 {
        return dense(s, el, &[c, rows]);
    }
    let elems = u64::from(pitch) * u64::from(rows - 1) + u64::from(c);
    Ok(Tensor { buffer: s.subspan(0, elems * el.bytes())?, size: [c, rows, 1, 1, 1], stride: [1, pitch, 0, 0, 0] })
}

/// An index space over `grid` (one or two axes) whose boxes give at most one box per core.
pub(crate) fn space(grid: [u32; 2]) -> IndexSpace {
    let [a, b] = [grid[0].max(1), grid[1].max(1)];
    let parts0 = a.min(CORES);
    let box0 = a.div_ceil(parts0);
    let parts0 = a.div_ceil(box0);
    let parts1 = (CORES / parts0).max(1).min(b);
    let box1 = b.div_ceil(parts1);
    IndexSpace { base: [0; 5], grid: [a, b, 1, 1, 1], box_size: [box0, box1, 1, 1, 1], first_tpc: 0 }
}

// ---------------------------------------------------------------------------------------------
// Contracts
// ---------------------------------------------------------------------------------------------

fn ok(pass: bool) -> std::result::Result<(), PacketError> {
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

/// A view of exactly `dims` (trailing axes one), aligned, unit-stride inside a row, dense
/// across the outer axes; `strided_rows` allows axis 1 a pitch of at least axis 0.
fn shaped(t: &Tensor, dims: &[u32], strided_rows: bool) -> bool {
    let mut want = [1u32; 5];
    want[..dims.len()].copy_from_slice(dims);
    if t.size != want || !t.buffer.address().is_multiple_of(CACHE_LINE) || t.stride[0] != 1 {
        return false;
    }
    let mut step = want[0];
    for i in 1..5 {
        if want[i] == 1 {
            if t.stride[i] != 0 {
                return false;
            }
            continue;
        }
        let pitch_ok = if i == 1 && strided_rows { t.stride[1] >= want[0] } else { t.stride[i] == step };
        if !pitch_ok {
            return false;
        }
        step = t.stride[i].saturating_mul(want[i]);
    }
    true
}

/// No output shares a byte with another operand.
fn apart(t: &[Tensor], first_output: usize) -> bool {
    (first_output..t.len()).all(|o| (0..t.len()).all(|i| i == o || !t[o].buffer.overlaps(t[i].buffer)))
}

fn grid(sp: &IndexSpace, g: [u32; 2]) -> bool {
    sp.base == [0; 5] && sp.grid == [g[0], g[1], 1, 1, 1]
}

fn heads(dh: u32) -> bool {
    dh == 256 || dh == 512
}

// TODO(rusty-bends-overhaul): ga_rmsnorm reads row p < P of x {C, P} and w {C} and writes row p
// of y; C is a multiple of 128.
// TODO(rusty-bends-overhaul): the norm reads and writes `p` dense rows of `c` padded channels and
// `n <= c` weights; the stores stay inside its output rows.
/// Dense rows of `c` padded channels in and out, a weight of the `n` real ones.
fn norm(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, p, ..] = t.first().ok_or(PacketError::Job)?.size;
    let n = t.get(1).ok_or(PacketError::Job)?.size[0];
    ok(t.len() == 3
        && s.len() == 1
        && c.is_multiple_of(128)
        && n.is_multiple_of(128)
        && (1..=c).contains(&n)
        && shaped(&t[0], &[c, p], false)
        && shaped(&t[1], &[n], false)
        && shaped(&t[2], &[c, p], false)
        && apart(t, 2)
        && grid(sp, [p, 1]))
}

/// The front end's geometry from its views: `(dh, nh, nkv, t, rv)`.
fn front(q: &Tensor, k: &Tensor, qn: &Tensor, rc: &Tensor) -> Option<(u32, u32, u32, u32, u32)> {
    let dh = qn.size[0];
    let (qw, tq) = (q.size[0], q.size[1]);
    if !heads(dh) || !qw.is_multiple_of(dh) || !k.size[0].is_multiple_of(dh) || k.size[1] != tq {
        return None;
    }
    let (nh, nkv) = (qw / dh, k.size[0] / dh);
    let rv = rc.size[0] / 128;
    (nkv > 0 && nh.is_multiple_of(nkv) && rc.size[0].is_multiple_of(128) && rv >= 1 && rv <= dh / 256)
        .then_some((dh, nh, nkv, tq, rv))
}

/// The scalars and outputs of a front end with geometry `g` and `ins` inputs before `qb`.
// TODO(rusty-bends-overhaul): ga_prep writes qb {dh, gq T, nkv nch} whole and one row per
// position into the caches: slot pos & (C - 1) of a ring (C a power of two), or row pos % C of
// batch (pos / C) nkv + g of a chunk-major cache; the host keeps cursor + coff + T within the
// cache's chunks.
fn prep_common(t: &[Tensor], s: &[u32], sp: &IndexSpace, v: Option<&Tensor>) -> bool {
    let n = t.len();
    let (q, k, qn, kn, rc, rs, cur) = match v {
        Some(_) => (&t[0], &t[1], &t[3], &t[4], &t[5], &t[6], &t[7]),
        None => (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6]),
    };
    let Some((dh, nh, nkv, tq, rv)) = front(q, k, qn, rc) else { return false };
    let (qb, kc, vc) = (&t[n - 3], &t[n - 2], &t[n - 1]);
    let gq = nh / nkv;
    let [_, cap, nb, ..] = kc.size;
    let nch = qb.size[2] / nkv;
    let l = rc.size[1];
    let [st, coff, s_nch, s_c, s_nkv, s_gq, s_nv, s_rv, ring] = s else { return false };
    let v_ok = v.is_none_or(|v| shaped(v, &[nkv * dh, tq], true));
    v_ok
        && shaped(q, &[nh * dh, tq], true)
        && shaped(k, &[nkv * dh, tq], true)
        && shaped(qn, &[dh], false)
        && shaped(kn, &[dh], false)
        && shaped(rc, &[128 * rv, l], false)
        && shaped(rs, &[128 * rv, l], false)
        && shaped(cur, &[1], false)
        && nch >= 1
        && shaped(qb, &[dh, gq * tq, nkv * nch], false)
        && cap.is_multiple_of(128)
        && nb.is_multiple_of(nkv)
        && shaped(kc, &[dh, cap, nb], false)
        && shaped(vc, &[dh, cap, nb], false)
        && (*ring == 0 || (*ring == 1 && cap.is_power_of_two() && nb == nkv))
        && [*st, *s_nch, *s_c, *s_nkv, *s_gq, *s_nv, *s_rv] == [tq, nch, cap, nkv, gq, dh / 128, rv]
        && *coff as i32 <= 0
        && apart(t, n - 3)
        && grid(sp, [nh + nkv, 1])
}

fn prep(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 11 && prep_common(t, s, sp, t.get(2)))
}

fn prepk(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    ok(t.len() == 10 && prep_common(t, s, sp, None))
}

// TODO(rusty-bends-overhaul): ga_qprep writes qb {dh, gq T, nkv nch} whole from q {nh dh, T}.
fn qprep(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    if t.len() != 6 {
        return Err(PacketError::Job);
    }
    let (q, qn, rc, rs, cur, qb) = (&t[0], &t[1], &t[2], &t[3], &t[4], &t[5]);
    let dh = qn.size[0];
    let [_, rows_b, nb, ..] = qb.size;
    let [st, coff, s_nch, s_nkv, s_gq, s_nv, s_rv, same] = s else { return Err(PacketError::Job) };
    let tq = q.size[1];
    let nh = q.size[0] / dh.max(1);
    let rv = rc.size[0] / 128;
    let l = rc.size[1];
    ok(heads(dh)
        && q.size[0] == nh * dh
        && *s_nkv > 0
        && nh.is_multiple_of(*s_nkv)
        && *s_gq == nh / s_nkv
        && rows_b == s_gq * tq
        && nb == s_nkv * s_nch
        && *s_nch >= 1
        && [*st, *s_nv, *s_rv] == [tq, dh / 128, rv]
        && rv >= 1
        && rv <= dh / 256
        && *same <= 1
        && *coff as i32 <= 0
        && shaped(q, &[nh * dh, tq], true)
        && shaped(qn, &[dh], false)
        && shaped(rc, &[128 * rv, l], false)
        && shaped(rs, &[128 * rv, l], false)
        && shaped(cur, &[1], false)
        && shaped(qb, &[dh, rows_b, nb], false)
        && apart(t, 5)
        && grid(sp, [nh, 1]))
}

// TODO(rusty-bends-overhaul): ga_softmax_ring writes every slot of P {RING, R, G} and every
// row's statistics; RING is a power of two, a multiple of 256, at most 4096.
fn soft_ring(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [ring, r, g, ..] = t.first().ok_or(PacketError::Job)?.size;
    let [st, coff, w, mode] = s else { return Err(PacketError::Job) };
    ok(t.len() == 4
        && ring.is_power_of_two()
        && ring.is_multiple_of(256)
        && ring <= 4096
        && *st > 0
        && r.is_multiple_of(*st)
        && *w > 0
        && *w <= ring
        && *mode <= 1
        && *coff as i32 <= 0
        && shaped(&t[0], &[ring, r, g], false)
        && shaped(&t[1], &[1], false)
        && shaped(&t[2], &[ring, r, g], false)
        && shaped(&t[3], &[64, 2, r, g], false)
        && apart(t, 2)
        && grid(sp, [r * g, 1]))
}

// TODO(rusty-bends-overhaul): attn_softmax_chunk writes every column of P {C, R, B} and every
// (row, batch) statistic; C is a multiple of 256 up to 4096 and B a multiple of nch.
fn soft_chunk(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, r, b, ..] = t.first().ok_or(PacketError::Job)?.size;
    let [st, nch, s_c, _coff, mode] = s else { return Err(PacketError::Job) };
    ok(t.len() == 4
        && c.is_multiple_of(256)
        && c <= 4096
        && *s_c == c
        && *nch >= 1
        && b.is_multiple_of(*nch)
        && *st > 0
        && r.is_multiple_of(*st)
        && *mode <= 1
        && shaped(&t[0], &[c, r, b], false)
        && shaped(&t[1], &[1], false)
        && shaped(&t[2], &[c, r, b], false)
        && shaped(&t[3], &[64, 2, r, b], false)
        && apart(t, 2)
        && grid(sp, [r * b, 1]))
}

// TODO(rusty-bends-overhaul): ga_combine reads nch chunk-major partials and statistics of each
// (row, group) and writes ao {DH, R, G} whole.
fn comb(t: &[Tensor], s: &[u32], sp: &IndexSpace, dh: u32) -> std::result::Result<(), PacketError> {
    let [nch] = s else { return Err(PacketError::Job) };
    let o = t.get(2).ok_or(PacketError::Job)?;
    let [_, r, g, ..] = o.size;
    ok(t.len() == 3
        && *nch >= 1
        && shaped(&t[0], &[dh, r, g * nch], false)
        && shaped(&t[1], &[64, 2, r, g * nch], false)
        && shaped(o, &[dh, r, g], false)
        && apart(t, 2)
        && grid(sp, [r, g]))
}

fn comb4(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    comb(t, s, sp, 256)
}

fn comb8(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    comb(t, s, sp, 512)
}

// TODO(rusty-bends-overhaul): ga_post maps ao {DH, GQ T, NKV} onto core {DH NH, T} one head per
// point.
fn post(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [st, gq, nv] = s else { return Err(PacketError::Job) };
    let a = t.first().ok_or(PacketError::Job)?;
    let [dh, rows_a, nkv, ..] = a.size;
    let nh = gq * nkv;
    ok(t.len() == 2
        && heads(dh)
        && *nv == dh / 128
        && *st > 0
        && rows_a == gq * st
        && shaped(a, &[dh, rows_a, nkv], false)
        && shaped(&t[1], &[dh * nh, *st], false)
        && apart(t, 1)
        && grid(sp, [nh, 1]))
}

// TODO(rusty-bends-overhaul): ga_gelu maps every 256-element block of g, u {F, T} once.
fn gelu(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [f, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 3
        && s.is_empty()
        && f.is_multiple_of(256)
        && t.iter().all(|x| shaped(x, &[f, n], false))
        && apart(t, 2)
        && grid(sp, [f / 256, n]))
}

// TODO(rusty-bends-overhaul): ga_softcap maps every 256-element block of x {V, T} once.
fn softcap(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [v, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 2
        && s.len() == 1
        && v.is_multiple_of(256)
        && t.iter().all(|x| shaped(x, &[v, n], false))
        && apart(t, 1)
        && grid(sp, [v / 256, n]))
}

// TODO(rusty-bends-overhaul): ga_argmax scans column t < T of x {V, T}, V < 2^24, and writes
// idx[t].
fn argmax(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [v, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 2
        && s.is_empty()
        && v < (1 << 24)
        && v.is_multiple_of(128)
        && shaped(&t[0], &[v, n], false)
        && shaped(&t[1], &[1, n], false)
        && apart(t, 1)
        && grid(sp, [n, 1]))
}

// TODO(rusty-bends-overhaul): direct_chscale owns one 128-channel interval of x, y {C, T} per
// point and reads s {C}.
fn chscale(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 3
        && s == [n]
        && c.is_multiple_of(128)
        && shaped(&t[0], &[c, n], false)
        && shaped(&t[1], &[c], false)
        && shaped(&t[2], &[c, n], false)
        && apart(t, 2)
        && grid(sp, [c / 128, 1]))
}

// TODO(rusty-bends-overhaul): direct_df_add maps every 128-element block of three flat views of
// one length once.
fn add(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [n, ..] = t.first().ok_or(PacketError::Job)?.size;
    ok(t.len() == 3
        && s.is_empty()
        && n.is_multiple_of(128)
        && t.iter().all(|x| shaped(x, &[n], false))
        && apart(t, 2)
        && grid(sp, [n / 128, 1]))
}

// TODO(rusty-bends-overhaul): direct_df_embed writes row r < T of rows {C, T} from row ids[r]
// of table {C, V}, or zeros for an id outside the table.
fn embed(t: &[Tensor], s: &[u32], sp: &IndexSpace) -> std::result::Result<(), PacketError> {
    let [c, v, ..] = t.first().ok_or(PacketError::Job)?.size;
    let n = t.get(1).ok_or(PacketError::Job)?.size[0];
    ok(t.len() == 3
        && s.is_empty()
        && c.is_multiple_of(128)
        && shaped(&t[0], &[c, v], false)
        && shaped(&t[1], &[n], false)
        && shaped(&t[2], &[c, n], false)
        && apart(t, 2)
        && grid(sp, [n, 1]))
}

// ---------------------------------------------------------------------------------------------
// Launches
// ---------------------------------------------------------------------------------------------

/// The staged kernels of one session, with a launch per kernel.
/// Where a program's launches are bound: on a session, or on the host against the buffers a
/// session would own ([`Kernels::host`]).
#[derive(Clone, Copy)]
pub(crate) enum Bind<'a, 'b> {
    Card(&'a DagBinder<'b>),
    // Built only by the host check of the tests (`runtime::host_check`).
    #[cfg_attr(not(test), allow(dead_code))]
    Host(&'a [Span]),
}

enum Table<'k> {
    Card(TableKernels<'k>),
    #[cfg_attr(not(test), allow(dead_code))]
    Host { code: Vec<Authenticated<'k>>, owned: Vec<Span>, text: Span },
}

pub(crate) struct Kernels<'k> {
    table: Table<'k>,
}

/// A front end's launch: the rows of the pass, the caches, the positions.
pub(crate) struct Front {
    /// q `{nh dh, t}`, k and v `{nkv dh, t}` row views (v absent: the k_eq_v build).
    pub(crate) q: Tensor,
    pub(crate) k: Tensor,
    pub(crate) v: Option<Tensor>,
    pub(crate) qn: Span,
    pub(crate) kn: Span,
    pub(crate) rope: (Span, Span),
    pub(crate) cursor: Span,
    pub(crate) qb: Span,
    pub(crate) kc: Span,
    pub(crate) vc: Span,
    pub(crate) dh: u32,
    pub(crate) nkv: u32,
    /// Slots of a ring, or positions of one chunk.
    pub(crate) cap: u32,
    /// Batches of the caches: `nkv` for a ring, `nkv chunks` for a global cache.
    pub(crate) batches: u32,
    pub(crate) ring: bool,
    pub(crate) rv: u32,
    pub(crate) positions: u32,
}

impl<'k> Kernels<'k> {
    /// The table as staged in a session.
    pub(crate) fn card(table: TableKernels<'k>) -> Self {
        Self { table: Table::Card(table) }
    }

    /// The table bound on the host, to check programs without a card: `files` holds the kernel
    /// files in table order, `data` the buffers launches may touch and `text` a stand-in kernel
    /// window apart from them. Each launch passes its kernel's contract and the SDK's binding.
    /// Only a session binds a kernel that looks up the H6 tables, so such a kernel's launches bind
    /// the text of one that does not, under its own operands and contract: the views, and so the
    /// dataflow, are the same.
    #[cfg(test)]
    pub(crate) fn host(files: &'k [Vec<u8>], data: &[Span], text: Span) -> Result<Self> {
        use g2cf_exec::{kernel::Kernel, tpc::KernelSpec};
        if files.len() != KERNELS.len() {
            return Err(format!("{} kernel files for a table of {}", files.len(), KERNELS.len()).into());
        }
        let spec = |def: &TableKernel, pin| KernelSpec { text_sha384: pin, operands: def.operands, scalar_words: def.scalars, validate: def.validate };
        let mut own = Vec::with_capacity(files.len());
        for (def, file) in KERNELS.iter().zip(files) {
            own.push(spec(def, def.pin).authenticate(Kernel::elf(file, ".text")?).map_err(|e| format!("authenticate {}: {e}", def.file))?);
        }
        let plain = own.iter().position(|k| !k.needs_h6()).ok_or("no kernel of the table binds without the H6 tables")?;
        let stand_in = Kernel::elf(&files[plain], ".text")?;
        let stand_pin = g2cf_proto::crypto::sha384(stand_in.text());
        let mut code = Vec::with_capacity(files.len());
        for (def, k) in KERNELS.iter().zip(own) {
            code.push(if k.needs_h6() { spec(def, stand_pin).authenticate(Kernel::elf(&files[plain], ".text")?)? } else { k });
        }
        let mut owned = data.to_vec();
        owned.push(text);
        Ok(Self { table: Table::Host { code, owned, text } })
    }

    fn go(&self, b: Bind<'_, '_>, k: K, t: &[Tensor], s: &[u32], g: [u32; 2]) -> Result<Operation> {
        let launch = match (b, &self.table) {
            (Bind::Card(b), Table::Card(table)) => table.launch_tensors(b, k as usize, t, s, space(g))?,
            (Bind::Host(_), Table::Host { code, owned, text }) => code[k as usize]
                .launch(owned, *text, t, s, space(g), Cache::Prefetch)
                .map_err(|e| format!("bind {}: {e}", KERNELS[k as usize].file))?,
            _ => return Err("a launch bound apart from its kernels".into()),
        };
        Ok(Operation::Tpc(launch))
    }

    /// `y = rmsnorm(x) w` over the first `c` channels of `n` dense rows of `pitch` channels; the
    /// rest of each row of `y` is written zero.
    pub(crate) fn norm(&self, b: Bind<'_, '_>, x: Span, w: Span, y: Span, c: u32, n: u32, pitch: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[pitch, n])?, dense(w, Bf16, &[c])?, dense(y, Bf16, &[pitch, n])?];
        self.go(b, K::Norm, &t, &[EPS_BITS], [n, 1])
    }

    /// The attention front end of `n` rows at positions `cursor + coff + row`.
    pub(crate) fn front(&self, b: Bind<'_, '_>, f: &Front, n: u32, coff: i32) -> Result<Operation> {
        let nh = f.q.size[0] / f.dh;
        let gq = nh / f.nkv;
        let rope = |s| dense(s, F32, &[128 * f.rv, f.positions]);
        let mut t = vec![f.q, f.k];
        t.extend(f.v);
        t.extend([
            dense(f.qn, F32, &[f.dh])?,
            dense(f.kn, F32, &[f.dh])?,
            rope(f.rope.0)?,
            rope(f.rope.1)?,
            dense(f.cursor, I32, &[1])?,
            dense(f.qb, Bf16, &[f.dh, gq * n, f.nkv])?,
            dense(f.kc, Bf16, &[f.dh, f.cap, f.batches])?,
            dense(f.vc, Bf16, &[f.dh, f.cap, f.batches])?,
        ]);
        let s = [n, coff as u32, 1, f.cap, f.nkv, gq, f.dh / 128, f.rv, u32::from(f.ring)];
        let k = if f.v.is_some() { K::Prep } else { K::PrepK };
        self.go(b, k, &t, &s, [nh + f.nkv, 1])
    }

    /// Masked softmax of `r` rows per group over a sliding ring of `ring` slots.
    pub(crate) fn soft_ring(&self, b: Bind<'_, '_>, [sc, cur, p, st]: [Span; 4], ring: u32, r: u32, g: u32, n: u32, window: u32) -> Result<Operation> {
        let t = [
            dense(sc, F32, &[ring, r, g])?,
            dense(cur, I32, &[1])?,
            dense(p, Bf16, &[ring, r, g])?,
            dense(st, F32, &[64, 2, r, g])?,
        ];
        self.go(b, K::SoftRing, &t, &[n, 0, window, 0], [r * g, 1])
    }

    /// Masked softmax of `r` rows per group over one chunk of `c` positions starting at
    /// `first`: a row at position `p` sees the chunk's positions up to `p`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn soft_chunk(&self, b: Bind<'_, '_>, [sc, cur, p, st]: [Span; 4], c: u32, r: u32, g: u32, n: u32, first: u32) -> Result<Operation> {
        let t = [
            dense(sc, F32, &[c, r, g])?,
            dense(cur, I32, &[1])?,
            dense(p, Bf16, &[c, r, g])?,
            dense(st, F32, &[64, 2, r, g])?,
        ];
        let coff = (first as i32).checked_neg().ok_or("chunk start beyond i32")?;
        self.go(b, K::SoftChunk, &t, &[n, 1, c, coff as u32, 0], [r * g, 1])
    }

    /// The merge of `nch` chunk-major partials of `r` rows and `g` groups of width `dh`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine(&self, b: Bind<'_, '_>, part: Span, st: Span, ao: Span, dh: u32, r: u32, g: u32, nch: u32) -> Result<Operation> {
        let t = [
            dense(part, F32, &[dh, r, g * nch])?,
            dense(st, F32, &[64, 2, r, g * nch])?,
            dense(ao, F32, &[dh, r, g])?,
        ];
        let k = if dh == 512 { K::Comb8 } else { K::Comb4 };
        self.go(b, k, &t, &[nch], [r, g])
    }

    /// The combined output of `nkv` groups of `gq n` rows to `n` rows of `nh dh` channels.
    pub(crate) fn post(&self, b: Bind<'_, '_>, ao: Span, core: Span, dh: u32, gq: u32, nkv: u32, n: u32) -> Result<Operation> {
        let t = [dense(ao, F32, &[dh, gq * n, nkv])?, dense(core, Bf16, &[dh * gq * nkv, n])?];
        self.go(b, K::Post, &t, &[n, gq, dh / 128], [gq * nkv, 1])
    }

    pub(crate) fn gelu(&self, b: Bind<'_, '_>, g: Span, u: Span, m: Span, f: u32, n: u32) -> Result<Operation> {
        let t = [dense(g, Bf16, &[f, n])?, dense(u, Bf16, &[f, n])?, dense(m, Bf16, &[f, n])?];
        self.go(b, K::Gelu, &t, &[], [f / 256, n])
    }

    pub(crate) fn softcap(&self, b: Bind<'_, '_>, x: Span, y: Span, v: u32, n: u32, cap: f32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[v, n])?, dense(y, Bf16, &[v, n])?];
        self.go(b, K::SoftCap, &t, &[cap.to_bits()], [v / 256, n])
    }

    pub(crate) fn argmax(&self, b: Bind<'_, '_>, x: Span, idx: Span, v: u32, n: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[v, n])?, dense(idx, I32, &[1, n])?];
        self.go(b, K::Argmax, &t, &[], [n, 1])
    }

    /// `y = x s` per channel over `n` rows of `c` channels.
    pub(crate) fn chscale(&self, b: Bind<'_, '_>, x: Span, s: Span, y: Span, c: u32, n: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[c, n])?, dense(s, Bf16, &[c])?, dense(y, Bf16, &[c, n])?];
        self.go(b, K::ChScale, &t, &[n], [c / 128, 1])
    }

    /// `sum = a + b` over `n` elements.
    pub(crate) fn add(&self, b: Bind<'_, '_>, x: Span, y: Span, sum: Span, n: u32) -> Result<Operation> {
        let t = [dense(x, Bf16, &[n])?, dense(y, Bf16, &[n])?, dense(sum, Bf16, &[n])?];
        self.go(b, K::Add, &t, &[], [n / 128, 1])
    }

    /// Row `ids[r]` of `table {c, v}` to row `r < n` of `rows`.
    pub(crate) fn embed(&self, b: Bind<'_, '_>, table: Span, ids: Span, out: Span, c: u32, v: u32, n: u32) -> Result<Operation> {
        let t = [dense(table, Bf16, &[c, v])?, dense(ids, I32, &[n])?, dense(out, Bf16, &[c, n])?];
        self.go(b, K::Embed, &t, &[], [n, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    struct Slab(Span, u64);

    impl Slab {
        fn new() -> Self {
            Slab(Arena::hbm(0x1001_6000_8000_0000, 1 << 34).unwrap().backing(), 0)
        }
        fn take(&mut self, bytes: u64) -> Span {
            let s = self.0.subspan(self.1, bytes).unwrap();
            self.1 += bytes.next_multiple_of(128);
            s
        }
    }

    fn check(k: K, t: &[Tensor], s: &[u32], g: [u32; 2]) -> std::result::Result<(), PacketError> {
        (KERNELS[k as usize].validate)(t, s, &space(g))
    }

    #[test]
    fn spaces_never_take_more_than_one_box_per_core() {
        for g in [[1, 1], [5, 1], [24, 1], [25, 1], [8192, 1], [60, 1], [60, 512], [1024, 8], [16, 1], [1, 512]] {
            let n = crate::engine::direct_abi::worker_count(space(g)).unwrap();
            assert!(n <= 24, "{g:?}");
        }
    }

    #[test]
    fn the_table_matches_its_order() {
        assert_eq!(KERNELS[K::Embed as usize].file, "direct_df_embed_gaudi2.o");
        assert_eq!(KERNELS[K::SoftChunk as usize].file, "attn_softmax_chunk_gaudi2.o");
        assert_eq!(KERNELS[K::Norm as usize].file, "ga_rmsnorm_pad_gaudi2.o");
    }

    #[test]
    fn a_padded_row_norm_is_admitted_and_an_overlapping_or_strided_one_refused() {
        let mut m = Slab::new();
        let (x, w, y) = (m.take(512 * 4096 * 2), m.take(3840 * 2), m.take(512 * 4096 * 2));
        let t = [dense(x, Bf16, &[4096, 512]).unwrap(), dense(w, Bf16, &[3840]).unwrap(), dense(y, Bf16, &[4096, 512]).unwrap()];
        assert_eq!(check(K::Norm, &t, &[EPS_BITS], [512, 1]), Ok(()));
        let bad = [t[0], t[1], t[0]];
        assert!(check(K::Norm, &bad, &[EPS_BITS], [512, 1]).is_err());
        assert!(check(K::Norm, &t, &[EPS_BITS], [511, 1]).is_err());
        let strided = [rows(x, Bf16, 3840, 512, 4096).unwrap(), t[1], rows(y, Bf16, 3840, 512, 4096).unwrap()];
        assert!(check(K::Norm, &strided, &[EPS_BITS], [512, 1]).is_err(), "the matrix engine reads whole rows");
        let wide = [t[0], dense(m.take(4224 * 2), Bf16, &[4224]).unwrap(), t[2]];
        assert!(check(K::Norm, &wide, &[EPS_BITS], [512, 1]).is_err(), "more weights than channels");
    }

    #[test]
    fn a_global_front_end_writes_a_chunk_major_cache_and_a_ring_needs_a_power_of_two() {
        let mut m = Slab::new();
        // 12B global layer: 16 heads of 512, one kv head, k_eq_v, 64 chunks.
        let (t_rows, dh, nkv, nh, chunks) = (512u32, 512u32, 1u32, 16u32, 64u32);
        let q = rows(m.take(512 * 8192 * 2), Bf16, nh * dh, t_rows, nh * dh).unwrap();
        let k = rows(m.take(512 * 512 * 2), Bf16, nkv * dh, t_rows, 512).unwrap();
        let qn = dense(m.take(dh as u64 * 4), F32, &[dh]).unwrap();
        let kn = dense(m.take(dh as u64 * 4), F32, &[dh]).unwrap();
        let rc = dense(m.take(128 * 262_144 * 4), F32, &[128, 262_144]).unwrap();
        let rs = dense(m.take(128 * 262_144 * 4), F32, &[128, 262_144]).unwrap();
        let cur = dense(m.take(128), I32, &[1]).unwrap();
        let qb = dense(m.take((dh * 16 * t_rows * 2) as u64), Bf16, &[dh, 16 * t_rows, 1]).unwrap();
        let cache = |m: &mut Slab| dense(m.take(dh as u64 * 4096 * chunks as u64 * 2), Bf16, &[dh, 4096, chunks]).unwrap();
        let (kc, vc) = (cache(&mut m), cache(&mut m));
        let t = [q, k, qn, kn, rc, rs, cur, qb, kc, vc];
        let s = [t_rows, 0, 1, 4096, 1, 16, 4, 1, 0];
        assert_eq!(check(K::PrepK, &t, &s, [17, 1]), Ok(()));
        let ring = [t_rows, 0, 1, 4096, 1, 16, 4, 1, 1];
        assert!(check(K::PrepK, &t, &ring, [17, 1]).is_err(), "a ring is one chunk");
        let wrong_rv = [t_rows, 0, 1, 4096, 1, 16, 4, 2, 0];
        assert!(check(K::PrepK, &t, &wrong_rv, [17, 1]).is_err());
    }

    #[test]
    fn chunk_softmax_and_combine_admit_a_tile_against_one_chunk() {
        let mut m = Slab::new();
        let (c, r, g) = (4096u32, 16 * 512u32, 1u32);
        let sc = m.take(c as u64 * r as u64 * g as u64 * 4);
        let cur = m.take(128);
        let p = m.take(c as u64 * r as u64 * g as u64 * 2);
        let st = m.take(512 * r as u64 * g as u64 * 64);
        let t = [
            dense(sc, F32, &[c, r, g]).unwrap(),
            dense(cur, I32, &[1]).unwrap(),
            dense(p, Bf16, &[c, r, g]).unwrap(),
            dense(st, F32, &[64, 2, r, g]).unwrap(),
        ];
        assert_eq!(check(K::SoftChunk, &t, &[512, 1, c, (-8192i32) as u32, 0], [r * g, 1]), Ok(()));
        assert!(check(K::SoftChunk, &t, &[512, 1, 2048, 0, 0], [r * g, 1]).is_err());
        let part = m.take(512 * r as u64 * 4 * 64);
        let ao = m.take(512 * r as u64 * 4);
        let t = [
            dense(part, F32, &[512, r, 64]).unwrap(),
            dense(st, F32, &[64, 2, r, 64]).unwrap(),
            dense(ao, F32, &[512, r, 1]).unwrap(),
        ];
        assert_eq!(check(K::Comb8, &t, &[64], [r, 1]), Ok(()));
        assert!(check(K::Comb4, &t, &[64], [r, 1]).is_err());
    }
}

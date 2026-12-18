//! Prompt DeltaNet in 64-row chunks. The bulk products cover the 48 heads of
//! every chunk. Only the state update remains ordered across chunks. Keep the
//! FP32 residuals as separate operations, except for the final state update.
use super::{
    abi::{pin, signature, space},
    Arg, Call, GraphBuilder, Lower, Operation, Program, Result, Span, Views,
};
use g2cf_exec::tpc::{
    Element::*,
    Operand::{Input, Output},
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, Fp32Matrix};
const CP_COEFF: [u8; 48] = pin(
    "3c89bcd446bb59cb7a3d2cdc2189e48a10fe7042cdcf6429409afd90590ab4f1c89e2a33624d8090229ff7fff8ff55d3",
);
const CP_GATE: [u8; 48] = pin(
    "539bf13394bf3964b9f132641b114191dda49f2b1cf44fe928d4a2789ee136c0124eb1b1c0e80f2e007e9681a142bc8a",
);
const CP_POST: [u8; 48] = pin(
    "fd782d5188dc2a3081cb2a1ea0c9410cd1900f615d8e190f04d4dd8fe6cecfced13bf7d0b84870d1044623d2719e50e8",
);
const CP_POSTQ: [u8; 48] = pin(
    "ec0e11e564047027a83242a295c0d903877f0cdc6d4b953d8178a755c91812a9d04a4af0d8c3d221263d793f8150baf5",
);
const CP_PREP: [u8; 48] = pin(
    "86893115fbff4673044730887229a784761d0c488afd43859e6d79476116a3476e1cc8b8168b0af08898f8680f67b5e7",
);
const CP_STATE: [u8; 48] = pin(
    "792eff2b76d87e3b1083c8c6583c97372f86b6c83a1ace927935a292b7dbf2256fca57c9a73280e67c5cd88ce31d61b6",
);
const CP_SOLVE: [u8; 48] = pin(
    "8a0594c1c3656eb72ea19246c9988c57df45c77ed5416b58088257f12155c965e8d8106e8ac38a493af18484e1906384",
);
const CP_FMA: [u8; 48] = pin(
    "2191f84cac6caab23542a48f386f8f847e7697779688f84ba5a0876be3a5435fcaf73b8f1cc59062ac1578203d2897cb",
);
const CP_ADD: [u8; 48] = pin(
    "4725a51e2c1649f1e115a5869ea28a266a186277192ac23b2d5079abe537aeb354fd1620cfc03819cc5320eb782b04f0",
);
macro_rules! prep {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_batch_prep_gaudi2.o", CP_PREP,
            space([80, 1, 1, 1, 1], [4, 1, 1, 1, 1]), [$t, 0],
            Input(Bf16) => [$d, $t],
            Input(F32) => [10240, 4],
            Input(F32) => [10240, 3, 1],
            Input(F32) => [10240],
            Input(I32) => [2],
            Output(F32) => [128, 64, 48, $n],
            Output(F32) => [128, 64, 48, $n],
            Output(F32) => [128, 64, 48, $n],
            Output(F32) => [10240, 3],
            Output(F32) => [10240, 3, 1],
        )
    };
}
macro_rules! gate {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_batch_gate_gaudi2.o", CP_GATE,
            space([$n, 1, 1, 1, 1], [1, 1, 1, 1, 1]), [$t],
            Input(Bf16) => [128, $t],
            Input(F32) => [64],
            Input(F32) => [64],
            Input(I32) => [2],
            Output(F32) => [128, $t],
        )
    };
}
macro_rules! post {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_batch_post_gaudi2.o", CP_POST,
            space([48, 1, 1, 1, 1], [2, 1, 1, 1, 1]), [$t, 0],
            Input(F32) => [128, 128, 48, $n],
            Input(Bf16) => [6144, $t],
            Input(F32) => [128],
            Output(Bf16) => [6144, $t],
        )
    };
}
macro_rules! postq {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_batch_post_fp8_gaudi2.o", CP_POSTQ,
            space([24, 1, 1, 1, 1], [1, 1, 1, 1, 1]), [$t, 0],
            Input(F32) => [128, 128, 48, $n],
            Input(Bf16) => [16384, $t],
            Input(F32) => [128],
            Input(F32) => [1],
            Output(Fp8_143) => [6144, $t],
        )
    };
}
macro_rules! statein {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_relayout_gaudi2.o", CP_STATE,
            space([48, 1, 1, 1, 1], [2, 1, 1, 1, 1]), [0],
            Input(F32) => [64, 256, 48],
            Output(F32) => [128, 128, 48],
        )
    };
}
macro_rules! stateout {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_relayout_gaudi2.o", CP_STATE,
            space([48, 1, 1, 1, 1], [2, 1, 1, 1, 1]), [1],
            Input(F32) => [128, 128, 48],
            Output(F32) => [64, 256, 48],
        )
    };
}
macro_rules! coeff {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_batch_coeff_gaudi2.o", CP_COEFF,
            space([48*$n, 1, 1, 1, 1], [2*$n, 1, 1, 1, 1]), [64, 48],
            Input(F32) => [64, 128, $n],
            Input(F32) => [64, 64, 48, $n],
            Input(F32) => [64, 64, 48, $n],
            Input(F32) => [128, 64, 48, $n],
            Input(F32) => [128, 64, 48, $n],
            Output(F32) => [64, 128, 48, $n],
            Output(F32) => [64, 64, 48, $n],
            Output(F32) => [64, 2, 48, $n],
            Output(F32) => [128, 128, 48, $n],
            Output(F32) => [128, 128, 48, $n],
            Output(F32) => [1, 1, 48, $n],
        )
    };
}
macro_rules! solve {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_solve_gaudi2.o", CP_SOLVE,
            space([48*$n, 1, 1, 1, 1], [2*$n, 1, 1, 1, 1]), [64, 48],
            Input(F32) => [64, 64, 48, $n],
            Input(F32) => [64, 2, 48, $n],
            Output(F32) => [64, 64, 48, $n],
            Output(F32) => [64, 64, 48, $n],
            Output(F32) => [64, 64, 48, $n],
            Output(F32) => [64, 64, 48, $n],
            Output(F32) => [64, 64, 48, $n],
        )
    };
}
macro_rules! fma {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "direct_f32_state_gaudi2.o", CP_FMA,
            space([48, 1, 1, 1, 1], [2, 1, 1, 1, 1]), [$j],
            Input(F32) => [64, 256, 48],
            Input(F32) => [1, 1, 48, $n],
            Input(F32) => [64, 256, 48],
            Output(F32) => [64, 256, 48],
        )
    };
}
macro_rules! add {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "direct_f32_add_gaudi2.o", CP_ADD,
            space([$v, 1, 1, 1, 1], [$v/24, 1, 1, 1, 1]), [],
            Input(F32) => [64, $v],
            Input(F32) => [64, $v],
            Output(F32) => [64, $v],
        )
    };
}

const STRIPE: u64 = 48 * 128 * 128 * 4;
const ID: u64 = 128 * 128 * 4;
// Three DeltaNet slots per four-layer group. The fourth layer is attention.
const SLOTS: u64 = 3;
const DELTANET: usize = super::super::layout::LAYERS / 4 * 3;
// The native recurrence of one slot. Its largest layout, including
// interleaved gate storage, uses 185959168 bytes.
const NATIVE: u64 = 178 << 20;
// A Split slot follows its native recurrence with two side buffers: the Q/K
// convolution rows y f32 {128, 256, 32}, then the per-row RMS ratios
// r f32 {64, 256, 48}. These are the offsets measured on the card.
const CONV: (u64, u64) = (0, 128 * 256 * 32 * 4);
const RATIO: (u64, u64) = (CONV.0 + CONV.1, 64 * 256 * 48 * 4);
const SIDE: u64 = RATIO.0 + RATIO.1;
const _: () =
    assert!(SIDE == 7 << 20 && NATIVE % 128 == 0 && RATIO.0 % 128 == 0 && SIDE % 128 == 0);

/// Prompt recurrence workspace geometry. The layout fixes it before the
/// allocation, and every lowering checks its native span against it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Scratch {
    /// The fused prompt stages, sized exactly as before the split.
    #[default]
    Native,
    /// Long FP8 256-row tiles split DeltaNet preparation and output. Each
    /// slot keeps its native offsets and carries a private side region.
    Split,
}
impl Scratch {
    // TODO(rusty-bends-overhaul): Split exactly when the layout is long and all
    // 48 DeltaNet layers of the T256 graph take FP8 QKVZ and fuse the FP8 output.
    // Every other layout keeps the native footprint.
    pub(crate) fn plan(long: bool, graphs: &[(u32, GraphBuilder)]) -> Result<Self> {
        let Some((_, g)) = graphs.iter().find(|(t, _)| *t == 256) else {
            return Ok(Self::Native);
        };
        if !long {
            return Ok(Self::Native);
        }
        let (mut quant, mut fused, mut posts) = (0, 0, 0);
        for n in g.node_io_views() {
            if super::super::layout::layer(n.name).is_none() {
                continue;
            }
            if n.name.ends_with("_qkvz_gemm") && n.guid == "fp8_gemm_bf16" {
                quant += 1;
            }
            if n.name.ends_with("_gdn_post") {
                posts += 1;
                fused += usize::from(n.guid == "gaudium_gdn_post_fp8");
            }
        }
        match (quant, fused, posts) {
            (DELTANET, DELTANET, DELTANET) => Ok(Self::Split),
            (_, 0, DELTANET) => Ok(Self::Native),
            _ => Err(format!(
                "mixed DeltaNet prompt precision: {quant} FP8 QKVZ, {fused} FP8 of {posts} outputs"
            )
            .into()),
        }
    }
    const fn work(self) -> u64 {
        match self {
            Self::Native => NATIVE,
            Self::Split => NATIVE + SIDE,
        }
    }
    /// HBM bytes of the shared prompt recurrence workspace.
    pub(crate) const fn bytes(self) -> u64 {
        4 * ID + SLOTS * self.work()
    }
}

// TODO(rusty-bends-overhaul): only a native 256-row tile of a Split layout,
// sequential or paired, splits its stages, and only with FP8 QKVZ. A native
// span always has the exact size of its layout's geometry.
pub(super) fn admit(v: &Views<'_>, fp8_qkvz: bool) -> Result<bool> {
    let Some(full) = v.native else {
        return Ok(false);
    };
    let geometry = v.layout.recurrence;
    if full.bytes() != geometry.bytes() {
        return Err("prompt scratch does not match its layout".into());
    }
    if geometry != Scratch::Split || v.t != 256 {
        return Ok(false);
    }
    if !v.layout.long() || !fp8_qkvz {
        return Err("split DeltaNet stages need a long FP8 layout".into());
    }
    Ok(true)
}

// The split stages of a long FP8 256-row tile. Each pair computes exactly
// what its fused kernel computes, one special-function table per kernel.
// Causal convolution and SiLU of all 80 channel blocks. V goes to its
// chunked operand, and the 32 Q/K blocks go to the side buffer.
const CP_SPLIT_CONV: [u8; 48] = pin(
    "92f30221dd465d10f35e9d021a5eb117b93155a02b7bca5362b2764573aed1519c2399425009968bd77a8cfbbb6373e1",
);
// L2 norm, Q scale and GQA repeat of that buffer into the Q and K operands.
const CP_SPLIT_QK: [u8; 48] = pin(
    "62a75f9546c2f9ad687c308b8e4a7c1f998ade22b340ec3c6d2a3f4ce4c49662a9255353afebd39e6ffb9c7e2d2ac0de",
);
// The per-row RMS ratio of each recurrence output head.
const CP_SPLIT_RATIO: [u8; 48] = pin(
    "980fb54f47724749e52e3d2d8ebe468e2668ba7dfa9248c51542dce2768f8eb25934cf7c7ca52a84068587346cec692e",
);
// Gated norm with those ratios and the FP8 cast, two heads per store.
const CP_SPLIT_GATE: [u8; 48] = pin(
    "2514a8242db9fbfe08053ad520da5a3ccc29a0f4ca0af79a05ee2b1f5332c7226a5b24e93dc4e56acbeaa74e6a8316b4",
);
// Scalars: 256 rows, 64-row chunks (flags bits 16 and up), 64-row groups.
fn split_prep() -> [Program; 2] {
    [
        signature!(
            "direct_prompt_prepa_gaudi2.o", CP_SPLIT_CONV,
            space([80, 4, 1, 1, 1], [14, 1, 1, 1, 1]), [256, 64 << 16, 64],
            Input(Bf16) => [16384, 256],
            Input(F32) => [10240, 4],
            Input(F32) => [10240, 3, 1],
            Input(F32) => [10240],
            Input(I32) => [2],
            Output(F32) => [128, 256, 32],
            Output(F32) => [128, 64, 48, 4],
            Output(F32) => [10240, 3],
            Output(F32) => [10240, 3, 1],
        ),
        signature!(
            "gdn_prepb_gaudi2.o", CP_SPLIT_QK,
            space([32, 4, 1, 1, 1], [6, 1, 1, 1, 1]), [256, 64, 64],
            Input(F32) => [128, 256, 32],
            Output(F32) => [128, 64, 48, 4],
            Output(F32) => [128, 64, 48, 4],
        ),
    ]
}
fn split_post() -> [Program; 2] {
    [
        signature!(
            "gdn_posta_gaudi2.o", CP_SPLIT_RATIO,
            space([48, 4, 1, 1, 1], [8, 1, 1, 1, 1]), [256, 64, 64],
            Input(F32) => [128, 128, 48, 4],
            Output(F32) => [64, 256, 48],
        ),
        signature!(
            "direct_prompt_postb_gaudi2.o", CP_SPLIT_GATE,
            space([24, 1, 1, 1, 1], [1, 1, 1, 1, 1]), [256],
            Input(F32) => [128, 128, 48, 4],
            Input(Bf16) => [16384, 256],
            Input(F32) => [128],
            Input(F32) => [1],
            Input(F32) => [64, 256, 48],
            Output(Fp8_143) => [6144, 256],
        ),
    ]
}

macro_rules! by_n {
    ($k:ident,$n:expr,$d:literal,$j:literal) => {
        match $n {
            1 => $k!(1, 64, $d, $j, 0),
            2 => $k!(2, 128, $d, $j, 0),
            4 => $k!(4, 256, $d, $j, 0),
            _ => return Err("unexpected FP32 batch count".into()),
        }
    };
}
fn add_op(bytes: u64) -> Result<Program> {
    let v = bytes / 256;
    if v * 256 != bytes {
        return Err("misaligned addition".into());
    }
    Ok(match v {
        3072 => add!(0, 0, 0, 0, 3072),
        6144 => add!(0, 0, 0, 0, 6144),
        12288 => add!(0, 0, 0, 0, 12288),
        24576 => add!(0, 0, 0, 0, 24576),
        49152 => add!(0, 0, 0, 0, 49152),
        _ => return Err("unqualified addition".into()),
    })
}

// Three DeltaNet layers per four-layer group. All read the same identity.
fn scratch(
    geometry: Scratch,
    full: Span,
    layer: usize,
    n: u32,
) -> Result<(Span, Span, Span, Span, Span)> {
    // TODO(rusty-bends-overhaul): stage j contains either one block of four
    // consecutive layers, or the two disjoint consecutive halves of such
    // a block. Fourth layers are attention. The stage drains before reuse.
    // The native views of a slot never reach its side region.
    if full.bytes() != geometry.bytes() || layer >= 64 || layer % 4 == 3 || ![1, 2, 4].contains(&n)
    {
        return Err("unexpected prompt scratch".into());
    }
    let m = u64::from(n);
    let id = full.subspan(0, ID * m)?;
    let w = full.subspan(4 * ID + geometry.work() * (layer % 4) as u64, NATIVE)?;
    let gb = w.subspan(0, 128 * 64 * 4 * m)?;
    let gbt = w.subspan(gb.bytes(), gb.bytes())?;
    let x = w.subspan(gb.bytes() * 2, STRIPE * m)?;
    let tail = gb.bytes() * 2 + x.bytes();
    Ok((id, gb, gbt, x, w.subspan(tail, w.bytes() - tail)?))
}
#[derive(Clone, Copy, Debug)]
struct Side {
    conv: Span,
    ratio: Span,
}
// TODO(rusty-bends-overhaul): each DeltaNet slot owns one side region,
// disjoint from every native view and from the other slots.
fn side(geometry: Scratch, full: Span, layer: usize) -> Result<Side> {
    if geometry != Scratch::Split
        || full.bytes() != geometry.bytes()
        || layer >= 64
        || layer % 4 == 3
    {
        return Err("unexpected split DeltaNet scratch".into());
    }
    let base = 4 * ID + geometry.work() * (layer % 4) as u64 + NATIVE;
    Ok(Side {
        conv: full.subspan(base + CONV.0, CONV.1)?,
        ratio: full.subspan(base + RATIO.0, RATIO.1)?,
    })
}
pub(crate) fn identity() -> Vec<u8> {
    let mut a = vec![0u8; 4 * ID as usize];
    for j in 0..128 * 4 {
        let i = (j * 128 + j % 128) * 4;
        a[i..i + 4].copy_from_slice(&1f32.to_le_bytes())
    }
    a
}
impl Lower<'_> {
    fn cp(&mut self, p: Program, spans: &[Span]) -> Result<()> {
        let index = self.lib.texts.load(p, self.dir)?;
        let io = p.args(spans)?;
        self.calls.push(Call::Kernel(index, io));
        Ok(())
    }
    // TODO(rusty-bends-overhaul): each stack is packed, only an exact read/read
    // alias (K times K-transpose) is legal, and the output is always fresh.
    fn mm(
        &mut self,
        batch: u32,
        [m, k, n]: [u32; 3],
        ta: bool,
        tb: bool,
        x: Span,
        y: Span,
        z: Span,
    ) -> Result<()> {
        let view = |s: Span, stride: u32, rows: u32| -> Result<Fp32Matrix> {
            if s.bytes() != 4 * u64::from(batch) * u64::from(stride) * u64::from(rows)
                || s.address() % 128 != 0
            {
                return Err(
                    format!("wrong matrix view {m}/{k}/{n}x{batch} {} bytes", s.bytes()).into(),
                );
            }
            Ok(Fp32Matrix::new(s.address(), s.bytes(), stride))
        };
        if (x == y && (ta || !tb || m != 64 || k != 128 || n != 64))
            || z.overlaps(x)
            || z.overlaps(y)
            || (x.overlaps(y) && x != y)
        {
            return Err("invalid FP32 overlap".into());
        }
        let ctor = if ta {
            DenseF32Batch::transposed_a
        } else {
            DenseF32Batch::new
        };
        let a = if ta { view(x, m, k) } else { view(x, k, m) }?;
        let b = if tb { view(y, k, n) } else { view(y, n, k) }?;
        let op = ctor(
            batch,
            [m, k, n],
            if tb { BLayout::Nk } else { BLayout::Kn },
            a,
            b,
            view(z, n, m)?,
        )?;
        self.calls.push(Call::Project(Operation::DenseF32(op)));
        Ok(())
    }
    fn plus(&mut self, x: Span, y: Span, z: Span) -> Result<()> {
        self.cp(add_op(z.bytes())?, &[x, y, z])
    }
    pub(super) fn expand_chunk(
        &mut self,
        full: Span,
        name: &str,
        guid: &str,
        params: &[u32],
        args: &[Arg<'_>],
    ) -> Result<()> {
        if (self.v.pair && self.v.t != 256) || ![64, 128, 256].contains(&self.v.t) {
            return Err("unsupported FP32 tile".into());
        }
        let n = self.v.t / 64;
        let m = u64::from(n);
        let layer = super::super::layout::layer(name).ok_or("unbound GDN stage")?;
        let spans = args.iter().map(|a| a.span).collect::<Vec<_>>();
        let a = spans.as_slice();
        // Validate the existing ownership and shape before changing the layout.
        let _ = super::match_program(guid, params, args)?.args(a)?;
        let slot = self.v.part("pf_rows", 8)?;
        let geometry = self.v.layout.recurrence;
        let (id, gb, gbt, all_x, rest) = scratch(geometry, full, layer, n)?;
        // Admitted once for the whole lowering, see admit().
        let side = if self.gdn_split {
            Some(side(geometry, full, layer)?)
        } else {
            None
        };
        match guid {
            "gaudium_gdn_prep" => {
                if a[4] != slot {
                    return Err("prefill convolution must use valid rows".into());
                }
                if let Some(side) = side {
                    // The operands of the fused prep, with Q and K passing
                    // through the side buffer. Q, K and V stay chunked.
                    if args[0].dims != [16384, 256] {
                        return Err("split DeltaNet prep needs the fused QKVZ input".into());
                    }
                    let [conv, qk] = split_prep();
                    self.cp(
                        conv,
                        &[a[0], a[1], a[2], a[3], slot, side.conv, a[7], a[8], a[9]],
                    )?;
                    return self.cp(qk, &[side.conv, a[5], a[6]]);
                }
                let program = match args[0].dims[0] {
                    10240 => by_n!(prep, n, 10240, 0),
                    16384 => by_n!(prep, n, 16384, 0),
                    _ => return Err("unqualified input".into()),
                };
                self.cp(program, a)
            }
            "gaudium_gdn_gate" => self.cp(by_n!(gate, n, 0, 0), &[a[0], a[1], a[2], slot, gb]),
            "gaudium_gdn_post" => {
                if side.is_some() {
                    return Err("split DeltaNet stages need the FP8 output".into());
                }
                self.cp(by_n!(post, n, 0, 0), &[all_x, a[1], a[2], a[3]])
            }
            "gaudium_gdn_post_fp8" => {
                if let Some(side) = side {
                    // The ratios are complete before the gated FP8 output.
                    let [ratio, gate] = split_post();
                    self.cp(ratio, &[all_x, side.ratio])?;
                    return self.cp(gate, &[all_x, a[1], a[2], a[3], side.ratio, a[4]]);
                }
                self.cp(by_n!(postq, n, 0, 0), &[all_x, a[1], a[2], a[3], a[4]])
            }
            "gaudium_gdn_f32" => {
                if a[6] != slot {
                    return Err("prefill state must use valid rows".into());
                }
                // The previous run is drained and no X block aliases another live output.
                let mut off = 0;
                let mut take = |bytes: u64| -> Result<Span> {
                    let result = rest.subspan(off, bytes)?;
                    off = off
                        .checked_add(bytes)
                        .and_then(|u| u.checked_next_multiple_of(128))
                        .ok_or("workspace overflow")?;
                    Ok(result)
                };
                let wide = STRIPE * m;
                let narrow = wide / 4;
                let q = a[1];
                let k = a[2];
                let v = a[3];
                let start = take(STRIPE)?;
                let kk = take(narrow)?;
                let qk = take(narrow)?;
                let m3 = take(narrow * 2)?;
                let an = take(narrow)?;
                let gb2 = take(64 * 2 * 48 * 4 * m)?;
                let gq0 = take(wide)?;
                let ak = take(wide)?;
                let gl = take(48 * 4 * m)?;
                let d0n = take(narrow)?;
                let dn = take(narrow)?;
                let dg = take(narrow)?;
                let lp = take(narrow)?;
                let unit = take(narrow)?;
                let y = take(narrow)?;
                let n1 = take(narrow)?;
                let y2 = take(narrow)?;
                let n2 = take(narrow)?;
                let y3 = take(narrow)?;
                let n3 = take(narrow)?;
                let mun = take(narrow)?;
                let mw = take(narrow)?;
                let m2 = take(narrow * 2)?;
                let un = take(narrow * 2)?;
                let cx = take(wide)?;
                let tmp = take(wide)?;
                let ax = take(wide)?;
                let batch = n * 48;
                self.mm(n, [128, 128, 64], false, true, id, gb, gbt)?;
                self.cp(by_n!(statein, n, 0, 0), &[a[0], start])?;
                for (x, z) in [(k, kk), (q, qk)] {
                    self.mm(batch, [64, 128, 64], false, true, x, k, z)?;
                }
                self.cp(
                    by_n!(coeff, n, 0, 0),
                    &[gbt, kk, qk, q, k, m3, an, gb2, gq0, ak, gl],
                )?;
                self.cp(by_n!(solve, n, 0, 0), &[an, gb2, d0n, dn, dg, lp, unit])?;
                for (x, b, z, finish) in [(d0n, lp, y, n1), (y, n1, y2, n2), (y, n2, y3, n3)] {
                    self.mm(batch, [64, 64, 64], false, false, x, b, z)?;
                    self.plus(z, unit, finish)?;
                }
                for (i, o, x, b, z) in [
                    (64, 64, n3, dn, mun),
                    (64, 64, n3, dg, mw),
                    (128, 64, m3, mw, m2),
                    (64, 128, mun, v, un),
                    (128, 128, m3, un, cx),
                    (128, 128, m2, k, tmp),
                ] {
                    self.mm(batch, [i, 64, o], false, false, x, b, z)?;
                }
                self.plus(tmp, gq0, ax)?;
                let mut prev = start;
                for j in 0..n {
                    let slice = |s: Span| s.subspan(STRIPE * u64::from(j), STRIPE);
                    let x = slice(all_x)?;
                    let pred = take(STRIPE)?;
                    let delta = take(STRIPE)?;
                    let next = take(STRIPE)?;
                    self.mm(48, [128; 3], false, false, slice(ax)?, prev, pred)?;
                    self.plus(pred, slice(cx)?, x)?;
                    self.mm(48, [128; 3], true, false, slice(ak)?, x, delta)?;
                    let op = match j {
                        0 => by_n!(fma, n, 0, 0),
                        1 => by_n!(fma, n, 0, 1),
                        2 => by_n!(fma, n, 0, 2),
                        3 => by_n!(fma, n, 0, 3),
                        _ => return Err("invalid chunk".into()),
                    };
                    self.cp(op, &[prev, gl, delta, next])?;
                    prev = next;
                }
                let occupied = rest
                    .address()
                    .checked_sub(gb.address())
                    .and_then(|prefix| prefix.checked_add(off))
                    .ok_or("scratch accounting overflow")?;
                let bound = match n {
                    1 => 48_849_152,
                    2 => 94_552_448,
                    4 => 185_959_168,
                    _ => return Err("bad chunk count".into()),
                };
                if occupied > NATIVE || occupied != bound {
                    return Err(
                        format!("native scratch {occupied} vs {bound} layer {layer}").into(),
                    );
                }
                self.cp(by_n!(stateout, n, 0, 0), &[prev, a[8]])
            }
            _ => Err("unrecognized chunk operation".into()),
        }
    }
}

// Confirm all uses of the split QKV and Z inside the expanded layer. Gate and
// prep must reach the output through the state update without waiting for Z.
pub(super) fn validate(nodes: &[super::Node], start: usize) -> Result<()> {
    let first = nodes.get(start + 5).ok_or("truncated gate")?;
    let Operation::DenseF32(t) = &first.op else {
        return Err("expected FP32 transpose".into());
    };
    let count = t.count() as usize;
    if ![1, 2, 4].contains(&count) {
        return Err("unqualified chunks".into());
    }
    let post = 5 + 20 + 4 * count;
    let group = nodes
        .get(start..=start + post)
        .ok_or("truncated native schedule")?;
    let mut paths = [0u64; 42];
    for (i, node) in group.iter().enumerate() {
        for &p in &node.after {
            if p >= start + i {
                return Err("reversed native edge".into());
            }
            if p >= start {
                let j = p - start;
                paths[i] |= paths[j] | (1 << j);
            }
        }
    }
    let has = |a: usize, b: usize| paths[b] & (1 << a) != 0;
    if !has(0, 3)
        || !has(1, 4)
        || !has(3, 5)
        || !has(4, 7)
        || !has(2, post)
        || !has(3, post)
        || !has(4, post)
        || !(0..count).all(|i| has(5 + 19 + 4 * i + 1, post))
        || (3..post).any(|i| has(2, i))
    {
        return Err(format!(
            "bad expanded split path {:?} {:?}",
            &paths[..=post],
            group.iter().map(|n| &n.after).collect::<Vec<_>>()
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod scratch_tests {
    use super::*;
    #[test]
    fn identity_has_four_separate_diagonals_and_adds_are_exactly_tiled() {
        let bytes = identity();
        assert_eq!(bytes.len() as u64, 4 * ID);
        for (i, word) in bytes.chunks_exact(4).enumerate() {
            let value = if i / 128 % 128 == i % 128 { 1f32 } else { 0f32 };
            assert_eq!(word, value.to_le_bytes());
        }
        for bytes in [STRIPE / 4, STRIPE / 2, STRIPE, 2 * STRIPE, 4 * STRIPE] {
            assert!(add_op(bytes).is_ok());
            assert!(add_op(bytes - 1).is_err());
        }
        assert!(add_op(0).is_err());
        assert!(add_op(3 * STRIPE).is_err());
    }

    #[test]
    fn paired_tiles_cannot_overwrite_each_others_local_views() -> Result<()> {
        use g2cf_exec::arena::Arena;
        for geometry in [Scratch::Native, Scratch::Split] {
            let full = Arena::hbm(0x1001_6000_8000_0000, geometry.bytes())?.backing();
            let end = full.address() + full.bytes();
            for stage in 0..=32usize {
                let mut pools = vec![];
                for g in [stage.checked_sub(1), Some(stage)]
                    .into_iter()
                    .flatten()
                    .filter(|g| *g < 32)
                {
                    for layer in (2 * g)..(2 * g + 2) {
                        if layer % 4 == 3 {
                            assert!(scratch(geometry, full, layer, 4).is_err());
                            assert!(side(geometry, full, layer).is_err());
                            continue;
                        }
                        let extra = side(geometry, full, layer).ok();
                        assert_eq!(extra.is_some(), geometry == Scratch::Split);
                        for width in [1, 2, 4] {
                            let (id, gates, gt, x, t) = scratch(geometry, full, layer, width)?;
                            assert!(id.address() + id.bytes() <= gates.address());
                            assert_eq!(gt.address(), gates.address() + gates.bytes());
                            assert_eq!(x.address(), gt.address() + gt.bytes());
                            assert_eq!(t.address(), x.address() + x.bytes());
                            assert_eq!(t.address() + t.bytes(), gates.address() + NATIVE);
                            // The full slot, side region included, is private to the layer.
                            let top = gates.address() + geometry.work();
                            assert!(top <= end);
                            assert!(pools
                                .iter()
                                .all(|(a, b)| top <= *a || gates.address() >= *b));
                            if let Some(s) = extra {
                                for view in [id, gates, gt, x, t] {
                                    assert!(!s.conv.overlaps(view) && !s.ratio.overlaps(view));
                                }
                                assert!(!s.conv.overlaps(s.ratio));
                                assert_eq!(s.conv.address(), gates.address() + NATIVE);
                                assert_eq!(s.ratio.address() + s.ratio.bytes(), top);
                            }
                            if width == 4 {
                                pools.push((gates.address(), top))
                            }
                        }
                    }
                }
            }
            assert!(scratch(geometry, full, 64, 1).is_err());
            assert!(scratch(geometry, full, 0, 3).is_err());
            assert!(scratch(geometry, full.subspan(0, geometry.bytes() - 128)?, 0, 4).is_err());
        }
        Ok(())
    }

    #[test]
    fn split_geometry_adds_only_the_measured_side_regions() -> Result<()> {
        use g2cf_exec::arena::Arena;
        // The native footprint is the one before the split, and Split is the
        // prototype measured on the card, with its exact offsets.
        assert_eq!(Scratch::default(), Scratch::Native);
        assert_eq!(Scratch::Native.bytes(), 4 * ID + 3 * (178 << 20));
        assert_eq!(Scratch::Native.bytes(), 560_201_728);
        assert_eq!(Scratch::Split.bytes(), 4 * ID + 3 * (185 << 20));
        assert_eq!(Scratch::Split.bytes(), 582_221_824);
        assert!(185_959_168 <= NATIVE);
        assert_eq!((CONV.1, RATIO.1), (4 << 20, 3 << 20));
        let native = Arena::hbm(0x1001_6000_8000_0000, Scratch::Native.bytes())?.backing();
        let split = Arena::hbm(0x1001_6000_8000_0000, Scratch::Split.bytes())?.backing();
        for layer in (0..64).filter(|l| l % 4 != 3) {
            let slot = (layer % 4) as u64;
            let s = side(Scratch::Split, split, layer)?;
            let base = split.address() + 4 * ID + (185 << 20) * slot + (178 << 20);
            assert_eq!((s.conv.address(), s.conv.bytes()), (base, 4 << 20));
            assert_eq!(
                (s.ratio.address(), s.ratio.bytes()),
                (base + (4 << 20), 3 << 20)
            );
            assert!(s.conv.address() % 128 == 0 && s.ratio.address() % 128 == 0);
            for n in [1, 2, 4] {
                let a = scratch(Scratch::Native, native, layer, n)?;
                let b = scratch(Scratch::Split, split, layer, n)?;
                assert_eq!(
                    a.1.address(),
                    native.address() + 4 * ID + (178 << 20) * slot
                );
                assert_eq!(b.1.address(), split.address() + 4 * ID + (185 << 20) * slot);
                assert_eq!(a.0, b.0);
                assert_eq!(
                    [a.1.bytes(), a.2.bytes(), a.3.bytes(), a.4.bytes()],
                    [b.1.bytes(), b.2.bytes(), b.3.bytes(), b.4.bytes()]
                );
            }
            assert!(side(Scratch::Native, native, layer).is_err());
            assert!(side(Scratch::Split, native, layer).is_err());
            assert!(side(Scratch::Native, split, layer).is_err());
            assert!(scratch(Scratch::Split, native, layer, 4).is_err());
            assert!(scratch(Scratch::Native, split, layer, 4).is_err());
        }
        assert!(side(Scratch::Split, split, 64).is_err());
        Ok(())
    }

    fn deltanet(qkvz: &str, post: impl Fn(usize) -> &'static str, skip: usize) -> GraphBuilder {
        use crate::synapse::ffi::SynDataType::Bf16;
        let mut g = GraphBuilder::new("split_admission".to_owned());
        let x = g.add_intermediate("x", Bf16, &[128]);
        for (i, layer) in (0..64).filter(|l| l % 4 != 3).enumerate() {
            let y = g.add_intermediate(format!("L{layer}_y"), Bf16, &[128]);
            g.add_node(qkvz, format!("L{layer}_qkvz_gemm"), &[x], &[y], &[]);
            if i != skip {
                let z = g.add_intermediate(format!("L{layer}_z"), Bf16, &[128]);
                g.add_node(post(i), format!("L{layer}_gdn_post"), &[y], &[z], &[]);
            }
        }
        g
    }

    #[test]
    fn only_long_all_fp8_fused_layouts_split() -> Result<()> {
        const FUSED: &str = "gaudium_gdn_post_fp8";
        const PLAIN: &str = "gaudium_gdn_post";
        let plan = |long, t, g| Scratch::plan(long, &[(t, g)]);
        let fp8 = || deltanet("fp8_gemm_bf16", |_| FUSED, usize::MAX);
        assert_eq!(plan(true, 256, fp8())?, Scratch::Split);
        assert_eq!(plan(false, 256, fp8())?, Scratch::Native);
        assert_eq!(plan(true, 128, fp8())?, Scratch::Native);
        assert_eq!(Scratch::plan(true, &[])?, Scratch::Native);
        let bf16 = deltanet("gemm", |_| PLAIN, usize::MAX);
        assert_eq!(plan(true, 256, bf16)?, Scratch::Native);
        let unfused = deltanet("fp8_gemm_bf16", |_| PLAIN, usize::MAX);
        assert_eq!(plan(true, 256, unfused)?, Scratch::Native);
        // Mixed precisions and missing layers are refused, never half split.
        let one = deltanet("fp8_gemm_bf16", |i| if i == 7 { PLAIN } else { FUSED }, 99);
        assert!(plan(true, 256, one).is_err());
        assert!(plan(true, 256, deltanet("gemm", |_| FUSED, usize::MAX)).is_err());
        assert!(plan(true, 256, deltanet("fp8_gemm_bf16", |_| FUSED, 5)).is_err());
        assert!(plan(true, 256, deltanet("fp8_gemm_bf16", |_| PLAIN, 5)).is_err());
        Ok(())
    }

    #[test]
    fn admission_is_explicit_and_narrow() -> Result<()> {
        use super::super::super::layout::Layout;
        use g2cf_exec::arena::Arena;
        let slab = Arena::hbm(0x1001_6000_8000_0000, 1 << 20)?.backing();
        let spans = |g: Scratch| -> Result<Span> {
            Ok(Arena::hbm(0x1001_6000_8000_0000, g.bytes())?.backing())
        };
        for long in [false, true] {
            for geometry in [Scratch::Native, Scratch::Split] {
                let mut l = Layout::default();
                l.pinned_kv = u64::from(long);
                l.recurrence = geometry;
                for t in [1, 8, 16, 64, 128, 256] {
                    for (pair, odd) in [(false, false), (true, false), (true, true)] {
                        let mut v = l.bind(slab, t, odd)?;
                        v.pair = pair;
                        for fp8 in [false, true] {
                            assert!(!admit(&v, fp8)?);
                        }
                        for other in [Scratch::Native, Scratch::Split] {
                            v.native = Some(spans(other)?);
                            for fp8 in [false, true] {
                                let got = admit(&v, fp8);
                                if other != geometry {
                                    assert!(got.is_err());
                                } else if geometry == Scratch::Native || t != 256 {
                                    assert!(!got?);
                                } else {
                                    assert_eq!(got.ok(), (long && fp8).then_some(true));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod split_lowering {
    use super::super::super::{graphs, layout, plan_context, tests::model, LONG};
    use super::super::{lower, stagger, Call, Library, Section};
    use super::*;
    use g2cf_exec::arena::Arena;
    use std::collections::{BTreeMap, BTreeSet};

    const SPLIT: [&str; 4] = [
        "direct_prompt_prepa_gaudi2.o",
        "gdn_prepb_gaudi2.o",
        "gdn_posta_gaudi2.o",
        "direct_prompt_postb_gaudi2.o",
    ];
    const FUSED: [&str; 2] = ["gdn_batch_prep_gaudi2.o", "gdn_batch_post_fp8_gaudi2.o"];

    fn kernels(lib: &Library, parts: &[Section]) -> BTreeMap<&'static str, Vec<Vec<Span>>> {
        let mut found: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for call in parts.iter().flat_map(|p| &p.calls) {
            if let Call::Kernel(slot, io) = call {
                found
                    .entry(lib.texts.programs[*slot].file)
                    .or_default()
                    .push(io.iter().map(|t| t.buffer).collect());
            }
        }
        found
    }
    fn count(k: &BTreeMap<&'static str, Vec<Vec<Span>>>, file: &str) -> usize {
        k.get(file).map_or(0, Vec::len)
    }
    fn size(parts: &[Section]) -> (usize, usize, u32, usize) {
        (
            parts.len(),
            parts.iter().map(Section::len).sum(),
            parts.iter().map(Section::tiles).sum(),
            parts
                .iter()
                .flat_map(|p| &p.order.runs)
                .filter(|(_, pattern)| pattern.len() == 9)
                .count(),
        )
    }

    // Every DeltaNet layer of a split tile runs the four split stages in
    // place of the fused prep and FP8 output, through its own slot's side
    // region, and nothing else in the program changes.
    fn check_split(lib: &Library, parts: &[Section], full: Span, layers: usize) -> Result<()> {
        let k = kernels(lib, parts);
        for file in SPLIT {
            assert_eq!(count(&k, file), layers, "{file}");
        }
        for file in FUSED {
            assert_eq!(count(&k, file), 0, "{file}");
        }
        let sides = (0..3)
            .map(|slot| side(Scratch::Split, full, slot))
            .collect::<Result<Vec<_>>>()?;
        let used = |file: &str, arg: usize| -> BTreeSet<_> {
            k[file]
                .iter()
                .map(|io| (io[arg].address(), io[arg].bytes()))
                .collect()
        };
        let conv: BTreeSet<_> = sides
            .iter()
            .map(|s| (s.conv.address(), s.conv.bytes()))
            .collect();
        let ratio: BTreeSet<_> = sides
            .iter()
            .map(|s| (s.ratio.address(), s.ratio.bytes()))
            .collect();
        assert_eq!(used(SPLIT[0], 5), conv);
        assert_eq!(used(SPLIT[1], 0), conv);
        assert_eq!(used(SPLIT[2], 1), ratio);
        assert_eq!(used(SPLIT[3], 4), ratio);
        Ok(())
    }

    // Each runtime T256 variant: sequential full width over SRAM (both
    // parities), the early view, and both paired tiles.
    fn variants<'a>(
        l: &'a layout::Layout,
        slab: Span,
        local: layout::Local,
        full: Option<Span>,
    ) -> Result<Vec<layout::Views<'a>>> {
        use super::super::super::commands::Attention::Early;
        let mut out = vec![];
        for odd in [false, true] {
            let mut v = l.bind(slab, 256, odd)?;
            v.local = Some(local);
            v.native = full;
            out.push(v);
        }
        let mut v = l.bind(slab, 256, false)?;
        v.attention = Early;
        v.native = full;
        out.push(v);
        for odd in [false, true] {
            let mut v = l.bind(slab, 256, odd)?;
            v.pair = true;
            v.native = full;
            out.push(v);
        }
        Ok(out)
    }

    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn long_fp8_tiles_split_every_deltanet_layer_in_place() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let dir: &std::path::Path = dir.as_ref();
        for fp8 in [true, false] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, LONG)?;
            let gs = graphs(&s, &d);
            let mut l = layout::Layout::plan(&gs, true)?;
            l.split_k0 = true;
            let planned = l.recurrence;
            assert_eq!(planned == Scratch::Split, fp8);
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
            let local =
                layout::Local::new(memory.persistent(layout::Local::bytes(fp8), 128)?, fp8)?;
            let mut lib = Library::new();
            let g = &gs.iter().find(|(t, _)| *t == 256).ok_or("no T256 graph")?.1;
            // Lower every variant with the planned geometry, then the native one.
            let mut sizes = vec![];
            for geometry in [planned, Scratch::Native] {
                l.recurrence = geometry;
                let full = Arena::hbm(slab.address() + l.bytes, geometry.bytes())?.backing();
                let mut round = vec![];
                for v in variants(&l, slab, local, Some(full))? {
                    let parts = lower(g, v, &mut lib, dir, v.pair)?;
                    if geometry == Scratch::Split {
                        check_split(&lib, &parts, full, 48)?;
                    } else {
                        let k = kernels(&lib, &parts);
                        assert!(SPLIT.iter().all(|f| count(&k, f) == 0));
                        assert_eq!(count(&k, FUSED[0]), 48);
                        assert_eq!(count(&k, FUSED[1]), if fp8 { 48 } else { 0 });
                    }
                    round.push(size(&parts));
                }
                // The late tile without its own native span keeps the fused
                // catalog stages.
                let mut late = l.bind(slab, 256, true)?;
                late.pair = true;
                let parts = lower(g, late, &mut lib, dir, true)?;
                let k = kernels(&lib, &parts);
                assert!(SPLIT.iter().all(|f| count(&k, f) == 0));
                for right in [None, Some(full)] {
                    let mut v = l.bind(slab, 256, false)?;
                    v.native = Some(full);
                    let stages = stagger::paired(g, v, right, &mut lib, dir)?;
                    assert_eq!(stages.len(), stagger::STAGES);
                }
                // Narrower tiles never split, whatever the geometry.
                for (t, narrow) in gs.iter().filter(|(t, _)| [64, 128].contains(t)) {
                    let mut v = l.bind(slab, *t, false)?;
                    v.native = Some(full);
                    let parts = lower(narrow, v, &mut lib, dir, true)?;
                    let k = kernels(&lib, &parts);
                    assert!(SPLIT.iter().all(|f| count(&k, f) == 0));
                }
                // A span of the other geometry is refused.
                let other = if geometry == Scratch::Split {
                    Scratch::Native
                } else {
                    Scratch::Split
                };
                let wrong = Arena::hbm(slab.address() + l.bytes, other.bytes())?.backing();
                for v in variants(&l, slab, local, Some(wrong))? {
                    assert!(lower(g, v, &mut lib, dir, v.pair).is_err());
                }
                sizes.push(round);
            }
            // Split adds exactly two calls per DeltaNet layer and no MME
            // work, and only reorders within the split layers.
            let (split, native) = (&sizes[0], &sizes[1]);
            for (a, b) in split.iter().zip(native) {
                if fp8 {
                    assert_eq!((a.0, a.1, a.2, a.3), (b.0, b.1 + 96, b.2, 48));
                    assert_eq!(b.3, 0);
                } else {
                    assert_eq!(a, b);
                }
            }
            // A BF16 graph never lowers into a Split layout.
            if !fp8 {
                l.recurrence = Scratch::Split;
                let full = Arena::hbm(slab.address() + l.bytes, Scratch::Split.bytes())?.backing();
                for v in variants(&l, slab, local, Some(full))? {
                    assert!(lower(g, v, &mut lib, dir, v.pair).is_err());
                }
            }
        }
        Ok(())
    }
}

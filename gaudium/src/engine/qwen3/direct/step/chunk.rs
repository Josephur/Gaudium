//! Prompt DeltaNet in 64-row chunks. The bulk products cover the 48 heads of
//! every chunk. Only the state update remains ordered across chunks. Keep the
//! FP32 residuals as separate operations, except for the final state update.
use super::{
    abi::{pin, signature, space},
    Arg, Call, Lower, Operation, Program, Result, Span,
};
use g2cf_exec::tpc::{
    Element::*,
    Operand::{Input, Output},
};
use g2cf_mme_desc::{BLayout, DenseF32Batch, DenseF32Selection, Fp32Matrix, KHalf};

/// Private T512 FP8 experiment with the stock FP32 output update
/// (`DenseF32Batch::add_to_output`). Every other tile and precision keeps
/// the TPC additions. One-line switch for a test build:
/// `pub(crate) const SEED: Seed = Seed::Seeded;`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seed {
    /// Separate TPC additions for AX and every X block.
    Base,
    /// AX is one update of the coeff GQ0 store. CX is stored into all X,
    /// then eight disjoint X updates add AX·S to it.
    Seeded,
    /// Seeded, and every delta product reduces only physical K rows 64..127
    /// of AK. Exact only if AK rows 0..63 are zero and X is finite, which
    /// nothing here proves. Measurement only.
    SeededHalf,
}
pub(crate) const SEED: Seed = Seed::Seeded;

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<Seed>> = const { std::cell::Cell::new(None) };
}
pub(super) fn seed_mode() -> Seed {
    #[cfg(test)]
    if let Some(s) = FORCED.with(|f| f.get()) {
        return s;
    }
    SEED
}
/// Lower `f` as if SEED were `mode`, on this test thread only.
#[cfg(test)]
pub(super) fn with_seed<T>(mode: Seed, f: impl FnOnce() -> T) -> T {
    let old = FORCED.with(|c| c.replace(Some(mode)));
    let out = f();
    FORCED.with(|c| c.set(old));
    out
}
// TODO(rusty-bends-overhaul): only a split long FP8 512-row tile (eight
// chunks) selects seed updates. Every other tile lowers exactly as Base.
pub(super) const fn admit(mode: Seed, chunks: u32, split: bool, rows: u32, fp8: bool) -> Seed {
    if chunks == 8 && split && rows == 512 && fp8 {
        mode
    } else {
        Seed::Base
    }
}
/// Calls of one lowered recurrence with `chunks` 64-row chunks. A seeded
/// recurrence drops the AX addition and one addition per X block.
pub(super) const fn recurrence_calls(chunks: usize, seeded: bool) -> usize {
    if seeded {
        19 + 3 * chunks
    } else {
        20 + 4 * chunks
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sel {
    Plain,
    Add,
    Upper,
}
// The checked ordinary product with at most one explicit selection.
fn select(op: DenseF32Batch, sel: Sel) -> Result<DenseF32Batch> {
    Ok(match sel {
        Sel::Plain => op,
        Sel::Add => op.add_to_output()?,
        Sel::Upper => op.k_half(KHalf::Upper)?,
    })
}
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
    "08558056a2990158bed56630d86f9bf73acfcb30703e5fc31e65bf87494daa47c5153f1af1e8a96630708a3a0cace7e9",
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
// The largest layout, including interleaved gate storage, uses 185959168 bytes.

fn split_prep()->(Program,Program){
    let a=signature!("direct_prompt_prepa_gaudi2.o",pin("92f30221dd465d10f35e9d021a5eb117b93155a02b7bca5362b2764573aed1519c2399425009968bd77a8cfbbb6373e1"),
        space([80,4,1,1,1],[14,1,1,1,1]),[256,64<<16,64],
        Input(Bf16)=>[16384,256],
        Input(F32)=>[10240,4], Input(F32)=>[10240,3,1],
        Input(F32)=>[10240], Input(I32)=>[2],
        Output(F32)=>[128,256,32], Output(F32)=>[128,64,48,4],
        Output(F32)=>[10240,3], Output(F32)=>[10240,3,1],
    );
    let b=signature!("gdn_prepb_gaudi2.o",pin("62a75f9546c2f9ad687c308b8e4a7c1f998ade22b340ec3c6d2a3f4ce4c49662a9255353afebd39e6ffb9c7e2d2ac0de"),
        space([32,4,1,1,1],[6,1,1,1,1]),[256,64,64],
        Input(F32)=>[128,256,32],
        Output(F32)=>[128,64,48,4], Output(F32)=>[128,64,48,4],
    );
    (a,b)
}
fn split_post()->(Program,Program){
    let a=signature!("gdn_posta_gaudi2.o",pin("980fb54f47724749e52e3d2d8ebe468e2668ba7dfa9248c51542dce2768f8eb25934cf7c7ca52a84068587346cec692e"),
        space([48,4,1,1,1],[8,1,1,1,1]),[256,64,64],
        Input(F32)=>[128,128,48,4], Output(F32)=>[64,256,48],
    );
    let b=signature!("direct_prompt_postb_gaudi2.o",pin("2514a8242db9fbfe08053ad520da5a3ccc29a0f4ca0af79a05ee2b1f5332c7226a5b24e93dc4e56acbeaa74e6a8316b4"),
        space([24,1,1,1,1],[1,1,1,1,1]),[256],
        Input(F32)=>[128,128,48,4], Input(Bf16)=>[16384,256],
        Input(F32)=>[128], Input(F32)=>[1], Input(F32)=>[64,256,48],
        Output(Fp8_143)=>[6144,256],
    );
    (a,b)
}
fn double_prep()->(Program,Program){
    let a=signature!("direct_prompt_prepa_gaudi2.o",pin("92f30221dd465d10f35e9d021a5eb117b93155a02b7bca5362b2764573aed1519c2399425009968bd77a8cfbbb6373e1"),
        space([80,8,1,1,1],[14,2,1,1,1]),[512,64<<16,64],
        Input(Bf16)=>[16384,512],
        Input(F32)=>[10240,4], Input(F32)=>[10240,3,1],
        Input(F32)=>[10240], Input(I32)=>[2],
        Output(F32)=>[128,512,32], Output(F32)=>[128,64,48,8],
        Output(F32)=>[10240,3], Output(F32)=>[10240,3,1],
    );
    let b=signature!("gdn_prepb_gaudi2.o",pin("62a75f9546c2f9ad687c308b8e4a7c1f998ade22b340ec3c6d2a3f4ce4c49662a9255353afebd39e6ffb9c7e2d2ac0de"),
        space([32,8,1,1,1],[6,2,1,1,1]),[512,64,64],
        Input(F32)=>[128,512,32],
        Output(F32)=>[128,64,48,8], Output(F32)=>[128,64,48,8],
    );
    (a,b)
}
fn double_post()->(Program,Program){
    let a=signature!("gdn_posta_gaudi2.o",pin("980fb54f47724749e52e3d2d8ebe468e2668ba7dfa9248c51542dce2768f8eb25934cf7c7ca52a84068587346cec692e"),
        space([48,8,1,1,1],[8,2,1,1,1]),[512,64,64],
        Input(F32)=>[128,128,48,8], Output(F32)=>[64,512,48],
    );
    let b=signature!("direct_prompt_postb_gaudi2.o",pin("2514a8242db9fbfe08053ad520da5a3ccc29a0f4ca0af79a05ee2b1f5332c7226a5b24e93dc4e56acbeaa74e6a8316b4"),
        space([24,1,1,1,1],[1,1,1,1,1]),[512],
        Input(F32)=>[128,128,48,8], Input(Bf16)=>[16384,512],
        Input(F32)=>[128], Input(F32)=>[1], Input(F32)=>[64,512,48],
        Output(Fp8_143)=>[6144,512],
    );
    (a,b)
}
const ID: u64 = 128 * 128 * 4;
// TODO(rusty-bends-overhaul): a stage holds the main workspace of the widest
// native tile, then the split prep and post tail. Narrower layouts keep the
// original four-chunk footprint. Every tile has at most `chunks` chunks.
const fn chunks(rows: u32) -> u64 {
    if rows > 256 {
        8
    } else {
        4
    }
}
const fn work(chunks: u64) -> u64 {
    if chunks == 8 {
        368 << 20
    } else {
        185 << 20
    }
}
// Split prep output (one MiB per chunk) and post ratios (3/4 MiB per chunk).
const fn tail(chunks: u64) -> u64 {
    chunks * (7 << 18)
}
/// HBM of the native prompt recurrence for the widest lowered prompt tile.
pub(crate) const fn storage(rows: u32) -> u64 {
    let c = chunks(rows);
    c * ID + 3 * work(c)
}
fn capacity(full: Span) -> Result<u64> {
    [4, 8]
        .into_iter()
        .find(|&c| full.bytes() == c * ID + 3 * work(c))
        .ok_or_else(|| "unexpected prompt scratch".into())
}

macro_rules! by_n {
    ($k:ident,$n:expr,$d:literal,$j:literal) => {
        match $n {
            1 => $k!(1, 64, $d, $j, 0),
            2 => $k!(2, 128, $d, $j, 0),
            4 => $k!(4, 256, $d, $j, 0),
            8 => $k!(8,512,$d,$j,0),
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
        98304 => add!(0, 0, 0, 0, 98304),
        _ => return Err("unqualified addition".into()),
    })
}

// Three DeltaNet layers per four-layer group. All read the same identity.
fn scratch(full: Span, layer: usize, n: u32) -> Result<(Span, Span, Span, Span, Span)> {
    // TODO(rusty-bends-overhaul): stage j contains either one block of four
    // consecutive layers, or the two disjoint consecutive halves of such
    // a block. Fourth layers are attention. The stage drains before reuse.
    let c = capacity(full)?;
    if layer >= 64 || layer % 4 == 3 || ![1, 2, 4, 8].contains(&n) || u64::from(n) > c {
        return Err("unexpected prompt scratch".into());
    }
    let m = u64::from(n);
    let id = full.subspan(0, ID * m)?;
    let w = full.subspan(c * ID + work(c) * (layer % 4) as u64, work(c))?;
    let gb = w.subspan(0, 128 * 64 * 4 * m)?;
    let gbt = w.subspan(gb.bytes(), gb.bytes())?;
    let x = w.subspan(gb.bytes() * 2, STRIPE * m)?;
    let tail = gb.bytes() * 2 + x.bytes();
    Ok((id, gb, gbt, x, w.subspan(tail, w.bytes() - tail)?))
}
pub(crate) fn identity(rows: u32) -> Vec<u8> {
    let c = chunks(rows) as usize;
    let mut a = vec![0u8; c * ID as usize];
    for j in 0..128 * c {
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
    fn mm(
        &mut self,
        batch: u32,
        shape: [u32; 3],
        ta: bool,
        tb: bool,
        x: Span,
        y: Span,
        z: Span,
    ) -> Result<()> {
        self.mm_with(batch, shape, ta, tb, x, y, z, Sel::Plain)
    }
    // TODO(rusty-bends-overhaul): each stack is packed, only an exact read/read
    // alias (K times K-transpose) is legal, and the output is always fresh,
    // except an Add update: z lies inside one earlier dense FP32 store of this
    // graph (its seed) with no reader or other update of z in between. The
    // SDK checks that rule and infers the edge from the seed.
    #[allow(clippy::too_many_arguments)]
    fn mm_with(
        &mut self,
        batch: u32,
        [m, k, n]: [u32; 3],
        ta: bool,
        tb: bool,
        x: Span,
        y: Span,
        z: Span,
        sel: Sel,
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
        let op = select(op, sel)?;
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
        if (self.v.pair && self.v.t != 256) || ![64, 128, 256, 512].contains(&self.v.t) {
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
        let (id, gb, gbt, all_x, rest) = scratch(full, layer, n)?;
        let split = matches!(n,4|8) && self.v.layout.long() && self.split.ids.is_empty();
        let c = capacity(full)?;
        let end = work(c) - tail(c);
        let separate = |offset: u64, bytes: u64| -> Result<Span> {
            if offset + bytes > tail(c) {
                return Err("split tail overflow".into());
            }
            Ok(full.subspan(c * ID + work(c) * (layer % 4) as u64 + end + offset, bytes)?)
        };
        match guid {
            "gaudium_gdn_prep" => {
                if a[4] != slot {
                    return Err("prefill convolution must use valid rows".into());
                }
                if split {
                    let y=separate(0,m<<20)?;
                    let (conv,norm)=if n==8 {double_prep()}else{split_prep()};
                    self.cp(conv,&[a[0],a[1],a[2],a[3],slot,y,a[7],a[8],a[9]])?;
                    return self.cp(norm,&[y,a[5],a[6]]);
                }
                let program = match args[0].dims[0] {
                    10240 => by_n!(prep, n, 10240, 0),
                    16384 => by_n!(prep, n, 16384, 0),
                    _ => return Err("unqualified input".into()),
                };
                self.cp(program, a)
            }
            "gaudium_gdn_gate" => self.cp(by_n!(gate, n, 0, 0), &[a[0], a[1], a[2], slot, gb]),
            "gaudium_gdn_post" => self.cp(by_n!(post, n, 0, 0), &[all_x, a[1], a[2], a[3]]),
            "gaudium_gdn_post_fp8" => {
                if split && n == 8 && self.halves() {
                    // Two 256-row post calls on the chunk halves 0..4 and
                    // 4..8, with the 256-row programs of a T256 tile. Every
                    // row and head is normalized and gated by the same code,
                    // and the projection of rows 0..256 can start on the MME
                    // while the TPC posts rows 256..512.
                    let rat = separate(m << 20, (3 * m) << 18)?;
                    let (norm, gate) = split_post();
                    let half = |s: Span, h: u64| s.subspan(h * (s.bytes() / 2), s.bytes() / 2);
                    for h in 0..2 {
                        let (x, r) = (half(all_x, h)?, half(rat, h)?);
                        self.cp(norm, &[x, r])?;
                        self.cp(gate, &[x, half(a[1], h)?, a[2], a[3], r, half(a[4], h)?])?;
                    }
                    return Ok(());
                }
                if split {
                    let rat=separate(m<<20,3*m<<18)?;
                    let (norm,gate)=if n==8 {double_post()}else{split_post()};
                    self.cp(norm,&[all_x,rat])?;
                    return self.cp(gate,&[all_x,a[1],a[2],a[3],rat,a[4]]);
                }
                self.cp(by_n!(postq, n, 0, 0), &[all_x, a[1], a[2], a[3], a[4]])
            }
            "gaudium_gdn_f32" => {
                if a[6] != slot {
                    return Err("prefill state must use valid rows".into());
                }
                // Seeded modes keep the workspace layout. Unused spans stay reserved.
                let fp8 = name
                    .strip_suffix("gdn")
                    .and_then(|p| self.g.find_tensor(&format!("{p}core_xq")))
                    .is_some_and(|id| {
                        self.g.tensor_dtype(id) == crate::synapse::ffi::SynDataType::Fp8_143
                    });
                let seed = admit(seed_mode(), n, split, self.v.t, fp8);
                let seeded = seed != Seed::Base;
                let half = if seed == Seed::SeededHalf {
                    Sel::Upper
                } else {
                    Sel::Plain
                };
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
                    // Seeded: CX is the FP32 seed of all eight X blocks.
                    (128, 128, m3, un, if seeded { all_x } else { cx }),
                ] {
                    self.mm(batch, [i, 64, o], false, false, x, b, z)?;
                }
                // Seeded: AX = GQ0 + M2·K updates the coeff (TPC) GQ0 store in place.
                let ax = if seeded {
                    self.mm_with(batch, [128, 64, 128], false, false, m2, k, gq0, Sel::Add)?;
                    gq0
                } else {
                    self.mm(batch, [128, 64, 128], false, false, m2, k, tmp)?;
                    self.plus(tmp, gq0, ax)?;
                    ax
                };
                let mut prev = start;
                for j in 0..n {
                    let slice = |s: Span| s.subspan(STRIPE * u64::from(j), STRIPE);
                    let x = slice(all_x)?;
                    let pred = take(STRIPE)?;
                    let delta = take(STRIPE)?;
                    let next = take(STRIPE)?;
                    if seeded {
                        // X_j = CX_j + AX_j·S, one disjoint update of the CX seed.
                        self.mm_with(48, [128; 3], false, false, slice(ax)?, prev, x, Sel::Add)?;
                    } else {
                        self.mm(48, [128; 3], false, false, slice(ax)?, prev, pred)?;
                        self.plus(pred, slice(cx)?, x)?;
                    }
                    // Never combined with an update: delta is a fresh store.
                    self.mm_with(48, [128; 3], true, false, slice(ak)?, x, delta, half)?;
                    let op = match j {
                        0 => by_n!(fma, n, 0, 0),
                        1 => by_n!(fma, n, 0, 1),
                        2 => by_n!(fma, n, 0, 2),
                        3 => by_n!(fma, n, 0, 3),
                        4 => by_n!(fma,n,0,4),
                        5 => by_n!(fma,n,0,5),
                        6 => by_n!(fma,n,0,6),
                        7 => by_n!(fma,n,0,7),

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
                    8 => 368_772_608,
                    _ => return Err("bad chunk count".into()),
                };
                if occupied > end || occupied != bound {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Plain(u32),
    Update(u32),
    Upper(u32),
    Tpc,
    Other,
}
fn step_of(op: &Operation) -> Step {
    match op {
        Operation::DenseF32(p) => match p.selection() {
            None => Step::Plain(p.count()),
            Some(DenseF32Selection::AddToOutput) => Step::Update(p.count()),
            Some(DenseF32Selection::KHalf(KHalf::Upper)) => Step::Upper(p.count()),
            Some(_) => Step::Other,
        },
        Operation::Tpc(_) => Step::Tpc,
        _ => Step::Other,
    }
}
// The seeded recurrence followed by its two split output stages.
#[cfg(test)]
fn seeded_steps(n: u32, half: bool) -> Vec<Step> {
    seeded_steps_with(n, half, false)
}
/// With `halves`, the output norm and gate run once per 256-row half:
/// ratios and gate of rows 0..256, then of rows 256..512.
fn seeded_steps_with(n: u32, half: bool, halves: bool) -> Vec<Step> {
    use Step::*;
    let b = 48 * n;
    let mut s = vec![Plain(n), Tpc, Plain(b), Plain(b), Tpc, Tpc];
    for _ in 0..3 {
        s.extend([Plain(b), Tpc]);
    }
    // MUN, MW, M2, UN, the CX seed, then the AX update of the GQ0 seed.
    s.extend([Plain(b), Plain(b), Plain(b), Plain(b), Plain(b), Update(b)]);
    for _ in 0..n {
        s.extend([Update(48), if half { Upper(48) } else { Plain(48) }, Tpc]);
    }
    // State out, then the split output ratios and the gated FP8 output.
    s.extend([Tpc, Tpc, Tpc]);
    if halves {
        s.extend([Tpc, Tpc]);
    }
    s
}
// TODO(rusty-bends-overhaul): after ordering, the coeff GQ0 store precedes
// the AX update; each X update follows AX, the CX seed and the previous
// state; its delta follows it; both output stages follow every X update
// they read (all X, or the four chunks of their half when halved); and the
// state out follows the last FMA.
#[cfg(test)]
fn check_seeded(steps: &[Step], after: &[&[usize]], start: usize, half: bool) -> Result<()> {
    check_seeded_with(steps, after, start, half, false)
}
// With `halves`, each half's ratios and gate follow the X updates of the
// four chunks that half reads (rows 0..256 are chunks 0..4).
fn check_seeded_with(
    steps: &[Step],
    after: &[&[usize]],
    start: usize,
    half: bool,
    halves: bool,
) -> Result<()> {
    let n = 8u32;
    let want = seeded_steps_with(n, half, halves);
    if steps != want.as_slice() || after.len() != want.len() || want.len() > 64 {
        return Err(format!("unexpected seeded recurrence {steps:?}").into());
    }
    let mut paths = vec![0u64; want.len()];
    for (i, edges) in after.iter().enumerate() {
        for &p in *edges {
            if p >= start + i {
                return Err("reversed seeded edge".into());
            }
            if p >= start {
                let j = p - start;
                paths[i] |= paths[j] | (1 << j);
            }
        }
    }
    let has = |a: usize, b: usize| paths[b] & (1 << a) != 0;
    let n = n as usize;
    let (coeff, m2, cx, ax, out) = (4, 14, 16, 17, 18 + 3 * n);
    let ok = has(coeff, ax)
        && has(m2, ax)
        && (0..n).all(|j| {
            let x = 18 + 3 * j;
            let state = if j == 0 { 1 } else { x - 1 };
            let stage = if halves && j >= n / 2 { out + 2 } else { out };
            has(cx, x)
                && has(ax, x)
                && has(state, x)
                && has(x, x + 1)
                && has(x + 1, x + 2)
                && has(x, stage + 1)
                && has(x, stage + 2)
        })
        && has(out - 1, out);
    if !ok {
        return Err(format!("bad seeded recurrence path {after:?}").into());
    }
    Ok(())
}
/// Check the seeded T512 recurrence of a split layer starting at `start`.
pub(super) fn validate_seeded(
    nodes: &[super::Node],
    start: usize,
    half: bool,
    halves: bool,
) -> Result<()> {
    let len = seeded_steps_with(8, half, halves).len();
    let group = nodes
        .get(start..start + len)
        .ok_or("truncated seeded recurrence")?;
    let steps = group.iter().map(|n| step_of(&n.op)).collect::<Vec<_>>();
    let after = group.iter().map(|n| n.after.as_slice()).collect::<Vec<_>>();
    check_seeded_with(&steps, &after, start, half, halves)
}

#[cfg(test)]
mod scratch_tests {
    use super::*;
    #[test]
    fn identity_has_separate_diagonals_and_adds_are_exactly_tiled() {
        for (rows, c) in [(64, 4), (256, 4), (512, 8)] {
            let bytes = identity(rows);
            assert_eq!(bytes.len() as u64, c * ID);
            for (i, word) in bytes.chunks_exact(4).enumerate() {
                let value = if i / 128 % 128 == i % 128 { 1f32 } else { 0f32 };
                assert_eq!(word, value.to_le_bytes());
            }
        }
        for bytes in [STRIPE / 4, STRIPE / 2, STRIPE, 2 * STRIPE, 4 * STRIPE, 8 * STRIPE] {
            assert!(add_op(bytes).is_ok());
            assert!(add_op(bytes - 1).is_err());
        }
        assert!(add_op(0).is_err());
        assert!(add_op(3 * STRIPE).is_err());
    }

    #[test]
    fn narrow_layouts_keep_the_four_chunk_footprint() {
        assert_eq!(storage(256), 4 * ID + 3 * (185 << 20));
        assert_eq!(storage(512), 8 * ID + 3 * (368 << 20));
        for c in [4, 8] {
            // The main workspace bound of the widest tile ends before the tail.
            let bound = if c == 8 { 368_772_608 } else { 185_959_168 };
            assert!(bound <= work(c) - tail(c));
            // Split prep (c MiB) and post (3c/4 MiB) fill the tail exactly.
            assert_eq!((c << 20) + (3 * c << 18), tail(c));
        }
    }

    #[test]
    fn paired_tiles_cannot_overwrite_each_others_local_views() -> Result<()> {
        use g2cf_exec::arena::Arena;
        for rows in [256, 512] {
            let c = chunks(rows);
            let full = storage(rows);
            let slab = Arena::hbm(0x1001_6000_8000_0000, full)?.backing();
            let widths: &[u32] = if c == 8 { &[1, 2, 4, 8] } else { &[1, 2, 4] };
            for stage in 0..=32usize {
                let mut pools = vec![];
                for g in [stage.checked_sub(1), Some(stage)]
                    .into_iter()
                    .flatten()
                    .filter(|g| *g < 32)
                {
                    for layer in (2 * g)..(2 * g + 2) {
                        if layer % 4 == 3 {
                            assert!(scratch(slab, layer, 4).is_err());
                            continue;
                        }
                        for &width in widths {
                            let (id, gates, gt, x, t) = scratch(slab, layer, width)?;
                            assert!(id.address() + id.bytes() <= gates.address());
                            assert_eq!(gt.address(), gates.address() + gates.bytes());
                            assert_eq!(x.address(), gt.address() + gt.bytes());
                            assert_eq!(t.address(), x.address() + x.bytes());
                            assert_eq!(t.address() + t.bytes(), gates.address() + work(c));
                            assert!(pools.iter().all(|(a, b)| {
                                t.address() + t.bytes() <= *a || gates.address() >= *b
                            }));
                            if u64::from(width) == c {
                                pools.push((gates.address(), gates.address() + work(c)))
                            }
                        }
                    }
                }
            }
            assert!(scratch(slab, 64, 1).is_err());
            assert!(scratch(slab, 0, 3).is_err());
            assert!(scratch(slab.subspan(0, full - 128)?, 0, 4).is_err());
            if c == 4 {
                assert!(scratch(slab, 0, 8).is_err());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod seeded_tests {
    use super::super::super::{graphs, layout, plan_context, tests::model, LONG};
    use super::super::{lower, pages, Call, Library, Section};
    use super::*;
    use g2cf_exec::arena::Arena;
    use std::collections::BTreeMap;

    type R = (u64, u64);
    fn hit(a: R, b: R) -> bool {
        a.0 < b.0 + b.1 && b.0 < a.0 + a.1
    }
    fn within(inner: R, outer: R) -> bool {
        outer.0 <= inner.0 && inner.0 + inner.1 <= outer.0 + outer.1
    }
    fn r(s: Span) -> R {
        (s.address(), s.bytes())
    }
    #[derive(Clone, Copy, Debug)]
    struct Access {
        r: R,
        write: bool,
        f32: bool,
    }
    fn accesses(lib: &Library, call: &Call) -> Vec<Access> {
        match call {
            Call::Kernel(slot, io) => io
                .iter()
                .zip(lib.texts.programs[*slot].sig.ops)
                .map(|(t, op)| Access {
                    r: r(t.buffer),
                    write: matches!(op, Output(_)),
                    f32: matches!(op, Input(F32) | Output(F32)),
                })
                .collect(),
            Call::Project(op) => {
                let spans = match op {
                    Operation::DenseF32(p) => p.matrix_spans(),
                    Operation::Gemm(g) => g.matrix_spans(),
                    Operation::Fp32(g) => g.matrix_spans(),
                    _ => panic!("unexpected projection"),
                };
                let f32 = matches!(op, Operation::DenseF32(_));
                (0..3)
                    .map(|i| Access {
                        r: spans[i],
                        write: i == 2,
                        f32,
                    })
                    .collect()
            }
            // Conservative: every cast operand is treated as written.
            Call::Cast(_, _, io) => io
                .iter()
                .map(|t| Access {
                    r: r(t.buffer),
                    write: true,
                    f32: false,
                })
                .collect(),
        }
    }
    fn call_step(c: &Call) -> Step {
        match c {
            Call::Project(op) => step_of(op),
            Call::Kernel(..) => Step::Tpc,
            Call::Cast(..) => Step::Other,
        }
    }
    // Sequence of old call indices in final (ordered) position.
    fn sequence(s: &Section) -> Vec<usize> {
        let dest = s.order.inverse(s.len()).unwrap();
        let mut seq = vec![0; dest.len()];
        for (old, &new) in dest.iter().enumerate() {
            seq[new] = old;
        }
        seq
    }
    // The tiled inference rules over the real spans: an overlap with a write
    // orders the later node. An update lies in exactly one earlier access,
    // a dense FP32 store containing it (its seed). Every edge is kept, so
    // reachability equals that of the pruned SDK edges.
    fn infer(lib: &Library, s: &Section, seq: &[usize]) -> Result<Vec<Vec<usize>>> {
        let mut new = vec![0; seq.len()];
        for (k, &old) in seq.iter().enumerate() {
            new[old] = k;
        }
        let mut previous: Vec<(usize, Access)> = vec![];
        let mut after = vec![vec![]; seq.len()];
        for (k, &old) in seq.iter().enumerate() {
            let views = accesses(lib, &s.calls[old]);
            if matches!(&s.calls[old], Call::Project(Operation::DenseF32(p)) if p.adds_to_output())
            {
                for v in views.iter().filter(|v| v.write) {
                    let hits = previous
                        .iter()
                        .filter(|(_, a)| hit(a.r, v.r))
                        .collect::<Vec<_>>();
                    match hits.as_slice() {
                        [(_, seed)] if seed.write && seed.f32 && within(v.r, seed.r) => {}
                        _ => return Err(format!("update {k} meets {hits:?}").into()),
                    }
                }
            }
            for (p, a) in &previous {
                if views.iter().any(|v| (v.write || a.write) && hit(a.r, v.r))
                    && !after[k].contains(p)
                {
                    after[k].push(*p);
                }
            }
            for &(a, i) in &s.edges {
                if i == old && !after[k].contains(&new[a]) {
                    after[k].push(new[a]);
                }
            }
            previous.extend(views.into_iter().map(|v| (k, v)));
        }
        Ok(after)
    }
    fn product(c: &Call) -> &DenseF32Batch {
        match c {
            Call::Project(Operation::DenseF32(p)) => p,
            _ => panic!("expected an FP32 batch"),
        }
    }
    fn tensors(c: &Call) -> &[g2cf_exec::tpc::Tensor] {
        match c {
            Call::Kernel(_, io) => io,
            _ => panic!("expected a kernel"),
        }
    }
    const ADD: &str = "direct_f32_add_gaudi2.o";
    fn adds(lib: &Library, parts: &[Section]) -> usize {
        parts
            .iter()
            .flat_map(|p| &p.calls)
            .filter(|c| matches!(c, Call::Kernel(s, _) if lib.texts.programs[*s].file == ADD))
            .count()
    }
    fn selected(parts: &[Section]) -> BTreeMap<Step, usize> {
        let mut found = BTreeMap::new();
        for c in parts.iter().flat_map(|p| &p.calls) {
            if let Call::Project(op @ Operation::DenseF32(p)) = c {
                if p.selection().is_some() {
                    *found.entry(step_of(op)).or_default() += 1;
                }
            }
        }
        found
    }
    impl PartialOrd for Step {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Step {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            format!("{self:?}").cmp(&format!("{o:?}"))
        }
    }

    #[test]
    fn admission_selects_only_split_t512_fp8() -> Result<()> {
        for mode in [Seed::Base, Seed::Seeded, Seed::SeededHalf] {
            assert_eq!(admit(mode, 8, true, 512, true), mode);
            for (c, s, t, f) in [
                (4, true, 512, true),
                (8, false, 512, true),
                (8, true, 256, true),
                (8, true, 512, false),
                (1, false, 64, true),
            ] {
                assert_eq!(admit(mode, c, s, t, f), Seed::Base);
            }
        }
        assert_eq!(with_seed(Seed::SeededHalf, seed_mode), Seed::SeededHalf);
        assert_eq!(seed_mode(), SEED);
        assert_eq!((recurrence_calls(8, false), recurrence_calls(8, true)), (52, 43));
        for half in [false, true] {
            assert_eq!(seeded_steps(8, half).len(), recurrence_calls(8, true) + 2);
        }
        // Selections on the exact recurrence views, and their envelopes.
        let slab = Arena::hbm(0x1001_6000_8000_0000, 64 * STRIPE)?.backing();
        let at = |i: u64, bytes: u64| -> Result<Fp32Matrix> {
            let s = slab.subspan(8 * STRIPE * i, bytes)?;
            Ok(Fp32Matrix::new(s.address(), s.bytes(), 128))
        };
        let (b, w) = (384u32, 8 * STRIPE);
        let m2 = Fp32Matrix::new(at(0, w / 2)?.address, w / 2, 64);
        let k = at(1, w / 2)?;
        let ax = DenseF32Batch::new(b, [128, 64, 128], BLayout::Kn, m2, k, at(2, w)?)?;
        assert!(select(ax, Sel::Add)?.adds_to_output());
        assert_eq!(select(ax, Sel::Plain)?, ax);
        // A K half needs 128 cubed, K×M A, at most 192 members.
        assert!(select(ax, Sel::Upper).is_err());
        let x = DenseF32Batch::new(48, [128; 3], BLayout::Kn, at(3, STRIPE)?, at(4, STRIPE)?, at(5, STRIPE)?)?;
        assert!(select(x, Sel::Add)?.adds_to_output());
        assert!(select(x, Sel::Upper).is_err());
        let d = DenseF32Batch::transposed_a(48, [128; 3], BLayout::Kn, at(3, STRIPE)?, at(4, STRIPE)?, at(5, STRIPE)?)?;
        let h = select(d, Sel::Upper)?;
        assert_eq!(h.selection(), Some(DenseF32Selection::KHalf(KHalf::Upper)));
        assert_eq!(h.matrix_spans(), d.matrix_spans());
        // Never two selections on one operation.
        assert!(select(h, Sel::Add).is_err());
        assert!(select(select(d, Sel::Add)?, Sel::Upper).is_err());
        // Update envelope: complete groups of eight, at most 384 members.
        for count in [4u32, 392] {
            let bytes = u64::from(count) * 128 * 128 * 4;
            let v = |i| at(i, bytes);
            let p = DenseF32Batch::new(count, [128; 3], BLayout::Kn, v(0)?, v(2)?, v(4)?)?;
            assert!(select(p, Sel::Add).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn seeded_t512_lowering_keeps_seeds_coverage_and_split_edges() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let dir: &std::path::Path = dir.as_ref();
        let mut seen = 0;
        for fp8 in [true, false] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, LONG)?;
            let gs = graphs(&s, &d);
            let mut l = layout::Layout::plan(&gs, true)?;
            l.split_k0 = true;
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let full = Arena::hbm(slab.address() + l.bytes, storage(l.prompt_rows))?.backing();
            let mut lib = Library::new();
            let _plan = pages::Plan::new(&l, slab, &mut lib, dir, fp8)?;
            for (t, g) in &gs {
                let t = *t;
                if t < 64 {
                    continue;
                }
                let mut v = l.bind(slab, t, false)?;
                if matches!(t, 256 | 512) {
                    let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
                    v.local = Some(
                        layout::Local::new(memory.persistent(layout::Local::bytes(fp8), 128)?, fp8)?
                            .rows(t)?,
                    );
                }
                v.native = Some(full);
                let base = with_seed(Seed::Base, || lower(g, v, &mut lib, dir, true))?;
                assert!(selected(&base).is_empty());
                for mode in [Seed::Seeded, Seed::SeededHalf] {
                    let parts = with_seed(mode, || lower(g, v, &mut lib, dir, true))?;
                    if t != 512 {
                        // Not selected: the same sections, calls and costs.
                        assert_eq!(parts.len(), base.len());
                        assert!(parts.iter().zip(&base).all(|(a, b)| a.identical(b)), "{t}");
                        continue;
                    }
                    assert!(fp8);
                    seen += 1;
                    check_t512(&lib, &base, &parts, full, mode == Seed::SeededHalf)?;
                }
            }
        }
        assert_eq!(seen, 2);
        Ok(())
    }

    fn check_t512(
        lib: &Library,
        base: &[Section],
        parts: &[Section],
        full: Span,
        half: bool,
    ) -> Result<()> {
        let layers = 48;
        // Same sections and MME work. Nine TPC additions fewer per layer.
        assert_eq!(parts.len(), base.len());
        let calls = |p: &[Section]| p.iter().map(Section::len).sum::<usize>();
        let tiles = |p: &[Section]| p.iter().map(Section::tiles).sum::<u32>();
        assert_eq!(calls(parts) + 9 * layers, calls(base));
        assert_eq!(tiles(parts), tiles(base));
        assert_eq!(adds(lib, parts) + 9 * layers, adds(lib, base));
        assert_eq!(adds(lib, parts), 3 * layers);
        let mut want = BTreeMap::from([(Step::Update(384), layers), (Step::Update(48), 8 * layers)]);
        if half {
            want.insert(Step::Upper(48), 8 * layers);
        }
        assert_eq!(selected(parts), want);
        let mut groups = 0;
        for (p, b) in parts.iter().zip(base) {
            assert_eq!(p.order.runs, b.order.runs);
            // Seed rules hold in call order and in the final order.
            let natural = (0..p.len()).collect::<Vec<_>>();
            infer(lib, p, &natural)?;
            let seq = sequence(p);
            let after = infer(lib, p, &seq)?;
            let steps = seq.iter().map(|&i| call_step(&p.calls[i])).collect::<Vec<_>>();
            let starts = (0..seq.len())
                .filter(|&i| steps[i] == Step::Plain(8))
                .collect::<Vec<_>>();
            let runs = p
                .order
                .runs
                .iter()
                .filter(|(_, pat)| *pat == super::super::order::SIDE8_SPLIT)
                .map(|(s, pat)| s + pat.len())
                .collect::<Vec<_>>();
            assert_eq!(starts, runs);
            for &start in &starts {
                groups += 1;
                let len = seeded_steps(8, half).len();
                let refs = after[start..start + len]
                    .iter()
                    .map(Vec::as_slice)
                    .collect::<Vec<_>>();
                check_seeded(&steps[start..start + len], &refs, start, half)?;
                let c = |i: usize| &p.calls[seq[start + i]];
                coverage(&c, full)?;
                cuts(&steps[start..start + len], &after[start..start + len], start, half);
            }
        }
        assert_eq!(groups, layers);
        Ok(())
    }

    // Every seed and its updates tile exactly the regions their readers use.
    fn coverage<'a>(c: &impl Fn(usize) -> &'a Call, full: Span) -> Result<()> {
        let n = 8;
        let out = 18 + 3 * n;
        let all_x = product(c(16)).matrix_spans()[2];
        assert_eq!(all_x.1, 8 * STRIPE);
        assert!(within(all_x, r(full)));
        // AX updates exactly the GQ0 output of coeff, a dense FP32 TPC store.
        let ax = product(c(17));
        assert!(ax.adds_to_output());
        let gq0 = r(tensors(c(4))[8].buffer);
        assert_eq!(ax.matrix_spans()[2], gq0);
        assert_eq!(gq0.1, 8 * STRIPE);
        for j in 0..n {
            let x = 18 + 3 * j;
            let up = product(c(x));
            let [a, _, z] = up.matrix_spans();
            assert!(up.adds_to_output());
            assert_eq!(z, (all_x.0 + STRIPE * j as u64, STRIPE));
            assert_eq!(a, (gq0.0 + STRIPE * j as u64, STRIPE));
            let delta = product(c(x + 1));
            assert!(delta.transposes_a() && !delta.adds_to_output());
            assert_eq!(delta.matrix_spans()[1], z);
        }
        // Both output stages read all X, written by the seed and its updates.
        for o in [out + 1, out + 2] {
            assert_eq!(r(tensors(c(o))[0].buffer), all_x);
        }
        Ok(())
    }

    // Each required order is checked. Removing it is refused.
    fn cuts(steps: &[Step], after: &[Vec<usize>], start: usize, half: bool) {
        let n = 8;
        let out = 18 + 3 * n;
        let check = |a: &[Vec<usize>], s: &[Step]| {
            let refs = a.iter().map(Vec::as_slice).collect::<Vec<_>>();
            check_seeded(s, &refs, start, half)
        };
        assert!(check(after, steps).is_ok());
        for node in [17, 18, 18 + 3 * 5, out, out + 1, out + 2] {
            let mut cut = after.to_vec();
            cut[node].retain(|&p| p < start);
            assert!(check(&cut, steps).is_err(), "{node}");
        }
        let mut reversed = after.to_vec();
        reversed[18].push(start + 18);
        assert!(check(&reversed, steps).is_err());
        for i in [16, 17, 18, 19, out] {
            let mut changed = steps.to_vec();
            changed[i] = match changed[i] {
                Step::Plain(c) => Step::Update(c),
                Step::Update(c) => Step::Plain(c),
                Step::Upper(c) => Step::Plain(c),
                _ => Step::Other,
            };
            assert!(check(after, &changed).is_err(), "{i}");
        }
        assert!(check(&after[..after.len() - 1], &steps[..steps.len() - 1]).is_err());
        let other = seeded_steps(8, !half);
        assert!(check(after, &other).is_err());
    }
}

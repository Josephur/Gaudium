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
// The largest layout, including interleaved gate storage, uses 185959168 bytes.
const WORK: u64 = 178 << 20;
const ID: u64 = 128 * 128 * 4;
pub(crate) const STORAGE: u64 = 4 * ID + 3 * WORK;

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
fn scratch(full: Span, layer: usize, n: u32) -> Result<(Span, Span, Span, Span, Span)> {
    // TODO(rusty-bends-overhaul): stage j contains either one block of four
    // consecutive layers, or the two disjoint consecutive halves of such
    // a block. Fourth layers are attention. The stage drains before reuse.
    if full.bytes() != STORAGE || layer >= 64 || layer % 4 == 3 || ![1, 2, 4].contains(&n) {
        return Err("unexpected prompt scratch".into());
    }
    let m = u64::from(n);
    let id = full.subspan(0, ID * m)?;
    let w = full.subspan(4 * ID + WORK * (layer % 4) as u64, WORK)?;
    let gb = w.subspan(0, 128 * 64 * 4 * m)?;
    let gbt = w.subspan(gb.bytes(), gb.bytes())?;
    let x = w.subspan(gb.bytes() * 2, STRIPE * m)?;
    let tail = gb.bytes() * 2 + x.bytes();
    Ok((id, gb, gbt, x, w.subspan(tail, w.bytes() - tail)?))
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
        let (id, gb, gbt, all_x, rest) = scratch(full, layer, n)?;
        match guid {
            "gaudium_gdn_prep" => {
                if a[4] != slot {
                    return Err("prefill convolution must use valid rows".into());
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
                if occupied > WORK || occupied != bound {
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
        let slab = Arena::hbm(0x1001_6000_8000_0000, STORAGE)?.backing();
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
                    for width in [1, 2, 4] {
                        let (id, gates, gt, x, t) = scratch(slab, layer, width)?;
                        assert!(id.address() + id.bytes() <= gates.address());
                        assert_eq!(gt.address(), gates.address() + gates.bytes());
                        assert_eq!(x.address(), gt.address() + gt.bytes());
                        assert_eq!(t.address(), x.address() + x.bytes());
                        assert_eq!(t.address() + t.bytes(), gates.address() + WORK);
                        assert!(pools
                            .iter()
                            .all(|(a, b)| t.address() + t.bytes() <= *a || gates.address() >= *b));
                        if width == 4 {
                            pools.push((gates.address(), gates.address() + WORK))
                        }
                    }
                }
            }
        }
        assert!(scratch(slab, 64, 1).is_err());
        assert!(scratch(slab, 0, 3).is_err());
        assert!(scratch(slab.subspan(0, STORAGE - 128)?, 0, 4).is_err());
        Ok(())
    }
}

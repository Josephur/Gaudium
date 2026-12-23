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
    /// of AK. The pinned coeff kernel stores AK rows 0..63 as +0, so for
    /// finite X each delta keeps the full product's value (an exact zero
    /// may change sign). Measured 0.71% faster at 8K and 0.58% at 32K with
    /// identical tokens.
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
    // Each delta product reduces only the AK rows the coeff kernel does not
    // store as +0. On by default; GAUDIUM_DIRECT_SEED_HALF=0 reduces all
    // 128 rows.
    static HALF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let half = *HALF.get_or_init(|| {
        !std::env::var("GAUDIUM_DIRECT_SEED_HALF").is_ok_and(|v| v.trim() == "0")
    });
    if SEED == Seed::Seeded && half {
        Seed::SeededHalf
    } else {
        SEED
    }
}
/// Lower `f` as if SEED were `mode`, on this test thread only.
#[cfg(test)]
pub(super) fn with_seed<T>(mode: Seed, f: impl FnOnce() -> T) -> T {
    let old = FORCED.with(|c| c.replace(Some(mode)));
    let out = f();
    FORCED.with(|c| c.set(old));
    out
}
#[cfg(test)]
thread_local! {
    static ROUNDS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Seeded rounds: each of the three series rounds after the solve adds its
/// product to an identity block in memory, one FP32 add per element, which
/// stores the value the separate TPC addition of the identity stored. The
/// series then runs on the MME without three TPC hops. The solve stores its
/// identity in the first seed and one launch stores the other two. Only a
/// seeded recurrence uses it. On by default;
/// `GAUDIUM_DIRECT_SEED_ROUNDS=0` restores the TPC additions. The Direct
/// worker receives this setting.
pub(super) fn seed_rounds() -> bool {
    #[cfg(test)]
    if let Some(r) = ROUNDS.with(|f| f.get()) {
        return r;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_SEED_ROUNDS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}
/// Lower `f` as if seeded rounds were `on`, on this test thread only.
#[cfg(test)]
pub(super) fn with_rounds<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let old = ROUNDS.with(|c| c.replace(Some(on)));
    let out = f();
    ROUNDS.with(|c| c.set(old));
    out
}
#[cfg(test)]
thread_local! {
    static KH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// Per-key-head products: the prep stores q once per key head, and k once
/// per key head beside its value-head copies, so K·Kᵀ and Q·Kᵀ cover the
/// 16 key heads instead of 48 identical value-head copies. The coeff
/// kernel reads value head h's products, q and k at key head h / 3, the
/// values it read before. Only a seeded recurrence uses it. On by
/// default; `GAUDIUM_DIRECT_KH_GRAMS=0` restores the value-head products.
/// The Direct worker receives this setting.
pub(in crate::engine::qwen3::direct) fn kh_grams() -> bool {
    #[cfg(test)]
    if let Some(r) = KH.with(|f| f.get()) {
        return r;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_KH_GRAMS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}
/// Lower `f` as if per-key-head products were `on`, on this test thread only.
#[cfg(test)]
pub(super) fn with_kh<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let old = KH.with(|c| c.replace(Some(on)));
    let out = f();
    KH.with(|c| c.set(old));
    out
}
// TODO(rusty-bends-overhaul): only a split long FP8 512-row tile (eight
// chunks) selects seed updates. Every other tile lowers exactly as Base.
pub(super) const fn admit(mode: Seed, chunks: u32, split: bool, rows: u32, fp8: bool) -> Seed {
    let _ = fp8;
    if chunks == 8 && split && rows == 512 {
        mode
    } else {
        Seed::Base
    }
}
/// Calls of one lowered recurrence with `chunks` 64-row chunks. A seeded
/// recurrence drops the AX addition and one addition per X block, and
/// updates each chunk as two head groups of three calls. Seeded rounds
/// replace three additions by one identity launch.
pub(super) const fn recurrence_calls(chunks: usize, seeded: bool, rounds: bool) -> usize {
    if seeded {
        let fixed = if rounds { 18 } else { 19 };
        fixed + 3 * CHAIN_GROUPS * chunks
    } else {
        20 + 4 * chunks
    }
}
/// Head groups of each seeded chunk update.
const CHAIN_GROUPS: usize = (48 / GROUP_HEADS) as usize;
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
    "8113148b3a1a466b9ae3bc0960cd85484164639f577d0754a1d9a0a21fd2a9807e64f33a81fbfc773c2ab55707e3c765",
);
// The -DCOEFF_KH and -DPREPB_KH builds of the coeff and prepb kernels.
const CP_COEFF_KH: [u8; 48] = pin(
    "45e66330fc8d197d62edbc1c1ebdac441fdbfeca7241911e414106fd43fbf5b455a1ad47dc5a191f830c67119eb0ad6f",
);
const CP_PREPB_KH: [u8; 48] = pin(
    "beacfc818315281ca53e3bac5169686ad48f8fb739944a73130d6f8b3ef54680312c9046715b0db3e01ab7e0deee2870",
);
/// The eight-chunk coeff kernel that reads K·Kᵀ, Q·Kᵀ, q and k of value
/// head h at key head h / 3. Its outputs keep the value-head layout.
fn coeff_kh() -> Program {
    signature!(
        "gdn_coeffkh_gaudi2.o", CP_COEFF_KH,
        space([384, 1, 1, 1, 1], [16, 1, 1, 1, 1]), [64, 48],
        Input(F32) => [64, 128, 8],
        Input(F32) => [64, 64, 16, 8],
        Input(F32) => [64, 64, 16, 8],
        Input(F32) => [128, 64, 16, 8],
        Input(F32) => [128, 64, 16, 8],
        Output(F32) => [64, 128, 48, 8],
        Output(F32) => [64, 64, 48, 8],
        Output(F32) => [64, 2, 48, 8],
        Output(F32) => [128, 128, 48, 8],
        Output(F32) => [128, 128, 48, 8],
        Output(F32) => [1, 1, 48, 8],
    )
}
/// The prepb of `n` (4 or 8) chunks that stores q once per key head, and k
/// once per key head and once per value head.
fn prepb_kh(n: u32) -> Result<Program> {
    Ok(match n {
        4 => signature!("gdn_prepbkh_gaudi2.o", CP_PREPB_KH,
            space([32, 4, 1, 1, 1], [6, 1, 1, 1, 1]), [256, 64, 64],
            Input(F32) => [128, 256, 32],
            Output(F32) => [128, 64, 16, 4], Output(F32) => [128, 64, 16, 4], Output(F32) => [128, 64, 48, 4],
        ),
        8 => signature!("gdn_prepbkh_gaudi2.o", CP_PREPB_KH,
            space([32, 8, 1, 1, 1], [6, 2, 1, 1, 1]), [512, 64, 64],
            Input(F32) => [128, 512, 32],
            Output(F32) => [128, 64, 16, 8], Output(F32) => [128, 64, 16, 8], Output(F32) => [128, 64, 48, 8],
        ),
        _ => return Err("unexpected prep chunk count".into()),
    })
}
/// The per-key-head q and k a prep stores in its q operand, in this order.
fn kh_operands(q: Span) -> Result<(Span, Span)> {
    let third = q.bytes() / 3;
    Ok((q.subspan(0, third)?, q.subspan(third, third)?))
}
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
    "fea72f6864227195a6f9ebc7374cd6c94d604b7b9ecfa54c14a4b9498adac06f3e0908aa2c041e768aca5d7d013f1296",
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
// Identity seeds of the second and third series rounds.
const CP_UNIT: [u8; 48] = pin(
    "07b2a7f90a7d558f7c8fab69558ea22a85eb577eccac36d8ba1e427cc67a949ed296f54588f12188785b6271ae8bd9f3",
);
macro_rules! unit {
    ($n:literal, $t:literal, $d:literal, $j:literal, $v:literal) => {
        signature!(
            "gdn_unit_gaudi2.o", CP_UNIT,
            space([48*$n, 1, 1, 1, 1], [2*$n, 1, 1, 1, 1]), [48],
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
// The same state update for one 24-head group, one head per TPC. Each
// group binds the whole eight-chunk gate table as [1, 1, 24, 16], whose
// entry (h, w) is gate h + 24w: chunk j of group g reads entry w = 2j + g.
macro_rules! fma24 {
    ($w:literal) => {
        signature!(
            "direct_f32_state_gaudi2.o", CP_FMA,
            space([24, 1, 1, 1, 1], [1, 1, 1, 1, 1]), [$w],
            Input(F32) => [64, 256, 24],
            Input(F32) => [1, 1, 24, 16],
            Input(F32) => [64, 256, 24],
            Output(F32) => [64, 256, 24],
        )
    };
}
/// Heads per state-update group of a seeded eight-chunk recurrence.
const GROUP_HEADS: u32 = 24;
fn fma_group(chunk: u32, group: u32) -> Result<Program> {
    if group >= 48 / GROUP_HEADS {
        return Err("invalid head group".into());
    }
    Ok(match 2 * chunk + group {
        0 => fma24!(0),
        1 => fma24!(1),
        2 => fma24!(2),
        3 => fma24!(3),
        4 => fma24!(4),
        5 => fma24!(5),
        6 => fma24!(6),
        7 => fma24!(7),
        8 => fma24!(8),
        9 => fma24!(9),
        10 => fma24!(10),
        11 => fma24!(11),
        12 => fma24!(12),
        13 => fma24!(13),
        14 => fma24!(14),
        15 => fma24!(15),
        _ => return Err("invalid chunk".into()),
    })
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
    let a=signature!("direct_prompt_prepa_gaudi2.o",pin("22b642824d491a7a08c03ee5b0dd2899e589ea829d831108db7a6ea06fdbb9c29e95d4168fa02b618bf671f8befac2f9"),
        space([80,4,1,1,1],[14,1,1,1,1]),[256,64<<16,64],
        Input(Bf16)=>[16384,256],
        Input(F32)=>[10240,4], Input(F32)=>[10240,3,1],
        Input(F32)=>[10240], Input(I32)=>[2],
        Output(F32)=>[128,256,32], Output(F32)=>[128,64,48,4],
        Output(F32)=>[10240,3], Output(F32)=>[10240,3,1],
    );
    let b=signature!("gdn_prepb_gaudi2.o",pin("cd60a1c5693e7ae823c0d747fdc85e98c879c13e58d6c3975aba9302913fd5a4f402b504d03d6a27fd2c2f45dc08068d"),
        space([32,4,1,1,1],[6,1,1,1,1]),[256,64,64],
        Input(F32)=>[128,256,32],
        Output(F32)=>[128,64,48,4], Output(F32)=>[128,64,48,4],
    );
    (a,b)
}
fn split_post()->(Program,Program){
    let a=signature!("gdn_posta_gaudi2.o",pin("496663bfdb1383e353808562721a0d9989a973e5d19dee398c2e084175e9d3607f6e0470e032a73d7fa5475c46f60c2d"),
        space([48,4,1,1,1],[8,1,1,1,1]),[256,64,64],
        Input(F32)=>[128,128,48,4], Output(F32)=>[64,256,48],
    );
    let b=signature!("direct_prompt_postb_gaudi2.o",pin("9b27fdb2e3c77998aa03b8d2fa9601bc2151458240aba909b53683575078b4720986be8bc4ec57419a3468faaef6213a"),
        space([24,1,1,1,1],[1,1,1,1,1]),[256],
        Input(F32)=>[128,128,48,4], Input(Bf16)=>[16384,256],
        Input(F32)=>[128], Input(F32)=>[1], Input(F32)=>[64,256,48],
        Output(Fp8_143)=>[6144,256],
    );
    (a,b)
}
/// The output gate of a 256-row half with BF16 weights, after `split_post`'s norm.
fn split_post_bf16() -> Program {
    signature!("gdn_postb_gaudi2.o",pin("cc2c6f169ecfd4d68ac2e4d63da759cb8a8365450e6a56a1434c8217f9f6fe761b5b9b69c720231dccbd637fb1a82f8a"),
        space([48,4,1,1,1],[8,1,1,1,1]),[256,64,64],
        Input(F32)=>[128,128,48,4], Input(Bf16)=>[16384,256],
        Input(F32)=>[128], Input(F32)=>[64,256,48],
        Output(Bf16)=>[6144,256],
    )
}
fn double_prep()->(Program,Program){
    let a=signature!("direct_prompt_prepa_gaudi2.o",pin("22b642824d491a7a08c03ee5b0dd2899e589ea829d831108db7a6ea06fdbb9c29e95d4168fa02b618bf671f8befac2f9"),
        space([80,8,1,1,1],[14,2,1,1,1]),[512,64<<16,64],
        Input(Bf16)=>[16384,512],
        Input(F32)=>[10240,4], Input(F32)=>[10240,3,1],
        Input(F32)=>[10240], Input(I32)=>[2],
        Output(F32)=>[128,512,32], Output(F32)=>[128,64,48,8],
        Output(F32)=>[10240,3], Output(F32)=>[10240,3,1],
    );
    let b=signature!("gdn_prepb_gaudi2.o",pin("cd60a1c5693e7ae823c0d747fdc85e98c879c13e58d6c3975aba9302913fd5a4f402b504d03d6a27fd2c2f45dc08068d"),
        space([32,8,1,1,1],[6,2,1,1,1]),[512,64,64],
        Input(F32)=>[128,512,32],
        Output(F32)=>[128,64,48,8], Output(F32)=>[128,64,48,8],
    );
    (a,b)
}
fn double_post()->(Program,Program){
    let a=signature!("gdn_posta_gaudi2.o",pin("496663bfdb1383e353808562721a0d9989a973e5d19dee398c2e084175e9d3607f6e0470e032a73d7fa5475c46f60c2d"),
        space([48,8,1,1,1],[8,2,1,1,1]),[512,64,64],
        Input(F32)=>[128,128,48,8], Output(F32)=>[64,512,48],
    );
    let b=signature!("direct_prompt_postb_gaudi2.o",pin("9b27fdb2e3c77998aa03b8d2fa9601bc2151458240aba909b53683575078b4720986be8bc4ec57419a3468faaef6213a"),
        space([24,1,1,1,1],[1,1,1,1,1]),[512],
        Input(F32)=>[128,128,48,8], Input(Bf16)=>[16384,512],
        Input(F32)=>[128], Input(F32)=>[1], Input(F32)=>[64,512,48],
        Output(Fp8_143)=>[6144,512],
    );
    (a,b)
}
const ID: u64 = 128 * 128 * 4;
/// Bytes of the eight-chunk recurrence scratch, from the gate tables on.
const SCRATCH8: u64 = 368_772_608;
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
    /// Whether the DeltaNet recurrence of the layer whose node names start
    /// with `prefix` reads FP8 core input.
    fn fp8_core(&self, prefix: Option<&str>) -> bool {
        prefix
            .and_then(|p| self.g.find_tensor(&format!("{p}core_xq")))
            .is_some_and(|id| self.g.tensor_dtype(id) == crate::synapse::ffi::SynDataType::Fp8_143)
    }
    /// Whether that layer's recurrence uses per-key-head products. Its prep
    /// and its recurrence both decide with this.
    fn kh_layer(&self, prefix: Option<&str>, n: u32, split: bool) -> bool {
        let seeded = admit(seed_mode(), n, split, self.v.t, self.fp8_core(prefix)) != Seed::Base;
        seeded && kh_grams()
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
        if (self.v.pair && !matches!(self.v.t, 256 | 512)) || ![64, 128, 256, 512].contains(&self.v.t) {
            return Err("unsupported FP32 tile".into());
        }
        let n = self.v.t / 64;
        let m = u64::from(n);
        let layer = super::super::layout::layer(name).ok_or("unbound GDN stage")?;
        let spans = args.iter().map(|a| a.span).collect::<Vec<_>>();
        let a = spans.as_slice();
        let slot = self.v.part("pf_rows", 8)?;
        let (id, gb, gbt, all_x, rest) = scratch(full, layer, n)?;
        let split = matches!(n,4|8) && self.v.layout.long() && self.split.ids.is_empty();
        // Validate the existing ownership and shape before changing the layout. No single program
        // takes the BF16 output stage of an unsplit projection: its two halves check their own.
        if guid != "gaudium_gdn_post" || !split {
            let _ = super::match_program(guid, params, args)?.args(a)?;
        }
        let c = capacity(full)?;
        let end = work(c) - tail(c);
        let separate = |offset: u64, bytes: u64| -> Result<Span> {
            if offset + bytes > tail(c) {
                return Err("split tail overflow".into());
            }
            Ok(full.subspan(c * ID + work(c) * (layer % 4) as u64 + end + offset, bytes)?)
        };
        // The eight-chunk recurrence scratch ends at SCRATCH8, before the
        // split tail. Halved prep keeps its convolution carry in that gap.
        let spare = |offset: u64, bytes: u64| -> Result<Span> {
            let start = SCRATCH8 + offset;
            if c != 8 || !offset.is_multiple_of(128) || start + bytes > end {
                return Err("spare scratch overflow".into());
            }
            Ok(full.subspan(c * ID + work(c) * (layer % 4) as u64 + start, bytes)?)
        };
        match guid {
            "gaudium_gdn_prep" => {
                if a[4] != slot {
                    return Err("prefill convolution must use valid rows".into());
                }
                if split && n == 8 && self.front_halves() {
                    // Rows 0..256, then rows 256..512, each through the
                    // 256-row programs. The first half stores its last three
                    // input rows (the 256-row program's convolution state)
                    // in `carry`, which the second half reads as its history.
                    // These are the F32 conversions the 512-row program reads
                    // from the input there, so every row is computed alike.
                    let y = separate(0, m << 20)?;
                    let (conv, norm) = split_prep();
                    let half = |s: Span, h: u64| s.subspan(h * (s.bytes() / 2), s.bytes() / 2);
                    let state = a[2].bytes();
                    if state != 10240 * 3 * 4 || a[8].bytes() != state || a[9].bytes() != state {
                        return Err("unexpected convolution state".into());
                    }
                    let carry = spare(0, state)?;
                    let unused = spare(state, state)?;
                    let kh = self.kh_layer(name.strip_suffix("gdn_prep"), n, split);
                    let (q16, k16) = kh_operands(a[5])?;
                    for h in 0..2 {
                        let (from, to, ckpt) = if h == 0 {
                            (a[2], carry, unused)
                        } else {
                            (carry, a[8], a[9])
                        };
                        let yh = half(y, h)?;
                        let v = half(a[7], h)?;
                        self.cp(
                            conv,
                            &[half(a[0], h)?, a[1], from, a[3], slot, yh, v, to, ckpt],
                        )?;
                        if kh {
                            self.cp(prepb_kh(4)?, &[yh, half(q16, h)?, half(k16, h)?, half(a[6], h)?])?;
                        } else {
                            self.cp(norm, &[yh, half(a[5], h)?, half(a[6], h)?])?;
                        }
                    }
                    return Ok(());
                }
                if split {
                    let y=separate(0,m<<20)?;
                    let (conv,norm)=if n==8 {double_prep()}else{split_prep()};
                    self.cp(conv,&[a[0],a[1],a[2],a[3],slot,y,a[7],a[8],a[9]])?;
                    if self.kh_layer(name.strip_suffix("gdn_prep"), n, split) {
                        let (q16, k16) = kh_operands(a[5])?;
                        return self.cp(prepb_kh(n)?, &[y, q16, k16, a[6]]);
                    }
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
            "gaudium_gdn_post" if split => {
                if n != 8 || !self.halves() || a.len() != 4 {
                    return Err("unqualified split BF16 output stage".into());
                }
                // As the FP8 output stage below, without its quantization.
                let rat = separate(m << 20, (3 * m) << 18)?;
                let (norm, gate) = (split_post().0, split_post_bf16());
                let half = |s: Span, h: u64| s.subspan(h * (s.bytes() / 2), s.bytes() / 2);
                for h in 0..2 {
                    let (x, r) = (half(all_x, h)?, half(rat, h)?);
                    self.cp(norm, &[x, r])?;
                    self.cp(gate, &[x, half(a[1], h)?, a[2], r, half(a[3], h)?])?;
                }
                Ok(())
            }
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
                let fp8 = self.fp8_core(name.strip_suffix("gdn"));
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
                if self.kh_layer(name.strip_suffix("gdn"), n, split) {
                    // The prep stored q and k per key head in the q operand.
                    let (q16, k16) = kh_operands(q)?;
                    let (kk16, qk16) = (kk.subspan(0, kk.bytes() / 3)?, qk.subspan(0, qk.bytes() / 3)?);
                    for (x, z) in [(k16, kk16), (q16, qk16)] {
                        self.mm(n * 16, [64, 128, 64], false, true, x, k16, z)?;
                    }
                    self.cp(coeff_kh(), &[gbt, kk16, qk16, q16, k16, m3, an, gb2, gq0, ak, gl])?;
                } else {
                    for (x, z) in [(k, kk), (q, qk)] {
                        self.mm(batch, [64, 128, 64], false, true, x, k, z)?;
                    }
                    self.cp(
                        by_n!(coeff, n, 0, 0),
                        &[gbt, kk, qk, q, k, m3, an, gb2, gq0, ak, gl],
                    )?;
                }
                // Seeded rounds: the solve stores its identity in N1 and
                // one launch stores it in N2 and N3. Each round adds its
                // product to its seed, as the TPC addition of the
                // identity did: N1 = I + Y, N2 = I + Y·N1, N3 = I + Y·N2.
                let rounds = seeded && seed_rounds();
                let id = if rounds { n1 } else { unit };
                self.cp(by_n!(solve, n, 0, 0), &[an, gb2, d0n, dn, dg, lp, id])?;
                if rounds {
                    self.cp(by_n!(unit, n, 0, 0), &[n2, n3])?;
                    self.mm(batch, [64, 64, 64], false, false, d0n, lp, y)?;
                    for (x, b, finish) in [(d0n, lp, n1), (y, n1, n2), (y, n2, n3)] {
                        self.mm_with(batch, [64, 64, 64], false, false, x, b, finish, Sel::Add)?;
                    }
                } else {
                    for (x, b, z, finish) in [(d0n, lp, y, n1), (y, n1, y2, n2), (y, n2, y3, n3)] {
                        self.mm(batch, [64, 64, 64], false, false, x, b, z)?;
                        self.plus(z, unit, finish)?;
                    }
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
                        // Heads are independent in every product and in the
                        // state update. Two 24-head groups let one group's
                        // update run on the TPC while the MME computes the
                        // other group's products. Each stored value is the
                        // one the 48-head operations store.
                        let groups = u64::from(48 / GROUP_HEADS);
                        let part = |s: Span, g: u64| s.subspan(g * STRIPE / groups, STRIPE / groups);
                        for g in 0..groups {
                            let (xg, dg) = (part(x, g)?, part(delta, g)?);
                            // X_j = CX_j + AX_j·S, one disjoint update of the CX seed.
                            self.mm_with(
                                GROUP_HEADS,
                                [128; 3],
                                false,
                                false,
                                part(slice(ax)?, g)?,
                                part(prev, g)?,
                                xg,
                                Sel::Add,
                            )?;
                            // Never combined with an update: delta is a fresh store.
                            self.mm_with(
                                GROUP_HEADS,
                                [128; 3],
                                true,
                                false,
                                part(slice(ak)?, g)?,
                                xg,
                                dg,
                                half,
                            )?;
                        }
                        for g in 0..groups {
                            let op = fma_group(j, g as u32)?;
                            self.cp(op, &[part(prev, g)?, gl, part(delta, g)?, part(next, g)?])?;
                        }
                        prev = next;
                        continue;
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
                    8 => SCRATCH8,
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
    let mut s = vec![Plain(n), Tpc];
    // K·Kᵀ and Q·Kᵀ cover the 16 key heads with per-key-head products.
    let gram = if kh_grams() { 16 * n } else { b };
    s.extend([Plain(gram), Plain(gram), Tpc, Tpc]);
    if seed_rounds() {
        // The N2 and N3 seeds, Y, then the three round updates.
        s.extend([Tpc, Plain(b), Update(b), Update(b), Update(b)]);
    } else {
        for _ in 0..3 {
            s.extend([Plain(b), Tpc]);
        }
    }
    // MUN, MW, M2, UN, the CX seed, then the AX update of the GQ0 seed.
    s.extend([Plain(b), Plain(b), Plain(b), Plain(b), Plain(b), Update(b)]);
    // Per chunk: both groups' X update and delta, then both state updates.
    let g = GROUP_HEADS;
    for _ in 0..n {
        for _ in 0..CHAIN_GROUPS {
            s.extend([Update(g), if half { Upper(g) } else { Plain(g) }]);
        }
        s.extend([Tpc; CHAIN_GROUPS]);
    }
    // State out, then the split output ratios and the gated FP8 output.
    s.extend([Tpc, Tpc, Tpc]);
    if halves {
        s.extend([Tpc, Tpc]);
    }
    s
}
// TODO(rusty-bends-overhaul): after ordering, the coeff GQ0 store precedes
// the AX update; each group's X update follows AX, the CX seed and its
// previous state; its delta follows it; both output stages follow every X
// update they read (all X, or the four chunks of their half when halved);
// and the state out follows the last FMA of each group.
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
    if steps != want.as_slice() || after.len() != want.len() || want.len() > 128 {
        return Err(format!("unexpected seeded recurrence {steps:?}").into());
    }
    let mut paths = vec![0u128; want.len()];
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
    let (n, g) = (n as usize, CHAIN_GROUPS);
    let m = marks(seed_rounds());
    let chain = |j: usize, h: usize| chain_at(m.first, j, h);
    let out = chain(n, 0).0;
    let ok = has(m.coeff, m.ax)
        && has(m.m2, m.ax)
        && (0..n).all(|j| {
            let stage = if halves && j >= n / 2 { out + 2 } else { out };
            (0..g).all(|h| {
                let (x, d, s) = chain(j, h);
                let state = if j == 0 { 1 } else { chain(j - 1, h).2 };
                has(m.cx, x)
                    && has(m.ax, x)
                    && has(state, x)
                    && has(x, d)
                    && has(d, s)
                    && has(x, stage + 1)
                    && has(x, stage + 2)
            })
        })
        && (0..g).all(|h| has(chain(n - 1, h).2, out));
    if !ok {
        return Err(format!("bad seeded recurrence path {after:?}").into());
    }
    Ok(())
}
/// Offsets in a seeded recurrence of the coeff call, M2 product, CX seed
/// and AX update, and of the first chunk-loop call.
#[derive(Clone, Copy)]
struct Marks {
    coeff: usize,
    m2: usize,
    cx: usize,
    ax: usize,
    first: usize,
}
/// Seeded rounds issue one call fewer before the chunk loop.
const fn marks(rounds: bool) -> Marks {
    let r = rounds as usize;
    Marks {
        coeff: 4,
        m2: 14 - r,
        cx: 16 - r,
        ax: 17 - r,
        first: 18 - r,
    }
}
/// Seeded recurrence offsets of chunk `j`, head group `h`: its X update,
/// its delta and its state update, for a chunk loop starting at `first`.
/// Chunk `n` starts at the state out.
const fn chain_at(first: usize, j: usize, h: usize) -> (usize, usize, usize) {
    let base = first + 3 * CHAIN_GROUPS * j;
    (base + 2 * h, base + 2 * h + 1, base + 2 * CHAIN_GROUPS + h)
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
        // Half products are the default; GAUDIUM_DIRECT_SEED_HALF=0 opts out.
        let full = std::env::var("GAUDIUM_DIRECT_SEED_HALF").is_ok_and(|v| v.trim() == "0");
        assert_eq!(seed_mode(), if full { SEED } else { Seed::SeededHalf });
        assert_eq!((recurrence_calls(8, false, false), recurrence_calls(8, true, false)), (52, 67));
        assert_eq!(recurrence_calls(8, true, true), 66);
        for rounds in [false, true] {
            with_rounds(rounds, || {
                for half in [false, true] {
                    let len = seeded_steps(8, half).len();
                    assert_eq!(len, recurrence_calls(8, true, rounds) + 2);
                }
            });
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
            let _plan = pages::Plan::new(&l, slab, &mut lib, dir, fp8, None, None, crate::engine::qwen3::direct::commands::Forms::all(l.paged_groups()))?;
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
                for (mode, rounds, kh) in [
                    (Seed::Seeded, false, true),
                    (Seed::Seeded, true, true),
                    (Seed::SeededHalf, true, true),
                    (Seed::Seeded, true, false),
                    (Seed::SeededHalf, true, false),
                ] {
                    with_kh(kh, || with_rounds(rounds, || -> Result<()> {
                        let parts = with_seed(mode, || lower(g, v, &mut lib, dir, true))?;
                        if t != 512 {
                            // Not selected: the same sections, calls and costs.
                            assert_eq!(parts.len(), base.len());
                            assert!(parts.iter().zip(&base).all(|(a, b)| a.identical(b)), "{t}");
                            return Ok(());
                        }
                        seen += 1;
                        check_t512(&lib, &base, &parts, full, mode == Seed::SeededHalf)
                    }))?;
                }
            }
        }
        assert_eq!(seen, 10);
        Ok(())
    }

    fn check_t512(lib: &Library, base: &[Section], parts: &[Section], full: Span, half: bool) -> Result<()> {
        let layers = 48;
        // Same sections. Nine TPC additions fewer per layer, and each chunk
        // updates two head groups: eight more state updates and sixteen
        // more (half-size) products per layer. Seeded rounds replace the
        // three series additions by one identity launch and one more
        // product, and update three more seeds.
        let r = usize::from(seed_rounds());
        assert_eq!(parts.len(), base.len());
        let calls = |p: &[Section]| p.iter().map(Section::len).sum::<usize>();
        let tiles = |p: &[Section]| p.iter().map(Section::tiles).sum::<u32>();
        assert_eq!(calls(parts), calls(base) + (15 - r) * layers);
        assert_eq!(tiles(parts), tiles(base) + (16 + r as u32) * layers as u32);
        assert_eq!(adds(lib, parts) + (9 + 3 * r) * layers, adds(lib, base));
        assert_eq!(adds(lib, parts), (3 - 3 * r) * layers);
        let g = GROUP_HEADS;
        let ax = (Step::Update(384), (1 + 3 * r) * layers);
        let mut want = BTreeMap::from([ax, (Step::Update(g), 16 * layers)]);
        if half {
            want.insert(Step::Upper(g), 16 * layers);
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
                .filter(|(_, pat)| {
                    [super::super::order::SIDE8_SPLIT, super::super::order::SIDE8_HALVES, super::super::order::SIDE8_DENSE].contains(pat)
                })
                .map(|(s, pat)| s + pat.len())
                .collect::<Vec<_>>();
            assert_eq!(starts, runs);
            // A halved tile also halves its QKVZ projection and prep.
            let front = if p.order.halves {
                super::super::order::SIDE8_HALVES
            } else {
                super::super::order::SIDE8_SPLIT
            };
            assert!(p.order.runs.iter().all(|(_, pat)| *pat == front || (p.order.halves && *pat == super::super::order::SIDE8_DENSE)));
            // The output stages run once per 256-row half when halved.
            let halves = p.order.halves;
            for &start in &starts {
                groups += 1;
                let len = seeded_steps_with(8, half, halves).len();
                let refs = after[start..start + len]
                    .iter()
                    .map(Vec::as_slice)
                    .collect::<Vec<_>>();
                check_seeded_with(&steps[start..start + len], &refs, start, half, halves)?;
                let c = |i: usize| &p.calls[seq[start + i]];
                coverage(&c, full, halves)?;
                let (steps, after) = (&steps[start..start + len], &after[start..start + len]);
                cuts(steps, after, start, half, halves);
            }
        }
        assert_eq!(groups, layers);
        Ok(())
    }

    // Every seed and its updates tile exactly the regions their readers use.
    fn coverage<'a>(c: &impl Fn(usize) -> &'a Call, full: Span, halves: bool) -> Result<()> {
        let n = 8;
        let m = marks(seed_rounds());
        let chain = |j: usize, h: usize| chain_at(m.first, j, h);
        let out = chain(n, 0).0;
        // One CX seed and one AX update over all eight chunks.
        let cx = product(c(m.cx));
        assert!(!cx.adds_to_output());
        let all_x = cx.matrix_spans()[2];
        assert_eq!(all_x.1, 8 * STRIPE);
        assert!(within(all_x, r(full)));
        // AX updates exactly the GQ0 output of coeff, a dense FP32 TPC store.
        let ax = product(c(m.ax));
        assert!(ax.adds_to_output());
        let gq0 = r(tensors(c(m.coeff))[8].buffer);
        assert_eq!(gq0.1, 8 * STRIPE);
        assert_eq!(ax.matrix_spans()[2], gq0);
        if kh_grams() {
            // K·Kᵀ and Q·Kᵀ store exactly the key-head products coeff
            // reads, from the key-head q and k it reads.
            let (kk, qk) = (product(c(2)), product(c(3)));
            let t = tensors(c(m.coeff));
            assert_eq!((kk.count(), qk.count()), (16 * n as u32, 16 * n as u32));
            assert_eq!(kk.matrix_spans()[2], r(t[1].buffer));
            assert_eq!(qk.matrix_spans()[2], r(t[2].buffer));
            assert_eq!(qk.matrix_spans()[0], r(t[3].buffer));
            for k in [kk.matrix_spans()[0], kk.matrix_spans()[1], qk.matrix_spans()[1]] {
                assert_eq!(k, r(t[4].buffer));
            }
            assert_eq!(t[3].buffer.address() + t[3].buffer.bytes(), t[4].buffer.address());
        }
        let width = STRIPE / CHAIN_GROUPS as u64;
        for j in 0..n {
            for h in 0..CHAIN_GROUPS {
                let (x, d, _) = chain(j, h);
                let at = STRIPE * j as u64 + width * h as u64;
                let up = product(c(x));
                let [a, _, z] = up.matrix_spans();
                assert!(up.adds_to_output());
                assert_eq!(z, (all_x.0 + at, width));
                assert_eq!(a, (gq0.0 + at, width));
                let delta = product(c(d));
                assert!(delta.transposes_a() && !delta.adds_to_output());
                assert_eq!(delta.matrix_spans()[1], z);
            }
        }
        // Both output stages read all X, written by the seed and its
        // updates; when halved, each pair reads the X of its four chunks.
        if halves {
            for h in 0..2 {
                let rows = (all_x.0 + h as u64 * all_x.1 / 2, all_x.1 / 2);
                for o in [out + 1 + 2 * h, out + 2 + 2 * h] {
                    assert_eq!(r(tensors(c(o))[0].buffer), rows);
                }
            }
        } else {
            for o in [out + 1, out + 2] {
                assert_eq!(r(tensors(c(o))[0].buffer), all_x);
            }
        }
        Ok(())
    }

    // Each required order is checked. Removing it is refused.
    fn cuts(steps: &[Step], after: &[Vec<usize>], start: usize, half: bool, halves: bool) {
        let n = 8;
        let m = marks(seed_rounds());
        let chain = |j: usize, h: usize| chain_at(m.first, j, h);
        let out = chain(n, 0).0;
        let first = chain(0, 0).0;
        let check = |a: &[Vec<usize>], s: &[Step]| {
            let refs = a.iter().map(Vec::as_slice).collect::<Vec<_>>();
            check_seeded_with(s, &refs, start, half, halves)
        };
        assert!(check(after, steps).is_ok());
        let stages = if halves { 4 } else { 2 };
        let nodes = [m.ax, first, chain(5, 1).0, chain(3, 1).2, out];
        for node in nodes.into_iter().chain((1..=stages).map(|k| out + k)) {
            let mut cut = after.to_vec();
            cut[node].retain(|&p| p < start);
            assert!(check(&cut, steps).is_err(), "{node}");
        }
        let mut reversed = after.to_vec();
        reversed[first].push(start + first);
        assert!(check(&reversed, steps).is_err());
        for i in [m.cx, m.ax, first, first + 1, chain(2, 1).0, out] {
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
        let other = seeded_steps_with(8, !half, halves);
        assert!(check(after, &other).is_err());
    }
}

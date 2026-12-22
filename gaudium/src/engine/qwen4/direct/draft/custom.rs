//! Pinned Direct contracts of the drafter's own TPC programs (`gaudium_df_*`,
//! `gaudium_ds_*`) for Qwen4-35B-A3B-Dflash2: one lane, a block of 8 rows
//! (7 drafts), 2, 4 or 8 verify rows, plus 32 or 64 prompt rows. The
//! 4096-position linear cache and 2432-row rings have separate contracts.
//!
//! A node gets a program only when two readings of it agree:
//! - [`glue`] derives the object, the scalar words and the index space from
//!   the node's operands and attribute bytes by the rules of the graph
//!   compiler's glue (`kernels/glue/gdn_glue.cpp`, `st_glue.cpp`);
//! - [`select`] names the pinned launch: the release object's instruction
//!   digest, every operand as an exact dense view, the scalar words and the
//!   partition over the TPCs.
//!
//! Operands are in slot order, inputs before outputs, as the kernel's
//! `main` declares them. Shapes list the fastest axis first.
//!
//! A descriptor cannot check data. The step owner keeps these for every
//! launch (the reach test replays them against the kernel sources):
//! - `cursor` and `cursor_out` are in `0..=lmax`. With linear caches
//!   `cursor + rows <= 4096`: the context pass stores every verified row.
//! - `sp_depth[t] < 256`, so `cursor + sp_depth[t]` stays inside the
//!   rotation tables of `lmax + 256` rows.
//! - `a_out < rows`: the anchor is `tokens[0, a_out]`.
//! - `df_nofix` holds `{-1, -1}` (linear: no slot move) or `{floor, -1}`
//!   (rings). A zeroed pair would admit slot 0 as a context key.
//! - `D*_kcache`, `D*_vcache`, `D*_kblk` and `D*_vblk` hold finite values
//!   from load on. The kernels store only the rows they own, and a zero
//!   probability times a stale non-finite value is not zero.
//!
//! Loads and stores that run past the fastest axis are part of these
//! contracts: a load returns the descriptor's padding value (zero here)
//! and a store is culled lane by lane (tier B, TPC Programming Model,
//! "TPC Program Inputs/Outputs").
use super::batch::{BatchGeometry, BATCH_LANES, K3_ROWS_PER_LANE};
use super::{Element as Kind, Geometry, Kernel, Operand as Slot, WIDTHS};
use crate::engine::qwen4::direct::{
    abi::{grid, pin},
    experts::ONE,
    Program,
};
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor, ValidateArgs,
    },
};

type Result<T> = std::result::Result<T, String>;

/// Context allocation unit and extent of the linear-only programs.
const POSITIONS: u64 = 4096;
fn valid_limit(lmax: u64) -> bool {
    (POSITIONS..=1_048_576).contains(&lmax) && lmax.is_multiple_of(POSITIONS)
}

/// TPC cores one launch may partition its index space over.
const CORES: u32 = 24;

// Release objects of main 197592c9 with the SHA-384 of their whole `.text`.
// Each embeds its source, which equals `kernels/tpc/` byte for byte.
type Object = (&'static str, &'static str);
const CONV: Object = (
    "df_conv_gaudi2.o",
    "ba586edf02547e9146d3e0b22e87361be18a1dda88ee61a8d8d974f9da98039ff6208e42ac7e7e96b1a5e383cf06930b",
);
// Compiled from `kernels/tpc/df_conv_gaudi2.c -DBLOCKS`: resets the 2-tap
// convolution history at every `blk = 8` boundary so stacked lanes never leak.
const CONVB: Object = (
    "df_convb_gaudi2.o",
    "746c00f1c3202337049aab6d414c8b8bbdb8b256dd43a2e45da340de2a1c200f9229210580237683d3ceba4ae8dcfcc5",
);
const ATTN_PREP: Object = (
    "df_attn_prep_g2q8_gaudi2.o",
    "beb4f4342fcd2b48fdbfdd3297d73fbaed5dc06c1df66bee1ad28a24f874032ae7afa9fdfe02dd29e7ccb359659fb2b1",
);
const CTX: Object = (
    "df_ctx_gaudi2.o",
    "2c544ef32307d00f474bfa1955571d6f0949beb60ca81d2e1b5e978746bd50a3b6b1b67a0d54d7e8f581cf4c8253faf2",
);
const CTX_RING: Object = (
    "ds_ctxr_gaudi2.o",
    "67a4d8a838ad407ac1c6741f30ed712dac0c872aa554ae45701c56dc01faeda1ff76d4125ef914afba369c7da4c7420b",
);
const SOFTMAX: Object = (
    "ds_softmax_gaudi2.o",
    "97320d1ce18e2045de693cd0a7d6bc267f5a1fd855979c1074ca901fd8ee4bed0f356af5ac3c58a4bc304b33f678ed86",
);
const SOFTMAX_RING: Object = (
    "ds_softr_gaudi2.o",
    "179969571b8e7e8b37cdb24c75c6bf9640278c038ca106d58b8a8e1c7cdd8e28192a3796492a1f1fbf04180ae33b8bcc",
);
const POST: Object = (
    "df_post_g2q8_gaudi2.o",
    "2f1b8cc6c4b1b6fce03b9ddf9e0124f2c5d76dca04f9957982ecdff03e2349c8fa6daa900720b039b71f36d3bc129172",
);
const TOPK1: Object = (
    "df_topk1_gaudi2.o",
    "1ab33abc82b2424e0702c39621a2b144ddd035a585a9cda2a0b210b53b92cae8f074de096468dca87bb6d0071a8aaab8",
);
const TOPK2: Object = (
    "df_topk2_gaudi2.o",
    "90f44fd35632e484f7dd21726d99d60445e0f754c1ac80ca64346124a58bc2e040ed2aa63c15180c7e3a31c3f4ee9ca7",
);
const SCORE: Object = (
    "df_score_gaudi2.o",
    "e42ffc994401261e43c96efd57139a310d705a221f539c91d06477be6a430c66364a3db0ba4d9e9e159e0d4b31d653da",
);
const WALK: Object = (
    "df_walk_gaudi2.o",
    "dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951",
);
const IDS: Object = (
    "df_ids_gaudi2.o",
    "943dbaafa851ec38a2a43bedd089f8da37c950cb40222cd5be5976bb573588d827cafcccb3a66a2a5970f809313340f3",
);
const NEXT: Object = (
    "df_next_gaudi2.o",
    "c5156e9ee59fe3375671b27c9a3c5da76dd976403a54d3b3680bd3803ae5ea34e4dc4e91e9112cd7dd487748ec906391",
);

/// One pinned launch.
#[derive(Clone, Copy, Debug)]
struct Pinned {
    file: &'static str,
    text: [u8; 48],
    operands: &'static [Operand],
    dims: &'static [&'static [u32]],
    scalars: &'static [u32],
    space: IndexSpace,
}

impl Pinned {
    // The SDK takes a plain function pointer, so every pinned launch
    // carries the one that checks its own constants.
    const fn with(self, validate: ValidateArgs) -> (Self, ValidateArgs) {
        assert!(self.operands.len() == self.dims.len());
        (self, validate)
    }

    // The two ring-path programs read a pair of FP32 rotation tables.
    // All other axes, operands, grids, objects and scalar words stay fixed.
    fn rotary(&self) -> Option<usize> {
        if self.file == ATTN_PREP.0 { Some(5) }
        else if self.file == CTX_RING.0 { Some(3) }
        else { None }
    }

    // TODO(rusty-bends-overhaul): the SDK sees two equally long, dense rotary
    // views including the entire depth guard. The graph checks the exact limit.
    fn check(
        &self,
        args: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> std::result::Result<(), PacketError> {
        if args.len() != self.operands.len() || scalars != self.scalars || *space != self.space {
            return Err(PacketError::Job);
        }
        let rotary = self.rotary();
        let extent = if let Some(first) = rotary {
            let bytes = args[first].buffer.bytes();
            let rows = bytes / (128 * 4);
            if !bytes.is_multiple_of(128 * 4) || !valid_limit(rows.saturating_sub(256))
                || bytes != args[first + 1].buffer.bytes()
            {
                return Err(PacketError::Job);
            }
            [128, rows as u32]
        } else {
            [0, 0]
        };
        for (i, ((arg, op), dims)) in args.iter().zip(self.operands).zip(self.dims).enumerate() {
            let dims = if rotary.is_some_and(|first| (first..=first+1).contains(&i)) { &extent[..] } else { *dims };
            let (Input(element) | Output(element)) = *op;
            let elements: u64 = dims.iter().copied().map(u64::from).product();
            if !arg.buffer.address().is_multiple_of(CACHE_LINE)
                || *arg != Tensor::dense(arg.buffer, dims)?
                || arg.buffer.bytes() != element.bytes() * elements
            {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }
}

macro_rules! pinned {
    ($object:expr, $space:expr, $scalars:expr, $($op:expr => $dims:expr),+ $(,)?) => {{
        const P: Pinned = Pinned {
            file: $object.0,
            text: pin($object.1),
            operands: &[$($op),+],
            dims: &[$(&$dims),+],
            scalars: &$scalars,
            space: $space,
        };
        P.with(|args, scalars, space| P.check(args, scalars, space))
    }};
}

// Operands and scalar words that name the verify rows are constants of a
// launch, so each width has its own.
macro_rules! per_width {
    ($rows:expr, |$t:ident| $launch:expr) => {
        match $rows {
            2 => {
                const $t: u32 = 2;
                $launch
            }
            4 => {
                const $t: u32 = 4;
                $launch
            }
            32 => {
                const $t: u32 = 32;
                $launch
            }
            64 => {
                const $t: u32 = 64;
                $launch
            }
            // `contract` admits no other width.
            _ => {
                const $t: u32 = 8;
                $launch
            }
        }
    };
}

fn is_custom(guid: &str) -> bool {
    guid.starts_with("gaudium_df_") || guid.starts_with("gaudium_ds_")
}

fn refuse(k: &Kernel, why: impl std::fmt::Display) -> String {
    format!("Direct DFlash2 drafter: {} ({}) {why}", k.node, k.guid)
}

fn word(n: u64) -> Result<u32> {
    u32::try_from(n).map_err(|_| format!("drafter dimension {n} exceeds 32 bits"))
}

fn size(t: &Slot, axis: usize) -> u64 {
    t.dims.get(axis).copied().unwrap_or(1)
}

/// What the graph compiler's glue instantiates for a node.
#[derive(Debug, PartialEq, Eq)]
struct Glue {
    file: &'static str,
    scalars: Vec<u32>,
    /// Points of the one-dimensional index space.
    points: u64,
}

// TODO(rusty-bends-overhaul): Object, scalar words and index space follow the glue's rules for exactly the node's operands and attribute bytes.
fn glue(k: &Kernel) -> Result<Glue> {
    use Kind::{Bf16 as B, F32 as F, I32 as I};
    let typed = |ins: &[Kind], outs: &[Kind]| {
        let same = |have: &[Slot], want: &[Kind]| {
            have.len() == want.len() && have.iter().zip(want).all(|(t, e)| t.element == *e)
        };
        if same(&k.inputs, ins) && same(&k.outputs, outs) {
            Ok(())
        } else {
            Err(refuse(k, "has operands its glue rejects"))
        }
    };
    let i = |t: usize, axis: usize| size(&k.inputs[t], axis);
    let o = |t: usize, axis: usize| size(&k.outputs[t], axis);
    let (words, rest) = k.params.as_chunks::<4>();
    let attribute = |n: usize| words.get(n).map_or(0, |w| u32::from_le_bytes(*w));
    // Attribute words a node of this kernel carries, all of them read.
    let attributes = |n: usize| {
        if rest.is_empty() && words.len() == n {
            Ok(())
        } else {
            Err(refuse(k, format!("must carry {n} attribute words")))
        }
    };
    let size_error = || refuse(k, "has a shape its glue rejects");
    // The 16-query, 2-key-head builds are the only pinned head geometry.
    let heads = |nq: u64, nkv: u64| {
        if (nq, nkv) == (16, 2) {
            Ok(())
        } else {
            Err(refuse(
                k,
                format!("has {nq} query and {nkv} key heads, not 16 and 2"),
            ))
        }
    };
    let made = |object: Object, scalars: Vec<u32>, points: u64| Glue {
        file: object.0,
        scalars,
        points,
    };
    Ok(match k.guid.as_str() {
        "gaudium_df_conv" => {
            typed(&[B, F, F], &[B])?;
            attributes(2)?;
            let toff = match attribute(1) {
                0 => 320,
                toff => toff,
            };
            made(
                CONV,
                vec![word(i(0, 1))?, attribute(0), toff],
                i(0, 0) / 128,
            )
        }
        "gaudium_df_attn_prep" => {
            typed(&[B, B, B, F, F, F, F, I], &[B, B, B])?;
            attributes(0)?;
            let (qd, kvd) = (i(0, 0), i(1, 0));
            if !qd.is_multiple_of(128) || !kvd.is_multiple_of(128) || qd == 0 || kvd == 0 {
                return Err(size_error());
            }
            let (nq, nkv) = (qd / 128, kvd / 128);
            if !nq.is_multiple_of(nkv) {
                return Err(size_error());
            }
            heads(nq, nkv)?;
            made(ATTN_PREP, vec![word(i(0, 1))?], nq + nkv)
        }
        "gaudium_df_ctx" => {
            typed(&[B, B, F, F, F, I, I, I], &[B, B])?;
            attributes(0)?;
            let kvd = i(0, 0);
            if kvd == 0 || !kvd.is_multiple_of(128) {
                return Err(size_error());
            }
            made(CTX, vec![word(i(0, 1))?], kvd / 128)
        }
        "gaudium_ds_ctxr" => {
            typed(&[B, B, F, F, F, I, I, I], &[B, B])?;
            attributes(0)?;
            let (t, ring, nkv) = (i(0, 1), o(0, 1), o(0, 2));
            if nkv == 0
                || [i(0, 0), i(1, 0)] != [128 * nkv; 2]
                || i(1, 1) != t
                || i(2, 0) != 128
                || i(6, 0) < t
                || [k.outputs[0].dims.len(), k.outputs[1].dims.len()] != [3; 2]
                || [o(0, 0), o(1, 0)] != [128; 2]
                || (o(1, 1), o(1, 2)) != (ring, nkv)
                || ring < 128
                || !ring.is_multiple_of(128)
                || !(1..=ring).contains(&t)
            {
                return Err(size_error());
            }
            made(CTX_RING, vec![word(t)?, word(ring)?], nkv)
        }
        "gaudium_ds_softmax" => {
            typed(&[F, F, I, I], &[B, B])?;
            attributes(2)?;
            let (lmax, r, g) = (i(0, 0), i(0, 1), i(0, 2));
            let t = attribute(0);
            if t == 0 || t > 64 || !r.is_multiple_of(u64::from(t)) {
                return Err(size_error());
            }
            made(SOFTMAX, vec![t, word(lmax)?, attribute(1)], r * g)
        }
        "gaudium_ds_softr" => {
            typed(&[F, F, I, I], &[B, B])?;
            attributes(2)?;
            let (ring, r, g) = (i(0, 0), i(0, 1), i(0, 2));
            let (t, w) = (attribute(0), attribute(1));
            if k.inputs[0].dims.len() != 3
                || t == 0
                || t > 64
                || !r.is_multiple_of(u64::from(t))
                || w < 2
                || ring < 128
                || !ring.is_multiple_of(128)
                || ring < u64::from(w) + 256
                || (i(1, 0), i(1, 1), i(1, 2)) != (128, r, g)
                || k.outputs.iter().any(|p| p.dims.len() != 3)
                || (o(0, 0), o(0, 1), o(0, 2)) != (ring, r, g)
                || (o(1, 0), o(1, 1), o(1, 2)) != (128, r, g)
            {
                return Err(size_error());
            }
            made(SOFTMAX_RING, vec![t, word(ring)?, w], r * g)
        }
        "gaudium_df_post" => {
            typed(&[B], &[B])?;
            attributes(0)?;
            let (qd, nkv) = (o(0, 0), i(0, 2));
            if qd == 0 || !qd.is_multiple_of(128) || nkv == 0 || !(qd / 128).is_multiple_of(nkv) {
                return Err(size_error());
            }
            heads(qd / 128, nkv)?;
            made(POST, vec![word(o(0, 1))?], qd / 128)
        }
        "gaudium_df_topk1" => {
            typed(&[B], &[F, I])?;
            attributes(0)?;
            let (v, t, ch) = (i(0, 0), i(0, 1), o(0, 1));
            if !v.is_multiple_of(128) || ch == 0 || ch > 64 || (v / 128).div_ceil(ch) > 128 {
                return Err(size_error());
            }
            made(TOPK1, vec![word(ch)?, word(v / 128)?], ch * t)
        }
        "gaudium_df_topk2" => {
            typed(&[F, I], &[I, F])?;
            attributes(0)?;
            let ch = i(0, 1);
            if ch == 0 || ch > 64 {
                return Err(size_error());
            }
            made(TOPK2, vec![word(ch)?], i(0, 2))
        }
        "gaudium_df_score" => {
            typed(&[I, F, B, B, B, I], &[F])?;
            attributes(0)?;
            made(SCORE, vec![], o(0, 2))
        }
        "gaudium_df_walk" => {
            typed(&[F, I], &[I, I, I])?;
            attributes(0)?;
            made(WALK, vec![], 1)
        }
        "gaudium_df_ids" => {
            typed(&[I, I], &[I])?;
            attributes(1)?;
            made(IDS, vec![attribute(0)], 1)
        }
        "gaudium_df_next" => {
            typed(&[I; 5], &[I])?;
            attributes(1)?;
            made(NEXT, vec![attribute(0)], 1)
        }
        _ => return Err(refuse(k, "has no pinned Direct program")),
    })
}

// TODO(rusty-bends-overhaul): Each kernel has one pinned launch per verify width, cache form and draft vocabulary; nothing else is selected.
fn select(k: &Kernel, read: &Glue, rows: u64) -> Result<(Pinned, ValidateArgs)> {
    // A variant the node does not match is refused by `agree`.
    Ok(match k.guid.as_str() {
        // x, coefficients, base kernel -> y. 16 blocks of 128 channels.
        // Scalars: rows, feature offset of the side, tap offset.
        "gaudium_df_conv" => {
            macro_rules! side {
                ($foff:literal) => {
                    pinned!(CONV, grid([16, 1], 1), [8, $foff, 128],
                        Input(Bf16) => [2048, 8],
                        Input(F32) => [512, 8],
                        Input(F32) => [2048, 2],
                        Output(Bf16) => [2048, 8],
                    )
                };
            }
            match read.scalars[1] {
                0 => side!(0),
                _ => side!(256),
            }
        }
        // q, k, v, q norm, k norm, cos, sin, cursor_out -> q rows per KV
        // head, block keys, block values. 16 query heads, then 2 key heads.
        "gaudium_df_attn_prep" => pinned!(ATTN_PREP, grid([18, 1], 1), [8],
            Input(Bf16) => [2048, 8],
            Input(Bf16) => [256, 8],
            Input(Bf16) => [256, 8],
            Input(F32) => [128],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Output(Bf16) => [128, 64, 2],
            Output(Bf16) => [128, 128, 2],
            Output(Bf16) => [128, 128, 2],
        ),
        // k, v, k norm, cos, sin, cursor, depth, fix -> key and value
        // caches. Only the verified rows' slots are stored.
        "gaudium_df_ctx" => per_width!(rows, |T| pinned!(CTX, grid([2, 1], 1), [T],
            Input(Bf16) => [256, T],
            Input(Bf16) => [256, T],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Input(I32) => [T],
            Input(I32) => [2],
            Output(Bf16) => [128, 4096, 2],
            Output(Bf16) => [128, 4096, 2],
        )),
        // The same pass into rings: slot = position mod 2432.
        "gaudium_ds_ctxr" => per_width!(rows, |T| pinned!(CTX_RING, grid([2, 1], 1), [T, 2432],
            Input(Bf16) => [256, T],
            Input(Bf16) => [256, T],
            Input(F32) => [128],
            Input(F32) => [128, 4352],
            Input(F32) => [128, 4352],
            Input(I32) => [1],
            Input(I32) => [T],
            Input(I32) => [2],
            Output(Bf16) => [128, 2432, 2],
            Output(Bf16) => [128, 2432, 2],
        )),
        // Context scores, block scores, cursor_out, fix -> context and
        // block probabilities. One point per query row and KV head.
        // Scalars: block rows, cache rows, window.
        "gaudium_ds_softmax" => pinned!(SOFTMAX, grid([128, 1], 8), [8, 4096, 2048],
            Input(F32) => [4096, 64, 2],
            Input(F32) => [128, 64, 2],
            Input(I32) => [1],
            Input(I32) => [2],
            Output(Bf16) => [4096, 64, 2],
            Output(Bf16) => [128, 64, 2],
        ),
        "gaudium_ds_softr" => pinned!(SOFTMAX_RING, grid([128, 1], 8), [8, 2432, 2048],
            Input(F32) => [2432, 64, 2],
            Input(F32) => [128, 64, 2],
            Input(I32) => [1],
            Input(I32) => [2],
            Output(Bf16) => [2432, 64, 2],
            Output(Bf16) => [128, 64, 2],
        ),
        // Attention rows per KV head -> one row of 16 heads per block row.
        "gaudium_df_post" => pinned!(POST, grid([16, 1], 1), [8],
            Input(Bf16) => [128, 64, 2],
            Output(Bf16) => [2048, 8],
        ),
        // Logits -> the top 16 of each of 32 chunks per row. One point per
        // chunk and row. Scalars: chunks, 128-wide vectors of a row.
        "gaudium_df_topk1" => {
            macro_rules! vocabulary {
                ($v:literal) => {
                    pinned!(TOPK1, grid([256, 1], 16), [32, $v / 128],
                        Input(Bf16) => [$v, 8],
                        Output(F32) => [64, 32, 8],
                        Output(I32) => [64, 32, 8],
                    )
                };
            }
            match read.scalars[1] {
                1940 => vocabulary!(248320),
                _ => vocabulary!(98304),
            }
        }
        // Chunk lists -> the top 16 ids and values of each row.
        "gaudium_df_topk2" => pinned!(TOPK2, grid([8, 1], 1), [32],
            Input(F32) => [64, 32, 8],
            Input(I32) => [64, 32, 8],
            Output(I32) => [16, 8],
            Output(F32) => [16, 8],
        ),
        // Candidates, their logits, projection, predecessor and successor
        // tables by token id, block ids -> pair scores of the 7 steps.
        "gaudium_df_score" => pinned!(SCORE, grid([7, 1], 1), [],
            Input(I32) => [16, 8],
            Input(F32) => [16, 8],
            Input(Bf16) => [256, 8],
            Input(Bf16) => [256, 248320],
            Input(Bf16) => [256, 248320],
            Input(I32) => [8],
            Output(F32) => [16, 16, 7],
        ),
        // Scores, candidates -> the 7 drafts and their two runners-up.
        "gaudium_df_walk" => pinned!(WALK, ONE, [],
            Input(F32) => [16, 16, 7],
            Input(I32) => [16, 8],
            Output(I32) => [7],
            Output(I32) => [7],
            Output(I32) => [7],
        ),
        // tokens, a_out -> the block's ids: the anchor, then 7 masks.
        // Scalar: the checkpoint's mask token.
        "gaudium_df_ids" => per_width!(rows, |T| pinned!(IDS, ONE, [248077],
            Input(I32) => [1, T],
            Input(I32) => [1],
            Output(I32) => [8],
        )),
        // tokens, a_out, drafts, runners-up -> the next step's 8 ids: the
        // anchor and the whole chain of 7. No runner-up is read.
        "gaudium_df_next" => per_width!(rows, |T| pinned!(NEXT, ONE, [7],
            Input(I32) => [1, T],
            Input(I32) => [1],
            Input(I32) => [7],
            Input(I32) => [7],
            Input(I32) => [7],
            Output(I32) => [8],
        )),
        _ => return Err(refuse(k, "has no pinned Direct program")),
    })
}

// TODO(rusty-bends-overhaul): A program is returned only when the node, its glue reading and the pinned launch agree in object, scalars, index space and every operand.
fn agree(k: &Kernel, read: &Glue, pinned: &Pinned, lmax: u64) -> Result<()> {
    let s = pinned.space;
    let whole = s.base == [0; 5]
        && s.first_tpc == 0
        && s.grid[1..] == [1; 4]
        && s.box_size[1..] == [1; 4]
        && s.box_size[0] > 0
        && s.grid[0].is_multiple_of(s.box_size[0])
        && s.grid[0] / s.box_size[0] <= CORES;
    if read.file != pinned.file
        || read.scalars != pinned.scalars
        || read.points != u64::from(s.grid[0])
        || !whole
    {
        return Err(refuse(
            k,
            format!(
                "is {} with scalars {:?} over {} points, pinned as {} with {:?} over {}",
                read.file, read.scalars, read.points, pinned.file, pinned.scalars, s.grid[0]
            ),
        ));
    }
    let have = k
        .inputs
        .iter()
        .map(|t| (true, t))
        .chain(k.outputs.iter().map(|t| (false, t)));
    if k.inputs.len() + k.outputs.len() != pinned.operands.len() {
        return Err(refuse(
            k,
            "has another operand count than its pinned program",
        ));
    }
    let extent = [128, (lmax + 256) as u32];
    for (i, (((input, t), op), dims)) in have.zip(pinned.operands).zip(pinned.dims).enumerate() {
        let dims = if pinned.rotary().is_some_and(|first| (first..=first+1).contains(&i)) { &extent[..] } else { *dims };
        let element = match t.element {
            Kind::Bf16 => Bf16,
            Kind::F32 => F32,
            Kind::I32 => I32,
        };
        let want = if input {
            Input(element)
        } else {
            Output(element)
        };
        if want != *op
            || !t
                .dims
                .iter()
                .copied()
                .eq(dims.iter().copied().map(u64::from))
        {
            return Err(refuse(
                k,
                format!(
                    "binds {} as {:?} {:?}, pinned as {op:?} {dims:?}",
                    t.name, t.element, t.dims
                ),
            ));
        }
    }
    Ok(())
}

/// The pinned Direct program of one of the drafter's own kernels in a step
/// of `geometry`, `None` for any other kernel, or why this node is not
/// covered. Nothing is narrowed or defaulted.
///
/// Launches of one object may differ in scalar words and shapes
/// (`gaudium_df_conv` has two, the context pass and the ids one per
/// width), so the owner stages an object once and takes scalars and index
/// space from the program of each launch.
pub(in crate::engine::qwen4::direct) fn contract(
    kernel: &Kernel,
    geometry: Geometry,
) -> Result<Option<Program>> {
    if !is_custom(&kernel.guid) {
        return Ok(None);
    }
    if !WIDTHS.contains(&geometry.rows) || !valid_limit(geometry.lmax)
        || (geometry.lmax != POSITIONS && matches!(kernel.guid.as_str(), "gaudium_df_ctx" | "gaudium_ds_softmax"))
    {
        return Err(refuse(
            kernel,
            format!(
                "has unsupported Direct geometry {} at {}",
                geometry.rows, geometry.lmax
            ),
        ));
    }
    let read = glue(kernel)?;
    let (pinned, validate) = select(kernel, &read, geometry.rows)?;
    agree(kernel, &read, &pinned, geometry.lmax)?;
    Ok(Some(Program {
        file: pinned.file,
        spec: KernelSpec {
            text_sha384: pinned.text,
            operands: pinned.operands,
            scalar_words: pinned.scalars.len(),
            validate,
        },
        scalars: pinned.scalars,
        space: pinned.space,
    }))
}

/// Glue reading for B=2 batched custom kernels (`kernels/glue/sp_glue.cpp` for
/// `gaudium_df_convb`, plus existing glue rules for shared 16-row top-k and per-slot kernels).
// TODO(rusty-bends-overhaul): Batched convb must reset history every blk rows and never accept single-block conv across stacked lanes.
fn glue_batched(k: &Kernel) -> Result<Glue> {
    if k.guid == "gaudium_df_conv" {
        return Err(refuse(
            k,
            "single-block conv is forbidden in batched mode; require gaudium_df_convb",
        ));
    }
    if k.guid == "gaudium_df_convb" {
        use Kind::{Bf16 as B, F32 as F};
        let same = |have: &[Slot], want: &[Kind]| {
            have.len() == want.len() && have.iter().zip(want).all(|(t, e)| t.element == *e)
        };
        if !same(&k.inputs, &[B, F, F]) || !same(&k.outputs, &[B]) {
            return Err(refuse(k, "has operands its glue rejects"));
        }
        let (words, rest) = k.params.as_chunks::<4>();
        if !rest.is_empty() || words.len() != 3 {
            return Err(refuse(k, "must carry 3 attribute words"));
        }
        let foff = u32::from_le_bytes(words[0]);
        let toff = u32::from_le_bytes(words[1]);
        let blk = u32::from_le_bytes(words[2]);
        let h = size(&k.inputs[0], 0);
        let t = size(&k.inputs[0], 1);
        if k.inputs[0].dims.len() != 2
            || h == 0
            || !h.is_multiple_of(128)
            || t == 0
            || blk == 0
            || !t.is_multiple_of(u64::from(blk))
            || toff == 0
            || size(&k.inputs[1], 1) != t
            || u64::from(foff) + 2 * u64::from(toff) > size(&k.inputs[1], 0)
            || size(&k.inputs[2], 0) != h
            || size(&k.inputs[2], 1) != 2
            || size(&k.outputs[0], 0) != h
            || size(&k.outputs[0], 1) != t
        {
            return Err(refuse(k, "has a shape its glue rejects"));
        }
        return Ok(Glue {
            file: CONVB.0,
            scalars: vec![word(t)?, foff, toff, blk],
            points: h / 128,
        });
    }
    glue(k)
}

// TODO(rusty-bends-overhaul): Batched B=2 selects only pinned 16-row convb/topk1/topk2 and 4-row per-slot kernels; nothing else is admitted.
fn select_batched(k: &Kernel, read: &Glue) -> Result<(Pinned, ValidateArgs)> {
    Ok(match k.guid.as_str() {
        "gaudium_df_convb" => {
            macro_rules! side {
                ($foff:literal) => {
                    pinned!(CONVB, grid([16, 1], 1), [16, $foff, 128, 8],
                        Input(Bf16) => [2048, 16],
                        Input(F32) => [512, 16],
                        Input(F32) => [2048, 2],
                        Output(Bf16) => [2048, 16],
                    )
                };
            }
            match read.scalars[1] {
                0 => side!(0),
                _ => side!(256),
            }
        }
        "gaudium_df_topk1" => {
            macro_rules! vocabulary {
                ($v:literal) => {
                    pinned!(TOPK1, grid([512, 1], 32), [32, $v / 128],
                        Input(Bf16) => [$v, 16],
                        Output(F32) => [64, 32, 16],
                        Output(I32) => [64, 32, 16],
                    )
                };
            }
            match read.scalars[1] {
                1940 => vocabulary!(248320),
                _ => vocabulary!(98304),
            }
        }
        "gaudium_df_topk2" => pinned!(TOPK2, grid([16, 1], 1), [32],
            Input(F32) => [64, 32, 16],
            Input(I32) => [64, 32, 16],
            Output(I32) => [16, 16],
            Output(F32) => [16, 16],
        ),
        "gaudium_df_conv" => {
            return Err(refuse(
                k,
                "single-block conv is forbidden in batched mode; require gaudium_df_convb",
            ));
        }
        _ => select(k, read, K3_ROWS_PER_LANE)?,
    })
}

/// Pinned Direct program of one custom drafter kernel for a shared-weight single-lane
/// or B=2 K=3 batched step. Single-lane delegates unchanged to [`contract`].
#[allow(dead_code)]
pub(in crate::engine::qwen4::direct) fn contract_batched(
    kernel: &Kernel,
    geometry: BatchGeometry,
) -> Result<Option<Program>> {
    if !is_custom(&kernel.guid) {
        return Ok(None);
    }
    if geometry.lanes == 1 {
        return contract(
            kernel,
            Geometry {
                rows: geometry.rows_per_lane,
                lmax: geometry.lmax,
            },
        );
    }
    if geometry.lanes != BATCH_LANES
        || geometry.rows_per_lane != K3_ROWS_PER_LANE
        || geometry.lmax != POSITIONS
    {
        return Err(refuse(
            kernel,
            format!(
                "is pinned for {BATCH_LANES} lanes x {K3_ROWS_PER_LANE} rows at {POSITIONS} positions, not {} x {} at {}",
                geometry.lanes, geometry.rows_per_lane, geometry.lmax
            ),
        ));
    }
    let read = glue_batched(kernel)?;
    let (pinned, validate) = select_batched(kernel, &read)?;
    agree(kernel, &read, &pinned, POSITIONS)?;
    Ok(Some(Program {
        file: pinned.file,
        spec: KernelSpec {
            text_sha384: pinned.text,
            operands: pinned.operands,
            scalar_words: pinned.scalars.len(),
            validate,
        },
        scalars: pinned.scalars,
        space: pinned.space,
    }))
}

#[cfg(test)]
mod tests;

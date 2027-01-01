//! FP8 values beside BF16 keys (`--kv-cache bf16-fp8`): half the bytes of the V caches.
//!
//! The values are FP8 where they lie, and only there. The kernel that writes them rounds each to a
//! code, one byte vector a row; the kernels that copy them for an attention, three of them, write the
//! BF16 value of every code. All that follows, the probabilities, the products and the order of their
//! sums, is what a cache of BF16 values gets. So a reply still does not depend on the width of a step,
//! on drafts, on the other lanes or on where a kept prompt was cut.
//!
//! The codes reach from 2^-9 to 240. No kernel has an operand for a scale: a layer holds a power of two
//! in its value weights ([`exponent`]) and the inverse where its output leaves for the output matrix
//! ([`rescale`]). Both are exact, and between them is nothing but the gate, a factor.
use super::{abi, planner::copied, replay, Program};
use crate::engine::{
    direct_abi::Build,
    direct_fp8::{CAST, TABLE},
    direct_load::Source,
    fp8_onescale,
    fp8_pack::matrix_bf16,
    qwen4::KV_CHUNK,
};
use crate::{model_spec::ModelSpec, safetensors::SafetensorsStore};
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
        Tensor,
    },
};
use std::collections::BTreeMap;

type Check = std::result::Result<(), PacketError>;

const PREP: &str = "attn_prepov8_g2q8_gaudi2.o";
const GATHER: &str = "qsa_gatherv8_gaudi2.o";
const GATHER_WIDE: &str = "qsa_gatherpv8_gaudi2.o";
/// The copies of a narrow step's groups ([`super::multi`]) and of the start of a cache.
pub(super) const NEAR: (&str, [u8; 48]) = ("qsa_nearv8_gaudi2.o", abi::pin("34aa49da3a396d926ae8d8e61e41537fa88cf5b274035e6ab48472f01908ccf7516db0e28db070ea954fe19d11017653"));
pub(super) const FLAT: (&str, [u8; 48]) = ("qsa_flat_valuesv8_gaudi2.o", abi::pin("d27e95c638ac7dc9035eebf80a4e46f6903e2b3c476305c531eb66ccb7d735ec60da6dca944596ea4d1c1f151ba0cd05"));
pub(super) const GATHER_V8: (&str, [u8; 48]) = ("qsa_gathervv8_gaudi2.o", abi::pin("f4715815f20d13690c5f0af676b2311cceef90520a6cf6b38aa65ed53887330cdbf1ca5f56685919feac7efc324b6f60"));

/// The builds for FP8 values of the kernels that write and gather the cache.
const BUILDS: &[Build] = &[
    ("attn_prepo_g2q8_gaudi2.o", PREP, abi::pin("b279f54201a18a083b2e610012adbef513c9d4fb2f3dc9b801362a0f6ec36f06f67a64c45f0009b789c88952d5fafc0b")),
    ("qsa_gather_gaudi2.o", GATHER, abi::pin("714c92f8f6f26e39746a229d83343ca6fb1c7413b57d05686a143fba4509d6cf4ae7ce7d123c8bf0b4b1448981f15160")),
    ("qsa_gatherp_gaudi2.o", GATHER_WIDE, abi::pin("7540e945f2fa52a84416f33c6dff7374415c41df330a49501f3e1fd641ab829a978deea63bcdc53400b25a3cbb1388c0")),
];

/// Whether `file` is a kernel only loads with FP8 values launch.
#[cfg(test)]
pub(super) fn is_kernel(file: &str) -> bool {
    [NEAR.0, FLAT.0, GATHER_V8.0].contains(&file) || BUILDS.iter().any(|b| b.1 == file)
}

/// `p`, which writes or gathers a V cache, on one of FP8 codes.
// TODO(proof #1217): a program takes FP8 values exactly where the plan's V cache has them, and
// no program that reads one as BF16 stays in such a plan.
pub(super) fn of_codes(p: Program) -> std::result::Result<Program, String> {
    let p = p.rebuilt(BUILDS);
    let (operands, validate): (_, fn(&[Tensor], &[u32], &IndexSpace) -> Check) = match p.file {
        PREP => (PREP_OPS, prep_fits),
        GATHER | GATHER_WIDE => (GATHER_OPS, gather_fits),
        other => return Err(format!("{other} takes no FP8 values")),
    };
    Ok(Program { spec: KernelSpec { operands, validate, ..p.spec }, ..p })
}

const CHUNK: u32 = KV_CHUNK as u32;
const MAX_CHUNKS: u32 = 256;

/// The chunks of a pair of caches of two heads, both of the same positions.
// TODO(proof #1217): both caches hold every position the other holds.
fn chunks([k, v]: [&Tensor; 2]) -> std::result::Result<u32, PacketError> {
    let n = k.size[2] / 2;
    if k.size != v.size || !(1..=MAX_CHUNKS).contains(&n) || k.size[..3] != [256, CHUNK, 2 * n] {
        return Err(PacketError::Job);
    }
    Ok(n)
}

/// `gaudium_attn_prep` at a context of any length.
// TODO(proof #1217): one row of FP8 codes for each row of keys, in the row order of BF16 values.
fn prep_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> Check {
    let ([.., keys, values], &[rows, 0, 1, CHUNK]) = (a, s) else { return Err(PacketError::Job) };
    let n = chunks([keys, values])?;
    if rows == 0 || *g != replay::boxes([18, 1], [1, 1]) {
        return Err(PacketError::Job);
    }
    let (rope, cache) = (&[128, n * CHUNK + replay::PLACED][..], &[256, CHUNK, 2 * n][..]);
    abi::check_views(a, PREP_OPS, &[&[8192, rows], &[512, rows], &[512, rows], &[256], &[256], rope, rope, &[2], &[256, 8 * rows, 2], cache, cache])
}
const PREP_OPS: &[Operand] = &[
    Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Input(F32), Input(I32),
    Output(Bf16), Output(Bf16), Output(Fp8_143),
];

/// `gaudium_qsa_gather` at a context of any length.
// TODO(proof #1217): the gathered values are BF16, as many as the BF16 build writes.
fn gather_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> Check {
    let ([_, keys, values, ..], &[rows, 0, 512, slices, 12]) = (a, s) else { return Err(PacketError::Job) };
    let n = chunks([keys, values])?;
    if rows == 0 || slices != replay::slices(rows) || *g != replay::gather_space(rows) {
        return Err(PacketError::Job);
    }
    let (cache, beside) = (&[256, CHUNK, 2 * n][..], replay::beside(rows));
    abi::check_views(a, GATHER_OPS, &[
        &[256, 8 * rows, 2], cache, cache, &[64, (n * CHUNK).div_ceil(8192), rows], &[1],
        &[256, 8, 2 * rows], &[256, 2176, 2 * rows], &[256 * beside, 2176, 2 * rows / beside],
    ])
}
const GATHER_OPS: &[Operand] = &[Input(Bf16), Input(Bf16), Input(Fp8_143), Input(I32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16)];

/// The powers of two of the values of every attention layer of a load, by layer.
pub(super) type Exponents = BTreeMap<usize, i32>;

/// [`Exponents`] of `store`'s model: none where the values stay BF16.
pub(super) fn exponents(store: &SafetensorsStore, spec: &ModelSpec) -> std::result::Result<Exponents, String> {
    if !spec.fp8_values {
        return Ok(BTreeMap::new());
    }
    (0..spec.n_layers as usize).filter(|&l| spec.is_full_attention_layer(l)).map(|l| Ok((l, exponent(store, spec, l)?))).collect()
}

/// The largest power of two that takes no value of layer `l` past the largest code.
///
/// The layer's input is the mean over the streams of the residual of `gate * norm(stream) * gain`, a gate
/// between 0 and 1. A normed stream has length `sqrt(hidden)`, so a row of the value matrix gives at most
/// the mean of its lengths under the gains of the streams, times that. The bound is the checkpoint's: it
/// is the same whether the weights then run in BF16 or in FP8, whose rounding [`fp8_onescale::bound_exponent`]
/// has room for.
// TODO(proof #1217): |V| * 2^exponent <= FP8_MAX for every residual (no saturation).
fn exponent(store: &SafetensorsStore, spec: &ModelSpec, l: usize) -> std::result::Result<i32, String> {
    let (hid, streams) = (spec.hidden, spec.qwen4.as_ref().ok_or("no Qwen4 geometry")?.hc_count);
    let prefix = format!("{}layers.{l}.", spec.text_prefix);
    let weights = floats(&matrix_bf16(store, &format!("{prefix}self_attn.v_proj.weight"), [spec.kv_dim(), hid])?);
    let name = format!("{prefix}attn_hyper_connection.hc_norm.weight");
    let norm = store.get(&name).map_err(|e| e.to_string())?;
    if norm.dtype != "BF16" || norm.shape != [streams * hid] {
        return Err(format!("{name}: expected BF16 [{}], found {} {:?}", streams * hid, norm.dtype, norm.shape));
    }
    let gains: Vec<f32> = floats(store.tensor_bytes(&name).map_err(|e| e.to_string())?.ok_or_else(|| format!("{name} is not mapped"))?).iter().map(|w| 1.0 + w).collect();
    let gains: Vec<&[f32]> = gains.chunks_exact(hid as usize).collect();
    fp8_onescale::bound_exponent(&weights, &gains).map_err(|e| format!("values of layer {l}: {e}"))
}

fn floats(bf16: &[u8]) -> Vec<f32> {
    bf16.as_chunks::<2>().0.iter().map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)).collect()
}

/// Puts the power of two of its layer into weight `name`, if it is one that carries it: up in the value
/// matrix, down in the output matrix. `fp8`: whether a matrix is FP8 codes. Such a matrix stays as it is:
/// the scales of its products stand in for the value matrix, and for the output matrix the scale that its
/// input is rounded with, which then gives the codes of BF16 values.
// TODO(proof #1217): every value a layer makes has the factor once and what its output matrix
// reads has the inverse once, in every weight format.
pub(super) fn rescale<'a>(name: &str, data: Source<'a>, by: &Exponents, fp8: impl Fn(&str) -> bool) -> std::result::Result<Source<'a>, String> {
    let owner = name.strip_prefix(TABLE).or_else(|| name.strip_prefix(CAST)).unwrap_or(copied(name).unwrap_or(name));
    let Some((l, _)) = crate::engine::qwen4::split_layer(owner) else { return Ok(data) };
    let Some(&e) = by.get(&l) else { return Ok(data) };
    let [values, output, site] = ["W_v", "W_o", "core_cs"].map(|what| format!("L{l}_{what}"));
    let e = match owner {
        _ if owner == values && fp8(&values) != name.starts_with(TABLE) => return Ok(data),
        _ if owner == values => e,
        _ if owner == output && (fp8(&output) || name.starts_with(TABLE)) => return Ok(data),
        _ if owner == output || owner == site => -e,
        _ => return Ok(data),
    };
    let factor = 2f32.powi(e);
    let mut out = data.bytes().to_vec();
    let exact = if name == site {
        out.as_chunks_mut::<4>().0.iter_mut().all(|b| {
            let y = f32::from_le_bytes(*b) * factor;
            *b = y.to_le_bytes();
            y.is_normal()
        })
    } else {
        out.as_chunks_mut::<2>().0.iter_mut().all(|b| {
            // (what falls below 2^-126 counts for nothing in a product)
            let y = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16) * factor;
            *b = ((y.to_bits() >> 16) as u16).to_le_bytes();
            y.is_finite()
        })
    };
    if !exact {
        return Err(format!("{name} does not hold a factor of 2^{e}"));
    }
    Ok(out.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    /// The factor is once in what makes the values and its inverse once in what reads the output, in
    /// every weight format, and no other weight changes.
    #[test]
    fn a_layer_carries_its_power_of_two_up_and_down_once() {
        let by = Exponents::from([(3, 4)]);
        let w = f16(&[1.5, -0.25, 0.0]);
        let cs = 8f32.to_le_bytes().to_vec();
        let run = |name: &str, data: &[u8], fp8: bool| rescale(name, data.to_vec().into(), &by, |_| fp8).unwrap().bytes().to_vec();
        let (up, down) = (f16(&[24.0, -4.0, 0.0]), f16(&[0.09375, -0.015625, 0.0]));
        // BF16 weights: the matrices themselves (and a copy by rows)
        assert_eq!((run("L3_W_v", &w, false), run("L3_W_o", &w, false)), (up.clone(), down.clone()));
        assert_eq!(run("L3_W_v_rows", &w, false), up);
        // FP8 weights: the scales of the values' products and the rounding of the output's input
        assert_eq!((run("#table.L3_W_v", &w, true), run("#cast.L3_core_cs", &w, true)), (up, down));
        assert_eq!(run("L3_core_cs", &cs, true), 0.5f32.to_le_bytes());
        for (name, fp8) in [("L3_W_v", true), ("L3_W_o", true), ("#table.L3_W_o", true), ("L3_core_sa", true), ("L3_W_k", false), ("L2_W_v", false), ("L7_W_o", false), ("rope_c", false)] {
            assert_eq!(run(name, &w, fp8), w, "{name}");
        }
        assert!(rescale("L3_W_v", f16(&[3e38]).into(), &by, |_| false).is_err());
    }

    #[test]
    fn only_kernels_of_the_values_take_codes() {
        for rows in [1, 2, 4, 8, 64] {
            for guid in ["gaudium_attn_prep", "gaudium_qsa_gather"] {
                let p = replay::contract(guid, rows).unwrap();
                let q = of_codes(p).unwrap();
                assert!(is_kernel(q.file) && !is_kernel(p.file));
                assert_eq!((q.scalars, q.space, q.spec.scalar_words), (p.scalars, p.space, p.spec.scalar_words));
            }
        }
        assert!(of_codes(replay::contract("gaudium_qsa_select", 1).unwrap()).is_err());
    }
}

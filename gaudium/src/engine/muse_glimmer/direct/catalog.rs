//! SHA-384-pinned TPC-C kernel catalog for Muse Glimmer 1.5 30B Direct-SCAL.
use crate::engine::{direct_pages::row_pipe::BLOCK_TABLE, direct_row_list, fp8_onescale::sidx};
use super::abi::{pin, signature, space, Program, Slot, Texts};
use super::layout::{BLOCK_Q_ROWS, PF_UNITS, T1_Q_ROWS};
use super::{
    Result, ATTN_SCALE, DG_KP, DG_KV_DIM, DG_KV_HEADS, DG_Q_DIM, HEAD_DIM, HIDDEN, INTER, KV_CHUNK,
    KV_DIM, MAX_CHUNKS, MAX_CTX, MAX_V_CHUNKS, N_KV_HEADS, OUT_MULT, PF_MLP_BLOCK, PF_MLP_BLOCKS, PF_M_ATTN, PF_SUBS,
    PF_SWA_M_ATTN, PF_SWA_SUBS,
    POST_NORM_EPS, PREFILL_ROWS, PV_CHUNK, QK_SCALE, Q_DIM, RMS_EPS, ROWS, SLIDING_WINDOW, SOFTCAP,
    SWA_RING, VOCAB, VOCAB_PAD,
};
use g2cf_exec::tpc::{
    Element::{Bf16, Fp8_143, F32, I32},
    Operand::{Input, Output},
};
use std::path::Path;

pub(super) const MG_EMBED_PIN: [u8; 48] = pin("e4708abc0ffcf1410207f57e1d92391dc0313e3158a8d466760cc95b06885b32656db361f98870d23e35cafdc4ce8de9");
pub(super) const MG_RMSNORM_PIN: [u8; 48] = pin("dcf42a0410333f4ca5a5f33c66c17c7b9ae80f86c08c36ea92ff4ec5198d43a0b01c58775f1e13eafc1c679d54b8fdd9");
pub(super) const MG_POST_NORM_ADD_PIN: [u8; 48] = pin("776e18cceff80e0c26717095765f8e4b75221ad7d75f3ce253945eed5218c0e0ff61e315b9176508cac4b8a0df55a0be");
const MG_ATTN_PREP_PIN: [u8; 48] = pin("750f659e1e290325aa4061ea50858f6f4f694e5511c26ff4975edd421bc54a7582442ce9d8975af6d979df0592a3712f");
/// Paired-KV variant (`-DVPAIR`): natural `k_cache`, sequential paired `v_cache [256, 4096, pages]`
/// (full) or `[256, SWA_RING]` (SWA) with zero `vp` interleaving.
pub(super) const MG_ATTN_PREP_VP_PIN: [u8; 48] = pin("d5264e1185acfd893ffdd4b693e909080c85923eb769fe1ea60c539eb215730919270fc0b436532edcbad2c254d64012");
/// The paired-KV prep with FP8 values in the row order of the FP8 weights (`-DVPAIR -DV8`).
const MG_ATTN_PREP_V8_PIN: [u8; 48] = pin("7cd39af6b3ab98432f57041ebef3158f712e7f0793eeea5283bdf4f484e0e203553f0afeb2116b74e996512bcfc10784");
/// ... and the two for the rows of a drafted block (`-DTREE`).
const MG_ATTN_PREP_VP_TREE_PIN: [u8; 48] = pin("343463a3ef33b2d073ecd3c293107e0625d20cc4f2b8e7359dfd44e177acd56012c648e99704ba879ddf82476f197922");
const MG_ATTN_PREP_V8_TREE_PIN: [u8; 48] = pin("18e5ae8351c98ca6de8c0a0b56962e3b23d7147f3e6e557cb03b2706613e6cdaeed764614905e0536aa9116f9d598ec0");
const MG_SOFTMAX_PIN: [u8; 48] = pin("e7d3252acec6e50918e69cc6a860da88434968359e5f4373a2e8d5b141b114c9173565241fa4e56d9693bee675c47c61");
/// Rows a core takes of a 512-row attention kernel (a block's 256 rows for each KV head): the
/// rows are independent, so the split only decides how many cores work, and 24 boxes use
/// every core where 16 boxes of 32 rows left eight idle.
// TODO(rusty-bends-overhaul): 512.div_ceil(ROW_BOX) == CORES, and every kernel launched with
// this split loops over the rows of its box without state from another row.
const ROW_BOX: u32 = 512u32.div_ceil(24);
const MG_ONLINE_SOFTMAX_PIN: [u8; 48] = pin("fe56d7ad27968319da121f78495a077c3995a7fd3253caaa02fa59374a2f4dc1fde5c9dcb39192240a895676d667994e");
const MG_ONLINE_ACCUM_PIN: [u8; 48] = pin("2ee89534a041ef14c2923ce5aef3d3ed7d56c086023d9a87a85178d3e83c8fb8357d10eaa5ec95a873b39bd0be0ac42f");
const MG_KV_STAGE_PIN: [u8; 48] = pin("c31dfb30586e4663d36ff8529f09e04e79aa7afd1fa2dc8b7dc9b5ddeb277bf3b89f6a166f5338871339389e2d91cd7a");
const MG_SWA_STAGE_PIN: [u8; 48] = pin("265db31902113f90e77c89f6833437abddd19be99b87039ff1e284962ac3e345dcff2352c17535deab6adbaf0184f3d7");
const MG_ATTN_GATE_PIN: [u8; 48] = pin("e8749eae33d99ba048a79b720cd608de79bca1eec683881b8b8966f49c5f79bea61074df22241f67a2be235f986f4368");
const MG_ATTN_GATE_F32_PIN: [u8; 48] = pin("0a6d11bf346c4d99037040a5b5c60d90912d3e216730f277ad04c747d17e2c6b572e607fd254d1beba78c28cb2b00cb2");
pub(super) const MG_SWIGLU_PIN: [u8; 48] = pin("b072848b7036e99d1ab5a327e4f10538f1c24cf842bb67e829cd5ed10cf02a64698988223c8be3b9245d1913f8d441d6");
const MG_ATTN_OUT_PIN: [u8; 48] = pin("be997181f7feb93456be4e361da482e0c107c51cbb70458c11e2d54e8ce66c643f808379bfdb82feaf4bd8d0e97faf7e");
const MG_ATTN_OUT_FP8_PIN: [u8; 48] = pin("122092aefae36bd2a660e486a9f4da11fd28b67ea081b413d261b463324a69fed07794ae0a3de8e9b600b4f36927589e");
const MG_RESNORM_PIN: [u8; 48] = pin("92faf48cb94ab0fd6f5fd9abf129d75521da577d2306be1818f64fada96ea9e9dc859cd104028f9c7c6a455aebaaee12");
const MG_RESNORM_FP8_PIN: [u8; 48] = pin("22b81ab8433fc968db94fcce1833374632c91c3daabf607c1de41dfea1e576a014ebfb07aefd4252e52360a944e50573");
pub(super) const MG_LOGIT_SOFTCAP_PIN: [u8; 48] = pin("73f23baea59e02443a381c527a4a9aacd49d7fb7fc0a08b8443997ba81962ff443df3d009b407364493a72613d4d2316");
const MG_COPY_PIN: [u8; 48] = pin("c89d29a6aff9331b8cf212c82d618f77f9e5fc96c54e01ca4e4bc72631d23721640572bcdd456980b587699f35bdffdb");
const DG_EMBED_PIN: [u8; 48] = pin("1e409221e8733036deb5be173367fc6fb948f678596b0282fe2b5b0fb0b228375427aaf66d811cec6b0c2fbf9ab223a2");
const DG_ATTN_PREP_PIN: [u8; 48] = pin("ab7e6d357a17d4ac3afdb08673fdbe88e6882f5938e7de13623e58a39e39a032c617618e8b530dbbad00536c514bbcac");
const DG_CTX_PREP_PIN: [u8; 48] = pin("5e0da60908fbe9877bed9da83c56695018cf50aff7334b0eaea67a09fa6530c1af074dde3a03c15a3a2ec18aafc101d2");
const DG_UNGROUP_PIN: [u8; 48] = pin("0ddbfa772cd81fe965390dddce18cc50a7cb0ca48c39cf9b819006826eb3a920ce50e087eb72fee2b5f3ac91830ec3e9");
const DG_ADD_PIN: [u8; 48] = pin("26840b4ede15629a6a4d4e06644fc142c0550167a5c3f99d6ab96b2c186eb290f2e1566f6bae0793e037a8a0e912eecc");
const DF_CONV_PIN: [u8; 48] = pin("ba586edf02547e9146d3e0b22e87361be18a1dda88ee61a8d8d974f9da98039ff6208e42ac7e7e96b1a5e383cf06930b");
const DF_CAST_PIN: [u8; 48] = pin("5540fba62054fd1f16cd7fb8cc03d27d6f343749d32861dbf925220a96903fa8b2a03fdb884beb786b6f47c099735e6f");

pub(super) const MG_RMSNORM_FP8_PIN: [u8; 48] = pin("c29c9bd5698fb6b03e32e5acaf0c6a4abdb3467efd958aee12950ebf7cb99d56076d2f16e0aedf610ad622411f72375c");
const MG_RMSNORM_BOTH_PIN: [u8; 48] = pin("0b0c482ef48bb029ae58307b500e2733786358bb42869c7fc8b428d7196f0b95975f0bb511eb12b9cf3abcacf5d2e6ec");
const DF_CONV_FP8_PIN: [u8; 48] = pin("5faa3a9d2e7a8f694dd1d5bc0333c1fea84152f59000ec52b4aca3acc76d907cc11b499cdd4f3b16a978c57b83004662");
const DG_UNGROUP_FP8_PIN: [u8; 48] = pin("bdd0d3c0df37a0825777e41767cbb9242a95df0282e06d786c928214a644a8bc367dfe394358a850f3770fbdbc1aa3fd");
const MG_ATTN_GATE_FP8_PIN: [u8; 48] = pin("b4adbe309cbadf53c78251f72a9d32f2018132c200bc36fd6f0c52c031a4c1eb6861cd695baab1ac2d3585fe4aeab3e3");
const MG_ATTN_GATE_F32_FP8_PIN: [u8; 48] = pin("38d02c2f7e4c395ac14830de77e3e1a0409975ba01675fb2dd07b2156f1c42dcda2e4135634205c9a0957914bf62115e");
pub(super) const MG_SWIGLU_FP8_PIN: [u8; 48] = pin("871a9c57efe4f1075b2a4a08ac3d4d3c8117394f61f29734266938224c13605ee871b8de6a11b2fd8ed37a6932d1b763");
pub(super) const MG_ATTN_PREP_BATCH_PIN: [u8; 48] = pin("134458925aec34089a3dd1ed0d5df704c8a70654683f6590b51b2dfe72923c77b896886fb7b65807448aa21d9cac2fd6");
pub(super) const MG_SOFTMAX_BATCH_PIN: [u8; 48] = pin("54566043de35b9d99cedfea340da6c133026f3089155960842cf2f4769dc6f030d8db4cc4f6a2e7b13d67e9e9468631e");
pub(super) const MG_ATTN_GATE_BATCH_PIN: [u8; 48] = pin("9709f7bc33218a15d3d5e650782cbd44b749b412160683af7e84ab60c7e1d2c3a61264d8ecf7f574d862cf097ff3ff6e");
pub(super) const MG_ATTN_GATE_BATCH_FP8_PIN: [u8; 48] = pin("ab75ffac74f139bfa630986b3d8b78846b740be7ae2682671075b10c229dd8bdb96114af01ae2a433bd6e36919c313d9");

const RMS_EPS_BITS: u32 = RMS_EPS.to_bits();
const POST_NORM_EPS_BITS: u32 = POST_NORM_EPS.to_bits();
const QK_SCALE_BITS: u32 = QK_SCALE.to_bits();
const ATTN_SCALE_BITS: u32 = ATTN_SCALE.to_bits();
/// Prompt queries are scaled so that a score is in units of 1/512 octave (`engine::direct_pages`):
/// the model's score scale times `512 log2 e`. Unit-RMS queries and keys of 128 channels bound a
/// score by 128 times this factor, 32,343 units: inside the 2^15 the fixed-reference weights need.
// TODO(rusty-bends-overhaul): prove 128 * PF_SCORE_UNITS < 32768 from the unit-RMS norms.
const PF_SCORE_UNITS: f32 = QK_SCALE * ATTN_SCALE * 512.0 * std::f32::consts::LOG2_E;
pub(super) const PF_SCORE_UNITS_BITS: u32 = PF_SCORE_UNITS.to_bits();
const OUT_MULT_BITS: u32 = OUT_MULT.to_bits();
const SOFTCAP_BITS: u32 = SOFTCAP.to_bits();

pub(super) fn embed_t1() -> Program {
    signature!(
        "mg_embed_gaudi2.o",
        MG_EMBED_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS],
        Input(Bf16) => [HIDDEN, VOCAB_PAD],
        Input(I32) => [1],
        Output(Bf16) => [HIDDEN, 1],
    )
}

pub(super) fn rmsnorm_layer_t1() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 1],
        Input(Bf16) => [HIDDEN, 1],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, 1],
    )
}

pub(super) fn rmsnorm_final_t1() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 0],
        Input(Bf16) => [HIDDEN, 1],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, 1],
    )
}

pub(super) fn post_norm_add_t1() -> Program {
    signature!(
        "mg_post_norm_add_gaudi2.o",
        MG_POST_NORM_ADD_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [POST_NORM_EPS_BITS],
        Input(Bf16) => [HIDDEN, 1],
        Input(Bf16) => [HIDDEN],
        Input(Bf16) => [HIDDEN, 1],
        Output(Bf16) => [HIDDEN, 1],
    )
}

pub(super) fn attn_prep_rope_t1() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [1, RMS_EPS_BITS, QK_SCALE_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, 1],
        Input(Bf16) => [2 * KV_DIM, 1],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn attn_prep_nope_t1() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [1, RMS_EPS_BITS, QK_SCALE_BITS, 0, 0],
        Input(Bf16) => [Q_DIM, 1],
        Input(Bf16) => [2 * KV_DIM, 1],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS, MAX_V_CHUNKS],
    )
}

pub(super) fn softmax_sliding_t1() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [1, SLIDING_WINDOW, ATTN_SCALE_BITS, 0, SWA_RING],
        Input(F32) => [SWA_RING, 16, N_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, 16, N_KV_HEADS],
    )
}

pub(super) fn kv_stage() -> Program {
    signature!(
        "mg_kv_stage_gaudi2.o",
        MG_KV_STAGE_PIN,
        space([256, 1, 1, 1, 1], [12, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS],
        Input(I32) => [64],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS],
        Output(I32) => [64],
    )
}

pub(super) fn online_softmax_t1() -> Program {
    signature!(
        "mg_online_softmax_gaudi2.o",
        MG_ONLINE_SOFTMAX_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [1, ATTN_SCALE_BITS],
        Input(F32) => [KV_CHUNK, 16, N_KV_HEADS],
        Input(I32) => [1],
        Input(I32) => [64],
        Output(Bf16) => [PV_CHUNK, 16, N_KV_HEADS],
        Output(Bf16) => [PV_CHUNK, 16, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 16, N_KV_HEADS],
    )
}

pub(super) fn online_accum_first_t1() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [16, 1],
        Input(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 16, N_KV_HEADS],
    )
}

pub(super) fn online_accum_merge_t1() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [16, 0],
        Input(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 16, N_KV_HEADS],
    )
}

pub(super) fn attn_gate_t1() -> Program {
    signature!(
        "mg_attn_gate_gaudi2.o",
        MG_ATTN_GATE_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [1],
        Input(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, 1],
        Output(Bf16) => [Q_DIM, 1],
    )
}

pub(super) fn attn_gate_f32_t1() -> Program {
    signature!(
        "mg_attn_gate_f32_gaudi2.o",
        MG_ATTN_GATE_F32_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [1],
        Input(F32) => [HEAD_DIM, 16, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, 1],
        Output(Bf16) => [Q_DIM, 1],
    )
}

pub(super) fn swiglu_t1() -> Program {
    signature!(
        "mg_swiglu_bf16_gaudi2.o",
        MG_SWIGLU_PIN,
        space([INTER / 256, 1, 1, 1, 1], [4, 1, 1, 1, 1]),
        [0],
        Input(Bf16) => [INTER, 1],
        Input(Bf16) => [INTER, 1],
        Output(Bf16) => [INTER, 1],
    )
}

/// Validator for paired-KV full-attention `mg_attn_prep_vp_gaudi2.o` supporting any
/// `kv_chunks in 1..=MAX_CHUNKS` (`k_cache [128, 16384, 2, kv_chunks]`,
/// `v_cache [256, 4096, kv_chunks * 4]`).
// TODO(rusty-bends-overhaul): prove dynamic kv_chunks in 1..=MAX_CHUNKS keeps k_cache and
// v_cache dense, cache-line aligned, and pairwise disjoint from all inputs and outputs.
fn validate_attn_prep_vp_nope(
    sig: &crate::engine::direct_abi::Sig,
    args: &[g2cf_exec::tpc::Tensor],
    scalars: &[u32],
    sp: &g2cf_exec::tpc::IndexSpace,
) -> std::result::Result<(), g2cf_exec::packets::PacketError> {
    use g2cf_exec::arena::CACHE_LINE;
    use g2cf_exec::packets::PacketError;
    use g2cf_exec::tpc::Tensor;
    let n = sig.ops.len();
    if n < 8 || args.len() != n || scalars != sig.scalars || *sp != sig.space {
        return Err(PacketError::Job);
    }
    let (kn, vn) = (n - 2, n - 1);
    for i in 0..kn {
        let el = match sig.ops[i] {
            Input(k) | Output(k) => k,
        };
        let bytes = sig.dims[i]
            .iter()
            .try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)));
        if !args[i].buffer.address().is_multiple_of(CACHE_LINE)
            || bytes != Some(args[i].buffer.bytes())
            || args[i] != Tensor::dense(args[i].buffer, sig.dims[i])?
        {
            return Err(PacketError::Job);
        }
    }
    let kc = args[kn].size[3];
    let vp = args[vn].size[2];
    let k_dims = [HEAD_DIM, KV_CHUNK, N_KV_HEADS, kc];
    let v_dims = [2 * HEAD_DIM, 4096, vp];
    let k_bytes = u64::from(HEAD_DIM) * u64::from(KV_CHUNK) * u64::from(N_KV_HEADS) * u64::from(kc) * 2;
    let v_el = match sig.ops[vn] {
        Input(k) | Output(k) => k,
    };
    let v_bytes = u64::from(2 * HEAD_DIM) * 4096u64 * u64::from(vp) * v_el.bytes();
    if kc == 0
        || kc > MAX_CHUNKS
        || vp != kc * (KV_CHUNK / 4096)
        || !args[kn].buffer.address().is_multiple_of(CACHE_LINE)
        || !args[vn].buffer.address().is_multiple_of(CACHE_LINE)
        || args[kn].buffer.bytes() != k_bytes
        || args[vn].buffer.bytes() != v_bytes
        || args[kn] != Tensor::dense(args[kn].buffer, &k_dims)?
        || args[vn] != Tensor::dense(args[vn].buffer, &v_dims)?
    {
        return Err(PacketError::Job);
    }
    for i in 0..n {
        for j in 0..i {
            if (matches!(sig.ops[i], Output(_)) || matches!(sig.ops[j], Output(_)))
                && args[i].buffer.overlaps(args[j].buffer)
            {
                return Err(PacketError::Job);
            }
        }
    }
    Ok(())
}

/// A paired-KV prep program over `$rows` rows, with the V cache in BF16 or (`$v8`) as FP8 in the row
/// order of the FP8 attention weights, times the factor `V_STORE` of the layer's scale table (one more input).
macro_rules! prep_vp {
    (@one [$($op:expr => $dim:expr),*] [$($slot:expr)?], $file:expr, $pin:expr, $el:expr, $rows:expr, $box:expr, $q:expr, $k:expr, $v:expr, [$rope:expr, $ring:expr], $check:path) => {{
        const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
            ops: &[
                Input(Bf16), Input(Bf16), Input(I32), Input(Bf16), Input(Bf16), $($op,)*
                Output(Bf16), Output(Bf16), Output($el),
            ],
            dims: &[
                &[Q_DIM, $rows],
                &[2 * KV_DIM, $rows],
                &[1],
                &[HEAD_DIM, MAX_CTX],
                &[HEAD_DIM, MAX_CTX],
                $(&$dim,)*
                &$q,
                &$k,
                &$v,
            ],
            scalars: &[$rows, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, $rope, $ring $(, $slot)?],
            space: space([$rows, 1, 1, 1, 1], [$box, 1, 1, 1, 1]),
        };
        Program {
            file: $file,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: $pin,
                operands: SIG.ops,
                scalar_words: SIG.scalars.len(),
                validate: |args, scalars, sp| $check(&SIG, args, scalars, sp),
            },
            sig: &SIG,
        }
    }};
    ($v8:expr, $rows:expr, $box:expr, $q:expr, $k:expr, $v:expr, [$rope:expr, $ring:expr], $check:path $(,)?) => {
        match $v8 {
            true => prep_vp!(
                @one [Input(F32) => [64]] [sidx::V_STORE], "mg_attn_prep_v8_gaudi2.o", MG_ATTN_PREP_V8_PIN, Fp8_143, $rows, $box, $q, $k, $v, [$rope, $ring], $check
            ),
            false => prep_vp!(
                @one [] [], "mg_attn_prep_vp_gaudi2.o", MG_ATTN_PREP_VP_PIN, Bf16, $rows, $box, $q, $k, $v, [$rope, $ring], $check
            ),
        }
    };
}

pub(super) fn attn_prep_vp_rope_t1(v8: bool) -> Program {
    prep_vp!(
        v8,
        1,
        1,
        [HEAD_DIM, 16, N_KV_HEADS],
        [HEAD_DIM, SWA_RING, N_KV_HEADS],
        [2 * HEAD_DIM, SWA_RING],
        [1, SWA_RING],
        crate::engine::direct_abi::Sig::validate,
    )
}

pub(super) fn attn_prep_vp_nope_t1(v8: bool) -> Program {
    prep_vp!(
        v8,
        1,
        1,
        [HEAD_DIM, 16, N_KV_HEADS],
        [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        [2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        [0, 0],
        validate_attn_prep_vp_nope,
    )
}

/// The sliding-window layers of a block: a row turns by the place the block's table (`draft_rows::Rows::table`) gives it.
pub(super) fn attn_prep_vp_rope_rows(v8: bool) -> Program {
    const Q: [u32; 3] = [HEAD_DIM, 16 * ROWS, N_KV_HEADS];
    const K: [u32; 3] = [HEAD_DIM, SWA_RING, N_KV_HEADS];
    const V: [u32; 2] = [2 * HEAD_DIM, SWA_RING];
    if v8 {
        prep_vp!(
            @one [Input(F32) => [64], Input(I32) => [BLOCK_TABLE]] [sidx::V_STORE], "mg_attn_prep_v8_tree_gaudi2.o", MG_ATTN_PREP_V8_TREE_PIN,
            Fp8_143, ROWS, 1, Q, K, V, [1, SWA_RING], crate::engine::direct_abi::Sig::validate
        )
    } else {
        prep_vp!(
            @one [Input(I32) => [BLOCK_TABLE]] [], "mg_attn_prep_vp_tree_gaudi2.o", MG_ATTN_PREP_VP_TREE_PIN,
            Bf16, ROWS, 1, Q, K, V, [1, SWA_RING], crate::engine::direct_abi::Sig::validate
        )
    }
}

pub(super) fn attn_prep_vp_nope_rows(v8: bool) -> Program {
    prep_vp!(
        v8,
        ROWS,
        1,
        [HEAD_DIM, 16 * ROWS, N_KV_HEADS],
        [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        [2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        [0, 0],
        validate_attn_prep_vp_nope,
    )
}

pub(super) fn pf_attn_prep_vp_rope(v8: bool) -> Program {
    prep_vp!(
        v8,
        PREFILL_ROWS,
        22,
        [HEAD_DIM, PF_SWA_M_ATTN, N_KV_HEADS, PF_SWA_SUBS as u32],
        [HEAD_DIM, SWA_RING, N_KV_HEADS],
        [2 * HEAD_DIM, SWA_RING],
        [1, SWA_RING],
        crate::engine::direct_abi::Sig::validate,
    )
}

pub(super) fn pf_attn_prep_vp_nope(v8: bool) -> Program {
    prep_vp!(
        v8,
        PREFILL_ROWS,
        22,
        [HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
        [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        [2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        [0, 0],
        validate_attn_prep_vp_nope,
    )
}

pub(super) fn attn_prep_rope_pages_t1() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [1, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, 1],
        Input(Bf16) => [2 * KV_DIM, 1],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 512, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn attn_prep_nope_pages_t1() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [1, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        Input(Bf16) => [Q_DIM, 1],
        Input(Bf16) => [2 * KV_DIM, 1],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 512, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS, MAX_V_CHUNKS],
    )
}

pub(super) fn attn_gate_f32_pages_t1() -> Program {
    signature!(
        "mg_attn_gate_f32_gaudi2.o",
        MG_ATTN_GATE_F32_PIN,
        space([32, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
        [1],
        Input(F32) => [HEAD_DIM, 128, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, 1],
        Output(Bf16) => [Q_DIM, 1],
    )
}

// ---------------------------------------------------------------------------
// 16-row block programs (speculative verify / chunked prefill).
// ---------------------------------------------------------------------------

pub(super) fn embed_rows() -> Program {
    signature!(
        "mg_embed_gaudi2.o",
        MG_EMBED_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS],
        Input(Bf16) => [HIDDEN, VOCAB_PAD],
        Input(I32) => [ROWS],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

pub(super) fn rmsnorm_rows() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 1],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

/// Plain (non-centered) RMSNorm rows: the DFlash2 drafter's Qwen3-style norms.
pub(super) fn rmsnorm_plain_rows() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 0],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

pub(super) fn post_norm_add_rows() -> Program {
    signature!(
        "mg_post_norm_add_gaudi2.o",
        MG_POST_NORM_ADD_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [POST_NORM_EPS_BITS],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(Bf16) => [HIDDEN],
        Input(Bf16) => [HIDDEN, ROWS],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

pub(super) fn attn_prep_rope_rows() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, ROWS],
        Input(Bf16) => [2 * KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 512, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn attn_prep_nope_rows() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        Input(Bf16) => [Q_DIM, ROWS],
        Input(Bf16) => [2 * KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 512, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS, MAX_V_CHUNKS],
    )
}

pub(super) fn softmax_sliding_rows() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([512, 1, 1, 1, 1], [ROW_BOX, 1, 1, 1, 1]),
        [ROWS, SLIDING_WINDOW, ATTN_SCALE_BITS, 0, SWA_RING],
        Input(F32) => [SWA_RING, 256, N_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, 256, N_KV_HEADS],
    )
}

pub(super) fn online_softmax_rows() -> Program {
    signature!(
        "mg_online_softmax_gaudi2.o",
        MG_ONLINE_SOFTMAX_PIN,
        space([512, 1, 1, 1, 1], [ROW_BOX, 1, 1, 1, 1]),
        [ROWS, ATTN_SCALE_BITS],
        Input(F32) => [KV_CHUNK, 256, N_KV_HEADS],
        Input(I32) => [1],
        Input(I32) => [64],
        Output(Bf16) => [PV_CHUNK, 256, N_KV_HEADS],
        Output(Bf16) => [PV_CHUNK, 256, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 256, N_KV_HEADS],
    )
}

pub(super) fn online_accum_first_rows() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([512, 1, 1, 1, 1], [ROW_BOX, 1, 1, 1, 1]),
        [256, 1],
        Input(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 256, N_KV_HEADS],
    )
}

pub(super) fn online_accum_merge_rows() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([512, 1, 1, 1, 1], [ROW_BOX, 1, 1, 1, 1]),
        [256, 0],
        Input(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, 256, N_KV_HEADS],
    )
}

pub(super) fn attn_gate_rows() -> Program {
    signature!(
        "mg_attn_gate_gaudi2.o",
        MG_ATTN_GATE_PIN,
        space([32, ROWS, 1, 1, 1], [32, 1, 1, 1, 1]),
        [ROWS],
        Input(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, ROWS],
        Output(Bf16) => [Q_DIM, ROWS],
    )
}

pub(super) fn swiglu_rows() -> Program {
    signature!(
        "mg_swiglu_bf16_gaudi2.o",
        MG_SWIGLU_PIN,
        space([INTER / 256, ROWS, 1, 1, 1], [INTER / 256, 1, 1, 1, 1]),
        [0],
        Input(Bf16) => [INTER, ROWS],
        Input(Bf16) => [INTER, ROWS],
        Output(Bf16) => [INTER, ROWS],
    )
}

/// The index space of [`head_cap_prog`]: 256 columns by one row a step, over (nearly) all cores.
const fn head_space(columns: u32, rows: u32) -> g2cf_exec::tpc::IndexSpace {
    let (steps, high) = (columns / 256, rows.div_ceil(8));
    space([steps, rows, 1, 1, 1], [steps.div_ceil(24 / rows.div_ceil(high)), high, 1, 1, 1])
}

/// The factor and the soft cap of `$rows` rows of logits in block `$j` of the vocabulary's columns ([`super::head_columns`]). The
/// input holds the block alone, as its product stores it. The output is declared whole, so a block's launch is ordered behind the
/// one of the block before; columns past the vocabulary become -1000. Factor and cap come with the launch: the target's own, or a
/// drafter's, which may cap nothing ([`super::spec::NO_SOFTCAP`]).
// TODO(rusty-bends-overhaul): the launches of all blocks write each column of the whole rows once, and mask exactly the
// columns from VOCAB on, for every finite positive factor and cap.
macro_rules! head_cap_prog {
    ($rows:expr, $j:expr) => {{
        use crate::engine::direct_abi::Sig;
        use g2cf_exec::packets::PacketError;
        const COLUMNS: u32 = super::head_columns($j);
        const SIG: Sig = Sig {
            ops: &[Input(Bf16), Output(Bf16)],
            dims: &[&[COLUMNS, $rows], &[VOCAB_PAD, $rows]],
            scalars: &[OUT_MULT_BITS, SOFTCAP_BITS, VOCAB as u32, $j * super::HEAD_BLOCK],
            space: head_space(COLUMNS, $rows),
        };
        Program {
            file: "mg_logit_softcap_gaudi2.o",
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: MG_LOGIT_SOFTCAP_PIN,
                operands: SIG.ops,
                scalar_words: SIG.scalars.len(),
                validate: |args, scalars, sp| {
                    let &[factor, cap, vocab, first] = scalars else { return Err(PacketError::Job) };
                    let fits = |bits: u32| f32::from_bits(bits).is_finite() && f32::from_bits(bits) > 0.0;
                    if !fits(factor) || !fits(cap) || [vocab, first] != SIG.scalars[2..] {
                        return Err(PacketError::Job);
                    }
                    SIG.validate(args, SIG.scalars, sp)
                },
            },
            sig: &SIG,
        }
    }};
}

/// [`head_cap_prog`] for every block, of one row and of a drafted block's rows.
pub(super) fn head_caps() -> [[Program; super::HEAD_BLOCKS]; 2] {
    macro_rules! blocks {
        ($rows:expr, $($j:expr)+) => { [$(head_cap_prog!($rows, $j)),+] };
    }
    [blocks!(1, 0 1 2 3 4 5 6), blocks!(ROWS, 0 1 2 3 4 5 6)]
}

pub(super) fn copy_rows() -> Program {
    signature!(
        "mg_copy_gaudi2.o",
        MG_COPY_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HIDDEN, ROWS],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

pub(super) fn copy_q_t1() -> Program {
    signature!(
        "mg_copy_gaudi2.o",
        MG_COPY_PIN,
        space([16, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HEAD_DIM, 16],
        Output(Bf16) => [HEAD_DIM, 16],
    )
}

pub(super) fn copy_q_rows() -> Program {
    signature!(
        "mg_copy_gaudi2.o",
        MG_COPY_PIN,
        space([16 * ROWS, 1, 1, 1, 1], [11, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HEAD_DIM, 16 * ROWS],
        Output(Bf16) => [HEAD_DIM, 16 * ROWS],
    )
}

// ---------------------------------------------------------------------------
// DFlash2 drafter programs (5-layer Qwen3-style draft model, 16-row blocks).
// ---------------------------------------------------------------------------

pub(super) fn dg_embed_rows() -> Program {
    signature!(
        "dg_embed_gaudi2.o",
        DG_EMBED_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HIDDEN, VOCAB_PAD],
        Input(I32) => [ROWS],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

pub(super) fn dg_attn_prep_rows() -> Program {
    signature!(
        "dg_attn_prep_gaudi2.o",
        DG_ATTN_PREP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, SWA_RING],
        Input(Bf16) => [DG_Q_DIM, ROWS],
        Input(Bf16) => [DG_KV_DIM, ROWS],
        Input(Bf16) => [DG_KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM],
        Input(Bf16) => [HEAD_DIM],
        Output(Bf16) => [HEAD_DIM, 64, DG_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
    )
}

pub(super) fn dg_ctx_prep_rows() -> Program {
    signature!(
        "dg_ctx_prep_gaudi2.o",
        DG_CTX_PREP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, SWA_RING],
        Input(Bf16) => [DG_KV_DIM, ROWS],
        Input(Bf16) => [DG_KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
    )
}

/// Bidirectional-block softmax over the drafter's SWA ring.
pub(super) fn dg_softmax_rows() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([512, 1, 1, 1, 1], [ROW_BOX, 1, 1, 1, 1]),
        [ROWS, SLIDING_WINDOW, ATTN_SCALE_BITS, 1, SWA_RING],
        Input(F32) => [SWA_RING, 64, DG_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, 64, DG_KV_HEADS],
    )
}

/// Exact power-of-two positive f32 scale bit pattern (zero mantissa, normal exponent),
/// matching the top-16-bit BF16 splat in the FP8 drafter producer kernels.
fn valid_fp8_pow2_scale(bits: u32) -> bool {
    let f = f32::from_bits(bits);
    f.is_normal() && f > 0.0 && (bits & 0x007f_ffff) == 0
}

// TODO(rusty-bends-overhaul): prove each FP8 drafter producer checks dense tensor shapes,
// fixed prefix scalars, and a finite positive power-of-two scale in its trailing scalar word.
pub(super) fn dg_rmsnorm_both_rows() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[Input(Bf16), Input(Bf16), Output(Bf16), Output(Fp8_143)],
        dims: &[&[HIDDEN, ROWS], &[HIDDEN], &[HIDDEN, ROWS], &[HIDDEN, ROWS]],
        scalars: &[RMS_EPS_BITS, 0, 1.0f32.to_bits()],
        space: space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
    };
    Program {
        file: "mg_rmsnorm_both_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: MG_RMSNORM_BOTH_PIN,
            operands: SIG.ops,
            scalar_words: 3,
            validate: |args, scalars, sp| {
                let &[eps, mode, cs] = scalars else {
                    return Err(g2cf_exec::packets::PacketError::Job);
                };
                if eps != RMS_EPS_BITS || mode != 0 || !valid_fp8_pow2_scale(cs) {
                    return Err(g2cf_exec::packets::PacketError::Job);
                }
                SIG.validate(args, SIG.scalars, sp)
            },
        },
        sig: &SIG,
    }
}

pub(super) fn dg_conv_in_fp8() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[Input(Bf16), Input(F32), Input(F32), Output(Fp8_143)],
        dims: &[&[HIDDEN, ROWS], &[DG_KP, ROWS], &[HIDDEN, 2], &[HIDDEN, ROWS]],
        scalars: &[ROWS, 0, DG_KP / 4, 1.0f32.to_bits()],
        space: space([HIDDEN / 256, 1, 1, 1, 1], [2, 1, 1, 1, 1]),
    };
    Program {
        file: "df_conv_fp8_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: DF_CONV_FP8_PIN,
            operands: SIG.ops,
            scalar_words: 4,
            validate: |args, scalars, sp| {
                let &[rows, foff, groups, cs] = scalars else {
                    return Err(g2cf_exec::packets::PacketError::Job);
                };
                if rows != ROWS || foff != 0 || groups != DG_KP / 4 || !valid_fp8_pow2_scale(cs) {
                    return Err(g2cf_exec::packets::PacketError::Job);
                }
                SIG.validate(args, SIG.scalars, sp)
            },
        },
        sig: &SIG,
    }
}

pub(super) fn dg_ungroup_fp8_rows() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[Input(Bf16), Output(Fp8_143)],
        dims: &[&[HEAD_DIM, 64, DG_KV_HEADS], &[DG_Q_DIM, ROWS]],
        scalars: &[ROWS, 1.0f32.to_bits()],
        space: space([16, ROWS, 1, 1, 1], [16, 1, 1, 1, 1]),
    };
    Program {
        file: "dg_ungroup_fp8_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: DG_UNGROUP_FP8_PIN,
            operands: SIG.ops,
            scalar_words: 2,
            validate: |args, scalars, sp| {
                let &[rows, cs] = scalars else {
                    return Err(g2cf_exec::packets::PacketError::Job);
                };
                if rows != ROWS || !valid_fp8_pow2_scale(cs) {
                    return Err(g2cf_exec::packets::PacketError::Job);
                }
                SIG.validate(args, SIG.scalars, sp)
            },
        },
        sig: &SIG,
    }
}

pub(super) fn dg_ungroup_rows() -> Program {
    signature!(
        "dg_ungroup_gaudi2.o",
        DG_UNGROUP_PIN,
        space([32, ROWS, 1, 1, 1], [32, 1, 1, 1, 1]),
        [ROWS],
        Input(Bf16) => [HEAD_DIM, 64, DG_KV_HEADS],
        Output(Bf16) => [DG_Q_DIM, ROWS],
    )
}

pub(super) fn dg_add_rows() -> Program {
    signature!(
        "dg_add_gaudi2.o",
        DG_ADD_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(Bf16) => [HIDDEN, ROWS],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

/// DFlash2 dynamic grouped conv, in-side coefficients (foff = 0).
pub(super) fn dg_conv_in() -> Program {
    signature!(
        "df_conv_gaudi2.o",
        DF_CONV_PIN,
        space([HIDDEN / 128, 1, 1, 1, 1], [4, 1, 1, 1, 1]),
        [ROWS, 0, DG_KP / 4],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(F32) => [DG_KP, ROWS],
        Input(F32) => [HIDDEN, 2],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

/// DFlash2 dynamic grouped conv, out-side coefficients (foff = DG_KP / 2).
pub(super) fn dg_conv_out() -> Program {
    signature!(
        "df_conv_gaudi2.o",
        DF_CONV_PIN,
        space([HIDDEN / 128, 1, 1, 1, 1], [4, 1, 1, 1, 1]),
        [ROWS, DG_KP / 2, DG_KP / 4],
        Input(Bf16) => [HIDDEN, ROWS],
        Input(F32) => [DG_KP, ROWS],
        Input(F32) => [HIDDEN, 2],
        Output(Bf16) => [HIDDEN, ROWS],
    )
}

/// BF16 -> F32 cast of the conv coefficients ([DG_KP * ROWS] flat elements).
pub(super) fn dg_cast_rows() -> Program {
    signature!(
        "direct_df_cast_gaudi2.o",
        DF_CAST_PIN,
        space([DG_KP * ROWS / 128, 1, 1, 1, 1], [16, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [DG_KP * ROWS],
        Output(F32) => [DG_KP * ROWS],
    )
}


// ---------------------------------------------------------------------------
// High-M prefill (PREFILL_ROWS = 256, 8 attention sub-blocks of PF_SUB = 32)
// programs.
// ---------------------------------------------------------------------------

pub(super) fn swa_stage() -> Program {
    signature!(
        "mg_swa_stage_gaudi2.o",
        MG_SWA_STAGE_PIN,
        space([160, 1, 1, 1, 1], [7, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

/// The best scores of each logits row, of a one-row step and of a block.
pub(super) fn row_lists() -> [Program; 2] {
    [direct_row_list::program::<VOCAB_PAD, 1>(), direct_row_list::program::<VOCAB_PAD, ROWS>()]
}

pub(super) fn pf_embed() -> Program {
    signature!(
        "mg_embed_gaudi2.o",
        MG_EMBED_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [RMS_EPS_BITS],
        Input(Bf16) => [HIDDEN, VOCAB_PAD],
        Input(I32) => [PREFILL_ROWS],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_rmsnorm() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 1],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_rmsnorm_plain() -> Program {
    signature!(
        "mg_rmsnorm_gaudi2.o",
        MG_RMSNORM_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [RMS_EPS_BITS, 0],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Input(Bf16) => [HIDDEN],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_post_norm_add() -> Program {
    signature!(
        "mg_post_norm_add_gaudi2.o",
        MG_POST_NORM_ADD_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [POST_NORM_EPS_BITS],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Input(Bf16) => [HIDDEN],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_attn_prep_rope() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [PREFILL_ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, PREFILL_ROWS],
        Input(Bf16) => [2 * KV_DIM, PREFILL_ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, PF_SWA_M_ATTN, N_KV_HEADS, PF_SWA_SUBS as u32],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn pf_attn_prep_nope() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [PREFILL_ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        Input(Bf16) => [Q_DIM, PREFILL_ROWS],
        Input(Bf16) => [2 * KV_DIM, PREFILL_ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS, MAX_V_CHUNKS],
    )
}

/// The end of an attention over `$t` rows of tokens, whose sums lie in `$units` entries of `$m` rows: every row's sums of values
/// over its sum of weights, gated and laid out as the input of the output projection. The bits are those of the merge of one page
/// and the gate, which a lane of a batch still launches. `$width`: channels of a row of sums, 256 where both KV heads share it (the
/// products of a window layer), 128 for the accumulated output of a full layer. `$box`: steps of 512 channels and rows a worker takes.
macro_rules! attn_out_prog {
    ($file:expr, $pin:expr, $el:ident, $t:expr, $m:expr, $units:expr, $box:expr, $width:expr, [$($op:expr => $dim:expr)?], [$($slot:expr),*]) => {
        signature!(
            $file,
            $pin,
            space([Q_DIM / 512, $t, 1, 1, 1], [$box[0], $box[1], 1, 1, 1]),
            [$width - HEAD_DIM $(, $slot)*],
            Input(F32) => [$width, $m, $units],
            Input(F32) => [64, 2, $m, $units],
            Input(Bf16) => [Q_DIM, $t],
            $($op => $dim,)?
            Output($el) => [Q_DIM, $t],
        )
    };
    ($t:expr, $m:expr, $units:expr, $box:expr, $width:expr) => {
        attn_out_prog!("mg_attn_out_gaudi2.o", MG_ATTN_OUT_PIN, Bf16, $t, $m, $units, $box, $width, [], [])
    };
    (fp8 $t:expr, $m:expr, $units:expr, $box:expr, $width:expr) => {
        attn_out_prog!(
            "mg_attn_out_fp8_gaudi2.o", MG_ATTN_OUT_FP8_PIN, Fp8_143, $t, $m, $units, $box, $width,
            [Input(F32) => [64]], [sidx::ATTN_GATE, sidx::AO]
        )
    };
}

/// [`attn_out_prog`] of a full layer and of a window layer, for a prompt tile, a block of [`ROWS`] and one row.
macro_rules! attn_out_progs {
    ($texts:expr, $dir:expr $(, $fp8:tt)?) => {{
        type Shape = [[u32; 2]; 3];
        const BOX: Shape = [[Q_DIM / 512, 22], [Q_DIM / 512, 1], [1, 1]];
        [
            [
                $texts.load(attn_out_prog!($($fp8)? PREFILL_ROWS, PF_M_ATTN, PF_UNITS, BOX[0], 128), $dir)?,
                $texts.load(attn_out_prog!($($fp8)? PREFILL_ROWS, PF_M_ATTN, PF_UNITS, BOX[0], 256), $dir)?,
            ],
            [
                $texts.load(attn_out_prog!($($fp8)? ROWS, BLOCK_Q_ROWS, N_KV_HEADS, BOX[1], 128), $dir)?,
                $texts.load(attn_out_prog!($($fp8)? ROWS, BLOCK_Q_ROWS, N_KV_HEADS, BOX[1], 256), $dir)?,
            ],
            [
                $texts.load(attn_out_prog!($($fp8)? 1, T1_Q_ROWS, N_KV_HEADS, BOX[2], 128), $dir)?,
                $texts.load(attn_out_prog!($($fp8)? 1, T1_Q_ROWS, N_KV_HEADS, BOX[2], 256), $dir)?,
            ],
        ]
    }};
}

/// `mg_post_norm_add` of a half layer's output and the norm the next half starts with, over `$t` rows in one launch with the bits of
/// both. `$slot`: the scale of the next half's FP8 input. `$box`: rows a worker takes.
macro_rules! resnorm_prog {
    ($file:expr, $pin:expr, $el:ident, $t:expr, $box:expr, [$($op:expr => $dim:expr)?], [$($slot:expr)?]) => {
        signature!(
            $file,
            $pin,
            space([$t, 1, 1, 1, 1], [$box, 1, 1, 1, 1]),
            [POST_NORM_EPS_BITS, RMS_EPS_BITS $(, $slot)?],
            Input(Bf16) => [HIDDEN, $t],
            Input(Bf16) => [HIDDEN],
            Input(Bf16) => [HIDDEN, $t],
            Input(Bf16) => [HIDDEN],
            $($op => $dim,)?
            Output(Bf16) => [HIDDEN, $t],
            Output($el) => [HIDDEN, $t],
        )
    };
    ($t:expr, $box:expr) => {
        resnorm_prog!("mg_resnorm_gaudi2.o", MG_RESNORM_PIN, Bf16, $t, $box, [], [])
    };
    (fp8 $t:expr, $box:expr, $slot:expr) => {
        resnorm_prog!("mg_resnorm_fp8_gaudi2.o", MG_RESNORM_FP8_PIN, Fp8_143, $t, $box, [Input(F32) => [64]], [$slot])
    };
}

/// The rows of a program: one of the forms a kernel is loaded in.
#[derive(Clone, Copy)]
pub(super) enum Rows {
    /// [`PREFILL_ROWS`] of a prompt.
    Tile,
    /// [`ROWS`] of a drafted step.
    Block,
    One,
}

/// The kernels that end a half layer, in each form of [`Rows`].
#[derive(Clone, Copy)]
pub(super) struct Ends {
    /// Of a full layer, and of a window layer.
    attn_out: [[Slot; 2]; 3],
    /// With the norm into the MLP, and with the one into the next layer's attention (BF16: one kernel for both).
    resnorm: [[Slot; 2]; 3],
}

impl Ends {
    pub(super) fn attn_out(&self, rows: Rows, window: bool) -> Slot {
        self.attn_out[rows as usize][usize::from(window)]
    }

    /// The kernels of a drafted step's rows that end a half layer with the next one's norm.
    pub(super) fn block_resnorm(&mut self) -> &mut [Slot; 2] {
        &mut self.resnorm[Rows::Block as usize]
    }

    /// `above`: with the norm into the attention of the layer above, else into the MLP.
    pub(super) fn resnorm(&self, rows: Rows, above: bool) -> Slot {
        self.resnorm[rows as usize][usize::from(above)]
    }
}

/// The activation of block `$j` of the MLP's columns of a prompt tile. Its output is declared whole, so a block's launch is
/// ordered behind the one of the block before.
macro_rules! pf_swiglu_prog {
    ($file:expr, $pin:expr, $el:ident, [$($op:expr => $dim:expr)?], [$($slot:expr),*], $j:expr) => {
        signature!(
            $file,
            $pin,
            space([PF_MLP_BLOCK / 256, PREFILL_ROWS, 1, 1, 1], [PF_MLP_BLOCK / 256, 22, 1, 1, 1]),
            [$($slot,)* $j * PF_MLP_BLOCK],
            Input(Bf16) => [PF_MLP_BLOCK, PREFILL_ROWS],
            Input(Bf16) => [PF_MLP_BLOCK, PREFILL_ROWS],
            $($op => $dim,)?
            Output($el) => [INTER, PREFILL_ROWS],
        )
    };
    ($j:expr) => {
        pf_swiglu_prog!("mg_swiglu_bf16_gaudi2.o", MG_SWIGLU_PIN, Bf16, [], [], $j)
    };
    (fp8 $j:expr) => {
        pf_swiglu_prog!("mg_swiglu_fp8_gaudi2.o", MG_SWIGLU_FP8_PIN, Fp8_143, [Input(F32) => [64]], [sidx::MLP_GATE, sidx::ACT], $j)
    };
}

/// Full-width (`INTER`) BF16 SwiGLU over a prompt tile (used by `--precision lbf16`, whose
/// `lbf16_tile_join` writes `mlp_gate` and `mlp_up` in row-major `[INTER, PREFILL_ROWS]`).
pub(super) fn pf_swiglu_whole() -> Program {
    signature!(
        "mg_swiglu_bf16_gaudi2.o",
        MG_SWIGLU_PIN,
        space([INTER / 256, PREFILL_ROWS, 1, 1, 1], [INTER / 256, 22, 1, 1, 1]),
        [0],
        Input(Bf16) => [INTER, PREFILL_ROWS],
        Input(Bf16) => [INTER, PREFILL_ROWS],
        Output(Bf16) => [INTER, PREFILL_ROWS],
    )
}

pub(super) fn pf_copy() -> Program {
    signature!(
        "mg_copy_gaudi2.o",
        MG_COPY_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_dg_add() -> Program {
    signature!(
        "dg_add_gaudi2.o",
        DG_ADD_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Input(Bf16) => [HIDDEN, PREFILL_ROWS],
        Output(Bf16) => [HIDDEN, PREFILL_ROWS],
    )
}

pub(super) fn pf_dg_ctx_prep() -> Program {
    signature!(
        "dg_ctx_prep_gaudi2.o",
        DG_CTX_PREP_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [PREFILL_ROWS, RMS_EPS_BITS, SWA_RING],
        Input(Bf16) => [DG_KV_DIM, PREFILL_ROWS],
        Input(Bf16) => [DG_KV_DIM, PREFILL_ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, DG_KV_HEADS],
    )
}

// ---------------------------------------------------------------------------
// FP8 dense projections (`--precision fp8`): FP8-143 producers for the MME A operands.
// Each reads the layer's static scale table (`[64] f32`, slots [`sidx`]).
// ---------------------------------------------------------------------------

macro_rules! rmsnorm_fp8_prog {
    ($t:expr, $grid:expr, $box_:expr, $sidx:expr) => {
        signature!(
            "mg_rmsnorm_fp8_gaudi2.o",
            MG_RMSNORM_FP8_PIN,
            space([$grid, 1, 1, 1, 1], [$box_, 1, 1, 1, 1]),
            [RMS_EPS_BITS, $sidx],
            Input(Bf16) => [HIDDEN, $t],
            Input(Bf16) => [HIDDEN],
            Input(F32) => [64],
            Output(Fp8_143) => [HIDDEN, $t],
        )
    };
}

macro_rules! attn_gate_fp8_prog {
    ($file:expr, $pin:expr, $ao:ident, $m:expr, $t:expr, $box0:expr, $box1:expr) => {
        signature!(
            $file,
            $pin,
            space([16, $t, 1, 1, 1], [$box0, $box1, 1, 1, 1]),
            [$t, sidx::ATTN_GATE, sidx::AO],
            Input($ao) => [HEAD_DIM, $m, N_KV_HEADS],
            Input(Bf16) => [Q_DIM, $t],
            Input(F32) => [64],
            Output(Fp8_143) => [Q_DIM, $t],
        )
    };
}

macro_rules! swiglu_fp8_prog {
    ($t:expr, $box0:expr, $box1:expr) => {
        signature!(
            "mg_swiglu_fp8_gaudi2.o",
            MG_SWIGLU_FP8_PIN,
            space([INTER / 256, $t, 1, 1, 1], [$box0, $box1, 1, 1, 1]),
            [sidx::MLP_GATE, sidx::ACT, 0],
            Input(Bf16) => [INTER, $t],
            Input(Bf16) => [INTER, $t],
            Input(F32) => [64],
            Output(Fp8_143) => [INTER, $t],
        )
    };
}

/// FP8 producer programs, loaded only for `--precision fp8`.
#[derive(Clone, Copy)]
pub(super) struct Fp8Slots {
    pub(super) norm_in: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate: Slot,
    pub(super) attn_gate_f32_pages: Slot,
    pub(super) swiglu: Slot,
    pub(super) norm_in_rows: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) pf_norm_in: Slot,
    pub(super) ends: Ends,
    /// Of each block of the MLP's columns.
    pub(super) pf_swiglu: [Slot; PF_MLP_BLOCKS],
    /// FP8 producers for the DFlash2 drafter (`o_proj`, MLP, and drafter-only `lm_head`).
    pub(super) dg_rmsnorm_both: Slot,
    pub(super) dg_conv_in: Slot,
    pub(super) dg_ungroup: Slot,
}

const AG8: &str = "mg_attn_gate_fp8_gaudi2.o";
const AG8_F32: &str = "mg_attn_gate_f32_fp8_gaudi2.o";

/// One-row FP8 gate over the F32 paged-attention output (`attn_gate_f32_pages`), for a batched lane.
pub(super) fn attn_gate_f32_fp8_t1() -> Program {
    attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, 16, 1, 1, 1)
}

impl Fp8Slots {
    pub(super) fn load_all(texts: &mut Texts, dir: &Path) -> Result<Self> {
        Ok(Self {
            norm_in: texts.load(rmsnorm_fp8_prog!(1, 1, 1, sidx::ATTN_IN), dir)?,
            attn_gate: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 16, 1, 1, 1), dir)?,
            attn_gate_f32_pages: texts.load(attn_gate_f32_fp8_t1(), dir)?,
            swiglu: texts.load(swiglu_fp8_prog!(1, 4, 1), dir)?,
            norm_in_rows: texts.load(rmsnorm_fp8_prog!(ROWS, ROWS, 1, sidx::ATTN_IN), dir)?,
            attn_gate_rows: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 256, ROWS, 16, 1), dir)?,
            swiglu_rows: texts.load(swiglu_fp8_prog!(ROWS, INTER / 256, 1), dir)?,
            pf_norm_in: texts.load(rmsnorm_fp8_prog!(PREFILL_ROWS, PREFILL_ROWS, 22, sidx::ATTN_IN), dir)?,
            ends: Ends {
                attn_out: attn_out_progs!(texts, dir, fp8),
                resnorm: [
                    [
                        texts.load(resnorm_prog!(fp8 PREFILL_ROWS, 22, sidx::MLP_IN), dir)?,
                        texts.load(resnorm_prog!(fp8 PREFILL_ROWS, 22, sidx::ATTN_IN), dir)?,
                    ],
                    [texts.load(resnorm_prog!(fp8 ROWS, 1, sidx::MLP_IN), dir)?, texts.load(resnorm_prog!(fp8 ROWS, 1, sidx::ATTN_IN), dir)?],
                    [texts.load(resnorm_prog!(fp8 1, 1, sidx::MLP_IN), dir)?, texts.load(resnorm_prog!(fp8 1, 1, sidx::ATTN_IN), dir)?],
                ],
            },
            pf_swiglu: [
                texts.load(pf_swiglu_prog!(fp8 0), dir)?,
                texts.load(pf_swiglu_prog!(fp8 1), dir)?,
                texts.load(pf_swiglu_prog!(fp8 2), dir)?,
            ],
            dg_rmsnorm_both: texts.load(dg_rmsnorm_both_rows(), dir)?,
            dg_conv_in: texts.load(dg_conv_in_fp8(), dir)?,
            dg_ungroup: texts.load(dg_ungroup_fp8_rows(), dir)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Slots {
    pub(super) embed: Slot,
    pub(super) rmsnorm_layer: Slot,
    pub(super) rmsnorm_final: Slot,
    pub(super) post_norm_add: Slot,
    pub(super) attn_prep_rope: Slot,
    pub(super) attn_prep_nope: Slot,
    pub(super) attn_prep_vp_rope_t1: Slot,
    pub(super) attn_prep_vp_nope_t1: Slot,
    pub(super) attn_prep_vp_rope_rows: Slot,
    pub(super) attn_prep_vp_nope_rows: Slot,
    pub(super) pf_attn_prep_vp_rope: Slot,
    pub(super) pf_attn_prep_vp_nope: Slot,
    #[allow(dead_code)]
    pub(super) attn_prep_rope_pages: Slot,
    #[allow(dead_code)]
    pub(super) attn_prep_nope_pages: Slot,
    #[allow(dead_code)]
    pub(super) softmax_sliding: Slot,
    #[allow(dead_code)]
    pub(super) kv_stage: Slot,
    #[allow(dead_code)]
    pub(super) online_softmax: Slot,
    #[allow(dead_code)]
    pub(super) online_accum_first: Slot,
    #[allow(dead_code)]
    pub(super) online_accum_merge: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate: Slot,
    pub(super) attn_gate_f32: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate_f32_pages: Slot,
    pub(super) swiglu: Slot,
    /// The cap of each block of the vocabulary: of one row, and of a drafted block (the drafter uses it too).
    pub(super) head_cap: [[Slot; super::HEAD_BLOCKS]; 2],
    // 16-row block programs.
    pub(super) embed_rows: Slot,
    pub(super) rmsnorm_rows: Slot,
    pub(super) post_norm_add_rows: Slot,
    #[allow(dead_code)]
    pub(super) attn_prep_rope_rows: Slot,
    #[allow(dead_code)]
    pub(super) attn_prep_nope_rows: Slot,
    #[allow(dead_code)]
    pub(super) softmax_sliding_rows: Slot,
    #[allow(dead_code)]
    pub(super) online_softmax_rows: Slot,
    #[allow(dead_code)]
    pub(super) online_accum_first_rows: Slot,
    #[allow(dead_code)]
    pub(super) online_accum_merge_rows: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) copy_rows: Slot,
    pub(super) copy_q_t1: Slot,
    pub(super) copy_q_rows: Slot,
    // DFlash2 drafter programs.
    pub(super) dg_embed: Slot,
    pub(super) rmsnorm_plain_rows: Slot,
    pub(super) dg_attn_prep: Slot,
    pub(super) dg_ctx_prep: Slot,
    pub(super) dg_softmax: Slot,
    pub(super) dg_ungroup: Slot,
    pub(super) dg_add: Slot,
    pub(super) dg_conv_in: Slot,
    pub(super) dg_conv_out: Slot,
    pub(super) dg_cast: Slot,
    // High-M prefill programs.
    #[allow(dead_code)]
    pub(super) swa_stage: Slot,
    pub(super) row_list: [Slot; 2],
    pub(super) pf_embed: Slot,
    pub(super) pf_rmsnorm: Slot,
    pub(super) pf_rmsnorm_plain: Slot,
    pub(super) pf_post_norm_add: Slot,
    #[allow(dead_code)]
    pub(super) pf_attn_prep_rope: Slot,
    #[allow(dead_code)]
    pub(super) pf_attn_prep_nope: Slot,
    /// Of a full layer, and of a window layer.
    pub(super) ends: Ends,
    /// Of each block of the MLP's columns.
    pub(super) pf_swiglu: [Slot; PF_MLP_BLOCKS],
    /// Whole-width `[INTER, PREFILL_ROWS]` BF16 SwiGLU (`--precision lbf16`).
    pub(super) pf_swiglu_whole: Slot,
    pub(super) pf_copy: Slot,
    pub(super) pf_dg_add: Slot,
    pub(super) pf_dg_ctx_prep: Slot,
    /// FP8 producer programs (`--precision fp8` only).
    pub(super) fp8: Option<Fp8Slots>,
}

impl Slots {
    /// `v8`: the paired V caches are FP8 ([`super::layout::ModelLayout::values8`]).
    pub(super) fn load_all(texts: &mut Texts, dir: &Path, v8: bool) -> Result<Self> {
        let mut head_cap = [[0; super::HEAD_BLOCKS]; 2];
        for (slot, program) in head_cap.iter_mut().flatten().zip(head_caps().into_iter().flatten()) {
            *slot = texts.load(program, dir)?;
        }
        Ok(Self {
            embed: texts.load(embed_t1(), dir)?,
            rmsnorm_layer: texts.load(rmsnorm_layer_t1(), dir)?,
            rmsnorm_final: texts.load(rmsnorm_final_t1(), dir)?,
            post_norm_add: texts.load(post_norm_add_t1(), dir)?,
            attn_prep_rope: texts.load(attn_prep_rope_t1(), dir)?,
            attn_prep_nope: texts.load(attn_prep_nope_t1(), dir)?,
            attn_prep_vp_rope_t1: texts.load(attn_prep_vp_rope_t1(v8), dir)?,
            attn_prep_vp_nope_t1: texts.load(attn_prep_vp_nope_t1(v8), dir)?,
            attn_prep_vp_rope_rows: texts.load(attn_prep_vp_rope_rows(v8), dir)?,
            attn_prep_vp_nope_rows: texts.load(attn_prep_vp_nope_rows(v8), dir)?,
            pf_attn_prep_vp_rope: texts.load(pf_attn_prep_vp_rope(v8), dir)?,
            pf_attn_prep_vp_nope: texts.load(pf_attn_prep_vp_nope(v8), dir)?,
            attn_prep_rope_pages: texts.load(attn_prep_rope_pages_t1(), dir)?,
            attn_prep_nope_pages: texts.load(attn_prep_nope_pages_t1(), dir)?,
            softmax_sliding: texts.load(softmax_sliding_t1(), dir)?,
            kv_stage: texts.load(kv_stage(), dir)?,
            online_softmax: texts.load(online_softmax_t1(), dir)?,
            online_accum_first: texts.load(online_accum_first_t1(), dir)?,
            online_accum_merge: texts.load(online_accum_merge_t1(), dir)?,
            attn_gate: texts.load(attn_gate_t1(), dir)?,
            attn_gate_f32: texts.load(attn_gate_f32_t1(), dir)?,
            attn_gate_f32_pages: texts.load(attn_gate_f32_pages_t1(), dir)?,
            swiglu: texts.load(swiglu_t1(), dir)?,
            head_cap,
            embed_rows: texts.load(embed_rows(), dir)?,
            rmsnorm_rows: texts.load(rmsnorm_rows(), dir)?,
            post_norm_add_rows: texts.load(post_norm_add_rows(), dir)?,
            attn_prep_rope_rows: texts.load(attn_prep_rope_rows(), dir)?,
            attn_prep_nope_rows: texts.load(attn_prep_nope_rows(), dir)?,
            softmax_sliding_rows: texts.load(softmax_sliding_rows(), dir)?,
            online_softmax_rows: texts.load(online_softmax_rows(), dir)?,
            online_accum_first_rows: texts.load(online_accum_first_rows(), dir)?,
            online_accum_merge_rows: texts.load(online_accum_merge_rows(), dir)?,
            attn_gate_rows: texts.load(attn_gate_rows(), dir)?,
            swiglu_rows: texts.load(swiglu_rows(), dir)?,
            copy_rows: texts.load(copy_rows(), dir)?,
            copy_q_t1: texts.load(copy_q_t1(), dir)?,
            copy_q_rows: texts.load(copy_q_rows(), dir)?,
            dg_embed: texts.load(dg_embed_rows(), dir)?,
            rmsnorm_plain_rows: texts.load(rmsnorm_plain_rows(), dir)?,
            dg_attn_prep: texts.load(dg_attn_prep_rows(), dir)?,
            dg_ctx_prep: texts.load(dg_ctx_prep_rows(), dir)?,
            dg_softmax: texts.load(dg_softmax_rows(), dir)?,
            dg_ungroup: texts.load(dg_ungroup_rows(), dir)?,
            dg_add: texts.load(dg_add_rows(), dir)?,
            dg_conv_in: texts.load(dg_conv_in(), dir)?,
            dg_conv_out: texts.load(dg_conv_out(), dir)?,
            dg_cast: texts.load(dg_cast_rows(), dir)?,
            swa_stage: texts.load(swa_stage(), dir)?,
            row_list: [texts.load(row_lists()[0], dir)?, texts.load(row_lists()[1], dir)?],
            pf_embed: texts.load(pf_embed(), dir)?,
            pf_rmsnorm: texts.load(pf_rmsnorm(), dir)?,
            pf_rmsnorm_plain: texts.load(pf_rmsnorm_plain(), dir)?,
            pf_post_norm_add: texts.load(pf_post_norm_add(), dir)?,
            pf_attn_prep_rope: texts.load(pf_attn_prep_rope(), dir)?,
            pf_attn_prep_nope: texts.load(pf_attn_prep_nope(), dir)?,
            ends: Ends {
                attn_out: attn_out_progs!(texts, dir),
                resnorm: [
                    [texts.load(resnorm_prog!(PREFILL_ROWS, 22), dir)?; 2],
                    [texts.load(resnorm_prog!(ROWS, 1), dir)?; 2],
                    [texts.load(resnorm_prog!(1, 1), dir)?; 2],
                ],
            },
            pf_swiglu: [
                texts.load(pf_swiglu_prog!(0), dir)?,
                texts.load(pf_swiglu_prog!(1), dir)?,
                texts.load(pf_swiglu_prog!(2), dir)?,
            ],
            pf_swiglu_whole: texts.load(pf_swiglu_whole(), dir)?,
            pf_copy: texts.load(pf_copy(), dir)?,
            pf_dg_add: texts.load(pf_dg_add(), dir)?,
            pf_dg_ctx_prep: texts.load(pf_dg_ctx_prep(), dir)?,
            fp8: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{super::abi::Texts, head_space, valid_fp8_pow2_scale, Fp8Slots, Slots, ROW_BOX};
    use crate::engine::muse_glimmer::direct::{head_columns, HEAD_BLOCK, HEAD_BLOCKS, ROWS, VOCAB, VOCAB_PAD};

    /// Every kernel of a load in either weight format has the pinned text, with the kernel files
    /// of `GAUDIUM_KERNELS` (skipped when they are not there: kernels are built on the SDK host).
    #[test]
    fn every_kernel_of_a_load_has_its_pinned_text() {
        let Some(dir) = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from) else {
            eprintln!("skipped: GAUDIUM_KERNELS names no kernel directory");
            return;
        };
        for values8 in [false, true] {
            Slots::load_all(&mut Texts::new(), &dir, values8).unwrap();
        }
        Fp8Slots::load_all(&mut Texts::new(), &dir).unwrap();
    }

    #[test]
    fn the_caps_of_the_head_blocks_cover_every_column_once_on_all_cores() {
        let mut end = 0;
        for j in 0..HEAD_BLOCKS {
            let columns = head_columns(j);
            assert!(columns > 0 && columns.is_multiple_of(512), "block {j}");
            end += columns;
            for rows in [1, ROWS] {
                let sp = head_space(columns, rows);
                assert_eq!((sp.grid[0] * 256, sp.grid[1]), (columns, rows));
                assert!((22..=24).contains(&crate::engine::direct_abi::worker_count(sp).unwrap()), "block {j} of {rows} rows");
            }
        }
        assert_eq!(end, VOCAB_PAD);
        // the padding lies in the last block, which alone is told to mask
        assert!(VOCAB as u32 > (HEAD_BLOCKS as u32 - 1) * HEAD_BLOCK);
    }

    #[test]
    fn a_512_row_attention_kernel_has_one_box_for_every_core() {
        assert_eq!(512u32.div_ceil(ROW_BOX), 24);
        assert!(ROW_BOX * 23 < 512 && 512 <= ROW_BOX * 24);
    }

    #[test]
    fn fp8_pow2_scale_accepts_normal_powers_of_two_only() {
        for exp in [-8, -2, 0, 2, 4, 8] {
            assert!(valid_fp8_pow2_scale(2.0f32.powi(exp).to_bits()));
        }
        assert!(!valid_fp8_pow2_scale(0.0f32.to_bits()));
        assert!(!valid_fp8_pow2_scale((-2.0f32).to_bits()));
        assert!(!valid_fp8_pow2_scale(3.0f32.to_bits()));
        assert!(!valid_fp8_pow2_scale(f32::INFINITY.to_bits()));
        assert!(!valid_fp8_pow2_scale(f32::NAN.to_bits()));
    }
}

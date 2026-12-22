//! SHA-384-pinned TPC-C kernel catalog for Muse Glimmer 1.5 30B Direct-SCAL.
use crate::engine::fp8_onescale::sidx;
use super::abi::{pin, signature, space, Program, Slot, Texts};
use super::{
    Result, ATTN_SCALE, DG_KP, DG_KV_DIM, DG_KV_HEADS, DG_Q_DIM, HEAD_DIM, HIDDEN, INTER, KV_CHUNK,
    KV_DIM, MAX_CHUNKS, MAX_CTX, MAX_V_CHUNKS, N_KV_HEADS, OUT_MULT, PF_M_ATTN, PF_SUB, PF_SUBS,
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
pub(super) const MG_RMSNORM_PIN: [u8; 48] = pin("4af8aed67800755089ca1314318c60efcd76d7145f376b47b95824a5e7e36aa0740feefd363a43547d6acc263c65aefe");
pub(super) const MG_POST_NORM_ADD_PIN: [u8; 48] = pin("da61e9a7e7c7454a28f7929b7c9b5a9ce6d7249623dae2b45962dedead165d52077fd143edfe1ceabbb322983e99ab68");
const MG_ATTN_PREP_PIN: [u8; 48] = pin("799f5a61330bf812fa91b418e191497c01ee0e8883966ef67e1b6611e5aaa046d188fe5ccc15018407ed79f7dbec110d");
/// Paired-KV variant (`-DVPAIR`): natural `k_cache`, sequential paired `v_cache [256, 4096, pages]`
/// (full) or `[256, SWA_RING]` (SWA) with zero `vp` interleaving.
pub(super) const MG_ATTN_PREP_VP_PIN: [u8; 48] = pin("48e708497c414a7b576d68b3bde11ed896242218b913f84f2d8b2460b1cab3ad1dc5b586bbf055d52fadcdf61edba067");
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
pub(super) const MG_ARGMAX_PIN: [u8; 48] = pin("21a3cf95ecc2ddb054f8704f789a8e5055b3d5829a54b933d81fc85a86455386ff1c4ef0e2ea55c786ad20b46a769d1d");
const MG_ATTN_GATE_PIN: [u8; 48] = pin("7cb10d340ffb48fd2609878ad92da6eddac115f8eea6ad475ceb3b28cdd812e2a35c90a160777ef7fa33d89b1fe90dee");
const MG_ATTN_GATE_F32_PIN: [u8; 48] = pin("7772aa34b229b1303ed17ae45b9be567213ca9ef7e0d400063ae2c8f15b36f275c8c92dec910034c13c418bbe8380aa4");
pub(super) const MG_SWIGLU_PIN: [u8; 48] = pin("b23792094283368d53bc34ff3304c972542677f35a07cce55685e656bf1252086f6781b5e5c31e867212dc03a7e22ed2");
pub(super) const MG_LOGIT_SOFTCAP_PIN: [u8; 48] = pin("439aa3f5930bda62ce2deaf5639e2a05638ff9642df5e5f09c21468fe0496a8cb0ce10d663df16a9b681d83626c04ee8");
const MG_COPY_PIN: [u8; 48] = pin("c89d29a6aff9331b8cf212c82d618f77f9e5fc96c54e01ca4e4bc72631d23721640572bcdd456980b587699f35bdffdb");
const DG_EMBED_PIN: [u8; 48] = pin("1e409221e8733036deb5be173367fc6fb948f678596b0282fe2b5b0fb0b228375427aaf66d811cec6b0c2fbf9ab223a2");
const DG_ATTN_PREP_PIN: [u8; 48] = pin("ab7e6d357a17d4ac3afdb08673fdbe88e6882f5938e7de13623e58a39e39a032c617618e8b530dbbad00536c514bbcac");
const DG_CTX_PREP_PIN: [u8; 48] = pin("5e0da60908fbe9877bed9da83c56695018cf50aff7334b0eaea67a09fa6530c1af074dde3a03c15a3a2ec18aafc101d2");
const DG_UNGROUP_PIN: [u8; 48] = pin("0ddbfa772cd81fe965390dddce18cc50a7cb0ca48c39cf9b819006826eb3a920ce50e087eb72fee2b5f3ac91830ec3e9");
const DG_ADD_PIN: [u8; 48] = pin("26840b4ede15629a6a4d4e06644fc142c0550167a5c3f99d6ab96b2c186eb290f2e1566f6bae0793e037a8a0e912eecc");
const DF_CONV_PIN: [u8; 48] = pin("ba586edf02547e9146d3e0b22e87361be18a1dda88ee61a8d8d974f9da98039ff6208e42ac7e7e96b1a5e383cf06930b");
const DF_CAST_PIN: [u8; 48] = pin("5540fba62054fd1f16cd7fb8cc03d27d6f343749d32861dbf925220a96903fa8b2a03fdb884beb786b6f47c099735e6f");

pub(super) const MG_RMSNORM_FP8_PIN: [u8; 48] = pin("cac6fbae2758533c41a9ebc7c1fda5ea746023e332e656a5c4c4a581ab44adea1672a4141e579cefbc2d1239d71fd8f5");
const MG_RMSNORM_BOTH_PIN: [u8; 48] = pin("42c3e82317993d4721b6fb2eeeebf08e99847e18dee1e7df7d8b73d245425dab4882145d5c9b454e7e0ccc46c531d387");
const DF_CONV_FP8_PIN: [u8; 48] = pin("5faa3a9d2e7a8f694dd1d5bc0333c1fea84152f59000ec52b4aca3acc76d907cc11b499cdd4f3b16a978c57b83004662");
const DG_UNGROUP_FP8_PIN: [u8; 48] = pin("bdd0d3c0df37a0825777e41767cbb9242a95df0282e06d786c928214a644a8bc367dfe394358a850f3770fbdbc1aa3fd");
const MG_ATTN_GATE_FP8_PIN: [u8; 48] = pin("590eef9f57ab602c6bb1ab1b460fe382072b57afdef99dbd62022ef89f2ae9a98d10c822842d6512c49dff0153548877");
const MG_ATTN_GATE_F32_FP8_PIN: [u8; 48] = pin("e6953ca8f16e77345a5d7b3d09d87de070aa4ed665906d4d29088e16f3df58f7bed08e31248d73fbe2693f778e8e3d53");
pub(super) const MG_SWIGLU_FP8_PIN: [u8; 48] = pin("b9ca755748ae0efcb10e7c7d7bf846ac619a2055c701ff287ccacd37b192aacf2ea9ebc74a9d676ffb7d2e99db90d963");
pub(super) const MG_ATTN_PREP_BATCH_PIN: [u8; 48] = pin("134458925aec34089a3dd1ed0d5df704c8a70654683f6590b51b2dfe72923c77b896886fb7b65807448aa21d9cac2fd6");
pub(super) const MG_SOFTMAX_BATCH_PIN: [u8; 48] = pin("54566043de35b9d99cedfea340da6c133026f3089155960842cf2f4769dc6f030d8db4cc4f6a2e7b13d67e9e9468631e");
pub(super) const MG_ATTN_GATE_BATCH_PIN: [u8; 48] = pin("b53bf3d35ad324d4b68cf65c68ab932e940b711b375b76b723e01d1ac851eeec1cae1d2f14bdb8ce6850043011f8e1db");
pub(super) const MG_ATTN_GATE_BATCH_FP8_PIN: [u8; 48] = pin("26ccc3fd6dd799bee4587f0add1186e4d09bfd44e520f6d48177deed1958986ed048abd4c2c5be0df0e6601c096d964c");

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
        space([INTER / 128, 1, 1, 1, 1], [13, 1, 1, 1, 1]),
        [],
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
    if args.len() != 8 || scalars != sig.scalars || *sp != sig.space {
        return Err(PacketError::Job);
    }
    for i in 0..6 {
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
    let kc = args[6].size[3];
    let vp = args[7].size[2];
    let k_dims = [HEAD_DIM, KV_CHUNK, N_KV_HEADS, kc];
    let v_dims = [2 * HEAD_DIM, 4096, vp];
    let k_bytes = u64::from(HEAD_DIM) * u64::from(KV_CHUNK) * u64::from(N_KV_HEADS) * u64::from(kc) * 2;
    let v_bytes = u64::from(2 * HEAD_DIM) * 4096u64 * u64::from(vp) * 2;
    if kc == 0
        || kc > MAX_CHUNKS
        || vp != kc * (KV_CHUNK / 4096)
        || !args[6].buffer.address().is_multiple_of(CACHE_LINE)
        || !args[7].buffer.address().is_multiple_of(CACHE_LINE)
        || args[6].buffer.bytes() != k_bytes
        || args[7].buffer.bytes() != v_bytes
        || args[6] != Tensor::dense(args[6].buffer, &k_dims)?
        || args[7] != Tensor::dense(args[7].buffer, &v_dims)?
    {
        return Err(PacketError::Job);
    }
    for i in 0..8 {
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

pub(super) fn attn_prep_vp_rope_t1() -> Program {
    signature!(
        "mg_attn_prep_vp_gaudi2.o",
        MG_ATTN_PREP_VP_PIN,
        space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [1, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, 1],
        Input(Bf16) => [2 * KV_DIM, 1],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 16, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [2 * HEAD_DIM, SWA_RING],
    )
}

pub(super) fn attn_prep_vp_nope_t1() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[
            Input(Bf16), Input(Bf16), Input(I32), Input(Bf16), Input(Bf16),
            Output(Bf16), Output(Bf16), Output(Bf16),
        ],
        dims: &[
            &[Q_DIM, 1],
            &[2 * KV_DIM, 1],
            &[1],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, 16, N_KV_HEADS],
            &[HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
            &[2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        ],
        scalars: &[1, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        space: space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
    };
    Program {
        file: "mg_attn_prep_vp_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: MG_ATTN_PREP_VP_PIN,
            operands: SIG.ops,
            scalar_words: 5,
            validate: |args, scalars, sp| validate_attn_prep_vp_nope(&SIG, args, scalars, sp),
        },
        sig: &SIG,
    }
}

pub(super) fn attn_prep_vp_rope_rows() -> Program {
    signature!(
        "mg_attn_prep_vp_gaudi2.o",
        MG_ATTN_PREP_VP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, ROWS],
        Input(Bf16) => [2 * KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 16 * ROWS, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [2 * HEAD_DIM, SWA_RING],
    )
}

pub(super) fn attn_prep_vp_nope_rows() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[
            Input(Bf16), Input(Bf16), Input(I32), Input(Bf16), Input(Bf16),
            Output(Bf16), Output(Bf16), Output(Bf16),
        ],
        dims: &[
            &[Q_DIM, ROWS],
            &[2 * KV_DIM, ROWS],
            &[1],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, 16 * ROWS, N_KV_HEADS],
            &[HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
            &[2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        ],
        scalars: &[ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        space: space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
    };
    Program {
        file: "mg_attn_prep_vp_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: MG_ATTN_PREP_VP_PIN,
            operands: SIG.ops,
            scalar_words: 5,
            validate: |args, scalars, sp| validate_attn_prep_vp_nope(&SIG, args, scalars, sp),
        },
        sig: &SIG,
    }
}

pub(super) fn pf_attn_prep_vp_rope() -> Program {
    signature!(
        "mg_attn_prep_vp_gaudi2.o",
        MG_ATTN_PREP_VP_PIN,
        space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
        [PREFILL_ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, PREFILL_ROWS],
        Input(Bf16) => [2 * KV_DIM, PREFILL_ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, PF_SWA_M_ATTN, N_KV_HEADS, PF_SWA_SUBS as u32],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [2 * HEAD_DIM, SWA_RING],
    )
}

pub(super) fn pf_attn_prep_vp_nope() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[
            Input(Bf16), Input(Bf16), Input(I32), Input(Bf16), Input(Bf16),
            Output(Bf16), Output(Bf16), Output(Bf16),
        ],
        dims: &[
            &[Q_DIM, PREFILL_ROWS],
            &[2 * KV_DIM, PREFILL_ROWS],
            &[1],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, MAX_CTX],
            &[HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
            &[HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
            &[2 * HEAD_DIM, 4096, MAX_CHUNKS * (KV_CHUNK / 4096)],
        ],
        scalars: &[PREFILL_ROWS, RMS_EPS_BITS, PF_SCORE_UNITS_BITS, 0, 0],
        space: space([PREFILL_ROWS, 1, 1, 1, 1], [22, 1, 1, 1, 1]),
    };
    Program {
        file: "mg_attn_prep_vp_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: MG_ATTN_PREP_VP_PIN,
            operands: SIG.ops,
            scalar_words: 5,
            validate: |args, scalars, sp| validate_attn_prep_vp_nope(&SIG, args, scalars, sp),
        },
        sig: &SIG,
    }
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

pub(super) fn logit_softcap_t1() -> Program {
    signature!(
        "mg_logit_softcap_gaudi2.o",
        MG_LOGIT_SOFTCAP_PIN,
        space([VOCAB_PAD / 256, 1, 1, 1, 1], [33, 1, 1, 1, 1]),
        [OUT_MULT_BITS, SOFTCAP_BITS, VOCAB as u32],
        Input(Bf16) => [VOCAB_PAD, 1],
        Output(Bf16) => [VOCAB_PAD, 1],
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

pub(super) fn attn_gate_f32_rows() -> Program {
    signature!(
        "mg_attn_gate_f32_gaudi2.o",
        MG_ATTN_GATE_F32_PIN,
        space([32, ROWS, 1, 1, 1], [32, 1, 1, 1, 1]),
        [ROWS],
        Input(F32) => [HEAD_DIM, 256, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, ROWS],
        Output(Bf16) => [Q_DIM, ROWS],
    )
}

pub(super) fn swiglu_rows() -> Program {
    signature!(
        "mg_swiglu_bf16_gaudi2.o",
        MG_SWIGLU_PIN,
        space([INTER / 128, ROWS, 1, 1, 1], [INTER / 128, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [INTER, ROWS],
        Input(Bf16) => [INTER, ROWS],
        Output(Bf16) => [INTER, ROWS],
    )
}

pub(super) fn logit_softcap_rows() -> Program {
    signature!(
        "mg_logit_softcap_gaudi2.o",
        MG_LOGIT_SOFTCAP_PIN,
        space([VOCAB_PAD / 256, ROWS, 1, 1, 1], [VOCAB_PAD / 256, 1, 1, 1, 1]),
        [OUT_MULT_BITS, SOFTCAP_BITS, VOCAB as u32],
        Input(Bf16) => [VOCAB_PAD, ROWS],
        Output(Bf16) => [VOCAB_PAD, ROWS],
    )
}

/// Drafter readout scaling & padding mask: reuses the exact pinned `mg_logit_softcap_gaudi2.o`
/// kernel, accepting any finite positive `(output_multiplier, final_logit_softcapping)` from
/// the drafter's `config.json` (1.0 and 65536.0 when absent, passing normal BF16 logits through
/// bit-identically while masking padded columns `>= VOCAB` to `-1000.0`).
// TODO(rusty-bends-overhaul): prove mg_logit_softcap touches only dense [VOCAB_PAD, ROWS]
// input/output views and masks columns >= VOCAB for every finite positive (mult, cap).
pub(super) fn dg_logit_softcap_rows() -> Program {
    const SIG: crate::engine::direct_abi::Sig = crate::engine::direct_abi::Sig {
        ops: &[Input(Bf16), Output(Bf16)],
        dims: &[&[VOCAB_PAD, ROWS], &[VOCAB_PAD, ROWS]],
        scalars: &[1.0f32.to_bits(), super::spec::NO_SOFTCAP.to_bits(), VOCAB as u32],
        space: space([VOCAB_PAD / 256, ROWS, 1, 1, 1], [VOCAB_PAD / 256, 1, 1, 1, 1]),
    };
    Program {
        file: "mg_logit_softcap_gaudi2.o",
        spec: g2cf_exec::tpc::KernelSpec {
            text_sha384: MG_LOGIT_SOFTCAP_PIN,
            operands: SIG.ops,
            scalar_words: 3,
            validate: |args, scalars, sp| {
                let &[mb, cb, v] = scalars else {
                    return Err(g2cf_exec::packets::PacketError::Job);
                };
                let (m, c) = (f32::from_bits(mb), f32::from_bits(cb));
                if !m.is_finite() || m <= 0.0 || !c.is_finite() || c <= 0.0 || v != VOCAB as u32 {
                    return Err(g2cf_exec::packets::PacketError::Job);
                }
                SIG.validate(args, SIG.scalars, sp)
            },
        },
        sig: &SIG,
    }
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
// and on-device argmax programs.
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

pub(super) fn argmax_rows() -> Program {
    signature!(
        "mg_argmax_gaudi2.o",
        MG_ARGMAX_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [VOCAB as u32],
        Input(Bf16) => [VOCAB_PAD, ROWS],
        Output(I32) => [1, ROWS],
    )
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

pub(super) fn pf_attn_gate_f32() -> Program {
    signature!(
        "mg_attn_gate_f32_gaudi2.o",
        MG_ATTN_GATE_F32_PIN,
        space([32, PF_SUB, 1, 1, 1], [32, 3, 1, 1, 1]),
        [PF_SUB],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, PF_SUB],
        Output(Bf16) => [Q_DIM, PF_SUB],
    )
}

pub(super) fn pf_swiglu() -> Program {
    signature!(
        "mg_swiglu_bf16_gaudi2.o",
        MG_SWIGLU_PIN,
        space([INTER / 128, PREFILL_ROWS, 1, 1, 1], [INTER / 128, 22, 1, 1, 1]),
        [],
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
            [sidx::MLP_GATE, sidx::ACT],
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
    pub(super) norm_mlp: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate: Slot,
    pub(super) attn_gate_f32_pages: Slot,
    pub(super) swiglu: Slot,
    pub(super) norm_in_rows: Slot,
    pub(super) norm_mlp_rows: Slot,
    #[allow(dead_code)]
    pub(super) attn_gate_rows: Slot,
    pub(super) attn_gate_f32_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) pf_norm_in: Slot,
    pub(super) pf_norm_mlp: Slot,
    pub(super) pf_attn_gate_f32: Slot,
    pub(super) pf_swiglu: Slot,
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
            norm_mlp: texts.load(rmsnorm_fp8_prog!(1, 1, 1, sidx::MLP_IN), dir)?,
            attn_gate: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 16, 1, 1, 1), dir)?,
            attn_gate_f32_pages: texts.load(attn_gate_f32_fp8_t1(), dir)?,
            swiglu: texts.load(swiglu_fp8_prog!(1, 4, 1), dir)?,
            norm_in_rows: texts.load(rmsnorm_fp8_prog!(ROWS, ROWS, 1, sidx::ATTN_IN), dir)?,
            norm_mlp_rows: texts.load(rmsnorm_fp8_prog!(ROWS, ROWS, 1, sidx::MLP_IN), dir)?,
            attn_gate_rows: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 256, ROWS, 16, 1), dir)?,
            attn_gate_f32_rows: texts.load(attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, 256, ROWS, 16, 1), dir)?,
            swiglu_rows: texts.load(swiglu_fp8_prog!(ROWS, INTER / 256, 1), dir)?,
            pf_norm_in: texts.load(rmsnorm_fp8_prog!(PREFILL_ROWS, PREFILL_ROWS, 22, sidx::ATTN_IN), dir)?,
            pf_norm_mlp: texts.load(rmsnorm_fp8_prog!(PREFILL_ROWS, PREFILL_ROWS, 22, sidx::MLP_IN), dir)?,
            pf_attn_gate_f32: texts.load(
                attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, PF_M_ATTN, PF_SUB, 16, 3),
                dir,
            )?,
            pf_swiglu: texts.load(swiglu_fp8_prog!(PREFILL_ROWS, INTER / 256, 22), dir)?,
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
    pub(super) logit_softcap: Slot,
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
    pub(super) attn_gate_f32_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) logit_softcap_rows: Slot,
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
    pub(super) dg_logit_softcap_rows: Slot,
    // High-M prefill + on-device argmax programs.
    #[allow(dead_code)]
    pub(super) swa_stage: Slot,
    pub(super) argmax_rows: Slot,
    pub(super) pf_embed: Slot,
    pub(super) pf_rmsnorm: Slot,
    pub(super) pf_rmsnorm_plain: Slot,
    pub(super) pf_post_norm_add: Slot,
    #[allow(dead_code)]
    pub(super) pf_attn_prep_rope: Slot,
    #[allow(dead_code)]
    pub(super) pf_attn_prep_nope: Slot,
    pub(super) pf_attn_gate_f32: Slot,
    pub(super) pf_swiglu: Slot,
    pub(super) pf_copy: Slot,
    pub(super) pf_dg_add: Slot,
    pub(super) pf_dg_ctx_prep: Slot,
    /// FP8 producer programs (`--precision fp8` only).
    pub(super) fp8: Option<Fp8Slots>,
}

impl Slots {
    pub(super) fn load_all(texts: &mut Texts, dir: &Path) -> Result<Self> {
        Ok(Self {
            embed: texts.load(embed_t1(), dir)?,
            rmsnorm_layer: texts.load(rmsnorm_layer_t1(), dir)?,
            rmsnorm_final: texts.load(rmsnorm_final_t1(), dir)?,
            post_norm_add: texts.load(post_norm_add_t1(), dir)?,
            attn_prep_rope: texts.load(attn_prep_rope_t1(), dir)?,
            attn_prep_nope: texts.load(attn_prep_nope_t1(), dir)?,
            attn_prep_vp_rope_t1: texts.load(attn_prep_vp_rope_t1(), dir)?,
            attn_prep_vp_nope_t1: texts.load(attn_prep_vp_nope_t1(), dir)?,
            attn_prep_vp_rope_rows: texts.load(attn_prep_vp_rope_rows(), dir)?,
            attn_prep_vp_nope_rows: texts.load(attn_prep_vp_nope_rows(), dir)?,
            pf_attn_prep_vp_rope: texts.load(pf_attn_prep_vp_rope(), dir)?,
            pf_attn_prep_vp_nope: texts.load(pf_attn_prep_vp_nope(), dir)?,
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
            logit_softcap: texts.load(logit_softcap_t1(), dir)?,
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
            attn_gate_f32_rows: texts.load(attn_gate_f32_rows(), dir)?,
            swiglu_rows: texts.load(swiglu_rows(), dir)?,
            logit_softcap_rows: texts.load(logit_softcap_rows(), dir)?,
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
            dg_logit_softcap_rows: texts.load(dg_logit_softcap_rows(), dir)?,
            swa_stage: texts.load(swa_stage(), dir)?,
            argmax_rows: texts.load(argmax_rows(), dir)?,
            pf_embed: texts.load(pf_embed(), dir)?,
            pf_rmsnorm: texts.load(pf_rmsnorm(), dir)?,
            pf_rmsnorm_plain: texts.load(pf_rmsnorm_plain(), dir)?,
            pf_post_norm_add: texts.load(pf_post_norm_add(), dir)?,
            pf_attn_prep_rope: texts.load(pf_attn_prep_rope(), dir)?,
            pf_attn_prep_nope: texts.load(pf_attn_prep_nope(), dir)?,
            pf_attn_gate_f32: texts.load(pf_attn_gate_f32(), dir)?,
            pf_swiglu: texts.load(pf_swiglu(), dir)?,
            pf_copy: texts.load(pf_copy(), dir)?,
            pf_dg_add: texts.load(pf_dg_add(), dir)?,
            pf_dg_ctx_prep: texts.load(pf_dg_ctx_prep(), dir)?,
            fp8: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{valid_fp8_pow2_scale, ROW_BOX};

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

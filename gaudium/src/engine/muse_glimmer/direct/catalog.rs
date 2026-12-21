//! SHA-384-pinned TPC-C kernel catalog for Muse Glimmer 1.5 30B Direct-SCAL.
use super::abi::{pin, signature, space, Program, Slot, Texts};
use super::{
    Result, ATTN_SCALE, DG_KP, DG_KV_DIM, DG_KV_HEADS, DG_Q_DIM, HEAD_DIM, HIDDEN, INTER, KV_CHUNK,
    KV_DIM, MAX_CHUNKS, MAX_CTX, MAX_V_CHUNKS, N_KV_HEADS, OUT_MULT, PF_M_ATTN, PF_SUB, PF_SUBS,
    PF_SWA_M_ATTN, PF_SWA_SUB, PF_SWA_SUBS,
    POST_NORM_EPS, PREFILL_ROWS, PV_CHUNK, QK_SCALE, Q_DIM, RMS_EPS, ROWS, SLIDING_WINDOW, SOFTCAP,
    SWA_RING, VOCAB, VOCAB_PAD,
};
use g2cf_exec::tpc::{
    Element::{Bf16, Fp8_143, F32, I32},
    Operand::{Input, Output},
};
use std::path::Path;

const MG_EMBED_PIN: [u8; 48] = pin("e4708abc0ffcf1410207f57e1d92391dc0313e3158a8d466760cc95b06885b32656db361f98870d23e35cafdc4ce8de9");
const MG_RMSNORM_PIN: [u8; 48] = pin("bbcb3a0101a4f246695fd3a0cd4e77dd7e8fe7a17bb9ca56dd41f2b78428225d4d1fd452f629078cb519940ba697335c");
const MG_POST_NORM_ADD_PIN: [u8; 48] = pin("f98ab843dd2f0bb2e47003bd4bb58d38153e08b33539b71e3489f4460da53407db2b04f828e5218097b0d8075b2cf35e");
const MG_ATTN_PREP_PIN: [u8; 48] = pin("799f5a61330bf812fa91b418e191497c01ee0e8883966ef67e1b6611e5aaa046d188fe5ccc15018407ed79f7dbec110d");
const MG_SOFTMAX_PIN: [u8; 48] = pin("e7d3252acec6e50918e69cc6a860da88434968359e5f4373a2e8d5b141b114c9173565241fa4e56d9693bee675c47c61");
const MG_ONLINE_SOFTMAX_PIN: [u8; 48] = pin("fe56d7ad27968319da121f78495a077c3995a7fd3253caaa02fa59374a2f4dc1fde5c9dcb39192240a895676d667994e");
const MG_ONLINE_SOFTMAX_4K_PIN: [u8; 48] = pin(
    "bda484e6b2d1876b0d329bfd2310b69efa98a9c7a23a05efb73328a60119cea04b43dc9f2008ebffcb31c8765cdbd735",
);
const MG_ONLINE_ACCUM_4K_PIN: [u8; 48] = pin(
    "19342cc8598f4c06349349e8757fe846ac6c689df1e5d0c2f8dcfe297f4b96de2766667a3ad4cf29860ac72d78764c48",
);
const MG_ONLINE_ACCUM_PIN: [u8; 48] = pin("2ee89534a041ef14c2923ce5aef3d3ed7d56c086023d9a87a85178d3e83c8fb8357d10eaa5ec95a873b39bd0be0ac42f");
const MG_KV_STAGE_PIN: [u8; 48] = pin("c31dfb30586e4663d36ff8529f09e04e79aa7afd1fa2dc8b7dc9b5ddeb277bf3b89f6a166f5338871339389e2d91cd7a");
const MG_SWA_STAGE_PIN: [u8; 48] = pin("265db31902113f90e77c89f6833437abddd19be99b87039ff1e284962ac3e345dcff2352c17535deab6adbaf0184f3d7");
const MG_SHORT_STAGE_PIN: [u8; 48] = pin("265db31902113f90e77c89f6833437abddd19be99b87039ff1e284962ac3e345dcff2352c17535deab6adbaf0184f3d7");
const MG_ARGMAX_PIN: [u8; 48] = pin("21a3cf95ecc2ddb054f8704f789a8e5055b3d5829a54b933d81fc85a86455386ff1c4ef0e2ea55c786ad20b46a769d1d");
const MG_ATTN_GATE_PIN: [u8; 48] = pin("5c5342ebce8dbf5b71f2b945f32f6cc5c52a2398830fbe874608e2651fa8bc6df887b68dd80415af56ae903525754329");
const MG_ATTN_GATE_F32_PIN: [u8; 48] = pin("aa4853c8999ce4a955be6e7d2d9f8aa18c5bd4dc5855571b01977e2837d5f853da9ee8f21a932bd0bd7864f1dc539a0b");
const MG_SWIGLU_PIN: [u8; 48] = pin("ad7c615445275c6c775066b7ca8e4be1b9fe5ee7162912b832c47f85ef9b3d3b56b00ff3aa353432e26c55eb03e3fd80");
const MG_LOGIT_SOFTCAP_PIN: [u8; 48] = pin("7ea69c51749a76a545643c2de7d754ef9ae0e012fa28d812434c04d5139d3243a03467ee0b482fb03838b27ee82732be");
const MG_COPY_PIN: [u8; 48] = pin("c89d29a6aff9331b8cf212c82d618f77f9e5fc96c54e01ca4e4bc72631d23721640572bcdd456980b587699f35bdffdb");
const DG_EMBED_PIN: [u8; 48] = pin("1e409221e8733036deb5be173367fc6fb948f678596b0282fe2b5b0fb0b228375427aaf66d811cec6b0c2fbf9ab223a2");
const DG_ATTN_PREP_PIN: [u8; 48] = pin("ab7e6d357a17d4ac3afdb08673fdbe88e6882f5938e7de13623e58a39e39a032c617618e8b530dbbad00536c514bbcac");
const DG_CTX_PREP_PIN: [u8; 48] = pin("5e0da60908fbe9877bed9da83c56695018cf50aff7334b0eaea67a09fa6530c1af074dde3a03c15a3a2ec18aafc101d2");
const DG_UNGROUP_PIN: [u8; 48] = pin("0ddbfa772cd81fe965390dddce18cc50a7cb0ca48c39cf9b819006826eb3a920ce50e087eb72fee2b5f3ac91830ec3e9");
const DG_ADD_PIN: [u8; 48] = pin("26840b4ede15629a6a4d4e06644fc142c0550167a5c3f99d6ab96b2c186eb290f2e1566f6bae0793e037a8a0e912eecc");
const DF_CONV_PIN: [u8; 48] = pin("ba586edf02547e9146d3e0b22e87361be18a1dda88ee61a8d8d974f9da98039ff6208e42ac7e7e96b1a5e383cf06930b");
const DF_CAST_PIN: [u8; 48] = pin("5540fba62054fd1f16cd7fb8cc03d27d6f343749d32861dbf925220a96903fa8b2a03fdb884beb786b6f47c099735e6f");

const MG_RMSNORM_FP8_PIN: [u8; 48] = pin("3b9e3e876aa66fb3f6fab17b5eeba0994c87e30fc29ed6a3d45e883e48d1e28c81c92bf7aa4138ab51f45a9c01ec21f2");
const MG_ATTN_GATE_FP8_PIN: [u8; 48] = pin("4acd7d59ad15335e227c0e3d4634c9046f7933f48c4f8a467914b2cff22e4da152a5765d49557de757dd9f7d6b0c13fd");
const MG_ATTN_GATE_F32_FP8_PIN: [u8; 48] = pin("8d441f24cbbb0ab3d415d0a1f85762a3f6d5a19334e0380b375079f29a7c38755a7bb9bd8b5699e156671aeef67724b4");
const MG_SWIGLU_FP8_PIN: [u8; 48] = pin("1028d7836784ee416d3d3420fd6850c6796bf469260cad7eb47ab2d858ad5262c8b2bb24f883205006ccfce824f6389f");

const RMS_EPS_BITS: u32 = RMS_EPS.to_bits();
const POST_NORM_EPS_BITS: u32 = POST_NORM_EPS.to_bits();
const QK_SCALE_BITS: u32 = QK_SCALE.to_bits();
const ATTN_SCALE_BITS: u32 = ATTN_SCALE.to_bits();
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

pub(super) fn logit_softcap_t1() -> Program {
    signature!(
        "mg_logit_softcap_gaudi2.o",
        MG_LOGIT_SOFTCAP_PIN,
        space([VOCAB_PAD / 256, 1, 1, 1, 1], [33, 1, 1, 1, 1]),
        [OUT_MULT_BITS, SOFTCAP_BITS],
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
        [ROWS, RMS_EPS_BITS, QK_SCALE_BITS, 1, SWA_RING],
        Input(Bf16) => [Q_DIM, ROWS],
        Input(Bf16) => [2 * KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn attn_prep_nope_rows() -> Program {
    signature!(
        "mg_attn_prep_gaudi2.o",
        MG_ATTN_PREP_PIN,
        space([ROWS, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
        [ROWS, RMS_EPS_BITS, QK_SCALE_BITS, 0, 0],
        Input(Bf16) => [Q_DIM, ROWS],
        Input(Bf16) => [2 * KV_DIM, ROWS],
        Input(I32) => [1],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Input(Bf16) => [HEAD_DIM, MAX_CTX],
        Output(Bf16) => [HEAD_DIM, 256, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS, MAX_CHUNKS],
        Output(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS, MAX_V_CHUNKS],
    )
}

pub(super) fn softmax_sliding_rows() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([512, 1, 1, 1, 1], [32, 1, 1, 1, 1]),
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
        space([512, 1, 1, 1, 1], [32, 1, 1, 1, 1]),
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
        space([512, 1, 1, 1, 1], [32, 1, 1, 1, 1]),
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
        space([512, 1, 1, 1, 1], [32, 1, 1, 1, 1]),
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
        [OUT_MULT_BITS, SOFTCAP_BITS],
        Input(Bf16) => [VOCAB_PAD, ROWS],
        Output(Bf16) => [VOCAB_PAD, ROWS],
    )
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
        space([512, 1, 1, 1, 1], [32, 1, 1, 1, 1]),
        [ROWS, SLIDING_WINDOW, ATTN_SCALE_BITS, 1, SWA_RING],
        Input(F32) => [SWA_RING, 64, DG_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, 64, DG_KV_HEADS],
    )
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
        [PREFILL_ROWS, RMS_EPS_BITS, QK_SCALE_BITS, 1, SWA_RING],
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
        [PREFILL_ROWS, RMS_EPS_BITS, QK_SCALE_BITS, 0, 0],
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

pub(super) fn pf_softmax_sliding() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([2 * PF_SWA_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_SWA_SUB, SLIDING_WINDOW, ATTN_SCALE_BITS, 0, SWA_RING],
        Input(F32) => [SWA_RING, PF_SWA_M_ATTN, N_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, PF_SWA_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn short_stage() -> Program {
    signature!(
        "mg_short_stage_gaudi2.o",
        MG_SHORT_STAGE_PIN,
        space([160, 1, 1, 1, 1], [7, 1, 1, 1, 1]),
        [],
        Input(Bf16) => [HEAD_DIM, KV_CHUNK, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, PV_CHUNK, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
        Output(Bf16) => [HEAD_DIM, SWA_RING, N_KV_HEADS],
    )
}

pub(super) fn pf_softmax_short_full() -> Program {
    signature!(
        "mg_softmax_gaudi2.o",
        MG_SOFTMAX_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_SUB, 0, ATTN_SCALE_BITS, 0, 0],
        Input(F32) => [SWA_RING, PF_M_ATTN, N_KV_HEADS],
        Input(I32) => [1],
        Output(Bf16) => [SWA_RING, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_swa_attn_gate() -> Program {
    signature!(
        "mg_attn_gate_gaudi2.o",
        MG_ATTN_GATE_PIN,
        space([32, PF_SWA_SUB, 1, 1, 1], [32, 3, 1, 1, 1]),
        [PF_SWA_SUB],
        Input(Bf16) => [HEAD_DIM, PF_SWA_M_ATTN, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, PF_SWA_SUB],
        Output(Bf16) => [Q_DIM, PF_SWA_SUB],
    )
}

macro_rules! pf_online_softmax_4k_prog {
    ($off:expr) => {
        signature!(
            "mg_online_softmax_4k_gaudi2.o",
            MG_ONLINE_SOFTMAX_4K_PIN,
            space([PF_M_ATTN, 1, 1, 1, 1], [43, 1, 1, 1, 1]),
            [PF_SUB, ATTN_SCALE_BITS, $off],
            Input(Bf16) => [4096, PF_M_ATTN],
            Input(I32) => [1],
            Input(I32) => [64],
            Output(Bf16) => [4096, PF_M_ATTN],
            Output(F32) => [HEAD_DIM, PF_M_ATTN],
        )
    };
}

pub(super) fn pf_online_accum_4k_first() -> Program {
    signature!(
        "mg_online_accum_4k_gaudi2.o",
        MG_ONLINE_ACCUM_4K_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_M_ATTN, 1],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_online_accum_4k_merge() -> Program {
    signature!(
        "mg_online_accum_4k_gaudi2.o",
        MG_ONLINE_ACCUM_4K_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_M_ATTN, 0],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_online_softmax() -> Program {
    signature!(
        "mg_online_softmax_gaudi2.o",
        MG_ONLINE_SOFTMAX_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_SUB, ATTN_SCALE_BITS],
        Input(F32) => [KV_CHUNK, PF_M_ATTN, N_KV_HEADS],
        Input(I32) => [1],
        Input(I32) => [64],
        Output(Bf16) => [PV_CHUNK, PF_M_ATTN, N_KV_HEADS],
        Output(Bf16) => [PV_CHUNK, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_online_accum_first() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_M_ATTN, 1],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_online_accum_merge() -> Program {
    signature!(
        "mg_online_accum_gaudi2.o",
        MG_ONLINE_ACCUM_PIN,
        space([2 * PF_M_ATTN, 1, 1, 1, 1], [86, 1, 1, 1, 1]),
        [PF_M_ATTN, 0],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Output(F32) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
    )
}

pub(super) fn pf_attn_gate() -> Program {
    signature!(
        "mg_attn_gate_gaudi2.o",
        MG_ATTN_GATE_PIN,
        space([32, PF_SUB, 1, 1, 1], [32, 3, 1, 1, 1]),
        [PF_SUB],
        Input(Bf16) => [HEAD_DIM, PF_M_ATTN, N_KV_HEADS],
        Input(Bf16) => [Q_DIM, PF_SUB],
        Output(Bf16) => [Q_DIM, PF_SUB],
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
// Each reads the layer's static scale table (`[64] f32`, see `fp8_scales`).
// ---------------------------------------------------------------------------

/// Scale-table slots of one layer (`LayerSpans::scale`, `[64] f32`).
pub(super) mod sidx {
    /// Cast scale of the attention input (`2^k`, attention-input norm output).
    pub(in super::super) const ATTN_IN: u32 = 0;
    /// Rescale of the attention gate projection before the sigmoid.
    pub(in super::super) const ATTN_GATE: u32 = 1;
    /// Cast scale of the gated attention output (`o_proj` input), over the V factor.
    pub(in super::super) const AO: u32 = 2;
    /// Cast scale of the MLP input (pre-feed-forward norm output).
    pub(in super::super) const MLP_IN: u32 = 3;
    /// Rescale of the MLP gate projection before silu.
    pub(in super::super) const MLP_GATE: u32 = 4;
    /// Cast scale of the SwiGLU output (`down_proj` input), over the up factor.
    pub(in super::super) const ACT: u32 = 5;
}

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
    pub(super) attn_gate: Slot,
    pub(super) attn_gate_f32: Slot,
    pub(super) swiglu: Slot,
    pub(super) norm_in_rows: Slot,
    pub(super) norm_mlp_rows: Slot,
    pub(super) attn_gate_rows: Slot,
    pub(super) attn_gate_f32_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) pf_norm_in: Slot,
    pub(super) pf_norm_mlp: Slot,
    pub(super) pf_swa_attn_gate: Slot,
    pub(super) pf_attn_gate: Slot,
    pub(super) pf_attn_gate_f32: Slot,
    pub(super) pf_swiglu: Slot,
}

const AG8: &str = "mg_attn_gate_fp8_gaudi2.o";
const AG8_F32: &str = "mg_attn_gate_f32_fp8_gaudi2.o";

impl Fp8Slots {
    pub(super) fn load_all(texts: &mut Texts, dir: &Path) -> Result<Self> {
        Ok(Self {
            norm_in: texts.load(rmsnorm_fp8_prog!(1, 1, 1, sidx::ATTN_IN), dir)?,
            norm_mlp: texts.load(rmsnorm_fp8_prog!(1, 1, 1, sidx::MLP_IN), dir)?,
            attn_gate: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 16, 1, 1, 1), dir)?,
            attn_gate_f32: texts.load(attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, 16, 1, 1, 1), dir)?,
            swiglu: texts.load(swiglu_fp8_prog!(1, 4, 1), dir)?,
            norm_in_rows: texts.load(rmsnorm_fp8_prog!(ROWS, ROWS, 1, sidx::ATTN_IN), dir)?,
            norm_mlp_rows: texts.load(rmsnorm_fp8_prog!(ROWS, ROWS, 1, sidx::MLP_IN), dir)?,
            attn_gate_rows: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, 256, ROWS, 16, 1), dir)?,
            attn_gate_f32_rows: texts.load(attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, 256, ROWS, 16, 1), dir)?,
            swiglu_rows: texts.load(swiglu_fp8_prog!(ROWS, INTER / 256, 1), dir)?,
            pf_norm_in: texts.load(rmsnorm_fp8_prog!(PREFILL_ROWS, PREFILL_ROWS, 22, sidx::ATTN_IN), dir)?,
            pf_norm_mlp: texts.load(rmsnorm_fp8_prog!(PREFILL_ROWS, PREFILL_ROWS, 22, sidx::MLP_IN), dir)?,
            pf_swa_attn_gate: texts.load(
                attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, PF_SWA_M_ATTN, PF_SWA_SUB, 16, 3),
                dir,
            )?,
            pf_attn_gate: texts.load(attn_gate_fp8_prog!(AG8, MG_ATTN_GATE_FP8_PIN, Bf16, PF_M_ATTN, PF_SUB, 16, 3), dir)?,
            pf_attn_gate_f32: texts.load(
                attn_gate_fp8_prog!(AG8_F32, MG_ATTN_GATE_F32_FP8_PIN, F32, PF_M_ATTN, PF_SUB, 16, 3),
                dir,
            )?,
            pf_swiglu: texts.load(swiglu_fp8_prog!(PREFILL_ROWS, INTER / 256, 22), dir)?,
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
    pub(super) softmax_sliding: Slot,
    pub(super) kv_stage: Slot,
    pub(super) online_softmax: Slot,
    pub(super) online_accum_first: Slot,
    pub(super) online_accum_merge: Slot,
    pub(super) attn_gate: Slot,
    pub(super) attn_gate_f32: Slot,
    pub(super) swiglu: Slot,
    pub(super) logit_softcap: Slot,
    // 16-row block programs.
    pub(super) embed_rows: Slot,
    pub(super) rmsnorm_rows: Slot,
    pub(super) post_norm_add_rows: Slot,
    pub(super) attn_prep_rope_rows: Slot,
    pub(super) attn_prep_nope_rows: Slot,
    pub(super) softmax_sliding_rows: Slot,
    pub(super) online_softmax_rows: Slot,
    pub(super) online_accum_first_rows: Slot,
    pub(super) online_accum_merge_rows: Slot,
    pub(super) attn_gate_rows: Slot,
    pub(super) attn_gate_f32_rows: Slot,
    pub(super) swiglu_rows: Slot,
    pub(super) logit_softcap_rows: Slot,
    pub(super) copy_rows: Slot,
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
    // High-M prefill + on-device argmax programs.
    #[allow(dead_code)]
    pub(super) swa_stage: Slot,
    pub(super) short_stage: Slot,
    pub(super) pf_softmax_short_full: Slot,
    pub(super) pf_swa_attn_gate: Slot,
    pub(super) argmax_rows: Slot,
    pub(super) pf_embed: Slot,
    pub(super) pf_rmsnorm: Slot,
    pub(super) pf_rmsnorm_plain: Slot,
    pub(super) pf_post_norm_add: Slot,
    pub(super) pf_attn_prep_rope: Slot,
    pub(super) pf_attn_prep_nope: Slot,
    pub(super) pf_softmax_sliding: Slot,
    #[allow(dead_code)]
    pub(super) pf_online_softmax: Slot,
    pub(super) pf_online_softmax_4k: [Slot; 4],
    pub(super) pf_online_accum_4k_first: Slot,
    pub(super) pf_online_accum_4k_merge: Slot,
    #[allow(dead_code)]
    pub(super) pf_online_accum_first: Slot,
    #[allow(dead_code)]
    pub(super) pf_online_accum_merge: Slot,
    pub(super) pf_attn_gate: Slot,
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
            softmax_sliding: texts.load(softmax_sliding_t1(), dir)?,
            kv_stage: texts.load(kv_stage(), dir)?,
            online_softmax: texts.load(online_softmax_t1(), dir)?,
            online_accum_first: texts.load(online_accum_first_t1(), dir)?,
            online_accum_merge: texts.load(online_accum_merge_t1(), dir)?,
            attn_gate: texts.load(attn_gate_t1(), dir)?,
            attn_gate_f32: texts.load(attn_gate_f32_t1(), dir)?,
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
            short_stage: texts.load(short_stage(), dir)?,
            pf_softmax_short_full: texts.load(pf_softmax_short_full(), dir)?,
            pf_swa_attn_gate: texts.load(pf_swa_attn_gate(), dir)?,
            argmax_rows: texts.load(argmax_rows(), dir)?,
            pf_embed: texts.load(pf_embed(), dir)?,
            pf_rmsnorm: texts.load(pf_rmsnorm(), dir)?,
            pf_rmsnorm_plain: texts.load(pf_rmsnorm_plain(), dir)?,
            pf_post_norm_add: texts.load(pf_post_norm_add(), dir)?,
            pf_attn_prep_rope: texts.load(pf_attn_prep_rope(), dir)?,
            pf_attn_prep_nope: texts.load(pf_attn_prep_nope(), dir)?,
            pf_softmax_sliding: texts.load(pf_softmax_sliding(), dir)?,
            pf_online_softmax: texts.load(pf_online_softmax(), dir)?,
            pf_online_softmax_4k: [
                texts.load(pf_online_softmax_4k_prog!(0), dir)?,
                texts.load(pf_online_softmax_4k_prog!(4096), dir)?,
                texts.load(pf_online_softmax_4k_prog!(8192), dir)?,
                texts.load(pf_online_softmax_4k_prog!(12288), dir)?,
            ],
            pf_online_accum_4k_first: texts.load(pf_online_accum_4k_first(), dir)?,
            pf_online_accum_4k_merge: texts.load(pf_online_accum_4k_merge(), dir)?,
            pf_online_accum_first: texts.load(pf_online_accum_first(), dir)?,
            pf_online_accum_merge: texts.load(pf_online_accum_merge(), dir)?,
            pf_attn_gate: texts.load(pf_attn_gate(), dir)?,
            pf_attn_gate_f32: texts.load(pf_attn_gate_f32(), dir)?,
            pf_swiglu: texts.load(pf_swiglu(), dir)?,
            pf_copy: texts.load(pf_copy(), dir)?,
            pf_dg_add: texts.load(pf_dg_add(), dir)?,
            pf_dg_ctx_prep: texts.load(pf_dg_ctx_prep(), dir)?,
            fp8: None,
        })
    }
}

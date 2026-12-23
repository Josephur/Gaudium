//! The pinned shapes consumed by one Qwen3.8 dense lane. Each row count,
//! replay mode and post-projection table is a separate launch contract.
use super::abi::{pin, signature, space, Program};
use g2cf_exec::tpc::{
    Element::*,
    Operand::{Input, Output},
};

const ACCEPT_T_PIN:[u8;48]=pin("4687379d1cd6af4690daef8586c17d6ff0b80c1361271578cd08f372f8a611dd455ca9ef7d205924a193a68c2db89d45");
const ADD_NORM_FP8_PIN:[u8;48]=pin("e3017ee882dadcc6c067c33119f506fbcdec2f42c7aacf364064b50559f8e83608349e432f6754071d3b2f7aedc74c22");
const ADD_NORM_FP8Y_PIN:[u8;48]=pin("a4b193b16bce4a9ee1e990b19830fd7775c701844ebb4db6535543367ec25013f3b1c534feb4526bd881c8b46d171e87");
pub(super) const ADD_NORM_PIN:[u8;48]=pin("7182392e70ef66bfa9ca88068e017a8394fda0af144706325a3607727417dd89bef6f2e3cc207960541046f1922d955a");
pub(super) const ATTN_COMBINEX_PIN:[u8;48]=pin("5064c6b4ad906792520bb75a06dbf96591be8e5e7695e8a8438da4b2d1f85740ca85305fe845a9c88ef7845d3facd6f0");
const ATTN_COMBINE_PAIR_PIN:[u8;48]=pin("3ea6ef4ed1eb083fcdeabe5b23f10c4d642814af7524f00d51e38a171354d8b9ab6cdf0c0d7de15d70bb68e6ebe6e046");
const ATTN_POST_F32_FP8_PIN:[u8;48]=pin("03d583defd28277747dd4aae1d49c0b24802a225a06d21424e687ec20439cfbbed64a549856bde04b808263f76542fb8");
pub(super) const ATTN_POST_F32_PIN:[u8;48]=pin("5b22baf82c03d6598c2d4ead2ca1a741eb693820a3c21948e3439ffee7693606fdbbe8650dc8d32170871f83c827e128");
pub(super) const ATTN_PREP_PIN:[u8;48]=pin("29b93d4862ef2f686b620a8681a56ebfa00b05c9ebe37a00b1f353592d41cb5967288ba3f4823c39217d70ddb7754378");
// Prompt rows: every TPC takes a block of rows of all 28 head points.
const ATTN_PREPR_PIN:[u8;48]=pin("ecf9bddc555901172e6925eca1460131acd7ac88a7e256c4a62d3ec2c5548c104b547f60a252bd41f2657f9819a6537c");
pub(super) const ATTN_SOFTMAX_CHUNKX_PIN:[u8;48]=pin("b6ba598921e917a7cff9da93f7aa86927833eada1935a775d27f1080256d5099236345119537f7517f2bedf77d450bfb");
const DF_ATTN_PREP_PIN:[u8;48]=pin("99ed7852bf1900f10836d191d37f854fb8d948df4ebb89bbc15b2b67370ef8d431ba54881bb53199a0bc0e8be22e39e0");
const DF_CTX_PIN:[u8;48]=pin("2c544ef32307d00f474bfa1955571d6f0949beb60ca81d2e1b5e978746bd50a3b6b1b67a0d54d7e8f581cf4c8253faf2");
const DF_IDS_PIN:[u8;48]=pin("943dbaafa851ec38a2a43bedd089f8da37c950cb40222cd5be5976bb573588d827cafcccb3a66a2a5970f809313340f3");
const DF_NEXT_PIN:[u8;48]=pin("c5156e9ee59fe3375671b27c9a3c5da76dd976403a54d3b3680bd3803ae5ea34e4dc4e91e9112cd7dd487748ec906391");
const DF_POST_PIN:[u8;48]=pin("6bbd2afc23d057ba31f99c2373fbfa6f5c6fa35dcbb81b90d140be17a2b565ee716c196d0ebfc96d0440ccb7b611d5e5");
const DF_TOPK1_PIN:[u8;48]=pin("1ab33abc82b2424e0702c39621a2b144ddd035a585a9cda2a0b210b53b92cae8f074de096468dca87bb6d0071a8aaab8");
const DF_TOPK2_PIN:[u8;48]=pin("90f44fd35632e484f7dd21726d99d60445e0f754c1ac80ca64346124a58bc2e040ed2aa63c15180c7e3a31c3f4ee9ca7");
const DF_WALK_PIN:[u8;48]=pin("dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951");
const DIRECT_SWI_PIN:[u8;48]=pin("7b61736b36c88d5528802d295fd6a02cda3c171e30a5bc325d5a79c0fa9d3ff4debf735cc599302dc4a9460ae595e78d");
const DIRECT_CHSCALE_PIN:[u8;48]=pin("a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db");
const DIRECT_DF_ADD_PIN:[u8;48]=pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d");
pub(super) const DIRECT_DF_EMBED_PIN:[u8;48]=pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f");
pub(super) const DIRECT_DF_MUL_PIN:[u8;48]=pin("b6aabfe3c9ecaf8ebfa32402c4961d420252ca4c74b1f4ec4b34f5447bd631eb98f8421e606a32b1717f4992d1663cb9");
const DIRECT_DS_TAPS_PIN:[u8;48]=pin("992937a1f30b21c9ec0f77ad2cb127fecc2458f002a5a8fdb744777485c9b9bc60873a2640cade823b26763e81a92660");
pub(super) const DIRECT_SILU_PIN:[u8;48]=pin("22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5");
const DS_BASE_PIN:[u8;48]=pin("9664f4a4043d016ba7199156e5f4c49a86a87154f658e8f6ec7333d2081062b2ec6137d7b32ae689ba906a57a86d550b");
const DS_CODES_PIN:[u8;48]=pin("2c2191d8bc40a440a39f1315710c2d3bbdb6885bd633ef0c3510a4cf93a9882d2ffc05e09eae6ace96a67140f7d8235f");
const DS_FINISH_PIN:[u8;48]=pin("62068e95b885142aab91b48b24b6633b9e7cc6b40bbe71bad893e0fde551cad36b0130491a46298530f085f919aac22f");
const DS_MSG_PIN:[u8;48]=pin("e8330e3d69527b6ff104d13fbf4b2bc72a4ac0e884a5beb0cc9ee7696c5a1bb64bbb44da29c6418458e0f8128ea9ef79");
const DS_READ_PIN:[u8;48]=pin("116794f95d135be712c0c47269cdd5f219a4342743a193941f3aed47e1ea174962dde5f7c4f1f8f1a739c3391357d9e9");
const DS_SCORE_PIN:[u8;48]=pin("dc33565a87d2bfc8031586a417215653c81d722054f024dc6c674ab280317b6c5456294510f27013ba5aa0f9fb50de69");
const DS_SOFTMAX_PIN:[u8;48]=pin("97320d1ce18e2045de693cd0a7d6bc267f5a1fd855979c1074ca901fd8ee4bed0f356af5ac3c58a4bc304b33f678ed86");
pub(super) const GA_ARGMAX_PIN:[u8;48]=pin("4239fad17da1f63faa088212d7c8e70e0821a12220f489f53ea5de0197f3f788383791373426793d715f7f9e71870ac7");
pub(super) const GA_RMSNORM_PIN:[u8;48]=pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161");
const GDN_F32R_PIN:[u8;48]=pin("8a82c40d7f92b99648dff28d657efe46e450a4b1091159017d6cb8c57ba182087481f647eec859729fbc28343befd19b");
const GDN_F32V_PIN:[u8;48]=pin("962fb6d8ddf1122c8217d73aa7b32667763477a6fc63c0bfd2d6a01f05cb930b398d1f0d80c956377159ac3b3a9d024c");
pub(super) const GDN_F32S_PIN:[u8;48]=pin("722e5f6eb47db4839a54b3d129bc49bc8402ff52a4028e698a252a73e23acc5d0db0e3ff8b1b185180f396f6c68160cf");
pub(super) const GDN_GATE_PIN:[u8;48]=pin("6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03");
const GDN_POSTD_FP8_PIN:[u8;48]=pin("89879bf762abc91e72ba43d633a6ad0f82d700937c03a6cce67f3a204fe2dbf2589d1f9e39279ed4fa72dd2eb03765cd");
const GDN_POSTDZ_PIN:[u8;48]=pin("e8d83f081dbf70199f3d3713e8290d6f8d28950aec28d76dfe1f30114c8f1f079e3a230ff6406edb25bf36327da891f9");
const GDN_PROMPT_PIN:[u8;48]=pin("ace181fe4f8cdf78bf3ee53848c834890545139b83c0ec1826e3eabc1a070a14f8b243bd51b6f8264217c99779700d1f");
pub(super) const GDN_POSTD_PIN:[u8;48]=pin("bec672981c27dbb04c98164f8abffc6eea7937eeae609561f41e4ae251b22ea4e6f811be177cfa173bd6757d6beb03de");
pub(super) const GDN_PREPSD_PIN:[u8;48]=pin("e3561f51ff345cd10557b30d7c06fafd3766c4911a6a1d0662e751ef3c6ab77b5190f473a6a8af562f7ff3476554bf0c");

pub(super) struct Entry {
    pub guid: &'static str,
    pub params: &'static [u32],
    pub program: Program,
}

// TODO(rusty-bends-overhaul): each softmax contract pins the same text,
// launch grid and accumulator extent. Only the packed QK and PV operands
// and the active-width scalar change. The KV allocation stays fixed.
macro_rules! attention {
    ($t:expr, $tile:expr, $width:literal) => {
        Entry {
            guid: "gaudium_attn_softmax_chunk",
            params: &[$t, 1, 0, 0, 1, 0],
            program: signature!("attn_softmax_chunkx_gaudi2.o",ATTN_SOFTMAX_CHUNKX_PIN,
                space([6 * $t,4,1,1,1],[$tile,4,1,1,1]),[$t,1,$width,0,0,0],
                Input(F32)=>[$width,6 * $t,4],Input(I32)=>[1],
                Output(Bf16)=>[$width,6 * $t,4],Output(F32)=>[64,2,6 * $t,4]),
        }
    };
}

// Each instantiation defines static signatures. A runtime width cannot
// change a grid, scalar or operand of an authenticated kernel.
// TODO(rusty-bends-overhaul): each prompt grid covers exactly its active rows.
macro_rules! prompt_contracts {
    ($t:literal) => {
        &[
    Entry {
        guid: "direct_scaled_swiglu",
        params: &[],
        program: signature!("direct_swiglu_gaudi2.o",DIRECT_SWI_PIN,space([68,$t,1,1,1],[12,$t / 4,1,1,1]),[],
            Input(Bf16)=>[17408,$t],Input(Bf16)=>[17408,$t],Input(Bf16)=>[17408],Input(Bf16)=>[17408],Input(Bf16)=>[1024],Output(Fp8_143)=>[17408,$t]),
    },
    Entry {
        guid: "add_fwd_bf16",
        params: &[],
        program: signature!("direct_df_add_gaudi2.o",DIRECT_DF_ADD_PIN,space([40 * $t,1,1,1,1],[(40 * $t).div_ceil(24),1,1,1,1]),[],
            Input(Bf16)=>[5120 * $t],Input(Bf16)=>[5120 * $t],Output(Bf16)=>[5120 * $t]),
    },
    Entry {
        guid: "concat",
        params: &[0],
        program: signature!("direct_ds_taps_gaudi2.o",DIRECT_DS_TAPS_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Output(Bf16)=>[25600,$t]),
    },
    Entry {
        guid: "gather_fwd_bf16",
        params: &[1],
        program: signature!("direct_df_embed_gaudi2.o",DIRECT_DF_EMBED_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[],
            Input(Bf16)=>[5120,248320],Input(I32)=>[$t],Output(Bf16)=>[5120,$t]),
    },
    Entry {
        guid: "gaudium_attn_combine",
        params: &[1, 1],
        program: signature!("attn_combinex_gaudi2.o",ATTN_COMBINEX_PIN,space([6 * $t,4,1,1,1],[$t / 4,4,1,1,1]),[1],
            Input(F32)=>[256,6 * $t,4],Input(F32)=>[64,2,6 * $t,4],Output(F32)=>[256,6 * $t,4]),
    },
    Entry {
        guid: "gaudium_attn_post_f32",
        params: &[],
        program: signature!("attn_post_f32_gaudi2.o",ATTN_POST_F32_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[$t],
            Input(F32)=>[256,6 * $t,4],Input(Bf16)=>[12288,$t],Output(Bf16)=>[6144,$t]),
    },
    Entry {
        guid: "gaudium_attn_post_f32_fp8",
        params: &[],
        program: signature!("attn_post_f32_fp8_gaudi2.o",ATTN_POST_F32_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[$t],
            Input(F32)=>[256,6 * $t,4],Input(Bf16)=>[12288,$t],Input(F32)=>[1],Output(Fp8_143)=>[6144,$t]),
    },
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prepr_gaudi2.o",ATTN_PREPR_PIN,space([28,$t,1,1,1],[28,$t.div_ceil(24),1,1,1]),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,4096],Input(F32)=>[128,4096],Input(I32)=>[1],Output(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,4096,4],Output(Bf16)=>[256,4096,4]),
    },
    attention!($t, $t / 4, 512),
    attention!($t, $t / 4, 2048),
    attention!($t, $t / 4, 4096),
    Entry {
        guid: "gaudium_df_ctx",
        params: &[],
        program: signature!("df_ctx_gaudi2.o",DF_CTX_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[$t],
            Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[128],Input(F32)=>[128,4352],Input(F32)=>[128,4352],Input(I32)=>[1],Input(I32)=>[$t],Input(I32)=>[2],Output(Bf16)=>[128,4096,8],Output(Bf16)=>[128,4096,8]),
    },
    Entry {
        guid: "gaudium_fused_add_norm",
        params: &[$t],
        program: signature!("add_norm_gaudi2.o",ADD_NORM_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[$t],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Output(Bf16)=>[5120,$t],Output(Bf16)=>[5120,$t]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[$t],
        program: signature!("add_norm_fp8y_gaudi2.o",ADD_NORM_FP8Y_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[$t],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,$t],Output(Bf16)=>[5120,$t],Output(Fp8_143)=>[5120,$t]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[$t],
        program: signature!("add_norm_fp8_gaudi2.o",ADD_NORM_FP8_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[$t],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,$t],Output(Fp8_143)=>[5120,$t]),
    },
    Entry {
        guid: "gaudium_gdn_f32",
        params: &[0],
        program: signature!("gdn_f32v_gaudi2.o",GDN_F32V_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[$t,0],
            Input(F32)=>[64,256,48,1],Input(F32)=>[128,48,$t],Input(F32)=>[128,48,$t],Input(F32)=>[128,48,$t],Input(F32)=>[64,$t],Input(F32)=>[64,$t],Input(I32)=>[2],Output(F32)=>[128,48,$t],Output(F32)=>[64,256,48],Output(F32)=>[64,256,48,1]),
    },
    Entry {
        guid: "gaudium_gdn_gate",
        params: &[],
        program: signature!("gdn_gate_gaudi2.o",GDN_GATE_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[$t],
            Input(Bf16)=>[128,$t],Input(F32)=>[64],Input(F32)=>[64],Output(F32)=>[64,$t],Output(F32)=>[64,$t]),
    },
    // TODO(rusty-bends-overhaul): each complete group of 32 rows reuses its own bounded scratch.
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postdpz_gaudi2.o",GDN_PROMPT_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[$t,0],
            Input(F32)=>[128,48,$t],Input(Bf16)=>[6144,$t],Input(F32)=>[128],Output(Bf16)=>[6144,$t]),
    },
    Entry {
        guid: "gaudium_gdn_post_fp8",
        params: &[0],
        program: signature!("gdn_postd_fp8_gaudi2.o",GDN_POSTD_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[$t,0],
            Input(F32)=>[128,48,$t],Input(Bf16)=>[16384,$t],Input(F32)=>[128],Input(F32)=>[1],Output(Fp8_143)=>[6144,$t]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[0],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[$t,0],
            Input(Bf16)=>[10240,$t],Input(F32)=>[10240,4],Input(F32)=>[10240,3,1],Input(F32)=>[10240],Input(I32)=>[2],Output(F32)=>[128,48,$t],Output(F32)=>[128,48,$t],Output(F32)=>[128,48,$t],Output(F32)=>[10240,3],Output(F32)=>[10240,3,1]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[0],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[$t,0],
            Input(Bf16)=>[16384,$t],Input(F32)=>[10240,4],Input(F32)=>[10240,3,1],Input(F32)=>[10240],Input(I32)=>[2],Output(F32)=>[128,48,$t],Output(F32)=>[128,48,$t],Output(F32)=>[128,48,$t],Output(F32)=>[10240,3],Output(F32)=>[10240,3,1]),
    },
    Entry {
        guid: "mult_fwd_bf16",
        params: &[],
        program: signature!("direct_df_mul_gaudi2.o",DIRECT_DF_MUL_PIN,space([136 * $t,1,1,1,1],[(136 * $t).div_ceil(24),1,1,1,1]),[],
            Input(Bf16)=>[17408 * $t],Input(Bf16)=>[17408 * $t],Output(Bf16)=>[17408 * $t]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 0],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Output(Bf16)=>[5120,$t]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 256],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([$t,1,1,1,1],[$t.div_ceil(24),1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Output(Bf16)=>[5120,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[$t],
            Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024],Output(Bf16)=>[1024,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([32,1,1,1,1],[2,1,1,1,1]),[$t],
            Input(Bf16)=>[4096,$t],Input(Bf16)=>[4096],Output(Bf16)=>[4096,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[$t],
            Input(Bf16)=>[5120,$t],Input(Bf16)=>[5120],Output(Bf16)=>[5120,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([96,1,1,1,1],[4,1,1,1,1]),[$t],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[12288],Output(Bf16)=>[12288,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([128,1,1,1,1],[8,1,1,1,1]),[$t],
            Input(Bf16)=>[16384,$t],Input(Bf16)=>[16384],Output(Bf16)=>[16384,$t]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[$t],
            Input(Bf16)=>[17408,$t],Input(Bf16)=>[17408],Output(Bf16)=>[17408,$t]),
    },
    Entry {
        guid: "silu_fwd_bf16",
        params: &[],
        program: signature!("direct_silu_gaudi2.o",DIRECT_SILU_PIN,space([136 * $t,1,1,1,1],[(136 * $t).div_ceil(24),1,1,1,1]),[],
            Input(Bf16)=>[17408 * $t],Output(Bf16)=>[17408 * $t]),
    },
        ]
    };
}

static PROMPT_GRIDS: &[&[Entry]] = &[
    prompt_contracts!(64u32),
    prompt_contracts!(128u32),
    prompt_contracts!(256u32),
    prompt_contracts!(512u32),
];

pub(super) mod made;
mod paged;
pub(super) use paged::{fold, LISTED_FOLD};

pub(super) fn entries() -> impl Iterator<Item = &'static Entry> {
    CATALOG
        .iter()
        .chain(PROMPT_GRIDS.iter().flat_map(|grid| grid.iter()))
        .chain(paged::entries())
}

pub(super) static CATALOG: &[Entry] = &[
    Entry {
        guid: "direct_scaled_swiglu",
        params: &[],
        program: signature!("direct_swiglu_gaudi2.o",DIRECT_SWI_PIN,space([68,1,1,1,1],[3,1,1,1,1]),[],
            Input(Bf16)=>[17408,1],Input(Bf16)=>[17408,1],Input(Bf16)=>[17408],Input(Bf16)=>[17408],Input(Bf16)=>[1024],Output(Fp8_143)=>[17408,1]),
    },
    Entry {
        guid: "direct_scaled_swiglu",
        params: &[],
        program: signature!("direct_swiglu_gaudi2.o",DIRECT_SWI_PIN,space([68,8,1,1,1],[23,1,1,1,1]),[],
            Input(Bf16)=>[17408,8],Input(Bf16)=>[17408,8],Input(Bf16)=>[17408],Input(Bf16)=>[17408],Input(Bf16)=>[1024],Output(Fp8_143)=>[17408,8]),
    },
    Entry {
        guid: "direct_scaled_swiglu",
        params: &[],
        program: signature!("direct_swiglu_gaudi2.o",DIRECT_SWI_PIN,space([68,16,1,1,1],[12,4,1,1,1]),[],
            Input(Bf16)=>[17408,16],Input(Bf16)=>[17408,16],Input(Bf16)=>[17408],Input(Bf16)=>[17408],Input(Bf16)=>[1024],Output(Fp8_143)=>[17408,16]),
    },
    Entry {
        guid: "add_fwd_bf16",
        params: &[],
        program: signature!("direct_df_add_gaudi2.o",DIRECT_DF_ADD_PIN,space([512,1,1,1,1],[32,1,1,1,1]),[],
            Input(Bf16)=>[65536],Input(Bf16)=>[65536],Output(Bf16)=>[65536]),
    },
    Entry {
        guid: "add_fwd_bf16",
        params: &[],
        program: signature!("direct_df_add_gaudi2.o",DIRECT_DF_ADD_PIN,space([640,1,1,1,1],[32,1,1,1,1]),[],
            Input(Bf16)=>[81920],Input(Bf16)=>[81920],Output(Bf16)=>[81920]),
    },
    Entry {
        guid: "argmax_fwd_bf16",
        params: &[0],
        program: signature!("ga_argmax_gaudi2.o",GA_ARGMAX_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[248320,1],Output(I32)=>[1,1]),
    },
    Entry {
        guid: "argmax_fwd_bf16",
        params: &[0],
        program: signature!("ga_argmax_gaudi2.o",GA_ARGMAX_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[248320,8],Output(I32)=>[1,8]),
    },
    Entry {
        guid: "argmax_fwd_bf16",
        params: &[0],
        program: signature!("ga_argmax_gaudi2.o",GA_ARGMAX_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[248320,16],Output(I32)=>[1,16]),
    },
    Entry {
        guid: "concat",
        params: &[0],
        program: signature!("direct_ds_taps_gaudi2.o",DIRECT_DS_TAPS_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Output(Bf16)=>[25600,8]),
    },
    Entry {
        guid: "concat",
        params: &[0],
        program: signature!("direct_ds_taps_gaudi2.o",DIRECT_DS_TAPS_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Output(Bf16)=>[25600,16]),
    },
    Entry {
        guid: "gather_fwd_bf16",
        params: &[1],
        program: signature!("direct_df_embed_gaudi2.o",DIRECT_DF_EMBED_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[5120,248320],Input(I32)=>[1],Output(Bf16)=>[5120,1]),
    },
    Entry {
        guid: "gather_fwd_bf16",
        params: &[1],
        program: signature!("direct_df_embed_gaudi2.o",DIRECT_DF_EMBED_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[5120,248320],Input(I32)=>[8],Output(Bf16)=>[5120,8]),
    },
    Entry {
        guid: "gather_fwd_bf16",
        params: &[1],
        program: signature!("direct_df_embed_gaudi2.o",DIRECT_DF_EMBED_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[],
            Input(Bf16)=>[5120,248320],Input(I32)=>[16],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "gaudium_accept_t",
        params: &[],
        program: signature!("accept_t_gaudi2.o",ACCEPT_T_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[],
            Input(I32)=>[8],Input(I32)=>[1,8],Input(I32)=>[1],Input(I32)=>[8],Input(I32)=>[8],Output(I32)=>[1],Output(I32)=>[1],Output(I32)=>[8],Output(I32)=>[2]),
    },
    Entry {
        guid: "gaudium_accept_t",
        params: &[],
        program: signature!("accept_t_gaudi2.o",ACCEPT_T_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[],
            Input(I32)=>[16],Input(I32)=>[1,16],Input(I32)=>[1],Input(I32)=>[16],Input(I32)=>[16],Output(I32)=>[1],Output(I32)=>[1],Output(I32)=>[16],Output(I32)=>[2]),
    },
    Entry {
        guid: "gaudium_attn_combine",
        params: &[1, 1],
        program: signature!("attn_combinex_gaudi2.o",ATTN_COMBINEX_PIN,space([6,4,1,1,1],[1,1,1,1,1]),[1],
            Input(F32)=>[256,6,4],Input(F32)=>[64,2,6,4],Output(F32)=>[256,6,4]),
    },
    Entry {
        guid: "gaudium_attn_combine",
        params: &[1, 1],
        program: signature!("attn_combinex_gaudi2.o",ATTN_COMBINEX_PIN,space([48,4,1,1,1],[2,4,1,1,1]),[1],
            Input(F32)=>[256,48,4],Input(F32)=>[64,2,48,4],Output(F32)=>[256,48,4]),
    },
    Entry {
        guid: "gaudium_attn_combine",
        params: &[1, 1],
        program: signature!("attn_combinex_gaudi2.o",ATTN_COMBINEX_PIN,space([96,4,1,1,1],[4,4,1,1,1]),[1],
            Input(F32)=>[256,96,4],Input(F32)=>[64,2,96,4],Output(F32)=>[256,96,4]),
    },
    Entry {
        guid: "gaudium_attn_post_f32",
        params: &[],
        program: signature!("attn_post_f32_gaudi2.o",ATTN_POST_F32_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[1],
            Input(F32)=>[256,6,4],Input(Bf16)=>[12288,1],Output(Bf16)=>[6144,1]),
    },
    Entry {
        guid: "gaudium_attn_post_f32",
        params: &[],
        program: signature!("attn_post_f32_gaudi2.o",ATTN_POST_F32_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[8],
            Input(F32)=>[256,48,4],Input(Bf16)=>[12288,8],Output(Bf16)=>[6144,8]),
    },
    Entry {
        guid: "gaudium_attn_post_f32",
        params: &[],
        program: signature!("attn_post_f32_gaudi2.o",ATTN_POST_F32_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[16],
            Input(F32)=>[256,96,4],Input(Bf16)=>[12288,16],Output(Bf16)=>[6144,16]),
    },
    Entry {
        guid: "gaudium_attn_post_f32_fp8",
        params: &[],
        program: signature!("attn_post_f32_fp8_gaudi2.o",ATTN_POST_F32_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[1],
            Input(F32)=>[256,6,4],Input(Bf16)=>[12288,1],Input(F32)=>[1],Output(Fp8_143)=>[6144,1]),
    },
    Entry {
        guid: "gaudium_attn_post_f32_fp8",
        params: &[],
        program: signature!("attn_post_f32_fp8_gaudi2.o",ATTN_POST_F32_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[8],
            Input(F32)=>[256,48,4],Input(Bf16)=>[12288,8],Input(F32)=>[1],Output(Fp8_143)=>[6144,8]),
    },
    Entry {
        guid: "gaudium_attn_post_f32_fp8",
        params: &[],
        program: signature!("attn_post_f32_fp8_gaudi2.o",ATTN_POST_F32_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[16],
            Input(F32)=>[256,96,4],Input(Bf16)=>[12288,16],Input(F32)=>[1],Output(Fp8_143)=>[6144,16]),
    },
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prep_gaudi2.o",ATTN_PREP_PIN,space([28,1,1,1,1],[2,1,1,1,1]),[1,0,1,4096],
            Input(Bf16)=>[12288,1],Input(Bf16)=>[1024,1],Input(Bf16)=>[1024,1],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,4096],Input(F32)=>[128,4096],Input(I32)=>[1],Output(Bf16)=>[256,6,4],Output(Bf16)=>[256,4096,4],Output(Bf16)=>[256,4096,4]),
    },
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prep_gaudi2.o",ATTN_PREP_PIN,space([28,1,1,1,1],[2,1,1,1,1]),[8,0,1,4096],
            Input(Bf16)=>[12288,8],Input(Bf16)=>[1024,8],Input(Bf16)=>[1024,8],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,4096],Input(F32)=>[128,4096],Input(I32)=>[1],Output(Bf16)=>[256,48,4],Output(Bf16)=>[256,4096,4],Output(Bf16)=>[256,4096,4]),
    },
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prep_gaudi2.o",ATTN_PREP_PIN,space([28,1,1,1,1],[2,1,1,1,1]),[16,0,1,4096],
            Input(Bf16)=>[12288,16],Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,16],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,4096],Input(F32)=>[128,4096],Input(I32)=>[1],Output(Bf16)=>[256,96,4],Output(Bf16)=>[256,4096,4],Output(Bf16)=>[256,4096,4]),
    },
    attention!(1, 1, 512),
    attention!(1, 1, 1024),
    attention!(1, 1, 2048),
    attention!(1, 1, 3072),
    attention!(1, 1, 4096),
    attention!(8, 2, 512),
    attention!(8, 2, 1024),
    attention!(8, 2, 2048),
    attention!(8, 2, 3072),
    attention!(8, 2, 4096),
    attention!(16, 4, 512),
    attention!(16, 4, 1024),
    attention!(16, 4, 2048),
    attention!(16, 4, 3072),
    attention!(16, 4, 4096),
    Entry {
        guid: "gaudium_df_attn_prep",
        params: &[],
        program: signature!("df_attn_prep_gaudi2.o",DF_ATTN_PREP_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[16],
            Input(Bf16)=>[4096,16],Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,16],Input(F32)=>[128],Input(F32)=>[128],Input(F32)=>[128,4352],Input(F32)=>[128,4352],Input(I32)=>[1],Output(Bf16)=>[128,64,8],Output(Bf16)=>[128,128,8],Output(Bf16)=>[128,128,8]),
    },
    Entry {
        guid: "gaudium_df_ctx",
        params: &[],
        program: signature!("df_ctx_gaudi2.o",DF_CTX_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[1024,8],Input(Bf16)=>[1024,8],Input(F32)=>[128],Input(F32)=>[128,4352],Input(F32)=>[128,4352],Input(I32)=>[1],Input(I32)=>[8],Input(I32)=>[2],Output(Bf16)=>[128,4096,8],Output(Bf16)=>[128,4096,8]),
    },
    Entry {
        guid: "gaudium_df_ctx",
        params: &[],
        program: signature!("df_ctx_gaudi2.o",DF_CTX_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,16],Input(F32)=>[128],Input(F32)=>[128,4352],Input(F32)=>[128,4352],Input(I32)=>[1],Input(I32)=>[16],Input(I32)=>[2],Output(Bf16)=>[128,4096,8],Output(Bf16)=>[128,4096,8]),
    },
    Entry {
        guid: "gaudium_df_ids",
        params: &[248070],
        program: signature!("df_ids_gaudi2.o",DF_IDS_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[248070],
            Input(I32)=>[1,8],Input(I32)=>[1],Output(I32)=>[16]),
    },
    Entry {
        guid: "gaudium_df_ids",
        params: &[248070],
        program: signature!("df_ids_gaudi2.o",DF_IDS_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[248070],
            Input(I32)=>[1,16],Input(I32)=>[1],Output(I32)=>[16]),
    },
    Entry {
        guid: "gaudium_df_next",
        params: &[15],
        program: signature!("df_next_gaudi2.o",DF_NEXT_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[15],
            Input(I32)=>[1,8],Input(I32)=>[1],Input(I32)=>[15],Input(I32)=>[15],Input(I32)=>[15],Output(I32)=>[16]),
    },
    Entry {
        guid: "gaudium_df_next",
        params: &[15],
        program: signature!("df_next_gaudi2.o",DF_NEXT_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[15],
            Input(I32)=>[1,16],Input(I32)=>[1],Input(I32)=>[15],Input(I32)=>[15],Input(I32)=>[15],Output(I32)=>[16]),
    },
    Entry {
        guid: "gaudium_df_post",
        params: &[],
        program: signature!("df_post_gaudi2.o",DF_POST_PIN,space([32,1,1,1,1],[2,1,1,1,1]),[16],
            Input(Bf16)=>[128,64,8],Output(Bf16)=>[4096,16]),
    },
    Entry {
        guid: "gaudium_df_topk1",
        params: &[],
        program: signature!("df_topk1_gaudi2.o",DF_TOPK1_PIN,space([512,1,1,1,1],[32,1,1,1,1]),[32,1940],
            Input(Bf16)=>[248320,16],Output(F32)=>[64,32,16],Output(I32)=>[64,32,16]),
    },
    Entry {
        guid: "gaudium_df_topk1",
        params: &[],
        program: signature!("df_topk1_gaudi2.o",DF_TOPK1_PIN,space([512,1,1,1,1],[32,1,1,1,1]),[32,768],
            Input(Bf16)=>[98304,16],Output(F32)=>[64,32,16],Output(I32)=>[64,32,16]),
    },
    Entry {
        guid: "gaudium_df_topk2",
        params: &[],
        program: signature!("df_topk2_gaudi2.o",DF_TOPK2_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[32],
            Input(F32)=>[64,32,16],Input(I32)=>[64,32,16],Output(I32)=>[16,16],Output(F32)=>[16,16]),
    },
    Entry {
        guid: "gaudium_df_walk",
        params: &[],
        program: signature!("df_walk_gaudi2.o",DF_WALK_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[],
            Input(F32)=>[16,16,15],Input(I32)=>[16,16],Output(I32)=>[15],Output(I32)=>[15],Output(I32)=>[15]),
    },
    Entry {
        guid: "gaudium_ds_base",
        params: &[],
        program: signature!("ds_base_gaudi2.o",DS_BASE_PIN,space([15,1,1,1,1],[1,1,1,1,1]),[5120],
            Input(Bf16)=>[5120,16],Input(F32)=>[5120],Input(I32)=>[16,16],Input(Bf16)=>[5120,248320],Output(F32)=>[16,16]),
    },
    Entry {
        guid: "gaudium_ds_codes",
        params: &[],
        program: signature!("ds_codes_gaudi2.o",DS_CODES_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[1024,1107296256],
            Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,248320],Input(I32)=>[16],Output(Bf16)=>[1024,16]),
    },
    Entry {
        guid: "gaudium_ds_finish",
        params: &[],
        program: signature!("ds_finish_gaudi2.o",DS_FINISH_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[5120],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(F32)=>[64,16],Input(F32)=>[5120],Output(Bf16)=>[5120,16],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "gaudium_ds_msg",
        params: &[],
        program: signature!("ds_msg_gaudi2.o",DS_MSG_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[512],
            Input(Bf16)=>[1536,16],Input(F32)=>[512],Output(Bf16)=>[512,16]),
    },
    Entry {
        guid: "gaudium_ds_read",
        params: &[],
        program: signature!("ds_read_gaudi2.o",DS_READ_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[5120],
            Input(Bf16)=>[5120,16],Output(Bf16)=>[5120,16],Output(F32)=>[64,16]),
    },
    Entry {
        guid: "gaudium_ds_score",
        params: &[],
        program: signature!("ds_score_gaudi2.o",DS_SCORE_PIN,space([240,1,1,1,1],[10,1,1,1,1]),[512],
            Input(I32)=>[16,16],Input(F32)=>[16,16],Input(Bf16)=>[1536,16],Input(F32)=>[64,16],Input(F32)=>[512],Input(Bf16)=>[1024,248320],Input(Bf16)=>[512,248320],Input(I32)=>[16],Output(F32)=>[16,16,15]),
    },
    Entry {
        guid: "gaudium_ds_softmax",
        params: &[16, 8192],
        program: signature!("ds_softmax_gaudi2.o",DS_SOFTMAX_PIN,space([512,1,1,1,1],[32,1,1,1,1]),[16,4096,8192],
            Input(F32)=>[4096,64,8],Input(F32)=>[128,64,8],Input(I32)=>[1],Input(I32)=>[2],Output(Bf16)=>[4096,64,8],Output(Bf16)=>[128,64,8]),
    },
    Entry {
        guid: "gaudium_fused_add_norm",
        params: &[1],
        program: signature!("add_norm_gaudi2.o",ADD_NORM_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[1],
            Input(Bf16)=>[5120,1],Input(Bf16)=>[5120,1],Input(Bf16)=>[5120],Output(Bf16)=>[5120,1],Output(Bf16)=>[5120,1]),
    },
    Entry {
        guid: "gaudium_fused_add_norm",
        params: &[8],
        program: signature!("add_norm_gaudi2.o",ADD_NORM_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Output(Bf16)=>[5120,8],Output(Bf16)=>[5120,8]),
    },
    Entry {
        guid: "gaudium_fused_add_norm",
        params: &[16],
        program: signature!("add_norm_gaudi2.o",ADD_NORM_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Output(Bf16)=>[5120,16],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[1],
        program: signature!("add_norm_fp8y_gaudi2.o",ADD_NORM_FP8Y_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[1],
            Input(Bf16)=>[5120,1],Input(Bf16)=>[5120,1],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,1],Output(Bf16)=>[5120,1],Output(Fp8_143)=>[5120,1]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[1],
        program: signature!("add_norm_fp8_gaudi2.o",ADD_NORM_FP8_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[1],
            Input(Bf16)=>[5120,1],Input(Bf16)=>[5120,1],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,1],Output(Fp8_143)=>[5120,1]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[8],
        program: signature!("add_norm_fp8y_gaudi2.o",ADD_NORM_FP8Y_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,8],Output(Bf16)=>[5120,8],Output(Fp8_143)=>[5120,8]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[8],
        program: signature!("add_norm_fp8_gaudi2.o",ADD_NORM_FP8_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,8],Output(Fp8_143)=>[5120,8]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[16],
        program: signature!("add_norm_fp8y_gaudi2.o",ADD_NORM_FP8Y_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,16],Output(Bf16)=>[5120,16],Output(Fp8_143)=>[5120,16]),
    },
    Entry {
        guid: "gaudium_fused_add_norm_fp8",
        params: &[16],
        program: signature!("add_norm_fp8_gaudi2.o",ADD_NORM_FP8_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Input(F32)=>[1],Output(Bf16)=>[5120,16],Output(Fp8_143)=>[5120,16]),
    },
    Entry {
        guid: "gaudium_gdn_f32",
        params: &[0],
        program: signature!("gdn_f32s_gaudi2.o",GDN_F32S_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[1,0],
            Input(F32)=>[64,256,48,1],Input(F32)=>[128,48,1],Input(F32)=>[128,48,1],Input(F32)=>[128,48,1],Input(F32)=>[64,1],Input(F32)=>[64,1],Input(I32)=>[1],Output(F32)=>[128,48,1],Output(F32)=>[64,256,48],Output(F32)=>[64,256,48,1]),
    },
    Entry {
        guid: "gaudium_gdn_f32r",
        params: &[0],
        program: signature!("gdn_f32r_gaudi2.o",GDN_F32R_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[8,0],
            Input(F32)=>[64,256,48],Input(F32)=>[128,48,8],Input(F32)=>[128,48,8],Input(F32)=>[128,48,8],Input(F32)=>[64,8],Input(F32)=>[64,8],Input(F32)=>[128,48,16],Input(F32)=>[64,8,48,16],Input(F32)=>[64,16],Input(I32)=>[1],Input(I32)=>[1],Input(I32)=>[1],Output(F32)=>[128,48,8],Output(F32)=>[64,256,48],Output(F32)=>[64,8,48,8]),
    },
    Entry {
        guid: "gaudium_gdn_f32r",
        params: &[0],
        program: signature!("gdn_f32r_gaudi2.o",GDN_F32R_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[16,0],
            Input(F32)=>[64,256,48],Input(F32)=>[128,48,16],Input(F32)=>[128,48,16],Input(F32)=>[128,48,16],Input(F32)=>[64,16],Input(F32)=>[64,16],Input(F32)=>[128,48,16],Input(F32)=>[64,8,48,16],Input(F32)=>[64,16],Input(I32)=>[1],Input(I32)=>[1],Input(I32)=>[1],Output(F32)=>[128,48,16],Output(F32)=>[64,256,48],Output(F32)=>[64,8,48,16]),
    },
    Entry {
        guid: "gaudium_gdn_gate",
        params: &[],
        program: signature!("gdn_gate_gaudi2.o",GDN_GATE_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[1],
            Input(Bf16)=>[128,1],Input(F32)=>[64],Input(F32)=>[64],Output(F32)=>[64,1],Output(F32)=>[64,1]),
    },
    Entry {
        guid: "gaudium_gdn_gate",
        params: &[],
        program: signature!("gdn_gate_gaudi2.o",GDN_GATE_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[128,8],Input(F32)=>[64],Input(F32)=>[64],Output(F32)=>[64,8],Output(F32)=>[64,8]),
    },
    Entry {
        guid: "gaudium_gdn_gate",
        params: &[],
        program: signature!("gdn_gate_gaudi2.o",GDN_GATE_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[128,16],Input(F32)=>[64],Input(F32)=>[64],Output(F32)=>[64,16],Output(F32)=>[64,16]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postdz_gaudi2.o",GDN_POSTDZ_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[1,0],
            Input(F32)=>[128,48,1],Input(Bf16)=>[6144,1],Input(F32)=>[128],Output(Bf16)=>[6144,1]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postdz_gaudi2.o",GDN_POSTDZ_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[8,0],
            Input(F32)=>[128,48,8],Input(Bf16)=>[6144,8],Input(F32)=>[128],Output(Bf16)=>[6144,8]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postdz_gaudi2.o",GDN_POSTDZ_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[16,0],
            Input(F32)=>[128,48,16],Input(Bf16)=>[6144,16],Input(F32)=>[128],Output(Bf16)=>[6144,16]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[0],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[1,0],
            Input(Bf16)=>[10240,1],Input(F32)=>[10240,4],Input(F32)=>[10240,3,1],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,1],Output(F32)=>[128,48,1],Output(F32)=>[128,48,1],Output(F32)=>[10240,3],Output(F32)=>[10240,3,1]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[18],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[8,18],
            Input(Bf16)=>[10240,8],Input(F32)=>[10240,4],Input(F32)=>[10240,3,16],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,8],Output(F32)=>[128,48,8],Output(F32)=>[128,48,8],Output(F32)=>[10240,3],Output(F32)=>[10240,3,8]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[18],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[16,18],
            Input(Bf16)=>[10240,16],Input(F32)=>[10240,4],Input(F32)=>[10240,3,16],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,16],Output(F32)=>[128,48,16],Output(F32)=>[128,48,16],Output(F32)=>[10240,3],Output(F32)=>[10240,3,16]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postd_gaudi2.o",GDN_POSTD_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[1,0],
            Input(F32)=>[128,48,1],Input(Bf16)=>[16384,1],Input(F32)=>[128],Output(Bf16)=>[6144,1]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postd_gaudi2.o",GDN_POSTD_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[8,0],
            Input(F32)=>[128,48,8],Input(Bf16)=>[16384,8],Input(F32)=>[128],Output(Bf16)=>[6144,8]),
    },
    Entry {
        guid: "gaudium_gdn_post",
        params: &[0],
        program: signature!("gdn_postd_gaudi2.o",GDN_POSTD_PIN,space([48,1,1,1,1],[2,1,1,1,1]),[16,0],
            Input(F32)=>[128,48,16],Input(Bf16)=>[16384,16],Input(F32)=>[128],Output(Bf16)=>[6144,16]),
    },
    Entry {
        guid: "gaudium_gdn_post_fp8",
        params: &[0],
        program: signature!("gdn_postd_fp8_gaudi2.o",GDN_POSTD_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[1,0],
            Input(F32)=>[128,48,1],Input(Bf16)=>[16384,1],Input(F32)=>[128],Input(F32)=>[1],Output(Fp8_143)=>[6144,1]),
    },
    Entry {
        guid: "gaudium_gdn_post_fp8",
        params: &[0],
        program: signature!("gdn_postd_fp8_gaudi2.o",GDN_POSTD_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[8,0],
            Input(F32)=>[128,48,8],Input(Bf16)=>[16384,8],Input(F32)=>[128],Input(F32)=>[1],Output(Fp8_143)=>[6144,8]),
    },
    Entry {
        guid: "gaudium_gdn_post_fp8",
        params: &[0],
        program: signature!("gdn_postd_fp8_gaudi2.o",GDN_POSTD_FP8_PIN,space([24,1,1,1,1],[1,1,1,1,1]),[16,0],
            Input(F32)=>[128,48,16],Input(Bf16)=>[16384,16],Input(F32)=>[128],Input(F32)=>[1],Output(Fp8_143)=>[6144,16]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[0],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[1,0],
            Input(Bf16)=>[16384,1],Input(F32)=>[10240,4],Input(F32)=>[10240,3,1],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,1],Output(F32)=>[128,48,1],Output(F32)=>[128,48,1],Output(F32)=>[10240,3],Output(F32)=>[10240,3,1]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[18],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[8,18],
            Input(Bf16)=>[16384,8],Input(F32)=>[10240,4],Input(F32)=>[10240,3,16],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,8],Output(F32)=>[128,48,8],Output(F32)=>[128,48,8],Output(F32)=>[10240,3],Output(F32)=>[10240,3,8]),
    },
    Entry {
        guid: "gaudium_gdn_prep",
        params: &[18],
        program: signature!("gdn_prepsd_gaudi2.o",GDN_PREPSD_PIN,space([80,1,1,1,1],[4,1,1,1,1]),[16,18],
            Input(Bf16)=>[16384,16],Input(F32)=>[10240,4],Input(F32)=>[10240,3,16],Input(F32)=>[10240],Input(I32)=>[1],Output(F32)=>[128,48,16],Output(F32)=>[128,48,16],Output(F32)=>[128,48,16],Output(F32)=>[10240,3],Output(F32)=>[10240,3,16]),
    },
    Entry {
        guid: "mult_fwd_bf16",
        params: &[],
        program: signature!("direct_df_mul_gaudi2.o",DIRECT_DF_MUL_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[],
            Input(Bf16)=>[17408],Input(Bf16)=>[17408],Output(Bf16)=>[17408]),
    },
    Entry {
        guid: "mult_fwd_bf16",
        params: &[],
        program: signature!("direct_df_mul_gaudi2.o",DIRECT_DF_MUL_PIN,space([1088,1,1,1,1],[64,1,1,1,1]),[],
            Input(Bf16)=>[139264],Input(Bf16)=>[139264],Output(Bf16)=>[139264]),
    },
    Entry {
        guid: "mult_fwd_bf16",
        params: &[],
        program: signature!("direct_df_mul_gaudi2.o",DIRECT_DF_MUL_PIN,space([2176,1,1,1,1],[128,1,1,1,1]),[],
            Input(Bf16)=>[278528],Input(Bf16)=>[278528],Output(Bf16)=>[278528]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 0],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Output(Bf16)=>[5120,8]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 0],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 256],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([1,1,1,1,1],[1,1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,1],Input(Bf16)=>[5120],Output(Bf16)=>[5120,1]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 256],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Output(Bf16)=>[5120,8]),
    },
    Entry {
        guid: "rms_norm_fwd_bf16",
        params: &[1, 897988541, 0, 0, 0, 0, 0, 0, 256],
        program: signature!("ga_rmsnorm_gaudi2.o",GA_RMSNORM_PIN,space([16,1,1,1,1],[1,1,1,1,1]),[897988541],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[1],
            Input(Bf16)=>[1024,1],Input(Bf16)=>[1024],Output(Bf16)=>[1024,1]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[8],
            Input(Bf16)=>[1024,8],Input(Bf16)=>[1024],Output(Bf16)=>[1024,8]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([8,1,1,1,1],[1,1,1,1,1]),[16],
            Input(Bf16)=>[1024,16],Input(Bf16)=>[1024],Output(Bf16)=>[1024,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([32,1,1,1,1],[2,1,1,1,1]),[16],
            Input(Bf16)=>[4096,16],Input(Bf16)=>[4096],Output(Bf16)=>[4096,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[1],
            Input(Bf16)=>[5120,1],Input(Bf16)=>[5120],Output(Bf16)=>[5120,1]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[8],
            Input(Bf16)=>[5120,8],Input(Bf16)=>[5120],Output(Bf16)=>[5120,8]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[16],
            Input(Bf16)=>[5120,16],Input(Bf16)=>[5120],Output(Bf16)=>[5120,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([96,1,1,1,1],[4,1,1,1,1]),[1],
            Input(Bf16)=>[12288,1],Input(Bf16)=>[12288],Output(Bf16)=>[12288,1]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([96,1,1,1,1],[4,1,1,1,1]),[8],
            Input(Bf16)=>[12288,8],Input(Bf16)=>[12288],Output(Bf16)=>[12288,8]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([96,1,1,1,1],[4,1,1,1,1]),[16],
            Input(Bf16)=>[12288,16],Input(Bf16)=>[12288],Output(Bf16)=>[12288,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([128,1,1,1,1],[8,1,1,1,1]),[1],
            Input(Bf16)=>[16384,1],Input(Bf16)=>[16384],Output(Bf16)=>[16384,1]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([128,1,1,1,1],[8,1,1,1,1]),[8],
            Input(Bf16)=>[16384,8],Input(Bf16)=>[16384],Output(Bf16)=>[16384,8]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([128,1,1,1,1],[8,1,1,1,1]),[16],
            Input(Bf16)=>[16384,16],Input(Bf16)=>[16384],Output(Bf16)=>[16384,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[1],
            Input(Bf16)=>[17408,1],Input(Bf16)=>[17408],Output(Bf16)=>[17408,1]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[8],
            Input(Bf16)=>[17408,8],Input(Bf16)=>[17408],Output(Bf16)=>[17408,8]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[16],
            Input(Bf16)=>[17408,16],Input(Bf16)=>[17408],Output(Bf16)=>[17408,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([1940,1,1,1,1],[97,1,1,1,1]),[16],
            Input(Bf16)=>[248320,16],Input(Bf16)=>[248320],Output(Bf16)=>[248320,16]),
    },
    Entry {
        guid: "scale",
        params: &[],
        program: signature!("direct_chscale_gaudi2.o",DIRECT_CHSCALE_PIN,space([768,1,1,1,1],[32,1,1,1,1]),[16],
            Input(Bf16)=>[98304,16],Input(Bf16)=>[98304],Output(Bf16)=>[98304,16]),
    },
    Entry {
        guid: "silu_fwd_bf16",
        params: &[],
        program: signature!("direct_silu_gaudi2.o",DIRECT_SILU_PIN,space([136,1,1,1,1],[8,1,1,1,1]),[],
            Input(Bf16)=>[17408],Output(Bf16)=>[17408]),
    },
    Entry {
        guid: "silu_fwd_bf16",
        params: &[],
        program: signature!("direct_silu_gaudi2.o",DIRECT_SILU_PIN,space([1088,1,1,1,1],[64,1,1,1,1]),[],
            Input(Bf16)=>[139264],Output(Bf16)=>[139264]),
    },
    Entry {
        guid: "silu_fwd_bf16",
        params: &[],
        program: signature!("direct_silu_gaudi2.o",DIRECT_SILU_PIN,space([2176,1,1,1,1],[128,1,1,1,1]),[],
            Input(Bf16)=>[278528],Output(Bf16)=>[278528]),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;
    // Past the listed 64 pages, a fold of any page count is the listed fold's text, grid and
    // operands with inputs of that many pages: made once, and only for the plain builds.
    #[test]
    fn a_fold_past_the_listed_pages_has_the_listed_contract_at_its_pages() -> crate::engine::qwen3::direct::Result<()> {
        let listed = |t: u32, build: u32| {
            paged::entries()
                .find(|e| e.guid == "gaudium_attn_combine" && e.params == [64, build] && e.program.sig.space.grid[0] == 6 * t)
                .unwrap()
                .program
        };
        for (t, build) in [(1, 1), (8, 1), (16, 1), (64, 1), (128, 1), (256, 1), (512, 1), (256, 2), (512, 2)] {
            let base = listed(t, build);
            for n in [65, 244, 256] {
                let e = fold(t, n, build)?;
                assert!(std::ptr::eq(e, fold(t, n, build)?));
                let p = e.program;
                assert_eq!((e.guid, e.params, p.file, p.spec.text_sha384), ("gaudium_attn_combine", &[n, build][..], base.file, base.spec.text_sha384));
                assert_eq!((p.sig.space, p.sig.ops, p.sig.scalars), (base.sig.space, base.sig.ops, &[n][..]));
                let rows = 6 * t;
                assert_eq!(p.sig.dims, [&[256, rows, 4 * n][..], &[64, 2, rows, 4 * n], &[256, rows, 4]]);
                // its views: n pages of partials and statistics, and the output
                let bytes = [256 * rows * 4 * n, 128 * rows * 4 * n, 256 * rows * 4].map(|b| u64::from(b) * 4);
                let mut at = 0x1001_6000_8000_0000;
                let views = bytes.map(|b| {
                    let v = Arena::hbm(at, b).unwrap().backing();
                    at += b.next_multiple_of(1 << 21);
                    v
                });
                let args = p.args(&views)?;
                assert!((p.spec.validate)(&args, &[n], &p.sig.space).is_ok());
                assert!((p.spec.validate)(&args, &[n - 1], &p.sig.space).is_err());
                assert!((p.spec.validate)(&args[..2], &[n], &p.sig.space).is_err());
                let short = [views[0].subspan(0, bytes[0] / 2)?, views[1], views[2]];
                assert!(p.args(&short).is_err());
            }
            // the listed pages keep their listed folds
            assert!(fold(t, 64, build).is_err());
        }
        // a compact fold keeps a weight per page in VLM: none is made past the listed pages
        assert!(fold(512, 65, 3).is_err() && fold(1, 65, 2).is_err());
        Ok(())
    }
    // A graph node resolves only when exactly one entry has its GUID,
    // parameters, operand kinds and shapes. Paged views resolve by first
    // match, so a new paged contract must not duplicate any of them.
    #[test]
    fn paged_contracts_never_make_a_graph_node_ambiguous() {
        let key = |e: &Entry| {
            (
                e.guid,
                e.params.to_vec(),
                format!("{:?}", e.program.sig.ops),
                e.program.sig.dims.iter().map(|d| d.to_vec()).collect::<Vec<_>>(),
            )
        };
        let graph = CATALOG
            .iter()
            .chain(PROMPT_GRIDS.iter().flat_map(|grid| grid.iter()))
            .map(key)
            .collect::<Vec<_>>();
        for e in paged::entries() {
            let k = key(e);
            assert!(
                !graph.contains(&k),
                "paged contract duplicates {} {:?}",
                e.guid,
                e.params
            );
        }
    }
}

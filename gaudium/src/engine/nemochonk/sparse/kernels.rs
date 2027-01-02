//! The kernels, with the digest and the operands of each, and how one is launched.

use super::geometry::DsaStep;
use super::validate::{
    validate_gather_bf16, validate_gather_fp8, validate_gather_fp8_mme, validate_idx_pack0,
    validate_idx_pack1, validate_idx_pack2, validate_idx_prep_bf16, validate_idx_prep_fp8,
    validate_idx_score_bf16, validate_idx_score_fp8, validate_idx_score_raw16, validate_idx_select,
    validate_idx_stream_pack, validate_idx_stream_score, validate_idx_stream_sel,
    validate_kv_repack_fp8, validate_kv_unpack_bf16, validate_kv_write_bf16, validate_kv_write_fp8,
    validate_kv_zero_tail_bf16, validate_layernorm, validate_out, validate_q_quant_fp8,
    validate_softmax, validate_softmax_fp8, validate_softmax_linear, validate_softmax_masked_bf16,
    validate_softmax_masked_fp8,
};
use crate::engine::direct_abi::{pin, Pinned};
use crate::engine::direct_graph::{space, Result, CORES};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::PacketError;
use g2cf_exec::tpc::{IndexSpace, KernelSpec, Operand, Tensor};
use g2cf_exec::tpc::Element::{Bf16, Fp8_143, F32, I32};
use g2cf_exec::tpc::Operand::{Input, Output};

pub(super) fn grid_2d(x: u32, y: u32) -> IndexSpace {
    let bx = if y >= CORES {
        x
    } else {
        x.div_ceil(CORES / y.min(CORES)).max(1)
    };
    let by = y.div_ceil(CORES).max(1);
    space([x, y], [bx, by])
}

pub(super) fn launch(
    kernel: &Kernel,
    views: &[(Span, &[u32])],
    scalars: Vec<u32>,
    space: IndexSpace,
) -> Result<DsaStep> {
    let tensors = views
        .iter()
        .map(|&(s, d)| Tensor::dense(s, d))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let spec = KernelSpec {
        text_sha384: kernel.pin,
        operands: kernel.operands,
        scalar_words: scalars.len(),
        validate: kernel.validate,
    };
    (spec.validate)(&tensors, &scalars, &space).map_err(|e| format!("{}: {e}", kernel.file))?;
    Ok(DsaStep::Kernel(
        Pinned {
            file: kernel.file,
            spec,
            scalars: &[],
            space,
        },
        tensors,
        scalars,
    ))
}

pub(super) type Checked = std::result::Result<(), PacketError>;

pub(super) struct Kernel {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Checked,
}

pub(super) const DSA_LAYERNORM: Kernel = Kernel {
    file: "dsa_layernorm_gaudi2.o",
    pin: pin("87deec51816ebeccaa6ae29ce3fb31cd78f4914718bd353d3ba7572ec0bda02cdbc8bc13fde54b9f964f8b3efdc02172"),
    operands: &[Input(Bf16), Input(Bf16), Input(Bf16), Output(Bf16)],
    validate: validate_layernorm,
};

pub(super) const DSA_IDX_PREP_FP8: Kernel = Kernel {
    file: "dsa_idx_prep_gaudi2.o",
    pin: pin("d810fa28ca26423ff0c624e5b8e3cf423fb304994133de1258df901ed78c7fbee6287b5319de5c2f9c733eab9f55a5bf"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(Fp8_143),
        Output(F32),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_idx_prep_fp8,
};

pub(super) const DSA_IDX_PREP_BF16: Kernel = Kernel {
    file: "dsa_idx_prep_bf16_gaudi2.o",
    pin: pin("a3b16532bb3ab51092b2ce7f26bbe0629bd12f7a50858a83aa1431069a8941f746b9277c8cedb27a64184f268db54178"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(Bf16),
        Output(F32),
        Output(Bf16),
    ],
    validate: validate_idx_prep_bf16,
};

pub(super) const DSA_IDX_SCORE_FP8: Kernel = Kernel {
    file: "dsa_idx_score_gaudi2.o",
    pin: pin("df16cb94f292c663a1e2acdb3840001a84db748161afaaeb2db6befc2f4cbc6e78ec80dd50f3c7af30506b4ee247f978"),
    operands: &[Input(F32), Input(F32), Input(F32), Input(I32), Output(I32)],
    validate: validate_idx_score_fp8,
};

pub(super) const DSA_IDX_SCORE_RAW16: Kernel = Kernel {
    file: "dsa_idx_score_raw16_gaudi2.o",
    pin: pin("8eecf5e621b9a9b06a9f70bee43f84c7007f97327a19e78b124d6d8f3361908fdfbcf82c9dd9e83373d73304cf05c518"),
    operands: &[Input(Bf16), Input(F32), Input(F32), Input(I32), Output(I32)],
    validate: validate_idx_score_raw16,
};

pub(super) const DSA_IDX_SCORE_BF16: Kernel = Kernel {
    file: "dsa_idx_score_bf16_gaudi2.o",
    pin: pin("20fa99aded16c4d14611df4bc6482ec842f56a4ca85345b5379b965d3348092d0d5e322aabbb8395780f13fb2b053d75"),
    operands: &[Input(F32), Input(F32), Input(I32), Output(I32)],
    validate: validate_idx_score_bf16,
};

pub(super) const DSA_IDX_SELECT: Kernel = Kernel {
    file: "dsa_idx_select_gaudi2.o",
    pin: pin("5f45178d2a66ffa73c43d0a13870fa2440c9955ff4792159cb62dd08d9e013f452b5741fa8e1bd190c62416fe2e435b1"),
    operands: &[Input(I32), Input(I32), Output(I32)],
    validate: validate_idx_select,
};

pub(super) const DSA_IDX_STREAM_SCORE: Kernel = Kernel {
    file: "dsa_idx_stream_score_gaudi2.o",
    pin: pin("f246d96ea6182a4eb2fda35d2b5abf3dcbf1e642ae6cc0f586aaf92b35fe209e08e86419a7140aa2b7f8fb6f570b6ad9"),
    operands: &[
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(I32),
        Input(I32),
        Output(I32),
        Output(I32),
        Output(I32),
    ],
    validate: validate_idx_stream_score,
};

pub(super) const DSA_IDX_STREAM_SEL: Kernel = Kernel {
    file: "dsa_idx_stream_sel_gaudi2.o",
    pin: pin("7bec40e6c6e944201b9d1f9357c802b6dfaec4e61f5900e3df22f438a2103e987d74455e281abf4eb942e717623d545d"),
    operands: &[
        Input(I32),
        Input(I32),
        Input(I32),
        Input(I32),
        Input(I32),
        Output(I32),
        Output(I32),
        Output(I32),
        Output(I32),
    ],
    validate: validate_idx_stream_sel,
};

pub(super) const DSA_IDX_STREAM_PACK: Kernel = Kernel {
    file: "dsa_idx_stream_pack_gaudi2.o",
    pin: pin("542386d3cf0b5d76824be22b0c6e85eeb7e672988c44dac3d9a9df28073547779ffc9ef3c85113f15c2048bfd5bdada1"),
    operands: &[
        Input(I32),
        Input(I32),
        Input(I32),
        Input(I32),
        Input(I32),
        Output(I32),
        Output(I32),
        Output(I32),
    ],
    validate: validate_idx_stream_pack,
};

pub(super) const DSA_IDX_PACK0: Kernel = Kernel {
    file: "dsa_idx_pack0_gaudi2.o",
    pin: pin("3f7b264db517e8d1b17a4733cd101ea3a997699ad5943a7204cea4dddf0b410812cb6278f37ec7e0b71d5dd0aa9b8523"),
    operands: &[Input(I32), Input(I32), Output(I32)],
    validate: validate_idx_pack0,
};

pub(super) const DSA_IDX_PACK1: Kernel = Kernel {
    file: "dsa_idx_pack1_gaudi2.o",
    pin: pin("016dc69f7d38fcc95c101f2a73fbe54f64dc42aefcaca29b4c985a73b419c5f605c0e758ff549d402e6c5978be260db5"),
    operands: &[
        Input(I32),
        Input(I32),
        Input(I32),
        Output(I32),
        Output(I32),
    ],
    validate: validate_idx_pack1,
};

pub(super) const DSA_IDX_PACK2: Kernel = Kernel {
    file: "dsa_idx_pack2_gaudi2.o",
    pin: pin("07371eb7f6e55db8482cc690329aa88cdced75f0481b6229ed348f4ff4e1d3c7adf6bb064f3c8165b0a300deff970501"),
    operands: &[Input(I32), Input(I32), Input(I32), Output(I32)],
    validate: validate_idx_pack2,
};

pub(super) const DSA_KV_WRITE_FP8: Kernel = Kernel {
    file: "dsa_kv_write_fp8_gaudi2.o",
    pin: pin("44b5788313b3248c657821e3fe4c2e7cd4a21cc0ba09ed54e2454461d6fd459070128cc0763313a82f3672df2036a2d8"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(Fp8_143),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_kv_write_fp8,
};

pub(super) const DSA_KV_WRITE_BF16: Kernel = Kernel {
    file: "dsa_kv_write_bf16_gaudi2.o",
    pin: pin("1c76e501c785bb7f840deab29f8152e88aeca32a4ab23abafefcf26250eb8192b9c89ab4ad83306c6aaa2cbb2c351f77"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_kv_write_bf16,
};

pub(super) const DSA_GATHER_FP8: Kernel = Kernel {
    file: "dsa_gather_fp8_gaudi2.o",
    pin: pin("5fa43927e9c7b0404d86d2d5116c07684abefe472a5912cdef53a723dce27c37af7787988c6600b35da63120fa3c71e2"),
    operands: &[
        Input(Fp8_143),
        Input(Fp8_143),
        Input(F32),
        Input(I32),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_gather_fp8,
};

pub(super) const DSA_GATHER_BF16: Kernel = Kernel {
    file: "dsa_gather_bf16_gaudi2.o",
    pin: pin("e4ea3b7c103b244ebb8aaf88ba9a311f596a7977ca0df8f3a436617357fe03ff4e480e6ad1fd4064830c271748b934da"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(I32),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_gather_bf16,
};

pub(super) const DSA_SOFTMAX: Kernel = Kernel {
    file: "dsa_softmax_gaudi2.o",
    pin: pin("0b4031bd6717bc016c4a4e79aac4e4009792de8e0af5df614d253390236e32c4d7b0d3387f5cf30f5bc80f674c7345b0"),
    operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
    validate: validate_softmax,
};

pub(super) const DSA_OUT: Kernel = Kernel {
    file: "dsa_out_gaudi2.o",
    pin: pin("381efa0d84667d356065f45b95196f56f7f24f0b5a04e122a4e2bfd5fa3980f79bd29555bb18fb248a3c170a5da8a5db"),
    operands: &[Input(F32), Input(F32), Output(Bf16)],
    validate: validate_out,
};

pub(super) const DSA_SOFTMAX_LINEAR: Kernel = Kernel {
    file: "dsa_softmax_linear_gaudi2.o",
    pin: pin("bcfc471c6cc092dae273bb4d639f76ffc3e8360748964db38d1dd8645dd1dc727f8ca08a81f01db718157c5b9b25dedc"),
    operands: &[Input(F32), Input(I32), Output(Bf16), Output(F32)],
    validate: validate_softmax_linear,
};

pub(super) const DSA_KV_UNPACK_BF16: Kernel = Kernel {
    file: "dsa_kv_unpack_bf16_gaudi2.o",
    pin: pin("324645b8c94a7f1cf589020571c11ba3313f6031c5e3cf013528231fcb01f8505847af42a667ec8760a3434429dde481"),
    operands: &[
        Input(Fp8_143),
        Input(Fp8_143),
        Input(F32),
        Input(I32),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_kv_unpack_bf16,
};

pub(super) const DSA_KV_ZERO_TAIL_BF16: Kernel = Kernel {
    file: "dsa_kv_zero_tail_bf16_gaudi2.o",
    pin: pin("e561b47a2cf96eb6c51986b23ac7ccc646e4ebc2985ed88cf2b7cf4b0deee96064cf9455ac7096e8ef9bd7768197520a"),
    operands: &[Input(I32), Output(Bf16), Output(Bf16)],
    validate: validate_kv_zero_tail_bf16,
};

pub(super) const DSA_Q_QUANT_FP8: Kernel = Kernel {
    file: "dsa_q_quant_fp8_gaudi2.o",
    pin: pin("c482a0ef194440348928e5fe692ed63eceea8d71e9081b61fef071e9bd0eefe89195f97ad99a0503e83ecce83f3c0916"),
    operands: &[Input(Bf16), Output(Fp8_143), Output(F32)],
    validate: validate_q_quant_fp8,
};

pub(super) const DSA_GATHER_FP8_MME: Kernel = Kernel {
    file: "dsa_gather_fp8_mme_gaudi2.o",
    pin: pin("7c9f38a1d1a3faafccffc24721f8b251d40b10a993aa7adbb38ecb34072a1a371daaa9b124ec31cbf43aad1bd4689829"),
    operands: &[
        Input(Fp8_143),
        Input(Fp8_143),
        Input(F32),
        Input(I32),
        Output(Fp8_143),
        Output(Fp8_143),
        Output(F32),
        Output(F32),
    ],
    validate: validate_gather_fp8_mme,
};

pub(super) const DSA_KV_REPACK_FP8: Kernel = Kernel {
    file: "dsa_kv_repack_fp8_gaudi2.o",
    pin: pin("8b6f1a02b6ad04576834060009ef428439b95638a8d957a67517f69b2ae0cc9aec176c4fd019029d418f71a7f6452759"),
    operands: &[
        Input(Fp8_143),
        Input(Fp8_143),
        Input(F32),
        Input(I32),
        Output(Fp8_143),
        Output(Fp8_143),
        Output(F32),
        Output(F32),
    ],
    validate: validate_kv_repack_fp8,
};

pub(super) const DSA_SOFTMAX_FP8: Kernel = Kernel {
    file: "dsa_softmax_fp8_gaudi2.o",
    pin: pin("ca4414476945fb2e5d98edc2c109fc344452b07cad1d761a0b105ae84b4442d6fb5237be5c0c5d6f2cbe20f5795bad7c"),
    operands: &[
        Input(F32),
        Input(I32),
        Input(F32),
        Input(F32),
        Input(F32),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_softmax_fp8,
};

pub(super) const DSA_SOFTMAX_MASKED_BF16: Kernel = Kernel {
    file: "dsa_softmax_masked_bf16_gaudi2.o",
    pin: pin("6eaaffb70f4e6b1463890ee90a77e4cc1815ca2ee34f13be07dcf2281f51fdc758b65bf7f634649b514f75b15aff04b0"),
    operands: &[
        Input(F32),
        Input(I32),
        Input(I32),
        Output(Bf16),
        Output(F32),
    ],
    validate: validate_softmax_masked_bf16,
};

pub(super) const DSA_SOFTMAX_MASKED_FP8: Kernel = Kernel {
    file: "dsa_softmax_masked_fp8_gaudi2.o",
    pin: pin("0fdb14e841cefbc00d81d6369c6e59d41b415ac2a1786447f599bb7c5db485eaec406c593923d915c700f07696cc5c4c"),
    operands: &[
        Input(F32),
        Input(I32),
        Input(I32),
        Input(F32),
        Input(F32),
        Input(F32),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_softmax_masked_fp8,
};

/// The file and the pin of every kernel of this file, for Rapid. It learns the shapes of each from
/// the control bind and applies them again at a replacement launch.
#[cfg(feature = "rapid-stage")]
pub(crate) fn rapid_pins() -> Vec<(&'static str, [u8; 48])> {
    [
        DSA_LAYERNORM, DSA_IDX_PREP_FP8, DSA_IDX_PREP_BF16, DSA_IDX_SCORE_FP8, DSA_IDX_SCORE_RAW16,
        DSA_IDX_SCORE_BF16, DSA_IDX_SELECT, DSA_IDX_STREAM_SCORE, DSA_IDX_STREAM_SEL,
        DSA_IDX_STREAM_PACK, DSA_IDX_PACK0, DSA_IDX_PACK1, DSA_IDX_PACK2, DSA_KV_WRITE_FP8,
        DSA_KV_WRITE_BF16, DSA_GATHER_FP8, DSA_GATHER_BF16, DSA_SOFTMAX, DSA_OUT,
        DSA_SOFTMAX_LINEAR, DSA_KV_UNPACK_BF16, DSA_KV_ZERO_TAIL_BF16, DSA_Q_QUANT_FP8,
        DSA_GATHER_FP8_MME, DSA_KV_REPACK_FP8, DSA_SOFTMAX_FP8, DSA_SOFTMAX_MASKED_BF16,
        DSA_SOFTMAX_MASKED_FP8,
    ]
    .into_iter()
    .map(|k| (k.file, k.pin))
    .collect()
}

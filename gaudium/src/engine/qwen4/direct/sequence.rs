//! Qwen4-35B-A3B, one BF16 decode row, one 4096-token KV chunk. Slots
//! follow graphs.rs in order, including unused K=0 checkpoint outputs.
//! The owner must keep zero_slot at 0, cursor in 0..4096 and the four
//! attention caches live across steps. Tensor descriptors cannot check data.
use super::{
    abi::{grid, program},
    experts::ONE,
    Program,
};
use g2cf_exec::tpc::{
    Element::{Bf16, F32, I32},
    Operand::{Input, Output},
};

pub(super) fn contract(guid: &str) -> Option<Program> {
    // GC scalar order and grids come from gdn_glue.cpp and st_glue.cpp (f32v).
    Some(match guid {
        // Four interleaved 128-channel blocks per box, K16R2 slotted decode.
        "gaudium_gdn_prep" => program!(
            "gdn_prepsd_k16r2_gaudi2.o",
            "07d477acb8b40fd1c7e128605ab4accf178b8d0455fc7e0edc413b3de7eb948cf1d65d917476def7255609bcb71de7e4",
            grid([64, 1], 4), [1, 0],
            Input(Bf16) => [12288, 1],
            Input(F32) => [8192, 4],
            Input(F32) => [8192, 3, 1],
            Input(F32) => [8192],
            Input(I32) => [1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [8192, 3],
            Output(F32) => [8192, 3, 1],
        ),
        "gaudium_gdn_gate" => program!(
            "gdn_gate_gaudi2.o",
            "6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03",
            ONE, [1],
            Input(Bf16) => [128, 1],
            Input(F32) => [64],
            Input(F32) => [64],
            Output(F32) => [64, 1],
            Output(F32) => [64, 1],
        ),
        // BC0 broadcasts lane zero of each gate load at h < 32. Excess
        // LD_TNSR lanes receive padding (Tier B, Intel TPC Programming
        // Model v1.24, TPC Program Inputs/Outputs). Keep all 64 elements.
        "gaudium_gdn_f32v" => program!(
            "gdn_f32v_gaudi2.o",
            "962fb6d8ddf1122c8217d73aa7b32667763477a6fc63c0bfd2d6a01f05cb930b398d1f0d80c956377159ac3b3a9d024c",
            grid([32, 1], 2), [1, 0],
            Input(F32) => [64, 256, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [128, 32, 1],
            Input(F32) => [64, 1],
            Input(F32) => [64, 1],
            Input(I32) => [1],
            Output(F32) => [128, 32, 1],
            Output(F32) => [64, 256, 32],
            Output(F32) => [64, 256, 32, 1],
        ),
        "gaudium_gdn_post" => program!(
            "gdn_postd_k16r2s_gaudi2.o",
            "69f218cdde89803062c96b190494495d834f1bf3d51359956d730e72117da8acb4891d32fcf505c6788812d4fc166bcb",
            grid([32, 1], 2), [1, 1 << 10], // sigmoid gate
            Input(F32) => [128, 32, 1],
            Input(Bf16) => [12288, 1],
            Input(F32) => [128],
            Output(Bf16) => [4096, 1],
        ),
        "gaudium_ple_gate" => program!(
            "ple_gate_gaudi2.o",
            "eff13bcb965110e7ebd0db86b5760dff9e6f047466e8baac1a5a26f2f952043011c1bf4cef5854624a1d68520b0130f6",
            grid([4, 1], 1), [2048, 0x3cb5_04f3], // HID, 1/sqrtf(HID)
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [2048, 1],
            Output(Bf16) => [8192, 1],
        ),
        "gaudium_ple_conv" => program!(
            "ple_conv_gaudi2.o",
            "420a65b3b8616e2a0bccba0620cbe3acb52dbcdb8587186986cd098a96945a19767acd0cef22cbc6295c521f73e323fd",
            grid([64, 1], 4), [1, 0],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [8192, 1],
            Input(F32) => [8192, 9, 1],
            Input(F32) => [8192, 4],
            Input(I32) => [1],
            Output(Bf16) => [8192, 1],
            Output(F32) => [8192, 9, 1],
            Output(F32) => [8192, 9],
        ),
        // 16 Q heads and two KV heads. The two cache outputs update one
        // position per head, preserving the other 4095 positions.
        "gaudium_attn_prep" => program!(
            "attn_prep_g2q8_gaudi2.o",
            "b0aee66178ded6d4ce0f48772a9747e5ecc51ee9afb01a4c52a562fa771d1259d706b27eceef6c7fa65e94a7723ee6ee",
            grid([18, 1], 1), [1, 0, 1, 4096],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [512, 1],
            Input(Bf16) => [512, 1],
            Input(F32) => [256],
            Input(F32) => [256],
            Input(F32) => [128, 4096],
            Input(F32) => [128, 4096],
            Input(I32) => [1],
            Output(Bf16) => [256, 8, 2],
            Output(Bf16) => [256, 4096, 2],
            Output(Bf16) => [256, 4096, 2],
        ),
        // Every fourth position reads the three older ikcache rows
        // and updates exactly one of 1024 block keys.
        "gaudium_qsa_prep" => program!(
            "qsa_prep_gaudi2.o",
            "75bcff449f9a8487c5eb6823abefc3ba359e476ec76d7bbb3bcdcd2575148eca3619fb46f2515dfff7a143ff6b0e9e7a",
            ONE, [0],
            Input(Bf16) => [640, 1],
            Input(F32) => [128],
            Input(F32) => [128],
            Input(F32) => [128, 4096],
            Input(F32) => [128, 4096],
            Input(I32) => [1],
            Output(Bf16) => [128, 4],
            Output(Bf16) => [128, 4096],
            Output(Bf16) => [128, 1024],
        ),
        "gaudium_qsa_score" => program!(
            "qsa_score_gaudi2.o",
            "1696a72d95a419567cabd8a74a42dacde2a4e58bb70769f753f32ee83c077f51ebc223a3221c52974df4ce6abc81b165",
            ONE, [0, 0, 512],
            Input(F32) => [1024, 4],
            Input(I32) => [1],
            Input(I32) => [1],
            Output(F32) => [1024, 1],
        ),
        // Mode 0 skips dense rows. In sparse rows 1024 blocks fit in two
        // selection vectors and one 2048-bit bitmap, read only by gather.
        "gaudium_qsa_select" => program!(
            "qsa_selectb_gaudi2.o",
            "10f92e20150c98c988c8752c6e6197846af6f52683fda81cd1442825e4f09af3c38ac7aacc83936aa735bfc6c6ed6b4d",
            ONE, [0, 0, 512],
            Input(F32) => [1024, 1],
            Input(I32) => [1],
            Input(I32) => [1],
            Output(I32) => [64, 2, 1],
            Output(I32) => [64, 1, 1],
        ),
        // NS=24 rank slices of 512 four-token blocks plus the tail.
        // A full extra 128-slot vector keeps VPERM inside the allocation.
        "gaudium_qsa_gather" => program!(
            "qsa_gather_gaudi2.o",
            "a623d324db52d974fd99809fca86ea24a5b3a727005d6c84a5692d52a00b72ff40cd585b851d7b6047a359dde3e991b4",
            grid([1, 24], 1), [1, 0, 512, 24, 12],
            Input(Bf16) => [256, 8, 2],
            Input(Bf16) => [256, 4096, 2],
            Input(Bf16) => [256, 4096, 2],
            Input(I32) => [64, 1, 1],
            Input(I32) => [1],
            Output(Bf16) => [256, 8, 2],
            Output(Bf16) => [256, 2176, 2],
            Output(Bf16) => [256, 2176, 2],
        ),
        "gaudium_qsa_sp_softmax" => program!(
            "qsa_sp_softmax_gaudi2.o",
            "3e0f641edc9e3b7618d6474eed70afe5b2ea58ea8add36687aefc22fc8c5f7277f1be290a726361ba370e52475bc30f0",
            grid([16, 1], 1), [1, 0, 512],
            Input(F32) => [2176, 8, 2],
            Input(I32) => [1],
            Output(Bf16) => [2176, 8, 2],
            Output(F32) => [64, 2, 8, 2],
        ),
        "gaudium_qsa_sp_out" => program!(
            "qsa_sp_out_gaudi2.o",
            "961747b6eb6d55ff62f9098bb49c8e50a119f0ba31251bed086c6005da892ae1244724d7a41694f49ad6b397404cfb5d",
            grid([8, 2], 1), [1, 0, 0],
            Input(F32) => [256, 8, 2],
            Input(F32) => [64, 2, 8, 2],
            Input(I32) => [1],
            Output(F32) => [256, 8, 2],
        ),
        "gaudium_attn_post_f32" => program!(
            "attn_post_f32_g2q8_gaudi2.o",
            "cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1",
            grid([16, 1], 1), [1],
            Input(F32) => [256, 8, 2],
            Input(Bf16) => [8192, 1],
            Output(Bf16) => [4096, 1],
        ),
        _ => return None,
    })
}

fn validate_ctx_tpc(
    args: &[g2cf_exec::tpc::Tensor],
    _scalars: &[u32],
    _space: &g2cf_exec::tpc::IndexSpace,
) -> Result<(), g2cf_exec::packets::PacketError> {
    for arg in args {
        if !arg.buffer.address().is_multiple_of(g2cf_exec::arena::CACHE_LINE)
            || arg.buffer.bytes() == 0
        {
            return Err(g2cf_exec::packets::PacketError::Job);
        }
    }
    Ok(())
}

/// Multi-chunk context-aware contract for Qwen4 Direct-SCAL (`lmax = 4096 * nch`, up to 1,048,576).
pub(super) fn contract_ctx(guid: &str, lmax: u64) -> Option<Program> {
    if lmax == 4096 {
        return contract(guid);
    }
    if !(4096..=1_048_576).contains(&lmax) || !lmax.is_multiple_of(4096) {
        return None;
    }
    let nch = (lmax / 4096) as u32;
    let base = contract(guid)?;
    match guid {
        "gaudium_attn_prep" => {
            let scalars: &'static [u32] = Box::leak(Box::new([1u32, 0, nch, 4096]));
            Some(Program {
                file: base.file,
                spec: g2cf_exec::tpc::KernelSpec {
                    text_sha384: base.spec.text_sha384,
                    operands: base.spec.operands,
                    scalar_words: scalars.len(),
                    validate: validate_ctx_tpc,
                },
                scalars,
                space: base.space,
            })
        }
        "gaudium_qsa_prep"
        | "gaudium_qsa_score"
        | "gaudium_qsa_select"
        | "gaudium_qsa_gather" => Some(Program {
            file: base.file,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: base.spec.text_sha384,
                operands: base.spec.operands,
                scalar_words: base.scalars.len(),
                validate: validate_ctx_tpc,
            },
            scalars: base.scalars,
            space: base.space,
        }),
        _ => Some(base),
    }
}

#[cfg(test)]
mod tests;

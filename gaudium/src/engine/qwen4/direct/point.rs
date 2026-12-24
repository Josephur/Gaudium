//! BF16 Qwen4-35B-A3B single-token point operations. Inputs precede outputs.
//! The owner validates the input token, fences the route producer and binds
//! both compact projections to the same eight active slots in router order.
use super::{
    abi::{grid, program},
    experts::ONE,
    Program,
};
use g2cf_exec::tpc::{
    Element::{Bf16, Fp8_143, F32, I32, U32},
    Operand::{Input, Output},
};

pub(super) const PLAN: &str = "direct_wave_plan_gaudi2.o";
pub(super) const SLICE: g2cf_exec::tpc::U32Slice = g2cf_exec::tpc::U32Slice {
    output: 2,
    offset_scalar: 0,
    words: 16,
};

// TODO(rusty-bends-overhaul): A single point stores exactly two eight-word
// intervals. The prefix in the aligned firmware view remains read-only.
fn validate_plan(
    args: &[g2cf_exec::tpc::Tensor],
    scalars: &[u32],
    space: &g2cf_exec::tpc::IndexSpace,
) -> Result<(), g2cf_exec::packets::PacketError> {
    use g2cf_exec::{packets::PacketError, tpc::Tensor};
    let [offset] = scalars else {
        return Err(PacketError::Job);
    };
    if *offset >= 32 || *space != ONE || args.len() != 4 {
        return Err(PacketError::Job);
    }
    let lengths = [offset + SLICE.words];
    for (t, dims) in args.iter().zip([&[8, 1][..], &[8, 1], &lengths, &[8]]) {
        if !t
            .buffer
            .address()
            .is_multiple_of(g2cf_exec::arena::CACHE_LINE)
            || t.buffer.bytes() != 4 * u64::from(dims[0])
            || *t != Tensor::dense(t.buffer, dims)?
        {
            return Err(PacketError::Job);
        }
    }
    Ok(())
}

/// Rows of the token table with those of pictures behind it ([`super::planner::PLACED_ROWS`]).
pub(super) const TABLE_ROWS: u32 = 248_320 + super::planner::PLACED_ROWS as u32;

/// The token lookup of a step on the layout of a load: an ID from the vocabulary on is a row that
/// the host wrote behind the table.
pub(super) fn lookup() -> Program {
    program!(
        "direct_embedp_gaudi2.o",
        "4e5c1d4124fa58ee843b61901c73aaafbd49f085b0f7c9643ac13810b9c6bb8ff95590c89ff057a7652ccd37d0741fe5",
        grid([16, 1], 1), [],
        Input(Bf16) => [2048, TABLE_ROWS],
        Input(I32) => [1],
        Output(Bf16) => [8192, 1],
    )
}

pub(super) fn contract(guid: &str) -> Option<Program> {
    Some(match guid {
        // The only output is hc_expand's R0. No x0 or separate concat.
        "gather_fwd_bf16" => program!(
            "direct_embed_gaudi2.o",
            "bc27a1393a2b2d7051d00215e46c78b3c0e893919f002de0854bae302aed4a7ebbb9e7f97248201e361675fe9e9a317d",
            grid([16, 1], 1), [],
            Input(Bf16) => [2048, 248320],
            Input(I32) => [1],
            Output(Bf16) => [8192, 1],
        ),
        // Match the BF16 exponential, denominator, reciprocal and product.
        "silu_fwd_bf16" => program!(
            "direct_silu_gaudi2.o",
            "22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5",
            grid([2, 1], 1), [],
            Input(Bf16) => [256, 1],
            Output(Bf16) => [256, 1],
        ),
        // Shared-gate variant, K=8 and routed-only flag. The dense table
        // is unused. Keep the full ABI, including the shared FP32 slot.
        "gaudium_moe_route" => program!(
            "moe_routesg_gaudi2.o",
            "e9bbb7d7af7b4dba802b99ec6197b386a964f11329e4873bc3a8f17090b21032dd06353806d42d9c6e6d30c50b97b129",
            ONE, [8, 1],
            Input(Bf16) => [256, 1],
            Input(Bf16) => [1, 1],
            Output(I32) => [8, 1],
            Output(F32) => [8, 1],
            Output(Bf16) => [256, 1],
            Output(F32) => [192, 2, 1],
            Output(Bf16) => [8, 1],
        ),
        // One 512-channel shared block reads rw2[128,0,0] (first = 256).
        "gaudium_moe_act" => program!(
            "moe_act_gaudi2.o",
            "d5196a5458272b725ea8f970d58120f7abc07db47bb7d0e500c936a6afe622b203be848b3c19fd301cc3d87975ee811f",
            ONE, [512, 256],
            Input(Bf16) => [512, 1],
            Input(Bf16) => [512, 1],
            Input(F32) => [192, 2, 1],
            Output(Bf16) => [512, 1],
        ),
        // The FP8 form folds the per-channel W_gate / W_up scales into the
        // activation and casts it for the W_down product.
        "gaudium_moe_act_fp8" => program!(
            "moe_act_fp8_gaudi2.o",
            "e906d2f4256c21e94d248353b0c5cd557f0143a99445ba1106a6ace4a773aeca947cd88e9a7892b4b3c0c274e4bcae1a",
            ONE, [512, 256],
            Input(Bf16) => [512, 1],
            Input(Bf16) => [512, 1],
            Input(F32) => [192, 2, 1],
            Input(F32) => [512],
            Input(F32) => [512],
            Input(F32) => [1],
            Output(Fp8_143) => [512, 1],
        ),
        // The hyper-connection combine of an FP8 W_o product. The pre-folded
        // per-channel W_o scale (lane256 order) dequantizes the block input.
        "gaudium_hc_comb_norm_fp8" => program!(
            "hc_comb_norm_fp8_gaudi2.o",
            "be1f97a64b656f7daa899a5c0ba59e6baf4e9e31bb49fee380aa6b6dc545cdb0afd65f771b59077366330a91895cbbc9",
            grid([4, 1], 1), [2048, 4],
            Input(Bf16) => [8192, 1],
            Input(Bf16) => [2048, 1],
            Input(Bf16) => [4, 1],
            Input(Bf16) => [2048, 4],
            Input(F32) => [2048],
            Output(Bf16) => [8192, 1],
            Output(Bf16) => [8192, 1],
        ),
        // Omit meta and rtr_in. Replace rtr_out with the two adjacent
        // eight-word compact runs (W12 then W3) in one aligned HBM view.
        "gaudium_moe_wave_plan" => Program {
            file: PLAN,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: super::abi::pin("95845a76afcba4641e4c2082e1824a3662bc0476002765ab42548c2cee2a0d69c914b6430d3e25a193da962ce749061f"),
                operands: &[Input(I32), Output(I32), Output(U32), Output(I32)],
                scalar_words: 1,
                validate: validate_plan,
            },
            space: ONE,
            scalars: &[0],
        },
        "gaudium_moe_mgather" => program!(
            super::rows::GATHER,
            super::rows::GATHER_TEXT,
            ONE, [8],
            Input(Bf16) => [2048, 1],
            Input(I32) => [8, 1],
            Output(Bf16) => [2048, 8],
        ),
        // The complete BF16 column, with lowest token ID winning ties.
        "argmax_fwd_bf16" => program!(
            "ga_argmax_gaudi2.o",
            "4239fad17da1f63faa088212d7c8e70e0821a12220f489f53ea5de0197f3f788383791373426793d715f7f9e71870ac7",
            ONE, [],
            Input(Bf16) => [248320, 1],
            Output(I32) => [1, 1],
        ),
        _ => return None,
    })
}

pub(super) mod rows;

#[cfg(test)]
mod tests;

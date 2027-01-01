//! Pinned Direct-SCAL TPC kernel catalog for MXFP4 experts, NemoChonk routing,
//! clamped squared-ReLU activation, S-stream wide residuals (BF16 & FP8), and reused shared steps
//! (`ik_w4_plan`, `ik_w4_comb`, `ga_rmsnorm`, `direct_df_embed`, `direct_df_add`).
//!
//! Every `.o` text is authenticated against its SHA-384 `.text` pin before staging,
//! and every launch checks dense cache-line-aligned operands, non-overlapping outputs,
//! exact scalar word counts, and a 1..=24-core Gaudi 2 index space.

use crate::engine::{
    direct_abi::{pin, worker_count, TableKernel, TableKernels},
    w4::W4TiledExtents,
};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::PacketError,
    runtime::dag::DagBinder,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32, U32, U8},
        IndexSpace, Launch,
        Operand::{self, Input, Output},
        Tensor,
    },
};

mod contracts;
mod contracts_v2;
mod contracts_wave;
mod spaces;
#[cfg(test)]
mod tests;
use self::{contracts::*, contracts_v2::*, contracts_wave::*};
pub(crate) use self::spaces::*;

/// Abstraction over live [`DagBinder`]+[`TableKernels`] and offline host-test kernel launchers
/// so block lowering runs through identical code in card execution and host DAG verification.
pub trait KernelLauncher {
    /// Reserved bank capacities when the same program also streams packed matrices.
    /// Additional logical operations introduced by packed lowering in the current group.
    fn unpack_nodes(&self, _nodes: &[g2cf_exec::packets::dag::Node]) -> usize { 0 }
    fn unpack_banks(&self) -> Option<[Span; 2]> { None }

    fn launch(
        &self,
        kernel: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch, String>;
}

/// Live card-session kernel launcher backed by staged [`TableKernels`].
pub struct SessionLauncher<'a, 'k> {
    pub binder: &'a DagBinder<'a>,
    pub kernels: &'a TableKernels<'k>,
}

impl KernelLauncher for SessionLauncher<'_, '_> {
    fn launch(
        &self,
        kernel: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch, String> {
        self.kernels
            .launch(self.binder, kernel.idx(), views, scalars, space)
            .map_err(|e| e.to_string())
    }
}

pub(crate) struct HostLauncher<'a> {
    pub buffers: &'a [Span],
    pub code_base: Span,
    pub auth: &'a [g2cf_exec::tpc::Authenticated<'a>],
}

impl KernelLauncher for HostLauncher<'_> {
    fn launch(
        &self,
        kernel: K,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch, String> {
        use g2cf_exec::tpc::{Cache, KERNEL_BYTES};
        let i = kernel.idx();
        let tensors = views
            .iter()
            .map(|&(span, dims)| Tensor::dense(span, dims))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("{}: {e}", kernel.file()))?;
        let win = self
            .code_base
            .subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)
            .map_err(|e| e.to_string())?;
        self.auth[i]
            .launch(self.buffers, win, &tensors, scalars, space, Cache::Prefetch)
            .map_err(|e| format!("host launch {}: {e:?}", kernel.file()))
    }
}

/// Pinned Direct-SCAL TPC kernels used by NemoChonk expert, dense, residual, MTP, and head blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(usize)]
pub enum K {
    /// Bit-exact MXFP4 unpack (contiguous `e_base..e_base+U`) -> BF16 `BLayout::Kn` `{N/P, K, U, P}`.
    Mxfp4Deq = 0,
    /// Bit-exact MXFP4 unpack (indexed `who[u]`) -> BF16 `BLayout::Kn` `{N/P, K, U, P}`.
    Mxfp4DeqSel = 1,
    /// Direct TPC MXFP4 x BF16 `w1` GEMV with fused clamped squared-ReLU.
    Mxfp4MvW1 = 2,
    /// Direct TPC MXFP4 x BF16 `w2` GEMV -> deinterleaved FP32 for `ik_w4_comb`.
    Mxfp4MvW2 = 3,
    /// NemoChonk top-K sigmoid router with score- or logit-space load-balancing bias.
    NcRoute = 4,
    /// Fused `T == 1` router emitting the `ik_w4_plan` dispatch table directly.
    NcRouteP = 5,
    /// Clamped squared-ReLU activation (`bf16 -> bf16`, NaN preserved).
    NcRelu2 = 6,
    /// Broadcast token embeddings into `S` wide residual streams (`{H, T} -> {H, S, T}`).
    NcWresInit = 7,
    /// Wide-residual sigmoid read + RMSNorm (`{H, S, T} -> {H, T}` BF16).
    NcWresReadNorm = 8,
    /// Wide-residual retention decay + weighted write (`streams_in -> streams_out`).
    NcWresWrite = 9,
    /// Wide-residual retention decay + summed dual update (`u_routed + u_shared`).
    NcWresWrite2 = 10,
    /// Reused shared dispatch planner from Inkling 2 (`ids -> plan`, `K <= 12, E <= 512`).
    IkW4Plan = 11,
    /// Reused shared weighted expert combine from Inkling 2 (`f32 deinterleaved -> bf16`).
    IkW4Comb = 12,
    /// Reused deterministic plain-weight RMSNorm (`routed_expert_norm`, final norm, MTP norms).
    GaRmsNorm = 13,
    /// Reused token embedding gather (`{H, V}, {T} -> {H, T}`).
    Embed = 14,
    /// Wide-residual sigmoid read + RMSNorm + dynamic power-of-two FP8-143 quantization.
    NcWresReadNormFp8 = 15,
    /// Descale raw FP8 GEMM (`s_w1 * s_x`), clamped ReLU^2, and dynamic power-of-two FP8-143 quant.
    NcRelu2Fp8 = 16,
    /// Wide-residual write taking raw FP8 GEMM output scaled by `s_w * s_a`.
    NcWresWriteS = 17,
    /// Wide-residual write2 summing unscaled `u_routed` + FP8-scaled `extra_raw * s_w * s_a`.
    NcWresWrite2S = 18,
    /// Reused elementwise BF16 addition (`direct_df_add_gaudi2.o`) for single-stream MTP residuals.
    Bf16Add = 19,
    /// Two-piece clamped squared-ReLU joining `{N/2, T}` + `{N/2, T}` -> `{N, T}` BF16.
    NcRelu2P2 = 20,
    /// Single-core wave-packed router & CompactTrain route-word publisher (`T <= 64`, `E <= 512`).
    NcWavePlan = 21,
    /// Multi-core histogram pass (`-DCOUNT`) for wide wave-packed routing (`T > 64`).
    NcWaveCount = 22,
    /// Exclusive prefix-sum pass (`-DSUM`) over per-core histograms (`E <= 512`).
    NcWaveSum = 23,
    /// Multi-core placement & wave/route-word publisher (`-DPLACE`, `T > 64`).
    NcWavePlace = 24,
    /// Reused shared row gather (`moe_mgather_gaudi2.o`, `{H, T} + pos{K, T} -> {H, R}`).
    MoeMgather = 25,
    /// Reused shared pieced combine (`direct_mcomb_pieces_gaudi2.o`, `{H/P, R, P} -> {H, T}`).
    DirectMcombPieces = 26,
    /// Dead-channel-compacted MXFP4 `w1` unpack (`{256, K/2, total_tiles} -> {N_live/P, K, U, P}`).
    Mxfp4DeqW1Live = 27,
    /// Dead-channel-compacted MXFP4 `w2` unpack (`{256, total_pairs, NT2} -> {N/P, d_exp_live, U, P}`).
    Mxfp4DeqW2Live = 28,
    /// V2 4-VPU-op living-row MXFP4 -> FP8-143 `w1` unpack (`BLayout::Kn` SRAM/HBM bank).
    V2DeqFp8W1 = 29,
    /// V2 4-VPU-op living-column MXFP4 -> FP8-143 `w2` unpack (`BLayout::Kn` SRAM/HBM bank).
    V2DeqFp8W2 = 30,
    /// V2 grouped 2-row BF16-exact FP8-143 activation split (`z_bf16 -> a_fp8, s_x`).
    V2Split2Row = 31,
    /// V2 batched recombine + `R1*S_x` + clamped ReLU^2 + 2-row FP8-143 split (`h_f32 -> a2_fp8, s_a`).
    V2Relu2Split = 32,
    /// V2 fixed ascending-expert-ID 2-row FP32 combine (`y_f32 -> y_lat` BF16).
    V2Comb2Row = 33,
    /// V2 device-side ascending-ID router & compact `slot_meta` builder (`T <= 64`, 1 core).
    V2RoutePlan = 34,
    /// V2 24-core Pass 1 histogram + ascending `rw_sorted` publisher (`T > 64`, paired with `NcWaveSum`).
    V2PlanCount = 35,
    /// V2 24-core Pass 3 `row_map` / `slot_map` / `slot_meta` publisher (`T > 64`, after `NcWaveSum`).
    V2PlanPlace = 36,
    V2CopyFp8W1 = 37,
    V2CopyFp8W2 = 38,
    /// Dynamic per-row BF16 -> FP8-E4M3-143 quantization (`{K, T}` -> `{K, T}` + `{64, T}` scale).
    NcBf16ToFp8Row = 39,
    /// Single-pass FP8 GEMM output descale (`raw * weight_scale * row_scale[0, r]` -> BF16).
    NcFp8DescaleBf16 = 40,
    /// V2 1-core ascending-ID router + `slot_meta` + `CompactTrain` route-word publisher (`T <= 64`).
    V2RoutePlanR = 41,
    /// V2 24-core Pass 3 `row_map` / `slot_map` / `slot_meta` + `CompactTrain` route-word publisher (`T > 64`).
    V2PlanPlaceR = 42,
}

impl K {
    pub(crate) const fn idx(self) -> usize {
        self as usize
    }

    pub(crate) const fn file(self) -> &'static str {
        DEFS[self as usize].file
    }
}

type Contract = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>;

const fn def(
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    scalars: usize,
    validate: Contract,
) -> TableKernel {
    TableKernel { file, pin, operands, scalars, validate }
}

/// Bit 30 of `mxfp4_deq*` (`P_packed`) and `mxfp4_mv_*` (`KT_packed`): set ONLY when the host
/// loader verified at upload that every UE8M0 scale byte in the pool lies in `[2, 252]`, enabling
/// the zero-scalar-load pure-vector decode path while remaining bit-exact across all
/// `16 * 251 = 4,016` normal `(code, scale)` pairs (including `-0.0 = 0x8000`).
pub(crate) const MXFP4_FAST_NORMAL_FLAG: u32 = 1 << 30;

/// Bit 31 of `mxfp4_deq*` (`P_packed`), valid only with [`MXFP4_FAST_NORMAL_FLAG`]: skips the
/// 1-op `-0.0` (`0x8000`) sign restoration on E2M1 code 8 after `v_bf16_mul_b` (emitting `+0.0`
/// instead of `-0.0`, saving 2 VPU ops per 256-BF16 column -> 11 VPU ops/col).
///
/// Why this cannot change any Gaudi 2 MME BF16 GEMM result (Evidence B: `coral-sim`
/// `fma_mul_add_tree_bf16_N8_K26_add_C_before_norm` in RNE, plus Evidence A on real HL-225
/// silicon): the MME BF16 dot-product tree initializes its FP32 accumulator to `+0.0` (`0x00000000`).
/// For every finite activation `x_k`, `x_k * (-0.0)` is `±0.0`; if any term is non-zero, `±0.0`
/// addends cannot alter value or sign; if non-zero terms cancel, `(+a) + (-a) = +0.0` in RNE;
/// if all `K` products are `-0.0`, `(+0.0) + (-0.0) = +0.0` in RNE. For `±Inf`/`NaN`, both `±0.0`
/// yield `qNaN`. Downstream consumers (`nc_relu2`, `ik_w4_comb`/`direct_mcomb_pieces`, `ga_rmsnorm`)
/// never distinguish `±0.0` either.
// TODO(proof #1217): MXFP4_MME_ZERO_FLAG is only passed to mxfp4_deq* when bit 30
// (all scales in [2, 252]) is also set and the unpacked BF16 buffer is consumed solely by MME BF16 GEMM.
pub(crate) const MXFP4_MME_ZERO_FLAG: u32 = 1 << 31;

/// Pinned SHA-384 `.text` digests (`tpc-clang 2.7.33 -march=gaudi2 -O2`, matching `kernels/tpc/kernels.mk`).
pub(crate) const DEFS: [TableKernel; 43] = [
    def(
        "mxfp4_deq_gaudi2.o",
        pin("ebb1e4596ed34b01c43b66e05ddf7239748a7b4a18a55eeb8bf9daf9f75f525e0741f79af28b0b4429eb7d851b796661"),
        &[Input(U8), Input(U8), Input(U8), Output(Bf16)],
        2,
        validate_deq::<3, 1>,
    ),
    def(
        "mxfp4_deq_sel_gaudi2.o",
        pin("37208e0128eeac60f4bd03133922a0db1dae7c5ae4d718542c049ede9743526f7d913df70f5312b182826e55b6cc9d7e"),
        &[Input(U8), Input(U8), Input(U8), Input(I32), Output(Bf16)],
        1,
        validate_deq::<4, 0>,
    ),
    def(
        "mxfp4_mv_w1_gaudi2.o",
        pin("1435fcf62533cb81fd8c2923f007d992ca30f9e718aa02644e4441973e833ff5dff8465e8a048f3c3ac4c5542c5748a6"),
        &[Input(Bf16), Input(I32), Input(U8), Input(U8), Input(U8), Output(Bf16)],
        4,
        validate_mv_w1,
    ),
    def(
        "mxfp4_mv_w2_gaudi2.o",
        pin("4f8d59ea9aec3ed7b2e41ad2358ed215d1c72c697e1822a78ac94718a3afba747ebcd997391f4cc4f665329605a65163"),
        &[Input(Bf16), Input(I32), Input(U8), Input(U8), Input(U8), Output(F32)],
        3,
        validate_mv_w2,
    ),
    def(
        "nc_route_gaudi2.o",
        pin("9d0654768763d104fa9e5eb3494df20cb100a688d3dff21d7313cad93814ad8875510124c9cbc00ac95cf4ea4e539887"),
        &[Input(F32), Input(F32), Output(I32), Output(F32)],
        3,
        validate_nc_route,
    ),
    def(
        "nc_route_p_gaudi2.o",
        pin("165ac43309ba222bfcd37c4084481c69981d33eb082de4aea080e76cf5281ffe6594061a25a4894539181ef621ecddfc"),
        &[Input(F32), Input(F32), Output(I32), Output(F32)],
        3,
        validate_nc_route_p,
    ),
    def(
        "nc_relu2_gaudi2.o",
        pin("ef9e29ba42f53ff85857e9f25710e120978e102e92584436d7bb42d1e9c6887e95b2562b99bc9585ffff81e39d646753"),
        &[Input(Bf16), Output(Bf16)],
        1,
        validate_nc_relu2,
    ),
    def(
        "nc_wres_init_gaudi2.o",
        pin("6fc3f4e40d774d42afe5a0e4dfdda35dfbf3eef2a63b92adb22826f99cc8d9f990fc0969d692dca7b44fafd3cf1052f4"),
        &[Input(Bf16), Output(Bf16)],
        0,
        validate_nc_wres_init,
    ),
    def(
        "nc_wres_read_norm_gaudi2.o",
        pin("cc6b767e1a62441c0a3a6725a896ed1d97e190046537ab4b918084488c4d8d580d56393733db7d3a23e00db6690a02af"),
        &[Input(Bf16), Input(F32), Input(Bf16), Output(Bf16)],
        1,
        validate_nc_wres_read_norm,
    ),
    def(
        "nc_wres_write_gaudi2.o",
        pin("701b6c5a3ee2d250c8d26a9a7db8dd8e0e2640fb9e6eeebce96254b667dc763c6b1d4b608112ba0f37f197436beab41a"),
        &[Input(Bf16), Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
        1,
        validate_nc_wres_write::<false>,
    ),
    def(
        "nc_wres_write2_gaudi2.o",
        pin("5edde8ece21acea3e22fd4068e1b6ed6ddeae7462a4c0034fd44c279edd7e760faaa000196d53c1fdf7e3b4d164c2375"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Output(Bf16)],
        1,
        validate_nc_wres_write::<true>,
    ),
    def(
        "ik_w4_plan_gaudi2.o",
        pin("2f68f6ccd8721daa8e368d36dcebd5b002a05de651482c22358a23458644c12a72b05e4c368737e4ff4424302b5e1399"),
        &[Input(I32), Output(I32)],
        3,
        validate_ik_w4_plan,
    ),
    def(
        "ik_w4_comb_gaudi2.o",
        pin("7e966ecb40d86257d369e7d73b649f64865f34219a502267e38876da314e85e3cea93f388330a290f654bb57b366ef16"),
        &[Input(F32), Input(F32), Output(Bf16)],
        1,
        validate_ik_w4_comb,
    ),
    def(
        "ga_rmsnorm_gaudi2.o",
        pin("d46f22fb752ee0366b906115ac661428eb1306a3096ff7f5a2a827c35793b9a598f3f53663fcd2c3f7b9ec4d7ad79a43"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)],
        1,
        validate_ga_rmsnorm,
    ),
    def(
        "direct_df_embed_gaudi2.o",
        pin("a01a3b7ab2d3750be3969d2798165eb7f9936c9f76be01bea2cf099f43c3e21c0f72737b40f4da3fd37036fde21e5b8c"),
        &[Input(Bf16), Input(I32), Output(Bf16)],
        0,
        validate_embed,
    ),
    def(
        "nc_wres_read_norm_fp8_gaudi2.o",
        pin("6f552976e020456dd449697d2ae8eaa269d52c3e0034ba8f2ae1711403f878d750736751ccb032247e4c52769bb87068"),
        &[Input(Bf16), Input(F32), Input(Bf16), Output(Fp8_143), Output(F32)],
        1,
        validate_nc_wres_read_norm_fp8,
    ),
    def(
        "nc_relu2_fp8_gaudi2.o",
        pin("11751a360011d29dc3dd4d53e1911088ef275a63d6e2da6c59cecb9052aec613247cb6553ddf6b2c95a6984335f9da26"),
        &[Input(Bf16), Input(Bf16), Input(F32), Output(Fp8_143), Output(F32)],
        1,
        validate_nc_relu2_fp8,
    ),
    def(
        "nc_wres_write_s_gaudi2.o",
        pin("68e8767abd0fac0098a5b80c2b350c3da2d822bb5fbc1e0a6fd2385aedb2ddb11a324e2883b1ecc676fee8fb8e56d53c"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(F32), Output(Bf16)],
        1,
        validate_nc_wres_write_s::<false>,
    ),
    def(
        "nc_wres_write2_s_gaudi2.o",
        pin("9d5aaa90e26eb7d4757551aef23461dc90b987c2e9f0257dead4ceef64c55bbbec79e60bb6b907587651f244dc80f28b"),
        &[
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(Bf16),
            Input(F32),
            Input(F32),
            Input(F32),
            Output(Bf16),
        ],
        1,
        validate_nc_wres_write_s::<true>,
    ),
    def(
        "direct_df_add_gaudi2.o",
        pin("4d7d2a3aba6453fc43f828b9bd6ab4fb75de25f9ac725b25d45a888ecdda5459ad2f14c5b25531499be395383ac00b0e"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)],
        0,
        validate_bf16_add,
    ),
    def(
        "nc_relu2_p2_gaudi2.o",
        pin("9a74771f02b5daf5a25923054939d19d7422b1679a638e53f9ef22fdfac557f36ae4b2bd24de0bf36e674470c6d5715e"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)],
        1,
        validate_nc_relu2_p2,
    ),
    def(
        "nc_wave_plan_gaudi2.o",
        pin("231f43ceff4cd0726e79759f248c866b297f45141ad9ab77f8691e33e51c2cfec3ba01de6effc02cca4bbbb973448c5d"),
        &[Input(I32), Output(I32), Output(I32), Output(U32)],
        3,
        validate_nc_wave_plan,
    ),
    def(
        "nc_wave_count_gaudi2.o",
        pin("59b993adb3a07953a3e006ae8685736272040de88a2b2418ce0ad3409fe5183b2149f2d12f8464dc234ca930aac92be2"),
        &[Input(I32), Output(I32)],
        0,
        validate_nc_wave_count,
    ),
    def(
        "nc_wave_sum_gaudi2.o",
        pin("766d4b095a320a7dbfd91cd0cd0070069c1f28af32446e25d8dc1e57cb415283503cbd95bc22cfe470f46c99e0df84bf"),
        &[Input(I32), Output(I32)],
        0,
        validate_nc_wave_sum,
    ),
    def(
        "nc_wave_place_gaudi2.o",
        pin("c7da320ee0311ac1fb64c6c0d445aa186ade78a2458a3083db71f443457f4d3be6aa819d0dc90e4b58698c13b39559b0"),
        &[Input(I32), Input(I32), Output(I32), Output(I32), Output(U32)],
        3,
        validate_nc_wave_place,
    ),
    def(
        "moe_mgather_gaudi2.o",
        pin("a0c91a1998161fbc465e471ce3240810d99c0d8323c8d8cfcb5b336070c2b51f301bf49947bfe072c5cfccf04e76c6de"),
        &[Input(Bf16), Input(I32), Output(Bf16)],
        1,
        validate_moe_mgather,
    ),
    def(
        "direct_mcomb_pieces_gaudi2.o",
        pin("52c6c939d31403450dd1b24af91f06d730868e1101a57e1c2fd82475ef3d6f76f83c6ed3d1d1686e9ccca899d4fac926"),
        &[Input(Bf16), Input(I32), Input(F32), Output(Bf16)],
        1,
        validate_direct_mcomb_pieces,
    ),
    def(
        "mxfp4_deq_w1_live_gaudi2.o",
        pin("1d0a45fa70876389825f78f2ac94f778b3f771eec648a91e337729c0bf74de2f723d2a25466229e787586502976c6ea6"),
        &[Input(U8), Input(U8), Input(U8), Input(I32), Input(I32), Output(Bf16)],
        1,
        validate_deq_w1_live,
    ),
    def(
        "mxfp4_deq_w2_live_gaudi2.o",
        pin("58acfc2557afefbe215d15cd004056deb5554d70b349b531faf261b9373a7658f01c8e882d95402edf13867edb86ebeb"),
        &[Input(U8), Input(U8), Input(U8), Input(I32), Input(I32), Input(I32), Output(Bf16)],
        1,
        validate_deq_w2_live,
    ),
    def(
        "v2_mxfp4_deq_fp8_gaudi2.o",
        pin("d54cff60df2bbf5dde22f1549947372e2e45d83b2c6776a367adf899dc08fd74ec8e1e249d95c59f6a69741a71264462"),
        &[Input(U8), Input(U8), Input(U8), Input(I32), Output(Fp8_143)],
        2,
        validate_v2_deq_fp8_w1,
    ),
    def(
        "v2_mxfp4_deq_fp8_w2_gaudi2.o",
        pin("973c5a5cd9b018673673264a308e2cbcd904ef323e07dc151d46e56f43d91c4e3a8aa8f616fa74ae839ee0b4fc324df4"),
        &[Input(U8), Input(U8), Input(U8), Input(I32), Input(I32), Output(Fp8_143)],
        2,
        validate_v2_deq_fp8_w2,
    ),
    def(
        "v2_split_2row_gaudi2.o",
        pin("a42ab625b3800b6fc6d7087664319a87269648ce0fc365d4eb1017b8efd3ef7092432f8ed7da2dde5653b4e23da39623"),
        &[Input(Bf16), Input(I32), Input(I32), Output(Fp8_143), Output(F32)],
        1,
        validate_v2_split_2row,
    ),
    def(
        "v2_relu2_split_gaudi2.o",
        pin("955dcbdf9bb03dd567c04440431a14d3d00156d7da779c2da6b2b048f41ac53eba905d881da221d2eeb4c37a5eef9236"),
        &[Input(F32), Input(Bf16), Input(F32), Input(I32), Output(Fp8_143), Output(F32)],
        3,
        validate_v2_relu2_split,
    ),
    def(
        "v2_comb_2row_gaudi2.o",
        pin("4c054e15f2ffd3382b764afa4546e02562d9fe89db95dff490b99066d145040b93bf4e99ccc524ae51e824dc447c2905"),
        &[
            Input(F32),
            Input(Bf16),
            Input(F32),
            Input(I32),
            Input(F32),
            Input(Fp8_143),
            Input(I32),
            Input(I32),
            Input(F32),
            Output(Bf16),
        ],
        1,
        validate_v2_comb_2row,
    ),
    def(
        "v2_route_plan_gaudi2.o",
        pin("2b7469e74a82bdec63cf8e98c358ce90d157567f724de271e824c0f44ed791189c880448f926f6e5684de8308250a8fd"),
        &[
            Input(I32),
            Input(F32),
            Input(I32),
            Output(I32),
            Output(I32),
            Output(F32),
            Output(I32),
        ],
        2,
        validate_v2_route_plan,
    ),
    def(
        "v2_plan_count_gaudi2.o",
        pin("08e7918926f849db7a494132c9dbea7e9e3a400c3d3cadf71533943110d6e08ef494715628d9d1ce946ff33c4b574b4d"),
        &[Input(I32), Input(F32), Output(I32), Output(F32)],
        1,
        validate_v2_plan_count,
    ),
    def(
        "v2_plan_place_gaudi2.o",
        pin("723beb907ee04ad3377a246713610ddbbbfac19cb5f0ebc3c4a57693a5cbe947bf49f5c270cc2b0f139d0535309a73d2"),
        &[
            Input(I32),
            Input(I32),
            Input(I32),
            Output(I32),
            Output(I32),
            Output(I32),
        ],
        3,
        validate_v2_plan_place,
    ),
    def(
        "v2_copy_fp8_w1_gaudi2.o",
        pin("c727d39ed61eb427388e7fb1c2fa9efd83a178164950d97c16bcceff51e381b4f09270bda8a590a7a99ca73f0763e257"),
        &[Input(I32), Input(I32), Output(Fp8_143)],
        3,
        validate_v2_copy::<false>,
    ),
    def(
        "v2_copy_fp8_w2_gaudi2.o",
        pin("60829303b5bfcbb44ada4506b4a9b688120d849697664019b14052872b330f4f9b29e1ad97ee0e4aec939e1d4534160f"),
        &[Input(I32), Input(I32), Output(Fp8_143)],
        3,
        validate_v2_copy::<true>,
    ),
    def(
        "nc_bf16_to_fp8_row_gaudi2.o",
        pin("df56a69377aa9b21402ca4264d5b9d244c9fd79fa88b42455d7075ba01cf09498236ee3ac7337c8a2275c642f0cbc8f0"),
        &[Input(Bf16), Output(Fp8_143), Output(F32)],
        0,
        validate_nc_bf16_to_fp8_row,
    ),
    def(
        "nc_fp8_descale_bf16_gaudi2.o",
        pin("551d201e6c5c4605877079c29f46f37103ea1a071304b89801eec795573437cbab182ad7fb05518c382e6a52f81f8737"),
        &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)],
        0,
        validate_nc_fp8_descale_bf16,
    ),
    def(
        "v2_route_plan_r_gaudi2.o",
        pin("b2e55856be53aad29018bda777feabff4f5053952eb54c702d0c9f9efcf55297db69073281f9471907c28547c00d51f1"),
        &[
            Input(I32),
            Input(F32),
            Input(I32),
            Output(I32),
            Output(I32),
            Output(F32),
            Output(I32),
            Output(U32),
        ],
        3,
        validate_v2_route_plan_r,
    ),
    def(
        "v2_plan_place_r_gaudi2.o",
        pin("4b4fb7d4268c0d7ee2b93914d94cc138cfccec46c33fb21a448e4dab2b403f467591af823079b315acb968e8bd067f37"),
        &[
            Input(I32),
            Input(I32),
            Input(I32),
            Output(I32),
            Output(I32),
            Output(I32),
            Output(U32),
        ],
        4,
        validate_v2_plan_place_r,
    ),
];

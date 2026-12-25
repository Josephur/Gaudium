//! The TPC kernels of the Inkling 2 graphs, launched directly: pinned texts, and for every graph
//! node the launch the graph-compiler glue (`kernels/glue/ik_glue.cpp`, `ga_glue.cpp`) would make
//! of it: which text, its scalar words and its index space.
//!
//! The texts are the ones the graph-compiler path runs, built from the same sources, except the
//! routed gate-up kernels: their full build has bodies for one to four rows of an expert and is
//! larger than one 64 KiB instruction window, so Direct runs the `_d` build (`IK_MV_MAXN=2`),
//! which handles a wider group as several narrower ones with the same per-row arithmetic.
//!
//! A kernel addresses its tensors by coordinates inside their dimensions. [`lower`] checks every
//! node's geometry the way the glue does before it picks a text, and the table's contract
//! ([`structural`]) refuses at staging any launch whose views are not dense, cache-line aligned
//! views with outputs disjoint from every other operand, with the text's scalar count, on at most
//! 24 cores.

use crate::engine::direct_abi::{pin, tensor, TableKernel, HALVES};
use crate::synapse::ffi::SynDataType as Ty;
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{self, Bf16, Fp8_143, F16, F32, I32, I8, U8},
        IndexSpace,
        Operand::{self, Input, Output},
        Tensor,
    },
};

/// The texts, in [`DEFS`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum K {
    Mix,
    MixF,
    Gin,
    MGate,
    MGateF,
    Norm,
    Save,
    ConvA,
    ConvM,
    QPrep,
    KvPrep,
    Softmax,
    Combine,
    Route,
    MoeAct,
    Argmax,
    RouteR,
    Plan,
    W4Q8,
    W8Q8,
    W4Gu,
    W4Dn,
    W8Gu,
    W8Dn,
    W4Comb,
    Softcap,
    DeqW4Gu,
    DeqW4Dn,
    DeqW8Gu,
    DeqW8Dn,
    RmsNorm,
    Embed,
    /// The FP32 parts of a product whose reduction was split, summed to BF16 (Direct only).
    Sum,
    /// The gate-up expansion and the expert activation stored expert-block-major (Direct only):
    /// every block of experts is a dense matrix, so one product reads one block whole.
    DeqW4GuB,
    DeqW8GuB,
    MoeActB,
    /// Launches of a decode step merged with the ones that feed them ([`super::fuse`], Direct
    /// only).
    MixN,
    MixFN,
    ConvAS,
    ConvMS,
    KvPrepS,
    RouteRP,
    MGateFN,
    /// A layer's packed experts expanded to the banks of the routed pass ([`bank`], at load).
    BankW4Gu,
    BankW4Dn,
    BankW8Gu,
    BankW8Dn,
    /// The same as FP8 codes with a scale a column.
    BankW4GuF,
    BankW4DnF,
    BankW8GuF,
    BankW8DnF,
    /// The block drafter's ([`super::draft`]).
    Dmix,
    Dkv,
    Dqprep,
    Dsoft,
    Dcomb,
    Dswiglu,
    Mstep,
    Margmax,
    Add,
    Cat,
    Ids,
}

type Contract = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>;

const fn def(file: &'static str, pin: [u8; 48], operands: &'static [Operand], scalars: usize, validate: Contract) -> TableKernel {
    TableKernel { file, pin, operands, scalars, validate }
}

/// Pinned `.text` SHA-384 of every text (`tpc-clang -O2`, the flags of `kernels/tpc/kernels.mk`).
/// The most keys of one softmax row: the text keeps a row's logits (4 bytes each) in vector
/// memory and addresses them from its start, so the bound is the memory (32 KiB here), and one
/// value product reduces over at most [`super::lower::MAX_K`] keys. The graph compiler's glue
/// declares half of it.
pub(crate) const MAX_CHUNK: u64 = 8192;
/// Channels of a row the mix and gate kernels hold in local memory (`MAXB` blocks of 128).
const MAX_WIDTH: u64 = 24 * 128;
/// Lags of a short convolution whose taps the kernels hold in local memory (two vectors each).
const MAX_TAPS: u64 = 8;

pub(crate) const DEFS: [TableKernel; 62] = [
    def("ik_mix_gaudi2.o", pin("1ef8c384325789a694b4917c5d527cd74c2a233ad83e62db870e6a4d5c4f9b8c4a8bcc0cf978f2bdfba1a3e1a7ca5f2a"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(I32), Output(F32)], 2, structural::<7>),
    def("ik_mixf_gaudi2.o", pin("8f68752a74c9968e272ef450b9c53d02a0c56b3eb581dbe821d11b701482e04192933adecc7dd3a2ff97b782a7cd2c27"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Input(Bf16), Output(F32)], 2, structural::<8>),
    def("ik_gin_gaudi2.o", pin("9ec2a5bc1eb159820fe3fd9e85e10cdbf5ac04114ccf475c6644097515ecbdc017e6647f1e00a9d0c7daa5cc03c1c359"),
        &[Input(F32), Input(F32), Output(Bf16)], 3, structural::<2>),
    def("ik_mgate_gaudi2.o", pin("8bf026c34005a0e31623a916b89993892ccefa52c31dafe742ef6e82edef99af291626459923a7618cddea1f142a4205"),
        &[Input(F32), Input(F32), Input(Bf16), Output(F32)], 2, structural::<3>),
    def("ik_mgatef_gaudi2.o", pin("200fe5d140b3550c0c2379d9770b42f0642a11aa0e70ef3e4d4f58dab5fcd92ab2dcad08cc3aebb02cc2c6984ce135ba"),
        &[Input(F32), Input(F32), Input(F32), Output(F32)], 2, structural::<3>),
    def("ik_norm_gaudi2.o", pin("b1af0ab19142d41ed1ee54b47bee187587bbd3db3612ff7e0b58b0d7c7dbc58c4b448591f935c973407da9bd0cab3cbf"),
        &[Input(F32), Input(Bf16), Output(Bf16)], 2, structural::<2>),
    def("ik_save_gaudi2.o", pin("01edd479a95a7423be0343f46c91e0401417cdd82f6ff0f9996d3504a86126c42c7539d189ab3c7973e94a781d5ce9e6"),
        &[Input(Bf16), Input(I32), Output(Bf16)], 1, structural::<2>),
    def("ik_conva_gaudi2.o", pin("0340f6069076008a890372cb2cbeb2731a82e4f3f7599d15eee345721816655f79b43f0212b58e843da0fdcf601f807c"),
        &[Input(Bf16), Input(F32), Input(Bf16), Input(I32), Input(I32), Output(F32)], 2, structural::<5>),
    def("ik_convm_gaudi2.o", pin("5f7b6011221ec8454787ed8334b6fc396fd01c094f548791484989b7d6929a8cc711c6f5619311478cd23755f4f038c2"),
        &[Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16)], 2, structural::<4>),
    def("ik_qpreph_gaudi2.o", pin("f6ac5415e05caf83f67a9e83a7bf43b823ebbe10826c94b032bc3314ef460cc9036110c384e622bf7bdd4010bcb85141"),
        &[Input(Bf16), Input(F32), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16)], 9, structural::<5>),
    def("ik_kvpreph_gaudi2.o", pin("f54338fd0fc870c0dd52cfa11673a4239ad434cbfe540436732de1afec69b4b8b4adc7006a62f86d2ede5c8cd5f7707a"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16)], 9, structural::<7>),
    def("ik_softmaxh_gaudi2.o", pin("61418c7d411ea09fefc57ee9ad61728323d5c0b683a5abd8119541fb5e9f0e17766fdfbcf2a602fa75b26fd7097bb896"),
        &[Input(F32), Input(F32), Input(I32), Output(Bf16), Output(F32)], 8, structural::<3>),
    def("ik_combineh_gaudi2.o", pin("75545abd8caaf2f8eb9d9c258f6e601f5eb1fb4bb5bbfb7be5ea14908a2fa46382f563f034681d526dbd105d142ace21"),
        &[Input(F32), Input(F32), Input(Bf16), Input(Bf16), Output(Bf16)], 5, structural::<4>),
    def("ik_route_gaudi2.o", pin("c34c274cd2a8b47e8a745446d6e5bfa3adf6aa6c981e6589acfbcedb04065cb075cfc610215879a15b30cf53b05f5f9a"),
        &[Input(Bf16), Input(F32), Output(F32)], 2, structural::<2>),
    def("ik_moe_act_gaudi2.o", pin("f3d026f7851ef56694cd706b1cae4ba13b92114b1278e56b5e4307cb729d2c2776f06b07a11eb2c5902abb96805c4f95"),
        &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)], 3, structural::<3>),
    def("ik_argmax_gaudi2.o", pin("1c9e64e490b11da7341bddb70c3be50fdbc4bd7707982614b3f6b26b141e4da700892c9977677d504230a7d138e0e94b"),
        &[Input(Bf16), Output(I32)], 1, structural::<1>),
    def("ik_route_r_gaudi2.o", pin("30e49aa450ba40b0bdf3df06ca6088eb91d93f499070b282b6e3af46e36f520544f66747b910fad598e650c66dba1ecc"),
        &[Input(Bf16), Input(F32), Output(I32), Output(F32)], 2, structural::<2>),
    def("ik_w4_plan_gaudi2.o", pin("2f68f6ccd8721daa8e368d36dcebd5b002a05de651482c22358a23458644c12a72b05e4c368737e4ff4424302b5e1399"),
        &[Input(I32), Output(I32)], 3, structural::<1>),
    def("ik_w4_q8_gaudi2.o", pin("0431c6a9aa48a746a0d7bb623da65132216595859bf8dd8ea5a9cd8f26eb2f25af6cbb8ada2e65ee3410883e308e098f"),
        &[Input(Bf16), Output(I8), Output(F32)], 0, structural::<1>),
    def("ik_w8_q8_gaudi2.o", pin("77dbf8ef8046894612e4956fcb0479275a89196ec9a822ed197a95ccb783b44c6115255c2cd06d1339859a31897ef0a2"),
        &[Input(Bf16), Output(I8), Output(F32)], 0, structural::<1>),
    def("ik_w4_gu_d_gaudi2.o", pin("00a288bbf2d6a79c4bc7c7699738e20c03bab1192c105d840da0607ef768321d1808d23178fa783a966536db1eb42cb4"),
        &[Input(I8), Input(F32), Input(I32), Input(U8), Input(F16), Input(I8), Output(I8), Output(F32)], 5, structural::<6>),
    def("ik_w4_dn_gaudi2.o", pin("f09ec3f93783c2f43185e7f59ed3e3fd7fe5ea4e669e01191b0214a46e17b6bebb01def04b86d1ca037c6eadfad03a12"),
        &[Input(I8), Input(F32), Input(I32), Input(U8), Input(F16), Input(I8), Output(F32)], 3, structural::<6>),
    def("ik_w8_gu_d_gaudi2.o", pin("a59e901cce5ba1dfdca8eb7507ac4ea3d3dd5d9118ba508914fa8ff5d2660234e718d7dbb7c6aa329f426740e224a7fc"),
        &[Input(I8), Input(F32), Input(I32), Input(I8), Input(F16), Output(I8), Output(F32)], 5, structural::<5>),
    def("ik_w8_dn_gaudi2.o", pin("7d010f6d66d39e02423e447160518fd980d0860572fa40b6cfa28aaca73cce78a7d6790239b7d098807c09136e4d4c26"),
        &[Input(I8), Input(F32), Input(I32), Input(I8), Input(F16), Output(F32)], 3, structural::<5>),
    def("ik_w4_comb_gaudi2.o", pin("21cd42f0c3290ee2b3bcdc85eeeb4c3b23042dcaef04a71b4a224454e2eed374da3b49827e40d263a789a49230904a4f"),
        &[Input(F32), Input(F32), Output(Bf16)], 1, structural::<2>),
    def("ik_softcap_gaudi2.o", pin("5213dc07ce3ce02e820d2c1c50cc63e34693d579c1c96fd3e6e970c2fc9f7b79921f7e7b1e6967939035c2c2d15da15a"),
        &[Input(Bf16), Output(Bf16)], 2, structural::<1>),
    def("ik_deq_w4_gu_gaudi2.o", pin("74e6c97ea5b6069ebee03c52dcf2f0d00cdda7f0eb01205443bc16d0303c6cd84b31a68e68148cd03f2135dfcd713ce1"),
        &[Input(U8), Input(F16), Input(I8), Output(Bf16), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w4_dn_gaudi2.o", pin("095e2dd15911b063d203d9a9c7d33a0ff9a40e37857dca247b95f35f1725a475deaf98fdd13a874337a4c974c19cb25b"),
        &[Input(U8), Input(F16), Input(I8), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w8_gu_gaudi2.o", pin("92a1212504a7428c38b7974f29563f2676b3755b62c0e8fcb9b955829d53423a45c01152a90b4ae80e45bd9ddbe0b64a"),
        &[Input(I8), Input(F16), Output(Bf16), Output(Bf16)], 1, structural::<2>),
    def("ik_deq_w8_dn_gaudi2.o", pin("1691dfc312500e92d6bfe07e3f4d57940a2d458d77393450e962d69a3d7cc417802d7417dfd64cb2d452fb601ce400df"),
        &[Input(I8), Input(F16), Output(Bf16)], 1, structural::<2>),
    def("ga_rmsnorm_gaudi2.o", pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)], 1, structural::<2>),
    def("direct_df_embed_gaudi2.o", pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f"),
        &[Input(Bf16), Input(I32), Output(Bf16)], 0, structural::<2>),
    def("direct_f32_sum_gaudi2.o", pin("e8355bfa7fc7a27446098693fdeba6a7d143f48a3154c5664ebd89d0913b95f32d3406e196c7f0bd70130452b7d947d1"),
        &[Input(F32), Output(Bf16)], 1, structural::<1>),
    def("ik_deq_w4_gu_b_gaudi2.o", pin("1606970805d5c732f5b70ea26974d3e72d7761fe7757d4fd1872e44476d8c26d4b0382ab5a8e3df7b0b43dd52b52e146"),
        &[Input(U8), Input(F16), Input(I8), Output(Bf16), Output(Bf16)], 2, structural::<3>),
    def("ik_deq_w8_gu_b_gaudi2.o", pin("f7f09ea73b6c58a1812b292092ee1687e539d48d0c11d037f34ddc3a60ae536230a3b90f1585c1c0dbf4ea067c87ee3c"),
        &[Input(I8), Input(F16), Output(Bf16), Output(Bf16)], 2, structural::<2>),
    def("ik_moe_act_b_gaudi2.o", pin("18ef9bc39a3507cb1e1e0cd2bb23de64978dd302dcc35a1aa58605561ee1f789a5ddebf18b0509d0164309b4aa75b782"),
        &[Input(Bf16), Input(Bf16), Input(F32), Output(Bf16)], 4, structural::<3>),
    def("ik_mixn_gaudi2.o", pin("af4e2dea18833166d5b1ea12a2a1b4de71ad48ddb1c6968834bc8985eae31836e297e695ef9c670d7dbb7423b0ff43bf"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(I32), Input(Bf16), Output(Bf16)], 3, structural::<8>),
    def("ik_mixfn_gaudi2.o", pin("b6a701d535ebdf4fcc53ed34a1e6239c174c6f5c0643fb7ea1cff91a79b946e38b41a5d25bb8a8ff098b1487e426076a"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Input(Bf16), Input(Bf16), Output(Bf16)], 3, structural::<9>),
    def("ik_convas_gaudi2.o", pin("6b8b60bdada54813a017e70f40713ddfba5b5a60ea293e6df92f122e1dfc1f2711199cab98fab5ae685eea0ab870a275"),
        &[Input(Bf16), Input(F32), Input(Bf16), Input(I32), Input(I32), Output(Bf16), Output(F32)], 2, structural::<5>),
    def("ik_convms_gaudi2.o", pin("2190dba020c17926440504294eb14ca351d2cef716c32a4c67732b5c73bb157e3d0a0b5f59ce9afad0c0c94b612b105b"),
        &[Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16)], 2, structural::<4>),
    def("ik_kvpreps_gaudi2.o", pin("6d70a14549b74681caaea466206a527da79dfdaa7a5d6f24a6c53df000650d058f7a1de77f102a5894bf661097db7ba3"),
        &[Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16), Output(Bf16)], 9, structural::<5>),
    def("ik_route_rp_gaudi2.o", pin("fbaeb8fcdcf5f881ac79e562b669e23014a4953ab7dbddf310e3b2777f24ca24c0966a608644f7a6f5835bc5ea3892d3"),
        &[Input(Bf16), Input(F32), Output(I32), Output(F32)], 2, structural::<2>),
    def("ik_mgatefn_gaudi2.o", pin("6d738bef200862296ecf798fc12097d0a09e9d051768b325e85a2ff0bb329bc4f5ddba84bd3d3de5ce062aff12885777"),
        &[Input(F32), Input(F32), Input(F32), Input(Bf16), Output(Bf16)], 3, structural::<4>),
    def("ik_deq_w4_gu_k_gaudi2.o", pin("9f75bf8835797b0cc00c24029155ee513ea2438d88466df26bf4317d12c052de5cc8ce2641859d4e86c464c0b8165437"),
        &[Input(U8), Input(F16), Input(I8), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w4_dn_k_gaudi2.o", pin("183462019f9e96fa2a6f7e89c4f44bce70b9858437f295d70a59b0e4245534ea3cc5ca38981f406824742046f990bd4d"),
        &[Input(U8), Input(F16), Input(I8), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w8_gu_k_gaudi2.o", pin("6c3b2f3c5b2891002a4e776174e3b809d8c27ed64abccdf161a496e0b6dfd57e7ea04de61d17ba52158bb1f1e72f2a3a"),
        &[Input(I8), Input(F16), Output(Bf16)], 1, structural::<2>),
    def("ik_deq_w8_dn_k_gaudi2.o", pin("12ebd8bff766cf63e8d50b2dd26940b5544d07ed6ee7a264cfc97f60da7b67ca9406460312221a07e5aed2ea9cfc40fe"),
        &[Input(I8), Input(F16), Output(Bf16)], 1, structural::<2>),
    def("ik_deq_w4_gu_f_gaudi2.o", pin("79cbe428c55176ac38335e11e234f305b660aed8b4903aefac713f7f5735bf567f01e2401dffa274178b2321be5d2fc9"),
        &[Input(U8), Input(F16), Input(I8), Output(Fp8_143), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w4_dn_f_gaudi2.o", pin("2542282ef90b502db7170b01c5281e94adbda2efe9b70a93a3252d180a1a59b293874268185710aa616878b6b1b15c5e"),
        &[Input(U8), Input(F16), Input(I8), Output(Fp8_143), Output(Bf16)], 1, structural::<3>),
    def("ik_deq_w8_gu_f_gaudi2.o", pin("a58b0a0b8220a74402812a37716f09b9f3ad1cdf6827e0f96eccf32b3bfa3fd2effbef2e379a96bf284336b76fc75954"),
        &[Input(I8), Input(F16), Output(Fp8_143), Output(Bf16)], 1, structural::<2>),
    def("ik_deq_w8_dn_f_gaudi2.o", pin("7b6b3da4219059dade151f223c01cda99c24ff04b6d6c127abc92dd473380aaf4805e75a24dad99e992ba6bbe57aa674"),
        &[Input(I8), Input(F16), Output(Fp8_143), Output(Bf16)], 1, structural::<2>),
    def("ik_dmix_gaudi2.o", pin("f457784f62a303a5f6be0baf23ed144cdea12e29d5fe1c81aad6b7eca4530e7dca8685e8d9ba7e4af99923cf9939468b"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Output(Bf16), Output(Bf16), Output(Bf16), Output(Bf16)], 1, structural::<6>),
    def("ik_dkv_gaudi2.o", pin("197f71a7fa58de5f85c9ad93b5f19561093aa17dcea8eb63b40ca10efe76dd498e0a01d005183bc387ff4866f9d9ee31"),
        &[Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16)], 3, structural::<5>),
    def("ik_dqprep_gaudi2.o", pin("e936f8966f61541edfeb02077b148285bdf7f19e0dfe7b2f6a1ad9ce22aa25f08b894dc9ed178854c424ac367cc42e7b"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Input(Bf16), Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16), Output(Bf16), Output(Bf16)], 3, structural::<7>),
    def("ik_dsoft_gaudi2.o", pin("2316b0faaaad41c29daf93f74fbc0788bf9924cf9df0dccb71707acbc43845eeae46397d0a05f976786e351a2f99b3cd"),
        &[Input(F32), Input(F32), Input(I32), Output(Bf16), Output(Bf16), Output(F32)], 4, structural::<3>),
    def("ik_dcomb_gaudi2.o", pin("53099a8ea7d0917d8b076ca89d78de3ee1e1e77e1b51790fb5d314642259be11bd222e610115d9cc9cfbb7be07e569c0"),
        &[Input(F32), Input(F32), Input(F32), Output(Bf16)], 2, structural::<3>),
    def("ik_dswiglu_gaudi2.o", pin("7fdb987c48d3e84f6cc537b723d6ba9de38844c7ff7c7d4e2193ba8fadcfa0131f660a5fda2880bd48592d183863987b"),
        &[Input(Bf16), Output(Bf16)], 0, structural::<1>),
    def("ik_mstep_gaudi2.o", pin("c49a672e0c263594a4e8ff8b0a3450ec71ed6feec86b5689316057d2d2d47bd38f841769a2abbaff409cc391e5e43c4d"),
        &[Input(F32), Input(F32), Input(F32), Input(Bf16), Output(Bf16), Output(Bf16)], 1, structural::<4>),
    def("ik_margmax_gaudi2.o", pin("2cb748c4298a6fc4f3efc6b01b625fd2ceab44f1da36da85a6b2ff6b4b5dbe17e4b666c81b59c1d4a79592eed320b003"),
        &[Input(Bf16), Input(Bf16), Input(Bf16), Output(I32)], 2, structural::<3>),
    def("direct_df_add_gaudi2.o", pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)], 0, structural::<2>),
    def("direct_row_cat_gaudi2.o", pin("47cbeb04a53d7b38a8a5e356abbeec20678f2e9c714ef74d58103b773a00efb2269ce5a08137423201e22ccbd7c90662"),
        &[Input(Bf16), Input(Bf16), Output(Bf16)], 0, structural::<2>),
    def("direct_ids8_gaudi2.o", pin("40c1c080300c014d2d2f82804dd59c2d249738261eccb8dbde8ee99cb75c254936c78b413e4f73a82492e999c5b6eb07"),
        &[Input(I32), Input(I32), Input(I32), Input(I32), Input(I32), Input(I32), Input(I32), Input(I32), Output(I32)], 0, structural::<8>),
];

/// The table's contract for every launch of a text with `INPUTS` inputs: each view is a dense,
/// cache-line aligned view of at most five dimensions; an output overlaps no other operand; the
/// index space starts at the origin and runs on 1 to 24 cores. The launch checks each view's bytes
/// against its element kind, and what each text addresses inside its views is fixed by the
/// geometry [`lower`] checked when it picked the launch.
// TODO(rusty-bends-overhaul): every byte a launch admitted here touches lies inside one of its
// views, and no output view overlaps another operand.
fn structural<const INPUTS: usize>(t: &[Tensor], _scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    // (an input may be the blocks that products of several heads stored)
    let blocks = |i: usize, v: &Tensor| {
        let [half, rows, heads, _, products] = v.size;
        i < INPUTS && tensor(&[half, rows, heads, HALVES, products], F32, v.buffer) == Some(*v)
    };
    let ok = t.iter().enumerate().all(|(i, v)| {
        v.buffer.address().is_multiple_of(CACHE_LINE)
            && (Tensor::dense(v.buffer, &v.size).ok() == Some(*v) || blocks(i, v))
    }) && t.iter().enumerate().skip(INPUTS).all(|(i, o)| {
        t.iter().enumerate().all(|(j, v)| i == j || !o.buffer.overlaps(v.buffer))
    }) && space.base == [0; 5]
        && space.first_tpc == 0
        && crate::engine::direct_abi::worker_count(*space).is_ok();
    if ok {
        Ok(())
    } else {
        Err(PacketError::Job)
    }
}

/// One tensor of a graph node as the lowering sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct View {
    pub dims: Vec<u64>,
    pub dtype: Ty,
}

impl View {
    fn d(&self, i: usize) -> u64 {
        self.dims.get(i).copied().unwrap_or(1)
    }
    fn rank(&self) -> usize {
        self.dims.len()
    }
}

/// A TPC launch picked for a graph node: the text, its scalar words and its index space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub kernel: K,
    pub scalars: Vec<u32>,
    pub space: IndexSpace,
}

/// The dims a merge of parts `[channels of a product, rows of a head, heads and pages]` reads them with: those
/// of the blocks alone that products of several heads store.
// TODO(rusty-bends-overhaul): the view names every element such a product stores once, and no other.
pub(crate) fn parts(dims: &[u64]) -> Vec<u64> {
    let &[wide, rows, all] = dims else { return dims.to_vec() };
    let joint = wide / 128;
    if joint < 2 { dims.to_vec() } else { vec![wide / 2, rows, joint / 2, HALVES.into(), all / joint] }
}

/// The element kind of a graph tensor type.
pub(crate) fn element(t: Ty) -> Result<Element, String> {
    Ok(match t {
        Ty::Bf16 => Bf16,
        Ty::Float => F32,
        Ty::Int32 => I32,
        Ty::Int8 => I8,
        Ty::Uint8 => U8,
        Ty::Fp16 => F16,
        Ty::Fp8_143 => Fp8_143,
        other => return Err(format!("no Direct element for {other:?}")),
    })
}

/// The index space of `grid` (the glue's geometry; unused dimensions 1) split into at most 24
/// boxes: the largest dimensions are divided first.
// TODO(rusty-bends-overhaul): the boxes cover the grid exactly, number 1..=24, and every box is
// non-empty.
pub(crate) fn split(grid: [u32; 5]) -> Result<IndexSpace, String> {
    if grid.contains(&0) {
        return Err(format!("empty index space {grid:?}"));
    }
    let mut order: Vec<usize> = (0..5).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(grid[i]));
    let mut boxes = grid;
    let mut left = 24u32;
    for i in order {
        if left <= 1 {
            break;
        }
        let parts = grid[i].min(left);
        boxes[i] = grid[i].div_ceil(parts);
        left /= grid[i].div_ceil(boxes[i]);
    }
    let space = IndexSpace { base: [0; 5], grid, box_size: boxes, first_tpc: 0 };
    crate::engine::direct_abi::worker_count(space).map_err(|e| e.to_string())?;
    Ok(space)
}

fn u32of(v: u64, what: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{what} {v} does not fit 32 bits"))
}

fn grid(dims: &[u64]) -> Result<[u32; 5], String> {
    let mut g = [1u32; 5];
    for (i, &d) in dims.iter().enumerate() {
        g[i] = u32of(d, "index space")?;
    }
    Ok(g)
}

fn want(cond: bool, guid: &str, what: &str) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(format!("{guid}: {what}"))
    }
}

fn types(guid: &str, ins: &[View], outs: &[View], want_in: &[Ty], want_out: &[Ty]) -> Result<(), String> {
    want(
        ins.len() == want_in.len() && outs.len() == want_out.len(),
        guid,
        "operand count",
    )?;
    for (v, t) in ins.iter().chain(outs).zip(want_in.iter().chain(want_out)) {
        want(v.dtype == *t, guid, "operand type")?;
    }
    Ok(())
}

/// The two rotary tables of the block drafter (`ik_mtp.h`).
fn rope(hi: &View, lo: &View) -> bool {
    hi.rank() == 3 && hi.dims[..2] == [128, 2] && lo.dims == [128, 2, 256]
}

/// Whether the text of a node takes each of its tensors as one row: a sum, and tensors joined along
/// a dimension above the first. `p`: the node's parameters.
pub(crate) fn flat(guid: &str, p: &[u32]) -> bool {
    guid == "add_fwd_bf16" || guid == "concat" && p.first().is_some_and(|&axis| axis != 0)
}

/// The launch the glue makes of a graph node `guid` with these tensors and node parameters (the
/// node's parameter bytes as little-endian words).
// TODO(rusty-bends-overhaul): a node is lowered iff the glue instantiates it, to the same text,
// scalar words and index-space geometry.
pub(crate) fn lower(guid: &str, ins: &[View], outs: &[View], p: &[u32]) -> Result<Call, String> {
    use Ty::{Bf16 as B, Float as F, Fp16 as H, Int32 as I, Int8 as C, Uint8 as U};
    let np = |n: usize| want(p.len() >= n, guid, "node parameters");
    let call = |kernel: K, scalars: Vec<u32>, g: &[u64]| -> Result<Call, String> {
        Ok(Call { kernel, scalars, space: split(grid(g)?)? })
    };
    match guid {
        "gaudium_ik_mix" => {
            let pf32 = ins.len() == 8;
            if pf32 {
                types(guid, ins, outs, &[B, B, B, B, F, F, I, B], &[F])?;
            } else {
                types(guid, ins, outs, &[B, B, B, B, B, F, I], &[F])?;
            }
            np(2)?;
            let o = &outs[0];
            let (h, t, nq) = (o.d(0), o.d(1), o.d(2));
            want(o.rank() == 3 && h > 0 && h % 128 == 0 && h <= MAX_WIDTH && (1..=4).contains(&nq), guid, "output")?;
            for v in &ins[..5] {
                want(v.rank() == 2 && v.d(0) == h && v.d(1) == t, guid, "state")?;
            }
            want(ins[5].d(0) == h && ins[5].d(1) == nq && ins[6].d(0) >= 3, guid, "query or control")?;
            if pf32 {
                want(ins[7].d(0) == h && ins[7].d(1) == t, guid, "layer input")?;
            }
            call(if pf32 { K::MixF } else { K::Mix }, p[..2].to_vec(), &[t])
        }
        "gaudium_ik_gin" => {
            types(guid, ins, outs, &[F, F], &[B])?;
            np(3)?;
            let (h, t) = (ins[0].d(0), ins[0].d(1));
            want(
                ins[0].rank() == 3 && ins[1].rank() == 3 && h > 0 && h % 128 == 0
                    && ins[1].d(0) == h && ins[1].d(1) == t
                    && u64::from(p[0]) < ins[0].d(2) && u64::from(p[1]) < ins[1].d(2),
                guid,
                "inputs",
            )?;
            want(outs[0].d(0) == 2 * h && outs[0].d(1) == t, guid, "output")?;
            call(K::Gin, p[..3].to_vec(), &[t])
        }
        "gaudium_ik_mgate" => {
            let f32g = ins.len() == 3 && ins[2].dtype == F;
            types(guid, ins, outs, &[F, F, if f32g { F } else { B }], &[F])?;
            np(2)?;
            let o = &outs[0];
            let (h, t) = (o.d(0), o.d(1));
            want(h > 0 && h % 128 == 0 && h <= MAX_WIDTH && (o.rank() == 2 || (o.rank() == 3 && o.d(2) == 1)), guid, "output")?;
            want(
                ins[0].d(0) == h && ins[0].d(1) == t && ins[1].d(0) == h && ins[1].d(1) == t
                    && u64::from(p[0]) < ins[0].d(2) && u64::from(p[1]) < ins[1].d(2)
                    && ins[2].d(0) % 128 == 0 && ins[2].d(0) * ins[2].d(2) == 2 * h && ins[2].d(1) == t,
                guid,
                "inputs",
            )?;
            // The kernel walks runs of channels that stay inside one block of f and one of g.
            // TODO(rusty-bends-overhaul): a run divides h, and it is h or divides the block and holds whole pairs of 128 channels.
            let (w, run) = (ins[2].d(0), if h % ins[2].d(0) == 0 { h.min(ins[2].d(0)) } else { h % ins[2].d(0) });
            want(run == h || h % run == 0 && w % run == 0 && run % 256 == 0, guid, "blocks of the gates")?;
            call(if f32g { K::MGateF } else { K::MGate }, p[..2].to_vec(), &[h / 128, t])
        }
        "gaudium_ik_norm" => {
            types(guid, ins, outs, &[F, B], &[B])?;
            np(2)?;
            let (h, t) = (outs[0].d(0), outs[0].d(1));
            want(h > 0 && h % 128 == 0, guid, "output")?;
            want(
                ins[0].rank() == 3 && ins[0].d(0) == h && ins[0].d(1) == t
                    && u64::from(p[0]) < ins[0].d(2) && ins[1].d(0) == h,
                guid,
                "inputs",
            )?;
            call(K::Norm, p[..2].to_vec(), &[t])
        }
        "gaudium_ik_save" => {
            types(guid, ins, outs, &[B, I], &[B])?;
            np(1)?;
            let (c, rc, t) = (outs[0].d(0), outs[0].d(1), ins[0].d(1));
            want(c > 0 && c % 128 == 0 && rc.is_power_of_two() && rc >= t && ins[0].d(0) >= c, guid, "ring")?;
            call(K::Save, vec![p[0]], &[c / 128, t])
        }
        "gaudium_ik_conv" => {
            let mlp = ins.len() == 4;
            if mlp {
                types(guid, ins, outs, &[B, F, F, I], &[B])?;
            } else {
                types(guid, ins, outs, &[B, F, B, I, I], &[F])?;
            }
            np(2)?;
            let (h, t) = (outs[0].d(0), outs[0].d(1));
            let (rc, kw) = (ins[0].d(1), ins[1].d(1));
            want(h > 0 && h % 128 == 0, guid, "output")?;
            want(
                ins[0].d(0) == h && rc.is_power_of_two() && rc + 1 >= t + kw
                    && ins[1].d(0) == h && (1..=MAX_TAPS).contains(&kw)
                    && ins[2].d(0) == h && ins[2].d(1) == t
                    && (mlp || ins[3].d(0) >= 3),
                guid,
                "inputs",
            )?;
            call(if mlp { K::ConvM } else { K::ConvA }, p[..2].to_vec(), &[h / 128, t])
        }
        "gaudium_ik_qprep" => {
            want(outs.first().is_some_and(|o| o.dtype == B), guid, "FP8 queries are not lowered yet")?;
            types(guid, ins, outs, &[B, F, F, F, I], &[B, B])?;
            np(6)?;
            let (t, nh, nkv, roff) = (ins[0].d(1), ins[1].d(1), u64::from(p[1]), u64::from(p[2]));
            want(ins[1].d(0) == 128 && ins[2].d(0) == 128, guid, "scale tables")?;
            want(
                nkv > 0 && nh > 0 && nh % nkv == 0 && nh % 8 == 0 && ins[2].d(1) == nh / 8
                    && roff >= 128 * nh && ins[0].d(0) >= roff + 16 * nh,
                guid,
                "heads",
            )?;
            let gq = nh / nkv;
            let qb = &outs[0];
            want(
                qb.rank() == 3 && qb.d(0) == 128 && qb.d(1) == gq * t && qb.d(2) > 0 && qb.d(2) % nkv == 0,
                guid,
                "query blocks",
            )?;
            want(outs[1].d(0) == 128 && outs[1].d(1) == (nh / 8) * t, guid, "relative states")?;
            let s = vec![
                u32of(t, "rows")?,
                p[0],
                u32of(qb.d(2) / nkv, "chunks")?,
                u32of(nkv, "kv heads")?,
                u32of(gq, "group")?,
                p[2],
                u32::from(p[3] != 0),
                p[4],
                p[5],
            ];
            call(K::QPrep, s, &[(nh + nh / 8) * t])
        }
        "gaudium_ik_kvprep" => {
            want(outs.first().is_some_and(|o| o.dtype == B), guid, "FP8 caches are not lowered yet")?;
            types(guid, ins, outs, &[B, B, B, B, F, F, I], &[B, B])?;
            np(6)?;
            let (kc, rc, t, kw, c) = (ins[0].d(0), ins[0].d(1), ins[2].d(1), ins[4].d(1), outs[0].d(1));
            let (ring, dynk, doff) = (p[1], p[2], u64::from(p[3]));
            want(kc > 0 && kc % 128 == 0 && rc.is_power_of_two() && rc + 1 >= t + kw && (1..=MAX_TAPS).contains(&kw), guid, "history")?;
            let nkv = kc / 128;
            for v in &ins[..2] {
                want(v.d(0) == kc && v.d(1) == rc, guid, "history rings")?;
            }
            for v in &ins[2..4] {
                want(v.d(1) == t && (dynk == 0 || v.d(0) >= doff + kw * nkv), guid, "projections")?;
            }
            for v in &ins[4..6] {
                want(v.d(0) == kc && v.d(1) == kw, guid, "taps")?;
            }
            let chunks = outs[0].d(2) / nkv;
            want(chunks > 0 && outs[0].dims == [128, c, nkv * chunks], guid, "key cache")?;
            // a chunk of values holds the heads side by side, or one behind the other
            want(outs[1].dims == [kc, c, chunks] || outs[1].dims == outs[0].dims, guid, "value cache")?;
            want(c % 128 == 0 && c.is_power_of_two() && (ring == 0 || outs[0].d(2) == nkv), guid, "cache rows")?;
            let s = vec![
                u32of(t, "rows")?,
                p[0],
                u32of(c, "cache rows")?,
                u32of(nkv, "kv heads")?,
                u32::from(ring != 0),
                u32::from(dynk != 0),
                p[3],
                p[4],
                p[5],
            ];
            call(K::KvPrep, s, &[2 * nkv * t])
        }
        "gaudium_ik_softmax" => {
            want(outs.first().is_some_and(|o| o.dtype == B), guid, "FP8 weights are not lowered yet")?;
            types(guid, ins, outs, &[F, F, I], &[B, F])?;
            np(8)?;
            let sc = &ins[0];
            let (c, r, b) = (sc.d(0), sc.d(1), sc.d(2));
            let (t, w, ring, nch, gq, boff) = (
                u64::from(p[0]),
                u64::from(p[2]),
                p[3],
                u64::from(p[4]),
                u64::from(p[5]),
                u64::from(p[6]),
            );
            want(
                sc.rank() == 3 && c > 0 && c % 256 == 0 && c <= MAX_CHUNK && t > 0 && gq > 0 && r == gq * t && nch > 0 && b % nch == 0,
                guid,
                "scores",
            )?;
            want(
                ring == 0 || (nch == 1 && c.is_power_of_two() && w > 0 && c + 1 >= w + t && c >= w + 256),
                guid,
                "ring window",
            )?;
            let nh = (b / nch) * gq;
            want(
                nh % 8 == 0 && ins[1].dims == [4 * (boff + 1), (nh / 8) * t, 2],
                guid,
                "bias",
            )?;
            want(outs[0].dims == sc.dims, guid, "weights")?;
            want(
                outs[1].rank() == 4 && outs[1].d(0) == 64 && outs[1].d(1) == 2 && outs[1].d(2) == r && outs[1].d(3) == b,
                guid,
                "stats",
            )?;
            call(K::Softmax, p[..8].to_vec(), &[r * b])
        }
        "gaudium_ik_combine" => {
            want(p.len() == 3, guid, "FP8 partials are not lowered yet")?;
            types(guid, ins, outs, &[F, F, B, B], &[B])?;
            let a = &ins[0];
            let (nch, goff, soff) = (u64::from(p[0]), u64::from(p[1]), u64::from(p[2]));
            let (r, b, t, nh) = (a.d(1), a.d(2), outs[0].d(1), outs[0].d(0) / 128);
            let joint = a.d(0) / 128;
            want(a.rank() == 3 && a.d(0) == 128 * joint && joint.is_power_of_two() && nch > 0 && b % nch == 0 && t > 0 && r % t == 0, guid, "partials")?;
            let (g, gq) = (b / nch, r / t);
            want(
                nh == g * gq && g % joint == 0 && ins[1].rank() == 4 && ins[1].d(2) == r && ins[1].d(3) == b
                    && ins[2].d(1) == t && ins[2].d(0) >= goff + 128 * nh && ins[3].d(1) == t
                    && nh <= 32 && soff % 128 == 0 && ins[3].d(0) >= soff + nh,
                guid,
                "stats and gates",
            )?;
            want(outs[0].d(0) == 128 * nh, guid, "output")?;
            let s = vec![u32of(t, "rows")?, p[0], u32of(gq, "group")?, p[1], p[2]];
            call(K::Combine, s, &[nh * t])
        }
        "gaudium_ik_route" => {
            types(guid, ins, outs, &[B, F], &[F])?;
            np(2)?;
            let (e, t, k) = (ins[0].d(0), ins[0].d(1), u64::from(p[0]));
            want(e > 0 && e % 128 == 0 && e <= 512 && (1..=12).contains(&k) && k <= e && ins[1].d(0) == e, guid, "router")?;
            want(outs[0].dims == [e / 2, 2, t], guid, "weights")?;
            call(K::Route, vec![p[0], p[1]], &[t])
        }
        "gaudium_ik_moe_act" => {
            types(guid, ins, outs, &[B, B, F], &[B])?;
            np(3)?;
            let (f, w, t) = (u64::from(p[0]), outs[0].d(0), outs[0].d(1));
            want(f > 0 && f % 128 == 0 && w % f == 0, guid, "output")?;
            let ne = w / f;
            want(ins[0].dims == [w, t] && ins[1].dims == [w, t] && ne % 2 == 0 && ins[2].dims == [ne / 2, 2, t], guid, "inputs")?;
            call(K::MoeAct, p[..3].to_vec(), &[ne, t])
        }
        "gaudium_ik_argmax" => {
            types(guid, ins, outs, &[B], &[I])?;
            np(1)?;
            let x = &ins[0];
            want(x.rank() == 2 && x.d(0) >= 1 && x.d(0) < 1 << 24 && u64::from(p[0]) <= x.d(0), guid, "logits")?;
            want(outs[0].dims == [1, x.d(1)], guid, "tokens")?;
            call(K::Argmax, vec![p[0]], &[x.d(1)])
        }
        "gaudium_ik_route_r" => {
            types(guid, ins, outs, &[B, F], &[I, F])?;
            np(2)?;
            let (e, t, k) = (ins[0].d(0), ins[0].d(1), u64::from(p[0]));
            want(e > 0 && e % 128 == 0 && e <= 512 && (1..=12).contains(&k) && k <= e && ins[1].d(0) == e, guid, "router")?;
            want(outs[0].dims == [k, t] && outs[1].dims == [k, t], guid, "selection")?;
            call(K::RouteR, vec![p[0], p[1]], &[t])
        }
        "gaudium_ik_w4_plan" => {
            types(guid, ins, outs, &[I], &[I])?;
            np(1)?;
            let (k, t, e) = (ins[0].d(0), ins[0].d(1), u64::from(p[0]));
            want(ins[0].rank() == 2 && (1..=12).contains(&k) && t > 0 && (1..=512).contains(&e), guid, "selection")?;
            want(outs[0].rank() == 1 && outs[0].d(0) > 5 * k * t, guid, "plan")?;
            call(K::Plan, vec![u32of(k, "k")?, u32of(t, "rows")?, p[0]], &[1])
        }
        "gaudium_ik_w4_q8" | "gaudium_ik_w8_q8" => {
            let w8 = guid == "gaudium_ik_w8_q8";
            let blk = if w8 { 32 } else { 16 };
            types(guid, ins, outs, &[B], &[C, F])?;
            let (h, t) = (ins[0].d(0), ins[0].d(1));
            want(ins[0].rank() == 2 && h > 0 && h % 128 == 0 && t > 0, guid, "input")?;
            want(outs[0].dims == [256, h / 32, t] && outs[1].dims == [64, h / blk, t], guid, "codes")?;
            call(if w8 { K::W8Q8 } else { K::W4Q8 }, vec![], &[h / 128, t])
        }
        "gaudium_ik_w4_gu" | "gaudium_ik_w4_dn" | "gaudium_ik_w8_gu" | "gaudium_ik_w8_dn" => {
            let gu = guid.ends_with("_gu");
            let w8 = guid.starts_with("gaudium_ik_w8");
            let codes = if w8 { C } else { U };
            let mut tin = vec![C, F, I, codes, H];
            if !w8 {
                tin.push(C);
            }
            types(guid, ins, outs, &tin, if gu { &[C, F] } else { &[F] })?;
            if gu {
                np(2)?;
            }
            let blk = if w8 { 32 } else { 16 };
            let (nblk, nt, e) = (ins[4].d(1), ins[3].d(2), ins[3].d(3));
            let in_c = nblk * blk;
            want(in_c > 0 && nt > 0 && e > 0, guid, "pools")?;
            want(
                ins[3].rank() == 4 && ins[3].d(0) == 256 && ins[3].d(1) == if w8 { in_c } else { in_c / 2 }
                    && ins[4].rank() == 4 && ins[4].d(0) == 256 && ins[4].d(2) == nt && ins[4].d(3) == e
                    && (w8 || ins[5].dims == [256]),
                guid,
                "codes and scales",
            )?;
            let (k, t) = if gu {
                let ef = outs[0].d(1) * 16;
                let (k, t) = (outs[0].d(2), outs[0].d(3));
                want(outs[0].rank() == 4 && outs[0].d(0) == 256 && ef > 0 && ef % 128 == 0 && ef / 128 == nt, guid, "gate-up output")?;
                want(outs[1].dims == [64, ef / blk, k, t], guid, "gate-up scales")?;
                want(ins[0].dims == [256, in_c / 32, t] && ins[1].dims == [64, nblk, t], guid, "rows")?;
                (k, t)
            } else {
                let o = &outs[0];
                let (h, k, t) = (o.d(0), o.d(1), o.d(2));
                want(o.rank() == 3 && h > 0 && h % 256 == 0 && h / 256 == nt, guid, "down output")?;
                want(ins[0].dims == [256, in_c / 16, k, t] && ins[1].dims == [64, nblk, k, t], guid, "rows")?;
                (k, t)
            };
            want((1..=12).contains(&k) && t > 0 && ins[2].rank() == 1 && ins[2].d(0) > 5 * k * t, guid, "plan")?;
            let m = (k * t).clamp(1, 240);
            let mut s = vec![u32of(nt, "tiles")?, u32of(m, "units")?, u32of(k * t, "pairs")?];
            if gu {
                s.extend_from_slice(&p[..2]);
            }
            let kernel = match (w8, gu) {
                (false, true) => K::W4Gu,
                (false, false) => K::W4Dn,
                (true, true) => K::W8Gu,
                (true, false) => K::W8Dn,
            };
            call(kernel, s, &[nt * m])
        }
        "gaudium_ik_deq_w4_gu" | "gaudium_ik_deq_w4_dn" | "gaudium_ik_deq_w8_gu" | "gaudium_ik_deq_w8_dn" => {
            let gu = guid.ends_with("_gu");
            let w8 = guid.starts_with("gaudium_ik_deq_w8");
            let mut tin = vec![if w8 { C } else { U }, H];
            if !w8 {
                tin.push(C);
            }
            types(guid, ins, outs, &tin, if gu { &[B, B] } else { &[B] })?;
            np(1)?;
            let blk = if w8 { 32 } else { 16 };
            let ef = u64::from(p[0]);
            let s = &ins[1];
            let (nblk, tl, ne) = (s.d(1), s.d(2), s.d(3));
            let in_c = nblk * blk;
            want(s.rank() == 4 && s.d(0) == 256 && nblk > 0 && tl > 0 && ne > 0 && ef > 0 && ef % 128 == 0, guid, "scales")?;
            want(ins[0].dims == [256, if w8 { in_c } else { in_c / 2 }, tl, ne] && (w8 || ins[2].dims == [256]), guid, "codes")?;
            if gu {
                want(tl * 128 == ef && outs.iter().all(|o| o.dims == [ne * ef, in_c]), guid, "gate-up")?;
            } else {
                want(in_c == ef && outs[0].dims == [256 * tl, ne * ef], guid, "down")?;
            }
            let kernel = match (w8, gu) {
                (false, true) => K::DeqW4Gu,
                (false, false) => K::DeqW4Dn,
                (true, true) => K::DeqW8Gu,
                (true, false) => K::DeqW8Dn,
            };
            call(kernel, vec![p[0]], &[nblk, tl, ne])
        }
        "gaudium_ik_w4_comb" => {
            types(guid, ins, outs, &[F, F], &[B])?;
            np(1)?;
            let (h, t, k) = (outs[0].d(0), outs[0].d(1), u64::from(p[0]));
            want(h > 0 && h % 128 == 0 && t > 0 && (1..=12).contains(&k), guid, "output")?;
            want(ins[0].dims == [h, k, t] && ins[1].dims == [k, t], guid, "inputs")?;
            call(K::W4Comb, vec![p[0]], &[h / 128, t])
        }
        "gaudium_ik_softcap" => {
            types(guid, ins, outs, &[B], &[B])?;
            np(2)?;
            let (v, t) = (ins[0].d(0), ins[0].d(1));
            want(v > 0 && v % 128 == 0 && t > 0 && u64::from(p[1]) <= v && outs[0].dims == ins[0].dims, guid, "logits")?;
            call(K::Softcap, vec![p[0], p[1]], &[v / 128, t])
        }
        "gaudium_ga_rmsnorm" => {
            types(guid, ins, outs, &[B, B], &[B])?;
            np(1)?;
            let (c, rows) = (ins[0].d(0), ins[0].d(1));
            want(c > 0 && c % 128 == 0 && ins[1].dims == [c] && outs[0].dims == ins[0].dims, guid, "rows")?;
            call(K::RmsNorm, vec![p[0]], &[rows])
        }
        "gather_fwd_bf16" => {
            types(guid, ins, outs, &[B, I], &[B])?;
            let (h, rows) = (ins[0].d(0), ins[1].d(0));
            want(
                h > 0 && h % 128 == 0 && ins[1].rank() == 1 && outs[0].dims == [h, rows] && p.first() == Some(&1),
                guid,
                "gather along the table's rows",
            )?;
            call(K::Embed, vec![], &[rows])
        }
        "add_fwd_bf16" => {
            types(guid, ins, outs, &[B, B], &[B])?;
            let n = outs[0].d(0);
            want(n > 0 && n % 128 == 0 && ins.iter().chain(outs).all(|v| v.dims == [n]), guid, "terms")?;
            call(K::Add, vec![], &[n / 128])
        }
        "concat" if outs.first().is_some_and(|o| o.dtype == I) => {
            types(guid, ins, outs, &[I; 8], &[I])?;
            want(ins.iter().all(|v| v.dims == [1]) && outs[0].dims == [8], guid, "tokens")?;
            call(K::Ids, vec![], &[1])
        }
        "concat" => {
            types(guid, ins, outs, &[B, B], &[B])?;
            let (a, b, t) = (ins[0].d(0), ins[1].d(0), outs[0].d(1));
            want(a > 0 && b > 0 && a % 128 == 0 && b % 128 == 0 && ins.iter().all(|v| v.d(1) == t) && outs[0].d(0) == a + b, guid, "parts")?;
            call(K::Cat, vec![], &[(a + b) / 128, t])
        }
        "gaudium_ik_dmix" => {
            types(guid, ins, outs, &[B, B, B, B, B, F], &[B; 4])?;
            np(1)?;
            let (h, t) = (outs[0].d(0), outs[0].d(1));
            want(h > 0 && h % 128 == 0 && ins[..4].iter().chain(outs).all(|v| v.dims == [h, t]), guid, "rows")?;
            want(ins[4].dims == [h, 4] && ins[5].d(0) == 16, guid, "weights")?;
            call(K::Dmix, vec![p[0]], &[t])
        }
        "gaudium_ik_dkv" => {
            types(guid, ins, outs, &[B, B, F, F, I], &[B, B])?;
            np(2)?;
            let (w, t, c, b, ring) = (ins[0].d(0), ins[0].d(1), outs[0].d(1), outs[0].d(2), p[0] != 0);
            let nkv = w / 256;
            want(nkv > 0 && w % 256 == 0 && ins[1].dims == [128] && rope(&ins[2], &ins[3]), guid, "projection or tables")?;
            // a chunk of values holds the heads side by side, or one behind the other
            want(outs[1].dims == [128 * nkv, c, b / nkv] || outs[1].dims == outs[0].dims, guid, "values")?;
            want(outs[0].dims == [128, c, b] && c > 0 && c % 128 == 0 && b > 0 && b % nkv == 0, guid, "caches")?;
            want(!ring || (b == nkv && c.is_power_of_two() && c >= t), guid, "ring")?;
            call(K::Dkv, vec![u32of(t, "rows")?, ring.into(), p[1]], &[nkv])
        }
        "gaudium_ik_dqprep" => {
            types(guid, ins, outs, &[B, B, B, B, F, F, I], &[B; 4])?;
            np(1)?;
            let (nh, nkv, t) = (ins[0].d(0) / 128, ins[1].d(0) / 256, ins[0].d(1));
            want(nkv > 0 && nh > 0 && nh % nkv == 0 && ins[0].dims == [128 * nh, t] && ins[1].dims == [256 * nkv, t] && (1..=128).contains(&t), guid, "projections")?;
            want(ins[2].dims == [128] && ins[3].dims == [128] && rope(&ins[4], &ins[5]), guid, "tables")?;
            let (gq, b) = (nh / nkv, outs[0].d(2));
            want(outs[0].dims == [128, gq * t, b] && b > 0 && b % nkv == 0 && outs[1].dims == [128, gq * t, nkv], guid, "queries")?;
            want(outs[2..].iter().all(|v| v.dims == [128, 128, nkv]), guid, "keys and values")?;
            call(K::Dqprep, vec![u32of(t, "rows")?, u32of(gq, "group")?, p[0]], &[nh + nkv])
        }
        "gaudium_ik_dsoft" => {
            types(guid, ins, outs, &[F, F, I], &[B, B, F])?;
            np(4)?;
            let ([c, r, b], [_, _, g]) = ([0, 1, 2].map(|i| ins[0].d(i)), [0, 1, 2].map(|i| ins[1].d(i)));
            let (t, ring) = (u64::from(p[0]), p[2] != 0);
            want(c > 0 && c % 128 == 0 && c <= MAX_CHUNK && g > 0 && b > 0 && b % g == 0 && ins[1].dims == [128, r, g], guid, "scores")?;
            want((1..=128).contains(&t) && r % t == 0 && (!ring || (b == g && c.is_power_of_two())) && ins[2].d(0) >= 2 + u64::from(p[1]), guid, "rows")?;
            want(outs[0].dims == ins[0].dims && outs[1].dims == ins[1].dims && outs[2].dims == [64, 2, r, b + g], guid, "weights")?;
            call(K::Dsoft, p[..4].to_vec(), &[r * (b + g)])
        }
        "gaudium_ik_dcomb" => {
            types(guid, ins, outs, &[F, F, F], &[B])?;
            np(1)?;
            let (r, b, g, t, nh) = (ins[0].d(1), ins[0].d(2), ins[1].d(2), u64::from(p[0]), outs[0].d(0) / 128);
            let joint = ins[0].d(0) / 128;
            want(joint.is_power_of_two() && g % joint == 0, guid, "heads of a product")?;
            want(t > 0 && r % t == 0 && g > 0 && b > 0 && b % g == 0 && ins[0].dims == [128 * joint, r, b] && ins[1].dims == [128, r, g], guid, "partials")?;
            want(ins[2].dims == [64, 2, r, b + g] && outs[0].dims == [128 * nh, t] && nh == g * (r / t), guid, "stats and output")?;
            call(K::Dcomb, vec![p[0], u32of(r / t, "group")?], &[nh])
        }
        "gaudium_ik_dswiglu" => {
            types(guid, ins, outs, &[B], &[B])?;
            let (f, t) = (outs[0].d(0), outs[0].d(1));
            want(f > 0 && f % 128 == 0 && ins[0].dims == [2 * f, t], guid, "gates")?;
            call(K::Dswiglu, vec![], &[f / 128, t])
        }
        "gaudium_ik_mstep" => {
            types(guid, ins, outs, &[F, F, F, B], &[B, B])?;
            np(1)?;
            let rk = ins[3].d(0);
            want(rk > 0 && rk % 128 == 0 && ins[..3].iter().all(|v| v.d(0) == 3 * rk) && u64::from(p[0]) < ins[0].d(1), guid, "projections")?;
            want(outs.iter().all(|v| v.dims == [rk, 1]), guid, "states")?;
            call(K::Mstep, vec![p[0]], &[rk / 128])
        }
        "gaudium_ik_margmax" => {
            types(guid, ins, outs, &[B, B, B], &[I])?;
            np(2)?;
            let v = ins[0].d(0);
            want(v > 0 && v % 128 == 0 && v < 1 << 24 && u64::from(p[0]) < ins[0].d(1) && u64::from(p[1]) <= v, guid, "logits")?;
            want(ins[1].d(0) == v && ins[2].d(0) == v && outs[0].dims == [1, 1], guid, "bias or token")?;
            call(K::Margmax, p[..2].to_vec(), &[1])
        }
        other => Err(format!("no Direct lowering for graph node kind '{other}'")),
    }
}

/// The launch that sums `parts` FP32 parts of `len` elements each (stacked `{len, parts}`) into
/// BF16 `{len}`.
// TODO(rusty-bends-overhaul): the launch reads exactly the parts and writes every output element once.
pub(crate) fn sum(len: u64, parts: u64) -> Result<Call, String> {
    want(len > 0 && len % 128 == 0 && parts >= 1, "sum", "parts")?;
    Ok(Call { kernel: K::Sum, scalars: vec![u32of(parts, "parts")?], space: split(grid(&[len / 128])?)? })
}

/// The launch that expands the codes and scales of a layer's gate-up (`up`) or down matrices to a
/// bank of `pieces` column pieces, of BF16 or of FP8 codes with their column scales: `tiles` code
/// tiles of `ne` experts over `inputs` channels.
pub(crate) fn bank(w8: bool, up: bool, fp8: bool, [inputs, tiles, ne]: [u64; 3], pieces: u32) -> Result<Call, String> {
    let blk = if w8 { 32 } else { 16 };
    want(inputs > 0 && inputs % 128 == 0 && tiles % u64::from(pieces) == 0, "expert bank", "pieces")?;
    if fp8 {
        // (a point reads its whole tile: the scale of a column needs all of it)
        let kernel = match (w8, up) {
            (false, true) => K::BankW4GuF,
            (false, false) => K::BankW4DnF,
            (true, true) => K::BankW8GuF,
            (true, false) => K::BankW8DnF,
        };
        return Ok(Call { kernel, scalars: vec![pieces], space: split(grid(&[1, tiles, ne])?)? });
    }
    let kernel = match (w8, up) {
        (false, true) => K::BankW4Gu,
        (false, false) => K::BankW4Dn,
        (true, true) => K::BankW8Gu,
        (true, false) => K::BankW8Dn,
    };
    Ok(Call { kernel, scalars: vec![pieces], space: split(grid(&[inputs / blk, tiles, ne])?)? })
}

/// The experts of one block of the blocked expert form: the most that divide `ne` and whose
/// `ef` channels each stay within one full-reduction product (the down product reads one block
/// per slice of its reduction).
// TODO(rusty-bends-overhaul): Some(e) => ne % e == 0, e * ef <= MAX_K, e * ef % 128 == 0, and no
// larger divisor of ne satisfies both.
pub(crate) fn experts_per_block(ne: u64, ef: u64, max_k: u64) -> Option<u64> {
    (1..=ne).rev().find(|&e| ne % e == 0 && e * ef <= max_k && (e * ef) % 128 == 0)
}

/// The blocked build of a gate-up expansion or expert activation: the same launch with `eb`
/// experts per block as its last scalar.
pub(crate) fn blocked(c: &Call, eb: u64) -> Result<Call, String> {
    let kernel = match c.kernel {
        K::DeqW4Gu => K::DeqW4GuB,
        K::DeqW8Gu => K::DeqW8GuB,
        K::MoeAct => K::MoeActB,
        k => return Err(format!("{} has no blocked build", DEFS[k as usize].file)),
    };
    let mut scalars = c.scalars.clone();
    scalars.push(u32of(eb, "experts per block")?);
    Ok(Call { kernel, scalars, space: c.space })
}

/// The element kinds a text expects, in operand order (for the lowering's own checks).
pub(crate) fn operands(k: K) -> &'static [Operand] {
    DEFS[k as usize].operands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_spaces_use_at_most_24_cores_and_cover_the_grid() {
        for g in [[1, 1, 1, 1, 1], [18, 1, 1, 1, 1], [1563, 1, 1, 1, 1], [128, 3, 1, 1, 1], [9, 256, 1, 1, 1], [36, 18, 128, 1, 1]] {
            let s = split(g).unwrap();
            let w: u32 = (0..5).map(|i| g[i].div_ceil(s.box_size[i])).product();
            assert!((1..=24).contains(&w), "{g:?} -> {:?}", s.box_size);
            assert!((0..5).all(|i| s.box_size[i] >= 1 && s.box_size[i] <= g[i]));
        }
        assert_eq!(split([18, 1, 1, 1, 1]).unwrap().box_size, [1, 1, 1, 1, 1]);
        assert_eq!(split([48, 1, 1, 1, 1]).unwrap().box_size, [2, 1, 1, 1, 1]);
        assert!(split([0, 1, 1, 1, 1]).is_err());
    }

    #[test]
    fn the_table_matches_the_kernel_order() {
        assert_eq!(DEFS.len(), K::Ids as usize + 1);
        assert_eq!(DEFS[K::BankW4Gu as usize].file, "ik_deq_w4_gu_k_gaudi2.o");
        assert_eq!(DEFS[K::W4Gu as usize].file, "ik_w4_gu_d_gaudi2.o");
        assert_eq!(DEFS[K::RmsNorm as usize].file, "ga_rmsnorm_gaudi2.o");
        assert_eq!(operands(K::Embed).len(), 3);
        assert_eq!(DEFS[K::MixN as usize].file, "ik_mixn_gaudi2.o");
        assert_eq!(DEFS[K::Dmix as usize].file, "ik_dmix_gaudi2.o");
        assert_eq!(DEFS[K::Margmax as usize].file, "ik_margmax_gaudi2.o");
    }
}

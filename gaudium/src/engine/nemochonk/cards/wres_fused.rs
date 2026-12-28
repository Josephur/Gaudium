//! Fused wide-residual write + next read(s) + RMSNorm(s) kernels (R1 Finding #11).
//!
//! Collapses 2 to 3 full HBM passes over the `S` wide residual streams (`{D, S, T}` BF16) and
//! 2 to 3 TPC launches per sublayer boundary into a single pass and launch, bit-for-bit identical
//! to `nc_wres_write[2]` followed by one or two `nc_wres_read_norm` launches.
//!
//! Zero SFU LUTs (pure VPU Cody-Waite `EXPD` + Newton-Raphson `ik_recip`/`ik_rsqrt`), so `32 KiB`
//! VLM (`MIX1[64] + MIX2[64]`) fits safely in Gaudi 2's `80 KiB` Large VLM.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::decode_cache::PinnedLauncher;
use crate::engine::{
    direct_abi::{pin, Pinned},
    direct_graph::{exact, rows_space},
};
use g2cf_exec::{
    arena::Span,
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    tpc::{
        Element::{Bf16, Fp8_143, F32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

type Checked = std::result::Result<(), PacketError>;

struct Kernel {
    file: &'static str,
    pin: [u8; 48],
    operands: &'static [Operand],
    validate: fn(&[Tensor], &[u32], &IndexSpace) -> Checked,
}

const MAX_DIM: u32 = 8192;
const MAX_STREAMS: u32 = 8;

const NC_WRES_WR_RN: Kernel = Kernel {
    file: "nc_wres_wr_rn_gaudi2.o",
    pin: pin("9e4f5e6eea397a8b354bb3c95b1d1a41b4608e5ec84b100fd51b72a0e1a4d4d6f3c6de7857fa616b0ad28f2c824ca353"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr_rn,
};

const NC_WRES_WR_RN2: Kernel = Kernel {
    file: "nc_wres_wr_rn2_gaudi2.o",
    pin: pin("f323d3a9b32a7a679ac6fe80443ca5e4322d12d748245afa532a3d098ce44065e6c9f68cd19a5f11a55474a87cc70ddb"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr_rn2,
};

const NC_WRES_WR2_RN: Kernel = Kernel {
    file: "nc_wres_wr2_rn_gaudi2.o",
    pin: pin("4dcfd170c564b58e0b2d08fa73d8e9eea86bb436d5fbfa3e14e9bf9356508f8df1a7b5f7ceb779e9b4295cc89bfdd3c9"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr2_rn,
};

const NC_WRES_WR2_RN2: Kernel = Kernel {
    file: "nc_wres_wr2_rn2_gaudi2.o",
    pin: pin("01cc0d58886d01db7c69ff562dc212d4ef803edb524d1c2f38641e28ee805ee211b8c076cb3f94e725208585272cfaff"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr2_rn2,
};

const NC_WRES_READ2_NORM: Kernel = Kernel {
    file: "nc_wres_read2_norm_gaudi2.o",
    pin: pin("a50c2462cdaff561a9eb53bad612b5b726c10a7da66a46f0720b6869d979c8fae514202916af07fd10ab214529e78538"),
    operands: &[
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_read2_norm,
};

const NC_WRES_WR_RN_FP8: Kernel = Kernel {
    file: "nc_wres_wr_rn_fp8_gaudi2.o",
    pin: pin("618282aab90da9701aba9079277bf269905f028edbf9c90bac53485c878538a74aec2fb3e6e628324f4e9da6a7f0c3cb"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr_rn_fp8,
};

const NC_WRES_WR2_SCALED_RN: Kernel = Kernel {
    file: "nc_wres_wr2_scaled_rn_gaudi2.o",
    pin: pin("bb48425f3138024ac33ccd9c760dd2a48d0b805d829eb4f441400f448c4f1d1e42b5d02b7e3d734b6954b6a6a8ad0b0d"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr2_scaled_rn,
};

const NC_WRES_WR2_SCALED_RN2: Kernel = Kernel {
    file: "nc_wres_wr2_scaled_rn2_gaudi2.o",
    pin: pin("ecb06ca5a54728e3dd4a115c5240922c854977e39e97fdc3e77cddb39591e5319cd4178d3f83b0513c96eebcdc2392b3"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wr2_scaled_rn2,
};

const NC_WRES_WR2_SCALED_RN_FP8: Kernel = Kernel {
    file: "nc_wres_wr2_scaled_rn_fp8_gaudi2.o",
    pin: pin("644c8bc12c9b4ebb15a399ed88a08d18a44abd6b49e03ffa1e55e1162f63a827792b7fcb417de0eb7f10445bf8c6142e"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr2_scaled_rn_fp8,
};

const NC_WRES_READ_NORM_DUAL: Kernel = Kernel {
    file: "nc_wres_read_norm_dual_gaudi2.o",
    pin: pin("d1ff40021d3f1f1f91e2946d74345d8e631285e0540e7f2285a876bfe66d2f4e8d51d5521cd1e3fed7f09c5102fac776"),
    operands: &[
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_read_norm_dual,
};

const NC_WRES_READ2_NORM_DUAL: Kernel = Kernel {
    file: "nc_wres_read2_norm_dual_gaudi2.o",
    pin: pin("82eb840041d693e676c390993d12beb9b7ad70b7d1920a3073b740c4cf6fc91efeaf1065928f7a97966431e85d3367b6"),
    operands: &[
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_read2_norm_dual,
};

const NC_WRES_WR_RN_DUAL: Kernel = Kernel {
    file: "nc_wres_wr_rn_dual_gaudi2.o",
    pin: pin("62e8425e8223627e14f25a3b32a1312455091eea93a2226686e23b696e8f34377dbd0d4a02e6df84dd3e1b2b1fcdffe7"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr_rn_dual,
};

const NC_WRES_WR_RN2_DUAL: Kernel = Kernel {
    file: "nc_wres_wr_rn2_dual_gaudi2.o",
    pin: pin("dc325eba62c2ff9937e58e37320619873491142adebb1d2beda128fc9f49e331126df1e8d832038b1c65c48dde5cce7e"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr_rn2_dual,
};

const NC_WRES_WR2_SCALED_RN_DUAL: Kernel = Kernel {
    file: "nc_wres_wr2_scaled_rn_dual_gaudi2.o",
    pin: pin("ec2793861ca50d3bd074d14c0741735881ac23a685ddd23a64a6d03b920e3723512ddb5b0bb6b1402b6389e91bb44dc2"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr2_scaled_rn_dual,
};

const NC_WRES_WR2_SCALED_RN2_DUAL: Kernel = Kernel {
    file: "nc_wres_wr2_scaled_rn2_dual_gaudi2.o",
    pin: pin("66d1a1b8ef6728bf1af496628e003b4bad99f8f70507da551e864c5495e829e7f4b850942ec4f1d9b4fc556cd49b11cb"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wr2_scaled_rn2_dual,
};

const NC_WRES_WRS_RN: Kernel = Kernel {
    file: "nc_wres_wrs_rn_gaudi2.o",
    pin: pin("298078a98a2a570534b9136f87d0372ffb2f4604a8bca348a5f2f585775bcb01a8caafcfca26380b37bae576592a4aa6"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wrs_rn,
};

const NC_WRES_WRS_RN2: Kernel = Kernel {
    file: "nc_wres_wrs_rn2_gaudi2.o",
    pin: pin("16844e180d67b3c78470f95ed58116b0b5be265cb77de9814ef8842f8ae5c5623a0f49ff5a0b864a070e9fef2267dba6"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
    ],
    validate: validate_wrs_rn2,
};

const NC_WRES_WRS_RN_FP8: Kernel = Kernel {
    file: "nc_wres_wrs_rn_fp8_gaudi2.o",
    pin: pin("35c70311f5b4c41ee3eb21cc3329032f33015bce905032f3b3ef7255d6bcb40e36f62ce3f0d0430f314217aeb679be74"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wrs_rn_fp8,
};

const NC_WRES_WRS_RN_DUAL: Kernel = Kernel {
    file: "nc_wres_wrs_rn_dual_gaudi2.o",
    pin: pin("2a4582489857139e779f1933bcdc53e576b5163319f51f9061fb9dd32a2ece452a75b322ff1c4e9dff561642a8fa954b"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wrs_rn_dual,
};

const NC_WRES_WRS_RN2_DUAL: Kernel = Kernel {
    file: "nc_wres_wrs_rn2_dual_gaudi2.o",
    pin: pin("6245986768744a4bb4f4194626433f16654ee2df58576faf51d012ca8231ebe46b8be26a85c98f5bbb5f6d24cb55e4c1"),
    operands: &[
        Input(Bf16),
        Input(Bf16),
        Input(Bf16),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(F32),
        Input(Bf16),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Bf16),
        Output(Fp8_143),
        Output(F32),
    ],
    validate: validate_wrs_rn2_dual,
};

fn check_dims(t: &[Tensor]) -> std::result::Result<(u32, u32, u32), PacketError> {
    let st = t.first().ok_or(PacketError::Job)?;
    let (h, s, rows) = (st.size[0], st.size[1], st.size[2]);
    if h == 0
        || h > MAX_DIM
        || !h.is_multiple_of(128)
        || s == 0
        || s > MAX_STREAMS
        || rows == 0
    {
        return Err(PacketError::Job);
    }
    Ok((h, s, rows))
}

fn validate_wr_rn(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

fn validate_wr_rn2(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_rn(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_rn2(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_read2_norm(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 1 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): FP8 fused wide-residual kernels require H % 256 == 0, H <= 8192,
// 1 <= S <= 8, rows >= 1, and exact [64, rows] per-row F32 act_scale spans.
fn validate_wr_rn_fp8(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): Scaled two-term fused wide-residual kernels require s_w=[H] BF16,
// s_a=[64, rows] F32, and disjoint streams_in/streams_out at emit time.
fn validate_wr2_scaled_rn(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_scaled_rn2(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_scaled_rn_fp8(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): Dual BF16+FP8 fused wide-residual kernels require H % 256 == 0,
// H <= 8192, 1 <= S <= 8, rows >= 1, pairwise disjoint output spans, and exact [64, rows] F32 act_scale.
fn validate_read_norm_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 1 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_read2_norm_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 1 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        4,
        [rows, 1],
        sp,
    )
}

fn validate_wr_rn_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        4,
        [rows, 1],
        sp,
    )
}

fn validate_wr_rn2_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        5,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_scaled_rn_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        4,
        [rows, 1],
        sp,
    )
}

fn validate_wr2_scaled_rn2_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        5,
        [rows, 1],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove single-input scaled wres_wrs_rn* validators enforce
// H <= MAX_DIM, H % 128 == 0 (H % 256 == 0 for FP8/dual), S <= MAX_STREAMS, rows > 0, and
// exact operand counts (10..=15 <= MAX_TENSORS = 16).
fn validate_wrs_rn(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
        ],
        2,
        [rows, 1],
        sp,
    )
}

fn validate_wrs_rn2(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_wrs_rn_fp8(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        3,
        [rows, 1],
        sp,
    )
}

fn validate_wrs_rn_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        4,
        [rows, 1],
        sp,
    )
}

fn validate_wrs_rn2_dual(t: &[Tensor], s_words: &[u32], sp: &IndexSpace) -> Checked {
    if s_words.len() != 2 {
        return Err(PacketError::Job);
    }
    let (h, s, rows) = check_dims(t)?;
    if !h.is_multiple_of(256) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h]),
            (F32, &[64, rows]),
            (F32, &[s]),
            (F32, &[s]),
            (F32, &[s]),
            (Bf16, &[h]),
            (F32, &[s]),
            (Bf16, &[h]),
            (Bf16, &[h, s, rows]),
            (Bf16, &[h, rows]),
            (Bf16, &[h, rows]),
            (Fp8_143, &[h, rows]),
            (F32, &[64, rows]),
        ],
        5,
        [rows, 1],
        sp,
    )
}

fn build_pinned(
    kernel: &Kernel,
    views: &[(Span, &[u32])],
    scalars: Vec<u32>,
    rows: u32,
) -> Result<(Pinned, Vec<Tensor>, Vec<u32>), String> {
    let tensors = views
        .iter()
        .map(|&(s, d)| Tensor::dense(s, d))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| format!("{}: {e}", kernel.file))?;
    let sp = rows_space(rows);
    let spec = KernelSpec {
        text_sha384: kernel.pin,
        operands: kernel.operands,
        scalar_words: scalars.len(),
        validate: kernel.validate,
    };
    (spec.validate)(&tensors, &scalars, &sp).map_err(|e| format!("{}: {e}", kernel.file))?;
    let p = Pinned {
        file: kernel.file,
        spec,
        scalars: &[],
        space: sp,
    };
    Ok((p, tensors, scalars))
}

fn emit_pinned(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    kernel: &Kernel,
    views: &[(Span, &[u32])],
    scalars: Vec<u32>,
    rows: u32,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let (p, tensors, scalars) = build_pinned(kernel, views, scalars, rows)?;
    on_pinned(&p)?;
    let launch = launcher.launch_pinned(&p, &tensors, &scalars)?;
    let idx = nodes.len();
    nodes.push(Node {
        op: Operation::Tpc(launch),
        after: after.to_vec(),
    });
    Ok(idx)
}

/// Fused `nc_wres_write` + 1 `nc_wres_read_norm` in a single pass over the `S` streams.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr_rn(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr_rn requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR_RN,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write` + 2 `nc_wres_read_norm`s (e.g. Dense FFN -> next mixer + shortcut MoE).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr_rn2(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr_rn2 requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR_RN2,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2` + 1 `nc_wres_read_norm` (e.g. final MoE -> final RMSNorm or next Dense).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_rn(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr2_rn requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_RN,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2` + 2 `nc_wres_read_norm`s (MoE -> next mixer + next shortcut MoE).
/// Turns 3 passes over the 3 streams into 1 pass, bit-exact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_rn2(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr2_rn2 requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_RN2,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused dual `nc_wres_read_norm` (stage entry -> block 0 mixer + block 0 shortcut MoE in 1 pass).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_read2_norm(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    norm_eps: f32,
    streams: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    out1: Span,
    out2: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_READ2_NORM,
        &[
            (streams, &[dim, num_streams, rows]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
        ],
        vec![norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write` + 1 quantizing FP8-143 `nc_wres_read_norm_fp8` in a single pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr_rn_fp8(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr_rn_fp8 requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR_RN_FP8,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2_s` (`update + extra_raw * s_w * s_a`) + 1 BF16 `nc_wres_read_norm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_scaled_rn(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr2_scaled_rn requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_SCALED_RN,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2_s` (`update + extra_raw * s_w * s_a`) + 2 BF16 `nc_wres_read_norm`s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_scaled_rn2(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr2_scaled_rn2 requires disjoint streams_in and streams_out".into());
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_SCALED_RN2,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2_s` (`update + extra_raw * s_w * s_a`) + 1 FP8-143 `nc_wres_read_norm_fp8`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_scaled_rn_fp8(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err(
            "emit_wres_wr2_scaled_rn_fp8 requires disjoint streams_in and streams_out".into(),
        );
    }
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_SCALED_RN_FP8,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

fn check_disjoint_outputs(name: &str, outs: &[Span]) -> Result<(), String> {
    for (i, &a) in outs.iter().enumerate() {
        for &b in &outs[i + 1..] {
            if a.overlaps(b) {
                return Err(format!("{name} requires pairwise disjoint output spans"));
            }
        }
    }
    Ok(())
}

/// Dual-output BF16+FP8 `nc_wres_read_norm_dual` in a single pass (emits BF16 `out1` AND
/// FP8-143 `out1_fp8` + `act_scale` bit-identical to `NcWresReadNorm` + `NcBf16ToFp8Row`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_read_norm_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    norm_eps: f32,
    streams: Span,
    read1_logit: Span,
    norm1_w: Span,
    out1: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    check_disjoint_outputs("emit_wres_read_norm_dual", &[out1, out1_fp8, act_scale])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_READ_NORM_DUAL,
        &[
            (streams, &[dim, num_streams, rows]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (out1, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused dual-output read1 (BF16+FP8) + BF16 read2 (stage entry -> mixer + MoE shortcut in 1 pass).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_read2_norm_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    norm_eps: f32,
    streams: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    out1: Span,
    out2: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    check_disjoint_outputs("emit_wres_read2_norm_dual", &[out1, out2, out1_fp8, act_scale])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_READ2_NORM_DUAL,
        &[
            (streams, &[dim, num_streams, rows]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write` + dual-output BF16+FP8 read1 in a single pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr_rn_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr_rn_dual requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs("emit_wres_wr_rn_dual", &[streams_out, out1, out1_fp8, act_scale])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR_RN_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write` + dual-output BF16+FP8 read1 + BF16 read2 in a single pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr_rn2_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wr_rn2_dual requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs(
        "emit_wres_wr_rn2_dual",
        &[streams_out, out1, out2, out1_fp8, act_scale],
    )?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR_RN2_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2_s` (`update + extra_raw * s_w * s_a`) + dual-output BF16+FP8 read1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_scaled_rn_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err(
            "emit_wres_wr2_scaled_rn_dual requires disjoint streams_in and streams_out".into(),
        );
    }
    check_disjoint_outputs(
        "emit_wres_wr2_scaled_rn_dual",
        &[streams_out, out1, out1_fp8, act_scale],
    )?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_SCALED_RN_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write2_s` (`update + extra_raw * s_w * s_a`) + dual-output BF16+FP8 read1 + BF16 read2 (16 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wr2_scaled_rn2_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update: Span,
    extra_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err(
            "emit_wres_wr2_scaled_rn2_dual requires disjoint streams_in and streams_out".into(),
        );
    }
    check_disjoint_outputs(
        "emit_wres_wr2_scaled_rn2_dual",
        &[streams_out, out1, out2, out1_fp8, act_scale],
    )?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WR2_SCALED_RN2_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (extra_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write_s` (`update_raw * s_w * s_a`) + 1 BF16 `nc_wres_read_norm` (10 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wrs_rn(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wrs_rn requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs("emit_wres_wrs_rn", &[streams_out, out1])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WRS_RN,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write_s` (`update_raw * s_w * s_a`) + 2 BF16 `nc_wres_read_norm`s (13 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wrs_rn2(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wrs_rn2 requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs("emit_wres_wrs_rn2", &[streams_out, out1, out2])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WRS_RN2,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write_s` (`update_raw * s_w * s_a`) + 1 FP8-143 `nc_wres_read_norm_fp8` (11 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wrs_rn_fp8(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wrs_rn_fp8 requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs("emit_wres_wrs_rn_fp8", &[streams_out, out1_fp8, act_scale])?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WRS_RN_FP8,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write_s` (`update_raw * s_w * s_a`) + dual-output BF16+FP8 read1 (12 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wrs_rn_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    streams_out: Span,
    out1: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wrs_rn_dual requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs(
        "emit_wres_wrs_rn_dual",
        &[streams_out, out1, out1_fp8, act_scale],
    )?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WRS_RN_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

/// Fused `nc_wres_write_s` (`update_raw * s_w * s_a`) + dual-output BF16+FP8 read1 + BF16 read2 (15 tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_wres_wrs_rn2_dual(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    norm_eps: f32,
    streams_in: Span,
    update_raw: Span,
    s_w: Span,
    s_a: Span,
    write_logit: Span,
    retention_logit: Span,
    read1_logit: Span,
    norm1_w: Span,
    read2_logit: Span,
    norm2_w: Span,
    streams_out: Span,
    out1: Span,
    out2: Span,
    out1_fp8: Span,
    act_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_wrs_rn2_dual requires disjoint streams_in and streams_out".into());
    }
    check_disjoint_outputs(
        "emit_wres_wrs_rn2_dual",
        &[streams_out, out1, out2, out1_fp8, act_scale],
    )?;
    emit_pinned(
        launcher,
        on_pinned,
        &NC_WRES_WRS_RN2_DUAL,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update_raw, &[dim, rows]),
            (s_w, &[dim]),
            (s_a, &[64, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (read1_logit, &[num_streams]),
            (norm1_w, &[dim]),
            (read2_logit, &[num_streams]),
            (norm2_w, &[dim]),
            (streams_out, &[dim, num_streams, rows]),
            (out1, &[dim, rows]),
            (out2, &[dim, rows]),
            (out1_fp8, &[dim, rows]),
            (act_scale, &[64, rows]),
        ],
        vec![max_forget.to_bits(), norm_eps.to_bits()],
        rows,
        after,
        nodes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_graph::Take;
    use g2cf_exec::arena::Arena;

    #[test]
    fn all_5_wres_fused_kernels_cover_exact_walked_grid_for_widths_1_to_1024() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
        let assert_grid = |p: &Pinned, rows: u32| {
            assert_eq!(p.space.grid, [rows, 1, 1, 1, 1], "{} grid mismatch", p.file);
            assert_eq!(p.space.base, [0; 5]);
            assert_eq!(p.space.first_tpc, 0);
            let mut cov = 0u64;
            let mut x = 0u32;
            while x < rows {
                let bx = p.space.box_size[0].min(rows - x);
                cov += u64::from(bx);
                x += bx;
            }
            assert_eq!(cov, u64::from(rows));
        };
        let mut seen = std::collections::BTreeSet::new();
        for dim in [3072u32, 5632u32] {
            let s = 3u32;
            let mut t = Take {
                from: arena.backing(),
                used: 0,
            };
            let st_in = t.take(dim * s, 1024, 2).unwrap();
            let st_out = t.take(dim * s, 1024, 2).unwrap();
            let upd = t.take(dim, 1024, 2).unwrap();
            let ex = t.take(dim, 1024, 2).unwrap();
            let out1 = t.take(dim, 1024, 2).unwrap();
            let out2 = t.take(dim, 1024, 2).unwrap();
            let lg = t.take(s, 1, 4).unwrap();
            let nw = t.take(dim, 1, 2).unwrap();
            let mf = 0.1f32.to_bits();
            let eps = 1e-5f32.to_bits();

            for rows in 1u32..=1024 {
                let st_b = u64::from(dim * s * rows) * 2;
                let r_b = u64::from(dim * rows) * 2;
                let si = st_in.subspan(0, st_b).unwrap();
                let so = st_out.subspan(0, st_b).unwrap();
                let u = upd.subspan(0, r_b).unwrap();
                let e = ex.subspan(0, r_b).unwrap();
                let o1 = out1.subspan(0, r_b).unwrap();
                let o2 = out2.subspan(0, r_b).unwrap();

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR_RN,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR_RN2,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_RN,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_RN2,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_READ2_NORM,
                    &[
                        (si, &[dim, s, rows]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                    ],
                    vec![eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);
            }
        }
        assert_eq!(seen.len(), 5, "expected all 5 fused wres kernels checked");
    }

    #[test]
    fn all_4_fp8_and_scaled_wres_fused_kernels_validate_widths_1_to_1024_and_reject_bad_shapes() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
        let assert_grid = |p: &Pinned, rows: u32| {
            assert_eq!(p.space.grid, [rows, 1, 1, 1, 1], "{} grid mismatch", p.file);
            assert_eq!(p.space.base, [0; 5]);
            assert_eq!(p.space.first_tpc, 0);
            let mut cov = 0u64;
            let mut x = 0u32;
            while x < rows {
                let bx = p.space.box_size[0].min(rows - x);
                cov += u64::from(bx);
                x += bx;
            }
            assert_eq!(cov, u64::from(rows));
        };
        let mut seen = std::collections::BTreeSet::new();
        for dim in [3072u32, 5632u32] {
            let s = 3u32;
            let mut t = Take {
                from: arena.backing(),
                used: 0,
            };
            let st_in = t.take(dim * s, 1024, 2).unwrap();
            let st_out = t.take(dim * s, 1024, 2).unwrap();
            let upd = t.take(dim, 1024, 2).unwrap();
            let ex = t.take(dim, 1024, 2).unwrap();
            let out1 = t.take(dim, 1024, 2).unwrap();
            let out2 = t.take(dim, 1024, 2).unwrap();
            let out_f8 = t.take(dim, 1024, 1).unwrap();
            let sc_row = t.take(64, 1024, 4).unwrap();
            let sa_row = t.take(64, 1024, 4).unwrap();
            let lg = t.take(s, 1, 4).unwrap();
            let nw = t.take(dim, 1, 2).unwrap();
            let sw = t.take(dim, 1, 2).unwrap();
            let mf = 0.1f32.to_bits();
            let eps = 1e-5f32.to_bits();

            for rows in 1u32..=1024 {
                let st_b = u64::from(dim * s * rows) * 2;
                let r_b = u64::from(dim * rows) * 2;
                let f8_b = u64::from(dim * rows);
                let sc_b = u64::from(64 * rows) * 4;
                let si = st_in.subspan(0, st_b).unwrap();
                let so = st_out.subspan(0, st_b).unwrap();
                let u = upd.subspan(0, r_b).unwrap();
                let e = ex.subspan(0, r_b).unwrap();
                let o1 = out1.subspan(0, r_b).unwrap();
                let o2 = out2.subspan(0, r_b).unwrap();
                let of8 = out_f8.subspan(0, f8_b).unwrap();
                let sc = sc_row.subspan(0, sc_b).unwrap();
                let sa = sa_row.subspan(0, sc_b).unwrap();

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR_RN_FP8,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_SCALED_RN,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (sw, &[dim]),
                        (sa, &[64, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_SCALED_RN2,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (sw, &[dim]),
                        (sa, &[64, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_SCALED_RN_FP8,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (sw, &[dim]),
                        (sa, &[64, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);
            }

            // Negative contract checks: H not multiple of 256 rejected by FP8 builds; bad scale width rejected.
            let bad_h = 128u32;
            let si_bad = st_in.subspan(0, u64::from(bad_h * s) * 2).unwrap();
            let so_bad = st_out.subspan(0, u64::from(bad_h * s) * 2).unwrap();
            let u_bad = upd.subspan(0, u64::from(bad_h) * 2).unwrap();
            let nw_bad = nw.subspan(0, u64::from(bad_h) * 2).unwrap();
            let f8_bad = out_f8.subspan(0, u64::from(bad_h)).unwrap();
            let sc_1 = sc_row.subspan(0, 64 * 4).unwrap();
            assert!(build_pinned(
                &NC_WRES_WR_RN_FP8,
                &[
                    (si_bad, &[bad_h, s, 1]),
                    (u_bad, &[bad_h, 1]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (nw_bad, &[bad_h]),
                    (so_bad, &[bad_h, s, 1]),
                    (f8_bad, &[bad_h, 1]),
                    (sc_1, &[64, 1]),
                ],
                vec![mf, eps],
                1,
            )
            .is_err());
            assert!(build_pinned(
                &NC_WRES_WR2_SCALED_RN_FP8,
                &[
                    (si_bad, &[bad_h, s, 1]),
                    (u_bad, &[bad_h, 1]),
                    (u_bad, &[bad_h, 1]),
                    (nw_bad, &[bad_h]),
                    (sc_1, &[64, 1]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (nw_bad, &[bad_h]),
                    (so_bad, &[bad_h, s, 1]),
                    (f8_bad, &[bad_h, 1]),
                    (sc_1, &[64, 1]),
                ],
                vec![mf, eps],
                1,
            )
            .is_err());
        }
        assert_eq!(seen.len(), 4, "expected all 4 new FP8/scaled fused wres kernels checked");
    }

    #[test]
    fn all_6_dual_wres_fused_kernels_validate_widths_1_to_1024_and_reject_bad_shapes() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
        let assert_grid = |p: &Pinned, rows: u32| {
            assert_eq!(p.space.grid, [rows, 1, 1, 1, 1], "{} grid mismatch", p.file);
            assert_eq!(p.space.base, [0; 5]);
            assert_eq!(p.space.first_tpc, 0);
            let mut cov = 0u64;
            let mut x = 0u32;
            while x < rows {
                let bx = p.space.box_size[0].min(rows - x);
                cov += u64::from(bx);
                x += bx;
            }
            assert_eq!(cov, u64::from(rows));
        };
        let mut seen = std::collections::BTreeSet::new();
        for dim in [3072u32, 5632u32] {
            let s = 3u32;
            let mut t = Take { from: arena.backing(), used: 0 };
            let st_in = t.take(dim * s, 1024, 2).unwrap();
            let st_out = t.take(dim * s, 1024, 2).unwrap();
            let upd = t.take(dim, 1024, 2).unwrap();
            let ex = t.take(dim, 1024, 2).unwrap();
            let out1 = t.take(dim, 1024, 2).unwrap();
            let out2 = t.take(dim, 1024, 2).unwrap();
            let out_f8 = t.take(dim, 1024, 1).unwrap();
            let sc_row = t.take(64, 1024, 4).unwrap();
            let sa_row = t.take(64, 1024, 4).unwrap();
            let lg = t.take(s, 1, 4).unwrap();
            let nw = t.take(dim, 1, 2).unwrap();
            let sw = t.take(dim, 1, 2).unwrap();
            let mf = 0.1f32.to_bits();
            let eps = 1e-5f32.to_bits();

            for rows in 1u32..=1024 {
                let st_b = u64::from(dim * s * rows) * 2;
                let r_b = u64::from(dim * rows) * 2;
                let f8_b = u64::from(dim * rows);
                let sc_b = u64::from(64 * rows) * 4;
                let si = st_in.subspan(0, st_b).unwrap();
                let so = st_out.subspan(0, st_b).unwrap();
                let u = upd.subspan(0, r_b).unwrap();
                let e = ex.subspan(0, r_b).unwrap();
                let o1 = out1.subspan(0, r_b).unwrap();
                let o2 = out2.subspan(0, r_b).unwrap();
                let of8 = out_f8.subspan(0, f8_b).unwrap();
                let sc = sc_row.subspan(0, sc_b).unwrap();
                let sa = sa_row.subspan(0, sc_b).unwrap();

                let (p, _, _) = build_pinned(
                    &NC_WRES_READ_NORM_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (o1, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_READ2_NORM_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR_RN_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR_RN2_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_SCALED_RN_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (sw, &[dim]),
                        (sa, &[64, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WR2_SCALED_RN2_DUAL,
                    &[
                        (si, &[dim, s, rows]),
                        (u, &[dim, rows]),
                        (e, &[dim, rows]),
                        (sw, &[dim]),
                        (sa, &[64, rows]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (lg, &[s]),
                        (nw, &[dim]),
                        (so, &[dim, s, rows]),
                        (o1, &[dim, rows]),
                        (o2, &[dim, rows]),
                        (of8, &[dim, rows]),
                        (sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
                assert_grid(&p, rows);
            }

            // Negative contract checks: H not multiple of 256 rejected by all dual builds.
            let bad_h = 128u32;
            let si_bad = st_in.subspan(0, u64::from(bad_h * s) * 2).unwrap();
            let so_bad = st_out.subspan(0, u64::from(bad_h * s) * 2).unwrap();
            let u_bad = upd.subspan(0, u64::from(bad_h) * 2).unwrap();
            let o1_bad = out1.subspan(0, u64::from(bad_h) * 2).unwrap();
            let o2_bad = out2.subspan(0, u64::from(bad_h) * 2).unwrap();
            let nw_bad = nw.subspan(0, u64::from(bad_h) * 2).unwrap();
            let f8_bad = out_f8.subspan(0, u64::from(bad_h)).unwrap();
            let sc_1 = sc_row.subspan(0, 64 * 4).unwrap();
            assert!(build_pinned(
                &NC_WRES_READ_NORM_DUAL,
                &[
                    (si_bad, &[bad_h, s, 1]),
                    (lg, &[s]),
                    (nw_bad, &[bad_h]),
                    (o1_bad, &[bad_h, 1]),
                    (f8_bad, &[bad_h, 1]),
                    (sc_1, &[64, 1]),
                ],
                vec![eps],
                1,
            )
            .is_err());
            assert!(build_pinned(
                &NC_WRES_WR2_SCALED_RN2_DUAL,
                &[
                    (si_bad, &[bad_h, s, 1]),
                    (u_bad, &[bad_h, 1]),
                    (u_bad, &[bad_h, 1]),
                    (nw_bad, &[bad_h]),
                    (sc_1, &[64, 1]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (lg, &[s]),
                    (nw_bad, &[bad_h]),
                    (lg, &[s]),
                    (nw_bad, &[bad_h]),
                    (so_bad, &[bad_h, s, 1]),
                    (o1_bad, &[bad_h, 1]),
                    (o2_bad, &[bad_h, 1]),
                    (f8_bad, &[bad_h, 1]),
                    (sc_1, &[64, 1]),
                ],
                vec![mf, eps],
                1,
            )
            .is_err());
            assert!(check_disjoint_outputs("test", &[o1_bad, o1_bad]).is_err());
        }
        assert_eq!(seen.len(), 6, "expected all 6 dual BF16+FP8 fused wres kernels checked");
    }

    #[test]
    #[ignore = "needs a NemoChonk card"]
    fn card_wres_fused_exact_and_speedup_nano_and_flash() {
        use crate::engine::{
            direct_vit::card_tests::{path, with_room},
            nemochonk::experts::direct_kernels::{space_1d, space_2d, DEFS, K},
        };
        use g2cf_exec::{
            kernel::Kernel as Object,
            runtime::dag::DagSession,
            tpc::Cache,
        };

        let dir = path("GAUDIUM_KERNELS");
        let model_dir = path("GAUDIUM_MODEL");

        with_room(&model_dir, 1 << 30, true, |session, live| {
            live.set_phase("prefill", "N3 R1 #11 fused wres exactness and device trace");
            let buf = session.alloc_hbm_aligned(512 << 20, 4096).unwrap();

            let stage_one = |session: &mut DagSession, file: &str, spec: &KernelSpec<'static>| {
                let bytes = std::fs::read(dir.join(file)).unwrap();
                let obj = Object::elf(&bytes, ".text").unwrap();
                let auth = spec.authenticate(obj).unwrap();
                let staged = session.stage_kernel(&auth).unwrap();
                (bytes, staged)
            };

            let mut rng = 0x5752_4553_1234_u64;
            let mut next_bf16 = |scale: f32| -> u16 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let f = (((rng >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0) * scale;
                (f.to_bits() >> 16) as u16
            };
            let to_bytes_u16 = |v: &[u16]| -> Vec<u8> {
                let mut b = Vec::with_capacity(v.len() * 2);
                for &x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                b
            };
            let to_bytes_f32 = |v: &[f32]| -> Vec<u8> {
                let mut b = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                b
            };
            let cap_med = |session: &mut DagSession, dag: &g2cf_exec::runtime::dag::PreparedDag| -> f64 {
                session.run(dag).unwrap();
                let mut v = [0u64; 3];
                for slot in &mut v {
                    let (sp, _) = crate::engine::direct_trace::capture(session, dag).unwrap();
                    *slot = sp.span;
                }
                v.sort_unstable();
                v[1] as f64 / 50.0
            };

            let d_wr = &DEFS[K::NcWresWrite.idx()];
            let d_wr2 = &DEFS[K::NcWresWrite2.idx()];
            let d_rn = &DEFS[K::NcWresReadNorm.idx()];
            let sp_wr = KernelSpec { text_sha384: d_wr.pin, operands: d_wr.operands, scalar_words: d_wr.scalars, validate: d_wr.validate };
            let sp_wr2 = KernelSpec { text_sha384: d_wr2.pin, operands: d_wr2.operands, scalar_words: d_wr2.scalars, validate: d_wr2.validate };
            let sp_rn = KernelSpec { text_sha384: d_rn.pin, operands: d_rn.operands, scalar_words: d_rn.scalars, validate: d_rn.validate };
            let sp_f1 = KernelSpec { text_sha384: NC_WRES_WR_RN.pin, operands: NC_WRES_WR_RN.operands, scalar_words: 2, validate: NC_WRES_WR_RN.validate };
            let sp_f2 = KernelSpec { text_sha384: NC_WRES_WR2_RN2.pin, operands: NC_WRES_WR2_RN2.operands, scalar_words: 2, validate: NC_WRES_WR2_RN2.validate };

            let (b_wr, s_wr) = stage_one(session, d_wr.file, &sp_wr);
            let (b_wr2, s_wr2) = stage_one(session, d_wr2.file, &sp_wr2);
            let (b_rn, s_rn) = stage_one(session, d_rn.file, &sp_rn);
            let (b_f1, s_f1) = stage_one(session, NC_WRES_WR_RN.file, &sp_f1);
            let (b_f2, s_f2) = stage_one(session, NC_WRES_WR2_RN2.file, &sp_f2);
            let a_wr = sp_wr.authenticate(Object::elf(&b_wr, ".text").unwrap()).unwrap();
            let a_wr2 = sp_wr2.authenticate(Object::elf(&b_wr2, ".text").unwrap()).unwrap();
            let a_rn = sp_rn.authenticate(Object::elf(&b_rn, ".text").unwrap()).unwrap();
            let a_f1 = sp_f1.authenticate(Object::elf(&b_f1, ".text").unwrap()).unwrap();
            let a_f2 = sp_f2.authenticate(Object::elf(&b_f2, ".text").unwrap()).unwrap();

            for (label, dim) in [("Nano(H=3072)", 3072u32), ("Flash(H=5632)", 5632u32)] {
                let s = 3u32;
                let max_t = 1024u32;
                let mut all = Take { from: buf.span(), used: 0 };
                let st_in = all.take(dim * s, max_t, 2).unwrap();
                let st_ref = all.take(dim * s, max_t, 2).unwrap();
                let st_fus = all.take(dim * s, max_t, 2).unwrap();
                let upd = all.take(dim, max_t, 2).unwrap();
                let ext = all.take(dim, max_t, 2).unwrap();
                let o1_ref = all.take(dim, max_t, 2).unwrap();
                let o2_ref = all.take(dim, max_t, 2).unwrap();
                let o1_fus = all.take(dim, max_t, 2).unwrap();
                let o2_fus = all.take(dim, max_t, 2).unwrap();
                let w_lg = all.take(s, 1, 4).unwrap();
                let ret_lg = all.take(s, 1, 4).unwrap();
                let r1_lg = all.take(s, 1, 4).unwrap();
                let r2_lg = all.take(s, 1, 4).unwrap();
                let nw1 = all.take(dim, 1, 2).unwrap();
                let nw2 = all.take(dim, 1, 2).unwrap();

                let put = |session: &mut DagSession, sp: Span, data: &[u8]| {
                    let base = sp.address() - buf.address();
                    let chunk = 16usize << 20;
                    let mut off = 0usize;
                    while off < data.len() {
                        let end = (off + chunk).min(data.len());
                        session.upload_range(buf, base + off as u64, &data[off..end]).unwrap();
                        off = end;
                    }
                };
                put(session, st_in, &to_bytes_u16(&(0..(dim * s * max_t) as usize).map(|_| next_bf16(2.0)).collect::<Vec<_>>()));
                put(session, upd, &to_bytes_u16(&(0..(dim * max_t) as usize).map(|_| next_bf16(1.0)).collect::<Vec<_>>()));
                put(session, ext, &to_bytes_u16(&(0..(dim * max_t) as usize).map(|_| next_bf16(1.0)).collect::<Vec<_>>()));
                put(session, nw1, &to_bytes_u16(&(0..dim as usize).map(|_| next_bf16(1.0)).collect::<Vec<_>>()));
                put(session, nw2, &to_bytes_u16(&(0..dim as usize).map(|_| next_bf16(1.0)).collect::<Vec<_>>()));
                put(session, w_lg, &to_bytes_f32(&[-1.2, 0.3, 0.8]));
                put(session, ret_lg, &to_bytes_f32(&[2.5, 4.1, -0.4]));
                put(session, r1_lg, &to_bytes_f32(&[-0.3, 0.2, 0.9]));
                put(session, r2_lg, &to_bytes_f32(&[0.7, -0.8, 0.1]));

                let mf = 0.1f32.to_bits();
                let eps = 1e-5f32.to_bits();
                eprintln!("\n=== R1 #11 FUSED WRES DEVICE TRACE: {label} ===");
                for &rows in &[1u32, 4, 64, 256, 1024] {
                    let st_b = u64::from(dim * s * rows) * 2;
                    let r_b = u64::from(dim * rows) * 2;
                    let si = st_in.subspan(0, st_b).unwrap();
                    let sr = st_ref.subspan(0, st_b).unwrap();
                    let sf = st_fus.subspan(0, st_b).unwrap();
                    let u = upd.subspan(0, r_b).unwrap();
                    let e = ext.subspan(0, r_b).unwrap();
                    let r1 = o1_ref.subspan(0, r_b).unwrap();
                    let r2 = o2_ref.subspan(0, r_b).unwrap();
                    let f1 = o1_fus.subspan(0, r_b).unwrap();
                    let f2 = o2_fus.subspan(0, r_b).unwrap();

                    let d_sep3 = session.prepare(|b| {
                        let t_wr2 = [
                            Tensor::dense(si, &[dim, s, rows])?, Tensor::dense(u, &[dim, rows])?, Tensor::dense(e, &[dim, rows])?,
                            Tensor::dense(w_lg, &[s])?, Tensor::dense(ret_lg, &[s])?, Tensor::dense(sr, &[dim, s, rows])?,
                        ];
                        let t_rn1 = [
                            Tensor::dense(sr, &[dim, s, rows])?, Tensor::dense(r1_lg, &[s])?, Tensor::dense(nw1, &[dim])?, Tensor::dense(r1, &[dim, rows])?,
                        ];
                        let t_rn2 = [
                            Tensor::dense(sr, &[dim, s, rows])?, Tensor::dense(r2_lg, &[s])?, Tensor::dense(nw2, &[dim])?, Tensor::dense(r2, &[dim, rows])?,
                        ];
                        let n0 = b.tpc_launch(s_wr2, &a_wr2, &t_wr2, &[mf], space_2d(dim / 128, rows).unwrap(), Cache::Prefetch)?;
                        let n1 = b.tpc_launch(s_rn, &a_rn, &t_rn1, &[eps], space_1d(rows).unwrap(), Cache::Prefetch)?;
                        let n2 = b.tpc_launch(s_rn, &a_rn, &t_rn2, &[eps], space_1d(rows).unwrap(), Cache::Prefetch)?;
                        Ok(vec![
                            Node { op: Operation::Tpc(n0), after: vec![] },
                            Node { op: Operation::Tpc(n1), after: vec![0] },
                            Node { op: Operation::Tpc(n2), after: vec![0] },
                        ])
                    }).unwrap();
                    let d_fus3 = session.prepare(|b| {
                        let t = [
                            Tensor::dense(si, &[dim, s, rows])?, Tensor::dense(u, &[dim, rows])?, Tensor::dense(e, &[dim, rows])?,
                            Tensor::dense(w_lg, &[s])?, Tensor::dense(ret_lg, &[s])?,
                            Tensor::dense(r1_lg, &[s])?, Tensor::dense(nw1, &[dim])?,
                            Tensor::dense(r2_lg, &[s])?, Tensor::dense(nw2, &[dim])?,
                            Tensor::dense(sf, &[dim, s, rows])?, Tensor::dense(f1, &[dim, rows])?, Tensor::dense(f2, &[dim, rows])?,
                        ];
                        let n0 = b.tpc_launch(s_f2, &a_f2, &t, &[mf, eps], rows_space(rows), Cache::Prefetch)?;
                        Ok(vec![Node { op: Operation::Tpc(n0), after: vec![] }])
                    }).unwrap();

                    let sep3_us = cap_med(session, &d_sep3);
                    let fus3_us = cap_med(session, &d_fus3);
                    let g_sr = session.download_range(buf, sr.address() - buf.address(), st_b).unwrap();
                    let g_sf = session.download_range(buf, sf.address() - buf.address(), st_b).unwrap();
                    let g_r1 = session.download_range(buf, r1.address() - buf.address(), r_b).unwrap();
                    let g_f1 = session.download_range(buf, f1.address() - buf.address(), r_b).unwrap();
                    let g_r2 = session.download_range(buf, r2.address() - buf.address(), r_b).unwrap();
                    let g_f2 = session.download_range(buf, f2.address() - buf.address(), r_b).unwrap();
                    assert_eq!(g_sf, g_sr, "{label} T={rows} wr2_rn2 streams bit diff!");
                    assert_eq!(g_f1, g_r1, "{label} T={rows} wr2_rn2 out1 bit diff!");
                    assert_eq!(g_f2, g_r2, "{label} T={rows} wr2_rn2 out2 bit diff!");

                    let d_sep2 = session.prepare(|b| {
                        let t_wr = [
                            Tensor::dense(si, &[dim, s, rows])?, Tensor::dense(u, &[dim, rows])?,
                            Tensor::dense(w_lg, &[s])?, Tensor::dense(ret_lg, &[s])?, Tensor::dense(sr, &[dim, s, rows])?,
                        ];
                        let t_rn1 = [
                            Tensor::dense(sr, &[dim, s, rows])?, Tensor::dense(r1_lg, &[s])?, Tensor::dense(nw1, &[dim])?, Tensor::dense(r1, &[dim, rows])?,
                        ];
                        let n0 = b.tpc_launch(s_wr, &a_wr, &t_wr, &[mf], space_2d(dim / 128, rows).unwrap(), Cache::Prefetch)?;
                        let n1 = b.tpc_launch(s_rn, &a_rn, &t_rn1, &[eps], space_1d(rows).unwrap(), Cache::Prefetch)?;
                        Ok(vec![
                            Node { op: Operation::Tpc(n0), after: vec![] },
                            Node { op: Operation::Tpc(n1), after: vec![0] },
                        ])
                    }).unwrap();
                    let d_fus2 = session.prepare(|b| {
                        let t = [
                            Tensor::dense(si, &[dim, s, rows])?, Tensor::dense(u, &[dim, rows])?,
                            Tensor::dense(w_lg, &[s])?, Tensor::dense(ret_lg, &[s])?,
                            Tensor::dense(r1_lg, &[s])?, Tensor::dense(nw1, &[dim])?,
                            Tensor::dense(sf, &[dim, s, rows])?, Tensor::dense(f1, &[dim, rows])?,
                        ];
                        let n0 = b.tpc_launch(s_f1, &a_f1, &t, &[mf, eps], rows_space(rows), Cache::Prefetch)?;
                        Ok(vec![Node { op: Operation::Tpc(n0), after: vec![] }])
                    }).unwrap();
                    let sep2_us = cap_med(session, &d_sep2);
                    let fus2_us = cap_med(session, &d_fus2);
                    let g_sr = session.download_range(buf, sr.address() - buf.address(), st_b).unwrap();
                    let g_sf = session.download_range(buf, sf.address() - buf.address(), st_b).unwrap();
                    let g_r1 = session.download_range(buf, r1.address() - buf.address(), r_b).unwrap();
                    let g_f1 = session.download_range(buf, f1.address() - buf.address(), r_b).unwrap();
                    assert_eq!(g_sf, g_sr, "{label} T={rows} wr_rn streams bit diff!");
                    assert_eq!(g_f1, g_r1, "{label} T={rows} wr_rn out1 bit diff!");

                    eprintln!(
                        "  T={rows:4} | wr2+2rn: sep={sep3_us:6.1}us -> fus={fus3_us:6.1}us ({:.2}x) | wr+1rn: sep={sep2_us:6.1}us -> fus={fus2_us:6.1}us ({:.2}x) [0 bit diffs]",
                        sep3_us / fus3_us,
                        sep2_us / fus2_us,
                    );
                    session.release(d_sep3).unwrap();
                    session.release(d_fus3).unwrap();
                    session.release(d_sep2).unwrap();
                    session.release(d_fus2).unwrap();
                }
            }
        });
    }

    #[test]
    fn all_5_single_input_scaled_wrs_kernels_validate_widths_1_to_1024_and_reject_bad_shapes() {
        let arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for dim in [3072u32, 5632u32] {
            let s = 3u32;
            let mut t = Take { from: arena.backing(), used: 0 };
            let st_in = t.take(dim * s, 1024, 2).unwrap();
            let st_out = t.take(dim * s, 1024, 2).unwrap();
            let upd = t.take(dim, 1024, 2).unwrap();
            let sw = t.take(dim, 1, 2).unwrap();
            let sa = t.take(64, 1024, 4).unwrap();
            let out1 = t.take(dim, 1024, 2).unwrap();
            let out2 = t.take(dim, 1024, 2).unwrap();
            let f8 = t.take(dim, 1024, 1).unwrap();
            let asc = t.take(64, 1024, 4).unwrap();
            let lg = t.take(s, 1, 4).unwrap();
            let nw = t.take(dim, 1, 2).unwrap();
            let mf = 0.1f32.to_bits();
            let eps = 1e-5f32.to_bits();

            for rows in [1u32, 2, 4, 8, 16, 32, 64, 256, 512, 992, 1024] {
                let st_b = u64::from(dim * s * rows) * 2;
                let r_b = u64::from(dim * rows) * 2;
                let f8_b = u64::from(dim * rows);
                let sc_b = u64::from(64 * rows) * 4;
                let si = st_in.subspan(0, st_b).unwrap();
                let so = st_out.subspan(0, st_b).unwrap();
                let u = upd.subspan(0, r_b).unwrap();
                let sac = sa.subspan(0, sc_b).unwrap();
                let o1 = out1.subspan(0, r_b).unwrap();
                let o2 = out2.subspan(0, r_b).unwrap();
                let o_f8 = f8.subspan(0, f8_b).unwrap();
                let o_sc = asc.subspan(0, sc_b).unwrap();

                let (p, _, _) = build_pinned(
                    &NC_WRES_WRS_RN,
                    &[
                        (si, &[dim, s, rows]), (u, &[dim, rows]), (sw, &[dim]), (sac, &[64, rows]),
                        (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[dim]),
                        (so, &[dim, s, rows]), (o1, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WRS_RN2,
                    &[
                        (si, &[dim, s, rows]), (u, &[dim, rows]), (sw, &[dim]), (sac, &[64, rows]),
                        (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[dim]), (lg, &[s]), (nw, &[dim]),
                        (so, &[dim, s, rows]), (o1, &[dim, rows]), (o2, &[dim, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WRS_RN_FP8,
                    &[
                        (si, &[dim, s, rows]), (u, &[dim, rows]), (sw, &[dim]), (sac, &[64, rows]),
                        (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[dim]),
                        (so, &[dim, s, rows]), (o_f8, &[dim, rows]), (o_sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WRS_RN_DUAL,
                    &[
                        (si, &[dim, s, rows]), (u, &[dim, rows]), (sw, &[dim]), (sac, &[64, rows]),
                        (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[dim]),
                        (so, &[dim, s, rows]), (o1, &[dim, rows]), (o_f8, &[dim, rows]), (o_sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);

                let (p, _, _) = build_pinned(
                    &NC_WRES_WRS_RN2_DUAL,
                    &[
                        (si, &[dim, s, rows]), (u, &[dim, rows]), (sw, &[dim]), (sac, &[64, rows]),
                        (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[dim]), (lg, &[s]), (nw, &[dim]),
                        (so, &[dim, s, rows]), (o1, &[dim, rows]), (o2, &[dim, rows]),
                        (o_f8, &[dim, rows]), (o_sc, &[64, rows]),
                    ],
                    vec![mf, eps],
                    rows,
                )
                .unwrap();
                seen.insert(p.file);
            }
        }
        assert_eq!(seen.len(), 5);

        // Negative: H=128 rejected by FP8/dual wrs builds (requires H % 256 == 0).
        let mut t = Take { from: arena.backing(), used: 0 };
        let d = 128u32;
        let s = 3u32;
        let si = t.take(d * s, 1, 2).unwrap();
        let so = t.take(d * s, 1, 2).unwrap();
        let u = t.take(d, 1, 2).unwrap();
        let sw = t.take(d, 1, 2).unwrap();
        let sa = t.take(64, 1, 4).unwrap();
        let lg = t.take(s, 1, 4).unwrap();
        let nw = t.take(d, 1, 2).unwrap();
        let o1 = t.take(d, 1, 2).unwrap();
        let o_f8 = t.take(d, 1, 1).unwrap();
        let o_sc = t.take(64, 1, 4).unwrap();
        assert!(build_pinned(
            &NC_WRES_WRS_RN_FP8,
            &[
                (si, &[d, s, 1]), (u, &[d, 1]), (sw, &[d]), (sa, &[64, 1]),
                (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[d]),
                (so, &[d, s, 1]), (o_f8, &[d, 1]), (o_sc, &[64, 1]),
            ],
            vec![0.1f32.to_bits(), 1e-5f32.to_bits()],
            1,
        )
        .is_err());
        assert!(build_pinned(
            &NC_WRES_WRS_RN_DUAL,
            &[
                (si, &[d, s, 1]), (u, &[d, 1]), (sw, &[d]), (sa, &[64, 1]),
                (lg, &[s]), (lg, &[s]), (lg, &[s]), (nw, &[d]),
                (so, &[d, s, 1]), (o1, &[d, 1]), (o_f8, &[d, 1]), (o_sc, &[64, 1]),
            ],
            vec![0.1f32.to_bits(), 1e-5f32.to_bits()],
            1,
        )
        .is_err());
    }
}

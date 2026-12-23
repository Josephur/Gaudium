//! Pinned long-context views. The target writes one query and places
//! each key and value at its absolute page and row. The draft wraps
//! independently and retains the checkpoint's sliding window.
use super::*;
use crate::engine::direct_abi::Sig;
use g2cf_exec::{packets::PacketError, tpc::{IndexSpace, Tensor, ValidateArgs}};
use std::collections::BTreeMap;

/// The pages of the longest context Direct Qwen3.8 addresses (`DIRECT_REACH`).
const PAGES: u32 = (crate::engine::qwen3::DIRECT_REACH / crate::engine::qwen3::KV_CHUNK) as u32;
/// The third dimension of a layer's whole K/V cache, pages × 4 heads, follows the served context.
const KV: u32 = crate::engine::direct_abi::extent(PAGES * 4);
/// The group cursor lines, one per 16,384-row group of the served context.
const GROUP_LINES: u32 = crate::engine::direct_abi::extent(PAGES / 4);
/// The fold slots of a paired tile's workspace, pages × 4 heads of the served context.
const SLOTS: u32 = KV;
/// The fold slots a compact-statistics fold reads: no more pages than its VLM weights hold.
// TODO(rusty-bends-overhaul): a compact fold never reads more pages than DIRECT_COMPACT_PAGES.
const COMPACT_SLOTS: u32 =
    crate::engine::direct_abi::extent(crate::engine::qwen3::DIRECT_COMPACT_PAGES as u32 * 4);
/// The rows of the RoPE tables the long programs are built with: their programs' positions (at
/// least the native 262,144, and the served context above them), and for the drafter 256 more.
/// Any count a kernel's 32-bit row index reaches; the layout holds exactly the rows it plans.
const ROPE: u32 = crate::engine::direct_abi::extent(i32::MAX as u32);

const ATTN_PREPRQ_PIN: [u8; 48] = pin("b8a79fc2e2852f1d62a4d2768fb23afdd88250a02c5b426cc83758f826ce9ba4551d8e0f0b533df246d48fc549c0ebf2");
const DS_CTXR_PIN: [u8; 48] = pin("67a4d8a838ad407ac1c6741f30ed712dac0c872aa554ae45701c56dc01faeda1ff76d4125ef914afba369c7da4c7420b");
const DS_SOFTR_PIN: [u8; 48] = pin("179969571b8e7e8b37cdb24c75c6bf9640278c038ca106d58b8a8e1c7cdd8e28192a3796492a1f1fbf04180ae33b8bcc");

macro_rules! page {
    ($t:literal) => {
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prep_gaudi2.o",ATTN_PREP_PIN,space([28,1,1,1,1],[2,1,1,1,1]),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Output(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,4096,KV],Output(Bf16)=>[256,4096,KV]),
    }
    };
    // Paired 512-row prompt tiles: the same, with the queries then scaled
    // as gaudium_attn_qs16 scales them, for the attention workspace.
    (query $t:literal) => {
    Entry {
        guid: "gaudium_attn_prepq",
        params: &[0],
        program: signature!("attn_preprq_gaudi2.o",ATTN_PREPRQ_PIN,space([28,$t,1,1,1],[28,u32::div_ceil($t, 24),1,1,1]),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Output(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,4096,KV],Output(Bf16)=>[256,4096,KV]),
    }
    };
    // Prompt tiles: every TPC takes a block of rows of all 28 head points.
    (rows $t:literal) => {
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prepr_gaudi2.o",ATTN_PREPR_PIN,space([28,$t,1,1,1],[28,u32::div_ceil($t, 24),1,1,1]),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Output(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,4096,KV],Output(Bf16)=>[256,4096,KV]),
    }
    };
}

// The same preps with FP8 K/V: the layer's scale table after the cursor, K and V stored in FP8
// (V as the retained copy holds it), and the queries scaled for the FP8 keys. BF16 queries for the
// prompt tiles, FP8 ones for the decode widths.
const ATTN_PREPRK8_PIN: [u8; 48] = pin("d21e14c0eb8a23db35fbe317b5a331ed2c52de6e46d67f8a5d36642be6c6ca5481c419eb80672c174e9ae794d4a061f8");
const ATTN_PREPRK8Q_PIN: [u8; 48] = pin("e3e2a6dd748af4d19343b3c55548d284e1ba7f2afafae64f7e92ea21a3981de0b1049d7e0b94994ec8f5c0dbc5c7c8f5");
macro_rules! prep8 {
    ($guid:literal, $file:literal, $pin:ident, $q:ident, $t:literal, $box:expr) => {
    Entry {
        guid: $guid,
        params: &[0],
        program: signature!($file,$pin,space([28,$t,1,1,1],$box),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Input(F32)=>[32],Output($q)=>[256,6 * $t,4],Output(Fp8_143)=>[256,4096,KV],Output(Fp8_143)=>[256,4096,KV]),
    }
    };
    (rows $t:literal) => {
        prep8!("gaudium_attn_prepk8", "attn_preprk8_gaudi2.o", ATTN_PREPRK8_PIN, Bf16, $t, [28,u32::div_ceil($t, 24),1,1,1])
    };
    (decode $t:literal, $heads:literal) => {
        prep8!("gaudium_attn_prepk8q", "attn_preprk8q_gaudi2.o", ATTN_PREPRK8Q_PIN, Fp8_143, $t, [$heads,1,1,1,1])
    };
}

macro_rules! ring {
    ($t:literal) => {
    Entry {
        guid: "gaudium_ds_ctxr",
        params: &[],
        program: signature!("ds_ctxr_gaudi2.o",DS_CTXR_PIN,space([8,1,1,1,1],[1,1,1,1,1 ]),[$t,10496],
            Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[128],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Input(I32)=>[$t],Input(I32)=>[2],Output(Bf16)=>[128,10496,8],Output(Bf16)=>[128,10496,8]),
    }
    };
}

pub(super) const QS_PIN: [u8; 48]=pin("fb45eecc15db16bbefacfbddbe2f15d40af629bffe81d56c43894e0dfe4a2153cb22e9cdd7ab167df368399d9f82fc60");
pub(super) const SOFT16_PIN: [u8; 48]=pin("ebe09028ecf5e99d72e710814caeb4c055f521b1eb88b2592850b05e83ddefd86942302d3ff872c4c07e17dd6f4925b0");

macro_rules! half {
    ($t:literal, $base:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16",
            params: &[$t, 1, 0, $base, 1],
            program: signature!("attn_softmax16poly_gaudi2.o",SOFT16_PIN,
                space([6 * $t,4,1,1,1],[$t/4,4,1,1,1]),[$t,1,0,$base],
                Input(Bf16)=>[4096,6 * $t,4],Input(I32)=>[1],
                Output(Fp8_143)=>[4096,6 * $t,4],Output(F32)=>[64,2,6 * $t,4]),
        }
    }
}
// Half the query heads of one head of a page: three heads of 512 rows in
// 64-row boxes, one per TPC.
macro_rules! head_half {
    ($t:literal, $base:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16",
            params: &[$t, 1, 0, $base, 1],
            program: signature!("attn_softmax16poly_gaudi2.o",SOFT16_PIN,
                space([3 * $t,1,1,1,1],[$t/8,1,1,1,1]),[$t,1,0,$base],
                Input(Bf16)=>[4096,3 * $t,1],Input(I32)=>[1],
                Output(Fp8_143)=>[4096,3 * $t,1],Output(F32)=>[64,2,3 * $t,1]),
        }
    }
}
// All four pages of a group for a decode width with FP8 K/V.
macro_rules! group_half {
    ($t:literal, $tile:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16",
            params: &[$t, 4, 0, 0, 1],
            program: signature!("attn_softmax16poly_gaudi2.o",SOFT16_PIN,
                space([6 * $t,16,1,1,1],[$tile,16,1,1,1]),[$t,4,0,0],
                Input(Bf16)=>[4096,6 * $t,16],Input(I32)=>[1],
                Output(Fp8_143)=>[4096,6 * $t,16],Output(F32)=>[64,2,6 * $t,16]),
        }
    }
}
const KEXP8_PIN: [u8; 48]=pin("80e3675d9538bce682b1f1975d62af725c3cc376d6a2c9f1223aa425aba0f30c6ccbfe2bfc707a67fad77f3395870874");
// One page of an FP8 key cache widened to BF16 for a prompt tile's score products.
macro_rules! kexp8 {
    () => {
        Entry {
            guid: "gaudium_attn_kexp8",
            params: &[],
            program: signature!("attn_kexp8_gaudi2.o",KEXP8_PIN,
                space([256,4,1,1,1],[11,4,1,1,1]),[],
                Input(Fp8_143)=>[256,4096,4],Output(Bf16)=>[256,4096,4]),
        }
    };
}
const SOFT16C_PIN: [u8; 48]=pin("45f0844ec29f8d1299f3e76254049920fd42fbefa4f9f825d359fba808870bcde55c2084239dfe8ba621073a0bd9a54f");
// The same half head with compact statistics (-DCSTAT build): one vector
// holds the maximum of the 64 rows of a block, two more hold their sums.
// Only the compact folds read this layout.
macro_rules! head_half_c {
    ($t:literal, $base:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16c",
            params: &[$t, 1, 0, $base, 1],
            program: signature!("attn_softmax16pc_gaudi2.o",SOFT16C_PIN,
                space([3 * $t,1,1,1,1],[$t/8,1,1,1,1]),[$t,1,0,$base],
                Input(Bf16)=>[4096,3 * $t,1],Input(I32)=>[1],
                Output(Fp8_143)=>[4096,3 * $t,1],Output(F32)=>[64,2,3 * $t,1]),
        }
    }
}
// One head of a page, for the head-streamed prompt programs.
macro_rules! head {
    ($t:literal, $base:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16",
            params: &[$t, 1, 0, $base, 1],
            program: signature!("attn_softmax16poly_gaudi2.o",SOFT16_PIN,
                space([6 * $t,1,1,1,1],[$t/4,1,1,1,1]),[$t,1,0,$base],
                Input(Bf16)=>[4096,6 * $t,1],Input(I32)=>[1],
                Output(Fp8_143)=>[4096,6 * $t,1],Output(F32)=>[64,2,6 * $t,1]),
        }
    }
}
macro_rules! qs {
    ($t:literal) => {
        Entry {
            guid: "gaudium_attn_qs16",
            params: &[],
            program: signature!("attn_qs16_gaudi2.o",QS_PIN,
                space([6 * $t,4,1,1,1],[$t/4,4,1,1,1]),[],
                Input(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,6 * $t,4]),
        }
    }
}
pub(super) const VN8_PIN: [u8; 48]=pin("ef4e0b7d59db09c308d4c732ad8bf4ae0b1eebd036769605c25f635a9d4eb7cd3d5f3d44b69fb0a1017a127e28fe424e");
// The V pages of a whole group, or of the first one to three pages of a
// prompt tile's last group.
macro_rules! vnat8 {
    ($b:literal) => {
        Entry {
            guid: "gaudium_attn_vnat8",
            params: &[],
            program: signature!("attn_vnat8_gaudi2.o",VN8_PIN,
                space([256,$b,1,1,1],[11,$b,1,1,1]),[0x3f800000],
                Input(Bf16)=>[256,4096,$b],Output(Fp8_143)=>[256,4096,$b]),
        }
    };
}
pub(super) const VN8P_PIN: [u8; 48]=pin("7de476fe70a5c4caa06fe9aef6afd3d34eeae11d325c448642339297fdeb57bc0c5405dde3fe82933cfb3635cbca2f71");
// Pages range[0] through range[1] of a layer's whole V cache into its
// retained FP8 copy, in the order of the per-program conversion.
macro_rules! vnat8_pages {
    () => {
        Entry {
            guid: "gaudium_attn_vnat8p",
            params: &[],
            program: signature!("attn_vnat8p_gaudi2.o",VN8P_PIN,
                space([256,4,1,1,1],[11,4,1,1,1]),[0x3f800000,4],
                Input(Bf16)=>[256,4096,KV],Input(I32)=>[2],Output(Fp8_143)=>[256,4096,KV]),
        }
    };
}
pub(super) const VN8R_PIN: [u8; 48]=pin("19afaaa8199d6535d1ee4f6b3b4d2613a44ba5369d441bda9014d00056f2ce25f98738bb70b6f5ef4978b943bb800998");
// The whole 512-row steps holding rows range[2 slot] up to range[2 slot + 1]
// of a layer's V cache into its retained FP8 copy, in the order of the
// per-program conversion. The index space covers one step's 32 blocks and
// the heads.
macro_rules! vnat8_rows {
    ($slot:literal) => {
        Entry {
            guid: "gaudium_attn_vnat8r",
            params: &[$slot],
            program: signature!("attn_vnat8r_gaudi2.o",VN8R_PIN,
                space([32,4,1,1,1],[3,2,1,1,1]),[0x3f800000,4,$slot],
                Input(Bf16)=>[256,4096,KV],Input(I32)=>[4],Output(Fp8_143)=>[256,4096,KV]),
        }
    };
}
const CURSORS_PIN: [u8; 48]=pin("2457deeb283cea0536f5af41683e3d4827424503335caad7fa46cb9caec81689bef1b0dbcc07f6eccfab118037dba64c");
// A paired 512-row tile's group cursors from its first row position: word 0
// of line g is the position less g groups of 16384 key rows.
macro_rules! cursors {
    () => {
        Entry {
            guid: "gaudium_attn_cursors",
            params: &[],
            program: signature!("attn_cursors_gaudi2.o",CURSORS_PIN,
                space([1,1,1,1,1],[1,1,1,1,1]),[16384],
                Input(I32)=>[1],Output(I32)=>[32,GROUP_LINES]),
        }
    };
}
const STAGE_PIN: [u8; 48]=pin("d1095931bdfd5733c0e170f72dd870b4c6c09288997c428c0e7a27d685f4aef467323a2016fcc41cc06ab6afda9854af");
// A paired 512-row tile's diagonal page, staged for the layer-independent
// diagonal programs when the tile starts fewer than `limit` keys into it:
// the keys and retained FP8 values some row sees, and the page cursor.
macro_rules! stage {
    ($limit:literal) => {
        Entry {
            guid: "gaudium_attn_stage",
            params: &[$limit],
            program: signature!("attn_stage_gaudi2.o",STAGE_PIN,
                space([24,1,1,1,1],[1,1,1,1,1]),[512,24,$limit],
                Input(I32)=>[1],Input(Bf16)=>[256,4096,KV],Input(Fp8_143)=>[256,4096,KV],
                Output(Bf16)=>[256,4096,4],Output(Fp8_143)=>[256,4096,4],Output(I32)=>[32]),
        }
    };
}
const STAGEK8_PIN: [u8; 48]=pin("7419beba5a1326a5095152095cc663dc81c30d19a49c0a2922108bfbc2cab3ed3234a29b80b336c7fd23735e33bb6109");
// The same from an FP8 key cache: the staged keys are widened to BF16.
macro_rules! stage8 {
    ($limit:literal) => {
        Entry {
            guid: "gaudium_attn_stagek8",
            params: &[$limit],
            program: signature!("attn_stagek8_gaudi2.o",STAGEK8_PIN,
                space([24,1,1,1,1],[1,1,1,1,1]),[512,24,$limit],
                Input(I32)=>[1],Input(Fp8_143)=>[256,4096,KV],Input(Fp8_143)=>[256,4096,KV],
                Output(Bf16)=>[256,4096,4],Output(Fp8_143)=>[256,4096,4],Output(I32)=>[32]),
        }
    };
}
// The compact half-head softmax over the `u` keys of a staged diagonal
// page; its cursor is the staged page's, so its base is 0. The kernel
// takes its column count from the scores.
macro_rules! head_half_cd {
    ($u:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16c",
            params: &[512, 1, 0, 0, 1],
            program: signature!("attn_softmax16pc_gaudi2.o",SOFT16C_PIN,
                space([1536,1,1,1,1],[64,1,1,1,1]),[512,1,0,0],
                Input(Bf16)=>[$u,1536,1],Input(I32)=>[1],
                Output(Fp8_143)=>[$u,1536,1],Output(F32)=>[64,2,1536,1]),
        }
    }
}
// The same over both halves of one head, for the diagonal programs whose
// four heads' scores fit the SRAM area. The last parameter tells it from
// the half of twice the keys, which has the same bytes.
macro_rules! head_cd {
    ($u:literal) => {
        Entry {
            guid: "gaudium_attn_softmax16c",
            params: &[512, 1, 0, 0, 2],
            program: signature!("attn_softmax16pc_gaudi2.o",SOFT16C_PIN,
                space([3072,1,1,1,1],[128,1,1,1,1]),[512,1,0,0],
                Input(Bf16)=>[$u,3072,1],Input(I32)=>[1],
                Output(Fp8_143)=>[$u,3072,1],Output(F32)=>[64,2,3072,1]),
        }
    }
}
static HALF: &[Entry] = &[
    cursors!(),
    stage!(2048),
    stage8!(2048),
    kexp8!(),
    group_half!(1, 1),
    group_half!(8, 2),
    group_half!(16, 4),
    head_half_cd!(1536),
    head_half_cd!(2048),
    head_cd!(512),
    head_cd!(1024),
    vnat8!(16),
    vnat8_pages!(),
    vnat8_rows!(0),
    vnat8_rows!(1),
    vnat8!(4),
    vnat8!(8),
    vnat8!(12),
    qs!(64),
    qs!(128),
    qs!(256),
    qs!(512),
    half!(64, 0),
    half!(64, 4096),
    half!(64, 8192),
    half!(64, 12288),
    half!(128, 0),
    half!(128, 4096),
    half!(128, 8192),
    half!(128, 12288),
    half!(256, 0),
    half!(512, 0),
    half!(256, 4096),
    half!(512, 4096),
    half!(256, 8192),
    half!(512, 8192),
    half!(256, 12288),
    half!(512, 12288),
    head!(256, 0),
    head!(256, 4096),
    head!(256, 8192),
    head!(256, 12288),
    head!(512, 0),
    head!(512, 4096),
    head!(512, 8192),
    head!(512, 12288),
    head_half!(512, 0),
    head_half!(512, 4096),
    head_half!(512, 8192),
    head_half!(512, 12288),
    head_half_c!(512, 0),
    head_half_c!(512, 4096),
    head_half_c!(512, 8192),
    head_half_c!(512, 12288),
];

static ROWS: &[Entry] = &[
    page!(1),
    page!(8),
    page!(16),
    page!(rows 64),
    page!(rows 128),
    page!(rows 256),
    page!(rows 512),
    page!(query 512),
    prep8!(decode 1, 2),
    prep8!(decode 8, 10),
    prep8!(decode 16, 28),
    prep8!(rows 64),
    prep8!(rows 128),
    prep8!(rows 256),
    prep8!(rows 512),
    ring!(8),
    ring!(16),
    ring!(64),
    ring!(128),
    ring!(256),
    ring!(512),
    Entry {
        guid: "gaudium_df_attn_prep",
        params: &[],
        program: signature!("df_attn_prep_gaudi2.o",DF_ATTN_PREP_PIN,space([40,1,1,1,1],[2,1,1,1,1]),[16],
            Input(Bf16)=>[4096,16],Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,16],Input(F32)=>[128],Input(F32)=>[128],Input(F32)=>[128,ROPE],Input(F32)=>[128,ROPE],Input(I32)=>[1],Output(Bf16)=>[128,64,8],Output(Bf16)=>[128,128,8],Output(Bf16)=>[128,128,8]),
    },
    Entry {
        guid: "gaudium_ds_softr",
        params: &[16, 8192],
        program: signature!("ds_softr_gaudi2.o",DS_SOFTR_PIN,space([512,1,1,1,1],[32,1,1,1,1]),[16,10496,8192],
            Input(F32)=>[10496,64,8],Input(F32)=>[128,64,8],Input(I32)=>[1],Input(I32)=>[2],Output(Bf16)=>[10496,64,8],Output(Bf16)=>[128,64,8]),
    },
];

// TODO(rusty-bends-overhaul): process four pages at a time. The
// reduction sees exactly the contiguous prefix of completed groups.
macro_rules! combine {
    ($t:expr, $tile:expr, $n:expr) => {
        Entry {
            guid: "gaudium_attn_combine",
            params: &[$n, 1],
            program: signature!("attn_combinex_gaudi2.o",ATTN_COMBINEX_PIN,
                space([6 * $t,4,1,1,1],[$tile,4,1,1,1]),[$n],
                Input(F32)=>[256,6 * $t,4 * $n],Input(F32)=>[64,2,6 * $t,4 * $n],
                Output(F32)=>[256,6 * $t,4]),
        }
    };
}

// A prompt group can start softmax as soon as one page of scores is
// ready. Its origin is relative to the cursor of the same four-page group.
macro_rules! prompt_page {
    ($t:literal, $tile:literal, $base:literal) => {
        Entry {
            guid: "gaudium_attn_softmax_chunk",
            params: &[$t,1,0,0,1,$base],
            program: signature!("attn_softmax_chunkx_gaudi2.o",ATTN_SOFTMAX_CHUNKX_PIN,
                space([6 * $t,4,1,1,1],[$tile,4,1,1,1]),[$t,1,4096,0,0,$base],
                Input(F32)=>[4096,6 * $t,4],Input(I32)=>[1],
                Output(Bf16)=>[4096,6 * $t,4],Output(F32)=>[64,2,6 * $t,4]),
        }
    }
}

static PROMPT: &[Entry] = &[
    prompt_page!(64, 16, 4096),
    prompt_page!(64, 16, 8192),
    prompt_page!(64, 16, 12288),
    prompt_page!(128, 32, 4096),
    prompt_page!(128, 32, 8192),
    prompt_page!(128, 32, 12288),
    prompt_page!(256, 64, 4096),
    prompt_page!(512, 128, 4096),
    prompt_page!(256, 64, 8192),
    prompt_page!(512, 128, 8192),
    prompt_page!(256, 64, 12288),
    prompt_page!(512, 128, 12288),
];

macro_rules! groups {
    ($t:literal, $tile:literal) => {
        &[
            Entry {
                guid: "gaudium_attn_softmax_chunk",
                params: &[$t,4,0,0,1,0],
                program: signature!("attn_softmax_chunkx_gaudi2.o",ATTN_SOFTMAX_CHUNKX_PIN,
                    space([6 * $t,16,1,1,1],[$tile,16,1,1,1]),[$t,4,4096,0,0,0],
                    Input(F32)=>[4096,6 * $t,16],Input(I32)=>[1],
                    Output(Bf16)=>[4096,6 * $t,16],Output(F32)=>[64,2,6 * $t,16]),
            },
            combine!($t, $tile, 4),
            combine!($t, $tile, 8),
            combine!($t, $tile, 12),
            combine!($t, $tile, 16),
            combine!($t, $tile, 20),
            combine!($t, $tile, 24),
            combine!($t, $tile, 28),
            combine!($t, $tile, 32),
            combine!($t, $tile, 36),
            combine!($t, $tile, 40),
            combine!($t, $tile, 44),
            combine!($t, $tile, 48),
            combine!($t, $tile, 52),
            combine!($t, $tile, 56),
            combine!($t, $tile, 60),
            combine!($t, $tile, 64),
        ]
    };
}
static GROUPS: &[&[Entry]] = &[
    groups!(1, 1),
    groups!(8, 2),
    groups!(16, 4),
    groups!(64, 16),
    groups!(128, 32),
    groups!(256, 64),
    groups!(512, 128),
];

// A prompt tile whose last group stops after one to three pages folds a
// page count that is not a multiple of four. One page uses the prompt
// contract's identical single-chunk entry.
macro_rules! partial_folds {
    ($t:literal, $tile:literal) => {
        &[
            combine!($t, $tile, 2),
            combine!($t, $tile, 3),
            combine!($t, $tile, 5),
            combine!($t, $tile, 6),
            combine!($t, $tile, 7),
            combine!($t, $tile, 9),
            combine!($t, $tile, 10),
            combine!($t, $tile, 11),
            combine!($t, $tile, 13),
            combine!($t, $tile, 14),
            combine!($t, $tile, 15),
            combine!($t, $tile, 17),
            combine!($t, $tile, 18),
            combine!($t, $tile, 19),
            combine!($t, $tile, 21),
            combine!($t, $tile, 22),
            combine!($t, $tile, 23),
            combine!($t, $tile, 25),
            combine!($t, $tile, 26),
            combine!($t, $tile, 27),
            combine!($t, $tile, 29),
            combine!($t, $tile, 30),
            combine!($t, $tile, 31),
            combine!($t, $tile, 33),
            combine!($t, $tile, 34),
            combine!($t, $tile, 35),
            combine!($t, $tile, 37),
            combine!($t, $tile, 38),
            combine!($t, $tile, 39),
            combine!($t, $tile, 41),
            combine!($t, $tile, 42),
            combine!($t, $tile, 43),
            combine!($t, $tile, 45),
            combine!($t, $tile, 46),
            combine!($t, $tile, 47),
            combine!($t, $tile, 49),
            combine!($t, $tile, 50),
            combine!($t, $tile, 51),
            combine!($t, $tile, 53),
            combine!($t, $tile, 54),
            combine!($t, $tile, 55),
            combine!($t, $tile, 57),
            combine!($t, $tile, 58),
            combine!($t, $tile, 59),
            combine!($t, $tile, 61),
            combine!($t, $tile, 62),
            combine!($t, $tile, 63),
        ]
    };
}
static PARTIAL: &[&[Entry]] = &[partial_folds!(256, 64), partial_folds!(512, 128)];

// The fold of a 256- or 512-row paged prompt tile runs two rows at a time
// (the -DROW_PAIR build of the same source). Each row keeps its own
// accumulators and the chunk order of the one-row loop, so every output is
// bit-identical. Node parameter 1 selects this build.
macro_rules! row_pairs {
    ($t:literal, $tile:literal, $($n:literal),+) => {
        &[$(Entry {
            guid: "gaudium_attn_combine",
            params: &[$n, 2],
            program: signature!("attn_combine_pair_gaudi2.o",ATTN_COMBINE_PAIR_PIN,
                space([6 * $t,4,1,1,1],[$tile,4,1,1,1]),[$n],
                Input(F32)=>[256,6 * $t,4 * $n],Input(F32)=>[64,2,6 * $t,4 * $n],
                Output(F32)=>[256,6 * $t,4]),
        }),+]
    };
}
const ATTN_COMBINE_PAIRC_PIN: [u8; 48] = pin("15584169b0b069840dd03ca85169c952e7ff3e73cc810332f60dd6d00dc094c03d815b61443d0f11314e5709e42a5be6");
// The 512-row fold of compact statistics (-DCSTAT build, node parameter 3).
// Every output is bit-identical to the plain fold for scores without NaN.
macro_rules! row_pairs_c {
    ($t:literal, $tile:literal, $($n:literal),+) => {
        &[$(Entry {
            guid: "gaudium_attn_combine",
            params: &[$n, 3],
            program: signature!("attn_combine_pairc_gaudi2.o",ATTN_COMBINE_PAIRC_PIN,
                space([6 * $t,4,1,1,1],[$tile,4,1,1,1]),[$n],
                Input(F32)=>[256,6 * $t,4 * $n],Input(F32)=>[64,2,6 * $t,4 * $n],
                Output(F32)=>[256,6 * $t,4]),
        }),+]
    };
}
const ATTN_COMBINE_DYNC_PIN: [u8; 48] = pin("214ade973d58f672f8c7abba67859ddc9a6ec9cda23ef7423a3c2210d1357ba443dafa233f1a817a4f401adc90c32a3d");
const ATTN_COMBINE_DYN_PIN: [u8; 48] = pin("151df96cb71c60a7a37be1149c706cf3f3e1c3085c0e7d147c3fd9fc9983e5dc1d224dd77d8f15a3eb3abd247467a1e7");
// The same fold for a paired 512-row prompt tile, issued inside the section
// that consumes its output (-DDYNCH build). Its chunk count comes from the
// tile cursor, ceil((cursor + 512) / 4096), so one program serves every
// position. Rows, chunks and accumulation order match the static fold.
static FOLD: &[Entry] = &[
    Entry {
        guid: "gaudium_attn_combine_dyn",
        params: &[512, 12],
        program: signature!("attn_combine_dyn_gaudi2.o",ATTN_COMBINE_DYN_PIN,
            space([3072,4,1,1,1],[128,4,1,1,1]),[512, 12],
            Input(F32)=>[256,3072,SLOTS],Input(F32)=>[64,2,3072,SLOTS],Input(I32)=>[1],
            Output(F32)=>[256,3072,4]),
    },
    // The same fold of compact statistics (-DCSTAT build).
    Entry {
        guid: "gaudium_attn_combine_dync",
        params: &[512, 12],
        program: signature!("attn_combine_dync_gaudi2.o",ATTN_COMBINE_DYNC_PIN,
            space([3072,4,1,1,1],[128,4,1,1,1]),[512, 12],
            Input(F32)=>[256,3072,COMPACT_SLOTS],Input(F32)=>[64,2,3072,COMPACT_SLOTS],Input(I32)=>[1],
            Output(F32)=>[256,3072,4]),
    },
];
const ATTN_COMBINE_DYNCT_PIN: [u8; 48] = pin("91e8ce543bc10e9c1f9396240be976b8b44d9f60c61fb35d7be887c31735483681e4cd9dbbe20bfb307f66999d45be93");
// The compact fold of a paired tile whose diagonal page was staged when it
// starts fewer than `limit` keys into that page (-DDTAIL build): that page
// is read from the last slot, after the others, in the same order.
macro_rules! fold_tail {
    ($limit:literal) => {
        Entry {
            guid: "gaudium_attn_combine_dynct",
            params: &[512, 12, $limit],
            program: signature!("attn_combine_dynct_gaudi2.o",ATTN_COMBINE_DYNCT_PIN,
                space([3072,4,1,1,1],[128,4,1,1,1]),[512, 12, $limit],
                Input(F32)=>[256,3072,COMPACT_SLOTS],Input(F32)=>[64,2,3072,COMPACT_SLOTS],Input(I32)=>[1],
                Output(F32)=>[256,3072,4]),
        }
    };
}
static TAILS: &[Entry] = &[fold_tail!(1536), fold_tail!(2048), fold_tail!(2560), fold_tail!(3072), fold_tail!(4096)];
static PAIRS: &[&[Entry]] = &[
    row_pairs!(256, 64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64),
    row_pairs!(512, 128, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64),
    row_pairs_c!(512, 128, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64),
];

pub(super) fn entries() -> impl Iterator<Item = &'static Entry> {
    ROWS.iter()
        .chain(HALF)
        .chain(PROMPT)
        .chain(GROUPS.iter().flat_map(|g| g.iter()))
        .chain(PARTIAL.iter().flat_map(|g| g.iter()))
        .chain(PAIRS.iter().flat_map(|g| g.iter()))
        .chain(FOLD)
        .chain(TAILS)
}

/// The pages the listed folds take (`combine!`, `partial_folds!`, `row_pairs!`); a layout of
/// more pages folds with [`fold`].
pub(in super::super) const LISTED_FOLD: u64 = 64;

/// The plain fold of `n` pages for a tile of `t` rows, build 1 (`combine!`) or 2 (`row_pairs!`),
/// for a page count past the listed ones: the same text, grid and operands, with the inputs of `n`
/// pages and `n` as its scalar. Each one is made once and kept.
// TODO(rusty-bends-overhaul): a made fold has exactly the contract of the listed fold of its
// width and build at `n` pages; the plain fold keeps no per-page state, so any `n` is in bounds.
pub(in super::super) fn fold(t: u32, n: u32, build: u32) -> crate::engine::qwen3::direct::Result<&'static Entry> {
    use std::sync::{Mutex, OnceLock};
    static MADE: OnceLock<Mutex<BTreeMap<(u32, u32, u32), &'static Entry>>> = OnceLock::new();
    let (file, pin, validate): (_, _, ValidateArgs) = match build {
        1 if [1, 8, 16, 64, 128, 256, 512].contains(&t) => ("attn_combinex_gaudi2.o", ATTN_COMBINEX_PIN, made::<1>),
        2 if matches!(t, 256 | 512) => ("attn_combine_pair_gaudi2.o", ATTN_COMBINE_PAIR_PIN, made::<2>),
        _ => return Err(format!("no fold of build {build} for {t} rows").into()),
    };
    let slots = n.checked_mul(4).filter(|_| u64::from(n) > LISTED_FOLD && n <= PAGES);
    let slots = slots.ok_or_else(|| format!("no made fold of {n} pages"))?;
    let mut made = MADE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&e) = made.get(&(t, n, build)) {
        return Ok(e);
    }
    let rows = 6 * t;
    let dims: &'static [&'static [u32]] = Box::leak(Box::new([
        &*Box::leak(Box::new([256, rows, slots])) as &[u32],
        &*Box::leak(Box::new([64, 2, rows, slots])),
        &*Box::leak(Box::new([256, rows, 4])),
    ]));
    let sig: &'static Sig = Box::leak(Box::new(Sig {
        ops: &[Input(F32), Input(F32), Output(F32)],
        dims,
        space: space([rows, 4, 1, 1, 1], [(t / 4).max(1), 4, 1, 1, 1]),
        scalars: Box::leak(Box::new([n])),
    }));
    let entry: &'static Entry = Box::leak(Box::new(Entry {
        guid: "gaudium_attn_combine",
        params: Box::leak(Box::new([n, build])),
        program: Program {
            file,
            spec: g2cf_exec::tpc::KernelSpec { text_sha384: pin, operands: sig.ops, scalar_words: 1, validate },
            sig,
        },
    }));
    made.insert((t, n, build), entry);
    Ok(entry)
}

/// The contract of a made fold of build `B`: that of the fold made for its rows and pages.
fn made<const B: u32>(x: &[Tensor], p: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let (&[n], Some(t)) = (p, g.grid[0].checked_div(6)) else {
        return Err(PacketError::Job);
    };
    fold(t, n, B).map_err(|_| PacketError::Job)?.program.sig.validate(x, p, g)
}

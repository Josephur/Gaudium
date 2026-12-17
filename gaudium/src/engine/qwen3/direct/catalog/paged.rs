//! Pinned long-context views. The target writes one query and places
//! each key and value at its absolute page and row. The draft wraps
//! independently and retains the checkpoint's sliding window.
use super::*;

const DS_CTXR_PIN: [u8; 48] = pin("67a4d8a838ad407ac1c6741f30ed712dac0c872aa554ae45701c56dc01faeda1ff76d4125ef914afba369c7da4c7420b");
const DS_SOFTR_PIN: [u8; 48] = pin("179969571b8e7e8b37cdb24c75c6bf9640278c038ca106d58b8a8e1c7cdd8e28192a3796492a1f1fbf04180ae33b8bcc");

macro_rules! page {
    ($t:literal) => {
    Entry {
        guid: "gaudium_attn_prep",
        params: &[0],
        program: signature!("attn_prep_gaudi2.o",ATTN_PREP_PIN,space([28,1,1,1,1],[2,1,1,1,1]),[$t,0,1,4096],
            Input(Bf16)=>[12288,$t],Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[256],Input(F32)=>[256],Input(F32)=>[128,262144],Input(F32)=>[128,262144],Input(I32)=>[1],Output(Bf16)=>[256,6 * $t,4],Output(Bf16)=>[256,4096,256],Output(Bf16)=>[256,4096,256]),
    }
    };
}

macro_rules! ring {
    ($t:literal) => {
    Entry {
        guid: "gaudium_ds_ctxr",
        params: &[],
        program: signature!("ds_ctxr_gaudi2.o",DS_CTXR_PIN,space([8,1,1,1,1],[1,1,1,1,1 ]),[$t,10496],
            Input(Bf16)=>[1024,$t],Input(Bf16)=>[1024,$t],Input(F32)=>[128],Input(F32)=>[128,262400],Input(F32)=>[128,262400],Input(I32)=>[1],Input(I32)=>[$t],Input(I32)=>[2],Output(Bf16)=>[128,10496,8],Output(Bf16)=>[128,10496,8]),
    }
    };
}

const QS_PIN: [u8; 48]=pin("fb45eecc15db16bbefacfbddbe2f15d40af629bffe81d56c43894e0dfe4a2153cb22e9cdd7ab167df368399d9f82fc60");
const SOFT16_PIN: [u8; 48]=pin("6fccdadbdc720bf5f32d1900032285bfedb7bda8a92d13cf7f321468da9157df6a6f51b477d15f4517240344593b506c");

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
const VN8_PIN: [u8; 48]=pin("ef4e0b7d59db09c308d4c732ad8bf4ae0b1eebd036769605c25f635a9d4eb7cd3d5f3d44b69fb0a1017a127e28fe424e");
static HALF: &[Entry] = &[
    Entry {
        guid: "gaudium_attn_vnat8",
        params: &[],
        program: signature!("attn_vnat8_gaudi2.o",VN8_PIN,
            space([256,16,1,1,1],[11,16,1,1,1]),[0x3f800000],
            Input(Bf16)=>[256,4096,16],Output(Fp8_143)=>[256,4096,16]),
    },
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
];

static ROWS: &[Entry] = &[
    page!(1),
    page!(8),
    page!(16),
    page!(64),
    page!(128),
    page!(256),
    page!(512),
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
            Input(Bf16)=>[4096,16],Input(Bf16)=>[1024,16],Input(Bf16)=>[1024,16],Input(F32)=>[128],Input(F32)=>[128],Input(F32)=>[128,262400],Input(F32)=>[128,262400],Input(I32)=>[1],Output(Bf16)=>[128,64,8],Output(Bf16)=>[128,128,8],Output(Bf16)=>[128,128,8]),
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

pub(super) fn entries() -> impl Iterator<Item = &'static Entry> {
    ROWS.iter()
        .chain(HALF)
        .chain(PROMPT)
        .chain(GROUPS.iter().flat_map(|g| g.iter()))
}

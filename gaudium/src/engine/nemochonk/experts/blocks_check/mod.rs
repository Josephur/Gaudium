//! Real-card Nano block-by-block verification against N1's 32-bit CPU reference dumps
//! (`<ref_dir>`) and full hardware time / HBM-bandwidth breakdown
//! of a real 512-expert Shortcut Latent MoE block across `T = 1, 4, 8, 64, 256, 512`.
//!
//! Invoked via `--nc-direct-check blocks:<ref_dir> <kernels_dir> <model_dir> <h6_path>`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer, MME_REPORT_LIMIT},
    tpc::{Coefficients, H6_VERSION},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Gemm};

use super::dense::{
    emit_dense_ffn, emit_embed_and_wres_init, emit_final_head_chunks, emit_wres_read_norm,
    emit_wres_write, DenseFfnConfig, DenseFfnScratchLayout,
};
use super::direct_kernels::{
    space_1d, space_2d, space_3d_balanced, split_mxfp4_codes, KernelLauncher, SessionLauncher,
    DEFS, K, MXFP4_FAST_NORMAL_FLAG,
};
use super::moe::{
    emit_bf16_nk_rows, emit_shortcut_moe, mv_stride_m, MoeBlockConfig, MoeScratchLayout,
};
use super::weights::{
    scan_moe_live_weights, upload_dense_ffn_weights, upload_f32_vector, upload_head_weights,
    upload_linear_fp8, upload_moe_block_weights_checked, upload_moe_block_weights_live,
    upload_moe_block_weights_v2, DenseFfnWeightsPlan, DensePrecision, HeadWeightsPlan,
    MoeLiveWeightsPlan, MoeWeightsPlan, SpanSlice, V2Fp8WeightsPlan,
};
use super::wide::{
    BankStorage, WideMoeBackend, WideMoeOptions, WideMoeSchedule, WideMoeScratchLayout,
};
use crate::card_meter::{Meter, Report};
use crate::engine::{
    direct_abi::{TableKernels, TableTexts},
    direct_dense,
    direct_experts::{reports, routes::{self, Routes}},
    direct_load, direct_owner,
    nemochonk::spec::{FfnSpec, NemoChonkSpec, TensorSpec},
};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;

mod bit_identity;
mod block3;
mod check_blocks;
mod common;
mod route_census_check;
mod split_pool;
mod wide_live_qual;
mod wide_qual;
mod wide_v2_diag;
mod wide_v2_qual;

pub use check_blocks::run_blocks_check;
pub use route_census_check::run_v2_route_census;
pub use wide_live_qual::run_wide_live_qual;
pub use wide_qual::run_wide_qual;
pub use wide_v2_diag::run_wide_v2_diag;
pub use wide_v2_qual::run_wide_v2_qual;

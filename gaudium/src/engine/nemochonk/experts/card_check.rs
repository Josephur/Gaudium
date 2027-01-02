//! Real-card hardware verification and timing for MXFP4 & NemoChonk TPC kernels.
//!
//! Exercises all 11 new TPC kernels (plus reused `ik_w4_plan`, `ik_w4_comb`, `ga_rmsnorm`) on
//! one Gaudi 2 card:
//! 1. Simulator-identical exhaustive unit tests bit-exact on silicon (all 4,096 MXFP4 code x scale
//!    pairs, routed GEMV `T=1/4/8` with row-0 bit-identity, score- and logit-space routing + fused
//!    plan, clamped ReLU^2 + NaN, and 3-stream wide residuals).
//! 2. Concurrent MME-busy stress test: runs heavy BF16 MME GEMMs in parallel with the TPC kernels
//!    across 20 iterations and requires zero byte differences against the quiet baseline.
//! 3. Real Nano checkpoint weights (`layers.5.experts.{0..10}.w{1,2}`): bit-exact unpack and
//!    routed expert GEMV vs plain host reference and vs on-card `mxfp4_deq + MME Gemm`.
//! 4. Per-kernel wall-clock timings (`(t(40) - t(8)) / 32` streamed delta) on Nano and Flash shapes.

use super::direct_kernels::{
    space_1d, space_2d, space_3d_balanced, split_mxfp4_codes, DEFS, K, MXFP4_FAST_NORMAL_FLAG,
    MXFP4_MME_ZERO_FLAG,
};
use crate::engine::{
    direct_abi::{TableKernels, TableTexts},
    direct_dense, direct_load, direct_owner,
    w4::{
        mxfp4_value_bf16_bits, pack_mxfp4_expert_into, pack_mxfp4_safetensors_experts,
        unpack_tiled_mxfp4_to_kn_bf16, NibbleOrder, W4Format,
    },
};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::path::Path;
use std::time::Instant;

mod bench;
mod mxfp4;
mod nc_kernels;
mod stress;
use self::{bench::*, mxfp4::*, nc_kernels::*, stress::*};

struct Bump {
    base: Span,
    used: u64,
}

impl Bump {
    fn new(buf: ResidentBuffer) -> Self {
        Self { base: buf.span(), used: 0 }
    }

    fn alloc(&mut self, bytes: u64) -> Result<Span, String> {
        let aligned = self.used.next_multiple_of(CACHE_LINE);
        let span = self
            .base
            .subspan(aligned, bytes)
            .map_err(|e| format!("HBM bump alloc {bytes} B at {aligned}: {e}"))?;
        self.used = aligned
            .checked_add(bytes)
            .ok_or("HBM bump overflow")?
            .next_multiple_of(CACHE_LINE);
        Ok(span)
    }

    fn offset(&self, s: Span) -> u64 {
        s.address() - self.base.address()
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32_sym(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() >> 8) as f32 / 16_777_216.0;
        (2.0 * u - 1.0) * scale
    }
}

fn u16s_to_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32s_to_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_to_u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bytes_to_i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn bf16_ulps(a: u16, b: u16) -> u32 {
    let ord = |x: u16| -> i32 {
        if x & 0x8000 != 0 {
            -((x & 0x7FFF) as i32)
        } else {
            x as i32
        }
    };
    ord(a).abs_diff(ord(b))
}

/// Compares a BF16 kernel output against an FP32 reference with a tight 1-BF16-ULP tolerance
/// everywhere except genuine catastrophic cancellation (`|want_f| << input_scale`), where the
/// bound tracks `4e-6 * input_scale` (the ~1e-6 FP32 SFU EXPD / rounding uncertainty of the
/// cancelling inputs) plus 0.5 BF16 ULP. Never loosens non-cancelling elements.
fn bf16_matches_with_input_scale(got: u16, want_f: f32, input_scale: f32) -> bool {
    let want = f32_to_bf16_rne(want_f);
    if bf16_ulps(got, want) <= 1 {
        return true;
    }
    let got_f = bf16_to_f32(got);
    let half_ulp = (want_f.abs() * (1.0 / 256.0)).max(f32::from_bits(0x0080_0000));
    (got_f - want_f).abs() <= 4e-6 * input_scale + half_ulp
}

fn clamped_relu2_f32(x: f32, clamp: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let c = clamp * (x / clamp).tanh();
    c * c
}

fn sigmoid_f32(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    1.0 / (1.0 + (-x).exp())
}

fn upload(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
    bytes: &[u8],
) -> Result<(), String> {
    if bytes.len() as u64 != span.bytes() {
        return Err(format!(
            "upload size mismatch: slice {} != span {}",
            bytes.len(),
            span.bytes()
        ));
    }
    direct_load::upload(session, buf, bump.offset(span), bytes).map_err(|e| e.to_string())
}

fn download(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
) -> Result<Vec<u8>, String> {
    session
        .download_range(buf, bump.offset(span), span.bytes())
        .map_err(|e| e.to_string())
}

fn time_dag_us(session: &mut DagSession, dag: &PreparedDag) -> Result<f64, String> {
    // Warm up once, then measure delta between 8 and 40 streamed launches to remove launch overhead.
    session.run_sequence(&[dag]).map_err(|e| e.to_string())?;
    let mut best = [f64::MAX; 2];
    for (idx, count) in [8usize, 40usize].into_iter().enumerate() {
        let seq: Vec<&PreparedDag> = vec![dag; count];
        for _ in 0..3 {
            let t0 = Instant::now();
            session
                .run_sequence_streamed(&seq)
                .map_err(|e| e.to_string())?;
            best[idx] = best[idx].min(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    Ok(((best[1] - best[0]) / 32.0).max(0.0))
}

fn run_one_dag(
    session: &mut DagSession,
    build: impl FnOnce(&g2cf_exec::runtime::dag::DagBinder<'_>) -> Result<Vec<Node>, String>,
) -> Result<(), String> {
    let dag = session
        .prepare(|b| build(b).map_err(|e| -> Box<dyn std::error::Error> { e.into() }))
        .map_err(|e| format!("prepare DAG: {e}"))?;
    let run_res = session.run_sequence(&[&dag]).map_err(|e| format!("run DAG: {e}"));
    let rel_res = session.release(dag).map_err(|e| format!("release DAG: {e}"));
    run_res?;
    rel_res
}

/// Entrypoint for `--nc-direct-check <mode> <kernels_dir> <model_dir> <h6_path>`.
///
/// Supported modes:
/// - `kernels`: unit checks on all 11 new TPC kernels, concurrent MME-busy stress test, real Nano
///   `layers.5` MXFP4 expert verification, and per-kernel timings on Nano & Flash shapes.
/// - `blocks:<ref_dir>`: Nano block-by-block check against N1's CPU reference dumps (Embed,
///   Block 0 Dense FFN, Block 3 512-expert Shortcut Latent MoE at `T=1/6` + row-0 bit-identity,
///   Final Readout + Norm + FP32 LM Head) plus full Block 3 time & HBM breakdown + Path A vs B.
pub fn run_card_check(
    mode: &str,
    kernels_dir: &Path,
    model_dir: &Path,
    h6_path: &Path,
) -> Result<(), String> {
    if let Some(ref_dir) = mode.strip_prefix("blocks:") {
        return super::blocks_check::run_blocks_check(
            kernels_dir,
            model_dir,
            Path::new(ref_dir),
            h6_path,
        );
    }
    if let Some(flash_dir) = mode.strip_prefix("mxfp4-qual:") {
        return run_mxfp4_step1_qual(kernels_dir, model_dir, Path::new(flash_dir), h6_path);
    }
    if let Some(rest) = mode.strip_prefix("wide-qual:") {
        return super::blocks_check::run_wide_qual(kernels_dir, model_dir, rest, h6_path, false);
    }
    if let Some(rest) = mode.strip_prefix("wide-qual-sram-b:") {
        return super::blocks_check::run_wide_qual(kernels_dir, model_dir, rest, h6_path, true);
    }
    if let Some(rest) = mode.strip_prefix("wide-live:") {
        return super::blocks_check::run_wide_live_qual(kernels_dir, model_dir, rest, h6_path);
    }
    if let Some(rest) = mode.strip_prefix("wide-v2:") {
        return super::blocks_check::run_wide_v2_qual(kernels_dir, model_dir, rest, h6_path, false);
    }
    if let Some(rest) = mode.strip_prefix("wide-v2-compare:") {
        return super::blocks_check::run_wide_v2_qual(kernels_dir, model_dir, rest, h6_path, true);
    }
    if let Some(rest) = mode.strip_prefix("wide-v2-diag:") {
        return super::blocks_check::run_wide_v2_diag(kernels_dir, model_dir, rest, h6_path);
    }
    if let Some(rest) = mode.strip_prefix("v2-route-census:") {
        return super::blocks_check::run_v2_route_census(kernels_dir, model_dir, rest, h6_path);
    }
    if mode != "kernels" {
        return Err(format!(
            "unknown --nc-direct-check mode '{mode}' (supported: kernels, blocks:<ref_dir>, mxfp4-qual:<flash_dir>, wide-qual:<flash_dir>:<ref_root>[:<bit_ref>], wide-qual-sram-b:<flash_dir>:<ref_root>[:<bit_ref>], wide-live:<flash_dir>:<ref_root>, wide-v2:<flash_dir>:<ref_root>, wide-v2-compare:<flash_dir>:<ref_root>, wide-v2-diag:<flash_dir>:<ref_root>, v2-route-census:<spec>)"
        ));
    }
    let _grant = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(model_dir);
    live.set_phase("loading", "nc-direct-check kernels");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    // 1 GiB working arena covers all synthetic tests, MME stress test, real Nano 10-expert pools,
    // and Flash-shape kernel timing buffers.
    let hbm_bytes: u64 = 1024 << 20;
    let config = direct_owner::stock_config(hbm_bytes)?;
    let mut session =
        DagSession::open_stock_sram(config).map_err(|e| format!("open stock SRAM session: {e}"))?;
    let res = (|| -> Result<(), String> {
        session
            .install_h6(
                &Coefficients::verify(H6_VERSION, &h6_bytes)
                    .map_err(|e| format!("verify H6: {e}"))?,
            )
            .map_err(|e| format!("install H6: {e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(900 << 20, 4096)
            .map_err(|e| format!("alloc HBM: {e}"))?;

        live.set_phase("verify", "unit checks on all 15 MXFP4, NemoChonk & FP8 kernels");
        check_mxfp4_deq(&mut session, &kernels, buf)?;
        check_mxfp4_mv(&mut session, &kernels, buf)?;
        check_nc_route(&mut session, &kernels, buf)?;
        check_nc_relu2(&mut session, &kernels, buf)?;
        check_nc_wres(&mut session, &kernels, buf)?;
        check_nc_fp8(&mut session, &kernels, buf)?;

        live.set_phase("verify", "concurrent MME-busy stress test");
        check_mme_busy_stress(&mut session, &kernels, buf)?;

        live.set_phase("verify", "real Nano layers.5 MXFP4 experts on card");
        check_real_nano_experts(&mut session, &kernels, buf, model_dir)?;

        live.set_phase("bench", "per-kernel hardware timings (Nano + Flash shapes)");
        bench_kernels(&mut session, &kernels, buf)?;
        Ok(())
    })();

    live.set_phase("closing", "draining and closing card session");
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}

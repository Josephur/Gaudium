//! `--mme-selftest`: live Gaudi 2 verification of `eng_g2cf_mme.bin` (`G2CF_MME_INDIRECT_V1`).
//!
//! Opens the card, verifies `ARC31` (`DCORE0_MME_0`) and `ARC32` (`DCORE2_MME_0`), compiles one
//! tiny BF16 GEMM recipe (`128 × 128 × 16`), and exercises:
//! 1. `MODE_PASSTHROUGH` (exact baseline + live `acts_per_gemm` probe);
//! 2. `MODE_INDEXED` (hardware `ARCH_BASE_ADDR_B` redirect from `W0` to `W1`);
//! 3. `MODE_ROUTED` (non-identity router skipping a `W0` decoy at `table[0]` to select `W1` at
//!    `table[1..=acts]`, plus `0xFFFF` `NULL_DESC` skip leaving a poisoned output buffer untouched);
//! 4. Clean restore back to `MODE_PASSTHROUGH`, verifying per-phase telemetry deltas and zero
//!    faults on both ARCs.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::cores::{CoreTelemetry, IndirectConfig};
use super::layout::{self as fw, MmeEntryV1};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::{SynDataType, SynapseApi};
use crate::synapse::graph::GraphBuilder;
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{self as v, HbmCat};

/// Command-line mode flag.
pub const FLAG: &str = "--mme-selftest";

const M_ROWS: usize = 16;
const K_DIM: usize = 128;
const N_DIM: usize = 128;

/// Reserved non-overlapping subranges inside the 64 KiB single-window control buffer.
const CTRL_LEN: u64 = 64 * 1024;
const TABLE_IDX_OFF: u64 = 0; // [0, 4096): up to 128 entries
const TABLE_RTR_OFF: u64 = 4096; // [4096, 8192): up to 128 entries (entry 0 = W0 decoy)
const ROUTER_ACTIVE_OFF: u64 = 8192; // [8192, 12288): up to 2048 u16 entries
const ROUTER_SKIP_OFF: u64 = 12288; // [12288, 16384): up to 2048 u16 entries
const MAX_SELFTEST_ACTS: u32 = 63; // `acts + 1 <= 64` entries => <= 2048 B < 4096 B slot

fn encode_bf16_slice(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes())
        .collect()
}

fn decode_bf16_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn ref_gemm_bf16(a: &[f32], w: &[f32]) -> Vec<f32> {
    // Synapse FCD-first: A is [K, M], W is [N, K], Y = A @ W is [N, M].
    let mut y = vec![0.0f32; N_DIM * M_ROWS];
    for m in 0..M_ROWS {
        for n in 0..N_DIM {
            let mut acc = 0.0f32;
            for k in 0..K_DIM {
                acc += a[m * K_DIM + k] * w[k * N_DIM + n];
            }
            y[m * N_DIM + n] = bf16_to_f32(f32_to_bf16_rne(acc));
        }
    }
    y
}

/// NaN/Inf-rejecting maximum absolute difference between `got` and `want`.
fn checked_max_abs_diff(got: &[f32], want: &[f32]) -> Result<f32, String> {
    if got.len() != want.len() {
        return Err(format!("length mismatch: got {} vs want {}", got.len(), want.len()));
    }
    let mut max_d = 0.0f32;
    for (i, (&x, &y)) in got.iter().zip(want.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("non-finite element at index {i}: got={x}, want={y}"));
        }
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    Ok(max_d)
}

fn check_phase_deltas(
    phase: &str,
    before: [CoreTelemetry; 2],
    after: [CoreTelemetry; 2],
    want_pt: u32,
    want_patched: u32,
    want_skipped: u32,
) -> Result<(), String> {
    for (idx, (b, a)) in before.iter().zip(after.iter()).enumerate() {
        let name = if idx == 0 { "ARC31" } else { "ARC32" };
        if a.fault_code != fw::FAULT_NONE {
            return Err(format!(
                "{phase}: {name} faulted ({}, {:#x})",
                fw::fault_name(a.fault_code),
                a.fault_code
            ));
        }
        let d_pt = a.passthrough_count.wrapping_sub(b.passthrough_count);
        let d_pa = a.patched_count.wrapping_sub(b.patched_count);
        let d_sk = a.skipped_count.wrapping_sub(b.skipped_count);
        if d_pt != want_pt || d_pa != want_patched || d_sk != want_skipped {
            return Err(format!(
                "{phase}: {name} counter delta mismatch: got (pt={d_pt}, patched={d_pa}, skipped={d_sk}), expected ({want_pt}, {want_patched}, {want_skipped})"
            ));
        }
    }
    Ok(())
}

/// Runs the live MME Engine ARC firmware self-test on one Gaudi 2 card.
pub fn run() -> Result<(), String> {
    if super::start::started().is_none() {
        return Err(format!(
            "{FLAG} requires {} <image> before the mode",
            super::start::FLAG
        ));
    }
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load SynapseAI: {e}"))?);
    let drv_ver = api
        .driver_version()
        .map_err(|e| format!("driver version: {e}"))?;
    let mut dev =
        HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| format!("open Gaudi 2: {e}"))?;
    if dev.mme_cores().is_none() {
        return Err(
            "G2CF_MME_INDIRECT_V1 did not answer on both MME ARCs (ARC31 & ARC32)".to_string(),
        );
    }

    // Build a single BF16 GEMM graph: A [K, M] @ W [N, K] -> Y [N, M] (Synapse FCD-first).
    let mut gb = GraphBuilder::new("g_mme_selftest_gemm");
    let a_id = gb.add_persistent_tensor("A", SynDataType::Bf16, &[K_DIM as u64, M_ROWS as u64]);
    let w_id = gb.add_persistent_tensor("W", SynDataType::Bf16, &[N_DIM as u64, K_DIM as u64]);
    let y_id = gb.add_persistent_tensor("Y", SynDataType::Bf16, &[N_DIM as u64, M_ROWS as u64]);
    gb.op_gemm("gemm", a_id, w_id, y_id, false, false);
    let cache = RecipeCache::from_env();
    let mut recipe = gb
        .compile(Arc::clone(&api), &cache, &drv_ver)
        .map_err(|e| format!("compile selftest GEMM: {e}"))?;
    let ws_size = recipe.ws_size.max(4096);

    let a_bytes = (K_DIM * M_ROWS * 2) as u64;
    let w_bytes = (N_DIM * K_DIM * 2) as u64;
    let y_bytes = (N_DIM * M_ROWS * 2) as u64;
    let ctrl_room = v::nc_window_room(CTRL_LEN);

    let planned_total = a_bytes + 2 * w_bytes + y_bytes + ctrl_room + ws_size;
    dev.check_plan_fits(planned_total, 64 << 20)
        .map_err(|e| format!("HBM plan: {e}"))?;

    let a_addr = dev
        .dmalloc(a_bytes, HbmCat::CatScratch, "mme_st_a")
        .map_err(|e| format!("alloc A: {e}"))?;
    let w0_addr = dev
        .dmalloc(w_bytes, HbmCat::CatWeights, "mme_st_w0")
        .map_err(|e| format!("alloc W0: {e}"))?;
    let w1_addr = dev
        .dmalloc(w_bytes, HbmCat::CatWeights, "mme_st_w1")
        .map_err(|e| format!("alloc W1: {e}"))?;
    let y_addr = dev
        .dmalloc(y_bytes, HbmCat::CatScratch, "mme_st_y")
        .map_err(|e| format!("alloc Y: {e}"))?;
    let ctrl_alloc = dev
        .dmalloc(ctrl_room, HbmCat::CatScratch, "mme_st_ctrl")
        .map_err(|e| format!("alloc indirect table/router: {e}"))?;
    let ctrl_base = v::nc_window_place(ctrl_alloc, CTRL_LEN, fw::HBM_WIN_SIZE);
    if !v::nc_in_window(ctrl_base, CTRL_LEN, fw::HBM_WIN_SIZE) {
        return Err("indirect control buffer crossed 256 MiB window boundary".into());
    }
    dev.seal_with_shared_workspace(ws_size)
        .map_err(|e| format!("seal workspace: {e}"))?;
    recipe
        .bind_shared_workspace(&dev)
        .map_err(|e| format!("bind workspace: {e}"))?;

    let a_vals: Vec<f32> = (0..K_DIM * M_ROWS)
        .map(|i| bf16_to_f32(f32_to_bf16_rne(((i % 13) as f32 - 6.0) * 0.125)))
        .collect();
    let w0_vals: Vec<f32> = (0..N_DIM * K_DIM)
        .map(|i| bf16_to_f32(f32_to_bf16_rne((((i * 3) % 11) as f32 - 5.0) * 0.125)))
        .collect();
    let w1_vals: Vec<f32> = (0..N_DIM * K_DIM)
        .map(|i| bf16_to_f32(f32_to_bf16_rne((((i * 7 + 2) % 9) as f32 - 4.0) * 0.25)))
        .collect();
    let ref_y0 = ref_gemm_bf16(&a_vals, &w0_vals);
    let ref_y1 = ref_gemm_bf16(&a_vals, &w1_vals);
    if checked_max_abs_diff(&ref_y0, &ref_y1)? < 1.0 {
        return Err("selftest W0 and W1 reference outputs are not distinguishable".into());
    }

    dev.copy_h2d_sync(&encode_bf16_slice(&a_vals), a_addr)
        .map_err(|e| format!("upload A: {e}"))?;
    dev.copy_h2d_sync(&encode_bf16_slice(&w0_vals), w0_addr)
        .map_err(|e| format!("upload W0: {e}"))?;
    dev.copy_h2d_sync(&encode_bf16_slice(&w1_vals), w1_addr)
        .map_err(|e| format!("upload W1: {e}"))?;

    let mut bindings = BTreeMap::new();
    bindings.insert("A".to_owned(), a_addr);
    bindings.insert("W".to_owned(), w0_addr);
    bindings.insert("Y".to_owned(), y_addr);

    let mut y_buf = vec![0u8; y_bytes as usize];
    let run_once = |dev: &HpuDevice,
                    recipe: &crate::synapse::graph::CompiledRecipe,
                    out: &mut [u8]|
     -> Result<Vec<f32>, String> {
        recipe
            .launch_checked(dev, &bindings)
            .map_err(|e| format!("launch GEMM: {e}"))?;
        dev.sync_all().map_err(|e| format!("sync compute: {e}"))?;
        dev.copy_d2h_sync(y_addr, out)
            .map_err(|e| format!("read Y: {e}"))?;
        Ok(decode_bf16_slice(out))
    };

    let mme = dev.mme_cores().expect("verified above");

    // 1. MODE_PASSTHROUGH baseline + live activation count probe.
    mme.set_passthrough()?;
    let tel_before_pt = mme.telemetry()?;
    let got0 = run_once(&dev, &recipe, &mut y_buf)?;
    let tel_after_pt = mme.telemetry()?;
    let acts0 = tel_after_pt[0].wd_seq.wrapping_sub(tel_before_pt[0].wd_seq);
    let acts2 = tel_after_pt[1].wd_seq.wrapping_sub(tel_before_pt[1].wd_seq);
    if acts0 == 0 || acts0 != acts2 || acts0 > MAX_SELFTEST_ACTS {
        return Err(format!(
            "unexpected MME activations per GEMM: ARC31={acts0}, ARC32={acts2} (expected 1..={MAX_SELFTEST_ACTS})"
        ));
    }
    check_phase_deltas("phase1_passthrough", tel_before_pt, tel_after_pt, acts0, 0, 0)?;
    let diff0 = checked_max_abs_diff(&got0, &ref_y0)?;
    if diff0 > 0.25 {
        return Err(format!("passthrough GEMM mismatch: max_abs_diff={diff0}"));
    }

    // Build and pre-validate all three indirect configs BEFORE any host buffer allocation or DMA.
    let win_base_off = (ctrl_base % fw::HBM_WIN_SIZE) as u32;
    let idx_cfg = IndirectConfig {
        mode: fw::MODE_INDEXED,
        flags: 0,
        table_hbm_addr: ctrl_base + TABLE_IDX_OFF,
        table_entries: acts0,
        router_hbm_off: 0,
        router_entries: 0,
        wd_seq_start: 0,
        wd_seq_end: 0,
        sync_sob_lbu_addr: 0,
    };
    let rtr_table_entries = acts0 + 1; // entry 0 = W0 decoy; entries 1..=acts0 = W1
    let rtr_active_cfg = IndirectConfig {
        mode: fw::MODE_ROUTED,
        flags: 0,
        table_hbm_addr: ctrl_base + TABLE_RTR_OFF,
        table_entries: rtr_table_entries,
        router_hbm_off: win_base_off + ROUTER_ACTIVE_OFF as u32,
        router_entries: acts0,
        wd_seq_start: 0,
        wd_seq_end: 0,
        sync_sob_lbu_addr: 0,
    };
    let rtr_skip_cfg = IndirectConfig {
        mode: fw::MODE_ROUTED,
        flags: 0,
        table_hbm_addr: ctrl_base + TABLE_RTR_OFF,
        table_entries: rtr_table_entries,
        router_hbm_off: win_base_off + ROUTER_SKIP_OFF as u32,
        router_entries: acts0,
        wd_seq_start: 0,
        wd_seq_end: 0,
        sync_sob_lbu_addr: 0,
    };
    idx_cfg.validate()?;
    rtr_active_cfg.validate()?;
    rtr_skip_cfg.validate()?;
    debug_assert!(u64::from(acts0) * fw::ENTRY_BYTES <= TABLE_RTR_OFF - TABLE_IDX_OFF);
    debug_assert!(u64::from(rtr_table_entries) * fw::ENTRY_BYTES <= ROUTER_ACTIVE_OFF - TABLE_RTR_OFF);
    debug_assert!(u64::from(acts0) * fw::ROUTER_ELEM_BYTES <= ROUTER_SKIP_OFF - ROUTER_ACTIVE_OFF);
    debug_assert!(ROUTER_SKIP_OFF + u64::from(acts0) * fw::ROUTER_ELEM_BYTES <= CTRL_LEN);

    let table_idx_bytes: Vec<u8> = (0..acts0)
        .flat_map(|_| MmeEntryV1::patch_addr(fw::OPERAND_B, w1_addr).to_le_bytes())
        .collect();
    let mut table_rtr_bytes = Vec::with_capacity(rtr_table_entries as usize * 32);
    // Entry 0 is a decoy pointing at W0; non-identity router [1..=acts0] must select W1 instead.
    table_rtr_bytes.extend_from_slice(&MmeEntryV1::patch_addr(fw::OPERAND_B, w0_addr).to_le_bytes());
    for _ in 0..acts0 {
        table_rtr_bytes.extend_from_slice(&MmeEntryV1::patch_addr(fw::OPERAND_B, w1_addr).to_le_bytes());
    }
    let router_active_bytes: Vec<u8> = (1..=acts0)
        .flat_map(|i| (i as u16).to_le_bytes())
        .collect();
    let router_skip_bytes: Vec<u8> = (0..acts0)
        .flat_map(|_| fw::ROUTER_SKIP_SENTINEL.to_le_bytes())
        .collect();

    dev.copy_h2d_sync(&table_idx_bytes, ctrl_base + TABLE_IDX_OFF)
        .map_err(|e| format!("upload indexed table: {e}"))?;
    dev.copy_h2d_sync(&table_rtr_bytes, ctrl_base + TABLE_RTR_OFF)
        .map_err(|e| format!("upload routed table: {e}"))?;
    dev.copy_h2d_sync(&router_active_bytes, ctrl_base + ROUTER_ACTIVE_OFF)
        .map_err(|e| format!("upload active router: {e}"))?;
    dev.copy_h2d_sync(&router_skip_bytes, ctrl_base + ROUTER_SKIP_OFF)
        .map_err(|e| format!("upload skip router: {e}"))?;

    // 2. MODE_INDEXED: recipe binds W0, firmware patches OPERAND_B -> W1.
    let tel_before_idx = mme.telemetry()?;
    mme.configure_relative(&idx_cfg, acts0)?;
    let got_idx = run_once(&dev, &recipe, &mut y_buf)?;
    let tel_after_idx = mme.telemetry()?;
    check_phase_deltas("phase2_indexed", tel_before_idx, tel_after_idx, 0, acts0, 0)?;
    let diff_idx = checked_max_abs_diff(&got_idx, &ref_y1)?;
    if diff_idx > 0.25 {
        let _ = mme.set_passthrough();
        return Err(format!(
            "MODE_INDEXED W0->W1 patch mismatch: max_abs_diff={diff_idx}"
        ));
    }

    // 3a. MODE_ROUTED (active, non-identity router skipping W0 decoy at index 0 -> W1).
    // Poison Y first so stale W1 output from phase 2 cannot cause a false pass.
    let pre_rtr_poison = vec![0x3Du8; y_bytes as usize];
    dev.copy_h2d_sync(&pre_rtr_poison, y_addr)
        .map_err(|e| format!("poison Y before routed-active: {e}"))?;
    let tel_before_rtr = mme.telemetry()?;
    mme.configure_relative(&rtr_active_cfg, acts0)?;
    let got_rtr = run_once(&dev, &recipe, &mut y_buf)?;
    let tel_after_rtr = mme.telemetry()?;
    check_phase_deltas("phase3a_routed_active", tel_before_rtr, tel_after_rtr, 0, acts0, 0)?;
    let diff_rtr = checked_max_abs_diff(&got_rtr, &ref_y1)?;
    if diff_rtr > 0.25 {
        let _ = mme.set_passthrough();
        return Err(format!(
            "MODE_ROUTED non-identity W0->W1 patch mismatch: max_abs_diff={diff_rtr}"
        ));
    }

    // 3b. MODE_ROUTED (0xFFFF NULL_DESC skip): poison Y and confirm hardware skips cleanly.
    let poison = vec![0x3Cu8; y_bytes as usize];
    dev.copy_h2d_sync(&poison, y_addr)
        .map_err(|e| format!("poison Y: {e}"))?;
    let tel_before_skip = mme.telemetry()?;
    mme.configure_relative(&rtr_skip_cfg, acts0)?;
    let _ = run_once(&dev, &recipe, &mut y_buf)?;
    let tel_after_skip = mme.telemetry()?;
    check_phase_deltas("phase3b_routed_skip", tel_before_skip, tel_after_skip, 0, 0, acts0)?;
    if y_buf != poison {
        let _ = mme.set_passthrough();
        return Err("MODE_ROUTED 0xFFFF NULL_DESC skip modified output buffer".into());
    }

    // 4. Clean restore back to MODE_PASSTHROUGH -> recipe computes W0 again.
    mme.set_passthrough()?;
    let tel_before_rest = mme.telemetry()?;
    let got_restored = run_once(&dev, &recipe, &mut y_buf)?;
    let tel_after_rest = mme.telemetry()?;
    check_phase_deltas("phase4_restored", tel_before_rest, tel_after_rest, acts0, 0, 0)?;
    let diff_restored = checked_max_abs_diff(&got_restored, &ref_y0)?;
    if diff_restored > 0.25 {
        return Err(format!(
            "post-restore MODE_PASSTHROUGH mismatch: max_abs_diff={diff_restored}"
        ));
    }

    let [t0, t2] = tel_after_rest;
    println!(
        "PASS --mme-selftest: acts/gemm={acts0} diff(pt={diff0:.5}, idx={diff_idx:.5}, rtr={diff_rtr:.5}, restored={diff_restored:.5}) ARC31(wd={}, patched={}, skipped={}, fault=0) ARC32(wd={}, patched={}, skipped={}, fault=0)",
        t0.wd_seq,
        t0.patched_count,
        t0.skipped_count,
        t2.wd_seq,
        t2.patched_count,
        t2.skipped_count
    );
    Ok(())
}

//! Loads the weights of one card stage from the checkpoint to their places in the arena, and the check of that load
//! (`--nemochonk-load-check`) with its card worker.

use super::*;
use std::sync::Arc;
use crate::engine::direct_load;
use crate::engine::direct_owner;
use crate::engine::draft_shortlist::{
    expand_shortlist_to_full_order, groups, pack_shortlist_head_fp8_with_threads, select_draft_shortlist_ids,
};
use crate::engine::nemochonk::cards::live_bench::{
    spawn_scoped_card_process, DirectCardMemoryIo,
};
use crate::engine::nemochonk::cards::direct_stage::write_stage_stderr_line;
use crate::engine::nemochonk::cards::pci::{parse_pci_list, resolve_pci_cards, PciAddr};
use crate::engine::nemochonk::cards::placement::{
    plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts,
};
use crate::engine::nemochonk::cards::transport::{
    CardMemoryIo, CardRank, CardSpan, CardTransport, HostMemoryTransport, ShmRingMapping,
    TransferKind, TransferTag,
};
use crate::engine::nemochonk::cards::worker::fd_pass;
use crate::engine::nemochonk::experts::weights::{
    enqueue_dense_ffn_weights, enqueue_f32_vector, enqueue_head_weights, enqueue_linear_bf16,
    enqueue_linear_fp8, enqueue_moe_block_weights, enqueue_mtp_moe_weights, enqueue_tensor_raw,
    pack_bf16_rows_fp8_into, pack_bf16_to_fp8_with_qscale, scan_moe_live_weights_with_pool,
    scan_mtp_with_threads, upload_f32_vector, upload_linear_bf16, upload_linear_fp8,
    enqueue_moe_block_weights_v2_with_pool, V2BatchLimiter, V2Matrices, upload_mtp_v2_with_threads, upload_tensor_raw,
    widen_bf16_to_f32_bytes, DensePrecision, HeadWeightsPlan, SpanSlice, V2Fp8MtpWeightsPlan,
    V2Fp8WeightsPlan,
};
use crate::engine::nemochonk::spec::{
    BlockSpec, FfnSpec, GdpBlockTensors, IndexerTensors, LinearWeightSpec, MixerSpec, MoeBlockTensors,
    MtpWeightsSpec, NemoChonkSpec, ResidualConsumer, SparseMqaBlockTensors, TensorSpec,
};
use crate::engine::w4::{pack_mxfp4_expert_into, pack_mxfp4_v2_fp8_expert, scan_mxfp4_live_expert, NibbleOrder, W4TiledExtents};
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

mod check;
mod enqueue;
mod stage;
mod upload;
use self::enqueue::*;
pub use self::{check::*, stage::*, upload::*};

// -----------------------------------------------------------------------
// Multi-card parallel load qualification CLI (`--nemochonk-load-check`)
// -----------------------------------------------------------------------

fn w_u64(s: &mut UnixStream, v: u64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn r_u64(s: &mut UnixStream) -> Result<u64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn w_f64(s: &mut UnixStream, v: f64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn r_f64(s: &mut UnixStream) -> Result<f64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
fn w_str(s: &mut UnixStream, v: &str) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    s.write_all(v.as_bytes()).map_err(|e| e.to_string())
}
fn r_str(s: &mut UnixStream) -> Result<String, String> {
    let n = r_u64(s)? as usize;
    if n > 1 << 20 {
        return Err("load-check string too large".into());
    }
    let mut b = vec![0u8; n];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    String::from_utf8(b).map_err(|e| e.to_string())
}

const LC_OK: u64 = 1;
const LC_ERR: u64 = 2;
const LC_HOP: u64 = 3;
const LC_CLOSE: u64 = 4;

fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for c in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let b = x.to_le_bytes();
        c.copy_from_slice(&b[..c.len()]);
    }
    out
}

/// Runs inside one isolated per-card worker (`--nemochonk-load-worker <sock_path>`).
pub fn serve_load_worker(args: &[String]) -> Result<(), String> {
    // (it opens its card without a `Lease`)
    gaudium_base::before_a_card()?;
    let [sock_path] = args else {
        return Err(format!("usage: {LOAD_WORKER_FLAG} <unix-socket-path>"));
    };
    let mut sock = UnixStream::connect(sock_path)
        .map_err(|e| format!("connect load-worker socket {sock_path}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(600)));

    let rank = r_u64(&mut sock)? as usize;
    let world_size = r_u64(&mut sock)? as usize;
    let pci = r_str(&mut sock)?;
    let model_dir = PathBuf::from(r_str(&mut sock)?);
    let max_ctx = r_u64(&mut sock)?;
    let lanes = r_u64(&mut sock)? as usize;
    let include_mtp = r_u64(&mut sock)? != 0;
    let verify_transport = r_u64(&mut sock)? != 0;
    let border_rows = r_u64(&mut sock)? as u32;
    let slot_bytes = r_u64(&mut sock)? as usize;
    let card_dram_bytes = r_u64(&mut sock)?;
    let all_pcis_csv = r_str(&mut sock)?;
    let has_rx = r_u64(&mut sock)? != 0;
    let has_tx = r_u64(&mut sock)? != 0;

    let mut rx_rings = BTreeMap::new();
    let mut tx_rings = BTreeMap::new();
    if has_rx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv rx memfd: {e}"))?;
        rx_rings.insert(
            CardRank(rank - 1),
            ShmRingMapping::attach_memfd(fd.as_raw_fd(), 2, slot_bytes)?,
        );
    }
    if has_tx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv tx memfd: {e}"))?;
        tx_rings.insert(
            CardRank(rank + 1),
            ShmRingMapping::attach_memfd(fd.as_raw_fd(), 2, slot_bytes)?,
        );
    }

    // Start LiveReporter BEFORE SCAL open (AGENTS.md §6.2).
    let live = LiveReporter::for_active_device(&model_dir);
    live.set_phase(
        "loading",
        &format!("stage {rank}/{world_size} [{pci}]: planning & opening card"),
    );

    let open_and_load = || -> Result<
        (
            StageArenaPlan,
            StageUploadReport,
            HostMemoryTransport<DirectCardMemoryIo>,
            u64,
        ),
        String,
    > {
        let spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
        let pcis = parse_pci_list(&all_pcis_csv)?;
        let budgets: Vec<CardBudget> = pcis
            .into_iter()
            .map(|p| CardBudget::from_dram_bytes(p, card_dram_bytes, false))
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, lanes as u64);
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 16,
                tile_rows: 64,
                prefix_slots: 0,
                include_vision: false,
                include_mtp,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
        )?;
        let placement = plan_placement(&req)?;
        let stage = &placement.stages[rank];
        let mut arena = StageArenaPlan::plan(
            &spec,
            &placement,
            stage,
            state_opts,
            border_rows,
            if include_mtp { 2 } else { 1 },
            0,
        )?;

        check_lossless_kernels(&arena.formats)?;
        let packed = if arena.packed_join.is_some() {
            crate::engine::nemochonk::cards::lossless::prepare_stage(&arena, &spec, &model_dir)?
        } else { Default::default() };
        let cfg = direct_owner::stock_config(arena.total_hbm_bytes)?;
        let mut session = DagSession::open_stock_sram(cfg)
            .map_err(|e| format!("stage {rank} [{pci}] open_stock_sram: {e}"))?;
        let buf = match session.alloc_hbm_aligned(arena.total_hbm_bytes, 4096) {
            Ok(b) => b,
            Err(e) => {
                let _ = session.close();
                return Err(format!(
                    "stage {rank} [{pci}] alloc_hbm_aligned ({} B): {e}",
                    arena.total_hbm_bytes
                ));
            }
        };
        let load = || -> Result<_, String> {
            if arena.packed_join.is_some() {
                let sram = session.alloc_sram_aligned(crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES, 4096)
                    .map_err(|e|e.to_string())?;
                crate::engine::nemochonk::cards::lossless::upload(&mut arena, &spec, packed, &mut session, buf, sram.span(), &live)?;
            }
            upload_stage_weights(&mut session, buf, &arena, &spec, &model_dir, &live)
        };
        let report = match load() {
            Ok(r) => r,
            Err(e) => {
                let _ = session.close();
                return Err(e);
            }
        };
        let hbm_addr = buf.address();
        let mut buffers = BTreeMap::new();
        buffers.insert(0u32, buf);
        let io = DirectCardMemoryIo::new(session, buffers);
        let transport = HostMemoryTransport::new(
            CardRank(rank),
            world_size,
            Duration::from_secs(60),
            io,
            tx_rings,
            rx_rings,
        )
        .with_integrity_check(verify_transport);
        Ok((arena, report, transport, hbm_addr))
    };

    let (arena, report, mut transport, hbm_addr) = match open_and_load() {
        Ok(v) => v,
        Err(e) => {
            let _ = w_u64(&mut sock, LC_ERR);
            let _ = w_str(&mut sock, &e);
            return Err(e);
        }
    };

    live.set_phase(
        "ready",
        &format!(
            "stage {rank}/{world_size} [{pci}] loaded blocks {}..{} ({:.2} GiB weights, {:.2} GiB arena)",
            arena.block_start,
            arena.block_end,
            report.uploaded_bytes as f64 / (1u64 << 30) as f64,
            arena.total_hbm_bytes as f64 / (1u64 << 30) as f64
        ),
    );

    w_u64(&mut sock, LC_OK)?;
    w_u64(&mut sock, arena.block_start as u64)?;
    w_u64(&mut sock, arena.block_end as u64)?;
    w_u64(&mut sock, report.uploaded_bytes)?;
    w_u64(&mut sock, arena.state_bytes)?;
    w_u64(&mut sock, arena.total_hbm_bytes)?;
    w_u64(&mut sock, report.spot_checks_verified as u64)?;
    w_u64(&mut sock, report.digest)?;
    w_f64(&mut sock, report.elapsed_secs)?;

    let mut run_err: Option<String> = None;
    loop {
        let op = match r_u64(&mut sock) {
            Ok(v) => v,
            Err(e) => {
                run_err = Some(format!("control socket closed: {e}"));
                break;
            }
        };
        if op == LC_CLOSE {
            break;
        }
        if op != LC_HOP {
            run_err = Some(format!("unexpected load-worker op {op}"));
            break;
        }
        let seq = r_u64(&mut sock)?;
        let hop_bytes = r_u64(&mut sock)?;
        let seed = r_u64(&mut sock)?;

        let hop_res: Result<f64, String> = (|| {
            let rx_span = CardSpan::checked_hbm(
                hbm_addr + arena.border_rx.offset,
                0,
                arena.border_rx.offset,
                hop_bytes,
            )?;
            let tx_span = CardSpan::checked_hbm(
                hbm_addr + arena.border_tx.offset,
                0,
                arena.border_tx.offset,
                hop_bytes,
            )?;
            if rank == 0 {
                let pat = pattern_bytes(hop_bytes as usize, seed);
                transport.io_mut().write_to_card(tx_span, &pat)?;
            }
            if rank + 1 == world_size {
                let zeros = vec![0u8; hop_bytes as usize];
                transport.io_mut().write_to_card(rx_span, &zeros)?;
            }
            let mut elapsed = 0.0;
            if world_size > 1 {
                if rank > 0 {
                    let tag = TransferTag {
                        step_seq: seq,
                        lane_mask: 1,
                        stage_hop: (rank - 1) as u16,
                        kind: TransferKind::ForwardResidual,
                    };
                    let t = transport.recv(CardRank(rank - 1), rx_span, tag)?;
                    elapsed += t.elapsed_us;
                    // Middle stage forwards received span into its TX span via host check.
                    if rank + 1 < world_size {
                        let mut tmp = vec![0u8; hop_bytes as usize];
                        transport.io_mut().read_from_card(rx_span, &mut tmp)?;
                        transport.io_mut().write_to_card(tx_span, &tmp)?;
                    }
                }
                if rank + 1 < world_size {
                    let tag = TransferTag {
                        step_seq: seq,
                        lane_mask: 1,
                        stage_hop: rank as u16,
                        kind: TransferKind::ForwardResidual,
                    };
                    let t = transport.send(CardRank(rank + 1), tx_span, tag)?;
                    elapsed += t.elapsed_us;
                }
                if rank + 1 == world_size {
                    let want = pattern_bytes(hop_bytes as usize, seed);
                    let mut got = vec![0u8; hop_bytes as usize];
                    transport.io_mut().read_from_card(rx_span, &mut got)?;
                    if got != want {
                        let pos = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                        return Err(format!(
                            "loaded border hop mismatch at byte {pos}/{hop_bytes}"
                        ));
                    }
                }
            } else {
                // N = 1: verify self-contained border write + readback in HBM.
                let want = pattern_bytes(hop_bytes as usize, seed);
                let mut got = vec![0u8; hop_bytes as usize];
                transport.io_mut().read_from_card(tx_span, &mut got)?;
                if got != want {
                    return Err("N=1 border HBM readback mismatch".into());
                }
            }
            Ok(elapsed)
        })();

        match hop_res {
            Ok(us) => {
                w_u64(&mut sock, LC_OK)?;
                w_f64(&mut sock, us)?;
            }
            Err(e) => {
                transport.abort();
                let _ = w_u64(&mut sock, LC_ERR);
                let _ = w_str(&mut sock, &e);
                run_err = Some(e);
                break;
            }
        }
    }

    // Guaranteed clean drain & close on EVERY exit.
    live.set_phase("closing", &format!("stage {rank} [{pci}] draining and closing"));
    transport.abort();
    let dev_close = transport.io_mut().close();
    let tr_close = transport.close();
    drop(live);

    match (run_err, dev_close, tr_close) {
        (None, Ok(()), Ok(())) => {
            let _ = w_u64(&mut sock, LC_OK);
            Ok(())
        }
        (r, d, t) => {
            let mut errs = Vec::new();
            if let Some(e) = r {
                errs.push(e);
            }
            if let Err(e) = d {
                errs.push(format!("device close: {e}"));
            }
            if let Err(e) = t {
                errs.push(format!("transport close: {e}"));
            }
            Err(errs.join("; "))
        }
    }
}

fn check_lossless_kernels(f: &StageFormats) -> Result<(), String> {
    if f.lbf16_head || f.lbf16_drafter || f.lbf16_trunk {
        let dir = std::env::var_os("GAUDIUM_KERNELS").ok_or("lossless load check needs GAUDIUM_KERNELS")?;
        crate::engine::nemochonk::cards::lossless::authenticate(f, Path::new(&dir))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_stage_load_summary(
    rank: usize,
    world_size: usize,
    resident_before: f64,
    threads: usize,
    streamed_bytes: u64,
    planned_bytes: u64,
    stream_secs: f64,
    pack_wait_secs: f64,
    use_v2_fp8: bool,
    v2_scan_secs: f64,
    v2_pack_secs: f64,
    v2_assemble_secs: f64,
    mtp_extras_secs: f64,
    verify_secs: f64,
    spot_checks: usize,
) -> String {
    let streamed_gib = streamed_bytes as f64 / (1u64 << 30) as f64;
    let planned_gib = planned_bytes as f64 / (1u64 << 30) as f64;
    let gbps = (streamed_bytes as f64 / 1e9) / stream_secs.max(1e-6);
    let mtp_ms = mtp_extras_secs * 1e3;
    let verify_ms = verify_secs * 1e3;
    if use_v2_fp8 {
        // Note: `v2_pack_chunk_max` sums each batch's slowest chunk execution duration (excluding
        // pool queue wait behind piece fills, and overlapping DMA/metadata assembly); `v2_asm_meta`
        // measures producer-side scale/metadata/overflow assembly (excluding worker piece fills).
        format!(
            "[nemo-load] stage {rank}/{world_size}: resident_before={:.1}% threads={threads} streamed={streamed_gib:.2} GiB (planned={planned_gib:.2} GiB) in {stream_secs:.2} s ({gbps:.2} GB/s, pack_wait={pack_wait_secs:.2} s; v2_scan={v2_scan_secs:.2} s, v2_pack_chunk_max={v2_pack_secs:.2} s, v2_asm_meta={v2_assemble_secs:.2} s) + mtp_extras={mtp_ms:.1} ms + verify={verify_ms:.1} ms ({spot_checks} tensor-kind samples OK)",
            resident_before * 100.0
        )
    } else {
        format!(
            "[nemo-load] stage {rank}/{world_size}: resident_before={:.1}% threads={threads} streamed={streamed_gib:.2} GiB (planned={planned_gib:.2} GiB) in {stream_secs:.2} s ({gbps:.2} GB/s, pack_wait={pack_wait_secs:.2} s) + mtp_extras={mtp_ms:.1} ms + verify={verify_ms:.1} ms ({spot_checks} tensor-kind samples OK)",
            resident_before * 100.0
        )
    }
}
